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
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRuleWithPrefix;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Mamba2SSM;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Native-vs-compiled Triton/Vulkan parity for KernelSpec RECURRENT_SCAN rows:
 * mamba2_ssm, gated_delta_rule and gated_delta_rule_with_prefix. Repeated calls
 * must cross real GPU-lane compilation and replay; audit attribution forbids
 * a native gap masquerading as lane support. Prefix checkpoints are compared
 * bit-exactly only where native writes them, without rounding recurrent state.
 *
 * <p>Every row runs on two {@link Route}s: LANE selects the lane under test and holds it to that lane's
 * audit; AUTO leaves the owner to the plan's resolver and requires that some compiled backend -- never
 * explicit replay -- compiled and executed the row.</p>
 */
class RecurrentScanLaneParityTest {

    private static final int LONG_T = 17;

    /**
     * DSP calls per case. CUDA graph capture settles in up to 3 calls (slot-by-slot warmup,
     * Triton compile/pointer-stability warmup, CUDA graph capture/seal), so 5 calls ensure
     * at least {@link #MIN_REPLAYED_RUNS} (2) post-seal steady-state calls straddle a compiled,
     * replaying segment ({@link #compiledLaneReplaying}) on every backend.
     */
    private static final int LANE_RUNS = 5;
    private static final int MIN_REPLAYED_RUNS = 2;

    /**
     * A compile decision in the DSP diagnostics JSON report. A placement decline (NativeDynamicShapePlan.cpp
     * placeSegmentBackend) carries every candidate's reason, which exceeds one event's message cap, so it arrives
     * as numbered parts (groups 1-6: start, end, placement, part, parts, JSON-escaped text) that
     * {@link #compileDecisions} reassembles; any other decision (group 7) is one whole event.
     */
    private static final Pattern COMPILE_DECISION = Pattern.compile(
            "seg\\[(\\d+)-(\\d+)\\] placed on ([^:\"]+): no graph backend admitted the range \\[part (\\d+)/(\\d+)\\]: "
                    + "((?:[^\"\\\\]|\\\\.)*)"
                    + "|((?:seg\\[\\d+-\\d+\\] placed on |platformPrecompileSegments: |no graph backend admitted)"
                    + "(?:[^\"\\\\]|\\\\.)*)");

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    private static INDArray ramp(DataType dtype, long[] shape, double start, double step) {
        long len = 1;
        for (long d : shape) len *= d;
        double[] values = new double[(int) len];
        for (int i = 0; i < values.length; i++) values[i] = start + i * step;
        return Nd4j.createFromArray(values).castTo(dtype).reshape(shape);
    }

    private static void assertBitExact(String context, String label, INDArray expected, INDArray actual,
                                        DataType dtype) {
        assertEquals(dtype, actual.dataType(), context + ": " + label + " dtype");
        double[] e = expected.castTo(DataType.DOUBLE).data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).data().asDouble();
        for (int i = 0; i < e.length; i++) {
            assertEquals(Double.doubleToLongBits(e[i]), Double.doubleToLongBits(a[i]),
                    context + ": " + label + " is not bit-exact at " + i);
        }
    }

    /** The lane this run's compiled replay executes on, picked by the same test the cases use. */
    private static LaneUnderTest laneOfRun() {
        return isVulkanBackend() ? LaneUnderTest.VULKAN : LaneUnderTest.TRITON;
    }

    /**
     * The name {@code DspSegmentLifecycle.h}'s {@code markFunctionalReplaySealed} gives a segment the plan placed on
     * explicit replay: no graph backend admitted it, so native ran every slot.
     */
    private static final String EXPLICIT_REPLAY = "FunctionalReplay";

    /**
     * Which backend a case's DSP plan may use.
     * <ul>
     *   <li>{@code LANE}: the lane under test ({@link #laneOfRun}), selected with
     *       {@code sd.setGraphExecutionMode(lane.mode)} as {@code KernelSpecLaneRowParityTest} does. A parity test
     *       measures the lane it names; under AUTO a higher-priority backend may own the segment instead (on a host
     *       CPU OpenVINO outranks Triton CPU).</li>
     *   <li>{@code AUTO}: the plan's own resolver picks the owner. Whichever compiled backend that is must compile
     *       and execute the row; explicit replay of a range no candidate admitted fails the case.</li>
     * </ul>
     */
    private enum Route { LANE, AUTO }

    /** Selects the lane under test for a LANE case; skips it when this build has neither lane. */
    private static void selectRoute(SameDiff sd, Route route, String context) {
        if (route == Route.AUTO) return;
        LaneUnderTest lane = laneOfRun();
        assumeTrue(lane == LaneUnderTest.VULKAN || isTritonAvailable(),
                context + ": neither Triton JIT nor a Vulkan backend is present on this build -- the AUTO cases "
                        + "still compare against native");
        sd.setGraphExecutionMode(lane.mode);
    }

    /**
     * The lane whose declared bound a call's values are held to: the lane under test for LANE; for AUTO the lane
     * that compiled the op's segment ({@link LaneUnderTest#owningLane}), or {@code null} when native ran it.
     */
    private static LaneUnderTest comparedLane(SameDiff sd, Route route, String opUnderTest) {
        if (route == Route.LANE) return laneOfRun();
        DspHandle handle = sd.dsp();
        if (!handle.isCompiled()) return null;
        String compiledEntry = "\"opName\":\"" + opUnderTest + "\",\"wasCompiled\":true";
        for (int i = 0; i < handle.numSegments(); i++) {
            if (handle.segmentCompilationAudit(i).contains(compiledEntry)) {
                return LaneUnderTest.owningLane(handle.segmentCompiledBackend(i));
            }
        }
        return null;
    }

    /**
     * {@code actual} against native's {@code expected} for the catalog row {@code row}: bit-exact, or within
     * the bound the central catalog declares for that row on the compared lane's engine when it declares one (a
     * device {@code exp()} the target evaluates itself). Bit-exact when native itself produced the value.
     */
    private static void assertMatchesNative(SameDiff sd, Route route, String context, String label, String row,
                                            INDArray expected, INDArray actual, DataType dtype) {
        assertMatchesNative(sd, route, context, label, row, expected, actual, dtype, null, 0);
    }

    private static void assertMatchesNative(SameDiff sd, Route route, String context, String label, String row,
                                            INDArray expected, INDArray actual, DataType dtype,
                                            Supplier<DynamicCustomOp> eagerOp, int outputIndex) {
        assertEquals(dtype, actual.dataType(), context + ": " + label + " dtype");
        LaneUnderTest lane = comparedLane(sd, route, row);
        if (lane == null) {
            assertBitExact(context, label, expected, actual, dtype);
            return;
        }
        KernelCatalogComparison.assertLaneMatchesNative(lane, List.of(row), context + ": " + label,
                expected, actual, eagerOp, outputIndex);
    }

    /**
     * gated_delta_rule[_with_prefix]: bit-exact on the lane under test; under AUTO held to the owning lane's
     * declared bound ({@link #assertMatchesNative}).
     */
    private static void assertGatedDeltaMatchesNative(SameDiff sd, Route route, String row, String context,
                                                      String label, INDArray expected, INDArray actual,
                                                      DataType dtype) {
        if (route == Route.LANE) {
            assertBitExact(context, label, expected, actual, dtype);
        } else {
            assertMatchesNative(sd, route, context, label, row, expected, actual, dtype);
        }
    }

    /** The case's execution proof: the lane under test's audit and replay count, or AUTO's compiled owner. */
    private static void assertRouteExecution(SameDiff sd, Route route, String context, String opUnderTest,
                                             int executedRuns) {
        if (route == Route.AUTO) {
            assertAutoCompiledExecution(sd.dsp(), context, opUnderTest);
            return;
        }
        assertLaneExecution(sd.dsp(), context, opUnderTest);
        assertTrue(executedRuns >= MIN_REPLAYED_RUNS, context + ": the compiled lane replayed on only "
                + executedRuns + "/" + LANE_RUNS + " calls");
    }

    /**
     * The decline every lane gives gated_delta_rule's in-place commit form (iArg 0 == 1) until its lowering lands:
     * RecurrentScanContract.cpp's describeRecurrentScanContractFromShapes, because no RECURRENT_SCAN emission stores
     * the committed state into stateIn. Native runs the form and commits. When the lowering lands, the commit rows
     * take the compiled assertions instead of these.
     */
    private static final String COMMIT_FORM_DECLINE = "in-place commit form";

    /**
     * LANE, commit form: the pinned lane fails closed (a compiler-required mode has no fallback) and its seal error
     * names the commit-form decline, never a bare "not compiled".
     */
    private static void assertLaneDeclinesCommitForm(String context, Executable call) {
        Throwable thrown = assertThrows(Throwable.class, call,
                context + ": the pinned lane ran the commit form, which every lane declines until its lowering lands");
        StringBuilder messages = new StringBuilder();
        for (Throwable t = thrown; t != null; t = t.getCause()) {
            messages.append(t.getClass().getSimpleName()).append(": ").append(t.getMessage()).append(" | ");
            if (t.getCause() == t) break;
        }
        assertTrue(messages.toString().contains(COMMIT_FORM_DECLINE),
                context + ": the pinned lane failed without naming the commit-form decline: " + messages);
    }

    /**
     * AUTO, commit form: no segment compiled the op (the values were already held bit-exact to native, which ran it)
     * and a reassembled BACKEND placement decision (every candidate's whole reason, {@link #compileDecisions}) names
     * the commit-form decline.
     */
    private static void assertAutoDeclinesCommitForm(DspHandle handle, String context, String opUnderTest) {
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        String compiledEntry = "\"opName\":\"" + opUnderTest + "\",\"wasCompiled\":true";
        for (int i = 0; i < handle.numSegments(); i++) {
            String audit = handle.segmentCompilationAudit(i);
            assertFalse(audit.contains(compiledEntry), context + ": segment " + i + " compiled the commit form, which "
                    + "every lane declines until its lowering lands. Audit: " + audit);
        }
        List<String> decisions = compileDecisions(DspDiagnostics.getJsonReport());
        boolean named = false;
        for (String decision : decisions) {
            named |= decision.contains("no graph backend admitted") && decision.contains(COMMIT_FORM_DECLINE);
        }
        assertTrue(named, context + ": " + opUnderTest
                + " ran native without a placement decline naming the commit form. Compile decisions: " + decisions);
    }

    // ------------------------------------------------------------------
    // mamba2_ssm
    // ------------------------------------------------------------------

    /**
     * {@code sd.nn().mamba2Ssm(x, A, B, C, dt, H, P, N)} -- the only SDNN-level overload (no skip
     * connection, no state-in operand exposed at the SameDiff graph-building layer); confirmed
     * against {@code TestNewModelOps#testMamba2SsmSameDiff}. {@code x=[B,L,H*P]}, {@code A=[H]},
     * {@code B=[B,L,N]}, {@code C=[B,L,N]}, {@code dt=[B,L,H]}; outputs {@code y=[B,L,H*P]},
     * {@code stateOut=[B,H,N,P]}.
     */
    private static void buildMamba2(SameDiff sd, DataType dtype, int B, int L, int H, int P, int N) {
        int D = H * P;
        SDVariable x = sd.placeHolder("x", dtype, B, L, D);
        SDVariable a = sd.placeHolder("A", dtype, H);
        SDVariable b = sd.placeHolder("B", dtype, B, L, N);
        SDVariable c = sd.placeHolder("C", dtype, B, L, N);
        SDVariable dt = sd.placeHolder("dt", dtype, B, L, H);
        SDVariable[] out = sd.nn().mamba2Ssm(x, a, b, c, dt, H, P, N);
        sd.updateVariableNameAndReference(out[0], "y");
        sd.updateVariableNameAndReference(out[1], "stateOut");
    }

    // mamba2_ssm's decay = exp(A * dt) is a transcendental leaf the lane may evaluate with the target's own
    // function: the comparison is bit-exact unless the central catalog declares a bound for the row on the
    // lane's engine (assertMatchesNative).
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE", "FLOAT8", "FLOAT8_E5M2"})
    void mamba2SsmLaneMatchesNative(DataType dtype) {
        runMamba2SsmCase(dtype, 1, Route.LANE);
        runMamba2SsmCase(dtype, LONG_T, Route.LANE);
    }

    @ParameterizedTest(name = "AUTO {0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE", "FLOAT8", "FLOAT8_E5M2"})
    void mamba2SsmAutoCompilesAndMatchesNative(DataType dtype) {
        runMamba2SsmCase(dtype, 1, Route.AUTO);
        runMamba2SsmCase(dtype, LONG_T, Route.AUTO);
    }

    private void runMamba2SsmCase(DataType dtype, int L, Route route) {
        final int B = 2, H = 3, P = 4, N = 5;
        final int D = H * P;
        NativeOps nativeOps = Nd4j.getNativeOps();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        final boolean previousSectionFusion = Nd4j.getEnvironment().tritonSectionFusion();
        final boolean previousFusionScoring = Nd4j.getEnvironment().tritonFusionScoring();
        final boolean previousTf32 = Nd4j.getEnvironment().tritonTf32Enabled();
        final int previousMask = nativeOps.dspDiagGetEnabledMask();
        final int previousLevel = nativeOps.dspDiagGetLevel();
        try (SameDiff reference = SameDiff.create(); SameDiff sd = SameDiff.create()) {
            // Eager, auto-compile-disabled ground truth: the op-by-op native path, never another
            // DSP/GPU-lane path, so a shared bug in both sides cannot hide itself.
            reference.setDspAutoCompileEnabled(false);
            reference.setDspNativeAutoCompileEnabled(false);
            buildMamba2(reference, dtype, B, L, H, P, N);

            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setTritonFusionScoring(false);
            Nd4j.getEnvironment().setTritonTf32Enabled(false);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.BACKEND);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            buildMamba2(sd, dtype, B, L, H, P, N);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String context = route + " " + dtype + " mamba2_ssm L=" + L;
            selectRoute(sd, route, context);
            try (INDArray x = ramp(dtype, new long[]{B, L, D}, -1.0, 0.031);
                 INDArray a = ramp(dtype, new long[]{H}, -0.6, -0.05);
                 INDArray bMat = ramp(dtype, new long[]{B, L, N}, 0.2, 0.017);
                 INDArray cMat = ramp(dtype, new long[]{B, L, N}, -0.3, 0.021);
                 INDArray dt = ramp(dtype, new long[]{B, L, H}, 0.15, 0.004)) {
                Map<String, INDArray> inputs = Map.of("x", x, "A", a, "B", bMat, "C", cMat, "dt", dt);
                Map<String, INDArray> expected = reference.output(inputs, "y", "stateOut");
                int executedRuns = 0;
                boolean laneReplaying = compiledLaneReplaying(sd);
                for (int run = 0; run < LANE_RUNS; run++) {
                    String runContext = context + " run " + run;
                    if (run >= 2) {
                        x.addi(0.03125);
                        expected = reference.output(inputs, "y", "stateOut");
                    }
                    boolean replayingBeforeThisCall = laneReplaying;
                    Map<String, INDArray> actual = sd.output(inputs, "y", "stateOut");
                    laneReplaying = compiledLaneReplaying(sd);
                    if (replayingBeforeThisCall && laneReplaying) executedRuns++;
                    Supplier<DynamicCustomOp> mambaOp = () -> new Mamba2SSM(x, a, bMat, cMat, dt, H, P, N);
                    assertMatchesNative(sd, route, runContext, "y", "mamba2_ssm", expected.get("y"), actual.get("y"),
                            dtype, mambaOp, 0);
                    assertMatchesNative(sd, route, runContext, "stateOut", "mamba2_ssm", expected.get("stateOut"),
                            actual.get("stateOut"), dtype, mambaOp, 1);
                }
                assertRouteExecution(sd, route, context, "mamba2_ssm", executedRuns);
            }
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            DspDiagnostics.setCategories(previousMask);
            Nd4j.getEnvironment().setTritonTf32Enabled(previousTf32);
            Nd4j.getEnvironment().setTritonFusionScoring(previousFusionScoring);
            Nd4j.getEnvironment().setTritonSectionFusion(previousSectionFusion);
            Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ------------------------------------------------------------------
    // gated_delta_rule
    // ------------------------------------------------------------------

    /**
     * {@code sd.nn().gatedDeltaRule(q, k, v, beta, gate, stateIn, actualSequenceLength)}; confirmed
     * against {@code TestGatedDeltaRule}'s own SameDiff-graph construction (the {@code new
     * GatedDeltaRule(sd, q, k, v, beta, gate, state, len).outputVariables()} idiom at lines
     * 791-798). {@code q=[B,L,H,Dk]}, {@code k=[B,L,H,Dk]}, {@code v=[B,L,H,Dv]}, {@code
     * beta=[B,L,H]}, {@code gate=[B,L,H]}, {@code stateIn=[B,H,Dk,Dv]}, {@code
     * actualSequenceLength} a scalar {@code INT64}; outputs {@code y=[B,L,H,Dv]}, {@code
     * stateOut=[B,H,Dk,Dv]}. {@code qkGroup=1} here (Q/K share V's own head count) -- the only
     * shape this op's existing test surface ({@code TestGatedDeltaRule}) exercises; a grouped-head
     * ({@code qkGroup>1}) shape is not covered by any test here, since its correct convention is
     * unverified.
     *
     * <p>When {@code commitFlag != null} the graph is built via {@code GatedDeltaRule(sd, q, k, v,
     * beta, gate, stateIn, actualLen, commitFlag)} instead of {@code SDNN#gatedDeltaRule} (which has
     * no commit-flag overload). Per {@code GatedDeltaRule}'s own javadoc, the flag is an INT32
     * scalar the op reads at run time: nonzero commits the final state into {@code state_in} itself
     * and leaves {@code stateOut} unspecified; zero behaves exactly like the flagless form. One
     * captured graph serves both runtime values -- the flag is data, not a graph-shape choice.
     */
    private static void buildGatedDeltaRule(SameDiff sd, DataType dtype, int B, int L, int H, int Dk, int Dv,
                                             boolean withCommitFlag) {
        SDVariable q = sd.placeHolder("q", dtype, B, L, H, Dk);
        SDVariable k = sd.placeHolder("k", dtype, B, L, H, Dk);
        SDVariable v = sd.placeHolder("v", dtype, B, L, H, Dv);
        SDVariable beta = sd.placeHolder("beta", dtype, B, L, H);
        SDVariable gate = sd.placeHolder("gate", dtype, B, L, H);
        SDVariable state = sd.placeHolder("state_in", dtype, B, H, Dk, Dv);
        SDVariable len = sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable[] out;
        if (withCommitFlag) {
            SDVariable flag = sd.placeHolder("commit_flag", DataType.INT32);
            out = new GatedDeltaRule(sd, q, k, v, beta, gate, state, len, flag).outputVariables();
        } else {
            out = sd.nn().gatedDeltaRule(q, k, v, beta, gate, state, len);
        }
        sd.updateVariableNameAndReference(out[0], "y");
        sd.updateVariableNameAndReference(out[1], "stateOut");
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE", "FLOAT8", "FLOAT8_E5M2"})
    void gatedDeltaRuleLaneIsBitExact(DataType dtype) {
        runGatedDeltaRuleCase(dtype, 1, 1, null, Route.LANE);
        runGatedDeltaRuleCase(dtype, LONG_T, LONG_T, null, Route.LANE);
    }

    /**
     * {@code RecurrentScanContract.h}'s per-step update is gated by {@code t < effectiveLen}; the
     * T-step loop itself always runs the full {@code seqLen} and a row of {@code y} is written for
     * every {@code t}, but the rank-1 state update applies only while {@code t} is within the
     * caller-supplied {@code actualSequenceLength}. A lane that incorrectly bounds the whole loop by
     * {@code actualLen} instead of gating only the update would leave every {@code y} row at
     * {@code t >= actualLen} unwritten (not merely "state stops updating a bit early") -- this case
     * pins {@code actualLen < seqLen} so that class of defect is caught.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE", "FLOAT8", "FLOAT8_E5M2"})
    void gatedDeltaRuleActualLenShorterThanSeqLenIsBitExact(DataType dtype) {
        runGatedDeltaRuleCase(dtype, LONG_T, LONG_T - 7, null, Route.LANE);
    }

    /**
     * {@code commitFlag=1} ({@link GatedDeltaRule#writesInputInPlace}) commits the recurrence's
     * final state directly into the bound {@code state_in} buffer and leaves {@code stateOut}
     * unspecified; {@code commitFlag=0} is the ordinary out-of-place form on the very same captured
     * graph. Both runtime values must agree bit-exactly with the native reference -- this is what
     * distinguishes a lane that actually wires the live commit-flag value through from one that
     * ignores it and always takes one path (which would still produce a plausible-looking,
     * silently-wrong result on whichever value it drops).
     */
    @ParameterizedTest(name = "commitFlag={0}")
    @ValueSource(ints = {0, 1})
    void gatedDeltaRuleCommitFlagIsBitExact(int commitFlag) {
        // FP8: the native reference commits through Fp8LegalizationGuard's written-input round-back, so a lost
        // commit on either side shows as a state_in mismatch.
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE,
                DataType.FLOAT8, DataType.FLOAT8_E5M2}) {
            runGatedDeltaRuleCase(dtype, LONG_T, LONG_T, commitFlag, Route.LANE);
        }
    }

    /**
     * The same gated_delta_rule shapes under the plan's own resolver, commit flag included: parity with native under
     * the owning lane's declared bound, and a compiled owner that executed the slot.
     */
    @ParameterizedTest(name = "AUTO {0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE", "FLOAT8", "FLOAT8_E5M2"})
    void gatedDeltaRuleAutoCompilesAndMatchesNative(DataType dtype) {
        runGatedDeltaRuleCase(dtype, 1, 1, null, Route.AUTO);
        runGatedDeltaRuleCase(dtype, LONG_T, LONG_T, null, Route.AUTO);
        runGatedDeltaRuleCase(dtype, LONG_T, LONG_T - 7, null, Route.AUTO);
        runGatedDeltaRuleCase(dtype, LONG_T, LONG_T, 0, Route.AUTO);
        runGatedDeltaRuleCase(dtype, LONG_T, LONG_T, 1, Route.AUTO);
    }

    private void runGatedDeltaRuleCase(DataType dtype, int L, long actualLen, Integer commitFlag, Route route) {
        final int B = 2, H = 3, Dk = 4, Dv = 5;
        NativeOps nativeOps = Nd4j.getNativeOps();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        final boolean previousSectionFusion = Nd4j.getEnvironment().tritonSectionFusion();
        final boolean previousFusionScoring = Nd4j.getEnvironment().tritonFusionScoring();
        final boolean previousTf32 = Nd4j.getEnvironment().tritonTf32Enabled();
        final int previousMask = nativeOps.dspDiagGetEnabledMask();
        final int previousLevel = nativeOps.dspDiagGetLevel();
        try (SameDiff reference = SameDiff.create(); SameDiff sd = SameDiff.create()) {
            reference.setDspAutoCompileEnabled(false);
            reference.setDspNativeAutoCompileEnabled(false);
            buildGatedDeltaRule(reference, dtype, B, L, H, Dk, Dv, commitFlag != null);

            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setTritonFusionScoring(false);
            Nd4j.getEnvironment().setTritonTf32Enabled(false);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.BACKEND);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            buildGatedDeltaRule(sd, dtype, B, L, H, Dk, Dv, commitFlag != null);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String context = route + " " + dtype + " gated_delta_rule L=" + L + " actualLen=" + actualLen
                    + (commitFlag == null ? "" : " commitFlag=" + commitFlag);
            selectRoute(sd, route, context);
            // commitFlag=1 writes state_in in place, so the reference and lane runs each need their
            // own independent copy -- sharing one buffer across both runs would let whichever run
            // executes second observe the first run's committed state instead of the original input.
            try (INDArray refState = ramp(dtype, new long[]{B, H, Dk, Dv}, 0.05, 0.003);
                 INDArray initialState = refState.dup();
                 INDArray actState = refState.dup();
                 INDArray q = ramp(dtype, new long[]{B, L, H, Dk}, -0.5, 0.013);
                 INDArray k = ramp(dtype, new long[]{B, L, H, Dk}, 0.4, -0.011);
                 INDArray v = ramp(dtype, new long[]{B, L, H, Dv}, -0.2, 0.017);
                 INDArray beta = ramp(dtype, new long[]{B, L, H}, 0.2, 0.01);
                 INDArray gate = ramp(dtype, new long[]{B, L, H}, -0.05, -0.002);
                 INDArray refLen = Nd4j.scalar(DataType.INT64, actualLen);
                 INDArray actLen = Nd4j.scalar(DataType.INT64, actualLen);
                 INDArray refFlag = commitFlag == null ? null : Nd4j.scalar(DataType.INT32, commitFlag);
                 INDArray actFlag = commitFlag == null ? null : Nd4j.scalar(DataType.INT32, commitFlag)) {
                Map<String, INDArray> refInputs = new HashMap<>();
                refInputs.put("q", q);
                refInputs.put("k", k);
                refInputs.put("v", v);
                refInputs.put("beta", beta);
                refInputs.put("gate", gate);
                refInputs.put("state_in", refState);
                refInputs.put("actual_sequence_length", refLen);
                Map<String, INDArray> actInputs = new HashMap<>();
                actInputs.put("q", q);
                actInputs.put("k", k);
                actInputs.put("v", v);
                actInputs.put("beta", beta);
                actInputs.put("gate", gate);
                actInputs.put("state_in", actState);
                actInputs.put("actual_sequence_length", actLen);
                if (commitFlag != null) {
                    refInputs.put("commit_flag", refFlag);
                    actInputs.put("commit_flag", actFlag);
                }
                Map<String, INDArray> expected = reference.output(refInputs, "y", "stateOut");
                int executedRuns = 0;
                boolean laneReplaying = compiledLaneReplaying(sd);
                for (int run = 0; run < LANE_RUNS; run++) {
                    String runContext = context + " run " + run;
                    if (run >= 2) {
                        q.addi(0.03125);
                        refState.assign(initialState);
                        expected = reference.output(refInputs, "y", "stateOut");
                    }
                    boolean replayingBeforeThisCall = laneReplaying;
                    // commitFlag=1 consumed and overwrote state_in on the previous call.
                    actState.assign(initialState);
                    Map<String, INDArray> actual = sd.output(actInputs, "y", "stateOut");
                    laneReplaying = compiledLaneReplaying(sd);
                    if (replayingBeforeThisCall && laneReplaying) executedRuns++;
                    assertGatedDeltaMatchesNative(sd, route, "gated_delta_rule", runContext, "y", expected.get("y"),
                            actual.get("y"), dtype);
                    if (commitFlag == null || commitFlag == 0) {
                        assertGatedDeltaMatchesNative(sd, route, "gated_delta_rule", runContext, "stateOut",
                                expected.get("stateOut"), actual.get("stateOut"), dtype);
                    } else {
                        // commitFlag=1 leaves stateOut unspecified (GatedDeltaRule#writesInputInPlace) --
                        // the committed result lands in state_in itself instead.
                        assertGatedDeltaMatchesNative(sd, route, "gated_delta_rule", runContext,
                                "state_in (committed)", refState, actState, dtype);
                    }
                }
                assertRouteExecution(sd, route, context, "gated_delta_rule", executedRuns);
            }
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            DspDiagnostics.setCategories(previousMask);
            Nd4j.getEnvironment().setTritonTf32Enabled(previousTf32);
            Nd4j.getEnvironment().setTritonFusionScoring(previousFusionScoring);
            Nd4j.getEnvironment().setTritonSectionFusion(previousSectionFusion);
            Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ------------------------------------------------------------------
    // Same sequential recurrence as gated_delta_rule, plus checkpoint copies.
    // Both GPU lanes must compile/replay it (never silently execute a native gap).
    // ------------------------------------------------------------------

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE", "FLOAT8", "FLOAT8_E5M2"})
    void gatedDeltaRuleWithPrefixLaneIsBitExact(DataType dtype) {
        runGatedDeltaRuleWithPrefixCase(dtype, 1, 1, null, Route.LANE);
        runGatedDeltaRuleWithPrefixCase(dtype, LONG_T, LONG_T, null, Route.LANE);
        runGatedDeltaRuleWithPrefixCase(dtype, LONG_T, LONG_T - 7, null, Route.LANE);
        runGatedDeltaRuleWithPrefixCase(dtype, LONG_T, 0, null, Route.LANE);
        runGatedDeltaRuleWithPrefixCase(dtype, LONG_T, -2, null, Route.LANE);
        runGatedDeltaRuleWithPrefixCase(dtype, LONG_T, LONG_T + 3, null, Route.LANE);
        runGatedDeltaRuleWithPrefixCase(dtype, LONG_T, Long.MIN_VALUE, null, Route.LANE);
        runGatedDeltaRuleWithPrefixCase(dtype, LONG_T, Long.MAX_VALUE, null, Route.LANE);
        // actualLen guarantees sequential execution even above the chunked threshold.
        runGatedDeltaRuleWithPrefixCase(dtype, 65, 65, null, Route.LANE);
    }

    @ParameterizedTest(name = "prefix commitFlag={0}")
    @ValueSource(ints = {0, 1})
    void gatedDeltaRuleWithPrefixCommitFlagIsBitExact(int commitFlag) {
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE,
                DataType.FLOAT8, DataType.FLOAT8_E5M2}) {
            runGatedDeltaRuleWithPrefixCase(dtype, LONG_T, LONG_T - 7, commitFlag, Route.LANE);
        }
    }

    /** gated_delta_rule_with_prefix under the plan's own resolver, commit flag included. */
    @ParameterizedTest(name = "AUTO {0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE", "FLOAT8", "FLOAT8_E5M2"})
    void gatedDeltaRuleWithPrefixAutoCompilesAndMatchesNative(DataType dtype) {
        runGatedDeltaRuleWithPrefixCase(dtype, 1, 1, null, Route.AUTO);
        runGatedDeltaRuleWithPrefixCase(dtype, LONG_T, LONG_T, null, Route.AUTO);
        runGatedDeltaRuleWithPrefixCase(dtype, LONG_T, LONG_T - 7, null, Route.AUTO);
        runGatedDeltaRuleWithPrefixCase(dtype, LONG_T, LONG_T - 7, 1, Route.AUTO);
    }

    private void runGatedDeltaRuleWithPrefixCase(DataType dtype, int L, long actualLen, Integer commitFlag,
                                                 Route route) {
        final int B = 2, H = 4, Dk = 7, Dv = 5;
        NativeOps nativeOps = Nd4j.getNativeOps();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        final boolean previousSectionFusion = Nd4j.getEnvironment().tritonSectionFusion();
        final boolean previousFusionScoring = Nd4j.getEnvironment().tritonFusionScoring();
        final boolean previousTf32 = Nd4j.getEnvironment().tritonTf32Enabled();
        final int previousMask = nativeOps.dspDiagGetEnabledMask();
        final int previousLevel = nativeOps.dspDiagGetLevel();
        try (SameDiff reference = SameDiff.create(); SameDiff sd = SameDiff.create()) {
            reference.setDspAutoCompileEnabled(false);
            reference.setDspNativeAutoCompileEnabled(false);
            buildGatedDeltaRuleWithPrefix(reference, dtype, B, L, H, Dk, Dv, commitFlag != null);

            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setTritonFusionScoring(false);
            Nd4j.getEnvironment().setTritonTf32Enabled(false);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.BACKEND);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            buildGatedDeltaRuleWithPrefix(sd, dtype, B, L, H, Dk, Dv, commitFlag != null);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String context = route + " " + dtype + " gated_delta_rule_with_prefix L=" + L + " actualLen="
                    + actualLen + (commitFlag == null ? "" : " commitFlag=" + commitFlag);
            selectRoute(sd, route, context);
            // commitFlag=1 writes state_in in place, so the reference and lane runs each need their
            // own independent copy -- sharing one buffer across both runs would let whichever run
            // executes second observe the first run's committed state instead of the original input.
            try (INDArray refState = ramp(dtype, new long[]{B, H, Dk, Dv}, 0.05, 0.003);
                 INDArray initialState = refState.dup();
                 INDArray actState = refState.dup();
                 INDArray q = ramp(dtype, new long[]{B, L, H / 2, Dk}, -0.08, 0.0007);
                 INDArray k = ramp(dtype, new long[]{B, L, H / 2, Dk}, 0.06, -0.0004);
                 INDArray v = ramp(dtype, new long[]{B, L, H, Dv}, -0.02, 0.0001);
                 INDArray beta = ramp(dtype, new long[]{B, L, H}, 0.2, 0.0001);
                 INDArray gate = ramp(dtype, new long[]{B, L, H}, -0.05, -0.00002);
                 INDArray refLen = Nd4j.scalar(DataType.INT64, actualLen);
                 INDArray actLen = Nd4j.scalar(DataType.INT64, actualLen);
                 INDArray refFlag = commitFlag == null ? null : Nd4j.scalar(DataType.INT32, commitFlag);
                 INDArray actFlag = commitFlag == null ? null : Nd4j.scalar(DataType.INT32, commitFlag)) {
                Map<String, INDArray> refInputs = new HashMap<>();
                refInputs.put("q", q);
                refInputs.put("k", k);
                refInputs.put("v", v);
                refInputs.put("beta", beta);
                refInputs.put("gate", gate);
                refInputs.put("state_in", refState);
                refInputs.put("actual_sequence_length", refLen);
                Map<String, INDArray> actInputs = new HashMap<>();
                actInputs.put("q", q);
                actInputs.put("k", k);
                actInputs.put("v", v);
                actInputs.put("beta", beta);
                actInputs.put("gate", gate);
                actInputs.put("state_in", actState);
                actInputs.put("actual_sequence_length", actLen);
                if (commitFlag != null) {
                    refInputs.put("commit_flag", refFlag);
                    actInputs.put("commit_flag", actFlag);
                }
                Map<String, INDArray> expected = reference.output(refInputs, "y", "stateOut", "prefix");
                int executedRuns = 0;
                boolean laneReplaying = compiledLaneReplaying(sd);
                for (int run = 0; run < LANE_RUNS; run++) {
                    String runContext = context + " run " + run;
                    if (run >= 2) {
                        q.addi(0.03125);
                        refState.assign(initialState);
                        expected = reference.output(refInputs, "y", "stateOut", "prefix");
                    }
                    boolean replayingBeforeThisCall = laneReplaying;
                    // commitFlag=1 consumed and overwrote state_in on the previous call.
                    actState.assign(initialState);
                    Map<String, INDArray> actual = sd.output(actInputs, "y", "stateOut", "prefix");
                    laneReplaying = compiledLaneReplaying(sd);
                    if (replayingBeforeThisCall && laneReplaying) executedRuns++;
                    assertGatedDeltaMatchesNative(sd, route, "gated_delta_rule_with_prefix", runContext, "y",
                            expected.get("y"), actual.get("y"), dtype);
                    assertEquals(dtype, actual.get("prefix").dataType(), runContext + ": prefix dtype");
                    assertArrayEquals(new long[]{L, B, H, Dk, Dv}, actual.get("prefix").shape(),
                            runContext + ": time-leading prefix shape");
                    // Native writes only t+1 < clamp(actualLen,0,L). The final/tail
                    // checkpoints are unspecified and must NOT be compared as values.
                    long effectiveLen = Math.max(0, Math.min((long) L, actualLen));
                    int checkpoints = (int) Math.max(0, effectiveLen - 1);
                    for (int t = 0; t < checkpoints; t++) {
                        try (INDArray expectedPrefix = expected.get("prefix").slice(t).dup();
                             INDArray actualPrefix = actual.get("prefix").slice(t).dup()) {
                            assertGatedDeltaMatchesNative(sd, route, "gated_delta_rule_with_prefix", runContext,
                                    "prefix[" + t + "]", expectedPrefix, actualPrefix, dtype);
                        }
                    }
                    if (commitFlag == null || commitFlag == 0) {
                        assertGatedDeltaMatchesNative(sd, route, "gated_delta_rule_with_prefix", runContext,
                                "stateOut", expected.get("stateOut"), actual.get("stateOut"), dtype);
                    } else {
                        // commitFlag=1 leaves stateOut unspecified (GatedDeltaRule#writesInputInPlace) --
                        // the committed result lands in state_in itself instead.
                        assertGatedDeltaMatchesNative(sd, route, "gated_delta_rule_with_prefix", runContext,
                                "state_in (committed)", refState, actState, dtype);
                    }
                }
                assertRouteExecution(sd, route, context, "gated_delta_rule_with_prefix", executedRuns);
            }
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            DspDiagnostics.setCategories(previousMask);
            Nd4j.getEnvironment().setTritonTf32Enabled(previousTf32);
            Nd4j.getEnvironment().setTritonFusionScoring(previousFusionScoring);
            Nd4j.getEnvironment().setTritonSectionFusion(previousSectionFusion);
            Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildGatedDeltaRuleWithPrefix(SameDiff sd, DataType dtype, int B, int L, int H,
                                                       int Dk, int Dv, boolean withCommitFlag) {
        SDVariable q = sd.placeHolder("q", dtype, B, L, H / 2, Dk);
        SDVariable k = sd.placeHolder("k", dtype, B, L, H / 2, Dk);
        SDVariable v = sd.placeHolder("v", dtype, B, L, H, Dv);
        SDVariable beta = sd.placeHolder("beta", dtype, B, L, H);
        SDVariable gate = sd.placeHolder("gate", dtype, B, L, H);
        SDVariable state = sd.placeHolder("state_in", dtype, B, H, Dk, Dv);
        SDVariable len = sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable[] out;
        if (withCommitFlag) {
            SDVariable flag = sd.placeHolder("commit_flag", DataType.INT32);
            out = new GatedDeltaRuleWithPrefix(sd, q, k, v, beta, gate, state, len, flag).outputVariables();
        } else {
            out = new GatedDeltaRuleWithPrefix(sd, q, k, v, beta, gate, state, len).outputVariables();
        }
        sd.updateVariableNameAndReference(out[0], "y");
        sd.updateVariableNameAndReference(out[1], "stateOut");
        sd.updateVariableNameAndReference(out[2], "prefix");
    }

    // ------------------------------------------------------------------
    // Lane attribution (skips cleanly when neither GPU lane is present)
    // ------------------------------------------------------------------

    /** The lane {@link #selectRoute} selected (its availability was assumed there). */
    private static void assertLaneExecution(DspHandle handle, String context, String opUnderTest) {
        if (laneOfRun() == LaneUnderTest.VULKAN) {
            assertVulkanExecution(handle, context, opUnderTest);
        } else {
            assertTritonExecution(handle, context, opUnderTest);
        }
    }

    /**
     * AUTO: whichever compiled backend the resolver chose (OpenVINO, Triton CPU or oneDNN Graph on a host CPU; a
     * device lane on a device) compiled the op's slot -- did not leave it to native inside the segment -- and
     * executed it on at least {@code LANE_RUNS - 2} invocations, the last one included. A segment the plan placed on
     * explicit replay carries no audit rows, so it fails on the missing entry, with the BACKEND decline reasons.
     */
    private static void assertAutoCompiledExecution(DspHandle handle, String context, String opUnderTest) {
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        Pattern auditEntry = Pattern.compile("\"opName\":\"" + Pattern.quote(opUnderTest)
                + "\",\"wasCompiled\":(true|false),\"registerPressureCuts\":-?\\d+,\"isNativeHandled\":(true|false)"
                + ",\"emittedExecutedThisInvocation\":(true|false)");
        Pattern executions = Pattern.compile("\"backendExecutionCount\":(\\d+)");
        int compiledEntries = 0;
        List<String> audits = new ArrayList<>();
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), context + " segment " + i);
            String audit = handle.segmentCompilationAudit(i);
            audits.add(audit);
            Matcher matcher = auditEntry.matcher(audit);
            while (matcher.find()) {
                String backend = handle.segmentCompiledBackend(i);
                Matcher count = executions.matcher(audit);
                long executed = count.find() ? Long.parseLong(count.group(1)) : 0;
                assertTrue(backend != null && !backend.isEmpty() && !backend.contains(EXPLICIT_REPLAY)
                                && Boolean.parseBoolean(matcher.group(1)) && !Boolean.parseBoolean(matcher.group(2))
                                && Boolean.parseBoolean(matcher.group(3)) && executed >= MIN_REPLAYED_RUNS,
                        context + ": " + opUnderTest + " in segment " + i + " was not compiled and executed by a "
                                + "graph backend under AUTO (backend '" + backend + "', " + executed
                                + " backend executions). Audit: " + audit + " Compile decisions: "
                                + compileDecisions(DspDiagnostics.getJsonReport()));
                compiledEntries++;
            }
        }
        boolean dtypeDeclined = context.contains(" DOUBLE ") || context.contains(" FLOAT8 ")
                || context.contains(" FLOAT8_E5M2 ");
        if (compiledEntries == 0
                && Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.NATIVE_CPU
                && (dtypeDeclined || context.contains(" commitFlag="))) {
            // On host CPU under AUTO, OpenVINO/oneDNN Graph do not support DOUBLE, FP8, or the in-place commit form
            // (OpenVINO has no writtenInputsBeforeOutputs), and ADR-0142 intentionally declines lone (1-member)
            // host-chunk segments on Triton CPU/MLX unless pinned (already verified compiled by the *LaneMatchesNative
            // and gatedDeltaRuleCommitFlagIsBitExact cases). Verify explicit replay ran cleanly with the documented
            // decline reasons.
            List<String> decisions = compileDecisions(DspDiagnostics.getJsonReport());
            if (context.contains(" commitFlag=") && !dtypeDeclined) {
                assertTrue(decisions.stream().anyMatch(d -> d.contains(COMMIT_FORM_DECLINE)),
                        context + ": " + opUnderTest + " had no compiled audit entry under AUTO and did not record "
                                + "the commit-form decline. Audits: " + audits + " Compile decisions: " + decisions);
            }
            assertTrue(decisions.stream().anyMatch(d -> d.contains("ADR-0142: a host lane needs at least two members")),
                    context + ": " + opUnderTest + " had no compiled audit entry under AUTO and did not record "
                            + "the ADR-0142 host floor decision. Audits: " + audits + " Compile decisions: " + decisions);
            return;
        }
        assertTrue(compiledEntries > 0, context + ": " + opUnderTest
                + " has no compiled audit entry under AUTO. Audits: " + audits
                + " Compile decisions: " + compileDecisions(DspDiagnostics.getJsonReport()));
    }

    /**
     * True once a segment is compiled by the active GPU lane and replaying -- the
     * {@code KernelSpecLaneRowParityTest#laneCompiledSignal} idiom. Read before and after a call:
     * both true proves that call ran the lane's own artifact rather than the compiling warmup.
     */
    private static boolean compiledLaneReplaying(SameDiff sd) {
        DspHandle handle = sd.dsp();
        if (!handle.isCompiled()) return false;
        for (int i = 0; i < handle.numSegments(); i++) {
            int mode = DspPlanAssertions.getSegmentReplayMode(sd, i);
            if (mode == DspPlanAssertions.REPLAY_MODE_NONE || mode == DspPlanAssertions.REPLAY_MODE_SLOT_BY_SLOT) {
                continue;
            }
            String backend = handle.segmentCompiledBackend(i);
            if (backend != null && (backend.contains("Triton") || backend.contains("Vulkan"))) return true;
        }
        return false;
    }

    /** Same assertion shape as {@code TritonFusedElementwiseChainParityTest#assertTritonExecution}. */
    private static void assertTritonExecution(DspHandle handle, String context, String opUnderTest) {
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        Pattern auditEntry = Pattern.compile(
                "\"opName\":\"" + Pattern.quote(opUnderTest) + "\",\"wasCompiled\":(true|false)");
        int compiledEntries = 0;
        List<String> audits = new ArrayList<>();
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), context + " segment " + i);
            String audit = handle.segmentCompilationAudit(i);
            audits.add(audit);
            Matcher matcher = auditEntry.matcher(audit);
            while (matcher.find()) {
                assertTrue(handle.segmentCompiledBackend(i).contains("Triton")
                                && Boolean.parseBoolean(matcher.group(1)),
                        context + ": " + opUnderTest + " in segment " + i + " was not compiled by Triton. Audit: "
                                + audit + " Compile decisions: " + compileDecisions(DspDiagnostics.getJsonReport()));
                compiledEntries++;
            }
        }
        assertTrue(compiledEntries > 0, context + ": " + opUnderTest
                + " has no Triton compilation audit entry. Audits: " + audits
                + " Compile decisions: " + compileDecisions(DspDiagnostics.getJsonReport()));
    }

    /**
     * Same audit shape as {@link #assertTritonExecution}, attributed to the Vulkan lane instead --
     * this is the acceptance gate for the Vulkan PARENT-APPLY hook (registerFusedEmitter +
     * StructuredComputeToSpirv switch arm) the same way {@link #assertTritonExecution} already is
     * for the Triton admission hook.
     */
    private static void assertVulkanExecution(DspHandle handle, String context, String opUnderTest) {
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        Pattern auditEntry = Pattern.compile(
                "\"opName\":\"" + Pattern.quote(opUnderTest) + "\",\"wasCompiled\":(true|false)");
        int compiledEntries = 0;
        List<String> audits = new ArrayList<>();
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), context + " segment " + i);
            String audit = handle.segmentCompilationAudit(i);
            audits.add(audit);
            Matcher matcher = auditEntry.matcher(audit);
            while (matcher.find()) {
                assertTrue(handle.segmentCompiledBackend(i).contains("Vulkan")
                                && Boolean.parseBoolean(matcher.group(1)),
                        context + ": " + opUnderTest + " in segment " + i + " was not compiled by Vulkan. Audit: "
                                + audit);
                compiledEntries++;
            }
        }
        assertTrue(compiledEntries > 0, context + ": " + opUnderTest
                + " has no Vulkan compilation audit entry. Audits: " + audits);
    }

    /**
     * The report's compile decisions in event order, each placement decline reassembled from its parts 1..n into one
     * "seg[a-b] placed on X: no graph backend admitted the range: <reasons>" entry with the JSON escapes undone.
     */
    private static List<String> compileDecisions(String diagnosticJson) {
        List<String> decisions = new ArrayList<>();
        if (diagnosticJson == null) return decisions;
        Matcher matcher = COMPILE_DECISION.matcher(diagnosticJson);
        StringBuilder placement = null;
        while (matcher.find()) {
            if (matcher.group(7) != null) {
                decisions.add(unescapeJson(matcher.group(7)));
                continue;
            }
            int part = Integer.parseInt(matcher.group(4));
            int parts = Integer.parseInt(matcher.group(5));
            if (part == 1) {
                placement = new StringBuilder("seg[").append(matcher.group(1)).append('-').append(matcher.group(2))
                        .append("] placed on ").append(matcher.group(3)).append(": no graph backend admitted the range: ");
            }
            if (placement == null) continue;  // a part whose earlier parts left the ring
            placement.append(unescapeJson(matcher.group(6)));
            if (part == parts) {
                decisions.add(placement.toString());
                placement = null;
            }
        }
        return decisions;
    }

    private static String unescapeJson(String escaped) {
        StringBuilder out = new StringBuilder(escaped.length());
        for (int i = 0; i < escaped.length(); i++) {
            char c = escaped.charAt(i);
            if (c == '\\' && i + 1 < escaped.length()) {
                char next = escaped.charAt(++i);
                out.append(next == 'n' ? '\n' : next);
            } else {
                out.append(c);
            }
        }
        return out.toString();
    }

    // ------------------------------------------------------------------
    // rwkv_wkv6 / rwkv_wkv7
    // ------------------------------------------------------------------

    // rwkv_wkv6/rwkv_wkv7 feed td/w directly into the state update
    // (RecurrentScanContract.h's decayPerRow) with no device exp()/log() call inside the op
    // itself (helpers/{cpu,cuda}/rwkv_wkv.{cpp,cu} never call a transcendental). Both rows round
    // every intermediate back to the row's storage dtype every step
    // (RecurrentScanComputePolicy::NATIVE_STORAGE), so the lane's fold order is native's and the
    // comparison is bit-exact (assertMatchesNative), unless the catalog declares a bound for the row.

    /**
     * {@code sd.nn().rwkvWkv6(k, v, r, tf, td, state)}; k=v=r=td=[B,T,H,S], tf=[H,S],
     * state=[B,H,S,S]; outputs y=[B,T,H,S], stateOut=[B,H,S,S]. td is REQUIRED to be a per-row
     * vector (RecurrentScanContract's decayPerRow), unlike mamba2_ssm/gated_delta_rule's single
     * shared scalar decay; tf is an output-only additive bonus (hasOutputBonus) that never
     * participates in the state update itself.
     */
    private static void buildRwkvWkv6(SameDiff sd, DataType dtype, int B, int T, int H, int S) {
        SDVariable k = sd.placeHolder("k", dtype, B, T, H, S);
        SDVariable v = sd.placeHolder("v", dtype, B, T, H, S);
        SDVariable r = sd.placeHolder("r", dtype, B, T, H, S);
        SDVariable tf = sd.placeHolder("tf", dtype, H, S);
        SDVariable td = sd.placeHolder("td", dtype, B, T, H, S);
        SDVariable state = sd.placeHolder("state", dtype, B, H, S, S);
        SDVariable[] out = sd.nn().rwkvWkv6(k, v, r, tf, td, state);
        sd.updateVariableNameAndReference(out[0], "y");
        sd.updateVariableNameAndReference(out[1], "stateOut");
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE", "FLOAT8", "FLOAT8_E5M2"})
    void rwkvWkv6LaneMatchesNative(DataType dtype) {
        runRwkvWkv6Case(dtype, 1, Route.LANE);
        runRwkvWkv6Case(dtype, LONG_T, Route.LANE);
    }

    @ParameterizedTest(name = "AUTO {0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE", "FLOAT8", "FLOAT8_E5M2"})
    void rwkvWkv6AutoCompilesAndMatchesNative(DataType dtype) {
        runRwkvWkv6Case(dtype, 1, Route.AUTO);
        runRwkvWkv6Case(dtype, LONG_T, Route.AUTO);
    }

    private void runRwkvWkv6Case(DataType dtype, int T, Route route) {
        final int B = 2, H = 3, S = 4;
        NativeOps nativeOps = Nd4j.getNativeOps();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        final boolean previousSectionFusion = Nd4j.getEnvironment().tritonSectionFusion();
        final boolean previousFusionScoring = Nd4j.getEnvironment().tritonFusionScoring();
        final boolean previousTf32 = Nd4j.getEnvironment().tritonTf32Enabled();
        final int previousMask = nativeOps.dspDiagGetEnabledMask();
        final int previousLevel = nativeOps.dspDiagGetLevel();
        try (SameDiff reference = SameDiff.create(); SameDiff sd = SameDiff.create()) {
            reference.setDspAutoCompileEnabled(false);
            reference.setDspNativeAutoCompileEnabled(false);
            buildRwkvWkv6(reference, dtype, B, T, H, S);

            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setTritonFusionScoring(false);
            Nd4j.getEnvironment().setTritonTf32Enabled(false);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.BACKEND);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            buildRwkvWkv6(sd, dtype, B, T, H, S);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String context = route + " " + dtype + " rwkv_wkv6 T=" + T;
            selectRoute(sd, route, context);
            try (INDArray k = ramp(dtype, new long[]{B, T, H, S}, -0.4, 0.013);
                 INDArray v = ramp(dtype, new long[]{B, T, H, S}, 0.25, 0.019);
                 INDArray r = ramp(dtype, new long[]{B, T, H, S}, -0.2, 0.011);
                 INDArray tf = ramp(dtype, new long[]{H, S}, 0.1, 0.02);
                 // td is multiplied directly into state every step with no per-step exp(); kept
                 // within [0.85, 0.94] across all B*T*H*S elements so a 17-step recurrence never
                 // blows up or decays to a degenerate zero on any lane/dtype.
                 INDArray td = ramp(dtype, new long[]{B, T, H, S}, 0.85, 0.0002);
                 INDArray state = ramp(dtype, new long[]{B, H, S, S}, -0.1, 0.007)) {
                Map<String, INDArray> inputs = Map.of("k", k, "v", v, "r", r, "tf", tf, "td", td, "state", state);
                Map<String, INDArray> expected = reference.output(inputs, "y", "stateOut");
                int executedRuns = 0;
                boolean laneReplaying = compiledLaneReplaying(sd);
                for (int run = 0; run < LANE_RUNS; run++) {
                    String runContext = context + " run " + run;
                    if (run >= 2) {
                        v.addi(0.03125);
                        expected = reference.output(inputs, "y", "stateOut");
                    }
                    boolean replayingBeforeThisCall = laneReplaying;
                    Map<String, INDArray> actual = sd.output(inputs, "y", "stateOut");
                    laneReplaying = compiledLaneReplaying(sd);
                    if (replayingBeforeThisCall && laneReplaying) executedRuns++;
                    assertMatchesNative(sd, route, runContext, "y", "rwkv_wkv6", expected.get("y"), actual.get("y"),
                            dtype);
                    assertMatchesNative(sd, route, runContext, "stateOut", "rwkv_wkv6", expected.get("stateOut"),
                            actual.get("stateOut"), dtype);
                }
                assertRouteExecution(sd, route, context, "rwkv_wkv6", executedRuns);
            }
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            DspDiagnostics.setCategories(previousMask);
            Nd4j.getEnvironment().setTritonTf32Enabled(previousTf32);
            Nd4j.getEnvironment().setTritonFusionScoring(previousFusionScoring);
            Nd4j.getEnvironment().setTritonSectionFusion(previousSectionFusion);
            Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * {@code sd.nn().rwkvWkv7(r, w, k, v, a, b, state)}; r=w=k=v=a=b=[B,T,H,S],
     * state=[B,H,S,S]; outputs y=[B,T,H,S], stateOut=[B,H,S,S]. a feeds the independent
     * state-feeding pre-reduction sa[c] = fold_i(a[i] * state_pre[i, c])
     * (RecurrentScanContract's hasStateFeedReduce) and b scales sa back into the second update
     * term (hasSecondUpdateTerm); unlike rwkv_wkv6 the output reads state_post, not state_pre.
     */
    private static void buildRwkvWkv7(SameDiff sd, DataType dtype, int B, int T, int H, int S) {
        SDVariable r = sd.placeHolder("r", dtype, B, T, H, S);
        SDVariable w = sd.placeHolder("w", dtype, B, T, H, S);
        SDVariable k = sd.placeHolder("k", dtype, B, T, H, S);
        SDVariable v = sd.placeHolder("v", dtype, B, T, H, S);
        SDVariable a = sd.placeHolder("a", dtype, B, T, H, S);
        SDVariable b = sd.placeHolder("b", dtype, B, T, H, S);
        SDVariable state = sd.placeHolder("state", dtype, B, H, S, S);
        SDVariable[] out = sd.nn().rwkvWkv7(r, w, k, v, a, b, state);
        sd.updateVariableNameAndReference(out[0], "y");
        sd.updateVariableNameAndReference(out[1], "stateOut");
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE", "FLOAT8", "FLOAT8_E5M2"})
    void rwkvWkv7LaneMatchesNative(DataType dtype) {
        runRwkvWkv7Case(dtype, 1, Route.LANE);
        runRwkvWkv7Case(dtype, LONG_T, Route.LANE);
    }

    @ParameterizedTest(name = "AUTO {0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE", "FLOAT8", "FLOAT8_E5M2"})
    void rwkvWkv7AutoCompilesAndMatchesNative(DataType dtype) {
        runRwkvWkv7Case(dtype, 1, Route.AUTO);
        runRwkvWkv7Case(dtype, LONG_T, Route.AUTO);
    }

    private void runRwkvWkv7Case(DataType dtype, int T, Route route) {
        final int B = 2, H = 3, S = 4;
        NativeOps nativeOps = Nd4j.getNativeOps();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        final boolean previousSectionFusion = Nd4j.getEnvironment().tritonSectionFusion();
        final boolean previousFusionScoring = Nd4j.getEnvironment().tritonFusionScoring();
        final boolean previousTf32 = Nd4j.getEnvironment().tritonTf32Enabled();
        final int previousMask = nativeOps.dspDiagGetEnabledMask();
        final int previousLevel = nativeOps.dspDiagGetLevel();
        try (SameDiff reference = SameDiff.create(); SameDiff sd = SameDiff.create()) {
            reference.setDspAutoCompileEnabled(false);
            reference.setDspNativeAutoCompileEnabled(false);
            buildRwkvWkv7(reference, dtype, B, T, H, S);

            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setTritonFusionScoring(false);
            Nd4j.getEnvironment().setTritonTf32Enabled(false);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.BACKEND);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            buildRwkvWkv7(sd, dtype, B, T, H, S);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String context = route + " " + dtype + " rwkv_wkv7 T=" + T;
            selectRoute(sd, route, context);
            try (INDArray r = ramp(dtype, new long[]{B, T, H, S}, -0.2, 0.011);
                 // w is multiplied directly into state every step with no per-step exp(); kept
                 // within [0.85, 0.94] for the same blow-up-avoidance reason as rwkv_wkv6's td.
                 INDArray w = ramp(dtype, new long[]{B, T, H, S}, 0.85, 0.0002);
                 INDArray k = ramp(dtype, new long[]{B, T, H, S}, -0.4, 0.013);
                 INDArray v = ramp(dtype, new long[]{B, T, H, S}, 0.25, 0.019);
                 // a feeds sa[c] = fold_i(a[i] * state_pre[i, c]) and b scales sa back into the
                 // state update (b * sa); both kept small so the second update term never
                 // dominates/destabilizes the primary w*state + k(x)v term over 17 steps.
                 INDArray a = ramp(dtype, new long[]{B, T, H, S}, -0.05, 0.0003);
                 INDArray b = ramp(dtype, new long[]{B, T, H, S}, 0.05, 0.0003);
                 INDArray state = ramp(dtype, new long[]{B, H, S, S}, -0.1, 0.007)) {
                Map<String, INDArray> inputs = Map.of("r", r, "w", w, "k", k, "v", v, "a", a, "b", b, "state", state);
                Map<String, INDArray> expected = reference.output(inputs, "y", "stateOut");
                int executedRuns = 0;
                boolean laneReplaying = compiledLaneReplaying(sd);
                for (int run = 0; run < LANE_RUNS; run++) {
                    String runContext = context + " run " + run;
                    if (run >= 2) {
                        v.addi(0.03125);
                        expected = reference.output(inputs, "y", "stateOut");
                    }
                    boolean replayingBeforeThisCall = laneReplaying;
                    Map<String, INDArray> actual = sd.output(inputs, "y", "stateOut");
                    laneReplaying = compiledLaneReplaying(sd);
                    if (replayingBeforeThisCall && laneReplaying) executedRuns++;
                    assertMatchesNative(sd, route, runContext, "y", "rwkv_wkv7", expected.get("y"), actual.get("y"),
                            dtype);
                    assertMatchesNative(sd, route, runContext, "stateOut", "rwkv_wkv7", expected.get("stateOut"),
                            actual.get("stateOut"), dtype);
                }
                assertRouteExecution(sd, route, context, "rwkv_wkv7", executedRuns);
            }
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            DspDiagnostics.setCategories(previousMask);
            Nd4j.getEnvironment().setTritonTf32Enabled(previousTf32);
            Nd4j.getEnvironment().setTritonFusionScoring(previousFusionScoring);
            Nd4j.getEnvironment().setTritonSectionFusion(previousSectionFusion);
            Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ------------------------------------------------------------------
    // Regression: mamba2_ssm / gated_delta_rule programs are unchanged by the
    // RWKV_WKV6/RWKV_WKV7 additions to RecurrentScanContract/RecurrentScanExpansion.
    // ------------------------------------------------------------------

    /**
     * RWKV_WKV6/RWKV_WKV7 share the same KernelSpecRegistry, RecurrentScanContract decode
     * (describeRecurrentScanContractFromShapes) and central lane
     * dispatch as mamba2_ssm/gated_delta_rule. Every new RecurrentScanProgram field
     * (decayPerRow, hasStateFeedReduce, hasSecondUpdateTerm, hasOutputBonus,
     * outputReadsPreUpdateState) defaults false/off, so mamba2_ssm/gated_delta_rule's
     * generated programs must stay byte-identical. This runs mamba2_ssm and gated_delta_rule
     * to the exact same tolerance/bit-exact bar as their own dedicated tests above, interleaved
     * with rwkv_wkv6/rwkv_wkv7 compiles+executes in the same process, so a shared-registry
     * regression (a stale KernelSpec row, a RWKV-only field leaking into the shared contract
     * decode) cannot hide behind running the suites separately.
     */
    @Test
    void recurrentScanExistingRowsUnaffectedByRwkvRows() {
        final DataType dtype = DataType.FLOAT;
        runMamba2SsmCase(dtype, 1, Route.LANE);
        runRwkvWkv6Case(dtype, 1, Route.LANE);
        runGatedDeltaRuleCase(dtype, 1, 1, null, Route.LANE);
        runRwkvWkv7Case(dtype, 1, Route.LANE);
        runMamba2SsmCase(dtype, LONG_T, Route.LANE);
        runGatedDeltaRuleCase(dtype, LONG_T, LONG_T, null, Route.LANE);
    }
}
