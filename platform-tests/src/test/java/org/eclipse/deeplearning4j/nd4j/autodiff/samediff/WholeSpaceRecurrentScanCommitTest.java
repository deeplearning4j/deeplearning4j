/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * gated_delta_rule's in-place commit form (iArg 0 == 1, the INT32 flag its last input) on a whole-space lane: the
 * tensorized region writes the whole stateIn once, {@code stateIn <- select(flag, F, L)} (ScanTemplates.h, ADR-0141 W),
 * admitted only on a lane whose executor lands each result after the slot before it that wrote the same buffer
 * ({@code kernelspec::wholeSpacePublishOrder}: last writer, {@code LaneTableTraits::writtenInputsBeforeOutputs} within
 * one slot).
 *
 * <ul>
 *   <li>{@link #mlxThroughDspCommitMatchesNative}: MLX through DSP (the lane has no eager executor), stateIn and stateOut
 *       never aliased there (DSP colouring and copy publication), at flag 0 and 1, against plain native execution, with
 *       the admission evidence that the segment was emitted on MLX. MLX runs on nd4j-native built with
 *       {@code -Dlibnd4j.mlx=ON} (its CPU backend, the static libmlx this artifact links); {@link LaneUnderTest#requireRunnable}
 *       fails the case in that artifact's batch when the lane cannot run and skips it, with its reason, elsewhere.</li>
 *   <li>{@link #mlxViewOfStateInBeforeCommitLandsByLastWriter}: the cross-slot case. One MLX range holds an earlier
 *       view slot whose output IS stateIn's buffer and the later commit that writes stateIn; only the last-writer order
 *       leaves native's value in that buffer.</li>
 *   <li>{@link #tpuEagerAliasedCommitLandsStateOutLast}: the aliased case, on the TPU artifact (TpuEagerExecutor, the
 *       one eager whole-space executor): stateIn and stateOut ONE array, at flag 0 and 1, must hold what the same lane's
 *       unaliased call leaves in stateOut. Evidence from the TPU VM job (run-tpu-smoke-tests.yml); elsewhere it is skipped
 *       with the lane's own reason.</li>
 * </ul>
 * Computed values (y, stateOut, a committed stateIn) are VALUE_COMPUTE and are held to the lane's declared parity
 * ({@link KernelCatalogComparison#assertLaneMatchesNative}); a stateIn the commit leaves alone at flag 0 is a kept
 * value and must keep its bits.
 */
class WholeSpaceRecurrentScanCommitTest {

    private static final int BATCH = 2, HEADS = 4, DK = 4, DV = 5, SEQ = 9;
    private static final String ROW = "gated_delta_rule";

    @ParameterizedTest(name = "flag={0}")
    @ValueSource(ints = {0, 1})
    void mlxThroughDspCommitMatchesNative(int flag) {
        LaneUnderTest lane = LaneUnderTest.MLX;
        lane.requireRunnable();
        assertTrue(lane.takes(ROW, DataType.FLOAT), "MLX/gated_delta_rule/FLOAT must be served: "
                + lane.coverageVerdict(ROW, DataType.FLOAT) + " " + lane.coverageCause(ROW, DataType.FLOAT));
        Random rng = new Random(20261128L + flag);
        INDArray q = random(rng, 0.2f, BATCH, SEQ, HEADS, DK);
        INDArray k = random(rng, 0.2f, BATCH, SEQ, HEADS, DK);
        INDArray v = random(rng, 0.2f, BATCH, SEQ, HEADS, DV);
        INDArray beta = random(rng, 0.2f, BATCH, SEQ, HEADS).addi(0.3);
        INDArray gate = random(rng, 0.1f, BATCH, SEQ, HEADS).subi(0.1);
        INDArray state = random(rng, 0.2f, BATCH, HEADS, DK, DV);
        INDArray length = Nd4j.scalar(DataType.INT64, (long) SEQ);
        INDArray commit = Nd4j.scalar(DataType.INT, flag);
        final String[] names = {"y", "stateOut"};
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create();
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | lane.proofDiagnosticCategories())) {
            reference.setDspAutoCompileEnabled(false);
            reference.setDspNativeAutoCompileEnabled(false);
            build(reference, false);
            INDArray referenceState = state.dup();
            Map<String, INDArray> expected = reference.output(inputs(q, k, v, beta, gate, referenceState, length, commit),
                    names);

            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            build(sd, false);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            INDArray laneState = state.dup();
            Map<String, INDArray> laneInputs = inputs(q, k, v, beta, gate, laneState, length, commit);
            String context = lane + ":gated_delta_rule:commit:flag=" + flag;
            Map<String, INDArray> actual = lane.executeInLane(sd, () -> sd.output(laneInputs, names), context);
            assertValues(lane, context + " y", expected.get("y"), actual.get("y"));
            assertValues(lane, context + " stateOut", expected.get("stateOut"), actual.get("stateOut"));
            assertStateIn(lane, context, flag, state, referenceState, laneState);
            lane.assertEmittedInLane(sd.dsp(), ROW, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * The cross-slot case of the landing order (ADR-0141 "Written inputs land before outputs": by last writer). One MLX
     * range holds a view slot over the external stateIn ({@code state_view = reshape(state_in)}, an output that IS
     * stateIn's buffer) and, after it, the commit that writes stateIn. Native runs them in that order, so the buffer
     * ends holding what the commit left (F at flag 1, the loaded L at flag 0), and the view, being that buffer, reads the
     * same. The range lands two results through the one buffer: the view's value (L, the reshape of stateIn as loaded)
     * and the written stateIn. Only landing them by last writer, the view's slot before the commit's, leaves native's
     * value. A kind-global order that lands written inputs first leaves L at flag 1.
     *
     * <p>{@code beta_in = beta + sum(state_view) * zero} makes the commit read the view, so the view's slot comes before
     * it in the range. {@code zero} is a placeholder fed 0 rather than a constant, so the optimizer cannot fold the
     * product away (AlgebraicOptimizations.MultiplyZero). The sum is finite, so the product is a signed zero and
     * {@code beta + ±0} is beta exactly.
     */
    @ParameterizedTest(name = "flag={0}")
    @ValueSource(ints = {0, 1})
    void mlxViewOfStateInBeforeCommitLandsByLastWriter(int flag) {
        LaneUnderTest lane = LaneUnderTest.MLX;
        lane.requireRunnable();
        assertTrue(lane.takes(ROW, DataType.FLOAT), "MLX/gated_delta_rule/FLOAT must be served: "
                + lane.coverageVerdict(ROW, DataType.FLOAT) + " " + lane.coverageCause(ROW, DataType.FLOAT));
        Random rng = new Random(20261130L + flag);
        INDArray q = random(rng, 0.2f, BATCH, SEQ, HEADS, DK);
        INDArray k = random(rng, 0.2f, BATCH, SEQ, HEADS, DK);
        INDArray v = random(rng, 0.2f, BATCH, SEQ, HEADS, DV);
        INDArray beta = random(rng, 0.2f, BATCH, SEQ, HEADS).addi(0.3);
        INDArray gate = random(rng, 0.1f, BATCH, SEQ, HEADS).subi(0.1);
        INDArray state = random(rng, 0.2f, BATCH, HEADS, DK, DV);
        INDArray length = Nd4j.scalar(DataType.INT64, (long) SEQ);
        INDArray commit = Nd4j.scalar(DataType.INT, flag);
        INDArray zero = Nd4j.scalar(DataType.FLOAT, 0.0f);
        final String[] names = {"y", "stateOut", "state_view"};
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create();
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | lane.proofDiagnosticCategories())) {
            reference.setDspAutoCompileEnabled(false);
            reference.setDspNativeAutoCompileEnabled(false);
            build(reference, true);
            INDArray referenceState = state.dup();
            Map<String, INDArray> referenceInputs = inputs(q, k, v, beta, gate, referenceState, length, commit);
            referenceInputs.put("zero", zero);
            Map<String, INDArray> expected = reference.output(referenceInputs, names);

            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            build(sd, true);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            INDArray laneState = state.dup();
            Map<String, INDArray> laneInputs = inputs(q, k, v, beta, gate, laneState, length, commit);
            laneInputs.put("zero", zero);
            String context = lane + ":gated_delta_rule:commit-after-view:flag=" + flag;
            Map<String, INDArray> actual = lane.executeInLane(sd, () -> sd.output(laneInputs, names), context);
            assertValues(lane, context + " y", expected.get("y"), actual.get("y"));
            assertValues(lane, context + " stateOut", expected.get("stateOut"), actual.get("stateOut"));
            // The view and stateIn are one buffer; both must hold what native's last writer, the commit, left there.
            assertStateIn(lane, context, flag, state, referenceState, laneState);
            assertValues(lane, context + " state_view (stateIn's buffer)", expected.get("state_view"),
                    actual.get("state_view"));
            String report = DspDiagnostics.getJsonReport();
            lane.assertEmittedInLane(sd.dsp(), ROW, report, context);
            lane.assertEmittedInLane(sd.dsp(), "reshape", report, context
                    + " (the view slot must be emitted on MLX ahead of the commit, or this is not the cross-slot case)");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "flag={0}")
    @ValueSource(ints = {0, 1})
    void tpuEagerAliasedCommitLandsStateOutLast(int flag) {
        LaneUnderTest lane = LaneUnderTest.TPU;
        lane.requireRunnable();
        Random rng = new Random(20261129L + flag);
        INDArray q = random(rng, 0.2f, BATCH, SEQ, HEADS, DK);
        INDArray k = random(rng, 0.2f, BATCH, SEQ, HEADS, DK);
        INDArray v = random(rng, 0.2f, BATCH, SEQ, HEADS, DV);
        INDArray beta = random(rng, 0.2f, BATCH, SEQ, HEADS).addi(0.3);
        INDArray gate = random(rng, 0.1f, BATCH, SEQ, HEADS).subi(0.1);
        INDArray state = random(rng, 0.2f, BATCH, HEADS, DK, DV);
        INDArray length = Nd4j.scalar(DataType.INT64, (long) SEQ);
        INDArray commit = Nd4j.scalar(DataType.INT, flag);

        // Unaliased: stateOut is the final state F whatever the landing order.
        INDArray separateIn = state.dup();
        INDArray separateY = Nd4j.create(DataType.FLOAT, BATCH, SEQ, HEADS, DV);
        INDArray separateOut = Nd4j.create(DataType.FLOAT, BATCH, HEADS, DK, DV);
        GatedDeltaRule separate = new GatedDeltaRule(q, k, v, beta, gate, separateIn, length, commit);
        separate.addOutputArgument(separateY, separateOut);
        Nd4j.exec(separate);

        // Aliased: stateIn IS stateOut. W lands stateIn <- select(flag, F, L) first, then stateOut <- F.
        INDArray aliased = state.dup();
        INDArray aliasedY = Nd4j.create(DataType.FLOAT, BATCH, SEQ, HEADS, DV);
        GatedDeltaRule inPlace = new GatedDeltaRule(q, k, v, beta, gate, aliased, length, commit);
        inPlace.addOutputArgument(aliasedY, aliased);
        Nd4j.exec(inPlace);

        String context = "TPU eager gated_delta_rule commit flag=" + flag;
        assertValues(lane, context + " y", separateY, aliasedY);
        assertValues(lane, context + " aliased stateIn/stateOut holds F", separateOut, aliased);
        if (flag == 1) assertValues(lane, context + " unaliased stateIn committed", separateOut, separateIn);
        else assertBits(context + " unaliased stateIn untouched", state, separateIn);
    }

    /**
     * stateIn after the call. At flag 1 it holds the committed final state, a computed value held to the lane's parity
     * against native's. At flag 0 the commit keeps it, so it keeps its own bits, and native kept them too.
     */
    private static void assertStateIn(LaneUnderTest lane, String context, int flag, INDArray loaded,
                                      INDArray referenceState, INDArray laneState) {
        if (flag == 1) {
            assertValues(lane, context + " stateIn committed", referenceState, laneState);
        } else {
            assertBits(context + " native stateIn untouched at flag 0", loaded, referenceState);
            assertBits(context + " stateIn untouched at flag 0", loaded, laneState);
        }
    }

    private static void build(SameDiff sd, boolean viewBeforeCommit) {
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, BATCH, SEQ, HEADS, DK);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, BATCH, SEQ, HEADS, DK);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, BATCH, SEQ, HEADS, DV);
        SDVariable beta = sd.placeHolder("beta", DataType.FLOAT, BATCH, SEQ, HEADS);
        SDVariable gate = sd.placeHolder("gate", DataType.FLOAT, BATCH, SEQ, HEADS);
        SDVariable state = sd.placeHolder("state_in", DataType.FLOAT, BATCH, HEADS, DK, DV);
        SDVariable len = sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable flag = sd.placeHolder("commit_flag", DataType.INT);
        SDVariable betaIn = beta;
        if (viewBeforeCommit) {
            SDVariable zero = sd.placeHolder("zero", DataType.FLOAT);
            SDVariable view = sd.reshape("state_view", state, (long) BATCH * HEADS, DK, DV);
            betaIn = beta.add(view.sum().mul(zero));
        }
        SDVariable[] out = new GatedDeltaRule(sd, q, k, v, betaIn, gate, state, len, flag).outputVariables();
        sd.updateVariableNameAndReference(out[0], "y");
        sd.updateVariableNameAndReference(out[1], "stateOut");
    }

    private static Map<String, INDArray> inputs(INDArray q, INDArray k, INDArray v, INDArray beta, INDArray gate,
                                                INDArray state, INDArray length, INDArray commit) {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("q", q);
        inputs.put("k", k);
        inputs.put("v", v);
        inputs.put("beta", beta);
        inputs.put("gate", gate);
        inputs.put("state_in", state);
        inputs.put("actual_sequence_length", length);
        inputs.put("commit_flag", commit);
        return inputs;
    }

    private static INDArray random(Random rng, float scale, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) values[i] = (rng.nextFloat() * 2f - 1f) * scale;
        return Nd4j.create(values, shape, 'c');
    }

    /** A VALUE_COMPUTE result against native's: the lane's declared parity for gated_delta_rule. */
    private static void assertValues(LaneUnderTest lane, String what, INDArray expected, INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType(), what + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        KernelCatalogComparison.assertLaneMatchesNative(lane, List.of(ROW), what, expected.dup('c'), actual.dup('c'));
    }

    /** A kept value: the bits it was loaded with. */
    private static void assertBits(String what, INDArray expected, INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType(), what + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        float[] e = expected.dup('c').data().asFloat();
        float[] a = actual.dup('c').data().asFloat();
        for (int i = 0; i < e.length; i++) {
            assertEquals(Float.floatToRawIntBits(e[i]), Float.floatToRawIntBits(a[i]),
                    what + ": element " + i + " expected " + e[i] + " got " + a[i]);
        }
    }
}
