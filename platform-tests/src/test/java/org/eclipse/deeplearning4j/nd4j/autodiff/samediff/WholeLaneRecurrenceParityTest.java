/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.DynamicRnn;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.StaticRnn;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMActivations;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRuleWithPrefix;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The carried recurrence kinds on the whole-presentation lanes: RECURRENT_SCAN (gated_delta_rule,
 * gated_delta_rule_with_prefix) and the dense recurrences (lstmLayer, gru, static_rnn, dynamic_rnn),
 * each against plain native execution (typed ops through an {@link OpContext}, platform helpers
 * disabled) while {@link SameDiff#setGraphExecutionMode} forces the lane under test.
 *
 * <p>A whole-tensor lane has no per-invocation carried state: it runs these programs as the
 * tensorized carried region (TensorizedCarriedRegion.h, CarriedStageHooks.h's TensorizedRegion), every
 * independent invocation at once as the elements of an iteration domain, the recurrent state and every
 * output the program scatters into as functional loop-carried tensors. The program is the ONE central
 * template of the family (ScanTemplates.h, DenseRecurrenceTemplates.h), so the operation order and the
 * accumulation type are native's: every row, the dense recurrences included, is held to raw bits
 * (ADR-0184, decision 5).
 *
 * <p>Four things are pinned here:
 * <ul>
 *   <li>{@link #wholeLaneServesTheRecurrenceRow}: the census no longer answers these rows with a
 *       presentation decline (the whole-tensor lane that declares the provider admits them);</li>
 *   <li>the RECURRENT_SCAN rows at group 1 and group 2 (the value head split into query head and group
 *       member in the iteration domain), with an actual length shorter than the sequence (the live
 *       gate), and a sequence long enough to be cut into stages on a lane that unrolls its loop;</li>
 *   <li>the dense recurrences in every direction (forward, backward, bidirectional SUM / CONCAT /
 *       EXTRA_DIM), with and without a per-batch seqLen / maxTimeStep operand (the SELECT the lane's
 *       SEQ_LEN_MASK answer asks), likewise long enough to be cut into stages;</li>
 *   <li>a case the lane does not take at a dtype (a lane-level type fact, never the presentation) is
 *       skipped, never failed; FLOAT is required of every lane.</li>
 * </ul>
 */
class WholeLaneRecurrenceParityTest {

    private static final long SEED = 20261118L;

    /** The whole-tensor lanes that declare a TensorizedCarriedRegionProvider and that a test can force:
     *  MLX (the CPU/native artifact), TPU (StableHLO) and OpenVINO (a delegation lane, ADR-0184: the central
     *  carried-region composition translated onto the opset's Loop, ScatterUpdate, Gather and Select, so the
     *  recurrent rows are served by the vendor ops with no native region inside the island). */
    private static final LaneUnderTest[] WHOLE_LANES = {LaneUnderTest.MLX, LaneUnderTest.TPU, LaneUnderTest.OPENVINO};

    private static final DataType[] FLOATS = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};

    /** The rows this suite requires a whole-tensor lane to serve (a FLOAT cell is CENTRAL_TYPED_ADMISSION). */
    private static final String[] SERVED_ROWS = {
            "gated_delta_rule", "gated_delta_rule_with_prefix", "lstmLayer", "gru", "static_rnn", "dynamic_rnn"};

    /** Every row of the two kinds: none may be answered with the whole-tensor lane's missing-provider decline. */
    private static final String[] RECURRENCE_ROWS = {
            "gated_delta_rule", "gated_delta_rule_with_prefix", "mamba2_ssm", "rwkv_wkv6", "rwkv_wkv7",
            "lstmLayer", "gru", "static_rnn", "dynamic_rnn"};

    /** CarriedStageHooks.h laneReason: what a whole-tensor lane without the provider answers. */
    private static final String NO_TENSORIZED_REGION = "declares no TensorizedCarriedRegionProvider";

    private static final long SHORT_TIME = 4;

    /** Long enough to be cut into stages on a lane that unrolls its loop into the graph it traces (MLX traces
     *  256 rounds; a gated_delta_rule round weighs its Dk = 4 rows and a dense step its input + hidden
     *  contraction terms): 130 steps are three stages of the recurrent scan, 40 steps at least two of every
     *  dense recurrence. A lane with a device loop runs them as one. */
    private static final int STAGE_CROSSING_SCAN_STEPS = 130;
    private static final long STAGE_CROSSING_TIME = 40;

    private static final LSTMDirectionMode[] DIRECTIONS = {
            LSTMDirectionMode.FWD, LSTMDirectionMode.BWD, LSTMDirectionMode.BIDIR_SUM,
            LSTMDirectionMode.BIDIR_CONCAT, LSTMDirectionMode.BIDIR_EXTRA_DIM};

    private enum ElmanOp { STATIC_RNN, DYNAMIC_RNN }

    // ------------------------------------------------------------------
    // census: the rows are served, not declined by the presentation
    // ------------------------------------------------------------------

    static Stream<Arguments> censusCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : WHOLE_LANES)
            for (String row : RECURRENCE_ROWS) out.add(Arguments.of(lane, row));
        return out.stream();
    }

    /**
     * The row is a lane row of the whole-tensor lane: no cell of it carries the decline a whole-tensor lane
     * without the tensorized carried region answers ({@code CarriedStageHooks.h laneReason}), and the FLOAT
     * cell of each required row is {@code CENTRAL_TYPED_ADMISSION}, the lane's own compiled emission (a
     * native decline would run the native op).
     */
    @ParameterizedTest(name = "{0}-{1}")
    @MethodSource("censusCases")
    void wholeLaneServesTheRecurrenceRow(LaneUnderTest lane, String row) {
        lane.requireRunnable();
        for (DataType dtype : FLOATS) {
            String cause = lane.coverageCause(row, dtype);
            assertFalse(cause.contains(NO_TENSORIZED_REGION),
                    lane + "/" + row + "/" + dtype + " is declined by the presentation: " + cause);
        }
        boolean required = false;
        for (String served : SERVED_ROWS) required |= served.equals(row);
        if (required) {
            assertTrue(lane.takes(row, DataType.FLOAT),
                    lane + "/" + row + "/FLOAT must be CENTRAL_TYPED_ADMISSION, got "
                            + lane.coverageVerdict(row, DataType.FLOAT) + ": "
                            + lane.coverageCause(row, DataType.FLOAT));
        }
    }

    /** FLOAT is the dtype every lane that takes the row takes; any other dtype the lane does not take is a
     *  lane-level type fact (it runs the native op) and is skipped. */
    private static void requireTaken(LaneUnderTest lane, String row, DataType dtype) {
        lane.requireRunnable();
        boolean taken = lane.takes(row, dtype);
        String why = lane + "/" + row + "/" + dtype + ": " + lane.coverageVerdict(row, dtype) + " "
                + lane.coverageCause(row, dtype);
        if (dtype == DataType.FLOAT) {
            assertTrue(taken, why + " -- a FLOAT cell of this row must be served by the whole-tensor lane");
        }
        assumeTrue(taken, why);
    }

    // ------------------------------------------------------------------
    // RECURRENT_SCAN: gated_delta_rule and gated_delta_rule_with_prefix
    // ------------------------------------------------------------------

    static Stream<Arguments> gatedDeltaRuleCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : WHOLE_LANES)
            for (boolean withPrefix : new boolean[]{false, true})
                for (int group : new int[]{1, 2})
                    for (DataType dtype : FLOATS) {
                        // one step; a full sequence; an actual length shorter than the sequence (the live gate:
                        // y is written for every step, the state advances only while the step is live)
                        out.add(Arguments.of(lane, withPrefix, group, dtype, 1, 1L));
                        out.add(Arguments.of(lane, withPrefix, group, dtype, 17, 17L));
                        out.add(Arguments.of(lane, withPrefix, group, dtype, 17, 10L));
                        if (dtype == DataType.FLOAT || dtype == DataType.DOUBLE) {
                            out.add(Arguments.of(lane, withPrefix, group, dtype, STAGE_CROSSING_SCAN_STEPS,
                                    (long) STAGE_CROSSING_SCAN_STEPS));
                            out.add(Arguments.of(lane, withPrefix, group, dtype, STAGE_CROSSING_SCAN_STEPS,
                                    (long) STAGE_CROSSING_SCAN_STEPS - 30L));
                        }
                    }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-prefix={1}-group={2}-{3}-L{4}-actualLen{5}")
    @MethodSource("gatedDeltaRuleCases")
    void gatedDeltaRuleWholeLaneIsBitExact(LaneUnderTest lane, boolean withPrefix, int group, DataType dtype, int seqLen,
                                           long actualLen) {
        final String row = withPrefix ? "gated_delta_rule_with_prefix" : "gated_delta_rule";
        requireTaken(lane, row, dtype);
        final int batch = 2, heads = 4, dk = 4, dv = 5;
        Nd4j.getRandom().setSeed(SEED + seqLen * 13L + actualLen * 5L + dtype.ordinal() * 101L + group);
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create();
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | DspDiagnostics.GRAPH_REPLAY);
             INDArray q = random(dtype, new long[]{batch, seqLen, heads / group, dk}, 0.2);
             INDArray k = random(dtype, new long[]{batch, seqLen, heads / group, dk}, 0.2);
             INDArray v = random(dtype, new long[]{batch, seqLen, heads, dv}, 0.2);
             INDArray beta = random(dtype, new long[]{batch, seqLen, heads}, 0.2).addi(0.1);
             INDArray gate = random(dtype, new long[]{batch, seqLen, heads}, 0.1).subi(0.1);
             INDArray state = random(dtype, new long[]{batch, heads, dk, dv}, 0.2);
             INDArray length = Nd4j.scalar(DataType.INT64, actualLen)) {
            // Eager, auto-compile-disabled ground truth: the op-by-op native path, never another DSP lane.
            reference.setDspAutoCompileEnabled(false);
            reference.setDspNativeAutoCompileEnabled(false);
            buildGatedDeltaRule(reference, withPrefix, dtype, batch, seqLen, heads, group, dk, dv);
            Map<String, INDArray> inputs = new HashMap<>();
            inputs.put("q", q);
            inputs.put("k", k);
            inputs.put("v", v);
            inputs.put("beta", beta);
            inputs.put("gate", gate);
            inputs.put("state_in", state);
            inputs.put("actual_sequence_length", length);
            final String[] names = withPrefix ? new String[]{"y", "stateOut", "prefix"} : new String[]{"y", "stateOut"};
            Map<String, INDArray> expected = reference.output(inputs, names);

            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            buildGatedDeltaRule(sd, withPrefix, dtype, batch, seqLen, heads, group, dk, dv);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String context = lane + ":" + row + ":" + dtype + ":group=" + group + ":L=" + seqLen
                    + ":actualLen=" + actualLen;
            Map<String, INDArray> actual = lane.executeInLane(sd, () -> sd.output(inputs, names), context);
            assertBitExact(context, "y", expected.get("y"), actual.get("y"), dtype);
            assertBitExact(context, "stateOut", expected.get("stateOut"), actual.get("stateOut"), dtype);
            if (withPrefix) {
                assertEquals(dtype, actual.get("prefix").dataType(), context + ": prefix dtype");
                assertArrayEquals(new long[]{seqLen, batch, heads, dk, dv}, actual.get("prefix").shape(),
                        context + ": time-leading prefix shape");
                // Native writes only the checkpoints t + 1 < clamp(actualLen, 0, L); the tail is unspecified and is
                // not compared as values.
                long effectiveLen = Math.max(0, Math.min((long) seqLen, actualLen));
                int checkpoints = (int) Math.max(0, effectiveLen - 1);
                for (int t = 0; t < checkpoints; t++) {
                    try (INDArray expectedPrefix = expected.get("prefix").slice(t).dup();
                         INDArray actualPrefix = actual.get("prefix").slice(t).dup()) {
                        assertBitExact(context, "prefix[" + t + "]", expectedPrefix, actualPrefix, dtype);
                    }
                }
            }
            lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** y, stateOut (and prefix) under the names the comparison reads them by. q / k carry heads / group heads:
     *  group 2 splits the value head into (query head, group member), the grouped-head index arithmetic of the
     *  tensorized region. */
    private static void buildGatedDeltaRule(SameDiff sd, boolean withPrefix, DataType dtype, int batch, int seqLen,
                                            int heads, int group, int dk, int dv) {
        SDVariable q = sd.placeHolder("q", dtype, batch, seqLen, heads / group, dk);
        SDVariable k = sd.placeHolder("k", dtype, batch, seqLen, heads / group, dk);
        SDVariable v = sd.placeHolder("v", dtype, batch, seqLen, heads, dv);
        SDVariable beta = sd.placeHolder("beta", dtype, batch, seqLen, heads);
        SDVariable gate = sd.placeHolder("gate", dtype, batch, seqLen, heads);
        SDVariable state = sd.placeHolder("state_in", dtype, batch, heads, dk, dv);
        SDVariable len = sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable[] out = withPrefix
                ? new GatedDeltaRuleWithPrefix(sd, q, k, v, beta, gate, state, len).outputVariables()
                : sd.nn().gatedDeltaRule(q, k, v, beta, gate, state, len);
        sd.updateVariableNameAndReference(out[0], "y");
        sd.updateVariableNameAndReference(out[1], "stateOut");
        if (withPrefix) sd.updateVariableNameAndReference(out[2], "prefix");
    }

    private static void assertBitExact(String context, String label, INDArray expected, INDArray actual,
                                       DataType dtype) {
        assertEquals(dtype, actual.dataType(), context + ": " + label + " dtype");
        double[] e = expected.castTo(DataType.DOUBLE).data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).data().asDouble();
        assertEquals(e.length, a.length, context + ": " + label + " length");
        for (int i = 0; i < e.length; i++) {
            assertEquals(Double.doubleToLongBits(e[i]), Double.doubleToLongBits(a[i]),
                    context + ": " + label + " is not bit-exact at " + i);
        }
    }

    // ------------------------------------------------------------------
    // DENSE_RECURRENCE: lstmLayer
    // ------------------------------------------------------------------

    static Stream<Arguments> lstmLayerCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : WHOLE_LANES)
            for (LSTMDirectionMode direction : DIRECTIONS)
                for (DataType dtype : FLOATS) {
                    out.add(Arguments.of(lane, direction, dtype, SHORT_TIME, false));
                    // [0, 2, 4]: a zero-length row (its state holds, its output is zero), a partial row and a
                    // full row -- the live freeze, the dead step's zero and the backward walk's per-batch index
                    if (dtype == DataType.FLOAT) out.add(Arguments.of(lane, direction, dtype, SHORT_TIME, true));
                    if (dtype == DataType.FLOAT || dtype == DataType.DOUBLE)
                        out.add(Arguments.of(lane, direction, dtype, STAGE_CROSSING_TIME, false));
                }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-{1}-{2}-t{3}-mixedSeqLen={4}")
    @MethodSource("lstmLayerCases")
    void lstmLayerWholeLaneMatchesNative(LaneUnderTest lane, LSTMDirectionMode direction, DataType dtype, long time,
                                         boolean mixedSeqLen) {
        requireTaken(lane, "lstmLayer", dtype);
        final boolean bidirectional = direction == LSTMDirectionMode.BIDIR_SUM
                || direction == LSTMDirectionMode.BIDIR_CONCAT || direction == LSTMDirectionMode.BIDIR_EXTRA_DIM;
        final long batch = mixedSeqLen ? 3 : 2, input = 3, hidden = 5;
        Nd4j.getRandom().setSeed(SEED + time * 17L + direction.ordinal() * 7L + dtype.ordinal() * 101L);
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (INDArray x = random(dtype, new long[]{time, batch, input}, 0.6);
             INDArray wx = random(dtype, bidirectional ? new long[]{2, input, 4 * hidden}
                     : new long[]{input, 4 * hidden}, 0.5);
             INDArray wh = random(dtype, bidirectional ? new long[]{2, hidden, 4 * hidden}
                     : new long[]{hidden, 4 * hidden}, 0.5);
             INDArray b = random(dtype, bidirectional ? new long[]{2, 4 * hidden} : new long[]{4 * hidden}, 0.5);
             INDArray seqLen = mixedSeqLen ? Nd4j.createFromArray(0, 2, (int) time) : null;
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | DspDiagnostics.GRAPH_REPLAY)) {
            LSTMLayerConfig config = LSTMLayerConfig.builder()
                    .lstmdataformat(LSTMDataFormat.TNS)
                    .directionMode(direction)
                    .gateAct(LSTMActivations.SIGMOID)
                    .cellAct(LSTMActivations.TANH)
                    .outAct(LSTMActivations.TANH)
                    .retFullSequence(true)
                    .retLastH(true)
                    .retLastC(true)
                    .cellClip(0)
                    .build();
            INDArray[] expected = nativeLstmLayer(x, wx, wh, b, seqLen, config, direction, hidden);
            try {
                InferenceSession.setDynamicShapePlanEnabled(true);
                DspDiagnostics.clear();
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
                // sd.close() closes every array bound through sd.var(): bind copies, the originals are the
                // native reference's and this test's own.
                SDVariable xVar = sd.var("x", x.dup());
                SDVariable wxVar = sd.var("wx", wx.dup());
                SDVariable whVar = sd.var("wh", wh.dup());
                SDVariable bVar = sd.var("b", b.dup());
                LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(wxVar).rWeights(whVar).bias(bVar).build();
                SDVariable[] out;
                if (seqLen != null) {
                    SDVariable seqLenVar = sd.var("seqLen", seqLen.dup());
                    out = sd.rnn().lstmLayer(xVar, null, null, seqLenVar, weights, config);
                } else {
                    out = sd.rnn().lstmLayer(xVar, weights, config);
                }
                sd.setGraphExecutionMode(lane.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                final String[] names = new String[expected.length];
                for (int i = 0; i < expected.length; i++) names[i] = out[i].name();
                String context = lane + ":lstmLayer:" + direction + ":" + dtype + ":t=" + time
                        + ":mixedSeqLen=" + mixedSeqLen;
                Map<String, INDArray> result = lane.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), names), context);
                Supplier<DynamicCustomOp> eagerLstm = () -> {
                    LSTMLayerWeights w = LSTMLayerWeights.builder().iWeights(wx).irWeights(wh).iBias(b).build();
                    return new LSTMLayer(x, null, null, seqLen, w, config);
                };
                for (int i = 0; i < expected.length; i++) {
                    assertMatchesNative(lane, "lstmLayer", expected[i], result.get(names[i]), context + " out=" + i,
                            eagerLstm, i);
                }
                lane.assertEmittedInLane(sd.dsp(), "lstmLayer", DspDiagnostics.getJsonReport(), context);
            } finally {
                for (INDArray e : expected) e.close();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** Helpers-disabled native ground truth through the typed {@link LSTMLayer} op, in native's own output order
     *  (full sequence, lastH, lastC; lstmLayer.cpp's OUTPUT_VARIABLE order). TNS only: the full-sequence shape is
     *  [t, b, h] (FWD, BWD, BIDIR_SUM), [t, b, 2h] (BIDIR_CONCAT) or [t, 2, b, h] (BIDIR_EXTRA_DIM); a bidirectional
     *  last state is [2, b, h]. */
    private static INDArray[] nativeLstmLayer(INDArray x, INDArray wx, INDArray wh, INDArray b, INDArray seqLenArr,
                                              LSTMLayerConfig config, LSTMDirectionMode direction, long hidden) {
        final long time = x.size(0), batch = x.size(1);
        final long[] fullShape;
        switch (direction) {
            case BIDIR_CONCAT:
                fullShape = new long[]{time, batch, 2 * hidden};
                break;
            case BIDIR_EXTRA_DIM:
                fullShape = new long[]{time, 2, batch, hidden};
                break;
            default:
                fullShape = new long[]{time, batch, hidden};
                break;
        }
        final boolean bidirectional = direction == LSTMDirectionMode.BIDIR_SUM
                || direction == LSTMDirectionMode.BIDIR_CONCAT || direction == LSTMDirectionMode.BIDIR_EXTRA_DIM;
        final long[] lastShape = bidirectional ? new long[]{2, batch, hidden} : new long[]{batch, hidden};
        INDArray[] outputs = {
                Nd4j.create(x.dataType(), fullShape), Nd4j.create(x.dataType(), lastShape),
                Nd4j.create(x.dataType(), lastShape)};
        LSTMLayerWeights weights = LSTMLayerWeights.builder().iWeights(wx).irWeights(wh).iBias(b).build();
        LSTMLayer op = new LSTMLayer(x, null, null, seqLenArr, weights, config);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(outputs);
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            for (INDArray output : outputs) output.close();
            throw new RuntimeException("native lstmLayer execution/context close failed", e);
        }
        return outputs;
    }

    // ------------------------------------------------------------------
    // DENSE_RECURRENCE: gru
    // ------------------------------------------------------------------

    static Stream<Arguments> gruCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : WHOLE_LANES)
            for (DataType dtype : FLOATS)
                for (boolean linearBeforeReset : new boolean[]{true, false})
                    for (boolean hasRecurrentBias : new boolean[]{true, false}) {
                        out.add(Arguments.of(lane, dtype, linearBeforeReset, hasRecurrentBias, SHORT_TIME));
                        if ((dtype == DataType.FLOAT || dtype == DataType.DOUBLE) && hasRecurrentBias)
                            out.add(Arguments.of(lane, dtype, linearBeforeReset, hasRecurrentBias,
                                    STAGE_CROSSING_TIME));
                    }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-{1}-lbr{2}-bRc{3}-t{4}")
    @MethodSource("gruCases")
    void gruWholeLaneMatchesNative(LaneUnderTest lane, DataType dtype, boolean linearBeforeReset,
                                   boolean hasRecurrentBias, long time) {
        requireTaken(lane, "gru", dtype);
        final long batch = 2, input = 3, hidden = 5;
        Nd4j.getRandom().setSeed(SEED + time * 19L + dtype.ordinal() * 101L + (linearBeforeReset ? 3 : 0)
                + (hasRecurrentBias ? 5 : 0));
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (INDArray x = random(dtype, new long[]{time, batch, input}, 0.6);
             INDArray hI = random(dtype, new long[]{batch, hidden}, 0.6);
             INDArray wx = random(dtype, new long[]{input, 3 * hidden}, 0.5);
             INDArray wh = random(dtype, new long[]{hidden, 3 * hidden}, 0.5);
             INDArray b = random(dtype, new long[]{3 * hidden}, 0.5);
             INDArray bRc = hasRecurrentBias ? random(dtype, new long[]{hidden}, 0.5) : null;
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | DspDiagnostics.GRAPH_REPLAY)) {
            INDArray expected = nativeGru(x, hI, wx, wh, b, bRc, linearBeforeReset);
            try {
                InferenceSession.setDynamicShapePlanEnabled(true);
                DspDiagnostics.clear();
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
                SDVariable xVar = sd.var("x", x.dup());
                SDVariable hIVar = sd.var("hI", hI.dup());
                SDVariable wxVar = sd.var("wx", wx.dup());
                SDVariable whVar = sd.var("wh", wh.dup());
                SDVariable bVar = sd.var("b", b.dup());
                SDVariable bRcVar = hasRecurrentBias ? sd.var("bRc", bRc.dup()) : null;
                SDVariable h = new GRU(sd, xVar, hIVar, wxVar, whVar, bVar, bRcVar, linearBeforeReset)
                        .outputVariable();
                sd.setGraphExecutionMode(lane.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                String context = lane + ":gru:" + dtype + ":lbr=" + linearBeforeReset + ":bRc=" + hasRecurrentBias
                        + ":t=" + time;
                INDArray actual = lane.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), h.name()).get(h.name()), context);
                assertMatchesNative(lane, "gru", expected, actual, context,
                        () -> new GRU(x, hI, wx, wh, b, bRc, linearBeforeReset), 0);
                lane.assertEmittedInLane(sd.dsp(), "gru", DspDiagnostics.getJsonReport(), context);
            } finally {
                expected.close();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    static Stream<Arguments> seqLenLaneCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : WHOLE_LANES) out.add(Arguments.of(lane));
        return out.stream();
    }

    /** gru with a per-batch seqLen: a zero-length row (h holds hI the whole way, its output is zero), a partial row
     *  (two of four steps) and a full row, through the seqLen-aware constructor (default activations, no clip). */
    @ParameterizedTest(name = "{0}")
    @MethodSource("seqLenLaneCases")
    void gruSeqLenWholeLaneMatchesNative(LaneUnderTest lane) {
        requireTaken(lane, "gru", DataType.FLOAT);
        final long time = 4, batch = 3, input = 3, hidden = 5;
        Nd4j.getRandom().setSeed(SEED + 811L);
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (INDArray x = random(DataType.FLOAT, new long[]{time, batch, input}, 0.6);
             INDArray hI = random(DataType.FLOAT, new long[]{batch, hidden}, 0.6);
             INDArray wx = random(DataType.FLOAT, new long[]{input, 3 * hidden}, 0.5);
             INDArray wh = random(DataType.FLOAT, new long[]{hidden, 3 * hidden}, 0.5);
             INDArray b = random(DataType.FLOAT, new long[]{3 * hidden}, 0.5);
             INDArray seqLen = Nd4j.createFromArray(0, 2, 4);
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | DspDiagnostics.GRAPH_REPLAY)) {
            INDArray expected = nativeGruSeqLen(x, hI, wx, wh, b, seqLen);
            try {
                InferenceSession.setDynamicShapePlanEnabled(true);
                DspDiagnostics.clear();
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
                SDVariable xVar = sd.var("x", x.dup());
                SDVariable hIVar = sd.var("hI", hI.dup());
                SDVariable wxVar = sd.var("wx", wx.dup());
                SDVariable whVar = sd.var("wh", wh.dup());
                SDVariable bVar = sd.var("b", b.dup());
                SDVariable seqLenVar = sd.var("seqLen", seqLen.dup());
                SDVariable h = new GRU(sd, xVar, hIVar, wxVar, whVar, bVar, null, seqLenVar, true,
                        2 /*sigmoid*/, 0 /*tanh*/, -1.0 /*no clip*/, 0.0, 0.0, 0.0, 0.0).outputVariable();
                sd.setGraphExecutionMode(lane.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                String context = lane + ":gru:seqLen=mixed[0,2,4]";
                INDArray actual = lane.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), h.name()).get(h.name()), context);
                assertMatchesNative(lane, "gru", expected, actual, context,
                        () -> new GRU(x, hI, wx, wh, b, null, seqLen, true,
                                2 /*sigmoid*/, 0 /*tanh*/, -1.0 /*no clip*/, 0.0, 0.0, 0.0, 0.0), 0);
                lane.assertEmittedInLane(sd.dsp(), "gru", DspDiagnostics.getJsonReport(), context);
            } finally {
                expected.close();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** Helpers-disabled native ground truth through the typed {@link GRU} op. */
    private static INDArray nativeGru(INDArray x, INDArray hI, INDArray wx, INDArray wh, INDArray b, INDArray bRc,
                                      boolean linearBeforeReset) {
        INDArray h = Nd4j.create(x.dataType(), x.size(0), x.size(1), wh.size(0));
        GRU op = new GRU(x, hI, wx, wh, b, bRc, linearBeforeReset);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(h);
            ctx.setBArguments(op.bArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            h.close();
            throw new RuntimeException("native gru execution/context close failed", e);
        }
        return h;
    }

    /** The seqLen-aware {@link GRU} constructor, helpers disabled, default sigmoid / tanh activations, no clip. */
    private static INDArray nativeGruSeqLen(INDArray x, INDArray hI, INDArray wx, INDArray wh, INDArray b,
                                            INDArray seqLenArr) {
        INDArray h = Nd4j.create(x.dataType(), x.size(0), x.size(1), wh.size(0));
        GRU op = new GRU(x, hI, wx, wh, b, null, seqLenArr, true,
                2 /*sigmoid*/, 0 /*tanh*/, -1.0 /*no clip*/, 0.0, 0.0, 0.0, 0.0);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(h);
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            h.close();
            throw new RuntimeException("native gru (seqLen) execution/context close failed", e);
        }
        return h;
    }

    // ------------------------------------------------------------------
    // DENSE_RECURRENCE: static_rnn / dynamic_rnn (Elman)
    // ------------------------------------------------------------------

    static Stream<Arguments> elmanCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : WHOLE_LANES)
            for (DataType dtype : FLOATS)
                for (ElmanOp op : ElmanOp.values())
                    for (boolean withH0 : new boolean[]{false, true}) {
                        out.add(Arguments.of(lane, dtype, op, withH0, SHORT_TIME));
                        if ((dtype == DataType.FLOAT || dtype == DataType.DOUBLE) && withH0)
                            out.add(Arguments.of(lane, dtype, op, withH0, STAGE_CROSSING_TIME));
                    }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-{1}-{2}-h0={3}-t{4}")
    @MethodSource("elmanCases")
    void elmanRnnWholeLaneMatchesNative(LaneUnderTest lane, DataType dtype, ElmanOp opKind, boolean withH0,
                                        long time) {
        final String row = opKind == ElmanOp.STATIC_RNN ? "static_rnn" : "dynamic_rnn";
        requireTaken(lane, row, dtype);
        final long batch = 2, input = 5, hidden = 5;
        Nd4j.getRandom().setSeed(SEED + time * 23L + dtype.ordinal() * 101L + opKind.ordinal() * 7L
                + (withH0 ? 1 : 0));
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (INDArray x = random(dtype, new long[]{time, batch, input}, 0.6);
             INDArray wx = random(dtype, new long[]{input, hidden}, 0.4);
             INDArray wh = random(dtype, new long[]{hidden, hidden}, 0.4);
             INDArray bias = random(dtype, new long[]{2 * hidden}, 0.4);
             INDArray h0 = withH0 ? random(dtype, new long[]{batch, hidden}, 0.6) : null;
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | DspDiagnostics.GRAPH_REPLAY)) {
            INDArray[] expected = nativeElman(opKind, x, wx, wh, bias, h0, null);
            try {
                InferenceSession.setDynamicShapePlanEnabled(true);
                DspDiagnostics.clear();
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
                SDVariable xVar = sd.var("x", x.dup());
                SDVariable wxVar = sd.var("wx", wx.dup());
                SDVariable whVar = sd.var("wh", wh.dup());
                SDVariable biasVar = sd.var("bias", bias.dup());
                SDVariable h0Var = withH0 ? sd.var("h0", h0.dup()) : null;
                SDVariable[] outputs = opKind == ElmanOp.STATIC_RNN
                        ? new StaticRnn(sd, xVar, wxVar, whVar, biasVar, h0Var).outputVariables()
                        : new DynamicRnn(sd, xVar, wxVar, whVar, biasVar, h0Var, true).outputVariables();
                sd.setGraphExecutionMode(lane.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                String context = lane + ":" + row + ":" + dtype + ":h0=" + withH0 + ":t=" + time;
                Map<String, INDArray> actual = lane.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), outputs[0].name(), outputs[1].name()), context);
                Supplier<DynamicCustomOp> eagerElman = () -> opKind == ElmanOp.STATIC_RNN
                        ? new StaticRnn(x, wx, wh, bias, h0)
                        : new DynamicRnn(x, wx, wh, bias, h0, true);
                assertMatchesNative(lane, row, expected[0], actual.get(outputs[0].name()), context + " output=h",
                        eagerElman, 0);
                assertMatchesNative(lane, row, expected[1], actual.get(outputs[1].name()), context + " output=hFinal",
                        eagerElman, 1);
                lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
            } finally {
                for (INDArray e : expected) e.close();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    static Stream<Arguments> elmanMaxTimeStepCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : WHOLE_LANES)
            for (ElmanOp op : ElmanOp.values()) out.add(Arguments.of(lane, op));
        return out.stream();
    }

    /** maxTimeStep masking, both kinds: a zero-length row (h holds the initial state the whole way, its output is
     *  zero), a partial row (two of four steps) and a full row. */
    @ParameterizedTest(name = "{0}-{1}")
    @MethodSource("elmanMaxTimeStepCases")
    void elmanRnnMaxTimeStepWholeLaneMatchesNative(LaneUnderTest lane, ElmanOp opKind) {
        final String row = opKind == ElmanOp.STATIC_RNN ? "static_rnn" : "dynamic_rnn";
        requireTaken(lane, row, DataType.FLOAT);
        final long time = 4, batch = 3, input = 5, hidden = 5;
        Nd4j.getRandom().setSeed(SEED + 977L + opKind.ordinal());
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (INDArray x = random(DataType.FLOAT, new long[]{time, batch, input}, 0.6);
             INDArray wx = random(DataType.FLOAT, new long[]{input, hidden}, 0.4);
             INDArray wh = random(DataType.FLOAT, new long[]{hidden, hidden}, 0.4);
             INDArray bias = random(DataType.FLOAT, new long[]{2 * hidden}, 0.4);
             INDArray maxTimeStep = Nd4j.createFromArray(0, 2, 4);
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | DspDiagnostics.GRAPH_REPLAY)) {
            INDArray[] expected = nativeElman(opKind, x, wx, wh, bias, null, maxTimeStep);
            try {
                InferenceSession.setDynamicShapePlanEnabled(true);
                DspDiagnostics.clear();
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
                SDVariable xVar = sd.var("x", x.dup());
                SDVariable wxVar = sd.var("wx", wx.dup());
                SDVariable whVar = sd.var("wh", wh.dup());
                SDVariable biasVar = sd.var("bias", bias.dup());
                SDVariable maxTimeStepVar = sd.var("maxTimeStep", maxTimeStep.dup());
                SDVariable[] outputs = opKind == ElmanOp.STATIC_RNN
                        ? new StaticRnn(sd, xVar, wxVar, whVar, biasVar, null, maxTimeStepVar).outputVariables()
                        : new DynamicRnn(sd, xVar, wxVar, whVar, biasVar, null, maxTimeStepVar, true)
                                .outputVariables();
                sd.setGraphExecutionMode(lane.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                String context = lane + ":" + row + ":maxTimeStep=mixed[0,2,4]";
                Map<String, INDArray> actual = lane.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), outputs[0].name(), outputs[1].name()), context);
                Supplier<DynamicCustomOp> eagerElman = () -> opKind == ElmanOp.STATIC_RNN
                        ? new StaticRnn(x, wx, wh, bias, null, maxTimeStep)
                        : new DynamicRnn(x, wx, wh, bias, null, maxTimeStep, true);
                assertMatchesNative(lane, row, expected[0], actual.get(outputs[0].name()), context + " output=h",
                        eagerElman, 0);
                assertMatchesNative(lane, row, expected[1], actual.get(outputs[1].name()), context + " output=hFinal",
                        eagerElman, 1);
                lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
            } finally {
                for (INDArray e : expected) e.close();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** Helpers-disabled native forward result (h over the whole sequence, then hFinal); every input is the
     *  caller's, never closed here. {@code maxTimeStep} binds as the rank-disambiguated sixth input. */
    private static INDArray[] nativeElman(ElmanOp opKind, INDArray x, INDArray wx, INDArray wh, INDArray bias,
                                          INDArray h0, INDArray maxTimeStep) {
        long time = x.size(0), batch = x.size(1), hidden = wx.size(1);
        INDArray h = Nd4j.create(x.dataType(), time, batch, hidden);
        INDArray hFinal = Nd4j.create(x.dataType(), batch, hidden);
        DynamicCustomOp op;
        if (maxTimeStep == null) {
            op = opKind == ElmanOp.STATIC_RNN
                    ? new StaticRnn(x, wx, wh, bias, h0)
                    : new DynamicRnn(x, wx, wh, bias, h0, true);
        } else {
            op = opKind == ElmanOp.STATIC_RNN
                    ? new StaticRnn(x, wx, wh, bias, h0, maxTimeStep)
                    : new DynamicRnn(x, wx, wh, bias, h0, maxTimeStep, true);
        }
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(h, hFinal);
            if (op.numIArguments() > 0) ctx.setIArguments(op.iArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            h.close();
            hFinal.close();
            throw new RuntimeException("native elman rnn execution/context close failed", e);
        }
        return new INDArray[]{h, hFinal};
    }

    /** Executes native dense recurrence in framework summation order (usualGemm, not linked BLAS sgemm/dgemm). */
    private static void execNativeFramework(DynamicCustomOp op, OpContext ctx) {
        boolean previousBlas = Nd4j.getEnvironment().isEnableBlas();
        Nd4j.getEnvironment().setEnableBlas(false);
        try {
            Nd4j.exec(op, ctx);
        } finally {
            Nd4j.getEnvironment().setEnableBlas(previousBlas);
        }
    }

    // ------------------------------------------------------------------
    // shared
    // ------------------------------------------------------------------

    /** Uniform values in [-scale / 2, scale / 2). */
    private static INDArray random(DataType dtype, long[] shape, double scale) {
        INDArray result = Nd4j.rand(dtype, shape);
        result.muli(scale).subi(scale / 2.0);
        return result;
    }

    /** A lane's output is native's own bits, or the central catalog's declared vendor transcendental ULP bound for
     *  {@code row} on {@code lane} (ADR-0184, decision 5; e.g. OpenVINO's JIT polynomial tanh/exp on FLOAT). */
    private static void assertMatchesNative(LaneUnderTest lane, String row, INDArray expected, INDArray actual,
                                            String context) {
        assertMatchesNative(lane, row, expected, actual, context, null, 0);
    }

    private static void assertMatchesNative(LaneUnderTest lane, String row, INDArray expected, INDArray actual,
                                            String context, Supplier<DynamicCustomOp> eagerOp, int outputIndex) {
        KernelCatalogComparison.assertLaneMatchesNative(lane, Collections.singletonList(row), context, expected, actual,
                eagerOp, outputIndex);
    }
}
