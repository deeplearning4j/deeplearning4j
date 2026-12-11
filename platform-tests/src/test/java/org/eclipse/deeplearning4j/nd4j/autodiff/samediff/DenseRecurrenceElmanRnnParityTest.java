/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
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
import org.nd4j.linalg.api.ops.impl.layers.recurrent.StaticRnn;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;


/**
 * Central-contract regression for {@code DenseRecurrenceOpKind::ELMAN_RNN} (static_rnn /
 * dynamic_rnn, ADR-0159 Section 3b): the shared {@code emitDenseRecurrenceScalarProgram}'s
 * {@code elman} arm (DenseRecurrenceTemplates.h), on both the bounded and runtime-loop schedules,
 * against plain native execution (helpers disabled). Mirrors {@link SruCentralContractParityTest}'s
 * structure: every supported active lane is pinned and must prove the op was actually emitted
 * there (not a silent native fallback); numeric agreement alone is not accepted as evidence.
 * {@code hidden == input} keeps {@code denseRecurrenceUnrolledTermCount} (DenseRecurrenceContract.h)
 * at {@code hidden*(input+hidden) == 2*hidden^2}: 45 (4050) stays bounded, 46 (4232) crosses
 * {@code kDenseRecurrenceMaxUnrolledTermsPerStep} (4096) onto the runtime-loop/scratch-ring path.
 */
class DenseRecurrenceElmanRnnParityTest {

    private static final long SEED = 20261104L;
    private static final long[] HIDDEN_SIZES = {4L, 46L};
    private static final long BOUNDED_THRESHOLD_HIDDEN = 45L;
    private static final LaneUnderTest[] LANES = {
            LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX, LaneUnderTest.VULKAN
    };

    private enum ElmanOp { STATIC_RNN, DYNAMIC_RNN }

    static Stream<Arguments> elmanCases() {
        Stream<Arguments> matrix = Stream.of(LANES)
                .flatMap(lane -> Stream.of(DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE)
                        .flatMap(dtype -> Stream.of(HIDDEN_SIZES[0], HIDDEN_SIZES[1])
                                .flatMap(hidden -> Stream.of(ElmanOp.STATIC_RNN, ElmanOp.DYNAMIC_RNN)
                                        .flatMap(op -> Stream.of(false, true)
                                                .map(withH0 -> Arguments.of(lane, dtype, hidden, op, withH0))))));
        Stream<Arguments> threshold = Stream.of(LANES)
                .map(lane -> Arguments.of(lane, DataType.FLOAT, BOUNDED_THRESHOLD_HIDDEN, ElmanOp.STATIC_RNN, false));
        return Stream.concat(matrix, threshold);
    }

    @ParameterizedTest(name = "{0}-{1}-hidden={2}-{3}-h0={4}")
    @MethodSource("elmanCases")
    void testElmanRnnMatchesNativeAcrossLanes(LaneUnderTest lane, DataType dtype, long hidden, ElmanOp opKind,
                                               boolean withH0) {
        lane.requireRunnable();
        runCase(lane, dtype, hidden, opKind, withH0);
    }

    private static void runCase(LaneUnderTest lane, DataType dtype, long hidden, ElmanOp opKind, boolean withH0) {
        final long batch = 2, time = 3, input = hidden;
        Nd4j.getRandom().setSeed(SEED + hidden + dtype.ordinal() * 101L + opKind.ordinal() * 7L + (withH0 ? 1 : 0));
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = lane.applyEnvironment();
        try (INDArray wxArray = random(dtype, new long[]{input, hidden}, 0.2);
             INDArray whArray = random(dtype, new long[]{hidden, hidden}, 0.2);
             INDArray biasArray = random(dtype, new long[]{2 * hidden}, 0.2);
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT |
                             DspDiagnostics.FALLBACK | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.setLevel(Math.max(Nd4j.getNativeOps().dspDiagGetLevel(), DspDiagnostics.LEVEL_DETAILED));
            DspDiagnostics.clear();

            SDVariable x = sd.placeHolder("x", dtype, -1, batch, input);
            SDVariable wx = sd.var("wx", wxArray);
            SDVariable wh = sd.var("wh", whArray);
            SDVariable bias = sd.var("bias", biasArray);
            SDVariable h0 = withH0 ? sd.placeHolder("h0", dtype, -1, hidden) : null;

            SDVariable[] outputs = opKind == ElmanOp.STATIC_RNN
                    ? new StaticRnn(sd, x, wx, wh, bias, h0).outputVariables()
                    : new DynamicRnn(sd, x, wx, wh, bias, h0, true).outputVariables();
            if (lane != LaneUnderTest.VULKAN) sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            try (INDArray xArray = random(dtype, new long[]{time, batch, input}, 0.3);
                 INDArray h0Array = withH0 ? random(dtype, new long[]{batch, hidden}, 0.3) : null;
                 INDArray xBefore = xArray.dup();
                 INDArray h0Before = h0Array == null ? null : h0Array.dup()) {
                INDArray[] expected = nativeElman(opKind, xArray, wxArray, whArray, biasArray, h0Array);
                try {
                    Map<String, INDArray> feeds = new HashMap<>();
                    feeds.put("x", xArray);
                    if (withH0) feeds.put("h0", h0Array);
                    String context = lane + ":" + opKind + ":" + dtype + ":hidden=" + hidden + ":h0=" + withH0;
                    Map<String, INDArray> actual = lane.executeInLane(sd,
                            () -> sd.output(feeds, outputs[0].name(), outputs[1].name()), context);
                    try {
                        KernelCatalogComparison.assertBitExact(context + " output=h", expected[0],
                                actual.get(outputs[0].name()));
                        KernelCatalogComparison.assertBitExact(context + " output=hFinal", expected[1],
                                actual.get(outputs[1].name()));
                    } finally {
                        closeOutputs(actual);
                    }
                    lane.assertEmittedInLane(sd.dsp(), opKind == ElmanOp.STATIC_RNN ? "static_rnn" : "dynamic_rnn",
                            DspDiagnostics.getJsonReport(), context);
                    assertUnchanged(xBefore, xArray, context + " mutated x");
                    if (withH0) assertUnchanged(h0Before, h0Array, context + " mutated h0");
                } finally {
                    expected[0].close();
                    expected[1].close();
                }
            }
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** Helpers-disabled native forward result; every oracle input is a private copy. */
    private static INDArray[] nativeElman(ElmanOp opKind, INDArray x, INDArray wx, INDArray wh, INDArray bias,
                                           INDArray h0) {
        INDArray oracleX = x.dup();
        INDArray oracleWx = wx.dup();
        INDArray oracleWh = wh.dup();
        INDArray oracleBias = bias.dup();
        INDArray oracleH0 = h0 == null ? null : h0.dup();
        long time = x.size(0), batch = x.size(1), hidden = wx.size(1);
        INDArray h = Nd4j.create(x.dataType(), time, batch, hidden);
        INDArray hFinal = Nd4j.create(x.dataType(), batch, hidden);
        DynamicCustomOp op = opKind == ElmanOp.STATIC_RNN
                ? new StaticRnn(oracleX, oracleWx, oracleWh, oracleBias, oracleH0)
                : new DynamicRnn(oracleX, oracleWx, oracleWh, oracleBias, oracleH0, true);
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
        } finally {
            oracleX.close();
            oracleWx.close();
            oracleWh.close();
            oracleBias.close();
            if (oracleH0 != null) oracleH0.close();
        }
        return new INDArray[]{h, hFinal};
    }

    /** seqLen/maxTimeStep masking (ADR-0159 item E), both ELMAN_RNN kinds: admitted through the
     *  same live/advance counter and freeze/zero select that lstmLayer's masking uses
     *  ({@code DenseRecurrenceTemplates.h}), driven through the rank-disambiguated 5th/6th input
     *  {@code StaticRnn}/{@code DynamicRnn} now expose. A mixed-length batch covers a zero-length
     *  row (h holds h0 -- or zero, with no h0 -- the whole way, output all-zero), a partial row
     *  (stops after 2 of 4 steps) and a full-length row. */
    @Test
    void testElmanRnnMaxTimeStepTritonLane() {
        LaneUnderTest.TRITON.requireRunnable();
        for (ElmanOp opKind : ElmanOp.values()) {
            runMaskedCase(opKind);
        }
    }

    private static void runMaskedCase(ElmanOp opKind) {
        final long hidden = 5, input = 5, time = 4, batch = 3;
        Nd4j.getRandom().setSeed(SEED + 500 + opKind.ordinal());
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = LaneUnderTest.TRITON.applyEnvironment();
        try (INDArray wxArray = random(DataType.FLOAT, new long[]{input, hidden}, 0.2);
             INDArray whArray = random(DataType.FLOAT, new long[]{hidden, hidden}, 0.2);
             INDArray biasArray = random(DataType.FLOAT, new long[]{2 * hidden}, 0.2);
             INDArray xArray = random(DataType.FLOAT, new long[]{time, batch, input}, 0.3);
             INDArray maxTimeStepArray = Nd4j.createFromArray(0, 2, 4);
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT |
                             DspDiagnostics.FALLBACK)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            INDArray[] expected = nativeElmanMasked(opKind, xArray, wxArray, whArray, biasArray, maxTimeStepArray);
            try {
                SDVariable x = sd.var("x", xArray);
                SDVariable wx = sd.var("wx", wxArray);
                SDVariable wh = sd.var("wh", whArray);
                SDVariable bias = sd.var("bias", biasArray);
                SDVariable maxTimeStep = sd.var("maxTimeStep", maxTimeStepArray);
                SDVariable[] outputs = opKind == ElmanOp.STATIC_RNN
                        ? new StaticRnn(sd, x, wx, wh, bias, null, maxTimeStep).outputVariables()
                        : new DynamicRnn(sd, x, wx, wh, bias, null, maxTimeStep, true).outputVariables();
                sd.setGraphExecutionMode(LaneUnderTest.TRITON.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                String context = "maxTimeStep:" + opKind + ":mixed[0,2,4]";
                Map<String, INDArray> actual = LaneUnderTest.TRITON.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), outputs[0].name(), outputs[1].name()), context);
                try {
                    KernelCatalogComparison.assertBitExact(context + " output=h", expected[0],
                            actual.get(outputs[0].name()));
                    KernelCatalogComparison.assertBitExact(context + " output=hFinal", expected[1],
                            actual.get(outputs[1].name()));
                } finally {
                    closeOutputs(actual);
                }
                LaneUnderTest.TRITON.assertEmittedInLane(sd.dsp(),
                        opKind == ElmanOp.STATIC_RNN ? "static_rnn" : "dynamic_rnn",
                        DspDiagnostics.getJsonReport(), context);
            } finally {
                expected[0].close();
                expected[1].close();
            }
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** Helpers-disabled native forward result with maxTimeStep wired through the rank-disambiguated
     *  5th input (h0 omitted, so maxTimeStep binds there directly). */
    private static INDArray[] nativeElmanMasked(ElmanOp opKind, INDArray x, INDArray wx, INDArray wh, INDArray bias,
                                                  INDArray maxTimeStep) {
        long time = x.size(0), batch = x.size(1), hidden = wx.size(1);
        INDArray h = Nd4j.create(x.dataType(), time, batch, hidden);
        INDArray hFinal = Nd4j.create(x.dataType(), batch, hidden);
        DynamicCustomOp op = opKind == ElmanOp.STATIC_RNN
                ? new StaticRnn(x, wx, wh, bias, null, maxTimeStep)
                : new DynamicRnn(x, wx, wh, bias, null, maxTimeStep, true);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(h, hFinal);
            if (op.numIArguments() > 0) ctx.setIArguments(op.iArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            h.close();
            hFinal.close();
            throw new RuntimeException("native elman rnn (maxTimeStep) execution/context close failed", e);
        }
        return new INDArray[]{h, hFinal};
    }

    /** dynamic_rnn's batch-major layout (timeMajor=false, dynamicRNN.cpp's own permute-then-run
     *  path): dataFormat is a pure indexing change in the shared template
     *  ({@code DenseRecurrenceTemplates.h}), so this is admitted on Triton exactly like
     *  lstmLayer's NTS/NST axis is. */
    @Test
    void testDynamicRnnBatchMajorTritonLane() {
        LaneUnderTest.TRITON.requireRunnable();
        final long hidden = 5, input = 5, time = 4, batch = 2;
        Nd4j.getRandom().setSeed(SEED + 600);
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = LaneUnderTest.TRITON.applyEnvironment();
        try (INDArray wxArray = random(DataType.FLOAT, new long[]{input, hidden}, 0.2);
             INDArray whArray = random(DataType.FLOAT, new long[]{hidden, hidden}, 0.2);
             INDArray biasArray = random(DataType.FLOAT, new long[]{2 * hidden}, 0.2);
             INDArray xArray = random(DataType.FLOAT, new long[]{batch, time, input}, 0.3);
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT |
                             DspDiagnostics.FALLBACK)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            INDArray[] expected = nativeElmanBatchMajor(xArray, wxArray, whArray, biasArray);
            try {
                SDVariable x = sd.var("x", xArray);
                SDVariable wx = sd.var("wx", wxArray);
                SDVariable wh = sd.var("wh", whArray);
                SDVariable bias = sd.var("bias", biasArray);
                SDVariable[] outputs = new DynamicRnn(sd, x, wx, wh, bias, null, false).outputVariables();
                sd.setGraphExecutionMode(LaneUnderTest.TRITON.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                String context = "dynamic_rnn:timeMajor=false";
                Map<String, INDArray> actual = LaneUnderTest.TRITON.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), outputs[0].name(), outputs[1].name()), context);
                try {
                    KernelCatalogComparison.assertBitExact(context + " output=h", expected[0],
                            actual.get(outputs[0].name()));
                    KernelCatalogComparison.assertBitExact(context + " output=hFinal", expected[1],
                            actual.get(outputs[1].name()));
                } finally {
                    closeOutputs(actual);
                }
                LaneUnderTest.TRITON.assertEmittedInLane(sd.dsp(), "dynamic_rnn", DspDiagnostics.getJsonReport(),
                        context);
            } finally {
                expected[0].close();
                expected[1].close();
            }
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** Helpers-disabled native forward result for dynamic_rnn's batch-major layout. */
    private static INDArray[] nativeElmanBatchMajor(INDArray x, INDArray wx, INDArray wh, INDArray bias) {
        long batch = x.size(0), time = x.size(1), hidden = wx.size(1);
        INDArray h = Nd4j.create(x.dataType(), batch, time, hidden);
        INDArray hFinal = Nd4j.create(x.dataType(), batch, hidden);
        DynamicRnn op = new DynamicRnn(x, wx, wh, bias, null, false);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(h, hFinal);
            ctx.setIArguments(op.iArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            h.close();
            hFinal.close();
            throw new RuntimeException("native dynamic_rnn (batch-major) execution/context close failed", e);
        }
        return new INDArray[]{h, hFinal};
    }

    private static void execNativeFramework(DynamicCustomOp op, OpContext ctx) {
        boolean previousBlas = Nd4j.getEnvironment().isEnableBlas();
        Nd4j.getEnvironment().setEnableBlas(false);
        try {
            Nd4j.exec(op, ctx);
        } finally {
            Nd4j.getEnvironment().setEnableBlas(previousBlas);
        }
    }

    private static INDArray random(DataType dtype, long[] shape, double scale) {
        INDArray result = Nd4j.rand(dtype, shape);
        result.muli(scale).subi(scale / 2.0);
        return result;
    }

    private static void closeOutputs(Map<String, INDArray> outputs) {
        for (INDArray output : outputs.values()) output.close();
    }

    private static void assertUnchanged(INDArray before, INDArray after, String context) {
        KernelCatalogComparison.assertBitExact(context, before, after);
    }
}
