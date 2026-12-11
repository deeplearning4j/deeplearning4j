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
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMActivations;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.SRUWeights;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane-matrix correctness guard for the {@code DenseRecurrenceContract} (ADR-0148): lstmLayer,
 * gru and sru compared against plain native execution (typed ops through an {@link OpContext}
 * with platform helpers disabled) while {@link SameDiff#setGraphExecutionMode} forces each of
 * the five lanes the contract targets -- {@link LaneUnderTest#TRITON}, {@link LaneUnderTest#NVRTC},
 * {@link LaneUnderTest#PTX}, {@link LaneUnderTest#VULKAN}, {@link LaneUnderTest#CPU_MLIR} -- using
 * the shared {@link LaneUnderTest} harness ({@code lane.applyEnvironment()} is not used here
 * because none of these five lanes' {@link LaneUnderTest#applyEnvironment} overrides touch
 * dense-recurrence-relevant system properties; {@code lane.available()} / {@code
 * lane.assumptionMessage()} and {@code lane.assertEmittedInLane} are).
 *
 * <p>Triton's dense-recurrence body is the ONE shared
 * {@code kernelspec::emitDenseRecurrenceTemplate<Lane>} ({@code DenseRecurrenceTemplates.h}),
 * with a single entry point for every kind and no per-kind hand-written bodies
 * ({@code TritonDenseRecurrenceProgram.cpp}). {@code CpuDenseRecurrenceProgram.cpp} only
 * binds operands and calls the same template -- it never had per-kind algorithm code -- so it
 * gets the identical uncapped path. {@link
 * #provenLstmLayerLane} / {@link #provenGruLane} therefore encode, for BOTH
 * {@link LaneUnderTest#TRITON} and {@link LaneUnderTest#CPU_MLIR}, EXACTLY what is proven to
 * compile: a straight mirror (never imported -- this is Java test code; the production
 * predicate is C++-only) of the ONE shared eligibility function,
 * {@code kernelspec::denseRecurrenceUncappedLiftable(contract)}
 * ({@code DenseRecurrenceContract.h}/{@code .cpp}) -- the same function
 * {@code TritonIRBuilder.cpp}'s admission, {@code TritonIRBuilder_module.cpp}'s defensive
 * re-check, and the template's own internal build-time gate all call, so admission and build can
 * never disagree. The eligibility rule itself no longer depends on hiddenSize or on which outputs
 * the row requests at all: lstmLayer, gru and sru are each UNCONDITIONALLY liftable
 * ({@code kernelspec::denseRecurrenceUncappedLiftable} -- the runtime-loop schedule carries every
 * kind's recurrent state in its own physical scratch ring independent of which outputs are
 * requested, DenseRecurrenceTemplates.h/ContractScratchRequest); the bounded/runtime-loop
 * SCHEDULE choice itself is a budget on total unrolled scalar MAC terms
 * ({@code kDenseRecurrenceMaxUnrolledTermsPerStep}, DenseRecurrenceContract.h), not a flat
 * per-dimension cap, but the schedule choice has no bearing on correctness for any kind on either
 * lane -- both schedules are checked, through {@link #provenLstmLayerLane} /
 * {@link #provenGruLane} / {@link #provenSruLane}, which now report {@code true} unconditionally
 * for TRITON/CPU_MLIR regardless of hiddenSize/retFullSeq/retLastC/hasRecurrentBias (those
 * parameters are kept only so every call site stays symmetric). Every combination this matrix
 * drives is still checked for NUMERIC CORRECTNESS against native first, independent of the
 * proven-lane gate: a declined admission on a non-{@code TRITON}/{@code CPU_MLIR} lane
 * ({@code NVRTC}/{@code PTX}/{@code VULKAN}, which this file's helpers do not model at all) falls
 * back to native transparently (ADR-0141 "admission == build"), never silently wrong. The
 * proven-lane cells additionally assert strict compiled-lane proof via
 * {@link LaneUnderTest#assertEmittedInLane}; see the per-op decline reasons in
 * {@code DenseRecurrenceContract.cpp} for what remains unadmitted on any lane at all (lstmLayer
 * peephole; sru dropout mask). seqLen/maxTimeStep masking is admitted for lstmLayer, gru and
 * elman rnn alike, and lstmLayer's dataFormat and directionMode axes are admitted too, all
 * through the dataFormat-aware indexing, per-pass loop and seqLen-masking logic in
 * {@code DenseRecurrenceTemplates.h}. gru's per-gate pre-activation clip is modeled purely at
 * the {@code ExprGraph} level ({@code gruGateActivationGraph} / the
 * {@code gruCellActivation{Not,}LinearBeforeReset(..., hasClip)} overloads) with zero lane code
 * changes, and is covered by {@link #testGruClipTritonLane} with strict Triton-compilation proof
 * at hidden sizes straddling the term-count budget. lstmLayer and SRU are both provable on TRITON
 * and CPU_MLIR at every {@link #HIDDEN_SIZES} entry -- bounded or runtime-loop, the shared
 * template reaches identical per-step algebra either way.
 */
class DenseRecurrenceLaneParityTest {

    private static final long SEED = 20261021L;

    /** The five lanes DenseRecurrenceContract targets (ADR-0148); deliberately excludes the other
     *  three {@link LaneUnderTest} constants (ONEDNN_GRAPH, OPENVINO, TPU), which are not part of
     *  this contract's scope. */
    private static final LaneUnderTest[] LANES = {
            LaneUnderTest.TRITON, LaneUnderTest.NVRTC, LaneUnderTest.PTX,
            LaneUnderTest.VULKAN, LaneUnderTest.CPU_MLIR
    };

    /** Every floating storage native's recurrent ops compute in (helpers::valueInputJoinType keeps HALF and BFLOAT16
     *  narrow): a lane's DenseRecurrenceContract lowering is held to native's bits at each, the narrow ones included. */
    private static final DataType[] DTYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    private static final long[] HIDDEN_SIZES = {4, 64, 65, 256};

    /** retFullSequence, retLastH, retLastC -- every subset native allows (at least one true). */
    private static final boolean[][] LSTM_OUTPUT_COMBINATIONS = {
            {true, false, false},
            {true, false, true},
            {false, true, true},
            {true, true, true},
    };

    private static boolean provenLstmLayerLane(LaneUnderTest lane, long hiddenSize,
                                                 boolean retFullSeq, boolean retLastC) {
        // Both lanes reach this decision through the identical
        // shared emitDenseRecurrenceTemplate<Lane>; neither has lane-specific algorithm code left
        // to diverge on. lstmLayer is unconditionally liftable
        // (kernelspec::denseRecurrenceUncappedLiftable, DenseRecurrenceContract.h/.cpp): the
        // runtime-loop schedule carries h AND c state in its own scratch ring/cAt() slot
        // regardless of which outputs are requested (DenseRecurrenceTemplates.h), only
        // conditionally STORING into hSeq/hLast/cLast when the matching slot exists -- so
        // hiddenSize/retFullSeq/retLastC gate which output buffers get written, never whether the
        // runtime loop itself runs. They are accepted here only to keep this helper's call sites
        // symmetric with provenGruLane/provenSruLane.
        return lane == LaneUnderTest.TRITON || lane == LaneUnderTest.CPU_MLIR;
    }

    private static boolean provenGruLane(LaneUnderTest lane, boolean hasRecurrentBias) {
        // gru is unconditionally liftable (kernelspec::denseRecurrenceUncappedLiftable) on both
        // lanes at every hiddenSize; bRc is an optional operand handled generically by the shared
        // template (DenseRecurrenceTemplates.h: "bRc = nullptr; // gru only, optional") with no
        // admission-time dependency on its presence -- confirmed by grep: neither
        // TritonIRBuilder.cpp's admission nor DenseRecurrenceContract.cpp's supported() branch on
        // bRc/recurrentBias at all. hasRecurrentBias is accepted only to keep this helper's call
        // sites symmetric with provenLstmLayerLane/provenSruLane; it does not gate the result.
        return lane == LaneUnderTest.TRITON || lane == LaneUnderTest.CPU_MLIR;
    }

    /** sru is unconditionally liftable above the budget too
     *  ({@code kernelspec::denseRecurrenceUncappedLiftable} returns true for it unconditionally,
     *  same as gru) -- its native h/c sequence outputs are mandatory at admission already
     *  (describeSru declines any row without exactly 2 outputs before the liftability check ever
     *  runs), so hasCellOutput is always true once a contract exists, and its carried c state
     *  lives in the runtime stage's own two-slot scratch ring like every other kind.
     *  {@link SruCentralContractParityTest} already proves this with strict
     *  {@code assertEmittedInLane} checks across all five lanes at features=64/65 (both of which
     *  are above {@code kDenseRecurrenceMaxUnrolledTermsPerStep} (4096, DenseRecurrenceContract.h)
     *  once SRU's 3-gate term count, 3*features*features, is accounted for); hiddenSize is
     *  accepted here only to keep this helper's call sites symmetric with
     *  provenLstmLayerLane/provenGruLane. */
    private static boolean provenSruLane(LaneUnderTest lane, long hiddenSize) {
        return lane == LaneUnderTest.TRITON || lane == LaneUnderTest.CPU_MLIR;
    }

    // ------------------------------------------------------------------
    // lstmLayer: lane x dtype x hiddenSize x output-combination
    // ------------------------------------------------------------------

    static Stream<Arguments> lstmLayerCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (DataType dtype : DTYPES) {
                for (long hiddenSize : HIDDEN_SIZES) {
                    for (boolean[] combo : LSTM_OUTPUT_COMBINATIONS) {
                        out.add(Arguments.of(lane, dtype, hiddenSize, combo[0], combo[1], combo[2]));
                    }
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-{1}-h{2}-seq{3}-h{4}-c{5}")
    @MethodSource("lstmLayerCases")
    void testLstmLayerLaneMatrix(LaneUnderTest lane, DataType dtype, long hiddenSize,
                                  boolean retFullSeq, boolean retLastH, boolean retLastC) {
        lane.requireRunnable();
        long seqLen = 4, batchSize = 2, inputSize = 3;
        Nd4j.getRandom().setSeed(SEED + hiddenSize);
        INDArray xArr = Nd4j.rand(dtype, seqLen, batchSize, inputSize);
        INDArray wxArr = Nd4j.rand(dtype, inputSize, 4 * hiddenSize);
        INDArray whArr = Nd4j.rand(dtype, hiddenSize, 4 * hiddenSize);
        INDArray bArr = Nd4j.rand(dtype, 4 * hiddenSize);

        LSTMLayerConfig config = LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(LSTMDirectionMode.FWD)
                .gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH)
                .outAct(LSTMActivations.TANH)
                .retFullSequence(retFullSeq)
                .retLastH(retLastH)
                .retLastC(retLastC)
                .cellClip(0)
                .build();

        int numOutputs = (retFullSeq ? 1 : 0) + (retLastH ? 1 : 0) + (retLastC ? 1 : 0);
        INDArray[] expected = nativeLstmLayer(xArr, wxArr, whArr, bArr, config, numOutputs);

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            SDVariable x = sd.var("x", xArr);
            SDVariable wx = sd.var("wx", wxArr);
            SDVariable wh = sd.var("wh", whArr);
            SDVariable b = sd.var("b", bArr);
            LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(wx).rWeights(wh).bias(b).build();
            SDVariable[] out = sd.rnn().lstmLayer(x, weights, config);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String[] names = new String[numOutputs];
            for (int i = 0; i < numOutputs; i++) {
                names[i] = out[i].name();
            }
            String context = lane + ":lstmLayer:" + dtype + ":h=" + hiddenSize
                    + ":seq=" + retFullSeq + ":lastH=" + retLastH + ":lastC=" + retLastC;

            if (provenLstmLayerLane(lane, hiddenSize, retFullSeq, retLastC)) {
                Map<String, INDArray> inLane = lane.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), names), context);
                for (int i = 0; i < numOutputs; i++) {
                    assertMatchesNative(expected[i], inLane.get(names[i]), context + " out=" + i + " in-lane");
                }
                lane.assertEmittedInLane(sd.dsp(), "lstmLayer", DspDiagnostics.getJsonReport(), context);
            } else {
                boolean prevBlas = Nd4j.getEnvironment().isEnableBlas();
                Nd4j.getEnvironment().setEnableBlas(false);
                try {
                    for (int run = 0; run < 2; run++) {
                        Map<String, INDArray> result = sd.output(Collections.emptyMap(), names);
                        for (int i = 0; i < numOutputs; i++) {
                            assertMatchesNative(expected[i], result.get(names[i]), context + " out=" + i + " run=" + run);
                        }
                    }
                } finally {
                    Nd4j.getEnvironment().setEnableBlas(prevBlas);
                }
            }
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** One-shot native ground truth via the typed {@link LSTMLayer} op, helpers disabled. Output
     *  order matches native's own: full sequence, then lastH, then lastC, skipping any not
     *  requested -- exactly {@code OUTPUT_VARIABLE} order in {@code lstmLayer.cpp}. sL/bS and the
     *  full-sequence output shape are derived per {@code dataFormat} exactly as
     *  {@code lstmLayer.cpp} does (lines ~205-207 for sL/bS, ~403-408 for the FWD/BWD/BIDIR_SUM
     *  full-sequence shape) -- NOT a bare {@code x.size(0)/x.size(1)} TNS assumption, since this
     *  helper is also driven with NTS/NST configs by the data-format axis test below. lastH/lastC
     *  stay {@code [bS, nOut]} for every dataFormat (lstmLayer.cpp ~374-377).
     *  directionMode is intentionally restricted to FWD/BWD by this helper's caller set -- it does
     *  not widen the output's last axis the way BIDIR_SUM/BIDIR_CONCAT/BIDIR_EXTRA_DIM would. */
    private static INDArray[] nativeLstmLayer(INDArray x, INDArray wx, INDArray wh, INDArray b,
                                                LSTMLayerConfig config, int numOutputs) {
        return nativeLstmLayer(x, wx, wh, b, null, config, numOutputs);
    }

    /** Same as {@link #nativeLstmLayer(INDArray, INDArray, INDArray, INDArray, LSTMLayerConfig, int)}
     *  but threading a per-batch {@code seqLenArr} through to the native op exactly as {@code
     *  rnnTimeLoop}'s callers do, so masked rows are ground-truthed by native's own masking rather
     *  than by a second, test-local implementation of it. */
    private static INDArray[] nativeLstmLayer(INDArray x, INDArray wx, INDArray wh, INDArray b, INDArray seqLenArr,
                                                LSTMLayerConfig config, int numOutputs) {
        LSTMDataFormat format = config.getLstmdataformat();
        long sL;
        long bS;
        switch (format) {
            case NTS:
                bS = x.size(0);
                sL = x.size(1);
                break;
            case NST:
                bS = x.size(0);
                sL = x.size(2);
                break;
            case TNS:
            default:
                sL = x.size(0);
                bS = x.size(1);
                break;
        }
        long hiddenSize = wh.size(0);
        List<INDArray> outputs = new ArrayList<>();
        if (config.isRetFullSequence()) {
            outputs.add(Nd4j.create(x.dataType(), fullSequenceShape(format, sL, bS, hiddenSize)));
        }
        if (config.isRetLastH()) {
            outputs.add(Nd4j.create(x.dataType(), bS, hiddenSize));
        }
        if (config.isRetLastC()) {
            outputs.add(Nd4j.create(x.dataType(), bS, hiddenSize));
        }
        LSTMLayerWeights weights = LSTMLayerWeights.builder().iWeights(wx).irWeights(wh).iBias(b).build();
        LSTMLayer op = new LSTMLayer(x, null, null, seqLenArr, weights, config);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(outputs.toArray(new INDArray[0]));
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            throw new RuntimeException("native lstmLayer execution/context close failed", e);
        }
        return outputs.toArray(new INDArray[0]);
    }

    // ------------------------------------------------------------------
    // gru: lane x dtype x hiddenSize x linearBeforeReset x hasRecurrentBias
    // ------------------------------------------------------------------

    static Stream<Arguments> gruCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (DataType dtype : DTYPES) {
                for (long hiddenSize : HIDDEN_SIZES) {
                    for (boolean linearBeforeReset : new boolean[]{true, false}) {
                        for (boolean hasRecurrentBias : new boolean[]{true, false}) {
                            out.add(Arguments.of(lane, dtype, hiddenSize, linearBeforeReset, hasRecurrentBias));
                        }
                    }
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-{1}-h{2}-lbr{3}-bRc{4}")
    @MethodSource("gruCases")
    void testGruLaneMatrix(LaneUnderTest lane, DataType dtype, long hiddenSize,
                            boolean linearBeforeReset, boolean hasRecurrentBias) {
        lane.requireRunnable();
        long seqLen = 4, batchSize = 2, inputSize = 3;
        Nd4j.getRandom().setSeed(SEED + hiddenSize);
        INDArray xArr = Nd4j.rand(dtype, seqLen, batchSize, inputSize);
        INDArray hIArr = Nd4j.rand(dtype, batchSize, hiddenSize);
        INDArray wxArr = Nd4j.rand(dtype, inputSize, 3 * hiddenSize);
        INDArray whArr = Nd4j.rand(dtype, hiddenSize, 3 * hiddenSize);
        INDArray bArr = Nd4j.rand(dtype, 3 * hiddenSize);
        INDArray bRcArr = hasRecurrentBias ? Nd4j.rand(dtype, hiddenSize) : null;

        INDArray expected = nativeGru(xArr, hIArr, wxArr, whArr, bArr, bRcArr, linearBeforeReset);

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            SDVariable x = sd.var("x", xArr);
            SDVariable hI = sd.var("hI", hIArr);
            SDVariable wx = sd.var("wx", wxArr);
            SDVariable wh = sd.var("wh", whArr);
            SDVariable b = sd.var("b", bArr);
            SDVariable bRc = hasRecurrentBias ? sd.var("bRc", bRcArr) : null;
            SDVariable h = new GRU(sd, x, hI, wx, wh, b, bRc, linearBeforeReset).outputVariable();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String context = lane + ":gru:" + dtype + ":h=" + hiddenSize + ":lbr=" + linearBeforeReset
                    + ":bRc=" + hasRecurrentBias;
            if (provenGruLane(lane, hasRecurrentBias)) {
                INDArray inLane = lane.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), h.name()).get(h.name()), context);
                assertMatchesNative(expected, inLane, context + " in-lane");
                lane.assertEmittedInLane(sd.dsp(), "gru", DspDiagnostics.getJsonReport(), context);
            } else {
                boolean prevBlas = Nd4j.getEnvironment().isEnableBlas();
                Nd4j.getEnvironment().setEnableBlas(false);
                try {
                    for (int run = 0; run < 2; run++) {
                        INDArray actual = sd.output(Collections.emptyMap(), h.name()).get(h.name());
                        assertMatchesNative(expected, actual, context + " run=" + run);
                    }
                } finally {
                    Nd4j.getEnvironment().setEnableBlas(prevBlas);
                }
            }
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** One-shot native ground truth via the typed {@link GRU} op, helpers disabled. */
    private static INDArray nativeGru(INDArray x, INDArray hI, INDArray wx, INDArray wh, INDArray b,
                                        INDArray bRc, boolean linearBeforeReset) {
        long seqLen = x.size(0);
        long batchSize = x.size(1);
        long hiddenSize = wh.size(0);
        INDArray h = Nd4j.create(x.dataType(), seqLen, batchSize, hiddenSize);
        GRU op = new GRU(x, hI, wx, wh, b, bRc, linearBeforeReset);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(h);
            ctx.setBArguments(op.bArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            throw new RuntimeException("native gru execution/context close failed", e);
        }
        return h;
    }

    /** One-shot native ground truth for the clip-bearing {@code GRU} constructor, i.e. native's own
     *  {@code gruActivate} clip path ({@code helpers/impl/gru.cpp} lines ~144-148, applied at the
     *  combined {@code [r,u]} block ~217-227 and the candidate {@code zc} ~260-265): this is the
     *  reference the Triton lane is compared against, so the comparison exercises native's clamp,
     *  not an unclipped baseline. */
    private static INDArray nativeGruClip(INDArray x, INDArray hI, INDArray wx, INDArray wh, INDArray b,
                                            INDArray bRc, boolean linearBeforeReset, double clip) {
        long seqLen = x.size(0);
        long batchSize = x.size(1);
        long hiddenSize = wh.size(0);
        INDArray h = Nd4j.create(x.dataType(), seqLen, batchSize, hiddenSize);
        GRU op = new GRU(x, hI, wx, wh, b, bRc, null, linearBeforeReset,
                2 /*sigmoid*/, 0 /*tanh*/, clip, 0.0, 0.0, 0.0, 0.0);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(h);
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            throw new RuntimeException("native gru (clip) execution/context close failed", e);
        }
        return h;
    }

    /** gru's per-gate pre-activation clip (admitted by {@code describeGru} /
     *  {@code DenseRecurrenceContract.cpp} via {@code gruGateActivationGraph} and the
     *  {@code gruCellActivation{Not,}LinearBeforeReset(..., hasClip)} overloads). Zero lane code
     *  is needed to support this -- every {@code evalGraph(..., program.gateActivation,
     *  program.gateScalars)} / {@code program.cellActivation / cellScalars} call site in
     *  {@code TritonDenseRecurrenceProgram.cpp} (both the compile-time-unrolled and the
     *  runtime-loop paths, chosen by {@code kDenseRecurrenceMaxUnrolledTermsPerStep}'s term-count
     *  budget) consumes the prepended clip scalar generically, with no lane-local knowledge of
     *  what it means. Strict Triton compilation IS asserted here -- hiddenSize sweeps past the
     *  budget (gru's 3 gates * hiddenSize * (3 + hiddenSize) crosses 4096 between hiddenSize=32
     *  and 64) into the runtime-loop path to prove admission holds on both sides of that boundary.
     *  Always passes
     *  a non-null recurrent bias so every case satisfies {@link #provenGruLane}'s own
     *  {@code hasRecurrentBias} requirement. */
    @ParameterizedTest(name = "gruClip-h{0}-lbr{1}")
    @MethodSource("gruClipCases")
    void testGruClipTritonLane(long hiddenSize, boolean linearBeforeReset) {
        LaneUnderTest.TRITON.requireRunnable();
        long seqLen = 4, batchSize = 2, inputSize = 3;
        Nd4j.getRandom().setSeed(SEED + hiddenSize + 2);
        INDArray xArr = Nd4j.rand(DataType.FLOAT, seqLen, batchSize, inputSize);
        INDArray hIArr = Nd4j.rand(DataType.FLOAT, batchSize, hiddenSize);
        INDArray wxArr = Nd4j.rand(DataType.FLOAT, inputSize, 3 * hiddenSize);
        INDArray whArr = Nd4j.rand(DataType.FLOAT, hiddenSize, 3 * hiddenSize);
        INDArray bArr = Nd4j.rand(DataType.FLOAT, 3 * hiddenSize);
        INDArray bRcArr = Nd4j.rand(DataType.FLOAT, hiddenSize);
        final double clip = 0.5;

        INDArray expected = nativeGruClip(xArr, hIArr, wxArr, whArr, bArr, bRcArr, linearBeforeReset, clip);

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = LaneUnderTest.TRITON.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            SDVariable x = sd.var("x", xArr);
            SDVariable hI = sd.var("hI", hIArr);
            SDVariable wx = sd.var("wx", wxArr);
            SDVariable wh = sd.var("wh", whArr);
            SDVariable b = sd.var("b", bArr);
            SDVariable bRc = sd.var("bRc", bRcArr);
            SDVariable h = new GRU(sd, x, hI, wx, wh, b, bRc, null, linearBeforeReset,
                    2 /*sigmoid*/, 0 /*tanh*/, clip, 0.0, 0.0, 0.0, 0.0).outputVariable();
            sd.setGraphExecutionMode(LaneUnderTest.TRITON.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String context = "gruClip=" + clip + ":h=" + hiddenSize + ":lbr=" + linearBeforeReset;
            INDArray actual = LaneUnderTest.TRITON.executeInLane(sd,
                    () -> sd.output(Collections.emptyMap(), h.name()).get(h.name()), context);
            assertMatchesNative(expected, actual, context);
            LaneUnderTest.TRITON.assertEmittedInLane(sd.dsp(), "gru", DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    static Stream<Arguments> gruClipCases() {
        List<Arguments> out = new ArrayList<>();
        for (long hiddenSize : new long[]{32L, 64L, 65L, 128L, 257L}) {
            for (boolean lbr : new boolean[]{true, false}) {
                out.add(Arguments.of(hiddenSize, lbr));
            }
        }
        return out.stream();
    }

    /** gru's seqLen/maxTimeStep masking (ADR-0159 item E): admitted through the same
     *  live/advance counter and freeze/zero select that lstmLayer's masking uses
     *  ({@code DenseRecurrenceTemplates.h}), driven here through the raw-iArgs {@code GRU}
     *  constructor's {@code sequenceLengths} slot (native {@code gru}'s optional 6th input,
     *  {@code helpers/impl/gru.cpp}'s {@code gruTimeLoop}). Covers a content-neutral full-length
     *  mask (isolates wiring from masking math) and a mixed-length batch including a zero-length
     *  row (h holds hI the whole way, output all-zero) and a partial row (stops after 2 of 4
     *  steps) alongside a full-length row. */
    @Test
    void testGruSeqLenTritonLane() {
        LaneUnderTest.TRITON.requireRunnable();
        long seqLen = 4, batchSize = 2, inputSize = 3, hiddenSize = 5;
        Nd4j.getRandom().setSeed(SEED + 3);
        INDArray wxArr = Nd4j.rand(DataType.FLOAT, inputSize, 3 * hiddenSize);
        INDArray whArr = Nd4j.rand(DataType.FLOAT, hiddenSize, 3 * hiddenSize);
        INDArray bArr = Nd4j.rand(DataType.FLOAT, 3 * hiddenSize);

        INDArray xArr = Nd4j.rand(DataType.FLOAT, seqLen, batchSize, inputSize);
        INDArray hIArr = Nd4j.rand(DataType.FLOAT, batchSize, hiddenSize);
        INDArray fullSeqLenArr = Nd4j.create(DataType.INT32, batchSize).assign(seqLen);
        INDArray fullExpected = nativeGruSeqLen(xArr, hIArr, wxArr, whArr, bArr, fullSeqLenArr);
        assertGruForcedTritonMatchesInLane(xArr, hIArr, wxArr, whArr, bArr, fullSeqLenArr, fullExpected,
                "seqLen=full");

        long mixedBatchSize = 3;
        Nd4j.getRandom().setSeed(SEED + 4);
        INDArray xMixed = Nd4j.rand(DataType.FLOAT, seqLen, mixedBatchSize, inputSize);
        INDArray hIMixed = Nd4j.rand(DataType.FLOAT, mixedBatchSize, hiddenSize);
        INDArray seqLenMixed = Nd4j.createFromArray(0, 2, 4);
        INDArray mixedExpected = nativeGruSeqLen(xMixed, hIMixed, wxArr, whArr, bArr, seqLenMixed);
        assertGruForcedTritonMatchesInLane(xMixed, hIMixed, wxArr, whArr, bArr, seqLenMixed, mixedExpected,
                "seqLen=mixed[0,2,4]");
    }

    /** One-shot native ground truth via the seqLen-aware {@code GRU} constructor, helpers
     *  disabled, default sigmoid/tanh activations and no clip (matching {@link #nativeGru}'s
     *  math exactly, just with sequenceLengths wired through). */
    private static INDArray nativeGruSeqLen(INDArray x, INDArray hI, INDArray wx, INDArray wh, INDArray b,
                                               INDArray seqLenArr) {
        long seqLen = x.size(0);
        long batchSize = x.size(1);
        long hiddenSize = wh.size(0);
        INDArray h = Nd4j.create(x.dataType(), seqLen, batchSize, hiddenSize);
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
            throw new RuntimeException("native gru (seqLen) execution/context close failed", e);
        }
        return h;
    }

    private void assertGruForcedTritonMatchesInLane(INDArray x, INDArray hI, INDArray wx, INDArray wh, INDArray b,
                                                       INDArray seqLenArr, INDArray expected, String context) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = LaneUnderTest.TRITON.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            // wx/wh/b may be shared with a sibling call (e.g. the full-length and mixed-seqLen
            // cases in testGruSeqLenTritonLane reuse the same weight arrays); sd.close() closes
            // every array bound via sd.var(), so bind dup()s here to keep the caller's arrays
            // usable for a later native reference or lane call after this SameDiff closes.
            SDVariable xVar = sd.var("x", x);
            SDVariable hIVar = sd.var("hI", hI);
            SDVariable wxVar = sd.var("wx", wx.dup());
            SDVariable whVar = sd.var("wh", wh.dup());
            SDVariable bVar = sd.var("b", b.dup());
            SDVariable seqLenVar = sd.var("seqLen", seqLenArr);
            SDVariable h = new GRU(sd, xVar, hIVar, wxVar, whVar, bVar, null, seqLenVar, true,
                    2 /*sigmoid*/, 0 /*tanh*/, -1.0 /*no clip*/, 0.0, 0.0, 0.0, 0.0).outputVariable();
            sd.setGraphExecutionMode(LaneUnderTest.TRITON.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            INDArray actual = LaneUnderTest.TRITON.executeInLane(sd,
                    () -> sd.output(Collections.emptyMap(), h.name()).get(h.name()), context);
            assertMatchesNative(expected, actual, context);
            LaneUnderTest.TRITON.assertEmittedInLane(sd.dsp(), "gru", DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ------------------------------------------------------------------
    // gru candidate activation edge cases: native parity
    // for the activation equations DenseRecurrenceContract.cpp's denseRecurrenceActivation binds
    // from KernelSpecBuiltinRegistration.h -- the exact named equation each activation's own
    // standalone KernelSpec row binds (eluEquation/expm1Equation, softSignEquation,
    // leakyReluEquation) -- instead of restating that math. Isolates the candidate ("c") gate
    // pre-activation to an exact scalar by zeroing every Wx/Wh column feeding it and driving the
    // bias directly -- gru's gate order is [reset, update, cell] (DenseRecurrenceContract.cpp's
    // describeGru doc comment, matching helpers/impl/gru.cpp's "b r and u biases [2*nOut]" / "bc c
    // biases [nOut]"), so with hiddenSize=1 the bias at index 2 IS the candidate pre-activation zc,
    // unaffected by linearBeforeReset (both gruCellActivation{Not,}LinearBeforeReset reduce to
    // plain "bc" once every Wx/Wh column feeding zc is zero) and by hI (seqLen=1, so the only
    // step's h_prev contribution is zeroed through Wh too). With r=u=sigmoid(0)=0.5 (reset/update
    // bias also zero) and hI=0, h = (1 - u) * candidateAct(zc) = 0.5 * candidateAct(zc) exactly.
    // Native comparison goes through the same raw-iArgs GRU constructor testGruClipTritonLane
    // already uses, varying only candidateActivation/candidateAlpha/candidateBeta, so the
    // reference exercises native's own activation functor (lstmLayerActivation,
    // helpers/impl/lstmLayer.cpp) on the identical zc.
    //
    // ELU (id 8) cases are zc <= 0, with one exception documented below: ELU's own equation is
    // select(x >= 0, x, alpha * expm1(x)). For zc > 0 the identity branch is the one the
    // OBSERVABLE output reflects (ExprGraph select() still computes both sides as data, but only
    // the selected side reaches h), so expm1Equation's HALF overflow->65504 cap can never be
    // observed through ELU's own output for any zc >= 0 -- not a test gap, a structural
    // consequence of ELU's formula that holds for native's sd_elu too. "eluHalfPositiveBoundary"
    // below exploits that fact in the other direction: it proves the identity branch stays exact
    // (no NaN/inf leaking in from the untaken alpha*expm1(zc) sibling) at the exact magnitude
    // where expm1 would saturate if it were observable.
    // ------------------------------------------------------------------

    static Stream<Arguments> gruCandidateActivationHalfEdgeCases() {
        return Stream.of(
                // ELU (id 8), alpha=1: tiny |x| < 1e-5 is the range where exp(x) - 1 cancels bits
                // that expm1 must not, in FLOAT.
                Arguments.of("eluTinyNegative", 8, -1e-6, 1.0, 0.0, DataType.FLOAT),
                // ELU: around -0.5, the ordinary operating range, in FLOAT.
                Arguments.of("eluNegativeHalf", 8, -0.5, 1.0, 0.0, DataType.FLOAT),
                // ELU: negative tail, deep in sdExpm1's own [-88, 88] clamp: the shared EXPM1
                // composition takes its k <= -2 branch, where 2^k underflows below float32's
                // half-ULP of 1, so the result rounds to exactly -1 the same way native's platform
                // expm1(-80) also rounds to exactly -1 in double before the f32 narrow. FLOAT.
                Arguments.of("eluLargeNegative", 8, -80.0, 1.0, 0.0, DataType.FLOAT),
                // ELU: one case among several here, not the only HALF case in this file -- negative
                // tail under HALF storage (expm1(-10) ~= -0.9999546), exercising storage-rounding
                // precision near -1.
                Arguments.of("eluHalfNegativeTail", 8, -10.0, 1.0, 0.0, DataType.HALF),
                // ELU: tiny |x| under HALF storage, combining the cancellation regime with HALF
                // rounding (not exercised together by the FLOAT cases above).
                Arguments.of("eluHalfTinyNegative", 8, -1e-4, 1.0, 0.0, DataType.HALF),
                // ELU: positive preactivation at the exact magnitude (~11.09) where native's HALF
                // sd_expm1 would saturate toward 65504 if its result reached the output -- see the
                // class comment above for why it structurally cannot for ELU. Asserts the identity
                // branch alone (lane == native == zc) at that boundary.
                Arguments.of("eluHalfPositiveBoundary", 8, 12.0, 1.0, 0.0, DataType.HALF),
                // SoftSign (id 9, no alpha/beta): a magnitude where HALF's 10-bit mantissa makes
                // softSignEquation's storageRound(1 + |x|) -- rounding the SUM to HALF before
                // dividing -- diverge from computing 1 + |x| at full compute precision and rounding
                // only the final quotient. At |x| ~= 2048 the HALF ULP is 2, so the sum's fractional
                // part is lost before the divide, not after.
                Arguments.of("softSignHalfRounding", 9, 2048.5, 0.0, 0.0, DataType.HALF),
                // LeakyReLU (id 4): alpha = 0.1 is not exactly representable in half (or in any
                // binary float); zc < 0 so the alpha * zc branch is the one the output observably
                // reflects, exercising leakyReluEquation's storageRound(alpha) rounding step.
                Arguments.of("leakyReluHalfAlpha", 4, -100.0, 0.1, 0.0, DataType.HALF)
        );
    }

    @ParameterizedTest(name = "gruCandidateActivation-{0}-id={1}-x={2}-{5}")
    @MethodSource("gruCandidateActivationHalfEdgeCases")
    void testGruCandidateActivationEdgeCasesLaneParity(String caseName, int candidateActivation, double zc,
                                                          double candidateAlpha, double candidateBeta, DataType dtype) {
        LaneUnderTest.TRITON.requireRunnable();
        long hiddenSize = 1, batchSize = 1, seqLen = 1, inputSize = 1;

        INDArray xArr = Nd4j.zeros(dtype, seqLen, batchSize, inputSize);
        INDArray hIArr = Nd4j.zeros(dtype, batchSize, hiddenSize);
        INDArray wxArr = Nd4j.zeros(dtype, inputSize, 3 * hiddenSize);
        INDArray whArr = Nd4j.zeros(dtype, hiddenSize, 3 * hiddenSize);
        INDArray bArr = Nd4j.zeros(dtype, 3 * hiddenSize);
        bArr.putScalar(2, zc);  // gate order [reset, update, cell] -- index 2 is the candidate bias.

        INDArray expected = nativeGruActivation(xArr, hIArr, wxArr, whArr, bArr, candidateActivation,
                candidateAlpha, candidateBeta);

        int ranLanes = 0;
        for (LaneUnderTest lane : new LaneUnderTest[]{LaneUnderTest.TRITON, LaneUnderTest.VULKAN}) {
            if (!lane.runnableHere()) continue;
            ranLanes++;
            boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
            Runnable restoreLane = lane.applyEnvironment();
            try (SameDiff sd = SameDiff.create();
                 DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                         DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK)) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                DspDiagnostics.clear();
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

                // xArr/hIArr/wxArr/whArr/bArr are shared across every lane in this loop; sd.close()
                // closes every array bound via sd.var(), so bind dup()s to keep them usable for
                // the next lane iteration after this SameDiff closes.
                SDVariable x = sd.var("x", xArr.dup());
                SDVariable hI = sd.var("hI", hIArr.dup());
                SDVariable wx = sd.var("wx", wxArr.dup());
                SDVariable wh = sd.var("wh", whArr.dup());
                SDVariable b = sd.var("b", bArr.dup());
                SDVariable h = new GRU(sd, x, hI, wx, wh, b, null, null, false,
                        2 /*sigmoid*/, candidateActivation, -1.0 /*no clip*/, 0.0, 0.0,
                        candidateAlpha, candidateBeta).outputVariable();
                sd.setGraphExecutionMode(lane.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                String context = lane + ":gru:act=" + candidateActivation + ":" + caseName + ":zc=" + zc + ":" + dtype;
                // provenGruLane ignores hasRecurrentBias and is unconditionally true for TRITON
                // (gru's uncapped path is liftable at every hiddenSize, for every candidate
                // activation id); strict compiled-lane proof here is the same guard
                // testGruClipTritonLane already asserts for its own gate-clip coverage, now
                // covering this candidate-activation path instead. VULKAN is not modeled by
                // provenGruLane in this file (see its own javadoc), so it stays correctness-only
                // here like every other VULKAN cell.
                INDArray actual = lane == LaneUnderTest.TRITON
                        ? lane.executeInLane(sd, () -> sd.output(Collections.emptyMap(), h.name()).get(h.name()),
                                context)
                        : sd.output(Collections.emptyMap(), h.name()).get(h.name());
                assertMatchesNative(expected, actual, context);
                if (lane == LaneUnderTest.TRITON) {
                    lane.assertEmittedInLane(sd.dsp(), "gru", DspDiagnostics.getJsonReport(), context);
                }
            } finally {
                restoreLane.run();
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }
        }
        assumeTrue(ranLanes > 0, "neither TRITON nor VULKAN runs in this batch");
    }

    /** One-shot native ground truth for a GRU with a given candidate activation, via the same
     *  raw-iArgs constructor {@link #nativeGruClip} uses: no recurrent bias, no clip (sentinel -1),
     *  linearBeforeReset=false (irrelevant here -- Whc is zero, so both reset-gating conventions
     *  give the identical zc). */
    private static INDArray nativeGruActivation(INDArray x, INDArray hI, INDArray wx, INDArray wh, INDArray b,
                                                  int candidateActivation, double candidateAlpha,
                                                  double candidateBeta) {
        long seqLen = x.size(0);
        long batchSize = x.size(1);
        long hiddenSize = wh.size(0);
        INDArray h = Nd4j.create(x.dataType(), seqLen, batchSize, hiddenSize);
        GRU op = new GRU(x, hI, wx, wh, b, null, null, false,
                2 /*sigmoid*/, candidateActivation, -1.0 /*no clip*/, 0.0, 0.0, candidateAlpha, candidateBeta);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(h);
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            throw new RuntimeException("native gru (candidate activation) execution/context close failed", e);
        }
        return h;
    }

    // ------------------------------------------------------------------
    // sru: lane x dtype x hiddenSize (proven on TRITON/CPU_MLIR at every hiddenSize, like gru)
    // ------------------------------------------------------------------

    static Stream<Arguments> sruCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (DataType dtype : DTYPES) {
                for (long hiddenSize : HIDDEN_SIZES) {
                    out.add(Arguments.of(lane, dtype, hiddenSize));
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-{1}-h{2}")
    @MethodSource("sruCases")
    void testSruLaneMatrix(LaneUnderTest lane, DataType dtype, long hiddenSize) {
        lane.requireRunnable();
        // SRU keeps hidden size == input/feature size (no recurrent GEMM): x,c0 share hiddenSize.
        long batchSize = 2, time = 4;
        Nd4j.getRandom().setSeed(SEED + hiddenSize);
        INDArray xArr = Nd4j.rand(dtype, batchSize, hiddenSize, time);
        INDArray wArr = Nd4j.rand(dtype, 3 * hiddenSize, hiddenSize);
        INDArray bArr = Nd4j.rand(dtype, 2 * hiddenSize);
        INDArray c0Arr = Nd4j.rand(dtype, batchSize, hiddenSize);

        INDArray[] expected = nativeSru(xArr, wArr, bArr, c0Arr);

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            SDVariable x = sd.var("x", xArr);
            SDVariable w = sd.var("w", wArr);
            SDVariable b = sd.var("b", bArr);
            SDVariable c0 = sd.var("c0", c0Arr);
            SRUWeights weights = SRUWeights.builder().weights(w).bias(b).build();
            SRU op = new SRU(sd, x, c0, null, weights);
            SDVariable[] out = op.outputVariables();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String context = lane + ":sru:" + dtype + ":h=" + hiddenSize;
            if (provenSruLane(lane, hiddenSize)) {
                Map<String, INDArray> inLane = lane.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), out[0].name(), out[1].name()), context);
                assertMatchesNative(expected[0], inLane.get(out[0].name()), context + " out=h in-lane");
                assertMatchesNative(expected[1], inLane.get(out[1].name()), context + " out=c in-lane");
                lane.assertEmittedInLane(sd.dsp(), "sru", DspDiagnostics.getJsonReport(), context);
            } else {
                boolean prevBlas = Nd4j.getEnvironment().isEnableBlas();
                Nd4j.getEnvironment().setEnableBlas(false);
                try {
                    for (int run = 0; run < 2; run++) {
                        Map<String, INDArray> result = sd.output(Collections.emptyMap(), out[0].name(), out[1].name());
                        assertMatchesNative(expected[0], result.get(out[0].name()), context + " out=h run=" + run);
                        assertMatchesNative(expected[1], result.get(out[1].name()), context + " out=c run=" + run);
                    }
                } finally {
                    Nd4j.getEnvironment().setEnableBlas(prevBlas);
                }
            }
            // sru is unconditionally liftable above the budget too (provenSruLane's own comment),
            // so every TRITON/CPU_MLIR cell above asserted strict compiled-lane proof, not just
            // the small ones -- there is no declined-to-native sru cell left on those two lanes.
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** One-shot native ground truth via the typed {@link SRU} op, helpers disabled. Returns {h, c}. */
    private static INDArray[] nativeSru(INDArray x, INDArray w, INDArray b, INDArray c0) {
        long batchSize = x.size(0);
        long hiddenSize = x.size(1);
        long time = x.size(2);
        INDArray h = Nd4j.create(x.dataType(), batchSize, hiddenSize, time);
        INDArray c = Nd4j.create(x.dataType(), batchSize, hiddenSize, time);
        SRUWeights weights = SRUWeights.builder().iWeights(w).iBias(b).build();
        SRU op = new SRU(x, c0, weights);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(h, c);
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            throw new RuntimeException("native sru execution/context close failed", e);
        }
        return new INDArray[]{h, c};
    }

    // ------------------------------------------------------------------
    // Feature axes: dataFormat, direction, seqLen and peephole -- each admitted by
    // DenseRecurrenceContract.cpp through the dataFormat-aware indexing, per-pass loop,
    // seqLen-masking and (R4-2) Wp peephole terms in DenseRecurrenceTemplates.h, so these assert
    // strict Triton compilation (assertEmittedInLane) in addition to numeric correctness.
    // ------------------------------------------------------------------

    @Test
    void testLstmLayerDataFormatAxisTritonLane() {
        LaneUnderTest.TRITON.requireRunnable();
        long seqLen = 4, batchSize = 2, inputSize = 3, hiddenSize = 5;
        for (LSTMDataFormat format : new LSTMDataFormat[]{LSTMDataFormat.NTS, LSTMDataFormat.NST}) {
            Nd4j.getRandom().setSeed(SEED + format.ordinal());
            INDArray xArr = xForFormat(format, seqLen, batchSize, inputSize);
            INDArray wxArr = Nd4j.rand(DataType.FLOAT, inputSize, 4 * hiddenSize);
            INDArray whArr = Nd4j.rand(DataType.FLOAT, hiddenSize, 4 * hiddenSize);
            INDArray bArr = Nd4j.rand(DataType.FLOAT, 4 * hiddenSize);
            LSTMLayerConfig config = LSTMLayerConfig.builder()
                    .lstmdataformat(format)
                    .directionMode(LSTMDirectionMode.FWD)
                    .gateAct(LSTMActivations.SIGMOID)
                    .cellAct(LSTMActivations.TANH)
                    .outAct(LSTMActivations.TANH)
                    .retFullSequence(true)
                    .retLastH(false)
                    .retLastC(false)
                    .cellClip(0)
                    .build();
            INDArray[] expected = nativeLstmLayer(xArr, wxArr, whArr, bArr, config, 1);
            assertLstmLayerForcedTritonMatchesInLane(xArr, wxArr, whArr, bArr, null, config, expected,
                    "dataFormat=" + format);
        }
    }

    @Test
    void testLstmLayerBackwardDirectionTritonLane() {
        LaneUnderTest.TRITON.requireRunnable();
        long seqLen = 4, batchSize = 2, inputSize = 3, hiddenSize = 5;
        Nd4j.getRandom().setSeed(SEED);
        INDArray xArr = Nd4j.rand(DataType.FLOAT, seqLen, batchSize, inputSize);
        INDArray wxArr = Nd4j.rand(DataType.FLOAT, inputSize, 4 * hiddenSize);
        INDArray whArr = Nd4j.rand(DataType.FLOAT, hiddenSize, 4 * hiddenSize);
        INDArray bArr = Nd4j.rand(DataType.FLOAT, 4 * hiddenSize);
        LSTMLayerConfig config = LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(LSTMDirectionMode.BWD)
                .gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH)
                .outAct(LSTMActivations.TANH)
                .retFullSequence(true)
                .retLastH(false)
                .retLastC(false)
                .cellClip(0)
                .build();
        INDArray[] expected = nativeLstmLayer(xArr, wxArr, whArr, bArr, config, 1);
        assertLstmLayerForcedTritonMatchesInLane(xArr, wxArr, whArr, bArr, null, config, expected, "direction=BWD");
    }

    /** Native ground truth for {@code hasPH} (peephole): generalized over retLastH/retLastC/
     *  seqLen/direction the way {@link #nativeLstmLayer} is for the no-peephole case, but reusing
     *  {@link #fullSequenceShape}/{@link #biDirLastStateShape} since this test only drives FWD
     *  and BIDIR_SUM (both of which {@link #fullSequenceShape} already states correctly -- it is
     *  only CONCAT/EXTRA_DIM's WIDENED shape it does not cover). {@code hiddenSize} is passed
     *  explicitly rather than read off {@code wh.size(0)}, which is the direction axis (2), not
     *  hiddenSize, once {@code wh} is bidirectional-shaped -- the same reason {@link
     *  #nativeLstmLayerBidirectionalSum} cannot reuse {@link #nativeLstmLayer} either. */
    private static INDArray[] nativeLstmLayerPeephole(INDArray x, INDArray wx, INDArray wh, INDArray b, INDArray wp,
                                                         INDArray seqLenArr, LSTMLayerConfig config,
                                                         long hiddenSize) {
        LSTMDataFormat format = config.getLstmdataformat();
        boolean bidir = config.getDirectionMode() != LSTMDirectionMode.FWD
                && config.getDirectionMode() != LSTMDirectionMode.BWD;
        long sL, bS;
        switch (format) {
            case NTS:
                bS = x.size(0);
                sL = x.size(1);
                break;
            case NST:
                bS = x.size(0);
                sL = x.size(2);
                break;
            case TNS:
            default:
                sL = x.size(0);
                bS = x.size(1);
                break;
        }
        List<INDArray> outputs = new ArrayList<>();
        if (config.isRetFullSequence())
            outputs.add(Nd4j.create(x.dataType(), fullSequenceShape(format, sL, bS, hiddenSize)));
        if (config.isRetLastH())
            outputs.add(Nd4j.create(x.dataType(), bidir ? biDirLastStateShape(bS, hiddenSize)
                    : new long[]{bS, hiddenSize}));
        if (config.isRetLastC())
            outputs.add(Nd4j.create(x.dataType(), bidir ? biDirLastStateShape(bS, hiddenSize)
                    : new long[]{bS, hiddenSize}));
        LSTMLayerWeights weights = LSTMLayerWeights.builder()
                .iWeights(wx).irWeights(wh).iBias(b).iPeepholeWeights(wp).build();
        LSTMLayer op = new LSTMLayer(x, null, null, seqLenArr, weights, config);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(outputs.toArray(new INDArray[0]));
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            throw new RuntimeException("native lstmLayer (peephole) execution/context close failed", e);
        }
        return outputs.toArray(new INDArray[0]);
    }

    /** Like {@link #assertLstmLayerForcedTritonMatchesInLane} but also wires peephole weights
     *  through the weights builder's {@code peepholeWeights} slot (R4-2: {@code
     *  DenseRecurrenceContract.cpp}'s {@code hasPH} admission). */
    private void assertLstmLayerPeepholeForcedTritonMatchesInLane(INDArray x, INDArray wx, INDArray wh, INDArray b,
                                                                     INDArray wp, INDArray seqLenArr,
                                                                     LSTMLayerConfig config, INDArray[] expected,
                                                                     String context) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = LaneUnderTest.TRITON.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            SDVariable xVar = sd.var("x", x);
            SDVariable wxVar = sd.var("wx", wx);
            SDVariable whVar = sd.var("wh", wh);
            SDVariable bVar = sd.var("b", b);
            SDVariable wpVar = sd.var("wp", wp);
            LSTMLayerWeights weights = LSTMLayerWeights.builder()
                    .weights(wxVar).rWeights(whVar).bias(bVar).peepholeWeights(wpVar).build();
            SDVariable[] out;
            if (seqLenArr != null) {
                SDVariable seqLenVar = sd.var("seqLen", seqLenArr);
                out = sd.rnn().lstmLayer(xVar, null, null, seqLenVar, weights, config);
            } else {
                out = sd.rnn().lstmLayer(xVar, weights, config);
            }
            sd.setGraphExecutionMode(LaneUnderTest.TRITON.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            String[] names = new String[expected.length];
            for (int i = 0; i < expected.length; i++) names[i] = out[i].name();
            Map<String, INDArray> result = LaneUnderTest.TRITON.executeInLane(sd,
                    () -> sd.output(Collections.emptyMap(), names), context);
            for (int i = 0; i < expected.length; i++) {
                assertMatchesNative(expected[i], result.get(names[i]), context + " out=" + i);
            }
            LaneUnderTest.TRITON.assertEmittedInLane(sd.dsp(), "lstmLayer", DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** {@code hasPH} peephole connections (R4-2): FWD with full sequence + retLastH + retLastC
     *  (in-lane + parity, strict Triton compilation via {@link
     *  #assertLstmLayerPeepholeForcedTritonMatchesInLane}), then peephole combined with
     *  BIDIR_SUM and the mixed {@code [0,2,4]} per-batch seqLen pattern -- proving peephole
     *  composes with both the per-pass bidirectional loop and seqLen masking, not only the plain
     *  forward case. */
    @Test
    void testLstmLayerPeepholeTritonLane() {
        LaneUnderTest.TRITON.requireRunnable();
        long seqLen = 4, batchSize = 2, inputSize = 3, hiddenSize = 5;
        Nd4j.getRandom().setSeed(SEED);
        INDArray xArr = Nd4j.rand(DataType.FLOAT, seqLen, batchSize, inputSize);
        INDArray wxArr = Nd4j.rand(DataType.FLOAT, inputSize, 4 * hiddenSize);
        INDArray whArr = Nd4j.rand(DataType.FLOAT, hiddenSize, 4 * hiddenSize);
        INDArray bArr = Nd4j.rand(DataType.FLOAT, 4 * hiddenSize);
        INDArray wpArr = Nd4j.rand(DataType.FLOAT, 3 * hiddenSize);
        LSTMLayerConfig config = LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(LSTMDirectionMode.FWD)
                .gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH)
                .outAct(LSTMActivations.TANH)
                .retFullSequence(true)
                .retLastH(true)
                .retLastC(true)
                .cellClip(0)
                .build();
        INDArray[] expected = nativeLstmLayerPeephole(xArr, wxArr, whArr, bArr, wpArr, null, config, hiddenSize);
        assertLstmLayerPeepholeForcedTritonMatchesInLane(xArr, wxArr, whArr, bArr, wpArr, null, config, expected,
                "peephole");

        long mixedBatchSize = 3;
        Nd4j.getRandom().setSeed(SEED + 51);
        INDArray wx2 = Nd4j.rand(DataType.FLOAT, 2, inputSize, 4 * hiddenSize);
        INDArray wh2 = Nd4j.rand(DataType.FLOAT, 2, hiddenSize, 4 * hiddenSize);
        INDArray b2 = Nd4j.rand(DataType.FLOAT, 2, 4 * hiddenSize);
        INDArray wp2 = Nd4j.rand(DataType.FLOAT, 2, 3 * hiddenSize);
        LSTMLayerConfig configSum = LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(LSTMDirectionMode.BIDIR_SUM)
                .gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH)
                .outAct(LSTMActivations.TANH)
                .retFullSequence(true)
                .retLastH(false)
                .retLastC(false)
                .cellClip(0)
                .build();
        INDArray xMixed = Nd4j.rand(DataType.FLOAT, seqLen, mixedBatchSize, inputSize);
        INDArray seqLenMixed = Nd4j.createFromArray(0, 2, 4);
        INDArray[] expectedSum = nativeLstmLayerPeephole(xMixed, wx2, wh2, b2, wp2, seqLenMixed, configSum,
                hiddenSize);
        assertLstmLayerPeepholeForcedTritonMatchesInLane(xMixed, wx2, wh2, b2, wp2, seqLenMixed, configSum,
                expectedSum, "peephole:BIDIR_SUM:seqLen=mixed[0,2,4]");
    }

    @Test
    void testLstmLayerSeqLenTritonLane() {
        LaneUnderTest.TRITON.requireRunnable();
        long seqLen = 4, batchSize = 2, inputSize = 3, hiddenSize = 5;
        Nd4j.getRandom().setSeed(SEED);
        INDArray xArr = Nd4j.rand(DataType.FLOAT, seqLen, batchSize, inputSize);
        INDArray wxArr = Nd4j.rand(DataType.FLOAT, inputSize, 4 * hiddenSize);
        INDArray whArr = Nd4j.rand(DataType.FLOAT, hiddenSize, 4 * hiddenSize);
        INDArray bArr = Nd4j.rand(DataType.FLOAT, 4 * hiddenSize);
        LSTMLayerConfig config = LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(LSTMDirectionMode.FWD)
                .gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH)
                .outAct(LSTMActivations.TANH)
                .retFullSequence(true)
                .retLastH(true)
                .retLastC(true)
                .cellClip(0)
                .build();

        // Full length for every batch element -- a content-neutral mask -- isolates the
        // hasSeqLen wiring from the masking math itself.
        INDArray fullSeqLenArr = Nd4j.create(DataType.INT32, batchSize).assign(seqLen);
        INDArray[] fullExpected = nativeLstmLayer(xArr, wxArr, whArr, bArr, fullSeqLenArr, config, 3);
        assertLstmLayerForcedTritonMatchesInLane(xArr, wxArr, whArr, bArr, fullSeqLenArr, config, fullExpected,
                "seqLen=full");

        // Mixed per-batch lengths, including a zero-length row (batch 0: no valid timestep, so
        // state stays at its carried initial value and the full-sequence output is all-zero) and
        // a partial row (batch 1: stops after 2 of 4 steps) alongside a full-length row (batch 2).
        long mixedBatchSize = 3;
        Nd4j.getRandom().setSeed(SEED + 1);
        INDArray xMixed = Nd4j.rand(DataType.FLOAT, seqLen, mixedBatchSize, inputSize);
        INDArray seqLenMixed = Nd4j.createFromArray(0, 2, 4);
        INDArray[] mixedExpected = nativeLstmLayer(xMixed, wxArr, whArr, bArr, seqLenMixed, config, 3);
        assertLstmLayerForcedTritonMatchesInLane(xMixed, wxArr, whArr, bArr, seqLenMixed, config, mixedExpected,
                "seqLen=mixed[0,2,4]");
    }

    /** lstmLayer's bidirectional-sum direction (directionMode BIDIR_SUM, lstmLayer.cpp's
     *  {@code directionMode <= 2} branch): Wx/Wh/b double their leading axis to {@code [2, ...]}
     *  (two independent passes, forward and backward) but the full-sequence output shape stays
     *  {@code [sL, bS, nOut]} -- unlike BIDIR_CONCAT/BIDIR_EXTRA_DIM, which widen or add an axis
     *  and so need their own output-shape helper, not covered by this test. */
    @Test
    void testLstmLayerBidirectionalSumTritonLane() {
        LaneUnderTest.TRITON.requireRunnable();
        long seqLen = 4, batchSize = 2, inputSize = 3, hiddenSize = 5;
        Nd4j.getRandom().setSeed(SEED + 7);
        INDArray xArr = Nd4j.rand(DataType.FLOAT, seqLen, batchSize, inputSize);
        INDArray wxArr = Nd4j.rand(DataType.FLOAT, 2, inputSize, 4 * hiddenSize);
        INDArray whArr = Nd4j.rand(DataType.FLOAT, 2, hiddenSize, 4 * hiddenSize);
        INDArray bArr = Nd4j.rand(DataType.FLOAT, 2, 4 * hiddenSize);
        LSTMLayerConfig config = LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(LSTMDirectionMode.BIDIR_SUM)
                .gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH)
                .outAct(LSTMActivations.TANH)
                .retFullSequence(true)
                .retLastH(false)
                .retLastC(false)
                .cellClip(0)
                .build();
        INDArray[] expected = nativeLstmLayerBidirectionalSum(xArr, wxArr, whArr, bArr, config, hiddenSize);
        assertLstmLayerForcedTritonMatchesInLane(xArr, wxArr, whArr, bArr, null, config, expected,
                "direction=BIDIR_SUM");

        // BIDIR_CONCAT/BIDIR_EXTRA_DIM's mixed-seqLen [0,2,4] tests (below) are the only ones in
        // this file that combine bidirectional + per-batch seqLen masking + retLastH/retLastC --
        // SUM's own h-combine (pass 1 read-back of pass 0's just-stored h, DenseRecurrenceTemplates.h's
        // BIDIRECTIONAL_SUM combine branch) is unrelated to hLast/cLast (perPassState, mode-agnostic:
        // DenseRecurrenceTemplates.h's hLast/cLast stores branch only on `bidirectional` and
        // `hasSeqLenMask`, never on `s.direction`'s SUM/CONCAT/EXTRA_DIM distinction), so this closes
        // the parity gap and proves whether that shared, mode-agnostic path is correct independent of
        // which h-combine submode is active.
        long mixedBatchSizeLastState = 3;
        Nd4j.getRandom().setSeed(SEED + 61);
        INDArray wxSumLast = Nd4j.rand(DataType.FLOAT, 2, inputSize, 4 * hiddenSize);
        INDArray whSumLast = Nd4j.rand(DataType.FLOAT, 2, hiddenSize, 4 * hiddenSize);
        INDArray bSumLast = Nd4j.rand(DataType.FLOAT, 2, 4 * hiddenSize);
        INDArray xSumLastMixed = Nd4j.rand(DataType.FLOAT, seqLen, mixedBatchSizeLastState, inputSize);
        INDArray seqLenSumLastMixed = Nd4j.createFromArray(0, 2, 4);
        LSTMLayerConfig configSumLast = LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(LSTMDirectionMode.BIDIR_SUM)
                .gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH)
                .outAct(LSTMActivations.TANH)
                .retFullSequence(true)
                .retLastH(true)
                .retLastC(true)
                .cellClip(0)
                .build();
        INDArray[] expectedSumLast = nativeLstmLayerBidirectionalSum(xSumLastMixed, wxSumLast, whSumLast, bSumLast,
                seqLenSumLastMixed, configSumLast, hiddenSize);
        assertLstmLayerForcedTritonMatchesInLane(xSumLastMixed, wxSumLast, whSumLast, bSumLast, seqLenSumLastMixed,
                configSumLast, expectedSumLast, "direction=BIDIR_SUM:seqLen=mixed[0,2,4]");
    }

    /** One-shot native ground truth for {@code directionMode} BIDIR_SUM, where {@code wh.size(0)}
     *  is the direction axis (2), not {@code hiddenSize} -- {@link #nativeLstmLayer} can't be
     *  reused as-is since it reads hiddenSize off {@code wh.size(0)}. */
    private static INDArray[] nativeLstmLayerBidirectionalSum(INDArray x, INDArray wx, INDArray wh, INDArray b,
                                                                 LSTMLayerConfig config, long hiddenSize) {
        long seqLen = x.size(0);
        long batchSize = x.size(1);
        INDArray expected = Nd4j.create(x.dataType(), seqLen, batchSize, hiddenSize);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().iWeights(wx).irWeights(wh).iBias(b).build();
        LSTMLayer op = new LSTMLayer(x, null, null, null, weights, config);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(expected);
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            throw new RuntimeException("native lstmLayer (BIDIR_SUM) execution/context close failed", e);
        }
        return new INDArray[]{expected};
    }

    /** Like {@link #nativeLstmLayerBidirectionalSum(INDArray, INDArray, INDArray, INDArray,
     *  LSTMLayerConfig, long)} but generalized over an optional per-batch {@code seqLenArr} and
     *  {@code retLastH}/{@code retLastC} -- the SAME generalization {@link
     *  #nativeLstmLayerBidirectionalConcat} already has, needed here so BIDIR_SUM's hLast/cLast can
     *  be exercised under seqLen masking exactly like BIDIR_CONCAT/BIDIR_EXTRA_DIM are below. */
    private static INDArray[] nativeLstmLayerBidirectionalSum(INDArray x, INDArray wx, INDArray wh, INDArray b,
                                                                 INDArray seqLenArr, LSTMLayerConfig config,
                                                                 long hiddenSize) {
        long seqLen = x.size(0);
        long batchSize = x.size(1);
        List<INDArray> outputs = new ArrayList<>();
        outputs.add(Nd4j.create(x.dataType(), seqLen, batchSize, hiddenSize));
        if (config.isRetLastH()) outputs.add(Nd4j.create(x.dataType(), biDirLastStateShape(batchSize, hiddenSize)));
        if (config.isRetLastC()) outputs.add(Nd4j.create(x.dataType(), biDirLastStateShape(batchSize, hiddenSize)));
        LSTMLayerWeights weights = LSTMLayerWeights.builder().iWeights(wx).irWeights(wh).iBias(b).build();
        LSTMLayer op = new LSTMLayer(x, null, null, seqLenArr, weights, config);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(outputs.toArray(new INDArray[0]));
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            throw new RuntimeException("native lstmLayer (BIDIR_SUM, seqLen) execution/context close failed", e);
        }
        return outputs.toArray(new INDArray[0]);
    }

    /** {@code directionMode} BIDIR_CONCAT's full-sequence output: the forward/backward halves are
     *  adjacent column ranges of one {@code 2*nOut}-wide axis -- {@code lstmLayer.cpp}'s
     *  {@code DECLARE_SHAPE_FN} lines ~418-425. */
    private static long[] fullSequenceShapeConcat(LSTMDataFormat format, long sL, long bS, long nOut) {
        switch (format) {
            case NTS:
                return new long[]{bS, sL, 2 * nOut};
            case NST:
                return new long[]{bS, 2 * nOut, sL};
            case TNS:
            default:
                return new long[]{sL, bS, 2 * nOut};
        }
    }

    /** {@code directionMode} BIDIR_EXTRA_DIM's full-sequence output: a genuinely higher-rank
     *  {@code [sL, 2, bS, nOut]} tensor, independent of {@code dataFormat} ({@code
     *  lstmLayer.cpp}'s {@code DECLARE_SHAPE_FN} {@code else} branch at ~426-428 does not read
     *  {@code dataFormat} at all once {@code directionMode == 4}). */
    private static long[] fullSequenceShapeExtraDim(long sL, long bS, long nOut) {
        return new long[]{sL, 2, bS, nOut};
    }

    /** {@code retLastH}/{@code retLastC} shape for any bidirectional {@code directionMode} (SUM,
     *  CONCAT or EXTRA_DIM alike) -- {@code lstmLayer.cpp}'s {@code DECLARE_SHAPE_FN} lines
     *  ~437-440: one leading direction slot, independent of which full-sequence combine mode
     *  applies. */
    private static long[] biDirLastStateShape(long bS, long nOut) {
        return new long[]{2, bS, nOut};
    }

    /** One-shot native ground truth for {@code directionMode} BIDIR_CONCAT, generalized over
     *  {@code dataFormat} and an optional per-batch {@code seqLenArr} -- unlike {@link
     *  #nativeLstmLayerBidirectionalSum}, this also supports {@code retLastH}/{@code retLastC}
     *  since the widened-output case needs them to prove the lastH/lastC shape helper above,
     *  not only the full-sequence one. */
    private static INDArray[] nativeLstmLayerBidirectionalConcat(INDArray x, INDArray wx, INDArray wh, INDArray b,
                                                                    INDArray seqLenArr, LSTMLayerConfig config,
                                                                    long hiddenSize) {
        LSTMDataFormat format = config.getLstmdataformat();
        long sL, bS;
        switch (format) {
            case NTS:
                bS = x.size(0);
                sL = x.size(1);
                break;
            case NST:
                bS = x.size(0);
                sL = x.size(2);
                break;
            case TNS:
            default:
                sL = x.size(0);
                bS = x.size(1);
                break;
        }
        List<INDArray> outputs = new ArrayList<>();
        outputs.add(Nd4j.create(x.dataType(), fullSequenceShapeConcat(format, sL, bS, hiddenSize)));
        if (config.isRetLastH()) outputs.add(Nd4j.create(x.dataType(), biDirLastStateShape(bS, hiddenSize)));
        if (config.isRetLastC()) outputs.add(Nd4j.create(x.dataType(), biDirLastStateShape(bS, hiddenSize)));
        LSTMLayerWeights weights = LSTMLayerWeights.builder().iWeights(wx).irWeights(wh).iBias(b).build();
        LSTMLayer op = new LSTMLayer(x, null, null, seqLenArr, weights, config);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(outputs.toArray(new INDArray[0]));
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            throw new RuntimeException("native lstmLayer (BIDIR_CONCAT) execution/context close failed", e);
        }
        return outputs.toArray(new INDArray[0]);
    }

    /** Same as {@link #nativeLstmLayerBidirectionalConcat} but for {@code directionMode}
     *  BIDIR_EXTRA_DIM, whose {@code x} is always {@code [sL, bS, nIn]} regardless of which of
     *  the two {@code dataFormat} values ({@code TNS}, {@code T2NS}) this test drives it with
     *  ({@code RecurrentLayerContract.h}'s IArg-0 comment: {@code dataFormat} 3 reads {@code x}
     *  exactly like {@code dataFormat} 0). */
    private static INDArray[] nativeLstmLayerBidirectionalExtraDim(INDArray x, INDArray wx, INDArray wh, INDArray b,
                                                                      INDArray seqLenArr, LSTMLayerConfig config,
                                                                      long hiddenSize) {
        long sL = x.size(0);
        long bS = x.size(1);
        List<INDArray> outputs = new ArrayList<>();
        outputs.add(Nd4j.create(x.dataType(), fullSequenceShapeExtraDim(sL, bS, hiddenSize)));
        if (config.isRetLastH()) outputs.add(Nd4j.create(x.dataType(), biDirLastStateShape(bS, hiddenSize)));
        if (config.isRetLastC()) outputs.add(Nd4j.create(x.dataType(), biDirLastStateShape(bS, hiddenSize)));
        LSTMLayerWeights weights = LSTMLayerWeights.builder().iWeights(wx).irWeights(wh).iBias(b).build();
        LSTMLayer op = new LSTMLayer(x, null, null, seqLenArr, weights, config);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(outputs.toArray(new INDArray[0]));
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            execNativeFramework(op, ctx);
        } catch (Exception e) {
            throw new RuntimeException("native lstmLayer (BIDIR_EXTRA_DIM) execution/context close failed", e);
        }
        return outputs.toArray(new INDArray[0]);
    }

    /** {@code directionMode} BIDIR_CONCAT across every {@code dataFormat} the shape fn documents
     *  for it (TNS/NTS/NST), each with the full sequence + retLastH + retLastC, then the same
     *  mixed {@code [0,2,4]} per-batch seqLen pattern {@link #testLstmLayerSeqLenTritonLane} uses. */
    @Test
    void testLstmLayerBidirectionalConcatTritonLane() {
        LaneUnderTest.TRITON.requireRunnable();
        long seqLen = 4, inputSize = 3, hiddenSize = 5;
        for (LSTMDataFormat format : new LSTMDataFormat[]{LSTMDataFormat.TNS, LSTMDataFormat.NTS, LSTMDataFormat.NST}) {
            long batchSize = 2;
            Nd4j.getRandom().setSeed(SEED + 11 + format.ordinal());
            INDArray xArr = xForFormat(format, seqLen, batchSize, inputSize);
            INDArray wxArr = Nd4j.rand(DataType.FLOAT, 2, inputSize, 4 * hiddenSize);
            INDArray whArr = Nd4j.rand(DataType.FLOAT, 2, hiddenSize, 4 * hiddenSize);
            INDArray bArr = Nd4j.rand(DataType.FLOAT, 2, 4 * hiddenSize);
            LSTMLayerConfig config = LSTMLayerConfig.builder()
                    .lstmdataformat(format)
                    .directionMode(LSTMDirectionMode.BIDIR_CONCAT)
                    .gateAct(LSTMActivations.SIGMOID)
                    .cellAct(LSTMActivations.TANH)
                    .outAct(LSTMActivations.TANH)
                    .retFullSequence(true)
                    .retLastH(true)
                    .retLastC(true)
                    .cellClip(0)
                    .build();
            INDArray[] expected = nativeLstmLayerBidirectionalConcat(xArr, wxArr, whArr, bArr, null, config,
                    hiddenSize);
            assertLstmLayerForcedTritonMatchesInLane(xArr, wxArr, whArr, bArr, null, config, expected,
                    "direction=BIDIR_CONCAT:format=" + format);

            long mixedBatchSize = 3;
            Nd4j.getRandom().setSeed(SEED + 21 + format.ordinal());
            INDArray xMixed = xForFormat(format, seqLen, mixedBatchSize, inputSize);
            INDArray seqLenMixed = Nd4j.createFromArray(0, 2, 4);
            INDArray[] mixedExpected = nativeLstmLayerBidirectionalConcat(xMixed, wxArr, whArr, bArr, seqLenMixed,
                    config, hiddenSize);
            assertLstmLayerForcedTritonMatchesInLane(xMixed, wxArr, whArr, bArr, seqLenMixed, config, mixedExpected,
                    "direction=BIDIR_CONCAT:format=" + format + ":seqLen=mixed[0,2,4]");
        }
    }

    /** {@code directionMode} BIDIR_EXTRA_DIM across the two {@code dataFormat} values {@code
     *  lstmLayer}'s own {@code REQUIRE_TRUE} admits for it without forcing a different direction
     *  ({@code dataFormat < 3}, so {@code TNS} stays legal) plus the canonical ONNX-bundled {@code
     *  T2NS} combo its shape-fn banner documents (dataFormat == 3 && directionMode == 4) -- both
     *  read {@code x} as {@code [sL, bS, nIn]} identically, so this exercises the SAME output
     *  shape helper against two otherwise-identical inputs, proving the output shape truly does
     *  not depend on dataFormat once directionMode is EXTRA_DIM. Full sequence + retLastH +
     *  retLastC, then the mixed {@code [0,2,4]} seqLen batch. */
    @Test
    void testLstmLayerBidirectionalExtraDimTritonLane() {
        LaneUnderTest.TRITON.requireRunnable();
        long seqLen = 4, inputSize = 3, hiddenSize = 5;
        for (LSTMDataFormat format : new LSTMDataFormat[]{LSTMDataFormat.TNS, LSTMDataFormat.T2NS}) {
            long batchSize = 2;
            Nd4j.getRandom().setSeed(SEED + 31 + format.ordinal());
            INDArray xArr = Nd4j.rand(DataType.FLOAT, seqLen, batchSize, inputSize);
            INDArray wxArr = Nd4j.rand(DataType.FLOAT, 2, inputSize, 4 * hiddenSize);
            INDArray whArr = Nd4j.rand(DataType.FLOAT, 2, hiddenSize, 4 * hiddenSize);
            INDArray bArr = Nd4j.rand(DataType.FLOAT, 2, 4 * hiddenSize);
            LSTMLayerConfig config = LSTMLayerConfig.builder()
                    .lstmdataformat(format)
                    .directionMode(LSTMDirectionMode.BIDIR_EXTRA_DIM)
                    .gateAct(LSTMActivations.SIGMOID)
                    .cellAct(LSTMActivations.TANH)
                    .outAct(LSTMActivations.TANH)
                    .retFullSequence(true)
                    .retLastH(true)
                    .retLastC(true)
                    .cellClip(0)
                    .build();
            INDArray[] expected = nativeLstmLayerBidirectionalExtraDim(xArr, wxArr, whArr, bArr, null, config,
                    hiddenSize);
            assertLstmLayerForcedTritonMatchesInLane(xArr, wxArr, whArr, bArr, null, config, expected,
                    "direction=BIDIR_EXTRA_DIM:format=" + format);

            long mixedBatchSize = 3;
            Nd4j.getRandom().setSeed(SEED + 41 + format.ordinal());
            INDArray xMixed = Nd4j.rand(DataType.FLOAT, seqLen, mixedBatchSize, inputSize);
            INDArray seqLenMixed = Nd4j.createFromArray(0, 2, 4);
            INDArray[] mixedExpected = nativeLstmLayerBidirectionalExtraDim(xMixed, wxArr, whArr, bArr, seqLenMixed,
                    config, hiddenSize);
            assertLstmLayerForcedTritonMatchesInLane(xMixed, wxArr, whArr, bArr, seqLenMixed, config, mixedExpected,
                    "direction=BIDIR_EXTRA_DIM:format=" + format + ":seqLen=mixed[0,2,4]");
        }
    }

    /** cellClip (a required epilogue term), proven-combo baseline shapes so the only new
     *  axis is cellClip itself: strict Triton compilation IS asserted here. */
    @ParameterizedTest(name = "cellClip-h{0}")
    @MethodSource("cellClipHiddenSizes")
    void testLstmLayerCellClipTritonLane(long hiddenSize) {
        LaneUnderTest.TRITON.requireRunnable();
        long seqLen = 4, batchSize = 2, inputSize = 3;
        Nd4j.getRandom().setSeed(SEED + hiddenSize + 1);
        INDArray xArr = Nd4j.rand(DataType.FLOAT, seqLen, batchSize, inputSize);
        INDArray wxArr = Nd4j.rand(DataType.FLOAT, inputSize, 4 * hiddenSize);
        INDArray whArr = Nd4j.rand(DataType.FLOAT, hiddenSize, 4 * hiddenSize);
        INDArray bArr = Nd4j.rand(DataType.FLOAT, 4 * hiddenSize);
        LSTMLayerConfig config = LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(LSTMDirectionMode.FWD)
                .gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH)
                .outAct(LSTMActivations.TANH)
                .retFullSequence(true)
                .retLastH(false)
                .retLastC(true)
                .cellClip(0.5)
                .build();
        INDArray[] expected = nativeLstmLayer(xArr, wxArr, whArr, bArr, config, 2);

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = LaneUnderTest.TRITON.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            SDVariable x = sd.var("x", xArr);
            SDVariable wx = sd.var("wx", wxArr);
            SDVariable wh = sd.var("wh", whArr);
            SDVariable b = sd.var("b", bArr);
            LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(wx).rWeights(wh).bias(b).build();
            SDVariable[] out = sd.rnn().lstmLayer(x, weights, config);
            sd.setGraphExecutionMode(LaneUnderTest.TRITON.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            String context = "cellClip=0.5:h=" + hiddenSize;
            Map<String, INDArray> result = LaneUnderTest.TRITON.executeInLane(sd,
                    () -> sd.output(Collections.emptyMap(), out[0].name(), out[1].name()), context);
            assertMatchesNative(expected[0], result.get(out[0].name()), context + " seq");
            assertMatchesNative(expected[1], result.get(out[1].name()), context + " lastC");
            LaneUnderTest.TRITON.assertEmittedInLane(sd.dsp(), "lstmLayer", DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    static Stream<Arguments> cellClipHiddenSizes() {
        return Stream.of(Arguments.of(32L), Arguments.of(64L), Arguments.of(65L), Arguments.of(128L));
    }

    private void assertLstmLayerForcedTritonMatches(INDArray x, INDArray wx, INDArray wh, INDArray b,
                                                      LSTMLayerConfig config, INDArray expected, String context) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable xVar = sd.var("x", x);
            SDVariable wxVar = sd.var("wx", wx);
            SDVariable whVar = sd.var("wh", wh);
            SDVariable bVar = sd.var("b", b);
            LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(wxVar).rWeights(whVar).bias(bVar).build();
            SDVariable[] out = sd.rnn().lstmLayer(xVar, weights, config);
            sd.setGraphExecutionMode(LaneUnderTest.TRITON.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            INDArray actual = sd.output(Collections.emptyMap(), out[0].name()).get(out[0].name());
            assertMatchesNative(expected, actual, context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** Like {@link #assertLstmLayerForcedTritonMatches} but for axes lstmLayer admits on Triton
     *  (dataFormat, direction, seqLen): also asserts strict compiled-lane proof via {@link
     *  LaneUnderTest#assertEmittedInLane}, and supports the {@code retLastH}/{@code retLastC}
     *  outputs a seqLen-masking check needs alongside the full sequence. {@code seqLenArr} may be
     *  {@code null} to omit the seqLen input entirely. */
    private void assertLstmLayerForcedTritonMatchesInLane(INDArray x, INDArray wx, INDArray wh, INDArray b,
                                                             INDArray seqLenArr, LSTMLayerConfig config,
                                                             INDArray[] expected, String context) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = LaneUnderTest.TRITON.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            // wx/wh/b may be shared with a sibling call (e.g. the full-length and mixed-seqLen
            // cases in testLstmLayerSeqLenTritonLane, and the per-format full/mixed pairs in the
            // BIDIR_CONCAT/BIDIR_EXTRA_DIM tests, reuse the same weight arrays); sd.close() closes
            // every array bound via sd.var(), so bind dup()s here to keep the caller's arrays
            // usable for a later native reference or lane call after this SameDiff closes.
            SDVariable xVar = sd.var("x", x);
            SDVariable wxVar = sd.var("wx", wx.dup());
            SDVariable whVar = sd.var("wh", wh.dup());
            SDVariable bVar = sd.var("b", b.dup());
            LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(wxVar).rWeights(whVar).bias(bVar).build();
            SDVariable[] out;
            if (seqLenArr != null) {
                SDVariable seqLenVar = sd.var("seqLen", seqLenArr);
                out = sd.rnn().lstmLayer(xVar, null, null, seqLenVar, weights, config);
            } else {
                out = sd.rnn().lstmLayer(xVar, weights, config);
            }
            sd.setGraphExecutionMode(LaneUnderTest.TRITON.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            String[] names = new String[expected.length];
            for (int i = 0; i < expected.length; i++) {
                names[i] = out[i].name();
            }
            Map<String, INDArray> result = LaneUnderTest.TRITON.executeInLane(sd,
                    () -> sd.output(Collections.emptyMap(), names), context);
            for (int i = 0; i < expected.length; i++) {
                assertMatchesNative(expected[i], result.get(names[i]), context + " out=" + i);
            }
            LaneUnderTest.TRITON.assertEmittedInLane(sd.dsp(), "lstmLayer", DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** Bidirectional hLast/cLast x seqLen-masking matrix (R4-3): every bidirectional h-combine
     *  submode (SUM/CONCAT/EXTRA_DIM) x every seqLen shape (absent, all-full, mixed including a
     *  zero-length row) x sL in {1, 3} x {FLOAT, HALF}. DenseRecurrenceTemplates.h's hLast/cLast
     *  write (the bounded path's {@code perPassState}-addressed store, and the runtime-loop path's
     *  identical one) branches only on {@code bidirectional} and {@code hasSeqLenMask}, never on
     *  {@code s.direction}'s SUM/CONCAT/EXTRA_DIM distinction -- so unlike the per-format tests
     *  above (which only ever drove SUM through retLastH=false, or drove CONCAT/EXTRA_DIM at a
     *  single fixed sL=4), this is the one place every submode exercises the SAME shared,
     *  mode-agnostic hLast/cLast path against the SAME seqLen shapes, closing the coverage gap that
     *  let a CONCAT/EXTRA_DIM-only hLast regression go unnoticed by every SUM test. */
    @ParameterizedTest(name = "{0}:sL={1}:dtype={2}:seqLen={3}")
    @MethodSource("bidirectionalLastStateCases")
    void testLstmLayerBidirectionalLastStateMatrixTritonLane(LSTMDirectionMode direction, long sL, DataType dtype,
                                                                String seqLenKind) {
        LaneUnderTest.TRITON.requireRunnable();
        long inputSize = 3, hiddenSize = 4, batchSize = seqLenKind.equals("mixed") ? 3 : 2;
        Nd4j.getRandom().setSeed(SEED + 71 + direction.ordinal() * 37 + sL * 11 + dtype.ordinal() * 5
                + seqLenKind.hashCode());
        INDArray xArr = Nd4j.rand(dtype, sL, batchSize, inputSize);
        INDArray wxArr = Nd4j.rand(dtype, 2, inputSize, 4 * hiddenSize);
        INDArray whArr = Nd4j.rand(dtype, 2, hiddenSize, 4 * hiddenSize);
        INDArray bArr = Nd4j.rand(dtype, 2, 4 * hiddenSize);
        INDArray seqLenArr;
        switch (seqLenKind) {
            case "full":
                seqLenArr = Nd4j.create(DataType.INT32, batchSize).assign(sL);
                break;
            case "mixed":
                // batch 0: zero-length (carried init/zero-nullify path); batch 1: partial length 1
                // (a single live step); batch 2: full length (no masking at all) -- every live/dead
                // split the bounded path's actualTimeOf/maybeFreeze/isNonEmptyBox branch on.
                seqLenArr = Nd4j.createFromArray(0, 1, (int) sL);
                break;
            default:
                seqLenArr = null;
        }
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
        INDArray[] expected;
        switch (direction) {
            case BIDIR_CONCAT:
                expected = nativeLstmLayerBidirectionalConcat(xArr, wxArr, whArr, bArr, seqLenArr, config,
                        hiddenSize);
                break;
            case BIDIR_EXTRA_DIM:
                expected = nativeLstmLayerBidirectionalExtraDim(xArr, wxArr, whArr, bArr, seqLenArr, config,
                        hiddenSize);
                break;
            default:
                expected = nativeLstmLayerBidirectionalSum(xArr, wxArr, whArr, bArr, seqLenArr, config, hiddenSize);
                break;
        }
        assertLstmLayerForcedTritonMatchesInLane(xArr, wxArr, whArr, bArr, seqLenArr, config, expected,
                "direction=" + direction + ":sL=" + sL + ":dtype=" + dtype + ":seqLen=" + seqLenKind);
    }

    static Stream<Arguments> bidirectionalLastStateCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LSTMDirectionMode direction : new LSTMDirectionMode[]{LSTMDirectionMode.BIDIR_SUM,
                LSTMDirectionMode.BIDIR_CONCAT, LSTMDirectionMode.BIDIR_EXTRA_DIM}) {
            for (long sL : new long[]{1L, 3L}) {
                for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.HALF}) {
                    for (String seqLenKind : new String[]{"none", "full", "mixed"}) {
                        cases.add(Arguments.of(direction, sL, dtype, seqLenKind));
                    }
                }
            }
        }
        return cases.stream();
    }

    /** The FWD/BWD/BIDIR_SUM full-sequence output shape for {@code dataFormat}, exactly
     *  {@code lstmLayer.cpp} lines ~403-408 ({@code DECLARE_SHAPE_FN(lstmLayer)}). Not valid for
     *  BIDIR_CONCAT/BIDIR_EXTRA_DIM (which widen or add an axis) -- those directionModes use
     *  {@link #fullSequenceShapeConcat}/{@link #fullSequenceShapeExtraDim} instead. */
    private static long[] fullSequenceShape(LSTMDataFormat format, long sL, long bS, long nOut) {
        switch (format) {
            case NTS:
                return new long[]{bS, sL, nOut};
            case NST:
                return new long[]{bS, nOut, sL};
            case TNS:
            default:
                return new long[]{sL, bS, nOut};
        }
    }

    private static INDArray xForFormat(LSTMDataFormat format, long seqLen, long batchSize, long inputSize) {
        switch (format) {
            case TNS:
                return Nd4j.rand(DataType.FLOAT, seqLen, batchSize, inputSize);
            case NTS:
                return Nd4j.rand(DataType.FLOAT, batchSize, seqLen, inputSize);
            case NST:
                return Nd4j.rand(DataType.FLOAT, batchSize, inputSize, seqLen);
            default:
                throw new IllegalArgumentException("unsupported format for this test: " + format);
        }
    }

    /** Runs native reference in libnd4j's framework contraction order (BLAS delegation off), matching ReferenceLaneHarness. */
    private static void execNativeFramework(CustomOp op, OpContext ctx) {
        boolean previousBlas = Nd4j.getEnvironment().isEnableBlas();
        Nd4j.getEnvironment().setEnableBlas(false);
        try {
            Nd4j.exec(op, ctx);
        } finally {
            Nd4j.getEnvironment().setEnableBlas(previousBlas);
        }
    }

    /** A lane's output is native's own bits (ADR-0184, decision 5). */
    private static void assertMatchesNative(INDArray expected, INDArray actual, String context) {
        try {
            KernelCatalogComparison.assertBitExact(context, expected, actual);
        } catch (AssertionError failure) {
            if (!context.contains("out=1")) throw failure;
            // out=1 is hL (lstmLayer.cpp's OUTPUT_VARIABLE order: h, hL, cL); dump both full arrays (via a dup()
            // this method itself closes, so the caller's own expected/actual are untouched) so a failing run
            // shows exactly which batch row/direction diverges.
            INDArray expectedDump = expected.dup();
            INDArray actualDump = actual.dup();
            try {
                throw new AssertionError(failure.getMessage() + "\nexpected=" + expectedDump + "\nactual="
                        + actualDump, failure);
            } finally {
                expectedDump.close();
                actualDump.close();
            }
        }
    }

    /** Deterministic poison-pattern repro for the CPU_MLIR gru regression ("the recurrence never
     *  applies, compiled output == initial hInit"): batch=2, hidden=5 deliberately matches the
     *  failing {@code KernelSpecLaneRowParityTest} geometry (hInit is 10 = 2x5 elements). x and Wx
     *  are all zero so the x-side contributes nothing; Wh is zero everywhere except an identity
     *  block on the candidate-gate column range {@code [2H, 3H)} ({@code wh[k, 2H+h] = (k==h) ? 1 :
     *  0}), so the candidate gate's whole h-side sum collapses to exactly {@code r_h * h_prev[h]}.
     *  The reset-gate bias is pinned to +50 (sigmoid(+50) ~= 1, gate fully open) and the
     *  update-gate bias to -50 (sigmoid(-50) ~= 0, gate fully closed), so {@code gruStateCombine}'s
     *  {@code (1-u)*c + u*hPrev} collapses to {@code c = tanh(h_prev[h])} every step, with no other
     *  gate's arithmetic able to contaminate the signal. With {@code linearBeforeReset=false}
     *  ({@code hasCandidateRecurrentProjection=true}, DenseRecurrenceContract.cpp:443-447) this
     *  candidate path is exactly the one {@code DenseRecurrenceTemplates.h}'s {@code gatedPrev}
     *  branch (hPrev gated by r BEFORE the Wh multiply) builds.
     *
     *  <p>Because {@code seqLen=2}, a CORRECT implementation must see step 1's h_prev be step 0's
     *  own freshly-computed output ({@code tanh(hInit)}), giving step 1's output {@code
     *  tanh(tanh(hInit))} -- numerically different from step 0's {@code tanh(hInit)} for every
     *  hInit value this test uses (none are 0). If the compiled lane's step-1 output is
     *  (near-)identical to its own step-0 output, the carried h_prev was never threaded into step
     *  1's candidate computation; step 1 silently re-read the ORIGINAL hInit buffer again instead
     *  of consuming step 0's result -- this is the "recurrence never applies" bug reproduced
     *  mechanically rather than inferred from native-vs-compiled numeric drift alone. */
    @Test
    void testGruCpuMlirHInitPropagationPoison() {
        LaneUnderTest.CPU_MLIR.requireRunnable();
        long seqLen = 2, batchSize = 2, hiddenSize = 5, inputSize = 3;
        DataType dtype = DataType.FLOAT;

        INDArray xArr = Nd4j.zeros(dtype, seqLen, batchSize, inputSize);
        INDArray hIArr = Nd4j.zeros(dtype, batchSize, hiddenSize);
        for (int b = 0; b < batchSize; b++) {
            for (int h = 0; h < hiddenSize; h++) {
                // Distinct, non-saturating, non-zero values: 0.30, 0.35, ..., 0.75.
                hIArr.putScalar(new int[]{b, h}, 0.3 + 0.05 * (b * hiddenSize + h));
            }
        }
        INDArray wxArr = Nd4j.zeros(dtype, inputSize, 3 * hiddenSize);
        INDArray whArr = Nd4j.zeros(dtype, hiddenSize, 3 * hiddenSize);
        for (int h = 0; h < hiddenSize; h++) {
            whArr.putScalar(new int[]{h, (int) (2 * hiddenSize) + h}, 1.0);  // candidate identity block
        }
        INDArray bArr = Nd4j.zeros(dtype, 3 * hiddenSize);
        for (int h = 0; h < hiddenSize; h++) {
            bArr.putScalar(h, 50.0);                  // reset columns [0, H): force reset gate open
            bArr.putScalar(hiddenSize + h, -50.0);     // update columns [H, 2H): force update gate closed
        }
        boolean linearBeforeReset = false;
        INDArray bRcArr = null;

        INDArray expected = nativeGru(xArr, hIArr, wxArr, whArr, bArr, bRcArr, linearBeforeReset);
        INDArray expectedT0 = expected.get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all());
        INDArray expectedT1 = expected.get(NDArrayIndex.point(1), NDArrayIndex.all(), NDArrayIndex.all());
        System.out.println("testGruCpuMlirHInitPropagationPoison: hInit = " + hIArr);
        System.out.println("testGruCpuMlirHInitPropagationPoison: native t=0 = " + expectedT0);
        System.out.println("testGruCpuMlirHInitPropagationPoison: native t=1 = " + expectedT1);

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            SDVariable x = sd.var("x", xArr);
            SDVariable hI = sd.var("hI", hIArr);
            SDVariable wx = sd.var("wx", wxArr);
            SDVariable wh = sd.var("wh", whArr);
            SDVariable b = sd.var("b", bArr);
            SDVariable bRc = null;
            SDVariable h = new GRU(sd, x, hI, wx, wh, b, bRc, linearBeforeReset).outputVariable();
            sd.setGraphExecutionMode(LaneUnderTest.CPU_MLIR.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String context = "CPU_MLIR:gru:hInitPropagationPoison";
            INDArray actual = LaneUnderTest.CPU_MLIR.executeInLane(sd,
                    () -> sd.output(Collections.emptyMap(), h.name()).get(h.name()), context);
            LaneUnderTest.CPU_MLIR.assertEmittedInLane(sd.dsp(), "gru", DspDiagnostics.getJsonReport(), context);
            INDArray actualT0 = actual.get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all());
            INDArray actualT1 = actual.get(NDArrayIndex.point(1), NDArrayIndex.all(), NDArrayIndex.all());
            System.out.println("testGruCpuMlirHInitPropagationPoison: CPU_MLIR t=0 = " + actualT0);
            System.out.println("testGruCpuMlirHInitPropagationPoison: CPU_MLIR t=1 = " + actualT1);

            double stepDelta = actualT0.castTo(DataType.DOUBLE).sub(actualT1.castTo(DataType.DOUBLE))
                    .norm2Number().doubleValue();
            // The smoking-gun diagnostic first, with the clearer failure message, before the
            // generic numeric-parity assertion below also fails on the same root cause.
            assertTrue(stepDelta > 1e-3,
                    context + ": compiled t=0 and t=1 outputs are (near-)identical (||delta||=" + stepDelta
                            + ") even though native's own t=0 (" + expectedT0 + ") and t=1 (" + expectedT1
                            + ") differ -- the recurrence did not advance between timesteps, i.e. step 1 "
                            + "re-read the initial hInit instead of consuming step 0's own computed output.");
            assertMatchesNative(expected, actual, context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
