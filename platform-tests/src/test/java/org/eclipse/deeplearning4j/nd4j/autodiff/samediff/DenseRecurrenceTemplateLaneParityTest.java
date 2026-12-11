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

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Lane-pinned parity AND strict compiled-lane proof (ADR-0148) for
 * {@code lstmLayer}/{@code gru}/{@code sru}, restricted to the two lanes that are structurally
 * identical consumers of ONE shared algorithm --
 * {@link LaneUnderTest#CPU_MLIR} and {@link LaneUnderTest#TRITON}. Both instantiate the
 * exact same {@code kernelspec::emitDenseRecurrenceTemplate<Lane>}
 * ({@code DenseRecurrenceTemplates.h}): Triton through the one collapsed
 * {@code lowerTritonDenseRecurrence} entry point ({@code TritonDenseRecurrenceProgram.cpp}),
 * CPU-MLIR through {@code CpuDenseRecurrenceProgram.cpp}'s operand-binding-only call -- CPU-MLIR
 * never had per-kind algorithm code to begin with, which is exactly why it benefits from the
 * template's own cap removal for free.
 *
 * <p>This is a companion to {@link DenseRecurrenceLaneParityTest} (the broader 5-lane x f32/f64
 * coverage map spanning every {@link LaneUnderTest} constant the contract targets, including
 * NVRTC/PTX/Vulkan), not a replacement for it. Every test method
 * here asserts strict compiled-lane proof via {@link LaneUnderTest#assertEmittedInLane} whenever
 * {@link #provenLane} says a cell is admitted; every declined-to-native cell is still checked for
 * NUMERIC CORRECTNESS against a one-shot native reference (ADR-0141 "admission == build": a
 * decline must fall back to native transparently, never silently wrong).
 *
 * <p>{@link #provenLane} mirrors the ONE shared C++ predicate,
 * {@code kernelspec::denseRecurrenceUncappedLiftable(contract)}
 * ({@code DenseRecurrenceContract.h}/{@code .cpp}) -- the same function
 * {@code TritonIRBuilder.cpp}'s admission, {@code TritonIRBuilder_module.cpp}'s defensive
 * re-check, and {@code emitDenseRecurrenceTemplate}'s own internal build-time gate all call, so
 * admission and build can never disagree. It is mirrored here in Java, never imported, because
 * the production predicate is C++-only; the mirror is deliberately a straight transcription with
 * no independent logic of its own, same discipline {@link DenseRecurrenceLaneParityTest} already
 * uses for its own {@code kDenseRecurrenceMaxUnrolledTermsPerStep} copy. All three kinds
 * (lstmLayer/gru/sru) are unconditionally liftable, so this mirror no longer discriminates on
 * hiddenSize or on retFullSeq/retLastC at all -- only the dtype gate below still applies.
 *
 * <p>Covers, across the four test methods below: both {@link #BOUNDED_HIDDEN} (the bounded,
 * fully-unrolled schedule) and {@link #OVER_CAP_HIDDEN} (the runtime-loop schedule, selected by
 * denseRecurrenceUnrolledTermCount exceeding kDenseRecurrenceMaxUnrolledTermsPerStep --
 * DenseRecurrenceContract.h) dims; f32/f16/bf16 ({@link DataType#FLOAT}/{@link DataType#HALF}/
 * {@link DataType#BFLOAT16} -- deliberately not f64, which {@link DenseRecurrenceLaneParityTest}
 * already covers for every lane); {@code lstmLayer}'s every {@code retFullSequence}/
 * {@code retLastH}/{@code retLastC} combination (every output-store combination the runtime-loop
 * schedule's conditional stores exercise, even though none of them gate eligibility any more);
 * and, LSTM-only (the only kind whose native op declares all three as genuinely optional --
 * {@code gru}'s {@code hI}/{@code b} and {@code sru}'s {@code b}/{@code c0} are fixed-position,
 * always-required native inputs, so there is no "without" variant to test for either), every
 * bias/hInit/cInit presence permutation.
 */
class DenseRecurrenceTemplateLaneParityTest {

    private static final long SEED = 20261022L;

    // The bounded schedule's term count at these sizes (lstmLayer 8/3: 4*8*(3+8)=352; gru 8/3:
    // 3*8*(3+8)=264; sru 8/8: 3*8*8=192) stays far under kDenseRecurrenceMaxUnrolledTermsPerStep
    // (4096, DenseRecurrenceContract.h), and OVER_CAP_HIDDEN's (lstmLayer 96/5: 4*96*(5+96)=38784;
    // gru 96/5: 3*96*(5+96)=29088; sru 96/96: 3*96*96=27648) is far over it -- the same
    // bounded/runtime-loop split the old flat 64-per-dimension cap drew for both values, so no
    // numeric change is expected from the budget switch at these particular sizes.
    private static final long BOUNDED_HIDDEN = 8;
    private static final long OVER_CAP_HIDDEN = 96;

    private static final LaneUnderTest[] LANES = {LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON};

    private static final DataType[] DTYPES = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    /** {@code retFullSequence, retLastH, retLastC} -- three of lstmLayer's four native output
     *  combinations (full-sequence-only, full-sequence + last-cell-state, every output
     *  requested); all are liftable above the budget now (denseRecurrenceUncappedLiftable no
     *  longer discriminates between them -- see {@link #provenLane}'s own comment), so this array
     *  exercises the runtime-loop schedule's conditional output stores
     *  (DenseRecurrenceTemplates.h: `if (s.hLast >= 0) ...`, `if (lstm && s.cLast >= 0) ...`)
     *  across every combination that matters for THAT, not eligibility. */
    private static final boolean[][] LSTM_OUTPUT_COMBINATIONS = {
            {true, false, false},
            {true, false, true},
            {true, true, true},
    };

    /** {@code CpuDenseRecurrenceProgram.cpp}'s own {@code floatOk} admission gate (direct F32/F64
     *  arithmetic only -- no kind-based decline exists there for any of lstmLayer/gru/sru).
     *  Triton widens f16/bf16 storage to an f32 compute
     *  accumulator internally ({@code accTy} in {@code TritonIRBuilder_module.cpp}'s
     *  DENSE_RECURRENCE case, and the collapsed {@code lowerTritonDenseRecurrence}'s own
     *  {@code accTy}/{@code storageTy} parameters) and has no such restriction. */
    private static boolean dtypeAdmittedByLane(LaneUnderTest lane, DataType dtype) {
        if (lane == LaneUnderTest.CPU_MLIR) {
            return dtype == DataType.FLOAT || dtype == DataType.DOUBLE;
        }
        return true;
    }

    /** Mirror of {@code kernelspec::denseRecurrenceUncappedLiftable(contract)}
     *  (DenseRecurrenceContract.h/.cpp): {@code gru}, {@code lstmLayer} and {@code sru} are all
     *  unconditionally liftable, at every hiddenSize/retFullSeq/retLastC combination. The
     *  runtime-loop schedule carries every kind's recurrent state (h and/or c) in its own
     *  physical scratch ring (DenseRecurrenceTemplates.h/ContractScratchRequest) independent of
     *  which outputs the row requests -- it only conditionally STORES that state into
     *  hSeq/hLast/cLast/cSeq when the matching output slot exists, so retFullSeq/retLastC gate
     *  which buffers get written, never whether the runtime loop itself is eligible; below the
     *  budget every kind is admitted via the bounded, compile-time-unrolled path regardless of
     *  this predicate either. {@code kind}/{@code hiddenSize}/{@code retFullSeq}/{@code retLastC}
     *  are therefore accepted only to keep every call site (lstmLayer/gru/sru alike) symmetric --
     *  only the dtype gate still discriminates. */
    private static boolean provenLane(LaneUnderTest lane, DataType dtype, String kind, long hiddenSize,
                                       boolean retFullSeq, boolean retLastC) {
        return dtypeAdmittedByLane(lane, dtype);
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
        KernelCatalogComparison.assertBitExact(context, expected, actual);
    }

    // ------------------------------------------------------------------
    // lstmLayer: lane x dtype x dims(bounded/over-cap) x output-combination
    // ------------------------------------------------------------------

    static Stream<Arguments> lstmLayerDimsCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (DataType dtype : DTYPES) {
                for (long hiddenSize : new long[]{BOUNDED_HIDDEN, OVER_CAP_HIDDEN}) {
                    for (boolean[] combo : LSTM_OUTPUT_COMBINATIONS) {
                        out.add(Arguments.of(lane, dtype, hiddenSize, combo[0], combo[1], combo[2]));
                    }
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-{1}-h{2}-seq{3}-h{4}-c{5}")
    @MethodSource("lstmLayerDimsCases")
    void testLstmLayerDimsDtypeLane(LaneUnderTest lane, DataType dtype, long hiddenSize,
                                     boolean retFullSeq, boolean retLastH, boolean retLastC) {
        lane.requireRunnable();
        long seqLen = 4, batchSize = 2, inputSize = 3;
        Nd4j.getRandom().setSeed(SEED + hiddenSize);
        INDArray xArr = Nd4j.rand(dtype, seqLen, batchSize, inputSize);
        INDArray wxArr = Nd4j.rand(dtype, inputSize, 4 * hiddenSize);
        INDArray whArr = Nd4j.rand(dtype, hiddenSize, 4 * hiddenSize);
        INDArray bArr = Nd4j.rand(dtype, 4 * hiddenSize);

        LSTMLayerConfig config = lstmConfig(retFullSeq, retLastH, retLastC);
        int numOutputs = (retFullSeq ? 1 : 0) + (retLastH ? 1 : 0) + (retLastC ? 1 : 0);
        INDArray[] expected = nativeLstmLayer(xArr, wxArr, whArr, bArr, null, null, config, numOutputs);

        String context = lane + ":lstmLayer:" + dtype + ":h=" + hiddenSize
                + ":seq=" + retFullSeq + ":lastH=" + retLastH + ":lastC=" + retLastC;
        runLstmLayerCase(lane, dtype, xArr, wxArr, whArr, bArr, null, null, config, numOutputs, expected, context,
                provenLane(lane, dtype, "lstmLayer", hiddenSize, retFullSeq, retLastC));
    }

    // ------------------------------------------------------------------
    // lstmLayer: lane x bias/hInit/cInit presence, bounded dims, fixed dtype -- isolates the
    // operand-presence axis from the dims/dtype/output-combination axis above. Fixed to the
    // retFullSequence && retLastC combination so every cell is proven regardless of which
    // optional operand is absent (bounded dims alone are already always-eligible; this method
    // is not exercising the uncapped predicate).
    // ------------------------------------------------------------------

    static Stream<Arguments> lstmLayerOperandPresenceCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (boolean hasBias : new boolean[]{true, false}) {
                for (boolean hasHInit : new boolean[]{true, false}) {
                    for (boolean hasCInit : new boolean[]{true, false}) {
                        out.add(Arguments.of(lane, hasBias, hasHInit, hasCInit));
                    }
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-bias{1}-hInit{2}-cInit{3}")
    @MethodSource("lstmLayerOperandPresenceCases")
    void testLstmLayerOperandPresenceLane(LaneUnderTest lane, boolean hasBias, boolean hasHInit, boolean hasCInit) {
        lane.requireRunnable();
        DataType dtype = DataType.FLOAT;
        long seqLen = 4, batchSize = 2, inputSize = 3, hiddenSize = BOUNDED_HIDDEN;
        Nd4j.getRandom().setSeed(SEED + (hasBias ? 1 : 0) + (hasHInit ? 2 : 0) + (hasCInit ? 4 : 0));
        INDArray xArr = Nd4j.rand(dtype, seqLen, batchSize, inputSize);
        INDArray wxArr = Nd4j.rand(dtype, inputSize, 4 * hiddenSize);
        INDArray whArr = Nd4j.rand(dtype, hiddenSize, 4 * hiddenSize);
        INDArray bArr = hasBias ? Nd4j.rand(dtype, 4 * hiddenSize) : null;
        INDArray hInitArr = hasHInit ? Nd4j.rand(dtype, batchSize, hiddenSize) : null;
        INDArray cInitArr = hasCInit ? Nd4j.rand(dtype, batchSize, hiddenSize) : null;

        LSTMLayerConfig config = lstmConfig(true, false, true);
        INDArray[] expected = nativeLstmLayer(xArr, wxArr, whArr, bArr, cInitArr, hInitArr, config, 2);

        String context = lane + ":lstmLayer:bias=" + hasBias + ":hInit=" + hasHInit + ":cInit=" + hasCInit;
        runLstmLayerCase(lane, dtype, xArr, wxArr, whArr, bArr, cInitArr, hInitArr, config, 2, expected, context,
                provenLane(lane, dtype, "lstmLayer", hiddenSize, true, true));
    }

    private static LSTMLayerConfig lstmConfig(boolean retFullSeq, boolean retLastH, boolean retLastC) {
        return LSTMLayerConfig.builder()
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
    }

    private static void runLstmLayerCase(LaneUnderTest lane, DataType dtype, INDArray xArr, INDArray wxArr,
                                          INDArray whArr, INDArray bArr, INDArray cInitArr, INDArray hInitArr,
                                          LSTMLayerConfig config, int numOutputs, INDArray[] expected,
                                          String context, boolean proven) {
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
            SDVariable cInit = cInitArr != null ? sd.var("cInit", cInitArr) : null;
            SDVariable hInit = hInitArr != null ? sd.var("hInit", hInitArr) : null;
            LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(wx).rWeights(wh)
                    .bias(bArr != null ? sd.var("b", bArr) : null).build();
            SDVariable[] out = sd.rnn().lstmLayer(x, cInit, hInit, null, weights, config);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String[] names = new String[numOutputs];
            for (int i = 0; i < numOutputs; i++) {
                names[i] = out[i].name();
            }

            if (proven) {
                Map<String, INDArray> inLane = lane.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), names), context);
                for (int i = 0; i < numOutputs; i++) {
                    assertMatchesNative(expected[i], inLane.get(names[i]), context + " out=" + i + " in-lane");
                }
                lane.assertEmittedInLane(sd.dsp(), "lstmLayer", DspDiagnostics.getJsonReport(), context);
            } else {
                for (int run = 0; run < 2; run++) {
                    Map<String, INDArray> result = sd.output(Collections.emptyMap(), names);
                    for (int i = 0; i < numOutputs; i++) {
                        assertMatchesNative(expected[i], result.get(names[i]), context + " out=" + i + " run=" + run);
                    }
                }
            }
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** One-shot native ground truth via the typed {@link LSTMLayer} op (TNS layout only -- this
     *  file never varies dataFormat), helpers disabled. {@code cInit}/{@code hInit} may be null
     *  (native treats both as genuinely optional). Output order matches native's own: full
     *  sequence, then lastH, then lastC, skipping any not requested. */
    private static INDArray[] nativeLstmLayer(INDArray x, INDArray wx, INDArray wh, INDArray bias, INDArray cInit,
                                                INDArray hInit, LSTMLayerConfig config, int numOutputs) {
        long sL = x.size(0);
        long bS = x.size(1);
        long hiddenSize = wh.size(0);
        List<INDArray> outputs = new ArrayList<>();
        if (config.isRetFullSequence()) {
            outputs.add(Nd4j.create(x.dataType(), sL, bS, hiddenSize));
        }
        if (config.isRetLastH()) {
            outputs.add(Nd4j.create(x.dataType(), bS, hiddenSize));
        }
        if (config.isRetLastC()) {
            outputs.add(Nd4j.create(x.dataType(), bS, hiddenSize));
        }
        LSTMLayerWeights weights = LSTMLayerWeights.builder().iWeights(wx).irWeights(wh).iBias(bias).build();
        LSTMLayer op = new LSTMLayer(x, cInit, hInit, null, weights, config);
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
        assertEquals(numOutputs, outputs.size(), "native lstmLayer output count");
        return outputs.toArray(new INDArray[0]);
    }

    // ------------------------------------------------------------------
    // gru: lane x dtype x dims(bounded/over-cap) x recurrent-bias presence. linearBeforeReset is
    // fixed at true -- that axis, and f64 coverage, are already exercised by
    // DenseRecurrenceLaneParityTest#testGruLaneMatrix across all 5 lanes.
    // ------------------------------------------------------------------

    static Stream<Arguments> gruDimsCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (DataType dtype : DTYPES) {
                for (long hiddenSize : new long[]{BOUNDED_HIDDEN, OVER_CAP_HIDDEN}) {
                    for (boolean hasRecurrentBias : new boolean[]{true, false}) {
                        out.add(Arguments.of(lane, dtype, hiddenSize, hasRecurrentBias));
                    }
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-{1}-h{2}-bRc{3}")
    @MethodSource("gruDimsCases")
    void testGruDimsDtypeLane(LaneUnderTest lane, DataType dtype, long hiddenSize, boolean hasRecurrentBias) {
        lane.requireRunnable();
        boolean linearBeforeReset = true;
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

            String context = lane + ":gru:" + dtype + ":h=" + hiddenSize + ":bRc=" + hasRecurrentBias;
            if (provenLane(lane, dtype, "gru", hiddenSize, false, false)) {
                INDArray inLane = lane.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), h.name()).get(h.name()), context);
                assertMatchesNative(expected, inLane, context + " in-lane");
                lane.assertEmittedInLane(sd.dsp(), "gru", DspDiagnostics.getJsonReport(), context);
            } else {
                for (int run = 0; run < 2; run++) {
                    INDArray actual = sd.output(Collections.emptyMap(), h.name()).get(h.name());
                    assertMatchesNative(expected, actual, context + " run=" + run);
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

    // ------------------------------------------------------------------
    // sru: lane x dtype x dims(bounded/over-cap). sru has no uncapped runtime-loop variant on any
    // lane (denseRecurrenceUncappedLiftable is unconditionally false for it), so the over-cap
    // cells here are correctness-only by construction -- proving the decline-to-native path is
    // numerically correct, not that either lane compiles it above the bound.
    // ------------------------------------------------------------------

    static Stream<Arguments> sruDimsCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (DataType dtype : DTYPES) {
                for (long hiddenSize : new long[]{BOUNDED_HIDDEN, OVER_CAP_HIDDEN}) {
                    out.add(Arguments.of(lane, dtype, hiddenSize));
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-{1}-h{2}")
    @MethodSource("sruDimsCases")
    void testSruDimsDtypeLane(LaneUnderTest lane, DataType dtype, long hiddenSize) {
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
            if (provenLane(lane, dtype, "sru", hiddenSize, false, false)) {
                Map<String, INDArray> inLane = lane.executeInLane(sd,
                        () -> sd.output(Collections.emptyMap(), out[0].name(), out[1].name()), context);
                assertMatchesNative(expected[0], inLane.get(out[0].name()), context + " out=h in-lane");
                assertMatchesNative(expected[1], inLane.get(out[1].name()), context + " out=c in-lane");
                lane.assertEmittedInLane(sd.dsp(), "sru", DspDiagnostics.getJsonReport(), context);
            } else {
                for (int run = 0; run < 2; run++) {
                    Map<String, INDArray> result = sd.output(Collections.emptyMap(), out[0].name(), out[1].name());
                    assertMatchesNative(expected[0], result.get(out[0].name()), context + " out=h run=" + run);
                    assertMatchesNative(expected[1], result.get(out[1].name()), context + " out=c run=" + run);
                }
            }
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
}
