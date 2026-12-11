/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMActivations;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * Validates the DenseRecurrenceContract DENSE_RECURRENCE_LSTM DSP lane (ADR-0148) --
 * both the Triton lowering and the Vulkan lowering
 * ({@code VulkanOpLowerings.cpp}/{@code VulkanSegmentRecorder.cpp}) --
 * against plain native {@code lstmLayer} execution. The SameDiff graph is
 * run {@link #LANE_RUNS} times so that, on backends where Triton/Vulkan are compiled
 * in, DSP's own AUTO lifecycle has room to progress past warmup into a compiled,
 * replaying lane; every run is compared against a one-shot native {@link LSTMLayer}
 * invocation on the same inputs, never a cached expected value computed only once.
 * No execution mode is forced -- DSP manages its own lifecycle.
 */
class DenseRecurrenceLstmLayerLaneParityTest {

    private static final int LANE_RUNS = 4;
    private static final long SEED = 20261021L;

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testDenseRecurrenceLstmLayerMatchesNative(Nd4jBackend backend) {
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.HALF}) {
            runDenseRowContractCase(backend, dtype);
        }
    }

    private void runDenseRowContractCase(Nd4jBackend backend, DataType dtype) {
        long seqLen = 6, batchSize = 3, inputSize = 5, hiddenSize = 8;
        Nd4j.getRandom().setSeed(SEED);
        INDArray xArr = Nd4j.rand(dtype, seqLen, batchSize, inputSize);
        INDArray wxArr = Nd4j.rand(dtype, inputSize, 4 * hiddenSize);
        INDArray whArr = Nd4j.rand(dtype, hiddenSize, 4 * hiddenSize);
        INDArray bArr = Nd4j.rand(dtype, 4 * hiddenSize);

        INDArray expected = nativeLstmLayer(xArr, wxArr, whArr, bArr, hiddenSize);

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, seqLen, batchSize, inputSize);
        SDVariable wx = sd.var("wx", wxArr);
        SDVariable wh = sd.var("wh", whArr);
        SDVariable b = sd.var("b", bArr);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(wx).rWeights(wh).bias(b).build();
        LSTMLayerConfig config = LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(LSTMDirectionMode.FWD)
                .gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH)
                .outAct(LSTMActivations.TANH)
                .retFullSequence(true)
                .retLastH(false)
                .retLastC(false)
                .cellClip(0)
                .build();
        SDVariable[] out = sd.rnn().lstmLayer(x, weights, config);
        String outputName = out[0].name();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        Map<String, INDArray> feed = Collections.singletonMap("x", xArr);
        sd.output(feed, outputName);
        DspPlanCompilation.requireCompiled(sd.dsp(), "LSTM row-contract " + dtype);
        DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                () -> sd.outputSingle(feed, outputName), "LSTM row-contract " + dtype);

        for (int run = 0; run < LANE_RUNS; run++) {
            if (run > 0) {
                xArr.addi(0.03125);
                expected = nativeLstmLayer(xArr, wxArr, whArr, bArr, hiddenSize);
            }
            Map<String, INDArray> result = sd.output(feed, outputName);
            INDArray actual = result.get(outputName);
            assertLstmParity(sd, backend + " dtype=" + dtype + " run=" + run, expected, actual);
        }
    }

    /**
     * Above-budget widened-path coverage (denseRecurrence2, ADR-0148 Decision 3d). LSTM_LAYER is
     * unconditionally eligible for {@code TritonDenseRecurrenceProgram.cpp}'s runtime
     * {@code scf::ForOp} path (kernelspec::denseRecurrenceUncappedLiftable no longer requires
     * {@code retLastC}/{@code retFullSequence} at all -- the runtime loop carries both h and c
     * state in its own scratch ring/cAt() slot regardless of which outputs a row requests); this
     * method keeps {@code retLastC}/{@code retFullSequence} both {@code true} to additionally
     * exercise h_prev sourced from the already-materialized {@code hSeqOut} buffer (hazard-free --
     * it is never touched by the current timestep's writes) while c_prev rolls in place (safe
     * because LSTM's cell-state update is purely element-wise in h). The schedule choice itself is
     * now a budget on total unrolled scalar MAC terms
     * ({@code kDenseRecurrenceMaxUnrolledTermsPerStep} == 4096, DenseRecurrenceContract.h), not a
     * flat hiddenSize cap, and LSTM_LAYER's 4 gates * hiddenSize * (inputSize + hiddenSize) term
     * count means every hidden size swept below (32/64/65/96/256, at inputSize=5) is already above
     * that budget -- so unlike before this budget change, this sweep no longer straddles the
     * bounded/runtime-loop boundary; {@link #testDenseRecurrenceLstmLayerMatchesNative}'s
     * hiddenSize=8 case is what now exercises the bounded/unrolled path for this row shape. Hidden
     * sizes are still swept here so a regression that silently re-shrinks eligibility or corrupts
     * the runtime-loop indices shows up as a numeric mismatch. When Triton is actually compiled
     * in, segment 0 must report having compiled through it for every size in this sweep --
     * admission quietly declining to native while correctness assertions still pass on
     * native-vs-native luck is exactly the ADR-0141 risk this guards against.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testDenseRecurrenceLstmLayerAboveCapWidenedPathMatchesNative(Nd4jBackend backend) {
        long seqLen = 4, batchSize = 2, inputSize = 5;
        boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        boolean prevBlas = Nd4j.getEnvironment().isEnableBlas();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        Nd4j.getEnvironment().setEnableBlas(false);
        try {
            for (long hiddenSize : new long[]{32, 64, 65, 96, 256}) {
                Nd4j.getRandom().setSeed(SEED + hiddenSize);
                INDArray xArr = Nd4j.rand(DataType.FLOAT, seqLen, batchSize, inputSize);
                INDArray wxArr = Nd4j.rand(DataType.FLOAT, inputSize, 4 * hiddenSize);
                INDArray whArr = Nd4j.rand(DataType.FLOAT, hiddenSize, 4 * hiddenSize);
                INDArray bArr = Nd4j.rand(DataType.FLOAT, 4 * hiddenSize);

                INDArray[] expected = nativeLstmLayerFullSeqAndLastC(xArr, wxArr, whArr, bArr, hiddenSize);
                INDArray expectedSeq = expected[0];
                INDArray expectedLastC = expected[1];

                try (SameDiff sd = SameDiff.create()) {
                    SDVariable x = sd.var("x", xArr);
                    SDVariable wx = sd.var("wx", wxArr);
                    SDVariable wh = sd.var("wh", whArr);
                    SDVariable b = sd.var("b", bArr);
                    LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(wx).rWeights(wh).bias(b).build();
                    LSTMLayerConfig config = LSTMLayerConfig.builder()
                            .lstmdataformat(LSTMDataFormat.TNS)
                            .directionMode(LSTMDirectionMode.FWD)
                            .gateAct(LSTMActivations.SIGMOID)
                            .cellAct(LSTMActivations.TANH)
                            .outAct(LSTMActivations.TANH)
                            .retFullSequence(true)
                            .retLastH(false)
                            .retLastC(true)
                            .cellClip(0)
                            .build();
                    SDVariable[] out = sd.rnn().lstmLayer(x, weights, config);
                    String seqOutName = out[0].name();
                    String lastCName = out[1].name();
                    sd.setDspAutoCompileEnabled(true);
                    sd.setDspNativeAutoCompileEnabled(true);

                    for (int run = 0; run < LANE_RUNS; run++) {
                        Map<String, INDArray> result = sd.output(Collections.emptyMap(), seqOutName, lastCName);
                        INDArray actualSeq = result.get(seqOutName);
                        INDArray actualLastC = result.get(lastCName);
                        String info = backend + " hiddenSize=" + hiddenSize + " run=" + run;
                        assertLstmParity(sd, info + " seq", expectedSeq, actualSeq);
                        assertLstmParity(sd, info + " lastC", expectedLastC, actualLastC);
                    }

                    // lstmLayer's 4 gates * hiddenSize * (inputSize + hiddenSize) unrolled MAC terms
                    // (denseRecurrenceUnrolledTermCount, DenseRecurrenceContract.h) crossing the 4096
                    // budget -- not a flat hiddenSize cap -- is what selects the runtime-loop schedule;
                    // every entry in this sweep (32/64/65/96/256) is already above it at inputSize=5.
                    if (4 * hiddenSize * (inputSize + hiddenSize) > 4096 && Nd4j.getNativeOps().isTritonAvailable()) {
                        String compiledBackend = DspPlanAssertions.getSegmentCompiledBackend(sd, 0);
                        if (Nd4j.backends().isCudaAvailable()) {
                            assertEquals("Triton GPU", compiledBackend,
                                    backend + " hiddenSize=" + hiddenSize + ": above-cap retLastC+retFullSequence"
                                            + " LSTM_LAYER row must compile through the runtime-loop Triton path, not"
                                            + " silently decline to native (ADR-0141)");
                        } else {
                            assertNotNull(compiledBackend,
                                    backend + " hiddenSize=" + hiddenSize + ": above-cap LSTM_LAYER must compile");
                            assertFalse("Native".equalsIgnoreCase(compiledBackend),
                                    backend + " hiddenSize=" + hiddenSize
                                            + ": above-cap LSTM_LAYER must compile through a CPU lane (OpenVINO/Triton CPU/MLIR), not native");
                        }
                    }
                }
            }
        } finally {
            Nd4j.getEnvironment().setEnableBlas(prevBlas);
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }

    /**
     * Compares a compiled-lane {@code lstmLayer} output against native using the catalog's declared
     * vendor-transcendental bound (ADR-0179, {@link KernelCatalogComparison#assertWithinDeclaredEngineBound})
     * when the compiled backend declares one (e.g. OpenVINO's {@code OPENVINO_JIT} exp/tanh at FLOAT),
     * and stays bit-exact (0 ULP) on every exact lane (Triton, Vulkan, CPU-MLIR, native).
     */
    private static void assertLstmParity(SameDiff sd, String context, INDArray expected, INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType(), context);
        String compiledBackend = DspPlanAssertions.getSegmentCompiledBackend(sd, 0);
        if (compiledBackend != null) {
            for (LaneUnderTest lane : LaneUnderTest.values()) {
                if (lane.segmentBackend != null && compiledBackend.contains(lane.segmentBackend)) {
                    if (KernelCatalogComparison.assertWithinDeclaredEngineBound(
                            lane.coverageEngineName, Collections.singletonList("lstmLayer"),
                            context, expected, actual)) {
                        return;
                    }
                    break;
                }
            }
        }
        TranscendentalUlp.assertWithin(context, expected, actual, 0.0, i -> "");
    }

    /**
     * One-shot, DSP-free native ground truth for {@code retFullSequence=true, retLastC=true}:
     * TNS/FWD, sigmoid gate, tanh cell/out, no bias-less/PH/seqLen. Returns {h, cLast}.
     */
    private static INDArray[] nativeLstmLayerFullSeqAndLastC(INDArray x, INDArray wx, INDArray wh, INDArray b,
                                                               long hiddenSize) {
        long seqLen = x.size(0);
        long batchSize = x.size(1);
        INDArray h = Nd4j.create(x.dataType(), seqLen, batchSize, hiddenSize);
        INDArray cLast = Nd4j.create(x.dataType(), batchSize, hiddenSize);
        execNativeLstmLayer(x, wx, wh, b, referenceConfig(true), h, cLast);
        return new INDArray[]{h, cLast};
    }

    /** One-shot, DSP-free native ground truth: TNS/FWD, sigmoid gate, tanh cell/out, no bias-less/PH/seqLen. */
    private static INDArray nativeLstmLayer(INDArray x, INDArray wx, INDArray wh, INDArray b, long hiddenSize) {
        long seqLen = x.size(0);
        long batchSize = x.size(1);
        INDArray h = Nd4j.create(x.dataType(), seqLen, batchSize, hiddenSize);
        execNativeLstmLayer(x, wx, wh, b, referenceConfig(false), h);
        return h;
    }

    private static LSTMLayerConfig referenceConfig(boolean retLastC) {
        return LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(LSTMDirectionMode.FWD)
                .gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH)
                .outAct(LSTMActivations.TANH)
                .retFullSequence(true)
                .retLastH(false)
                .retLastC(retLastC)
                .cellClip(0)
                .build();
    }

    /** Runs the typed {@link LSTMLayer} op through an OpContext with platform helpers disabled. */
    private static void execNativeLstmLayer(INDArray x, INDArray wx, INDArray wh, INDArray b,
                                            LSTMLayerConfig config, INDArray... outputs) {
        LSTMLayerWeights weights = LSTMLayerWeights.builder().iWeights(wx).irWeights(wh).iBias(b).build();
        LSTMLayer op = new LSTMLayer(x, null, null, null, weights, config);
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.allowHelpers(false);
            context.setInputArrays(op.inputArguments());
            context.setOutputArrays(outputs);
            context.setIArguments(op.iArgs());
            context.setTArguments(op.tArgs());
            context.setBArguments(op.bArgs());
            Nd4j.exec(op, context);
        } catch (Exception e) {
            throw new RuntimeException("native lstmLayer execution/context close failed", e);
        }
    }
}
