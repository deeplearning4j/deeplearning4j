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
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0159 item E: cuDNN's lstmLayer / gru helpers are derived DENSE_RECURRENCE/1 delegation
 * ({@code CudnnLstmLayerPrimitive} / {@code CudnnGruPrimitive}, platform/cudnn/lstmLayer.cu and gru.cu) fed by
 * {@code kernelspec::decodeDenseRecurrenceRegion}; the hand-written PLATFORM_IMPL/PLATFORM_CHECK pair is gone. Every
 * case runs the op eagerly with helpers on and off and asserts both:
 * <ul>
 *     <li>admission: op timing proves the cuDNN helper ran exactly when its capability() (the deleted
 *     PLATFORM_CHECK, decline-for-decline) admits the call -- including per-sample sequence lengths, which reach
 *     cuDNN only through the central value-baked gates (host-current, and stable whenever the call is captured),
 *     a nonzero cellClip, batch-major data and the bidirectional-concat layer -- and never otherwise;</li>
 *     <li>values: the helper matches helpers-off native.</li>
 * </ul>
 */
@Isolated("Toggles the process-wide helper switch and native op timing")
public class DenseRecurrenceCudnnParityTest {

    private static boolean cudnnCompiledIn() {
        return DelegationHelperProbe.buildDeclares("HAVE_CUDNN");
    }

    private static void assumeCudnn() {
        assumeTrue(!Nd4j.getEnvironment().isCPU(), "cuDNN delegation runs on the CUDA backend only");
        assumeTrue(cudnnCompiledIn(), "this build has no cuDNN helpers (HAVE_CUDNN)");
    }

    private static INDArray seq(DataType type, long[] shape, double start, double step) {
        long n = 1;
        for (long s : shape) n *= s;
        double[] values = new double[(int) n];
        for (int i = 0; i < values.length; i++) values[i] = start + i * step;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    /** The helper's result is the native result bit for bit: no recurrence-wide bound is declared centrally. */
    private static void assertParity(INDArray expected, INDArray actual, String what) {
        KernelCatalogComparison.assertBitExact(what, expected, actual);
    }

    // ── lstmLayer ──────────────────────────────────────────────────────────────────────────────────────────────

    private static INDArray[] lstmLayer(boolean helpers, INDArray x, INDArray Wx, INDArray Wr, INDArray b,
                                        INDArray seqLen, LSTMLayerConfig config) {
        return DelegationHelperProbe.withHelpers(helpers, () -> {
            LSTMLayerWeights weights = LSTMLayerWeights.builder().iWeights(Wx).irWeights(Wr).iBias(b).build();
            INDArray[] out = Nd4j.exec(new LSTMLayer(x, null, null, seqLen, weights, config));
            INDArray[] copies = new INDArray[out.length];
            for (int i = 0; i < out.length; i++) copies[i] = out[i].dup();
            return copies;
        });
    }

    static Stream<Arguments> lstmCases() {
        List<Arguments> out = new ArrayList<>();
        // name, dtype, dataFormat, direction, cellClip, withSeqLen, expect cuDNN admission
        out.add(Arguments.of("default", DataType.FLOAT, LSTMDataFormat.TNS, LSTMDirectionMode.FWD, 0.0, false, true));
        out.add(Arguments.of("double", DataType.DOUBLE, LSTMDataFormat.TNS, LSTMDirectionMode.FWD, 0.0, false, true));
        out.add(Arguments.of("batchMajor", DataType.FLOAT, LSTMDataFormat.NTS, LSTMDirectionMode.FWD, 0.0, false,
                true));
        out.add(Arguments.of("bidirConcat", DataType.FLOAT, LSTMDataFormat.TNS, LSTMDirectionMode.BIDIR_CONCAT, 0.0,
                false, true));
        out.add(Arguments.of("cellClip", DataType.FLOAT, LSTMDataFormat.TNS, LSTMDirectionMode.FWD, 0.35, false,
                true));
        out.add(Arguments.of("seqLen", DataType.FLOAT, LSTMDataFormat.TNS, LSTMDirectionMode.FWD, 0.0, true, true));
        out.add(Arguments.of("seqLenBatchMajorClip", DataType.FLOAT, LSTMDataFormat.NTS, LSTMDirectionMode.FWD, 0.5,
                true, true));
        // HALF storage (cuDNN's DENSE_RECURRENCE rows register HALF, FLOAT32 and DOUBLE; HALF computes in FLOAT32):
        // the retired CuDnnTests.cu lstmLayer_half cases, with and without per-sample sequence lengths.
        out.add(Arguments.of("half", DataType.HALF, LSTMDataFormat.TNS, LSTMDirectionMode.FWD, 0.0, false, true));
        out.add(Arguments.of("halfSeqLen", DataType.HALF, LSTMDataFormat.TNS, LSTMDirectionMode.FWD, 0.0, true, true));
        // Declines: cuDNN has no backward-only or bidirectional-sum LSTM and no NST layout.
        out.add(Arguments.of("backward", DataType.FLOAT, LSTMDataFormat.TNS, LSTMDirectionMode.BWD, 0.0, false,
                false));
        out.add(Arguments.of("bidirSum", DataType.FLOAT, LSTMDataFormat.TNS, LSTMDirectionMode.BIDIR_SUM, 0.0, false,
                false));
        return out.stream();
    }

    @ParameterizedTest(name = "lstmLayer {0}")
    @MethodSource("lstmCases")
    void lstmLayerDelegatedMatchesNative(String name, DataType type, LSTMDataFormat format, LSTMDirectionMode direction,
                                         double cellClip, boolean withSeqLen, boolean admitted) {
        assumeCudnn();
        final int sL = 4, bS = 3, nIn = 5, nOut = 4;
        final boolean bidir = direction == LSTMDirectionMode.BIDIR_CONCAT || direction == LSTMDirectionMode.BIDIR_SUM;
        final long[] xShape = format == LSTMDataFormat.NTS ? new long[]{bS, sL, nIn} : new long[]{sL, bS, nIn};
        INDArray x = seq(type, xShape, -1.0, 0.033);
        INDArray Wx = seq(type, bidir ? new long[]{2, nIn, 4 * nOut} : new long[]{nIn, 4 * nOut}, -0.5, 0.0071);
        INDArray Wr = seq(type, bidir ? new long[]{2, nOut, 4 * nOut} : new long[]{nOut, 4 * nOut}, -0.3, 0.0093);
        INDArray b = seq(type, bidir ? new long[]{2, 4 * nOut} : new long[]{4 * nOut}, 0.1, 0.013);
        INDArray seqLen = withSeqLen ? Nd4j.createFromArray(4, 2, 3) : null;
        LSTMLayerConfig config = LSTMLayerConfig.builder().lstmdataformat(format).directionMode(direction)
                .cellClip(cellClip).retFullSequence(true).retLastH(true).retLastC(true).build();

        INDArray[] nativeOut = lstmLayer(false, x, Wx, Wr, b, seqLen, config);
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = DelegationHelperProbe.helperRanOn("lstmLayer", HelperEngineTiming.CUDA,
                () -> helperOut[0] = lstmLayer(true, x, Wx, Wr, b, seqLen, config));

        assertEquals(admitted, ran, "lstmLayer " + name + ": cuDNN helper " + (admitted ? "never ran" : "ran"));
        String[] names = {"h", "hL", "cL"};
        for (int i = 0; i < nativeOut.length; i++)
            assertParity(nativeOut[i], helperOut[0][i], "lstmLayer " + name + " " + names[i]);
    }

    // ── gru ────────────────────────────────────────────────────────────────────────────────────────────────────

    private static INDArray gru(boolean helpers, GRU op) {
        return DelegationHelperProbe.withHelpers(helpers, () -> Nd4j.exec(op)[0].dup());
    }

    private static GRU gruOp(INDArray x, INDArray hI, INDArray Wx, INDArray Wh, INDArray b, INDArray bRc,
                             INDArray seqLen, double clip) {
        // gateActivation 2 = sigmoid, candidateActivation 0 = tanh (RecurrentActivationId).
        return new GRU(x, hI, Wx, Wh, b, bRc, seqLen, true, 2, 0, clip, 0.0, 0.0, 0.0, 0.0);
    }

    private static INDArray[] gruOperands(DataType type, int time, int bS, int nIn, int nOut) {
        return new INDArray[]{
                seq(type, new long[]{time, bS, nIn}, -1.2, 0.05),
                seq(type, new long[]{bS, nOut}, 0.2, 0.04),
                seq(type, new long[]{nIn, 3 * nOut}, -0.4, 0.017),
                seq(type, new long[]{nOut, 3 * nOut}, -0.25, 0.021),
                seq(type, new long[]{3 * nOut}, -0.1, 0.025),
                seq(type, new long[]{nOut}, 0.05, 0.03)};
    }

    @Test
    void gruDefaultDelegatesToCudnn() {
        assumeCudnn();
        INDArray[] o = gruOperands(DataType.FLOAT, 4, 3, 5, 4);
        INDArray nativeOut = gru(false, new GRU(o[0], o[1], o[2], o[3], o[4]));
        INDArray[] helperOut = new INDArray[1];
        boolean ran = DelegationHelperProbe.helperRanOn("gru", HelperEngineTiming.CUDA,
                () -> helperOut[0] = gru(true, new GRU(o[0], o[1], o[2], o[3], o[4])));
        assertEquals(true, ran, "gru default: cuDNN helper never ran");
        assertParity(nativeOut, helperOut[0], "gru default h");
    }

    /** HALF storage (the retired CuDnnTests.cu gru_half case): x != hI, non-zero biases, linearBeforeReset. */
    @Test
    void gruHalfDelegatesToCudnn() {
        assumeCudnn();
        INDArray[] o = gruOperands(DataType.HALF, 5, 3, 4, 6);
        INDArray nativeOut = gru(false, new GRU(o[0], o[1], o[2], o[3], o[4]));
        INDArray[] helperOut = new INDArray[1];
        boolean ran = DelegationHelperProbe.helperRanOn("gru", HelperEngineTiming.CUDA,
                () -> helperOut[0] = gru(true, new GRU(o[0], o[1], o[2], o[3], o[4])));
        assertEquals(true, ran, "gru HALF: cuDNN helper never ran");
        assertParity(nativeOut, helperOut[0], "gru HALF h");
    }

    @Test
    void gruWithRecurrentCellBiasDelegatesToCudnn() {
        assumeCudnn();
        INDArray[] o = gruOperands(DataType.FLOAT, 4, 3, 5, 4);
        INDArray nativeOut = gru(false, new GRU(o[0], o[1], o[2], o[3], o[4], o[5], true));
        INDArray[] helperOut = new INDArray[1];
        boolean ran = DelegationHelperProbe.helperRanOn("gru", HelperEngineTiming.CUDA,
                () -> helperOut[0] = gru(true, new GRU(o[0], o[1], o[2], o[3], o[4], o[5], true)));
        assertEquals(true, ran, "gru bRc: cuDNN helper never ran");
        assertParity(nativeOut, helperOut[0], "gru bRc h");
    }

    @Test
    void gruResetBeforeLinearDeclinesToNative() {
        assumeCudnn();
        INDArray[] o = gruOperands(DataType.FLOAT, 4, 3, 5, 4);
        INDArray nativeOut = gru(false, new GRU(o[0], o[1], o[2], o[3], o[4], o[5], false));
        INDArray[] helperOut = new INDArray[1];
        boolean ran = DelegationHelperProbe.helperRanOn("gru", HelperEngineTiming.CUDA,
                () -> helperOut[0] = gru(true, new GRU(o[0], o[1], o[2], o[3], o[4], o[5], false)));
        assertEquals(false, ran, "gru linearBeforeReset=false: cuDNN has no reset-before-linear GRU");
        assertParity(nativeOut, helperOut[0], "gru reset-before-linear h");
    }

    @Test
    void gruSequenceLengthsAndClipDeclineToNative() {
        assumeCudnn();
        INDArray[] o = gruOperands(DataType.FLOAT, 4, 3, 5, 4);
        INDArray seqLen = Nd4j.createFromArray(4, 2, 3);
        INDArray nativeSeq = gru(false, gruOp(o[0], o[1], o[2], o[3], o[4], null, seqLen, -1.0));
        INDArray[] helperSeq = new INDArray[1];
        boolean ranSeq = DelegationHelperProbe.helperRanOn("gru", HelperEngineTiming.CUDA,
                () -> helperSeq[0] = gru(true, gruOp(o[0], o[1], o[2], o[3], o[4], null, seqLen, -1.0)));
        assertEquals(false, ranSeq, "gru seqLen: cuDNN's GRU here does not implement native sequence lengths");
        assertParity(nativeSeq, helperSeq[0], "gru seqLen h");

        INDArray nativeClip = gru(false, gruOp(o[0], o[1], o[2], o[3], o[4], null, null, 0.5));
        INDArray[] helperClip = new INDArray[1];
        boolean ranClip = DelegationHelperProbe.helperRanOn("gru", HelperEngineTiming.CUDA,
                () -> helperClip[0] = gru(true, gruOp(o[0], o[1], o[2], o[3], o[4], null, null, 0.5)));
        assertEquals(false, ranClip, "gru clip: cuDNN's GRU has no clip parameter");
        assertParity(nativeClip, helperClip[0], "gru clip h");
    }

    // ── static_rnn / dynamic_rnn (Elman) ───────────────────────────────────────────────────────────────────────

    private static INDArray[] elmanRnn(boolean helpers, String op, Integer timeMajor, INDArray... inputs) {
        return DelegationHelperProbe.withHelpers(helpers, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op);
            for (INDArray input : inputs) builder.addInputs(input.dup());
            if (timeMajor != null) builder.addIntegerArguments(timeMajor);
            INDArray[] out = Nd4j.exec(builder.build());
            INDArray[] copies = new INDArray[out.length];
            for (int i = 0; i < out.length; i++) copies[i] = out[i].dup();
            return copies;
        });
    }

    static Stream<Arguments> elmanCases() {
        List<Arguments> out = new ArrayList<>();
        // name, op, dtype, timeMajor IArg (null: none), withH0, maxTimeStep values (null: none), expect admission
        out.add(Arguments.of("staticDefault", "static_rnn", DataType.FLOAT, null, false, null, true));
        out.add(Arguments.of("staticH0Double", "static_rnn", DataType.DOUBLE, null, true, null, true));
        out.add(Arguments.of("staticH0Half", "static_rnn", DataType.HALF, null, true, null, true));
        out.add(Arguments.of("dynamicBatchMajorNoIArg", "dynamic_rnn", DataType.FLOAT, null, true, null, true));
        out.add(Arguments.of("dynamicBatchMajor", "dynamic_rnn", DataType.FLOAT, 0, true, null, true));
        out.add(Arguments.of("dynamicTimeMajor", "dynamic_rnn", DataType.FLOAT, 1, true, null, true));
        // maxTimeStep: cuDNN per-sample sequence lengths; native zeroes h past each length and keeps
        // hFinal = h[length - 1] (h0, or zero without h0, for a zero length -- the primitive's row fix-up).
        out.add(Arguments.of("staticH0MaxTimeStep", "static_rnn", DataType.FLOAT, null, true, new int[]{4, 1, 2}, true));
        out.add(Arguments.of("staticH0MaxTimeStepZero", "static_rnn", DataType.FLOAT, null, true, new int[]{2, 0, 4},
                true));
        out.add(Arguments.of("dynamicMaxTimeStepOnlyZero", "dynamic_rnn", DataType.FLOAT, 0, false,
                new int[]{0, 4, 3}, true));
        out.add(Arguments.of("dynamicTimeMajorH0MaxTimeStep", "dynamic_rnn", DataType.DOUBLE, 1, true,
                new int[]{3, 4, 1}, true));
        // Declines: a length past the sequence (cudnnSetRNNDataDescriptor's range is [0, time]) runs natively.
        out.add(Arguments.of("maxTimeStepPastTime", "static_rnn", DataType.FLOAT, null, true, new int[]{5, 2, 3},
                false));
        return out.stream();
    }

    @ParameterizedTest(name = "elman {0}")
    @MethodSource("elmanCases")
    void elmanRnnDelegatedMatchesNative(String name, String op, DataType type, Integer timeMajor, boolean withH0,
                                        int[] maxTimeStep, boolean admitted) {
        assumeCudnn();
        final int time = 4, bS = 3, nIn = 5, nU = 4;
        final boolean batchMajor = op.equals("dynamic_rnn") && (timeMajor == null || timeMajor == 0);
        final long[] xShape = batchMajor ? new long[]{bS, time, nIn} : new long[]{time, bS, nIn};
        List<INDArray> inputs = new ArrayList<>();
        inputs.add(seq(type, xShape, -1.1, 0.031));
        inputs.add(seq(type, new long[]{nIn, nU}, -0.45, 0.023));
        inputs.add(seq(type, new long[]{nU, nU}, -0.3, 0.027));
        inputs.add(seq(type, new long[]{2 * nU}, -0.12, 0.033));
        if (withH0) inputs.add(seq(type, new long[]{bS, nU}, 0.25, -0.035));
        if (maxTimeStep != null) inputs.add(Nd4j.createFromArray(maxTimeStep));
        INDArray[] operands = inputs.toArray(new INDArray[0]);

        INDArray[] nativeOut = elmanRnn(false, op, timeMajor, operands);
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = DelegationHelperProbe.helperRanOn(op, HelperEngineTiming.CUDA,
                () -> helperOut[0] = elmanRnn(true, op, timeMajor, operands));

        assertEquals(admitted, ran, op + " " + name + ": cuDNN helper " + (admitted ? "never ran" : "ran"));
        String[] names = {"h", "hFinal"};
        assertEquals(2, nativeOut.length, op + " " + name + ": output count");
        for (int i = 0; i < nativeOut.length; i++)
            assertParity(nativeOut[i], helperOut[0][i], op + " " + name + " " + names[i]);
    }
}
