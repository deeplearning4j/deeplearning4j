/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.linalg.custom;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.Logdet;
import org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNorm;
import org.nd4j.linalg.api.ops.impl.layers.convolution.LocalResponseNormalization;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.LocalResponseNormalizationConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMActivations;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.SRUWeights;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Regression tests for helpers whose scratch arrays were views of an op's arrays. The NDArray copy
 * constructor makes a non-owning view of its source, so sruTimeLoop overwrote c0 with the cell
 * states and the CUDA logdet overwrote its input with the Cholesky factor. NDArray(NDArray*), which
 * is documented to allocate, wrapped its source's buffer too: lstmLayer's backward hidden state
 * overwrote the forward one, lrn's scratch output was the overlapping output itself, and cuDNN
 * batchnorm's default gamma and beta overwrote mean.
 */
@NativeTag
@Tag(TagNames.FULL_CI)
class HelperInputImmutabilityTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    private static float[] seq(int n, float start, float step) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) out[i] = start + i * step;
        return out;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testSruLeavesInitialStateUnchanged(Nd4jBackend backend) {
        int bS = 2, inSize = 3, time = 4;
        INDArray x = Nd4j.create(seq(bS * inSize * time, -1f, 0.09f), new long[]{bS, inSize, time});
        INDArray w = Nd4j.create(seq(3 * inSize * inSize, -0.5f, 0.037f), new long[]{3 * inSize, inSize});
        INDArray b = Nd4j.create(seq(2 * inSize, -0.1f, 0.04f), new long[]{2 * inSize});
        // c0 is a strided view, so the helper's private copy must not depend on c0 being contiguous.
        INDArray c0Base = Nd4j.create(seq(bS * 2 * inSize, 0.2f, -0.05f), new long[]{bS, 2 * inSize});
        INDArray c0 = c0Base.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * inSize));
        INDArray c0Before = c0.dup();
        INDArray xBefore = x.dup();
        SRUWeights weights = SRUWeights.builder().iWeights(w).iBias(b).build();

        INDArray[] full = Nd4j.exec(new SRU(x, c0, weights));

        assertEquals(c0Before, c0, "sru overwrote its initial cell state c0");
        assertEquals(xBefore, x, "sru overwrote its input x");

        // The time loop must match running one step at a time with each step's cell state fed into the next.
        INDArray cPrev = c0Before;
        for (int t = 0; t < time; t++) {
            INDArray xt = x.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(t, t + 1)).dup();
            INDArray[] step = Nd4j.exec(new SRU(xt, cPrev, weights));
            INDArray hFull = full[0].get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(t, t + 1));
            INDArray cFull = full[1].get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(t, t + 1));
            assertEquals(step[0], hFull, "sru h at t=" + t);
            assertEquals(step[1], cFull, "sru c at t=" + t);
            cPrev = step[1].reshape(bS, inSize).dup();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testLogdetLeavesInputUnchanged(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(new double[]{
                4, 12, -16, 12, 37, -43, -16, -43, 98, 4, 1.2, -1.6, 1.2, 3.7, -4.3, -1.6, -4.3, 9.8
        }).reshape(2, 3, 3);
        INDArray xBefore = x.dup();

        INDArray[] ret = Nd4j.exec(new Logdet(x));

        assertEquals(xBefore, x, "logdet overwrote its input with the Cholesky factor");
        assertEquals(Nd4j.createFromArray(3.5835189, 4.159008), ret[0]);
    }

    private static LSTMLayerConfig lstmConfig(LSTMDirectionMode directionMode) {
        return LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(directionMode)
                .gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH)
                .outAct(LSTMActivations.TANH)
                .retFullSequence(true)
                .retLastC(false)
                .retLastH(false)
                .build();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testLstmLayerBidirectionalSumAddsBothDirections(Nd4jBackend backend) {
        int sL = 4, bS = 2, nIn = 3, nOut = 2;
        INDArray x = Nd4j.create(seq(sL * bS * nIn, -0.6f, 0.05f), new long[]{sL, bS, nIn});
        LSTMLayerWeights weights = LSTMLayerWeights.builder()
                .iWeights(Nd4j.create(seq(2 * nIn * 4 * nOut, -0.4f, 0.017f), new long[]{2, nIn, 4 * nOut}))
                .irWeights(Nd4j.create(seq(2 * nOut * 4 * nOut, 0.3f, -0.019f), new long[]{2, nOut, 4 * nOut}))
                .build();
        INDArray cLast = Nd4j.zeros(DataType.FLOAT, 2, bS, nOut);
        INDArray yLast = Nd4j.zeros(DataType.FLOAT, 2, bS, nOut);

        INDArray hSum = Nd4j.rnn().lstmLayer(x, cLast, yLast, null, weights, lstmConfig(LSTMDirectionMode.BIDIR_SUM))[0];
        // Concat mode writes each direction into its own half of h, so its halves are the two directions.
        INDArray hConcat = Nd4j.rnn().lstmLayer(x, cLast, yLast, null, weights, lstmConfig(LSTMDirectionMode.BIDIR_CONCAT))[0];
        INDArray expected = hConcat.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, nOut))
                .add(hConcat.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(nOut, 2 * nOut)));

        assertEquals(expected, hSum, "lstmLayer BIDIR_SUM is not the sum of the forward and backward directions");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testLrnIntoOverlappingOutput(Nd4jBackend backend) {
        // input and output are views of one buffer, shifted by one element, so lrn must compute into scratch.
        INDArray base = Nd4j.create(seq(2 * 2 * 2 * 7, -1f, 0.03f), new long[]{2, 2, 2, 7});
        INDArray input = base.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, 6));
        INDArray output = base.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(1, 7));
        LocalResponseNormalizationConfig config = new LocalResponseNormalizationConfig(1e-2, 0.75, 1.0, 2);
        INDArray expected = Nd4j.exec(new LocalResponseNormalization(input.dup(), config))[0];

        Nd4j.exec(new LocalResponseNormalization(input, output, config));

        assertEquals(expected, output, "lrn into an output overlapping its input");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testBatchnormWithoutGammaBetaLeavesMeanUnchanged(Nd4jBackend backend) {
        int n = 2, c = 3, h = 2, w = 2;
        double eps = 1e-5;
        INDArray x = Nd4j.create(seq(n * c * h * w, -1f, 0.08f), new long[]{n, c, h, w});
        INDArray mean = Nd4j.createFromArray(0.1f, -0.2f, 0.3f);
        INDArray variance = Nd4j.createFromArray(0.5f, 1.5f, 2.0f);
        INDArray meanBefore = mean.dup();
        INDArray varianceBefore = variance.dup();

        INDArray out = Nd4j.exec(new BatchNorm(x, mean, variance, null, null, eps, 1))[0];

        assertEquals(meanBefore, mean, "batchnorm without gamma/beta overwrote mean");
        assertEquals(varianceBefore, variance, "batchnorm without gamma/beta overwrote variance");
        INDArray expected = Nd4j.create(DataType.FLOAT, n, c, h, w);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < c; j++)
                for (int k = 0; k < h; k++)
                    for (int l = 0; l < w; l++)
                        expected.putScalar(new long[]{i, j, k, l},
                                (x.getDouble(i, j, k, l) - meanBefore.getDouble(j)) / Math.sqrt(varianceBefore.getDouble(j) + eps));
        assertEquals(expected, out, "batchnorm without gamma/beta");
    }
}
