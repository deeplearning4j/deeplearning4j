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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * gruCell_bp is the gradient of gruCell: with gradients Gr, Gu, Gc and Gh wrt gruCell's outputs r, u, c and
 * h = u * hLast + (1 - u) * c, its outputs are the derivatives of L = sum(Gr * r + Gu * u + Gc * c + Gh * h) wrt x,
 * hLast, the gate and cell weights and the biases, checked against central differences. The backprop ignored the
 * paths from h into u and c and from c into r, ordered the product with r on the path from hLast through c the wrong
 * way, and read freed copies of its gate activations.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class GruCellBackpropTest extends BaseNd4jTestWithBackends {

    private static INDArray[] gruCell(INDArray[] in) {
        return Nd4j.exec(DynamicCustomOp.builder("gruCell").addInputs(in).build());
    }

    /** L = sum over the four outputs of the output times its gradient. */
    private static double loss(INDArray[] in, INDArray[] grads) {
        INDArray[] out = gruCell(in);
        double l = 0;
        for (int k = 0; k < 4; k++)
            l += out[k].mul(grads[k]).sumNumber().doubleValue();
        return l;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void backpropIsTheGradientOfTheCell(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(47);
        int bS = 2, iS = 3, nU = 4;
        String[] names = {"x", "hLast", "W", "Wc", "b", "bc"};
        INDArray[] in = {
                Nd4j.rand(DataType.DOUBLE, bS, iS).subi(0.5),
                Nd4j.rand(DataType.DOUBLE, bS, nU).subi(0.5),
                Nd4j.rand(DataType.DOUBLE, iS + nU, 2 * nU).subi(0.5),
                Nd4j.rand(DataType.DOUBLE, iS + nU, nU).subi(0.5),
                Nd4j.rand(DataType.DOUBLE, 2 * nU).subi(0.5),
                Nd4j.rand(DataType.DOUBLE, nU).subi(0.5)};
        // gradients wrt r, u, c and h
        INDArray[] grads = new INDArray[4];
        for (int k = 0; k < 4; k++)
            grads[k] = Nd4j.rand(DataType.DOUBLE, bS, nU).subi(0.5);

        INDArray[] bpIn = new INDArray[10];
        System.arraycopy(in, 0, bpIn, 0, 6);
        System.arraycopy(grads, 0, bpIn, 6, 4);
        INDArray[] analytic = Nd4j.exec(DynamicCustomOp.builder("gruCell_bp").addInputs(bpIn).build());

        double eps = 1e-6;
        List<String> failures = new ArrayList<>();
        for (int p = 0; p < 6; p++) {
            INDArray param = in[p];
            for (int i = 0; i < param.length(); i++) {
                double orig = param.getDouble(i);
                param.putScalar(i, orig + eps);
                double plus = loss(in, grads);
                param.putScalar(i, orig - eps);
                double minus = loss(in, grads);
                param.putScalar(i, orig);
                double numeric = (plus - minus) / (2 * eps);
                double a = analytic[p].getDouble(i);
                if (Math.abs(a - numeric) > 1e-6 * Math.max(1, Math.abs(numeric)))
                    failures.add("d L / d " + names[p] + "[" + i + "]: " + a + " vs numeric " + numeric);
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    private static double maxAbsDifference(INDArray a, INDArray b) {
        double[] x = a.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] y = b.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertEquals(x.length, y.length, "compared arrays must have the same length");
        double worst = 0;
        for (int i = 0; i < x.length; i++) worst = Math.max(worst, Math.abs(x[i] - y[i]));
        return worst;
    }

    /**
     * gru and gru_bp run the recurrence in the widest floating type among their data tensors, converting the others (and
     * each result) instead of rejecting a mix. Every value below is a HALF value, so each type holds it exactly: the
     * mixed call is the all-DOUBLE call, and its results are DOUBLE.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gruAndGruBackpropAcceptDataTensorsOfOtherFloatingTypes(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(48);
        int time = 3, bS = 2, iS = 3, nU = 4;
        INDArray x = Nd4j.rand(DataType.FLOAT, time, bS, iS).subi(0.5).castTo(DataType.HALF);
        INDArray hI = Nd4j.rand(DataType.FLOAT, bS, nU).subi(0.5).castTo(DataType.HALF);
        INDArray wx = Nd4j.rand(DataType.FLOAT, iS, 3 * nU).subi(0.5).castTo(DataType.HALF);
        INDArray wh = Nd4j.rand(DataType.FLOAT, nU, 3 * nU).subi(0.5).castTo(DataType.HALF);
        INDArray b = Nd4j.rand(DataType.FLOAT, 3 * nU).subi(0.5).castTo(DataType.HALF);
        INDArray dLdh = Nd4j.rand(DataType.FLOAT, time, bS, nU).subi(0.5).castTo(DataType.HALF);

        // activations sigmoid (2) and tanh (0); no clipping
        long[] iArgs = {2, 0};
        Double[] tArgs = {0.0, 0.0, 0.0, 0.0, 0.0};

        INDArray hDouble = Nd4j.exec(DynamicCustomOp.builder("gru")
                .addInputs(x.castTo(DataType.DOUBLE), hI.castTo(DataType.DOUBLE), wx.castTo(DataType.DOUBLE),
                        wh.castTo(DataType.DOUBLE), b.castTo(DataType.DOUBLE))
                .addIntegerArguments(iArgs).addFloatingPointArguments(tArgs).build())[0];
        INDArray hMixed = Nd4j.exec(DynamicCustomOp.builder("gru")
                .addInputs(x, hI.castTo(DataType.DOUBLE), wx.castTo(DataType.FLOAT), wh, b.castTo(DataType.FLOAT))
                .addIntegerArguments(iArgs).addFloatingPointArguments(tArgs).build())[0];
        assertEquals(DataType.DOUBLE, hMixed.dataType(), "gru runs in the widest floating type of its data tensors");
        assertTrue(maxAbsDifference(hDouble, hMixed) < 1e-12, "gru over mixed floating types");

        INDArray[] gradsDouble = Nd4j.exec(DynamicCustomOp.builder("gru_bp")
                .addInputs(x.castTo(DataType.DOUBLE), hI.castTo(DataType.DOUBLE), wx.castTo(DataType.DOUBLE),
                        wh.castTo(DataType.DOUBLE), b.castTo(DataType.DOUBLE), dLdh.castTo(DataType.DOUBLE))
                .addIntegerArguments(iArgs).addFloatingPointArguments(tArgs).build());
        INDArray[] gradsMixed = Nd4j.exec(DynamicCustomOp.builder("gru_bp")
                .addInputs(x, hI.castTo(DataType.DOUBLE), wx.castTo(DataType.FLOAT), wh, b.castTo(DataType.FLOAT),
                        dLdh.castTo(DataType.FLOAT))
                .addIntegerArguments(iArgs).addFloatingPointArguments(tArgs).build());
        assertEquals(gradsDouble.length, gradsMixed.length);
        for (int k = 0; k < gradsDouble.length; k++) {
            assertEquals(DataType.DOUBLE, gradsMixed[k].dataType(), "gradient " + k + " has the recurrence's type");
            assertTrue(maxAbsDifference(gradsDouble[k], gradsMixed[k]) < 1e-12, "gru_bp gradient " + k);
        }
    }
}
