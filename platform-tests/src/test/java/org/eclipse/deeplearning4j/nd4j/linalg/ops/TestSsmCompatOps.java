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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Regression tests for the P5 SSM compat ops: ssm_conv (adapter over
 * causal_conv1d) and ssm_scan (inline ZOH discretization + selective_scan).
 * Validated native-vs-native against the ops they delegate to.
 *
 * <h2>Running</h2>
 * <pre>
 * cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
 *   -Dtest=TestSsmCompatOps 2>&1 | tee /tmp/test-ssm.log
 * </pre>
 */
@Slf4j
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class TestSsmCompatOps {

    @Test
    public void testSsmConvMatchesCausalConv1d() {
        Nd4j.getRandom().setSeed(31);
        int B = 2, L = 6, D = 4, K = 4;
        INDArray x = Nd4j.rand(DataType.FLOAT, B, L, D).subi(0.5);
        INDArray weight = Nd4j.rand(DataType.FLOAT, D, K).subi(0.5);

        INDArray viaCompat = Nd4j.exec(DynamicCustomOp.builder("ssm_conv")
                .addInputs(x, weight).build())[0];

        // causal_conv1d, activation=none, wFormat=[D,K]; take output[0]
        INDArray viaNative = Nd4j.exec(DynamicCustomOp.builder("causal_conv1d")
                .addInputs(x, weight)
                .addIntegerArguments(0, 0)
                .build())[0];

        assertArrayEquals(x.shape(), viaCompat.shape());
        assertEquals(viaNative, viaCompat, "ssm_conv must equal causal_conv1d output[0]");
    }

    @Test
    public void testSsmScanMatchesDiscretizedSelectiveScan() {
        Nd4j.getRandom().setSeed(32);
        int B = 2, L = 5, dim = 4, state = 3;
        INDArray x = Nd4j.rand(DataType.FLOAT, B, L, dim).subi(0.5);
        INDArray dt = Nd4j.rand(DataType.FLOAT, B, L, state).muli(0.1);         // small positive steps
        INDArray a = Nd4j.rand(DataType.FLOAT, B, L, state).muli(-1);           // continuous A (negative)
        INDArray b = Nd4j.rand(DataType.FLOAT, B, L, state).subi(0.5);
        INDArray c = Nd4j.rand(DataType.FLOAT, B, L, state).subi(0.5);

        INDArray viaCompat = Nd4j.exec(DynamicCustomOp.builder("ssm_scan")
                .addInputs(x, dt, a, b, c).build())[0];

        // reference: pre-discretize, then selective_scan(x, A_bar, B_bar, C, D=0)
        INDArray aBar = Transforms.exp(dt.mul(a));
        INDArray bBar = dt.mul(b);
        INDArray dZero = Nd4j.zeros(DataType.FLOAT, dim);
        INDArray viaNative = Nd4j.exec(DynamicCustomOp.builder("selective_scan")
                .addInputs(x, aBar, bBar, c, dZero).build())[0];

        assertArrayEquals(x.shape(), viaCompat.shape());
        assertEquals(viaNative, viaCompat, "ssm_scan must equal discretized selective_scan");
    }

    @Test
    public void testSsmScanWithInitialState() {
        Nd4j.getRandom().setSeed(33);
        int B = 1, L = 4, dim = 3, state = 2;
        INDArray x = Nd4j.rand(DataType.FLOAT, B, L, dim).subi(0.5);
        INDArray dt = Nd4j.rand(DataType.FLOAT, B, L, state).muli(0.1);
        INDArray a = Nd4j.rand(DataType.FLOAT, B, L, state).muli(-1);
        INDArray b = Nd4j.rand(DataType.FLOAT, B, L, state).subi(0.5);
        INDArray c = Nd4j.rand(DataType.FLOAT, B, L, state).subi(0.5);
        INDArray s = Nd4j.rand(DataType.FLOAT, B, dim, state).subi(0.5);

        INDArray viaCompat = Nd4j.exec(DynamicCustomOp.builder("ssm_scan")
                .addInputs(x, dt, a, b, c, s).build())[0];

        INDArray aBar = Transforms.exp(dt.mul(a));
        INDArray bBar = dt.mul(b);
        INDArray dZero = Nd4j.zeros(DataType.FLOAT, dim);
        INDArray viaNative = Nd4j.exec(DynamicCustomOp.builder("selective_scan")
                .addInputs(x, aBar, bBar, c, dZero, s).build())[0];

        assertArrayEquals(x.shape(), viaCompat.shape());
        assertEquals(viaNative, viaCompat, "ssm_scan with initial state must match selective_scan(h0=s)");
    }

    /**
     * selective_scan runs in x's type; A, B, C, D, the initial state and the output may carry another floating type
     * (the descriptor admits them), which used to be read and written as x's type -- past the end of the buffer when
     * narrower. Each operand is converted to x's type first and the result is converted into the output.
     */
    @Test
    public void testSelectiveScanOperandsAndOutputOfOtherTypes() {
        Nd4j.getRandom().setSeed(34);
        int batch = 2, seq = 5, dim = 4, state = 3;
        INDArray x = Nd4j.rand(DataType.DOUBLE, batch, seq, dim).subi(0.5);
        INDArray a = Nd4j.rand(DataType.FLOAT, batch, seq, state).muli(0.5).addi(0.25);
        INDArray b = Nd4j.rand(DataType.FLOAT, batch, seq, state).subi(0.5).castTo(DataType.HALF);
        INDArray c = Nd4j.rand(DataType.FLOAT, batch, seq, state).subi(0.5);
        INDArray d = Nd4j.rand(DataType.FLOAT, dim).subi(0.5);
        INDArray h0 = Nd4j.rand(DataType.FLOAT, batch, dim, state).subi(0.5);
        INDArray out = Nd4j.create(DataType.FLOAT, batch, seq, dim);

        Nd4j.exec(DynamicCustomOp.builder("selective_scan")
                .addInputs(x, a, b, c, d, h0).addOutputs(out).build());

        // h = A h + B x, y = C . h + D x, scanned over the sequence from h0, in x's (double) type
        double[][][] h = new double[batch][dim][state];
        for (int i = 0; i < batch; i++) {
            for (int j = 0; j < dim; j++) {
                for (int s = 0; s < state; s++) {
                    h[i][j][s] = h0.getDouble(i, j, s);
                }
            }
        }
        for (int t = 0; t < seq; t++) {
            for (int i = 0; i < batch; i++) {
                for (int j = 0; j < dim; j++) {
                    double xv = x.getDouble(i, t, j);
                    double y = 0.0;
                    for (int s = 0; s < state; s++) {
                        h[i][j][s] = a.getDouble(i, t, s) * h[i][j][s] + b.getDouble(i, t, s) * xv;
                        y += c.getDouble(i, t, s) * h[i][j][s];
                    }
                    y += d.getDouble(j) * xv;
                    assertEquals(y, out.getDouble(i, t, j), 1e-6 * Math.abs(y) + 1e-6,
                            "selective_scan [" + i + "," + t + "," + j + "]");
                }
            }
        }
    }

    /**
     * The scan indexes every operand by x's [batch, seq_len, dim] and A's state_dim: an operand of another rank or
     * extent is read past its end, so it is rejected.
     */
    @Test
    public void testSelectiveScanRejectsOperandsOfOtherExtents() {
        Nd4j.getRandom().setSeed(35);
        int batch = 2, seq = 5, dim = 4, state = 3;
        INDArray x = Nd4j.rand(DataType.FLOAT, batch, seq, dim).subi(0.5);
        INDArray a = Nd4j.rand(DataType.FLOAT, batch, seq, state);
        INDArray b = Nd4j.rand(DataType.FLOAT, batch, seq, state).subi(0.5);
        INDArray c = Nd4j.rand(DataType.FLOAT, batch, seq, state).subi(0.5);
        INDArray d = Nd4j.rand(DataType.FLOAT, dim).subi(0.5);
        INDArray h0 = Nd4j.rand(DataType.FLOAT, batch, dim, state);

        // the well-formed call runs
        Nd4j.exec(DynamicCustomOp.builder("selective_scan").addInputs(x, a, b, c, d, h0).build());

        // A of another batch / sequence than x, B or C of another shape than A, D of another width, h0 transposed
        INDArray shortA = Nd4j.rand(DataType.FLOAT, batch, seq - 1, state);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("selective_scan")
                .addInputs(x, shortA, b, c, d).build()));
        INDArray narrowB = Nd4j.rand(DataType.FLOAT, batch, seq, state - 1);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("selective_scan")
                .addInputs(x, a, narrowB, c, d).build()));
        INDArray wideC = Nd4j.rand(DataType.FLOAT, batch, seq, state + 1);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("selective_scan")
                .addInputs(x, a, b, wideC, d).build()));
        INDArray shortD = Nd4j.rand(DataType.FLOAT, dim - 1);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("selective_scan")
                .addInputs(x, a, b, c, shortD).build()));
        INDArray transposedH0 = Nd4j.rand(DataType.FLOAT, batch, state, dim);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("selective_scan")
                .addInputs(x, a, b, c, d, transposedH0).build()));
        // a rank-2 A, and a rank-2 x
        INDArray rank2A = Nd4j.rand(DataType.FLOAT, seq, state);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("selective_scan")
                .addInputs(x, rank2A, b, c, d).build()));
        INDArray rank2X = Nd4j.rand(DataType.FLOAT, seq, dim);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("selective_scan")
                .addInputs(rank2X, a, b, c, d).build()));
    }
}
