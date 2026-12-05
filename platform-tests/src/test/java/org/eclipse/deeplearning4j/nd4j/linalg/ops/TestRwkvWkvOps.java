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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Regression tests for the P6 RWKV WKV recurrence kernels (rwkv_wkv6 / rwkv_wkv7).
 * These are new native kernels validated against pure-Java double-precision
 * references implementing the same documented recurrence (self-consistency;
 * exact ggml parity is not asserted — the ops are unreferenced and there is no
 * golden without a llamacpp build).
 *
 * <h2>Running</h2>
 * <pre>
 * cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
 *   -Dtest=TestRwkvWkvOps 2>&1 | tee /tmp/test-rwkv.log
 * </pre>
 */
@Slf4j
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class TestRwkvWkvOps {

    private static final int B = 2, T = 4, H = 2, S = 3;

    private static double get(INDArray a, int b, int t, int h, int s) { return a.getDouble(b, t, h, s); }

    @Test
    public void testRwkvWkv6AgainstReference() {
        Nd4j.getRandom().setSeed(61);
        INDArray k = Nd4j.rand(DataType.FLOAT, B, T, H, S).subi(0.5);
        INDArray v = Nd4j.rand(DataType.FLOAT, B, T, H, S).subi(0.5);
        INDArray r = Nd4j.rand(DataType.FLOAT, B, T, H, S).subi(0.5);
        INDArray tf = Nd4j.rand(DataType.FLOAT, H, S).subi(0.5);
        INDArray td = Nd4j.rand(DataType.FLOAT, B, T, H, S).mul(0.5).add(0.3);  // decay in (0.3,0.8)
        INDArray state = Nd4j.rand(DataType.FLOAT, B, H, S, S).subi(0.5);

        INDArray out = Nd4j.exec(DynamicCustomOp.builder("rwkv_wkv6")
                .addInputs(k, v, r, tf, td, state).build())[0];
        assertArrayEquals(new long[]{B, T, H, S}, out.shape());

        for (int b = 0; b < B; b++) {
            for (int h = 0; h < H; h++) {
                double[][] ss = new double[S][S];
                for (int i = 0; i < S; i++) for (int j = 0; j < S; j++) ss[i][j] = state.getDouble(b, h, i, j);
                for (int t = 0; t < T; t++) {
                    double[] y = new double[S];
                    for (int i = 0; i < S; i++) {
                        double ki = get(k, b, t, h, i), ri = get(r, b, t, h, i);
                        double tfi = tf.getDouble(h, i), tdi = get(td, b, t, h, i);
                        for (int j = 0; j < S; j++) {
                            double kv = ki * get(v, b, t, h, j);
                            y[j] += ri * (tfi * kv + ss[i][j]);
                            ss[i][j] = tdi * ss[i][j] + kv;
                        }
                    }
                    for (int j = 0; j < S; j++)
                        assertEquals(y[j], out.getDouble(b, t, h, j), 1e-4, "wkv6 [" + b + "," + t + "," + h + "," + j + "]");
                }
            }
        }
    }

    @Test
    public void testRwkvWkv7AgainstReference() {
        Nd4j.getRandom().setSeed(62);
        INDArray r = Nd4j.rand(DataType.FLOAT, B, T, H, S).subi(0.5);
        INDArray w = Nd4j.rand(DataType.FLOAT, B, T, H, S).mul(0.5).add(0.3);
        INDArray k = Nd4j.rand(DataType.FLOAT, B, T, H, S).subi(0.5);
        INDArray v = Nd4j.rand(DataType.FLOAT, B, T, H, S).subi(0.5);
        INDArray a = Nd4j.rand(DataType.FLOAT, B, T, H, S).subi(0.5);
        INDArray bb = Nd4j.rand(DataType.FLOAT, B, T, H, S).subi(0.5);
        INDArray state = Nd4j.rand(DataType.FLOAT, B, H, S, S).subi(0.5);

        INDArray out = Nd4j.exec(DynamicCustomOp.builder("rwkv_wkv7")
                .addInputs(r, w, k, v, a, bb, state).build())[0];
        assertArrayEquals(new long[]{B, T, H, S}, out.shape());

        for (int b = 0; b < B; b++) {
            for (int h = 0; h < H; h++) {
                double[][] ss = new double[S][S];
                for (int i = 0; i < S; i++) for (int j = 0; j < S; j++) ss[i][j] = state.getDouble(b, h, i, j);
                for (int t = 0; t < T; t++) {
                    double[] sa = new double[S];
                    for (int i = 0; i < S; i++)
                        for (int j = 0; j < S; j++) sa[j] += get(a, b, t, h, i) * ss[i][j];
                    double[] y = new double[S];
                    for (int i = 0; i < S; i++) {
                        double ki = get(k, b, t, h, i), wi = get(w, b, t, h, i);
                        double bi = get(bb, b, t, h, i), ri = get(r, b, t, h, i);
                        for (int j = 0; j < S; j++) {
                            ss[i][j] = wi * ss[i][j] + ki * get(v, b, t, h, j) + bi * sa[j];
                            y[j] += ri * ss[i][j];
                        }
                    }
                    for (int j = 0; j < S; j++)
                        assertEquals(y[j], out.getDouble(b, t, h, j), 1e-4, "wkv7 [" + b + "," + t + "," + h + "," + j + "]");
                }
            }
        }
    }

    @Test
    public void testWkv6ZeroStateSingleToken() {
        // T=1, zero state: out[j] = sum_i r[i]*tf[i]*k[i]*v[j]
        INDArray k = Nd4j.rand(DataType.FLOAT, 1, 1, 1, S).subi(0.5);
        INDArray v = Nd4j.rand(DataType.FLOAT, 1, 1, 1, S).subi(0.5);
        INDArray r = Nd4j.rand(DataType.FLOAT, 1, 1, 1, S).subi(0.5);
        INDArray tf = Nd4j.rand(DataType.FLOAT, 1, S).subi(0.5);
        INDArray td = Nd4j.rand(DataType.FLOAT, 1, 1, 1, S);
        INDArray state = Nd4j.zeros(DataType.FLOAT, 1, 1, S, S);

        INDArray out = Nd4j.exec(DynamicCustomOp.builder("rwkv_wkv6")
                .addInputs(k, v, r, tf, td, state).build())[0];

        for (int j = 0; j < S; j++) {
            double expected = 0;
            for (int i = 0; i < S; i++)
                expected += r.getDouble(0, 0, 0, i) * tf.getDouble(0, i) * k.getDouble(0, 0, 0, i) * v.getDouble(0, 0, 0, j);
            assertEquals(expected, out.getDouble(0, 0, 0, j), 1e-5, "wkv6 zero-state token " + j);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Every float type: the recurrence runs in the accumulator (double for DOUBLE, float otherwise) and each result
    // is rounded to the type once, so the state is not rounded to HALF or BFLOAT16 at every step.
    // ------------------------------------------------------------------------------------------------------------

    /** Tolerance relative to a value: one rounding of the result to the type, doubled. */
    private static double relativeTolerance(DataType type) {
        switch (type) {
            case HALF:
                return 1e-3;
            case BFLOAT16:
                return 4e-3;
            case FLOAT:
                return 1e-5;
            default:
                return 1e-11;
        }
    }

    /** The arithmetic of the accumulator (float for HALF, BFLOAT16 and FLOAT) on values of magnitude up to a few units. */
    private static double absoluteTolerance(DataType type) {
        return type == DataType.DOUBLE ? 1e-11 : 1e-5;
    }

    /** Values uniform in [lo, hi), rounded to the type: the references read the rounded values. */
    private static INDArray values(DataType type, long seed, double lo, double hi, long... shape) {
        Nd4j.getRandom().setSeed(seed);
        return Nd4j.rand(DataType.DOUBLE, shape).muli(hi - lo).addi(lo).castTo(type);
    }

    private static void assertWithinRounding(DataType type, String label, double[] expected, INDArray actual) {
        double[] values = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertEquals(expected.length, values.length, label + " length");
        for (int i = 0; i < expected.length; i++) {
            double tolerance = relativeTolerance(type) * Math.abs(expected[i]) + absoluteTolerance(type);
            assertEquals(expected[i], values[i], tolerance, label + " at " + i + " of " + type);
        }
    }

    /** {y flat in [B, T, H, S] order, the final state flat in [B, H, S, S] order}, in double precision. */
    private static double[][] wkv6Reference(INDArray k, INDArray v, INDArray r, INDArray tf, INDArray td,
                                            INDArray state) {
        int nb = (int) k.size(0), nt = (int) k.size(1), nh = (int) k.size(2), ns = (int) k.size(3);
        double[] out = new double[nb * nt * nh * ns];
        double[] finalState = new double[nb * nh * ns * ns];
        for (int b = 0; b < nb; b++) {
            for (int h = 0; h < nh; h++) {
                double[][] ss = new double[ns][ns];
                for (int i = 0; i < ns; i++) for (int j = 0; j < ns; j++) ss[i][j] = state.getDouble(b, h, i, j);
                for (int t = 0; t < nt; t++) {
                    double[] y = new double[ns];
                    for (int i = 0; i < ns; i++) {
                        double ki = get(k, b, t, h, i), ri = get(r, b, t, h, i);
                        double tfi = tf.getDouble(h, i), tdi = get(td, b, t, h, i);
                        for (int j = 0; j < ns; j++) {
                            double kv = ki * get(v, b, t, h, j);
                            y[j] += ri * (tfi * kv + ss[i][j]);
                            ss[i][j] = tdi * ss[i][j] + kv;
                        }
                    }
                    for (int j = 0; j < ns; j++) out[((b * nt + t) * nh + h) * ns + j] = y[j];
                }
                for (int i = 0; i < ns; i++)
                    for (int j = 0; j < ns; j++) finalState[((b * nh + h) * ns + i) * ns + j] = ss[i][j];
            }
        }
        return new double[][]{out, finalState};
    }

    /** {y flat in [B, T, H, S] order, the final state flat in [B, H, S, S] order}, in double precision. */
    private static double[][] wkv7Reference(INDArray r, INDArray w, INDArray k, INDArray v, INDArray a, INDArray bb,
                                            INDArray state) {
        int nb = (int) k.size(0), nt = (int) k.size(1), nh = (int) k.size(2), ns = (int) k.size(3);
        double[] out = new double[nb * nt * nh * ns];
        double[] finalState = new double[nb * nh * ns * ns];
        for (int b = 0; b < nb; b++) {
            for (int h = 0; h < nh; h++) {
                double[][] ss = new double[ns][ns];
                for (int i = 0; i < ns; i++) for (int j = 0; j < ns; j++) ss[i][j] = state.getDouble(b, h, i, j);
                for (int t = 0; t < nt; t++) {
                    double[] sa = new double[ns];
                    for (int i = 0; i < ns; i++)
                        for (int j = 0; j < ns; j++) sa[j] += get(a, b, t, h, i) * ss[i][j];
                    double[] y = new double[ns];
                    for (int i = 0; i < ns; i++) {
                        double ki = get(k, b, t, h, i), wi = get(w, b, t, h, i);
                        double bi = get(bb, b, t, h, i), ri = get(r, b, t, h, i);
                        for (int j = 0; j < ns; j++) {
                            ss[i][j] = wi * ss[i][j] + ki * get(v, b, t, h, j) + bi * sa[j];
                            y[j] += ri * ss[i][j];
                        }
                    }
                    for (int j = 0; j < ns; j++) out[((b * nt + t) * nh + h) * ns + j] = y[j];
                }
                for (int i = 0; i < ns; i++)
                    for (int j = 0; j < ns; j++) finalState[((b * nh + h) * ns + i) * ns + j] = ss[i][j];
            }
        }
        return new double[][]{out, finalState};
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    public void testRwkvWkv6OfEveryType(DataType type) {
        INDArray k = values(type, 161, -0.5, 0.5, B, T, H, S);
        INDArray v = values(type, 162, -0.5, 0.5, B, T, H, S);
        INDArray r = values(type, 163, -0.5, 0.5, B, T, H, S);
        INDArray tf = values(type, 164, -0.5, 0.5, H, S);
        INDArray td = values(type, 165, 0.3, 0.8, B, T, H, S);
        INDArray state = values(type, 166, -0.5, 0.5, B, H, S, S);

        INDArray[] outputs = Nd4j.exec(DynamicCustomOp.builder("rwkv_wkv6")
                .addInputs(k, v, r, tf, td, state).build());

        assertEquals(type, outputs[0].dataType(), "y type");
        assertEquals(type, outputs[1].dataType(), "state type");
        double[][] expected = wkv6Reference(k, v, r, tf, td, state);
        assertWithinRounding(type, "wkv6 y", expected[0], outputs[0]);
        assertWithinRounding(type, "wkv6 state", expected[1], outputs[1]);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    public void testRwkvWkv7OfEveryType(DataType type) {
        INDArray r = values(type, 171, -0.5, 0.5, B, T, H, S);
        INDArray w = values(type, 172, 0.3, 0.8, B, T, H, S);
        INDArray k = values(type, 173, -0.5, 0.5, B, T, H, S);
        INDArray v = values(type, 174, -0.5, 0.5, B, T, H, S);
        INDArray a = values(type, 175, -0.5, 0.5, B, T, H, S);
        INDArray bb = values(type, 176, -0.5, 0.5, B, T, H, S);
        INDArray state = values(type, 177, -0.5, 0.5, B, H, S, S);

        INDArray[] outputs = Nd4j.exec(DynamicCustomOp.builder("rwkv_wkv7")
                .addInputs(r, w, k, v, a, bb, state).build());

        assertEquals(type, outputs[0].dataType(), "y type");
        assertEquals(type, outputs[1].dataType(), "state type");
        double[][] expected = wkv7Reference(r, w, k, v, a, bb, state);
        assertWithinRounding(type, "wkv7 y", expected[0], outputs[0]);
        assertWithinRounding(type, "wkv7 state", expected[1], outputs[1]);
    }

    /**
     * With no decay every step adds k * v = increment^2 to a state that starts at 1: less than half a unit in the last
     * place of HALF (2^-11 at 1) or BFLOAT16 (2^-8), so a state rounded to the type at every step loses every increment
     * and stays 1, while the accumulator keeps their sum, 1 + 16 * increment^2.
     */
    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    public void testRwkvStateGainsIncrementsBelowTheStorageResolution(DataType type) {
        int steps = 16;
        double increment = type == DataType.BFLOAT16 ? 0.03125 : 0.015625;  // 2^-5, 2^-6
        long[] sequence = {1, steps, 1, S};
        INDArray ones = Nd4j.ones(type, sequence);
        INDArray zeros = Nd4j.zeros(type, sequence);
        INDArray increments = Nd4j.valueArrayOf(sequence, increment, type);
        INDArray state = Nd4j.ones(type, 1, 1, S, S);

        // wkv6: y = r * (tf * k * v + state before the update); tf = 0 leaves the state
        INDArray tf = Nd4j.zeros(type, 1, S);
        INDArray[] wkv6 = Nd4j.exec(DynamicCustomOp.builder("rwkv_wkv6")
                .addInputs(increments, increments, ones, tf, ones, state).build());
        double[][] expected6 = wkv6Reference(increments, increments, ones, tf, ones, state);
        assertEquals(1 + steps * increment * increment, expected6[1][0], 1e-12, "the state of the wkv6 reference");
        assertWithinRounding(type, "wkv6 y", expected6[0], wkv6[0]);
        assertWithinRounding(type, "wkv6 state", expected6[1], wkv6[1]);

        // wkv7 with a = 0: the state is w * state + k * v
        INDArray[] wkv7 = Nd4j.exec(DynamicCustomOp.builder("rwkv_wkv7")
                .addInputs(ones, ones, increments, increments, zeros, ones, state).build());
        double[][] expected7 = wkv7Reference(ones, ones, increments, increments, zeros, ones, state);
        assertEquals(1 + steps * increment * increment, expected7[1][0], 1e-12, "the state of the wkv7 reference");
        assertWithinRounding(type, "wkv7 y", expected7[0], wkv7[0]);
        assertWithinRounding(type, "wkv7 state", expected7[1], wkv7[1]);
    }
}
