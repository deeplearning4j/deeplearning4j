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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveAvgPooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveAvgPooling2DBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveAvgPooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveMaxPooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveMaxPooling2DBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Pins the native adaptive_avgpool2d / adaptive_maxpool2d (+ _bp) / adaptive_avgpool3d contract
 * (adaptive_pooling.cpp) against an independent reference: VALID windows starting at o * stride,
 * stride = floor(in / out), kernel = in - (out - 1) * stride -- the geometry
 * adaptive_maxpool2d_bp_bp's helper walks.
 *
 * The ops delegate to avgpool2d / maxpool2d / avgpool3dnew, whose iArgs are
 * {k.., s.., p.., d.., isSameMode, extraParam0, layout (0-NC.., 1-N..C)}. They once passed their
 * isNCHW flag in the isSameMode slot and 0 in the layout slot (and adaptive_avgpool3d passed one
 * iArg short), so NCHW ran SAME (wrong output extent whenever in % out != 0) and NHWC was read as
 * NCHW. Every case below uses a non-divisible extent, and every 2D case runs in both layouts.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class AdaptivePoolingNativeContractTest extends BaseNd4jTestWithBackends {

    private static final double EPS = 1e-10;

    // {inH, inW, outH, outW}: 7->3 and 5->2 overlap windows (kernel 3 > stride 2); 6->4 is stride 1.
    private static final int[][] CASES_2D = {{7, 5, 3, 2}, {9, 6, 4, 4}, {5, 7, 2, 3}};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAdaptiveAvgPool2dBothLayouts(Nd4jBackend backend) {
        for (int[] c : CASES_2D) {
            for (boolean nchw : new boolean[]{true, false}) {
                INDArray inNchw = input(2, 3, c[0], c[1]);
                INDArray expectedNchw = pool2d(inNchw, c[2], c[3], false);
                INDArray in = nchw ? inNchw : toNhwc(inNchw);
                INDArray expected = nchw ? expectedNchw : toNhwc(expectedNchw);
                INDArray actual = Nd4j.exec(new AdaptiveAvgPooling2D(in, c[2], c[3], nchw))[0];
                assertMatches(expected, actual, "adaptive_avgpool2d " + Arrays.toString(c) + " nchw=" + nchw);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAdaptiveMaxPool2dBothLayouts(Nd4jBackend backend) {
        for (int[] c : CASES_2D) {
            for (boolean nchw : new boolean[]{true, false}) {
                INDArray inNchw = input(2, 3, c[0], c[1]);
                INDArray expectedNchw = pool2d(inNchw, c[2], c[3], true);
                INDArray in = nchw ? inNchw : toNhwc(inNchw);
                INDArray expected = nchw ? expectedNchw : toNhwc(expectedNchw);
                INDArray actual = Nd4j.exec(new AdaptiveMaxPooling2D(in, c[2], c[3], nchw))[0];
                assertMatches(expected, actual, "adaptive_maxpool2d " + Arrays.toString(c) + " nchw=" + nchw);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAdaptiveAvgPool2dBpBothLayouts(Nd4jBackend backend) {
        for (int[] c : CASES_2D) {
            for (boolean nchw : new boolean[]{true, false}) {
                INDArray inNchw = input(2, 3, c[0], c[1]);
                INDArray gradOutNchw = input(2, 3, c[2], c[3]);
                INDArray expectedNchw = pool2dBp(inNchw, gradOutNchw, false);
                INDArray in = nchw ? inNchw : toNhwc(inNchw);
                INDArray gradOut = nchw ? gradOutNchw : toNhwc(gradOutNchw);
                INDArray expected = nchw ? expectedNchw : toNhwc(expectedNchw);
                INDArray actual = Nd4j.exec(new AdaptiveAvgPooling2DBp(in, gradOut, c[2], c[3], nchw))[0];
                assertMatches(expected, actual, "adaptive_avgpool2d_bp " + Arrays.toString(c) + " nchw=" + nchw);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAdaptiveMaxPool2dBpBothLayouts(Nd4jBackend backend) {
        for (int[] c : CASES_2D) {
            for (boolean nchw : new boolean[]{true, false}) {
                // Distinct uniform values: every window has a unique max, so the routed tap is unambiguous.
                INDArray inNchw = input(2, 3, c[0], c[1]);
                INDArray gradOutNchw = input(2, 3, c[2], c[3]);
                INDArray expectedNchw = pool2dBp(inNchw, gradOutNchw, true);
                INDArray in = nchw ? inNchw : toNhwc(inNchw);
                INDArray gradOut = nchw ? gradOutNchw : toNhwc(gradOutNchw);
                INDArray expected = nchw ? expectedNchw : toNhwc(expectedNchw);
                INDArray actual = Nd4j.exec(new AdaptiveMaxPooling2DBp(in, gradOut, c[2], c[3], nchw))[0];
                assertMatches(expected, actual, "adaptive_maxpool2d_bp " + Arrays.toString(c) + " nchw=" + nchw);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAdaptiveAvgPool3dBothLayouts(Nd4jBackend backend) {
        // {7, 5, 6} -> {3, 2, 4}: strides {2, 2, 1}, kernels {3, 3, 3}.
        int[] in = {7, 5, 6};
        int[] out = {3, 2, 4};
        for (boolean ncdhw : new boolean[]{true, false}) {
            INDArray inNcdhw = Nd4j.rand(DataType.DOUBLE, 2, 3, in[0], in[1], in[2]);
            INDArray expectedNcdhw = avgPool3d(inNcdhw, out);
            INDArray input = ncdhw ? inNcdhw : inNcdhw.permute(0, 2, 3, 4, 1).dup('c');
            INDArray expected = ncdhw ? expectedNcdhw : expectedNcdhw.permute(0, 2, 3, 4, 1).dup('c');
            INDArray actual = Nd4j.exec(new AdaptiveAvgPooling3D(input, out[0], out[1], out[2], ncdhw))[0];
            assertMatches(expected, actual, "adaptive_avgpool3d ncdhw=" + ncdhw);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNonPositiveOutputSizesAreRejected(Nd4jBackend backend) {
        // The window geometry is stride = floor(in / out): a zero output extent divided by zero and a negative one
        // made a negative stride, so none of the ops may run with one.
        INDArray in = input(2, 3, 7, 5);
        INDArray gradOut = input(2, 3, 3, 2);
        for (int[] bad : new int[][]{{0, 2}, {3, 0}, {-1, 2}, {3, -2}}) {
            assertThrows(RuntimeException.class,
                    () -> Nd4j.exec(new AdaptiveAvgPooling2D(in, bad[0], bad[1], true)));
            assertThrows(RuntimeException.class,
                    () -> Nd4j.exec(new AdaptiveMaxPooling2D(in, bad[0], bad[1], true)));
            assertThrows(RuntimeException.class,
                    () -> Nd4j.exec(new AdaptiveAvgPooling2DBp(in, gradOut, bad[0], bad[1], true)));
            assertThrows(RuntimeException.class,
                    () -> Nd4j.exec(new AdaptiveMaxPooling2DBp(in, gradOut, bad[0], bad[1], true)));
        }
        INDArray volume = Nd4j.rand(DataType.DOUBLE, 2, 3, 7, 5, 6);
        for (int[] bad : new int[][]{{0, 2, 4}, {3, 0, 4}, {3, 2, 0}, {-3, 2, 4}}) {
            assertThrows(RuntimeException.class,
                    () -> Nd4j.exec(new AdaptiveAvgPooling3D(volume, bad[0], bad[1], bad[2], true)));
        }
    }

    // ---------------------------------------------------------------- reference

    private static INDArray input(long... shape) {
        return Nd4j.rand(DataType.DOUBLE, shape);
    }

    private static INDArray toNhwc(INDArray nchw) {
        return nchw.permute(0, 2, 3, 1).dup('c');
    }

    private static long stride(long in, long out) {
        return in / out;
    }

    private static long kernel(long in, long out) {
        return in - (out - 1) * stride(in, out);
    }

    private static INDArray pool2d(INDArray x, int oH, int oW, boolean max) {
        long b = x.size(0), ch = x.size(1), iH = x.size(2), iW = x.size(3);
        long sH = stride(iH, oH), sW = stride(iW, oW), kH = kernel(iH, oH), kW = kernel(iW, oW);
        INDArray out = Nd4j.create(DataType.DOUBLE, b, ch, oH, oW);
        for (long n = 0; n < b; n++)
            for (long c = 0; c < ch; c++)
                for (long oh = 0; oh < oH; oh++)
                    for (long ow = 0; ow < oW; ow++) {
                        double acc = max ? Double.NEGATIVE_INFINITY : 0.0;
                        for (long kh = 0; kh < kH; kh++)
                            for (long kw = 0; kw < kW; kw++) {
                                double v = x.getDouble(n, c, oh * sH + kh, ow * sW + kw);
                                acc = max ? Math.max(acc, v) : acc + v;
                            }
                        out.putScalar(new long[]{n, c, oh, ow}, max ? acc : acc / (kH * kW));
                    }
        return out;
    }

    private static INDArray pool2dBp(INDArray x, INDArray gradOut, boolean max) {
        long b = x.size(0), ch = x.size(1), iH = x.size(2), iW = x.size(3);
        long oH = gradOut.size(2), oW = gradOut.size(3);
        long sH = stride(iH, oH), sW = stride(iW, oW), kH = kernel(iH, oH), kW = kernel(iW, oW);
        INDArray gradIn = Nd4j.zeros(DataType.DOUBLE, b, ch, iH, iW);
        for (long n = 0; n < b; n++)
            for (long c = 0; c < ch; c++)
                for (long oh = 0; oh < oH; oh++)
                    for (long ow = 0; ow < oW; ow++) {
                        double g = gradOut.getDouble(n, c, oh, ow);
                        if (max) {
                            long bestH = oh * sH, bestW = ow * sW;
                            double best = Double.NEGATIVE_INFINITY;
                            for (long kh = 0; kh < kH; kh++)
                                for (long kw = 0; kw < kW; kw++) {
                                    double v = x.getDouble(n, c, oh * sH + kh, ow * sW + kw);
                                    if (v > best) {
                                        best = v;
                                        bestH = oh * sH + kh;
                                        bestW = ow * sW + kw;
                                    }
                                }
                            long[] at = {n, c, bestH, bestW};
                            gradIn.putScalar(at, gradIn.getDouble(at) + g);
                        } else {
                            double share = g / (kH * kW);
                            for (long kh = 0; kh < kH; kh++)
                                for (long kw = 0; kw < kW; kw++) {
                                    long[] at = {n, c, oh * sH + kh, ow * sW + kw};
                                    gradIn.putScalar(at, gradIn.getDouble(at) + share);
                                }
                        }
                    }
        return gradIn;
    }

    private static INDArray avgPool3d(INDArray x, int[] o) {
        long b = x.size(0), ch = x.size(1);
        long[] i = {x.size(2), x.size(3), x.size(4)};
        long[] s = new long[3], k = new long[3];
        for (int a = 0; a < 3; a++) {
            s[a] = stride(i[a], o[a]);
            k[a] = kernel(i[a], o[a]);
        }
        INDArray out = Nd4j.create(DataType.DOUBLE, b, ch, o[0], o[1], o[2]);
        for (long n = 0; n < b; n++)
            for (long c = 0; c < ch; c++)
                for (long od = 0; od < o[0]; od++)
                    for (long oh = 0; oh < o[1]; oh++)
                        for (long ow = 0; ow < o[2]; ow++) {
                            double acc = 0.0;
                            for (long kd = 0; kd < k[0]; kd++)
                                for (long kh = 0; kh < k[1]; kh++)
                                    for (long kw = 0; kw < k[2]; kw++)
                                        acc += x.getDouble(n, c, od * s[0] + kd, oh * s[1] + kh, ow * s[2] + kw);
                            out.putScalar(new long[]{n, c, od, oh, ow}, acc / (k[0] * k[1] * k[2]));
                        }
        return out;
    }

    private static void assertMatches(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        assertTrue(expected.equalsWithEps(actual, EPS),
                what + ": values differ\nexpected=" + expected + "\nactual=" + actual);
    }
}
