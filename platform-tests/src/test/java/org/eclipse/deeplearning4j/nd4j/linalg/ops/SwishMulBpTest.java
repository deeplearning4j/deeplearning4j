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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMulBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * swish_mul_bp, the gradients of swish_mul(x, y) = silu(x) * y, against a double-precision reference. swish_mul
 * broadcasts y into x's shape, but its backprop assigned the x-shaped dL/dy = dL/dout * silu(x) into y's gradient
 * without summing it, so every broadcast y failed. It now sums over the axes y was broadcast along. Both gradients come
 * from the fused siluAndMul derivative, computed in float (double when an operand is double) and rounded once into
 * each gradient's type.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class SwishMulBpTest extends BaseNd4jTestWithBackends {

    private static final long[] X_SHAPE = {2, 3, 4};
    /** Every way y can broadcast into X_SHAPE, the same shape first. */
    private static final long[][] Y_SHAPES = {{2, 3, 4}, {4}, {3, 1}, {1, 4}, {1}, {2, 1, 4}, {1, 1, 1}, {3, 4}};

    /** Values of the given type, uniform in [lo, hi): generated in FLOAT (DOUBLE for DOUBLE) and rounded to the type. */
    private static INDArray random(DataType type, long seed, double lo, double hi, long... shape) {
        Nd4j.getRandom().setSeed(seed);
        DataType generated = type == DataType.DOUBLE ? DataType.DOUBLE : DataType.FLOAT;
        INDArray values = Nd4j.rand(generated, shape).muli(hi - lo).addi(lo);
        return values.dataType() == type ? values : values.castTo(type);
    }

    private static double[] values(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    /** [0] dL/dx in x's shape, [1] dL/dy in y's shape, flat in C order, from the operands' own values. */
    private static double[][] reference(INDArray x, INDArray y, INDArray dOut) {
        long[] xShape = x.shape();
        long[] yShape = y.shape();
        double[] xs = values(x);
        double[] ys = values(y);
        double[] gs = values(dOut);
        double[] dx = new double[xs.length];
        double[] dy = new double[ys.length];
        int rank = xShape.length;
        int offset = rank - yShape.length;
        long[] coords = new long[rank];
        for (int i = 0; i < xs.length; i++) {
            long rest = i;
            for (int d = rank - 1; d >= 0; d--) {
                coords[d] = rest % xShape[d];
                rest /= xShape[d];
            }
            // y right-aligned against x, its unit dimensions repeated
            int yi = 0;
            for (int d = 0; d < yShape.length; d++) yi = (int) (yi * yShape[d] + (yShape[d] == 1 ? 0 : coords[d + offset]));
            double s = 1 / (1 + Math.exp(-xs[i]));
            dx[i] = gs[i] * ys[yi] * s * (1 + xs[i] * (1 - s));
            dy[yi] += gs[i] * xs[i] * s;
        }
        return new double[][]{dx, dy};
    }

    /** A bound for one rounding into the type from float (double for DOUBLE), relative above magnitude 1. */
    private static double toleranceOf(DataType type) {
        switch (type) {
            case DOUBLE:
                return 1e-12;
            case FLOAT:
                return 1e-5;
            case HALF:
                return 2e-3;
            default:
                return 1.6e-2;
        }
    }

    private static void assertGradient(String label, INDArray expectedShapeOf, DataType type, double[] expected,
                                       INDArray actual) {
        assertEquals(type, actual.dataType(), label + " type");
        assertArrayEquals(expectedShapeOf.shape(), actual.shape(), label + " shape");
        double[] got = values(actual);
        double tolerance = toleranceOf(type);
        for (int i = 0; i < got.length; i++) {
            double bound = tolerance * Math.max(1, Math.abs(expected[i]));
            assertTrue(Math.abs(got[i] - expected[i]) <= bound,
                    label + " [" + i + "]: got " + got[i] + ", expected " + expected[i]);
        }
    }

    private static void check(String label, INDArray x, INDArray y, INDArray dOut) {
        INDArray[] grads = Nd4j.exec(new SwishMulBp(x, y, dOut, null, null));
        assertEquals(2, grads.length, label + " gradients");
        double[][] expected = reference(x, y, dOut);
        assertGradient(label + " dL/dx", x, x.dataType(), expected[0], grads[0]);
        assertGradient(label + " dL/dy", y, y.dataType(), expected[1], grads[1]);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gradientsForEveryBroadcastOfY(Nd4jBackend backend) {
        DataType[] types = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
        for (DataType type : types) {
            for (int s = 0; s < Y_SHAPES.length; s++) {
                long seed = 100L * s + type.ordinal();
                INDArray x = random(type, seed, -3, 3, X_SHAPE);
                INDArray y = random(type, seed + 1, -2, 2, Y_SHAPES[s]);
                INDArray dOut = random(type, seed + 2, -1, 1, X_SHAPE);
                check(type + " y " + Arrays.toString(Y_SHAPES[s]), x, y, dOut);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gradientsForMixedTypes(Nd4jBackend backend) {
        // {x, y, dL/dout}: the gradients take x's and y's types, the arithmetic float or double.
        DataType[][] combos = {
                {DataType.HALF, DataType.FLOAT, DataType.FLOAT},
                {DataType.FLOAT, DataType.HALF, DataType.HALF},
                {DataType.BFLOAT16, DataType.DOUBLE, DataType.FLOAT},
                {DataType.FLOAT, DataType.FLOAT, DataType.DOUBLE},
                {DataType.HALF, DataType.HALF, DataType.FLOAT},
        };
        for (DataType[] combo : combos) {
            for (long[] yShape : new long[][]{X_SHAPE, {3, 1}}) {
                INDArray x = random(combo[0], 7, -3, 3, X_SHAPE);
                INDArray y = random(combo[1], 8, -2, 2, yShape);
                INDArray dOut = random(combo[2], 9, -1, 1, X_SHAPE);
                check(Arrays.toString(combo) + " y " + Arrays.toString(yShape), x, y, dOut);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sameDiffGradientSumsOverTheBroadcastAxes(Nd4jBackend backend) {
        for (long[] yShape : new long[][]{{3, 1}, {4}, X_SHAPE}) {
            INDArray xArr = random(DataType.DOUBLE, 21, -3, 3, X_SHAPE);
            INDArray yArr = random(DataType.DOUBLE, 22, -2, 2, yShape);
            INDArray wArr = random(DataType.DOUBLE, 23, -1, 1, X_SHAPE);

            SameDiff sd = SameDiff.create();
            SDVariable x = sd.var("x", xArr);
            SDVariable y = sd.var("y", yArr);
            SDVariable out = new SwishMul(sd, x, y).outputVariable();
            // the loss sum(out * w) has dLoss/dout = w
            out.mul(sd.constant("w", wArr)).sum("loss").markAsLoss();
            Map<String, INDArray> grads = sd.calculateGradients(null, "x", "y");

            String label = "SameDiff y " + Arrays.toString(yShape);
            double[][] expected = reference(xArr, yArr, wArr);
            assertGradient(label + " dL/dx", xArr, DataType.DOUBLE, expected[0], grads.get("x"));
            assertGradient(label + " dL/dy", yArr, DataType.DOUBLE, expected[1], grads.get("y"));
        }
    }
}
