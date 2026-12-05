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
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAdd;
import org.nd4j.linalg.api.ops.impl.scalar.PRelu;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.PReluBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * biasadd and prelu against double-precision references, for mixed input/parameter types, views, aliasing and every
 * prelu sharedAxes form.
 * <p>
 * biasadd's output takes the input's type (its shape function used the bias's, while every kernel writes the input's),
 * and the bias is rounded to that type before the add. prelu's alpha has the input's dimensions after the first with
 * the shared axes set to 1, reshaped in alpha's own ordering and right-aligned against the input; the product runs in
 * float (double when an operand is double) and rounds once. The oneDNN helper must align alpha reshaped against the
 * input's own axes, not an un-reshaped alpha against the innermost dimension, and prelu_bp must accept inputs more
 * than 64 times alpha's length. The gradient at x == 0 is dL/dO.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class BiasAddPreluContractTest extends BaseNd4jTestWithBackends {

    /** {input, parameter} type pairs: the parameter is the bias or alpha. */
    private static final DataType[][] TYPE_PAIRS = {
            {DataType.FLOAT, DataType.FLOAT},
            {DataType.DOUBLE, DataType.DOUBLE},
            {DataType.HALF, DataType.FLOAT},
            {DataType.FLOAT, DataType.HALF},
            {DataType.BFLOAT16, DataType.DOUBLE},
            {DataType.DOUBLE, DataType.HALF},
            {DataType.HALF, DataType.BFLOAT16},
    };

    /** Values of the given type, uniform in [lo, hi): generated in FLOAT (DOUBLE for DOUBLE) and rounded to the type. */
    private static INDArray random(DataType type, long seed, double lo, double hi, long... shape) {
        Nd4j.getRandom().setSeed(seed);
        DataType generated = type == DataType.DOUBLE ? DataType.DOUBLE : DataType.FLOAT;
        INDArray values = Nd4j.rand(generated, shape).muli(hi - lo).addi(lo);
        return values.dataType() == type ? values : values.castTo(type);
    }

    /** random(...) with every seventh element set to zero, the point where prelu's two branches meet. */
    private static INDArray randomWithZeros(DataType type, long seed, long... shape) {
        INDArray values = random(type, seed, -3, 3, shape);
        INDArray flat = values.reshape(values.length());
        for (long i = 0; i < flat.length(); i += 7) flat.putScalar(i, 0.0);
        return values;
    }

    private static double[] values(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    /** Rounds each value to the type, as one store into it would. */
    private static double[] roundTo(DataType type, double[] values) {
        return Nd4j.createFromArray(values).castTo(type).castTo(DataType.DOUBLE).data().asDouble();
    }

    /** A bound for one rounding into the type from float (double for DOUBLE), relative above magnitude 1. */
    private static double toleranceOf(DataType type) {
        switch (type) {
            case DOUBLE:
                return 1e-12;
            case FLOAT:
                return 1e-6;
            case HALF:
                return 1e-3;
            default:
                return 8e-3;
        }
    }

    private static void assertValues(String label, DataType type, long[] shape, double[] expected, double[] scale,
                                     INDArray actual) {
        assertEquals(type, actual.dataType(), label + " type");
        assertArrayEquals(shape, actual.shape(), label + " shape");
        double[] got = values(actual);
        double tolerance = toleranceOf(type);
        for (int i = 0; i < got.length; i++) {
            double bound = tolerance * Math.max(1, scale == null ? Math.abs(expected[i]) : scale[i]);
            assertTrue(Math.abs(got[i] - expected[i]) <= bound,
                    label + " [" + i + "]: got " + got[i] + ", expected " + expected[i]);
        }
    }

    // ---------------------------------------------------------------- biasadd

    private static double[] biasAddReference(INDArray input, INDArray bias, boolean nchw) {
        long[] shape = input.shape();
        int channelDim = nchw ? 1 : shape.length - 1;
        double[] xs = values(input);
        // the bias is rounded to the input's type first
        double[] bs = roundTo(input.dataType(), values(bias));
        double[] out = new double[xs.length];
        long inner = 1;
        for (int d = channelDim + 1; d < shape.length; d++) inner *= shape[d];
        for (int i = 0; i < xs.length; i++) out[i] = xs[i] + bs[(int) ((i / inner) % shape[channelDim])];
        return out;
    }

    private static void checkBiasAdd(String label, INDArray input, INDArray bias, boolean nchw) {
        INDArray out = Nd4j.exec(new BiasAdd(input, bias, nchw))[0];
        assertValues(label, input.dataType(), input.shape(), biasAddReference(input, bias, nchw), null, out);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void biasAddTakesTheInputType(Nd4jBackend backend) {
        for (DataType[] pair : TYPE_PAIRS) {
            String types = Arrays.toString(pair);
            // rank 2 dense C order is CUDA's 2D kernel; the others go through the general kernel
            checkBiasAdd(types + " [5,8]", random(pair[0], 1, -3, 3, 5, 8), random(pair[1], 2, -2, 2, 8), false);
            checkBiasAdd(types + " NHWC", random(pair[0], 3, -3, 3, 2, 3, 4, 6), random(pair[1], 4, -2, 2, 6), false);
            checkBiasAdd(types + " NCHW", random(pair[0], 5, -3, 3, 2, 6, 3, 4), random(pair[1], 6, -2, 2, 6), true);
            // a permuted input view, its channels last
            INDArray permuted = random(pair[0], 7, -3, 3, 6, 2, 3, 4).permute(1, 2, 3, 0);
            checkBiasAdd(types + " permuted", permuted, random(pair[1], 8, -2, 2, 6), false);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void biasAddWritesAProvidedOutputAndInPlace(Nd4jBackend backend) {
        INDArray input = random(DataType.HALF, 11, -3, 3, 4, 5);
        INDArray bias = random(DataType.FLOAT, 12, -2, 2, 5);
        double[] expected = biasAddReference(input, bias, false);

        INDArray fOrder = Nd4j.create(DataType.HALF, new long[]{4, 5}, 'f');
        Nd4j.exec(new BiasAdd(input, bias, fOrder, false));
        assertValues("F-order output", DataType.HALF, input.shape(), expected, null, fOrder);

        INDArray inPlace = input.dup();
        Nd4j.exec(new BiasAdd(inPlace, bias, inPlace, false));
        assertValues("in place", DataType.HALF, input.shape(), expected, null, inPlace);
    }

    // ---------------------------------------------------------------- prelu

    /** prelu's alpha shape: the input's dimensions after the first, each shared axis set to 1. */
    private static long[] alphaShape(long[] inputShape, int... sharedAxes) {
        long[] shape = Arrays.copyOfRange(inputShape, 1, inputShape.length);
        for (int axis : sharedAxes) shape[(axis <= 0 ? axis + inputShape.length - 1 : axis) - 1] = 1;
        return shape;
    }

    /** The C-order index into alpha's values (reshaped to alphaShape) that input element i reads. */
    private static int alphaIndex(long i, long[] inputShape, long[] alpha) {
        int rank = inputShape.length;
        long[] coords = new long[rank];
        for (int d = rank - 1; d >= 0; d--) {
            coords[d] = i % inputShape[d];
            i /= inputShape[d];
        }
        long index = 0;
        for (int d = 0; d < alpha.length; d++) index = index * alpha[d] + (alpha[d] == 1 ? 0 : coords[d + 1]);
        return (int) index;
    }

    private static double[] preluReference(INDArray input, INDArray alpha, int... sharedAxes) {
        long[] shape = input.shape();
        long[] aShape = alphaShape(shape, sharedAxes);
        double[] xs = values(input);
        double[] as = values(alpha);
        double[] out = new double[xs.length];
        for (int i = 0; i < xs.length; i++)
            out[i] = xs[i] < 0 ? xs[i] * as[alphaIndex(i, shape, aShape)] : xs[i];
        return out;
    }

    private static void checkPrelu(String label, INDArray input, INDArray alpha, int... sharedAxes) {
        INDArray out = Nd4j.exec(new PRelu(input, alpha, sharedAxes))[0];
        assertValues(label, input.dataType(), input.shape(), preluReference(input, alpha, sharedAxes), null, out);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void preluForEverySharedAxesForm(Nd4jBackend backend) {
        // W == C, so an alpha [C] aligned against the innermost dimension would still pass the shape check
        long[] shape = {2, 3, 4, 3};
        int[][] sharedAxesForms = {{}, {2, 3}, {1}, {-1}, {1, 2, 3}, {0}};
        for (DataType[] pair : TYPE_PAIRS) {
            for (int[] sharedAxes : sharedAxesForms) {
                String label = Arrays.toString(pair) + " sharedAxes " + Arrays.toString(sharedAxes);
                INDArray input = randomWithZeros(pair[0], 21, shape);
                long[] aShape = alphaShape(shape, sharedAxes);
                // alpha in its own shape, and as the flat vector the op reshapes
                checkPrelu(label + " alpha " + Arrays.toString(aShape), input,
                        random(pair[1], 22, -1, 1, aShape), sharedAxes);
                INDArray flat = random(pair[1], 23, -1, 1, aShape);
                checkPrelu(label + " flat alpha", input, flat.reshape(flat.length()), sharedAxes);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void preluReadsViewsAndWritesInPlace(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF}) {
            // a permuted input view and an F-order alpha in the op's alpha shape
            INDArray input = randomWithZeros(type, 31, 5, 3, 4, 2).permute(3, 1, 2, 0);
            INDArray alpha = random(DataType.FLOAT, 32, -1, 1, 3, 4, 5).dup('f');
            checkPrelu(type + " views", input, alpha);

            INDArray dense = randomWithZeros(type, 33, 2, 3, 4);
            INDArray alphaC = random(type, 34, -1, 1, 3, 4);
            double[] expected = preluReference(dense, alphaC);
            Nd4j.exec(new PRelu(dense, dense, alphaC));
            assertValues(type + " in place", type, dense.shape(), expected, null, dense);
        }
    }

    // ---------------------------------------------------------------- prelu_bp

    private static void checkPreluBp(String label, INDArray input, INDArray alpha, INDArray dLdO, int... sharedAxes) {
        long[] shape = input.shape();
        long[] aShape = alphaShape(shape, sharedAxes);
        double[] xs = values(input);
        double[] as = values(alpha);
        double[] gs = values(dLdO);
        double[] dx = new double[xs.length];
        double[] da = new double[as.length];
        double[] daScale = new double[as.length];
        for (int i = 0; i < xs.length; i++) {
            int a = alphaIndex(i, shape, aShape);
            dx[i] = xs[i] < 0 ? gs[i] * as[a] : gs[i];
            if (xs[i] < 0) {
                da[a] += gs[i] * xs[i];
                daScale[a] += Math.abs(gs[i] * xs[i]);
            }
        }
        INDArray[] grads = Nd4j.exec(new PReluBp(input, alpha, dLdO, null, null, sharedAxes));
        assertEquals(2, grads.length, label + " gradients");
        assertValues(label + " dL/dx", input.dataType(), shape, dx, null, grads[0]);
        // dL/dalpha sums in float (double when an operand is double): the summation error grows with the summed
        // magnitudes, bounded here by 16 roundings of their total
        DataType sumType = input.dataType() == DataType.DOUBLE || alpha.dataType() == DataType.DOUBLE
                ? DataType.DOUBLE : DataType.FLOAT;
        double[] scale = new double[as.length];
        for (int j = 0; j < as.length; j++)
            scale[j] = Math.max(Math.abs(da[j]),
                    16 * daScale[j] * toleranceOf(sumType) / toleranceOf(alpha.dataType()));
        assertValues(label + " dL/dalpha", alpha.dataType(), alpha.shape(), da, scale, grads[1]);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void preluBpForLongInputsAndMixedTypes(Nd4jBackend backend) {
        for (DataType[] pair : TYPE_PAIRS) {
            String types = Arrays.toString(pair);
            // 128 inputs per alpha element: prelu_bp must accept more than 64
            INDArray input = randomWithZeros(pair[0], 41, 128, 4);
            checkPreluBp(types + " [128,4]", input, random(pair[1], 42, -1, 1, 4),
                    random(pair[0], 43, -1, 1, 128, 4));
            // shared spatial axes, alpha [C] reshaped to [C,1,1]
            INDArray image = randomWithZeros(pair[0], 44, 2, 3, 4, 5);
            checkPreluBp(types + " sharedAxes [2,3]", image, random(pair[1], 45, -1, 1, 3),
                    random(pair[0], 46, -1, 1, 2, 3, 4, 5), 2, 3);
        }
    }
}
