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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Matmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * fp8_matmul's A and B keep their storage types, and every numeric or bool storage type converts into
 * the accumulator, the aggregate type of the output, before the product: the FP8 types E4M3 and E5M2,
 * the floating types, the signed and unsigned integers of every width, and bool. Integer and bool
 * operands run through the same scaled GEMM as the floating ones.
 *
 * <p>The operands hold small integers, the scales are powers of two and a bias is a multiple of a
 * quarter, so every intermediate is exact in the accumulator and the output equals a DOUBLE
 * reference of the stored operand values, cast to the output type, bit for bit. That holds through
 * transposed operands, F-ordered and strided operands, F-ordered outputs, per-tensor and per-axis
 * scales and a bias, for each output type. The output takes the requested type, else the type of
 * scaleA.
 */
@NativeTag
public class Fp8MatmulOperandTypesTest extends BaseNd4jTestWithBackends {

    /** A is [M, K], B is [K, N], the output is [M, N]; each differs so a transposed axis cannot pass for another. */
    private static final int M = 3;
    private static final int K = 5;
    private static final int N = 4;

    private static final DataType[] OPERAND_TYPES = {
            DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64,
            DataType.BOOL, DataType.FLOAT8, DataType.FLOAT8_E5M2,
            DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};

    private static final DataType[] OUTPUT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    /** How an operand or the output sits in memory. */
    enum Layout { C, F, STRIDED }

    public static Stream<Arguments> operandTypes() {
        return configs().flatMap(backend -> Arrays.stream(OPERAND_TYPES)
                .map(type -> Arguments.of(backend.get()[0], type)));
    }

    public static Stream<Arguments> operandTypePairs() {
        return configs().flatMap(backend -> Arrays.stream(OPERAND_TYPES)
                .flatMap(a -> Arrays.stream(OPERAND_TYPES).map(b -> Arguments.of(backend.get()[0], a, b))));
    }

    /** Every pair of operand storage types, in either position, into FLOAT and DOUBLE outputs. */
    @ParameterizedTest
    @MethodSource("operandTypePairs")
    public void everyPairOfOperandTypes(Nd4jBackend backend, DataType aType, DataType bType) {
        for (DataType outType : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
            check(aType, bType, outType, false, false, Layout.C, Layout.C, Layout.C, false, false);
    }

    /** Each output type: HALF and BFLOAT16 accumulate in FLOAT and convert once into the output. */
    @ParameterizedTest
    @MethodSource("operandTypes")
    public void everyOutputType(Nd4jBackend backend, DataType operandType) {
        for (DataType outType : OUTPUT_TYPES)
            check(operandType, operandType, outType, false, false, Layout.C, Layout.C, Layout.C, true, false);
    }

    /** Transposes, operand layouts, per-tensor and per-axis scales, and a bias, with one operand storage type. */
    @ParameterizedTest
    @MethodSource("operandTypes")
    public void transposesLayoutsScalesAndBias(Nd4jBackend backend, DataType operandType) {
        for (boolean transposeA : new boolean[]{false, true})
            for (boolean transposeB : new boolean[]{false, true})
                for (Layout aLayout : Layout.values())
                    for (Layout bLayout : Layout.values())
                        for (boolean perAxisScales : new boolean[]{false, true})
                            for (boolean withBias : new boolean[]{false, true})
                                check(operandType, operandType, DataType.FLOAT, transposeA, transposeB, aLayout,
                                        bLayout, Layout.C, perAxisScales, withBias);
    }

    /** An F-ordered output receives the product as a C-ordered one does. */
    @ParameterizedTest
    @MethodSource("operandTypes")
    public void fOrderedOutput(Nd4jBackend backend, DataType operandType) {
        for (DataType outType : OUTPUT_TYPES)
            check(operandType, operandType, outType, false, true, Layout.C, Layout.F, Layout.F, true, false);
    }

    /** Without an output array the output takes the type of scaleA; the result is the same either way. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void outputTypeIsTheTypeOfScaleAWithoutAnOutputArray(Nd4jBackend backend) {
        double[][] aValues = values(DataType.INT32, M, K, 1);
        double[][] bValues = values(DataType.INT8, K, N, 2);
        INDArray a = operand(DataType.INT32, aValues, Layout.C);
        INDArray b = operand(DataType.INT8, bValues, Layout.C);
        double[][] expected = reference(aValues, bValues, false, false, new double[]{0.5}, new double[]{2.0}, null);
        for (DataType scaleType : OUTPUT_TYPES) {
            INDArray[] results = Nd4j.exec(
                    new Fp8Matmul(a, b, Nd4j.scalar(scaleType, 0.5), Nd4j.scalar(scaleType, 2.0)));
            assertOutput("no output array, scales " + scaleType, scaleType, expected, results[0]);
        }
    }

    /**
     * One fp8_matmul call against the DOUBLE reference of the stored operands, bit for bit once the
     * reference is cast to the output type. The call leaves both operands unchanged and overwrites
     * the whole output, which starts holding a sentinel.
     */
    private static void check(DataType aType, DataType bType, DataType outType, boolean transposeA,
                              boolean transposeB, Layout aLayout, Layout bLayout, Layout outLayout,
                              boolean perAxisScales, boolean withBias) {
        String label = aType + " x " + bType + " -> " + outType + " (" + outLayout + ")"
                + ", transposeA=" + transposeA + " transposeB=" + transposeB
                + ", A " + aLayout + " B " + bLayout
                + (perAxisScales ? ", per-axis scales" : ", per-tensor scales") + (withBias ? ", bias" : "");
        // A is [M, K] ([K, M] transposed) and B is [K, N] ([N, K] transposed).
        double[][] aValues = values(aType, transposeA ? K : M, transposeA ? M : K, 1);
        double[][] bValues = values(bType, transposeB ? N : K, transposeB ? K : N, 2);
        INDArray a = operand(aType, aValues, aLayout);
        INDArray b = operand(bType, bValues, bLayout);
        assertMatrix(label + ": A as stored", aValues, a);
        assertMatrix(label + ": B as stored", bValues, b);

        double[] scaleA = perAxisScales ? scales(M, 0) : new double[]{0.5};
        double[] scaleB = perAxisScales ? scales(N, 1) : new double[]{0.25};
        double[] bias = withBias ? biasValues(N) : null;
        INDArray output = output(outType, outLayout);

        Nd4j.exec(new Fp8Matmul(a, b, scale(scaleA), scale(scaleB), bias == null ? null : scale(bias), output,
                transposeA, transposeB));

        assertOutput(label, outType, reference(aValues, bValues, transposeA, transposeB, scaleA, scaleB, bias),
                output);
        assertMatrix(label + ": A after the call", aValues, a);
        assertMatrix(label + ": B after the call", bValues, b);
    }

    /** The [M, N] DOUBLE product of op(A) and op(B), scaled along its rows and columns, plus the bias. */
    private static double[][] reference(double[][] a, double[][] b, boolean transposeA, boolean transposeB,
                                        double[] scaleA, double[] scaleB, double[] bias) {
        double[][] result = new double[M][N];
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double sum = 0;
                for (int k = 0; k < K; k++)
                    sum += (transposeA ? a[k][m] : a[m][k]) * (transposeB ? b[n][k] : b[k][n]);
                double scaled = sum * scaleA[scaleA.length == 1 ? 0 : m] * scaleB[scaleB.length == 1 ? 0 : n];
                result[m][n] = bias == null ? scaled : scaled + bias[n];
            }
        return result;
    }

    /**
     * Small integers a storage type holds exactly: bool 0 or 1, unsigned 0 to 3, anything else -3 to 3.
     * Every sum of K products stays below 64, so it is exact in FLOAT and in the narrower output types
     * once scaled by a power of two.
     */
    private static double[][] values(DataType type, int rows, int cols, int seed) {
        double[][] values = new double[rows][cols];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++) {
                int h = Math.floorMod(r * 7 + c * 3 + seed, 7);
                values[r][c] = type == DataType.BOOL ? h % 2 : type.isUnsigned() ? h % 4 : h - 3;
            }
        return values;
    }

    /** Powers of two from a quarter to two, one per position. */
    private static double[] scales(int length, int seed) {
        double[] scales = new double[length];
        for (int i = 0; i < length; i++) scales[i] = Math.scalb(1.0, Math.floorMod(i + seed, 4) - 2);
        return scales;
    }

    /** Multiples of a quarter from -0.5 to 0.5. */
    private static double[] biasValues(int length) {
        double[] bias = new double[length];
        for (int i = 0; i < length; i++) bias[i] = (i % 5 - 2) * 0.25;
        return bias;
    }

    /** A FLOAT scale or bias: a scalar for one value, else a vector. */
    private static INDArray scale(double[] values) {
        if (values.length == 1) return Nd4j.scalar(DataType.FLOAT, values[0]);
        return Nd4j.createFromArray(values).castTo(DataType.FLOAT);
    }

    /** The [M, N] output, holding a sentinel the call must overwrite. */
    private static INDArray output(DataType type, Layout layout) {
        INDArray output = Nd4j.valueArrayOf(new long[]{M, N}, 7.0, type);
        return layout == Layout.F ? output.dup('f') : output;
    }

    /** A matrix of type holding values, laid out as layout (C, F, or a non-contiguous view). */
    private static INDArray operand(DataType type, double[][] values, Layout layout) {
        INDArray dense = Nd4j.createFromArray(values).castTo(type);
        switch (layout) {
            case C:
                return dense;
            case F:
                INDArray ordered = dense.dup('f');
                assertEquals('f', ordered.ordering(), "F-ordered " + type + " operand");
                return ordered;
            default:
                int rows = values.length;
                int cols = values[0].length;
                // Every other column of a wider array, below two unused rows.
                INDArray wide = Nd4j.create(type, rows + 3, 2 * cols + 1);
                INDArray view = wide.get(NDArrayIndex.interval(2, rows + 2), NDArrayIndex.interval(1, 2, 2 * cols + 1));
                view.assign(dense);
                assertTrue(view.isView(), "strided " + type + " operand");
                return view;
        }
    }

    private static void assertMatrix(String label, double[][] expected, INDArray actual) {
        double[][] values = actual.castTo(DataType.DOUBLE).toDoubleMatrix();
        for (int r = 0; r < expected.length; r++)
            assertArrayEquals(expected[r], values[r], 0.0, label + ": row " + r);
    }

    /** The output's type and shape, and every element equal to expected cast to the output type. */
    private static void assertOutput(String label, DataType outType, double[][] expected, INDArray actual) {
        assertEquals(outType, actual.dataType(), label + ": output type");
        assertArrayEquals(new long[]{M, N}, actual.shape(), label + ": output shape");
        double[][] rounded = Nd4j.createFromArray(expected).castTo(outType).castTo(DataType.DOUBLE).toDoubleMatrix();
        double[][] values = actual.castTo(DataType.DOUBLE).toDoubleMatrix();
        for (int m = 0; m < M; m++)
            assertArrayEquals(rounded[m], values[m], 0.0, label + ": output row " + m);
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
