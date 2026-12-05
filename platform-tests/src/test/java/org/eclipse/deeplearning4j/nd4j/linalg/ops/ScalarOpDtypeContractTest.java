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
import org.nd4j.linalg.api.ops.executioner.ScalarKernelOperands;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarDivision;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMultiplication;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarEquals;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarGreaterThan;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Scalar operand typing. Native's scalar wrappers ({@code LegacyScalarOp} / {@code LegacyScalarBoolOp},
 * {@code ScalarOperandTypes.h}) convert x, the scalar operand and (for a scalar op) z to a compute type that narrows
 * none of them: a scalar wider than the type holding x and z widens it, in its category (a DOUBLE scalar against
 * FLOAT x) or above it (a fractional value against an integer x); a scalar no wider than that type is exact in it.
 * An output of another type receives the result converted once. Native is the
 * only source of that rule (ADR-0203 §8), so these tests observe it through results. Java decides only how a
 * {@code Number} scalar is stored ({@link ScalarKernelOperands#scalarStorageType}). Every value here is exact in the
 * types involved, so the expectations are exact.
 */
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
@NativeTag
public class ScalarOpDtypeContractTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void computeTypeNarrowsNoOperand(Nd4jBackend backend) {
        // Each row runs with an explicitly typed scalar array, so the native wrapper alone types the operands. The
        // values are chosen so that computing in any narrower type changes the result.

        // A fractional DOUBLE scalar against INT x and z computes in DOUBLE: 7 * 1.5 = 10.5, stored as 10 (INT: 7).
        INDArray intZ = Nd4j.create(DataType.INT, 2);
        Nd4j.getExecutioner().exec(new ScalarMultiplication(Nd4j.createFromArray(7, -7),
                scalarOf(DataType.DOUBLE, 1.5), intZ, 0));
        assertArrayEquals(new int[]{10, -10}, intZ.toIntVector());

        // A wider scalar of x's category widens the compute type: 1 + (2^-24 + 2^-50) computes in DOUBLE, and a sum
        // above the midpoint 1 + 2^-25 rounds up. Narrowed to FLOAT the scalar becomes 2^-24, the tie, and rounds down
        // to 1 (computed in DOUBLE it would round up to 1 + ulp).
        assertArrayEquals(new double[]{1 + 0x1p-23},
                add(Nd4j.createFromArray(1f), scalarOf(DataType.DOUBLE, 0x1p-24 + 0x1p-50), DataType.FLOAT), 0.0);
        // A scalar no wider than the type holding x and z leaves it: 1 + 2^-30 is exact in DOUBLE (FLOAT: 1).
        assertArrayEquals(new double[]{1 + 0x1p-30},
                add(Nd4j.createFromArray(1f), scalarOf(DataType.FLOAT, 0x1p-30), DataType.DOUBLE), 0.0);
        // BFLOAT16 x and a HALF output meet in FLOAT: 1 + 2^-9 (BFLOAT16: 1), exact in HALF.
        assertArrayEquals(new double[]{1 + 0x1p-9},
                add(Nd4j.createFromArray(1f).castTo(DataType.BFLOAT16), scalarOf(DataType.HALF, 0x1p-9),
                        DataType.HALF), 0.0);
        // FLOAT8 x and a FLOAT8_E5M2 output meet in HALF and round once: 1.125 + 2^-5 = 1.15625 -> 1.25 in E5M2
        // (rounding through FLOAT8 first gives 1.125, then the E5M2 tie gives 1.0).
        assertArrayEquals(new double[]{1.25},
                add(Nd4j.createFromArray(1.125f).castTo(DataType.FLOAT8), scalarOf(DataType.FLOAT8, 0x1p-5),
                        DataType.FLOAT8_E5M2), 0.0);
        // SHORT x and a HALF output meet in FLOAT: 2049 + 0.5 -> 2050 in HALF (HALF first: 2048 + 0.5 -> 2048).
        assertArrayEquals(new double[]{2050},
                add(Nd4j.createFromArray((short) 2049), scalarOf(DataType.HALF, 0.5), DataType.HALF), 0.0);
        // LONG x and a FLOAT output meet in DOUBLE: 2^25 + 1 + 1.5 -> 2^25 + 4 in FLOAT (FLOAT first: 2^25).
        assertArrayEquals(new double[]{0x1p25 + 4},
                add(Nd4j.createFromArray(0x2000001L), scalarOf(DataType.FLOAT, 1.5), DataType.FLOAT), 0.0);

        // UBYTE x and a BYTE output meet in SHORT: 200 / 2 = 100 (BYTE: -56 / 2 = -28).
        INDArray byteZ = Nd4j.create(DataType.BYTE, 1);
        Nd4j.getExecutioner().exec(new ScalarDivision(Nd4j.createFromArray(200).castTo(DataType.UBYTE),
                scalarOf(DataType.BYTE, 2), byteZ, 0));
        assertArrayEquals(new int[]{100}, byteZ.toIntVector());
        // UINT32 x and an INT output meet in LONG: 4e9 / 2 = 2e9 (INT: -294967296 / 2).
        INDArray uintZ = Nd4j.create(DataType.INT, 1);
        Nd4j.getExecutioner().exec(new ScalarDivision(Nd4j.createFromArray(4_000_000_000L).castTo(DataType.UINT32),
                scalarOf(DataType.INT, 2), uintZ, 0));
        assertArrayEquals(new long[]{2_000_000_000L}, uintZ.toLongVector());

        // A comparison with a fractional DOUBLE scalar compares in DOUBLE: no INT element equals 0.5 (INT: 0 does).
        INDArray equal = Nd4j.create(DataType.BOOL, 3);
        ScalarEquals eq = new ScalarEquals(Nd4j.createFromArray(0, 1, 2), equal, 0);
        eq.setY(scalarOf(DataType.DOUBLE, 0.5));
        Nd4j.getExecutioner().exec(eq);
        assertArrayEquals(new boolean[]{false, false, false}, toBooleans(equal));

        // A wider integer scalar of x's category widens the comparison: 2^32 + 1 is 1 narrowed to INT.
        INDArray wideEqual = Nd4j.create(DataType.BOOL, 2);
        ScalarEquals wideEq = new ScalarEquals(Nd4j.createFromArray(1, 2), wideEqual, 0);
        wideEq.setY(scalarOf(DataType.LONG, 0x1p32 + 1));
        Nd4j.getExecutioner().exec(wideEq);
        assertArrayEquals(new boolean[]{false, false}, toBooleans(wideEqual));

        // A wider integer scalar widens a comparison with INT x into an INT output: 2^31 narrowed to INT is INT_MIN,
        // which x's first element holds (narrowed: {true, false}).
        INDArray intEqZ = Nd4j.create(DataType.BOOL, 2);
        ScalarEquals intEq = new ScalarEquals(Nd4j.createFromArray(Integer.MIN_VALUE, 7), intEqZ, 0);
        intEq.setY(scalarOf(DataType.LONG, 0x1p31));
        Nd4j.getExecutioner().exec(intEq);
        assertArrayEquals(new boolean[]{false, false}, toBooleans(intEqZ));

        // UINT32 x and an INT scalar meet in LONG: -294967296 and -294967295 are 4000000000 and 4000000001 as
        // UINT32, so neither equals the scalar (narrowed to INT, the first does: {true, false}).
        INDArray uintEqZ = Nd4j.create(DataType.BOOL, 2);
        ScalarEquals uintEq = new ScalarEquals(Nd4j.createFromArray(-294967296, -294967295)
                .castTo(DataType.UINT32), uintEqZ, 0);
        uintEq.setY(scalarOf(DataType.INT, -294967296));
        Nd4j.getExecutioner().exec(uintEq);
        assertArrayEquals(new boolean[]{false, false}, toBooleans(uintEqZ));
    }

    /** x + scalar into an output of {@code outputType}, read back as doubles. */
    private static double[] add(INDArray x, INDArray scalar, DataType outputType) {
        INDArray z = Nd4j.create(outputType, x.shape());
        Nd4j.getExecutioner().exec(new ScalarAdd(x, scalar, z, 0));
        return z.castTo(DataType.DOUBLE).toDoubleVector();
    }

    /** A rank-0 scalar operand of {@code type} holding {@code value} (exact in that type). */
    private static INDArray scalarOf(DataType type, double value) {
        return Nd4j.scalar(value).castTo(type);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void scalarStorageTypeReadsTheValue(Nd4jBackend backend) {
        // A value an integer x holds is an operand of x's type; a fraction keeps a floating type.
        assertEquals(DataType.INT, ScalarKernelOperands.scalarStorageType(DataType.INT, null, 2.0));
        assertEquals(DataType.DOUBLE, ScalarKernelOperands.scalarStorageType(DataType.INT, null, 0.5));
        assertEquals(DataType.DOUBLE, ScalarKernelOperands.scalarStorageType(DataType.FLOAT, DataType.DOUBLE, 1e-10));
        assertEquals(DataType.FLOAT, ScalarKernelOperands.scalarStorageType(DataType.FLOAT, null, 1e-10));
        // The rule reads the value, never the boxed type: the DSP/tArg route sees only a double.
        assertEquals(DataType.INT, ScalarKernelOperands.scalarStorageType(DataType.INT, null, 2));
        assertEquals(DataType.BOOL, ScalarKernelOperands.scalarStorageType(DataType.BOOL, null, 1));
        // A whole value x's type does not hold widens to DOUBLE, never narrowed into x's type.
        assertEquals(DataType.DOUBLE, ScalarKernelOperands.scalarStorageType(DataType.BOOL, null, 2));
        assertEquals(DataType.DOUBLE, ScalarKernelOperands.scalarStorageType(DataType.BYTE, null, 300));
        assertEquals(DataType.DOUBLE, ScalarKernelOperands.scalarStorageType(DataType.UINT32, null, -1L));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void fractionalScalarAgainstIntegerArrayKeepsItsFraction(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(1, 2, 3, -4);

        INDArray sum = x.add(0.5);
        assertEquals(DataType.DOUBLE, sum.dataType());
        assertArrayEquals(new double[]{1.5, 2.5, 3.5, -3.5}, sum.toDoubleVector(), 0.0);

        INDArray product = x.mul(1.5);
        assertEquals(DataType.DOUBLE, product.dataType());
        assertArrayEquals(new double[]{1.5, 3.0, 4.5, -6.0}, product.toDoubleVector(), 0.0);

        INDArray quotient = x.div(2.0);
        assertEquals(DataType.DOUBLE, quotient.dataType());
        assertArrayEquals(new double[]{0.5, 1.0, 1.5, -2.0}, quotient.toDoubleVector(), 0.0);

        assertArrayEquals(new int[]{1, 2, 3, -4}, x.toIntVector());
    }

    /** An in-place op on an integer array computes with the fraction and stores like a Java compound assignment. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void inPlaceIntegerOpTruncatesTheWidenedResult(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(1, 2, 3, -3);
        INDArray result = x.muli(1.5);
        assertSame(x, result);
        assertEquals(DataType.INT, x.dataType());
        assertArrayEquals(new int[]{1, 3, 4, -4}, x.toIntVector());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void widerOutputReceivesTheUnroundedResult(Nd4jBackend backend) {
        float[] values = {1f, 0x1p-20f, 3f, -0.75f};
        INDArray x = Nd4j.createFromArray(values);
        INDArray z = Nd4j.create(DataType.DOUBLE, values.length);
        Nd4j.getExecutioner().exec(new ScalarAdd(x, null, z, 1e-10));
        double[] expected = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            expected[i] = values[i] + 1e-10;
        }
        assertArrayEquals(expected, z.toDoubleVector(), 0.0);
    }

    /** A narrower output rounds once: computed in FLOAT, 1 + 3*2^-26 and 3*2^-26 would each round down to 1. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void narrowerOutputRoundsOnce(Nd4jBackend backend) {
        double small = 3 * 0x1p-26;
        INDArray x = Nd4j.createFromArray(1 + small, -(1 + small));
        INDArray z = Nd4j.create(DataType.FLOAT, 2);
        Nd4j.getExecutioner().exec(new ScalarAdd(x, null, z, small));
        assertArrayEquals(new float[]{1f + Math.ulp(1f), -1f}, z.toFloatVector(), 0f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sameTypeInPlaceOpIsUnchanged(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(1f, 2f, -3f);
        INDArray result = x.addi(2.0);
        assertSame(x, result);
        assertEquals(DataType.FLOAT, x.dataType());
        assertArrayEquals(new float[]{3f, 4f, -1f}, x.toFloatVector(), 0f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void comparisonKeepsTheFractionalValue(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(0, 1, 2);
        assertArrayEquals(new boolean[]{false, false, false}, toBooleans(x.eq(0.5)));
        assertArrayEquals(new boolean[]{false, true, true}, toBooleans(x.gt(0.5)));
        assertArrayEquals(new boolean[]{false, true, false}, toBooleans(x.eq(1.0)));
    }

    /** Scalars along dimensions: one scalar per row, with an output wider than x. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void scalarsAlongDimensionWithWiderOutput(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(new int[][]{{1, 2, 3}, {4, 5, 6}});
        INDArray scalars = Nd4j.createFromArray(10, 20);
        INDArray z = Nd4j.create(DataType.DOUBLE, 2, 3);
        ScalarAdd op = new ScalarAdd(x, scalars, z, 0);
        op.setDimension(1);
        Nd4j.getExecutioner().exec(op);
        assertArrayEquals(new double[]{11, 12, 13, 24, 25, 26}, z.reshape(6).toDoubleVector(), 0.0);
        assertArrayEquals(new int[]{1, 2, 3, 4, 5, 6}, x.reshape(6).toIntVector());
    }

    /** TAD r is the r-th position of the remaining dimensions in C order: here (i, k) of [2, 3, 4] along 1. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void scalarsAlongInnerDimensionFollowRemainingDimensionsInCOrder(Nd4jBackend backend) {
        INDArray x = Nd4j.arange(24).castTo(DataType.FLOAT).reshape(2, 3, 4);
        INDArray scalars = Nd4j.arange(8).castTo(DataType.FLOAT).muli(100).reshape(2, 4);
        assertArrayEquals(expectedAlongMiddleDimension(), addAlongDimension(x, scalars, 1), 0f);
    }

    /** The kernel reads dense C-order scalars; a strided or F-order scalars operand is read in its logical order. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void nonDenseScalarsAlongDimension(Nd4jBackend backend) {
        INDArray rows = Nd4j.createFromArray(new float[][]{{1, 2, 3}, {4, 5, 6}});
        INDArray matrix = Nd4j.createFromArray(new float[][]{{10, -1}, {20, -1}});
        INDArray column = matrix.getColumn(0);
        assertArrayEquals(new float[]{11, 12, 13, 24, 25, 26}, addAlongDimension(rows, column, 1), 0f);
        assertArrayEquals(new float[]{10, -1, 20, -1}, matrix.reshape(4).toFloatVector(), 0f);

        INDArray x = Nd4j.arange(24).castTo(DataType.FLOAT).reshape(2, 3, 4);
        INDArray fOrder = Nd4j.arange(8).castTo(DataType.FLOAT).muli(100).reshape(2, 4).dup('f');
        assertEquals('f', fOrder.ordering());
        assertArrayEquals(expectedAlongMiddleDimension(), addAlongDimension(x, fOrder, 1), 0f);
    }

    /** z's TADs follow z's own layout: an F-order z and a strided view z both receive the C-order result. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void outputLayoutDiffersFromInputAlongDimension(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(new float[][]{{1, 2, 3}, {4, 5, 6}});
        INDArray scalars = Nd4j.createFromArray(10f, 20f);
        float[] expected = {11, 12, 13, 24, 25, 26};

        INDArray fOrder = Nd4j.create(DataType.FLOAT, new long[]{2, 3}, 'f');
        ScalarAdd intoF = new ScalarAdd(x, scalars, fOrder, 0);
        intoF.setDimension(1);
        Nd4j.getExecutioner().exec(intoF);
        assertArrayEquals(expected, fOrder.dup('c').reshape(6).toFloatVector(), 0f);

        INDArray backing = Nd4j.zeros(DataType.FLOAT, 2, 5);
        INDArray view = backing.get(NDArrayIndex.all(), NDArrayIndex.interval(1, 4));
        ScalarAdd intoView = new ScalarAdd(x, scalars, view, 0);
        intoView.setDimension(1);
        Nd4j.getExecutioner().exec(intoView);
        assertArrayEquals(new float[]{0, 11, 12, 13, 0, 0, 24, 25, 26, 0}, backing.reshape(10).toFloatVector(), 0f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void comparisonAlongDimension(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(new int[][]{{1, 5, 3}, {4, 2, 6}});
        INDArray z = Nd4j.create(DataType.BOOL, 2, 3);
        ScalarGreaterThan op = new ScalarGreaterThan(x, z, 0);
        op.setY(Nd4j.createFromArray(2, 4));
        op.setDimension(1);
        Nd4j.getExecutioner().exec(op);
        assertArrayEquals(new boolean[]{false, true, true, false, false, true}, toBooleans(z.reshape(6)));
    }

    /** One scalar per TAD: any other count is rejected rather than read past the scalars. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void wrongScalarCountAlongDimensionFails(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(new float[][]{{1, 2, 3}, {4, 5, 6}});
        INDArray z = Nd4j.create(DataType.FLOAT, 2, 3);
        ScalarAdd op = new ScalarAdd(x, Nd4j.createFromArray(10f, 20f, 30f), z, 0);
        op.setDimension(1);
        assertThrows(RuntimeException.class, () -> Nd4j.getExecutioner().exec(op));
    }

    private static float[] addAlongDimension(INDArray x, INDArray scalars, long... dimension) {
        INDArray z = Nd4j.create(x.dataType(), x.shape());
        ScalarAdd op = new ScalarAdd(x, scalars, z, 0);
        op.setDimension(dimension);
        Nd4j.getExecutioner().exec(op);
        return z.reshape(z.length()).toFloatVector();
    }

    /** x = arange(24) as [2, 3, 4] plus 100 * (i * 4 + k), the C-order index over dimensions 0 and 2. */
    private static float[] expectedAlongMiddleDimension() {
        float[] expected = new float[24];
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 4; k++) {
                    int index = (i * 3 + j) * 4 + k;
                    expected[index] = index + 100 * (i * 4 + k);
                }
            }
        }
        return expected;
    }

    /** A graph op on an integer variable declares x's type; its fractional value still takes part. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void graphScalarOpOnIntegerVariable(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("in", DataType.INT, 4);
        SDVariable scaled = new ScalarMultiplication(sd, in, 1.5).outputVariable();
        assertEquals(DataType.INT, scaled.dataType());
        SDVariable equal = in.eq(0.5);

        Map<String, INDArray> placeholders = Collections.singletonMap("in", Nd4j.createFromArray(1, 2, 3, -3));
        Map<String, INDArray> out = sd.output(placeholders, scaled.name(), equal.name());
        assertEquals(DataType.INT, out.get(scaled.name()).dataType());
        assertArrayEquals(new int[]{1, 3, 4, -4}, out.get(scaled.name()).toIntVector());
        assertArrayEquals(new boolean[]{false, false, false, false}, toBooleans(out.get(equal.name())));
    }

    private static boolean[] toBooleans(INDArray array) {
        int[] values = array.castTo(DataType.INT).toIntVector();
        boolean[] result = new boolean[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = values[i] != 0;
        }
        return result;
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
