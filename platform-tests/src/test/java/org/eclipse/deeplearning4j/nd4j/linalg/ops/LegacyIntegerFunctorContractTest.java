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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseScalarOp;
import org.nd4j.linalg.api.ops.impl.indexaccum.IndexAbsoluteMax;
import org.nd4j.linalg.api.ops.impl.indexaccum.IndexAbsoluteMin;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgAmax;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgAmin;
import org.nd4j.linalg.api.ops.impl.reduce.same.AMax;
import org.nd4j.linalg.api.ops.impl.reduce.same.AMin;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndSet;
import org.nd4j.linalg.api.ops.impl.transforms.same.IdentityBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.conditions.Condition;
import org.nd4j.linalg.indexing.conditions.Conditions;

import java.util.Arrays;
import java.util.List;
import java.util.function.LongBinaryOperator;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Legacy functors over integer and bool storage, at the points where the storage type's own
 * arithmetic differs from the float form the functor was written for.
 * <ul>
 * <li>LogX divides two truncated logarithms. The divisor is 0 for base 2 (trunc(ln 2)), for base 1
 * and for every bool; the quotient is sd_quotient's x / 0 = 0, not an integer division by zero.</li>
 * <li>LogicalAnd / LogicalOr / LogicalXor / LogicalNot read a 64-bit operand whole: 2^31 and 2^32
 * are not cut to their low 32 bits.</li>
 * <li>Epsilon measures an integer distance as an unsigned magnitude, so 127 and -1 as INT8 are
 * 128 apart, not within every tolerance.</li>
 * <li>identity_bp returns dL/dz in dL/dz's type whatever x's type is, and leaves x alone.</li>
 * <li>argamax / argamin and IndexAbsoluteMax / IndexAbsoluteMin order magnitudes, and the magnitude
 * of a signed type's minimum is the largest there is, not the smallest.</li>
 * <li>CompareAndSet's "within eps" and absolute conditions are exact at integer storage (every
 * condition functor and mode: ConditionModeFunctorContractTest).</li>
 * <li>AMax / AMin reductions order |MIN| as the largest magnitude at every signed width.</li>
 * <li>Xlog1py over bool: true is not -1, so log1p(true) is ln 2, not the pole.</li>
 * </ul>
 */
@NativeTag
public class LegacyIntegerFunctorContractTest extends BaseNd4jTestWithBackends {

    private static final int LOG_X = 38;
    private static final int LOGICAL_OR = 27;
    private static final int LOGICAL_XOR = 28;
    private static final int LOGICAL_NOT = 29;
    private static final int LOGICAL_AND = 30;
    private static final int XLOGY = 51;
    private static final int XLOG1PY = 52;

    private static final DataType[] INTEGER_TYPES = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64};

    /** A legacy SCALAR tuple by number: the Logical functors have no op class of their own. */
    private static final class LegacyScalar extends BaseScalarOp {
        private final int number;

        LegacyScalar(INDArray x, double scalar, int number) {
            super(x, scalar);
            this.number = number;
            this.extraArgs = new Object[]{scalar};
        }

        @Override
        public int opNum() {
            return number;
        }

        @Override
        public String opName() {
            return "legacy_scalar_" + number;
        }

        @Override
        public String onnxName() {
            return opName();
        }

        @Override
        public String tensorflowName() {
            return opName();
        }

        @Override
        public List<SDVariable> doDiff(List<SDVariable> gradients) {
            throw new UnsupportedOperationException();
        }
    }

    public static Stream<Arguments> integerTypes() {
        return configs().flatMap(backend -> Arrays.stream(INTEGER_TYPES)
                .map(type -> Arguments.of(backend.get()[0], type)));
    }

    public static Stream<Arguments> signedTypes() {
        return configs().flatMap(backend -> Stream.of(DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG)
                .map(type -> Arguments.of(backend.get()[0], type)));
    }

    public static Stream<Arguments> wideTypes() {
        return configs().flatMap(backend -> Stream.of(DataType.LONG, DataType.UINT64)
                .map(type -> Arguments.of(backend.get()[0], type)));
    }

    private static INDArray scalarOp(INDArray x, double scalar, int number) {
        return Nd4j.getExecutioner().exec(new LegacyScalar(x.dup(), scalar, number));
    }

    /** trunc(ln x) / trunc(ln base) with x / 0 = 0: base 2 and base 1 give 0, base 3 divides by 1. */
    @ParameterizedTest
    @MethodSource("integerTypes")
    public void logXOverIntegerStorage(Nd4jBackend backend, DataType type) {
        long[] x = {1, 2, 5, 9, 27, 100};
        INDArray in = Nd4j.createFromArray(x).castTo(type);
        assertArrayEquals(new long[]{0, 0, 0, 0, 0, 0}, scalarOp(in, 2.0, LOG_X).toLongVector(),
                "LogX " + type + " base 2: the divisor trunc(ln 2) is 0");
        assertArrayEquals(new long[]{0, 0, 0, 0, 0, 0}, scalarOp(in, 1.0, LOG_X).toLongVector(),
                "LogX " + type + " base 1: the divisor ln 1 is 0");
        // trunc(ln x) for the values above is 0, 0, 1, 2, 3, 4 and trunc(ln 3) is 1.
        assertArrayEquals(new long[]{0, 0, 1, 2, 3, 4}, scalarOp(in, 3.0, LOG_X).toLongVector(),
                "LogX " + type + " base 3");
        assertEquals(type, scalarOp(in, 2.0, LOG_X).dataType());
    }

    /** A bool logarithm is always false, so every bool LogX is 0 / 0 = false. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void logXOverBoolStorage(Nd4jBackend backend) {
        INDArray in = Nd4j.createFromArray(true, false, true);
        for (double base : new double[]{0.0, 1.0}) {
            INDArray out = scalarOp(in, base, LOG_X);
            assertEquals(DataType.BOOL, out.dataType());
            assertArrayEquals(new long[]{0, 0, 0}, out.castTo(DataType.LONG).toLongVector(), "LogX BOOL base " + base);
        }
    }

    /**
     * The logarithm of an integer 0 is log(SD_EPSILON) = -11.51, truncated to -11, the policy every
     * float form applies, not -inf saturated to the type's minimum: the zero-to-epsilon substitution
     * runs in floating point, where an integer type would turn SD_EPSILON back into 0. LogX(0, 3) is
     * -11 / trunc(ln 3) = -11; Xlog1py(2, -1) reaches the pole log1p(-1) = log(0), so 2 * -11 = -22;
     * Xlogy(4, 0) is 4 * -11 = -44. Signed storage holds every one of these.
     */
    @ParameterizedTest
    @MethodSource("signedTypes")
    public void logAtZeroTakesEpsilonOverSignedStorage(Nd4jBackend backend, DataType type) {
        INDArray zero = Nd4j.createFromArray(0L, 0L).castTo(type);
        assertArrayEquals(new long[]{-11, -11}, scalarOp(zero, 3.0, LOG_X).toLongVector(),
                "LogX " + type + " of 0, base 3");
        INDArray two = Nd4j.createFromArray(2L, 2L).castTo(type);
        assertArrayEquals(new long[]{-22, -22}, scalarOp(two, -1.0, XLOG1PY).toLongVector(),
                "Xlog1py " + type + " (2, -1): the pole is log(0)");
        INDArray four = Nd4j.createFromArray(4L, 4L).castTo(type);
        assertArrayEquals(new long[]{-44, -44}, scalarOp(four, 0.0, XLOGY).toLongVector(),
                "Xlogy " + type + " (4, 0)");
    }

    /** Operands at and above 2^31 keep every bit; LogicalNot tests the whole value against zero. */
    @ParameterizedTest
    @MethodSource("wideTypes")
    public void logicalOpsKeepSixtyFourBits(Nd4jBackend backend, DataType type) {
        long[] x = {0L, 1L, 1L << 31, 1L << 32, (1L << 32) + 1, 3L << 31, 1L << 62};
        INDArray in = Nd4j.createFromArray(x).castTo(type);
        for (long scalar : new long[]{1L, 1L << 31, 1L << 32}) {
            String context = type + " scalar " + scalar;
            assertArrayEquals(expected(x, scalar, (a, b) -> a & b), scalarOp(in, scalar, LOGICAL_AND).toLongVector(),
                    "LogicalAnd " + context);
            assertArrayEquals(expected(x, scalar, (a, b) -> a | b), scalarOp(in, scalar, LOGICAL_OR).toLongVector(),
                    "LogicalOr " + context);
            assertArrayEquals(expected(x, scalar, (a, b) -> a ^ b), scalarOp(in, scalar, LOGICAL_XOR).toLongVector(),
                    "LogicalXor " + context);
            assertArrayEquals(expected(x, scalar, (a, b) -> a != 0 && b != 0 ? 0 : 1),
                    scalarOp(in, scalar, LOGICAL_NOT).toLongVector(), "LogicalNot " + context);
        }
    }

    /** The 32-bit and narrower forms are the bitwise op in the storage type, as before. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void logicalOpsOverNarrowerStorage(Nd4jBackend backend) {
        long[] x = {0, 1, 2, 3, 100, 127};
        for (DataType type : new DataType[]{DataType.BYTE, DataType.SHORT, DataType.INT, DataType.UBYTE,
                DataType.UINT16, DataType.UINT32}) {
            INDArray in = Nd4j.createFromArray(x).castTo(type);
            for (long scalar : new long[]{1, 6, 127}) {
                String context = type + " scalar " + scalar;
                assertArrayEquals(expected(x, scalar, (a, b) -> a & b),
                        scalarOp(in, scalar, LOGICAL_AND).toLongVector(), "LogicalAnd " + context);
                assertArrayEquals(expected(x, scalar, (a, b) -> a | b),
                        scalarOp(in, scalar, LOGICAL_OR).toLongVector(), "LogicalOr " + context);
                assertArrayEquals(expected(x, scalar, (a, b) -> a ^ b),
                        scalarOp(in, scalar, LOGICAL_XOR).toLongVector(), "LogicalXor " + context);
                assertArrayEquals(expected(x, scalar, (a, b) -> a != 0 && b != 0 ? 0 : 1),
                        scalarOp(in, scalar, LOGICAL_NOT).toLongVector(), "LogicalNot " + context);
            }
        }
    }

    /** Without a tolerance two integers are within epsilon only when equal, at the extremes too. */
    @ParameterizedTest
    @MethodSource("integerTypes")
    public void epsilonOverIntegerStorage(Nd4jBackend backend, DataType type) {
        boolean signed = type == DataType.BYTE || type == DataType.SHORT || type == DataType.INT
                || type == DataType.LONG;
        int bits = 8 * type.width();
        long max = signed ? (bits == 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1)
                : (bits == 64 ? Long.MAX_VALUE : (1L << bits) - 1);
        long min = signed ? (bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1))) : 0;
        long[] x = {max, min, 5, 5, min, 3, max, 0};
        long[] y = {signed ? -1 : 0, signed ? 0 : max, 5, 6, max, 5, max, 0};
        INDArray left = Nd4j.createFromArray(x).castTo(type);
        INDArray right = Nd4j.createFromArray(y).castTo(type);
        long[] equal = new long[x.length];
        for (int i = 0; i < x.length; i++) equal[i] = x[i] == y[i] ? 1 : 0;
        INDArray pairwise = left.eps(right);
        assertEquals(DataType.BOOL, pairwise.dataType());
        assertArrayEquals(equal, pairwise.castTo(DataType.LONG).toLongVector(), "pairwise Epsilon " + type);
        long scalar = y[0];
        long[] equalsScalar = new long[x.length];
        for (int i = 0; i < x.length; i++) equalsScalar[i] = x[i] == scalar ? 1 : 0;
        assertArrayEquals(equalsScalar, left.eps(scalar).castTo(DataType.LONG).toLongVector(),
                "scalar Epsilon " + type + " against " + scalar);
    }

    /** dL/dz comes back in its own type and x is not written, for every x type. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void identityBpReturnsTheGradient(Nd4jBackend backend) {
        double[] gradient = {0.25, -1.5, 3.0, 7.75};
        for (DataType xType : new DataType[]{DataType.BOOL, DataType.BYTE, DataType.INT, DataType.LONG,
                DataType.UINT32, DataType.HALF, DataType.FLOAT, DataType.DOUBLE}) {
            for (DataType gradientType : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
                INDArray x = Nd4j.createFromArray(1.0, 0.0, 2.0, 3.0).castTo(xType);
                INDArray before = x.dup();
                INDArray gradO = Nd4j.createFromArray(gradient).castTo(gradientType);
                INDArray out = Nd4j.exec(new IdentityBp(x, gradO))[0];
                String context = "x " + xType + ", dL/dz " + gradientType;
                assertEquals(gradientType, out.dataType(), context);
                assertEquals(gradO, out, context);
                assertEquals(before, x, context + ": x is not written");
            }
        }
    }

    /**
     * The magnitude of a signed type's minimum is the largest the type holds: argamax finds it and
     * argamin passes over it, on the declarable ops and on the legacy index reductions, for short
     * vectors and for vectors long enough to be reduced in blocks and across threads.
     */
    @ParameterizedTest
    @MethodSource("signedTypes")
    public void absoluteIndexAtTheSignedMinimum(Nd4jBackend backend, DataType type) {
        int bits = 8 * type.width();
        long max = bits == 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1;
        long min = bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1));
        long[][] samples = {
                {5, -3, min, max},
                {max, min, 1, 0},
                {1, 2, min},
                {min, 1, 2},
                {min, max},
                {max, min},
                {min, min},
                {-7, 3, -1, 2},
        };
        long[] largest = {2, 1, 2, 0, 0, 1, 0, 0};
        long[] smallest = {1, 3, 0, 1, 1, 0, 0, 2};
        for (int i = 0; i < samples.length; i++) {
            INDArray x = Nd4j.createFromArray(samples[i]).castTo(type);
            assertAbsoluteIndices(x, largest[i], smallest[i], type + " " + Arrays.toString(samples[i]));
        }

        int length = 10007;
        long[] zerosWithMinimum = new long[length];
        zerosWithMinimum[1] = max;
        zerosWithMinimum[7777] = min;
        long[] minimaWithMaximum = new long[length];
        Arrays.fill(minimaWithMaximum, min);
        minimaWithMaximum[9001] = max;
        assertEquals(7777, Nd4j.exec(new ArgAmax(new INDArray[]{Nd4j.createFromArray(zerosWithMinimum).castTo(type)},
                new long[]{0}))[0].getLong(0), type + ": argamax of a long vector holding the minimum");
        assertEquals(7777, Nd4j.getExecutioner().exec(new IndexAbsoluteMax(
                Nd4j.createFromArray(zerosWithMinimum).castTo(type))).getLong(0),
                type + ": IndexAbsoluteMax of a long vector holding the minimum");
        assertEquals(9001, Nd4j.exec(new ArgAmin(new INDArray[]{Nd4j.createFromArray(minimaWithMaximum).castTo(type)},
                new long[]{0}))[0].getLong(0), type + ": argamin of a long vector of minima holding one maximum");
        assertEquals(9001, Nd4j.getExecutioner().exec(new IndexAbsoluteMin(
                Nd4j.createFromArray(minimaWithMaximum).castTo(type))).getLong(0),
                type + ": IndexAbsoluteMin of a long vector of minima holding one maximum");

        // Along a dimension: one answer per row.
        INDArray rows = Nd4j.createFromArray(new long[][]{{5, min, max}, {min, 1, 2}, {3, -4, 0}}).castTo(type);
        assertArrayEquals(new long[]{1, 0, 1},
                Nd4j.exec(new ArgAmax(new INDArray[]{rows}, new long[]{1}))[0].castTo(DataType.LONG).toLongVector(),
                type + ": argamax along dimension 1");
        assertArrayEquals(new long[]{0, 1, 2},
                Nd4j.exec(new ArgAmin(new INDArray[]{rows}, new long[]{1}))[0].castTo(DataType.LONG).toLongVector(),
                type + ": argamin along dimension 1");
        assertArrayEquals(new long[]{1, 0, 1},
                Nd4j.getExecutioner().exec(new IndexAbsoluteMax(rows, 1)).castTo(DataType.LONG).toLongVector(),
                type + ": IndexAbsoluteMax along dimension 1");
        assertArrayEquals(new long[]{0, 1, 2},
                Nd4j.getExecutioner().exec(new IndexAbsoluteMin(rows, 1)).castTo(DataType.LONG).toLongVector(),
                type + ": IndexAbsoluteMin along dimension 1");
    }

    /**
     * CompareAndSet tests the condition exactly at integer storage: MAX is not within eps of -1
     * (MAX - (-1) leaves the type), and |MIN| is the largest magnitude, for the two-operand form
     * (z = cond(y) ? y : x) and the one-operand form (z = cond(x) ? set : x).
     */
    @ParameterizedTest
    @MethodSource("signedTypes")
    public void compareAndSetAtTheSignedExtremes(Nd4jBackend backend, DataType type) {
        int bits = 8 * type.width();
        long max = bits == 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1;
        long min = bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1));
        long[] values = {min, max, 5, -1};
        assertCompareAndSetPairwise(type, values, Conditions.equals(-1), new long[]{0, 0, 0, -1}, "equals(-1)");
        assertCompareAndSetPairwise(type, values, Conditions.absLessThan(5), new long[]{0, 0, 0, -1},
                "absLessThan(5)");
        assertCompareAndSetPairwise(type, values, Conditions.absGreaterThan(100), new long[]{min, max, 0, 0},
                "absGreaterThan(100)");
        assertCompareAndSetTransform(type, values, Conditions.equals(-1), new long[]{min, max, 5, 0}, "equals(-1)");
        assertCompareAndSetTransform(type, values, Conditions.absLessThan(5), new long[]{min, max, 5, 0},
                "absLessThan(5)");
        assertCompareAndSetTransform(type, values, Conditions.absGreaterThan(100), new long[]{0, 0, 5, -1},
                "absGreaterThan(100)");
    }

    private static void assertCompareAndSetPairwise(DataType type, long[] y, Condition condition, long[] expected,
                                                    String context) {
        INDArray x = Nd4j.zeros(type, y.length);
        INDArray z = x.dup();
        Nd4j.getExecutioner().exec(new CompareAndSet(x.dup(), Nd4j.createFromArray(y).castTo(type), z, condition));
        assertArrayEquals(expected, z.castTo(DataType.LONG).toLongVector(), "pairwise CompareAndSet " + context
                + " " + type);
    }

    private static void assertCompareAndSetTransform(DataType type, long[] x, Condition condition, long[] expected,
                                                     String context) {
        INDArray input = Nd4j.createFromArray(x).castTo(type);
        INDArray z = input.dup();
        Nd4j.getExecutioner().exec(new CompareAndSet(input.dup(), z, 0.0, condition));
        assertArrayEquals(expected, z.castTo(DataType.LONG).toLongVector(), "CompareAndSet transform " + context
                + " " + type);
    }

    /**
     * AMax / AMin reductions order magnitudes exactly at every signed width: |MIN| is the largest, so
     * amin over {5, 1, ..., MIN} is 1 and amax is |MIN|, which the storage type holds as MIN's bit
     * pattern (INT32 and INT64 accumulate in their own type; INT8 and INT16 widen to int32 and always
     * gave this). Short and long vectors cover the plain and threaded reduce paths.
     */
    @ParameterizedTest
    @MethodSource("signedTypes")
    public void absoluteReductionsAtTheSignedMinimum(Nd4jBackend backend, DataType type) {
        int bits = 8 * type.width();
        long min = bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1));
        for (int n : new int[]{3, 100_003}) {
            long[] values = new long[n];
            Arrays.fill(values, 1L);
            values[0] = 5;
            values[n / 2] = min;
            INDArray x = Nd4j.createFromArray(values).castTo(type);
            assertEquals(min, Nd4j.getExecutioner().exec(new AMax(x)).getLong(0), "amax " + type + " n=" + n);
            assertEquals(1L, Nd4j.getExecutioner().exec(new AMin(x)).getLong(0), "amin " + type + " n=" + n);
        }
        INDArray onlyMin = Nd4j.createFromArray(min, min).castTo(type);
        assertEquals(min, Nd4j.getExecutioner().exec(new AMin(onlyMin)).getLong(0), "amin of MINs " + type);
    }

    /** Xlog1py over bool storage: log1p(true) = ln 2 is nonzero, so x * log1p(true) is x. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void xlog1pyOverBoolStorage(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(false, true, true, false);
        INDArray z = scalarOp(x, 1.0, XLOG1PY);
        assertEquals(DataType.BOOL, z.dataType());
        assertEquals(x, z, "Xlog1py(x, true) over bool");
        assertEquals(Nd4j.createFromArray(false, false, false, false), scalarOp(x, 0.0, XLOG1PY),
                "Xlog1py(x, false) over bool");
    }

    private static void assertAbsoluteIndices(INDArray x, long largest, long smallest, String context) {
        assertEquals(largest, Nd4j.exec(new ArgAmax(new INDArray[]{x}, new long[]{0}))[0].getLong(0),
                "argamax " + context);
        assertEquals(smallest, Nd4j.exec(new ArgAmin(new INDArray[]{x}, new long[]{0}))[0].getLong(0),
                "argamin " + context);
        assertEquals(largest, Nd4j.getExecutioner().exec(new IndexAbsoluteMax(x)).getLong(0),
                "IndexAbsoluteMax " + context);
        assertEquals(smallest, Nd4j.getExecutioner().exec(new IndexAbsoluteMin(x)).getLong(0),
                "IndexAbsoluteMin " + context);
    }

    private static long[] expected(long[] x, long scalar, LongBinaryOperator op) {
        long[] result = new long[x.length];
        for (int i = 0; i < x.length; i++) result[i] = op.applyAsLong(x[i], scalar);
        return result;
    }
}
