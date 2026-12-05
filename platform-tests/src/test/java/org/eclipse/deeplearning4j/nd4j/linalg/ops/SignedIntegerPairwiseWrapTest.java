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
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAddOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMulOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastRSubOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastSubOp;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMultiplication;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarReverseSubtraction;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarSubtraction;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy;
import org.nd4j.linalg.api.ops.impl.transforms.same.Abs;
import org.nd4j.linalg.api.ops.impl.transforms.same.Cube;
import org.nd4j.linalg.api.ops.impl.transforms.same.Negative;
import org.nd4j.linalg.api.ops.impl.transforms.same.OneMinus;
import org.nd4j.linalg.api.ops.impl.transforms.same.Square;
import org.nd4j.linalg.api.ops.impl.transforms.same.TimesOneMinus;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.function.LongBinaryOperator;
import java.util.function.LongUnaryOperator;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

/**
 * Integer arithmetic in the pairwise, scalar, broadcast and same-type transform families wraps modulo 2^w, as two's
 * complement does (math/MaterializedArithmetic.h's sd_wrapping_*, over WrappingArithmeticOf): a signed overflow, |MIN|,
 * -MIN, and a 16-bit product (which C++ computes in signed int) are each defined, and every result C++ already defined
 * is unchanged. Operands sit at and next to the type's limits. Expected values are Java long arithmetic, exact modulo
 * 2^64, narrowed to the storage width.
 */
@NativeTag
public class SignedIntegerPairwiseWrapTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG, DataType.UINT16};

    public static Stream<Arguments> types() {
        return configs().flatMap(backend -> Arrays.stream(TYPES).map(type -> Arguments.of(backend.get()[0], type)));
    }

    @ParameterizedTest
    @MethodSource("types")
    public void pairwiseArithmeticWraps(Nd4jBackend backend, DataType type) {
        long[] x = xValues(type);
        long[] y = yValues(type);
        assertPairwise("add", type, x, y, (a, b) -> a + b);
        assertPairwise("subtract", type, x, y, (a, b) -> a - b);
        assertPairwise("multiply", type, x, y, (a, b) -> a * b);
        assertPairwise("reversesubtract", type, x, y, (a, b) -> b - a);
        // SquaredSubtract stores the difference in the output type, then squares it.
        assertPairwise("squaredsubtract", type, x, y, (a, b) -> {
            long d = narrow(a - b, type);
            return d * d;
        });
        INDArray axpy = Nd4j.create(type, x.length);
        Nd4j.exec(new Axpy(of(x, type), of(y, type), axpy, 3.0));
        assertArrayEquals(binaryExpected(x, y, type, (a, b) -> 3 * a + b), longs(axpy), "axpy 3*x+y " + type);
    }

    @ParameterizedTest
    @MethodSource("types")
    public void scalarArithmeticWraps(Nd4jBackend backend, DataType type) {
        long[] x = xValues(type);
        for (long s : scalars(type)) {
            String where = type + " s=" + s;
            INDArray z = Nd4j.create(type, x.length);
            Nd4j.exec(new ScalarAdd(of(x, type), null, z, s));
            assertArrayEquals(scalarExpected(x, s, type, (a, b) -> a + b), longs(z), "scalar add " + where);

            z = Nd4j.create(type, x.length);
            Nd4j.exec(new ScalarSubtraction(of(x, type), null, z, s));
            assertArrayEquals(scalarExpected(x, s, type, (a, b) -> a - b), longs(z), "scalar subtract " + where);

            z = Nd4j.create(type, x.length);
            Nd4j.exec(new ScalarMultiplication(of(x, type), null, z, s));
            assertArrayEquals(scalarExpected(x, s, type, (a, b) -> a * b), longs(z), "scalar multiply " + where);

            z = Nd4j.create(type, x.length);
            Nd4j.exec(new ScalarReverseSubtraction(of(x, type), null, z, s));
            assertArrayEquals(scalarExpected(x, s, type, (a, b) -> b - a), longs(z), "scalar rsub " + where);
        }
    }

    @ParameterizedTest
    @MethodSource("types")
    public void broadcastArithmeticWraps(Nd4jBackend backend, DataType type) {
        long[] x = xValues(type);
        long[] y = yValues(type);
        int n = x.length;
        long[] grid = new long[2 * n];
        System.arraycopy(x, 0, grid, 0, n);
        System.arraycopy(y, 0, grid, n, n);

        INDArray z = Nd4j.create(type, 2, n);
        Nd4j.exec(new BroadcastAddOp(of(grid, type).reshape(2, n), of(y, type), z, 1));
        assertArrayEquals(broadcastExpected(grid, y, type, (a, b) -> a + b), longs(z), "broadcast add " + type);

        z = Nd4j.create(type, 2, n);
        Nd4j.exec(new BroadcastSubOp(of(grid, type).reshape(2, n), of(y, type), z, 1));
        assertArrayEquals(broadcastExpected(grid, y, type, (a, b) -> a - b), longs(z), "broadcast subtract " + type);

        z = Nd4j.create(type, 2, n);
        Nd4j.exec(new BroadcastMulOp(of(grid, type).reshape(2, n), of(y, type), z, 1));
        assertArrayEquals(broadcastExpected(grid, y, type, (a, b) -> a * b), longs(z), "broadcast multiply " + type);

        z = Nd4j.create(type, 2, n);
        Nd4j.exec(new BroadcastRSubOp(of(grid, type).reshape(2, n), of(y, type), z, 1));
        assertArrayEquals(broadcastExpected(grid, y, type, (a, b) -> b - a), longs(z), "broadcast rsub " + type);
    }

    @ParameterizedTest
    @MethodSource("types")
    public void sameTransformsWrap(Nd4jBackend backend, DataType type) {
        long[] x = xValues(type);

        INDArray z = Nd4j.create(type, x.length);
        Nd4j.exec(new Negative(of(x, type), z));
        assertArrayEquals(unaryExpected(x, type, a -> -a), longs(z), "neg " + type);

        z = Nd4j.create(type, x.length);
        Nd4j.exec(new Abs(of(x, type), z));
        // |MIN| reads back as MIN; unsigned storage is its own magnitude.
        assertArrayEquals(unaryExpected(x, type, Math::abs), longs(z), "abs " + type);

        z = Nd4j.create(type, x.length);
        Nd4j.exec(new Square(of(x, type), z));
        assertArrayEquals(unaryExpected(x, type, a -> a * a), longs(z), "square " + type);

        z = Nd4j.create(type, x.length);
        Nd4j.exec(new Cube(of(x, type), z));
        assertArrayEquals(unaryExpected(x, type, a -> a * a * a), longs(z), "cube " + type);

        z = Nd4j.create(type, x.length);
        Nd4j.exec(new OneMinus(of(x, type), z));
        assertArrayEquals(unaryExpected(x, type, a -> 1 - a), longs(z), "oneminus " + type);

        z = Nd4j.create(type, x.length);
        Nd4j.exec(new TimesOneMinus(of(x, type), z));
        assertArrayEquals(unaryExpected(x, type, a -> a * (1 - a)), longs(z), "timesoneminus " + type);
    }

    private static void assertPairwise(String op, DataType type, long[] x, long[] y, LongBinaryOperator exact) {
        INDArray z = Nd4j.create(type, x.length);
        Nd4j.exec(DynamicCustomOp.builder(op).addInputs(of(x, type), of(y, type)).addOutputs(z).build());
        assertArrayEquals(binaryExpected(x, y, type, exact), longs(z), op + " " + type);
    }

    private static long[] xValues(DataType type) {
        long max = max(type);
        long min = min(type);
        return narrowAll(new long[] {max, min, max - 1, -1, 2, 3, min + 1, 12345}, type);
    }

    private static long[] yValues(DataType type) {
        long max = max(type);
        long min = min(type);
        return narrowAll(new long[] {max, 1, min, max, max, max, -1, min}, type);
    }

    /** Scalars each type holds exactly as a double, so the scalar operand stays in x's type. */
    private static long[] scalars(DataType type) {
        switch (type) {
            case BYTE:
                return new long[] {Byte.MAX_VALUE, Byte.MIN_VALUE};
            case SHORT:
                return new long[] {Short.MAX_VALUE, Short.MIN_VALUE};
            case INT:
                return new long[] {Integer.MAX_VALUE, Integer.MIN_VALUE};
            case LONG:
                return new long[] {Long.MIN_VALUE, 1L << 62};
            case UINT16:
                return new long[] {65_535, 2};
            default:
                throw new IllegalArgumentException(type.toString());
        }
    }

    private static long[] binaryExpected(long[] x, long[] y, DataType type, LongBinaryOperator exact) {
        long[] out = new long[x.length];
        for (int i = 0; i < x.length; i++) out[i] = narrow(exact.applyAsLong(x[i], y[i]), type);
        return out;
    }

    private static long[] scalarExpected(long[] x, long s, DataType type, LongBinaryOperator exact) {
        long[] out = new long[x.length];
        for (int i = 0; i < x.length; i++) out[i] = narrow(exact.applyAsLong(x[i], s), type);
        return out;
    }

    private static long[] broadcastExpected(long[] grid, long[] row, DataType type, LongBinaryOperator exact) {
        long[] out = new long[grid.length];
        for (int i = 0; i < grid.length; i++) out[i] = narrow(exact.applyAsLong(grid[i], row[i % row.length]), type);
        return out;
    }

    private static long[] unaryExpected(long[] x, DataType type, LongUnaryOperator exact) {
        long[] out = new long[x.length];
        for (int i = 0; i < x.length; i++) out[i] = narrow(exact.applyAsLong(x[i]), type);
        return out;
    }

    private static INDArray of(long[] values, DataType type) {
        INDArray out = Nd4j.create(type, values.length);
        for (int i = 0; i < values.length; i++) out.data().put(i, values[i]);
        return out;
    }

    private static long[] longs(INDArray array) {
        long[] out = new long[(int) array.length()];
        for (int i = 0; i < out.length; i++) out[i] = array.data().getLong(i);
        return out;
    }

    private static long[] narrowAll(long[] values, DataType type) {
        long[] out = new long[values.length];
        for (int i = 0; i < values.length; i++) out[i] = narrow(values[i], type);
        return out;
    }

    private static int bitsOf(DataType type) {
        switch (type) {
            case BYTE:
                return 8;
            case SHORT:
            case UINT16:
                return 16;
            case INT:
                return 32;
            default:
                return 64;
        }
    }

    private static boolean unsigned(DataType type) {
        return type == DataType.UINT16;
    }

    private static long max(DataType type) {
        int bits = bitsOf(type);
        if (bits == 64) return Long.MAX_VALUE;
        return unsigned(type) ? (1L << bits) - 1 : (1L << (bits - 1)) - 1;
    }

    private static long min(DataType type) {
        int bits = bitsOf(type);
        if (bits == 64) return Long.MIN_VALUE;
        return unsigned(type) ? 0 : -(1L << (bits - 1));
    }

    /** v modulo 2^w in the type's range. */
    private static long narrow(long v, DataType type) {
        int bits = bitsOf(type);
        if (bits == 64) return v;
        if (unsigned(type)) return v & ((1L << bits) - 1);
        return (v << (64 - bits)) >> (64 - bits);
    }
}
