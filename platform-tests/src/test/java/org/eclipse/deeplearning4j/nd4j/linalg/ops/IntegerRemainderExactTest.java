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
import org.nd4j.linalg.api.ops.impl.scalar.ScalarFMod;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarRemainder;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.ModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RemainderOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.math.RoundingMode;
import java.util.Arrays;
import java.util.function.LongBinaryOperator;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Integer remainders are exact at every width. FMod, FloorMod, Mod and Remainder over integer
 * storage compute in the storage type rather than through float (which rounds operands above
 * 2^24), and the two points C leaves undefined follow sd_quotient's x / 0 = 0 and MIN / -1 = MIN:
 * x mod 0 = x and x mod -1 = 0. Remainder rounds its quotient to nearest, ties to even.
 */
@NativeTag
public class IntegerRemainderExactTest extends BaseNd4jTestWithBackends {

    private static final DataType[] SIGNED_TYPES = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG};

    enum Op { FMOD, FLOOR_MOD, MOD, REMAINDER }

    public static Stream<Arguments> signedOps() {
        return configs().flatMap(backend -> Arrays.stream(SIGNED_TYPES)
                .flatMap(type -> Arrays.stream(Op.values()).map(op -> Arguments.of(backend.get()[0], type, op))));
    }

    public static Stream<Arguments> unsignedOps() {
        return configs().flatMap(backend -> Stream.of(DataType.UBYTE, DataType.UINT16, DataType.UINT32)
                .flatMap(type -> Stream.of(Op.FMOD, Op.FLOOR_MOD, Op.MOD)
                        .map(op -> Arguments.of(backend.get()[0], type, op))));
    }

    /** Every pair of a dividend and a divisor the type holds, including the extremes, 0 and -1. */
    @ParameterizedTest
    @MethodSource("signedOps")
    public void pairwiseSigned(Nd4jBackend backend, DataType type, Op op) {
        long[] values = signedValues(type);
        int n = values.length * values.length;
        long[] x = new long[n];
        long[] y = new long[n];
        for (int i = 0; i < values.length; i++) {
            for (int j = 0; j < values.length; j++) {
                x[i * values.length + j] = values[i];
                y[i * values.length + j] = values[j];
            }
        }
        checkPairwise(type, op, x, y);
    }

    @ParameterizedTest
    @MethodSource("unsignedOps")
    public void pairwiseUnsigned(Nd4jBackend backend, DataType type, Op op) {
        long max = (1L << (8 * type.width())) - 1;
        long[] values = {0, 1, 2, 3, 7, 10, max / 2, max - 1, max};
        int n = values.length * values.length;
        long[] x = new long[n];
        long[] y = new long[n];
        for (int i = 0; i < values.length; i++) {
            for (int j = 0; j < values.length; j++) {
                x[i * values.length + j] = values[i];
                y[i * values.length + j] = values[j];
            }
        }
        checkPairwise(type, op, x, y);
    }

    /** The legacy scalar tuples run the same functors: every dividend against one divisor. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void scalarFModAndRemainder(Nd4jBackend backend) {
        for (DataType type : SIGNED_TYPES) {
            long[] x = signedValues(type);
            for (long divisor : new long[]{0, -1, 1, 2, 3, -3, 10}) {
                INDArray in = create(type, x);
                INDArray fmod = in.ulike();
                Nd4j.getExecutioner().exec(new ScalarFMod(in, null, fmod, divisor));
                assertArrayEquals(expected(x, divisor, IntegerRemainderExactTest::fmod), fmod.toLongVector(),
                        "ScalarFMod " + type + " by " + divisor);
                INDArray remainder = in.ulike();
                Nd4j.getExecutioner().exec(new ScalarRemainder(in, null, remainder, divisor));
                assertArrayEquals(expected(x, divisor, IntegerRemainderExactTest::remainder), remainder.toLongVector(),
                        "ScalarRemainder " + type + " by " + divisor);
            }
        }
    }

    private static void checkPairwise(DataType type, Op op, long[] x, long[] y) {
        INDArray in = create(type, x);
        INDArray divisor = create(type, y);
        INDArray out;
        LongBinaryOperator reference;
        switch (op) {
            case FMOD:
                out = in.ulike();
                Nd4j.getExecutioner().exec(new FModOp(in, divisor, out));
                reference = IntegerRemainderExactTest::fmod;
                break;
            case FLOOR_MOD:
                out = Nd4j.exec(new FloorModOp(in, divisor))[0];
                reference = IntegerRemainderExactTest::floorMod;
                break;
            case MOD:
                out = Nd4j.exec(new ModOp(new INDArray[]{in, divisor}, new INDArray[]{}))[0];
                reference = IntegerRemainderExactTest::fmod;
                break;
            case REMAINDER:
                out = in.ulike();
                Nd4j.getExecutioner().exec(new RemainderOp(in, divisor, out));
                reference = IntegerRemainderExactTest::remainder;
                break;
            default:
                throw new IllegalStateException(op.name());
        }
        assertEquals(type, out.dataType(), op + " output type");
        long[] actual = out.toLongVector();
        boolean unsigned = !type.isSigned();
        for (int i = 0; i < x.length; i++) {
            long expected = wrap(reference.applyAsLong(x[i], y[i]), type, unsigned);
            assertEquals(expected, actual[i], op + " " + type + ": " + x[i] + " mod " + y[i]);
        }
    }

    private static long[] signedValues(DataType type) {
        long min = type == DataType.LONG ? Long.MIN_VALUE : -(1L << (8 * type.width() - 1));
        long max = type == DataType.LONG ? Long.MAX_VALUE : (1L << (8 * type.width() - 1)) - 1;
        // 2^24 + 1 and 2^53 + 1 are the first integers float and double drop.
        long[] wide = type == DataType.LONG ? new long[]{(1L << 53) + 1, -(1L << 53) - 3, (1L << 24) + 1}
                : type == DataType.INT ? new long[]{(1L << 24) + 1, -(1L << 24) - 3} : new long[0];
        long[] base = {min, min + 1, -10, -7, -3, -2, -1, 0, 1, 2, 3, 7, 10, max - 1, max};
        long[] values = Arrays.copyOf(base, base.length + wide.length);
        System.arraycopy(wide, 0, values, base.length, wide.length);
        return values;
    }

    private static INDArray create(DataType type, long[] values) {
        return Nd4j.createFromArray(values).castTo(type);
    }

    private static long[] expected(long[] x, long divisor, LongBinaryOperator reference) {
        long[] result = new long[x.length];
        for (int i = 0; i < x.length; i++) result[i] = reference.applyAsLong(x[i], divisor);
        return result;
    }

    /** The value static_cast to the storage type holds, two's complement. */
    private static long wrap(long value, DataType type, boolean unsigned) {
        int bits = 8 * type.width();
        if (bits == 64) return value;
        long mask = (1L << bits) - 1;
        long low = value & mask;
        if (unsigned) return low;
        return low >= (1L << (bits - 1)) ? low - (1L << bits) : low;
    }

    /** C's truncated remainder, the dividend's sign; x mod 0 = x, x mod -1 = 0. */
    static long fmod(long x, long y) {
        if (y == 0) return x;
        if (y == -1) return 0;
        return x % y;
    }

    /** ops.h FloorMod: m = fmod(x, y); (x < 0) == (y < 0) ? m : fmod(m + y, y). */
    static long floorMod(long x, long y) {
        long m = fmod(x, y);
        return (x < 0) == (y < 0) ? m : fmod(m + y, y);
    }

    /** IEEE remainder: x - n * y, n the quotient rounded to nearest, ties to even. */
    static long remainder(long x, long y) {
        if (y == 0) return x;
        if (y == -1) return 0;
        BigInteger bx = BigInteger.valueOf(x);
        BigInteger by = BigInteger.valueOf(y);
        BigInteger n = new BigDecimal(bx).divide(new BigDecimal(by), 0, RoundingMode.HALF_EVEN).toBigIntegerExact();
        return bx.subtract(n.multiply(by)).longValueExact();
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
