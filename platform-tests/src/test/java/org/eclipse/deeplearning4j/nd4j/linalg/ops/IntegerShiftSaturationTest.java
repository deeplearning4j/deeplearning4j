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
import org.nd4j.linalg.api.ops.impl.transforms.custom.RShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ShiftBits;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * shift_bits and rshift_bits are defined for every count. The count is read as an unsigned value
 * of the operand's own width, so a negative count is a count of bits(T) or more, and such a count
 * saturates: a left shift gives 0 and a right shift gives the sign fill (-1 for a negative signed
 * value, otherwise 0). This is the KernelSpec rows' kspecIntegerShift, so native and every compiled
 * lane agree; C++ leaves those counts undefined (x86 masks the count, PTX clamps it). A left shift
 * into the sign bit wraps in two's complement. The pairwise, broadcast and scalar loops all run
 * ops.h's sdShiftLeft / sdShiftRight.
 */
@NativeTag
public class IntegerShiftSaturationTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32};

    enum Shape { PAIRWISE, BROADCAST, SCALAR }

    public static Stream<Arguments> cases() {
        return configs().flatMap(backend -> Arrays.stream(TYPES)
                .flatMap(type -> Stream.of(true, false)
                        .flatMap(left -> Arrays.stream(Shape.values())
                                .map(shape -> Arguments.of(backend.get()[0], type, left, shape)))));
    }

    @ParameterizedTest
    @MethodSource("cases")
    public void shiftSaturates(Nd4jBackend backend, DataType type, boolean left, Shape shape) {
        long[] values = values(type);
        long[] counts = counts(type);
        String op = (left ? "shift_bits " : "rshift_bits ") + type + " " + shape;
        switch (shape) {
            case PAIRWISE: {
                int n = values.length * counts.length;
                long[] x = new long[n];
                long[] y = new long[n];
                for (int i = 0; i < values.length; i++) {
                    for (int j = 0; j < counts.length; j++) {
                        x[i * counts.length + j] = values[i];
                        y[i * counts.length + j] = counts[j];
                    }
                }
                INDArray in = create(type, x);
                INDArray out = in.ulike();
                exec(left, in, create(type, y), out);
                check(op, type, left, x, y, out);
                break;
            }
            case BROADCAST: {
                INDArray in = create(type, values).reshape(values.length, 1);
                INDArray count = create(type, counts).reshape(1, counts.length);
                INDArray out = Nd4j.create(type, values.length, counts.length);
                exec(left, in, count, out);
                long[] x = new long[values.length * counts.length];
                long[] y = new long[x.length];
                for (int i = 0; i < values.length; i++) {
                    for (int j = 0; j < counts.length; j++) {
                        x[i * counts.length + j] = values[i];
                        y[i * counts.length + j] = counts[j];
                    }
                }
                check(op, type, left, x, y, out.reshape(-1));
                break;
            }
            case SCALAR: {
                for (long c : counts) {
                    INDArray in = create(type, values);
                    INDArray out = in.ulike();
                    exec(left, in, Nd4j.scalar(c).castTo(type), out);
                    long[] y = new long[values.length];
                    Arrays.fill(y, c);
                    check(op + " by " + c, type, left, values, y, out);
                }
                break;
            }
            default:
                throw new IllegalStateException(shape.name());
        }
    }

    private static void exec(boolean left, INDArray in, INDArray count, INDArray out) {
        if (left) Nd4j.exec(new ShiftBits(in, count, out));
        else Nd4j.exec(new RShiftBits(in, count, out));
    }

    private static void check(String op, DataType type, boolean left, long[] x, long[] y, INDArray out) {
        assertEquals(type, out.dataType(), op + " output type");
        long[] actual = out.toLongVector();
        for (int i = 0; i < x.length; i++) {
            long expected = left ? shiftLeft(x[i], y[i], type) : shiftRight(x[i], y[i], type);
            assertEquals(expected, actual[i], op + ": " + x[i] + (left ? " << " : " >> ") + y[i]);
        }
    }

    private static long[] values(DataType type) {
        int bits = 8 * type.width();
        if (!type.isSigned()) {
            long max = (1L << bits) - 1;
            return new long[]{0, 1, 2, 0x5A, max / 2, max / 2 + 1, max - 1, max};
        }
        long min = bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1));
        long max = bits == 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1;
        return new long[]{min, min + 1, -0x5A, -2, -1, 0, 1, 2, 0x5A, max - 1, max};
    }

    /** In range, at the width's edge, past it, and the negative counts that read as huge unsigned ones. */
    private static long[] counts(DataType type) {
        int bits = 8 * type.width();
        if (!type.isSigned()) {
            long max = (1L << bits) - 1;
            return new long[]{0, 1, 3, bits - 1, bits, bits + 1, 2L * bits, max};
        }
        long min = bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1));
        long max = bits == 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1;
        return new long[]{0, 1, 3, bits - 1, bits, bits + 1, 2L * bits, -1, -bits, min, max};
    }

    private static INDArray create(DataType type, long[] values) {
        return Nd4j.createFromArray(values).castTo(type);
    }

    /** The count as an unsigned value of the operand's width is at least the width. */
    private static boolean saturates(long count, DataType type) {
        int bits = 8 * type.width();
        if (bits == 64) return Long.compareUnsigned(count, 64) >= 0;
        return (count & ((1L << bits) - 1)) >= bits;
    }

    private static long shiftLeft(long value, long count, DataType type) {
        if (saturates(count, type)) return 0;
        return wrap(value << count, type);
    }

    private static long shiftRight(long value, long count, DataType type) {
        if (saturates(count, type)) return type.isSigned() && value < 0 ? -1 : 0;
        // value is already sign-extended (signed) or non-negative (unsigned, narrower than 64 bits).
        return value >> count;
    }

    /** The value static_cast to the storage type holds, two's complement. */
    private static long wrap(long value, DataType type) {
        int bits = 8 * type.width();
        if (bits == 64) return value;
        long low = value & ((1L << bits) - 1);
        if (!type.isSigned()) return low;
        return low >= (1L << (bits - 1)) ? low - (1L << bits) : low;
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
