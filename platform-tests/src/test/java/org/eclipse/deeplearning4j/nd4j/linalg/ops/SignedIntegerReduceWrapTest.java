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
import org.nd4j.linalg.api.ops.ReduceOp;
import org.nd4j.linalg.api.ops.impl.reduce.same.ASum;
import org.nd4j.linalg.api.ops.impl.reduce.same.Prod;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Integer Sum, Prod and ASum wrap modulo the storage width 2^w. Native folds them in AggregateType's unsigned twin
 * (int32 storage and narrower in 32 bits, INT64 in 64), so an overflowing step is defined (math/WrappingArithmetic.h,
 * ops/op_macros_reduce.h DECLARE_REDUCE_OP, ops.h ASum); the result is the one two's-complement wrapping always
 * produced. Every input here overflows the accumulator or the storage type, and the expected value is the exact
 * result modulo 2^w computed in Java long arithmetic. Each case runs as a whole-vector reduction (the scalar carriers)
 * and along dimension 1 of two identical rows (the TAD carriers).
 */
@NativeTag
public class SignedIntegerReduceWrapTest extends BaseNd4jTestWithBackends {

    enum Reduction { SUM, PROD, ASUM }

    private static final DataType[] SIGNED_TYPES = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG};

    public static Stream<Arguments> cases() {
        return configs().flatMap(backend -> Arrays.stream(SIGNED_TYPES).flatMap(type ->
                Arrays.stream(Reduction.values()).flatMap(reduction -> inputs(type, reduction).map(values ->
                        Arguments.of(backend.get()[0], type, reduction, Arrays.toString(values), values)))));
    }

    @ParameterizedTest
    @MethodSource("cases")
    public void wrapsModuloStorageWidth(Nd4jBackend backend, DataType type, Reduction reduction, String label,
                                        long[] values) {
        int bits = bitsOf(type);
        long expected = expected(reduction, bits, values);
        String context = reduction + " " + type + " " + label;

        INDArray vector = Nd4j.createFromArray(values).castTo(type);
        INDArray whole = reduce(reduction, vector);
        assertEquals(type, whole.dataType(), context + ": reduce_same keeps the storage type");
        assertEquals(expected, whole.getLong(0), context + ": whole-vector reduction");

        INDArray rows = Nd4j.createFromArray(new long[][] {values, values}).castTo(type);
        INDArray perRow = reduce(reduction, rows, 1);
        assertEquals(2, perRow.length(), context + ": one result per row");
        for (int r = 0; r < 2; r++) {
            assertEquals(expected, perRow.getLong(r), context + ": row " + r + " reduced along dimension 1");
        }
    }

    private static Stream<long[]> inputs(DataType type, Reduction reduction) {
        int bits = bitsOf(type);
        long min = bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1));
        long max = bits == 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1;
        switch (reduction) {
            case SUM:
                // INT / LONG overflow the accumulator; BYTE / SHORT wrap at the storage width.
                return Stream.of(new long[] {max, max, 5, -3}, new long[] {min, min, -1}, new long[] {max, 1});
            case PROD:
                // max^5 passes 2^31 at every width (127^5, 32767^5) and 2^63 for LONG.
                return Stream.of(new long[] {max, max, max, max, max}, new long[] {min, min, min, 3},
                        new long[] {max - 2, -7, 11, max});
            default:
                // |MIN| reads back as MIN. ASum re-takes |acc| at every step, so an overflowing input keeps at most two
                // elements: no thread split can regroup the steps.
                return Stream.of(new long[] {min}, new long[] {min, 1}, new long[] {min, max},
                        new long[] {-5, 3, -100, 7});
        }
    }

    private static long expected(Reduction reduction, int bits, long[] values) {
        switch (reduction) {
            case SUM: {
                long sum = 0;
                for (long v : values) sum += v;
                return narrow(sum, bits);
            }
            case PROD: {
                long product = 1;
                for (long v : values) product *= v;
                return narrow(product, bits);
            }
            default: {
                // The fold native runs: element = |x| read back in X, then widened; acc = |acc| + |element| in the
                // accumulator width (AggregateType: 32 bits for int32 storage and narrower, 64 for INT64);
                // result = |acc| narrowed to X.
                int accBits = bits == 64 ? 64 : 32;
                long acc = 0;
                for (long v : values) {
                    long element = narrow(magnitude(v, bits), bits);
                    acc = narrow(magnitude(element, accBits) + magnitude(acc, accBits), accBits);
                }
                return narrow(magnitude(acc, accBits), bits);
            }
        }
    }

    private static INDArray reduce(Reduction reduction, INDArray x, long... dimensions) {
        ReduceOp op;
        switch (reduction) {
            case SUM:
                op = new Sum(x, dimensions);
                break;
            case PROD:
                op = new Prod(x, dimensions);
                break;
            default:
                op = new ASum(x, dimensions);
                break;
        }
        return Nd4j.getExecutioner().exec(op);
    }

    private static int bitsOf(DataType type) {
        switch (type) {
            case BYTE:
                return 8;
            case SHORT:
                return 16;
            case INT:
                return 32;
            case LONG:
                return 64;
            default:
                throw new IllegalArgumentException("not a signed integer type: " + type);
        }
    }

    /** The low {@code bits} bits of v, sign-extended. */
    private static long narrow(long v, int bits) {
        return bits == 64 ? v : (v << (64 - bits)) >> (64 - bits);
    }

    /** |v| of v read as a {@code bits}-bit signed value, as the unsigned {@code bits}-bit pattern (|MIN| = 2^(bits-1)). */
    private static long magnitude(long v, int bits) {
        long signed = narrow(v, bits);
        long m = signed < 0 ? -signed : signed; // -Long.MIN_VALUE keeps its own bits: 2^63 read unsigned
        return bits == 64 ? m : m & ((1L << bits) - 1);
    }
}
