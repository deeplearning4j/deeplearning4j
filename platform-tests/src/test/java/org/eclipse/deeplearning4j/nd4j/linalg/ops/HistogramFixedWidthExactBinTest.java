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
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

/**
 * histogram_fixed_width bins integer input exactly by the op's (TensorFlow's) definition: value < left -> bin 0, value
 * >= right -> bin nbins - 1, otherwise floor((value - left) * nbins / (right - left)). The span may exceed the storage
 * type's maximum (INT32 over its full range, INT64 over [-6e18, 6e18]), a width that would truncate below one bin must
 * neither divide by zero nor index past the last bin, and the integer result agrees with the float path wherever the
 * values are exact in the float type. Expected bins come from BigInteger arithmetic.
 */
@NativeTag
public class HistogramFixedWidthExactBinTest extends BaseNd4jTestWithBackends {

    /** One histogram: storage type, the range [left, right), the bin count and the values binned. */
    public static final class Case {
        final String name;
        final DataType type;
        final BigInteger left;
        final BigInteger right;
        final int nbins;
        final BigInteger[] values;

        Case(String name, DataType type, BigInteger left, BigInteger right, int nbins, BigInteger... values) {
            this.name = name;
            this.type = type;
            this.left = left;
            this.right = right;
            this.nbins = nbins;
            this.values = values;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    public static Stream<Arguments> cases() {
        return configs().flatMap(backend -> integerCases().stream().map(c -> Arguments.of(backend.get()[0], c)));
    }

    @ParameterizedTest
    @MethodSource("cases")
    public void integerBinIsExact(Nd4jBackend backend, Case c) {
        long[] counts = histogram(words(c.type, c.values), words(c.type, c.left, c.right), c.nbins);
        assertArrayEquals(expectedCounts(c), counts, c.name);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void integerBinsMatchTheFloatPath(Nd4jBackend backend) {
        // Every value and edge here is exact in FLOAT and DOUBLE, and no exact quotient sits within a float rounding of
        // an integer other than at the edges, so the floating formula must agree bin for bin.
        for (Case c : smallCases()) {
            long[] integer = histogram(words(c.type, c.values), words(c.type, c.left, c.right), c.nbins);
            for (DataType floatType : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
                long[] floating = histogram(floats(floatType, c.values), floats(floatType, c.left, c.right), c.nbins);
                assertArrayEquals(integer, floating, c.name + ": " + c.type + " vs " + floatType);
            }
        }
    }

    private static List<Case> smallCases() {
        List<Case> cases = new ArrayList<>();
        cases.add(new Case("example 1 (span 10, 3 bins: v=6 is bin 1)", DataType.INT, big(0), big(10), 3, range(-1, 11)));
        cases.add(new Case("case 2 (span 19, 10 bins)", DataType.INT, big(0), big(19), 10, range(-1, 20)));
        cases.add(new Case("case 3 (span 5, 10 bins)", DataType.INT, big(0), big(5), 10, range(-1, 6)));
        return cases;
    }

    private static List<Case> integerCases() {
        List<Case> cases = new ArrayList<>(smallCases());
        BigInteger intMin = big(Integer.MIN_VALUE);
        BigInteger intMax = big(Integer.MAX_VALUE);
        cases.add(new Case("INT32 full range", DataType.INT, intMin, intMax, 7,
                intMin, intMin.add(BigInteger.ONE), big(-1_000_000_000), big(-1), big(0), big(1), big(1_000_000_000),
                intMax.subtract(BigInteger.ONE), intMax));
        BigInteger innerLeft = intMin.add(big(5));
        BigInteger innerRight = intMax.subtract(big(5));
        cases.add(new Case("INT32 interior span above the maximum", DataType.INT, innerLeft, innerRight, 1000,
                intMin, innerLeft.subtract(BigInteger.ONE), innerLeft, innerLeft.add(BigInteger.ONE), big(0),
                innerRight.subtract(BigInteger.ONE), innerRight, intMax));
        BigInteger longLeft = big(-6_000_000_000_000_000_000L);
        BigInteger longRight = big(6_000_000_000_000_000_000L);
        cases.add(new Case("INT64 over [-6e18, 6e18]", DataType.LONG, longLeft, longRight, 1000,
                big(Long.MIN_VALUE), longLeft.subtract(BigInteger.ONE), longLeft, longLeft.add(BigInteger.ONE), big(-1),
                big(0), big(123_456_789_012_345_678L), longRight.subtract(BigInteger.ONE), longRight, big(Long.MAX_VALUE)));
        cases.add(new Case("INT8 full range", DataType.BYTE, big(-128), big(127), 6,
                big(-128), big(-127), big(-1), big(0), big(42), big(126), big(127)));
        cases.add(new Case("INT16 full range", DataType.SHORT, big(Short.MIN_VALUE), big(Short.MAX_VALUE), 9,
                big(Short.MIN_VALUE), big(-1), big(0), big(12_345), big(Short.MAX_VALUE - 1), big(Short.MAX_VALUE)));
        cases.add(new Case("UINT8 full range", DataType.UBYTE, big(0), big(255), 7,
                big(0), big(1), big(128), big(254), big(255)));
        cases.add(new Case("UINT16 full range", DataType.UINT16, big(0), big(65_535), 11,
                big(0), big(1), big(40_000), big(65_534), big(65_535)));
        BigInteger uint32Max = big(0xFFFF_FFFFL);
        cases.add(new Case("UINT32 full range", DataType.UINT32, big(0), uint32Max, 13,
                big(0), big(1), big(1L << 31), uint32Max.subtract(BigInteger.ONE), uint32Max));
        BigInteger uint64Max = BigInteger.ONE.shiftLeft(64).subtract(BigInteger.ONE);
        cases.add(new Case("UINT64 over [1, 2^64 - 1]", DataType.UINT64, big(1), uint64Max, 1000,
                big(0), big(1), big(2), BigInteger.ONE.shiftLeft(63), BigInteger.ONE.shiftLeft(63).add(BigInteger.ONE),
                uint64Max.subtract(BigInteger.ONE), uint64Max));
        return cases;
    }

    private static long[] expectedCounts(Case c) {
        long[] counts = new long[c.nbins];
        BigInteger span = c.right.subtract(c.left);
        BigInteger nbins = BigInteger.valueOf(c.nbins);
        for (BigInteger value : c.values) {
            int bin;
            if (value.compareTo(c.left) < 0) {
                bin = 0;
            } else if (value.compareTo(c.right) >= 0) {
                bin = c.nbins - 1;
            } else {
                bin = value.subtract(c.left).multiply(nbins).divide(span).intValueExact();
            }
            counts[bin]++;
        }
        return counts;
    }

    private static long[] histogram(INDArray input, INDArray range, int nbins) {
        INDArray out = Nd4j.create(DataType.LONG, nbins);
        Nd4j.exec(DynamicCustomOp.builder("histogram_fixed_width")
                .addInputs(input, range, Nd4j.scalar(DataType.INT, nbins))
                .addOutputs(out)
                .build());
        long[] counts = new long[nbins];
        for (int i = 0; i < nbins; i++) counts[i] = out.getLong(i);
        return counts;
    }

    /** An integer array holding each value's two's-complement word (UINT64 words above 2^63 included). */
    private static INDArray words(DataType type, BigInteger... values) {
        INDArray out = Nd4j.create(type, values.length);
        for (int i = 0; i < values.length; i++) out.data().put(i, values[i].longValue());
        return out;
    }

    private static INDArray floats(DataType type, BigInteger... values) {
        double[] doubles = new double[values.length];
        for (int i = 0; i < values.length; i++) doubles[i] = values[i].doubleValue();
        return Nd4j.createFromArray(doubles).castTo(type);
    }

    private static BigInteger[] range(int from, int toInclusive) {
        BigInteger[] out = new BigInteger[toInclusive - from + 1];
        for (int i = 0; i < out.length; i++) out[i] = big(from + i);
        return out;
    }

    private static BigInteger big(long value) {
        return BigInteger.valueOf(value);
    }
}
