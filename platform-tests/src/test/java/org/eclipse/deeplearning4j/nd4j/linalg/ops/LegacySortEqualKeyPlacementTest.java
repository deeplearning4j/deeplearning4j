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
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySort;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTad;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

/**
 * A sort is a move: every output element is one input element's bit pattern, so where the equal-comparing keys
 * land -- {@code -0} beside {@code +0}, NaNs with different payloads -- is observable and must be bit-exact on every
 * backend. The order is the composite (key, original index) order of ops/declarable/helpers/top_k.h's
 * legacySortComesBefore: NaN ranks like +infinity in either direction, and a tie (equal keys, or two NaNs) keeps
 * the original logical index order in BOTH directions.
 * <p>
 * CPU sorts floating keys with std::stable_sort over that comparator (ops/impl/specials_single.hpp
 * sortInLegacyOrder), which is this order. CUDA's single-operand sort (legacy/cuda/NativeOps_sort.cu sort) ran the
 * plain bitonic kernels, which broke a tie by the elements' CURRENT positions
 * (loops/cuda/specials/bitonicSortStep.cu bitonicSortStepKernel, bitonicArbitraryStep.cu bitonicArbitraryStepKernel):
 * a bitonic network is not stable, so equal-comparing keys came out permuted. The paired sorts already carry the
 * original index ({@code vidx}). Lengths 1024 (a power of two: bitonicSortStep) and 1000 (bitonicArbitraryStep)
 * reach both CUDA networks; dense, rank-2 and stepped-view inputs; the declarable op and the in-place
 * {@link Nd4j#sort(INDArray, boolean)}. The TAD sort (oesTad.cu, adjacent exchanges only) is the control.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class LegacySortEqualKeyPlacementTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    /** 1024 runs CUDA's bitonicSortStep (a power of two), 1000 its bitonicArbitraryStep. */
    private static final int[] LENGTHS = {1024, 1000};
    /** HALF bit patterns of -2, -1, +0, 1, 2. */
    private static final long[] HALF_SMALL_INTEGERS = {0xC000L, 0xBC00L, 0x0000L, 0x3C00L, 0x4000L};

    private enum Layout { DENSE, MATRIX, STEPPED }

    /** One key: its value for the order (NaN for every NaN) and its exact bit pattern. */
    private static final class Key {
        final double value;
        final long bits;
        Key(double value, long bits) { this.value = value; this.bits = bits; }
    }

    private static long bitsOf(DataType type, int v) {
        switch (type) {
            case DOUBLE: return Double.doubleToRawLongBits(v);
            case FLOAT: return Float.floatToRawIntBits(v) & 0xFFFFFFFFL;
            case BFLOAT16: return (Float.floatToRawIntBits(v) >>> 16) & 0xFFFFL;
            case HALF: return HALF_SMALL_INTEGERS[v + 2];
            default: throw new IllegalArgumentException("not a float storage type: " + type);
        }
    }

    private static long negativeZero(DataType type) {
        switch (type) {
            case DOUBLE: return Long.MIN_VALUE;
            case FLOAT: return 0x80000000L;
            default: return 0x8000L;
        }
    }

    /** A quiet NaN carrying {@code payload} (1 .. 63) in its low mantissa bits. */
    private static long quietNaN(DataType type, int payload) {
        switch (type) {
            case DOUBLE: return 0x7FF8000000000000L | payload;
            case FLOAT: return 0x7FC00000L | payload;
            case HALF: return 0x7E00L | payload;
            default: return 0x7FC0L | payload;
        }
    }

    /** Key j: a NaN with its own payload, -0, or a small duplicate value (+0 among them), so every run of
     *  equal-comparing keys holds distinct bit patterns at distinct original positions. */
    private static Key key(DataType type, int j) {
        if (j % 11 == 0) return new Key(Double.NaN, quietNaN(type, 1 + (j / 11) % 63));
        if (j % 17 == 0) return new Key(0.0, negativeZero(type));
        int v = (j * 7) % 5 - 2;
        return new Key(v, bitsOf(type, v));
    }

    /** top_k.h legacySortComesBefore, stated over the Java keys. */
    private static boolean comesBefore(Key a, int ia, Key b, int ib, boolean descending) {
        boolean an = Double.isNaN(a.value), bn = Double.isNaN(b.value);
        if (an != bn) return descending ? an : bn;
        if (!an && a.value != b.value) return descending ? a.value > b.value : a.value < b.value;
        return ia < ib;
    }

    private static long[] expectedBits(Key[] keys, boolean descending) {
        Integer[] order = new Integer[keys.length];
        for (int i = 0; i < order.length; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> a.equals(b) ? 0 : comesBefore(keys[a], a, keys[b], b, descending) ? -1 : 1);
        long[] bits = new long[keys.length];
        for (int i = 0; i < bits.length; i++) bits[i] = keys[order[i]].bits;
        return bits;
    }

    private static DataType wordType(DataType type) {
        return type == DataType.DOUBLE ? DataType.INT64 : type == DataType.FLOAT ? DataType.INT32 : DataType.UINT16;
    }

    /** An array of {@code type} and {@code shape} holding exactly {@code bits} in C order. */
    private static INDArray fromBits(DataType type, long[] bits, long... shape) {
        INDArray raw;
        if (type == DataType.DOUBLE) {
            raw = Nd4j.createFromArray(bits);
        } else if (type == DataType.FLOAT) {
            int[] words = new int[bits.length];
            for (int i = 0; i < words.length; i++) words[i] = (int) bits[i];
            raw = Nd4j.createFromArray(words);
        } else {
            raw = Nd4j.createFromArray(bits).castTo(DataType.UINT16);
        }
        INDArray out = Nd4j.create(type, shape);
        Nd4j.exec(new BitCast(raw.reshape(shape), type, out));
        return out;
    }

    /** The bit patterns of {@code a}, in its logical C order. */
    private static long[] toBits(INDArray a) {
        INDArray dense = a.dup('c');
        DataType word = wordType(a.dataType());
        INDArray words = Nd4j.create(word, dense.shape());
        Nd4j.exec(new BitCast(dense, word, words));
        long[] out = words.reshape(words.length()).castTo(DataType.INT64).toLongVector();
        long mask = word == DataType.INT64 ? -1L : word == DataType.INT32 ? 0xFFFFFFFFL : 0xFFFFL;
        for (int i = 0; i < out.length; i++) out[i] &= mask;
        return out;
    }

    /** The input under test and, for a stepped view, its parent (else null). */
    private static INDArray[] input(DataType type, long[] bits, Layout layout) {
        int n = bits.length;
        switch (layout) {
            case DENSE: return new INDArray[]{fromBits(type, bits, n), null};
            case MATRIX: return new INDArray[]{fromBits(type, bits, 2, n / 2), null};
            default: {
                long[] parentBits = new long[2 * n];
                for (int i = 0; i < n; i++) {
                    parentBits[2 * i] = bits[i];
                    parentBits[2 * i + 1] = bitsOf(type, 1);
                }
                INDArray parent = fromBits(type, parentBits, 2L * n);
                return new INDArray[]{parent.get(NDArrayIndex.interval(0, 2, 2L * n)), parent};
            }
        }
    }

    private static void assertBetweenUntouched(DataType type, INDArray parent, String label) {
        long[] parentBits = toBits(parent);
        for (int i = 1; i < parentBits.length; i += 2)
            if (parentBits[i] != bitsOf(type, 1))
                throw new AssertionError(label + ": the sort wrote element " + i + " between the view's elements");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void fullSortPlacesEqualKeysInOriginalOrder(Nd4jBackend backend) {
        for (DataType type : FLOATS) for (int n : LENGTHS) for (boolean descending : new boolean[]{false, true})
            for (Layout layout : Layout.values()) {
                Key[] keys = new Key[n];
                long[] bits = new long[n];
                for (int j = 0; j < n; j++) { keys[j] = key(type, j); bits[j] = keys[j].bits; }
                long[] expected = expectedBits(keys, descending);
                String label = type + " n=" + n + (descending ? " descending " : " ascending ") + layout;

                INDArray[] op = input(type, bits, layout);
                INDArray sorted = Nd4j.exec(new LegacySort(op[0], descending))[0];
                Nd4j.getExecutioner().commit();
                assertArrayEquals(expected, toBits(sorted), label + ": legacy_sort");

                INDArray[] inPlace = input(type, bits, layout);
                Nd4j.sort(inPlace[0], !descending);
                Nd4j.getExecutioner().commit();
                assertArrayEquals(expected, toBits(inPlace[0]), label + ": Nd4j.sort in place");
                if (inPlace[1] != null) assertBetweenUntouched(type, inPlace[1], label + ": Nd4j.sort in place");
            }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void tadSortPlacesEqualKeysInOriginalOrderPerRow(Nd4jBackend backend) {
        int rows = 2;
        for (DataType type : FLOATS) for (int n : LENGTHS) for (boolean descending : new boolean[]{false, true}) {
            long[] bits = new long[rows * n];
            long[] expected = new long[rows * n];
            for (int r = 0; r < rows; r++) {
                Key[] keys = new Key[n];
                for (int j = 0; j < n; j++) { keys[j] = key(type, j + 3 * r); bits[r * n + j] = keys[j].bits; }
                System.arraycopy(expectedBits(keys, descending), 0, expected, r * n, n);
            }
            String label = type + " rows=" + rows + " n=" + n + (descending ? " descending" : " ascending");
            INDArray sorted = Nd4j.exec(new LegacySortTad(fromBits(type, bits, rows, n), descending, 1))[0];
            Nd4j.getExecutioner().commit();
            assertArrayEquals(expected, toBits(sorted), label + ": legacy_sort_tad");
        }
    }

    /**
     * The in-place TAD sort over a multi-axis TAD whose memory order runs against its logical order: a [2, 8, 16]
     * view of a dense [16, 8, 2] base (permute 2, 1, 0), sorted over dims {1, 2}. Within a TAD, logical position
     * p = 16i + j sits at offset 2i + 16j, so logical neighbours p = 15 and p = 16 lie at offsets 240 and 2. CPU sorts
     * each TAD in logical order with std::stable_sort; CUDA's odd-even TAD kernel (oesTad.cu) must break a tie by
     * those logical positions, never by the offsets, or two equal keys are exchanged.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void tadSortOfAPermutedMultiAxisViewPlacesEqualKeysInOriginalOrder(Nd4jBackend backend) {
        final int tads = 2, rows = 8, cols = 16, n = rows * cols;
        for (DataType type : FLOATS) for (boolean descending : new boolean[]{false, true}) {
            long[] baseBits = new long[tads * n];
            long[] expected = new long[tads * n];
            for (int r = 0; r < tads; r++) {
                Key[] keys = new Key[n];
                for (int p = 0; p < n; p++) {
                    keys[p] = key(type, p + 3 * r);
                    int i = p / cols, j = p % cols;
                    baseBits[(j * rows + i) * tads + r] = keys[p].bits;
                }
                System.arraycopy(expectedBits(keys, descending), 0, expected, r * n, n);
            }
            String label = type + " permuted [2, 8, 16] view over {1, 2}" + (descending ? " descending" : " ascending");
            INDArray view = fromBits(type, baseBits, cols, rows, tads).permute(2, 1, 0);
            Nd4j.getNDArrayFactory().sort(view, descending, 1, 2);
            Nd4j.getExecutioner().commit();
            assertArrayEquals(expected, toBits(view), label + ": in-place TAD sort");
        }
    }
}
