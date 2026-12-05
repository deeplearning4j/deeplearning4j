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
import org.nd4j.linalg.api.ops.impl.scatter.ScatterAdd;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterMul;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNdAdd;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterSub;
import org.nd4j.linalg.api.ops.impl.shape.ConfusionMatrix;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumSum;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MergeAddOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Integer accumulation outside the reductions wraps modulo the storage width 2^w: cumsum, scatter_add / sub / mul,
 * scatter_nd_add, confusion_matrix weights, bincount weights and mergeadd. Native runs each integer fold in
 * AggregateType's unsigned twin (math/WrappingArithmetic.h), so an overflowing step is defined; the result is the one
 * two's-complement wrapping always produced. Every input overflows the signed accumulator or the storage type
 * (UINT16 * UINT16 overflows int, the type a 16-bit product promotes to), and every expected value is the exact result
 * modulo 2^w computed in Java long arithmetic.
 */
@NativeTag
public class SignedIntegerAccumulationWrapTest extends BaseNd4jTestWithBackends {

    private static final DataType[] SIGNED_TYPES = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG};

    public static Stream<Arguments> signedTypes() {
        return configs().flatMap(backend -> Arrays.stream(SIGNED_TYPES).map(type -> Arguments.of(backend.get()[0], type)));
    }

    public static Stream<Arguments> productTypes() {
        return configs().flatMap(backend -> Stream.of(DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
                DataType.UINT16).map(type -> Arguments.of(backend.get()[0], type)));
    }

    @ParameterizedTest
    @MethodSource("signedTypes")
    public void cumsumWraps(Nd4jBackend backend, DataType type) {
        long[] values = {max(type), max(type), 5, min(type), -9, min(type)};
        for (boolean exclusive : new boolean[] {false, true}) {
            for (boolean reverse : new boolean[] {false, true}) {
                INDArray out = Nd4j.create(type, values.length);
                Nd4j.exec(new CumSum(of(values, type), out, exclusive, reverse, 0));
                assertArrayEquals(prefixSums(values, exclusive, reverse, type), longs(out),
                        "cumsum " + type + " exclusive=" + exclusive + " reverse=" + reverse);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("signedTypes")
    public void scatterAddAndSubWrap(Nd4jBackend backend, DataType type) {
        long[] ref = {max(type), min(type), 3};
        long[][] indexSets = {{0, 0, 1, 1}, {0, 1, 2, 0}, {0, 1}};
        long[][] updateSets = {{max(type), 5, -1, min(type)}, {max(type), -1, min(type), max(type)}, {1, -1}};
        for (int s = 0; s < indexSets.length; s++) {
            long[] indices = indexSets[s];
            long[] updates = updateSets[s];
            String context = type + " indices " + Arrays.toString(indices);
            INDArray added = Nd4j.exec(new ScatterAdd(of(ref, type), Nd4j.createFromArray(indices), of(updates, type)))[0];
            assertArrayEquals(scattered(ref, indices, updates, type, Op.ADD), longs(added), "scatter_add " + context);
            INDArray subtracted = Nd4j.exec(new ScatterSub(of(ref, type), Nd4j.createFromArray(indices),
                    of(updates, type)))[0];
            assertArrayEquals(scattered(ref, indices, updates, type, Op.SUB), longs(subtracted), "scatter_sub " + context);
        }
    }

    @ParameterizedTest
    @MethodSource("productTypes")
    public void scatterMulWraps(Nd4jBackend backend, DataType type) {
        long[] ref = {max(type), 3, max(type)};
        long[][] indexSets = {{0, 0, 1}, {0, 1, 2}};
        long[][] updateSets = {{max(type), max(type), 7}, {max(type), max(type), max(type)}};
        for (int s = 0; s < indexSets.length; s++) {
            long[] indices = indexSets[s];
            long[] updates = updateSets[s];
            INDArray product = Nd4j.exec(new ScatterMul(of(ref, type), Nd4j.createFromArray(indices), of(updates, type)))[0];
            assertArrayEquals(scattered(ref, indices, updates, type, Op.MUL), longs(product),
                    "scatter_mul " + type + " indices " + Arrays.toString(indices));
        }
    }

    @ParameterizedTest
    @MethodSource("signedTypes")
    public void scatterNdAddWraps(Nd4jBackend backend, DataType type) {
        long[] ref = {max(type), min(type)};
        long[] rows = {0, 0, 1, 1, 0};
        long[] updates = {max(type), 2, min(type), -1, max(type)};
        long[][] indices = new long[rows.length][1];
        for (int k = 0; k < rows.length; k++) indices[k][0] = rows[k];
        INDArray result = Nd4j.exec(new ScatterNdAdd(of(ref, type), Nd4j.createFromArray(indices), of(updates, type)))[0];
        assertArrayEquals(scattered(ref, rows, updates, type, Op.ADD), longs(result), "scatter_nd_add " + type);
    }

    @ParameterizedTest
    @MethodSource("signedTypes")
    public void confusionMatrixWeightsWrap(Nd4jBackend backend, DataType type) {
        long[] labels = {0, 0, 1, 1, 0, 1};
        long[] predictions = {0, 0, 1, 0, 0, 1};
        long[] weights = {max(type), max(type), -1, min(type), 7, min(type)};
        long[] expected = new long[4];
        for (int k = 0; k < labels.length; k++) expected[(int) (labels[k] * 2 + predictions[k])] += weights[k];
        for (int i = 0; i < expected.length; i++) expected[i] = narrow(expected[i], type);
        INDArray matrix = Nd4j.exec(new ConfusionMatrix(Nd4j.createFromArray(labels), Nd4j.createFromArray(predictions),
                of(weights, type), 2, type))[0];
        assertEquals(type, matrix.dataType(), "confusion_matrix output type");
        assertArrayEquals(expected, longs(matrix), "confusion_matrix " + type);
    }

    @ParameterizedTest
    @MethodSource("signedTypes")
    public void bincountWeightsWrap(Nd4jBackend backend, DataType type) {
        long[] values = {0, 0, 1, 2, 0, 2};
        long[] weights = {max(type), max(type), -1, min(type), 3, min(type)};
        long[] expected = new long[3];
        for (int k = 0; k < values.length; k++) expected[(int) values[k]] += weights[k];
        for (int i = 0; i < expected.length; i++) expected[i] = narrow(expected[i], type);
        INDArray sums = Nd4j.exec(DynamicCustomOp.builder("bincount")
                .addInputs(Nd4j.createFromArray(values), of(weights, type)).build())[0];
        assertEquals(type, sums.dataType(), "bincount output takes the weights' type");
        assertArrayEquals(expected, longs(sums), "bincount " + type + " weights");
    }

    @ParameterizedTest
    @MethodSource("signedTypes")
    public void mergeAddWraps(Nd4jBackend backend, DataType type) {
        long[][] inputs = {{max(type), min(type), -1}, {max(type), min(type), 1}, {3, -2, min(type)}};
        INDArray[] arrays = new INDArray[inputs.length];
        long[] expected = new long[inputs[0].length];
        for (int a = 0; a < inputs.length; a++) {
            arrays[a] = of(inputs[a], type);
            for (int i = 0; i < expected.length; i++) expected[i] += inputs[a][i];
        }
        for (int i = 0; i < expected.length; i++) expected[i] = narrow(expected[i], type);
        INDArray out = Nd4j.create(type, expected.length);
        Nd4j.exec(new MergeAddOp(arrays, new INDArray[] {out}));
        assertArrayEquals(expected, longs(out), "mergeadd " + type);
    }

    private enum Op { ADD, SUB, MUL }

    /** ref with every update applied in order (k ascending), each step wrapping modulo 2^w. */
    private static long[] scattered(long[] ref, long[] indices, long[] updates, DataType type, Op op) {
        long[] out = ref.clone();
        for (int k = 0; k < indices.length; k++) {
            int i = (int) indices[k];
            switch (op) {
                case ADD:
                    out[i] = narrow(out[i] + updates[k], type);
                    break;
                case SUB:
                    out[i] = narrow(out[i] - updates[k], type);
                    break;
                default:
                    out[i] = narrow(out[i] * updates[k], type);
                    break;
            }
        }
        return out;
    }

    private static long[] prefixSums(long[] values, boolean exclusive, boolean reverse, DataType type) {
        int n = values.length;
        long[] out = new long[n];
        long running = 0;
        for (int step = 0; step < n; step++) {
            int i = reverse ? n - 1 - step : step;
            if (exclusive) {
                out[i] = narrow(running, type);
                running += values[i];
            } else {
                running += values[i];
                out[i] = narrow(running, type);
            }
        }
        return out;
    }

    private static INDArray of(long[] values, DataType type) {
        return Nd4j.createFromArray(values).castTo(type);
    }

    private static long[] longs(INDArray array) {
        long[] out = new long[(int) array.length()];
        for (int i = 0; i < out.length; i++) out[i] = array.getLong(i);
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
            case LONG:
                return 64;
            default:
                throw new IllegalArgumentException("not an integer type under test: " + type);
        }
    }

    private static boolean unsigned(DataType type) {
        return type == DataType.UINT16;
    }

    private static long min(DataType type) {
        int bits = bitsOf(type);
        if (unsigned(type)) return 0;
        return bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1));
    }

    private static long max(DataType type) {
        int bits = bitsOf(type);
        if (unsigned(type)) return (1L << bits) - 1;
        return bits == 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1;
    }

    /** v modulo 2^w in the type's range: sign-extended for a signed type, zero-extended for an unsigned one. */
    private static long narrow(long v, DataType type) {
        int bits = bitsOf(type);
        if (bits == 64) return v;
        if (unsigned(type)) return v & ((1L << bits) - 1);
        return (v << (64 - bits)) >> (64 - bits);
    }
}
