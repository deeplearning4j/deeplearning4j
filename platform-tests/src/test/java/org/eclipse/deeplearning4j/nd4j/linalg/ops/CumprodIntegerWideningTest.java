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
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumProd;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * cumprod, cumprod_bp and cumprod_bp_scan admit every integer storage, as cumsum does (cumprod.cpp descriptors). An
 * integer cumprod wraps modulo 2^w, and cumprod_bp's division-free P*S composition is exact in that ring, zeros
 * included: dL/dx_k = sum over the outputs i whose product holds x_k of g_i times the product of every OTHER x_j that
 * output holds. Expected values come from Java long arithmetic (exact modulo 2^64), narrowed to the storage width.
 */
@NativeTag
public class CumprodIntegerWideningTest extends BaseNd4jTestWithBackends {

    private static final DataType[] INTEGER_TYPES = {DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
            DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64};

    public static Stream<Arguments> integerTypes() {
        return configs().flatMap(backend -> Arrays.stream(INTEGER_TYPES).map(type -> Arguments.of(backend.get()[0], type)));
    }

    @ParameterizedTest
    @MethodSource("integerTypes")
    public void cumprodWrapsModuloStorageWidth(Nd4jBackend backend, DataType type) {
        long[] powersOfTwo = new long[34];
        Arrays.fill(powersOfTwo, 2);
        powersOfTwo[33] = 3;
        long[][] inputs = {{max(type), max(type), 3, max(type), 7}, {5, -3, 0, 9, max(type)}, powersOfTwo};
        for (long[] raw : inputs) {
            long[] values = narrowAll(raw, type);
            for (boolean exclusive : new boolean[] {false, true}) {
                for (boolean reverse : new boolean[] {false, true}) {
                    INDArray out = Nd4j.create(type, values.length);
                    Nd4j.exec(new CumProd(of(values, type), out, exclusive, reverse, 0));
                    assertArrayEquals(prefixProducts(values, exclusive, reverse, type), longs(out),
                            "cumprod " + type + " " + Arrays.toString(values) + " exclusive=" + exclusive
                                    + " reverse=" + reverse);
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("integerTypes")
    public void cumprodBpIsTheExactRingGradient(Nd4jBackend backend, DataType type) {
        // Zeros in x (one, then two) are where a division-based gradient would be undefined.
        long[][] xs = {{max(type), 3, max(type), 5, 7}, {4, 0, 6, -5, 3}, {0, 2, 0, 9, max(type)}};
        long[] gradient = narrowAll(new long[] {max(type), -2, 3, max(type), 11}, type);
        for (long[] raw : xs) {
            long[] x = narrowAll(raw, type);
            for (boolean exclusive : new boolean[] {false, true}) {
                for (boolean reverse : new boolean[] {false, true}) {
                    INDArray out = Nd4j.create(type, x.length);
                    Nd4j.exec(new CumProdBp(of(x, type), of(gradient, type), out, exclusive, reverse, 0));
                    assertArrayEquals(ringGradient(x, gradient, exclusive, reverse, type), longs(out),
                            "cumprod_bp " + type + " x=" + Arrays.toString(x) + " exclusive=" + exclusive
                                    + " reverse=" + reverse);
                }
            }
        }
    }

    /**
     * Mixed float pairs, BF16 against HALF in particular: the shape function allocates dL/dx (and cumprod_bp_scan's S) in
     * x's dtype, the composition runs in the ADR-0166 join of the two dtypes (HALF v BF16 = FLOAT32), and the only store
     * into the output casts. So the allocated dtype is x's, matching the Java side's calculateOutputDataTypes, and the
     * values equal the same op run in the join type, then cast to x's dtype once.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mixedFloatPairsAllocateAndWriteXsDtype(Nd4jBackend backend) {
        DataType[][] pairs = {
                {DataType.BFLOAT16, DataType.HALF, DataType.FLOAT},
                {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT},
                {DataType.BFLOAT16, DataType.FLOAT, DataType.FLOAT},
                {DataType.FLOAT, DataType.BFLOAT16, DataType.FLOAT},
                {DataType.HALF, DataType.FLOAT, DataType.FLOAT},
                {DataType.FLOAT, DataType.HALF, DataType.FLOAT},
                {DataType.DOUBLE, DataType.BFLOAT16, DataType.DOUBLE},
                {DataType.BFLOAT16, DataType.DOUBLE, DataType.DOUBLE}};
        // Dyadic values, exact in every float type: FLOAT products and sums of these stay exact, so the cast to x's dtype
        // is the only rounding. The zero is where a division-based gradient would be undefined.
        double[] xValues = {2, -0.5, 0, 3, 1.5};
        double[] gValues = {1, -2, 0.25, 3, 0.5};
        for (DataType[] pair : pairs) {
            DataType xType = pair[0];
            DataType gType = pair[1];
            DataType join = pair[2];
            INDArray x = Nd4j.createFromArray(xValues).castTo(xType);
            INDArray g = Nd4j.createFromArray(gValues).castTo(gType);
            for (boolean exclusive : new boolean[] {false, true}) {
                for (boolean reverse : new boolean[] {false, true}) {
                    String where = "x=" + xType + " g=" + gType + " exclusive=" + exclusive + " reverse=" + reverse;
                    for (String opName : new String[] {"cumprod_bp", "cumprod_bp_scan"}) {
                        INDArray out = runBp(opName, x, g, exclusive, reverse);
                        assertEquals(xType, out.dataType(), opName + " allocates x's dtype: " + where);
                        INDArray inJoin = runBp(opName, x.castTo(join), g.castTo(join), exclusive, reverse).castTo(xType);
                        assertArrayEquals(inJoin.toDoubleVector(), out.toDoubleVector(), 0.0,
                                opName + " equals the join-type run cast once: " + where);
                    }
                    List<DataType> javaTypes = new CumProdBp(x, g, null, exclusive, reverse, 0)
                            .calculateOutputDataTypes(Arrays.asList(xType, gType));
                    assertEquals(xType, javaTypes.get(0), "CumProdBp.calculateOutputDataTypes: " + where);
                    double[] exact = ringGradient(xValues, gValues, exclusive, reverse);
                    assertArrayEquals(Nd4j.createFromArray(exact).castTo(xType).toDoubleVector(),
                            runBp("cumprod_bp", x, g, exclusive, reverse).toDoubleVector(), 0.0,
                            "cumprod_bp equals the exact gradient cast to x's dtype: " + where);
                }
            }
        }
    }

    /** cumprod_bp or cumprod_bp_scan over axis 0, the output allocated by the op's own shape function. */
    private static INDArray runBp(String opName, INDArray x, INDArray g, boolean exclusive, boolean reverse) {
        DynamicCustomOp op = DynamicCustomOp.builder(opName)
                .addInputs(x, g)
                .addIntegerArguments(exclusive ? 1 : 0, reverse ? 1 : 0, 0)
                .build();
        return Nd4j.exec(op)[0];
    }

    private static double[] ringGradient(double[] x, double[] g, boolean exclusive, boolean reverse) {
        double[] out = new double[x.length];
        for (int k = 0; k < x.length; k++) {
            double sum = 0;
            for (int i = 0; i < x.length; i++) {
                if (!holds(i, k, exclusive, reverse)) continue;
                double product = g[i];
                for (int j = 0; j < x.length; j++) {
                    if (j != k && holds(i, j, exclusive, reverse)) product *= x[j];
                }
                sum += product;
            }
            out[k] = sum;
        }
        return out;
    }

    /** Whether output i's product holds x_k: k at or before i in the scan direction (strictly before when exclusive). */
    private static boolean holds(int i, int k, boolean exclusive, boolean reverse) {
        if (reverse) return exclusive ? k > i : k >= i;
        return exclusive ? k < i : k <= i;
    }

    private static long[] prefixProducts(long[] x, boolean exclusive, boolean reverse, DataType type) {
        long[] out = new long[x.length];
        for (int i = 0; i < x.length; i++) {
            long product = 1;
            for (int k = 0; k < x.length; k++) {
                if (holds(i, k, exclusive, reverse)) product *= x[k];
            }
            out[i] = narrow(product, type);
        }
        return out;
    }

    private static long[] ringGradient(long[] x, long[] g, boolean exclusive, boolean reverse, DataType type) {
        long[] out = new long[x.length];
        for (int k = 0; k < x.length; k++) {
            long sum = 0;
            for (int i = 0; i < x.length; i++) {
                if (!holds(i, k, exclusive, reverse)) continue;
                long product = g[i];
                for (int j = 0; j < x.length; j++) {
                    if (j != k && holds(i, j, exclusive, reverse)) product *= x[j];
                }
                sum += product;
            }
            out[k] = narrow(sum, type);
        }
        return out;
    }

    private static INDArray of(long[] values, DataType type) {
        INDArray out = Nd4j.create(type, values.length);
        // Each value is already in the type's range; putting it through the buffer keeps UINT64 words above 2^63.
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
            case UBYTE:
                return 8;
            case SHORT:
            case UINT16:
                return 16;
            case INT:
            case UINT32:
                return 32;
            default:
                return 64;
        }
    }

    private static boolean unsigned(DataType type) {
        return type == DataType.UBYTE || type == DataType.UINT16 || type == DataType.UINT32 || type == DataType.UINT64;
    }

    private static long max(DataType type) {
        int bits = bitsOf(type);
        if (bits == 64) return unsigned(type) ? -1L : Long.MAX_VALUE;
        return unsigned(type) ? (1L << bits) - 1 : (1L << (bits - 1)) - 1;
    }

    /** v modulo 2^w in the type's range (UINT64 keeps the raw word in a Java long). */
    private static long narrow(long v, DataType type) {
        int bits = bitsOf(type);
        if (bits == 64) return v;
        if (unsigned(type)) return v & ((1L << bits) - 1);
        return (v << (64 - bits)) >> (64 - bits);
    }
}
