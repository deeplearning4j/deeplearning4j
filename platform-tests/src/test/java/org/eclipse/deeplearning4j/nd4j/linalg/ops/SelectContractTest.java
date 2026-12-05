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
import org.nd4j.linalg.api.ops.impl.controlflow.Select;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * select(cond, x, y) copies x where cond is true and y elsewhere, bit for bit: x, y and the output share one shape and
 * one type. cond holds either one flag per element (x's shape) or one flag per x.sizeAt(0) slice, read in cond's own
 * logical C order; a scalar x takes a single flag. Every operand is read through its own strides, so F-order arrays
 * and views select the right elements.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class SelectContractTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.INT, DataType.LONG, DataType.BOOL
    };

    /** Distinct values of the type in C order: 1..n for numbers (negated when negate), alternating for BOOL. */
    private static INDArray values(DataType type, boolean negate, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        double[] v = new double[(int) n];
        for (int i = 0; i < v.length; i++) {
            v[i] = type == DataType.BOOL ? ((i % 3 == 0) != negate ? 1 : 0) : (negate ? -(i + 1) : i + 1);
        }
        INDArray flat = Nd4j.createFromArray(v).castTo(type);
        return shape.length == 0 ? flat.reshape() : flat.reshape('c', shape);
    }

    /** A boolean condition of the shape, true at the positions the seed picks. */
    private static INDArray condition(long seed, long... shape) {
        Nd4j.getRandom().setSeed(seed);
        INDArray random = shape.length == 0 ? Nd4j.rand(DataType.FLOAT, 1).reshape() : Nd4j.rand(DataType.FLOAT, shape);
        return random.gt(0.5);
    }

    private static double[] flat(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    /** The selection in x's C order, cond read per element or per dim-0 slice. */
    private static double[] expected(INDArray cond, INDArray x, INDArray y, boolean perElement) {
        double[] c = flat(cond), xs = flat(x), ys = flat(y);
        long slice = x.rank() == 0 ? 1 : x.length() / x.size(0);
        double[] out = new double[xs.length];
        for (int i = 0; i < out.length; i++) {
            boolean flag = (perElement ? c[i] : c[(int) (i / slice)]) != 0;
            out[i] = flag ? xs[i] : ys[i];
        }
        return out;
    }

    private static INDArray select(INDArray cond, INDArray x, INDArray y, INDArray z) {
        Nd4j.exec(new Select(new INDArray[]{cond, x, y}, new INDArray[]{z}));
        return z;
    }

    private static void assertSelects(String label, INDArray cond, INDArray x, INDArray y, INDArray z,
                                      boolean perElement) {
        double[] expected = expected(cond, x, y, perElement);
        select(cond, x, y, z);
        assertEquals(x.dataType(), z.dataType(), label + ": output type");
        assertArrayEquals(x.shape(), z.shape(), label + ": output shape");
        assertArrayEquals(expected, flat(z), 0.0, label);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPerElementCondition(Nd4jBackend backend) {
        for (DataType type : TYPES) {
            INDArray x = values(type, false, 3, 4, 5);
            INDArray y = values(type, true, 3, 4, 5);
            assertSelects(type + " per element", condition(1, 3, 4, 5), x, y, Nd4j.create(type, 3, 4, 5), true);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSliceCondition(Nd4jBackend backend) {
        for (DataType type : TYPES) {
            INDArray x = values(type, false, 4, 3, 2);
            INDArray y = values(type, true, 4, 3, 2);
            assertSelects(type + " [4] condition", condition(2, 4), x, y, Nd4j.create(type, 4, 3, 2), false);
            // A [2, 2] condition holds the four flags in its C order.
            assertSelects(type + " [2, 2] condition", condition(3, 2, 2), x, y, Nd4j.create(type, 4, 3, 2), false);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRankOneWithReshapedCondition(Nd4jBackend backend) {
        // cond [5, 1] is not x's shape, so it holds one flag per dim-0 slice: one per element of x [5].
        INDArray x = values(DataType.FLOAT, false, 5);
        INDArray y = values(DataType.FLOAT, true, 5);
        INDArray cond = Nd4j.createFromArray(true, false, false, true, true).reshape(5, 1);
        assertSelects("rank 1", cond, x, y, Nd4j.create(DataType.FLOAT, 5), false);
        assertArrayEquals(new double[]{1, -2, -3, 4, 5}, flat(select(cond, x, y, Nd4j.create(DataType.FLOAT, 5))), 0.0);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testScalar(Nd4jBackend backend) {
        for (DataType type : TYPES) {
            INDArray x = values(type, false);
            INDArray y = values(type, true);
            assertSelects(type + " scalar true", Nd4j.scalar(true), x, y, Nd4j.create(type), true);
            assertSelects(type + " scalar false", Nd4j.scalar(false), x, y, Nd4j.create(type), true);
        }
        // A [1, 3] x is one slice: a scalar flag selects all of it.
        INDArray x = values(DataType.DOUBLE, false, 1, 3);
        INDArray y = values(DataType.DOUBLE, true, 1, 3);
        assertSelects("scalar flag over [1, 3]", Nd4j.scalar(false), x, y, Nd4j.create(DataType.DOUBLE, 1, 3), false);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testStridedOperands(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.LONG}) {
            // F-order x and output, a C-order y and condition, and a stepped view of a larger x.
            INDArray x = values(type, false, 3, 4).dup('f');
            INDArray y = values(type, true, 3, 4);
            INDArray z = Nd4j.create(type, new long[]{3, 4}, 'f');
            assertSelects(type + " F order", condition(4, 3, 4).dup('f'), x, y, z, true);

            INDArray big = values(type, false, 6, 8);
            INDArray view = big.get(NDArrayIndex.interval(0, 2, 6), NDArrayIndex.interval(1, 2, 8));
            assertSelects(type + " view", condition(5, 3), view, y, Nd4j.create(type, 3, 4), false);
            INDArray zView = Nd4j.create(type, 6, 8).get(NDArrayIndex.interval(1, 2, 6), NDArrayIndex.interval(0, 2, 8));
            assertSelects(type + " view output", condition(6, 3, 4), x, y, zView, true);
        }
    }


    /** Independent scalar oracle, not an eager-device result that can share the bug. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRepeatedDeviceVisibleSelection309(Nd4jBackend backend) {
        DataType[] types = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
                DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
                DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64, DataType.BOOL};
        for (DataType type : types) {
            try (INDArray z = Nd4j.create(type, 4, 64)) {
                for (int it = 0; it < 4; it++) {
                    boolean[] flags = new boolean[256];
                    double[] xv = new double[256], yv = new double[256], want = new double[256];
                    for (int i = 0; i < 256; i++) {
                        flags[i] = (i + it) % 3 == 0;
                        xv[i] = type == DataType.BOOL ? (i % 5 == 0 ? 1 : 0) : 1 + i % 17;
                        yv[i] = type == DataType.BOOL ? (i % 7 == 0 ? 1 : 0) : 33 + i % 19;
                        want[i] = flags[i] ? xv[i] : yv[i];
                    }
                    try (INDArray cond = Nd4j.createFromArray(flags).reshape(4, 64);
                         INDArray x = Nd4j.createFromArray(xv).reshape(4, 64).castTo(type);
                         INDArray y = Nd4j.createFromArray(yv).reshape(4, 64).castTo(type)) {
                        // A stale device output is never accidentally a correct fresh zero allocation.
                        z.assign(1);
                        select(cond, x, y, z);
                        assertArrayEquals(want, flat(z), 0.0, type + " repeated selection " + it);
                    }
                }
            }
        }
    }

    /**
     * select.cpp's DECLARE_TYPES(select) allows input 0 (the condition) to be ANY type, the
     * same convention where.cpp uses; _whereElementWise dispatches `cond != (C)0` in the
     * condition's own storage type on both CPU and CUDA, so a non-BOOL condition is read raw,
     * never truncated/cast into BOOL first. NaN compares unequal to 0 (truthy); -0.0 compares
     * equal to 0 (falsy), matching IEEE-754 float equality exactly.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNumericConditionIncludingNanAndNegativeZero(Nd4jBackend backend) {
        float[] floatCond = {0.0f, -0.0f, 1.0f, -1.0f, Float.NaN, Float.POSITIVE_INFINITY,
                Float.NEGATIVE_INFINITY, Float.MIN_VALUE};
        INDArray cond = Nd4j.createFromArray(floatCond);
        INDArray x = values(DataType.DOUBLE, false, floatCond.length);
        INDArray y = values(DataType.DOUBLE, true, floatCond.length);
        double[] xs = flat(x), ys = flat(y);
        double[] expected = new double[floatCond.length];
        for (int i = 0; i < floatCond.length; i++) expected[i] = (floatCond[i] != 0.0f) ? xs[i] : ys[i];
        assertArrayEquals(expected, flat(select(cond, x, y, Nd4j.create(DataType.DOUBLE, floatCond.length))),
                0.0, "FLOAT condition with NaN/-0.0/Inf");

        // An integer condition exercises the same dispatch in a different storage type C.
        int[] intCond = {0, 1, -1, Integer.MIN_VALUE, Integer.MAX_VALUE};
        INDArray intCondition = Nd4j.createFromArray(intCond);
        INDArray x2 = values(DataType.FLOAT, false, intCond.length);
        INDArray y2 = values(DataType.FLOAT, true, intCond.length);
        double[] xs2 = flat(x2), ys2 = flat(y2);
        double[] expected2 = new double[intCond.length];
        for (int i = 0; i < intCond.length; i++) expected2[i] = (intCond[i] != 0) ? xs2[i] : ys2[i];
        assertArrayEquals(expected2, flat(select(intCondition, x2, y2, Nd4j.create(DataType.FLOAT, intCond.length))),
                0.0, "INT condition");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRejectsMismatchedOperands(Nd4jBackend backend) {
        INDArray x = values(DataType.FLOAT, false, 3, 4);
        INDArray z = Nd4j.create(DataType.FLOAT, 3, 4);
        assertThrows(RuntimeException.class, () -> select(condition(7, 3, 4), x, values(DataType.DOUBLE, true, 3, 4), z),
                "x and y of different types");
        assertThrows(RuntimeException.class, () -> select(condition(7, 3, 4), x, values(DataType.FLOAT, true, 4, 3), z),
                "y of another shape");
        assertThrows(RuntimeException.class, () -> select(condition(7, 4), x, values(DataType.FLOAT, true, 3, 4), z),
                "a condition with neither x's shape nor one flag per slice");
    }
}
