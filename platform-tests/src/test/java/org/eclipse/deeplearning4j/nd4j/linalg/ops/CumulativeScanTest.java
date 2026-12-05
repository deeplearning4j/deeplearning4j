/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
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

import org.eclipse.deeplearning4j.nd4j.diagnostics.HostReadCounter;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumProd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumSum;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeFalse;

/**
 * cumsum / cumprod ({@code helpers::prefix}) against a plain-Java reference on every backend.
 *
 * <p>Inputs are integer-valued (sums) or signed powers of two (products), so FLOAT/DOUBLE/integer
 * results are exact and compared with zero tolerance. Covered: the whole-array scan of a
 * 100003-element line (many tiles of the device scan, so the cross-tile carry is exercised), every
 * axis of rank-2/3 arrays, a multi-dimension TAD, all exclusive/reverse combinations, permuted /
 * strided / F-order views as input and an F-order output, in-place execution, integer dtypes,
 * cumsum with independent input and output types, and HALF/BFLOAT16 sums that only match when
 * accumulation is wider than the storage type. On a
 * device backend the op must not read any buffer back to the host.</p>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class CumulativeScanTest extends BaseNd4jTestWithBackends {

    private static final boolean[][] MODES = {{false, false}, {true, false}, {false, true}, {true, true}};

    @Override
    public char ordering() {
        return 'c';
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Data and reference
    // ─────────────────────────────────────────────────────────────────────────

    /** Integer values in [-3, 3]: every partial sum is exact in FLOAT. */
    private static double[] sumData(int n) {
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            d[i] = ((i * 37L + 11) % 7) - 3;
        }
        return d;
    }

    /** Signed powers of two, rarely 2 or 0.5: every partial product is exact in FLOAT. */
    private static double[] productData(int n, long seed) {
        Random r = new Random(seed);
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            double u = r.nextDouble();
            d[i] = u < 0.002 ? 2.0 : u < 0.004 ? 0.5 : u < 0.1 ? -1.0 : 1.0;
        }
        return d;
    }

    /** Small integers {-1, 1, 2} for integer cumprod on short lines (no overflow). */
    private static double[] integerProductData(int n) {
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            int h = (i * 13 + 5) % 9;
            d[i] = h == 0 ? 2.0 : h == 4 ? -1.0 : 1.0;
        }
        return d;
    }

    /**
     * Reference scan over C-order logical values. {@code dims} empty: one line over the whole
     * array; otherwise one line per combination of the other coordinates, ordered by C order over
     * {@code dims} (the TAD order).
     */
    private static double[] reference(double[] in, long[] shape, long[] dims, boolean exclusive, boolean reverse,
                                      boolean product) {
        int n = in.length;
        double[] out = new double[n];
        int[][] lines;
        if (dims.length == 0) {
            lines = new int[1][n];
            for (int i = 0; i < n; i++) lines[0][i] = i;
        } else {
            boolean[] inLine = new boolean[shape.length];
            int lineLength = 1;
            for (long d : dims) {
                inLine[(int) d] = true;
                lineLength *= (int) shape[(int) d];
            }
            int numLines = n / lineLength;
            lines = new int[numLines][lineLength];
            int[] fill = new int[numLines];
            long[] coords = new long[shape.length];
            for (int idx = 0; idx < n; idx++) {
                long rem = idx;
                for (int d = shape.length - 1; d >= 0; d--) {
                    coords[d] = rem % shape[d];
                    rem /= shape[d];
                }
                int key = 0;
                for (int d = 0; d < shape.length; d++) {
                    if (!inLine[d]) key = (int) (key * shape[d] + coords[d]);
                }
                lines[key][fill[key]++] = idx;
            }
        }
        for (int[] line : lines) {
            double acc = product ? 1.0 : 0.0;
            for (int j = 0; j < line.length; j++) {
                int pos = line[reverse ? line.length - 1 - j : j];
                double next = product ? acc * in[pos] : acc + in[pos];
                out[pos] = exclusive ? acc : next;
                acc = next;
            }
        }
        return out;
    }

    /** Logical C-order values of any array or view (device op + host read of the copy). */
    private static double[] logical(INDArray a) {
        return a.castTo(DataType.DOUBLE).dup('c').reshape(a.length()).toDoubleVector();
    }

    private static void scan(boolean product, INDArray in, INDArray out, boolean exclusive, boolean reverse,
                             long... dims) {
        if (product) {
            Nd4j.exec(new CumProd(in, out, exclusive, reverse, dims));
        } else {
            Nd4j.exec(new CumSum(in, out, exclusive, reverse, dims));
        }
    }

    private static String describe(boolean product, DataType type, long[] shape, long[] dims, boolean exclusive,
                                   boolean reverse) {
        return (product ? "cumprod" : "cumsum") + " " + type + " shape=" + Arrays.toString(shape) + " dims="
                + Arrays.toString(dims) + " exclusive=" + exclusive + " reverse=" + reverse;
    }

    /** Runs the scan into a fresh output (of the given order) and checks it exactly. */
    private static void checkExact(boolean product, INDArray in, char outOrder, long[] dims, boolean exclusive,
                                   boolean reverse) {
        double[] inValues = logical(in);
        double[] expected = reference(inValues, in.shape(), dims, exclusive, reverse, product);
        try (INDArray out = Nd4j.create(in.dataType(), in.shape(), outOrder)) {
            scan(product, in, out, exclusive, reverse, dims);
            assertArrayEquals(expected, logical(out), 0.0,
                    describe(product, in.dataType(), in.shape(), dims, exclusive, reverse));
        }
    }

    /**
     * Multiples of 0.25 in [-3, 3.75]: exact in every float type, and every partial sum of up to 97 of them is
     * exact in FLOAT. {@code withNaN} puts a NaN at every 11th position (float input scanned into an integer).
     */
    private static double[] fractionalSumData(int n, boolean withNaN) {
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            d[i] = ((i * 37L + 11) % 7) - 3 + 0.25 * ((i * 5L + 1) % 4);
            if (withNaN && i % 11 == 3) d[i] = Double.NaN;
        }
        return d;
    }

    /**
     * Native's conversion of each input value into the output type (types/saturating_cast.h sd_cast): into an
     * integer a float truncates toward zero and NaN becomes 0; into a float these values are exact.
     */
    private static double[] convertedForOutput(double[] values, DataType outType) {
        if (!outType.isIntType()) return values;
        double[] converted = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            converted[i] = Double.isNaN(values[i]) ? 0.0 : (double) (long) values[i];
        }
        return converted;
    }

    private static INDArray create(double[] data, long[] shape, DataType type) {
        return Nd4j.create(data, shape, DataType.DOUBLE).castTo(type);
    }

    private static long[] allAxes(int rank) {
        long[] axes = new long[rank];
        for (int i = 0; i < rank; i++) axes[i] = i;
        return axes;
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Tests
    // ─────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testLongRankOneLine(Nd4jBackend backend) {
        int n = 100003;
        long[] shape = {n};
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (boolean product : new boolean[]{false, true}) {
                double[] data = product ? productData(n, 7) : sumData(n);
                try (INDArray in = create(data, shape, type)) {
                    for (boolean[] mode : MODES) {
                        // Whole-array overload (no axis) and the dims overload along axis 0.
                        checkExact(product, in, 'c', new long[0], mode[0], mode[1]);
                        checkExact(product, in, 'c', new long[]{0}, mode[0], mode[1]);
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testRankTwoAndThreeEveryAxis(Nd4jBackend backend) {
        long[][] shapes = {{3, 9001}, {37, 300}, {6, 33, 70}, {4, 5, 1031}};
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (long[] shape : shapes) {
                int n = (int) Arrays.stream(shape).reduce(1, (a, b) -> a * b);
                for (boolean product : new boolean[]{false, true}) {
                    double[] data = product ? productData(n, 11) : sumData(n);
                    try (INDArray in = create(data, shape, type)) {
                        for (boolean[] mode : MODES) {
                            for (long axis : allAxes(shape.length)) {
                                checkExact(product, in, 'c', new long[]{axis}, mode[0], mode[1]);
                            }
                            checkExact(product, in, 'c', new long[0], mode[0], mode[1]);
                        }
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testMultiDimensionTad(Nd4jBackend backend) {
        long[] shape = {6, 33, 70};
        int n = 6 * 33 * 70;
        for (boolean product : new boolean[]{false, true}) {
            double[] data = product ? productData(n, 13) : sumData(n);
            try (INDArray in = create(data, shape, DataType.FLOAT)) {
                for (boolean[] mode : MODES) {
                    checkExact(product, in, 'c', new long[]{1, 2}, mode[0], mode[1]);
                    checkExact(product, in, 'c', new long[]{0, 2}, mode[0], mode[1]);
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testNonContiguousViewsAndOutputLayouts(Nd4jBackend backend) {
        for (boolean product : new boolean[]{false, true}) {
            // Permuted view: logical shape [3, 5, 700] over a C-order [5, 700, 3] buffer.
            long[] baseShape = {5, 700, 3};
            int n = 5 * 700 * 3;
            double[] data = product ? productData(n, 17) : sumData(n);
            try (INDArray base = create(data, baseShape, DataType.FLOAT)) {
                INDArray permuted = base.permute(2, 0, 1);
                for (boolean[] mode : MODES) {
                    for (long axis : allAxes(3)) {
                        checkExact(product, permuted, 'c', new long[]{axis}, mode[0], mode[1]);
                        checkExact(product, permuted, 'f', new long[]{axis}, mode[0], mode[1]);
                    }
                    checkExact(product, permuted, 'c', new long[0], mode[0], mode[1]);
                    checkExact(product, permuted, 'f', new long[0], mode[0], mode[1]);
                }
            }

            // Strided view with an offset: every second column of [8, 2001] starting at column 1.
            long[] wideShape = {8, 2001};
            int wideN = 8 * 2001;
            double[] wideData = product ? productData(wideN, 19) : sumData(wideN);
            try (INDArray wide = create(wideData, wideShape, DataType.DOUBLE)) {
                INDArray strided = wide.get(NDArrayIndex.all(), NDArrayIndex.interval(1L, 2L, 2001L));
                assertTrue(strided.isView(), "the strided input must be a view");
                for (boolean[] mode : MODES) {
                    checkExact(product, strided, 'c', new long[]{0}, mode[0], mode[1]);
                    checkExact(product, strided, 'c', new long[]{1}, mode[0], mode[1]);
                    checkExact(product, strided, 'f', new long[0], mode[0], mode[1]);
                }
            }

            // F-order input.
            long[] shape = {41, 257};
            int fn = 41 * 257;
            double[] fData = product ? productData(fn, 23) : sumData(fn);
            try (INDArray c = create(fData, shape, DataType.FLOAT); INDArray f = c.dup('f')) {
                for (boolean[] mode : MODES) {
                    checkExact(product, f, 'c', new long[]{0}, mode[0], mode[1]);
                    checkExact(product, f, 'f', new long[]{1}, mode[0], mode[1]);
                    checkExact(product, f, 'c', new long[0], mode[0], mode[1]);
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testInPlace(Nd4jBackend backend) {
        long[][] shapes = {{100003}, {3, 9001}, {6, 33, 70}};
        for (long[] shape : shapes) {
            int n = (int) Arrays.stream(shape).reduce(1, (a, b) -> a * b);
            for (boolean product : new boolean[]{false, true}) {
                double[] data = product ? productData(n, 29) : sumData(n);
                for (boolean[] mode : MODES) {
                    long[][] dimSets = new long[shape.length + 1][];
                    dimSets[0] = new long[0];
                    for (int a = 0; a < shape.length; a++) dimSets[a + 1] = new long[]{a};
                    for (long[] dims : dimSets) {
                        double[] expected = reference(data, shape, dims, mode[0], mode[1], product);
                        try (INDArray x = create(data, shape, DataType.FLOAT)) {
                            scan(product, x, x, mode[0], mode[1], dims);
                            assertArrayEquals(expected, logical(x), 0.0,
                                    "in-place " + describe(product, DataType.FLOAT, shape, dims, mode[0], mode[1]));
                        }
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testIntegerDtypes(Nd4jBackend backend) {
        long[][] shapes = {{4, 6}, {3, 4, 5}, {97}};
        for (DataType type : new DataType[]{DataType.INT32, DataType.INT64, DataType.INT16}) {
            for (long[] shape : shapes) {
                int n = (int) Arrays.stream(shape).reduce(1, (a, b) -> a * b);
                for (boolean product : new boolean[]{false, true}) {
                    // Products only on short lines: whole-array cumprod of {-1, 1, 2} stays in range.
                    double[] data = product ? integerProductData(n) : sumData(n);
                    try (INDArray in = create(data, shape, type)) {
                        assertEquals(type, in.dataType());
                        for (boolean[] mode : MODES) {
                            for (long axis : allAxes(shape.length)) {
                                checkExact(product, in, 'c', new long[]{axis}, mode[0], mode[1]);
                            }
                            checkExact(product, in, 'c', new long[0], mode[0], mode[1]);
                        }
                    }
                }
            }
        }
    }

    /**
     * cumsum's input and output types are independent (cumsum.cpp DECLARE_TYPES; helpers::prefix X -> Z): each
     * input element enters the output's accumulator through native's conversion, then the scan runs in the
     * output type. Covers float into integer (truncation, NaN -> 0), integer into float, float into float and
     * integer into integer, over the whole array and every axis in all exclusive/reverse modes.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testCumsumIndependentInputAndOutputTypes(Nd4jBackend backend) {
        DataType[][] pairs = {
                {DataType.FLOAT, DataType.INT32}, {DataType.DOUBLE, DataType.INT64}, {DataType.HALF, DataType.INT32},
                {DataType.BFLOAT16, DataType.INT16}, {DataType.FLOAT, DataType.DOUBLE}, {DataType.HALF, DataType.FLOAT},
                {DataType.DOUBLE, DataType.FLOAT}, {DataType.INT32, DataType.FLOAT}, {DataType.INT64, DataType.DOUBLE},
                {DataType.INT16, DataType.INT64}, {DataType.INT64, DataType.INT32}};
        long[][] shapes = {{4, 6}, {3, 4, 5}, {97}};
        for (DataType[] pair : pairs) {
            DataType inType = pair[0];
            DataType outType = pair[1];
            boolean withNaN = inType.isFPType() && outType.isIntType();
            for (long[] shape : shapes) {
                int n = (int) Arrays.stream(shape).reduce(1, (a, b) -> a * b);
                long[][] dimSets = new long[shape.length + 1][];
                dimSets[0] = new long[0];
                for (int a = 0; a < shape.length; a++) dimSets[a + 1] = new long[]{a};
                try (INDArray in = create(fractionalSumData(n, withNaN), shape, inType)) {
                    assertEquals(inType, in.dataType());
                    double[] converted = convertedForOutput(logical(in), outType);
                    for (boolean[] mode : MODES) {
                        for (long[] dims : dimSets) {
                            double[] expected = reference(converted, shape, dims, mode[0], mode[1], false);
                            try (INDArray out = Nd4j.create(outType, shape, 'c')) {
                                scan(false, in, out, mode[0], mode[1], dims);
                                assertEquals(outType, out.dataType());
                                assertArrayEquals(expected, logical(out), 0.0,
                                        inType + " input, " + describe(false, outType, shape, dims, mode[0], mode[1]));
                            }
                        }
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testHalfAndBfloat16AccumulateWide(Nd4jBackend backend) {
        // Summing 4096 ones: HALF stops at 2048 and BFLOAT16 at 256 when the running sum is kept in
        // the storage type; with FLOAT accumulation every output is (i + 1) rounded once.
        int n = 4096;
        double[] ones = new double[n];
        Arrays.fill(ones, 1.0);
        DataType[] types = {DataType.HALF, DataType.BFLOAT16};
        double[] relTol = {Math.pow(2, -10), Math.pow(2, -7)};
        for (int t = 0; t < types.length; t++) {
            try (INDArray in = create(ones, new long[]{n}, types[t])) {
                for (long[] dims : new long[][]{{}, {0}}) {
                    for (boolean reverse : new boolean[]{false, true}) {
                        try (INDArray out = Nd4j.create(types[t], new long[]{n}, 'c')) {
                            scan(false, in, out, false, reverse, dims);
                            double[] got = logical(out);
                            for (int i = 0; i < n; i++) {
                                double exact = reverse ? n - i : i + 1;
                                if (Math.abs(got[i] - exact) > exact * relTol[t]) {
                                    fail(types[t] + " cumsum dims=" + Arrays.toString(dims) + " reverse=" + reverse
                                            + ": element " + i + " is " + got[i] + ", expected ~" + exact);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testDeviceScanPerformsNoHostRead(Nd4jBackend backend) {
        assumeFalse(Nd4j.getEnvironment().isCPU(), "device-backend contract (CUDA, Vulkan)");
        long[][] shapes = {{100003}, {64, 1000}};
        for (long[] shape : shapes) {
            int n = (int) Arrays.stream(shape).reduce(1, (a, b) -> a * b);
            for (boolean product : new boolean[]{false, true}) {
                double[] data = product ? productData(n, 31) : sumData(n);
                for (boolean[] mode : MODES) {
                    long[][] dimSets = new long[shape.length + 1][];
                    dimSets[0] = new long[0];
                    for (int a = 0; a < shape.length; a++) dimSets[a + 1] = new long[]{a};
                    for (long[] dims : dimSets) {
                        double[] expected = reference(data, shape, dims, mode[0], mode[1], product);
                        try (INDArray x = create(data, shape, DataType.FLOAT);
                             INDArray y = create(data, shape, DataType.FLOAT);
                             INDArray out = Nd4j.create(DataType.FLOAT, shape, 'c')) {
                            // Device-written inputs: their host copies are stale, so any host read of
                            // them inside the op would transfer and be counted.
                            x.muli(1.0f);
                            y.muli(1.0f);
                            String what = describe(product, DataType.FLOAT, shape, dims, mode[0], mode[1]);

                            HostReadCounter.Snapshot before = HostReadCounter.snapshot();
                            scan(product, x, out, mode[0], mode[1], dims);
                            scan(product, y, y, mode[0], mode[1], dims);
                            HostReadCounter.Snapshot delta = HostReadCounter.snapshot().since(before);
                            assertEquals(0, delta.getReads(), "the device scan read a buffer back: " + what + " " + delta);

                            assertArrayEquals(expected, logical(out), 0.0, what);
                            assertArrayEquals(expected, logical(y), 0.0, "in-place " + what);
                        }
                    }
                }
            }
        }
    }
}
