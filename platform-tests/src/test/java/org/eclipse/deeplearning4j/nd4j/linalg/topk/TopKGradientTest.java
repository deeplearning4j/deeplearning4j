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

package org.eclipse.deeplearning4j.nd4j.linalg.topk;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Gradient check and forward-value contract tests (ties, NaN, sorted/unsorted, views) for the TopK op.
 * TopK(x, k) -> (values, indices) where TopK operates on the last axis.
 * Only the values output has a real gradient; the indices are integers and have no gradient.
 * doDiff scatters gradValues back to the original positions using a one-hot matrix.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class TopKGradientTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    /**
     * 1-D input, k=3 out of n=6.
     * x has values well-separated so the top-k set is stable under eps=1e-5 perturbations.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKGradient1D(Nd4jBackend backend) {
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);

        // x = [10, 1, 8, 2, 9, 3]  ->  top-3 sorted = [10, 9, 8] at positions 0, 4, 2
        // Gaps: 8-3 = 5, well above eps
        INDArray xArr = Nd4j.createFromArray(new double[]{10.0, 1.0, 8.0, 2.0, 9.0, 3.0});

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", xArr);

        SDVariable[] topkOut = sd.nn().topK(x, 3, true);
        SDVariable topkValues = topkOut[0];  // shape [3]

        // loss = sum(topkValues^2) — scalar
        SDVariable loss = sd.sum(topkValues.mul(topkValues));
        loss.markAsLoss();

        boolean ok = GradCheckUtil.checkGradients(sd, null);
        assertTrue(ok, "TopK gradient check failed for 1D input");
    }

    /**
     * 2-D input [3, 6], k=3.
     * Values chosen so the top-3 boundary per row is far from adjacent values.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKGradient2D(Nd4jBackend backend) {
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);

        // Row 0: top-3 = [10,9,8], 4th = 3  (gap 5)
        // Row 1: top-3 = [9,7,6],  4th = 5  (gap 1)
        // Row 2: top-3 = [8,7,4],  4th = 3  (gap 1)
        INDArray xArr = Nd4j.create(new double[][]{
                {10.0, 1.0, 8.0, 2.0, 9.0, 3.0},
                { 5.0, 7.0, 1.0, 9.0, 2.0, 6.0},
                { 3.0, 8.0, 4.0, 1.0, 7.0, 2.0}
        }).castTo(DataType.DOUBLE);

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", xArr);

        SDVariable[] topkOut = sd.nn().topK(x, 3, true);
        SDVariable topkValues = topkOut[0];  // shape [3, 3]

        // loss = sum(topkValues^2) — scalar
        SDVariable loss = sd.sum(topkValues.mul(topkValues));
        loss.markAsLoss();

        boolean ok = GradCheckUtil.checkGradients(sd, null);
        assertTrue(ok, "TopK gradient check failed for 2D input");
    }

    /**
     * 2-D input [2, 8], k=2 — tests a different k/n ratio.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKGradient2D_k2(Nd4jBackend backend) {
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);

        // Row 0: top-2 = [20, 15], 3rd = 8  (gap 7)
        // Row 1: top-2 = [18, 12], 3rd = 7  (gap 5)
        INDArray xArr = Nd4j.create(new double[][]{
                { 3.0, 20.0,  5.0, 15.0,  1.0,  8.0,  2.0,  4.0},
                { 7.0,  2.0, 18.0,  1.0, 12.0,  3.0,  6.0,  4.0}
        }).castTo(DataType.DOUBLE);

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", xArr);

        SDVariable[] topkOut = sd.nn().topK(x, 2, true);
        SDVariable topkValues = topkOut[0];  // shape [2, 2]

        SDVariable loss = sd.sum(topkValues.mul(topkValues));
        loss.markAsLoss();

        // Diagnostic: check row 1 of xArr directly via the SameDiff graph (slice to 1D row)
        {
            // Run top_k on each row separately to verify correctness
            INDArray row0 = xArr.getRow(0);
            INDArray row1 = xArr.getRow(1);
            INDArray[] tk0 = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.TopK(row0, 2, true));
            INDArray[] tk1 = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.TopK(row1, 2, true));
            System.out.println("DIAG row0_tk val=" + tk0[0] + " idx=" + tk0[1]);
            System.out.println("DIAG row1_tk val=" + tk1[0] + " idx=" + tk1[1]);
            System.out.println("DIAG row0 is: " + row0.isView() + " contiguous=" + row0.isRowVector());
            System.out.println("DIAG row1 is: " + row1.isView() + " contiguous=" + row1.isRowVector());
            // Try dup() of row1 to force contiguous copy
            INDArray row1dup = row1.dup('c');
            INDArray[] tk1dup = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.TopK(row1dup, 2, true));
            System.out.println("DIAG row1dup_tk val=" + tk1dup[0] + " idx=" + tk1dup[1]);
        }

        // Also test: full 2D with pre-zerod output
        {
            INDArray freshX = Nd4j.create(new double[][]{
                    { 3.0, 20.0, 5.0, 15.0, 1.0, 8.0, 2.0, 4.0 },
                    { 7.0, 2.0, 18.0, 1.0, 12.0, 3.0, 6.0, 4.0 }
            }).castTo(DataType.DOUBLE);
            INDArray[] tkF = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.TopK(freshX, 2, true));
            System.out.println("FRESH 2D full val[1,0]=" + tkF[0].getDouble(1,0) + " val[1,1]=" + tkF[0].getDouble(1,1));
            System.out.println("FRESH 2D full idx[1,0]=" + tkF[1].getLong(1,0) + " idx[1,1]=" + tkF[1].getLong(1,1));
        }

        boolean ok = GradCheckUtil.checkGradients(sd, null);
        assertTrue(ok, "TopK gradient check failed for 2D input k=2");
    }

    // ── Forward-value contract (identical on every backend) ─────────────────
    //
    // Rank order is a strict total order: larger value first, ties broken by the LOWER index,
    // NaN ranks above every number (NaNs tie with each other -> lower index first).
    // sorted == true  : the k picks in rank order.
    // sorted == false : the same k picks in ascending index order.

    private static INDArray[] topK(INDArray in, int k, boolean sorted) {
        return Nd4j.exec(new TopK(in, k, sorted));
    }

    private static void assertTopK(INDArray in, int k, boolean sorted, INDArray expectedValues, long[] expectedIdx) {
        INDArray[] out = topK(in, k, sorted);
        assertEquals(expectedValues, out[0], "values (k=" + k + ", sorted=" + sorted + ")");
        assertEquals(Nd4j.createFromArray(expectedIdx), out[1], "indices (k=" + k + ", sorted=" + sorted + ")");
    }

    private static void assertTopK(INDArray in, int k, boolean sorted, INDArray expectedValues, long[][] expectedIdx) {
        INDArray[] out = topK(in, k, sorted);
        assertEquals(expectedValues, out[0], "values (k=" + k + ", sorted=" + sorted + ")");
        assertEquals(Nd4j.createFromArray(expectedIdx), out[1], "indices (k=" + k + ", sorted=" + sorted + ")");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKTiesLowerIndexFirst1D(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(3.0f, 5.0f, 5.0f, 1.0f, 5.0f, 2.0f);

        assertTopK(x, 2, true, Nd4j.createFromArray(5.0f, 5.0f), new long[]{1, 2});
        assertTopK(x, 3, true, Nd4j.createFromArray(5.0f, 5.0f, 5.0f), new long[]{1, 2, 4});
        assertTopK(x, 4, true, Nd4j.createFromArray(5.0f, 5.0f, 5.0f, 3.0f), new long[]{1, 2, 4, 0});
        assertTopK(x, 4, false, Nd4j.createFromArray(3.0f, 5.0f, 5.0f, 5.0f), new long[]{0, 1, 2, 4});
        assertTopK(x, 6, true, Nd4j.createFromArray(5.0f, 5.0f, 5.0f, 3.0f, 2.0f, 1.0f),
                new long[]{1, 2, 4, 0, 5, 3});
        assertTopK(x, 6, false, x.dup(), new long[]{0, 1, 2, 3, 4, 5});
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKOneWithTies(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(2.0f, 7.0f, 7.0f, 7.0f);
        assertTopK(x, 1, true, Nd4j.createFromArray(7.0f), new long[]{1});
        assertTopK(x, 1, false, Nd4j.createFromArray(7.0f), new long[]{1});

        INDArray ints = Nd4j.createFromArray(new int[][]{{4, 9, 9}, {6, 6, 6}});
        assertTopK(ints, 1, true, Nd4j.createFromArray(new int[][]{{9}, {6}}), new long[][]{{1}, {0}});
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKAllEqual(Nd4jBackend backend) {
        INDArray x = Nd4j.ones(DataType.FLOAT, 8);
        INDArray five = Nd4j.ones(DataType.FLOAT, 5);
        assertTopK(x, 5, true, five, new long[]{0, 1, 2, 3, 4});
        assertTopK(x, 5, false, five, new long[]{0, 1, 2, 3, 4});
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKNaNRanksFirst(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(1.0f, Float.NaN, 9.0f, Float.NaN, 9.0f);

        INDArray[] sorted = topK(x, 3, true);
        assertEquals(Nd4j.createFromArray(1L, 3L, 2L), sorted[1]);
        assertTrue(Float.isNaN(sorted[0].getFloat(0)));
        assertTrue(Float.isNaN(sorted[0].getFloat(1)));
        assertEquals(9.0f, sorted[0].getFloat(2), 0.0f);

        INDArray[] unsorted = topK(x, 3, false);
        assertEquals(Nd4j.createFromArray(1L, 2L, 3L), unsorted[1]);
        assertTrue(Float.isNaN(unsorted[0].getFloat(0)));
        assertEquals(9.0f, unsorted[0].getFloat(1), 0.0f);
        assertTrue(Float.isNaN(unsorted[0].getFloat(2)));
    }

    /**
     * Wide rows (more columns than one block of device threads) with many ties: row r holds
     * ((j + r) % 7) plus a single 100 at column 900, so the k=5 set is {900} plus the first four
     * columns holding 6. Sorted puts 900 first; unsorted orders by index so 900 comes last.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKWideRowsWithTies(Nd4jBackend backend) {
        int rows = 3;
        int width = 1000;
        float[][] data = new float[rows][width];
        for (int r = 0; r < rows; r++) {
            for (int j = 0; j < width; j++) {
                data[r][j] = (j + r) % 7;
            }
            data[r][900] = 100.0f;
        }
        INDArray x = Nd4j.createFromArray(data);

        float[][] sortedValues = new float[rows][];
        long[][] sortedIdx = new long[rows][];
        float[][] unsortedValues = new float[rows][];
        long[][] unsortedIdx = new long[rows][];
        for (int r = 0; r < rows; r++) {
            long first = 6 - r;
            sortedValues[r] = new float[]{100, 6, 6, 6, 6};
            sortedIdx[r] = new long[]{900, first, first + 7, first + 14, first + 21};
            unsortedValues[r] = new float[]{6, 6, 6, 6, 100};
            unsortedIdx[r] = new long[]{first, first + 7, first + 14, first + 21, 900};
        }

        assertTopK(x, 5, true, Nd4j.createFromArray(sortedValues), sortedIdx);
        assertTopK(x, 5, false, Nd4j.createFromArray(unsortedValues), unsortedIdx);
    }

    // rows: [4,9,9,1,9,0] and [2,2,8,2,8,2]
    private static final float[][] VIEW_DATA = {{4, 9, 9, 1, 9, 0}, {2, 2, 8, 2, 8, 2}};

    private static void assertViewTopK(INDArray view) {
        assertEquals(Nd4j.createFromArray(VIEW_DATA), view, "view setup");
        assertTopK(view, 3, true,
                Nd4j.createFromArray(new float[][]{{9, 9, 9}, {8, 8, 2}}),
                new long[][]{{1, 2, 4}, {2, 4, 0}});
        assertTopK(view, 3, false,
                Nd4j.createFromArray(new float[][]{{9, 9, 9}, {2, 8, 8}}),
                new long[][]{{1, 2, 4}, {0, 2, 4}});
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKTiesContiguous2D(Nd4jBackend backend) {
        assertViewTopK(Nd4j.createFromArray(VIEW_DATA));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKTiesOffsetSteppedView(Nd4jBackend backend) {
        // base [4,12]: rows 1..2, even columns hold VIEW_DATA; everything else is a large decoy
        float[][] base = new float[4][12];
        for (float[] row : base) {
            Arrays.fill(row, 1000.0f);
        }
        for (int r = 0; r < 2; r++) {
            for (int c = 0; c < 6; c++) {
                base[r + 1][2 * c] = VIEW_DATA[r][c];
            }
        }
        INDArray view = Nd4j.createFromArray(base)
                .get(NDArrayIndex.interval(1, 3), NDArrayIndex.interval(0, 2, 12));
        assertViewTopK(view);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKTiesTransposedView(Nd4jBackend backend) {
        float[][] transposed = new float[6][2];
        for (int r = 0; r < 2; r++) {
            for (int c = 0; c < 6; c++) {
                transposed[c][r] = VIEW_DATA[r][c];
            }
        }
        INDArray view = Nd4j.createFromArray(transposed).transpose();
        assertEquals(2L, view.stride(1), "transposed view: last axis is strided");
        assertViewTopK(view);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKTiesStepped1DView(Nd4jBackend backend) {
        // positions 1,3,5,7,9,11 hold [3,5,5,1,5,2]; even positions are large decoys
        INDArray base = Nd4j.createFromArray(1000.0f, 3.0f, 1000.0f, 5.0f, 1000.0f, 5.0f,
                1000.0f, 1.0f, 1000.0f, 5.0f, 1000.0f, 2.0f);
        INDArray view = base.get(NDArrayIndex.interval(1, 2, 12));
        assertEquals(Nd4j.createFromArray(3.0f, 5.0f, 5.0f, 1.0f, 5.0f, 2.0f), view, "view setup");

        assertTopK(view, 3, true, Nd4j.createFromArray(5.0f, 5.0f, 5.0f), new long[]{1, 2, 4});
        assertTopK(view, 4, false, Nd4j.createFromArray(3.0f, 5.0f, 5.0f, 5.0f), new long[]{0, 1, 2, 4});
    }

    // ── Reference ranking used by the large-k and integer tests ─────────────

    /** Column order of one row under the contract: NaN first, then larger value, ties by lower index. */
    private static Integer[] floatRankOrder(double[] row) {
        Integer[] order = new Integer[row.length];
        for (int c = 0; c < row.length; c++) {
            order[c] = c;
        }
        Arrays.sort(order, (a, b) -> {
            double va = row[a];
            double vb = row[b];
            boolean nanA = Double.isNaN(va);
            boolean nanB = Double.isNaN(vb);
            if (nanA != nanB) {
                return nanA ? -1 : 1;
            }
            if (!nanA && va != vb) {
                return va > vb ? -1 : 1;
            }
            return Integer.compare(a, b);
        });
        return order;
    }

    private static Integer[] longRankOrder(long[] row) {
        Integer[] order = new Integer[row.length];
        for (int c = 0; c < row.length; c++) {
            order[c] = c;
        }
        Arrays.sort(order, (a, b) -> row[a] != row[b] ? Long.compare(row[b], row[a]) : Integer.compare(a, b));
        return order;
    }

    /** The k picked columns: rank order when sorted, ascending column order otherwise. */
    private static long[] expectedPicks(Integer[] order, int k, boolean sorted) {
        long[] picks = new long[k];
        for (int i = 0; i < k; i++) {
            picks[i] = order[i];
        }
        if (!sorted) {
            Arrays.sort(picks);
        }
        return picks;
    }

    /**
     * Rows far wider than one block and k larger than the device sort tile, so the device has to sort tiles and
     * merge them. Values repeat heavily (ties), include -0.0 next to +0.0 (equal, so ordered by index) and a few
     * NaNs (ranked first). Every pick and every value is compared against the Java reference.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKLargeKMatchesReference(Nd4jBackend backend) {
        int rows = 2;
        int width = 5000;
        float[][] data = new float[rows][width];
        for (int r = 0; r < rows; r++) {
            for (int j = 0; j < width; j++) {
                data[r][j] = ((j * 37 + r * 11) % 101) - 50;
            }
            data[r][17 + r] = -0.0f;
            data[r][2500] = Float.NaN;
            data[r][4999 - r] = Float.NaN;
        }
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            INDArray x = Nd4j.createFromArray(data).castTo(type);
            for (int k : new int[]{1, 513, 1500, 4097, width}) {
                for (boolean sorted : new boolean[]{true, false}) {
                    INDArray[] out = topK(x, k, sorted);
                    String label = type + " k=" + k + " sorted=" + sorted;
                    assertEquals(type, out[0].dataType(), label + ": values dtype");
                    assertTrue(Arrays.equals(new long[]{rows, k}, out[1].shape()), label + ": indices shape");
                    for (int r = 0; r < rows; r++) {
                        double[] row = new double[width];
                        for (int j = 0; j < width; j++) {
                            row[j] = x.getDouble(r, j);
                        }
                        long[] picks = expectedPicks(floatRankOrder(row), k, sorted);
                        for (int i = 0; i < k; i++) {
                            assertEquals(picks[i], out[1].getLong(r, i), label + ": row " + r + " index " + i);
                            assertEquals(Double.doubleToLongBits(row[(int) picks[i]]),
                                    Double.doubleToLongBits(out[0].getDouble(r, i)),
                                    label + ": row " + r + " value " + i);
                        }
                    }
                }
            }
        }
    }

    /**
     * Signed integers spanning the full range (including MIN and MAX), with ties, for INT and LONG; small and full
     * k, sorted and unsorted.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKSignedIntegersMatchReference(Nd4jBackend backend) {
        long[][] ints = {
                {-5, 7, -5, 0, 7, Integer.MIN_VALUE, 3, Integer.MAX_VALUE, -1, Integer.MIN_VALUE},
                {0, -1, 0, -1, 2, -2, 2, -2, 1, 1}};
        long[][] longs = {
                {-5, 7, -5, 0, 7, Long.MIN_VALUE, 3, Long.MAX_VALUE, -1, Long.MIN_VALUE},
                {Long.MAX_VALUE, -1, Long.MAX_VALUE, (long) Integer.MAX_VALUE + 1, -((long) Integer.MAX_VALUE) - 2,
                        Long.MIN_VALUE + 1, 2, -2, 1, 1}};
        for (DataType type : new DataType[]{DataType.INT, DataType.LONG}) {
            long[][] data = type == DataType.INT ? ints : longs;
            int width = data[0].length;
            INDArray x = type == DataType.INT ? Nd4j.createFromArray(toInts(data)) : Nd4j.createFromArray(data);
            for (int k : new int[]{1, 3, width}) {
                for (boolean sorted : new boolean[]{true, false}) {
                    long[][] idx = new long[data.length][];
                    long[][] values = new long[data.length][k];
                    for (int r = 0; r < data.length; r++) {
                        idx[r] = expectedPicks(longRankOrder(data[r]), k, sorted);
                        for (int i = 0; i < k; i++) {
                            values[r][i] = data[r][(int) idx[r][i]];
                        }
                    }
                    INDArray expectedValues = type == DataType.INT
                            ? Nd4j.createFromArray(toInts(values)) : Nd4j.createFromArray(values);
                    assertTopK(x, k, sorted, expectedValues, idx);
                }
            }
        }
    }

    private static int[][] toInts(long[][] values) {
        int[][] ints = new int[values.length][];
        for (int r = 0; r < values.length; r++) {
            ints[r] = new int[values[r].length];
            for (int c = 0; c < values[r].length; c++) {
                ints[r][c] = (int) values[r][c];
            }
        }
        return ints;
    }

    // ── in_top_k: same ranking as top_k ─────────────────────────────────────
    //
    // The target class t is in the top k iff t is in [0, width) and fewer than k columns rank before it under
    // the top_k order (NaN first, larger value first, ties by the lower index).

    // row 0: target 4 (5.0) has columns 1 and 2 (also 5.0, lower index) before it -> rank 2
    // row 1: target 2 (NaN) has column 0 (NaN, lower index) before it            -> rank 1
    // row 2: target 6 is outside [0, 6)                                            -> never
    // row 3: target -1 is outside [0, 6)                                           -> never
    private static final float[][] IN_TOP_K_DATA = {
            {3, 5, 5, 1, 5, 2},
            {Float.NaN, 1, Float.NaN, 4, 4, 0},
            {2, 2, 2, 2, 2, 2},
            {1, 2, 3, 4, 5, 6}};
    private static final int[] IN_TOP_K_TARGETS = {4, 2, 6, -1};

    private static void assertInTopK(INDArray predictions, String label) {
        INDArray targets = Nd4j.createFromArray(IN_TOP_K_TARGETS);
        int[] ks = {1, 2, 3, 6};
        boolean[][] expected = {
                {false, false, false, false},
                {false, true, false, false},
                {true, true, false, false},
                {true, true, false, false}};
        for (int i = 0; i < ks.length; i++) {
            INDArray z = Nd4j.create(DataType.BOOL, IN_TOP_K_TARGETS.length);
            Nd4j.exec(DynamicCustomOp.builder("in_top_k")
                    .addInputs(predictions, targets)
                    .addOutputs(z)
                    .addIntegerArguments(ks[i])
                    .build());
            assertEquals(Nd4j.createFromArray(expected[i]), z, label + ": k=" + ks[i]);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInTopKTiesNaNAndOutOfRangeTargets(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF}) {
            assertInTopK(Nd4j.createFromArray(IN_TOP_K_DATA).castTo(type), type.toString());
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInTopKOnViews(Nd4jBackend backend) {
        // Rows 1..4 and even columns of a [6,12] base hold the data; everything else is a large decoy that would
        // change every answer if it were read.
        float[][] base = new float[6][12];
        for (float[] row : base) {
            Arrays.fill(row, 1000.0f);
        }
        for (int r = 0; r < IN_TOP_K_DATA.length; r++) {
            for (int c = 0; c < 6; c++) {
                base[r + 1][2 * c] = IN_TOP_K_DATA[r][c];
            }
        }
        INDArray stepped = Nd4j.createFromArray(base)
                .get(NDArrayIndex.interval(1, 5), NDArrayIndex.interval(0, 2, 12));
        assertInTopK(stepped, "stepped view");

        float[][] transposed = new float[6][IN_TOP_K_DATA.length];
        for (int r = 0; r < IN_TOP_K_DATA.length; r++) {
            for (int c = 0; c < 6; c++) {
                transposed[c][r] = IN_TOP_K_DATA[r][c];
            }
        }
        INDArray view = Nd4j.createFromArray(transposed).transpose();
        assertEquals((long) IN_TOP_K_DATA.length, view.stride(1), "transposed view: last axis is strided");
        assertInTopK(view, "transposed view");
    }
}
