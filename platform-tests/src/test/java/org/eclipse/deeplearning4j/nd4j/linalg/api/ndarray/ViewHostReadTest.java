/*
 *  ******************************************************************************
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
package org.eclipse.deeplearning4j.nd4j.linalg.api.ndarray;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Host reads of a view (toFloatVector() and friends), and toFloatMatrix() of anything but a
 * dense C-ordered matrix, first copy the array into a dense temporary one. That copy belongs
 * to the read, so its native memory has to be released before the read returns: decode loops
 * make these reads once per token, and a kept copy is one leaked native buffer per call.
 */
@NativeTag
public class ViewHostReadTest extends BaseNd4jTestWithBackends {
    private static final int ROWS = 512;
    private static final int COLS = 256;
    private static final int COL = 37;
    private static final int ROW = 301;
    private static final int CALLS = 8;

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testVectorReadsOfViewsFreeTheirCopy(Nd4jBackend backend) {
        float[][] floatValues = new float[ROWS][COLS];
        double[][] doubleValues = new double[ROWS][COLS];
        int[][] intValues = new int[ROWS][COLS];
        long[][] longValues = new long[ROWS][COLS];
        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < COLS; c++) {
                floatValues[r][c] = value(r, c);
                doubleValues[r][c] = value(r, c);
                intValues[r][c] = value(r, c);
                longValues[r][c] = value(r, c);
            }
        }
        float[] floatColumn = new float[ROWS];
        double[] doubleColumn = new double[ROWS];
        int[] intColumn = new int[ROWS];
        long[] longColumn = new long[ROWS];
        for (int r = 0; r < ROWS; r++) {
            floatColumn[r] = value(r, COL);
            doubleColumn[r] = value(r, COL);
            intColumn[r] = value(r, COL);
            longColumn[r] = value(r, COL);
        }

        try (INDArray floats = Nd4j.createFromArray(floatValues);
             INDArray doubles = Nd4j.createFromArray(doubleValues);
             INDArray ints = Nd4j.createFromArray(intValues);
             INDArray longs = Nd4j.createFromArray(longValues)) {
            // A strided column view of each dtype, and a contiguous row view at an offset
            INDArray floatCol = column(floats);
            INDArray doubleCol = column(doubles);
            INDArray intCol = column(ints);
            INDArray longCol = column(longs);
            INDArray floatRow = floats.get(NDArrayIndex.point(ROW), NDArrayIndex.all());
            assertTrue(floatRow.isView(), "Precondition: the row must be a view");
            assertTrue(floatRow.offset() > 0, "Precondition: the row view must start at an offset");

            assertArrayEquals(floatColumn, floatCol.toFloatVector(), 0f);
            assertArrayEquals(doubleColumn, doubleCol.toDoubleVector(), 0.0);
            assertArrayEquals(intColumn, intCol.toIntVector());
            assertArrayEquals(longColumn, longCol.toLongVector());
            assertArrayEquals(floatValues[ROW], floatRow.toFloatVector(), 0f);

            assertReadFreesItsCopy("toFloatVector() of a column view", copyBytes(floatCol), floatCol::toFloatVector);
            assertReadFreesItsCopy("toDoubleVector() of a column view", copyBytes(doubleCol), doubleCol::toDoubleVector);
            assertReadFreesItsCopy("toIntVector() of a column view", copyBytes(intCol), intCol::toIntVector);
            assertReadFreesItsCopy("toLongVector() of a column view", copyBytes(longCol), longCol::toLongVector);
            assertReadFreesItsCopy("toFloatVector() of a row view", copyBytes(floatRow), floatRow::toFloatVector);

            // The reads freed their own copies, not the buffer each view shares with its source
            for (INDArray view : new INDArray[]{floatCol, doubleCol, intCol, longCol, floatRow})
                assertFalse(view.wasClosed(), "A host read freed the buffer of the view it was reading");
            assertArrayEquals(floatColumn, floatCol.toFloatVector(), 0f);
            assertArrayEquals(floatValues[ROW], floatRow.toFloatVector(), 0f);
            assertArrayEquals(longColumn, longCol.toLongVector());
            assertEquals(value(ROWS - 1, COLS - 1), floats.getFloat(ROWS - 1, COLS - 1), 0f);
            assertEquals(value(ROWS - 1, COLS - 1), doubles.getDouble(ROWS - 1, COLS - 1), 0.0);
            assertEquals(value(ROWS - 1, COLS - 1), ints.getInt(ROWS - 1, COLS - 1));
            assertEquals(value(ROWS - 1, COLS - 1), longs.getLong(ROWS - 1, COLS - 1));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatrixReadsFreeTheirCopy(Nd4jBackend backend) {
        float[][] values = new float[ROWS][COLS];
        for (int r = 0; r < ROWS; r++)
            for (int c = 0; c < COLS; c++)
                values[r][c] = value(r, c);
        int r0 = 64, r1 = 320, c0 = 16, c1 = 144;

        try (INDArray source = Nd4j.createFromArray(values);
             INDArray fOrdered = source.dup('f')) {
            INDArray block = source.get(NDArrayIndex.interval(r0, r1), NDArrayIndex.interval(c0, c1));
            assertTrue(block.isView(), "Precondition: the block must be a view");
            INDArray transposed = source.transpose();
            // Views from get() and transpose() can never be closed, so only an array that owns its
            // buffer shows whether the read closed its C-ordered copy or the array it was reading
            assertFalse(fOrdered.isView(), "Precondition: the F-ordered matrix must own its buffer");
            assertEquals('f', fOrdered.ordering(), "Precondition: an F-ordered matrix is read through a C-ordered copy");
            assertTrue(fOrdered.closeable(), "Precondition: the F-ordered matrix must be closeable");

            float[][] blockValues = block.toFloatMatrix();
            assertEquals(r1 - r0, blockValues.length);
            for (int i = 0; i < r1 - r0; i++) {
                assertEquals(c1 - c0, blockValues[i].length);
                for (int j = 0; j < c1 - c0; j++)
                    assertEquals(value(r0 + i, c0 + j), blockValues[i][j], 0f, "block[" + i + "][" + j + "]");
            }
            float[][] transposedValues = transposed.toFloatMatrix();
            assertEquals(COLS, transposedValues.length);
            for (int i = 0; i < COLS; i++) {
                assertEquals(ROWS, transposedValues[i].length);
                for (int j = 0; j < ROWS; j++)
                    assertEquals(value(j, i), transposedValues[i][j], 0f, "transposed[" + i + "][" + j + "]");
            }
            float[][] fOrderedValues = fOrdered.toFloatMatrix();
            assertFalse(fOrdered.wasClosed(), "toFloatMatrix() closed the F-ordered matrix instead of its copy");
            for (int r = 0; r < ROWS; r++)
                assertArrayEquals(values[r], fOrderedValues[r], 0f, "F-ordered row " + r);

            assertReadFreesItsCopy("toFloatMatrix() of a sub-matrix view", copyBytes(block), block::toFloatMatrix);
            assertReadFreesItsCopy("toFloatMatrix() of a transposed view", copyBytes(transposed), transposed::toFloatMatrix);
            assertReadFreesItsCopy("toFloatMatrix() of an F-ordered matrix", copyBytes(fOrdered), fOrdered::toFloatMatrix);

            assertFalse(fOrdered.wasClosed(), "toFloatMatrix() closed the F-ordered matrix instead of its copy");
            assertFalse(block.wasClosed(), "toFloatMatrix() freed the buffer of the view it was reading");
            assertFalse(transposed.wasClosed(), "toFloatMatrix() freed the buffer of the view it was reading");
            assertFalse(source.wasClosed(), "toFloatMatrix() of a view freed the source array");
            // A dense C-ordered matrix is read in place: there is no copy, and the array is the caller's
            float[][] after = source.toFloatMatrix();
            assertFalse(source.wasClosed(), "toFloatMatrix() closed the C-ordered matrix it read in place");
            for (int r = 0; r < ROWS; r++)
                assertArrayEquals(values[r], after[r], 0f, "source row " + r + " changed");
        }
    }

    private static int value(int row, int col) {
        return row * COLS + col;
    }

    private static INDArray column(INDArray matrix) {
        INDArray column = matrix.get(NDArrayIndex.all(), NDArrayIndex.point(COL));
        assertTrue(column.isView(), "Precondition: the column must be a view");
        assertEquals(ROWS, column.length());
        return column;
    }

    private static long copyBytes(INDArray view) {
        return view.length() * view.dataType().width();
    }

    /**
     * Each call may allocate its dense copy, but must free it before returning. Counted per
     * call because the ND4J deallocator can release unrelated garbage at any time, which a
     * total over many calls would absorb.
     */
    private static void assertReadFreesItsCopy(String read, long copyBytes, Runnable call) {
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        // The first read may fill shape and TAD caches, which are kept by design
        call.run();
        for (int i = 0; i < CALLS; i++) {
            Nd4j.getExecutioner().commit();
            long before = Nd4j.getEnvironment().getDeviceCounter(device);
            call.run();
            long retained = Nd4j.getEnvironment().getDeviceCounter(device) - before;
            assertTrue(retained < copyBytes, read + " call " + i + " left " + retained
                    + " bytes allocated; its dense copy is " + copyBytes + " bytes");
        }
    }
}
