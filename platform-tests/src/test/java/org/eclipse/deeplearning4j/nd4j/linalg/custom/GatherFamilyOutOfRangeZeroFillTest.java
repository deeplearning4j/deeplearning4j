/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.linalg.custom;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.enums.PartitionMode;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.Gather;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.EmbeddingLookup;
import org.nd4j.linalg.api.ops.impl.sparse.CsrEdgeGather;
import org.nd4j.linalg.api.ops.impl.sparse.CsrEdgeGatherBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PerLayerEmbedding;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Out-of-range index contract for the gather family on the backend the test JVM selected
 * (CPU or CUDA).
 *
 * <p>Contract (ADR 0128): an index that is negative or {@code >= dim} ZERO-FILLS the gathered
 * slice. {@code gather} and {@code embedding_lookup} zero the whole row/column named by the
 * axis; {@code gather_nd} zero-fills the whole gathered slice if ANY coordinate of the tuple is
 * out of range (not a per-coordinate clamp); {@code per_layer_embedding} adds nothing for an
 * out-of-range token id, so the output equals {@code hidden_states} for that position;
 * {@code csr_edge_gather} produces an all-zero edge row for an out-of-range node id;
 * {@code csr_edge_gather_bp} drops the gradient of an out-of-range edge entirely, while two or
 * more in-range edges that name the same node still accumulate. Negative indices are NOT wrapped
 * Python-style: {@code -1} zero-fills, it does not read the last row. An empty table
 * ({@code vocab_size == 0} / {@code n == 0}) is valid: every id is then out-of-range.</p>
 *
 * <p>gather's {@code B_ARG(0)} (checkIndices) defaults to true when no boolean argument is
 * supplied (gather.cpp: {@code block.getBArguments()->empty() ? true : B_ARG(0)}), and with it
 * the eager op rejects out-of-range host indices via {@code REQUIRE_TRUE}. Every zero-fill case
 * for gather therefore passes {@code checkIndices=false} explicitly; the rejection itself is
 * pinned by {@link #testGatherCheckIndicesTrueStillRejectsOutOfRange}. gather_nd's checkIndices
 * defaults to false (gatherNd.cpp {@code B_ARG(0)} with empty-default false).</p>
 *
 * <p>All values are small integers (or quarter-integers) that are exact in HALF, FLOAT, DOUBLE
 * and INT32, so every comparison is exact. References are built by hand in Java from the raw
 * index values and the indexed dimension's size, independent of any native code path.</p>
 */
@NativeTag
@Tag(TagNames.FULL_CI)
@DisplayName("Gather family: out-of-range indices zero-fill (CPU / CUDA)")
class GatherFamilyOutOfRangeZeroFillTest extends BaseNd4jTestWithBackends {

    private static final double SENTINEL = 999.0;

    /** Input dtypes for gather: data movement must be exact for every one of them. */
    private static final DataType[] GATHER_DATA_TYPES = {
            DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.INT32
    };

    private static final DataType[] INDEX_TYPES = {DataType.INT32, DataType.INT64};

    @Override
    public char ordering() {
        return 'c';
    }

    // ── gather: indices array path ──────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather axis 0: -3, -1, dim, dim+5 zero-fill; only in-range entries read a row")
    void testGatherAxis0ZeroFillsOutOfRange(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 3;
        final long[] raw = {-3, -1, rows, rows + 5, 2, 0, 3};

        for (DataType dataType : GATHER_DATA_TYPES) {
            for (DataType indexType : INDEX_TYPES) {
                String label = "gather axis 0 data=" + dataType + " indices=" + indexType;
                double[][] table = table(rows, cols);
                INDArray input = Nd4j.createFromArray(table).castTo(dataType);
                INDArray indices = indexArray(raw, indexType, raw.length);

                INDArray actual = execGather(input, indices, 0, false);
                INDArray expected = gatherRowsReferenceZeroFill(table, raw, rows, dataType);
                assertEquals(dataType, actual.dataType(), label + ": output dtype");
                assertArrayEquals(new long[]{raw.length, cols}, actual.shape(), label + ": output shape");
                assertEquals(expected, actual, label + ": zero-filled rows");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather axis 0 with rank-2 indices: every out-of-range entry zero-fills independently")
    void testGatherAxis0Rank2IndicesZeroFill(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 3;
        final long[] raw = {-1, 5, 2, 7, -100, 3};
        double[][] table = table(rows, cols);
        for (DataType indexType : INDEX_TYPES) {
            String label = "gather axis 0 rank-2 indices=" + indexType;
            INDArray indices = indexArray(raw, indexType, 2, 3);
            INDArray actual = execGather(Nd4j.createFromArray(table), indices, 0, false);
            INDArray expected = gatherRowsReferenceZeroFill(table, raw, rows, DataType.DOUBLE).reshape(2, 3, cols);
            assertArrayEquals(new long[]{2, 3, cols}, actual.shape(), label + ": output shape");
            assertEquals(expected, actual, label + ": zero-filled rows");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather axis 1: -3, -1, dim, dim+5 zero-fill; only in-range entries read a column")
    void testGatherAxis1ZeroFillsOutOfRange(Nd4jBackend backend) {
        final int rows = 3;
        final int cols = 5;
        final long[] raw = {-3, -1, cols, cols + 5, 2, 4, 0};

        for (DataType dataType : GATHER_DATA_TYPES) {
            for (DataType indexType : INDEX_TYPES) {
                String label = "gather axis 1 data=" + dataType + " indices=" + indexType;
                double[][] table = table(rows, cols);
                INDArray input = Nd4j.createFromArray(table).castTo(dataType);
                INDArray indices = indexArray(raw, indexType, raw.length);

                INDArray actual = execGather(input, indices, 1, false);
                INDArray expected = gatherColumnsReferenceZeroFill(table, raw, cols, dataType);
                assertEquals(dataType, actual.dataType(), label + ": output dtype");
                assertArrayEquals(new long[]{rows, raw.length}, actual.shape(), label + ": output shape");
                assertEquals(expected, actual, label + ": zero-filled columns");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather on F-order and non-zero-offset input views zero-fills with the view's own strides")
    void testGatherInputLayoutsZeroFill(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 5;
        double[][] table = table(rows, cols);
        INDArray dense = Nd4j.createFromArray(table);

        INDArray fOrder = Nd4j.createUninitialized(DataType.DOUBLE, new long[]{rows, cols}, 'f');
        fOrder.assign(dense);
        assertEquals('f', fOrder.ordering(), "fixture: F-order input");

        INDArray storage = Nd4j.zeros(DataType.DOUBLE, rows + 3, cols);
        INDArray offsetView = storage.get(NDArrayIndex.interval(3, rows + 3), NDArrayIndex.all());
        offsetView.assign(dense);
        assertTrue(offsetView.isView() && offsetView.offset() > 0, "fixture: non-zero-offset input view");

        INDArray transposedStorage = Nd4j.createFromArray(table(cols, rows));
        INDArray transposed = transposedStorage.transpose();
        double[][] transposedTable = new double[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                transposedTable[r][c] = transposedStorage.getDouble(c, r);
            }
        }

        final long[] rawRows = {-2, rows, 1, rows + 9};
        final long[] rawCols = {cols + 1, -7, 3, cols};

        Object[][] cases = {
                {"F-order", fOrder, table},
                {"offset view", offsetView, table},
                {"transpose view", transposed, transposedTable},
        };
        for (Object[] c : cases) {
            String layout = (String) c[0];
            INDArray input = (INDArray) c[1];
            double[][] logical = (double[][]) c[2];
            assertEquals(Nd4j.createFromArray(logical), input, "fixture: logical values of " + layout);

            INDArray axis0 = execGather(input, indexArray(rawRows, DataType.INT64, rawRows.length), 0, false);
            assertEquals(gatherRowsReferenceZeroFill(logical, rawRows, rows, DataType.DOUBLE), axis0,
                    "gather axis 0 on " + layout + " input");
            INDArray axis1 = execGather(input, indexArray(rawCols, DataType.INT32, rawCols.length), 1, false);
            assertEquals(gatherColumnsReferenceZeroFill(logical, rawCols, cols, DataType.DOUBLE), axis1,
                    "gather axis 1 on " + layout + " input");
        }
    }

    // ── gather: indices as integer arguments (no indices array) ─────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather with indices as IArgs [axis, idx...] zero-fills; [axis, idx] is the scalar-index form")
    void testGatherIntArgIndicesZeroFill(Nd4jBackend backend) {
        // gather.cpp: with no indices input, iArgs = [axis, idx0, idx1, ...]; numI == 2 means a
        // single scalar index (output rank = input rank - 1), numI > 2 a vector of numI - 1 indices.
        final int rows = 4;
        final int cols = 3;
        double[][] rowTable = table(rows, cols);
        INDArray rowInput = Nd4j.createFromArray(rowTable);
        long[] rowRaw = {-3, -1, rows, rows + 5, 2};
        INDArray vectorRows = execGatherIntArgs(rowInput, new long[]{0, -3, -1, 4, 9, 2});
        assertArrayEquals(new long[]{5, 3}, vectorRows.shape(), "IArg vector axis 0: output shape");
        assertEquals(gatherRowsReferenceZeroFill(rowTable, rowRaw, rows, DataType.DOUBLE), vectorRows,
                "IArg vector axis 0: zero-filled rows");

        final int colRows = 3;
        final int colCols = 5;
        double[][] colTable = table(colRows, colCols);
        INDArray colInput = Nd4j.createFromArray(colTable);
        long[] colRaw = {-1, colCols, 2, colCols + 7};
        INDArray vectorCols = execGatherIntArgs(colInput, new long[]{1, -1, 5, 2, 12});
        assertArrayEquals(new long[]{3, 4}, vectorCols.shape(), "IArg vector axis 1: output shape");
        assertEquals(gatherColumnsReferenceZeroFill(colTable, colRaw, colCols, DataType.DOUBLE), vectorCols,
                "IArg vector axis 1: zero-filled columns");

        INDArray scalarHigh = execGatherIntArgs(rowInput, new long[]{0, 7});
        assertArrayEquals(new long[]{3}, scalarHigh.shape(), "IArg scalar index 7: output shape");
        assertEquals(Nd4j.zeros(DataType.DOUBLE, 3), scalarHigh,
                "IArg scalar index 7 is out of range (rows=4): zero-filled, not the last row");

        INDArray scalarNegative = execGatherIntArgs(rowInput, new long[]{0, -2});
        assertEquals(Nd4j.zeros(DataType.DOUBLE, 3), scalarNegative,
                "IArg scalar index -2 is out of range: zero-filled, not wrapped to row 2");

        INDArray scalarColumn = execGatherIntArgs(colInput, new long[]{1, 40});
        assertArrayEquals(new long[]{3}, scalarColumn.shape(), "IArg scalar column 40: output shape");
        assertEquals(Nd4j.zeros(DataType.DOUBLE, 3), scalarColumn,
                "IArg scalar column index 40 is out of range (cols=5): zero-filled, not the last column");
    }

    // ── gather: rank-0 indices ──────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather with a rank-0 indices array zero-fills a scalar out-of-range index")
    void testGatherScalarIndexZeroFill(Nd4jBackend backend) {
        double[][] table = table(4, 3);
        INDArray input = Nd4j.createFromArray(table);

        INDArray high = execGather(input, Nd4j.scalar(DataType.INT64, 7L), 0, false);
        assertArrayEquals(new long[]{3}, high.shape(), "scalar index 7 axis 0: output shape");
        assertEquals(Nd4j.zeros(DataType.DOUBLE, 3), high,
                "scalar index 7 axis 0 is out of range: zero-filled, not the last row");

        INDArray negative = execGather(input, Nd4j.scalar(DataType.INT32, -5), 0, false);
        assertEquals(Nd4j.zeros(DataType.DOUBLE, 3), negative,
                "scalar index -5 axis 0 is out of range: zero-filled, not row 0");

        INDArray minusOne = execGather(input, Nd4j.scalar(DataType.INT64, -1L), 0, false);
        assertEquals(Nd4j.zeros(DataType.DOUBLE, 3), minusOne,
                "scalar index -1 axis 0 is out of range: zero-filled, not wrapped to the last row");
        assertNotEquals(Nd4j.createFromArray(table[3]), minusOne,
                "scalar index -1 must not wrap to the last row");
        assertNotEquals(Nd4j.createFromArray(table[0]), minusOne,
                "scalar index -1 must not read row 0 either");

        INDArray column = execGather(input, Nd4j.scalar(DataType.INT32, 9), 1, false);
        assertArrayEquals(new long[]{4}, column.shape(), "scalar index 9 axis 1: output shape");
        assertEquals(Nd4j.zeros(DataType.DOUBLE, 4), column,
                "scalar index 9 axis 1 is out of range: zero-filled, not the last column");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather on a rank-1 input zero-fills vector and scalar out-of-range indices")
    void testGatherRank1InputZeroFill(Nd4jBackend backend) {
        double[] x = {11, 12, 13, 14, 15, 16};
        INDArray input = Nd4j.createFromArray(x);
        final long dim = x.length;
        for (DataType indexType : INDEX_TYPES) {
            long[] raw = {-2, 0, 5, 6, 100, 3, -1};
            INDArray actual = execGather(input, indexArray(raw, indexType, raw.length), 0, false);
            double[] expected = new double[raw.length];
            for (int i = 0; i < raw.length; i++) {
                expected[i] = (raw[i] >= 0 && raw[i] < dim) ? x[(int) raw[i]] : 0.0;
            }
            assertArrayEquals(new long[]{raw.length}, actual.shape(), "rank-1 input " + indexType + ": shape");
            assertEquals(Nd4j.createFromArray(expected), actual, "rank-1 input " + indexType + ": zero-filled elements");
        }

        INDArray scalarHigh = execGather(input, Nd4j.scalar(DataType.INT64, 6L), 0, false);
        assertEquals(0, scalarHigh.rank(), "rank-1 input, scalar index: rank-0 output");
        assertEquals(0.0, scalarHigh.getDouble(0), 0.0,
                "rank-1 input, scalar index 6 is out of range: zero, not the last element");

        INDArray scalarLow = execGather(input, Nd4j.scalar(DataType.INT32, -1), 0, false);
        assertEquals(0.0, scalarLow.getDouble(0), 0.0,
                "rank-1 input, scalar index -1 is out of range: zero, not element 0");
    }

    // ── gather: caller-provided outputs ─────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather into a stepped / transposed output view writes only the view, with zero-filled values")
    void testGatherIntoStridedOutputViewZeroFills(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 3;
        double[][] table = table(rows, cols);
        INDArray input = Nd4j.createFromArray(table);
        final long[] raw = {-3, -1, rows, rows + 5, 2};
        INDArray expected = gatherRowsReferenceZeroFill(table, raw, rows, DataType.DOUBLE);

        // (a) Stepped view: rows 1..5, columns 0, 2, 4 of a sentinel-filled [7, 8] parent.
        INDArray parent = Nd4j.zeros(DataType.DOUBLE, 7, 8).assign(SENTINEL);
        INDArray stepped = parent.get(NDArrayIndex.interval(1, 6), NDArrayIndex.interval(0, 2, 6));
        assertArrayEquals(new long[]{5, 3}, stepped.shape(), "fixture: stepped view shape");
        assertTrue(stepped.isView() && stepped.offset() > 0, "fixture: stepped view has a non-zero offset");
        assertEquals(2L, stepped.stride(1), "fixture: stepped view has column stride 2");
        boolean[][] steppedCovered = new boolean[7][8];
        for (int r = 1; r < 6; r++) {
            for (int c = 0; c < 6; c += 2) {
                steppedCovered[r][c] = true;
            }
        }

        execGatherInto(input, indexArray(raw, DataType.INT64, raw.length), 0, stepped);
        assertEquals(expected, stepped, "stepped output view: zero-filled rows");
        assertUntouched(parent, steppedCovered, "stepped output view");

        // (b) Transposed view: [5, 3] transpose of the [3, 5] block at rows 0..2, columns 1..5 of a
        // sentinel-filled [4, 6] parent (column-major strides, non-zero offset).
        INDArray parent2 = Nd4j.zeros(DataType.DOUBLE, 4, 6).assign(SENTINEL);
        INDArray block = parent2.get(NDArrayIndex.interval(0, 3), NDArrayIndex.interval(1, 6));
        INDArray transposed = block.transpose();
        assertArrayEquals(new long[]{5, 3}, transposed.shape(), "fixture: transposed view shape");
        assertTrue(transposed.isView(), "fixture: transposed output must be a view");
        assertEquals(1L, transposed.stride(0), "fixture: transposed view has unit row stride");
        boolean[][] transposedCovered = new boolean[4][6];
        for (int r = 0; r < 3; r++) {
            for (int c = 1; c < 6; c++) {
                transposedCovered[r][c] = true;
            }
        }

        execGatherInto(input, indexArray(raw, DataType.INT32, raw.length), 0, transposed);
        assertEquals(expected, transposed, "transposed output view: zero-filled rows");
        assertUntouched(parent2, transposedCovered, "transposed output view");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather into a 999-prefilled output overwrites every element, including zero-filled ones")
    void testGatherPrefilledOutputFullyOverwritten(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 3;
        double[][] rowTable = table(rows, cols);
        long[] rawRows = {-3, -1, rows, rows + 5, 2};
        INDArray rowsOut = Nd4j.zeros(DataType.DOUBLE, 5, 3).assign(SENTINEL);
        execGatherInto(Nd4j.createFromArray(rowTable), indexArray(rawRows, DataType.INT64, rawRows.length), 0,
                rowsOut);
        assertEquals(gatherRowsReferenceZeroFill(rowTable, rawRows, rows, DataType.DOUBLE), rowsOut,
                "prefilled axis-0 output: zero-filled rows");
        assertNoSentinel(rowsOut, "prefilled axis-0 output");

        final int colRows = 3;
        final int colCols = 5;
        double[][] colTable = table(colRows, colCols);
        long[] rawCols = {colCols + 2, -4, 0, colCols};
        INDArray colsOut = Nd4j.zeros(DataType.FLOAT, 3, 4).assign(SENTINEL);
        execGatherInto(Nd4j.createFromArray(colTable).castTo(DataType.FLOAT),
                indexArray(rawCols, DataType.INT32, rawCols.length), 1, colsOut);
        assertEquals(gatherColumnsReferenceZeroFill(colTable, rawCols, colCols, DataType.FLOAT), colsOut,
                "prefilled axis-1 output: zero-filled columns");
        assertNoSentinel(colsOut, "prefilled axis-1 output");
    }

    // ── gather: wide INT64 indices ──────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather INT64 indices beyond 2^53 / int32 range zero-fill without truncation or overflow")
    void testGatherInt64ExtremeIndicesZeroFill(Nd4jBackend backend) {
        // Every value except the trailing "2" is out of range for both a 4-row and a 5-column
        // table; a lossy 32-/53-bit conversion must not accidentally land any of them in range.
        final long twoTo53 = 1L << 53;
        final long[] raw = {
                Long.MAX_VALUE, Long.MIN_VALUE, twoTo53 + 1, -(twoTo53 + 1),
                (1L << 32) + 1, -(1L << 32) + 2, 1L << 62, 2
        };

        final int rowsDim = 4;
        double[][] rowTable = table(rowsDim, 3);
        INDArray rows = execGather(Nd4j.createFromArray(rowTable), indexArray(raw, DataType.INT64, raw.length), 0,
                false);
        assertEquals(gatherRowsReferenceZeroFill(rowTable, raw, rowsDim, DataType.DOUBLE), rows,
                "INT64 extreme indices axis 0: zero-filled rows except the trailing in-range id");

        final int colsDim = 5;
        double[][] colTable = table(3, colsDim);
        INDArray cols = execGather(Nd4j.createFromArray(colTable), indexArray(raw, DataType.INT64, raw.length), 1,
                false);
        assertEquals(gatherColumnsReferenceZeroFill(colTable, raw, colsDim, DataType.DOUBLE), cols,
                "INT64 extreme indices axis 1: zero-filled columns except the trailing in-range id");

        // A lossy (int) truncation of Integer.MAX_VALUE/MIN_VALUE or -1 could alias an in-range
        // row; the 64-bit-width range test must still zero-fill all three, leaving only index 2.
        long[] raw32 = {Integer.MAX_VALUE, Integer.MIN_VALUE, -1, 2};
        INDArray rows32 = execGather(Nd4j.createFromArray(rowTable), indexArray(raw32, DataType.INT32, raw32.length),
                0, false);
        assertEquals(gatherRowsReferenceZeroFill(rowTable, raw32, rowsDim, DataType.DOUBLE), rows32,
                "INT32 extreme indices axis 0: zero-filled rows except the trailing in-range id");
    }

    // ── gather / gather_bp: every declared integer index dtype ──────────────

    /**
     * Signed narrow index dtypes declared by gather / gather_bp (ALL_INTS) beyond INT32/INT64.
     * The CUDA helpers convert them to INT64 on device; CPU reads them directly. Both must
     * zero-fill the signed value exactly like INT32/INT64.
     */
    private static final DataType[] NARROW_SIGNED_INDEX_TYPES = {DataType.BYTE, DataType.SHORT};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather with INT8 / INT16 / UINT8 indices zero-fills exactly like INT64 indices")
    void testGatherNarrowIndexTypesZeroFill(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 5;
        double[][] rowTable = table(rows, cols);
        double[][] colTable = table(rows, cols);
        final long[] signedRaw = {-3, -1, rows, 100, 2, 0, -128, 127};

        for (DataType dataType : new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF}) {
            INDArray rowInput = Nd4j.createFromArray(rowTable).castTo(dataType);
            INDArray colInput = Nd4j.createFromArray(colTable).castTo(dataType);
            for (DataType indexType : NARROW_SIGNED_INDEX_TYPES) {
                String label = "gather data=" + dataType + " indices=" + indexType;
                INDArray idx = indexArray(signedRaw, indexType, signedRaw.length);
                assertEquals(gatherRowsReferenceZeroFill(rowTable, signedRaw, rows, dataType),
                        execGather(rowInput, idx, 0, false), label + " axis 0: zero-filled rows");
                assertEquals(gatherColumnsReferenceZeroFill(colTable, signedRaw, cols, dataType),
                        execGather(colInput, idx, 1, false), label + " axis 1: zero-filled columns");
            }
        }

        // UINT8 must be read as an unsigned byte: a value past the signed INT8 range (> 127) must
        // be treated as its true unsigned magnitude, not as the negative value a sign
        // reinterpretation would produce. A 4- or 5-row table can't tell the difference (both
        // interpretations are out of range there), so this uses a table wide enough that only the
        // correct unsigned reading lands in range.
        final int wideRows = 210;
        double[][] wideTable = table(wideRows, 2);
        INDArray wideInput = Nd4j.createFromArray(wideTable);

        INDArray unsignedInRange = execGather(wideInput, indexArray(new long[]{200}, DataType.UBYTE, 1), 0, false);
        assertEquals(Nd4j.createFromArray(wideTable[200]).reshape(1, 2), unsignedInRange,
                "UINT8 200 must be read as unsigned (row 200), not sign-reinterpreted to -56 (which would zero-fill)");

        INDArray unsignedOutOfRange = execGather(wideInput, indexArray(new long[]{255}, DataType.UBYTE, 1), 0, false);
        assertEquals(Nd4j.zeros(DataType.DOUBLE, 1, 2), unsignedOutOfRange,
                "UINT8 255 on a 210-row table is out of range under either interpretation: zero-filled");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather reads INT16 / UINT8 index VIEWS (offset + stride) through their own strides")
    void testGatherNarrowIndexViewsZeroFill(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 3;
        double[][] table = table(rows, cols);
        INDArray input = Nd4j.createFromArray(table);

        // Storage [s0..s9]; the view takes elements 1, 3, 5, 7, 9 (offset 1, stride 2).
        long[] shortStorage = {9, -2, 9, 1, 9, 6, 9, 3, 9, -50};
        INDArray shortView = indexArray(shortStorage, DataType.SHORT, shortStorage.length)
                .get(NDArrayIndex.interval(1, 2, 10));
        assertTrue(shortView.isView() && shortView.offset() > 0 && shortView.stride(0) == 2,
                "fixture: INT16 index view with offset 1 and stride 2");
        long[] shortLogical = {-2, 1, 6, 3, -50};
        assertEquals(gatherRowsReferenceZeroFill(table, shortLogical, rows, DataType.DOUBLE),
                execGather(input, shortView, 0, false), "INT16 index view: zero-filled rows");

        long[] byteStorage = {0, 0, 250, 2, 1, 0};
        INDArray byteView = indexArray(byteStorage, DataType.UBYTE, byteStorage.length)
                .get(NDArrayIndex.interval(2, 6));
        assertTrue(byteView.isView() && byteView.offset() > 0, "fixture: UINT8 index view with offset 2");
        long[] byteLogical = {250, 2, 1, 0};
        assertEquals(gatherRowsReferenceZeroFill(table, byteLogical, rows, DataType.DOUBLE),
                execGather(input, byteView, 0, false), "UINT8 index view: zero-filled rows");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather_bp with INT8 / INT16 / UINT8 indices drops out-of-range gradients")
    void testGatherBpNarrowIndexTypesZeroFill(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 2;
        final long[] signedRaw = {-1, 5, 1, 3, -9};      // only 1 and 3 are in range [0, 4)
        final long[] unsignedRaw = {255, 1, 3, 0, 200};  // only 1, 3 and 0 are in range [0, 4)

        double[][] grad = new double[signedRaw.length][cols];
        for (int e = 0; e < grad.length; e++) {
            grad[e][0] = e + 1;
            grad[e][1] = 10.0 * (e + 1);
        }

        Object[][] cases = {
                {DataType.BYTE, signedRaw},
                {DataType.SHORT, signedRaw},
                {DataType.UBYTE, unsignedRaw},
        };
        for (DataType dataType : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (Object[] c : cases) {
                DataType indexType = (DataType) c[0];
                long[] raw = (long[]) c[1];
                String label = "gather_bp data=" + dataType + " indices=" + indexType;

                double[][] expected = new double[rows][cols];
                for (int e = 0; e < raw.length; e++) {
                    long idx = raw[e];
                    if (idx >= 0 && idx < rows) {
                        expected[(int) idx][0] += grad[e][0];
                        expected[(int) idx][1] += grad[e][1];
                    }
                }
                INDArray dInput = Nd4j.exec(DynamicCustomOp.builder("gather_bp")
                        .addInputs(Nd4j.createFromArray(new long[]{rows, cols}),
                                indexArray(raw, indexType, raw.length),
                                Nd4j.createFromArray(grad).castTo(dataType))
                        .addIntegerArguments(new long[]{0})
                        .build())[0];
                assertEquals(dataType, dInput.dataType(), label + ": dInput dtype");
                assertArrayEquals(new long[]{rows, cols}, dInput.shape(), label + ": dInput shape");
                assertEquals(Nd4j.createFromArray(expected).castTo(dataType), dInput,
                        label + ": out-of-range ids contribute no gradient; in-range ids receive theirs");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather_bp axis 1, rank-2 indices: duplicates accumulate, out-of-range drop, C/F layouts, large extents")
    void testGatherBpInnerAxisDuplicatesAndLayouts(Nd4jBackend backend) {
        // {outer, dim, inner, indexRows, indexCols}: a hand-sized case and one whose dInput spans
        // many threads, with about eight indices per gathered slice.
        final int[][] sizes = {{3, 5, 4, 2, 3}, {2, 50, 300, 20, 20}};
        final Random random = new Random(12345);
        for (int[] size : sizes) {
            final int outer = size[0];
            final int dim = size[1];
            final int inner = size[2];
            final int indexRows = size[3];
            final int indexCols = size[4];
            final int numIndices = indexRows * indexCols;
            final long[] raw = new long[numIndices];
            for (int k = 0; k < numIndices; k++) {
                raw[k] = random.nextInt(dim + 6) - 3;  // [-3, dim + 3)
            }
            raw[0] = dim - 1;  // a duplicated in-range slice
            raw[1] = dim - 1;
            raw[2] = -1;       // out of range on both sides
            raw[3] = dim;

            // gradOut [outer, indexRows, indexCols, inner] in C order; small integers stay exact in HALF.
            final double[] grad = new double[outer * numIndices * inner];
            final double[] expected = new double[outer * dim * inner];
            for (int o = 0; o < outer; o++) {
                for (int k = 0; k < numIndices; k++) {
                    for (int i = 0; i < inner; i++) {
                        double g = ((o * 7 + k * 3 + i) % 9) - 4;
                        grad[(o * numIndices + k) * inner + i] = g;
                        if (raw[k] >= 0 && raw[k] < dim) {
                            expected[(o * dim + (int) raw[k]) * inner + i] += g;
                        }
                    }
                }
            }

            for (DataType dataType : new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF}) {
                INDArray gradC = Nd4j.createFromArray(grad).reshape(outer, indexRows, indexCols, inner).castTo(dataType);
                INDArray want = Nd4j.createFromArray(expected).reshape(outer, dim, inner).castTo(dataType);
                for (DataType indexType : INDEX_TYPES) {
                    INDArray indicesC = indexArray(raw, indexType, indexRows, indexCols);
                    for (char order : new char[]{'c', 'f'}) {
                        String label = "gather_bp " + outer + "x" + dim + "x" + inner + " data=" + dataType
                                + " indices=" + indexType + " order=" + order;
                        INDArray dInput = Nd4j.exec(DynamicCustomOp.builder("gather_bp")
                                .addInputs(Nd4j.createFromArray(new long[]{outer, dim, inner}),
                                        indicesC.dup(order), gradC.dup(order))
                                .addIntegerArguments(new long[]{1})
                                .build())[0];
                        assertEquals(dataType, dInput.dataType(), label + ": dInput dtype");
                        assertArrayEquals(new long[]{outer, dim, inner}, dInput.shape(), label + ": dInput shape");
                        assertEquals(want, dInput,
                                label + ": duplicates sum into their slice, out-of-range ids contribute nothing");
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather checkIndices=true accepts in-range INT8 / UINT8 indices and rejects UINT8 200 on 4 rows")
    void testGatherCheckIndicesNarrowTypes(Nd4jBackend backend) {
        double[][] table = table(4, 3);
        INDArray input = Nd4j.createFromArray(table);
        assertEquals(gatherRowsReferenceZeroFill(table, new long[]{3, 0, 2}, 4, DataType.DOUBLE),
                execGather(input, indexArray(new long[]{3, 0, 2}, DataType.BYTE, 3), 0, true),
                "checkIndices=true, in-range INT8 indices");
        assertEquals(gatherRowsReferenceZeroFill(table, new long[]{1, 3}, 4, DataType.DOUBLE),
                execGather(input, indexArray(new long[]{1, 3}, DataType.UBYTE, 2), 0, true),
                "checkIndices=true, in-range UINT8 indices");
        INDArray outOfRangeUbyte = Nd4j.create(DataType.UBYTE, 2);
        outOfRangeUbyte.putScalar(0, 1);
        outOfRangeUbyte.putScalar(1, 200);
        assertThrows(RuntimeException.class,
                () -> execGather(input, outOfRangeUbyte, 0, true),
                "checkIndices=true must reject UINT8 index 200 (read unsigned) on a 4-row input");
    }

    // ── gather / embedding_lookup: floating-point indices are not a contract ─

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather and embedding_lookup reject floating-point index arrays")
    void testFloatIndicesRejected(Nd4jBackend backend) {
        INDArray input = Nd4j.createFromArray(table(4, 3));
        for (DataType floatType : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF}) {
            INDArray floatIndices = Nd4j.createFromArray(new double[]{0, 2}).castTo(floatType);
            assertThrows(RuntimeException.class, () -> execGather(input, floatIndices, 0, false),
                    "gather must reject " + floatType + " indices");
            assertThrows(RuntimeException.class,
                    () -> Nd4j.exec(new EmbeddingLookup(input, floatIndices, PartitionMode.MOD, null)),
                    "embedding_lookup must reject " + floatType + " ids");
        }
    }

    // ── gather: checkIndices=true is still a hard error ─────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather with checkIndices=true (explicit or default) still rejects out-of-range host indices")
    void testGatherCheckIndicesTrueStillRejectsOutOfRange(Nd4jBackend backend) {
        INDArray input = Nd4j.createFromArray(table(4, 3));
        INDArray outOfRange = Nd4j.createFromArray(new long[]{1, 4});
        INDArray negative = Nd4j.createFromArray(new int[]{-1, 2});

        assertThrows(RuntimeException.class, () -> execGather(input, outOfRange, 0, true),
                "gather checkIndices=true must reject index 4 on a 4-row input");
        assertThrows(RuntimeException.class, () -> execGather(input, negative, 0, true),
                "gather checkIndices=true must reject index -1");
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(DynamicCustomOp.builder("gather")
                        .addInputs(input, outOfRange)
                        .addIntegerArguments(new long[]{0})
                        .build()),
                "gather with no boolean argument defaults to checkIndices=true and must reject index 4");
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new Gather(input, outOfRange, 0)),
                "Gather(INDArray, INDArray, axis) passes no checkIndices flag and must reject index 4");
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(DynamicCustomOp.builder("gather")
                        .addInputs(input)
                        .addIntegerArguments(new long[]{0, 1, 9})
                        .addBooleanArguments(true)
                        .build()),
                "gather IArg indices with checkIndices=true must reject index 9");

        // The same flag on in-range indices is not an error.
        INDArray inRange = execGather(input, Nd4j.createFromArray(new long[]{3, 0}), 0, true);
        assertEquals(gatherRowsReferenceZeroFill(table(4, 3), new long[]{3, 0}, 4, DataType.DOUBLE), inRange,
                "gather checkIndices=true with in-range indices");
    }

    // ── gather_nd ───────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather_nd zero-fills the whole gathered slice when ANY coordinate is out of range")
    void testGatherNdZeroFillsPerCoordinate(Nd4jBackend backend) {
        final int rows = 3;
        final int cols = 4;
        double[][] table = table(rows, cols);
        INDArray input = Nd4j.createFromArray(table);

        for (DataType indexType : INDEX_TYPES) {
            // Full coordinates -> scalars. Pair (1, 9) has one in-range coordinate (row 1) but an
            // out-of-range column (9 >= 4): the WHOLE slice zero-fills, not a per-coordinate clamp
            // that would read (1, 3).
            long[] raw = {-1, 2, 5, -7, 1, 9, 2, 3, -4, 100};
            long[][] coords = {{-1, 2}, {5, -7}, {1, 9}, {2, 3}, {-4, 100}};
            INDArray actual = execGatherNd(input, indexArray(raw, indexType, 5, 2));
            double[] expected = new double[coords.length];
            for (int i = 0; i < coords.length; i++) {
                long r = coords[i][0];
                long c = coords[i][1];
                expected[i] = (r >= 0 && r < rows && c >= 0 && c < cols) ? table[(int) r][(int) c] : 0.0;
            }
            assertArrayEquals(new long[]{5}, actual.shape(), "gather_nd full coords " + indexType + ": shape");
            assertEquals(Nd4j.createFromArray(expected), actual, "gather_nd full coords " + indexType);

            // Row prefixes -> rows. Only row 1 is in range; -3, 7 and 3 all zero-fill their whole row.
            long[] rawRows = {-3, 7, 1, 3};
            INDArray rowsOut = execGatherNd(input, indexArray(rawRows, indexType, 4, 1));
            assertArrayEquals(new long[]{4, cols}, rowsOut.shape(), "gather_nd row prefixes " + indexType + ": shape");
            assertEquals(gatherRowsReferenceZeroFill(table, rawRows, rows, DataType.DOUBLE), rowsOut,
                    "gather_nd row prefixes " + indexType);
        }

        // Rank-3 input [2, 3, 4], two-coordinate prefix -> [4]-vectors. Pair (5, -2) has BOTH
        // coordinates out of range; only (1, 1) is fully in range.
        double[] cube = new double[2 * 3 * 4];
        for (int i = 0; i < cube.length; i++) {
            cube[i] = i + 1;
        }
        INDArray input3 = Nd4j.create(cube, new long[]{2, 3, 4}, DataType.DOUBLE);
        long[] raw3 = {-1, 7, 5, -2, 1, 1};
        long[][] coords3 = {{-1, 7}, {5, -2}, {1, 1}};
        INDArray actual3 = execGatherNd(input3, indexArray(raw3, DataType.INT32, 3, 2));
        double[] expected3 = new double[3 * 4];
        for (int i = 0; i < coords3.length; i++) {
            long d0 = coords3[i][0];
            long d1 = coords3[i][1];
            boolean inRange = d0 >= 0 && d0 < 2 && d1 >= 0 && d1 < 3;
            for (int k = 0; k < 4; k++) {
                expected3[i * 4 + k] = inRange ? cube[(int) ((d0 * 3 + d1) * 4 + k)] : 0.0;
            }
        }
        assertEquals(Nd4j.create(expected3, new long[]{3, 4}, DataType.DOUBLE), actual3,
                "gather_nd rank-3 prefix: any out-of-range coordinate zero-fills the whole 4-vector");

        // INT64 extremes per coordinate. Pair 1's column aliases an in-range column (2) in its low
        // 32 bits but is far out of range at full 64-bit width: the range test must compare the
        // full width, so it must still zero-fill. Pair 2 is genuinely in range (real data, not
        // zero). Pair 3's row is Long.MIN_VALUE (out of range regardless of width).
        long[] extreme = {2, (1L << 32) + 2, 2, 3, Long.MIN_VALUE, 1};
        INDArray extremeActual = execGatherNd(input, indexArray(extreme, DataType.INT64, 3, 2));
        assertEquals(Nd4j.createFromArray(0.0, table[2][3], 0.0), extremeActual,
                "gather_nd INT64 extreme coordinates: the truncation trap and Long.MIN_VALUE both zero-fill, "
                        + "the genuinely in-range pair does not");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather_nd with an explicit checkIndices=true still rejects out-of-range host indices")
    void testGatherNdCheckIndicesTrueRejectsOutOfRange(Nd4jBackend backend) {
        INDArray input = Nd4j.createFromArray(table(3, 4));
        INDArray indices = Nd4j.createFromArray(new int[][]{{1, 5}});
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(DynamicCustomOp.builder("gather_nd")
                        .addInputs(input, indices)
                        .addBooleanArguments(true)
                        .build()),
                "gather_nd checkIndices=true must reject coordinate 5 on a 4-column input");
    }

    // ── embedding_lookup ────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("embedding_lookup zero-fills out-of-range ids instead of clamping to a table row")
    void testEmbeddingLookupZeroFillsOutOfRange(Nd4jBackend backend) {
        double[][] table = table(5, 2);
        final int vocab = 5;
        for (DataType indexType : INDEX_TYPES) {
            long[] raw = {-1, 7, 2, 5, -100, 4};
            INDArray actual = Nd4j.exec(new EmbeddingLookup(Nd4j.createFromArray(table),
                    indexArray(raw, indexType, raw.length), PartitionMode.MOD, null))[0];
            assertArrayEquals(new long[]{raw.length, 2}, actual.shape(), "embedding_lookup " + indexType + ": shape");
            assertEquals(gatherRowsReferenceZeroFill(table, raw, vocab, DataType.DOUBLE), actual,
                    "embedding_lookup " + indexType + ": zero-filled rows");
        }
    }

    // ── per_layer_embedding ─────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("per_layer_embedding zero-fills the PLE term for an out-of-range token id: out = hidden")
    void testPerLayerEmbeddingZeroFillsOutOfRangeTokenIds(Nd4jBackend backend) {
        final int batch = 2;
        final int seq = 3;
        final int hidden = 4;
        final int vocab = 5;
        final double scale = 0.5;
        final long[] raw = {-1, vocab, 2, 100, -100, 4};

        double[] h = new double[batch * seq * hidden];
        for (int i = 0; i < h.length; i++) {
            h[i] = i / 4.0;
        }
        double[][] ple = table(vocab, hidden);

        for (DataType dataType : new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF}) {
            for (DataType indexType : INDEX_TYPES) {
                String label = "per_layer_embedding data=" + dataType + " ids=" + indexType;
                INDArray hiddenStates = Nd4j.create(h, new long[]{batch, seq, hidden}, DataType.DOUBLE)
                        .castTo(dataType);
                INDArray weight = Nd4j.createFromArray(ple).castTo(dataType);
                INDArray tokenIds = indexArray(raw, indexType, batch, seq);

                INDArray actual = Nd4j.exec(new PerLayerEmbedding(hiddenStates, weight, tokenIds, scale))[0];
                double[] expected = new double[h.length];
                for (int p = 0; p < batch * seq; p++) {
                    long id = raw[p];
                    boolean inRange = id >= 0 && id < vocab;
                    for (int d = 0; d < hidden; d++) {
                        expected[p * hidden + d] = h[p * hidden + d] + (inRange ? scale * ple[(int) id][d] : 0.0);
                    }
                }
                assertEquals(dataType, actual.dataType(), label + ": output dtype");
                assertArrayEquals(new long[]{batch, seq, hidden}, actual.shape(), label + ": output shape");
                assertEquals(Nd4j.create(expected, new long[]{batch, seq, hidden}, DataType.DOUBLE).castTo(dataType),
                        actual, label + ": zero-filled PLE term for out-of-range ids");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("per_layer_embedding with an empty table (vocab_size == 0) reduces to a copy of hidden_states")
    void testPerLayerEmbeddingEmptyVocabEqualsHiddenStates(Nd4jBackend backend) {
        final int batch = 2;
        final int seq = 3;
        final int hidden = 4;

        double[] h = new double[batch * seq * hidden];
        for (int i = 0; i < h.length; i++) {
            h[i] = i + 1.0;
        }
        INDArray hiddenStates = Nd4j.create(h, new long[]{batch, seq, hidden}, DataType.DOUBLE);
        INDArray emptyWeight = Nd4j.create(DataType.DOUBLE, 0, hidden);
        assertTrue(emptyWeight.isEmpty(), "fixture: vocab_size == 0 table is empty");
        // Every id -- including small, in-range-looking ones -- is out of range against an empty
        // table, so the PLE term is zero everywhere and the op reduces to a copy of hidden_states.
        INDArray tokenIds = Nd4j.createFromArray(new long[][]{{0, 1, 2}, {0, 0, 3}});

        INDArray actual = Nd4j.exec(new PerLayerEmbedding(hiddenStates, emptyWeight, tokenIds, 1.0))[0];
        assertArrayEquals(new long[]{batch, seq, hidden}, actual.shape(), "empty-vocab output shape");
        assertEquals(hiddenStates, actual, "empty-vocab output equals hidden_states exactly");
    }

    // ── csr_edge_gather / csr_edge_gather_bp ────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("csr_edge_gather zero-fills the edge row for an out-of-range column id")
    void testCsrEdgeGatherZeroFillsOutOfRangeColumnIds(Nd4jBackend backend) {
        double[][] nodes = table(3, 2);
        final int n = 3;
        Object[][] cases = {
                {DataType.INT32, new long[]{-2, 0, 3, 7, 1, Integer.MIN_VALUE, Integer.MAX_VALUE}},
                {DataType.INT64, new long[]{Long.MAX_VALUE, -1, 2, Long.MIN_VALUE, (1L << 32) + 1}},
        };
        for (DataType dataType : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (Object[] c : cases) {
                DataType indexType = (DataType) c[0];
                long[] raw = (long[]) c[1];
                String label = "csr_edge_gather data=" + dataType + " colIdx=" + indexType;
                INDArray x = Nd4j.createFromArray(nodes).castTo(dataType);
                INDArray actual = Nd4j.exec(new CsrEdgeGather(indexArray(raw, indexType, raw.length), x))[0];
                assertArrayEquals(new long[]{raw.length, 2}, actual.shape(), label + ": output shape");
                assertEquals(gatherRowsReferenceZeroFill(nodes, raw, n, dataType), actual,
                        label + ": zero-filled node rows");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("csr_edge_gather with an empty node table (n == 0) produces all-zero edge features")
    void testCsrEdgeGatherEmptyNodeTableProducesZeros(Nd4jBackend backend) {
        final int nnz = 3;
        final int f = 2;
        INDArray emptyNodes = Nd4j.create(DataType.DOUBLE, 0, f);
        assertTrue(emptyNodes.isEmpty(), "fixture: n == 0 node table is empty");
        INDArray colIdx = Nd4j.createFromArray(new long[]{0, 1, 5});

        INDArray actual = Nd4j.exec(new CsrEdgeGather(colIdx, emptyNodes))[0];
        assertArrayEquals(new long[]{nnz, f}, actual.shape(), "empty node table: output shape");
        assertEquals(Nd4j.zeros(DataType.DOUBLE, nnz, f), actual, "empty node table: every edge row is zero");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("csr_edge_gather_bp drops the gradient of an out-of-range edge; in-range duplicates still accumulate")
    void testCsrEdgeGatherBpZeroFillsOutOfRangeGradients(Nd4jBackend backend) {
        // n = 3 (valid ids 0, 1, 2). Edges 0 (-1), 1 (5) and 4 (3) are out of range and contribute
        // no gradient. Edges 3 and 6 both reference node 0 and must accumulate; edge 2 is the only
        // contributor to node 1; node 2 receives nothing.
        final long[] raw = {-1, 5, 1, 0, 3, -9, 0};
        final int nnz = raw.length;
        final int n = 3;
        double[][] grad = new double[nnz][2];
        for (int e = 0; e < nnz; e++) {
            grad[e][0] = e + 1;
            grad[e][1] = 10.0 * (e + 1);
        }
        double[][] expected = {
                {grad[3][0] + grad[6][0], grad[3][1] + grad[6][1]},
                {grad[2][0], grad[2][1]},
                {0.0, 0.0},
        };

        for (DataType dataType : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (DataType indexType : INDEX_TYPES) {
                String label = "csr_edge_gather_bp data=" + dataType + " colIdx=" + indexType;
                INDArray x = Nd4j.zeros(dataType, n, 2).assign(SENTINEL);
                INDArray gradEdge = Nd4j.createFromArray(grad).castTo(dataType);
                INDArray dX = Nd4j.exec(new CsrEdgeGatherBp(indexArray(raw, indexType, nnz), x, gradEdge))[0];
                assertArrayEquals(new long[]{n, 2}, dX.shape(), label + ": dX shape");
                assertEquals(Nd4j.createFromArray(expected).castTo(dataType), dX,
                        label + ": out-of-range edges contribute nothing; in-range duplicates sum");
            }
        }

        // Extreme INT64 ids: only the genuinely in-range id (1) contributes; MAX_VALUE contributes
        // nothing even though it appears twice.
        long[] extreme = {Long.MAX_VALUE, Long.MIN_VALUE, 1, Long.MAX_VALUE};
        INDArray g = Nd4j.createFromArray(new double[][]{{1, 2}, {3, 4}, {5, 6}, {7, 8}});
        INDArray dX = Nd4j.exec(new CsrEdgeGatherBp(indexArray(extreme, DataType.INT64, 4),
                Nd4j.zeros(DataType.DOUBLE, n, 2), g))[0];
        assertEquals(Nd4j.createFromArray(new double[][]{{0, 0}, {5, 6}, {0, 0}}), dX,
                "csr_edge_gather_bp INT64 extreme ids contribute nothing; only the in-range id (row 1) receives its gradient");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("csr_edge_gather_bp with an empty node table (n == 0) produces a shape-[0, F] gradient")
    void testCsrEdgeGatherBpEmptyNodeTableProducesZeroGradient(Nd4jBackend backend) {
        final int f = 2;
        INDArray emptyNodes = Nd4j.create(DataType.DOUBLE, 0, f);
        assertTrue(emptyNodes.isEmpty(), "fixture: n == 0 node table is empty");
        INDArray colIdx = Nd4j.createFromArray(new long[]{0, 1, 5});
        INDArray gradEdge = Nd4j.createFromArray(new double[][]{{1, 2}, {3, 4}, {5, 6}});

        INDArray dX = Nd4j.exec(new CsrEdgeGatherBp(colIdx, emptyNodes, gradEdge))[0];
        assertArrayEquals(new long[]{0, f}, dX.shape(), "empty node table: dX shape");
        assertTrue(dX.isEmpty(), "empty node table: dX has no rows to hold a gradient");
    }

    // ── helpers ─────────────────────────────────────────────────────────────

    private static INDArray execGather(INDArray input, INDArray indices, int axis, boolean checkIndices) {
        return Nd4j.exec(DynamicCustomOp.builder("gather")
                .addInputs(input, indices)
                .addIntegerArguments(new long[]{axis})
                .addBooleanArguments(checkIndices)
                .build())[0];
    }

    private static void execGatherInto(INDArray input, INDArray indices, int axis, INDArray output) {
        Nd4j.exec(DynamicCustomOp.builder("gather")
                .addInputs(input, indices)
                .addOutputs(output)
                .addIntegerArguments(new long[]{axis})
                .addBooleanArguments(false)
                .build());
    }

    /** {@code iArgs} = [axis, idx0, idx1, ...]; no indices input array. */
    private static INDArray execGatherIntArgs(INDArray input, long[] iArgs) {
        return Nd4j.exec(DynamicCustomOp.builder("gather")
                .addInputs(input)
                .addIntegerArguments(iArgs)
                .addBooleanArguments(false)
                .build())[0];
    }

    private static INDArray execGatherNd(INDArray input, INDArray indices) {
        return Nd4j.exec(DynamicCustomOp.builder("gather_nd")
                .addInputs(input, indices)
                .build())[0];
    }

    private static INDArray indexArray(long[] values, DataType indexType, long... shape) {
        INDArray flat;
        if (indexType == DataType.INT64) {
            flat = Nd4j.createFromArray(values);
        } else if (indexType == DataType.INT32) {
            int[] ints = new int[values.length];
            for (int i = 0; i < values.length; i++) {
                assertEquals(values[i], (long) (int) values[i], "fixture: INT32 index " + values[i] + " fits");
                ints[i] = (int) values[i];
            }
            flat = Nd4j.createFromArray(ints);
        } else if (indexType == DataType.BYTE || indexType == DataType.SHORT || indexType == DataType.UBYTE) {
            long min = indexType == DataType.BYTE ? Byte.MIN_VALUE : indexType == DataType.SHORT ? Short.MIN_VALUE : 0;
            long max = indexType == DataType.BYTE ? Byte.MAX_VALUE : indexType == DataType.SHORT ? Short.MAX_VALUE : 255;
            for (long v : values) {
                assertTrue(v >= min && v <= max, "fixture: " + indexType + " index " + v + " fits");
            }
            flat = Nd4j.createFromArray(values).castTo(indexType);
            for (int i = 0; i < values.length; i++) {
                assertEquals(values[i], flat.getLong(i), "fixture: " + indexType + " index " + i + " round-trips");
            }
        } else {
            throw new IllegalArgumentException("index dtype " + indexType);
        }
        INDArray shaped = flat.reshape(shape);
        assertEquals(indexType, shaped.dataType(), "fixture: index dtype");
        return shaped;
    }

    /** table[r][c] = 10 r + c + 1: distinct, non-zero and exact in HALF / INT32. */
    private static double[][] table(int rows, int cols) {
        double[][] t = new double[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                t[r][c] = 10.0 * r + c + 1;
            }
        }
        return t;
    }

    /**
     * Zero-fill reference for gathering along axis 0: row {@code i} is {@code t[rawIdx[i]]} when
     * {@code rawIdx[i]} is in {@code [0, dim)}, otherwise an all-zero row of {@code t[0].length}
     * elements (ADR 0128).
     */
    private static INDArray gatherRowsReferenceZeroFill(double[][] t, long[] rawIdx, long dim, DataType dataType) {
        final int cols = t[0].length;
        double[][] out = new double[rawIdx.length][cols];
        for (int i = 0; i < rawIdx.length; i++) {
            long idx = rawIdx[i];
            if (idx >= 0 && idx < dim) {
                out[i] = t[(int) idx].clone();
            }
            // else: row stays zero-initialized -- the zero-fill contract.
        }
        return Nd4j.createFromArray(out).castTo(dataType);
    }

    /**
     * Zero-fill reference for gathering along axis 1: column {@code j} is {@code t[r][rawIdx[j]]}
     * for every row {@code r} when {@code rawIdx[j]} is in {@code [0, dim)}, otherwise an all-zero
     * column (ADR 0128).
     */
    private static INDArray gatherColumnsReferenceZeroFill(double[][] t, long[] rawIdx, long dim, DataType dataType) {
        final int rows = t.length;
        double[][] out = new double[rows][rawIdx.length];
        for (int r = 0; r < rows; r++) {
            for (int j = 0; j < rawIdx.length; j++) {
                long idx = rawIdx[j];
                out[r][j] = (idx >= 0 && idx < dim) ? t[r][(int) idx] : 0.0;
            }
        }
        return Nd4j.createFromArray(out).castTo(dataType);
    }

    private static void assertUntouched(INDArray parent, boolean[][] covered, String context) {
        for (int r = 0; r < covered.length; r++) {
            for (int c = 0; c < covered[r].length; c++) {
                if (!covered[r][c]) {
                    assertEquals(SENTINEL, parent.getDouble(r, c), 0.0,
                            context + ": parent element (" + r + "," + c + ") outside the view was overwritten");
                }
            }
        }
    }

    private static void assertNoSentinel(INDArray output, String context) {
        double[] values = output.dup('c').toDoubleVector();
        for (int i = 0; i < values.length; i++) {
            assertFalse(values[i] == SENTINEL, context + ": element " + i + " was never written");
        }
    }
}
