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
 * <p>Contract: an index that is negative or {@code >= dim} is CLAMPED to {@code [0, dim - 1]}
 * per axis (gather, embedding_lookup, per_layer_embedding, csr_edge_gather) or per coordinate
 * (gather_nd). Negative indices are NOT wrapped Python-style: {@code -1} reads index 0, not
 * {@code dim - 1}. csr_edge_gather_bp scatters each edge gradient into the clamped node row, so
 * two out-of-range edges that clamp to the same row accumulate.</p>
 *
 * <p>gather's {@code B_ARG(0)} (checkIndices) defaults to true when no boolean argument is
 * supplied (gather.cpp: {@code block.getBArguments()->empty() ? true : B_ARG(0)}), and with it
 * the eager op rejects out-of-range host indices via {@code REQUIRE_TRUE}. Every clamp case for
 * gather therefore passes {@code checkIndices=false} explicitly; the rejection itself is pinned
 * by {@link #testGatherCheckIndicesTrueStillRejectsOutOfRange}. gather_nd's checkIndices
 * defaults to false (gatherNd.cpp {@code B_ARG(0)} with empty-default false).</p>
 *
 * <p>All values are small integers (or quarter-integers) that are exact in HALF, FLOAT, DOUBLE
 * and INT32, so every comparison is exact. References are built by hand in Java from the
 * clamped index lists, independent of any native code path.</p>
 */
@NativeTag
@Tag(TagNames.FULL_CI)
@DisplayName("Gather family: out-of-range indices clamp to [0, dim-1] (CPU / CUDA)")
class GatherFamilyOutOfRangeClampTest extends BaseNd4jTestWithBackends {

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
    @DisplayName("gather axis 0: -3, -1, dim, dim+5 clamp to rows 0 / 0 / dim-1 / dim-1")
    void testGatherAxis0ClampsOutOfRange(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 3;
        final long[] raw = {-3, -1, rows, rows + 5, 2, 0, 3};
        final long[] clamped = {0, 0, 3, 3, 2, 0, 3};
        assertArrayEquals(clamped, clampAll(raw, rows), "fixture: hand-clamped indices");

        for (DataType dataType : GATHER_DATA_TYPES) {
            for (DataType indexType : INDEX_TYPES) {
                String label = "gather axis 0 data=" + dataType + " indices=" + indexType;
                double[][] table = table(rows, cols);
                INDArray input = Nd4j.createFromArray(table).castTo(dataType);
                INDArray indices = indexArray(raw, indexType, raw.length);

                INDArray actual = execGather(input, indices, 0, false);
                INDArray expected = gatherRowsReference(table, clamped, dataType);
                assertEquals(dataType, actual.dataType(), label + ": output dtype");
                assertArrayEquals(new long[]{raw.length, cols}, actual.shape(), label + ": output shape");
                assertEquals(expected, actual, label + ": clamped rows");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather axis 0 with rank-2 indices: every out-of-range entry clamps independently")
    void testGatherAxis0Rank2IndicesClamp(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 3;
        final long[] raw = {-1, 5, 2, 7, -100, 3};
        final long[] clamped = {0, 3, 2, 3, 0, 3};
        double[][] table = table(rows, cols);
        for (DataType indexType : INDEX_TYPES) {
            String label = "gather axis 0 rank-2 indices=" + indexType;
            INDArray indices = indexArray(raw, indexType, 2, 3);
            INDArray actual = execGather(Nd4j.createFromArray(table), indices, 0, false);
            INDArray expected = gatherRowsReference(table, clamped, DataType.DOUBLE).reshape(2, 3, cols);
            assertArrayEquals(new long[]{2, 3, cols}, actual.shape(), label + ": output shape");
            assertEquals(expected, actual, label + ": clamped rows");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather axis 1: -3, -1, dim, dim+5 clamp to columns 0 / 0 / dim-1 / dim-1")
    void testGatherAxis1ClampsOutOfRange(Nd4jBackend backend) {
        final int rows = 3;
        final int cols = 5;
        final long[] raw = {-3, -1, cols, cols + 5, 2, 4, 0};
        final long[] clamped = {0, 0, 4, 4, 2, 4, 0};
        assertArrayEquals(clamped, clampAll(raw, cols), "fixture: hand-clamped indices");

        for (DataType dataType : GATHER_DATA_TYPES) {
            for (DataType indexType : INDEX_TYPES) {
                String label = "gather axis 1 data=" + dataType + " indices=" + indexType;
                double[][] table = table(rows, cols);
                INDArray input = Nd4j.createFromArray(table).castTo(dataType);
                INDArray indices = indexArray(raw, indexType, raw.length);

                INDArray actual = execGather(input, indices, 1, false);
                INDArray expected = gatherColumnsReference(table, clamped, dataType);
                assertEquals(dataType, actual.dataType(), label + ": output dtype");
                assertArrayEquals(new long[]{rows, raw.length}, actual.shape(), label + ": output shape");
                assertEquals(expected, actual, label + ": clamped columns");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather on F-order and non-zero-offset input views clamps with the view's own strides")
    void testGatherInputLayoutsClamp(Nd4jBackend backend) {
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
        final long[] clampedRows = {0, rows - 1, 1, rows - 1};
        final long[] rawCols = {cols + 1, -7, 3, cols};
        final long[] clampedCols = {cols - 1, 0, 3, cols - 1};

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
            assertEquals(gatherRowsReference(logical, clampedRows, DataType.DOUBLE), axis0,
                    "gather axis 0 on " + layout + " input");
            INDArray axis1 = execGather(input, indexArray(rawCols, DataType.INT32, rawCols.length), 1, false);
            assertEquals(gatherColumnsReference(logical, clampedCols, DataType.DOUBLE), axis1,
                    "gather axis 1 on " + layout + " input");
        }
    }

    // ── gather: indices as integer arguments (no indices array) ─────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather with indices as IArgs [axis, idx...] clamps; [axis, idx] is the scalar-index form")
    void testGatherIntArgIndicesClamp(Nd4jBackend backend) {
        // gather.cpp: with no indices input, iArgs = [axis, idx0, idx1, ...]; numI == 2 means a
        // single scalar index (output rank = input rank - 1), numI > 2 a vector of numI - 1 indices.
        double[][] rowTable = table(4, 3);
        INDArray rowInput = Nd4j.createFromArray(rowTable);
        INDArray vectorRows = execGatherIntArgs(rowInput, new long[]{0, -3, -1, 4, 9, 2});
        assertArrayEquals(new long[]{5, 3}, vectorRows.shape(), "IArg vector axis 0: output shape");
        assertEquals(gatherRowsReference(rowTable, new long[]{0, 0, 3, 3, 2}, DataType.DOUBLE), vectorRows,
                "IArg vector axis 0: clamped rows");

        double[][] colTable = table(3, 5);
        INDArray colInput = Nd4j.createFromArray(colTable);
        INDArray vectorCols = execGatherIntArgs(colInput, new long[]{1, -1, 5, 2, 12});
        assertArrayEquals(new long[]{3, 4}, vectorCols.shape(), "IArg vector axis 1: output shape");
        assertEquals(gatherColumnsReference(colTable, new long[]{0, 4, 2, 4}, DataType.DOUBLE), vectorCols,
                "IArg vector axis 1: clamped columns");

        INDArray scalarHigh = execGatherIntArgs(rowInput, new long[]{0, 7});
        assertArrayEquals(new long[]{3}, scalarHigh.shape(), "IArg scalar index 7: output shape");
        assertEquals(Nd4j.createFromArray(rowTable[3]), scalarHigh, "IArg scalar index 7 reads the last row");

        INDArray scalarNegative = execGatherIntArgs(rowInput, new long[]{0, -2});
        assertEquals(Nd4j.createFromArray(rowTable[0]), scalarNegative,
                "IArg scalar index -2 reads row 0 (clamped, not wrapped to row 2)");

        INDArray scalarColumn = execGatherIntArgs(colInput, new long[]{1, 40});
        assertArrayEquals(new long[]{3}, scalarColumn.shape(), "IArg scalar column 40: output shape");
        assertEquals(Nd4j.createFromArray(column(colTable, 4)), scalarColumn,
                "IArg scalar column index 40 reads the last column");
    }

    // ── gather: rank-0 indices ──────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather with a rank-0 indices array clamps a scalar out-of-range index")
    void testGatherScalarIndexClamp(Nd4jBackend backend) {
        double[][] table = table(4, 3);
        INDArray input = Nd4j.createFromArray(table);

        INDArray high = execGather(input, Nd4j.scalar(DataType.INT64, 7L), 0, false);
        assertArrayEquals(new long[]{3}, high.shape(), "scalar index 7 axis 0: output shape");
        assertEquals(Nd4j.createFromArray(table[3]), high, "scalar index 7 axis 0 reads the last row");

        INDArray negative = execGather(input, Nd4j.scalar(DataType.INT32, -5), 0, false);
        assertEquals(Nd4j.createFromArray(table[0]), negative, "scalar index -5 axis 0 reads row 0");

        INDArray minusOne = execGather(input, Nd4j.scalar(DataType.INT64, -1L), 0, false);
        assertEquals(Nd4j.createFromArray(table[0]), minusOne,
                "scalar index -1 axis 0 reads row 0 (not wrapped to the last row)");
        assertNotEquals(Nd4j.createFromArray(table[3]), minusOne,
                "scalar index -1 must not wrap to the last row");

        INDArray column = execGather(input, Nd4j.scalar(DataType.INT32, 9), 1, false);
        assertArrayEquals(new long[]{4}, column.shape(), "scalar index 9 axis 1: output shape");
        assertEquals(Nd4j.createFromArray(column(table, 2)), column, "scalar index 9 axis 1 reads the last column");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather on a rank-1 input clamps vector and scalar out-of-range indices")
    void testGatherRank1InputClamp(Nd4jBackend backend) {
        double[] x = {11, 12, 13, 14, 15, 16};
        INDArray input = Nd4j.createFromArray(x);
        for (DataType indexType : INDEX_TYPES) {
            long[] raw = {-2, 0, 5, 6, 100, 3, -1};
            INDArray actual = execGather(input, indexArray(raw, indexType, raw.length), 0, false);
            INDArray expected = Nd4j.createFromArray(new double[]{11, 11, 16, 16, 16, 14, 11});
            assertArrayEquals(new long[]{raw.length}, actual.shape(), "rank-1 input " + indexType + ": shape");
            assertEquals(expected, actual, "rank-1 input " + indexType + ": clamped elements");
        }

        INDArray scalarHigh = execGather(input, Nd4j.scalar(DataType.INT64, 6L), 0, false);
        assertEquals(0, scalarHigh.rank(), "rank-1 input, scalar index: rank-0 output");
        assertEquals(16.0, scalarHigh.getDouble(0), 0.0, "rank-1 input, scalar index 6 reads the last element");

        INDArray scalarLow = execGather(input, Nd4j.scalar(DataType.INT32, -1), 0, false);
        assertEquals(11.0, scalarLow.getDouble(0), 0.0, "rank-1 input, scalar index -1 reads element 0");
    }

    // ── gather: caller-provided outputs ─────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather into a stepped / transposed output view writes only the view, with clamped values")
    void testGatherIntoStridedOutputViewClamps(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 3;
        double[][] table = table(rows, cols);
        INDArray input = Nd4j.createFromArray(table);
        final long[] raw = {-3, -1, rows, rows + 5, 2};
        final long[] clamped = {0, 0, 3, 3, 2};
        INDArray expected = gatherRowsReference(table, clamped, DataType.DOUBLE);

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
        assertEquals(expected, stepped, "stepped output view: clamped rows");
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
        assertEquals(expected, transposed, "transposed output view: clamped rows");
        assertUntouched(parent2, transposedCovered, "transposed output view");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather into a 999-prefilled output overwrites every element with clamped values")
    void testGatherPrefilledOutputFullyOverwritten(Nd4jBackend backend) {
        double[][] rowTable = table(4, 3);
        long[] rawRows = {-3, -1, 4, 9, 2};
        INDArray rowsOut = Nd4j.zeros(DataType.DOUBLE, 5, 3).assign(SENTINEL);
        execGatherInto(Nd4j.createFromArray(rowTable), indexArray(rawRows, DataType.INT64, rawRows.length), 0,
                rowsOut);
        assertEquals(gatherRowsReference(rowTable, new long[]{0, 0, 3, 3, 2}, DataType.DOUBLE), rowsOut,
                "prefilled axis-0 output: clamped rows");
        assertNoSentinel(rowsOut, "prefilled axis-0 output");

        double[][] colTable = table(3, 5);
        long[] rawCols = {7, -4, 0, 5};
        INDArray colsOut = Nd4j.zeros(DataType.FLOAT, 3, 4).assign(SENTINEL);
        execGatherInto(Nd4j.createFromArray(colTable).castTo(DataType.FLOAT),
                indexArray(rawCols, DataType.INT32, rawCols.length), 1, colsOut);
        assertEquals(gatherColumnsReference(colTable, new long[]{4, 0, 0, 4}, DataType.FLOAT), colsOut,
                "prefilled axis-1 output: clamped columns");
        assertNoSentinel(colsOut, "prefilled axis-1 output");
    }

    // ── gather: wide INT64 indices ──────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather INT64 indices beyond 2^53 / int32 range clamp without truncation or overflow")
    void testGatherInt64ExtremeIndicesClamp(Nd4jBackend backend) {
        // Each value is chosen so a lossy conversion lands on a different row than the clamp:
        // Long.MAX_VALUE -> (int) -1, 2^32 + 1 -> (int) 1, -(2^32) + 2 -> (int) 2,
        // Long.MIN_VALUE -> negation overflows, 2^53 + 1 is not representable as a double.
        final long twoTo53 = 1L << 53;
        final long[] raw = {
                Long.MAX_VALUE, Long.MIN_VALUE, twoTo53 + 1, -(twoTo53 + 1),
                (1L << 32) + 1, -(1L << 32) + 2, 1L << 62, 2
        };
        final long[] clampedRows = {3, 0, 3, 0, 3, 0, 3, 2};
        final long[] clampedCols = {4, 0, 4, 0, 4, 0, 4, 2};

        double[][] rowTable = table(4, 3);
        INDArray rows = execGather(Nd4j.createFromArray(rowTable), indexArray(raw, DataType.INT64, raw.length), 0,
                false);
        assertEquals(gatherRowsReference(rowTable, clampedRows, DataType.DOUBLE), rows,
                "INT64 extreme indices axis 0: clamped rows");

        double[][] colTable = table(3, 5);
        INDArray cols = execGather(Nd4j.createFromArray(colTable), indexArray(raw, DataType.INT64, raw.length), 1,
                false);
        assertEquals(gatherColumnsReference(colTable, clampedCols, DataType.DOUBLE), cols,
                "INT64 extreme indices axis 1: clamped columns");

        long[] raw32 = {Integer.MAX_VALUE, Integer.MIN_VALUE, -1, 4};
        INDArray rows32 = execGather(Nd4j.createFromArray(rowTable), indexArray(raw32, DataType.INT32, raw32.length),
                0, false);
        assertEquals(gatherRowsReference(rowTable, new long[]{3, 0, 0, 3}, DataType.DOUBLE), rows32,
                "INT32 extreme indices axis 0: clamped rows");
    }

    // ── gather / gather_bp: every declared integer index dtype ──────────────

    /**
     * Signed narrow index dtypes declared by gather / gather_bp (ALL_INTS) beyond INT32/INT64.
     * The CUDA helpers convert them to INT64 on device; CPU reads them directly. Both must
     * clamp the signed value.
     */
    private static final DataType[] NARROW_SIGNED_INDEX_TYPES = {DataType.BYTE, DataType.SHORT};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather with INT8 / INT16 / UINT8 indices clamps exactly like INT64 indices")
    void testGatherNarrowIndexTypesClamp(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 5;
        double[][] rowTable = table(rows, cols);
        double[][] colTable = table(rows, cols);
        final long[] signedRaw = {-3, -1, rows, 100, 2, 0, -128, 127};
        // UINT8 200 / 255 must be read as 200 / 255 (clamp to the last slot), never as the
        // sign-reinterpreted -56 / -1 (which would clamp to slot 0).
        final long[] unsignedRaw = {200, 255, rows, 3, 2, 0};

        for (DataType dataType : new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF}) {
            INDArray rowInput = Nd4j.createFromArray(rowTable).castTo(dataType);
            INDArray colInput = Nd4j.createFromArray(colTable).castTo(dataType);
            for (DataType indexType : NARROW_SIGNED_INDEX_TYPES) {
                String label = "gather data=" + dataType + " indices=" + indexType;
                INDArray idx = indexArray(signedRaw, indexType, signedRaw.length);
                assertEquals(gatherRowsReference(rowTable, clampAll(signedRaw, rows), dataType),
                        execGather(rowInput, idx, 0, false), label + " axis 0: clamped rows");
                assertEquals(gatherColumnsReference(colTable, clampAll(signedRaw, cols), dataType),
                        execGather(colInput, idx, 1, false), label + " axis 1: clamped columns");
            }
            String label = "gather data=" + dataType + " indices=UBYTE";
            INDArray idx = indexArray(unsignedRaw, DataType.UBYTE, unsignedRaw.length);
            assertEquals(gatherRowsReference(rowTable, new long[]{3, 3, 3, 3, 2, 0}, dataType),
                    execGather(rowInput, idx, 0, false), label + " axis 0: unsigned ids clamp to the last row");
            assertEquals(gatherColumnsReference(colTable, new long[]{4, 4, 4, 3, 2, 0}, dataType),
                    execGather(colInput, idx, 1, false), label + " axis 1: unsigned ids clamp to the last column");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather reads INT16 / UINT8 index VIEWS (offset + stride) through their own strides")
    void testGatherNarrowIndexViewsClamp(Nd4jBackend backend) {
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
        assertEquals(gatherRowsReference(table, new long[]{0, 1, 3, 3, 0}, DataType.DOUBLE),
                execGather(input, shortView, 0, false), "INT16 index view: clamped rows");

        long[] byteStorage = {0, 0, 250, 2, 1, 0};
        INDArray byteView = indexArray(byteStorage, DataType.UBYTE, byteStorage.length)
                .get(NDArrayIndex.interval(2, 6));
        assertTrue(byteView.isView() && byteView.offset() > 0, "fixture: UINT8 index view with offset 2");
        assertEquals(gatherRowsReference(table, new long[]{3, 2, 1, 0}, DataType.DOUBLE),
                execGather(input, byteView, 0, false), "UINT8 index view: clamped rows");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather_bp with INT8 / INT16 / UINT8 indices accumulates into the clamped rows")
    void testGatherBpNarrowIndexTypesAccumulate(Nd4jBackend backend) {
        final int rows = 4;
        final int cols = 2;
        final long[] signedRaw = {-1, 5, 1, 3, -9};    // clamps to 0, 3, 1, 3, 0
        final long[] unsignedRaw = {255, 1, 3, 0, 200}; // clamps to 3, 1, 3, 0, 3
        final long[] signedClamped = {0, 3, 1, 3, 0};
        final long[] unsignedClamped = {3, 1, 3, 0, 3};

        double[][] grad = new double[signedRaw.length][cols];
        for (int e = 0; e < grad.length; e++) {
            grad[e][0] = e + 1;
            grad[e][1] = 10.0 * (e + 1);
        }

        Object[][] cases = {
                {DataType.BYTE, signedRaw, signedClamped},
                {DataType.SHORT, signedRaw, signedClamped},
                {DataType.UBYTE, unsignedRaw, unsignedClamped},
        };
        for (DataType dataType : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (Object[] c : cases) {
                DataType indexType = (DataType) c[0];
                long[] raw = (long[]) c[1];
                long[] clamped = (long[]) c[2];
                String label = "gather_bp data=" + dataType + " indices=" + indexType;

                double[][] expected = new double[rows][cols];
                for (int e = 0; e < raw.length; e++) {
                    for (int k = 0; k < cols; k++) {
                        expected[(int) clamped[e]][k] += grad[e][k];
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
                        label + ": gradients of rows clamped to the same slot sum");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather checkIndices=true accepts in-range INT8 / UINT8 indices and rejects UINT8 200 on 4 rows")
    void testGatherCheckIndicesNarrowTypes(Nd4jBackend backend) {
        double[][] table = table(4, 3);
        INDArray input = Nd4j.createFromArray(table);
        assertEquals(gatherRowsReference(table, new long[]{3, 0, 2}, DataType.DOUBLE),
                execGather(input, indexArray(new long[]{3, 0, 2}, DataType.BYTE, 3), 0, true),
                "checkIndices=true, in-range INT8 indices");
        assertEquals(gatherRowsReference(table, new long[]{1, 3}, DataType.DOUBLE),
                execGather(input, indexArray(new long[]{1, 3}, DataType.UBYTE, 2), 0, true),
                "checkIndices=true, in-range UINT8 indices");
        assertThrows(RuntimeException.class,
                () -> execGather(input, indexArray(new long[]{1, 200}, DataType.UBYTE, 2), 0, true),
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
        assertEquals(gatherRowsReference(table(4, 3), new long[]{3, 0}, DataType.DOUBLE), inRange,
                "gather checkIndices=true with in-range indices");
    }

    // ── gather_nd ───────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("gather_nd clamps each coordinate to its own axis, not the flattened offset")
    void testGatherNdClampsPerCoordinate(Nd4jBackend backend) {
        final int rows = 3;
        final int cols = 4;
        double[][] table = table(rows, cols);
        INDArray input = Nd4j.createFromArray(table);

        for (DataType indexType : INDEX_TYPES) {
            // Full coordinates -> scalars. [5, -7] -> (2, 0): a flat-offset clamp would read (2, 3).
            long[] raw = {-1, 2, 5, -7, 1, 9, 2, 3, -4, 100};
            long[][] coords = {{0, 2}, {2, 0}, {1, 3}, {2, 3}, {0, 3}};
            INDArray actual = execGatherNd(input, indexArray(raw, indexType, 5, 2));
            double[] expected = new double[coords.length];
            for (int i = 0; i < coords.length; i++) {
                expected[i] = table[(int) coords[i][0]][(int) coords[i][1]];
            }
            assertArrayEquals(new long[]{5}, actual.shape(), "gather_nd full coords " + indexType + ": shape");
            assertEquals(Nd4j.createFromArray(expected), actual, "gather_nd full coords " + indexType);

            // Row prefixes -> rows.
            long[] rawRows = {-3, 7, 1, 3};
            INDArray rowsOut = execGatherNd(input, indexArray(rawRows, indexType, 4, 1));
            assertArrayEquals(new long[]{4, cols}, rowsOut.shape(), "gather_nd row prefixes " + indexType + ": shape");
            assertEquals(gatherRowsReference(table, new long[]{0, 2, 1, 2}, DataType.DOUBLE), rowsOut,
                    "gather_nd row prefixes " + indexType);
        }

        // Rank-3 input [2, 3, 4], two-coordinate prefix -> [4]-vectors. [-1, 7] -> (0, 2); a flat
        // clamp of 0*3 + 7 to [0, 5] would read (1, 2).
        double[] cube = new double[2 * 3 * 4];
        for (int i = 0; i < cube.length; i++) {
            cube[i] = i + 1;
        }
        INDArray input3 = Nd4j.create(cube, new long[]{2, 3, 4}, DataType.DOUBLE);
        long[] raw3 = {-1, 7, 5, -2, 1, 1};
        long[][] coords3 = {{0, 2}, {1, 0}, {1, 1}};
        INDArray actual3 = execGatherNd(input3, indexArray(raw3, DataType.INT32, 3, 2));
        assertArrayEquals(new long[]{3, 4}, actual3.shape(), "gather_nd rank-3 prefix: shape");
        double[] expected3 = new double[3 * 4];
        for (int i = 0; i < coords3.length; i++) {
            for (int k = 0; k < 4; k++) {
                expected3[i * 4 + k] = cube[(int) ((coords3[i][0] * 3 + coords3[i][1]) * 4 + k)];
            }
        }
        assertEquals(Nd4j.create(expected3, new long[]{3, 4}, DataType.DOUBLE), actual3,
                "gather_nd rank-3 prefix: per-coordinate clamp");

        // INT64 extremes per coordinate.
        INDArray extreme = execGatherNd(input,
                indexArray(new long[]{Long.MAX_VALUE, Long.MIN_VALUE, Long.MIN_VALUE, (1L << 32) + 1},
                        DataType.INT64, 2, 2));
        assertEquals(Nd4j.createFromArray(table[2][0], table[0][3]), extreme,
                "gather_nd INT64 extreme coordinates clamp per axis");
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
    @DisplayName("embedding_lookup clamps out-of-range ids to the first / last table row")
    void testEmbeddingLookupClamps(Nd4jBackend backend) {
        double[][] table = table(5, 2);
        for (DataType indexType : INDEX_TYPES) {
            long[] raw = {-1, 7, 2, 5, -100, 4};
            INDArray actual = Nd4j.exec(new EmbeddingLookup(Nd4j.createFromArray(table),
                    indexArray(raw, indexType, raw.length), PartitionMode.MOD, null))[0];
            assertArrayEquals(new long[]{raw.length, 2}, actual.shape(), "embedding_lookup " + indexType + ": shape");
            assertEquals(gatherRowsReference(table, new long[]{0, 4, 2, 4, 0, 4}, DataType.DOUBLE), actual,
                    "embedding_lookup " + indexType + ": clamped rows");
        }
    }

    // ── per_layer_embedding ─────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("per_layer_embedding clamps out-of-range token ids: out = hidden + scale * ple[clamp(id)]")
    void testPerLayerEmbeddingClampsTokenIds(Nd4jBackend backend) {
        final int batch = 2;
        final int seq = 3;
        final int hidden = 4;
        final int vocab = 5;
        final double scale = 0.5;
        final long[] raw = {-1, vocab, 2, 100, -100, 4};
        final long[] clamped = {0, 4, 2, 4, 0, 4};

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
                    for (int d = 0; d < hidden; d++) {
                        expected[p * hidden + d] = h[p * hidden + d] + scale * ple[(int) clamped[p]][d];
                    }
                }
                assertEquals(dataType, actual.dataType(), label + ": output dtype");
                assertArrayEquals(new long[]{batch, seq, hidden}, actual.shape(), label + ": output shape");
                assertEquals(Nd4j.create(expected, new long[]{batch, seq, hidden}, DataType.DOUBLE).castTo(dataType),
                        actual, label + ": clamped token rows");
            }
        }
    }

    // ── csr_edge_gather / csr_edge_gather_bp ────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("csr_edge_gather clamps out-of-range column ids to the first / last node row")
    void testCsrEdgeGatherClampsColumnIds(Nd4jBackend backend) {
        double[][] nodes = table(3, 2);
        Object[][] cases = {
                {DataType.INT32, new long[]{-2, 0, 3, 7, 1, Integer.MIN_VALUE, Integer.MAX_VALUE},
                        new long[]{0, 0, 2, 2, 1, 0, 2}},
                {DataType.INT64, new long[]{Long.MAX_VALUE, -1, 2, Long.MIN_VALUE, (1L << 32) + 1},
                        new long[]{2, 0, 2, 0, 2}},
        };
        for (DataType dataType : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (Object[] c : cases) {
                DataType indexType = (DataType) c[0];
                long[] raw = (long[]) c[1];
                long[] clamped = (long[]) c[2];
                String label = "csr_edge_gather data=" + dataType + " colIdx=" + indexType;
                INDArray x = Nd4j.createFromArray(nodes).castTo(dataType);
                INDArray actual = Nd4j.exec(new CsrEdgeGather(indexArray(raw, indexType, raw.length), x))[0];
                assertArrayEquals(new long[]{raw.length, 2}, actual.shape(), label + ": output shape");
                assertEquals(gatherRowsReference(nodes, clamped, dataType), actual, label + ": clamped node rows");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("csr_edge_gather_bp accumulates out-of-range edge gradients into the clamped node row")
    void testCsrEdgeGatherBpAccumulatesIntoClampedRow(Nd4jBackend backend) {
        // colIdx = [-1, 5, 1, 3, -9] on n = 3 clamps to [0, 2, 1, 2, 0]:
        //   dX[0] = g0 + g4, dX[1] = g2, dX[2] = g1 + g3.
        final long[] raw = {-1, 5, 1, 3, -9};
        final int nnz = raw.length;
        double[][] grad = new double[nnz][2];
        for (int e = 0; e < nnz; e++) {
            grad[e][0] = e + 1;
            grad[e][1] = 10.0 * (e + 1);
        }
        double[][] expected = {
                {grad[0][0] + grad[4][0], grad[0][1] + grad[4][1]},
                {grad[2][0], grad[2][1]},
                {grad[1][0] + grad[3][0], grad[1][1] + grad[3][1]},
        };

        for (DataType dataType : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (DataType indexType : INDEX_TYPES) {
                String label = "csr_edge_gather_bp data=" + dataType + " colIdx=" + indexType;
                INDArray x = Nd4j.zeros(dataType, 3, 2).assign(SENTINEL);
                INDArray gradEdge = Nd4j.createFromArray(grad).castTo(dataType);
                INDArray dX = Nd4j.exec(new CsrEdgeGatherBp(indexArray(raw, indexType, nnz), x, gradEdge))[0];
                assertArrayEquals(new long[]{3, 2}, dX.shape(), label + ": dX shape");
                assertEquals(Nd4j.createFromArray(expected).castTo(dataType), dX,
                        label + ": gradients of edges clamped to the same row sum");
            }
        }

        // Extreme INT64 ids: MAX -> row 2, MIN -> row 0, both twice.
        long[] extreme = {Long.MAX_VALUE, Long.MIN_VALUE, Long.MAX_VALUE, Long.MIN_VALUE};
        INDArray g = Nd4j.createFromArray(new double[][]{{1, 2}, {3, 4}, {5, 6}, {7, 8}});
        INDArray dX = Nd4j.exec(new CsrEdgeGatherBp(indexArray(extreme, DataType.INT64, 4),
                Nd4j.zeros(DataType.DOUBLE, 3, 2), g))[0];
        assertEquals(Nd4j.createFromArray(new double[][]{{3 + 7, 4 + 8}, {0, 0}, {1 + 5, 2 + 6}}), dX,
                "csr_edge_gather_bp INT64 extreme ids accumulate into rows 0 and 2");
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

    private static double[] column(double[][] t, int c) {
        double[] out = new double[t.length];
        for (int r = 0; r < t.length; r++) {
            out[r] = t[r][c];
        }
        return out;
    }

    private static long[] clampAll(long[] raw, long dim) {
        long[] out = new long[raw.length];
        for (int i = 0; i < raw.length; i++) {
            out[i] = raw[i] < 0 ? 0 : Math.min(raw[i], dim - 1);
        }
        return out;
    }

    private static INDArray gatherRowsReference(double[][] t, long[] clampedRows, DataType dataType) {
        double[][] out = new double[clampedRows.length][];
        for (int i = 0; i < clampedRows.length; i++) {
            out[i] = t[(int) clampedRows[i]].clone();
        }
        return Nd4j.createFromArray(out).castTo(dataType);
    }

    private static INDArray gatherColumnsReference(double[][] t, long[] clampedCols, DataType dataType) {
        double[][] out = new double[t.length][clampedCols.length];
        for (int r = 0; r < t.length; r++) {
            for (int j = 0; j < clampedCols.length; j++) {
                out[r][j] = t[r][(int) clampedCols[j]];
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
