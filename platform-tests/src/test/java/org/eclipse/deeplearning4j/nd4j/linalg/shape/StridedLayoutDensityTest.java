/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.shape;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.bool.IsInf;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Native layout readers decide density on strides, not on the view flag.
 *
 * <p>{@link #unflaggedStridedArraysWalkTheirStrides}: each strided operand is a [3, 4] array over a larger allocation
 * whose unused cells hold +Infinity, created with NO view or padded flag: 'c' with strides {7, 1} (rows padded to 7)
 * and 'f' with strides {1, 5} (columns padded to 5). A reader that took a dense {@code x[i]} walk over the first 12
 * cells would read padding, making the sum infinite and IsInf true. The scalar reduce_same and reduce_bool walks chose
 * that dense walk on the flag alone, so these operands were wrong before. The flagged-but-dense operand ({@code IS_VIEW}
 * over dense strides) pins that a dense view's values are unchanged now that it may take the direct walk.
 *
 * <p>{@link #scalarSumFoldsInLogicalOrderForEveryLayout}: a scalar sum folds in the logical C order for every layout,
 * the order reduce_float, reduce_long, the CUDA kernels and every lane's fold model (kernelspec nativeCpuReduceOrder)
 * use. The values make the two orders round differently, so a walk in F memory order is visible in the result bits.
 *
 * <p>{@link #gatherBpWritesAStridedOutputThroughItsStrides}: gather_bp into a caller-provided strided output. The CUDA
 * helper zeroed {@code lengthOf()} elements from the buffer origin whenever the view flag was clear. For strides {7, 1}
 * that zeroed padding cells 4..6 and 11, and left row 2 (cells 14..17) holding its old content for the atomic adds.
 */
@NativeTag
@Tag(TagNames.NDARRAY_INDEXING)
public class StridedLayoutDensityTest extends BaseNd4jTestWithBackends {

    private static final long ROWS = 3;
    private static final long COLS = 4;
    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void unflaggedStridedArraysWalkTheirStrides(Nd4jBackend backend) {
        for (DataType type : TYPES) {
            assertWalksStrides(type, strided(type, 'c', 7, 1, 0L), "unflagged c strides {7, 1}");
            assertWalksStrides(type, strided(type, 'f', 1, 5, 0L), "unflagged f strides {1, 5}");
            assertWalksStrides(type, strided(type, 'c', COLS, 1, ArrayOptionsHelper.IS_VIEW),
                    "flagged dense view, strides {4, 1}");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void scalarSumFoldsInLogicalOrderForEveryLayout(Nd4jBackend backend) {
        for (DataType type : TYPES) {
            // big + tiny rounds back to big in the accumulator: HALF, BFLOAT16 and FLOAT accumulate in FLOAT, where
            // 2^15 + 2^-14 needs 30 significant bits, and DOUBLE's 2^60 + 1 needs 61. The logical C order (big, -big,
            // tiny, tiny) therefore sums to 2 * tiny exactly, and the F memory order (big, tiny, -big, tiny) to tiny.
            final boolean isDouble = type == DataType.DOUBLE;
            final double big = isDouble ? 0x1p60 : 0x1p15;
            final double tiny = isDouble ? 1.0 : 0x1p-14;
            final double[] values = {big, -big, tiny, tiny};
            final double inf = Double.POSITIVE_INFINITY;
            // Establish the backend's exact logical C-order fold result from the dense C layout
            // (sequential on CPU -> 2*tiny; pairwise tree on CUDA -> 0.0). Both backends distinguish
            // logical C-order [big, -big, tiny, tiny] from F-memory-order [big, tiny, -big, tiny]
            // (CPU -> tiny; CUDA -> 2*tiny), so every strided/F layout must match cDense bit-for-bit.
            INDArray cDense = describe(backing(type, 2, 2, values, 2, 1, inf), 2, 2, 'c', 2, 1, 0L);
            final double logicalOrderSum = cDense.sumNumber().doubleValue();
            if (Nd4j.getEnvironment().isCPU()) {
                assertEquals(2 * tiny, logicalOrderSum, 0.0,
                        type + " c dense {2, 1}: CPU sequential logical C-order sum");
            }
            assertSum(type, logicalOrderSum, describe(backing(type, 2, 2, values, 1, 2, inf), 2, 2, 'f', 1, 2, 0L),
                    "unflagged f dense {1, 2}");
            assertSum(type, logicalOrderSum, describe(backing(type, 2, 2, values, 1, 2, inf), 2, 2, 'f', 1, 2,
                    ArrayOptionsHelper.IS_VIEW), "flagged f dense view {1, 2}");
            assertSum(type, logicalOrderSum, describe(backing(type, 2, 2, values, 3, 1, inf), 2, 2, 'c', 3, 1, 0L),
                    "unflagged c strides {3, 1}");
            assertSum(type, logicalOrderSum, describe(backing(type, 2, 2, values, 1, 3, inf), 2, 2, 'f', 1, 3, 0L),
                    "unflagged f strides {1, 3}");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gatherBpWritesAStridedOutputThroughItsStrides(Nd4jBackend backend) {
        final double sentinel = 42.0;
        final long rowStride = 7;
        for (DataType type : TYPES) {
            final INDArray grad = logical(type);
            final INDArray indices = Nd4j.createFromArray(2L, 0L, 2L);
            final INDArray inputShape = Nd4j.createFromArray(ROWS, COLS);
            final double[] stale = new double[(int) (ROWS * COLS)];
            Arrays.fill(stale, sentinel);
            final INDArray storage = backing(type, ROWS, COLS, stale, rowStride, 1, sentinel);
            final INDArray dInput = describe(storage, ROWS, COLS, 'c', rowStride, 1, 0L);

            Nd4j.exec(DynamicCustomOp.builder("gather_bp")
                    .addInputs(inputShape, indices, grad)
                    .addOutputs(dInput)
                    .addIntegerArguments(0L)
                    .build());

            // Row 0 was gathered by position 1, row 1 by none, row 2 by positions 0 and 2. grad(r, c) = (4r + c + 1) / 2,
            // so row 0 is (c + 5) / 2 and row 2 is ((c + 1) + (c + 9)) / 2 = c + 5; every value is exact in every type.
            final double[] expected = new double[(int) (ROWS * COLS)];
            for (int c = 0; c < COLS; ++c) {
                expected[c] = (c + 5) * 0.5;
                expected[(int) (2 * COLS) + c] = c + 5.0;
            }
            final String context = type + " gather_bp into unflagged c strides {7, 1}";
            assertEquals(Nd4j.createFromArray(expected).castTo(type).reshape('c', ROWS, COLS), dInput.dup('c'),
                    context + ": gradient");
            // The padding cells between rows belong to no element and are never written.
            for (long r = 0; r < ROWS - 1; ++r)
                for (long k = COLS; k < rowStride; ++k)
                    assertEquals(sentinel, storage.getDouble(r * rowStride + k), 0.0,
                            context + ": padding cell " + (r * rowStride + k) + " was written");
        }
    }

    private static void assertSum(DataType type, double expected, INDArray array, String label) {
        assertEquals(expected, array.sumNumber().doubleValue(), 0.0,
                type + " " + label + ": the sum did not fold in the logical C order");
    }

    private static void assertWalksStrides(DataType type, INDArray array, String label) {
        final INDArray logical = logical(type);
        final String context = type + " " + label;
        // 0.5 * (1 + ... + 12): every partial sum is exact in every type above, so the walk order cannot round it.
        assertEquals(39.0, array.sumNumber().doubleValue(), 0.0, context + ": sum (reduce_same) read padding");
        final INDArray anyInf = Nd4j.getExecutioner().exec(new IsInf(array));
        assertEquals(0.0, anyInf.getDouble(0), 0.0, context + ": IsInf (reduce_bool) read padding");
        assertEquals(logical.add(logical), array.add(array), context + ": add");
        assertEquals(logical, array.dup('c'), context + ": dense copy");
    }

    /** Dense [3, 4] logical values, (r * COLS + c + 1) / 2. */
    private static INDArray logical(DataType type) {
        final double[] values = new double[(int) (ROWS * COLS)];
        for (int i = 0; i < values.length; ++i) values[i] = (i + 1) * 0.5;
        return Nd4j.createFromArray(values).castTo(type).reshape('c', ROWS, COLS);
    }

    /**
     * The [3, 4] logical values over an allocation just large enough for the strides, every other cell +Infinity,
     * described by {@code order}, the strides and only the given flags.
     */
    private static INDArray strided(DataType type, char order, long rowStride, long colStride, long flags) {
        final double[] values = new double[(int) (ROWS * COLS)];
        for (int i = 0; i < values.length; ++i) values[i] = (i + 1) * 0.5;
        final INDArray storage = backing(type, ROWS, COLS, values, rowStride, colStride, Double.POSITIVE_INFINITY);
        return describe(storage, ROWS, COLS, order, rowStride, colStride, flags);
    }

    /**
     * A dense allocation of {@code (rows - 1) * rowStride + (cols - 1) * colStride + 1} cells, every cell {@code fill}
     * except cell {@code r * rowStride + c * colStride}, which holds logical element {@code values[r * cols + c]}.
     */
    private static INDArray backing(DataType type, long rows, long cols, double[] values, long rowStride,
                                    long colStride, double fill) {
        final long allocation = (rows - 1) * rowStride + (cols - 1) * colStride + 1;
        final double[] storage = new double[(int) allocation];
        Arrays.fill(storage, fill);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                storage[(int) (r * rowStride + c * colStride)] = values[(int) (r * cols + c)];
        return Nd4j.createFromArray(storage).castTo(type);
    }

    /** {@code storage}'s buffer described as a [rows, cols] array with {@code order}, the strides and only the given flags. */
    private static INDArray describe(INDArray storage, long rows, long cols, char order, long rowStride, long colStride,
                                     long flags) {
        final LongShapeDescriptor descriptor = LongShapeDescriptor.builder()
                .shape(new long[] {rows, cols})
                .stride(new long[] {rowStride, colStride})
                .offset(0)
                .order(order)
                .extras(ArrayOptionsHelper.setOptionBit(0L, storage.dataType()) | flags)
                .build();
        return Nd4j.create(storage.data(), descriptor);
    }
}
