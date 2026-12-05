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
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The public padded-array constructor ({@code NDArrayFactory#create(DataType, long[], long[], long[], char,
 * MemoryWorkspace)}): the array is the requested shape over a padded allocation, with the padded extents' strides
 * and the paddingOffsets position as its view offset.
 *
 * <p>For shape [3, 4], paddings [1, 3] and paddingOffsets [1, 2], the allocation is [4, 7]: 'c' strides {7, 1} and
 * offset 1*7 + 2 = 9; 'f' strides {1, 4} and offset 1 + 2*4 = 9. Without paddingOffsets the offset is 0, and without
 * padding the array is dense.
 */
@NativeTag
@Tag(TagNames.NDARRAY_INDEXING)
public class PaddedArrayConstructorTest extends BaseNd4jTestWithBackends {

    private static final long[] SHAPE = {3, 4};
    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void paddedArrayIsTheRequestedShapeOverThePaddedAllocation(Nd4jBackend backend) {
        // paddings, paddingOffsets
        final long[][][] cases = {
                {{0, 0}, {0, 0}},
                {{1, 3}, {0, 0}},
                {{1, 3}, {1, 2}},
        };
        for (DataType type : TYPES) {
            for (char order : new char[] {'c', 'f'}) {
                for (long[][] c : cases) {
                    final long[] paddings = c[0];
                    final long[] paddingOffsets = c[1];
                    final String label = type + " order=" + order + " paddings=" + Arrays.toString(paddings)
                            + " offsets=" + Arrays.toString(paddingOffsets);
                    final long[] paddedShape = {SHAPE[0] + paddings[0], SHAPE[1] + paddings[1]};
                    final long[] expectedStrides = order == 'c' ? ArrayUtil.calcStrides(paddedShape)
                            : ArrayUtil.calcStridesFortran(paddedShape);
                    final boolean padded = paddings[0] != 0 || paddings[1] != 0;
                    final long expectedOffset = padded
                            ? paddingOffsets[0] * expectedStrides[0] + paddingOffsets[1] * expectedStrides[1] : 0;

                    final MemoryWorkspace workspace = Nd4j.getMemoryManager().getCurrentWorkspace();
                    final INDArray array = Nd4j.getNDArrayFactory().create(type, SHAPE, paddings, paddingOffsets,
                            order, workspace);

                    assertArrayEquals(SHAPE, array.shape(), label + ": shape");
                    assertArrayEquals(expectedStrides, array.stride(), label + ": strides");
                    assertEquals(expectedOffset, array.offset(), label + ": offset");
                    assertEquals(order, array.ordering(), label + ": order");
                    assertEquals(padded, array.isView(), label + ": isView (a padded array spans part of its buffer)");
                    assertEquals(type, array.dataType(), label + ": dtype");

                    // Values written through the array land at its own strided positions and read back intact.
                    final INDArray expected = logical(type);
                    array.assign(expected);
                    assertEquals(expected, array, label + ": values written through the array");
                    for (int r = 0; r < SHAPE[0]; ++r)
                        for (int col = 0; col < SHAPE[1]; ++col)
                            assertEquals(expected.getDouble(r, col), array.getDouble(r, col), 0.0,
                                    label + ": element [" + r + ", " + col + "]");
                    assertEquals(expected, array.dup(), label + ": a dense copy");
                }
            }
        }
    }

    /** Dense [3, 4] values, (r * 4 + c + 1) / 2: exact in every type above. */
    private static INDArray logical(DataType type) {
        final double[] values = new double[(int) (SHAPE[0] * SHAPE[1])];
        for (int i = 0; i < values.length; ++i) values[i] = (i + 1) * 0.5;
        return Nd4j.createFromArray(values).castTo(type).reshape('c', SHAPE[0], SHAPE[1]);
    }
}
