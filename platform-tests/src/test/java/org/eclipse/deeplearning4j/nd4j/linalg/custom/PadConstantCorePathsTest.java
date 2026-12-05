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
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * CONSTANT pad fills the output with the pad value and copies the input into the core
 * (helpers/cpu/pad.cpp). The CPU core copy splits work by rows when there are enough of them
 * and by element runs that cross row boundaries otherwise (a single long row, rank 1, a few
 * long rows, contiguous or strided). An empty input has no core and yields padding only. Every
 * case is compared with a Java reference built from views; CUDA runs the same cases through its
 * per-element kernel. Values are small integers, exact in HALF and INT32.
 */
@NativeTag
@Tag(TagNames.FULL_CI)
@DisplayName("pad CONSTANT: row, element-run and empty-input core copies")
class PadConstantCorePathsTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.HALF, DataType.INT32, DataType.BOOL};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("CONSTANT pad equals the view-built reference on every core-copy path and dtype")
    void constantPadMatchesReference(Nd4jBackend backend) {
        // {input shape, paddings, input order}
        Object[][] cases = {
                {new long[]{1, 400000}, new long[][]{{1, 2}, {3, 4}}, 'c'},               // one long row
                {new long[]{300000}, new long[][]{{5, 6}}, 'c'},                          // rank 1
                {new long[]{3, 70000}, new long[][]{{0, 1}, {2, 0}}, 'c'},                // few rows
                {new long[]{4, 100000}, new long[][]{{1, 1}, {1, 1}}, 'f'},               // few strided rows
                {new long[]{2, 3, 50000}, new long[][]{{0, 0}, {1, 0}, {0, 3}}, 'c'},     // few rows, rank 3
                {new long[]{500, 30, 7}, new long[][]{{1, 0}, {0, 2}, {3, 1}}, 'c'},      // many rows
                {new long[]{60, 40, 9, 5}, new long[][]{{0, 1}, {2, 0}, {0, 0}, {1, 1}}, 'f'},
                {new long[]{3, 0}, new long[][]{{0, 0}, {1, 1}}, 'c'},                    // empty last dim
                {new long[]{0, 4}, new long[][]{{1, 1}, {0, 0}}, 'c'},                    // empty first dim
        };
        List<String> failures = new ArrayList<>();
        for (Object[] c : cases) {
            long[] shape = (long[]) c[0];
            long[][] paddings = (long[][]) c[1];
            char order = (char) c[2];
            for (DataType type : TYPES) {
                String label = "shape=" + Arrays.toString(shape) + " paddings=" + Arrays.deepToString(paddings)
                        + " order=" + order + " type=" + type;
                double padValue = type == DataType.BOOL ? 1 : 7;
                INDArray input = pattern(shape, type).dup(order);
                INDArray[] out = Nd4j.exec(DynamicCustomOp.builder("pad")
                        .addInputs(input, Nd4j.createFromArray(paddings), Nd4j.scalar(padValue).castTo(type))
                        .addIntegerArguments(0)
                        .build());
                INDArray want = reference(input, paddings, padValue);
                if (out[0].dataType() != type || !Arrays.equals(out[0].shape(), want.shape())) {
                    failures.add(label + ": got " + out[0].dataType() + Arrays.toString(out[0].shape())
                            + ", want " + type + Arrays.toString(want.shape()));
                } else if (!want.equals(out[0])) {
                    failures.add(label + ": values differ from the reference");
                }
            }
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    /** Pad value everywhere, then the input assigned into the core view. */
    private static INDArray reference(INDArray input, long[][] paddings, double padValue) {
        long[] shape = input.shape();
        long[] outShape = new long[shape.length];
        INDArrayIndex[] core = new INDArrayIndex[shape.length];
        for (int d = 0; d < shape.length; d++) {
            outShape[d] = shape[d] + paddings[d][0] + paddings[d][1];
            core[d] = NDArrayIndex.interval(paddings[d][0], paddings[d][0] + shape[d]);
        }
        INDArray want = Nd4j.valueArrayOf(outShape, padValue, DataType.DOUBLE);
        if (input.length() > 0) {
            want.get(core).assign(input.castTo(DataType.DOUBLE));
        }
        return want.castTo(input.dataType());
    }

    /** Small integers (0, 1, 2 for BOOL) in C order: exact in every tested dtype. */
    private static INDArray pattern(long[] shape, DataType type) {
        long length = 1;
        for (long s : shape) {
            length *= s;
        }
        if (length == 0) {
            return Nd4j.create(type, shape);
        }
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) {
            values[i] = type == DataType.BOOL ? i % 3 : (i % 1999) - 999;
        }
        return Nd4j.createFromArray(values).reshape('c', shape).castTo(type);
    }
}
