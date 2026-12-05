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
 * split moves elements through three CPU paths (helpers/cpu/split.cpp): whole outputs back to
 * back (C order on axis 0, F order on the last axis), per-row runs along a dense C-order split
 * axis, and the strided general path. Every case compares each output with the matching Java
 * view of the input, for extents large enough to spread across threads (one long row, many
 * short rows) and for every declared dtype family including BOOL. CUDA runs the same cases.
 * Values are small integers, exact in HALF and INT32.
 */
@NativeTag
@Tag(TagNames.FULL_CI)
@DisplayName("split: whole-output, row-run and strided copy paths")
class SplitCopyPathsTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.HALF, DataType.INT32, DataType.BOOL};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("split outputs equal input views on every copy path, layout and dtype")
    void splitMatchesViewsOnEveryCopyPath(Nd4jBackend backend) {
        // {shape, axis, numSplits, order of the input and the outputs}
        Object[][] cases = {
                {new long[]{8, 1000, 33}, 0, 4, 'c'},   // whole outputs, C order
                {new long[]{8, 1000, 33}, 2, 3, 'f'},   // whole outputs, F order
                {new long[]{300, 12000}, 1, 4, 'c'},    // many row runs
                {new long[]{1, 400000}, 1, 5, 'c'},     // one long row
                {new long[]{7, 6, 10}, 1, 2, 'c'},      // general path
                {new long[]{40, 50, 60}, 1, 5, 'f'},    // general path, F order
        };
        List<String> failures = new ArrayList<>();
        for (Object[] c : cases) {
            long[] shape = (long[]) c[0];
            int axis = (int) c[1];
            int numSplits = (int) c[2];
            char order = (char) c[3];
            for (DataType type : TYPES) {
                String label = "shape=" + Arrays.toString(shape) + " axis=" + axis + " splits=" + numSplits
                        + " order=" + order + " type=" + type;
                check(pattern(shape, type).dup(order), axis, numSplits, order, label, failures);
            }
        }

        // A strided view input (every other column of a wider array) takes the general path.
        for (DataType type : TYPES) {
            INDArray wide = pattern(new long[]{64, 2 * 90}, type);
            INDArray view = wide.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * 90));
            check(view, 1, 3, 'c', "strided view type=" + type, failures);
            check(view, 0, 4, 'c', "strided view axis 0 type=" + type, failures);
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    private static void check(INDArray input, int axis, int numSplits, char order, String label,
                              List<String> failures) {
        long[] shape = input.shape();
        long[] outShape = shape.clone();
        outShape[axis] /= numSplits;
        INDArray[] outs = new INDArray[numSplits];
        for (int j = 0; j < numSplits; j++) {
            outs[j] = Nd4j.create(input.dataType(), outShape, order);
        }
        Nd4j.exec(DynamicCustomOp.builder("split")
                .addInputs(input)
                .addOutputs(outs)
                .addIntegerArguments(numSplits, axis)
                .build());
        for (int j = 0; j < numSplits; j++) {
            INDArrayIndex[] index = new INDArrayIndex[shape.length];
            for (int d = 0; d < shape.length; d++) {
                index[d] = d == axis
                        ? NDArrayIndex.interval(j * outShape[axis], (j + 1) * outShape[axis])
                        : NDArrayIndex.all();
            }
            INDArray want = input.get(index);
            if (!want.equals(outs[j])) {
                failures.add(label + ": output " + j + " differs from its input view");
            }
        }
    }

    /** Small integers (0, 1, 2 for BOOL) in C order: exact in every tested dtype. */
    private static INDArray pattern(long[] shape, DataType type) {
        long length = 1;
        for (long s : shape) {
            length *= s;
        }
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) {
            values[i] = type == DataType.BOOL ? i % 3 : (i % 1999) - 999;
        }
        return Nd4j.createFromArray(values).reshape('c', shape).castTo(type);
    }
}
