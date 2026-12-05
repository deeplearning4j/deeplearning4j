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
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Trace;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * trace of one matrix in every layout native receives: C and F order, a transposed view, an offset view and a stepped
 * view, each square, taller than wide and wider than tall, in every float dtype. The expectation is the explicit diagonal
 * sum x[d, d] over d < min(M, N), summed in double and rounded once to the dtype, native's own accumulator. CPU's
 * NDArray::getTrace read e(i * strideSum) as a logical index, so every non-square matrix whose strides are not C order
 * summed other elements.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class TraceLayoutParityTest {

    enum Layout { C, F, TRANSPOSED, OFFSET_VIEW, STEPPED_VIEW }

    static Stream<Arguments> traceCases() {
        List<Arguments> cases = new ArrayList<>();
        long[][] shapes = {{4, 4}, {5, 3}, {3, 5}};
        DataType[] types = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};
        for (Layout layout : Layout.values()) {
            for (long[] shape : shapes) {
                for (DataType type : types) {
                    cases.add(Arguments.of(layout, shape[0], shape[1], type));
                }
            }
        }
        return cases.stream();
    }

    private static INDArray values(DataType type, long rows, long cols) {
        Nd4j.getRandom().setSeed(7);
        return Nd4j.rand(DataType.DOUBLE, rows, cols).muli(2).subi(1).castTo(type);
    }

    /** An [m, n] matrix in {@code layout}; the views keep their parent's strides and a non-zero offset or step. */
    private static INDArray matrix(Layout layout, DataType type, long m, long n) {
        switch (layout) {
            case C:
                return values(type, m, n);
            case F:
                return values(type, m, n).dup('f');
            case TRANSPOSED:
                return values(type, n, m).transpose();
            case OFFSET_VIEW:
                return values(type, m + 2, n + 3).get(NDArrayIndex.interval(1, m + 1), NDArrayIndex.interval(2, n + 2));
            case STEPPED_VIEW:
                return values(type, 2 * m, 2 * n).get(NDArrayIndex.interval(0, 2, 2 * m),
                        NDArrayIndex.interval(1, 2, 2 * n));
            default:
                throw new IllegalArgumentException("no matrix for layout " + layout);
        }
    }

    /** Native's CPU order is the expectation's (sequential double), so CPU is exact; CUDA folds a tree in double. */
    private static double tolerance(DataType type, double expected) {
        double magnitude = Math.abs(expected);
        switch (type) {
            case DOUBLE:
                return 4 * Math.ulp(magnitude);
            case FLOAT:
                return 0.5 * Math.ulp((float) magnitude);
            case HALF:
                return magnitude * Math.pow(2, -11);
            case BFLOAT16:
                return magnitude * Math.pow(2, -8);
            default:
                return 0.0;
        }
    }

    @ParameterizedTest(name = "{0}_{1}x{2}_{3}")
    @MethodSource("traceCases")
    void traceIsTheDiagonalSum(Layout layout, long m, long n, DataType type) {
        INDArray x = matrix(layout, type, m, n);
        String context = layout + " [" + m + ", " + n + "] " + type;
        assertArrayEquals(new long[]{m, n}, x.shape(), context + ": the matrix's shape " + Arrays.toString(x.shape()));
        double sum = 0;
        for (long d = 0; d < Math.min(m, n); d++) {
            sum += x.getDouble(d, d);
        }
        double expected = Nd4j.scalar(sum).castTo(type).getDouble(0);
        double actual = Nd4j.exec(new Trace(x))[0].getDouble(0);
        assertEquals(expected, actual, tolerance(type, expected), context + ": trace");
    }

    static Stream<Arguments> mixedTypeCases() {
        return Stream.of(
                Arguments.of(DataType.FLOAT, DataType.DOUBLE),
                Arguments.of(DataType.DOUBLE, DataType.FLOAT),
                Arguments.of(DataType.HALF, DataType.FLOAT),
                Arguments.of(DataType.BFLOAT16, DataType.DOUBLE));
    }

    /**
     * trace takes any float output beside any float input (DECLARE_TYPES(trace)): the diagonal summed in double is
     * rounded once to the OUTPUT's type. CPU stores through output.p(i, double); CUDA once wrote z as the input's type.
     */
    @ParameterizedTest(name = "{0}_into_{1}")
    @MethodSource("mixedTypeCases")
    void traceIntoAnotherFloatOutput(DataType inputType, DataType outputType) {
        INDArray x = matrix(Layout.F, inputType, 5, 3);
        double sum = 0;
        for (long d = 0; d < 3; d++) {
            sum += x.getDouble(d, d);
        }
        double expected = Nd4j.scalar(sum).castTo(outputType).getDouble(0);
        INDArray z = Nd4j.scalar(outputType, 0.0);
        Trace op = new Trace(x);
        op.addOutputArgument(z);
        Nd4j.exec(op);
        String context = inputType + " into " + outputType;
        assertEquals(outputType, z.dataType(), context + ": the output's type");
        assertEquals(expected, z.getDouble(0), tolerance(outputType, expected), context + ": trace");
    }

    /**
     * The accumulator: a HALF diagonal [2048, 1 x 1099] summed by CUDA's 256-thread block. In a HALF accumulator thread
     * 0's ones all round away against 2048 and the tree's ties go to even, ending at 3142; summed in double, as CPU
     * sums, 3147 is exact and rounds once to 3148.
     */
    @Test
    void traceAccumulatesHalfInDouble() {
        int n = 1100;
        INDArray diagonal = Nd4j.ones(DataType.DOUBLE, n);
        diagonal.putScalar(0, 2048.0);
        INDArray x = Nd4j.diag(diagonal).castTo(DataType.HALF);
        double expected = Nd4j.scalar(2048.0 + (n - 1)).castTo(DataType.HALF).getDouble(0);
        assertEquals(3148.0, expected, 0.0, "the expectation: 3147 rounded once to HALF");
        double actual = Nd4j.exec(new Trace(x))[0].getDouble(0);
        assertEquals(expected, actual, 0.0, "trace of a HALF [2048, 1 x 1099] diagonal");
    }
}
