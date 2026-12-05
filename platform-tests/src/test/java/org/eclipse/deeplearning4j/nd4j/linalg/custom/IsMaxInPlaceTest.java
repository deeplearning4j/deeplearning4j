/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.custom;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.any.IsMax;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * ismax is in-place capable ({@code CUSTOM_OP_IMPL(ismax, 1, 1, true, ...)}) and writes its one-hot in the caller's
 * output dtype: both helpers dispatch on the output dtype over the common types.
 *
 * <p>Two defects this pins:
 * <ul>
 *   <li>The CPU helper zero-filled the output before running the index reduction over the input
 *       (helpers/cpu/ismax.cpp), so {@code IsMax(x, x)} reduced a zeroed input and marked position 0 of every TAD.</li>
 *   <li>The descriptor admitted only a BOOL output, so every non-BOOL output the API offers
 *       ({@link Transforms#isMax(INDArray, DataType)}, an in-place call on a non-BOOL input) was rejected before the
 *       helper ran.</li>
 * </ul>
 *
 * <p>Each input holds exactly one 1 per TAD, always at a non-zero position, so the correct result equals the input
 * itself and the corrupted in-place result (position 0 everywhere) differs at every TAD. A separate-output call on the
 * same values is the control.
 */
@NativeTag
@Tag(TagNames.SMOKE)
public class IsMaxInPlaceTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.BOOL, DataType.INT, DataType.LONG, DataType.FLOAT};

    /**
     * name, shape, ismax dimensions (empty = whole array; {INT_MAX} = the whole-array sentinel the generic op forwards
     * verbatim, which the CUDA helper once took for a dimension index), flat c-order positions of the single 1 per TAD.
     */
    private static final Object[][] LAYOUTS = {
            {"whole/[2,6]", new long[]{2, 6}, new long[0], new int[]{7}},
            {"wholeSentinel/[2,6]", new long[]{2, 6}, new long[]{Integer.MAX_VALUE}, new int[]{7}},
            {"dim1/[3,5]", new long[]{3, 5}, new long[]{1}, new int[]{1, 7, 13}},
            {"dim0/[4,3]", new long[]{4, 3}, new long[]{0}, new int[]{3, 7, 11}},
            {"dims12/[2,3,4]", new long[]{2, 3, 4}, new long[]{1, 2}, new int[]{3, 20}},
            // Negative, unsorted and non-adjacent axes. The index reduction normalizes its axes (negative -> +rank,
            // sorted, deduplicated) and returns each TAD's position in the C order of those ascending axes; the
            // one-hot must land on that same position. {-1} is also tadForDimensions' all-dimensions sentinel, so a
            // helper that built its output TADs from the raw list wrote only the first row's one-hot.
            {"dimNeg1/[3,5]", new long[]{3, 5}, new long[]{-1}, new int[]{1, 7, 13}},
            {"dimNeg2/[4,3]", new long[]{4, 3}, new long[]{-2}, new int[]{3, 7, 11}},
            {"dimsNeg1and1/[2,3,4]", new long[]{2, 3, 4}, new long[]{-1, 1}, new int[]{3, 20}},
            // TADs over axes {0, 2} of [2,3,4], one per axis-1 index j; TAD-local position i*4 + k:
            // j=0 local 5 -> (1,0,1) flat 13, j=1 local 2 -> (0,1,2) flat 6, j=2 local 7 -> (1,2,3) flat 23.
            {"dims02/[2,3,4]", new long[]{2, 3, 4}, new long[]{0, 2}, new int[]{6, 13, 23}},
            {"dims20/[2,3,4]", new long[]{2, 3, 4}, new long[]{2, 0}, new int[]{6, 13, 23}},
    };

    public static Stream<Arguments> cases() {
        List<Arguments> arguments = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS)
            for (DataType type : TYPES)
                for (Object[] layout : LAYOUTS)
                    arguments.add(Arguments.of(type + "/" + layout[0], backend, type, layout[1], layout[2], layout[3]));
        return arguments.stream();
    }

    public static Stream<Arguments> backends() {
        List<Arguments> arguments = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS)
            arguments.add(Arguments.of(backend));
        return arguments.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    public void inPlaceIsMaxReadsTheInputBeforeWritingIt(String name, Nd4jBackend backend, DataType type,
                                                        long[] shape, long[] dimensions, int[] onePositions) {
        double[] expected = oneHot(shape, onePositions);

        // Control: a separate output of the same dtype over the same values.
        INDArray xControl = Nd4j.create(expected, shape, DataType.DOUBLE).castTo(type);
        INDArray zControl = Nd4j.create(type, shape);
        Nd4j.exec(dimensions.length == 0 ? new IsMax(xControl, zControl) : new IsMax(xControl, zControl, dimensions));
        assertValues(name + " (separate output)", type, expected, zControl);

        // In place: the output is the input itself.
        INDArray x = Nd4j.create(expected, shape, DataType.DOUBLE).castTo(type);
        Nd4j.exec(dimensions.length == 0 ? new IsMax(x, x) : new IsMax(x, x, dimensions));
        assertValues(name + " (in place)", type, expected, x);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("backends")
    public void transformsIsMaxWritesTheRequestedDtype(Nd4jBackend backend) {
        long[] shape = {2, 6};
        double[] values = new double[12];
        for (int i = 0; i < values.length; i++) values[i] = i % 5 - 2.0;
        values[7] = 9.0;
        double[] expected = oneHot(shape, new int[]{7});

        INDArray result = Transforms.isMax(Nd4j.create(values, shape, DataType.FLOAT), DataType.FLOAT);
        assertValues("Transforms.isMax(x, FLOAT)", DataType.FLOAT, expected, result);
    }

    private static double[] oneHot(long[] shape, int[] onePositions) {
        double[] v = new double[(int) Arrays.stream(shape).reduce(1, (a, b) -> a * b)];
        for (int p : onePositions) v[p] = 1.0;
        return v;
    }

    private static void assertValues(String context, DataType type, double[] expected, INDArray actual) {
        assertEquals(type, actual.dataType(), context + ": dtype");
        double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertEquals(expected.length, a.length, context + ": length");
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] != a[i] && mismatches++ < 8)
                report.append("\n  [").append(i).append("] expected=").append(expected[i]).append(" actual=")
                        .append(a[i]);
        }
        if (mismatches > 0) fail(context + ": " + mismatches + "/" + expected.length + " elements differ:" + report);
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
