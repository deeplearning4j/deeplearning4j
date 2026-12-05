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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * String storage holds element i at header slot i, its C-order index, and every string reader (native e(i), Java
 * getString) ignores strides and offsets. A permuted or strided view of string storage therefore reads every element
 * from its old slot. Permute and transpose of a string array must return the permuted strings, in every UTF dtype and
 * through every route: INDArray.permute/permutei/transpose (formerly pure-Java strided views), the permute and
 * transpose ops with an output the shape function sizes (formerly an ARRAY_COPY_OFFSET_INPUT_0 view claim that
 * CustomOp.initializeOutputs turned into a view of the input) and into a supplied output, and strided_slice with no
 * output (formerly a view claim for every slice starting at the input's offset). A view in reordering strides over
 * string storage that still reaches native code is refused, never read.
 *
 * <p>Expected: RED before the unit (2) fix; GREEN with it on nd4j-native.
 */
@NativeTag
public class StringPermuteTest extends BaseNd4jTestWithBackends {

    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};

    private static final String[] TEXT = {"alpha", "", "héllo", "漢字", "nul\u0000mid",
            "𝄞 clef", "z", "", "ü", "€uro", "😀", "end"};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void permuteAndTransposeReturnThePermutedStrings(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        long[][][] cases = {
                {{3, 4}, {1, 0}},
                {{2, 3, 2}, {2, 0, 1}},
                {{2, 3, 2}, {1, 2, 0}},
                {{2, 3, 2}, {0, 2, 1}},
                {{2, 3, 2}, {2, 1, 0}},
                {{1, 4, 3}, {2, 0, 1}}};
        for (DataType type : STRING_TYPES) {
            for (long[][] permuteCase : cases) {
                long[] shape = permuteCase[0];
                long[] perm = permuteCase[1];
                String context = type + " " + Arrays.toString(shape) + " perm " + Arrays.toString(perm);
                String[] text = text(shape);
                String[] expected = permutedOracle(text, shape, perm);
                long[] outShape = permutedShape(shape, perm);
                check(context + " INDArray.permute", expected, outShape,
                        () -> strings(text, shape, type).permute(perm), failures);
                check(context + " INDArray.permutei", expected, outShape,
                        () -> strings(text, shape, type).permutei(perm), failures);
                check(context + " permute op", expected, outShape,
                        () -> Nd4j.exec(DynamicCustomOp.builder("permute").addInputs(strings(text, shape, type))
                                .addIntegerArguments(perm).build())[0], failures);
                check(context + " transpose op", expected, outShape,
                        () -> Nd4j.exec(DynamicCustomOp.builder("transpose").addInputs(strings(text, shape, type))
                                .addIntegerArguments(perm).build())[0], failures);
                check(context + " permute op into a supplied output", expected, outShape, () -> {
                    INDArray z = strings(blanks("stale", expected.length), outShape, type);
                    Nd4j.exec(DynamicCustomOp.builder("permute").addInputs(strings(text, shape, type)).addOutputs(z)
                            .addIntegerArguments(perm).build());
                    return z;
                }, failures);
                if (shape.length == 2) {
                    check(context + " INDArray.transpose", expected, outShape,
                            () -> strings(text, shape, type).transpose(), failures);
                    check(context + " transpose op, default axes", expected, outShape,
                            () -> Nd4j.exec(DynamicCustomOp.builder("transpose")
                                    .addInputs(strings(text, shape, type)).build())[0], failures);
                    check(context + " permute op, default axes", expected, outShape,
                            () -> Nd4j.exec(DynamicCustomOp.builder("permute")
                                    .addInputs(strings(text, shape, type)).build())[0], failures);
                }
            }
        }
        report("string permute", failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stringSlicesAreCopiesAndReorderingStringViewsAreRefused(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        long[] shape = {3, 4};
        // strided_slice IArgs: begin_mask, ellipsis_mask, end_mask, new_axis_mask, shrink_axis_mask, begin, end, strides.
        long[][] slices = {
                {0, 0, 0, 0, 0, 0, 0, 3, 4, 2, 1},
                {0, 0, 0, 0, 0, 0, 0, 3, 4, 1, 2},
                {0, 0, 0, 0, 0, 0, 0, 2, 4, 1, 1},
                {0, 0, 0, 0, 0, 0, 1, 3, 3, 1, 1},
                {2, 0, 2, 0, 0, 0, 0, 3, 0, 1, -1}};
        for (DataType type : STRING_TYPES) {
            String[] text = text(shape);
            for (long[] slice : slices) {
                String context = type + " strided_slice " + Arrays.toString(slice) + ", no output";
                float[] indices = new float[text.length];
                for (int i = 0; i < indices.length; i++) indices[i] = i;
                INDArray indexOut;
                try {
                    indexOut = Nd4j.exec(DynamicCustomOp.builder("strided_slice")
                            .addInputs(Nd4j.createFromArray(indices).reshape('c', shape))
                            .addIntegerArguments(slice).build())[0];
                } catch (RuntimeException e) {
                    failures.add(context + ": the FLOAT index oracle threw " + firstLine(e));
                    continue;
                }
                // A long[] keeps reshape(char, long...): a bare long binds reshape(long rows, long columns), 'c' -> 99.
                float[] index = indexOut.dup('c').reshape('c', new long[] {indexOut.length()}).toFloatVector();
                String[] expected = new String[index.length];
                for (int j = 0; j < index.length; j++) expected[j] = text[(int) index[j]];
                check(context, expected, indexOut.shape(),
                        () -> Nd4j.exec(DynamicCustomOp.builder("strided_slice").addInputs(strings(text, shape, type))
                                .addIntegerArguments(slice).build())[0], failures);
            }

            // A transposed view over a string array's storage (strides [1, 4] of a [3, 4] 'c' array) reaching a native
            // op is refused: read in place it would return the untransposed order.
            INDArray base = strings(text, shape, type);
            INDArray view = Nd4j.create(base.data(), new long[] {4, 3}, new long[] {1, 4}, 0L, 'f', true);
            try {
                INDArray copied = Nd4j.exec(DynamicCustomOp.builder("identity").addInputs(view).build())[0];
                failures.add(type + " transposed string view: admitted by a native op (element 1 read as '"
                        + copied.getString(1) + "')");
            } catch (RuntimeException e) {
                String message = messages(e);
                if (!message.contains("string view")) {
                    failures.add(type + " transposed string view: refused for another reason: " + firstLine(e));
                }
            }
        }
        report("string slice/view", failures);
    }

    private interface Producer {
        INDArray get();
    }

    private static void check(String context, String[] expected, long[] shape, Producer producer,
                              List<String> failures) {
        INDArray out;
        try {
            out = producer.get();
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        if (!Arrays.equals(shape, out.shape())) {
            failures.add(context + ": shape " + Arrays.toString(out.shape()) + ", expected " + Arrays.toString(shape));
            return;
        }
        for (int o = 0; o < expected.length; o++) {
            String got = out.getString(o);
            if (!expected[o].equals(got)) {
                failures.add(context + ": element " + o + " expected '" + expected[o] + "' got '" + got + "'");
                return;
            }
        }
    }

    /** Unique strings, one per element: TEXT's code points tagged with the element's C-order index. */
    private static String[] text(long[] shape) {
        int count = 1;
        for (long e : shape) count *= (int) e;
        String[] values = new String[count];
        for (int i = 0; i < count; i++) values[i] = TEXT[i % TEXT.length] + "#" + i;
        return values;
    }

    private static long[] permutedShape(long[] shape, long[] perm) {
        long[] out = new long[shape.length];
        for (int d = 0; d < shape.length; d++) out[d] = shape[(int) perm[d]];
        return out;
    }

    /** Output axis d is input axis perm[d]: output C-order element o is the input element at o's coordinates. */
    private static String[] permutedOracle(String[] text, long[] shape, long[] perm) {
        int rank = shape.length;
        long[] outShape = permutedShape(shape, perm);
        long[] inStride = new long[rank];
        long s = 1;
        for (int d = rank - 1; d >= 0; d--) {
            inStride[d] = s;
            s *= shape[d];
        }
        String[] out = new String[text.length];
        for (int o = 0; o < out.length; o++) {
            long rest = o;
            long source = 0;
            for (int d = rank - 1; d >= 0; d--) {
                long coordinate = rest % outShape[d];
                rest /= outShape[d];
                source += coordinate * inStride[(int) perm[d]];
            }
            out[o] = text[(int) source];
        }
        return out;
    }

    private static INDArray strings(String[] values, long[] shape, DataType type) {
        return Nd4j.create(Nd4j.createTypedBuffer(values, type), shape, Nd4j.getStrides(shape, 'c'), 0L, 'c', type);
    }

    private static String[] blanks(String prefix, int n) {
        String[] values = new String[n];
        for (int i = 0; i < n; i++) values[i] = prefix + i;
        return values;
    }

    private static void report(String what, List<String> failures) {
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " " + what + " mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private static String messages(Throwable e) {
        StringBuilder all = new StringBuilder();
        for (Throwable t = e; t != null; t = t.getCause() == t ? null : t.getCause()) {
            all.append(t.getMessage()).append('\n');
        }
        all.append(Nd4j.getNativeOps().lastErrorMessage());
        return all.toString();
    }

    private static String firstLine(Throwable e) {
        Throwable root = e;
        while (root.getCause() != null && root.getCause() != root) root = root.getCause();
        String message = String.valueOf(root.getMessage());
        int newline = message.indexOf('\n');
        return root.getClass().getSimpleName() + ": " + (newline < 0 ? message : message.substring(0, newline));
    }
}
