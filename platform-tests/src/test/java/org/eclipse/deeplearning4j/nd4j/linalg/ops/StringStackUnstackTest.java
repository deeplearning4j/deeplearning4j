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
 * stack, parallel_stack and unstack of UTF8/UTF16/UTF32 arrays move whole strings, each of its own byte length, so
 * every string must come out exactly: empty strings, 2-, 3- and 4-byte UTF-8 code points, an embedded U+0000 and
 * supplementary-plane characters (UTF-16 surrogate pairs). The oracle is the same stack/unstack of the inputs' C-order
 * logical string lists in Java. Mixed string dtypes stack into the first input's dtype (stack's shape function), each
 * string transcoded.
 *
 * <p>Expected before the string path in helpers::stack/unstack (helpers/impl/string_stack.cpp, called from cpu
 * stack.cpp / cuda stack.cu / vulkan stack.cpp): RED, every stack case reporting "Unexpected error with data type" (the
 * SD_COMMON_TYPES selector holds no string type) and every unstack case refused by unstack's input-type admission.
 * With it: GREEN on nd4j-native (and nd4j-cuda-12.9 in the CUDA round).
 */
@NativeTag
public class StringStackUnstackTest extends BaseNd4jTestWithBackends {

    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};

    /** Twelve strings: empty ones, multi-byte and supplementary code points, an embedded NUL. */
    private static final String[] TEXT = {"alpha", "", "héllo", "漢字", "nul\u0000mid",
            "𝄞 clef", "z", "", "ü", "€uro", "😀", "end"};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stackParallelStackAndUnstackMoveEveryStringExactly(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            stackCases(type, failures);
            unstackCases(type, failures);
        }
        mixedTypeStackCases(failures);
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " string stack/unstack mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    /** A C-order logical string array: its strings in C order and its shape. */
    private static final class Logical {
        final String[] values;
        final long[] shape;

        Logical(String[] values, long... shape) {
            this.values = values;
            this.shape = shape;
        }

        INDArray as(DataType type) {
            return Nd4j.create(Nd4j.createTypedBuffer(values, type), shape, Nd4j.getStrides(shape, 'c'), 0L, 'c', type);
        }
    }

    private static void stackCases(DataType type, List<String> failures) {
        Logical a = new Logical(Arrays.copyOfRange(TEXT, 0, 6), 2, 3);
        Logical b = new Logical(Arrays.copyOfRange(TEXT, 6, 12), 2, 3);
        String[] reversed = new String[6];
        for (int i = 0; i < 6; i++) reversed[i] = TEXT[11 - i];
        Logical c = new Logical(reversed, 2, 3);
        for (int axis = 0; axis <= 2; axis++) {
            checkStack(type + " stack [2,3]x2 axis " + axis, "stack", type, new Logical[] {a, b}, axis, axis, failures);
        }
        checkStack(type + " stack [2,3]x2 axis -1", "stack", type, new Logical[] {a, b}, -1, 2, failures);
        checkStack(type + " stack [2,3]x3 axis 1", "stack", type, new Logical[] {a, b, c}, 1, 1, failures);
        Logical[] vectors = new Logical[3];
        for (int k = 0; k < 3; k++) vectors[k] = new Logical(Arrays.copyOfRange(TEXT, 4 * k, 4 * k + 4), 4);
        checkStack(type + " stack [4]x3 axis 0", "stack", type, vectors, 0, 0, failures);
        checkStack(type + " stack [4]x3 axis 1", "stack", type, vectors, 1, 1, failures);
        Logical[] scalars = new Logical[TEXT.length];
        for (int k = 0; k < TEXT.length; k++) scalars[k] = new Logical(new String[] {TEXT[k]});
        checkStack(type + " stack scalars", "stack", type, scalars, 0, 0, failures);
        checkStack(type + " parallel_stack [2,3]x2", "parallel_stack", type, new Logical[] {a, b}, null, 0, failures);
    }

    private static void unstackCases(DataType type, List<String> failures) {
        Logical cube = new Logical(TEXT, 2, 3, 2);
        for (int axis = 0; axis <= 2; axis++) checkUnstack(type + " unstack [2,3,2] axis " + axis, type, cube, axis, axis, failures);
        checkUnstack(type + " unstack [2,3,2] axis -1", type, cube, -1, 2, failures);
        Logical matrix = new Logical(TEXT, 3, 4);
        checkUnstack(type + " unstack [3,4] axis 0", type, matrix, 0, 0, failures);
        checkUnstack(type + " unstack [3,4] axis 1", type, matrix, 1, 1, failures);
        checkUnstack(type + " unstack [12] to scalars", type, new Logical(TEXT, TEXT.length), 0, 0, failures);
    }

    /** Inputs in different string dtypes stack into the first input's dtype, every string transcoded exactly. */
    private static void mixedTypeStackCases(List<String> failures) {
        Logical a = new Logical(Arrays.copyOfRange(TEXT, 0, 6), 2, 3);
        Logical b = new Logical(Arrays.copyOfRange(TEXT, 6, 12), 2, 3);
        Logical c = new Logical(Arrays.copyOfRange(TEXT, 3, 9), 2, 3);
        DataType[][] orders = {
                {DataType.UTF8, DataType.UTF16, DataType.UTF32},
                {DataType.UTF16, DataType.UTF32, DataType.UTF8},
                {DataType.UTF32, DataType.UTF8, DataType.UTF16}};
        for (DataType[] order : orders) {
            INDArray[] inputs = {a.as(order[0]), b.as(order[1]), c.as(order[2])};
            String context = "mixed stack " + Arrays.toString(order) + " axis 1";
            INDArray out;
            try {
                out = Nd4j.exec(DynamicCustomOp.builder("stack").addInputs(inputs).addIntegerArguments(1L).build())[0];
            } catch (RuntimeException e) {
                failures.add(context + ": threw " + firstLine(e));
                continue;
            }
            compare(context, order[0], out, stackOracle(new Logical[] {a, b, c}, 1), failures);
        }
    }

    private static void checkStack(String context, String op, DataType type, Logical[] parts, Integer axisArg, int axis,
                                   List<String> failures) {
        INDArray[] inputs = new INDArray[parts.length];
        for (int k = 0; k < parts.length; k++) inputs[k] = parts[k].as(type);
        INDArray out;
        try {
            DynamicCustomOp call = axisArg == null
                    ? DynamicCustomOp.builder(op).addInputs(inputs).build()
                    : DynamicCustomOp.builder(op).addInputs(inputs).addIntegerArguments(axisArg.longValue()).build();
            out = Nd4j.exec(call)[0];
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        compare(context, type, out, stackOracle(parts, axis), failures);
    }

    private static void checkUnstack(String context, DataType type, Logical input, int axisArg, int axis,
                                     List<String> failures) {
        INDArray[] out;
        try {
            out = Nd4j.exec(DynamicCustomOp.builder("unstack").addInputs(input.as(type))
                    .addIntegerArguments((long) axisArg).build());
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        Logical[] expected = unstackOracle(input, axis);
        if (out.length != expected.length) {
            failures.add(context + ": " + out.length + " outputs, expected " + expected.length);
            return;
        }
        for (int i = 0; i < out.length; i++) compare(context + " output " + i, type, out[i], expected[i], failures);
    }

    /** Output element (a * parts + k) * inner + b is part k's element a * inner + b. */
    private static Logical stackOracle(Logical[] parts, int axis) {
        long[] in = parts[0].shape;
        long[] shape = new long[in.length + 1];
        for (int d = 0, s = 0; d < shape.length; d++) shape[d] = d == axis ? parts.length : in[s++];
        int outer = (int) product(in, 0, axis);
        int inner = (int) product(in, axis, in.length);
        String[] values = new String[outer * parts.length * inner];
        for (int a = 0; a < outer; a++)
            for (int k = 0; k < parts.length; k++)
                for (int b = 0; b < inner; b++) values[(a * parts.length + k) * inner + b] = parts[k].values[a * inner + b];
        return new Logical(values, shape);
    }

    /** Output i's element a * inner + b is input element (a * parts + i) * inner + b. */
    private static Logical[] unstackOracle(Logical input, int axis) {
        long[] in = input.shape;
        int parts = (int) in[axis];
        long[] shape = new long[in.length - 1];
        for (int d = 0, s = 0; d < in.length; d++) if (d != axis) shape[s++] = in[d];
        int outer = (int) product(in, 0, axis);
        int inner = (int) product(in, axis + 1, in.length);
        Logical[] outputs = new Logical[parts];
        for (int i = 0; i < parts; i++) {
            String[] values = new String[outer * inner];
            for (int a = 0; a < outer; a++)
                for (int b = 0; b < inner; b++) values[a * inner + b] = input.values[(a * parts + i) * inner + b];
            outputs[i] = new Logical(values, shape);
        }
        return outputs;
    }

    private static long product(long[] shape, int from, int to) {
        long p = 1;
        for (int d = from; d < to; d++) p *= shape[d];
        return p;
    }

    private static void compare(String context, DataType type, INDArray out, Logical expected, List<String> failures) {
        if (out.dataType() != type) {
            failures.add(context + ": dtype " + out.dataType() + ", expected " + type);
            return;
        }
        if (!Arrays.equals(out.shape(), expected.shape)) {
            failures.add(context + ": shape " + Arrays.toString(out.shape()) + ", expected "
                    + Arrays.toString(expected.shape));
            return;
        }
        if (out.length() != expected.values.length) {
            failures.add(context + ": " + out.length() + " strings, expected " + expected.values.length);
            return;
        }
        for (int e = 0; e < expected.values.length; e++) {
            String got;
            try {
                got = out.getString(e);
            } catch (RuntimeException ex) {
                failures.add(context + " [" + e + "]: getString threw " + firstLine(ex));
                return;
            }
            if (!expected.values[e].equals(got)) {
                failures.add(context + " [" + e + "]: expected " + quoted(expected.values[e]) + ", got " + quoted(got));
            }
        }
    }

    private static String quoted(String s) {
        StringBuilder sb = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            if (ch < 0x20 || ch > 0x7e) sb.append(String.format("\\u%04x", (int) ch));
            else sb.append(ch);
        }
        return sb.append('"').toString();
    }

    private static String firstLine(Throwable e) {
        Throwable root = e;
        while (root.getCause() != null && root.getCause() != root) root = root.getCause();
        String message = String.valueOf(root.getMessage());
        int newline = message.indexOf('\n');
        return root.getClass().getSimpleName() + ": " + (newline < 0 ? message : message.substring(0, newline));
    }
}
