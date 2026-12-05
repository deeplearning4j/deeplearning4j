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
 * The string movement ops that the numeric selectors used to refuse loudly (P2): slice, tile, repeat, reverse,
 * concat, select, scatter_update and pad move every string of every string dtype (strings::writeMapped). The oracle is
 * the same C-order index map over a Java String[]. In-place reverse and scatter_update read their own strings from a
 * snapshot; operands of another string dtype are re-encoded; string/number mixes, scatter_update arithmetic op codes
 * and a numeric pad value on strings are refused.
 *
 * <p>Expected before the fix: RED (every string case threw from a numeric selector). With it: GREEN.
 */
@NativeTag
public class StringMovementP2Test extends BaseNd4jTestWithBackends {

    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};
    private static final String[] SUFFIXES = {"", "é", "𝄞", "漢"};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stringMovementOpsMoveEveryString(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            sliceCase(type, failures);
            tileCase(type, failures);
            repeatCases(type, failures);
            reverseCases(type, failures);
            concatCases(type, failures);
            selectCases(type, failures);
            scatterUpdateCases(type, failures);
            padCases(type, failures);
        }
        refusalCases(failures);
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " string movement mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    // ---- cases ----

    private static void sliceCase(DataType type, List<String> failures) {
        long[] xs = {3, 4};
        String[] x = text("s", 12);
        long[] begin = {1, 1};
        long[] size = {2, 2};
        String[] want = new String[4];
        for (int o = 0; o < want.length; o++) {
            long[] c = coords(o, size);
            c[0] += begin[0];
            c[1] += begin[1];
            want[o] = x[index(c, xs)];
        }
        String context = type + " slice [3,4] begin [1,1] size [2,2]";
        INDArray got = run(context, DynamicCustomOp.builder("slice").addInputs(strings(x, type, xs))
                .addIntegerArguments(1, 1, 2, 2).build(), failures);
        if (got != null) check(context, got, type, size, want, failures);
    }

    private static void tileCase(DataType type, List<String> failures) {
        long[] xs = {2, 3};
        long[] out = {4, 6};
        String[] x = text("t", 6);
        String[] want = new String[24];
        for (int o = 0; o < want.length; o++) {
            long[] c = coords(o, out);
            c[0] %= xs[0];
            c[1] %= xs[1];
            want[o] = x[index(c, xs)];
        }
        String context = type + " tile [2,3] reps [2,2]";
        INDArray got = run(context, DynamicCustomOp.builder("tile").addInputs(strings(x, type, xs))
                .addIntegerArguments(2, 2).build(), failures);
        if (got != null) check(context, got, type, out, want, failures);
    }

    private static void repeatCases(DataType type, List<String> failures) {
        long[] xs = {2, 3};
        String[] x = text("r", 6);

        long[] out = {2, 6};
        String[] want = new String[12];
        for (int o = 0; o < want.length; o++) {
            long[] c = coords(o, out);
            c[1] /= 2;
            want[o] = x[index(c, xs)];
        }
        String context = type + " repeat [2,3] count 2 axis 1";
        INDArray got = run(context, DynamicCustomOp.builder("repeat").addInputs(strings(x, type, xs))
                .addIntegerArguments(2, 1).build(), failures);
        if (got != null) check(context, got, type, out, want, failures);

        // Per-element counts {1, 0, 2}: input columns 0, 2, 2.
        long[] along = {0, 2, 2};
        String[] wantCounts = new String[6];
        for (int o = 0; o < wantCounts.length; o++) {
            long[] c = coords(o, xs);
            c[1] = along[(int) c[1]];
            wantCounts[o] = x[index(c, xs)];
        }
        context = type + " repeat [2,3] counts {1,0,2} axis 1";
        got = run(context, DynamicCustomOp.builder("repeat")
                .addInputs(strings(x, type, xs), Nd4j.createFromArray(1, 0, 2)).addIntegerArguments(1).build(), failures);
        if (got != null) check(context, got, type, xs, wantCounts, failures);
    }

    private static void reverseCases(DataType type, List<String> failures) {
        long[] xs = {3, 4};
        String[] x = text("v", 12);
        for (long[] axes : new long[][] {{1}, {0, 1}}) {
            String[] want = reversed(x, xs, axes);
            String context = type + " reverse [3,4] axes " + Arrays.toString(axes);
            INDArray got = run(context, DynamicCustomOp.builder("reverse").addInputs(strings(x, type, xs))
                    .addIntegerArguments(axes).build(), failures);
            if (got != null) check(context, got, type, xs, want, failures);
        }

        // In place: the op reads its own strings from a snapshot taken before it rewrites them.
        String context = type + " reverse [3,4] axis 0 in place";
        INDArray inPlace = strings(x, type, xs);
        try {
            Nd4j.exec(DynamicCustomOp.builder("reverse").addInputs(inPlace).addOutputs(inPlace).callInplace(true)
                    .addIntegerArguments(0).build());
            check(context, inPlace, type, xs, reversed(x, xs, new long[] {0}), failures);
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + reason(e));
        }
    }

    private static void concatCases(DataType type, List<String> failures) {
        // 1-D: a [2], a rank-0 string (concat takes it as [1]) and b [3] in another string dtype, into a given z.
        String[] a = text("a", 2);
        String[] scalar = {"xé"};
        String[] b = text("b", 3);
        String[] want = new String[6];
        want[0] = a[0];
        want[1] = a[1];
        want[2] = scalar[0];
        System.arraycopy(b, 0, want, 3, 3);
        String context = type + " concat [2] + rank-0 + [3] (" + other(type) + ") axis 0";
        INDArray z = strings(text("stale", 6), type, 6);
        try {
            Nd4j.exec(DynamicCustomOp.builder("concat")
                    .addInputs(strings(a, type, 2), strings(scalar, type), strings(b, other(type), 3))
                    .addOutputs(z).addIntegerArguments(0).build());
            check(context, z, type, new long[] {6}, want, failures);
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + reason(e));
        }

        // 2-D along axis 1: [2,2] + [2,3] -> [2,5].
        String[] p = text("p", 4);
        String[] q = text("q", 6);
        long[] out = {2, 5};
        String[] want2 = new String[10];
        for (int o = 0; o < want2.length; o++) {
            long[] c = coords(o, out);
            want2[o] = c[1] < 2 ? p[index(c, new long[] {2, 2})]
                    : q[index(new long[] {c[0], c[1] - 2}, new long[] {2, 3})];
        }
        context = type + " concat [2,2] + [2,3] axis 1";
        INDArray got = run(context, DynamicCustomOp.builder("concat")
                .addInputs(strings(p, type, 2, 2), strings(q, type, 2, 3)).addIntegerArguments(1).build(), failures);
        if (got != null) check(context, got, type, out, want2, failures);
    }

    private static void selectCases(DataType type, List<String> failures) {
        long[] xs = {2, 3};
        String[] x = text("x", 6);
        String[] y = text("y", 6);
        boolean[][] flags = {{true, false, true}, {false, false, true}};
        String[] want = new String[6];
        for (int o = 0; o < 6; o++) want[o] = flags[o / 3][o % 3] ? x[o] : y[o];
        String context = type + " select per element";
        INDArray got = run(context, DynamicCustomOp.builder("select")
                .addInputs(Nd4j.createFromArray(flags), strings(x, type, xs), strings(y, type, xs)).build(), failures);
        if (got != null) check(context, got, type, xs, want, failures);

        boolean[] rows = {false, true};
        String[] wantRows = new String[6];
        for (int o = 0; o < 6; o++) wantRows[o] = rows[o / 3] ? x[o] : y[o];
        context = type + " select per dim-0 slice, y in " + other(type);
        got = run(context, DynamicCustomOp.builder("select")
                .addInputs(Nd4j.createFromArray(rows), strings(x, type, xs), strings(y, other(type), xs)).build(),
                failures);
        if (got != null) check(context, got, type, xs, wantRows, failures);
    }

    private static void scatterUpdateCases(DataType type, List<String> failures) {
        long[] os = {3, 2};
        String[] operand = text("o", 6);
        String[] updates = text("u", 6);
        // Op code 6 (assign), TAD dimension 1 (rows), indices {2, 0, 2}: row 2 is named twice, the later entry wins.
        String[] want = operand.clone();
        int[] indices = {2, 0, 2};
        for (int e = 0; e < indices.length; e++) {
            want[indices[e] * 2] = updates[e * 2];
            want[indices[e] * 2 + 1] = updates[e * 2 + 1];
        }
        String context = type + " scatter_update rows {2,0,2}, updates in " + other(type);
        INDArray got = run(context, DynamicCustomOp.builder("scatter_update")
                .addInputs(strings(operand, type, os), strings(updates, other(type), os))
                .addIntegerArguments(6, 1, 1, 3, 2, 0, 2).build(), failures);
        if (got != null) check(context, got, type, os, want, failures);

        // In place: the operand's untouched rows are read from a snapshot taken before it is rewritten.
        context = type + " scatter_update rows {2,0,2} in place";
        INDArray inPlace = strings(operand, type, os);
        try {
            Nd4j.exec(DynamicCustomOp.builder("scatter_update").addInputs(inPlace, strings(updates, type, os))
                    .addOutputs(inPlace).callInplace(true).addIntegerArguments(6, 1, 1, 3, 2, 0, 2).build());
            check(context, inPlace, type, os, want, failures);
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + reason(e));
        }
    }

    private static void padCases(DataType type, List<String> failures) {
        long[] xs = {2, 3};
        long[][] paddings = {{1, 1}, {2, 0}};
        long[] out = {4, 5};
        String[] x = text("d", 6);
        String fill = "Fé";
        padCase(type + " pad CONSTANT with a string", type, x, xs, paddings, out, 0, fill, true, failures);
        padCase(type + " pad CONSTANT without a value", type, x, xs, paddings, out, 0, "", false, failures);
        padCase(type + " pad REFLECT", type, x, xs, paddings, out, 1, null, false, failures);
        padCase(type + " pad SYMMETRIC", type, x, xs, paddings, out, 2, null, false, failures);
    }

    private static void padCase(String context, DataType type, String[] x, long[] xs, long[][] paddings, long[] out,
                                int mode, String fill, boolean fillInput, List<String> failures) {
        String[] want = new String[(int) length(out)];
        for (int o = 0; o < want.length; o++) {
            long[] c = coords(o, out);
            boolean outside = false;
            for (int d = 0; d < c.length; d++) {
                long v = c[d] - paddings[d][0];
                long extent = xs[d];
                if (v < 0 || v >= extent) {
                    if (mode == 0) {
                        outside = true;
                        break;
                    }
                    v = mode == 1 ? (v < 0 ? -v : 2 * (extent - 1) - v) : (v < 0 ? -v - 1 : 2 * extent - 1 - v);
                }
                c[d] = v;
            }
            want[o] = outside ? fill : x[index(c, xs)];
        }
        DynamicCustomOp.DynamicCustomOpsBuilder call = DynamicCustomOp.builder("pad");
        call = fillInput
                ? call.addInputs(strings(x, type, xs), Nd4j.createFromArray(paddings), strings(new String[] {fill}, type))
                : call.addInputs(strings(x, type, xs), Nd4j.createFromArray(paddings));
        INDArray got = run(context, call.addIntegerArguments(mode).build(), failures);
        if (got != null) check(context, got, type, out, want, failures);
    }

    private static void refusalCases(List<String> failures) {
        expectThrow("concat [UTF8, FLOAT]", DynamicCustomOp.builder("concat")
                .addInputs(strings(text("m", 2), DataType.UTF8, 2), Nd4j.createFromArray(1.0f, 2.0f))
                .addIntegerArguments(0).build(), failures);

        // R1: arithmetic op codes on strings are refused before anything is written.
        String[] operand = text("o", 6);
        INDArray inPlace = strings(operand, DataType.UTF8, 3, 2);
        expectThrow("scatter_update op code 0 (add) on strings", DynamicCustomOp.builder("scatter_update")
                .addInputs(inPlace, strings(text("u", 2), DataType.UTF8, 1, 2)).addOutputs(inPlace).callInplace(true)
                .addIntegerArguments(0, 1, 1, 1, 0).build(), failures);
        for (int i = 0; i < operand.length; i++) {
            if (!operand[i].equals(inPlace.getString(i))) {
                failures.add("scatter_update op code 0 on strings: the refused call rewrote element " + i);
                break;
            }
        }

        // R2: a number is no pad value for strings.
        expectThrow("pad CONSTANT with a T-argument number on strings", DynamicCustomOp.builder("pad")
                .addInputs(strings(text("d", 6), DataType.UTF8, 2, 3), Nd4j.createFromArray(new long[][] {{1, 1}, {0, 0}}))
                .addIntegerArguments(0).addFloatingPointArguments(1.0).build(), failures);
    }

    // ---- helpers ----

    /** n distinct strings with a prefix, each with a non-ASCII suffix in turn. */
    private static String[] text(String prefix, int n) {
        String[] values = new String[n];
        for (int i = 0; i < n; i++) values[i] = prefix + i + SUFFIXES[i % SUFFIXES.length];
        return values;
    }

    private static DataType other(DataType type) {
        for (int i = 0; i < STRING_TYPES.length; i++) {
            if (STRING_TYPES[i] == type) return STRING_TYPES[(i + 1) % STRING_TYPES.length];
        }
        throw new IllegalArgumentException("Not a string data type: " + type);
    }

    private static INDArray strings(String[] values, DataType type, long... shape) {
        long[] strides = shape.length == 0 ? new long[0] : Nd4j.getStrides(shape, 'c');
        return Nd4j.create(Nd4j.createTypedBuffer(values, type), shape, strides, 0L, 'c', type);
    }

    private static long[] coords(long index, long[] shape) {
        long[] c = new long[shape.length];
        for (int d = shape.length - 1; d >= 0; d--) {
            c[d] = index % shape[d];
            index /= shape[d];
        }
        return c;
    }

    private static int index(long[] c, long[] shape) {
        long i = 0;
        for (int d = 0; d < shape.length; d++) i = i * shape[d] + c[d];
        return (int) i;
    }

    private static long length(long[] shape) {
        long n = 1;
        for (long e : shape) n *= e;
        return n;
    }

    private static String[] reversed(String[] x, long[] shape, long[] axes) {
        String[] want = new String[x.length];
        for (int o = 0; o < x.length; o++) {
            long[] c = coords(o, shape);
            for (long axis : axes) c[(int) axis] = shape[(int) axis] - 1 - c[(int) axis];
            want[o] = x[index(c, shape)];
        }
        return want;
    }

    private static INDArray run(String context, DynamicCustomOp op, List<String> failures) {
        try {
            return Nd4j.exec(op)[0];
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + reason(e));
            return null;
        }
    }

    private static void expectThrow(String context, DynamicCustomOp op, List<String> failures) {
        try {
            Nd4j.exec(op);
        } catch (RuntimeException expected) {
            return;
        }
        failures.add(context + ": was accepted");
    }

    private static void check(String context, INDArray got, DataType type, long[] shape, String[] expected,
                              List<String> failures) {
        if (got.dataType() != type || !Arrays.equals(got.shape(), shape)) {
            failures.add(context + ": " + got.dataType() + Arrays.toString(got.shape()) + ", expected " + type
                    + Arrays.toString(shape));
            return;
        }
        for (int i = 0; i < expected.length; i++) {
            String value;
            try {
                value = got.getString(i);
            } catch (RuntimeException e) {
                failures.add(context + " [" + i + "]: getString threw " + reason(e));
                return;
            }
            if (!expected[i].equals(value)) {
                failures.add(context + " [" + i + "]: expected \"" + expected[i] + "\", got \"" + value + "\"");
            }
        }
    }

    /** The outer message's first line and the root cause's, which carries the native reason. */
    private static String reason(Throwable e) {
        Throwable root = e;
        while (root.getCause() != null && root.getCause() != root) root = root.getCause();
        String outer = String.valueOf(e.getMessage()).split("\n")[0];
        if (root == e) return outer;
        return outer + " <- " + String.valueOf(root.getMessage()).split("\n")[0];
    }
}
