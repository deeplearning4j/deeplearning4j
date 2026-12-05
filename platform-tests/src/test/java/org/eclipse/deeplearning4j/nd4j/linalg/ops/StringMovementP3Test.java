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
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * The P3 string movement ops (strings::writeMapped): gather, gather_nd, split, split_v, unique, unique_with_counts,
 * where_np, Where, scatter_upd, scatter_nd_update, scatter_nd, flatten, reverse_sequence and mirror_pad move every
 * string of every string dtype. The oracle is the same index map over a Java String[]. Out-of-range gather indices
 * give empty strings (refused under checkIndices); scatters are serial with the last entry winning; scatter_nd places
 * onto empty strings and refuses a slice named twice; a string Where condition and an over-long mirror padding are
 * refused. A numeric companion keeps unique (stepped view, coherence through prepare/register) and BOOL
 * reverse_sequence on their contract.
 *
 * <p>Expected before the fix: RED (every string case was refused by the op descriptors). With it: GREEN.
 */
@NativeTag
public class StringMovementP3Test extends BaseNd4jTestWithBackends {

    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};
    private static final String[] SUFFIXES = {"", "é", "𝄞", "漢"};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stringMovementOpsMoveEveryStringP3(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            gatherCases(type, failures);
            gatherNdCases(type, failures);
            splitCases(type, failures);
            uniqueCases(type, failures);
            whereNpCases(type, failures);
            whereCases(type, failures);
            scatterCases(type, failures);
            scatterNdCase(type, failures);
            flattenCases(type, failures);
            reverseSequenceCase(type, failures);
            mirrorPadCases(type, failures);
        }
        refusalCases(failures);
        report(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void numericMovementKeepsItsContract(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        // unique over a stepped view {5, 5, 7, 5}: first-occurrence order, values / indices / counts.
        INDArray base = Nd4j.createFromArray(5f, 1f, 5f, 2f, 7f, 1f, 5f, 3f);
        INDArray view = base.get(NDArrayIndex.interval(0, 2, 8));
        INDArray[] got = runAll("unique_with_counts on a stepped view",
                DynamicCustomOp.builder("unique_with_counts").addInputs(view).build(), failures);
        if (got != null) {
            checkDoubles("unique_with_counts values", got[0], new double[] {5, 7}, failures);
            checkLongs("unique_with_counts indices", got[1], new long[] {0, 0, 1, 0}, failures);
            checkLongs("unique_with_counts counts", got[2], new long[] {3, 1}, failures);
        }
        got = runAll("unique on a stepped view", DynamicCustomOp.builder("unique").addInputs(view).build(), failures);
        if (got != null) {
            checkDoubles("unique values", got[0], new double[] {5, 7}, failures);
            checkLongs("unique indices", got[1], new long[] {0, 0, 1, 0}, failures);
        }

        // reverse_sequence on BOOL: row 0 reverses its first 3, row 1 its first 2.
        INDArray flags = Nd4j.createFromArray(new boolean[][] {{true, false, false}, {false, true, true}});
        got = runAll("reverse_sequence BOOL", DynamicCustomOp.builder("reverse_sequence")
                .addInputs(flags, Nd4j.createFromArray(3, 2)).addIntegerArguments(1, 0).build(), failures);
        if (got != null) {
            checkDoubles("reverse_sequence BOOL", got[0], new double[] {0, 0, 1, 1, 0, 1}, failures);
        }
        report(failures);
    }

    // ---- cases ----

    private static void gatherCases(DataType type, List<String> failures) {
        long[] xs = {3, 2};
        String[] x = text("g", 6);
        int[] picks = {2, 0, 2};
        String[] want = new String[6];
        for (int j = 0; j < 3; j++) {
            for (int b = 0; b < 2; b++) want[j * 2 + b] = x[picks[j] * 2 + b];
        }
        String context = type + " gather axis 0 indices {2,0,2}";
        check(context, first(context, DynamicCustomOp.builder("gather")
                .addInputs(strings(x, type, xs), Nd4j.createFromArray(picks)).addIntegerArguments(0).build(), failures),
                type, xs, want, failures);

        int[] columns = {1, 0};
        String[] wantColumns = new String[6];
        for (int a = 0; a < 3; a++) {
            for (int j = 0; j < 2; j++) wantColumns[a * 2 + j] = x[a * 2 + columns[j]];
        }
        context = type + " gather axis 1 int-arg indices {1,0}";
        check(context, first(context, DynamicCustomOp.builder("gather").addInputs(strings(x, type, xs))
                .addIntegerArguments(1, 1, 0).build(), failures), type, xs, wantColumns, failures);

        // Out of range without checkIndices: the string zero slice.
        context = type + " gather axis 0 indices {0,5} unchecked";
        check(context, first(context, DynamicCustomOp.builder("gather")
                .addInputs(strings(x, type, xs), Nd4j.createFromArray(0, 5)).addIntegerArguments(0)
                .addBooleanArguments(false).build(), failures), type, new long[] {2, 2}, new String[] {x[0], x[1], "", ""},
                failures);
    }

    private static void gatherNdCases(DataType type, List<String> failures) {
        long[] xs = {2, 3};
        String[] x = text("n", 6);
        String context = type + " gather_nd tuples [[1,2],[0,0]]";
        check(context, first(context, DynamicCustomOp.builder("gather_nd")
                .addInputs(strings(x, type, xs), Nd4j.createFromArray(new long[][] {{1, 2}, {0, 0}})).build(), failures),
                type, new long[] {2}, new String[] {x[5], x[0]}, failures);

        context = type + " gather_nd row tuple [[1]]";
        check(context, first(context, DynamicCustomOp.builder("gather_nd")
                .addInputs(strings(x, type, xs), Nd4j.createFromArray(new long[][] {{1}})).build(), failures),
                type, new long[] {1, 3}, new String[] {x[3], x[4], x[5]}, failures);

        context = type + " gather_nd tuples [[0,1],[5,0]] unchecked";
        check(context, first(context, DynamicCustomOp.builder("gather_nd")
                .addInputs(strings(x, type, xs), Nd4j.createFromArray(new long[][] {{0, 1}, {5, 0}})).build(), failures),
                type, new long[] {2}, new String[] {x[1], ""}, failures);
    }

    private static void splitCases(DataType type, List<String> failures) {
        String[] x = text("s", 8);
        String context = type + " split [4,2] into 2 along axis 0";
        INDArray[] parts = runAll(context, DynamicCustomOp.builder("split").addInputs(strings(x, type, 4, 2))
                .addIntegerArguments(2, 0).build(), failures);
        if (parts != null) {
            check(context + " part 0", parts[0], type, new long[] {2, 2}, Arrays.copyOfRange(x, 0, 4), failures);
            check(context + " part 1", parts[1], type, new long[] {2, 2}, Arrays.copyOfRange(x, 4, 8), failures);
        }

        String[] y = text("v", 10);
        String[] wantA = new String[4];
        String[] wantB = new String[6];
        for (int r = 0; r < 2; r++) {
            for (int c = 0; c < 2; c++) wantA[r * 2 + c] = y[r * 5 + c];
            for (int c = 0; c < 3; c++) wantB[r * 3 + c] = y[r * 5 + 2 + c];
        }
        context = type + " split_v [2,5] sizes {2,3} along axis 1";
        parts = runAll(context, DynamicCustomOp.builder("split_v")
                .addInputs(strings(y, type, 2, 5), Nd4j.createFromArray(2, 3)).addIntegerArguments(1).build(), failures);
        if (parts != null) {
            check(context + " part 0", parts[0], type, new long[] {2, 2}, wantA, failures);
            check(context + " part 1", parts[1], type, new long[] {2, 3}, wantB, failures);
        }
    }

    private static void uniqueCases(DataType type, List<String> failures) {
        String[] x = {"a", "bé", "a", "𝄞", "bé", "a"};
        String[] values = {"a", "bé", "𝄞"};
        long[] indices = {0, 1, 0, 2, 1, 0};
        String context = type + " unique [6]";
        INDArray[] got = runAll(context, DynamicCustomOp.builder("unique").addInputs(strings(x, type, 6)).build(),
                failures);
        if (got != null) {
            check(context + " values", got[0], type, new long[] {3}, values, failures);
            checkLongs(context + " indices", got[1], indices, failures);
        }
        context = type + " unique_with_counts [2,3]";
        got = runAll(context, DynamicCustomOp.builder("unique_with_counts").addInputs(strings(x, type, 2, 3)).build(),
                failures);
        if (got != null) {
            check(context + " values", got[0], type, new long[] {3}, values, failures);
            checkLongs(context + " indices", got[1], indices, failures);
            checkLongs(context + " counts", got[2], new long[] {3, 2, 1}, failures);
        }
    }

    private static void whereNpCases(DataType type, List<String> failures) {
        long[] xs = {2, 3};
        String[] x = text("x", 6);
        boolean[][] flags = {{true, false, true}, {false, false, true}};
        // A condition of x's shape: false keeps x's string, the k-th true takes y's k-th.
        String[] y = text("y", 3);
        String[] want = new String[6];
        int k = 0;
        for (int o = 0; o < 6; o++) want[o] = flags[o / 3][o % 3] ? y[k++] : x[o];
        String context = type + " where_np replacement, y in " + other(type);
        check(context, first(context, DynamicCustomOp.builder("where_np")
                .addInputs(Nd4j.createFromArray(flags), strings(x, type, xs), strings(y, other(type), 3)).build(),
                failures), type, xs, want, failures);

        String[] wantScalar = new String[6];
        for (int o = 0; o < 6; o++) wantScalar[o] = flags[o / 3][o % 3] ? "Sé" : x[o];
        context = type + " where_np scalar replacement";
        check(context, first(context, DynamicCustomOp.builder("where_np")
                .addInputs(Nd4j.createFromArray(flags), strings(x, type, xs), strings(new String[] {"Sé"}, type))
                .build(), failures), type, xs, wantScalar, failures);

        // Row mask: row r keeps x's row where the flag holds, y's otherwise.
        boolean[] rows = {false, true};
        String[] yRows = text("z", 6);
        String[] wantRows = new String[6];
        for (int o = 0; o < 6; o++) wantRows[o] = rows[o / 3] ? x[o] : yRows[o];
        context = type + " where_np row mask";
        check(context, first(context, DynamicCustomOp.builder("where_np")
                .addInputs(Nd4j.createFromArray(rows), strings(x, type, xs), strings(yRows, type, xs)).build(), failures),
                type, xs, wantRows, failures);
    }

    private static void whereCases(DataType type, List<String> failures) {
        long[] xs = {2, 3};
        String[] x = text("wx", 6);
        String[] y = text("wy", 3);
        boolean[][] flags = {{false, true, true}, {true, false, false}};
        String[] want = new String[6];
        for (int o = 0; o < 6; o++) want[o] = flags[o / 3][o % 3] ? x[o] : y[o % 3];
        String context = type + " Where element-wise, y [1,3] broadcast";
        check(context, first(context, DynamicCustomOp.builder("Where")
                .addInputs(Nd4j.createFromArray(flags), strings(x, type, xs), strings(y, type, 1, 3)).build(), failures),
                type, xs, want, failures);

        String[] y2 = text("wz", 6);
        boolean[] rows = {true, false};
        String[] wantRows = new String[6];
        for (int o = 0; o < 6; o++) wantRows[o] = rows[o / 3] ? x[o] : y2[o];
        context = type + " Where slice mask";
        check(context, first(context, DynamicCustomOp.builder("Where")
                .addInputs(Nd4j.createFromArray(rows), strings(x, type, xs), strings(y2, type, xs)).build(),
                failures), type, xs, wantRows, failures);
    }

    private static void scatterCases(DataType type, List<String> failures) {
        long[] os = {3, 2};
        String[] operand = text("o", 6);
        String[] updates = text("u", 6);
        int[] picks = {2, 0, 2};
        String[] want = operand.clone();
        for (int e = 0; e < picks.length; e++) {
            want[picks[e] * 2] = updates[e * 2];
            want[picks[e] * 2 + 1] = updates[e * 2 + 1];
        }
        String context = type + " scatter_upd rows {2,0,2}, updates in " + other(type);
        check(context, first(context, DynamicCustomOp.builder("scatter_upd")
                .addInputs(strings(operand, type, os), Nd4j.createFromArray(picks), strings(updates, other(type), os))
                .build(), failures), type, os, want, failures);

        context = type + " scatter_upd rows {2,0,2} in place";
        INDArray inPlace = strings(operand, type, os);
        try {
            Nd4j.exec(DynamicCustomOp.builder("scatter_upd")
                    .addInputs(inPlace, Nd4j.createFromArray(picks), strings(updates, type, os)).addOutputs(inPlace)
                    .callInplace(true).build());
            check(context, inPlace, type, os, want, failures);
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + reason(e));
        }

        context = type + " scatter_nd_update tuples [[2],[0],[2]]";
        check(context, first(context, DynamicCustomOp.builder("scatter_nd_update")
                .addInputs(strings(operand, type, os), Nd4j.createFromArray(new long[][] {{2}, {0}, {2}}),
                        strings(updates, type, os)).build(), failures), type, os, want, failures);
    }

    private static void scatterNdCase(DataType type, List<String> failures) {
        String[] updates = text("p", 4);
        String[] want = {"", "", updates[0], updates[1], "", "", updates[2], updates[3]};
        String context = type + " scatter_nd rows [[1],[3]] into [4,2]";
        check(context, first(context, DynamicCustomOp.builder("scatter_nd")
                .addInputs(Nd4j.createFromArray(new long[][] {{1}, {3}}), strings(updates, type, 2, 2),
                        Nd4j.createFromArray(4, 2)).build(), failures), type, new long[] {4, 2}, want, failures);
    }

    private static void flattenCases(DataType type, List<String> failures) {
        String[] a = text("fa", 6);
        String[] b = text("fb", 2);
        String[] wantC = new String[8];
        String[] wantF = new String[8];
        for (int j = 0; j < 6; j++) {
            wantC[j] = a[j];
            wantF[j] = a[(j % 2) * 3 + j / 2];
        }
        wantC[6] = wantF[6] = b[0];
        wantC[7] = wantF[7] = b[1];
        for (char order : new char[] {'c', 'f'}) {
            String context = type + " flatten [2,3] + [2] (" + other(type) + ") order " + order;
            check(context, first(context, DynamicCustomOp.builder("flatten")
                    .addInputs(strings(a, type, 2, 3), strings(b, other(type), 2)).addIntegerArguments((int) order)
                    .build(), failures), type, new long[] {8}, order == 'c' ? wantC : wantF, failures);
        }
    }

    private static void reverseSequenceCase(DataType type, List<String> failures) {
        String[] x = text("q", 8);
        int[] lengths = {3, 1};
        String[] want = new String[8];
        for (int r = 0; r < 2; r++) {
            for (int c = 0; c < 4; c++) {
                int from = c < lengths[r] ? lengths[r] - 1 - c : c;
                want[r * 4 + c] = x[r * 4 + from];
            }
        }
        String context = type + " reverse_sequence [2,4] lengths {3,1}";
        check(context, first(context, DynamicCustomOp.builder("reverse_sequence")
                .addInputs(strings(x, type, 2, 4), Nd4j.createFromArray(lengths)).addIntegerArguments(1, 0).build(),
                failures), type, new long[] {2, 4}, want, failures);
    }

    private static void mirrorPadCases(DataType type, List<String> failures) {
        long[] xs = {2, 3};
        long[] out = {4, 7};
        int[][] paddings = {{1, 1}, {2, 2}};
        String[] x = text("m", 6);
        for (int mode : new int[] {0, 1}) {
            int border = mode == 0 ? 0 : 1;
            String[] want = new String[28];
            for (int o = 0; o < want.length; o++) {
                long[] c = coords(o, out);
                for (int d = 0; d < 2; d++) {
                    long v = c[d] - paddings[d][0];
                    long extent = xs[d];
                    if (v < 0) v = -v - border;
                    else if (v >= extent) v = 2 * (extent - 1) + border - v;
                    c[d] = v;
                }
                want[o] = x[index(c, xs)];
            }
            String context = type + " mirror_pad " + (mode == 0 ? "REFLECT" : "SYMMETRIC");
            check(context, first(context, DynamicCustomOp.builder("mirror_pad")
                    .addInputs(strings(x, type, xs), Nd4j.createFromArray(paddings)).addIntegerArguments(mode).build(),
                    failures), type, out, want, failures);
        }
    }

    private static void refusalCases(List<String> failures) {
        expectThrow("Where with a string condition", DynamicCustomOp.builder("Where")
                .addInputs(strings(text("c", 6), DataType.UTF8, 2, 3), Nd4j.createFromArray(new float[][] {{1, 2, 3}, {4, 5, 6}}),
                        Nd4j.createFromArray(new float[][] {{6, 5, 4}, {3, 2, 1}})).build(), failures);
        expectThrow("scatter_nd on strings naming one slice twice", DynamicCustomOp.builder("scatter_nd")
                .addInputs(Nd4j.createFromArray(new long[][] {{1}, {1}}), strings(text("p", 4), DataType.UTF8, 2, 2),
                        Nd4j.createFromArray(4, 2)).build(), failures);
        expectThrow("gather strings with an out-of-range index under checkIndices", DynamicCustomOp.builder("gather")
                .addInputs(strings(text("g", 6), DataType.UTF8, 3, 2), Nd4j.createFromArray(0, 5)).addIntegerArguments(0)
                .build(), failures);
        expectThrow("gather_nd strings with an out-of-range tuple under checkIndices", DynamicCustomOp.builder("gather_nd")
                .addInputs(strings(text("n", 6), DataType.UTF8, 2, 3), Nd4j.createFromArray(new long[][] {{0, 1}, {5, 0}}))
                .addBooleanArguments(true).build(), failures);
        expectThrow("mirror_pad REFLECT padding past one reflection", DynamicCustomOp.builder("mirror_pad")
                .addInputs(strings(text("m", 6), DataType.UTF8, 2, 3), Nd4j.createFromArray(new int[][] {{2, 0}, {0, 0}}))
                .addIntegerArguments(0).build(), failures);
        expectThrow("scatter_upd strings with FLOAT updates", DynamicCustomOp.builder("scatter_upd")
                .addInputs(strings(text("o", 6), DataType.UTF8, 3, 2), Nd4j.createFromArray(1),
                        Nd4j.createFromArray(new float[][] {{1, 2}})).build(), failures);
    }

    // ---- helpers ----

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

    private static INDArray[] runAll(String context, DynamicCustomOp op, List<String> failures) {
        try {
            return Nd4j.exec(op);
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + reason(e));
            return null;
        }
    }

    private static INDArray first(String context, DynamicCustomOp op, List<String> failures) {
        INDArray[] outputs = runAll(context, op, failures);
        return outputs == null ? null : outputs[0];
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
        if (got == null) return;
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

    private static void checkLongs(String context, INDArray got, long[] expected, List<String> failures) {
        long[] values = got.toLongVector();
        if (!Arrays.equals(values, expected)) {
            failures.add(context + ": expected " + Arrays.toString(expected) + ", got " + Arrays.toString(values));
        }
    }

    private static void checkDoubles(String context, INDArray got, double[] expected, List<String> failures) {
        if (got.length() != expected.length) {
            failures.add(context + ": length " + got.length() + ", expected " + expected.length);
            return;
        }
        for (int i = 0; i < expected.length; i++) {
            if (got.getDouble(i) != expected[i]) {
                failures.add(context + " [" + i + "]: expected " + expected[i] + ", got " + got.getDouble(i));
            }
        }
    }

    private static void report(List<String> failures) {
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " string movement mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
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
