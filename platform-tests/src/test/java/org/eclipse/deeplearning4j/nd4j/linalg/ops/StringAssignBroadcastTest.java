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
 * assign is CopyPws: z = y broadcast to z's shape, x only shaping the output (one input: y is x). For string arrays
 * every string of y must land, exactly and re-encoded in z's string dtype, at every z position it broadcasts to:
 * empty strings, 2-, 3- and 4-byte UTF-8 code points, an embedded U+0000 and supplementary-plane characters. The
 * oracle is the same broadcast of y's C-order logical string list in Java.
 *
 * <p>Expected before the F4 fix (StringUtils::broadcastStringAssign + assign.cpp's string branch): RED. Rank-1 cases
 * leave z untouched (allTensorsAlongDimension over no axes is empty), rank >= 2 cases write through per-row string
 * views whose offset every string reader ignores, and two-input cases copy x rather than y. A string x with numeric
 * y and z threw on x's cast. With no output supplied, assign's inferred dtype came from the numeric type join, whose
 * first-operand fallback outside numbers let a string operand pick z's dtype by operand order and length: a string x
 * over a shorter numeric y gave a string z (then refused), a numeric x over a shorter string y a numeric z, two
 * string dtypes the longer operand's. With the fix z takes y's dtype whenever a string takes part (assign copies y).
 * With it: GREEN on nd4j-native (and nd4j-cuda-12.9 in the CUDA round).
 */
@NativeTag
public class StringAssignBroadcastTest extends BaseNd4jTestWithBackends {

    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};

    private static final String[] TEXT = {"alpha", "", "héllo", "漢字", "nul\u0000mid",
            "𝄞 clef", "z", "", "ü", "€uro", "😀", "end"};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void assignBroadcastsEveryStringOfYIntoZ(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType yType : STRING_TYPES) {
            for (DataType zType : STRING_TYPES) {
                String types = yType + "->" + zType;
                // One input: z = x.
                check(types + " copy [12]", null, new Logical(TEXT, 12), yType, zType, failures);
                check(types + " copy [3,4]", null, new Logical(TEXT, 3, 4), yType, zType, failures);
                check(types + " copy [2,3,2]", null, new Logical(TEXT, 2, 3, 2), yType, zType, failures);
                check(types + " copy scalar", null, new Logical(new String[] {TEXT[3]}), yType, zType, failures);
                // Two inputs: z = y broadcast to broadcast(x, y); x's own strings must not appear.
                Logical other = new Logical(blanks("x", 12), 3, 4);
                check(types + " y [3,4] over x [3,4]", other, new Logical(TEXT, 3, 4), yType, zType, failures);
                check(types + " row y [4] into [3,4]", other, new Logical(Arrays.copyOfRange(TEXT, 4, 8), 4),
                        yType, zType, failures);
                check(types + " column y [3,1] into [3,4]", other,
                        new Logical(Arrays.copyOfRange(TEXT, 8, 11), 3, 1), yType, zType, failures);
                check(types + " scalar y into [3,4]", other, new Logical(new String[] {TEXT[10]}), yType, zType,
                        failures);
                check(types + " y [2,1,3] into [2,2,3]", new Logical(blanks("x", 12), 2, 2, 3),
                        new Logical(Arrays.copyOfRange(TEXT, 2, 8), 2, 1, 3), yType, zType, failures);
                check(types + " y [3] over x [2,1] into [2,3]", new Logical(blanks("x", 2), 2, 1),
                        new Logical(Arrays.copyOfRange(TEXT, 5, 8), 3), yType, zType, failures);
            }
        }
        inPlaceCases(failures);
        stringShapeOperandCase(failures);
        inferredOutputCases(failures);
        rejectionCases(failures);
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " string assign mismatches (first " + shown + "):\n"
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

    private static String[] blanks(String prefix, int n) {
        String[] values = new String[n];
        for (int i = 0; i < n; i++) values[i] = prefix + i;
        return values;
    }

    private static long[] broadcastShape(long[] a, long[] b) {
        int rank = Math.max(a.length, b.length);
        long[] shape = new long[rank];
        for (int d = 0; d < rank; d++) {
            int ad = d - (rank - a.length);
            int bd = d - (rank - b.length);
            long ae = ad >= 0 ? a[ad] : 1;
            long be = bd >= 0 ? b[bd] : 1;
            shape[d] = ae == 1 ? be : ae;
        }
        return shape;
    }

    /** z's C-order element o is y's element at o's coordinates, y's unit axes held at 0. */
    private static Logical broadcastOracle(Logical y, long[] zShape) {
        int count = 1;
        for (long e : zShape) count *= (int) e;
        long[] yStride = new long[y.shape.length];
        for (int d = y.shape.length - 1, s = 1; d >= 0; d--) {
            yStride[d] = s;
            s *= (int) y.shape[d];
        }
        String[] values = new String[count];
        for (int o = 0; o < count; o++) {
            int rest = o;
            int source = 0;
            for (int d = zShape.length - 1; d >= 0; d--) {
                int coordinate = rest % (int) zShape[d];
                rest /= (int) zShape[d];
                int yd = d - (zShape.length - y.shape.length);
                if (yd >= 0 && y.shape[yd] != 1) source += coordinate * (int) yStride[yd];
            }
            values[o] = y.values[source];
        }
        return new Logical(values, zShape);
    }

    /**
     * x == null: a copy of y, assign(y, y) (assign declares two inputs). Otherwise assign(x, y) into a placeholder z of
     * broadcast(x, y)'s shape.
     */
    private static void check(String context, Logical x, Logical y, DataType yType, DataType zType,
                              List<String> failures) {
        long[] zShape = x == null ? y.shape : broadcastShape(x.shape, y.shape);
        Logical expected = broadcastOracle(y, zShape);
        int zLength = expected.values.length;
        INDArray z = new Logical(blanks("stale", zLength), zShape).as(zType);
        try {
            DynamicCustomOp.DynamicCustomOpsBuilder call = DynamicCustomOp.builder("assign");
            INDArray yArray = y.as(yType);
            call = x == null ? call.addInputs(yArray, yArray) : call.addInputs(x.as(yType), yArray);
            Nd4j.exec(call.addOutputs(z).build());
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        compare(context, zType, z, expected, failures);
    }

    /** y and z the same array: z keeps every string (its storage is read before it is rewritten). */
    private static void inPlaceCases(List<String> failures) {
        for (DataType type : STRING_TYPES) {
            Logical text = new Logical(TEXT, 3, 4);
            INDArray z = text.as(type);
            try {
                Nd4j.exec(DynamicCustomOp.builder("assign").addInputs(z, z).addOutputs(z).build());
            } catch (RuntimeException e) {
                failures.add(type + " in place: threw " + firstLine(e));
                continue;
            }
            compare(type + " in place", type, z, text, failures);
        }
    }

    /** A string x with numeric y and z only shapes the output: z = y broadcast. */
    private static void stringShapeOperandCase(List<String> failures) {
        INDArray x = new Logical(blanks("x", 6), 2, 3).as(DataType.UTF8);
        INDArray y = Nd4j.createFromArray(1.5f, -2.0f, 3.25f);
        INDArray z = Nd4j.zeros(DataType.FLOAT, 2, 3);
        try {
            Nd4j.exec(DynamicCustomOp.builder("assign").addInputs(x, y).addOutputs(z).build());
        } catch (RuntimeException e) {
            failures.add("string x, FLOAT y, z: threw " + firstLine(e));
            return;
        }
        float[] expected = {1.5f, -2.0f, 3.25f, 1.5f, -2.0f, 3.25f};
        float[] got = z.dup().data().asFloat();
        if (!Arrays.equals(expected, got)) {
            failures.add("string x, FLOAT y, z: expected " + Arrays.toString(expected) + ", got " + Arrays.toString(got));
        }
    }

    /** No output supplied: z has broadcast(x, y)'s shape and, whenever a string takes part, y's dtype. */
    private static void inferredOutputCases(List<String> failures) {
        INDArray x = new Logical(blanks("x", 6), 2, 3).as(DataType.UTF8);
        INDArray y = Nd4j.createFromArray(1.5f, -2.0f, 3.25f);
        INDArray z;
        try {
            z = Nd4j.exec(DynamicCustomOp.builder("assign").addInputs(x, y).build())[0];
        } catch (RuntimeException e) {
            failures.add("UTF8 x [2,3], FLOAT y [3], no z: threw " + firstLine(e));
            z = null;
        }
        if (z != null) {
            float[] expected = {1.5f, -2.0f, 3.25f, 1.5f, -2.0f, 3.25f};
            if (z.dataType() != DataType.FLOAT || !Arrays.equals(z.shape(), new long[] {2, 3})) {
                failures.add("UTF8 x [2,3], FLOAT y [3], no z: got " + z.dataType() + " " + Arrays.toString(z.shape())
                        + ", expected FLOAT [2, 3]");
            } else if (!Arrays.equals(expected, z.dup().data().asFloat())) {
                failures.add("UTF8 x [2,3], FLOAT y [3], no z: expected " + Arrays.toString(expected) + ", got "
                        + Arrays.toString(z.dup().data().asFloat()));
            }
        }
        Logical row = new Logical(Arrays.copyOfRange(TEXT, 4, 8), 4);
        Logical expected = broadcastOracle(row, new long[] {3, 4});
        for (DataType yType : STRING_TYPES) {
            inferred("FLOAT x [3,4], " + yType + " y [4], no z", Nd4j.zeros(DataType.FLOAT, 3, 4), row.as(yType),
                    yType, expected, failures);
            for (DataType xType : STRING_TYPES) {
                inferred(xType + " x [3,4], " + yType + " y [4], no z", new Logical(blanks("x", 12), 3, 4).as(xType),
                        row.as(yType), yType, expected, failures);
            }
        }
    }

    private static void inferred(String context, INDArray x, INDArray y, DataType type, Logical expected,
                                 List<String> failures) {
        INDArray z;
        try {
            z = Nd4j.exec(DynamicCustomOp.builder("assign").addInputs(x, y).build())[0];
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        compare(context, type, z, expected, failures);
    }

    /** No string <-> number conversion, and a string output of the wrong shape, are refused. */
    private static void rejectionCases(List<String> failures) {
        INDArray numeric = Nd4j.createFromArray(1.0f, 2.0f, 3.0f);
        INDArray strings = new Logical(Arrays.copyOfRange(TEXT, 0, 3), 3).as(DataType.UTF8);
        expectThrow("FLOAT y into a UTF8 z", DynamicCustomOp.builder("assign").addInputs(numeric, numeric)
                .addOutputs(new Logical(blanks("s", 3), 3).as(DataType.UTF8)).build(), failures);
        expectThrow("UTF8 y into a FLOAT z", DynamicCustomOp.builder("assign").addInputs(strings, strings)
                .addOutputs(Nd4j.zeros(DataType.FLOAT, 3)).build(), failures);
        expectThrow("UTF8 [3] into a [4] z", DynamicCustomOp.builder("assign").addInputs(strings, strings)
                .addOutputs(new Logical(blanks("s", 4), 4).as(DataType.UTF8)).build(), failures);
        expectThrow("UTF8 [3] into a [2,3] z", DynamicCustomOp.builder("assign").addInputs(strings, strings)
                .addOutputs(new Logical(blanks("s", 6), 2, 3).as(DataType.UTF8)).build(), failures);
    }

    private static void expectThrow(String context, DynamicCustomOp op, List<String> failures) {
        try {
            Nd4j.exec(op);
        } catch (RuntimeException expected) {
            return;
        }
        failures.add(context + ": was accepted");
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
