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
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * stack and unstack on FP8 storage. Both move elements without reading their values, so every input code must come
 * out bit for bit: NaN codes, -0, subnormals and the e5m2 infinities included. Inputs and outputs are written and read
 * through a bit cast, never a conversion, and the oracle is the same stack/unstack of the inputs' logical code
 * matrices in Java. The cases reach every copy path of helpers::stack/unstack: the memcpy path (C order), the strided
 * path (transposed views; unstack's column TADs), whose TransformAny Assign would canonicalize NaN payloads at the FP8
 * dtype, and the single-element path (offset scalar views; rank-1 to scalars).
 *
 * <p>Expected without the FP8 dispatch in helpers::stack/unstack (cpu stack.cpp, cuda stack.cu): RED, every case
 * reporting "Unexpected error with data type FLOAT8" / "FLOAT8_E5M2" (the SD_COMMON_TYPES selector has no FP8
 * instantiation), and unstack refused by its admission. With it: GREEN on nd4j-native and nd4j-cuda-12.9.
 */
@NativeTag
public class Fp8StackStorageCopyTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FP8 = {DataType.FLOAT8, DataType.FLOAT8_E5M2};

    /** Every NaN, infinity and zero code of either encoding, plus the extreme finite codes around them. */
    private static final int[] EDGE_CODES = {0x00, 0x80, 0x01, 0x81, 0x7F, 0xFF, 0x7E, 0xFE, 0x7D, 0xFD, 0x7C, 0xFC,
            0x7B, 0xFB, 0x77, 0xF7, 0x78, 0xF8, 0x08, 0x88, 0x04, 0x84, 0x02, 0x82, 0x03, 0x83, 0x40, 0xC0, 0x3F, 0xBF,
            0x70, 0xF0};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stackAndUnstackCopyEveryFp8CodeBitForBit(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : FP8) {
            stackCases(type, failures);
            unstackCases(type, failures);
            concatAssignCases(type, failures);
        }
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " FP8 stack/unstack mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    /**
     * The layout contract on a plain dtype: a stack of transposed or mixed-layout inputs and an unstack of an F-order
     * input along its last axis reproduce the logical elements (the CPU helper's memcpy fast path took any two dense
     * arrays as one memory order).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stackAndUnstackFollowLogicalLayout(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        int[][] a = intMatrix(16, 8, 0);
        int[][] b = intMatrix(16, 8, 1000);
        INDArray ta = Nd4j.createFromArray(a).transpose();
        INDArray tb = Nd4j.createFromArray(b).transpose();
        checkIntStack("INT32 stack transposed inputs", new int[][][] {transpose(a), transpose(b)},
                new INDArray[] {ta, tb}, failures);
        int[][] c = intMatrix(8, 16, 5000);
        checkIntStack("INT32 stack C then transposed", new int[][][] {c, transpose(b)},
                new INDArray[] {Nd4j.createFromArray(c), tb}, failures);
        // An F-order rank-3 input unstacked along its last axis: each TAD is a dense F-order [4, 6] block, each output
        // a C-order [4, 6] array.
        int[] cubeValues = new int[4 * 6 * 3];
        for (int i = 0; i < cubeValues.length; i++) cubeValues[i] = i;
        INDArray cube = Nd4j.createFromArray(cubeValues).reshape('c', 4, 6, 3).dup('f');
        INDArray[] out;
        try {
            out = Nd4j.exec(DynamicCustomOp.builder("unstack").addInputs(cube).addIntegerArguments(2).build());
        } catch (RuntimeException e) {
            failures.add("INT32 unstack F-order last axis: threw " + firstLine(e));
            out = new INDArray[0];
        }
        if (out.length != 3 && failures.isEmpty()) failures.add("INT32 unstack F-order last axis: " + out.length + " outputs");
        for (int k = 0; k < out.length; k++) {
            int[] got = out[k].dup('c').reshape(out[k].length()).toIntVector();
            int at = 0;
            for (int r = 0; r < 4; r++) {
                for (int s = 0; s < 6; s++, at++) {
                    int want = cube.getInt(r, s, k);
                    if (at < got.length && got[at] != want) {
                        failures.add("INT32 unstack F-order last axis [" + k + "][" + r + "," + s + "]: expected " + want
                                + ", got " + got[at]);
                    }
                }
            }
        }
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " stack/unstack layout mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private static void checkIntStack(String context, int[][][] logical, INDArray[] inputs, List<String> failures) {
        INDArray out;
        try {
            out = Nd4j.exec(DynamicCustomOp.builder("stack").addInputs(inputs).addIntegerArguments(0).build())[0];
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        int[] got = out.dup('c').reshape(out.length()).toIntVector();
        int at = 0;
        for (int[][] part : logical) {
            for (int[] row : part) {
                for (int value : row) {
                    if (at < got.length && got[at] != value) {
                        failures.add(context + " [" + at + "]: expected " + value + ", got " + got[at]);
                    }
                    at++;
                }
            }
        }
        if (got.length != at) failures.add(context + ": " + got.length + " elements, expected " + at);
    }

    private static int[][] intMatrix(int rows, int cols, int first) {
        int[][] m = new int[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) m[r][c] = first + r * cols + c;
        }
        return m;
    }

    private static void stackCases(DataType type, List<String> failures) {
        int[][] a = matrix(8, 16, 0);
        int[][] b = matrix(8, 16, 128);
        checkStack(type + " stack C axis 0", type, new int[][][] {a, b},
                new INDArray[] {fromMatrix(type, a), fromMatrix(type, b)}, 0, failures);
        checkStack(type + " stack C axis 1", type, new int[][][] {a, b},
                new INDArray[] {fromMatrix(type, a), fromMatrix(type, b)}, 1, failures);
        // Strided path: each input is the transpose of a C-order [16, 8] matrix.
        int[][] ta = matrix(16, 8, 0);
        int[][] tb = matrix(16, 8, 128);
        checkStack(type + " stack transposed views", type, new int[][][] {transpose(ta), transpose(tb)},
                new INDArray[] {fromMatrix(type, ta).transpose(), fromMatrix(type, tb).transpose()}, 0, failures);
        // Single-element path: offset scalar views of one vector holding every edge code.
        INDArray vector = fromMatrix(type, new int[][] {EDGE_CODES}).reshape(EDGE_CODES.length);
        INDArray[] scalars = new INDArray[EDGE_CODES.length];
        int[][][] logical = new int[EDGE_CODES.length][][];
        for (int i = 0; i < EDGE_CODES.length; i++) {
            scalars[i] = vector.getScalar(i);
            logical[i] = new int[][] {{EDGE_CODES[i]}};
        }
        checkStack(type + " stack offset scalars", type, logical, scalars, 0, failures);
    }

    private static void unstackCases(DataType type, List<String> failures) {
        int[][] m = matrix(16, 16, 0);
        checkUnstack(type + " unstack C axis 0", type, m, fromMatrix(type, m), 0, failures);
        // Strided path: axis 1 unstacks the columns, each a stride-16 TAD.
        checkUnstack(type + " unstack C axis 1", type, m, fromMatrix(type, m), 1, failures);
        checkUnstack(type + " unstack transposed input", type, transpose(m), fromMatrix(type, m).transpose(), 0,
                failures);
        // Single-element path: a vector unstacks into scalars.
        INDArray vector = fromMatrix(type, new int[][] {EDGE_CODES}).reshape(EDGE_CODES.length);
        INDArray[] out;
        try {
            out = Nd4j.exec(DynamicCustomOp.builder("unstack").addInputs(vector).addIntegerArguments(0).build());
        } catch (RuntimeException e) {
            failures.add(type + " unstack vector to scalars: threw " + firstLine(e));
            return;
        }
        if (out.length != EDGE_CODES.length) {
            failures.add(type + " unstack vector to scalars: " + out.length + " outputs, expected " + EDGE_CODES.length);
            return;
        }
        for (int i = 0; i < out.length; i++) {
            compare(type + " unstack vector to scalars [" + i + "]", type, out[i], new int[] {EDGE_CODES[i]}, failures);
        }
    }

    /**
     * concat's NDArray::assign paths on CPU: one FP8 input beside an empty one (the single-survivor assign) and a single
     * FP8 input (the one-input assign). Each holds every NaN, infinity and zero code.
     */
    private static void concatAssignCases(DataType type, List<String> failures) {
        INDArray edge = fromMatrix(type, new int[][] {EDGE_CODES});
        INDArray empty = Nd4j.create(type, 0, EDGE_CODES.length);
        INDArray[][] cases = {{edge, empty}, {edge}};
        String[] names = {"concat FP8 beside an empty input", "concat single FP8 input"};
        for (int k = 0; k < cases.length; k++) {
            INDArray out;
            try {
                out = Nd4j.exec(DynamicCustomOp.builder("concat").addInputs(cases[k]).addIntegerArguments(0).build())[0];
            } catch (RuntimeException e) {
                failures.add(type + " " + names[k] + ": threw " + firstLine(e));
                continue;
            }
            compare(type + " " + names[k], type, out, EDGE_CODES, failures);
        }
    }

    private static void checkStack(String context, DataType type, int[][][] logical, INDArray[] inputs, int axis,
                                   List<String> failures) {
        INDArray out;
        try {
            out = Nd4j.exec(DynamicCustomOp.builder("stack").addInputs(inputs).addIntegerArguments(axis).build())[0];
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        int rows = logical[0].length;
        int cols = logical[0][0].length;
        int[] expected = new int[logical.length * rows * cols];
        int at = 0;
        if (axis == 0) {
            for (int[][] part : logical) {
                for (int r = 0; r < rows; r++) {
                    for (int c = 0; c < cols; c++) expected[at++] = part[r][c];
                }
            }
        } else {
            for (int r = 0; r < rows; r++) {
                for (int[][] part : logical) {
                    for (int c = 0; c < cols; c++) expected[at++] = part[r][c];
                }
            }
        }
        compare(context, type, out, expected, failures);
    }

    private static void checkUnstack(String context, DataType type, int[][] logical, INDArray input, int axis,
                                     List<String> failures) {
        INDArray[] out;
        try {
            out = Nd4j.exec(DynamicCustomOp.builder("unstack").addInputs(input).addIntegerArguments(axis).build());
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        int count = axis == 0 ? logical.length : logical[0].length;
        if (out.length != count) {
            failures.add(context + ": " + out.length + " outputs, expected " + count);
            return;
        }
        for (int k = 0; k < count; k++) {
            int[] expected = new int[axis == 0 ? logical[0].length : logical.length];
            for (int i = 0; i < expected.length; i++) expected[i] = axis == 0 ? logical[k][i] : logical[i][k];
            compare(context + " [" + k + "]", type, out[k], expected, failures);
        }
    }

    private static void compare(String context, DataType type, INDArray out, int[] expected, List<String> failures) {
        if (out.dataType() != type) {
            failures.add(context + ": output dtype " + out.dataType());
            return;
        }
        if (out.length() != expected.length) {
            failures.add(context + ": " + out.length() + " elements, expected " + expected.length);
            return;
        }
        int[] actual = codesOf(out.dup('c').reshape(out.length()));
        int mismatches = 0;
        for (int i = 0; i < actual.length; i++) {
            if (expected[i] != actual[i] && mismatches++ < 8) {
                failures.add(String.format("%s [%d]: expected code 0x%02x, got 0x%02x", context, i, expected[i],
                        actual[i]));
            }
        }
        if (mismatches > 8) failures.add(context + ": " + mismatches + " mismatched codes in total");
    }

    /** A rows x cols matrix of consecutive codes starting at first. */
    private static int[][] matrix(int rows, int cols, int first) {
        int[][] m = new int[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) m[r][c] = (first + r * cols + c) & 0xFF;
        }
        return m;
    }

    private static int[][] transpose(int[][] m) {
        int[][] t = new int[m[0].length][m.length];
        for (int r = 0; r < m.length; r++) {
            for (int c = 0; c < m[0].length; c++) t[c][r] = m[r][c];
        }
        return t;
    }

    /** A C-order FP8 matrix holding exactly the codes named, through a bit cast, never a conversion. */
    private static INDArray fromMatrix(DataType type, int[][] m) {
        int cols = m[0].length;
        byte[] bytes = new byte[m.length * cols];
        for (int r = 0; r < m.length; r++) {
            for (int c = 0; c < cols; c++) bytes[r * cols + c] = (byte) m[r][c];
        }
        INDArray array = Nd4j.create(type, bytes.length);
        Nd4j.exec(new BitCast(Nd4j.createFromArray(bytes), type, array));
        return array.reshape('c', m.length, cols);
    }

    private static int[] codesOf(INDArray fp8) {
        INDArray bytes = Nd4j.create(DataType.INT8, fp8.length());
        Nd4j.exec(new BitCast(fp8, DataType.INT8, bytes));
        int[] codes = bytes.toIntVector();
        for (int i = 0; i < codes.length; i++) codes[i] &= 0xFF;
        return codes;
    }

    private static String firstLine(RuntimeException e) {
        String message = String.valueOf(e.getMessage());
        for (String line : message.split("\n")) {
            if (line.contains("Unexpected error") || line.contains("Exception")) return line.trim();
        }
        return message.split("\n")[0];
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
