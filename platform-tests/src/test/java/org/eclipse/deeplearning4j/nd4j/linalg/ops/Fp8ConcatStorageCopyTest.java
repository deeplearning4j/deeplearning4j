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
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * concat on FP8 storage. Concat moves elements without reading their values, so an FP8 concat must reproduce every
 * input code bit for bit: NaN codes, -0 and subnormals included. Each case spreads the 256 codes of one FP8 type over
 * its inputs, and the oracle is the same concatenation of the inputs' logical code matrices in Java. Inputs and
 * outputs are written and read through a bit cast, never a conversion. The cases reach every copy path of
 * helpers::concat: whole-buffer memcpy (C order, axis 0, also with unequal inputs), per-row memcpy (C order, axis 1),
 * F-order inputs, and the strided general path (transposed views, offset column views).
 *
 * <p>Expected state without the FP8 cases in helpers::concat (cpu concat.cpp, cuda concat.cu): RED, every case
 * reporting "threw ... Unexpected error with data type FLOAT8" (the SD_COMMON_TYPES selector has no FP8
 * instantiation). With them: GREEN on nd4j-native and nd4j-cuda-12.9.
 */
@NativeTag
public class Fp8ConcatStorageCopyTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FP8 = {DataType.FLOAT8, DataType.FLOAT8_E5M2};

    private enum Layout {
        C_AXIS0, C_AXIS1, F_AXIS1, TRANSPOSED_VIEWS, OFFSET_VIEWS, THREE_UNEQUAL
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void concatCopiesEveryFp8CodeBitForBit(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : FP8) {
            for (Layout layout : Layout.values()) checkCase(type, layout, failures);
        }
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " FP8 concat mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private static void checkCase(DataType type, Layout layout, List<String> failures) {
        String context = type + " " + layout;
        int[][][] logical;
        INDArray[] inputs;
        int axis;
        switch (layout) {
            case C_AXIS0:
                logical = new int[][][] {matrix(8, 16, 0), matrix(8, 16, 128)};
                inputs = new INDArray[] {fromMatrix(type, logical[0]), fromMatrix(type, logical[1])};
                axis = 0;
                break;
            case C_AXIS1:
                logical = new int[][][] {matrix(16, 8, 0), matrix(16, 8, 128)};
                inputs = new INDArray[] {fromMatrix(type, logical[0]), fromMatrix(type, logical[1])};
                axis = 1;
                break;
            case F_AXIS1:
                logical = new int[][][] {matrix(16, 8, 0), matrix(16, 8, 128)};
                inputs = new INDArray[] {fromMatrix(type, logical[0]).dup('f'), fromMatrix(type, logical[1]).dup('f')};
                axis = 1;
                break;
            case TRANSPOSED_VIEWS: {
                int[][] a = matrix(16, 8, 0);
                int[][] b = matrix(16, 8, 128);
                logical = new int[][][] {transpose(a), transpose(b)};
                inputs = new INDArray[] {fromMatrix(type, a).transpose(), fromMatrix(type, b).transpose()};
                axis = 0;
                break;
            }
            case OFFSET_VIEWS: {
                int[][] base = matrix(16, 16, 0);
                logical = new int[][][] {columns(base, 0, 8), columns(base, 8, 16)};
                INDArray array = fromMatrix(type, base);
                inputs = new INDArray[] {array.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 8)),
                        array.get(NDArrayIndex.all(), NDArrayIndex.interval(8, 16))};
                axis = 0;
                break;
            }
            case THREE_UNEQUAL:
                logical = new int[][][] {matrix(3, 16, 0), matrix(7, 16, 48), matrix(6, 16, 160)};
                inputs = new INDArray[] {fromMatrix(type, logical[0]), fromMatrix(type, logical[1]),
                        fromMatrix(type, logical[2])};
                axis = 0;
                break;
            default:
                throw new IllegalArgumentException("unhandled " + layout);
        }

        INDArray out;
        try {
            out = Nd4j.exec(new Concat(axis, inputs))[0];
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        int[][] expected = concat(logical, axis);
        if (out.dataType() != type) {
            failures.add(context + ": output dtype " + out.dataType());
            return;
        }
        long[] expectedShape = {expected.length, expected[0].length};
        if (!Arrays.equals(expectedShape, out.shape())) {
            failures.add(context + ": output shape " + Arrays.toString(out.shape()) + ", expected "
                    + Arrays.toString(expectedShape));
            return;
        }
        int[] actual = codesOf(out.dup('c').reshape(out.length()));
        int columns = expected[0].length;
        int mismatches = 0;
        for (int i = 0; i < actual.length; i++) {
            int code = expected[i / columns][i % columns];
            if (code != actual[i] && mismatches++ < 8) {
                failures.add(String.format("%s [%d, %d]: expected code 0x%02x, got 0x%02x", context, i / columns,
                        i % columns, code, actual[i]));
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

    private static int[][] columns(int[][] m, int from, int to) {
        int[][] out = new int[m.length][to - from];
        for (int r = 0; r < m.length; r++) System.arraycopy(m[r], from, out[r], 0, to - from);
        return out;
    }

    private static int[][] concat(int[][][] parts, int axis) {
        List<int[]> rows = new ArrayList<>();
        if (axis == 0) {
            for (int[][] part : parts) rows.addAll(Arrays.asList(part));
            return rows.toArray(new int[0][]);
        }
        for (int r = 0; r < parts[0].length; r++) {
            int width = 0;
            for (int[][] part : parts) width += part[r].length;
            int[] row = new int[width];
            int at = 0;
            for (int[][] part : parts) {
                System.arraycopy(part[r], 0, row, at, part[r].length);
                at += part[r].length;
            }
            rows.add(row);
        }
        return rows.toArray(new int[0][]);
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
