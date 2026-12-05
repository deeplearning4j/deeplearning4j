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
 * dynamic_partition and dynamic_stitch of UTF8/UTF16/UTF32 arrays move whole strings, each of its own byte length:
 * empty strings, 2-, 3- and 4-byte UTF-8 code points, an embedded U+0000 and supplementary-plane characters must come
 * out exactly. partition: output p takes, in order, the slices whose index is p (an index outside the partitions is
 * dropped). stitch: row r takes the slice of the last index naming r, a row no index names is the empty string, and
 * data inputs in other string dtypes than the output's (data input 0's) are transcoded. Strings and numbers do not
 * convert into each other. The oracle is the same partition / stitch of C-order logical string lists in Java.
 *
 * <p>Expected before the string path (helpers/string_dynamic.cpp from the generic op bodies): RED, every string case
 * refused by the output type admission (outputs were {ALL_FLOATS, ALL_INTS, BOOL, FP8}). With it: GREEN on
 * nd4j-native (and nd4j-cuda-12.9 in the CUDA round).
 */
@NativeTag
public class StringDynamicPartitionStitchTest extends BaseNd4jTestWithBackends {

    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};

    private static final String[] TEXT = {"alpha", "", "héllo", "漢字", "nul\u0000mid",
            "𝄞 clef", "z", "", "ü", "€uro", "😀", "end"};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void partitionAndStitchMoveEveryStringExactly(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            partitionCases(type, failures);
            stitchCases(type, failures);
        }
        transcodingCases(failures);
        rejectionCases(failures);
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " string partition/stitch mismatches (first " + shown + "):\n"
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

    /** Output p of the partition: the slices (sliceLength strings each) whose index is p, in order, as [n, rest...]. */
    private static Logical partitionOracle(Logical data, int[] index, int p, long[] rest) {
        int sliceLength = 1;
        for (long e : rest) sliceLength *= (int) e;
        List<String> values = new ArrayList<>();
        int slices = 0;
        for (int s = 0; s < index.length; s++) {
            if (index[s] != p) continue;
            slices++;
            values.addAll(Arrays.asList(data.values).subList(s * sliceLength, (s + 1) * sliceLength));
        }
        long[] shape = new long[rest.length + 1];
        shape[0] = slices;
        System.arraycopy(rest, 0, shape, 1, rest.length);
        return new Logical(values.toArray(new String[0]), shape);
    }

    private static void checkPartition(String context, DataType type, Logical data, int[] index, int parts,
                                       long[] rest, List<String> failures) {
        INDArray[] out;
        try {
            out = Nd4j.exec(DynamicCustomOp.builder("dynamic_partition")
                    .addInputs(data.as(type), Nd4j.createFromArray(index)).addIntegerArguments(parts).build());
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        if (out.length != parts) {
            failures.add(context + ": " + out.length + " outputs, expected " + parts);
            return;
        }
        for (int p = 0; p < parts; p++) {
            compare(context + " partition " + p, type, out[p], partitionOracle(data, index, p, rest), failures);
        }
    }

    private static void partitionCases(DataType type, List<String> failures) {
        checkPartition(type + " partition [12] into 3", type, new Logical(TEXT, 12),
                new int[] {1, 0, 2, 1, 0, 1, 2, 2, 0, 1, 0, 2}, 3, new long[0], failures);
        checkPartition(type + " partition [4,3] rows into 3", type, new Logical(TEXT, 4, 3),
                new int[] {2, 0, 2, 1}, 3, new long[] {3}, failures);
        checkPartition(type + " partition [6,2] with dropped indices", type, new Logical(TEXT, 6, 2),
                new int[] {0, 5, 1, -1, 1, 0}, 2, new long[] {2}, failures);
    }

    /** Row r: the slice of the last (input, position) whose index is r; an unnamed row is all empty strings. */
    private static Logical stitchOracle(int[][] indices, Logical[] data, long[] rest) {
        int sliceLength = 1;
        for (long e : rest) sliceLength *= (int) e;
        int rows = 0;
        for (int[] index : indices) for (int r : index) rows = Math.max(rows, r + 1);
        String[] values = new String[rows * sliceLength];
        Arrays.fill(values, "");
        for (int k = 0; k < indices.length; k++)
            for (int j = 0; j < indices[k].length; j++)
                for (int b = 0; b < sliceLength; b++)
                    values[indices[k][j] * sliceLength + b] = data[k].values[j * sliceLength + b];
        long[] shape = new long[rest.length + 1];
        shape[0] = rows;
        System.arraycopy(rest, 0, shape, 1, rest.length);
        return new Logical(values, shape);
    }

    private static void checkStitch(String context, DataType[] types, int[][] indices, Logical[] data, long[] rest,
                                    List<String> failures) {
        INDArray[] inputs = new INDArray[2 * indices.length];
        for (int k = 0; k < indices.length; k++) {
            inputs[k] = Nd4j.createFromArray(indices[k]);
            inputs[indices.length + k] = data[k].as(types[k]);
        }
        INDArray out;
        try {
            out = Nd4j.exec(DynamicCustomOp.builder("dynamic_stitch").addInputs(inputs).build())[0];
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        compare(context, types[0], out, stitchOracle(indices, data, rest), failures);
    }

    private static void stitchCases(DataType type, List<String> failures) {
        DataType[] same = {type, type};
        checkStitch(type + " stitch interleaved", same, new int[][] {{0, 2}, {1, 3}},
                new Logical[] {new Logical(new String[] {TEXT[0], TEXT[2]}, 2),
                        new Logical(new String[] {TEXT[3], TEXT[5]}, 2)}, new long[0], failures);
        checkStitch(type + " stitch duplicate index (last wins)", same, new int[][] {{0, 1}, {1, 2}},
                new Logical[] {new Logical(new String[] {TEXT[4], TEXT[8]}, 2),
                        new Logical(new String[] {TEXT[10], TEXT[9]}, 2)}, new long[0], failures);
        checkStitch(type + " stitch unnamed rows are empty", same, new int[][] {{0}, {3}},
                new Logical[] {new Logical(new String[] {TEXT[5]}, 1), new Logical(new String[] {TEXT[11]}, 1)},
                new long[0], failures);
        checkStitch(type + " stitch rows of [2]", same, new int[][] {{2, 0}, {1}},
                new Logical[] {new Logical(Arrays.copyOfRange(TEXT, 0, 4), 2, 2),
                        new Logical(Arrays.copyOfRange(TEXT, 8, 10), 1, 2)}, new long[] {2}, failures);
    }

    /** Mixed string dtypes: stitch data transcode into data input 0's dtype; supplied partition outputs into theirs. */
    private static void transcodingCases(List<String> failures) {
        for (DataType first : STRING_TYPES) {
            for (DataType second : STRING_TYPES) {
                if (first == second) continue;
                checkStitch("stitch " + first + " + " + second, new DataType[] {first, second},
                        new int[][] {{0, 2}, {1, 3}},
                        new Logical[] {new Logical(new String[] {TEXT[2], TEXT[5]}, 2),
                                new Logical(new String[] {TEXT[10], TEXT[3]}, 2)}, new long[0], failures);

                Logical data = new Logical(Arrays.copyOfRange(TEXT, 0, 6), 6);
                int[] index = {1, 0, 1, 0, 1, 1};
                Logical part0 = partitionOracle(data, index, 0, new long[0]);
                Logical part1 = partitionOracle(data, index, 1, new long[0]);
                INDArray out0 = new Logical(new String[] {"a", "b"}, 2).as(second);
                INDArray out1 = new Logical(new String[] {"c", "d", "e", "f"}, 4).as(second);
                String context = "partition " + first + " into " + second + " outputs";
                try {
                    Nd4j.exec(DynamicCustomOp.builder("dynamic_partition")
                            .addInputs(data.as(first), Nd4j.createFromArray(index)).addOutputs(out0, out1)
                            .addIntegerArguments(2).build());
                } catch (RuntimeException e) {
                    failures.add(context + ": threw " + firstLine(e));
                    continue;
                }
                compare(context + " partition 0", second, out0, part0, failures);
                compare(context + " partition 1", second, out1, part1, failures);
            }
        }
    }

    /** No string <-> number conversion, either way, for either op. */
    private static void rejectionCases(List<String> failures) {
        INDArray strings = new Logical(Arrays.copyOfRange(TEXT, 0, 4), 4).as(DataType.UTF8);
        INDArray numbers = Nd4j.createFromArray(1f, 2f, 3f, 4f);
        INDArray index = Nd4j.createFromArray(0, 1, 0, 1);
        expectThrow("partition UTF8 data into FLOAT outputs", DynamicCustomOp.builder("dynamic_partition")
                .addInputs(strings, index).addOutputs(Nd4j.zeros(DataType.FLOAT, 2), Nd4j.zeros(DataType.FLOAT, 2))
                .addIntegerArguments(2).build(), failures);
        expectThrow("partition FLOAT data into UTF8 outputs", DynamicCustomOp.builder("dynamic_partition")
                .addInputs(numbers, index).addOutputs(new Logical(new String[] {"a", "b"}, 2).as(DataType.UTF8),
                        new Logical(new String[] {"c", "d"}, 2).as(DataType.UTF8))
                .addIntegerArguments(2).build(), failures);
        expectThrow("stitch UTF8 + FLOAT data", DynamicCustomOp.builder("dynamic_stitch")
                .addInputs(Nd4j.createFromArray(0, 1), Nd4j.createFromArray(2, 3),
                        new Logical(new String[] {"a", "b"}, 2).as(DataType.UTF8), Nd4j.createFromArray(1f, 2f))
                .build(), failures);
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
