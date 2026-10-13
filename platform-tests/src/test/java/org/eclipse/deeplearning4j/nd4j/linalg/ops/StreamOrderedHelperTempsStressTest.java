/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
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
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.StandardDeviationBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Standardize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.StandardizeBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Stress test for the stream-ordered lifetime of the temporaries that CUDA op helpers allocate
 * per call: {@code PointersManager} device copies of input/output pointer tables and shape
 * tables, replicated host tables ({@code replicatePointer}) and stack/heap {@code NDArray}
 * scratch inside the op. Those temporaries are now released without a host wait, their free
 * ordered on the stream after the kernels that read them. If a free ran ahead of its readers,
 * the pool would hand the memory to the next allocation while a kernel still read it.
 *
 * <p>Every iteration (200 of them) allocates fresh inputs and outputs, runs each helper, reads
 * the result and closes everything, so the pool keeps recycling the same regions while the
 * next iteration's tables and inputs, with different values, are written into them. The
 * helpers covered:</p>
 * <ul>
 *   <li>{@code concat} with 10 inputs along axis 0 and 9 inputs along axis 1;</li>
 *   <li>{@code stack} (DOUBLE, 9 inputs), {@code unstack} (9 outputs) and {@code split} (4 outputs);</li>
 *   <li>{@code mergeadd} and {@code mergemax} over 12 inputs;</li>
 *   <li>{@code gather}, {@code pad} (REFLECT), {@code reverse}, {@code roll}, {@code onehot},
 *       {@code tile}, {@code repeat} (a per-row repeat table);</li>
 *   <li>{@code dynamic_partition} into 5 outputs and {@code dynamic_stitch} back;</li>
 *   <li>{@code top_k} (values of distinct integers, sorted) and {@code matrix_set_diag}.</li>
 * </ul>
 * <p>All of these move integer-valued floats without arithmetic rounding, so each result is
 * compared EXACTLY with a plain-Java reference computed in the test from the same seeded
 * data (the seed is {@code SEED + iteration}, so consecutive iterations write different
 * values into recycled memory).</p>
 *
 * <p>The floating-point family {@code standardize}, {@code standardize_bp} and
 * {@code reduce_stdev_bp} (whose ops free mean/stdev/sum scratch without a host wait) cycles
 * through {@value #FP_PATTERNS} fixed seeded input patterns; every run of a pattern must be
 * BIT-identical to that pattern's first run, and the first run must be finite.</p>
 *
 * <p>No backend gating: the same contract holds on CPU (where frees are immediate) and on
 * device backends (where they are stream-ordered).</p>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class StreamOrderedHelperTempsStressTest extends BaseNd4jTestWithBackends {

    private static final int ITERATIONS = 200;
    private static final long SEED = 0x5EED_7E4DL;
    private static final int FP_PATTERNS = 3;
    private static final int FP_ROWS = 16;
    private static final int FP_COLS = 33;

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(600)
    public void testHelperTemporariesSurvivePoolReuse(Nd4jBackend backend) {
        float[][][] fpInputs = new float[FP_PATTERNS][][];
        for (int p = 0; p < FP_PATTERNS; p++) {
            Random r = new Random(SEED * 31 + p);
            fpInputs[p] = new float[][]{
                    randomInts(r, FP_ROWS * FP_COLS),
                    randomInts(r, FP_ROWS * FP_COLS),
                    randomInts(r, FP_ROWS)};
        }
        float[][][] fpFirst = new float[FP_PATTERNS][][];

        for (int it = 0; it < ITERATIONS; it++) {
            Random rnd = new Random(SEED + it);
            checkConcatAxis0(rnd, it);
            checkConcatAxis1(rnd, it);
            checkStackDouble(rnd, it);
            checkUnstack(rnd, it);
            checkSplit(rnd, it);
            checkMergeAddAndMax(rnd, it);
            checkGather(rnd, it);
            checkPadReflect(rnd, it);
            checkReverse(rnd, it);
            checkRoll(rnd, it);
            checkOneHot(rnd, it);
            checkTile(rnd, it);
            checkRepeat(rnd, it);
            checkDynamicPartitionAndStitch(rnd, it);
            checkTopK(rnd, it);
            checkMatrixSetDiag(rnd, it);
            checkStandardizeFamily(fpInputs, fpFirst, it);
        }
    }

    // ---------------------------------------------------------------- exact data-movement ops

    private void checkConcatAxis0(Random rnd, int it) {
        int k = 10;
        int cols = 7;
        try (Arena ar = new Arena()) {
            INDArray[] in = new INDArray[k];
            float[][] parts = new float[k][];
            int total = 0;
            for (int i = 0; i < k; i++) {
                int rows = 1 + rnd.nextInt(4);
                parts[i] = randomInts(rnd, rows * cols);
                in[i] = ar.floats(parts[i], rows, cols);
                total += rows;
            }
            INDArray out = ar.out(DataType.FLOAT, total, cols);
            Nd4j.exec(DynamicCustomOp.builder("concat").addInputs(in).addOutputs(out)
                    .addIntegerArguments(new long[]{0}).build());

            float[] expected = new float[total * cols];
            int pos = 0;
            for (float[] part : parts) {
                System.arraycopy(part, 0, expected, pos, part.length);
                pos += part.length;
            }
            assertExact("concat axis 0", it, expected, hostFloats(out));
        }
    }

    private void checkConcatAxis1(Random rnd, int it) {
        int k = 9;
        int rows = 5;
        try (Arena ar = new Arena()) {
            INDArray[] in = new INDArray[k];
            float[][] parts = new float[k][];
            int[] widths = new int[k];
            int total = 0;
            for (int i = 0; i < k; i++) {
                widths[i] = 1 + rnd.nextInt(4);
                parts[i] = randomInts(rnd, rows * widths[i]);
                in[i] = ar.floats(parts[i], rows, widths[i]);
                total += widths[i];
            }
            INDArray out = ar.out(DataType.FLOAT, rows, total);
            Nd4j.exec(DynamicCustomOp.builder("concat").addInputs(in).addOutputs(out)
                    .addIntegerArguments(new long[]{1}).build());

            float[] expected = new float[rows * total];
            int offset = 0;
            for (int i = 0; i < k; i++) {
                for (int r = 0; r < rows; r++) {
                    for (int c = 0; c < widths[i]; c++) {
                        expected[r * total + offset + c] = parts[i][r * widths[i] + c];
                    }
                }
                offset += widths[i];
            }
            assertExact("concat axis 1", it, expected, hostFloats(out));
        }
    }

    private void checkStackDouble(Random rnd, int it) {
        int k = 9;
        int a = 4;
        int b = 6;
        try (Arena ar = new Arena()) {
            INDArray[] in = new INDArray[k];
            double[][] parts = new double[k][];
            for (int i = 0; i < k; i++) {
                float[] f = randomInts(rnd, a * b);
                parts[i] = new double[f.length];
                for (int j = 0; j < f.length; j++) {
                    parts[i][j] = f[j];
                }
                in[i] = ar.track(Nd4j.create(parts[i], new long[]{a, b}, DataType.DOUBLE));
            }
            INDArray out = ar.out(DataType.DOUBLE, a, k, b);
            Nd4j.exec(DynamicCustomOp.builder("stack").addInputs(in).addOutputs(out)
                    .addIntegerArguments(new long[]{1}).build());

            double[] expected = new double[a * k * b];
            for (int x = 0; x < a; x++) {
                for (int i = 0; i < k; i++) {
                    for (int y = 0; y < b; y++) {
                        expected[(x * k + i) * b + y] = parts[i][x * b + y];
                    }
                }
            }
            double[] actual = hostDoubles(out);
            assertEquals(expected.length, actual.length, "stack DOUBLE iteration " + it + ": length");
            for (int i = 0; i < expected.length; i++) {
                if (expected[i] != actual[i]) {
                    fail("stack DOUBLE iteration " + it + ": element " + i + " is " + actual[i]
                            + ", expected " + expected[i]);
                }
            }
        }
    }

    private void checkUnstack(Random rnd, int it) {
        int a = 6;
        int k = 9;
        int b = 5;
        try (Arena ar = new Arena()) {
            float[] data = randomInts(rnd, a * k * b);
            INDArray in = ar.floats(data, a, k, b);
            INDArray[] outs = new INDArray[k];
            for (int i = 0; i < k; i++) {
                outs[i] = ar.out(DataType.FLOAT, a, b);
            }
            Nd4j.exec(DynamicCustomOp.builder("unstack").addInputs(in).addOutputs(outs)
                    .addIntegerArguments(new long[]{1}).build());

            for (int i = 0; i < k; i++) {
                float[] expected = new float[a * b];
                for (int x = 0; x < a; x++) {
                    for (int y = 0; y < b; y++) {
                        expected[x * b + y] = data[(x * k + i) * b + y];
                    }
                }
                assertExact("unstack output " + i, it, expected, hostFloats(outs[i]));
            }
        }
    }

    private void checkSplit(Random rnd, int it) {
        int rows = 7;
        int parts = 4;
        int width = 6;
        int cols = parts * width;
        try (Arena ar = new Arena()) {
            float[] data = randomInts(rnd, rows * cols);
            INDArray in = ar.floats(data, rows, cols);
            INDArray[] outs = new INDArray[parts];
            for (int i = 0; i < parts; i++) {
                outs[i] = ar.out(DataType.FLOAT, rows, width);
            }
            Nd4j.exec(DynamicCustomOp.builder("split").addInputs(in).addOutputs(outs)
                    .addIntegerArguments(new long[]{parts, 1}).build());

            for (int i = 0; i < parts; i++) {
                float[] expected = new float[rows * width];
                for (int r = 0; r < rows; r++) {
                    for (int c = 0; c < width; c++) {
                        expected[r * width + c] = data[r * cols + i * width + c];
                    }
                }
                assertExact("split output " + i, it, expected, hostFloats(outs[i]));
            }
        }
    }

    private void checkMergeAddAndMax(Random rnd, int it) {
        int k = 12;
        int rows = 8;
        int cols = 9;
        int len = rows * cols;
        try (Arena ar = new Arena()) {
            INDArray[] in = new INDArray[k];
            float[][] parts = new float[k][];
            for (int i = 0; i < k; i++) {
                parts[i] = randomInts(rnd, len);
                in[i] = ar.floats(parts[i], rows, cols);
            }
            INDArray sum = ar.out(DataType.FLOAT, rows, cols);
            INDArray max = ar.out(DataType.FLOAT, rows, cols);
            Nd4j.exec(DynamicCustomOp.builder("mergeadd").addInputs(in).addOutputs(sum).build());
            Nd4j.exec(DynamicCustomOp.builder("mergemax").addInputs(in).addOutputs(max).build());

            float[] expectedSum = new float[len];
            float[] expectedMax = new float[len];
            Arrays.fill(expectedMax, Float.NEGATIVE_INFINITY);
            for (float[] part : parts) {
                for (int j = 0; j < len; j++) {
                    expectedSum[j] += part[j];
                    expectedMax[j] = Math.max(expectedMax[j], part[j]);
                }
            }
            assertExact("mergeadd", it, expectedSum, hostFloats(sum));
            assertExact("mergemax", it, expectedMax, hostFloats(max));
        }
    }

    private void checkGather(Random rnd, int it) {
        int rows = 20;
        int cols = 11;
        int n = 30;
        try (Arena ar = new Arena()) {
            float[] data = randomInts(rnd, rows * cols);
            int[] idx = new int[n];
            for (int j = 0; j < n; j++) {
                idx[j] = rnd.nextInt(rows);
            }
            INDArray in = ar.floats(data, rows, cols);
            INDArray indices = ar.ints(idx, n);
            INDArray out = ar.out(DataType.FLOAT, n, cols);
            Nd4j.exec(DynamicCustomOp.builder("gather").addInputs(in, indices).addOutputs(out)
                    .addIntegerArguments(new long[]{0}).build());

            float[] expected = new float[n * cols];
            for (int j = 0; j < n; j++) {
                System.arraycopy(data, idx[j] * cols, expected, j * cols, cols);
            }
            assertExact("gather", it, expected, hostFloats(out));
        }
    }

    private void checkPadReflect(Random rnd, int it) {
        int rows = 9;
        int cols = 13;
        int top = rnd.nextInt(4);
        int bottom = rnd.nextInt(4);
        int left = rnd.nextInt(4);
        int right = rnd.nextInt(4);
        int outRows = rows + top + bottom;
        int outCols = cols + left + right;
        try (Arena ar = new Arena()) {
            float[] data = randomInts(rnd, rows * cols);
            INDArray in = ar.floats(data, rows, cols);
            INDArray paddings = ar.ints(new int[]{top, bottom, left, right}, 2, 2);
            INDArray out = ar.out(DataType.FLOAT, outRows, outCols);
            Nd4j.exec(DynamicCustomOp.builder("pad").addInputs(in, paddings).addOutputs(out)
                    .addIntegerArguments(new long[]{1}).build());

            float[] expected = new float[outRows * outCols];
            for (int r = 0; r < outRows; r++) {
                int sr = reflect(r - top, rows);
                for (int c = 0; c < outCols; c++) {
                    expected[r * outCols + c] = data[sr * cols + reflect(c - left, cols)];
                }
            }
            assertExact("pad REFLECT " + Arrays.toString(new int[]{top, bottom, left, right}), it,
                    expected, hostFloats(out));
        }
    }

    private void checkReverse(Random rnd, int it) {
        int rows = 10;
        int cols = 15;
        try (Arena ar = new Arena()) {
            float[] data = randomInts(rnd, rows * cols);
            INDArray in = ar.floats(data, rows, cols);
            INDArray out = ar.out(DataType.FLOAT, rows, cols);
            Nd4j.exec(DynamicCustomOp.builder("reverse").addInputs(in).addOutputs(out)
                    .addIntegerArguments(new long[]{0, 1}).build());

            float[] expected = new float[rows * cols];
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    expected[r * cols + c] = data[(rows - 1 - r) * cols + (cols - 1 - c)];
                }
            }
            assertExact("reverse", it, expected, hostFloats(out));
        }
    }

    private void checkRoll(Random rnd, int it) {
        int rows = 8;
        int cols = 21;
        int shift = 1 + rnd.nextInt(cols - 1);
        try (Arena ar = new Arena()) {
            float[] data = randomInts(rnd, rows * cols);
            INDArray in = ar.floats(data, rows, cols);
            INDArray out = ar.out(DataType.FLOAT, rows, cols);
            Nd4j.exec(DynamicCustomOp.builder("roll").addInputs(in).addOutputs(out)
                    .addIntegerArguments(new long[]{shift, 1}).build());

            float[] expected = new float[rows * cols];
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    expected[r * cols + (c + shift) % cols] = data[r * cols + c];
                }
            }
            assertExact("roll shift " + shift, it, expected, hostFloats(out));
        }
    }

    private void checkOneHot(Random rnd, int it) {
        int n = 25;
        int depth = 9;
        try (Arena ar = new Arena()) {
            int[] idx = new int[n];
            for (int j = 0; j < n; j++) {
                idx[j] = rnd.nextInt(depth);
            }
            INDArray indices = ar.ints(idx, n);
            INDArray out = ar.out(DataType.FLOAT, n, depth);
            Nd4j.exec(DynamicCustomOp.builder("onehot").addInputs(indices).addOutputs(out)
                    .addIntegerArguments(new long[]{-1, depth})
                    .addFloatingPointArguments(5.0, -1.0).build());

            float[] expected = new float[n * depth];
            for (int j = 0; j < n; j++) {
                for (int c = 0; c < depth; c++) {
                    expected[j * depth + c] = c == idx[j] ? 5f : -1f;
                }
            }
            assertExact("onehot", it, expected, hostFloats(out));
        }
    }

    private void checkTile(Random rnd, int it) {
        int rows = 5;
        int cols = 7;
        int repRows = 3;
        int repCols = 2;
        int outRows = rows * repRows;
        int outCols = cols * repCols;
        try (Arena ar = new Arena()) {
            float[] data = randomInts(rnd, rows * cols);
            INDArray in = ar.floats(data, rows, cols);
            INDArray out = ar.out(DataType.FLOAT, outRows, outCols);
            Nd4j.exec(DynamicCustomOp.builder("tile").addInputs(in).addOutputs(out)
                    .addIntegerArguments(new long[]{repRows, repCols}).build());

            float[] expected = new float[outRows * outCols];
            for (int r = 0; r < outRows; r++) {
                for (int c = 0; c < outCols; c++) {
                    expected[r * outCols + c] = data[(r % rows) * cols + (c % cols)];
                }
            }
            assertExact("tile", it, expected, hostFloats(out));
        }
    }

    private void checkRepeat(Random rnd, int it) {
        int rows = 6;
        int cols = 4;
        long[] iArgs = new long[rows + 1];
        int outRows = 0;
        for (int r = 0; r < rows; r++) {
            iArgs[r] = 1 + rnd.nextInt(3);
            outRows += (int) iArgs[r];
        }
        iArgs[rows] = 0; // axis
        try (Arena ar = new Arena()) {
            float[] data = randomInts(rnd, rows * cols);
            INDArray in = ar.floats(data, rows, cols);
            INDArray out = ar.out(DataType.FLOAT, outRows, cols);
            Nd4j.exec(DynamicCustomOp.builder("repeat").addInputs(in).addOutputs(out)
                    .addIntegerArguments(iArgs).build());

            float[] expected = new float[outRows * cols];
            int o = 0;
            for (int r = 0; r < rows; r++) {
                for (int rep = 0; rep < iArgs[r]; rep++) {
                    System.arraycopy(data, r * cols, expected, o * cols, cols);
                    o++;
                }
            }
            assertExact("repeat " + Arrays.toString(iArgs), it, expected, hostFloats(out));
        }
    }

    private void checkDynamicPartitionAndStitch(Random rnd, int it) {
        int rows = 40;
        int cols = 3;
        int numParts = 5;
        int[] partition = new int[rows];
        for (int r = 0; r < rows; r++) {
            partition[r] = r < numParts ? r : rnd.nextInt(numParts);
        }
        for (int r = rows - 1; r > 0; r--) {
            int s = rnd.nextInt(r + 1);
            int t = partition[r];
            partition[r] = partition[s];
            partition[s] = t;
        }
        int[] counts = new int[numParts];
        for (int p : partition) {
            counts[p]++;
        }
        try (Arena ar = new Arena()) {
            float[] data = randomInts(rnd, rows * cols);
            INDArray in = ar.floats(data, rows, cols);
            INDArray partitions = ar.ints(partition, rows);
            INDArray[] parts = new INDArray[numParts];
            for (int p = 0; p < numParts; p++) {
                parts[p] = ar.out(DataType.FLOAT, counts[p], cols);
            }
            Nd4j.exec(DynamicCustomOp.builder("dynamic_partition").addInputs(in, partitions).addOutputs(parts)
                    .addIntegerArguments(new long[]{numParts}).build());

            INDArray[] stitchIn = new INDArray[2 * numParts];
            for (int p = 0; p < numParts; p++) {
                float[] expected = new float[counts[p] * cols];
                int[] positions = new int[counts[p]];
                int o = 0;
                for (int r = 0; r < rows; r++) {
                    if (partition[r] == p) {
                        System.arraycopy(data, r * cols, expected, o * cols, cols);
                        positions[o++] = r;
                    }
                }
                assertExact("dynamic_partition output " + p, it, expected, hostFloats(parts[p]));
                stitchIn[p] = ar.ints(positions, counts[p]);
                stitchIn[numParts + p] = parts[p];
            }

            INDArray stitched = ar.out(DataType.FLOAT, rows, cols);
            Nd4j.exec(DynamicCustomOp.builder("dynamic_stitch").addInputs(stitchIn).addOutputs(stitched).build());
            assertExact("dynamic_stitch", it, data, hostFloats(stitched));
        }
    }

    private void checkTopK(Random rnd, int it) {
        int rows = 6;
        int cols = 40;
        int k = 7;
        float[] data = new float[rows * cols];
        for (int r = 0; r < rows; r++) {
            Set<Integer> seen = new HashSet<>();
            int c = 0;
            while (c < cols) {
                int v = rnd.nextInt(2001) - 1000;
                if (seen.add(v)) {
                    data[r * cols + c++] = v;
                }
            }
        }
        try (Arena ar = new Arena()) {
            INDArray in = ar.floats(data, rows, cols);
            INDArray[] outs = ar.trackAll(Nd4j.exec(DynamicCustomOp.builder("top_k").addInputs(in)
                    .addIntegerArguments(new long[]{k}).addBooleanArguments(true).build()));
            assertEquals(2, outs.length, "top_k iteration " + it + ": outputs");
            assertTrue(Arrays.equals(new long[]{rows, k}, outs[0].shape()),
                    "top_k iteration " + it + ": values shape " + Arrays.toString(outs[0].shape()));

            float[] expected = new float[rows * k];
            for (int r = 0; r < rows; r++) {
                float[] row = Arrays.copyOfRange(data, r * cols, (r + 1) * cols);
                Arrays.sort(row);
                for (int j = 0; j < k; j++) {
                    expected[r * k + j] = row[cols - 1 - j];
                }
            }
            assertExact("top_k values", it, expected, hostFloats(outs[0]));
        }
    }

    private void checkMatrixSetDiag(Random rnd, int it) {
        int batch = 3;
        int rows = 6;
        int cols = 8;
        try (Arena ar = new Arena()) {
            float[] data = randomInts(rnd, batch * rows * cols);
            float[] diag = randomInts(rnd, batch * rows);
            INDArray in = ar.floats(data, batch, rows, cols);
            INDArray d = ar.floats(diag, batch, rows);
            INDArray out = ar.out(DataType.FLOAT, batch, rows, cols);
            Nd4j.exec(DynamicCustomOp.builder("matrix_set_diag").addInputs(in, d).addOutputs(out).build());

            float[] expected = data.clone();
            for (int b = 0; b < batch; b++) {
                for (int i = 0; i < rows; i++) {
                    expected[(b * rows + i) * cols + i] = diag[b * rows + i];
                }
            }
            assertExact("matrix_set_diag", it, expected, hostFloats(out));
        }
    }

    // ---------------------------------------------------------------- floating-point family

    /**
     * standardize, standardize_bp and reduce_stdev_bp along axis 1 of a fresh copy of pattern
     * {@code it % FP_PATTERNS}; every result must be bit-identical to that pattern's first run.
     */
    private void checkStandardizeFamily(float[][][] inputs, float[][][] first, int it) {
        int p = it % FP_PATTERNS;
        float[][] results = new float[3][];
        try (Arena ar = new Arena()) {
            INDArray x = ar.floats(inputs[p][0], FP_ROWS, FP_COLS);
            INDArray eps = ar.floats(inputs[p][1], FP_ROWS, FP_COLS);
            INDArray gradO = ar.floats(inputs[p][2], FP_ROWS);
            INDArray standardized = ar.out(DataType.FLOAT, FP_ROWS, FP_COLS);
            INDArray standardizeGrad = ar.out(DataType.FLOAT, FP_ROWS, FP_COLS);
            INDArray stdevGrad = ar.out(DataType.FLOAT, FP_ROWS, FP_COLS);

            Nd4j.exec(new Standardize(x, standardized, 1));
            Nd4j.exec(new StandardizeBp(x, eps, standardizeGrad, 1));
            Nd4j.exec(new StandardDeviationBp(x, gradO, stdevGrad, false, false, 1));

            results[0] = hostFloats(standardized);
            results[1] = hostFloats(standardizeGrad);
            results[2] = hostFloats(stdevGrad);
        }
        String[] names = {"standardize", "standardize_bp", "reduce_stdev_bp"};
        if (first[p] == null) {
            for (int i = 0; i < results.length; i++) {
                for (int j = 0; j < results[i].length; j++) {
                    assertTrue(Float.isFinite(results[i][j]),
                            names[i] + " pattern " + p + " first run: element " + j + " is " + results[i][j]);
                }
            }
            first[p] = results;
            return;
        }
        for (int i = 0; i < results.length; i++) {
            assertBitIdentical(names[i] + " pattern " + p, it, first[p][i], results[i]);
        }
    }

    // ---------------------------------------------------------------- helpers

    /** Owns every array one check creates; closing it closes them all. */
    private static final class Arena implements AutoCloseable {
        private final List<INDArray> arrays = new ArrayList<>();

        INDArray track(INDArray a) {
            arrays.add(a);
            return a;
        }

        INDArray[] trackAll(INDArray... as) {
            arrays.addAll(Arrays.asList(as));
            return as;
        }

        INDArray floats(float[] data, long... shape) {
            return track(Nd4j.create(data, shape, DataType.FLOAT));
        }

        INDArray ints(int[] data, long... shape) {
            return track(Nd4j.create(data, shape, DataType.INT32));
        }

        INDArray out(DataType type, long... shape) {
            return track(Nd4j.create(type, shape));
        }

        @Override
        public void close() {
            for (int i = arrays.size() - 1; i >= 0; i--) {
                INDArray a = arrays.get(i);
                if (a != null && !a.wasClosed() && a.closeable()) {
                    a.close();
                }
            }
            arrays.clear();
        }
    }

    private static float[] randomInts(Random rnd, int n) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = rnd.nextInt(2001) - 1000;
        }
        return out;
    }

    /** REFLECT padding source index for output coordinate {@code t} of a dimension of size {@code n}. */
    private static int reflect(int t, int n) {
        if (t < 0) {
            t = -t;
        }
        if (t >= n) {
            t = 2 * (n - 1) - t;
        }
        return t;
    }

    /** The array's elements in c order, read from the host copy (one sync on device backends). */
    private static float[] hostFloats(INDArray a) {
        boolean direct = !a.isView() && a.ordering() == 'c' && a.offset() == 0;
        INDArray c = direct ? a : a.dup('c');
        try {
            float[] all = c.data().asFloat();
            return all.length == a.length() ? all : Arrays.copyOf(all, (int) a.length());
        } finally {
            if (c != a) {
                c.close();
            }
        }
    }

    private static double[] hostDoubles(INDArray a) {
        boolean direct = !a.isView() && a.ordering() == 'c' && a.offset() == 0;
        INDArray c = direct ? a : a.dup('c');
        try {
            double[] all = c.data().asDouble();
            return all.length == a.length() ? all : Arrays.copyOf(all, (int) a.length());
        } finally {
            if (c != a) {
                c.close();
            }
        }
    }

    private static void assertExact(String what, int it, float[] expected, float[] actual) {
        assertEquals(expected.length, actual.length, what + " iteration " + it + ": length");
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] != actual[i]) {
                fail(what + " iteration " + it + ": element " + i + " is " + actual[i]
                        + ", expected " + expected[i]);
            }
        }
    }

    private static void assertBitIdentical(String what, int it, float[] expected, float[] actual) {
        assertEquals(expected.length, actual.length, what + " iteration " + it + ": length");
        for (int i = 0; i < expected.length; i++) {
            if (Float.floatToRawIntBits(expected[i]) != Float.floatToRawIntBits(actual[i])) {
                fail(what + " iteration " + it + ": element " + i + " is " + actual[i]
                        + " (bits 0x" + Integer.toHexString(Float.floatToRawIntBits(actual[i]))
                        + "), first run had " + expected[i]
                        + " (bits 0x" + Integer.toHexString(Float.floatToRawIntBits(expected[i])) + ")");
            }
        }
    }
}
