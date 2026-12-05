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

package org.eclipse.deeplearning4j.nd4j.linalg.custom;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PagedKvAppend;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Edge contract of {@code paged_attention_forward} / {@code paged_kv_append} shared by the CPU
 * helper and the CUDA reference:
 * <ul>
 *   <li>an empty context (length &lt;= 0) writes a ZERO output row - never leaves it stale;</li>
 *   <li>a context length beyond what the page table addresses ({@code maxBlocksPerSeq *
 *       blockSize}) is clamped to it;</li>
 *   <li>a context whose fp32 scores exceed every device's per-block shared memory (65536
 *       positions = 256 KiB) is computed in full through the stream-ordered global scratch
 *       (formerly the launch was sized to a fixed 48 KiB and the context truncated);</li>
 *   <li>append skips negative positions instead of writing block 0 at a negative offset;</li>
 *   <li>a page-table entry at or past the pool's block count addresses no block: attention masks the
 *       position out and skips it in P.V (a row with no mapped position is zero, never NaN, in every
 *       floating type), and append skips it;</li>
 *   <li>the scores, the softmax sum and the P.V sum accumulate in float for HALF / BFLOAT16;</li>
 *   <li>pools, metadata and the query must have the extents the integer arguments promise;</li>
 *   <li>append writes the updated key pool into an output that is not the key pool itself.</li>
 * </ul>
 * All launches run on the op's own launch context (the helpers resolve a missing context to
 * the default one; the no-stream synchronize path no longer exists).
 */
@NativeTag
@Tag(TagNames.FULL_CI)
public class PagedAttentionContractTest extends BaseNd4jTestWithBackends {

    private static final double TOL = 1e-4;

    @Override
    public char ordering() {
        return 'c';
    }

    private static void execPaged(INDArray query, INDArray keyPool, INDArray valuePool,
                                  INDArray pageTables, INDArray contextLens, INDArray out,
                                  int blockSize, int numHeads, int numKvHeads, int headDim) {
        DynamicCustomOp op = DynamicCustomOp.builder("paged_attention_forward")
                .addInputs(query, keyPool, valuePool, pageTables, contextLens)
                .addOutputs(out)
                .addIntegerArguments(blockSize, numHeads, numKvHeads, headDim)
                .addFloatingPointArguments(0.0)
                .build();
        Nd4j.exec(op);
    }

    /**
     * Double-precision reference for batch row {@code b} over its first {@code ctxLen}
     * positions, from bulk host copies (row-major [numBlocks, blockSize, numKvHeads, headDim]).
     */
    private static double[][] reference(float[] q, float[] keys, float[] values, int[] pages,
                                        int ctxLen, int b, int blockSize, int numHeads,
                                        int numKvHeads, int headDim) {
        double scale = 1.0 / Math.sqrt(headDim);
        double[][] out = new double[numHeads][headDim];
        for (int h = 0; h < numHeads; h++) {
            int kvHead = numKvHeads < numHeads ? h * numKvHeads / numHeads : h;
            double[] scores = new double[ctxLen];
            double max = Double.NEGATIVE_INFINITY;
            for (int pos = 0; pos < ctxLen; pos++) {
                long base = ((long) pages[pos / blockSize] * blockSize + pos % blockSize) * numKvHeads * headDim
                        + (long) kvHead * headDim;
                double dot = 0;
                for (int d = 0; d < headDim; d++) {
                    dot += q[(b * numHeads + h) * headDim + d] * (double) keys[(int) (base + d)];
                }
                scores[pos] = dot * scale;
                max = Math.max(max, scores[pos]);
            }
            double sum = 0;
            for (int pos = 0; pos < ctxLen; pos++) {
                scores[pos] = Math.exp(scores[pos] - max);
                sum += scores[pos];
            }
            for (int pos = 0; pos < ctxLen; pos++) {
                long base = ((long) pages[pos / blockSize] * blockSize + pos % blockSize) * numKvHeads * headDim
                        + (long) kvHead * headDim;
                for (int d = 0; d < headDim; d++) {
                    out[h][d] += scores[pos] / sum * values[(int) (base + d)];
                }
            }
        }
        return out;
    }

    private static double maxDiff(INDArray out, int b, double[][] expected) {
        double worst = 0;
        for (int h = 0; h < expected.length; h++) {
            for (int d = 0; d < expected[h].length; d++) {
                worst = Math.max(worst, Math.abs(out.getDouble(b, 0, h, d) - expected[h][d]));
            }
        }
        return worst;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyContextWritesZeroOutput(Nd4jBackend backend) {
        int numHeads = 2, numKvHeads = 1, headDim = 8, blockSize = 4, numBlocks = 4;
        int[][] pages = {{0, 1}, {2, 3}, {1, -1}};
        int[] ctxLens = {0, 6, -3};

        Nd4j.getRandom().setSeed(7);
        INDArray query = Nd4j.rand(DataType.FLOAT, 3, 1, numHeads, headDim).subi(0.5);
        INDArray keyPool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5);
        INDArray valuePool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5);
        // Pre-filled with garbage: an empty context must overwrite it with zeros.
        INDArray out = Nd4j.create(DataType.FLOAT, 3, 1, numHeads, headDim).assign(7.0);

        execPaged(query, keyPool, valuePool, Nd4j.createFromArray(pages), Nd4j.createFromArray(ctxLens), out,
                blockSize, numHeads, numKvHeads, headDim);

        for (int b : new int[]{0, 2}) {
            for (int h = 0; h < numHeads; h++) {
                for (int d = 0; d < headDim; d++) {
                    assertEquals(0.0, out.getDouble(b, 0, h, d), 0.0,
                            "empty context row b=" + b + " must be zero");
                }
            }
        }
        double[][] expected = reference(query.dup().data().asFloat(), keyPool.dup().data().asFloat(),
                valuePool.dup().data().asFloat(), pages[1], 6, 1, blockSize, numHeads, numKvHeads, headDim);
        double diff = maxDiff(out, 1, expected);
        assertTrue(diff < TOL, "non-empty row deviates: " + diff);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testContextBeyondPageTableIsClamped(Nd4jBackend backend) {
        int numHeads = 4, numKvHeads = 2, headDim = 8, blockSize = 4, numBlocks = 6, maxBlocksPerSeq = 3;
        int[][] pages = {{4, 0, 2}};
        int addressable = maxBlocksPerSeq * blockSize;

        Nd4j.getRandom().setSeed(99);
        INDArray query = Nd4j.rand(DataType.FLOAT, 1, 1, numHeads, headDim).subi(0.5);
        INDArray keyPool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5);
        INDArray valuePool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5);
        INDArray out = Nd4j.create(DataType.FLOAT, 1, 1, numHeads, headDim);

        // Context length far past the 12 positions the table addresses.
        execPaged(query, keyPool, valuePool, Nd4j.createFromArray(pages),
                Nd4j.createFromArray(new int[]{addressable + 1000}), out,
                blockSize, numHeads, numKvHeads, headDim);

        double[][] expected = reference(query.dup().data().asFloat(), keyPool.dup().data().asFloat(),
                valuePool.dup().data().asFloat(), pages[0], addressable, 0, blockSize, numHeads, numKvHeads, headDim);
        double diff = maxDiff(out, 0, expected);
        assertTrue(diff < TOL, "clamped context deviates from the full-table reference: " + diff);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testContextLargerThanSharedMemory(Nd4jBackend backend) {
        // 65536 fp32 scores = 256 KiB per (batch, head): beyond every device's opt-in shared
        // memory per block, so the scores must go through the global scratch - in full.
        int numHeads = 2, numKvHeads = 1, headDim = 8, blockSize = 128, maxBlocksPerSeq = 512;
        int numBlocks = maxBlocksPerSeq;
        int ctxLen = blockSize * maxBlocksPerSeq;
        int[] table = new int[maxBlocksPerSeq];
        for (int i = 0; i < table.length; i++) {
            table[i] = (i * 37) % numBlocks; // scattered permutation (37 is coprime to 512)
        }

        Nd4j.getRandom().setSeed(4242);
        INDArray query = Nd4j.rand(DataType.FLOAT, 1, 1, numHeads, headDim).subi(0.5).muli(4.0);
        INDArray keyPool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5);
        INDArray valuePool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5);
        INDArray out = Nd4j.create(DataType.FLOAT, 1, 1, numHeads, headDim);

        execPaged(query, keyPool, valuePool, Nd4j.createFromArray(new int[][]{table}),
                Nd4j.createFromArray(new int[]{ctxLen}), out, blockSize, numHeads, numKvHeads, headDim);

        double[][] expected = reference(query.dup().data().asFloat(), keyPool.dup().data().asFloat(),
                valuePool.dup().data().asFloat(), table, ctxLen, 0, blockSize, numHeads, numKvHeads, headDim);
        double diff = maxDiff(out, 0, expected);
        assertTrue(diff < TOL, "65536-position context deviates from the reference: " + diff);

        // The last positions matter: a context truncated to what fits in shared memory would
        // miss them. Make the final position dominate and re-check.
        INDArray lastKey = keyPool.get(NDArrayIndex.point(table[maxBlocksPerSeq - 1]),
                NDArrayIndex.point(blockSize - 1), NDArrayIndex.point(0), NDArrayIndex.all());
        lastKey.assign(query.get(NDArrayIndex.point(0), NDArrayIndex.point(0), NDArrayIndex.point(0),
                NDArrayIndex.all()).mul(50.0));
        execPaged(query, keyPool, valuePool, Nd4j.createFromArray(new int[][]{table}),
                Nd4j.createFromArray(new int[]{ctxLen}), out, blockSize, numHeads, numKvHeads, headDim);
        expected = reference(query.dup().data().asFloat(), keyPool.dup().data().asFloat(),
                valuePool.dup().data().asFloat(), table, ctxLen, 0, blockSize, numHeads, numKvHeads, headDim);
        diff = maxDiff(out, 0, expected);
        assertTrue(diff < TOL, "dominant final position missed: " + diff);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAppendSkipsNegativePositions(Nd4jBackend backend) {
        int numKvHeads = 1, headDim = 4, blockSize = 4, numBlocks = 2;
        INDArray keyPool = Nd4j.zeros(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim);
        INDArray valuePool = Nd4j.zeros(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim);
        // Three new tokens starting at position -2: tokens 0 and 1 (positions -2, -1) address no
        // slot; token 2 lands at position 0.
        INDArray newKeys = Nd4j.create(DataType.FLOAT, 1, 3, numKvHeads, headDim);
        INDArray newValues = Nd4j.create(DataType.FLOAT, 1, 3, numKvHeads, headDim);
        for (int t = 0; t < 3; t++) {
            newKeys.get(NDArrayIndex.point(0), NDArrayIndex.point(t), NDArrayIndex.all(), NDArrayIndex.all())
                    .assign(t + 1);
            newValues.get(NDArrayIndex.point(0), NDArrayIndex.point(t), NDArrayIndex.all(), NDArrayIndex.all())
                    .assign(-(t + 1));
        }
        Nd4j.exec(new PagedKvAppend(keyPool, valuePool, newKeys, newValues,
                Nd4j.createFromArray(new int[][]{{1, 0}}), Nd4j.createFromArray(new int[]{-2}), blockSize));

        for (int block = 0; block < numBlocks; block++) {
            for (int slot = 0; slot < blockSize; slot++) {
                boolean written = block == 1 && slot == 0;
                for (int d = 0; d < headDim; d++) {
                    assertEquals(written ? 3.0 : 0.0, keyPool.getDouble(block, slot, 0, d), 0.0,
                            "key block=" + block + " slot=" + slot);
                    assertEquals(written ? -3.0 : 0.0, valuePool.getDouble(block, slot, 0, d), 0.0,
                            "value block=" + block + " slot=" + slot);
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPageTableEntryPastThePoolIsAnUnmappedPosition(Nd4jBackend backend) {
        int numHeads = 2, numKvHeads = 1, headDim = 8, blockSize = 4, numBlocks = 4;
        // Logical block 1 (positions 4..7) is mapped to block 99 of a 4-block pool: it addresses no block.
        int[][] pages = {{2, 99, 1}};
        int[] mappedOnly = {2, 1};

        Nd4j.getRandom().setSeed(31);
        INDArray query = Nd4j.rand(DataType.FLOAT, 1, 1, numHeads, headDim).subi(0.5);
        INDArray keyPool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5);
        INDArray valuePool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5);
        INDArray out = Nd4j.create(DataType.FLOAT, 1, 1, numHeads, headDim);

        execPaged(query, keyPool, valuePool, Nd4j.createFromArray(pages), Nd4j.createFromArray(new int[]{12}), out,
                blockSize, numHeads, numKvHeads, headDim);

        // The unmapped positions weigh nothing: the row is the softmax over the eight mapped ones alone.
        double[][] expected = reference(query.dup().data().asFloat(), keyPool.dup().data().asFloat(),
                valuePool.dup().data().asFloat(), mappedOnly, 8, 0, blockSize, numHeads, numKvHeads, headDim);
        double diff = maxDiff(out, 0, expected);
        assertTrue(diff < TOL, "unmapped positions leaked into the softmax or P.V: " + diff);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRowWithNoMappedPositionIsZeroInEveryFloatingType(Nd4jBackend backend) {
        int numHeads = 2, numKvHeads = 2, headDim = 8, blockSize = 4, numBlocks = 3;
        // Row 0 maps no position to a block (padding and an index past the pool); row 1 is an ordinary row.
        int[][] pages = {{-1, 99}, {0, 1}};
        int[] ctxLens = {8, 8};
        for (DataType type : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            Nd4j.getRandom().setSeed(47);
            INDArray query = Nd4j.rand(DataType.FLOAT, 2, 1, numHeads, headDim).subi(0.5).castTo(type);
            INDArray keyPool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5)
                    .castTo(type);
            INDArray valuePool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5)
                    .castTo(type);
            // Pre-filled with garbage: the row must be overwritten with zeros.
            INDArray out = Nd4j.create(type, 2, 1, numHeads, headDim).assign(7.0);

            execPaged(query, keyPool, valuePool, Nd4j.createFromArray(pages), Nd4j.createFromArray(ctxLens), out,
                    blockSize, numHeads, numKvHeads, headDim);

            for (int h = 0; h < numHeads; h++) {
                for (int d = 0; d < headDim; d++) {
                    // (-inf) - (-inf) used to turn the masked scores of a narrow type into NaN.
                    assertEquals(0.0, out.getDouble(0, 0, h, d), 0.0,
                            type + ": a row with no mapped position must be zero (h=" + h + ", d=" + d + ")");
                    double mapped = out.getDouble(1, 0, h, d);
                    assertTrue(!Double.isNaN(mapped) && Math.abs(mapped) <= 0.5,
                            type + ": the mapped row must stay a finite convex combination of the values: " + mapped);
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNarrowTypesAccumulateInFloat(Nd4jBackend backend) {
        int numHeads = 2, numKvHeads = 1, headDim = 8, blockSize = 64, numBlocks = 64, ctxLen = 4096;
        int[] table = new int[numBlocks];
        for (int i = 0; i < numBlocks; i++) {
            table[i] = i;
        }
        for (DataType type : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            // Zero query: every score is 0, so each of the 4096 positions weighs 1/4096. The values are 1 on the
            // first half of the context and 0 on the second, so the exact result is 0.5. A running sum in the
            // storage type stops growing at 2048 (HALF) or 256 (BFLOAT16): the softmax sum and the P.V sum then
            // agree, and the row comes out as 1.
            INDArray query = Nd4j.zeros(type, 1, 1, numHeads, headDim);
            INDArray keyPool = Nd4j.ones(type, numBlocks, blockSize, numKvHeads, headDim);
            INDArray valuePool = Nd4j.zeros(type, numBlocks, blockSize, numKvHeads, headDim);
            valuePool.get(NDArrayIndex.interval(0, numBlocks / 2), NDArrayIndex.all(), NDArrayIndex.all(),
                    NDArrayIndex.all()).assign(1.0);
            INDArray out = Nd4j.create(type, 1, 1, numHeads, headDim);

            execPaged(query, keyPool, valuePool, Nd4j.createFromArray(new int[][]{table}),
                    Nd4j.createFromArray(new int[]{ctxLen}), out, blockSize, numHeads, numKvHeads, headDim);

            for (int h = 0; h < numHeads; h++) {
                for (int d = 0; d < headDim; d++) {
                    assertEquals(0.5, out.getDouble(0, 0, h, d), 1e-2,
                            type + ": the weighted sum of a 4096-position context (h=" + h + ", d=" + d + ")");
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAttentionRejectsOperandsOfExtentsTheArgumentsDoNotPromise(Nd4jBackend backend) {
        int numHeads = 2, numKvHeads = 1, headDim = 8, blockSize = 4, numBlocks = 4;
        INDArray query = Nd4j.rand(DataType.FLOAT, 2, 1, numHeads, headDim);
        INDArray keyPool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim);
        INDArray valuePool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim);
        INDArray pages = Nd4j.createFromArray(new int[][]{{0, 1}, {2, 3}});
        INDArray ctxLens = Nd4j.createFromArray(new int[]{6, 6});
        INDArray out = Nd4j.create(DataType.FLOAT, 2, 1, numHeads, headDim);

        // pools whose block extent is not the blockSize argument
        INDArray wideKeys = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize * 2, numKvHeads, headDim);
        INDArray wideValues = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize * 2, numKvHeads, headDim);
        assertThrows(RuntimeException.class, () -> execPaged(query, wideKeys, wideValues, pages, ctxLens, out,
                blockSize, numHeads, numKvHeads, headDim));
        // pools with more KV heads than the numKvHeads argument
        INDArray manyHeadKeys = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads * 2, headDim);
        INDArray manyHeadValues = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads * 2, headDim);
        assertThrows(RuntimeException.class, () -> execPaged(query, manyHeadKeys, manyHeadValues, pages, ctxLens,
                out, blockSize, numHeads, numKvHeads, headDim));
        // a value pool of another shape than the key pool
        INDArray shortValues = Nd4j.rand(DataType.FLOAT, numBlocks - 1, blockSize, numKvHeads, headDim);
        assertThrows(RuntimeException.class, () -> execPaged(query, keyPool, shortValues, pages, ctxLens, out,
                blockSize, numHeads, numKvHeads, headDim));
        // a query of more than one position per sequence
        INDArray twoPositions = Nd4j.rand(DataType.FLOAT, 2, 2, numHeads, headDim);
        INDArray twoPositionsOut = Nd4j.create(DataType.FLOAT, 2, 2, numHeads, headDim);
        assertThrows(RuntimeException.class, () -> execPaged(twoPositions, keyPool, valuePool, pages, ctxLens,
                twoPositionsOut, blockSize, numHeads, numKvHeads, headDim));
        // page table / context lengths with fewer rows than the batch
        INDArray onePageRow = Nd4j.createFromArray(new int[][]{{0, 1}});
        assertThrows(RuntimeException.class, () -> execPaged(query, keyPool, valuePool, onePageRow, ctxLens, out,
                blockSize, numHeads, numKvHeads, headDim));
        INDArray oneContextLen = Nd4j.createFromArray(new int[]{6});
        assertThrows(RuntimeException.class, () -> execPaged(query, keyPool, valuePool, pages, oneContextLen, out,
                blockSize, numHeads, numKvHeads, headDim));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAppendWritesTheUpdatedKeyPoolIntoASeparateOutput(Nd4jBackend backend) {
        int numKvHeads = 2, headDim = 4, blockSize = 4, numBlocks = 5, newLen = 2;
        // Sequence 0 appends at positions 3 and 4 (block 3 slot 3, then block 1 slot 0); sequence 1 at positions 4
        // and 5 (block 0 slots 0 and 1); the last logical block of each table is unmapped.
        int[][] pages = {{3, 1, -1}, {4, 0, -1}};
        int[] ctxLens = {3, 4};

        Nd4j.getRandom().setSeed(23);
        INDArray keyPool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim);
        INDArray valuePool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim);
        INDArray newKeys = Nd4j.rand(DataType.FLOAT, 2, newLen, numKvHeads, headDim).addi(2.0);
        INDArray newValues = Nd4j.rand(DataType.FLOAT, 2, newLen, numKvHeads, headDim).subi(2.0);

        INDArray expectedKeys = keyPool.dup();
        INDArray expectedValues = valuePool.dup();
        for (int b = 0; b < 2; b++) {
            for (int t = 0; t < newLen; t++) {
                int pos = ctxLens[b] + t;
                int physical = pages[b][pos / blockSize];
                int slot = pos % blockSize;
                for (int h = 0; h < numKvHeads; h++) {
                    for (int d = 0; d < headDim; d++) {
                        expectedKeys.putScalar(new long[]{physical, slot, h, d}, newKeys.getDouble(b, t, h, d));
                        expectedValues.putScalar(new long[]{physical, slot, h, d}, newValues.getDouble(b, t, h, d));
                    }
                }
            }
        }

        // An output that is neither input 0 nor a view of it, holding garbage: nothing pre-fills it.
        INDArray out = Nd4j.create(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).assign(-9.0);
        Nd4j.exec(DynamicCustomOp.builder("paged_kv_append")
                .addInputs(keyPool, valuePool, newKeys, newValues, Nd4j.createFromArray(pages),
                        Nd4j.createFromArray(ctxLens))
                .addOutputs(out)
                .addIntegerArguments(blockSize)
                .build());

        assertEquals(expectedKeys, out, "output 0 must be the key pool with the new keys appended");
        assertEquals(expectedValues, valuePool, "the value pool is written in place");
    }
}
