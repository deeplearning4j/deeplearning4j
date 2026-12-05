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
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Functional correctness validation for the paged_attention_forward and
 * cascade_attention custom ops against straightforward double-precision
 * reference implementations. These ops previously had no functional test
 * coverage on any backend (only op-trait enumeration).
 *
 * Semantics mirrored from the helpers (CPU/CUDA implement the same contract):
 *  - paged_attention_forward: NON-causal attention of a single-position query
 *    over the first contextLen positions gathered through the page table.
 *    GQA mapping: kvHead = h * numKvHeads / numHeads (integer division).
 *    Auto scale (tArg 0 = 0): 1/sqrt(headDim).
 *  - cascade_attention: NON-causal full attention computed in chunkSize chunks
 *    merged via log-sum-exp; result must match plain softmax attention.
 */
@NativeTag
@Tag(TagNames.FULL_CI)
public class PagedCascadeAttentionValidationTest extends BaseNd4jTestWithBackends {

    private static final double TOL = 1e-4;

    @Override
    public char ordering() {
        return 'c';
    }

    // ─── paged_attention_forward ────────────────────────────────────────────

    /**
     * Decode-shaped case: batch=1 (parallelism must come from heads), GQA
     * (numKvHeads < numHeads), context spanning multiple blocks with a partial
     * last block, and a scattered (non-identity) page table.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPagedAttentionDecodeBatch1Gqa(Nd4jBackend backend) {
        int batch = 1, numHeads = 8, numKvHeads = 4, headDim = 16;
        int blockSize = 4, numBlocks = 8, maxBlocksPerSeq = 4;
        int ctxLen = 11; // 3 blocks: 4 + 4 + 3 (partial)

        Nd4j.getRandom().setSeed(42);
        INDArray query = Nd4j.rand(DataType.FLOAT, batch, 1, numHeads, headDim).subi(0.5);
        INDArray keyPool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5);
        INDArray valuePool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5);
        // Scattered physical blocks; -1 padding beyond the 3 used entries.
        INDArray pageTables = Nd4j.createFromArray(new int[][]{{5, 2, 7, -1}}).castTo(DataType.INT32);
        INDArray contextLens = Nd4j.createFromArray(new int[]{ctxLen}).castTo(DataType.INT32);

        INDArray out = execPaged(query, keyPool, valuePool, pageTables, contextLens,
                blockSize, numHeads, numKvHeads, headDim);

        assertPagedMatchesReference(query, keyPool, valuePool,
                new int[][]{{5, 2, 7, -1}}, new int[]{ctxLen},
                blockSize, numHeads, numKvHeads, headDim, out);
    }

    /** Batched case with varied context lengths (all > 0) and MHA (numKvHeads == numHeads). */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPagedAttentionBatchVariedContext(Nd4jBackend backend) {
        int batch = 3, numHeads = 4, numKvHeads = 4, headDim = 8;
        int blockSize = 4, numBlocks = 12, maxBlocksPerSeq = 3;
        int[] ctxLens = {5, 1, 8};
        int[][] pages = {{0, 3, -1}, {6, -1, -1}, {9, 4, -1}};

        Nd4j.getRandom().setSeed(1234);
        INDArray query = Nd4j.rand(DataType.FLOAT, batch, 1, numHeads, headDim).subi(0.5);
        INDArray keyPool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5);
        INDArray valuePool = Nd4j.rand(DataType.FLOAT, numBlocks, blockSize, numKvHeads, headDim).subi(0.5);
        INDArray pageTables = Nd4j.createFromArray(pages).castTo(DataType.INT32);
        INDArray contextLens = Nd4j.createFromArray(ctxLens).castTo(DataType.INT32);

        INDArray out = execPaged(query, keyPool, valuePool, pageTables, contextLens,
                blockSize, numHeads, numKvHeads, headDim);

        assertPagedMatchesReference(query, keyPool, valuePool, pages, ctxLens,
                blockSize, numHeads, numKvHeads, headDim, out);
    }

    private static INDArray execPaged(INDArray query, INDArray keyPool, INDArray valuePool,
                                      INDArray pageTables, INDArray contextLens,
                                      int blockSize, int numHeads, int numKvHeads, int headDim) {
        long batch = query.size(0);
        INDArray out = Nd4j.create(DataType.FLOAT, batch, 1, numHeads, headDim);
        DynamicCustomOp op = DynamicCustomOp.builder("paged_attention_forward")
                .addInputs(query, keyPool, valuePool, pageTables, contextLens)
                .addOutputs(out)
                .addIntegerArguments(blockSize, numHeads, numKvHeads, headDim)
                .addFloatingPointArguments(0.0) // 0 = auto scale (1/sqrt(headDim))
                .build();
        Nd4j.exec(op);
        return out;
    }

    private static void assertPagedMatchesReference(INDArray query, INDArray keyPool, INDArray valuePool,
                                                    int[][] pages, int[] ctxLens,
                                                    int blockSize, int numHeads, int numKvHeads, int headDim,
                                                    INDArray out) {
        int batch = ctxLens.length;
        double scale = 1.0 / Math.sqrt(headDim);
        double maxDiff = 0.0;

        for (int b = 0; b < batch; b++) {
            int ctxLen = ctxLens[b];
            for (int h = 0; h < numHeads; h++) {
                int kvHead = (numKvHeads > 0 && numKvHeads < numHeads) ? (h * numKvHeads / numHeads) : h;

                double[] scores = new double[ctxLen];
                double maxScore = Double.NEGATIVE_INFINITY;
                for (int pos = 0; pos < ctxLen; pos++) {
                    int physicalBlock = pages[b][pos / blockSize];
                    int off = pos % blockSize;
                    double dot = 0;
                    for (int d = 0; d < headDim; d++) {
                        dot += query.getDouble(b, 0, h, d) * keyPool.getDouble(physicalBlock, off, kvHead, d);
                    }
                    scores[pos] = dot * scale;
                    if (scores[pos] > maxScore) maxScore = scores[pos];
                }
                double sumExp = 0;
                for (int pos = 0; pos < ctxLen; pos++) {
                    scores[pos] = Math.exp(scores[pos] - maxScore);
                    sumExp += scores[pos];
                }
                for (int d = 0; d < headDim; d++) {
                    double acc = 0;
                    for (int pos = 0; pos < ctxLen; pos++) {
                        int physicalBlock = pages[b][pos / blockSize];
                        int off = pos % blockSize;
                        acc += (scores[pos] / sumExp) * valuePool.getDouble(physicalBlock, off, kvHead, d);
                    }
                    double got = out.getDouble(b, 0, h, d);
                    maxDiff = Math.max(maxDiff, Math.abs(got - acc));
                }
            }
        }
        assertTrue(maxDiff < TOL, "paged_attention_forward deviates from reference: maxAbsDiff=" + maxDiff);
    }

    // ─── cascade_attention ──────────────────────────────────────────────────

    /**
     * Chunked log-sum-exp attention must equal plain softmax attention.
     * Covers: kvLen not a multiple of chunkSize (37 = 4*8+5), kvLen smaller
     * than chunkSize (single-chunk path), and multi-query reuse of the
     * per-thread scratch buffers.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCascadeAttentionMatchesPlainReference(Nd4jBackend backend) {
        // kvLen spans multiple chunks with a partial tail
        runCascadeCase(2, 3, 4, 37, 8, 8, 7);
        // kvLen < chunkSize: single-chunk (first-chunk init path only)
        runCascadeCase(1, 2, 3, 5, 4, 16, 99);
        // kvLen an exact multiple of chunkSize
        runCascadeCase(1, 2, 2, 16, 8, 8, 1001);
    }

    private static void runCascadeCase(int batch, int heads, int queryLen, int kvLen, int headDim,
                                       int chunkSize, long seed) {
        Nd4j.getRandom().setSeed(seed);
        INDArray q = Nd4j.rand(DataType.FLOAT, batch, heads, queryLen, headDim).subi(0.5);
        INDArray k = Nd4j.rand(DataType.FLOAT, batch, heads, kvLen, headDim).subi(0.5);
        INDArray v = Nd4j.rand(DataType.FLOAT, batch, heads, kvLen, headDim).subi(0.5);
        INDArray out = Nd4j.create(DataType.FLOAT, batch, heads, queryLen, headDim);

        DynamicCustomOp op = DynamicCustomOp.builder("cascade_attention")
                .addInputs(q, k, v)
                .addOutputs(out)
                .addIntegerArguments(chunkSize)
                .build();
        Nd4j.exec(op);

        double scale = 1.0 / Math.sqrt(headDim);
        double maxDiff = 0.0;
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < heads; h++) {
                for (int qi = 0; qi < queryLen; qi++) {
                    double[] scores = new double[kvLen];
                    double maxScore = Double.NEGATIVE_INFINITY;
                    for (int ki = 0; ki < kvLen; ki++) {
                        double dot = 0;
                        for (int d = 0; d < headDim; d++) {
                            dot += q.getDouble(b, h, qi, d) * k.getDouble(b, h, ki, d);
                        }
                        scores[ki] = dot * scale;
                        if (scores[ki] > maxScore) maxScore = scores[ki];
                    }
                    double sumExp = 0;
                    for (int ki = 0; ki < kvLen; ki++) {
                        scores[ki] = Math.exp(scores[ki] - maxScore);
                        sumExp += scores[ki];
                    }
                    for (int d = 0; d < headDim; d++) {
                        double acc = 0;
                        for (int ki = 0; ki < kvLen; ki++) {
                            acc += (scores[ki] / sumExp) * v.getDouble(b, h, ki, d);
                        }
                        double got = out.getDouble(b, h, qi, d);
                        maxDiff = Math.max(maxDiff, Math.abs(got - acc));
                    }
                }
            }
        }
        assertTrue(maxDiff < TOL, "cascade_attention deviates from plain-attention reference: maxAbsDiff="
                + maxDiff + " (b=" + batch + ",h=" + heads + ",q=" + queryLen + ",kv=" + kvLen
                + ",d=" + headDim + ",chunk=" + chunkSize + ")");
    }

    /**
     * The dot products, chunk exponentials, the log-sum-exp merge and the P.V sums accumulate in float for
     * HALF / BFLOAT16 (the CUDA accumulator type), not in the storage type: a HALF running sum of 4096 equal
     * weights stops growing at 2048. A zero query gives every key the same weight (1/4096); the values are 1 on
     * the first half of the cache and 0 on the second, so the exact result is 0.5, whereas a sum that stalls at
     * 2048 divides a value sum that stalled at 2048 as well and yields 1.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCascadeAttentionNarrowTypesAccumulateInFloat(Nd4jBackend backend) {
        int heads = 2, kvLen = 4096, headDim = 8;
        for (DataType type : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            INDArray q = Nd4j.zeros(type, 1, heads, 1, headDim);
            INDArray k = Nd4j.ones(type, 1, heads, kvLen, headDim);
            INDArray v = Nd4j.zeros(type, 1, heads, kvLen, headDim);
            v.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, kvLen / 2), NDArrayIndex.all())
                    .assign(1.0);
            // one chunk holding the whole cache, and several chunks merged through the log-sum-exp
            for (int chunkSize : new int[]{kvLen, 512}) {
                INDArray out = Nd4j.create(type, 1, heads, 1, headDim);
                Nd4j.exec(DynamicCustomOp.builder("cascade_attention")
                        .addInputs(q, k, v)
                        .addOutputs(out)
                        .addIntegerArguments(chunkSize)
                        .build());
                for (int h = 0; h < heads; h++) {
                    for (int d = 0; d < headDim; d++) {
                        assertEquals(0.5, out.getDouble(0, h, 0, d), 1e-2,
                                type + ": half of the cache carries the values (chunk=" + chunkSize + ", h=" + h
                                        + ", d=" + d + ")");
                    }
                }
            }
        }
    }

    /**
     * The helpers walk key/value with the query's batch, head and headDim extents (and the key's kvLen over the
     * value): any smaller extent was read out of bounds, so it is rejected.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCascadeAttentionRejectsKeyValueOfAnotherShape(Nd4jBackend backend) {
        int batch = 2, heads = 2, queryLen = 3, kvLen = 5, headDim = 4;
        INDArray q = Nd4j.rand(DataType.FLOAT, batch, heads, queryLen, headDim);
        INDArray k = Nd4j.rand(DataType.FLOAT, batch, heads, kvLen, headDim);
        INDArray v = Nd4j.rand(DataType.FLOAT, batch, heads, kvLen, headDim);
        INDArray out = Nd4j.create(DataType.FLOAT, batch, heads, queryLen, headDim);

        // the well-formed call runs
        Nd4j.exec(cascadeOp(q, k, v, out));

        // key / value with fewer batch entries, fewer heads or a narrower head dimension than the query
        INDArray fewBatch = Nd4j.rand(DataType.FLOAT, batch - 1, heads, kvLen, headDim);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(cascadeOp(q, fewBatch, fewBatch, out)));
        INDArray fewHeads = Nd4j.rand(DataType.FLOAT, batch, heads - 1, kvLen, headDim);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(cascadeOp(q, fewHeads, fewHeads, out)));
        INDArray narrow = Nd4j.rand(DataType.FLOAT, batch, heads, kvLen, headDim - 1);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(cascadeOp(q, narrow, narrow, out)));
        // a value cache of another length than the key cache
        INDArray shortValue = Nd4j.rand(DataType.FLOAT, batch, heads, kvLen - 1, headDim);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(cascadeOp(q, k, shortValue, out)));
    }

    private static DynamicCustomOp cascadeOp(INDArray q, INDArray k, INDArray v, INDArray out) {
        return DynamicCustomOp.builder("cascade_attention")
                .addInputs(q, k, v)
                .addOutputs(out)
                .addIntegerArguments(4)
                .build();
    }

    /** Plain softmax attention over the whole cache in double: out[b,h,q,:] = softmax(q.k * scale) v. */
    private static INDArray plainAttention(INDArray q, INDArray k, INDArray v, double scale) {
        long batch = q.size(0), heads = q.size(1), queryLen = q.size(2), headDim = q.size(3), kvLen = k.size(2);
        INDArray out = Nd4j.zeros(DataType.DOUBLE, batch, heads, queryLen, headDim);
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < heads; h++) {
                for (int qi = 0; qi < queryLen; qi++) {
                    double[] scores = new double[(int) kvLen];
                    double maxScore = Double.NEGATIVE_INFINITY;
                    for (int ki = 0; ki < kvLen; ki++) {
                        double dot = 0;
                        for (int d = 0; d < headDim; d++) {
                            dot += q.getDouble(b, h, qi, d) * k.getDouble(b, h, ki, d);
                        }
                        scores[ki] = dot * scale;
                        maxScore = Math.max(maxScore, scores[ki]);
                    }
                    double sumExp = 0;
                    for (int ki = 0; ki < kvLen; ki++) {
                        scores[ki] = Math.exp(scores[ki] - maxScore);
                        sumExp += scores[ki];
                    }
                    for (int d = 0; d < headDim; d++) {
                        double acc = 0;
                        for (int ki = 0; ki < kvLen; ki++) {
                            acc += (scores[ki] / sumExp) * v.getDouble(b, h, ki, d);
                        }
                        out.putScalar(new long[]{b, h, qi, d}, acc);
                    }
                }
            }
        }
        return out;
    }

    /**
     * An empty KV cache (kvLen == 0) attends to nothing, so the FULLY_WRITING output is written as zero rows:
     * into a caller-provided output holding a sentinel (a fresh allocation is zero filled and would hide an
     * unwritten output) and into a framework-allocated output, in every floating type. The op declares
     * EMPTY_EXECUTE so the framework never skips it for the empty key/value.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCascadeAttentionWithAnEmptyKvCacheWritesZeroRows(Nd4jBackend backend) {
        int batch = 2, heads = 3, queryLen = 4, headDim = 8;
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
            INDArray q = Nd4j.rand(DataType.FLOAT, batch, heads, queryLen, headDim).subi(0.5).castTo(type);
            INDArray k = Nd4j.create(type, batch, heads, 0, headDim);
            INDArray v = Nd4j.create(type, batch, heads, 0, headDim);
            assertTrue(k.isEmpty() && v.isEmpty(), "key and value are empty arrays of kvLen == 0");

            INDArray sentinel = Nd4j.valueArrayOf(new long[]{batch, heads, queryLen, headDim}, 7.0, type);
            Nd4j.exec(cascadeOp(q, k, v, sentinel));
            assertEquals(0.0, sentinel.castTo(DataType.DOUBLE).amaxNumber().doubleValue(), 0.0,
                    type + ": every row of a caller-provided output is written as zero");

            INDArray[] allocated = Nd4j.exec(DynamicCustomOp.builder("cascade_attention")
                    .addInputs(q, k, v)
                    .addIntegerArguments(4)
                    .build());
            assertEquals(1, allocated.length, type + ": one output");
            assertArrayEquals(new long[]{batch, heads, queryLen, headDim}, allocated[0].shape(),
                    type + ": the output takes the query's shape");
            assertEquals(0.0, allocated[0].castTo(DataType.DOUBLE).amaxNumber().doubleValue(), 0.0,
                    type + ": every row of a framework-allocated output is zero");
        }
    }

    /** An empty query (a zero queryLen) has an empty output: the op runs and writes nothing. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCascadeAttentionWithAnEmptyQueryHasAnEmptyOutput(Nd4jBackend backend) {
        int batch = 2, heads = 2, kvLen = 5, headDim = 4;
        INDArray q = Nd4j.create(DataType.FLOAT, batch, heads, 0, headDim);
        INDArray k = Nd4j.rand(DataType.FLOAT, batch, heads, kvLen, headDim);
        INDArray v = Nd4j.rand(DataType.FLOAT, batch, heads, kvLen, headDim);
        assertTrue(q.isEmpty(), "the query is an empty array of queryLen == 0");
        INDArray[] result = Nd4j.exec(DynamicCustomOp.builder("cascade_attention")
                .addInputs(q, k, v)
                .addIntegerArguments(4)
                .build());
        assertEquals(1, result.length, "one output");
        assertTrue(result[0].isEmpty(), "the output of an empty query is empty");
        assertArrayEquals(new long[]{batch, heads, 0, headDim}, result[0].shape(), "the output takes the query's shape");
    }

    /**
     * scale (tArg 0): absent or an explicit 0 means 1/sqrt(headDim), as two_way_cross_attention and the sibling
     * attention ops read it; any other value is used as given. An explicit 0 used to be taken literally (every
     * score 0, a uniform softmax).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCascadeAttentionExplicitZeroScaleMeansAuto(Nd4jBackend backend) {
        int batch = 1, heads = 2, queryLen = 3, kvLen = 9, headDim = 8;
        Nd4j.getRandom().setSeed(2468);
        // scores large enough that the scale matters: a uniform softmax is far from the scaled one
        INDArray q = Nd4j.rand(DataType.DOUBLE, batch, heads, queryLen, headDim).subi(0.5).muli(6.0);
        INDArray k = Nd4j.rand(DataType.DOUBLE, batch, heads, kvLen, headDim).subi(0.5).muli(6.0);
        INDArray v = Nd4j.rand(DataType.DOUBLE, batch, heads, kvLen, headDim);

        INDArray auto = plainAttention(q, k, v, 1.0 / Math.sqrt(headDim));
        INDArray absent = cascadeWithScale(q, k, v, null);
        INDArray explicitZero = cascadeWithScale(q, k, v, 0.0);
        INDArray explicitHalf = cascadeWithScale(q, k, v, 0.5);

        assertTrue(auto.equalsWithEps(absent, 1e-9), "an absent scale is 1/sqrt(headDim)");
        assertTrue(explicitZero.equalsWithEps(absent, 1e-12), "an explicit scale of 0 is the same auto scale");
        assertTrue(explicitZero.equalsWithEps(auto, 1e-9), "an explicit scale of 0 matches the 1/sqrt(headDim) reference");
        assertTrue(plainAttention(q, k, v, 0.5).equalsWithEps(explicitHalf, 1e-9), "a non-zero scale is used as given");
        assertTrue(!explicitHalf.equalsWithEps(explicitZero, 1e-6), "the auto scale and a scale of 0.5 differ");
    }

    private static INDArray cascadeWithScale(INDArray q, INDArray k, INDArray v, Double scale) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("cascade_attention")
                .addInputs(q, k, v)
                .addIntegerArguments(4);
        if (scale != null) {
            builder.addFloatingPointArguments(scale);
        }
        return Nd4j.exec(builder.build())[0];
    }
}
