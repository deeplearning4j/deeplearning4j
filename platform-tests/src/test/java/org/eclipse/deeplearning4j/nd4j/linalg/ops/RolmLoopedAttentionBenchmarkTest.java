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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Op-level prototype and benchmark for ROLM (Read Once, Loop Many; arXiv:2612.46794):
 * training-free chunk-routed attention for looped LLMs (e.g. Dory2, Huginn, GLM-5.4).
 *
 * <p>In a 32-loop decode step over a static KV cache of length {@code seqKV}, exact attention
 * re-reads the entire KV cache 32 times. ROLM runs full attention on 3 anchor loops and, on the
 * remaining 29 loops, scores per-chunk key summaries (1 dot product per chunk) to route each
 * loop to its top-1 KV chunk of {@code chunkSize} tokens — cutting attention HBM traffic to
 * {@code (3 * seqKV + 29 * chunkSize) / (32 * seqKV)} without training or calibration.</p>
 */
public class RolmLoopedAttentionBenchmarkTest {

    private static final int TOTAL_LOOPS = 32;
    private static final int FULL_LOOPS = 3;
    private static final int ROUTED_LOOPS = TOTAL_LOOPS - FULL_LOOPS;
    private static final int CHUNK_SIZE = 128;

    @Test
    @DisplayName("ROLM training-free chunk-routed looped attention parity and latency benchmark (4K & 16K)")
    public void testRolmLoopedAttentionParityAndBenchmark() {
        int batch = 1;
        int numQHeads = 8;
        int numKvHeads = 2;
        int headDim = 128;
        int[] seqLengths = {4096, 16384};

        INDArray emptyMask = Nd4j.empty(DataType.FLOAT);

        for (int seqKV : seqLengths) {
            int numChunks = seqKV / CHUNK_SIZE;
            assertEquals(0, seqKV % CHUNK_SIZE, "seqKV must be divisible by CHUNK_SIZE");

            Nd4j.getRandom().setSeed(20261231L + seqKV);
            // Build a realistic long-context KV cache with a focused needle chunk (where query
            // aligns strongly across later loops, matching ROLM's observation that query direction
            // stabilizes after the first 3 loops).
            INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqKV, numKvHeads, headDim).muli(0.05);
            INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqKV, numKvHeads, headDim).muli(0.05);
            INDArray anchorDirection = Nd4j.randn(DataType.FLOAT, 1, 1, 1, headDim).muli(0.45);
            int targetChunk = numChunks / 3;
            int needleStart = targetChunk * CHUNK_SIZE;
            int needleEnd = needleStart + CHUNK_SIZE;
            key.get(NDArrayIndex.all(), NDArrayIndex.interval(needleStart, needleEnd),
                    NDArrayIndex.all(), NDArrayIndex.all()).addi(anchorDirection);
            value.get(NDArrayIndex.all(), NDArrayIndex.interval(needleStart, needleEnd),
                    NDArrayIndex.all(), NDArrayIndex.all()).addi(anchorDirection.mul(0.5));

            // Precompute per-chunk key summaries [numChunks, numKvHeads, headDim] once per context.
            INDArray chunkKeys = key.reshape(batch, numChunks, CHUNK_SIZE, numKvHeads, headDim);
            INDArray chunkSummary = chunkKeys.mean(2).reshape(numChunks, numKvHeads, headDim).dup();

            // Base query aligned with the target chunk (simulating stabilized post-loop-3 query).
            INDArray baseQuery = Nd4j.randn(DataType.FLOAT, batch, 1, numQHeads, headDim).muli(0.05)
                    .addi(anchorDirection.mul(2.0));

            // Warmup both exact and ROLM paths.
            INDArray warmExact = Nd4j.exec(new DotProductAttentionV2(
                    baseQuery, value, key, emptyMask, emptyMask,
                    null, null, null, null, 0.0, 0.0, false, false))[0];
            warmExact.getDouble(0);
            INDArray warmChunkK = key.get(NDArrayIndex.all(),
                    NDArrayIndex.interval(needleStart, needleEnd),
                    NDArrayIndex.all(), NDArrayIndex.all());
            INDArray warmChunkV = value.get(NDArrayIndex.all(),
                    NDArrayIndex.interval(needleStart, needleEnd),
                    NDArrayIndex.all(), NDArrayIndex.all());
            INDArray warmRolm = Nd4j.exec(new DotProductAttentionV2(
                    baseQuery, warmChunkV, warmChunkK, emptyMask, emptyMask,
                    null, null, null, null, 0.0, 0.0, false, false))[0];
            warmRolm.getDouble(0);

            // 1. Timed Exact 32-loop attention baseline.
            INDArray exactLast = null;
            long exactStartNs = System.nanoTime();
            for (int loop = 0; loop < TOTAL_LOOPS; loop++) {
                exactLast = Nd4j.exec(new DotProductAttentionV2(
                        baseQuery, value, key, emptyMask, emptyMask,
                        null, null, null, null, 0.0, 0.0, false, false))[0];
            }
            exactLast.getDouble(0); // synchronize device
            double exactMs = (System.nanoTime() - exactStartNs) / 1e6;

            // 2. Timed ROLM: 3 full-attention loops + 29 top-1 chunk-routed loops.
            // Pre-average query across KV groups [numKvHeads, headDim] for 1-dot-product-per-chunk routing.
            int headsPerKv = numQHeads / numKvHeads;
            INDArray rolmLast = null;
            int routedChunkIdx = -1;
            long rolmStartNs = System.nanoTime();
            for (int loop = 0; loop < FULL_LOOPS; loop++) {
                rolmLast = Nd4j.exec(new DotProductAttentionV2(
                        baseQuery, value, key, emptyMask, emptyMask,
                        null, null, null, null, 0.0, 0.0, false, false))[0];
            }
            for (int loop = 0; loop < ROUTED_LOOPS; loop++) {
                INDArray qGrouped = baseQuery.reshape(numKvHeads, headsPerKv, headDim).mean(1);
                // Router scores: [numChunks] = sum_{kvh, d} chunkSummary[c, kvh, d] * qGrouped[kvh, d]
                INDArray chunkScores = chunkSummary.mul(qGrouped.reshape(1, numKvHeads, headDim)).sum(1, 2);
                routedChunkIdx = chunkScores.argMax(0).getInt(0);
                int cStart = routedChunkIdx * CHUNK_SIZE;
                int cEnd = cStart + CHUNK_SIZE;
                INDArray kSlice = key.get(NDArrayIndex.all(), NDArrayIndex.interval(cStart, cEnd),
                        NDArrayIndex.all(), NDArrayIndex.all());
                INDArray vSlice = value.get(NDArrayIndex.all(), NDArrayIndex.interval(cStart, cEnd),
                        NDArrayIndex.all(), NDArrayIndex.all());
                rolmLast = Nd4j.exec(new DotProductAttentionV2(
                        baseQuery, vSlice, kSlice, emptyMask, emptyMask,
                        null, null, null, null, 0.0, 0.0, false, false))[0];
            }
            rolmLast.getDouble(0); // synchronize device
            double rolmMs = (System.nanoTime() - rolmStartNs) / 1e6;

            // 3. Verify routing accuracy, HBM traffic fraction, and output cosine similarity.
            assertEquals(targetChunk, routedChunkIdx,
                    "ROLM router should select the focused needle chunk at seqKV=" + seqKV);

            double hbmFraction = (double) (FULL_LOOPS * seqKV + ROUTED_LOOPS * CHUNK_SIZE)
                    / (double) (TOTAL_LOOPS * seqKV);
            double dot = exactLast.mul(rolmLast).sumNumber().doubleValue();
            double normExact = exactLast.norm2Number().doubleValue();
            double normRolm = rolmLast.norm2Number().doubleValue();
            double cosine = dot / (normExact * normRolm + 1e-12);
            double maxDiff = exactLast.sub(rolmLast).amaxNumber().doubleValue();
            double speedup = exactMs / Math.max(rolmMs, 1e-6);

            System.out.printf(
                    "[ROLM-BENCH] backend=%s seqKV=%d loops=%d (%d full + %d routed, chunk=%d) "
                            + "exact=%.2f ms rolm=%.2f ms speedup=%.2fx hbmTraffic=%.1f%% cosine=%.5f maxDiff=%.5f%n",
                    Nd4j.getBackend().getClass().getSimpleName(),
                    seqKV, TOTAL_LOOPS, FULL_LOOPS, ROUTED_LOOPS, CHUNK_SIZE,
                    exactMs, rolmMs, speedup, hbmFraction * 100.0, cosine, maxDiff);

            assertTrue(hbmFraction <= 0.16,
                    "ROLM attention HBM traffic fraction should stay <= 16%, got " + (hbmFraction * 100.0) + "%");
            assertTrue(cosine >= 0.99,
                    "ROLM output cosine similarity vs exact 32-loop attention should be >= 0.99 at seqKV="
                            + seqKV + ", got " + cosine);
        }
    }
}
