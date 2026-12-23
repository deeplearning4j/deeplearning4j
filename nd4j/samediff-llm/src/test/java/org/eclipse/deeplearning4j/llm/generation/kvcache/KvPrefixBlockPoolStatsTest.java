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

package org.eclipse.deeplearning4j.llm.generation.kvcache;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies the observability counters that feed the serving /api/llm/status
 * {@code prefixCacheStats} snapshot: lookups, hits, hit rate, restored tokens,
 * stored tokens, and the immutable stats map shape.
 */
class KvPrefixBlockPoolStatsTest {

    private static final int BLOCK_SIZE = 4;
    private static final int KV_H = 2;
    private static final int HEAD_DIM = 3;
    private static final int NUM_LAYERS = 2;   // one key layer + one value layer

    @Test
    void freshPoolReportsZeroedCounters() {
        try (KvPrefixBlockPool pool = new KvPrefixBlockPool(BLOCK_SIZE, 0, 64, 16)) {
            assertEquals(0, pool.getTotalLookups());
            assertEquals(0, pool.getTotalHits());
            assertEquals(0.0d, pool.getHitRate());
            assertEquals(0, pool.getTotalHitTokens());
            assertEquals(0, pool.getTotalStoredTokens());
            assertEquals(0, pool.getResidentBlockCount());
        }
    }

    @Test
    void statsMapExposesAllMonitoringFields() {
        try (KvPrefixBlockPool pool = new KvPrefixBlockPool(BLOCK_SIZE, 0, 64, 16)) {
            Map<String, Object> stats = pool.toStatsMap();
            assertNotNull(stats);
            assertEquals(BLOCK_SIZE, stats.get("blockSize"));
            assertEquals(0L, stats.get("maxByteBudget"));
            assertEquals(0, stats.get("residentBlocks"));
            assertEquals(0L, stats.get("currentBytes"));
            assertEquals(0L, stats.get("totalLookups"));
            assertEquals(0L, stats.get("totalHits"));
            assertEquals(0.0d, stats.get("hitRate"));
            assertEquals(0L, stats.get("totalHitTokens"));
            assertEquals(0L, stats.get("totalStoredTokens"));
        }
    }

    @Test
    void storeThenLookupCountsHitAndTokens() {
        try (KvPrefixBlockPool pool = new KvPrefixBlockPool(BLOCK_SIZE, 0, 64, 16)) {
            int[] prompt = {10, 11, 12, 13, 14, 15, 16, 17};   // exactly 2 blocks

            // Store the first 8 tokens via the same path the pipeline uses.
            LinkedHashMap<String, INDArray> kv = buffers(8);
            pool.storeCompletedPrefill(prompt, prompt.length, kv,
                    List.of("k0", "v0"), null);
            assertEquals(8, pool.getTotalStoredTokens());
            assertEquals(2, pool.getResidentBlockCount());
            assertEquals(0, pool.getTotalLookups());

            // First lookup: identical prompt — hit covering all 8 tokens.
            LinkedHashMap<String, INDArray> restore = buffers(8);
            int restored = pool.restoreBlocks(prompt, restore, List.of("k0", "v0"));
            assertEquals(8, restored);
            assertEquals(1, pool.getTotalLookups());
            assertEquals(1, pool.getTotalHits());
            assertEquals(8, pool.getTotalHitTokens());
            assertEquals(1.0d, pool.getHitRate());

            // Second lookup: disjoint prompt — miss.
            int[] other = {90, 91, 92, 93, 94, 95, 96, 97};
            assertEquals(0, pool.restoreBlocks(other, buffers(8), List.of("k0", "v0")));
            assertEquals(2, pool.getTotalLookups());
            assertEquals(1, pool.getTotalHits());
            assertEquals(8, pool.getTotalHitTokens());
            assertEquals(0.5d, pool.getHitRate());
        }
    }

    @Test
    void recordLookupCountsProbesWithoutRestoring() {
        try (KvPrefixBlockPool pool = new KvPrefixBlockPool(BLOCK_SIZE, 0, 64, 16)) {
            int[] prompt = {10, 11, 12, 13, 14, 15, 16, 17};
            LinkedHashMap<String, INDArray> kv = buffers(8);
            pool.storeCompletedPrefill(prompt, prompt.length, kv,
                    List.of("k0", "v0"), null);

            // Hit-probe path used by GenerationPipeline.attemptPrefixCacheHit.
            PrefixLookupResult probe = pool.getRadixCache().lookup(prompt);
            pool.recordLookup(probe);
            assertEquals(1, pool.getTotalLookups());
            assertEquals(1, pool.getTotalHits());
            assertEquals(8, pool.getTotalHitTokens());

            // Null/malformed probes count as lookups but never as hits.
            pool.recordLookup(null);
            assertEquals(2, pool.getTotalLookups());
            assertEquals(1, pool.getTotalHits());
        }
    }

    @Test
    void partialPrefixLookupCountsOnlyMatchedTokens() {
        try (KvPrefixBlockPool pool = new KvPrefixBlockPool(BLOCK_SIZE, 0, 64, 16)) {
            int[] prompt = {10, 11, 12, 13, 14, 15, 16, 17};
            pool.storeCompletedPrefill(prompt, prompt.length, buffers(8),
                    List.of("k0", "v0"), null);

            // Shared first block only (4 tokens), then diverges.
            int[] shared = {10, 11, 12, 13, 99, 98, 97, 96};
            assertEquals(4, pool.restoreBlocks(shared, buffers(8), List.of("k0", "v0")));
            assertEquals(1, pool.getTotalHits());
            assertEquals(4, pool.getTotalHitTokens());
        }
    }

    @Test
    void repeatedAndSuffixPrefillsDeduplicateResidentBlocksAndPreserveValues() {
        try (KvPrefixBlockPool pool = new KvPrefixBlockPool(BLOCK_SIZE, 0, 64, 16)) {
            int[] base = {10, 11, 12, 13, 14, 15, 16, 17}; // 2 blocks (8 tokens)
            LinkedHashMap<String, INDArray> baseKv = filledBuffers(8, 1.0f);
            pool.storeCompletedPrefill(base, base.length, baseKv, List.of("k0", "v0"), null);
            assertEquals(2, pool.getResidentBlockCount());
            assertEquals(8, pool.getTotalStoredTokens());
            long bytesAfterBase = pool.getCurrentBytes();

            // Storing the exact same prefix again must not duplicate blocks or grow bytes.
            pool.storeCompletedPrefill(base, base.length, baseKv, List.of("k0", "v0"), null);
            assertEquals(2, pool.getResidentBlockCount());
            assertEquals(bytesAfterBase, pool.getCurrentBytes());
            assertEquals(8, pool.getTotalStoredTokens());

            // Extending by 2 more blocks reuses blocks 0..1 and allocates only blocks 2..3.
            int[] extended = {10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25, 26, 27};
            LinkedHashMap<String, INDArray> extKv = filledBuffers(16, 1.0f);
            pool.storeCompletedPrefill(extended, extended.length, extKv, List.of("k0", "v0"), null);
            assertEquals(4, pool.getResidentBlockCount());
            assertEquals(bytesAfterBase * 2, pool.getCurrentBytes());
            assertEquals(16, pool.getTotalStoredTokens());

            // Restore spans two slabs (blocks 0..1 from first slab + blocks 2..3 from second slab)
            // and must reproduce every token slice exactly.
            LinkedHashMap<String, INDArray> restoredKv = buffers(16);
            int restored = pool.restoreBlocks(extended, restoredKv, List.of("k0", "v0"));
            assertEquals(16, restored);
            assertEquals(extKv.get("k0"), restoredKv.get("k0"));
            assertEquals(extKv.get("v0"), restoredKv.get("v0"));
        }
    }

    @Test
    void multiSlabPrefillRestoresExactValuesAndEvictsCleanly() {
        // Exceed SLAB_MAX_BLOCKS (128) so storeCompletedPrefill spans multiple slabs.
        int blocks = KvPrefixBlockPool.SLAB_MAX_BLOCKS + 6;
        int tokens = blocks * BLOCK_SIZE;
        long bytesPerBlock = (long) NUM_LAYERS * BLOCK_SIZE * KV_H * HEAD_DIM * 4L;
        long budget = (long) (blocks + 2) * bytesPerBlock;
        try (KvPrefixBlockPool pool = new KvPrefixBlockPool(BLOCK_SIZE, budget, bytesPerBlock, 16)) {
            int[] promptA = new int[tokens];
            for (int i = 0; i < tokens; i++) promptA[i] = 1000 + i;
            LinkedHashMap<String, INDArray> kvA = filledBuffers(tokens, 0.25f);

            pool.storeCompletedPrefill(promptA, tokens, kvA, List.of("k0", "v0"), null);
            assertEquals(blocks, pool.getResidentBlockCount());

            LinkedHashMap<String, INDArray> outA = buffers(tokens);
            assertEquals(tokens, pool.restoreBlocks(promptA, outA, List.of("k0", "v0")));
            assertEquals(kvA.get("k0"), outA.get("k0"));
            assertEquals(kvA.get("v0"), outA.get("v0"));

            // Store a disjoint prefix that forces LRU eviction of older blocks without exceeding budget.
            int[] promptB = new int[16];
            for (int i = 0; i < 16; i++) promptB[i] = 90000 + i;
            LinkedHashMap<String, INDArray> kvB = filledBuffers(16, 2.0f);
            pool.storeCompletedPrefill(promptB, 16, kvB, List.of("k0", "v0"), null);
            assertTrue(pool.getCurrentBytes() <= budget);

            LinkedHashMap<String, INDArray> outB = buffers(16);
            assertEquals(16, pool.restoreBlocks(promptB, outB, List.of("k0", "v0")));
            assertEquals(kvB.get("k0"), outB.get("k0"));
            assertEquals(kvB.get("v0"), outB.get("v0"));
        }
    }

    /** Allocates zeroed KV buffers shaped [1, kvLen, kvH, headDim] for k0/v0. */
    private static LinkedHashMap<String, INDArray> buffers(int kvLen) {
        LinkedHashMap<String, INDArray> map = new LinkedHashMap<>();
        for (int i = 0; i < NUM_LAYERS; i++) {
            map.put(i == 0 ? "k0" : "v0",
                    Nd4j.zeros(1, kvLen, KV_H, HEAD_DIM));
        }
        return map;
    }

    /** Allocates deterministic non-zero KV buffers shaped [1, kvLen, kvH, headDim]. */
    private static LinkedHashMap<String, INDArray> filledBuffers(int kvLen, float offset) {
        LinkedHashMap<String, INDArray> map = new LinkedHashMap<>();
        long total = (long) kvLen * KV_H * HEAD_DIM;
        for (int i = 0; i < NUM_LAYERS; i++) {
            INDArray arr = Nd4j.linspace(
                            org.nd4j.linalg.api.buffer.DataType.FLOAT,
                            offset + i * 100.0,
                            1.0,
                            total)
                    .reshape(1, kvLen, KV_H, HEAD_DIM);
            map.put(i == 0 ? "k0" : "v0", arr);
        }
        return map;
    }
}
