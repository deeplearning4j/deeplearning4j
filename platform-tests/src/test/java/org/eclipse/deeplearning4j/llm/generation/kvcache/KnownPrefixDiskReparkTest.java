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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests for Basalt PR #5183 (immutable {@link KvChunkDiskStore.KnownPrefix} zero-rehash /
 * zero-D2H streamed disk re-park with missing-part repair fallback) and Basalt PR #5158
 * (automatic prompt-cache checkpointing at the last user/tool turn boundary in
 * {@link KvPrefixBlockPool}).
 */
@Tag(TagNames.JAVA_ONLY)
class KnownPrefixDiskReparkTest {

    private static KvChunkDiskStore.ModelKvSchema buildSchema(int blockSize, int chunkTokens) {
        return new KvChunkDiskStore.ModelKvSchema(
                "known-prefix-test-model",
                blockSize,
                chunkTokens,
                Arrays.asList("k_0", "v_0"),
                new DataType[]{DataType.FLOAT, DataType.FLOAT},
                new long[]{2L, 2L},
                new long[]{4L, 4L},
                new int[]{0, 0},
                Collections.emptyList());
    }

    private static Map<String, INDArray> createKvBuffers(int seqLen, float fillOffset) {
        Map<String, INDArray> map = new LinkedHashMap<>();
        INDArray k = Nd4j.linspace(DataType.FLOAT, fillOffset + 1.0, fillOffset + seqLen * 8.0, seqLen * 8L)
                .reshape(1, seqLen, 2, 4);
        INDArray v = Nd4j.linspace(DataType.FLOAT, fillOffset + 100.0, fillOffset + 100.0 + seqLen * 8.0, seqLen * 8L)
                .reshape(1, seqLen, 2, 4);
        map.put("k_0", k);
        map.put("v_0", v);
        return map;
    }

    private static void closeBuffers(Map<String, INDArray> buffers) {
        for (INDArray arr : buffers.values()) {
            if (arr != null && !arr.wasClosed()) {
                arr.close();
            }
        }
    }

    @Test
    void testKnownPrefixReparkSkipsD2hAndPrefixRehashing(@TempDir Path tmpDir) throws Exception {
        int blockSize = 4;
        int chunkTokens = 8;
        List<String> layers = Arrays.asList("k_0", "v_0");
        KvChunkDiskStore.ModelKvSchema schema = buildSchema(blockSize, chunkTokens);

        try (KvChunkDiskStore store = new KvChunkDiskStore(tmpDir, 64L * 1024L * 1024L, 4, schema)) {
            int[] turn1Tokens = new int[16]; // 2 full chunks of 8 tokens
            for (int i = 0; i < turn1Tokens.length; i++) {
                turn1Tokens[i] = 100 + i;
            }
            Map<String, INDArray> kv1 = createKvBuffers(24, 0.0f);
            try {
                // Turn 1 cold park: hashes and extracts both 8-token chunks.
                store.submitPrefixChunks(turn1Tokens, 16, kv1, layers, null);
                assertTrue(store.flush(5, TimeUnit.SECONDS));
                assertEquals(2L, store.getHashComputeCalls());
                assertEquals(2L, store.getD2hChunkExtractions());

                // Restore turn 1 and capture its immutable KnownPrefix.
                KvChunkDiskStore.DiskMatch match = store.lookupLongestMatch(turn1Tokens, false);
                assertEquals(16, match.getMatchedTokenCount());
                KvChunkDiskStore.KnownPrefix knownPrefix = match.toKnownPrefix(turn1Tokens);
                assertEquals(16, knownPrefix.getCoveredTokens());
                assertEquals(2, knownPrefix.getBlocks().size());

                // Turn 2 adds 8 new tokens (total 24 = 2 unchanged prefix chunks + 1 new chunk).
                int[] turn2Tokens = new int[24];
                System.arraycopy(turn1Tokens, 0, turn2Tokens, 0, 16);
                for (int i = 16; i < 24; i++) {
                    turn2Tokens[i] = 200 + i;
                }

                long hashesBefore = store.getHashComputeCalls();
                long extractionsBefore = store.getD2hChunkExtractions();

                store.submitPrefixChunks(turn2Tokens, 24, kv1, layers, null, knownPrefix);
                assertTrue(store.flush(5, TimeUnit.SECONDS));

                // Both leading 8-token blocks skipped BOTH SHA-256 hashing AND D2H extraction;
                // only the 1 new suffix chunk was hashed and extracted.
                assertEquals(2L, store.getReparkPrefixBlocksSkipped());
                assertEquals(hashesBefore + 1L, store.getHashComputeCalls());
                assertEquals(extractionsBefore + 1L, store.getD2hChunkExtractions());

                // Turn 2 full 24-token chain is restorable from disk.
                KvChunkDiskStore.DiskMatch match2 = store.lookupLongestMatch(turn2Tokens, false);
                assertEquals(24, match2.getMatchedTokenCount());
                Map<String, INDArray> restored = createKvBuffers(24, -999.0f);
                try {
                    int loaded = store.loadPrefixChunks(match2, restored, layers, null);
                    assertEquals(24, loaded);
                    assertEquals(0.0, restored.get("k_0").sub(kv1.get("k_0")).amaxNumber().doubleValue(), 1e-6);
                    assertEquals(0.0, restored.get("v_0").sub(kv1.get("v_0")).amaxNumber().doubleValue(), 1e-6);
                } finally {
                    closeBuffers(restored);
                }
            } finally {
                closeBuffers(kv1);
            }
        }
    }

    @Test
    void testMissingPartFileTriggersTransparentRepair(@TempDir Path tmpDir) throws Exception {
        int blockSize = 4;
        int chunkTokens = 8;
        List<String> layers = Arrays.asList("k_0", "v_0");
        KvChunkDiskStore.ModelKvSchema schema = buildSchema(blockSize, chunkTokens);

        try (KvChunkDiskStore store = new KvChunkDiskStore(tmpDir, 64L * 1024L * 1024L, 4, schema)) {
            int[] tokens = new int[16];
            for (int i = 0; i < tokens.length; i++) {
                tokens[i] = 300 + i;
            }
            Map<String, INDArray> kv = createKvBuffers(16, 10.0f);
            try {
                store.submitPrefixChunks(tokens, 16, kv, layers, null);
                assertTrue(store.flush(5, TimeUnit.SECONDS));

                KvChunkDiskStore.DiskMatch match = store.lookupLongestMatch(tokens, false);
                KvChunkDiskStore.KnownPrefix knownPrefix = match.toKnownPrefix(tokens);

                // Externally delete block 0's file to simulate out-of-band eviction.
                Path deletedFile = knownPrefix.getBlocks().get(0).getFilePath();
                assertTrue(Files.deleteIfExists(deletedFile));
                assertFalse(Files.exists(deletedFile));

                long extractionsBefore = store.getD2hChunkExtractions();
                store.submitPrefixChunks(tokens, 16, kv, layers, null, knownPrefix);
                assertTrue(store.flush(5, TimeUnit.SECONDS));

                // Block 0 was transparently repaired, while block 1 remained intact and was skipped.
                assertEquals(1L, store.getReparkMissingPartRepairs());
                assertEquals(1L, store.getReparkPrefixBlocksSkipped());
                assertEquals(extractionsBefore + 1L, store.getD2hChunkExtractions());
                assertTrue(Files.isRegularFile(deletedFile));
            } finally {
                closeBuffers(kv);
            }
        }
    }

    @Test
    void testKnownPrefixInvalidatesFailClosedOnNarrowOrTokenEdit() {
        int[] base = {1, 2, 3, 4, 5, 6, 7, 8};
        KvChunkDiskStore.KnownPrefixBlock b0 = new KvChunkDiskStore.KnownPrefixBlock(
                "k0", new byte[32], 0, 4, new BitSet(), false, 64L, Path.of("/tmp/nonexistent0"));
        KvChunkDiskStore.KnownPrefixBlock b1 = new KvChunkDiskStore.KnownPrefixBlock(
                "k1", new byte[32], 4, 4, new BitSet(), false, 64L, Path.of("/tmp/nonexistent1"));
        KvChunkDiskStore.KnownPrefix kp = new KvChunkDiskStore.KnownPrefix(Arrays.asList(b0, b1), base);

        KvChunkDiskStore.KnownPrefix narrowed = kp.narrowTo(6);
        assertEquals(4, narrowed.getCoveredTokens());
        assertEquals(1, narrowed.getBlocks().size());
        assertTrue(kp.narrowTo(3).isEmpty());
    }

    @Test
    void testLastUserToolTurnBoundaryCheckpointInPrefixPool() {
        final int TURN_START = 9000;
        final int ROLE_SYSTEM = 9001;
        final int ROLE_ASSISTANT = 9003;
        final int ROLE_TOOL = 9004;

        // [0..7] system turn, [8..15] assistant turn, [16..23] tool/user turn, [24..27] trailing assistant header
        int[] prompt = {
                TURN_START, ROLE_SYSTEM, 10, 11, 12, 13, 14, 15,
                TURN_START, ROLE_ASSISTANT, 20, 21, 22, 23, 24, 25,
                TURN_START, ROLE_TOOL, 30, 31, 32, 33, 34, 35,
                TURN_START, ROLE_ASSISTANT, 40, 41
        };

        int boundary = KvPrefixBlockPool.findLastNonReplyTurnBoundary(
                prompt, prompt.length, 4, TURN_START, ROLE_ASSISTANT);
        assertEquals(16, boundary);

        KvPrefixBlockPool pool = new KvPrefixBlockPool(4, 16L * 1024L * 1024L, 64L, 32);
        List<String> layers = Arrays.asList("k_0", "v_0");
        Map<String, INDArray> kv = createKvBuffers(28, 5.0f);
        try {
            int checkpointLen = pool.storeCompletedPrefillWithTurnCheckpoint(
                    prompt, 28, kv, layers, null, 4, TURN_START, ROLE_ASSISTANT, null);
            assertEquals(16, checkpointLen);
            assertEquals(1L, pool.getLastTurnCheckpointsStored());

            // Follow-up request edits the last tool turn at [16..23]; must hit the 16-token checkpoint!
            int[] editedTurn = Arrays.copyOf(prompt, prompt.length);
            editedTurn[18] = 999;
            KvPrefixBlockPool.BestPrefixMatch hit = pool.lookupBestPrefix(editedTurn, false);
            assertEquals(16, hit.getMatchedTokenCount());
        } finally {
            closeBuffers(kv);
            pool.close();
        }
    }

    @Test
    void testEqualLengthDistinctPromptsNeverCollideRecurrentSnapshots() {
        // vLLM #79134 / InvariKV schedule-invariance contract: two distinct prompts of identical length
        // MUST preserve distinct terminal-blockId Mamba/GDN recurrent snapshots without cross-contamination.
        KvPrefixBlockPool pool = new KvPrefixBlockPool(4, 16L * 1024L * 1024L, 64L, 32);
        List<String> layers = Arrays.asList("k_0", "v_0");
        int[] promptA = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        int[] promptB = {101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116};

        Map<String, INDArray> kvA = createKvBuffers(16, 1.0f);
        Map<String, INDArray> kvB = createKvBuffers(16, 200.0f);
        Map<String, INDArray> recA = new LinkedHashMap<>();
        recA.put("ssm_state_0", Nd4j.valueArrayOf(new long[]{1, 4}, 7.25f, DataType.FLOAT));
        Map<String, INDArray> recB = new LinkedHashMap<>();
        recB.put("ssm_state_0", Nd4j.valueArrayOf(new long[]{1, 4}, -42.5f, DataType.FLOAT));

        Map<String, INDArray> restoreKvA = createKvBuffers(16, 0.0f);
        Map<String, INDArray> restoreKvB = createKvBuffers(16, 0.0f);
        Map<String, INDArray> restoreRecA = new LinkedHashMap<>();
        restoreRecA.put("ssm_state_0", Nd4j.zeros(DataType.FLOAT, 1, 4));
        Map<String, INDArray> restoreRecB = new LinkedHashMap<>();
        restoreRecB.put("ssm_state_0", Nd4j.zeros(DataType.FLOAT, 1, 4));
        try {
            pool.storeCompletedPrefill(promptA, 16, kvA, layers, recA);
            pool.storeCompletedPrefill(promptB, 16, kvB, layers, recB);

            KvPrefixBlockPool.BestPrefixMatch matchA = pool.lookupBestPrefix(promptA, true);
            KvPrefixBlockPool.BestPrefixMatch matchB = pool.lookupBestPrefix(promptB, true);
            assertEquals(16, matchA.getMatchedTokenCount());
            assertEquals(16, matchB.getMatchedTokenCount());
            assertTrue(matchA.getTerminalBlockId() >= 0 && matchB.getTerminalBlockId() >= 0);
            assertTrue(matchA.getTerminalBlockId() != matchB.getTerminalBlockId(),
                    "Distinct equal-length prompts must resolve to distinct terminal block IDs");

            assertEquals(16, pool.restoreBestPrefix(matchA, promptA, restoreKvA, layers, restoreRecA));
            assertEquals(16, pool.restoreBestPrefix(matchB, promptB, restoreKvB, layers, restoreRecB));
            assertEquals(7.25f, restoreRecA.get("ssm_state_0").getFloat(0, 0), 1e-6f);
            assertEquals(-42.5f, restoreRecB.get("ssm_state_0").getFloat(0, 0), 1e-6f);
        } finally {
            closeBuffers(kvA); closeBuffers(kvB);
            closeBuffers(recA); closeBuffers(recB);
            closeBuffers(restoreKvA); closeBuffers(restoreKvB);
            closeBuffers(restoreRecA); closeBuffers(restoreRecB);
            pool.close();
        }
    }

    @Test
    void testPartialPrefixHitNeverLoadsPastHitRecurrentState() {
        // vLLM #79134: storing a 16-token recurrent snapshot must never allow a 12-token partial hit
        // to load the 16-token state; if an 8-token checkpoint exists, it rolls back cleanly to 8 tokens.
        KvPrefixBlockPool pool = new KvPrefixBlockPool(4, 16L * 1024L * 1024L, 64L, 32);
        List<String> layers = Arrays.asList("k_0", "v_0");
        int[] full16 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        int[] prefix8 = Arrays.copyOf(full16, 8);
        int[] query12Partial = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 999, 998, 997, 996};

        Map<String, INDArray> kv16 = createKvBuffers(16, 2.0f);
        Map<String, INDArray> rec8 = new LinkedHashMap<>();
        rec8.put("ssm_state_0", Nd4j.valueArrayOf(new long[]{1, 4}, 8.0f, DataType.FLOAT));
        Map<String, INDArray> rec16 = new LinkedHashMap<>();
        rec16.put("ssm_state_0", Nd4j.valueArrayOf(new long[]{1, 4}, 16.0f, DataType.FLOAT));
        Map<String, INDArray> restoreKv = createKvBuffers(16, 0.0f);
        Map<String, INDArray> restoreRec = new LinkedHashMap<>();
        restoreRec.put("ssm_state_0", Nd4j.zeros(DataType.FLOAT, 1, 4));
        try {
            // Store only 16-token recurrent state first -> 12-token partial hit must NOT match with requireRecurrent=true
            pool.storeCompletedPrefill(full16, 16, kv16, layers, rec16);
            KvPrefixBlockPool.BestPrefixMatch noSnapHit = pool.lookupBestPrefix(query12Partial, true);
            assertEquals(0, noSnapHit.getMatchedTokenCount(),
                    "Partial prefix hit without snapshot at matched boundary must not load past-hit recurrent state");

            // Now add an 8-token recurrent checkpoint -> 12-token partial hit rolls back cleanly to 8 tokens!
            pool.storeCompletedPrefill(prefix8, 8, kv16, layers, rec8);
            KvPrefixBlockPool.BestPrefixMatch ckptHit = pool.lookupBestPrefix(query12Partial, true);
            assertEquals(8, ckptHit.getMatchedTokenCount());
            assertEquals(8, pool.restoreBestPrefix(ckptHit, query12Partial, restoreKv, layers, restoreRec));
            assertEquals(8.0f, restoreRec.get("ssm_state_0").getFloat(0, 0), 1e-6f);
        } finally {
            closeBuffers(kv16); closeBuffers(rec8); closeBuffers(rec16);
            closeBuffers(restoreKv); closeBuffers(restoreRec);
            pool.close();
        }
    }

    @Test
    void testOnPreemptionDiskStoreTriggerDefersWritesUntilPreemption(@TempDir Path tempDir) throws Exception {
        // vLLM #79158: ON_PREEMPTION skips eager disk writes on normal prefills and persists only on preemption.
        KvChunkDiskStore.ModelKvSchema schema = buildSchema(4, 8);
        try (KvChunkDiskStore store = new KvChunkDiskStore(tempDir, 64L * 1024L * 1024L, 64, schema);
             KvPrefixBlockPool pool = new KvPrefixBlockPool(4, 16L * 1024L * 1024L, 64L, 32)) {
            pool.attachDiskStore(store);
            pool.setDiskStoreTrigger(KvPrefixBlockPool.DiskStoreTrigger.ON_PREEMPTION);

            List<String> layers = Arrays.asList("k_0", "v_0");
            int[] tokens = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
            Map<String, INDArray> kv = createKvBuffers(16, 3.0f);
            try {
                pool.storeCompletedPrefill(tokens, 16, kv, layers, null);
                assertTrue(store.flush(5, TimeUnit.SECONDS));
                assertEquals(0L, store.getD2hChunkExtractions(),
                        "ON_PREEMPTION must skip eager disk persistence during normal prefill");
                assertEquals(0L, pool.getPreemptionDiskOffloads());

                assertTrue(pool.offloadOnPreemption(tokens, 16, kv, layers, null, null));
                assertTrue(store.flush(5, TimeUnit.SECONDS));
                assertEquals(1L, pool.getPreemptionDiskOffloads());
                assertEquals(2L, store.getD2hChunkExtractions(),
                        "Explicit preemption offload should persist both 8-token chunks to disk");
                assertEquals(16, store.lookupLongestMatch(tokens, false).getMatchedTokenCount());
            } finally {
                closeBuffers(kv);
            }
        }
    }
}
