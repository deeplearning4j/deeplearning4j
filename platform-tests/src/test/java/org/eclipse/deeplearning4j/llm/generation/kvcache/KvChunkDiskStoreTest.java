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
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.io.IOException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit and backend (CPU + CUDA) tests for {@link KvChunkDiskStore} and its L3 integration
 * with {@link KvPrefixBlockPool}: restart persistence, SWA-aware trimming & backoff,
 * partial tail chunks, recurrent state snapshots, model-salt invalidation, CRC corruption
 * recovery, LRU disk eviction, and VRAM-budget bypass.
 */
public class KvChunkDiskStoreTest extends BaseND4JTest {

    @TempDir
    Path tempDir;

    private static List<String> fourLayerNames() {
        return List.of("past_key_0", "past_key_1", "past_value_0", "past_value_1");
    }

    private static KvChunkDiskStore.ModelKvSchema buildSchema(String fingerprint,
                                                              int blockSize,
                                                              int chunkTokens,
                                                              DataType dtype,
                                                              int[] windowSizes,
                                                              List<String> recurrentNames) {
        List<String> names = fourLayerNames();
        DataType[] dtypes = new DataType[]{dtype, dtype, dtype, dtype};
        long[] kvHeads = new long[]{2, 2, 2, 2};
        long[] headDims = new long[]{4, 4, 4, 4};
        return new KvChunkDiskStore.ModelKvSchema(
                fingerprint, blockSize, chunkTokens, names, dtypes, kvHeads, headDims, windowSizes, recurrentNames);
    }

    private static Map<String, INDArray> createFilledKv(List<String> layerNames, int maxKvLen,
                                                        DataType dtype, int seedOffset) {
        Map<String, INDArray> kv = new LinkedHashMap<>();
        int numElems = maxKvLen * 2 * 4;
        for (int li = 0; li < layerNames.size(); li++) {
            INDArray data = Nd4j.linspace(
                    (li + 1 + seedOffset) * 0.1,
                    (li + 1 + seedOffset) * 1.9,
                    numElems,
                    DataType.FLOAT).reshape(1, maxKvLen, 2, 4);
            INDArray typed = dtype == DataType.FLOAT ? data : data.castTo(dtype);
            if (typed != data) data.close();
            kv.put(layerNames.get(li), typed);
        }
        return kv;
    }

    private static Map<String, INDArray> createZeroKv(List<String> layerNames, int maxKvLen, DataType dtype) {
        Map<String, INDArray> kv = new LinkedHashMap<>();
        for (String name : layerNames) {
            kv.put(name, Nd4j.zeros(dtype, 1, maxKvLen, 2, 4));
        }
        return kv;
    }

    private static void closeAll(Map<String, INDArray> map) {
        for (INDArray a : map.values()) {
            if (a != null && !a.wasClosed()) a.close();
        }
    }

    private static int[] tokenSeq(int len, int base) {
        int[] t = new int[len];
        for (int i = 0; i < len; i++) t[i] = base + i;
        return t;
    }

    @Test
    void roundTripsBitExactAcrossSimulatedRestartForFloatAndBfloat16() throws IOException {
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.BFLOAT16}) {
            Path dir = tempDir.resolve("restart-" + dtype.name());
            List<String> names = fourLayerNames();
            KvChunkDiskStore.ModelKvSchema schema = buildSchema(
                    "model-v1", 16, 32, dtype, new int[]{0, 0, 0, 0}, List.of());

            int[] tokens = tokenSeq(80, 100); // 2 full 32-tok chunks + 16-tok partial tail
            Map<String, INDArray> srcKv = createFilledKv(names, 128, dtype, 0);
            Map<String, INDArray> dstKv = createZeroKv(names, 128, dtype);
            try {
                // Process 1: store prefix and shut down cleanly.
                try (KvChunkDiskStore store1 = new KvChunkDiskStore(dir, 64L * 1024 * 1024, 0, schema);
                     KvPrefixBlockPool pool1 = new KvPrefixBlockPool(16, 4L * 1024 * 1024, 4096, 32)) {
                    pool1.attachDiskStore(store1);
                    pool1.storeCompletedPrefill(tokens, 80, srcKv, names, null);
                    assertTrue(store1.flush(5, TimeUnit.SECONDS));
                    assertEquals(3, store1.getChunkCount(), "expected 2 full chunks + 1 partial tail");
                }

                // Process 2 (fresh empty VRAM pool pointing at same disk dir): resume with 16 extra suffix tokens.
                int[] nextTurn = new int[96];
                System.arraycopy(tokens, 0, nextTurn, 0, 80);
                for (int i = 80; i < 96; i++) nextTurn[i] = 9000 + i;

                try (KvChunkDiskStore store2 = new KvChunkDiskStore(dir, 64L * 1024 * 1024, 0, schema);
                     KvPrefixBlockPool pool2 = new KvPrefixBlockPool(16, 4L * 1024 * 1024, 4096, 32)) {
                    pool2.attachDiskStore(store2);
                    assertEquals(3, store2.getChunkCount(), "process 2 must discover persisted chunks on boot");

                    KvPrefixBlockPool.BestPrefixMatch match = pool2.lookupBestPrefix(nextTurn, false);
                    assertTrue(match.hasMatch());
                    assertTrue(match.isFromDisk());
                    assertEquals(80, match.getMatchedTokenCount(), "must match both full chunks AND partial tail");

                    int restored = pool2.restoreBestPrefix(match, nextTurn, dstKv, names, null);
                    assertEquals(80, restored);
                    assertEquals(1L, store2.getDiskHits());
                    assertEquals(80L, store2.getDiskHitTokens());

                    for (String name : names) {
                        INDArray expected = srcKv.get(name).get(
                                NDArrayIndex.all(), NDArrayIndex.interval(0, 80), NDArrayIndex.all(), NDArrayIndex.all());
                        INDArray actual = dstKv.get(name).get(
                                NDArrayIndex.all(), NDArrayIndex.interval(0, 80), NDArrayIndex.all(), NDArrayIndex.all());
                        assertEquals(expected, actual, "mismatch on " + name + " (" + dtype + ")");
                    }
                }
            } finally {
                closeAll(srcKv);
                closeAll(dstKv);
            }
        }
    }

    @Test
    void swaAwareStorageTrimsInteriorChunksAndSafelyBacksOffOnMidSequenceBranch() throws IOException {
        Path dir = tempDir.resolve("swa-trim");
        List<String> names = fourLayerNames();
        // Layer 0 (key+val = indices 0, 2): GLOBAL (window=0).
        // Layer 1 (key+val = indices 1, 3): SWA (window=32).
        int[] windows = new int[]{0, 32, 0, 32};
        KvChunkDiskStore.ModelKvSchema schema = buildSchema("swa-model", 16, 32, DataType.FLOAT, windows, List.of());

        int[] tokens = tokenSeq(128, 200); // 4 chunks of 32 tokens: c0=[0..32), c1=[32..64), c2=[64..96), c3=[96..128)
        Map<String, INDArray> srcKv = createFilledKv(names, 160, DataType.FLOAT, 1);
        Map<String, INDArray> dstKv = createZeroKv(names, 160, DataType.FLOAT);
        try {
            try (KvChunkDiskStore store1 = new KvChunkDiskStore(dir, 64L * 1024 * 1024, 0, schema)) {
                store1.submitPrefixChunks(tokens, 128, srcKv, names, null);
                assertTrue(store1.flush(5, TimeUnit.SECONDS));
                assertEquals(4, store1.getChunkCount());

                // Verify interior chunks (c1, c2) are significantly smaller than full chunks (c0, c3)
                // because SWA layers (indices 1 and 3) were omitted on c1 and c2.
                long fullLayerPayload = 4L * 32 * 2 * 4 * 4; // 4096 bytes
                long globalOnlyPayload = 2L * 32 * 2 * 4 * 4; // 2048 bytes
                int smallChunks = 0;
                int fullChunks = 0;
                try (DirectoryStream<Path> ds = Files.newDirectoryStream(store1.getNamespaceDir(), "*.kvchunk")) {
                    for (Path f : ds) {
                        long sz = Files.size(f);
                        if (sz < fullLayerPayload) {
                            assertTrue(sz >= globalOnlyPayload);
                            smallChunks++;
                        } else {
                            fullChunks++;
                        }
                    }
                }
                assertEquals(2, smallChunks, "interior chunks c1 & c2 must store global layers only");
                assertEquals(2, fullChunks, "system chunk c0 & tail SWA window c3 must store all layers");
            }

            // Fresh store after restart:
            try (KvChunkDiskStore store2 = new KvChunkDiskStore(dir, 64L * 1024 * 1024, 0, schema)) {
                // 1) Resuming full 128-token conversation: MUST match all 128 tokens and restore:
                //    - global layers (0, 2) for ALL [0..128)
                //    - SWA layers (1, 3) for tail window [96..128)
                KvChunkDiskStore.DiskMatch fullMatch = store2.lookupLongestMatch(tokens, false);
                assertEquals(128, fullMatch.getMatchedTokenCount());
                int restored = store2.loadPrefixChunks(fullMatch, dstKv, names, null);
                assertEquals(128, restored);

                for (int li : new int[]{0, 2}) {
                    String name = names.get(li);
                    assertEquals(
                            srcKv.get(name).get(NDArrayIndex.all(), NDArrayIndex.interval(0, 128), NDArrayIndex.all(), NDArrayIndex.all()),
                            dstKv.get(name).get(NDArrayIndex.all(), NDArrayIndex.interval(0, 128), NDArrayIndex.all(), NDArrayIndex.all()),
                            "global layer " + name + " must be restored across full [0..128)");
                }
                for (int li : new int[]{1, 3}) {
                    String name = names.get(li);
                    assertEquals(
                            srcKv.get(name).get(NDArrayIndex.all(), NDArrayIndex.interval(96, 128), NDArrayIndex.all(), NDArrayIndex.all()),
                            dstKv.get(name).get(NDArrayIndex.all(), NDArrayIndex.interval(96, 128), NDArrayIndex.all(), NDArrayIndex.all()),
                            "SWA layer " + name + " must be restored across tail window [96..128)");
                }

                // 2) Branching mid-sequence at token 96 (where c2 only has global layers, lacking SWA window):
                //    MUST safely back off to c0 (32 tokens, system prompt) rather than returning missing SWA KV!
                int[] midBranch = Arrays.copyOf(tokens, 112);
                midBranch[96] = 999999; // diverge right after c2
                KvChunkDiskStore.DiskMatch branchMatch = store2.lookupLongestMatch(midBranch, false);
                assertEquals(32, branchMatch.getMatchedTokenCount(),
                        "mid-sequence branch lacking SWA tail must back off safely to full system chunk c0");

                // 3) Now store a 96-token prefix: c2 gets upgraded to ALL_LAYERS, so the 96-token branch now hits!
                store2.submitPrefixChunks(tokens, 96, srcKv, names, null);
                assertTrue(store2.flush(5, TimeUnit.SECONDS));
                KvChunkDiskStore.DiskMatch upgradedBranchMatch = store2.lookupLongestMatch(midBranch, false);
                assertEquals(96, upgradedBranchMatch.getMatchedTokenCount(),
                        "after upgrading c2 with SWA layers, 96-token branch must hit cleanly");
            }
        } finally {
            closeAll(srcKv);
            closeAll(dstKv);
        }
    }

    @Test
    void persistsRecurrentStateExactBoundaryAndRejectsPartialBoundary() throws IOException {
        Path dir = tempDir.resolve("recurrent");
        List<String> names = fourLayerNames();
        List<String> recNames = List.of("conv_state_0", "ssm_state_0");
        KvChunkDiskStore.ModelKvSchema schema = buildSchema(
                "gdn-model", 16, 32, DataType.FLOAT, new int[]{0, 0, 0, 0}, recNames);

        int[] tokens = tokenSeq(64, 500);
        Map<String, INDArray> srcKv = createFilledKv(names, 96, DataType.FLOAT, 2);
        Map<String, INDArray> dstKv = createZeroKv(names, 96, DataType.FLOAT);
        Map<String, INDArray> srcRec = new LinkedHashMap<>();
        srcRec.put("conv_state_0", Nd4j.linspace(1.0, 8.0, 8, DataType.FLOAT).reshape(1, 2, 4));
        srcRec.put("ssm_state_0", Nd4j.linspace(-4.0, 4.0, 16, DataType.FLOAT).reshape(1, 4, 4));
        Map<String, INDArray> dstRec = new LinkedHashMap<>();
        dstRec.put("conv_state_0", Nd4j.zeros(DataType.FLOAT, 1, 2, 4));
        dstRec.put("ssm_state_0", Nd4j.zeros(DataType.FLOAT, 1, 4, 4));
        try {
            try (KvChunkDiskStore store1 = new KvChunkDiskStore(dir, 64L * 1024 * 1024, 0, schema)) {
                store1.submitPrefixChunks(tokens, 64, srcKv, names, srcRec);
                assertTrue(store1.flush(5, TimeUnit.SECONDS));
            }

            try (KvChunkDiskStore store2 = new KvChunkDiskStore(dir, 64L * 1024 * 1024, 0, schema)) {
                // Partial 32-token lookup with requireRecurrent=true must miss (only terminal 64-token chunk has state).
                KvChunkDiskStore.DiskMatch partial = store2.lookupLongestMatch(Arrays.copyOf(tokens, 32), true);
                assertFalse(partial.hasMatch());

                // Exact 64-token prefix (or longer follow-up starting with those 64 tokens) must hit and restore recurrent state!
                int[] next = new int[80];
                System.arraycopy(tokens, 0, next, 0, 64);
                for (int i = 64; i < 80; i++) next[i] = 7000 + i;
                KvChunkDiskStore.DiskMatch exact = store2.lookupLongestMatch(next, true);
                assertTrue(exact.hasMatch());
                assertTrue(exact.isHasRecurrentState());
                assertEquals(64, exact.getMatchedTokenCount());

                assertEquals(64, store2.loadPrefixChunks(exact, dstKv, names, dstRec));
                assertEquals(srcRec.get("conv_state_0"), dstRec.get("conv_state_0"));
                assertEquals(srcRec.get("ssm_state_0"), dstRec.get("ssm_state_0"));
            }
        } finally {
            closeAll(srcKv);
            closeAll(dstKv);
            closeAll(srcRec);
            closeAll(dstRec);
        }
    }

    @Test
    void invalidatesOnModelSaltChangeAndRecoversFromCorruptOrTruncatedFilesAndEvictsLru() throws IOException {
        Path dir = tempDir.resolve("safety");
        List<String> names = fourLayerNames();
        KvChunkDiskStore.ModelKvSchema schemaA = buildSchema(
                "model-A", 16, 32, DataType.FLOAT, new int[]{0, 0, 0, 0}, List.of());
        KvChunkDiskStore.ModelKvSchema schemaB = buildSchema(
                "model-B", 16, 32, DataType.FLOAT, new int[]{0, 0, 0, 0}, List.of());

        int[] tokens = tokenSeq(64, 300);
        Map<String, INDArray> srcKv = createFilledKv(names, 96, DataType.FLOAT, 3);
        Map<String, INDArray> dstKv = createZeroKv(names, 96, DataType.FLOAT);
        try {
            Path firstChunkFile = null;
            try (KvChunkDiskStore storeA = new KvChunkDiskStore(dir, 64L * 1024 * 1024, 0, schemaA)) {
                storeA.submitPrefixChunks(tokens, 64, srcKv, names, null);
                assertTrue(storeA.flush(5, TimeUnit.SECONDS));
                assertEquals(2, storeA.getChunkCount());
                // Plant a leftover .tmp. file to verify startup cleanup.
                Files.write(storeA.getNamespaceDir().resolve("leftover.tmp.999.1"), new byte[]{1, 2, 3});
                try (DirectoryStream<Path> ds = Files.newDirectoryStream(storeA.getNamespaceDir(), "*.kvchunk")) {
                    for (Path f : ds) {
                        firstChunkFile = f;
                        break;
                    }
                }
            }

            // 1) Different model fingerprint must miss cleanly.
            try (KvChunkDiskStore storeB = new KvChunkDiskStore(dir, 64L * 1024 * 1024, 0, schemaB)) {
                assertFalse(storeB.lookupLongestMatch(tokens, false).hasMatch());
            }

            // 2) Flip one byte in the persisted payload -> CRC mismatch must fail safely, delete bad file, return 0.
            assertNotNull(firstChunkFile);
            byte[] raw = Files.readAllBytes(firstChunkFile);
            raw[raw.length - 1] ^= 0x5A;
            Files.write(firstChunkFile, raw);

            try (KvChunkDiskStore storeA2 = new KvChunkDiskStore(dir, 64L * 1024 * 1024, 0, schemaA)) {
                assertFalse(Files.exists(storeA2.getNamespaceDir().resolve("leftover.tmp.999.1")),
                        "startup scan must clean leftover .tmp.* files");
                KvChunkDiskStore.DiskMatch match = storeA2.lookupLongestMatch(tokens, false);
                assertTrue(match.hasMatch());
                int restored = storeA2.loadPrefixChunks(match, dstKv, names, null);
                assertEquals(0, restored, "corrupt CRC chunk must return 0 (clean cache miss)");
                assertFalse(Files.exists(firstChunkFile), "corrupt chunk file must be deleted");
                assertTrue(storeA2.getDiskCorruptions() >= 1);
            }

            // 3) LRU disk quota enforcement: allow only ~1.5 chunks so storing 3 chunks evicts the oldest.
            Path lruDir = tempDir.resolve("lru");
            long tinyBudget = 6000L; // each 32-token 4-layer FLOAT chunk is ~4.3KB
            try (KvChunkDiskStore lruStore = new KvChunkDiskStore(lruDir, tinyBudget, 0, schemaA)) {
                lruStore.submitPrefixChunks(tokenSeq(96, 800), 96, srcKv, names, null);
                assertTrue(lruStore.flush(5, TimeUnit.SECONDS));
                assertTrue(lruStore.getDiskEvictions() >= 1, "LRU budget must evict oldest chunks");
                assertTrue(lruStore.getTotalGlobalBytes() <= tinyBudget,
                        "total bytes on disk (" + lruStore.getTotalGlobalBytes() + ") must stay <= budget");
            }
        } finally {
            closeAll(srcKv);
            closeAll(dstKv);
        }
    }

    @Test
    void diskL3PersistsFullPrefixEvenWhenSmallerVramBudgetClampsPool() throws IOException {
        Path dir = tempDir.resolve("vram-clamp-bypass");
        List<String> names = fourLayerNames();
        KvChunkDiskStore.ModelKvSchema schema = buildSchema(
                "clamp-model", 16, 32, DataType.FLOAT, new int[]{0, 0, 0, 0}, List.of());

        int[] tokens = tokenSeq(128, 400);
        Map<String, INDArray> srcKv = createFilledKv(names, 160, DataType.FLOAT, 5);
        Map<String, INDArray> dstKv = createZeroKv(names, 160, DataType.FLOAT);
        try {
            // VRAM budget fits only 2 blocks (32 tokens), while disk budget holds all 128 tokens!
            long vramBudget2Blocks = 2L * (4L * 16 * 2 * 4 * 4);
            try (KvChunkDiskStore disk = new KvChunkDiskStore(dir, 64L * 1024 * 1024, 0, schema);
                 KvPrefixBlockPool pool = new KvPrefixBlockPool(16, vramBudget2Blocks, 2048, 32)) {
                pool.attachDiskStore(disk);
                pool.storeCompletedPrefill(tokens, 128, srcKv, names, null);
                assertTrue(disk.flush(5, TimeUnit.SECONDS));

                // VRAM was clamped to 32 tokens, but lookupBestPrefix prefers Disk's 128-token match!
                assertEquals(2, pool.getResidentBlockCount());
                KvPrefixBlockPool.BestPrefixMatch best = pool.lookupBestPrefix(tokens, false);
                assertTrue(best.hasMatch());
                assertTrue(best.isFromDisk());
                assertEquals(128, best.getMatchedTokenCount());
                assertEquals(128, pool.restoreBestPrefix(best, tokens, dstKv, names, null));
            }
        } finally {
            closeAll(srcKv);
            closeAll(dstKv);
        }
    }
}
