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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.nio.file.Path;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests for Basalt PR #5403 (pageable KV checkpoint pool + sized 1-128 MiB bounce DMA budgeted
 * against multi-card RAM headroom) and PR #5410 (concurrent non-blocking disk-tier KV restore
 * with in-flight read pinning and admitted-byte accounting).
 */
@Tag(TagNames.JAVA_ONLY)
class PageableKvCheckpointBounceDmaTest {

    @Test
    @DisplayName("Bounce DMA clamp obeys [1 MiB, 128 MiB] and multi-card RAM headroom budget (Basalt #5403 / 49820ba024)")
    void testBounceDmaBudgeting() {
        long mib = 1L << 20;
        // Small transfer clamps up to 1 MiB minimum
        assertEquals(mib, KVCacheHostOffloader.computeBounceBytes(
                4096L, true, 4L << 30, 1, KVCacheHostOffloader.MAX_BOUNCE_BYTES));
        // Mid-sized transfer passes through when headroom allows
        assertEquals(32L * mib, KVCacheHostOffloader.computeBounceBytes(
                32L * mib, true, 4L << 30, 1, KVCacheHostOffloader.MAX_BOUNCE_BYTES));
        // Oversized transfer clamps at 128 MiB max
        assertEquals(128L * mib, KVCacheHostOffloader.computeBounceBytes(
                512L * mib, true, 16L << 30, 1, KVCacheHostOffloader.MAX_BOUNCE_BYTES));
        // Tight multi-card RAM headroom: 256 MiB headroom across 4 cards -> (256/4)/4 = 16 MiB per card cap
        assertEquals(16L * mib, KVCacheHostOffloader.computeBounceBytes(
                128L * mib, true, 256L * mib, 4, KVCacheHostOffloader.MAX_BOUNCE_BYTES));
        // Non-pageable pool keeps 1 MiB minimal bounce
        assertEquals(mib, KVCacheHostOffloader.computeBounceBytes(
                64L * mib, false, 4L << 30, 1, KVCacheHostOffloader.MAX_BOUNCE_BYTES));
    }

    @Test
    @DisplayName("KVCacheHostOffloader round-trips blocks cleanly through reusable bounce staging")
    void testOffloaderReusableBounceRoundTrip() {
        KVCacheHostOffloader.BounceDmaConfig cfg = KVCacheHostOffloader.BounceDmaConfig.bounded(512L << 20, 2);
        try (KVCacheHostOffloader offloader = new KVCacheHostOffloader(4, 2, 8, DataType.FLOAT, 4, 1, cfg)) {
            assertTrue(offloader.getBounceBufferBytes() >= KVCacheHostOffloader.MIN_BOUNCE_BYTES);
            assertTrue(offloader.getBounceBufferBytes() <= KVCacheHostOffloader.MAX_BOUNCE_BYTES);

            INDArray k0 = Nd4j.linspace(1, 64, 64, DataType.FLOAT).reshape(4, 2, 8);
            INDArray v0 = Nd4j.linspace(101, 164, 64, DataType.FLOAT).reshape(4, 2, 8);
            int key = offloader.allocateHostKey();
            offloader.evictBlock(key, k0, v0);

            assertEquals(1, offloader.getHostBlockCount());
            assertTrue(offloader.getPageablePoolBytes() > 0L);

            INDArray kDst = Nd4j.zeros(DataType.FLOAT, 4, 2, 8);
            INDArray vDst = Nd4j.zeros(DataType.FLOAT, 4, 2, 8);
            assertTrue(offloader.copyBlockToGpu(key, kDst, vDst));
            assertEquals(0.0, Transforms.abs(kDst.sub(k0)).maxNumber().doubleValue(), 1e-6);
            assertEquals(0.0, Transforms.abs(vDst.sub(v0)).maxNumber().doubleValue(), 1e-6);

            k0.close();
            v0.close();
            kDst.close();
            vDst.close();
        }
    }

    @Test
    @DisplayName("KVCacheCheckpointManager enforces pageable pool mode, byte cap, and bounce budget")
    void testPageableCheckpointManagerByteBudget() {
        KVCacheHostOffloader.BounceDmaConfig cfg = KVCacheHostOffloader.BounceDmaConfig.bounded(1L << 30, 2);
        // Each buffer is [1, 2, 8, 8] float = 512 bytes; cap at 800 bytes so 2nd checkpoint evicts 1st.
        try (KVCacheCheckpointManager mgr = new KVCacheCheckpointManager(8, 800L, true, cfg)) {
            assertTrue(mgr.isPageablePoolEnabled());
            assertEquals(128L << 20, mgr.computeEffectiveBounceBytes(256L << 20));

            INDArray k1 = Nd4j.ones(DataType.FLOAT, 1, 2, 8, 8);
            Map<String, INDArray> map1 = new LinkedHashMap<>();
            map1.put("k0", k1);
            String id1 = mgr.createCheckpoint(map1, 8);
            assertNotNull(mgr.getCheckpoint(id1));
            assertEquals(1, mgr.size());

            INDArray k2 = Nd4j.ones(DataType.FLOAT, 1, 2, 8, 8).mul(2.0f);
            Map<String, INDArray> map2 = new LinkedHashMap<>();
            map2.put("k0", k2);
            String id2 = mgr.createCheckpoint(map2, 8);

            assertNull(mgr.getCheckpoint(id1), "Oldest checkpoint must be evicted to honor maxPoolBytes");
            assertNotNull(mgr.getCheckpoint(id2));
            assertEquals(1, mgr.size());
            assertTrue(mgr.getTotalMemoryBytes() <= 800L);

            k1.close();
            k2.close();
        }
    }

    @Test
    @DisplayName("KvChunkDiskStore loadPrefixChunksAsync restores on background worker and unpins cleanly (Basalt #5410)")
    void testAsyncConcurrentDiskRestore(@TempDir Path tempDir) throws Exception {
        int blockSize = 4;
        int chunkTokens = 8;
        int numLayers = 2;
        List<String> layerNames = List.of("past_key_values.0.key", "past_key_values.0.value");
        KvChunkDiskStore.ModelKvSchema schema = new KvChunkDiskStore.ModelKvSchema(
                "test-model-fp-bounce",
                blockSize,
                chunkTokens,
                layerNames,
                new DataType[]{DataType.FLOAT, DataType.FLOAT},
                new long[]{2L, 2L},
                new long[]{4L, 4L},
                new int[]{0, 0},
                Collections.emptyList());

        try (KvChunkDiskStore store = new KvChunkDiskStore(tempDir, 16L << 20, 4, schema)) {
            int[] tokens = {10, 11, 12, 13, 14, 15, 16, 17};
            INDArray srcK = Nd4j.linspace(1, 128, 128, DataType.FLOAT).reshape(1, 16, 2, 4);
            INDArray srcV = Nd4j.linspace(201, 328, 128, DataType.FLOAT).reshape(1, 16, 2, 4);
            Map<String, INDArray> srcMap = Map.of(layerNames.get(0), srcK, layerNames.get(1), srcV);

            store.submitPrefixChunks(tokens, 8, srcMap, layerNames, null);
            store.flush(5000L, TimeUnit.MILLISECONDS);

            KvChunkDiskStore.DiskMatch match = store.lookupLongestMatch(tokens, false);
            assertTrue(match.hasMatch());
            assertEquals(8, match.getMatchedTokenCount());

            INDArray dstK = Nd4j.zeros(DataType.FLOAT, 1, 16, 2, 4);
            INDArray dstV = Nd4j.zeros(DataType.FLOAT, 1, 16, 2, 4);
            Map<String, INDArray> dstMap = Map.of(layerNames.get(0), dstK, layerNames.get(1), dstV);

            CompletableFuture<Integer> fut = store.loadPrefixChunksAsync(match, dstMap, layerNames, null);
            int restored = fut.get(5, TimeUnit.SECONDS);
            assertEquals(8, restored);
            assertEquals(1L, store.getAsyncDiskRestores());
            assertEquals(0L, store.getAdmitReservedBytes(), "Admitted bytes must drain to 0 after async restore");
            assertEquals(0.0, Transforms.abs(dstK.get(NDArrayIndex.all(),
                    NDArrayIndex.interval(0, 8),
                    NDArrayIndex.all(),
                    NDArrayIndex.all())
                    .sub(srcK.get(NDArrayIndex.all(),
                            NDArrayIndex.interval(0, 8),
                            NDArrayIndex.all(),
                            NDArrayIndex.all())))
                    .maxNumber().doubleValue(), 1e-6);

            srcK.close();
            srcV.close();
            dstK.close();
            dstV.close();
        }
    }
}
