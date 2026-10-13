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

package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.generation.kvcache.KVCacheCheckpoint;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.kvcache.QuantizedPagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.kvcache.SpeculativeKVCacheManager;
import org.eclipse.deeplearning4j.llm.generation.kvcache.UnifiedKvCacheManager;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Device-batched TurboQuant KV compression ({@link UnifiedKvCacheManager} TURBOQUANT strategy)
 * and the host-side page-table snapshots of {@link KVCacheCheckpoint} /
 * {@link SpeculativeKVCacheManager}.
 *
 * <ul>
 *   <li>The [heads * tokens, headDim] batched compress/dequantize must write every (head, token)
 *       row at its own slot: a prefill of N tokens and a prefill of N/2 followed by a scatter of
 *       the other N/2 produce the same cache.</li>
 *   <li>Reconstruction error is bounded by the codebook bit width, including 8-bit value codes
 *       (indices &gt;= 128 take the signed INT8 wrap and must read back unsigned), and a zero
 *       vector round-trips to exactly zero.</li>
 *   <li>The page-table snapshot equals the live table (no INDArray round trip) and a paged
 *       rollback restores the table, the length and the free pool.</li>
 * </ul>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class TestTurboQuantAndPageTableDevicePaths extends BaseNd4jTestWithBackends {

    private static final String KEY = "past_key_values.0.key";
    private static final String VALUE = "past_key_values.0.value";
    private static final String PRESENT_KEY = "present.0.key";
    private static final String PRESENT_VALUE = "present.0.value";

    private static final int HEADS = 2;
    private static final int HEAD_DIM = 8;
    private static final int SEQ = 6;
    private static final int ZERO_HEAD = 1;
    private static final int ZERO_TOKEN = 2;

    @Override
    public char ordering() {
        return 'c';
    }

    private static ModelIOConfig.KVCacheNames kvNames() {
        return new ModelIOConfig.KVCacheNames(Collections.singletonList(KEY), Collections.singletonList(VALUE));
    }

    /** [1, HEADS, SEQ, HEAD_DIM] random KV with one all-zero (head, token) vector. */
    private static INDArray presentKv(long seed) {
        Nd4j.getRandom().setSeed(seed);
        INDArray kv = Nd4j.rand(DataType.FLOAT, 1, HEADS, SEQ, HEAD_DIM).subi(0.5).muli(4.0);
        kv.get(NDArrayIndex.point(0), NDArrayIndex.point(ZERO_HEAD), NDArrayIndex.point(ZERO_TOKEN),
                NDArrayIndex.all()).assign(0.0);
        return kv;
    }

    private static Map<String, INDArray> outputs(INDArray keys, INDArray values) {
        Map<String, INDArray> out = new HashMap<>();
        out.put(PRESENT_KEY, keys);
        out.put(PRESENT_VALUE, values);
        return out;
    }

    private static INDArray prefix(INDArray kv, int len) {
        return kv.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, len), NDArrayIndex.all()).dup();
    }

    private static UnifiedKvCacheManager turbo(int bits) {
        return new UnifiedKvCacheManager(KvCacheStrategy.TURBOQUANT, ModelIOConfig.builder().build(),
                QuantizedPagedKVCache.QuantFormat.INT8, DataType.FLOAT, bits, PagedKVCache.DEFAULT_BLOCK_SIZE);
    }

    private static INDArray cached(UnifiedKvCacheManager manager, String name) {
        INDArray buf = manager.getStaticKvBuffers().get(name);
        assertNotNull(buf, "no cache buffer for " + name);
        return buf.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, SEQ), NDArrayIndex.all())
                .castTo(DataType.DOUBLE);
    }

    /** Max over (head, token) of ||rec - orig|| / ||orig||, skipping the zero vector. */
    private static double maxRelativeError(INDArray orig, INDArray rec) {
        double worst = 0;
        for (int h = 0; h < HEADS; h++) {
            for (int t = 0; t < SEQ; t++) {
                if (h == ZERO_HEAD && t == ZERO_TOKEN) continue;
                double diff = 0, norm = 0;
                for (int d = 0; d < HEAD_DIM; d++) {
                    double o = orig.getDouble(0, h, t, d);
                    double r = rec.getDouble(0, h, t, d);
                    diff += (r - o) * (r - o);
                    norm += o * o;
                }
                worst = Math.max(worst, Math.sqrt(diff / norm));
            }
        }
        return worst;
    }

    private static void assertZeroVector(INDArray rec, String what) {
        for (int d = 0; d < HEAD_DIM; d++) {
            assertEquals(0.0, rec.getDouble(0, ZERO_HEAD, ZERO_TOKEN, d), 0.0, what + " zero vector not restored as zero");
        }
    }

    private void checkTurboQuant(int bits, double maxValueRelErr, double maxKeyRelErr) {
        INDArray keys = presentKv(11);
        INDArray values = presentKv(29);

        // One prefill of SEQ tokens.
        UnifiedKvCacheManager whole = turbo(bits);
        whole.initializeFromPrefill(outputs(keys, values), kvNames(), 4, SEQ);

        // Prefill of SEQ/2, then a batched scatter of the remaining SEQ/2 (present holds all SEQ).
        int half = SEQ / 2;
        UnifiedKvCacheManager split = turbo(bits);
        split.initializeFromPrefill(outputs(prefix(keys, half), prefix(values, half)), kvNames(), SEQ + 4 - half, half);
        split.scatterMultipleEntries(outputs(keys, values), kvNames(), SEQ - half);

        INDArray wholeV = cached(whole, VALUE);
        INDArray splitV = cached(split, VALUE);
        INDArray wholeK = cached(whole, KEY);
        INDArray splitK = cached(split, KEY);

        assertTrue(wholeV.equalsWithEps(splitV, 1e-4),
                "bits=" + bits + ": values from one prefill differ from prefill + scatter");
        // Keys are stored HALF: allow one half-precision ulp at |k| < 4.
        assertTrue(wholeK.equalsWithEps(splitK, 5e-3),
                "bits=" + bits + ": keys from one prefill differ from prefill + scatter");

        double valueErr = maxRelativeError(values, wholeV);
        double keyErr = maxRelativeError(keys, wholeK);
        assertTrue(valueErr < maxValueRelErr, "bits=" + bits + ": value reconstruction error " + valueErr);
        assertTrue(keyErr < maxKeyRelErr, "bits=" + bits + ": key reconstruction error " + keyErr);

        assertZeroVector(wholeV, "value");
        assertZeroVector(wholeK, "key");
        assertZeroVector(splitV, "value (scatter)");
        assertZeroVector(splitK, "key (scatter)");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTurboQuant3BitBatchedCompressMatchesIncremental(Nd4jBackend backend) {
        // 3-bit values (8 levels), 2-bit key MSE stage (4 levels) on d=8. Typical errors are
        // ~0.2 / ~0.35; a misplaced row (independent vector) or a dropped one scores >= 1.
        checkTurboQuant(3, 0.6, 0.9);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTurboQuant8BitValueCodesReadBackUnsigned(Nd4jBackend backend) {
        // 256 value levels: centroid indices >= 128 are stored as negative INT8 and must be read
        // back unsigned - a sign error would land on the opposite end of the codebook.
        checkTurboQuant(8, 0.05, 0.1);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Page-table snapshots
    // ─────────────────────────────────────────────────────────────────────────

    private static INDArray tokens(int len, float seed) {
        INDArray kv = Nd4j.create(DataType.FLOAT, 1, len, 2, 4);
        for (int t = 0; t < len; t++) {
            kv.get(NDArrayIndex.point(0), NDArrayIndex.point(t), NDArrayIndex.all(), NDArrayIndex.all())
                    .assign(seed + t);
        }
        return kv;
    }

    private static int[] liveTable(PagedKVCache cache, int seqIdx) {
        INDArray table = cache.getPageTableArray(seqIdx);
        try {
            return table.toIntVector();
        } finally {
            table.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCheckpointPageTableSnapshotMatchesLiveTable(Nd4jBackend backend) {
        int blockSize = 4;
        PagedKVCache cache = new PagedKVCache(1, 64, 2, 4, blockSize, DataType.FLOAT, 1.0);
        try {
            cache.append(0, tokens(10, 1.0f), tokens(10, 100.0f));
            int[] table = liveTable(cache, 0);
            assertEquals(3, table.length);

            KVCacheCheckpoint checkpoint = KVCacheCheckpoint.fromPagedKv(cache, 0);
            try {
                assertArrayEquals(table, checkpoint.getPageTableSnapshot());
                assertEquals(10, checkpoint.getCachePosition());
                for (int b = 0; b < table.length; b++) {
                    INDArray keyBlock = checkpoint.getKvBuffers().get("key_block_" + b);
                    assertNotNull(keyBlock, "missing key block " + b);
                    // Block b holds tokens b*blockSize.. -> first slot value = seed + b*blockSize.
                    assertEquals(1.0f + b * blockSize, keyBlock.getFloat(0, 0, 0), 0f);
                }
            } finally {
                checkpoint.close();
            }
        } finally {
            cache.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSpeculativeRollbackRestoresPageTable(Nd4jBackend backend) {
        int blockSize = 4;
        PagedKVCache cache = new PagedKVCache(1, 64, 2, 4, blockSize, DataType.FLOAT, 1.0);
        try {
            cache.append(0, tokens(10, 1.0f), tokens(10, 100.0f));
            int[] before = liveTable(cache, 0);
            int freeBefore = cache.getNumFreeBlocks();

            SpeculativeKVCacheManager speculative = new SpeculativeKVCacheManager();
            int id = speculative.checkpoint(cache, 0);

            cache.append(0, tokens(8, 50.0f), tokens(8, 150.0f));
            assertEquals(18, cache.getSequenceLength(0));
            assertEquals(5, cache.getNumAllocatedBlocks(0));

            speculative.rollbackPaged(id, cache, 0);
            assertEquals(10, cache.getSequenceLength(0));
            assertEquals(before.length, cache.getNumAllocatedBlocks(0));
            assertArrayEquals(before, liveTable(cache, 0));
            assertEquals(freeBefore, cache.getNumFreeBlocks(), "post-checkpoint blocks must return to the pool");
            assertFalse(speculative.hasCheckpoint(id));
        } finally {
            cache.close();
        }
    }
}
