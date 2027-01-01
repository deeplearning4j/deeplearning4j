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

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * Rebuilds derived packed INT8 DSA lightning-indexer key caches and trims stale KV/indexer tails
 * after prefix-cache restore or checkpoint rewind (Strata PR #12848 &amp; commit {@code 4b72a4e105}).
 *
 * <p>When a session restores from a persisted KV checkpoint or rewinds to an earlier turn boundary:
 * <ul>
 *   <li>Any KV or indexer rows at {@code pos >= validTokenCount} left over from a longer previous
 *       turn must be zeroed so stale tokens never contaminate sparse attention screening or KV reads.</li>
 *   <li>Derived packed INT8 indexer key buffers ({@code [B, Tk, Didx + 4]} of {@code INT8}/{@code UINT8},
 *       matching {@code libnd4j} {@code dsa_lightning_indexer}) can be deterministically reconstructed
 *       from restored floating-point indexer keys, or scrubbed when no source keys are present so
 *       cross-session stale keys are never selected.</li>
 * </ul>
 */
@Slf4j
public final class DsaIndexerCacheRebuilder {

    private static final String QSA_CACHE_PREFIX = "past_qsa_k_cache";
    private static final String MTP_QSA_CACHE_NAME = "mtp_past_qsa_k_cache";

    private DsaIndexerCacheRebuilder() {
    }

    /** Summary of DSA indexer cache rebuild/scrub and tail-trim operations. */
    @Getter
    public static final class RebuildSummary {
        private final int rebuiltLayers;
        private final int scrubbedLayers;
        private final int trimmedTailLayers;
        private final int rebuiltRows;

        public RebuildSummary(int rebuiltLayers, int scrubbedLayers, int trimmedTailLayers, int rebuiltRows) {
            this.rebuiltLayers = rebuiltLayers;
            this.scrubbedLayers = scrubbedLayers;
            this.trimmedTailLayers = trimmedTailLayers;
            this.rebuiltRows = rebuiltRows;
        }
    }

    /** Return {@code true} if {@code name} identifies a DSA/QSA indexer key cache buffer. */
    public static boolean isDsaIndexerCacheName(String name) {
        if (name == null || name.isEmpty()) {
            return false;
        }
        return name.startsWith(QSA_CACHE_PREFIX) || MTP_QSA_CACHE_NAME.equals(name);
    }

    /**
     * Zero stale tail rows in {@code [validTokenCount, clampEnd)} along axis 1 for every rank-3 or
     * rank-4 KV / indexer cache buffer in {@code buffers}.
     *
     * @param buffers                 map of static KV or state buffers
     * @param layerNames              optional subset of keys to inspect ({@code null} = all entries in {@code buffers})
     * @param validTokenCount         new valid prefix length after restore or checkpoint rewind
     * @param previousValidTokenCount previous populated length ({@code < 0} means trim through full buffer capacity)
     * @return number of buffers whose stale tail was trimmed
     */
    public static int trimStaleKvTail(Map<String, INDArray> buffers,
                                      List<String> layerNames,
                                      int validTokenCount,
                                      int previousValidTokenCount) {
        if (buffers == null || buffers.isEmpty()) {
            return 0;
        }
        int start = Math.max(0, validTokenCount);
        if (previousValidTokenCount >= 0 && previousValidTokenCount <= start) {
            return 0;
        }
        int trimmed = 0;
        if (layerNames != null) {
            for (String name : layerNames) {
                if (trimSingleBufferTail(buffers.get(name), start, previousValidTokenCount)) {
                    trimmed++;
                }
            }
        } else {
            for (INDArray buf : buffers.values()) {
                if (trimSingleBufferTail(buf, start, previousValidTokenCount)) {
                    trimmed++;
                }
            }
        }
        return trimmed;
    }

    private static boolean trimSingleBufferTail(INDArray buf, int start, int previousValidTokenCount) {
        if (buf == null || buf.wasClosed() || buf.rank() < 3) {
            return false;
        }
        long capacity = buf.size(1);
        if (start >= capacity) {
            return false;
        }
        long end = previousValidTokenCount > 0
                ? Math.min(capacity, (long) previousValidTokenCount)
                : capacity;
        if (end <= start) {
            return false;
        }
        if (start == 0 && end == capacity) {
            buf.assign(0);
            return true;
        }
        if (buf.rank() == 4) {
            buf.get(NDArrayIndex.all(),
                    NDArrayIndex.interval(start, end),
                    NDArrayIndex.all(),
                    NDArrayIndex.all()).assign(0);
            return true;
        }
        if (buf.rank() == 3) {
            buf.get(NDArrayIndex.all(),
                    NDArrayIndex.interval(start, end),
                    NDArrayIndex.all()).assign(0);
            return true;
        }
        return false;
    }

    /**
     * Rebuild a packed INT8/UINT8 DSA indexer key buffer ({@code [B, Tk, Didx + 4]}) from
     * floating-point source indexer keys ({@code [B, srcTk, Didx]}) for rows {@code [0, validTokenCount)}
     * and zero all tail rows {@code [validTokenCount, Tk)}.
     *
     * <p>The packed per-row layout matches {@code libnd4j} {@code dsa_lightning_indexer}
     * ({@code cpu/moe_routing.cpp} &amp; {@code cuda/moe_routing.cu}): {@code Didx} symmetric INT8
     * elements rounded with IEEE-754 round-to-nearest-even and clamped to {@code [-127, 127]},
     * followed by the 4-byte native-endian FP32 scale {@code absMax / 127.0f}.</p>
     *
     * @return number of rows rebuilt per batch element
     */
    public static int rebuildPackedInt8DsaIndexerCache(INDArray fpSourceKeys,
                                                       INDArray packedInt8Cache,
                                                       int validTokenCount) {
        if (fpSourceKeys == null || packedInt8Cache == null
                || fpSourceKeys.wasClosed() || packedInt8Cache.wasClosed()) {
            throw new IllegalArgumentException("Source and destination indexer caches must be non-null and open");
        }
        if (fpSourceKeys.rank() != 3 || packedInt8Cache.rank() != 3) {
            throw new IllegalArgumentException("DSA indexer caches must be rank-3 [B, T, D], got src="
                    + fpSourceKeys.rank() + ", dst=" + packedInt8Cache.rank());
        }
        DataType dstDtype = packedInt8Cache.dataType();
        if (dstDtype != DataType.INT8 && dstDtype != DataType.UINT8) {
            throw new IllegalArgumentException("Expected INT8 or UINT8 packed DSA cache, got " + dstDtype);
        }
        long batch = packedInt8Cache.size(0);
        long dstTk = packedInt8Cache.size(1);
        long packedRowBytesLong = packedInt8Cache.size(2);
        long dIdx = fpSourceKeys.size(2);
        if (fpSourceKeys.size(0) != batch || packedRowBytesLong != dIdx + 4L) {
            throw new IllegalArgumentException("Shape mismatch: fpSourceKeys="
                    + Arrays.toString(fpSourceKeys.shape()) + ", packedInt8Cache="
                    + Arrays.toString(packedInt8Cache.shape()));
        }

        int rowsToRebuild = (int) Math.max(0L, Math.min(validTokenCount, Math.min(fpSourceKeys.size(1), dstTk)));
        int packedRowBytes = (int) packedRowBytesLong;
        int dIdxInt = (int) dIdx;
        int totalBytes = Math.multiplyExact((int) (batch * dstTk), packedRowBytes);
        byte[] packed = new byte[totalBytes]; // zero-initialized: tail rows [rowsToRebuild, dstTk) are scrubbed

        if (rowsToRebuild > 0) {
            INDArray fpFloat = fpSourceKeys.dataType() == DataType.FLOAT && fpSourceKeys.ordering() == 'c'
                    ? fpSourceKeys
                    : fpSourceKeys.castTo(DataType.FLOAT).dup('c');
            boolean closeFpFloat = fpFloat != fpSourceKeys;
            try {
                float[] srcData = fpFloat.data().asFloat();
                long srcTk = fpSourceKeys.size(1);
                ByteBuffer scaleBuf = ByteBuffer.allocate(4).order(ByteOrder.nativeOrder());
                for (long b = 0; b < batch; b++) {
                    for (int t = 0; t < rowsToRebuild; t++) {
                        int srcBase = (int) ((b * srcTk + t) * dIdx);
                        float absMax = 0.0f;
                        for (int d = 0; d < dIdxInt; d++) {
                            float v = Math.abs(srcData[srcBase + d]);
                            if (v > absMax) {
                                absMax = v;
                            }
                        }
                        float scale = absMax > 0.0f ? (absMax / 127.0f) : 0.0f;
                        float invScale = absMax > 0.0f ? (127.0f / absMax) : 0.0f;
                        int dstBase = (int) ((b * dstTk + t) * packedRowBytesLong);
                        for (int d = 0; d < dIdxInt; d++) {
                            double scaled = srcData[srcBase + d] * (double) invScale;
                            double rounded = Math.rint(scaled);
                            if (rounded < -127.0d) {
                                rounded = -127.0d;
                            } else if (rounded > 127.0d) {
                                rounded = 127.0d;
                            }
                            packed[dstBase + d] = (byte) ((int) rounded);
                        }
                        scaleBuf.clear();
                        scaleBuf.putFloat(scale);
                        System.arraycopy(scaleBuf.array(), 0, packed, dstBase + dIdxInt, 4);
                    }
                }
            } finally {
                if (closeFpFloat && !fpFloat.wasClosed()) {
                    fpFloat.close();
                }
            }
        }

        INDArray tmp = Nd4j.create(packed, packedInt8Cache.shape(), dstDtype);
        try {
            packedInt8Cache.assign(tmp);
            packedInt8Cache.syncToDevice();
        } finally {
            if (!tmp.wasClosed()) {
                tmp.close();
            }
        }
        return rowsToRebuild;
    }

    /**
     * After a prefix-cache restore or rewind, rebuild every derived DSA indexer key cache present in
     * {@code stateBuffers} from {@code restoredFpKeysByCacheName} when available, or scrub/trim stale
     * rows so cross-session keys can never contaminate sparse attention screening.
     */
    public static RebuildSummary invalidateOrRebuildDsaIndexerCaches(
            Map<String, INDArray> stateBuffers,
            Map<String, INDArray> restoredFpKeysByCacheName,
            int validTokenCount,
            boolean scrubWhenNoFpSource) {
        if (stateBuffers == null || stateBuffers.isEmpty()) {
            return new RebuildSummary(0, 0, 0, 0);
        }
        int rebuiltLayers = 0;
        int scrubbedLayers = 0;
        int trimmedTailLayers = 0;
        int rebuiltRows = 0;

        for (Map.Entry<String, INDArray> entry : stateBuffers.entrySet()) {
            String name = entry.getKey();
            INDArray cache = entry.getValue();
            if (!isDsaIndexerCacheName(name) || cache == null || cache.wasClosed() || cache.rank() != 3) {
                continue;
            }
            INDArray fpSource = restoredFpKeysByCacheName != null ? restoredFpKeysByCacheName.get(name) : null;
            if (fpSource != null && !fpSource.wasClosed() && fpSource.rank() == 3) {
                DataType dt = cache.dataType();
                if (dt == DataType.INT8 || dt == DataType.UINT8) {
                    int rows = rebuildPackedInt8DsaIndexerCache(fpSource, cache, validTokenCount);
                    rebuiltLayers++;
                    rebuiltRows += rows;
                    if (rows < cache.size(1)) {
                        trimmedTailLayers++;
                    }
                    continue;
                }
                int rows = (int) Math.max(0L, Math.min(validTokenCount, Math.min(fpSource.size(1), cache.size(1))));
                if (rows > 0) {
                    INDArray srcSlice = fpSource.get(NDArrayIndex.all(), NDArrayIndex.interval(0, rows), NDArrayIndex.all());
                    INDArray srcCast = srcSlice.dataType() == dt ? srcSlice : srcSlice.castTo(dt);
                    boolean closeCast = srcCast != srcSlice;
                    try {
                        cache.get(NDArrayIndex.all(), NDArrayIndex.interval(0, rows), NDArrayIndex.all()).assign(srcCast);
                    } finally {
                        if (closeCast && !srcCast.wasClosed()) {
                            srcCast.close();
                        }
                    }
                }
                if (rows < cache.size(1)) {
                    cache.get(NDArrayIndex.all(), NDArrayIndex.interval(rows, cache.size(1)), NDArrayIndex.all()).assign(0);
                    trimmedTailLayers++;
                }
                cache.syncToDevice();
                rebuiltLayers++;
                rebuiltRows += rows;
            } else if (scrubWhenNoFpSource || validTokenCount <= 0) {
                cache.assign(0);
                cache.syncToDevice();
                scrubbedLayers++;
            } else if (trimSingleBufferTail(cache, validTokenCount, -1)) {
                cache.syncToDevice();
                trimmedTailLayers++;
            }
        }
        return new RebuildSummary(rebuiltLayers, scrubbedLayers, trimmedTailLayers, rebuiltRows);
    }
}
