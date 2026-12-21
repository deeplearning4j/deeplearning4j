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
import lombok.Setter;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PagedKvAppend;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

/**
 * Paged KV cache for efficient memory management during autoregressive generation.
 *
 * <p>Instead of pre-allocating dense [batch, maxSeqLen, heads, headDim] buffers per sequence,
 * this cache uses fixed-size blocks that are allocated on demand from a shared pool.
 * Each sequence maintains a page table mapping logical block indices to physical blocks.</p>
 *
 * <h2>Block layout</h2>
 * <p>Each block stores {@code blockSize} token positions for all KV heads:
 * {@code [blockSize, numKvHeads, headDim]} for both key and value.
 * The block pool is a single pre-allocated tensor:
 * {@code [numBlocks, blockSize, numKvHeads, headDim]} for keys and values separately.</p>
 *
 * <h2>Page table</h2>
 * <p>Each sequence has an {@code int[]} mapping logical block index → physical block ID.
 * Logical block 0 covers tokens 0..blockSize-1, block 1 covers blockSize..2*blockSize-1, etc.
 * The attention kernel uses this table to gather K/V from scattered physical blocks.</p>
 *
 * <h2>Native append path</h2>
 * <p>Appends route through the batched native {@code paged_kv_append} op: one kernel
 * scatter per append instead of per-token view/assign dispatches. Only the page-table
 * bookkeeping (block allocation) stays on the host. Inputs are normalized to a
 * C-contiguous [1, newLen, numKvHeads, headDim] view before the op call.</p>
 *
 * <h2>Slack pool</h2>
 * <p>Recently freed blocks are kept in a small {@link #reservedBlocks} band (analogous to
 * kvcached's reserved-page list) and are reused first, improving device cache locality for
 * the hot free/alloc churn of continuous batching. Overflow beyond
 * {@link #reservedBlockLimit} spills to the general LIFO free list. Reserved blocks still
 * count as free capacity in {@link #getNumFreeBlocks()}.</p>
 *
 * <h2>Shared blocks (zero-copy prefix sharing)</h2>
 * <p>Physical blocks carry a reference count. {@link #sharePrefixBlocks(int, int, int)}
 * points a destination sequence's leading page-table entries at a source sequence's
 * physical blocks without copying any data. Freeing a sequence decrements counts; a block
 * only returns to the free pool when its count reaches zero. This is the substrate for
 * cross-request prefix sharing and O(1) beam forks.</p>
 *
 * <h2>Benefits</h2>
 * <ul>
 *   <li>No per-sequence pre-allocation of maxSeqLen — blocks allocated as tokens arrive</li>
 *   <li>Finished sequences return blocks to the pool — immediate reuse without copying</li>
 *   <li>Slot reassignment for continuous batching is O(1) — just swap page tables</li>
 *   <li>Memory fragmentation is bounded by block size (typically 64 tokens)</li>
 * </ul>
 *
 * @author Eclipse Deeplearning4j Contributors
 */
@Slf4j
public class PagedKVCache implements AutoCloseable {

    /** Default block size (tokens per block). Trades granularity vs overhead. */
    public static final int DEFAULT_BLOCK_SIZE = 64;

    /** Default limit on the reserved (slack) block band. 0 disables the band. */
    public static final int DEFAULT_RESERVED_BLOCK_LIMIT = 32;

    @Getter private final int blockSize;
    @Getter private final int numKvHeads;
    @Getter private final int headDim;
    @Getter private final int maxBatchSize;
    @Getter private final int numBlocks;
    @Getter private final DataType dataType;

    // Block pool: pre-allocated GPU tensors holding all blocks
    // Shape: [numBlocks, blockSize, numKvHeads, headDim] (null when activeQuantFormat != null)
    @Getter private final INDArray keyBlockPool;
    @Getter private final INDArray valueBlockPool;

    // Active quantized KV pools (non-null when activeQuantFormat != null; 2x-4x smaller VRAM):
    // quantizedKeyPool/quantizedValuePool: [numBlocks, blockSize, numKvHeads, rowCodeBytes] INT8
    // quantizedKeyScales/quantizedValueScales: [numBlocks, blockSize, numKvHeads] FLOAT32
    @Getter private final QuantizedPagedKVCache.QuantFormat activeQuantFormat;
    @Getter private final int activeRowCodeBytes;
    @Getter private final INDArray quantizedKeyPool;
    @Getter private final INDArray quantizedValuePool;
    @Getter private final INDArray quantizedKeyScales;
    @Getter private final INDArray quantizedValueScales;

    /** Transient FP working pools + remapped page table for active quantized paged attention. */
    @Getter
    public static final class WorkingPoolView implements AutoCloseable {
        private final INDArray keyPool;
        private final INDArray valuePool;
        private final int[][] remappedPageTables;
        private final int uniqueBlockCount;

        WorkingPoolView(INDArray keyPool, INDArray valuePool, int[][] remappedPageTables, int uniqueBlockCount) {
            this.keyPool = keyPool;
            this.valuePool = valuePool;
            this.remappedPageTables = remappedPageTables;
            this.uniqueBlockCount = uniqueBlockCount;
        }

        @Override
        public void close() {
            if (keyPool != null && !keyPool.wasClosed()) keyPool.close();
            if (valuePool != null && !valuePool.wasClosed()) valuePool.close();
        }
    }

    /** Owned snapshot of one sequence's KV blocks for PD-disaggregated cross-engine transfer. */
    @Getter
    public static final class SlotKvSnapshot implements AutoCloseable {
        private final int seqLength;
        private final int blockSize;
        private final int numKvHeads;
        private final int headDim;
        private final DataType dataType;
        private final QuantizedPagedKVCache.QuantFormat quantFormat;
        private final INDArray keyBlocks;      // [numAllocatedBlocks, blockSize, numKvHeads, headDim or rowCodeBytes]
        private final INDArray valueBlocks;
        private final INDArray keyScales;      // null when unquantized; [numAllocatedBlocks, blockSize, numKvHeads]
        private final INDArray valueScales;

        SlotKvSnapshot(int seqLength, int blockSize, int numKvHeads, int headDim, DataType dataType,
                       QuantizedPagedKVCache.QuantFormat quantFormat,
                       INDArray keyBlocks, INDArray valueBlocks, INDArray keyScales, INDArray valueScales) {
            this.seqLength = seqLength;
            this.blockSize = blockSize;
            this.numKvHeads = numKvHeads;
            this.headDim = headDim;
            this.dataType = dataType;
            this.quantFormat = quantFormat;
            this.keyBlocks = keyBlocks;
            this.valueBlocks = valueBlocks;
            this.keyScales = keyScales;
            this.valueScales = valueScales;
        }

        public int getNumBlocks() {
            return keyBlocks == null ? 0 : (int) keyBlocks.size(0);
        }

        public long getPayloadBytes() {
            long bytes = 0L;
            if (keyBlocks != null) bytes += keyBlocks.length() * keyBlocks.dataType().width();
            if (valueBlocks != null) bytes += valueBlocks.length() * valueBlocks.dataType().width();
            if (keyScales != null) bytes += keyScales.length() * keyScales.dataType().width();
            if (valueScales != null) bytes += valueScales.length() * valueScales.dataType().width();
            return bytes;
        }

        @Override
        public void close() {
            if (keyBlocks != null && !keyBlocks.wasClosed()) keyBlocks.close();
            if (valueBlocks != null && !valueBlocks.wasClosed()) valueBlocks.close();
            if (keyScales != null && !keyScales.wasClosed()) keyScales.close();
            if (valueScales != null && !valueScales.wasClosed()) valueScales.close();
        }
    }

    // Free block IDs (LIFO for cache locality)
    protected final Deque<Integer> freeBlocks;

    // Recently-freed blocks kept hot for immediate reuse (slack band). Invariant:
    // a block is in freeBlocks or reservedBlocks if and only if refCounts[id] == 0.
    protected final Deque<Integer> reservedBlocks;

    /**
     * Limit on {@link #reservedBlocks} size; overflow drains oldest entries into
     * {@link #freeBlocks}. Settable at runtime.
     */
    @Getter @Setter
    private int reservedBlockLimit = DEFAULT_RESERVED_BLOCK_LIMIT;

    // Reference counts per physical block. 0 = free (or resident evictable prefix), >= 1 = owned by one or more
    // sequences (multi-owner only through sharePrefixBlocks or attachCachedPrefix).
    private final int[] refCounts;

    // Persistent cross-request Radix/APC prefix block cache (survives idle gaps until LRU eviction).
    private final Map<Long, Integer> prefixHashToBlock = new HashMap<>();
    private final long[] blockPrefixHashes;
    private final LinkedHashMap<Integer, Long> evictablePrefixBlocks = new LinkedHashMap<>(16, 0.75f, true);
    @Getter @Setter
    private boolean persistentPrefixCacheEnabled = true;

    // Per-sequence page tables: pageTable[seqIdx] = int[] of physical block IDs
    // -1 means no block allocated for that logical position
    protected final int[][] pageTables;

    // Per-sequence current length (number of valid tokens)
    protected final int[] seqLengths;

    // Maximum logical blocks per sequence
    private final int maxBlocksPerSeq;

    // Sequences currently swapped out to host RAM (seqIdx -> saved state, and swapKey -> saved state)
    private final Map<Integer, SwappedSequenceState> swappedSequences = new HashMap<>();
    private final Map<String, SwappedSequenceState> swappedSequencesByKey = new HashMap<>();

    // Optional quantized cold prefix block tier (INT8 / FP8_E4M3 / FP8_E5M2 / INT4 via native KVCacheQuantize)
    @Getter
    @Setter
    private QuantizedPagedKVCache.QuantFormat coldBlockQuantFormat;
    @Getter
    @Setter
    private int maxQuantizedColdBlocks = 256;
    private final LinkedHashMap<Long, QuantizedPrefixBlock> quantizedPrefixBlocks =
            new LinkedHashMap<>(16, 0.75f, true);
    @Getter
    private long quantizedBlockCompressions;
    @Getter
    private long quantizedBlockDecompressions;

    private static final class QuantizedPrefixBlock implements AutoCloseable {
        final INDArray keyCodes;
        final INDArray keyScales;
        final INDArray valCodes;
        final INDArray valScales;
        final QuantizedPagedKVCache.QuantFormat format;

        QuantizedPrefixBlock(INDArray keyCodes, INDArray keyScales,
                             INDArray valCodes, INDArray valScales,
                             QuantizedPagedKVCache.QuantFormat format) {
            this.keyCodes = keyCodes;
            this.keyScales = keyScales;
            this.valCodes = valCodes;
            this.valScales = valScales;
            this.format = format;
        }

        @Override
        public void close() {
            if (keyCodes != null && !keyCodes.wasClosed()) keyCodes.close();
            if (keyScales != null && !keyScales.wasClosed()) keyScales.close();
            if (valCodes != null && !valCodes.wasClosed()) valCodes.close();
            if (valScales != null && !valScales.wasClosed()) valScales.close();
        }
    }

    private static final class SwappedSequenceState {
        final int originalSeqLength;
        final int[] hostBlockKeys;

        SwappedSequenceState(int originalSeqLength, int[] hostBlockKeys) {
            this.originalSeqLength = originalSeqLength;
            this.hostBlockKeys = hostBlockKeys;
        }
    }

    /**
     * Create a paged KV cache.
     *
     * @param maxBatchSize   maximum number of concurrent sequences
     * @param maxSeqLen      maximum sequence length (determines max blocks per sequence)
     * @param numKvHeads     number of KV heads (supports GQA)
     * @param headDim        dimension per head
     * @param blockSize      tokens per block
     * @param dataType       data type for KV tensors
     * @param poolSizeFactor multiplier on total needed blocks for pool headroom (e.g., 1.2)
     */
    public PagedKVCache(int maxBatchSize, int maxSeqLen, int numKvHeads, int headDim,
                        int blockSize, DataType dataType, double poolSizeFactor) {
        this(maxBatchSize, maxSeqLen, numKvHeads, headDim, blockSize, dataType, poolSizeFactor, null);
    }

    /**
     * Create a paged KV cache with optional active-tier KV quantization ({@code INT8}, {@code FP8_E4M3},
     * {@code FP8_E5M2}, {@code INT4}) storing all active blocks in compact 8-bit/4-bit pools (2x-4x
     * smaller VRAM) with per-row FP32 scales.
     */
    public PagedKVCache(int maxBatchSize, int maxSeqLen, int numKvHeads, int headDim,
                        int blockSize, DataType dataType, double poolSizeFactor,
                        QuantizedPagedKVCache.QuantFormat activeQuantFormat) {
        this.blockSize = blockSize;
        this.numKvHeads = numKvHeads;
        this.headDim = headDim;
        this.maxBatchSize = maxBatchSize;
        this.dataType = dataType;
        this.activeQuantFormat = activeQuantFormat;

        this.maxBlocksPerSeq = (maxSeqLen + blockSize - 1) / blockSize;

        // Pool size: enough for all sequences at max length, with headroom
        int minBlocks = maxBatchSize * maxBlocksPerSeq;
        this.numBlocks = (int) Math.ceil(minBlocks * poolSizeFactor);

        if (activeQuantFormat != null) {
            this.activeRowCodeBytes = Math.toIntExact(
                    KVCacheQuantize.rowCodeBytes(activeQuantFormat.getNativeCode(), headDim));
            this.keyBlockPool = null;
            this.valueBlockPool = null;
            INDArray qKeyPool = null;
            INDArray qValPool = null;
            INDArray qKeyScales = null;
            INDArray qValScales = null;
            try {
                qKeyPool = Nd4j.zeros(DataType.INT8, numBlocks, blockSize, numKvHeads, activeRowCodeBytes);
                qValPool = Nd4j.zeros(DataType.INT8, numBlocks, blockSize, numKvHeads, activeRowCodeBytes);
                qKeyScales = Nd4j.zeros(DataType.FLOAT, numBlocks, blockSize, numKvHeads);
                qValScales = Nd4j.zeros(DataType.FLOAT, numBlocks, blockSize, numKvHeads);
            } catch (Throwable t) {
                closeQuietly(qValScales);
                closeQuietly(qKeyScales);
                closeQuietly(qValPool);
                closeQuietly(qKeyPool);
                throw t;
            }
            this.quantizedKeyPool = qKeyPool;
            this.quantizedValuePool = qValPool;
            this.quantizedKeyScales = qKeyScales;
            this.quantizedValueScales = qValScales;
            log.info("PagedKVCache[ACTIVE-QUANT={}]: {} blocks of {}×{}×{} (codeBytes={}), active={} KB vs unquantized={} KB ({}x compression)",
                    activeQuantFormat, numBlocks, blockSize, numKvHeads, headDim, activeRowCodeBytes,
                    getActiveKvMemoryBytes() / 1024L, getUnquantizedKvMemoryBytes() / 1024L,
                    String.format("%.2f", getKvMemoryCompressionRatio()));
        } else {
            this.activeRowCodeBytes = 0;
            this.quantizedKeyPool = null;
            this.quantizedValuePool = null;
            this.quantizedKeyScales = null;
            this.quantizedValueScales = null;
            log.info("PagedKVCache: {} blocks of {}×{}×{} ({} per block), pool total {} MB",
                    numBlocks, blockSize, numKvHeads, headDim,
                    blockSize * numKvHeads * headDim,
                    2L * numBlocks * blockSize * numKvHeads * headDim * dataType.width() / (1024 * 1024));
            // Allocate block pools; release partial allocation on OOM so noarraygc JVMs do not leak VRAM.
            INDArray kPool = null;
            INDArray vPool = null;
            try {
                kPool = Nd4j.zeros(dataType, numBlocks, blockSize, numKvHeads, headDim);
                vPool = Nd4j.zeros(dataType, numBlocks, blockSize, numKvHeads, headDim);
            } catch (Throwable t) {
                closeQuietly(vPool);
                closeQuietly(kPool);
                throw t;
            }
            this.keyBlockPool = kPool;
            this.valueBlockPool = vPool;
        }

        // Initialize free list (all blocks free)
        this.freeBlocks = new ArrayDeque<>(numBlocks);
        for (int i = numBlocks - 1; i >= 0; i--) {
            freeBlocks.push(i);
        }

        this.reservedBlocks = new ArrayDeque<>();
        this.refCounts = new int[numBlocks];
        this.blockPrefixHashes = new long[numBlocks];

        // Initialize page tables
        this.pageTables = new int[maxBatchSize][];
        this.seqLengths = new int[maxBatchSize];
        for (int i = 0; i < maxBatchSize; i++) {
            pageTables[i] = new int[maxBlocksPerSeq];
            Arrays.fill(pageTables[i], -1);
        }
    }

    /** True when the active KV block pool itself is stored quantized (INT8/FP8/INT4). */
    public boolean isActiveQuantized() {
        return activeQuantFormat != null;
    }

    /** Bytes occupied by this layer's active KV pool (quantized codes + scales when active-quantized). */
    public long getActiveKvMemoryBytes() {
        if (activeQuantFormat != null) {
            long codeBytes = 2L * numBlocks * blockSize * numKvHeads * activeRowCodeBytes;
            long scaleBytes = 2L * numBlocks * blockSize * numKvHeads * 4L;
            return codeBytes + scaleBytes;
        }
        return getUnquantizedKvMemoryBytes();
    }

    /** Equivalent unquantized FP byte footprint for this layer's KV pool. */
    public long getUnquantizedKvMemoryBytes() {
        return 2L * numBlocks * blockSize * numKvHeads * headDim * dataType.width();
    }

    /** Effective active KV memory compression ratio (>1.0 when active-quantized). */
    public double getKvMemoryCompressionRatio() {
        long active = getActiveKvMemoryBytes();
        return active > 0L ? (double) getUnquantizedKvMemoryBytes() / (double) active : 1.0;
    }

    /**
     * Create with default block size and 1.2x pool headroom.
     */
    public PagedKVCache(int maxBatchSize, int maxSeqLen, int numKvHeads, int headDim, DataType dataType) {
        this(maxBatchSize, maxSeqLen, numKvHeads, headDim, DEFAULT_BLOCK_SIZE, dataType, 1.2);
    }

    /**
     * Append new KV entries for a sequence.
     *
     * <p>Block allocation is host-side page-table bookkeeping; the token data itself is
     * scattered into the block pools by a single native {@code paged_kv_append} kernel
     * call (one launch per append instead of per-token view/assign dispatches).</p>
     *
     * @param seqIdx   batch index of the sequence
     * @param newKeys  new key tensor [1, newLen, numKvHeads, headDim] or [newLen, numKvHeads, headDim]
     * @param newValues new value tensor (same shape as newKeys)
     */
    public void append(int seqIdx, INDArray newKeys, INDArray newValues) {
        if (seqIdx < 0 || seqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
        }

        long newLen = newKeys.rank() == 4 ? newKeys.size(1) : newKeys.size(0);
        if (newLen == 0) {
            return;
        }
        int startPos = seqLengths[seqIdx];

        // Host-side page-table bookkeeping: allocate any missing blocks up front.
        int startLogicalBlock = startPos / blockSize;
        int endLogicalBlock = (startPos + (int) newLen - 1) / blockSize;
        if (endLogicalBlock >= maxBlocksPerSeq) {
            throw new IllegalStateException("Sequence " + seqIdx + " exceeded max blocks (" + maxBlocksPerSeq + ")");
        }
        for (int logicalBlock = startLogicalBlock; logicalBlock <= endLogicalBlock; logicalBlock++) {
            if (pageTables[seqIdx][logicalBlock] < 0) {
                pageTables[seqIdx][logicalBlock] = allocateBlock();
            }
        }

        // Normalize inputs to contiguous rank-4 [1, newLen, numKvHeads, headDim]:
        // the native kernel indexes flat C-order coordinates.
        boolean[] keysCopied = new boolean[1];
        boolean[] valuesCopied = new boolean[1];
        INDArray keys = normalizeForNativeAppend(newKeys, newLen, keysCopied);
        INDArray values = normalizeForNativeAppend(newValues, newLen, valuesCopied);

        try {
            if (activeQuantFormat != null) {
                appendQuantizedRange(seqIdx, startPos, keys.get(NDArrayIndex.point(0)), values.get(NDArrayIndex.point(0)));
            } else {
                // Single native kernel scatter into both block pools via the page table.
                // The op's output is a view of keyBlockPool (ARRAY_COPY_OFFSET_INPUT_0) —
                // the pools are written in place, no new KV storage is allocated.
                INDArray tablesArg = Nd4j.createFromArray(new int[][]{pageTables[seqIdx]});
                INDArray lensArg = Nd4j.createFromArray(new int[]{startPos});
                try {
                    Nd4j.exec(new PagedKvAppend(keyBlockPool, valueBlockPool, keys, values,
                            tablesArg, lensArg, blockSize));
                } finally {
                    tablesArg.close();
                    lensArg.close();
                }
            }
        } finally {
            // Close only arrays WE created (dup). Reshape views share the caller's
            // buffer — closing those would release the caller's data out from under it.
            if (keysCopied[0]) {
                keys.close();
            }
            if (valuesCopied[0]) {
                values.close();
            }
        }

        seqLengths[seqIdx] += (int) newLen;
    }

    /**
     * Ensure physical blocks are allocated for {@code seqIdx} up to {@code totalTokensNeeded} tokens.
     * Safe for pre-allocating blocks before an in-graph {@link PagedKvAppend}.
     */
    public void ensureBlocksAllocated(int seqIdx, int totalTokensNeeded) {
        if (seqIdx < 0 || seqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
        }
        if (totalTokensNeeded <= 0) {
            return;
        }
        int endLogicalBlock = (totalTokensNeeded - 1) / blockSize;
        if (endLogicalBlock >= maxBlocksPerSeq) {
            throw new IllegalStateException("Sequence " + seqIdx + " exceeded max blocks (" + maxBlocksPerSeq + ")");
        }
        for (int logicalBlock = 0; logicalBlock <= endLogicalBlock; logicalBlock++) {
            if (pageTables[seqIdx][logicalBlock] < 0) {
                pageTables[seqIdx][logicalBlock] = allocateBlock();
            }
        }
    }

    /**
     * Advance a sequence's logical token length after an in-graph {@link PagedKvAppend}
     * wrote {@code delta} tokens into pre-allocated physical blocks.
     */
    public void advanceSequenceLength(int seqIdx, int delta) {
        if (seqIdx < 0 || seqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
        }
        if (delta < 0) {
            throw new IllegalArgumentException("delta must be non-negative: " + delta);
        }
        seqLengths[seqIdx] += delta;
    }

    /**
     * Batched multi-stream KV append: scatters {@code [B, newLen, numKvHeads, headDim]} for all
     * {@code slotIndices} into the shared block pools in a single native {@link PagedKvAppend} launch.
     */
    public void appendBatch(int[] slotIndices, INDArray newKeys, INDArray newValues) {
        if (slotIndices == null || slotIndices.length == 0) {
            return;
        }
        if (newKeys.rank() != 4 || newValues.rank() != 4) {
            throw new IllegalArgumentException("appendBatch inputs must be rank 4 [B, newLen, numKvHeads, headDim]");
        }
        int batch = slotIndices.length;
        if (newKeys.size(0) != batch || newValues.size(0) != batch) {
            throw new IllegalArgumentException("Batch dim mismatch: slotIndices=" + batch
                    + ", keys=" + newKeys.size(0) + ", values=" + newValues.size(0));
        }
        long newLen = newKeys.size(1);
        if (newLen == 0) {
            return;
        }
        if (newValues.size(1) != newLen
                || newKeys.size(2) != numKvHeads || newKeys.size(3) != headDim
                || newValues.size(2) != numKvHeads || newValues.size(3) != headDim) {
            throw new IllegalArgumentException("appendBatch shape mismatch with cache [" + numKvHeads + ", " + headDim + "]");
        }

        int[][] tables = new int[batch][];
        int[] startLens = new int[batch];
        for (int i = 0; i < batch; i++) {
            int seqIdx = slotIndices[i];
            if (seqIdx < 0 || seqIdx >= maxBatchSize) {
                throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
            }
            int startPos = seqLengths[seqIdx];
            ensureBlocksAllocated(seqIdx, startPos + (int) newLen);
            tables[i] = pageTables[seqIdx].clone();
            startLens[i] = startPos;
        }

        boolean keysCopied = false;
        boolean valuesCopied = false;
        INDArray keys = newKeys;
        INDArray values = newValues;
        if (!(keys.ordering() == 'c' && Shape.strideDescendingCAscendingF(keys))) {
            keys = keys.dup('c');
            keysCopied = true;
        }
        if (!(values.ordering() == 'c' && Shape.strideDescendingCAscendingF(values))) {
            values = values.dup('c');
            valuesCopied = true;
        }
        if (keys.dataType() != dataType) {
            INDArray cast = keys.castTo(dataType);
            if (keysCopied) keys.close();
            keys = cast;
            keysCopied = true;
        }
        if (values.dataType() != dataType) {
            INDArray cast = values.castTo(dataType);
            if (valuesCopied) values.close();
            values = cast;
            valuesCopied = true;
        }

        try {
            if (activeQuantFormat != null) {
                for (int i = 0; i < batch; i++) {
                    appendQuantizedRange(slotIndices[i], startLens[i],
                            keys.get(NDArrayIndex.point(i)), values.get(NDArrayIndex.point(i)));
                }
            } else {
                try (INDArray tablesArg = Nd4j.createFromArray(tables);
                     INDArray lensArg = Nd4j.createFromArray(startLens)) {
                    Nd4j.exec(new PagedKvAppend(keyBlockPool, valueBlockPool, keys, values,
                            tablesArg, lensArg, blockSize));
                }
            }
        } finally {
            if (keysCopied) keys.close();
            if (valuesCopied) values.close();
        }

        for (int seqIdx : slotIndices) {
            seqLengths[seqIdx] += (int) newLen;
        }
    }

    /**
     * Copy per-slot page-table rows directly into a flat row-major {@code int[]} buffer of stride
     * {@code maxBlocksPerSeq} without allocating a temporary {@link INDArray}.
     */
    public void copyPageTablesInto(int[] slotIndices, int[] destFlat, int rowStride) {
        if (slotIndices == null || slotIndices.length == 0) {
            return;
        }
        for (int i = 0; i < slotIndices.length; i++) {
            int seqIdx = slotIndices[i];
            if (seqIdx < 0 || seqIdx >= maxBatchSize) {
                throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
            }
            System.arraycopy(pageTables[seqIdx], 0, destFlat, i * rowStride, Math.min(maxBlocksPerSeq, rowStride));
        }
    }

    /**
     * Fast-path batched KV append reusing already-resident bucket-padded {@code pageTables} and
     * {@code preContextLens} tensors (with {@code preContextLens[pad] == -1} for inactive padding
     * lanes, which {@link PagedKvAppend} natively skips). Eliminates per-layer {@code dup('c')}
     * slicing and per-layer {@code tablesArg}/{@code lensArg} allocations + H2D transfers.
     */
    public void appendBatchWithDeviceMetadata(int[] activeSlots,
                                              INDArray bucketKeys,
                                              INDArray bucketValues,
                                              INDArray bucketPageTables,
                                              INDArray bucketPreLens) {
        if (activeSlots == null || activeSlots.length == 0) {
            return;
        }
        int activeCount = activeSlots.length;
        long newLen = bucketKeys.size(1);
        if (newLen == 0) {
            return;
        }
        if (activeQuantFormat != null) {
            INDArray kActive = activeCount == bucketKeys.size(0) ? bucketKeys
                    : bucketKeys.get(NDArrayIndex.interval(0, activeCount), NDArrayIndex.all(),
                            NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray vActive = activeCount == bucketValues.size(0) ? bucketValues
                    : bucketValues.get(NDArrayIndex.interval(0, activeCount), NDArrayIndex.all(),
                            NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            try {
                appendBatch(activeSlots, kActive, vActive);
            } finally {
                if (kActive != bucketKeys) kActive.close();
                if (vActive != bucketValues) vActive.close();
            }
            return;
        }
        for (int i = 0; i < activeCount; i++) {
            int seqIdx = activeSlots[i];
            if (seqIdx < 0 || seqIdx >= maxBatchSize) {
                throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
            }
            ensureBlocksAllocated(seqIdx, seqLengths[seqIdx] + (int) newLen);
        }

        boolean keysCopied = false;
        boolean valuesCopied = false;
        INDArray keys = bucketKeys;
        INDArray values = bucketValues;
        if (!(keys.ordering() == 'c' && Shape.strideDescendingCAscendingF(keys))) {
            keys = keys.dup('c');
            keysCopied = true;
        }
        if (!(values.ordering() == 'c' && Shape.strideDescendingCAscendingF(values))) {
            values = values.dup('c');
            valuesCopied = true;
        }
        if (keys.dataType() != dataType) {
            INDArray cast = keys.castTo(dataType);
            if (keysCopied) keys.close();
            keys = cast;
            keysCopied = true;
        }
        if (values.dataType() != dataType) {
            INDArray cast = values.castTo(dataType);
            if (valuesCopied) values.close();
            values = cast;
            valuesCopied = true;
        }
        try {
            Nd4j.exec(new PagedKvAppend(keyBlockPool, valueBlockPool, keys, values,
                    bucketPageTables, bucketPreLens, blockSize));
        } finally {
            if (keysCopied) keys.close();
            if (valuesCopied) values.close();
        }
        for (int seqIdx : activeSlots) {
            seqLengths[seqIdx] += (int) newLen;
        }
    }

    /**
     * Deterministically roll back {@code seqIdx} to {@code targetSeqLen} (for pipelined decode
     * overrun rollback or speculative rejection), freeing any trailing physical blocks beyond
     * {@code ceil(targetSeqLen / blockSize)}.
     *
     * @return number of trailing physical blocks freed
     */
    public int rollbackSequence(int seqIdx, int targetSeqLen) {
        if (seqIdx < 0 || seqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
        }
        if (targetSeqLen < 0 || targetSeqLen > seqLengths[seqIdx]) {
            throw new IllegalArgumentException("Invalid rollback targetSeqLen=" + targetSeqLen
                    + " for current seqLength=" + seqLengths[seqIdx]);
        }
        int keepBlocks = targetSeqLen == 0 ? 0 : ((targetSeqLen - 1) / blockSize) + 1;
        int freed = 0;
        for (int b = keepBlocks; b < maxBlocksPerSeq; b++) {
            int phys = pageTables[seqIdx][b];
            if (phys >= 0) {
                freeBlock(phys);
                pageTables[seqIdx][b] = -1;
                freed++;
            }
        }
        seqLengths[seqIdx] = targetSeqLen;
        return freed;
    }

    /**
     * Build a padded 2D page-table tensor {@code [slotIndices.length, maxBlocksPerSeq]} for an
     * arbitrary active subset of slots (supports non-contiguous continuous-batching slots).
     */
    public INDArray getPageTablesForSlots(int[] slotIndices) {
        int[][] tables = new int[slotIndices.length][];
        for (int i = 0; i < slotIndices.length; i++) {
            tables[i] = pageTables[slotIndices[i]].clone();
        }
        return Nd4j.createFromArray(tables);
    }

    /**
     * Build a 1D context-length tensor {@code [slotIndices.length]} for an arbitrary active subset of slots.
     */
    public INDArray getContextLengthsForSlots(int[] slotIndices) {
        int[] lens = new int[slotIndices.length];
        for (int i = 0; i < slotIndices.length; i++) {
            lens[i] = seqLengths[slotIndices[i]];
        }
        return Nd4j.createFromArray(lens);
    }

    /** Maximum number of logical blocks per sequence supported by this cache. */
    public int getMaxBlocksPerSeq() {
        return maxBlocksPerSeq;
    }

    /**
     * Normalize an input tensor to a C-contiguous [1, newLen, numKvHeads, headDim] view
     * suitable for the native append kernel. Sets {@code copiedOut[0]} to true only when
     * a NEW buffer was materialized (dup) and is safe to close after the op runs.
     */
    private INDArray normalizeForNativeAppend(INDArray arr, long newLen, boolean[] copiedOut) {
        copiedOut[0] = false;
        if (arr.rank() != 3 && arr.rank() != 4) {
            throw new IllegalArgumentException("append inputs must be rank 3 or 4, got rank " + arr.rank());
        }
        if (arr.rank() == 4 && arr.size(0) != 1) {
            throw new IllegalArgumentException(
                    "append inputs are single-sequence; got batch dim " + arr.size(0));
        }
        if (arr.size(arr.rank() - 2) != numKvHeads || arr.size(arr.rank() - 1) != headDim) {
            throw new IllegalArgumentException("append input tail dims [" + arr.size(arr.rank() - 2)
                    + ", " + arr.size(arr.rank() - 1) + "] do not match cache [" + numKvHeads + ", " + headDim + "]");
        }

        INDArray out = arr;
        if (!(out.ordering() == 'c' && Shape.strideDescendingCAscendingF(out))) {
            // Non-contiguous (permute/slice views): materialize a C-order copy
            out = out.dup('c');
            copiedOut[0] = true;
        }
        if (out.rank() == 3) {
            // Contiguous reshape is a view — never close it (shares the source buffer)
            out = out.reshape(1, newLen, numKvHeads, headDim);
        }
        return out;
    }

    /**
     * Free all blocks for a sequence, returning them to the pool.
     * Call when a sequence finishes generation.
     *
     * <p>Shared blocks (reference count &gt; 1) are not released to the free pool; only the
     * reference count is decremented. See {@link #sharePrefixBlocks(int, int, int)}.</p>
     *
     * @param seqIdx batch index of the finished sequence
     */
    public void freeSequence(int seqIdx) {
        if (seqIdx < 0 || seqIdx >= maxBatchSize) return;

        for (int b = 0; b < maxBlocksPerSeq; b++) {
            int blockId = pageTables[seqIdx][b];
            if (blockId >= 0) {
                freeBlock(blockId);
                pageTables[seqIdx][b] = -1;
            }
        }
        seqLengths[seqIdx] = 0;
        swappedSequences.remove(seqIdx);
    }

    /**
     * Swap an entire sequence's KV blocks out of GPU VRAM into host-only CPU memory
     * ({@code vLLM}-style {@code swap_out}), immediately freeing all of its physical GPU
     * blocks back into the shared pool for other active sequences.
     *
     * @param seqIdx    sequence batch index to swap out
     * @param offloader host-only CPU offloader storing the swapped blocks
     * @return number of physical GPU blocks freed
     */
    public int swapOutSequence(int seqIdx, KVCacheHostOffloader offloader) {
        if (seqIdx < 0 || seqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
        }
        if (offloader == null) {
            throw new IllegalArgumentException("offloader must not be null");
        }
        if (swappedSequences.containsKey(seqIdx)) {
            throw new IllegalStateException("Sequence " + seqIdx + " is already swapped out to host");
        }
        int numAllocated = getNumAllocatedBlocks(seqIdx);
        int seqLen = seqLengths[seqIdx];
        if (numAllocated == 0) {
            return 0;
        }

        int[] hostKeys = new int[numAllocated];
        int copied = 0;
        try {
            for (int b = 0; b < numAllocated; b++) {
                int physBlockId = pageTables[seqIdx][b];
                int hostKey = offloader.allocateHostKey();
                INDArray gpuKey = keyBlockPool.get(
                        NDArrayIndex.point(physBlockId), NDArrayIndex.all(),
                        NDArrayIndex.all(), NDArrayIndex.all());
                INDArray gpuVal = valueBlockPool.get(
                        NDArrayIndex.point(physBlockId), NDArrayIndex.all(),
                        NDArrayIndex.all(), NDArrayIndex.all());
                offloader.evictBlock(hostKey, gpuKey, gpuVal);
                hostKeys[b] = hostKey;
                copied++;
            }
        } catch (RuntimeException | Error ex) {
            for (int i = 0; i < copied; i++) {
                offloader.releaseBlock(hostKeys[i]);
            }
            throw ex;
        }

        // Only release physical GPU blocks after every block has been safely copied to host
        for (int b = 0; b < numAllocated; b++) {
            int physBlockId = pageTables[seqIdx][b];
            freeBlock(physBlockId);
            pageTables[seqIdx][b] = -1;
        }
        seqLengths[seqIdx] = 0;
        swappedSequences.put(seqIdx, new SwappedSequenceState(seqLen, hostKeys));
        return numAllocated;
    }

    /**
     * Asynchronously prefetch a swapped-out sequence's host blocks so they are warm in CPU
     * cache before {@link #swapInSequence(int, KVCacheHostOffloader)}.
     *
     * @return future completing with the number of blocks prefetched
     */
    public CompletableFuture<Integer> prefetchSwappedSequenceAsync(int seqIdx, KVCacheHostOffloader offloader) {
        SwappedSequenceState state = swappedSequences.get(seqIdx);
        if (state == null) {
            return CompletableFuture.completedFuture(0);
        }
        CompletableFuture<?>[] futures = new CompletableFuture<?>[state.hostBlockKeys.length];
        for (int i = 0; i < state.hostBlockKeys.length; i++) {
            futures[i] = offloader.prefetchBlockAsync(state.hostBlockKeys[i]);
        }
        return CompletableFuture.allOf(futures).thenApply(v -> state.hostBlockKeys.length);
    }

    /**
     * Swap a previously swapped-out sequence back from host-only CPU memory into freshly
     * allocated physical GPU blocks ({@code vLLM}-style {@code swap_in}), remapping its
     * page table cleanly and releasing its host buffers.
     *
     * @param seqIdx    sequence batch index to restore
     * @param offloader host offloader holding the swapped blocks
     * @return number of physical GPU blocks allocated and restored
     */
    public int swapInSequence(int seqIdx, KVCacheHostOffloader offloader) {
        if (seqIdx < 0 || seqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
        }
        if (offloader == null) {
            throw new IllegalArgumentException("offloader must not be null");
        }
        SwappedSequenceState state = swappedSequences.get(seqIdx);
        if (state == null) {
            throw new IllegalStateException("Sequence " + seqIdx + " is not swapped out");
        }
        if (getNumAllocatedBlocks(seqIdx) > 0) {
            throw new IllegalStateException("Sequence " + seqIdx + " already has active GPU blocks");
        }
        int needed = state.hostBlockKeys.length;
        if (getNumFreeBlocks() < needed) {
            throw new IllegalStateException("PagedKVCache: insufficient free GPU blocks to swap in sequence "
                    + seqIdx + " (need " + needed + ", free " + getNumFreeBlocks() + ")");
        }

        int[] newPhysicalIds = new int[needed];
        int allocated = 0;
        try {
            for (int b = 0; b < needed; b++) {
                newPhysicalIds[b] = allocateBlock();
                allocated++;
            }
            for (int b = 0; b < needed; b++) {
                int physBlockId = newPhysicalIds[b];
                INDArray dstKey = keyBlockPool.get(
                        NDArrayIndex.point(physBlockId), NDArrayIndex.all(),
                        NDArrayIndex.all(), NDArrayIndex.all());
                INDArray dstVal = valueBlockPool.get(
                        NDArrayIndex.point(physBlockId), NDArrayIndex.all(),
                        NDArrayIndex.all(), NDArrayIndex.all());
                boolean copied = offloader.copyBlockToGpu(state.hostBlockKeys[b], dstKey, dstVal);
                if (!copied) {
                    throw new IllegalStateException("Host block " + state.hostBlockKeys[b]
                            + " for swapped sequence " + seqIdx + " was evicted from host pool");
                }
            }
        } catch (RuntimeException | Error ex) {
            for (int b = 0; b < allocated; b++) {
                freeBlock(newPhysicalIds[b]);
            }
            throw ex;
        }

        for (int b = 0; b < needed; b++) {
            pageTables[seqIdx][b] = newPhysicalIds[b];
            offloader.releaseBlock(state.hostBlockKeys[b]);
        }
        seqLengths[seqIdx] = state.originalSeqLength;
        swappedSequences.remove(seqIdx);
        return needed;
    }

    /** Returns true if the given sequence is currently swapped out to host memory. */
    public boolean isSequenceSwappedOut(int seqIdx) {
        return swappedSequences.containsKey(seqIdx);
    }

    /** Returns the saved token length of a swapped-out sequence (or 0 if not swapped out). */
    public int getSwappedSequenceLength(int seqIdx) {
        SwappedSequenceState state = swappedSequences.get(seqIdx);
        return state != null ? state.originalSeqLength : 0;
    }

    /**
     * Swap out {@code seqIdx}'s physical GPU blocks into host RAM keyed by an arbitrary request
     * identifier {@code swapKey}, allowing the sequence to resume later into ANY free slot index.
     */
    public int swapOutSequence(int seqIdx, String swapKey, KVCacheHostOffloader offloader) {
        if (seqIdx < 0 || seqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
        }
        if (swapKey == null || swapKey.isBlank()) {
            throw new IllegalArgumentException("swapKey must not be blank");
        }
        if (offloader == null) {
            throw new IllegalArgumentException("offloader must not be null");
        }
        if (swappedSequencesByKey.containsKey(swapKey)) {
            throw new IllegalStateException("Swap key already exists: " + swapKey);
        }
        int numAllocated = getNumAllocatedBlocks(seqIdx);
        int seqLen = seqLengths[seqIdx];
        if (numAllocated == 0) {
            return 0;
        }
        int[] hostKeys = new int[numAllocated];
        int copied = 0;
        try {
            for (int b = 0; b < numAllocated; b++) {
                int physBlockId = pageTables[seqIdx][b];
                int hostKey = offloader.allocateHostKey();
                INDArray gpuKey = keyBlockPool.get(
                        NDArrayIndex.point(physBlockId), NDArrayIndex.all(),
                        NDArrayIndex.all(), NDArrayIndex.all());
                INDArray gpuVal = valueBlockPool.get(
                        NDArrayIndex.point(physBlockId), NDArrayIndex.all(),
                        NDArrayIndex.all(), NDArrayIndex.all());
                offloader.evictBlock(hostKey, gpuKey, gpuVal);
                hostKeys[b] = hostKey;
                copied++;
            }
        } catch (RuntimeException | Error ex) {
            for (int i = 0; i < copied; i++) {
                offloader.releaseBlock(hostKeys[i]);
            }
            throw ex;
        }
        for (int b = 0; b < numAllocated; b++) {
            int physBlockId = pageTables[seqIdx][b];
            freeBlock(physBlockId);
            pageTables[seqIdx][b] = -1;
        }
        seqLengths[seqIdx] = 0;
        swappedSequencesByKey.put(swapKey, new SwappedSequenceState(seqLen, hostKeys));
        return numAllocated;
    }

    /** Asynchronously prefetch host blocks stored under {@code swapKey}. */
    public CompletableFuture<Integer> prefetchSwappedSequenceAsync(String swapKey, KVCacheHostOffloader offloader) {
        SwappedSequenceState state = swappedSequencesByKey.get(swapKey);
        if (state == null || offloader == null) {
            return CompletableFuture.completedFuture(0);
        }
        CompletableFuture<?>[] futures = new CompletableFuture<?>[state.hostBlockKeys.length];
        for (int i = 0; i < state.hostBlockKeys.length; i++) {
            futures[i] = offloader.prefetchBlockAsync(state.hostBlockKeys[i]);
        }
        return CompletableFuture.allOf(futures).thenApply(v -> state.hostBlockKeys.length);
    }

    /**
     * Restore host-swapped blocks keyed by {@code swapKey} into {@code targetSeqIdx}'s freshly
     * allocated physical GPU blocks, releasing the host buffers on success.
     */
    public int swapInSequence(String swapKey, int targetSeqIdx, KVCacheHostOffloader offloader) {
        if (targetSeqIdx < 0 || targetSeqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("targetSeqIdx out of range: " + targetSeqIdx);
        }
        if (offloader == null) {
            throw new IllegalArgumentException("offloader must not be null");
        }
        SwappedSequenceState state = swappedSequencesByKey.get(swapKey);
        if (state == null) {
            throw new IllegalStateException("Swap key not found: " + swapKey);
        }
        if (getNumAllocatedBlocks(targetSeqIdx) > 0) {
            throw new IllegalStateException("Target sequence " + targetSeqIdx + " already has active GPU blocks");
        }
        int needed = state.hostBlockKeys.length;
        if (getNumFreeBlocks() < needed) {
            throw new IllegalStateException("PagedKVCache: insufficient free GPU blocks to swap in "
                    + swapKey + " (need " + needed + ", free " + getNumFreeBlocks() + ")");
        }
        int[] newPhysicalIds = new int[needed];
        int allocated = 0;
        try {
            for (int b = 0; b < needed; b++) {
                newPhysicalIds[b] = allocateBlock();
                allocated++;
            }
            for (int b = 0; b < needed; b++) {
                int physBlockId = newPhysicalIds[b];
                INDArray dstKey = keyBlockPool.get(
                        NDArrayIndex.point(physBlockId), NDArrayIndex.all(),
                        NDArrayIndex.all(), NDArrayIndex.all());
                INDArray dstVal = valueBlockPool.get(
                        NDArrayIndex.point(physBlockId), NDArrayIndex.all(),
                        NDArrayIndex.all(), NDArrayIndex.all());
                boolean copied = offloader.copyBlockToGpu(state.hostBlockKeys[b], dstKey, dstVal);
                if (!copied) {
                    throw new IllegalStateException("Host block " + state.hostBlockKeys[b]
                            + " for swapped key " + swapKey + " was evicted from host pool");
                }
            }
        } catch (RuntimeException | Error ex) {
            for (int b = 0; b < allocated; b++) {
                freeBlock(newPhysicalIds[b]);
            }
            throw ex;
        }
        for (int b = 0; b < needed; b++) {
            pageTables[targetSeqIdx][b] = newPhysicalIds[b];
            offloader.releaseBlock(state.hostBlockKeys[b]);
        }
        seqLengths[targetSeqIdx] = state.originalSeqLength;
        swappedSequencesByKey.remove(swapKey);
        return needed;
    }

    /** Release host blocks for a swapped-out request that was cancelled or expired before resuming. */
    public void discardSwappedSequence(String swapKey, KVCacheHostOffloader offloader) {
        SwappedSequenceState state = swappedSequencesByKey.remove(swapKey);
        if (state != null && offloader != null) {
            for (int hostKey : state.hostBlockKeys) {
                offloader.releaseBlock(hostKey);
            }
        }
    }

    /** Returns true if {@code swapKey} currently has KV blocks swapped out to host RAM. */
    public boolean isSwappedOut(String swapKey) {
        return swappedSequencesByKey.containsKey(swapKey);
    }

    /** Returns the number of physical blocks required to swap {@code swapKey} back in (0 if absent). */
    public int getSwappedBlockCount(String swapKey) {
        SwappedSequenceState state = swappedSequencesByKey.get(swapKey);
        return state != null ? state.hostBlockKeys.length : 0;
    }

    /**
     * Gather the logical key tensor {@code [seqLen, numKvHeads, headDim]} for an active sequence
     * by reading its physical blocks according to its page table.
     */
    public INDArray gatherKeys(int seqIdx) {
        return activeQuantFormat != null
                ? gatherQuantizedFromPool(seqIdx, quantizedKeyPool, quantizedKeyScales)
                : gatherFromPool(seqIdx, keyBlockPool);
    }

    /**
     * Gather the logical value tensor {@code [seqLen, numKvHeads, headDim]} for an active sequence
     * by reading its physical blocks according to its page table.
     */
    public INDArray gatherValues(int seqIdx) {
        return activeQuantFormat != null
                ? gatherQuantizedFromPool(seqIdx, quantizedValuePool, quantizedValueScales)
                : gatherFromPool(seqIdx, valueBlockPool);
    }

    private INDArray gatherQuantizedFromPool(int seqIdx, INDArray qPool, INDArray scalePool) {
        if (seqIdx < 0 || seqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
        }
        int len = seqLengths[seqIdx];
        INDArray out = Nd4j.createUninitialized(dataType, len, numKvHeads, headDim);
        if (len == 0) {
            return out;
        }
        int pos = 0;
        int logicalBlock = 0;
        while (pos < len) {
            int physBlock = pageTables[seqIdx][logicalBlock];
            if (physBlock < 0) {
                out.close();
                throw new IllegalStateException("Missing physical block for seq " + seqIdx
                        + " logical block " + logicalBlock);
            }
            int take = Math.min(blockSize, len - pos);
            INDArray qSlice = qPool.get(NDArrayIndex.point(physBlock), NDArrayIndex.interval(0, take),
                    NDArrayIndex.all(), NDArrayIndex.all());
            INDArray sSlice = scalePool.get(NDArrayIndex.point(physBlock), NDArrayIndex.interval(0, take),
                    NDArrayIndex.all());
            INDArray[] deq = Nd4j.exec(new KVCacheDequantize(
                    qSlice, sSlice, activeQuantFormat.getNativeCode(), headDim));
            try {
                INDArray src = deq[0].dataType() == dataType ? deq[0] : deq[0].castTo(dataType);
                try {
                    out.get(NDArrayIndex.interval(pos, pos + take), NDArrayIndex.all(), NDArrayIndex.all()).assign(src);
                } finally {
                    if (src != deq[0] && !src.wasClosed()) src.close();
                }
            } finally {
                for (INDArray a : deq) if (a != null && !a.wasClosed()) a.close();
            }
            pos += take;
            logicalBlock++;
        }
        return out;
    }

    private INDArray gatherFromPool(int seqIdx, INDArray pool) {
        if (seqIdx < 0 || seqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
        }
        int len = seqLengths[seqIdx];
        INDArray out = Nd4j.createUninitialized(dataType, len, numKvHeads, headDim);
        if (len == 0) {
            return out;
        }
        int pos = 0;
        int logicalBlock = 0;
        while (pos < len) {
            int physBlock = pageTables[seqIdx][logicalBlock];
            if (physBlock < 0) {
                out.close();
                throw new IllegalStateException("Missing physical block for seq " + seqIdx
                        + " logical block " + logicalBlock);
            }
            int take = Math.min(blockSize, len - pos);
            INDArray src = pool.get(
                    NDArrayIndex.point(physBlock),
                    NDArrayIndex.interval(0, take),
                    NDArrayIndex.all(),
                    NDArrayIndex.all());
            INDArray dst = out.get(
                    NDArrayIndex.interval(pos, pos + take),
                    NDArrayIndex.all(),
                    NDArrayIndex.all());
            dst.assign(src);
            pos += take;
            logicalBlock++;
        }
        return out;
    }

    /**
     * Package-private helper for {@link TieredKVCacheManager}: detach a single physical block from
     * its owning page-table slot (returning {@code int[]{seqIdx, logicalBlockIdx}} or null if
     * unowned/shared) and free the physical GPU block back to the pool.
     */
    int[] detachAndFreeSingleBlock(int physicalBlockId) {
        if (physicalBlockId < 0 || physicalBlockId >= numBlocks || refCounts[physicalBlockId] != 1) {
            return null;
        }
        for (int s = 0; s < maxBatchSize; s++) {
            for (int b = 0; b < maxBlocksPerSeq; b++) {
                if (pageTables[s][b] == physicalBlockId) {
                    pageTables[s][b] = -1;
                    freeBlock(physicalBlockId);
                    return new int[]{s, b};
                }
            }
        }
        return null;
    }

    /**
     * Package-private helper for {@link TieredKVCacheManager}: allocate a fresh physical GPU block
     * and bind it to {@code pageTables[seqIdx][logicalBlockIdx]}.
     */
    int allocateAndBindBlock(int seqIdx, int logicalBlockIdx) {
        int newPhysId = allocateBlock();
        if (seqIdx >= 0 && seqIdx < maxBatchSize && logicalBlockIdx >= 0 && logicalBlockIdx < maxBlocksPerSeq) {
            pageTables[seqIdx][logicalBlockIdx] = newPhysId;
        }
        return newPhysId;
    }

    /**
     * Evict the oldest {@code numBlocksToEvict} physical blocks from a sequence and shift
     * the remaining page-table entries down so logical position 0 stays the oldest surviving
     * token. Sequence length decreases by {@code numBlocksToEvict * blockSize} (capped at the
     * current length's block count). This is the correct sliding-window primitive: page-table
     * entries are cleared and shifted, so no block can later be double-freed.
     *
     * @param seqIdx            batch index
     * @param numBlocksToEvict  number of oldest physical blocks to evict
     * @return the number of blocks actually evicted
     */
    public int evictOldestBlocks(int seqIdx, int numBlocksToEvict) {
        if (seqIdx < 0 || seqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
        }
        int[] table = pageTables[seqIdx];
        int allocated = getNumAllocatedBlocks(seqIdx);
        int n = Math.min(numBlocksToEvict, allocated);
        if (n <= 0) {
            return 0;
        }

        for (int i = 0; i < n; i++) {
            freeBlock(table[i]);
            table[i] = -1;
        }
        // Shift surviving entries left so logical block 0 is again the oldest token
        for (int i = n; i < allocated; i++) {
            table[i - n] = table[i];
            table[i] = -1;
        }
        seqLengths[seqIdx] = Math.max(0, seqLengths[seqIdx] - n * blockSize);

        if (log.isTraceEnabled()) {
            log.trace("Evicted {} oldest blocks from seq {}: length now {}", n, seqIdx, seqLengths[seqIdx]);
        }
        return n;
    }

    /**
     * Zero-copy prefix sharing: point the first {@code numBlocks} page-table entries of
     * {@code toSeqIdx} at the physical blocks of the first {@code numBlocks} entries of
     * {@code fromSeqIdx}. No KV data is copied; the destination sequence's reference counts
     * keep the shared blocks alive until every referencing sequence frees them.
     *
     * <p>The destination sequence must be empty. Typical use: fork a beam or serve a new
     * request that shares a cached prompt prefix.</p>
     *
     * @param fromSeqIdx sequence owning the prefix blocks
     * @param numBlocks  number of leading logical blocks to share
     * @param toSeqIdx   destination sequence (must be empty)
     * @return the number of blocks shared
     */
    public int sharePrefixBlocks(int fromSeqIdx, int numBlocks, int toSeqIdx) {
        if (fromSeqIdx < 0 || fromSeqIdx >= maxBatchSize || toSeqIdx < 0 || toSeqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + fromSeqIdx + ", " + toSeqIdx);
        }
        if (fromSeqIdx == toSeqIdx) {
            throw new IllegalArgumentException("Cannot share a sequence's blocks with itself");
        }
        int[] src = pageTables[fromSeqIdx];
        int[] dst = pageTables[toSeqIdx];
        for (int b = 0; b < maxBlocksPerSeq; b++) {
            if (dst[b] >= 0) {
                throw new IllegalStateException(
                        "Destination sequence " + toSeqIdx + " must be empty to share a prefix");
            }
        }
        int n = Math.min(numBlocks, maxBlocksPerSeq);
        for (int b = 0; b < n; b++) {
            if (src[b] < 0) {
                throw new IllegalStateException(
                        "Source sequence " + fromSeqIdx + " does not have block " + b + " allocated");
            }
            dst[b] = src[b];
            refCounts[src[b]]++;
        }
        int sharedTokens = Math.min(n * blockSize, seqLengths[fromSeqIdx]);
        seqLengths[toSeqIdx] = sharedTokens;

        if (log.isTraceEnabled()) {
            log.trace("Shared {} prefix blocks from seq {} to seq {} ({} tokens)", n, fromSeqIdx, toSeqIdx, sharedTokens);
        }
        return n;
    }

    /**
     * Reference count of a physical block. 0 = free, 1 = owned by one sequence,
     * &gt; 1 = shared by multiple sequences (zero-copy).
     */
    public int getBlockRefCount(int physicalBlockId) {
        if (physicalBlockId < 0 || physicalBlockId >= numBlocks) {
            throw new IllegalArgumentException("blockId out of range: " + physicalBlockId);
        }
        return refCounts[physicalBlockId];
    }

    /**
     * Number of blocks currently sitting in the slack (reserved) band.
     */
    public int getNumReservedBlocks() {
        return reservedBlocks.size();
    }

    /**
     * Get the raw page table array for a sequence.
     *
     * @param seqIdx batch index
     * @return int[] of physical block IDs (includes -1 for unallocated slots)
     */
    protected int[] getRawPageTable(int seqIdx) {
        return pageTables[seqIdx];
    }

    /**
     * Get the page table for a sequence as an INDArray (for passing to native ops).
     *
     * @param seqIdx batch index
     * @return int32 tensor of shape [numAllocatedBlocks] with physical block IDs
     */
    public INDArray getPageTableArray(int seqIdx) {
        int numAllocated = getNumAllocatedBlocks(seqIdx);
        int[] table = new int[numAllocated];
        System.arraycopy(pageTables[seqIdx], 0, table, 0, numAllocated);
        return Nd4j.createFromArray(table);
    }

    /**
     * Get all page tables for the active batch as a padded 2D tensor.
     *
     * @param batchSize number of active sequences
     * @return int32 tensor [batchSize, maxBlocksPerSeq] with physical block IDs (-1 for unallocated)
     */
    public INDArray getAllPageTables(int batchSize) {
        int[][] tables = new int[batchSize][];
        for (int i = 0; i < batchSize; i++) {
            tables[i] = pageTables[i].clone();
        }
        return Nd4j.createFromArray(tables);
    }

    /**
     * Get context lengths for the active batch.
     *
     * @param batchSize number of active sequences
     * @return int32 tensor [batchSize] with current sequence lengths
     */
    public INDArray getContextLengths(int batchSize) {
        int[] lens = new int[batchSize];
        System.arraycopy(seqLengths, 0, lens, 0, batchSize);
        return Nd4j.createFromArray(lens);
    }

    /**
     * Current sequence length for a batch index.
     */
    public int getSequenceLength(int seqIdx) {
        return seqLengths[seqIdx];
    }

    /**
     * Compute a deterministic non-zero 64-bit chained hash for one full prefix block of tokens
     * ({@code tokens[offset .. offset + length)}) given the parent block's hash.
     */
    public static long chainBlockHash(long parentHash, int[] tokens, int offset, int length) {
        long h = parentHash ^ 0xcbf29ce484222325L;
        for (int i = 0; i < length; i++) {
            h ^= (tokens[offset + i] & 0xffffffffL);
            h *= 0x100000001b3L;
            h ^= (h >>> 33);
        }
        return h == 0L ? 1L : h;
    }

    /**
     * Register all complete {@code blockSize}-token blocks of {@code seqIdx} in the persistent
     * content-addressed prefix cache so future requests (even after {@code seqIdx} finishes)
     * can reuse them zero-copy via {@link #attachCachedPrefix(int, int[])}.
     *
     * @return number of newly registered prefix blocks
     */
    public int registerPrefixBlocks(int seqIdx, int[] promptTokenIds) {
        if (!persistentPrefixCacheEnabled || promptTokenIds == null || promptTokenIds.length < blockSize) {
            return 0;
        }
        if (seqIdx < 0 || seqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
        }
        int fullBlocks = Math.min(promptTokenIds.length, seqLengths[seqIdx]) / blockSize;
        long parentHash = 0L;
        int registered = 0;
        for (int b = 0; b < fullBlocks; b++) {
            int phys = pageTables[seqIdx][b];
            if (phys < 0) {
                break;
            }
            long blockHash = chainBlockHash(parentHash, promptTokenIds, b * blockSize, blockSize);
            parentHash = blockHash;
            if (!prefixHashToBlock.containsKey(blockHash) && blockPrefixHashes[phys] == 0L) {
                prefixHashToBlock.put(blockHash, phys);
                blockPrefixHashes[phys] = blockHash;
                registered++;
            }
        }
        return registered;
    }

    /**
     * Attach cached prefix blocks matching the longest contiguous prefix of {@code promptTokenIds}
     * to an empty destination slot {@code toSeqIdx} with zero KV copying. Works for both active
     * blocks ({@code refCount >= 1}) and resident idle blocks sitting in the LRU eviction queue
     * ({@code refCount == 0}).
     *
     * @return number of prefix blocks attached ({@code matchedBlocks * blockSize} tokens skipped)
     */
    public int attachCachedPrefix(int toSeqIdx, int[] promptTokenIds) {
        if (!persistentPrefixCacheEnabled || promptTokenIds == null || promptTokenIds.length < blockSize) {
            return 0;
        }
        if (toSeqIdx < 0 || toSeqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + toSeqIdx);
        }
        int[] dst = pageTables[toSeqIdx];
        for (int b = 0; b < maxBlocksPerSeq; b++) {
            if (dst[b] >= 0) {
                throw new IllegalStateException(
                        "Destination sequence " + toSeqIdx + " must be empty to attach cached prefix");
            }
        }
        int candidateBlocks = Math.min(promptTokenIds.length / blockSize, maxBlocksPerSeq);
        // Never consume the entire prompt so at least 1 token remains for prefill logits.
        if (candidateBlocks * blockSize >= promptTokenIds.length && candidateBlocks > 0) {
            candidateBlocks--;
        }
        long parentHash = 0L;
        int matched = 0;
        for (int b = 0; b < candidateBlocks; b++) {
            long blockHash = chainBlockHash(parentHash, promptTokenIds, b * blockSize, blockSize);
            parentHash = blockHash;
            Integer phys = prefixHashToBlock.get(blockHash);
            if (phys == null && coldBlockQuantFormat != null) {
                QuantizedPrefixBlock qBlock = quantizedPrefixBlocks.remove(blockHash);
                if (qBlock != null) {
                    if (getNumFreeBlocks() < 1) {
                        quantizedPrefixBlocks.put(blockHash, qBlock);
                        break;
                    }
                    int restoredPhys = allocateBlock();
                    try {
                        decompressQuantizedPrefixBlock(qBlock, restoredPhys);
                        prefixHashToBlock.put(blockHash, restoredPhys);
                        blockPrefixHashes[restoredPhys] = blockHash;
                        quantizedBlockDecompressions++;
                        dst[b] = restoredPhys;
                        matched++;
                    } finally {
                        qBlock.close();
                    }
                    continue;
                }
            }
            if (phys == null) {
                break;
            }
            if (refCounts[phys] == 0) {
                evictablePrefixBlocks.remove(phys);
            }
            refCounts[phys]++;
            dst[b] = phys;
            matched++;
        }
        if (matched > 0) {
            seqLengths[toSeqIdx] = matched * blockSize;
        }
        return matched;
    }

    /** Number of prefix blocks currently indexed in the persistent LRU prefix cache. */
    public int getNumResidentPrefixBlocks() {
        return prefixHashToBlock.size();
    }

    /** Number of idle (refCount == 0) cached prefix blocks available for zero-copy reuse or LRU eviction. */
    public int getNumEvictablePrefixBlocks() {
        return evictablePrefixBlocks.size();
    }

    /** Active (non-reclaimable) KV block pool utilization in {@code [0.0, 1.0]}. */
    public double getUtilization() {
        return numBlocks > 0 ? (double) (numBlocks - getNumFreeBlocks()) / (double) numBlocks : 0.0;
    }

    /**
     * Number of free blocks remaining in the pool. Includes blocks in the slack band and
     * evictable refCount-0 prefix cache blocks — all are reclaimable free capacity.
     */
    public int getNumFreeBlocks() {
        return freeBlocks.size() + reservedBlocks.size() + evictablePrefixBlocks.size();
    }

    /**
     * Number of blocks allocated for a sequence.
     */
    public int getNumAllocatedBlocks(int seqIdx) {
        int count = 0;
        for (int b = 0; b < maxBlocksPerSeq; b++) {
            if (pageTables[seqIdx][b] >= 0) count++;
            else break;  // Blocks are allocated contiguously
        }
        return count;
    }

    /**
     * Reassign a slot from a finished sequence to a new sequence.
     * Frees the old sequence's blocks and resets state for the new one.
     *
     * @param slotIdx the batch slot to reassign
     */
    public void reassignSlot(int slotIdx) {
        freeSequence(slotIdx);
        // Slot is now clean — ready for append()
    }

    /**
     * Allocate a free block, taking from the slack band first (hottest reuse).
     * The returned block has reference count 1 (owned by the caller).
     */
    protected int allocateBlock() {
        Integer blockId = reservedBlocks.isEmpty() ? freeBlocks.poll() : reservedBlocks.poll();
        if (blockId == null && !evictablePrefixBlocks.isEmpty()) {
            Iterator<Map.Entry<Integer, Long>> it = evictablePrefixBlocks.entrySet().iterator();
            Map.Entry<Integer, Long> eldest = it.next();
            it.remove();
            blockId = eldest.getKey();
            long oldHash = eldest.getValue();
            if (coldBlockQuantFormat != null && oldHash != 0L && maxQuantizedColdBlocks > 0) {
                compressBlockToQuantizedColdTier(blockId, oldHash, coldBlockQuantFormat);
            }
            prefixHashToBlock.remove(oldHash, blockId);
            blockPrefixHashes[blockId] = 0L;
        }
        if (blockId == null) {
            throw new IllegalStateException("PagedKVCache: no free blocks (pool exhausted). "
                    + "Consider increasing maxSeqLen or poolSizeFactor.");
        }
        refCounts[blockId] = 1;
        return blockId;
    }

    /**
     * Decrement a block's reference count; retain registered prefix blocks in the LRU eviction
     * queue when refCount hits zero so future requests can reuse them zero-copy, or return
     * non-prefix blocks to the pool (slack band first).
     */
    protected void freeBlock(int blockId) {
        if (blockId < 0 || blockId >= numBlocks) {
            throw new IllegalArgumentException("blockId out of range: " + blockId);
        }
        if (--refCounts[blockId] <= 0) {
            refCounts[blockId] = 0;
            long hash = blockPrefixHashes[blockId];
            if (persistentPrefixCacheEnabled && hash != 0L && Integer.valueOf(blockId).equals(prefixHashToBlock.get(hash))) {
                evictablePrefixBlocks.put(blockId, hash);
            } else {
                blockPrefixHashes[blockId] = 0L;
                releaseBlock(blockId);
            }
        }
    }

    /**
     * Return a zero-reference block to the pool via the slack band, draining the
     * oldest overflow into the general free list.
     */
    private void releaseBlock(int blockId) {
        reservedBlocks.push(blockId);
        while (reservedBlocks.size() > Math.max(0, reservedBlockLimit)) {
            Integer oldest = reservedBlocks.pollLast();
            if (oldest == null) {
                break;
            }
            freeBlocks.push(oldest);
        }
    }

    protected void setSequenceLength(int seqIdx, int length) {
        seqLengths[seqIdx] = length;
    }

    public void copyBlock(int srcBlockId, int dstBlockId) {
        if (activeQuantFormat != null) {
            quantizedKeyPool.get(NDArrayIndex.point(dstBlockId)).assign(quantizedKeyPool.get(NDArrayIndex.point(srcBlockId)));
            quantizedValuePool.get(NDArrayIndex.point(dstBlockId)).assign(quantizedValuePool.get(NDArrayIndex.point(srcBlockId)));
            quantizedKeyScales.get(NDArrayIndex.point(dstBlockId)).assign(quantizedKeyScales.get(NDArrayIndex.point(srcBlockId)));
            quantizedValueScales.get(NDArrayIndex.point(dstBlockId)).assign(quantizedValueScales.get(NDArrayIndex.point(srcBlockId)));
            return;
        }
        INDArray srcKey = keyBlockPool.get(NDArrayIndex.point(srcBlockId));
        INDArray dstKey = keyBlockPool.get(NDArrayIndex.point(dstBlockId));
        dstKey.assign(srcKey);
        INDArray srcVal = valueBlockPool.get(NDArrayIndex.point(srcBlockId));
        INDArray dstVal = valueBlockPool.get(NDArrayIndex.point(dstBlockId));
        dstVal.assign(srcVal);
    }

    /**
     * Quantize a contiguous token slice {@code [newLen, numKvHeads, headDim]} via native
     * {@link KVCacheQuantize} and scatter codes + FP32 scales into the active quantized pools.
     */
    private void appendQuantizedRange(int seqIdx, int startPos, INDArray seqKeys, INDArray seqVals) {
        int newLen = (int) seqKeys.size(0);
        int formatCode = activeQuantFormat.getNativeCode();
        INDArray[] kq = Nd4j.exec(new KVCacheQuantize(seqKeys, formatCode));
        INDArray[] vq = Nd4j.exec(new KVCacheQuantize(seqVals, formatCode));
        try {
            int written = 0;
            while (written < newLen) {
                int absPos = startPos + written;
                int logicalBlock = absPos / blockSize;
                int offsetInBlock = absPos % blockSize;
                int physBlock = pageTables[seqIdx][logicalBlock];
                int take = Math.min(blockSize - offsetInBlock, newLen - written);

                quantizedKeyPool.get(NDArrayIndex.point(physBlock),
                                NDArrayIndex.interval(offsetInBlock, offsetInBlock + take),
                                NDArrayIndex.all(), NDArrayIndex.all())
                        .assign(kq[0].get(NDArrayIndex.interval(written, written + take),
                                NDArrayIndex.all(), NDArrayIndex.all()));
                quantizedKeyScales.get(NDArrayIndex.point(physBlock),
                                NDArrayIndex.interval(offsetInBlock, offsetInBlock + take),
                                NDArrayIndex.all())
                        .assign(kq[1].get(NDArrayIndex.interval(written, written + take),
                                NDArrayIndex.all()));

                quantizedValuePool.get(NDArrayIndex.point(physBlock),
                                NDArrayIndex.interval(offsetInBlock, offsetInBlock + take),
                                NDArrayIndex.all(), NDArrayIndex.all())
                        .assign(vq[0].get(NDArrayIndex.interval(written, written + take),
                                NDArrayIndex.all(), NDArrayIndex.all()));
                quantizedValueScales.get(NDArrayIndex.point(physBlock),
                                NDArrayIndex.interval(offsetInBlock, offsetInBlock + take),
                                NDArrayIndex.all())
                        .assign(vq[1].get(NDArrayIndex.interval(written, written + take),
                                NDArrayIndex.all()));

                written += take;
            }
        } finally {
            for (INDArray a : kq) if (a != null && !a.wasClosed()) a.close();
            for (INDArray a : vq) if (a != null && !a.wasClosed()) a.close();
        }
    }

    /**
     * Materialize a compact transient FP working pool containing ONLY the unique physical blocks
     * referenced by {@code activeSlots}, dequantized via native {@link KVCacheDequantize}, along
     * with remapped page tables for {@code PagedAttentionForward}. Caller owns and must close the
     * returned {@link WorkingPoolView}.
     */
    public WorkingPoolView materializeActiveWorkingPools(int[] activeSlots) {
        if (activeQuantFormat == null) {
            throw new IllegalStateException("materializeActiveWorkingPools requires an active-quantized PagedKVCache");
        }
        Map<Integer, Integer> physToWorking = new LinkedHashMap<>();
        int[][] remapped = new int[activeSlots.length][maxBlocksPerSeq];
        for (int i = 0; i < activeSlots.length; i++) {
            Arrays.fill(remapped[i], -1);
            int slot = activeSlots[i];
            int[] table = pageTables[slot];
            for (int b = 0; b < maxBlocksPerSeq; b++) {
                int phys = table[b];
                if (phys < 0) {
                    break;
                }
                int workingIdx = physToWorking.computeIfAbsent(phys, k -> physToWorking.size());
                remapped[i][b] = workingIdx;
            }
        }
        int uniqueBlocks = physToWorking.size();
        if (uniqueBlocks == 0) {
            INDArray emptyK = Nd4j.zeros(dataType, 1, blockSize, numKvHeads, headDim);
            INDArray emptyV = Nd4j.zeros(dataType, 1, blockSize, numKvHeads, headDim);
            return new WorkingPoolView(emptyK, emptyV, remapped, 0);
        }

        int[] uniquePhys = new int[uniqueBlocks];
        int idx = 0;
        boolean contiguous = true;
        int firstPhys = -1;
        for (Integer phys : physToWorking.keySet()) {
            int p = phys;
            uniquePhys[idx] = p;
            if (idx == 0) {
                firstPhys = p;
            } else if (p != firstPhys + idx) {
                contiguous = false;
            }
            idx++;
        }

        // Batched single-call native KVCacheDequantize over all unique active physical blocks:
        // replaces O(uniqueBlocks) per-block kernel launches & assigns with 1 K + 1 V launch.
        INDArray gatheredQK = null;
        INDArray gatheredSK = null;
        INDArray gatheredQV = null;
        INDArray gatheredSV = null;
        boolean closeGathered = false;
        try {
            if (contiguous) {
                gatheredQK = quantizedKeyPool.get(
                        NDArrayIndex.interval(firstPhys, firstPhys + uniqueBlocks),
                        NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all());
                gatheredSK = quantizedKeyScales.get(
                        NDArrayIndex.interval(firstPhys, firstPhys + uniqueBlocks),
                        NDArrayIndex.all(), NDArrayIndex.all());
                gatheredQV = quantizedValuePool.get(
                        NDArrayIndex.interval(firstPhys, firstPhys + uniqueBlocks),
                        NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all());
                gatheredSV = quantizedValueScales.get(
                        NDArrayIndex.interval(firstPhys, firstPhys + uniqueBlocks),
                        NDArrayIndex.all(), NDArrayIndex.all());
            } else {
                closeGathered = true;
                INDArray[] qkRows = new INDArray[uniqueBlocks];
                INDArray[] skRows = new INDArray[uniqueBlocks];
                INDArray[] qvRows = new INDArray[uniqueBlocks];
                INDArray[] svRows = new INDArray[uniqueBlocks];
                try {
                    for (int u = 0; u < uniqueBlocks; u++) {
                        int phys = uniquePhys[u];
                        qkRows[u] = quantizedKeyPool.get(NDArrayIndex.interval(phys, phys + 1),
                                NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all());
                        skRows[u] = quantizedKeyScales.get(NDArrayIndex.interval(phys, phys + 1),
                                NDArrayIndex.all(), NDArrayIndex.all());
                        qvRows[u] = quantizedValuePool.get(NDArrayIndex.interval(phys, phys + 1),
                                NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all());
                        svRows[u] = quantizedValueScales.get(NDArrayIndex.interval(phys, phys + 1),
                                NDArrayIndex.all(), NDArrayIndex.all());
                    }
                    gatheredQK = uniqueBlocks == 1 ? qkRows[0].dup('c') : Nd4j.concat(0, qkRows);
                    gatheredSK = uniqueBlocks == 1 ? skRows[0].dup('c') : Nd4j.concat(0, skRows);
                    gatheredQV = uniqueBlocks == 1 ? qvRows[0].dup('c') : Nd4j.concat(0, qvRows);
                    gatheredSV = uniqueBlocks == 1 ? svRows[0].dup('c') : Nd4j.concat(0, svRows);
                } catch (RuntimeException e) {
                    if (gatheredQK != null && !gatheredQK.wasClosed()) gatheredQK.close();
                    if (gatheredSK != null && !gatheredSK.wasClosed()) gatheredSK.close();
                    if (gatheredQV != null && !gatheredQV.wasClosed()) gatheredQV.close();
                    if (gatheredSV != null && !gatheredSV.wasClosed()) gatheredSV.close();
                    throw e;
                }
            }

            int formatCode = activeQuantFormat.getNativeCode();
            INDArray[] dK = Nd4j.exec(new KVCacheDequantize(gatheredQK, gatheredSK, formatCode, headDim));
            INDArray[] dV = Nd4j.exec(new KVCacheDequantize(gatheredQV, gatheredSV, formatCode, headDim));
            INDArray workK;
            INDArray workV;
            try {
                if (dK[0].dataType() == dataType) {
                    workK = dK[0];
                    dK[0] = null;
                } else {
                    workK = dK[0].castTo(dataType);
                }
                if (dV[0].dataType() == dataType) {
                    workV = dV[0];
                    dV[0] = null;
                } else {
                    workV = dV[0].castTo(dataType);
                }
            } finally {
                for (INDArray a : dK) if (a != null && !a.wasClosed()) a.close();
                for (INDArray a : dV) if (a != null && !a.wasClosed()) a.close();
            }
            return new WorkingPoolView(workK, workV, remapped, uniqueBlocks);
        } finally {
            if (closeGathered) {
                if (gatheredQK != null && !gatheredQK.wasClosed()) gatheredQK.close();
                if (gatheredSK != null && !gatheredSK.wasClosed()) gatheredSK.close();
                if (gatheredQV != null && !gatheredQV.wasClosed()) gatheredQV.close();
                if (gatheredSV != null && !gatheredSV.wasClosed()) gatheredSV.close();
            }
        }
    }

    /**
     * Export all allocated KV blocks of {@code seqIdx} as a standalone {@link SlotKvSnapshot}
     * for PD-disaggregated prefill->decode handoff without recomputation.
     */
    public SlotKvSnapshot exportSlotKvBlocks(int seqIdx) {
        if (seqIdx < 0 || seqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("seqIdx out of range: " + seqIdx);
        }
        int seqLen = seqLengths[seqIdx];
        int nBlocks = getNumAllocatedBlocks(seqIdx);
        if (nBlocks == 0) {
            return new SlotKvSnapshot(seqLen, blockSize, numKvHeads, headDim, dataType, activeQuantFormat,
                    null, null, null, null);
        }
        if (activeQuantFormat != null) {
            INDArray kBlocks = Nd4j.createUninitialized(DataType.INT8, nBlocks, blockSize, numKvHeads, activeRowCodeBytes);
            INDArray vBlocks = Nd4j.createUninitialized(DataType.INT8, nBlocks, blockSize, numKvHeads, activeRowCodeBytes);
            INDArray kScales = Nd4j.createUninitialized(DataType.FLOAT, nBlocks, blockSize, numKvHeads);
            INDArray vScales = Nd4j.createUninitialized(DataType.FLOAT, nBlocks, blockSize, numKvHeads);
            for (int b = 0; b < nBlocks; b++) {
                int phys = pageTables[seqIdx][b];
                kBlocks.get(NDArrayIndex.point(b)).assign(quantizedKeyPool.get(NDArrayIndex.point(phys)));
                vBlocks.get(NDArrayIndex.point(b)).assign(quantizedValuePool.get(NDArrayIndex.point(phys)));
                kScales.get(NDArrayIndex.point(b)).assign(quantizedKeyScales.get(NDArrayIndex.point(phys)));
                vScales.get(NDArrayIndex.point(b)).assign(quantizedValueScales.get(NDArrayIndex.point(phys)));
            }
            return new SlotKvSnapshot(seqLen, blockSize, numKvHeads, headDim, dataType, activeQuantFormat,
                    kBlocks, vBlocks, kScales, vScales);
        }
        INDArray kBlocks = Nd4j.createUninitialized(dataType, nBlocks, blockSize, numKvHeads, headDim);
        INDArray vBlocks = Nd4j.createUninitialized(dataType, nBlocks, blockSize, numKvHeads, headDim);
        for (int b = 0; b < nBlocks; b++) {
            int phys = pageTables[seqIdx][b];
            kBlocks.get(NDArrayIndex.point(b)).assign(keyBlockPool.get(NDArrayIndex.point(phys)));
            vBlocks.get(NDArrayIndex.point(b)).assign(valueBlockPool.get(NDArrayIndex.point(phys)));
        }
        return new SlotKvSnapshot(seqLen, blockSize, numKvHeads, headDim, dataType, null,
                kBlocks, vBlocks, null, null);
    }

    /**
     * Import a {@link SlotKvSnapshot} produced by a prefill worker directly into {@code targetSeqIdx}'s
     * freshly allocated physical blocks on this decode worker (zero prefill recomputation).
     *
     * @return number of physical blocks imported
     */
    public int importSlotKvBlocks(int targetSeqIdx, SlotKvSnapshot snapshot) {
        if (targetSeqIdx < 0 || targetSeqIdx >= maxBatchSize) {
            throw new IllegalArgumentException("targetSeqIdx out of range: " + targetSeqIdx);
        }
        if (snapshot == null) {
            throw new IllegalArgumentException("snapshot must not be null");
        }
        if (snapshot.getBlockSize() != blockSize || snapshot.getNumKvHeads() != numKvHeads || snapshot.getHeadDim() != headDim) {
            throw new IllegalArgumentException("Snapshot geometry mismatch with target PagedKVCache");
        }
        if (getNumAllocatedBlocks(targetSeqIdx) > 0) {
            throw new IllegalStateException("Target sequence " + targetSeqIdx + " already has allocated blocks");
        }
        int nBlocks = snapshot.getNumBlocks();
        if (nBlocks == 0) {
            seqLengths[targetSeqIdx] = snapshot.getSeqLength();
            return 0;
        }
        if (nBlocks > maxBlocksPerSeq || getNumFreeBlocks() < nBlocks) {
            throw new IllegalStateException("Insufficient capacity to import " + nBlocks
                    + " KV blocks (free=" + getNumFreeBlocks() + ", maxPerSeq=" + maxBlocksPerSeq + ")");
        }
        int[] physIds = new int[nBlocks];
        int allocated = 0;
        try {
            for (int b = 0; b < nBlocks; b++) {
                physIds[b] = allocateBlock();
                allocated++;
            }
            for (int b = 0; b < nBlocks; b++) {
                int phys = physIds[b];
                if (activeQuantFormat != null && snapshot.getQuantFormat() == activeQuantFormat) {
                    quantizedKeyPool.get(NDArrayIndex.point(phys)).assign(snapshot.getKeyBlocks().get(NDArrayIndex.point(b)));
                    quantizedValuePool.get(NDArrayIndex.point(phys)).assign(snapshot.getValueBlocks().get(NDArrayIndex.point(b)));
                    quantizedKeyScales.get(NDArrayIndex.point(phys)).assign(snapshot.getKeyScales().get(NDArrayIndex.point(b)));
                    quantizedValueScales.get(NDArrayIndex.point(phys)).assign(snapshot.getValueScales().get(NDArrayIndex.point(b)));
                } else if (activeQuantFormat != null && snapshot.getQuantFormat() == null) {
                    int formatCode = activeQuantFormat.getNativeCode();
                    INDArray[] kq = Nd4j.exec(new KVCacheQuantize(snapshot.getKeyBlocks().get(NDArrayIndex.point(b)), formatCode));
                    INDArray[] vq = Nd4j.exec(new KVCacheQuantize(snapshot.getValueBlocks().get(NDArrayIndex.point(b)), formatCode));
                    try {
                        quantizedKeyPool.get(NDArrayIndex.point(phys)).assign(kq[0]);
                        quantizedKeyScales.get(NDArrayIndex.point(phys)).assign(kq[1]);
                        quantizedValuePool.get(NDArrayIndex.point(phys)).assign(vq[0]);
                        quantizedValueScales.get(NDArrayIndex.point(phys)).assign(vq[1]);
                    } finally {
                        for (INDArray a : kq) if (a != null && !a.wasClosed()) a.close();
                        for (INDArray a : vq) if (a != null && !a.wasClosed()) a.close();
                    }
                } else if (activeQuantFormat == null && snapshot.getQuantFormat() != null) {
                    int formatCode = snapshot.getQuantFormat().getNativeCode();
                    INDArray[] kd = Nd4j.exec(new KVCacheDequantize(
                            snapshot.getKeyBlocks().get(NDArrayIndex.point(b)),
                            snapshot.getKeyScales().get(NDArrayIndex.point(b)), formatCode, headDim));
                    INDArray[] vd = Nd4j.exec(new KVCacheDequantize(
                            snapshot.getValueBlocks().get(NDArrayIndex.point(b)),
                            snapshot.getValueScales().get(NDArrayIndex.point(b)), formatCode, headDim));
                    try {
                        INDArray kc = kd[0].dataType() == dataType ? kd[0] : kd[0].castTo(dataType);
                        INDArray vc = vd[0].dataType() == dataType ? vd[0] : vd[0].castTo(dataType);
                        try {
                            keyBlockPool.get(NDArrayIndex.point(phys)).assign(kc);
                            valueBlockPool.get(NDArrayIndex.point(phys)).assign(vc);
                        } finally {
                            if (kc != kd[0] && !kc.wasClosed()) kc.close();
                            if (vc != vd[0] && !vc.wasClosed()) vc.close();
                        }
                    } finally {
                        for (INDArray a : kd) if (a != null && !a.wasClosed()) a.close();
                        for (INDArray a : vd) if (a != null && !a.wasClosed()) a.close();
                    }
                } else {
                    INDArray srcK = snapshot.getKeyBlocks().get(NDArrayIndex.point(b));
                    INDArray srcV = snapshot.getValueBlocks().get(NDArrayIndex.point(b));
                    INDArray kc = srcK.dataType() == dataType ? srcK : srcK.castTo(dataType);
                    INDArray vc = srcV.dataType() == dataType ? srcV : srcV.castTo(dataType);
                    try {
                        keyBlockPool.get(NDArrayIndex.point(phys)).assign(kc);
                        valueBlockPool.get(NDArrayIndex.point(phys)).assign(vc);
                    } finally {
                        if (kc != srcK && !kc.wasClosed()) kc.close();
                        if (vc != srcV && !vc.wasClosed()) vc.close();
                    }
                }
            }
        } catch (RuntimeException | Error ex) {
            for (int b = 0; b < allocated; b++) {
                freeBlock(physIds[b]);
            }
            throw ex;
        }
        for (int b = 0; b < nBlocks; b++) {
            pageTables[targetSeqIdx][b] = physIds[b];
        }
        seqLengths[targetSeqIdx] = snapshot.getSeqLength();
        return nBlocks;
    }

    /** Number of prefix blocks currently retained in the quantized cold tier (INT8/FP8/INT4). */
    public int getNumQuantizedColdPrefixBlocks() {
        return quantizedPrefixBlocks.size();
    }

    private void compressBlockToQuantizedColdTier(
            int physBlockId, long blockHash, QuantizedPagedKVCache.QuantFormat format) {
        QuantizedPrefixBlock qBlock;
        if (activeQuantFormat != null) {
            INDArray kc = quantizedKeyPool.get(NDArrayIndex.point(physBlockId),
                    NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray ks = quantizedKeyScales.get(NDArrayIndex.point(physBlockId),
                    NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray vc = quantizedValuePool.get(NDArrayIndex.point(physBlockId),
                    NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray vs = quantizedValueScales.get(NDArrayIndex.point(physBlockId),
                    NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            qBlock = new QuantizedPrefixBlock(kc, ks, vc, vs, activeQuantFormat);
        } else {
            INDArray keyView = keyBlockPool.get(NDArrayIndex.point(physBlockId),
                    NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all());
            INDArray valView = valueBlockPool.get(NDArrayIndex.point(physBlockId),
                    NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all());
            INDArray[] kq = Nd4j.exec(new KVCacheQuantize(keyView, format.getNativeCode()));
            INDArray[] vq = Nd4j.exec(new KVCacheQuantize(valView, format.getNativeCode()));
            qBlock = new QuantizedPrefixBlock(kq[0], kq[1], vq[0], vq[1], format);
        }
        QuantizedPrefixBlock prev = quantizedPrefixBlocks.put(blockHash, qBlock);
        if (prev != null) {
            prev.close();
        }
        while (quantizedPrefixBlocks.size() > maxQuantizedColdBlocks) {
            Iterator<Map.Entry<Long, QuantizedPrefixBlock>> oldest = quantizedPrefixBlocks.entrySet().iterator();
            if (!oldest.hasNext()) {
                break;
            }
            QuantizedPrefixBlock victim = oldest.next().getValue();
            oldest.remove();
            if (victim != null) {
                victim.close();
            }
        }
        quantizedBlockCompressions++;
    }

    private void decompressQuantizedPrefixBlock(QuantizedPrefixBlock qBlock, int targetPhysBlockId) {
        if (activeQuantFormat != null && qBlock.format == activeQuantFormat) {
            quantizedKeyPool.get(NDArrayIndex.point(targetPhysBlockId)).assign(qBlock.keyCodes);
            quantizedKeyScales.get(NDArrayIndex.point(targetPhysBlockId)).assign(qBlock.keyScales);
            quantizedValuePool.get(NDArrayIndex.point(targetPhysBlockId)).assign(qBlock.valCodes);
            quantizedValueScales.get(NDArrayIndex.point(targetPhysBlockId)).assign(qBlock.valScales);
            return;
        }
        INDArray[] kd = Nd4j.exec(new KVCacheDequantize(
                qBlock.keyCodes, qBlock.keyScales, qBlock.format.getNativeCode(), headDim));
        INDArray[] vd = Nd4j.exec(new KVCacheDequantize(
                qBlock.valCodes, qBlock.valScales, qBlock.format.getNativeCode(), headDim));
        try {
            if (activeQuantFormat != null) {
                int fmt = activeQuantFormat.getNativeCode();
                INDArray[] kq = Nd4j.exec(new KVCacheQuantize(kd[0], fmt));
                INDArray[] vq = Nd4j.exec(new KVCacheQuantize(vd[0], fmt));
                try {
                    quantizedKeyPool.get(NDArrayIndex.point(targetPhysBlockId)).assign(kq[0]);
                    quantizedKeyScales.get(NDArrayIndex.point(targetPhysBlockId)).assign(kq[1]);
                    quantizedValuePool.get(NDArrayIndex.point(targetPhysBlockId)).assign(vq[0]);
                    quantizedValueScales.get(NDArrayIndex.point(targetPhysBlockId)).assign(vq[1]);
                } finally {
                    for (INDArray a : kq) if (a != null && !a.wasClosed()) a.close();
                    for (INDArray a : vq) if (a != null && !a.wasClosed()) a.close();
                }
            } else {
                INDArray dstK = keyBlockPool.get(NDArrayIndex.point(targetPhysBlockId),
                        NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all());
                INDArray dstV = valueBlockPool.get(NDArrayIndex.point(targetPhysBlockId),
                        NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all());
                INDArray kCast = kd[0].dataType() == dataType ? kd[0] : kd[0].castTo(dataType);
                INDArray vCast = vd[0].dataType() == dataType ? vd[0] : vd[0].castTo(dataType);
                try {
                    dstK.assign(kCast);
                    dstV.assign(vCast);
                } finally {
                    if (kCast != kd[0] && !kCast.wasClosed()) kCast.close();
                    if (vCast != vd[0] && !vCast.wasClosed()) vCast.close();
                }
            }
        } finally {
            for (INDArray a : kd) if (a != null && !a.wasClosed()) a.close();
            for (INDArray a : vd) if (a != null && !a.wasClosed()) a.close();
        }
    }

    private static void closeQuietly(INDArray array) {
        if (array != null && !array.wasClosed()) {
            try {
                array.close();
            } catch (Exception ignored) {
            }
        }
    }

    @Override
    public void close() {
        for (QuantizedPrefixBlock qBlock : quantizedPrefixBlocks.values()) {
            if (qBlock != null) {
                qBlock.close();
            }
        }
        quantizedPrefixBlocks.clear();
        if (keyBlockPool != null && !keyBlockPool.wasClosed()) keyBlockPool.close();
        if (valueBlockPool != null && !valueBlockPool.wasClosed()) valueBlockPool.close();
        if (quantizedKeyPool != null && !quantizedKeyPool.wasClosed()) quantizedKeyPool.close();
        if (quantizedValuePool != null && !quantizedValuePool.wasClosed()) quantizedValuePool.close();
        if (quantizedKeyScales != null && !quantizedKeyScales.wasClosed()) quantizedKeyScales.close();
        if (quantizedValueScales != null && !quantizedValueScales.wasClosed()) quantizedValueScales.close();
    }

    @Override
    public String toString() {
        int usedBlocks = numBlocks - getNumFreeBlocks();
        return String.format("PagedKVCache[blocks=%d/%d used, reserved=%d, blockSize=%d, heads=%d, headDim=%d, %s]",
                usedBlocks, numBlocks, reservedBlocks.size(), blockSize, numKvHeads, headDim, dataType);
    }
}
