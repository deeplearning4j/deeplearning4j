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
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/**
 * Cross-request KV block pool for prefix caching.
 *
 * <p>Stores device-resident KV blocks extracted from completed prefills and makes them
 * available for reuse when a subsequent request shares a token prefix. Paired with
 * {@link RadixPrefixCache} for trie-based longest-prefix lookup.</p>
 *
 * <h2>Block layout</h2>
 * <p>Each block covers {@code blockSize} consecutive token positions and stores the
 * full KV slice {@code [1, blockSize, numKVHeads, headDim]} per layer. Blocks are
 * identified by a monotonically-increasing integer ID allocated by
 * {@link #allocateBlockId()}.</p>
 *
 * <h2>Memory budget</h2>
 * <p>Total device bytes across all stored blocks is tracked and bounded by
 * {@code maxByteBudget}. When a new block would exceed the budget, the LRU block is
 * evicted (freeing its {@link INDArray} data) before the new block is stored. The
 * radix trie is notified of evictions so stale block IDs are not returned by
 * subsequent lookups.</p>
 *
 * <h2>Recurrent state snapshots</h2>
 * <p>For GDN/recurrent-state models, the recurrent state at the end of the full prefill
 * is stored as a per-prefix snapshot (keyed by the number of prefix tokens that were
 * cached). This snapshot is valid ONLY for exact-full-boundary reuse: the cached
 * prefix covers all token positions 0..cachedLen-1 and the new request shares exactly
 * that prefix. Partial-boundary hits do NOT reuse the recurrent state — they fall back
 * to a full re-prefill of the uncached suffix from position 0 with the recurrent state
 * properly derived.</p>
 *
 * <h2>Thread safety</h2>
 * <p>All public methods are guarded by an internal {@link ReentrantReadWriteLock}.</p>
 *
 * @see RadixPrefixCache
 * @see PrefixLookupResult
 */
@Slf4j
public class KvPrefixBlockPool implements AutoCloseable {

    /** Tokens per block (block granularity for the radix trie). */
    @Getter
    private final int blockSize;

    /** Maximum total device bytes across all stored blocks (0 = unlimited). */
    @Getter
    private final long maxByteBudget;

    /** The radix trie that maps token sequences to block IDs. */
    @Getter
    private final RadixPrefixCache radixCache;

    // ── Block storage ───────────────────────────────────────────────────────────────

    /**
     * Maximum number of blocks packed into a single contiguous device slab per layer.
     * 128 blocks × 16 tokens = 2,048 tokens (one prefill chunk), keeping bulk D2D copies
     * ~1000× faster than per-block dup() while bounding LRU eviction reclamation granularity.
     */
    static final int SLAB_MAX_BLOCKS = 128;

    /**
     * Ref-counted contiguous multi-block KV storage (one {@link INDArray} per layer).
     * Freed deterministically when every {@link StoredBlock} referencing it is evicted or cleared.
     */
    private static final class KvSlab {
        final INDArray[] layerSlabs;
        int refCount;
        boolean closed;

        KvSlab(INDArray[] layerSlabs, int initialRefs) {
            this.layerSlabs = layerSlabs;
            this.refCount = initialRefs;
        }

        void release() {
            if (closed) return;
            if (--refCount <= 0) {
                closed = true;
                for (INDArray a : layerSlabs) {
                    if (a != null && !a.wasClosed()) {
                        try { a.close(); } catch (Exception ignore) {}
                    }
                }
            }
        }
    }

    /**
     * One logical prefix block: either a zero-allocation offset into a shared {@link KvSlab}
     * (created by {@link #storeCompletedPrefill}) or owned per-layer slices (created by
     * {@link #storeBlock}).
     */
    private static final class StoredBlock {
        final KvSlab slab;
        final int tokenOffsetInSlab;
        final int tokenCount;
        final int layerCount;
        final INDArray[] slices;

        StoredBlock(KvSlab slab, int tokenOffsetInSlab, int tokenCount, int layerCount) {
            this.slab = slab;
            this.tokenOffsetInSlab = tokenOffsetInSlab;
            this.tokenCount = tokenCount;
            this.layerCount = layerCount;
            this.slices = null;
        }

        StoredBlock(INDArray[] ownedSlices) {
            this.slab = null;
            this.tokenOffsetInSlab = 0;
            this.tokenCount = 0;
            this.layerCount = ownedSlices.length;
            this.slices = ownedSlices;
        }

        void close() {
            if (slab != null) {
                slab.release();
            } else if (slices != null) {
                for (INDArray s : slices) {
                    if (s != null && !s.wasClosed()) {
                        try { s.close(); } catch (Exception ignore) {}
                    }
                }
            }
        }
    }

    /** Per-block KV data: blockId → StoredBlock (access-order LRU). */
    private final LinkedHashMap<Integer, StoredBlock> blockData;

    /** Per-block byte cost (sum of all layers). Needed for LRU budget accounting. */
    private final LinkedHashMap<Integer, Long> blockBytes;

    /** Per-block recurrent-state snapshot (may be null when no recurrent state). */
    private final LinkedHashMap<Integer, Map<String, INDArray>> blockRecurrentSnapshots;

    /** Mapping of (full-prefix token count) → blockId of the last block in that prefix. */
    private final LinkedHashMap<Integer, Integer> prefixEndBlockId;

    /** Current total bytes of all stored blocks. */
    private long currentBytes;

    /** Monotonically-increasing block-ID allocator. */
    private final AtomicInteger nextBlockId = new AtomicInteger(0);

    /** Total radix-trie lookups issued through this pool (hit or miss). */
    private final AtomicLong totalLookups = new AtomicLong();

    /** Lookups whose matched token count was positive (usable cache hit). */
    private final AtomicLong totalHits = new AtomicLong();

    /** Sum of tokens restored from cache across all hits. */
    private final AtomicLong totalHitTokens = new AtomicLong();

    /** Total prefill tokens covered by registered prefixes. */
    private final AtomicLong totalStoredTokens = new AtomicLong();

    /** Count of automatic last user/tool turn prompt-cache checkpoints stored (Basalt PR #5158). */
    private final AtomicLong lastTurnCheckpointsStored = new AtomicLong();

    /** Count of disk offloads explicitly triggered on request preemption (vLLM #79158). */
    private final AtomicLong preemptionDiskOffloads = new AtomicLong();

    /** Policy controlling when prefix chunks are persisted to the optional L3 disk store. */
    public enum DiskStoreTrigger {
        /** Persist prefix chunks eagerly on every completed prefill (default). */
        EAGER,
        /** Skip eager disk writes on prefill; persist only via {@link #offloadOnPreemption}. */
        ON_PREEMPTION
    }

    private volatile DiskStoreTrigger diskStoreTrigger = DiskStoreTrigger.EAGER;

    /** Lock for all pool state. */
    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();

    /** Optional L3 content-addressed disk chunk store (survives restarts and VRAM evictions). */
    private volatile KvChunkDiskStore diskStore;

    /** Result of querying both VRAM and optional L3 disk store for the longest valid prefix match. */
    public static final class BestPrefixMatch {
        public static final BestPrefixMatch NONE = new BestPrefixMatch(0, false, false, null, -1);

        @Getter private final int matchedTokenCount;
        @Getter private final boolean fromDisk;
        @Getter private final boolean hasRecurrentSnapshot;
        final KvChunkDiskStore.DiskMatch diskMatch;
        @Getter private final int terminalBlockId;

        BestPrefixMatch(int matchedTokenCount, boolean fromDisk, boolean hasRecurrentSnapshot,
                        KvChunkDiskStore.DiskMatch diskMatch) {
            this(matchedTokenCount, fromDisk, hasRecurrentSnapshot, diskMatch, -1);
        }

        BestPrefixMatch(int matchedTokenCount, boolean fromDisk, boolean hasRecurrentSnapshot,
                        KvChunkDiskStore.DiskMatch diskMatch, int terminalBlockId) {
            this.matchedTokenCount = matchedTokenCount;
            this.fromDisk = fromDisk;
            this.hasRecurrentSnapshot = hasRecurrentSnapshot;
            this.diskMatch = diskMatch;
            this.terminalBlockId = terminalBlockId;
        }

        public boolean hasMatch() {
            return matchedTokenCount > 0;
        }
    }

    /** Configure when prefix chunks are persisted to the attached L3 disk store. */
    public void setDiskStoreTrigger(DiskStoreTrigger trigger) {
        this.diskStoreTrigger = trigger != null ? trigger : DiskStoreTrigger.EAGER;
    }

    /** Return the current L3 disk store persistence trigger policy. */
    public DiskStoreTrigger getDiskStoreTrigger() {
        return diskStoreTrigger;
    }

    /** Return the count of preemption-triggered disk offloads. */
    public long getPreemptionDiskOffloads() {
        return preemptionDiskOffloads.get();
    }

    /**
     * Attach an L3 content-addressed disk chunk store to this pool.
     */
    public void attachDiskStore(KvChunkDiskStore diskStore) {
        this.diskStore = diskStore;
    }

    /**
     * Return the attached L3 disk chunk store, or {@code null} when disk persistence is disabled.
     */
    public KvChunkDiskStore getDiskStore() {
        return diskStore;
    }

    /**
     * Default block size: 16 tokens. Matches fine-grained hit rates for typical
     * system prompts while keeping per-block overhead manageable.
     */
    public static final int DEFAULT_BLOCK_SIZE = 16;

    /**
     * Default maximum cache entries in the radix trie.
     * This is the number of distinct token-prefix sequences registered, not blocks.
     */
    public static final int DEFAULT_MAX_CACHE_ENTRIES = 256;

    /**
     * Create a block pool.
     *
     * @param blockSize      tokens per block (must be &gt;= 1)
     * @param maxByteBudget  maximum total device bytes across all blocks (0 = unlimited)
     * @param bytesPerBlock  estimated bytes per block for the radix trie's savings estimate
     * @param maxCacheEntries maximum registered prefix entries in the radix trie
     */
    public KvPrefixBlockPool(int blockSize, long maxByteBudget, long bytesPerBlock, int maxCacheEntries) {
        if (blockSize < 1) throw new IllegalArgumentException("blockSize must be >= 1");
        this.blockSize = blockSize;
        this.maxByteBudget = maxByteBudget;
        this.radixCache = new RadixPrefixCache(blockSize, maxCacheEntries, bytesPerBlock);
        this.blockData = new LinkedHashMap<>(16, 0.75f, true);   // access-order LRU
        this.blockBytes = new LinkedHashMap<>(16, 0.75f, true);
        this.blockRecurrentSnapshots = new LinkedHashMap<>(16, 0.75f, true);
        this.prefixEndBlockId = new LinkedHashMap<>();
        this.currentBytes = 0L;
    }

    /**
     * Allocate a fresh block ID (does NOT store anything — call
     * {@link #storeBlock(int, INDArray[], long)} after).
     */
    public int allocateBlockId() {
        return nextBlockId.getAndIncrement();
    }

    /**
     * Store KV slices for a block.
     *
     * <p>If the budget would be exceeded, the least-recently-used block is evicted first.
     * The data arrays are {@code dup()}'d so the caller retains ownership of the originals.</p>
     *
     * @param blockId   the ID allocated by {@link #allocateBlockId()}
     * @param kvSlices  per-layer KV slices, each shape [1, blockSize, kvH, headDim]
     * @param byteCost  total byte cost of this block (sum across all layers)
     */
    public void storeBlock(int blockId, INDArray[] kvSlices, long byteCost) {
        lock.writeLock().lock();
        try {
            // Evict LRU blocks until we are within budget (or budget is 0 = unlimited).
            while (maxByteBudget > 0 && currentBytes + byteCost > maxByteBudget && !blockData.isEmpty()) {
                if (!evictLruBlock(null)) break;
            }
            INDArray[] stored = new INDArray[kvSlices.length];
            for (int i = 0; i < kvSlices.length; i++) {
                stored[i] = kvSlices[i] != null ? kvSlices[i].dup() : null;
            }
            StoredBlock prev = blockData.put(blockId, new StoredBlock(stored));
            if (prev != null) {
                long prevCost = blockBytes.getOrDefault(blockId, 0L);
                currentBytes = Math.max(0, currentBytes - prevCost);
                prev.close();
            }
            blockBytes.put(blockId, byteCost);
            currentBytes += byteCost;
            log.trace("[KvPrefixBlockPool] stored blockId={} cost={}B totalBytes={}", blockId, byteCost, currentBytes);
        } finally {
            lock.writeLock().unlock();
        }
    }

    /**
     * Store a recurrent-state snapshot associated with a given prefix length.
     *
     * <p>The snapshot is a per-layer deep copy of the recurrent state after prefilling
     * exactly {@code prefixTokenCount} tokens. Valid only for exact-boundary reuse.</p>
     *
     * @param prefixTokenCount total tokens covered by the cached prefix (must be block-aligned)
     * @param lastBlockId      the block ID of the last block in this prefix (for LRU linkage)
     * @param stateSnapshot    map of recurrent-state-input-name → INDArray (will be dup'd)
     */
    public void storeRecurrentSnapshot(int prefixTokenCount, int lastBlockId,
                                       Map<String, INDArray> stateSnapshot) {
        if (stateSnapshot == null || stateSnapshot.isEmpty()) return;
        lock.writeLock().lock();
        try {
            Map<String, INDArray> snap = new java.util.LinkedHashMap<>();
            for (Map.Entry<String, INDArray> e : stateSnapshot.entrySet()) {
                snap.put(e.getKey(), e.getValue() != null ? e.getValue().dup() : null);
            }
            Map<String, INDArray> prevSnap = blockRecurrentSnapshots.put(lastBlockId, snap);
            if (prevSnap != null) {
                for (INDArray a : prevSnap.values()) {
                    if (a != null && !a.wasClosed()) try { a.close(); } catch (Exception ignore) {}
                }
            }
            prefixEndBlockId.put(prefixTokenCount, lastBlockId);
            log.trace("[KvPrefixBlockPool] stored recurrent snapshot for prefix={} lastBlockId={}",
                    prefixTokenCount, lastBlockId);
        } finally {
            lock.writeLock().unlock();
        }
    }

    /**
     * Look up and restore cached KV blocks into pre-allocated static KV buffers.
     *
     * <p>Uses the radix trie to find the longest matching prefix. Consecutive blocks backed by
     * the same contiguous {@link KvSlab} are coalesced into a single bulk copy per layer.
     * Returns the number of tokens restored (0 if no match, or a multiple of {@code blockSize}).</p>
     *
     * <p>The static KV buffers must have shape {@code [1, maxKvLen, kvH, headDim]}.
     * Blocks are written at positions {@code [0..blockSize-1], [blockSize..2*blockSize-1]},
     * etc. Caller is responsible for zeroing the buffers before calling this if they may
     * contain stale data.</p>
     *
     * @param tokenIds         the full prompt token sequence
     * @param staticKvBuffers  layer-keyed static KV buffers (in same key order as layerNames)
     * @param layerNames       ordered list of KV cache layer names (keys followed by values,
     *                         matching the iteration order of staticKvBuffers)
     * @return number of tokens successfully restored from cache (0 if no hit)
     */
    /**
     * Query both the in-VRAM radix cache and the optional L3 disk chunk store for the longest
     * mathematically valid prefix match (respecting SWA and recurrent-state invariants).
     * Ties prefer VRAM to avoid disk I/O.
     */
    public BestPrefixMatch lookupBestPrefix(int[] tokenIds, boolean requireRecurrent) {
        if (tokenIds == null || tokenIds.length < blockSize) {
            return BestPrefixMatch.NONE;
        }
        PrefixLookupResult vramLookup = radixCache.lookup(tokenIds);
        int vramMatched = 0;
        boolean vramHasRecurrent = false;
        int vramTerminalBlockId = -1;
        if (vramLookup.hasMatch() && vramLookup.getMatchedTokenCount() > 0) {
            int[] sharedIds = vramLookup.getSharedBlockIds();
            lock.readLock().lock();
            try {
                int validBlocks = 0;
                for (int i = 0; i < sharedIds.length; i++) {
                    if (!blockData.containsKey(sharedIds[i])) {
                        break;
                    }
                    validBlocks++;
                }
                if (validBlocks > 0) {
                    if (!requireRecurrent) {
                        vramMatched = Math.min(vramLookup.getMatchedTokenCount(), validBlocks * blockSize);
                        vramTerminalBlockId = sharedIds[validBlocks - 1];
                    } else {
                        // Walk backwards from the longest resident prefix to find the longest block boundary
                        // whose exact terminal blockId owns a live recurrent-state snapshot. Never key by
                        // integer length alone (prevents equal-length prompt collisions & past-hit loads,
                        // vLLM #79134).
                        for (int b = validBlocks; b >= 1; b--) {
                            int blockId = sharedIds[b - 1];
                            if (blockRecurrentSnapshots.containsKey(blockId)) {
                                vramMatched = b * blockSize;
                                vramHasRecurrent = true;
                                vramTerminalBlockId = blockId;
                                break;
                            }
                        }
                    }
                }
            } finally {
                lock.readLock().unlock();
            }
        }

        KvChunkDiskStore disk = this.diskStore;
        KvChunkDiskStore.DiskMatch diskMatch = disk != null
                ? disk.lookupLongestMatch(tokenIds, requireRecurrent)
                : KvChunkDiskStore.DiskMatch.NONE;
        int diskMatched = diskMatch.hasMatch() ? diskMatch.getMatchedTokenCount() : 0;

        totalLookups.incrementAndGet();
        if (vramMatched >= diskMatched && vramMatched > 0) {
            totalHits.incrementAndGet();
            totalHitTokens.addAndGet(vramMatched);
            return new BestPrefixMatch(vramMatched, false, vramHasRecurrent, null, vramTerminalBlockId);
        }
        if (diskMatched > 0) {
            totalHits.incrementAndGet();
            totalHitTokens.addAndGet(diskMatched);
            return new BestPrefixMatch(diskMatched, true, diskMatch.isHasRecurrentState(), diskMatch, -1);
        }
        return BestPrefixMatch.NONE;
    }

    /**
     * Restore the best matched prefix (from VRAM or L3 disk store) directly into
     * {@code staticKvBuffers} and optional {@code recurrentOut}.
     *
     * @return number of tokens restored (0 if no valid hit or restore failed)
     */
    public int restoreBestPrefix(BestPrefixMatch match,
                                 int[] tokenIds,
                                 Map<String, INDArray> staticKvBuffers,
                                 List<String> layerNames,
                                 Map<String, INDArray> recurrentOut) {
        if (match == null || !match.hasMatch()) {
            return 0;
        }
        if (match.isFromDisk()) {
            KvChunkDiskStore disk = this.diskStore;
            if (disk != null && match.diskMatch != null) {
                int loaded = disk.loadPrefixChunks(match.diskMatch, staticKvBuffers, layerNames, recurrentOut);
                if (loaded > 0) {
                    return loaded;
                }
            }
            // Fall back to VRAM if disk chunk became unavailable/corrupt.
            boolean needRecurrent = recurrentOut != null && match.isHasRecurrentSnapshot();
            return restoreFromVramAligned(tokenIds, match.getMatchedTokenCount(), -1,
                    needRecurrent, staticKvBuffers, layerNames, recurrentOut);
        }

        boolean needRecurrent = recurrentOut != null && match.isHasRecurrentSnapshot();
        return restoreFromVramAligned(tokenIds, match.getMatchedTokenCount(), match.getTerminalBlockId(),
                needRecurrent, staticKvBuffers, layerNames, recurrentOut);
    }

    private int restoreFromVramAligned(int[] tokenIds,
                                       int maxTokens,
                                       int expectedTerminalBlockId,
                                       boolean requireRecurrent,
                                       Map<String, INDArray> staticKvBuffers,
                                       List<String> layerNames,
                                       Map<String, INDArray> recurrentOut) {
        int[] terminalOut = new int[]{-1};
        int vramRestored = restoreBlocksFromVramOnly(tokenIds, maxTokens, staticKvBuffers, layerNames, terminalOut);
        if (vramRestored <= 0) {
            return 0;
        }
        if (recurrentOut != null) {
            int blockId = expectedTerminalBlockId >= 0 ? expectedTerminalBlockId : terminalOut[0];
            Map<String, INDArray> snap = blockId >= 0 ? getRecurrentSnapshotForBlock(blockId) : null;
            if (snap != null) {
                copyRecurrentSnapshot(snap, recurrentOut);
            } else if (requireRecurrent) {
                // Terminal block snapshot was evicted between lookup and restore — fail closed.
                return 0;
            }
        }
        return vramRestored;
    }

    private static void copyRecurrentSnapshot(Map<String, INDArray> snap, Map<String, INDArray> recurrentOut) {
        for (Map.Entry<String, INDArray> e : snap.entrySet()) {
            INDArray src = e.getValue();
            if (src == null || src.wasClosed()) continue;
            INDArray dst = recurrentOut.get(e.getKey());
            if (dst != null && !dst.wasClosed()) {
                dst.assign(src);
            } else {
                recurrentOut.put(e.getKey(), src);
            }
        }
    }

    public int restoreBlocks(int[] tokenIds, Map<String, INDArray> staticKvBuffers,
                             List<String> layerNames) {
        BestPrefixMatch best = lookupBestPrefix(tokenIds, false);
        if (best.isFromDisk()) {
            return restoreBestPrefix(best, tokenIds, staticKvBuffers, layerNames, null);
        }
        if (!best.hasMatch()) {
            return 0;
        }
        return restoreBlocksFromVramOnly(tokenIds, staticKvBuffers, layerNames);
    }

    private int restoreBlocksFromVramOnly(int[] tokenIds, Map<String, INDArray> staticKvBuffers,
                                          List<String> layerNames) {
        return restoreBlocksFromVramOnly(tokenIds, Integer.MAX_VALUE, staticKvBuffers, layerNames, null);
    }

    private int restoreBlocksFromVramOnly(int[] tokenIds, int maxTokens, Map<String, INDArray> staticKvBuffers,
                                          List<String> layerNames, int[] terminalBlockIdOut) {
        PrefixLookupResult result = radixCache.lookup(tokenIds);
        if (!result.hasMatch()) return 0;

        // Write lock guards access-order LinkedHashMap mutations on blockData.get(blockId).
        lock.writeLock().lock();
        try {
            int[] blockIds = result.getSharedBlockIds();
            int maxBlocksAllowed = maxTokens == Integer.MAX_VALUE
                    ? blockIds.length
                    : Math.min(blockIds.length, Math.max(0, maxTokens / blockSize));
            StoredBlock[] resolved = new StoredBlock[maxBlocksAllowed];
            int validBlocks = 0;
            for (int bi = 0; bi < maxBlocksAllowed; bi++) {
                int blockId = blockIds[bi];
                StoredBlock block = blockData.get(blockId);
                if (block == null) {
                    // Block was evicted — stop at the first hole; prefix is broken.
                    log.debug("[KvPrefixBlockPool] blockId={} not found (evicted); stopping at {} tokens",
                            blockId, validBlocks * blockSize);
                    break;
                }
                resolved[validBlocks++] = block;
            }
            if (validBlocks == 0) {
                return 0;
            }
            if (terminalBlockIdOut != null && terminalBlockIdOut.length > 0) {
                terminalBlockIdOut[0] = blockIds[validBlocks - 1];
            }
            int effectiveMatchTokens = Math.min(result.getMatchedTokenCount(), validBlocks * blockSize);

            int numLayers = layerNames.size();
            INDArray[] dstBuffers = new INDArray[numLayers];
            for (int li = 0; li < numLayers; li++) {
                dstBuffers[li] = staticKvBuffers.get(layerNames.get(li));
            }

            int restored = 0;
            int bi = 0;
            while (bi < validBlocks) {
                StoredBlock first = resolved[bi];
                int dstTokenOffset = bi * blockSize;
                if (first.slab != null) {
                    // Coalesce consecutive blocks from the same contiguous slab into one copy/layer.
                    int runEnd = bi + 1;
                    int runTokens = first.tokenCount;
                    int expectedNextSlabOffset = first.tokenOffsetInSlab + first.tokenCount;
                    while (runEnd < validBlocks) {
                        StoredBlock next = resolved[runEnd];
                        if (next.slab != first.slab || next.tokenOffsetInSlab != expectedNextSlabOffset) {
                            break;
                        }
                        runTokens += next.tokenCount;
                        expectedNextSlabOffset += next.tokenCount;
                        runEnd++;
                    }
                    int srcStart = first.tokenOffsetInSlab;
                    INDArray[] slabLayers = first.slab.layerSlabs;
                    int copyLayers = Math.min(numLayers, slabLayers.length);
                    for (int li = 0; li < copyLayers; li++) {
                        INDArray dstBuf = dstBuffers[li];
                        INDArray slabArr = slabLayers[li];
                        if (dstBuf == null || slabArr == null) continue;
                        INDArray src = (srcStart == 0 && runTokens == slabArr.shape()[1])
                                ? slabArr
                                : slabArr.get(
                                        NDArrayIndex.all(),
                                        NDArrayIndex.interval(srcStart, srcStart + runTokens),
                                        NDArrayIndex.all(),
                                        NDArrayIndex.all());
                        dstBuf.get(
                                NDArrayIndex.all(),
                                NDArrayIndex.interval(dstTokenOffset, dstTokenOffset + runTokens),
                                NDArrayIndex.all(),
                                NDArrayIndex.all()).assign(src);
                    }
                    restored += Math.min(runTokens, effectiveMatchTokens - dstTokenOffset);
                    bi = runEnd;
                } else {
                    INDArray[] slices = first.slices;
                    int copyLayers = Math.min(numLayers, slices.length);
                    for (int li = 0; li < copyLayers; li++) {
                        INDArray dstBuf = dstBuffers[li];
                        INDArray slice = slices[li];
                        if (dstBuf == null || slice == null) continue;
                        long sliceLen = slice.shape()[1];
                        dstBuf.get(
                                NDArrayIndex.all(),
                                NDArrayIndex.interval(dstTokenOffset, dstTokenOffset + sliceLen),
                                NDArrayIndex.all(),
                                NDArrayIndex.all()).assign(slice);
                    }
                    restored += Math.min(blockSize, effectiveMatchTokens - dstTokenOffset);
                    bi++;
                }
            }

            log.debug("[KvPrefixBlockPool] restored {} tokens from {} blocks", restored, validBlocks);
            return restored;

        } finally {
            lock.writeLock().unlock();
        }
    }

    /**
     * Retrieve the recurrent-state snapshot directly owned by a matched radix terminal {@code blockId},
     * or {@code null} if that exact block has no snapshot or was evicted.
     */
    public Map<String, INDArray> getRecurrentSnapshotForBlock(int terminalBlockId) {
        lock.readLock().lock();
        try {
            if (!blockData.containsKey(terminalBlockId)) {
                return null;
            }
            Map<String, INDArray> snap = blockRecurrentSnapshots.get(terminalBlockId);
            if (snap == null) return null;
            Map<String, INDArray> result = new LinkedHashMap<>();
            for (Map.Entry<String, INDArray> e : snap.entrySet()) {
                result.put(e.getKey(), e.getValue());
            }
            return result;
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * Retrieve the recurrent-state snapshot for an exact-boundary prefix hit, or null.
     *
     * <p><strong>Note:</strong> Prefer {@link #getRecurrentSnapshotForBlock(int)} or
     * {@link #lookupBestPrefix(int[], boolean)}/{@link #restoreBestPrefix} which disambiguate
     * equal-length distinct prompts by terminal radix {@code blockId}.</p>
     *
     * @param prefixTokenCount the number of tokens matched by the cache lookup
     * @return per-state-name snapshot map, or null if not available (partial hit or evicted)
     */
    public Map<String, INDArray> getRecurrentSnapshot(int prefixTokenCount) {
        lock.readLock().lock();
        try {
            Integer lastBlockId = prefixEndBlockId.get(prefixTokenCount);
            if (lastBlockId == null) return null;
            return getRecurrentSnapshotForBlock(lastBlockId);
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * Register the completed prefix in the radix trie.
     *
     * @param tokenIds the full token sequence whose prefix was stored
     * @param blockIds the block IDs allocated (one per block-aligned chunk)
     */
    public void registerPrefix(int[] tokenIds, int[] blockIds) {
        radixCache.register(tokenIds, blockIds);
    }

    /**
     * Extract and store a block-aligned prefix from completed static KV buffers.
     *
     * <p>Deduplicates any leading blocks already resident in the pool (avoiding redundant GPU
     * allocations and trie churn on multi-turn suffix chats) and copies only the newly added
     * suffix blocks into ref-counted contiguous per-layer slabs (up to {@link #SLAB_MAX_BLOCKS}
     * blocks per slab, single {@code dup()} per layer).</p>
     *
     * @param tokenIds            the full prompt token IDs
     * @param prefillLen          actual (non-padded) prefill length
     * @param staticKvBuffers     the filled static KV buffers (shape [1, maxKvLen, kvH, headDim])
     * @param layerNames          ordered layer names matching staticKvBuffers
     * @param recurrentState      the recurrent state after prefill, or null
     */
    /**
     * Find the start index of the last non-reply turn (e.g., user or tool message) strictly between
     * {@code floor} and {@code turnAt} (Basalt PR #5158 {@code user_turn_boundary}).
     */
    public static int findLastNonReplyTurnBoundary(int[] tokenIds,
                                                   int turnAt,
                                                   int floor,
                                                   int turnMarkerToken,
                                                   int replyRoleToken) {
        if (tokenIds == null || tokenIds.length == 0) {
            return -1;
        }
        int upper = Math.min(turnAt, tokenIds.length);
        int lower = Math.max(0, floor);
        if (upper - lower < 2) {
            return -1;
        }
        for (int i = upper - 1; i >= lower; i--) {
            if (tokenIds[i] == turnMarkerToken) {
                if (i + 1 < upper && tokenIds[i + 1] != replyRoleToken) {
                    return i;
                }
            }
        }
        return -1;
    }

    /**
     * Compute the block-aligned prompt-cache checkpoint token length right at the start of the last
     * user/tool turn, or {@code -1} when no distinct block-aligned checkpoint exists inside
     * {@code [blockSize, fullAlignedLen)}.
     */
    public int computeLastUserTurnCheckpointLength(int[] tokenIds,
                                                   int prefillLen,
                                                   int floor,
                                                   int turnMarkerToken,
                                                   int replyRoleToken) {
        if (tokenIds == null || prefillLen <= blockSize) {
            return -1;
        }
        int effectiveLen = Math.min(prefillLen, tokenIds.length);
        int boundary = findLastNonReplyTurnBoundary(tokenIds, effectiveLen, floor, turnMarkerToken, replyRoleToken);
        if (boundary < blockSize) {
            return -1;
        }
        int alignedBoundary = (boundary / blockSize) * blockSize;
        int fullAligned = (effectiveLen / blockSize) * blockSize;
        if (alignedBoundary < blockSize || alignedBoundary >= fullAligned) {
            return -1;
        }
        return alignedBoundary;
    }

    /**
     * Store a completed prefill into both the optional L3 disk store (forwarding any
     * {@link KvChunkDiskStore.KnownPrefix} so unchanged prefix blocks skip D2H and SHA-256
     * rehashing) and the VRAM prefix pool, while also retaining an explicit prompt-cache
     * checkpoint at the last user/tool turn boundary (Basalt PR #5183 + PR #5158).
     *
     * @return the block-aligned token length of the retained user/tool turn checkpoint, or {@code -1}
     */
    public int storeCompletedPrefillWithTurnCheckpoint(int[] tokenIds,
                                                       int prefillLen,
                                                       Map<String, INDArray> staticKvBuffers,
                                                       List<String> layerNames,
                                                       Map<String, INDArray> recurrentState,
                                                       int floor,
                                                       int turnMarkerToken,
                                                       int replyRoleToken,
                                                       KvChunkDiskStore.KnownPrefix knownPrefix) {
        KvChunkDiskStore disk = this.diskStore;
        if (disk != null && diskStoreTrigger == DiskStoreTrigger.EAGER) {
            disk.submitPrefixChunks(tokenIds, prefillLen, staticKvBuffers, layerNames, recurrentState, knownPrefix);
        }
        storeVramPrefixOnly(tokenIds, prefillLen, staticKvBuffers, layerNames, recurrentState);

        int checkpointLen = computeLastUserTurnCheckpointLength(
                tokenIds, prefillLen, floor, turnMarkerToken, replyRoleToken);
        if (checkpointLen > 0) {
            boolean hasRecurrentState = recurrentState != null && !recurrentState.isEmpty();
            if (!hasRecurrentState) {
                storeVramPrefixOnly(tokenIds, checkpointLen, staticKvBuffers, layerNames, null);
                lastTurnCheckpointsStored.incrementAndGet();
                return checkpointLen;
            }
        }
        return -1;
    }

    public long getLastTurnCheckpointsStored() {
        return lastTurnCheckpointsStored.get();
    }

    public void storeCompletedPrefill(int[] tokenIds, int prefillLen,
                                      Map<String, INDArray> staticKvBuffers,
                                      List<String> layerNames,
                                      Map<String, INDArray> recurrentState) {
        int numFullBlocks = prefillLen / blockSize;
        if (numFullBlocks == 0) {
            log.debug("[KvPrefixBlockPool] prefillLen={} < blockSize={} — nothing to store", prefillLen, blockSize);
            return;
        }
        boolean hasRecurrentState = recurrentState != null && !recurrentState.isEmpty();
        if (hasRecurrentState && numFullBlocks * blockSize != prefillLen) {
            log.debug("[KvPrefixBlockPool] skipping store for recurrent model: prefillLen={} is not block-aligned (blockSize={})",
                    prefillLen, blockSize);
            return;
        }
        // Persist the FULL block-aligned prefix to the optional L3 disk store BEFORE applying the
        // smaller VRAM budget clamp so long conversations (e.g. 48K+) survive restarts completely,
        // unless configured with DiskStoreTrigger.ON_PREEMPTION (vLLM #79158).
        KvChunkDiskStore disk = this.diskStore;
        if (disk != null && diskStoreTrigger == DiskStoreTrigger.EAGER) {
            disk.submitPrefixChunks(tokenIds, prefillLen, staticKvBuffers, layerNames, recurrentState);
        }
        storeVramPrefixOnly(tokenIds, prefillLen, staticKvBuffers, layerNames, recurrentState);
    }

    /**
     * Explicitly offload a preempted request's KV prefix and optional recurrent state to the
     * attached L3 disk store (vLLM #79158 {@code store_trigger="on_preemption"}).
     *
     * @return {@code true} if the disk store accepted the offload submission, {@code false} if no
     *         disk store is attached or the prefix has fewer than {@code blockSize} tokens
     */
    public boolean offloadOnPreemption(int[] tokenIds,
                                       int prefillLen,
                                       Map<String, INDArray> staticKvBuffers,
                                       List<String> layerNames,
                                       Map<String, INDArray> recurrentState,
                                       KvChunkDiskStore.KnownPrefix knownPrefix) {
        KvChunkDiskStore disk = this.diskStore;
        if (disk == null || prefillLen < blockSize) {
            return false;
        }
        boolean hasRecurrentState = recurrentState != null && !recurrentState.isEmpty();
        if (hasRecurrentState && (prefillLen % blockSize) != 0) {
            return false;
        }
        disk.submitPrefixChunks(tokenIds, prefillLen, staticKvBuffers, layerNames, recurrentState, knownPrefix);
        preemptionDiskOffloads.incrementAndGet();
        return true;
    }

    private void storeVramPrefixOnly(int[] tokenIds, int prefillLen,
                                     Map<String, INDArray> staticKvBuffers,
                                     List<String> layerNames,
                                     Map<String, INDArray> recurrentState) {
        int numFullBlocks = prefillLen / blockSize;
        if (numFullBlocks == 0) {
            log.debug("[KvPrefixBlockPool] prefillLen={} < blockSize={} — nothing to store", prefillLen, blockSize);
            return;
        }
        boolean hasRecurrentState = recurrentState != null && !recurrentState.isEmpty();
        if (hasRecurrentState && numFullBlocks * blockSize != prefillLen) {
            log.debug("[KvPrefixBlockPool] skipping store for recurrent model: prefillLen={} is not block-aligned (blockSize={})",
                    prefillLen, blockSize);
            return;
        }
        long bytesPerBlockActual = 0L;
        for (String layerName : layerNames) {
            INDArray buf = staticKvBuffers.get(layerName);
            if (buf != null && buf.rank() >= 4) {
                bytesPerBlockActual += buf.size(0) * blockSize * buf.size(2) * buf.size(3) * buf.dataType().width();
            }
        }
        if (maxByteBudget > 0 && bytesPerBlockActual > 0) {
            long maxBlocksFitting = maxByteBudget / bytesPerBlockActual;
            if (numFullBlocks > maxBlocksFitting) {
                if (hasRecurrentState || maxBlocksFitting <= 0) {
                    log.info("[KvPrefixBlockPool] skipping store: prefix KV ({}MB for {} blocks) exceeds pool budget ({}MB)",
                            (numFullBlocks * bytesPerBlockActual) / (1024 * 1024),
                            numFullBlocks,
                            maxByteBudget / (1024 * 1024));
                    return;
                }
                log.info("[KvPrefixBlockPool] clamping stored prefix from {} to {} blocks to fit {}MB pool budget without evicting root",
                        numFullBlocks, maxBlocksFitting, maxByteBudget / (1024 * 1024));
                numFullBlocks = (int) maxBlocksFitting;
            }
        }

        int coveredTokens = numFullBlocks * blockSize;
        int[] prefixTokenIds = new int[coveredTokens];
        System.arraycopy(tokenIds, 0, prefixTokenIds, 0, coveredTokens);

        int numLayers = layerNames.size();
        INDArray[] srcBuffers = new INDArray[numLayers];
        for (int li = 0; li < numLayers; li++) {
            srcBuffers[li] = staticKvBuffers.get(layerNames.get(li));
        }

        // Check for already-resident leading blocks so multi-turn suffix prefills never
        // re-copy or duplicate the shared prefix.
        PrefixLookupResult existing = radixCache.lookup(prefixTokenIds);

        lock.writeLock().lock();
        try {
            int[] blockIdsArr = new int[numFullBlocks];
            Set<Integer> protectedIds = new HashSet<>();
            int reusedBlocks = 0;
            if (existing.hasMatch()) {
                int[] matchedIds = existing.getSharedBlockIds();
                int maxCheck = Math.min(matchedIds.length, numFullBlocks);
                for (int i = 0; i < maxCheck; i++) {
                    int id = matchedIds[i];
                    StoredBlock existingBlock = blockData.get(id); // touches LRU so shared prefix stays hot
                    if (existingBlock == null || existingBlock.layerCount != numLayers) {
                        break;
                    }
                    blockIdsArr[i] = id;
                    protectedIds.add(id);
                    reusedBlocks++;
                }
            }

            if (reusedBlocks == numFullBlocks) {
                if (hasRecurrentState && coveredTokens == prefillLen && numFullBlocks > 0) {
                    int lastBlockId = blockIdsArr[numFullBlocks - 1];
                    if (!blockRecurrentSnapshots.containsKey(lastBlockId)) {
                        storeRecurrentSnapshot(coveredTokens, lastBlockId, recurrentState);
                    }
                }
                log.debug("[KvPrefixBlockPool] prefix already cached ({} blocks, {} tokens) — zero copies",
                        numFullBlocks, coveredTokens);
                return;
            }

            int newBlocksTotal = numFullBlocks - reusedBlocks;
            for (int chunkStart = reusedBlocks; chunkStart < numFullBlocks; chunkStart += SLAB_MAX_BLOCKS) {
                int chunkEnd = Math.min(chunkStart + SLAB_MAX_BLOCKS, numFullBlocks);
                int chunkBlocks = chunkEnd - chunkStart;
                long chunkByteCost = chunkBlocks * bytesPerBlockActual;

                // Evict older unrelated blocks before allocating the new slab.
                while (maxByteBudget > 0 && currentBytes + chunkByteCost > maxByteBudget && !blockData.isEmpty()) {
                    if (!evictLruBlock(protectedIds)) break;
                }

                int startTok = chunkStart * blockSize;
                int endTok = chunkEnd * blockSize;
                INDArray[] layerSlabs = new INDArray[numLayers];
                for (int li = 0; li < numLayers; li++) {
                    INDArray buf = srcBuffers[li];
                    if (buf == null) continue;
                    // Single contiguous D2D copy per layer for the entire slab chunk.
                    layerSlabs[li] = buf.get(
                            NDArrayIndex.all(),
                            NDArrayIndex.interval(startTok, endTok),
                            NDArrayIndex.all(),
                            NDArrayIndex.all()).dup();
                }

                KvSlab slab = new KvSlab(layerSlabs, chunkBlocks);
                for (int bi = chunkStart; bi < chunkEnd; bi++) {
                    int blockId = allocateBlockId();
                    int offsetInSlab = (bi - chunkStart) * blockSize;
                    blockData.put(blockId, new StoredBlock(slab, offsetInSlab, blockSize, numLayers));
                    blockBytes.put(blockId, bytesPerBlockActual);
                    currentBytes += bytesPerBlockActual;
                    blockIdsArr[bi] = blockId;
                    protectedIds.add(blockId);
                }
            }

            // Register full prefix in radix trie (reuses existing blockIds for shared prefix).
            registerPrefix(prefixTokenIds, blockIdsArr);
            totalStoredTokens.addAndGet((long) newBlocksTotal * blockSize);

            // Store recurrent snapshot if we have exactly block-aligned coverage.
            if (hasRecurrentState && coveredTokens == prefillLen && numFullBlocks > 0) {
                int lastBlockId = blockIdsArr[numFullBlocks - 1];
                storeRecurrentSnapshot(coveredTokens, lastBlockId, recurrentState);
            }

            log.info("[KvPrefixBlockPool] stored {} new blocks ({} reused, {} total) for {} tokens (prefillLen={} coveredTokens={})",
                    newBlocksTotal, reusedBlocks, numFullBlocks, prefixTokenIds.length, prefillLen, coveredTokens);
        } finally {
            lock.writeLock().unlock();
        }
    }

    /**
     * Current total byte usage of all stored blocks.
     */
    public long getCurrentBytes() {
        lock.readLock().lock();
        try { return currentBytes; }
        finally { lock.readLock().unlock(); }
    }

    /** Total radix-trie lookups issued through this pool (hit or miss). */
    public long getTotalLookups() { return totalLookups.get(); }

    /**
     * Record an externally-issued radix lookup (for callers that use
     * {@code getRadixCache().lookup} directly, e.g. hit-probing before buffer
     * allocation). Safe to call alongside {@link #restoreBlocks}, which records
     * its own lookup; double-counting within one request is acceptable because
     * both calls represent real lookups.
     */
    public void recordLookup(PrefixLookupResult result) {
        totalLookups.incrementAndGet();
        if (result != null && result.hasMatch() && result.getMatchedTokenCount() > 0) {
            totalHits.incrementAndGet();
            totalHitTokens.addAndGet(result.getMatchedTokenCount());
        }
    }

    /** Lookups that found a usable cached prefix. */
    public long getTotalHits() { return totalHits.get(); }

    /** Cache hit rate in [0,1]; 0 when no lookups have been issued. */
    public double getHitRate() {
        long lookups = totalLookups.get();
        return lookups == 0 ? 0.0d : (double) totalHits.get() / lookups;
    }

    /** Sum of tokens restored from cache across all hits. */
    public long getTotalHitTokens() { return totalHitTokens.get(); }

    /** Total prefill tokens covered by registered prefixes. */
    public long getTotalStoredTokens() { return totalStoredTokens.get(); }

    /** Current number of distinct stored blocks resident in the pool. */
    public int getResidentBlockCount() {
        lock.readLock().lock();
        try {
            return blockData.size();
        } finally {
            lock.readLock().unlock();
        }
    }

    /** Immutable snapshot of pool observability counters for status endpoints. */
    public Map<String, Object> toStatsMap() {
        Map<String, Object> stats = new LinkedHashMap<>();
        stats.put("blockSize", blockSize);
        stats.put("maxByteBudget", maxByteBudget);
        stats.put("residentBlocks", getResidentBlockCount());
        stats.put("currentBytes", getCurrentBytes());
        stats.put("totalLookups", getTotalLookups());
        stats.put("totalHits", getTotalHits());
        stats.put("hitRate", getHitRate());
        stats.put("totalHitTokens", getTotalHitTokens());
        stats.put("totalStoredTokens", getTotalStoredTokens());
        KvChunkDiskStore disk = this.diskStore;
        if (disk != null) {
            stats.putAll(disk.toStatsMap());
        } else {
            stats.put("diskEnabled", false);
        }
        return stats;
    }

    /**
     * Number of blocks currently in the pool.
     */
    public int blockCount() {
        lock.readLock().lock();
        try { return blockData.size(); }
        finally { lock.readLock().unlock(); }
    }

    /**
     * Clear all stored blocks and the radix trie. Frees all device memory.
     */
    public void clear() {
        lock.writeLock().lock();
        try {
            for (StoredBlock block : blockData.values()) {
                if (block != null) {
                    block.close();
                }
            }
            for (Map<String, INDArray> snap : blockRecurrentSnapshots.values()) {
                if (snap != null) {
                    for (INDArray a : snap.values()) {
                        if (a != null && !a.wasClosed()) try { a.close(); } catch (Exception ignore) {}
                    }
                }
            }
            blockData.clear();
            blockBytes.clear();
            blockRecurrentSnapshots.clear();
            prefixEndBlockId.clear();
            currentBytes = 0L;
            radixCache.clear();
            log.info("[KvPrefixBlockPool] cleared");
        } finally {
            lock.writeLock().unlock();
        }
    }

    @Override
    public void close() {
        // Flush and close disk store first (preserves on-disk chunks across restarts).
        KvChunkDiskStore disk = this.diskStore;
        if (disk != null) {
            try {
                disk.close();
            } catch (Exception e) {
                log.debug("[KvPrefixBlockPool] error closing disk store: {}", e.getMessage());
            }
        }
        clear();
    }

    // ── Internal helpers ────────────────────────────────────────────────────────────

    /**
     * Evict the least-recently-used block not in {@code protectedIds}. Caller holds the write lock.
     *
     * @return {@code true} if a block was evicted, {@code false} if no evictable block exists
     */
    private boolean evictLruBlock(Set<Integer> protectedIds) {
        if (blockData.isEmpty()) return false;
        Integer evictedId = null;
        StoredBlock evictedBlock = null;
        for (Map.Entry<Integer, StoredBlock> entry : blockData.entrySet()) {
            if (protectedIds != null && protectedIds.contains(entry.getKey())) {
                continue;
            }
            evictedId = entry.getKey();
            evictedBlock = entry.getValue();
            break;
        }
        if (evictedId == null) return false;

        long cost = blockBytes.getOrDefault(evictedId, 0L);
        blockData.remove(evictedId);
        blockBytes.remove(evictedId);
        currentBytes = Math.max(0, currentBytes - cost);
        if (evictedBlock != null) {
            evictedBlock.close();
        }
        // Remove recurrent snapshot if present
        Map<String, INDArray> snap = blockRecurrentSnapshots.remove(evictedId);
        if (snap != null) {
            for (INDArray a : snap.values()) {
                if (a != null && !a.wasClosed()) try { a.close(); } catch (Exception ignore) {}
            }
        }
        log.debug("[KvPrefixBlockPool] evicted LRU blockId={} (freed {}B, totalBytes={})",
                evictedId, cost, currentBytes);
        return true;
    }
}
