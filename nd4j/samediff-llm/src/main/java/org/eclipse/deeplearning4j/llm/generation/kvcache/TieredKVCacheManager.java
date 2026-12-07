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
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

/**
 * Three-tier KV cache manager composing GPU, Host, and Disk tiers.
 *
 * <p>This manager coordinates memory pressure across all three tiers,
 * cascading evictions from hot (GPU) to warm (host) to cold (disk)
 * storage. Restoration follows the reverse path, pulling from the
 * deepest available tier.</p>
 *
 * <h2>Pressure thresholds</h2>
 * <ul>
 *   <li>GPU: evict when free blocks &lt; 10% of total pool</li>
 *   <li>Host: evict to disk when host pool is full</li>
 * </ul>
 *
 * <h2>Priority ordering</h2>
 * <ul>
 *   <li>GPU hot: actively used by running sequences</li>
 *   <li>Host warm: recently evicted, fast to restore</li>
 *   <li>Disk cold: deeply evicted, requires async I/O</li>
 * </ul>
 *
 * @author Eclipse Deeplearning4j Contributors
 * @see PagedKVCache
 * @see KVCacheHostOffloader
 * @see KVCacheDiskOffloader
 */
@Slf4j
public class TieredKVCacheManager {

    /** Default GPU pressure threshold: evict when less than 10% free. */
    public static final double DEFAULT_GPU_PRESSURE_THRESHOLD = 0.10;

    @Getter
    private final PagedKVCache gpuCache;

    @Getter
    private final KVCacheHostOffloader hostOffloader;

    @Getter
    private final KVCacheDiskOffloader diskOffloader;

    /** Fraction of free GPU blocks below which pressure eviction triggers. */
    @Getter
    private final double gpuPressureThreshold;

    /**
     * LRU tracking for GPU blocks: maps blockId to sequence index.
     * Least-recently-used at head (access-ordered LinkedHashMap).
     */
    private final LinkedHashMap<Integer, Integer> gpuBlockLru;

    /**
     * LRU tracking for host blocks: maps blockId to timestamp.
     * Least-recently-used at head.
     */
    private final LinkedHashMap<Integer, Long> hostBlockLru;

    /**
     * Tracks original logical owner {@code int[]{seqIdx, logicalBlockIdx}} for blocks evicted
     * from GPU so {@link #restoreBlock(int)} allocates a fresh physical GPU block and remaps
     * the sequence's page table cleanly.
     */
    private final Map<Integer, int[]> evictedBlockOwners;

    /**
     * Create a two-tier (GPU &lt;-&gt; Host RAM) KV cache manager with default pressure threshold.
     *
     * @param gpuCache      the GPU-side paged KV cache
     * @param hostOffloader the host-side offloader
     */
    public TieredKVCacheManager(PagedKVCache gpuCache, KVCacheHostOffloader hostOffloader) {
        this(gpuCache, hostOffloader, null, DEFAULT_GPU_PRESSURE_THRESHOLD);
    }

    /**
     * Create a two-tier (GPU &lt;-&gt; Host RAM) KV cache manager with custom pressure threshold.
     */
    public TieredKVCacheManager(PagedKVCache gpuCache, KVCacheHostOffloader hostOffloader,
                                double gpuPressureThreshold) {
        this(gpuCache, hostOffloader, null, gpuPressureThreshold);
    }

    /**
     * Create a tiered KV cache manager with default pressure threshold.
     *
     * @param gpuCache      the GPU-side paged KV cache
     * @param hostOffloader the host-side offloader
     * @param diskOffloader the disk-side offloader (may be null for 2-tier GPU&lt;-&gt;Host mode)
     */
    public TieredKVCacheManager(PagedKVCache gpuCache, KVCacheHostOffloader hostOffloader,
                                 KVCacheDiskOffloader diskOffloader) {
        this(gpuCache, hostOffloader, diskOffloader, DEFAULT_GPU_PRESSURE_THRESHOLD);
    }

    /**
     * Create a tiered KV cache manager with custom pressure threshold.
     *
     * @param gpuCache              the GPU-side paged KV cache
     * @param hostOffloader         the host-side offloader
     * @param diskOffloader         the disk-side offloader
     * @param gpuPressureThreshold  fraction of free blocks below which to trigger eviction
     */
    public TieredKVCacheManager(PagedKVCache gpuCache, KVCacheHostOffloader hostOffloader,
                                 KVCacheDiskOffloader diskOffloader, double gpuPressureThreshold) {
        this.gpuCache = gpuCache;
        this.hostOffloader = hostOffloader;
        this.diskOffloader = diskOffloader;
        this.gpuPressureThreshold = gpuPressureThreshold;

        this.gpuBlockLru = new LinkedHashMap<>(16, 0.75f, true);
        this.hostBlockLru = new LinkedHashMap<>(16, 0.75f, true);
        this.evictedBlockOwners = new LinkedHashMap<>();
    }

    /**
     * Record a GPU block access for LRU tracking.
     *
     * @param blockId the accessed block ID
     * @param seqIdx  the sequence that accessed it
     */
    public void touchGpuBlock(int blockId, int seqIdx) {
        gpuBlockLru.put(blockId, seqIdx);
    }

    /**
     * Record a host block access for LRU tracking.
     *
     * @param blockId the accessed block ID
     */
    public void touchHostBlock(int blockId) {
        hostBlockLru.put(blockId, System.nanoTime());
    }

    /**
     * Check memory pressure across tiers and cascade evictions as needed.
     *
     * <p>If the GPU pool has less than {@code gpuPressureThreshold} fraction
     * of blocks free, evicts the LRU GPU blocks to host. If host is also
     * full, cascades further to disk.</p>
     */
    public void checkPressure() {
        int totalBlocks = gpuCache.getNumBlocks();
        int freeBlocks = gpuCache.getNumFreeBlocks();
        double freeRatio = (double) freeBlocks / totalBlocks;

        if (freeRatio < gpuPressureThreshold) {
            // Calculate how many blocks to evict to reach threshold + 5% headroom
            int targetFree = (int) Math.ceil(totalBlocks * (gpuPressureThreshold + 0.05));
            int toEvict = targetFree - freeBlocks;

            log.info("GPU pressure detected: {}/{} free ({}%), evicting {} blocks",
                    freeBlocks, totalBlocks, String.format("%.1f", freeRatio * 100), toEvict);

            List<Integer> gpuEvictionCandidates = getGpuLruBlockIds(toEvict);
            for (int blockId : gpuEvictionCandidates) {
                evictFromGpu(blockId);
            }
        }

        // Check host pressure: if host is at capacity and disk tier is configured
        if (diskOffloader != null && hostOffloader.getHostBlockCount() >= hostOffloader.getMaxHostBlocks()) {
            // Evict oldest host blocks to disk
            List<Integer> hostEvictionCandidates = getHostLruBlockIds(
                    Math.max(1, hostOffloader.getMaxHostBlocks() / 20)); // Evict 5%
            for (int blockId : hostEvictionCandidates) {
                evictFromHost(blockId);
            }
        }
    }

    /**
     * Evict a specific GPU block to host-only CPU memory and release the physical GPU block
     * back into {@link PagedKVCache}'s free pool.
     *
     * @param blockId the physical block ID to evict from GPU
     */
    public void evictFromGpu(int blockId) {
        // Extract key/value from GPU pool for this block
        INDArray gpuKey = gpuCache.getKeyBlockPool().get(
                NDArrayIndex.point(blockId), NDArrayIndex.all(),
                NDArrayIndex.all(), NDArrayIndex.all());
        INDArray gpuValue = gpuCache.getValueBlockPool().get(
                NDArrayIndex.point(blockId), NDArrayIndex.all(),
                NDArrayIndex.all(), NDArrayIndex.all());

        // Evict to host-only CPU memory (copies data without migrating host buffer to GPU)
        hostOffloader.evictBlock(blockId, gpuKey, gpuValue);
        touchHostBlock(blockId);

        // Detach from owning page-table entry and return the physical GPU block to free pool
        int[] owner = gpuCache.detachAndFreeSingleBlock(blockId);
        if (owner != null) {
            evictedBlockOwners.put(blockId, owner);
        }

        // Remove from GPU LRU tracking
        gpuBlockLru.remove(blockId);

        log.trace("Evicted block {} from GPU to host (owner={})", blockId, owner != null ? owner[0] : -1);
    }

    /**
     * Evict a specific host block to disk storage (no-op if no disk tier is configured).
     *
     * @param blockId the block key to evict from host
     */
    public void evictFromHost(int blockId) {
        if (diskOffloader == null) {
            return;
        }
        KVCacheHostOffloader.KVBlockPair pair = hostOffloader.restoreBlock(blockId);
        if (pair == null) {
            log.trace("Block {} not in host memory, cannot evict to disk", blockId);
            return;
        }

        // Async write to disk
        diskOffloader.evictToDisk(blockId, pair.getKey(), pair.getValue());

        // Release from host
        hostOffloader.releaseBlock(blockId);
        hostBlockLru.remove(blockId);

        log.trace("Evicted block {} from host to disk", blockId);
    }

    /**
     * Restore a block from the deepest available tier back to GPU, allocating a fresh physical
     * GPU block and remapping its owning sequence's page table if it was detached on eviction.
     *
     * @param blockId the evicted block key to restore
     * @return future completing when the block has been restored to GPU
     */
    public CompletableFuture<Void> restoreBlock(int blockId) {
        // Try host first
        if (hostOffloader.hasBlock(blockId)) {
            int[] owner = evictedBlockOwners.remove(blockId);
            int targetPhysBlockId = owner != null
                    ? gpuCache.allocateAndBindBlock(owner[0], owner[1])
                    : blockId;
            INDArray destKey = gpuCache.getKeyBlockPool().get(
                    NDArrayIndex.point(targetPhysBlockId), NDArrayIndex.all(),
                    NDArrayIndex.all(), NDArrayIndex.all());
            INDArray destValue = gpuCache.getValueBlockPool().get(
                    NDArrayIndex.point(targetPhysBlockId), NDArrayIndex.all(),
                    NDArrayIndex.all(), NDArrayIndex.all());
            if (hostOffloader.copyBlockToGpu(blockId, destKey, destValue)) {
                hostOffloader.releaseBlock(blockId);
                hostBlockLru.remove(blockId);
                touchGpuBlock(targetPhysBlockId, owner != null ? owner[0] : -1);
                log.trace("Restored block {} from host to GPU physical block {}", blockId, targetPhysBlockId);
                return CompletableFuture.completedFuture(null);
            }
        }

        // Try disk (3-tier mode only)
        if (diskOffloader != null && diskOffloader.hasBlock(blockId)) {
            return diskOffloader.restoreFromDisk(blockId).thenAccept(pair -> {
                int[] owner = evictedBlockOwners.remove(blockId);
                int targetPhysBlockId = owner != null
                        ? gpuCache.allocateAndBindBlock(owner[0], owner[1])
                        : blockId;
                copyToGpuPool(targetPhysBlockId, pair.getKey(), pair.getValue());
                pair.close();
                diskOffloader.releaseBlock(blockId);
                touchGpuBlock(targetPhysBlockId, owner != null ? owner[0] : -1);
                log.trace("Restored block {} from disk to GPU physical block {}", blockId, targetPhysBlockId);
            });
        }

        return CompletableFuture.failedFuture(
                new IllegalStateException("Block " + blockId + " not found in any tier"));
    }

    /**
     * Get a summary of the current state across all tiers.
     */
    public String getStats() {
        int gpuUsed = gpuCache.getNumBlocks() - gpuCache.getNumFreeBlocks();
        int diskUsed = diskOffloader != null ? diskOffloader.getDiskBlockCount() : 0;
        int diskMax = diskOffloader != null ? diskOffloader.getMaxDiskBlocks() : 0;
        return String.format(
                "TieredKVCache[GPU=%d/%d, Host=%d/%d, Disk=%d/%d]",
                gpuUsed, gpuCache.getNumBlocks(),
                hostOffloader.getHostBlockCount(), hostOffloader.getMaxHostBlocks(),
                diskUsed, diskMax);
    }

    // ========== Internal Helpers ==========

    /**
     * Get the N least-recently-used GPU block IDs.
     */
    private List<Integer> getGpuLruBlockIds(int count) {
        List<Integer> result = new ArrayList<>();
        for (Map.Entry<Integer, Integer> entry : gpuBlockLru.entrySet()) {
            if (result.size() >= count) break;
            result.add(entry.getKey());
        }
        return result;
    }

    /**
     * Get the N least-recently-used host block IDs.
     */
    private List<Integer> getHostLruBlockIds(int count) {
        List<Integer> result = new ArrayList<>();
        for (Map.Entry<Integer, Long> entry : hostBlockLru.entrySet()) {
            if (result.size() >= count) break;
            result.add(entry.getKey());
        }
        return result;
    }

    /**
     * Copy key/value data into the GPU block pool at the given block position.
     */
    private void copyToGpuPool(int blockId, INDArray key, INDArray value) {
        INDArray destKey = gpuCache.getKeyBlockPool().get(
                NDArrayIndex.point(blockId), NDArrayIndex.all(),
                NDArrayIndex.all(), NDArrayIndex.all());
        INDArray destValue = gpuCache.getValueBlockPool().get(
                NDArrayIndex.point(blockId), NDArrayIndex.all(),
                NDArrayIndex.all(), NDArrayIndex.all());

        destKey.assign(key);
        destValue.assign(value);
        touchGpuBlock(blockId, -1);
    }
}
