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
import org.bytedeco.javacpp.Pointer;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HybridDataBuffer;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Host-side offloader for evicted KV cache blocks with pinned memory and LRU eviction.
 *
 * <p>When GPU memory is constrained, KV cache blocks from idle or low-priority sequences
 * can be evicted to pinned host memory. This class manages a pool of pinned host buffers
 * and provides async-capable copy operations for eviction and restoration.</p>
 *
 * <h2>Two-tier memory hierarchy</h2>
 * <pre>
 * GPU (hot):   [block pool] ← active sequences, fast access
 *                   ↕ evict/restore (async DMA)
 * Host (warm):  [pinned buffers] ← idle sequences, async restore overlapped with decode
 * </pre>
 *
 * <h2>Eviction policy</h2>
 * <p>Uses LRU (Least Recently Used) to select which host-side blocks to discard when
 * the host buffer pool is full. Host eviction is less costly than GPU eviction since
 * the blocks can always be recomputed from the token sequence.</p>
 *
 * <h2>Async overlap</h2>
 * <p>Restoration of a KV cache block from host to GPU is initiated before the sequence
 * needs it (when the scheduler decides to resume a previously-paused sequence).
 * The host-to-GPU DMA transfer overlaps with other sequences' decode steps.</p>
 *
 * <h2>Usage with PagedKVCache</h2>
 * <pre>
 * // Evict blocks when GPU is low
 * for (int blockId : blocksToEvict) {
 *     INDArray gpuKey = pagedCache.getKeyBlock(blockId);
 *     INDArray gpuVal = pagedCache.getValueBlock(blockId);
 *     offloader.evictBlock(blockId, gpuKey, gpuVal);
 *     pagedCache.freeBlock(blockId);
 * }
 *
 * // Restore blocks when sequence resumes
 * for (int blockId : blocksToRestore) {
 *     int newGpuBlockId = pagedCache.allocateBlock();
 *     KVBlockPair restored = offloader.restoreBlock(blockId);
 *     pagedCache.writeBlock(newGpuBlockId, restored.key, restored.value);
 * }
 * </pre>
 *
 * @author Eclipse Deeplearning4j Contributors
 * @see PagedKVCache
 * @see KVCachePrefixTree
 */
@Slf4j
public class KVCacheHostOffloader implements AutoCloseable {

    /** Default maximum number of blocks to keep in host memory. */
    public static final int DEFAULT_MAX_HOST_BLOCKS = 1024;
    /** Minimum pinned bounce DMA buffer size (1 MiB, Basalt PR #5403). */
    public static final long MIN_BOUNCE_BYTES = 1L << 20;
    /** Maximum pinned bounce DMA buffer size (128 MiB, Basalt PR #5403). */
    public static final long MAX_BOUNCE_BYTES = 128L << 20;
    /** Default aggregate RAM headroom budget when unconfigured (4 GiB). */
    public static final long DEFAULT_RAM_HEADROOM_BYTES = 4L << 30;

    /**
     * Configuration for bounded host-memory registration and multi-card bounce DMA budgeting
     * (ported from Basalt PR #5403 &amp; commit 49820ba024).
     */
    public static final class BounceDmaConfig {
        @Getter private final boolean boundedHostRegistration;
        @Getter private final long ramHeadroomBytes;
        @Getter private final int cardCount;
        @Getter private final long maxBounceBytes;

        public BounceDmaConfig(boolean boundedHostRegistration, long ramHeadroomBytes,
                               int cardCount, long maxBounceBytes) {
            this.boundedHostRegistration = boundedHostRegistration;
            this.ramHeadroomBytes = Math.max(0L, ramHeadroomBytes);
            this.cardCount = Math.max(1, cardCount);
            this.maxBounceBytes = Math.max(MIN_BOUNCE_BYTES, Math.min(MAX_BOUNCE_BYTES, maxBounceBytes));
        }

        public static BounceDmaConfig defaults() {
            return new BounceDmaConfig(true, DEFAULT_RAM_HEADROOM_BYTES, 1, MAX_BOUNCE_BYTES);
        }

        public static BounceDmaConfig bounded(long ramHeadroomBytes, int cardCount) {
            return new BounceDmaConfig(true, ramHeadroomBytes, cardCount, MAX_BOUNCE_BYTES);
        }
    }

    /**
     * Compute the reusable pinned bounce buffer size in bytes for pageable checkpoint / host-pool
     * DMA transfers, clamping to {@code [1 MiB, 128 MiB]} and budgeting aggregate multi-card bounce
     * allocation against host RAM headroom (Basalt PR #5403 &amp; commit 49820ba024).
     */
    public static long computeBounceBytes(long transferBytes, boolean poolHasPageable,
                                          long ramHeadroomBytes, int cardCount, long maxBounceCap) {
        long cap = Math.max(MIN_BOUNCE_BYTES, Math.min(MAX_BOUNCE_BYTES, maxBounceCap));
        if (ramHeadroomBytes > 0L) {
            int cards = Math.max(1, cardCount);
            // Reserve at most 25% of aggregate RAM headroom across all cards for bounce DMA buffers.
            long perCardCap = (ramHeadroomBytes / 4L) / cards;
            if (perCardCap > 0L) {
                cap = Math.min(cap, Math.max(MIN_BOUNCE_BYTES, perCardCap));
            } else {
                cap = MIN_BOUNCE_BYTES;
            }
        }
        if (!poolHasPageable) {
            return MIN_BOUNCE_BYTES;
        }
        long clamped = Math.max(MIN_BOUNCE_BYTES, Math.min(cap, Math.max(transferBytes, MIN_BOUNCE_BYTES)));
        return clamped;
    }

    /** Block dimensions: [blockSize, numKvHeads, headDim]. */
    @Getter
    private final int blockSize;

    @Getter
    private final int numKvHeads;

    @Getter
    private final int headDim;

    @Getter
    private final DataType dataType;

    /** Maximum host blocks before LRU eviction kicks in. */
    @Getter
    private final int maxHostBlocks;

    /** Bounded-registration bounce DMA configuration. */
    @Getter
    private final BounceDmaConfig bounceDmaConfig;

    /** Computed reusable bounce buffer budget in bytes (clamped to [1 MiB, 128 MiB]). */
    @Getter
    private final long bounceBufferBytes;

    /** Reusable 1-block accelerator staging buffer for pageable-host <-> GPU bounce DMA. */
    private INDArray reusableBounceStaging;

    /**
     * LRU-ordered map of physical block ID to host-side KV block pair.
     * Least-recently-used entries are at the head (insertion order with access reordering).
     */
    private final LinkedHashMap<Integer, KVBlockPair> hostBlocks;

    /** Pool of pre-allocated host-only CPU-owned buffers for reuse. */
    private final Deque<INDArray> freeKeyBuffers;
    private final Deque<INDArray> freeValueBuffers;

    /** Monotonic host block key generator so physical GPU block reuse never collides. */
    private final AtomicInteger nextHostKey = new AtomicInteger(1_000_000);

    /** Single-thread daemon executor for async eviction and prefetch transfers. */
    private static final AtomicInteger ASYNC_THREAD_SEQ = new AtomicInteger(1);
    private final ExecutorService transferExecutor;

    /** Total number of blocks currently in host memory. */
    @Getter
    private int hostBlockCount;

    // Statistics
    @Getter private long evictionCount;
    @Getter private long restorationCount;
    @Getter private long hostEvictionCount;
    @Getter private long asyncPrefetchCount;
    @Getter private long bounceTransferCount;
    private long evictionTimeMs;
    private long restorationTimeMs;

    /**
     * A key-value block pair stored in host memory.
     */
    public static class KVBlockPair {
        @Getter
        private final INDArray key;

        @Getter
        private final INDArray value;

        /** Original physical block ID on GPU (for tracking). */
        @Getter
        private final int originalBlockId;

        public KVBlockPair(INDArray key, INDArray value, int originalBlockId) {
            this.key = key;
            this.value = value;
            this.originalBlockId = originalBlockId;
        }

        /** Close and free both host arrays. */
        public void close() {
            if (key != null && !key.wasClosed()) {
                key.close();
            }
            if (value != null && !value.wasClosed()) {
                value.close();
            }
        }
    }

    /**
     * Create a KV cache host offloader.
     *
     * @param blockSize     tokens per KV cache block
     * @param numKvHeads    number of KV attention heads
     * @param headDim       dimension per head
     * @param dataType      data type for KV tensors
     * @param maxHostBlocks maximum blocks to keep in host memory
     * @param preallocate   number of host buffer pairs to pre-allocate
     */
    public KVCacheHostOffloader(int blockSize, int numKvHeads, int headDim,
                                DataType dataType, int maxHostBlocks, int preallocate) {
        this(blockSize, numKvHeads, headDim, dataType, maxHostBlocks, preallocate, BounceDmaConfig.defaults());
    }

    /**
     * Create a KV cache host offloader with explicit bounded-registration bounce DMA configuration.
     */
    public KVCacheHostOffloader(int blockSize, int numKvHeads, int headDim,
                                DataType dataType, int maxHostBlocks, int preallocate,
                                BounceDmaConfig bounceDmaConfig) {
        this.blockSize = blockSize;
        this.numKvHeads = numKvHeads;
        this.headDim = headDim;
        this.dataType = dataType;
        this.maxHostBlocks = maxHostBlocks;
        this.bounceDmaConfig = bounceDmaConfig != null ? bounceDmaConfig : BounceDmaConfig.defaults();
        long blockBytes = (long) blockSize * (long) numKvHeads * (long) headDim * (long) dataType.width();
        this.bounceBufferBytes = computeBounceBytes(
                blockBytes,
                this.bounceDmaConfig.isBoundedHostRegistration(),
                this.bounceDmaConfig.getRamHeadroomBytes(),
                this.bounceDmaConfig.getCardCount(),
                this.bounceDmaConfig.getMaxBounceBytes());
        this.hostBlockCount = 0;

        // Use access-ordered LinkedHashMap for LRU behavior
        this.hostBlocks = new LinkedHashMap<>(16, 0.75f, true);

        this.freeKeyBuffers = new ArrayDeque<>(preallocate);
        this.freeValueBuffers = new ArrayDeque<>(preallocate);
        this.transferExecutor = Executors.newSingleThreadExecutor(new ThreadFactory() {
            @Override
            public Thread newThread(Runnable r) {
                Thread t = new Thread(r, "kv-host-offload-" + ASYNC_THREAD_SEQ.getAndIncrement());
                t.setDaemon(true);
                return t;
            }
        });

        // Pre-allocate host-only CPU-owned pageable buffers (0 bytes GPU VRAM on CUDA/Vulkan)
        for (int i = 0; i < preallocate; i++) {
            freeKeyBuffers.push(allocateHostBuffer());
            freeValueBuffers.push(allocateHostBuffer());
        }

        log.info("KVCacheHostOffloader: maxBlocks={}, preallocated={}, blockShape=[{},{},{}], dtype={}, bounceBytes={}",
                maxHostBlocks, preallocate, blockSize, numKvHeads, headDim, dataType, bounceBufferBytes);
    }

    /**
     * Allocate a unique monotonic key for storing an evicted block independently of its
     * physical GPU block ID (which is immediately freed and reused by other sequences).
     */
    public int allocateHostKey() {
        return nextHostKey.getAndIncrement();
    }

    /**
     * Create with default settings.
     */
    public KVCacheHostOffloader(int blockSize, int numKvHeads, int headDim, DataType dataType) {
        this(blockSize, numKvHeads, headDim, dataType, DEFAULT_MAX_HOST_BLOCKS, 0);
    }

    /**
     * Evict a KV cache block from GPU to host-only CPU memory.
     *
     * <p>Copies the key and value tensors for the given block from GPU to host-only CPU-owned
     * buffers without allocating GPU VRAM for the host copies or mutating the GPU block pool's
     * device-freshness state. The caller is responsible for freeing the GPU block after this call.</p>
     *
     * <p>If the host pool is full, the least-recently-used host block is discarded
     * to make room.</p>
     *
     * @param blockId   the key under which to store the evicted block in host memory
     * @param gpuKey    GPU key tensor for this block, shape [blockSize, numKvHeads, headDim]
     * @param gpuValue  GPU value tensor for this block, same shape
     */
    public synchronized void evictBlock(int blockId, INDArray gpuKey, INDArray gpuValue) {
        long startMs = System.currentTimeMillis();

        // Evict LRU host block if at capacity (only if inserting a new key)
        if (!hostBlocks.containsKey(blockId) && hostBlockCount >= maxHostBlocks) {
            evictLruHostBlock();
        }

        // Get or allocate host-only CPU-owned buffers
        INDArray hostKey = getOrAllocateKeyBuffer();
        INDArray hostValue = getOrAllocateValueBuffer();

        // Copy GPU -> Host-only buffer without launching a GPU op on hostKey/hostValue
        copyGpuSliceToHostBuffer(gpuKey, hostKey);
        copyGpuSliceToHostBuffer(gpuValue, hostValue);

        // Store in LRU map
        KVBlockPair pair = new KVBlockPair(hostKey, hostValue, blockId);
        KVBlockPair existing = hostBlocks.put(blockId, pair);
        if (existing != null) {
            returnKeyBuffer(existing.getKey());
            returnValueBuffer(existing.getValue());
        } else {
            hostBlockCount++;
        }

        evictionCount++;
        evictionTimeMs += System.currentTimeMillis() - startMs;

        log.trace("Evicted block {} to host (hostBlocks={})", blockId, hostBlockCount);
    }

    /**
     * Asynchronously evict a KV cache block to host-only CPU memory.
     */
    public CompletableFuture<Void> evictBlockAsync(int blockId, INDArray gpuKey, INDArray gpuValue) {
        int activeDevice = resolveCurrentDevice();
        return CompletableFuture.runAsync(() -> {
            bindThreadDevice(activeDevice);
            evictBlock(blockId, gpuKey, gpuValue);
        }, transferExecutor);
    }

    /**
     * Restore a KV cache block from host memory.
     *
     * @param blockId the key to restore
     * @return the host-side key-value pair, or null if the block is not in host memory
     */
    public synchronized KVBlockPair restoreBlock(int blockId) {
        long startMs = System.currentTimeMillis();

        KVBlockPair pair = hostBlocks.get(blockId);
        if (pair == null) {
            log.trace("Block {} not found in host memory", blockId);
            return null;
        }

        restorationCount++;
        restorationTimeMs += System.currentTimeMillis() - startMs;

        log.trace("Restored block {} from host", blockId);
        return pair;
    }

    /**
     * Copy a host-resident KV block directly into target GPU block pool slices without
     * migrating the host-only buffer onto GPU VRAM or disturbing other blocks in the pool.
     *
     * @param blockId         the host block key
     * @param dstGpuKeySlice  target GPU key block slice [blockSize, numKvHeads, headDim]
     * @param dstGpuValSlice  target GPU value block slice [blockSize, numKvHeads, headDim]
     * @return true if the block existed and was copied, false otherwise
     */
    public synchronized boolean copyBlockToGpu(int blockId, INDArray dstGpuKeySlice, INDArray dstGpuValSlice) {
        KVBlockPair pair = restoreBlock(blockId);
        if (pair == null) {
            return false;
        }
        copyHostBufferToGpuSlice(pair.getKey(), dstGpuKeySlice);
        copyHostBufferToGpuSlice(pair.getValue(), dstGpuValSlice);
        return true;
    }

    /**
     * Asynchronously prefetch / touch a host-resident block on the background transfer thread
     * so its pages are hot in CPU cache before {@link #copyBlockToGpu(int, INDArray, INDArray)}.
     */
    public CompletableFuture<KVBlockPair> prefetchBlockAsync(int blockId) {
        return CompletableFuture.supplyAsync(() -> {
            KVBlockPair pair;
            synchronized (this) {
                pair = hostBlocks.get(blockId);
                if (pair != null) {
                    asyncPrefetchCount++;
                }
            }
            if (pair != null) {
                ensureHostFresh(pair.getKey());
                ensureHostFresh(pair.getValue());
            }
            return pair;
        }, transferExecutor);
    }

    /**
     * Release a block from host memory after it has been restored to GPU.
     *
     * <p>Returns the host buffers to the free pool for reuse.</p>
     *
     * @param blockId the key to release from host
     */
    public synchronized void releaseBlock(int blockId) {
        KVBlockPair pair = hostBlocks.remove(blockId);
        if (pair != null) {
            returnKeyBuffer(pair.getKey());
            returnValueBuffer(pair.getValue());
            hostBlockCount--;
            log.trace("Released host block {} (hostBlocks={})", blockId, hostBlockCount);
        }
    }

    /**
     * Check whether a block is currently stored in host memory.
     *
     * @param blockId the block key
     * @return true if the block is in host memory
     */
    public synchronized boolean hasBlock(int blockId) {
        return hostBlocks.containsKey(blockId);
    }

    /**
     * Get performance statistics.
     */
    public synchronized String getStats() {
        double avgEvictMs = evictionCount > 0 ? (double) evictionTimeMs / evictionCount : 0;
        double avgRestoreMs = restorationCount > 0 ? (double) restorationTimeMs / restorationCount : 0;
        return String.format(
                "KVCacheHostOffloader[hosted=%d/%d, evictions=%d(avg=%.1fms), restorations=%d(avg=%.1fms), asyncPrefetches=%d, hostEvictions=%d, freeBuffers=%d]",
                hostBlockCount, maxHostBlocks, evictionCount, avgEvictMs,
                restorationCount, avgRestoreMs, asyncPrefetchCount, hostEvictionCount,
                freeKeyBuffers.size());
    }

    @Override
    public synchronized void close() {
        transferExecutor.shutdownNow();
        // Close all hosted blocks
        for (KVBlockPair pair : hostBlocks.values()) {
            pair.close();
        }
        hostBlocks.clear();

        // Close free buffer pools
        while (!freeKeyBuffers.isEmpty()) {
            freeKeyBuffers.pop().close();
        }
        while (!freeValueBuffers.isEmpty()) {
            freeValueBuffers.pop().close();
        }

        // Close reusable bounce staging buffer if allocated
        if (reusableBounceStaging != null && !reusableBounceStaging.wasClosed()) {
            reusableBounceStaging.close();
        }
        reusableBounceStaging = null;

        hostBlockCount = 0;
        log.info("KVCacheHostOffloader closed. Final stats: {}", getStats());
    }

    /** Total pageable CPU-only bytes currently held across active and pooled host blocks. */
    public synchronized long getPageablePoolBytes() {
        long blockBytes = (long) blockSize * (long) numKvHeads * (long) headDim * (long) dataType.width();
        long totalBlocks = (long) hostBlocks.size() * 2L + freeKeyBuffers.size() + freeValueBuffers.size();
        return totalBlocks * blockBytes;
    }

    private INDArray getOrCreateReusableBounceStaging() {
        if (reusableBounceStaging == null || reusableBounceStaging.wasClosed()) {
            try (MemoryWorkspace ignored = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                reusableBounceStaging = Nd4j.createUninitialized(dataType, blockSize, numKvHeads, headDim);
            }
        }
        return reusableBounceStaging;
    }

    // ========== Internal Helpers ==========

    /**
     * Evict the least-recently-used block from host memory.
     */
    private void evictLruHostBlock() {
        if (hostBlocks.isEmpty()) return;

        // LinkedHashMap with access-order: first entry is the LRU
        Map.Entry<Integer, KVBlockPair> lruEntry = hostBlocks.entrySet().iterator().next();
        int lruBlockId = lruEntry.getKey();
        KVBlockPair lruPair = lruEntry.getValue();

        hostBlocks.remove(lruBlockId);
        returnKeyBuffer(lruPair.getKey());
        returnValueBuffer(lruPair.getValue());
        hostBlockCount--;
        hostEvictionCount++;

        log.trace("Host-evicted LRU block {} (hostBlocks={})", lruBlockId, hostBlockCount);
    }

    /**
     * Allocate a host-only CPU-owned buffer for one block's key or value data.
     * On CUDA and Vulkan backends, allocates zero bytes of GPU VRAM and sets ownerDevice = CPU.
     */
    private INDArray allocateHostBuffer() {
        try (MemoryWorkspace ignored = Nd4j.getMemoryManager().scopeOutOfWorkspaces();
             OpaqueDataBuffer.CpuSpilloverScope spill = OpaqueDataBuffer.enterCpuSpilloverAllocationScope()) {
            INDArray buf = Nd4j.createUninitialized(dataType, blockSize, numKvHeads, headDim);
            markHostOnlyCpu(buf);
            return buf;
        }
    }

    private void copyGpuSliceToHostBuffer(INDArray gpuSlice, INDArray hostBuf) {
        long totalBytes = hostBuf.length() * (long) dataType.width();
        if (totalBytes <= 0L) {
            return;
        }
        if (!isAcceleratorPrimaryBackend()) {
            INDArray src = gpuSlice;
            boolean closeSrc = false;
            if (!(src.ordering() == 'c' && Shape.strideDescendingCAscendingF(src))) {
                src = gpuSlice.dup('c');
                closeSrc = true;
            }
            try {
                Pointer srcBase = src.data().opaqueBuffer().primaryBuffer();
                long srcByteOffset = src.offset() * (long) dataType.width();
                Pointer srcPtr = srcByteOffset == 0L ? srcBase : new Pointer(srcBase) {
                    {
                        this.address = srcBase.address() + srcByteOffset;
                    }
                };
                Pointer dstHost = hostBuf.data().opaqueBuffer().primaryBuffer();
                Pointer.memcpy(dstHost, srcPtr, totalBytes);
                markHostOnlyCpu(hostBuf);
                return;
            } finally {
                if (closeSrc && !src.wasClosed()) {
                    src.close();
                }
            }
        }

        // Accelerator backend (CUDA / Vulkan): reuse the single bounded bounce staging buffer
        // so pageable host blocks never require full-pool cudaHostRegister or per-block allocations.
        INDArray bounceStaging = getOrCreateReusableBounceStaging();
        bounceStaging.assign(gpuSlice);
        DataBuffer bounceBuf = bounceStaging.data();
        if (bounceBuf.isHybrid()) {
            bounceBuf.asHybrid().ensureAvailableOn(DeviceDescriptor.cpu());
        } else {
            bounceBuf.opaqueBuffer().syncToPrimary();
        }
        Pointer srcHost = bounceBuf.opaqueBuffer().primaryBuffer();
        Pointer dstHost = hostBuf.data().opaqueBuffer().primaryBuffer();
        Pointer.memcpy(dstHost, srcHost, totalBytes);
        markHostOnlyCpu(hostBuf);
        bounceTransferCount++;
    }

    private void copyHostBufferToGpuSlice(INDArray hostBuf, INDArray dstGpuSlice) {
        long totalBytes = hostBuf.length() * (long) dataType.width();
        if (totalBytes <= 0L) {
            return;
        }
        if (!isAcceleratorPrimaryBackend()) {
            if (dstGpuSlice.ordering() == 'c' && Shape.strideDescendingCAscendingF(dstGpuSlice)) {
                Pointer dstBase = dstGpuSlice.data().opaqueBuffer().primaryBuffer();
                long dstByteOffset = dstGpuSlice.offset() * (long) dataType.width();
                Pointer dstPtr = dstByteOffset == 0L ? dstBase : new Pointer(dstBase) {
                    {
                        this.address = dstBase.address() + dstByteOffset;
                    }
                };
                Pointer srcHost = hostBuf.data().opaqueBuffer().primaryBuffer();
                Pointer.memcpy(dstPtr, srcHost, totalBytes);
                return;
            }
            dstGpuSlice.assign(hostBuf);
            return;
        }

        // Accelerator backend (CUDA / Vulkan): stage hostBuf through the reusable bounded bounce
        // buffer and scatter on-device into dstGpuSlice, keeping hostBuf 100% pageable CPU-owned.
        INDArray gpuStaging = getOrCreateReusableBounceStaging();
        Pointer srcHost = hostBuf.data().opaqueBuffer().primaryBuffer();
        DataBuffer stgBuf = gpuStaging.data();
        OpaqueDataBuffer stgOpaque = stgBuf.opaqueBuffer();
        Pointer dstHost = stgOpaque.primaryBuffer();
        if (dstHost == null || dstHost.isNull()) {
            stgOpaque.syncToPrimary();
            dstHost = stgOpaque.primaryBuffer();
        }
        Pointer.memcpy(dstHost, srcHost, totalBytes);
        stgOpaque.backendOwner().nativeOps().dbTickHostWrite(stgOpaque);
        Nd4j.getAffinityManager().tagLocation(gpuStaging, AffinityManager.Location.HOST);
        stgOpaque.syncToSpecial();
        dstGpuSlice.assign(gpuStaging);
        bounceTransferCount++;
    }

    private static void markHostOnlyCpu(INDArray arr) {
        if (arr == null || arr.isEmpty() || arr.data() == null) {
            return;
        }
        OpaqueDataBuffer opaque = arr.data().opaqueBuffer();
        if (opaque != null && !opaque.isNull()) {
            opaque.backendOwner().nativeOps().dbTickHostWrite(opaque);
        }
        if (arr.data().isHybrid()) {
            HybridDataBuffer hybrid = arr.data().asHybrid();
            hybrid.markValidOn(DeviceDescriptor.cpu());
            hybrid.setOwnerDevice(DeviceDescriptor.cpu());
        }
    }

    private static void ensureHostFresh(INDArray hostArr) {
        if (hostArr != null && !hostArr.wasClosed() && hostArr.data() != null && hostArr.data().isHybrid()) {
            hostArr.data().asHybrid().ensureAvailableOn(DeviceDescriptor.cpu());
        }
    }

    private static boolean isAcceleratorPrimaryBackend() {
        try {
            if (Nd4j.getAffinityManager().getNumberOfDevices() <= 0) {
                return false;
            }
            DeviceDescriptor dev = Nd4j.getAffinityManager().getDeviceDescriptor(0);
            return dev != null && dev.getDeviceType().isAccelerator();
        } catch (Throwable ignored) {
            return false;
        }
    }

    private static int resolveCurrentDevice() {
        try {
            Integer dev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
            return dev != null ? dev : 0;
        } catch (Throwable ignored) {
            return 0;
        }
    }

    private static void bindThreadDevice(int deviceId) {
        try {
            if (deviceId >= 0 && isAcceleratorPrimaryBackend()) {
                Nd4j.getAffinityManager().setDeviceForCurrentThread(deviceId);
            }
        } catch (Throwable ignored) {
        }
    }

    private INDArray getOrAllocateKeyBuffer() {
        return freeKeyBuffers.isEmpty() ? allocateHostBuffer() : freeKeyBuffers.pop();
    }

    private INDArray getOrAllocateValueBuffer() {
        return freeValueBuffers.isEmpty() ? allocateHostBuffer() : freeValueBuffers.pop();
    }

    private void returnKeyBuffer(INDArray buffer) {
        if (buffer != null && !buffer.wasClosed()) {
            freeKeyBuffers.push(buffer);
        }
    }

    private void returnValueBuffer(INDArray buffer) {
        if (buffer != null && !buffer.wasClosed()) {
            freeValueBuffers.push(buffer);
        }
    }
}
