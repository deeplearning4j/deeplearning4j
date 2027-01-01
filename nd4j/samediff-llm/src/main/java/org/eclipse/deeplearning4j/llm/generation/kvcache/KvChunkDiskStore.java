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
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.FileTime;
import java.nio.file.attribute.PosixFilePermission;
import java.nio.file.attribute.PosixFilePermissions;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.zip.CRC32;

/**
 * Content-addressed, SWA- and recurrent-state-aware on-disk KV prefix chunk store (L3 tier).
 *
 * <p>Persists coarse prefill KV slabs across process restarts and VRAM evictions. Chunks are
 * keyed by chained SHA-256 hashes incorporating a strict runtime compatibility salt (model
 * artifact fingerprint, KV layer names/shapes/dtypes, per-layer sliding window sizes, and
 * recurrent state descriptors) so any change to model weights, architecture, dtype, or attention
 * geometry cleanly misses rather than loading incompatible KV state.</p>
 *
 * <h2>Sliding Window Attention (SWA) awareness</h2>
 * <p>Each KV layer declares a sliding window width ({@code 0} for full/global attention,
 * {@code > 0} for SWA). On write, global layers are stored in every chunk, while SWA layers are
 * stored only in chunks overlapping the active tail window {@code [coveredTokens - window, coveredTokens)}
 * plus chunk 0 (preserving system-prompt reuse across new sessions). On lookup, a candidate prefix
 * of {@code M} tokens is accepted only when every global layer is present across all chunks and
 * every SWA layer is present in every chunk overlapping {@code [max(0, M - window), M)}. If an
 * interior mid-conversation split lacks SWA layers, lookup backs off to the longest valid boundary
 * rather than restoring zeroed/stale KV.</p>
 *
 * <h2>Crash safety &amp; bounded async I/O</h2>
 * <p>Writes execute asynchronously on a single bounded daemon writer thread (never stalling
 * generation), use write-to-temp + atomic rename with CRC32 payload verification and owner-only
 * POSIX permissions ({@code 0700}/{@code 0600}), and enforce a global LRU disk byte cap across
 * {@code storageDir}. Corrupt or truncated files are deleted and treated as clean cache misses.</p>
 */
@Slf4j
public class KvChunkDiskStore implements AutoCloseable {

    /** Binary header magic ("KVKC"). */
    public static final int MAGIC = 0x4B564B43;
    /** Binary format version. */
    public static final int FORMAT_VERSION = 1;
    /** Default maximum on-disk cache size across all models in storageDir: 16 GiB. */
    public static final long DEFAULT_MAX_DISK_BYTES = 16L * 1024L * 1024L * 1024L;
    /** Default minimum prefix length worth persisting/loading from disk (matches llama.cpp). */
    public static final int DEFAULT_MIN_TOKENS = 1024;
    /** Maximum queued async chunk writes before shedding load to protect host RAM. */
    private static final int MAX_PENDING_WRITES = 32;
    /** Maximum queued host bytes across pending async writes before shedding load: 2 GiB. */
    private static final long MAX_QUEUED_WRITE_BYTES = 2L * 1024L * 1024L * 1024L;
    /** File extension for finalized chunk files. */
    private static final String CHUNK_EXT = ".kvchunk";
    private static final int FLAG_BIG_ENDIAN = 1;

    private static final Set<PosixFilePermission> DIR_PERMS = PosixFilePermissions.fromString("rwx------");
    private static final Set<PosixFilePermission> FILE_PERMS = PosixFilePermissions.fromString("rw-------");

    /** Immutable schema describing the exact KV and recurrent state layout of one loaded model. */
    public static final class ModelKvSchema {
        @Getter private final String modelFingerprint;
        @Getter private final int blockSize;
        @Getter private final int chunkTokens;
        @Getter private final List<String> layerNames;
        @Getter private final DataType[] layerDtypes;
        @Getter private final long[] layerKvHeads;
        @Getter private final long[] layerHeadDims;
        @Getter private final int[] layerWindowSizes;
        @Getter private final List<String> recurrentStateNames;

        public ModelKvSchema(String modelFingerprint,
                             int blockSize,
                             int chunkTokens,
                             List<String> layerNames,
                             DataType[] layerDtypes,
                             long[] layerKvHeads,
                             long[] layerHeadDims,
                             int[] layerWindowSizes,
                             List<String> recurrentStateNames) {
            if (blockSize < 1) throw new IllegalArgumentException("blockSize must be >= 1");
            if (chunkTokens < blockSize || (chunkTokens % blockSize) != 0) {
                throw new IllegalArgumentException(
                        "chunkTokens (" + chunkTokens + ") must be a positive multiple of blockSize (" + blockSize + ")");
            }
            if (layerNames == null || layerNames.isEmpty()) {
                throw new IllegalArgumentException("layerNames must be non-empty");
            }
            int n = layerNames.size();
            if (layerDtypes == null || layerDtypes.length != n
                    || layerKvHeads == null || layerKvHeads.length != n
                    || layerHeadDims == null || layerHeadDims.length != n) {
                throw new IllegalArgumentException("layer metadata arrays must match layerNames.size()=" + n);
            }
            this.modelFingerprint = modelFingerprint == null ? "" : modelFingerprint;
            this.blockSize = blockSize;
            this.chunkTokens = chunkTokens;
            this.layerNames = Collections.unmodifiableList(new ArrayList<>(layerNames));
            this.layerDtypes = Arrays.copyOf(layerDtypes, n);
            this.layerKvHeads = Arrays.copyOf(layerKvHeads, n);
            this.layerHeadDims = Arrays.copyOf(layerHeadDims, n);
            this.layerWindowSizes = new int[n];
            if (layerWindowSizes != null) {
                for (int i = 0; i < Math.min(n, layerWindowSizes.length); i++) {
                    this.layerWindowSizes[i] = Math.max(0, layerWindowSizes[i]);
                }
            }
            this.recurrentStateNames = recurrentStateNames == null
                    ? Collections.emptyList()
                    : Collections.unmodifiableList(new ArrayList<>(recurrentStateNames));
        }

        public int getNumLayers() {
            return layerNames.size();
        }

        public int getSwaLayerCount() {
            int count = 0;
            for (int w : layerWindowSizes) {
                if (w > 0) count++;
            }
            return count;
        }
    }

    /** Result of a disk prefix lookup (pure in-memory metadata check; zero file I/O). */
    public static final class DiskMatch {
        public static final DiskMatch NONE = new DiskMatch(0, Collections.emptyList(), false);

        @Getter private final int matchedTokenCount;
        private final List<ChunkMeta> chunks;
        @Getter private final boolean hasRecurrentState;

        DiskMatch(int matchedTokenCount, List<ChunkMeta> chunks, boolean hasRecurrentState) {
            this.matchedTokenCount = matchedTokenCount;
            this.chunks = chunks;
            this.hasRecurrentState = hasRecurrentState;
        }

        public boolean hasMatch() {
            return matchedTokenCount > 0 && !chunks.isEmpty();
        }

        public int getChunkCount() {
            return chunks.size();
        }

        /**
         * Build an immutable {@link KnownPrefix} descriptor covering the persisted chunks in this
         * match so a later streamed disk re-park can skip both GPU-to-host D2H copies and SHA-256
         * rehashing for unchanged prefix blocks (Basalt PR #5183).
         */
        public KnownPrefix toKnownPrefix(int[] tokenIds) {
            if (!hasMatch() || tokenIds == null || tokenIds.length < matchedTokenCount) {
                return KnownPrefix.EMPTY;
            }
            List<KnownPrefixBlock> blocks = new ArrayList<>(chunks.size());
            int offset = 0;
            for (ChunkMeta meta : chunks) {
                blocks.add(new KnownPrefixBlock(
                        meta.chunkKey,
                        Arrays.copyOf(meta.chunkHash, meta.chunkHash.length),
                        offset,
                        meta.tokenCount,
                        (BitSet) meta.storedLayers.clone(),
                        meta.hasRecurrentState,
                        meta.fileBytes,
                        meta.filePath));
                offset += meta.tokenCount;
            }
            return new KnownPrefix(blocks, Arrays.copyOf(tokenIds, matchedTokenCount));
        }
    }

    /**
     * Immutable descriptor for one persisted disk KV prefix chunk returned on restore so subsequent
     * re-parks can skip D2H transfer and SHA-256 rehashing while verifying on-disk file presence
     * via {@code Files.size} (Basalt PR #5183).
     */
    public static final class KnownPrefixBlock {
        @Getter private final String chunkKey;
        private final byte[] chunkHash;
        @Getter private final int startOffset;
        @Getter private final int tokenCount;
        private final BitSet storedLayers;
        @Getter private final boolean hasRecurrentState;
        @Getter private final long expectedFileBytes;
        @Getter private final Path filePath;

        KnownPrefixBlock(String chunkKey,
                         byte[] chunkHash,
                         int startOffset,
                         int tokenCount,
                         BitSet storedLayers,
                         boolean hasRecurrentState,
                         long expectedFileBytes,
                         Path filePath) {
            this.chunkKey = chunkKey;
            this.chunkHash = chunkHash;
            this.startOffset = startOffset;
            this.tokenCount = tokenCount;
            this.storedLayers = storedLayers;
            this.hasRecurrentState = hasRecurrentState;
            this.expectedFileBytes = expectedFileBytes;
            this.filePath = filePath;
        }

        byte[] chunkHashCopy() {
            return Arrays.copyOf(chunkHash, chunkHash.length);
        }

        boolean coversAllLayersOf(BitSet required) {
            for (int i = required.nextSetBit(0); i >= 0; i = required.nextSetBit(i + 1)) {
                if (!storedLayers.get(i)) {
                    return false;
                }
            }
            return true;
        }
    }

    /**
     * Immutable chain of persisted disk prefix blocks belonging to a restored session.
     * Any mismatch or truncation against the current session's tokens invalidates affected blocks
     * fail-closed (Basalt PR #5183).
     */
    public static final class KnownPrefix {
        public static final KnownPrefix EMPTY = new KnownPrefix(Collections.emptyList(), new int[0]);

        private final List<KnownPrefixBlock> blocks;
        private final int[] prefixTokenIds;

        KnownPrefix(List<KnownPrefixBlock> blocks, int[] prefixTokenIds) {
            this.blocks = Collections.unmodifiableList(blocks);
            this.prefixTokenIds = prefixTokenIds;
        }

        public boolean isEmpty() {
            return blocks.isEmpty() || prefixTokenIds.length == 0;
        }

        public int getCoveredTokens() {
            return prefixTokenIds.length;
        }

        public List<KnownPrefixBlock> getBlocks() {
            return blocks;
        }

        /**
         * Return a narrowed prefix truncated to {@code newLength} tokens (dropping any block that
         * extends past {@code newLength}), or {@link #EMPTY} if no complete block survives.
         */
        public KnownPrefix narrowTo(int newLength) {
            if (isEmpty() || newLength <= 0) {
                return EMPTY;
            }
            if (newLength >= prefixTokenIds.length) {
                return this;
            }
            List<KnownPrefixBlock> kept = new ArrayList<>();
            int covered = 0;
            for (KnownPrefixBlock block : blocks) {
                if (block.startOffset + block.tokenCount <= newLength) {
                    kept.add(block);
                    covered = block.startOffset + block.tokenCount;
                } else {
                    break;
                }
            }
            if (kept.isEmpty()) {
                return EMPTY;
            }
            return new KnownPrefix(kept, Arrays.copyOf(prefixTokenIds, covered));
        }

        boolean matchesSlice(int[] tokenIds, int offset, int len) {
            if (tokenIds == null || offset < 0 || offset + len > prefixTokenIds.length || offset + len > tokenIds.length) {
                return false;
            }
            for (int i = 0; i < len; i++) {
                if (tokenIds[offset + i] != prefixTokenIds[offset + i]) {
                    return false;
                }
            }
            return true;
        }
    }

    private static final class ChunkMeta {
        final String chunkKey;
        final String prevKey;
        final byte[] chunkHash;
        final byte[] prevHash;
        final int tokenCount;
        final BitSet storedLayers;
        final boolean hasRecurrentState;
        final long fileBytes;
        final Path filePath;
        volatile long lastAccessMs;

        ChunkMeta(String chunkKey, String prevKey, byte[] chunkHash, byte[] prevHash,
                  int tokenCount, BitSet storedLayers, boolean hasRecurrentState,
                  long fileBytes, Path filePath, long lastAccessMs) {
            this.chunkKey = chunkKey;
            this.prevKey = prevKey;
            this.chunkHash = chunkHash;
            this.prevHash = prevHash;
            this.tokenCount = tokenCount;
            this.storedLayers = storedLayers;
            this.hasRecurrentState = hasRecurrentState;
            this.fileBytes = fileBytes;
            this.filePath = filePath;
            this.lastAccessMs = lastAccessMs;
        }

        boolean coversAllLayersOf(BitSet required) {
            for (int i = required.nextSetBit(0); i >= 0; i = required.nextSetBit(i + 1)) {
                if (!storedLayers.get(i)) return false;
            }
            return true;
        }
    }

    private static final class LayerPayload {
        final int layerIndex;
        final DataType dtype;
        final long[] shape;
        INDArray snapshot;
        byte[] bytes;

        LayerPayload(int layerIndex, DataType dtype, long[] shape, INDArray snapshot) {
            this.layerIndex = layerIndex;
            this.dtype = dtype;
            this.shape = shape;
            this.snapshot = snapshot;
        }

        LayerPayload(int layerIndex, DataType dtype, long[] shape, byte[] bytes) {
            this.layerIndex = layerIndex;
            this.dtype = dtype;
            this.shape = shape;
            this.bytes = bytes;
        }

        void closeSnapshot() {
            INDArray s = this.snapshot;
            this.snapshot = null;
            if (s != null && !s.wasClosed()) {
                try {
                    s.close();
                } catch (Exception ignored) {
                }
            }
        }
    }

    private static final class RecurrentPayload {
        final String name;
        final DataType dtype;
        final long[] shape;
        INDArray snapshot;
        byte[] bytes;

        RecurrentPayload(String name, DataType dtype, long[] shape, INDArray snapshot) {
            this.name = name;
            this.dtype = dtype;
            this.shape = shape;
            this.snapshot = snapshot;
        }

        RecurrentPayload(String name, DataType dtype, long[] shape, byte[] bytes) {
            this.name = name;
            this.dtype = dtype;
            this.shape = shape;
            this.bytes = bytes;
        }

        void closeSnapshot() {
            INDArray s = this.snapshot;
            this.snapshot = null;
            if (s != null && !s.wasClosed()) {
                try {
                    s.close();
                } catch (Exception ignored) {
                }
            }
        }
    }

    private static final class InFlightCoverage {
        final int tokenCount;
        final BitSet storedLayers;
        final boolean hasRecurrentState;

        InFlightCoverage(int tokenCount, BitSet storedLayers, boolean hasRecurrentState) {
            this.tokenCount = tokenCount;
            this.storedLayers = (BitSet) storedLayers.clone();
            this.hasRecurrentState = hasRecurrentState;
        }

        boolean covers(int len, BitSet needed, boolean needRecurrent) {
            if (tokenCount != len) return false;
            if (needRecurrent && !hasRecurrentState) return false;
            for (int i = needed.nextSetBit(0); i >= 0; i = needed.nextSetBit(i + 1)) {
                if (!storedLayers.get(i)) return false;
            }
            return true;
        }
    }

    private static final class PendingChunkWrite {
        final String chunkKey;
        final String prevKey;
        final byte[] chunkHash;
        final byte[] prevHash;
        final int tokenCount;
        final BitSet storedLayers;
        final List<LayerPayload> layers;
        final List<RecurrentPayload> recurrentPayloads;
        final long estimatedBytes;
        final int deviceId;
        final InFlightCoverage coverage;

        PendingChunkWrite(String chunkKey, String prevKey, byte[] chunkHash, byte[] prevHash,
                          int tokenCount, BitSet storedLayers,
                          List<LayerPayload> layers, List<RecurrentPayload> recurrentPayloads,
                          long estimatedBytes, int deviceId) {
            this.chunkKey = chunkKey;
            this.prevKey = prevKey;
            this.chunkHash = chunkHash;
            this.prevHash = prevHash;
            this.tokenCount = tokenCount;
            this.storedLayers = storedLayers;
            this.layers = layers;
            this.recurrentPayloads = recurrentPayloads;
            this.estimatedBytes = estimatedBytes;
            this.deviceId = deviceId;
            this.coverage = new InFlightCoverage(tokenCount, storedLayers, !recurrentPayloads.isEmpty());
        }

        void closeSnapshots() {
            for (LayerPayload lp : layers) {
                lp.closeSnapshot();
            }
            for (RecurrentPayload rp : recurrentPayloads) {
                rp.closeSnapshot();
            }
        }
    }

    @Getter private final Path storageDir;
    @Getter private final Path namespaceDir;
    @Getter private final long maxDiskBytes;
    @Getter private final int minTokens;
    @Getter private final ModelKvSchema schema;

    private final byte[] runtimeSalt;
    private final String saltPrefix;
    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();
    /** Chunks belonging to this model's runtimeSalt: chunkKey -> ChunkMeta (access-order LRU). */
    private final LinkedHashMap<String, ChunkMeta> chunksByKey = new LinkedHashMap<>(64, 0.75f, true);
    /** Partial (non-chunkTokens) tail chunks indexed by their predecessor hash key. */
    private final Map<String, List<ChunkMeta>> partialTailsByPrevKey = new HashMap<>();
    /** Global LRU of all .kvchunk files across storageDir (including other models) for shared quota enforcement. */
    private final LinkedHashMap<Path, Long> globalFileBytesLru = new LinkedHashMap<>(64, 0.75f, true);
    private long totalNamespaceBytes = 0L;
    private long totalGlobalBytes = 0L;

    private final ExecutorService writeExecutor;
    private final ExecutorService readExecutor;
    private final ExecutorService gatherExecutor;
    private final AtomicLong queuedWriteBytes = new AtomicLong(0L);
    private final AtomicLong admitReservedBytes = new AtomicLong(0L);
    private final AtomicLong tmpSeq = new AtomicLong(0L);
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final ConcurrentHashMap<String, InFlightCoverage> inFlightChunks =
            new ConcurrentHashMap<>();
    private final ConcurrentHashMap<Path, AtomicInteger> pinnedReadPaths =
            new ConcurrentHashMap<>();
    private final Set<PendingChunkWrite> activePendingWrites =
            ConcurrentHashMap.newKeySet();

    // Observability stats
    private final AtomicLong diskHits = new AtomicLong(0L);
    private final AtomicLong diskHitTokens = new AtomicLong(0L);
    private final AtomicLong diskWrites = new AtomicLong(0L);
    private final AtomicLong diskWriteBytes = new AtomicLong(0L);
    private final AtomicLong diskDroppedWrites = new AtomicLong(0L);
    private final AtomicLong diskEvictions = new AtomicLong(0L);
    private final AtomicLong diskCorruptions = new AtomicLong(0L);
    private final AtomicLong diskLoadTimeMs = new AtomicLong(0L);
    private final AtomicLong asyncDiskRestores = new AtomicLong(0L);
    private final AtomicLong selectiveDiskReads = new AtomicLong(0L);
    private final AtomicLong selectiveDiskReadBytes = new AtomicLong(0L);
    private final AtomicLong selectiveSkippedBytes = new AtomicLong(0L);
    private final AtomicLong parallelGatherChunks = new AtomicLong(0L);
    private final AtomicLong doubleBufferedH2dOverlaps = new AtomicLong(0L);
    private final AtomicLong hashComputeCalls = new AtomicLong(0L);
    private final AtomicLong d2hChunkExtractions = new AtomicLong(0L);
    private final AtomicLong reparkPrefixBlocksSkipped = new AtomicLong(0L);
    private final AtomicLong reparkMissingPartRepairs = new AtomicLong(0L);

    /** Default token-row gap threshold for coalescing nearby selective DSA reads into one pread span. */
    public static final int DEFAULT_SELECTIVE_COALESCE_GAP = 4;
    /** Default concurrent SSD pread worker count for double-buffered KV gather (Strata PR #12667). */
    public static final int DEFAULT_GATHER_WORKERS = 4;

    /** Summary of a DSA-selective coalesced cold-KV disk restore (Strata v0.2.47 E12). */
    @Getter
    public static final class SelectiveLoadResult {
        private final int restoredTokenCount;
        private final int touchedChunkCount;
        private final int totalChunkCount;
        private final int coalescedSpanCount;
        private final long bytesRead;
        private final long bytesSkipped;

        public SelectiveLoadResult(int restoredTokenCount, int touchedChunkCount, int totalChunkCount,
                                   int coalescedSpanCount, long bytesRead, long bytesSkipped) {
            this.restoredTokenCount = restoredTokenCount;
            this.touchedChunkCount = touchedChunkCount;
            this.totalChunkCount = totalChunkCount;
            this.coalescedSpanCount = coalescedSpanCount;
            this.bytesRead = bytesRead;
            this.bytesSkipped = bytesSkipped;
        }
    }

    public long getSelectiveDiskReads() {
        return selectiveDiskReads.get();
    }

    public long getSelectiveDiskReadBytes() {
        return selectiveDiskReadBytes.get();
    }

    public long getSelectiveSkippedBytes() {
        return selectiveSkippedBytes.get();
    }

    public KvChunkDiskStore(Path storageDir,
                            long maxDiskBytes,
                            int minTokens,
                            ModelKvSchema schema) throws IOException {
        if (storageDir == null) throw new IllegalArgumentException("storageDir must be non-null");
        if (schema == null) throw new IllegalArgumentException("schema must be non-null");
        this.storageDir = storageDir.toAbsolutePath().normalize();
        this.maxDiskBytes = maxDiskBytes > 0 ? maxDiskBytes : DEFAULT_MAX_DISK_BYTES;
        this.minTokens = Math.max(0, minTokens);
        this.schema = schema;
        this.runtimeSalt = computeRuntimeSalt(schema);
        this.saltPrefix = toHex(runtimeSalt, 8);
        this.namespaceDir = this.storageDir.resolve(saltPrefix);

        createRestrictedDirectory(this.storageDir);
        createRestrictedDirectory(this.namespaceDir);

        this.writeExecutor = new ThreadPoolExecutor(
                1, 1, 0L, TimeUnit.MILLISECONDS,
                new ArrayBlockingQueue<>(MAX_PENDING_WRITES),
                r -> {
                    Thread t = new Thread(r, "kv-chunk-disk-writer-" + saltPrefix);
                    t.setDaemon(true);
                    return t;
                },
                new ThreadPoolExecutor.AbortPolicy());

        this.readExecutor = new ThreadPoolExecutor(
                1, 2, 30L, TimeUnit.SECONDS,
                new ArrayBlockingQueue<>(MAX_PENDING_WRITES),
                r -> {
                    Thread t = new Thread(r, "kv-chunk-disk-reader-" + saltPrefix);
                    t.setDaemon(true);
                    return t;
                },
                new ThreadPoolExecutor.AbortPolicy());

        this.gatherExecutor = new ThreadPoolExecutor(
                0, DEFAULT_GATHER_WORKERS, 30L, TimeUnit.SECONDS,
                new ArrayBlockingQueue<>(MAX_PENDING_WRITES * 2),
                r -> {
                    Thread t = new Thread(r, "kv-chunk-gather-" + saltPrefix);
                    t.setDaemon(true);
                    return t;
                },
                new ThreadPoolExecutor.CallerRunsPolicy());

        scanExistingStorage();
        log.info("[KvChunkDiskStore] initialized dir={} namespace={} maxBytes={}MB minTokens={} "
                        + "chunkTokens={} layers={} (swa={}) existingChunks={} ({}MB)",
                this.storageDir, saltPrefix, this.maxDiskBytes / (1024L * 1024L), this.minTokens,
                schema.getChunkTokens(), schema.getNumLayers(), schema.getSwaLayerCount(),
                getChunkCount(), getNamespaceBytes() / (1024L * 1024L));
    }

    /**
     * Find the longest mathematically valid prefix match stored on disk for {@code tokenIds}.
     * Pure in-memory hash/metadata check (zero file I/O).
     */
    public DiskMatch lookupLongestMatch(int[] tokenIds, boolean requireRecurrent) {
        if (closed.get() || tokenIds == null || tokenIds.length < schema.getBlockSize()) {
            return DiskMatch.NONE;
        }
        int blockSize = schema.getBlockSize();
        int chunkTokens = schema.getChunkTokens();
        int alignedLen = (tokenIds.length / blockSize) * blockSize;
        if (alignedLen < minTokens && minTokens > 0) {
            // Still allow matching if disk has chunks shorter than minTokens (e.g., minTokens lowered/changed),
            // otherwise fast-return when below blockSize.
        }

        lock.readLock().lock();
        try {
            if (chunksByKey.isEmpty()) {
                return DiskMatch.NONE;
            }
            List<ChunkMeta> chain = new ArrayList<>();
            byte[] prevHash = runtimeSalt;
            String prevKey = saltPrefix;
            int offset = 0;

            // 1. Walk full chunkTokens-sized chunks.
            while (offset + chunkTokens <= alignedLen) {
                byte[] nextHash = hashChunk(prevHash, tokenIds, offset, chunkTokens);
                String nextKey = toHex(nextHash, 16);
                ChunkMeta meta = chunksByKey.get(nextKey);
                if (meta == null || meta.tokenCount != chunkTokens) {
                    break;
                }
                chain.add(meta);
                prevHash = nextHash;
                prevKey = nextKey;
                offset += chunkTokens;
            }

            // 2. Check if a block-aligned partial tail chunk extends the matched chain.
            int remaining = alignedLen - offset;
            if (remaining >= blockSize) {
                List<ChunkMeta> candidates = partialTailsByPrevKey.get(prevKey);
                if (candidates != null && !candidates.isEmpty()) {
                    ChunkMeta bestTail = null;
                    for (ChunkMeta cand : candidates) {
                        if (cand.tokenCount <= remaining && (bestTail == null || cand.tokenCount > bestTail.tokenCount)) {
                            byte[] tailHash = hashChunk(prevHash, tokenIds, offset, cand.tokenCount);
                            if (Arrays.equals(tailHash, cand.chunkHash)) {
                                bestTail = cand;
                            }
                        }
                    }
                    if (bestTail != null) {
                        chain.add(bestTail);
                    }
                }
            }

            if (chain.isEmpty()) {
                return DiskMatch.NONE;
            }

            // 3. Validate SWA & recurrent invariants from longest chain backwards to ensure 100% soundness.
            int totalTokens = 0;
            int[] chunkEnds = new int[chain.size()];
            for (int i = 0; i < chain.size(); i++) {
                totalTokens += chain.get(i).tokenCount;
                chunkEnds[i] = totalTokens;
            }

            for (int endIdx = chain.size() - 1; endIdx >= 0; endIdx--) {
                int candidateTokens = chunkEnds[endIdx];
                ChunkMeta terminal = chain.get(endIdx);
                if (requireRecurrent && !terminal.hasRecurrentState) {
                    continue;
                }
                if (isChainSwaValid(chain, chunkEnds, endIdx, candidateTokens)) {
                    List<ChunkMeta> validChain = new ArrayList<>(chain.subList(0, endIdx + 1));
                    return new DiskMatch(candidateTokens, validChain, terminal.hasRecurrentState);
                }
            }
            return DiskMatch.NONE;
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * Load a matched disk prefix directly into pre-allocated {@code staticKvBuffers}
     * (and optional {@code recurrentOut}). Returns the number of restored tokens, or {@code 0}
     * on any I/O / corruption / mismatch error (corrupt files are deleted automatically).
     */
    public int loadPrefixChunks(DiskMatch match,
                                Map<String, INDArray> staticKvBuffers,
                                List<String> layerNames,
                                Map<String, INDArray> recurrentOut) {
        if (closed.get() || match == null || !match.hasMatch()
                || staticKvBuffers == null || layerNames == null) {
            return 0;
        }
        if (layerNames.size() != schema.getNumLayers()) {
            return 0;
        }
        long startMs = System.currentTimeMillis();
        int targetTokens = match.getMatchedTokenCount();
        int numLayers = schema.getNumLayers();
        INDArray[] dstBuffers = new INDArray[numLayers];
        for (int li = 0; li < numLayers; li++) {
            INDArray dst = staticKvBuffers.get(layerNames.get(li));
            if (dst == null || dst.wasClosed() || dst.rank() < 4 || dst.size(1) < targetTokens) {
                return 0;
            }
            dstBuffers[li] = dst;
        }

        int chunkCount = match.chunks.size();
        int[] chunkStarts = new int[chunkCount];
        BitSet[] chunkNeededLayers = new BitSet[chunkCount];
        boolean[] chunkLoadRecurrent = new boolean[chunkCount];
        int tokenOffset = 0;
        for (int ci = 0; ci < chunkCount; ci++) {
            ChunkMeta meta = match.chunks.get(ci);
            chunkStarts[ci] = tokenOffset;
            int chunkEnd = tokenOffset + meta.tokenCount;
            chunkNeededLayers[ci] = computeNeededLayersForRead(chunkEnd, targetTokens);
            chunkLoadRecurrent[ci] = (ci == chunkCount - 1) && recurrentOut != null && match.hasRecurrentState;
            tokenOffset = chunkEnd;
        }
        // Pin matched chunk files against concurrent LRU eviction while reads are in flight (Basalt PR #5410).
        for (int ci = 0; ci < chunkCount; ci++) {
            pinPathForRead(match.chunks.get(ci).filePath);
        }
        try {
            if (chunkCount == 1) {
                ChunkMeta meta = match.chunks.get(0);
                StagedFullChunk staged = stageFullChunkFromDisk(meta, chunkNeededLayers[0], chunkLoadRecurrent[0]);
                if (staged == null || !applyStagedFullChunk(staged, chunkStarts[0], dstBuffers,
                        chunkLoadRecurrent[0] ? recurrentOut : null)) {
                    return 0;
                }
                touchChunkLru(meta);
            } else {
                // 4-worker sliding-window double-buffered gather (Strata PR #12667):
                // worker threads read + CRC32-verify upcoming chunks from SSD concurrently while
                // the caller thread runs H2D restoreRawBytes on the completed chunk.
                int window = Math.min(DEFAULT_GATHER_WORKERS, chunkCount);
                @SuppressWarnings("unchecked")
                Future<StagedFullChunk>[] futures = new Future[chunkCount];
                int submitted = 0;
                try {
                    for (; submitted < window; submitted++) {
                        final int idx = submitted;
                        futures[idx] = gatherExecutor.submit(() -> stageFullChunkFromDisk(
                                match.chunks.get(idx), chunkNeededLayers[idx], chunkLoadRecurrent[idx]));
                    }
                    for (int ci = 0; ci < chunkCount; ci++) {
                        StagedFullChunk staged;
                        try {
                            staged = futures[ci].get();
                        } catch (InterruptedException e) {
                            Thread.currentThread().interrupt();
                            return 0;
                        } catch (ExecutionException e) {
                            log.warn("[KvChunkDiskStore] parallel chunk gather failed for {}: {}",
                                    match.chunks.get(ci).filePath, e.getCause() != null ? e.getCause().getMessage() : e.getMessage());
                            return 0;
                        }
                        if (submitted < chunkCount) {
                            final int nextIdx = submitted++;
                            futures[nextIdx] = gatherExecutor.submit(() -> stageFullChunkFromDisk(
                                    match.chunks.get(nextIdx), chunkNeededLayers[nextIdx], chunkLoadRecurrent[nextIdx]));
                        }
                        if (staged == null || !applyStagedFullChunk(staged, chunkStarts[ci], dstBuffers,
                                chunkLoadRecurrent[ci] ? recurrentOut : null)) {
                            return 0;
                        }
                        parallelGatherChunks.incrementAndGet();
                        if (ci + 1 < chunkCount) {
                            doubleBufferedH2dOverlaps.incrementAndGet();
                        }
                        touchChunkLru(match.chunks.get(ci));
                    }
                } finally {
                    for (int ci = 0; ci < submitted; ci++) {
                        if (futures[ci] != null && !futures[ci].isDone()) {
                            futures[ci].cancel(true);
                        }
                    }
                }
            }
        } finally {
            for (int ci = 0; ci < chunkCount; ci++) {
                unpinPathForRead(match.chunks.get(ci).filePath);
            }
        }

        long elapsedMs = System.currentTimeMillis() - startMs;
        diskHits.incrementAndGet();
        diskHitTokens.addAndGet(targetTokens);
        diskLoadTimeMs.addAndGet(elapsedMs);
        log.info("[KvChunkDiskStore] loaded {} tokens across {} chunk(s) in {}ms (namespace={})",
                targetTokens, chunkCount, elapsedMs, saltPrefix);
        return targetTokens;
    }

    /**
     * Selectively load only DSA top-K token rows from cold on-disk KV chunks using positioned
     * {@link FileChannel} reads with span coalescing (Strata v0.2.47 E12: {@code e8c6d7dcd1} / {@code 2fd3943ee3}).
     *
     * <p>Chunks containing none of {@code selectedTokenPositions} are never opened. Within touched
     * chunks, only the binary header is parsed to resolve per-layer payload offsets, and nearby
     * selected token indices (gap {@code <= coalesceGapTokens}) are merged into contiguous pread
     * spans so sparse attention models (NemoChonk, Qwen4, Hy4.1-Flash) avoid 30x-32x unnecessary
     * SSD I/O on long contexts.</p>
     *
     * @param match                  prefix chunk chain returned by {@code lookupPrefix}
     * @param selectedTokenPositions global token positions selected by the DSA indexer
     * @param staticKvBuffers        destination static KV buffers keyed by layer name ({@code [1, maxKvLen, H, D]})
     * @param layerNames             ordered layer names matching {@code ModelKvSchema#getLayerNames()}
     * @param targetLayers           optional subset of layer indices to restore ({@code null} = all layers in chunk)
     * @param coalesceGapTokens      maximum gap between selected local token rows to merge into one pread span
     * @return load summary with restored token count, touched chunks, coalesced spans, and bytes read/skipped
     */
    public SelectiveLoadResult loadSelectiveTokens(DiskMatch match,
                                                   int[] selectedTokenPositions,
                                                   Map<String, INDArray> staticKvBuffers,
                                                   List<String> layerNames,
                                                   BitSet targetLayers,
                                                   int coalesceGapTokens) {
        if (closed.get() || match == null || !match.hasMatch()
                || selectedTokenPositions == null || selectedTokenPositions.length == 0
                || staticKvBuffers == null || layerNames == null
                || layerNames.size() != schema.getNumLayers()) {
            return new SelectiveLoadResult(0, 0, match != null ? match.getChunkCount() : 0, 0, 0L, 0L);
        }

        int maxMatched = match.getMatchedTokenCount();
        int numLayers = schema.getNumLayers();
        INDArray[] dstBuffers = new INDArray[numLayers];
        for (int li = 0; li < numLayers; li++) {
            if (targetLayers != null && !targetLayers.get(li)) {
                continue;
            }
            INDArray dst = staticKvBuffers.get(layerNames.get(li));
            if (dst == null || dst.wasClosed() || dst.rank() < 4 || dst.size(0) != 1L) {
                return new SelectiveLoadResult(0, 0, match.getChunkCount(), 0, 0L, 0L);
            }
            dstBuffers[li] = dst;
        }

        // Deduplicate & sort valid selected positions within [0, maxMatched)
        int[] sorted = Arrays.copyOf(selectedTokenPositions, selectedTokenPositions.length);
        Arrays.sort(sorted);
        int uniqueCount = 0;
        for (int pos : sorted) {
            if (pos >= 0 && pos < maxMatched && (uniqueCount == 0 || sorted[uniqueCount - 1] != pos)) {
                sorted[uniqueCount++] = pos;
            }
        }
        if (uniqueCount == 0) {
            return new SelectiveLoadResult(0, 0, match.getChunkCount(), 0, 0L, 0L);
        }

        int gap = Math.max(0, coalesceGapTokens);
        int chunkCount = match.chunks.size();
        DataType[] dstDtypes = new DataType[numLayers];
        for (int li = 0; li < numLayers; li++) {
            dstDtypes[li] = dstBuffers[li] != null ? dstBuffers[li].dataType() : null;
        }

        List<SelectiveChunkPlan> touchedPlans = new ArrayList<>();
        long bytesSkipped = 0L;
        int cursor = 0;
        int chunkStart = 0;
        for (int ci = 0; ci < chunkCount; ci++) {
            ChunkMeta meta = match.chunks.get(ci);
            int chunkEnd = chunkStart + meta.tokenCount;

            int startIdx = cursor;
            while (cursor < uniqueCount && sorted[cursor] < chunkEnd) {
                cursor++;
            }
            int countInChunk = cursor - startIdx;
            if (countInChunk == 0) {
                bytesSkipped += meta.fileBytes;
                chunkStart = chunkEnd;
                continue;
            }

            int[] localPositions = new int[countInChunk];
            for (int i = 0; i < countInChunk; i++) {
                localPositions[i] = sorted[startIdx + i] - chunkStart;
            }
            int[][] spans = coalesceLocalRanges(localPositions, gap);
            touchedPlans.add(new SelectiveChunkPlan(meta, chunkStart, localPositions, spans));
            chunkStart = chunkEnd;
        }

        if (touchedPlans.isEmpty()) {
            return new SelectiveLoadResult(0, 0, chunkCount, 0, 0L, bytesSkipped);
        }

        for (SelectiveChunkPlan plan : touchedPlans) {
            pinPathForRead(plan.meta.filePath);
        }

        int touchedChunks = 0;
        int totalSpans = 0;
        int restoredTokens = 0;
        long bytesRead = 0L;

        try {
            int planCount = touchedPlans.size();
            if (planCount == 1) {
                SelectiveChunkPlan plan = touchedPlans.get(0);
                StagedSelectiveChunk staged = stageSelectiveChunkFromDisk(plan, targetLayers, dstDtypes);
                if (staged == null) {
                    return new SelectiveLoadResult(restoredTokens, touchedChunks, chunkCount, totalSpans, bytesRead, bytesSkipped);
                }
                applyStagedSelectiveChunk(staged, dstBuffers);
                touchChunkLru(plan.meta);
                touchedChunks++;
                totalSpans += plan.coalescedSpans.length;
                restoredTokens += plan.sortedLocalPositions.length;
                bytesRead += staged.bytesRead;
                bytesSkipped += staged.bytesSkipped;
            } else {
                // 4-worker double-buffered selective SSD gather (Strata PR #12667):
                // pread coalesced FileChannel spans concurrently across up to 4 workers while
                // the caller thread runs H2D restoreRawBytes on the completed chunk.
                int window = Math.min(DEFAULT_GATHER_WORKERS, planCount);
                @SuppressWarnings("unchecked")
                Future<StagedSelectiveChunk>[] futures = new Future[planCount];
                int submitted = 0;
                try {
                    for (; submitted < window; submitted++) {
                        final SelectiveChunkPlan plan = touchedPlans.get(submitted);
                        futures[submitted] = gatherExecutor.submit(
                                () -> stageSelectiveChunkFromDisk(plan, targetLayers, dstDtypes));
                    }
                    for (int pi = 0; pi < planCount; pi++) {
                        StagedSelectiveChunk staged;
                        try {
                            staged = futures[pi].get();
                        } catch (InterruptedException e) {
                            Thread.currentThread().interrupt();
                            return new SelectiveLoadResult(restoredTokens, touchedChunks, chunkCount, totalSpans, bytesRead, bytesSkipped);
                        } catch (ExecutionException e) {
                            log.warn("[KvChunkDiskStore] parallel selective gather failed on {}: {}",
                                    touchedPlans.get(pi).meta.filePath,
                                    e.getCause() != null ? e.getCause().getMessage() : e.getMessage());
                            return new SelectiveLoadResult(restoredTokens, touchedChunks, chunkCount, totalSpans, bytesRead, bytesSkipped);
                        }
                        if (submitted < planCount) {
                            final SelectiveChunkPlan nextPlan = touchedPlans.get(submitted);
                            futures[submitted++] = gatherExecutor.submit(
                                    () -> stageSelectiveChunkFromDisk(nextPlan, targetLayers, dstDtypes));
                        }
                        if (staged == null) {
                            return new SelectiveLoadResult(restoredTokens, touchedChunks, chunkCount, totalSpans, bytesRead, bytesSkipped);
                        }
                        applyStagedSelectiveChunk(staged, dstBuffers);
                        parallelGatherChunks.incrementAndGet();
                        if (pi + 1 < planCount) {
                            doubleBufferedH2dOverlaps.incrementAndGet();
                        }
                        SelectiveChunkPlan donePlan = touchedPlans.get(pi);
                        touchChunkLru(donePlan.meta);
                        touchedChunks++;
                        totalSpans += donePlan.coalescedSpans.length;
                        restoredTokens += donePlan.sortedLocalPositions.length;
                        bytesRead += staged.bytesRead;
                        bytesSkipped += staged.bytesSkipped;
                    }
                } finally {
                    for (int pi = 0; pi < submitted; pi++) {
                        if (futures[pi] != null && !futures[pi].isDone()) {
                            futures[pi].cancel(true);
                        }
                    }
                }
            }
        } finally {
            for (SelectiveChunkPlan plan : touchedPlans) {
                unpinPathForRead(plan.meta.filePath);
            }
        }

        selectiveDiskReads.incrementAndGet();
        selectiveDiskReadBytes.addAndGet(bytesRead);
        selectiveSkippedBytes.addAndGet(bytesSkipped);
        return new SelectiveLoadResult(restoredTokens, touchedChunks, chunkCount, totalSpans, bytesRead, bytesSkipped);
    }

    private static final class SelectiveChunkPlan {
        final ChunkMeta meta;
        final int chunkGlobalStart;
        final int[] sortedLocalPositions;
        final int[][] coalescedSpans;

        SelectiveChunkPlan(ChunkMeta meta, int chunkGlobalStart, int[] sortedLocalPositions, int[][] coalescedSpans) {
            this.meta = meta;
            this.chunkGlobalStart = chunkGlobalStart;
            this.sortedLocalPositions = sortedLocalPositions;
            this.coalescedSpans = coalescedSpans;
        }
    }

    private static final class StagedSelectiveSpan {
        final int layerIndex;
        final DataType dtype;
        final long[] runShape;
        final int dstStart;
        final int runLen;
        final byte[] runBytes;

        StagedSelectiveSpan(int layerIndex, DataType dtype, long[] runShape, int dstStart, int runLen, byte[] runBytes) {
            this.layerIndex = layerIndex;
            this.dtype = dtype;
            this.runShape = runShape;
            this.dstStart = dstStart;
            this.runLen = runLen;
            this.runBytes = runBytes;
        }
    }

    private static final class StagedSelectiveChunk {
        final List<StagedSelectiveSpan> spans;
        final long bytesRead;
        final long bytesSkipped;

        StagedSelectiveChunk(List<StagedSelectiveSpan> spans, long bytesRead, long bytesSkipped) {
            this.spans = spans;
            this.bytesRead = bytesRead;
            this.bytesSkipped = bytesSkipped;
        }
    }

    private static final class StagedFullChunk {
        final ChunkMeta meta;
        final int tokenCount;
        final List<LayerPayload> loadedLayers;
        final List<RecurrentPayload> loadedRecurrent;

        StagedFullChunk(ChunkMeta meta, int tokenCount,
                        List<LayerPayload> loadedLayers, List<RecurrentPayload> loadedRecurrent) {
            this.meta = meta;
            this.tokenCount = tokenCount;
            this.loadedLayers = loadedLayers;
            this.loadedRecurrent = loadedRecurrent;
        }
    }

    /** Convenience overload using {@link #DEFAULT_SELECTIVE_COALESCE_GAP}. */
    public SelectiveLoadResult loadSelectiveTokens(DiskMatch match,
                                                   int[] selectedTokenPositions,
                                                   Map<String, INDArray> staticKvBuffers,
                                                   List<String> layerNames,
                                                   BitSet targetLayers) {
        return loadSelectiveTokens(match, selectedTokenPositions, staticKvBuffers, layerNames,
                targetLayers, DEFAULT_SELECTIVE_COALESCE_GAP);
    }

    /**
     * Merge sorted local token indices into contiguous {@code [startInclusive, endExclusive)} spans
     * whenever consecutive selected rows are separated by at most {@code coalesceGap} unrequested rows.
     */
    static int[][] coalesceLocalRanges(int[] sortedLocalPositions, int coalesceGap) {
        if (sortedLocalPositions == null || sortedLocalPositions.length == 0) {
            return new int[0][];
        }
        List<int[]> spans = new ArrayList<>();
        int spanStart = sortedLocalPositions[0];
        int spanEnd = spanStart + 1;
        for (int i = 1; i < sortedLocalPositions.length; i++) {
            int pos = sortedLocalPositions[i];
            if (pos <= spanEnd + coalesceGap) {
                spanEnd = Math.max(spanEnd, pos + 1);
            } else {
                spans.add(new int[]{spanStart, spanEnd});
                spanStart = pos;
                spanEnd = pos + 1;
            }
        }
        spans.add(new int[]{spanStart, spanEnd});
        return spans.toArray(new int[0][]);
    }

    private StagedSelectiveChunk stageSelectiveChunkFromDisk(SelectiveChunkPlan plan,
                                                             BitSet targetLayers,
                                                             DataType[] dstDtypes) {
        ChunkMeta meta = plan.meta;
        if (!Files.isRegularFile(meta.filePath)) {
            removeCorruptOrMissing(meta, false);
            return null;
        }
        try (FileChannel ch = FileChannel.open(meta.filePath, StandardOpenOption.READ)) {
            long fileSize = ch.size();
            int headerReadCap = (int) Math.min(fileSize, 64L * 1024L);
            ByteBuffer hdrBuf = ByteBuffer.allocate(headerReadCap).order(ByteOrder.BIG_ENDIAN);
            readFullyAt(ch, hdrBuf, 0L);
            hdrBuf.flip();

            int magic = hdrBuf.getInt();
            int version = hdrBuf.getInt();
            if (magic != MAGIC || version != FORMAT_VERSION) {
                removeCorruptOrMissing(meta, true);
                return null;
            }
            byte[] fileSalt = new byte[32];
            byte[] fileChunkHash = new byte[32];
            byte[] filePrevHash = new byte[32];
            hdrBuf.get(fileSalt);
            hdrBuf.get(fileChunkHash);
            hdrBuf.get(filePrevHash);
            if (!Arrays.equals(fileSalt, runtimeSalt) || !Arrays.equals(fileChunkHash, meta.chunkHash)) {
                removeCorruptOrMissing(meta, true);
                return null;
            }

            int tokenCount = hdrBuf.getInt();
            int totalLayers = hdrBuf.getInt();
            int storedLayerCount = hdrBuf.getInt();
            int recurrentCount = hdrBuf.getInt();
            int flags = hdrBuf.getInt();
            long payloadBytes = hdrBuf.getLong();
            hdrBuf.getInt(); // expectedCrc32 (skipped on selective partial preads; validated on full restores)

            int expectedEndianFlag = ByteOrder.nativeOrder() == ByteOrder.BIG_ENDIAN ? FLAG_BIG_ENDIAN : 0;
            if (tokenCount != meta.tokenCount
                    || totalLayers != schema.getNumLayers()
                    || (flags & FLAG_BIG_ENDIAN) != expectedEndianFlag
                    || payloadBytes < 0L) {
                removeCorruptOrMissing(meta, true);
                return null;
            }

            int[] layerIndices = new int[storedLayerCount];
            DataType[] layerDtypes = new DataType[storedLayerCount];
            long[][] layerShapes = new long[storedLayerCount][];
            long[] layerOffsets = new long[storedLayerCount];
            DataType[] allDtypes = DataType.values();

            for (int i = 0; i < storedLayerCount; i++) {
                int li = hdrBuf.getInt();
                int dtypeOrd = hdrBuf.getInt();
                int rank = hdrBuf.getInt();
                if (li < 0 || li >= totalLayers || dtypeOrd < 0 || dtypeOrd >= allDtypes.length || rank < 1 || rank > 8) {
                    removeCorruptOrMissing(meta, true);
                    return null;
                }
                long[] shape = new long[rank];
                for (int d = 0; d < rank; d++) {
                    shape[d] = hdrBuf.getLong();
                }
                long offsetInPayload = hdrBuf.getLong();
                hdrBuf.getLong(); // byteLen
                layerIndices[i] = li;
                layerDtypes[i] = allDtypes[dtypeOrd];
                layerShapes[i] = shape;
                layerOffsets[i] = offsetInPayload;
            }
            for (int i = 0; i < recurrentCount; i++) {
                int utfLen = hdrBuf.getShort() & 0xFFFF;
                hdrBuf.position(hdrBuf.position() + utfLen);
                hdrBuf.getInt(); // dtypeOrd
                int rank = hdrBuf.getInt();
                hdrBuf.position(hdrBuf.position() + rank * 8 + 16);
            }

            long payloadBaseOffset = hdrBuf.position();
            long bytesRead = payloadBaseOffset;
            List<StagedSelectiveSpan> stagedSpans = new ArrayList<>();
            int[] sortedLocalPositions = plan.sortedLocalPositions;

            for (int i = 0; i < storedLayerCount; i++) {
                int li = layerIndices[i];
                if (targetLayers != null && !targetLayers.get(li)) {
                    continue;
                }
                DataType dstDt = dstDtypes[li];
                if (dstDt == null || dstDt != layerDtypes[i]) {
                    continue;
                }
                long[] shape = layerShapes[i];
                if (shape.length != 4 || shape[0] != 1L || shape[1] != tokenCount) {
                    continue;
                }
                long rowElems = shape[2] * shape[3];
                long rowBytesLong = rowElems * (long) layerDtypes[i].width();
                if (rowBytesLong <= 0L || rowBytesLong > Integer.MAX_VALUE) {
                    continue;
                }
                int rowBytes = (int) rowBytesLong;
                long layerFileBase = payloadBaseOffset + layerOffsets[i];

                int posCursor = 0;
                for (int[] span : plan.coalescedSpans) {
                    int spanStart = span[0];
                    int spanEnd = span[1];
                    int spanRows = spanEnd - spanStart;
                    int spanBytes = Math.multiplyExact(spanRows, rowBytes);
                    byte[] rawSpan = new byte[spanBytes];
                    ByteBuffer spanBuf = ByteBuffer.wrap(rawSpan);
                    readFullyAt(ch, spanBuf, layerFileBase + (long) spanStart * rowBytesLong);
                    bytesRead += spanBytes;

                    while (posCursor < sortedLocalPositions.length && sortedLocalPositions[posCursor] < spanStart) {
                        posCursor++;
                    }
                    while (posCursor < sortedLocalPositions.length && sortedLocalPositions[posCursor] < spanEnd) {
                        int runStart = sortedLocalPositions[posCursor];
                        int runEnd = runStart + 1;
                        posCursor++;
                        while (posCursor < sortedLocalPositions.length
                                && sortedLocalPositions[posCursor] == runEnd
                                && sortedLocalPositions[posCursor] < spanEnd) {
                            runEnd++;
                            posCursor++;
                        }
                        int runLen = runEnd - runStart;
                        int byteOff = (runStart - spanStart) * rowBytes;
                        int byteLen = runLen * rowBytes;
                        byte[] runBytes = (byteOff == 0 && byteLen == spanBytes)
                                ? rawSpan
                                : Arrays.copyOfRange(rawSpan, byteOff, byteOff + byteLen);
                        long[] runShape = new long[]{1L, runLen, shape[2], shape[3]};
                        stagedSpans.add(new StagedSelectiveSpan(
                                li, layerDtypes[i], runShape, plan.chunkGlobalStart + runStart, runLen, runBytes));
                    }
                }
            }

            long skipped = Math.max(0L, fileSize - bytesRead);
            return new StagedSelectiveChunk(stagedSpans, bytesRead, skipped);
        } catch (IOException | RuntimeException e) {
            log.warn("[KvChunkDiskStore] failed selective read on chunk {}: {}", meta.filePath, e.getMessage());
            return null;
        }
    }

    private static void applyStagedSelectiveChunk(StagedSelectiveChunk staged, INDArray[] dstBuffers) {
        for (StagedSelectiveSpan span : staged.spans) {
            INDArray dstBuf = dstBuffers[span.layerIndex];
            if (dstBuf == null || dstBuf.wasClosed()) {
                continue;
            }
            INDArray dstSlice = dstBuf.get(
                    NDArrayIndex.all(),
                    NDArrayIndex.interval(span.dstStart, span.dstStart + span.runLen),
                    NDArrayIndex.all(),
                    NDArrayIndex.all());
            restoreRawBytes(span.runBytes, span.dtype, span.runShape, dstSlice);
        }
    }

    private static void readFullyAt(FileChannel ch, ByteBuffer dst, long position) throws IOException {
        long pos = position;
        while (dst.hasRemaining()) {
            int n = ch.read(dst, pos);
            if (n < 0) {
                throw new IOException("Unexpected EOF at offset " + pos);
            }
            pos += n;
        }
    }

    /**
     * Asynchronously load a matched disk prefix on the background reader pool so active decode
     * slots are never stalled while a returning conversation restores from disk (Basalt PR #5410).
     *
     * <p>Pins every matched chunk file against concurrent eviction until the load finishes and
     * tracks admitted in-flight bytes via {@link #getAdmitReservedBytes()}.</p>
     */
    public CompletableFuture<Integer> loadPrefixChunksAsync(DiskMatch match,
                                                            Map<String, INDArray> staticKvBuffers,
                                                            List<String> layerNames,
                                                            Map<String, INDArray> recurrentOut) {
        if (closed.get() || match == null || !match.hasMatch()
                || staticKvBuffers == null || layerNames == null) {
            return CompletableFuture.completedFuture(0);
        }
        long reserved = 0L;
        for (ChunkMeta meta : match.chunks) {
            reserved += meta.fileBytes;
            pinPathForRead(meta.filePath);
        }
        final long reservedFinal = reserved;
        admitReservedBytes.addAndGet(reservedFinal);
        asyncDiskRestores.incrementAndGet();
        try {
            return CompletableFuture.supplyAsync(() -> {
                try {
                    return loadPrefixChunks(match, staticKvBuffers, layerNames, recurrentOut);
                } finally {
                    admitReservedBytes.addAndGet(-reservedFinal);
                    for (ChunkMeta meta : match.chunks) {
                        unpinPathForRead(meta.filePath);
                    }
                }
            }, readExecutor);
        } catch (RejectedExecutionException e) {
            admitReservedBytes.addAndGet(-reservedFinal);
            for (ChunkMeta meta : match.chunks) {
                unpinPathForRead(meta.filePath);
            }
            return CompletableFuture.completedFuture(0);
        }
    }

    /** Bytes currently reserved in host RAM by in-flight async disk-tier restores. */
    public long getAdmitReservedBytes() {
        return Math.max(0L, admitReservedBytes.get());
    }

    /** Total number of async background disk restores initiated. */
    public long getAsyncDiskRestores() {
        return asyncDiskRestores.get();
    }

    /** Whether a chunk file path is currently pinned by an active reader. */
    public boolean isPathPinnedForRead(Path path) {
        if (path == null) return false;
        AtomicInteger count = pinnedReadPaths.get(path);
        return count != null && count.get() > 0;
    }

    private void pinPathForRead(Path path) {
        if (path == null) return;
        pinnedReadPaths.computeIfAbsent(path, k -> new AtomicInteger(0)).incrementAndGet();
    }

    private void unpinPathForRead(Path path) {
        if (path == null) return;
        pinnedReadPaths.computeIfPresent(path, (k, v) -> v.decrementAndGet() <= 0 ? null : v);
    }

    /**
     * Asynchronously persist a completed block-aligned prefix to disk.
     *
     * <p>Skips prompts shorter than {@code minTokens}, deduplicates chunks already on disk with a
     * superset layer mask + recurrent state, trims SWA layers on interior chunks outside the tail
     * sliding window (while preserving chunk 0 with all layers for system-prompt reuse), and writes
     * on the background writer thread without blocking generation.</p>
     */
    public void submitPrefixChunks(int[] tokenIds,
                                   int prefillLen,
                                   Map<String, INDArray> staticKvBuffers,
                                   List<String> layerNames,
                                   Map<String, INDArray> recurrentState) {
        submitPrefixChunks(tokenIds, prefillLen, staticKvBuffers, layerNames, recurrentState, null);
    }

    /**
     * Asynchronously persist a completed block-aligned prefix to disk while reusing an optional
     * {@link KnownPrefix} returned from an earlier disk restore (Basalt PR #5183).
     *
     * <p>For leading blocks that still match {@code knownPrefix}, cover all required layers, and
     * pass an on-disk {@code Files.size} presence check, both GPU-to-host D2H extraction and
     * SHA-256 prefix rehashing are skipped. If an externally deleted or truncated part file is
     * detected, that block transparently falls back to hashing, extraction, and rewrite.</p>
     */
    public void submitPrefixChunks(int[] tokenIds,
                                   int prefillLen,
                                   Map<String, INDArray> staticKvBuffers,
                                   List<String> layerNames,
                                   Map<String, INDArray> recurrentState,
                                   KnownPrefix knownPrefix) {
        if (closed.get() || tokenIds == null || staticKvBuffers == null || layerNames == null) {
            return;
        }
        if (layerNames.size() != schema.getNumLayers()) {
            return;
        }
        int blockSize = schema.getBlockSize();
        int coveredTokens = (Math.min(prefillLen, tokenIds.length) / blockSize) * blockSize;
        if (coveredTokens < blockSize || coveredTokens < minTokens) {
            return;
        }
        boolean hasRecurrent = recurrentState != null && !recurrentState.isEmpty()
                && coveredTokens == prefillLen;

        int numLayers = schema.getNumLayers();
        INDArray[] srcBuffers = new INDArray[numLayers];
        for (int li = 0; li < numLayers; li++) {
            INDArray buf = staticKvBuffers.get(layerNames.get(li));
            if (buf == null || buf.wasClosed() || buf.rank() < 4 || buf.size(1) < coveredTokens) {
                return;
            }
            srcBuffers[li] = buf;
        }

        int chunkTokens = schema.getChunkTokens();
        byte[] prevHash = runtimeSalt;
        String prevKey = saltPrefix;
        int offset = 0;
        int chunkIdx = 0;
        int deviceId = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        List<PendingChunkWrite> toEnqueue = new ArrayList<>();
        boolean knownChainActive = knownPrefix != null && !knownPrefix.isEmpty();
        List<KnownPrefixBlock> knownBlocks = knownChainActive ? knownPrefix.getBlocks() : Collections.emptyList();

        while (offset < coveredTokens) {
            int len = Math.min(chunkTokens, coveredTokens - offset);
            int chunkEnd = offset + len;
            boolean isTerminal = (chunkEnd == coveredTokens);
            BitSet layersToStore = computeLayersToStore(chunkIdx, chunkEnd, coveredTokens);
            boolean storeRecurrent = isTerminal && hasRecurrent;

            // Basalt PR #5183 fast path: skip SHA-256 rehashing AND D2H extraction for unchanged
            // leading blocks whose persisted part file is still intact on disk.
            if (knownChainActive && chunkIdx < knownBlocks.size()) {
                KnownPrefixBlock kb = knownBlocks.get(chunkIdx);
                if (kb.startOffset == offset
                        && kb.tokenCount == len
                        && knownPrefix.matchesSlice(tokenIds, offset, len)) {
                    boolean partIntact = verifyPersistedPartIntact(kb);
                    if (partIntact
                            && kb.coversAllLayersOf(layersToStore)
                            && (!storeRecurrent || kb.hasRecurrentState)) {
                        touchKnownBlockLru(kb.chunkKey);
                        reparkPrefixBlocksSkipped.incrementAndGet();
                        prevHash = kb.chunkHashCopy();
                        prevKey = kb.chunkKey;
                        offset = chunkEnd;
                        chunkIdx++;
                        continue;
                    }
                    if (!partIntact) {
                        reparkMissingPartRepairs.incrementAndGet();
                        removeEvictedMeta(kb.chunkKey);
                    }
                } else {
                    knownChainActive = false;
                }
            }

            byte[] chunkHash = hashChunkTracked(prevHash, tokenIds, offset, len);
            String chunkKey = toHex(chunkHash, 16);

            boolean alreadyCovered;
            lock.readLock().lock();
            try {
                ChunkMeta existing = chunksByKey.get(chunkKey);
                alreadyCovered = existing != null
                        && existing.tokenCount == len
                        && existing.coversAllLayersOf(layersToStore)
                        && (!storeRecurrent || existing.hasRecurrentState)
                        && verifyOnDiskSize(existing.filePath, existing.fileBytes);
                if (alreadyCovered) {
                    existing.lastAccessMs = System.currentTimeMillis();
                }
            } finally {
                lock.readLock().unlock();
            }
            if (!alreadyCovered) {
                InFlightCoverage inFlight = inFlightChunks.get(chunkKey);
                if (inFlight != null && inFlight.covers(len, layersToStore, storeRecurrent)) {
                    alreadyCovered = true;
                }
            }

            if (!alreadyCovered) {
                PendingChunkWrite pending = extractChunkWrite(
                        chunkKey, prevKey, chunkHash, prevHash, offset, len,
                        layersToStore, srcBuffers, storeRecurrent ? recurrentState : null, deviceId);
                if (pending != null) {
                    toEnqueue.add(pending);
                }
            }

            prevHash = chunkHash;
            prevKey = chunkKey;
            offset = chunkEnd;
            chunkIdx++;
        }

        if (!toEnqueue.isEmpty()) {
            // Single stream barrier ensures all async D2D dup('c') snapshots are visible
            // to the background writer thread without stalling per-layer D2H on the request thread.
            Nd4j.getExecutioner().commit();
            for (PendingChunkWrite pending : toEnqueue) {
                enqueueWrite(pending);
            }
        }
    }

    private boolean verifyPersistedPartIntact(KnownPrefixBlock kb) {
        if (kb == null || kb.filePath == null || kb.expectedFileBytes <= 0L) {
            return false;
        }
        return verifyOnDiskSize(kb.filePath, kb.expectedFileBytes);
    }

    private static boolean verifyOnDiskSize(Path filePath, long expectedBytes) {
        if (filePath == null || expectedBytes <= 0L) {
            return false;
        }
        try {
            return Files.isRegularFile(filePath) && Files.size(filePath) == expectedBytes;
        } catch (IOException e) {
            return false;
        }
    }

    private void touchKnownBlockLru(String chunkKey) {
        lock.readLock().lock();
        try {
            ChunkMeta existing = chunksByKey.get(chunkKey);
            if (existing != null) {
                existing.lastAccessMs = System.currentTimeMillis();
            }
        } finally {
            lock.readLock().unlock();
        }
    }

    private void removeEvictedMeta(String chunkKey) {
        lock.writeLock().lock();
        try {
            ChunkMeta removed = chunksByKey.remove(chunkKey);
            if (removed != null) {
                List<ChunkMeta> tails = partialTailsByPrevKey.get(removed.prevKey);
                if (tails != null) {
                    tails.remove(removed);
                }
                totalNamespaceBytes = Math.max(0L, totalNamespaceBytes - removed.fileBytes);
                totalGlobalBytes = Math.max(0L, totalGlobalBytes - removed.fileBytes);
            }
        } finally {
            lock.writeLock().unlock();
        }
    }

    private byte[] hashChunkTracked(byte[] prevHash, int[] tokenIds, int offset, int length) {
        hashComputeCalls.incrementAndGet();
        return hashChunk(prevHash, tokenIds, offset, length);
    }

    /**
     * Wait for all currently queued background disk writes to finish (for graceful shutdown or tests).
     */
    public boolean flush(long timeout, TimeUnit unit) {
        if (closed.get()) return true;
        try {
            writeExecutor.submit(() -> { /* barrier */ }).get(timeout, unit);
            return true;
        } catch (Exception e) {
            log.debug("[KvChunkDiskStore] flush timed out or interrupted: {}", e.getMessage());
            return false;
        }
    }

    /** Delete all chunks in this model's namespace from disk and clear the in-memory index. */
    public void clearNamespace() {
        flush(5, TimeUnit.SECONDS);
        lock.writeLock().lock();
        try {
            for (ChunkMeta meta : chunksByKey.values()) {
                deleteQuietly(meta.filePath);
                Long globalBytes = globalFileBytesLru.remove(meta.filePath);
                if (globalBytes != null) {
                    totalGlobalBytes = Math.max(0L, totalGlobalBytes - globalBytes);
                }
            }
            chunksByKey.clear();
            partialTailsByPrevKey.clear();
            totalNamespaceBytes = 0L;
        } finally {
            lock.writeLock().unlock();
        }
    }

    public int getChunkCount() {
        lock.readLock().lock();
        try {
            return chunksByKey.size();
        } finally {
            lock.readLock().unlock();
        }
    }

    public long getNamespaceBytes() {
        lock.readLock().lock();
        try {
            return totalNamespaceBytes;
        } finally {
            lock.readLock().unlock();
        }
    }

    public long getTotalGlobalBytes() {
        lock.readLock().lock();
        try {
            return totalGlobalBytes;
        } finally {
            lock.readLock().unlock();
        }
    }

    public long getDiskHits() { return diskHits.get(); }
    public long getDiskHitTokens() { return diskHitTokens.get(); }
    public long getDiskWrites() { return diskWrites.get(); }
    public long getDiskWriteBytes() { return diskWriteBytes.get(); }
    public long getDiskDroppedWrites() { return diskDroppedWrites.get(); }
    public long getDiskEvictions() { return diskEvictions.get(); }
    public long getDiskCorruptions() { return diskCorruptions.get(); }
    public long getDiskLoadTimeMs() { return diskLoadTimeMs.get(); }
    public long getParallelGatherChunks() { return parallelGatherChunks.get(); }
    public long getDoubleBufferedH2dOverlaps() { return doubleBufferedH2dOverlaps.get(); }
    public long getHashComputeCalls() { return hashComputeCalls.get(); }
    public long getD2hChunkExtractions() { return d2hChunkExtractions.get(); }
    public long getReparkPrefixBlocksSkipped() { return reparkPrefixBlocksSkipped.get(); }
    public long getReparkMissingPartRepairs() { return reparkMissingPartRepairs.get(); }

    public Map<String, Object> toStatsMap() {
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("diskEnabled", true);
        map.put("diskDir", storageDir.toString());
        map.put("diskNamespace", saltPrefix);
        map.put("diskChunks", getChunkCount());
        map.put("diskBytes", getNamespaceBytes());
        map.put("diskGlobalBytes", getTotalGlobalBytes());
        map.put("diskMaxBytes", maxDiskBytes);
        map.put("diskMinTokens", minTokens);
        map.put("diskSwaLayers", schema.getSwaLayerCount());
        map.put("diskHits", getDiskHits());
        map.put("diskHitTokens", getDiskHitTokens());
        map.put("diskWrites", getDiskWrites());
        map.put("diskWriteBytes", getDiskWriteBytes());
        map.put("diskDroppedWrites", getDiskDroppedWrites());
        map.put("diskEvictions", getDiskEvictions());
        map.put("diskCorruptions", getDiskCorruptions());
        map.put("diskLoadTimeMs", getDiskLoadTimeMs());
        map.put("asyncDiskRestores", getAsyncDiskRestores());
        map.put("admitReservedBytes", getAdmitReservedBytes());
        map.put("parallelGatherChunks", getParallelGatherChunks());
        map.put("doubleBufferedH2dOverlaps", getDoubleBufferedH2dOverlaps());
        map.put("hashComputeCalls", getHashComputeCalls());
        map.put("d2hChunkExtractions", getD2hChunkExtractions());
        map.put("reparkPrefixBlocksSkipped", getReparkPrefixBlocksSkipped());
        map.put("reparkMissingPartRepairs", getReparkMissingPartRepairs());
        return map;
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        // Gracefully drain in-flight writes and background restores.
        readExecutor.shutdown();
        gatherExecutor.shutdown();
        writeExecutor.shutdown();
        try {
            if (!readExecutor.awaitTermination(5, TimeUnit.SECONDS)) {
                readExecutor.shutdownNow();
            }
            if (!gatherExecutor.awaitTermination(5, TimeUnit.SECONDS)) {
                gatherExecutor.shutdownNow();
            }
            if (!writeExecutor.awaitTermination(5, TimeUnit.SECONDS)) {
                writeExecutor.shutdownNow();
            }
        } catch (InterruptedException e) {
            readExecutor.shutdownNow();
            gatherExecutor.shutdownNow();
            writeExecutor.shutdownNow();
            Thread.currentThread().interrupt();
        } finally {
            for (PendingChunkWrite pending : activePendingWrites) {
                pending.closeSnapshots();
            }
            activePendingWrites.clear();
            inFlightChunks.clear();
            pinnedReadPaths.clear();
            admitReservedBytes.set(0L);
        }
    }

    // ── SWA layer coverage math ──────────────────────────────────────────────────

    private BitSet computeLayersToStore(int chunkIdx, int chunkEnd, int coveredTokens) {
        int numLayers = schema.getNumLayers();
        int[] windows = schema.getLayerWindowSizes();
        BitSet bits = new BitSet(numLayers);
        for (int li = 0; li < numLayers; li++) {
            int w = windows[li];
            if (w <= 0 || chunkIdx == 0 || chunkEnd > coveredTokens - w) {
                bits.set(li);
            }
        }
        return bits;
    }

    private BitSet computeNeededLayersForRead(int chunkEnd, int targetTokens) {
        int numLayers = schema.getNumLayers();
        int[] windows = schema.getLayerWindowSizes();
        BitSet bits = new BitSet(numLayers);
        for (int li = 0; li < numLayers; li++) {
            int w = windows[li];
            if (w <= 0 || chunkEnd > targetTokens - w) {
                bits.set(li);
            }
        }
        return bits;
    }

    private boolean isChainSwaValid(List<ChunkMeta> chain, int[] chunkEnds, int endIdx, int targetTokens) {
        int numLayers = schema.getNumLayers();
        int[] windows = schema.getLayerWindowSizes();
        for (int ci = 0; ci <= endIdx; ci++) {
            ChunkMeta meta = chain.get(ci);
            int chunkEnd = chunkEnds[ci];
            for (int li = 0; li < numLayers; li++) {
                int w = windows[li];
                if (w <= 0 || chunkEnd > targetTokens - w) {
                    if (!meta.storedLayers.get(li)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // ── Extraction, serialization, and reading ──────────────────────────────────

    private PendingChunkWrite extractChunkWrite(String chunkKey,
                                                String prevKey,
                                                byte[] chunkHash,
                                                byte[] prevHash,
                                                int tokenStart,
                                                int tokenLen,
                                                BitSet layersToStore,
                                                INDArray[] srcBuffers,
                                                Map<String, INDArray> recurrentState,
                                                int deviceId) {
        d2hChunkExtractions.incrementAndGet();
        long estimated = 0L;
        for (int li = layersToStore.nextSetBit(0); li >= 0; li = layersToStore.nextSetBit(li + 1)) {
            estimated += (long) tokenLen * schema.getLayerKvHeads()[li] * schema.getLayerHeadDims()[li]
                    * schema.getLayerDtypes()[li].width();
        }
        if (recurrentState != null && !recurrentState.isEmpty()) {
            for (INDArray arr : recurrentState.values()) {
                if (arr != null && !arr.wasClosed()) {
                    estimated += arr.length() * (long) arr.dataType().width();
                }
            }
        }
        if (queuedWriteBytes.get() + estimated > MAX_QUEUED_WRITE_BYTES) {
            diskDroppedWrites.incrementAndGet();
            log.debug("[KvChunkDiskStore] dropping async write for chunk {} (queuedBytes={}MB + {}MB > {}MB)",
                    chunkKey, queuedWriteBytes.get() / (1024L * 1024L),
                    estimated / (1024L * 1024L), MAX_QUEUED_WRITE_BYTES / (1024L * 1024L));
            return null;
        }

        List<LayerPayload> layerPayloads = new ArrayList<>(layersToStore.cardinality());
        List<RecurrentPayload> recurrentPayloads = recurrentState != null && !recurrentState.isEmpty()
                ? new ArrayList<>(recurrentState.size()) : Collections.emptyList();
        long actualBytes = 0L;
        try {
            // Async D2D contiguous snapshot only — D2H ensureLocation(HOST) + byte[] copy runs
            // asynchronously on writeExecutor so closeSession() never stalls the request thread.
            for (int li = layersToStore.nextSetBit(0); li >= 0; li = layersToStore.nextSetBit(li + 1)) {
                INDArray src = srcBuffers[li];
                INDArray slice = src.get(
                        NDArrayIndex.all(),
                        NDArrayIndex.interval(tokenStart, tokenStart + tokenLen),
                        NDArrayIndex.all(),
                        NDArrayIndex.all());
                INDArray snapshot = slice.dup('c');
                long byteLen = snapshot.length() * (long) snapshot.dataType().width();
                if (byteLen > Integer.MAX_VALUE) {
                    snapshot.close();
                    throw new IllegalStateException("Tensor byte length exceeds 2GB limit: " + byteLen);
                }
                layerPayloads.add(new LayerPayload(li, src.dataType(), snapshot.shape().clone(), snapshot));
                actualBytes += byteLen;
            }

            if (recurrentState != null && !recurrentState.isEmpty()) {
                for (Map.Entry<String, INDArray> entry : recurrentState.entrySet()) {
                    INDArray arr = entry.getValue();
                    if (arr == null || arr.wasClosed()) continue;
                    INDArray snapshot = arr.dup('c');
                    long byteLen = snapshot.length() * (long) snapshot.dataType().width();
                    if (byteLen > Integer.MAX_VALUE) {
                        snapshot.close();
                        throw new IllegalStateException("Tensor byte length exceeds 2GB limit: " + byteLen);
                    }
                    recurrentPayloads.add(new RecurrentPayload(
                            entry.getKey(), arr.dataType(), snapshot.shape().clone(), snapshot));
                    actualBytes += byteLen;
                }
            }
        } catch (RuntimeException e) {
            for (LayerPayload lp : layerPayloads) lp.closeSnapshot();
            for (RecurrentPayload rp : recurrentPayloads) rp.closeSnapshot();
            throw e;
        }

        return new PendingChunkWrite(chunkKey, prevKey, chunkHash, prevHash, tokenLen,
                layersToStore, layerPayloads, recurrentPayloads, actualBytes, deviceId);
    }

    private void enqueueWrite(PendingChunkWrite pending) {
        queuedWriteBytes.addAndGet(pending.estimatedBytes);
        inFlightChunks.put(pending.chunkKey, pending.coverage);
        activePendingWrites.add(pending);
        try {
            writeExecutor.execute(() -> {
                try {
                    writeChunkToDisk(pending);
                } catch (Throwable t) {
                    log.warn("[KvChunkDiskStore] failed to persist chunk {}: {}", pending.chunkKey, t.getMessage());
                } finally {
                    pending.closeSnapshots();
                    activePendingWrites.remove(pending);
                    inFlightChunks.remove(pending.chunkKey, pending.coverage);
                    queuedWriteBytes.addAndGet(-pending.estimatedBytes);
                }
            });
        } catch (RejectedExecutionException e) {
            pending.closeSnapshots();
            activePendingWrites.remove(pending);
            inFlightChunks.remove(pending.chunkKey, pending.coverage);
            queuedWriteBytes.addAndGet(-pending.estimatedBytes);
            diskDroppedWrites.incrementAndGet();
            log.debug("[KvChunkDiskStore] write queue full; dropped chunk {}", pending.chunkKey);
        }
    }

    private void writeChunkToDisk(PendingChunkWrite pending) throws IOException {
        if (pending.deviceId >= 0) {
            try {
                Nd4j.getAffinityManager().setDeviceForCurrentThread(pending.deviceId);
            } catch (Exception ignored) {
            }
        }
        Path finalFile = namespaceDir.resolve(pending.chunkKey + CHUNK_EXT);
        Path tmpFile = namespaceDir.resolve(
                pending.chunkKey + ".tmp." + ProcessHandle.current().pid() + "." + tmpSeq.incrementAndGet());

        CRC32 crc = new CRC32();
        long payloadBytes = 0L;
        for (LayerPayload lp : pending.layers) {
            if (lp.bytes == null && lp.snapshot != null) {
                try {
                    lp.bytes = extractRawBytes(lp.snapshot);
                } finally {
                    lp.closeSnapshot();
                }
            }
            crc.update(lp.bytes);
            payloadBytes += lp.bytes.length;
        }
        for (RecurrentPayload rp : pending.recurrentPayloads) {
            if (rp.bytes == null && rp.snapshot != null) {
                try {
                    rp.bytes = extractRawBytes(rp.snapshot);
                } finally {
                    rp.closeSnapshot();
                }
            }
            crc.update(rp.bytes);
            payloadBytes += rp.bytes.length;
        }
        int payloadCrc32 = (int) crc.getValue();
        int flags = ByteOrder.nativeOrder() == ByteOrder.BIG_ENDIAN ? FLAG_BIG_ENDIAN : 0;

        try {
            try (DataOutputStream dos = new DataOutputStream(
                    new BufferedOutputStream(Files.newOutputStream(tmpFile), 256 * 1024))) {
                dos.writeInt(MAGIC);
                dos.writeInt(FORMAT_VERSION);
                dos.write(runtimeSalt);
                dos.write(pending.chunkHash);
                dos.write(pending.prevHash);
                dos.writeInt(pending.tokenCount);
                dos.writeInt(schema.getNumLayers());
                dos.writeInt(pending.layers.size());
                dos.writeInt(pending.recurrentPayloads.size());
                dos.writeInt(flags);
                dos.writeLong(payloadBytes);
                dos.writeInt(payloadCrc32);

                long offset = 0L;
                for (LayerPayload lp : pending.layers) {
                    dos.writeInt(lp.layerIndex);
                    dos.writeInt(lp.dtype.ordinal());
                    dos.writeInt(lp.shape.length);
                    for (long dim : lp.shape) {
                        dos.writeLong(dim);
                    }
                    dos.writeLong(offset);
                    dos.writeLong(lp.bytes.length);
                    offset += lp.bytes.length;
                }
                for (RecurrentPayload rp : pending.recurrentPayloads) {
                    dos.writeUTF(rp.name);
                    dos.writeInt(rp.dtype.ordinal());
                    dos.writeInt(rp.shape.length);
                    for (long dim : rp.shape) {
                        dos.writeLong(dim);
                    }
                    dos.writeLong(offset);
                    dos.writeLong(rp.bytes.length);
                    offset += rp.bytes.length;
                }

                for (LayerPayload lp : pending.layers) {
                    dos.write(lp.bytes);
                }
                for (RecurrentPayload rp : pending.recurrentPayloads) {
                    dos.write(rp.bytes);
                }
                dos.flush();
            }

            setRestrictedFilePermissions(tmpFile);
            try {
                Files.move(tmpFile, finalFile, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            } catch (AtomicMoveNotSupportedException e) {
                Files.move(tmpFile, finalFile, StandardCopyOption.REPLACE_EXISTING);
            }
            setRestrictedFilePermissions(finalFile);

            long fileSize = Files.size(finalFile);
            long now = System.currentTimeMillis();
            ChunkMeta meta = new ChunkMeta(
                    pending.chunkKey,
                    pending.prevKey,
                    pending.chunkHash,
                    pending.prevHash,
                    pending.tokenCount,
                    pending.storedLayers,
                    !pending.recurrentPayloads.isEmpty(),
                    fileSize,
                    finalFile,
                    now);

            lock.writeLock().lock();
            try {
                registerChunkLocked(meta);
                enforceGlobalBudgetLocked(finalFile);
            } finally {
                lock.writeLock().unlock();
            }

            diskWrites.incrementAndGet();
            diskWriteBytes.addAndGet(fileSize);
        } catch (IOException | RuntimeException e) {
            deleteQuietly(tmpFile);
            throw e;
        }
    }

    private StagedFullChunk stageFullChunkFromDisk(ChunkMeta meta,
                                                   BitSet neededLayers,
                                                   boolean loadRecurrent) {
        if (!Files.isRegularFile(meta.filePath)) {
            removeCorruptOrMissing(meta, false);
            return null;
        }
        try (DataInputStream dis = new DataInputStream(
                new BufferedInputStream(Files.newInputStream(meta.filePath), 256 * 1024))) {
            int magic = dis.readInt();
            int version = dis.readInt();
            if (magic != MAGIC || version != FORMAT_VERSION) {
                removeCorruptOrMissing(meta, true);
                return null;
            }
            byte[] fileSalt = new byte[32];
            byte[] fileChunkHash = new byte[32];
            byte[] filePrevHash = new byte[32];
            dis.readFully(fileSalt);
            dis.readFully(fileChunkHash);
            dis.readFully(filePrevHash);
            if (!Arrays.equals(fileSalt, runtimeSalt) || !Arrays.equals(fileChunkHash, meta.chunkHash)) {
                removeCorruptOrMissing(meta, true);
                return null;
            }
            int tokenCount = dis.readInt();
            int totalLayers = dis.readInt();
            int storedLayerCount = dis.readInt();
            int recurrentCount = dis.readInt();
            int flags = dis.readInt();
            long payloadBytes = dis.readLong();
            int expectedCrc32 = dis.readInt();

            int expectedEndianFlag = ByteOrder.nativeOrder() == ByteOrder.BIG_ENDIAN ? FLAG_BIG_ENDIAN : 0;
            if (tokenCount != meta.tokenCount
                    || totalLayers != schema.getNumLayers()
                    || (flags & FLAG_BIG_ENDIAN) != expectedEndianFlag
                    || payloadBytes < 0L) {
                removeCorruptOrMissing(meta, true);
                return null;
            }

            int[] layerIndices = new int[storedLayerCount];
            DataType[] layerDtypes = new DataType[storedLayerCount];
            long[][] layerShapes = new long[storedLayerCount][];
            long[] layerByteLens = new long[storedLayerCount];
            DataType[] allDtypes = DataType.values();
            long accounted = 0L;

            for (int i = 0; i < storedLayerCount; i++) {
                int li = dis.readInt();
                int dtypeOrd = dis.readInt();
                int rank = dis.readInt();
                if (li < 0 || li >= totalLayers || dtypeOrd < 0 || dtypeOrd >= allDtypes.length || rank < 1 || rank > 8) {
                    removeCorruptOrMissing(meta, true);
                    return null;
                }
                long[] shape = new long[rank];
                for (int d = 0; d < rank; d++) {
                    shape[d] = dis.readLong();
                }
                long offsetInPayload = dis.readLong();
                long byteLen = dis.readLong();
                if (offsetInPayload != accounted || byteLen < 0 || byteLen > Integer.MAX_VALUE) {
                    removeCorruptOrMissing(meta, true);
                    return null;
                }
                layerIndices[i] = li;
                layerDtypes[i] = allDtypes[dtypeOrd];
                layerShapes[i] = shape;
                layerByteLens[i] = byteLen;
                accounted += byteLen;
            }

            String[] recNames = new String[recurrentCount];
            DataType[] recDtypes = new DataType[recurrentCount];
            long[][] recShapes = new long[recurrentCount][];
            long[] recByteLens = new long[recurrentCount];
            for (int i = 0; i < recurrentCount; i++) {
                recNames[i] = dis.readUTF();
                int dtypeOrd = dis.readInt();
                int rank = dis.readInt();
                if (dtypeOrd < 0 || dtypeOrd >= allDtypes.length || rank < 0 || rank > 8) {
                    removeCorruptOrMissing(meta, true);
                    return null;
                }
                long[] shape = new long[rank];
                for (int d = 0; d < rank; d++) {
                    shape[d] = dis.readLong();
                }
                long offsetInPayload = dis.readLong();
                long byteLen = dis.readLong();
                if (offsetInPayload != accounted || byteLen < 0 || byteLen > Integer.MAX_VALUE) {
                    removeCorruptOrMissing(meta, true);
                    return null;
                }
                recDtypes[i] = allDtypes[dtypeOrd];
                recShapes[i] = shape;
                recByteLens[i] = byteLen;
                accounted += byteLen;
            }
            if (accounted != payloadBytes) {
                removeCorruptOrMissing(meta, true);
                return null;
            }

            // Stream through payload sequentially while verifying CRC32; only materialize layers needed for this read.
            CRC32 crc = new CRC32();
            List<LayerPayload> loadedLayers = new ArrayList<>(neededLayers.cardinality());
            for (int i = 0; i < storedLayerCount; i++) {
                byte[] buf = new byte[(int) layerByteLens[i]];
                dis.readFully(buf);
                crc.update(buf);
                if (neededLayers.get(layerIndices[i])) {
                    loadedLayers.add(new LayerPayload(layerIndices[i], layerDtypes[i], layerShapes[i], buf));
                }
            }
            List<RecurrentPayload> loadedRecurrent = Collections.emptyList();
            if (recurrentCount > 0) {
                loadedRecurrent = loadRecurrent ? new ArrayList<>(recurrentCount) : Collections.emptyList();
                for (int i = 0; i < recurrentCount; i++) {
                    byte[] buf = new byte[(int) recByteLens[i]];
                    dis.readFully(buf);
                    crc.update(buf);
                    if (loadRecurrent) {
                        loadedRecurrent.add(new RecurrentPayload(recNames[i], recDtypes[i], recShapes[i], buf));
                    }
                }
            }

            if ((int) crc.getValue() != expectedCrc32) {
                log.warn("[KvChunkDiskStore] CRC32 mismatch on {}; deleting corrupt chunk", meta.filePath);
                removeCorruptOrMissing(meta, true);
                return null;
            }
            return new StagedFullChunk(meta, tokenCount, loadedLayers, loadedRecurrent);
        } catch (IOException | RuntimeException e) {
            log.warn("[KvChunkDiskStore] failed reading chunk {}: {}", meta.filePath, e.getMessage());
            removeCorruptOrMissing(meta, true);
            return null;
        }
    }

    private boolean applyStagedFullChunk(StagedFullChunk staged,
                                         int dstTokenOffset,
                                         INDArray[] dstBuffers,
                                         Map<String, INDArray> recurrentOut) {
        try {
            for (LayerPayload lp : staged.loadedLayers) {
                INDArray dstBuf = dstBuffers[lp.layerIndex];
                if (dstBuf.dataType() != lp.dtype) {
                    removeCorruptOrMissing(staged.meta, true);
                    return false;
                }
                INDArray dstSlice = dstBuf.get(
                        NDArrayIndex.all(),
                        NDArrayIndex.interval(dstTokenOffset, dstTokenOffset + staged.tokenCount),
                        NDArrayIndex.all(),
                        NDArrayIndex.all());
                restoreRawBytes(lp.bytes, lp.dtype, lp.shape, dstSlice);
            }

            if (recurrentOut != null && !staged.loadedRecurrent.isEmpty()) {
                for (RecurrentPayload rp : staged.loadedRecurrent) {
                    INDArray dst = recurrentOut.get(rp.name);
                    if (dst != null && !dst.wasClosed()) {
                        restoreRawBytes(rp.bytes, rp.dtype, rp.shape, dst);
                    } else {
                        INDArray created = createArrayFromBytes(rp.bytes, rp.dtype, rp.shape);
                        recurrentOut.put(rp.name, created);
                    }
                }
            }
            return true;
        } catch (RuntimeException e) {
            log.warn("[KvChunkDiskStore] failed applying staged chunk {}: {}", staged.meta.filePath, e.getMessage());
            removeCorruptOrMissing(staged.meta, true);
            return false;
        }
    }

    // ── Startup scan, index maintenance, and LRU eviction ───────────────────────

    private void scanExistingStorage() {
        List<Path> allGlobalFiles = new ArrayList<>();
        try (DirectoryStream<Path> dirs = Files.newDirectoryStream(storageDir)) {
            for (Path sub : dirs) {
                if (!Files.isDirectory(sub)) continue;
                boolean isOurs = sub.equals(namespaceDir);
                try (DirectoryStream<Path> files = Files.newDirectoryStream(sub)) {
                    for (Path f : files) {
                        if (!Files.isRegularFile(f)) continue;
                        String name = f.getFileName().toString();
                        if (name.contains(".tmp.")) {
                            if (isOurs) deleteQuietly(f);
                            continue;
                        }
                        if (!name.endsWith(CHUNK_EXT)) continue;
                        allGlobalFiles.add(f);
                    }
                } catch (IOException e) {
                    log.debug("[KvChunkDiskStore] skipping unreadable subdir {}: {}", sub, e.getMessage());
                }
            }
        } catch (IOException e) {
            log.warn("[KvChunkDiskStore] failed scanning {}: {}", storageDir, e.getMessage());
            return;
        }

        // Order oldest-modified first so LinkedHashMap iteration order matches LRU.
        allGlobalFiles.sort(Comparator.comparingLong(KvChunkDiskStore::safeLastModifiedMs));

        lock.writeLock().lock();
        try {
            for (Path f : allGlobalFiles) {
                long size = safeFileSize(f);
                if (size <= 0L) continue;
                if (f.getParent() != null && f.getParent().equals(namespaceDir)) {
                    ChunkMeta meta = readHeaderOnly(f, size);
                    if (meta != null) {
                        registerChunkLocked(meta);
                    } else {
                        deleteQuietly(f);
                        diskCorruptions.incrementAndGet();
                    }
                } else {
                    globalFileBytesLru.put(f, size);
                    totalGlobalBytes += size;
                }
            }
            enforceGlobalBudgetLocked(null);
        } finally {
            lock.writeLock().unlock();
        }
    }

    private ChunkMeta readHeaderOnly(Path file, long fileSize) {
        try (DataInputStream dis = new DataInputStream(
                new BufferedInputStream(Files.newInputStream(file), 8192))) {
            int magic = dis.readInt();
            int version = dis.readInt();
            if (magic != MAGIC || version != FORMAT_VERSION) {
                return null;
            }
            byte[] fileSalt = new byte[32];
            byte[] fileChunkHash = new byte[32];
            byte[] filePrevHash = new byte[32];
            dis.readFully(fileSalt);
            dis.readFully(fileChunkHash);
            dis.readFully(filePrevHash);
            if (!Arrays.equals(fileSalt, runtimeSalt)) {
                return null;
            }
            int tokenCount = dis.readInt();
            int totalLayers = dis.readInt();
            int storedLayerCount = dis.readInt();
            int recurrentCount = dis.readInt();
            int flags = dis.readInt();
            long payloadBytes = dis.readLong();
            dis.readInt(); // crc32

            int expectedEndianFlag = ByteOrder.nativeOrder() == ByteOrder.BIG_ENDIAN ? FLAG_BIG_ENDIAN : 0;
            if (tokenCount < schema.getBlockSize()
                    || tokenCount > schema.getChunkTokens()
                    || (tokenCount % schema.getBlockSize()) != 0
                    || totalLayers != schema.getNumLayers()
                    || storedLayerCount < 0 || storedLayerCount > totalLayers
                    || recurrentCount < 0
                    || (flags & FLAG_BIG_ENDIAN) != expectedEndianFlag
                    || payloadBytes < 0L || payloadBytes > fileSize) {
                return null;
            }

            BitSet storedLayers = new BitSet(totalLayers);
            for (int i = 0; i < storedLayerCount; i++) {
                int li = dis.readInt();
                dis.readInt(); // dtype
                int rank = dis.readInt();
                if (li < 0 || li >= totalLayers || rank < 1 || rank > 8) return null;
                for (int d = 0; d < rank; d++) dis.readLong();
                dis.readLong(); // offset
                dis.readLong(); // len
                storedLayers.set(li);
            }

            String chunkKey = toHex(fileChunkHash, 16);
            String prevKey = Arrays.equals(filePrevHash, runtimeSalt) ? saltPrefix : toHex(filePrevHash, 16);
            return new ChunkMeta(chunkKey, prevKey, fileChunkHash, filePrevHash,
                    tokenCount, storedLayers, recurrentCount > 0, fileSize, file, safeLastModifiedMs(file));
        } catch (IOException e) {
            return null;
        }
    }

    private void registerChunkLocked(ChunkMeta meta) {
        ChunkMeta prev = chunksByKey.put(meta.chunkKey, meta);
        if (prev != null) {
            totalNamespaceBytes = Math.max(0L, totalNamespaceBytes - prev.fileBytes);
            removeFromPartialTailIndexLocked(prev);
        }
        totalNamespaceBytes += meta.fileBytes;

        if (meta.tokenCount < schema.getChunkTokens()) {
            partialTailsByPrevKey
                    .computeIfAbsent(meta.prevKey, k -> new ArrayList<>())
                    .add(meta);
        }

        Long oldGlobal = globalFileBytesLru.put(meta.filePath, meta.fileBytes);
        if (oldGlobal != null) {
            totalGlobalBytes = Math.max(0L, totalGlobalBytes - oldGlobal);
        }
        totalGlobalBytes += meta.fileBytes;
    }

    private void removeFromPartialTailIndexLocked(ChunkMeta meta) {
        if (meta.tokenCount >= schema.getChunkTokens()) return;
        List<ChunkMeta> list = partialTailsByPrevKey.get(meta.prevKey);
        if (list != null) {
            list.removeIf(c -> c.chunkKey.equals(meta.chunkKey));
            if (list.isEmpty()) {
                partialTailsByPrevKey.remove(meta.prevKey);
            }
        }
    }

    private void touchChunkLru(ChunkMeta meta) {
        long now = System.currentTimeMillis();
        meta.lastAccessMs = now;
        lock.writeLock().lock();
        try {
            chunksByKey.get(meta.chunkKey);
            globalFileBytesLru.get(meta.filePath);
        } finally {
            lock.writeLock().unlock();
        }
        try {
            Files.setLastModifiedTime(meta.filePath, FileTime.fromMillis(now));
        } catch (IOException ignore) {
            // Best-effort mtime refresh for cross-restart LRU ordering.
        }
    }

    private void removeCorruptOrMissing(ChunkMeta meta, boolean corrupt) {
        if (corrupt) {
            diskCorruptions.incrementAndGet();
            deleteQuietly(meta.filePath);
        }
        lock.writeLock().lock();
        try {
            ChunkMeta removed = chunksByKey.remove(meta.chunkKey);
            if (removed != null) {
                totalNamespaceBytes = Math.max(0L, totalNamespaceBytes - removed.fileBytes);
                removeFromPartialTailIndexLocked(removed);
            }
            Long globalRemoved = globalFileBytesLru.remove(meta.filePath);
            if (globalRemoved != null) {
                totalGlobalBytes = Math.max(0L, totalGlobalBytes - globalRemoved);
            }
        } finally {
            lock.writeLock().unlock();
        }
    }

    private void enforceGlobalBudgetLocked(Path protectedFile) {
        if (maxDiskBytes <= 0L) return;
        while (totalGlobalBytes > maxDiskBytes && !globalFileBytesLru.isEmpty()) {
            Path victim = null;
            Long victimSize = null;
            for (Map.Entry<Path, Long> entry : globalFileBytesLru.entrySet()) {
                if ((protectedFile != null && protectedFile.equals(entry.getKey()))
                        || isPathPinnedForRead(entry.getKey())) {
                    continue;
                }
                victim = entry.getKey();
                victimSize = entry.getValue();
                break;
            }
            if (victim == null) break;

            globalFileBytesLru.remove(victim);
            totalGlobalBytes = Math.max(0L, totalGlobalBytes - victimSize);
            if (victim.getParent() != null && victim.getParent().equals(namespaceDir)) {
                String fn = victim.getFileName().toString();
                if (fn.endsWith(CHUNK_EXT)) {
                    String key = fn.substring(0, fn.length() - CHUNK_EXT.length());
                    ChunkMeta removed = chunksByKey.remove(key);
                    if (removed != null) {
                        totalNamespaceBytes = Math.max(0L, totalNamespaceBytes - removed.fileBytes);
                        removeFromPartialTailIndexLocked(removed);
                    }
                }
            }
            deleteQuietly(victim);
            diskEvictions.incrementAndGet();
        }
    }

    // ── Low-level ND4J bulk byte helpers & hashing ──────────────────────────────

    private static byte[] extractRawBytes(INDArray array) {
        INDArray contig = (array.isView() || array.ordering() != 'c') ? array.dup('c') : array;
        try {
            Nd4j.getAffinityManager().ensureLocation(contig, AffinityManager.Location.HOST);
            long expectedLong = contig.length() * (long) contig.dataType().width();
            if (expectedLong > Integer.MAX_VALUE) {
                throw new IllegalStateException("Tensor byte length exceeds 2GB limit: " + expectedLong);
            }
            int expected = (int) expectedLong;
            ByteBuffer src = contig.data().asNio().duplicate();
            src.clear();
            src.limit(expected);
            byte[] out = new byte[expected];
            src.get(out);
            return out;
        } finally {
            if (contig != array && !contig.wasClosed()) {
                contig.close();
            }
        }
    }

    private static void restoreRawBytes(byte[] bytes, DataType dtype, long[] shape, INDArray dstSlice) {
        INDArray tmp = createArrayFromBytes(bytes, dtype, shape);
        try {
            dstSlice.assign(tmp);
        } finally {
            if (!tmp.wasClosed()) {
                tmp.close();
            }
        }
    }

    private static INDArray createArrayFromBytes(byte[] bytes, DataType dtype, long[] shape) {
        INDArray arr = Nd4j.createUninitialized(dtype, shape, 'c');
        ByteBuffer dst = arr.data().asNio().duplicate();
        dst.clear();
        dst.put(bytes);
        Nd4j.getAffinityManager().tagLocation(arr, AffinityManager.Location.HOST);
        return arr;
    }

    private static byte[] computeRuntimeSalt(ModelKvSchema schema) {
        try {
            ByteArrayOutputStream baos = new ByteArrayOutputStream(2048);
            DataOutputStream dos = new DataOutputStream(baos);
            dos.writeUTF("KVKC-v" + FORMAT_VERSION);
            dos.writeUTF(schema.getModelFingerprint());
            dos.writeInt(schema.getBlockSize());
            dos.writeInt(schema.getChunkTokens());
            dos.writeInt(schema.getNumLayers());
            for (int i = 0; i < schema.getNumLayers(); i++) {
                dos.writeUTF(schema.getLayerNames().get(i));
                dos.writeUTF(schema.getLayerDtypes()[i].name());
                dos.writeLong(schema.getLayerKvHeads()[i]);
                dos.writeLong(schema.getLayerHeadDims()[i]);
                dos.writeInt(schema.getLayerWindowSizes()[i]);
            }
            dos.writeInt(schema.getRecurrentStateNames().size());
            for (String rec : schema.getRecurrentStateNames()) {
                dos.writeUTF(rec);
            }
            dos.flush();
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            return md.digest(baos.toByteArray());
        } catch (IOException | NoSuchAlgorithmException e) {
            throw new IllegalStateException("Unable to compute KV disk cache runtime salt", e);
        }
    }

    private static byte[] hashChunk(byte[] prevHash, int[] tokenIds, int offset, int length) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            md.update(prevHash);
            ByteBuffer buf = ByteBuffer.allocate(4 + length * 4).order(ByteOrder.LITTLE_ENDIAN);
            buf.putInt(length);
            for (int i = 0; i < length; i++) {
                buf.putInt(tokenIds[offset + i]);
            }
            md.update(buf.array());
            return md.digest();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    private static String toHex(byte[] bytes, int numBytes) {
        int n = Math.min(numBytes, bytes.length);
        char[] hex = new char[n * 2];
        final char[] digits = "0123456789abcdef".toCharArray();
        for (int i = 0; i < n; i++) {
            int v = bytes[i] & 0xFF;
            hex[i * 2] = digits[v >>> 4];
            hex[i * 2 + 1] = digits[v & 0x0F];
        }
        return new String(hex);
    }

    private static void createRestrictedDirectory(Path dir) throws IOException {
        Files.createDirectories(dir);
        try {
            Files.setPosixFilePermissions(dir, DIR_PERMS);
        } catch (UnsupportedOperationException | IOException ignore) {
            // Non-POSIX filesystem (e.g. Windows)
        }
    }

    private static void setRestrictedFilePermissions(Path file) {
        try {
            Files.setPosixFilePermissions(file, FILE_PERMS);
        } catch (UnsupportedOperationException | IOException ignore) {
            // Non-POSIX filesystem
        }
    }

    private static void deleteQuietly(Path path) {
        if (path == null) return;
        try {
            Files.deleteIfExists(path);
        } catch (IOException ignore) {
            // best effort
        }
    }

    private static long safeFileSize(Path path) {
        try {
            return Files.size(path);
        } catch (IOException e) {
            return 0L;
        }
    }

    private static long safeLastModifiedMs(Path path) {
        try {
            return Files.getLastModifiedTime(path).toMillis();
        } catch (IOException e) {
            return 0L;
        }
    }
}
