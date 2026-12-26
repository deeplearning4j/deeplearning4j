/*
 * ******************************************************************************
 * *
 * *
 * * This program and the accompanying materials are made available under the
 * * terms of the Apache License, Version 2.0 which is available at
 * * https://www.apache.org/licenses/LICENSE-2.0.
 * *
 * * See the NOTICE file distributed with this work for additional
 * * information regarding copyright ownership.
 * * Unless required by applicable law or agreed to in writing, software
 * * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * * License for the specific language governing permissions and limitations
 * * under the License.
 * *
 * * SPDX-License-Identifier: Apache-2.0
 * *****************************************************************************
 */

package org.nd4j.autodiff.samediff.serde;

import com.google.flatbuffers.FlatBufferBuilder;
import lombok.NonNull;
import lombok.SneakyThrows;
import lombok.extern.slf4j.Slf4j;
import lombok.val;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.autodiff.execution.conf.ExecutorConfiguration;
import org.nd4j.autodiff.execution.conf.OutputMode;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.*; // Import base package
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.common.base.Preconditions;
import org.nd4j.common.primitives.Pair;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.graph.*; // Assuming FlatBuffers generated classes are here
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.StringStorage;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.exception.ND4JUnknownDataTypeException;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.learning.GradientUpdater;
import org.nd4j.linalg.learning.config.IUpdater;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.shade.guava.primitives.Ints; // Use shaded Guava

import java.io.*;
import java.lang.reflect.Field;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.util.*;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import static org.nd4j.linalg.api.buffer.DataType.FLOAT16;


/**
 * SameDiffSerializer: Serializes/deserializes SameDiff instances.
 * Supports sharding and large models (&gt;2GB) using a format where FlatBuffers
 * handle metadata and large array data is appended as raw binary blobs within
 * each shard file, referenced by a manifest map within the same file.
 * File extension: .sdnb (SameDiff Native Blob)
 */
@Slf4j
public class SameDiffSerializer {
    private static final ThreadLocal<Boolean> FILE_BACKED_CPU_LOAD = new ThreadLocal<>();
    private static final ThreadLocal<MmapSpilloverLoadState> MMAP_SPILLOVER_STATE = new ThreadLocal<>();

    private static final class MmapSpilloverLoadState {
        final long gpuVramBudgetBytes;
        final long minMmapTensorBytes;
        long loadedGpuBytes;

        MmapSpilloverLoadState(long gpuVramBudgetBytes, long minMmapTensorBytes) {
            this.gpuVramBudgetBytes = Math.max(0L, gpuVramBudgetBytes);
            this.minMmapTensorBytes = Math.max(0L, minMmapTensorBytes);
        }

        boolean shouldSpillToMmap(long lengthBytes) {
            if (lengthBytes <= 0L || lengthBytes > Integer.MAX_VALUE) {
                return false;
            }
            if (lengthBytes >= minMmapTensorBytes && loadedGpuBytes + lengthBytes > gpuVramBudgetBytes) {
                return true;
            }
            loadedGpuBytes += lengthBytes;
            return false;
        }
    }

    /**
     * Loads a serialized SameDiff model while enforcing a GPU VRAM weight budget: once loaded
     * GPU weights reach {@code gpuVramBudgetBytes}, subsequent appended weights (&gt;= {@code minMmapTensorBytes})
     * are mapped zero-copy from disk as CPU-resident {@code mmap} tensors (0 bytes GPU VRAM,
     * {@code ownerDevice = CPU}).
     *
     * @param modelFile          the .sdnb model file to load
     * @param gpuVramBudgetBytes maximum weight bytes to place in GPU VRAM (0 spills all eligible weights to mmap)
     * @param minMmapTensorBytes minimum tensor byte size eligible for mmap spillover
     * @return loaded SameDiff instance with overflow weights backed by zero-copy mmap
     */
    public static SameDiff loadWithMmapSpillover(@NonNull File modelFile, long gpuVramBudgetBytes,
                                                 long minMmapTensorBytes) throws IOException {
        MmapSpilloverLoadState previous = MMAP_SPILLOVER_STATE.get();
        MMAP_SPILLOVER_STATE.set(new MmapSpilloverLoadState(gpuVramBudgetBytes, minMmapTensorBytes));
        try {
            return load(modelFile, false);
        } finally {
            if (previous == null) {
                MMAP_SPILLOVER_STATE.remove();
            } else {
                MMAP_SPILLOVER_STATE.set(previous);
            }
        }
    }

    /**
     * Loads a serialized SameDiff model with mmap spillover using the default 4 MiB tensor threshold.
     */
    public static SameDiff loadWithMmapSpillover(@NonNull File modelFile, long gpuVramBudgetBytes) throws IOException {
        return loadWithMmapSpillover(modelFile, gpuVramBudgetBytes, 4L * 1024 * 1024);
    }

    // Only called for disposable, writable SDZ extraction files. Scope is restored
    // even on failure; other threads and ordinary loads retain existing semantics.
    static SameDiff loadFileBackedCpu(File extractedModel) throws IOException {
        Boolean previous = FILE_BACKED_CPU_LOAD.get();
        FILE_BACKED_CPU_LOAD.set(true);
        try {
            return load(extractedModel, false);
        } finally {
            if (previous == null) FILE_BACKED_CPU_LOAD.remove();
            else FILE_BACKED_CPU_LOAD.set(previous);
        }
    }


    // --- Constants ---
    private static final byte[] FILE_MAGIC = "SDNB".getBytes();
    private static final int FILE_VERSION = 1; // Version for this specific format
    /**
     * Array layout version, recorded as {@link #META_ND4J_FORMAT_VERSION} in every FlatGraph this class writes. From
     * version 2 each array payload is its elements in dense 'c' order and FlatArray.byteOrder is the byte order of the
     * payload. Before it (version 1, or no version recorded) a numeric payload was the array's raw storage span in the
     * writer's native byte order and byteOrder held its ORDERING (0 = 'c', 1 = 'f'); such files are still read that
     * way. The SDNB container ({@link #FILE_VERSION}) did not change.
     */
    private static final int ARRAY_LAYOUT_VERSION = 2;
    // Header: MAGIC(4) + VERSION(4) + ManifestOffset(8) + ManifestLength(8) + FlatBufferOffset(8) = 32 bytes
    private static final long HEADER_SIZE = FILE_MAGIC.length + 4 + 8 + 8 + 8;

    // Threshold to decide whether to store array inline in FlatBuffer or append raw bytes
    private static final long APPEND_THRESHOLD_BYTES = 1 * 1024 * 1024; // Append arrays >= 1MB

    // Max size for a single shard file (including header, metadata, blobs, manifest)
    // Keep well below 2GB to avoid internal FlatBuffers Java reader int offset issues.
    private static final long MAX_SHARD_FILE_BYTES = (long) (1.0 * 1024.0 * 1024.0 * 1024.0); // 1 GiB limit per shard file

    // For writing/reading raw array chunks directly to file stream/channel
    private static final int RAW_IO_CHUNK_SIZE_BYTES = 8 * 1024 * 1024; // 8MB chunks

    // Parallel positional FileChannel.read (pread64) threshold & chunk size for large appended weight shards.
    // Parallelizes both NVMe queue depth and OS 4KB page-faulting on freshly allocated multi-GB weight buffers
    // while keeping all ND4J/CUDA allocation, association, and GPU sync strictly on the calling thread.
    static volatile long parallelPreadThresholdBytes = 16L * 1024 * 1024; // 16 MiB
    static volatile int parallelPreadChunkBytes = 16 * 1024 * 1024; // 16 MiB
    static volatile long parallelPreadDirectNioMaxBytes = Integer.MAX_VALUE; // Override in tests to exercise >2 GiB bounce path
    private static final int PARALLEL_PREAD_MAX_THREADS = 8;
    private static final AtomicInteger PREAD_THREAD_SEQ = new AtomicInteger(1);
    private static volatile ThreadPoolExecutor parallelPreadExecutor;

    private static int parallelPreadWorkerCount() {
        int cpus = Runtime.getRuntime().availableProcessors();
        if (cpus <= 1) {
            return 1;
        }
        return Math.min(PARALLEL_PREAD_MAX_THREADS, Math.max(2, cpus / 2));
    }

    private static ExecutorService getParallelPreadExecutor(int workers) {
        ThreadPoolExecutor exec = parallelPreadExecutor;
        if (exec != null && !exec.isShutdown()) {
            return exec;
        }
        synchronized (SameDiffSerializer.class) {
            exec = parallelPreadExecutor;
            if (exec == null || exec.isShutdown()) {
                ThreadPoolExecutor created = new ThreadPoolExecutor(
                        workers, workers, 5L, TimeUnit.SECONDS,
                        new LinkedBlockingQueue<>(),
                        r -> {
                            Thread t = new Thread(r, "samediff-sdnb-pread-" + PREAD_THREAD_SEQ.getAndIncrement());
                            t.setDaemon(true);
                            return t;
                        });
                created.allowCoreThreadTimeOut(true);
                parallelPreadExecutor = created;
                exec = created;
            }
            return exec;
        }
    }

    private static void preadFully(FileChannel channel, ByteBuffer dst, long filePos, String label) throws IOException {
        long pos = filePos;
        long startReadTime = System.currentTimeMillis();
        while (dst.hasRemaining()) {
            int n = channel.read(dst, pos);
            if (n == -1) {
                throw new EOFException("EOF encountered while reading data for '" + label + "' at file offset " + pos);
            }
            if (n == 0) {
                try {
                    Thread.sleep(1);
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    throw new IOException("Read interrupted for '" + label + "'", ie);
                }
            } else {
                pos += n;
            }
            if (System.currentTimeMillis() - startReadTime > 300000L) {
                throw new IOException("Read timeout (>5min) while reading data for '" + label + "' at file offset " + pos);
            }
        }
    }

    private static final long STREAM_EVICT_PRIMARY_MIN_BYTES = 256L * 1024L;
    private static final long STREAM_EVICT_BATCH_BYTES = 512L * 1024L * 1024L;

    private static boolean shouldEvictPrimaryDuringLoad() {
        if ("1".equals(System.getenv("ND4J_DSP_KEEP_WEIGHT_PRIMARY"))) {
            return false;
        }
        if (Nd4j.getEnvironment().isCPU()) {
            return false;
        }
        String backendName = Nd4j.getBackend() != null ? Nd4j.getBackend().getClass().getName().toLowerCase() : "";
        return backendName.contains("cuda") || backendName.contains("jcublas");
    }

    private static final class SyncEntry {
        final DataBuffer buffer;
        final long lengthBytes;
        final boolean evictable;

        SyncEntry(DataBuffer buffer, long lengthBytes, boolean evictable) {
            this.buffer = buffer;
            this.lengthBytes = lengthBytes;
            this.evictable = evictable;
        }
    }

    private static final class PendingAppendedEntry {
        final String name;
        final INDArray resultArr;
        final DataBuffer targetBuffer;
        final DataType dtype;
        final long lengthBytes;
        final boolean isString;
        final ByteOrder payloadByteOrder;
        final boolean evictable;

        PendingAppendedEntry(String name, INDArray resultArr, DataBuffer targetBuffer, DataType dtype,
                             long lengthBytes, boolean isString, ByteOrder payloadByteOrder, boolean evictable) {
            this.name = name;
            this.resultArr = resultArr;
            this.targetBuffer = targetBuffer;
            this.dtype = dtype;
            this.lengthBytes = lengthBytes;
            this.isString = isString;
            this.payloadByteOrder = payloadByteOrder;
            this.evictable = evictable;
        }
    }

    // Metadata keys
    public static final String META_ND4J_FORMAT_VERSION = "nd4j.format.version";
    public static final String META_ND4J_FORMAT_TYPE = "nd4j.format.type";
    public static final String META_FRAMEWORK_VERSION = "framework.version";
    public static final String META_CREATION_TIME = "creation.time";
    public static final String META_SHARD_INDEX = "shard.index";
    public static final String META_SHARD_TYPE = "shard.type";
    private static final String FORMAT_TYPE_APPENDED = "APPENDED_BLOB";

    /**
     * Version of the graph an existing file loads as. Caches that store a reloaded graph
     * (samediff-vlm's {@code .sdz} files) fold it into their fingerprint, so bump it whenever a
     * change alters what an existing file loads as.
     *
     * 2: a rank-0 empty array loads as an empty array instead of a 0.0 scalar, and
     *    onnx_multi_head_attention keeps its causal flag across a reload.
     *
     * A method, not a constant: javac inlines constants into callers, so a cache module built
     * against an older jar would keep the old version.
     */
    public static String loadSemanticsVersion() {
        return "sdz-load-2";
    }

    // Used by enrich metadata - prevent repeated reflection
    private static volatile String frameworkVersion = null;
    private static final Object fwVersionLock = new Object();


    // --- Public Save API ---

    /**
     * Saves the SameDiff model, automatically determining if sharding is needed.
     * Uses the "Metadata (FlatBuffers) + Appended Raw Data" format.
     * Recommended method for most users.
     */
    public static void save(@NonNull SameDiff sameDiff, @NonNull File baseFile, boolean saveUpdaterState, Map<String, String> metadata) throws IOException {
        saveAutoShard(sameDiff, baseFile, saveUpdaterState, metadata);
    }

    /**
     * Clone a {@link SameDiff} instance purely in memory using the same FlatBuffer metadata round-trip
     * as {@link #save}/{@link #load}, but without writing any temporary SDNB files or serializing weight
     * payloads. Every non-ARRAY variable's array is duplicated directly in memory into the cloned graph
     * before ops are reconstructed and configured.
     */
    public static SameDiff dupInMemory(@NonNull SameDiff sameDiff) throws IOException {
        Set<String> excludedArrays = new LinkedHashSet<>();
        for (SDVariable v : sameDiff.variables()) {
            if (v == null || v.name() == null) continue;
            VariableType vt = v.getVariableType();
            if (vt != VariableType.ARRAY && vt != VariableType.SEQUENCE) {
                excludedArrays.add(v.name());
            }
        }
        ByteBuffer metadataBuffer = serializeMetadataFlatBuffer(
                sameDiff,
                false,
                Collections.emptyMap(),
                excludedArrays,
                Collections.emptySet(),
                Collections.emptyMap(),
                Collections.emptyMap());
        // FlatBufferBuilder.dataBuffer() writes backwards from limit, so its valid payload begins at
        // position() rather than 0; slice() rebases position 0 onto the FlatBuffer root before
        // deserializeFromFlatBuffers() calls rewind().
        return deserializeFromFlatBuffers(metadataBuffer.slice(), false, Collections.emptyMap(), sameDiff);
    }

    /**
     * Saves the SameDiff model, automatically determining if sharding is needed based on variable sizes.
     * Calls either the standard single-file save or the multi-file saveSharded internally.
     */
    @SneakyThrows
    public static void saveAutoShard(@NonNull SameDiff sameDiff, @NonNull File baseFile,
                                     boolean saveUpdaterState, Map<String, String> metadata) {
        Preconditions.checkNotNull(sameDiff, "SameDiff instance cannot be null");
        Preconditions.checkNotNull(baseFile, "Base file path cannot be null.");

        long totalAppendableBytes = 0;
        int appendableCount = 0;
        List<SDVariable> appendableVars = new ArrayList<>();
        // ** This map will hold arrays IF saving as single file **
        Map<String, INDArray> arraysToAppendForSingleFile = new LinkedHashMap<>();

        // Iterate through variables to estimate size and identify arrays for potential appending
        for (SDVariable var : sameDiff.variables()) {
            // Include only VARIABLE and CONSTANT types with actual data
            if ((var.getVariableType() == VariableType.VARIABLE || var.getVariableType() == VariableType.CONSTANT)
                    && var.getArr() != null && !var.getArr().isEmpty()) { // Check non-null and non-empty
                INDArray arr = var.getArr();
                long sizeBytes = storedBytes(arr);
                if (sizeBytes < 0) sizeBytes = Long.MAX_VALUE; // Overflow safety

                if (sizeBytes >= APPEND_THRESHOLD_BYTES) {
                    try {
                        totalAppendableBytes = Math.addExact(totalAppendableBytes, sizeBytes);
                        appendableCount++;
                        appendableVars.add(var);
                        // ** If saving as single file, this array will be appended **
                        arraysToAppendForSingleFile.put(var.name(), arr);
                    } catch (ArithmeticException e) {
                        totalAppendableBytes = Long.MAX_VALUE; // Treat overflow as needing sharding
                        break; // No need to check further if total size overflows
                    }
                }
            }
        }
        log.info("Calculated total appendable data size for auto-sharding: {} bytes (~{} GB) from {} arrays.",
                totalAppendableBytes, String.format("%.2f", totalAppendableBytes / (1024.0 * 1024.0 * 1024.0)),
                appendableCount);

        // Estimate base metadata size + size needed for manifest entries if saved as single file
        long estimatedOverhead = calculateBaseMetadataSizeEstimate(sameDiff)
                + calculateManifestSizeEstimate(arraysToAppendForSingleFile.size());
        long estimatedTotalSizeSingleFile = -1;
        try {
            estimatedTotalSizeSingleFile = Math.addExact(totalAppendableBytes, estimatedOverhead);
        } catch (ArithmeticException e) {
            estimatedTotalSizeSingleFile = Long.MAX_VALUE; // Overflow means > limit
        }


        // Log any variables that individually exceed the shard limit — they will each
        // get their own shard. The raw array data is appended outside the FlatBuffer
        // metadata, so shards larger than MAX_SHARD_FILE_BYTES are safe to write/read.
        for (SDVariable var : appendableVars) {
            INDArray arr = var.getArr();
            long varSizeBytes = storedBytes(arr);
            if (varSizeBytes < 0) varSizeBytes = Long.MAX_VALUE;
            if (varSizeBytes > MAX_SHARD_FILE_BYTES) {
                log.info("Variable '{}' size ({} bytes, ~{} GB) exceeds shard limit — will be placed in its own shard.",
                        var.name(), varSizeBytes, String.format("%.2f", varSizeBytes / (1024.0 * 1024.0 * 1024.0)));
            }
        }

        // Decide sharding based on estimated total size vs. limit
        boolean requiresSharding = estimatedTotalSizeSingleFile > MAX_SHARD_FILE_BYTES;

        log.info("Auto-shard calculation: Estimated total size for single file: {} bytes (~{} GB). Shard limit: {} bytes. Requires sharding? {}",
                estimatedTotalSizeSingleFile >= 0 ? estimatedTotalSizeSingleFile : "Overflow",
                estimatedTotalSizeSingleFile >= 0
                        ? String.format("%.2f", estimatedTotalSizeSingleFile / (1024.0 * 1024.0 * 1024.0))
                        : "Infinity",
                MAX_SHARD_FILE_BYTES,
                requiresSharding);

        if (!requiresSharding) {
            log.info("Model size allows for single file save. Saving to: {}", baseFile.getAbsolutePath());
            // *** Call the modified saveInternal, passing the map of arrays to append ***
            saveInternal(sameDiff, baseFile, saveUpdaterState, metadata, arraysToAppendForSingleFile);
        } else {
            // Calculate estimated shard count just for logging info if needed
            long availablePayloadPerShard = Math.max(1, MAX_SHARD_FILE_BYTES - calculateBaseMetadataSizeEstimate(null) - calculateManifestSizeEstimate(50)); // Rough estimate
            int numVarShards = (totalAppendableBytes == Long.MAX_VALUE) ? Integer.MAX_VALUE / 2 : Math.max(1, (int) Math.ceil((double) totalAppendableBytes / availablePayloadPerShard));
            int totalEstimatedShards = 1 + numVarShards;

            log.info("Model size requires sharding. Saving with dynamically determined shards (estimated {}) using base name: {}", totalEstimatedShards, baseFile.getAbsolutePath());
            // Pass estimated count for logging, actual count determined inside saveSharded
            saveSharded(sameDiff, baseFile, saveUpdaterState, totalEstimatedShards, metadata);
        }
    }

    /**
     * Saves the SameDiff model across multiple files (shards) using the SDNB format per shard.
     * The number of shards is dynamically determined based on MAX_SHARD_FILE_BYTES.
     */
    @SneakyThrows
    public static void saveSharded(@NonNull SameDiff sameDiff, @NonNull File baseFile,
                                   boolean saveUpdaterState, int estimatedTotalShards,
                                   Map<String, String> metadata) throws IOException {
        Preconditions.checkNotNull(sameDiff, "SameDiff instance cannot be null");
        Preconditions.checkNotNull(baseFile, "Base file path cannot be null");
        Preconditions.checkArgument(estimatedTotalShards >= 1, "Estimated total shards must be at least 1"); // Although dynamic, estimate is useful

        File parentDir = baseFile.getParentFile();
        if (parentDir == null) parentDir = new File(".");
        parentDir = parentDir.getAbsoluteFile();
        if (!parentDir.exists() && !parentDir.mkdirs())
            throw new IOException("Could not create parent directories: " + parentDir.getAbsolutePath());
        Preconditions.checkState(parentDir.isDirectory(), "Parent path is not a directory: %s", parentDir.getAbsolutePath());
        String baseName = baseFile.getName();
        int dotIdx = baseName.lastIndexOf('.');
        if (dotIdx > 0) baseName = baseName.substring(0, dotIdx);

        Map<String, String> baseMetadata = enrichMetadata(metadata); // Assumed helper

        // --- Save Graph Shard (Shard 0) ---
        Map<String, String> shard0Metadata = new HashMap<>(baseMetadata);
        shard0Metadata.put(META_SHARD_INDEX, "0");
        shard0Metadata.put(META_SHARD_TYPE, "graph");
        SameDiff graphShard = createGraphShard(sameDiff); // Assumed helper
        String shard0NamePattern = String.format("%s.shard0-of-%s.sdnb", baseName, "N"); // Temp name
        File shard0File = new File(parentDir, shard0NamePattern);
        log.info("Saving graph structure shard to temporary name: {}", shard0File.getName());
        // Use saveInternal, which won't find large arrays in graphShard and thus won't append any blobs.
        saveInternal(graphShard, shard0File, false, shard0Metadata, null); // Assumed exists, passing null for external arrays
        log.info("Graph structure shard saved temporarily.");
        // --- End Graph Structure Shard ---


        // --- Distribute Variable Data based on SIZE across Variable Shards ---
        List<SDVariable> allVarsToDistribute = getVariablesWithDataSorted(sameDiff); // Gets vars WITH data from original SD
        List<File> variableShardFiles = new ArrayList<>(); // Track saved shard file objects

        if (!allVarsToDistribute.isEmpty()) {
            log.info("Saving variable data dynamically across shards based on file size limit ({} bytes)...", MAX_SHARD_FILE_BYTES);
            int currentShardIndex = 1; // Variable shards start from 1
            SameDiff currentVarShard = SameDiff.create(); // Initialize first shard SD object (stubs only)
            currentVarShard.setLogExecution(false);
            Map<String, INDArray> currentShardArraysToAppend = new LinkedHashMap<>(); // Map to hold ACTUAL arrays for this shard
            Map<String, GradientUpdater> currentShardUpdaterMap = new HashMap<>();
            long currentShardFileBytesEstimate = HEADER_SIZE + calculateBaseMetadataSizeEstimate(currentVarShard); // Assumed helper

            for (int varIdx = 0; varIdx < allVarsToDistribute.size(); varIdx++) {
                SDVariable var = allVarsToDistribute.get(varIdx); // Variable from original SameDiff
                INDArray arr = var.getArr(); // *** The ACTUAL array data ***
                if (arr == null) continue; // Should not happen due to getVariablesWithDataSorted filter

                long varSizeBytes = arr.isEmpty() ? 0 : storedBytes(arr);
                if (varSizeBytes < 0) varSizeBytes = Long.MAX_VALUE; // Overflow safety

                boolean appendData = varSizeBytes >= APPEND_THRESHOLD_BYTES;
                long varMetadataEstimate = calculateVariableMetadataSizeEstimate(var); // Assumed helper
                long estimatedContributionToFile; // Includes metadata + data (inline or appended)

                if (appendData) {
                    estimatedContributionToFile = varMetadataEstimate + varSizeBytes;
                } else {
                    // Small arrays will be added WITH data to currentVarShard later
                    estimatedContributionToFile = varMetadataEstimate + varSizeBytes + calculateInlineArrayOverheadEstimate(arr); // Assumed helper
                }
                if (estimatedContributionToFile < 0) estimatedContributionToFile = Long.MAX_VALUE; // Overflow safety


                // --- Check if adding this variable requires starting a new shard FIRST ---
                boolean startNewShard = false;
                if (!currentVarShard.getVariables().isEmpty()) { // Check only if current shard has variables assigned
                    // Estimate manifest size IF this var is large and appended
                    long nextManifestEstimate = calculateManifestSizeEstimate(currentShardArraysToAppend.size() + (appendData ? 1 : 0)); // Assumed helper
                    long projectedFileSize = -1;
                    try {
                        projectedFileSize = Math.addExact(currentShardFileBytesEstimate, estimatedContributionToFile);
                        projectedFileSize = Math.addExact(projectedFileSize, nextManifestEstimate);
                    } catch (ArithmeticException e) {
                        projectedFileSize = Long.MAX_VALUE;
                    }

                    if (projectedFileSize > MAX_SHARD_FILE_BYTES) {
                        log.info("Variable '{}' (idx {}) est. contribution {} would exceed limit for shard {}. Projected FILE size: {} > Limit: {}. Finalizing current shard first.",
                                var.name(), varIdx, estimatedContributionToFile, currentShardIndex, projectedFileSize, MAX_SHARD_FILE_BYTES);
                        startNewShard = true;
                    }
                }
                // If a single variable exceeds the shard limit, ensure it starts a new shard
                // so it is isolated. The raw data is appended outside the FlatBuffer so this is safe.
                if (!startNewShard && appendData && !currentVarShard.getVariables().isEmpty()) {
                    long baseOverhead = HEADER_SIZE + calculateBaseMetadataSizeEstimate(null) + calculateManifestSizeEstimate(1);
                    long singleVarShardSizeEst = -1;
                    try {
                        singleVarShardSizeEst = Math.addExact(baseOverhead, varMetadataEstimate);
                        singleVarShardSizeEst = Math.addExact(singleVarShardSizeEst, varSizeBytes);
                    } catch (ArithmeticException e) { singleVarShardSizeEst = Long.MAX_VALUE; }
                    if (singleVarShardSizeEst > MAX_SHARD_FILE_BYTES) {
                        log.info("Variable '{}' ({} bytes) exceeds shard limit — isolating into its own shard.", var.name(), varSizeBytes);
                        startNewShard = true;
                    }
                }
                // --- End Check ---

                // If starting a new shard, save the PREVIOUS one NOW
                if (startNewShard) {
                    log.info("Saving completed variable shard {} before starting new one.", currentShardIndex);
                    try {
                        // *** Pass the map of arrays to append for the shard being saved ***
                        saveVariableShardHelper(currentVarShard, currentShardArraysToAppend, // Assumed helper exists
                                currentShardUpdaterMap, baseName, currentShardIndex,
                                baseMetadata, parentDir, variableShardFiles, saveUpdaterState);
                        log.info(">>> Successfully saved variable shard {} <<<", currentShardIndex);
                    } catch (Exception e) {
                        log.error(">>> FAILED to save variable shard {} within loop <<<", currentShardIndex, e);
                        throw new IOException("Failed saving intermediate shard " + currentShardIndex, e);
                    }

                    // Reset for the NEW shard
                    currentShardIndex++;
                    currentVarShard = SameDiff.create(); // New empty shard (stubs only)
                    currentVarShard.setLogExecution(false);
                    currentShardArraysToAppend = new LinkedHashMap<>(); // New empty map for arrays
                    currentShardUpdaterMap = new HashMap<>();
                    currentShardFileBytesEstimate = HEADER_SIZE + calculateBaseMetadataSizeEstimate(currentVarShard); // Reset estimate
                    log.info("Initialized new variable shard {}", currentShardIndex);
                }
                // --- End Check and Save ---

                // --- Add variable definition (stub) to the current shard's SameDiff ---
                log.info("Adding variable definition '{}' ({} bytes, append={}) to shard {}", var.name(), varSizeBytes, appendData, currentShardIndex);
                // Determine dataType, falling back to the array's dataType if variable's dataType is UNKNOWN
                // (SDVariable constructor throws exception for UNKNOWN dataType on non-PLACEHOLDER types)
                DataType stubDataType = var.dataType();
                if (stubDataType == null || stubDataType == DataType.UNKNOWN) {
                    stubDataType = arr.dataType();
                    log.info("Variable '{}' has UNKNOWN dataType, using array's dataType: {}", var.name(), stubDataType);
                }
                // Create stub without array data in currentVarShard
                SDVariable stub = new SDVariable(var.name(), var.getVariableType(), currentVarShard, var.getShape(), stubDataType);
                currentVarShard.addVariable(stub);
                // Copy structural metadata (control deps etc.) from original Variable metadata to the stub's metadata
                Variable oMeta = sameDiff.getVariables().get(var.name());
                Variable sMeta = currentVarShard.getVariables().get(var.name());
                if (oMeta != null && sMeta != null) {
                    sMeta.setControlDeps(copyList(oMeta.getControlDeps())); // Assumed helper
                    sMeta.setControlDepsForOp(copyList(oMeta.getControlDepsForOp())); // Assumed helper
                    sMeta.setControlDepsForVar(copyList(oMeta.getControlDepsForVar())); // Assumed helper
                }

                // --- Handle array data ---
                if (!appendData) {
                    // Add small data inline TO THE SHARD'S SAMEDIFF OBJECT
                    // Use associateArrayWithVariable to add the array to the existing stub
                    // (calling constant() or var() would either return early without adding
                    // the array, or throw an exception because the variable already exists)
                    currentVarShard.associateArrayWithVariable(arr.dup(), stub);
                } else {
                    // Store the ACTUAL array data in the map for this shard
                    currentShardArraysToAppend.put(var.name(), arr);
                }

                // Collect updater state if requested
                if (var.getVariableType() == VariableType.VARIABLE && saveUpdaterState &&
                        sameDiff.getUpdaterMap() != null && sameDiff.getUpdaterMap().containsKey(var.name())) {
                    currentShardUpdaterMap.put(var.name(), sameDiff.getUpdaterMap().get(var.name()));
                }

                // Accumulate ESTIMATED FILE size
                try {
                    currentShardFileBytesEstimate = Math.addExact(currentShardFileBytesEstimate, estimatedContributionToFile);
                } catch (ArithmeticException e) {
                    currentShardFileBytesEstimate = Long.MAX_VALUE;
                    log.warn("Estimated file size for shard {} overflowed long.", currentShardIndex);
                }
                // --- End Adding Variable ---

            } // End loop over variables

            // Save the final (last accumulated) shard if it contains variables or arrays to append
            if (currentVarShard != null && (!currentVarShard.getVariables().isEmpty() || !currentShardArraysToAppend.isEmpty())) {
                log.info("Saving final accumulated variable shard {}", currentShardIndex);
                try {
                    // *** Pass the final map of arrays ***
                    saveVariableShardHelper(currentVarShard, currentShardArraysToAppend, // Assumed helper exists
                            currentShardUpdaterMap, baseName, currentShardIndex,
                            baseMetadata, parentDir, variableShardFiles, saveUpdaterState);
                    log.info(">>> Successfully saved FINAL variable shard {} <<<", currentShardIndex);
                } catch (Exception e) {
                    log.error(">>> FAILED to save FINAL variable shard {} <<<", currentShardIndex, e);
                    throw new IOException("Failed saving final shard " + currentShardIndex, e);
                }
            } else {
                log.info("Final variable shard {} was empty, not saving.", currentShardIndex);
            }
            // --- End Variable Data Distribution ---

        } else {
            log.warn("No variables with arrays found to distribute; no variable shards were created.");
        }

        // --- Finalize: Rename files ---
        int finalTotalShards = variableShardFiles.size() + 1; // Graph shard + variable shards
        log.info("Renaming shard files to reflect final count of {}.", finalTotalShards);
        renameShardFiles(baseName, parentDir, shard0File, variableShardFiles, finalTotalShards); // Assumed helper exists
        log.info("Finished saving dynamically sharded model based on size.");
    }


    /**
     * Estimates the size of the manifest map when serialized using Java Object Serialization.
     * This provides a rough estimate used for projecting shard file size during dynamic sharding,
     * helping to decide when a shard is nearing its maximum size limit *before* adding the
     * potentially large manifest itself.
     *
     * @param numEntries The number of entries (large appended arrays) expected in the manifest for the current shard.
     * @return An estimated size in bytes for the serialized manifest.
     */
    private static long calculateManifestSizeEstimate(int numEntries) {
        // Estimate based on typical Java Serialization overhead. This doesn't need to be exact,
        // just good enough to prevent the final file size from grossly exceeding the limit
        // due to an unexpectedly large manifest.

        // Base overhead for stream headers, map object class descriptor, etc.
        long baseOverhead = 2048; // Conservative guess: 2KB fixed overhead

        // Average overhead per entry:
        // - String key object + chars (assume avg 40 chars * 2 bytes/char + obj overhead = ~128 bytes?)
        // - Pair object overhead (~32 bytes?)
        // - 2x Long objects (in Pair) (2 * 8 bytes data + 2* obj overhead = ~48 bytes?)
        // - Map entry object overhead (~32 bytes?)
        // Total per entry estimate is roughly 128 + 32 + 48 + 32 = ~240 bytes.
        // Let's use a slightly rounded-up 256 bytes per entry for buffer.
        long bytesPerEntry = 256;

        long estimatedSize = -1;
        try {
            // Use multiplyExact and addExact to catch potential overflow with huge numEntries
            long entryTotal = Math.multiplyExact((long) numEntries, bytesPerEntry);
            estimatedSize = Math.addExact(baseOverhead, entryTotal);
        } catch (ArithmeticException e) {
            log.warn("Overflow calculating estimated manifest size for {} entries. Returning Long.MAX_VALUE.", numEntries);
            return Long.MAX_VALUE; // Return max value if estimate calculation overflows
        }

        return estimatedSize;
    }

    /**
     * Load a SameDiff instance, automatically detecting if it's sharded or single-file
     * based on the presence of shard files or the file header.
     *
     * @param modelFile        Path to the base model file (e.g., "model.sdnb" if single file,
     *                         or the base name like "model.bin" used for sharding which expects
     *                         "model.bin.shard0-of-N.sdnb" etc. in the same directory).
     * @param loadUpdaterState If true, attempt to load updater state.
     * @return The loaded SameDiff instance.
     * @throws IOException If loading fails or the format is inconsistent.
     */
    public static SameDiff load(@NonNull File modelFile, boolean loadUpdaterState) throws IOException {
        Preconditions.checkNotNull(modelFile, "Model file path cannot be null.");
        File parentDir = modelFile.getParentFile();
        if (parentDir == null) parentDir = new File(".");
        parentDir = parentDir.getAbsoluteFile();
        String baseName = modelFile.getName();
        int dotIdx = baseName.lastIndexOf('.');
        if (dotIdx > 0) baseName = baseName.substring(0, dotIdx);

        final String filePrefix = baseName + ".shard";
        File[] matchingFiles = parentDir.listFiles((dir, name) -> name.startsWith(filePrefix) && name.endsWith(".sdnb")); // Look for .sdnb

        if (matchingFiles != null && matchingFiles.length > 0) {
            // Shard files exist, delegate to loadSharded
            log.info("Shard files detected for base name '{}'. Attempting sharded load.", baseName);
            return loadSharded(modelFile, loadUpdaterState);
        } else {
            // No shard files found, attempt to load the provided file as a single-file model
            log.info("No shard files detected. Attempting to load '{}' as a single-file SDNB model.", modelFile.getAbsolutePath());
            if (!modelFile.exists()) {
                throw new FileNotFoundException("Model file does not exist: " + modelFile.getAbsolutePath());
            }
            if (!isValidSdnbFile(modelFile)) { // Check if it has the correct magic number/header
                throw new IOException("File format not recognized as SDNB (magic number mismatch or too small): " + modelFile.getAbsolutePath());
            }
            // Loading a single file means creating a new SameDiff instance.
            return loadInternal(modelFile, loadUpdaterState,null);
        }
    }

    /**
     * Loads a SameDiff model with intelligent background transfer monitoring.
     * This overload uses ModelLoadingContext for optimized model loading:
     * <ul>
     *   <li>Pre-analyzes model size from manifest</li>
     *   <li>Selects optimal target device (GPU/CPU) based on available memory</li>
     *   <li>Schedules background async transfers for better performance</li>
     *   <li>Logs transfer metrics and statistics</li>
     * </ul>
     *
     * @param modelFile        Path to the base model file.
     * @param loadUpdaterState If true, attempt to load updater state.
     * @param context          The ModelLoadingContext for optimized loading and transfer monitoring.
     * @return The loaded SameDiff instance.
     * @throws IOException If loading fails or the format is inconsistent.
     */
    public static SameDiff load(@NonNull File modelFile, boolean loadUpdaterState, @NonNull ModelLoadingContext context) throws IOException {
        Preconditions.checkNotNull(modelFile, "Model file path cannot be null.");
        Preconditions.checkNotNull(context, "ModelLoadingContext cannot be null.");

        log.info("Loading model with intelligent context: target={}, sizeInfo={}",
                context.getTargetDevice().getDeviceId(),
                context.getSizeInfo().toSummaryString());

        File parentDir = modelFile.getParentFile();
        if (parentDir == null) parentDir = new File(".");
        parentDir = parentDir.getAbsoluteFile();
        String baseName = modelFile.getName();
        int dotIdx = baseName.lastIndexOf('.');
        if (dotIdx > 0) baseName = baseName.substring(0, dotIdx);

        final String filePrefix = baseName + ".shard";
        File[] matchingFiles = parentDir.listFiles((dir, name) -> name.startsWith(filePrefix) && name.endsWith(".sdnb"));

        if (matchingFiles != null && matchingFiles.length > 0) {
            log.info("Shard files detected for base name '{}'. Attempting sharded load with context.", baseName);
            return loadShardedWithContext(modelFile, loadUpdaterState, context);
        } else {
            log.info("No shard files detected. Attempting to load '{}' as a single-file SDNB model with context.", modelFile.getAbsolutePath());
            if (!modelFile.exists()) {
                throw new FileNotFoundException("Model file does not exist: " + modelFile.getAbsolutePath());
            }
            if (!isValidSdnbFile(modelFile)) {
                throw new IOException("File format not recognized as SDNB: " + modelFile.getAbsolutePath());
            }
            return loadInternalWithContext(modelFile, loadUpdaterState, null, context);
        }
    }

    /**
     * Loads a sharded SameDiff model with intelligent context.
     */
    private static SameDiff loadShardedWithContext(@NonNull File baseFile, boolean loadUpdaterState, @NonNull ModelLoadingContext context) throws IOException {
        Preconditions.checkNotNull(baseFile, "Base file path cannot be null.");
        File parentDir = baseFile.getParentFile();
        if (parentDir == null) parentDir = new File(".");
        parentDir = parentDir.getAbsoluteFile();

        String baseName = baseFile.getName();
        int dotIdx = baseName.lastIndexOf('.');
        if (dotIdx > 0) baseName = baseName.substring(0, dotIdx);

        int numShards = detectShardCount(parentDir, baseName);
        log.info("Loading {} shards with context for base model '{}'", numShards, baseName);

        SameDiff mainSD = null;
        for (int i = 0; i < numShards; i++) {
            String shardFileName = String.format("%s.shard%d-of-%d.sdnb", baseName, i, numShards);
            File shardFile = new File(parentDir, shardFileName);
            log.info("Loading shard {}: {}", i, shardFile.getName());

            if (!shardFile.exists() || !isValidSdnbFile(shardFile)) {
                throw new IOException("Shard file missing or invalid: " + shardFile.getAbsolutePath());
            }

            if (i == 0) {
                mainSD = loadInternalWithContext(shardFile, loadUpdaterState, null, context);
            } else {
                loadInternalWithContext(shardFile, loadUpdaterState, mainSD, context);
            }
        }

        if (mainSD == null) {
            throw new IOException("Failed to load any shards from " + baseFile.getAbsolutePath());
        }

        // Wait for all background transfers to complete
        context.awaitTransfers();

        return mainSD;
    }

    /**
     * Internal loading with context for scheduling background transfers.
     */
    private static SameDiff loadInternalWithContext(File file, boolean loadUpdaterState, SameDiff existingSD, ModelLoadingContext context) throws IOException {
        // Use the standard loadInternal - the context is threaded through to array loading
        // via a thread-local or passed through the callback mechanism
        SameDiff result = loadInternal(file, loadUpdaterState, existingSD);

        // After loading, schedule transfers for all arrays in the result
        if (result != null && context != null) {
            for (SDVariable var : result.variables()) {
                if (var.getArr() != null) {
                    context.onArrayLoaded(var.getArr());
                    context.scheduleTransfer(var.getArr());
                }
            }
        }

        return result;
    }

    /**
     * Loads a sharded SameDiff model saved using the SDNB format per shard.
     */
    /**
     * Loads a sharded SameDiff model saved using the SDNB format per shard.
     * Corrected to properly merge data from variable shards into the main instance.
     */
    public static SameDiff loadSharded(@NonNull File baseFile, boolean loadUpdaterState) throws IOException {
        Preconditions.checkNotNull(baseFile, "Base file path cannot be null.");
        File parentDir = baseFile.getParentFile();
        if (parentDir == null) parentDir = new File(".");
        parentDir = parentDir.getAbsoluteFile();
        Preconditions.checkState(parentDir.isDirectory(), "Parent path is not a directory: %s", parentDir.getAbsolutePath());
        log.info("Searching for shard files in directory: {}", parentDir.getAbsolutePath());
        String baseName = baseFile.getName();
        int dotIdx = baseName.lastIndexOf('.');
        if (dotIdx > 0) baseName = baseName.substring(0, dotIdx);

        int numShards = detectShardCount(parentDir, baseName); // Use helper
        log.info("Detected {} total shards for base model '{}'", numShards, baseName);

        // --- Load Shard 0 (Graph Structure) ---
        String shard0Name = String.format("%s.shard0-of-%d.sdnb", baseName, numShards);
        File shard0File = new File(parentDir, shard0Name);
        Preconditions.checkState(shard0File.exists(), "Required graph shard file does not exist: %s", shard0File.getAbsolutePath());
        if (!shard0File.isFile() || shard0File.length() <= HEADER_SIZE || !shard0File.canRead()) { // Check header size too
            throw new IOException("Graph shard file is empty, not readable, or too small: " + shard0File.getAbsolutePath());
        }
        log.info("Loading graph structure from shard 0: {}", shard0File.getName());
        SameDiff result = null;
        try {
            // *** Load shard 0 by passing null for existingSD ***
            result = loadInternal(shard0File, false, null); // Creates the base SameDiff instance
            if (result == null) {
                throw new IOException("Loading graph shard 0 returned a null SameDiff instance.");
            }
        } catch (Exception e) {
            log.error("Failed to load graph shard file: {}", shard0File.getAbsolutePath(), e);
            throw new IOException("Failed to load graph shard from " + shard0File.getAbsolutePath(), e);
        }

        // --- Load Variable Shards (Shards 1 to N-1) ---
        for (int shardIdx = 1; shardIdx < numShards; shardIdx++) {
            String shardName = String.format("%s.shard%d-of-%d.sdnb", baseName, shardIdx, numShards);
            File shardFile = new File(parentDir, shardName);
            if (!shardFile.exists() || !shardFile.isFile() || shardFile.length() <= HEADER_SIZE || !shardFile.canRead()) { // Check header size
                log.warn("Variable shard file {} is missing, empty, too small, or not readable. Skipping.", shardFile.getName());
                continue;
            }
            log.info("Loading and merging data from variable shard {} (file: {})", shardIdx, shardFile.getName());
            try {
                // The returned value is the same 'result' instance, potentially modified.
                loadInternal(shardFile, loadUpdaterState, result);
            } catch (Exception e) {
                log.error("Failed to load or merge variable shard {}: {}", shardIdx, shardFile.getAbsolutePath(), e);
                // Consider if failure here should be fatal or allow partial loads
                throw new IOException("Failed to load or merge variable shard " + shardIdx + " from " + shardFile.getAbsolutePath(), e); // Fail hard for consistency
            }
        }

        log.info("Finished loading sharded model from base path: {}", baseFile.getPath());
        for(String varName : result.variableNames()) {
            if(result.getVariable(varName).getVariableType() == VariableType.VARIABLE && result.getVariable(varName).getArr() == null){
                log.warn("Variable '{}' still has null array after loading all shards.", varName);
            }
        }
        return result;
    }


    /**
     * Internal save method for the SDNB format (Metadata FB + Appended Blobs).
     * Can save a graph shard (no appended data expected) or a variable shard.
     * For variable shards, it serializes metadata based on the stub `sameDiff` object
     * but appends raw data from the `externalArraysToAppend` map.
     *
     * @param sameDiff             The SameDiff instance containing metadata (stubs, ops, small arrays).
     * @param file                 The file to save to.
     * @param saveUpdaterState     Whether to include updater state in the metadata FlatBuffer.
     * @param metadata             File metadata.
     * @param externalArraysToAppend Map of {VarName -> INDArray} for large arrays whose raw data
     * should be appended. If null or empty, no data is appended
     * (used for graph shard or shards with only small arrays).
     * These arrays are NOT expected to be attached to the `sameDiff` object itself.
     * @throws IOException If any file I/O or serialization error occurs.
     */
    private static void saveInternal(
            @NonNull SameDiff sameDiff, @NonNull File file,
            boolean saveUpdaterState, Map<String, String> metadata,
            Map<String, INDArray> externalArraysToAppend
    ) throws IOException {

        Map<String, Pair<Long, Long>> largeArrayManifest = new LinkedHashMap<>();
        Set<String> largeArrayNamesForMetadata = new HashSet<>();
        Set<String> smallInlineArrayNamesForMetadata = new HashSet<>();

        // 1. Identify arrays for metadata serialization
        for (SDVariable var : getVariablesWithDataSorted(sameDiff)) {
            INDArray arr = var.getArr();
            if (arr == null) continue;
            long sizeBytes = arr.isEmpty() ? 0 : storedBytes(arr);
            if (sizeBytes < 0) sizeBytes = Long.MAX_VALUE;

            //  Always add variable to one of the metadata sets
            if (externalArraysToAppend != null && externalArraysToAppend.containsKey(var.name())) {
                largeArrayNamesForMetadata.add(var.name());
            } else if (sizeBytes >= APPEND_THRESHOLD_BYTES) {
                largeArrayNamesForMetadata.add(var.name());
            } else if (sizeBytes > 0) {
                smallInlineArrayNamesForMetadata.add(var.name());
            } else {
                // Empty arrays - still need metadata
                smallInlineArrayNamesForMetadata.add(var.name());
            }
        }

        if (externalArraysToAppend != null) {
            for (String externalVarName : externalArraysToAppend.keySet()) {
                if (!largeArrayNamesForMetadata.contains(externalVarName)) {
                    // This variable is ONLY in external arrays, not in sameDiff.variables()
                    largeArrayNamesForMetadata.add(externalVarName);
                    log.info("Added external-only variable '{}' to large array metadata", externalVarName);
                }
            }
        }

        log.info("File {}: Metadata serialization: {} large names (expect appended), {} small names (expect inline).",
                file.getName(), largeArrayNamesForMetadata.size(), smallInlineArrayNamesForMetadata.size());

        // Pre-compute relative offsets for appended arrays. These are relative to the
        // start of the data section (after header + metadata). C++ reader computes
        // absolute offset as: HEADER_SIZE + metadataLength + relativeOffset.
        // The order must match the iteration order used during the actual append phase.
        Map<String, Pair<Long, Long>> appendedDataOffsets = new LinkedHashMap<>();
        if (externalArraysToAppend != null && !externalArraysToAppend.isEmpty()) {
            long relativeOffset = 0;
            for (Map.Entry<String, INDArray> entry : externalArraysToAppend.entrySet()) {
                INDArray arr = entry.getValue();
                long lengthBytes = 0;
                if (arr != null && !arr.isEmpty()) {
                    lengthBytes = StringStorage.isStringType(arr.dataType())
                            ? storedBytes(arr) : arr.length() * arr.data().getElementSize();
                }
                appendedDataOffsets.put(entry.getKey(), Pair.of(relativeOffset, lengthBytes));
                relativeOffset += lengthBytes;
            }
        }

        // 2. Serialize Metadata FlatBuffer
        ByteBuffer metadataBuffer = serializeMetadataFlatBuffer(sameDiff, saveUpdaterState, metadata,
                largeArrayNamesForMetadata, smallInlineArrayNamesForMetadata, appendedDataOffsets,
                externalArraysToAppend == null ? Collections.emptyMap() : externalArraysToAppend);
        int metadataLength = metadataBuffer.remaining();
        if (metadataLength <= 0 && (sameDiff.variables().size() > 0 || sameDiff.getOps().size() > 0)) {
            log.warn("Serialization produced empty metadata buffer for non-empty SameDiff instance {}. File may be invalid.", file.getName());
        }

        // 3. Write File using RandomAccessFile
        long manifestOffset = -1;
        long manifestLength = -1;
        try (RandomAccessFile raf = new RandomAccessFile(file, "rw")) {
            raf.setLength(0);

            // Write Header
            raf.write(FILE_MAGIC);
            raf.writeInt(FILE_VERSION);
            long manifestOffsetPos = raf.getFilePointer();
            raf.writeLong(-1L);
            long manifestLengthPos = raf.getFilePointer();
            raf.writeLong(-1L);
            long metadataOffset = raf.getFilePointer() + 8;
            raf.writeLong(metadataOffset);
            long posAfterHeader = raf.getFilePointer();
            log.info("Header written. Pos after header: {}, Calculated metadataOffset: {}", posAfterHeader, metadataOffset);
            Preconditions.checkState(posAfterHeader == HEADER_SIZE, "Header write size error");
            Preconditions.checkState(posAfterHeader == metadataOffset, "Header write position error. Pos=" + posAfterHeader + ", Expected metadataOffset=" + metadataOffset);

            // Write FlatBuffer Metadata
            log.info("Writing FlatBuffer metadata. Expected start offset: {}, Expected length: {}", metadataOffset, metadataLength);
            long bytesActuallyWritten = 0;
            if (metadataLength > 0) {
                log.info("Attempting to write {} bytes of metadata.", metadataLength);
                byte[] metadataBytes = new byte[metadataLength];

                log.info("Metadata Buffer BEFORE get: pos={}, limit={}, remaining={}",
                        metadataBuffer.position(), metadataBuffer.limit(), metadataBuffer.remaining());
                int initialPosition = metadataBuffer.position();

                try {
                    metadataBuffer.get(metadataBytes);
                } catch (Exception e) {
                    log.error("Error during metadataBuffer.get(metadataBytes)!", e);
                    throw new IOException("Failed to read bytes from FlatBuffer ByteBuffer", e);
                }

                int finalPosition = metadataBuffer.position();
                int bytesReadFromBuffer = finalPosition - initialPosition;
                log.info("Metadata Buffer AFTER get: pos={}, limit={}, remaining={}, Bytes Read={}",
                        finalPosition, metadataBuffer.limit(), metadataBuffer.remaining(), bytesReadFromBuffer);

                if (bytesReadFromBuffer != metadataLength) {
                    log.error("ByteBuffer.get() did not read expected number of bytes! Expected {}, Read {}",
                            metadataLength, bytesReadFromBuffer);
                    throw new IOException("Failed to read the expected number of bytes ("+ metadataLength +") from the FlatBuffer ByteBuffer, only read " + bytesReadFromBuffer);
                }

                boolean hasData = false;
                int checkLen = Math.min(16, metadataBytes.length);
                for(int i = 0; i < checkLen; i++) {
                    if (metadataBytes[i] != 0) {
                        hasData = true;
                        break;
                    }
                }
                log.info("First {} bytes of metadataBytes have non-zero data? {}", checkLen, hasData);

                try {
                    raf.write(metadataBytes);
                } catch (IOException e) {
                    log.error("IOException during raf.write(metadataBytes)!", e);
                    throw e;
                }

                long currentPosAfterWrite = raf.getFilePointer();
                bytesActuallyWritten = currentPosAfterWrite - metadataOffset;
                log.info("raf.write(metadataBytes) executed. Bytes reportedly written in this step: {}. New position: {}",
                        bytesActuallyWritten, currentPosAfterWrite);

                if (bytesActuallyWritten != metadataLength) {
                    log.error("RAF write mismatch! Expected to write {}, raf reports {} written in metadata block.", metadataLength, bytesActuallyWritten);
                    throw new IOException("RAF failed to write the expected number of metadata bytes. Expected=" + metadataLength + ", Written=" + bytesActuallyWritten);
                }

            } else {
                log.warn("Metadata buffer length is zero for {}. FlatBuffer section will be empty.", file.getName());
                bytesActuallyWritten = 0;
            }
            long metadataEndOffset = raf.getFilePointer();
            log.info("FlatBuffer metadata written block finished. File position now: {}", metadataEndOffset);

            log.info("CHECKSTATE: metadataEndOffset={}, metadataOffset={}, metadataLength={}",
                    metadataEndOffset, metadataOffset, metadataLength);
            Preconditions.checkState(metadataEndOffset == metadataOffset + metadataLength,
                    "Metadata write position error. Check failed: " + metadataEndOffset + " == " + metadataOffset + " + " + metadataLength +
                            " (Position after metadata write block: " + metadataEndOffset + ", Bytes reportedly written: " + bytesActuallyWritten + ")");

            // Write Raw Data Blobs & Update Manifest
            long currentWriteOffset = metadataEndOffset;
            FileChannel channel = raf.getChannel();

            if (externalArraysToAppend != null && !externalArraysToAppend.isEmpty()) {
                log.info("Appending raw data for {} large arrays (provided externally) to file {}...", externalArraysToAppend.size(), file.getName());

                for (Map.Entry<String, INDArray> entry : externalArraysToAppend.entrySet()) {
                    String name = entry.getKey();
                    INDArray arr = entry.getValue();

                    if (arr == null || arr.isEmpty()) {
                        log.warn("Skipping append for variable '{}': Provided array is null or empty.", name);
                        largeArrayManifest.put(name, Pair.of(currentWriteOffset, 0L));
                        continue;
                    }

                    // The payload is the array's elements in dense 'c' order (ARRAY_LAYOUT_VERSION).
                    arr = cOrderedDense(arr);

                    // Sync device → host before reading the host buffer for serialization.
                    // On CUDA, ops like muli() leave results on the GPU (device-authoritative).
                    // Without this sync, buffer.asNio() reads stale host zeros.
                    Nd4j.getAffinityManager().ensureLocation(arr, AffinityManager.Location.HOST);

                    if (StringStorage.isStringType(arr.dataType())) {
                        // String storage is variable-length: write the whole offset header plus payload.
                        byte[] storage = stringStorageBytes(arr);
                        largeArrayManifest.put(name, Pair.of(currentWriteOffset, (long) storage.length));
                        writeFully(channel, ByteBuffer.wrap(storage), currentWriteOffset, "string storage for " + name);
                        currentWriteOffset += storage.length;
                        raf.seek(currentWriteOffset);
                        continue;
                    }

                    DataBuffer buffer = arr.data();
                    long lengthBytes = arr.length() * buffer.getElementSize();
                    if (lengthBytes <= 0) {
                        log.error("Calculated invalid length ({}) for variable '{}'. Skipping append.", lengthBytes, name);
                        largeArrayManifest.put(name, Pair.of(currentWriteOffset, 0L));
                        continue;
                    }

                    largeArrayManifest.put(name, Pair.of(currentWriteOffset, lengthBytes));
                    log.debug("SAVE [{}]: Appending {} bytes. File Offset={}, Order={}, DType={}",
                            name, lengthBytes, currentWriteOffset, arr.ordering(), arr.dataType());

                    long arrOffsetBytes = arr.offset() * buffer.getElementSize();
                    boolean usedDirectNio = false;

                    if (arrOffsetBytes >= 0 && arrOffsetBytes <= Integer.MAX_VALUE &&
                            lengthBytes >= 0 && lengthBytes <= Integer.MAX_VALUE &&
                            (arrOffsetBytes + lengthBytes) >= 0 && (arrOffsetBytes + lengthBytes) <= Integer.MAX_VALUE) {
                        ByteBuffer dataNio = buffer.asNio();
                        if (dataNio != null) {
                            dataNio.order(ByteOrder.nativeOrder());
                            log.debug("SAVE [{}]: Attempting Direct NIO write path.", name);
                            try {
                                dataNio.position((int) arrOffsetBytes);
                                dataNio.limit((int) (arrOffsetBytes + lengthBytes));
                                writeFully(channel, dataNio, currentWriteOffset, "raw array data for " + name);
                                currentWriteOffset += lengthBytes;
                                raf.seek(currentWriteOffset);
                                usedDirectNio = true;
                                log.debug("SAVE [{}]: Successfully used Direct NIO write path ({} bytes).", name, lengthBytes);
                            } catch (IOException e) {
                                log.warn("SAVE [{}]: Direct NIO write failed, attempting fallback. Error: {}", name, e.getMessage());
                                raf.seek(currentWriteOffset);
                                usedDirectNio = false;
                            } catch (Exception e) {
                                log.warn("SAVE [{}]: Unexpected error during Direct NIO write, attempting fallback.", name, e);
                                raf.seek(currentWriteOffset);
                                usedDirectNio = false;
                            }
                        } else {
                            log.warn("SAVE [{}]: Direct NIO buffer not available (buffer.asNio() returned null). Using fallback.", name);
                        }
                    } else {
                        log.info("SAVE [{}]: Variable offset/length (BufferOffset={}, Length={}) exceeds Integer.MAX_VALUE; using chunked native-pointer write.", name, arrOffsetBytes, lengthBytes);
                    }

                    if (!usedDirectNio) {
                        long bytesWritten = 0;
                        // Fast contiguous native-pointer chunked path: supports >2 GiB tensors (e.g. 11.5 GiB
                        // packed Qwen4 PLE) with 64-bit pointer offsets, zero reshape(length) 9B-dim limit hits,
                        // and zero per-chunk NDArray dup allocations. Note: BaseNDArray.elementWiseStride()
                        // returns 0 unconditionally, so contiguity is checked via Shape.hasDefaultStridesForShape.
                        Pointer rawPtr = (!arr.isView() && arr.ordering() == 'c' && Shape.hasDefaultStridesForShape(arr))
                                ? buffer.pointer() : null;
                        if (rawPtr != null && rawPtr.address() != 0L) {
                            Nd4j.getAffinityManager().ensureLocation(arr, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
                            rawPtr = buffer.pointer();
                            int bounceBytes = (int) Math.min(64L * 1024L * 1024L, lengthBytes);
                            ByteBuffer bounce = ByteBuffer.allocateDirect(bounceBytes);
                            BytePointer dstPtr = new BytePointer(bounce);
                            BytePointer srcPtr = new BytePointer(rawPtr);
                            while (bytesWritten < lengthBytes) {
                                int cLen = (int) Math.min(bounceBytes, lengthBytes - bytesWritten);
                                srcPtr.position(arrOffsetBytes + bytesWritten);
                                Pointer.memcpy(dstPtr, srcPtr, cLen);
                                bounce.position(0);
                                bounce.limit(cLen);
                                writeFully(channel, bounce, currentWriteOffset + bytesWritten, "raw array pointer chunk for " + name);
                                bytesWritten += cLen;
                            }
                            if (bytesWritten != lengthBytes) {
                                throw new IOException("Pointer chunked write incomplete for " + name + ". Expected: " + lengthBytes + ", Written: " + bytesWritten);
                            }
                            currentWriteOffset += lengthBytes;
                            raf.seek(currentWriteOffset);
                            log.debug("SAVE [{}]: Contiguous native-pointer chunked write completed ({} bytes).", name, bytesWritten);
                        } else {
                        log.warn("SAVE [{}]: Using chunked fallback write path. Attempting NIO write per chunk with NATIVE ORDER.", name);
                        long sourceElementOffset = arr.offset();
                        long totalElementsInArray = arr.length();
                        long fallbackWriteStartTime = System.currentTimeMillis();

                        while (bytesWritten < lengthBytes) {
                            long elementsProcessed = bytesWritten / buffer.getElementSize();
                            long elementsRemaining = totalElementsInArray - elementsProcessed;
                            if (elementsRemaining <= 0 && bytesWritten < lengthBytes) {
                                throw new IOException("Inconsistency during fallback write for " + name);
                            }
                            int elementsInChunk = (int) Math.min(RAW_IO_CHUNK_SIZE_BYTES / buffer.getElementSize(), elementsRemaining);
                            if (elementsInChunk <= 0 && elementsRemaining > 0) {
                                elementsInChunk = 1;
                            } else if (elementsInChunk <= 0) {
                                throw new IOException("Inconsistency: elementsRemaining is zero but loop continued for " + name);
                            }
                            long currentGetElementOffset = sourceElementOffset + elementsProcessed;

                            INDArray chunkDup = null;
                            try {
                                INDArray chunkView = arr.reshape(arr.length()).get(NDArrayIndex.interval(currentGetElementOffset, currentGetElementOffset + elementsInChunk));
                                chunkDup = chunkView.dup(arr.ordering());
                                DataBuffer chunkDataBuffer = chunkDup.data();
                                long chunkLengthBytes = chunkDataBuffer.length() * chunkDataBuffer.getElementSize();
                                log.debug("SAVE [{}]: Processing chunk. Elements: {}, Bytes: {}, Chunk Dup Offset: {}", name, elementsInChunk, chunkLengthBytes, chunkDup.offset());

                                if (chunkLengthBytes > 0) {
                                    ByteBuffer nioBufferView = chunkDataBuffer.asNio();
                                    long nioBufferOffsetBytes = 0;

                                    if (nioBufferView != null && chunkLengthBytes <= Integer.MAX_VALUE) {
                                        log.debug("SAVE [{}]: Using NIO write within fallback for chunk.", name);
                                        try {
                                            nioBufferView.order(ByteOrder.nativeOrder());
                                            nioBufferView.position((int) nioBufferOffsetBytes);
                                            nioBufferView.limit((int) (nioBufferOffsetBytes + chunkLengthBytes));
                                            long currentChunkWritePos = currentWriteOffset + bytesWritten;
                                            writeFully(channel, nioBufferView, currentChunkWritePos, "raw array fallback chunk for " + name);
                                            bytesWritten += chunkLengthBytes;
                                            log.debug("SAVE [{}]: Fallback NIO write successful for chunk ({} bytes). Total written so far: {}", name, chunkLengthBytes, bytesWritten);
                                        } catch (IOException e) {
                                            throw new IOException("Failed fallback NIO write for chunk of " + name, e);
                                        }
                                    } else {
                                        throw new IOException("Unsupported condition: Fallback save path requires direct NIO buffer for chunks, but it's not available for variable '" + name + "'.");
                                    }
                                } else {
                                    log.debug("SAVE [{}]: Skipping empty chunk.", name);
                                }
                            } finally {
                                if (chunkDup != null && chunkDup.closeable()) {
                                    chunkDup.close();
                                }
                            }

                            if (System.currentTimeMillis() - fallbackWriteStartTime > 300000) {
                                throw new IOException("Timeout during fallback write for variable '" + name + "'.");
                            }
                        }

                        if (bytesWritten != lengthBytes) {
                            throw new IOException("Fallback chunking write incomplete for " + name + ". Expected: " + lengthBytes + ", Written: " + bytesWritten);
                        }

                        currentWriteOffset += lengthBytes;
                        raf.seek(currentWriteOffset);
                        log.debug("SAVE [{}]: Fallback chunking write path completed successfully ({} bytes).", name, bytesWritten);
                        }
                    }

                    raf.seek(currentWriteOffset);
                }
                manifestOffset = currentWriteOffset;
            } else {
                manifestOffset = metadataEndOffset;
                log.info("No external large arrays provided or map was empty for file {}. No data appended.", file.getName());
            }

            // Write Manifest
            log.info("Writing manifest map ({} entries) for file {} at offset {}", largeArrayManifest.size(), file.getName(), manifestOffset);
            byte[] manifestBytes;
            try (ByteArrayOutputStream baos = new ByteArrayOutputStream();
                 ObjectOutputStream oos = new ObjectOutputStream(baos)) {
                oos.writeObject(largeArrayManifest);
                manifestBytes = baos.toByteArray();
            } catch (IOException e) {
                throw new IOException("Failed to serialize manifest", e);
            }
            manifestLength = manifestBytes.length;
            writeFully(channel, ByteBuffer.wrap(manifestBytes), manifestOffset, "SDNB manifest");
            long finalFileSize = channel.size();
            long expectedFinalFileSize = manifestOffset + manifestLength;
            if (finalFileSize != expectedFinalFileSize) {
                throw new IOException(String.format("SDNB save produced unexpected file size for %s. ManifestOffset=%d, ManifestLength=%d, ExpectedFileSize=%d, ActualFileSize=%d",
                        file.getAbsolutePath(), manifestOffset, manifestLength, expectedFinalFileSize, finalFileSize));
            }
            log.info("Manifest written ({} bytes). Final file size for {}: {}", manifestLength, file.getName(), finalFileSize);

            // Patch Header
            ByteBuffer manifestHeaderPatch = ByteBuffer.allocate(16).order(ByteOrder.BIG_ENDIAN);
            manifestHeaderPatch.putLong(manifestOffset);
            manifestHeaderPatch.putLong(manifestLength);
            manifestHeaderPatch.flip();
            writeFully(channel, manifestHeaderPatch, manifestOffsetPos, "SDNB manifest header fields");
            channel.force(true);
            validateSavedManifest(file, channel, manifestOffset, manifestLength);
            log.info("Patched file header for {}: Manifest Offset={}, Manifest Length={}", file.getName(), manifestOffset, manifestLength);

        }
    }

    private static void readFully(@NonNull FileChannel channel, @NonNull ByteBuffer buffer,
                                  long position, @NonNull String description) throws IOException {
        long currentPosition = position;
        int zeroReadCount = 0;
        while (buffer.hasRemaining()) {
            int read = channel.read(buffer, currentPosition);
            if (read < 0) {
                throw new EOFException("Unexpected EOF while reading " + description + " at file offset " + currentPosition);
            }
            if (read == 0) {
                if (++zeroReadCount > 1000) {
                    throw new IOException("Unable to make progress while reading " + description + " at file offset " + currentPosition);
                }
                Thread.yield();
                continue;
            }
            zeroReadCount = 0;
            currentPosition += read;
        }
    }

    private static void writeFully(@NonNull FileChannel channel, @NonNull ByteBuffer buffer,
                                   long position, @NonNull String description) throws IOException {
        long currentPosition = position;
        int zeroWriteCount = 0;
        while (buffer.hasRemaining()) {
            int written = channel.write(buffer, currentPosition);
            if (written < 0) {
                throw new EOFException("Unexpected EOF while writing " + description + " at file offset " + currentPosition);
            }
            if (written == 0) {
                if (++zeroWriteCount > 1000) {
                    throw new IOException("Unable to make progress while writing " + description + " at file offset " + currentPosition);
                }
                Thread.yield();
                continue;
            }
            zeroWriteCount = 0;
            currentPosition += written;
        }
    }

    private static void validateSavedManifest(@NonNull File file, @NonNull FileChannel channel,
                                              long expectedManifestOffset, long expectedManifestLength) throws IOException {
        if (expectedManifestLength < 4) {
            throw new IOException("Serialized manifest for " + file.getAbsolutePath() + " is too short: " + expectedManifestLength);
        }

        ByteBuffer headerBuffer = ByteBuffer.allocate((int) HEADER_SIZE).order(ByteOrder.BIG_ENDIAN);
        readFully(channel, headerBuffer, 0, "SDNB header validation");
        headerBuffer.flip();
        byte[] magicRead = new byte[FILE_MAGIC.length];
        headerBuffer.get(magicRead);
        int version = headerBuffer.getInt();
        long headerManifestOffset = headerBuffer.getLong();
        long headerManifestLength = headerBuffer.getLong();
        long headerMetadataOffset = headerBuffer.getLong();
        if (!Arrays.equals(FILE_MAGIC, magicRead) || version != FILE_VERSION ||
                headerManifestOffset != expectedManifestOffset || headerManifestLength != expectedManifestLength ||
                headerMetadataOffset != HEADER_SIZE) {
            throw new IOException(String.format("SDNB header validation failed for %s. Magic=%s, Version=%d, ManifestOffset=%d (expected %d), ManifestLength=%d (expected %d), MetadataOffset=%d (expected %d)",
                    file.getAbsolutePath(), bytesToHex(magicRead, 0, magicRead.length), version,
                    headerManifestOffset, expectedManifestOffset, headerManifestLength, expectedManifestLength,
                    headerMetadataOffset, HEADER_SIZE));
        }

        long fileSize = channel.size();
        if (expectedManifestOffset < HEADER_SIZE || expectedManifestOffset > fileSize ||
                expectedManifestLength > fileSize - expectedManifestOffset) {
            throw new IOException(String.format("SDNB manifest range validation failed for %s. ManifestOffset=%d, ManifestLength=%d, FileSize=%d",
                    file.getAbsolutePath(), expectedManifestOffset, expectedManifestLength, fileSize));
        }

        ByteBuffer manifestHeader = ByteBuffer.allocate(4);
        readFully(channel, manifestHeader, expectedManifestOffset, "SDNB manifest validation");
        manifestHeader.flip();
        byte[] actual = new byte[4];
        manifestHeader.get(actual);
        if (actual[0] != (byte) 0xAC || actual[1] != (byte) 0xED || actual[2] != 0x00 || actual[3] != 0x05) {
            throw new IOException(String.format("SDNB manifest validation failed for %s. ManifestOffset=%d, ManifestLength=%d, FileSize=%d, FirstBytes=%s, Expected=AC,ED,00,05",
                    file.getAbsolutePath(), expectedManifestOffset, expectedManifestLength, fileSize, bytesToHex(actual, 0, actual.length)));
        }
    }

    /** Package-private slice descriptor for zero-extraction direct loading of STORED SDNB entries inside an .sdz archive. */
    static final class SdnbSlice {
        final String name;
        final long baseOffset;
        final long size;

        SdnbSlice(String name, long baseOffset, long size) {
            this.name = name;
            this.baseOffset = baseOffset;
            this.size = size;
        }
    }

    static SameDiff loadShardedFromChannel(@NonNull FileChannel channel,
                                           @NonNull List<SdnbSlice> orderedShards,
                                           @NonNull String archiveLabel,
                                           boolean loadUpdaterState) throws IOException {
        Preconditions.checkArgument(!orderedShards.isEmpty(), "orderedShards cannot be empty");
        SdnbSlice shard0 = orderedShards.get(0);
        if (shard0.size <= HEADER_SIZE) {
            throw new IOException("Graph shard slice is empty or too small: " + archiveLabel + "!" + shard0.name);
        }
        SameDiff result = loadInternalFromChannel(channel, shard0.baseOffset, shard0.size,
                archiveLabel + "!" + shard0.name, false, null);
        if (result == null) {
            throw new IOException("Loading graph shard 0 returned a null SameDiff instance.");
        }
        for (int i = 1; i < orderedShards.size(); i++) {
            SdnbSlice shard = orderedShards.get(i);
            if (shard.size <= HEADER_SIZE) {
                log.warn("Variable shard slice {} is empty or too small. Skipping.", shard.name);
                continue;
            }
            loadInternalFromChannel(channel, shard.baseOffset, shard.size,
                    archiveLabel + "!" + shard.name, loadUpdaterState, result);
        }
        for (String varName : result.variableNames()) {
            if (result.getVariable(varName).getVariableType() == VariableType.VARIABLE
                    && result.getVariable(varName).getArr() == null) {
                log.warn("Variable '{}' still has null array after loading all shards.", varName);
            }
        }
        return result;
    }

    private static long deriveMetadataLength(@NonNull String sourceLabel, long metadataOffset, long manifestOffset,
                                             @NonNull Map<String, Pair<Long, Long>> manifest,
                                             long fileSize) throws IOException {
        long metadataEndOffset = manifestOffset;

        for (Map.Entry<String, Pair<Long, Long>> entry : manifest.entrySet()) {
            String name = entry.getKey();
            Pair<Long, Long> location = entry.getValue();
            if (location == null || location.getFirst() == null || location.getSecond() == null) {
                throw new IOException("Invalid null manifest location for variable '" + name + "' in file " + sourceLabel);
            }

            long offset = location.getFirst();
            long length = location.getSecond();
            if (offset < metadataOffset || offset > manifestOffset) {
                throw new IOException(String.format("Invalid manifest offset for variable '%s' in file %s. Offset=%d, MetadataOffset=%d, ManifestOffset=%d",
                        name, sourceLabel, offset, metadataOffset, manifestOffset));
            }
            if (length < 0) {
                throw new IOException("Invalid negative manifest length for variable '" + name + "' in file " + sourceLabel + ": " + length);
            }
            if (offset > Long.MAX_VALUE - length) {
                throw new IOException("Manifest range overflows long for variable '" + name + "' in file " + sourceLabel);
            }
            long endOffset = offset + length;
            if (endOffset > manifestOffset || endOffset > fileSize) {
                throw new IOException(String.format("Invalid manifest range for variable '%s' in file %s. Offset=%d, Length=%d, End=%d, ManifestOffset=%d, FileSize=%d",
                        name, sourceLabel, offset, length, endOffset, manifestOffset, fileSize));
            }

            metadataEndOffset = Math.min(metadataEndOffset, offset);
        }

        long metadataLength = metadataEndOffset - metadataOffset;
        if (metadataLength < 0) {
            throw new IOException(String.format("Invalid metadata length in file %s. MetadataOffset=%d, MetadataEndOffset=%d, ManifestOffset=%d",
                    sourceLabel, metadataOffset, metadataEndOffset, manifestOffset));
        }
        return metadataLength;
    }

    /**
     * True when {@code fg} was written before {@link #ARRAY_LAYOUT_VERSION}: its FlatArray.byteOrder fields hold the
     * array ORDERING (0 = 'c', 1 = 'f') of payloads stored in the writer's native byte order.
     */
    private static boolean storesOrderingInByteOrder(@NonNull FlatGraph fg) {
        for (int i = 0; i < fg.metadataKeysLength(); i++) {
            if (!META_ND4J_FORMAT_VERSION.equals(fg.metadataKeys(i))) continue;
            String value = i < fg.metadataValuesLength() ? fg.metadataValues(i) : null;
            try {
                return Integer.parseInt(value) < ARRAY_LAYOUT_VERSION;
            } catch (NumberFormatException e) {
                throw new IllegalStateException("Unreadable " + META_ND4J_FORMAT_VERSION + " '" + value
                        + "' in SameDiff metadata", e);
            }
        }
        return true;
    }

    /** The ordering {@code fa}'s payload is stored in (see {@link #storesOrderingInByteOrder}). */
    private static char storedOrdering(@NonNull FlatArray fa, boolean legacyLayout) {
        return legacyLayout && fa.byteOrder() == 1 ? 'f' : 'c';
    }

    /** The byte order {@code fa}'s payload is stored in (see {@link #storesOrderingInByteOrder}). */
    private static ByteOrder storedByteOrder(@NonNull FlatArray fa, boolean legacyLayout) {
        return legacyLayout ? ByteOrder.nativeOrder() : FlatBuffersMapper.getOrderFromByte(fa.byteOrder());
    }

    /**
     * {@code arr} when its storage is exactly its elements in dense 'c' order, otherwise a dense 'c' copy. Every
     * payload this class writes is that element sequence ({@link #ARRAY_LAYOUT_VERSION}); the storage span of a view
     * or of an 'f'-ordered array is not.
     */
    private static INDArray cOrderedDense(@NonNull INDArray arr) {
        if (arr.isEmpty() || (arr.ordering() == 'c' && !arr.isView() && Shape.hasDefaultStridesForShape(arr))) {
            return arr;
        }
        return arr.dup('c');
    }

    /**
     * Reverses the bytes of each {@code width}-byte element in the {@code lengthBytes} bytes at {@code base} plus
     * {@code offsetBytes}.
     */
    private static void swapElementBytes(@NonNull Pointer base, long offsetBytes, long lengthBytes, int width) {
        BytePointer bytes = new BytePointer(base).capacity(offsetBytes + lengthBytes);
        byte[] chunk = new byte[(int) Math.min(RAW_IO_CHUNK_SIZE_BYTES, lengthBytes)];
        for (long done = 0; done < lengthBytes; ) {
            int count = (int) Math.min(chunk.length, lengthBytes - done);
            bytes.position(offsetBytes + done).get(chunk, 0, count);
            for (int e = 0; e + width <= count; e += width) {
                for (int lo = e, hi = e + width - 1; lo < hi; lo++, hi--) {
                    byte swapped = chunk[lo];
                    chunk[lo] = chunk[hi];
                    chunk[hi] = swapped;
                }
            }
            bytes.position(offsetBytes + done).put(chunk, 0, count);
            done += count;
        }
    }

    /**
     * Internal load method for the SDNB format. Handles loading from a single file
     * or loading data into an existing SameDiff instance from a variable shard file.
     *
     * @param file             The .sdnb file to load.
     * @param loadUpdaterState If true, attempt to load/merge updater state.
     * @param existingSD       If null, creates a new SameDiff instance (for shard 0 or single file).
     * If non-null, loads data (appended arrays, small inline arrays, updater state)
     * from this file into the provided existingSD instance.
     * @return The created or populated SameDiff instance.
     * @throws IOException If loading fails.
     */
    static SameDiff loadSingleSdnbFile(@NonNull File file, boolean loadUpdaterState) throws IOException {
        return loadInternal(file, loadUpdaterState, null);
    }

    private static SameDiff loadInternal(@NonNull File file, boolean loadUpdaterState, SameDiff existingSD) throws IOException {
        try (RandomAccessFile input = new RandomAccessFile(file,
                Boolean.TRUE.equals(FILE_BACKED_CPU_LOAD.get()) ? "rw" : "r");
             FileChannel channel = input.getChannel()) {
            return loadInternalFromChannel(channel, 0L, channel.size(), file.getAbsolutePath(), loadUpdaterState, existingSD);
        }
    }

    static SameDiff loadInternalFromChannel(@NonNull FileChannel channel, long baseOffset, long sliceSize,
                                            @NonNull String sourceLabel, boolean loadUpdaterState,
                                            SameDiff existingSD) throws IOException {
        log.info("Loading internal format from: {}", sourceLabel);
        Map<String, Pair<Long, Long>> manifest = null;
        ByteBuffer metadataBuffer = null;
        long manifestOffset = -1, manifestLength = -1, metadataOffset = -1, metadataLength = -1;

        try {
            long fileSize = sliceSize;
            if (baseOffset < 0 || fileSize < HEADER_SIZE || baseOffset > channel.size() - fileSize)
                throw new IOException("File too small to be a valid SDNB file: " + sourceLabel + " (size: " + fileSize + " bytes)");

            // --- Read Header ---
            ByteBuffer headerBuffer = ByteBuffer.allocate((int) HEADER_SIZE).order(ByteOrder.BIG_ENDIAN); // Header is Big Endian
            readFully(channel, headerBuffer, baseOffset, "SDNB header");
            headerBuffer.flip();
            byte[] magicRead = new byte[FILE_MAGIC.length];
            headerBuffer.get(magicRead);
            if (!Arrays.equals(FILE_MAGIC, magicRead))
                throw new IOException("Invalid magic number in file: " + sourceLabel);

            int version = headerBuffer.getInt();
            manifestOffset = headerBuffer.getLong();
            manifestLength = headerBuffer.getLong();
            metadataOffset = headerBuffer.getLong();
            // --- Validate Header Offsets/Lengths ---
            if (metadataOffset != HEADER_SIZE || manifestOffset < metadataOffset || manifestLength < 0 || manifestOffset > fileSize || manifestLength > fileSize - manifestOffset)
                throw new IOException(String.format("Invalid header offsets/lengths in file %s. " +
                                "MetaOffset=%d (expected %d), ManifestOffset=%d, ManifestLength=%d, FileSize=%d",
                        sourceLabel, metadataOffset, HEADER_SIZE, manifestOffset, manifestLength, fileSize));

            // --- Read Manifest ---
            if (manifestLength > 0) {
                if (manifestLength > Integer.MAX_VALUE)
                    throw new IOException("Manifest length > 2GB not supported for direct ByteBuffer allocation.");
                ByteBuffer manifestNio = ByteBuffer.allocate((int) manifestLength);
                readFully(channel, manifestNio, baseOffset + manifestOffset, "SDNB manifest");
                manifestNio.flip();
                try (ByteArrayInputStream bais = new ByteArrayInputStream(manifestNio.array(), manifestNio.position(), manifestNio.remaining());
                     ObjectInputStream ois = new ObjectInputStream(bais)) {
                    manifest = (Map<String, Pair<Long, Long>>) ois.readObject();
                } catch (Exception e) {
                    throw new IOException("Failed to deserialize manifest from file: " + sourceLabel, e);
                }
            } else {
                manifest = Collections.emptyMap(); // Handle case of no appended data
                log.info("Manifest length is zero in {}. No appended data expected.", sourceLabel);
            }

            metadataLength = deriveMetadataLength(sourceLabel, metadataOffset, manifestOffset, manifest, fileSize);
            log.info("METADATA_READ: Derived metadataLength = {} (metadataOffset={}, manifestOffset={}, manifestEntries={})",
                    metadataLength, metadataOffset, manifestOffset, manifest.size());
            if (metadataLength > Integer.MAX_VALUE)
                throw new IOException("Metadata length > 2GB not supported for direct ByteBuffer allocation.");

            // --- Read Metadata Buffer ---
            // Only read if length > 0 to avoid allocating 0-byte buffer
            FlatGraph fg = null; // Parsed FlatGraph metadata
            if (metadataLength > 0) {
                metadataBuffer = ByteBuffer.allocateDirect((int) metadataLength).order(ByteOrder.LITTLE_ENDIAN); // FlatBuffers standard
                readFully(channel, metadataBuffer, baseOffset + metadataOffset, "SDNB metadata FlatBuffer");
                metadataBuffer.flip(); // Prepare for reading
                try {
                    fg = FlatGraph.getRootAsFlatGraph(metadataBuffer.duplicate()); // Use duplicate to preserve original buffer position
                    if (fg == null)
                        throw new IOException("Failed to get FlatGraph root from metadata ByteBuffer.");
                } catch (Exception e) {
                    throw new IOException("Error parsing FlatBuffer metadata from file: " + sourceLabel, e);
                }
            } else {
                log.warn("Metadata length is zero in {}. Cannot deserialize graph structure or load inline arrays.", sourceLabel);
                if (existingSD == null) {
                    throw new IOException("Cannot create new SameDiff instance: metadata is empty in file " + sourceLabel);
                }
            }


            // --- Create or Use SameDiff Instance ---
            SameDiff targetSD;
            if (existingSD == null) {
                // --- Case 1: Create NEW SameDiff instance (Shard 0 or single file) ---
                if (metadataBuffer == null || metadataLength == 0) {
                    throw new IOException("Cannot create new SameDiff instance: metadata is empty in file " + sourceLabel);
                }
                log.info("Deserializing graph structure into NEW SameDiff instance from {}", sourceLabel);
                targetSD = deserializeFromFlatBuffers(metadataBuffer.duplicate(), loadUpdaterState, manifest); // Pass manifest to identify non-inline
                log.info("Initial SameDiff structure deserialized for {}. Vars: {}, Ops: {}", sourceLabel, targetSD.variables().size(), targetSD.getOps().size());
            } else {
                // --- Case 2: Populate EXISTING SameDiff instance (Variable Shard) ---
                log.info("Populating EXISTING SameDiff instance from variable shard {}", sourceLabel);
                targetSD = existingSD; // Use the passed-in instance as the target

                // Load small inline arrays defined in *this shard's* metadata
                if (fg != null) { // Check if metadata was successfully parsed
                    loadSmallInlineArraysIntoExisting(targetSD, fg, manifest);
                    // Load and merge updater state if requested
                    if (loadUpdaterState) {
                        loadAndUpdateUpdaterState(targetSD, fg);
                    }
                } else {
                    log.warn("Cannot load small inline arrays or updater state for existing SameDiff: metadata was empty or failed to parse in {}", sourceLabel);
                }
            }

            // --- Load Appended Array Data (Common to both cases) ---
            if (manifest != null && !manifest.isEmpty()) {
                log.info("Loading appended array data for {} variables from {} into {} SameDiff instance...",
                        manifest.size(), sourceLabel, (existingSD == null ? "NEW" : "EXISTING"));
                if (metadataBuffer == null) {
                    throw new IOException("Cannot load appended array data: metadata buffer is required for lookups but is missing or empty in " + sourceLabel);
                }
                loadAppendedArrayData(targetSD, manifest, channel, baseOffset, fileSize, metadataBuffer.duplicate());
            } else {
                log.info("No appended array data found in manifest for {}.", sourceLabel);
            }

            return targetSD; // Return the newly created or populated instance

        } catch (IOException e) {
            log.error("IOException during loadInternal for: {}", sourceLabel, e);
            throw e;
        } catch (Exception e) {
            log.error("Unexpected exception during loadInternal for: {}", sourceLabel, e);
            throw new IOException("Unexpected error loading " + sourceLabel, e);
        }
    }


    /**
     * Helper method for loadInternal. Parses the metadata FlatGraph from a variable shard
     * and loads any *small, inline* arrays found directly into the existing SameDiff instance.
     * It skips variables that are present in the manifest (as they are handled by loadAppendedArrayData).
     * Includes detailed logging for layer_0_b trace.
     */
    /**
     * Helper method for loadInternal. Parses the metadata FlatGraph from a variable shard
     * and loads any *small, inline* arrays found directly into the existing SameDiff instance.
     * ENHANCED: Now properly places arrays in the correct ArrayHolder containers.
     */
    private static void loadSmallInlineArraysIntoExisting(
            @NonNull SameDiff targetSD,
            @NonNull FlatGraph fg,
            @NonNull Map<String, Pair<Long, Long>> manifest) throws IOException {

        log.info("Checking for small inline arrays in metadata for shard...");
        int loadedCount = 0;
        int skippedManifestCount = 0;
        int skippedExistingCount = 0;
        int errorCount = 0;

        if (fg == null) {
            log.error("LOAD_INLINE: FlatGraph object is null. Cannot load inline arrays.");
            return;
        }
        final boolean legacyLayout = storesOrderingInByteOrder(fg);

        for (int i = 0; i < fg.variablesLength(); i++) {
            FlatVariable fv = fg.variables(i);
            if (fv == null) continue;
            String name = fv.name();
            if (name == null || name.isEmpty()) continue;

            // Skip if this variable's data is expected to be appended (handled elsewhere)
            if (manifest.containsKey(name)) {
                skippedManifestCount++;
                continue;
            }

            // Check if the variable exists in the target SameDiff graph structure
            if (!targetSD.hasVariable(name)) {
                log.warn("LOAD_INLINE: Variable '{}' found in variable shard metadata but not in the main graph structure. Skipping inline load.", name);
                errorCount++;
                continue;
            }

            SDVariable targetVar = targetSD.getVariable(name);

            // Check if this FlatVariable actually contains inline array data
            FlatArray fa = fv.ndarray();

            if (fa != null) {
                try {
                    INDArray smallArr = deserializeSmallNdArrayFromInlineBuffer(fa, name, legacyLayout);
                    if (smallArr != null) {
                        // Perform consistency checks (dtype, shape)
                        DataType expectedDtype = targetVar.dataType();
                        if (expectedDtype != null && expectedDtype != DataType.UNKNOWN && smallArr.dataType() != expectedDtype) {
                            log.debug("LOAD_INLINE: Data type mismatch for '{}'. Expected {}, Found {}. Casting.", name, expectedDtype, smallArr.dataType());
                            try {
                                INDArray castResult = smallArr.castTo(expectedDtype);
                                castResult = Nd4j.getDeallocatorService().registerPendingConstant(castResult);
                                try {
                                    if (castResult.data() != null) {
                                        castResult.data().setConstant(true);
                                    }
                                    if (castResult.shapeInfoDataBuffer() != null) {
                                        castResult.shapeInfoDataBuffer().setConstant(true);
                                    }
                                    castResult.setCloseable(false);
                                } finally {
                                    Nd4j.getDeallocatorService().releasePendingConstant(castResult);
                                }
                                smallArr = castResult;
                            } catch (Exception castEx) {
                                log.error("LOAD_INLINE: Failed to cast array '{}' to {}.", name, expectedDtype, castEx);
                                errorCount++;
                                continue;
                            }
                        }
                        long[] expectedShape = targetVar.getShape();
                        if (expectedShape != null && !Arrays.equals(expectedShape, smallArr.shape())) {
                            log.error("LOAD_INLINE: Shape mismatch for '{}'. Expected {}, Found {}.", name, Arrays.toString(expectedShape), Arrays.toString(smallArr.shape()));
                            errorCount++;
                            continue;
                        }

                        // Place the array in the correct container
                        VariableType varType = targetVar.getVariableType();
                        try {
                            targetSD.setArrayForVariable(name, smallArr);

                            // Quick verification
                            INDArray checkArr = null;
                            switch (varType) {
                                case CONSTANT:
                                    checkArr = targetSD.getConstantArrays().getArray(name);
                                    break;
                                case VARIABLE:
                                    checkArr = targetSD.getVariablesArrays().getArray(name);
                                    break;
                                default:
                                    checkArr = targetSD.getEagerArrays().getArray(name);
                                    break;
                            }

                            if (checkArr == null) {
                                log.error("LOAD_INLINE: Verification failed for '{}'", name);
                                errorCount++;
                            } else {
                                loadedCount++;
                            }

                        } catch (Exception e) {
                            log.error("LOAD_INLINE: Failed during array placement for '{}'.", name, e);
                            errorCount++;
                        }

                    } else {
                        log.warn("LOAD_INLINE: NULL result for '{}'", name);
                        errorCount++;
                    }
                } catch (Exception e) {
                    log.error("LOAD_INLINE: Failed for '{}'.", name, e);
                    errorCount++;
                }
            }
        }

        log.info("Finished processing small inline arrays for shard. Loaded: {}, Skipped (in manifest): {}, Skipped (already present): {}, Errors: {}",
                loadedCount, skippedManifestCount, skippedExistingCount, errorCount);
    }


    /**
     * Helper to convert byte array segment to Hex String for logging.
     */
    private static String bytesToHex(byte[] bytes, int offset, int length) {
        if (bytes == null) return "null";
        StringBuilder sb = new StringBuilder();
        Formatter formatter = new Formatter(sb);
        int end = Math.min(bytes.length, offset + length);
        int start = Math.max(0, offset);
        for (int i = start; i < end; i++) {
            formatter.format("%02X", bytes[i]);
            if (i < end - 1) sb.append(",");
        }
        formatter.close();
        return sb.toString();
    }

    /**
     * Helper method for loadInternal. Parses the metadata FlatGraph from a variable shard
     * and loads/merges any updater state found into the existing SameDiff instance.
     * CORRECTED: Updated call to deserializeSmallNdArrayFromInlineBuffer.
     *
     * @param targetSD The existing SameDiff instance to populate/update.
     * @param fg       The parsed FlatGraph object from the variable shard's metadata.
     */
    @SneakyThrows // For reflection field access
    private static void loadAndUpdateUpdaterState(
            @NonNull SameDiff targetSD,
            @NonNull FlatGraph fg) {

        if (fg == null) {
            log.warn("Cannot load updater state: FlatGraph metadata is null.");
            return;
        }
        final boolean legacyLayout = storesOrderingInByteOrder(fg);

        if (fg.updaterStateLength() == 0) {
            log.info("No updater state found in this shard's metadata.");
            return;
        }
        if (targetSD.getTrainingConfig() == null || targetSD.getTrainingConfig().getUpdater() == null) {
            log.warn("Cannot load updater state: TrainingConfig or IUpdater is missing from the target SameDiff instance (loaded from graph shard).");
            return;
        }

        log.info("Loading and merging updater state from shard metadata...");
        int loadedCount = 0;
        int errorCount = 0;

        // Get access to the target updater map via reflection
        Field updaterMapField = SameDiff.class.getDeclaredField("updaterMap");
        updaterMapField.setAccessible(true);
        Map<String, GradientUpdater> targetUpdaterMap = (Map<String, GradientUpdater>) updaterMapField.get(targetSD);

        // Initialize the map if it's null (first time loading state)
        boolean mapInitialized = true;
        if (targetUpdaterMap == null) {
            targetUpdaterMap = new HashMap<>();
            updaterMapField.set(targetSD, targetUpdaterMap);
            mapInitialized = false; // Mark that we need to set the initializedTraining flag later
            log.info("Initialized new updaterMap in target SameDiff instance.");
        }

        for (int i = 0; i < fg.updaterStateLength(); i++) {
            UpdaterState us = fg.updaterState(i);
            if (us == null) continue;
            String paramName = us.paramName();
            if (paramName == null || !targetSD.hasVariable(paramName)) {
                log.warn("Skipping updater state for parameter '{}': Variable not found in target SameDiff.", paramName);
                errorCount++;
                continue;
            }

            // Check if state for this parameter already exists (shouldn't happen with current save logic, but check)
            if (targetUpdaterMap.containsKey(paramName)) {
                log.warn("Updater state for parameter '{}' already exists in target SameDiff. Skipping state from this shard to avoid overwrite.", paramName);
                // Or implement merging logic if overwriting/combining state is desired/possible
                continue;
            }

            Map<String, INDArray> stateMap = new HashMap<>();
            boolean stateLoadSuccess = true;
            for (int j = 0; j < us.updaterStateKeysLength(); j++) {
                String key = us.updaterStateKeys(j);
                FlatArray faState = us.updaterStateValues(j);
                if (key == null || faState == null) {
                    log.warn("Skipping null key or null FlatArray in updater state for param '{}', key '{}'", paramName, key);
                    continue;
                }
                try {
                    // *** CORRECTED CALL to include varName ***
                    String stateVarName = paramName + "_" + key; // Construct a name for logging
                    INDArray stateArr = deserializeSmallNdArrayFromInlineBuffer(faState, stateVarName, legacyLayout);

                    if (stateArr != null) {
                        stateMap.put(key, stateArr);
                    } else {
                        log.warn("Deserializing updater state array returned null for param '{}', key '{}'. Skipping this state entry.", paramName, key);
                        stateLoadSuccess = false; // Mark failure if any part fails
                    }
                } catch (Exception e) {
                    log.error("Error deserializing updater state array for param '{}', key '{}'", paramName, key, e);
                    stateLoadSuccess = false; // Mark failure
                }
            }

            // Instantiate and add the GradientUpdater only if all parts loaded successfully
            IUpdater cfgUpdater = targetSD.getTrainingConfig().getUpdater();
            boolean isStateless = cfgUpdater != null && cfgUpdater.stateSize(1) == 0;
            if (stateLoadSuccess && (!stateMap.isEmpty() || isStateless) && cfgUpdater != null) {
                try {
                    // Use the IUpdater from the target SameDiff's TrainingConfig to instantiate
                    GradientUpdater gu = cfgUpdater.instantiate(stateMap, false);
                    targetUpdaterMap.put(paramName, gu);
                    loadedCount++;
                    log.info("Loaded updater state for parameter '{}'.", paramName);
                } catch (Exception e) {
                    log.error("Failed to instantiate GradientUpdater for parameter '{}' from loaded state.", paramName, e);
                    errorCount++;
                }
            } else if (!stateMap.isEmpty() && !stateLoadSuccess) {
                // Log error only if stateMap is not empty but load failed somewhere
                log.error("Skipping updater state for parameter '{}' due to errors loading constituent arrays.", paramName);
                errorCount++;
            } else {
                // stateMap is empty and updater is stateful - either no state or all failed/skipped silently
                log.info("No valid updater state entries loaded for parameter '{}'.", paramName);
            }
        } // End loop over updater states in FlatGraph

        // If we loaded any state successfully *and* the map was newly created, set the initializedTraining flag
        if (loadedCount > 0 && !mapInitialized) {
            try {
                Field initField = SameDiff.class.getDeclaredField("initializedTraining");
                initField.setAccessible(true);
                initField.set(targetSD, true);
            } catch (Exception e) {
                log.error("Failed to set initializedTraining flag via reflection after loading updater state.", e);
            }
        }

        log.info("Finished processing updater state for shard. Loaded states: {}, Errors/Skipped: {}", loadedCount, errorCount);
    } // end loadAndUpdateUpdaterState

    /**
     * Helper to deserialize FlatBuffer metadata and populate a NEW SameDiff instance
     * with stubs and small inline arrays. Large arrays remain empty.
     * ENHANCED: Now handles sub-instances deserialization.
     *
     * @param bbIn             ByteBuffer containing FlatBuffer metadata (position 0, correct limit, Little Endian)
     * @param loadUpdaterState If true, load updater state metadata and small state arrays.
     * @param manifest         Manifest mapping large array names (used ONLY to identify which arrays AREN'T inline).
     * @return A new SameDiff instance populated with metadata and small arrays.
     * @throws IOException If parsing fails.
     */
    private static SameDiff deserializeFromFlatBuffers(
            @NonNull ByteBuffer bbIn, boolean loadUpdaterState,
            @NonNull Map<String, Pair<Long, Long>> manifest) throws IOException {
        return deserializeFromFlatBuffers(bbIn, loadUpdaterState, manifest, null);
    }

    private static SameDiff deserializeFromFlatBuffers(
            @NonNull ByteBuffer bbIn, boolean loadUpdaterState,
            @NonNull Map<String, Pair<Long, Long>> manifest,
            SameDiff dupArraySource) throws IOException {

        Preconditions.checkNotNull(bbIn, "Input ByteBuffer cannot be null");
        bbIn.order(ByteOrder.LITTLE_ENDIAN);
        bbIn.rewind();

        FlatGraph fg;
        try {
            fg = FlatGraph.getRootAsFlatGraph(bbIn);
            if (fg == null) throw new IOException("Failed to get FlatGraph root from ByteBuffer.");
        } catch (Exception e) {
            throw new IOException("Error parsing FlatBuffer metadata", e);
        }
        final boolean legacyLayout = storesOrderingInByteOrder(fg);

        SameDiff sd = SameDiff.create();
        sd.setLogExecution(false);

        Map<String, String> fileMetadata = new HashMap<>();
        try {
            for (int i = 0; i < fg.metadataKeysLength(); i++) {
                String key = fg.metadataKeys(i);
                String val = fg.metadataValues(i);
                if (key != null) fileMetadata.put(key, val);
            }
        } catch (Exception e) {
            log.warn("Error reading FlatBuffer metadata entries", e);
        }

        Map<Pair<Integer, Integer>, SDVariable> variablesByNodeAndOutNum = new HashMap<>();

        // 1. Load all variable definitions (stubs) and any small inline arrays
        int numVarsInFb = fg.variablesLength();
        log.info("Deserializing {} variable definitions from FlatBuffer metadata into new SameDiff instance.", numVarsInFb);
        for (int i = 0; i < numVarsInFb; i++) {
            try {
                FlatVariable fv = fg.variables(i);
                if (fv == null) continue;
                String name = fv.name();
                if (name == null || name.isEmpty()) continue;

                DataType dtype = FlatBuffersMapper.getDataTypeFromByte(fv.dtype());
                VariableType vt = FlatBuffersMapper.fromVarType(fv.variabletype());
                long[] shape = null;
                // A present empty vector is a scalar; only an absent vector means unknown shape.
                if (fv.shapeVector() != null) {
                    shape = new long[fv.shapeLength()];
                    for (int j = 0; j < shape.length; j++)
                        shape[j] = fv.shape(j);
                }

                SDVariable var = new SDVariable(name, vt, sd, shape, dtype);
                sd.addVariable(var);
                Variable varMeta = sd.getVariables().get(name);

                // Skipping verbose logging for brevity

                if (fv.controlDepsLength() > 0) {
                    List<String> l = new ArrayList<>();
                    for (int j = 0; j < fv.controlDepsLength(); j++) l.add(fv.controlDeps(j));
                    varMeta.setControlDeps(l);
                } else {
                    varMeta.setControlDeps(null);
                }
                if (fv.controlDepForOpLength() > 0) {
                    List<String> l = new ArrayList<>();
                    for (int j = 0; j < fv.controlDepForOpLength(); j++)
                        l.add(fv.controlDepForOp(j));
                    varMeta.setControlDepsForOp(l);
                } else {
                    varMeta.setControlDepsForOp(null);
                }
                if (fv.controlDepsForVarLength() > 0) {
                    List<String> l = new ArrayList<>();
                    for (int j = 0; j < fv.controlDepsForVarLength(); j++)
                        l.add(fv.controlDepsForVar(j));
                    varMeta.setControlDepsForVar(l);
                } else {
                    varMeta.setControlDepsForVar(null);
                }

                FlatArray fa = fv.ndarray();
                if (dupArraySource != null) {
                    if (vt != VariableType.ARRAY && vt != VariableType.SEQUENCE) {
                        INDArray srcArr = dupArraySource.getArrForVarName(name);
                        if (srcArr != null) {
                            try (MemoryWorkspace ws = Nd4j.getWorkspaceManager().scopeOutOfWorkspaces()) {
                                sd.setArrayForVariable(name, srcArr.dup(srcArr.ordering()));
                            }
                        }
                    }
                } else if (!manifest.containsKey(name) && fa != null) {
                    try {
                        INDArray smallArr = deserializeSmallNdArrayFromInlineBuffer(fa, name, legacyLayout);
                        if (smallArr != null) {
                            sd.setArrayForVariable(name, smallArr);
                        }
                    } catch (Exception e) {
                        log.warn("Failed inline load for presumed small array '{}'.", name, e);
                    }
                }

                IntPair idPair = fv.id();
                if (idPair != null)
                    variablesByNodeAndOutNum.put(new Pair<>(idPair.first(), idPair.second()), var);

            } catch (Exception e) {
                throw new IOException("Error processing FlatVariable at index " + i, e);
            }
        }
        log.info("After variable loop, sd.variables().size() = {}", sd.variables().size());

        // The loss variables come before the sub-instances: a saved gradient function differentiates them, and
        // changing the loss variables once it exists drops it
        if (fg.lossVariablesLength() > 0) {
            for (int i = 0; i < fg.lossVariablesLength(); i++) sd.addLossVariable(fg.lossVariables(i));
        }

        // 2. Load sub-instances BEFORE loading the ops that use them
        if (fg.subInstancesLength() > 0) {
            log.info("Deserializing {} sub-instances...", fg.subInstancesLength());
            Map<String, SameDiff> subInstances = new HashMap<>();

            for (int i = 0; i < fg.subInstancesLength(); i++) {
                try {
                    SameDiffSubInstance subInstanceFB = fg.subInstances(i);
                    if (subInstanceFB == null) continue;

                    String subInstanceName = subInstanceFB.name();
                    if (subInstanceName == null || subInstanceName.isEmpty()) continue;
                    if (subInstanceFB.serializedDataLength() == 0) continue;

                    byte[] serializedBytes = new byte[subInstanceFB.serializedDataLength()];
                    for (int j = 0; j < serializedBytes.length; j++) {
                        serializedBytes[j] = (byte) subInstanceFB.serializedData(j);
                    }

                    ByteBuffer subInstanceBuffer = ByteBuffer.wrap(serializedBytes).order(ByteOrder.LITTLE_ENDIAN);
                    SameDiff subInstance = deserializeFromFlatBuffers(subInstanceBuffer, false, Collections.emptyMap());

                    if (subInstance != null) {
                        subInstances.put(subInstanceName, subInstance);
                    }
                } catch (Exception e) {
                    log.error("Error deserializing sub-instance at index {}", i, e);
                }
            }

            if (!subInstances.isEmpty()) {
                try {
                    Field subInstancesField = SameDiff.class.getDeclaredField("sameDiffFunctionInstances");
                    subInstancesField.setAccessible(true);
                    subInstancesField.set(sd, subInstances);
                    log.info("Successfully loaded {} sub-instances into SameDiff instance.", subInstances.size());
                } catch (Exception e) {
                    log.error("Failed to set sub-instances map via reflection", e);
                }

            }
        }

        int numOpsInFb = fg.nodesLength();
        log.info("Deserializing {} ops...", numOpsInFb);
        for (int i = 0; i < numOpsInFb; i++) {
            try {
                FlatNode fn = fg.nodes(i);
                if (fn == null) continue;
                String opOwnName = fn.name();
                if (opOwnName == null || opOwnName.isEmpty() || sd.getOps().containsKey(opOwnName)) continue;

                DifferentialFunction df = FlatBuffersMapper.fromFlatNode(fn);
                df.setSameDiff(sd);
                df.setOwnName(opOwnName);

                if (fn.propertiesLength() > 0) {
                    FlatProperties[] flatProperties = new FlatProperties[fn.propertiesLength()];
                    for (int j = 0; j < flatProperties.length; j++) {
                        flatProperties[j] = fn.properties(j);
                    }

                    Map<String, Object> properties = FlatBuffersMapper
                            .mapFlatPropertiesToFunctionProperties(Arrays.asList(flatProperties));
                    if (!properties.isEmpty()) {
                        df.setPropertiesForFunction(properties);
                        if (df instanceof org.nd4j.linalg.api.ops.CustomOp) {
                            ((org.nd4j.linalg.api.ops.CustomOp) df).configureFromArguments();
                        }
                    }
                }
                SameDiffOp sdo = SameDiffOp.builder().name(opOwnName).op(df).build();
                sd.getOps().put(opOwnName, sdo);

                List<String> inputNames = new ArrayList<>();
                for (int j = 0; j < fn.inputPairedLength(); j++) {
                    IntPair pair = fn.inputPaired(j);
                    SDVariable inVar = variablesByNodeAndOutNum.get(new Pair<>(pair.first(), pair.second()));
                    if (inVar != null && inVar.name() != null) inputNames.add(inVar.name());
                }
                sdo.setInputsToOp(inputNames);
                for (String inName : inputNames) {
                    Variable inMeta = sd.getVariables().get(inName);
                    if (inMeta != null) {
                        if (inMeta.getInputsForOp() == null) inMeta.setInputsForOp(new ArrayList<>());
                        if (!inMeta.getInputsForOp().contains(opOwnName)) inMeta.getInputsForOp().add(opOwnName);
                    }
                }

                List<String> outputNames = new ArrayList<>();
                for (int j = 0; j < fn.outputNamesLength(); j++) outputNames.add(fn.outputNames(j));
                sdo.setOutputsOfOp(outputNames);

                for (String outName : outputNames) {
                    Variable outMeta = sd.getVariables().get(outName);
                    if (outMeta != null) outMeta.setOutputOfOp(opOwnName);
                }

                // This initial call might fail for Invoke ops, which is OK. The final loop will fix it.
                df.configureWithSameDiff(sd);

            } catch (Exception e) {
                throw new IOException("Error processing FlatNode at index " + i, e);
            }
        }
        log.info("After op loop, sd.ops().size() = {}", sd.getOps().size());

        // 4. Load remaining metadata
        String tcJson = fg.trainingConfig();
        if (tcJson != null && !tcJson.isEmpty()) sd.setTrainingConfig(TrainingConfig.fromJson(tcJson));

        if (loadUpdaterState && fg.updaterStateLength() > 0 && sd.getTrainingConfig() != null) {
            Map<String, GradientUpdater> updaterMap = new HashMap<>();
            boolean loadedAnyUpdater = false;
            for (int i = 0; i < fg.updaterStateLength(); i++) {
                UpdaterState us = fg.updaterState(i);
                if (us == null) continue;
                String paramName = us.paramName();
                if (paramName == null || !sd.hasVariable(paramName)) continue;
                Map<String, INDArray> stateMap = new HashMap<>();
                for (int j = 0; j < us.updaterStateKeysLength(); j++) {
                    String key = us.updaterStateKeys(j);
                    FlatArray faState = us.updaterStateValues(j);
                    if (key == null || faState == null) continue;
                    INDArray stateArr = deserializeSmallNdArrayFromInlineBuffer(faState, key, legacyLayout);
                    if (stateArr != null) stateMap.put(key, stateArr);
                }
                if (sd.getTrainingConfig().getUpdater() != null &&
                        (!stateMap.isEmpty() || sd.getTrainingConfig().getUpdater().stateSize(1) == 0)) {
                    GradientUpdater gu = sd.getTrainingConfig().getUpdater().instantiate(stateMap, false);
                    updaterMap.put(paramName, gu);
                    loadedAnyUpdater = true;
                }
            }
            if (loadedAnyUpdater) {
                try {
                    Field umf = SameDiff.class.getDeclaredField("updaterMap");
                    umf.setAccessible(true);
                    umf.set(sd, updaterMap);
                    Field itf = SameDiff.class.getDeclaredField("initializedTraining");
                    itf.setAccessible(true);
                    itf.set(sd, true);
                } catch (Exception e) {
                    log.error("Failed to set updater map.", e);
                }
            }
        }

        if (fg.outputsLength() > 0) {
            List<String> outputs = new ArrayList<>();
            for (int i = 0; i < fg.outputsLength(); i++) {
                IntPair outputPair = fg.outputs(i);
                if (outputPair != null) {
                    SDVariable outputVar = variablesByNodeAndOutNum.get(new Pair<>(outputPair.first(), outputPair.second()));
                    if (outputVar != null && outputVar.name() != null) {
                        outputs.add(outputVar.name());
                    } else {
                        log.debug("Output pair ({},{}) not found in variablesByNodeAndOutNum",
                                outputPair.first(), outputPair.second());
                    }
                }
            }
            if (!outputs.isEmpty()) sd.setOutputs(outputs);
        }

        // 5. ***FIX: Perform final post-load configuration to link all ops correctly***
        log.info("Performing final post-load configuration and linking for all ops...");
        if (sd.getOps() != null) {
            for (SameDiffOp op : sd.getOps().values()) {
                if (op != null && op.getOp() != null) {
                    try {
                        // Re-run configuration now that all components, including sub-instances, are loaded.
                        // This is crucial for ops like 'Invoke' to find their corresponding sub-graphs.
                        op.getOp().configureWithSameDiff(sd);
                    } catch (Exception e) {
                        log.warn("Error during post-load configuration of op '{}' ({}).", op.getName(), op.getOp().opName(), e);
                    }
                }
            }
        }

        // 6. Restore gradient links for all variables.
        // Variable.gradient (the link from a variable to its gradient SDVariable) is NOT
        // serialized in the FlatBuffer format. After deserialization, all gradient links are null.
        // This means getGradient() returns null in TrainingSession, causing weight updates to be
        // skipped entirely for all VARIABLE-type parameters.
        // By convention, the gradient variable for "w" is named "w-grad". Restore these links here.
        int gradLinksRestored = 0;
        for (Map.Entry<String, Variable> entry : sd.getVariables().entrySet()) {
            String varName = entry.getKey();
            String gradName = varName + "-grad";
            if (sd.hasVariable(gradName)) {
                try {
                    entry.getValue().setGradient(sd.getVariable(gradName));
                    gradLinksRestored++;
                } catch (Exception e) {
                    log.warn("Failed to restore gradient link for variable '{}'", varName, e);
                }
            }
        }
        if (gradLinksRestored > 0) {
            log.info("Restored {} gradient variable links after deserialization.", gradLinksRestored);
        }

        // 7. Re-bind parent VARIABLE arrays to all sub-instances so they share the same backing buffers.
        // This must run AFTER all other loading steps (including post-load configuration) to ensure
        // no subsequent step undoes the sharing.
        // After deserialization, the parent SD and sub-instances (grad function) have separate array
        // objects for VARIABLE-type parameters. Training updates the grad function's array in-place
        // (paramArr.subi(gradArr)), but without sharing, the parent SD's getArrForVarName() still
        // returns the stale pre-training values.
        // Calling associateArrayWithVariable on the parent propagates the array reference to all
        // nested sub-instances (see SameDiff.associateArrayWithVariable lines 1369-1377).
        if (sd.getSameDiffFunctionInstances() != null && !sd.getSameDiffFunctionInstances().isEmpty()) {
            int reboundCount = 0;
            for (Variable v : sd.getVariables().values()) {
                if (v.getVariable().getVariableType() == VariableType.VARIABLE) {
                    INDArray arr = sd.getArrForVarName(v.getName());
                    if (arr != null) {
                        try {
                            sd.associateArrayWithVariable(arr, v.getName());
                            reboundCount++;
                        } catch (Exception e) {
                            log.warn("Failed to re-bind array for variable '{}'", v.getName(), e);
                        }
                    }
                }
            }
            log.info("Re-bind count: {} VARIABLE arrays to {} sub-instances after deserialization.",
                    reboundCount, sd.getSameDiffFunctionInstances().size());
        }

        log.info("Finished deserializeFromFlatBuffers. Final variable count: {}, Op count: {}, Sub-instances: {}",
                sd.variables().size(), sd.getOps().size(),
                sd.getSameDiffFunctionInstances() != null ? sd.getSameDiffFunctionInstances().size() : 0);
        return sd;
    }

    /**
     * Helper to create Sub-instances Vector Offset for serializing nested SameDiff instances.
     * Recursively serializes each sub-instance's metadata using the same FlatBuffer format.
     */
    private static int createSubInstancesVector(SameDiff sameDiff, FlatBufferBuilder bufferBuilder,
                                                Set<String> largeArrayNamesToExcludeData,
                                                Set<String> smallArrayNamesToIncludeData) throws IOException {
        Map<String, SameDiff> subInstances = sameDiff.getSameDiffFunctionInstances();
        if (subInstances == null || subInstances.isEmpty()) {
            return 0; // Return 0 offset if no sub-instances
        }

        List<Integer> subInstanceOffsetsList = new ArrayList<>();

        // Sort sub-instances by key for deterministic order
        List<Map.Entry<String, SameDiff>> sortedSubInstances = new ArrayList<>(subInstances.entrySet());
        sortedSubInstances.sort(Map.Entry.comparingByKey());

        for (Map.Entry<String, SameDiff> entry : sortedSubInstances) {
            String subInstanceName = entry.getKey();
            SameDiff subInstance = entry.getValue();

            if (subInstanceName == null || subInstance == null) {
                log.warn("Skipping null sub-instance name or SameDiff object (Name: {}).", subInstanceName);
                continue;
            }

            log.info("Serializing sub-instance '{}' with {} variables and {} ops",
                    subInstanceName, subInstance.variables().size(), subInstance.getOps().size());

            try {
                // Create name offset
                int nameOffset = bufferBuilder.createString(subInstanceName);

                // Recursively serialize the sub-instance metadata
                // Note: Sub-instances typically contain only metadata, not large arrays
                Set<String> subLargeArrayNames = new HashSet<>();
                Set<String> subSmallArrayNames = new HashSet<>();

                // Classify arrays in sub-instance
                for (SDVariable var : subInstance.variables()) {
                    if ((var.getVariableType() == VariableType.VARIABLE || var.getVariableType() == VariableType.CONSTANT)
                            && var.getArr() != null && !var.getArr().isEmpty()) {
                        long sizeBytes = storedBytes(var.getArr());
                        if (sizeBytes >= APPEND_THRESHOLD_BYTES) {
                            subLargeArrayNames.add(var.name());
                        } else {
                            subSmallArrayNames.add(var.name());
                        }
                    }
                }

                // Serialize sub-instance metadata to a nested FlatBuffer
                ByteBuffer subInstanceBuffer = serializeMetadataFlatBuffer(subInstance, false, null,
                        subLargeArrayNames, subSmallArrayNames, Collections.emptyMap(),
                        Collections.emptyMap());

                if (subInstanceBuffer == null || subInstanceBuffer.remaining() == 0) {
                    log.warn("Failed to serialize sub-instance '{}' metadata. Skipping.", subInstanceName);
                    continue;
                }

                // Convert ByteBuffer to byte array for FlatBuffer vector
                byte[] subInstanceBytes = new byte[subInstanceBuffer.remaining()];
                subInstanceBuffer.get(subInstanceBytes);

                // Create the serialized data vector using the actual FlatBuffer method
                int serializedDataOffset = bufferBuilder.createByteVector(subInstanceBytes);

                // Create the SameDiffSubInstance table using actual FlatBuffer builder methods
                bufferBuilder.startTable(2);
                bufferBuilder.addOffset(0, nameOffset, 0);
                bufferBuilder.addOffset(1, serializedDataOffset, 0);
                int subInstanceTableOffset = bufferBuilder.endTable();

                subInstanceOffsetsList.add(subInstanceTableOffset);

                log.info("Successfully serialized sub-instance '{}' ({} bytes)",
                        subInstanceName, subInstanceBytes.length);

            } catch (Exception e) {
                log.error("Failed to serialize sub-instance '{}'. Skipping.", subInstanceName, e);
                // Continue with other sub-instances rather than failing completely
            }
        }

        if (subInstanceOffsetsList.isEmpty()) {
            log.info("No sub-instances were successfully serialized");
            return 0; // Return 0 if no sub-instances were successfully serialized
        }

        // Create the final vector containing offsets to all the sub-instance tables
        int[] finalSubInstanceOffsets = new int[subInstanceOffsetsList.size()];
        for (int i = 0; i < subInstanceOffsetsList.size(); i++) {
            finalSubInstanceOffsets[i] = subInstanceOffsetsList.get(i);
        }

        // Create vector using standard FlatBuffer builder methods
        bufferBuilder.startVector(4, finalSubInstanceOffsets.length, 4);
        for (int i = finalSubInstanceOffsets.length - 1; i >= 0; i--) {
            bufferBuilder.addOffset(finalSubInstanceOffsets[i]);
        }
        int subInstancesVectorOffset = bufferBuilder.endVector();

        log.info("Created sub-instances vector with {} entries", finalSubInstanceOffsets.length);
        return subInstancesVectorOffset;
    }

    /**
     * Helper to load appended raw data into the SameDiff variables using FileChannel.
     * Retrieves shape, dtype, AND ordering information from the provided FlatBuffers metadata buffer.
     *
     * @param targetSD       The SameDiff instance to populate (can be newly created or existing).
     * @param manifest       Map mapping variable names to {offset, length} in the file channel.
     * @param channel        FileChannel positioned at the start of the file (seeking will be done internally).
     * @param metadataBuffer ByteBuffer (positioned at 0, with limit=metadataLength) containing the
     * parsed FlatBuffers metadata for the entire shard. Must be Little Endian.
     * @throws IOException If reading fails or metadata is inconsistent.
     */
    private static void loadAppendedArrayData(
            @NonNull SameDiff targetSD,
            @NonNull Map<String, Pair<Long, Long>> manifest,
            @NonNull FileChannel channel,
            long baseOffset,
            long sliceSize,
            @NonNull ByteBuffer metadataBuffer // Used to look up metadata like order
    ) throws IOException {

        byte[] tempChunk = null; // Lazy init for fallback reading path
        // Ensure buffer is ready for reading from the start
        metadataBuffer.order(ByteOrder.LITTLE_ENDIAN); // FlatBuffers standard
        metadataBuffer.position(0); // Rewind buffer before parsing

        FlatGraph fg = null; // Will hold parsed metadata
        try {
            fg = FlatGraph.getRootAsFlatGraph(metadataBuffer); // Get root of metadata graph once
            if (fg == null) throw new IOException("Failed to get FlatGraph root from metadata ByteBuffer.");
        } catch (Exception e) {
            throw new IOException("Error parsing metadata FlatBuffer within loadAppendedArrayData", e);
        }

        // OPTIMIZATION: Build lookup map once instead of O(n) search per variable
        Map<String, FlatVariable> flatVarMap = buildFlatVariableMap(fg);
        final boolean legacyLayout = storesOrderingInByteOrder(fg);

        // OPTIMIZATION: Track buffers for streaming batch GPU sync (and host-primary eviction on CUDA
        // so loading multi-tens-of-GB models never holds 2x weight memory on unified-memory systems).
        final boolean evictPrimaryDuringLoad = shouldEvictPrimaryDuringLoad();
        List<SyncEntry> buffersToSync = new ArrayList<>();
        long[] syncTotals = new long[4]; // [syncedCount, evictedCount, evictedBytes, syncTimeMs]
        long pendingBatchBytes = 0L;

        long totalManifestBytes = 0L;
        for (Pair<Long, Long> span : manifest.values()) {
            if (span != null && span.getSecond() != null && span.getSecond() > 0L) {
                totalManifestBytes += span.getSecond();
            }
        }
        final int preadWorkers = parallelPreadWorkerCount();
        final boolean useParallelPread = preadWorkers > 1 && totalManifestBytes >= parallelPreadThresholdBytes;
        final ExecutorService preadExecutor = useParallelPread ? getParallelPreadExecutor(preadWorkers) : null;
        final List<Future<Void>> preadFutures = useParallelPread ? new ArrayList<>() : null;
        final List<PendingAppendedEntry> pendingEntries = useParallelPread ? new ArrayList<>(manifest.size()) : null;
        final int preadChunkCap = Math.max(64 * 1024, parallelPreadChunkBytes);
        ArrayBlockingQueue<ByteBuffer> oversizeBouncePool = null;

        log.info("Loading raw data for {} variables from manifest (optimized batch mode, parallelPread={}, workers={}).",
                manifest.size(), useParallelPread, useParallelPread ? preadWorkers : 1);
        long totalLoadStartTime = System.currentTimeMillis();

        for (Map.Entry<String, Pair<Long, Long>> entry : manifest.entrySet()) {
            String name = entry.getKey();
            long offset = entry.getValue().getFirst(); // Offset in the FileChannel where raw data starts
            long lengthBytes = entry.getValue().getSecond(); // Length of the raw data blob

            log.debug("Processing manifest entry: Var='{}', Offset={}, Length={}", name, offset, lengthBytes);

            // --- Check Variable Existence in Target SD ---
            if (!targetSD.hasVariable(name)) {
                log.error("FATAL: Manifest contains entry for variable '{}' but it was not found in the target SameDiff instance's graph structure. Cannot load data.", name);
                throw new IOException("Variable '" + name + "' from manifest not found in SameDiff graph structure.");
            }
            SDVariable var = targetSD.getVariable(name);
            if (var == null) {
                log.error("FATAL: targetSD.hasVariable(\"{}\") returned true, but targetSD.getVariable(\"{}\") returned null. Inconsistent state.", name, name);
                throw new IllegalStateException("Inconsistent variable state for '" + name + "' in target SameDiff.");
            }

            // --- Check if Data Already Loaded ---
            if (var.getArr() != null) {
                throw new IOException("Duplicate manifest entry: variable '" + name + "' already has an array in target SameDiff instance (Offset=" + offset + ", Length=" + lengthBytes + "). This indicates corrupted save data or a serialization bug.");
            }

            // --- Get Metadata from SDVariable AND FlatVariable ---
            DataType dtype = var.dataType();
            long[] shape = var.getShape();
            char order = 'c'; // Default to 'c'
            ByteOrder payloadByteOrder = ByteOrder.nativeOrder();

            // OPTIMIZATION: Use prebuilt map for O(1) lookup instead of O(n) search
            FlatVariable fv = flatVarMap.get(name);
            if (fv != null) {
                DataType fbDtype = FlatBuffersMapper.getDataTypeFromByte(fv.dtype());
                if (dtype != null && dtype != DataType.UNKNOWN && fbDtype != dtype) {
                    log.debug("DataType mismatch for '{}': Target SD has {}, Shard Metadata has {}. Using Target SD type.", name, dtype, fbDtype);
                } else if (dtype == null || dtype == DataType.UNKNOWN) {
                    dtype = fbDtype;
                }

                // Shape check
                long[] fbShape = null;
                if (fv.shapeLength() > 0) {
                    fbShape = new long[fv.shapeLength()];
                    for (int j = 0; j < fbShape.length; j++) fbShape[j] = fv.shape(j);
                }
                if (shape != null && fbShape != null && !Arrays.equals(shape, fbShape)) {
                    log.error("Shape mismatch for '{}': Target SD has {}, Shard Metadata has {}.", name, Arrays.toString(shape), Arrays.toString(fbShape));
                    throw new IOException("Shape mismatch in metadata for variable '" + name + "'.");
                } else if (shape == null && fbShape != null) {
                    shape = fbShape;
                }

                // Payload layout (storesOrderingInByteOrder): its ordering and its byte order
                FlatArray fa = fv.ndarray();
                if (fa != null) {
                    order = storedOrdering(fa, legacyLayout);
                    payloadByteOrder = storedByteOrder(fa, legacyLayout);
                }
            } else {
                log.debug("FlatVariable metadata missing for manifested variable '{}'. Using default 'c' order.", name);
            }
            // --- End Metadata Determination ---

            // --- Validate Metadata and Manifest Length ---
            if (dtype == null || dtype == DataType.UNKNOWN) {
                log.error("FATAL: Could not determine DataType for appended var '{}'. Skipping.", name);
                throw new IOException("Unknown DataType for variable '" + name + "'.");
            }
            if (shape == null) {
                log.error("FATAL: Could not determine Shape for appended var '{}'. Skipping.", name);
                throw new IOException("Unknown Shape for variable '" + name + "'.");
            }
            if (lengthBytes <= 0) {
                // Allow loading of empty arrays if shape implies 0 elements
                long expectedElements = ArrayUtil.prodLong(shape);
                if (expectedElements == 0 && lengthBytes == 0) {
                    log.warn("Manifest entry for '{}' has zero length, and shape {} implies zero elements. Will create empty array.", name, Arrays.toString(shape));
                } else {
                    log.error("FATAL: Invalid zero/negative manifest length ({}) for appended var '{}' with non-empty shape {}. Skipping.", lengthBytes, name, Arrays.toString(shape));
                    throw new IOException("Invalid manifest length for variable '" + name + "'.");
                }
            }

            if (dtype == DataType.COMPRESSED) {
                log.error("FATAL: Append loading for type {} for variable '{}' is not supported. Skipping.", dtype, name);
                throw new UnsupportedOperationException("Append loading not supported for DataType " + dtype);
            }
            // String storage is variable-length: its own offset header must describe exactly the appended bytes,
            // which stringArrayFromStorage checks when it rebuilds the array.
            final boolean isString = StringStorage.isStringType(dtype);
            long expectedElements = ArrayUtil.prodLong(shape);
            if (!isString) {
                int elementSize = dtype.width();
                if (elementSize <= 0) {
                    log.error("FATAL: Invalid element size {} for dtype {} of variable '{}'. Skipping.", elementSize, dtype, name);
                    throw new ND4JUnknownDataTypeException("Invalid element size for DataType " + dtype);
                }

                if (expectedElements < 0) { // Shape overflow
                    log.warn("Shape {} for var '{}' overflows long. Cannot verify manifest length {}. Proceeding with caution.", Arrays.toString(shape), name, lengthBytes);
                } else {
                    long expectedLengthBytes = expectedElements * elementSize;
                    if (lengthBytes != expectedLengthBytes) {
                        log.error("FATAL: Manifest length mismatch for var '{}'. Manifest: {}, Calculated from Shape*Dtype: {}. (Shape: {}, DType: {}). Skipping.",
                                name, lengthBytes, expectedLengthBytes, Arrays.toString(shape), dtype);
                        throw new IOException("Manifest length mismatch for variable '" + name + "'.");
                    }
                }
            }


            log.debug("Preparing to load {} bytes for variable '{}' (dtype={}, shape={}, order={}) from file offset {}",
                    lengthBytes, name, dtype, Arrays.toString(shape), order, offset);

            boolean fileBackedMode = Boolean.TRUE.equals(FILE_BACKED_CPU_LOAD.get());
            MmapSpilloverLoadState spilloverState = MMAP_SPILLOVER_STATE.get();
            boolean nativeOrderMatch = payloadByteOrder == null || payloadByteOrder.equals(ByteOrder.nativeOrder());
            boolean spillToMmap = !isString && nativeOrderMatch && spilloverState != null
                    && spilloverState.shouldSpillToMmap(lengthBytes);
            boolean mapped = !isString && nativeOrderMatch && (
                    spillToMmap || (fileBackedMode && lengthBytes >= 4L * 1024 * 1024 && lengthBytes <= Integer.MAX_VALUE));
            if (offset < 0 || lengthBytes < 0 || offset > sliceSize
                    || lengthBytes > sliceSize - offset) {
                throw new IOException("Appended tensor range outside shard: " + name);
            }
            final long fileOffset = baseOffset + offset;
            // --- Create Target Array ---
            INDArray resultArr = null;
            DataBuffer targetBuffer = null;
            try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                // Handle case of empty array creation
                if (lengthBytes == 0 && expectedElements == 0) {
                    resultArr = Nd4j.create(dtype, shape, Nd4j.getStrides(shape, order), order);
                } else if (mapped) {
                    // Use READ_ONLY for mmap spillover (works on read-only model files, zero VRAM, CPU-owned)
                    // and PRIVATE copy-on-write for writable SDZ file-backed CPU loads.
                    FileChannel.MapMode mapMode = fileBackedMode
                            ? FileChannel.MapMode.PRIVATE
                            : FileChannel.MapMode.READ_ONLY;
                    resultArr = MmapWeightLoader.mapTensor(channel, fileOffset, shape, dtype, order, mapMode);
                } else if (isString) {
                    // Read the whole storage and rebuild the string buffer from it.
                    ByteBuffer storage = ByteBuffer.allocate(Math.toIntExact(lengthBytes));
                    readFully(channel, storage, fileOffset, "string storage for " + name);
                    resultArr = stringArrayFromStorage(storage.array(), expectedElements, shape, dtype,
                            payloadByteOrder);
                } else if (lengthBytes > 0) {
                    resultArr = Nd4j.createUninitialized(dtype, shape, order);
                }

                if (resultArr == null)
                    throw new IOException("Nd4j.createUninitialized/create returned null for " + name);
                targetBuffer = resultArr.data();
                if (targetBuffer == null && lengthBytes > 0)
                    throw new IOException("Target DataBuffer is null for " + name);

                log.debug("Created INDArray for '{}': shape={}, length={}", name, Arrays.toString(resultArr.shape()), resultArr.length());

            } catch (Exception e) {
                log.error("FATAL: Failed to create INDArray for {}", name, e);
                throw new IOException("Failed to create INDArray for " + name, e);
            }

            // --- Read Data From Channel into Array Buffer ---
            // Freshly allocated uninitialized CUDA buffers start device-authoritative with no
            // host backing yet. Because the read below overwrites 100% of the buffer from the
            // shard file, tag HOST before asNio()/pointer() so lazyAllocateHostPointer() calls
            // dbAllocatePrimaryBuffer() instead of dbForceSyncToPrimary() (which otherwise does
            // a synchronous D2H copy of the entire uninitialized device allocation — e.g. 53 GB
            // on Muse-30B / 19.5 GB on Gemma-4-31B — immediately before overwriting every byte).
            if (lengthBytes > 0 && !mapped && !isString && targetBuffer != null
                    && resultArr.offset() == 0
                    && lengthBytes == targetBuffer.length() * targetBuffer.getElementSize()) {
                Nd4j.getAffinityManager().tagLocation(targetBuffer, AffinityManager.Location.HOST);
            }
            // Skip reading if array is empty
            if (useParallelPread) {
                if (lengthBytes > 0 && !mapped && !isString) {
                    long arrayOffsetBytes = resultArr.offset() * targetBuffer.getElementSize();
                    ByteBuffer targetNio = targetBuffer.asNio();
                    final long directNioCap = Math.min((long) Integer.MAX_VALUE, parallelPreadDirectNioMaxBytes);
                    if (targetNio != null && lengthBytes <= directNioCap
                            && arrayOffsetBytes <= Integer.MAX_VALUE
                            && (arrayOffsetBytes + lengthBytes) <= Integer.MAX_VALUE) {
                        for (long cOff = 0; cOff < lengthBytes; cOff += preadChunkCap) {
                            int cLen = (int) Math.min(preadChunkCap, lengthBytes - cOff);
                            ByteBuffer slice = targetNio.duplicate();
                            slice.order(ByteOrder.nativeOrder());
                            slice.position((int) (arrayOffsetBytes + cOff));
                            slice.limit((int) (arrayOffsetBytes + cOff + cLen));
                            final long chunkFilePos = fileOffset + cOff;
                            final String label = name;
                            preadFutures.add(preadExecutor.submit((Callable<Void>) () -> {
                                preadFully(channel, slice, chunkFilePos, label);
                                return null;
                            }));
                        }
                    } else {
                        final Pointer targetPointer = targetBuffer.pointer();
                        if (targetPointer == null || targetPointer.isNull()) {
                            throw new IOException("Cannot get native pointer for parallel chunked copy for variable '" + name + "'.");
                        }
                        final int oversizeChunkCap = Math.min(RAW_IO_CHUNK_SIZE_BYTES, preadChunkCap);
                        if (oversizeBouncePool == null) {
                            oversizeBouncePool = new ArrayBlockingQueue<>(preadWorkers);
                            for (int wi = 0; wi < preadWorkers; wi++) {
                                oversizeBouncePool.add(ByteBuffer.allocateDirect(oversizeChunkCap));
                            }
                        }
                        final ArrayBlockingQueue<ByteBuffer> poolRef = oversizeBouncePool;
                        for (long cOff = 0; cOff < lengthBytes; cOff += oversizeChunkCap) {
                            final int cLen = (int) Math.min(oversizeChunkCap, lengthBytes - cOff);
                            final long chunkFilePos = fileOffset + cOff;
                            final long dstOffset = arrayOffsetBytes + cOff;
                            final String label = name;
                            preadFutures.add(preadExecutor.submit((Callable<Void>) () -> {
                                ByteBuffer bounce;
                                try {
                                    bounce = poolRef.take();
                                } catch (InterruptedException ie) {
                                    Thread.currentThread().interrupt();
                                    throw new IOException("Interrupted waiting for pread bounce buffer for '" + label + "'", ie);
                                }
                                try {
                                    bounce.clear();
                                    bounce.limit(cLen);
                                    preadFully(channel, bounce, chunkFilePos, label);
                                    // Rewind bounce to position=0 before wrapping in BytePointer — otherwise
                                    // new BytePointer(bounce) starts at bounce.position()==cLen (past the buffer!).
                                    bounce.flip();
                                    BytePointer srcPtr = new BytePointer(bounce);
                                    BytePointer dstPtr = new BytePointer(targetPointer);
                                    dstPtr.position(dstOffset);
                                    Pointer.memcpy(dstPtr, srcPtr, cLen);
                                } finally {
                                    poolRef.offer(bounce);
                                }
                                return null;
                            }));
                        }
                    }
                }
                boolean evictable = !mapped && !isString && targetBuffer != null && !resultArr.isView()
                        && resultArr.offset() == 0 && !targetBuffer.isAttached();
                pendingEntries.add(new PendingAppendedEntry(
                        name, resultArr, targetBuffer, dtype, lengthBytes, isString, payloadByteOrder, evictable));
                pendingBatchBytes += lengthBytes;
                if (evictPrimaryDuringLoad && pendingBatchBytes >= STREAM_EVICT_BATCH_BYTES) {
                    drainParallelPreadBatch(targetSD, preadFutures, pendingEntries, buffersToSync);
                    flushBuffersToSpecial(buffersToSync, true, syncTotals);
                    pendingBatchBytes = 0L;
                }
                continue;
            }
            if (lengthBytes > 0 && !mapped && !isString) {
                long arrayOffsetBytes = resultArr.offset() * targetBuffer.getElementSize(); // Offset within the DataBuffer

                try {
                    channel.position(fileOffset); // Position channel to where blob starts

                    ByteBuffer targetNio = targetBuffer.asNio();
                    if (targetNio != null && lengthBytes <= Integer.MAX_VALUE && arrayOffsetBytes <= Integer.MAX_VALUE && (arrayOffsetBytes + lengthBytes) <= Integer.MAX_VALUE) {
                        // --- Direct NIO Read Path ---
                        targetNio.order(ByteOrder.nativeOrder()); // Ensure native order for direct memory access
                        targetNio.position((int) arrayOffsetBytes);
                        targetNio.limit((int) (arrayOffsetBytes + lengthBytes));
                        long totalRead = 0;
                        long startReadTime = System.currentTimeMillis();
                        while (totalRead < lengthBytes) {
                            int readBytes = channel.read(targetNio);
                            if (readBytes == -1) {
                                log.error("FATAL: EOFException encountered while reading data for '{}'. Expected {} bytes, read {} bytes.", name, lengthBytes, totalRead);
                                throw new EOFException("EOF encountered while reading data for variable '" + name + "' at offset " + offset);
                            }
                            totalRead += readBytes;
                            if (readBytes == 0) { // Avoid busy spin; yield or sleep briefly
                                try {
                                    Thread.sleep(1);
                                } catch (InterruptedException ie) {
                                    Thread.currentThread().interrupt();
                                    throw new IOException("Read interrupted", ie);
                                }
                            }
                            // Optional: Add timeout check
                            if (System.currentTimeMillis() - startReadTime > 300000) { // 5 min timeout per array? Adjust as needed
                                log.error("FATAL: Read timeout (>5min) while reading data for '{}'. Expected {} bytes, read {} bytes.", name, lengthBytes, totalRead);
                                throw new IOException("Read timeout for variable '" + name + "'.");
                            }
                        }
                        long endReadTime = System.currentTimeMillis();
                        if (totalRead != lengthBytes) { // Should be caught by EOF, but double-check
                            log.error("FATAL: Direct NIO read incomplete for '{}'. Expected {}, Read {}.", name, lengthBytes, totalRead);
                            throw new IOException("Direct NIO read incomplete for variable '" + name + "'.");
                        }
                        log.debug("Direct NIO read for '{}' ({} bytes in {} ms).", name, totalRead, endReadTime - startReadTime);
                        // --- End Direct NIO Read Path ---
                    } else {
                        // --- Direct Chunked Read Path (arrays > 2GB or non-NIO buffers) ---
                        // Reuse a single direct ByteBuffer + zero-copy BytePointer wrapper so FileChannel.read
                        // avoids JVM heap bounce buffers and per-chunk BytePointer native alloc/copy/free.
                        log.info("Using direct chunked read for '{}' ({} bytes).", name, lengthBytes);

                        long bytesReadCount = 0;
                        long targetBufferWriteOffsetBytes = arrayOffsetBytes;
                        Pointer targetPointer = targetBuffer.pointer();
                        if (targetPointer == null || targetPointer.isNull()) {
                            log.error("FATAL: Cannot get native pointer for target DataBuffer of variable '{}'. Cannot use chunked copy.", name);
                            throw new IOException("Cannot get native pointer for chunked copy for variable '" + name + "'.");
                        }

                        int chunkCap = (int) Math.min(RAW_IO_CHUNK_SIZE_BYTES, lengthBytes);
                        ByteBuffer directChunk = ByteBuffer.allocateDirect(chunkCap);
                        BytePointer directChunkPtr = new BytePointer(directChunk);
                        BytePointer targetWritePtr = new BytePointer(targetPointer);

                        long startReadTime = System.currentTimeMillis();
                        while (bytesReadCount < lengthBytes) {
                            int toRead = (int) Math.min(chunkCap, lengthBytes - bytesReadCount);
                            directChunk.clear();
                            directChunk.limit(toRead);
                            int actuallyRead = 0;
                            long loopStartTime = System.currentTimeMillis();
                            while (directChunk.hasRemaining()) {
                                int chunkReadBytes = channel.read(directChunk);
                                if (chunkReadBytes == -1) {
                                    log.error("FATAL: EOFException encountered during chunked read for '{}'. Expected {} bytes, read {} bytes.", name, lengthBytes, bytesReadCount + actuallyRead);
                                    throw new EOFException("EOF encountered during chunked read for variable '" + name + "'.");
                                }
                                actuallyRead += chunkReadBytes;
                                if (chunkReadBytes == 0) {
                                    try {
                                        Thread.sleep(1);
                                    } catch (InterruptedException ie) {
                                        Thread.currentThread().interrupt();
                                        throw new IOException("Read interrupted", ie);
                                    }
                                }
                                if (System.currentTimeMillis() - loopStartTime > 120000) {
                                    log.error("FATAL: Read timeout (>2min) while reading chunk for '{}'. Expected {} bytes in chunk, read {}.", name, toRead, actuallyRead);
                                    throw new IOException("Read timeout during chunk read for variable '" + name + "'.");
                                }
                            }
                            if (actuallyRead == 0 && bytesReadCount < lengthBytes) {
                                log.warn("Chunk read returned 0 bytes unexpectedly for '{}'. Retrying.", name);
                                continue;
                            }

                            targetWritePtr.position(targetBufferWriteOffsetBytes);
                            Pointer.memcpy(targetWritePtr, directChunkPtr, actuallyRead);
                            bytesReadCount += actuallyRead;
                            targetBufferWriteOffsetBytes += actuallyRead;

                            if (System.currentTimeMillis() - startReadTime > 600000) {
                                log.error("FATAL: Read timeout (>10min) during chunked read for '{}'. Expected {} bytes, read {} bytes.", name, lengthBytes, bytesReadCount);
                                throw new IOException("Overall read timeout during chunked read for variable '" + name + "'.");
                            }
                        }
                        long endReadTime = System.currentTimeMillis();
                        if (bytesReadCount != lengthBytes) {
                            log.error("FATAL: Chunked read incomplete for '{}'. Expected {}, Read {}.", name, lengthBytes, bytesReadCount);
                            throw new IOException("Chunked read incomplete for variable '" + name + "'.");
                        }
                        log.info("Direct chunked read for '{}' ({} bytes in {} ms).", name, bytesReadCount, endReadTime - startReadTime);
                        // --- End Direct Chunked Read Path ---
                    }
                } catch (IOException e) {
                    log.error("FATAL: IOException during raw data read for variable '{}' at offset {}", name, offset, e);
                    throw e; // Re-throw IOExceptions
                } catch (Exception e) {
                    log.error("FATAL: Unexpected error during raw data read for variable '{}'", name, e);
                    throw new IOException("Failed loading raw data for variable '" + name + "'", e);
                }
            } else {
                log.debug("Skipping data reading for empty array '{}'", name);
            }

            boolean evictable = !mapped && !isString && targetBuffer != null && !resultArr.isView()
                    && resultArr.offset() == 0 && !targetBuffer.isAttached();
            finalizeLoadedAppendedEntry(targetSD, buffersToSync, name, resultArr, targetBuffer,
                    dtype, lengthBytes, isString, payloadByteOrder, evictable);
            pendingBatchBytes += lengthBytes;
            if (evictPrimaryDuringLoad && pendingBatchBytes >= STREAM_EVICT_BATCH_BYTES) {
                flushBuffersToSpecial(buffersToSync, true, syncTotals);
                pendingBatchBytes = 0L;
            }

        } // End loop through manifest entries

        if (useParallelPread && !pendingEntries.isEmpty()) {
            drainParallelPreadBatch(targetSD, preadFutures, pendingEntries, buffersToSync);
        }

        // Flush any remaining synced buffers for this shard.
        if (!buffersToSync.isEmpty()) {
            flushBuffersToSpecial(buffersToSync, evictPrimaryDuringLoad, syncTotals);
        }
        if (syncTotals[0] > 0) {
            log.info("Batch GPU sync completed in {} ms for {} buffers (evicted {} host primary copies, {} MB)",
                    syncTotals[3], syncTotals[0], syncTotals[1], syncTotals[2] / (1024L * 1024L));
        }

        long totalLoadTime = System.currentTimeMillis() - totalLoadStartTime;
        log.info("Finished loading {} arrays from manifest in {} ms ({} ms avg per array)",
                manifest.size(), totalLoadTime, manifest.size() > 0 ? totalLoadTime / manifest.size() : 0);
    }

    private static void drainParallelPreadBatch(
            SameDiff targetSD,
            List<Future<Void>> preadFutures,
            List<PendingAppendedEntry> pendingEntries,
            List<SyncEntry> buffersToSync) throws IOException {
        IOException firstError = null;
        for (Future<Void> f : preadFutures) {
            try {
                f.get();
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
                if (firstError == null) {
                    firstError = new IOException("Interrupted during parallel pread of appended array data", ie);
                }
            } catch (ExecutionException ee) {
                Throwable cause = ee.getCause();
                if (firstError == null) {
                    firstError = (cause instanceof IOException)
                            ? (IOException) cause
                            : new IOException("Failed during parallel pread of appended array data", cause);
                }
            }
        }
        if (firstError != null) {
            for (Future<Void> f : preadFutures) {
                f.cancel(true);
            }
            throw firstError;
        }
        preadFutures.clear();
        for (PendingAppendedEntry pending : pendingEntries) {
            finalizeLoadedAppendedEntry(targetSD, buffersToSync, pending.name, pending.resultArr,
                    pending.targetBuffer, pending.dtype, pending.lengthBytes, pending.isString,
                    pending.payloadByteOrder, pending.evictable);
        }
        pendingEntries.clear();
    }

    private static void flushBuffersToSpecial(
            List<SyncEntry> buffersToSync,
            boolean evictPrimary,
            long[] syncTotals) {
        if (buffersToSync.isEmpty()) {
            return;
        }
        long syncStartTime = System.currentTimeMillis();
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        for (SyncEntry entry : buffersToSync) {
            DataBuffer buffer = entry.buffer;
            OpaqueDataBuffer opaqueBuffer = buffer.opaqueBuffer();
            if (opaqueBuffer != null) {
                nativeOps.dbSyncToSpecial(opaqueBuffer);
                syncTotals[0]++;
                if (evictPrimary && entry.evictable && entry.lengthBytes >= STREAM_EVICT_PRIMARY_MIN_BYTES) {
                    if (buffer.evictHostCopyAfterDeviceSync()) {
                        syncTotals[1]++;
                        syncTotals[2] += entry.lengthBytes;
                    }
                }
            }
        }
        syncTotals[3] += (System.currentTimeMillis() - syncStartTime);
        buffersToSync.clear();
    }

    private static void finalizeLoadedAppendedEntry(
            SameDiff targetSD,
            List<SyncEntry> buffersToSync,
            String name,
            INDArray resultArr,
            DataBuffer targetBuffer,
            DataType dtype,
            long lengthBytes,
            boolean isString,
            ByteOrder payloadByteOrder,
            boolean evictable) throws IOException {
        // A payload stored in the other byte order has each element's bytes reversed into this host's order.
        // A mapped load writes its private copy-on-write mapping, never the file. String storage was decoded in
        // its stored byte order by stringArrayFromStorage.
        if (lengthBytes > 0 && targetBuffer != null && !isString && dtype.width() > 1
                && !payloadByteOrder.equals(ByteOrder.nativeOrder())) {
            swapElementBytes(targetBuffer.pointer(), resultArr.offset() * targetBuffer.getElementSize(),
                    lengthBytes, dtype.width());
        }

        // OPTIMIZATION: Mark host buffer as written but DEFER sync to end of batch.
        if (lengthBytes > 0 && targetBuffer != null) {
            OpaqueDataBuffer opaqueBuffer = targetBuffer.opaqueBuffer();
            if (opaqueBuffer != null) {
                NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                nativeOps.dbTickHostWrite(opaqueBuffer);
                buffersToSync.add(new SyncEntry(targetBuffer, lengthBytes, evictable));
            }
        }

        // --- Associate Array with SameDiff Instance ---
        log.debug("Associating loaded array with variable '{}' in target SameDiff instance.", name);
        try {
            resultArr = Nd4j.getDeallocatorService().registerPendingConstant(resultArr);
            try {
                if (resultArr.data() != null) {
                    resultArr.data().setConstant(true);
                }
                if (resultArr.shapeInfoDataBuffer() != null) {
                    resultArr.shapeInfoDataBuffer().setConstant(true);
                }
                resultArr.setCloseable(false);
            } finally {
                Nd4j.getDeallocatorService().releasePendingConstant(resultArr);
            }
            targetSD.setArrayForVariable(name, resultArr);

            INDArray checkArr = targetSD.getArrForVarName(name);
            if (checkArr == null) {
                throw new IllegalStateException("Verification failed: Array is null after setting for variable '" + name + "'.");
            }
            log.debug("Loaded and associated array for variable '{}'.", name);
        } catch (Exception e) {
            log.error("FATAL: Error during array association or verification for variable '{}'", name, e);
            throw new IOException("Failed to associate or verify array for variable '" + name + "'", e);
        }
    }


    /**
     * Builds a lookup map from variable names to FlatVariable objects for O(1) access.
     * This is much faster than linear search when loading many variables.
     *
     * @param fg The parsed FlatGraph object.
     * @return Map from variable name to FlatVariable, or empty map if fg is null.
     */
    private static Map<String, FlatVariable> buildFlatVariableMap(FlatGraph fg) {
        if (fg == null) return Collections.emptyMap();

        int numVars = fg.variablesLength();
        Map<String, FlatVariable> map = new HashMap<>(numVars);

        for (int i = 0; i < numVars; i++) {
            FlatVariable fv = fg.variables(i);
            if (fv != null) {
                String varName = fv.name();
                if (varName != null && !varName.isEmpty()) {
                    map.put(varName, fv);
                }
            }
        }

        log.debug("Built FlatVariable lookup map with {} entries", map.size());
        return map;
    }

    /**
     * Helper to find FlatVariable metadata within a FlatGraph structure.
     *
     * @param fg   The parsed FlatGraph object.
     * @param name The name of the variable to find.
     * @return The FlatVariable object, or null if not found.
     */
    private static FlatVariable findFlatVariableMeta(FlatGraph fg, String name) {
        if (fg == null || name == null) return null;

        log.debug("FIND_META: Looking for '{}' in FlatGraph with {} variables", name, fg.variablesLength());

        // Iterate through the variables vector in the FlatGraph
        for (int i = 0; i < fg.variablesLength(); i++) {
            FlatVariable fv = fg.variables(i); // Access variable at index i
            if (fv != null) {
                String varName = fv.name();
                if (name.equals(varName)) {
                    log.debug("FIND_META: Found match for '{}' at index {}", name, i);
                    return fv; // Found the matching variable metadata
                }
            }
        }

        log.warn("FIND_META: Variable '{}' NOT FOUND in FlatGraph with {} variables", name, fg.variablesLength());
        return null; // Not found
    }


    private static ByteBuffer serializeMetadataFlatBuffer(
            @NonNull SameDiff sameDiff,
            boolean saveUpdaterState,
            Map<String, String> metadata,
            @NonNull Set<String> largeArrayNamesToExcludeData,
            @NonNull Set<String> smallArrayNamesToIncludeData,
            @NonNull Map<String, Pair<Long, Long>> appendedDataOffsets,
            @NonNull Map<String, INDArray> appendedArrays) throws IOException {

        ExecutorConfiguration configuration = ExecutorConfiguration.builder().outputMode(OutputMode.VARIABLE_SPACE)
                .executionMode(org.nd4j.autodiff.execution.conf.ExecutionMode.SEQUENTIAL)
                .profilingMode(OpExecutioner.ProfilingMode.DISABLED)
                .build();
        Map<String, String> mergedMetadata = enrichMetadata(metadata);
        mergedMetadata.put(META_ND4J_FORMAT_TYPE, FORMAT_TYPE_APPENDED);
        mergedMetadata.put(META_ND4J_FORMAT_VERSION, String.valueOf(ARRAY_LAYOUT_VERSION));
        FlatBufferBuilder bufferBuilder = new FlatBufferBuilder(1 * 1024 * 1024);

        int metadataKeysOffset = 0, metadataValuesOffset = 0;
        if (mergedMetadata != null && !mergedMetadata.isEmpty()) {
            int[] keyOffsets = new int[mergedMetadata.size()];
            int[] valOffsets = new int[mergedMetadata.size()];
            int i = 0;
            List<Map.Entry<String, String>> sortedMeta = new ArrayList<>(mergedMetadata.entrySet());
            sortedMeta.sort(Map.Entry.comparingByKey());
            for (Map.Entry<String, String> entry : sortedMeta) {
                keyOffsets[i] = bufferBuilder.createString(entry.getKey());
                valOffsets[i] = bufferBuilder.createString(entry.getValue() == null ? "" : entry.getValue());
                i++;
            }
            metadataKeysOffset = FlatGraph.createMetadataKeysVector(bufferBuilder, keyOffsets);
            metadataValuesOffset = FlatGraph.createMetadataValuesVector(bufferBuilder, valOffsets);
        }

        val flatVariables = new ArrayList<Integer>();
        val variableListForOps = new ArrayList<>(sameDiff.variables());
        val reverseMap = new LinkedHashMap<String, Integer>();
        val idxForOps = new IdentityHashMap<DifferentialFunction, Integer>();
        val idCounter = new AtomicInteger(0);

        log.info("Starting variable iteration for metadata FB ({} vars in this instance)", sameDiff.variables().size());

        //  Create comprehensive set of all variable names that need metadata ***
        Set<String> allVarNames = new LinkedHashSet<>(); // Use LinkedHashSet to preserve order

        // Add variables from the original SameDiff instance
        for (SDVariable var : variableListForOps) {
            if (var.name() != null) allVarNames.add(var.name());
        }

        // Add variables that have large arrays to exclude (will be in manifest)
        allVarNames.addAll(largeArrayNamesToExcludeData);

        // Add variables that have small arrays to include inline
        allVarNames.addAll(smallArrayNamesToIncludeData);

        log.info("Total variables to serialize: {} (original: {}, large: {}, small: {})",
                allVarNames.size(), variableListForOps.size(), largeArrayNamesToExcludeData.size(), smallArrayNamesToIncludeData.size());

        log.debug("Large array names for metadata: {}", largeArrayNamesToExcludeData);
        log.debug("Small array names for metadata: {}", smallArrayNamesToIncludeData);
        log.debug("All variable names to process: {}", allVarNames);
        Map<String, SDVariable> varByName = new HashMap<>(variableListForOps.size() * 2);
        for (SDVariable v : variableListForOps) {
            if (v != null && v.name() != null) {
                varByName.put(v.name(), v);
            }
        }
        //  Iterate over ALL variable names, not just variableListForOps ***
        for (String varName : allVarNames) {
            if (varName == null) continue;

            SDVariable variable = varByName.get(varName);

            if (variable == null) {
                log.warn("Variable '{}' not found in variableListForOps but required for serialization. Creating stub.", varName);
                variable = new SDVariable(varName, VariableType.VARIABLE, sameDiff, new long[]{1}, DataType.FLOAT);
                // Ensure the variable is properly added to SameDiff
                sameDiff.addVariable(variable);
            }

            if (variable.getVariableType() == VariableType.SEQUENCE) continue;

            Variable vMeta = sameDiff.getVariables().get(varName);
            if (vMeta == null) {
                log.warn("Internal metadata missing for variable '{}'. Creating minimal metadata for serialization.", varName);
                vMeta = Variable.builder()
                        .name(varName)
                        .variable(variable)
                        .build();
                sameDiff.getVariables().put(varName, vMeta);
            }

            int varIdx;
            int outputNum = 0;
            String producingOpName = vMeta.getOutputOfOp();
            DifferentialFunction producingOpFunc = null;
            if (producingOpName != null && sameDiff.getOps().containsKey(producingOpName)) {
                producingOpFunc = sameDiff.getOps().get(producingOpName).getOp();
            }
            if (producingOpFunc != null) {
                if (!idxForOps.containsKey(producingOpFunc)) {
                    varIdx = idCounter.incrementAndGet();
                    idxForOps.put(producingOpFunc, varIdx);
                } else {
                    varIdx = idxForOps.get(producingOpFunc);
                }
                // Use SameDiffOp metadata (authoritative) instead of op.outputVariablesNames()
                // which can return stale/empty arrays for multi-output ops like CausalConv1d,
                // causing all outputs to fall back to outputNum=0 and collide during restore.
                SameDiffOp producingSdo = sameDiff.getOps().get(producingOpName);
                List<String> sdoOutputs = producingSdo != null ? producingSdo.getOutputsOfOp() : null;
                if (sdoOutputs != null && !sdoOutputs.isEmpty()) {
                    outputNum = sdoOutputs.indexOf(varName);
                    if (outputNum < 0) outputNum = 0;
                } else {
                    String[] outNames = producingOpFunc.outputVariablesNames();
                    outputNum = ArrayUtil.indexOf(outNames, varName);
                    if (outputNum < 0) outputNum = 0;
                }
            } else {
                varIdx = idCounter.incrementAndGet();
                outputNum = 0;
            }
            reverseMap.put(varName, varIdx);

            int shapeOffset = 0;
            int nameOffset = bufferBuilder.createString(varName);
            int arrayOffset = 0;
            int idOffset = IntPair.createIntPair(bufferBuilder, varIdx, outputNum);
            byte varTypeByte = FlatBuffersMapper.toVarType(variable.getVariableType());
            INDArray appendedArray = appendedArrays.get(varName);
            DataType dtype = variable.dataType();
            if (dtype == DataType.UNKNOWN && variable.getArr() != null)
                dtype = variable.getArr().dataType();
            if (dtype == DataType.UNKNOWN && appendedArray != null)
                dtype = appendedArray.dataType();
            if (dtype == DataType.UNKNOWN)
                dtype = DataType.FLOAT;
            byte dtypeByte = FlatBuffersMapper.getDataTypeAsByte(dtype);
            long[] shape = variable.getShape();
            // Fall back to actual array shape if SDVariable metadata doesn't have it
            // (e.g., after optimizer replaces array data without updating variable metadata).
            // Variable-only shards deliberately keep metadata stubs without associated
            // arrays, so consult the externally appended array as the second source.
            if (shape == null && variable.getArr() != null && !variable.getArr().isEmpty()) {
                shape = variable.getArr().shape();
            }
            if (shape == null && appendedArray != null && !appendedArray.isEmpty()) {
                shape = appendedArray.shape();
            }
            if (shape != null) shapeOffset = FlatVariable.createShapeVector(bufferBuilder, shape);

            // Serialize inline data only for variables marked for small inline inclusion
            // Note: Empty arrays (like attention masks) ARE serialized - serializeSmallNdArrayToFlatBuffer handles them
            if (smallArrayNamesToIncludeData.contains(varName)) {
                INDArray arr = variable.getArr();
                if (arr != null) {
                    try {
                        arrayOffset = serializeSmallNdArrayToFlatBuffer(arr, bufferBuilder);
                        log.info("Serialized small array inline for '{}' (empty={}), offset={}", varName, arr.isEmpty(), arrayOffset);
                    } catch (Exception e) {
                        log.warn("Error serializing small array inline for '{}'.", varName, e);
                        arrayOffset = 0;
                    }
                } else {
                    arrayOffset = 0;
                }
            } else if (largeArrayNamesToExcludeData.contains(varName) && appendedDataOffsets.containsKey(varName)) {
                // Large array: create a FlatArray stub with the appended data offset/length
                // so C++ can locate the raw data in the SDNB file without parsing the Java manifest.
                Pair<Long, Long> offsetAndLen = appendedDataOffsets.get(varName);
                long appendOffset = offsetAndLen.getFirst();
                long appendLength = offsetAndLen.getSecond();
                if (appendedArray != null && shape != null && appendLength > 0) {
                    int faShapeOffset = FlatArray.createShapeVector(bufferBuilder, shape);
                    byte faDtype = FlatBuffersMapper.getDataTypeAsByte(appendedArray.dataType());
                    // The payload's byte order (ARRAY_LAYOUT_VERSION); string storage holds the host byte order too.
                    byte faOrder = FlatBuffersMapper.getOrderAsByte();
                    arrayOffset = FlatArray.createFlatArray(bufferBuilder,
                            faShapeOffset, 0, faDtype, faOrder,
                            0, appendLength, 0, false,
                            appendOffset, appendLength);
                    log.debug("Created FlatArray stub for appended '{}': relativeOffset={}, length={}", varName, appendOffset, appendLength);
                } else {
                    log.warn("Cannot create native FlatArray descriptor for appended '{}': array={}, shape={}, length={}",
                            varName, appendedArray != null, shape == null ? null : Arrays.toString(shape), appendLength);
                    arrayOffset = 0;
                }
            } else {
                arrayOffset = 0; // No inline data for non-included variables
            }

            int controlDepsOffset = 0,
                    controlDepsForOpOffset = 0,
                    controlDepsForVarOffset = 0;
            int[] cds = FlatBuffersMapper.mapOrNull(vMeta.getControlDeps(), bufferBuilder);
            if (cds != null)
                controlDepsOffset = FlatVariable.createControlDepsVector(bufferBuilder, cds);
            int[] cdsForOp = FlatBuffersMapper.mapOrNull(vMeta.getControlDepsForOp(), bufferBuilder);
            if (cdsForOp != null)
                controlDepsForOpOffset = FlatVariable.createControlDepForOpVector(bufferBuilder, cdsForOp);
            int[] cdsForVar = FlatBuffersMapper.
                    mapOrNull(vMeta.getControlDepsForVar(), bufferBuilder);
            if (cdsForVar != null)
                controlDepsForVarOffset = FlatVariable.createControlDepsForVarVector(bufferBuilder, cdsForVar);
            flatVariables.add(FlatVariable.createFlatVariable(
                    bufferBuilder,
                    idOffset,
                    nameOffset,
                    dtypeByte,
                    shapeOffset,
                    arrayOffset,
                    -1,
                    varTypeByte,
                    controlDepsOffset,
                    controlDepsForOpOffset,
                    controlDepsForVarOffset));
            log.debug("Added FlatVariable for '{}' (large={}, small={})", varName,
                    largeArrayNamesToExcludeData.contains(varName),
                    smallArrayNamesToIncludeData.contains(varName));
        }

        log.info("serializeMetadataFlatBuffer: Finished variable iteration. flatVariables.size() = {} (Expected ~{})", flatVariables.size(), allVarNames.size());
        if (flatVariables.isEmpty() && !allVarNames.isEmpty()) {
            log.warn("Variable processing loop resulted in empty flatVariables list, but we had variables to process!");
        }
        int variablesVectorOffset = FlatGraph.createVariablesVector(bufferBuilder, Ints.toArray(flatVariables));

        // Rest of the method remains the same...
        val flatNodes = new ArrayList<Integer>();
        log.info("Starting op iteration for metadata FB ({} ops in this instance)", sameDiff.getOps().size());
        Map<String, Integer> forwardMap = new HashMap<>();
        Map<String, Integer> framesMap = new HashMap<>();
        for (SameDiffOp op : sameDiff.getOps().values()) {
            DifferentialFunction df = op.getOp();
            if (df == null) {
                log.warn("Skipping op '{}' with null function.", op.getName());
                continue;
            }
            Integer fnId = idxForOps.get(df);
            if (fnId == null) {
                fnId = idCounter.incrementAndGet();
                idxForOps.put(df, fnId);
                log.warn("Op '{}' ({}) was not assigned an ID via its outputs. Assigning new ID {}. Check graph structure/linking.", op.getName(), df.opName(), fnId);
            }
            try {
                flatNodes.add(FlatBuffersMapper.asFlatNode(sameDiff, df, bufferBuilder, variableListForOps, reverseMap, forwardMap, framesMap, idCounter, fnId));
            } catch (Exception e) {
                throw new IOException("Failed to serialize node: " + op.getName(), e);
            }
        }
        log.info("serializeMetadataFlatBuffer: Finished op iteration. flatNodes.size() = {} (Expected ~{})", flatNodes.size(), sameDiff.getOps().size());
        if (flatNodes.isEmpty() && sameDiff.getOps().size() > 0) {
            log.warn("Op processing loop resulted in empty flatNodes list, but original SameDiff had ops!");
        }
        int nodesVectorOffset = FlatGraph.createNodesVector(bufferBuilder, Ints.toArray(flatNodes));

        int outputsVectorOffset = 0;
        if (sameDiff.outputs() != null && !sameDiff.outputs().isEmpty()) {
            List<Integer> outputOffsets = new ArrayList<>();
            for (String outputName : sameDiff.outputs()) {
                if (outputName != null && reverseMap.containsKey(outputName)) {
                    int nodeId = reverseMap.get(outputName);
                    int outputNum = 0;
                    Variable varMeta = sameDiff.getVariables().get(outputName);
                    if (varMeta != null && varMeta.getOutputOfOp() != null) {
                        SameDiffOp op = sameDiff.getOps().get(varMeta.getOutputOfOp());
                        if (op != null) {
                            // Use SameDiffOp metadata (authoritative) for multi-output op indexing
                            List<String> opOutputs = op.getOutputsOfOp();
                            if (opOutputs != null && !opOutputs.isEmpty()) {
                                outputNum = opOutputs.indexOf(outputName);
                                if (outputNum < 0) outputNum = 0;
                            } else if (op.getOp() != null) {
                                String[] outNames = op.getOp().outputVariablesNames();
                                outputNum = ArrayUtil.indexOf(outNames, outputName);
                                if (outputNum < 0) outputNum = 0;
                            }
                        }
                    }
                    outputOffsets.add(IntPair.createIntPair(bufferBuilder, nodeId, outputNum));
                }
            }
            if (!outputOffsets.isEmpty()) {
                outputsVectorOffset = FlatGraph.createOutputsVector(bufferBuilder, Ints.toArray(outputOffsets));
            } else {
                outputsVectorOffset = FlatGraph.createOutputsVector(bufferBuilder, new int[0]);
            }
        } else {
            outputsVectorOffset = FlatGraph.createOutputsVector(bufferBuilder, new int[0]);
        }

        int placeholdersVectorOffset = createPlaceholdersVector(sameDiff, bufferBuilder);
        int lossVariablesVectorOffset = createLossVariablesVector(sameDiff, bufferBuilder);
        int trainingConfigStringOffset = createTrainingConfigOffset(sameDiff, bufferBuilder);
        int updaterStateVectorOffset = createUpdaterStateOffset(sameDiff, bufferBuilder, saveUpdaterState);
        int configurationTableOffset = configuration.getFlatConfiguration(bufferBuilder);

        // NEW: Create sub-instances vector offset
        int subInstancesVectorOffset = createSubInstancesVector(sameDiff, bufferBuilder, largeArrayNamesToExcludeData, smallArrayNamesToIncludeData);

        log.info("serializeMetadataFlatBuffer: Finalizing FlatBuffer. VarVecOffset={}, NodeVecOffset={}, OutputsVecOffset={}, PlaceholderVecOffset={}, LossVecOffset={}, UpdaterStateVecOffset={}, SubInstancesVecOffset={}",
                variablesVectorOffset, nodesVectorOffset, outputsVectorOffset, placeholdersVectorOffset, lossVariablesVectorOffset, updaterStateVectorOffset, subInstancesVectorOffset);

        // Create the FlatGraph manually to include sub-instances at offset 26
        bufferBuilder.startTable(12); // Increase to 12 fields instead of 11
        bufferBuilder.addLong(0, 0L, 0L); // id
        bufferBuilder.addOffset(1, variablesVectorOffset, 0); // variables
        bufferBuilder.addOffset(2, nodesVectorOffset, 0); // nodes
        bufferBuilder.addOffset(3, outputsVectorOffset, 0); // outputs
        bufferBuilder.addOffset(4, configurationTableOffset, 0); // configuration
        bufferBuilder.addOffset(5, placeholdersVectorOffset, 0); // placeholders
        bufferBuilder.addOffset(6, lossVariablesVectorOffset, 0); // lossVariables
        bufferBuilder.addOffset(7, trainingConfigStringOffset, 0); // trainingConfig
        bufferBuilder.addOffset(8, updaterStateVectorOffset, 0); // updaterState
        bufferBuilder.addOffset(9, metadataKeysOffset, 0); // metadataKeys
        bufferBuilder.addOffset(10, metadataValuesOffset, 0); // metadataValues
        bufferBuilder.addOffset(11, subInstancesVectorOffset, 0); // subInstances - NEW FIELD
        int fg = bufferBuilder.endTable();

        bufferBuilder.finish(fg);
        ByteBuffer resultBuffer = bufferBuilder.dataBuffer();
        log.info("serializeMetadataFlatBuffer: Finished. Result buffer remaining size: {}", resultBuffer.remaining());
        if (resultBuffer.remaining() == 0 && !allVarNames.isEmpty()) {
            log.error("CRITICAL: serializeMetadataFlatBuffer produced an empty buffer for a non-empty variable set!");
        }
        return resultBuffer;
    }

    /**
     * Serializes a small INDArray (non-scalar, non-empty) to a FlatBuffer buffer vector.
     * Uses Native Endian byte order. Includes enhanced byte verification.
     */
    /**
     * Serializes a small INDArray (including scalars, non-empty) to a FlatBuffer buffer vector.
     * Uses Native Endian byte order. Includes enhanced byte verification.
     */
    public static int serializeSmallNdArrayToFlatBuffer(@NonNull INDArray arr, @NonNull FlatBufferBuilder builder) throws IOException {
        // Try to get a somewhat identifiable name/string for logging
        String varNameForLog = "InlineArray"; // Default
        try {
            String id = String.valueOf(arr.getId()); // Assuming getId() exists or adapt as needed
            varNameForLog = (id != null && !id.isEmpty() && !id.matches("unnamed_array_.*")) ? id : arr.shapeInfoToString();
        } catch (Exception e) {
            try { varNameForLog = arr.shapeInfoToString(); } catch (Exception e2) { /* ignore */ }
        }

        log.debug("SERIALIZE_INLINE: Attempting for Var='{}', Shape={}, DType={}", varNameForLog, Arrays.toString(arr.shape()), arr.dataType());

        //  Check shape buffer integrity BEFORE any processing
        try {
            // Try to access the array's shape info through the Shape utility
            long[] shapeInfo = arr.shapeInfoDataBuffer().asLong();
            if (shapeInfo != null && shapeInfo.length > 0) {
                // The extras value is typically encoded in the shape buffer
                // Try to extract the data type from the shape buffer using ArrayOptionsHelper
                try {
                    // Use the shape info to validate the data type encoding
                    DataType extractedType = ArrayOptionsHelper.dataType(shapeInfo);
                    if (extractedType == null || extractedType == DataType.UNKNOWN) {
                        throw new IllegalStateException(String.format(
                                "FATAL SERIALIZATION ERROR: INVALID SHAPE BUFFER DETECTED for array '%s'. " +
                                        "ArrayOptionsHelper.dataType() returned NULL or UNKNOWN. " +
                                        "Full ShapeInfo: %s. " +
                                        "Expected DataType: %s. " +
                                        "This indicates CORRUPT array metadata from ONNX import or array creation process. " +
                                        "TERMINATING PROCESS TO PREVENT DATA CORRUPTION.",
                                varNameForLog, Arrays.toString(shapeInfo), arr.dataType()));
                    }

                    // Additional validation: extracted type should match array's reported type
                    if (extractedType != arr.dataType()) {
                        throw new IllegalStateException(String.format(
                                "FATAL SERIALIZATION ERROR: SHAPE BUFFER DATA TYPE MISMATCH for array '%s'. " +
                                        "Shape buffer indicates DataType: %s, " +
                                        "but array reports DataType: %s. " +
                                        "Full ShapeInfo: %s. " +
                                        "This indicates CORRUPT array metadata from ONNX import or array creation process. " +
                                        "TERMINATING PROCESS TO PREVENT DATA CORRUPTION.",
                                varNameForLog, extractedType, arr.dataType(), Arrays.toString(shapeInfo)));
                    }

                    log.info("SERIALIZE_VALIDATION [{}]: Shape buffer validation PASSED. DataType: {}", varNameForLog, extractedType);

                } catch (ND4JUnknownDataTypeException e) {
                    throw new IllegalStateException(String.format(
                            "FATAL SERIALIZATION ERROR: INVALID DATA TYPE ENCODING in shape buffer for array '%s'. " +
                                    "Full ShapeInfo: %s. " +
                                    "ArrayOptionsHelper.dataType() threw: %s. " +
                                    "This indicates CORRUPT array metadata from ONNX import or array creation process. " +
                                    "TERMINATING PROCESS TO PREVENT DATA CORRUPTION.",
                            varNameForLog, Arrays.toString(shapeInfo), e.getMessage()), e);
                }
            } else {
                throw new IllegalStateException(String.format(
                        "FATAL SERIALIZATION ERROR: NULL OR EMPTY shape info buffer for array '%s'. " +
                                "This indicates SEVERELY CORRUPT array metadata. " +
                                "TERMINATING PROCESS TO PREVENT DATA CORRUPTION.",
                        varNameForLog));
            }
        } catch (Exception e) {
            if (e instanceof IllegalStateException) {
                throw e; // Re-throw our fatal errors
            }
            throw new IllegalStateException(String.format(
                    "FATAL SERIALIZATION ERROR: Exception accessing shape info for array '%s': %s. " +
                            "This indicates SEVERELY CORRUPT array state. " +
                            "TERMINATING PROCESS TO PREVENT DATA CORRUPTION.",
                    varNameForLog, e.getMessage()), e);
        }

        // Skip arrays we can't handle safely
        if (arr.dataType() == DataType.COMPRESSED || arr.dataType() == DataType.UNKNOWN) {
            log.warn("SERIALIZE_INLINE [{}]: Cannot serialize array of type {} inline. Skipping.", varNameForLog, arr.dataType());
            return 0;
        }

        long[] shape = arr.shape();
        int rank = arr.rank();
        boolean isScalar = rank == 0;

        // Check dimension validity
        if (!isScalar && shape != null) {
            for (long d : shape) {
                if (d < 0 || d > Integer.MAX_VALUE) {
                    log.error("SERIALIZE_INLINE [{}]: Invalid shape dimension: {}. Skipping serialization.", varNameForLog, Arrays.toString(shape));
                    return 0;
                }
            }
        } else if (shape == null && !isScalar && !arr.isEmpty()) {
            log.error("SERIALIZE_INLINE [{}]: Invalid null shape for non-scalar, non-empty inline array. Skipping serialization.", varNameForLog);
            return 0;
        }

        // Handle empty arrays (shape only)
        if (arr.isEmpty()) {
            log.debug("SERIALIZE_INLINE [{}]: Converting empty array to shape-only metadata.", varNameForLog);
            int shapeOffset = FlatArray.createShapeVector(builder, shape);
            byte dtype = FlatBuffersMapper.getDataTypeAsByte(arr.dataType());
            byte order = FlatBuffersMapper.getOrderAsByte(); // payload byte order (ARRAY_LAYOUT_VERSION)
            int finalOffset = FlatArray.createFlatArray(builder, shapeOffset, 0, dtype, order, 0, 0, 0, false, 0L, 0L);
            log.debug("SERIALIZE_INLINE: SUCCESS (Empty) for Var='{}'. Returning offset {}.", varNameForLog, finalOffset);
            return finalOffset;
        }

        // String arrays: the whole storage (offset header plus payload, StringStorage layout) is the buffer, marked
        // with the host byte order it holds. String arrays are always 'c' ordered.
        if (StringStorage.isStringType(arr.dataType())) {
            byte[] storage = stringStorageBytes(arr);
            int shapeOffset = FlatArray.createShapeVector(builder, shape);
            int bufferOffset = FlatArray.createBufferVector(builder, storage);
            byte dtype = FlatBuffersMapper.getDataTypeAsByte(arr.dataType());
            return FlatArray.createFlatArray(builder, shapeOffset, bufferOffset, dtype,
                    FlatBuffersMapper.getOrderAsByte(), 0, 0, 0, false, 0L, 0L);
        }

        // Handle scalar arrays explicitly
        if (isScalar && !arr.isEmpty()) {
            log.debug("SERIALIZE_INLINE [{}]: Serializing scalar value.", varNameForLog);

            DataBuffer dataBuffer = arr.data();
            byte[] scalarBytes = new byte[dataBuffer.getElementSize()];

            ByteBuffer nioBuffer = dataBuffer.asNio();
            if (nioBuffer != null) {
                try {
                    nioBuffer.order(ByteOrder.nativeOrder());
                    nioBuffer.position((int)(arr.offset() * dataBuffer.getElementSize()));
                    nioBuffer.get(scalarBytes);
                    log.debug("SERIALIZE_INLINE [{}]: Successfully extracted scalar bytes using NIO buffer.", varNameForLog);
                } catch (Exception e) {
                    log.warn("SERIALIZE_INLINE [{}]: Failed to extract scalar using NIO buffer, using fallback: {}", varNameForLog, e.getMessage());
                    nioBuffer = null; // Force fallback
                }
            }

            if (nioBuffer == null) {
                // Fallback for scalar
                log.debug("SERIALIZE_INLINE [{}]: Using fallback scalar extraction.", varNameForLog);
                switch (arr.dataType()) {
                    case FLOAT:
                        ByteBuffer.wrap(scalarBytes).order(ByteOrder.nativeOrder()).putFloat(arr.getFloat(0));
                        break;
                    case DOUBLE:
                        ByteBuffer.wrap(scalarBytes).order(ByteOrder.nativeOrder()).putDouble(arr.getDouble(0));
                        break;
                    case INT:
                        ByteBuffer.wrap(scalarBytes).order(ByteOrder.nativeOrder()).putInt(arr.getInt(0));
                        break;
                    case LONG:
                        ByteBuffer.wrap(scalarBytes).order(ByteOrder.nativeOrder()).putLong(arr.getLong(0));
                        break;
                    case SHORT:
                        ByteBuffer.wrap(scalarBytes).order(ByteOrder.nativeOrder()).putShort((short) arr.getInt(0));
                        break;
                    case BYTE:
                        scalarBytes[0] = (byte) arr.getInt(0);
                        break;
                    case UBYTE:
                        scalarBytes[0] = (byte) (arr.getInt(0) & 0xFF);
                        break;
                    case UINT16:
                        ByteBuffer.wrap(scalarBytes).order(ByteOrder.nativeOrder()).putShort((short) (arr.getInt(0) & 0xFFFF));
                        break;
                    case UINT32:
                        ByteBuffer.wrap(scalarBytes).order(ByteOrder.nativeOrder()).putInt((int) (arr.getLong(0) & 0xFFFFFFFFL));
                        break;
                    case UINT64:
                        ByteBuffer.wrap(scalarBytes).order(ByteOrder.nativeOrder()).putLong(arr.getLong(0));
                        break;
                    case BOOL:
                        scalarBytes[0] = (byte) (arr.getDouble(0) != 0 ? 1 : 0);
                        break;
                    case HALF:
                    case BFLOAT16:
                        // For half precision, we need to convert float to half precision
                        short halfValue = HalfPrecisionUtil.fromFloat(arr.getFloat(0));
                        ByteBuffer.wrap(scalarBytes).order(ByteOrder.nativeOrder()).putShort(halfValue);
                        break;
                    default:
                        log.error("SERIALIZE_INLINE [{}]: Unsupported scalar type {}. Skipping.", varNameForLog, arr.dataType());
                        return 0;
                }
            }

            int shapeOffset = FlatArray.createShapeVector(builder, shape);
            int bufferOffset = FlatArray.createBufferVector(builder, scalarBytes);
            byte dtype = FlatBuffersMapper.getDataTypeAsByte(arr.dataType());
            byte order = FlatBuffersMapper.getOrderAsByte(); // payload byte order (ARRAY_LAYOUT_VERSION)

            int finalOffset = FlatArray.createFlatArray(builder, shapeOffset, bufferOffset, dtype, order, 0, 0, 0, false, 0L, 0L);
            log.debug("SERIALIZE_INLINE: SUCCESS (Scalar) for Var='{}'. Returning offset {}.", varNameForLog, finalOffset);
            return finalOffset;
        }

        // --- Standard non-scalar, non-empty array handling ---
        // The payload is the array's elements in dense 'c' order (ARRAY_LAYOUT_VERSION).
        arr = cOrderedDense(arr);
        try {
            // Sync device → host before reading the host buffer for serialization.
            // On CUDA, ops like muli() leave results on the GPU (device-authoritative).
            // Without this sync, dataBuffer.asNio() reads stale host zeros.
            Nd4j.getAffinityManager().ensureLocation(arr, AffinityManager.Location.HOST);

            int shapeOffset = FlatArray.createShapeVector(builder, shape);
            byte dtype = FlatBuffersMapper.getDataTypeAsByte(arr.dataType());
            byte order = FlatBuffersMapper.getOrderAsByte(); // payload byte order (ARRAY_LAYOUT_VERSION)
            int bufferOffset = 0; // FB offset for the data vector

            DataBuffer dataBuffer = arr.data();
            ByteBuffer nioBuffer = dataBuffer.asNio(); // Get NIO view
            long lengthBytes = arr.length() * dataBuffer.getElementSize();

            if (nioBuffer != null) {
                nioBuffer.order(ByteOrder.nativeOrder()); // Ensure NATIVE order
                long arrOffsetBytes = arr.offset() * dataBuffer.getElementSize(); // Use INDArray offset

                // Check if view is usable and within limits
                if (arrOffsetBytes >= 0 && arrOffsetBytes <= Integer.MAX_VALUE &&
                        lengthBytes >= 0 && lengthBytes <= Integer.MAX_VALUE &&
                        (arrOffsetBytes + lengthBytes) >= 0 && (arrOffsetBytes + lengthBytes) <= Integer.MAX_VALUE)
                {
                    // Create a new byte array to hold the native-ordered bytes
                    byte[] nativeBytes = new byte[(int)lengthBytes];
                    // Position the NIO buffer view correctly
                    nioBuffer.position((int)arrOffsetBytes);
                    nioBuffer.limit((int)(arrOffsetBytes + lengthBytes));
                    // Read the native-ordered bytes into the temporary array
                    try {
                        nioBuffer.get(nativeBytes);
                    } catch (Exception e) {
                        log.error("SERIALIZE_INLINE [{}]: Exception during nioBuffer.get(nativeBytes)!", varNameForLog, e);
                        return 0; // Fail if extraction fails
                    }

                    // Byte-by-byte verification: only in debug mode (extremely expensive for large models)
                    if (Nd4j.getEnvironment().isDebug()) {
                        ByteBuffer checkNioBuffer = dataBuffer.asNio();
                        if (checkNioBuffer != null) {
                            boolean checkIterationPassed = true;
                            int checkLength = nativeBytes.length;
                            checkNioBuffer.order(ByteOrder.nativeOrder());
                            checkNioBuffer.position((int) arrOffsetBytes);
                            checkNioBuffer.limit((int) (arrOffsetBytes + checkLength));

                            log.info("SERIALIZE_CHECK [{}]: Performing byte-by-byte verification ({} bytes)...", varNameForLog, checkLength);
                            for (int j = 0; j < checkLength; j++) {
                                if (!checkNioBuffer.hasRemaining()) {
                                    log.error("SERIALIZE_CHECK [{}]: Check buffer ran out unexpectedly at byte {}/{}", varNameForLog, j, checkLength);
                                    checkIterationPassed = false; break;
                                }
                                byte expectedByte = checkNioBuffer.get();
                                if (nativeBytes[j] != expectedByte) {
                                    log.error("SERIALIZE_CHECK [{}]: Byte mismatch at index {}! Expected:{}, Got:{}.",
                                            varNameForLog, j, String.format("%02X", expectedByte), String.format("%02X", nativeBytes[j]));
                                    checkIterationPassed = false;
                                    break;
                                }
                            }
                            if (checkIterationPassed) {
                                log.info("SERIALIZE_CHECK [{}]: Full native byte extraction check PASSED ({} bytes).", varNameForLog, checkLength);
                            } else {
                                throw new IllegalStateException(String.format(
                                        "FATAL SERIALIZATION ERROR: Byte verification FAILED for array '%s'. " +
                                                "Extracted bytes do not match original buffer contents.",
                                        varNameForLog));
                            }
                        }
                    }

                    // Insert into FlatBuffer only if bytes were prepared
                    if (nativeBytes.length > 0) {
                        bufferOffset = FlatArray.createBufferVector(builder, nativeBytes);
                        log.debug("SERIALIZE_INLINE [{}]: Prepared FlatBuffer vector from {} native bytes.", varNameForLog, nativeBytes.length);
                    } else {
                        // This case should generally not happen if arr.isEmpty() check passed earlier
                        log.warn("SERIALIZE_INLINE [{}]: Extracted zero bytes for non-empty inline array. Buffer offset will be 0.", varNameForLog);
                        bufferOffset = 0;
                    }
                } else {
                    log.error("SERIALIZE_INLINE [{}]: Cannot serialize inline array: Offset/length ({}/{}) exceeds limits for NIO buffer.", varNameForLog, arrOffsetBytes, lengthBytes);
                    return 0; // Indicate failure
                }
            } else {
                log.error("SERIALIZE_INLINE [{}]: Cannot serialize inline array: Direct NIO buffer not available (asNio=null).", varNameForLog);
                return 0; // Indicate failure
            }

            // Create the final FlatArray object
            int finalOffset = FlatArray.createFlatArray(builder, shapeOffset, bufferOffset, dtype, order, 0, 0, 0, false, 0L, 0L);

            // Log success/failure based on whether data was actually embedded
            if (bufferOffset > 0) {
                log.debug("SERIALIZE_INLINE: SUCCESS for Var='{}'. Returning offset {}.", varNameForLog, finalOffset);
            } else if (arr.length() > 0 && bufferOffset == 0) {
                // If array wasn't empty but we failed to get a buffer offset
                log.error("SERIALIZE_INLINE: FAILURE for Var='{}'. Failed to create buffer vector. Returning 0.", varNameForLog);
                return 0; // Return 0 to indicate failure
            } else {
                // Array was empty or buffer offset was legitimately 0 (should only be for empty arrays handled earlier)
                log.warn("SERIALIZE_INLINE: SUCCESS (No Data?) for Var='{}'. BufferOffset is 0. Returning offset {}.", varNameForLog, finalOffset);
            }
            return finalOffset;

        } catch (IllegalStateException e) {
            // Re-throw IllegalStateException (our fatal validation errors) without wrapping
            throw e;
        } catch (Exception e) {
            log.error("SERIALIZE_INLINE [{}]: Unhandled error serializing inline array: {}", varNameForLog, e.getMessage(), e);
            return 0; // Return 0 on any error
        }
    }

    /**
     * Deserializes an inline INDArray from FlatBuffer data, in the payload layout of its file
     * (see {@link #storesOrderingInByteOrder}).
     * FIXED: Now properly handles scalar arrays instead of skipping them.
     *
     * @param fa           FlatBuffer FlatArray object containing inline data.
     * @param varName      The name of the variable being deserialized (for logging).
     * @param legacyLayout Whether the file predates {@link #ARRAY_LAYOUT_VERSION}.
     * @return Deserialized INDArray or null on failure.
     */
    private static INDArray deserializeSmallNdArrayFromInlineBuffer(FlatArray fa, String varName, boolean legacyLayout) throws IOException {
        if (fa == null) {
            log.debug("LOAD_INLINE [{}]: FlatArray object is null. Returning null.", varName);
            return null;
        }

        // Handle TRUE empty array case first: shapeLength == 0 AND bufferLength == 0
        // This is an empty array created via Nd4j.empty(DataType) - has EMPTY flag set
        // Distinguished from scalar (shapeLength == 0, bufferLength > 0)
        if (fa.shapeLength() == 0 && fa.bufferLength() == 0 && fa.bufferChunksLength() == 0 && !fa.isExternal()) {
            byte dtypeByte = fa.dtype();
            DataType dataType = FlatBuffersMapper.getDataTypeFromByte(dtypeByte);
            if (dataType == null || dataType == DataType.UNKNOWN) {
                log.debug("LOAD_INLINE [{}]: True empty array has unrecognized dtype ({}). Defaulting to FLOAT.", varName, dtypeByte);
                dataType = DataType.FLOAT;
            }
            log.debug("LOAD_INLINE [{}]: Creating true empty array with FRESH instance (DataType={})", varName, dataType);
            // A new instance per variable rather than the shared Nd4j.empty() singleton. An empty
            // array has no DataBuffer, so there is nothing for one variable to close under another.
            // Nd4j.create(dataType, new long[0]) is not empty: it returns a 0.0 scalar, which turns
            // an absent optional input (an attention bias, an empty past KV) into a real one.
            INDArray emptyArr = Nd4j.getNDArrayFactory().empty(dataType);
            log.debug("LOAD_INLINE [{}]: Created empty array isEmpty()={}, rank={}, shape={}, id={}",
                    varName, emptyArr.isEmpty(), emptyArr.rank(), Arrays.toString(emptyArr.shape()),
                    emptyArr.getId());
            return emptyArr;
        }

        // Handle empty array case based on shape with zero-product (shape like [0, 10], no data buffer)
        if (fa.shapeLength() > 0 && fa.bufferLength() == 0 && fa.bufferChunksLength() == 0 && !fa.isExternal()) {
            // This case means shape info exists, but data buffer vector is explicitly empty.
            try {
                long[] shape = new long[fa.shapeLength()];
                for (int i = 0; i < shape.length; i++) { shape[i] = fa.shape(i); }
                byte dtypeByte = fa.dtype();
                DataType dataType = FlatBuffersMapper.getDataTypeFromByte(dtypeByte);
                if (dataType == null || dataType == DataType.UNKNOWN) {
                    log.debug("LOAD_INLINE [{}]: Empty FlatArray has unrecognized dtype ({}). Defaulting to FLOAT.", varName, dtypeByte);
                    dataType = DataType.FLOAT;
                }
                char order = storedOrdering(fa, legacyLayout);
                long numElements = ArrayUtil.prod(shape);
                if (numElements != 0) {
                    log.warn("LOAD_INLINE [{}]: Shape {} implies {} elements, but FlatBuffer data length is 0. Creating empty array.", varName, Arrays.toString(shape), numElements);
                } else {
                    log.debug("LOAD_INLINE [{}]: Creating empty array from shape-only FlatArray. Shape {}, Dtype {}, Order {}", varName, Arrays.toString(shape), dataType, order);
                }
                return Nd4j.create(dataType, shape, order);
            } catch (Exception e) {
                log.error("LOAD_INLINE [{}]: Failed to create empty array from shape-only FlatArray: {}", varName, e.getMessage(), e);
                return null;
            }
        }

        // Handle inline buffer with data - Must have bufferLength > 0 now
        if (fa.bufferLength() > 0 && fa.bufferChunksLength() == 0 && !fa.isExternal()) {
            String shapeForLog = "N/A";
            try {
                // String arrays (any rank, scalars included): the buffer is the whole string storage.
                DataType storedType = FlatBuffersMapper.getDataTypeFromByte(fa.dtype());
                if (StringStorage.isStringType(storedType)) {
                    long[] shape = new long[fa.shapeLength()];
                    long numWords = 1;
                    for (int i = 0; i < shape.length; i++) {
                        shape[i] = fa.shape(i);
                        numWords = Math.multiplyExact(numWords, shape[i]);
                    }
                    shapeForLog = Arrays.toString(shape);
                    byte[] storage = new byte[fa.bufferLength()];
                    for (int j = 0; j < storage.length; j++) {
                        storage[j] = (byte) fa.buffer(j);
                    }
                    INDArray strings = Nd4j.getDeallocatorService().registerPendingConstant(
                            stringArrayFromStorage(storage, numWords, shape, storedType,
                                    FlatBuffersMapper.getOrderFromByte(fa.byteOrder())));
                    if (strings.data() != null) {
                        strings.data().setConstant(true);
                    }
                    if (strings.shapeInfoDataBuffer() != null) {
                        strings.shapeInfoDataBuffer().setConstant(true);
                    }
                    strings.setCloseable(false);
                    Nd4j.getDeallocatorService().releasePendingConstant(strings);
                    return strings;
                }

                // FIXED: Handle scalar array (rank 0) properly
                if (fa.shapeLength() == 0) {
                    log.debug("LOAD_INLINE [{}]: Deserializing scalar from inline buffer.", varName);

                    byte dtypeByte = fa.dtype();
                    DataType dataType = FlatBuffersMapper.getDataTypeFromByte(dtypeByte);
                    if (dataType == null || dataType == DataType.UNKNOWN) {
                        log.warn("LOAD_INLINE [{}]: Unrecognized scalar dtype ({}). Defaulting to FLOAT.", varName, dtypeByte);
                        dataType = DataType.FLOAT;
                    }

                    // Read scalar data manually
                    int expectedBytes = dataType.width();
                    if (fa.bufferLength() != expectedBytes) {
                        log.error("LOAD_INLINE [{}]: Scalar buffer length mismatch. Expected {}, got {}", varName, expectedBytes, fa.bufferLength());
                        return null;
                    }

                    byte[] scalarBytes = new byte[expectedBytes];
                    try {
                        for (int j = 0; j < expectedBytes; j++) {
                            scalarBytes[j] = (byte) fa.buffer(j);
                        }
                    } catch (Exception e) {
                        log.error("LOAD_INLINE [{}]: Failed to read scalar bytes: {}", varName, e.getMessage(), e);
                        return null;
                    }

                    ByteBuffer bb = ByteBuffer.wrap(scalarBytes).order(storedByteOrder(fa, legacyLayout));

                    // Create and set the scalar value based on type
                    try {
                        INDArray scalar = null;
                        switch (dataType) {
                            case FLOAT: {
                                float val = bb.getFloat();
                                log.debug("LOAD_INLINE [{}]: Scalar FLOAT value from buffer: {}", varName, val);
                                scalar = Nd4j.constantScalar(val);
                                break;
                            }
                            case DOUBLE: {
                                double val = bb.getDouble();
                                log.debug("LOAD_INLINE [{}]: Scalar DOUBLE value from buffer: {}", varName, val);
                                // Deserialize FAITHFULLY as DOUBLE. A previous "optimization" downcast
                                // float-representable values (0.5, 1.0, ...) to FLOAT to stop DOUBLE
                                // scalars promoting matmul outputs in FLOAT graphs — but that silently
                                // corrupted every double-precision graph passing through dup()/optimize():
                                // the variable became FLOAT while ops' scalar fields stayed DOUBLE, and
                                // the native scalar-op exec misreads mismatched dtypes into a no-op
                                // (x + 1.0 -> x). Round-trip serde must preserve dtype exactly; graphs
                                // that don't want DOUBLE scalars must not create them.
                                scalar = Nd4j.constantScalar(val);
                                break;
                            }
                            case INT: {
                                int val = bb.getInt();
                                log.debug("LOAD_INLINE [{}]: Scalar INT value from buffer: {}", varName, val);
                                scalar = Nd4j.constantScalar(val);
                                break;
                            }
                            case LONG: {
                                long val = bb.getLong();
                                log.debug("LOAD_INLINE [{}]: Scalar LONG value from buffer: {}", varName, val);
                                scalar = Nd4j.constantScalar(val);
                                break;
                            }
                            case SHORT:
                                scalar = Nd4j.constantScalar((int) bb.getShort());
                                break;
                            case BYTE:
                                scalar = Nd4j.constantScalar((int) bb.get());
                                break;
                            case UBYTE:
                                scalar = Nd4j.constantScalar(bb.get() & 0xFF);
                                break;
                            case UINT16:
                                scalar = Nd4j.constantScalar(bb.getShort() & 0xFFFF);
                                break;
                            case UINT32:
                                scalar = Nd4j.constantScalar(bb.getInt() & 0xFFFFFFFFL);
                                break;
                            case UINT64:
                                scalar = Nd4j.constantScalar(bb.getLong());
                                break;
                            case BOOL:
                                scalar = Nd4j.constantScalar(bb.get() != 0);
                                break;
                            case HALF:
                            case BFLOAT16:
                                if (bb.remaining() >= 2) {
                                    short bits = bb.getShort();
                                    // BFLOAT16 is the upper half of an FP32; HALF has its own layout.
                                    // Both values are exact in the scalar's own dtype, which must be kept.
                                    float value = dataType == DataType.BFLOAT16
                                            ? Float.intBitsToFloat((bits & 0xFFFF) << 16)
                                            : HalfPrecisionUtil.toFloat(bits);
                                    scalar = Nd4j.getDeallocatorService().registerPendingConstant(
                                            Nd4j.scalar(dataType, value));
                                } else {
                                    log.error("LOAD_INLINE [{}]: Insufficient bytes for HALF/BFLOAT16 scalar", varName);
                                    return null;
                                }
                                break;
                            case FLOAT8:
                            case FLOAT8_E5M2: {
                                // Restore the storage byte verbatim (see the array case).
                                // Uninitialized: its only byte is written below, and the zero-filling
                                // scalar factory has no FLOAT8 initializer.
                                scalar = Nd4j.getDeallocatorService().registerPendingConstant(
                                        Nd4j.createUninitialized(dataType, new long[0], 'c'));
                                new BytePointer(scalar.data().pointer()).capacity(1).put(bb.get());
                                Nd4j.getAffinityManager().tagLocation(scalar, AffinityManager.Location.HOST);
                                break;
                            }
                            default:
                                log.error("LOAD_INLINE [{}]: Unsupported scalar type {} during load", varName, dataType);
                                return null;
                        }

                        // Note: constantScalar() already marks the scalar as constant and non-closeable
                        // so no additional marking is needed here
                        // Verify the scalar value after creation
                        if (scalar != null && dataType == DataType.LONG) {
                            log.debug("LOAD_INLINE [{}]: After constantScalar(), INDArray getLong(0) = {}", varName, scalar.getLong(0));
                        }
                        return scalar;
                    } catch (Exception e) {
                        log.error("LOAD_INLINE [{}]: Failed to create scalar of type {}: {}", varName, dataType, e.getMessage(), e);
                        return null;
                    }
                }

                // Non-scalar arrays - Get metadata
                long[] shape = new long[fa.shapeLength()];
                for (int i = 0; i < shape.length; i++) { shape[i] = fa.shape(i); }
                shapeForLog = Arrays.toString(shape);

                byte dtypeByte = fa.dtype();
                DataType dataType = FlatBuffersMapper.getDataTypeFromByte(dtypeByte);
                if (dataType == null || dataType == DataType.UNKNOWN) {
                    log.warn("LOAD_INLINE [{}]: Unrecognized dtype ({}) in inline FlatArray for shape {}. Defaulting to FLOAT.", varName, dtypeByte, shapeForLog);
                    dataType = DataType.FLOAT;
                }
                char order = storedOrdering(fa, legacyLayout);

                // Calculate expected size
                int elementSize = dataType.width();
                long totalElements = ArrayUtil.prod(shape);
                long expectedBytes = totalElements * elementSize;

                // Get buffer length reported by FlatBuffers metadata
                int fbBufferLength = fa.bufferLength();
                log.debug("LOAD_INLINE [{}]: Shape={}, DType={}, Order={}, ExpectedBytes={}, FlatBufferLength={}",
                        varName, shapeForLog, dataType, order, expectedBytes, fbBufferLength);

                // Validate size from metadata against expected size
                if (expectedBytes != fbBufferLength) {
                    log.error("LOAD_INLINE [{}]: FlatBuffer data length mismatch! Shape {} requires {} bytes, but FlatBuffer metadata reports length {}.",
                            varName, shapeForLog, expectedBytes, fbBufferLength);
                    return null;
                }

                // If empty array based on shape, return empty array
                if (totalElements == 0) {
                    log.debug("LOAD_INLINE [{}]: Shape {} implies zero elements. Returning empty array.", varName, shapeForLog);
                    return Nd4j.create(dataType, shape, order);
                }

                // Read bytes manually using fa.buffer(j)
                log.debug("LOAD_INLINE [{}]: Reading {} bytes manually using fa.buffer(j)...", varName, expectedBytes);
                byte[] readBytes = new byte[(int)expectedBytes];
                boolean readSuccess = true;
                try {
                    for(int j=0; j<expectedBytes; j++) {
                        readBytes[j] = (byte)fa.buffer(j);
                    }
                } catch (Exception e) {
                    log.error("LOAD_INLINE [{}]: Exception during manual byte reading fa.buffer(j).", varName, e);
                    readSuccess = false;
                }

                if (!readSuccess) {
                    log.error("LOAD_INLINE [{}]: Failed to read bytes manually from FlatBuffer.", varName);
                    return null;
                }
                log.debug("LOAD_INLINE [{}]: Manual byte reading complete.", varName);

                // Wrap the manually read bytes and create the INDArray
                ByteBuffer bbManual = ByteBuffer.wrap(readBytes).order(storedByteOrder(fa, legacyLayout));

                INDArray result = Nd4j.getDeallocatorService().registerPendingConstant(
                    Nd4j.create(dataType, shape, order));
                DataBuffer targetBuffer = result.data();
                if (targetBuffer == null) {
                    log.error("LOAD_INLINE [{}]: Target DataBuffer is null after creating array shape {}.", varName, shapeForLog);
                    return null;
                }

                // Copy data from bbManual to targetBuffer using typed arrays
                // NOTE: Do NOT use asNio() bulk copy - it doesn't trigger CUDA HOST->DEVICE sync!
                // Instead, use setData() which properly syncs for CUDA backends.
                log.debug("LOAD_INLINE [{}]: Using typed array setData for proper CUDA sync.", varName);
                bbManual.position(0);
                bbManual.limit((int) expectedBytes);
                try {
                    switch (dataType) {
                        case FLOAT: {
                            float[] floatData = new float[(int) totalElements];
                            bbManual.asFloatBuffer().get(floatData);
                            targetBuffer.setData(floatData);
                            break;
                        }
                        case DOUBLE: {
                            double[] doubleData = new double[(int) totalElements];
                            bbManual.asDoubleBuffer().get(doubleData);
                            targetBuffer.setData(doubleData);
                            break;
                        }
                        case INT: case UINT32: {
                            int[] intData = new int[(int) totalElements];
                            bbManual.asIntBuffer().get(intData);
                            targetBuffer.setData(intData);
                            break;
                        }
                        case LONG: case UINT64: {
                            long[] longData = new long[(int) totalElements];
                            bbManual.asLongBuffer().get(longData);
                            log.debug("LOAD_INLINE [{}]: LONG data read from buffer: {}", varName, Arrays.toString(longData));
                            targetBuffer.setData(longData);
                            break;
                        }
                        case SHORT: case UINT16: case HALF: case BFLOAT16: {
                            short[] shortData = new short[(int) totalElements];
                            bbManual.asShortBuffer().get(shortData);
                            targetBuffer.setData(shortData);
                            break;
                        }
                        case BYTE: case UBYTE: case BOOL: {
                            byte[] byteData = new byte[(int) totalElements];
                            bbManual.get(byteData);
                            targetBuffer.setData(byteData);
                            break;
                        }
                        case FLOAT8: case FLOAT8_E5M2: {
                            // One-byte float storage has no typed setData: restore the serialized
                            // storage bytes verbatim and mark the host copy current, so the device
                            // copy is synchronized before use.
                            byte[] storage = new byte[(int) totalElements];
                            bbManual.get(storage);
                            new BytePointer(targetBuffer.pointer()).capacity(storage.length).put(storage);
                            Nd4j.getAffinityManager().tagLocation(result, AffinityManager.Location.HOST);
                            break;
                        }
                        default:
                            log.error("LOAD_INLINE [{}]: Unsupported data type {} for bulk setData", varName, dataType);
                            return null;
                    }
                    log.debug("LOAD_INLINE [{}]: Typed array setData completed.", varName);
                    // Verify data was set correctly for LONG arrays
                    if ((dataType == DataType.LONG || dataType == DataType.UINT64) && totalElements <= 10) {
                        StringBuilder sb = new StringBuilder("After setData, result array values: [");
                        for (long i = 0; i < totalElements; i++) {
                            if (i > 0) sb.append(", ");
                            sb.append(result.getLong(i));
                        }
                        sb.append("]");
                        log.debug("LOAD_INLINE [{}]: {}", varName, sb.toString());
                    }
                } catch (Exception e) {
                    log.error("LOAD_INLINE [{}]: Exception during typed array setData: {}", varName, e.getMessage(), e);
                    return null;
                }

                // Note: setData() with typed arrays properly syncs to DEVICE for CUDA backends,
                // so no additional ensureLocation call is needed here.

                // Mark array as constant to prevent deallocation during inference
                if (result.data() != null) {
                    result.data().setConstant(true);
                }
                if (result.shapeInfoDataBuffer() != null) {
                    result.shapeInfoDataBuffer().setConstant(true);
                }
                result.setCloseable(false);
                Nd4j.getDeallocatorService().releasePendingConstant(result);

                return result;

            } catch (Exception e) {
                log.error("LOAD_INLINE [{}]: Failed to deserialize inline FlatArray (Shape {}): {}", varName, shapeForLog, e.getMessage(), e);
                return null;
            }
        }

        // If FlatArray doesn't match expected inline structure
        log.warn("LOAD_INLINE [{}]: FlatArray structure did not match expected inline format. BufferLength={}, BufferChunks={}, IsExternal={}. Returning null.",
                varName, fa.bufferLength(), fa.bufferChunksLength(), fa.isExternal());
        return null;
    }
    /**
     * Bytes the save writes for non-empty {@code arr}: a string array's whole storage (offset header plus payload),
     * otherwise length * element width (negative for a type without a fixed width).
     */
    private static long storedBytes(INDArray arr) {
        if (!StringStorage.isStringType(arr.dataType())) {
            return arr.length() * arr.dataType().width();
        }
        INDArray source = arr.isView() ? arr.dup(arr.ordering()) : arr;
        Nd4j.getAffinityManager().ensureLocation(source, AffinityManager.Location.HOST);
        return StringStorage.storageBytes(source.data().pointer(), source.length());
    }

    /** The whole storage of string array {@code arr} (StringStorage layout, host byte order). */
    private static byte[] stringStorageBytes(INDArray arr) {
        INDArray source = arr.isView() ? arr.dup(arr.ordering()) : arr;
        Nd4j.getAffinityManager().ensureLocation(source, AffinityManager.Location.HOST);
        long bytes = StringStorage.storageBytes(source.data().pointer(), source.length());
        Preconditions.checkState(bytes <= source.data().length(),
                "String storage of %s bytes runs past its %s-byte buffer", bytes, source.data().length());
        byte[] storage = new byte[Math.toIntExact(bytes)];
        new BytePointer(source.data().pointer()).get(storage);
        return storage;
    }

    /**
     * A string array of {@code shape} rebuilt from its serialized storage (StringStorage layout) written in
     * {@code serializedOrder}. The storage must describe exactly {@code numWords} strings and nothing else.
     */
    private static INDArray stringArrayFromStorage(byte[] storage, long numWords, long[] shape, DataType dtype,
                                                   ByteOrder serializedOrder) {
        StringStorage.toHostOrder(storage, numWords, dtype, serializedOrder);
        StringStorage.checkStorage(storage, numWords, dtype);
        DataBuffer buffer = Nd4j.getDataBufferFactory().createStringBuffer(storage, numWords, dtype);
        return Nd4j.create(buffer, shape, Nd4j.getStrides(shape, 'c'), 0L, 'c', dtype);
    }

    // --- Other Helpers ---
    private static Map<String, String> enrichMetadata(Map<String, String> userMetadata) {
        Map<String, String> enriched = new HashMap<>();
        enriched.put(META_ND4J_FORMAT_VERSION, String.valueOf(ARRAY_LAYOUT_VERSION));
        enriched.put(META_ND4J_FORMAT_TYPE, FORMAT_TYPE_APPENDED);
        enriched.put(META_CREATION_TIME, String.valueOf(System.currentTimeMillis()));
        if (frameworkVersion == null) {
            synchronized(fwVersionLock) {
                if(frameworkVersion == null)
                    frameworkVersion = getFrameworkVersionInternal();
            }
        }
        if (!"unknown".equals(frameworkVersion))
            enriched.put(META_FRAMEWORK_VERSION, frameworkVersion);
        if (userMetadata != null)
            enriched.putAll(userMetadata);
        return enriched;
    }

    private static String getFrameworkVersionInternal() {
        try {
            Package p = Nd4j.class.getPackage();
            return p != null ? p.getImplementationVersion() : "unknown";
        } catch (Exception e) {
            return "unknown";
        }
    }
    /**
     * Helper to get variables with data, sorted descending by approximate byte size.
     * Note: Empty arrays (like those used for optional attention masks) are included
     * to ensure they are serialized properly.
     */
    private static List<SDVariable> getVariablesWithDataSorted(SameDiff sameDiff) {
        List<SDVariable> varsWithData = new ArrayList<>();
        if (sameDiff == null || sameDiff.variables() == null) return varsWithData;

        for (SDVariable var : sameDiff.variables()) {
            // Include VARIABLE and CONSTANT types that have arrays (including empty arrays)
            // Empty arrays are important for operations like attention that use empty masks
            if ((var.getVariableType() == VariableType.VARIABLE || var.getVariableType() == VariableType.CONSTANT)
                    && var.getArr() != null) {
                varsWithData.add(var);
            }
        }
        // Sort descending by approximate size in bytes (empty arrays will have size 0)
        varsWithData.sort((a, b) -> {
            INDArray arrA = a.getArr();
            INDArray arrB = b.getArr();
            long sizeA = (arrA != null && !arrA.isEmpty()) ? storedBytes(arrA) : 0;
            long sizeB = (arrB != null && !arrB.isEmpty()) ? storedBytes(arrB) : 0;
            return Long.compare(sizeB, sizeA); // Descending
        });
        return varsWithData;
    }

    /**
     * Creates a SameDiff instance containing only the graph structure (ops) and variable
     * definitions (stubs, including shape/type/control deps), but no large data arrays.
     * Uses shallow copy for Ops - WARNING: This might break ops with internal state if
     * the original SameDiff instance is modified after creating the shard.
     * ENHANCED: Now includes sub-instances in the graph shard.
     *
     * @param sameDiff The original SameDiff instance.
     * @return A new SameDiff instance representing the graph structure.
     */
    private static SameDiff createGraphShard(@NonNull SameDiff sameDiff) {
        log.info("Creating graph shard structure from original SameDiff instance...");
        SameDiff graphShard = SameDiff.create();
        graphShard.setLogExecution(false); // Don't log ops during this internal build

        // --- 1. Shallow Copy Ops ---
        log.info("Shallow copying {} operations for graph shard...", sameDiff.getOps().size());
        int opsCopiedCount = 0;
        int opsFailedCount = 0;
        for (Map.Entry<String, SameDiffOp> opEntry : sameDiff.getOps().entrySet()) {
            String opOwnName = opEntry.getKey();
            SameDiffOp originalOp = opEntry.getValue();
            DifferentialFunction originalDf = originalOp.getOp();

            if (originalDf == null) {
                log.warn("Original SameDiffOp metadata for '{}' has a null DifferentialFunction. Skipping copy.", opOwnName);
                opsFailedCount++;
                continue;
            }

            try {
                // Associate original op instance with the new graphShard
                // WARNING: Re-parenting the original op!
                originalDf.setSameDiff(graphShard);

                // Add to graphShard's op map, reusing the original DF instance
                graphShard.getOps().put(opOwnName, SameDiffOp.builder()
                        .name(opOwnName)
                        .op(originalDf) // Use the original function instance
                        .inputsToOp(copyList(originalOp.getInputsToOp())) // Copy metadata lists
                        .outputsOfOp(copyList(originalOp.getOutputsOfOp()))
                        .controlDeps(copyList(originalOp.getControlDeps()))
                        .controlDepFor(copyList(originalOp.getControlDepFor()))
                        .varControlDeps(copyList(originalOp.getVarControlDeps()))
                        .build());
                opsCopiedCount++;
                log.info("Shallow copied op '{}' into graph shard.", opOwnName);
            } catch (Exception e) {
                // Catch potential errors during metadata copying or map insertion
                log.error("Failed during shallow copy setup for op '{}' ({}). Graph shard might be incomplete.", opOwnName, originalDf.opName(), e);
                opsFailedCount++;
            }
        }
        log.info("Finished shallow copying operations. Copied: {}, Failed/Skipped: {}", opsCopiedCount, opsFailedCount);
        // --- End Op Copying ---

        // --- 2. Create Stubs for ALL Variables ---
        log.info("Creating variable stubs for graph shard ({} total variables)...", sameDiff.variables().size());
        int stubsCreated = 0;
        for (SDVariable var : sameDiff.variables()) {
            String name = var.name();
            if (name == null) {
                log.warn("Original variable has null name. Skipping stub creation.");
                continue;
            }
            // Skip if already added (shouldn't happen if ops don't add vars)
            if (graphShard.hasVariable(name)) {
                log.info("Variable stub '{}' already exists, skipping.", name);
                continue;
            }

            DataType dtype = var.dataType(); if (dtype == null || dtype == DataType.UNKNOWN) dtype = DataType.FLOAT; // Default
            long[] shape = var.getShape() != null ? var.getShape().clone() : null; // Clone shape
            VariableType type = var.getVariableType();

            SDVariable stub;
            switch (type) {
                case PLACEHOLDER: graphShard.placeHolder(name, dtype, shape); break;
                case CONSTANT: case VARIABLE: case ARRAY:
                    stub = new SDVariable(name, type, graphShard, shape, dtype); graphShard.addVariable(stub); break;
                case SEQUENCE: log.info("Skipping SEQUENCE var '{}'", name); continue;
                default: log.warn("Unhandled VariableType '{}' for var '{}'.", type, name); continue;
            }
            stubsCreated++;

            // Copy structural metadata (control dependencies)
            Variable originalVarMeta = sameDiff.getVariables().get(name);
            Variable stubVarMeta = graphShard.getVariables().get(name); // Get the *new* metadata obj
            if (originalVarMeta != null && stubVarMeta != null) {
                stubVarMeta.setControlDeps(copyList(originalVarMeta.getControlDeps()));
                stubVarMeta.setControlDepsForOp(copyList(originalVarMeta.getControlDepsForOp()));
                stubVarMeta.setControlDepsForVar(copyList(originalVarMeta.getControlDepsForVar()));
            } else if (originalVarMeta != null) { log.warn("Metadata mismatch for var '{}'", name); }
        }
        log.info("Finished creating variable stubs. Created {} stubs. Graph shard variable count: {}", stubsCreated, graphShard.variables().size());
        // --- End Stub Creation ---


        // --- 3. Establish Op -> Output Variable Links within graphShard ---
        // This ensures that variable stubs know which *copied* op produces them.
        log.info("Establishing op -> output variable links within graphShard...");
        int linksEstablished = 0; int linksFailed = 0;
        for (Map.Entry<String, Variable> entry : sameDiff.getVariables().entrySet()) { // Iterate original map for links
            String varName = entry.getKey(); Variable oMeta = entry.getValue(); String prodOpName = oMeta.getOutputOfOp();
            if (prodOpName != null) { // If it was an output of an op
                Variable sMeta = graphShard.getVariables().get(varName); // Find the corresponding stub
                boolean opExists = graphShard.getOps().containsKey(prodOpName); // Check if the op was copied
                if (sMeta != null && opExists) {
                    sMeta.setOutputOfOp(prodOpName); // Set the link on the stub's metadata
                    linksEstablished++;
                    log.info("Linked graphShard var '{}' as output of op '{}'", varName, prodOpName);
                } else {
                    linksFailed++;
                    // Log which part failed (stub or op)
                    log.warn("Could not establish link for variable '{}' as output of op '{}' in graphShard: Stub exists? {}, Copied Op exists? {}",
                            varName, prodOpName, (sMeta != null), opExists);
                }
            }
        }
        log.info("Finished establishing links. Established: {}, Failed: {}", linksEstablished, linksFailed);
        // --- End Link Establishment ---


        // --- 4. Set Training Config and Loss Variables ---
        if (sameDiff.getTrainingConfig() != null) {
            try {
                graphShard.setTrainingConfig(sameDiff.getTrainingConfig());
            }
            catch (Exception e) {
                graphShard.setTrainingConfig(sameDiff.getTrainingConfig());
                log.warn("Could not clone TrainingConfig", e);
            }
        }
        if (sameDiff.getLossVariables() != null) {
            for (String lossVar : sameDiff.getLossVariables()) {
                if(graphShard.hasVariable(lossVar)) {
                    graphShard.addLossVariable(lossVar);
                }
                else {
                    log.warn("Loss variable '{}' missing in graph shard stubs. Cannot mark as loss.", lossVar);
                }
            }
        }

        // --- 4b. Copy Outputs ---
        if (sameDiff.outputs() != null && !sameDiff.outputs().isEmpty()) {
            List<String> validOutputs = new ArrayList<>();
            for (String outName : sameDiff.outputs()) {
                if (graphShard.hasVariable(outName)) {
                    validOutputs.add(outName);
                } else {
                    log.warn("Output variable '{}' missing in graph shard stubs. Cannot mark as output.", outName);
                }
            }
            if (!validOutputs.isEmpty()) {
                graphShard.setOutputs(validOutputs);
                log.info("Copied {} output variables to graph shard: {}", validOutputs.size(), validOutputs);
            }
        }

        // --- 5. NEW: Copy Sub-instances ---
        Map<String, SameDiff> originalSubInstances = sameDiff.getSameDiffFunctionInstances();
        if (originalSubInstances != null && !originalSubInstances.isEmpty()) {
            log.info("Copying {} sub-instances to graph shard...", originalSubInstances.size());
            Map<String, SameDiff> shardSubInstances = new HashMap<>();
            int subInstancesCopied = 0;
            int subInstancesFailed = 0;

            for (Map.Entry<String, SameDiff> subEntry : originalSubInstances.entrySet()) {
                String subInstanceName = subEntry.getKey();
                SameDiff originalSubInstance = subEntry.getValue();

                if (subInstanceName == null || originalSubInstance == null) {
                    log.warn("Skipping null sub-instance name or SameDiff object. Name: {}", subInstanceName);
                    subInstancesFailed++;
                    continue;
                }

                try {
                    // Recursively create a graph shard for the sub-instance
                    // This ensures consistent structure across all levels
                    SameDiff subInstanceShard = createGraphShard(originalSubInstance);
                    shardSubInstances.put(subInstanceName, subInstanceShard);
                    subInstancesCopied++;
                    log.info("Copied sub-instance '{}' to graph shard", subInstanceName);
                } catch (Exception e) {
                    log.error("Failed to copy sub-instance '{}' to graph shard", subInstanceName, e);
                    subInstancesFailed++;
                }
            }

            if (!shardSubInstances.isEmpty()) {
                try {
                    // Set the sub-instances map using reflection
                    Field subInstancesField = SameDiff.class.getDeclaredField("sameDiffFunctionInstances");
                    subInstancesField.setAccessible(true);
                    subInstancesField.set(graphShard, shardSubInstances);
                    log.info("Successfully set {} sub-instances on graph shard", shardSubInstances.size());
                } catch (Exception e) {
                    log.error("Failed to set sub-instances map on graph shard via reflection", e);
                    subInstancesFailed += shardSubInstances.size();
                }
            }

            log.info("Finished copying sub-instances. Copied: {}, Failed: {}", subInstancesCopied, subInstancesFailed);
        }
        // --- End Sub-instances Copying ---

        log.info("Graph shard creation complete. Variables: {}, Ops: {}, Sub-instances: {}",
                graphShard.variables().size(), graphShard.getOps().size(),
                graphShard.getSameDiffFunctionInstances() != null ? graphShard.getSameDiffFunctionInstances().size() : 0);

        // Sanity check counts
        if(graphShard.variables().size() != sameDiff.variables().size())
            log.warn("Variable count mismatch! Original: {}, Shard: {}", sameDiff.variables().size(), graphShard.variables().size());
        if(graphShard.getOps().size() != sameDiff.getOps().size())
            log.warn("Op count mismatch! Original: {}, Shard: {}", sameDiff.getOps().size(), graphShard.getOps().size());

        Map<String, SameDiff> originalSubs = sameDiff.getSameDiffFunctionInstances();
        Map<String, SameDiff> shardSubs = graphShard.getSameDiffFunctionInstances();
        int originalSubCount = originalSubs != null ? originalSubs.size() : 0;
        int shardSubCount = shardSubs != null ? shardSubs.size() : 0;
        if(originalSubCount != shardSubCount)
            log.warn("Sub-instance count mismatch! Original: {}, Shard: {}", originalSubCount, shardSubCount);

        return graphShard;
    }

    /**
     * Helper to save a single variable shard.
     * MODIFIED to accept the map of large arrays to append for this shard.
     */
    private static void saveVariableShardHelper(
            @NonNull SameDiff varShard, // Contains stubs + small inline arrays for this shard
            @NonNull Map<String, INDArray> arraysToAppend, // ACTUAL large arrays for this shard
            @NonNull Map<String, GradientUpdater> shardUpdaterMap,
            @NonNull String baseName, int shardIndex,
            @NonNull Map<String, String> baseMetadata, @NonNull File parentDir,
            @NonNull List<File> savedShardFilesList, boolean saveUpdaterStateGlobal) throws IOException {

        Map<String, String> shardMetadata = new HashMap<>(baseMetadata);
        shardMetadata.put(META_SHARD_INDEX, String.valueOf(shardIndex));
        shardMetadata.put(META_SHARD_TYPE, "weights");

        boolean saveUpdaterForThisShard = false;
        if (saveUpdaterStateGlobal && shardUpdaterMap != null && !shardUpdaterMap.isEmpty()) {
            // Set the filtered map on varShard using reflection before serializing metadata
            try {
                Field updaterMapField = SameDiff.class.getDeclaredField("updaterMap");
                updaterMapField.setAccessible(true);
                updaterMapField.set(varShard, shardUpdaterMap); // Set on the stub SameDiff
                Field initField = SameDiff.class.getDeclaredField("initializedTraining");
                initField.setAccessible(true);
                initField.set(varShard, true);
                saveUpdaterForThisShard = true; // Mark for metadata serialization
            } catch (Exception e) {
                log.error("Failed to set filtered updater map on variable shard {} via reflection. Updater state will not be saved in metadata for this shard.", shardIndex, e);
            }
        } else if (saveUpdaterStateGlobal && shardContainsTrainableParams(varShard)) {
            log.warn("Updater state saving was requested, but no relevant updater state found for trainable parameters in variable shard {}.", shardIndex);
        }

        String tempShardName = String.format("%s.shard%d-of-%s.sdnb", baseName, shardIndex, "N");
        File shardFile = new File(parentDir, tempShardName);

        log.info("Saving variable shard {} ({} vars defined, {} large arrays to append) to temporary name: {}",
                shardIndex, varShard.variables().size(), arraysToAppend.size(), shardFile.getName());
        try {
            // *** Call the modified saveInternal, passing the arrays map ***
            saveInternal(varShard, shardFile, saveUpdaterForThisShard, shardMetadata, arraysToAppend);

            savedShardFilesList.add(shardFile);
            log.info(">>> Successfully saved variable shard {} and added {} to tracking list. List size now: {} <<<",
                    shardIndex, shardFile.getName(), savedShardFilesList.size());
        } catch(Exception e) {
            log.error("saveInternal FAILED for variable shard {}. File {} might be incomplete or missing. NOT adding to saved list.", shardIndex, shardFile.getName(), e);
            throw new IOException("Failed saving intermediate shard " + shardIndex + " to file " + shardFile.getAbsolutePath(), e);
        }
    }

    /**
     * Helper to rename shard files with the final count.
     * Throws IOException if renaming fails for any file.
     *
     * @param baseName Base name for files.
     * @param parentDir Directory containing the files.
     * @param tempShard0File The temporarily named graph shard file (e.g., shard0-of-N.sdnb).
     * @param tempVariableShardFiles List of temporarily named variable shard files.
     * @param finalTotalShards The final determined total number of shards.
     * @throws IOException if any rename operation fails.
     */
    private static void renameShardFiles(String baseName, File parentDir, File tempShard0File, List<File> tempVariableShardFiles, int finalTotalShards) throws IOException {
        boolean overallSuccess = true;
        List<String> failedRenames = new ArrayList<>();

        // --- Rename shard 0 ---
        String finalShard0Name = String.format("%s.shard0-of-%d.sdnb", baseName, finalTotalShards);
        File finalShard0File = new File(parentDir, finalShard0Name);
        if (!tempShard0File.exists()) {
            // This shouldn't happen if saving succeeded
            log.error("Temporary graph shard file '{}' does not exist before renaming.", tempShard0File.getAbsolutePath());
            overallSuccess = false;
            failedRenames.add(tempShard0File.getName() + " (source missing)");
        } else if (!tempShard0File.equals(finalShard0File)) {
            log.info("Renaming graph shard '{}' to '{}'", tempShard0File.getName(), finalShard0File.getName());
            // Attempt to delete target first if it exists (robustness)
            if (finalShard0File.exists() && !finalShard0File.delete()) {
                log.warn("Could not delete existing target file '{}' before renaming shard 0.", finalShard0File.getName());
                // Continue attempt, renameTo might handle it or fail
            }

            if (!tempShard0File.renameTo(finalShard0File)) {
                log.error("FAILED to rename graph shard file from '{}' to '{}'. Check permissions/locks in {}", tempShard0File.getName(), finalShard0File.getName(), parentDir.getAbsolutePath());
                overallSuccess = false;
                failedRenames.add(tempShard0File.getName() + " -> " + finalShard0File.getName());
            } else {
                log.info("Successfully renamed graph shard to {}", finalShard0File.getName());
            }
        } else {
            log.info("Graph shard temporary name already matches final name: {}", finalShard0File.getName());
        }

        // --- Rename variable shards ---
        for (int i = 0; i < tempVariableShardFiles.size(); i++) {
            File oldFile = tempVariableShardFiles.get(i);
            int shardIdx = i + 1; // Variable shards are 1-based index
            String finalName = String.format("%s.shard%d-of-%d.sdnb", baseName, shardIdx, finalTotalShards);
            File finalFile = new File(parentDir, finalName);

            if (!oldFile.exists()) {
                log.error("Temporary variable shard file '{}' does not exist before renaming.", oldFile.getAbsolutePath());
                overallSuccess = false;
                failedRenames.add(oldFile.getName() + " (source missing)");
                continue;
            } else if (!oldFile.equals(finalFile)) {
                log.info("Renaming variable shard {} from '{}' to '{}'", shardIdx, oldFile.getName(), finalFile.getName());
                if (finalFile.exists() && !finalFile.delete()) {
                    log.warn("Could not delete existing target file '{}' before renaming shard {}.", finalFile.getName(), shardIdx);
                }

                if (!oldFile.renameTo(finalFile)) {
                    log.error("FAILED to rename variable shard file from '{}' to '{}'. Check permissions/locks in {}", oldFile.getName(), finalFile.getName(), parentDir.getAbsolutePath());
                    overallSuccess = false;
                    failedRenames.add(oldFile.getName() + " -> " + finalFile.getName());
                } else {
                    log.info("Successfully renamed variable shard {} to {}", shardIdx, finalFile.getName());
                }
            } else {
                log.info("Variable shard {} temporary name already matches final name: {}", shardIdx, finalFile.getName());
            }
        }

        // If any rename failed, throw an exception to signal that saving is incomplete/corrupt
        if (!overallSuccess) {
            throw new IOException("Failed to rename one or more shard files to reflect final count of " + finalTotalShards +
                    ". Failed renames: " + failedRenames +
                    ". Check directory permissions and file locks: " + parentDir.getAbsolutePath());
        }
    }

    private static boolean shardContainsTrainableParams(SameDiff shard) {
        for (SDVariable var : shard.variables()) { if (var.getVariableType() == VariableType.VARIABLE)
            return true;
        }
        return false;
    }
    private static long calculateBaseMetadataSizeEstimate(SameDiff sd) {
        return 5*1024*1024 + (sd != null ? sd.getOps().size() * 1024 + sd.variables().size() * 256 : 0);
    }
    private static long calculateVariableMetadataSizeEstimate(SDVariable var) {
        return 512 + (var.name() != null ? var.name().length()*2 : 0) + (var.getShape() != null ? var.getShape().length * 8 : 0);
    }
    private static long calculateInlineArrayOverheadEstimate(INDArray arr) {
        return 256 + (arr != null ? (long)arr.dataType().width() : 0);
    } // Increased estimate
    private static List<String> copyList(List<String> list) {
        return list == null ? null : new ArrayList<>(list);
    }
    /**
     * Whether {@code file} is a single-file SDNB model: a regular file at least one header long
     * that starts with the SDNB magic. The rest of the header is checked when the file is loaded.
     */
    public static boolean isValidSdnbFile(File file) {
        if(!file.exists() || !file.isFile() || file.length() < HEADER_SIZE)
            return false;
        try(FileInputStream fis = new FileInputStream(file);
            DataInputStream dis = new DataInputStream(fis)) {
            byte[] magicRead = new byte[FILE_MAGIC.length];
            dis.readFully(magicRead);
            return Arrays.equals(FILE_MAGIC, magicRead); }
        catch (IOException e) {
            return false;
        }
    }
    private static int detectShardCount(File parentDir, String baseName) throws IOException { int numShards = -1; final String filePrefix = baseName + ".shard";
        File[] matchingFiles = parentDir.listFiles((dir, name) -> name.startsWith(filePrefix) && name.endsWith(".sdnb"));
        if (matchingFiles == null || matchingFiles.length == 0)
            throw new FileNotFoundException("No shard files matching pattern '" + filePrefix + "*.sdnb' found in " + parentDir.getAbsolutePath());
        Pattern p = Pattern.compile(Pattern.quote(baseName) + "\\.shard\\d+-of-(\\d+)\\.sdnb$");
        for (File f : matchingFiles) { Matcher m = p.matcher(f.getName());
            if (m.matches()) {
                try {
                    int count = Integer.parseInt(m.group(1));
                    if (numShards == -1)
                        numShards = count;
                    else if (numShards != count)
                        throw new IOException("Inconsistent shard counts (expected " + numShards + " found " + count + " in " + f.getName() + ")");
                } catch (NumberFormatException e) {
                    log.warn("Bad shard count in {}. Skipping.", f.getName());
                }
            }
        }
        if (numShards <= 0)
            throw new IOException("No valid shard count found in " + parentDir.getAbsolutePath());
        return numShards;
    }
    private static int createPlaceholdersVector(SameDiff sameDiff, FlatBufferBuilder bufferBuilder) {
        List<String> phList = new ArrayList<>();
        // Ensure variables map is accessed correctly
        if(sameDiff.getVariables() == null) return 0; // Should not happen in valid SameDiff
        for (Variable vMeta : sameDiff.getVariables().values()) {
            SDVariable v = vMeta.getVariable();
            if (v != null && v.isPlaceHolder() && v.name() != null) {
                phList.add(v.name());
            }
        }
        if (phList.isEmpty()) return 0; // Return 0 offset for empty vector
        int[] offsets = new int[phList.size()];
        // Create strings in reverse order for FlatBuffers efficiency
        for (int i = phList.size() - 1; i >= 0; i--) {
            offsets[i] = bufferBuilder.createString(phList.get(i));
        }
        return FlatGraph.createPlaceholdersVector(bufferBuilder, offsets);
    }

    private static int createLossVariablesVector(SameDiff sameDiff, FlatBufferBuilder bufferBuilder) {
        List<String> lossVars = sameDiff.getLossVariables();
        if (lossVars == null || lossVars.isEmpty()) return 0; // Return 0 offset for empty vector

        // Filter out potential nulls just in case
        List<String> nonNullLossVars = lossVars.stream().filter(Objects::nonNull).collect(Collectors.toList());
        if (nonNullLossVars.isEmpty()) return 0;

        int[] offsets = new int[nonNullLossVars.size()];
        // Create strings in reverse order
        for (int i = nonNullLossVars.size() - 1; i >= 0; i--) {
            offsets[i] = bufferBuilder.createString(nonNullLossVars.get(i));
        }
        return FlatGraph.createLossVariablesVector(bufferBuilder, offsets);
    }

    private static int createTrainingConfigOffset(SameDiff sameDiff, FlatBufferBuilder bufferBuilder) {
        TrainingConfig tc = sameDiff.getTrainingConfig();
        if (tc != null) {
            String json = tc.toJson();
            if (json != null && !json.isEmpty()) {
                // CreateString automatically handles caching if the same JSON appears multiple times
                return bufferBuilder.createString(json);
            }
        }
        return 0; // Return 0 offset if no config or empty JSON
    }

    /**
     * Helper to create Updater State Vector Offset.
     * Assumes updater state INDArrays are small enough to be serialized inline.
     */
    @SneakyThrows
    private static int createUpdaterStateOffset(SameDiff sameDiff, FlatBufferBuilder bufferBuilder,
                                                boolean includeUpdaterState) throws IOException { // Removed largeArrayNamesToExcludeData
        if (!includeUpdaterState || sameDiff.getUpdaterMap() == null || sameDiff.getUpdaterMap().isEmpty()) {
            return 0; // Return 0 offset if not saving state or map is empty/null
        }

        List<Integer> updaterOffsetsList = new ArrayList<>(); // Stores offsets of individual UpdaterState tables
        // Iterate through a sorted view for deterministic order
        List<Map.Entry<String, GradientUpdater>> sortedUpdaters = new ArrayList<>(sameDiff.getUpdaterMap().entrySet());
        sortedUpdaters.sort(Map.Entry.comparingByKey());

        for (Map.Entry<String, GradientUpdater> g : sortedUpdaters) {
            String paramName = g.getKey();
            GradientUpdater updater = g.getValue();
            if(paramName == null || updater == null) {
                log.warn("Skipping updater state for null parameter name or updater object (Param: {}).", paramName);
                continue;
            }
            // Ensure the variable this updater state belongs to actually exists
            if (!sameDiff.hasVariable(paramName)) {
                log.warn("Skipping updater state for parameter '{}' as the variable does not exist in the SameDiff instance.", paramName);
                continue;
            }


            int paramNameOffset = bufferBuilder.createString(paramName);
            int stateKeyVectorOffset = 0; // Default to 0 (empty vector)
            int stateValuesVectorOffset = 0; // Default to 0 (empty vector)
            Map<String, INDArray> state = updater.getState(); // Get the state map for this updater

            if (state != null && !state.isEmpty()) {
                List<Integer> keysOffsetsList = new ArrayList<>();
                List<Integer> valuesOffsetsList = new ArrayList<>();
                // Sort state entries for deterministic order
                List<Map.Entry<String, INDArray>> sortedState = new ArrayList<>(state.entrySet());
                sortedState.sort(Map.Entry.comparingByKey());

                for (Map.Entry<String, INDArray> e : sortedState) {
                    String key = e.getKey();
                    INDArray stateArr = e.getValue();
                    if (key == null || stateArr == null) {
                        log.warn("Skipping null key or null state array in updater for parameter '{}'. Key: {}", paramName, key);
                        continue;
                    }
                    // Updater state arrays are typically small, serialize inline using the dedicated helper
                    int arrOffset = serializeSmallNdArrayToFlatBuffer(stateArr, bufferBuilder); // Assume helper exists
                    if (arrOffset != 0) { // Only add if serialization succeeded and produced a non-empty array offset
                        keysOffsetsList.add(bufferBuilder.createString(key));
                        valuesOffsetsList.add(arrOffset);
                    } else {
                        log.warn("Failed to serialize updater state array '{}' for parameter '{}'. Skipping this state entry.", key, paramName);
                    }
                }
                // Create vectors only if we successfully serialized some state entries
                if (!keysOffsetsList.isEmpty()) {
                    // Build vectors in reverse for FlatBuffers builder internals
                    int[] keysOffsetsArray = new int[keysOffsetsList.size()];
                    for(int i=keysOffsetsList.size()-1; i>=0; i--) keysOffsetsArray[i] = keysOffsetsList.get(i);
                    stateKeyVectorOffset = UpdaterState.createUpdaterStateKeysVector(bufferBuilder, keysOffsetsArray);

                    int[] valuesOffsetsArray = new int[valuesOffsetsList.size()];
                    for(int i=valuesOffsetsList.size()-1; i>=0; i--) valuesOffsetsArray[i] = valuesOffsetsList.get(i);
                    stateValuesVectorOffset = UpdaterState.createUpdaterStateValuesVector(bufferBuilder, valuesOffsetsArray);
                }
            }
            // Create the UpdaterState table object
            updaterOffsetsList.add(UpdaterState.createUpdaterState(bufferBuilder, paramNameOffset, stateKeyVectorOffset, stateValuesVectorOffset));
        } // End loop over updaters

        if (updaterOffsetsList.isEmpty()) return 0; // Return 0 if no updaters were actually serialized

        // Create the final vector containing offsets to all the UpdaterState tables
        // Build in reverse order
        int[] finalUpdaterOffsets = new int[updaterOffsetsList.size()];
        for(int i=updaterOffsetsList.size()-1; i>=0; i--) finalUpdaterOffsets[i] = updaterOffsetsList.get(i);
        return FlatGraph.createUpdaterStateVector(bufferBuilder, finalUpdaterOffsets);
    }


} // End of SameDiffSerializer class
