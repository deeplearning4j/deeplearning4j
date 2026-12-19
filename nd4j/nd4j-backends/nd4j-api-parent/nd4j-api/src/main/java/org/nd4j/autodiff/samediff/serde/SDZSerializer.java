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

import lombok.NonNull;
import lombok.SneakyThrows;
import lombok.extern.slf4j.Slf4j;
import org.apache.commons.io.FileUtils;
import org.apache.commons.io.IOUtils;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.nd4j.autodiff.samediff.optimize.OptimizerSet;
import org.nd4j.common.base.Preconditions;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.util.ND4JFileUtils;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import org.nd4j.linalg.factory.Nd4j;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.CRC32;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import java.util.zip.ZipOutputStream;

/**
 * Utility class for saving and loading SameDiff models to/from a single ZIP archive (.sdz).
 * This class acts as a wrapper around {@link SameDiffSerializer}, handling the
 * creation and extraction of ZIP archives containing the internal .sdnb shard files.
 */
@Slf4j
public class SDZSerializer {

    private static final String SDZ_EXTENSION = ".sdz";
    private static final String INTERNAL_SDNB_EXTENSION = ".sdnb";
    private static final String INTERNAL_BASE_NAME = "model";
    private static final byte[] SDNB_MAGIC = "SDNB".getBytes();
    private static final long SDNB_HEADER_SIZE = 32;

    /**
     * Maximum total decompressed size allowed when extracting ZIP files (default: 10GB).
     * This limit protects against zip bomb attacks that could exhaust disk space.
     * Can be overridden via system property "nd4j.sdz.maxZipSize" (in bytes).
     */
    public static final long DEFAULT_MAX_TOTAL_UNCOMPRESSED_SIZE = 10L * 1024L * 1024L * 1024L; // 10GB

    /**
     * Maximum allowed compression ratio (uncompressed/compressed size).
     * Default is 100:1. Can be overridden via system property "nd4j.sdz.maxCompressionRatio".
     */
    public static final double DEFAULT_MAX_COMPRESSION_RATIO = 100.0;

    /**
     * Maximum number of entries allowed in a model ZIP file.
     * Can be overridden via system property "nd4j.sdz.maxZipEntries".
     */
    public static final int DEFAULT_MAX_ZIP_ENTRIES = 1000;

    private static long maxTotalUncompressedSize = getConfiguredMaxSize();
    private static double maxCompressionRatio = getConfiguredMaxRatio();
    private static int maxZipEntries = getConfiguredMaxEntries();

    /*
     * Model loading temporarily suppresses DSP compilation and CUDA graph capture because loading
     * constants is the peak-memory phase. SDZ models may be loaded concurrently, so this global
     * execution state must be managed as one shared scope. Independent snapshot/restore pairs race:
     * a loader entering after the first observes DSP=false and can restore that stale value last.
     */
    private static final Object MODEL_LOAD_EXECUTION_LOCK = new Object();
    private static int activeModelLoadExecutionScopes;
    private static boolean dspEnabledBeforeModelLoads;
    private static String cudaGraphsBeforeModelLoads;

    static ModelLoadExecutionScope suppressDspDuringModelLoad() {
        synchronized (MODEL_LOAD_EXECUTION_LOCK) {
            if (activeModelLoadExecutionScopes == 0) {
                dspEnabledBeforeModelLoads = InferenceSession.isDynamicShapePlanEnabled();
                cudaGraphsBeforeModelLoads =
                        System.getProperty(ND4JSystemProperties.DSP_CUDA_GRAPHS_ENABLED);
                InferenceSession.setDynamicShapePlanEnabled(false);
                System.setProperty(ND4JSystemProperties.DSP_CUDA_GRAPHS_ENABLED, "false");
            }
            activeModelLoadExecutionScopes++;
        }
        return new ModelLoadExecutionScope();
    }

    static final class ModelLoadExecutionScope implements AutoCloseable {
        private boolean closed;

        @Override
        public void close() {
            synchronized (MODEL_LOAD_EXECUTION_LOCK) {
                if (closed) {
                    return;
                }
                closed = true;
                activeModelLoadExecutionScopes--;
                if (activeModelLoadExecutionScopes != 0) {
                    return;
                }

                InferenceSession.setDynamicShapePlanEnabled(dspEnabledBeforeModelLoads);
                if (cudaGraphsBeforeModelLoads != null) {
                    System.setProperty(
                            ND4JSystemProperties.DSP_CUDA_GRAPHS_ENABLED,
                            cudaGraphsBeforeModelLoads);
                } else {
                    System.clearProperty(ND4JSystemProperties.DSP_CUDA_GRAPHS_ENABLED);
                }
                cudaGraphsBeforeModelLoads = null;
            }
        }
    }

    private static long getConfiguredMaxSize() {
        String prop = System.getProperty(ND4JSystemProperties.SDZ_MAX_ZIP_SIZE);
        if (prop != null) {
            try {
                return Long.parseLong(prop);
            } catch (NumberFormatException e) {
                log.warn("Invalid value for {}: {}, using default", ND4JSystemProperties.SDZ_MAX_ZIP_SIZE, prop);
            }
        }
        return DEFAULT_MAX_TOTAL_UNCOMPRESSED_SIZE;
    }

    private static double getConfiguredMaxRatio() {
        String prop = System.getProperty(ND4JSystemProperties.SDZ_MAX_ZIP_SIZE_RATIO);
        if (prop != null) {
            try {
                return Double.parseDouble(prop);
            } catch (NumberFormatException e) {
                log.warn("Invalid value for {}: {}, using default", ND4JSystemProperties.SDZ_MAX_ZIP_SIZE_RATIO, prop);
            }
        }
        return DEFAULT_MAX_COMPRESSION_RATIO;
    }

    private static int getConfiguredMaxEntries() {
        String prop = System.getProperty(ND4JSystemProperties.SDZ_MAX_ZIP_ENTRIES);
        if (prop != null) {
            try {
                return Integer.parseInt(prop);
            } catch (NumberFormatException e) {
                log.warn("Invalid value for {}: {}, using default", ND4JSystemProperties.SDZ_MAX_ZIP_ENTRIES, prop);
            }
        }
        return DEFAULT_MAX_ZIP_ENTRIES;
    }

    /**
     * Creates serializer working storage beside the related model whenever possible.
     * Native Image can otherwise bake the build host's {@code java.io.tmpdir} (for
     * example {@code /tmp}) into an Android image where that path is not writable.
     * Keeping multi-gigabyte SDNB staging beside the source/destination also avoids
     * an unnecessary cross-filesystem copy. The configured ND4J temp directory is
     * retained as a fallback for read-only model locations.
     */
    static Path createWorkingDirectory(File relatedFile, String prefix) throws IOException {
        Path related = relatedFile.toPath().toAbsolutePath().normalize();
        Path parent = related.getParent();
        IOException adjacentFailure = null;
        if (parent != null) {
            try {
                Files.createDirectories(parent);
                return Files.createTempDirectory(parent, prefix);
            } catch (IOException failure) {
                adjacentFailure = failure;
            }
        }

        Path configuredTemp = ND4JFileUtils.getTempDir().toPath().toAbsolutePath().normalize();
        try {
            Files.createDirectories(configuredTemp);
            return Files.createTempDirectory(configuredTemp, prefix);
        } catch (IOException fallbackFailure) {
            if (adjacentFailure != null) {
                adjacentFailure.addSuppressed(fallbackFailure);
                throw adjacentFailure;
            }
            throw fallbackFailure;
        }
    }

    /**
     * Set the maximum total uncompressed size allowed when extracting SDZ files.
     * @param maxSize Maximum size in bytes (must be positive)
     */
    public static void setMaxTotalUncompressedSize(long maxSize) {
        if (maxSize <= 0) throw new IllegalArgumentException("Max size must be positive, got " + maxSize);
        maxTotalUncompressedSize = maxSize;
    }

    /**
     * Set the maximum compression ratio allowed for ZIP entries.
     * @param maxRatio Maximum ratio (must be &gt;= 1.0)
     */
    public static void setMaxCompressionRatio(double maxRatio) {
        if (maxRatio < 1.0) throw new IllegalArgumentException("Max ratio must be >= 1.0, got " + maxRatio);
        maxCompressionRatio = maxRatio;
    }

    /**
     * Set the maximum number of entries allowed in SDZ files.
     * @param maxEntries Maximum entries (must be positive)
     */
    public static void setMaxZipEntries(int maxEntries) {
        if (maxEntries <= 0) throw new IllegalArgumentException("Max entries must be positive, got " + maxEntries);
        maxZipEntries = maxEntries;
    }

    /**
     * Saves the SameDiff model to a single ZIP archive (.sdz).
     * Internally uses SameDiffSerializer to create one or more .sdnb files in a
     * temporary directory, which are then zipped.
     *
     * @param sameDiff         The SameDiff instance to save.
     * @param outputZipFile    The path to the output ZIP file (should end with .sdz).
     * @param saveUpdaterState If true, include updater state in the internal shards.
     * @param metadata         Optional metadata passed to the internal SameDiffSerializer.
     * @throws IOException If saving or zipping fails.
     */
    @SneakyThrows
    public static void save(@NonNull SameDiff sameDiff, @NonNull File outputZipFile, boolean saveUpdaterState, Map<String, String> metadata) throws IOException {
        Preconditions.checkNotNull(sameDiff, "SameDiff instance cannot be null");
        Preconditions.checkNotNull(outputZipFile, "Output ZIP file path cannot be null.");

        Path tempDir = createWorkingDirectory(outputZipFile, "sdz-serializer-save-");
        File tempDirFile = tempDir.toFile();
        log.info("Created temporary directory for saving: {}", tempDirFile.getAbsolutePath());

        try {
            File internalSavePath = new File(tempDirFile, INTERNAL_BASE_NAME);
            log.info("Saving internal .sdnb representation to temp directory: {}", internalSavePath.getAbsolutePath());
            SameDiffSerializer.saveAutoShard(sameDiff, internalSavePath, saveUpdaterState, metadata);

            List<File> filesToZip = collectValidSdnbFiles(tempDirFile);

            if (filesToZip.isEmpty()) {
                log.error("No valid SDNB files found in directory structure: {}", tempDirFile.getAbsolutePath());
                debugDirectoryContents(tempDirFile);
                throw new IOException("Failed to find any valid SDNB files after saving");
            }

            log.info("Found {} valid SDNB file(s) to add to ZIP archive", filesToZip.size());
            log.info("Creating final ZIP archive: {}", outputZipFile.getAbsolutePath());
            createZipArchive(outputZipFile, filesToZip);

        } finally {
            try {
                FileUtils.deleteDirectory(tempDirFile);
                log.debug("Cleaned up temporary save directory: {}", tempDirFile.getAbsolutePath());
            } catch (IOException e) {
                log.warn("Failed to delete temporary save directory: {}", tempDirFile, e);
            }
        }
        log.info("Successfully saved SameDiff model to ZIP archive: {}", outputZipFile.getAbsolutePath());
    }

    /**
     * Saves the SameDiff model to a ZIP archive with graph optimization applied.
     * The model is first optimized using the default optimization passes, then saved.
     * This produces a more efficient model for inference.
     *
     * @param sameDiff         The SameDiff instance to save.
     * @param outputZipFile    The path to the output ZIP file (should end with .sdz).
     * @param saveUpdaterState If true, include updater state in the internal shards.
     * @param metadata         Optional metadata passed to the internal SameDiffSerializer.
     * @param requiredOutputs  The output variable names that must be preserved during optimization.
     *                         These are the outputs you will use for inference.
     * @throws IOException If saving or zipping fails.
     */
    @SneakyThrows
    public static void saveOptimized(@NonNull SameDiff sameDiff, @NonNull File outputZipFile,
                                     boolean saveUpdaterState, Map<String, String> metadata,
                                     @NonNull List<String> requiredOutputs) throws IOException {
        saveOptimized(sameDiff, outputZipFile, saveUpdaterState, metadata, requiredOutputs,
                GraphOptimizer.defaultOptimizations());
    }

    /**
     * Saves the SameDiff model to a ZIP archive with custom graph optimizations applied.
     * The model is first optimized using the provided optimization passes, then saved.
     *
     * @param sameDiff         The SameDiff instance to save.
     * @param outputZipFile    The path to the output ZIP file (should end with .sdz).
     * @param saveUpdaterState If true, include updater state in the internal shards.
     * @param metadata         Optional metadata passed to the internal SameDiffSerializer.
     * @param requiredOutputs  The output variable names that must be preserved during optimization.
     * @param optimizations    The list of optimization passes to apply.
     * @throws IOException If saving or zipping fails.
     */
    @SneakyThrows
    public static void saveOptimized(@NonNull SameDiff sameDiff, @NonNull File outputZipFile,
                                     boolean saveUpdaterState, Map<String, String> metadata,
                                     @NonNull List<String> requiredOutputs,
                                     @NonNull List<OptimizerSet> optimizations) throws IOException {
        Preconditions.checkNotNull(sameDiff, "SameDiff instance cannot be null");
        Preconditions.checkNotNull(outputZipFile, "Output ZIP file path cannot be null.");
        Preconditions.checkNotNull(requiredOutputs, "Required outputs cannot be null");
        Preconditions.checkArgument(!requiredOutputs.isEmpty(), "At least one required output must be specified");

        log.info("Applying graph optimizations before saving...");
        log.info("Required outputs: {}", requiredOutputs);
        log.info("Number of optimization passes: {}", optimizations.size());

        // Apply graph optimization - this creates a new optimized SameDiff instance
        SameDiff optimizedSd = GraphOptimizer.optimize(sameDiff, requiredOutputs, optimizations);

        int originalOps = sameDiff.getOps().size();
        int optimizedOps = optimizedSd.getOps().size();
        int originalVars = sameDiff.getVariables().size();
        int optimizedVars = optimizedSd.getVariables().size();

        log.info("Optimization complete. Original ops: {}, Optimized ops: {} (reduced by {})",
                originalOps, optimizedOps, originalOps - optimizedOps);
        log.info("Original variables: {}, Optimized variables: {} (reduced by {})",
                originalVars, optimizedVars, originalVars - optimizedVars);

        // Add optimization metadata
        Map<String, String> fullMetadata = new java.util.HashMap<>();
        if (metadata != null) {
            fullMetadata.putAll(metadata);
        }
        fullMetadata.put("optimized", "true");
        fullMetadata.put("optimization_timestamp", String.valueOf(System.currentTimeMillis()));
        fullMetadata.put("original_ops", String.valueOf(originalOps));
        fullMetadata.put("optimized_ops", String.valueOf(optimizedOps));
        fullMetadata.put("original_variables", String.valueOf(originalVars));
        fullMetadata.put("optimized_variables", String.valueOf(optimizedVars));
        fullMetadata.put("required_outputs", String.join(",", requiredOutputs));

        // Save the optimized model with metadata
        save(optimizedSd, outputZipFile, saveUpdaterState, fullMetadata);
    }

    /**
     * Convenience method to save an optimized model with a single output.
     *
     * @param sameDiff         The SameDiff instance to save.
     * @param outputZipFile    The path to the output ZIP file.
     * @param saveUpdaterState If true, include updater state.
     * @param requiredOutput   The single output variable name to preserve.
     * @throws IOException If saving fails.
     */
    @SneakyThrows
    public static void saveOptimized(@NonNull SameDiff sameDiff, @NonNull File outputZipFile,
                                     boolean saveUpdaterState, @NonNull String requiredOutput) throws IOException {
        saveOptimized(sameDiff, outputZipFile, saveUpdaterState, null,
                java.util.Collections.singletonList(requiredOutput));
    }

    /**
     * Collects all valid SDNB files from the temporary directory.
     * Validates each file to ensure it has proper SDNB format before including.
     */
    private static List<File> collectValidSdnbFiles(File tempDirFile) {
        List<File> validFiles = new ArrayList<>();

        // Find all potential files recursively
        List<File> allFiles = new ArrayList<>();
        findAllFilesRecursively(tempDirFile, allFiles);

        // Validate each file
        for (File file : allFiles) {
            if (isValidSdnbFile(file)) {
                validFiles.add(file);
                log.debug("Added valid SDNB file: {}", file.getName());
            } else {
                log.debug("Skipping invalid file: {}", file.getName());
            }
        }

        // Keep archive layout deterministic and put the graph shard (shard0)
        // ahead of variable-only shards. Native readers must still tolerate arbitrary
        // ZIP entry order, but canonical writers should not create that ambiguity.
        validFiles.sort(java.util.Comparator.comparing(File::getName));
        return validFiles;
    }

    /**
     * Validates if a file is a properly formatted SDNB file.
     */
    private static boolean isValidSdnbFile(File file) {
        if (file == null || !file.exists() || !file.isFile()) {
            return false;
        }

        if (file.length() < SDNB_HEADER_SIZE) {
            return false;
        }

        try (FileInputStream fis = new FileInputStream(file)) {
            byte[] magic = new byte[SDNB_MAGIC.length];
            int bytesRead = fis.read(magic);

            if (bytesRead != SDNB_MAGIC.length) {
                return false;
            }

            return Arrays.equals(SDNB_MAGIC, magic);
        } catch (IOException e) {
            log.debug("Error checking file magic for {}: {}", file.getName(), e.getMessage());
            return false;
        }
    }

    private static void findAllFilesRecursively(File directory, List<File> foundFiles) {
        if (!directory.isDirectory()) {
            return;
        }

        File[] files = directory.listFiles();
        if (files == null) {
            return;
        }

        for (File file : files) {
            if (file.isDirectory()) {
                findAllFilesRecursively(file, foundFiles);
            } else if (file.isFile()) {
                foundFiles.add(file);
            }
        }
    }

    private static void debugDirectoryContents(File directory) {
        log.error("Debug: Directory contents for {}", directory.getAbsolutePath());
        List<File> allFiles = new ArrayList<>();
        findAllFilesRecursively(directory, allFiles);

        for (File file : allFiles) {
            log.error("  File: {} (size: {}, valid SDNB: {})",
                    file.getName(), file.length(), isValidSdnbFile(file));
        }
    }

    /**
     * Loads a SameDiff model from a single ZIP archive (.sdz).
     * Extracts the internal .sdnb shard files to a temporary directory and then uses
     * the original SameDiffSerializer to load the model from those files.
     *
     * @param modelZipFile     Path to the .sdz model archive file.
     * @param loadUpdaterState If true, attempt to load updater state from the internal shards.
     * @return The loaded SameDiff instance.
     * @throws IOException If the file is not a valid ZIP, extraction fails, or loading fails.
     */
    @SneakyThrows
    public static SameDiff load(@NonNull File modelZipFile, boolean loadUpdaterState) throws IOException {
        return loadArchive(modelZipFile, loadUpdaterState, false);
    }

    /** CPU-only, private file-backed weights for inference/preparation on Linux/Android. */
    public static SameDiff loadFileBackedCpu(@NonNull File modelZipFile) throws IOException {
        Preconditions.checkState(Nd4j.getBackend().getClass().getName().contains(".cpu."),
                "File-backed SDZ loading requires the CPU backend");
        Preconditions.checkState(System.getProperty("os.name", "").equalsIgnoreCase("Linux"),
                "File-backed SDZ loading requires unlink-safe Linux/Android mappings");
        return loadArchive(modelZipFile, false, true);
    }

    @SneakyThrows
    private static SameDiff loadArchive(File modelZipFile, boolean loadUpdaterState,
                                        boolean fileBackedCpu) throws IOException {
        Preconditions.checkNotNull(modelZipFile, "Model ZIP file path cannot be null.");
        Preconditions.checkArgument(modelZipFile.exists() && modelZipFile.isFile(),
                "Model ZIP file does not exist or is not a file: %s", modelZipFile.getAbsolutePath());

        if (!isZipFile(modelZipFile)) {
            throw new IOException("File is not a valid ZIP archive: " + modelZipFile.getAbsolutePath());
        }

        // Loading constants is peak memory usage. Share one reference-counted suppression
        // scope across parallel SDZ loads so an overlapping loader cannot restore stale state.
        ModelLoadExecutionScope executionScope = suppressDspDuringModelLoad();

        long loadStart = System.currentTimeMillis();
        SameDiff loadedSameDiff = null;

        // Fast path: when all archive entries are STORED (uncompressed — the default written by
        // SDZSerializer.save()), read each .sdnb shard directly from the .sdz FileChannel at its
        // exact byte offset. Eliminates multi-GB temp directory extraction/writes and orphan dirs.
        Path tempDir = null;
        try {
            if (!fileBackedCpu) {
                loadedSameDiff = tryLoadStoredArchiveDirectly(modelZipFile, loadUpdaterState);
                if (loadedSameDiff != null) {
                    long loadMs = System.currentTimeMillis() - loadStart;
                    log.info("Loaded SameDiff model directly from STORED SDZ (zero temp extraction) in {}ms: {}",
                            loadMs, modelZipFile.getName());
                    return loadedSameDiff;
                }
            }

            // Fallback path (DEFLATED legacy archives, fileBackedCpu, or non-standard layouts):
            // Extract SDNB entries to temp files using ZipFile (random access, large buffer).
            tempDir = createWorkingDirectory(modelZipFile, "sdz-serializer-load-");
            File tempDirFile = tempDir.toFile();

            try (java.util.zip.ZipFile zipFile = new java.util.zip.ZipFile(modelZipFile)) {
                java.util.Enumeration<? extends ZipEntry> entries = zipFile.entries();
                byte[] extractBuffer = new byte[1024 * 1024]; // 1MB buffer for extraction
                int entryCount = 0;

                while (entries.hasMoreElements()) {
                    ZipEntry entry = entries.nextElement();
                    entryCount++;
                    if (entryCount > maxZipEntries) {
                        throw new IOException("Too many ZIP entries: " + entryCount + ", max: " + maxZipEntries);
                    }
                    if (entry.isDirectory()) continue;

                    // Zip Slip protection
                    File entryFile = new File(tempDirFile, entry.getName());
                    if (!entryFile.getCanonicalPath().startsWith(tempDirFile.getCanonicalPath() + File.separator)) {
                        throw new IOException("Zip Slip: " + entry.getName());
                    }

                    // Extract using ZipFile.getInputStream (random access, no sequential decompression)
                    boolean enforceZipBombLimit = entry.getMethod() != ZipEntry.STORED;
                    try (InputStream zis = zipFile.getInputStream(entry);
                         FileOutputStream fos = new FileOutputStream(entryFile);
                         BufferedOutputStream bos = new BufferedOutputStream(fos, 1024 * 1024)) {
                        long totalWritten = 0;
                        int len;
                        while ((len = zis.read(extractBuffer)) > 0) {
                            totalWritten += len;
                            if (enforceZipBombLimit && totalWritten > maxTotalUncompressedSize) {
                                throw new IOException("Uncompressed size exceeds limit: " + maxTotalUncompressedSize);
                            }
                            bos.write(extractBuffer, 0, len);
                        }
                    }
                }
            }

            File loadPath = determineLoadPath(tempDirFile);
            if (loadPath == null) {
                throw new IOException("No valid SDNB files found in ZIP: " + modelZipFile.getAbsolutePath());
            }

            loadedSameDiff = fileBackedCpu ? SameDiffSerializer.loadFileBackedCpu(loadPath)
                    : SameDiffSerializer.load(loadPath, loadUpdaterState);

        } finally {
            if (tempDir != null) {
                try {
                    FileUtils.deleteDirectory(tempDir.toFile());
                } catch (IOException e) {
                    log.warn("Failed to delete temporary load directory: {}", tempDir, e);
                }
            }
            executionScope.close();
        }

        if (loadedSameDiff == null) {
            throw new IOException("SameDiffSerializer.load returned null after loading from extracted files.");
        }
        long loadMs = System.currentTimeMillis() - loadStart;
        log.info("Loaded SameDiff model from SDZ in {}ms: {}", loadMs, modelZipFile.getName());
        return loadedSameDiff;
    }

    private static final int ZIP_LOC_SIG = 0x04034b50;
    private static final int ZIP_CD_SIG = 0x02014b50;
    private static final int ZIP_EOCD_SIG = 0x06054b50;
    private static final int ZIP64_EOCD_LOC_SIG = 0x07064b50;
    private static final int ZIP64_EOCD_SIG = 0x06064b50;
    private static final int ZIP64_EXTRA_ID = 0x0001;
    private static final Pattern SHARD_SLICE_PATTERN =
            Pattern.compile("^" + INTERNAL_BASE_NAME + "\\.shard(\\d+)-of-(\\d+)(?:\\" + INTERNAL_SDNB_EXTENSION + ")?$");

    private static void readChannelFully(FileChannel channel, ByteBuffer buf, long pos) throws IOException {
        long cur = pos;
        while (buf.hasRemaining()) {
            int n = channel.read(buf, cur);
            if (n < 0) {
                throw new EOFException("Unexpected EOF reading SDZ at offset " + cur);
            }
            cur += n;
        }
    }

    /**
     * Parses a STORED (uncompressed, ZIP or ZIP64) .sdz archive's Central Directory and Local File
     * Headers to obtain exact byte slices for every .sdnb entry, then loads directly from the open
     * {@link FileChannel} without extracting to a temporary directory.
     *
     * <p>Returns {@code null} if any entry is compressed/encrypted or uses a non-standard layout so
     * callers fall back cleanly to the extraction path.
     */
    static SameDiff tryLoadStoredArchiveDirectly(File modelZipFile, boolean loadUpdaterState) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(modelZipFile, "r");
             FileChannel channel = raf.getChannel()) {
            long fileSize = channel.size();
            if (fileSize < 22L) {
                return null;
            }

            // 1. Locate End of Central Directory (EOCD) within the last 64 KiB + 22 bytes.
            int tailLen = (int) Math.min(fileSize, 65535L + 22L);
            long tailStart = fileSize - tailLen;
            ByteBuffer tail = ByteBuffer.allocate(tailLen).order(ByteOrder.LITTLE_ENDIAN);
            readChannelFully(channel, tail, tailStart);

            int eocdRel = -1;
            for (int i = tailLen - 22; i >= 0; i--) {
                if (tail.getInt(i) == ZIP_EOCD_SIG) {
                    int commentLen = Short.toUnsignedInt(tail.getShort(i + 20));
                    if (i + 22 + commentLen == tailLen) {
                        eocdRel = i;
                        break;
                    }
                }
            }
            if (eocdRel < 0) {
                return null;
            }
            long eocdOffset = tailStart + eocdRel;
            int diskNum = Short.toUnsignedInt(tail.getShort(eocdRel + 4));
            int cdDisk = Short.toUnsignedInt(tail.getShort(eocdRel + 6));
            if (diskNum != 0 && diskNum != 0xFFFF) {
                return null;
            }
            if (cdDisk != 0 && cdDisk != 0xFFFF) {
                return null;
            }

            long entryCount = Short.toUnsignedInt(tail.getShort(eocdRel + 10));
            long cdSize = Integer.toUnsignedLong(tail.getInt(eocdRel + 12));
            long cdOffset = Integer.toUnsignedLong(tail.getInt(eocdRel + 16));

            // 2. Check for ZIP64 EOCD Locator immediately before EOCD (required for >4 GiB .sdz archives).
            if (eocdOffset >= 20L) {
                ByteBuffer loc = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN);
                readChannelFully(channel, loc, eocdOffset - 20L);
                if (loc.getInt(0) == ZIP64_EOCD_LOC_SIG) {
                    long zip64EocdOffset = loc.getLong(8);
                    if (zip64EocdOffset < 0 || zip64EocdOffset > fileSize - 56L) {
                        return null;
                    }
                    ByteBuffer z64 = ByteBuffer.allocate(56).order(ByteOrder.LITTLE_ENDIAN);
                    readChannelFully(channel, z64, zip64EocdOffset);
                    if (z64.getInt(0) != ZIP64_EOCD_SIG) {
                        return null;
                    }
                    if (z64.getInt(16) != 0 || z64.getInt(20) != 0) {
                        return null; // multi-disk ZIP64 unsupported on direct path
                    }
                    entryCount = z64.getLong(32);
                    cdSize = z64.getLong(40);
                    cdOffset = z64.getLong(48);
                } else if (entryCount == 0xFFFFL || cdSize == 0xFFFFFFFFL || cdOffset == 0xFFFFFFFFL) {
                    return null;
                }
            } else if (entryCount == 0xFFFFL || cdSize == 0xFFFFFFFFL || cdOffset == 0xFFFFFFFFL) {
                return null;
            }

            if (entryCount <= 0 || cdSize <= 0 || cdSize > 64L * 1024L * 1024L
                    || cdOffset < 0 || cdOffset > fileSize - cdSize) {
                return null;
            }
            if (entryCount > maxZipEntries) {
                throw new IOException("Too many ZIP entries: " + entryCount + ", max: " + maxZipEntries);
            }

            // 3. Read Central Directory and index all STORED SDNB entries.
            ByteBuffer cd = ByteBuffer.allocate((int) cdSize).order(ByteOrder.LITTLE_ENDIAN);
            readChannelFully(channel, cd, cdOffset);

            List<SameDiffSerializer.SdnbSlice> validSlices = new ArrayList<>();
            ByteBuffer locHdr = ByteBuffer.allocate(30).order(ByteOrder.LITTLE_ENDIAN);
            ByteBuffer magicBuf = ByteBuffer.allocate(SDNB_MAGIC.length);
            int pos = 0;
            for (long idx = 0; idx < entryCount; idx++) {
                if (pos + 46 > cdSize || cd.getInt(pos) != ZIP_CD_SIG) {
                    return null;
                }
                int gpFlag = Short.toUnsignedInt(cd.getShort(pos + 8));
                int method = Short.toUnsignedInt(cd.getShort(pos + 10));
                long compSize = Integer.toUnsignedLong(cd.getInt(pos + 20));
                long uncompSize = Integer.toUnsignedLong(cd.getInt(pos + 24));
                int nameLen = Short.toUnsignedInt(cd.getShort(pos + 28));
                int extraLen = Short.toUnsignedInt(cd.getShort(pos + 30));
                int commentLen = Short.toUnsignedInt(cd.getShort(pos + 32));
                long localHeaderOffset = Integer.toUnsignedLong(cd.getInt(pos + 42));

                int recordEnd = pos + 46 + nameLen + extraLen + commentLen;
                if (recordEnd > cdSize) {
                    return null;
                }

                String entryName = new String(cd.array(), pos + 46, nameLen, StandardCharsets.UTF_8);
                if (entryName.startsWith("/") || entryName.startsWith("\\")
                        || entryName.equals("..") || entryName.startsWith("../")
                        || entryName.contains("/../") || entryName.endsWith("/..")
                        || entryName.contains("\\")) {
                    throw new IOException("Zip Slip: " + entryName);
                }

                if ((gpFlag & 1) != 0) {
                    return null; // encrypted
                }

                // Parse ZIP64 extra field (0x0001) when any 32-bit field is saturated.
                if (uncompSize == 0xFFFFFFFFL || compSize == 0xFFFFFFFFL || localHeaderOffset == 0xFFFFFFFFL) {
                    int ep = pos + 46 + nameLen;
                    int epEnd = ep + extraLen;
                    boolean foundZip64 = false;
                    while (ep + 4 <= epEnd) {
                        int hdrId = Short.toUnsignedInt(cd.getShort(ep));
                        int fldLen = Short.toUnsignedInt(cd.getShort(ep + 2));
                        ep += 4;
                        if (ep + fldLen > epEnd) {
                            return null;
                        }
                        if (hdrId == ZIP64_EXTRA_ID) {
                            int fp = ep;
                            int fpEnd = ep + fldLen;
                            if (uncompSize == 0xFFFFFFFFL) {
                                if (fp + 8 > fpEnd) return null;
                                uncompSize = cd.getLong(fp);
                                fp += 8;
                            }
                            if (compSize == 0xFFFFFFFFL) {
                                if (fp + 8 > fpEnd) return null;
                                compSize = cd.getLong(fp);
                                fp += 8;
                            }
                            if (localHeaderOffset == 0xFFFFFFFFL) {
                                if (fp + 8 > fpEnd) return null;
                                localHeaderOffset = cd.getLong(fp);
                                fp += 8;
                            }
                            foundZip64 = true;
                            break;
                        }
                        ep += fldLen;
                    }
                    if (!foundZip64) {
                        return null;
                    }
                }

                pos = recordEnd;
                if (entryName.endsWith("/")) {
                    continue;
                }
                if (method != ZipEntry.STORED || compSize != uncompSize || uncompSize < 0) {
                    return null; // compressed entry -> fall back to ZipFile extraction
                }
                if (localHeaderOffset < 0 || localHeaderOffset > fileSize - 30L) {
                    return null;
                }

                locHdr.clear();
                readChannelFully(channel, locHdr, localHeaderOffset);
                if (locHdr.getInt(0) != ZIP_LOC_SIG
                        || Short.toUnsignedInt(locHdr.getShort(8)) != ZipEntry.STORED) {
                    return null;
                }
                int locNameLen = Short.toUnsignedInt(locHdr.getShort(26));
                int locExtraLen = Short.toUnsignedInt(locHdr.getShort(28));
                long dataOffset = localHeaderOffset + 30L + locNameLen + locExtraLen;
                if (dataOffset < 0 || dataOffset > fileSize - uncompSize) {
                    return null;
                }

                if (uncompSize >= SDNB_HEADER_SIZE) {
                    magicBuf.clear();
                    readChannelFully(channel, magicBuf, dataOffset);
                    if (Arrays.equals(SDNB_MAGIC, magicBuf.array())) {
                        validSlices.add(new SameDiffSerializer.SdnbSlice(entryName, dataOffset, uncompSize));
                    }
                }
            }

            if (validSlices.isEmpty()) {
                return null;
            }

            // 4. Mirror determineLoadPath() selection over the indexed SDNB slices.
            if (validSlices.size() == 1) {
                SameDiffSerializer.SdnbSlice s = validSlices.get(0);
                return SameDiffSerializer.loadInternalFromChannel(channel, s.baseOffset, s.size,
                        modelZipFile.getAbsolutePath() + "!" + s.name, loadUpdaterState, null);
            }

            for (String preferred : new String[]{INTERNAL_BASE_NAME + INTERNAL_SDNB_EXTENSION, INTERNAL_BASE_NAME}) {
                for (SameDiffSerializer.SdnbSlice s : validSlices) {
                    if (preferred.equals(s.name)) {
                        return SameDiffSerializer.loadInternalFromChannel(channel, s.baseOffset, s.size,
                                modelZipFile.getAbsolutePath() + "!" + s.name, loadUpdaterState, null);
                    }
                }
            }

            // Sharded archive: model.shard0-of-N.sdnb .. model.shard(N-1)-of-N.sdnb
            Map<Integer, SameDiffSerializer.SdnbSlice> shardsByIdx = new HashMap<>();
            int expectedTotal = -1;
            for (SameDiffSerializer.SdnbSlice s : validSlices) {
                Matcher m = SHARD_SLICE_PATTERN.matcher(s.name);
                if (m.matches()) {
                    int shardIdx = Integer.parseInt(m.group(1));
                    int shardTotal = Integer.parseInt(m.group(2));
                    if (expectedTotal < 0) {
                        expectedTotal = shardTotal;
                    } else if (expectedTotal != shardTotal) {
                        return null;
                    }
                    shardsByIdx.put(shardIdx, s);
                }
            }
            if (expectedTotal > 0 && shardsByIdx.containsKey(0)) {
                List<SameDiffSerializer.SdnbSlice> ordered = new ArrayList<>(shardsByIdx.size());
                for (int i = 0; i < expectedTotal; i++) {
                    SameDiffSerializer.SdnbSlice s = shardsByIdx.get(i);
                    if (s != null) {
                        ordered.add(s);
                    }
                }
                return SameDiffSerializer.loadShardedFromChannel(channel, ordered,
                        modelZipFile.getAbsolutePath(), loadUpdaterState);
            }

            return null; // unusual layout -> fall back to extraction path
        }
    }

    /**
     * Loads a SameDiff model from a ZIP archive with intelligent background transfer monitoring.
     * This overload uses ModelLoadingContext for optimized model loading:
     * <ul>
     *   <li>Pre-analyzes model size from manifest</li>
     *   <li>Selects optimal target device (GPU/CPU) based on available memory</li>
     *   <li>Schedules background async transfers for better performance</li>
     *   <li>Logs transfer metrics and statistics on close</li>
     * </ul>
     *
     * @param modelZipFile     Path to the .sdz model archive file.
     * @param loadUpdaterState If true, attempt to load updater state from the internal shards.
     * @param context          The ModelLoadingContext for optimized loading and transfer monitoring.
     * @return The loaded SameDiff instance.
     * @throws IOException If the file is not a valid ZIP, extraction fails, or loading fails.
     */
    @SneakyThrows
    public static SameDiff load(@NonNull File modelZipFile, boolean loadUpdaterState, @NonNull ModelLoadingContext context) throws IOException {
        Preconditions.checkNotNull(modelZipFile, "Model ZIP file path cannot be null.");
        Preconditions.checkNotNull(context, "ModelLoadingContext cannot be null.");
        Preconditions.checkArgument(modelZipFile.exists() && modelZipFile.isFile(),
                "Model ZIP file does not exist or is not a file: %s", modelZipFile.getAbsolutePath());

        if (!isZipFile(modelZipFile)) {
            throw new IOException("File is not a valid ZIP archive: " + modelZipFile.getAbsolutePath());
        }

        // Loading constants is peak memory usage. Share one reference-counted suppression
        // scope across parallel SDZ loads so an overlapping loader cannot restore stale state.
        ModelLoadExecutionScope executionScope = suppressDspDuringModelLoad();

        log.info("Loading model with intelligent context: target={}, totalSize={}",
                context.getTargetDevice().getDeviceId(),
                context.getSizeInfo().toSummaryString());

        long loadStart = System.currentTimeMillis();
        Path tempDir = null;
        SameDiff loadedSameDiff;

        try {
            // Extract using ZipFile for random access (same as non-context load)
            tempDir = createWorkingDirectory(modelZipFile, "sdz-serializer-load-");
            File tempDirFile = tempDir.toFile();

            try (java.util.zip.ZipFile zipFile = new java.util.zip.ZipFile(modelZipFile)) {
                java.util.Enumeration<? extends ZipEntry> entries = zipFile.entries();
                byte[] extractBuffer = new byte[1024 * 1024];
                int entryCount = 0;

                while (entries.hasMoreElements()) {
                    ZipEntry entry = entries.nextElement();
                    entryCount++;
                    if (entryCount > maxZipEntries) {
                        throw new IOException("Too many ZIP entries: " + entryCount);
                    }
                    if (entry.isDirectory()) continue;

                    File entryFile = new File(tempDirFile, entry.getName());
                    if (!entryFile.getCanonicalPath().startsWith(tempDirFile.getCanonicalPath() + File.separator)) {
                        throw new IOException("Zip Slip: " + entry.getName());
                    }

                    boolean enforceZipBombLimit = entry.getMethod() != ZipEntry.STORED;
                    try (InputStream zis = zipFile.getInputStream(entry);
                         FileOutputStream fos = new FileOutputStream(entryFile);
                         BufferedOutputStream bos = new BufferedOutputStream(fos, 1024 * 1024)) {
                        long totalWritten = 0;
                        int len;
                        while ((len = zis.read(extractBuffer)) > 0) {
                            totalWritten += len;
                            if (enforceZipBombLimit && totalWritten > maxTotalUncompressedSize) {
                                throw new IOException("Uncompressed size exceeds limit");
                            }
                            bos.write(extractBuffer, 0, len);
                        }
                    }
                }
            }

            File loadPath = determineLoadPath(tempDirFile);
            if (loadPath == null) {
                throw new IOException("No valid SDNB files found in ZIP: " + modelZipFile.getAbsolutePath());
            }

            loadedSameDiff = SameDiffSerializer.load(loadPath, loadUpdaterState, context);

        } finally {
            if (tempDir != null) {
                try {
                    FileUtils.deleteDirectory(tempDir.toFile());
                } catch (IOException e) {
                    log.warn("Failed to delete temporary load directory: {}", tempDir, e);
                }
            }
            executionScope.close();
        }

        if (loadedSameDiff == null) {
            throw new IOException("SameDiffSerializer.load returned null after loading from extracted files.");
        }
        long loadMs = System.currentTimeMillis() - loadStart;
        log.info("Loaded SameDiff model from SDZ with context in {}ms: {}", loadMs, modelZipFile.getName());
        return loadedSameDiff;
    }

    /**
     * Loads a SameDiff model with automatic intelligent loading.
     * Creates a ModelLoadingContext automatically, analyzes the model, and selects
     * the optimal device for loading.
     *
     * @param modelZipFile     Path to the .sdz model archive file.
     * @param loadUpdaterState If true, attempt to load updater state from the internal shards.
     * @param useIntelligentLoading If true, uses ModelLoadingContext for optimized loading.
     * @return The loaded SameDiff instance.
     * @throws IOException If loading fails.
     */
    @SneakyThrows
    public static SameDiff load(@NonNull File modelZipFile, boolean loadUpdaterState, boolean useIntelligentLoading) throws IOException {
        if (!useIntelligentLoading) {
            return load(modelZipFile, loadUpdaterState);
        }

        // Use intelligent loading with automatic context
        try (ModelLoadingContext context = ModelLoadingContext.forModel(modelZipFile)) {
            return load(modelZipFile, loadUpdaterState, context);
        }
    }

    /**
     * Lightweight post-save validation of a {@code .sdz} archive without loading all weight shards
     * into memory. Verifies ZIP central directory integrity, Zip Slip and entry bounds, every
     * {@code .sdnb} entry's 32-byte SDNB header/manifest offsets, shard continuity
     * ({@code shard0..shard(N-1)}), and deserializes ONLY the graph-structure shard (or single
     * {@code .sdnb} file if unsharded) to return the validated op count.
     *
     * @param modelZipFile Path to the {@code .sdz} archive to validate.
     * @return Number of ops present in the validated graph structure.
     * @throws IOException If the archive is corrupt, incomplete, or its graph shard fails to load.
     */
    public static int validateArchive(@NonNull File modelZipFile) throws IOException {
        Preconditions.checkNotNull(modelZipFile, "Model ZIP file path cannot be null.");
        if (!modelZipFile.exists() || !modelZipFile.isFile() || !isZipFile(modelZipFile)) {
            throw new IOException("File is not a valid ZIP archive: " + modelZipFile.getAbsolutePath());
        }

        java.util.regex.Pattern shardPattern = java.util.regex.Pattern.compile(
                "^(.+)\\.shard(\\d+)-of-(\\d+)\\" + INTERNAL_SDNB_EXTENSION + "$");
        ZipEntry graphEntry = null;
        int declaredShardTotal = -1;
        java.util.Set<Integer> foundShards = new java.util.HashSet<>();
        int validSdnbEntries = 0;

        Path tempDir = createWorkingDirectory(modelZipFile, "sdz-serializer-validate-");
        File tempDirFile = tempDir.toFile();
        String canonicalTempPath = tempDirFile.getCanonicalPath();
        ModelLoadExecutionScope executionScope = suppressDspDuringModelLoad();
        try (java.util.zip.ZipFile zipFile = new java.util.zip.ZipFile(modelZipFile)) {
            java.util.Enumeration<? extends ZipEntry> entries = zipFile.entries();
            int entryCount = 0;
            while (entries.hasMoreElements()) {
                ZipEntry entry = entries.nextElement();
                entryCount++;
                if (entryCount > maxZipEntries) {
                    throw new IOException("Too many ZIP entries: " + entryCount + ", max: " + maxZipEntries);
                }
                if (entry.isDirectory()) {
                    continue;
                }
                File target = new File(tempDirFile, entry.getName());
                if (!target.getCanonicalPath().startsWith(canonicalTempPath + File.separator)) {
                    throw new IOException("Zip Slip: " + entry.getName());
                }

                long entrySize = entry.getSize();
                if (entrySize >= 0 && entrySize < SDNB_HEADER_SIZE) {
                    continue;
                }

                byte[] headerBytes = new byte[(int) SDNB_HEADER_SIZE];
                int readTotal = 0;
                try (InputStream zis = zipFile.getInputStream(entry)) {
                    while (readTotal < headerBytes.length) {
                        int n = zis.read(headerBytes, readTotal, headerBytes.length - readTotal);
                        if (n < 0) {
                            break;
                        }
                        readTotal += n;
                    }
                }
                if (readTotal < SDNB_HEADER_SIZE) {
                    continue;
                }
                ByteBuffer hdr = ByteBuffer.wrap(headerBytes).order(ByteOrder.BIG_ENDIAN);
                byte[] magic = new byte[SDNB_MAGIC.length];
                hdr.get(magic);
                if (!Arrays.equals(SDNB_MAGIC, magic)) {
                    continue;
                }
                int version = hdr.getInt();
                long manifestOffset = hdr.getLong();
                long manifestLength = hdr.getLong();
                long metadataOffset = hdr.getLong();
                if (version != 1 || metadataOffset != SDNB_HEADER_SIZE
                        || manifestOffset < SDNB_HEADER_SIZE || manifestLength < 0
                        || (entrySize >= 0 && (manifestOffset > entrySize
                        || manifestLength > entrySize - manifestOffset))) {
                    throw new IOException("Corrupt SDNB header in ZIP entry '" + entry.getName()
                            + "' (version=" + version + ", metadataOffset=" + metadataOffset
                            + ", manifestOffset=" + manifestOffset + ", manifestLength=" + manifestLength
                            + ", entrySize=" + entrySize + ")");
                }

                validSdnbEntries++;
                String fileName = new File(entry.getName()).getName();
                java.util.regex.Matcher matcher = shardPattern.matcher(fileName);
                if (matcher.matches()) {
                    int shardIdx = Integer.parseInt(matcher.group(2));
                    int shardTotal = Integer.parseInt(matcher.group(3));
                    if (declaredShardTotal < 0) {
                        declaredShardTotal = shardTotal;
                    } else if (declaredShardTotal != shardTotal) {
                        throw new IOException("Inconsistent SDNB shard count in ZIP: "
                                + declaredShardTotal + " vs " + shardTotal);
                    }
                    foundShards.add(shardIdx);
                    if (shardIdx == 0) {
                        graphEntry = entry;
                    }
                } else if (graphEntry == null) {
                    graphEntry = entry;
                }
            }

            if (validSdnbEntries == 0 || graphEntry == null) {
                throw new IOException("No valid SDNB graph entry found in ZIP: " + modelZipFile.getAbsolutePath());
            }
            if (declaredShardTotal > 0) {
                if (foundShards.size() != declaredShardTotal) {
                    throw new IOException("Incomplete SDNB shard set in ZIP: found "
                            + foundShards.size() + " of " + declaredShardTotal);
                }
                for (int i = 0; i < declaredShardTotal; i++) {
                    if (!foundShards.contains(i)) {
                        throw new IOException("Missing SDNB shard " + i + " of " + declaredShardTotal
                                + " in ZIP: " + modelZipFile.getAbsolutePath());
                    }
                }
            }

            File extractedGraph = new File(tempDirFile, new File(graphEntry.getName()).getName());
            byte[] copyBuf = new byte[1024 * 1024];
            boolean enforceZipBombLimit = graphEntry.getMethod() != ZipEntry.STORED;
            try (InputStream zis = zipFile.getInputStream(graphEntry);
                 FileOutputStream fos = new FileOutputStream(extractedGraph);
                 BufferedOutputStream bos = new BufferedOutputStream(fos, 1024 * 1024)) {
                long totalWritten = 0;
                int len;
                while ((len = zis.read(copyBuf)) > 0) {
                    totalWritten += len;
                    if (enforceZipBombLimit && totalWritten > maxTotalUncompressedSize) {
                        throw new IOException("Uncompressed size exceeds limit: " + maxTotalUncompressedSize);
                    }
                    bos.write(copyBuf, 0, len);
                }
            }

            SameDiff graphOnly = SameDiffSerializer.loadSingleSdnbFile(extractedGraph, false);
            if (graphOnly == null) {
                throw new IOException("Graph shard deserialization returned null for: " + modelZipFile.getAbsolutePath());
            }
            try {
                return graphOnly.ops() == null ? 0 : graphOnly.ops().length;
            } finally {
                graphOnly.close();
            }
        } finally {
            try {
                FileUtils.deleteDirectory(tempDirFile);
            } catch (IOException e) {
                log.warn("Failed to delete temporary validation directory: {}", tempDirFile, e);
            }
            executionScope.close();
        }
    }

    /**
     * Determines the correct file path within the extraction directory
     * to pass to the original SameDiffSerializer.load method.
     * Prioritizes valid SDNB files over naming conventions.
     */
    private static File determineLoadPath(File extractedDir) {
        File[] allFiles = extractedDir.listFiles();
        if (allFiles == null || allFiles.length == 0) {
            log.error("No files found in extraction directory: {}", extractedDir.getAbsolutePath());
            return null;
        }

        log.debug("Files found in extraction directory: {}", Arrays.toString(allFiles));

        // First, find all valid SDNB files
        List<File> validSdnbFiles = new ArrayList<>();
        for (File file : allFiles) {
            if (isValidSdnbFile(file)) {
                validSdnbFiles.add(file);
            }
        }

        if (validSdnbFiles.isEmpty()) {
            log.error("No valid SDNB files found in extraction directory");
            debugDirectoryContents(extractedDir);
            return null;
        }

        // If only one valid file, use it
        if (validSdnbFiles.size() == 1) {
            log.debug("Found single valid SDNB file: {}", validSdnbFiles.get(0).getName());
            return validSdnbFiles.get(0);
        }

        // Multiple files - look for preferred patterns

        // Try single file with extension first
        File singleFile = new File(extractedDir, INTERNAL_BASE_NAME + INTERNAL_SDNB_EXTENSION);
        if (isValidSdnbFile(singleFile)) {
            log.debug("Using single file with extension: {}", singleFile.getName());
            return singleFile;
        }

        // Try single file without extension
        File noExtensionFile = new File(extractedDir, INTERNAL_BASE_NAME);
        if (isValidSdnbFile(noExtensionFile)) {
            log.debug("Using single file without extension: {}", noExtensionFile.getName());
            return noExtensionFile;
        }

        // Check for sharded files with extension
        File[] shardFiles = extractedDir.listFiles((dir, name) ->
                name.matches(INTERNAL_BASE_NAME + "\\.shard\\d+-of-\\d+\\" + INTERNAL_SDNB_EXTENSION + "$"));
        if (shardFiles != null && shardFiles.length > 0) {
            // Validate at least one shard file
            for (File shardFile : shardFiles) {
                if (isValidSdnbFile(shardFile)) {
                    log.debug("Found valid sharded files with extension, using base: {}", INTERNAL_BASE_NAME);
                    return new File(extractedDir, INTERNAL_BASE_NAME);
                }
            }
        }

        // Check for sharded files without extension
        File[] shardedFilesWithoutExtension = extractedDir.listFiles((dir, name) ->
                name.matches(INTERNAL_BASE_NAME + "\\.shard\\d+-of-\\d+$"));
        if (shardedFilesWithoutExtension != null && shardedFilesWithoutExtension.length > 0) {
            // Validate at least one shard file
            for (File shardFile : shardedFilesWithoutExtension) {
                if (isValidSdnbFile(shardFile)) {
                    log.debug("Found valid sharded files without extension, using base: {}", INTERNAL_BASE_NAME);
                    return new File(extractedDir, INTERNAL_BASE_NAME);
                }
            }
        }

        // If we have valid files but no preferred pattern, use the first valid one
        File firstValid = validSdnbFiles.get(0);
        log.warn("No preferred file pattern found, using first valid SDNB file: {}", firstValid.getName());
        return firstValid;
    }

    private static void createZipArchive(File outputZipFile, List<File> filesToAdd) throws IOException {
        List<File> existingFiles = new ArrayList<>();
        for (File file : filesToAdd) {
            if (file.exists() && file.isFile()) {
                existingFiles.add(file);
            } else {
                log.warn("File does not exist or is not a regular file: {}", file.getAbsolutePath());
            }
        }

        if (existingFiles.isEmpty()) {
            throw new IOException("No valid files to add to the ZIP archive");
        }

        File parent = outputZipFile.getParentFile();
        if(parent != null && !parent.exists() && !parent.mkdirs()) {
            throw new IOException("Could not create parent directory for ZIP file: " + parent.getAbsolutePath());
        }

        try (FileOutputStream fos = new FileOutputStream(outputZipFile);
             BufferedOutputStream bos = new BufferedOutputStream(fos);
             ZipOutputStream zos = new ZipOutputStream(bos)) {

            // Use STORED (no compression) for SDNB files. Neural network weights are
            // high-entropy binary data that compresses poorly (~1% reduction). Skipping
            // compression eliminates CPU overhead on both save and load.
            zos.setMethod(ZipOutputStream.STORED);

            byte[] buffer = new byte[65536];
            for (File file : existingFiles) {
                if (!file.exists() || !file.isFile()) {
                    log.warn("File disappeared between initial check and ZIP addition: {}", file.getAbsolutePath());
                    continue;
                }

                String entryName = file.getName();
                log.debug("Adding ZIP entry (STORED): {} from {}", entryName, file.getAbsolutePath());

                // STORED entries require size and CRC32 upfront
                long fileSize = file.length();
                CRC32 crc = new CRC32();
                try (FileInputStream crcFis = new FileInputStream(file);
                     BufferedInputStream crcBis = new BufferedInputStream(crcFis, 65536)) {
                    int len;
                    while ((len = crcBis.read(buffer)) > 0) {
                        crc.update(buffer, 0, len);
                    }
                }

                ZipEntry zipEntry = new ZipEntry(entryName);
                zipEntry.setMethod(ZipEntry.STORED);
                zipEntry.setSize(fileSize);
                zipEntry.setCompressedSize(fileSize);
                zipEntry.setCrc(crc.getValue());
                zos.putNextEntry(zipEntry);

                try (FileInputStream fis = new FileInputStream(file);
                     BufferedInputStream bis = new BufferedInputStream(fis, 65536)) {
                    int len;
                    while ((len = bis.read(buffer)) > 0) {
                        zos.write(buffer, 0, len);
                    }
                }
                zos.closeEntry();
            }

            zos.flush();
        } catch (IOException e) {
            try {
                if(outputZipFile.exists()) {
                    outputZipFile.delete();
                }
            } catch (Exception ignored) {}
            throw new IOException("Failed to create ZIP archive: " + outputZipFile.getAbsolutePath(), e);
        }
    }

    private static void extractZip(File zipFile, File targetDir) throws IOException {
        String canonicalTargetPath = targetDir.getCanonicalPath();
        if (!targetDir.exists() && !targetDir.mkdirs()) {
            throw new IOException("Could not create target directory for extraction: " + targetDir.getAbsolutePath());
        }

        byte[] buffer = new byte[8192];
        long totalBytesExtracted = 0;
        int entryCount = 0;

        try (ZipInputStream zis = new ZipInputStream(new BufferedInputStream(new FileInputStream(zipFile)))) {
            ZipEntry entry;
            while ((entry = zis.getNextEntry()) != null) {
                // Check entry count limit
                entryCount++;
                if (entryCount > maxZipEntries) {
                    throw new IOException("Potential zip bomb detected: too many entries. " +
                            "Found " + entryCount + " entries, maximum allowed is " + maxZipEntries + ". " +
                            "If this is a legitimate SDZ file, increase the limit using " +
                            "SDZSerializer.setMaxZipEntries() or system property '" + ND4JSystemProperties.SDZ_MAX_ZIP_ENTRIES + "'");
                }

                String entryName = entry.getName();
                File entryFile = new File(targetDir, entryName);

                // Zip Slip protection
                String canonicalEntryPath = entryFile.getCanonicalPath();
                if (!canonicalEntryPath.startsWith(canonicalTargetPath + File.separator) && !canonicalEntryPath.equals(canonicalTargetPath)) {
                    throw new IOException("Zip Slip vulnerability detected! Entry is outside of the target dir: " + entryName);
                }

                // Check compression ratio if sizes are known
                long compressedSize = entry.getCompressedSize();
                long uncompressedSize = entry.getSize();
                if (compressedSize > 0 && uncompressedSize > 0) {
                    double ratio = (double) uncompressedSize / compressedSize;
                    if (ratio > maxCompressionRatio) {
                        throw new IOException("Potential zip bomb detected: suspicious compression ratio. " +
                                "Entry '" + entryName + "' has ratio " + String.format("%.1f", ratio) +
                                ":1 (compressed: " + compressedSize + " bytes, uncompressed: " + uncompressedSize + " bytes). " +
                                "Maximum allowed ratio is " + String.format("%.1f", maxCompressionRatio) + ":1. " +
                                "If this is a legitimate SDZ file, increase the limit using " +
                                "SDZSerializer.setMaxCompressionRatio() or system property '" + ND4JSystemProperties.SDZ_MAX_ZIP_SIZE_RATIO + "'");
                    }
                }

                // Check if claimed uncompressed size would exceed limit (skip for STORED entries
                // where compressed == uncompressed on disk so zip-bomb amplification is impossible).
                boolean enforceZipBombLimit = entry.getMethod() != ZipEntry.STORED;
                if (enforceZipBombLimit && uncompressedSize > 0
                        && (totalBytesExtracted + uncompressedSize) > maxTotalUncompressedSize) {
                    throw new IOException("Potential zip bomb detected: total uncompressed size would exceed limit. " +
                            "Entry '" + entryName + "' claims " + uncompressedSize + " bytes, " +
                            "which would bring total to " + (totalBytesExtracted + uncompressedSize) + " bytes. " +
                            "Maximum allowed is " + maxTotalUncompressedSize + " bytes (" + (maxTotalUncompressedSize / (1024 * 1024)) + " MB). " +
                            "If this is a legitimate SDZ file, increase the limit using " +
                            "SDZSerializer.setMaxTotalUncompressedSize() or system property '" + ND4JSystemProperties.SDZ_MAX_ZIP_SIZE + "'");
                }

                if (entry.isDirectory()) {
                    if (!entryFile.isDirectory() && !entryFile.mkdirs()) {
                        throw new IOException("Failed to create directory within ZIP structure: " + entryFile.getAbsolutePath());
                    }
                } else {
                    File parent = entryFile.getParentFile();
                    if (!parent.isDirectory() && !parent.mkdirs()) {
                        throw new IOException("Failed to create parent directory for extracted file: " + parent.getAbsolutePath());
                    }

                    // Extract with size limit protection
                    long entryBytesWritten = 0;
                    try (FileOutputStream fos = new FileOutputStream(entryFile);
                         BufferedOutputStream bos = new BufferedOutputStream(fos)) {
                        int len;
                        while ((len = zis.read(buffer)) > 0) {
                            entryBytesWritten += len;
                            totalBytesExtracted += len;

                            // Check limit during extraction
                            if (enforceZipBombLimit && totalBytesExtracted > maxTotalUncompressedSize) {
                                // Clean up partial file
                                bos.close();
                                fos.close();
                                entryFile.delete();
                                throw new IOException("Potential zip bomb detected while extracting entry '" + entryName + "'. " +
                                        "Total extracted size " + totalBytesExtracted + " bytes exceeded maximum allowed " +
                                        maxTotalUncompressedSize + " bytes. " +
                                        "If this is a legitimate SDZ file, increase the limit using " +
                                        "SDZSerializer.setMaxTotalUncompressedSize() or system property '" + ND4JSystemProperties.SDZ_MAX_ZIP_SIZE + "'");
                            }

                            bos.write(buffer, 0, len);
                        }
                    }
                }
                zis.closeEntry();
            }
        } catch (IOException e) {
            if (e.getMessage() != null && e.getMessage().contains("zip bomb")) {
                throw e; // Re-throw zip bomb exceptions as-is
            }
            throw new IOException("Failed during ZIP extraction from " + zipFile.getAbsolutePath() + " to " + targetDir.getAbsolutePath(), e);
        }
        log.debug("Finished extracting ZIP archive to {}", targetDir.getAbsolutePath());
    }

    private static boolean isZipFile(File file) {
        if (file == null || !file.exists() || !file.isFile() || file.length() < 4) {
            return false;
        }

        byte[] magic = new byte[4];
        try (FileInputStream fis = new FileInputStream(file);
             DataInputStream dis = new DataInputStream(fis)) {
            dis.readFully(magic);
        } catch (IOException e) {
            return false;
        }

        return magic[0] == 0x50 && magic[1] == 0x4b && magic[2] == 0x03 && magic[3] == 0x04;
    }
}