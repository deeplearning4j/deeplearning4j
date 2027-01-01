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

package org.nd4j.ggml.format;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.ggml.GGMLImportException;

import java.io.Closeable;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Reader for GGUF (GGML Universal Format) files.
 * Supports GGUF versions 1, 2, and 3, including llama.cpp multi-part split GGUF
 * archives ({@code <prefix>-00001-of-0000N.gguf} .. {@code <prefix>-0000N-of-0000N.gguf}).
 */
@Slf4j
public class GGUFReader implements Closeable {

    /**
     * Standard llama.cpp split GGUF filename pattern: {@code <prefix>-00001-of-00004.gguf}.
     */
    private static final Pattern SPLIT_FILENAME_PATTERN =
            Pattern.compile("^(.*)-([0-9]{5})-of-([0-9]{5})(\\.gguf)$", Pattern.CASE_INSENSITIVE);

    /**
     * Metadata is consumed sequentially through a bounded window. Tensor payloads
     * are read positionally and never enter this buffer. Keeping this deliberately
     * small prevents a GGUF source file from becoming a second model-sized resident
     * allocation during conversion.
     */
    private static final int READ_BUFFER_BYTES = 1024 * 1024;

    // GGUF metadata value types
    private static final int GGUF_TYPE_UINT8 = 0;
    private static final int GGUF_TYPE_INT8 = 1;
    private static final int GGUF_TYPE_UINT16 = 2;
    private static final int GGUF_TYPE_INT16 = 3;
    private static final int GGUF_TYPE_UINT32 = 4;
    private static final int GGUF_TYPE_INT32 = 5;
    private static final int GGUF_TYPE_FLOAT32 = 6;
    private static final int GGUF_TYPE_BOOL = 7;
    private static final int GGUF_TYPE_STRING = 8;
    private static final int GGUF_TYPE_ARRAY = 9;
    private static final int GGUF_TYPE_UINT64 = 10;
    private static final int GGUF_TYPE_INT64 = 11;
    private static final int GGUF_TYPE_FLOAT64 = 12;

    private final File file;
    private final boolean expandSplits;
    private final RandomAccessFile raf;
    private final FileChannel channel;
    private final ByteBuffer buffer;
    private long bufferStart;
    private long readPosition;

    private GGUFHeader header;
    private long ownTensorCount;
    private List<GGMLTensorInfo> tensorInfos;
    private long dataOffset;
    private int alignment;

    private final List<GGUFReader> siblingReaders = new ArrayList<>();
    private List<GGUFReader> orderedShards;
    private Map<String, GGUFReader> tensorOwners;

    /**
     * Create a new GGUF reader for the given file.
     * When the file is part of a multi-part split GGUF ({@code *-00001-of-0000N.gguf} or
     * {@code split.count > 1}), all sibling shards in the same directory are discovered and
     * exposed transparently as a single logical GGUF model.
     */
    public GGUFReader(File file) throws IOException {
        this(file, true);
    }

    private GGUFReader(File file, boolean expandSplits) throws IOException {
        this.file = file;
        this.expandSplits = expandSplits;
        this.raf = new RandomAccessFile(file, "r");
        this.channel = raf.getChannel();
        this.buffer = ByteBuffer.allocate(READ_BUFFER_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        this.buffer.limit(0);
        this.bufferStart = 0;
        this.readPosition = 0;
    }

    /**
     * Return a stable group key for a split GGUF filename (e.g. {@code prefix::00004}),
     * or {@code null} if {@code fileName} does not match the llama.cpp split GGUF pattern
     * with shard count &gt; 1.
     */
    public static String splitGroupKey(String fileName) {
        if (fileName == null) {
            return null;
        }
        Matcher matcher = SPLIT_FILENAME_PATTERN.matcher(fileName);
        if (!matcher.matches()) {
            return null;
        }
        int total = Integer.parseInt(matcher.group(3));
        if (total <= 1) {
            return null;
        }
        return matcher.group(1) + "::" + matcher.group(3);
    }

    /**
     * Return the 1-based shard index for a split GGUF filename, or {@code 0} if not a split shard.
     */
    public static int splitShardIndex(String fileName) {
        if (fileName == null) {
            return 0;
        }
        Matcher matcher = SPLIT_FILENAME_PATTERN.matcher(fileName);
        if (!matcher.matches()) {
            return 0;
        }
        int total = Integer.parseInt(matcher.group(3));
        return total > 1 ? Integer.parseInt(matcher.group(2)) : 0;
    }

    /**
     * Resolve every shard file belonging to a split GGUF archive in shard order (1..N).
     * For a non-split GGUF file, returns a singleton list containing {@code file}.
     * Fails closed with {@link IOException} if any referenced shard is missing on disk.
     */
    public static List<File> resolveSplitShardFiles(File file) throws IOException {
        Matcher matcher = SPLIT_FILENAME_PATTERN.matcher(file.getName());
        if (!matcher.matches()) {
            return Collections.singletonList(file);
        }
        int shardIndex = Integer.parseInt(matcher.group(2));
        int shardCount = Integer.parseInt(matcher.group(3));
        if (shardCount <= 1) {
            return Collections.singletonList(file);
        }
        if (shardIndex < 1 || shardIndex > shardCount) {
            throw new IOException("Invalid GGUF split shard index " + shardIndex
                    + " of " + shardCount + " in " + file.getName());
        }
        String prefix = matcher.group(1);
        String suffix = matcher.group(4);
        File parent = file.getParentFile();
        List<File> shards = new ArrayList<>(shardCount);
        List<String> missing = new ArrayList<>();
        for (int i = 1; i <= shardCount; i++) {
            String name = String.format("%s-%05d-of-%05d%s", prefix, i, shardCount, suffix);
            File shard = parent != null ? new File(parent, name) : new File(name);
            if (!shard.isFile()) {
                missing.add(name);
            }
            shards.add(shard);
        }
        if (!missing.isEmpty()) {
            throw new IOException("Missing " + missing.size() + " of " + shardCount
                    + " GGUF split shard(s) for " + file.getName() + ": "
                    + String.join(", ", missing));
        }
        return shards;
    }

    /**
     * Read and parse the GGUF header
     */
    public GGUFHeader readHeader() throws IOException, GGMLImportException {
        GGUFHeader localHeader = readLocalHeader();
        if (!expandSplits) {
            header = localHeader;
            return header;
        }

        int metaSplitCount = extractSplitInt(localHeader, GGUFHeader.KEY_SPLIT_COUNT, 0);
        Matcher nameMatcher = SPLIT_FILENAME_PATTERN.matcher(file.getName());
        int filenameSplitCount = nameMatcher.matches() ? Integer.parseInt(nameMatcher.group(3)) : 0;

        if (filenameSplitCount <= 1 && metaSplitCount <= 1) {
            header = localHeader;
            return header;
        }
        if (filenameSplitCount <= 1) {
            throw new GGMLImportException("GGUF file declares split.count=" + metaSplitCount
                    + " but filename does not follow the llama.cpp split pattern (<prefix>-00001-of-"
                    + String.format("%05d", metaSplitCount) + ".gguf): " + file.getName());
        }
        if (metaSplitCount > 1 && metaSplitCount != filenameSplitCount) {
            throw new GGMLImportException("GGUF split shard count mismatch in " + file.getName()
                    + ": filename indicates " + filenameSplitCount + " shards but metadata split.count="
                    + metaSplitCount);
        }

        List<File> shardFiles = resolveSplitShardFiles(file);
        int selfIndex = Integer.parseInt(nameMatcher.group(2)) - 1;
        List<GGUFReader> shards = new ArrayList<>(shardFiles.size());
        long combinedTensorCount = 0;
        GGUFHeader primaryHeader = null;

        closeSiblingReadersQuietly();
        for (int i = 0; i < shardFiles.size(); i++) {
            GGUFReader shardReader;
            GGUFHeader shardHeader;
            if (i == selfIndex) {
                shardReader = this;
                shardHeader = localHeader;
            } else {
                shardReader = new GGUFReader(shardFiles.get(i), false);
                siblingReaders.add(shardReader);
                shardHeader = shardReader.readHeader();
            }
            shards.add(shardReader);
            combinedTensorCount += shardReader.ownTensorCount;
            if (i == 0) {
                primaryHeader = shardHeader;
            }
        }

        orderedShards = shards;
        Map<String, Object> mergedMetadata = new HashMap<>(primaryHeader.getMetadata());
        header = GGUFHeader.builder()
                .magic(primaryHeader.getMagic())
                .version(primaryHeader.getVersion())
                .tensorCount(combinedTensorCount)
                .metadataKVCount(mergedMetadata.size())
                .metadata(mergedMetadata)
                .build();
        alignment = localHeader.getAlignment();
        log.info("Opened split GGUF archive ({} shards, {} total tensors) starting at {}",
                shards.size(), combinedTensorCount, shardFiles.get(0).getName());
        return header;
    }

    private GGUFHeader readLocalHeader() throws IOException, GGMLImportException {
        seek(0);

        // Read magic
        int magic = readInt();
        if (magic != GGMLFormatDetector.GGUF_MAGIC) {
            throw new GGMLImportException(String.format(
                    "Invalid GGUF magic: 0x%08X (expected 0x%08X)", magic, GGMLFormatDetector.GGUF_MAGIC));
        }

        // Read version
        int version = readInt();
        if (version < 1 || version > 3) {
            throw new GGMLImportException("Unsupported GGUF version: " + version);
        }

        // Read counts
        long tensorCount = readUInt64();
        long metadataKVCount = readUInt64();
        ownTensorCount = tensorCount;

        log.debug("GGUF version {}: {} tensors, {} metadata entries",
                version, tensorCount, metadataKVCount);

        // Read metadata
        Map<String, Object> metadata = new HashMap<>();
        for (long i = 0; i < metadataKVCount; i++) {
            String key = readString();
            int valueType = readInt();
            Object value = readMetadataValue(valueType);
            metadata.put(key, value);

            if (log.isTraceEnabled()) {
                log.trace("Metadata: {} = {} (type {})", key, value, valueType);
            }
        }

        GGUFHeader parsed = GGUFHeader.builder()
                .magic(magic)
                .version(version)
                .tensorCount(tensorCount)
                .metadataKVCount(metadataKVCount)
                .metadata(metadata)
                .build();

        // Get alignment from metadata (default 32)
        alignment = parsed.getAlignment();

        return parsed;
    }

    private static int extractSplitInt(GGUFHeader hdr, String key, int defaultValue) {
        if (hdr == null || hdr.getMetadata() == null) {
            return defaultValue;
        }
        Object raw = hdr.getMetadata().get(key);
        if (raw instanceof Number) {
            return ((Number) raw).intValue();
        }
        return defaultValue;
    }

    /**
     * Read tensor information from the file (or across all shards for a split GGUF).
     */
    public List<GGMLTensorInfo> readTensorInfos() throws IOException, GGMLImportException {
        if (header == null) {
            readHeader();
        }

        if (orderedShards == null) {
            tensorInfos = readLocalTensorInfos();
            return tensorInfos;
        }

        List<GGMLTensorInfo> combined = new ArrayList<>();
        Map<String, GGUFReader> owners = new HashMap<>();
        for (GGUFReader shard : orderedShards) {
            List<GGMLTensorInfo> shardTensors = shard == this
                    ? readLocalTensorInfos()
                    : shard.readTensorInfos();
            for (GGMLTensorInfo info : shardTensors) {
                owners.put(info.getName(), shard);
                combined.add(info);
            }
        }
        tensorOwners = owners;
        tensorInfos = combined;
        header.setTensorCount(combined.size());
        return tensorInfos;
    }

    private List<GGMLTensorInfo> readLocalTensorInfos() throws IOException, GGMLImportException {
        List<GGMLTensorInfo> localInfos = new ArrayList<>();

        for (long i = 0; i < ownTensorCount; i++) {
            String name = readString();
            int numDimensions = readInt();

            long[] shape = new long[numDimensions];
            for (int d = 0; d < numDimensions; d++) {
                shape[d] = readUInt64();
            }

            int typeId = readInt();
            GGMLDataType dataType;
            try {
                dataType = GGMLDataType.fromTypeId(typeId);
            } catch (IllegalArgumentException e) {
                throw new GGMLImportException("Unknown tensor type ID " + typeId + " for tensor " + name);
            }

            long offset = readUInt64();

            GGMLTensorInfo tensorInfo = GGMLTensorInfo.builder()
                    .name(name)
                    .numDimensions(numDimensions)
                    .shape(shape)
                    .dataType(dataType)
                    .dataOffset(offset)
                    .build();

            localInfos.add(tensorInfo);

            if (log.isDebugEnabled()) {
                log.debug("Tensor {}: {} {} at offset {}",
                        i, name, tensorInfo.getShapeString(), offset);
            }
        }

        // Calculate data section offset (aligned)
        long headerEnd = readPosition;
        dataOffset = alignOffset(headerEnd, alignment);

        normalizeMaxDimsPadding(localInfos);

        log.debug("Data section starts at offset {} (aligned from {})", dataOffset, headerEnd);

        return localInfos;
    }

    /**
     * Normalize trailing unit dimensions produced by GGUF exporters that emit {@code GGML_MAX_DIMS=4}
     * padded shapes.
     *
     * <p>Handles both whole-file padded archives (e.g. Unsloth NemoChonk-Nano-95B where every tensor
     * is 4D) and mixed-rank GGUF archives (e.g. ISTA-DASLab GSQ-RCO DeepSeek-V4.1 where specific
     * dense matrices like {@code attn_output_b} / {@code ffn_down_shexp} are emitted as
     * {@code [K, N, 1, 1]}, or Engram-only GGUFs with {@code [96, rows, 1, 1]} and zero 1D tensors,
     * Strata PR #12846 &amp; commit {@code 284d3537da}). Genuine 4D spatial convolution kernels
     * (e.g. {@code conv2d} / {@code patch_embd}) are preserved untouched.</p>
     */
    private static void normalizeMaxDimsPadding(List<GGMLTensorInfo> infos) {
        if (infos == null || infos.isEmpty()) {
            return;
        }
        boolean wholeFilePadded = isMaxDimsPadded(infos);
        int trimmedCount = 0;
        for (int i = 0; i < infos.size(); i++) {
            GGMLTensorInfo info = infos.get(i);
            long[] shape = info.getShape();
            if (shape == null || shape.length != 4 || shape[3] != 1L) {
                continue;
            }
            if (!wholeFilePadded && !shouldTrimIndividual4dTensor(info)) {
                continue;
            }
            long[] trimmed = trimTrailingUnitDims(shape);
            if (trimmed.length != shape.length) {
                infos.set(i, GGMLTensorInfo.builder()
                        .name(info.getName())
                        .numDimensions(trimmed.length)
                        .shape(trimmed)
                        .dataType(info.getDataType())
                        .dataOffset(info.getDataOffset())
                        .build());
                trimmedCount++;
            }
        }
        if (trimmedCount > 0) {
            log.info("Normalized {} GGML_MAX_DIMS=4 trailing-unit-dim padded tensor(s) out of {} (wholeFilePadded={})",
                    trimmedCount, infos.size(), wholeFilePadded);
        }
    }

    private static boolean shouldTrimIndividual4dTensor(GGMLTensorInfo info) {
        long[] shape = info.getShape();
        if (shape == null || shape.length != 4 || shape[3] != 1L) {
            return false;
        }
        if (isSpatialConv4dTensorName(info.getName())) {
            return false;
        }
        // [K, N, 1, 1], [D, 1, 1, 1], [96, rows, 1, 1] (GSQ-RCO dense matrices & Engram shards)
        if (shape[2] == 1L) {
            return true;
        }
        // Mixed-rank 3D MoE expert stacks padded to [K, N, E, 1]
        return isMoe3dStackTensorName(info.getName());
    }

    private static boolean isSpatialConv4dTensorName(String name) {
        if (name == null || name.isEmpty()) {
            return false;
        }
        String lower = name.toLowerCase();
        return lower.contains("conv2d")
                || lower.contains("patch_embd")
                || lower.contains("patch_embed")
                || lower.contains("conv_stem")
                || lower.contains("downsample.conv")
                || lower.contains("v.conv")
                || lower.contains("vision.conv")
                || lower.contains("audio.conv");
    }

    private static boolean isMoe3dStackTensorName(String name) {
        if (name == null || name.isEmpty()) {
            return false;
        }
        String lower = name.toLowerCase();
        return lower.contains("_exps.") || lower.endsWith("_exps");
    }

    private static boolean isMaxDimsPadded(List<GGMLTensorInfo> infos) {
        if (infos == null || infos.isEmpty()) {
            return false;
        }
        boolean has1dPadded = false;
        for (GGMLTensorInfo info : infos) {
            long[] shape = info.getShape();
            if (shape == null || shape.length != 4 || shape[3] != 1L) {
                return false;
            }
            if (shape[1] == 1L && shape[2] == 1L) {
                has1dPadded = true;
            }
        }
        return has1dPadded;
    }

    private static long[] trimTrailingUnitDims(long[] shape) {
        if (shape == null || shape.length <= 1) {
            return shape;
        }
        int end = shape.length;
        while (end > 1 && shape[end - 1] == 1L) {
            end--;
        }
        return end == shape.length ? shape : Arrays.copyOf(shape, end);
    }

    private GGUFReader resolveOwner(GGMLTensorInfo tensorInfo) throws IOException {
        if (tensorOwners == null) {
            return this;
        }
        GGUFReader owner = tensorOwners.get(tensorInfo.getName());
        if (owner == null) {
            throw new IOException("No GGUF split shard owns tensor: " + tensorInfo.getName());
        }
        return owner;
    }

    /**
     * Resolve the owning GGUF shard {@link File} for {@code tensorInfo} (transparently handling
     * multi-part split GGUF archives).
     */
    public File getTensorFile(GGMLTensorInfo tensorInfo) throws IOException {
        return resolveOwner(tensorInfo).file;
    }

    /**
     * Return the exact absolute byte offset of {@code tensorInfo}'s raw payload within its owning
     * shard file ({@link #getTensorFile(GGMLTensorInfo)}).
     */
    public long getTensorAbsoluteOffset(GGMLTensorInfo tensorInfo) throws IOException {
        GGUFReader owner = resolveOwner(tensorInfo);
        return Math.addExact(owner.dataOffset, tensorInfo.getDataOffset());
    }

    /**
     * Read the raw data for a tensor
     */
    public byte[] readTensorData(GGMLTensorInfo tensorInfo) throws IOException {
        GGUFReader owner = resolveOwner(tensorInfo);
        if (owner != this) {
            return owner.readTensorData(tensorInfo);
        }
        long absoluteOffset = dataOffset + tensorInfo.getDataOffset();
        long dataSize = tensorInfo.getDataSize();

        if (dataSize > Integer.MAX_VALUE) {
            throw new IOException("Tensor data too large to read into byte array: " + dataSize);
        }

        byte[] data = new byte[(int) dataSize];
        readFullyAt(ByteBuffer.wrap(data), absoluteOffset);

        return data;
    }

    /**
     * Read tensor data directly into a direct ByteBuffer, avoiding a heap byte[] copy.
     * The returned buffer is ready for reading (position=0, limit=dataSize) in little-endian order.
     * This is faster for non-quantized tensors where the data can be used directly.
     */
    public ByteBuffer readTensorDataDirect(GGMLTensorInfo tensorInfo) throws IOException {
        GGUFReader owner = resolveOwner(tensorInfo);
        if (owner != this) {
            return owner.readTensorDataDirect(tensorInfo);
        }
        long absoluteOffset = dataOffset + tensorInfo.getDataOffset();
        long dataSize = tensorInfo.getDataSize();

        if (dataSize > Integer.MAX_VALUE) {
            throw new IOException("Tensor data too large: " + dataSize);
        }

        ByteBuffer direct = ByteBuffer.allocateDirect((int) dataSize).order(ByteOrder.LITTLE_ENDIAN);
        readFullyAt(direct, absoluteOffset);
        direct.flip();
        return direct;
    }

    /**
     * Read a bounded byte range from one tensor without materializing the complete tensor.
     *
     * @param tensorInfo tensor descriptor returned by this reader
     * @param tensorByteOffset byte offset relative to the start of the tensor payload
     * @param destination destination byte array
     * @param destinationOffset first destination index to fill
     * @param length number of bytes to read
     */
    public void readTensorDataRange(GGMLTensorInfo tensorInfo, long tensorByteOffset,
                                    byte[] destination, int destinationOffset, int length)
            throws IOException {
        GGUFReader owner = resolveOwner(tensorInfo);
        if (owner != this) {
            owner.readTensorDataRange(tensorInfo, tensorByteOffset, destination, destinationOffset, length);
            return;
        }
        if (tensorByteOffset < 0 || length < 0
                || tensorByteOffset > tensorInfo.getDataSize()
                || length > tensorInfo.getDataSize() - tensorByteOffset) {
            throw new IOException("Tensor byte range outside " + tensorInfo.getName()
                    + ": offset=" + tensorByteOffset + ", length=" + length
                    + ", tensorBytes=" + tensorInfo.getDataSize());
        }
        if (destinationOffset < 0 || destinationOffset > destination.length
                || length > destination.length - destinationOffset) {
            throw new IndexOutOfBoundsException("Destination byte range outside array: offset="
                    + destinationOffset + ", length=" + length
                    + ", capacity=" + destination.length);
        }
        long absoluteOffset = Math.addExact(
                Math.addExact(dataOffset, tensorInfo.getDataOffset()), tensorByteOffset);
        readFullyAt(ByteBuffer.wrap(destination, destinationOffset, length), absoluteOffset);
    }

    /**
     * Read a bounded byte range from one tensor directly into a {@link ByteBuffer}
     * without materializing the whole tensor. Direct buffers avoid JVM heap copies
     * for large streamed loads.
     *
     * @param tensorInfo tensor descriptor returned by this reader
     * @param tensorByteOffset byte offset relative to the start of the tensor payload
     * @param destination destination buffer; filled from position() to limit()
     */
    public void readTensorDataRange(GGMLTensorInfo tensorInfo, long tensorByteOffset,
                                    ByteBuffer destination)
            throws IOException {
        GGUFReader owner = resolveOwner(tensorInfo);
        if (owner != this) {
            owner.readTensorDataRange(tensorInfo, tensorByteOffset, destination);
            return;
        }
        int length = destination.remaining();
        if (tensorByteOffset < 0 || length < 0
                || tensorByteOffset > tensorInfo.getDataSize()
                || length > tensorInfo.getDataSize() - tensorByteOffset) {
            throw new IOException("Tensor byte range outside " + tensorInfo.getName()
                    + ": offset=" + tensorByteOffset + ", length=" + length
                    + ", tensorBytes=" + tensorInfo.getDataSize());
        }
        long absoluteOffset = Math.addExact(
                Math.addExact(dataOffset, tensorInfo.getDataOffset()), tensorByteOffset);
        readFullyAt(destination, absoluteOffset);
    }

    /**
     * Get the metadata from the header
     */
    public GGMLMetadata getMetadata() throws IOException, GGMLImportException {
        if (header == null) {
            readHeader();
        }
        if (tensorInfos == null) {
            readTensorInfos();
        }
        return GGMLMetadata.fromGGUF(header, tensorInfos);
    }

    /**
     * Get the parsed header
     */
    public GGUFHeader getHeader() throws IOException, GGMLImportException {
        if (header == null) {
            readHeader();
        }
        return header;
    }

    /**
     * Get the list of tensor infos
     */
    public List<GGMLTensorInfo> getTensorInfos() throws IOException, GGMLImportException {
        if (tensorInfos == null) {
            readTensorInfos();
        }
        return tensorInfos;
    }

    /**
     * Get the offset where tensor data begins
     */
    public long getDataOffset() {
        return dataOffset;
    }

    // Private helper methods

    private String readString() throws IOException {
        long length = readUInt64();
        if (length > Integer.MAX_VALUE || length < 0) {
            throw new IllegalStateException("String length too large: " + length);
        }
        byte[] bytes = new byte[(int) length];
        readBytes(bytes);
        return new String(bytes, StandardCharsets.UTF_8);
    }

    private long readUInt64() throws IOException {
        return readLong();
    }

    private Object readMetadataValue(int valueType) throws IOException, GGMLImportException {
        switch (valueType) {
            case GGUF_TYPE_UINT8:
                return readByte() & 0xFF;
            case GGUF_TYPE_INT8:
                return readByte();
            case GGUF_TYPE_UINT16:
                return readShort() & 0xFFFF;
            case GGUF_TYPE_INT16:
                return readShort();
            case GGUF_TYPE_UINT32:
                return readInt() & 0xFFFFFFFFL;
            case GGUF_TYPE_INT32:
                return readInt();
            case GGUF_TYPE_FLOAT32:
                return readFloat();
            case GGUF_TYPE_BOOL:
                return readByte() != 0;
            case GGUF_TYPE_STRING:
                return readString();
            case GGUF_TYPE_ARRAY:
                return readArray();
            case GGUF_TYPE_UINT64:
                return readUInt64();
            case GGUF_TYPE_INT64:
                return readLong();
            case GGUF_TYPE_FLOAT64:
                return readDouble();
            default:
                throw new GGMLImportException("Unknown GGUF metadata value type: " + valueType);
        }
    }

    private Object readArray() throws IOException, GGMLImportException {
        int elementType = readInt();
        long length = readUInt64();

        if (length > Integer.MAX_VALUE) {
            throw new GGMLImportException("Array too large: " + length);
        }

        int len = (int) length;

        switch (elementType) {
            case GGUF_TYPE_UINT8:
            case GGUF_TYPE_INT8: {
                byte[] arr = new byte[len];
                readBytes(arr);
                return arr;
            }
            case GGUF_TYPE_UINT16:
            case GGUF_TYPE_INT16: {
                short[] arr = new short[len];
                for (int i = 0; i < len; i++) {
                    arr[i] = readShort();
                }
                return arr;
            }
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32: {
                int[] arr = new int[len];
                for (int i = 0; i < len; i++) {
                    arr[i] = readInt();
                }
                return arr;
            }
            case GGUF_TYPE_FLOAT32: {
                float[] arr = new float[len];
                for (int i = 0; i < len; i++) {
                    arr[i] = readFloat();
                }
                return arr;
            }
            case GGUF_TYPE_BOOL: {
                boolean[] arr = new boolean[len];
                for (int i = 0; i < len; i++) {
                    arr[i] = readByte() != 0;
                }
                return arr;
            }
            case GGUF_TYPE_STRING: {
                List<String> arr = new ArrayList<>(len);
                for (int i = 0; i < len; i++) {
                    arr.add(readString());
                }
                return arr;
            }
            case GGUF_TYPE_UINT64:
            case GGUF_TYPE_INT64: {
                long[] arr = new long[len];
                for (int i = 0; i < len; i++) {
                    arr[i] = readLong();
                }
                return arr;
            }
            case GGUF_TYPE_FLOAT64: {
                double[] arr = new double[len];
                for (int i = 0; i < len; i++) {
                    arr[i] = readDouble();
                }
                return arr;
            }
            case GGUF_TYPE_ARRAY: {
                List<Object> arr = new ArrayList<>(len);
                for (int i = 0; i < len; i++) {
                    arr.add(readArray());
                }
                return arr;
            }
            default:
                throw new GGMLImportException("Unknown GGUF array element type: " + elementType);
        }
    }

    private void seek(long newPosition) throws IOException {
        if (newPosition < 0 || newPosition > channel.size()) {
            throw new IOException("GGUF seek outside file: " + newPosition);
        }

        long bufferedEnd = bufferStart + buffer.limit();
        if (newPosition >= bufferStart && newPosition <= bufferedEnd) {
            buffer.position((int) (newPosition - bufferStart));
        } else {
            buffer.clear();
            buffer.limit(0);
            bufferStart = newPosition;
        }
        readPosition = newPosition;
    }

    private void ensureAvailable(int requiredBytes) throws IOException {
        if (requiredBytes < 0 || requiredBytes > buffer.capacity()) {
            throw new IllegalArgumentException("Invalid buffered read size: " + requiredBytes);
        }
        if (buffer.remaining() >= requiredBytes) {
            return;
        }

        int preservedBytes = buffer.remaining();
        if (preservedBytes > 0) {
            buffer.compact();
        } else {
            buffer.clear();
        }

        bufferStart = readPosition;
        long filePosition = readPosition + preservedBytes;
        while (buffer.hasRemaining()) {
            int read = channel.read(buffer, filePosition);
            if (read < 0) {
                break;
            }
            if (read == 0) {
                break;
            }
            filePosition += read;
        }
        buffer.flip();

        if (buffer.remaining() < requiredBytes) {
            throw new IOException("Unexpected EOF reading GGUF metadata at offset " + readPosition
                    + " (needed " + requiredBytes + " bytes, found " + buffer.remaining() + ")");
        }
    }

    private byte readByte() throws IOException {
        ensureAvailable(Byte.BYTES);
        readPosition += Byte.BYTES;
        return buffer.get();
    }

    private short readShort() throws IOException {
        ensureAvailable(Short.BYTES);
        readPosition += Short.BYTES;
        return buffer.getShort();
    }

    private int readInt() throws IOException {
        ensureAvailable(Integer.BYTES);
        readPosition += Integer.BYTES;
        return buffer.getInt();
    }

    private long readLong() throws IOException {
        ensureAvailable(Long.BYTES);
        readPosition += Long.BYTES;
        return buffer.getLong();
    }

    private float readFloat() throws IOException {
        ensureAvailable(Float.BYTES);
        readPosition += Float.BYTES;
        return buffer.getFloat();
    }

    private double readDouble() throws IOException {
        ensureAvailable(Double.BYTES);
        readPosition += Double.BYTES;
        return buffer.getDouble();
    }

    private void readBytes(byte[] destination) throws IOException {
        int copied = 0;
        while (copied < destination.length) {
            if (!buffer.hasRemaining()) {
                ensureAvailable(1);
            }
            int chunk = Math.min(buffer.remaining(), destination.length - copied);
            buffer.get(destination, copied, chunk);
            copied += chunk;
            readPosition += chunk;
        }
    }

    private void readFullyAt(ByteBuffer destination, long absoluteOffset) throws IOException {
        long bytes = destination.remaining();
        long fileSize = channel.size();
        if (absoluteOffset < 0 || absoluteOffset > fileSize || bytes > fileSize - absoluteOffset) {
            throw new IOException("Tensor data range outside GGUF file: offset=" + absoluteOffset
                    + ", bytes=" + bytes + ", fileSize=" + fileSize);
        }

        long filePosition = absoluteOffset;
        while (destination.hasRemaining()) {
            int read = channel.read(destination, filePosition);
            if (read < 0) {
                throw new IOException("Unexpected EOF reading tensor data at offset " + filePosition);
            }
            if (read == 0) {
                throw new IOException("GGUF tensor read made no progress at offset " + filePosition);
            }
            filePosition += read;
        }
    }

    private static long alignOffset(long offset, int alignment) {
        return ((offset + alignment - 1) / alignment) * alignment;
    }

    private void closeSiblingReadersQuietly() {
        for (GGUFReader sibling : siblingReaders) {
            try {
                sibling.close();
            } catch (IOException ignored) {
                // Best-effort cleanup before re-opening or failing.
            }
        }
        siblingReaders.clear();
    }

    @Override
    public void close() throws IOException {
        IOException firstFailure = null;
        for (GGUFReader sibling : siblingReaders) {
            try {
                sibling.close();
            } catch (IOException e) {
                if (firstFailure == null) {
                    firstFailure = e;
                } else {
                    firstFailure.addSuppressed(e);
                }
            }
        }
        siblingReaders.clear();
        try {
            if (channel != null && channel.isOpen()) {
                channel.close();
            }
        } catch (IOException e) {
            if (firstFailure == null) {
                firstFailure = e;
            } else {
                firstFailure.addSuppressed(e);
            }
        }
        try {
            if (raf != null) {
                raf.close();
            }
        } catch (IOException e) {
            if (firstFailure == null) {
                firstFailure = e;
            } else {
                firstFailure.addSuppressed(e);
            }
        }
        if (firstFailure != null) {
            throw firstFailure;
        }
    }
}
