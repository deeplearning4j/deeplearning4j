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

package org.eclipse.deeplearning4j.ggml.format;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.ggml.GGMLImportException;
import org.nd4j.ggml.format.GGMLDataType;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.ggml.format.GGMLTensorInfo;
import org.nd4j.ggml.format.GGUFHeader;
import org.nd4j.ggml.format.GGUFReader;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

@DisplayName("GGUFReader Test")
class GGUFReaderTest {

    @TempDir
    Path tempDir;

    @Test
    @DisplayName("Test read minimal GGUF header")
    void testReadMinimalHeader() throws IOException, GGMLImportException {
        File ggufFile = createMinimalGGUFFile();

        try (GGUFReader reader = new GGUFReader(ggufFile)) {
            GGMLMetadata metadata = reader.getMetadata();

            assertNotNull(metadata);
            assertEquals(0, metadata.getTensors().size());
        }
    }

    @Test
    @DisplayName("Test read GGUF with string metadata")
    void testReadStringMetadata() throws IOException, GGMLImportException {
        File ggufFile = createGGUFWithMetadata();

        try (GGUFReader reader = new GGUFReader(ggufFile)) {
            GGMLMetadata metadata = reader.getMetadata();

            assertNotNull(metadata);
            // The architecture should be set from the metadata
            assertNotNull(metadata.getArchitecture());
        }
    }

    @Test
    @DisplayName("Test GGUF header validation")
    void testHeaderValidation() throws IOException {
        File invalidFile = tempDir.resolve("invalid.gguf").toFile();
        try (FileOutputStream fos = new FileOutputStream(invalidFile)) {
            ByteBuffer buffer = ByteBuffer.allocate(24);
            buffer.order(ByteOrder.LITTLE_ENDIAN);
            // Wrong magic
            buffer.putInt(0x12345678);
            buffer.putInt(3);
            buffer.putLong(0);
            buffer.putLong(0);
            fos.write(buffer.array());
        }

        // Header validation occurs when reading metadata, not on construction
        assertThrows(GGMLImportException.class, () -> {
            try (GGUFReader reader = new GGUFReader(invalidFile)) {
                reader.getMetadata();
            }
        });
    }

    @Test
    @DisplayName("Test GGUF version check")
    void testVersionCheck() throws IOException, GGMLImportException {
        File versionFile = createGGUFWithVersion(3);

        try (GGUFReader reader = new GGUFReader(versionFile)) {
            GGMLMetadata metadata = reader.getMetadata();
            assertNotNull(metadata);
        }
    }

    @Test
    @DisplayName("Reader does not retain a whole-file memory mapping")
    void testReaderDoesNotRetainWholeFileMapping() throws IOException, GGMLImportException {
        // A single MappedByteBuffer cannot exceed Integer.MAX_VALUE bytes, so a reader that maps
        // the whole model fails on a > 2 GiB file. Bounded metadata buffering plus positional
        // tensor reads must handle it. The fixture is sparse: only the header and the 16-byte
        // payload occupy disk blocks.
        long tensorOffset = 3L * 1024 * 1024 * 1024;
        File ggufFile = createSparseGGUFWithTensorAt(tensorOffset);
        assertTrue(ggufFile.length() > Integer.MAX_VALUE,
                "Fixture must be larger than one mappable region");

        try (GGUFReader reader = new GGUFReader(ggufFile)) {
            GGUFHeader header = reader.readHeader();
            assertEquals(1, header.getTensorCount());
            GGMLTensorInfo tensor = reader.readTensorInfos().get(0);
            assertEquals("far.weight", tensor.getName());
            assertEquals(tensorOffset, tensor.getDataOffset());
            assertTrue(reader.getDataOffset() + tensor.getDataOffset() > Integer.MAX_VALUE,
                    "Tensor payload must sit beyond the 2 GiB boundary");

            ByteBuffer heapData = ByteBuffer.wrap(reader.readTensorData(tensor))
                    .order(ByteOrder.LITTLE_ENDIAN);
            ByteBuffer directData = reader.readTensorDataDirect(tensor)
                    .order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < 4; i++) {
                float expected = i + 0.5f;
                assertEquals(expected, heapData.getFloat(), 0.0f);
                assertEquals(expected, directData.getFloat(), 0.0f);
            }

            // Where the OS exposes the process mappings (Linux), additionally prove that the open
            // reader holds no mapping of the GGUF file at all after reading metadata and tensors.
            assertFileNotMappedIntoProcess(ggufFile);
        }
    }

    private static void assertFileNotMappedIntoProcess(File file) throws IOException {
        Path maps = Paths.get("/proc/self/maps");
        if (!Files.isReadable(maps)) {
            return; // the > 2 GiB positional read above is the portable guard
        }
        String realPath = file.toPath().toRealPath().toString();
        for (String mapping : Files.readAllLines(maps, StandardCharsets.ISO_8859_1)) {
            assertFalse(mapping.contains(realPath),
                    "GGUF conversion must not retain a memory mapping of the model file: " + mapping);
        }
    }

    @Test
    @DisplayName("Read metadata across the bounded buffer and tensor data positionally")
    void testBoundedMetadataAndPositionalTensorReads() throws IOException, GGMLImportException {
        File ggufFile = createGGUFWithLargeMetadataAndTensor();

        try (GGUFReader reader = new GGUFReader(ggufFile)) {
            GGUFHeader header = reader.readHeader();
            assertEquals(1, header.getTensorCount());
            assertEquals(1, header.getMetadataKVCount());

            GGMLTensorInfo tensor = reader.readTensorInfos().get(0);
            assertEquals("test.weight", tensor.getName());
            assertArrayEquals(new long[]{4}, tensor.getShape());

            ByteBuffer heapData = ByteBuffer.wrap(reader.readTensorData(tensor))
                    .order(ByteOrder.LITTLE_ENDIAN);
            ByteBuffer directData = reader.readTensorDataDirect(tensor)
                    .order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < 4; i++) {
                float expected = i + 0.25f;
                assertEquals(expected, heapData.getFloat(), 0.0f);
                assertEquals(expected, directData.getFloat(), 0.0f);
            }
        }
    }

    @Test
    @DisplayName("Test GGUFHeader properties")
    void testGGUFHeaderProperties() {
        GGUFHeader header = GGUFHeader.builder()
                .magic(0x46554747)
                .version(3)
                .tensorCount(10)
                .metadataKVCount(5)
                .build();

        assertEquals(0x46554747, header.getMagic());
        assertEquals(3, header.getVersion());
        assertEquals(10, header.getTensorCount());
        assertEquals(5, header.getMetadataKVCount());
    }

    @Test
    @DisplayName("Test GGMLMetadata builder")
    void testGGMLMetadataBuilder() {
        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("llama")
                .modelName("test-model")
                .vocabSize(32000)
                .hiddenSize(4096)
                .numLayers(32)
                .numAttentionHeads(32)
                .numKVHeads(8)
                .contextLength(4096)
                .build();

        assertEquals("llama", metadata.getArchitecture());
        assertEquals("test-model", metadata.getModelName());
        assertEquals(32000, metadata.getVocabSize());
        assertEquals(4096, metadata.getHiddenSize());
        assertEquals(32, metadata.getNumLayers());
        assertEquals(32, metadata.getNumAttentionHeads());
        assertEquals(8, metadata.getNumKVHeads());
        assertEquals(4096, metadata.getContextLength());
    }

    @Test
    @DisplayName("Test GGMLTensorInfo")
    void testGGMLTensorInfo() {
        long[] shape = new long[]{4096, 4096};
        GGMLTensorInfo tensorInfo = GGMLTensorInfo.builder()
                .name("model.layers.0.attention.wq.weight")
                .dataType(GGMLDataType.GGML_TYPE_F16)
                .shape(shape)
                .dataOffset(1024)
                .build();

        assertEquals("model.layers.0.attention.wq.weight", tensorInfo.getName());
        assertEquals(GGMLDataType.GGML_TYPE_F16, tensorInfo.getDataType());
        assertArrayEquals(shape, tensorInfo.getShape());
        assertEquals(1024, tensorInfo.getDataOffset());
        assertEquals(4096 * 4096, tensorInfo.getNumElements());
    }

    @Test
    @DisplayName("Test GGMLTensorInfo shape string")
    void testGGMLTensorInfoShapeString() {
        GGMLTensorInfo tensorInfo = GGMLTensorInfo.builder()
                .name("test")
                .dataType(GGMLDataType.GGML_TYPE_F32)
                .shape(new long[]{10, 20, 30})
                .dataOffset(0)
                .build();

        String shapeString = tensorInfo.getShapeString();
        assertTrue(shapeString.contains("10"));
        assertTrue(shapeString.contains("20"));
        assertTrue(shapeString.contains("30"));
    }

    @Test
    @DisplayName("Test total parameters calculation")
    void testTotalParametersCalculation() {
        GGMLTensorInfo tensor1 = GGMLTensorInfo.builder()
                .name("tensor1")
                .dataType(GGMLDataType.GGML_TYPE_F32)
                .shape(new long[]{100, 100})
                .dataOffset(0)
                .build();

        GGMLTensorInfo tensor2 = GGMLTensorInfo.builder()
                .name("tensor2")
                .dataType(GGMLDataType.GGML_TYPE_F32)
                .shape(new long[]{50, 50})
                .dataOffset(40000)
                .build();

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("test")
                .build();
        metadata.getTensors().add(tensor1);
        metadata.getTensors().add(tensor2);

        assertEquals(12500, metadata.getTotalParameters()); // 10000 + 2500
    }

    @Test
    @DisplayName("Split GGUF reads metadata from shard 1 and tensors across all shards")
    void testSplitGgufReadsMetadataAndTensorsAcrossShards() throws IOException, GGMLImportException {
        Map<String, Object> shard1Meta = new LinkedHashMap<>();
        shard1Meta.put(GGUFHeader.KEY_GENERAL_ARCHITECTURE, "qwen4exp");
        shard1Meta.put(GGUFHeader.KEY_GENERAL_NAME, "Qwen3.8-Flash-Next-Test");
        shard1Meta.put(GGUFHeader.KEY_SPLIT_NO, (short) 0);
        shard1Meta.put(GGUFHeader.KEY_SPLIT_COUNT, (short) 3);
        shard1Meta.put(GGUFHeader.KEY_SPLIT_TENSORS_COUNT, 2);

        Map<String, Object> shard2Meta = new LinkedHashMap<>();
        shard2Meta.put(GGUFHeader.KEY_SPLIT_NO, (short) 1);
        shard2Meta.put(GGUFHeader.KEY_SPLIT_COUNT, (short) 3);

        Map<String, Object> shard3Meta = new LinkedHashMap<>();
        shard3Meta.put(GGUFHeader.KEY_SPLIT_NO, (short) 2);
        shard3Meta.put(GGUFHeader.KEY_SPLIT_COUNT, (short) 3);

        // Shard 1 carries model metadata and 0 tensors (matches Unsloth split GGUF layout)
        File shard1 = writeCustomGGUF("qwen4-UD-Q4_K_XL-00001-of-00003.gguf", shard1Meta, null, null);
        File shard2 = writeCustomGGUF("qwen4-UD-Q4_K_XL-00002-of-00003.gguf", shard2Meta,
                "blk.0.attn_q.weight", new float[]{1.25f, 2.5f, 3.75f, 5.0f});
        File shard3 = writeCustomGGUF("qwen4-UD-Q4_K_XL-00003-of-00003.gguf", shard3Meta,
                "blk.1.attn_k.weight", new float[]{-1.0f, -2.0f, -3.0f, -4.0f});

        // Opening either shard 1 or shard 3 must expose identical metadata and all tensors
        for (File entryPoint : List.of(shard1, shard3)) {
            try (GGUFReader reader = new GGUFReader(entryPoint)) {
                GGMLMetadata metadata = reader.getMetadata();
                assertEquals("qwen4exp", metadata.getArchitecture());
                assertEquals("Qwen3.8-Flash-Next-Test", metadata.getModelName());
                assertEquals(2, reader.getHeader().getTensorCount());
                List<GGMLTensorInfo> tensors = metadata.getTensors();
                assertEquals(2, tensors.size());
                assertEquals("blk.0.attn_q.weight", tensors.get(0).getName());
                assertEquals("blk.1.attn_k.weight", tensors.get(1).getName());

                ByteBuffer t0 = ByteBuffer.wrap(reader.readTensorData(tensors.get(0)))
                        .order(ByteOrder.LITTLE_ENDIAN);
                assertEquals(1.25f, t0.getFloat(), 0.0f);
                assertEquals(2.5f, t0.getFloat(), 0.0f);
                assertEquals(3.75f, t0.getFloat(), 0.0f);
                assertEquals(5.0f, t0.getFloat(), 0.0f);

                ByteBuffer t1Direct = reader.readTensorDataDirect(tensors.get(1));
                assertEquals(-1.0f, t1Direct.getFloat(), 0.0f);
                assertEquals(-2.0f, t1Direct.getFloat(), 0.0f);
                assertEquals(-3.0f, t1Direct.getFloat(), 0.0f);
                assertEquals(-4.0f, t1Direct.getFloat(), 0.0f);

                byte[] rangeBytes = new byte[Float.BYTES];
                reader.readTensorDataRange(tensors.get(1), Float.BYTES * 2L, rangeBytes, 0, Float.BYTES);
                assertEquals(-3.0f, ByteBuffer.wrap(rangeBytes).order(ByteOrder.LITTLE_ENDIAN).getFloat(), 0.0f);

                ByteBuffer rangeBuf = ByteBuffer.allocateDirect(Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
                reader.readTensorDataRange(tensors.get(0), Float.BYTES * 3L, rangeBuf);
                rangeBuf.flip();
                assertEquals(5.0f, rangeBuf.getFloat(), 0.0f);
            }
        }
        assertTrue(shard2.isFile());
    }

    @Test
    @DisplayName("Split GGUF fails closed when any sibling shard is missing")
    void testSplitGgufFailsClosedWhenShardMissing() throws IOException {
        Map<String, Object> shard1Meta = new LinkedHashMap<>();
        shard1Meta.put(GGUFHeader.KEY_GENERAL_ARCHITECTURE, "llama");
        shard1Meta.put(GGUFHeader.KEY_SPLIT_NO, (short) 0);
        shard1Meta.put(GGUFHeader.KEY_SPLIT_COUNT, (short) 3);

        File shard1 = writeCustomGGUF("missing-test-00001-of-00003.gguf", shard1Meta, null, null);
        writeCustomGGUF("missing-test-00003-of-00003.gguf", Map.of(GGUFHeader.KEY_SPLIT_COUNT, (short) 3), null, null);

        IOException err = assertThrows(IOException.class, () -> {
            try (GGUFReader reader = new GGUFReader(shard1)) {
                reader.readHeader();
            }
        });
        assertTrue(err.getMessage().contains("missing-test-00002-of-00003.gguf"),
                "Error must identify the missing shard: " + err.getMessage());
    }

    @Test
    @DisplayName("Split GGUF rejects split.count > 1 on non-split filename")
    void testSplitGgufRejectsNonSplitFilename() throws IOException {
        File nonSplit = writeCustomGGUF("renamed.gguf",
                Map.of(GGUFHeader.KEY_SPLIT_COUNT, (short) 2), null, null);

        assertThrows(GGMLImportException.class, () -> {
            try (GGUFReader reader = new GGUFReader(nonSplit)) {
                reader.readHeader();
            }
        });
    }

    private File writeCustomGGUF(String fileName, Map<String, Object> metadata,
                                 String tensorName, float[] tensorValues) throws IOException {
        File file = tempDir.resolve(fileName).toFile();
        ByteBuffer buf = ByteBuffer.allocate(64 * 1024).order(ByteOrder.LITTLE_ENDIAN);
        buf.putInt(0x46554747);
        buf.putInt(3);
        buf.putLong(tensorName == null ? 0L : 1L);
        buf.putLong(metadata.size());

        for (Map.Entry<String, Object> entry : metadata.entrySet()) {
            byte[] keyBytes = entry.getKey().getBytes(StandardCharsets.UTF_8);
            buf.putLong(keyBytes.length);
            buf.put(keyBytes);
            Object val = entry.getValue();
            if (val instanceof String) {
                byte[] valBytes = ((String) val).getBytes(StandardCharsets.UTF_8);
                buf.putInt(8); // STRING
                buf.putLong(valBytes.length);
                buf.put(valBytes);
            } else if (val instanceof Short) {
                buf.putInt(2); // UINT16
                buf.putShort((Short) val);
            } else if (val instanceof Integer) {
                buf.putInt(5); // INT32
                buf.putInt((Integer) val);
            } else {
                throw new IllegalArgumentException("Unsupported test metadata value: " + val);
            }
        }

        if (tensorName != null) {
            byte[] nameBytes = tensorName.getBytes(StandardCharsets.UTF_8);
            buf.putLong(nameBytes.length);
            buf.put(nameBytes);
            buf.putInt(1);
            buf.putLong(tensorValues.length);
            buf.putInt(GGMLDataType.GGML_TYPE_F32.getTypeId());
            buf.putLong(0L);
        }

        int aligned = ((buf.position() + 31) / 32) * 32;
        while (buf.position() < aligned) {
            buf.put((byte) 0);
        }
        if (tensorValues != null) {
            for (float v : tensorValues) {
                buf.putFloat(v);
            }
        }

        byte[] out = new byte[buf.position()];
        buf.flip();
        buf.get(out);
        try (FileOutputStream fos = new FileOutputStream(file)) {
            fos.write(out);
        }
        return file;
    }

    private File createMinimalGGUFFile() throws IOException {
        File file = tempDir.resolve("minimal.gguf").toFile();
        try (FileOutputStream fos = new FileOutputStream(file)) {
            ByteBuffer buffer = ByteBuffer.allocate(24);
            buffer.order(ByteOrder.LITTLE_ENDIAN);
            // GGUF magic
            buffer.putInt(0x46554747);
            // Version
            buffer.putInt(3);
            // Tensor count
            buffer.putLong(0);
            // Metadata KV count
            buffer.putLong(0);
            fos.write(buffer.array());
        }
        return file;
    }

    private File createGGUFWithVersion(int version) throws IOException {
        File file = tempDir.resolve("versioned.gguf").toFile();
        try (FileOutputStream fos = new FileOutputStream(file)) {
            ByteBuffer buffer = ByteBuffer.allocate(24);
            buffer.order(ByteOrder.LITTLE_ENDIAN);
            buffer.putInt(0x46554747);
            buffer.putInt(version);
            buffer.putLong(0);
            buffer.putLong(0);
            fos.write(buffer.array());
        }
        return file;
    }

    private File createGGUFWithMetadata() throws IOException {
        File file = tempDir.resolve("metadata.gguf").toFile();
        try (FileOutputStream fos = new FileOutputStream(file)) {
            // Calculate sizes
            String keyName = "general.architecture";
            String keyValue = "llama";
            byte[] keyBytes = keyName.getBytes(StandardCharsets.UTF_8);
            byte[] valueBytes = keyValue.getBytes(StandardCharsets.UTF_8);

            // Header (24 bytes) + key length (8) + key + value type (4) + value length (8) + value
            int totalSize = 24 + 8 + keyBytes.length + 4 + 8 + valueBytes.length;
            ByteBuffer buffer = ByteBuffer.allocate(totalSize);
            buffer.order(ByteOrder.LITTLE_ENDIAN);

            // Header
            buffer.putInt(0x46554747); // magic
            buffer.putInt(3);          // version
            buffer.putLong(0);         // tensor count
            buffer.putLong(1);         // metadata KV count

            // Key-value pair
            buffer.putLong(keyBytes.length);   // key length
            buffer.put(keyBytes);              // key
            buffer.putInt(8);                  // value type (8 = string)
            buffer.putLong(valueBytes.length); // value length
            buffer.put(valueBytes);            // value

            fos.write(buffer.array());
        }
        return file;
    }

    private File createGGUFWithLargeMetadataAndTensor() throws IOException {
        File file = tempDir.resolve("large-metadata-tensor.gguf").toFile();
        byte[] key = "general.architecture".getBytes(StandardCharsets.UTF_8);
        byte[] value = new byte[1024 * 1024 + 37];
        Arrays.fill(value, (byte) 'x');
        byte[] tensorName = "test.weight".getBytes(StandardCharsets.UTF_8);

        int unalignedDataOffset = 24
                + Long.BYTES + key.length + Integer.BYTES + Long.BYTES + value.length
                + Long.BYTES + tensorName.length + Integer.BYTES + Long.BYTES
                + Integer.BYTES + Long.BYTES;
        int dataOffset = ((unalignedDataOffset + 31) / 32) * 32;
        ByteBuffer buffer = ByteBuffer.allocate(dataOffset + 4 * Float.BYTES)
                .order(ByteOrder.LITTLE_ENDIAN);

        buffer.putInt(0x46554747);
        buffer.putInt(3);
        buffer.putLong(1);
        buffer.putLong(1);

        buffer.putLong(key.length);
        buffer.put(key);
        buffer.putInt(8);
        buffer.putLong(value.length);
        buffer.put(value);

        buffer.putLong(tensorName.length);
        buffer.put(tensorName);
        buffer.putInt(1);
        buffer.putLong(4);
        buffer.putInt(GGMLDataType.GGML_TYPE_F32.getTypeId());
        buffer.putLong(0);

        while (buffer.position() < dataOffset) {
            buffer.put((byte) 0);
        }
        for (int i = 0; i < 4; i++) {
            buffer.putFloat(i + 0.25f);
        }

        try (FileOutputStream fos = new FileOutputStream(file)) {
            fos.write(buffer.array());
        }
        return file;
    }

    /**
     * One F32 tensor of 4 elements whose payload starts {@code tensorOffset} bytes into the data
     * section. Written as a sparse file so the gap costs no disk space.
     */
    private File createSparseGGUFWithTensorAt(long tensorOffset) throws IOException {
        File file = tempDir.resolve("sparse-beyond-2gib.gguf").toFile();
        byte[] tensorName = "far.weight".getBytes(StandardCharsets.UTF_8);

        int headerBytes = 24
                + Long.BYTES + tensorName.length + Integer.BYTES + Long.BYTES
                + Integer.BYTES + Long.BYTES;
        long dataOffset = ((headerBytes + 31L) / 32) * 32;

        ByteBuffer header = ByteBuffer.allocate(headerBytes).order(ByteOrder.LITTLE_ENDIAN);
        header.putInt(0x46554747);
        header.putInt(3);
        header.putLong(1); // tensor count
        header.putLong(0); // metadata KV count
        header.putLong(tensorName.length);
        header.put(tensorName);
        header.putInt(1);
        header.putLong(4);
        header.putInt(GGMLDataType.GGML_TYPE_F32.getTypeId());
        header.putLong(tensorOffset);
        header.flip();

        ByteBuffer payload = ByteBuffer.allocate(4 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < 4; i++) {
            payload.putFloat(i + 0.5f);
        }
        payload.flip();

        try (FileChannel channel = FileChannel.open(file.toPath(), StandardOpenOption.CREATE_NEW,
                StandardOpenOption.WRITE, StandardOpenOption.SPARSE)) {
            writeFully(channel, header, 0);
            writeFully(channel, payload, dataOffset + tensorOffset);
        }
        return file;
    }

    private static void writeFully(FileChannel channel, ByteBuffer source, long position) throws IOException {
        long filePosition = position;
        while (source.hasRemaining()) {
            filePosition += channel.write(source, filePosition);
        }
    }
}
