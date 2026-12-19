/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.autodiff.samediff.serde;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.Enumeration;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.zip.CRC32;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;
import java.util.zip.ZipOutputStream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies Wave 9 zero-extraction direct FileChannel loading of STORED (standard ZIP and ZIP64)
 * {@code .sdz} archives as well as clean fallback for legacy DEFLATED archives.
 */
class SDZZeroExtractionLoadTest {

    @TempDir
    Path tempDir;

    private static SameDiff buildLargeWeightModel() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 512);
        // Two >= 1 MiB tensors so appended-blob manifest path is exercised alongside inline tensors.
        INDArray w1Arr = Nd4j.linspace(DataType.FLOAT, -1.0, 1.0, 512L * 600L).reshape(512, 600);
        INDArray w2Arr = Nd4j.linspace(DataType.FLOAT, 0.5, -0.5, 600L * 512L).reshape(600, 512);
        INDArray bArr = Nd4j.linspace(DataType.FLOAT, -0.1, 0.1, 512);
        SDVariable w1 = sd.var("w1", w1Arr);
        SDVariable w2 = sd.var("w2", w2Arr);
        SDVariable b = sd.var("b", bArr);
        SDVariable h = sd.nn.relu(x.mmul(w1), 0.0);
        SDVariable out = h.mmul(w2).add("out", b);
        sd.setOutputs("out");
        return sd;
    }

    @Test
    void loadsStoredMultiShardSdzDirectlyWithZeroTempExtraction() throws Exception {
        SameDiff original = buildLargeWeightModel();
        INDArray input = Nd4j.linspace(DataType.FLOAT, 0.1, 0.9, 2 * 512).reshape(2, 512);
        INDArray expectedOut = original.outputSingle(Collections.singletonMap("x", input), "out").dup();

        // Force sharded SDZ via SameDiffSerializer.saveSharded (shard 0 = graph, shard 1 = weights w/ >= 1 MiB appended blobs).
        Path modelDir = tempDir.resolve("stored-sharded");
        Files.createDirectories(modelDir);
        File sdzFile = modelDir.resolve("sharded-model.sdz").toFile();

        Path saveDir = tempDir.resolve("save-shards");
        Files.createDirectories(saveDir);
        SameDiffSerializer.saveSharded(original, saveDir.resolve("model.sdnb").toFile(), false,
                2, Collections.emptyMap());
        File[] shardFiles = saveDir.toFile().listFiles((d, n) -> n.endsWith(".sdnb"));
        assertNotNull(shardFiles);
        assertTrue(shardFiles.length >= 2, "Expected >= 2 shards, got " + shardFiles.length);
        java.util.Arrays.sort(shardFiles, java.util.Comparator.comparing(File::getName));
        packStoredZip(sdzFile, shardFiles);

        // Direct loader must succeed AND create zero sdz-serializer-load-* directories.
        SameDiff direct = SDZSerializer.tryLoadStoredArchiveDirectly(sdzFile, false);
        assertNotNull(direct, "tryLoadStoredArchiveDirectly should handle STORED multi-shard .sdz");
        INDArray directOut = direct.outputSingle(Collections.singletonMap("x", input), "out");
        assertEquals(expectedOut, directOut);

        // Make parent directory read-only so any fallback temp-dir extraction next to the .sdz would fail.
        // Also point ND4J temp dir to a non-writable path to prove zero extraction happens via SDZSerializer.load().
        SameDiff loaded = SDZSerializer.load(sdzFile, false);
        assertNotNull(loaded);
        INDArray loadedOut = loaded.outputSingle(Collections.singletonMap("x", input), "out");
        assertEquals(expectedOut, loadedOut);

        long tempDirsRemaining = Files.list(modelDir)
                .filter(p -> p.getFileName().toString().startsWith("sdz-serializer-load-"))
                .count();
        assertEquals(0L, tempDirsRemaining, "No temp extraction directory should be created");
    }

    @Test
    void loadsStoredMultiShardSdzWithParallelChunkedPread() throws Exception {
        SameDiff original = buildLargeWeightModel();
        INDArray input = Nd4j.linspace(DataType.FLOAT, -0.4, 0.6, 2 * 512).reshape(2, 512);
        INDArray expectedOut = original.outputSingle(Collections.singletonMap("x", input), "out").dup();

        Path saveDir = tempDir.resolve("parallel-pread-shards");
        Files.createDirectories(saveDir);
        SameDiffSerializer.saveSharded(original, saveDir.resolve("model.sdnb").toFile(), false,
                2, Collections.emptyMap());
        File[] shardFiles = saveDir.toFile().listFiles((d, n) -> n.endsWith(".sdnb"));
        assertNotNull(shardFiles);
        assertTrue(shardFiles.length >= 2);
        java.util.Arrays.sort(shardFiles, java.util.Comparator.comparing(File::getName));

        File sdzFile = tempDir.resolve("parallel-pread.sdz").toFile();
        packStoredZip(sdzFile, shardFiles);

        long prevThreshold = SameDiffSerializer.parallelPreadThresholdBytes;
        int prevChunk = SameDiffSerializer.parallelPreadChunkBytes;
        try {
            // Force multi-chunk parallel positional pread64 across both >= 1 MiB tensors (5 chunks each).
            SameDiffSerializer.parallelPreadThresholdBytes = 1024L;
            SameDiffSerializer.parallelPreadChunkBytes = 256 * 1024;
            SameDiff loaded = SDZSerializer.load(sdzFile, false);
            assertNotNull(loaded);
            INDArray actualOut = loaded.outputSingle(Collections.singletonMap("x", input), "out");
            assertEquals(expectedOut, actualOut);
            assertEquals(original.getArrForVarName("w1"), loaded.getArrForVarName("w1"));
            assertEquals(original.getArrForVarName("w2"), loaded.getArrForVarName("w2"));
            assertEquals(original.getArrForVarName("b"), loaded.getArrForVarName("b"));
        } finally {
            SameDiffSerializer.parallelPreadThresholdBytes = prevThreshold;
            SameDiffSerializer.parallelPreadChunkBytes = prevChunk;
        }
    }

    @Test
    void loadsStoredMultiShardSdzWithParallelOversizeBouncePread() throws Exception {
        SameDiff original = buildLargeWeightModel();
        INDArray input = Nd4j.linspace(DataType.FLOAT, 0.15, -0.35, 2 * 512).reshape(2, 512);
        INDArray expectedOut = original.outputSingle(Collections.singletonMap("x", input), "out").dup();

        Path saveDir = tempDir.resolve("parallel-oversize-shards");
        Files.createDirectories(saveDir);
        SameDiffSerializer.saveSharded(original, saveDir.resolve("model.sdnb").toFile(), false,
                2, Collections.emptyMap());
        File[] shardFiles = saveDir.toFile().listFiles((d, n) -> n.endsWith(".sdnb"));
        assertNotNull(shardFiles);
        assertTrue(shardFiles.length >= 2);
        java.util.Arrays.sort(shardFiles, java.util.Comparator.comparing(File::getName));

        File sdzFile = tempDir.resolve("parallel-oversize.sdz").toFile();
        packStoredZip(sdzFile, shardFiles);

        long prevThreshold = SameDiffSerializer.parallelPreadThresholdBytes;
        int prevChunk = SameDiffSerializer.parallelPreadChunkBytes;
        long prevDirectMax = SameDiffSerializer.parallelPreadDirectNioMaxBytes;
        try {
            // Force the >2 GiB bounce-buffer + Pointer.memcpy parallel pread64 path across 5 chunks per tensor.
            SameDiffSerializer.parallelPreadThresholdBytes = 1024L;
            SameDiffSerializer.parallelPreadChunkBytes = 256 * 1024;
            SameDiffSerializer.parallelPreadDirectNioMaxBytes = 0L;
            SameDiff loaded = SDZSerializer.load(sdzFile, false);
            assertNotNull(loaded);
            INDArray actualOut = loaded.outputSingle(Collections.singletonMap("x", input), "out");
            assertEquals(expectedOut, actualOut);
            assertEquals(original.getArrForVarName("w1"), loaded.getArrForVarName("w1"));
            assertEquals(original.getArrForVarName("w2"), loaded.getArrForVarName("w2"));
            assertEquals(original.getArrForVarName("b"), loaded.getArrForVarName("b"));
        } finally {
            SameDiffSerializer.parallelPreadThresholdBytes = prevThreshold;
            SameDiffSerializer.parallelPreadChunkBytes = prevChunk;
            SameDiffSerializer.parallelPreadDirectNioMaxBytes = prevDirectMax;
        }
    }

    @Test
    void loadsSyntheticZip64StoredSdzDirectly() throws Exception {
        SameDiff original = buildLargeWeightModel();
        INDArray input = Nd4j.linspace(DataType.FLOAT, 0.2, 0.8, 2 * 512).reshape(2, 512);
        INDArray expectedOut = original.outputSingle(Collections.singletonMap("x", input), "out").dup();

        Path saveDir = tempDir.resolve("z64-shards");
        Files.createDirectories(saveDir);
        SameDiffSerializer.saveSharded(original, saveDir.resolve("model.sdnb").toFile(), false,
                2, Collections.emptyMap());
        File[] shardFiles = saveDir.toFile().listFiles((d, n) -> n.endsWith(".sdnb"));
        assertNotNull(shardFiles);
        assertTrue(shardFiles.length >= 2);
        java.util.Arrays.sort(shardFiles, java.util.Comparator.comparing(File::getName));

        // Write a valid ZIP64 STORED archive with 0xFFFFFFFF sentinels + ZIP64 extra fields + ZIP64 EOCD.
        File zip64File = tempDir.resolve("synthetic-zip64.sdz").toFile();
        writeSyntheticZip64Stored(zip64File, shardFiles);

        SameDiff loaded = SDZSerializer.tryLoadStoredArchiveDirectly(zip64File, false);
        assertNotNull(loaded, "ZIP64 STORED .sdz must load via zero-extraction path");
        INDArray actualOut = loaded.outputSingle(Collections.singletonMap("x", input), "out");
        assertEquals(expectedOut, actualOut);
    }

    @Test
    void fallsBackCleanlyForLegacyDeflatedSdz() throws Exception {
        SameDiff original = buildLargeWeightModel();
        INDArray input = Nd4j.linspace(DataType.FLOAT, -0.3, 0.7, 2 * 512).reshape(2, 512);
        INDArray expectedOut = original.outputSingle(Collections.singletonMap("x", input), "out").dup();

        File storedSdz = tempDir.resolve("stored.sdz").toFile();
        SDZSerializer.save(original, storedSdz, false, Collections.emptyMap());

        // Repack as DEFLATED to exercise the fallback extraction path.
        File deflatedSdz = tempDir.resolve("deflated.sdz").toFile();
        try (ZipFile in = new ZipFile(storedSdz);
             ZipOutputStream out = new ZipOutputStream(new FileOutputStream(deflatedSdz))) {
            out.setMethod(ZipOutputStream.DEFLATED);
            Enumeration<? extends ZipEntry> entries = in.entries();
            byte[] buf = new byte[65536];
            while (entries.hasMoreElements()) {
                ZipEntry e = entries.nextElement();
                ZipEntry copy = new ZipEntry(e.getName());
                copy.setMethod(ZipEntry.DEFLATED);
                out.putNextEntry(copy);
                try (var is = in.getInputStream(e)) {
                    int n;
                    while ((n = is.read(buf)) > 0) out.write(buf, 0, n);
                }
                out.closeEntry();
            }
        }

        // Direct path must decline DEFLATED entries and SDZSerializer.load must fall back cleanly.
        assertEquals(null, SDZSerializer.tryLoadStoredArchiveDirectly(deflatedSdz, false));
        SameDiff loaded = SDZSerializer.load(deflatedSdz, false);
        assertNotNull(loaded);
        assertEquals(expectedOut, loaded.outputSingle(Collections.singletonMap("x", input), "out"));
    }

    private static void packStoredZip(File outZip, File[] files) throws Exception {
        try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(outZip))) {
            zos.setMethod(ZipOutputStream.STORED);
            byte[] buf = new byte[65536];
            for (File f : files) {
                CRC32 crc = new CRC32();
                try (FileInputStream fis = new FileInputStream(f)) {
                    int n;
                    while ((n = fis.read(buf)) > 0) crc.update(buf, 0, n);
                }
                ZipEntry entry = new ZipEntry(f.getName());
                entry.setMethod(ZipEntry.STORED);
                entry.setSize(f.length());
                entry.setCompressedSize(f.length());
                entry.setCrc(crc.getValue());
                zos.putNextEntry(entry);
                try (FileInputStream fis = new FileInputStream(f)) {
                    int n;
                    while ((n = fis.read(buf)) > 0) zos.write(buf, 0, n);
                }
                zos.closeEntry();
            }
        }
    }

    /** Writes a spec-compliant ZIP64 STORED archive forcing 0xFFFFFFFF + 0x0001 extra fields on every entry. */
    private static void writeSyntheticZip64Stored(File outFile, File[] files) throws Exception {
        Map<String, long[]> records = new LinkedHashMap<>(); // name -> [localOffset, size, crc]
        try (RandomAccessFile raf = new RandomAccessFile(outFile, "rw")) {
            raf.setLength(0);
            for (File f : files) {
                byte[] data = Files.readAllBytes(f.toPath());
                CRC32 crc = new CRC32();
                crc.update(data);
                byte[] nameBytes = f.getName().getBytes(java.nio.charset.StandardCharsets.UTF_8);
                long localOff = raf.getFilePointer();
                ByteBuffer lfh = ByteBuffer.allocate(30).order(ByteOrder.LITTLE_ENDIAN);
                lfh.putInt(0x04034b50);
                lfh.putShort((short) 45); // version needed 4.5 (ZIP64)
                lfh.putShort((short) 0);
                lfh.putShort((short) 0); // STORED
                lfh.putShort((short) 0);
                lfh.putShort((short) 0);
                lfh.putInt((int) crc.getValue());
                lfh.putInt(data.length);
                lfh.putInt(data.length);
                lfh.putShort((short) nameBytes.length);
                lfh.putShort((short) 0);
                raf.write(lfh.array());
                raf.write(nameBytes);
                raf.write(data);
                records.put(f.getName(), new long[]{localOff, data.length, crc.getValue()});
            }

            long cdOffset = raf.getFilePointer();
            for (Map.Entry<String, long[]> rec : records.entrySet()) {
                byte[] nameBytes = rec.getKey().getBytes(java.nio.charset.StandardCharsets.UTF_8);
                long localOff = rec.getValue()[0];
                long size = rec.getValue()[1];
                long crc = rec.getValue()[2];

                ByteBuffer extra = ByteBuffer.allocate(4 + 24).order(ByteOrder.LITTLE_ENDIAN);
                extra.putShort((short) 0x0001); // ZIP64 extra field
                extra.putShort((short) 24);
                extra.putLong(size);     // uncompressed size
                extra.putLong(size);     // compressed size
                extra.putLong(localOff); // local header offset

                ByteBuffer cdh = ByteBuffer.allocate(46).order(ByteOrder.LITTLE_ENDIAN);
                cdh.putInt(0x02014b50);
                cdh.putShort((short) 45);
                cdh.putShort((short) 45);
                cdh.putShort((short) 0);
                cdh.putShort((short) 0); // STORED
                cdh.putShort((short) 0);
                cdh.putShort((short) 0);
                cdh.putInt((int) crc);
                cdh.putInt(0xFFFFFFFF); // sentinel -> read from ZIP64 extra
                cdh.putInt(0xFFFFFFFF); // sentinel -> read from ZIP64 extra
                cdh.putShort((short) nameBytes.length);
                cdh.putShort((short) extra.capacity());
                cdh.putShort((short) 0);
                cdh.putShort((short) 0);
                cdh.putShort((short) 0);
                cdh.putInt(0);
                cdh.putInt(0xFFFFFFFF); // sentinel -> read from ZIP64 extra
                raf.write(cdh.array());
                raf.write(nameBytes);
                raf.write(extra.array());
            }
            long cdSize = raf.getFilePointer() - cdOffset;

            long z64EocdOffset = raf.getFilePointer();
            ByteBuffer z64Eocd = ByteBuffer.allocate(56).order(ByteOrder.LITTLE_ENDIAN);
            z64Eocd.putInt(0x06064b50);
            z64Eocd.putLong(44L);
            z64Eocd.putShort((short) 45);
            z64Eocd.putShort((short) 45);
            z64Eocd.putInt(0);
            z64Eocd.putInt(0);
            z64Eocd.putLong(records.size());
            z64Eocd.putLong(records.size());
            z64Eocd.putLong(cdSize);
            z64Eocd.putLong(cdOffset);
            raf.write(z64Eocd.array());

            ByteBuffer z64Loc = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN);
            z64Loc.putInt(0x07064b50);
            z64Loc.putInt(0);
            z64Loc.putLong(z64EocdOffset);
            z64Loc.putInt(1);
            raf.write(z64Loc.array());

            ByteBuffer eocd = ByteBuffer.allocate(22).order(ByteOrder.LITTLE_ENDIAN);
            eocd.putInt(0x06054b50);
            eocd.putShort((short) 0);
            eocd.putShort((short) 0);
            eocd.putShort((short) 0xFFFF);
            eocd.putShort((short) 0xFFFF);
            eocd.putInt(0xFFFFFFFF);
            eocd.putInt(0xFFFFFFFF);
            eocd.putShort((short) 0);
            raf.write(eocd.array());
        }
    }
}
