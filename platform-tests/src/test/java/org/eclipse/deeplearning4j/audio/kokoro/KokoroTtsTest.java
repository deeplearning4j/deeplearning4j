/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.audio.kokoro;

import onnx.Onnx;
import org.eclipse.deeplearning4j.audio.io.AudioLoader;
import org.eclipse.deeplearning4j.audio.synthesis.AudioSynthesisRequest;
import org.eclipse.deeplearning4j.audio.synthesis.GeneratedAudioFile;
import org.eclipse.deeplearning4j.audio.synthesis.PcmWavFileWriter;
import org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;

import javax.sound.sampled.AudioFileFormat;
import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit and end-to-end tests for Kokoro TTS audio infrastructure:
 * AudioLoader 8-bit PCM fix, PcmWavFileWriter clamping/normalization, KokoroVoicePack (.bin & .npz),
 * KokoroTokenizer & chunking, KokoroPhonemizer, synthetic Kokoro ONNX pipeline, and optional
 * full Kokoro-82M-v1.0-ONNX import + parity check against ONNX Runtime when -Dkokoro.model.dir is set.
 */
@Tag(TagNames.ONNX)
public class KokoroTtsTest {

    @TempDir
    Path tempDir;

    @Test
    void testAudioLoader8BitUnsignedPcmSignedness() throws Exception {
        // Unsigned 8-bit PCM: 0 -> -1.0, 128 -> 0.0, 255 -> +127/128
        byte[] pcm8 = new byte[]{0, (byte) 128, (byte) 255};
        AudioFormat fmt = new AudioFormat(8000f, 8, 1, false, false);
        Path wavPath = tempDir.resolve("pcm8.wav");
        try (AudioInputStream ais = new AudioInputStream(new ByteArrayInputStream(pcm8), fmt, pcm8.length)) {
            AudioSystem.write(ais, AudioFileFormat.Type.WAVE, wavPath.toFile());
        }

        INDArray loaded = AudioLoader.loadWav(wavPath.toFile());
        assertEquals(3L, loaded.length());
        assertEquals(-1.0f, loaded.getFloat(0), 1e-4f);
        assertEquals(0.0f, loaded.getFloat(1), 1e-4f);
        // Java Sound transcodes 8-bit unsigned PCM (255) to 16-bit signed PCM (32767 -> 32767/32768)
        assertEquals(32767.0f / 32768.0f, loaded.getFloat(2), 1e-4f);
    }

    @Test
    void testPcmWavFileWriterClampAndPeakNormalize() throws Exception {
        INDArray hot = Nd4j.createFromArray(-2.0f, -0.5f, 0.0f, 0.5f, 2.0f);

        PcmWavFileWriter clamping = new PcmWavFileWriter(24_000, 16, PcmWavFileWriter.OutOfRangeBehavior.CLAMP);
        Path clampedWav = clamping.write(hot, tempDir, "clamped.wav");
        byte[] clampedBytes = Files.readAllBytes(clampedWav);
        ByteBuffer clampedBuf = ByteBuffer.wrap(clampedBytes).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(Short.MIN_VALUE, clampedBuf.getShort(44));
        assertEquals(Short.MAX_VALUE, clampedBuf.getShort(52));

        PcmWavFileWriter peakNorm = new PcmWavFileWriter(24_000, 16, PcmWavFileWriter.OutOfRangeBehavior.PEAK_NORMALIZE);
        Path normWav = peakNorm.write(hot, tempDir, "norm.wav");
        byte[] normBytes = Files.readAllBytes(normWav);
        ByteBuffer normBuf = ByteBuffer.wrap(normBytes).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(Short.MIN_VALUE, normBuf.getShort(44));
        assertEquals((short) Math.round(-0.25d * Short.MAX_VALUE), normBuf.getShort(46));
        assertEquals(Short.MAX_VALUE, normBuf.getShort(52));

        assertThrows(IllegalArgumentException.class,
                () -> clamping.write(Nd4j.createFromArray(Float.NaN), tempDir, "nan.wav"));
    }

    @Test
    void testKokoroVoicePackBinAndNpzAndBlending() throws Exception {
        // 1) Raw float32 .bin file [3, 1, 256]
        Path binFile = tempDir.resolve("af_test.bin");
        float[] raw = new float[3 * KokoroVoicePack.STYLE_DIM];
        for (int row = 0; row < 3; row++) {
            for (int c = 0; c < KokoroVoicePack.STYLE_DIM; c++) {
                raw[row * KokoroVoicePack.STYLE_DIM + c] = row + c * 0.001f;
            }
        }
        ByteBuffer bb = ByteBuffer.allocate(raw.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : raw) {
            bb.putFloat(v);
        }
        Files.write(binFile, bb.array());

        try (KokoroVoicePack binPack = KokoroVoicePack.load(binFile)) {
            assertTrue(binPack.hasVoice("af_test"));
            try (INDArray s0 = binPack.styleFor("af_test", 0);
                 INDArray s2 = binPack.styleFor("af_test", 99)) {
                assertArrayEquals(new long[]{1, KokoroVoicePack.STYLE_DIM}, s0.shape());
                assertEquals(0.0f, s0.getFloat(0, 0), 1e-6f);
                assertEquals(2.0f, s2.getFloat(0, 0), 1e-6f); // clamped to last row
            }
        }

        // 2) NPZ bundle containing two voices
        Path npzFile = tempDir.resolve("voices-v1.0.bin");
        writeMinimalNpz(npzFile, Map.of(
                "af_alpha", filledFloatRow(1.0f),
                "am_beta", filledFloatRow(3.0f)
        ));
        try (KokoroVoicePack npzPack = KokoroVoicePack.load(npzFile)) {
            assertTrue(npzPack.hasVoice("af_alpha"));
            assertTrue(npzPack.hasVoice("am_beta"));
            try (INDArray blended = npzPack.blendStyles("af_alpha", "am_beta", 0.25f, 0)) {
                assertArrayEquals(new long[]{1, KokoroVoicePack.STYLE_DIM}, blended.shape());
                assertEquals(2.5f, blended.getFloat(0, 0), 1e-5f);
            }
        }
    }

    @Test
    void testKokoroTokenizerEncodingWrappingAndChunking() {
        KokoroTokenizer tokenizer = KokoroTokenizer.defaultV1();
        String ipa = "h\u0259l\u02c8o\u028a w\u025c\u02d0ld.";
        int[] ids = tokenizer.encodePhonemes(ipa);
        assertTrue(ids.length > 0);
        long[] wrapped = tokenizer.wrapWithPadTokens(ids);
        assertEquals(ids.length + 2, wrapped.length);
        assertEquals(0L, wrapped[0]);
        assertEquals(0L, wrapped[wrapped.length - 1]);

        String longIpa = "h\u0259l\u02c8o\u028a w\u025c\u02d0ld. ".repeat(15).trim();
        List<String> chunks = tokenizer.chunkPhonemes(longIpa, 30);
        assertTrue(chunks.size() >= 4, "Expected multiple chunks, got " + chunks.size());
        for (String chunk : chunks) {
            int count = tokenizer.encodePhonemes(chunk).length;
            assertTrue(count > 0 && count <= 30, "Chunk token count out of range: " + count);
        }
    }

    @Test
    void testEspeakNgPhonemizerWhenAvailable() throws Exception {
        Assumptions.assumeTrue(Files.isExecutable(Path.of("/usr/bin/espeak-ng")),
                "espeak-ng not installed");
        KokoroPhonemizer phonemizer = KokoroPhonemizer.espeakNg("/usr/bin/espeak-ng");
        String ipa = phonemizer.phonemize("Hello world.", "en-us");
        assertFalse(ipa.isBlank(), "espeak-ng returned blank IPA");
        int[] ids = KokoroTokenizer.defaultV1().encodePhonemes(ipa);
        assertTrue(ids.length >= 6, "Expected >= 6 Kokoro tokens from espeak-ng IPA '" + ipa + "', got " + ids.length);
    }

    @Test
    void testKokoroTtsModelSyntheticOnnxEndToEnd() throws Exception {
        // Minimal ONNX graph matching Kokoro ABI: (input_ids, style, speed) -> waveform
        Onnx.GraphProto.Builder gb = Onnx.GraphProto.newBuilder().setName("synthetic_kokoro");
        gb.addInput(OnnxOpTestHelper.makeValueInfo("input_ids", DataType.INT64, new long[]{1, -1}));
        gb.addInput(OnnxOpTestHelper.makeValueInfo("style", DataType.FLOAT, new long[]{1, 256}));
        gb.addInput(OnnxOpTestHelper.makeValueInfo("speed", DataType.FLOAT, new long[]{1}));
        gb.addOutput(OnnxOpTestHelper.makeValueInfo("waveform", DataType.FLOAT, new long[]{1, -1}));

        // Cast input_ids to float, divide by 200, multiply by speed, add mean(style)
        gb.addNode(Onnx.NodeProto.newBuilder().setName("cast_ids").setOpType("Cast")
                .addInput("input_ids").addOutput("ids_f")
                .addAttribute(OnnxOpTestHelper.intAttr("to", Onnx.TensorProto.DataType.FLOAT_VALUE)));
        gb.addNode(Onnx.NodeProto.newBuilder().setName("scale_ids").setOpType("Mul")
                .addInput("ids_f").addInput("speed").addOutput("scaled_ids"));
        gb.addNode(Onnx.NodeProto.newBuilder().setName("mean_style").setOpType("ReduceMean")
                .addInput("style").addOutput("style_m")
                .addAttribute(OnnxOpTestHelper.intsAttr("axes", 1))
                .addAttribute(OnnxOpTestHelper.intAttr("keepdims", 1)));
        gb.addNode(Onnx.NodeProto.newBuilder().setName("add_style").setOpType("Add")
                .addInput("scaled_ids").addInput("style_m").addOutput("raw_wav"));
        gb.addNode(Onnx.NodeProto.newBuilder().setName("tanh_wav").setOpType("Tanh")
                .addInput("raw_wav").addOutput("waveform"));

        Onnx.ModelProto proto = Onnx.ModelProto.newBuilder()
                .setIrVersion(9)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(17))
                .setGraph(gb.build())
                .build();
        Path onnxPath = tempDir.resolve("synthetic_kokoro.onnx");
        Files.write(onnxPath, proto.toByteArray());

        Map<String, INDArray> voices = new LinkedHashMap<>();
        voices.put("af_heart", Nd4j.ones(DataType.FLOAT, 64, 256).mul(0.05f));

        try (KokoroTtsModel model = KokoroTtsModel.builder()
                .modelPath(onnxPath)
                .voicePack(KokoroVoicePack.fromMap(voices))
                .phonemizer(KokoroPhonemizer.passthrough())
                .defaultVoice("af_heart")
                .build()) {
            GeneratedAudioFile out = model.generate(
                    new AudioSynthesisRequest(UUID.randomUUID(), "h\u0259l\u02c8o\u028a", "af_heart", "en-us",
                            Map.of("speed", 1.1f, "isPhonemes", true)),
                    tempDir);
            assertTrue(Files.isRegularFile(out.getCompletedFile()));
            assertEquals("audio/wav", out.getMediaType());
            assertEquals(24_000, AudioLoader.getSampleRate(out.getCompletedFile().toFile()));
            assertTrue(Files.size(out.getCompletedFile()) > 44L);
        }
    }

    @Test
    void testRealKokoro82MOnnxImportAndParityWithOrt() throws Exception {
        String modelDirProp = System.getProperty("kokoro.model.dir");
        Assumptions.assumeTrue(modelDirProp != null && !modelDirProp.isBlank(),
                "Set -Dkokoro.model.dir=<dir containing model.onnx, tokenizer.json, voices/af_heart.bin> to run real Kokoro-82M parity");
        Path dir = Path.of(modelDirProp);
        Path modelFile = dir.resolve("model.onnx");
        Path voiceFile = dir.resolve("voices").resolve("af_heart.bin");
        Path tokenizerFile = dir.resolve("tokenizer.json");
        Assumptions.assumeTrue(Files.isRegularFile(modelFile) && Files.isRegularFile(voiceFile),
                "Missing Kokoro model or voice file in " + dir);

        KokoroTokenizer tokenizer = Files.isRegularFile(tokenizerFile)
                ? KokoroTokenizer.fromJsonFile(tokenizerFile)
                : KokoroTokenizer.defaultV1();
        // Short English IPA phrase ("Hello world.") for fast parity verification
        int[] phonemeIds = tokenizer.encodePhonemes("h\u0259l\u02c8o\u028a w\u025c\u02d0ld.");
        assertTrue(phonemeIds.length > 0);
        long[] wrapped = tokenizer.wrapWithPadTokens(phonemeIds);

        INDArray ortWaveform;
        try (KokoroVoicePack vp = KokoroVoicePack.fromRawBinFile("af_heart", voiceFile);
             INDArray inputIds = Nd4j.createFromArray(wrapped).reshape(1, wrapped.length);
             INDArray style = vp.styleFor("af_heart", phonemeIds.length);
             INDArray speed = Nd4j.createFromArray(new float[]{1.0f});
             OnnxRuntimeRunner ort = OnnxRuntimeRunner.builder()
                     .modelUri(modelFile.toAbsolutePath().toString())
                     .build()) {
            Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put("input_ids", inputIds);
            feed.put("style", style);
            feed.put("speed", speed);
            Map<String, INDArray> ortOut = ort.exec(feed);
            INDArray raw = ortOut.values().iterator().next();
            ortWaveform = raw.reshape(raw.length()).castTo(DataType.FLOAT).dup();
        }

        try (KokoroTtsModel kokoro = KokoroTtsModel.builder()
                .modelPath(modelFile)
                .voicesPath(voiceFile)
                .tokenizer(tokenizer)
                .phonemizer(KokoroPhonemizer.passthrough())
                .defaultVoice("af_heart")
                .build();
             INDArray sdWaveform = kokoro.inferChunk(phonemeIds, "af_heart", 1.0f)) {

            assertEquals(ortWaveform.length(), sdWaveform.length(),
                    "Kokoro SameDiff vs ORT waveform length mismatch");
            assertTrue(sdWaveform.length() > 1000L, "Expected non-trivial audio output");

            // Check finite & non-silent
            double rms = Math.sqrt(sdWaveform.mul(sdWaveform).meanNumber().doubleValue());
            assertTrue(Double.isFinite(rms) && rms > 1e-3, "Expected audible finite waveform, rms=" + rms);
            assertFalse(sdWaveform.isNaN().any(), "Waveform contains NaN");

            // Compute Pearson correlation and MAE against ORT (note Kokoro SineGen includes small Gaussian noise)
            double[] a = ortWaveform.toDoubleVector();
            double[] b = sdWaveform.toDoubleVector();
            double maxAbs = 0.0;
            double maeSum = 0.0;
            for (int i = 0; i < a.length; i++) {
                double d = Math.abs(a[i] - b[i]);
                maeSum += d;
                if (d > maxAbs) {
                    maxAbs = d;
                }
            }
            double mae = maeSum / a.length;
            double corr = pearsonCorrelation(a, b);
            assertTrue(corr > 0.90,
                    "Kokoro SameDiff vs ORT waveform correlation too low: corr=" + corr
                            + ", mae=" + mae + ", maxAbs=" + maxAbs);

            // Also verify WAV export via AudioFileGenerator
            GeneratedAudioFile wav = kokoro.generate(
                    new AudioSynthesisRequest(UUID.randomUUID(), "h\u0259l\u02c8o\u028a w\u025c\u02d0ld.",
                            "af_heart", "en-us", Map.of("speed", 1.0f, "isPhonemes", true)),
                    tempDir);
            assertTrue(Files.isRegularFile(wav.getCompletedFile()));
            assertEquals(24_000, AudioLoader.getSampleRate(wav.getCompletedFile().toFile()));

            // Verify dynamic sequence length on the SAME imported KokoroTtsModel instance (no baked shapes)
            int[] longerIds = tokenizer.encodePhonemes("h\u0259l\u02c8o\u028a, \u00f0\u026as \u026az k\u0259k\u02c8\u0254\u0279o\u028a!");
            assertTrue(longerIds.length > phonemeIds.length);
            try (INDArray longerWave = kokoro.inferChunk(longerIds, "af_heart", 1.0f)) {
                assertTrue(longerWave.length() > sdWaveform.length(),
                        "Expected longer utterance (" + longerWave.length()
                                + " samples) to exceed shorter (" + sdWaveform.length() + " samples)");
                assertFalse(longerWave.isNaN().any(), "Longer utterance waveform contains NaN");
            }
        } finally {
            ortWaveform.close();
        }
    }

    private static double pearsonCorrelation(double[] x, double[] y) {
        double mx = 0.0;
        double my = 0.0;
        for (int i = 0; i < x.length; i++) {
            mx += x[i];
            my += y[i];
        }
        mx /= x.length;
        my /= y.length;
        double num = 0.0;
        double dx2 = 0.0;
        double dy2 = 0.0;
        for (int i = 0; i < x.length; i++) {
            double dx = x[i] - mx;
            double dy = y[i] - my;
            num += dx * dy;
            dx2 += dx * dx;
            dy2 += dy * dy;
        }
        return num / Math.sqrt(dx2 * dy2 + 1e-12);
    }

    private static float[] filledFloatRow(float value) {
        float[] row = new float[KokoroVoicePack.STYLE_DIM];
        for (int i = 0; i < row.length; i++) {
            row[i] = value;
        }
        return row;
    }

    private static void writeMinimalNpz(Path npzFile, Map<String, float[]> entries) throws IOException {
        try (ZipOutputStream zos = new ZipOutputStream(Files.newOutputStream(npzFile))) {
            for (Map.Entry<String, float[]> e : entries.entrySet()) {
                zos.putNextEntry(new ZipEntry(e.getKey() + ".npy"));
                zos.write(encodeFloat32Npy(e.getValue()));
                zos.closeEntry();
            }
        }
    }

    private static byte[] encodeFloat32Npy(float[] values) throws IOException {
        int rows = values.length / KokoroVoicePack.STYLE_DIM;
        String dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + rows + ", 1, "
                + KokoroVoicePack.STYLE_DIM + "), }";
        int pad = 16 - ((10 + dict.length() + 1) % 16);
        if (pad == 16) {
            pad = 0;
        }
        String header = dict + " ".repeat(pad) + "\n";
        byte[] headerBytes = header.getBytes(StandardCharsets.US_ASCII);

        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0});
        out.write(headerBytes.length & 0xFF);
        out.write((headerBytes.length >> 8) & 0xFF);
        out.write(headerBytes);

        ByteBuffer bb = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : values) {
            bb.putFloat(v);
        }
        out.write(bb.array());
        return out.toByteArray();
    }
}
