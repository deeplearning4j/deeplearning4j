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
import org.eclipse.deeplearning4j.audio.synthesis.AudioChunk;
import org.eclipse.deeplearning4j.audio.synthesis.AudioResampler;
import org.eclipse.deeplearning4j.audio.synthesis.AudioSynthesisRequest;
import org.eclipse.deeplearning4j.audio.synthesis.GeneratedAudioFile;
import org.eclipse.deeplearning4j.audio.synthesis.PcmWavFileWriter;
import org.eclipse.deeplearning4j.audio.synthesis.Phonemizer;
import org.eclipse.deeplearning4j.audio.synthesis.SameDiffGraphCache;
import org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.nd4j.autodiff.samediff.optimize.OptimizerSet;
import org.nd4j.autodiff.samediff.optimize.optimizations.AttentionFusionOptimizations;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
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
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.Stream;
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
            assertTrue(npzPack.hasVoice("af_alpha*0.25+am_beta*0.75"));
            assertTrue(npzPack.hasVoice("af_alpha+am_beta"));
            assertFalse(npzPack.hasVoice("af_alpha+unknown_voice"));
            assertFalse(npzPack.hasVoice("af_alpha*0.0+am_beta*1.0"));

            try (INDArray blended = npzPack.blendStyles("af_alpha", "am_beta", 0.25f, 0)) {
                assertArrayEquals(new long[]{1, KokoroVoicePack.STYLE_DIM}, blended.shape());
                assertEquals(2.5f, blended.getFloat(0, 0), 1e-5f);
            }
            try (INDArray exprBlended = npzPack.styleFor("af_alpha*0.25+am_beta*0.75", 0);
                 INDArray equalBlended = npzPack.styleFor("af_alpha+am_beta", 0)) {
                assertArrayEquals(new long[]{1, KokoroVoicePack.STYLE_DIM}, exprBlended.shape());
                assertEquals(2.5f, exprBlended.getFloat(0, 0), 1e-5f);
                assertEquals(2.0f, equalBlended.getFloat(0, 0), 1e-5f);
            }
            assertThrows(IllegalArgumentException.class, () -> npzPack.styleFor("af_alpha+missing", 0));
            assertThrows(IllegalArgumentException.class, () -> npzPack.styleFor("af_alpha*-1.0+am_beta*1.0", 0));
        }
    }

    @Test
    void testPcmInMemoryStreamingWavAndAudioResampler() throws Exception {
        float[] hot = new float[]{-2.0f, -0.5f, 0.0f, 0.5f, 2.0f};
        byte[] clampedPcm = PcmWavFileWriter.encodePcm16Le(hot, PcmWavFileWriter.OutOfRangeBehavior.CLAMP);
        assertEquals(hot.length * 2, clampedPcm.length);
        ByteBuffer clampedBuf = ByteBuffer.wrap(clampedPcm).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(Short.MIN_VALUE, clampedBuf.getShort(0));
        assertEquals(Short.MAX_VALUE, clampedBuf.getShort(8));

        ByteArrayOutputStream wavStream = new ByteArrayOutputStream();
        PcmWavFileWriter.writeWav(hot, 24_000, PcmWavFileWriter.OutOfRangeBehavior.PEAK_NORMALIZE, wavStream);
        byte[] wavBytes = wavStream.toByteArray();
        assertEquals(44 + hot.length * 2, wavBytes.length);
        assertEquals("RIFF", new String(wavBytes, 0, 4, StandardCharsets.US_ASCII));
        assertEquals("WAVE", new String(wavBytes, 8, 4, StandardCharsets.US_ASCII));
        ByteBuffer wavBuf = ByteBuffer.wrap(wavBytes).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(24_000, wavBuf.getInt(24));
        assertEquals((short) Math.round(-0.25d * Short.MAX_VALUE), wavBuf.getShort(46));

        try (INDArray hotArr = Nd4j.createFromArray(hot)) {
            byte[] fromArr = PcmWavFileWriter.encodePcm16Le(hotArr, PcmWavFileWriter.OutOfRangeBehavior.CLAMP);
            assertArrayEquals(clampedPcm, fromArr);

            ByteArrayOutputStream arrWavStream = new ByteArrayOutputStream();
            new PcmWavFileWriter(24_000, 64, PcmWavFileWriter.OutOfRangeBehavior.PEAK_NORMALIZE)
                    .writeWav(hotArr, arrWavStream);
            assertArrayEquals(wavBytes, arrWavStream.toByteArray());
        }

        // Resampler: 440 Hz sine wave across 16 kHz -> 24 kHz, 22.05 kHz -> 24 kHz, and 24 kHz -> 16 kHz
        int srcRate = 16_000;
        int dstRate = 24_000;
        int nSrc = srcRate / 10; // 100 ms
        float[] sine16k = new float[nSrc];
        for (int i = 0; i < nSrc; i++) {
            sine16k[i] = (float) Math.sin(2.0 * Math.PI * 440.0 * i / srcRate);
        }
        float[] identity = AudioResampler.resample(sine16k, srcRate, srcRate);
        assertArrayEquals(sine16k, identity, 0.0f);

        float[] up24k = AudioResampler.resample(sine16k, srcRate, dstRate);
        assertEquals(dstRate / 10, up24k.length);
        double maxUpErr = 0.0;
        for (int i = 64; i < up24k.length - 64; i++) {
            double expected = Math.sin(2.0 * Math.PI * 440.0 * i / dstRate);
            maxUpErr = Math.max(maxUpErr, Math.abs(up24k[i] - expected));
        }
        assertTrue(maxUpErr < 1e-2, "Upsampled 440Hz sine max interior error too high: " + maxUpErr);

        float[] down16k = AudioResampler.resample(up24k, dstRate, srcRate);
        assertEquals(nSrc, down16k.length);
        double maxDownErr = 0.0;
        for (int i = 64; i < down16k.length - 64; i++) {
            double expected = Math.sin(2.0 * Math.PI * 440.0 * i / srcRate);
            maxDownErr = Math.max(maxDownErr, Math.abs(down16k[i] - expected));
        }
        assertTrue(maxDownErr < 2e-2, "Downsampled 440Hz sine max interior error too high: " + maxDownErr);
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
        voices.put("af_bella", Nd4j.ones(DataType.FLOAT, 64, 256).mul(0.15f));
        Path cachePath = tempDir.resolve("cache").resolve("synthetic_kokoro.sd");

        try (KokoroTtsModel model = KokoroTtsModel.builder()
                .modelPath(onnxPath)
                .graphCachePath(cachePath)
                .voicePack(KokoroVoicePack.fromMap(voices))
                .phonemizer(Phonemizer.passthrough())
                .defaultVoice("af_heart")
                .maxPhonemesPerChunk(12)
                .interChunkPauseSeconds(0.01f)
                .build()) {
            assertTrue(Files.isRegularFile(cachePath) && Files.size(cachePath) > 0L,
                    "Expected imported SameDiff graph cache file to be saved");

            GeneratedAudioFile out = model.generate(
                    new AudioSynthesisRequest(UUID.randomUUID(), "h\u0259l\u02c8o\u028a", "af_heart*0.5+af_bella*0.5", "en-us",
                            Map.of("speed", 1.1f, "isPhonemes", true)),
                    tempDir);
            assertTrue(Files.isRegularFile(out.getCompletedFile()));
            assertEquals("audio/wav", out.getMediaType());
            assertEquals(24_000, AudioLoader.getSampleRate(out.getCompletedFile().toFile()));
            assertTrue(Files.size(out.getCompletedFile()) > 44L);
            assertTrue(out.getConfigurationEvidence().containsKey("durationSeconds"));
            assertTrue(out.getConfigurationEvidence().containsKey("durationMs"));

            // Multi-chunk streaming should deliver chunks incrementally and match concatenated length
            String multiChunkIpa = "h\u0259l\u02c8o\u028a. h\u0259l\u02c8o\u028a. h\u0259l\u02c8o\u028a.";
            List<AudioChunk> streamed = new ArrayList<>();
            model.synthesizeStreaming(multiChunkIpa, "af_heart", "en-us", 1.0f, true, streamed::add);
            assertTrue(streamed.size() >= 2, "Expected multiple streamed chunks, got " + streamed.size());
            long streamedSamples = 0L;
            for (int i = 0; i < streamed.size(); i++) {
                AudioChunk chunk = streamed.get(i);
                assertEquals(i, chunk.getChunkIndex());
                assertEquals(streamed.size(), chunk.getTotalChunks());
                assertEquals(i == streamed.size() - 1, chunk.isLastChunk());
                assertEquals(24_000, chunk.getSampleRateHz());
                assertEquals(chunk.getSampleCount() * 2, chunk.toPcm16Le().length);
                streamedSamples += chunk.getSampleCount();
            }
            try (INDArray full = model.synthesizeWaveform(multiChunkIpa, "af_heart", "en-us", 1.0f, true)) {
                assertEquals(full.length(), streamedSamples);
            }

            // Cooperative cancellation
            AtomicBoolean cancelled = new AtomicBoolean(true);
            assertThrows(IOException.class, () -> model.synthesizeWaveform(
                    multiChunkIpa, "af_heart", "en-us", 1.0f, true, cancelled::get));
            assertThrows(IOException.class, () -> model.synthesizeStreaming(
                    multiChunkIpa, "af_heart", "en-us", 1.0f, true, cancelled::get, c -> { }));

            // Thread safety across concurrent inferChunk calls
            ExecutorService pool = Executors.newFixedThreadPool(4);
            try {
                int[] ids = model.getTokenizer().encodePhonemes("h\u0259l\u02c8o\u028a");
                List<Future<Long>> futures = new ArrayList<>();
                for (int i = 0; i < 8; i++) {
                    final float spd = 0.9f + (i % 3) * 0.1f;
                    futures.add(pool.submit(() -> {
                        try (INDArray w = model.inferChunk(ids, "af_heart*0.5+af_bella*0.5", spd)) {
                            assertFalse(w.isNaN().any());
                            return w.length();
                        }
                    }));
                }
                for (Future<Long> f : futures) {
                    assertTrue(f.get() > 0L);
                }
            } finally {
                pool.shutdownNow();
            }
        }

        // Reload from cached .sd graph and verify inference works identically
        try (KokoroTtsModel cachedModel = KokoroTtsModel.builder()
                .modelPath(onnxPath)
                .graphCachePath(cachePath)
                .voicePack(KokoroVoicePack.fromMap(voices))
                .phonemizer(Phonemizer.passthrough())
                .defaultVoice("af_heart")
                .build()) {
            try (INDArray w = cachedModel.synthesizeWaveform("h\u0259l\u02c8o\u028a", "af_heart", "en-us", 1.0f, true)) {
                assertTrue(w.length() > 0L);
                assertFalse(w.isNaN().any());
            }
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

    static Stream<Arguments> realKokoro82MVariants() throws IOException {
        String rootProp = System.getProperty("kokoro.variants.dir");
        if (rootProp == null || rootProp.isBlank()) {
            return Stream.of(Arguments.of("SKIPPED_NO_KOKORO_DIR", null, null, null));
        }
        Path root = Path.of(rootProp);
        if (!Files.isDirectory(root)) {
            return Stream.of(Arguments.of("SKIPPED_MISSING_DIR", null, null, null));
        }
        List<Arguments> args = new ArrayList<>();
        Path ocDir = root.resolve("onnx-community");
        Path ocVoice = ocDir.resolve("voices").resolve("af_heart.bin");
        Path ocTok = ocDir.resolve("tokenizer.json");
        if (Files.isDirectory(ocDir) && Files.isRegularFile(ocVoice)) {
            try (Stream<Path> s = Files.list(ocDir)) {
                // Skip upstream-broken model_q8f16.onnx (casts 155 INT32 ConvInteger/MatMulInteger outputs directly
                // to FLOAT16, overflowing 65504 -> NaN/zero-shape crash even in ONNX Runtime).
                s.filter(p -> Files.isRegularFile(p)
                                && p.getFileName().toString().endsWith(".onnx")
                                && !p.getFileName().toString().equals("model_q8f16.onnx"))
                        .sorted(Comparator.comparing(p -> p.getFileName().toString()))
                        .forEach(p -> args.add(Arguments.of("onnx-community/" + p.getFileName(), p, ocVoice, ocTok)));
            }
        }
        Path twDir = root.resolve("thewh1teagle");
        Path twVoices = twDir.resolve("voices-v1.0.bin");
        if (Files.isDirectory(twDir) && Files.isRegularFile(twVoices)) {
            try (Stream<Path> s = Files.list(twDir)) {
                s.filter(p -> Files.isRegularFile(p) && p.getFileName().toString().endsWith(".onnx"))
                        .sorted(Comparator.comparing(p -> p.getFileName().toString()))
                        .forEach(p -> args.add(Arguments.of("thewh1teagle/" + p.getFileName(), p, twVoices, null)));
            }
        }
        if (args.isEmpty()) {
            return Stream.of(Arguments.of("SKIPPED_EMPTY_DIR", null, null, null));
        }
        return args.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("realKokoro82MVariants")
    void testRealKokoro82MVariantImportAndRun(String variantName, Path modelFile, Path voiceFile, Path tokFile)
            throws Exception {
        Assumptions.assumeTrue(modelFile != null,
                "Set -Dkokoro.variants.dir=<root containing onnx-community/ and/or thewh1teagle/> to run all Kokoro variants");

        String shortIpa = "h\u0259l\u02c8o\u028a w\u025c\u02d0ld.";
        String longIpa = "h\u0259l\u02c8o\u028a, \u00f0\u026as \u026az k\u0259k\u02c8\u0254\u0279o\u028a!";

        KokoroTokenizer tokenizer = (tokFile != null && Files.isRegularFile(tokFile))
                ? KokoroTokenizer.fromJsonFile(tokFile)
                : KokoroTokenizer.defaultV1();
        int[] shortIds = tokenizer.encodePhonemes(shortIpa);
        int[] longIds = tokenizer.encodePhonemes(longIpa);

        long t0 = System.nanoTime();
        try (KokoroTtsModel kokoro = KokoroTtsModel.builder()
                .modelPath(modelFile)
                .voicesPath(voiceFile)
                .tokenizer(tokenizer)
                .phonemizer(KokoroPhonemizer.passthrough())
                .defaultVoice("af_heart")
                .build()) {
            long importMs = (System.nanoTime() - t0) / 1_000_000L;
            long t1 = System.nanoTime();
            try (INDArray wShort = kokoro.inferChunk(shortIds, "af_heart", 1.0f)) {
                long inferShortMs = (System.nanoTime() - t1) / 1_000_000L;
                assertTrue(wShort.length() > 1000L,
                        variantName + ": expected > 1000 samples, got " + wShort.length());
                assertFalse(wShort.isNaN().any(), variantName + ": NaN in short waveform");
                double rms = Math.sqrt(wShort.mul(wShort).meanNumber().doubleValue());
                assertTrue(Double.isFinite(rms) && rms > 1e-3,
                        variantName + ": expected audible finite audio, rms=" + rms);

                long t2 = System.nanoTime();
                try (INDArray wLong = kokoro.inferChunk(longIds, "af_heart", 1.0f)) {
                    long inferLongMs = (System.nanoTime() - t2) / 1_000_000L;
                    assertTrue(wLong.length() > wShort.length(),
                            variantName + ": longer utterance (" + wLong.length()
                                    + ") should exceed shorter (" + wShort.length() + ")");
                    assertFalse(wLong.isNaN().any(), variantName + ": NaN in long waveform");
                    System.out.printf("KOKORO PASS %-32s | import=%dms | short=%d (%dms) | long=%d (%dms) | rms=%.4f%n",
                            variantName, importMs, wShort.length(), inferShortMs, wLong.length(), inferLongMs, rms);
                }
            }
        }
    }

    @Test
    void testRealKokoro82MInt8GraphOptimizerAttentionFusion() throws Exception {
        String rootProp = System.getProperty("kokoro.variants.dir");
        Assumptions.assumeTrue(rootProp != null && !rootProp.isBlank(),
                "Set -Dkokoro.variants.dir=<root containing thewh1teagle/kokoro-v1.0.int8.onnx>");
        Path twDir = Path.of(rootProp).resolve("thewh1teagle");
        Path modelFile = twDir.resolve("kokoro-v1.0.int8.onnx");
        Path voiceFile = twDir.resolve("voices-v1.0.bin");
        Assumptions.assumeTrue(Files.isRegularFile(modelFile) && Files.isRegularFile(voiceFile),
                "Missing kokoro-v1.0.int8.onnx or voices-v1.0.bin in " + twDir);

        KokoroTokenizer tokenizer = KokoroTokenizer.defaultV1();
        int[] shortIds = tokenizer.encodePhonemes("h\u0259l\u02c8o\u028a w\u025c\u02d0ld.");
        int[] longIds = tokenizer.encodePhonemes(
                "h\u0259l\u02c8o\u028a, \u00f0\u026as \u026az k\u0259k\u02c8\u0254\u0279o\u028a \u0279\u028cn\u026a\u014b \u0254n s\u026a\u026am d\u026af!");

        SameDiff unoptimized = SameDiffGraphCache.loadOrImport(modelFile, null);
        List<String> outputs = new ArrayList<>(unoptimized.outputs());
        List<OptimizerSet> attnOnly = List.of(new AttentionFusionOptimizations());
        SameDiff attnFused = GraphOptimizer.optimize(unoptimized, outputs, attnOnly);
        SameDiff fullOptimized = GraphOptimizer.optimize(unoptimized, outputs);

        long attnOnlyCount = attnFused.getOps().values().stream()
                .filter(op -> op.getOp() instanceof DotProductAttentionV2)
                .count();
        long fullFusedCount = fullOptimized.getOps().values().stream()
                .filter(op -> op.getOp() instanceof DotProductAttentionV2)
                .count();
        assertTrue(attnOnlyCount >= 12L,
                "Expected AttentionFusionOptimizations to fuse all 12 Kokoro ALBERT attention layers, got " + attnOnlyCount);
        assertTrue(fullFusedCount >= 12L,
                "Expected default GraphOptimizer.optimize() to fuse all 12 Kokoro ALBERT attention layers, got " + fullFusedCount);

        // Compare exact ALBERT encoder intermediate tensors between unoptimized and attnFused
        // (eliminates vocoder SineGen noise and duration round() boundary discretization)
        String layer0Var = "/encoder/bert/encoder/albert_layer_groups.0/albert_layers.0/attention/Add_1_output_0";
        String bertOutVar = "/encoder/bert_encoder/Add_output_0";
        long[] wrappedLong = tokenizer.wrapWithPadTokens(longIds);
        try (KokoroVoicePack vp = KokoroVoicePack.load(voiceFile);
             INDArray inputIds = Nd4j.createFromArray(wrappedLong).reshape(1, wrappedLong.length);
             INDArray style = vp.styleFor("af_heart", longIds.length);
             INDArray speed = Nd4j.createFromArray(new float[]{1.0f})) {
            String tokensInputName = unoptimized.hasVariable("tokens") ? "tokens" : "input_ids";
            Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put(tokensInputName, inputIds);
            feed.put("style", style);
            feed.put("speed", speed);
            Map<String, INDArray> baseEnc = unoptimized.output(feed, layer0Var, bertOutVar);
            Map<String, INDArray> fusedEnc = attnFused.output(feed, layer0Var, bertOutVar);
            try {
                for (String probe : List.of(layer0Var, bertOutVar)) {
                    INDArray a = baseEnc.get(probe);
                    INDArray b = fusedEnc.get(probe);
                    assertArrayEquals(a.shape(), b.shape(), "Shape mismatch on " + probe);
                    double[] va = a.castTo(DataType.DOUBLE).toDoubleVector();
                    double[] vb = b.castTo(DataType.DOUBLE).toDoubleVector();
                    double maxAbs = 0.0;
                    double maeSum = 0.0;
                    for (int i = 0; i < va.length; i++) {
                        double d = Math.abs(va[i] - vb[i]);
                        maeSum += d;
                        if (d > maxAbs) maxAbs = d;
                    }
                    double mae = maeSum / va.length;
                    double encCorr = pearsonCorrelation(va, vb);
                    System.out.printf("KOKORO ALBERT PROBE %s | shape=%s | maxAbs=%.6e | mae=%.6e | corr=%.6f%n",
                            probe, Arrays.toString(a.shape()), maxAbs, mae, encCorr);
                    // Layer 0 directly validates fused DotProductAttentionV2 parity (mae ~5e-5, corr > 0.99999);
                    // across 12 recurrent INT8 DynamicQuantizeLinear ALBERT layers, single-LSB rounding flips
                    // compound modestly while preserving strong end-to-end correlation (> 0.98).
                    if (probe.equals(layer0Var)) {
                        assertTrue(mae < 1e-3 && encCorr > 0.99999,
                                "ALBERT layer 0 mismatch: maxAbs=" + maxAbs + ", mae=" + mae + ", corr=" + encCorr);
                    } else {
                        assertTrue(encCorr > 0.98,
                                "ALBERT 12-layer encoder mismatch on " + probe + ": maxAbs=" + maxAbs + ", mae=" + mae + ", corr=" + encCorr);
                    }
                }
            } finally {
                baseEnc.values().forEach(INDArray::close);
                fusedEnc.values().forEach(INDArray::close);
            }
        }

        // Also inspect the first fused DotProductAttentionV2 op for diagnostic visibility
        attnFused.getOps().values().stream()
                .filter(op -> op.getOp() instanceof DotProductAttentionV2)
                .findFirst()
                .ifPresent(op -> {
                    DynamicCustomOp dco = (DynamicCustomOp) op.getOp();
                    System.out.printf("KOKORO FUSED OP %s | inputs=%s | tArgs=%s%n",
                            op.getName(), op.getInputsToOp(), Arrays.toString(dco.tArgs()));
                });

        try (KokoroTtsModel baseline = KokoroTtsModel.builder()
                .graph(unoptimized)
                .voicesPath(voiceFile)
                .tokenizer(tokenizer)
                .phonemizer(KokoroPhonemizer.passthrough())
                .defaultVoice("af_heart")
                .build();
             KokoroTtsModel attnModel = KokoroTtsModel.builder()
                     .graph(attnFused)
                     .voicesPath(voiceFile)
                     .tokenizer(tokenizer)
                     .phonemizer(KokoroPhonemizer.passthrough())
                     .defaultVoice("af_heart")
                     .build();
             KokoroTtsModel fullModel = KokoroTtsModel.builder()
                     .graph(fullOptimized)
                     .voicesPath(voiceFile)
                     .tokenizer(tokenizer)
                     .phonemizer(KokoroPhonemizer.passthrough())
                     .defaultVoice("af_heart")
                     .build();
             INDArray baseWave = baseline.inferChunk(longIds, "af_heart", 1.0f);
             INDArray attnWave = attnModel.inferChunk(longIds, "af_heart", 1.0f);
             INDArray fullWave = fullModel.inferChunk(longIds, "af_heart", 1.0f);
             INDArray fullShort = fullModel.inferChunk(shortIds, "af_heart", 1.0f)) {

            assertFalse(attnWave.isNaN().any(), "Attention-fused Kokoro waveform contains NaN");
            double attnLengthRatio = (double) attnWave.length() / (double) baseWave.length();
            assertTrue(attnLengthRatio >= 0.95 && attnLengthRatio <= 1.05,
                    "Attention-fused Kokoro waveform length drifted too far: base=" + baseWave.length()
                            + ", attn=" + attnWave.length());

            // Full default GraphOptimizer.optimize() (.sdz path, including FP16 weight quantization)
            assertFalse(fullWave.isNaN().any(), "Full-optimized Kokoro long waveform contains NaN");
            assertFalse(fullShort.isNaN().any(), "Full-optimized Kokoro short waveform contains NaN");
            double lengthRatio = (double) fullWave.length() / (double) baseWave.length();
            assertTrue(lengthRatio >= 0.95 && lengthRatio <= 1.05,
                    "Full-optimized Kokoro waveform length drifted too far: base=" + baseWave.length()
                            + ", full=" + fullWave.length());
            double rms = Math.sqrt(fullWave.mul(fullWave).meanNumber().doubleValue());
            assertTrue(Double.isFinite(rms) && rms > 1e-3,
                    "Expected audible finite optimized audio, rms=" + rms);
            System.out.printf("KOKORO OPTIMIZED PASS | attnOnly=%d full=%d | baseLen=%d attnLen=%d | fullLen=%d (rms=%.4f)%n",
                    attnOnlyCount, fullFusedCount, baseWave.length(), attnWave.length(), fullWave.length(), rms);
        }
    }

    @Test
    void testRealKokoro82MOnnxCommunityQuantizedGraphOptimizerAttentionFusion() throws Exception {
        String rootProp = System.getProperty("kokoro.variants.dir");
        Assumptions.assumeTrue(rootProp != null && !rootProp.isBlank(),
                "Set -Dkokoro.variants.dir=<root containing onnx-community/model_quantized.onnx>");
        Path ocDir = Path.of(rootProp).resolve("onnx-community");
        Path modelFile = ocDir.resolve("model_quantized.onnx");
        Path voiceFile = ocDir.resolve("voices").resolve("af_heart.bin");
        Path tokFile = ocDir.resolve("tokenizer.json");
        Assumptions.assumeTrue(Files.isRegularFile(modelFile) && Files.isRegularFile(voiceFile),
                "Missing onnx-community/model_quantized.onnx or voices/af_heart.bin in " + ocDir);

        KokoroTokenizer tokenizer = Files.isRegularFile(tokFile)
                ? KokoroTokenizer.fromJsonFile(tokFile)
                : KokoroTokenizer.defaultV1();
        int[] shortIds = tokenizer.encodePhonemes("h\u0259l\u02c8o\u028a w\u025c\u02d0ld.");
        int[] longIds = tokenizer.encodePhonemes(
                "h\u0259l\u02c8o\u028a, \u00f0\u026as \u026az k\u0259k\u02c8\u0254\u0279o\u028a \u0279\u028cn\u026a\u014b \u0254n s\u026a\u026am d\u026af!");

        SameDiff unoptimized = SameDiffGraphCache.loadOrImport(modelFile, null);
        SameDiff fullOptimized = GraphOptimizer.optimize(unoptimized, new ArrayList<>(unoptimized.outputs()));
        unoptimized.close();
        long fullFusedCount = fullOptimized.getOps().values().stream()
                .filter(op -> op.getOp() instanceof DotProductAttentionV2)
                .count();
        assertTrue(fullFusedCount > 0, "Expected fused DotProductAttentionV2 ops in onnx-community/model_quantized.onnx");

        try (KokoroTtsModel model = KokoroTtsModel.builder()
                .graph(fullOptimized)
                .voicesPath(voiceFile)
                .tokenizer(tokenizer)
                .phonemizer(KokoroPhonemizer.passthrough())
                .defaultVoice("af_heart")
                .build();
             INDArray wShort = model.inferChunk(shortIds, "af_heart", 1.0f);
             INDArray wLong = model.inferChunk(longIds, "af_heart", 1.0f)) {
            assertFalse(wShort.isNaN().any(), "onnx-community/model_quantized optimized short waveform contains NaN");
            assertFalse(wLong.isNaN().any(), "onnx-community/model_quantized optimized long waveform contains NaN");
            assertTrue(wLong.length() > wShort.length(),
                    "Expected longer input (" + wLong.length() + ") > shorter (" + wShort.length() + ")");
            double rms = Math.sqrt(wLong.mul(wLong).meanNumber().doubleValue());
            assertTrue(Double.isFinite(rms) && rms > 1e-3,
                    "Expected audible finite optimized audio, rms=" + rms);
            String vmHwm = readProcVmHwm();
            System.out.printf("KOKORO ONNX-COMMUNITY QUANTIZED OPTIMIZED PASS | fused=%d | shortLen=%d | longLen=%d | rms=%.4f | %s%n",
                    fullFusedCount, wShort.length(), wLong.length(), rms, vmHwm);
        }
    }

    private static String readProcVmHwm() {
        try {
            for (String line : Files.readAllLines(Path.of("/proc/self/status"))) {
                if (line.startsWith("VmHWM:") || line.startsWith("VmRSS:")) {
                    return line.trim();
                }
            }
        } catch (IOException ignored) {
        }
        return "VmHWM=unknown";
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
