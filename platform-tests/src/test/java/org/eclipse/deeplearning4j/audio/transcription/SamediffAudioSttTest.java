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

package org.eclipse.deeplearning4j.audio.transcription;

import onnx.Onnx;
import org.eclipse.deeplearning4j.audio.ctc.ConformerCtcModel;
import org.eclipse.deeplearning4j.audio.decoding.CtcDecoder;
import org.eclipse.deeplearning4j.audio.decoding.TdtDecoder;
import org.eclipse.deeplearning4j.audio.feature.NeMoMelSpectrogram;
import org.eclipse.deeplearning4j.audio.parakeet.ParakeetTdtModel;
import org.eclipse.deeplearning4j.audio.synthesis.PcmWavFileWriter;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit & ONNX integration tests for {@code samediff-audio} STT abstractions:
 * {@link NeMoMelSpectrogram}, {@link AudioChunker}, {@link CtcDecoder},
 * {@link TdtDecoder}, {@link ConformerCtcModel}, and {@link ParakeetTdtModel}.
 */
public class SamediffAudioSttTest {

    @Test
    public void testNeMoMelSpectrogramParakeetV2AndV3() {
        int sr = 16000;
        float[] audio = new float[sr * 2]; // 2 seconds
        for (int i = 0; i < audio.length; i++) {
            audio[i] = (float) (0.5 * Math.sin(2.0 * Math.PI * 440.0 * i / sr)
                    + 0.25 * Math.sin(2.0 * Math.PI * 1200.0 * i / sr));
        }

        NeMoMelSpectrogram v2 = NeMoMelSpectrogram.parakeetV2();
        try (INDArray featV2 = v2.extractFeatures(audio)) {
            assertArrayEquals(new long[]{1, 80, featV2.size(2)}, featV2.shape());
            assertTrue(featV2.size(2) >= 195 && featV2.size(2) <= 205,
                    "Expected ~201 frames for 2s @ 10ms hop, got " + featV2.size(2));
            float[] vals = featV2.data().asFloat();
            for (float v : vals) {
                assertTrue(Float.isFinite(v), "Feature value must be finite");
            }
            // Per-feature normalization: mean across time should be ~0
            double bin0Mean = 0.0;
            int T = (int) featV2.size(2);
            for (int t = 0; t < T; t++) bin0Mean += vals[t];
            bin0Mean /= T;
            assertEquals(0.0, bin0Mean, 1e-3, "Per-feature normalized bin mean should be ~0");
        }

        NeMoMelSpectrogram v3 = NeMoMelSpectrogram.parakeetV3();
        try (INDArray featV3 = v3.extractFeatures(audio)) {
            assertEquals(128, featV3.size(1), "Parakeet v3 expects 128 mel bins");
            assertTrue(featV3.size(2) >= 195 && featV3.size(2) <= 205);
        }
    }

    @Test
    public void testAudioChunkerSplitsLongAudioAtSilenceAndMergesOverlap() {
        int sr = 16000;
        int totalSec = 70;
        float[] samples = new float[sr * totalSec];
        for (int i = 0; i < samples.length; i++) {
            double t = (double) i / sr;
            // Deliberate silence bands around 28.5s and 56.5s
            boolean silent = (t >= 28.0 && t <= 29.0) || (t >= 56.0 && t <= 57.0);
            samples[i] = silent ? 0.0f : (float) (0.3 * Math.sin(2.0 * Math.PI * 300.0 * t));
        }

        List<AudioChunker.AudioChunkWindow> windows = AudioChunker.split(samples, sr, 30.0, 2.0);
        assertEquals(3, windows.size(), "70s audio with 30s chunks should produce 3 windows");
        assertEquals(0.0, windows.get(0).getOffsetSeconds(), 1e-6);
        assertTrue(windows.get(0).getDurationSeconds() >= 27.5 && windows.get(0).getDurationSeconds() <= 29.5,
                "First cut should snap into the 28-29s silence band, got " + windows.get(0).getDurationSeconds());
        assertTrue(windows.get(1).getOffsetSeconds() < windows.get(0).getDurationSeconds(),
                "Second window should overlap with first");

        String merged = AudioChunker.mergeOverlappingText(
                "the quick brown fox jumps over",
                "fox jumps over the lazy dog");
        assertEquals("the quick brown fox jumps over the lazy dog", merged);

        String disjoint = AudioChunker.mergeOverlappingText("hello world", "good morning");
        assertEquals("hello world good morning", disjoint);
    }

    @Test
    public void testCtcDecoderGreedyBeamAndVocabLoading(@TempDir Path tempDir) throws Exception {
        // Test sherpa-onnx "<tok> <id>" vocab format
        Path tokensFile = tempDir.resolve("tokens.txt");
        Files.writeString(tokensFile,
                "<blk> 0\n"
                        + "\u2581hello 1\n"
                        + "\u2581world 2\n"
                        + "! 3\n",
                StandardCharsets.UTF_8);
        String[] loaded = CtcDecoder.loadVocabulary(tokensFile);
        assertEquals(4, loaded.length);
        assertEquals(0, CtcDecoder.detectBlankId(loaded));

        CtcDecoder decoder = new CtcDecoder(loaded, 0);
        // Frames: [hello, hello, blank, world, world, !, blank]
        float[][] logits = new float[][]{
                {-5f, 8f, -5f, -5f},
                {-5f, 7f, -5f, -5f},
                {9f, -5f, -5f, -5f},
                {-5f, -5f, 8f, -5f},
                {-5f, -5f, 6f, -5f},
                {-5f, -5f, -5f, 9f},
                {8f, -5f, -5f, -5f}
        };

        TranscriptionResult greedy = decoder.decodeGreedy(logits, 0.08, 1.0);
        assertEquals("hello world!", greedy.getText());
        assertEquals(1, greedy.getSegments().size());
        assertEquals(1.0, greedy.getSegments().get(0).getStartSeconds(), 1e-5);
        assertEquals(1.0 + 6 * 0.08, greedy.getSegments().get(0).getEndSeconds(), 1e-5);

        TranscriptionResult beam = decoder.decodeBeam(logits, 4, 0.08, 0.0);
        assertEquals("hello world!", beam.getText());

        // Test Wav2Vec2 '|' word separator + JSON vocab loading
        Path vocabJson = tempDir.resolve("vocab.json");
        Files.writeString(vocabJson, "{\"<pad>\": 0, \"h\": 1, \"i\": 2, \"|\": 3}", StandardCharsets.UTF_8);
        String[] w2vVocab = CtcDecoder.loadVocabulary(vocabJson);
        CtcDecoder w2vDecoder = new CtcDecoder(w2vVocab, CtcDecoder.detectBlankId(w2vVocab));
        float[][] w2vLogits = new float[][]{
                {-5f, 9f, -5f, -5f},
                {-5f, -5f, 9f, -5f},
                {-5f, -5f, -5f, 9f},
                {-5f, 9f, -5f, -5f},
                {-5f, -5f, 9f, -5f}
        };
        assertEquals("hi hi", w2vDecoder.decodeGreedy(w2vLogits, 0.02, 0.0).getText());
    }

    @Test
    public void testTdtDecoderDurationsAndRnntFallback() throws Exception {
        String[] vocab = new String[]{"\u2581hi", "\u2581there", "<blk>"};
        int blankId = 2;

        // TDT with durations [0, 1, 2, 3, 4]
        TdtDecoder tdt = new TdtDecoder(vocab, blankId, TdtDecoder.DEFAULT_PARAKEET_TDT_DURATIONS, 5);
        List<Integer> visitedFrames = new ArrayList<>();
        TranscriptionResult res = tdt.decode(6, 0, (frameIdx, lastToken, state) -> {
            visitedFrames.add(frameIdx);
            if (frameIdx == 0) {
                // Emit "hi" with duration=2 -> jumps straight to frame 2!
                return new TdtDecoder.StepOutput<>(
                        new float[]{10f, -5f, -5f},
                        new float[]{-5f, -5f, 10f, -5f, -5f},
                        state + 1);
            } else if (frameIdx == 2) {
                // Emit blank with duration=0 -> must STILL advance to frame 3 (no infinite loop!)
                return new TdtDecoder.StepOutput<>(
                        new float[]{-5f, -5f, 10f},
                        new float[]{10f, -5f, -5f, -5f, -5f},
                        state);
            } else if (frameIdx == 3) {
                // Emit "there" with duration=3 -> jumps to frame 6 (end)!
                return new TdtDecoder.StepOutput<>(
                        new float[]{-5f, 10f, -5f},
                        new float[]{-5f, -5f, -5f, 10f, -5f},
                        state + 1);
            }
            return new TdtDecoder.StepOutput<>(new float[]{-5f, -5f, 10f}, new float[]{-5f, 10f, -5f, -5f, -5f}, state);
        }, 0.08, 0.0);

        assertEquals("hi there", res.getText());
        assertEquals(List.of(0, 2, 3), visitedFrames, "TDT should jump frames according to predicted durations");
        assertEquals(1, res.getSegments().size());
        assertEquals(0.0, res.getSegments().get(0).getStartSeconds(), 1e-6);
        assertEquals(6 * 0.08, res.getSegments().get(0).getEndSeconds(), 1e-6);

        // Plain RNN-T fallback (empty durations): emits multiple tokens on same frame before blank advances
        TdtDecoder rnnt = new TdtDecoder(vocab, blankId, new int[0], 5);
        TranscriptionResult rnntRes = rnnt.decode(2, 0, (frameIdx, lastToken, state) -> {
            if (frameIdx == 0 && state == 0) {
                return new TdtDecoder.StepOutput<>(new float[]{10f, -5f, -5f}, null, 1);
            }
            if (frameIdx == 0 && state == 1) {
                return new TdtDecoder.StepOutput<>(new float[]{-5f, 10f, -5f}, null, 2);
            }
            return new TdtDecoder.StepOutput<>(new float[]{-5f, -5f, 10f}, null, state);
        }, 0.08, 0.0);
        assertEquals("hi there", rnntRes.getText());
    }

    @Test
    public void testSyntheticOnnxConformerCtcEndToEnd(@TempDir Path tempDir) throws Exception {
        // Build a minimal ONNX CTC graph: input_values [1, N] -> Constant logits [1, 3, 4]
        // emitting token 1 ("▁ok"), blank 0, token 2 ("▁go")
        float[] constantLogits = new float[]{
                -5f, 10f, -5f, -5f,
                10f, -5f, -5f, -5f,
                -5f, -5f, 10f, -5f
        };
        Onnx.TensorProto logitsTensor = Onnx.TensorProto.newBuilder()
                .setName("const_logits")
                .setDataType(Onnx.TensorProto.DataType.FLOAT.getNumber())
                .addDims(1).addDims(3).addDims(4)
                .addAllFloatData(toFloatList(constantLogits))
                .build();

        // Add zero * ReduceMean(input_values) so input_values is consumed by the graph
        Onnx.NodeProto meanNode = Onnx.NodeProto.newBuilder()
                .setOpType("ReduceMean")
                .addInput("input_values")
                .addOutput("mean_val")
                .addAttribute(Onnx.AttributeProto.newBuilder()
                        .setName("keepdims")
                        .setType(Onnx.AttributeProto.AttributeType.INT)
                        .setI(0))
                .build();
        Onnx.TensorProto zeroScalar = Onnx.TensorProto.newBuilder()
                .setName("zero_scalar")
                .setDataType(Onnx.TensorProto.DataType.FLOAT.getNumber())
                .addFloatData(0.0f)
                .build();
        Onnx.NodeProto mulZero = Onnx.NodeProto.newBuilder()
                .setOpType("Mul")
                .addInput("mean_val")
                .addInput("zero_scalar")
                .addOutput("zeroed")
                .build();
        Onnx.NodeProto addLogits = Onnx.NodeProto.newBuilder()
                .setOpType("Add")
                .addInput("const_logits")
                .addInput("zeroed")
                .addOutput("logits")
                .build();

        Onnx.GraphProto graph = Onnx.GraphProto.newBuilder()
                .setName("synthetic_ctc")
                .addInput(tensorValueInfo("input_values", Onnx.TensorProto.DataType.FLOAT, 1, -1))
                .addOutput(tensorValueInfo("logits", Onnx.TensorProto.DataType.FLOAT, 1, 3, 4))
                .addInitializer(logitsTensor)
                .addInitializer(zeroScalar)
                .addNode(meanNode)
                .addNode(mulZero)
                .addNode(addLogits)
                .build();

        Onnx.ModelProto modelProto = Onnx.ModelProto.newBuilder()
                .setIrVersion(8)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setVersion(13))
                .setGraph(graph)
                .build();

        Path modelDir = tempDir.resolve("synthetic-ctc");
        Files.createDirectories(modelDir);
        Files.write(modelDir.resolve("model.onnx"), modelProto.toByteArray());
        Files.writeString(modelDir.resolve("tokens.txt"),
                "<blk> 0\n\u2581ok 1\n\u2581go 2\n! 3\n", StandardCharsets.UTF_8);

        float[] pcm = new float[16000];
        for (int i = 0; i < pcm.length; i++) pcm[i] = (float) (0.2 * Math.sin(2.0 * Math.PI * 220.0 * i / 16000.0));
        Path wavPath;
        try (INDArray pcmArr = org.nd4j.linalg.factory.Nd4j.createFromArray(pcm)) {
            wavPath = new PcmWavFileWriter(16000, 16000 * 10L).write(pcmArr, tempDir, "test.wav");
        }

        assertEquals("conformer-ctc", SpeechTranscriberLoader.detectArchitecture(modelDir));

        try (StreamingSpeechTranscriber ctc = SpeechTranscriberLoader.load(modelDir)) {
            List<TranscriptionSegment> streamed = new ArrayList<>();
            TranscriptionResult result = ctc.transcribeStreaming(
                    TranscriptionRequest.fromFile(wavPath),
                    () -> false,
                    streamed::add);
            assertEquals("ok go", result.getText());
            assertEquals(1, streamed.size());
            assertEquals("ok go", streamed.get(0).getText());
        }
    }

    @Test
    public void testSyntheticOnnxParakeetTdtEndToEnd(@TempDir Path tempDir) throws Exception {
        // Synthetic Parakeet TDT encoder: audio_signal [1, 80, T] -> outputs [1, 4, 2] (2 encoder frames)
        Onnx.TensorProto encZero = Onnx.TensorProto.newBuilder()
                .setName("enc_zero")
                .setDataType(Onnx.TensorProto.DataType.FLOAT.getNumber())
                .addFloatData(0.0f)
                .build();
        Onnx.TensorProto encConst = Onnx.TensorProto.newBuilder()
                .setName("enc_const")
                .setDataType(Onnx.TensorProto.DataType.FLOAT.getNumber())
                .addDims(1).addDims(4).addDims(2)
                .addAllFloatData(toFloatList(new float[]{1f, 0f, 0f, 1f, 0f, 0f, 0f, 0f}))
                .build();
        Onnx.GraphProto encGraph = Onnx.GraphProto.newBuilder()
                .setName("synthetic_parakeet_enc")
                .addInput(tensorValueInfo("audio_signal", Onnx.TensorProto.DataType.FLOAT, 1, 80, -1))
                .addOutput(tensorValueInfo("outputs", Onnx.TensorProto.DataType.FLOAT, 1, 4, 2))
                .addInitializer(encZero)
                .addInitializer(encConst)
                .addNode(Onnx.NodeProto.newBuilder().setOpType("ReduceMean")
                        .addInput("audio_signal").addOutput("m")
                        .addAttribute(Onnx.AttributeProto.newBuilder().setName("keepdims")
                                .setType(Onnx.AttributeProto.AttributeType.INT).setI(0)))
                .addNode(Onnx.NodeProto.newBuilder().setOpType("Mul").addInput("m").addInput("enc_zero").addOutput("z"))
                .addNode(Onnx.NodeProto.newBuilder().setOpType("Add").addInput("enc_const").addInput("z").addOutput("outputs"))
                .build();

        // Synthetic Parakeet decoder_joint:
        // Takes encoder_outputs [1, 4, 1], targets [1, 1] -> outputs [1, 1, 1, 8] (3 tokens + 5 durations)
        // Always predicts token 0 ("▁yes") with duration index 2 (skip=2 frames -> finishes in 1 step!)
        Onnx.TensorProto decZero = Onnx.TensorProto.newBuilder()
                .setName("dec_zero")
                .setDataType(Onnx.TensorProto.DataType.FLOAT.getNumber())
                .addFloatData(0.0f)
                .build();
        Onnx.TensorProto decConst = Onnx.TensorProto.newBuilder()
                .setName("dec_const")
                .setDataType(Onnx.TensorProto.DataType.FLOAT.getNumber())
                .addDims(1).addDims(1).addDims(1).addDims(8)
                .addAllFloatData(toFloatList(new float[]{
                        10f, -5f, -5f,               // tokens: 0="▁yes", 1="▁no", 2="<blk>"
                        -5f, -5f, 10f, -5f, -5f      // durations: [0, 1, 2, 3, 4] -> pick 2
                }))
                .build();
        Onnx.GraphProto decGraph = Onnx.GraphProto.newBuilder()
                .setName("synthetic_parakeet_dec")
                .addInput(tensorValueInfo("encoder_outputs", Onnx.TensorProto.DataType.FLOAT, 1, 4, 1))
                .addInput(tensorValueInfo("targets", Onnx.TensorProto.DataType.INT32, 1, 1))
                .addOutput(tensorValueInfo("outputs", Onnx.TensorProto.DataType.FLOAT, 1, 1, 1, 8))
                .addInitializer(decZero)
                .addInitializer(decConst)
                .addNode(Onnx.NodeProto.newBuilder().setOpType("ReduceMean")
                        .addInput("encoder_outputs").addOutput("em")
                        .addAttribute(Onnx.AttributeProto.newBuilder().setName("keepdims")
                                .setType(Onnx.AttributeProto.AttributeType.INT).setI(0)))
                .addNode(Onnx.NodeProto.newBuilder().setOpType("Mul").addInput("em").addInput("dec_zero").addOutput("ez"))
                .addNode(Onnx.NodeProto.newBuilder().setOpType("Add").addInput("dec_const").addInput("ez").addOutput("outputs"))
                .build();

        Path modelDir = tempDir.resolve("parakeet-tdt-synthetic");
        Files.createDirectories(modelDir);
        Files.write(modelDir.resolve("encoder-model.onnx"),
                Onnx.ModelProto.newBuilder().setIrVersion(8)
                        .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setVersion(13))
                        .setGraph(encGraph).build().toByteArray());
        Files.write(modelDir.resolve("decoder_joint-model.onnx"),
                Onnx.ModelProto.newBuilder().setIrVersion(8)
                        .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setVersion(13))
                        .setGraph(decGraph).build().toByteArray());
        Files.writeString(modelDir.resolve("vocab.txt"),
                "\u2581yes\n\u2581no\n<blk>\n", StandardCharsets.UTF_8);

        float[] pcm = new float[8000];
        for (int i = 0; i < pcm.length; i++) pcm[i] = (float) (0.25 * Math.sin(2.0 * Math.PI * 330.0 * i / 16000.0));

        assertEquals("parakeet-tdt", SpeechTranscriberLoader.detectArchitecture(modelDir));

        try (StreamingSpeechTranscriber parakeet = SpeechTranscriberLoader.load(modelDir)) {
            TranscriptionResult result = parakeet.transcribe(pcm, 16000);
            assertEquals("yes", result.getText());
            assertEquals("parakeet-tdt", result.getMetadata().get("architecture"));
            assertEquals(80, result.getMetadata().get("nMels"));
        }
    }

    private static Onnx.ValueInfoProto tensorValueInfo(String name, Onnx.TensorProto.DataType dtype, long... dims) {
        Onnx.TensorShapeProto.Builder shape = Onnx.TensorShapeProto.newBuilder();
        for (long d : dims) {
            if (d > 0) {
                shape.addDim(Onnx.TensorShapeProto.Dimension.newBuilder().setDimValue(d));
            } else {
                shape.addDim(Onnx.TensorShapeProto.Dimension.newBuilder().setDimParam("dyn"));
            }
        }
        return Onnx.ValueInfoProto.newBuilder()
                .setName(name)
                .setType(Onnx.TypeProto.newBuilder()
                        .setTensorType(Onnx.TypeProto.Tensor.newBuilder()
                                .setElemType(dtype.getNumber())
                                .setShape(shape)))
                .build();
    }

    private static List<Float> toFloatList(float[] arr) {
        List<Float> list = new ArrayList<>(arr.length);
        for (float v : arr) list.add(v);
        return list;
    }
}
