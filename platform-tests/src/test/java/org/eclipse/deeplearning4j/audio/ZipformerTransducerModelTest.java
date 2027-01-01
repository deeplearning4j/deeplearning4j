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

package org.eclipse.deeplearning4j.audio;

import org.eclipse.deeplearning4j.audio.decoding.RnntDecoder;
import org.eclipse.deeplearning4j.audio.transcription.SpeechTranscriberLoader;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionRequest;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionResult;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionSegment;
import org.eclipse.deeplearning4j.audio.zipformer.ZipformerTransducerModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.format.GGMLDataType;
import org.nd4j.ggml.format.GGUFWriter;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end verification of {@link ZipformerTransducerModel}, stateless {@link RnntDecoder}
 * (greedy + k2/sherpa-onnx modified beam search), {@link SpeechTranscriberLoader} auto-detection
 * ({@code sherpa-onnx}, {@code BananaPeelLabs/peel-listen-1}, {@code TelegramMessenger/TinyASR},
 * and {@code amx-community/TinyASR-GGUF}).
 */
public class ZipformerTransducerModelTest {

    @Test
    public void testRnntDecoderGreedyCachesPredictorAndDecodesTimestamps() throws Exception {
        String[] vocab = new String[]{"<blk>", "\u2581hello", "\u2581world"};
        RnntDecoder decoder = new RnntDecoder(vocab, 0, 2, 10);

        AtomicInteger predictorCalls = new AtomicInteger();
        // Frame 0 -> emit token 1, then blank; Frame 1 -> blank; Frame 2 -> emit token 2, then blank
        TranscriptionResult res = decoder.decodeGreedy(
                3,
                ctx -> {
                    predictorCalls.incrementAndGet();
                    return Arrays.copyOf(ctx, ctx.length);
                },
                (frameIdx, ctx) -> {
                    if (frameIdx == 0 && ctx[1] == 0) {
                        return new float[]{0.0f, 5.0f, 0.0f};
                    }
                    if (frameIdx == 2 && ctx[1] == 1) {
                        return new float[]{0.0f, 0.0f, 5.0f};
                    }
                    return new float[]{5.0f, 0.0f, 0.0f};
                },
                0.04,
                1.0
        );

        assertEquals("hello world", res.getText());
        // Initial context [0,0] + after emitting 1 ([0,1]) + after emitting 2 ([1,2]) = 3 predictor calls total
        assertEquals(3, predictorCalls.get(), "Stateless predictor must be cached across blank frames");
        assertEquals(1, res.getSegments().size());
        TranscriptionSegment seg = res.getSegments().get(0);
        assertEquals(1.0, seg.getStartSeconds(), 1e-6);
        assertEquals(1.12, seg.getEndSeconds(), 1e-6);
        assertArrayEquals(new int[]{1, 2}, seg.getTokens());
    }

    @Test
    public void testRnntDecoderModifiedBeamSearchBeatsGreedy() throws Exception {
        // Vocab: 0=<blk>, 1=cat, 2=bat
        // Frame 0: token 1 slightly beats token 2 (2.1 vs 2.0)
        // Frame 1: given ctx ending in 1 -> low blank/strong penalty; given ctx ending in 2 -> strong blank (10.0)
        // Modified beam search (width=4) should pick "bat" over greedy's "cat".
        String[] vocab = new String[]{"<blk>", "\u2581cat", "\u2581bat"};
        RnntDecoder decoder = new RnntDecoder(vocab, 0, 2, 10);

        RnntDecoder.DecoderPredictor<Integer> pred = ctx -> ctx[ctx.length - 1];
        RnntDecoder.JoinerScorer<Integer> joiner = (frameIdx, lastTok) -> {
            if (frameIdx == 0) {
                if (lastTok == 0) {
                    return new float[]{-5.0f, 2.1f, 2.0f};
                }
                // After emitting a token on frame 0, emit blank to advance to frame 1
                return new float[]{8.0f, -5.0f, -5.0f};
            }
            if (lastTok == 1) {
                // Force high entropy / weak match on frame 1 so path [1] loses log-prob vs path [2]
                return new float[]{0.0f, 0.0f, 0.0f};
            }
            // Path [2] strongly prefers blank on frame 1
            return new float[]{8.0f, -5.0f, -5.0f};
        };

        TranscriptionResult greedy = decoder.decodeGreedy(2, pred, joiner, 0.04, 0.0);
        TranscriptionResult beam = decoder.decodeModifiedBeamSearch(2, pred, joiner, 4, 0.04, 0.0);

        assertEquals("cat", greedy.getText());
        assertEquals("bat", beam.getText());
    }

    @Test
    public void testZipformerEndToEndGraphExecutionAndStreaming() throws Exception {
        int nMels = 80;
        int encDim = 4;
        int decDim = 4;
        int vocabSize = 3; // 0=<blk>, 1=hi, 2=there
        String[] vocab = new String[]{"<blk>", "\u2581hi", "\u2581there"};

        // Build real SameDiff encoder: x [batch, T, 80] -> projects mel frames to [batch, T, 4]
        SameDiff encSd = SameDiff.create();
        SDVariable x = encSd.placeHolder("x", DataType.FLOAT, -1, -1, nMels);
        SDVariable encProjW = encSd.constant("enc_w", Nd4j.ones(DataType.FLOAT, nMels, encDim).mul(0.01f));
        SDVariable encOut = encSd.mmul("encoder_out", x, encProjW);
        encSd.setOutputs(List.of("encoder_out"));

        // Build real SameDiff stateless decoder: y [batch, 2] (INT64) -> gathers token embeddings [batch, 4]
        SameDiff decSd = SameDiff.create();
        SDVariable y = decSd.placeHolder("y", DataType.INT64, -1, 2);
        // Distinct embedding per last token:
        // tok 0 (<blk>) -> [0, 1, 0, 0]
        // tok 1 (hi)    -> [0, 0, 1, 0]
        // tok 2 (there) -> [1, 0, 0, 0]
        INDArray decTable = Nd4j.create(new float[][]{
                {0f, 1f, 0f, 0f},
                {0f, 0f, 1f, 0f},
                {1f, 0f, 0f, 0f}
        });
        SDVariable emb = decSd.gather("dec_emb", decSd.constant("dec_table", decTable), y, 0); // [batch, 2, 4]
        SDVariable lastEmb = decSd.slice("dec_last", emb, new int[]{0, 1, 0}, new int[]{-1, 1, decDim});
        decSd.reshape("decoder_out", lastEmb, -1, decDim);
        decSd.setOutputs(List.of("decoder_out"));

        // Build real SameDiff joiner: encoder_out [batch, 4] + decoder_out [batch, 4] -> logit [batch, 3]
        SameDiff joinSd = SameDiff.create();
        SDVariable jEnc = joinSd.placeHolder("encoder_out", DataType.FLOAT, -1, encDim);
        SDVariable jDec = joinSd.placeHolder("decoder_out", DataType.FLOAT, -1, decDim);
        // Joiner weight maps decoder_out channels directly to next token logits:
        // ch 0 -> <blk> (id 0), ch 1 -> hi (id 1), ch 2 -> there (id 2)
        INDArray joinW = Nd4j.create(new float[][]{
                {10f, 0f, 0f},
                {0f, 10f, 0f},
                {0f, 0f, 10f},
                {0f, 0f, 0f}
        });
        SDVariable combined = jEnc.mul(0.001f).add(jDec);
        joinSd.mmul("logit", combined, joinSd.constant("join_w", joinW));
        joinSd.setOutputs(List.of("logit"));

        // Generate 0.25s synthetic 440 Hz tone at 16 kHz -> real 80-bin mel features
        float[] pcm = new float[4000];
        for (int i = 0; i < pcm.length; i++) {
            pcm[i] = (float) (0.25 * Math.sin(2.0 * Math.PI * 440.0 * i / 16000.0));
        }
        TranscriptionRequest req = TranscriptionRequest.builder()
                .samples(pcm)
                .sampleRateHz(16000)
                .language("en")
                .build();

        // Test GREEDY mode
        try (ZipformerTransducerModel greedyModel = ZipformerTransducerModel.fromGraphs(
                encSd, decSd, joinSd, vocab, 0, nMels, 2, 1,
                ZipformerTransducerModel.DecodingMethod.GREEDY, 1)) {
            List<TranscriptionSegment> streamed = new ArrayList<>();
            TranscriptionResult res = greedyModel.transcribeStreaming(req, () -> false, streamed::add);
            assertEquals("hi there", res.getText());
            assertEquals("zipformer-transducer", res.getMetadata().get("architecture"));
            assertFalse(streamed.isEmpty());
        }

        // Test MODIFIED_BEAM_SEARCH mode (peel-listen-1 default: max_active_paths=4)
        try (ZipformerTransducerModel beamModel = ZipformerTransducerModel.fromGraphs(
                encSd, decSd, joinSd, vocab, 0, nMels, 2, 1,
                ZipformerTransducerModel.DecodingMethod.MODIFIED_BEAM_SEARCH, 4)) {
            TranscriptionResult res = beamModel.transcribe(req);
            assertEquals("hi there", res.getText());
            assertEquals("modified_beam_search", res.getMetadata().get("decodingMethod"));
        }
    }

    @Test
    public void testSpeechTranscriberLoaderAutoDetectionAndTinyAsrGguf(@TempDir Path tmpDir) throws Exception {
        // 1. Standard 3-file sherpa-onnx layout
        Path sherpaDir = tmpDir.resolve("sherpa-zipformer");
        Files.createDirectories(sherpaDir);
        Files.writeString(sherpaDir.resolve("encoder.int8.onnx"), "stub");
        Files.writeString(sherpaDir.resolve("decoder.int8.onnx"), "stub");
        Files.writeString(sherpaDir.resolve("joiner.int8.onnx"), "stub");
        Files.writeString(sherpaDir.resolve("tokens.txt"), "<blk> 0\n\u2581hello 1\n");
        assertEquals("zipformer-transducer", SpeechTranscriberLoader.detectArchitecture(sherpaDir));

        // 2. BananaPeelLabs/peel-listen-1 multi-variant config.json layout
        Path peelDir = tmpDir.resolve("peel-listen-1");
        Files.createDirectories(peelDir.resolve("46mb"));
        Files.writeString(peelDir.resolve("config.json"),
                "{\"model_type\":\"zipformer-transducer\",\"library_name\":\"sherpa-onnx\","
                        + "\"decoding_method\":\"modified_beam_search\",\"max_active_paths\":4,"
                        + "\"versions\":{\"46mb\":{\"encoder\":\"46mb/encoder.int8.onnx\","
                        + "\"decoder\":\"46mb/decoder.int8.onnx\",\"joiner\":\"46mb/joiner.int8.onnx\","
                        + "\"tokens\":\"46mb/tokens.txt\"}}}");
        assertEquals("zipformer-transducer", SpeechTranscriberLoader.detectArchitecture(peelDir));

        // 3. TinyASR tokens.json parser formats
        assertArrayEquals(new String[]{"<blk>", "a", "b"},
                ZipformerTransducerModel.parseTokensJson("[\"<blk>\",\"a\",\"b\"]"));
        assertArrayEquals(new String[]{"<blk>", "x", "y"},
                ZipformerTransducerModel.parseTokensJson("{\"0\":\"<blk>\",\"1\":\"x\",\"2\":\"y\"}"));

        // 4. Synthetic amx-community/TinyASR-GGUF container with embedded config.json + tokens.json
        Path tinyAsrGguf = tmpDir.resolve("tinyasr-en-ru-uk-f16.gguf");
        byte[] cfgBytes = "{\"sample_rate\":16000,\"num_mel_bins\":80}".getBytes(StandardCharsets.UTF_8);
        byte[] tokBytes = "[\"<blk>\",\"\u2581tiny\",\"\u2581asr\"]".getBytes(StandardCharsets.UTF_8);
        ByteArrayOutputStream blob = new ByteArrayOutputStream();
        blob.write(cfgBytes);
        blob.write(tokBytes);

        try (GGUFWriter writer = new GGUFWriter(tinyAsrGguf.toFile(), 3)) {
            writer.addMetadata("general.architecture", "audiocpp");
            writer.addMetadata("general.name", "TinyASR en-ru-uk");
            writer.addMetadata("audiocpp.model_spec.family", "tinyasr");
            writer.addMetadata("audiocpp.embedded_files.names", new String[]{"config.json", "tokens.json"});
            writer.addMetadata("audiocpp.embedded_files.offsets",
                    new long[]{0L, cfgBytes.length, cfgBytes.length + tokBytes.length});
            writer.addMetadata("audiocpp.embedded_files.data", blob.toByteArray());
            writer.registerTensor("dummy.weight", new long[]{4}, GGMLDataType.GGML_TYPE_F32);
            writer.writeHeader();
            writer.writeTensorData("dummy.weight", new byte[16]);
            writer.finalizeFile();
        }

        assertTrue(ZipformerTransducerModel.isTinyAsrGguf(tinyAsrGguf));
        assertEquals("zipformer-transducer", SpeechTranscriberLoader.detectArchitecture(tinyAsrGguf));

        ZipformerTransducerModel.TinyAsrGgufMetadata meta = ZipformerTransducerModel.inspectTinyAsrGguf(tinyAsrGguf);
        assertEquals("tinyasr", meta.getFamily());
        assertEquals("TinyASR en-ru-uk", meta.getName());
        assertTrue(meta.getEmbeddedFiles().containsKey("config.json"));
        assertArrayEquals(new String[]{"<blk>", "\u2581tiny", "\u2581asr"}, meta.getVocabulary());
    }
}
