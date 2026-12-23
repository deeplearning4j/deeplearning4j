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

package org.eclipse.deeplearning4j.audio.moonshine;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.audio.transcription.AudioChunker;
import org.eclipse.deeplearning4j.audio.transcription.StreamingSpeechTranscriber;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionRequest;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionResult;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionSegment;
import org.eclipse.deeplearning4j.llm.generation.DecodeOptions;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.ModelIOConfig;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * UsefulSensors Moonshine ONNX Speech-to-Text model ({@code moonshine-tiny}, {@code moonshine-base}).
 *
 * <p>Unlike Whisper's fixed 30-second mel input, Moonshine accepts variable-length raw 16 kHz
 * mono waveforms directly ({@code [1, numSamples]}) with rotary embeddings, making short voice
 * commands and conversational turns dramatically faster.</p>
 */
@Slf4j
public class MoonshineModel implements StreamingSpeechTranscriber {

    private static final int SAMPLE_RATE = 16000;
    private static final int DEFAULT_BOS = 1;
    private static final int DEFAULT_EOS = 2;

    private final SameDiff encoder;
    private final SameDiff decoder;
    private final HuggingFaceTokenizer tokenizer;
    private final int bosTokenId;
    private final int eosTokenId;
    private final String encoderInputName;
    private final String encoderHiddenInputName;
    private volatile GenerationPipeline cachedPipeline;

    private MoonshineModel(SameDiff encoder,
                           SameDiff decoder,
                           HuggingFaceTokenizer tokenizer,
                           int bosTokenId,
                           int eosTokenId) {
        this.encoder = encoder;
        this.decoder = decoder;
        this.tokenizer = tokenizer;
        this.bosTokenId = bosTokenId;
        this.eosTokenId = eosTokenId;
        this.encoderInputName = encoder.inputs().isEmpty() ? "input_values" : encoder.inputs().get(0);
        this.encoderHiddenInputName = detectEncoderHiddenInputName(decoder);
    }

    /**
     * Load a Moonshine ONNX model from a directory containing {@code encoder_model.onnx},
     * {@code decoder_model_merged.onnx} (or {@code decoder_model.onnx}), and {@code tokenizer.json}.
     */
    public static MoonshineModel fromDirectory(Path modelDir) throws IOException {
        if (modelDir == null || !Files.isDirectory(modelDir)) {
            throw new IOException("Moonshine model directory does not exist: " + modelDir);
        }
        Path encPath = findFirst(modelDir, "encoder_model.onnx", "encoder_model_quantized.onnx", "encoder.onnx");
        Path decPath = findFirst(modelDir,
                "decoder_model_merged.onnx", "decoder_model_merged_quantized.onnx",
                "decoder_model.onnx", "decoder.onnx");
        Path tokPath = findFirst(modelDir, "tokenizer.json");

        if (encPath == null) throw new IOException("Moonshine encoder ONNX not found in " + modelDir);
        if (decPath == null) throw new IOException("Moonshine decoder ONNX not found in " + modelDir);
        if (tokPath == null) throw new IOException("Moonshine tokenizer.json not found in " + modelDir);

        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        log.info("Loading Moonshine encoder from {}...", encPath);
        SameDiff encoder = importer.runImport(encPath.toAbsolutePath().toString(), Collections.emptyMap(), false, false);
        log.info("Loading Moonshine decoder from {}...", decPath);
        SameDiff decoder = importer.runImport(decPath.toAbsolutePath().toString(), Collections.emptyMap(), false, false);

        HuggingFaceTokenizer tokenizer = HuggingFaceTokenizer.fromFile(tokPath.toFile());
        int bos = tokenizer.getBosTokenId() >= 0 ? tokenizer.getBosTokenId() : DEFAULT_BOS;
        int eos = tokenizer.getEosTokenId() >= 0 ? tokenizer.getEosTokenId() : DEFAULT_EOS;
        return new MoonshineModel(encoder, decoder, tokenizer, bos, eos);
    }

    @Override
    public int getExpectedSampleRateHz() {
        return SAMPLE_RATE;
    }

    @Override
    public TranscriptionResult transcribe(TranscriptionRequest request) throws Exception {
        return transcribeStreaming(request, () -> false, null);
    }

    @Override
    public TranscriptionResult transcribeStreaming(TranscriptionRequest request,
                                                   BooleanSupplier cancelled,
                                                   Consumer<TranscriptionSegment> segmentConsumer) throws Exception {
        float[] samples = AudioChunker.loadAndResample(request, SAMPLE_RATE);
        double totalDuration = (double) samples.length / SAMPLE_RATE;
        if (samples.length == 0) {
            return TranscriptionResult.builder().text("").durationSeconds(0.0).build();
        }

        double maxChunk = request.getChunkLengthSeconds() > 0 ? request.getChunkLengthSeconds() : 30.0;
        double overlap = Math.max(0.0, request.getChunkOverlapSeconds());
        List<AudioChunker.AudioChunkWindow> windows = AudioChunker.split(samples, SAMPLE_RATE, maxChunk, overlap);

        String mergedText = "";
        List<TranscriptionSegment> segments = new ArrayList<>();

        for (AudioChunker.AudioChunkWindow window : windows) {
            if (cancelled != null && cancelled.getAsBoolean()) {
                break;
            }
            String chunkText = transcribeWindow(window.getSamples());
            if (!chunkText.isEmpty()) {
                mergedText = AudioChunker.mergeOverlappingText(mergedText, chunkText);
                TranscriptionSegment seg = TranscriptionSegment.builder()
                        .startSeconds(window.getOffsetSeconds())
                        .endSeconds(window.getOffsetSeconds() + window.getDurationSeconds())
                        .text(chunkText)
                        .build();
                segments.add(seg);
                if (segmentConsumer != null) {
                    segmentConsumer.accept(seg);
                }
            }
        }

        TranscriptionResult.TranscriptionResultBuilder rb = TranscriptionResult.builder()
                .text(mergedText.trim())
                .language(request.getLanguage() != null ? request.getLanguage() : "en")
                .durationSeconds(totalDuration)
                .metadataEntry("architecture", "moonshine");
        for (TranscriptionSegment s : segments) {
            rb.segment(s);
        }
        return rb.build();
    }

    private String transcribeWindow(float[] monoSamples) throws IOException {
        INDArray wav = Nd4j.create(monoSamples, new long[]{1, monoSamples.length}, DataType.FLOAT);
        INDArray encoderHidden = null;
        try {
            Map<String, INDArray> encInputs = new HashMap<>();
            encInputs.put(encoderInputName, wav);
            String[] encOuts = encoder.outputs().toArray(new String[0]);
            Map<String, INDArray> encRes = encoder.output(encInputs, encOuts);
            encoderHidden = encRes.values().iterator().next();

            // Moonshine heuristic: at most ~6 tokens per second of audio (prevents runaway loops)
            int maxNewTokens = Math.max(16, Math.min(448, (int) Math.ceil((monoSamples.length / (double) SAMPLE_RATE) * 8.0) + 16));
            GenerationPipeline pipeline = getOrCreatePipeline((int) encoderHidden.size(2));
            int[] promptTokens = new int[]{bosTokenId};
            INDArray dummyPrefill = Nd4j.zeros(DataType.FLOAT, 1, 1, encoderHidden.size(2));
            try {
                DecodeOptions opts = DecodeOptions.builder()
                        .encoderOutputs(encoderHidden)
                        .build();
                GenerationResult gen = pipeline.generate(dummyPrefill, promptTokens, maxNewTokens, opts);
                int[] ids = gen.getTokenIds();
                return tokenizer.decode(ids, true).trim();
            } finally {
                dummyPrefill.close();
            }
        } finally {
            wav.close();
            if (encoderHidden != null) {
                encoderHidden.close();
            }
        }
    }

    private GenerationPipeline getOrCreatePipeline(int hiddenSize) throws IOException {
        GenerationPipeline existing = this.cachedPipeline;
        if (existing != null) {
            return existing;
        }
        synchronized (this) {
            if (this.cachedPipeline == null) {
                Set<Integer> stops = new HashSet<>();
                stops.add(eosTokenId);
                this.cachedPipeline = GenerationPipeline.create(
                        GenerationPipelineConfig.builder()
                                .decoder(decoder)
                                .embedTokens(decoder)
                                .tokenizer(tokenizer)
                                .samplingConfig(SamplingConfig.greedy())
                                .maxNewTokens(448)
                                .kvCacheStrategy(KvCacheStrategy.STATIC)
                                .additionalStopTokenIds(stops)
                                .hiddenSize(hiddenSize)
                                .ioConfig(ModelIOConfig.builder()
                                        .encoderDecoder(true)
                                        .encoderHiddenStatesName(encoderHiddenInputName)
                                        .build())
                                .build());
            }
            return this.cachedPipeline;
        }
    }

    private static String detectEncoderHiddenInputName(SameDiff decoder) {
        for (String name : decoder.inputs()) {
            String lower = name.toLowerCase(Locale.ROOT);
            if (lower.contains("encoder_hidden") || lower.contains("encoder_out")) {
                return name;
            }
        }
        return "encoder_hidden_states";
    }

    private static Path findFirst(Path dir, String... names) {
        for (String n : names) {
            Path p = dir.resolve(n);
            if (Files.isRegularFile(p)) return p;
        }
        return null;
    }

    @Override
    public void close() {
        if (cachedPipeline != null) {
            try { cachedPipeline.close(); } catch (Exception e) { log.debug("Error closing Moonshine pipeline", e); }
            cachedPipeline = null;
        }
        try { encoder.close(); } catch (Exception e) { log.debug("Error closing Moonshine encoder", e); }
        try { decoder.close(); } catch (Exception e) { log.debug("Error closing Moonshine decoder", e); }
        try { tokenizer.close(); } catch (Exception e) { log.debug("Error closing Moonshine tokenizer", e); }
    }
}
