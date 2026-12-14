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

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.audio.synthesis.AudioFileGenerator;
import org.eclipse.deeplearning4j.audio.synthesis.AudioSynthesisRequest;
import org.eclipse.deeplearning4j.audio.synthesis.GeneratedAudioFile;
import org.eclipse.deeplearning4j.audio.synthesis.PcmWavFileWriter;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.Closeable;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * End-to-end Kokoro TTS model executing imported Kokoro ONNX (or SameDiff) graphs natively on ND4J.
 *
 * <p>Handles Kokoro's full inference ABI:</p>
 * <ul>
 *   <li>Grapheme-to-phoneme conversion via {@link KokoroPhonemizer} (or direct IPA phonemes)</li>
 *   <li>Phoneme tokenization &amp; chunking within Kokoro's 512-token context limit via {@link KokoroTokenizer}</li>
 *   <li>Length-indexed speaker style lookup via {@link KokoroVoicePack} ({@code [1, 256]} FLOAT32)</li>
 *   <li>Auto-detection of {@code input_ids}/{@code tokens}, {@code style}, {@code speed}, and
 *       {@code waveform}/{@code audio} graph endpoints</li>
 *   <li>24 kHz mono PCM WAV synthesis implementing {@link AudioFileGenerator}</li>
 * </ul>
 */
@Slf4j
public final class KokoroTtsModel implements AudioFileGenerator, Closeable {

    public static final int DEFAULT_SAMPLE_RATE_HZ = 24_000;
    public static final float MIN_SPEED = 0.5f;
    public static final float MAX_SPEED = 2.0f;

    @Getter
    private final SameDiff graph;
    @Getter
    private final KokoroVoicePack voicePack;
    @Getter
    private final KokoroTokenizer tokenizer;
    @Getter
    private final KokoroPhonemizer phonemizer;

    private final String tokensInputName;
    private final String styleInputName;
    private final String speedInputName;
    private final String waveformOutputName;
    private final String defaultVoice;
    private final String defaultLanguage;
    private final float defaultSpeed;
    private final int sampleRateHz;
    private final int maxPhonemesPerChunk;
    private final float interChunkPauseSeconds;
    private final PcmWavFileWriter wavWriter;
    private final String modelId;
    private final String modelVersion;
    private final String configurationVersion;

    private KokoroTtsModel(Builder builder) throws IOException {
        SameDiff loadedGraph = builder.graph;
        KokoroVoicePack loadedVoices = builder.voicePack;
        boolean ownsGraph = loadedGraph == null;
        boolean ownsVoices = loadedVoices == null;
        try {
            if (loadedGraph == null) {
                loadedGraph = loadModelGraph(Objects.requireNonNull(builder.modelPath, "modelPath or graph"));
            }
            if (loadedVoices == null) {
                loadedVoices = KokoroVoicePack.load(Objects.requireNonNull(builder.voicesPath, "voicesPath or voicePack"));
            }
            this.graph = loadedGraph;
            this.voicePack = loadedVoices;
            this.tokenizer = builder.tokenizer != null
                    ? builder.tokenizer
                    : (builder.tokenizerPath != null
                            ? KokoroTokenizer.fromJsonFile(builder.tokenizerPath)
                            : KokoroTokenizer.defaultV1());
            this.phonemizer = builder.phonemizer != null ? builder.phonemizer : KokoroPhonemizer.passthrough();

            this.tokensInputName = resolveInput(loadedGraph, builder.tokensInputName, "input_ids", "tokens");
            this.styleInputName = resolveInput(loadedGraph, builder.styleInputName, "style");
            this.speedInputName = resolveInput(loadedGraph, builder.speedInputName, "speed");
            this.waveformOutputName = resolveOutput(loadedGraph, builder.waveformOutputName, "waveform", "audio");

            this.defaultVoice = builder.defaultVoice != null && !builder.defaultVoice.isBlank()
                    ? builder.defaultVoice
                    : loadedVoices.voiceNames().iterator().next();
            if (!loadedVoices.hasVoice(this.defaultVoice)) {
                throw new IllegalArgumentException("Default voice '" + this.defaultVoice
                        + "' not found in voice pack: " + loadedVoices.voiceNames());
            }
            this.defaultLanguage = builder.defaultLanguage;
            this.defaultSpeed = validateSpeed(builder.defaultSpeed);
            this.sampleRateHz = builder.sampleRateHz;
            this.maxPhonemesPerChunk = builder.maxPhonemesPerChunk;
            this.interChunkPauseSeconds = builder.interChunkPauseSeconds;
            this.wavWriter = new PcmWavFileWriter(sampleRateHz, builder.maxOutputSamples, builder.outOfRangeBehavior);
            this.modelId = builder.modelId;
            this.modelVersion = builder.modelVersion;
            this.configurationVersion = builder.configurationVersion;
        } catch (IOException | RuntimeException e) {
            if (ownsGraph && loadedGraph != null) {
                loadedGraph.close();
            }
            if (ownsVoices && loadedVoices != null) {
                loadedVoices.close();
            }
            throw e;
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    /**
     * Synthesize a mono 24 kHz float32 waveform from raw text (phonemized via the configured
     * {@link KokoroPhonemizer}) or directly from IPA phonemes when {@code isPhonemes} is true.
     */
    public INDArray synthesizeWaveform(String text, String voice, String language, float speed, boolean isPhonemes)
            throws IOException {
        if (text == null || text.isBlank()) {
            throw new IllegalArgumentException("text must not be blank");
        }
        String resolvedVoice = (voice == null || voice.isBlank()) ? defaultVoice : voice;
        String resolvedLanguage = (language == null || language.isBlank()) ? defaultLanguage : language;
        float resolvedSpeed = validateSpeed(speed);

        String phonemes = isPhonemes ? text : phonemizer.phonemize(text, resolvedLanguage);
        List<String> chunks = tokenizer.chunkPhonemes(phonemes, maxPhonemesPerChunk);
        if (chunks.isEmpty()) {
            throw new IllegalArgumentException("Input produced no valid Kokoro phoneme tokens: " + text);
        }

        List<INDArray> segments = new ArrayList<>(chunks.size() * 2);
        int pauseSamples = Math.round(interChunkPauseSeconds * sampleRateHz);
        try {
            for (int i = 0; i < chunks.size(); i++) {
                int[] phonemeIds = tokenizer.encodePhonemes(chunks.get(i));
                if (phonemeIds.length == 0) {
                    continue;
                }
                INDArray segment = inferChunk(phonemeIds, resolvedVoice, resolvedSpeed);
                segments.add(segment);
                if (i + 1 < chunks.size() && pauseSamples > 0) {
                    segments.add(Nd4j.zeros(DataType.FLOAT, pauseSamples));
                }
            }
            if (segments.isEmpty()) {
                throw new IllegalArgumentException("No audio segments produced for input");
            }
            if (segments.size() == 1) {
                return segments.remove(0);
            }
            return Nd4j.concat(0, segments.toArray(new INDArray[0]));
        } finally {
            for (INDArray seg : segments) {
                if (seg != null && !seg.wasClosed()) {
                    seg.close();
                }
            }
        }
    }

    /**
     * Synthesize directly from pre-encoded phoneme token IDs (without leading/trailing pad 0).
     */
    public INDArray inferChunk(int[] phonemeIds, String voiceName, float speed) {
        long[] wrapped = tokenizer.wrapWithPadTokens(phonemeIds);
        float validatedSpeed = validateSpeed(speed);

        try (INDArray inputIds = Nd4j.createFromArray(wrapped).reshape(1, wrapped.length);
             INDArray style = voicePack.styleFor(voiceName, phonemeIds.length);
             INDArray speedArr = Nd4j.createFromArray(new float[]{validatedSpeed})) {

            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            placeholders.put(tokensInputName, inputIds);
            placeholders.put(styleInputName, style);
            placeholders.put(speedInputName, speedArr);

            Map<String, INDArray> outputs = graph.output(placeholders, waveformOutputName);
            INDArray rawWaveform = Objects.requireNonNull(
                    outputs.get(waveformOutputName),
                    "Kokoro graph returned no output for '" + waveformOutputName + "'");
            INDArray mono = rawWaveform.dataType() == DataType.FLOAT
                    ? rawWaveform.reshape(rawWaveform.length()).dup()
                    : rawWaveform.castTo(DataType.FLOAT).reshape(rawWaveform.length()).dup();
            rawWaveform.close();
            return mono;
        }
    }

    @Override
    public GeneratedAudioFile generate(AudioSynthesisRequest request, Path outputDirectory) throws Exception {
        Objects.requireNonNull(request, "request");
        String voice = request.getVoice().isBlank() ? defaultVoice : request.getVoice();
        String language = request.getLanguage().isBlank() ? defaultLanguage : request.getLanguage();
        float speed = defaultSpeed;
        boolean isPhonemes = false;

        Map<String, Object> cfg = request.getConfiguration();
        if (cfg.containsKey("speed")) {
            Object rawSpeed = cfg.get("speed");
            if (rawSpeed instanceof Number) {
                speed = ((Number) rawSpeed).floatValue();
            } else if (rawSpeed instanceof String) {
                speed = Float.parseFloat((String) rawSpeed);
            } else {
                throw new IllegalArgumentException("speed configuration must be numeric");
            }
        }
        if (cfg.containsKey("isPhonemes")) {
            Object rawFlag = cfg.get("isPhonemes");
            if (rawFlag instanceof Boolean) {
                isPhonemes = (Boolean) rawFlag;
            } else if (rawFlag instanceof String) {
                isPhonemes = Boolean.parseBoolean((String) rawFlag);
            }
        }

        try (INDArray waveform = synthesizeWaveform(request.getText(), voice, language, speed, isPhonemes)) {
            Path completed = wavWriter.write(waveform, outputDirectory, request.getRunId() + ".wav");
            Map<String, Object> evidence = new LinkedHashMap<>();
            evidence.put("generator", "kokoro_tts");
            evidence.put("tokensInput", tokensInputName);
            evidence.put("styleInput", styleInputName);
            evidence.put("speedInput", speedInputName);
            evidence.put("waveformOutput", waveformOutputName);
            evidence.put("sampleRateHz", sampleRateHz);
            evidence.put("channels", 1);
            evidence.put("sampleFormat", PcmWavFileWriter.SAMPLE_FORMAT);
            evidence.put("voice", voice);
            evidence.put("language", language);
            evidence.put("speed", speed);
            evidence.put("outputSamples", waveform.length());

            return new GeneratedAudioFile(
                    completed, PcmWavFileWriter.MEDIA_TYPE, modelId,
                    modelVersion, configurationVersion, 1.0d, evidence);
        }
    }

    @Override
    public void close() {
        RuntimeException failure = null;
        try {
            voicePack.close();
        } catch (RuntimeException e) {
            failure = e;
        }
        try {
            graph.close();
        } catch (RuntimeException e) {
            if (failure == null) {
                failure = e;
            } else {
                failure.addSuppressed(e);
            }
        }
        if (failure != null) {
            throw failure;
        }
    }

    private static SameDiff loadModelGraph(Path modelPath) throws IOException {
        if (!Files.isRegularFile(modelPath)) {
            throw new IOException("Kokoro model file not found: " + modelPath);
        }
        String lower = modelPath.getFileName().toString().toLowerCase(Locale.ROOT);
        if (lower.endsWith(".onnx")) {
            log.info("Importing Kokoro ONNX model from {}", modelPath);
            OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
            return importer.runImport(modelPath.toAbsolutePath().toString(), Collections.emptyMap(), false, false);
        }
        return SameDiff.load(modelPath.toFile(), true);
    }

    private static String resolveInput(SameDiff sd, String explicit, String... candidates) {
        if (explicit != null && !explicit.isBlank()) {
            if (!sd.hasVariable(explicit)) {
                throw new IllegalArgumentException("Configured input '" + explicit + "' not found in Kokoro graph");
            }
            return explicit;
        }
        for (String candidate : candidates) {
            if (sd.hasVariable(candidate)) {
                return candidate;
            }
        }
        throw new IllegalArgumentException(
                "Could not find any of expected Kokoro inputs " + List.of(candidates)
                        + " in graph inputs: " + sd.inputs());
    }

    private static String resolveOutput(SameDiff sd, String explicit, String... candidates) {
        if (explicit != null && !explicit.isBlank()) {
            if (!sd.hasVariable(explicit)) {
                throw new IllegalArgumentException("Configured output '" + explicit + "' not found in Kokoro graph");
            }
            return explicit;
        }
        for (String candidate : candidates) {
            if (sd.hasVariable(candidate)) {
                return candidate;
            }
        }
        List<String> outputs = sd.outputs();
        if (!outputs.isEmpty()) {
            return outputs.get(0);
        }
        throw new IllegalArgumentException("Kokoro graph has no outputs");
    }

    private static float validateSpeed(float speed) {
        if (!Float.isFinite(speed) || speed < MIN_SPEED || speed > MAX_SPEED) {
            throw new IllegalArgumentException(
                    "Kokoro speed must be between " + MIN_SPEED + " and " + MAX_SPEED + ", got: " + speed);
        }
        return speed;
    }

    public static final class Builder {
        private Path modelPath;
        private SameDiff graph;
        private Path voicesPath;
        private KokoroVoicePack voicePack;
        private Path tokenizerPath;
        private KokoroTokenizer tokenizer;
        private KokoroPhonemizer phonemizer;
        private String tokensInputName;
        private String styleInputName;
        private String speedInputName;
        private String waveformOutputName;
        private String defaultVoice;
        private String defaultLanguage = "en-us";
        private float defaultSpeed = 1.0f;
        private int sampleRateHz = DEFAULT_SAMPLE_RATE_HZ;
        private int maxPhonemesPerChunk = KokoroTokenizer.MAX_PHONEME_TOKENS;
        private float interChunkPauseSeconds = 0.05f;
        private long maxOutputSamples = 24_000L * 600L;
        private PcmWavFileWriter.OutOfRangeBehavior outOfRangeBehavior = PcmWavFileWriter.OutOfRangeBehavior.CLAMP;
        private String modelId = "kokoro-82m";
        private String modelVersion = "1.0";
        private String configurationVersion = "v1";

        private Builder() {
        }

        public Builder modelPath(Path value) {
            this.modelPath = value;
            return this;
        }

        public Builder graph(SameDiff value) {
            this.graph = value;
            return this;
        }

        public Builder voicesPath(Path value) {
            this.voicesPath = value;
            return this;
        }

        public Builder voicePack(KokoroVoicePack value) {
            this.voicePack = value;
            return this;
        }

        public Builder tokenizerPath(Path value) {
            this.tokenizerPath = value;
            return this;
        }

        public Builder tokenizer(KokoroTokenizer value) {
            this.tokenizer = value;
            return this;
        }

        public Builder phonemizer(KokoroPhonemizer value) {
            this.phonemizer = value;
            return this;
        }

        public Builder tokensInputName(String value) {
            this.tokensInputName = value;
            return this;
        }

        public Builder styleInputName(String value) {
            this.styleInputName = value;
            return this;
        }

        public Builder speedInputName(String value) {
            this.speedInputName = value;
            return this;
        }

        public Builder waveformOutputName(String value) {
            this.waveformOutputName = value;
            return this;
        }

        public Builder defaultVoice(String value) {
            this.defaultVoice = value;
            return this;
        }

        public Builder defaultLanguage(String value) {
            this.defaultLanguage = value;
            return this;
        }

        public Builder defaultSpeed(float value) {
            this.defaultSpeed = value;
            return this;
        }

        public Builder sampleRateHz(int value) {
            this.sampleRateHz = value;
            return this;
        }

        public Builder maxPhonemesPerChunk(int value) {
            this.maxPhonemesPerChunk = value;
            return this;
        }

        public Builder interChunkPauseSeconds(float value) {
            this.interChunkPauseSeconds = value;
            return this;
        }

        public Builder maxOutputSamples(long value) {
            this.maxOutputSamples = value;
            return this;
        }

        public Builder outOfRangeBehavior(PcmWavFileWriter.OutOfRangeBehavior value) {
            this.outOfRangeBehavior = Objects.requireNonNull(value, "outOfRangeBehavior");
            return this;
        }

        public Builder modelId(String value) {
            this.modelId = value;
            return this;
        }

        public Builder modelVersion(String value) {
            this.modelVersion = value;
            return this;
        }

        public Builder configurationVersion(String value) {
            this.configurationVersion = value;
            return this;
        }

        public KokoroTtsModel build() throws IOException {
            return new KokoroTtsModel(this);
        }
    }
}
