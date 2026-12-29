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
import org.eclipse.deeplearning4j.audio.synthesis.AudioChunk;
import org.eclipse.deeplearning4j.audio.synthesis.AudioChunkConsumer;
import org.eclipse.deeplearning4j.audio.synthesis.AudioFileGenerator;
import org.eclipse.deeplearning4j.audio.synthesis.AudioSynthesisRequest;
import org.eclipse.deeplearning4j.audio.synthesis.GeneratedAudioFile;
import org.eclipse.deeplearning4j.audio.synthesis.PcmWavFileWriter;
import org.eclipse.deeplearning4j.audio.synthesis.Phonemizer;
import org.eclipse.deeplearning4j.audio.synthesis.PronunciationReplacer;
import org.eclipse.deeplearning4j.audio.synthesis.SameDiffGraphCache;
import org.eclipse.deeplearning4j.audio.synthesis.StreamingAudioGenerator;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.Closeable;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.BooleanSupplier;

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
public final class KokoroTtsModel implements StreamingAudioGenerator, Closeable {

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
    @Getter
    private final PronunciationReplacer pronunciationReplacer;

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
    private final ReentrantLock inferenceLock = new ReentrantLock();

    private KokoroTtsModel(Builder builder) throws IOException {
        SameDiff loadedGraph = builder.graph;
        KokoroVoicePack loadedVoices = builder.voicePack;
        boolean ownsGraph = loadedGraph == null;
        boolean ownsVoices = loadedVoices == null;
        try {
            if (loadedGraph == null) {
                List<String> reqOuts = (builder.waveformOutputName != null && !builder.waveformOutputName.isBlank())
                        ? Collections.singletonList(builder.waveformOutputName)
                        : Collections.emptyList();
                loadedGraph = SameDiffGraphCache.loadOrImport(
                        Objects.requireNonNull(builder.modelPath, "modelPath or graph"),
                        builder.graphCachePath,
                        builder.optimizeGraph,
                        reqOuts);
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
            KokoroPhonemizer basePhonemizer = builder.phonemizer != null ? builder.phonemizer : KokoroPhonemizer.passthrough();
            Phonemizer ipaAware = Phonemizer.withIpaOverrides(basePhonemizer);
            this.phonemizer = ipaAware::phonemize;
            this.pronunciationReplacer = builder.pronunciationReplacer != null
                    ? builder.pronunciationReplacer : PronunciationReplacer.empty();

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
            if (ownsGraph) {
                // Reclaim transient ONNX/SDZ import buffers and allocator arenas before first utterance.
                loadedGraph.trimMemory();
            }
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

    @Override
    public int getSampleRateHz() {
        return sampleRateHz;
    }

    @Override
    public void synthesizeStreaming(AudioSynthesisRequest request,
                                    BooleanSupplier cancelled,
                                    AudioChunkConsumer consumer) throws Exception {
        Objects.requireNonNull(request, "request");
        String voice = request.getVoice().isBlank() ? defaultVoice : request.getVoice();
        String language = request.getLanguage().isBlank() ? defaultLanguage : request.getLanguage();
        float speed = extractSpeed(request.getConfiguration());
        int[] preTokenized = extractTokenIds(request.getConfiguration());
        if (preTokenized != null && preTokenized.length > 0) {
            if (cancelled != null && cancelled.getAsBoolean()) {
                throw new IOException("Kokoro synthesis cancelled before execution");
            }
            float[] samples;
            try (INDArray segment = inferChunk(preTokenized, voice, speed)) {
                samples = segment.toFloatVector();
            }
            consumer.accept(new AudioChunk(samples, sampleRateHz, 0, 1, request.getText()));
            return;
        }
        boolean isPhonemes = extractIsPhonemes(request.getConfiguration());
        String text = applyRequestPronunciationReplacements(request.getText(), request.getConfiguration(), isPhonemes);
        synthesizeStreaming(text, voice, language, speed, isPhonemes, cancelled, consumer);
    }

    /**
     * Synthesize a mono 24 kHz float32 waveform from raw text (phonemized via the configured
     * {@link KokoroPhonemizer}) or directly from IPA phonemes when {@code isPhonemes} is true.
     */
    public INDArray synthesizeWaveform(String text, String voice, String language, float speed, boolean isPhonemes)
            throws IOException {
        return synthesizeWaveform(text, voice, language, speed, isPhonemes, () -> false);
    }

    /**
     * Synthesize a mono 24 kHz float32 waveform with cooperative cancellation checked between chunks.
     */
    public INDArray synthesizeWaveform(String text,
                                       String voice,
                                       String language,
                                       float speed,
                                       boolean isPhonemes,
                                       BooleanSupplier cancelled) throws IOException {
        if (text == null || text.isBlank()) {
            throw new IllegalArgumentException("text must not be blank");
        }
        String resolvedVoice = (voice == null || voice.isBlank()) ? defaultVoice : voice;
        String resolvedLanguage = (language == null || language.isBlank()) ? defaultLanguage : language;
        float resolvedSpeed = validateSpeed(speed);

        String preprocessed = (isPhonemes || pronunciationReplacer.isEmpty()) ? text : pronunciationReplacer.apply(text);
        String phonemes = isPhonemes ? preprocessed : phonemizer.phonemize(preprocessed, resolvedLanguage);
        List<String> chunks = tokenizer.chunkPhonemes(phonemes, maxPhonemesPerChunk);
        if (chunks.isEmpty()) {
            throw new IllegalArgumentException("Input produced no valid Kokoro phoneme tokens: " + text);
        }

        List<INDArray> segments = new ArrayList<>(chunks.size() * 2);
        int pauseSamples = Math.round(interChunkPauseSeconds * sampleRateHz);
        try {
            for (int i = 0; i < chunks.size(); i++) {
                if (cancelled != null && cancelled.getAsBoolean()) {
                    throw new IOException("Kokoro synthesis cancelled at chunk " + i + " of " + chunks.size());
                }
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
     * Synthesize a mono 24 kHz float32 waveform and return a plain Java {@code float[]} PCM buffer,
     * deterministically closing all native arrays before returning.
     */
    public float[] synthesizeToPcmFloat(String text, String voice, String language, float speed, boolean isPhonemes)
            throws IOException {
        return synthesizeToPcmFloat(text, voice, language, speed, isPhonemes, () -> false);
    }

    /**
     * Synthesize a mono 24 kHz float32 waveform with cooperative cancellation and return a plain
     * Java {@code float[]} PCM buffer, deterministically closing all native arrays before returning.
     */
    public float[] synthesizeToPcmFloat(String text,
                                        String voice,
                                        String language,
                                        float speed,
                                        boolean isPhonemes,
                                        BooleanSupplier cancelled) throws IOException {
        try (INDArray waveform = synthesizeWaveform(text, voice, language, speed, isPhonemes, cancelled)) {
            return waveform.toFloatVector();
        }
    }

    /**
     * Release evictable native caches (session scratch, unpinned DSP plans, TAD/reuse pools)
     * without unloading model weights or voice embeddings.
     *
     * @return estimated native bytes reclaimed
     */
    public long trimMemory() {
        inferenceLock.lock();
        try {
            return graph.trimMemory();
        } finally {
            inferenceLock.unlock();
        }
    }

    /**
     * Synthesize text chunk-by-chunk, delivering each completed {@link AudioChunk} to {@code consumer}
     * immediately and releasing all native buffers before moving to the next chunk.
     */
    public void synthesizeStreaming(String text,
                                    String voice,
                                    String language,
                                    float speed,
                                    boolean isPhonemes,
                                    AudioChunkConsumer consumer) throws IOException {
        synthesizeStreaming(text, voice, language, speed, isPhonemes, () -> false, consumer);
    }

    /**
     * Synthesize text chunk-by-chunk with cooperative cancellation checked between chunks.
     */
    public void synthesizeStreaming(String text,
                                    String voice,
                                    String language,
                                    float speed,
                                    boolean isPhonemes,
                                    BooleanSupplier cancelled,
                                    AudioChunkConsumer consumer) throws IOException {
        Objects.requireNonNull(consumer, "consumer");
        if (text == null || text.isBlank()) {
            throw new IllegalArgumentException("text must not be blank");
        }
        String resolvedVoice = (voice == null || voice.isBlank()) ? defaultVoice : voice;
        String resolvedLanguage = (language == null || language.isBlank()) ? defaultLanguage : language;
        float resolvedSpeed = validateSpeed(speed);

        String preprocessed = (isPhonemes || pronunciationReplacer.isEmpty()) ? text : pronunciationReplacer.apply(text);
        String phonemes = isPhonemes ? preprocessed : phonemizer.phonemize(preprocessed, resolvedLanguage);
        List<String> rawChunks = tokenizer.chunkPhonemes(phonemes, maxPhonemesPerChunk);
        List<String> validChunks = new ArrayList<>(rawChunks.size());
        List<int[]> encodedChunks = new ArrayList<>(rawChunks.size());
        for (String chunk : rawChunks) {
            int[] ids = tokenizer.encodePhonemes(chunk);
            if (ids.length > 0) {
                validChunks.add(chunk);
                encodedChunks.add(ids);
            }
        }
        if (validChunks.isEmpty()) {
            throw new IllegalArgumentException("Input produced no valid Kokoro phoneme tokens: " + text);
        }

        int pauseSamples = Math.round(interChunkPauseSeconds * sampleRateHz);
        int totalChunks = validChunks.size();
        for (int i = 0; i < totalChunks; i++) {
            if (cancelled != null && cancelled.getAsBoolean()) {
                throw new IOException("Kokoro synthesis cancelled at chunk " + i + " of " + totalChunks);
            }
            float[] samples;
            try (INDArray segment = inferChunk(encodedChunks.get(i), resolvedVoice, resolvedSpeed)) {
                samples = segment.toFloatVector();
            }
            if (i + 1 < totalChunks && pauseSamples > 0) {
                samples = Arrays.copyOf(samples, samples.length + pauseSamples);
            }
            consumer.accept(new AudioChunk(samples, sampleRateHz, i, totalChunks, validChunks.get(i)));
        }
    }

    /**
     * Synthesize directly from pre-encoded phoneme token IDs (without leading/trailing pad 0).
     * Thread-safe across concurrent callers on the same {@link KokoroTtsModel} instance; all
     * temporary native arrays are closed before returning the caller-owned mono FLOAT32 waveform.
     */
    public INDArray inferChunk(int[] phonemeIds, String voiceName, float speed) {
        long[] wrapped = tokenizer.wrapWithPadTokens(phonemeIds);
        float validatedSpeed = validateSpeed(speed);

        inferenceLock.lock();
        INDArray rawInputIds = null;
        INDArray inputIds = null;
        INDArray style = null;
        INDArray speedArr = null;
        Map<String, INDArray> outputs = null;
        try {
            rawInputIds = Nd4j.createFromArray(wrapped);
            inputIds = rawInputIds.reshape(1, wrapped.length);
            style = voicePack.styleFor(voiceName, phonemeIds.length);
            speedArr = Nd4j.createFromArray(new float[]{validatedSpeed});

            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            placeholders.put(tokensInputName, inputIds);
            placeholders.put(styleInputName, style);
            placeholders.put(speedInputName, speedArr);

            outputs = graph.output(placeholders, waveformOutputName);
            INDArray rawWaveform = Objects.requireNonNull(
                    outputs.get(waveformOutputName),
                    "Kokoro graph returned no output for '" + waveformOutputName + "'");
            if (rawWaveform.dataType() == DataType.FLOAT) {
                try (INDArray flat = rawWaveform.reshape(rawWaveform.length())) {
                    return flat.dup();
                }
            }
            try (INDArray casted = rawWaveform.castTo(DataType.FLOAT);
                 INDArray flat = casted.reshape(casted.length())) {
                return flat.dup();
            }
        } finally {
            if (outputs != null) {
                for (INDArray arr : outputs.values()) {
                    closeQuietly(arr);
                }
            }
            closeQuietly(speedArr);
            closeQuietly(style);
            closeQuietly(inputIds);
            closeQuietly(rawInputIds);
            inferenceLock.unlock();
        }
    }

    @Override
    public GeneratedAudioFile generate(AudioSynthesisRequest request, Path outputDirectory) throws Exception {
        Objects.requireNonNull(request, "request");
        String voice = request.getVoice().isBlank() ? defaultVoice : request.getVoice();
        String language = request.getLanguage().isBlank() ? defaultLanguage : request.getLanguage();
        float speed = extractSpeed(request.getConfiguration());
        boolean isPhonemes = extractIsPhonemes(request.getConfiguration());
        int[] preTokenized = extractTokenIds(request.getConfiguration());
        INDArray generatedWaveform;
        if (preTokenized != null && preTokenized.length > 0) {
            generatedWaveform = inferChunk(preTokenized, voice, speed);
        } else {
            String text = applyRequestPronunciationReplacements(request.getText(), request.getConfiguration(), isPhonemes);
            generatedWaveform = synthesizeWaveform(text, voice, language, speed, isPhonemes);
        }

        try (INDArray waveform = generatedWaveform) {
            Path completed = wavWriter.write(waveform, outputDirectory, request.getRunId() + ".wav");
            long sampleCount = waveform.length();
            double durationSeconds = sampleCount / (double) sampleRateHz;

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
            evidence.put("outputSamples", sampleCount);
            evidence.put("durationSeconds", durationSeconds);
            evidence.put("durationMs", Math.round(durationSeconds * 1000.0d));

            return new GeneratedAudioFile(
                    completed, PcmWavFileWriter.MEDIA_TYPE, modelId,
                    modelVersion, configurationVersion, 1.0d, evidence);
        }
    }

    @Override
    public void close() {
        inferenceLock.lock();
        try {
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
        } finally {
            inferenceLock.unlock();
        }
    }

    private static int[] extractTokenIds(Map<String, Object> opts) {
        if (opts == null) {
            return null;
        }
        Object raw = opts.get("tokenIds");
        if (raw == null) raw = opts.get("token_ids");
        if (raw == null) raw = opts.get("phonemeIds");
        if (raw == null) raw = opts.get("phoneme_ids");
        if (raw == null) {
            return null;
        }
        int[] ids;
        if (raw instanceof int[]) {
            ids = (int[]) raw;
        } else if (raw instanceof long[]) {
            long[] src = (long[]) raw;
            ids = new int[src.length];
            for (int i = 0; i < src.length; i++) {
                ids[i] = (int) src[i];
            }
        } else if (raw instanceof List<?>) {
            List<?> list = (List<?>) raw;
            ids = new int[list.size()];
            for (int i = 0; i < list.size(); i++) {
                Object item = list.get(i);
                if (item instanceof Number) {
                    ids[i] = ((Number) item).intValue();
                } else {
                    ids[i] = Integer.parseInt(String.valueOf(item).trim());
                }
            }
        } else {
            throw new IllegalArgumentException("token_ids must be a list or array of integers");
        }
        // If caller passed already pad-wrapped [0, ...ids, 0], strip outer pad tokens because
        // inferChunk wraps with [0, ...phonemeIds, 0] and indexes style by phonemeIds.length.
        if (ids.length >= 3 && ids[0] == 0 && ids[ids.length - 1] == 0) {
            return Arrays.copyOfRange(ids, 1, ids.length - 1);
        }
        return ids;
    }

    private float extractSpeed(Map<String, Object> cfg) {
        if (cfg == null || !cfg.containsKey("speed") || cfg.get("speed") == null) {
            return defaultSpeed;
        }
        Object rawSpeed = cfg.get("speed");
        if (rawSpeed instanceof Number) {
            return ((Number) rawSpeed).floatValue();
        }
        if (rawSpeed instanceof String) {
            return Float.parseFloat((String) rawSpeed);
        }
        throw new IllegalArgumentException("speed configuration must be numeric");
    }

    private String applyRequestPronunciationReplacements(String text,
                                                         Map<String, Object> opts,
                                                         boolean isPhonemes) {
        if (isPhonemes || text == null || text.isBlank() || opts == null) {
            return text;
        }
        Object raw = opts.containsKey("pronunciationReplacements")
                ? opts.get("pronunciationReplacements")
                : opts.get("pronunciation_replacements");
        Map<String, String> overrides = PronunciationReplacer.extractMap(raw);
        if (overrides.isEmpty()) {
            return text;
        }
        Object rawCase = opts.get("pronunciationCaseSensitive");
        boolean caseSensitive = rawCase instanceof Boolean ? (Boolean) rawCase
                : (rawCase instanceof String ? Boolean.parseBoolean((String) rawCase) : pronunciationReplacer.isCaseSensitive());
        Object rawMode = opts.get("pronunciationMode");
        PronunciationReplacer.ReplacementMode mode = rawMode != null
                ? PronunciationReplacer.parseMode(String.valueOf(rawMode))
                : pronunciationReplacer.getMode();
        return PronunciationReplacer.of(overrides, caseSensitive, mode).apply(text);
    }

    private static boolean extractIsPhonemes(Map<String, Object> cfg) {
        if (cfg == null || !cfg.containsKey("isPhonemes") || cfg.get("isPhonemes") == null) {
            return false;
        }
        Object rawFlag = cfg.get("isPhonemes");
        if (rawFlag instanceof Boolean) {
            return (Boolean) rawFlag;
        }
        if (rawFlag instanceof String) {
            return Boolean.parseBoolean((String) rawFlag);
        }
        return false;
    }

    private static void closeQuietly(INDArray arr) {
        if (arr != null && !arr.wasClosed()) {
            arr.close();
        }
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
        private Path graphCachePath;
        private boolean optimizeGraph = true;
        private SameDiff graph;
        private Path voicesPath;
        private KokoroVoicePack voicePack;
        private Path tokenizerPath;
        private KokoroTokenizer tokenizer;
        private KokoroPhonemizer phonemizer;
        private PronunciationReplacer pronunciationReplacer;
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

        /**
         * Optional FlatBuffers {@code .sd} cache file for caching an imported {@code .onnx} graph
         * across launches. Ignored when {@link #graph(SameDiff)} is supplied or {@link #modelPath(Path)}
         * already points to a {@code .sd} file.
         */
        public Builder graphCachePath(Path value) {
            this.graphCachePath = value;
            return this;
        }

        /**
         * Run {@code GraphOptimizer} when loading/importing the model and persist a schema-versioned
         * cache sidecar alongside {@link #graphCachePath(Path)}.
         */
        public Builder optimizeGraph(boolean value) {
            this.optimizeGraph = value;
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

        public Builder phonemizer(Phonemizer value) {
            if (value == null) {
                this.phonemizer = null;
            } else if (value instanceof KokoroPhonemizer) {
                this.phonemizer = (KokoroPhonemizer) value;
            } else {
                this.phonemizer = value::phonemize;
            }
            return this;
        }

        public Builder pronunciationReplacer(PronunciationReplacer value) {
            this.pronunciationReplacer = value;
            return this;
        }

        public Builder pronunciationReplacements(Map<String, String> replacements) {
            this.pronunciationReplacer = PronunciationReplacer.of(replacements);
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
