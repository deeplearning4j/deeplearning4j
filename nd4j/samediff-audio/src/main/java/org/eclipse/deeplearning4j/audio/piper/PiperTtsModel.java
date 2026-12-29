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

package org.eclipse.deeplearning4j.audio.piper;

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
import java.nio.file.Files;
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
 * End-to-end Piper (VITS) TTS model executing imported Piper ONNX (or SameDiff) graphs natively on ND4J.
 *
 * <p>Handles Piper's full VITS inference ABI:</p>
 * <ul>
 *   <li>Single-speaker ({@code input}, {@code input_lengths}, {@code scales}) and
 *       multi-speaker ({@code + sid}) checkpoints across x_low, low, medium, and high qualities</li>
 *   <li>Dynamic sequence length {@code T} across chunks without recompiling or leaking native buffers</li>
 *   <li>Companion {@code .onnx.json} configuration via {@link PiperVoiceConfig}</li>
 *   <li>Mixed prose + explicit IPA overrides via {@link Phonemizer#withIpaOverrides}</li>
 *   <li>Mono PCM WAV synthesis implementing {@link AudioFileGenerator}</li>
 * </ul>
 */
@Slf4j
public final class PiperTtsModel implements StreamingAudioGenerator, Closeable {

    @Getter
    private final SameDiff graph;
    @Getter
    private final PiperVoiceConfig config;
    @Getter
    private final PiperTokenizer tokenizer;
    @Getter
    private final Phonemizer phonemizer;
    @Getter
    private final PronunciationReplacer pronunciationReplacer;

    private final String inputName;
    private final String inputLengthsName;
    private final String scalesInputName;
    private final String speakerIdInputName;
    private final String outputName;
    private final int maxPhonemesPerChunk;
    @Getter
    private final int inputBucketLength;
    @Getter
    private final List<Integer> inputLengthBuckets;
    private final float interChunkPauseSeconds;
    private final PcmWavFileWriter wavWriter;
    private final String modelId;
    private final String modelVersion;
    private final String configurationVersion;
    private final ReentrantLock inferenceLock = new ReentrantLock();

    private PiperTtsModel(Builder builder) throws IOException {
        SameDiff loadedGraph = builder.graph;
        boolean ownsGraph = loadedGraph == null;
        try {
            Path modelPath = builder.modelPath;
            if (loadedGraph == null) {
                List<String> reqOuts = (builder.outputName != null && !builder.outputName.isBlank())
                        ? Collections.singletonList(builder.outputName)
                        : Collections.emptyList();
                loadedGraph = SameDiffGraphCache.loadOrImport(
                        Objects.requireNonNull(modelPath, "modelPath or graph"),
                        builder.graphCachePath,
                        builder.optimizeGraph,
                        reqOuts);
            }
            PiperVoiceConfig resolvedConfig = builder.config;
            if (resolvedConfig == null) {
                Path cfgPath = builder.configPath != null
                        ? builder.configPath
                        : (modelPath != null ? Path.of(modelPath.toAbsolutePath() + ".json") : null);
                if (cfgPath == null || !Files.isRegularFile(cfgPath)) {
                    throw new IOException("Missing Piper voice config JSON (.onnx.json): " + cfgPath);
                }
                resolvedConfig = PiperVoiceConfig.fromJsonFile(cfgPath);
            }
            if (builder.phonemeMapOverrides != null && !builder.phonemeMapOverrides.isEmpty()) {
                resolvedConfig = resolvedConfig.withPhonemeMapOverrides(builder.phonemeMapOverrides);
            }
            this.graph = loadedGraph;
            this.config = resolvedConfig;
            this.tokenizer = new PiperTokenizer(resolvedConfig);
            Phonemizer basePhonemizer = builder.phonemizer != null ? builder.phonemizer : Phonemizer.passthrough();
            this.phonemizer = Phonemizer.withIpaOverrides(basePhonemizer);
            this.pronunciationReplacer = builder.pronunciationReplacer != null
                    ? builder.pronunciationReplacer : PronunciationReplacer.empty();

            this.inputName = resolveInput(loadedGraph, builder.inputName, "input");
            this.inputLengthsName = resolveInput(loadedGraph, builder.inputLengthsName, "input_lengths");
            this.scalesInputName = resolveInput(loadedGraph, builder.scalesInputName, "scales");
            this.speakerIdInputName = resolveOptionalInput(loadedGraph, builder.speakerIdInputName, "sid");
            this.outputName = resolveOutput(loadedGraph, builder.outputName, "output", "audio", "waveform");

            this.maxPhonemesPerChunk = builder.maxPhonemesPerChunk;
            if (builder.inputBucketLength < 0) {
                throw new IllegalArgumentException("inputBucketLength must be >= 0, got: " + builder.inputBucketLength);
            }
            this.inputBucketLength = builder.inputBucketLength;
            this.inputLengthBuckets = normalizeBuckets(builder.inputLengthBuckets);
            this.interChunkPauseSeconds = builder.interChunkPauseSeconds;
            this.wavWriter = new PcmWavFileWriter(
                    resolvedConfig.getSampleRate(), builder.maxOutputSamples, builder.outOfRangeBehavior);
            this.modelId = builder.modelId;
            this.modelVersion = builder.modelVersion;
            this.configurationVersion = builder.configurationVersion;
        } catch (IOException | RuntimeException e) {
            if (ownsGraph && loadedGraph != null) {
                loadedGraph.close();
            }
            throw e;
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    public boolean supportsMultiSpeaker() {
        return speakerIdInputName != null;
    }

    @Override
    public int getSampleRateHz() {
        return config.getSampleRate();
    }

    @Override
    public void synthesizeStreaming(AudioSynthesisRequest request,
                                    BooleanSupplier cancelled,
                                    AudioChunkConsumer consumer) throws Exception {
        Objects.requireNonNull(request, "request");
        Map<String, Object> opts = request.getConfiguration();
        float speed = extractFloat(opts, "speed", 1.0f);
        float defaultLengthScale = speed > 0.0f ? config.getLengthScale() / speed : config.getLengthScale();
        float lengthScale = extractFloat(opts, "lengthScale", defaultLengthScale);
        float noiseScale = extractFloat(opts, "noiseScale", config.getNoiseScale());
        float noiseW = extractFloat(opts, "noiseW", config.getNoiseW());
        long[] preTokenized = extractTokenIds(opts);
        if (preTokenized != null && preTokenized.length > 0) {
            if (cancelled != null && cancelled.getAsBoolean()) {
                throw new IOException("Piper synthesis cancelled before execution");
            }
            Long speakerId = supportsMultiSpeaker() ? config.resolveSpeakerId(request.getVoice()) : null;
            float[] samples;
            try (INDArray segment = inferChunk(preTokenized, noiseScale, lengthScale, noiseW, speakerId)) {
                samples = segment.toFloatVector();
            }
            consumer.accept(new AudioChunk(samples, config.getSampleRate(), 0, 1, request.getText()));
            return;
        }
        boolean isPhonemes = extractBoolean(opts, "isPhonemes", false);
        String text = applyRequestPronunciationReplacements(request.getText(), opts, isPhonemes);
        synthesizeStreaming(text, request.getVoice(), request.getLanguage(),
                lengthScale, noiseScale, noiseW, isPhonemes, cancelled, consumer);
    }

    /**
     * Synthesize a mono float32 waveform from raw text (phonemized via the configured
     * {@link Phonemizer}, unless {@code phoneme_type="text"} or {@code isPhonemes} is true).
     */
    public INDArray synthesizeWaveform(String text,
                                       String speaker,
                                       String language,
                                       float lengthScale,
                                       float noiseScale,
                                       float noiseW,
                                       boolean isPhonemes) throws IOException {
        return synthesizeWaveform(text, speaker, language, lengthScale, noiseScale, noiseW, isPhonemes, () -> false);
    }

    /**
     * Synthesize a mono float32 waveform with cooperative cancellation checked between chunks.
     */
    public INDArray synthesizeWaveform(String text,
                                       String speaker,
                                       String language,
                                       float lengthScale,
                                       float noiseScale,
                                       float noiseW,
                                       boolean isPhonemes,
                                       BooleanSupplier cancelled) throws IOException {
        if (text == null || text.isBlank()) {
            throw new IllegalArgumentException("text must not be blank");
        }
        String resolvedLanguage = (language == null || language.isBlank()) ? config.getEspeakVoice() : language;
        Long speakerId = supportsMultiSpeaker() ? config.resolveSpeakerId(speaker) : null;

        String phonemes = resolvePhonemes(text, resolvedLanguage, isPhonemes);
        List<String> chunks = tokenizer.chunkPhonemes(phonemes, maxPhonemesPerChunk);
        if (chunks.isEmpty()) {
            throw new IllegalArgumentException("Input produced no valid Piper phoneme tokens: " + text);
        }

        List<INDArray> segments = new ArrayList<>(chunks.size() * 2);
        int pauseSamples = Math.round(interChunkPauseSeconds * config.getSampleRate());
        try {
            for (int i = 0; i < chunks.size(); i++) {
                if (cancelled != null && cancelled.getAsBoolean()) {
                    throw new IOException("Piper synthesis cancelled at chunk " + i + " of " + chunks.size());
                }
                long[] tokenIds = tokenizer.encodePhonemes(chunks.get(i));
                if (tokenIds.length == 0) {
                    continue;
                }
                INDArray segment = inferChunk(tokenIds, noiseScale, lengthScale, noiseW, speakerId);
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
     * Synthesize a mono float32 waveform and return a plain Java {@code float[]} PCM buffer,
     * deterministically closing all native arrays before returning.
     */
    public float[] synthesizeToPcmFloat(String text,
                                        String speaker,
                                        String language,
                                        float lengthScale,
                                        float noiseScale,
                                        float noiseW,
                                        boolean isPhonemes) throws IOException {
        return synthesizeToPcmFloat(text, speaker, language, lengthScale, noiseScale, noiseW, isPhonemes, () -> false);
    }

    /**
     * Synthesize a mono float32 waveform with cooperative cancellation and return a plain Java
     * {@code float[]} PCM buffer, deterministically closing all native arrays before returning.
     */
    public float[] synthesizeToPcmFloat(String text,
                                        String speaker,
                                        String language,
                                        float lengthScale,
                                        float noiseScale,
                                        float noiseW,
                                        boolean isPhonemes,
                                        BooleanSupplier cancelled) throws IOException {
        try (INDArray waveform = synthesizeWaveform(
                text, speaker, language, lengthScale, noiseScale, noiseW, isPhonemes, cancelled)) {
            return waveform.toFloatVector();
        }
    }

    /**
     * Release evictable native caches (session scratch, unpinned DSP plans, TAD/reuse pools)
     * without unloading model weights.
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
                                    String speaker,
                                    String language,
                                    float lengthScale,
                                    float noiseScale,
                                    float noiseW,
                                    boolean isPhonemes,
                                    AudioChunkConsumer consumer) throws IOException {
        synthesizeStreaming(text, speaker, language, lengthScale, noiseScale, noiseW, isPhonemes, () -> false, consumer);
    }

    /**
     * Synthesize text chunk-by-chunk with cooperative cancellation checked between chunks.
     */
    public void synthesizeStreaming(String text,
                                    String speaker,
                                    String language,
                                    float lengthScale,
                                    float noiseScale,
                                    float noiseW,
                                    boolean isPhonemes,
                                    BooleanSupplier cancelled,
                                    AudioChunkConsumer consumer) throws IOException {
        Objects.requireNonNull(consumer, "consumer");
        if (text == null || text.isBlank()) {
            throw new IllegalArgumentException("text must not be blank");
        }
        String resolvedLanguage = (language == null || language.isBlank()) ? config.getEspeakVoice() : language;
        Long speakerId = supportsMultiSpeaker() ? config.resolveSpeakerId(speaker) : null;

        String phonemes = resolvePhonemes(text, resolvedLanguage, isPhonemes);
        List<String> rawChunks = tokenizer.chunkPhonemes(phonemes, maxPhonemesPerChunk);
        List<String> validChunks = new ArrayList<>(rawChunks.size());
        List<long[]> encodedChunks = new ArrayList<>(rawChunks.size());
        for (String chunk : rawChunks) {
            long[] ids = tokenizer.encodePhonemes(chunk);
            if (ids.length > 0) {
                validChunks.add(chunk);
                encodedChunks.add(ids);
            }
        }
        if (validChunks.isEmpty()) {
            throw new IllegalArgumentException("Input produced no valid Piper phoneme tokens: " + text);
        }

        int sampleRate = config.getSampleRate();
        int pauseSamples = Math.round(interChunkPauseSeconds * sampleRate);
        int totalChunks = validChunks.size();
        for (int i = 0; i < totalChunks; i++) {
            if (cancelled != null && cancelled.getAsBoolean()) {
                throw new IOException("Piper synthesis cancelled at chunk " + i + " of " + totalChunks);
            }
            float[] samples;
            try (INDArray segment = inferChunk(encodedChunks.get(i), noiseScale, lengthScale, noiseW, speakerId)) {
                samples = segment.toFloatVector();
            }
            if (i + 1 < totalChunks && pauseSamples > 0) {
                samples = Arrays.copyOf(samples, samples.length + pauseSamples);
            }
            consumer.accept(new AudioChunk(samples, sampleRate, i, totalChunks, validChunks.get(i)));
        }
    }

    private String resolvePhonemes(String text, String resolvedLanguage, boolean isPhonemes) throws IOException {
        if (isPhonemes) {
            return text;
        }
        String preprocessed = pronunciationReplacer.isEmpty() ? text : pronunciationReplacer.apply(text);
        if ("text".equalsIgnoreCase(config.getPhonemeType())) {
            return preprocessed;
        }
        return phonemizer.phonemize(preprocessed, resolvedLanguage);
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
        boolean caseSensitive = extractBoolean(opts, "pronunciationCaseSensitive",
                pronunciationReplacer.isCaseSensitive());
        Object rawMode = opts.get("pronunciationMode");
        PronunciationReplacer.ReplacementMode mode = rawMode != null
                ? PronunciationReplacer.parseMode(String.valueOf(rawMode))
                : pronunciationReplacer.getMode();
        return PronunciationReplacer.of(overrides, caseSensitive, mode).apply(text);
    }

    /**
     * Synthesize directly from pre-encoded Piper {@code int64} token IDs (including BOS/PAD/EOS).
     * When {@code getInputBucketLength()} is positive, pads {@code tokenIds} up to the smallest
     * multiple of {@code inputBucketLength} while passing the unpadded token count as
     * {@code input_lengths} so VITS masks out trailing pad tokens and DSP reuses a single frozen plan.
     */
    public INDArray inferChunk(long[] tokenIds,
                               float noiseScale,
                               float lengthScale,
                               float noiseW,
                               Long speakerId) {
        Objects.requireNonNull(tokenIds, "tokenIds");
        if (tokenIds.length == 0) {
            throw new IllegalArgumentException("tokenIds must not be empty");
        }
        int actualLength = tokenIds.length;
        long[] effectiveTokens = padToBucket(tokenIds, actualLength, inputLengthBuckets, inputBucketLength);
        return inferChunk(effectiveTokens, actualLength, noiseScale, lengthScale, noiseW, speakerId);
    }

    /**
     * Synthesize from (optionally pre-padded) Piper {@code int64} token IDs with an explicit
     * unpadded {@code actualLength} passed to the VITS {@code input_lengths} placeholder.
     * Thread-safe across concurrent callers on the same {@link PiperTtsModel} instance; all
     * temporary native arrays are closed before returning the caller-owned mono FLOAT32 waveform.
     */
    public INDArray inferChunk(long[] tokenIds,
                               int actualLength,
                               float noiseScale,
                               float lengthScale,
                               float noiseW,
                               Long speakerId) {
        Objects.requireNonNull(tokenIds, "tokenIds");
        if (tokenIds.length == 0) {
            throw new IllegalArgumentException("tokenIds must not be empty");
        }
        if (actualLength <= 0 || actualLength > tokenIds.length) {
            throw new IllegalArgumentException(
                    "actualLength must be in [1, " + tokenIds.length + "], got: " + actualLength);
        }
        if (!Float.isFinite(lengthScale) || lengthScale <= 0.0f) {
            throw new IllegalArgumentException("lengthScale must be finite and positive, got: " + lengthScale);
        }

        inferenceLock.lock();
        INDArray rawInput = null;
        INDArray input = null;
        INDArray inputLengths = null;
        INDArray scales = null;
        INDArray sid = null;
        Map<String, INDArray> outputs = null;
        try {
            rawInput = Nd4j.createFromArray(tokenIds);
            input = rawInput.reshape(1, tokenIds.length);
            inputLengths = Nd4j.createFromArray(new long[]{actualLength});
            scales = Nd4j.createFromArray(new float[]{noiseScale, lengthScale, noiseW});

            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            placeholders.put(inputName, input);
            placeholders.put(inputLengthsName, inputLengths);
            placeholders.put(scalesInputName, scales);
            if (speakerIdInputName != null) {
                long resolvedSid = speakerId != null ? speakerId : 0L;
                sid = Nd4j.createFromArray(new long[]{resolvedSid});
                placeholders.put(speakerIdInputName, sid);
            }

            outputs = graph.output(placeholders, outputName);
            INDArray rawWaveform = Objects.requireNonNull(
                    outputs.get(outputName),
                    "Piper graph returned no output for '" + outputName + "'");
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
            closeQuietly(sid);
            closeQuietly(scales);
            closeQuietly(inputLengths);
            closeQuietly(input);
            closeQuietly(rawInput);
            inferenceLock.unlock();
        }
    }

    /**
     * Convenience overload using the voice config's default inference scales.
     */
    public INDArray inferChunk(long[] tokenIds, Long speakerId) {
        return inferChunk(tokenIds, config.getNoiseScale(), config.getLengthScale(), config.getNoiseW(), speakerId);
    }

    /**
     * Convenience overload using explicit {@code actualLength} and the voice config's default inference scales.
     */
    public INDArray inferChunk(long[] tokenIds, int actualLength, Long speakerId) {
        return inferChunk(tokenIds, actualLength, config.getNoiseScale(), config.getLengthScale(), config.getNoiseW(), speakerId);
    }

    private long[] padToBucket(long[] tokenIds, int actualLength, List<Integer> buckets, int bucketLength) {
        int targetLength = resolveBucketLength(actualLength, buckets, bucketLength);
        if (targetLength <= tokenIds.length) {
            return tokenIds;
        }
        long[] padded = Arrays.copyOf(tokenIds, targetLength);
        long padId = tokenizer.getPadTokenId();
        if (padId != 0L) {
            Arrays.fill(padded, tokenIds.length, targetLength, padId);
        }
        return padded;
    }

    /**
     * Resolve the padded token length for an input of {@code actualLength} tokens.
     *
     * <p>When explicit {@code buckets} are configured (e.g. {@code [128, 256]}), selects the
     * smallest bucket {@code >= actualLength}; when {@code actualLength} exceeds the largest
     * configured bucket, snaps upward to the next ceiling step above that bucket (step equals
     * the gap between the last two buckets, or the single bucket size, e.g. {@code 256 -> 384 -> 512})
     * so long sentences still hit a small bounded set of DSP shape buckets instead of triggering
     * cold plans on every unique length. Otherwise, when {@code bucketLength > 0}, rounds up
     * to the smallest multiple of {@code bucketLength}.</p>
     */
    static int resolveBucketLength(int actualLength, List<Integer> buckets, int bucketLength) {
        if (buckets != null && !buckets.isEmpty()) {
            for (int b : buckets) {
                if (b >= actualLength) {
                    return b;
                }
            }
            int maxBucket = buckets.get(buckets.size() - 1);
            int step = buckets.size() >= 2
                    ? Math.max(1, maxBucket - buckets.get(buckets.size() - 2))
                    : maxBucket;
            int overflow = actualLength - maxBucket;
            int steps = (overflow + step - 1) / step;
            return maxBucket + steps * step;
        }
        if (bucketLength > 0) {
            int multiples = (actualLength + bucketLength - 1) / bucketLength;
            return multiples * bucketLength;
        }
        return actualLength;
    }

    private static List<Integer> normalizeBuckets(List<Integer> raw) {
        if (raw == null || raw.isEmpty()) {
            return Collections.emptyList();
        }
        List<Integer> sorted = new ArrayList<>();
        for (Integer b : raw) {
            if (b == null || b <= 0) {
                throw new IllegalArgumentException("inputLengthBuckets entries must be > 0, got: " + b);
            }
            if (!sorted.contains(b)) {
                sorted.add(b);
            }
        }
        Collections.sort(sorted);
        return Collections.unmodifiableList(sorted);
    }

    @Override
    public GeneratedAudioFile generate(AudioSynthesisRequest request, Path outputDirectory) throws Exception {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(outputDirectory, "outputDirectory");

        Map<String, Object> opts = request.getConfiguration();
        float speed = extractFloat(opts, "speed", 1.0f);
        float defaultLengthScale = speed > 0.0f ? config.getLengthScale() / speed : config.getLengthScale();
        float lengthScale = extractFloat(opts, "lengthScale", defaultLengthScale);
        float noiseScale = extractFloat(opts, "noiseScale", config.getNoiseScale());
        float noiseW = extractFloat(opts, "noiseW", config.getNoiseW());
        boolean isPhonemes = extractBoolean(opts, "isPhonemes", false);
        String speaker = request.getVoice();
        long[] preTokenized = extractTokenIds(opts);
        INDArray generatedWaveform;
        if (preTokenized != null && preTokenized.length > 0) {
            Long speakerId = supportsMultiSpeaker() ? config.resolveSpeakerId(speaker) : null;
            generatedWaveform = inferChunk(preTokenized, noiseScale, lengthScale, noiseW, speakerId);
        } else {
            String text = applyRequestPronunciationReplacements(request.getText(), opts, isPhonemes);
            generatedWaveform = synthesizeWaveform(
                    text, speaker, request.getLanguage(),
                    lengthScale, noiseScale, noiseW, isPhonemes);
        }

        try (INDArray waveform = generatedWaveform) {
            Path completedFile = wavWriter.write(waveform, outputDirectory, request.getRunId() + ".wav");
            long sampleCount = waveform.length();
            double durationSeconds = sampleCount / (double) config.getSampleRate();

            Map<String, Object> metadata = new LinkedHashMap<>();
            metadata.put("generator", "piper_tts");
            metadata.put("sampleRateHz", config.getSampleRate());
            metadata.put("channels", 1);
            metadata.put("sampleFormat", PcmWavFileWriter.SAMPLE_FORMAT);
            metadata.put("outputSamples", sampleCount);
            metadata.put("durationSeconds", durationSeconds);
            metadata.put("durationMs", Math.round(durationSeconds * 1000.0));
            metadata.put("lengthScale", lengthScale);
            metadata.put("noiseScale", noiseScale);
            metadata.put("noiseW", noiseW);
            if (speaker != null && !speaker.isBlank()) {
                metadata.put("speaker", speaker);
            }
            return new GeneratedAudioFile(
                    completedFile,
                    PcmWavFileWriter.MEDIA_TYPE,
                    modelId,
                    modelVersion,
                    configurationVersion,
                    1.0d,
                    Collections.unmodifiableMap(metadata));
        }
    }

    @Override
    public void close() {
        inferenceLock.lock();
        try {
            graph.close();
        } finally {
            inferenceLock.unlock();
        }
    }

    private static void closeQuietly(INDArray arr) {
        if (arr != null && !arr.wasClosed()) {
            arr.close();
        }
    }

    private static String resolveInput(SameDiff sd, String explicit, String... candidates) {
        if (explicit != null && !explicit.isBlank()) {
            if (!sd.hasVariable(explicit) || !sd.getVariable(explicit).isPlaceHolder()) {
                throw new IllegalArgumentException(
                        "Piper graph does not contain placeholder input variable '" + explicit
                                + "'; available inputs: " + sd.inputs());
            }
            return explicit;
        }
        for (String c : candidates) {
            if (sd.hasVariable(c) && sd.getVariable(c).isPlaceHolder()) {
                return c;
            }
        }
        throw new IllegalArgumentException("Could not resolve Piper graph input among " + List.of(candidates)
                + "; available inputs: " + sd.inputs());
    }

    private static String resolveOptionalInput(SameDiff sd, String explicit, String... candidates) {
        if (explicit != null && !explicit.isBlank()) {
            return (sd.hasVariable(explicit) && sd.getVariable(explicit).isPlaceHolder()) ? explicit : null;
        }
        for (String c : candidates) {
            if (sd.hasVariable(c) && sd.getVariable(c).isPlaceHolder()) {
                return c;
            }
        }
        return null;
    }

    private static String resolveOutput(SameDiff sd, String explicit, String... candidates) {
        if (explicit != null && !explicit.isBlank()) {
            if (!sd.hasVariable(explicit)) {
                throw new IllegalArgumentException("Piper graph does not contain output variable '" + explicit + "'");
            }
            return explicit;
        }
        for (String c : candidates) {
            if (sd.hasVariable(c)) {
                return c;
            }
        }
        List<String> outputs = sd.outputs();
        if (outputs != null && !outputs.isEmpty()) {
            return outputs.get(0);
        }
        throw new IllegalArgumentException("Could not resolve Piper waveform output variable");
    }

    private static long[] extractTokenIds(Map<String, Object> opts) {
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
        if (raw instanceof long[]) {
            return (long[]) raw;
        }
        if (raw instanceof int[]) {
            int[] src = (int[]) raw;
            long[] dst = new long[src.length];
            for (int i = 0; i < src.length; i++) {
                dst[i] = src[i];
            }
            return dst;
        }
        if (raw instanceof List<?>) {
            List<?> list = (List<?>) raw;
            long[] dst = new long[list.size()];
            for (int i = 0; i < list.size(); i++) {
                Object item = list.get(i);
                if (item instanceof Number) {
                    dst[i] = ((Number) item).longValue();
                } else {
                    dst[i] = Long.parseLong(String.valueOf(item).trim());
                }
            }
            return dst;
        }
        throw new IllegalArgumentException("token_ids must be a list or array of integers");
    }

    private static float extractFloat(Map<String, Object> opts, String key, float defaultValue) {
        if (opts == null || !opts.containsKey(key) || opts.get(key) == null) {
            return defaultValue;
        }
        Object v = opts.get(key);
        if (v instanceof Number) {
            return ((Number) v).floatValue();
        }
        return Float.parseFloat(v.toString());
    }

    private static boolean extractBoolean(Map<String, Object> opts, String key, boolean defaultValue) {
        if (opts == null || !opts.containsKey(key) || opts.get(key) == null) {
            return defaultValue;
        }
        Object v = opts.get(key);
        if (v instanceof Boolean) {
            return (Boolean) v;
        }
        return Boolean.parseBoolean(v.toString());
    }

    public static final class Builder {
        private Path modelPath;
        private Path graphCachePath;
        private SameDiff graph;
        private Path configPath;
        private PiperVoiceConfig config;
        private Phonemizer phonemizer;
        private PronunciationReplacer pronunciationReplacer;
        private Map<String, List<String>> phonemeMapOverrides;
        private String inputName;
        private String inputLengthsName;
        private String scalesInputName;
        private String speakerIdInputName;
        private String outputName;
        private boolean optimizeGraph = true;
        private int maxPhonemesPerChunk = PiperTokenizer.DEFAULT_MAX_PHONEMES_PER_CHUNK;
        private int inputBucketLength = 0;
        private List<Integer> inputLengthBuckets = Collections.emptyList();
        private float interChunkPauseSeconds = 0.08f;
        private long maxOutputSamples = 22_050L * 300L;
        private PcmWavFileWriter.OutOfRangeBehavior outOfRangeBehavior = PcmWavFileWriter.OutOfRangeBehavior.CLAMP;
        private String modelId = "piper-vits";
        private String modelVersion = "1.0";
        private String configurationVersion = "1";

        public Builder modelPath(Path modelPath) {
            this.modelPath = modelPath;
            return this;
        }

        /**
         * Optional FlatBuffers {@code .sd} cache file for caching an imported {@code .onnx} graph
         * across launches. Ignored when {@link #graph(SameDiff)} is supplied or {@link #modelPath(Path)}
         * already points to a {@code .sd} file.
         */
        public Builder graphCachePath(Path graphCachePath) {
            this.graphCachePath = graphCachePath;
            return this;
        }

        /**
         * Run {@code GraphOptimizer} when loading/importing the model and persist a schema-versioned
         * cache sidecar alongside {@link #graphCachePath(Path)}. Defaults to {@code true} so Piper
         * fuses all 36 decomposed LayerNorm blocks, folds FFN Pad-&gt;Conv1D ops, and fuses DeConv2D bias.
         */
        public Builder optimizeGraph(boolean optimizeGraph) {
            this.optimizeGraph = optimizeGraph;
            return this;
        }

        public Builder graph(SameDiff graph) {
            this.graph = graph;
            return this;
        }

        public Builder configPath(Path configPath) {
            this.configPath = configPath;
            return this;
        }

        public Builder config(PiperVoiceConfig config) {
            this.config = config;
            return this;
        }

        public Builder phonemizer(Phonemizer phonemizer) {
            this.phonemizer = phonemizer;
            return this;
        }

        public Builder pronunciationReplacer(PronunciationReplacer pronunciationReplacer) {
            this.pronunciationReplacer = pronunciationReplacer;
            return this;
        }

        public Builder pronunciationReplacements(Map<String, String> replacements) {
            this.pronunciationReplacer = PronunciationReplacer.of(replacements);
            return this;
        }

        public Builder phonemeMapOverrides(Map<String, List<String>> phonemeMapOverrides) {
            this.phonemeMapOverrides = phonemeMapOverrides;
            return this;
        }

        public Builder inputName(String inputName) {
            this.inputName = inputName;
            return this;
        }

        public Builder inputLengthsName(String inputLengthsName) {
            this.inputLengthsName = inputLengthsName;
            return this;
        }

        public Builder scalesInputName(String scalesInputName) {
            this.scalesInputName = scalesInputName;
            return this;
        }

        public Builder speakerIdInputName(String speakerIdInputName) {
            this.speakerIdInputName = speakerIdInputName;
            return this;
        }

        public Builder outputName(String outputName) {
            this.outputName = outputName;
            return this;
        }

        public Builder maxPhonemesPerChunk(int maxPhonemesPerChunk) {
            this.maxPhonemesPerChunk = maxPhonemesPerChunk;
            return this;
        }

        /**
         * Optional fixed token-length bucket (e.g. {@code 256}) for padding {@code input} up to
         * {@code inputBucketLength} whenever {@code tokenIds.length <= inputBucketLength}, while
         * passing the true unpadded token count as {@code input_lengths}. Sentences longer than
         * {@code inputBucketLength} fall back cleanly to their exact token length without rounding
         * up to a larger multiple. Set to {@code 0} (default) to disable padding.
         */
        public Builder inputBucketLength(int inputBucketLength) {
            if (inputBucketLength < 0) {
                throw new IllegalArgumentException("inputBucketLength must be >= 0, got: " + inputBucketLength);
            }
            this.inputBucketLength = inputBucketLength;
            return this;
        }

        /**
         * Alias for {@link #inputBucketLength(int)} to pad {@code input} to a fixed token bucket
         * while passing the true unpadded length in {@code input_lengths}.
         */
        public Builder padToBucketLength(int bucketLength) {
            return inputBucketLength(bucketLength);
        }

        /**
         * Explicit token-length buckets (e.g. {@code 128, 256}) for eliminating DSP shape-change
         * plan rebuilds across variable-length sentences. Picks the smallest bucket {@code >= len},
         * falling back to exact length if longer than the largest bucket.
         */
        public Builder inputLengthBuckets(int... buckets) {
            if (buckets == null || buckets.length == 0) {
                this.inputLengthBuckets = Collections.emptyList();
                return this;
            }
            List<Integer> list = new ArrayList<>(buckets.length);
            for (int b : buckets) {
                if (b <= 0) {
                    throw new IllegalArgumentException("inputLengthBuckets entries must be > 0, got: " + b);
                }
                list.add(b);
            }
            this.inputLengthBuckets = list;
            return this;
        }

        /**
         * Explicit token-length buckets list (e.g. {@code List.of(128, 256)}).
         */
        public Builder inputLengthBuckets(List<Integer> buckets) {
            this.inputLengthBuckets = buckets == null ? Collections.emptyList() : new ArrayList<>(buckets);
            return this;
        }

        public Builder interChunkPauseSeconds(float interChunkPauseSeconds) {
            this.interChunkPauseSeconds = interChunkPauseSeconds;
            return this;
        }

        public Builder maxOutputSamples(long maxOutputSamples) {
            this.maxOutputSamples = maxOutputSamples;
            return this;
        }

        public Builder outOfRangeBehavior(PcmWavFileWriter.OutOfRangeBehavior outOfRangeBehavior) {
            this.outOfRangeBehavior = Objects.requireNonNull(outOfRangeBehavior, "outOfRangeBehavior");
            return this;
        }

        public Builder modelId(String modelId) {
            this.modelId = Objects.requireNonNull(modelId, "modelId");
            return this;
        }

        public Builder modelVersion(String modelVersion) {
            this.modelVersion = Objects.requireNonNull(modelVersion, "modelVersion");
            return this;
        }

        public Builder configurationVersion(String configurationVersion) {
            this.configurationVersion = Objects.requireNonNull(configurationVersion, "configurationVersion");
            return this;
        }

        public PiperTtsModel build() throws IOException {
            return new PiperTtsModel(this);
        }
    }
}
