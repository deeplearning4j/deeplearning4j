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

import onnx.Onnx;
import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.audio.io.AudioLoader;
import org.eclipse.deeplearning4j.audio.kokoro.KokoroPhonemizer;
import org.eclipse.deeplearning4j.audio.synthesis.AudioChunk;
import org.eclipse.deeplearning4j.audio.synthesis.AudioSynthesisRequest;
import org.eclipse.deeplearning4j.audio.synthesis.GeneratedAudioFile;
import org.eclipse.deeplearning4j.audio.synthesis.Phonemizer;
import org.eclipse.deeplearning4j.audio.synthesis.PronunciationReplacer;
import org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.onnx.OnnxTensorUtils;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit, synthetic ONNX, and real Piper VITS ONNX import &amp; SameDiff execution tests.
 *
 * <p>Covers single-speaker and multi-speaker Piper models across quality tiers (x_low, low,
 * medium, high), dynamic sequence lengths without recompilation, IPA override phonemization,
 * WAV export, and multi-chunk native memory hygiene.</p>
 */
@Tag(TagNames.ONNX)
public class PiperTtsTest {

    @TempDir
    Path tempDir;

    private static PiperVoiceConfig minimalConfig(boolean multiSpeaker) {
        Map<String, int[]> pidMap = new LinkedHashMap<>();
        pidMap.put("_", new int[]{0});
        pidMap.put("^", new int[]{1});
        pidMap.put("$", new int[]{2});
        pidMap.put(" ", new int[]{3});
        pidMap.put(".", new int[]{10});
        pidMap.put("h", new int[]{20});
        pidMap.put("ə", new int[]{59});
        pidMap.put("l", new int[]{24});
        pidMap.put("o", new int[]{27});
        pidMap.put("ʊ", new int[]{110});
        pidMap.put("w", new int[]{35});
        pidMap.put("d", new int[]{17});
        pidMap.put("ˈ", new int[]{120});
        Map<String, Long> sids = multiSpeaker ? Map.of("alice", 0L, "bob", 1L) : Map.of();
        return new PiperVoiceConfig(
                22_050, "medium", "en-us", "espeak", multiSpeaker ? 2 : 1,
                0.667f, 1.0f, 0.8f, Map.of(), pidMap, sids);
    }

    @Test
    void testPiperTokenizerInterleavingAndChunking() {
        PiperVoiceConfig cfg = minimalConfig(false);
        PiperTokenizer tok = new PiperTokenizer(cfg);

        long[] ids = tok.encodePhonemes("hlo");
        // [BOS=1, PAD=0, h=20, PAD=0, l=24, PAD=0, o=27, PAD=0, EOS=2]
        assertArrayEquals(new long[]{1, 0, 20, 0, 24, 0, 27, 0, 2}, ids);

        List<String> chunks = tok.chunkPhonemes("hlo. hlo. hlo.", 6);
        assertEquals(3, chunks.size());
    }

    @Test
    void testPiperTokenizerGreedyLongestMatchDiphthongsAndMultiCharKeys() {
        Map<String, int[]> pidMap = new LinkedHashMap<>();
        pidMap.put("_", new int[]{0});
        pidMap.put("^", new int[]{1});
        pidMap.put("$", new int[]{2});
        pidMap.put(" ", new int[]{3});
        pidMap.put("a", new int[]{14});
        pidMap.put("e", new int[]{18});
        pidMap.put("o", new int[]{27});
        pidMap.put("t", new int[]{32});
        pidMap.put("ɪ", new int[]{74});
        pidMap.put("ʊ", new int[]{110});
        pidMap.put("ɔ", new int[]{54});
        pidMap.put("ʃ", new int[]{96});
        // Multi-char diphthongs (e.g. en_GB-cori-medium) & affricate
        pidMap.put("aɪ", new int[]{135});
        pidMap.put("aʊ", new int[]{136});
        pidMap.put("ɔɪ", new int[]{137});
        pidMap.put("eɪ", new int[]{138});
        pidMap.put("oʊ", new int[]{139});
        pidMap.put("tʃ", new int[]{140});

        Map<String, List<String>> pMap = Map.of("dʒ", List.of("tʃ"));
        PiperVoiceConfig cfg = new PiperVoiceConfig(
                22_050, "medium", "en-gb", "espeak", 1,
                0.667f, 1.0f, 0.8f, pMap, pidMap, Map.of());
        PiperTokenizer tok = new PiperTokenizer(cfg);

        // Greedy longest-match must pick multi-char diphthong keys over single-char keys
        long[] ids = tok.encodePhonemes("aɪ aʊ ɔɪ eɪ oʊ tʃ dʒ at");
        assertArrayEquals(
                new long[]{
                        1, 0,
                        135, 0, 3, 0,
                        136, 0, 3, 0,
                        137, 0, 3, 0,
                        138, 0, 3, 0,
                        139, 0, 3, 0,
                        140, 0, 3, 0,
                        140, 0, 3, 0,
                        14, 0, 32, 0,
                        2
                },
                ids);

        // chunkPhonemes counts each diphthong as 1 phoneme and never splits a multi-char symbol
        List<String> chunks = tok.chunkPhonemes("aɪaʊɔɪ", 2);
        assertEquals(List.of("aɪaʊ", "ɔɪ"), chunks);
    }

    @Test
    void testIpaOverridePhonemizerMixedProseAndGlossary() throws Exception {
        KokoroPhonemizer base = (text, lang) -> "BASE(" + text + ")";
        KokoroPhonemizer wrapped = KokoroPhonemizer.withIpaOverrides(base);

        String result = wrapped.phonemize("Hello [Seoyoon](/sʌ.juːn/) from [[mu.ɾim]] today.", "en-us");
        assertEquals("BASE(Hello) sʌ.juːn BASE(from) mu.ɾim BASE(today.)", result);
    }

    @Test
    void testPiperSyntheticOnnxSingleAndMultiSpeaker() throws Exception {
        Path singlePath = writeSyntheticPiperOnnx("synthetic_piper_single.onnx", false);
        Path multiPath = writeSyntheticPiperOnnx("synthetic_piper_multi.onnx", true);

        try (PiperTtsModel single = PiperTtsModel.builder()
                .modelPath(singlePath)
                .config(minimalConfig(false))
                .phonemizer(KokoroPhonemizer.passthrough())
                .build()) {
            assertFalse(single.supportsMultiSpeaker());
            GeneratedAudioFile wav = single.generate(
                    new AudioSynthesisRequest(UUID.randomUUID(), "həloʊ", "", "en-us",
                            Map.of("isPhonemes", true)),
                    tempDir);
            assertTrue(Files.isRegularFile(wav.getCompletedFile()));
            assertEquals(22_050, AudioLoader.getSampleRate(wav.getCompletedFile().toFile()));

            // Dynamic sequence length on same graph
            long[] shortIds = single.getTokenizer().encodePhonemes("hl");
            long[] longIds = single.getTokenizer().encodePhonemes("həloʊ wəld.");
            try (INDArray w1 = single.inferChunk(shortIds, null);
                 INDArray w2 = single.inferChunk(longIds, null)) {
                assertTrue(w2.length() > w1.length());
                assertFalse(w1.isNaN().any());
                assertFalse(w2.isNaN().any());
            }

            // Cooperative cancellation
            AtomicBoolean cancelled = new AtomicBoolean(true);
            assertThrows(IOException.class, () -> single.synthesizeWaveform(
                    "həloʊ", null, "en-us", 1.0f, 0.667f, 0.8f, true, cancelled::get));
        }

        try (PiperTtsModel multi = PiperTtsModel.builder()
                .modelPath(multiPath)
                .config(minimalConfig(true))
                .phonemizer(KokoroPhonemizer.passthrough())
                .build()) {
            assertTrue(multi.supportsMultiSpeaker());
            long[] ids = multi.getTokenizer().encodePhonemes("həloʊ");
            // Different speaker IDs should produce distinct waveforms
            try (INDArray w0 = multi.inferChunk(ids, 0L);
                 INDArray w1 = multi.inferChunk(ids, 1L)) {
                assertEquals(w0.length(), w1.length());
                assertFalse(w0.isNaN().any());
                assertFalse(w1.isNaN().any());
                double diff = w0.sub(w1).amaxNumber().doubleValue();
                assertTrue(diff > 1e-4, "Different speaker IDs should produce distinct waveforms");
            }
        }
    }

    @Test
    void testPiperPronunciationReplacementsAndPhonemeMapOverrides() throws Exception {
        // 1. Dictionary matching: spoken-form text, /IPA/ -> [[IPA]], word boundaries, longest-match, preserve existing [[...]]
        PronunciationReplacer replacer = PronunciationReplacer.of(Map.of(
                "Kompile", "/həloʊ/",
                "SQL", "hlo",
                "API", "lo"));
        assertEquals("[[həloʊ]] runs rapid hlo, keeping [[hlo]]!",
                replacer.apply("Kompile runs rapid SQL, keeping [[hlo]]!"));

        // 2. Punctuation spacing with Phonemizer.withIpaOverrides
        Phonemizer ipaPh = Phonemizer.withIpaOverrides((text, lang) -> text.toLowerCase());
        assertEquals("hi həloʊ, friend!", ipaPh.phonemize("Hi [[həloʊ]], friend!", "en-us"));

        // 3. PiperVoiceConfig.withPhonemeMapOverrides remaps phoneme symbols at tokenization time
        PiperVoiceConfig baseCfg = minimalConfig(false);
        PiperVoiceConfig overriddenCfg = baseCfg.withPhonemeMapOverrides(Map.of("x", List.of("h", "l")));
        PiperTokenizer tok = new PiperTokenizer(overriddenCfg);
        assertArrayEquals(tok.encodePhonemes("hl"), tok.encodePhonemes("x"));

        // 4. End-to-end PiperTtsModel with model-level + per-request pronunciation replacements
        Path singlePath = writeSyntheticPiperOnnx("synthetic_piper_pron.onnx", false);
        List<String> observedPhonemizerInputs = new ArrayList<>();
        Phonemizer trackingPhonemizer = (text, lang) -> {
            observedPhonemizerInputs.add(text);
            return text;
        };
        try (PiperTtsModel model = PiperTtsModel.builder()
                .modelPath(singlePath)
                .config(baseCfg)
                .phonemizer(trackingPhonemizer)
                .pronunciationReplacer(replacer)
                .phonemeMapOverrides(Map.of("x", List.of("h", "l")))
                .build()) {
            // Model-level IPA replacement ("Kompile" -> "[[həloʊ]]") bypasses trackingPhonemizer for that span
            List<AudioChunk> chunks = new ArrayList<>();
            model.synthesizeStreaming(
                    new AudioSynthesisRequest(
                            UUID.randomUUID(),
                            "Kompile x",
                            "default",
                            "en-us",
                            Map.of("pronunciationReplacements", Map.of("CUDA", "/hlo/"))),
                    () -> false,
                    chunks::add);
            assertFalse(chunks.isEmpty());
            assertTrue(observedPhonemizerInputs.contains("x"),
                    "Non-IPA prose should pass through phonemizer while [[həloʊ]] bypasses it: " + observedPhonemizerInputs);
            assertFalse(observedPhonemizerInputs.stream().anyMatch(s -> s.contains("Kompile")),
                    "Replaced term must not reach base phonemizer: " + observedPhonemizerInputs);

            // Option 2: Pre-tokenized int64[] token_ids bypass phonemizer and tokenizer completely
            observedPhonemizerInputs.clear();
            long[] preTokenIds = model.getTokenizer().encodePhonemes("hlo");
            List<AudioChunk> preTokChunks = new ArrayList<>();
            model.synthesizeStreaming(
                    new AudioSynthesisRequest(
                            UUID.randomUUID(),
                            "",
                            "default",
                            "en-us",
                            Map.of("token_ids", preTokenIds)),
                    () -> false,
                    preTokChunks::add);
            assertEquals(1, preTokChunks.size());
            assertTrue(preTokChunks.get(0).getSampleCount() > 0);
            assertTrue(observedPhonemizerInputs.isEmpty(),
                    "Pre-tokenized token_ids must bypass phonemizer completely");
        }
    }

    @Test
    void testPiperStreamingTextModeGraphCacheAndConcurrency() throws Exception {
        Path singlePath = writeSyntheticPiperOnnx("synthetic_piper_features.onnx", false);
        Path cachePath = tempDir.resolve("cache").resolve("synthetic_piper.sd");

        PiperVoiceConfig baseCfg = minimalConfig(false);
        PiperVoiceConfig textModeCfg = new PiperVoiceConfig(
                16_000, "low", "en-us", "text", 1,
                baseCfg.getNoiseScale(), baseCfg.getLengthScale(), baseCfg.getNoiseW(),
                baseCfg.getPhonemeMap(), baseCfg.getPhonemeIdMap(), baseCfg.getSpeakerIdMap());

        // phoneme_type="text" must bypass external phonemizer automatically
        Phonemizer mustNotBeCalled = (text, lang) -> {
            throw new AssertionError("Phonemizer must not be called for phoneme_type=text");
        };

        try (PiperTtsModel model = PiperTtsModel.builder()
                .modelPath(singlePath)
                .graphCachePath(cachePath)
                .config(textModeCfg)
                .phonemizer(mustNotBeCalled)
                .maxPhonemesPerChunk(6)
                .interChunkPauseSeconds(0.01f)
                .build()) {
            assertTrue(Files.isRegularFile(cachePath) && Files.size(cachePath) > 0L,
                    "Expected imported Piper SameDiff graph cache file to be saved");

            String text = "hlo. hlo. hlo.";
            List<AudioChunk> chunks = new ArrayList<>();
            model.synthesizeStreaming(text, null, "en-us", 1.0f, 0.667f, 0.8f, false, chunks::add);
            assertEquals(3, chunks.size());

            long streamedSamples = 0L;
            for (int i = 0; i < chunks.size(); i++) {
                AudioChunk chunk = chunks.get(i);
                assertEquals(i, chunk.getChunkIndex());
                assertEquals(3, chunk.getTotalChunks());
                assertEquals(i == 2, chunk.isLastChunk());
                assertEquals(16_000, chunk.getSampleRateHz());
                assertEquals(chunk.getSampleCount() * 2, chunk.toPcm16Le().length);
                AudioChunk up = chunk.resample(24_000);
                assertEquals(24_000, up.getSampleRateHz());
                assertTrue(up.getSampleCount() > chunk.getSampleCount());
                streamedSamples += chunk.getSampleCount();
            }
            try (INDArray full = model.synthesizeWaveform(text, null, "en-us", 1.0f, 0.667f, 0.8f, false)) {
                assertEquals(full.length(), streamedSamples);
            }

            // Cooperative cancellation in streaming mode
            AtomicBoolean cancelled = new AtomicBoolean(true);
            assertThrows(IOException.class, () -> model.synthesizeStreaming(
                    text, null, "en-us", 1.0f, 0.667f, 0.8f, false, cancelled::get, c -> { }));

            // Thread safety across concurrent inferChunk calls
            ExecutorService pool = Executors.newFixedThreadPool(4);
            try {
                long[] ids = model.getTokenizer().encodePhonemes("hlo");
                List<Future<Long>> futures = new ArrayList<>();
                for (int i = 0; i < 8; i++) {
                    futures.add(pool.submit(() -> {
                        try (INDArray w = model.inferChunk(ids, null)) {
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

        // Warm reload directly from cached .sd graph
        try (PiperTtsModel reloaded = PiperTtsModel.builder()
                .modelPath(singlePath)
                .graphCachePath(cachePath)
                .config(textModeCfg)
                .phonemizer(Phonemizer.passthrough())
                .build()) {
            try (INDArray w = reloaded.synthesizeWaveform("hlo", null, "en-us", 1.0f, 0.667f, 0.8f, false)) {
                assertTrue(w.length() > 0L);
                assertFalse(w.isNaN().any());
            }
        }
    }

    @Test
    void testPiperInputBucketLengthAndExplicitActualLength() throws Exception {
        Path singlePath = writeSyntheticPiperOnnx("synthetic_piper_bucket.onnx", false);
        PiperVoiceConfig cfg = minimalConfig(false);

        try (PiperTtsModel bucketed = PiperTtsModel.builder()
                .modelPath(singlePath)
                .config(cfg)
                .phonemizer(KokoroPhonemizer.passthrough())
                .inputBucketLength(32)
                .build()) {
            assertEquals(32, bucketed.getInputBucketLength());
            long[] shortIds = bucketed.getTokenizer().encodePhonemes("hlo");
            long[] longerIds = bucketed.getTokenizer().encodePhonemes("həloʊ wəld");
            assertTrue(shortIds.length < 32);
            assertTrue(longerIds.length < 32);

            try (INDArray w1 = bucketed.inferChunk(shortIds, null);
                 INDArray w2 = bucketed.inferChunk(longerIds, null)) {
                assertTrue(w1.length() > 0L);
                assertTrue(w2.length() > 0L);
                assertFalse(w1.isNaN().any());
                assertFalse(w2.isNaN().any());
            }

            // Explicit pre-padded buffer + separate actualLength
            long[] padded = new long[32];
            System.arraycopy(shortIds, 0, padded, 0, shortIds.length);
            try (INDArray wExplicit = bucketed.inferChunk(padded, shortIds.length, null)) {
                assertTrue(wExplicit.length() > 0L);
                assertFalse(wExplicit.isNaN().any());
            }

            assertThrows(IllegalArgumentException.class,
                    () -> bucketed.inferChunk(padded, 0, null));
            assertThrows(IllegalArgumentException.class,
                    () -> bucketed.inferChunk(padded, padded.length + 1, null));
        }

        assertThrows(IllegalArgumentException.class,
                () -> PiperTtsModel.builder().inputBucketLength(-1));
        assertThrows(IllegalArgumentException.class,
                () -> PiperTtsModel.builder().inputLengthBuckets(128, 0));

        // Multi-bucket padding: picks smallest bucket >= len, snaps upward above max bucket (256 -> 384 -> 512)
        assertEquals(128, PiperTtsModel.resolveBucketLength(1, List.of(128, 256), 0));
        assertEquals(128, PiperTtsModel.resolveBucketLength(128, List.of(128, 256), 0));
        assertEquals(256, PiperTtsModel.resolveBucketLength(129, List.of(128, 256), 0));
        assertEquals(256, PiperTtsModel.resolveBucketLength(256, List.of(128, 256), 0));
        assertEquals(384, PiperTtsModel.resolveBucketLength(257, List.of(128, 256), 0));
        assertEquals(384, PiperTtsModel.resolveBucketLength(384, List.of(128, 256), 0));
        assertEquals(512, PiperTtsModel.resolveBucketLength(385, List.of(128, 256), 0));
        assertEquals(32, PiperTtsModel.resolveBucketLength(17, List.of(), 32));
        assertEquals(64, PiperTtsModel.resolveBucketLength(33, List.of(), 32));

        try (PiperTtsModel multiBucketed = PiperTtsModel.builder()
                .modelPath(singlePath)
                .config(cfg)
                .phonemizer(KokoroPhonemizer.passthrough())
                .inputLengthBuckets(64, 16)
                .build()) {
            assertEquals(List.of(16, 64), multiBucketed.getInputLengthBuckets());
            long[] shortIds = multiBucketed.getTokenizer().encodePhonemes("hlo");
            long[] midIds = multiBucketed.getTokenizer().encodePhonemes("həloʊ wəld");
            assertTrue(shortIds.length <= 16);
            assertTrue(midIds.length > 16 && midIds.length <= 64);
            try (INDArray wShort = multiBucketed.inferChunk(shortIds, null);
                 INDArray wMid = multiBucketed.inferChunk(midIds, null)) {
                assertTrue(wShort.length() > 0L);
                assertTrue(wMid.length() > 0L);
                assertFalse(wShort.isNaN().any());
                assertFalse(wMid.isNaN().any());
            }
        }

        // padToBucketLength alias + opt-in schema-versioned GraphOptimizer cache sidecar
        Path optCachePath = tempDir.resolve("synthetic_piper_opt.sd");
        try (PiperTtsModel aliased = PiperTtsModel.builder()
                .modelPath(singlePath)
                .graphCachePath(optCachePath)
                .optimizeGraph(true)
                .config(cfg)
                .phonemizer(KokoroPhonemizer.passthrough())
                .padToBucketLength(32)
                .build()) {
            assertEquals(32, aliased.getInputBucketLength());
            assertTrue(Files.isRegularFile(optCachePath), "Expected optimized .sd cache file to be saved");
            assertTrue(Files.isRegularFile(Path.of(optCachePath + ".meta")),
                    "Expected schema-versioned .meta sidecar alongside optimized .sd cache");
        }
        // Reload from cached optimized .sd + .meta sidecar
        try (PiperTtsModel reloaded = PiperTtsModel.builder()
                .modelPath(singlePath)
                .graphCachePath(optCachePath)
                .optimizeGraph(true)
                .config(cfg)
                .phonemizer(KokoroPhonemizer.passthrough())
                .padToBucketLength(32)
                .build()) {
            long[] ids = reloaded.getTokenizer().encodePhonemes("hlo");
            try (INDArray w = reloaded.inferChunk(ids, null)) {
                assertTrue(w.length() > 0L);
                assertFalse(w.isNaN().any());
            }
        }
    }

    @Test
    void testRealPiperBucketedMultiSentenceMemoryBound() throws Exception {
        String dirProp = System.getProperty("piper.model.dir", "");
        Assumptions.assumeTrue(!dirProp.isBlank(),
                "Set -Dpiper.model.dir=<dir containing *.onnx + *.onnx.json> to run bucketed Piper memory test");
        Path dir = Path.of(dirProp);
        String modelName = System.getProperty("piper.model.name", "en_US-lessac-medium.onnx");
        Path modelPath = dir.resolve(modelName);
        Assumptions.assumeTrue(Files.isRegularFile(modelPath),
                "Missing " + modelName + " in " + dir);
        Path configPath = Path.of(modelPath.toAbsolutePath() + ".json");
        assertTrue(Files.isRegularFile(configPath), "Missing companion config for " + modelPath);

        String[] sentencesIpa = {
                "ðə kwˈɪk bɹˈaʊn fˈɑːks dʒˈʌmps ˈoʊvɚ ðə lˈeɪzi dˈɔːɡ.",
                "həlˈoʊ wˈɜːld, ðɪs ɪz pˈaɪpɚ.",
                "ˌɑːɹtɪfˈɪʃəl ɪntˈɛlɪdʒəns ˈɔːdioʊ sˈɪnθəsɪs ɹˈʌnz lˈoʊkəli ɑːn ɛdʒ hˈɑːɹdwɛɹ wɪðˈaʊt klˈaʊd lˈeɪtənsi.",
                "ɡˈʊd mˈɔːɹnɪŋ.",
                "pˈiːs ənd kwˈaɪət ɪn ðə mˈaʊntənz ət sˈʌnɹaɪz, wɪð kˈuːl ˈɛɹ.",
                "ðɪs lˈɔːŋɡɚ sˈɛntəns tˈɛsts dˈeɪtə dɪpˈɛndənt dɪkˈoʊdɚ lˈɛŋθs əkɹˈɔːs pˈædɪd bˈʌkɪts wɪðˈaʊt lˈiːkɪŋ."
        };

        try (PiperTtsModel piper = PiperTtsModel.builder()
                .modelPath(modelPath)
                .configPath(configPath)
                .phonemizer(KokoroPhonemizer.passthrough())
                .padToBucketLength(256)
                .build()) {
            Long sid = piper.supportsMultiSpeaker() ? 0L : null;
            final int cycles = 2;
            long baselineRss = Pointer.physicalBytes();
            long cycle1Peak = 0L;
            long cycle2Peak = 0L;
            long cycle1End = 0L;
            long cycle2End = 0L;
            for (int c = 0; c < cycles; c++) {
                for (int i = 0; i < sentencesIpa.length; i++) {
                    long[] ids = piper.getTokenizer().encodePhonemes(sentencesIpa[i]);
                    long t0 = System.nanoTime();
                    long samples;
                    try (INDArray w = piper.inferChunk(ids, sid)) {
                        samples = w.length();
                        assertTrue(samples > 1000L, "cycle " + c + " sentence " + i + " produced too few samples: " + samples);
                        assertFalse(w.isNaN().any(), "cycle " + c + " sentence " + i + " produced NaN");
                    }
                    long ms = (System.nanoTime() - t0) / 1_000_000L;
                    long rss = Pointer.physicalBytes();
                    long deltaMb = (rss - baselineRss) / (1024L * 1024L);
                    System.out.printf("PIPER_BUCKET c%d.s%d rawTokens=%d->256 samples=%d exec=%dms physicalBytes=%dMB delta=%+dMB%n",
                            c, i, ids.length, samples, ms, rss / (1024L * 1024L), deltaMb);
                    if (c == 0) {
                        cycle1Peak = Math.max(cycle1Peak, rss);
                        cycle1End = rss;
                    } else {
                        cycle2Peak = Math.max(cycle2Peak, rss);
                        cycle2End = rss;
                    }
                }
            }
            long peakGrowthMb = (cycle2Peak - cycle1Peak) / (1024L * 1024L);
            long endGrowthMb = (cycle2End - cycle1End) / (1024L * 1024L);
            long peakOverBaselineMb = (Math.max(cycle1Peak, cycle2Peak) - baselineRss) / (1024L * 1024L);
            System.out.printf("PIPER_BUCKET cycle1->cycle2 peakGrowth=%dMB (%dMB->%dMB) endGrowth=%dMB (%dMB->%dMB) peakOverBaseline=%dMB baseline=%dMB%n",
                    peakGrowthMb, cycle1Peak / (1024L * 1024L), cycle2Peak / (1024L * 1024L),
                    endGrowthMb, cycle1End / (1024L * 1024L), cycle2End / (1024L * 1024L),
                    peakOverBaselineMb, baselineRss / (1024L * 1024L));
            assertTrue(peakGrowthMb <= 128L && endGrowthMb <= 128L,
                    "Bucketed Piper RSS grew across repeated 6-sentence cycles on a single frozen plan: "
                            + "peakGrowth=" + peakGrowthMb + "MB endGrowth=" + endGrowthMb + "MB");
        }
    }

    @Test
    void testRealPiperDeterministicReplayParity() throws Exception {
        String dirProp = System.getProperty("piper.model.dir", "");
        Assumptions.assumeTrue(!dirProp.isBlank(),
                "Set -Dpiper.model.dir=<dir containing *.onnx + *.onnx.json> to run deterministic Piper replay parity test");
        Path dir = Path.of(dirProp);
        String modelName = System.getProperty("piper.model.name", "en_US-lessac-medium.onnx");
        Path modelPath = dir.resolve(modelName);
        Assumptions.assumeTrue(Files.isRegularFile(modelPath),
                "Missing " + modelName + " in " + dir);
        Path configPath = Path.of(modelPath.toAbsolutePath() + ".json");
        assertTrue(Files.isRegularFile(configPath), "Missing companion config for " + modelPath);

        String sentenceIpa = "ˌɑːɹtɪfˈɪʃəl ɪntˈɛlɪdʒəns ˈɔːdioʊ sˈɪnθəsɪs ɹˈʌnz lˈoʊkəli ɑːn ɛdʒ hˈɑːɹdwɛɹ wɪðˈaʊt klˈaʊd lˈeɪtənsi.";

        try (PiperTtsModel piper = PiperTtsModel.builder()
                .modelPath(modelPath)
                .configPath(configPath)
                .phonemizer(KokoroPhonemizer.passthrough())
                .padToBucketLength(256)
                .build()) {
            Long sid = piper.supportsMultiSpeaker() ? 0L : null;
            long[] ids = piper.getTokenizer().encodePhonemes(sentenceIpa);

            float[] ref = null;
            long refSamples = -1L;
            double refRms = 0.0;
            double refPeak = 0.0;

            for (int exec = 0; exec < 3; exec++) {
                long t0 = System.nanoTime();
                try (INDArray w = piper.inferChunk(ids, 0.0f, 1.0f, 0.0f, sid)) {
                    long ms = (System.nanoTime() - t0) / 1_000_000L;
                    assertFalse(w.isNaN().any(), "exec=" + exec + " produced NaN");
                    assertFalse(w.isInfinite().any(), "exec=" + exec + " produced Inf");
                    float[] data = w.data().asFloat();
                    long samples = data.length;
                    double sumSq = 0.0;
                    double peak = 0.0;
                    for (float v : data) {
                        double a = Math.abs(v);
                        if (a > peak) peak = a;
                        sumSq += (double) v * (double) v;
                    }
                    double rms = Math.sqrt(sumSq / Math.max(1, samples));
                    double maxAbsDiff = 0.0;
                    if (ref == null) {
                        ref = data;
                        refSamples = samples;
                        refRms = rms;
                        refPeak = peak;
                    } else if (samples == refSamples) {
                        for (int i = 0; i < data.length; i++) {
                            double d = Math.abs(data[i] - ref[i]);
                            if (d > maxAbsDiff) maxAbsDiff = d;
                        }
                    } else {
                        maxAbsDiff = Double.NaN;
                    }
                    System.out.printf("PIPER_DET_REPLAY exec=%d samples=%d tMel=%d rms=%.6f peak=%.6f maxAbsDiff=%.6g ms=%d%n",
                            exec, samples, samples / 256L, rms, peak, maxAbsDiff, ms);
                    if (exec > 0) {
                        assertEquals(refSamples, samples,
                                "Frozen DSP replay exec=" + exec + " drifted T_mel/samples vs exec=0 capture "
                                        + "(refSamples=" + refSamples + " tMel=" + (refSamples / 256L)
                                        + ", actualSamples=" + samples + " tMel=" + (samples / 256L)
                                        + ", refRms=" + refRms + ", actualRms=" + rms
                                        + ", refPeak=" + refPeak + ", actualPeak=" + peak + ")");
                        assertTrue(maxAbsDiff <= 1e-4,
                                "Frozen DSP replay exec=" + exec + " drifted waveform vs exec=0 capture: maxAbsDiff=" + maxAbsDiff);
                    }
                }
            }
        }
    }

    @Test
    void testPublishedInternalOutputPureMapRangeReplayParity() {
        // Guards Wave 136 root cause: a fused 2-op pure-map range (`s = a + b`, `p = s * mask`)
        // whose intermediate `s` is ALSO published for a later residual add (`out = s + slice(p)`).
        // Varying inputs across exec=0 (capture) and exec=1,2 (frozen DSP replay) catches any
        // read-before-write hazard where preloaded/deferred vec4/4x paths read stale memory for `s`
        // (both V3D `totalRows >= 4096` and Desktop `totalRows >= 262144`).
        int[] widths = {256, 1536};
        for (int width : widths) {
            int channels = 192;
            int total = channels * width;
            try (SameDiff sd = SameDiff.create()) {
                SDVariable a = sd.placeHolder("a", DataType.FLOAT, 1, channels, width);
                SDVariable b = sd.placeHolder("b", DataType.FLOAT, 1, channels, width);
                SDVariable m = sd.placeHolder("m", DataType.FLOAT, 1, 1, width);
                SDVariable s = a.add("s", b);
                SDVariable p = s.mul("p", m);
                SDVariable sl = sd.slice("sl", p, new int[]{0, 0, 0}, new int[]{1, channels, width});
                SDVariable out = s.add("out", sl);

                float[] maskVals = new float[width];
                int active = (width * 3) / 4;
                for (int w = 0; w < width; w++) {
                    maskVals[w] = (w < active) ? 1.0f : 0.0f;
                }
                try (INDArray mArr = Nd4j.create(maskVals, new long[]{1, 1, width}, DataType.FLOAT)) {
                    for (int exec = 0; exec < 3; exec++) {
                        float scale = 1.0f + 0.37f * exec;
                        float shift = -0.25f * exec;
                        try (INDArray aArr = Nd4j.linspace(DataType.FLOAT, -scale + shift, scale + shift, total)
                                .reshape(1, channels, width);
                             INDArray bArr = Nd4j.linspace(DataType.FLOAT, 0.5f * scale, -0.5f * scale, total)
                                     .reshape(1, channels, width)) {
                            Map<String, INDArray> ph = new LinkedHashMap<>();
                            ph.put("a", aArr);
                            ph.put("b", bArr);
                            ph.put("m", mArr);
                            Map<String, INDArray> res = sd.output(ph, out.name());
                            try (INDArray actual = res.get(out.name())) {
                                float[] aData = aArr.reshape(total).dup().data().asFloat();
                                float[] bData = bArr.reshape(total).dup().data().asFloat();
                                float[] outData = actual.reshape(total).dup().data().asFloat();
                                double maxAbsDiff = 0.0;
                                for (int i = 0; i < total; i++) {
                                    int w = i % width;
                                    float sv = aData[i] + bData[i];
                                    float expected = sv + (sv * maskVals[w]);
                                    double diff = Math.abs(outData[i] - expected);
                                    if (Double.isNaN(diff) || diff > maxAbsDiff) {
                                        maxAbsDiff = diff;
                                    }
                                }
                                assertTrue(maxAbsDiff <= 1e-4,
                                        "Published internal output pure-map range drifted at width=" + width
                                                + " exec=" + exec + " maxAbsDiff=" + maxAbsDiff);
                            }
                        }
                    }
                }
            }
        }
    }

    static Stream<Arguments> realPiperModels() throws IOException {
        String dirProp = System.getProperty("piper.model.dir");
        if (dirProp == null || dirProp.isBlank()) {
            return Stream.of(Arguments.of("SKIPPED_NO_PIPER_DIR", null));
        }
        Path dir = Path.of(dirProp);
        if (!Files.isDirectory(dir)) {
            return Stream.of(Arguments.of("SKIPPED_MISSING_DIR", null));
        }
        List<Arguments> args = new ArrayList<>();
        try (Stream<Path> s = Files.list(dir)) {
            s.filter(p -> Files.isRegularFile(p) && p.getFileName().toString().endsWith(".onnx"))
                    .sorted(Comparator.comparing(p -> p.getFileName().toString()))
                    .forEach(p -> args.add(Arguments.of(p.getFileName().toString(), p)));
        }
        if (args.isEmpty()) {
            return Stream.of(Arguments.of("SKIPPED_EMPTY_DIR", null));
        }
        return args.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("realPiperModels")
    void testRealPiperModelImportAndRun(String modelName, Path modelPath) throws Exception {
        Assumptions.assumeTrue(modelPath != null,
                "Set -Dpiper.model.dir=<dir containing *.onnx + *.onnx.json> to run real Piper VITS tests");
        Path configPath = Path.of(modelPath.toAbsolutePath() + ".json");
        assertTrue(Files.isRegularFile(configPath), "Missing companion config for " + modelPath);

        String shortIpa = "həlˈoʊ.";
        String longerIpa = "həlˈoʊ wˈɜːld, ðɪs ɪz pˈaɪpɚ.";

        long t0 = System.nanoTime();
        boolean profileTiming = Boolean.getBoolean("piper.profile.timing");
        try (PiperTtsModel piper = PiperTtsModel.builder()
                .modelPath(modelPath)
                .configPath(configPath)
                .phonemizer(KokoroPhonemizer.passthrough())
                .build()) {
            long importMs = (System.nanoTime() - t0) / 1_000_000L;
            long[] shortIds = piper.getTokenizer().encodePhonemes(shortIpa);
            long[] longerIds = piper.getTokenizer().encodePhonemes(longerIpa);
            assertTrue(shortIds.length >= 5, "Short IPA failed to encode for " + modelName);
            assertTrue(longerIds.length > shortIds.length);

            Long sid = piper.supportsMultiSpeaker() ? 0L : null;
            NativeOps nativeOps = profileTiming ? NativeOpsHolder.getInstance().getDeviceNativeOps() : null;
            if (nativeOps != null) {
                nativeOps.setOpTimingEnabled(1, 1);
                nativeOps.resetOpTiming();
            }
            long t1 = System.nanoTime();
            INDArray wShort = piper.inferChunk(shortIds, sid);
            long inferShortMs = (System.nanoTime() - t1) / 1_000_000L;
            if (nativeOps != null) {
                nativeOps.flushOpTiming();
                System.out.println("=== PIPER SHORT OP TIMING TOP 30 (" + shortIds.length + " tokens, "
                        + wShort.length() + " samples, " + inferShortMs + "ms) ===");
                nativeOps.printOpTimingStats(30);
                nativeOps.resetOpTiming();
            }
            try {
                assertTrue(wShort.length() > 1000L,
                        modelName + ": expected > 1000 samples, got " + wShort.length());
                assertFalse(wShort.isNaN().any(), modelName + ": NaN in short waveform");
                double rms = Math.sqrt(wShort.mul(wShort).meanNumber().doubleValue());
                assertTrue(Double.isFinite(rms) && rms > 1e-4,
                        modelName + ": expected audible finite audio, rms=" + rms);

                // Dynamic length T on the SAME imported graph without recompiling
                long t2 = System.nanoTime();
                try (INDArray wLong = piper.inferChunk(longerIds, sid)) {
                    long inferLongMs = (System.nanoTime() - t2) / 1_000_000L;
                    if (nativeOps != null) {
                        nativeOps.flushOpTiming();
                        System.out.println("=== PIPER LONG OP TIMING TOP 30 (" + longerIds.length + " tokens, "
                                + wLong.length() + " samples, " + inferLongMs + "ms) ===");
                        nativeOps.printOpTimingStats(30);
                        nativeOps.setOpTimingEnabled(0, 0);
                    }
                    assertTrue(wLong.length() > wShort.length(),
                            modelName + ": longer input (" + wLong.length()
                                    + ") should produce more samples than short (" + wShort.length() + ")");
                    assertFalse(wLong.isNaN().any(), modelName + ": NaN in long waveform");
                    System.out.printf("PIPER PASS %-32s | sr=%d | multi=%-5s | import=%dms | short=%d (%dms) | long=%d (%dms) | rms=%.4f%n",
                            modelName, piper.getSampleRateHz(), piper.supportsMultiSpeaker(),
                            importMs, wShort.length(), inferShortMs, wLong.length(), inferLongMs, rms);
                }

                // For multi-speaker models, verify a second speaker ID also works
                if (piper.supportsMultiSpeaker() && piper.getConfig().getNumSpeakers() > 1) {
                    try (INDArray wSpeaker1 = piper.inferChunk(shortIds, 1L)) {
                        assertTrue(wSpeaker1.length() > 1000L);
                        assertFalse(wSpeaker1.isNaN().any());
                    }
                }

                // Verify WAV export at model's exact sample rate
                GeneratedAudioFile wav = piper.generate(
                        new AudioSynthesisRequest(UUID.randomUUID(), shortIpa,
                                piper.supportsMultiSpeaker() ? "0" : "",
                                piper.getConfig().getEspeakVoice(),
                                Map.of("isPhonemes", true)),
                        tempDir);
                assertTrue(Files.isRegularFile(wav.getCompletedFile()));
                assertEquals(piper.getSampleRateHz(), AudioLoader.getSampleRate(wav.getCompletedFile().toFile()));
            } finally {
                wShort.close();
            }
        }
    }

    @Test
    void testRealPiper50ChunkMemoryHygiene() throws Exception {
        String dirProp = System.getProperty("piper.model.dir", "");
        Assumptions.assumeTrue(!dirProp.isBlank(),
                "Set -Dpiper.model.dir=<dir containing *.onnx + *.onnx.json> to run 50-chunk leak check");
        Path dir = Path.of(dirProp);
        Assumptions.assumeTrue(Files.isDirectory(dir));
        // Pick the smallest Piper model in the directory for fast 50-chunk memory stability verification
        Path modelPath;
        try (Stream<Path> s = Files.list(dir)) {
            modelPath = s.filter(p -> p.getFileName().toString().endsWith(".onnx"))
                    .min(Comparator.comparingLong(p -> {
                        try {
                            return Files.size(p);
                        } catch (IOException e) {
                            return Long.MAX_VALUE;
                        }
                    }))
                    .orElse(null);
        }
        Assumptions.assumeTrue(modelPath != null);
        Path configPath = Path.of(modelPath.toAbsolutePath() + ".json");
        assertTrue(Files.isRegularFile(configPath));

        String[] chunks = {
                "həlˈoʊ.",
                "həlˈoʊ wˈɜːld.",
                "ðɪs ɪz ə tˈɛst.",
                "sʌ.juːn ænd mu.ɾim."
        };

        try (PiperTtsModel piper = PiperTtsModel.builder()
                .modelPath(modelPath)
                .configPath(configPath)
                .phonemizer(KokoroPhonemizer.passthrough())
                .build()) {
            Long sid = piper.supportsMultiSpeaker() ? 0L : null;
            // Warm up plan cache across all distinct chunk lengths
            for (String chunk : chunks) {
                long[] ids = piper.getTokenizer().encodePhonemes(chunk);
                try (INDArray w = piper.inferChunk(ids, sid)) {
                    assertTrue(w.length() > 500L);
                }
            }
            System.gc();
            long baselineBytes = Pointer.physicalBytes();

            for (int i = 0; i < 50; i++) {
                long[] ids = piper.getTokenizer().encodePhonemes(chunks[i % chunks.length]);
                try (INDArray w = piper.inferChunk(ids, sid)) {
                    assertTrue(w.length() > 500L, "Chunk " + i + " returned empty waveform");
                    assertFalse(w.isNaN().any(), "Chunk " + i + " contained NaN");
                }
            }
            System.gc();
            long afterBytes = Pointer.physicalBytes();
            long deltaMb = Math.max(0L, afterBytes - baselineBytes) / (1024L * 1024L);
            System.out.printf("PIPER 50-CHUNK HYGIENE %s | baseline=%dMB | after=%dMB | delta=%dMB%n",
                    modelPath.getFileName(), baselineBytes / (1024L * 1024L),
                    afterBytes / (1024L * 1024L), deltaMb);
            assertTrue(deltaMb < 64L,
                    "Expected flat native off-heap memory over 50 consecutive Piper chunks, grew by " + deltaMb + " MB");
        }
    }

    private Path writeSyntheticPiperOnnx(String filename, boolean multiSpeaker) throws IOException {
        Onnx.GraphProto.Builder gb = Onnx.GraphProto.newBuilder().setName("synthetic_piper");
        gb.addInput(OnnxOpTestHelper.makeValueInfo("input", DataType.INT64, new long[]{1, -1}));
        gb.addInput(OnnxOpTestHelper.makeValueInfo("input_lengths", DataType.INT64, new long[]{1}));
        gb.addInput(OnnxOpTestHelper.makeValueInfo("scales", DataType.FLOAT, new long[]{3}));
        if (multiSpeaker) {
            gb.addInput(OnnxOpTestHelper.makeValueInfo("sid", DataType.INT64, new long[]{1}));
        }
        gb.addOutput(OnnxOpTestHelper.makeValueInfo("output", DataType.FLOAT, new long[]{1, 1, 1, -1}));

        gb.addNode(Onnx.NodeProto.newBuilder().setName("cast_in").setOpType("Cast")
                .addInput("input").addOutput("in_f")
                .addAttribute(OnnxOpTestHelper.intAttr("to", Onnx.TensorProto.DataType.FLOAT_VALUE)));
        gb.addNode(Onnx.NodeProto.newBuilder().setName("scale_mean").setOpType("ReduceMean")
                .addInput("scales").addOutput("s_m")
                .addAttribute(OnnxOpTestHelper.intsAttr("axes", 0))
                .addAttribute(OnnxOpTestHelper.intAttr("keepdims", 0)));
        gb.addNode(Onnx.NodeProto.newBuilder().setName("mul_s").setOpType("Mul")
                .addInput("in_f").addInput("s_m").addOutput("scaled"));

        String preAct = "scaled";
        if (multiSpeaker) {
            gb.addNode(Onnx.NodeProto.newBuilder().setName("cast_sid").setOpType("Cast")
                    .addInput("sid").addOutput("sid_f")
                    .addAttribute(OnnxOpTestHelper.intAttr("to", Onnx.TensorProto.DataType.FLOAT_VALUE)));
            gb.addNode(Onnx.NodeProto.newBuilder().setName("add_sid").setOpType("Add")
                    .addInput("scaled").addInput("sid_f").addOutput("with_sid"));
            preAct = "with_sid";
        }

        gb.addNode(Onnx.NodeProto.newBuilder().setName("act").setOpType("Tanh")
                .addInput(preAct).addOutput("act_out"));
        gb.addInitializer(OnnxTensorUtils.toTensorProto(
                Nd4j.createFromArray(1L, 1L, 1L, -1L), "out_shape"));
        gb.addNode(Onnx.NodeProto.newBuilder().setName("reshape_out").setOpType("Reshape")
                .addInput("act_out").addInput("out_shape").addOutput("output"));

        Onnx.ModelProto model = Onnx.ModelProto.newBuilder()
                .setIrVersion(8)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(15))
                .setGraph(gb.build())
                .build();
        Path out = tempDir.resolve(filename);
        Files.write(out, model.toByteArray());
        return out;
    }
}
