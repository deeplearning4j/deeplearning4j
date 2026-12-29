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

import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.audio.piper.PiperTtsModel;
import org.eclipse.deeplearning4j.audio.synthesis.Phonemizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end verification suite for bounded, leak-free native memory management,
 * dynamic-T_mel DSP replay, Piper unpadded variable-length soak, and OOM recovery.
 */
@Tag(TagNames.LONG_TEST)
class KokoroNativeMemoryLifecycleTest {

    private static final String[] SEED_PHONEMES = {
            "h\u0259l\u02c8o\u028a w\u025c\u02d0ld.",
            "\u00f0\u0259 kw\u02c8\u026ak b\u0279\u02c8a\u028an f\u02c8\u0251\u02d0ks d\u0292\u02c8\u028cmps \u02c8o\u028av\u025a \u00f0\u0259 l\u02c8e\u026azi d\u02c8\u0254\u02d0\u0261.",
            "p\u02c8i\u02d0s \u0259nd kw\u02c8a\u026a\u0259t \u026an \u00f0\u0259 m\u02c8a\u028ant\u0259nz \u0259t s\u02c8\u028cn\u0279a\u026az.",
            "\u0261\u02c8\u028ad m\u02c8\u0254\u02d0\u0279n\u026a\u014b!",
            "\u02cc\u0251\u02d0\u0279t\u026af\u02c8\u026a\u0283\u0259l \u026ant\u02c8\u025bl\u026ad\u0292\u0259ns \u02c8\u0254\u02d0dio\u028a s\u02c8\u026an\u03b8\u0259s\u026as \u0279\u02c8\u028cnz l\u02c8o\u028ak\u0259li \u0251\u02d0n \u025bd\u0292 h\u02c8\u0251\u02d0\u0279dw\u025b\u0279.",
            "\u00f0\u026as \u026az k\u0259k\u02c8\u0254\u0279o\u028a \u0279\u028cn\u026a\u014b \u0254n s\u026a\u026am d\u026af w\u026a\u00f0 \u026ant e\u026at kw\u0251\u02d0nt\u0259z\u02c8e\u026a\u0283\u0259n.",
            "w\u028cn, tu\u02d0, \u03b8\u0279i\u02d0, f\u0254\u02d0\u0279, fa\u026av.",
            "\u00f0\u0259 w\u02c8\u026and bl\u02c8u\u02d0 s\u02c8\u0254ftli \u03b8\u0279u\u02d0 \u00f0\u0259 t\u02c8\u0254\u02d0l p\u02c8a\u026an t\u0279\u02c8i\u02d0z \u0259l\u02c8\u0254\u02d0\u014b \u00f0\u0259 \u0279\u02c8\u026av\u025a b\u02c8\u00e6\u014bk."
    };

    private static Path resolveModelFile() {
        String rootProp = System.getProperty("kokoro.variants.dir");
        Assumptions.assumeTrue(rootProp != null && !rootProp.isBlank(),
                "Set -Dkokoro.variants.dir=<root containing thewh1teagle/kokoro-v1.0.int8.onnx>");
        Path twDir = Path.of(rootProp).resolve("thewh1teagle");
        Path modelFile = twDir.resolve("kokoro-v1.0.int8.onnx");
        Assumptions.assumeTrue(Files.isRegularFile(modelFile), "Missing " + modelFile);
        return modelFile;
    }

    private static Path resolveVoiceFile() {
        Path twDir = Path.of(System.getProperty("kokoro.variants.dir")).resolve("thewh1teagle");
        Path voiceFile = twDir.resolve("voices-v1.0.bin");
        Assumptions.assumeTrue(Files.isRegularFile(voiceFile), "Missing " + voiceFile);
        return voiceFile;
    }

    private static Path resolvePiperModelFile() {
        String piperDir = System.getProperty("piper.models.dir",
                System.getProperty("user.home") + "/.cache/dl4j-tts-models/piper");
        Path modelFile = Path.of(piperDir).resolve("en_US-lessac-medium.onnx");
        if (!Files.isRegularFile(modelFile)) {
            modelFile = Path.of(piperDir).resolve("en_US-ryan-low.onnx");
        }
        Assumptions.assumeTrue(Files.isRegularFile(modelFile), "Missing Piper model in " + piperDir);
        return modelFile;
    }

    private static long readProcStatusKb(String fieldPrefix) {
        try {
            for (String line : Files.readAllLines(Path.of("/proc/self/status"))) {
                if (line.startsWith(fieldPrefix)) {
                    String[] parts = line.trim().split("\\s+");
                    if (parts.length >= 2) {
                        return Long.parseLong(parts[1]);
                    }
                }
            }
        } catch (IOException ignored) {
            // Non-Linux fallback
        }
        return -1L;
    }

    private static List<String> buildVariableLengthPhonemeSentences(int count) {
        // Build a 20-utterance variable-length corpus spanning short, medium, and long
        // sentences (12 to ~280 phoneme chars) in interleaved order, then cycle across
        // passes so every length class (including the longest) runs in Pass 0 and
        // steady-state drift compares matching phases apples-to-apples.
        int cycle = Math.min(20, Math.max(1, count));
        List<String> palette = new ArrayList<>(cycle);
        for (int i = 0; i < cycle; i++) {
            String base = SEED_PHONEMES[i % SEED_PHONEMES.length];
            StringBuilder sb = new StringBuilder();
            int repeats = 1 + (i % 4);
            for (int r = 0; r < repeats; r++) {
                if (r > 0) sb.append(' ');
                sb.append(SEED_PHONEMES[(i + r) % SEED_PHONEMES.length]);
            }
            // Spread lengths evenly across [16, min(sb.length(), 280)] within the first cycle
            int maxLen = Math.min(sb.length(), 280);
            int targetLen = (i % 4 == 3)
                    ? maxLen
                    : (16 + ((i * 37) % Math.max(1, maxLen - 15)));
            String s = sb.substring(0, Math.min(sb.length(), targetLen)).trim();
            if (s.length() < 8) {
                s = base;
            }
            palette.add(s);
        }
        List<String> out = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            out.add(palette.get(i % cycle));
        }
        return out;
    }

    private static boolean hasFiniteNonZeroSignal(float[] pcm) {
        if (pcm == null || pcm.length < 100) {
            return false;
        }
        boolean anyNonZero = false;
        for (float v : pcm) {
            if (!Float.isFinite(v)) {
                return false;
            }
            if (Math.abs(v) > 1e-6f) {
                anyNonZero = true;
            }
        }
        return anyNonZero;
    }

    @Test
    void testKokoroSamePhonemeLengthDifferentMelLengthReplay() throws Exception {
        Path modelFile = resolveModelFile();
        Path voiceFile = resolveVoiceFile();

        KokoroTokenizer tokenizer = KokoroTokenizer.defaultV1();
        int[] baseFast = tokenizer.encodePhonemes("p t k b d g p t k b d g p t k b d g p t k b d g p t k b d g");
        int[] baseSlow = tokenizer.encodePhonemes("a\u02d0, o\u02d0, i\u02d0, u\u02d0, \u0251\u02d0, \u0254\u02d0, a\u02d0, o\u02d0, i\u02d0, u\u02d0, \u0251\u02d0, \u0254\u02d0.");
        int[] baseMid = tokenizer.encodePhonemes("\u00f0\u0259 kw\u02c8\u026ak b\u0279\u02c8a\u028an f\u02c8\u0251\u02d0ks d\u0292\u02c8\u028cmps \u02c8o\u028av\u025a \u00f0\u0259 l\u02c8e\u026azi d\u02c8\u0254\u02d0\u0261.");
        int fixedLen = Math.min(32, Math.min(baseFast.length, Math.min(baseSlow.length, baseMid.length)));
        int[] seqA = Arrays.copyOf(baseFast, fixedLen);
        int[] seqB = Arrays.copyOf(baseSlow, fixedLen);
        int[] seqC = Arrays.copyOf(baseMid, fixedLen);

        try (KokoroTtsModel model = KokoroTtsModel.builder()
                .modelPath(modelFile)
                .voicesPath(voiceFile)
                .tokenizer(tokenizer)
                .phonemizer(KokoroPhonemizer.passthrough())
                .defaultVoice("af_heart")
                .build()) {
            long[] sampleCounts = new long[12];
            int[][] seqs = {seqA, seqB, seqC};
            for (int iter = 0; iter < sampleCounts.length; iter++) {
                int[] ids = seqs[iter % seqs.length];
                long t0 = System.nanoTime();
                try (INDArray wav = model.inferChunk(ids, "af_heart", 1.0f)) {
                    sampleCounts[iter] = wav.length();
                    assertTrue(wav.length() > 100L, "iter " + iter + " waveform too short");
                    assertFalse(wav.isNaN().any(), "iter " + iter + " waveform has NaN");
                }
                long ms = (System.nanoTime() - t0) / 1_000_000L;
                System.out.printf("KOKORO_SAME_TPHONEME iter=%d seq=%d T_phoneme=%d samples=%d ms=%d phys=%dMB%n",
                        iter, iter % seqs.length, ids.length, sampleCounts[iter], ms,
                        Pointer.physicalBytes() / (1024L * 1024L));
            }
            long minSamples = Arrays.stream(sampleCounts).min().orElse(0L);
            long maxSamples = Arrays.stream(sampleCounts).max().orElse(0L);
            assertTrue(maxSamples > minSamples,
                    "Expected distinct T_mel sample counts for same T_phoneme=" + fixedLen
                            + ", got " + Arrays.toString(sampleCounts));
        }
    }

    @Test
    void testKokoroVariableLengthDefaultDspSoak() throws Exception {
        Path modelFile = resolveModelFile();
        Path voiceFile = resolveVoiceFile();
        int count = Integer.getInteger("kokoro.soak.count", 80);

        List<String> sentences = buildVariableLengthPhonemeSentences(count);
        KokoroTokenizer tokenizer = KokoroTokenizer.defaultV1();
        try (KokoroTtsModel model = KokoroTtsModel.builder()
                .modelPath(modelFile)
                .voicesPath(voiceFile)
                .tokenizer(tokenizer)
                .phonemizer(KokoroPhonemizer.passthrough())
                .defaultVoice("af_heart")
                .build()) {
            SameDiff.NativeMemoryStats startStats = model.getGraph().getNativeMemoryStats();
            assertNotNull(startStats);
            assertTrue(startStats.getModelWeightsBytes() > 10L * 1024L * 1024L,
                    "Expected modelWeightsBytes > 10MB, got " + startStats);
            long baselinePhysMb = Pointer.physicalBytes() / (1024L * 1024L);
            System.out.printf("KOKORO_DEFAULT_SOAK_START count=%d jitMode=%s stats=%s%n",
                    count, System.getProperty("nd4j.dsp.jitMode", "default"), startStats);

            int warmIdx = Math.min(19, count - 1);
            long physAtWarm = -1L;
            long maxPhysMb = baselinePhysMb;
            long totalMs = 0L;

            for (int i = 0; i < sentences.size(); i++) {
                long t0 = System.nanoTime();
                float[] pcm = model.synthesizeToPcmFloat(sentences.get(i), "af_heart", "en-us", 1.0f, true);
                long ms = (System.nanoTime() - t0) / 1_000_000L;
                totalMs += ms;
                assertTrue(hasFiniteNonZeroSignal(pcm), "Utterance " + i + " produced invalid PCM");

                long physMb = Pointer.physicalBytes() / (1024L * 1024L);
                maxPhysMb = Math.max(maxPhysMb, physMb);
                if (i == warmIdx) {
                    physAtWarm = physMb;
                }
                if (i < 5 || (i + 1) % 10 == 0 || i == count - 1) {
                    SameDiff.NativeMemoryStats stats = model.getGraph().getNativeMemoryStats();
                    long rssMb = readProcStatusKb("VmRSS:") / 1024L;
                    long hwmMb = readProcStatusKb("VmHWM:") / 1024L;
                    long totalMb = Pointer.totalBytes() / (1024L * 1024L);
                    long heapCommittedMb = Runtime.getRuntime().totalMemory() / (1024L * 1024L);
                    long heapUsedMb = (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) / (1024L * 1024L);
                    long shapeMb = Nd4j.getNativeOps().getShapeCachedBytes() / (1024L * 1024L);
                    long tadMb = Nd4j.getNativeOps().getTADCachedBytes() / (1024L * 1024L);
                    System.out.printf(
                            "KOKORO_DEFAULT_SOAK i=%d samples=%d ms=%d phys=%dMB(d=%+d) total=%dMB heap=%d/%dMB rss=%dMB hwm=%dMB cache=%.1fMB(shape=%dMB,tad=%dMB)%n",
                            i, pcm.length, ms, physMb, physMb - baselinePhysMb, totalMb, heapUsedMb, heapCommittedMb,
                            rssMb, hwmMb, stats.getPlanAndShapeCacheBytes() / (1024.0 * 1024.0), shapeMb, tadMb);
                }
            }

            long endPhysMb = Pointer.physicalBytes() / (1024L * 1024L);
            long driftPhysMb = endPhysMb - physAtWarm;
            SameDiff.NativeMemoryStats endStats = model.getGraph().getNativeMemoryStats();
            long reclaimed = model.trimMemory();
            long postTrimPhysMb = Pointer.physicalBytes() / (1024L * 1024L);
            System.out.printf("KOKORO_DEFAULT_SOAK_END count=%d avgMs=%d driftPhys=%+dMB maxPhys=%dMB postTrimPhys=%dMB reclaimed=%.1fMB endStats=%s%n",
                    count, totalMs / Math.max(1, count), driftPhysMb, maxPhysMb, postTrimPhysMb,
                    reclaimed / (1024.0 * 1024.0), endStats);

            // Verify synthesis still succeeds cleanly right after trimMemory()
            float[] postTrimPcm = model.synthesizeToPcmFloat(sentences.get(0), "af_heart", "en-us", 1.0f, true);
            assertTrue(hasFiniteNonZeroSignal(postTrimPcm), "Post-trim synthesis failed");

            assertTrue(driftPhysMb < 50L,
                    "Steady-state native physical memory drifted too much: " + driftPhysMb + " MB");
        }
    }

    @Test
    void testKokoroResetSessionVariableLengthMemoryRepro() throws Exception {
        Path modelFile = resolveModelFile();
        Path voiceFile = resolveVoiceFile();
        int count = Integer.getInteger("kokoro.soak.count", 40);
        boolean doResetSession = Boolean.parseBoolean(System.getProperty("kokoro.soak.resetSession", "true"));

        List<String> sentences = buildVariableLengthPhonemeSentences(count);
        KokoroTokenizer tokenizer = KokoroTokenizer.defaultV1();
        try (KokoroTtsModel model = KokoroTtsModel.builder()
                .modelPath(modelFile)
                .voicesPath(voiceFile)
                .tokenizer(tokenizer)
                .phonemizer(KokoroPhonemizer.passthrough())
                .defaultVoice("af_heart")
                .build()) {
            long baselinePhysMb = Pointer.physicalBytes() / (1024L * 1024L);
            long baselineTotalMb = Pointer.totalBytes() / (1024L * 1024L);
            long baselineRssMb = readProcStatusKb("VmRSS:") / 1024L;
            System.out.printf("KOKORO_SOAK_START count=%d resetSession=%s jitMode=%s phys=%dMB total=%dMB maxPhys=%dMB rss=%dMB%n",
                    count, doResetSession, System.getProperty("nd4j.dsp.jitMode", "default"),
                    baselinePhysMb, baselineTotalMb, Pointer.maxPhysicalBytes() / (1024L * 1024L), baselineRssMb);

            long physAtWarm = -1L;
            long rssAtWarm = -1L;
            long maxPhysMb = baselinePhysMb;
            long maxRssMb = baselineRssMb;

            for (int i = 0; i < sentences.size(); i++) {
                if (doResetSession && model.getGraph() != null) {
                    model.getGraph().resetSession();
                }
                long t0 = System.nanoTime();
                long samples;
                try (INDArray wav = model.synthesizeWaveform(sentences.get(i), "af_heart", "en-us", 1.0f, true)) {
                    samples = wav.length();
                    assertTrue(samples > 100L, "Utterance " + i + " produced too few samples: " + samples);
                    assertFalse(wav.isNaN().any(), "Utterance " + i + " produced NaN");
                }
                long ms = (System.nanoTime() - t0) / 1_000_000L;
                long physMb = Pointer.physicalBytes() / (1024L * 1024L);
                long totalMb = Pointer.totalBytes() / (1024L * 1024L);
                long rssMb = readProcStatusKb("VmRSS:") / 1024L;
                long hwmMb = readProcStatusKb("VmHWM:") / 1024L;
                long heapMb = (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) / (1024L * 1024L);
                maxPhysMb = Math.max(maxPhysMb, physMb);
                maxRssMb = Math.max(maxRssMb, rssMb);
                if (i == Math.min(9, count - 1)) {
                    physAtWarm = physMb;
                    rssAtWarm = rssMb;
                }
                if (i < 5 || (i + 1) % 5 == 0 || i == count - 1) {
                    int tokLen = tokenizer.encodePhonemes(sentences.get(i)).length;
                    long tadKb = Nd4j.getNativeOps().getTADCachedBytes() / 1024L;
                    long tadCnt = Nd4j.getNativeOps().getTADCachedEntries();
                    long shpKb = Nd4j.getNativeOps().getShapeCachedBytes() / 1024L;
                    long shpCnt = Nd4j.getNativeOps().getShapeCachedEntries();
                    long cacheMb = model.getGraph().getNativeMemoryStats().getPlanAndShapeCacheBytes() / (1024L * 1024L);
                    System.out.printf("KOKORO_SOAK i=%d tok=%d samples=%d ms=%d phys=%dMB(d=%+d) total=%dMB rss=%dMB hwm=%dMB heap=%dMB cache=%dMB tad=%dKB(%d) shp=%dKB(%d)%n",
                            i, tokLen, samples, ms, physMb, physMb - baselinePhysMb, totalMb, rssMb, hwmMb, heapMb,
                            cacheMb, tadKb, tadCnt, shpKb, shpCnt);
                }
            }
            long endPhysMb = Pointer.physicalBytes() / (1024L * 1024L);
            long endRssMb = readProcStatusKb("VmRSS:") / 1024L;
            System.out.printf("KOKORO_SOAK_END driftPhys=%+dMB driftRss=%+dMB maxPhys=%dMB maxRss=%dMB%n",
                    endPhysMb - physAtWarm, endRssMb - rssAtWarm, maxPhysMb, maxRssMb);
            assertTrue((endPhysMb - physAtWarm) < 100L,
                    "resetSession soak drifted too much: " + (endPhysMb - physAtWarm) + " MB");
        }
    }

    @Test
    void testKokoroOomRecoveryDoesNotWedgeModel() throws Exception {
        Path modelFile = resolveModelFile();
        Path voiceFile = resolveVoiceFile();
        KokoroTokenizer tokenizer = KokoroTokenizer.defaultV1();

        try (KokoroTtsModel model = KokoroTtsModel.builder()
                .modelPath(modelFile)
                .voicesPath(voiceFile)
                .tokenizer(tokenizer)
                .phonemizer(KokoroPhonemizer.passthrough())
                .defaultVoice("af_heart")
                .build()) {
            // Warm normal utterance first
            float[] warmPcm = model.synthesizeToPcmFloat(SEED_PHONEMES[0], "af_heart", "en-us", 1.0f, true);
            assertTrue(hasFiniteNonZeroSignal(warmPcm), "Initial warm synthesis failed");

            // Simulate acute native pressure with an oversized allocation that throws OutOfMemoryError,
            // then verify trimMemory() + subsequent synthesis on the SAME model instance succeeds cleanly.
            boolean sawOom = false;
            try {
                INDArray huge = Nd4j.create(DataType.FLOAT, 1L << 34);
                huge.close();
            } catch (OutOfMemoryError | RuntimeException expected) {
                sawOom = true;
            }
            assertTrue(sawOom, "Expected oversized native allocation to trigger OOM/error");

            long reclaimed = model.trimMemory();
            System.out.printf("KOKORO_OOM_RECOVERY reclaimed=%.1fMB stats=%s%n",
                    reclaimed / (1024.0 * 1024.0), model.getGraph().getNativeMemoryStats());

            for (int i = 0; i < 4; i++) {
                float[] recovered = model.synthesizeToPcmFloat(
                        SEED_PHONEMES[i % SEED_PHONEMES.length], "af_heart", "en-us", 1.0f, true);
                assertTrue(hasFiniteNonZeroSignal(recovered), "Post-OOM utterance " + i + " failed");
            }
        }
    }

    @Test
    void testPiperUnpaddedVariableLengthSoak() throws Exception {
        Path piperModel = resolvePiperModelFile();
        int count = Integer.getInteger("piper.soak.count", 40);
        List<String> sentences = buildVariableLengthPhonemeSentences(count);

        try (PiperTtsModel model = PiperTtsModel.builder()
                .modelPath(piperModel)
                .phonemizer(Phonemizer.passthrough())
                .inputBucketLength(0)
                .build()) {
            long baselinePhysMb = Pointer.physicalBytes() / (1024L * 1024L);
            long physAtWarm = -1L;
            long maxPhysMb = baselinePhysMb;
            int warmIdx = Math.min(19, count - 1);
            System.out.printf("PIPER_SOAK_START model=%s count=%d phys=%dMB stats=%s%n",
                    piperModel.getFileName(), count, baselinePhysMb, model.getGraph().getNativeMemoryStats());

            for (int i = 0; i < sentences.size(); i++) {
                long t0 = System.nanoTime();
                float[] pcm = model.synthesizeToPcmFloat(
                        sentences.get(i), null, null, 1.0f, 0.667f, 0.8f, true);
                long ms = (System.nanoTime() - t0) / 1_000_000L;
                assertTrue(hasFiniteNonZeroSignal(pcm), "Piper utterance " + i + " produced invalid PCM");

                long physMb = Pointer.physicalBytes() / (1024L * 1024L);
                maxPhysMb = Math.max(maxPhysMb, physMb);
                if (i == warmIdx) {
                    physAtWarm = physMb;
                }
                if (i < 5 || (i + 1) % 10 == 0 || i == count - 1) {
                    SameDiff.NativeMemoryStats stats = model.getGraph().getNativeMemoryStats();
                    System.out.printf("PIPER_SOAK i=%d samples=%d ms=%d phys=%dMB(d=%+d) cache=%.1fMB tad=%dKB%n",
                            i, pcm.length, ms, physMb, physMb - baselinePhysMb,
                            stats.getPlanAndShapeCacheBytes() / (1024.0 * 1024.0),
                            Nd4j.getNativeOps().getTADCachedBytes() / 1024L);
                }
            }
            long endPhysMb = Pointer.physicalBytes() / (1024L * 1024L);
            long driftMb = endPhysMb - physAtWarm;
            long reclaimed = model.trimMemory();
            long postTrimPhysMb = Pointer.physicalBytes() / (1024L * 1024L);
            System.out.printf("PIPER_SOAK_END driftPhys=%+dMB maxPhys=%dMB postTrimPhys=%dMB reclaimed=%.1fMB%n",
                    driftMb, maxPhysMb, postTrimPhysMb, reclaimed / (1024.0 * 1024.0));
            assertTrue(driftMb < 50L, "Piper unpadded soak drifted too much: " + driftMb + " MB");
        }
    }
}
