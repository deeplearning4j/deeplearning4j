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

import org.eclipse.deeplearning4j.audio.io.AudioLoader;
import org.eclipse.deeplearning4j.audio.synthesis.AudioResampler;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

/**
 * Energy/silence-aware audio chunker and overlap merger for transcribing recordings longer than
 * a single model window (e.g. >30s for Whisper or long clips for Parakeet/CTC/Moonshine).
 */
public final class AudioChunker {

    private AudioChunker() {
    }

    public static final class AudioChunkWindow {
        private final float[] samples;
        private final double offsetSeconds;
        private final double durationSeconds;

        public AudioChunkWindow(float[] samples, double offsetSeconds, double durationSeconds) {
            this.samples = samples;
            this.offsetSeconds = offsetSeconds;
            this.durationSeconds = durationSeconds;
        }

        public float[] getSamples() {
            return samples;
        }

        public double getOffsetSeconds() {
            return offsetSeconds;
        }

        public double getDurationSeconds() {
            return durationSeconds;
        }
    }

    /**
     * Load mono float32 samples from a {@link TranscriptionRequest} and resample to
     * {@code targetSampleRateHz} if necessary.
     */
    public static float[] loadAndResample(TranscriptionRequest request, int targetSampleRateHz) throws IOException {
        if (request == null) {
            throw new IllegalArgumentException("TranscriptionRequest must not be null");
        }
        float[] samples;
        int sourceRate;
        if (request.getSamples() != null) {
            samples = request.getSamples();
            sourceRate = request.getSampleRateHz() > 0 ? request.getSampleRateHz() : targetSampleRateHz;
        } else if (request.getAudioFile() != null) {
            sourceRate = AudioLoader.getSampleRate(request.getAudioFile().toFile());
            INDArray loaded = AudioLoader.loadWav(request.getAudioFile().toFile());
            try {
                samples = loaded.data().asFloat();
            } finally {
                loaded.close();
            }
        } else {
            throw new IllegalArgumentException("TranscriptionRequest must provide audioFile or samples");
        }
        if (sourceRate != targetSampleRateHz && samples.length > 0) {
            return AudioResampler.resample(samples, sourceRate, targetSampleRateHz);
        }
        return samples;
    }

    /**
     * Split mono PCM samples into windows of at most {@code maxChunkSeconds}, preferring
     * low-energy silence dips near each cut boundary and retaining {@code overlapSeconds}
     * context so words straddling boundaries are not clipped.
     */
    public static List<AudioChunkWindow> split(float[] samples,
                                               int sampleRateHz,
                                               double maxChunkSeconds,
                                               double overlapSeconds) {
        if (samples == null || samples.length == 0) {
            return Collections.emptyList();
        }
        int sr = Math.max(1, sampleRateHz);
        int maxSamples = Math.max(sr, (int) Math.round(Math.max(1.0, maxChunkSeconds) * sr));
        int overlapSamples = Math.max(0, Math.min(maxSamples / 3, (int) Math.round(Math.max(0.0, overlapSeconds) * sr)));

        if (samples.length <= maxSamples) {
            return Collections.singletonList(
                    new AudioChunkWindow(samples, 0.0, (double) samples.length / sr));
        }

        List<AudioChunkWindow> chunks = new ArrayList<>();
        int start = 0;
        int searchWindow = Math.min(sr * 3, maxSamples / 5);
        int rmsFrame = Math.max(1, sr / 50); // 20ms frames

        while (start < samples.length) {
            int nominalEnd = Math.min(samples.length, start + maxSamples);
            int end = nominalEnd;
            if (nominalEnd < samples.length && searchWindow > rmsFrame) {
                int searchStart = Math.max(start + maxSamples / 2, nominalEnd - searchWindow);
                end = findLowestEnergyPoint(samples, searchStart, nominalEnd, rmsFrame);
            }
            if (end <= start) {
                end = nominalEnd;
            }
            float[] slice = Arrays.copyOfRange(samples, start, end);
            chunks.add(new AudioChunkWindow(slice, (double) start / sr, (double) slice.length / sr));
            if (end >= samples.length) {
                break;
            }
            int nextStart = end - overlapSamples;
            start = Math.max(start + Math.max(1, maxSamples / 4), nextStart);
        }
        return chunks;
    }

    private static int findLowestEnergyPoint(float[] samples, int from, int to, int frameLen) {
        double minEnergy = Double.MAX_VALUE;
        int bestPos = to;
        for (int pos = from; pos + frameLen <= to; pos += frameLen) {
            double energy = 0.0;
            for (int i = pos; i < pos + frameLen; i++) {
                double s = samples[i];
                energy += s * s;
            }
            if (energy < minEnergy) {
                minEnergy = energy;
                bestPos = pos + frameLen / 2;
            }
        }
        return bestPos;
    }

    /**
     * Merge text from consecutive overlapping chunks by trimming a matching suffix/prefix
     * word overlap (up to 8 words).
     */
    public static String mergeOverlappingText(String existing, String nextChunkText) {
        String a = existing == null ? "" : existing.trim();
        String b = nextChunkText == null ? "" : nextChunkText.trim();
        if (a.isEmpty()) return b;
        if (b.isEmpty()) return a;

        String[] aWords = a.split("\\s+");
        String[] bWords = b.split("\\s+");
        int maxOverlap = Math.min(8, Math.min(aWords.length, bWords.length));
        int bestOverlap = 0;

        for (int k = maxOverlap; k >= 1; k--) {
            boolean matches = true;
            for (int i = 0; i < k; i++) {
                String aw = normalizeWord(aWords[aWords.length - k + i]);
                String bw = normalizeWord(bWords[i]);
                if (!aw.equals(bw)) {
                    matches = false;
                    break;
                }
            }
            if (matches) {
                bestOverlap = k;
                break;
            }
        }

        if (bestOverlap == 0) {
            return a + " " + b;
        }
        StringBuilder sb = new StringBuilder(a);
        for (int i = bestOverlap; i < bWords.length; i++) {
            sb.append(' ').append(bWords[i]);
        }
        return sb.toString();
    }

    private static String normalizeWord(String w) {
        return w.toLowerCase(Locale.ROOT).replaceAll("^[^a-z0-9]+|[^a-z0-9]+$", "");
    }
}
