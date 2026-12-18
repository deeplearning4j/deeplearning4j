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

package org.eclipse.deeplearning4j.audio.synthesis;

import java.util.Arrays;
import java.util.Objects;

/**
 * One synthesized mono waveform chunk emitted by streaming TTS synthesis.
 *
 * <p>Holds plain JVM {@code float[]} samples so consumers can play, stream, or queue
 * chunks asynchronously without retaining native ND4J memory.</p>
 */
public final class AudioChunk {

    private final float[] samples;
    private final int sampleRateHz;
    private final int chunkIndex;
    private final int totalChunks;
    private final String phonemes;

    public AudioChunk(float[] samples,
                      int sampleRateHz,
                      int chunkIndex,
                      int totalChunks,
                      String phonemes) {
        Objects.requireNonNull(samples, "samples");
        if (sampleRateHz <= 0) {
            throw new IllegalArgumentException("sampleRateHz must be positive, got: " + sampleRateHz);
        }
        if (chunkIndex < 0) {
            throw new IllegalArgumentException("chunkIndex must be non-negative, got: " + chunkIndex);
        }
        if (totalChunks <= 0 || chunkIndex >= totalChunks) {
            throw new IllegalArgumentException(
                    "Invalid chunk index " + chunkIndex + " for totalChunks=" + totalChunks);
        }
        this.samples = samples;
        this.sampleRateHz = sampleRateHz;
        this.chunkIndex = chunkIndex;
        this.totalChunks = totalChunks;
        this.phonemes = phonemes != null ? phonemes : "";
    }

    /**
     * Raw mono float32 samples (caller should treat as read-only or copy if mutating).
     */
    public float[] getSamples() {
        return samples;
    }

    /**
     * Defensive copy of the mono float32 samples.
     */
    public float[] copySamples() {
        return Arrays.copyOf(samples, samples.length);
    }

    public int getSampleCount() {
        return samples.length;
    }

    public int getSampleRateHz() {
        return sampleRateHz;
    }

    public int getChunkIndex() {
        return chunkIndex;
    }

    public int getTotalChunks() {
        return totalChunks;
    }

    public boolean isLastChunk() {
        return chunkIndex == totalChunks - 1;
    }

    public String getPhonemes() {
        return phonemes;
    }

    public double getDurationSeconds() {
        return samples.length / (double) sampleRateHz;
    }

    public long getDurationMs() {
        return Math.round(getDurationSeconds() * 1000.0d);
    }

    /**
     * Encode this chunk as 16-bit little-endian signed PCM ({@code pcm_s16le}) using clamping.
     */
    public byte[] toPcm16Le() {
        return PcmWavFileWriter.encodePcm16Le(samples, PcmWavFileWriter.OutOfRangeBehavior.CLAMP);
    }

    /**
     * Encode this chunk as 16-bit little-endian signed PCM ({@code pcm_s16le}) with the given out-of-range policy.
     */
    public byte[] toPcm16Le(PcmWavFileWriter.OutOfRangeBehavior outOfRangeBehavior) {
        return PcmWavFileWriter.encodePcm16Le(samples, outOfRangeBehavior);
    }

    /**
     * Return a new {@link AudioChunk} resampled to {@code targetSampleRateHz}.
     */
    public AudioChunk resample(int targetSampleRateHz) {
        if (targetSampleRateHz == sampleRateHz) {
            return this;
        }
        float[] resampled = AudioResampler.resample(samples, sampleRateHz, targetSampleRateHz);
        return new AudioChunk(resampled, targetSampleRateHz, chunkIndex, totalChunks, phonemes);
    }
}
