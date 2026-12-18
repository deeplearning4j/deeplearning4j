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
 * High-quality mono float32 sample-rate converter using Hann-windowed sinc interpolation
 * with automatic anti-aliasing low-pass scaling on downsampling.
 *
 * <p>Useful when mixing TTS voices with different native sample rates (for example,
 * 16 kHz / 22.05 kHz Piper VITS voices and 24 kHz Kokoro-82M voices) onto a single
 * playback stream.</p>
 */
public final class AudioResampler {

    private static final int DEFAULT_HALF_TAPS = 16;

    private AudioResampler() {
    }

    /**
     * Resample mono float32 samples from {@code sourceSampleRateHz} to {@code targetSampleRateHz}.
     */
    public static float[] resample(float[] samples, int sourceSampleRateHz, int targetSampleRateHz) {
        return resample(samples, sourceSampleRateHz, targetSampleRateHz, DEFAULT_HALF_TAPS);
    }

    /**
     * Resample mono float32 samples with an explicit half-filter tap count.
     */
    public static float[] resample(float[] samples,
                                   int sourceSampleRateHz,
                                   int targetSampleRateHz,
                                   int halfTaps) {
        Objects.requireNonNull(samples, "samples");
        if (sourceSampleRateHz <= 0) {
            throw new IllegalArgumentException("sourceSampleRateHz must be positive, got: " + sourceSampleRateHz);
        }
        if (targetSampleRateHz <= 0) {
            throw new IllegalArgumentException("targetSampleRateHz must be positive, got: " + targetSampleRateHz);
        }
        if (halfTaps < 1) {
            throw new IllegalArgumentException("halfTaps must be >= 1, got: " + halfTaps);
        }
        if (samples.length == 0 || sourceSampleRateHz == targetSampleRateHz) {
            return Arrays.copyOf(samples, samples.length);
        }

        double ratio = (double) targetSampleRateHz / (double) sourceSampleRateHz;
        int outLen = Math.max(1, (int) Math.round(samples.length * ratio));
        float[] output = new float[outLen];

        // When downsampling (ratio < 1), scale the sinc cutoff by ratio to prevent aliasing.
        double cutoff = Math.min(1.0d, ratio);
        double filterRadius = halfTaps / cutoff;

        for (int i = 0; i < outLen; i++) {
            double srcPos = i / ratio;
            int minIdx = Math.max(0, (int) Math.ceil(srcPos - filterRadius));
            int maxIdx = Math.min(samples.length - 1, (int) Math.floor(srcPos + filterRadius));

            double sum = 0.0d;
            double weightSum = 0.0d;
            for (int j = minIdx; j <= maxIdx; j++) {
                double dx = srcPos - j;
                double u = dx / filterRadius;
                if (Math.abs(u) >= 1.0d) {
                    continue;
                }
                // Hann window over [-filterRadius, +filterRadius]
                double window = 0.5d * (1.0d + Math.cos(Math.PI * u));
                double w = sinc(dx * cutoff) * window * cutoff;
                sum += samples[j] * w;
                weightSum += w;
            }
            output[i] = weightSum > 1e-12d ? (float) (sum / weightSum) : 0.0f;
        }
        return output;
    }

    private static double sinc(double x) {
        if (Math.abs(x) < 1e-9d) {
            return 1.0d;
        }
        double px = Math.PI * x;
        return Math.sin(px) / px;
    }
}
