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

package org.eclipse.deeplearning4j.audio.feature;

import lombok.Builder;
import lombok.Getter;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

/**
 * NVIDIA NeMo-compatible log-mel spectrogram feature extractor used by
 * Parakeet TDT v2 (80 bins), Parakeet TDT v3 (128 bins), Parakeet CTC,
 * FastConformer, and Canary models.
 *
 * <p>Implements exact NeMo {@code AudioToMelSpectrogramPreprocessor} semantics:
 * pre-emphasis ({@code 0.97}), centered Hann-windowed STFT ({@code nFft=512, win=400, hop=160}),
 * Slaney-normalized triangular mel filterbank, {@code log(mel + 2^-24)}, and optional
 * per-feature unbiased mean/std normalization.</p>
 */
@Getter
public class NeMoMelSpectrogram {

    private static final float LOG_GUARD = (float) Math.pow(2.0, -24); // 5.9604645e-8
    private static final float NORM_EPS = 1e-5f;

    private final int sampleRate;
    private final int nMels;
    private final int nFft;
    private final int winLength;
    private final int hopLength;
    private final float preEmphasis;
    private final float fMin;
    private final float fMax;
    private final boolean perFeatureNormalize;

    private final float[] hannWindow;
    private final float[][] melFilterbank; // [nMels][nFft/2 + 1]

    @Builder
    public NeMoMelSpectrogram(Integer sampleRate,
                              Integer nMels,
                              Integer nFft,
                              Integer winLength,
                              Integer hopLength,
                              Float preEmphasis,
                              Float fMin,
                              Float fMax,
                              Boolean perFeatureNormalize) {
        this.sampleRate = sampleRate != null ? sampleRate : 16000;
        this.nMels = nMels != null ? nMels : 80;
        this.nFft = nFft != null ? nFft : 512;
        this.winLength = winLength != null ? winLength : 400;
        this.hopLength = hopLength != null ? hopLength : 160;
        this.preEmphasis = preEmphasis != null ? preEmphasis : 0.97f;
        this.fMin = fMin != null ? fMin : 0.0f;
        this.fMax = fMax != null ? fMax : (this.sampleRate / 2.0f);
        this.perFeatureNormalize = perFeatureNormalize != null ? perFeatureNormalize : true;

        if ((this.nFft & (this.nFft - 1)) != 0) {
            throw new IllegalArgumentException("nFft must be a power of 2, got " + this.nFft);
        }
        this.hannWindow = buildHannWindow(this.winLength);
        this.melFilterbank = buildSlaneyMelFilterbank(this.sampleRate, this.nFft, this.nMels, this.fMin, this.fMax);
    }

    /** Preset for NVIDIA Parakeet TDT v2 / Parakeet CTC / FastConformer (80 mel bins, 16 kHz). */
    public static NeMoMelSpectrogram parakeetV2() {
        return NeMoMelSpectrogram.builder().nMels(80).build();
    }

    /** Preset for NVIDIA Parakeet TDT v3 / Canary (128 mel bins, 16 kHz). */
    public static NeMoMelSpectrogram parakeetV3() {
        return NeMoMelSpectrogram.builder().nMels(128).build();
    }

    /** Preset with configurable mel bin count (80 or 128). */
    public static NeMoMelSpectrogram forMelBins(int nMels) {
        return NeMoMelSpectrogram.builder().nMels(nMels).build();
    }

    /**
     * Extract log-mel features as a FLOAT32 {@link INDArray} of shape {@code [1, nMels, numFrames]}.
     */
    public INDArray extractFeatures(float[] monoSamples) {
        float[][] features = extractFeatureMatrix(monoSamples);
        int numFrames = features.length == 0 ? 0 : features[0].length;
        float[] flat = new float[nMels * numFrames];
        for (int m = 0; m < nMels; m++) {
            System.arraycopy(features[m], 0, flat, m * numFrames, numFrames);
        }
        return Nd4j.create(flat, new long[]{1, nMels, numFrames}, DataType.FLOAT);
    }

    /**
     * Extract log-mel features as a 2D array {@code [nMels][numFrames]}.
     */
    public float[][] extractFeatureMatrix(float[] monoSamples) {
        if (monoSamples == null || monoSamples.length == 0) {
            return new float[nMels][0];
        }

        // 1. Pre-emphasis: y[0] = x[0], y[t] = x[t] - preemph * x[t-1]
        int len = monoSamples.length;
        float[] emphasized = new float[len];
        emphasized[0] = monoSamples[0];
        if (preEmphasis != 0.0f) {
            for (int i = 1; i < len; i++) {
                emphasized[i] = monoSamples[i] - preEmphasis * monoSamples[i - 1];
            }
        } else {
            System.arraycopy(monoSamples, 0, emphasized, 0, len);
        }

        // 2. Center zero-padding (nFft / 2 on each side, matching NeMo pad_mode="constant")
        int pad = nFft / 2;
        float[] padded = new float[len + 2 * pad];
        System.arraycopy(emphasized, 0, padded, pad, len);

        int numFrames = 1 + (padded.length - nFft) / hopLength;
        if (numFrames <= 0) {
            numFrames = 1;
        }
        int numBins = nFft / 2 + 1;
        int winOffset = (nFft - winLength) / 2;

        float[][] logMel = new float[nMels][numFrames];
        double[] re = new double[nFft];
        double[] im = new double[nFft];
        float[] power = new float[numBins];

        for (int f = 0; f < numFrames; f++) {
            int frameStart = f * hopLength;
            java.util.Arrays.fill(re, 0.0);
            java.util.Arrays.fill(im, 0.0);

            for (int i = 0; i < winLength; i++) {
                int idx = frameStart + winOffset + i;
                if (idx >= 0 && idx < padded.length) {
                    re[winOffset + i] = padded[idx] * hannWindow[i];
                }
            }

            fftRadix2(re, im);

            for (int k = 0; k < numBins; k++) {
                power[k] = (float) (re[k] * re[k] + im[k] * im[k]);
            }

            for (int m = 0; m < nMels; m++) {
                float[] filter = melFilterbank[m];
                double sum = 0.0;
                for (int k = 0; k < numBins; k++) {
                    if (filter[k] != 0.0f) {
                        sum += filter[k] * power[k];
                    }
                }
                logMel[m][f] = (float) Math.log(sum + LOG_GUARD);
            }
        }

        // 3. Per-feature normalization (NeMo normalize="per_feature", unbiased std)
        if (perFeatureNormalize && numFrames > 1) {
            for (int m = 0; m < nMels; m++) {
                float[] row = logMel[m];
                double sum = 0.0;
                for (int f = 0; f < numFrames; f++) {
                    sum += row[f];
                }
                double mean = sum / numFrames;
                double sq = 0.0;
                for (int f = 0; f < numFrames; f++) {
                    double d = row[f] - mean;
                    sq += d * d;
                }
                double std = Math.sqrt(sq / (numFrames - 1));
                float invStd = (float) (1.0 / (std + NORM_EPS));
                float meanF = (float) mean;
                for (int f = 0; f < numFrames; f++) {
                    row[f] = (row[f] - meanF) * invStd;
                }
            }
        }

        return logMel;
    }

    private static float[] buildHannWindow(int length) {
        float[] w = new float[length];
        if (length <= 1) {
            if (length == 1) w[0] = 1.0f;
            return w;
        }
        // Symmetric Hann window (periodic=False), matching NeMo AudioToMelSpectrogramPreprocessor
        for (int i = 0; i < length; i++) {
            w[i] = (float) (0.5 * (1.0 - Math.cos(2.0 * Math.PI * i / (length - 1))));
        }
        return w;
    }

    private static float[][] buildSlaneyMelFilterbank(int sampleRate, int nFft, int nMels, float fMin, float fMax) {
        int numBins = nFft / 2 + 1;
        float[][] fb = new float[nMels][numBins];

        double minMel = hzToMelSlaney(fMin);
        double maxMel = hzToMelSlaney(fMax);

        double[] melPts = new double[nMels + 2];
        double[] hzPts = new double[nMels + 2];
        for (int i = 0; i < nMels + 2; i++) {
            melPts[i] = minMel + (maxMel - minMel) * i / (nMels + 1);
            hzPts[i] = melToHzSlaney(melPts[i]);
        }

        double[] fftFreqs = new double[numBins];
        for (int k = 0; k < numBins; k++) {
            fftFreqs[k] = (double) k * sampleRate / nFft;
        }

        for (int m = 0; m < nMels; m++) {
            double left = hzPts[m];
            double center = hzPts[m + 1];
            double right = hzPts[m + 2];
            double enorm = 2.0 / (right - left); // Slaney area normalization

            for (int k = 0; k < numBins; k++) {
                double f = fftFreqs[k];
                if (f >= left && f <= center && center > left) {
                    fb[m][k] = (float) (((f - left) / (center - left)) * enorm);
                } else if (f > center && f <= right && right > center) {
                    fb[m][k] = (float) (((right - f) / (right - center)) * enorm);
                }
            }
        }
        return fb;
    }

    // Slaney mel scale (librosa default: linear below 1000 Hz, log above)
    private static double hzToMelSlaney(double hz) {
        double fSp = 200.0 / 3.0;
        double minLogHz = 1000.0;
        double minLogMel = minLogHz / fSp;
        double logStep = Math.log(6.4) / 27.0;
        if (hz >= minLogHz) {
            return minLogMel + Math.log(hz / minLogHz) / logStep;
        }
        return hz / fSp;
    }

    private static double melToHzSlaney(double mel) {
        double fSp = 200.0 / 3.0;
        double minLogHz = 1000.0;
        double minLogMel = minLogHz / fSp;
        double logStep = Math.log(6.4) / 27.0;
        if (mel >= minLogMel) {
            return minLogHz * Math.exp(logStep * (mel - minLogMel));
        }
        return mel * fSp;
    }

    /** In-place iterative Cooley-Tukey radix-2 FFT. */
    static void fftRadix2(double[] re, double[] im) {
        int n = re.length;
        for (int i = 1, j = 0; i < n; i++) {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) {
                j ^= bit;
            }
            j ^= bit;
            if (i < j) {
                double tr = re[i]; re[i] = re[j]; re[j] = tr;
                double ti = im[i]; im[i] = im[j]; im[j] = ti;
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            double ang = -2.0 * Math.PI / len;
            double wlenRe = Math.cos(ang);
            double wlenIm = Math.sin(ang);
            for (int i = 0; i < n; i += len) {
                double wRe = 1.0;
                double wIm = 0.0;
                int half = len >> 1;
                for (int j = 0; j < half; j++) {
                    double uRe = re[i + j];
                    double uIm = im[i + j];
                    double vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
                    double vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
                    re[i + j] = uRe + vRe;
                    im[i + j] = uIm + vIm;
                    re[i + j + half] = uRe - vRe;
                    im[i + j + half] = uIm - vIm;
                    double nextWRe = wRe * wlenRe - wIm * wlenIm;
                    wIm = wRe * wlenIm + wIm * wlenRe;
                    wRe = nextWRe;
                }
            }
        }
    }
}
