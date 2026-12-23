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

package org.eclipse.deeplearning4j.audio.codec;

/**
 * Unified neural audio codec contract for encoding PCM waveforms into discrete multi-codebook
 * acoustic tokens and decoding discrete tokens back into mono PCM waveforms.
 *
 * <p>Supports modern multi-codebook audio-LM codecs including Zyphra ZAC-1 (ZONOS3-Small,
 * 10 codebooks @ 15 Hz, 44.1 kHz), SNAC (Orpheus TTS), DAC / EnCodec / Mimi (Chatterbox, CSM).</p>
 */
public interface NeuralAudioCodec extends AutoCloseable {

    /** Native mono PCM sample rate in Hz (e.g. 44100 or 24000). */
    int getSampleRateHz();

    /** Acoustic frame rate in frames per second (e.g. 15.0 for ZAC-1, 12.5 for Mimi). */
    double getFrameRateHz();

    /** Number of RVQ/residual codebooks per frame (e.g. 10 for ZAC-1). */
    int getNumCodebooks();

    /** Vocabulary size of each codebook (e.g. 4096 for ZAC-1). */
    int getCodebookSize();

    /**
     * Encode mono PCM float32 samples into discrete codebook indices shaped
     * {@code [numFrames][numCodebooks]}.
     */
    int[][] encode(float[] pcmSamples, int sampleRateHz) throws Exception;

    /**
     * Decode discrete codebook indices shaped {@code [numFrames][numCodebooks]} into mono
     * PCM float32 samples at {@link #getSampleRateHz()}.
     */
    float[] decode(int[][] codes) throws Exception;

    @Override
    default void close() throws Exception {
        // No-op by default.
    }
}
