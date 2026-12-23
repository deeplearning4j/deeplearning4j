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

import java.io.File;
import java.nio.file.Path;

/**
 * Unified Speech-to-Text (STT / ASR) contract in {@code samediff-audio}, mirroring
 * {@link org.eclipse.deeplearning4j.audio.synthesis.AudioFileGenerator} for TTS.
 *
 * <p>Implementations include encoder-decoder models (Whisper, Moonshine), neural transducers
 * (NVIDIA Parakeet TDT / RNN-T), CTC acoustic models (Parakeet CTC, Wav2Vec2, HuBERT,
 * SenseVoice), and unified audio-language models (Zyphra ZONOS3-Small).</p>
 */
public interface SpeechTranscriber extends AutoCloseable {

    /**
     * Native mono sample rate expected by this model (typically 16000 Hz or 44100 Hz).
     */
    default int getExpectedSampleRateHz() {
        return 16000;
    }

    /**
     * Transcribe the audio supplied in {@code request}.
     */
    TranscriptionResult transcribe(TranscriptionRequest request) throws Exception;

    default TranscriptionResult transcribe(Path audioFile) throws Exception {
        return transcribe(TranscriptionRequest.fromFile(audioFile));
    }

    default TranscriptionResult transcribe(float[] samples, int sampleRateHz) throws Exception {
        return transcribe(TranscriptionRequest.fromSamples(samples, sampleRateHz));
    }

    @Override
    default void close() throws Exception {
        // No-op by default.
    }
}
