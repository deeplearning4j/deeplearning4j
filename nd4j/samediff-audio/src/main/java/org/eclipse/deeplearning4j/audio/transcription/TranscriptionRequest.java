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

import lombok.Builder;
import lombok.Value;

import java.nio.file.Path;
import java.util.Collections;
import java.util.Map;

/**
 * Model-agnostic speech-to-text request. Callers supply either {@code audioFile}
 * or mono PCM float32 {@code samples} + {@code sampleRateHz}.
 */
@Value
@Builder
public class TranscriptionRequest {

    Path audioFile;
    float[] samples;

    @Builder.Default
    int sampleRateHz = 16000;

    /** Optional ISO-639-1 language code (e.g. "en"), or null for auto-detect. */
    String language;

    /** "transcribe" (default) or "translate". */
    @Builder.Default
    String task = "transcribe";

    @Builder.Default
    boolean timestamps = true;

    /** Optional initial text prompt / bias context. */
    String prompt;

    /** Maximum window length in seconds for long-audio chunking (default 30s). */
    @Builder.Default
    double chunkLengthSeconds = 30.0;

    /** Overlap between consecutive long-audio windows in seconds (default 2s). */
    @Builder.Default
    double chunkOverlapSeconds = 2.0;

    /** Beam width for CTC/decoder search (1 = greedy). */
    @Builder.Default
    int beamSize = 1;

    @Builder.Default
    Map<String, Object> extraParams = Collections.emptyMap();

    public static TranscriptionRequest fromFile(Path audioFile) {
        return TranscriptionRequest.builder().audioFile(audioFile).build();
    }

    public static TranscriptionRequest fromSamples(float[] samples, int sampleRateHz) {
        return TranscriptionRequest.builder().samples(samples).sampleRateHz(sampleRateHz).build();
    }
}
