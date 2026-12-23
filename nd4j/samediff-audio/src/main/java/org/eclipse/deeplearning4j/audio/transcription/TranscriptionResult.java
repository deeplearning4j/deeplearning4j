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
import lombok.Singular;
import lombok.Value;

import java.util.List;
import java.util.Map;

/**
 * Unified speech-to-text transcription output across all {@link SpeechTranscriber}
 * implementations (Whisper, Parakeet TDT/CTC, Wav2Vec2/HuBERT, Moonshine, ZONOS3-Small).
 */
@Value
@Builder
public class TranscriptionResult {

    String text;
    String language;

    @Builder.Default
    double durationSeconds = 0.0;

    @Singular
    List<TranscriptionSegment> segments;

    @Singular("metadataEntry")
    Map<String, Object> metadata;
}
