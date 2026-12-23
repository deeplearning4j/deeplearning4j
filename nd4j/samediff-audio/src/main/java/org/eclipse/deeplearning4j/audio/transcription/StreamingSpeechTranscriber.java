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

import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Extension of {@link SpeechTranscriber} for incremental segment-by-segment transcription
 * with cooperative cancellation (mirroring
 * {@link org.eclipse.deeplearning4j.audio.synthesis.StreamingAudioGenerator}).
 */
public interface StreamingSpeechTranscriber extends SpeechTranscriber {

    /**
     * Transcribe {@code request} incrementally, emitting each {@link TranscriptionSegment}
     * to {@code segmentConsumer} as it becomes available and checking {@code cancelled}
     * between chunks/segments.
     */
    TranscriptionResult transcribeStreaming(TranscriptionRequest request,
                                            BooleanSupplier cancelled,
                                            Consumer<TranscriptionSegment> segmentConsumer) throws Exception;

    default TranscriptionResult transcribeStreaming(TranscriptionRequest request,
                                                    Consumer<TranscriptionSegment> segmentConsumer) throws Exception {
        return transcribeStreaming(request, () -> false, segmentConsumer);
    }
}
