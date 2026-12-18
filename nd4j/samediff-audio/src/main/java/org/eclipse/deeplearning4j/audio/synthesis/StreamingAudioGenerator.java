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

import java.util.function.BooleanSupplier;

/**
 * Extension of {@link AudioFileGenerator} for models capable of real-time chunk-by-chunk
 * audio synthesis without materializing a full audio file on disk first.
 *
 * <p>Downstream serving layers (such as HTTP chunked {@code audio/pcm}, Server-Sent Events,
 * WebSocket voice loops, or pipeline runners) can stream {@link AudioChunk}s directly as each
 * chunk finishes and cooperatively cancel synthesis via {@code cancelled} on client disconnect
 * or barge-in.</p>
 */
public interface StreamingAudioGenerator extends AudioFileGenerator {

    /**
     * Native mono output sample rate in Hz (for example 16000, 22050, or 24000).
     */
    int getSampleRateHz();

    /**
     * Synthesize {@code request} chunk-by-chunk, invoking {@code consumer} as each
     * {@link AudioChunk} completes and checking {@code cancelled} between chunks.
     */
    void synthesizeStreaming(AudioSynthesisRequest request,
                             BooleanSupplier cancelled,
                             AudioChunkConsumer consumer) throws Exception;

    /**
     * Convenience overload without cancellation.
     */
    default void synthesizeStreaming(AudioSynthesisRequest request,
                                     AudioChunkConsumer consumer) throws Exception {
        synthesizeStreaming(request, () -> false, consumer);
    }
}
