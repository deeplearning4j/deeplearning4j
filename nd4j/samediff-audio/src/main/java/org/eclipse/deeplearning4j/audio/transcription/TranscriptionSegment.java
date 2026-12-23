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

/**
 * A single timestamped segment of a speech-to-text transcript.
 */
@Value
@Builder
public class TranscriptionSegment {

    double startSeconds;
    double endSeconds;
    String text;

    @Builder.Default
    double confidence = -1.0;

    int[] tokens;
    String speaker;
}
