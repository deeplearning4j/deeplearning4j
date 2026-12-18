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

import java.io.IOException;

/**
 * Callback receiving synthesized mono {@link AudioChunk}s as each chunk completes,
 * enabling low-latency streaming playback without waiting for full utterance concatenation.
 */
@FunctionalInterface
public interface AudioChunkConsumer {

    void accept(AudioChunk chunk) throws IOException;
}
