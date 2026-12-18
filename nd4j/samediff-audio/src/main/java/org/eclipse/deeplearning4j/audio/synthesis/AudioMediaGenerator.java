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

import org.eclipse.deeplearning4j.pipeline.media.GeneratedMediaArtifact;
import org.eclipse.deeplearning4j.pipeline.media.MediaGenerationRequest;
import org.eclipse.deeplearning4j.pipeline.media.MediaGenerator;
import org.eclipse.deeplearning4j.pipeline.media.MediaModality;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/**
 * Adapts any {@link AudioFileGenerator} (such as {@link SameDiffWaveformGenerator} or
 * {@link org.eclipse.deeplearning4j.audio.kokoro.KokoroTtsModel}) to the unified
 * {@link MediaGenerator} contract.
 */
public final class AudioMediaGenerator implements MediaGenerator {

    private final AudioFileGenerator delegate;

    public AudioMediaGenerator(AudioFileGenerator delegate) {
        this.delegate = Objects.requireNonNull(delegate, "delegate");
    }

    @Override
    public MediaModality modality() {
        return MediaModality.AUDIO;
    }

    @Override
    public GeneratedMediaArtifact generate(MediaGenerationRequest request, Path outputDirectory) throws Exception {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(outputDirectory, "outputDirectory");

        Map<String, Object> cfg = new LinkedHashMap<>(request.getParameters());
        if (request.getSpeed() != null && !cfg.containsKey("speed")) {
            cfg.put("speed", request.getSpeed());
        }
        AudioSynthesisRequest audioRequest = new AudioSynthesisRequest(
                request.getRunId(),
                request.getPrompt(),
                request.getVoice(),
                request.getLanguage(),
                cfg);

        GeneratedAudioFile generated = delegate.generate(audioRequest, outputDirectory);
        return new GeneratedMediaArtifact(
                generated.getCompletedFile(),
                MediaModality.AUDIO,
                generated.getMediaType(),
                generated.getModelId(),
                generated.getModelVersion(),
                generated.getConfigurationVersion(),
                generated.getConfidence(),
                generated.getConfigurationEvidence());
    }

    @Override
    public void close() throws Exception {
        delegate.close();
    }
}
