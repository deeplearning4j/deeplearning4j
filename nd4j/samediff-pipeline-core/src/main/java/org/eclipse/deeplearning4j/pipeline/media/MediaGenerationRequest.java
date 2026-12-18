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

package org.eclipse.deeplearning4j.pipeline.media;

import java.lang.reflect.Array;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;

/**
 * Immutable model-level request for generating image, audio, or video media.
 * Transport, authentication, and artifact retention remain the responsibility of
 * the serving layer.
 */
public final class MediaGenerationRequest {

    private final UUID runId;
    private final String prompt;
    private final String negativePrompt;
    private final Integer width;
    private final Integer height;
    private final Integer numFrames;
    private final Double fps;
    private final Integer numInferenceSteps;
    private final Double guidanceScale;
    private final Long seed;
    private final String voice;
    private final String language;
    private final Double speed;
    private final String outputFormat;
    private final Path conditioningImagePath;
    private final Path conditioningAudioPath;
    private final Map<String, Object> parameters;

    private MediaGenerationRequest(Builder builder) {
        this.runId = builder.runId != null ? builder.runId : UUID.randomUUID();
        boolean hasPrompt = builder.prompt != null && !builder.prompt.trim().isEmpty();
        boolean hasConditioning = builder.conditioningImagePath != null || builder.conditioningAudioPath != null;
        if (!hasPrompt && !hasConditioning) {
            throw new IllegalArgumentException("prompt or a conditioning input path is required");
        }
        this.prompt = builder.prompt == null ? "" : builder.prompt;
        this.negativePrompt = builder.negativePrompt == null ? "" : builder.negativePrompt;
        if (builder.width != null && builder.width <= 0) {
            throw new IllegalArgumentException("width must be positive");
        }
        if (builder.height != null && builder.height <= 0) {
            throw new IllegalArgumentException("height must be positive");
        }
        if (builder.numFrames != null && builder.numFrames <= 0) {
            throw new IllegalArgumentException("numFrames must be positive");
        }
        if (builder.fps != null && (!Double.isFinite(builder.fps) || builder.fps <= 0.0d)) {
            throw new IllegalArgumentException("fps must be finite and positive");
        }
        if (builder.numInferenceSteps != null && builder.numInferenceSteps <= 0) {
            throw new IllegalArgumentException("numInferenceSteps must be positive");
        }
        if (builder.guidanceScale != null && (!Double.isFinite(builder.guidanceScale) || builder.guidanceScale < 0.0d)) {
            throw new IllegalArgumentException("guidanceScale must be finite and non-negative");
        }
        if (builder.speed != null && (!Double.isFinite(builder.speed) || builder.speed <= 0.0d)) {
            throw new IllegalArgumentException("speed must be finite and positive");
        }
        this.width = builder.width;
        this.height = builder.height;
        this.numFrames = builder.numFrames;
        this.fps = builder.fps;
        this.numInferenceSteps = builder.numInferenceSteps;
        this.guidanceScale = builder.guidanceScale;
        this.seed = builder.seed;
        this.voice = builder.voice == null ? "" : builder.voice;
        this.language = builder.language == null ? "" : builder.language;
        this.speed = builder.speed;
        this.outputFormat = builder.outputFormat == null ? "" : builder.outputFormat.trim();
        this.conditioningImagePath = builder.conditioningImagePath;
        this.conditioningAudioPath = builder.conditioningAudioPath;
        this.parameters = immutableMap(builder.parameters);
    }

    public static Builder builder() {
        return new Builder();
    }

    public UUID getRunId() {
        return runId;
    }

    public String getPrompt() {
        return prompt;
    }

    public String getNegativePrompt() {
        return negativePrompt;
    }

    public Integer getWidth() {
        return width;
    }

    public Integer getHeight() {
        return height;
    }

    public Integer getNumFrames() {
        return numFrames;
    }

    public Double getFps() {
        return fps;
    }

    public Integer getNumInferenceSteps() {
        return numInferenceSteps;
    }

    public Double getGuidanceScale() {
        return guidanceScale;
    }

    public Long getSeed() {
        return seed;
    }

    public String getVoice() {
        return voice;
    }

    public String getLanguage() {
        return language;
    }

    public Double getSpeed() {
        return speed;
    }

    public String getOutputFormat() {
        return outputFormat;
    }

    public Path getConditioningImagePath() {
        return conditioningImagePath;
    }

    public Path getConditioningAudioPath() {
        return conditioningAudioPath;
    }

    public Map<String, Object> getParameters() {
        return parameters;
    }

    private static Map<String, Object> immutableMap(Map<String, Object> source) {
        if (source == null || source.isEmpty()) {
            return Collections.emptyMap();
        }
        Map<String, Object> copy = new LinkedHashMap<>();
        source.forEach((key, value) -> copy.put(
                Objects.requireNonNull(key, "parameter key"), immutableValue(value)));
        return Collections.unmodifiableMap(copy);
    }

    private static Object immutableValue(Object value) {
        if (value instanceof Map<?, ?>) {
            Map<?, ?> map = (Map<?, ?>) value;
            Map<Object, Object> copy = new LinkedHashMap<>();
            map.forEach((k, v) -> copy.put(k, immutableValue(v)));
            return Collections.unmodifiableMap(copy);
        }
        if (value instanceof Collection<?>) {
            Collection<?> col = (Collection<?>) value;
            List<Object> copy = new ArrayList<>(col.size());
            col.forEach(item -> copy.add(immutableValue(item)));
            return Collections.unmodifiableList(copy);
        }
        if (value != null && value.getClass().isArray()) {
            int length = Array.getLength(value);
            List<Object> copy = new ArrayList<>(length);
            for (int i = 0; i < length; i++) {
                copy.add(immutableValue(Array.get(value, i)));
            }
            return Collections.unmodifiableList(copy);
        }
        return value;
    }

    public static final class Builder {
        private UUID runId;
        private String prompt;
        private String negativePrompt;
        private Integer width;
        private Integer height;
        private Integer numFrames;
        private Double fps;
        private Integer numInferenceSteps;
        private Double guidanceScale;
        private Long seed;
        private String voice;
        private String language;
        private Double speed;
        private String outputFormat;
        private Path conditioningImagePath;
        private Path conditioningAudioPath;
        private Map<String, Object> parameters = new LinkedHashMap<>();

        public Builder runId(UUID runId) {
            this.runId = runId;
            return this;
        }

        public Builder prompt(String prompt) {
            this.prompt = prompt;
            return this;
        }

        public Builder negativePrompt(String negativePrompt) {
            this.negativePrompt = negativePrompt;
            return this;
        }

        public Builder width(Integer width) {
            this.width = width;
            return this;
        }

        public Builder height(Integer height) {
            this.height = height;
            return this;
        }

        public Builder numFrames(Integer numFrames) {
            this.numFrames = numFrames;
            return this;
        }

        public Builder fps(Double fps) {
            this.fps = fps;
            return this;
        }

        public Builder numInferenceSteps(Integer numInferenceSteps) {
            this.numInferenceSteps = numInferenceSteps;
            return this;
        }

        public Builder guidanceScale(Double guidanceScale) {
            this.guidanceScale = guidanceScale;
            return this;
        }

        public Builder seed(Long seed) {
            this.seed = seed;
            return this;
        }

        public Builder voice(String voice) {
            this.voice = voice;
            return this;
        }

        public Builder language(String language) {
            this.language = language;
            return this;
        }

        public Builder speed(Double speed) {
            this.speed = speed;
            return this;
        }

        public Builder outputFormat(String outputFormat) {
            this.outputFormat = outputFormat;
            return this;
        }

        public Builder conditioningImagePath(Path conditioningImagePath) {
            this.conditioningImagePath = conditioningImagePath;
            return this;
        }

        public Builder conditioningAudioPath(Path conditioningAudioPath) {
            this.conditioningAudioPath = conditioningAudioPath;
            return this;
        }

        public Builder parameters(Map<String, Object> parameters) {
            this.parameters = parameters == null ? new LinkedHashMap<>() : new LinkedHashMap<>(parameters);
            return this;
        }

        public Builder parameter(String key, Object value) {
            this.parameters.put(Objects.requireNonNull(key, "parameter key"), value);
            return this;
        }

        public MediaGenerationRequest build() {
            return new MediaGenerationRequest(this);
        }
    }
}
