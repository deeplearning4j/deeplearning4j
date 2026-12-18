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
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * Describes a completed model-generated media file (image, audio, or video).
 *
 * <p>Generators write completed artifacts to a serving-owned output directory
 * instead of returning raw whole-file byte arrays in memory.</p>
 */
public final class GeneratedMediaArtifact {

    private final Path completedFile;
    private final MediaModality modality;
    private final String mediaType;
    private final String modelId;
    private final String modelVersion;
    private final String configurationVersion;
    private final double confidence;
    private final Map<String, Object> metadata;

    public GeneratedMediaArtifact(Path completedFile,
                                  MediaModality modality,
                                  String mediaType,
                                  String modelId,
                                  String modelVersion,
                                  String configurationVersion,
                                  double confidence,
                                  Map<String, Object> metadata) {
        this.completedFile = Objects.requireNonNull(completedFile, "completedFile");
        this.modality = Objects.requireNonNull(modality, "modality");
        this.mediaType = requireNonBlank(mediaType, "mediaType");
        if (!this.mediaType.toLowerCase(Locale.ROOT).startsWith(modality.mediaTypePrefix())) {
            throw new IllegalArgumentException(
                    "mediaType '" + this.mediaType + "' must start with '" + modality.mediaTypePrefix() + "'");
        }
        this.modelId = requireNonBlank(modelId, "modelId");
        this.modelVersion = requireNonBlank(modelVersion, "modelVersion");
        this.configurationVersion = requireNonBlank(configurationVersion, "configurationVersion");
        if (!Double.isFinite(confidence) || confidence < 0.0d || confidence > 1.0d) {
            throw new IllegalArgumentException("confidence must be between 0 and 1");
        }
        this.confidence = confidence;
        this.metadata = immutableMap(metadata);
    }

    public Path getCompletedFile() {
        return completedFile;
    }

    public MediaModality getModality() {
        return modality;
    }

    public String getMediaType() {
        return mediaType;
    }

    public String getModelId() {
        return modelId;
    }

    public String getModelVersion() {
        return modelVersion;
    }

    public String getConfigurationVersion() {
        return configurationVersion;
    }

    public double getConfidence() {
        return confidence;
    }

    public Map<String, Object> getMetadata() {
        return metadata;
    }

    private static String requireNonBlank(String value, String field) {
        if (value == null || value.trim().isEmpty()) {
            throw new IllegalArgumentException(field + " must not be blank");
        }
        return value;
    }

    private static Map<String, Object> immutableMap(Map<String, Object> source) {
        if (source == null || source.isEmpty()) {
            return Collections.emptyMap();
        }
        Map<String, Object> copy = new LinkedHashMap<>();
        source.forEach((key, value) -> copy.put(
                Objects.requireNonNull(key, "metadata key"), immutableValue(value)));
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
}
