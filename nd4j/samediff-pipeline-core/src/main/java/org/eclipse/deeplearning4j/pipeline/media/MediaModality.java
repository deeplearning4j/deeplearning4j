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

import java.util.Locale;

/**
 * Supported generative media modalities for SameDiff pipelines and serving backends.
 */
public enum MediaModality {
    IMAGE("image", "image/"),
    AUDIO("audio", "audio/"),
    VIDEO("video", "video/"),
    TEXT("text", "text/");

    private final String id;
    private final String mediaTypePrefix;

    MediaModality(String id, String mediaTypePrefix) {
        this.id = id;
        this.mediaTypePrefix = mediaTypePrefix;
    }

    public String id() {
        return id;
    }

    public String mediaTypePrefix() {
        return mediaTypePrefix;
    }

    public static MediaModality fromString(String value) {
        if (value == null || value.trim().isEmpty()) {
            throw new IllegalArgumentException("modality must not be blank");
        }
        String normalized = value.trim().toLowerCase(Locale.ROOT);
        for (MediaModality modality : values()) {
            if (modality.id.equals(normalized) || modality.name().equalsIgnoreCase(normalized)) {
                return modality;
            }
        }
        throw new IllegalArgumentException("Unsupported media modality: " + value);
    }
}
