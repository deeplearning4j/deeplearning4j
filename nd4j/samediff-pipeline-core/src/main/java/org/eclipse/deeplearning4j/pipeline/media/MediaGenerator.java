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

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * A loaded generative model (image, audio, or video) that materializes completed
 * media artifacts inside a serving-owned output directory.
 *
 * <p>Implementations supporting batched tensor inference may override
 * {@link #generateBatch(List, Path)} to run multiple requests together.</p>
 */
public interface MediaGenerator extends AutoCloseable {

    MediaModality modality();

    GeneratedMediaArtifact generate(MediaGenerationRequest request, Path outputDirectory) throws Exception;

    default List<GeneratedMediaArtifact> generateBatch(List<MediaGenerationRequest> requests,
                                                       Path outputDirectory) throws Exception {
        Objects.requireNonNull(requests, "requests");
        Objects.requireNonNull(outputDirectory, "outputDirectory");
        List<GeneratedMediaArtifact> results = new ArrayList<>(requests.size());
        for (MediaGenerationRequest request : requests) {
            results.add(generate(request, outputDirectory));
        }
        return results;
    }

    @Override
    default void close() throws Exception {
        // No-op by default.
    }
}
