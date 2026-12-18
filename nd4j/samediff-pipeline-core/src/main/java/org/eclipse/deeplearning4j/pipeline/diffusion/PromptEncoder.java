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

package org.eclipse.deeplearning4j.pipeline.diffusion;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.charset.StandardCharsets;

/**
 * Encodes a text prompt into conditioning tokens or embeddings for image/video
 * generation models.
 */
@FunctionalInterface
public interface PromptEncoder {

    /**
     * Encode {@code prompt} into a batch-1 conditioning tensor (e.g., token IDs
     * {@code [1, seqLen]} or text embeddings {@code [1, seqLen, hiddenDim]}).
     */
    INDArray encode(String prompt) throws Exception;

    /**
     * Deterministic UTF-8 byte token encoder padded/truncated to {@code maxTokens}.
     * Useful for byte-level models and self-contained pipelines without an external tokenizer.
     */
    static PromptEncoder utf8Bytes(int maxTokens, DataType dataType) {
        if (maxTokens <= 0) {
            throw new IllegalArgumentException("maxTokens must be positive");
        }
        DataType dtype = dataType != null ? dataType : DataType.INT64;
        return prompt -> {
            byte[] raw = (prompt == null ? "" : prompt).getBytes(StandardCharsets.UTF_8);
            int len = Math.min(raw.length, maxTokens);
            long[] tokens = new long[maxTokens];
            for (int i = 0; i < len; i++) {
                tokens[i] = raw[i] & 0xFFL;
            }
            INDArray arr = Nd4j.createFromArray(tokens).reshape(1, maxTokens);
            if (arr.dataType() != dtype) {
                INDArray cast = arr.castTo(dtype);
                arr.close();
                return cast;
            }
            return arr;
        };
    }
}
