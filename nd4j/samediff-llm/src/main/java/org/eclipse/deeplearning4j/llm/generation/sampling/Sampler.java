/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.llm.generation.sampling;

import org.nd4j.linalg.api.ndarray.INDArray;

/**
 * Interface for token sampling strategies in text generation.
 *
 * <p>Samplers select the next token from a probability distribution
 * over the vocabulary. Different strategies provide trade-offs between
 * determinism and diversity in generated text.</p>
 *
 * <p>Implementations should be thread-safe for use in parallel generation.</p>
 *
 * <p>Example usage:</p>
 * <pre>{@code
 * Sampler sampler = Sampler.fromConfig(config);
 * INDArray logits = model.getLogits();
 * int nextToken = sampler.sample(logits);
 * }</pre>
 *
 * @author Eclipse Deeplearning4j Contributors
 */
public interface Sampler {

    /**
     * Sample the next token from logits.
     *
     * @param logits the raw logits from the model, shape [vocabSize] or [1, vocabSize]
     * @return the sampled token ID
     */
    int sample(INDArray logits);

    /**
     * Sample the next token from logits for a batch.
     *
     * @param logits the raw logits, shape [batchSize, vocabSize]
     * @return array of sampled token IDs, one per batch element
     */
    int[] sampleBatch(INDArray logits);

    /**
     * Sample the next token with the token penalties of {@code config} applied first, against a
     * token history that is already on the device (for example the {@code input_ids} the model
     * just consumed). The penalties run as the native {@code sampling_penalties} op, so neither
     * the logits nor the history cross to the host; the only readback is the sampled id.
     *
     * <p>This default (used by greedy decoding) applies the repetition / frequency / presence
     * penalties and then {@link #sample(INDArray)}; min-p, typical-p and XTC are sampling
     * filters and are not applied, exactly like the native greedy policy
     * ({@code tokenSamplePolicy}'s GREEDY branch).
     * {@link CompositeSampler} overrides it with the full native chain under one seed.</p>
     *
     * @param logits     the raw logits, {@code [V]} or {@code [1, V]}
     * @param config     sampling configuration carrying the penalties; {@code null} = none
     * @param historyIds device-resident token ids ({@code [L]} or {@code [1, L]}, INT32/INT64;
     *                   ids outside {@code [0, V)} are not counted); null or empty = no penalty
     * @return the sampled token ID
     */
    default int sample(INDArray logits, SamplingConfig config, INDArray historyIds) {
        return sample(logits, config, historyIds, StopTokenSuppression.none());
    }

    /**
     * {@link #sample(INDArray, SamplingConfig, INDArray)} preceded by the min-new-tokens stop-token
     * suppression of this decode step - stage 1 of the native pipeline: while {@code stops} is
     * open its ids are masked before the penalties, so EOS / stop tokens cannot be picked before
     * {@code minNewTokens} tokens were generated (unless every other column is masked). The mask
     * rides on the step's first native launch.
     *
     * <p>This default (greedy decoding) runs the suppression and the penalties as ONE
     * {@code sampling_penalties} launch and then {@link #sample(INDArray)}, exactly like the
     * native GREEDY policy.</p>
     *
     * @param stops this step's suppression; {@link StopTokenSuppression#none()} for none
     */
    default int sample(INDArray logits, SamplingConfig config, INDArray historyIds, StopTokenSuppression stops) {
        final INDArray prepared = SamplerUtils.applyTokenPenalties(logits, historyIds, config, stops);
        try {
            return sample(prepared);
        } finally {
            if (prepared != logits) prepared.close();
        }
    }

    /**
     * {@link #sample(INDArray, SamplingConfig, INDArray)} for every row of {@code [B, V]} logits.
     * {@code historyIds} is {@code [L]} / {@code [1, L]} (shared by every row) or {@code [B, L]}
     * (one history per row; pad with {@code -1}, which is never counted).
     */
    default int[] sampleBatch(INDArray logits, SamplingConfig config, INDArray historyIds) {
        return sampleBatch(logits, config, historyIds, StopTokenSuppression.none());
    }

    /**
     * {@link #sampleBatch(INDArray, SamplingConfig, INDArray)} with the min-new-tokens stop-token
     * suppression of this decode step applied to every row first (all rows share the step's
     * generated-token offset).
     */
    default int[] sampleBatch(INDArray logits, SamplingConfig config, INDArray historyIds,
                              StopTokenSuppression stops) {
        final INDArray prepared = SamplerUtils.applyTokenPenalties(logits, historyIds, config, stops);
        try {
            return sampleBatch(prepared);
        } finally {
            if (prepared != logits) prepared.close();
        }
    }

    /**
     * Get the probability distribution after applying this sampler's transformations.
     *
     * <p>This is useful for logging, analysis, or beam search implementations
     * that need access to the modified distribution.</p>
     *
     * @param logits the raw logits
     * @return the probability distribution after transformations
     */
    INDArray getDistribution(INDArray logits);

    /**
     * Get the name of this sampling strategy.
     *
     * @return human-readable name
     */
    String getName();

    /**
     * Create a sampler from configuration.
     *
     * <p>This factory method creates an appropriate sampler based on the
     * configuration parameters. It may return a composite sampler that
     * combines multiple strategies (e.g., temperature + top-k + top-p).</p>
     *
     * @param config the sampling configuration
     * @return appropriate sampler implementation
     */
    static Sampler fromConfig(SamplingConfig config) {
        if (config.isGreedy()) {
            return new GreedySampler();
        }

        // Build a composite sampler with the configured strategies
        return CompositeSampler.builder()
                .temperature(config.getTemperature())
                .topK(config.getTopK())
                .topP(config.getTopP())
                .seed(config.getSeed())
                .build();
    }
}
