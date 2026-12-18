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
package org.eclipse.deeplearning4j.llm.generation;

/**
 * Source of draft tokens for native speculative decoding. Verification is the same
 * for every source and lossless: it follows the pipeline's sampler. A greedy sampler
 * (including {@code SamplingConfig.speculative()}) verifies by argmax equality, so the
 * emitted tokens are exactly the target model's greedy tokens. A sampling configuration
 * (temperature, top-k, top-p, penalties) verifies with the speculative-sampling rule:
 * a draft is accepted with probability {@code min(1, p_target / p_draft)}, the first
 * rejection resamples from the normalized residual {@code max(0, p_target - p_draft)}, and a
 * fully accepted window draws its bonus token from the last row, so the emitted tokens are
 * distributed exactly as non-speculative sampling. The choice of drafter therefore only
 * affects how many drafts are accepted per verification step.
 */
public enum SpeculativeDrafter {
    /**
     * Resolved in this order: a draft model when the pipeline was configured with one
     * ({@code draftModelPath} / {@code draftDecoder}), otherwise the model's bundled MTP
     * predictor when present, otherwise the n-gram proposer.
     */
    AUTO,
    /** The bundled MTP predictor (a preparation error if the model has none). */
    MTP,
    /**
     * Use the bundled MTP predictor whenever the model carries one, and silently fall back to
     * non-speculative scalar decode (never n-gram) when the model has no bundled MTP predictor.
     */
    MTP_AUTO,
    /** The n-gram proposer over the verified output (no draft model forward passes). */
    NGRAM,
    /**
     * A separate, smaller decoder ({@code draftModelPath} / {@code draftDecoder}) that runs as its own
     * SameDiff session and DSP plan with its own KV caches inside the native decode loop, proposing
     * {@code maxSpeculativeTokens} tokens per window for the target to verify in the same window. A
     * preparation error if no draft model is configured, or if the draft decoder's vocabulary or
     * decode contract does not match the target.
     */
    DRAFT
}
