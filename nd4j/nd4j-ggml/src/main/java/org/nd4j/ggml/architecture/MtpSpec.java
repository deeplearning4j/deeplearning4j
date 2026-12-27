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

package org.nd4j.ggml.architecture;

import lombok.Builder;
import lombok.Value;

/**
 * Declarative specification of a NextN / Multi-Token Prediction (MTP) predictor head.
 *
 * <p>Captures the variations across open NextN families (DeepSeek-V3/R1, Qwen3-Next, Qwen3.5,
 * GLM-4.5/4.6, MiMo / MiMo-V2, ERNIE-4.5, EXAONE-MoE, Bailing-MoE, LongCat-Flash, Step-3.5,
 * HuggingFace Transformers 5.20+ {@code MtpModel}) as data rather than requiring a bespoke
 * strategy subclass for every new release:</p>
 * <ul>
 *   <li>{@link ConcatOrder}: {@code [enorm(e), hnorm(h)]} (DeepSeek/Qwen/GLM) vs
 *       {@code [hnorm(h), enorm(e)]} (MiMo/Inkling).</li>
 *   <li>{@link ProjectionMode}: fused {@code eh_proj} {@code [D, 2D]} vs split
 *       {@code e_proj} + {@code h_proj} {@code [D, D]}.</li>
 *   <li>Optional masking of token embeddings at position 0 (vLLM / MiMo convention).</li>
 *   <li>Optional dedicated {@code nextn.embed_tokens} / {@code nextn.shared_head_head} and
 *       whether {@code shared_head_norm} is required or falls back to {@code output_norm}.</li>
 *   <li>Optional KV cache geometry overrides (e.g. MLA absorbed-latent cache).</li>
 * </ul>
 */
@Value
@Builder(toBuilder = true)
public class MtpSpec {

    /** Order in which normalized token embeddings and target hidden states are concatenated. */
    public enum ConcatOrder {
        /** {@code concat(enorm(embed), hnorm(hidden))} — DeepSeek-V3, Qwen3.5, Qwen3-Next, GLM-4.5. */
        EMBED_FIRST,
        /** {@code concat(hnorm(hidden), enorm(embed))} — MiMo, MiMo-V2, Inkling. */
        HIDDEN_FIRST
    }

    /** Projection layout combining normalized token embeddings and target hidden states. */
    public enum ProjectionMode {
        /** Inspect weights: use {@code eh_proj.weight} when present, else {@code e_proj.weight} + {@code h_proj.weight}. */
        AUTO,
        /** Require fused {@code eh_proj.weight} of shape {@code [D, 2D]}. */
        FUSED_EH,
        /** Require separate {@code e_proj.weight} and {@code h_proj.weight} of shape {@code [D, D]}. */
        SPLIT_E_H
    }

    @Builder.Default
    ConcatOrder concatOrder = ConcatOrder.EMBED_FIRST;

    @Builder.Default
    ProjectionMode projectionMode = ProjectionMode.AUTO;

    @Builder.Default
    boolean usesNextnEmbedding = true;

    @Builder.Default
    boolean usesNextnSharedHead = true;

    @Builder.Default
    boolean requireSharedHeadNorm = false;

    @Builder.Default
    boolean maskPositionZero = false;

    /** Override KV head count when positive; {@code <= 0} uses {@link ArchitectureConfig#getNumKVHeads()}. */
    @Builder.Default
    int kvHeadsOverride = 0;

    /** Override per-head key dim when positive; {@code <= 0} uses {@link ArchitectureConfig#getHeadDimension()}. */
    @Builder.Default
    int keyDimOverride = 0;

    /** Override per-head value dim when positive; {@code <= 0} uses {@link ArchitectureConfig#getHeadDimension()}. */
    @Builder.Default
    int valueDimOverride = 0;

    /** Standard DeepSeek / Qwen / GLM NextN convention ({@code [e, h]}, optional own embed/head). */
    public static MtpSpec standard() {
        return MtpSpec.builder().build();
    }

    /** MiMo / Inkling NextN convention ({@code [h, e]} concat order, position-0 embedding mask). */
    public static MtpSpec hiddenFirst() {
        return MtpSpec.builder()
                .concatOrder(ConcatOrder.HIDDEN_FIRST)
                .maskPositionZero(true)
                .build();
    }
}
