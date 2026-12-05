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
 *  *  Unless required by applicable law or agreed to in writing, software
 *  *  distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  *  WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  *  License for the specific language governing permissions and limitations
 *  *  under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.ggml.architecture;

import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Map;

/**
 * Bundled Qwen3-Next NextN predictor: one more FULL-ATTENTION decoder layer of the trunk
 * (separate Q/K/V with per-head QK norms and the sigmoid output gate) followed by the routed MoE
 * FFN the trunk runs on every layer, independent of the hybrid interval. {@code block_count}
 * includes the predictor layer ({@code nextn_predict_layers}), so the predictor block index is
 * {@code config.getNumLayers()} and its tensors are the last {@code blk.*} set. Requires
 * {@code shared_head_norm} (the Qwen3-Next GGUF ships it); honors the optional
 * {@code nextn.embed_tokens} / {@code nextn.shared_head_head} when the GGUF carries them
 * (llama.cpp {@code src/models/qwen3next.cpp} graph_mtp, the same opt-in DeepSeek/GLM use).
 */
public final class Qwen3NextMtpStrategy extends DecoderMtpStrategy {

    public Qwen3NextMtpStrategy(Qwen3NextArchitecture architecture) {
        super(architecture);
    }

    @Override
    public String family() {
        return "Qwen3-Next";
    }

    @Override
    public void validateWeights(ArchitectureConfig config, Map<String, INDArray> weights, int layerIdx) {
        String prefix = "blk." + layerIdx;
        String nextnPrefix = prefix + ".nextn";
        requireAll(weights,
                nextnPrefix + ".eh_proj.weight",
                nextnPrefix + ".enorm.weight",
                nextnPrefix + ".hnorm.weight");
        requireAnyOf(weights, nextnPrefix + ".shared_head_norm.weight", "output_norm.weight");
        requireAll(weights,
                prefix + ".attn_norm.weight",
                prefix + ".attn_q.weight",
                prefix + ".attn_k.weight",
                prefix + ".attn_v.weight",
                prefix + ".attn_output.weight",
                prefix + ".attn_q_norm.weight",
                prefix + ".attn_k_norm.weight");
        requireAnyOf(weights,
                prefix + ".post_attention_norm.weight",
                prefix + ".ffn_norm.weight");
        // The predictor's FFN is the trunk's routed MoE.
        requireAnyOf(weights,
                prefix + ".ffn_gate_up_exps.weight",
                prefix + ".ffn_gate_exps.weight");
        requireAnyOf(weights, prefix + ".ffn_down_exps.weight");
        requireAll(weights, prefix + ".ffn_gate_inp.weight");
    }

    /** The optional tensors are honored when the GGUF ships them (llama.cpp qwen3next graph_mtp). */
    @Override
    public boolean usesNextnEmbedding() {
        return true;
    }

    @Override
    public boolean usesNextnSharedHead() {
        return true;
    }
}
