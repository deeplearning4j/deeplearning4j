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

import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Map;

/**
 * Bundled GLM-4.5/4.6 (and Air) NextN predictor: after {@code eh_proj}, one ordinary GLM-4.5 decoder
 * layer (grouped-query attention with QKV bias, optional per-head QK norm, partial RoPE,
 * {@code post_attention_norm}, then the routed MoE with one shared expert) whose cache geometry is the
 * trunk's. Source of truth: llama.cpp {@code src/models/glm4-moe.cpp} ({@code graph_mtp},
 * {@code load_arch_tensors}) and vLLM {@code glm4_moe_mtp.py}
 * ({@code Glm4MoeMultiTokenPredictorLayer}, which builds a {@code Glm4MoeDecoderLayer} after
 * {@code eh_proj}). The optional {@code nextn.embed_tokens} and {@code nextn.shared_head_head} tensors
 * are honored when shipped; {@code shared_head_norm} falls back to the trunk {@code output_norm}.
 */
public final class Glm4MoeMtpStrategy extends DecoderMtpStrategy {

    public Glm4MoeMtpStrategy(LLaMAArchitecture architecture) {
        super(architecture);
    }

    @Override
    public String family() {
        return "GLM-4.5";
    }

    @Override
    public boolean usesNextnEmbedding() {
        return true;
    }

    @Override
    public boolean usesNextnSharedHead() {
        return true;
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
                prefix + ".post_attention_norm.weight",
                prefix + ".ffn_gate_inp.weight",
                prefix + ".exp_probs_b.bias",
                prefix + ".ffn_down_exps.weight");
        String fusedExperts = prefix + ".ffn_gate_up_exps.weight";
        if (!weights.containsKey(fusedExperts)) {
            requireAll(weights, prefix + ".ffn_gate_exps.weight", prefix + ".ffn_up_exps.weight");
        }
        if (config.getNumSharedExperts() > 0) {
            requireAll(weights,
                    prefix + ".ffn_gate_shexp.weight",
                    prefix + ".ffn_up_shexp.weight",
                    prefix + ".ffn_down_shexp.weight");
        }
    }
}
