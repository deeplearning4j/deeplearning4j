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
 * Bundled DeepSeek-V3/R1 (GGUF architecture {@code deepseek2}) NextN predictor: after {@code eh_proj},
 * one ordinary DeepSeek decoder layer (multi-head latent attention, then the routed MoE with shared
 * experts; the predictor layer index is past {@code first_k_dense_replace}, so it is always a MoE layer).
 * Source of truth: llama.cpp {@code src/models/deepseek2.cpp} ({@code graph_mtp},
 * {@code load_arch_tensors}) and vLLM {@code deepseek_mtp.py}
 * ({@code DeepSeekMultiTokenPredictorLayer}, which builds a {@code DeepseekV2DecoderLayer} after
 * {@code eh_proj}).
 *
 * <p>The predictor cache uses the same absorbed-latent geometry as the trunk: one KV head of width
 * {@code kv_lora_rank + rope_dim} (V is the latent zero-padded to that width, so K and V share one
 * geometry as the pipeline requires). The optional {@code nextn.embed_tokens} and
 * {@code nextn.shared_head_head} tensors are honored when shipped; {@code shared_head_norm} falls back
 * to the trunk {@code output_norm}.</p>
 */
public final class DeepSeek2MtpStrategy extends DecoderMtpStrategy {

    public DeepSeek2MtpStrategy(DeepSeek2Architecture architecture) {
        super(architecture);
    }

    @Override
    public String family() {
        return "DeepSeek-V3";
    }

    @Override
    public int kvHeads(ArchitectureConfig config) {
        return DeepSeek2Architecture.latentCacheHeads();
    }

    @Override
    public int keyDim(ArchitectureConfig config) {
        return DeepSeek2Architecture.latentCacheWidth(config);
    }

    @Override
    public int valueDim(ArchitectureConfig config) {
        return DeepSeek2Architecture.latentCacheWidth(config);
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
        DeepSeek2Architecture.requireAttentionTensors(config, weights, layerIdx, "Bundled MTP payload");
        requireAll(weights,
                prefix + ".ffn_norm.weight",
                prefix + ".ffn_gate_inp.weight",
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
