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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * The Qwen3-Next hybrid decoder (GGUF architecture {@code qwen3next}), on the same trunk ABI as
 * {@link LLaMAArchitecture} ({@code past_key_values.N.*}, {@code position_offset},
 * {@code cache_position}, {@code _causal_mask}, the GDN conv + recurrent states) so the bundled
 * NextN predictor and the native decode loop work unchanged.
 *
 * <p>Per layer (llama.cpp {@code src/models/qwen3next.cpp}; HF {@code Qwen3NextDecoderLayer}):</p>
 * <ul>
 *   <li><b>gated-delta layers</b> (the default, {@code (i + 1) % full_attention_interval != 0}, or
 *       {@code i} in {@code attention.recurrent_layers} when that array is present): the fused
 *       {@code attn_qkv} projection (V heads GROUPED by key head), the causal conv1d with SiLU,
 *       beta from the fused {@code ssm_ba} rows (grouped per key head), the decay
 *       {@code ssm_a * softplus(alpha_proj + dt_bias)}, the GatedDeltaRule recurrence, the gated
 *       RMSNorm, and the SiLU gate; all built by {@code buildGDNAttention} with the key-head
 *       count from {@code ssm.group_count}.</li>
 *   <li><b>full-attention layers</b> (every {@code full_attention_interval}-th): separate Q/K/V
 *       with per-head QK norms and the sigmoid output gate ({@code buildGatedAttention}), GQA
 *       {@code attention.head_count} / {@code attention.head_count_kv} of
 *       {@code attention.key_length}, partial split-half RoPE over the first
 *       {@code rope.dimension_count} dims.</li>
 *   <li><b>every layer</b> is a routed MoE: softmax top-{@code expert_used_count} renormalized
 *       ({@code RoutedMoeFfn}), stacked experts, and the sigmoid-gated shared expert
 *       ({@code ffn_gate_inp_shexp}).</li>
 * </ul>
 * <p>The NextN block is one more full-attention decoder layer after the trunk; {@code block_count}
 * includes it ({@code nextn_predict_layers}), so the trunk is
 * {@code block_count - nextn_predict_layers} layers.</p>
 */
public class Qwen3NextArchitecture extends LLaMAArchitecture {

    private static final Set<String> VARIANTS = Set.of("qwen3next");

    @Override
    public String getName() {
        return "qwen3next";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return VARIANTS;
    }

    @Override
    public boolean canHandle(GGMLMetadata metadata) {
        return "qwen3next".equalsIgnoreCase(metadata.getArchitecture());
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "chatml";
    }

    @Override
    public String getModelSystemProperty() {
        return "qwen3next.gguf.path";
    }

    /**
     * Trunk configuration with the bundled NextN layer(s) subtracted from {@code block_count}
     * (the default {@code getConfig} does), the Qwen3-Next routed-MoE settings, the gated-delta
     * head facts, and the explicit split-half (NEOX) RoPE pairing with the partial
     * {@code rope.dimension_count}.
     */
    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        ArchitectureConfig config = super.getConfig(metadata);
        int experts = metadata.getExpertCount();
        int expertsPerToken = metadata.getExpertUsedCount();
        if (experts <= 0 || expertsPerToken <= 0) {
            throw new IllegalArgumentException("qwen3next GGUF must declare a positive expert_count and "
                    + "expert_used_count, got " + experts + " and " + expertsPerToken);
        }
        int keyHeads = metadata.getSsmGroupCount();
        int valueHeads = metadata.getSsmTimeStepRank();
        if (keyHeads <= 0 || valueHeads <= 0 || valueHeads % keyHeads != 0) {
            throw new IllegalArgumentException("qwen3next GGUF must declare ssm.group_count (key heads) and "
                    + "ssm.time_step_rank (value heads) with the value count a whole multiple of the key count, got "
                    + keyHeads + " and " + valueHeads);
        }
        // llama.cpp qwen3next rotates split-half pairs (ggml NEOX, HF rotate_half) over the first
        // rope.dimension_count dims of the 256-dim keys.
        config.setRopeType(0);
        config.setNumExperts(experts);
        config.setNumExpertsPerToken(expertsPerToken);
        config.setExpertFeedForwardLength(metadata.getExpertFeedForwardLength());
        int sharedWidth = metadata.getExpertSharedFeedForwardLength();
        config.setSharedIntermediateSize(sharedWidth);
        // The routed top-k is renormalized (HF Qwen3NextConfig norm_topk_prob = true) and gated
        // by a softmax over all experts.
        config.setExpertWeightsNorm(true);
        config.setExpertGatingFunc(ArchitectureConfig.EXPERT_GATING_SOFTMAX);
        // The gated-delta layers' explicit head facts: key heads from ssm.group_count, GROUPED
        // value-head order (the converter's own order and the GatedDeltaRule op's contract).
        config.setSsmGroupCount(keyHeads);
        config.setGdnValueHeadOrder(ArchitectureConfig.GDN_V_HEADS_GROUPED);
        // The per-layer recurrent-attention override, when the GGUF ships the array.
        List<Integer> recurrent = metadata.getAttentionRecurrentLayers();
        if (recurrent != null && !recurrent.isEmpty()) {
            config.setRecurrentAttentionLayers(new ArrayList<>(recurrent));
        }
        return config;
    }

    /**
     * Layer types from {@code attention.recurrent_layers} when that array is present (the listed
     * indices are the RECURRENT gated-delta layers, every other index is full attention), else
     * the inherited {@code full_attention_interval} rule.
     */
    @Override
    protected String getLayerType(ArchitectureConfig config, int layerIdx) {
        List<Integer> recurrent = config.getRecurrentAttentionLayers();
        if (recurrent != null && !recurrent.isEmpty()) {
            return recurrent.contains(layerIdx) ? "linear_attention" : "full_attention";
        }
        return super.getLayerType(config, layerIdx);
    }

    /** Every Qwen3-Next layer, trunk and NextN alike, is the routed MoE FFN. */
    @Override
    protected SDVariable buildFeedForward(SameDiff sd, SDVariable ffnNormed, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype) {
        return RoutedMoeFfn.build(sd, ffnNormed, layerIdx, config, weights, dtype);
    }

    @Override
    protected MtpPredictorStrategy mtpStrategy(ArchitectureConfig config) {
        return new Qwen3NextMtpStrategy(this);
    }
}
