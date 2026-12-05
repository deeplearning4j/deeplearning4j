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

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Map;
import java.util.Set;

/**
 * KV-cache decoder for the GLM-4.5 / 4.6 / Air MoE family (GGUF architecture {@code glm4moe}), on the
 * same trunk ABI as {@link LLaMAArchitecture} ({@code past_key_values.N.*}, {@code position_offset},
 * {@code cache_position}, {@code _causal_mask}) so that the bundled NextN predictor
 * ({@link Glm4MoeMtpStrategy}) and the native decode loop work unchanged.
 *
 * <p>Each decoder layer (llama.cpp {@code src/models/glm4-moe.cpp} {@code graph}; HF
 * {@code Glm4MoeDecoderLayer}): pre-attention RMSNorm, grouped-query attention with QKV bias, optional
 * per-head Q/K RMSNorm (the 355B variant), partial RoPE over the first {@code rope.dimension_count}
 * dims with ggml NEOX pairing, residual, {@code post_attention_norm}, then a dense SwiGLU for the first
 * {@code leading_dense_block_count} layers and the routed MoE plus one shared expert for the rest,
 * residual. The NextN block is one more such layer after the trunk; {@code block_count} includes it
 * ({@code nextn_predict_layers}), so the trunk is {@code block_count - nextn_predict_layers} layers.</p>
 *
 * <p>All block mechanics are inherited from {@link LLaMAArchitecture}; this class supplies the GLM-4.5
 * configuration, the QK-norm switch, the leading-dense / routed FFN split and the predictor strategy.</p>
 */
@Slf4j
public class Glm4MoeDecoderArchitecture extends LLaMAArchitecture {

    private static final Set<String> VARIANTS = Set.of("glm4moe", "glm4_moe");

    /** Whether a GGUF architecture string names the GLM-4.5 MoE decoder. */
    public static boolean handles(String architecture) {
        return architecture != null && VARIANTS.contains(architecture.toLowerCase());
    }

    @Override
    public String getName() {
        return "glm4moe";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return VARIANTS;
    }

    @Override
    public boolean canHandle(GGMLMetadata metadata) {
        return handles(metadata.getArchitecture());
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "chatml";
    }

    @Override
    public String getModelSystemProperty() {
        return "glm4moe.gguf.path";
    }

    /**
     * Trunk configuration with the bundled NextN layer(s) subtracted from {@code block_count} and
     * exposed as {@code numMtpLayers}, plus the GLM-4.5 routed-MoE settings
     * (llama.cpp {@code glm4-moe.cpp load_arch_hparams}; the gating function defaults to sigmoid).
     */
    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        ArchitectureConfig config = super.getConfig(metadata);
        int experts = metadata.getExpertCount();
        int expertsPerToken = metadata.getExpertUsedCount();
        if (experts <= 0 || expertsPerToken <= 0) {
            throw new IllegalArgumentException("glm4moe GGUF must declare a positive expert_count and "
                    + "expert_used_count, got " + experts + " and " + expertsPerToken);
        }
        // GLM-4.5 rotates split-half pairs (i, i + dims/2) of the first rope.dimension_count dims: ggml
        // LLAMA_ROPE_TYPE_NEOX (llama-model.cpp llama_model_rope_type), HF rotate_half. The fused RoPE
        // kernel pairs (i, i + dims/2) for type 0 and (2i, 2i + 1) for type 1 (fused_llm_ops.cpp).
        config.setRopeType(0);
        config.setNumExperts(experts);
        config.setNumExpertsPerToken(expertsPerToken);
        config.setExpertFeedForwardLength(metadata.getArchInt("expert_feed_forward_length", 0));
        config.setNumSharedExperts(metadata.getArchInt("expert_shared_count", 0));
        config.setLeadingDenseBlockCount(metadata.getArchInt("leading_dense_block_count", 0));
        config.setExpertWeightsNorm(metadata.getArchBoolean("expert_weights_norm", false));
        config.setExpertWeightsScale(metadata.getArchFloat("expert_weights_scale", 1.0f));
        int gating = metadata.getArchInt("expert_gating_func", ArchitectureConfig.EXPERT_GATING_NONE);
        config.setExpertGatingFunc(gating == ArchitectureConfig.EXPERT_GATING_NONE
                ? ArchitectureConfig.EXPERT_GATING_SIGMOID : gating);
        return config;
    }

    @Override
    public SameDiff buildGraph(SameDiff sd, ArchitectureConfig config,
            Map<String, INDArray> weights, ConversionOptions options) {
        if (!weights.containsKey("output_norm.weight")) {
            throw new IllegalStateException("GLM-4.5 graph is missing required tensor: output_norm.weight");
        }
        return super.buildGraph(sd, config, weights, options);
    }

    @Override
    protected SDVariable buildTransformerBlock(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            SDVariable positionOffset, SDVariable cachePosition, SDVariable actualSequenceLength,
            SDVariable causalMask, SDVariable keyCache, SDVariable valueCache,
            SDVariable gdnStateIn, SDVariable convStateIn) {
        String prefix = "blk." + layerIdx;
        for (String tensor : new String[] {
                prefix + ".attn_norm.weight",
                prefix + ".attn_q.weight",
                prefix + ".attn_k.weight",
                prefix + ".attn_v.weight",
                prefix + ".attn_output.weight",
                prefix + ".post_attention_norm.weight"}) {
            if (!weights.containsKey(tensor)) {
                throw new IllegalStateException("GLM-4.5 decoder block " + layerIdx
                        + " is missing required tensor: " + tensor);
            }
        }
        return super.buildTransformerBlock(sd, input, layerIdx, config, weights, dtype, positionOffset,
                cachePosition, actualSequenceLength, causalMask, keyCache, valueCache, gdnStateIn, convStateIn);
    }

    /** Every GLM-4.5 layer, including the NextN layer, is plain grouped-query attention. */
    @Override
    protected String getLayerType(ArchitectureConfig config, int layerIdx) {
        return "default";
    }

    @Override
    protected boolean appliesQkNorm() {
        return true;
    }

    @Override
    protected SDVariable buildFeedForward(SameDiff sd, SDVariable ffnNormed, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype) {
        if (layerIdx < config.getLeadingDenseBlockCount()) {
            String prefix = "blk." + layerIdx;
            for (String tensor : new String[] {
                    prefix + ".ffn_gate.weight", prefix + ".ffn_up.weight", prefix + ".ffn_down.weight"}) {
                if (!weights.containsKey(tensor)) {
                    throw new IllegalStateException("GLM-4.5 dense layer " + layerIdx
                            + " is missing required tensor: " + tensor);
                }
            }
            return buildSwiGLUFFN(sd, ffnNormed, layerIdx, config, weights, dtype);
        }
        return RoutedMoeFfn.build(sd, ffnNormed, layerIdx, config, weights, dtype);
    }

    @Override
    protected MtpPredictorStrategy mtpStrategy(ArchitectureConfig config) {
        return new Glm4MoeMtpStrategy(this);
    }
}
