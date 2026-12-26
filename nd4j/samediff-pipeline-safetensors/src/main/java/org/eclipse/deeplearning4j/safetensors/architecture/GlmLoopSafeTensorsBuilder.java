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

package org.eclipse.deeplearning4j.safetensors.architecture;

import org.eclipse.deeplearning4j.pipeline.PipelineLoader;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.config.ND4JInferenceWeightDataType;
import org.nd4j.ggml.architecture.GlmLoopArchitecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * SafeTensors architecture builder for Z.ai GLM-5.4 ({@code glm_loop},
 * {@code GlmLoopForConditionalGeneration}).
 */
public class GlmLoopSafeTensorsBuilder implements SafeTensorsArchitecture {

    private static final Set<String> SUPPORTED = Set.of(
            "glm_loop",
            "glm-loop",
            "glm_loop_text",
            "GlmLoopForConditionalGeneration",
            "GlmLoopForCausalLM",
            "glm_dsa",
            "glm-dsa",
            "glm_moe_dsa",
            "GlmMoeDsaForCausalLM",
            "GlmMoeDsaForConditionalGeneration",
            "GlmDsaForCausalLM"
    );

    @Override
    public String getName() {
        return "glm_loop";
    }

    @Override
    public Set<String> getSupportedArchitectures() {
        return SUPPORTED;
    }

    @Override
    public boolean canHandle(Map<String, Object> config) {
        if (config == null) {
            return false;
        }
        Object archField = config.get("architectures");
        if (archField instanceof List) {
            for (Object a : (List<?>) archField) {
                if (a != null) {
                    String lower = a.toString().toLowerCase(Locale.ROOT);
                    if (lower.startsWith("glmloop") || lower.startsWith("glmmoedsa") || lower.startsWith("glmdsa")) {
                        return true;
                    }
                }
            }
        }
        Object modelType = config.get("model_type");
        if (modelType == null) {
            return false;
        }
        String mt = modelType.toString().toLowerCase(Locale.ROOT);
        return "glm_loop".equals(mt) || "glm-loop".equals(mt) || "glm_loop_text".equals(mt)
                || "glm_dsa".equals(mt) || "glm-dsa".equals(mt) || "glm_moe_dsa".equals(mt);
    }

    @Override
    public boolean shouldLoadTensor(String tensorName, Map<String, Object> config) {
        if (tensorName == null) {
            return false;
        }
        return !tensorName.startsWith("model.visual.")
                && !tensorName.startsWith("visual.")
                && !tensorName.startsWith("vision_tower.");
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config) {
        return buildGraph(weights, config, (PipelineLoader.LoadConfig) null);
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               PipelineLoader.LoadConfig loadConfig) {
        ConversionOptions options = ConversionOptions.forInference();
        options.setTargetDataType(resolveDataType(loadConfig, config));
        return buildGraph(weights, config, options);
    }

    @SuppressWarnings("unchecked")
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               ConversionOptions options) {
        Map<String, Object> textCfg = config.get("text_config") instanceof Map
                ? (Map<String, Object>) config.get("text_config")
                : config;
        GGMLMetadata metadata = buildMetadata(textCfg);
        ConversionOptions effective = options != null ? options : ConversionOptions.forInference();
        return new GlmLoopArchitecture().buildGraph(metadata, weights, effective);
    }

    @SuppressWarnings("unchecked")
    public static GGMLMetadata buildMetadata(Map<String, Object> cfg) {
        int numLayers = getInt(cfg, "num_hidden_layers", 78);
        int hiddenSize = getInt(cfg, "hidden_size", 6144);
        int intermediateSize = getInt(cfg, "intermediate_size", 12288);
        int numHeads = getInt(cfg, "num_attention_heads", 64);
        int vocabSize = getInt(cfg, "vocab_size", 154_880);
        int maxPos = getInt(cfg, "max_position_embeddings", 202_752);
        float normEps = (float) getDouble(cfg, "rms_norm_eps", 1e-5);
        int qkRope = getInt(cfg, "qk_rope_head_dim", 64);
        int qkNope = getInt(cfg, "qk_nope_head_dim", 128);
        int vHead = getInt(cfg, "v_head_dim", 128);

        boolean isLoop = isLoopedConfig(cfg);
        String archKey = isLoop ? "glm-loop" : "glm-dsa";

        double ropeTheta = isLoop ? 8_000_000.0 : 1_000_000.0;
        if (cfg.get("rope_parameters") instanceof Map) {
            ropeTheta = getDouble((Map<String, Object>) cfg.get("rope_parameters"), "rope_theta", ropeTheta);
        } else {
            ropeTheta = getDouble(cfg, "rope_theta", ropeTheta);
        }

        Map<String, Object> raw = new LinkedHashMap<>();
        if (isLoop) {
            int loopStart = getInt(cfg, "loop_prelude_layers", 26);
            int loopWidth = getInt(cfg, "loop_layers", 28);
            int loopCycles = getInt(cfg, "loop_cycles", 2);
            int loopSwa = getInt(cfg, "loop_swa_window", 128);
            raw.put(archKey + ".loop.start", loopStart);
            raw.put(archKey + ".loop.end", loopStart + loopWidth);
            raw.put(archKey + ".loop.count", loopCycles);
            raw.put(archKey + ".attention.sliding_window", loopSwa);
        } else {
            raw.put(archKey + ".loop.count", 1);
        }
        raw.put(archKey + ".attention.kv_lora_rank", getInt(cfg, "kv_lora_rank", 512));
        raw.put(archKey + ".attention.q_lora_rank", getInt(cfg, "q_lora_rank", 2048));
        raw.put(archKey + ".attention.key_length_mla", qkNope + qkRope);
        raw.put(archKey + ".attention.value_length_mla", vHead);
        raw.put(archKey + ".attention.indexer.head_count", getInt(cfg, "index_n_heads", 32));
        raw.put(archKey + ".attention.indexer.key_length", getInt(cfg, "index_head_dim", 128));
        raw.put(archKey + ".attention.indexer.top_k", getInt(cfg, "index_topk", 2048));
        if (cfg.get("indexer_types") != null) {
            raw.put(archKey + ".attention.indexer.types", cfg.get("indexer_types"));
        }
        raw.put(archKey + ".leading_dense_block_count", getInt(cfg, "first_k_dense_replace", 3));
        raw.put(archKey + ".expert_weights_scale", getDouble(cfg, "routed_scaling_factor", 1.0));
        boolean interleave = Boolean.TRUE.equals(cfg.get("rope_interleave"));
        raw.put(archKey + ".rope.type", interleave ? 1 : 0);

        return GGMLMetadata.builder()
                .architecture(archKey)
                .numLayers(numLayers)
                .hiddenSize(hiddenSize)
                .intermediateSize(intermediateSize)
                .numAttentionHeads(numHeads)
                .numKVHeads(1)
                .attentionKeyLength(qkNope + qkRope)
                .attentionValueLength(vHead)
                .vocabSize(vocabSize)
                .contextLength(maxPos)
                .layerNormEpsilon(normEps)
                .ropeFreqBase((float) ropeTheta)
                .ropeDimensionCount(qkRope)
                .ropeType(interleave ? 1 : 0)
                .expertCount(getInt(cfg, "n_routed_experts", 256))
                .expertUsedCount(getInt(cfg, "num_experts_per_tok", 8))
                .expertFeedForwardLength(getInt(cfg, "moe_intermediate_size", 2048))
                .rawMetadata(raw)
                .build();
    }

    private static boolean isLoopedConfig(Map<String, Object> cfg) {
        if (cfg == null) {
            return false;
        }
        if (cfg.containsKey("loop_cycles") || cfg.containsKey("loop_layers") || cfg.containsKey("loop_prelude_layers")) {
            return getInt(cfg, "loop_cycles", 2) > 1;
        }
        Object modelType = cfg.get("model_type");
        if (modelType != null && modelType.toString().toLowerCase(Locale.ROOT).contains("loop")) {
            return true;
        }
        Object archField = cfg.get("architectures");
        if (archField instanceof List) {
            for (Object a : (List<?>) archField) {
                if (a != null && a.toString().toLowerCase(Locale.ROOT).startsWith("glmloop")) {
                    return true;
                }
            }
        }
        return false;
    }

    @Override
    public Map<String, String> getWeightNameMappings() {
        Map<String, String> m = new LinkedHashMap<>();
        m.put("model.embed_tokens.weight", "token_embd.weight");
        m.put("model.norm.weight", "output_norm.weight");
        m.put("lm_head.weight", "output.weight");
        m.put("model.loop_gate_0", "loop_gate_0");
        m.put("model.loop_gate_1", "loop_gate_1");
        m.put("model.layers.{layer}.input_layernorm.weight", "blk.{layer}.attn_norm.weight");
        m.put("model.layers.{layer}.post_attention_layernorm.weight", "blk.{layer}.ffn_norm.weight");
        m.put("model.layers.{layer}.self_attn.q_a_proj.weight", "blk.{layer}.attn_q_a.weight");
        m.put("model.layers.{layer}.self_attn.q_b_proj.weight", "blk.{layer}.attn_q_b.weight");
        m.put("model.layers.{layer}.self_attn.kv_a_proj_with_mqa.weight", "blk.{layer}.attn_kv_a_mqa.weight");
        m.put("model.layers.{layer}.self_attn.o_proj.weight", "blk.{layer}.attn_output.weight");
        m.put("model.layers.{layer}.mlp.gate_proj.weight", "blk.{layer}.ffn_gate.weight");
        m.put("model.layers.{layer}.mlp.up_proj.weight", "blk.{layer}.ffn_up.weight");
        m.put("model.layers.{layer}.mlp.down_proj.weight", "blk.{layer}.ffn_down.weight");
        return m;
    }

    private static DataType resolveDataType(PipelineLoader.LoadConfig loadConfig, Map<String, Object> config) {
        if (loadConfig != null) {
            if (loadConfig.convertToFloat32()) {
                return DataType.FLOAT;
            }
            String req = loadConfig.getDataType();
            if (req != null && !req.isBlank() && !"auto".equalsIgnoreCase(req.trim())) {
                ND4JInferenceWeightDataType parsed = ND4JInferenceWeightDataType.fromString(req);
                switch (parsed) {
                    case FLOAT32: return DataType.FLOAT;
                    case FLOAT16: return DataType.HALF;
                    case BFLOAT16: return DataType.BFLOAT16;
                    default: break;
                }
            }
        }
        Object dtype = config != null ? config.get("dtype") : null;
        if (dtype == null && config != null) {
            dtype = config.get("torch_dtype");
        }
        if (dtype != null) {
            String s = dtype.toString().toLowerCase(Locale.ROOT);
            if (s.contains("bfloat16") || s.equals("bf16")) {
                return DataType.BFLOAT16;
            }
            if (s.contains("float16") || s.equals("fp16") || s.equals("half")) {
                return DataType.HALF;
            }
        }
        return DataType.FLOAT;
    }

    private static int getInt(Map<String, Object> cfg, String key, int def) {
        Object v = cfg != null ? cfg.get(key) : null;
        return v instanceof Number ? ((Number) v).intValue() : def;
    }

    private static double getDouble(Map<String, Object> cfg, String key, double def) {
        Object v = cfg != null ? cfg.get(key) : null;
        return v instanceof Number ? ((Number) v).doubleValue() : def;
    }
}
