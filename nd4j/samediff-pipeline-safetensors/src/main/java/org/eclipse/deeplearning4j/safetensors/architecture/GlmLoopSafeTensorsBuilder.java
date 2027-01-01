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
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * SafeTensors architecture builder for Z.ai GLM-5.4 ({@code glm_loop},
 * {@code GlmLoopForConditionalGeneration}), GLM-DSA ({@code glm_moe_dsa}), and
 * XingChen-AGI Xing4.1-Flash ({@code xing4_1_flash}, {@code Xing4_1FlashForCausalLM}).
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
            "GlmDsaForCausalLM",
            "xing4_1_flash",
            "xing4-1-flash",
            "Xing4_1FlashForCausalLM",
            "Xing4_1FlashModel"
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
                    if (lower.startsWith("glmloop") || lower.startsWith("glmmoedsa") || lower.startsWith("glmdsa")
                            || lower.startsWith("xing4_1flash") || lower.startsWith("xing41flash")) {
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
                || "glm_dsa".equals(mt) || "glm-dsa".equals(mt) || "glm_moe_dsa".equals(mt)
                || "xing4_1_flash".equals(mt) || "xing4-1-flash".equals(mt);
    }

    @Override
    public boolean shouldLoadTensor(String tensorName, Map<String, Object> config) {
        if (tensorName == null) {
            return false;
        }
        if (tensorName.startsWith("model.visual.")
                || tensorName.startsWith("visual.")
                || tensorName.startsWith("vision_tower.")) {
            return false;
        }
        // Skip extra NextN/MTP layers beyond num_hidden_layers (e.g. model.layers.45.* in Xing4.1-Flash).
        if (config != null) {
            @SuppressWarnings("unchecked")
            Map<String, Object> textCfg = config.get("text_config") instanceof Map
                    ? (Map<String, Object>) config.get("text_config")
                    : config;
            int numLayers = getInt(textCfg, "num_hidden_layers", -1);
            if (numLayers > 0) {
                String prefix = tensorName.startsWith("model.language_model.layers.")
                        ? "model.language_model.layers."
                        : (tensorName.startsWith("model.layers.") ? "model.layers." : null);
                if (prefix != null) {
                    int dot = tensorName.indexOf('.', prefix.length());
                    if (dot > prefix.length()) {
                        try {
                            int idx = Integer.parseInt(tensorName.substring(prefix.length(), dot));
                            if (idx >= numLayers) {
                                return false;
                            }
                        } catch (NumberFormatException ignored) {
                        }
                    }
                }
            }
        }
        return true;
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
        Map<String, INDArray> canonical = translateWeights(weights, textCfg, metadata);
        ConversionOptions effective = options != null ? options : ConversionOptions.forInference();
        return new GlmLoopArchitecture().buildGraph(metadata, canonical, effective);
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
        boolean isXing41 = isXing41Config(cfg);
        String archKey = isLoop ? "glm-loop" : (isXing41 ? "xing4_1_flash" : "glm-dsa");

        double ropeTheta = isLoop ? 8_000_000.0 : (isXing41 ? 100_000.0 : 1_000_000.0);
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
        raw.put(archKey + ".attention.q_lora_rank", getInt(cfg, "q_lora_rank", isXing41 ? 1536 : 2048));
        raw.put(archKey + ".attention.key_length_mla", qkNope + qkRope);
        raw.put(archKey + ".attention.value_length_mla", vHead);
        raw.put(archKey + ".attention.indexer.head_count", getInt(cfg, "index_n_heads", isXing41 ? 64 : 32));
        raw.put(archKey + ".attention.indexer.key_length", getInt(cfg, "index_head_dim", 128));
        raw.put(archKey + ".attention.indexer.top_k", getInt(cfg, "index_topk", 2048));
        if (cfg.get("indexer_types") != null) {
            raw.put(archKey + ".attention.indexer.types", cfg.get("indexer_types"));
        }
        raw.put(archKey + ".leading_dense_block_count", getInt(cfg, "first_k_dense_replace", 3));
        raw.put(archKey + ".expert_weights_scale", getDouble(cfg, "routed_scaling_factor", 1.0));

        int mainRopeType;
        if (isXing41) {
            // Xing4.1-Flash main MLA uses interleaved (adjacent-pair) RoPE, while the DSA indexer
            // uses half-split (NeoX) RoPE and direct BF16/FP32 scoring without Walsh-Hadamard.
            mainRopeType = FusedRoPE.ROPE_TYPE_STANDARD;
            raw.put(archKey + ".attention.indexer.rope.type", FusedRoPE.ROPE_TYPE_NEOX);
            raw.put(archKey + ".attention.indexer.hadamard", Boolean.FALSE);
        } else {
            boolean interleave = Boolean.TRUE.equals(cfg.get("rope_interleave"));
            mainRopeType = interleave ? FusedRoPE.ROPE_TYPE_STANDARD : FusedRoPE.ROPE_TYPE_NEOX;
        }
        raw.put(archKey + ".rope.type", mainRopeType);

        double attnScale = computeYarnAttentionScale(cfg, qkNope + qkRope);
        raw.put(archKey + ".attention.scale", attnScale);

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
                .ropeType(mainRopeType)
                .expertCount(getInt(cfg, "n_routed_experts", 256))
                .expertUsedCount(getInt(cfg, "num_experts_per_tok", 8))
                .expertFeedForwardLength(getInt(cfg, "moe_intermediate_size", 2048))
                .rawMetadata(raw)
                .build();
    }

    @SuppressWarnings("unchecked")
    private static double computeYarnAttentionScale(Map<String, Object> cfg, int qkHeadDim) {
        double base = 1.0 / Math.sqrt(qkHeadDim);
        if (cfg == null) {
            return base;
        }
        Map<String, Object> rope = cfg.get("rope_scaling") instanceof Map
                ? (Map<String, Object>) cfg.get("rope_scaling")
                : (cfg.get("rope_parameters") instanceof Map ? (Map<String, Object>) cfg.get("rope_parameters") : null);
        if (rope == null) {
            return base;
        }
        Object typeObj = rope.get("type") != null ? rope.get("type") : rope.get("rope_type");
        if (typeObj == null || !"yarn".equalsIgnoreCase(typeObj.toString())) {
            return base;
        }
        double factor = getDouble(rope, "factor", 1.0);
        double mscaleAllDim = getDouble(rope, "mscale_all_dim", 0.0);
        if (factor > 1.0 && mscaleAllDim != 0.0) {
            double mscale = 0.1 * mscaleAllDim * Math.log(factor) + 1.0;
            return base * mscale * mscale;
        }
        return base;
    }

    private static boolean isXing41Config(Map<String, Object> cfg) {
        if (cfg == null) {
            return false;
        }
        Object modelType = cfg.get("model_type");
        if (modelType != null) {
            String mt = modelType.toString().toLowerCase(Locale.ROOT);
            if ("xing4_1_flash".equals(mt) || "xing4-1-flash".equals(mt)) {
                return true;
            }
        }
        Object archField = cfg.get("architectures");
        if (archField instanceof List) {
            for (Object a : (List<?>) archField) {
                if (a != null) {
                    String lower = a.toString().toLowerCase(Locale.ROOT);
                    if (lower.startsWith("xing4_1flash") || lower.startsWith("xing41flash")) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /**
     * Translates HuggingFace SafeTensors tensor names ({@code model.layers.{i}.*}) into canonical
     * {@link GlmLoopArchitecture} GGUF-style names ({@code blk.{i}.*}), splitting {@code kv_b_proj}
     * into absorbed {@code attn_k_b}/{@code attn_v_b} and stacking per-expert MoE matrices.
     * Pre-translated maps that already contain {@code token_embd.weight} or {@code blk.*} keys are
     * passed through cleanly.
     */
    public static Map<String, INDArray> translateWeights(Map<String, INDArray> rawWeights,
                                                         Map<String, Object> textCfg,
                                                         GGMLMetadata metadata) {
        if (rawWeights == null || rawWeights.isEmpty()) {
            return rawWeights;
        }
        if (rawWeights.containsKey("token_embd.weight") || rawWeights.containsKey("blk.0.attn_norm.weight")) {
            return rawWeights;
        }
        int numLayers = metadata.getNumLayers();
        int numHeads = metadata.getNumAttentionHeads();
        int kvLoraRank = getInt(textCfg, "kv_lora_rank", 512);
        int qkNope = getInt(textCfg, "qk_nope_head_dim", 128);
        int vHead = getInt(textCfg, "v_head_dim", 128);
        int numExperts = metadata.getExpertCount();

        Map<String, INDArray> out = new LinkedHashMap<>();
        putIfPresent(out, "token_embd.weight", rawWeights, "model.embed_tokens.weight", "model.language_model.embed_tokens.weight");
        putIfPresent(out, "output_norm.weight", rawWeights, "model.norm.weight", "model.language_model.norm.weight");
        putIfPresent(out, "output.weight", rawWeights, "lm_head.weight");
        putIfPresent(out, "loop_gate_0.weight", rawWeights, "model.loop_gate_0.weight", "model.language_model.loop_gate_0.weight");
        putIfPresent(out, "loop_gate_0.bias", rawWeights, "model.loop_gate_0.bias", "model.language_model.loop_gate_0.bias");
        putIfPresent(out, "loop_gate_1.weight", rawWeights, "model.loop_gate_1.weight", "model.language_model.loop_gate_1.weight");
        putIfPresent(out, "loop_gate_1.bias", rawWeights, "model.loop_gate_1.bias", "model.language_model.loop_gate_1.bias");

        String layerBase = rawWeights.containsKey("model.language_model.layers.0.input_layernorm.weight")
                ? "model.language_model.layers." : "model.layers.";

        for (int i = 0; i < numLayers; i++) {
            String hp = layerBase + i + ".";
            String bp = "blk." + i + ".";

            putIfPresent(out, bp + "attn_norm.weight", rawWeights, hp + "input_layernorm.weight");
            putIfPresent(out, bp + "ffn_norm.weight", rawWeights, hp + "post_attention_layernorm.weight");
            putIfPresent(out, bp + "attn_q_a.weight", rawWeights, hp + "self_attn.q_a_proj.weight");
            putIfPresent(out, bp + "attn_q_a_norm.weight", rawWeights, hp + "self_attn.q_a_layernorm.weight");
            putIfPresent(out, bp + "attn_q_b.weight", rawWeights, hp + "self_attn.q_b_proj.weight");
            putIfPresent(out, bp + "attn_kv_a_mqa.weight", rawWeights, hp + "self_attn.kv_a_proj_with_mqa.weight");
            putIfPresent(out, bp + "attn_kv_a_norm.weight", rawWeights, hp + "self_attn.kv_a_layernorm.weight");
            putIfPresent(out, bp + "attn_output.weight", rawWeights, hp + "self_attn.o_proj.weight");

            INDArray kvB = rawWeights.get(hp + "self_attn.kv_b_proj.weight");
            if (kvB != null) {
                INDArray kvB3d = kvB.reshape(numHeads, qkNope + vHead, kvLoraRank);
                INDArray kB = kvB3d.get(NDArrayIndex.all(), NDArrayIndex.interval(0, qkNope), NDArrayIndex.all()).dup('c');
                INDArray vB = kvB3d.get(NDArrayIndex.all(), NDArrayIndex.interval(qkNope, qkNope + vHead), NDArrayIndex.all())
                        .permute(0, 2, 1).dup('c');
                out.put(bp + "attn_k_b.weight", kB);
                out.put(bp + "attn_v_b.weight", vB);
            } else {
                putIfPresent(out, bp + "attn_k_b.weight", rawWeights, hp + "self_attn.k_b_proj.weight");
                putIfPresent(out, bp + "attn_v_b.weight", rawWeights, hp + "self_attn.v_b_proj.weight");
            }

            // DSA Indexer weights (present only on "full" indexer layers)
            putIfPresent(out, bp + "indexer.wq_b.weight", rawWeights, hp + "self_attn.indexer.wq_b.weight");
            putIfPresent(out, bp + "indexer.wk.weight", rawWeights, hp + "self_attn.indexer.wk.weight");
            putIfPresent(out, bp + "indexer.k_norm.weight", rawWeights, hp + "self_attn.indexer.k_norm.weight");
            putIfPresent(out, bp + "indexer.k_norm.bias", rawWeights, hp + "self_attn.indexer.k_norm.bias");
            putIfPresent(out, bp + "indexer.proj.weight", rawWeights,
                    hp + "self_attn.indexer.weights_proj.weight", hp + "self_attn.indexer.proj.weight");

            // Dense FFN (leading_dense_block_count layers)
            putIfPresent(out, bp + "ffn_gate.weight", rawWeights, hp + "mlp.gate_proj.weight");
            putIfPresent(out, bp + "ffn_up.weight", rawWeights, hp + "mlp.up_proj.weight");
            putIfPresent(out, bp + "ffn_down.weight", rawWeights, hp + "mlp.down_proj.weight");

            // MoE router + shared expert
            putIfPresent(out, bp + "ffn_gate_inp.weight", rawWeights, hp + "mlp.gate.weight");
            putIfPresent(out, bp + "ffn_exp_probs_b.bias", rawWeights,
                    hp + "mlp.gate.e_score_correction_bias", hp + "mlp.gate.e_score_correction_bias.weight");
            putIfPresent(out, bp + "ffn_gate_shexp.weight", rawWeights,
                    hp + "mlp.shared_experts.gate_proj.weight", hp + "mlp.shared_expert.gate_proj.weight");
            putIfPresent(out, bp + "ffn_up_shexp.weight", rawWeights,
                    hp + "mlp.shared_experts.up_proj.weight", hp + "mlp.shared_expert.up_proj.weight");
            putIfPresent(out, bp + "ffn_down_shexp.weight", rawWeights,
                    hp + "mlp.shared_experts.down_proj.weight", hp + "mlp.shared_expert.down_proj.weight");

            // MoE experts: either already stacked or per-expert HF tensors
            if (rawWeights.containsKey(hp + "mlp.experts.gate_up_proj")) {
                out.put(bp + "ffn_gate_up_exps.weight", rawWeights.get(hp + "mlp.experts.gate_up_proj"));
            } else if (rawWeights.containsKey(hp + "mlp.experts.gate_proj")) {
                out.put(bp + "ffn_gate_exps.weight", rawWeights.get(hp + "mlp.experts.gate_proj"));
                putIfPresent(out, bp + "ffn_up_exps.weight", rawWeights, hp + "mlp.experts.up_proj");
            } else if (numExperts > 0 && rawWeights.containsKey(hp + "mlp.experts.0.gate_proj.weight")) {
                INDArray[] gates = new INDArray[numExperts];
                INDArray[] ups = new INDArray[numExperts];
                INDArray[] downs = new INDArray[numExperts];
                boolean complete = true;
                for (int e = 0; e < numExperts; e++) {
                    gates[e] = rawWeights.get(hp + "mlp.experts." + e + ".gate_proj.weight");
                    ups[e] = rawWeights.get(hp + "mlp.experts." + e + ".up_proj.weight");
                    downs[e] = rawWeights.get(hp + "mlp.experts." + e + ".down_proj.weight");
                    if (gates[e] == null || ups[e] == null || downs[e] == null) {
                        complete = false;
                        break;
                    }
                }
                if (complete) {
                    out.put(bp + "ffn_gate_exps.weight", Nd4j.stack(0, gates));
                    out.put(bp + "ffn_up_exps.weight", Nd4j.stack(0, ups));
                    out.put(bp + "ffn_down_exps.weight", Nd4j.stack(0, downs));
                }
            }
            if (rawWeights.containsKey(hp + "mlp.experts.down_proj") && !out.containsKey(bp + "ffn_down_exps.weight")) {
                out.put(bp + "ffn_down_exps.weight", rawWeights.get(hp + "mlp.experts.down_proj"));
            }
        }
        return out;
    }

    private static void putIfPresent(Map<String, INDArray> dst, String dstKey,
                                     Map<String, INDArray> src, String... srcKeys) {
        for (String k : srcKeys) {
            INDArray arr = src.get(k);
            if (arr != null) {
                dst.put(dstKey, arr);
                return;
            }
        }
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
