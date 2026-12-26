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
import org.nd4j.ggml.architecture.Inkling2Architecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * SafeTensors architecture builder for Thinking Machines Lab Inkling-2 ({@code inkling2})
 * and Inkling-2-Loop ({@code inkling2_loop}, {@code Inkling2LoopForConditionalGeneration}).
 */
public class Inkling2SafeTensorsBuilder implements SafeTensorsArchitecture {

    private static final Set<String> SUPPORTED = Set.of(
            "inkling2",
            "inkling2_text",
            "inkling2_loop",
            "inkling2_loop_text",
            "Inkling2ForConditionalGeneration",
            "Inkling2LoopForConditionalGeneration",
            "Inkling2ForCausalLM",
            "Inkling2LoopForCausalLM"
    );

    @Override
    public String getName() {
        return "inkling2_loop";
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
                if (a != null && a.toString().toLowerCase(Locale.ROOT).startsWith("inkling2")) {
                    return true;
                }
            }
        }
        Object modelType = config.get("model_type");
        return modelType != null && modelType.toString().toLowerCase(Locale.ROOT).startsWith("inkling2");
    }

    @Override
    public boolean shouldLoadTensor(String tensorName, Map<String, Object> config) {
        if (tensorName == null) {
            return false;
        }
        return !tensorName.startsWith("vision_tower.")
                && !tensorName.startsWith("model.vision_tower.")
                && !tensorName.startsWith("visual.")
                && !tensorName.startsWith("mtp.");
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
        GGMLMetadata metadata = buildMetadata(config, textCfg);
        ConversionOptions effective = options != null ? options : ConversionOptions.forInference();
        return new Inkling2Architecture().buildGraph(metadata, weights, effective);
    }

    @SuppressWarnings("unchecked")
    public static GGMLMetadata buildMetadata(Map<String, Object> rootCfg, Map<String, Object> cfg) {
        boolean isLooped = cfg.containsKey("loop_config")
                || (rootCfg != null && String.valueOf(rootCfg.get("model_type")).toLowerCase(Locale.ROOT).contains("loop"));
        String arch = isLooped ? "inkling2_loop" : "inkling2";

        int numLayers = getInt(cfg, "num_hidden_layers", 24);
        int hiddenSize = getInt(cfg, "hidden_size", 2304);
        int numHeads = getInt(cfg, "num_attention_heads", 24);
        int numKvHeads = getInt(cfg, "num_key_value_heads", 8);
        int headDim = getInt(cfg, "head_dim", 128);
        int vocabPadded = getInt(cfg, "vocab_size", 201_024);
        int vocabUnpadded = getInt(cfg, "unpadded_vocab_size", vocabPadded);
        int maxLen = getInt(cfg, "model_max_length", 1_048_576);
        int nExperts = getInt(cfg, "n_routed_experts", 128);
        int nUsed = getInt(cfg, "num_experts_per_tok", 8);
        int inter = getInt(cfg, "intermediate_size", 1152);
        float normEps = (float) getDouble(cfg, "rms_norm_eps", 1e-6);

        boolean[] isSwa = new boolean[numLayers];
        Object localIdsObj = cfg.get("local_layer_ids");
        if (localIdsObj instanceof List) {
            Set<Integer> localSet = new HashSet<>();
            for (Object id : (List<?>) localIdsObj) {
                if (id instanceof Number) {
                    localSet.add(((Number) id).intValue());
                }
            }
            for (int i = 0; i < numLayers; i++) {
                isSwa[i] = localSet.contains(i);
            }
        } else {
            for (int i = 0; i < numLayers; i++) {
                isSwa[i] = ((i + 1) % 6 != 0);
            }
        }

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put(arch + ".attention.relative_length", getInt(cfg, "d_rel", 16));
        raw.put(arch + ".attention.relative_extent", getInt(cfg, "rel_extent", 1024));
        raw.put(arch + ".attention.sliding_window", getInt(cfg, "sliding_window_size", 1024));
        raw.put(arch + ".attention.sliding_window_pattern", isSwa);
        raw.put(arch + ".attn_res.block_size", getInt(cfg, "n_layers_per_attn_res_block", 6));
        raw.put(arch + ".shortconv.l_cache", getInt(cfg, "sconv_kernel_size", 4));
        raw.put(arch + ".attention.log_scale_floor", getInt(cfg, "log_scaling_n_floor", 8192));
        raw.put(arch + ".attention.log_scale_alpha", getDouble(cfg, "log_scaling_alpha", 0.1));
        raw.put(arch + ".attention.qk_clip", getDouble(cfg, "qk_l2_clip_threshold", 22.627416997969522));
        raw.put(arch + ".attention.relative_clip", getDouble(cfg, "rel_l2_clip_threshold", 8.0));
        raw.put(arch + ".activation.situ_beta", getDouble(cfg, "mlp_gate_softcap", 4.0));
        raw.put(arch + ".activation.situ_linear_beta", getDouble(cfg, "mlp_up_softcap", 25.0));
        raw.put(arch + ".expert_weights_scale", getDouble(cfg, "route_scale", 8.0));
        raw.put(arch + ".final_logit_softcapping", getDouble(cfg, "final_logit_softcapping", 30.0));
        raw.put(arch + ".vocab_size", vocabPadded);
        raw.put(arch + ".vocab_size_unpadded", vocabUnpadded);

        if (isLooped && cfg.get("loop_config") instanceof Map) {
            Map<String, Object> lc = (Map<String, Object>) cfg.get("loop_config");
            raw.put(arch + ".loop.start", getInt(lc, "core_start", 6));
            raw.put(arch + ".loop.end", getInt(lc, "core_end", 18));
            raw.put(arch + ".loop.count", getInt(lc, "num_passes", 3));
            raw.put(arch + ".loop.gate_rank", getInt(lc, "gate_rank", 64));
            raw.put(arch + ".loop.varying", Boolean.TRUE.equals(lc.get("is_varloop")));
        }

        return GGMLMetadata.builder()
                .architecture(arch)
                .numLayers(numLayers)
                .hiddenSize(hiddenSize)
                .intermediateSize(inter)
                .numAttentionHeads(numHeads)
                .numKVHeads(numKvHeads)
                .attentionKeyLength(headDim)
                .attentionValueLength(headDim)
                .vocabSize(vocabPadded)
                .contextLength(maxLen)
                .layerNormEpsilon(normEps)
                .expertCount(nExperts)
                .expertUsedCount(nUsed)
                .expertFeedForwardLength(inter)
                .rawMetadata(raw)
                .build();
    }

    @Override
    public Map<String, String> getWeightNameMappings() {
        Map<String, String> m = new LinkedHashMap<>();
        m.put("model.embed_tokens.weight", "token_embd.weight");
        m.put("model.embed_norm.weight", "token_embd_norm.weight");
        m.put("model.norm.weight", "output_norm.weight");
        m.put("model.output_res_query.weight", "output_res_query.weight");
        m.put("lm_head.weight", "output.weight");
        m.put("model.layers.{layer}.input_layernorm.weight", "blk.{layer}.attn_norm.weight");
        m.put("model.layers.{layer}.post_attention_layernorm.weight", "blk.{layer}.ffn_norm.weight");
        m.put("model.layers.{layer}.self_attn.q_proj.weight", "blk.{layer}.attn_q.weight");
        m.put("model.layers.{layer}.self_attn.k_proj.weight", "blk.{layer}.attn_k.weight");
        m.put("model.layers.{layer}.self_attn.v_proj.weight", "blk.{layer}.attn_v.weight");
        m.put("model.layers.{layer}.self_attn.o_proj.weight", "blk.{layer}.attn_output.weight");
        m.put("model.layers.{layer}.self_attn.rel_bias.weight", "blk.{layer}.attn_rel_bias.weight");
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
