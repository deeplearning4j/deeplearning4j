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

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.pipeline.PipelineLoader;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.config.ND4JInferenceWeightDataType;
import org.nd4j.ggml.architecture.LFM3Architecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * SafeTensors architecture builder for Liquid AI LFM-3 ({@code LiquidAI/LFM3-1.7B},
 * {@code lfm3}, {@code Lfm3ForCausalLM}, and text trunks of {@code lfm3_vl} / {@code LFM3-Omni}).
 *
 * <p>Translates HuggingFace {@code modeling_lfm3.py} weight names and {@code config.json}
 * parameters into canonical GGUF tensors/metadata and delegates graph construction to
 * {@link LFM3Architecture}.</p>
 */
@Slf4j
public class Lfm3SafeTensorsBuilder implements SafeTensorsArchitecture {

    private static final Set<String> SUPPORTED = Set.of(
            "lfm3",
            "lfm3_text",
            "lfm3_vl",
            "Lfm3ForCausalLM",
            "Lfm3Model",
            "Lfm3VlForConditionalGeneration"
    );

    @Override
    public String getName() {
        return "lfm3";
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
                if (a != null && a.toString().toLowerCase(Locale.ROOT).startsWith("lfm3")) {
                    return true;
                }
            }
        }
        Object modelType = config.get("model_type");
        if (modelType != null) {
            String mt = modelType.toString().toLowerCase(Locale.ROOT);
            if (mt.equals("lfm3") || mt.startsWith("lfm3_")) {
                return true;
            }
        }
        return false;
    }

    @Override
    public boolean shouldLoadTensor(String tensorName, Map<String, Object> config) {
        if (tensorName == null) {
            return false;
        }
        return !tensorName.startsWith("model.vision_tower.")
                && !tensorName.startsWith("vision_tower.")
                && !tensorName.startsWith("model.multi_modal_projector.")
                && !tensorName.startsWith("multi_modal_projector.")
                && !tensorName.startsWith("audio_tower.");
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

    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               ConversionOptions options) {
        Map<String, Object> textCfg = extractTextConfig(config);
        GGMLMetadata metadata = buildMetadata(textCfg);
        Map<String, INDArray> canonical = translateWeights(weights);
        ConversionOptions effective = options != null ? options : ConversionOptions.forInference();
        return new LFM3Architecture().buildGraph(metadata, canonical, effective);
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> extractTextConfig(Map<String, Object> config) {
        if (config == null) {
            return Map.of();
        }
        Object nested = config.get("text_config");
        if (nested instanceof Map) {
            return (Map<String, Object>) nested;
        }
        return config;
    }

    @SuppressWarnings("unchecked")
    public static GGMLMetadata buildMetadata(Map<String, Object> cfg) {
        int numLayers = getInt(cfg, "num_hidden_layers", 24);
        int hiddenSize = getInt(cfg, "hidden_size", 2048);
        int intermediateSize = getInt(cfg, "intermediate_size", 7680);
        int numHeads = getInt(cfg, "num_attention_heads", 16);
        int numKvHeads = getInt(cfg, "num_key_value_heads", 4);
        int headDim = getInt(cfg, "head_dim", hiddenSize / numHeads);
        int vocabSize = getInt(cfg, "vocab_size", 128_000);
        int maxPos = getInt(cfg, "max_position_embeddings", 262_144);
        float normEps = (float) getDouble(cfg, "norm_eps",
                getDouble(cfg, "rms_norm_eps", 1e-5));
        int slidingWindow = getInt(cfg, "sliding_window", 256);
        int convLCache = getInt(cfg, "conv_L_cache", 7);

        double fullTheta = 1_000_000.0;
        double fullPartial = 0.5;
        double swaTheta = 10_000.0;
        double swaPartial = 1.0;

        Object ropeParamsObj = cfg.get("rope_parameters");
        if (ropeParamsObj instanceof Map) {
            Map<String, Object> ropeParams = (Map<String, Object>) ropeParamsObj;
            if (ropeParams.get("full_attention") instanceof Map) {
                Map<String, Object> fullMap = (Map<String, Object>) ropeParams.get("full_attention");
                fullTheta = getDouble(fullMap, "rope_theta", fullTheta);
                fullPartial = getDouble(fullMap, "partial_rotary_factor", fullPartial);
            }
            if (ropeParams.get("sliding_attention") instanceof Map) {
                Map<String, Object> swaMap = (Map<String, Object>) ropeParams.get("sliding_attention");
                swaTheta = getDouble(swaMap, "rope_theta", swaTheta);
                swaPartial = getDouble(swaMap, "partial_rotary_factor", swaPartial);
            }
        }

        List<String> layerTypes = new ArrayList<>(numLayers);
        Object rawTypes = cfg.get("layer_types");
        if (rawTypes instanceof List && ((List<?>) rawTypes).size() == numLayers) {
            for (Object entry : (List<?>) rawTypes) {
                layerTypes.add(entry.toString());
            }
        } else {
            for (int i = 0; i < numLayers; i++) {
                if (i % 4 == 2) {
                    layerTypes.add("full_attention");
                } else if (i % 4 == 0 && i > 0) {
                    layerTypes.add("sliding_attention");
                } else {
                    layerTypes.add("conv");
                }
            }
        }

        boolean[] swaPattern = new boolean[numLayers];
        List<Integer> kvPerLayer = new ArrayList<>(numLayers);
        for (int i = 0; i < numLayers; i++) {
            String t = layerTypes.get(i).toLowerCase(Locale.ROOT);
            boolean conv = t.contains("conv");
            swaPattern[i] = !conv && (t.contains("sliding") || t.contains("swa"));
            kvPerLayer.add(conv ? 0 : numKvHeads);
        }

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put("lfm3.rope.freq_base", fullTheta);
        raw.put(LFM3Architecture.RAW_KEY_ROPE_FREQ_BASE_SWA, swaTheta);
        raw.put(LFM3Architecture.RAW_KEY_FULL_PARTIAL_ROTARY, fullPartial);
        raw.put(LFM3Architecture.RAW_KEY_SWA_PARTIAL_ROTARY, swaPartial);
        raw.put(LFM3Architecture.RAW_KEY_SLIDING_WINDOW, slidingWindow);
        raw.put(LFM3Architecture.RAW_KEY_SLIDING_WINDOW_PATTERN, swaPattern);
        raw.put(LFM3Architecture.RAW_KEY_SHORTCONV_L_CACHE, convLCache);

        return GGMLMetadata.builder()
                .architecture("lfm3")
                .numLayers(numLayers)
                .hiddenSize(hiddenSize)
                .intermediateSize(intermediateSize)
                .numAttentionHeads(numHeads)
                .numKVHeads(numKvHeads)
                .kvHeadsPerLayer(kvPerLayer)
                .attentionKeyLength(headDim)
                .attentionValueLength(headDim)
                .vocabSize(vocabSize)
                .contextLength(maxPos)
                .layerNormEpsilon(normEps)
                .ropeFreqBase((float) fullTheta)
                .ropeDimensionCount(headDim)
                .ropeType(0)
                .layerTypes(layerTypes)
                .rawMetadata(raw)
                .build();
    }

    public static Map<String, INDArray> translateWeights(Map<String, INDArray> hfWeights) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> entry : hfWeights.entrySet()) {
            String rawKey = stripPrefix(entry.getKey());
            INDArray val = entry.getValue();
            if (rawKey.equals("embed_tokens.weight")) {
                out.put("token_embd.weight", val);
            } else if (rawKey.equals("embedding_norm.weight") || rawKey.equals("norm.weight")) {
                out.put("output_norm.weight", val);
            } else if (rawKey.equals("lm_head.weight")) {
                out.put("output.weight", val);
            } else if (rawKey.startsWith("layers.")) {
                String rest = rawKey.substring("layers.".length());
                int dot = rest.indexOf('.');
                if (dot <= 0) {
                    continue;
                }
                String layerIdx = rest.substring(0, dot);
                String suffix = rest.substring(dot + 1);
                String ggufPrefix = "blk." + layerIdx + ".";
                switch (suffix) {
                    case "operator_norm.weight":
                        out.put(ggufPrefix + "attn_norm.weight", val);
                        break;
                    case "post_operator_norm.weight":
                        out.put(ggufPrefix + "post_attention_norm.weight", val);
                        break;
                    case "ffn_norm.weight":
                        out.put(ggufPrefix + "ffn_norm.weight", val);
                        break;
                    case "post_ffn_norm.weight":
                        out.put(ggufPrefix + "post_ffw_norm.weight", val);
                        break;
                    case "self_attn.q_proj.weight":
                        out.put(ggufPrefix + "attn_q.weight", val);
                        break;
                    case "self_attn.k_proj.weight":
                        out.put(ggufPrefix + "attn_k.weight", val);
                        break;
                    case "self_attn.v_proj.weight":
                        out.put(ggufPrefix + "attn_v.weight", val);
                        break;
                    case "self_attn.o_proj.weight":
                        out.put(ggufPrefix + "attn_output.weight", val);
                        break;
                    case "self_attn.gate_proj.weight":
                        out.put(ggufPrefix + "attn_gate.weight", val);
                        break;
                    case "self_attn.q_norm.weight":
                    case "self_attn.q_layernorm.weight":
                        out.put(ggufPrefix + "attn_q_norm.weight", val);
                        break;
                    case "self_attn.k_norm.weight":
                    case "self_attn.k_layernorm.weight":
                        out.put(ggufPrefix + "attn_k_norm.weight", val);
                        break;
                    case "conv.in_proj.weight":
                        out.put(ggufPrefix + "shortconv.in_proj.weight", val);
                        break;
                    case "conv.in_proj.bias":
                        out.put(ggufPrefix + "shortconv.in_proj.bias", val);
                        break;
                    case "conv.out_proj.weight":
                        out.put(ggufPrefix + "shortconv.out_proj.weight", val);
                        break;
                    case "conv.out_proj.bias":
                        out.put(ggufPrefix + "shortconv.out_proj.bias", val);
                        break;
                    case "conv.conv.weight":
                        // HF Conv1d stores [hidden, 1, kernel]; causalConv1d expects [hidden, kernel]
                        INDArray conv2d = (val != null && val.rank() == 3 && val.size(1) == 1)
                                ? val.reshape(val.size(0), val.size(2))
                                : val;
                        out.put(ggufPrefix + "shortconv.conv.weight", conv2d);
                        break;
                    case "conv.conv.bias":
                        out.put(ggufPrefix + "shortconv.conv.bias", val);
                        break;
                    case "feed_forward.w1.weight":
                        out.put(ggufPrefix + "ffn_gate.weight", val);
                        break;
                    case "feed_forward.w3.weight":
                        out.put(ggufPrefix + "ffn_up.weight", val);
                        break;
                    case "feed_forward.w2.weight":
                        out.put(ggufPrefix + "ffn_down.weight", val);
                        break;
                    default:
                        break;
                }
            }
        }
        return out;
    }

    private static String stripPrefix(String name) {
        if (name.startsWith("model.language_model.")) {
            return name.substring("model.language_model.".length());
        }
        if (name.startsWith("language_model.model.")) {
            return name.substring("language_model.model.".length());
        }
        if (name.startsWith("model.")) {
            return name.substring("model.".length());
        }
        return name;
    }

    @Override
    public Map<String, String> getWeightNameMappings() {
        Map<String, String> m = new LinkedHashMap<>();
        m.put("model.embed_tokens.weight", "token_embd.weight");
        m.put("model.embedding_norm.weight", "output_norm.weight");
        m.put("lm_head.weight", "output.weight");
        m.put("model.layers.{layer}.operator_norm.weight", "blk.{layer}.attn_norm.weight");
        m.put("model.layers.{layer}.post_operator_norm.weight", "blk.{layer}.post_attention_norm.weight");
        m.put("model.layers.{layer}.ffn_norm.weight", "blk.{layer}.ffn_norm.weight");
        m.put("model.layers.{layer}.post_ffn_norm.weight", "blk.{layer}.post_ffw_norm.weight");
        m.put("model.layers.{layer}.self_attn.q_proj.weight", "blk.{layer}.attn_q.weight");
        m.put("model.layers.{layer}.self_attn.k_proj.weight", "blk.{layer}.attn_k.weight");
        m.put("model.layers.{layer}.self_attn.v_proj.weight", "blk.{layer}.attn_v.weight");
        m.put("model.layers.{layer}.self_attn.out_proj.weight", "blk.{layer}.attn_output.weight");
        m.put("model.layers.{layer}.self_attn.q_layernorm.weight", "blk.{layer}.attn_q_norm.weight");
        m.put("model.layers.{layer}.self_attn.k_layernorm.weight", "blk.{layer}.attn_k_norm.weight");
        m.put("model.layers.{layer}.self_attn.gate_proj.weight", "blk.{layer}.attn_gate.weight");
        m.put("model.layers.{layer}.conv.in_proj.weight", "blk.{layer}.shortconv.in_proj.weight");
        m.put("model.layers.{layer}.conv.conv.weight", "blk.{layer}.shortconv.conv.weight");
        m.put("model.layers.{layer}.conv.out_proj.weight", "blk.{layer}.shortconv.out_proj.weight");
        m.put("model.layers.{layer}.feed_forward.w1.weight", "blk.{layer}.ffn_gate.weight");
        m.put("model.layers.{layer}.feed_forward.w3.weight", "blk.{layer}.ffn_up.weight");
        m.put("model.layers.{layer}.feed_forward.w2.weight", "blk.{layer}.ffn_down.weight");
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
        Object v = cfg.get(key);
        return v instanceof Number ? ((Number) v).intValue() : def;
    }

    private static double getDouble(Map<String, Object> cfg, String key, double def) {
        Object v = cfg.get(key);
        return v instanceof Number ? ((Number) v).doubleValue() : def;
    }
}
