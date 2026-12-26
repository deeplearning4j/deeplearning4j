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
import org.nd4j.ggml.architecture.OuroArchitecture;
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
 * SafeTensors architecture builder for ByteDance Ouro ({@code ByteDance/Ouro-1.4B},
 * {@code ByteDance/Ouro-2.6B}, {@code ouro}, {@code OuroForCausalLM}).
 *
 * <p>Maps HuggingFace {@code modeling_ouro.py} sandwich norm names
 * ({@code input_layernorm} &rarr; {@code attn_norm}, {@code input_layernorm_2} &rarr; {@code post_attention_norm},
 * {@code post_attention_layernorm} &rarr; {@code ffn_norm}, {@code post_attention_layernorm_2} &rarr; {@code post_ffw_norm})
 * and sets split-half NEOX RoPE ({@code ropeType = 0}) before delegating to {@link OuroArchitecture}.</p>
 */
public class OuroSafeTensorsBuilder implements SafeTensorsArchitecture {

    private static final Set<String> SUPPORTED = Set.of(
            "ouro",
            "OuroForCausalLM",
            "OuroModel"
    );

    @Override
    public String getName() {
        return "ouro";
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
                if (a != null && a.toString().toLowerCase(Locale.ROOT).startsWith("ouro")) {
                    return true;
                }
            }
        }
        Object modelType = config.get("model_type");
        return modelType != null && "ouro".equalsIgnoreCase(modelType.toString());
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
        GGMLMetadata metadata = buildMetadata(config);
        Map<String, INDArray> canonical = translateWeights(weights);
        ConversionOptions effective = options != null ? options : ConversionOptions.forInference();
        return new OuroArchitecture().buildGraph(metadata, canonical, effective);
    }

    public static GGMLMetadata buildMetadata(Map<String, Object> cfg) {
        int numLayers = getInt(cfg, "num_hidden_layers", 24);
        int hiddenSize = getInt(cfg, "hidden_size", 2048);
        int intermediateSize = getInt(cfg, "intermediate_size", 5632);
        int numHeads = getInt(cfg, "num_attention_heads", 16);
        int numKvHeads = getInt(cfg, "num_key_value_heads", numHeads);
        int headDim = getInt(cfg, "head_dim", hiddenSize / numHeads);
        int vocabSize = getInt(cfg, "vocab_size", 49_152);
        int maxPos = getInt(cfg, "max_position_embeddings", 65_536);
        float normEps = (float) getDouble(cfg, "rms_norm_eps", 1e-6);
        float ropeTheta = (float) getDouble(cfg, "rope_theta", 1_000_000.0);
        int totalUtSteps = getInt(cfg, "total_ut_steps", 4);
        int slidingWindow = getInt(cfg, "sliding_window", 0);

        List<String> layerTypes = new ArrayList<>();
        Object rawTypes = cfg.get("layer_types");
        if (rawTypes instanceof List) {
            for (Object entry : (List<?>) rawTypes) {
                layerTypes.add(entry.toString());
            }
        }

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put(OuroArchitecture.RAW_KEY_NUM_LOOPS, totalUtSteps);
        raw.put(OuroArchitecture.RAW_KEY_SKIP_LOOP_FINAL_NORM, false);
        // SafeTensors Ouro weights are unpermuted split-half NEOX (ropeType = 0)
        raw.put(OuroArchitecture.RAW_KEY_ROPE_TYPE, 0);
        if (slidingWindow > 0) {
            raw.put(OuroArchitecture.RAW_KEY_SLIDING_WINDOW, slidingWindow);
        }
        Object weighted = cfg.get("use_weighted_exit");
        if (weighted instanceof Boolean) {
            raw.put(OuroArchitecture.RAW_KEY_USE_WEIGHTED_EXIT, weighted);
        }

        return GGMLMetadata.builder()
                .architecture("ouro")
                .numLayers(numLayers)
                .hiddenSize(hiddenSize)
                .intermediateSize(intermediateSize)
                .numAttentionHeads(numHeads)
                .numKVHeads(numKvHeads)
                .attentionKeyLength(headDim)
                .attentionValueLength(headDim)
                .vocabSize(vocabSize)
                .contextLength(maxPos)
                .layerNormEpsilon(normEps)
                .ropeFreqBase(ropeTheta)
                .ropeDimensionCount(headDim)
                .ropeType(0)
                .layerTypes(layerTypes)
                .rawMetadata(raw)
                .build();
    }

    public static Map<String, INDArray> translateWeights(Map<String, INDArray> hfWeights) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> entry : hfWeights.entrySet()) {
            String key = entry.getKey();
            String stripped = key.startsWith("model.") ? key.substring("model.".length()) : key;
            INDArray val = entry.getValue();
            if (stripped.equals("embed_tokens.weight")) {
                out.put("token_embd.weight", val);
            } else if (stripped.equals("norm.weight")) {
                out.put("output_norm.weight", val);
            } else if (stripped.equals("lm_head.weight")) {
                out.put("output.weight", val);
            } else if (stripped.equals("early_exit_gate.weight")) {
                out.put("early_exit_gate.weight", val);
            } else if (stripped.equals("early_exit_gate.bias")) {
                out.put("early_exit_gate.bias", val);
            } else if (stripped.startsWith("layers.")) {
                String rest = stripped.substring("layers.".length());
                int dot = rest.indexOf('.');
                if (dot <= 0) {
                    continue;
                }
                String layerIdx = rest.substring(0, dot);
                String suffix = rest.substring(dot + 1);
                String p = "blk." + layerIdx + ".";
                switch (suffix) {
                    case "input_layernorm.weight":
                        out.put(p + "attn_norm.weight", val);
                        break;
                    case "input_layernorm_2.weight":
                        out.put(p + "post_attention_norm.weight", val);
                        break;
                    case "post_attention_layernorm.weight":
                        out.put(p + "ffn_norm.weight", val);
                        break;
                    case "post_attention_layernorm_2.weight":
                        out.put(p + "post_ffw_norm.weight", val);
                        break;
                    case "self_attn.q_proj.weight":
                        out.put(p + "attn_q.weight", val);
                        break;
                    case "self_attn.k_proj.weight":
                        out.put(p + "attn_k.weight", val);
                        break;
                    case "self_attn.v_proj.weight":
                        out.put(p + "attn_v.weight", val);
                        break;
                    case "self_attn.o_proj.weight":
                        out.put(p + "attn_output.weight", val);
                        break;
                    case "self_attn.q_norm.weight":
                        out.put(p + "attn_q_norm.weight", val);
                        break;
                    case "self_attn.k_norm.weight":
                        out.put(p + "attn_k_norm.weight", val);
                        break;
                    case "mlp.gate_proj.weight":
                        out.put(p + "ffn_gate.weight", val);
                        break;
                    case "mlp.up_proj.weight":
                        out.put(p + "ffn_up.weight", val);
                        break;
                    case "mlp.down_proj.weight":
                        out.put(p + "ffn_down.weight", val);
                        break;
                    default:
                        break;
                }
            }
        }
        return out;
    }

    @Override
    public Map<String, String> getWeightNameMappings() {
        Map<String, String> m = new LinkedHashMap<>();
        m.put("model.embed_tokens.weight", "token_embd.weight");
        m.put("model.norm.weight", "output_norm.weight");
        m.put("lm_head.weight", "output.weight");
        m.put("model.early_exit_gate.0.weight", "early_exit_gate.weight");
        m.put("model.early_exit_gate.0.bias", "early_exit_gate.bias");
        m.put("model.layers.{layer}.input_layernorm.weight", "blk.{layer}.attn_norm.weight");
        m.put("model.layers.{layer}.input_layernorm_2.weight", "blk.{layer}.post_attention_norm.weight");
        m.put("model.layers.{layer}.post_attention_layernorm.weight", "blk.{layer}.ffn_norm.weight");
        m.put("model.layers.{layer}.post_attention_layernorm_2.weight", "blk.{layer}.post_ffw_norm.weight");
        m.put("model.layers.{layer}.self_attn.q_proj.weight", "blk.{layer}.attn_q.weight");
        m.put("model.layers.{layer}.self_attn.k_proj.weight", "blk.{layer}.attn_k.weight");
        m.put("model.layers.{layer}.self_attn.v_proj.weight", "blk.{layer}.attn_v.weight");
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
        Object dtype = config != null ? config.get("torch_dtype") : null;
        if (dtype == null && config != null) {
            dtype = config.get("dtype");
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
