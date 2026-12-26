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
import org.nd4j.ggml.architecture.HrmTextArchitecture;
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
 * SafeTensors architecture builder for HRM-Text ({@code hrm_text}, {@code HrmTextForCausalLM}).
 */
public class HrmTextSafeTensorsBuilder implements SafeTensorsArchitecture {

    private static final Set<String> SUPPORTED = Set.of(
            "hrm_text",
            "hrm-text",
            "HrmTextForCausalLM",
            "HrmTextModel"
    );

    @Override
    public String getName() {
        return "hrm_text";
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
                if (a != null && a.toString().toLowerCase(Locale.ROOT).startsWith("hrmtext")) {
                    return true;
                }
            }
        }
        Object modelType = config.get("model_type");
        return modelType != null && ("hrm_text".equalsIgnoreCase(modelType.toString())
                || "hrm-text".equalsIgnoreCase(modelType.toString()));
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
        int lps = getInt(config, "num_layers_per_stack", getInt(config, "layers_per_stack", 4));
        GGMLMetadata metadata = buildMetadata(config, lps);
        Map<String, INDArray> canonical = translateWeights(weights, lps);
        ConversionOptions effective = options != null ? options : ConversionOptions.forInference();
        return new HrmTextArchitecture().buildGraph(metadata, canonical, effective);
    }

    public static GGMLMetadata buildMetadata(Map<String, Object> cfg, int lps) {
        int hCycles = getInt(cfg, "h_cycles", 2);
        int lCycles = getInt(cfg, "l_cycles", 2);
        int totalSlots = lps * hCycles * (lCycles + 1);
        int hiddenSize = getInt(cfg, "hidden_size", 1536);
        int intermediateSize = getInt(cfg, "intermediate_size", 4096);
        int numHeads = getInt(cfg, "num_attention_heads", 12);
        int numKvHeads = getInt(cfg, "num_key_value_heads", numHeads);
        int headDim = getInt(cfg, "head_dim", hiddenSize / numHeads);
        int vocabSize = getInt(cfg, "vocab_size", 65_536);
        int maxPos = getInt(cfg, "max_position_embeddings", 8192);
        float normEps = (float) getDouble(cfg, "rms_norm_eps", 1e-5);
        float ropeTheta = (float) getDouble(cfg, "rope_theta", 10_000.0);
        double embeddingScale = getDouble(cfg, "embedding_scale", 1.0);

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put(HrmTextArchitecture.RAW_KEY_LAYERS_PER_STACK, lps);
        raw.put(HrmTextArchitecture.RAW_KEY_H_CYCLES, hCycles);
        raw.put(HrmTextArchitecture.RAW_KEY_L_CYCLES, lCycles);
        raw.put(HrmTextArchitecture.RAW_KEY_EMBEDDING_SCALE, embeddingScale);
        raw.put(HrmTextArchitecture.RAW_KEY_ROPE_TYPE, 0);

        return GGMLMetadata.builder()
                .architecture("hrm_text")
                .numLayers(totalSlots)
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
                .rawMetadata(raw)
                .build();
    }

    public static Map<String, INDArray> translateWeights(Map<String, INDArray> hfWeights, int lps) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> entry : hfWeights.entrySet()) {
            String key = entry.getKey();
            String stripped = key.startsWith("model.") ? key.substring("model.".length()) : key;
            INDArray val = entry.getValue();
            if (stripped.equals("embed_tokens.weight")) {
                out.put("token_embd.weight", val);
            } else if (stripped.equals("lm_head.weight")) {
                out.put("output.weight", val);
            } else if (stripped.equals("z_l_init") || stripped.equals("z_l_init.weight")
                    || stripped.equals("hrm.z_l_init")) {
                out.put("hrm.z_l_init", val);
            } else if (stripped.startsWith("low_layers.") || stripped.startsWith("l_level.layers.")) {
                String rest = stripped.startsWith("low_layers.")
                        ? stripped.substring("low_layers.".length())
                        : stripped.substring("l_level.layers.".length());
                mapLayerWeight(out, rest, 0, val);
            } else if (stripped.startsWith("high_layers.") || stripped.startsWith("h_level.layers.")) {
                String rest = stripped.startsWith("high_layers.")
                        ? stripped.substring("high_layers.".length())
                        : stripped.substring("h_level.layers.".length());
                mapLayerWeight(out, rest, lps, val);
            } else if (stripped.startsWith("layers.")) {
                mapLayerWeight(out, stripped.substring("layers.".length()), 0, val);
            }
        }
        return out;
    }

    private static void mapLayerWeight(Map<String, INDArray> out, String rest, int offset, INDArray val) {
        int dot = rest.indexOf('.');
        if (dot <= 0) {
            return;
        }
        int idx = Integer.parseInt(rest.substring(0, dot)) + offset;
        String suffix = rest.substring(dot + 1);
        String p = "blk." + idx + ".";
        switch (suffix) {
            case "self_attn.q_proj.weight":
                out.put(p + "attn_q.weight", val);
                break;
            case "self_attn.k_proj.weight":
                out.put(p + "attn_k.weight", val);
                break;
            case "self_attn.v_proj.weight":
                out.put(p + "attn_v.weight", val);
                break;
            case "self_attn.gate_proj.weight":
                out.put(p + "attn_gate.weight", val);
                break;
            case "self_attn.o_proj.weight":
                out.put(p + "attn_output.weight", val);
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

    @Override
    public Map<String, String> getWeightNameMappings() {
        Map<String, String> m = new LinkedHashMap<>();
        m.put("model.embed_tokens.weight", "token_embd.weight");
        m.put("model.z_l_init", "hrm.z_l_init");
        m.put("lm_head.weight", "output.weight");
        m.put("model.l_layers.{layer}.self_attn.q_proj.weight", "blk.{layer}.attn_q.weight");
        m.put("model.l_layers.{layer}.self_attn.k_proj.weight", "blk.{layer}.attn_k.weight");
        m.put("model.l_layers.{layer}.self_attn.v_proj.weight", "blk.{layer}.attn_v.weight");
        m.put("model.l_layers.{layer}.self_attn.o_proj.weight", "blk.{layer}.attn_output.weight");
        m.put("model.l_layers.{layer}.self_attn.gate_proj.weight", "blk.{layer}.attn_gate.weight");
        m.put("model.l_layers.{layer}.mlp.gate_proj.weight", "blk.{layer}.ffn_gate.weight");
        m.put("model.l_layers.{layer}.mlp.up_proj.weight", "blk.{layer}.ffn_up.weight");
        m.put("model.l_layers.{layer}.mlp.down_proj.weight", "blk.{layer}.ffn_down.weight");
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
