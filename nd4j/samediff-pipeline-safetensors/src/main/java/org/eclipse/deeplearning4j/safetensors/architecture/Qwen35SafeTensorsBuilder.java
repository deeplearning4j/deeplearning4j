/*
 *  ******************************************************************************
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
import org.eclipse.deeplearning4j.safetensors.ModelOptNvfp4Quantizer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.config.ND4JInferenceWeightDataType;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.LLaMAArchitecture;
import org.nd4j.ggml.architecture.ModelArchitecture;
import org.nd4j.ggml.architecture.QuantizedLinear;
import org.nd4j.ggml.architecture.Qwen35MoeArchitecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * SafeTensors architecture builder for the Qwen3.5 / Qwen3.6 / Qwen3.8 model family
 * ({@code qwen3_5}, {@code qwen3_5_text}, {@code qwen3_5_moe}, {@code Qwen3_5ForConditionalGeneration},
 * {@code Qwen3_5ForCausalLM}), covering:
 * <ul>
 *   <li>{@code compressed-tensors} mixed-precision checkpoints (e.g. {@code unsloth/Qwen3.8-27B-NVFP4}):
 *       NVFP4 {@code *.weight_packed} + {@code *.weight_scale} + reciprocal {@code *.weight_global_scale}
 *       mapped natively onto {@code modelopt_nvfp4_linear}, and per-channel / per-tensor FP8
 *       {@code *.weight} + {@code *.weight_scale} mapped onto {@link QuantizedLinear#FP8_BLOCK_SCALE};</li>
 *   <li>NVIDIA ModelOpt checkpoints ({@code *.weight} + {@code *.weight_scale} + {@code *.weight_scale_2}
 *       for NVFP4, or {@code *.weight_scale} + {@code *.input_scale} for FP8);</li>
 *   <li>Block-wise FP8 ({@code *.weight_scale_inv}) and MLX affine-quantized checkpoints;</li>
 *   <li>Dense BF16 / FP16 / FP32 checkpoints, with optional NextN/MTP predictor layer ({@code mtp.*}).</li>
 * </ul>
 */
@Slf4j
public class Qwen35SafeTensorsBuilder implements SafeTensorsArchitecture {

    private static final Set<String> SUPPORTED = Set.of(
            "qwen3_5",
            "qwen3_5_text",
            "qwen3_5_moe",
            "qwen3_5_moe_text",
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5ForCausalLM",
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen3_5MoeForCausalLM"
    );

    @Override
    public String getName() {
        return "qwen3_5";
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
            for (Object arch : (List<?>) archField) {
                String norm = arch.toString().toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9_]", "");
                if (norm.startsWith("qwen3_5") || norm.startsWith("qwen35")) {
                    return true;
                }
            }
        }
        Object modelType = config.get("model_type");
        if (modelType != null) {
            String mt = modelType.toString().toLowerCase(Locale.ROOT);
            if (mt.startsWith("qwen3_5") || mt.startsWith("qwen35")) {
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
        // Skip vision tower weights and W4A4 / FP8-KV-cache auxiliary scales that the text
        // decoder graph (W4A16 NVFP4 + floating KV cache) does not consume.
        return !tensorName.startsWith("model.visual.")
                && !tensorName.startsWith("visual.")
                && !tensorName.startsWith("vision_tower.")
                && !tensorName.startsWith("vpm.")
                && !tensorName.startsWith("resampler.")
                && !tensorName.startsWith("apm.")
                && !tensorName.startsWith("audio_projection_layer.")
                && !tensorName.startsWith("tts.")
                && !tensorName.endsWith(".input_global_scale")
                && !tensorName.endsWith(".k_scale")
                && !tensorName.endsWith(".v_scale");
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config) {
        return buildGraph(weights, config, (PipelineLoader.LoadConfig) null);
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               PipelineLoader.LoadConfig loadConfig) {
        return buildGraphWithOwnership(weights, config, loadConfig, false);
    }

    @Override
    public SameDiff buildGraphOwned(Map<String, INDArray> weights, Map<String, Object> config,
                                    PipelineLoader.LoadConfig loadConfig) {
        return buildGraphWithOwnership(weights, config, loadConfig, true);
    }

    private SameDiff buildGraphWithOwnership(Map<String, INDArray> weights, Map<String, Object> config,
                                             PipelineLoader.LoadConfig loadConfig,
                                             boolean releaseConsumedWeights) {
        Map<String, Object> textCfg = extractTextConfig(config);
        DataType targetDtype = resolveTargetDataType(loadConfig, config, textCfg);
        ConversionOptions options = ConversionOptions.forInference();
        options.setTargetDataType(targetDtype);
        options.setReleaseConsumedWeights(releaseConsumedWeights);
        return buildGraph(weights, config, options);
    }

    /**
     * Build an executable Qwen3.5 SameDiff graph with explicit {@link ConversionOptions}.
     */
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               ConversionOptions options) {
        Map<String, Object> textCfg = extractTextConfig(config);
        ArchitectureConfig archConfig = parseArchitectureConfig(config);
        long[] fp8BlockSize = parseFp8BlockSize(config, textCfg);
        Map<String, Object> mlxQuantCfg = extractMlxQuantConfig(config, textCfg);
        ConversionOptions effectiveOptions = options != null ? options : ConversionOptions.forInference();
        DataType targetDtype = effectiveOptions.getTargetDataType();

        Map<String, INDArray> canonical = translateWeights(
                weights, archConfig, fp8BlockSize, targetDtype, mlxQuantCfg,
                effectiveOptions.isReleaseConsumedWeights());

        if (archConfig.getNumMtpLayers() > 0) {
            String ehKey = "blk." + archConfig.getNumLayers() + ".nextn.eh_proj.weight";
            if (!canonical.containsKey(ehKey)) {
                log.warn("Qwen3.5 config declares {} MTP layer(s) but {} was not found in weights; "
                                + "building trunk-only graph without MTP branch",
                        archConfig.getNumMtpLayers(), ehKey);
                archConfig.setNumMtpLayers(0);
            } else if (shouldQuantizeMtpNvfp4(canonical)) {
                quantizeMtpProjectionsToNvfp4(
                        archConfig, canonical, effectiveOptions.isReleaseConsumedWeights());
            }
        }

        int linearKeyHeads = getInt(textCfg, "linear_num_key_heads", 0);
        LLaMAArchitecture arch = buildArchitecture(archConfig, linearKeyHeads);
        return arch.buildGraph(archConfig, canonical, effectiveOptions);
    }

    private static boolean shouldQuantizeMtpNvfp4(Map<String, INDArray> canonical) {
        String prop = System.getProperty("nd4j.safetensors.quantizeMtpNvfp4");
        if (prop != null && !prop.isBlank()) {
            return Boolean.parseBoolean(prop);
        }
        // Auto-quantize dense MTP projections to NVFP4 when the trunk uses ModelOpt NVFP4,
        // matching ModelOptQwenImporter's NVFP4 recipe (~4x less MTP draft memory traffic).
        for (String key : canonical.keySet()) {
            if (key.endsWith(QuantizedLinear.MODELOPT_BLOCK_SCALE)) {
                return true;
            }
        }
        return false;
    }

    private static void quantizeMtpProjectionsToNvfp4(ArchitectureConfig archConfig,
                                                      Map<String, INDArray> canonical,
                                                      boolean releaseConsumedWeights) {
        int quantizedCount = 0;
        long bytesBefore = 0L;
        long bytesAfter = 0L;
        for (int m = 0; m < archConfig.getNumMtpLayers(); m++) {
            String blk = "blk." + (archConfig.getNumLayers() + m) + ".";
            for (String projection : List.of(
                    "nextn.eh_proj.weight",
                    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")) {
                String key = blk + projection;
                INDArray dense = canonical.get(key);
                if (dense == null || dense.rank() != 2 || !dense.dataType().isFPType()) {
                    continue;
                }
                if (canonical.containsKey(key + QuantizedLinear.MODELOPT_BLOCK_SCALE)
                        || canonical.containsKey(key + QuantizedLinear.FP8_BLOCK_SCALE)
                        || canonical.containsKey(key + QuantizedLinear.MODELOPT_FP8_SCALE)) {
                    continue;
                }
                if (dense.size(1) <= 0 || (dense.size(1) % ModelOptNvfp4Quantizer.BLOCK) != 0) {
                    continue;
                }
                bytesBefore += dense.length() * dense.dataType().width();
                ModelOptNvfp4Quantizer.Quantized q = ModelOptNvfp4Quantizer.quantize(dense);
                canonical.put(key, q.packed);
                canonical.put(key + QuantizedLinear.MODELOPT_BLOCK_SCALE, q.blockScales);
                canonical.put(key + QuantizedLinear.MODELOPT_GLOBAL_SCALE, q.globalScale);
                bytesAfter += q.packed.length() * q.packed.dataType().width()
                        + q.blockScales.length() * q.blockScales.dataType().width()
                        + q.globalScale.length() * q.globalScale.dataType().width();
                quantizedCount++;
                if (releaseConsumedWeights && !dense.wasClosed()) {
                    dense.close();
                }
            }
        }
        if (quantizedCount > 0) {
            log.info("Quantized {} dense MTP projection(s) to NVFP4 ({} MB -> {} MB)",
                    quantizedCount, bytesBefore / (1024L * 1024L), bytesAfter / (1024L * 1024L));
        }
    }

    private static LLaMAArchitecture buildArchitecture(ArchitectureConfig archConfig, int linearKeyHeads) {
        if (archConfig.getNumExperts() > 0) {
            return new Qwen35MoeArchitecture() {
                @Override
                protected int getGdnKeyHeads(int valueHeads) {
                    return linearKeyHeads > 0 ? linearKeyHeads : super.getGdnKeyHeads(valueHeads);
                }

                @Override
                protected boolean multiplyNormInFloat() {
                    return true;
                }
            };
        }
        return new LLaMAArchitecture() {
            @Override
            protected int getGdnKeyHeads(int valueHeads) {
                return linearKeyHeads > 0 ? linearKeyHeads : super.getGdnKeyHeads(valueHeads);
            }

            @Override
            protected boolean multiplyNormInFloat() {
                return true;
            }
        };
    }

    public static ArchitectureConfig parseArchitectureConfig(Map<String, Object> rawConfig) {
        Map<String, Object> cfg = extractTextConfig(rawConfig);

        int numLayers = getInt(cfg, "num_hidden_layers", 32);
        int hiddenSize = getInt(cfg, "hidden_size", 4096);
        int intermediateSize = getInt(cfg, "intermediate_size", 0);
        int numHeads = getInt(cfg, "num_attention_heads", 24);
        int numKvHeads = getInt(cfg, "num_key_value_heads", 4);
        int headDim = getInt(cfg, "head_dim", hiddenSize / Math.max(numHeads, 1));
        int vocabSize = getInt(cfg, "vocab_size", 248320);
        int maxPos = getInt(cfg, "max_position_embeddings", 262144);
        float rmsEps = getFloat(cfg, "rms_norm_eps", 1e-6f);

        Map<String, Object> ropeParams = asMap(cfg.get("rope_parameters"));
        float ropeTheta = ropeParams != null
                ? getFloat(ropeParams, "rope_theta", getFloat(cfg, "rope_theta", 10_000_000.0f))
                : getFloat(cfg, "rope_theta", 10_000_000.0f);
        float partialRotary = ropeParams != null
                ? getFloat(ropeParams, "partial_rotary_factor", getFloat(cfg, "partial_rotary_factor", 0.25f))
                : getFloat(cfg, "partial_rotary_factor", 0.25f);
        int ropeDimCount = Math.round(headDim * partialRotary);

        List<String> layerTypes = getStringList(cfg, "layer_types");
        int fullAttnInterval = getInt(cfg, "full_attention_interval", 4);
        int gdnKeyHeads = getInt(cfg, "linear_num_key_heads", 0);

        int numExperts = getInt(cfg, "num_experts", 0);
        int numExpertsPerTok = getInt(cfg, "num_experts_per_tok", 0);
        int moeInter = getInt(cfg, "moe_intermediate_size", intermediateSize);
        int sharedInter = getInt(cfg, "shared_expert_intermediate_size", 0);
        int numMtp = getInt(cfg, "mtp_num_hidden_layers", getInt(cfg, "num_nextn_predict_layers", 0));

        ArchitectureConfig.ArchitectureConfigBuilder builder = ArchitectureConfig.builder()
                .numLayers(numLayers)
                .hiddenSize(hiddenSize)
                .intermediateSize(intermediateSize > 0 ? intermediateSize : moeInter)
                .numAttentionHeads(numHeads)
                .numKVHeads(numKvHeads)
                .headDim(headDim)
                .vocabSize(vocabSize)
                .contextLength(maxPos)
                .layerNormEpsilon(rmsEps)
                .ropeFreqBase(ropeTheta)
                .ropeDimensionCount(ropeDimCount)
                .ropeType(0)
                .fullAttentionInterval(fullAttnInterval)
                .layerTypes(layerTypes.isEmpty() ? null : layerTypes)
                .ssmGroupCount(gdnKeyHeads)
                .numMtpLayers(numMtp)
                .exportRecurrentStatePrefixes(ModelArchitecture.recurrentStatePrefixesRequested())
                .inPlaceRecurrentStateCommit(ModelArchitecture.inPlaceRecurrentStateCommitRequested());

        if (numExperts > 0 && numExpertsPerTok > 0) {
            builder.numExperts(numExperts)
                    .numExpertsPerToken(numExpertsPerTok)
                    .expertFeedForwardLength(moeInter)
                    .sharedIntermediateSize(sharedInter)
                    .expertWeightsNorm(true)
                    .expertGatingFunc(ArchitectureConfig.EXPERT_GATING_SOFTMAX);
        }
        return builder.build();
    }

    public static Map<String, INDArray> translateWeights(Map<String, INDArray> hfWeights,
                                                         ArchitectureConfig config,
                                                         long[] fp8BlockSize,
                                                         DataType targetDtype,
                                                         Map<String, Object> mlxQuantCfg,
                                                         boolean releaseConsumedWeights) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        String lmPrefix = detectLanguageModelPrefix(hfWeights);
        Map<String, Object> quantCfg = mlxQuantCfg != null ? mlxQuantCfg : Map.of();

        // Embeddings and output head
        String embKey = lmPrefix + "embed_tokens.weight";
        if (hfWeights.containsKey(embKey)) {
            out.put("token_embd.weight",
                    dequantizeOrConvertEmbed(hfWeights, embKey, quantCfg, targetDtype, releaseConsumedWeights));
        }
        putLinearAny(out, hfWeights, "output.weight", fp8BlockSize, targetDtype, quantCfg, releaseConsumedWeights,
                "lm_head", "llm.lm_head", "language_model.lm_head", lmPrefix + "lm_head");
        putRmsNormPlusOneAny(out, hfWeights, "output_norm.weight", lmPrefix + "norm.weight");

        // Trunk layers 0 .. numLayers - 1
        int numLayers = config.getNumLayers();
        for (int i = 0; i < numLayers; i++) {
            translateLayerWeights(out, hfWeights, lmPrefix + "layers." + i + ".", "blk." + i + ".",
                    fp8BlockSize, targetDtype, quantCfg, releaseConsumedWeights);
        }

        // Optional MTP predictor layers
        for (int m = 0; m < config.getNumMtpLayers(); m++) {
            int layerIdx = numLayers + m;
            String blk = "blk." + layerIdx + ".";
            String mtpLayerPrefix = "mtp.layers." + m + ".";
            String altLayerPrefix = lmPrefix + "layers." + layerIdx + ".";
            boolean usesMtpPrefix = hasAnyKeyWithPrefix(hfWeights, mtpLayerPrefix);
            translateLayerWeights(out, hfWeights, usesMtpPrefix ? mtpLayerPrefix : altLayerPrefix,
                    blk, fp8BlockSize, targetDtype, quantCfg, releaseConsumedWeights);

            String nextnPrefix = blk + "nextn.";
            putRmsNormPlusOneAny(out, hfWeights, nextnPrefix + "enorm.weight",
                    "mtp.pre_fc_norm_embedding.weight",
                    "mtp.layers." + m + ".pre_fc_norm_embedding.weight");
            putRmsNormPlusOneAny(out, hfWeights, nextnPrefix + "hnorm.weight",
                    "mtp.pre_fc_norm_hidden.weight",
                    "mtp.layers." + m + ".pre_fc_norm_hidden.weight");
            putRmsNormPlusOneAny(out, hfWeights, nextnPrefix + "shared_head_norm.weight",
                    "mtp.norm.weight", "mtp.shared_head.norm.weight");
            putLinearAny(out, hfWeights, nextnPrefix + "eh_proj.weight", fp8BlockSize, targetDtype,
                    quantCfg, releaseConsumedWeights,
                    "mtp.fc", "mtp.eh_proj", "mtp.layers." + m + ".fc");
            putLinearAny(out, hfWeights, nextnPrefix + "shared_head_head.weight", fp8BlockSize, targetDtype,
                    quantCfg, releaseConsumedWeights,
                    "mtp.shared_head.head", "mtp.lm_head");
        }

        return out;
    }

    private static void translateLayerWeights(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                              String hfLayer, String blk, long[] fp8BlockSize,
                                              DataType targetDtype, Map<String, Object> quantCfg,
                                              boolean releaseConsumedWeights) {
        putRmsNormPlusOneAny(out, hfWeights, blk + "attn_norm.weight", hfLayer + "input_layernorm.weight");
        putRmsNormPlusOneAny(out, hfWeights, blk + "post_attention_norm.weight",
                hfLayer + "post_attention_layernorm.weight");

        // Linear attention (GDN)
        putLinearAny(out, hfWeights, blk + "attn_qkv.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "linear_attn.in_proj_qkv");
        putLinearAny(out, hfWeights, blk + "attn_gate.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "linear_attn.in_proj_z");
        putLinearAny(out, hfWeights, blk + "ssm_beta.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "linear_attn.in_proj_b");
        putLinearAny(out, hfWeights, blk + "ssm_alpha.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "linear_attn.in_proj_a");
        putLinearAny(out, hfWeights, blk + "ssm_out.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "linear_attn.out_proj");
        putConv1dWeightAny(out, hfWeights, blk + "ssm_conv1d.weight", targetDtype,
                hfLayer + "linear_attn.conv1d.weight");
        if (hfWeights.containsKey(hfLayer + "linear_attn.A_log")) {
            INDArray rawALog = hfWeights.get(hfLayer + "linear_attn.A_log");
            INDArray aLog = rawALog.dataType() == DataType.FLOAT ? rawALog.dup() : rawALog.castTo(DataType.FLOAT);
            out.put(blk + "ssm_a", Transforms.exp(aLog, true).negi());
        }
        if (hfWeights.containsKey(hfLayer + "linear_attn.dt_bias")) {
            INDArray rawDt = hfWeights.get(hfLayer + "linear_attn.dt_bias");
            out.put(blk + "ssm_dt.bias", rawDt.dataType() == DataType.FLOAT ? rawDt : rawDt.castTo(DataType.FLOAT));
        }
        // Gated RMSNorm in GDN is already one-centered (do NOT add +1).
        if (hfWeights.containsKey(hfLayer + "linear_attn.norm.weight")) {
            INDArray rawNorm = hfWeights.get(hfLayer + "linear_attn.norm.weight");
            out.put(blk + "ssm_norm.weight",
                    rawNorm.dataType() == DataType.FLOAT ? rawNorm : rawNorm.castTo(DataType.FLOAT));
        }

        // Full attention (with gated Q projection & one-centered QK norms)
        putLinearAny(out, hfWeights, blk + "attn_q.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "self_attn.q_proj");
        putLinearAny(out, hfWeights, blk + "attn_k.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "self_attn.k_proj");
        putLinearAny(out, hfWeights, blk + "attn_v.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "self_attn.v_proj");
        putLinearAny(out, hfWeights, blk + "attn_output.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "self_attn.o_proj");
        putRmsNormPlusOneAny(out, hfWeights, blk + "attn_q_norm.weight", hfLayer + "self_attn.q_norm.weight");
        putRmsNormPlusOneAny(out, hfWeights, blk + "attn_k_norm.weight", hfLayer + "self_attn.k_norm.weight");

        // FFN (Dense or MoE)
        putLinearAny(out, hfWeights, blk + "ffn_gate.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "mlp.gate_proj");
        putLinearAny(out, hfWeights, blk + "ffn_up.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "mlp.up_proj");
        putLinearAny(out, hfWeights, blk + "ffn_down.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "mlp.down_proj");
        putLinearAny(out, hfWeights, blk + "ffn_gate_inp.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "mlp.gate");
        putRoutedExpertWeightAny(out, hfWeights, blk + "ffn_gate_up_exps.weight", targetDtype,
                releaseConsumedWeights, hfLayer + "mlp.experts.gate_up_proj");
        putRoutedExpertWeightAny(out, hfWeights, blk + "ffn_gate_exps.weight", targetDtype,
                releaseConsumedWeights, hfLayer + "mlp.switch_mlp.gate_proj.weight", hfLayer + "mlp.experts.gate_proj");
        putRoutedExpertWeightAny(out, hfWeights, blk + "ffn_up_exps.weight", targetDtype,
                releaseConsumedWeights, hfLayer + "mlp.switch_mlp.up_proj.weight", hfLayer + "mlp.experts.up_proj");
        putRoutedExpertWeightAny(out, hfWeights, blk + "ffn_down_exps.weight", targetDtype,
                releaseConsumedWeights, hfLayer + "mlp.experts.down_proj", hfLayer + "mlp.switch_mlp.down_proj.weight");
        if (!out.containsKey(blk + "ffn_down_exps.weight")) {
            stackPerExpertDenseWeights(out, hfWeights, hfLayer + "mlp.experts.", blk,
                    targetDtype, releaseConsumedWeights);
        }
        putLinearAny(out, hfWeights, blk + "ffn_gate_shexp.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "mlp.shared_expert.gate_proj");
        putLinearAny(out, hfWeights, blk + "ffn_up_shexp.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "mlp.shared_expert.up_proj");
        putLinearAny(out, hfWeights, blk + "ffn_down_shexp.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "mlp.shared_expert.down_proj");
        putLinearAny(out, hfWeights, blk + "ffn_gate_inp_shexp.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights, hfLayer + "mlp.shared_expert_gate");
    }

    private static void putRoutedExpertWeightAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                                 String canonicalKey, DataType targetDtype,
                                                 boolean releaseConsumedWeights, String... hfKeys) {
        for (String key : hfKeys) {
            INDArray arr = hfWeights.get(key);
            if (arr != null) {
                INDArray converted = convertDenseWeight(arr, targetDtype);
                if (releaseConsumedWeights && converted != arr) {
                    closeRemoved(hfWeights, key);
                }
                out.put(canonicalKey, converted);
                return;
            }
        }
    }

    private static void stackPerExpertDenseWeights(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                                   String expertsPrefix, String blk,
                                                   DataType targetDtype, boolean releaseConsumedWeights) {
        int numExperts = 0;
        while (hfWeights.containsKey(expertsPrefix + numExperts + ".gate_proj.weight")) {
            numExperts++;
        }
        if (numExperts == 0) {
            return;
        }
        INDArray g0 = hfWeights.get(expertsPrefix + "0.gate_proj.weight");
        INDArray u0 = hfWeights.get(expertsPrefix + "0.up_proj.weight");
        INDArray d0 = hfWeights.get(expertsPrefix + "0.down_proj.weight");
        if (g0 == null || u0 == null || d0 == null) {
            return;
        }
        INDArray[] gates = new INDArray[numExperts];
        INDArray[] ups = new INDArray[numExperts];
        INDArray[] downs = new INDArray[numExperts];
        for (int e = 0; e < numExperts; e++) {
            String ep = expertsPrefix + e + ".";
            INDArray gw = hfWeights.get(ep + "gate_proj.weight");
            INDArray uw = hfWeights.get(ep + "up_proj.weight");
            INDArray dw = hfWeights.get(ep + "down_proj.weight");
            if (gw == null || uw == null || dw == null) {
                return;
            }
            gates[e] = convertDenseWeight(gw, targetDtype);
            ups[e] = convertDenseWeight(uw, targetDtype);
            downs[e] = convertDenseWeight(dw, targetDtype);
        }
        out.put(blk + "ffn_gate_exps.weight", Nd4j.stack(0, gates));
        out.put(blk + "ffn_up_exps.weight", Nd4j.stack(0, ups));
        out.put(blk + "ffn_down_exps.weight", Nd4j.stack(0, downs));
        if (releaseConsumedWeights) {
            for (int e = 0; e < numExperts; e++) {
                String ep = expertsPrefix + e + ".";
                closeRemoved(hfWeights, ep + "gate_proj.weight");
                closeRemoved(hfWeights, ep + "up_proj.weight");
                closeRemoved(hfWeights, ep + "down_proj.weight");
            }
        }
    }

    /**
     * Map a linear projection from HuggingFace/ModelOpt/compressed-tensors/MLX tensor keys into
     * canonical {@link QuantizedLinear} weight + companion entries.
     */
    private static void putLinearAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                     String canonicalKey, long[] fp8BlockSize, DataType targetDtype,
                                     Map<String, Object> quantCfg, boolean releaseConsumedWeights,
                                     String... hfBases) {
        for (String base : hfBases) {
            // 1. compressed-tensors NVFP4: weight_packed (U8) + weight_scale (F8_E4M3) + weight_global_scale (F32 divisor 1/scale)
            INDArray packed = hfWeights.get(base + ".weight_packed");
            if (packed != null) {
                INDArray blockScale = hfWeights.get(base + ".weight_scale");
                INDArray globalScaleDivisor = hfWeights.get(base + ".weight_global_scale");
                if (blockScale != null && globalScaleDivisor != null) {
                    float rawDivisor = globalScaleDivisor.getFloat(0);
                    if (!Float.isFinite(rawDivisor) || rawDivisor <= 0.0f) {
                        throw new IllegalArgumentException(
                                "Invalid compressed-tensors weight_global_scale for " + base + ": " + rawDivisor);
                    }
                    // compressed-tensors stores weight_global_scale as a divisor (1 / scale);
                    // ModelOptNvfp4Linear expects a multiplicative scalar globalScale.
                    INDArray globalScaleMul = Nd4j.scalar(DataType.FLOAT, 1.0f / rawDivisor);
                    out.put(canonicalKey, packed);
                    out.put(canonicalKey + QuantizedLinear.MODELOPT_BLOCK_SCALE, blockScale);
                    out.put(canonicalKey + QuantizedLinear.MODELOPT_GLOBAL_SCALE, globalScaleMul);
                    if (releaseConsumedWeights) {
                        closeRemoved(hfWeights, base + ".weight_global_scale");
                    }
                    return;
                }
            }

            INDArray weight = hfWeights.get(base + ".weight");
            if (weight == null) {
                continue;
            }

            // 2. NVIDIA ModelOpt NVFP4: weight (U8) + weight_scale (F8_E4M3) + weight_scale_2 (F32 multiplier)
            INDArray modelOptGlobal = hfWeights.get(base + ".weight_scale_2");
            INDArray weightScale = hfWeights.get(base + ".weight_scale");
            if (weight.dataType() == DataType.UBYTE && weightScale != null && modelOptGlobal != null) {
                INDArray scalarGlobal = toPositiveScalarFloat(modelOptGlobal, base + ".weight_scale_2",
                        releaseConsumedWeights ? hfWeights : null);
                out.put(canonicalKey, weight);
                out.put(canonicalKey + QuantizedLinear.MODELOPT_BLOCK_SCALE, weightScale);
                out.put(canonicalKey + QuantizedLinear.MODELOPT_GLOBAL_SCALE, scalarGlobal);
                return;
            }

            // 3. MLX affine: weight (UINT32) + scales + biases
            if (weight.dataType() == DataType.UINT32) {
                INDArray mlxScales = hfWeights.get(base + ".scales");
                INDArray mlxBiases = hfWeights.get(base + ".biases");
                if (mlxScales != null && mlxBiases != null) {
                    out.put(canonicalKey, weight);
                    out.put(canonicalKey + QuantizedLinear.MLX_AFFINE_SCALES, mlxScales);
                    out.put(canonicalKey + QuantizedLinear.MLX_AFFINE_BIASES, mlxBiases);
                    out.put(canonicalKey + QuantizedLinear.MLX_AFFINE_META,
                            buildMlxMeta(weight, mlxScales, base, quantCfg));
                    return;
                }
            }

            // 4. FP8 linear projections
            if (weight.dataType() == DataType.FLOAT8) {
                INDArray inputScale = hfWeights.get(base + ".input_scale");
                if (weightScale != null && inputScale != null && weightScale.length() == 1 && inputScale.length() == 1) {
                    // 4a. NVIDIA ModelOpt static FP8 (per-tensor weight_scale + static input_scale)
                    out.put(canonicalKey, weight);
                    out.put(canonicalKey + QuantizedLinear.MODELOPT_FP8_SCALE,
                            toPositiveScalarFloat(weightScale, base + ".weight_scale",
                                    releaseConsumedWeights ? hfWeights : null));
                    out.put(canonicalKey + QuantizedLinear.MODELOPT_INPUT_SCALE,
                            toPositiveScalarFloat(inputScale, base + ".input_scale",
                                    releaseConsumedWeights ? hfWeights : null));
                    return;
                }
                INDArray scaleInv = hfWeights.get(base + ".weight_scale_inv");
                if (scaleInv != null) {
                    // 4b. Fine-grained block-wise FP8 (weight_scale_inv)
                    out.put(canonicalKey, weight);
                    out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SCALE, scaleInv);
                    out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SIZE, Nd4j.createFromArray(fp8BlockSize));
                    return;
                }
                if (weightScale != null && weight.rank() == 2) {
                    // 4c. compressed-tensors per-channel [N, 1]/[N] or per-tensor scalar FP8 (dynamic activations)
                    long n = weight.size(0);
                    long k = weight.size(1);
                    INDArray scale2d;
                    long[] blkSize;
                    if (weightScale.length() == 1) {
                        scale2d = weightScale.castTo(DataType.FLOAT).reshape(1, 1).dup('c');
                        blkSize = new long[]{n, k};
                    } else if (weightScale.rank() == 1 && weightScale.size(0) == n) {
                        scale2d = weightScale.reshape(n, 1).dup('c');
                        blkSize = new long[]{1L, k};
                    } else if (weightScale.rank() == 2 && weightScale.size(0) == n && weightScale.size(1) == 1) {
                        scale2d = weightScale;
                        blkSize = new long[]{1L, k};
                    } else {
                        // General block FP8 scale stored under weight_scale
                        scale2d = weightScale;
                        blkSize = fp8BlockSize;
                    }
                    out.put(canonicalKey, weight);
                    out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SCALE, scale2d);
                    out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SIZE, Nd4j.createFromArray(blkSize));
                    if (releaseConsumedWeights && scale2d != weightScale) {
                        closeRemoved(hfWeights, base + ".weight_scale");
                    }
                    return;
                }
            }

            // 5. Standard dense projection
            INDArray converted = convertDenseWeight(weight, targetDtype);
            if (releaseConsumedWeights && converted != weight) {
                closeRemoved(hfWeights, base + ".weight");
            }
            out.put(canonicalKey, converted);
            return;
        }
    }

    private static INDArray toPositiveScalarFloat(INDArray raw, String key, Map<String, INDArray> releaseMap) {
        float val = raw.getFloat(0);
        if (!Float.isFinite(val) || val <= 0.0f) {
            throw new IllegalArgumentException("Invalid positive scalar scale for " + key + ": " + val);
        }
        if (raw.dataType() == DataType.FLOAT && raw.rank() == 0) {
            return raw;
        }
        INDArray scalar = Nd4j.scalar(DataType.FLOAT, val);
        if (releaseMap != null) {
            closeRemoved(releaseMap, key);
        }
        return scalar;
    }

    private static INDArray dequantizeOrConvertEmbed(Map<String, INDArray> hfWeights, String weightKey,
                                                     Map<String, Object> quantCfg, DataType targetDtype,
                                                     boolean releaseConsumedWeights) {
        INDArray arr = hfWeights.get(weightKey);
        if (arr == null) {
            return null;
        }
        if (arr.dataType() == DataType.UINT32 && weightKey.endsWith(".weight")) {
            String base = weightKey.substring(0, weightKey.length() - ".weight".length());
            INDArray scales = hfWeights.get(base + ".scales");
            INDArray biases = hfWeights.get(base + ".biases");
            if (scales != null && biases != null) {
                int groupSize = resolveMlxGroupSize(quantCfg, base);
                DataType outType = targetDtype != null
                        ? targetDtype
                        : (scales.dataType().isFPType() ? scales.dataType() : DataType.BFLOAT16);
                INDArray deq = Qwen4SafeTensorsBuilder.dequantizeMlxAffine2d(arr, scales, biases, groupSize, outType);
                if (releaseConsumedWeights) {
                    closeRemoved(hfWeights, weightKey);
                    closeRemoved(hfWeights, base + ".scales");
                    closeRemoved(hfWeights, base + ".biases");
                }
                return deq;
            }
        }
        INDArray converted = convertDenseWeight(arr, targetDtype);
        if (releaseConsumedWeights && converted != arr) {
            closeRemoved(hfWeights, weightKey);
        }
        return converted;
    }

    private static INDArray buildMlxMeta(INDArray packedW, INDArray scales, String tensorBase,
                                         Map<String, Object> quantCfg) {
        int groupSize = resolveMlxGroupSize(quantCfg, tensorBase);
        long packedK = packedW.size(packedW.rank() - 1);
        long numGroups = scales.size(scales.rank() - 1);
        long logicalK = numGroups * groupSize;
        int bits = (int) ((packedK * 32L) / logicalK);
        return Nd4j.createFromArray(new long[]{groupSize, bits, logicalK});
    }

    private static int resolveMlxGroupSize(Map<String, Object> quantCfg, String tensorBase) {
        if (quantCfg != null && !quantCfg.isEmpty()) {
            Map<String, Object> perTensor = asMap(quantCfg.get(tensorBase));
            if (perTensor != null) {
                int gs = getInt(perTensor, "group_size", -1);
                if (gs > 0) {
                    return gs;
                }
            }
            int def = getInt(quantCfg, "group_size", -1);
            if (def > 0) {
                return def;
            }
        }
        return 64;
    }

    private static void closeRemoved(Map<String, INDArray> map, String key) {
        INDArray removed = map.remove(key);
        if (removed != null && !removed.wasClosed()) {
            removed.close();
        }
    }

    private static INDArray convertDenseWeight(INDArray arr, DataType targetDtype) {
        if (arr == null || targetDtype == null) {
            return arr;
        }
        DataType src = arr.dataType();
        if (src == targetDtype || !src.isFPType()
                || src == DataType.FLOAT8 || src == DataType.FLOAT8_E5M2) {
            return arr;
        }
        return arr.castTo(targetDtype);
    }

    private static void putRmsNormPlusOneAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                             String canonicalKey, String... hfKeys) {
        for (String hfKey : hfKeys) {
            INDArray arr = hfWeights.get(hfKey);
            if (arr != null) {
                INDArray f = arr.dataType() == DataType.FLOAT ? arr.dup() : arr.castTo(DataType.FLOAT);
                out.put(canonicalKey, f.addi(1.0f));
                return;
            }
        }
    }

    private static void putConv1dWeightAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                           String canonicalKey, DataType targetDtype, String... hfKeys) {
        for (String hfKey : hfKeys) {
            INDArray arr = hfWeights.get(hfKey);
            if (arr != null) {
                INDArray shaped = (arr.rank() == 3 && arr.size(1) == 1)
                        ? arr.reshape(arr.size(0), arr.size(2)).dup()
                        : arr;
                INDArray converted = convertDenseWeight(shaped, targetDtype);
                if (shaped != arr && converted != shaped && !shaped.wasClosed()) {
                    shaped.close();
                }
                out.put(canonicalKey, converted);
                return;
            }
        }
    }

    private static String detectLanguageModelPrefix(Map<String, INDArray> hfWeights) {
        for (String key : hfWeights.keySet()) {
            if (key.startsWith("model.language_model.")) {
                return "model.language_model.";
            }
            if (key.startsWith("language_model.model.")) {
                return "language_model.model.";
            }
            if (key.startsWith("llm.model.")) {
                return "llm.model.";
            }
        }
        return "model.";
    }

    private static boolean hasAnyKeyWithPrefix(Map<String, INDArray> map, String prefix) {
        for (String key : map.keySet()) {
            if (key.startsWith(prefix)) {
                return true;
            }
        }
        return false;
    }

    private static DataType resolveTargetDataType(PipelineLoader.LoadConfig loadConfig,
                                                  Map<String, Object> rootConfig,
                                                  Map<String, Object> textConfig) {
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
        String nativeDtype = getString(textConfig, "dtype",
                getString(textConfig, "torch_dtype",
                        getString(rootConfig, "dtype", getString(rootConfig, "torch_dtype", "bfloat16"))));
        String lower = nativeDtype.toLowerCase(Locale.ROOT);
        if (lower.contains("bfloat16") || "bf16".equals(lower)) {
            return DataType.BFLOAT16;
        }
        if (lower.contains("float32") || "fp32".equals(lower)) {
            return DataType.FLOAT;
        }
        return DataType.HALF;
    }

    private static long[] parseFp8BlockSize(Map<String, Object> rootCfg, Map<String, Object> textCfg) {
        Map<String, Object> qCfg = asMap(rootCfg.get("quantization_config"));
        if (qCfg == null && textCfg != null) {
            qCfg = asMap(textCfg.get("quantization_config"));
        }
        if (qCfg != null) {
            List<Integer> bs = getIntList(qCfg, "weight_block_size");
            if (bs.size() >= 2 && bs.get(0) > 0 && bs.get(1) > 0) {
                return new long[]{bs.get(0), bs.get(1)};
            }
        }
        return new long[]{128L, 128L};
    }

    private static Map<String, Object> extractMlxQuantConfig(Map<String, Object> rootCfg, Map<String, Object> textCfg) {
        Map<String, Object> q = asMap(rootCfg != null ? rootCfg.get("quantization") : null);
        if (q == null && textCfg != null) {
            q = asMap(textCfg.get("quantization"));
        }
        return q != null ? q : Map.of();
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
    private static Map<String, Object> asMap(Object obj) {
        return obj instanceof Map ? (Map<String, Object>) obj : null;
    }

    private static int getInt(Map<String, Object> cfg, String key, int def) {
        Object v = cfg.get(key);
        return v instanceof Number ? ((Number) v).intValue() : def;
    }

    private static float getFloat(Map<String, Object> cfg, String key, float def) {
        Object v = cfg.get(key);
        return v instanceof Number ? ((Number) v).floatValue() : def;
    }

    private static String getString(Map<String, Object> cfg, String key, String def) {
        Object v = cfg.get(key);
        return v != null ? v.toString() : def;
    }

    private static List<String> getStringList(Map<String, Object> cfg, String key) {
        Object v = cfg.get(key);
        if (!(v instanceof List)) {
            return Collections.emptyList();
        }
        List<String> res = new ArrayList<>();
        for (Object item : (List<?>) v) {
            if (item != null) {
                res.add(item.toString());
            }
        }
        return res;
    }

    private static List<Integer> getIntList(Map<String, Object> cfg, String key) {
        Object v = cfg.get(key);
        if (!(v instanceof List)) {
            return Collections.emptyList();
        }
        List<Integer> res = new ArrayList<>();
        for (Object item : (List<?>) v) {
            if (item instanceof Number) {
                res.add(((Number) item).intValue());
            }
        }
        return res;
    }

    @Override
    public Map<String, String> getWeightNameMappings() {
        Map<String, String> m = new LinkedHashMap<>();
        m.put("model.language_model.embed_tokens.weight", "token_embd.weight");
        m.put("lm_head.weight", "output.weight");
        m.put("model.language_model.norm.weight", "output_norm.weight");
        m.put("model.language_model.layers.{layer}.input_layernorm.weight", "blk.{layer}.attn_norm.weight");
        m.put("model.language_model.layers.{layer}.post_attention_layernorm.weight", "blk.{layer}.post_attention_norm.weight");
        m.put("model.language_model.layers.{layer}.linear_attn.in_proj_qkv.weight", "blk.{layer}.attn_qkv.weight");
        m.put("model.language_model.layers.{layer}.linear_attn.in_proj_z.weight", "blk.{layer}.attn_gate.weight");
        m.put("model.language_model.layers.{layer}.linear_attn.in_proj_a.weight", "blk.{layer}.ssm_alpha.weight");
        m.put("model.language_model.layers.{layer}.linear_attn.in_proj_b.weight", "blk.{layer}.ssm_beta.weight");
        m.put("model.language_model.layers.{layer}.linear_attn.out_proj.weight", "blk.{layer}.ssm_out.weight");
        m.put("model.language_model.layers.{layer}.linear_attn.conv1d.weight", "blk.{layer}.ssm_conv1d.weight");
        m.put("model.language_model.layers.{layer}.linear_attn.A_log", "blk.{layer}.ssm_a");
        m.put("model.language_model.layers.{layer}.linear_attn.dt_bias", "blk.{layer}.ssm_dt.bias");
        m.put("model.language_model.layers.{layer}.linear_attn.norm.weight", "blk.{layer}.ssm_norm.weight");
        m.put("model.language_model.layers.{layer}.self_attn.q_proj.weight", "blk.{layer}.attn_q.weight");
        m.put("model.language_model.layers.{layer}.self_attn.k_proj.weight", "blk.{layer}.attn_k.weight");
        m.put("model.language_model.layers.{layer}.self_attn.v_proj.weight", "blk.{layer}.attn_v.weight");
        m.put("model.language_model.layers.{layer}.self_attn.o_proj.weight", "blk.{layer}.attn_output.weight");
        m.put("model.language_model.layers.{layer}.self_attn.q_norm.weight", "blk.{layer}.attn_q_norm.weight");
        m.put("model.language_model.layers.{layer}.self_attn.k_norm.weight", "blk.{layer}.attn_k_norm.weight");
        m.put("model.language_model.layers.{layer}.mlp.gate_proj.weight", "blk.{layer}.ffn_gate.weight");
        m.put("model.language_model.layers.{layer}.mlp.up_proj.weight", "blk.{layer}.ffn_up.weight");
        m.put("model.language_model.layers.{layer}.mlp.down_proj.weight", "blk.{layer}.ffn_down.weight");
        return m;
    }
}
