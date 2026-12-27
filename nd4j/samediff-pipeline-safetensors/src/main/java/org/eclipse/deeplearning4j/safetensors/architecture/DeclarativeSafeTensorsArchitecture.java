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
import org.nd4j.ggml.architecture.ArchitectureRegistry;
import org.nd4j.ggml.architecture.ModelArchitecture;
import org.nd4j.ggml.architecture.MtpSpec;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Zero-code {@link SafeTensorsArchitecture} driven by a {@link SafeTensorsMappingSpec}.
 *
 * <p>Translates HuggingFace {@code config.json} and SafeTensors weights (including optional
 * NextN/MTP layers, MLA projections, GDN recurrent layers, and routed MoE experts) into canonical
 * GGUF tensors + {@link GGMLMetadata}, then delegates graph construction to the target
 * {@link ModelArchitecture} looked up in {@link ArchitectureRegistry}.</p>
 */
@Slf4j
public class DeclarativeSafeTensorsArchitecture implements SafeTensorsArchitecture {

    private final SafeTensorsMappingSpec spec;
    private final Set<String> supportedNormalized;

    public DeclarativeSafeTensorsArchitecture(SafeTensorsMappingSpec spec) {
        this.spec = Objects.requireNonNull(spec, "SafeTensorsMappingSpec must not be null");
        Set<String> set = new HashSet<>();
        set.add(spec.getName().toLowerCase(Locale.ROOT));
        for (String arch : spec.getSupportedArchitectures()) {
            if (arch != null && !arch.isBlank()) {
                set.add(arch.toLowerCase(Locale.ROOT));
            }
        }
        this.supportedNormalized = Collections.unmodifiableSet(set);
    }

    public SafeTensorsMappingSpec getSpec() {
        return spec;
    }

    @Override
    public String getName() {
        return spec.getName();
    }

    @Override
    public Set<String> getSupportedArchitectures() {
        return supportedNormalized;
    }

    @Override
    public boolean canHandle(Map<String, Object> config) {
        if (config == null || config.isEmpty()) {
            return false;
        }
        if (matchesConfig(config)) {
            return true;
        }
        Map<String, Object> textCfg = SafeTensorsMtpWeightMapper.extractTextConfig(config);
        return textCfg != config && matchesConfig(textCfg);
    }

    private boolean matchesConfig(Map<String, Object> cfg) {
        Object archObj = cfg.get("architectures");
        if (archObj instanceof List) {
            for (Object item : (List<?>) archObj) {
                if (item != null && supportedNormalized.contains(item.toString().toLowerCase(Locale.ROOT))) {
                    return true;
                }
            }
        }
        Object modelType = cfg.get("model_type");
        return modelType != null && supportedNormalized.contains(modelType.toString().toLowerCase(Locale.ROOT));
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
        Map<String, Object> textCfg = SafeTensorsMtpWeightMapper.extractTextConfig(config);
        DataType targetDtype = SafeTensorsMtpWeightMapper.resolveTargetDataType(loadConfig, config, textCfg);
        ConversionOptions options = ConversionOptions.forInference();
        options.setTargetDataType(targetDtype);
        options.setReleaseConsumedWeights(releaseConsumedWeights);
        return buildGraph(weights, config, options);
    }

    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               ConversionOptions options) {
        ConversionOptions effectiveOptions = options != null ? options : ConversionOptions.forInference();
        DataType targetDtype = effectiveOptions.getTargetDataType();
        Map<String, Object> textCfg = SafeTensorsMtpWeightMapper.extractTextConfig(config);
        long[] fp8BlockSize = SafeTensorsMtpWeightMapper.parseFp8BlockSize(config, textCfg);
        Map<String, Object> mlxQuantCfg = SafeTensorsMtpWeightMapper.extractMlxQuantConfig(config, textCfg);

        int numTrunkLayers = SafeTensorsMtpWeightMapper.getInt(textCfg, "num_hidden_layers", 32);
        int numExperts = SafeTensorsMtpWeightMapper.getInt(textCfg, "num_experts",
                SafeTensorsMtpWeightMapper.getInt(textCfg, "n_routed_experts", 0));
        boolean mtpEnabled = spec.getMtp() == null || spec.getMtp().isEnabled();
        int declaredMtp = mtpEnabled ? SafeTensorsMtpWeightMapper.extractNumMtpLayers(config, textCfg) : 0;

        Map<String, INDArray> canonical = translateWeights(
                weights, numTrunkLayers, declaredMtp, numExperts,
                fp8BlockSize, targetDtype, mlxQuantCfg, effectiveOptions.isReleaseConsumedWeights());

        int effectiveMtp = declaredMtp;
        if (effectiveMtp > 0 && !SafeTensorsMtpWeightMapper.hasNextnProjection(canonical, numTrunkLayers)) {
            log.warn("SafeTensors spec '{}' declared {} MTP layer(s) but blk.{}.nextn projection was not found; "
                    + "building trunk-only graph", spec.getName(), effectiveMtp, numTrunkLayers);
            effectiveMtp = 0;
        }

        MtpSpec baseMtpSpec = spec.getMtp() != null ? spec.getMtp().toMtpSpec() : MtpSpec.standard();
        MtpSpec resolvedMtpSpec = SafeTensorsMtpWeightMapper.extractMtpSpec(config, textCfg, baseMtpSpec);

        GGMLMetadata metadata = buildMetadata(config, textCfg, numTrunkLayers, effectiveMtp, resolvedMtpSpec);
        ModelArchitecture targetArch = ArchitectureRegistry.getArchitecture(spec.getTargetGgmlArchitecture());
        if (targetArch == null) {
            throw new IllegalStateException("DeclarativeSafeTensorsArchitecture '" + spec.getName()
                    + "' targets unregistered GGML architecture: " + spec.getTargetGgmlArchitecture());
        }
        return targetArch.buildGraph(metadata, canonical, effectiveOptions);
    }

    protected Map<String, INDArray> translateWeights(Map<String, INDArray> hfWeights,
                                                     int numTrunkLayers,
                                                     int numMtpLayers,
                                                     int numExperts,
                                                     long[] fp8BlockSize,
                                                     DataType targetDtype,
                                                     Map<String, Object> mlxQuantCfg,
                                                     boolean releaseConsumedWeights) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        String lmPrefix = SafeTensorsMtpWeightMapper.detectLanguageModelPrefix(hfWeights);
        boolean plusOne = spec.isRmsNormPlusOne();

        String embKey = lmPrefix + "embed_tokens.weight";
        if (hfWeights.containsKey(embKey)) {
            out.put("token_embd.weight", SafeTensorsMtpWeightMapper.dequantizeOrConvertEmbed(
                    hfWeights, embKey, mlxQuantCfg, targetDtype, releaseConsumedWeights));
        }
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, "output.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights,
                "lm_head", "language_model.lm_head", lmPrefix + "lm_head");
        SafeTensorsMtpWeightMapper.putRmsNormAny(out, hfWeights, "output_norm.weight", plusOne,
                lmPrefix + "norm.weight");

        for (int i = 0; i < numTrunkLayers; i++) {
            translateStandardLayer(out, hfWeights, lmPrefix + "layers." + i + ".", "blk." + i + ".",
                    numExperts, plusOne, fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights);
        }

        for (int m = 0; m < numMtpLayers; m++) {
            int layerIdx = numTrunkLayers + m;
            String mtpLayerPrefix = SafeTensorsMtpWeightMapper.resolveMtpLayerPrefix(
                    hfWeights, lmPrefix, numTrunkLayers, m);
            translateStandardLayer(out, hfWeights, mtpLayerPrefix, "blk." + layerIdx + ".",
                    numExperts, plusOne, fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights);
            SafeTensorsMtpWeightMapper.translateNextnGlueWeights(
                    out, hfWeights, lmPrefix, numTrunkLayers, m, plusOne,
                    fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights);
        }

        applyCustomWeightRules(out, hfWeights, fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights);
        return out;
    }

    public static void translateStandardLayer(Map<String, INDArray> out,
                                              Map<String, INDArray> hfWeights,
                                              String hfLayer,
                                              String blk,
                                              int numExperts,
                                              boolean rmsNormPlusOne,
                                              long[] fp8BlockSize,
                                              DataType targetDtype,
                                              Map<String, Object> mlxQuantCfg,
                                              boolean releaseConsumedWeights) {
        SafeTensorsMtpWeightMapper.putRmsNormAny(out, hfWeights, blk + "attn_norm.weight", rmsNormPlusOne,
                hfLayer + "input_layernorm.weight");
        SafeTensorsMtpWeightMapper.putRmsNormAny(out, hfWeights, blk + "post_attention_norm.weight", rmsNormPlusOne,
                hfLayer + "post_attention_layernorm.weight");
        SafeTensorsMtpWeightMapper.putRmsNormAny(out, hfWeights, blk + "ffn_norm.weight", rmsNormPlusOne,
                hfLayer + "post_attention_layernorm.weight");

        // Standard GQA / MHA attention
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "attn_q.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "self_attn.q_proj");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "attn_k.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "self_attn.k_proj");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "attn_v.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "self_attn.v_proj");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "attn_qkv.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "self_attn.qkv_proj");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "attn_output.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "self_attn.o_proj");

        SafeTensorsMtpWeightMapper.putBiasAny(out, hfWeights, blk + "attn_q.bias", targetDtype,
                hfLayer + "self_attn.q_proj.bias");
        SafeTensorsMtpWeightMapper.putBiasAny(out, hfWeights, blk + "attn_k.bias", targetDtype,
                hfLayer + "self_attn.k_proj.bias");
        SafeTensorsMtpWeightMapper.putBiasAny(out, hfWeights, blk + "attn_v.bias", targetDtype,
                hfLayer + "self_attn.v_proj.bias");
        SafeTensorsMtpWeightMapper.putBiasAny(out, hfWeights, blk + "attn_qkv.bias", targetDtype,
                hfLayer + "self_attn.qkv_proj.bias");
        SafeTensorsMtpWeightMapper.putBiasAny(out, hfWeights, blk + "attn_output.bias", targetDtype,
                hfLayer + "self_attn.o_proj.bias");

        SafeTensorsMtpWeightMapper.putRmsNormAny(out, hfWeights, blk + "attn_q_norm.weight", rmsNormPlusOne,
                hfLayer + "self_attn.q_norm.weight");
        SafeTensorsMtpWeightMapper.putRmsNormAny(out, hfWeights, blk + "attn_k_norm.weight", rmsNormPlusOne,
                hfLayer + "self_attn.k_norm.weight");

        // Multi-head Latent Attention (DeepSeek-V2/V3)
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "attn_q_a.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "self_attn.q_a_proj");
        SafeTensorsMtpWeightMapper.putRmsNormAny(out, hfWeights, blk + "attn_q_a_norm.weight", false,
                hfLayer + "self_attn.q_a_layernorm.weight");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "attn_q_b.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "self_attn.q_b_proj");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "attn_kv_a_mqa.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights,
                hfLayer + "self_attn.kv_a_proj_with_mqa");
        SafeTensorsMtpWeightMapper.putRmsNormAny(out, hfWeights, blk + "attn_kv_a_norm.weight", false,
                hfLayer + "self_attn.kv_a_layernorm.weight");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "attn_kv_b.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "self_attn.kv_b_proj");

        // Linear attention / GDN (Qwen3-Next / Qwen3.5)
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "attn_qkv.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights,
                hfLayer + "linear_attn.in_proj_qkv", hfLayer + "linear_attn.in_proj_qkvz");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "attn_gate.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "linear_attn.in_proj_z");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "ssm_beta.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "linear_attn.in_proj_b");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "ssm_alpha.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "linear_attn.in_proj_a");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "ssm_ba.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "linear_attn.in_proj_ba");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "ssm_out.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "linear_attn.out_proj");
        SafeTensorsMtpWeightMapper.putConv1dWeightAny(out, hfWeights, blk + "ssm_conv1d.weight", targetDtype,
                hfLayer + "linear_attn.conv1d.weight");
        if (hfWeights.containsKey(hfLayer + "linear_attn.A_log")) {
            INDArray rawALog = hfWeights.get(hfLayer + "linear_attn.A_log");
            INDArray aLog = rawALog.dataType() == DataType.FLOAT ? rawALog.dup() : rawALog.castTo(DataType.FLOAT);
            out.put(blk + "ssm_a", Transforms.exp(aLog, true).negi());
        }
        SafeTensorsMtpWeightMapper.putBiasAny(out, hfWeights, blk + "ssm_dt.bias", DataType.FLOAT,
                hfLayer + "linear_attn.dt_bias");
        SafeTensorsMtpWeightMapper.putRmsNormAny(out, hfWeights, blk + "ssm_norm.weight", false,
                hfLayer + "linear_attn.norm.weight");

        // Dense FFN
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "ffn_gate.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "mlp.gate_proj");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "ffn_up.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "mlp.up_proj");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "ffn_down.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "mlp.down_proj");

        // MoE router + bias + shared experts + routed experts
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "ffn_gate_inp.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, hfLayer + "mlp.gate");
        SafeTensorsMtpWeightMapper.putBiasAny(out, hfWeights, blk + "exp_probs_b.bias", DataType.FLOAT,
                hfLayer + "mlp.gate.e_score_correction_bias");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "ffn_gate_shexp.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights,
                hfLayer + "mlp.shared_experts.gate_proj", hfLayer + "mlp.shared_expert.gate_proj");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "ffn_up_shexp.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights,
                hfLayer + "mlp.shared_experts.up_proj", hfLayer + "mlp.shared_expert.up_proj");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "ffn_down_shexp.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights,
                hfLayer + "mlp.shared_experts.down_proj", hfLayer + "mlp.shared_expert.down_proj");
        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, blk + "ffn_gate_inp_shexp.weight",
                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights,
                hfLayer + "mlp.shared_expert_gate");
        SafeTensorsMtpWeightMapper.translateRoutedExperts(
                out, hfWeights, hfLayer, blk, numExperts, targetDtype, releaseConsumedWeights);
    }

    private void applyCustomWeightRules(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                        long[] fp8BlockSize, DataType targetDtype,
                                        Map<String, Object> mlxQuantCfg, boolean releaseConsumedWeights) {
        if (spec.getWeightRules() == null || spec.getWeightRules().isEmpty()) {
            return;
        }
        List<String> keys = List.copyOf(hfWeights.keySet());
        for (SafeTensorsMappingSpec.WeightRule rule : spec.getWeightRules()) {
            if (rule == null || rule.getPattern() == null || rule.getReplacement() == null) {
                continue;
            }
            Pattern regex = Pattern.compile(rule.getPattern());
            SafeTensorsMappingSpec.WeightKind kind = rule.getKind() != null
                    ? rule.getKind() : SafeTensorsMappingSpec.WeightKind.RAW;
            for (String hfKey : keys) {
                String matchTarget = hfKey;
                if (kind == SafeTensorsMappingSpec.WeightKind.LINEAR && hfKey.endsWith(".weight")) {
                    matchTarget = hfKey.substring(0, hfKey.length() - ".weight".length());
                } else if (kind == SafeTensorsMappingSpec.WeightKind.LINEAR) {
                    continue;
                }
                Matcher matcher = regex.matcher(matchTarget);
                if (!matcher.matches()) {
                    continue;
                }
                String canonicalKey = matcher.replaceAll(rule.getReplacement());
                switch (kind) {
                    case LINEAR:
                        SafeTensorsMtpWeightMapper.putLinearAny(out, hfWeights, canonicalKey,
                                fp8BlockSize, targetDtype, mlxQuantCfg, releaseConsumedWeights, matchTarget);
                        break;
                    case NORM:
                        SafeTensorsMtpWeightMapper.putRmsNormAny(out, hfWeights, canonicalKey, false, hfKey);
                        break;
                    case NORM_PLUS_ONE:
                        SafeTensorsMtpWeightMapper.putRmsNormAny(out, hfWeights, canonicalKey, true, hfKey);
                        break;
                    case BIAS:
                        SafeTensorsMtpWeightMapper.putBiasAny(out, hfWeights, canonicalKey, targetDtype, hfKey);
                        break;
                    case EMBED:
                        out.put(canonicalKey, SafeTensorsMtpWeightMapper.dequantizeOrConvertEmbed(
                                hfWeights, hfKey, mlxQuantCfg, targetDtype, releaseConsumedWeights));
                        break;
                    case CONV1D:
                        SafeTensorsMtpWeightMapper.putConv1dWeightAny(out, hfWeights, canonicalKey, targetDtype, hfKey);
                        break;
                    case RAW:
                    default:
                        INDArray raw = hfWeights.get(hfKey);
                        if (raw != null) {
                            out.put(canonicalKey, SafeTensorsMtpWeightMapper.convertDenseWeight(raw, targetDtype));
                        }
                        break;
                }
            }
        }
    }

    protected GGMLMetadata buildMetadata(Map<String, Object> rootConfig, Map<String, Object> textCfg,
                                         int numTrunkLayers, int effectiveMtpLayers, MtpSpec mtpSpec) {
        String arch = spec.getTargetGgmlArchitecture().toLowerCase(Locale.ROOT);
        int hiddenSize = SafeTensorsMtpWeightMapper.getInt(textCfg, "hidden_size", 4096);
        int numHeads = SafeTensorsMtpWeightMapper.getInt(textCfg, "num_attention_heads", 32);
        int numKvHeads = SafeTensorsMtpWeightMapper.getInt(textCfg, "num_key_value_heads", numHeads);
        int headDim = SafeTensorsMtpWeightMapper.getInt(textCfg, "head_dim", hiddenSize / Math.max(1, numHeads));
        int intermediateSize = SafeTensorsMtpWeightMapper.getInt(textCfg, "intermediate_size", 0);
        int moeInter = SafeTensorsMtpWeightMapper.getInt(textCfg, "moe_intermediate_size", intermediateSize);
        int vocabSize = SafeTensorsMtpWeightMapper.getInt(textCfg, "vocab_size", 32000);
        int contextLen = SafeTensorsMtpWeightMapper.getInt(textCfg, "max_position_embeddings", 32768);
        float rmsEps = SafeTensorsMtpWeightMapper.getFloat(textCfg, "rms_norm_eps", spec.getDefaultRmsNormEps());

        Map<String, Object> ropeParams = SafeTensorsMtpWeightMapper.asMap(textCfg.get("rope_parameters"));
        float ropeTheta = ropeParams != null
                ? SafeTensorsMtpWeightMapper.getFloat(ropeParams, "rope_theta",
                SafeTensorsMtpWeightMapper.getFloat(textCfg, "rope_theta", spec.getDefaultRopeTheta()))
                : SafeTensorsMtpWeightMapper.getFloat(textCfg, "rope_theta", spec.getDefaultRopeTheta());
        float partialRotary = ropeParams != null
                ? SafeTensorsMtpWeightMapper.getFloat(ropeParams, "partial_rotary_factor",
                SafeTensorsMtpWeightMapper.getFloat(textCfg, "partial_rotary_factor", 1.0f))
                : SafeTensorsMtpWeightMapper.getFloat(textCfg, "partial_rotary_factor", 1.0f);
        int qkRopeDim = SafeTensorsMtpWeightMapper.getInt(textCfg, "qk_rope_head_dim", 0);
        int ropeDimCount = qkRopeDim > 0 ? qkRopeDim : Math.round(headDim * partialRotary);

        int numExperts = SafeTensorsMtpWeightMapper.getInt(textCfg, "num_experts",
                SafeTensorsMtpWeightMapper.getInt(textCfg, "n_routed_experts", 0));
        int numExpertsPerTok = SafeTensorsMtpWeightMapper.getInt(textCfg, "num_experts_per_tok", 0);
        int numSharedExperts = SafeTensorsMtpWeightMapper.getInt(textCfg, "n_shared_experts",
                SafeTensorsMtpWeightMapper.getInt(textCfg, "num_shared_experts", 0));
        int sharedInter = SafeTensorsMtpWeightMapper.getInt(textCfg, "shared_expert_intermediate_size", 0);
        int leadingDense = SafeTensorsMtpWeightMapper.getInt(textCfg, "first_k_dense_replace", 0);

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put("general.architecture", arch);
        raw.put(arch + ".rope.type", spec.getDefaultRopeType());
        if (effectiveMtpLayers > 0) {
            raw.put(arch + ".nextn_predict_layers", effectiveMtpLayers);
            if (mtpSpec != null) {
                raw.put(arch + ".mtp.hidden_states_first",
                        mtpSpec.getConcatOrder() == MtpSpec.ConcatOrder.HIDDEN_FIRST);
                raw.put(arch + ".mtp.mask_position_zero", mtpSpec.isMaskPositionZero());
                raw.put(arch + ".mtp.projection_mode", mtpSpec.getProjectionMode().name());
            }
        }
        if (moeInter > 0) {
            raw.put(arch + ".expert_feed_forward_length", moeInter);
        }
        if (numSharedExperts > 0) {
            raw.put(arch + ".expert_shared_count", numSharedExperts);
        }
        if (sharedInter > 0) {
            raw.put(arch + ".expert_shared_feed_forward_length", sharedInter);
        }
        if (leadingDense > 0) {
            raw.put(arch + ".leading_dense_block_count", leadingDense);
        }
        if (textCfg.containsKey("norm_topk_prob")) {
            raw.put(arch + ".expert_weights_norm",
                    SafeTensorsMtpWeightMapper.getBoolean(textCfg, "norm_topk_prob", false));
        }
        if (textCfg.containsKey("routed_scaling_factor")) {
            raw.put(arch + ".expert_weights_scale",
                    SafeTensorsMtpWeightMapper.getFloat(textCfg, "routed_scaling_factor", 1.0f));
        }
        String scoringFunc = SafeTensorsMtpWeightMapper.getString(textCfg, "scoring_func", null);
        if (scoringFunc != null) {
            if ("sigmoid".equalsIgnoreCase(scoringFunc)) {
                raw.put(arch + ".expert_gating_func", 2);
            } else if ("softmax".equalsIgnoreCase(scoringFunc)) {
                raw.put(arch + ".expert_gating_func", 1);
            }
        }
        Map<String, Object> ropeScaling = SafeTensorsMtpWeightMapper.asMap(textCfg.get("rope_scaling"));
        if (ropeScaling != null) {
            String rsType = SafeTensorsMtpWeightMapper.getString(ropeScaling, "type",
                    SafeTensorsMtpWeightMapper.getString(ropeScaling, "rope_type", null));
            if (rsType != null && !rsType.isBlank()) {
                raw.put(arch + ".rope.scaling.type", rsType);
            }
            if (ropeScaling.containsKey("factor")) {
                raw.put(arch + ".rope.scaling.factor",
                        SafeTensorsMtpWeightMapper.getFloat(ropeScaling, "factor", 1.0f));
            }
            if (ropeScaling.containsKey("original_max_position_embeddings")) {
                raw.put(arch + ".rope.scaling.original_context_length",
                        SafeTensorsMtpWeightMapper.getInt(ropeScaling, "original_max_position_embeddings", contextLen));
            }
            if (ropeScaling.containsKey("mscale_all_dim")) {
                float mscaleAllDim = SafeTensorsMtpWeightMapper.getFloat(ropeScaling, "mscale_all_dim", 0.0f);
                if (mscaleAllDim > 0.0f) {
                    raw.put(arch + ".rope.scaling.yarn_log_multiplier", 0.1f * mscaleAllDim);
                }
            }
        }
        int nGroup = SafeTensorsMtpWeightMapper.getInt(textCfg, "n_group", 0);
        int topkGroup = SafeTensorsMtpWeightMapper.getInt(textCfg, "topk_group", 0);
        if (nGroup > 0) {
            raw.put(arch + ".expert_group_count", nGroup);
        }
        if (topkGroup > 0) {
            raw.put(arch + ".expert_group_used_count", topkGroup);
        }
        int kvLoraRank = SafeTensorsMtpWeightMapper.getInt(textCfg, "kv_lora_rank", 0);
        int qLoraRank = SafeTensorsMtpWeightMapper.getInt(textCfg, "q_lora_rank", 0);
        int qkNopeDim = SafeTensorsMtpWeightMapper.getInt(textCfg, "qk_nope_head_dim", 0);
        int vHeadDim = SafeTensorsMtpWeightMapper.getInt(textCfg, "v_head_dim", 0);
        if (kvLoraRank > 0) {
            raw.put(arch + ".attention.kv_lora_rank", kvLoraRank);
        }
        if (qLoraRank > 0) {
            raw.put(arch + ".attention.q_lora_rank", qLoraRank);
        }
        if (qkNopeDim > 0 && qkRopeDim > 0) {
            raw.put(arch + ".attention.key_length_mla", qkNopeDim + qkRopeDim);
        }
        if (vHeadDim > 0) {
            raw.put(arch + ".attention.value_length_mla", vHeadDim);
        }
        int linearKeyHeads = SafeTensorsMtpWeightMapper.getInt(textCfg, "linear_num_key_heads", 0);
        int linearValHeads = SafeTensorsMtpWeightMapper.getInt(textCfg, "linear_num_value_heads", 0);
        if (linearKeyHeads > 0) {
            raw.put(arch + ".ssm.group_count", linearKeyHeads);
        }
        if (linearValHeads > 0) {
            raw.put(arch + ".ssm.time_step_rank", linearValHeads);
        }

        if (spec.getConfigOverrides() != null) {
            for (Map.Entry<String, Object> entry : spec.getConfigOverrides().entrySet()) {
                String k = entry.getKey();
                if (k == null || k.isBlank()) {
                    continue;
                }
                raw.put(k.contains(".") && k.startsWith(arch + ".") ? k : arch + "." + k, entry.getValue());
            }
        }

        List<String> layerTypes = SafeTensorsMtpWeightMapper.getStringList(textCfg, "layer_types");
        int fullAttnInterval = SafeTensorsMtpWeightMapper.getInt(textCfg, "full_attention_interval", 0);

        return GGMLMetadata.builder()
                .architecture(arch)
                .numLayers(numTrunkLayers + effectiveMtpLayers)
                .hiddenSize(hiddenSize)
                .intermediateSize(intermediateSize > 0 ? intermediateSize : moeInter)
                .numAttentionHeads(numHeads)
                .numKVHeads(kvLoraRank > 0 ? 1 : numKvHeads)
                .attentionKeyLength(qkNopeDim > 0 && qkRopeDim > 0 ? (qkNopeDim + qkRopeDim) : headDim)
                .attentionValueLength(vHeadDim > 0 ? vHeadDim : headDim)
                .vocabSize(vocabSize)
                .contextLength(contextLen)
                .layerNormEpsilon(rmsEps)
                .ropeFreqBase(ropeTheta)
                .ropeDimensionCount(ropeDimCount)
                .ropeType(spec.getDefaultRopeType())
                .expertCount(numExperts)
                .expertUsedCount(numExpertsPerTok)
                .expertFeedForwardLength(moeInter)
                .expertSharedFeedForwardLength(sharedInter)
                .ssmGroupCount(linearKeyHeads)
                .ssmTimeStepRank(linearValHeads)
                .layerTypes(layerTypes.isEmpty() ? Collections.emptyList() : layerTypes)
                .attentionRecurrentLayers(Collections.emptyList())
                .fullAttentionInterval(fullAttnInterval)
                .rawMetadata(raw)
                .build();
    }

    @Override
    public Map<String, String> getWeightNameMappings() {
        return Collections.emptyMap();
    }
}
