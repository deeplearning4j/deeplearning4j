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
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.QuantizedLinear;
import org.nd4j.ggml.architecture.Qwen4Architecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.Consumer;

/**
 * SafeTensors architecture builder for the Qwen4 model family ({@code qwen4}, {@code qwen4_moe},
 * {@code qwen4_exp}), covering both BF16/FP16/FP32 and fine-grained block-wise FP8
 * ({@code [128, 128]} {@code weight_scale_inv}) checkpoints as well as text-only and VLM
 * ({@code Qwen4*ForConditionalGeneration}) layouts.
 *
 * <p>Translates HuggingFace SafeTensors keys and {@code config.json} fields into canonical
 * {@link Qwen4Architecture} weights and {@link ArchitectureConfig}:</p>
 * <ul>
 *   <li>Folds HuggingFace {@code Qwen4ExpTextRMSNorm}'s {@code (1 + w)} parameterization into
 *       canonical RMSNorm weights (while preserving {@code linear_attn.norm.weight} directly).</li>
 *   <li>Converts {@code linear_attn.A_log} to canonical {@code ssm_a = -exp(A_log)} and squeezes
 *       depthwise Conv1d weights from {@code [D, 1, K]} to {@code [D, K]}.</li>
 *   <li>Splits fused {@code self_attn.indexer.index_qk_proj} (and its block FP8 scale if present)
 *       into {@code indexer.q_proj} and {@code indexer.k_proj}.</li>
 *   <li>Normalizes HuggingFace 1-indexed {@code ple_layer_ids} to 0-indexed trunk indices and
 *       assembles sharded {@code ngram_embedding_parts} when split across shards.</li>
 *   <li>Wires {@code *.weight_scale_inv} tensors via {@link QuantizedLinear#FP8_BLOCK_SCALE} and
 *       {@link QuantizedLinear#FP8_BLOCK_SIZE} so FP8 weights stay 1-byte {@link DataType#FLOAT8}
 *       on disk and dequantize cleanly across every backend.</li>
 * </ul>
 */
@Slf4j
public class Qwen4SafeTensorsBuilder implements SafeTensorsArchitecture {

    private static final Set<String> SUPPORTED = Set.of(
            "qwen4forcausallm",
            "qwen4forconditionalgeneration",
            "qwen4moeforcausallm",
            "qwen4moeforconditionalgeneration",
            "qwen4expforcausallm",
            "qwen4expforconditionalgeneration",
            "qwen4",
            "qwen4_moe",
            "qwen4_exp"
    );

    @Override
    public String getName() {
        return "qwen4";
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
                if (norm.startsWith("qwen4")) {
                    return true;
                }
            }
        }
        Object modelType = config.get("model_type");
        if (modelType != null) {
            String mt = modelType.toString().toLowerCase(Locale.ROOT);
            if (mt.startsWith("qwen4")) {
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
        // Vision encoder weights are not consumed by the text decoder graph; skipping them
        // avoids unnecessary disk I/O and RAM on multimodal checkpoints (e.g. Qwen3.8-Flash-Next).
        return !tensorName.startsWith("model.visual.") && !tensorName.startsWith("visual.");
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config) {
        return buildGraph(weights, config, (PipelineLoader.LoadConfig) null);
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               PipelineLoader.LoadConfig loadConfig) {
        Map<String, Object> textCfg = extractTextConfig(config);
        DataType targetDtype = resolveTargetDataType(loadConfig, config, textCfg);
        ConversionOptions options = ConversionOptions.forInference();
        options.setTargetDataType(targetDtype);
        return buildGraph(weights, config, options);
    }

    /**
     * Build an executable Qwen4 SameDiff graph with explicit {@link ConversionOptions}.
     */
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               ConversionOptions options) {
        Map<String, Object> textCfg = extractTextConfig(config);
        ArchitectureConfig archConfig = parseArchitectureConfig(config);
        long[] fp8BlockSize = parseFp8BlockSize(config, textCfg);
        ConversionOptions effectiveOptions = options != null ? options : ConversionOptions.forInference();
        DataType targetDtype = effectiveOptions.getTargetDataType();

        Map<String, INDArray> canonical = translateWeights(weights, archConfig, fp8BlockSize, targetDtype);
        if (archConfig.getNumMtpLayers() > 0) {
            String ehKey = "blk." + archConfig.getNumLayers() + ".nextn.eh_proj.weight";
            if (!canonical.containsKey(ehKey)) {
                log.warn("Qwen4 config declares {} MTP layer(s) but {} was not found in weights; "
                                + "building trunk-only graph without MTP branch",
                        archConfig.getNumMtpLayers(), ehKey);
                archConfig.setNumMtpLayers(0);
            }
        }
        Qwen4Architecture arch = new Qwen4Architecture();
        return arch.buildGraph(archConfig, canonical, effectiveOptions);
    }

    private static DataType resolveTargetDataType(PipelineLoader.LoadConfig loadConfig,
                                                  Map<String, Object> rootConfig,
                                                  Map<String, Object> textCfg) {
        DataType nativeDtype = detectNativeCheckpointDtype(rootConfig, textCfg);
        if (loadConfig == null) {
            return nativeDtype;
        }
        if (loadConfig.convertToFloat32()) {
            return DataType.FLOAT;
        }
        String requested = loadConfig.getDataType();
        if (requested == null || requested.isBlank() || "auto".equalsIgnoreCase(requested)) {
            return nativeDtype;
        }
        ND4JInferenceWeightDataType policy = ND4JInferenceWeightDataType.fromString(requested);
        switch (policy) {
            case FLOAT32:
                return DataType.FLOAT;
            case BFLOAT16:
                return DataType.BFLOAT16;
            case FLOAT16:
                return DataType.HALF;
            case FLOAT8_E4M3:
            case FLOAT8_E5M2:
                return nativeDtype;
            default:
                return nativeDtype;
        }
    }

    private static DataType detectNativeCheckpointDtype(Map<String, Object> rootConfig,
                                                        Map<String, Object> textCfg) {
        String raw = getString(textCfg, "dtype",
                getString(textCfg, "torch_dtype",
                        getString(rootConfig, "dtype",
                                getString(rootConfig, "torch_dtype", "float16"))));
        String norm = raw.toLowerCase(Locale.ROOT);
        if (norm.contains("bfloat16") || norm.equals("bf16")) {
            return DataType.BFLOAT16;
        }
        if (norm.contains("float32") || norm.equals("fp32") || norm.equals("f32")) {
            return DataType.FLOAT;
        }
        return DataType.HALF;
    }

    /**
     * Parse HuggingFace Qwen4 {@code config.json} (or nested {@code text_config}) into
     * {@link ArchitectureConfig}.
     */
    public static ArchitectureConfig parseArchitectureConfig(Map<String, Object> rawConfig) {
        Map<String, Object> cfg = extractTextConfig(rawConfig);

        int numLayers = getInt(cfg, "num_hidden_layers", 40);
        int hiddenSize = getInt(cfg, "hidden_size", 2048);
        int intermediateSize = getInt(cfg, "intermediate_size", 0);
        int numHeads = getInt(cfg, "num_attention_heads", 16);
        int numKvHeads = getInt(cfg, "num_key_value_heads", 2);
        int headDim = getInt(cfg, "head_dim", hiddenSize / Math.max(numHeads, 1));
        int vocabSize = getInt(cfg, "vocab_size", 248320);
        int maxPos = getInt(cfg, "max_position_embeddings", 262144);
        float rmsEps = getFloat(cfg, "rms_norm_eps", 1e-6f);

        // Rope parameters (nested rope_parameters or flat)
        Map<String, Object> ropeParams = asMap(cfg.get("rope_parameters"));
        float ropeTheta = ropeParams != null
                ? getFloat(ropeParams, "rope_theta", getFloat(cfg, "rope_theta", 10_000_000.0f))
                : getFloat(cfg, "rope_theta", 10_000_000.0f);
        float partialRotary = ropeParams != null
                ? getFloat(ropeParams, "partial_rotary_factor", getFloat(cfg, "partial_rotary_factor", 0.25f))
                : getFloat(cfg, "partial_rotary_factor", 0.25f);
        int ropeDimCount = Math.round(headDim * partialRotary);

        int[] mropeSection = null;
        List<Integer> sectionList = ropeParams != null
                ? getIntList(ropeParams, "mrope_section")
                : getIntList(cfg, "mrope_section");
        if (sectionList.size() >= 3) {
            mropeSection = new int[]{sectionList.get(0), sectionList.get(1), sectionList.get(2)};
        }

        // Layer types (HF uses "linear_attention" and "full_attention" / "indexed_attention")
        List<String> layerTypes = getStringList(cfg, "layer_types");
        int fullAttnInterval = getInt(cfg, "full_attention_interval", 4);

        // Hyper-Connections
        int hcCount = Math.max(1, getInt(cfg, "hc_count", 4));
        int hcLowRank = getInt(cfg, "hc_lowrank", 256);

        // GDN
        int gdnKeyHeads = getInt(cfg, "linear_num_key_heads", 0);
        String gdnOutputGate = getString(cfg, "output_gate_type", "sigmoid");

        // QSA Indexer
        int idxHeads = getInt(cfg, "indexer_n_heads", 0);
        int idxKvHeads = getInt(cfg, "indexer_kv_heads", 1);
        int idxHeadDim = getInt(cfg, "indexer_head_dim", 128);
        int idxBudget = getInt(cfg, "indexer_budget", 2048);
        int idxCompress = getInt(cfg, "indexer_compress_ratio", 4);

        // PLE / Engram (HF ple_layer_ids is 1-indexed -> convert to 0-indexed!)
        List<Integer> hfPleLayers = getIntList(cfg, "ple_layer_ids");
        List<Integer> zeroIndexedPleLayers = new ArrayList<>();
        for (int oneBased : hfPleLayers) {
            if (oneBased >= 1 && oneBased <= numLayers) {
                zeroIndexedPleLayers.add(oneBased - 1);
            }
        }
        int pleEmbedDim = getInt(cfg, "ple_embed_dim", 0);
        int pleConvKernel = getInt(cfg, "ple_conv_kernel_size", 4);
        int pleNgramSize = getInt(cfg, "ngram_size", 3);
        int pleHeadsPerNgram = getInt(cfg, "heads_per_ngram", 8);
        int pleEosTokenId = getFirstInt(cfg, "eos_token_id", getFirstInt(rawConfig, "eos_token_id", 248044));
        int pleImageTokenId = getInt(cfg, "image_token_id", getInt(rawConfig, "image_token_id", 0));

        // MoE
        int numExperts = getInt(cfg, "num_experts", 0);
        int numExpertsPerTok = getInt(cfg, "num_experts_per_tok", 0);
        int moeInter = getInt(cfg, "moe_intermediate_size", 0);
        int sharedInter = getInt(cfg, "shared_expert_intermediate_size", 0);

        // MTP
        Map<String, Object> mtpCfg = asMap(cfg.get("mtp"));
        int numMtpLayers = getInt(cfg, "mtp_num_hidden_layers",
                mtpCfg != null ? getInt(mtpCfg, "num_hidden_layers", 0) : 0);

        ArchitectureConfig.ArchitectureConfigBuilder builder = ArchitectureConfig.builder()
                .numLayers(numLayers)
                .numMtpLayers(numMtpLayers)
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
                .ropeType(1) // Qwen4 interleaved IMRoPE
                .useRmsNorm(true)
                .useSwiGLU(true)
                .useRotaryEmbeddings(true)
                .decoderOnly(true)
                .layerTypes(layerTypes)
                .fullAttentionInterval(fullAttnInterval)
                .ssmGroupCount(gdnKeyHeads)
                .gdnValueHeadOrder(ArchitectureConfig.GDN_V_HEADS_GROUPED)
                .gdnOutputGateType(gdnOutputGate)
                .hyperConnectionCount(hcCount)
                .hyperConnectionLowRank(hcLowRank)
                .indexerNumHeads(idxHeads)
                .indexerKvHeads(idxKvHeads)
                .indexerHeadDim(idxHeadDim)
                .indexerBudget(idxBudget)
                .indexerCompressRatio(idxCompress)
                .pleLayerIds(zeroIndexedPleLayers)
                .pleEmbedDim(pleEmbedDim)
                .pleConvKernelSize(pleConvKernel)
                .pleNgramSize(pleNgramSize)
                .pleHeadsPerNgram(pleHeadsPerNgram)
                .pleEosTokenId(pleEosTokenId)
                .pleImageTokenId(pleImageTokenId)
                .mropeSection(mropeSection);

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

    /**
     * Translate HuggingFace SafeTensors weight map to canonical GGUF names accepted by
     * {@link Qwen4Architecture}, preserving FP8 storage and attaching block scales.
     */
    public static Map<String, INDArray> translateWeights(Map<String, INDArray> hfWeights,
                                                         ArchitectureConfig config,
                                                         long[] fp8BlockSize) {
        return translateWeights(hfWeights, config, fp8BlockSize, null);
    }

    /**
     * Translate HuggingFace SafeTensors weight map to canonical GGUF names accepted by
     * {@link Qwen4Architecture}, casting dense non-FP8 floating weights to {@code targetDtype}
     * when non-null.
     */
    public static Map<String, INDArray> translateWeights(Map<String, INDArray> hfWeights,
                                                         ArchitectureConfig config,
                                                         long[] fp8BlockSize,
                                                         DataType targetDtype) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        String lmPrefix = detectLanguageModelPrefix(hfWeights);

        // Embeddings and head
        putWeightAny(out, hfWeights, "token_embd.weight", fp8BlockSize, targetDtype,
                lmPrefix + "embed_tokens.weight");
        putWeightAny(out, hfWeights, "output.weight", fp8BlockSize, targetDtype,
                "lm_head.weight", lmPrefix + "lm_head.weight");

        // Final Hyper-Connection mixer (official HF qwen4_exp names + short aliases)
        putRmsNormPlusOneAny(out, hfWeights, "output_hc_norm.weight",
                lmPrefix + "hyper_connection_mixer.hc_norm.weight",
                lmPrefix + "hyper_connection_mixer.norm.weight");
        putWeightAny(out, hfWeights, "output_hc_down.weight", fp8BlockSize, targetDtype,
                lmPrefix + "hyper_connection_mixer.input_mix_weight_down.weight",
                lmPrefix + "hyper_connection_mixer.down.weight");
        putWeightAny(out, hfWeights, "output_hc_up.weight", fp8BlockSize, targetDtype,
                lmPrefix + "hyper_connection_mixer.input_mix_weight_up.weight",
                lmPrefix + "hyper_connection_mixer.up.weight");
        putRmsNormPlusOneAny(out, hfWeights, "output_norm.weight",
                lmPrefix + "norm.weight");

        // Shared PLE table (monolithic, ngram_embedding.shard_*, or ngram_embedding_parts.*)
        assemblePleEmbeddingTable(out, hfWeights, lmPrefix, config, targetDtype);

        // Trunk layers 0 .. numLayers - 1
        int numLayers = config.getNumLayers();
        for (int i = 0; i < numLayers; i++) {
            translateLayerWeights(out, hfWeights, lmPrefix + "layers." + i + ".", "blk." + i + ".",
                    config, fp8BlockSize, targetDtype);
        }

        // MTP predictor layers (official HF mtp.* layout OR lmPrefix + layers.<numLayers + m>)
        for (int m = 0; m < config.getNumMtpLayers(); m++) {
            int layerIdx = numLayers + m;
            String blk = "blk." + layerIdx + ".";
            String mtpLayerPrefix = "mtp.layers." + m + ".";
            String altLayerPrefix = lmPrefix + "layers." + layerIdx + ".";
            boolean usesMtpPrefix = hasAnyKeyWithPrefix(hfWeights, mtpLayerPrefix);
            translateLayerWeights(out, hfWeights, usesMtpPrefix ? mtpLayerPrefix : altLayerPrefix,
                    blk, config, fp8BlockSize, targetDtype);

            String nextnPrefix = blk + "nextn.";
            putRmsNormPlusOneAny(out, hfWeights, nextnPrefix + "enorm.weight",
                    "mtp.pre_fc_norm_embedding.weight",
                    "mtp.layers." + m + ".pre_fc_norm_embedding.weight");
            putRmsNormPlusOneAny(out, hfWeights, nextnPrefix + "hnorm.weight",
                    "mtp.pre_fc_norm_hidden.weight",
                    "mtp.layers." + m + ".pre_fc_norm_hidden.weight");

            // Official HF Qwen4Exp splits eh_proj into mtp.fc_embedding.weight [D,D] and mtp.fc_hidden.weight [D,D]
            INDArray fcEmb = hfWeights.get("mtp.fc_embedding.weight");
            INDArray fcHid = hfWeights.get("mtp.fc_hidden.weight");
            if (fcEmb != null && fcHid != null) {
                INDArray fusedEh = Nd4j.concat(1,
                        convertDenseWeight(fcEmb, targetDtype),
                        convertDenseWeight(fcHid, targetDtype));
                out.put(nextnPrefix + "eh_proj.weight", fusedEh);
            } else {
                putWeightAny(out, hfWeights, nextnPrefix + "eh_proj.weight", fp8BlockSize, targetDtype,
                        "mtp.eh_proj.weight", "mtp.fc.weight");
            }

            // MTP head Hyper-Connection mixer
            putRmsNormPlusOneAny(out, hfWeights, nextnPrefix + "hc_head_norm.weight",
                    "mtp.hyper_connection_mixer.hc_norm.weight",
                    "mtp.hyper_connection_mixer.norm.weight");
            putWeightAny(out, hfWeights, nextnPrefix + "hc_head_down.weight", fp8BlockSize, targetDtype,
                    "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                    "mtp.hyper_connection_mixer.down.weight");
            putWeightAny(out, hfWeights, nextnPrefix + "hc_head_up.weight", fp8BlockSize, targetDtype,
                    "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
                    "mtp.hyper_connection_mixer.up.weight");

            // Optional dedicated MTP embedding / head weights
            putWeightAny(out, hfWeights, nextnPrefix + "embed_tokens.weight", fp8BlockSize, targetDtype,
                    "mtp.embed_tokens.weight");
            putWeightAny(out, hfWeights, nextnPrefix + "shared_head_head.weight", fp8BlockSize, targetDtype,
                    "mtp.shared_head.head.weight", "mtp.lm_head.weight");
            putRmsNormPlusOneAny(out, hfWeights, nextnPrefix + "shared_head_norm.weight",
                    "mtp.shared_head.norm.weight", "mtp.norm.weight");
        }

        return out;
    }

    private static void translateLayerWeights(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                              String hfLayer, String blk,
                                              ArchitectureConfig config, long[] fp8BlockSize,
                                              DataType targetDtype) {
        // Attention & MLP Hyper-Connections (official HF qwen4_exp names + short aliases)
        putRmsNormPlusOneAny(out, hfWeights, blk + "hc_attn_norm.weight",
                hfLayer + "attn_hyper_connection.hc_norm.weight",
                hfLayer + "attn_hyper_connection.norm.weight");
        putWeightAny(out, hfWeights, blk + "hc_attn_down.weight", fp8BlockSize, targetDtype,
                hfLayer + "attn_hyper_connection.input_mix_weight_down.weight",
                hfLayer + "attn_hyper_connection.down.weight");
        putWeightAny(out, hfWeights, blk + "hc_attn_up.weight", fp8BlockSize, targetDtype,
                hfLayer + "attn_hyper_connection.input_mix_weight_up.weight",
                hfLayer + "attn_hyper_connection.up.weight");
        putWeightAny(out, hfWeights, blk + "hc_attn_inject.weight", fp8BlockSize, targetDtype,
                hfLayer + "attn_hyper_connection.block_inject_weight.weight");

        putRmsNormPlusOneAny(out, hfWeights, blk + "hc_ffn_norm.weight",
                hfLayer + "mlp_hyper_connection.hc_norm.weight",
                hfLayer + "mlp_hyper_connection.norm.weight");
        putWeightAny(out, hfWeights, blk + "hc_ffn_down.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp_hyper_connection.input_mix_weight_down.weight",
                hfLayer + "mlp_hyper_connection.down.weight");
        putWeightAny(out, hfWeights, blk + "hc_ffn_up.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp_hyper_connection.input_mix_weight_up.weight",
                hfLayer + "mlp_hyper_connection.up.weight");
        putWeightAny(out, hfWeights, blk + "hc_ffn_inject.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp_hyper_connection.block_inject_weight.weight");

        // Standard norms (when hc == 1)
        putRmsNormPlusOneAny(out, hfWeights, blk + "attn_norm.weight",
                hfLayer + "input_layernorm.weight");
        putRmsNormPlusOneAny(out, hfWeights, blk + "post_attention_norm.weight",
                hfLayer + "post_attention_layernorm.weight");

        // Linear attention (GDN)
        putWeightAny(out, hfWeights, blk + "attn_qkv.weight", fp8BlockSize, targetDtype,
                hfLayer + "linear_attn.in_proj_qkv.weight");
        putWeightAny(out, hfWeights, blk + "attn_gate.weight", fp8BlockSize, targetDtype,
                hfLayer + "linear_attn.in_proj_z.weight");
        putWeightAny(out, hfWeights, blk + "ssm_beta.weight", fp8BlockSize, targetDtype,
                hfLayer + "linear_attn.in_proj_b.weight");
        putWeightAny(out, hfWeights, blk + "ssm_alpha.weight", fp8BlockSize, targetDtype,
                hfLayer + "linear_attn.in_proj_a.weight");
        putWeightAny(out, hfWeights, blk + "ssm_out.weight", fp8BlockSize, targetDtype,
                hfLayer + "linear_attn.out_proj.weight");
        putConv1dWeightAny(out, hfWeights, blk + "ssm_conv1d.weight", targetDtype,
                hfLayer + "linear_attn.conv1d.weight");
        if (hfWeights.containsKey(hfLayer + "linear_attn.A_log")) {
            INDArray aLog = hfWeights.get(hfLayer + "linear_attn.A_log").castTo(DataType.FLOAT);
            out.put(blk + "ssm_a", Transforms.exp(aLog, true).negi());
        }
        if (hfWeights.containsKey(hfLayer + "linear_attn.dt_bias")) {
            out.put(blk + "ssm_dt.bias", hfWeights.get(hfLayer + "linear_attn.dt_bias").castTo(DataType.FLOAT));
        }
        // Qwen4ExpTextRMSNormGated initializes weight=ones and uses w directly (NO +1 fold)
        if (hfWeights.containsKey(hfLayer + "linear_attn.norm.weight")) {
            out.put(blk + "ssm_norm.weight", hfWeights.get(hfLayer + "linear_attn.norm.weight").castTo(DataType.FLOAT));
        }

        // Full / QSA Attention
        putWeightAny(out, hfWeights, blk + "attn_q.weight", fp8BlockSize, targetDtype,
                hfLayer + "self_attn.q_proj.weight");
        putWeightAny(out, hfWeights, blk + "attn_k.weight", fp8BlockSize, targetDtype,
                hfLayer + "self_attn.k_proj.weight");
        putWeightAny(out, hfWeights, blk + "attn_v.weight", fp8BlockSize, targetDtype,
                hfLayer + "self_attn.v_proj.weight");
        putWeightAny(out, hfWeights, blk + "attn_output.weight", fp8BlockSize, targetDtype,
                hfLayer + "self_attn.o_proj.weight");
        putRmsNormPlusOneAny(out, hfWeights, blk + "attn_q_norm.weight",
                hfLayer + "self_attn.q_norm.weight");
        putRmsNormPlusOneAny(out, hfWeights, blk + "attn_k_norm.weight",
                hfLayer + "self_attn.k_norm.weight");

        // QSA Indexer (split fused index_qk_proj or copy separate q/k)
        translateQsaIndexerWeights(out, hfWeights, hfLayer + "self_attn.indexer.", blk + "indexer.",
                config, fp8BlockSize, targetDtype);

        // PLE / Engram (official HF qwen4_exp names + aliases)
        putWeightAny(out, hfWeights, blk + "ple_key.weight", fp8BlockSize, targetDtype,
                hfLayer + "ple.key_proj.weight");
        putWeightAny(out, hfWeights, blk + "ple_value.weight", fp8BlockSize, targetDtype,
                hfLayer + "ple.value_proj.weight");
        putRmsNormPlusOneAny(out, hfWeights, blk + "ple_norm_key.weight",
                hfLayer + "ple.norm_key.weight", hfLayer + "ple.key_norm.weight");
        putRmsNormPlusOneAny(out, hfWeights, blk + "ple_norm_query.weight",
                hfLayer + "ple.norm_query.weight", hfLayer + "ple.query_norm.weight");
        putRmsNormPlusOneAny(out, hfWeights, blk + "ple_norm_conv.weight",
                hfLayer + "ple.norm_conv.weight", hfLayer + "ple.conv_norm.weight");
        putConv1dWeightAny(out, hfWeights, blk + "ple_conv1d.weight", targetDtype,
                hfLayer + "ple.conv1d.weight", hfLayer + "ple.conv.weight");

        // FFN (Dense or MoE)
        putWeightAny(out, hfWeights, blk + "ffn_gate.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp.gate_proj.weight");
        putWeightAny(out, hfWeights, blk + "ffn_up.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp.up_proj.weight");
        putWeightAny(out, hfWeights, blk + "ffn_down.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp.down_proj.weight");
        putWeightAny(out, hfWeights, blk + "ffn_gate_inp.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp.gate.weight");
        putWeightAny(out, hfWeights, blk + "ffn_gate_up_exps.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp.experts.gate_up_proj");
        putWeightAny(out, hfWeights, blk + "ffn_down_exps.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp.experts.down_proj");
        putWeightAny(out, hfWeights, blk + "ffn_gate_shexp.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp.shared_expert.gate_proj.weight");
        putWeightAny(out, hfWeights, blk + "ffn_up_shexp.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp.shared_expert.up_proj.weight");
        putWeightAny(out, hfWeights, blk + "ffn_down_shexp.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp.shared_expert.down_proj.weight");
        putWeightAny(out, hfWeights, blk + "ffn_gate_inp_shexp.weight", fp8BlockSize, targetDtype,
                hfLayer + "mlp.shared_expert_gate.weight");
    }

    private static boolean hasAnyKeyWithPrefix(Map<String, INDArray> map, String prefix) {
        for (String key : map.keySet()) {
            if (key.startsWith(prefix)) {
                return true;
            }
        }
        return false;
    }

    private static void translateQsaIndexerWeights(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                                   String hfIdxPrefix, String blkIdxPrefix,
                                                   ArchitectureConfig config, long[] fp8BlockSize,
                                                   DataType targetDtype) {
        String fusedKey = hfIdxPrefix + "index_qk_proj.weight";
        if (hfWeights.containsKey(fusedKey)) {
            INDArray qk = hfWeights.get(fusedKey);
            int idxDim = config.getIndexerHeadDim() > 0 ? config.getIndexerHeadDim() : 128;
            int idxHeads = config.getIndexerNumHeads() > 0 ? config.getIndexerNumHeads() : 4;
            int qRows = idxHeads * idxDim;
            int totalRows = (int) qk.size(0);
            INDArray qPart = convertDenseWeight(
                    qk.get(NDArrayIndex.interval(0, qRows), NDArrayIndex.all()).dup(), targetDtype);
            INDArray kPart = convertDenseWeight(
                    qk.get(NDArrayIndex.interval(qRows, totalRows), NDArrayIndex.all()).dup(), targetDtype);
            out.put(blkIdxPrefix + "q_proj.weight", qPart);
            out.put(blkIdxPrefix + "k_proj.weight", kPart);

            String fusedScaleKey = hfIdxPrefix + "index_qk_proj.weight_scale_inv";
            if (hfWeights.containsKey(fusedScaleKey)) {
                INDArray scale = hfWeights.get(fusedScaleKey);
                long blockN = fp8BlockSize[0];
                if (qRows % blockN == 0) {
                    int qBlocks = (int) (qRows / blockN);
                    int totalBlocks = (int) scale.size(0);
                    out.put(blkIdxPrefix + "q_proj.weight" + QuantizedLinear.FP8_BLOCK_SCALE,
                            scale.get(NDArrayIndex.interval(0, qBlocks), NDArrayIndex.all()).dup());
                    out.put(blkIdxPrefix + "q_proj.weight" + QuantizedLinear.FP8_BLOCK_SIZE,
                            Nd4j.createFromArray(fp8BlockSize));
                    out.put(blkIdxPrefix + "k_proj.weight" + QuantizedLinear.FP8_BLOCK_SCALE,
                            scale.get(NDArrayIndex.interval(qBlocks, totalBlocks), NDArrayIndex.all()).dup());
                    out.put(blkIdxPrefix + "k_proj.weight" + QuantizedLinear.FP8_BLOCK_SIZE,
                            Nd4j.createFromArray(fp8BlockSize));
                }
            }
        } else {
            putWeightAny(out, hfWeights, blkIdxPrefix + "q_proj.weight", fp8BlockSize, targetDtype,
                    hfIdxPrefix + "index_q_proj.weight");
            putWeightAny(out, hfWeights, blkIdxPrefix + "k_proj.weight", fp8BlockSize, targetDtype,
                    hfIdxPrefix + "index_k_proj.weight");
        }
        putRmsNormPlusOneAny(out, hfWeights, blkIdxPrefix + "q_norm.weight",
                hfIdxPrefix + "q_layernorm.weight");
        putRmsNormPlusOneAny(out, hfWeights, blkIdxPrefix + "k_norm.weight",
                hfIdxPrefix + "k_layernorm.weight");
    }

    private static void assemblePleEmbeddingTable(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                                  String lmPrefix, ArchitectureConfig config,
                                                  DataType targetDtype) {
        if (config.getPleLayerIds() == null || config.getPleLayerIds().isEmpty()) {
            return;
        }
        int firstPle = config.getPleLayerIds().get(0);
        String pleEmbPrefix = lmPrefix + "layers." + firstPle + ".ple.ple_embedding.";

        // Extract PLE hash metadata tensors if present in the SafeTensors checkpoint
        extractLongVector(hfWeights.get(pleEmbPrefix + "layer_multipliers"), config::setPleLayerMultipliers);
        extractLongVector(hfWeights.get(pleEmbPrefix + "ngram_heads_offsets"), config::setPleHeadOffsets);
        extractLongVector(hfWeights.get(pleEmbPrefix + "ngram_heads_vocab_sizes"), config::setPleHeadVocabSizes);

        String monoKey = pleEmbPrefix + "ngram_embedding.weight";
        if (hfWeights.containsKey(monoKey)) {
            out.put("per_layer_token_embd.weight", convertDenseWeight(hfWeights.get(monoKey), targetDtype));
            return;
        }

        // Check both official HF ngram_embedding.shard_<p>.weight and legacy ngram_embedding_parts.<p>.weight
        List<INDArray> parts = collectIndexedShards(hfWeights, pleEmbPrefix + "ngram_embedding.shard_", ".weight");
        if (parts.isEmpty()) {
            parts = collectIndexedShards(hfWeights, pleEmbPrefix + "ngram_embedding_parts.", ".weight");
        }
        if (parts.isEmpty()) {
            return;
        }
        if (parts.size() == 1) {
            out.put("per_layer_token_embd.weight", convertDenseWeight(parts.get(0), targetDtype));
            return;
        }

        long totalRows = 0;
        long cols = parts.get(0).size(1);
        DataType tableDtype = targetDtype != null ? targetDtype : parts.get(0).dataType();
        for (INDArray shard : parts) {
            totalRows += shard.size(0);
        }
        INDArray combined = Nd4j.createUninitialized(tableDtype, new long[]{totalRows, cols}, 'c');
        long rowOffset = 0;
        for (INDArray shard : parts) {
            long rows = shard.size(0);
            INDArray src = shard.dataType() == tableDtype ? shard : shard.castTo(tableDtype);
            combined.get(NDArrayIndex.interval(rowOffset, rowOffset + rows), NDArrayIndex.all()).assign(src);
            if (src != shard) {
                src.close();
            }
            rowOffset += rows;
        }
        out.put("per_layer_token_embd.weight", combined);
    }

    private static List<INDArray> collectIndexedShards(Map<String, INDArray> hfWeights, String prefix, String suffix) {
        List<INDArray> parts = new ArrayList<>();
        for (int p = 0; ; p++) {
            INDArray shard = hfWeights.get(prefix + p + suffix);
            if (shard == null) {
                break;
            }
            parts.add(shard);
        }
        return parts;
    }

    private static void extractLongVector(INDArray arr, Consumer<List<Long>> setter) {
        if (arr == null || arr.isEmpty()) {
            return;
        }
        long len = arr.length();
        List<Long> values = new ArrayList<>((int) len);
        INDArray flat = arr.reshape(len);
        for (long i = 0; i < len; i++) {
            values.add(flat.getLong(i));
        }
        setter.accept(values);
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

    private static String detectLanguageModelPrefix(Map<String, INDArray> hfWeights) {
        for (String key : hfWeights.keySet()) {
            if (key.startsWith("model.language_model.")) {
                return "model.language_model.";
            }
        }
        return "model.";
    }

    private static void putWeightAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                     String canonicalKey, long[] fp8BlockSize, DataType targetDtype,
                                     String... hfKeys) {
        for (String hfKey : hfKeys) {
            INDArray arr = hfWeights.get(hfKey);
            if (arr != null) {
                String scaleKey = hfKey + "_scale_inv";
                INDArray scaleInv = hfWeights.get(scaleKey);
                if (scaleInv != null) {
                    out.put(canonicalKey, arr);
                    out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SCALE, scaleInv);
                    out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SIZE, Nd4j.createFromArray(fp8BlockSize));
                } else {
                    out.put(canonicalKey, convertDenseWeight(arr, targetDtype));
                }
                return;
            }
        }
    }

    private static void putRmsNormPlusOneAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                             String canonicalKey, String... hfKeys) {
        for (String hfKey : hfKeys) {
            INDArray arr = hfWeights.get(hfKey);
            if (arr != null) {
                out.put(canonicalKey, arr.castTo(DataType.FLOAT).addi(1.0f));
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
                out.put(canonicalKey, convertDenseWeight(shaped, targetDtype));
                return;
            }
        }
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

    private static int getFirstInt(Map<String, Object> cfg, String key, int def) {
        Object v = cfg.get(key);
        if (v instanceof Number) {
            return ((Number) v).intValue();
        }
        if (v instanceof List && !((List<?>) v).isEmpty() && ((List<?>) v).get(0) instanceof Number) {
            return ((Number) ((List<?>) v).get(0)).intValue();
        }
        return def;
    }

    private static float getFloat(Map<String, Object> cfg, String key, float def) {
        Object v = cfg.get(key);
        return v instanceof Number ? ((Number) v).floatValue() : def;
    }

    private static String getString(Map<String, Object> cfg, String key, String def) {
        Object v = cfg.get(key);
        return v != null ? v.toString() : def;
    }

    private static List<Integer> getIntList(Map<String, Object> cfg, String key) {
        Object v = cfg.get(key);
        List<Integer> out = new ArrayList<>();
        if (v instanceof List) {
            for (Object item : (List<?>) v) {
                if (item instanceof Number) {
                    out.add(((Number) item).intValue());
                }
            }
        }
        return out;
    }

    private static List<String> getStringList(Map<String, Object> cfg, String key) {
        Object v = cfg.get(key);
        List<String> out = new ArrayList<>();
        if (v instanceof List) {
            for (Object item : (List<?>) v) {
                if (item != null) {
                    out.add(item.toString());
                }
            }
        }
        return out;
    }

    @Override
    public Map<String, String> getWeightNameMappings() {
        Map<String, String> m = new HashMap<>();
        m.put("model.language_model.embed_tokens.weight", "token_embd.weight");
        m.put("lm_head.weight", "output.weight");
        m.put("model.language_model.hyper_connection_mixer.norm.weight", "output_hc_norm.weight");
        m.put("model.language_model.hyper_connection_mixer.down.weight", "output_hc_down.weight");
        m.put("model.language_model.hyper_connection_mixer.up.weight", "output_hc_up.weight");
        m.put("model.language_model.layers.{layer}.attn_hyper_connection.norm.weight", "blk.{layer}.hc_attn_norm.weight");
        m.put("model.language_model.layers.{layer}.attn_hyper_connection.down.weight", "blk.{layer}.hc_attn_down.weight");
        m.put("model.language_model.layers.{layer}.attn_hyper_connection.up.weight", "blk.{layer}.hc_attn_up.weight");
        m.put("model.language_model.layers.{layer}.attn_hyper_connection.block_inject_weight.weight", "blk.{layer}.hc_attn_inject.weight");
        m.put("model.language_model.layers.{layer}.mlp_hyper_connection.norm.weight", "blk.{layer}.hc_ffn_norm.weight");
        m.put("model.language_model.layers.{layer}.mlp_hyper_connection.down.weight", "blk.{layer}.hc_ffn_down.weight");
        m.put("model.language_model.layers.{layer}.mlp_hyper_connection.up.weight", "blk.{layer}.hc_ffn_up.weight");
        m.put("model.language_model.layers.{layer}.mlp_hyper_connection.block_inject_weight.weight", "blk.{layer}.hc_ffn_inject.weight");
        m.put("model.language_model.layers.{layer}.self_attn.q_proj.weight", "blk.{layer}.attn_q.weight");
        m.put("model.language_model.layers.{layer}.self_attn.k_proj.weight", "blk.{layer}.attn_k.weight");
        m.put("model.language_model.layers.{layer}.self_attn.v_proj.weight", "blk.{layer}.attn_v.weight");
        m.put("model.language_model.layers.{layer}.self_attn.o_proj.weight", "blk.{layer}.attn_output.weight");
        m.put("model.language_model.layers.{layer}.self_attn.indexer.q_layernorm.weight", "blk.{layer}.indexer.q_norm.weight");
        m.put("model.language_model.layers.{layer}.self_attn.indexer.k_layernorm.weight", "blk.{layer}.indexer.k_norm.weight");
        m.put("model.language_model.layers.{layer}.ple.key_proj.weight", "blk.{layer}.ple_key.weight");
        m.put("model.language_model.layers.{layer}.ple.value_proj.weight", "blk.{layer}.ple_value.weight");
        m.put("model.language_model.layers.{layer}.ple.conv.weight", "blk.{layer}.ple_conv1d.weight");
        return m;
    }
}
