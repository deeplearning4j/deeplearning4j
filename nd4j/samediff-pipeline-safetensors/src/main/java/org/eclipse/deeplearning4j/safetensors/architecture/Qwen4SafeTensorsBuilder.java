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
import org.nd4j.autodiff.samediff.SameDiff;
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
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config) {
        return buildGraph(weights, config, ConversionOptions.forInference());
    }

    /**
     * Build an executable Qwen4 SameDiff graph with explicit {@link ConversionOptions}.
     */
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               ConversionOptions options) {
        Map<String, Object> textCfg = extractTextConfig(config);
        ArchitectureConfig archConfig = parseArchitectureConfig(textCfg);
        long[] fp8BlockSize = parseFp8BlockSize(config, textCfg);

        Map<String, INDArray> canonical = translateWeights(weights, archConfig, fp8BlockSize);
        Qwen4Architecture arch = new Qwen4Architecture();
        return arch.buildGraph(archConfig, canonical, options != null ? options : ConversionOptions.forInference());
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
        int pleEosTokenId = getFirstInt(cfg, "eos_token_id", 248044);
        int pleImageTokenId = getInt(cfg, "image_token_id", 0);

        // MoE
        int numExperts = getInt(cfg, "num_experts", 0);
        int numExpertsPerTok = getInt(cfg, "num_experts_per_tok", 0);
        int moeInter = getInt(cfg, "moe_intermediate_size", 0);
        int sharedInter = getInt(cfg, "shared_expert_intermediate_size", 0);

        // MTP
        int numMtpLayers = getInt(cfg, "mtp_num_hidden_layers", 0);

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
        Map<String, INDArray> out = new LinkedHashMap<>();
        String lmPrefix = detectLanguageModelPrefix(hfWeights);

        // Embeddings and head
        putWeight(out, hfWeights, lmPrefix + "embed_tokens.weight", "token_embd.weight", fp8BlockSize);
        putWeight(out, hfWeights, "lm_head.weight", "output.weight", fp8BlockSize);

        // Final Hyper-Connection mixer (or standard norm if hc == 1)
        putRmsNormPlusOne(out, hfWeights, lmPrefix + "hyper_connection_mixer.norm.weight", "output_hc_norm.weight");
        putWeight(out, hfWeights, lmPrefix + "hyper_connection_mixer.down.weight", "output_hc_down.weight", fp8BlockSize);
        putWeight(out, hfWeights, lmPrefix + "hyper_connection_mixer.up.weight", "output_hc_up.weight", fp8BlockSize);
        putRmsNormPlusOne(out, hfWeights, lmPrefix + "norm.weight", "output_norm.weight");

        // Shared PLE table (either monolithic or sharded across split_ngram_parts)
        assemblePleEmbeddingTable(out, hfWeights, lmPrefix, config);

        int totalLayers = config.getNumLayers() + config.getNumMtpLayers();
        for (int i = 0; i < totalLayers; i++) {
            String hfLayer = lmPrefix + "layers." + i + ".";
            String blk = "blk." + i + ".";

            // Attention & MLP Hyper-Connections
            putRmsNormPlusOne(out, hfWeights, hfLayer + "attn_hyper_connection.norm.weight", blk + "hc_attn_norm.weight");
            putWeight(out, hfWeights, hfLayer + "attn_hyper_connection.down.weight", blk + "hc_attn_down.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "attn_hyper_connection.up.weight", blk + "hc_attn_up.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "attn_hyper_connection.block_inject_weight.weight", blk + "hc_attn_inject.weight", fp8BlockSize);

            putRmsNormPlusOne(out, hfWeights, hfLayer + "mlp_hyper_connection.norm.weight", blk + "hc_ffn_norm.weight");
            putWeight(out, hfWeights, hfLayer + "mlp_hyper_connection.down.weight", blk + "hc_ffn_down.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "mlp_hyper_connection.up.weight", blk + "hc_ffn_up.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "mlp_hyper_connection.block_inject_weight.weight", blk + "hc_ffn_inject.weight", fp8BlockSize);

            // Standard norms (when hc == 1)
            putRmsNormPlusOne(out, hfWeights, hfLayer + "input_layernorm.weight", blk + "attn_norm.weight");
            putRmsNormPlusOne(out, hfWeights, hfLayer + "post_attention_layernorm.weight", blk + "post_attention_norm.weight");

            // Linear attention (GDN)
            putWeight(out, hfWeights, hfLayer + "linear_attn.in_proj_qkv.weight", blk + "attn_qkv.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "linear_attn.in_proj_z.weight", blk + "attn_gate.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "linear_attn.in_proj_b.weight", blk + "ssm_beta.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "linear_attn.in_proj_a.weight", blk + "ssm_alpha.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "linear_attn.out_proj.weight", blk + "ssm_out.weight", fp8BlockSize);
            putConv1dWeight(out, hfWeights, hfLayer + "linear_attn.conv1d.weight", blk + "ssm_conv1d.weight");
            if (hfWeights.containsKey(hfLayer + "linear_attn.A_log")) {
                INDArray aLog = hfWeights.get(hfLayer + "linear_attn.A_log").castTo(DataType.FLOAT);
                out.put(blk + "ssm_a", Transforms.exp(aLog, true).negi());
            }
            if (hfWeights.containsKey(hfLayer + "linear_attn.dt_bias")) {
                out.put(blk + "ssm_dt.bias", hfWeights.get(hfLayer + "linear_attn.dt_bias"));
            }
            // Qwen4ExpTextRMSNormGated initializes weight=ones and uses w directly (NO +1 fold)
            if (hfWeights.containsKey(hfLayer + "linear_attn.norm.weight")) {
                out.put(blk + "ssm_norm.weight", hfWeights.get(hfLayer + "linear_attn.norm.weight"));
            }

            // Full / QSA Attention
            putWeight(out, hfWeights, hfLayer + "self_attn.q_proj.weight", blk + "attn_q.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "self_attn.k_proj.weight", blk + "attn_k.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "self_attn.v_proj.weight", blk + "attn_v.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "self_attn.o_proj.weight", blk + "attn_output.weight", fp8BlockSize);
            putRmsNormPlusOne(out, hfWeights, hfLayer + "self_attn.q_norm.weight", blk + "attn_q_norm.weight");
            putRmsNormPlusOne(out, hfWeights, hfLayer + "self_attn.k_norm.weight", blk + "attn_k_norm.weight");

            // QSA Indexer (split fused index_qk_proj or copy separate q/k)
            translateQsaIndexerWeights(out, hfWeights, hfLayer + "self_attn.indexer.", blk + "indexer.", config, fp8BlockSize);

            // PLE / Engram
            putWeight(out, hfWeights, hfLayer + "ple.key_proj.weight", blk + "ple_key.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "ple.value_proj.weight", blk + "ple_value.weight", fp8BlockSize);
            putRmsNormPlusOne(out, hfWeights, hfLayer + "ple.key_norm.weight", blk + "ple_norm_key.weight");
            putRmsNormPlusOne(out, hfWeights, hfLayer + "ple.query_norm.weight", blk + "ple_norm_query.weight");
            putRmsNormPlusOne(out, hfWeights, hfLayer + "ple.conv_norm.weight", blk + "ple_norm_conv.weight");
            putConv1dWeight(out, hfWeights, hfLayer + "ple.conv.weight", blk + "ple_conv1d.weight");

            // FFN (Dense or MoE)
            putWeight(out, hfWeights, hfLayer + "mlp.gate_proj.weight", blk + "ffn_gate.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "mlp.up_proj.weight", blk + "ffn_up.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "mlp.down_proj.weight", blk + "ffn_down.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "mlp.gate.weight", blk + "ffn_gate_inp.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "mlp.experts.gate_up_proj", blk + "ffn_gate_up_exps.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "mlp.experts.down_proj", blk + "ffn_down_exps.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "mlp.shared_expert.gate_proj.weight", blk + "ffn_gate_shexp.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "mlp.shared_expert.up_proj.weight", blk + "ffn_up_shexp.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "mlp.shared_expert.down_proj.weight", blk + "ffn_down_shexp.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfLayer + "mlp.shared_expert_gate.weight", blk + "ffn_gate_inp_shexp.weight", fp8BlockSize);
        }

        return out;
    }

    private static void translateQsaIndexerWeights(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                                   String hfIdxPrefix, String blkIdxPrefix,
                                                   ArchitectureConfig config, long[] fp8BlockSize) {
        String fusedKey = hfIdxPrefix + "index_qk_proj.weight";
        if (hfWeights.containsKey(fusedKey)) {
            INDArray qk = hfWeights.get(fusedKey);
            int idxDim = config.getIndexerHeadDim() > 0 ? config.getIndexerHeadDim() : 128;
            int idxHeads = config.getIndexerNumHeads() > 0 ? config.getIndexerNumHeads() : 4;
            int qRows = idxHeads * idxDim;
            int totalRows = (int) qk.size(0);
            INDArray qPart = qk.get(NDArrayIndex.interval(0, qRows), NDArrayIndex.all()).dup();
            INDArray kPart = qk.get(NDArrayIndex.interval(qRows, totalRows), NDArrayIndex.all()).dup();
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
            putWeight(out, hfWeights, hfIdxPrefix + "index_q_proj.weight", blkIdxPrefix + "q_proj.weight", fp8BlockSize);
            putWeight(out, hfWeights, hfIdxPrefix + "index_k_proj.weight", blkIdxPrefix + "k_proj.weight", fp8BlockSize);
        }
        putRmsNormPlusOne(out, hfWeights, hfIdxPrefix + "q_layernorm.weight", blkIdxPrefix + "q_norm.weight");
        putRmsNormPlusOne(out, hfWeights, hfIdxPrefix + "k_layernorm.weight", blkIdxPrefix + "k_norm.weight");
    }

    private static void assemblePleEmbeddingTable(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                                  String lmPrefix, ArchitectureConfig config) {
        if (config.getPleLayerIds() == null || config.getPleLayerIds().isEmpty()) {
            return;
        }
        int firstPle = config.getPleLayerIds().get(0);
        String monoKey = lmPrefix + "layers." + firstPle + ".ple.ple_embedding.ngram_embedding.weight";
        if (hfWeights.containsKey(monoKey)) {
            out.put("per_layer_token_embd.weight", hfWeights.get(monoKey));
            return;
        }
        // Check sharded ngram_embedding_parts.0..N-1.weight
        List<INDArray> parts = new ArrayList<>();
        String partPrefix = lmPrefix + "layers." + firstPle + ".ple.ple_embedding.ngram_embedding_parts.";
        for (int p = 0; ; p++) {
            INDArray shard = hfWeights.get(partPrefix + p + ".weight");
            if (shard == null) {
                break;
            }
            parts.add(shard);
        }
        if (!parts.isEmpty()) {
            INDArray combined = parts.size() == 1 ? parts.get(0) : Nd4j.concat(0, parts.toArray(new INDArray[0]));
            out.put("per_layer_token_embd.weight", combined);
        }
    }

    private static String detectLanguageModelPrefix(Map<String, INDArray> hfWeights) {
        for (String key : hfWeights.keySet()) {
            if (key.startsWith("model.language_model.")) {
                return "model.language_model.";
            }
        }
        return "model.";
    }

    private static void putWeight(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                  String hfKey, String canonicalKey, long[] fp8BlockSize) {
        INDArray arr = hfWeights.get(hfKey);
        if (arr == null) {
            return;
        }
        out.put(canonicalKey, arr);
        String scaleKey = hfKey.endsWith(".weight")
                ? hfKey + "_scale_inv"
                : hfKey + "_scale_inv";
        INDArray scaleInv = hfWeights.get(scaleKey);
        if (scaleInv != null) {
            out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SCALE, scaleInv);
            out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SIZE, Nd4j.createFromArray(fp8BlockSize));
        }
    }

    private static void putRmsNormPlusOne(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                          String hfKey, String canonicalKey) {
        INDArray arr = hfWeights.get(hfKey);
        if (arr == null) {
            return;
        }
        out.put(canonicalKey, arr.castTo(DataType.FLOAT).addi(1.0f));
    }

    private static void putConv1dWeight(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                        String hfKey, String canonicalKey) {
        INDArray arr = hfWeights.get(hfKey);
        if (arr == null) {
            return;
        }
        if (arr.rank() == 3 && arr.size(1) == 1) {
            out.put(canonicalKey, arr.reshape(arr.size(0), arr.size(2)));
        } else {
            out.put(canonicalKey, arr);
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
