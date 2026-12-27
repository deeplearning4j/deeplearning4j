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

package org.nd4j.ggml.architecture;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1dWithPrefix;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Qwen4 / Qwen4-MoE / Qwen4-Exp decoder architecture ({@code qwen4exp}, {@code qwen4},
 * {@code qwen4_moe}, {@code qwen4_exp}).
 *
 * <p>Supports both the MoE variants (e.g. Qwen4-35B-A3B, Qwen3.8-Flash-Next) and dense Qwen4
 * variants under a single unified trunk matching HuggingFace {@code transformers}
 * ({@code modeling_qwen4*}) and {@code llama.cpp} ({@code src/models/qwen4exp.cpp}):</p>
 * <ul>
 *   <li><b>Gated Hyper-Connections (HC)</b>: {@code hc_count} parallel residual streams of width
 *       {@code hidden_size} ({@code [B, S, hc * D]}), grouped RMSNorm, bottleneck SiLU/Sigmoid
 *       pre-sublayer mixing, {@code 2 * sigmoid} post-sublayer scatter combine, and terminal
 *       {@code output_hc_{norm,down,up}} mixer.</li>
 *   <li><b>Hybrid Gated DeltaNet + QSA Sparse Attention</b>: GDN layers use a <b>sigmoid</b>
 *       output gate (unlike Qwen3.5's SiLU gate) and TILED head layout when
 *       {@code numValueHeads != numKeyHeads}; full/indexed attention layers combine Qwen3.5's
 *       gated Q/K/V + QK-norm + partial IMRoPE with the QSA compressed-key block indexer.</li>
 *   <li><b>Per-Layer Embedding (PLE / Engram)</b>: n-gram hash table lookup, grouped key/query
 *       norm, signed-sqrt sigmoid gate, grouped conv norm, and dilated depthwise causal Conv1d
 *       ({@code dilation = ple_ngram_size}, SiLU) injected before attention HC on
 *       {@code ple_layer_ids}.</li>
 *   <li><b>Routed MoE or Dense SwiGLU FFN</b>: softmax top-k renormalized experts + sigmoid-gated
 *       shared expert when {@code numExperts > 0}, or standard dense SwiGLU when {@code numExperts == 0}.</li>
 *   <li><b>Bundled NextN / MTP Predictor</b>: HC-width residual carry ({@code [B, S, hc * D]}),
 *       full-width {@code hnorm}, per-stream {@code eh_proj}, QSA + MoE/dense layer, and
 *       {@code nextn.hc_head_{norm,down,up}} output mixer.</li>
 * </ul>
 */
@Slf4j
public class Qwen4Architecture extends LLaMAArchitecture {

    public static final String PLE_NGRAM_IDS_INPUT = "ple_ngram_ids";
    public static final String PLE_CONV_STATE_PREFIX = "past_ple_conv_state.";
    public static final String PLE_CONV_STATE_OUT_PREFIX = "ple_conv_state_out_";
    public static final String PLE_CONV_STATE_CHECKPOINT_PREFIX = "ple_conv_state_prefix_";
    public static final String QSA_K_CACHE_PREFIX = "past_qsa_k_cache.";
    public static final String QSA_K_CACHE_OUT_PREFIX = "qsa_k_cache_out_";

    private static final Set<String> VARIANTS = Set.of(
            "qwen4exp", "qwen4", "qwen4_moe", "qwen4_exp", "qwen4moe");

    @Override
    public String getName() {
        return "qwen4exp";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return VARIANTS;
    }

    @Override
    public boolean canHandle(GGMLMetadata metadata) {
        if (metadata == null || metadata.getArchitecture() == null) {
            return false;
        }
        String arch = metadata.getArchitecture().toLowerCase(Locale.ROOT);
        return VARIANTS.contains(arch);
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "qwen4";
    }

    @Override
    public String getModelSystemProperty() {
        return "qwen4.gguf.path";
    }

    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        ArchitectureConfig config = super.getConfig(metadata);

        // Qwen4 GDN always uses sigmoid output gating (the key numerical delta from Qwen3.5's SiLU).
        config.setGdnOutputGateType("sigmoid");

        // Hyper-Connections
        int hcCount = metadata.getArchInt("hyper_connection.count", 1);
        config.setHyperConnectionCount(Math.max(1, hcCount));
        config.setHyperConnectionLowRank(metadata.getArchInt("hyper_connection.low_rank", 0));

        // QSA Sparse Attention Indexer
        int idxHeads = metadata.getArchInt("attention.indexer.head_count", 0);
        int idxHeadDim = metadata.getArchInt("attention.indexer.key_length", 0);
        int idxTopK = metadata.getArchInt("attention.indexer.top_k", 0);
        int idxKpool = metadata.getArchInt("attention.indexer.kpool", 0);
        if (idxKpool <= 0) {
            List<Integer> compressRatios = metadata.getArchIntList("attention.compress_ratios");
            for (int r : compressRatios) {
                if (r > 0) {
                    idxKpool = r;
                    break;
                }
            }
        }
        config.setIndexerNumHeads(idxHeads);
        config.setIndexerKvHeads(1);
        config.setIndexerHeadDim(idxHeadDim);
        config.setIndexerBudget(idxTopK);
        config.setIndexerCompressRatio(idxKpool);

        // Per-Layer Embedding (PLE / Engram)
        List<Integer> pleLayers = metadata.getArchIntList("ple.layers");
        if (!pleLayers.isEmpty()) {
            config.setPleLayerIds(new ArrayList<>(pleLayers));
        }
        int pleNgramSize = metadata.getArchInt("ple.ngram_size", 3);
        int pleHeadsPerNgram = metadata.getArchInt("ple.heads_per_ngram", 8);
        int pleHeadDim = metadata.getArchInt("embedding_length_per_layer_input", 0);
        int pleTotalHeads = Math.max(1, (pleNgramSize - 1) * pleHeadsPerNgram);
        // GGUF qwen4exp.embedding_length_per_layer_input stores per-head dim (ple_head_dim, e.g. 128);
        // ArchitectureConfig.pleEmbedDim stores the concatenated projection input width (totalHeads * headDim, e.g. 2048).
        config.setPleEmbedDim(pleHeadDim > 0 ? pleHeadDim * pleTotalHeads : 0);
        config.setPleConvKernelSize(metadata.getArchInt("ple.conv_kernel", 4));
        config.setPleNgramSize(pleNgramSize);
        config.setPleHeadsPerNgram(pleHeadsPerNgram);
        config.setPleEosTokenId(metadata.getArchInt("ple.eos_token_id", 0));
        config.setPleImageTokenId(metadata.getArchInt("ple.image_token_id", 0));
        List<Long> mults = metadata.getArchLongList("ple.layer_multipliers");
        if (!mults.isEmpty()) {
            config.setPleLayerMultipliers(new ArrayList<>(mults));
        }
        List<Long> offsets = metadata.getArchLongList("ple.head_offsets");
        if (!offsets.isEmpty()) {
            config.setPleHeadOffsets(new ArrayList<>(offsets));
        }
        List<Long> vocabs = metadata.getArchLongList("ple.head_vocab_sizes");
        if (!vocabs.isEmpty()) {
            config.setPleHeadVocabSizes(new ArrayList<>(vocabs));
        }

        // M-RoPE dimension sections (e.g. [11, 11, 10])
        List<Integer> ropeSections = metadata.getArchIntList("rope.dimension_sections");
        if (ropeSections.size() >= 3) {
            config.setMropeSection(new int[]{ropeSections.get(0), ropeSections.get(1), ropeSections.get(2)});
        }

        // Routed MoE (optional: dense qwen4 has expert_count == 0)
        int experts = metadata.getExpertCount();
        int expertsPerToken = metadata.getExpertUsedCount();
        if (experts > 0 && expertsPerToken > 0) {
            config.setNumExperts(experts);
            config.setNumExpertsPerToken(expertsPerToken);
            config.setExpertFeedForwardLength(metadata.getExpertFeedForwardLength());
            config.setSharedIntermediateSize(metadata.getExpertSharedFeedForwardLength());
            config.setExpertWeightsNorm(true);
            config.setExpertGatingFunc(ArchitectureConfig.EXPERT_GATING_SOFTMAX);
        }

        return config;
    }

    @Override
    protected int gdnValueHeadOrder(int valueHeads, int keyHeads) {
        return valueHeads != keyHeads ? ArchitectureConfig.GDN_V_HEADS_TILED
                : ArchitectureConfig.GDN_V_HEADS_GROUPED;
    }

    @Override
    protected String getLayerType(ArchitectureConfig config, int layerIdx) {
        String raw = super.getLayerType(config, layerIdx);
        if ("indexed_attention".equals(raw)) {
            return "full_attention";
        }
        return raw;
    }

    private boolean releaseConsumedWeights = false;

    @Override
    protected SDVariable buildFeedForward(SameDiff sd, SDVariable ffnNormed, int layerIdx,
                                          ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype) {
        if (config.getNumExperts() > 0) {
            return RoutedMoeFfn.build(sd, ffnNormed, layerIdx, config, weights, dtype, releaseConsumedWeights);
        }
        return buildSwiGLUFFN(sd, ffnNormed, layerIdx, config, weights, dtype);
    }

    @Override
    public SameDiff buildGraph(SameDiff sd, ArchitectureConfig config,
                               Map<String, INDArray> weights, ConversionOptions options) {
        this.releaseConsumedWeights = options != null && options.isReleaseConsumedWeights();
        try {
            return buildGraphInternal(sd, config, weights, options);
        } finally {
            this.releaseConsumedWeights = false;
        }
    }

    private SameDiff buildGraphInternal(SameDiff sd, ArchitectureConfig config,
                                        Map<String, INDArray> weights, ConversionOptions options) {
        DataType dtype = options.getTargetDataType();
        int hc = Math.max(1, config.getHyperConnectionCount());
        int hiddenSize = config.getHiddenSize();
        int hcDim = hc * hiddenSize;

        log.info("Building Qwen4 graph: {} target layers, {} MTP layers, hidden={}, hc={}, heads={}, kv_heads={}, "
                        + "headDim={}, experts={}/{}, idxHeads={}, pleLayers={}, dtype={}",
                config.getNumLayers(), config.getNumMtpLayers(), hiddenSize, hc,
                config.getNumAttentionHeads(), config.getNumKVHeads(), config.getHeadDimension(),
                config.getNumExperts(), config.getNumExpertsPerToken(),
                config.getIndexerNumHeads(), config.getPleLayerIds(), dtype);

        // Standard inputs matching GenerationPipeline / DecoderInputBuilder contract
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable positionOffset = sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable actualSequenceLength = sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("_causal_mask", DataType.FLOAT, -1, -1, -1, -1);

        int cacheHeads = kvCacheHeads(config);
        int cacheKeyDim = kvCacheKeyDim(config);
        int cacheValueDim = kvCacheValueDim(config);

        Set<Integer> pleLayerSet = new HashSet<>();
        if (config.getPleLayerIds() != null) {
            pleLayerSet.addAll(config.getPleLayerIds());
        }

        Map<Integer, SDVariable> keyCachePlaceholders = new HashMap<>();
        Map<Integer, SDVariable> valueCachePlaceholders = new HashMap<>();
        Map<Integer, SDVariable> qsaKeyCachePlaceholders = new HashMap<>();
        Map<Integer, SDVariable> gdnStatePlaceholders = new HashMap<>();
        Map<Integer, SDVariable> convStatePlaceholders = new HashMap<>();
        Map<Integer, SDVariable> pleConvStatePlaceholders = new HashMap<>();

        for (int layer = 0; layer < config.getNumLayers(); layer++) {
            String layerType = getLayerType(config, layer);
            if (!"linear_attention".equals(layerType)) {
                keyCachePlaceholders.put(layer, sd.placeHolder("past_key_values." + layer + ".key",
                        dtype, -1, -1, cacheHeads, cacheKeyDim));
                valueCachePlaceholders.put(layer, sd.placeHolder("past_key_values." + layer + ".value",
                        dtype, -1, -1, cacheHeads, cacheValueDim));
                if (hasQsaIndexer(config, weights, layer)) {
                    int idxDim = resolveIndexerHeadDim(config, weights, layer);
                    qsaKeyCachePlaceholders.put(layer, sd.placeHolder(QSA_K_CACHE_PREFIX + layer,
                            dtype, -1, -1, idxDim));
                }
            } else {
                gdnStatePlaceholders.put(layer, sd.placeHolder("past_gdn_state." + layer,
                        GGMLDTypePolicy.accumulationType(dtype), -1, -1, -1, -1));
                convStatePlaceholders.put(layer, sd.placeHolder("past_conv_state." + layer,
                        dtype, -1, -1, -1));
            }
            if (pleLayerSet.contains(layer) && hasPleWeights(weights, layer)) {
                pleConvStatePlaceholders.put(layer, sd.placeHolder(PLE_CONV_STATE_PREFIX + layer,
                        dtype, -1, -1, -1));
            }
        }

        // Token embeddings: [vocab_size, hidden_size]
        INDArray tokenEmbedWeight = weights.get("token_embd.weight");
        if (tokenEmbedWeight == null) {
            throw new IllegalStateException("Missing token embedding weights (token_embd.weight)");
        }
        SDVariable tokenEmbed = sd.var("model.embed_tokens.weight", tokenEmbedWeight);
        boolean compactEmbedding = tokenEmbed.dataType() != dtype;
        SDVariable embedded = sd.gather(
                compactEmbedding ? "embedded_storage" : "embedded", tokenEmbed, inputIds, 0);
        embedded = GGMLDTypePolicy.castTo(embedded, "embedded", dtype);

        // Shared PLE n-gram embedding gather (evaluated once for all PLE layers)
        SDVariable pleEmbed = null;
        if (!pleConvStatePlaceholders.isEmpty()) {
            pleEmbed = buildSharedPleEmbedding(sd, config, weights, dtype);
        }

        // Expand initial residual stream to [B, S, hc * D] when hc > 1
        SDVariable hidden;
        if (hc > 1) {
            hidden = sd.tile("hc_init_expand", embedded, 1, 1, hc);
        } else {
            hidden = embedded;
        }

        // Transformer trunk layers
        List<String> outputNames = new ArrayList<>();
        for (int layer = 0; layer < config.getNumLayers(); layer++) {
            if (pleConvStatePlaceholders.containsKey(layer)) {
                hidden = buildPleLayer(sd, hidden, pleEmbed, layer, config, weights, dtype,
                        pleConvStatePlaceholders.get(layer), actualSequenceLength, outputNames);
            }

            hidden = buildQwen4Block(sd, hidden, layer, config, weights, dtype,
                    positionOffset, cachePosition, actualSequenceLength, causalMask,
                    keyCachePlaceholders.get(layer), valueCachePlaceholders.get(layer),
                    qsaKeyCachePlaceholders.get(layer),
                    gdnStatePlaceholders.get(layer), convStatePlaceholders.get(layer),
                    outputNames);

            String layerType = getLayerType(config, layer);
            if (!"linear_attention".equals(layerType)) {
                outputNames.add("k_rope_" + layer);
                outputNames.add("v_heads_" + layer);
            } else {
                outputNames.add("gdn_state_out_" + layer);
                outputNames.add("conv_state_out_" + layer);
                if (config.isExportRecurrentStatePrefixes()) {
                    outputNames.add("gdn_state_prefix_" + layer);
                    outputNames.add("conv_state_prefix_" + layer);
                }
            }
        }

        // Qwen4 MTP consumes the PRE-final-mixer [B, S, hc * D] residual stream
        // (llama.cpp qwen4exp.cpp res->t_h_nextn).
        if (config.getNumMtpLayers() > 0) {
            hidden = sd.identity("target_hidden_states", hidden);
            outputNames.add("target_hidden_states");
        }

        // Final Hyper-Connection mixer collapses [B, S, hc * D] -> [B, S, D]
        SDVariable finalHidden;
        if (hc > 1 && weights.containsKey("output_hc_norm.weight")) {
            HcMixResult headMix = buildHcMix(sd, hidden, "model.output_hc",
                    "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight",
                    null, null, config, weights, dtype);
            finalHidden = headMix.mixed;
        } else {
            finalHidden = buildRMSNorm(sd, hidden, "model.norm", weights, config, dtype);
        }

        INDArray outputWeight = weights.get("output.weight");
        SDVariable lmHead = outputWeight == null
                ? tokenEmbed
                : sd.var("lm_head.weight", outputWeight);
        String lmHeadWeightKey = outputWeight == null ? "token_embd.weight" : "output.weight";

        if (!options.isLastPositionLogitsOnly() || config.getNumMtpLayers() > 0) {
            QuantizedLinear.matMulFloatOutput(
                    sd, "lm_logits", finalHidden, lmHead, weights, lmHeadWeightKey, dtype);
            outputNames.add("lm_logits");
        }

        // Last-position logits [B, 1, vocab_size]
        {
            SDVariable batchSize = sd.sizeAt(finalHidden, 0);
            SDVariable hiddenDim = sd.sizeAt(finalHidden, 2);
            SDVariable one = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
            SDVariable actualLast = actualSequenceLength.sub(one);
            SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
            SDVariable beginVec = sd.stack("lm_last_begin", 0, zero, actualLast, zero);
            SDVariable sizeVec = sd.stack("lm_last_size", 0, batchSize, one, hiddenDim);
            SDVariable hiddenLast = sd.slice("hidden_last", finalHidden, beginVec, sizeVec);
            QuantizedLinear.matMulFloatOutput(
                    sd, "lm_logits_last", hiddenLast, lmHead, weights, lmHeadWeightKey, dtype);
            outputNames.add("lm_logits_last");
        }

        if (config.getNumMtpLayers() > 0) {
            buildMtpBranch(sd, config, weights, dtype, tokenEmbed, lmHead, outputNames);
        }

        sd.setOutputs(outputNames);
        return sd;
    }

    @Override
    protected MtpPredictorStrategy mtpStrategy(ArchitectureConfig config) {
        return new Qwen4MtpStrategy(this);
    }

    @Override
    protected void buildMtpBranch(SameDiff sd, ArchitectureConfig config,
                                  Map<String, INDArray> weights, DataType dtype,
                                  SDVariable tokenEmbed, SDVariable lmHead, List<String> outputNames) {
        if (config.getNumMtpLayers() != 1) {
            throw new IllegalStateException("Qwen4 native MTP requires exactly 1 predictor layer, found "
                    + config.getNumMtpLayers());
        }
        int layerIdx = config.getNumLayers();
        Qwen4MtpStrategy strategy = new Qwen4MtpStrategy(this);
        strategy.validateWeights(config, weights, layerIdx);

        int hc = Math.max(1, config.getHyperConnectionCount());
        int hiddenSize = config.getHiddenSize();
        int hcDim = hc * hiddenSize;
        String prefix = "blk." + layerIdx;
        String nextnPrefix = prefix + ".nextn";

        SDVariable inputIds = sd.placeHolder("mtp_input_ids", DataType.INT64, -1, -1);
        SDVariable targetHidden = sd.placeHolder("mtp_target_hidden_states", dtype, -1, -1, hcDim);
        SDVariable positionOffset = sd.placeHolder("mtp_position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("mtp_cache_position", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("mtp_causal_mask", DataType.FLOAT, -1, -1, -1, -1);
        SDVariable keyCache = sd.placeHolder("mtp_past_key_values.0.key",
                dtype, -1, -1, strategy.kvHeads(config), strategy.keyDim(config));
        SDVariable valueCache = sd.placeHolder("mtp_past_key_values.0.value",
                dtype, -1, -1, strategy.kvHeads(config), strategy.valueDim(config));
        SDVariable qsaKeyCache = null;
        if (hasQsaIndexer(config, weights, layerIdx)) {
            int idxDim = resolveIndexerHeadDim(config, weights, layerIdx);
            qsaKeyCache = sd.placeHolder("mtp_past_qsa_k_cache", dtype, -1, -1, idxDim);
        }

        // Token embedding
        SDVariable embTable = tokenEmbed;
        String nextnEmbKey = nextnPrefix + ".embed_tokens.weight";
        if (weights.containsKey(nextnEmbKey)) {
            embTable = sd.var("mtp.embed_tokens.weight", weights.get(nextnEmbKey));
        }
        SDVariable tokenHidden = sd.gather(
                embTable.dataType() != dtype ? "mtp_embedded_storage" : "mtp_embedded", embTable, inputIds, 0);
        tokenHidden = GGMLDTypePolicy.castTo(tokenHidden, "mtp_embedded", dtype);

        // Full-width hnorm on [B, S, hc * D] and enorm on [B, S, D]
        SDVariable eNorm = buildRMSNorm(sd, tokenHidden, "mtp.enorm",
                nextnPrefix + ".enorm", weights, config, dtype);
        SDVariable hNorm = buildRMSNorm(sd, targetHidden, "mtp.hnorm",
                nextnPrefix + ".hnorm", weights, config, dtype);

        SDVariable predictorInput;
        String ehKey = nextnPrefix + ".eh_proj.weight";
        SDVariable wEh = sd.var("mtp.eh_proj.weight", weights.get(ehKey));
        if (hc > 1) {
            SDVariable batchSize = sd.sizeAt(tokenHidden, 0);
            SDVariable seqLen = sd.sizeAt(tokenHidden, 1);
            SDVariable hcConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hc));
            SDVariable dConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hiddenSize));
            SDVariable oneConst = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
            SDVariable hcDimConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hcDim));

            SDVariable h4d = sd.reshape("mtp_hnorm_4d", hNorm,
                    sd.stack(0, batchSize, seqLen, hcConst, dConst));
            SDVariable e4d = sd.tile("mtp_enorm_4d",
                    sd.reshape("mtp_enorm_1", eNorm, sd.stack(0, batchSize, seqLen, oneConst, dConst)),
                    1, 1, hc, 1);
            SDVariable ehIn = sd.concat("mtp_eh_concat", -1, e4d, h4d); // [B, S, hc, 2*D]
            // ggml_qmatmul requires rank 2 or 3 activations; collapse [B, S, hc, 2*D] -> [B, S*hc, 2*D]
            // (zero-copy C-order reshape) before the quantized projection, then restore [B, S, hc*D].
            SDVariable twoDConst = sd.constant(Nd4j.scalar(DataType.INT64, 2L * hiddenSize));
            SDVariable ehFlat = sd.reshape("mtp_eh_concat_3d", ehIn,
                    sd.stack(0, batchSize, sd.math.mul("mtp_eh_seq_hc", seqLen, hcConst), twoDConst));
            SDVariable projected3d = QuantizedLinear.matMul(
                    sd, "mtp_eh_proj_3d", ehFlat, wEh, weights, ehKey, dtype); // [B, S*hc, D]
            predictorInput = sd.reshape("mtp_eh_projected", projected3d,
                    sd.stack(0, batchSize, seqLen, hcDimConst));
        } else {
            SDVariable fused = sd.concat("mtp_embedding_hidden_concat", -1, eNorm, hNorm);
            predictorInput = QuantizedLinear.matMul(
                    sd, "mtp_eh_projected", fused, wEh, weights, ehKey, dtype);
        }

        // Run predictor block (full/QSA attention + MoE/dense FFN)
        SDVariable predictorHidden = buildQwen4Block(sd, predictorInput, layerIdx, config, weights, dtype,
                positionOffset, cachePosition, null, causalMask,
                keyCache, valueCache, qsaKeyCache, null, null, outputNames);

        // Chained drafting carries the pre-head-mixer [B, S, hc * D] residual
        predictorHidden = sd.identity("mtp_hidden_states", predictorHidden);

        SDVariable headMixed;
        if (hc > 1) {
            String headNormKey = weights.containsKey(nextnPrefix + ".hc_head_norm.weight")
                    ? nextnPrefix + ".hc_head_norm.weight" : "output_hc_norm.weight";
            String headDownKey = weights.containsKey(nextnPrefix + ".hc_head_down.weight")
                    ? nextnPrefix + ".hc_head_down.weight" : "output_hc_down.weight";
            String headUpKey = weights.containsKey(nextnPrefix + ".hc_head_up.weight")
                    ? nextnPrefix + ".hc_head_up.weight" : "output_hc_up.weight";
            headMixed = buildHcMix(sd, predictorHidden, "mtp.hc_head",
                    headNormKey, headDownKey, headUpKey, null, null, config, weights, dtype).mixed;
        } else {
            String headNormKey = weights.containsKey(nextnPrefix + ".shared_head_norm.weight")
                    ? nextnPrefix + ".shared_head_norm" : "output_norm";
            headMixed = buildRMSNorm(sd, predictorHidden, "mtp.shared_head.norm",
                    headNormKey, weights, config, dtype);
        }

        SDVariable head = lmHead;
        String headWeightName = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        String sharedHeadKey = nextnPrefix + ".shared_head_head.weight";
        if (weights.containsKey(sharedHeadKey)) {
            head = sd.var("mtp.shared_head.head.weight", weights.get(sharedHeadKey));
            headWeightName = sharedHeadKey;
        }
        QuantizedLinear.matMulFloatOutput(sd, "mtp_logits", headMixed, head, weights, headWeightName, dtype);

        SDVariable keyStates = sd.getVariable("k_rope_" + layerIdx);
        SDVariable valueStates = sd.getVariable("v_heads_" + layerIdx);
        if (keyStates == null || valueStates == null) {
            throw new IllegalStateException("Qwen4 MTP predictor did not produce attention K/V states");
        }
        sd.identity("mtp_key_states", keyStates);
        sd.identity("mtp_value_states", valueStates);
        outputNames.add("mtp_key_states");
        outputNames.add("mtp_value_states");
        outputNames.add("mtp_hidden_states");
        outputNames.add("mtp_logits");
    }

    // ========================================================================
    // Qwen4 Decoder Block (Hyper-Connections + GDN / QSA + MoE/Dense FFN)
    // ========================================================================

    private SDVariable buildQwen4Block(SameDiff sd, SDVariable residual, int layerIdx,
                                       ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
                                       SDVariable positionOffset, SDVariable cachePosition,
                                       SDVariable actualSequenceLength, SDVariable causalMask,
                                       SDVariable keyCache, SDVariable valueCache, SDVariable qsaKeyCache,
                                       SDVariable gdnStateIn, SDVariable convStateIn,
                                       List<String> outputNames) {
        int hc = Math.max(1, config.getHyperConnectionCount());
        String prefix = "blk." + layerIdx;
        String layerType = layerIdx >= config.getNumLayers()
                ? "full_attention"
                : getLayerType(config, layerIdx);

        // 1. Attention sublayer (wrapped in HC mix/combine when hc > 1)
        SDVariable postAttn;
        if (hc > 1 && weights.containsKey(prefix + ".hc_attn_norm.weight")) {
            HcMixResult attnMix = buildHcMix(sd, residual, "model.layers." + layerIdx + ".hc_attn",
                    prefix + ".hc_attn_norm.weight",
                    prefix + ".hc_attn_down.weight",
                    prefix + ".hc_attn_up.weight",
                    prefix + ".hc_attn_inject.weight",
                    prefix + ".hc_attn_down_inject.weight",
                    config, weights, dtype);
            SDVariable attnOut = buildQwen4Attention(sd, attnMix.mixed, layerIdx, layerType, config, weights, dtype,
                    positionOffset, cachePosition, actualSequenceLength, causalMask,
                    keyCache, valueCache, qsaKeyCache, gdnStateIn, convStateIn, outputNames);
            postAttn = buildHcCombine(sd, residual, attnOut, attnMix.inject,
                    "post_attn_" + layerIdx, config, dtype);
        } else {
            SDVariable normed = buildRMSNorm(sd, residual,
                    "model.layers." + layerIdx + ".input_layernorm",
                    prefix + ".attn_norm", weights, config, dtype);
            SDVariable attnOut = buildQwen4Attention(sd, normed, layerIdx, layerType, config, weights, dtype,
                    positionOffset, cachePosition, actualSequenceLength, causalMask,
                    keyCache, valueCache, qsaKeyCache, gdnStateIn, convStateIn, outputNames);
            postAttn = residual.add("post_attn_" + layerIdx, attnOut);
        }

        // 2. FFN sublayer (wrapped in HC mix/combine when hc > 1)
        if (hc > 1 && weights.containsKey(prefix + ".hc_ffn_norm.weight")) {
            HcMixResult ffnMix = buildHcMix(sd, postAttn, "model.layers." + layerIdx + ".hc_ffn",
                    prefix + ".hc_ffn_norm.weight",
                    prefix + ".hc_ffn_down.weight",
                    prefix + ".hc_ffn_up.weight",
                    prefix + ".hc_ffn_inject.weight",
                    prefix + ".hc_ffn_down_inject.weight",
                    config, weights, dtype);
            SDVariable ffnOut = buildFeedForward(sd, ffnMix.mixed, layerIdx, config, weights, dtype);
            return buildHcCombine(sd, postAttn, ffnOut, ffnMix.inject,
                    "layer_out_" + layerIdx, config, dtype);
        } else {
            String postAttnNormKey = weights.containsKey(prefix + ".post_attention_norm.weight")
                    ? prefix + ".post_attention_norm"
                    : prefix + ".ffn_norm";
            SDVariable ffnNormed = buildRMSNorm(sd, postAttn,
                    "model.layers." + layerIdx + ".post_attention_layernorm",
                    postAttnNormKey, weights, config, dtype);
            SDVariable ffnOut = buildFeedForward(sd, ffnNormed, layerIdx, config, weights, dtype);
            return postAttn.add("layer_out_" + layerIdx, ffnOut);
        }
    }

    private SDVariable buildQwen4Attention(SameDiff sd, SDVariable input, int layerIdx, String layerType,
                                           ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
                                           SDVariable positionOffset, SDVariable cachePosition,
                                           SDVariable actualSequenceLength, SDVariable causalMask,
                                           SDVariable keyCache, SDVariable valueCache, SDVariable qsaKeyCache,
                                           SDVariable gdnStateIn, SDVariable convStateIn,
                                           List<String> outputNames) {
        if ("linear_attention".equals(layerType)) {
            return buildGDNAttention(sd, input, layerIdx, config, weights, dtype,
                    gdnStateIn, convStateIn, actualSequenceLength);
        }
        if (qsaKeyCache != null && hasQsaIndexer(config, weights, layerIdx)) {
            return buildQsaAttention(sd, input, layerIdx, config, weights, dtype,
                    positionOffset, cachePosition, causalMask, keyCache, valueCache, qsaKeyCache, outputNames);
        }
        return buildGatedAttention(sd, input, layerIdx, config, weights, dtype,
                positionOffset, cachePosition, causalMask, keyCache, valueCache);
    }

    // ========================================================================
    // Hyper-Connections (Grouped RMSNorm, Pre-Sublayer Mix, Post-Sublayer Combine)
    // ========================================================================

    private static final class HcMixResult {
        final SDVariable mixed;
        final SDVariable inject;

        HcMixResult(SDVariable mixed, SDVariable inject) {
            this.mixed = mixed;
            this.inject = inject;
        }
    }

    /**
     * Grouped RMSNorm over {@code [B, S, hc * D]} reshaped to {@code [B, S, hc, D]}:
     * normalizes along the last axis {@code D} in FP32 and scales each stream with {@code w[hc, D]}.
     * Returns {@code [B, S, hc, D]} in FP32 accumulation dtype.
     */
    protected SDVariable buildGroupedRmsNorm4d(SameDiff sd, SDVariable xFlat, String namePrefix,
                                               String weightKey, Map<String, INDArray> weights,
                                               int hc, int hiddenSize, double eps) {
        INDArray wArr = weights.get(weightKey);
        if (wArr == null) {
            throw new IllegalStateException("Missing grouped RMSNorm weight: " + weightKey);
        }
        if (wArr.length() != (long) hc * hiddenSize) {
            throw new IllegalArgumentException("Grouped RMSNorm weight " + weightKey
                    + " has " + wArr.length() + " elements, expected " + ((long) hc * hiddenSize));
        }
        SDVariable batchSize = sd.sizeAt(xFlat, 0);
        SDVariable seqLen = sd.sizeAt(xFlat, 1);
        SDVariable hcConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hc));
        SDVariable dConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hiddenSize));

        SDVariable x4d = sd.reshape(namePrefix + "_4d", xFlat, sd.stack(0, batchSize, seqLen, hcConst, dConst));
        SDVariable x4dAccum = GGMLDTypePolicy.castForAccumulation(x4d, namePrefix + "_accum");

        String unitGammaName = "shared_rms_unit_gamma_" + hiddenSize;
        SDVariable unitGamma = sd.hasVariable(unitGammaName)
                ? sd.getVariable(unitGammaName)
                : sd.constant(unitGammaName, Nd4j.ones(DataType.FLOAT, hiddenSize));
        SDVariable normed = sd.nn().rmsNorm(namePrefix + "_unit", x4dAccum, unitGamma, eps);

        INDArray wReshaped = wArr.reshape(1, 1, hc, hiddenSize);
        SDVariable wVar = sd.var(namePrefix + ".weight", wReshaped);
        SDVariable wAccum = GGMLDTypePolicy.castForAccumulation(wVar, namePrefix + "_w_accum");
        return normed.mul(namePrefix + "_scaled", wAccum);
    }

    private HcMixResult buildHcMix(SameDiff sd, SDVariable xFlat, String namePrefix,
                                   String normKey, String downKey, String upKey,
                                   String injectKey, String downInjectKey,
                                   ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype) {
        int hc = Math.max(1, config.getHyperConnectionCount());
        int hiddenSize = config.getHiddenSize();
        int hcDim = hc * hiddenSize;

        SDVariable xn4dAccum = buildGroupedRmsNorm4d(sd, xFlat, namePrefix + "_norm",
                normKey, weights, hc, hiddenSize, config.getLayerNormEpsilon());

        SDVariable batchSize = sd.sizeAt(xFlat, 0);
        SDVariable seqLen = sd.sizeAt(xFlat, 1);
        SDVariable hcConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hc));
        SDVariable dConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hiddenSize));
        SDVariable hcDimConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hcDim));

        SDVariable xnFlatAccum = sd.reshape(namePrefix + "_xn_flat_accum", xn4dAccum,
                sd.stack(0, batchSize, seqLen, hcDimConst));
        SDVariable xnFlat = GGMLDTypePolicy.castTo(xnFlatAccum, namePrefix + "_xn_flat", dtype);

        double invHc = 1.0 / (double) hc;
        SDVariable lo;
        SDVariable inject = null;

        INDArray wDownInject = downInjectKey != null ? weights.get(downInjectKey) : null;
        if (wDownInject != null) {
            int totalOut = QuantizedLinear.logicalOutputDim(weights, downInjectKey, wDownInject);
            int loDim = totalOut - hc;
            if (loDim <= 0) {
                throw new IllegalStateException("Malformed fused " + downInjectKey
                        + ": output dim " + totalOut + " <= hc=" + hc);
            }
            SDVariable wVar = sd.var(namePrefix + ".down_inject.weight", wDownInject);
            SDVariable loInj = QuantizedLinear.matMulFloatOutput(
                    sd, namePrefix + "_down_inject_raw", xnFlat, wVar, weights, downInjectKey, dtype);
            loInj = loInj.mul(namePrefix + "_down_inject_scaled", invHc);
            lo = loInj.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, loDim));
            sd.updateVariableNameAndReference(lo, namePrefix + "_lo_raw");
            inject = loInj.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(loDim, totalOut));
            sd.updateVariableNameAndReference(inject, namePrefix + "_inject");
        } else {
            INDArray wDown = weights.get(downKey);
            if (wDown == null) {
                throw new IllegalStateException("Missing HC down weight: " + downKey);
            }
            SDVariable wDownVar = sd.var(namePrefix + ".down.weight", wDown);
            lo = QuantizedLinear.matMulFloatOutput(
                    sd, namePrefix + "_lo_raw", xnFlat, wDownVar, weights, downKey, dtype);
            lo = lo.mul(namePrefix + "_lo_scaled", invHc);

            INDArray wInject = injectKey != null ? weights.get(injectKey) : null;
            if (wInject != null) {
                SDVariable wInjectVar = sd.var(namePrefix + ".inject.weight", wInject);
                inject = QuantizedLinear.matMulFloatOutput(
                        sd, namePrefix + "_inject_raw", xnFlat, wInjectVar, weights, injectKey, dtype);
                inject = inject.mul(namePrefix + "_inject", invHc);
            }
        }

        SDVariable loAct = sd.nn.swish(namePrefix + "_lo_silu", lo);
        SDVariable loActDtype = GGMLDTypePolicy.castTo(loAct, namePrefix + "_lo_cast", dtype);

        INDArray wUp = weights.get(upKey);
        if (wUp == null) {
            throw new IllegalStateException("Missing HC up weight: " + upKey);
        }
        SDVariable wUpVar = sd.var(namePrefix + ".up.weight", wUp);
        SDVariable gateFlat = QuantizedLinear.matMulFloatOutput(
                sd, namePrefix + "_gate_raw", loActDtype, wUpVar, weights, upKey, dtype);
        SDVariable gateSig = sd.nn.sigmoid(namePrefix + "_gate_sig", gateFlat);
        SDVariable gate4d = sd.reshape(namePrefix + "_gate_4d", gateSig,
                sd.stack(0, batchSize, seqLen, hcConst, dConst));

        SDVariable mixedAccum = xn4dAccum.mul(namePrefix + "_gated_4d", gate4d)
                .mean(namePrefix + "_mixed_accum", false, 2);
        SDVariable mixed = GGMLDTypePolicy.castTo(mixedAccum, namePrefix + "_mixed", dtype);
        return new HcMixResult(mixed, inject);
    }

    private SDVariable buildHcCombine(SameDiff sd, SDVariable residualFlat, SDVariable blockOut,
                                      SDVariable inject, String outName,
                                      ArchitectureConfig config, DataType dtype) {
        int hc = Math.max(1, config.getHyperConnectionCount());
        int hiddenSize = config.getHiddenSize();
        int hcDim = hc * hiddenSize;

        SDVariable batchSize = sd.sizeAt(residualFlat, 0);
        SDVariable seqLen = sd.sizeAt(residualFlat, 1);
        SDVariable hcConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hc));
        SDVariable oneConst = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable dConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hiddenSize));
        SDVariable hcDimConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hcDim));

        SDVariable res4d = GGMLDTypePolicy.castForAccumulation(
                sd.reshape(outName + "_res_4d", residualFlat, sd.stack(0, batchSize, seqLen, hcConst, dConst)),
                outName + "_res_accum");
        SDVariable block4d = GGMLDTypePolicy.castForAccumulation(
                sd.reshape(outName + "_blk_4d", blockOut, sd.stack(0, batchSize, seqLen, oneConst, dConst)),
                outName + "_blk_accum");

        SDVariable delta;
        if (inject != null) {
            SDVariable w = sd.nn.sigmoid(outName + "_inj_sig", inject).mul(outName + "_inj_scale", 2.0);
            SDVariable w4d = sd.reshape(outName + "_inj_4d", w,
                    sd.stack(0, batchSize, seqLen, hcConst, oneConst));
            delta = block4d.mul(outName + "_scaled_blk", w4d);
        } else {
            delta = block4d;
        }
        SDVariable combined4d = res4d.add(outName + "_add_4d", delta);
        SDVariable combinedFlat = sd.reshape(outName + "_flat_accum", combined4d,
                sd.stack(0, batchSize, seqLen, hcDimConst));
        return GGMLDTypePolicy.castTo(combinedFlat, outName, dtype);
    }

    // ========================================================================
    // Per-Layer Embedding (PLE / Engram) with Dilated Causal Conv1d
    // ========================================================================

    private boolean hasPleWeights(Map<String, INDArray> weights, int layerIdx) {
        String prefix = "blk." + layerIdx;
        return weights.containsKey("per_layer_token_embd.weight")
                && weights.containsKey(prefix + ".ple_key.weight")
                && weights.containsKey(prefix + ".ple_value.weight")
                && weights.containsKey(prefix + ".ple_conv1d.weight");
    }

    private SDVariable buildSharedPleEmbedding(SameDiff sd, ArchitectureConfig config,
                                               Map<String, INDArray> weights, DataType dtype) {
        int ngramSize = config.getPleNgramSize() > 0 ? config.getPleNgramSize() : 3;
        int headsPerNgram = config.getPleHeadsPerNgram() > 0 ? config.getPleHeadsPerNgram() : 8;
        int totalHeads = (ngramSize - 1) * headsPerNgram;

        INDArray pleTable = weights.get("per_layer_token_embd.weight");
        if (pleTable == null) {
            throw new IllegalStateException("Missing per_layer_token_embd.weight for PLE layers");
        }
        INDArray pleQMeta = weights.get("per_layer_token_embd.weight.__q__");
        long headDim = pleQMeta != null ? pleQMeta.getLong(2) : pleTable.size(1);
        long pleEmbedDim = headDim * totalHeads;

        // Embed lightweight PLE hasher config constants inside the SameDiff graph so staged .sdz
        // archives carry their exact n-gram hashing parameters without external sidecar files.
        Qwen4PleHasher pleHasher = Qwen4PleHasher.fromConfig(config);
        sd.constant("qwen4_ple_meta", Nd4j.createFromArray(new long[]{
                pleHasher.getNgramSize(), pleHasher.getHeadsPerNgram(), pleHasher.getEosTokenId()}));
        sd.constant("qwen4_ple_multipliers", Nd4j.createFromArray(pleHasher.getMultipliers()));
        sd.constant("qwen4_ple_head_offsets", Nd4j.createFromArray(pleHasher.getHeadOffsets()));
        sd.constant("qwen4_ple_head_vocab_sizes", Nd4j.createFromArray(pleHasher.getHeadVocabSizes()));

        SDVariable pleNgramIds = sd.placeHolder(PLE_NGRAM_IDS_INPUT, DataType.INT64, -1, -1, totalHeads);
        SDVariable pleTableVar = sd.var("model.per_layer_token_embd.weight", pleTable);

        SDVariable gathered;
        if (pleQMeta != null) {
            int quantType = (int) pleQMeta.getLong(0);
            SDVariable gatheredRaw = sd.gather("ple_emb_gathered_raw", pleTableVar, pleNgramIds, 0);
            gathered = new GGMLDequantize(sd, gatheredRaw, quantType, dtype).outputVariable();
        } else {
            gathered = sd.gather("ple_emb_gathered", pleTableVar, pleNgramIds, 0);
            gathered = GGMLDTypePolicy.castTo(gathered, "ple_emb_cast", dtype);
        }

        INDArray scaleArr = weights.get("per_layer_token_embd.scale");
        if (scaleArr != null) {
            double scaleVal = scaleArr.getDouble(0);
            gathered = gathered.mul("ple_emb_scaled", scaleVal);
        }

        SDVariable batchSize = sd.sizeAt(pleNgramIds, 0);
        SDVariable seqLen = sd.sizeAt(pleNgramIds, 1);
        SDVariable dimConst = sd.constant(Nd4j.scalar(DataType.INT64, pleEmbedDim));
        return sd.reshape("ple_emb_flat", gathered, sd.stack(0, batchSize, seqLen, dimConst));
    }

    private SDVariable buildPleLayer(SameDiff sd, SDVariable hiddenFlat, SDVariable pleEmb, int layerIdx,
                                     ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
                                     SDVariable pleConvStateIn, SDVariable actualSequenceLength,
                                     List<String> outputNames) {
        int hc = Math.max(1, config.getHyperConnectionCount());
        int hiddenSize = config.getHiddenSize();
        int hcDim = hc * hiddenSize;
        int dilation = config.getPleNgramSize() > 0 ? config.getPleNgramSize() : 3;
        String prefix = "blk." + layerIdx;
        String plePrefix = "model.layers." + layerIdx + ".ple.";

        String keyWName = prefix + ".ple_key.weight";
        String valWName = prefix + ".ple_value.weight";
        SDVariable wKey = sd.var(plePrefix + "key.weight", weights.get(keyWName));
        SDVariable wVal = sd.var(plePrefix + "value.weight", weights.get(valWName));

        SDVariable keyRaw = QuantizedLinear.matMul(sd, "ple_key_proj_" + layerIdx, pleEmb, wKey, weights, keyWName, dtype);
        SDVariable valRaw = QuantizedLinear.matMulFloatOutput(sd, "ple_val_proj_" + layerIdx, pleEmb, wVal, weights, valWName, dtype);

        SDVariable key4d = buildGroupedRmsNorm4d(sd, keyRaw, plePrefix + "norm_key",
                prefix + ".ple_norm_key.weight", weights, hc, hiddenSize, config.getLayerNormEpsilon());
        SDVariable query4d = buildGroupedRmsNorm4d(sd, hiddenFlat, plePrefix + "norm_query",
                prefix + ".ple_norm_query.weight", weights, hc, hiddenSize, config.getLayerNormEpsilon());

        // Per-stream dot product, signed sqrt(clamp(|s|, 1e-6)), sigmoid
        SDVariable s = key4d.mul("ple_kq_prod_" + layerIdx, query4d)
                .sum("ple_kq_sum_" + layerIdx, true, -1)
                .mul("ple_kq_scale_" + layerIdx, 1.0 / Math.sqrt((double) hiddenSize)); // [B, S, hc, 1]
        SDVariable epsConst = sd.constant(Nd4j.scalar(DataType.FLOAT, 1e-6f));
        SDVariable mag = sd.math.sqrt("ple_gate_mag_" + layerIdx,
                sd.math.max("ple_gate_abs_clamp_" + layerIdx, sd.math.abs(s), epsConst));
        SDVariable gate = sd.nn.sigmoid("ple_gate_" + layerIdx,
                sd.math.sign(s).mul("ple_gate_signed_" + layerIdx, mag)); // [B, S, hc, 1]

        SDVariable batchSize = sd.sizeAt(hiddenFlat, 0);
        SDVariable seqLen = sd.sizeAt(hiddenFlat, 1);
        SDVariable oneConst = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable dConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hiddenSize));
        SDVariable hcDimConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) hcDim));

        SDVariable val4d = sd.reshape("ple_val_4d_" + layerIdx, valRaw,
                sd.stack(0, batchSize, seqLen, oneConst, dConst));
        SDVariable gated4d = val4d.mul("ple_gated_4d_" + layerIdx, gate); // [B, S, hc, D]
        SDVariable gatedFlatAccum = sd.reshape("ple_gated_flat_accum_" + layerIdx, gated4d,
                sd.stack(0, batchSize, seqLen, hcDimConst));
        SDVariable gatedFlat = GGMLDTypePolicy.castTo(gatedFlatAccum, "ple_gated_flat_" + layerIdx, dtype);

        // Grouped RMSNorm before dilated causal depthwise Conv1d
        SDVariable normConv4d = buildGroupedRmsNorm4d(sd, gatedFlat, plePrefix + "norm_conv",
                prefix + ".ple_norm_conv.weight", weights, hc, hiddenSize, config.getLayerNormEpsilon());
        SDVariable convIn = GGMLDTypePolicy.castTo(
                sd.reshape("ple_conv_in_accum_" + layerIdx, normConv4d, sd.stack(0, batchSize, seqLen, hcDimConst)),
                "ple_conv_in_" + layerIdx, dtype);

        INDArray wConvArr = weights.get(prefix + ".ple_conv1d.weight");
        if (wConvArr != null && wConvArr.dataType() != dtype) {
            wConvArr = wConvArr.castTo(dtype);
        }
        SDVariable wConv = sd.var(plePrefix + "conv1d.weight", wConvArr);
        SDVariable convOut;
        if (config.isExportRecurrentStatePrefixes()) {
            SDVariable[] res = new CausalConv1dWithPrefix(
                    sd, convIn, wConv, null, pleConvStateIn, actualSequenceLength, 1, 0, dilation)
                    .outputVariables();
            convOut = sd.updateVariableNameAndReference(res[0], "ple_conv_out_" + layerIdx);
            sd.updateVariableNameAndReference(res[1], PLE_CONV_STATE_OUT_PREFIX + layerIdx);
            sd.updateVariableNameAndReference(res[2], PLE_CONV_STATE_CHECKPOINT_PREFIX + layerIdx);
            outputNames.add(PLE_CONV_STATE_OUT_PREFIX + layerIdx);
            outputNames.add(PLE_CONV_STATE_CHECKPOINT_PREFIX + layerIdx);
        } else {
            SDVariable[] res = new CausalConv1d(
                    sd, convIn, wConv, null, pleConvStateIn, actualSequenceLength, 1, 0, dilation)
                    .outputVariables();
            convOut = sd.updateVariableNameAndReference(res[0], "ple_conv_out_" + layerIdx);
            sd.updateVariableNameAndReference(res[1], PLE_CONV_STATE_OUT_PREFIX + layerIdx);
            outputNames.add(PLE_CONV_STATE_OUT_PREFIX + layerIdx);
        }

        return hiddenFlat.add("ple_out_" + layerIdx, gatedFlat.add("ple_delta_" + layerIdx, convOut));
    }

    // ========================================================================
    // QSA Sparse Attention (Gated Q/K/V + Compressed-Key Block Indexer)
    // ========================================================================

    private boolean hasQsaIndexer(ArchitectureConfig config, Map<String, INDArray> weights, int layerIdx) {
        if (config.getIndexerNumHeads() <= 0) {
            return false;
        }
        String prefix = "blk." + layerIdx;
        return weights.containsKey(prefix + ".indexer.q_proj.weight")
                && weights.containsKey(prefix + ".indexer.k_proj.weight");
    }

    private int resolveIndexerHeadDim(ArchitectureConfig config, Map<String, INDArray> weights, int layerIdx) {
        if (config.getIndexerHeadDim() > 0) {
            return config.getIndexerHeadDim();
        }
        String kKey = "blk." + layerIdx + ".indexer.k_proj.weight";
        INDArray wK = weights.get(kKey);
        if (wK != null) {
            return QuantizedLinear.logicalOutputDim(weights, kKey, wK);
        }
        return 128;
    }

    private SDVariable buildQsaAttention(SameDiff sd, SDVariable input, int layerIdx,
                                         ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
                                         SDVariable positionOffset, SDVariable cachePosition,
                                         SDVariable causalMask, SDVariable keyCache, SDVariable valueCache,
                                         SDVariable qsaKeyCache, List<String> outputNames) {
        String prefix = "blk." + layerIdx;
        int numHeads = config.getNumAttentionHeads();
        int headDim = config.getHeadDimension();

        INDArray qWeight = weights.get(prefix + ".attn_q.weight");
        INDArray kWeight = weights.get(prefix + ".attn_k.weight");
        INDArray vWeight = weights.get(prefix + ".attn_v.weight");
        INDArray oWeight = weights.get(prefix + ".attn_output.weight");
        INDArray qNormWeight = weights.get(prefix + ".attn_q_norm.weight");
        INDArray kNormWeight = weights.get(prefix + ".attn_k_norm.weight");

        if (qWeight == null || kWeight == null || vWeight == null || oWeight == null) {
            throw new IllegalStateException("Missing QSA attention weights for layer " + layerIdx);
        }

        int qOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_q.weight", qWeight);
        int attnDim = numHeads * headDim;
        boolean hasOutputGate = (qOutDim == 2 * attnDim);

        String attnPrefix = "model.layers." + layerIdx + ".self_attn.";
        SDVariable wq = sd.var(attnPrefix + "q_proj.weight", qWeight);
        SDVariable wk = sd.var(attnPrefix + "k_proj.weight", kWeight);
        SDVariable wv = sd.var(attnPrefix + "v_proj.weight", vWeight);
        SDVariable wo = sd.var(attnPrefix + "o_proj.weight", oWeight);

        SDVariable qFull = QuantizedLinear.matMul(sd, "q_full_" + layerIdx, input, wq, weights, prefix + ".attn_q.weight", dtype);
        SDVariable k = QuantizedLinear.matMul(sd, "k_" + layerIdx, input, wk, weights, prefix + ".attn_k.weight", dtype);
        SDVariable v = QuantizedLinear.matMul(sd, "v_" + layerIdx, input, wv, weights, prefix + ".attn_v.weight", dtype);

        SDVariable q;
        SDVariable gate = null;
        if (hasOutputGate) {
            SDVariable qgShapeVar = sharedShapeVector(sd, input, layerIdx, config, numHeads, headDim * 2L);
            SDVariable qgReshaped = sd.reshape("qg_reshaped_" + layerIdx, qFull, qgShapeVar);
            q = qgReshaped.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.interval(0, headDim));
            sd.updateVariableNameAndReference(q, "q_" + layerIdx);
            SDVariable gatePerHead = qgReshaped.get(SDIndex.all(), SDIndex.all(), SDIndex.all(),
                    SDIndex.interval(headDim, headDim * 2));
            SDVariable gateShapeVar = sharedShapeVector(sd, input, layerIdx, config, attnDim);
            gate = sd.reshape("attn_gate_" + layerIdx, gatePerHead, gateShapeVar);
        } else {
            SDVariable qShapeVar = sharedShapeVector(sd, input, layerIdx, config, numHeads, headDim);
            q = sd.reshape("q_" + layerIdx, qFull, qShapeVar);
        }

        int kOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_k.weight", kWeight);
        int vOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_v.weight", vWeight);
        int actualKHeads = kOutDim / headDim;
        int actualVHeads = vOutDim / headDim;

        SDVariable kShapeVar = sharedShapeVector(sd, input, layerIdx, config, actualKHeads, headDim);
        SDVariable vShapeVar = sharedShapeVector(sd, input, layerIdx, config, actualVHeads, headDim);
        k = sd.reshape("k_heads_" + layerIdx, k, kShapeVar);
        v = sd.reshape("v_heads_" + layerIdx, v, vShapeVar);

        if (qNormWeight != null && kNormWeight != null && config.isUseRotaryEmbeddings()) {
            SDVariable wQNorm = sd.var(attnPrefix + "q_norm_" + layerIdx + ".weight", qNormWeight);
            SDVariable wKNorm = sd.var(attnPrefix + "k_norm_" + layerIdx + ".weight", kNormWeight);
            SDVariable[] qkRope = sd.nn().fusedQkNormRope(
                    new String[]{"q_rope_" + layerIdx, "k_rope_" + layerIdx},
                    q, k, wQNorm, wKNorm, positionOffset,
                    config.getRopeType(), 0, config.getRopeDimensionCount(),
                    config.getLayerNormEpsilon(), config.getRopeFreqBase(), 1.0);
            q = qkRope[0];
            k = qkRope[1];
        } else {
            if (qNormWeight != null) {
                q = applyHeadNorm(sd, q, attnPrefix + "q_norm_" + layerIdx, qNormWeight, config.getLayerNormEpsilon());
            }
            if (kNormWeight != null) {
                k = applyHeadNorm(sd, k, attnPrefix + "k_norm_" + layerIdx, kNormWeight, config.getLayerNormEpsilon());
            }
            if (config.isUseRotaryEmbeddings()) {
                q = sd.nn().fusedRoPE("q_rope_" + layerIdx, q, positionOffset,
                        config.getRopeType(), config.getRopeFreqBase(), 1.0, config.getRopeDimensionCount());
                k = sd.nn().fusedRoPE("k_rope_" + layerIdx, k, positionOffset,
                        config.getRopeType(), config.getRopeFreqBase(), 1.0, config.getRopeDimensionCount());
            }
        }

        // Build QSA sparse attention mask from compressed-key block indexer
        SDVariable effectiveMask = buildQsaSparseMask(sd, input, layerIdx, config, weights, dtype,
                positionOffset, cachePosition, causalMask, qsaKeyCache, outputNames);

        v = GGMLDTypePolicy.castTo(v, "v_attention_type_" + layerIdx, q.dataType());
        SDVariable attnOut = sd.nn().dotProductAttentionV2(
                "attn_out_" + layerIdx, q, v, k, null, null,
                keyCache, valueCache, cachePosition, effectiveMask,
                0.0, 0.0, false, false);

        SDVariable outShapeVar = sharedShapeVector(sd, input, layerIdx, config, attnDim);
        SDVariable attnFlat = sd.reshape("attn_flat_" + layerIdx, attnOut, outShapeVar);
        if (gate != null) {
            SDVariable gateActivated = sd.nn.sigmoid("gate_sigmoid_" + layerIdx, gate);
            attnFlat = attnFlat.mul("gated_attn_" + layerIdx, gateActivated);
        }
        return QuantizedLinear.matMul(sd, "attn_proj_" + layerIdx, attnFlat, wo, weights, prefix + ".attn_output.weight", dtype);
    }

    /**
     * Exact QSA compressed-key block indexer:
     * <ol>
     *   <li>Projects {@code q_idx} ({@code [B, Sq, H_idx, D_idx]}) -> Q-RMSNorm -> partial RoPE at {@code positionOffset}.</li>
     *   <li>Projects {@code k_raw} ({@code [B, Sq, D_idx]}) and updates {@code past_qsa_k_cache.<L>} at
     *       {@code [cachePosition .. cachePosition + Sq)}, exporting {@code qsa_k_cache_out_<L>}.</li>
     *   <li>Averages complete blocks of {@code C = compressRatio} raw keys in FP32 -> K-RMSNorm -> partial RoPE
     *       at group-start positions {@code 0, C, 2*C, ...} via {@code fusedRoPE(scale = C)}.</li>
     *   <li>Scores {@code sum_h(relu(q_idx @ k_pooled^T)) / sqrt(D_idx)}, causally masks blocks where
     *       {@code b * C + C - 1 > qPos}, selects top {@code min(nBlocks, budget / C)} blocks, expands to
     *       token positions, unions with unfinished tail tokens {@code floor((qPos + 1) / C) * C <= kvPos <= qPos},
     *       and applies onto {@code causalMask}.</li>
     * </ol>
     */
    private SDVariable buildQsaSparseMask(SameDiff sd, SDVariable input, int layerIdx,
                                          ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
                                          SDVariable positionOffset, SDVariable cachePosition,
                                          SDVariable causalMask, SDVariable qsaKeyCache,
                                          List<String> outputNames) {
        String prefix = "blk." + layerIdx;
        String idxPrefix = "model.layers." + layerIdx + ".indexer.";
        int idxHeads = config.getIndexerNumHeads();
        int idxDim = resolveIndexerHeadDim(config, weights, layerIdx);
        int compressRatio = Math.max(1, config.getIndexerCompressRatio());
        int budget = config.getIndexerBudget() > 0 ? config.getIndexerBudget() : 2048;
        int topKBlocks = Math.max(1, budget / compressRatio);

        String qIdxKey = prefix + ".indexer.q_proj.weight";
        String kIdxKey = prefix + ".indexer.k_proj.weight";
        SDVariable wIdxQ = sd.var(idxPrefix + "q_proj.weight", weights.get(qIdxKey));
        SDVariable wIdxK = sd.var(idxPrefix + "k_proj.weight", weights.get(kIdxKey));

        SDVariable qIdxFlat = QuantizedLinear.matMul(sd, "qsa_q_proj_" + layerIdx, input, wIdxQ, weights, qIdxKey, dtype);
        SDVariable kRaw = QuantizedLinear.matMul(sd, "qsa_k_raw_" + layerIdx, input, wIdxK, weights, kIdxKey, dtype);

        SDVariable batchSize = sd.sizeAt(input, 0);
        SDVariable seqLen = sd.sizeAt(input, 1);
        SDVariable kvLen = sd.sizeAt(qsaKeyCache, 1);
        SDVariable one64 = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable zero64 = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
        SDVariable idxHeadsConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) idxHeads));
        SDVariable idxDimConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) idxDim));
        SDVariable cConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) compressRatio));

        // 1. Update raw indexer key cache at [cachePosition .. cachePosition + seqLen)
        SDVariable kvRange = sd.range(zero64, kvLen, one64, DataType.INT64); // [maxKvLen]
        SDVariable relPos = kvRange.sub(cachePosition);
        SDVariable isNew = sd.math.and(kvRange.gte(cachePosition), kvRange.lt(cachePosition.add(seqLen))); // [maxKvLen]
        SDVariable maxRel = sd.math.max(seqLen.sub(one64), zero64);
        SDVariable clampedRel = sd.math.min(sd.math.max(relPos, zero64), maxRel);
        SDVariable gatheredNew = sd.gather("qsa_k_gathered_" + layerIdx, kRaw, clampedRel, 1); // [B, maxKvLen, idxDim]
        gatheredNew = GGMLDTypePolicy.castTo(gatheredNew, "qsa_k_gathered_cast_" + layerIdx, qsaKeyCache.dataType());
        SDVariable isNew3d = sd.reshape("qsa_k_isnew_" + layerIdx, isNew, sd.stack(0, one64, kvLen, one64));
        SDVariable fullKRaw = sd.where(QSA_K_CACHE_OUT_PREFIX + layerIdx, gatheredNew, qsaKeyCache, isNew3d);
        if (layerIdx < config.getNumLayers()) {
            outputNames.add(QSA_K_CACHE_OUT_PREFIX + layerIdx);
        }

        // 2. Query norm + partial RoPE
        SDVariable qIdx = sd.reshape("qsa_q_4d_" + layerIdx, qIdxFlat,
                sd.stack(0, batchSize, seqLen, idxHeadsConst, idxDimConst));
        INDArray idxQNorm = weights.get(prefix + ".indexer.q_norm.weight");
        if (idxQNorm != null) {
            qIdx = applyHeadNorm(sd, qIdx, idxPrefix + "q_norm_" + layerIdx, idxQNorm, config.getLayerNormEpsilon());
        }
        int idxRotaryDim = config.getRopeDimensionCount() > 0
                ? Math.min(config.getRopeDimensionCount(), idxDim) : idxDim;
        if (config.isUseRotaryEmbeddings()) {
            qIdx = sd.nn().fusedRoPE("qsa_q_rope_" + layerIdx, qIdx, positionOffset,
                    config.getRopeType(), config.getRopeFreqBase(), 1.0, idxRotaryDim);
        }

        // 3. Pool raw keys in blocks of compressRatio (pad right by C zeros then slice to nBlocks * C so nBlocks >= 1)
        SDVariable nBlocks = sd.math.floorDiv(kvLen.add(cConst.sub(one64)), cConst);
        SDVariable paddedLen = nBlocks.mul(cConst);
        SDVariable zerosTail = sd.fill(sd.stack(0, batchSize, cConst, idxDimConst), fullKRaw.dataType(), 0.0);
        SDVariable kPaddedFull = sd.concat("qsa_k_pad_cat_" + layerIdx, 1, fullKRaw, zerosTail);
        SDVariable kPadded = sd.slice("qsa_k_pad_slice_" + layerIdx, kPaddedFull,
                sd.stack(0, zero64, zero64, zero64),
                sd.stack(0, batchSize, paddedLen, idxDimConst));

        SDVariable kPooled;
        if (compressRatio > 1) {
            SDVariable kBlocks = sd.reshape("qsa_k_blocks_" + layerIdx, kPadded,
                    sd.stack(0, batchSize, nBlocks, cConst, idxDimConst));
            SDVariable kBlocksF = GGMLDTypePolicy.castForAccumulation(kBlocks, "qsa_k_blocks_f_" + layerIdx);
            SDVariable kMean = kBlocksF.mean("qsa_k_mean_" + layerIdx, false, 2); // [B, nBlocks, idxDim]
            kPooled = sd.reshape("qsa_k_pool_4d_" + layerIdx, kMean,
                    sd.stack(0, batchSize, nBlocks, one64, idxDimConst));
        } else {
            kPooled = sd.reshape("qsa_k_pool_4d_" + layerIdx,
                    GGMLDTypePolicy.castForAccumulation(kPadded, "qsa_k_blocks_f_" + layerIdx),
                    sd.stack(0, batchSize, nBlocks, one64, idxDimConst));
        }
        INDArray idxKNorm = weights.get(prefix + ".indexer.k_norm.weight");
        if (idxKNorm != null) {
            kPooled = applyHeadNorm(sd, kPooled, idxPrefix + "k_norm_" + layerIdx, idxKNorm, config.getLayerNormEpsilon());
        }
        if (config.isUseRotaryEmbeddings()) {
            // Group-start position for block b is b * compressRatio; fusedRoPE uses invFreq = scale / base^(2i/d).
            kPooled = sd.nn().fusedRoPE("qsa_k_rope_" + layerIdx, kPooled, zero64,
                    config.getRopeType(), config.getRopeFreqBase(), (double) compressRatio, idxRotaryDim);
        }

        // 4. Score blocks: sum_h(relu(q_idx @ k_pooled^T)) / sqrt(idxDim) -> [B, Sq, nBlocks]
        // Flatten [B, Sq, H_idx, D_idx] -> [B, Sq * H_idx, D_idx] so batched 3D matmul against
        // [B, D_idx, nBlocks] needs no 4D head-broadcasting in libnd4j matmul.
        SDVariable qIdx3d = sd.reshape("qsa_q_3d_" + layerIdx,
                GGMLDTypePolicy.castForAccumulation(qIdx, "qsa_q_f_" + layerIdx),
                sd.stack(0, batchSize, seqLen.mul(idxHeadsConst), idxDimConst)); // [B, Sq*H_idx, D_idx]
        SDVariable kPooled3d = sd.reshape("qsa_k_3d_" + layerIdx,
                GGMLDTypePolicy.castForAccumulation(kPooled, "qsa_k_f_" + layerIdx),
                sd.stack(0, batchSize, nBlocks, idxDimConst))
                .permute(0, 2, 1); // [B, D_idx, nBlocks]
        SDVariable rawScores3d = sd.mmul("qsa_raw_scores_3d_" + layerIdx, qIdx3d, kPooled3d); // [B, Sq*H_idx, nBlocks]
        SDVariable rawScores = sd.reshape("qsa_raw_scores_" + layerIdx, rawScores3d,
                sd.stack(0, batchSize, seqLen, idxHeadsConst, nBlocks)); // [B, Sq, H_idx, nBlocks]
        SDVariable blockScores = sd.nn.relu("qsa_relu_scores_" + layerIdx, rawScores, 0.0)
                .sum("qsa_sum_scores_" + layerIdx, false, 2)
                .mul("qsa_scaled_scores_" + layerIdx, 1.0 / Math.sqrt((double) idxDim)); // [B, Sq, nBlocks]

        // 5. Causal block visibility: block b is visible iff b * C + (C - 1) <= qPos
        SDVariable qRange = sd.range(zero64, seqLen, one64, DataType.INT64);
        SDVariable qPos = sd.reshape("qsa_qpos_" + layerIdx, qRange.add(positionOffset),
                sd.stack(0, one64, seqLen, one64)); // [1, Sq, 1]
        SDVariable bRange = sd.reshape("qsa_brange_" + layerIdx,
                sd.range(zero64, nBlocks, one64, DataType.INT64),
                sd.stack(0, one64, one64, nBlocks)); // [1, 1, nBlocks]
        SDVariable poolLast = bRange.mul(cConst).add(cConst.sub(one64));
        SDVariable blockVisible = poolLast.lte(qPos); // [1, Sq, nBlocks]

        float negLarge = -1e9f;
        SDVariable negFill = sd.constant(Nd4j.scalar(DataType.FLOAT, negLarge));
        SDVariable maskedScores = sd.where("qsa_masked_scores_" + layerIdx, blockScores, negFill, blockVisible);

        // 6. Top-K block selection with dynamic kEff = min(nBlocks, topKBlocks)
        SDVariable topKConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) topKBlocks));
        SDVariable kEff = sd.math.min(nBlocks, topKConst).castTo(DataType.INT32);
        SDVariable topVals = new TopK(sd, maskedScores, kEff, false).outputVariables()[0]; // [B, Sq, kEff]
        SDVariable threshold = sd.min("qsa_threshold_" + layerIdx, topVals, true, -1); // [B, Sq, 1]
        SDVariable selectedBlocks = sd.math.and(blockVisible, maskedScores.gte(threshold)); // [B, Sq, nBlocks]

        // 7. Expand selected blocks to token positions and union with unfinished tail tokens
        SDVariable selFloat = selectedBlocks.castTo(DataType.FLOAT);
        SDVariable selTokens;
        if (compressRatio > 1) {
            SDVariable sel4d = sd.reshape("qsa_sel_4d_" + layerIdx, selFloat,
                    sd.stack(0, batchSize, seqLen, nBlocks, one64));
            SDVariable selExpanded = sd.tile("qsa_sel_tile_" + layerIdx, sel4d, 1, 1, 1, compressRatio);
            SDVariable selFlat = sd.reshape("qsa_sel_flat_" + layerIdx, selExpanded,
                    sd.stack(0, batchSize, seqLen, paddedLen));
            selTokens = sd.slice("qsa_sel_slice_" + layerIdx, selFlat,
                    sd.stack(0, zero64, zero64, zero64),
                    sd.stack(0, batchSize, seqLen, kvLen)).gt(0.5);
        } else {
            selTokens = selFloat.gt(0.5);
        }

        // Unfinished tail: floor((qPos + 1) / C) * C <= kvPos <= qPos
        SDVariable kvPos3d = sd.reshape("qsa_kvpos_" + layerIdx, kvRange, sd.stack(0, one64, one64, kvLen));
        SDVariable tailStart = sd.math.floorDiv(qPos.add(one64), cConst).mul(cConst);
        SDVariable isTail = sd.math.and(kvPos3d.gte(tailStart), kvPos3d.lte(qPos));

        SDVariable keepToken = sd.math.or(selTokens, isTail); // [B, Sq, kvLen]
        SDVariable keepToken4d = sd.reshape("qsa_keep_4d_" + layerIdx, keepToken,
                sd.stack(0, batchSize, one64, seqLen, kvLen));

        SDVariable maskFill = sd.constant(Nd4j.scalar(causalMask.dataType(), negLarge));
        return sd.where("qsa_effective_mask_" + layerIdx, causalMask, maskFill, keepToken4d);
    }
}
