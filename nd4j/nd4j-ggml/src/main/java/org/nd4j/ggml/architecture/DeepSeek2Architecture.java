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
import org.nd4j.linalg.api.ops.impl.transforms.custom.PagedAttentionForward;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PagedKvAppend;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * KV-cache decoder for the DeepSeek-V2/V3/R1 family (GGUF architecture {@code deepseek2}), on the same
 * trunk ABI as {@link LLaMAArchitecture} ({@code past_key_values.N.*}, {@code position_offset},
 * {@code cache_position}, {@code _causal_mask}) so that the bundled NextN predictor
 * ({@link DeepSeek2MtpStrategy}) and the native decode loop work unchanged.
 *
 * <p><b>Layer</b> (llama.cpp {@code src/models/deepseek2.cpp} {@code graph}; HF
 * {@code DeepseekV3DecoderLayer}): pre-attention RMSNorm, multi-head latent attention, residual,
 * {@code ffn_norm}, then a dense SwiGLU for the first {@code leading_dense_block_count} layers and the
 * routed MoE ({@link RoutedMoeFfn}) plus shared experts for the rest, residual.</p>
 *
 * <p><b>Latent attention, absorbed form.</b> The GGUF stores the up-projections split as
 * {@code attn_k_b} {@code [H, R, Dn]} and {@code attn_v_b} {@code [H, Dv, R]} (llama.cpp
 * {@code deepseek2.cpp load_arch_tensors}), which lets attention run entirely in the latent space:
 * queries are {@code [q_nope W_UK, rope(q_pe)]} (width {@code R + Dr}), the single shared key is
 * {@code [rmsnorm(c_kv), rope(k_pe)]}, the value is the latent {@code rmsnorm(c_kv)}, and the attention
 * output is lifted per head by {@code attn_v_b}. This is MQA with one KV head of width {@code R + Dr}
 * (576 for V3), so the per-token cache is the latent, not per-head K/V. The softmax scale is
 * {@code mscale^2 / sqrt(Dn + Dr)} with {@code mscale = 1 + yarn_log_multiplier * ln(factor)}
 * (HF {@code DeepseekV3Attention}; llama.cpp {@code kq_scale}), NOT {@code 1/sqrt(R + Dr)}.
 * Value rows are the latent zero-padded to the key width so that K and V share one cache geometry, as the
 * generation pipeline requires; the padding columns of the attention output are dropped before
 * {@code attn_v_b}. Legacy GGUFs with the unsplit {@code attn_kv_b} are split into the same two matrices at
 * graph-build time.</p>
 *
 * <p><b>RoPE</b> rotates adjacent pairs {@code (2i, 2i+1)} of the {@code rope.dimension_count} rotary dims
 * (ggml {@code LLAMA_ROPE_TYPE_NORM}; the checkpoint stores those dims interleaved, which is why HF
 * de-interleaves them before {@code rotate_half}), with YaRN-blended inverse frequencies
 * ({@code rope.scaling.*}): per pair, extrapolated and interpolated frequencies are mixed by a linear ramp
 * between the correction dimensions of {@code beta_fast = 32} and {@code beta_slow = 1}. The fused RoPE
 * kernel supports neither YaRN nor a partial NORM layout inside an MLA head, so rotation is composed from
 * trig ops with the table computed here once per layer.</p>
 *
 * <p>Absent from this decoder (rejected, not approximated): DeepSeek-V3.2's sparse-attention indexer and the
 * per-head-dim attention-temperature scaling used by some derivatives.</p>
 */
@Slf4j
public class DeepSeek2Architecture extends LLaMAArchitecture {

    private static final Set<String> VARIANTS = Set.of(
            "deepseek2", "deepseek_v2", "deepseek-v2", "deepseekv2",
            "deepseek3", "deepseek_v3", "deepseek-v3", "deepseekv3");

    /**
     * System property enabling unabsorbed Flash-MLA prefill ({@code -Dnd4j.deepseek2.unabsorbedPrefill=true}).
     * Inspired by Strata v0.2.45 ({@code 6fb77d43b8}, {@code 435aa60fa5}, {@code 80c5166124}): when building a
     * stateless prefill graph ({@code keyCache == null && valueCache == null}), projecting {@code c_kv} once through
     * {@code W_UK}/{@code W_UV} lets SDPA/FlashAttention run at head width {@code Dn + Dr} (~192) instead of absorbed
     * latent width {@code R + Dr} (~576), cutting prefill attention FLOPs by 2.1x-3x while producing identical outputs.
     */
    public static final String UNABSORBED_PREFILL_SYS_PROP = "nd4j.deepseek2.unabsorbedPrefill";

    /** Whether unabsorbed Flash-MLA prefill is enabled via {@link #UNABSORBED_PREFILL_SYS_PROP}. */
    public static boolean isUnabsorbedPrefillEnabled() {
        String prop = System.getProperty(UNABSORBED_PREFILL_SYS_PROP);
        if (prop == null || prop.trim().isEmpty()) {
            return false;
        }
        String norm = prop.trim().toLowerCase();
        return "true".equals(norm) || "1".equals(norm) || "on".equals(norm);
    }

    /** Whether a GGUF architecture string names the DeepSeek-V2/V3 decoder. */
    public static boolean handles(String architecture) {
        return architecture != null && VARIANTS.contains(architecture.toLowerCase());
    }

    /** Latent attention is MQA after absorption: one KV head. */
    static int latentCacheHeads() {
        return 1;
    }

    /** Per-token cache width: kv_lora_rank latent + rotary key. */
    static int latentCacheWidth(ArchitectureConfig config) {
        return config.getKvLoraRank() + config.getRopeDimensionCount();
    }

    @Override
    public String getName() {
        return "deepseek2";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return VARIANTS;
    }

    @Override
    public boolean canHandle(GGMLMetadata metadata) {
        return handles(metadata.getArchitecture());
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "plain";
    }

    @Override
    public String getModelSystemProperty() {
        return "deepseek2.gguf.path";
    }

    /**
     * Trunk configuration with the bundled NextN layer(s) subtracted from {@code block_count} and exposed
     * as {@code numMtpLayers}, plus the MLA, routed-MoE and YaRN settings
     * (llama.cpp {@code deepseek2.cpp load_arch_hparams}).
     */
    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        ArchitectureConfig config = super.getConfig(metadata);
        int experts = metadata.getExpertCount();
        int expertsPerToken = metadata.getExpertUsedCount();
        if (experts <= 0 || expertsPerToken <= 0) {
            throw new IllegalArgumentException("deepseek2 GGUF must declare a positive expert_count and "
                    + "expert_used_count, got " + experts + " and " + expertsPerToken);
        }
        int kvLoraRank = metadata.getArchInt("attention.kv_lora_rank", 0);
        int ropeDims = metadata.getRopeDimensionCount();
        if (kvLoraRank <= 0 || ropeDims <= 0) {
            throw new IllegalArgumentException("deepseek2 GGUF must declare attention.kv_lora_rank and "
                    + "rope.dimension_count, got " + kvLoraRank + " and " + ropeDims);
        }
        int keyLength = metadata.getArchInt("attention.key_length_mla", 0);
        int valueLength = metadata.getArchInt("attention.value_length_mla", 0);
        if (keyLength <= 0 || valueLength <= 0) {
            // Legacy GGUF without the split MLA keys: attention.key_length / value_length are the
            // per-head qk_nope + qk_rope and v_head_dim widths (192 / 128 for V2/V3).
            keyLength = metadata.getAttentionKeyLength();
            valueLength = metadata.getAttentionValueLength();
        }
        if (keyLength <= ropeDims || valueLength <= 0) {
            throw new IllegalArgumentException("deepseek2 GGUF per-head key length " + keyLength
                    + " must exceed rope.dimension_count " + ropeDims + " and value length " + valueLength
                    + " must be positive");
        }
        if (ropeDims % 2 != 0) {
            throw new IllegalArgumentException("deepseek2 rope.dimension_count must be even, got " + ropeDims);
        }
        // Absorbed latent attention is MQA; ggml NORM pairing is (2i, 2i + 1), the kernel's type 1.
        config.setNumKVHeads(latentCacheHeads());
        config.setHeadDim(keyLength);
        config.setRopeType(1);
        config.setKvLoraRank(kvLoraRank);
        config.setQueryLoraRank(metadata.getArchInt("attention.q_lora_rank", 0));
        config.setKeyLengthMla(keyLength);
        config.setValueLengthMla(valueLength);
        config.setNumExperts(experts);
        config.setNumExpertsPerToken(expertsPerToken);
        config.setExpertFeedForwardLength(metadata.getArchInt("expert_feed_forward_length", 0));
        config.setNumSharedExperts(metadata.getArchInt("expert_shared_count", 0));
        config.setLeadingDenseBlockCount(metadata.getArchInt("leading_dense_block_count", 0));
        config.setExpertWeightsNorm(metadata.getArchBoolean("expert_weights_norm", false));
        config.setExpertWeightsScale(metadata.getArchFloat("expert_weights_scale", 1.0f));
        int gating = metadata.getArchInt("expert_gating_func", ArchitectureConfig.EXPERT_GATING_NONE);
        // DeepSeek-V2/V2.5 GGUFs carry no gating key and use softmax (llama.cpp deepseek2.cpp).
        config.setExpertGatingFunc(gating == ArchitectureConfig.EXPERT_GATING_NONE
                ? ArchitectureConfig.EXPERT_GATING_SOFTMAX : gating);
        config.setExpertGroupCount(metadata.getArchInt("expert_group_count", 0));
        config.setExpertGroupUsedCount(metadata.getArchInt("expert_group_used_count", 0));

        String scalingType = metadata.getArchString("rope.scaling.type");
        String normalizedType = scalingType == null ? "none" : scalingType.toLowerCase();
        if ("yarn".equals(normalizedType)) {
            config.setRopeScalingFactor(metadata.getArchFloat("rope.scaling.factor", 1.0f));
            config.setRopeOriginalContextLength(metadata.getArchInt("rope.scaling.original_context_length",
                    metadata.getContextLength()));
            config.setRopeYarnLogMultiplier(metadata.getArchFloat("rope.scaling.yarn_log_multiplier", 0.0f));
        } else if (!"none".equals(normalizedType)) {
            throw new IllegalArgumentException("Unsupported deepseek2 rope.scaling.type '" + scalingType
                    + "' (supported: none, yarn)");
        }
        return config;
    }

    @Override
    protected int kvCacheHeads(ArchitectureConfig config) {
        return latentCacheHeads();
    }

    @Override
    protected int kvCacheKeyDim(ArchitectureConfig config) {
        return latentCacheWidth(config);
    }

    @Override
    protected int kvCacheValueDim(ArchitectureConfig config) {
        return latentCacheWidth(config);
    }

    @Override
    public SameDiff buildGraph(SameDiff sd, ArchitectureConfig config,
            Map<String, INDArray> weights, ConversionOptions options) {
        if (!weights.containsKey("output_norm.weight")) {
            throw new IllegalStateException("DeepSeek-V3 graph is missing required tensor: output_norm.weight");
        }
        return super.buildGraph(sd, config, weights, options);
    }

    @Override
    public boolean supportsPagedDecodeGraph(GGMLMetadata metadata) {
        if (metadata == null) {
            return false;
        }
        ArchitectureConfig config = getConfig(metadata);
        return config.getNumLayers() > 0
                && config.getKvLoraRank() > 0
                && config.getRopeDimensionCount() > 0
                && config.getKeyLengthMla() > config.getRopeDimensionCount();
    }

    @Override
    public SameDiff buildPagedDecodeGraph(GGMLMetadata metadata, Map<String, INDArray> weights,
            ConversionOptions options) {
        return buildPagedDecodeGraph(getConfig(metadata), weights, options);
    }

    @Override
    public SameDiff buildPagedDecodeGraph(SameDiff sd, ArchitectureConfig config,
            Map<String, INDArray> weights, ConversionOptions options) {
        if (!weights.containsKey("output_norm.weight")) {
            throw new IllegalStateException("DeepSeek-V3 paged decode graph is missing required tensor: output_norm.weight");
        }
        DataType dtype = options.getTargetDataType();
        int blockSize = Math.max(1, options.getPagedKvBlockSize());
        boolean enableRuntimeLoraHooks = options.isEnableRuntimeLoraHooks();
        int hiddenSize = config.getHiddenSize();
        int numLayers = config.getNumLayers();
        int heads = config.getNumAttentionHeads();
        int latent = config.getKvLoraRank();
        int ropeDims = config.getRopeDimensionCount();
        int queryWidth = config.getKeyLengthMla();
        int nopeDims = queryWidth - ropeDims;
        int valueDims = config.getValueLengthMla();
        int cacheWidth = latent + ropeDims;

        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, 1);
        // Retained in signature for ContinuousBatchEngine.PagedSameDiffStepBackend uniformity;
        // DeepSeek MLA computes per-slot YaRN adjacent-pair trig tables from pre_context_lens.
        sd.placeHolder("rope_cos", DataType.FLOAT, -1, 1, -1);
        sd.placeHolder("rope_sin", DataType.FLOAT, -1, 1, -1);
        SDVariable pageTables = sd.placeHolder("page_tables", DataType.INT32, -1, -1);
        SDVariable preContextLens = sd.placeHolder("pre_context_lens", DataType.INT32, -1);
        SDVariable contextLens = sd.placeHolder("context_lens", DataType.INT32, -1);

        INDArray tokenEmbedWeight = weights.get("token_embd.weight");
        if (tokenEmbedWeight == null) {
            throw new IllegalStateException("Missing token embedding weights");
        }
        SDVariable tokenEmbed = sd.var("model.embed_tokens.weight", tokenEmbedWeight);
        boolean compactEmbedding = tokenEmbed.dataType() != dtype;
        SDVariable hidden = sd.gather(
                compactEmbedding ? "embedded_storage" : "embedded", tokenEmbed, inputIds, 0);
        hidden = GGMLDTypePolicy.castTo(hidden, "embedded", dtype);

        // Per-slot YaRN trig tables from pre_context_lens [batch] (clamping padding lanes -1 -> 0).
        SDVariable[] batchTrig = ropeTablesForBatchPositions(sd, preContextLens, config);

        List<String> outputNames = new ArrayList<>();
        for (int layerIdx = 0; layerIdx < numLayers; layerIdx++) {
            String label = "DeepSeek-V3 paged decoder block " + layerIdx;
            requireAttentionTensors(config, weights, layerIdx, label);
            String prefix = "blk." + layerIdx;
            String attnPrefix = "model.layers." + layerIdx + ".self_attn.";

            SDVariable keyPool = sd.placeHolder("kv_pool_key." + layerIdx, dtype, -1, blockSize, 1, cacheWidth);
            SDVariable valPool = sd.placeHolder("kv_pool_value." + layerIdx, dtype, -1, blockSize, 1, cacheWidth);

            SDVariable normed = buildRMSNorm(sd, hidden,
                    "model.layers." + layerIdx + ".input_layernorm",
                    prefix + ".attn_norm", weights, config, dtype);

            // --- absorbed MLA query ---
            SDVariable query;
            if (config.getQueryLoraRank() > 0) {
                SDVariable queryLatent = linear(sd, "q_a_" + layerIdx, normed, attnPrefix + "q_a_proj.weight",
                        prefix + ".attn_q_a.weight", weights, dtype);
                if (enableRuntimeLoraHooks) {
                    int qAOut = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_q_a.weight",
                            weights.get(prefix + ".attn_q_a.weight"));
                    queryLatent = applyInGraphRuntimeLora(sd, normed, queryLatent, "lora_q_a", layerIdx,
                            hiddenSize, qAOut, dtype);
                }
                queryLatent = buildRMSNorm(sd, queryLatent, attnPrefix + "q_a_layernorm",
                        prefix + ".attn_q_a_norm", weights, config, dtype);
                query = linear(sd, "q_b_" + layerIdx, queryLatent, attnPrefix + "q_b_proj.weight",
                        prefix + ".attn_q_b.weight", weights, dtype);
                if (enableRuntimeLoraHooks) {
                    int qBOut = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_q_b.weight",
                            weights.get(prefix + ".attn_q_b.weight"));
                    query = applyInGraphRuntimeLora(sd, queryLatent, query, "lora_q_b", layerIdx,
                            config.getQueryLoraRank(), qBOut, dtype);
                }
            } else {
                query = linear(sd, "q_" + layerIdx, normed, attnPrefix + "q_proj.weight",
                        prefix + ".attn_q.weight", weights, dtype);
                if (enableRuntimeLoraHooks) {
                    int qOut = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_q.weight",
                            weights.get(prefix + ".attn_q.weight"));
                    query = applyInGraphRuntimeLora(sd, normed, query, "lora_q", layerIdx,
                            hiddenSize, qOut, dtype);
                }
            }
            SDVariable queryHeads = sd.reshape("q_heads_" + layerIdx, query,
                    RoutedMoeFfn.shape(sd, normed, heads, queryWidth));
            SDVariable queryNope = queryHeads.get(SDIndex.all(), SDIndex.all(), SDIndex.all(),
                    SDIndex.interval(0, nopeDims));
            SDVariable queryRope = queryHeads.get(SDIndex.all(), SDIndex.all(), SDIndex.all(),
                    SDIndex.interval(nopeDims, queryWidth));

            // --- shared latent key/value ---
            SDVariable latentAndRope = linear(sd, "kv_a_" + layerIdx, normed, attnPrefix + "kv_a_proj_with_mqa.weight",
                    prefix + ".attn_kv_a_mqa.weight", weights, dtype);
            if (enableRuntimeLoraHooks) {
                int kvAOut = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_kv_a_mqa.weight",
                        weights.get(prefix + ".attn_kv_a_mqa.weight"));
                latentAndRope = applyInGraphRuntimeLora(sd, normed, latentAndRope, "lora_kv_a", layerIdx,
                        hiddenSize, kvAOut, dtype);
            }
            SDVariable kvLatent = latentAndRope.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, latent));
            SDVariable keyRope = latentAndRope.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(latent, cacheWidth));
            kvLatent = buildRMSNorm(sd, kvLatent, attnPrefix + "kv_a_layernorm",
                    prefix + ".attn_kv_a_norm", weights, config, dtype);

            queryRope = rotateAdjacentPairs(sd, "q_pe_rope_" + layerIdx, queryRope, normed, heads, ropeDims, batchTrig, dtype);
            keyRope = sd.reshape(keyRope, RoutedMoeFfn.shape(sd, normed, 1, ropeDims));
            keyRope = rotateAdjacentPairs(sd, "k_pe_rope_" + layerIdx, keyRope, normed, 1, ropeDims, batchTrig, dtype);

            INDArray[] upProjections = latentUpProjections(config, weights, layerIdx);
            SDVariable keyUp = sd.var(attnPrefix + "k_up_proj.weight", upProjections[0]);
            SDVariable valueUp = sd.var(attnPrefix + "v_up_proj.weight", upProjections[1]);
            SDVariable queryNopeFlat = sd.reshape(queryNope.permute(2, 0, 1, 3), heads, -1, nopeDims);
            SDVariable absorbedFlat = headBatchedMatmul(sd, "q_absorbed_flat_" + layerIdx, queryNopeFlat, keyUp, dtype);
            SDVariable absorbed = sd.reshape(absorbedFlat,
                    sd.stack(0, sd.constant((long) heads), sd.sizeAt(normed, 0), sd.sizeAt(normed, 1),
                            sd.constant((long) latent))).permute(1, 2, 0, 3);
            SDVariable absorbedQuery = sd.concat("q_latent_" + layerIdx, 3, absorbed, queryRope);

            SDVariable latentHeads = sd.reshape(kvLatent, RoutedMoeFfn.shape(sd, normed, 1, latent));
            SDVariable key = sd.concat("k_rope_" + layerIdx, 3, latentHeads, keyRope);
            SDVariable value = sd.concat("v_heads_" + layerIdx, 3, latentHeads, sd.zerosLike(keyRope));

            SDVariable kForPool = GGMLDTypePolicy.castTo(key, "k_pool_cast_" + layerIdx, keyPool.dataType());
            SDVariable vForPool = GGMLDTypePolicy.castTo(value, "v_pool_cast_" + layerIdx, valPool.dataType());
            SDVariable qForAttn = GGMLDTypePolicy.castTo(absorbedQuery, "q_attn_cast_" + layerIdx, keyPool.dataType());

            SDVariable updatedKeyPool = new PagedKvAppend(
                    sd, keyPool, valPool, kForPool, vForPool, pageTables, preContextLens, blockSize).outputVariable();
            SDVariable attended = new PagedAttentionForward(
                    sd, qForAttn, updatedKeyPool, valPool, pageTables, contextLens,
                    blockSize, heads, 1, cacheWidth, attentionScale(config)).outputVariable();
            SDVariable attendedLatent = attended.get(SDIndex.all(), SDIndex.all(), SDIndex.all(),
                    SDIndex.interval(0, latent));

            SDVariable latentFlat = sd.reshape(attendedLatent.permute(2, 0, 1, 3), heads, -1, latent);
            SDVariable valuesFlat = headBatchedMatmul(sd, "attn_values_flat_" + layerIdx, latentFlat, valueUp, dtype);
            SDVariable values = sd.reshape(valuesFlat,
                    sd.stack(0, sd.constant((long) heads), sd.sizeAt(normed, 0), sd.sizeAt(normed, 1),
                            sd.constant((long) valueDims))).permute(1, 2, 0, 3);
            SDVariable flat = sd.reshape("attn_flat_" + layerIdx, values,
                    RoutedMoeFfn.shape(sd, normed, heads * valueDims));
            SDVariable attnOut = linear(sd, "attn_proj_" + layerIdx, flat, attnPrefix + "o_proj.weight",
                    prefix + ".attn_output.weight", weights, dtype);
            if (enableRuntimeLoraHooks) {
                int oOut = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_output.weight",
                        weights.get(prefix + ".attn_output.weight"));
                attnOut = applyInGraphRuntimeLora(sd, flat, attnOut, "lora_o", layerIdx,
                        heads * valueDims, oOut, dtype);
            }

            outputNames.add("k_rope_" + layerIdx);
            outputNames.add("v_heads_" + layerIdx);

            SDVariable postAttn = hidden.add("post_attn_" + layerIdx, attnOut);
            SDVariable ffnNormed = buildRMSNorm(sd, postAttn,
                    "model.layers." + layerIdx + ".post_attention_layernorm",
                    prefix + ".ffn_norm", weights, config, dtype);
            SDVariable ffnOut = buildFeedForward(sd, ffnNormed, layerIdx, config, weights, dtype, enableRuntimeLoraHooks);
            hidden = postAttn.add("layer_out_" + layerIdx, ffnOut);
        }

        hidden = buildRMSNorm(sd, hidden, "model.norm", weights, config, dtype);
        String outputWeightKey = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        INDArray outputWeight = weights.get(outputWeightKey);
        if (outputWeight == null) {
            throw new IllegalStateException("DeepSeek-V3 paged decode graph is missing output.weight / token_embd.weight");
        }
        SDVariable lmHead = sd.var("lm_head.weight", outputWeight);
        QuantizedLinear.matMulFloatOutput(sd, "logits", hidden, lmHead, weights, outputWeightKey, dtype);
        outputNames.add("logits");
        sd.setOutputs(outputNames);
        return sd;
    }

    private static SDVariable[] ropeTablesForBatchPositions(SameDiff sd, SDVariable preContextLens,
            ArchitectureConfig config) {
        float[] inverse = yarnInverseFrequencies(config);
        SDVariable clampedPos = sd.nn().relu(preContextLens.castTo(DataType.FLOAT), 0.0)
                .reshape(-1, 1, 1, 1);
        SDVariable frequencies = sd.constant(Nd4j.createFromArray(inverse)).reshape(1, 1, 1, inverse.length);
        SDVariable angle = clampedPos.mul(frequencies);
        return new SDVariable[] {sd.math().cos(angle), sd.math().sin(angle)};
    }

    @Override
    public int pagedKvHeads(GGMLMetadata metadata) {
        return latentCacheHeads();
    }

    @Override
    public int pagedKvHeadDim(GGMLMetadata metadata) {
        return latentCacheWidth(getConfig(metadata));
    }

    @Override
    protected SDVariable buildTransformerBlock(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            SDVariable positionOffset, SDVariable cachePosition, SDVariable actualSequenceLength,
            SDVariable causalMask, SDVariable keyCache, SDVariable valueCache,
            SDVariable gdnStateIn, SDVariable convStateIn) {
        String label = "DeepSeek-V3 decoder block " + layerIdx;
        requireAttentionTensors(config, weights, layerIdx, label);
        String ffnNorm = "blk." + layerIdx + ".ffn_norm.weight";
        if (!weights.containsKey(ffnNorm)) {
            throw new IllegalStateException(label + " is missing required tensor: " + ffnNorm);
        }
        return super.buildTransformerBlock(sd, input, layerIdx, config, weights, dtype, positionOffset,
                cachePosition, actualSequenceLength, causalMask, keyCache, valueCache, gdnStateIn, convStateIn);
    }

    /** DeepSeek has no per-layer type array: every layer is latent attention. */
    @Override
    protected String getLayerType(ArchitectureConfig config, int layerIdx) {
        return "default";
    }

    @Override
    protected SDVariable buildAttention(SameDiff sd, SDVariable normed, int layerIdx, String layerType,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            SDVariable positionOffset, SDVariable cachePosition, SDVariable actualSequenceLength,
            SDVariable causalMask, SDVariable keyCache, SDVariable valueCache,
            SDVariable gdnStateIn, SDVariable convStateIn) {
        return buildLatentAttention(sd, normed, layerIdx, config, weights, dtype, positionOffset, cachePosition,
                causalMask, keyCache, valueCache);
    }

    @Override
    protected SDVariable buildFeedForward(SameDiff sd, SDVariable ffnNormed, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype) {
        return buildFeedForward(sd, ffnNormed, layerIdx, config, weights, dtype, false);
    }

    protected SDVariable buildFeedForward(SameDiff sd, SDVariable ffnNormed, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            boolean enableRuntimeLoraHooks) {
        if (layerIdx < config.getLeadingDenseBlockCount()) {
            String prefix = "blk." + layerIdx;
            for (String tensor : new String[] {
                    prefix + ".ffn_gate.weight", prefix + ".ffn_up.weight", prefix + ".ffn_down.weight"}) {
                if (!weights.containsKey(tensor)) {
                    throw new IllegalStateException("DeepSeek-V3 dense layer " + layerIdx
                            + " is missing required tensor: " + tensor);
                }
            }
            return buildSwiGLUFFN(sd, ffnNormed, layerIdx, config, weights, dtype, enableRuntimeLoraHooks);
        }
        return RoutedMoeFfn.build(sd, ffnNormed, layerIdx, config, weights, dtype);
    }

    @Override
    protected MtpPredictorStrategy mtpStrategy(ArchitectureConfig config) {
        return new DeepSeek2MtpStrategy(this);
    }

    /**
     * Throw {@link IllegalStateException} naming the first attention tensor the layer lacks.
     *
     * @param label prefix of the message, e.g. {@code "Bundled MTP payload"}
     */
    static void requireAttentionTensors(ArchitectureConfig config, Map<String, INDArray> weights, int layerIdx,
            String label) {
        String prefix = "blk." + layerIdx;
        List<String> required = new ArrayList<>();
        required.add(prefix + ".attn_norm.weight");
        if (config.getQueryLoraRank() > 0) {
            required.add(prefix + ".attn_q_a.weight");
            required.add(prefix + ".attn_q_a_norm.weight");
            required.add(prefix + ".attn_q_b.weight");
        } else {
            required.add(prefix + ".attn_q.weight");
        }
        required.add(prefix + ".attn_kv_a_mqa.weight");
        required.add(prefix + ".attn_kv_a_norm.weight");
        required.add(prefix + ".attn_output.weight");
        for (String tensor : required) {
            if (!weights.containsKey(tensor)) {
                throw new IllegalStateException(label + " is missing required tensor: " + tensor);
            }
        }
        String keyUp = prefix + ".attn_k_b.weight";
        String valueUp = prefix + ".attn_v_b.weight";
        String unsplit = prefix + ".attn_kv_b.weight";
        if (weights.containsKey(keyUp) || weights.containsKey(valueUp)) {
            for (String tensor : new String[] {keyUp, valueUp}) {
                if (!weights.containsKey(tensor)) {
                    throw new IllegalStateException(label + " is missing required tensor: " + tensor);
                }
            }
        } else if (!weights.containsKey(unsplit)) {
            throw new IllegalStateException(label + " is missing required tensor: " + keyUp + " (or " + unsplit + ")");
        }
    }

    // ========================================================================
    // Multi-head latent attention (absorbed form)
    // ========================================================================

    private SDVariable buildLatentAttention(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            SDVariable positionOffset, SDVariable cachePosition, SDVariable causalMask,
            SDVariable keyCache, SDVariable valueCache) {

        String prefix = "blk." + layerIdx;
        String attnPrefix = "model.layers." + layerIdx + ".self_attn.";
        int heads = config.getNumAttentionHeads();
        int latent = config.getKvLoraRank();
        int ropeDims = config.getRopeDimensionCount();
        int queryWidth = config.getKeyLengthMla();
        int nopeDims = queryWidth - ropeDims;
        int valueDims = config.getValueLengthMla();
        int cacheWidth = latent + ropeDims;

        // --- query ---
        SDVariable query;
        if (config.getQueryLoraRank() > 0) {
            SDVariable queryLatent = linear(sd, "q_a_" + layerIdx, input, attnPrefix + "q_a_proj.weight",
                    prefix + ".attn_q_a.weight", weights, dtype);
            queryLatent = buildRMSNorm(sd, queryLatent, attnPrefix + "q_a_layernorm",
                    prefix + ".attn_q_a_norm", weights, config, dtype);
            query = linear(sd, "q_b_" + layerIdx, queryLatent, attnPrefix + "q_b_proj.weight",
                    prefix + ".attn_q_b.weight", weights, dtype);
        } else {
            query = linear(sd, "q_" + layerIdx, input, attnPrefix + "q_proj.weight",
                    prefix + ".attn_q.weight", weights, dtype);
        }
        SDVariable queryHeads = sd.reshape("q_heads_" + layerIdx, query,
                RoutedMoeFfn.shape(sd, input, heads, queryWidth));
        SDVariable queryNope = queryHeads.get(SDIndex.all(), SDIndex.all(), SDIndex.all(),
                SDIndex.interval(0, nopeDims));
        SDVariable queryRope = queryHeads.get(SDIndex.all(), SDIndex.all(), SDIndex.all(),
                SDIndex.interval(nopeDims, queryWidth));

        // --- shared latent key/value ---
        SDVariable latentAndRope = linear(sd, "kv_a_" + layerIdx, input, attnPrefix + "kv_a_proj_with_mqa.weight",
                prefix + ".attn_kv_a_mqa.weight", weights, dtype);
        SDVariable kvLatent = latentAndRope.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, latent));
        SDVariable keyRope = latentAndRope.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(latent, cacheWidth));
        kvLatent = buildRMSNorm(sd, kvLatent, attnPrefix + "kv_a_layernorm",
                prefix + ".attn_kv_a_norm", weights, config, dtype);

        // --- rotary ---
        SDVariable[] trig = ropeTables(sd, input, positionOffset, config);
        queryRope = rotateAdjacentPairs(sd, "q_pe_rope_" + layerIdx, queryRope, input, heads, ropeDims, trig, dtype);
        keyRope = sd.reshape(keyRope, RoutedMoeFfn.shape(sd, input, 1, ropeDims));
        keyRope = rotateAdjacentPairs(sd, "k_pe_rope_" + layerIdx, keyRope, input, 1, ropeDims, trig, dtype);

        // --- up-projections: W_UK [H, Dn, R] and W_UV^T [H, R, Dv] ---
        INDArray[] upProjections = latentUpProjections(config, weights, layerIdx);

        // --- Unabsorbed Flash-MLA prefill path (Strata v0.2.45: 6fb77d43b8 / 435aa60fa5 / 80c5166124) ---
        // When building a stateless prefill graph (keyCache == null && valueCache == null) and unabsorbed prefill
        // is enabled, decompress c_kv once via W_UK / W_UV so SDPA/FlashAttention runs at head width Dn + Dr (~192)
        // instead of absorbed latent width R + Dr (~576), cutting prefill attention FLOPs by 2.1x-3x while also
        // exposing the compact latent cache rows [c_kv, k_pe] / [c_kv, 0] for downstream absorbed decode.
        if (keyCache == null && valueCache == null && isUnabsorbedPrefillEnabled()) {
            return buildUnabsorbedPrefillAttention(sd, input, queryNope, queryRope, kvLatent, keyRope,
                    upProjections[0], upProjections[1], layerIdx, config, weights, dtype, causalMask);
        }

        // --- absorb W_UK into the query:  q_abs[h] = q_nope[h] @ W_UK[h]  ([Dn,R] per head) ---
        SDVariable keyUp = sd.var(attnPrefix + "k_up_proj.weight", upProjections[0]);
        SDVariable valueUp = sd.var(attnPrefix + "v_up_proj.weight", upProjections[1]);
        SDVariable queryNopeFlat = sd.reshape(queryNope.permute(2, 0, 1, 3), heads, -1, nopeDims);
        SDVariable absorbedFlat = headBatchedMatmul(sd, "q_absorbed_flat_" + layerIdx, queryNopeFlat, keyUp, dtype);
        SDVariable absorbed = sd.reshape(absorbedFlat,
                sd.stack(0, sd.constant((long) heads), sd.sizeAt(input, 0), sd.sizeAt(input, 1),
                        sd.constant((long) latent))).permute(1, 2, 0, 3);
        SDVariable absorbedQuery = sd.concat("q_latent_" + layerIdx, 3, absorbed, queryRope);

        // --- cache rows: key = [latent, rope], value = latent padded to the key width ---
        SDVariable latentHeads = sd.reshape(kvLatent, RoutedMoeFfn.shape(sd, input, 1, latent));
        SDVariable key = sd.concat("k_rope_" + layerIdx, 3, latentHeads, keyRope);
        SDVariable value = sd.concat("v_heads_" + layerIdx, 3, latentHeads, sd.zerosLike(keyRope));

        // --- attention over the cache (one KV head), scale mscale^2 / sqrt(Dn + Dr) ---
        SDVariable attended = sd.nn().dotProductAttentionV2("attn_out_" + layerIdx, absorbedQuery, value, key,
                null, null, keyCache, valueCache, cachePosition, causalMask,
                attentionScale(config), 0.0, false, false);
        SDVariable attendedLatent = attended.get(SDIndex.all(), SDIndex.all(), SDIndex.all(),
                SDIndex.interval(0, latent));

        // --- lift per head with W_UV and project out ---
        SDVariable latentFlat = sd.reshape(attendedLatent.permute(2, 0, 1, 3), heads, -1, latent);
        SDVariable valuesFlat = headBatchedMatmul(sd, "attn_values_flat_" + layerIdx, latentFlat, valueUp, dtype);
        SDVariable values = sd.reshape(valuesFlat,
                sd.stack(0, sd.constant((long) heads), sd.sizeAt(input, 0), sd.sizeAt(input, 1),
                        sd.constant((long) valueDims))).permute(1, 2, 0, 3);
        SDVariable flat = sd.reshape("attn_flat_" + layerIdx, values,
                RoutedMoeFfn.shape(sd, input, heads * valueDims));
        return linear(sd, "attn_proj_" + layerIdx, flat, attnPrefix + "o_proj.weight",
                prefix + ".attn_output.weight", weights, dtype);
    }

    /**
     * Unabsorbed Flash-MLA prefill path: decompresses {@code kvLatent} ({@code [B, S, R]}) once via dense GEMMs
     * {@code K_nope = c_kv @ W_UK_2d} ({@code [R, H*Dn]}) and {@code V_unabs = c_kv @ W_UV_2d} ({@code [R, H*Dv]}),
     * concatenates broadcast {@code keyRope} to width {@code Dn + Dr} (~192 vs absorbed 576), runs
     * {@code dotProductAttentionV2} at the compact unabsorbed head width, and projects out via {@code o_proj}.
     * Also materializes the compact latent cache tensors {@code k_rope_<layer>} and {@code v_heads_<layer>}
     * ({@code [B, S, 1, R + Dr]}) so disaggregated prefill can hand them straight to absorbed decode.
     */
    SDVariable buildUnabsorbedPrefillAttention(SameDiff sd, SDVariable input,
                                               SDVariable queryNope, SDVariable queryRope,
                                               SDVariable kvLatent, SDVariable keyRope,
                                               INDArray keyUpArr, INDArray valueUpArr,
                                               int layerIdx, ArchitectureConfig config,
                                               Map<String, INDArray> weights, DataType dtype,
                                               SDVariable causalMask) {
        String prefix = "blk." + layerIdx;
        String attnPrefix = "model.layers." + layerIdx + ".self_attn.";
        int heads = config.getNumAttentionHeads();
        int latent = config.getKvLoraRank();
        int ropeDims = config.getRopeDimensionCount();
        int queryWidth = config.getKeyLengthMla();
        int nopeDims = queryWidth - ropeDims;
        int valueDims = config.getValueLengthMla();

        // Preserve compact latent cache outputs [B, S, 1, R + Dr] for handoff to absorbed decode.
        SDVariable latentHeads = sd.reshape(kvLatent, RoutedMoeFfn.shape(sd, input, 1, latent));
        sd.concat("k_rope_" + layerIdx, 3, latentHeads, keyRope);
        sd.concat("v_heads_" + layerIdx, 3, latentHeads, sd.zerosLike(keyRope));

        // Decompress K_nope: c_kv [B, S, R] @ W_UK_2d [R, H * Dn] -> [B, S, H, Dn]
        INDArray kUp2d = keyUpArr.permute(2, 0, 1).dup('c').reshape(latent, (long) heads * nopeDims);
        SDVariable kUp2dVar = sd.var(attnPrefix + "k_up_unabs_2d.weight", kUp2d);
        SDVariable kNopeFlat = sd.mmul("k_nope_unabs_f32_" + layerIdx,
                GGMLDTypePolicy.castTo(kvLatent, "kv_latent_k_f32_" + layerIdx, DataType.FLOAT),
                GGMLDTypePolicy.castTo(kUp2dVar, "k_up_2d_f32_" + layerIdx, DataType.FLOAT));
        SDVariable kNope = sd.reshape(GGMLDTypePolicy.castTo(kNopeFlat, "k_nope_unabs_" + layerIdx, dtype),
                RoutedMoeFfn.shape(sd, input, heads, nopeDims));
        SDVariable kRopeBroadcast = sd.tile(keyRope, 1, 1, heads, 1);
        SDVariable keyFull = sd.concat("k_unabs_" + layerIdx, 3, kNope, kRopeBroadcast);

        // Decompress V: c_kv [B, S, R] @ W_UV_2d [R, H * Dv] -> [B, S, H, Dv]
        INDArray vUp2d = valueUpArr.permute(1, 0, 2).dup('c').reshape(latent, (long) heads * valueDims);
        SDVariable vUp2dVar = sd.var(attnPrefix + "v_up_unabs_2d.weight", vUp2d);
        SDVariable vUnabsFlat = sd.mmul("v_unabs_f32_" + layerIdx,
                GGMLDTypePolicy.castTo(kvLatent, "kv_latent_v_f32_" + layerIdx, DataType.FLOAT),
                GGMLDTypePolicy.castTo(vUp2dVar, "v_up_2d_f32_" + layerIdx, DataType.FLOAT));
        SDVariable vUnabs = sd.reshape(GGMLDTypePolicy.castTo(vUnabsFlat, "v_unabs_" + layerIdx, dtype),
                RoutedMoeFfn.shape(sd, input, heads, valueDims));

        // Match Q/K/V head width (Dn + Dr) when Dv < Dn + Dr by zero-padding trailing value columns,
        // keeping Q/K/V uniform across every dotProductAttentionV2 backend while still 2.1x-3x narrower than R + Dr.
        SDVariable valueFull;
        if (valueDims < queryWidth) {
            int padCols = queryWidth - valueDims;
            SDVariable padZeros = padCols == ropeDims
                    ? sd.zerosLike(kRopeBroadcast)
                    : sd.zerosLike(sd.reshape(
                            sd.tile(sd.zerosLike(queryRope.get(SDIndex.all(), SDIndex.all(), SDIndex.all(),
                                    SDIndex.interval(0, 1))), 1, 1, 1, padCols),
                            RoutedMoeFfn.shape(sd, input, heads, padCols)));
            valueFull = sd.concat("v_unabs_padded_" + layerIdx, 3, vUnabs, padZeros);
        } else {
            valueFull = vUnabs;
        }

        SDVariable queryFull = sd.concat("q_unabs_" + layerIdx, 3, queryNope, queryRope);
        SDVariable attended = sd.nn().dotProductAttentionV2("attn_out_" + layerIdx, queryFull, valueFull, keyFull,
                null, null, null, null, null, causalMask,
                attentionScale(config), 0.0, false, false);
        SDVariable values = (valueDims < queryWidth)
                ? attended.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.interval(0, valueDims))
                : attended;
        SDVariable flat = sd.reshape("attn_flat_" + layerIdx, values,
                RoutedMoeFfn.shape(sd, input, heads * valueDims));
        return linear(sd, "attn_proj_" + layerIdx, flat, attnPrefix + "o_proj.weight",
                prefix + ".attn_output.weight", weights, dtype);
    }

    /** {@code activation @ weight^T} for a GGUF {@code [N, K]} weight registered under {@code variableName}. */
    private static SDVariable linear(SameDiff sd, String name, SDVariable activation, String variableName,
            String weightKey, Map<String, INDArray> weights, DataType dtype) {
        INDArray weight = weights.get(weightKey);
        if (weight == null) {
            throw new IllegalStateException("DeepSeek-V3 attention is missing required tensor: " + weightKey);
        }
        SDVariable variable = sd.var(variableName, weight);
        return QuantizedLinear.matMul(sd, name, activation, variable, weights, weightKey, dtype);
    }

    /**
     * Batched {@code [H, M, K] x [H, K, N] -> [H, M, N]} with FP32 accumulation, returned in {@code dtype}.
     * Both operands share the leading head dimension, so no broadcasting is involved.
     */
    private static SDVariable headBatchedMatmul(SameDiff sd, String name, SDVariable left, SDVariable right,
            DataType dtype) {
        SDVariable product = sd.mmul(name + "_f32", GGMLDTypePolicy.castTo(left, name + "_left_f32", DataType.FLOAT),
                GGMLDTypePolicy.castTo(right, name + "_right_f32", DataType.FLOAT));
        return GGMLDTypePolicy.castTo(product, name, dtype);
    }

    /**
     * The two up-projections as batched right operands: {@code [H, Dn, R]} (W_UK per head, applied to
     * {@code q_nope}) and {@code [H, R, Dv]} (W_UV transposed per head, applied to the attention output).
     * GGUF {@code attn_k_b} is row-major {@code [H, R, Dn]} and {@code attn_v_b} is {@code [H, Dv, R]}
     * (ggml ne {Dn, R, H} and {R, Dv, H}); the legacy unsplit {@code attn_kv_b} is row-major
     * {@code [H * (Dn + Dv), R]} with each head's K rows before its V rows.
     */
    private static INDArray[] latentUpProjections(ArchitectureConfig config, Map<String, INDArray> weights,
            int layerIdx) {
        String prefix = "blk." + layerIdx;
        int heads = config.getNumAttentionHeads();
        int latent = config.getKvLoraRank();
        int nopeDims = config.getKeyLengthMla() - config.getRopeDimensionCount();
        int valueDims = config.getValueLengthMla();
        String keyUpKey = prefix + ".attn_k_b.weight";
        String valueUpKey = prefix + ".attn_v_b.weight";
        String unsplitKey = prefix + ".attn_kv_b.weight";
        INDArray keyUp = weights.get(keyUpKey);
        if (keyUp != null) {
            INDArray valueUp = weights.get(valueUpKey);
            requireShape(weights, keyUpKey, keyUp, heads, latent, nopeDims);
            requireShape(weights, valueUpKey, valueUp, heads, valueDims, latent);
            return new INDArray[] {keyUp.permute(0, 2, 1).dup(), valueUp.permute(0, 2, 1).dup()};
        }
        INDArray unsplit = weights.get(unsplitKey);
        requireShape(weights, unsplitKey, unsplit, (long) heads * (nopeDims + valueDims), latent);
        INDArray perHead = unsplit.reshape(heads, nopeDims + valueDims, latent);
        INDArray keyRows = perHead.get(NDArrayIndex.all(), NDArrayIndex.interval(0, nopeDims),
                NDArrayIndex.all()).dup();
        INDArray valueRows = perHead.get(NDArrayIndex.all(), NDArrayIndex.interval(nopeDims, nopeDims + valueDims),
                NDArrayIndex.all()).permute(0, 2, 1).dup();
        return new INDArray[] {keyRows, valueRows};
    }

    private static void requireShape(Map<String, INDArray> weights, String key, INDArray tensor, long... expected) {
        if (weights.containsKey(key + ".__q__")) {
            throw new IllegalStateException("DeepSeek-V3 attention tensor " + key
                    + " is GGML block-packed; the latent up-projections must be dense");
        }
        if (!Arrays.equals(tensor.shape(), expected)) {
            throw new IllegalStateException("DeepSeek-V3 attention tensor " + key + " must have shape "
                    + Arrays.toString(expected) + ", got " + Arrays.toString(tensor.shape()));
        }
    }

    /**
     * Softmax scale of the attention logits: {@code mscale^2 / sqrt(qk_nope + qk_rope)} where
     * {@code mscale = 1 + yarn_log_multiplier * ln(rope_scaling_factor)} (llama.cpp {@code deepseek2.cpp}
     * {@code kq_scale}, HF {@code DeepseekV3Attention.scaling}). The score width is the un-absorbed head
     * width {@code Dn + Dr}, not the cache width {@code R + Dr}.
     */
    static double attentionScale(ArchitectureConfig config) {
        double factor = config.getRopeScalingFactor();
        double mscale = factor > 1.0 ? 1.0 + config.getRopeYarnLogMultiplier() * Math.log(factor) : 1.0;
        return mscale * mscale / Math.sqrt(config.getKeyLengthMla());
    }

    // ========================================================================
    // YaRN rotary tables and adjacent-pair rotation
    // ========================================================================

    /**
     * YaRN-blended inverse frequencies, one per rotary pair (ggml {@code rope_yarn} with
     * {@code ext_factor = 1}; HF {@code _compute_yarn_parameters}). Without scaling this is the plain
     * {@code base^(-2i/dims)}. The attention-factor part of YaRN cancels against the softmax scale
     * (llama.cpp {@code yarn_attn_factor_adjust}), so cos/sin stay unscaled.
     */
    static float[] yarnInverseFrequencies(ArchitectureConfig config) {
        int dims = config.getRopeDimensionCount();
        int pairs = dims / 2;
        double base = config.getRopeFreqBase();
        double factor = config.getRopeScalingFactor();
        float[] inverse = new float[pairs];
        if (factor <= 1.0) {
            for (int i = 0; i < pairs; i++) {
                inverse[i] = (float) Math.pow(base, -2.0 * i / dims);
            }
            return inverse;
        }
        int originalContext = config.getRopeOriginalContextLength() > 0
                ? config.getRopeOriginalContextLength() : config.getContextLength();
        double low = Math.max(0.0, Math.floor(correctionDimension(config.getRopeYarnBetaFast(), dims, base,
                originalContext)));
        double high = Math.min(dims - 1.0, Math.ceil(correctionDimension(config.getRopeYarnBetaSlow(), dims, base,
                originalContext)));
        for (int i = 0; i < pairs; i++) {
            double extrapolated = Math.pow(base, -2.0 * i / dims);
            double interpolated = extrapolated / factor;
            double ramp = Math.min(1.0, Math.max(0.0, (i - low) / Math.max(0.001, high - low)));
            double extrapolationWeight = 1.0 - ramp;
            inverse[i] = (float) (interpolated * (1.0 - extrapolationWeight) + extrapolated * extrapolationWeight);
        }
        return inverse;
    }

    /** Rotary dimension at which a frequency completes {@code rotations} turns over the original context. */
    private static double correctionDimension(double rotations, int dims, double base, int originalContext) {
        return dims * Math.log(originalContext / (rotations * 2.0 * Math.PI)) / (2.0 * Math.log(base));
    }

    /** {@code {cos, sin}} of {@code position * inverseFrequency}, each {@code [1, seq, 1, dims/2]} FP32. */
    private static SDVariable[] ropeTables(SameDiff sd, SDVariable reference, SDVariable positionOffset,
            ArchitectureConfig config) {
        float[] inverse = yarnInverseFrequencies(config);
        SDVariable positions = sd.range(sd.constant(0L), sd.sizeAt(reference, 1), sd.constant(1L), DataType.INT64)
                .add(positionOffset).castTo(DataType.FLOAT).reshape(1, -1, 1, 1);
        SDVariable frequencies = sd.constant(Nd4j.createFromArray(inverse)).reshape(1, 1, 1, inverse.length);
        SDVariable angle = positions.mul(frequencies);
        return new SDVariable[] {sd.math().cos(angle), sd.math().sin(angle)};
    }

    /**
     * Rotate adjacent pairs {@code (x[2i], x[2i+1])} of the last axis by the tabulated angles:
     * {@code (a, b) -> (a cos - b sin, a sin + b cos)} (ggml {@code LLAMA_ROPE_TYPE_NORM}).
     *
     * @param x         {@code [batch, seq, heads, dims]}
     * @param reference tensor whose dynamic batch and sequence sizes shape the intermediates
     */
    private static SDVariable rotateAdjacentPairs(SameDiff sd, String name, SDVariable x, SDVariable reference,
            int heads, int dims, SDVariable[] trig, DataType dtype) {
        SDVariable floating = GGMLDTypePolicy.castTo(x, name + "_f32", DataType.FLOAT);
        SDVariable pairs = sd.reshape(floating, RoutedMoeFfn.shape(sd, reference, heads, dims / 2, 2));
        SDVariable even = pairs.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.point(0));
        SDVariable odd = pairs.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.point(1));
        SDVariable rotatedEven = even.mul(trig[0]).sub(odd.mul(trig[1]));
        SDVariable rotatedOdd = even.mul(trig[1]).add(odd.mul(trig[0]));
        SDVariable merged = sd.stack(4, rotatedEven, rotatedOdd);
        SDVariable flat = sd.reshape(merged, RoutedMoeFfn.shape(sd, reference, heads, dims));
        return sd.identity(name, GGMLDTypePolicy.castTo(flat, name + "_storage", dtype));
    }
}
