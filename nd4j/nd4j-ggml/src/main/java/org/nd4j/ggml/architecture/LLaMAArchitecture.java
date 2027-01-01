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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRuleWithPrefix;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PagedAttentionForward;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PagedKvAppend;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.autodiff.samediff.SDIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Architecture handler for LLaMA and LLaMA-derived models.
 *
 * Handles the decoder-only transformers that share the LLaMA pattern: RMSNorm,
 * GQA, SwiGLU FFN, RoPE.  A GGUF architecture belongs to this trunk by exact name
 * only (see {@link #getSupportedVariants()}): LLaMA 1-3, Qwen, Qwen2, Qwen3,
 * Qwen3.5, Yi, DeepSeek and InternLM.  A name that merely contains {@code llama}
 * or {@code qwen} (qwen2moe, qwen3moe, qwen3next, qwen35moe, ...) is not claimed:
 * those trunks need routed or shared-expert-gated MoE and grouped gated-delta
 * heads, which this class does not build, so {@link ArchitectureRegistry}
 * refuses them with an {@link UnsupportedArchitectureException}.
 *
 * <p>Qwen3.5 hybrid models are supported with two layer types:</p>
 * <ul>
 *   <li><b>Full attention layers</b>: Separate Q/K/V with QK norms and output gating</li>
 *   <li><b>GDN (Gated Delta Network) layers</b>: Linear attention with SSM recurrence</li>
 * </ul>
 */
@Slf4j
public class LLaMAArchitecture implements ModelArchitecture, MtpBlockHost {

    private static final Set<String> SUPPORTED_VARIANTS = Set.of(
            "llama", "llama2", "llama3", "codellama",
            "yi", "deepseek",
            "qwen", "qwen2", "qwen3", "qwen3.5", "qwen35",
            "internlm", "internlm2",
            "exaone",
            "mimo", "mimo2"
    );

    @Override
    public String getName() {
        return "llama";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return SUPPORTED_VARIANTS;
    }

    /** Exact membership of {@link #getSupportedVariants()}, compared case-insensitively. */
    @Override
    public boolean canHandle(GGMLMetadata metadata) {
        String arch = metadata.getArchitecture();
        if (arch == null) return false;

        return SUPPORTED_VARIANTS.contains(arch.toLowerCase(Locale.ROOT));
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "chatml"; // Qwen, InternLM use ChatML; LLaMA3 uses a variant but ChatML is safe default
    }

    @Override
    public String getModelSystemProperty() {
        return "llama.gguf.path";
    }

    /** Override for grouped recurrent attention; equal Q/K/V heads remain the GGUF default. */
    protected int getGdnKeyHeads(int valueHeads) {
        return valueHeads;
    }

    /**
     * The gated-delta value-head order this architecture's GGUF tensors use: one of
     * {@link ArchitectureConfig#GDN_V_HEADS_GROUPED} (value head h reads q/k head
     * {@code h / group}, the GatedDeltaRule op's own contract and the qwen3next converter
     * order) or {@link ArchitectureConfig#GDN_V_HEADS_TILED} (value head h reads q/k head
     * {@code h % n_k}, the qwen35 converter's order for
     * {@code linear_num_key_heads != linear_num_value_heads}). The default states GROUPED,
     * which is exact for every equal-head model and for the grouped converter; an
     * architecture whose converter tiles unequal heads overrides this. The builder refuses
     * an unequal-head model whose declared order cannot hold
     * ({@code n_v % n_k != 0} under GROUPED) instead of inferring one silently.
     */
    protected int gdnValueHeadOrder() {
        return ArchitectureConfig.GDN_V_HEADS_GROUPED;
    }

    /**
     * The order for a call whose head counts the builder has resolved: families whose converter
     * switches by geometry (qwen35moe: TILED for {@code linear_num_key_heads !=
     * linear_num_value_heads}, the two orders coinciding for equal heads) override this and
     * return per geometry; every other family keeps the constant declaration.
     */
    protected int gdnValueHeadOrder(int valueHeads, int keyHeads) {
        return gdnValueHeadOrder();
    }

    /** Some architectures multiply RMS gamma before the final storage cast. */
    protected boolean multiplyNormInFloat() {
        return false;
    }

    /**
     * Whether the standard separate-Q/K/V attention applies Q and K per head with
     * {@code attn_q_norm} / {@code attn_k_norm} before RoPE. The standard path now applies
     * them whenever the GGUF carries the tensors (the converter writes them exactly for the
     * families that train with them), so this override is no longer the gate: it remains as
     * an explicit statement for a family that needs more than presence (off for the
     * LLaMA-style default, whose GGUFs never carry the tensors, so existing graphs are
     * unchanged either way).
     */
    protected boolean appliesQkNorm() {
        return false;
    }

    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        ArchitectureConfig config = ModelArchitecture.super.getConfig(metadata);
        String arch = metadata.getArchitecture();
        if (arch != null) {
            String lower = arch.toLowerCase(Locale.ROOT);
            // llama.cpp's qwen35 converter stores unequal-head GDN value-side tensors
            // (v, gate z, beta, alpha, ssm_a, dt_bias, ssm_out) in TILED order (value head h
            // pairs with key head h % n_k). Equal-head models (e.g. Qwen3.5-0.8B) coincide
            // with GROUPED, and SafeTensors Qwen3.5 builds ArchitectureConfig directly in
            // HuggingFace GROUPED order.
            if (("qwen35".equals(lower) || "qwen3.5".equals(lower))
                    && metadata.getSsmGroupCount() > 0
                    && metadata.getSsmTimeStepRank() > 0
                    && metadata.getSsmGroupCount() != metadata.getSsmTimeStepRank()) {
                config.setGdnValueHeadOrder(ArchitectureConfig.GDN_V_HEADS_TILED);
            }
        }
        return config;
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        return buildGraph(getConfig(metadata), weights, options);
    }

    /** Build from format-independent configuration and canonical logical weight names. */
    public SameDiff buildGraph(ArchitectureConfig config, Map<String, INDArray> weights, ConversionOptions options) {
        return buildGraph(SameDiff.create(), config, weights, options);
    }

    /** Caller-owned graph overload permits deterministic cleanup if construction fails. */
    public SameDiff buildGraph(SameDiff sd, ArchitectureConfig config,
            Map<String, INDArray> weights, ConversionOptions options) {

        DataType dtype = options.getTargetDataType();
        log.info("Building LLaMA graph: {} target layers, {} MTP layers, hidden={}, heads={}, kv_heads={}, headDim={}, " +
                "ropeFreqBase={}, ropeNDim={}, layerNormEps={}, fullAttnInterval={}, dtype={}",
                config.getNumLayers(), config.getNumMtpLayers(), config.getHiddenSize(),
                config.getNumAttentionHeads(), config.getNumKVHeads(), config.getHeadDimension(),
                config.getRopeFreqBase(), config.getRopeDimensionCount(),
                config.getLayerNormEpsilon(), config.getFullAttentionInterval(), dtype);

        // Input placeholder: [batch, seq_len]
        boolean forTraining = options != null && options.isForTraining() && !options.isPagedKvAttention();

        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);

        // KV cache placeholders are only needed for autoregressive inference. When building a
        // training graph (options.isForTraining() == true), omit KV-cache/decode placeholders so
        // callers only need to feed input_ids and attention uses pure causal self-attention with
        // working backward passes (DotProductAttentionV2Bp / FusedRoPEBp).
        SDVariable positionOffset = forTraining ? null : sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = forTraining ? null : sd.placeHolder("cache_position", DataType.INT64);
        SDVariable actualSequenceLength = forTraining ? null : sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable causalMask = forTraining ? null : sd.placeHolder("_causal_mask", DataType.FLOAT, -1, -1, -1, -1);

        // Per-layer KV cache placeholders (only for cacheable attention layers, not GDN)
        int cacheHeads = kvCacheHeads(config);
        int cacheKeyDim = kvCacheKeyDim(config);
        int cacheValueDim = kvCacheValueDim(config);
        Map<Integer, SDVariable> keyCachePlaceholders = new HashMap<>();
        Map<Integer, SDVariable> valueCachePlaceholders = new HashMap<>();
        // GDN recurrent state placeholders (only for linear_attention layers)
        Map<Integer, SDVariable> gdnStatePlaceholders = new HashMap<>();
        Map<Integer, SDVariable> convStatePlaceholders = new HashMap<>();
        if (!forTraining) {
            for (int layer = 0; layer < config.getNumLayers(); layer++) {
                String layerType = getLayerType(config, layer);
                if (!"linear_attention".equals(layerType)) {
                    // Cacheable layer: [batch, maxKvLen, numKVHeads, headDim]
                    // Note: when kvQuantFormat > 0, GenerationPipeline manages INT8-compressed storage
                    // (quantizedKvBuffers) alongside these float placeholders (staticKvBuffers). The graph
                    // always receives float KV - the dequantize step happens in Java before each decode batch.
                    SDVariable keyCache = sd.placeHolder("past_key_values." + layer + ".key",
                            dtype, -1, -1, cacheHeads, cacheKeyDim);
                    SDVariable valueCache = sd.placeHolder("past_key_values." + layer + ".value",
                            dtype, -1, -1, cacheHeads, cacheValueDim);
                    keyCachePlaceholders.put(layer, keyCache);
                    valueCachePlaceholders.put(layer, valueCache);
                } else {
                    // GDN recurrent state: [batch, numGdnHeads, headDimKV, headDimKV]
                    // Qwen3.5 performs the Gated Delta Rule and retains its recurrent state in
                    // FP32 even when the surrounding model runs in FP16/BF16.
                    SDVariable gdnStateIn = sd.placeHolder(
                            "past_gdn_state." + layer, GGMLDTypePolicy.accumulationType(dtype),
                            -1, -1, -1, -1);
                    gdnStatePlaceholders.put(layer, gdnStateIn);
                    // CausalConv1d state: [batch, convDim, kernelSize-1]
                    // Retain in FP32 accumulation precision matching gdn_qkv_ (matMulAccumOutput)
                    // so multi-row speculative windows and chained single-token decode observe
                    // bit-identical conv history with zero FP16/BF16 state round-trip truncation.
                    SDVariable convStateIn = sd.placeHolder(
                            "past_conv_state." + layer, GGMLDTypePolicy.accumulationType(dtype),
                            -1, -1, -1);
                    convStatePlaceholders.put(layer, convStateIn);
                }
            }
        }

        // Token embeddings: [vocab_size, hidden_size]
        INDArray tokenEmbedWeight = weights.get("token_embd.weight");
        if (tokenEmbedWeight == null) {
            throw new IllegalStateException("Missing token embedding weights");
        }
        SDVariable tokenEmbed = sd.var("model.embed_tokens.weight", tokenEmbedWeight);

        // Gather only the prompt rows from compact embedding storage, then restore the
        // model working dtype. Casting gathered rows avoids a full-table FP16 -> FP32 copy.
        boolean compactEmbedding = tokenEmbed.dataType() != dtype;
        SDVariable hidden = sd.gather(
                compactEmbedding ? "embedded_storage" : "embedded", tokenEmbed, inputIds, 0);
        hidden = GGMLDTypePolicy.castTo(hidden, "embedded", dtype);

        // Build transformer layers
        List<String> outputNames = new ArrayList<>();
        for (int layer = 0; layer < config.getNumLayers(); layer++) {
            SDVariable gdnState = gdnStatePlaceholders.get(layer);
            SDVariable convState = convStatePlaceholders.get(layer);
            hidden = buildTransformerBlock(sd, hidden, layer, config, weights, dtype,
                    positionOffset, cachePosition, actualSequenceLength, causalMask,
                    keyCachePlaceholders.get(layer),
                    valueCachePlaceholders.get(layer),
                    gdnState, convState);

            // Register per-layer K/V outputs for prefill extraction (inference only)
            if (!forTraining) {
                String layerType = getLayerType(config, layer);
                if (!"linear_attention".equals(layerType)) {
                    outputNames.add("k_rope_" + layer);
                    outputNames.add("v_heads_" + layer);
                } else {
                    outputNames.add("gdn_state_out_" + layer);
                    outputNames.add("conv_state_out_" + layer);
                    if (config.isExportRecurrentStatePrefixes()) {
                        // Accepted-prefix capture: register the checkpoint tensors so
                        // the controller's layer/state binding map can resolve them.
                        outputNames.add("gdn_state_prefix_" + layer);
                        outputNames.add("conv_state_prefix_" + layer);
                    }
                }
            }
        }

        // MTP consumes the target trunk hidden state AFTER the final output norm
        // (vLLM/llama.cpp contract: the predictor target input is the same post-norm
        // state the lm_head consumes, not the raw last transformer block output).
        // Keep it as an explicit output only for GGUFs that bundle a predictor.
        // Uses sd.identity: aliases the upstream model.norm result buffer so the
        // graph does not allocate a separate slot for the handoff. The identity must
        // be built AFTER buildRMSNorm so it exports the POST-norm hidden; the
        // buffer-protection rationale from the pre-norm placement still applies to
        // the post-norm result feeding both this handoff and the lm_head matmul
        // (a separate mul/add node would allocate a NEW slot the buffer allocator
        // then reuses as the lm_logits matmul accumulator, clobbering the value).
        // Final RMS normalization
        hidden = buildRMSNorm(sd, hidden, "model.norm", weights, config, dtype);

        if (config.getNumMtpLayers() > 0) {
            hidden = sd.identity("target_hidden_states", hidden);
            outputNames.add("target_hidden_states");
        }

        // Output projection (LM head). Preserve tied-weight identity instead of registering the
        // embedding INDArray a second time: SDZ serializes graph variables independently, so a
        // duplicate lm_head variable would add another full vocabulary table to the bundle.
        INDArray outputWeight = weights.get("output.weight");
        SDVariable lmHead = outputWeight == null
                ? tokenEmbed
                : sd.var("lm_head.weight", outputWeight);

        // Full logits are useful to general graph consumers, but generation-only mobile bundles
        // consume only the final position. Omitting this branch prevents allocation of
        // [batch, sequence, vocabulary] during prefill.
        // MTP verification consumes every row of the target window, not just its last row.
        if (!options.isLastPositionLogitsOnly() || config.getNumMtpLayers() > 0) {
            // Upcast to FP32: hidden=1024 dot products easily overflow FP16 (?65504) at vocab scale.
            QuantizedLinear.matMulFloatOutput(
                    sd, "lm_logits", hidden, lmHead, weights, "output.weight", dtype);
            outputNames.add("lm_logits");
        }

        // Last-position logits: [batch, 1, vocab_size] - TTFT optimisation.
        // Slice the hidden states at actual_sequence_length-1 (runtime-derived, NOT a baked
        // constant) BEFORE the lm_head matmul so fixed-buffer right padding is ignored and DSP
        // can skip computing logits for all padded sequence positions.
        // For decode (S=1) this is identical to lm_logits[:, 0, :]; both outputs resolve
        // to the same value and DSP will naturally merge them via shared computation.
        //
        // Implementation: slice hidden [B, S, H] -> [B, 1, H] at seq-dim index S-1.
        // begin = [0, S-1, 0], size = [B, 1, H] - all shape-derived via sizeAt.
        if (!forTraining) {
            SDVariable batchSize = sd.sizeAt(hidden, 0);
            SDVariable hiddenDim = sd.sizeAt(hidden, 2);
            SDVariable one       = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
            SDVariable actualLast = actualSequenceLength.sub(one);
            SDVariable zero      = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
            // begin: [0, actual_sequence_length-1, 0] - ignore fixed-buffer right padding.
            SDVariable beginVec = sd.stack("lm_last_begin", 0, zero, actualLast, zero);
            // size:  [B, 1, H]    - shape [3], dtype INT64
            SDVariable sizeVec  = sd.stack("lm_last_size",  0, batchSize, one, hiddenDim);
            SDVariable hiddenLast = sd.slice("hidden_last", hidden, beginVec, sizeVec);
            QuantizedLinear.matMulFloatOutput(sd, "lm_logits_last", hiddenLast, lmHead, weights, "output.weight", dtype);
            outputNames.add("lm_logits_last");
        }

        if (config.getNumMtpLayers() > 0) {
            buildMtpBranch(sd, config, weights, dtype, tokenEmbed, lmHead, outputNames);
        }

        sd.setOutputs(outputNames);

        return sd;
    }

    /**
     * Build a batched multi-stream paged decode graph for continuous batching.
     *
     * <p>Unlike {@link #buildGraph} (which uses a single scalar {@code position_offset} and
     * dense {@code [1, maxKvLen, kvHeads, headDim]} cache), this graph executes {@code B}
     * concurrent decode sequences at independent per-stream positions in a single forward pass:</p>
     * <ul>
     *   <li>{@code input_ids}: {@code [B, 1]} INT64</li>
     *   <li>{@code rope_cos}, {@code rope_sin}: {@code [B, 1, headDim/2]} FLOAT (per-stream RoPE)</li>
     *   <li>{@code page_tables}: {@code [B, maxBlocksPerSeq]} INT32</li>
     *   <li>{@code pre_context_lens}: {@code [B]} INT32 (lengths before this decode token; negative or -1 page-table skips padding lanes)</li>
     *   <li>{@code context_lens}: {@code [B]} INT32 (lengths including this decode token; 0 zeros padding lanes)</li>
     *   <li>{@code kv_pool_key.L}, {@code kv_pool_value.L}: {@code [numBlocks, blockSize, kvHeads, headDim]}</li>
     * </ul>
     */
    @Override
    public boolean supportsPagedDecodeGraph(GGMLMetadata metadata) {
        if (metadata == null) {
            return false;
        }
        ArchitectureConfig config = getConfig(metadata);
        if (config.getNumLayers() <= 0 || config.getNumKVHeads() <= 0) {
            return false;
        }
        for (int layer = 0; layer < config.getNumLayers(); layer++) {
            if ("linear_attention".equals(getLayerType(config, layer))) {
                return false;
            }
        }
        return true;
    }

    @Override
    public SameDiff buildPagedDecodeGraph(GGMLMetadata metadata, Map<String, INDArray> weights,
                                          ConversionOptions options) {
        return buildPagedDecodeGraph(getConfig(metadata), weights, options);
    }

    public SameDiff buildPagedDecodeGraph(ArchitectureConfig config, Map<String, INDArray> weights,
            ConversionOptions options) {
        return buildPagedDecodeGraph(SameDiff.create(), config, weights, options);
    }

    /** Caller-owned graph overload for {@link #buildPagedDecodeGraph(ArchitectureConfig, Map, ConversionOptions)}. */
    public SameDiff buildPagedDecodeGraph(SameDiff sd, ArchitectureConfig config,
            Map<String, INDArray> weights, ConversionOptions options) {
        DataType dtype = options.getTargetDataType();
        int blockSize = Math.max(1, options.getPagedKvBlockSize());

        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, 1);
        SDVariable ropeCos = sd.placeHolder("rope_cos", DataType.FLOAT, -1, 1, -1);
        SDVariable ropeSin = sd.placeHolder("rope_sin", DataType.FLOAT, -1, 1, -1);
        SDVariable pageTables = sd.placeHolder("page_tables", DataType.INT32, -1, -1);
        SDVariable preContextLens = sd.placeHolder("pre_context_lens", DataType.INT32, -1);
        SDVariable contextLens = sd.placeHolder("context_lens", DataType.INT32, -1);

        int cacheHeads = kvCacheHeads(config);
        int cacheKeyDim = kvCacheKeyDim(config);
        int cacheValueDim = kvCacheValueDim(config);

        INDArray tokenEmbedWeight = weights.get("token_embd.weight");
        if (tokenEmbedWeight == null) {
            throw new IllegalStateException("Missing token embedding weights");
        }
        SDVariable tokenEmbed = sd.var("model.embed_tokens.weight", tokenEmbedWeight);
        boolean compactEmbedding = tokenEmbed.dataType() != dtype;
        SDVariable hidden = sd.gather(
                compactEmbedding ? "embedded_storage" : "embedded", tokenEmbed, inputIds, 0);
        hidden = GGMLDTypePolicy.castTo(hidden, "embedded", dtype);

        List<String> outputNames = new ArrayList<>();
        for (int layer = 0; layer < config.getNumLayers(); layer++) {
            String layerType = getLayerType(config, layer);
            if ("linear_attention".equals(layerType)) {
                throw new UnsupportedOperationException(
                        "buildPagedDecodeGraph does not yet support hybrid linear_attention layers (layer " + layer + ")");
            }
            SDVariable keyPool = sd.placeHolder("kv_pool_key." + layer, dtype, -1, blockSize, cacheHeads, cacheKeyDim);
            SDVariable valPool = sd.placeHolder("kv_pool_value." + layer, dtype, -1, blockSize, cacheHeads, cacheValueDim);

            String prefix = "blk." + layer;
            SDVariable normed = buildRMSNorm(sd, hidden,
                    "model.layers." + layer + ".input_layernorm",
                    prefix + ".attn_norm", weights, config, dtype);
            SDVariable attnOut = buildPagedSeparateQKVAttention(sd, normed, layer, config, weights, dtype,
                    ropeCos, ropeSin, pageTables, preContextLens, contextLens, keyPool, valPool, blockSize,
                    options.isEnableRuntimeLoraHooks());
            String postAttnNormKey = weights.containsKey(prefix + ".post_attention_norm.weight")
                    ? prefix + ".post_attention_norm"
                    : prefix + ".ffn_norm";
            SDVariable[] skipNormOut = buildSkipRMSNorm(sd, attnOut, hidden,
                    "model.layers." + layer + ".post_attention_layernorm",
                    "post_attn_" + layer, postAttnNormKey, weights, config, dtype);
            SDVariable ffnNormed = skipNormOut[0];
            SDVariable postAttn = skipNormOut[1];
            SDVariable ffnOut = buildFeedForward(sd, ffnNormed, layer, config, weights, dtype,
                    options.isEnableRuntimeLoraHooks());
            hidden = postAttn.add("layer_out_" + layer, ffnOut);

            outputNames.add("k_rope_" + layer);
            outputNames.add("v_heads_" + layer);
        }

        hidden = buildRMSNorm(sd, hidden, "model.norm", weights, config, dtype);
        INDArray outputWeight = weights.get("output.weight");
        SDVariable lmHead = outputWeight == null
                ? tokenEmbed
                : sd.var("lm_head.weight", outputWeight);
        QuantizedLinear.matMulFloatOutput(
                sd, "lm_logits", hidden, lmHead, weights, "output.weight", dtype);
        outputNames.add("lm_logits");

        sd.setOutputs(outputNames);
        return sd;
    }

    private SDVariable buildPagedSeparateQKVAttention(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            SDVariable ropeCos, SDVariable ropeSin,
            SDVariable pageTables, SDVariable preContextLens, SDVariable contextLens,
            SDVariable keyPool, SDVariable valPool, int blockSize,
            boolean enableRuntimeLoraHooks) {

        String prefix = "blk." + layerIdx;
        int numKVHeads = config.getNumKVHeads();

        INDArray qWeight = weights.get(prefix + ".attn_q.weight");
        INDArray kWeight = weights.get(prefix + ".attn_k.weight");
        INDArray vWeight = weights.get(prefix + ".attn_v.weight");
        INDArray qkvWeight = weights.get(prefix + ".attn_qkv.weight");
        INDArray oWeight = weights.get(prefix + ".attn_output.weight");
        boolean fusedQkv = (qWeight == null || kWeight == null || vWeight == null) && qkvWeight != null;
        if ((!fusedQkv && (qWeight == null || kWeight == null || vWeight == null)) || oWeight == null) {
            throw new IllegalStateException("Layer " + layerIdx + " paged attention is missing Q/K/V/O weights");
        }

        int headDim = config.getHeadDimension();
        int actualNumHeads;
        String attnPrefix = "model.layers." + layerIdx + ".self_attn.";
        SDVariable wo = sd.var(attnPrefix + "o_proj.weight", oWeight);
        SDVariable q;
        SDVariable k;
        SDVariable v;
        if (fusedQkv) {
            int qkvOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_qkv.weight", qkvWeight);
            actualNumHeads = config.getNumAttentionHeads();
            if (headDim <= 0) {
                headDim = qkvOutDim / (actualNumHeads + 2 * numKVHeads);
            }
            int qDim = actualNumHeads * headDim;
            int kvDim = numKVHeads * headDim;
            SDVariable wqkv = sd.var(attnPrefix + "qkv_proj.weight", qkvWeight);
            SDVariable qkv = QuantizedLinear.matMul(sd, "qkv_" + layerIdx, input, wqkv, weights, prefix + ".attn_qkv.weight", dtype);
            INDArray qkvBias = weights.get(prefix + ".attn_qkv.bias");
            if (qkvBias != null) {
                qkv = qkv.add(sd.var(attnPrefix + "qkv_proj.bias", qkvBias));
            }
            q = sd.slice("q_" + layerIdx, qkv, new int[]{0, 0, 0}, new int[]{-1, -1, qDim});
            k = sd.slice("k_" + layerIdx, qkv, new int[]{0, 0, qDim}, new int[]{-1, -1, kvDim});
            v = sd.slice("v_" + layerIdx, qkv, new int[]{0, 0, qDim + kvDim}, new int[]{-1, -1, kvDim});
        } else {
            int kOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_k.weight", kWeight);
            int qOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_q.weight", qWeight);
            if (headDim <= 0) {
                headDim = kOutDim / numKVHeads;
            }
            actualNumHeads = qOutDim / headDim;

            SDVariable wq = sd.var(attnPrefix + "q_proj.weight", qWeight);
            SDVariable wk = sd.var(attnPrefix + "k_proj.weight", kWeight);
            SDVariable wv = sd.var(attnPrefix + "v_proj.weight", vWeight);

            q = QuantizedLinear.matMul(sd, "q_" + layerIdx, input, wq, weights, prefix + ".attn_q.weight", dtype);
            k = QuantizedLinear.matMul(sd, "k_" + layerIdx, input, wk, weights, prefix + ".attn_k.weight", dtype);
            v = QuantizedLinear.matMul(sd, "v_" + layerIdx, input, wv, weights, prefix + ".attn_v.weight", dtype);

            INDArray qBias = weights.get(prefix + ".attn_q.bias");
            INDArray kBias = weights.get(prefix + ".attn_k.bias");
            INDArray vBias = weights.get(prefix + ".attn_v.bias");
            if (qBias != null) q = q.add(sd.var(attnPrefix + "q_proj.bias", qBias));
            if (kBias != null) k = k.add(sd.var(attnPrefix + "k_proj.bias", kBias));
            if (vBias != null) v = v.add(sd.var(attnPrefix + "v_proj.bias", vBias));
        }

        if (enableRuntimeLoraHooks) {
            int hiddenSize = config.getHiddenSize();
            q = applyInGraphRuntimeLora(sd, input, q, "lora_q", layerIdx, hiddenSize, actualNumHeads * headDim, dtype);
            k = applyInGraphRuntimeLora(sd, input, k, "lora_k", layerIdx, hiddenSize, numKVHeads * headDim, dtype);
            v = applyInGraphRuntimeLora(sd, input, v, "lora_v", layerIdx, hiddenSize, numKVHeads * headDim, dtype);
        }

        SDVariable qShapeVar = sharedShapeVector(sd, input, layerIdx, config, actualNumHeads, headDim);
        SDVariable kvShapeVar = sharedShapeVector(sd, input, layerIdx, config, numKVHeads, headDim);

        q = sd.reshape("q_heads_" + layerIdx, q, qShapeVar);
        k = sd.reshape("k_heads_" + layerIdx, k, kvShapeVar);
        v = sd.reshape("v_heads_" + layerIdx, v, kvShapeVar);

        INDArray qNormWeight = weights.get(prefix + ".attn_q_norm.weight");
        INDArray kNormWeight = weights.get(prefix + ".attn_k_norm.weight");
        if (qNormWeight != null) {
            q = applyHeadNorm(sd, q, "model.layers." + layerIdx + ".self_attn.q_norm", qNormWeight,
                    config.getLayerNormEpsilon());
        }
        if (kNormWeight != null) {
            k = applyHeadNorm(sd, k, "model.layers." + layerIdx + ".self_attn.k_norm", kNormWeight,
                    config.getLayerNormEpsilon());
        }

        if (config.isUseRotaryEmbeddings()) {
            q = new FusedRoPE(sd, q, ropeCos, ropeSin, config.getRopeType()).outputVariable();
            q = sd.identity("q_rope_" + layerIdx, q);
            k = new FusedRoPE(sd, k, ropeCos, ropeSin, config.getRopeType()).outputVariable();
            k = sd.identity("k_rope_" + layerIdx, k);
        } else {
            k = sd.identity("k_rope_" + layerIdx, k);
        }

        SDVariable kForPool = GGMLDTypePolicy.castTo(k, "k_pool_cast_" + layerIdx, keyPool.dataType());
        SDVariable vForPool = GGMLDTypePolicy.castTo(v, "v_pool_cast_" + layerIdx, valPool.dataType());
        SDVariable qForAttn = GGMLDTypePolicy.castTo(q, "q_attn_cast_" + layerIdx, keyPool.dataType());

        SDVariable updatedKeyPool = new PagedKvAppend(
                sd, keyPool, valPool, kForPool, vForPool, pageTables, preContextLens, blockSize).outputVariable();
        SDVariable attnOut = new PagedAttentionForward(
                sd, qForAttn, updatedKeyPool, valPool, pageTables, contextLens,
                blockSize, actualNumHeads, numKVHeads, headDim, 0.0).outputVariable();
        attnOut = sd.identity("attn_out_" + layerIdx, attnOut);

        int attnOutDim = actualNumHeads * headDim;
        SDVariable outShapeVar = sharedShapeVector(sd, input, layerIdx, config, attnOutDim);
        SDVariable attnFlat = sd.reshape("attn_flat_" + layerIdx, attnOut, outShapeVar);
        SDVariable attnProj = QuantizedLinear.matMul(sd, "attn_proj_" + layerIdx, attnFlat, wo, weights, prefix + ".attn_output.weight", dtype);
        if (enableRuntimeLoraHooks) {
            int oOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_output.weight", oWeight);
            attnProj = applyInGraphRuntimeLora(sd, attnFlat, attnProj, "lora_o", layerIdx, attnOutDim, oOutDim, dtype);
        }
        return attnProj;
    }

    /**
     * Batched in-graph per-lane LoRA injection: {@code baseOut + ((input @ loraA) @ loraB)} where
     * {@code loraA} has shape {@code [batch, inDim, rank]} and {@code loraB} has shape
     * {@code [batch, rank, outDim]} (pre-scaled by {@code alpha / rank}, zeros for base lanes).
     */
    static SDVariable applyInGraphRuntimeLora(SameDiff sd, SDVariable input, SDVariable baseOut,
            String tag, int layerIdx, int inDim, int outDim, DataType dtype) {
        SDVariable loraA = sd.placeHolder(tag + "_a." + layerIdx, dtype, -1, inDim, -1);
        SDVariable loraB = sd.placeHolder(tag + "_b." + layerIdx, dtype, -1, -1, outDim);
        SDVariable lowRank = sd.mmul(tag + "_low_" + layerIdx, input, loraA);
        SDVariable delta = sd.mmul(tag + "_delta_" + layerIdx, lowRank, loraB);
        return baseOut.add(tag + "_merged_" + layerIdx, delta);
    }

    /**
     * Build the bundled NextN predictor as a separate branch in the same SameDiff instance, on the
     * family-independent {@code mtp_*} placeholder ABI. The target and MTP branches share immutable
     * weights, but use independent placeholders and therefore independent DSP plans/KV caches.
     *
     * <p>The outer predictor contract (enorm/hnorm -&gt; eh_proj -&gt; one decoder block -&gt; shared head
     * norm -&gt; head) is implemented once by {@link NextNPredictorBuilder}; what is specific to a model
     * family comes from {@link #mtpStrategy(ArchitectureConfig)}. Token x_(r+1) is paired with the
     * target trunk's POST-final-norm hidden state h_r. The caller is responsible for the one-position
     * shift during prefill and for carrying the accepted target row between decode windows.</p>
     */
    protected void buildMtpBranch(SameDiff sd, ArchitectureConfig config,
            Map<String, INDArray> weights, DataType dtype,
            SDVariable tokenEmbed, SDVariable lmHead, List<String> outputNames) {
        NextNPredictorBuilder.build(this, mtpStrategy(config), sd, config, weights, dtype,
                tokenEmbed, lmHead, outputNames);
    }

    @Override
    public SDVariable buildMtpNorm(SameDiff sd, SDVariable input, String name, String weightPrefix,
                                   Map<String, INDArray> weights, ArchitectureConfig config, DataType dtype) {
        return buildRMSNorm(sd, input, name, weightPrefix, weights, config, dtype);
    }

    @Override
    public SDVariable buildMtpDecoderBlock(SameDiff sd, SDVariable input, int layerIdx,
                                           ArchitectureConfig config, Map<String, INDArray> weights,
                                           DataType dtype, SDVariable positionOffset,
                                           SDVariable cachePosition, SDVariable causalMask,
                                           SDVariable keyCache, SDVariable valueCache) {
        return buildTransformerBlock(sd, input, layerIdx, config, weights, dtype,
                positionOffset, cachePosition, null, causalMask, keyCache, valueCache, null, null);
    }

    /**
     * Family-specific half of the bundled NextN predictor. Honors an explicit {@link MtpSpec} on
     * {@code config} first, then consults {@link MtpStrategyRegistry} by {@code architectureName},
     * falling back to {@link Qwen35MtpStrategy} for Qwen3.5 and unnamed configs.
     */
    protected MtpPredictorStrategy mtpStrategy(ArchitectureConfig config) {
        if (config != null && config.getMtpSpec() != null) {
            String label = config.getArchitectureName() != null ? config.getArchitectureName() : getName();
            return new GenericNextNMtpStrategy(label, this, config.getMtpSpec());
        }
        if (config != null && config.getArchitectureName() != null) {
            MtpPredictorStrategy registered = MtpStrategyRegistry.resolve(config.getArchitectureName(), this, config);
            if (registered != null) {
                return registered;
            }
        }
        return new Qwen35MtpStrategy(this);
    }

    /** KV heads of each trunk layer's cache placeholders ({@code past_key_values.N.{key,value}}). */
    protected int kvCacheHeads(ArchitectureConfig config) {
        return config.getNumKVHeads();
    }

    /** Per-head key width of the trunk cache placeholders. */
    protected int kvCacheKeyDim(ArchitectureConfig config) {
        return config.getHeadDimension();
    }

    /** Per-head value width of the trunk cache placeholders. */
    protected int kvCacheValueDim(ArchitectureConfig config) {
        return config.getHeadDimension();
    }

    /**
     * Maps a logical (virtual) execution layer index to its physical weight layer index.
     * Non-looped architectures return {@code layerIdx} unchanged; looped subclasses
     * (e.g. {@link SenseNovaLoopArchitecture}) override this so repeated visits reuse the
     * exact same physical {@link SDVariable} weight tensors instead of duplicating constants.
     */
    protected int physicalWeightLayer(int layerIdx) {
        return layerIdx;
    }

    /**
     * Returns an existing SameDiff weight variable or creates it once, enabling looped
     * architectures to share a single physical weight variable across multiple virtual visits.
     */
    protected static SDVariable weightVar(SameDiff sd, String name, INDArray arr) {
        SDVariable existing = sd.getVariable(name);
        return existing != null ? existing : sd.var(name, arr);
    }

    protected SDVariable buildTransformerBlock(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            SDVariable positionOffset, SDVariable cachePosition, SDVariable actualSequenceLength,
            SDVariable causalMask, SDVariable keyCache, SDVariable valueCache,
            SDVariable gdnStateIn, SDVariable convStateIn) {

        int physLayer = physicalWeightLayer(layerIdx);
        String prefix = "blk." + physLayer;

        // Determine layer type from GGUF metadata
        String layerType = getLayerType(config, layerIdx);
        if (layerIdx == 0) {
            log.info("Layer 0 type from metadata: '{}'", layerType);
        }

        // Pre-attention RMS normalization
        SDVariable normed = buildRMSNorm(sd, input,
                "model.layers." + layerIdx + ".input_layernorm",
                "model.layers." + physLayer + ".input_layernorm.weight",
                prefix + ".attn_norm", weights, config, dtype);

        // Self-attention - dispatch based on layer type from metadata
        SDVariable attnOut = buildAttention(sd, normed, layerIdx, layerType, config, weights, dtype,
                positionOffset, cachePosition, actualSequenceLength, causalMask, keyCache, valueCache,
                gdnStateIn, convStateIn);

        // Residual connection + Pre-FFN RMS normalization fused via skip_rms_norm
        String postAttnNormKey = weights.containsKey(prefix + ".post_attention_norm.weight")
                ? prefix + ".post_attention_norm"
                : prefix + ".ffn_norm";
        SDVariable[] skipNormOut = buildSkipRMSNorm(sd, attnOut, input,
                "model.layers." + layerIdx + ".post_attention_layernorm",
                "model.layers." + physLayer + ".post_attention_layernorm.weight",
                "post_attn_" + layerIdx, postAttnNormKey, weights, config, dtype);
        SDVariable ffnNormed = skipNormOut[0];
        SDVariable postAttn = skipNormOut[1];

        // Feed-forward network
        SDVariable ffnOut = buildFeedForward(sd, ffnNormed, layerIdx, config, weights, dtype);

        // Residual connection
        return postAttn.add("layer_out_" + layerIdx, ffnOut);
    }

    /**
     * Self-attention of one decoder layer, dispatched on the layer type. Architectures with another
     * attention (DeepSeek's multi-head latent attention) override this; the norm/residual skeleton in
     * {@link #buildTransformerBlock} is shared by every family, including the bundled NextN predictor block.
     */
    protected SDVariable buildAttention(SameDiff sd, SDVariable normed, int layerIdx, String layerType,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            SDVariable positionOffset, SDVariable cachePosition, SDVariable actualSequenceLength,
            SDVariable causalMask, SDVariable keyCache, SDVariable valueCache,
            SDVariable gdnStateIn, SDVariable convStateIn) {
        switch (layerType) {
            case "linear_attention":
                // GDN layers have no cacheable K/V - GDN recurrent state passed instead
                return buildGDNAttention(sd, normed, layerIdx, config, weights, dtype,
                        gdnStateIn, convStateIn, actualSequenceLength);
            case "full_attention":
                // Full attention with QK norms and output gating (Qwen3.5). When a non-gated
                // architecture (e.g. LLaMA, Qwen2/3, MiMo, EXAONE) runs a NextN/MTP layer, its
                // attn_q projection has standard width (numHeads * headDim) instead of gated 2x width.
                if (layerIdx >= config.getNumLayers()) {
                    String mtpPrefix = "blk." + physicalWeightLayer(layerIdx);
                    if (weights.containsKey(mtpPrefix + ".attn_qkv.weight")
                            && !weights.containsKey(mtpPrefix + ".attn_q.weight")) {
                        return buildFusedQKVAttention(sd, normed, layerIdx, config, weights, dtype);
                    }
                    String qKey = mtpPrefix + ".attn_q.weight";
                    if (weights.containsKey(qKey)) {
                        long qOutDim = QuantizedLinear.logicalOutputDim(weights, qKey, weights.get(qKey));
                        long expectedGated = 2L * config.getNumAttentionHeads() * config.getHeadDimension();
                        if (qOutDim != expectedGated) {
                            return buildSeparateQKVAttention(sd, normed, layerIdx, config, weights, dtype,
                                    positionOffset, cachePosition, causalMask, keyCache, valueCache);
                        }
                    }
                }
                return buildGatedAttention(sd, normed, layerIdx, config, weights, dtype,
                        positionOffset, cachePosition, causalMask, keyCache, valueCache);
            default:
                // Default: standard separate Q/K/V attention (LLaMA, Mistral, etc.). A fused-QKV
                // GGUF (attn_qkv.weight without separate attn_q/attn_k/attn_v) dispatches to the
                // fused builder -- "qwen" GGUFs carry one form or the other per converter, and
                // silently passing through would build a no-op layer.
                String attnPrefix = "blk." + physicalWeightLayer(layerIdx);
                if (weights.containsKey(attnPrefix + ".attn_qkv.weight")
                        && !weights.containsKey(attnPrefix + ".attn_q.weight")) {
                    return buildFusedQKVAttention(sd, normed, layerIdx, config, weights, dtype);
                }
                return buildSeparateQKVAttention(sd, normed, layerIdx, config, weights, dtype,
                        positionOffset, cachePosition, causalMask, keyCache, valueCache);
        }
    }

    /**
     * Feed-forward of one decoder layer (input is the post-attention-normed state). The default picks
     * the legacy per-expert MoE, SwiGLU or GELU FFN from the tensors present; the DeepSeek and GLM MoE
     * families override this with {@link RoutedMoeFfn} and a dense SwiGLU for their leading dense layers.
     */
    protected SDVariable buildFeedForward(SameDiff sd, SDVariable ffnNormed, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype) {
        return buildFeedForward(sd, ffnNormed, layerIdx, config, weights, dtype, false);
    }

    protected SDVariable buildFeedForward(SameDiff sd, SDVariable ffnNormed, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            boolean enableRuntimeLoraHooks) {
        String prefix = "blk." + physicalWeightLayer(layerIdx);
        SDVariable ffnOut;
        if (weights.containsKey(prefix + ".ffn_gate_inp.weight")) {
            INDArray routerGate = weights.get(prefix + ".ffn_gate_inp.weight");
            ffnOut = buildMoEFFN(sd, ffnNormed, layerIdx, config, weights, dtype, routerGate);
        } else if (weights.containsKey(prefix + ".ffn_gate.weight")) {
            ffnOut = buildSwiGLUFFN(sd, ffnNormed, layerIdx, config, weights, dtype, enableRuntimeLoraHooks);
        } else if (weights.containsKey(prefix + ".ffn_up.weight")) {
            ffnOut = buildGELUFFN(sd, ffnNormed, layerIdx, config, weights, dtype);
        } else {
            log.warn("No FFN weights found for layer {}, passing through", layerIdx);
            ffnOut = ffnNormed;
        }
        return ffnOut;
    }

    /**
     * Get the layer type for the given layer index from GGUF metadata.
     *
     * <p>Resolution order:</p>
     * <ol>
     *   <li>Explicit {@code layer_types} array (if present in metadata)</li>
     *   <li>{@code full_attention_interval} - every Nth layer (0-indexed: N-1, 2N-1, ...) is
     *       "full_attention", all others are "linear_attention"</li>
     *   <li>Default: "default" (standard attention for LLaMA/Mistral etc.)</li>
     * </ol>
     */
    protected String getLayerType(ArchitectureConfig config, int layerIdx) {
        // Bundled Qwen3.5 NextN blocks are trained as full-attention decoder layers,
        // independent of the target trunk's hybrid full-attention interval.
        if (layerIdx >= config.getNumLayers()
                && layerIdx < config.getNumLayers() + config.getNumMtpLayers()) {
            return "full_attention";
        }

        // 1. Explicit layer_types array
        List<String> layerTypes = config.getLayerTypes();
        if (layerTypes != null && layerIdx < layerTypes.size()) {
            return layerTypes.get(layerIdx);
        }

        // 2. full_attention_interval from metadata (e.g., Qwen3.5: interval=4 -> layers 3,7,11,... are full)
        int interval = config.getFullAttentionInterval();
        if (interval > 0) {
            boolean isFullAttention = ((layerIdx + 1) % interval == 0);
            return isFullAttention ? "full_attention" : "linear_attention";
        }

        return "default";
    }

    // ========================================================================
    // RMS Normalization
    // ========================================================================

    protected SDVariable buildRMSNorm(SameDiff sd, SDVariable input, String outputName,
            Map<String, INDArray> weights, ArchitectureConfig config, DataType dtype) {
        return buildRMSNorm(sd, input, outputName, "output_norm", weights, config, dtype);
    }

    protected SDVariable[] buildSkipRMSNorm(SameDiff sd, SDVariable input, SDVariable skip,
            String normOutputName, String hiddenOutputName,
            String weightKey, Map<String, INDArray> weights, ArchitectureConfig config, DataType dtype) {
        return buildSkipRMSNorm(sd, input, skip, normOutputName, normOutputName + ".weight",
                hiddenOutputName, weightKey, weights, config, dtype);
    }

    protected SDVariable[] buildSkipRMSNorm(SameDiff sd, SDVariable input, SDVariable skip,
            String normOutputName, String gammaVarName, String hiddenOutputName,
            String weightKey, Map<String, INDArray> weights, ArchitectureConfig config, DataType dtype) {
        INDArray normWeight = weights.get(weightKey + ".weight");
        // Emit skip_rms_norm directly for native low-precision (BF16/FP16) graphs (including
        // packed NVFP4/FP8/GGUF models that bypass GraphOptimizer). FP32 graphs stay Add+RmsNorm
        // here so GraphOptimizer's QuantizeConstantsToFP16 + FuseAddRmsNorm can preserve FP32
        // GDN projections without introducing mixed HALF/FLOAT skip_rms_norm operands.
        if (normWeight != null && dtype != DataType.FLOAT && input.dataType() == skip.dataType()) {
            SDVariable gamma = weightVar(sd, gammaVarName, normWeight);
            SDVariable[] skipOut = new SkipRmsNorm(sd, input, skip, gamma, null,
                    config.getLayerNormEpsilon(), 2).outputVariables();
            SDVariable normed = sd.updateVariableNameAndReference(skipOut[0], normOutputName);
            SDVariable hidden = sd.updateVariableNameAndReference(skipOut[1], hiddenOutputName);
            return new SDVariable[]{normed, hidden};
        }
        SDVariable hidden = skip.add(hiddenOutputName, input);
        SDVariable normed = buildRMSNorm(sd, hidden, normOutputName, gammaVarName, weightKey, weights, config, dtype);
        return new SDVariable[]{normed, hidden};
    }

    protected SDVariable buildRMSNorm(SameDiff sd, SDVariable input, String outputName,
            String weightKey, Map<String, INDArray> weights, ArchitectureConfig config, DataType dtype) {
        return buildRMSNorm(sd, input, outputName, outputName + ".weight", weightKey, weights, config, dtype);
    }

    protected SDVariable buildRMSNorm(SameDiff sd, SDVariable input, String outputName,
            String gammaVarName, String weightKey, Map<String, INDArray> weights,
            ArchitectureConfig config, DataType dtype) {

        INDArray normWeight = weights.get(weightKey + ".weight");
        if (normWeight == null) {
            log.warn("Missing RMS norm weight: {}", weightKey);
            return input;
        }

        SDVariable gamma = weightVar(sd, gammaVarName, normWeight);
        // Emit native fused rms_norm directly: libnd4j rms_norm accumulates in FP32, scales by
        // gamma in FP32, and stores in input.dataType() across CUDA/ZLUDA/Vulkan/CPU/MLX/ACL.
        // Direct emission ensures runtime-quantized models (which bypass GraphOptimizer) avoid
        // 8-op decomposed RMSNorm chains.
        return sd.nn().rmsNorm(outputName, input, gamma, config.getLayerNormEpsilon());
    }

    /**
     * Apply per-head RMS normalization. Used for QK norms in gated attention and GDN post-norm.
     * Input shape: [batch, seq, numHeads, headDim]
     * normWeight shape: [headDim]
     */
    protected SDVariable applyHeadNorm(SameDiff sd, SDVariable input, String outputName,
            INDArray normWeight, float eps) {
        return applyHeadNorm(sd, input, outputName, outputName + ".weight", normWeight, eps);
    }

    protected SDVariable applyHeadNorm(SameDiff sd, SDVariable input, String outputName,
            String gammaVarName, INDArray normWeight, float eps) {
        SDVariable gamma = weightVar(sd, gammaVarName, normWeight);
        return sd.nn().rmsNorm(outputName, input, gamma, eps);
    }

    /**
     * Reuse a single {@code size_at(0)} and {@code size_at(1)} node per independent graph branch
     * (trunk layers vs auxiliary/MTP branches) for {@code [batch, seq, ...]} reshape shape vectors
     * instead of emitting redundant per-layer {@code size_at} and {@code stack} kernels.
     *
     * <p>Scoping by branch is required because bundled NextN/MTP layers live in the same
     * {@link SameDiff} instance with independent {@code mtp_*} placeholders and must never depend
     * on the trunk's {@code input_ids} placeholder.</p>
     */
    protected static String shapeScope(int layerIdx, ArchitectureConfig config) {
        return (layerIdx >= 0 && layerIdx < config.getNumLayers()) ? "trunk" : ("aux_" + layerIdx);
    }

    protected static SDVariable sharedBatchDim(SameDiff sd, SDVariable reference, String scope) {
        final String name = "shared_batch_dim_" + scope;
        return sd.hasVariable(name) ? sd.getVariable(name) : sd.sizeAt(name, reference, 0);
    }

    protected static SDVariable sharedSeqDim(SameDiff sd, SDVariable reference, String scope) {
        final String name = "shared_seq_dim_" + scope;
        return sd.hasVariable(name) ? sd.getVariable(name) : sd.sizeAt(name, reference, 1);
    }

    protected static SDVariable sharedShapeVector(SameDiff sd, SDVariable reference,
            int layerIdx, ArchitectureConfig config, long... trailingDims) {
        String scope = shapeScope(layerIdx, config);
        StringBuilder key = new StringBuilder("shared_shape_").append(scope);
        for (long d : trailingDims) {
            key.append('_').append(d);
        }
        String name = key.toString();
        if (sd.hasVariable(name)) {
            return sd.getVariable(name);
        }
        SDVariable[] parts = new SDVariable[2 + trailingDims.length];
        parts[0] = sharedBatchDim(sd, reference, scope);
        parts[1] = sharedSeqDim(sd, reference, scope);
        for (int i = 0; i < trailingDims.length; i++) {
            String constName = "shared_dim_const_" + trailingDims[i];
            parts[2 + i] = sd.hasVariable(constName)
                    ? sd.getVariable(constName)
                    : sd.constant(constName, Nd4j.scalar(trailingDims[i]));
        }
        return sd.stack(name, 0, parts);
    }

    /**
     * Builds and caches shared RoPE {@code [cos, sin]} tables incorporating the optional GGUF
     * {@code rope_freqs.weight} frequency-scaling factors (used by EXAONE-3.5 and Llama-3.x
     * long-context models: {@code inv_freq[i] = base^(-2i / rotDim) / rope_freqs[i]}).
     * Returns {@code null} when the checkpoint carries no {@code rope_freqs.weight}, leaving
     * standard models on the direct dynamic-offset {@code FusedRoPE} path.
     */
    protected static SDVariable[] sharedRopeFreqsTrig(SameDiff sd, SDVariable reference, int layerIdx,
            SDVariable positionOffset, ArchitectureConfig config, Map<String, INDArray> weights, int headDim) {
        INDArray ropeFreqs = weights.get("rope_freqs.weight");
        if (ropeFreqs == null) {
            return null;
        }
        int rotDim = config.getRopeDimensionCount() > 0 ? config.getRopeDimensionCount() : headDim;
        int halfDim = rotDim / 2;
        if (halfDim <= 0 || ropeFreqs.length() < halfDim) {
            return null;
        }
        String scope = shapeScope(layerIdx, config);
        String cosName = "shared_rope_freqs_cos_" + scope;
        String sinName = "shared_rope_freqs_sin_" + scope;
        if (sd.hasVariable(cosName) && sd.hasVariable(sinName)) {
            return new SDVariable[]{sd.getVariable(cosName), sd.getVariable(sinName)};
        }
        INDArray ropeFreqsF32 = ropeFreqs.dataType() == DataType.FLOAT
                ? ropeFreqs
                : ropeFreqs.castTo(DataType.FLOAT);
        float[] factors = ropeFreqsF32.data().asFloat();
        if (ropeFreqsF32 != ropeFreqs) {
            ropeFreqsF32.close();
        }
        float[] invFreqs = new float[halfDim];
        double base = config.getRopeFreqBase();
        for (int i = 0; i < halfDim; i++) {
            invFreqs[i] = (float) (Math.pow(base, -2.0 * i / rotDim) / factors[i]);
        }
        SDVariable seqLen = sharedSeqDim(sd, reference, scope);
        SDVariable zero = sd.hasVariable("shared_dim_const_0")
                ? sd.getVariable("shared_dim_const_0")
                : sd.constant("shared_dim_const_0", Nd4j.scalar(0L));
        SDVariable one = sd.hasVariable("shared_dim_const_1")
                ? sd.getVariable("shared_dim_const_1")
                : sd.constant("shared_dim_const_1", Nd4j.scalar(1L));
        SDVariable positions = sd.range(zero, seqLen, one, DataType.INT64)
                .add(positionOffset)
                .castTo(DataType.FLOAT)
                .reshape(-1, 1);
        SDVariable invVar = sd.constant("shared_rope_inv_freq_" + scope,
                Nd4j.createFromArray(invFreqs).reshape(1, halfDim));
        SDVariable angle = positions.mul(invVar);
        SDVariable cos = sd.math().cos(cosName, angle);
        SDVariable sin = sd.math().sin(sinName, angle);
        return new SDVariable[]{cos, sin};
    }

    // ========================================================================
    // Attention variants
    // ========================================================================

    /**
     * Standard separate Q/K/V attention (LLaMA, Mistral, etc.)
     */
    private SDVariable buildSeparateQKVAttention(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            SDVariable positionOffset, SDVariable cachePosition, SDVariable causalMask,
            SDVariable keyCache, SDVariable valueCache) {

        int physLayer = physicalWeightLayer(layerIdx);
        String prefix = "blk." + physLayer;
        int numHeads = config.getNumAttentionHeads();
        int numKVHeads = config.getNumKVHeads();

        INDArray qWeight = weights.get(prefix + ".attn_q.weight");
        INDArray kWeight = weights.get(prefix + ".attn_k.weight");
        INDArray vWeight = weights.get(prefix + ".attn_v.weight");
        INDArray oWeight = weights.get(prefix + ".attn_output.weight");

        if (qWeight == null || kWeight == null || vWeight == null || oWeight == null) {
            throw new IllegalStateException("Layer " + layerIdx + " standard attention is missing "
                    + (qWeight == null ? prefix + ".attn_q.weight"
                    : kWeight == null ? prefix + ".attn_k.weight"
                    : vWeight == null ? prefix + ".attn_v.weight"
                    : prefix + ".attn_output.weight")
                    + ": the layer cannot pass through silently");
        }

        int kOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_k.weight", kWeight);
        int qOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_q.weight", qWeight);
        int headDim = config.getHeadDimension();
        if (headDim <= 0) {
            headDim = kOutDim / numKVHeads;
        }
        int actualNumHeads = qOutDim / headDim;

        if (layerIdx == 0 || layerIdx == 3) {
            log.info("Layer {} separate attention: qHeads={}, kvHeads={}, headDim={} (Q out={}, K out={})",
                    layerIdx, actualNumHeads, numKVHeads, headDim, qOutDim, kOutDim);
        }

        String attnPrefix = "model.layers." + physLayer + ".self_attn.";
        SDVariable wq = weightVar(sd, attnPrefix + "q_proj.weight", qWeight);
        SDVariable wk = weightVar(sd, attnPrefix + "k_proj.weight", kWeight);
        SDVariable wv = weightVar(sd, attnPrefix + "v_proj.weight", vWeight);
        SDVariable wo = weightVar(sd, attnPrefix + "o_proj.weight", oWeight);

        // Project to Q, K, V: [batch, seq, hidden] -> [batch, seq, proj_dim]
        // Upcast to FP32 inside fp32Mmul to prevent FP16 overflow (hidden=1024 dot products
        // easily exceed ?65504 in FP16). Result is cast back to dtype after the multiply.
        SDVariable q = QuantizedLinear.matMul(sd, "q_" + layerIdx, input, wq, weights, prefix + ".attn_q.weight", dtype);
        SDVariable k = QuantizedLinear.matMul(sd, "k_" + layerIdx, input, wk, weights, prefix + ".attn_k.weight", dtype);
        SDVariable v = QuantizedLinear.matMul(sd, "v_" + layerIdx, input, wv, weights, prefix + ".attn_v.weight", dtype);

        // Add biases if present
        INDArray qBias = weights.get(prefix + ".attn_q.bias");
        INDArray kBias = weights.get(prefix + ".attn_k.bias");
        INDArray vBias = weights.get(prefix + ".attn_v.bias");
        if (qBias != null) q = q.add(weightVar(sd, attnPrefix + "q_proj.bias", qBias));
        if (kBias != null) k = k.add(weightVar(sd, attnPrefix + "k_proj.bias", kBias));
        if (vBias != null) v = v.add(weightVar(sd, attnPrefix + "v_proj.bias", vBias));

        SDVariable qShapeVar = sharedShapeVector(sd, input, layerIdx, config, actualNumHeads, headDim);
        SDVariable kvShapeVar = sharedShapeVector(sd, input, layerIdx, config, numKVHeads, headDim);

        q = sd.reshape("q_heads_" + layerIdx, q, qShapeVar);
        k = sd.reshape("k_heads_" + layerIdx, k, kvShapeVar);
        v = sd.reshape("v_heads_" + layerIdx, v, kvShapeVar);

        // Per-head QK RMSNorm before RoPE, whenever the GGUF carries the tensors: llama.cpp's
        // converter writes attn_q_norm / attn_k_norm exactly for the families that train with
        // them (GLM-4.5's glm4-moe.cpp applies them before build_rope; qwen3's converter
        // writes them and this builder dropped them silently, changing the model).
        INDArray qNormWeight = weights.get(prefix + ".attn_q_norm.weight");
        INDArray kNormWeight = weights.get(prefix + ".attn_k_norm.weight");
        SDVariable[] ropeTrig = config.isUseRotaryEmbeddings() && positionOffset != null
                ? sharedRopeFreqsTrig(sd, input, layerIdx, positionOffset, config, weights, headDim)
                : null;
        if (qNormWeight != null && kNormWeight != null && config.isUseRotaryEmbeddings()
                && ropeTrig == null && positionOffset != null) {
            SDVariable wQNorm = weightVar(sd, "model.layers." + physLayer + ".self_attn.q_norm.weight", qNormWeight);
            SDVariable wKNorm = weightVar(sd, "model.layers." + physLayer + ".self_attn.k_norm.weight", kNormWeight);
            SDVariable[] qkRope = sd.nn().fusedQkNormRope(
                    new String[]{"q_rope_" + layerIdx, "k_rope_" + layerIdx},
                    q, k, wQNorm, wKNorm, positionOffset,
                    config.getRopeType(), 0, config.getRopeDimensionCount(),
                    config.getLayerNormEpsilon(), config.getRopeFreqBase(), 1.0);
            q = qkRope[0];
            k = qkRope[1];
        } else {
            if (qNormWeight != null) {
                q = applyHeadNorm(sd, q, "model.layers." + layerIdx + ".self_attn.q_norm",
                        "model.layers." + physLayer + ".self_attn.q_norm.weight", qNormWeight,
                        config.getLayerNormEpsilon());
            }
            if (kNormWeight != null) {
                k = applyHeadNorm(sd, k, "model.layers." + layerIdx + ".self_attn.k_norm",
                        "model.layers." + physLayer + ".self_attn.k_norm.weight", kNormWeight,
                        config.getLayerNormEpsilon());
            }

            // Apply RoPE with dynamic position offset (enables DSP replay)
            if (config.isUseRotaryEmbeddings()) {
                if (ropeTrig != null) {
                    q = sd.updateVariableNameAndReference(
                            new FusedRoPE(sd, q, ropeTrig[0], ropeTrig[1], config.getRopeType()).outputVariable(),
                            "q_rope_" + layerIdx);
                    k = sd.updateVariableNameAndReference(
                            new FusedRoPE(sd, k, ropeTrig[0], ropeTrig[1], config.getRopeType()).outputVariable(),
                            "k_rope_" + layerIdx);
                } else {
                    q = sd.nn().fusedRoPE("q_rope_" + layerIdx, q, positionOffset,
                            config.getRopeType(), config.getRopeFreqBase(), 1.0,
                            config.getRopeDimensionCount());

                    k = sd.nn().fusedRoPE("k_rope_" + layerIdx, k, positionOffset,
                            config.getRopeType(), config.getRopeFreqBase(), 1.0,
                            config.getRopeDimensionCount());
                }
            }
        }

        // FusedRoPE promotes HALF->FLOAT internally; V must match Q/K dtype
        v = GGMLDTypePolicy.castTo(v, "v_attention_type_" + layerIdx, q.dataType());

        // Attention: use pure causal self-attention when no KV cache is wired (training),
        // or KV-cache attention with external causalMask during autoregressive inference.
        SDVariable attnOut;
        if (keyCache == null && valueCache == null) {
            attnOut = sd.nn().dotProductAttentionV2(
                    "attn_out_" + layerIdx, q, v, k, null, null,
                    0.0, 0.0, true, true);
        } else {
            attnOut = sd.nn().dotProductAttentionV2(
                    "attn_out_" + layerIdx, q, v, k, null, null,
                    keyCache, valueCache, cachePosition, causalMask,
                    0.0, 0.0, false, false);
        }

        int attnOutDim = actualNumHeads * headDim;
        SDVariable outShapeVar = sharedShapeVector(sd, input, layerIdx, config, attnOutDim);
        SDVariable attnFlat = sd.reshape("attn_flat_" + layerIdx, attnOut, outShapeVar);

        return QuantizedLinear.matMul(sd, "attn_proj_" + layerIdx, attnFlat, wo, weights, prefix + ".attn_output.weight", dtype);
    }

    /**
     * Gated attention for Qwen3.5 full attention layers.
     *
     * <p>Structure:</p>
     * <ol>
     *   <li>Q projection includes both Q and gate: qOutDim = 2 * numHeads * headDim</li>
     *   <li>Q and gate are split; QK norms applied to Q and K</li>
     *   <li>Standard dot-product attention</li>
     *   <li>Output gated: result = attn_out * sigmoid(gate) (qwen35's output gate is the
     *       sigmoid llama.cpp applies, never swish)</li>
     *   <li>Output projection</li>
     * </ol>
     */
    protected SDVariable buildGatedAttention(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            SDVariable positionOffset, SDVariable cachePosition, SDVariable causalMask,
            SDVariable keyCache, SDVariable valueCache) {

        int physLayer = physicalWeightLayer(layerIdx);
        String prefix = "blk." + physLayer;
        int numHeads = config.getNumAttentionHeads();
        int numKVHeads = config.getNumKVHeads();
        int headDim = config.getHeadDimension();

        INDArray qWeight = weights.get(prefix + ".attn_q.weight");
        INDArray kWeight = weights.get(prefix + ".attn_k.weight");
        INDArray vWeight = weights.get(prefix + ".attn_v.weight");
        INDArray oWeight = weights.get(prefix + ".attn_output.weight");
        INDArray qNormWeight = weights.get(prefix + ".attn_q_norm.weight");
        INDArray kNormWeight = weights.get(prefix + ".attn_k_norm.weight");

        if (qWeight == null || kWeight == null || vWeight == null || oWeight == null) {
            log.warn("Missing gated attention weights for layer {}", layerIdx);
            return input;
        }

        // Q weight is 2x because it includes Q + gate: [2 * numHeads * headDim, hidden]
        int qOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_q.weight", qWeight);
        int attnDim = numHeads * headDim;  // actual attention Q dimension
        int gateDim = qOutDim - attnDim;    // gate dimension (should equal attnDim)

        if (layerIdx == 3) {
            log.info("Layer {} gated attention: heads={}, kvHeads={}, headDim={}, qOut={}, attnDim={}, gateDim={}",
                    layerIdx, numHeads, numKVHeads, headDim, qOutDim, attnDim, gateDim);
        }

        String attnPrefix = "model.layers." + physLayer + ".self_attn.";
        SDVariable wq = weightVar(sd, attnPrefix + "q_proj.weight", qWeight);
        SDVariable wk = weightVar(sd, attnPrefix + "k_proj.weight", kWeight);
        SDVariable wv = weightVar(sd, attnPrefix + "v_proj.weight", vWeight);
        SDVariable wo = weightVar(sd, attnPrefix + "o_proj.weight", oWeight);

        // Project Q (includes gate), K, V
        // Upcast to FP32 inside fp32Mmul to prevent FP16 overflow (hidden=1024 dot products
        // easily exceed ?65504 in FP16). Result is cast back to dtype after the multiply.
        SDVariable qFull = QuantizedLinear.matMul(sd, "q_full_" + layerIdx, input, wq, weights, prefix + ".attn_q.weight", dtype);
        SDVariable k = QuantizedLinear.matMul(sd, "k_" + layerIdx, input, wk, weights, prefix + ".attn_k.weight", dtype);
        SDVariable v = QuantizedLinear.matMul(sd, "v_" + layerIdx, input, wv, weights, prefix + ".attn_v.weight", dtype);

        // Split Q into attention Q and gate per-head (interleaved layout):
        // Reference: view(B, L, num_heads, head_dim*2) then chunk along last dim
        // Each head has [Q_dims | gate_dims], NOT [all_Q | all_gate]
        SDVariable qgShapeVar = sharedShapeVector(sd, input, layerIdx, config, numHeads, headDim * 2L);
        SDVariable qgReshaped = sd.reshape("qg_reshaped_" + layerIdx, qFull, qgShapeVar);
        // Split each head's 2*headDim into Q[headDim] and gate[headDim]
        SDVariable q = qgReshaped.get(SDIndex.all(), SDIndex.all(), SDIndex.all(),
                SDIndex.interval(0, headDim));
        sd.updateVariableNameAndReference(q, "q_" + layerIdx);
        SDVariable gatePerHead = qgReshaped.get(SDIndex.all(), SDIndex.all(), SDIndex.all(),
                SDIndex.interval(headDim, headDim * 2));
        // Flatten gate back to [B, L, attnDim] for later use
        SDVariable gateShapeVar = sharedShapeVector(sd, input, layerIdx, config, attnDim);
        SDVariable gate = sd.reshape("attn_gate_" + layerIdx, gatePerHead, gateShapeVar);

        // Reshape K, V to [batch, seq, kv_heads, headDim]
        // Derive actual KV head count from weight shapes - in gated attention layers,
        // the V/K weight first dimension may differ from config.numKVHeads * headDim
        int kOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_k.weight", kWeight);
        int vOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_v.weight", vWeight);
        int actualKHeads = kOutDim / headDim;
        int actualVHeads = vOutDim / headDim;
        log.info("Layer {} V reshape: vWeight.shape={}, vOutDim={}, actualVHeads={}, headDim={}, target=[B,seq,{},{}]",
                layerIdx, Arrays.toString(vWeight.shape()), vOutDim, actualVHeads, headDim, actualVHeads, headDim);

        SDVariable kShapeVar = sharedShapeVector(sd, input, layerIdx, config, actualKHeads, headDim);
        SDVariable vShapeVar = sharedShapeVector(sd, input, layerIdx, config, actualVHeads, headDim);

        // Q is already [B, L, numHeads, headDim] from the split above
        k = sd.reshape("k_heads_" + layerIdx, k, kShapeVar);
        v = sd.reshape("v_heads_" + layerIdx, v, vShapeVar);
        log.info("Layer {} v_heads shape info: varName={}", layerIdx, v.name());

        // Apply QK norms + RoPE in one fused op when both QK norms and RoPE are present
        if (qNormWeight != null && kNormWeight != null && config.isUseRotaryEmbeddings() && positionOffset != null) {
            SDVariable wQNorm = weightVar(sd, attnPrefix + "q_norm_" + physLayer + ".weight", qNormWeight);
            SDVariable wKNorm = weightVar(sd, attnPrefix + "k_norm_" + physLayer + ".weight", kNormWeight);
            SDVariable[] qkRope = sd.nn().fusedQkNormRope(
                    new String[]{"q_rope_" + layerIdx, "k_rope_" + layerIdx},
                    q, k, wQNorm, wKNorm, positionOffset,
                    config.getRopeType(), 0, config.getRopeDimensionCount(),
                    config.getLayerNormEpsilon(), config.getRopeFreqBase(), 1.0);
            q = qkRope[0];
            k = qkRope[1];
        } else {
            if (qNormWeight != null) {
                q = applyHeadNorm(sd, q, "model.layers." + layerIdx + ".self_attn.q_norm_" + layerIdx,
                        attnPrefix + "q_norm_" + physLayer + ".weight", qNormWeight, config.getLayerNormEpsilon());
            }
            if (kNormWeight != null) {
                k = applyHeadNorm(sd, k, "model.layers." + layerIdx + ".self_attn.k_norm_" + layerIdx,
                        attnPrefix + "k_norm_" + physLayer + ".weight", kNormWeight, config.getLayerNormEpsilon());
            }

            // Apply RoPE after QK norms with dynamic position offset (enables DSP replay)
            if (config.isUseRotaryEmbeddings()) {
                q = sd.nn().fusedRoPE("q_rope_" + layerIdx, q, positionOffset,
                        config.getRopeType(), config.getRopeFreqBase(), 1.0,
                        config.getRopeDimensionCount());

                k = sd.nn().fusedRoPE("k_rope_" + layerIdx, k, positionOffset,
                        config.getRopeType(), config.getRopeFreqBase(), 1.0,
                        config.getRopeDimensionCount());
            }
        }

        // FusedRoPE promotes HALF->FLOAT internally; V must match Q/K dtype
        v = GGMLDTypePolicy.castTo(v, "v_attention_type_" + layerIdx, q.dataType());

        // Attention: pure causal self-attention for training, or KV-cache attention for inference
        SDVariable attnOut;
        if (keyCache == null && valueCache == null) {
            attnOut = sd.nn().dotProductAttentionV2(
                    "attn_out_" + layerIdx, q, v, k, null, null,
                    0.0, 0.0, true, true);
        } else {
            attnOut = sd.nn().dotProductAttentionV2(
                    "attn_out_" + layerIdx, q, v, k, null, null,
                    keyCache, valueCache, cachePosition, causalMask,
                    0.0, 0.0, false, false);
        }

        // Reshape: [batch, seq, numHeads, headDim] -> [batch, seq, attnDim]
        SDVariable outShapeVar = sharedShapeVector(sd, input, layerIdx, config, attnDim);
        SDVariable attnFlat = sd.reshape("attn_flat_" + layerIdx, attnOut, outShapeVar);

        // Gate: output = attn_flat * sigmoid(gate)
        // Reference: attn_output = attn_output * torch.sigmoid(gate)
        SDVariable gateActivated = sd.nn.sigmoid("gate_sigmoid_" + layerIdx, gate);
        SDVariable gatedOut = attnFlat.mul("gated_attn_" + layerIdx, gateActivated);

        // Output projection
        return QuantizedLinear.matMul(sd, "attn_proj_" + layerIdx, gatedOut, wo, weights, prefix + ".attn_output.weight", dtype);
    }

    /**
     * Gated Delta Network (GDN) linear attention for Qwen3.5 hybrid layers.
     *
     * <p>Pipeline:</p>
     * <ol>
     *   <li>QKV projection via fused attn_qkv weight</li>
     *   <li>Causal conv1d with SiLU activation</li>
     *   <li>Split into Q, K, V heads</li>
     *   <li>Compute beta (update gate) and alpha (decay gate)</li>
     *   <li>Gated delta rule recurrence</li>
     *   <li>RMS normalization on output</li>
     *   <li>Swish gating via attn_gate</li>
     *   <li>Output projection via ssm_out</li>
     * </ol>
     */
    protected SDVariable buildGDNAttention(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            SDVariable gdnStateIn, SDVariable convStateIn, SDVariable actualSequenceLength) {

        int physLayer = physicalWeightLayer(layerIdx);
        String prefix = "blk." + physLayer;
        String attnPrefix = "model.layers." + physLayer + ".gdn.";

        // Load all GDN weights
        INDArray qkvGateWeight = weights.get(prefix + ".attn_qkv_gate.weight");
        INDArray qkvWeight = weights.get(prefix + ".attn_qkv.weight");
        INDArray gateWeight = weights.get(prefix + ".attn_gate.weight");
        INDArray convWeight = weights.get(prefix + ".ssm_conv1d.weight");
        INDArray ssmA = weights.get(prefix + ".ssm_a");
        INDArray alphaWeight = weights.get(prefix + ".ssm_alpha.weight");
        INDArray betaWeight = weights.get(prefix + ".ssm_beta.weight");
        INDArray dtBias = weights.get(prefix + ".ssm_dt.bias");
        INDArray ssmNormWeight = weights.get(prefix + ".ssm_norm.weight");
        INDArray outWeight = weights.get(prefix + ".ssm_out.weight");

        if (qkvWeight == null && qkvGateWeight == null && weights.containsKey(prefix + ".ssm_in.weight")) {
            throw new IllegalStateException("Layer " + layerIdx + " GDN carries the legacy fused "
                    + prefix + ".ssm_in.weight ([2 x key_dim + 2 x value_dim, hidden], per key head"
                    + " [q k v z] groups) instead of attn_qkv.weight + attn_gate.weight: the loader"
                    + " must split it per key head or convert it, and this builder refuses the"
                    + " unsplit form");
        }
        if ((qkvWeight == null && qkvGateWeight == null) || outWeight == null) {
            throw new IllegalStateException("Layer " + layerIdx + " GDN is missing "
                    + ((qkvWeight == null && qkvGateWeight == null)
                            ? prefix + ".attn_qkv.weight" : prefix + ".ssm_out.weight")
                    + ": the gated-delta builder needs the fused QKV projection and the output projection");
        }

        // GDN parameters - derive Q/K/V dimensions from logical matrix shapes.
        // Runtime-quantized weights are stored as one-dimensional packed byte arrays; their
        // INDArray storage shape is not the original [N,K] matrix shape.
        // GatedDeltaRule requires Q and K to share D_k, while V has D_v (may differ).
        // The gate/output weights have size H*D_v (the value/output dimension).
        // QKV layout: [Q(H*D_k), K(H*D_k), V(H*D_v)] where 2*H*D_k + H*D_v = qkvDim.
        // Merged attn_qkv_gate.weight (qwen4exp wqkv_z) stores [qkv | z] with z of width vDim.
        int numGdnHeads = ssmA == null ? 0 : Math.toIntExact(ssmA.length());

        // Derive D_v from gate/output weights, then solve for D_k.
        int vDim;
        if (gateWeight != null) {
            vDim = QuantizedLinear.logicalOutputDim(
                    weights, prefix + ".attn_gate.weight", gateWeight);
        } else if (outWeight != null) {
            vDim = QuantizedLinear.logicalInputDim(
                    weights, prefix + ".ssm_out.weight", outWeight);
        } else {
            throw new IllegalStateException("Layer " + layerIdx
                    + " GDN has neither gate nor output projection weights");
        }
        int qkvDim = qkvGateWeight != null
                ? QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_qkv_gate.weight", qkvGateWeight) - vDim
                : QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_qkv.weight", qkvWeight);

        int combinedQkDim = qkvDim - vDim;
        if (numGdnHeads <= 0) {
            throw new IllegalStateException("Layer " + layerIdx
                    + " GDN has invalid head count " + numGdnHeads
                    + " from " + prefix + ".ssm_a");
        }
        if (combinedQkDim <= 0 || combinedQkDim % 2 != 0) {
            throw new IllegalStateException("Layer " + layerIdx
                    + " GDN has inconsistent logical projection dimensions: qkvDim=" + qkvDim
                    + ", vDim=" + vDim + ", expected qkvDim-vDim to be positive and even");
        }
        int qkDim = combinedQkDim / 2;
        if (vDim % numGdnHeads != 0) {
            throw new IllegalStateException("Layer " + layerIdx
                    + " GDN projection dimensions are not divisible by head count " + numGdnHeads
                    + ": qkDim=" + qkDim + ", vDim=" + vDim);
        }
        int numKeyHeads = config.getGdnKeyHeads(numGdnHeads, getGdnKeyHeads(numGdnHeads));
        if (numKeyHeads <= 0 || numGdnHeads % numKeyHeads != 0 || qkDim % numKeyHeads != 0) {
            throw new IllegalArgumentException("Invalid GDN key/value head grouping: value heads "
                    + numGdnHeads + ", key heads " + numKeyHeads + " (ssm.group_count="
                    + config.getSsmGroupCount() + "), qkDim=" + qkDim);
        }
        // The value-head order is the architecture's declared one, never inferred: with unequal
        // heads the two orders place value head h at different key heads, and the
        // GatedDeltaRule op reads q/k head h / group (GROUPED) from the tensors as stored.
        final int declaredOrder = config.getGdnValueHeadOrder() != 0
                ? config.getGdnValueHeadOrder() : gdnValueHeadOrder(numGdnHeads, numKeyHeads);
        if (declaredOrder != ArchitectureConfig.GDN_V_HEADS_GROUPED
                && declaredOrder != ArchitectureConfig.GDN_V_HEADS_TILED) {
            throw new IllegalArgumentException("Layer " + layerIdx + " GDN value-head order "
                    + declaredOrder + " is neither GDN_V_HEADS_GROUPED nor GDN_V_HEADS_TILED");
        }
        if (declaredOrder == ArchitectureConfig.GDN_V_HEADS_GROUPED && numGdnHeads % numKeyHeads != 0) {
            // GROUPED stores value head h at flat position h and the op maps it to q/k head
            // h / group: a value-head count that is not a whole multiple of the key-head
            // count has no grouped placement.
            throw new IllegalArgumentException("Layer " + layerIdx + " GDN declares GROUPED value"
                    + " heads but the value-head count " + numGdnHeads
                    + " is not a multiple of the key-head count " + numKeyHeads);
        }
        if (declaredOrder == ArchitectureConfig.GDN_V_HEADS_TILED && numGdnHeads == numKeyHeads) {
            throw new IllegalArgumentException("Layer " + layerIdx + " GDN declares TILED value heads"
                    + " but the key and value head counts are equal (" + numKeyHeads
                    + "): the two orders coincide, so the declaration states nothing");
        }
        // A TILED GGUF stores value head h for key head h % n_k at flat position h, while the
        // op reads q/k head h / group at flat position h. The head gather below reorders the
        // value-side rows (v, gate, and the [n_v]-indexed beta/alpha/decay vectors) from the
        // stored TILED order into the op's GROUPED one: grouped position (k, r) holds stored
        // position k + r * n_k.
        final int[] valueHeadGather = declaredOrder == ArchitectureConfig.GDN_V_HEADS_TILED
                ? tiledToGroupedHeadGather(numGdnHeads, numKeyHeads) : null;
        int headDimQK = qkDim / numKeyHeads;
        int headDimV = vDim / numGdnHeads;

        if (layerIdx == 0) {
            log.info("Layer {} GDN: gdnHeads={}, headDimQK={}, headDimV={}, qkvDim={}, qkDim={}, vDim={}, gateDim={}",
                    layerIdx, numGdnHeads, headDimQK, headDimV, qkvDim, qkDim, vDim,
                    gateWeight != null
                            ? QuantizedLinear.logicalOutputDim(
                                    weights, prefix + ".attn_gate.weight", gateWeight)
                            : 0);
            log.info("Layer {} GDN weights: ssmA={} alpha={} beta={} dtBias={} ssmNorm={} gate={} out={}",
                    layerIdx,
                    ssmA != null ? Arrays.toString(ssmA.shape()) + " vals=" + ssmA : "null",
                    alphaWeight != null ? Arrays.toString(alphaWeight.shape()) : "null",
                    betaWeight != null ? Arrays.toString(betaWeight.shape()) : "null",
                    dtBias != null ? Arrays.toString(dtBias.shape()) + " vals=" + dtBias : "null",
                    ssmNormWeight != null ? Arrays.toString(ssmNormWeight.shape()) : "null",
                    gateWeight != null ? Arrays.toString(gateWeight.shape()) : "null",
                    outWeight != null ? Arrays.toString(outWeight.shape()) : "null");
        }

        // 1. QKV projection: [B, L, hidden] -> [B, L, qkvDim]
        // Keep the FP32 accumulator output (matching gate/alpha/beta below) so
        // HorizontalFusionOptimizations fuses in_proj_qkv with in_proj_z/alpha/beta into
        // one matmul per GDN layer and avoids a redundant FLOAT -> BF16/FP16 -> FLOAT round-trip
        // across causal_conv1d (which natively accepts FP32 x with BF16/FP16 weights and state).
        SDVariable qkv;
        SDVariable fusedZ = null;
        if (qkvGateWeight != null) {
            SDVariable wQkvGate = weightVar(sd, attnPrefix + "qkv_gate.weight", qkvGateWeight);
            SDVariable qkvz = matMulAccumOutput(sd, "gdn_qkvz_" + layerIdx, input, wQkvGate,
                    weights, prefix + ".attn_qkv_gate.weight", dtype);
            qkv = qkvz.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, qkvDim));
            sd.updateVariableNameAndReference(qkv, "gdn_qkv_" + layerIdx);
            fusedZ = qkvz.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(qkvDim, qkvDim + vDim));
            sd.updateVariableNameAndReference(fusedZ, "gdn_gate_proj_" + layerIdx);
        } else {
            SDVariable wqkv = weightVar(sd, attnPrefix + "qkv.weight", qkvWeight);
            qkv = matMulAccumOutput(sd, "gdn_qkv_" + layerIdx, input, wqkv,
                    weights, prefix + ".attn_qkv.weight", dtype);
        }

        // 2. Causal conv1d with SiLU activation
        boolean exportPrefixes = config.isExportRecurrentStatePrefixes() && actualSequenceLength != null;
        if (convWeight != null) {
            SDVariable wConv = weightVar(sd, attnPrefix + "conv.weight", convWeight);
            if (exportPrefixes) {
                // Accepted-prefix capture: emit per-prefix history checkpoints.
                // Namespaces a per-layer prefix output for the controller's
                // layer/state binding map.
                SDVariable[] convResult = sd.nn().causalConv1dWithPrefix(
                        new String[]{"gdn_conv_" + layerIdx, "conv_state_out_" + layerIdx,
                                     "conv_state_prefix_" + layerIdx},
                        qkv, wConv, null, convStateIn, actualSequenceLength, 1, 0);
                qkv = convResult[0];
            } else {
                SDVariable[] convResult = sd.nn().causalConv1d(
                        new String[]{"gdn_conv_" + layerIdx, "conv_state_out_" + layerIdx},
                        qkv, wConv, null, convStateIn, actualSequenceLength, 1, 0);
                qkv = convResult[0];
            }
        }

        // 3. Upcast conv output once to FLOAT32 for L2-norm + gated_delta_rule (every element
        // of Q, K, and V is consumed in FLOAT32), then split Q [B,L,qkDim], K [B,L,qkDim], V [B,L,vDim].
        SDVariable qkvAccum = GGMLDTypePolicy.castForAccumulation(qkv, "gdn_qkv_accum_" + layerIdx);
        SDVariable qProj = qkvAccum.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, qkDim));
        sd.updateVariableNameAndReference(qProj, "gdn_q_" + layerIdx);
        SDVariable kProj = qkvAccum.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(qkDim, 2 * qkDim));
        sd.updateVariableNameAndReference(kProj, "gdn_k_" + layerIdx);
        SDVariable vProj = qkvAccum.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(2 * qkDim, 2 * qkDim + vDim));
        sd.updateVariableNameAndReference(vProj, "gdn_v_" + layerIdx);

        // 4. Reshape to [B, L, H, D] - Q/K share D_k, V has D_v
        SDVariable qkHeadShape = sharedShapeVector(sd, input, layerIdx, config, numKeyHeads, headDimQK);
        SDVariable vHeadShape = sharedShapeVector(sd, input, layerIdx, config, numGdnHeads, headDimV);

        SDVariable q = sd.reshape("gdn_q_reshaped_" + layerIdx, qProj, qkHeadShape);
        SDVariable k = sd.reshape("gdn_k_reshaped_" + layerIdx, kProj, qkHeadShape);
        SDVariable v = sd.reshape("gdn_v_reshaped_" + layerIdx, vProj, vHeadShape);
        if (valueHeadGather != null) {
            v = gatherHeadRows(sd, "gdn_v_gather_" + layerIdx, v, valueHeadGather, 2);
        }

        // 5. L2-normalize Q and K (and fold Q's 1/sqrt(D) scale) via fused rms_norm:
        //   RMSNorm(x, gamma, eps/D) = x / sqrt(mean(x^2) + eps/D) * gamma
        //                            = x / sqrt(sum(x^2) + eps) * (sqrt(D) * gamma).
        // With gamma_K = 1/sqrt(D) and gamma_Q = 1/D, this equals L2Norm(K) and L2Norm(Q)/sqrt(D)
        // in one kernel per tensor with no HALF round-trip.
        String qL2GammaName = "shared_gdn_q_l2norm_gamma_" + headDimQK;
        SDVariable qL2Gamma = sd.hasVariable(qL2GammaName)
                ? sd.getVariable(qL2GammaName)
                : sd.constant(qL2GammaName, Nd4j.valueArrayOf(
                        new long[]{headDimQK}, (float) (1.0 / headDimQK), DataType.FLOAT));
        String kL2GammaName = "shared_gdn_k_l2norm_gamma_" + headDimQK;
        SDVariable kL2Gamma = sd.hasVariable(kL2GammaName)
                ? sd.getVariable(kL2GammaName)
                : sd.constant(kL2GammaName, Nd4j.valueArrayOf(
                        new long[]{headDimQK}, (float) (1.0 / Math.sqrt(headDimQK)), DataType.FLOAT));
        double l2Eps = 1e-6 / headDimQK;
        q = sd.nn().rmsNorm("gdn_q_scaled_" + layerIdx, q, qL2Gamma, l2Eps);
        k = sd.nn().rmsNorm("gdn_k_compute_" + layerIdx, k, kL2Gamma, l2Eps);

        // 5c. Q/K keep their key-head count: gated_delta_rule reads Q/K head h / group
        // for value head h (grouped heads), so no repeat is materialized. A TILED GGUF's
        // value-side tensors are reordered into that grouping by the head gather.

        // 6. Compute beta (update gate): sigmoid(input @ Wbeta^T) -> [B, L, H]
        // Reference: beta = sigmoid(in_proj_b(x))  - NO dt_bias added here.
        // The row source is whichever tensor the GGUF carries, and each source's rows are in
        // its own head order, so the projected [B, L, H] rows are gathered into the op's
        // GROUPED order:
        //   - ssm_beta.weight / ssm_alpha.weight: the stored value-head order (identity for
        //     grouped GGUFs, the TILED gather for tiled ones);
        //   - ssm_ba.weight ([2*n_v, hidden], rows grouped per key head as
        //     [beta(n_v/n_k) | alpha(n_v/n_k)], the qwen3next converter): beta head h
        //     (grouped h = k*g + r) reads row k*2g + r, alpha row k*2g + g + r;
        //   - ssm_beta_alpha (dense qwen35 GGUFs): one plain [beta | alpha] row
        //     concatenation, beta rows [0, n_v) and alpha rows [n_v, 2*n_v) in the stored
        //     value-head order.
        INDArray ssmBa = weights.get(prefix + ".ssm_ba.weight");
        String ssmBetaAlphaKey = weights.containsKey(prefix + ".ssm_beta_alpha.weight")
                ? prefix + ".ssm_beta_alpha.weight"
                : prefix + ".ssm_beta_alpha";
        INDArray ssmBetaAlpha = weights.get(ssmBetaAlphaKey);
        int fusedBetaSources = (betaWeight != null ? 1 : 0) + (ssmBa != null ? 1 : 0)
                + (ssmBetaAlpha != null ? 1 : 0);
        if (fusedBetaSources > 1) {
            throw new IllegalStateException("Layer " + layerIdx + " GDN carries " + fusedBetaSources
                    + " beta/alpha sources (ssm_beta.weight, ssm_ba.weight, ssm_beta_alpha[.weight])"
                    + ": exactly one form is defined");
        }
        int[] betaRowGather;
        if (betaWeight != null) {
            betaRowGather = valueHeadGather;
        } else if (ssmBetaAlpha != null) {
            if (valueHeadGather != null) {
                betaRowGather = valueHeadGather;
            } else {
                betaRowGather = new int[numGdnHeads];
                for (int h = 0; h < numGdnHeads; h++) {
                    betaRowGather[h] = h;
                }
            }
        } else {
            betaRowGather = ssmBaRowGather(numGdnHeads, numKeyHeads, false);
        }
        SDVariable sharedBaProj = null;
        SDVariable beta;
        if (betaWeight != null) {
            SDVariable wBeta = weightVar(sd, attnPrefix + "beta.weight", betaWeight);
            beta = matMulAccumOutput(sd, "gdn_beta_proj_" + layerIdx, input, wBeta, weights, prefix + ".ssm_beta.weight", dtype);
        } else if (ssmBa != null) {
            SDVariable wBa = weightVar(sd, attnPrefix + "ba.weight", ssmBa);
            // One matmul of the fused tensor supplies both beta and alpha rows via complementary gathers.
            sharedBaProj = matMulAccumOutput(sd, "gdn_ba_proj_" + layerIdx, input, wBa, weights, prefix + ".ssm_ba.weight", dtype);
            beta = sharedBaProj;
        } else if (ssmBetaAlpha != null) {
            SDVariable wBa = weightVar(sd, attnPrefix + "beta_alpha", ssmBetaAlpha);
            sharedBaProj = matMulAccumOutput(sd, "gdn_beta_alpha_proj_" + layerIdx, input, wBa, weights, ssmBetaAlphaKey, dtype);
            beta = sharedBaProj;
        } else {
            throw new IllegalStateException("Layer " + layerIdx + " GDN has no beta source"
                    + " (ssm_beta.weight, ssm_ba.weight or ssm_beta_alpha[.weight]): the update gate"
                    + " would silently become the constant 1");
        }
        if (betaRowGather != null) {
            beta = gatherHeadRows(sd, "gdn_beta_gather_" + layerIdx, beta, betaRowGather, 2);
        }
        beta = sd.nn.sigmoid("gdn_beta_" + layerIdx, beta);
        beta = GGMLDTypePolicy.castForAccumulation(beta, "gdn_beta_compute_" + layerIdx);

        // 7. Compute gate (decay) in log-domain.
        // Hugging Face: g = -exp(A_log) * softplus(a_proj + dt_bias).
        // GGUF already stores ssm_a as -exp(A_log), matching llama.cpp's direct multiply:
        // gate = softplus(alpha + dt_bias) * ssm_a. Do not exponentiate or negate it again.
        // The GatedDeltaRule op applies exp(g) internally, so the negative coefficient produces
        // a decay factor in (0, 1].
        if (ssmA == null) {
            throw new IllegalStateException("Layer " + layerIdx + " GDN is missing " + prefix
                    + ".ssm_a (the -exp(A_log) decay coefficient): the decay would lose its"
                    + " data-dependent part and silently become a no-op");
        }
        if (fusedBetaSources == 0) {
            throw new IllegalStateException("Layer " + layerIdx + " GDN has no alpha source"
                    + " (ssm_alpha.weight, ssm_ba.weight or ssm_beta_alpha[.weight]): the decay would"
                    + " lose its data-dependent part");
        }
        int[] alphaRowGather;
        if (betaWeight != null) {
            alphaRowGather = valueHeadGather;
        } else if (ssmBa != null) {
            alphaRowGather = ssmBaRowGather(numGdnHeads, numKeyHeads, true);
        } else {
            // ssm_beta_alpha: the alpha rows are the beta rows shifted down by n_v.
            if (valueHeadGather != null) {
                alphaRowGather = shiftGather(valueHeadGather, numGdnHeads);
            } else {
                alphaRowGather = new int[numGdnHeads];
                for (int h = 0; h < numGdnHeads; h++) {
                    alphaRowGather[h] = numGdnHeads + h;
                }
            }
        }
        SDVariable decayCoefficient = GGMLDTypePolicy.castForAccumulation(
                weightVar(sd, attnPrefix + "a", ssmA), "gdn_decay_coefficient_" + layerIdx);
        if (valueHeadGather != null) {
            // ssm_a and ssm_dt.bias are [n_v] vectors in the stored value-head order.
            decayCoefficient = gatherHeadRows(sd, "gdn_a_gather_" + layerIdx, decayCoefficient,
                    valueHeadGather, 0);
        }
        SDVariable aProj;
        if (alphaWeight != null) {
            SDVariable wAlpha = weightVar(sd, attnPrefix + "alpha.weight", alphaWeight);
            aProj = GGMLDTypePolicy.castForAccumulation(
                    matMulAccumOutput(sd, "gdn_alpha_proj_" + layerIdx, input, wAlpha,
                            weights, prefix + ".ssm_alpha.weight", dtype),
                    "gdn_alpha_proj_accum_" + layerIdx); // [B,L,H]
        } else {
            // Reuse the single fused projection computed above; alphaRowGather selects the alpha rows.
            aProj = GGMLDTypePolicy.castForAccumulation(
                    sharedBaProj, "gdn_alpha_proj_accum_" + layerIdx); // [B,L,2H]
        }
        if (alphaRowGather != null) {
            aProj = gatherHeadRows(sd, "gdn_alpha_gather_" + layerIdx, aProj, alphaRowGather, 2);
        }
        if (dtBias != null) {
            SDVariable dtBiasAccum = GGMLDTypePolicy.castForAccumulation(
                    weightVar(sd, attnPrefix + "dt.bias", dtBias), "gdn_dt_bias_" + layerIdx);
            if (valueHeadGather != null) {
                dtBiasAccum = gatherHeadRows(sd, "gdn_dt_bias_gather_" + layerIdx, dtBiasAccum,
                        valueHeadGather, 0);
            }
            aProj = aProj.add("gdn_a_plus_bias_" + layerIdx, dtBiasAccum);
        }
        SDVariable sp = sd.nn.softplus("gdn_softplus_" + layerIdx, aProj); // softplus(a + bias): [B,L,H]
        // g = ssm_a * softplus(a + bias), broadcast [H] * [B,L,H] -> [B,L,H]
        SDVariable gateDecay = sp.mul("gdn_gate_decay_" + layerIdx, decayCoefficient);

        // 8. Gated delta rule: [B, L, H, D] -> [B, L, H, D]
        SDVariable[] gdrResult;
        if (config.isInPlaceRecurrentStateCommit() && gdnStateIn != null) {
            // One flag placeholder shared by every layer (see ArchitectureConfig).
            SDVariable commitFlag = sd.hasVariable(ModelArchitecture.RECURRENT_STATE_COMMIT_NAME)
                    ? sd.getVariable(ModelArchitecture.RECURRENT_STATE_COMMIT_NAME)
                    : sd.placeHolder(ModelArchitecture.RECURRENT_STATE_COMMIT_NAME, DataType.INT);
            String[] names = exportPrefixes
                    ? new String[]{"gdn_out_" + layerIdx, "gdn_state_out_" + layerIdx,
                                   "gdn_state_prefix_" + layerIdx}
                    : new String[]{"gdn_out_" + layerIdx, "gdn_state_out_" + layerIdx};
            SDVariable[] outputs = exportPrefixes
                    ? new GatedDeltaRuleWithPrefix(sd, q, k, v, beta, gateDecay, gdnStateIn,
                            actualSequenceLength, commitFlag).outputVariables()
                    : new GatedDeltaRule(sd, q, k, v, beta, gateDecay, gdnStateIn,
                            actualSequenceLength, commitFlag).outputVariables();
            gdrResult = new SDVariable[outputs.length];
            for (int i = 0; i < outputs.length; i++) {
                gdrResult[i] = sd.updateVariableNameAndReference(outputs[i], names[i]);
            }
        } else if (exportPrefixes) {
            // Accepted-prefix capture: emit per-timestep state checkpoints from the
            // companion op. Ordinary outputs (activation + final state) are identical
            // to the legacy op; the extra third output is the prefix tensor.
            gdrResult = sd.nn().gatedDeltaRuleWithPrefix(
                    new String[]{"gdn_out_" + layerIdx, "gdn_state_out_" + layerIdx,
                                 "gdn_state_prefix_" + layerIdx},
                    q, k, v, beta, gateDecay, gdnStateIn, actualSequenceLength);
        } else {
            gdrResult = sd.nn().gatedDeltaRule(
                    new String[]{"gdn_out_" + layerIdx, "gdn_state_out_" + layerIdx},
                    q, k, v, beta, gateDecay, gdnStateIn, actualSequenceLength);
        }
        SDVariable gdnOut = gdrResult[0];

        // 9. Gated RMSNorm per-head: output = RMSNorm(gdnOut) * weight * SiLU(z)
        // Reference: Qwen3_5RMSNormGated - RMSNorm FIRST, then gate with SiLU(z)
        // gdnOut is still [B, L, H, D] here
        if (ssmNormWeight != null) {
            // Per-head RMSNorm: normalize along last dim (headDim=128), weight is [128]
            gdnOut = applyHeadNorm(sd, gdnOut, "model.layers." + layerIdx + ".gdn.ssm_norm_" + layerIdx,
                    attnPrefix + "ssm_norm_" + physLayer + ".weight",
                    ssmNormWeight, config.getLayerNormEpsilon());
        }
        if (fusedZ != null || gateWeight != null) {
            SDVariable z;
            if (fusedZ != null) {
                z = fusedZ;
            } else {
                SDVariable wGate = weightVar(sd, attnPrefix + "gate.weight", gateWeight);
                z = matMulAccumOutput(sd, "gdn_gate_proj_" + layerIdx, input, wGate, weights, prefix + ".attn_gate.weight", dtype); // [B,L,vDim]
            }
            SDVariable zReshaped = sd.reshape("gdn_z_reshaped_" + layerIdx, z, vHeadShape); // [B,L,H,headDimV]
            if (valueHeadGather != null) {
                zReshaped = gatherHeadRows(sd, "gdn_z_gather_" + layerIdx, zReshaped, valueHeadGather, 2);
            }
            SDVariable zAccum = GGMLDTypePolicy.castForAccumulation(
                    zReshaped, "gdn_gate_input_" + layerIdx);
            if ("sigmoid".equalsIgnoreCase(config.getGdnOutputGateType())) {
                SDVariable gateAct = sd.nn.sigmoid("gdn_gate_act_" + layerIdx, zAccum);
                gdnOut = gdnOut.mul("gdn_gated_" + layerIdx, gateAct);
            } else if (dtype != DataType.FLOAT && zAccum.dataType() == gdnOut.dataType()) {
                gdnOut = sd.nn().swishMul("gdn_gated_" + layerIdx, zAccum, gdnOut);
            } else {
                SDVariable gateAct = sd.nn.swish("gdn_gate_act_" + layerIdx, zAccum);
                gdnOut = gdnOut.mul("gdn_gated_" + layerIdx, gateAct);
            }
        }
        gdnOut = GGMLDTypePolicy.castTo(
                gdnOut, "gdn_output_cast_" + layerIdx, dtype);
        if (valueHeadGather != null) {
            // Restore the TILED value-head order that ssm_out.weight's input columns expect.
            gdnOut = gatherHeadRows(sd, "gdn_out_ungather_" + layerIdx, gdnOut,
                    groupedToTiledHeadGather(numGdnHeads, numKeyHeads), 2);
        }

        // 10. Reshape from [B, L, H, D_v] to [B, L, H*D_v]
        SDVariable flatShape = sharedShapeVector(sd, input, layerIdx, config, vDim);
        gdnOut = sd.reshape("gdn_flat_" + layerIdx, gdnOut, flatShape);

        // 11. Output projection: [B, L, vDim] -> [B, L, hidden]
        SDVariable wOut = weightVar(sd, attnPrefix + "out.weight", outWeight);
        return QuantizedLinear.matMul(sd, "gdn_proj_" + layerIdx, gdnOut, wOut, weights, prefix + ".ssm_out.weight", dtype);
    }

    /**
     * Linear projection whose consumer immediately operates in the accumulation dtype (FP32 for
     * HALF/BFLOAT16/FP8 models). Keeping the matmul's FP32 accumulator output avoids emitting a
     * redundant {@code FLOAT -> dtype -> FLOAT} cast round-trip around dense projections.
     */
    private static SDVariable matMulAccumOutput(SameDiff sd, String name, SDVariable activation,
            SDVariable weightVar, Map<String, INDArray> weights, String ggufWeightName, DataType dtype) {
        return GGMLDTypePolicy.requiresFp32Accumulation(dtype)
                ? QuantizedLinear.matMulFloatOutput(sd, name, activation, weightVar, weights, ggufWeightName, dtype)
                : QuantizedLinear.matMul(sd, name, activation, weightVar, weights, ggufWeightName, dtype);
    }

    /**
     * The stored flat position each GROUPED value head reads a TILED GGUF's value-side rows
     * from: grouped head {@code h = k * g + r} (key head k, repetition r) is stored at
     * {@code k + r * n_k}. Null-safe callers only call this under the TILED declaration.
     */
    static int[] tiledToGroupedHeadGather(int valueHeads, int keyHeads) {
        int group = valueHeads / keyHeads;
        int[] gather = new int[valueHeads];
        for (int h = 0; h < valueHeads; h++) {
            gather[h] = (h / group) + (h % group) * keyHeads;
        }
        return gather;
    }

    /**
     * Inverse of {@link #tiledToGroupedHeadGather(int, int)}: stored TILED position
     * {@code h = k + r * n_k} reads GROUPED head {@code k * g + r} so {@code ssm_out.weight}
     * receives its input columns in the GGUF's stored TILED head order.
     */
    static int[] groupedToTiledHeadGather(int valueHeads, int keyHeads) {
        int group = valueHeads / keyHeads;
        int[] gather = new int[valueHeads];
        for (int h = 0; h < valueHeads; h++) {
            gather[h] = (h % keyHeads) * group + (h / keyHeads);
        }
        return gather;
    }

    /**
     * The row index fused {@code ssm_ba.weight} holds each GROUPED head's beta or alpha
     * projection row at: rows are grouped per key head as {@code [beta(g) | alpha(g)]}, so
     * grouped head {@code h = k * g + r} reads row {@code k * 2g + r} (beta) or
     * {@code k * 2g + g + r} (alpha) of the projection output.
     */
    static int[] ssmBaRowGather(int valueHeads, int keyHeads, boolean alphaRow) {
        int group = valueHeads / keyHeads;
        int[] gather = new int[valueHeads];
        for (int h = 0; h < valueHeads; h++) {
            gather[h] = (h / group) * 2 * group + (alphaRow ? group : 0) + (h % group);
        }
        return gather;
    }

    /** {@code gather[h] + shift} for every h: the fused row-concatenation forms' alpha side. */
    private static int[] shiftGather(int[] gather, int shift) {
        int[] shifted = new int[gather.length];
        for (int h = 0; h < gather.length; h++) shifted[h] = gather[h] + shift;
        return shifted;
    }

    /**
     * Gathers {@code base}'s head rows into the op's GROUPED order along {@code axis}: the
     * [n_v] vectors on axis 0, the [B, L, H] projections on axis 2, the [B, L, H, D] head
     * slices on axis 2.
     */
    private static SDVariable gatherHeadRows(SameDiff sd, String name, SDVariable base, int[] gather,
            int axis) {
        return sd.gather(name, base, sd.constant(Nd4j.createFromArray(gather)), axis);
    }

    /**
     * Simple fused QKV attention (no SSM, no gating).
     */
    private SDVariable buildFusedQKVAttention(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype) {

        int physLayer = physicalWeightLayer(layerIdx);
        String prefix = "blk." + physLayer;
        int numHeads = config.getNumAttentionHeads();
        int numKVHeads = config.getNumKVHeads();
        int headDim = config.getHeadDimension();

        INDArray qkvWeight = weights.get(prefix + ".attn_qkv.weight");
        INDArray oWeight = weights.get(prefix + ".attn_output.weight");

        if (qkvWeight == null || oWeight == null) {
            throw new IllegalStateException("Layer " + layerIdx + " fused QKV attention is missing "
                    + (qkvWeight == null ? prefix + ".attn_qkv.weight" : prefix + ".attn_output.weight")
                    + ": the layer cannot pass through silently");
        }

        if (headDim <= 0) {
            // Derive from logical QKV output size. Runtime-quantized packed arrays do not expose matrix shape.
            int qkvOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_qkv.weight", qkvWeight);
            int totalHeads = numHeads + 2 * numKVHeads;
            headDim = qkvOutDim / totalHeads;
        }

        int qDim = numHeads * headDim;
        int kDim = numKVHeads * headDim;
        int vDim = numKVHeads * headDim;

        String attnPrefix = "model.layers." + physLayer + ".self_attn.";
        SDVariable wqkv = weightVar(sd, attnPrefix + "qkv_proj.weight", qkvWeight);
        SDVariable wo = weightVar(sd, attnPrefix + "o_proj.weight", oWeight);

        // Upcast to FP32 to prevent FP16 overflow in large fused QKV projections.
        SDVariable qkv = QuantizedLinear.matMul(sd, "qkv_" + layerIdx, input, wqkv, weights, prefix + ".attn_qkv.weight", dtype);

        INDArray qkvBias = weights.get(prefix + ".attn_qkv.bias");
        if (qkvBias != null) {
            qkv = qkv.add(weightVar(sd, attnPrefix + "qkv_proj.bias", qkvBias));
        }

        SDVariable q = qkv.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, qDim));
        sd.updateVariableNameAndReference(q, "q_split_" + layerIdx);
        SDVariable k = qkv.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(qDim, qDim + kDim));
        sd.updateVariableNameAndReference(k, "k_split_" + layerIdx);
        SDVariable v = qkv.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(qDim + kDim, qDim + kDim + vDim));
        sd.updateVariableNameAndReference(v, "v_split_" + layerIdx);

        SDVariable qShapeVar = sharedShapeVector(sd, input, layerIdx, config, numHeads, headDim);
        SDVariable kvShapeVar = sharedShapeVector(sd, input, layerIdx, config, numKVHeads, headDim);

        q = sd.reshape("q_heads_" + layerIdx, q, qShapeVar);
        k = sd.reshape("k_heads_" + layerIdx, k, kvShapeVar);
        v = sd.reshape("v_heads_" + layerIdx, v, kvShapeVar);

        if (config.isUseRotaryEmbeddings()) {
            q = sd.nn().fusedRoPE("q_rope_" + layerIdx, q, null,
                    config.getRopeType(), config.getRopeFreqBase(), 1.0,
                    config.getRopeDimensionCount());

            k = sd.nn().fusedRoPE("k_rope_" + layerIdx, k, null,
                    config.getRopeType(), config.getRopeFreqBase(), 1.0,
                    config.getRopeDimensionCount());
        }

        // FusedRoPE promotes HALF->FLOAT internally; V must match Q/K dtype
        v = GGMLDTypePolicy.castTo(v, "v_attention_type_" + layerIdx, q.dataType());

        SDVariable attnOut = sd.nn.dotProductAttentionV2(
                "attn_out_" + layerIdx,
                q, v, k, null, null,
                0.0, 0.0, true, false
        );

        int attnOutDim = numHeads * headDim;
        SDVariable outShapeVar = sharedShapeVector(sd, input, layerIdx, config, attnOutDim);
        SDVariable attnFlat = sd.reshape("attn_flat_" + layerIdx, attnOut, outShapeVar);

        return QuantizedLinear.matMul(sd, "attn_proj_" + layerIdx, attnFlat, wo, weights, prefix + ".attn_output.weight", dtype);
    }

    // ========================================================================
    // FFN variants
    // ========================================================================

    protected SDVariable buildSwiGLUFFN(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype) {
        return buildSwiGLUFFN(sd, input, layerIdx, config, weights, dtype, false);
    }

    protected SDVariable buildSwiGLUFFN(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            boolean enableRuntimeLoraHooks) {

        int physLayer = physicalWeightLayer(layerIdx);
        String prefix = "blk." + physLayer;

        INDArray gateWeight = weights.get(prefix + ".ffn_gate.weight");
        INDArray upWeight = weights.get(prefix + ".ffn_up.weight");
        INDArray downWeight = weights.get(prefix + ".ffn_down.weight");

        if (gateWeight == null || upWeight == null || downWeight == null) {
            log.warn("Missing FFN weights for layer {}", layerIdx);
            return input;
        }

        String mlpPrefix = "model.layers." + physLayer + ".mlp.";
        SDVariable wGate = weightVar(sd, mlpPrefix + "gate_proj.weight", gateWeight);
        SDVariable wUp = weightVar(sd, mlpPrefix + "up_proj.weight", upWeight);
        SDVariable wDown = weightVar(sd, mlpPrefix + "down_proj.weight", downWeight);

        // Upcast to FP32 to prevent FP16 overflow in large intermediate projections.
        SDVariable gate = QuantizedLinear.matMul(sd, "gate_" + layerIdx, input, wGate, weights, prefix + ".ffn_gate.weight", dtype);
        SDVariable up = QuantizedLinear.matMul(sd, "up_" + layerIdx, input, wUp, weights, prefix + ".ffn_up.weight", dtype);
        if (enableRuntimeLoraHooks) {
            int gateOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".ffn_gate.weight", gateWeight);
            int upOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".ffn_up.weight", upWeight);
            gate = applyInGraphRuntimeLora(sd, input, gate, "lora_gate", layerIdx, config.getHiddenSize(), gateOutDim, dtype);
            up = applyInGraphRuntimeLora(sd, input, up, "lora_up", layerIdx, config.getHiddenSize(), upOutDim, dtype);
        }

        SDVariable hidden = gate.dataType() == up.dataType()
                ? sd.nn().swishMul("swiglu_" + layerIdx, gate, up)
                : sd.nn.swish(gate).mul("swiglu_" + layerIdx, up);

        SDVariable down = QuantizedLinear.matMul(sd, "down_" + layerIdx, hidden, wDown, weights, prefix + ".ffn_down.weight", dtype);
        if (enableRuntimeLoraHooks) {
            int gateOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".ffn_gate.weight", gateWeight);
            int downOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".ffn_down.weight", downWeight);
            down = applyInGraphRuntimeLora(sd, hidden, down, "lora_down", layerIdx, gateOutDim, downOutDim, dtype);
        }
        return down;
    }

    private SDVariable buildGELUFFN(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype) {

        int physLayer = physicalWeightLayer(layerIdx);
        String prefix = "blk." + physLayer;

        INDArray upWeight = weights.get(prefix + ".ffn_up.weight");
        INDArray downWeight = weights.get(prefix + ".ffn_down.weight");

        if (upWeight == null || downWeight == null) {
            log.warn("Missing GELU FFN weights for layer {}", layerIdx);
            return input;
        }

        String mlpPrefix = "model.layers." + physLayer + ".mlp.";
        SDVariable wUp = weightVar(sd, mlpPrefix + "up_proj.weight", upWeight);
        SDVariable wDown = weightVar(sd, mlpPrefix + "down_proj.weight", downWeight);

        // Upcast to FP32 to prevent FP16 overflow in large intermediate projections.
        SDVariable up = QuantizedLinear.matMul(sd, "up_" + layerIdx, input, wUp, weights, prefix + ".ffn_up.weight", dtype);
        SDVariable activated = sd.nn.gelu("gelu_" + layerIdx, up);
        return QuantizedLinear.matMul(sd, "down_" + layerIdx, activated, wDown, weights, prefix + ".ffn_down.weight", dtype);
    }

    /**
     * Build a Mixture-of-Experts FFN block.
     */
    private SDVariable buildMoEFFN(SameDiff sd, SDVariable input, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            INDArray routerGateWeight) {

        int physLayer = physicalWeightLayer(layerIdx);
        String prefix = "blk." + physLayer;
        String mlpPrefix = "model.layers." + physLayer + ".mlp.";

        SDVariable gate = weightVar(sd, mlpPrefix + "gate.weight", routerGateWeight);
        // Router logits: small dimension (num_experts), FP32 cast still avoids NaN in softmax
        SDVariable routerLogits = QuantizedLinear.matMul(sd, "router_logits_" + layerIdx, input, gate, weights, prefix + ".ffn_gate_inp.weight", dtype);
        SDVariable routerWeights = sd.nn.softmax("router_weights_" + layerIdx, routerLogits, -1);

        int numExperts = 0;
        while (weights.containsKey(prefix + ".ffn_gate." + numExperts + ".weight")) {
            numExperts++;
        }

        if (numExperts == 0) {
            log.warn("MoE router found but no expert weights for layer {}", layerIdx);
            return input;
        }

        SDVariable combined = null;
        for (int e = 0; e < numExperts; e++) {
            SDVariable expertOut = buildExpertSwiGLU(sd, input, layerIdx, e, weights, dtype);
            SDVariable expertWeight = routerWeights.get(SDIndex.all(), SDIndex.all(), SDIndex.point(e));
            SDVariable weighted = expertOut.mul("weighted_e" + e + "_" + layerIdx, expertWeight);
            combined = (combined == null) ? weighted : combined.add("combine_e" + e + "_" + layerIdx, weighted);
        }

        INDArray sharedGateW = weights.get(prefix + ".ffn_gate_shexp.weight");
        if (sharedGateW != null) {
            SDVariable sharedOut = buildExpertSwiGLU(sd, input, layerIdx, "shared", weights, dtype);
            combined = combined.add("moe_shared_" + layerIdx, sharedOut);
        }

        return combined != null ? combined : input;
    }

    private SDVariable buildExpertSwiGLU(SameDiff sd, SDVariable input, int layerIdx,
            int expertIdx, Map<String, INDArray> weights, DataType dtype) {
        return buildExpertSwiGLU(sd, input, layerIdx, String.valueOf(expertIdx), weights, dtype);
    }

    private SDVariable buildExpertSwiGLU(SameDiff sd, SDVariable input, int layerIdx,
            String expertId, Map<String, INDArray> weights, DataType dtype) {

        int physLayer = physicalWeightLayer(layerIdx);
        String prefix = "blk." + physLayer;
        String weightSuffix = "shared".equals(expertId) ? "_shexp" : "." + expertId;
        String nameSuffix = "_" + layerIdx + "_e" + expertId;

        INDArray gateW = weights.get(prefix + ".ffn_gate" + weightSuffix + ".weight");
        INDArray upW = weights.get(prefix + ".ffn_up" + weightSuffix + ".weight");
        INDArray downW = weights.get(prefix + ".ffn_down" + weightSuffix + ".weight");

        if (gateW == null || upW == null || downW == null) {
            log.warn("Missing expert FFN weights for layer {} expert {}", layerIdx, expertId);
            return input;
        }

        String mlpPrefix = "model.layers." + physLayer + ".mlp.expert_" + expertId + ".";
        SDVariable wGate = weightVar(sd, mlpPrefix + "gate_proj.weight", gateW);
        SDVariable wUp = weightVar(sd, mlpPrefix + "up_proj.weight", upW);
        SDVariable wDown = weightVar(sd, mlpPrefix + "down_proj.weight", downW);

        // Upcast to FP32 to prevent FP16 overflow in large expert projections.
        SDVariable g = QuantizedLinear.matMul(sd, "gate" + nameSuffix, input, wGate, weights, prefix + ".ffn_gate" + weightSuffix + ".weight", dtype);
        SDVariable u = QuantizedLinear.matMul(sd, "up" + nameSuffix, input, wUp, weights, prefix + ".ffn_up" + weightSuffix + ".weight", dtype);

        SDVariable h = g.dataType() == u.dataType()
                ? sd.nn().swishMul("swiglu" + nameSuffix, g, u)
                : sd.nn.swish(g).mul("swiglu" + nameSuffix, u);

        return QuantizedLinear.matMul(sd, "down" + nameSuffix, h, wDown, weights, prefix + ".ffn_down" + weightSuffix + ".weight", dtype);
    }

    // ========================================================================
    // Tensor name patterns
    // ========================================================================

    @Override
    public Map<String, String> getTensorNamePatterns() {
        Map<String, String> patterns = new HashMap<>();

        patterns.put("token_embd.weight", "model.embed_tokens.weight");
        patterns.put("output.weight", "lm_head.weight");
        patterns.put("output_norm.weight", "model.norm.weight");

        // Attention layers (separate Q/K/V)
        patterns.put("blk.{layer}.attn_q.weight", "model.layers.{layer}.self_attn.q_proj.weight");
        patterns.put("blk.{layer}.attn_k.weight", "model.layers.{layer}.self_attn.k_proj.weight");
        patterns.put("blk.{layer}.attn_v.weight", "model.layers.{layer}.self_attn.v_proj.weight");
        patterns.put("blk.{layer}.attn_output.weight", "model.layers.{layer}.self_attn.o_proj.weight");

        // Fused QKV attention
        patterns.put("blk.{layer}.attn_qkv.weight", "model.layers.{layer}.self_attn.qkv_proj.weight");
        patterns.put("blk.{layer}.attn_qkv.bias", "model.layers.{layer}.self_attn.qkv_proj.bias");
        patterns.put("blk.{layer}.attn_gate.weight", "model.layers.{layer}.self_attn.gate.weight");

        // QK norms (Qwen3.5 gated attention)
        patterns.put("blk.{layer}.attn_q_norm.weight", "model.layers.{layer}.self_attn.q_norm.weight");
        patterns.put("blk.{layer}.attn_k_norm.weight", "model.layers.{layer}.self_attn.k_norm.weight");

        // GDN / SSM tensors
        patterns.put("blk.{layer}.ssm_a", "model.layers.{layer}.gdn.a");
        patterns.put("blk.{layer}.ssm_alpha.weight", "model.layers.{layer}.gdn.alpha.weight");
        patterns.put("blk.{layer}.ssm_beta.weight", "model.layers.{layer}.gdn.beta.weight");
        patterns.put("blk.{layer}.ssm_conv1d.weight", "model.layers.{layer}.gdn.conv.weight");
        patterns.put("blk.{layer}.ssm_dt.bias", "model.layers.{layer}.gdn.dt.bias");
        patterns.put("blk.{layer}.ssm_norm.weight", "model.layers.{layer}.gdn.norm.weight");
        patterns.put("blk.{layer}.ssm_out.weight", "model.layers.{layer}.gdn.out.weight");

        // Attention biases
        patterns.put("blk.{layer}.attn_q.bias", "model.layers.{layer}.self_attn.q_proj.bias");
        patterns.put("blk.{layer}.attn_k.bias", "model.layers.{layer}.self_attn.k_proj.bias");
        patterns.put("blk.{layer}.attn_v.bias", "model.layers.{layer}.self_attn.v_proj.bias");

        // Dense FFN layers
        patterns.put("blk.{layer}.ffn_gate.weight", "model.layers.{layer}.mlp.gate_proj.weight");
        patterns.put("blk.{layer}.ffn_up.weight", "model.layers.{layer}.mlp.up_proj.weight");
        patterns.put("blk.{layer}.ffn_down.weight", "model.layers.{layer}.mlp.down_proj.weight");

        // MoE router gate
        patterns.put("blk.{layer}.ffn_gate_inp.weight", "model.layers.{layer}.mlp.gate.weight");

        // Normalization layers (both standard and Qwen3.5 naming)
        patterns.put("blk.{layer}.attn_norm.weight", "model.layers.{layer}.input_layernorm.weight");
        patterns.put("blk.{layer}.ffn_norm.weight", "model.layers.{layer}.post_attention_layernorm.weight");
        patterns.put("blk.{layer}.post_attention_norm.weight", "model.layers.{layer}.post_attention_layernorm.weight");

        return patterns;
    }
}
