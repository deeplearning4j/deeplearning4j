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
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PagedAttentionForward;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PagedKvAppend;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.ArrayList;
import java.util.Map;
import java.util.Set;

/**
 * Architecture handler for Gemma and Gemma-derived models (Gemma 1-4).
 *
 * <p>Gemma 4 introduces several architectural innovations:</p>
 * <ul>
 *   <li><b>Per-Layer Embedding (PLE)</b>: Each layer has its own embedding correction
 *       table that adjusts token representations per-layer.</li>
 *   <li><b>Alternating attention patterns</b>: Sliding-window (local) attention
 *       alternates with global (full-context) attention layers.</li>
 *   <li><b>Shared KV</b>: The last N layers share key/value projections from a
 *       designated source layer, reducing parameter count and memory.</li>
 *   <li><b>Dual RoPE</b>: Two independent sets of rotary embeddings with different
 *       frequency bases for local and global attention patterns.</li>
 *   <li><b>RMSNorm + SwiGLU FFN</b>: Standard LLaMA-family normalization and FFN.</li>
 * </ul>
 *
 * <p>Earlier Gemma versions (1, 2, 3) are also supported and handled as standard
 * transformer architectures with GQA, RMSNorm, and SwiGLU.</p>
 *
 * @author Eclipse Deeplearning4j Contributors
 */
@Slf4j
public class GemmaArchitecture implements ModelArchitecture {

    private static final Set<String> SUPPORTED_VARIANTS = Set.of(
            "gemma", "gemma2", "gemma3", "gemma4"
    );

    /**
     * Default sliding window size for local attention layers.
     * Gemma 4 uses 512 by default; this can be overridden from metadata.
     */
    private static final int DEFAULT_SLIDING_WINDOW = 512;

    /**
     * Default local RoPE frequency base.
     */
    private static final double DEFAULT_LOCAL_FREQ_BASE = 10000.0;

    /**
     * Default global RoPE frequency base.
     */
    private static final double DEFAULT_GLOBAL_FREQ_BASE = 1000000.0;

    @Override
    public String getName() {
        return "gemma";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return SUPPORTED_VARIANTS;
    }

    /** Exact membership of {@link #getSupportedVariants()} (llama.cpp {@code gemma3n} is a different architecture). */
    @Override
    public boolean canHandle(GGMLMetadata metadata) {
        String arch = metadata.getArchitecture();
        if (arch == null) return false;
        return SUPPORTED_VARIANTS.contains(arch.toLowerCase(Locale.ROOT));
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "gemma"; // Gemma uses <start_of_turn>user\n...<end_of_turn> format
    }

    @Override
    public String getModelSystemProperty() {
        return "gemma.gguf.path";
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        if ("gemma4".equalsIgnoreCase(metadata.getArchitecture())) {
            return new Gemma4Architecture().buildGraph(metadata, weights, options);
        }
        SameDiff sd = SameDiff.create();
        ArchitectureConfig config = getConfig(metadata);

        DataType dtype = options.getTargetDataType();

        int numLayers = config.getNumLayers();
        int hiddenSize = config.getHiddenSize();
        int numHeads = config.getNumAttentionHeads();
        int numKvHeads = config.getNumKVHeads();
        int headDim = config.getHeadDimension();
        int slidingWindow = getSlidingWindowSize(metadata);
        int sharedKvStartLayer = getSharedKvStartLayer(metadata, numLayers);
        int sharedKvSourceLayer = getSharedKvSourceLayer(metadata, sharedKvStartLayer);
        double localFreqBase = getLocalFreqBase(metadata);
        double globalFreqBase = getGlobalFreqBase(metadata);
        double localFreqScale = getLocalFreqScale(metadata);
        double globalFreqScale = getGlobalFreqScale(metadata);

        log.info("Building Gemma graph: {} layers, hidden={}, heads={}, kv_heads={}, headDim={}, " +
                        "slidingWindow={}, sharedKvStart={}, sharedKvSource={}, " +
                        "localFreqBase={}, globalFreqBase={}, dtype={}",
                numLayers, hiddenSize, numHeads, numKvHeads, headDim,
                slidingWindow, sharedKvStartLayer, sharedKvSourceLayer,
                localFreqBase, globalFreqBase, dtype);

        boolean forTraining = options != null && options.isForTraining() && !options.isPagedKvAttention();

        // Autoregressive-decode infrastructure (GGUF in-graph KV contract). The
        // GenerationPipeline detects in-graph KV by the presence of
        // past_key_values.<layer>.key/value inputs and the absence of present_* outputs;
        // without these the loaded graph cannot decode at all.
        // For training graphs (forTraining == true), omit KV-cache/decode placeholders and
        // use pure causal self-attention so training only feeds input_ids.
        SDVariable positionOffset = forTraining ? null : sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = forTraining ? null : sd.placeHolder("cache_position", DataType.INT64);
        SDVariable causalMask = forTraining ? null : sd.placeHolder("_causal_mask", DataType.FLOAT, -1, -1, -1, -1);

        // Per-layer KV cache placeholders: [batch, maxKvLen, numKvHeads, headDim].
        // Shared-KV layers own a cache too; the runtime writes the donor layer's post-RoPE K/V
        // into every shared layer's buffer so each layer's cache is self-contained by name.
        Map<Integer, SDVariable> keyCachePlaceholders = new HashMap<>();
        Map<Integer, SDVariable> valueCachePlaceholders = new HashMap<>();
        if (!forTraining) {
            for (int layer = 0; layer < numLayers; layer++) {
                // Per-layer KV width: Gemma 3n layers vary in KV head count, so derive
                // each placeholder's kv-heads from that layer's actual attn_k weight.
                int layerKvHeads = numKvHeads;
                INDArray kWeightL = weights.get("blk." + layer + ".attn_k.weight");
                if (kWeightL != null && headDim > 0) {
                    int kOutDim = QuantizedLinear.logicalOutputDim(
                            weights, "blk." + layer + ".attn_k.weight", kWeightL);
                    if (kOutDim % headDim == 0) {
                        layerKvHeads = kOutDim / headDim;
                    }
                }
                SDVariable keyCache = sd.placeHolder("past_key_values." + layer + ".key",
                        dtype, -1, -1, layerKvHeads, headDim);
                SDVariable valueCache = sd.placeHolder("past_key_values." + layer + ".value",
                        dtype, -1, -1, layerKvHeads, headDim);
                keyCachePlaceholders.put(layer, keyCache);
                valueCachePlaceholders.put(layer, valueCache);
            }
        }

        // Input placeholder: [batch, seq_len]
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);

        // Token embeddings: [vocab_size, hidden_size]
        INDArray tokenEmbedWeight = weights.get("token_embd.weight");
        if (tokenEmbedWeight == null) {
            throw new IllegalStateException("Missing token embedding weights");
        }
        SDVariable tokenEmbed = sd.var("model.embed_tokens.weight", tokenEmbedWeight);

        // Gather embeddings: [batch, seq_len, hidden_size]
        boolean compactEmbedding = tokenEmbed.dataType() != dtype;
        SDVariable hidden = sd.gather(
                compactEmbedding ? "embedded_storage" : "embedded", tokenEmbed, inputIds, 0);
        hidden = GGMLDTypePolicy.castTo(hidden, "embedded", dtype);

        // Gemma models scale embeddings by sqrt(hidden_size)
        double embeddingScale = Math.sqrt(hiddenSize);
        SDVariable embedAccum = GGMLDTypePolicy.castForAccumulation(hidden, "embed_scale_accum");
        hidden = GGMLDTypePolicy.castTo(
                embedAccum.mul("embed_scaled_accum", embeddingScale), "embed_scaled", dtype);

        // Track shared K/V outputs for shared-KV layers
        SDVariable sharedKey = null;
        SDVariable sharedValue = null;
        List<String> outputNames = new ArrayList<>();
        String archName = metadata.getArchitecture() != null
                ? metadata.getArchitecture().toLowerCase(Locale.ROOT) : "gemma";

        // Build transformer layers
        for (int layer = 0; layer < numLayers; layer++) {
            boolean isGlobalAttention = isGlobalAttentionLayer(config, archName, layer);
            boolean isSharedKvLayer = (layer >= sharedKvStartLayer && sharedKey != null);
            boolean isSharedKvSource = (layer == sharedKvSourceLayer);
            boolean hasPerLayerEmbedding = weights.containsKey("blk." + layer + ".ple.weight");

            // Apply per-layer embedding if present (Gemma 4)
            if (hasPerLayerEmbedding) {
                hidden = applyPerLayerEmbedding(sd, hidden, inputIds, layer, weights);
            }

            // Pre-attention RMS normalization
            SDVariable normed = buildRMSNorm(sd, hidden,
                    "model.layers." + layer + ".input_layernorm",
                    "blk." + layer + ".attn_norm", weights, config, dtype);

            // Attention
            SDVariable attnOut;
            SDVariable keyCache = keyCachePlaceholders.get(layer);
            SDVariable valueCache = valueCachePlaceholders.get(layer);
            if (isSharedKvLayer) {
                // Shared-KV layer: Q projected locally; K/V attended from the donor layer's
                // cache (same post-RoPE tensors the donor wrote), so decode stays correct as
                // the cache grows. RoPE for Q uses the shared position offset.
                attnOut = buildSharedKvAttention(sd, normed, sharedKey, sharedValue,
                        keyCache, valueCache, cachePosition, causalMask, positionOffset,
                        layer, config, weights, dtype, isGlobalAttention, slidingWindow,
                        localFreqBase, globalFreqBase, localFreqScale, globalFreqScale);
            } else {
                // Standard attention with per-layer Q/K/V
                SDVariable[] qkv = buildQKV(sd, normed, layer, config, weights, dtype, isGlobalAttention,
                        positionOffset, localFreqBase, globalFreqBase, localFreqScale, globalFreqScale);
                SDVariable q = qkv[0];
                SDVariable k = qkv[1];
                SDVariable v = qkv[2];

                // Capture K/V at the source layer for sharing (prefill path only)
                if (isSharedKvSource) {
                    sharedKey = k;
                    sharedValue = v;
                }

                // Per-layer head count: Gemma 3n layers vary (LLaMA pattern: qOutDim/headDim)
                int qOutDim = QuantizedLinear.logicalOutputDim(
                        weights, "blk." + layer + ".attn_q.weight",
                        weights.get("blk." + layer + ".attn_q.weight"));

                int actualNumHeads = headDim > 0 && qOutDim % headDim == 0
                        ? qOutDim / headDim : numHeads;
                attnOut = buildAttention(sd, q, k, v, keyCache, valueCache,
                        cachePosition, causalMask, layer, actualNumHeads, config,
                        isGlobalAttention, slidingWindow);
            }

            // Output projection
            INDArray oWeight = weights.get("blk." + layer + ".attn_output.weight");
            if (oWeight != null) {
                SDVariable wo = sd.var("model.layers." + layer + ".self_attn.o_proj.weight", oWeight);
                attnOut = QuantizedLinear.matMul(sd, "attn_proj_" + layer, attnOut, wo, weights, "blk." + layer + ".attn_output.weight", dtype);
            }

            // Gemma 2/3 post-attention RMS normalization before residual add
            if (weights.containsKey("blk." + layer + ".post_attention_norm.weight")) {
                attnOut = buildRMSNorm(sd, attnOut,
                        "model.layers." + layer + ".post_attention_norm",
                        "blk." + layer + ".post_attention_norm", weights, config, dtype);
            }

            // Register per-layer post-RoPE K/V as graph outputs for prefill extraction (inference only):
            // GenerationPipeline reads k_rope_<layer>/v_heads_<layer> to fill each layer's
            // past_key_values buffers. Shared layers emit the donor tensors under their own
            // layer names so their caches fill identically by name.
            if (!forTraining) {
                outputNames.add("k_rope_" + layer);
                outputNames.add("v_heads_" + layer);
            }

            // Post-attention residual
            SDVariable postAttn = hidden.add("post_attn_" + layer, attnOut);

            // Pre-FFN RMS normalization
            SDVariable ffnNormed = buildRMSNorm(sd, postAttn,
                    "model.layers." + layer + ".post_attention_layernorm",
                    "blk." + layer + ".ffn_norm", weights, config, dtype);

            // GeGLU FFN
            SDVariable ffnOut = buildSwiGLUFFN(sd, ffnNormed, layer, weights, dtype);

            // Gemma 2/3 post-FFN RMS normalization before residual add
            if (weights.containsKey("blk." + layer + ".post_ffw_norm.weight")) {
                ffnOut = buildRMSNorm(sd, ffnOut,
                        "model.layers." + layer + ".post_feedforward_layernorm",
                        "blk." + layer + ".post_ffw_norm", weights, config, dtype);
            }

            // Post-FFN residual
            hidden = postAttn.add("layer_out_" + layer, ffnOut);
        }

        // Final RMS normalization
        hidden = buildRMSNorm(sd, hidden, "model.norm", "output_norm", weights, config, dtype);

        // Output projection (LM head)
        String outputWeightKey = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        INDArray outputWeight = weights.get(outputWeightKey);
        SDVariable lmHead = sd.var("lm_head.weight", outputWeight);

        // Logits: [batch, seq_len, vocab_size] kept in FLOAT to avoid HALF saturation
        double finalSoftcap = getFinalLogitSoftcap(metadata);
        if (finalSoftcap > 0.0) {
            SDVariable rawLogits = QuantizedLinear.matMulFloatOutput(
                    sd, "logits_uncapped", hidden, lmHead, weights, outputWeightKey, dtype);
            sd.math.tanh(rawLogits.div(finalSoftcap)).mul("logits", finalSoftcap);
        } else {
            QuantizedLinear.matMulFloatOutput(sd, "logits", hidden, lmHead, weights, outputWeightKey, dtype);
        }
        outputNames.add("logits");

        sd.setOutputs(outputNames);
        return sd;
    }

    @Override
    public boolean supportsPagedDecodeGraph(GGMLMetadata metadata) {
        if (metadata == null) {
            return false;
        }
        ArchitectureConfig config = getConfig(metadata);
        // Gemma 1/2/3 full-attention AND Gemma 4 shared-KV layers support native paged decode.
        return config.getNumLayers() > 0 && config.getNumKVHeads() > 0;
    }

    @Override
    public SameDiff buildPagedDecodeGraph(GGMLMetadata metadata, Map<String, INDArray> weights,
                                          ConversionOptions options) {
        ArchitectureConfig config = getConfig(metadata);
        SameDiff sd = SameDiff.create();
        DataType dtype = options.getTargetDataType();
        int blockSize = Math.max(1, options.getPagedKvBlockSize());
        int numLayers = config.getNumLayers();
        int hiddenSize = config.getHiddenSize();
        int numHeads = config.getNumAttentionHeads();
        int numKvHeads = config.getNumKVHeads();
        int headDim = config.getHeadDimension();
        int sharedKvStartLayer = getSharedKvStartLayer(metadata, numLayers);
        int sharedKvSourceLayer = sharedKvStartLayer > 0 && sharedKvStartLayer < numLayers
                ? sharedKvStartLayer - 1
                : -1;

        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, 1);
        SDVariable ropeCos = sd.placeHolder("rope_cos", DataType.FLOAT, -1, 1, -1);
        SDVariable ropeSin = sd.placeHolder("rope_sin", DataType.FLOAT, -1, 1, -1);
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

        double embeddingScale = Math.sqrt(hiddenSize);
        SDVariable embedAccum = GGMLDTypePolicy.castForAccumulation(hidden, "embed_scale_accum");
        hidden = GGMLDTypePolicy.castTo(
                embedAccum.mul("embed_scaled_accum", embeddingScale), "embed_scaled", dtype);

        SDVariable donorKeyPool = null;
        SDVariable donorValPool = null;
        int donorKvHeads = numKvHeads;
        List<String> outputNames = new ArrayList<>();
        for (int layer = 0; layer < numLayers; layer++) {
            String prefix = "blk." + layer;
            boolean isSharedKvLayer = layer >= sharedKvStartLayer && donorKeyPool != null && donorValPool != null;

            if (weights.containsKey(prefix + ".ple.weight")) {
                hidden = applyPerLayerEmbedding(sd, hidden, inputIds, layer, weights);
            }

            SDVariable normed = buildRMSNorm(sd, hidden,
                    "model.layers." + layer + ".input_layernorm",
                    prefix + ".attn_norm", weights, config, dtype);

            INDArray qWeight = weights.get(prefix + ".attn_q.weight");
            INDArray oWeight = weights.get(prefix + ".attn_output.weight");
            if (qWeight == null || oWeight == null) {
                throw new IllegalStateException("Layer " + layer + " Gemma paged attention is missing Q/O weights");
            }
            int qOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_q.weight", qWeight);
            int layerHeads = headDim > 0 && qOutDim % headDim == 0 ? qOutDim / headDim : numHeads;

            String attnPrefix = "model.layers." + layer + ".self_attn.";
            SDVariable wq = sd.var(attnPrefix + "q_proj.weight", qWeight);
            SDVariable wo = sd.var(attnPrefix + "o_proj.weight", oWeight);
            SDVariable q = QuantizedLinear.matMul(sd, "q_" + layer, normed, wq, weights, prefix + ".attn_q.weight", dtype);
            if (options.isEnableRuntimeLoraHooks()) {
                q = LLaMAArchitecture.applyInGraphRuntimeLora(sd, normed, q, "lora_q", layer, hiddenSize, qOutDim, dtype);
            }

            SDVariable batchDim = sd.sizeAt(normed, 0);
            SDVariable seqDim = sd.sizeAt(normed, 1);
            SDVariable qShape = sd.stack("q_shape_" + layer, 0, batchDim, seqDim,
                    sd.constant(Nd4j.scalar((long) layerHeads)), sd.constant(Nd4j.scalar((long) headDim)));
            q = sd.reshape("q_heads_" + layer, q, qShape);

            INDArray qNormW = weights.get(prefix + ".attn_q_norm.weight");
            if (qNormW != null) {
                q = applyHeadNorm(sd, q, attnPrefix + "q_norm_" + layer, qNormW, config.getLayerNormEpsilon());
            }
            q = sd.identity("q_rope_" + layer, new FusedRoPE(sd, q, ropeCos, ropeSin, config.getRopeType()).outputVariable());

            SDVariable attnOut;
            if (isSharedKvLayer) {
                // Gemma 4 shared-KV layer: attend directly over the donor layer's updated paged KV pools.
                SDVariable qForAttn = GGMLDTypePolicy.castTo(q, "q_attn_cast_" + layer, donorKeyPool.dataType());
                attnOut = new PagedAttentionForward(
                        sd, qForAttn, donorKeyPool, donorValPool, pageTables, contextLens,
                        blockSize, layerHeads, donorKvHeads, headDim, 0.0).outputVariable();
            } else {
                SDVariable keyPool = sd.placeHolder("kv_pool_key." + layer, dtype, -1, blockSize, numKvHeads, headDim);
                SDVariable valPool = sd.placeHolder("kv_pool_value." + layer, dtype, -1, blockSize, numKvHeads, headDim);
                INDArray kWeight = weights.get(prefix + ".attn_k.weight");
                INDArray vWeight = weights.get(prefix + ".attn_v.weight");
                if (kWeight == null || vWeight == null) {
                    throw new IllegalStateException("Layer " + layer + " Gemma paged attention is missing K/V weights");
                }
                int kOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_k.weight", kWeight);
                int layerKvHeads = headDim > 0 && kOutDim % headDim == 0 ? kOutDim / headDim : numKvHeads;
                SDVariable wk = sd.var(attnPrefix + "k_proj.weight", kWeight);
                SDVariable wv = sd.var(attnPrefix + "v_proj.weight", vWeight);
                SDVariable k = QuantizedLinear.matMul(sd, "k_" + layer, normed, wk, weights, prefix + ".attn_k.weight", dtype);
                SDVariable v = QuantizedLinear.matMul(sd, "v_" + layer, normed, wv, weights, prefix + ".attn_v.weight", dtype);
                if (options.isEnableRuntimeLoraHooks()) {
                    int kvDim = layerKvHeads * headDim;
                    k = LLaMAArchitecture.applyInGraphRuntimeLora(sd, normed, k, "lora_k", layer, hiddenSize, kvDim, dtype);
                    v = LLaMAArchitecture.applyInGraphRuntimeLora(sd, normed, v, "lora_v", layer, hiddenSize, kvDim, dtype);
                }

                SDVariable kvShape = sd.stack("kv_shape_" + layer, 0, batchDim, seqDim,
                        sd.constant(Nd4j.scalar((long) layerKvHeads)), sd.constant(Nd4j.scalar((long) headDim)));
                k = sd.reshape("k_heads_" + layer, k, kvShape);
                v = sd.reshape("v_heads_" + layer, v, kvShape);

                INDArray kNormW = weights.get(prefix + ".attn_k_norm.weight");
                if (kNormW != null) {
                    k = applyHeadNorm(sd, k, attnPrefix + "k_norm_" + layer, kNormW, config.getLayerNormEpsilon());
                }
                k = sd.identity("k_rope_" + layer, new FusedRoPE(sd, k, ropeCos, ropeSin, config.getRopeType()).outputVariable());

                SDVariable kForPool = GGMLDTypePolicy.castTo(k, "k_pool_cast_" + layer, keyPool.dataType());
                SDVariable vForPool = GGMLDTypePolicy.castTo(v, "v_pool_cast_" + layer, valPool.dataType());
                SDVariable qForAttn = GGMLDTypePolicy.castTo(q, "q_attn_cast_" + layer, keyPool.dataType());

                SDVariable updatedKeyPool = new PagedKvAppend(
                        sd, keyPool, valPool, kForPool, vForPool, pageTables, preContextLens, blockSize).outputVariable();
                if (layer == sharedKvSourceLayer) {
                    donorKeyPool = updatedKeyPool;
                    donorValPool = valPool;
                    donorKvHeads = layerKvHeads;
                }
                attnOut = new PagedAttentionForward(
                        sd, qForAttn, updatedKeyPool, valPool, pageTables, contextLens,
                        blockSize, layerHeads, layerKvHeads, headDim, 0.0).outputVariable();
                outputNames.add("k_rope_" + layer);
                outputNames.add("v_heads_" + layer);
            }

            SDVariable outShape = sd.stack("attn_out_shape_" + layer, 0, batchDim, seqDim,
                    sd.constant(Nd4j.scalar((long) (layerHeads * headDim))));
            SDVariable attnFlat = sd.reshape("attn_flat_" + layer, attnOut, outShape);
            attnOut = QuantizedLinear.matMul(sd, "attn_proj_" + layer, attnFlat, wo, weights, prefix + ".attn_output.weight", dtype);
            if (options.isEnableRuntimeLoraHooks()) {
                int oOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_output.weight", oWeight);
                attnOut = LLaMAArchitecture.applyInGraphRuntimeLora(
                        sd, attnFlat, attnOut, "lora_o", layer, layerHeads * headDim, oOutDim, dtype);
            }

            if (weights.containsKey(prefix + ".post_attention_norm.weight")) {
                attnOut = buildRMSNorm(sd, attnOut,
                        "model.layers." + layer + ".post_attention_norm",
                        prefix + ".post_attention_norm", weights, config, dtype);
            }

            SDVariable postAttn = hidden.add("post_attn_" + layer, attnOut);
            SDVariable ffnNormed = buildRMSNorm(sd, postAttn,
                    "model.layers." + layer + ".post_attention_layernorm",
                    prefix + ".ffn_norm", weights, config, dtype);
            SDVariable ffnOut = buildSwiGLUFFN(sd, ffnNormed, layer, weights, dtype,
                    options.isEnableRuntimeLoraHooks(), hiddenSize);
            if (weights.containsKey(prefix + ".post_ffw_norm.weight")) {
                ffnOut = buildRMSNorm(sd, ffnOut,
                        "model.layers." + layer + ".post_feedforward_layernorm",
                        prefix + ".post_ffw_norm", weights, config, dtype);
            }
            hidden = postAttn.add("layer_out_" + layer, ffnOut);
        }

        hidden = buildRMSNorm(sd, hidden, "model.norm", "output_norm", weights, config, dtype);
        String outputWeightKey = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        INDArray outputWeight = weights.get(outputWeightKey);
        SDVariable lmHead = sd.var("lm_head.weight", outputWeight);
        double finalSoftcap = getFinalLogitSoftcap(metadata);
        if (finalSoftcap > 0.0) {
            SDVariable rawLogits = QuantizedLinear.matMulFloatOutput(
                    sd, "logits_uncapped", hidden, lmHead, weights, outputWeightKey, dtype);
            sd.math.tanh(rawLogits.div(finalSoftcap)).mul("logits", finalSoftcap);
        } else {
            QuantizedLinear.matMulFloatOutput(sd, "logits", hidden, lmHead, weights, outputWeightKey, dtype);
        }
        outputNames.add("logits");

        sd.setOutputs(outputNames);
        return sd;
    }

    // ========================================================================
    // Per-Layer Embedding
    // ========================================================================

    private SDVariable applyPerLayerEmbedding(SameDiff sd, SDVariable hidden, SDVariable tokenIds,
                                              int layerIdx, Map<String, INDArray> weights) {
        String prefix = "blk." + layerIdx;
        INDArray pleWeight = weights.get(prefix + ".ple.weight");
        if (pleWeight == null) {
            return hidden;
        }

        SDVariable pleVar = sd.var("model.layers." + layerIdx + ".ple.weight", pleWeight);
        return sd.nn().perLayerEmbedding(
                "ple_" + layerIdx, hidden, pleVar, tokenIds);
    }

    // ========================================================================
    // Q/K/V projections with Dual RoPE
    // ========================================================================

    private SDVariable[] buildQKV(SameDiff sd, SDVariable input, int layerIdx,
                                  ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
                                  boolean isGlobalAttention, SDVariable positionOffset,
                                  double localFreqBase, double globalFreqBase,
                                  double localFreqScale, double globalFreqScale) {
        String prefix = "blk." + layerIdx;
        int numHeads = config.getNumAttentionHeads();
        int numKvHeads = config.getNumKVHeads();
        int headDim = config.getHeadDimension();

        INDArray qWeight = weights.get(prefix + ".attn_q.weight");
        INDArray kWeight = weights.get(prefix + ".attn_k.weight");
        INDArray vWeight = weights.get(prefix + ".attn_v.weight");

        if (qWeight == null || kWeight == null || vWeight == null) {
            throw new IllegalStateException("Missing Q/K/V weights for layer " + layerIdx);
        }

        // Gemma 3n layers vary in attention-head count; derive per-layer Q/KV head
        // counts from the actual projection widths instead of the global config
        // (LLaMA pattern: actualNumHeads = qOutDim / headDim). Prevents reshape
        // product mismatches (DSP slots 577/582).
        int kOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_k.weight", kWeight);
        // Derive headDim from the K width first: this GGUF's metadata head dimension
        // can disagree with the actual projections (config said 512 while every layer's
        // q/k/v widths are exact multiples of 256). K/V widths must divide evenly into
        // numKvHeads * headDim, so K pins the true head dimension; Q then validates
        // against it and falls back to config only when inconsistent.
        if (headDim <= 0 || kOutDim % headDim != 0) {
            int derivedHeadDim = numKvHeads > 0 ? kOutDim / numKvHeads : 0;
            if (derivedHeadDim > 0) {
                headDim = derivedHeadDim;
            }
        }
        int qOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_q.weight", qWeight);
        if (headDim > 0 && qOutDim % headDim == 0 && qOutDim / headDim != numHeads) {
            numHeads = qOutDim / headDim;
        }
        if (headDim > 0 && kOutDim % headDim == 0 && kOutDim / headDim != numKvHeads) {
            numKvHeads = kOutDim / headDim;
        }

        String attnPrefix = "model.layers." + layerIdx + ".self_attn.";
        SDVariable wq = sd.var(attnPrefix + "q_proj.weight", qWeight);
        SDVariable wk = sd.var(attnPrefix + "k_proj.weight", kWeight);
        SDVariable wv = sd.var(attnPrefix + "v_proj.weight", vWeight);

        // Project: [batch, seq, hidden] -> [batch, seq, proj_dim]
        SDVariable q = QuantizedLinear.matMul(sd, "q_" + layerIdx, input, wq, weights, prefix + ".attn_q.weight", dtype);
        SDVariable k = QuantizedLinear.matMul(sd, "k_" + layerIdx, input, wk, weights, prefix + ".attn_k.weight", dtype);
        SDVariable v = QuantizedLinear.matMul(sd, "v_" + layerIdx, input, wv, weights, prefix + ".attn_v.weight", dtype);

        // Add biases if present
        INDArray qBias = weights.get(prefix + ".attn_q.bias");
        INDArray kBias = weights.get(prefix + ".attn_k.bias");
        INDArray vBias = weights.get(prefix + ".attn_v.bias");
        if (qBias != null) q = q.add(sd.var(attnPrefix + "q_proj.bias", qBias));
        if (kBias != null) k = k.add(sd.var(attnPrefix + "k_proj.bias", kBias));
        if (vBias != null) v = v.add(sd.var(attnPrefix + "v_proj.bias", vBias));

        SDVariable batchDim = sd.sizeAt(input, 0);
        SDVariable seqDim = sd.sizeAt(input, 1);

        // Reshape to multi-head format: [batch, seq, heads, head_dim]
        SDVariable qShapeVar = sd.stack("q_shape_" + layerIdx, 0,
                batchDim, seqDim,
                sd.constant(Nd4j.scalar((long) numHeads)),
                sd.constant(Nd4j.scalar((long) headDim)));
        SDVariable kvShapeVar = sd.stack("kv_shape_" + layerIdx, 0,
                batchDim, seqDim,
                sd.constant(Nd4j.scalar((long) numKvHeads)),
                sd.constant(Nd4j.scalar((long) headDim)));

        q = sd.reshape("q_heads_" + layerIdx, q, qShapeVar);
        k = sd.reshape("k_heads_" + layerIdx, k, kvShapeVar);
        v = sd.reshape("v_heads_" + layerIdx, v, kvShapeVar);

        // Gemma 3 per-head QK RMSNorm before RoPE
        INDArray qNormWeight = weights.get(prefix + ".attn_q_norm.weight");
        INDArray kNormWeight = weights.get(prefix + ".attn_k_norm.weight");
        if (qNormWeight != null) {
            q = applyHeadNorm(sd, q, attnPrefix + "q_norm_" + layerIdx,
                    qNormWeight, config.getLayerNormEpsilon());
        }
        if (kNormWeight != null) {
            k = applyHeadNorm(sd, k, attnPrefix + "k_norm_" + layerIdx,
                    kNormWeight, config.getLayerNormEpsilon());
        }

        // Gemma 1-3 use split-half RoPE (ggml NEOX, fusedRoPE ropeType=0) with per-layer
        // local vs global frequency base and scaling.
        double freqBase = isGlobalAttention ? globalFreqBase : localFreqBase;
        double freqScale = isGlobalAttention ? globalFreqScale : localFreqScale;
        q = sd.nn().fusedRoPE("q_rope_" + layerIdx, q, positionOffset,
                config.getRopeType(), freqBase, freqScale, config.getRopeDimensionCount());
        k = sd.nn().fusedRoPE("k_rope_" + layerIdx, k, positionOffset,
                config.getRopeType(), freqBase, freqScale, config.getRopeDimensionCount());

        return new SDVariable[]{q, k, v};
    }

    // ========================================================================
    // Attention
    // ========================================================================

    private SDVariable buildAttention(SameDiff sd, SDVariable q, SDVariable k, SDVariable v,
                                      SDVariable keyCache, SDVariable valueCache,
                                      SDVariable cachePosition, SDVariable causalMask,
                                      int layerIdx, int layerNumHeads, ArchitectureConfig config,
                                      boolean isGlobalAttention, int slidingWindow) {
        int numHeads = layerNumHeads;
        int headDim = config.getHeadDimension();

        // DualRoPE promotes HALF→FLOAT internally; V must match Q/K dtype
        if (v.dataType() != q.dataType()) {
            v = v.castTo("v_cast_" + layerIdx, q.dataType());
        }

        // Attention: pure causal self-attention when training (no KV cache), or in-graph KV cache
        // scatter + _causal_mask attention during inference.
        SDVariable attnOut;
        if (keyCache == null && valueCache == null && causalMask == null) {
            attnOut = sd.nn.dotProductAttentionV2(
                    "attn_out_" + layerIdx,
                    q, v, k, null, null,
                    null, null, null, null,
                    0.0, 0.0, true, true
            );
        } else {
            attnOut = sd.nn.dotProductAttentionV2(
                    "attn_out_" + layerIdx,
                    q, v, k, null, null,
                    keyCache, valueCache, cachePosition, causalMask,
                    0.0, 0.0, false, false
            );
        }

        // Reshape: [batch, seq, numHeads, headDim] -> [batch, seq, numHeads * headDim]
        SDVariable batchDim = sd.sizeAt(q, 0);
        SDVariable seqDim = sd.sizeAt(q, 1);
        int attnOutDim = numHeads * headDim;
        SDVariable outShapeVar = sd.stack("attn_out_shape_" + layerIdx, 0,
                batchDim, seqDim,
                sd.constant(Nd4j.scalar((long) attnOutDim)));
        return sd.reshape("attn_flat_" + layerIdx, attnOut, outShapeVar);
    }

    private SDVariable buildSharedKvAttention(SameDiff sd, SDVariable input,
                                              SDVariable sharedKey, SDVariable sharedValue,
                                              SDVariable keyCache, SDVariable valueCache,
                                              SDVariable cachePosition, SDVariable causalMask,
                                              SDVariable positionOffset,
                                              int layerIdx, ArchitectureConfig config,
                                              Map<String, INDArray> weights, DataType dtype,
                                              boolean isGlobalAttention, int slidingWindow,
                                              double localFreqBase, double globalFreqBase,
                                              double localFreqScale, double globalFreqScale) {
        String prefix = "blk." + layerIdx;
        int numHeads = config.getNumAttentionHeads();
        int numKvHeads = config.getNumKVHeads();
        int headDim = config.getHeadDimension();

        // Only Q projection for shared-KV layers
        INDArray qWeight = weights.get(prefix + ".attn_q.weight");
        if (qWeight == null) {
            throw new IllegalStateException("Missing Q weights for shared-KV layer " + layerIdx);
        }

        // Per-layer Q head count from the actual projection width (Gemma 3n layers vary).
        int qOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".attn_q.weight", qWeight);
        if (headDim > 0 && qOutDim % headDim == 0 && qOutDim / headDim != numHeads) {
            numHeads = qOutDim / headDim;
        }

        String attnPrefix = "model.layers." + layerIdx + ".self_attn.";
        SDVariable wq = sd.var(attnPrefix + "q_proj.weight", qWeight);

        SDVariable q = QuantizedLinear.matMul(sd, "q_" + layerIdx, input, wq, weights, prefix + ".attn_q.weight", dtype);

        // Reshape Q to multi-head
        SDVariable batchDim = sd.sizeAt(input, 0);
        SDVariable seqDim = sd.sizeAt(input, 1);
        SDVariable qShapeVar = sd.stack("q_shape_" + layerIdx, 0,
                batchDim, seqDim,
                sd.constant(Nd4j.scalar((long) numHeads)),
                sd.constant(Nd4j.scalar((long) headDim)));
        q = sd.reshape("q_heads_" + layerIdx, q, qShapeVar);

        INDArray qNormWeight = weights.get(prefix + ".attn_q_norm.weight");
        if (qNormWeight != null) {
            q = applyHeadNorm(sd, q, attnPrefix + "q_norm_" + layerIdx,
                    qNormWeight, config.getLayerNormEpsilon());
        }

        // Apply RoPE to Q only (K/V already have RoPE from source layer, cached at the donor's
        // absolute positions). Position offset keeps decode correct as positions advance.
        double freqBase = isGlobalAttention ? globalFreqBase : localFreqBase;
        double freqScale = isGlobalAttention ? globalFreqScale : localFreqScale;
        q = sd.nn().fusedRoPE("q_rope_" + layerIdx, q, positionOffset,
                config.getRopeType(), freqBase, freqScale, config.getRopeDimensionCount());

        // Attend over the donor layer's K/V (pure causal in training mode, cached during inference).
        SDVariable sharedV = sharedValue.dataType() == q.dataType()
                ? sharedValue : sharedValue.castTo("shared_v_cast_" + layerIdx, q.dataType());
        SDVariable sharedK = sharedKey.dataType() == q.dataType()
                ? sharedKey : sharedKey.castTo("shared_k_cast_" + layerIdx, q.dataType());
        SDVariable attnOut;
        if (keyCache == null && valueCache == null && causalMask == null) {
            attnOut = sd.nn.dotProductAttentionV2(
                    "shared_kv_attn_out_" + layerIdx,
                    q, sharedV, sharedK, null, null,
                    null, null, null, null,
                    0.0, 0.0, true, true
            );
        } else {
            attnOut = sd.nn.dotProductAttentionV2(
                    "shared_kv_attn_out_" + layerIdx,
                    q, sharedV, sharedK, null, null,
                    keyCache, valueCache, cachePosition, causalMask,
                    0.0, 0.0, false, false
            );
        }

        // Reshape: [batch, seq, numHeads, headDim] -> [batch, seq, numHeads * headDim]
        int attnOutDim = numHeads * headDim;
        SDVariable outShapeVar = sd.stack("attn_out_shape_" + layerIdx, 0,
                batchDim, seqDim,
                sd.constant(Nd4j.scalar((long) attnOutDim)));
        return sd.reshape("attn_flat_" + layerIdx, attnOut, outShapeVar);
    }

    // ========================================================================
    // RMS Normalization
    // ========================================================================

    private SDVariable buildRMSNorm(SameDiff sd, SDVariable input, String outputName,
                                    String weightKey, Map<String, INDArray> weights,
                                    ArchitectureConfig config, DataType dtype) {
        INDArray normWeight = weights.get(weightKey + ".weight");
        if (normWeight == null) {
            log.warn("Missing RMS norm weight: {}", weightKey);
            return input;
        }

        SDVariable gamma = sd.var(outputName + ".weight", normWeight);

        // Accumulate RMS reduction in FP32 to prevent HALF overflow (x^2 > 65504).
        // GGUF Gemma 1-3 norm weights already include the +1.0 offset baked in by convert_hf_to_gguf.
        SDVariable computeInput = GGMLDTypePolicy.castForAccumulation(input, outputName + "_accum");
        SDVariable squared = computeInput.mul(computeInput);
        SDVariable meanSquared = squared.mean(true, -1);
        SDVariable rms = sd.math.sqrt(meanSquared.add(config.getLayerNormEpsilon()));
        SDVariable normalized = computeInput.div(rms);
        SDVariable gammaAccum = GGMLDTypePolicy.castForAccumulation(gamma, outputName + "_gamma_accum");
        return GGMLDTypePolicy.castTo(normalized.mul(gammaAccum), outputName, input.dataType());
    }

    /**
     * Per-head RMS normalization for Gemma 3 QK norms.
     * Input shape: [batch, seq, numHeads, headDim].
     */
    private SDVariable applyHeadNorm(SameDiff sd, SDVariable input, String outputName,
                                     INDArray normWeight, float eps) {
        SDVariable gamma = sd.var(outputName + ".weight", normWeight);
        SDVariable computeInput = GGMLDTypePolicy.castForAccumulation(input, outputName + "_accum");
        SDVariable squared = computeInput.mul(computeInput);
        SDVariable meanSquared = squared.mean(true, -1);
        SDVariable rms = sd.math.sqrt(meanSquared.add(eps));
        SDVariable normalized = computeInput.div(rms);
        SDVariable gammaAccum = GGMLDTypePolicy.castForAccumulation(gamma, outputName + "_gamma_accum");
        return GGMLDTypePolicy.castTo(normalized.mul(gammaAccum), outputName, input.dataType());
    }

    // ========================================================================
    // GeGLU FFN
    // ========================================================================

    private SDVariable buildSwiGLUFFN(SameDiff sd, SDVariable input, int layerIdx,
                                      Map<String, INDArray> weights, DataType dtype) {
        return buildSwiGLUFFN(sd, input, layerIdx, weights, dtype, false, 0);
    }

    private SDVariable buildSwiGLUFFN(SameDiff sd, SDVariable input, int layerIdx,
                                      Map<String, INDArray> weights, DataType dtype,
                                      boolean enableRuntimeLoraHooks, int hiddenSize) {
        String prefix = "blk." + layerIdx;

        INDArray gateWeight = weights.get(prefix + ".ffn_gate.weight");
        INDArray upWeight = weights.get(prefix + ".ffn_up.weight");
        INDArray downWeight = weights.get(prefix + ".ffn_down.weight");

        if (gateWeight == null || upWeight == null || downWeight == null) {
            log.warn("Missing FFN weights for layer {}", layerIdx);
            return input;
        }

        String mlpPrefix = "model.layers." + layerIdx + ".mlp.";
        SDVariable wGate = sd.var(mlpPrefix + "gate_proj.weight", gateWeight);
        SDVariable wUp = sd.var(mlpPrefix + "up_proj.weight", upWeight);
        SDVariable wDown = sd.var(mlpPrefix + "down_proj.weight", downWeight);

        SDVariable gate = QuantizedLinear.matMul(sd, "gate_" + layerIdx, input, wGate, weights, prefix + ".ffn_gate.weight", dtype);
        SDVariable up = QuantizedLinear.matMul(sd, "up_" + layerIdx, input, wUp, weights, prefix + ".ffn_up.weight", dtype);
        if (enableRuntimeLoraHooks && hiddenSize > 0) {
            int gateOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".ffn_gate.weight", gateWeight);
            int upOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".ffn_up.weight", upWeight);
            gate = LLaMAArchitecture.applyInGraphRuntimeLora(sd, input, gate, "lora_gate", layerIdx, hiddenSize, gateOutDim, dtype);
            up = LLaMAArchitecture.applyInGraphRuntimeLora(sd, input, up, "lora_up", layerIdx, hiddenSize, upOutDim, dtype);
        }

        // Gemma 1-3 use GeGLU (tanh-approximate GELU = preciseGelu in libnd4j) accumulated in FP32
        SDVariable gateAccum = GGMLDTypePolicy.castForAccumulation(gate, "gate_gelu_accum_" + layerIdx);
        SDVariable upAccum = GGMLDTypePolicy.castForAccumulation(up, "up_gelu_accum_" + layerIdx);
        SDVariable activated = sd.nn().preciseGelu(gateAccum);
        SDVariable gelu = GGMLDTypePolicy.castTo(activated.mul(upAccum), "swiglu_" + layerIdx, dtype);

        SDVariable down = QuantizedLinear.matMul(sd, "down_" + layerIdx, gelu, wDown, weights, prefix + ".ffn_down.weight", dtype);
        if (enableRuntimeLoraHooks && hiddenSize > 0) {
            int gateOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".ffn_gate.weight", gateWeight);
            int downOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + ".ffn_down.weight", downWeight);
            down = LLaMAArchitecture.applyInGraphRuntimeLora(sd, gelu, down, "lora_down", layerIdx, gateOutDim, downOutDim, dtype);
        }
        return down;
    }

    // ========================================================================
    // Attention layer type detection
    // ========================================================================

    /**
     * Determine if a layer uses global (full-context) attention.
     * Gemma 3 uses a 5:1 local:global pattern (layers 5, 11, 17, 23, ... are global).
     * Gemma 2 alternates even=local, odd=global. Explicit layer types or
     * fullAttentionInterval in metadata take precedence.
     */
    private boolean isGlobalAttentionLayer(ArchitectureConfig config, String archName, int layerIdx) {
        // Check explicit layer types first
        if (config.getLayerTypes() != null && layerIdx < config.getLayerTypes().size()) {
            String layerType = config.getLayerTypes().get(layerIdx);
            return "global_attention".equals(layerType) || "full_attention".equals(layerType);
        }

        // Check full attention interval
        int interval = config.getFullAttentionInterval();
        if (interval > 0) {
            return ((layerIdx + 1) % interval == 0);
        }

        if ("gemma3".equals(archName)) {
            return ((layerIdx + 1) % 6 == 0);
        }

        // Default Gemma 2 pattern: odd layers are global
        return (layerIdx % 2) == 1;
    }

    // ========================================================================
    // Metadata extraction helpers
    // ========================================================================

    private int getSlidingWindowSize(GGMLMetadata metadata) {
        String arch = metadata.getArchitecture();
        if (arch != null) {
            Object val = metadata.getRawMetadata().get(arch + ".attention.sliding_window");
            if (val instanceof Number) return ((Number) val).intValue();
        }
        Object val = metadata.getRawMetadata().get("gemma.attention.sliding_window");
        if (val instanceof Number) return ((Number) val).intValue();
        val = metadata.getRawMetadata().get("attention.sliding_window");
        if (val instanceof Number) return ((Number) val).intValue();
        return DEFAULT_SLIDING_WINDOW;
    }

    private double getFinalLogitSoftcap(GGMLMetadata metadata) {
        String arch = metadata.getArchitecture();
        if (arch != null) {
            Object val = metadata.getRawMetadata().get(arch + ".final_logit_softcapping");
            if (val instanceof Number) return ((Number) val).doubleValue();
        }
        Object val = metadata.getRawMetadata().get("gemma.final_logit_softcapping");
        if (val instanceof Number) return ((Number) val).doubleValue();
        return 0.0;
    }

    /**
     * Get the layer index at which shared KV begins.
     * Layers from this index onward reuse K/V from the source layer.
     * Default: no shared KV (returns numLayers, meaning no layer qualifies).
     */
    private int getSharedKvStartLayer(GGMLMetadata metadata, int numLayers) {
        String arch = metadata.getArchitecture();
        if (arch != null) {
            Object sharedCount = metadata.getRawMetadata().get(arch + ".attention.shared_kv_layers");
            if (sharedCount instanceof Number) {
                int count = ((Number) sharedCount).intValue();
                if (count > 0 && count < numLayers) {
                    return numLayers - count;
                }
            }
        }
        Object sharedCount = metadata.getRawMetadata().get("gemma4.attention.shared_kv_layers");
        if (sharedCount instanceof Number) {
            int count = ((Number) sharedCount).intValue();
            if (count > 0 && count < numLayers) {
                return numLayers - count;
            }
        }
        Object val = metadata.getRawMetadata().get("gemma.shared_kv.start_layer");
        if (val instanceof Number) return ((Number) val).intValue();
        val = metadata.getRawMetadata().get("shared_kv.start_layer");
        if (val instanceof Number) return ((Number) val).intValue();
        return numLayers; // No shared KV by default
    }

    /**
     * Get the source layer whose K/V are shared with subsequent layers.
     * Default: the layer just before the shared KV start.
     */
    private int getSharedKvSourceLayer(GGMLMetadata metadata, int sharedKvStartLayer) {
        Object val = metadata.getRawMetadata().get("gemma.shared_kv.source_layer");
        if (val instanceof Number) return ((Number) val).intValue();
        val = metadata.getRawMetadata().get("shared_kv.source_layer");
        if (val instanceof Number) return ((Number) val).intValue();
        return Math.max(0, sharedKvStartLayer - 1);
    }

    private double getLocalFreqBase(GGMLMetadata metadata) {
        String arch = metadata.getArchitecture();
        if (arch != null) {
            Object val = metadata.getRawMetadata().get(arch + ".rope.freq_base_swa");
            if (val instanceof Number) return ((Number) val).doubleValue();
            val = metadata.getRawMetadata().get(arch + ".rope.local_freq_base");
            if (val instanceof Number) return ((Number) val).doubleValue();
        }
        Object val = metadata.getRawMetadata().get("gemma.rope.local_freq_base");
        if (val instanceof Number) return ((Number) val).doubleValue();
        // Gemma 3 declares the GLOBAL freq_base (1,000,000) in gemma3.rope.freq_base and
        // uses 10,000 for local sliding-window layers.
        if ("gemma3".equalsIgnoreCase(arch)) {
            return DEFAULT_LOCAL_FREQ_BASE;
        }
        return metadata.getRopeFreqBase() > 0 ? metadata.getRopeFreqBase() : DEFAULT_LOCAL_FREQ_BASE;
    }

    private double getGlobalFreqBase(GGMLMetadata metadata) {
        String arch = metadata.getArchitecture();
        if (arch != null) {
            Object val = metadata.getRawMetadata().get(arch + ".rope.global_freq_base");
            if (val instanceof Number) return ((Number) val).doubleValue();
        }
        Object val = metadata.getRawMetadata().get("gemma.rope.global_freq_base");
        if (val instanceof Number) return ((Number) val).doubleValue();
        if ("gemma3".equalsIgnoreCase(arch) && metadata.getRopeFreqBase() > 0) {
            return metadata.getRopeFreqBase();
        }
        return DEFAULT_GLOBAL_FREQ_BASE;
    }

    private double getLocalFreqScale(GGMLMetadata metadata) {
        Object val = metadata.getRawMetadata().get("gemma.rope.local_freq_scale");
        if (val instanceof Number) return ((Number) val).doubleValue();
        return 1.0;
    }

    private double getGlobalFreqScale(GGMLMetadata metadata) {
        Object val = metadata.getRawMetadata().get("gemma.rope.global_freq_scale");
        if (val instanceof Number) return ((Number) val).doubleValue();
        return 1.0;
    }

    // ========================================================================
    // Tensor name patterns
    // ========================================================================

    @Override
    public Map<String, String> getTensorNamePatterns() {
        Map<String, String> patterns = new HashMap<>();

        // Embeddings
        patterns.put("token_embd.weight", "model.embed_tokens.weight");
        patterns.put("output.weight", "lm_head.weight");
        patterns.put("output_norm.weight", "model.norm.weight");

        // Per-layer embedding (Gemma 4)
        patterns.put("blk.{layer}.ple.weight", "model.layers.{layer}.ple.weight");

        // Attention layers
        patterns.put("blk.{layer}.attn_q.weight", "model.layers.{layer}.self_attn.q_proj.weight");
        patterns.put("blk.{layer}.attn_k.weight", "model.layers.{layer}.self_attn.k_proj.weight");
        patterns.put("blk.{layer}.attn_v.weight", "model.layers.{layer}.self_attn.v_proj.weight");
        patterns.put("blk.{layer}.attn_output.weight", "model.layers.{layer}.self_attn.o_proj.weight");

        // Attention biases (optional)
        patterns.put("blk.{layer}.attn_q.bias", "model.layers.{layer}.self_attn.q_proj.bias");
        patterns.put("blk.{layer}.attn_k.bias", "model.layers.{layer}.self_attn.k_proj.bias");
        patterns.put("blk.{layer}.attn_v.bias", "model.layers.{layer}.self_attn.v_proj.bias");

        // Layer norms
        patterns.put("blk.{layer}.attn_norm.weight", "model.layers.{layer}.input_layernorm.weight");
        patterns.put("blk.{layer}.ffn_norm.weight", "model.layers.{layer}.post_attention_layernorm.weight");

        // FFN (SwiGLU)
        patterns.put("blk.{layer}.ffn_gate.weight", "model.layers.{layer}.mlp.gate_proj.weight");
        patterns.put("blk.{layer}.ffn_up.weight", "model.layers.{layer}.mlp.up_proj.weight");
        patterns.put("blk.{layer}.ffn_down.weight", "model.layers.{layer}.mlp.down_proj.weight");

        return patterns;
    }

    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        if ("gemma4".equalsIgnoreCase(metadata.getArchitecture())) {
            return new Gemma4Architecture().getConfig(metadata);
        }
        int headDim = metadata.getAttentionKeyLength();
        return ArchitectureConfig.builder()
                .numLayers(metadata.getNumLayers())
                .hiddenSize(metadata.getHiddenSize())
                .intermediateSize(metadata.getIntermediateSize())
                .numAttentionHeads(metadata.getNumAttentionHeads())
                .numKVHeads(metadata.getNumKVHeads())
                .vocabSize(metadata.getVocabSize())
                .contextLength(metadata.getContextLength())
                .layerNormEpsilon(metadata.getLayerNormEpsilon())
                .ropeFreqBase(metadata.getRopeFreqBase())
                .ropeDimensionCount(metadata.getRopeDimensionCount())
                .headDim(headDim)
                .layerTypes(metadata.getLayerTypes())
                .fullAttentionInterval(metadata.getFullAttentionInterval())
                .ropeType(metadata.getRopeType())
                .useRmsNorm(true)
                .useSwiGLU(true)
                .useRotaryEmbeddings(true)
                .decoderOnly(true)
                .build();
    }
}
