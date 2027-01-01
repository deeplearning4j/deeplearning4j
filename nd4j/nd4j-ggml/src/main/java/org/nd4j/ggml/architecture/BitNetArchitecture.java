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
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Architecture handler for BitNet b1.58 models (1bitLLM BitNet 3B and Microsoft BitNet b1.58 2B4T).
 *
 * <p>Matches {@code llama.cpp} {@code src/models/bitnet.cpp} (including PR #36177):
 * <ul>
 *   <li>Pre-attention RMSNorm ({@code blk.{l}.attn_norm.weight})</li>
 *   <li>GQA/MHA projections with RoPE and in-graph KV cache ({@code dotProductAttentionV2})</li>
 *   <li>Sub-layer attention RMSNorm ({@code blk.{l}.attn_sub_norm.weight}) before {@code attn_output}</li>
 *   <li>Pre-FFN RMSNorm ({@code blk.{l}.ffn_norm.weight})</li>
 *   <li>Parallel gated FFN driven by {@code bitnet.hidden_activation}:
 *       {@code relu2} ({@code relu(gate)^2 * up}, Microsoft BitNet b1.58 2B4T) or
 *       {@code silu} ({@code silu(gate) * up}, 1bitLLM default when key is absent)</li>
 *   <li>Sub-layer FFN RMSNorm ({@code blk.{l}.ffn_sub_norm.weight}) before {@code ffn_down}</li>
 *   <li>Final RMSNorm ({@code output_norm.weight}) and tied ({@code token_embd.weight}) or separate
 *       ({@code output.weight}) LM head</li>
 * </ul>
 *
 * <p>All 2-D linear projections route through {@link QuantizedLinear} so ternary {@code TQ1_0}/{@code TQ2_0}
 * and packed {@code INT4}/{@code INT8} GGUF weights execute directly via {@code ggml_qmatmul}.</p>
 */
@Slf4j
public class BitNetArchitecture implements ModelArchitecture {

    public static final String RAW_KEY_HIDDEN_ACTIVATION = "bitnet.hidden_activation";

    private static final Set<String> SUPPORTED_VARIANTS = Set.of(
            "bitnet", "bitnet-b1.58", "bitnet_b1_58", "bitnet25"
    );

    @Override
    public String getName() {
        return "bitnet";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return SUPPORTED_VARIANTS;
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "chatml";
    }

    @Override
    public String getModelSystemProperty() {
        return "bitnet.gguf.path";
    }

    @Override
    public boolean canHandle(GGMLMetadata metadata) {
        if (metadata == null || metadata.getArchitecture() == null) {
            return false;
        }
        return SUPPORTED_VARIANTS.contains(metadata.getArchitecture().toLowerCase(Locale.ROOT));
    }

    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        ArchitectureConfig base = ModelArchitecture.super.getConfig(metadata);
        int headDim = base.getHeadDimension();
        int ropeDim = base.getRopeDimensionCount() > 0 ? base.getRopeDimensionCount() : headDim;
        float eps = base.getLayerNormEpsilon() > 0.0f ? base.getLayerNormEpsilon() : 1e-5f;
        float ropeTheta = base.getRopeFreqBase() > 0.0f ? base.getRopeFreqBase() : 10000.0f;
        String activation = resolveHiddenActivation(metadata);
        return ArchitectureConfig.builder()
                .architectureName(metadata.getArchitecture() != null ? metadata.getArchitecture() : "bitnet")
                .numLayers(base.getNumLayers())
                .numMtpLayers(base.getNumMtpLayers())
                .mtpSpec(base.getMtpSpec())
                .hiddenSize(base.getHiddenSize())
                .intermediateSize(base.getIntermediateSize())
                .numAttentionHeads(base.getNumAttentionHeads())
                .numKVHeads(base.getNumKVHeads())
                .vocabSize(base.getVocabSize())
                .contextLength(base.getContextLength())
                .layerNormEpsilon(eps)
                .ropeFreqBase(ropeTheta)
                .ropeDimensionCount(ropeDim)
                .headDim(headDim)
                .ropeType(base.getRopeType())
                .useRmsNorm(true)
                .useSwiGLU("silu".equals(activation) || "swish".equals(activation) || "swiglu".equals(activation))
                .useRotaryEmbeddings(true)
                .decoderOnly(true)
                .build();
    }

    /**
     * Resolve FFN activation from GGUF metadata ({@code bitnet.hidden_activation} / {@code <arch>.hidden_activation}).
     * Defaults to {@code "silu"} (1bitLLM) when absent, and supports {@code "relu2"} (Microsoft BitNet b1.58 2B4T).
     */
    public static String resolveHiddenActivation(GGMLMetadata metadata) {
        if (metadata == null) {
            return "silu";
        }
        String raw = metadata.getArchString("hidden_activation");
        if ((raw == null || raw.isBlank()) && metadata.getRawMetadata() != null) {
            Object v = metadata.getRawMetadata().get(RAW_KEY_HIDDEN_ACTIVATION);
            if (v == null) {
                v = metadata.getRawMetadata().get("hidden_activation");
            }
            if (v != null) {
                raw = v.toString();
            }
        }
        if (raw == null || raw.isBlank()) {
            return "silu";
        }
        return raw.trim().toLowerCase(Locale.ROOT);
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        ArchitectureConfig config = getConfig(metadata);
        DataType dtype = resolveActivationDtype(options);
        String hiddenAct = resolveHiddenActivation(metadata);

        int numLayers = config.getNumLayers();
        int hiddenSize = config.getHiddenSize();
        int numHeads = config.getNumAttentionHeads();
        int numKvHeads = config.getNumKVHeads();
        int headDim = config.getHeadDimension();
        int ropeDim = config.getRopeDimensionCount() > 0 ? config.getRopeDimensionCount() : headDim;
        int qDim = numHeads * headDim;
        double eps = config.getLayerNormEpsilon();

        required(weights, "token_embd.weight");
        required(weights, "output_norm.weight");

        log.info("Building BitNet graph: layers={}, hidden={}, heads={}, kvHeads={}, headDim={}, act={}, dtype={}",
                numLayers, hiddenSize, numHeads, numKvHeads, headDim, hiddenAct, dtype);

        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable positionOffset = sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable actualSequenceLength = sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("_causal_mask", DataType.FLOAT, -1, -1, -1, -1);

        SDVariable tokenEmbed = weight(sd, weights, "token_embd.weight");
        SDVariable hidden = cast(sd.gather("embedded", tokenEmbed, inputIds, 0), dtype);

        List<String> outputs = new ArrayList<>(numLayers * 2 + 2);

        for (int l = 0; l < numLayers; l++) {
            String p = "blk." + l + ".";
            SDVariable inpSA = hidden;

            // Pre-attention RMSNorm
            SDVariable attnNormed = rmsNorm(sd, "attn_norm_" + l, inpSA,
                    weight(sd, weights, p + "attn_norm.weight"), eps);

            // Q, K, V projections via QuantizedLinear
            SDVariable qProj = linearWithOptionalBias(sd, weights, "q_proj_" + l, attnNormed,
                    p + "attn_q.weight", p + "attn_q.bias", dtype);
            SDVariable kProj = linearWithOptionalBias(sd, weights, "k_proj_" + l, attnNormed,
                    p + "attn_k.weight", p + "attn_k.bias", dtype);
            SDVariable vProj = linearWithOptionalBias(sd, weights, "v_proj_" + l, attnNormed,
                    p + "attn_v.weight", p + "attn_v.bias", dtype);

            SDVariable q = sd.reshape("q_heads_" + l, qProj, shape4d(sd, inputIds, numHeads, headDim));
            SDVariable k = sd.reshape("k_heads_" + l, kProj, shape4d(sd, inputIds, numKvHeads, headDim));
            SDVariable v = sd.reshape("v_heads_" + l, vProj, shape4d(sd, inputIds, numKvHeads, headDim));

            // Apply RoPE to Q and K
            q = sd.nn().fusedRoPE("q_rope_" + l, q, positionOffset,
                    config.getRopeType(), config.getRopeFreqBase(), 1.0, ropeDim);
            k = sd.nn().fusedRoPE("k_rope_" + l, k, positionOffset,
                    config.getRopeType(), config.getRopeFreqBase(), 1.0, ropeDim);
            v = GGMLDTypePolicy.castTo(v, "v_cast_" + l, q.dataType());

            // In-graph KV cache attention (scaleFactor = 0.0 -> auto 1 / sqrt(headDim))
            SDVariable kc = sd.placeHolder("past_key_values." + l + ".key", q.dataType(), -1, -1, numKvHeads, headDim);
            SDVariable vc = sd.placeHolder("past_key_values." + l + ".value", q.dataType(), -1, -1, numKvHeads, headDim);
            SDVariable attn = sd.nn().dotProductAttentionV2(
                    "attn_out_" + l, q, v, k, null, null, kc, vc, cachePosition,
                    causalMask, 0.0, 0.0, false, false, 0, 0);

            SDVariable attnFlat = cast(sd.reshape("attn_flat_" + l, attn, shape3d(sd, inputIds, qDim)), dtype);

            // BitNet attention sub-layer RMSNorm before output projection
            SDVariable attnSub = rmsNorm(sd, "attn_sub_norm_" + l, attnFlat,
                    weight(sd, weights, p + "attn_sub_norm.weight"), eps);
            SDVariable attnOut = linearWithOptionalBias(sd, weights, "attn_proj_" + l, attnSub,
                    p + "attn_output.weight", p + "attn_output.bias", dtype);

            SDVariable ffnInp = inpSA.add("ffn_inp_" + l, attnOut);

            // Pre-FFN RMSNorm
            SDVariable ffnNormed = rmsNorm(sd, "ffn_norm_" + l, ffnInp,
                    weight(sd, weights, p + "ffn_norm.weight"), eps);

            // Parallel gated FFN (gate * up with hidden_activation)
            SDVariable gate = linear(sd, weights, "ffn_gate_" + l, ffnNormed, p + "ffn_gate.weight", dtype);
            SDVariable up = linear(sd, weights, "ffn_up_" + l, ffnNormed, p + "ffn_up.weight", dtype);
            SDVariable ffnAct = applyGatedActivation(sd, "ffn_act_" + l, gate, up, hiddenAct);

            // BitNet FFN sub-layer RMSNorm before down projection
            SDVariable ffnSub = rmsNorm(sd, "ffn_sub_norm_" + l, ffnAct,
                    weight(sd, weights, p + "ffn_sub_norm.weight"), eps);
            SDVariable ffnOut = linear(sd, weights, "ffn_down_" + l, ffnSub, p + "ffn_down.weight", dtype);

            hidden = ffnInp.add("layer_out_" + l, ffnOut);

            outputs.add(k.name());
            outputs.add(v.name());
        }

        // Final RMSNorm
        hidden = rmsNorm(sd, "final_norm", hidden, weight(sd, weights, "output_norm.weight"), eps);

        // Tied or separate LM head (BitNet b1.58 2B4T ties token_embd.weight)
        String headKey = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        SDVariable lmHead = weight(sd, weights, headKey);

        boolean lastOnly = options != null && options.isLastPositionLogitsOnly();
        if (!lastOnly) {
            QuantizedLinear.matMulFloatOutput(sd, "logits", hidden, lmHead, weights, headKey, dtype);
            outputs.add("logits");
        }

        // Fast last-position prefill logits (slice normalized hidden BEFORE vocabulary projection)
        SDVariable one = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
        SDVariable begin = sd.stack("lm_last_begin", 0, zero, actualSequenceLength.sub(one), zero);
        SDVariable size = sd.stack("lm_last_size", 0, sd.sizeAt(hidden, 0), one, sd.sizeAt(hidden, 2));
        SDVariable hiddenLast = sd.slice("hidden_last", hidden, begin, size);
        QuantizedLinear.matMulFloatOutput(sd, "lm_logits_last", hiddenLast, lmHead, weights, headKey, dtype);
        outputs.add("lm_logits_last");

        sd.setOutputs(outputs);
        return sd;
    }

    @Override
    public Map<String, String> getTensorNamePatterns() {
        Map<String, String> patterns = new LinkedHashMap<>();
        patterns.put("token_embd.weight", "model.embed_tokens.weight");
        patterns.put("output_norm.weight", "model.norm.weight");
        patterns.put("output.weight", "lm_head.weight");
        patterns.put("blk.{layer}.attn_norm.weight", "model.layers.{layer}.input_layernorm.weight");
        patterns.put("blk.{layer}.attn_sub_norm.weight", "model.layers.{layer}.self_attn.attn_sub_norm.weight");
        patterns.put("blk.{layer}.attn_q.weight", "model.layers.{layer}.self_attn.q_proj.weight");
        patterns.put("blk.{layer}.attn_k.weight", "model.layers.{layer}.self_attn.k_proj.weight");
        patterns.put("blk.{layer}.attn_v.weight", "model.layers.{layer}.self_attn.v_proj.weight");
        patterns.put("blk.{layer}.attn_output.weight", "model.layers.{layer}.self_attn.o_proj.weight");
        patterns.put("blk.{layer}.ffn_norm.weight", "model.layers.{layer}.post_attention_layernorm.weight");
        patterns.put("blk.{layer}.ffn_sub_norm.weight", "model.layers.{layer}.mlp.ffn_sub_norm.weight");
        patterns.put("blk.{layer}.ffn_gate.weight", "model.layers.{layer}.mlp.gate_proj.weight");
        patterns.put("blk.{layer}.ffn_up.weight", "model.layers.{layer}.mlp.up_proj.weight");
        patterns.put("blk.{layer}.ffn_down.weight", "model.layers.{layer}.mlp.down_proj.weight");
        return patterns;
    }

    private static SDVariable applyGatedActivation(SameDiff sd, String name, SDVariable gate, SDVariable up,
                                                   String hiddenAct) {
        switch (hiddenAct) {
            case "relu2": {
                SDVariable r = sd.nn().relu(name + "_relu", gate, 0.0);
                SDVariable sqr = r.mul(name + "_sqr", r);
                return sqr.mul(name, up);
            }
            case "relu":
            case "reglu": {
                SDVariable r = sd.nn().relu(name + "_relu", gate, 0.0);
                return r.mul(name, up);
            }
            case "gelu":
            case "geglu": {
                SDVariable g = sd.nn().gelu(name + "_gelu", gate);
                return g.mul(name, up);
            }
            case "silu":
            case "swish":
            case "swiglu":
                return sd.nn().swishMul(name, gate, up);
            default:
                throw new IllegalArgumentException("Unsupported bitnet.hidden_activation: '" + hiddenAct + "'");
        }
    }

    private static DataType resolveActivationDtype(ConversionOptions options) {
        DataType dtype = options != null && options.getTargetDataType() != null
                ? options.getTargetDataType() : DataType.FLOAT;
        if (dtype != DataType.FLOAT && dtype != DataType.HALF && dtype != DataType.BFLOAT16) {
            throw new IllegalArgumentException(
                    "BitNet requires FLOAT, HALF, or BFLOAT16 activations, got " + dtype);
        }
        return dtype;
    }

    private static void required(Map<String, INDArray> weights, String key) {
        if (!weights.containsKey(key)) {
            throw new IllegalStateException("BitNet GGUF missing required tensor: " + key);
        }
    }

    private static SDVariable weight(SameDiff sd, Map<String, INDArray> weights, String key) {
        if (sd.hasVariable(key)) {
            return sd.getVariable(key);
        }
        INDArray arr = weights.get(key);
        if (arr == null) {
            throw new IllegalStateException("BitNet GGUF missing required tensor: " + key);
        }
        return sd.var(key, arr);
    }

    private static SDVariable linear(SameDiff sd, Map<String, INDArray> weights, String name,
                                     SDVariable input, String weightKey, DataType dtype) {
        return QuantizedLinear.matMul(sd, name, input, weight(sd, weights, weightKey), weights, weightKey, dtype);
    }

    private static SDVariable linearWithOptionalBias(SameDiff sd, Map<String, INDArray> weights, String name,
                                                     SDVariable input, String weightKey, String biasKey,
                                                     DataType dtype) {
        SDVariable out = linear(sd, weights, name, input, weightKey, dtype);
        if (weights.containsKey(biasKey)) {
            SDVariable bias = cast(weight(sd, weights, biasKey), out.dataType());
            return out.add(name + "_bias", bias);
        }
        return out;
    }

    private static SDVariable rmsNorm(SameDiff sd, String name, SDVariable input, SDVariable gain, double eps) {
        SDVariable gainCast = gain.dataType() == input.dataType() ? gain : cast(gain, input.dataType());
        SDVariable out = new RmsNorm(sd, input, gainCast, eps).outputVariable();
        return sd.updateVariableNameAndReference(out, name);
    }

    private static SDVariable cast(SDVariable v, DataType target) {
        return v.dataType() == target ? v : v.castTo(target);
    }

    private static SDVariable shape4d(SameDiff sd, SDVariable ids, int heads, int headDim) {
        return sd.stack(0,
                sd.sizeAt(ids, 0),
                sd.sizeAt(ids, 1),
                sd.constant(Nd4j.scalar(DataType.INT64, (long) heads)),
                sd.constant(Nd4j.scalar(DataType.INT64, (long) headDim)));
    }

    private static SDVariable shape3d(SameDiff sd, SDVariable ids, int width) {
        return sd.stack(0,
                sd.sizeAt(ids, 0),
                sd.sizeAt(ids, 1),
                sd.constant(Nd4j.scalar(DataType.INT64, (long) width)));
    }
}
