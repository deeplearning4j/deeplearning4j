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
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Architecture handler for LFM-3 (Liquid Foundation Model 3, {@code LiquidAI/LFM3-1.7B}, arXiv:2612.00514).
 *
 * <p>Matches HuggingFace {@code modeling_lfm3.py} and llama.cpp {@code src/models/lfm3.cpp}:</p>
 * <ul>
 *   <li><b>3-way hybrid layer pattern</b>: interleaves gated short convolutions ({@code conv},
 *       default {@code conv_L_cache = 7}), sliding-window GQA ({@code sliding_attention},
 *       default {@code sliding_window = 256}, {@code rope_theta = 10000}), and full-attention GQA
 *       ({@code full_attention}, {@code rope_theta = 1000000}, {@code partial_rotary_factor = 0.5}
 *       in zero-tail layout / GGUF {@code rope_freqs.weight}).</li>
 *   <li><b>Per-head QK RMSNorm</b> before RoPE on every attention layer.</li>
 *   <li><b>Per-head sigmoid attention output gate</b>: {@code sigmoid(attn_gate(normed))} shaped
 *       {@code [B, S, numHeads, 1]} multiplied onto {@code attn_out} before {@code attn_output}.</li>
 *   <li><b>Optional sandwich RMSNorms</b>: {@code post_attention_norm} and {@code post_ffw_norm}
 *       applied to operator and FFN outputs before residual addition when present.</li>
 *   <li><b>SwiGLU FFN</b>, {@code output_norm.weight}, and tied or untied LM head.</li>
 * </ul>
 *
 * <p>Every 2-D linear projection routes through {@link QuantizedLinear} so dense FP32/FP16/BF16,
 * GGUF runtime-quantized INT4/INT8/Q4_K/Q8_0, FP8, NVFP4, and MLX affine checkpoints work through
 * the same graph builder.</p>
 */
@Slf4j
public class LFM3Architecture implements ModelArchitecture {

    public static final String RAW_KEY_SLIDING_WINDOW = "lfm3.attention.sliding_window";
    public static final String RAW_KEY_SLIDING_WINDOW_PATTERN = "lfm3.attention.sliding_window_pattern";
    public static final String RAW_KEY_ROPE_FREQ_BASE_SWA = "lfm3.rope.freq_base_swa";
    public static final String RAW_KEY_FULL_PARTIAL_ROTARY = "lfm3.rope.full_partial_rotary_factor";
    public static final String RAW_KEY_SWA_PARTIAL_ROTARY = "lfm3.rope.swa_partial_rotary_factor";
    public static final String RAW_KEY_SHORTCONV_L_CACHE = "lfm3.shortconv.l_cache";

    private static final double DEFAULT_FULL_ROPE_THETA = 1_000_000.0;
    private static final double DEFAULT_SWA_ROPE_THETA = 10_000.0;
    private static final double DEFAULT_FULL_PARTIAL_ROTARY = 0.5;
    private static final double DEFAULT_SWA_PARTIAL_ROTARY = 1.0;
    private static final int DEFAULT_SLIDING_WINDOW = 256;
    private static final float DEFAULT_NORM_EPS = 1e-5f;

    private static final Set<String> SUPPORTED_VARIANTS = Set.of("lfm3");

    @Override
    public String getName() {
        return "lfm3";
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
        return "lfm3.gguf.path";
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
        Layout layout = new Layout(metadata, null);
        List<String> types = new ArrayList<>(layout.numLayers);
        List<Integer> kvHeads = new ArrayList<>(layout.numLayers);
        for (int i = 0; i < layout.numLayers; i++) {
            types.add(layout.layerType(i));
            kvHeads.add(layout.isConv[i] ? 0 : layout.kvHeads[i]);
        }
        return ArchitectureConfig.builder()
                .numLayers(layout.numLayers)
                .hiddenSize(layout.hiddenSize)
                .intermediateSize(layout.intermediateSize)
                .numAttentionHeads(layout.numHeads)
                .numKVHeads(layout.defaultKvHeads)
                .kvHeadsPerLayer(kvHeads)
                .headDim(layout.headDim)
                .ropeDimensionCount(layout.headDim)
                .vocabSize(metadata.getVocabSize())
                .contextLength(metadata.getContextLength())
                .layerNormEpsilon((float) layout.normEps)
                .ropeFreqBase((float) layout.fullRopeTheta)
                .ropeType(FusedRoPE.ROPE_TYPE_STANDARD)
                .layerTypes(types)
                .useRmsNorm(true)
                .useSwiGLU(true)
                .useRotaryEmbeddings(true)
                .decoderOnly(true)
                .build();
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        Layout layout = new Layout(metadata, weights);
        DataType dtype = options.getTargetDataType();
        if (dtype != DataType.FLOAT && dtype != DataType.HALF && dtype != DataType.BFLOAT16) {
            throw new IllegalArgumentException("LFM-3 requires FLOAT, HALF, or BFLOAT16 activations, got " + dtype);
        }

        SameDiff sd = SameDiff.create();
        log.info("Building LFM-3 graph: {} layers, hidden={}, heads={}, kvHeads={}, headDim={}, swa={}, dtype={}",
                layout.numLayers, layout.hiddenSize, layout.numHeads, layout.defaultKvHeads,
                layout.headDim, layout.slidingWindow, dtype);

        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable positionOffset = sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable actualSequenceLength = sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("_causal_mask", DataType.FLOAT, -1, -1, -1, -1);

        Map<Integer, SDVariable> keyCaches = new HashMap<>();
        Map<Integer, SDVariable> valueCaches = new HashMap<>();
        Map<Integer, SDVariable> convStates = new HashMap<>();

        for (int layer = 0; layer < layout.numLayers; layer++) {
            if (layout.isConv[layer]) {
                convStates.put(layer, sd.placeHolder("past_conv_state." + layer, dtype, -1, -1, -1));
            } else {
                int layerKvHeads = layout.kvHeads[layer];
                keyCaches.put(layer, sd.placeHolder("past_key_values." + layer + ".key",
                        dtype, -1, -1, layerKvHeads, layout.headDim));
                valueCaches.put(layer, sd.placeHolder("past_key_values." + layer + ".value",
                        dtype, -1, -1, layerKvHeads, layout.headDim));
            }
        }

        SDVariable tokenEmbed = weight(sd, weights, "token_embd.weight");
        boolean compactEmbedding = tokenEmbed.dataType() != dtype;
        SDVariable hidden = sd.gather(compactEmbedding ? "embedded_storage" : "embedded", tokenEmbed, inputIds, 0);
        hidden = GGMLDTypePolicy.castTo(hidden, "embedded", dtype);

        SDVariable positions = null;
        SDVariable[] fullTrig = null;
        SDVariable[] swaTrig = null;

        List<String> outputNames = new ArrayList<>();
        for (int layer = 0; layer < layout.numLayers; layer++) {
            String prefix = "blk." + layer + ".";
            SDVariable normed = rmsNorm(sd, "operator_norm_" + layer, hidden,
                    weight(sd, weights, prefix + "attn_norm.weight"), layout.normEps);

            SDVariable blockOut;
            if (layout.isConv[layer]) {
                blockOut = buildShortConv(sd, normed, layer, weights, dtype,
                        convStates.get(layer), actualSequenceLength);
                outputNames.add("conv_state_out_" + layer);
            } else {
                boolean isSliding = layout.isSliding[layer];
                SDVariable[] trig;
                if (isSliding) {
                    if (swaTrig == null && layout.swaPartialRotary < 1.0) {
                        if (positions == null) {
                            positions = buildPositions(sd, inputIds, positionOffset);
                        }
                        swaTrig = buildRotaryTrig(sd, positions, layout.headDim,
                                layout.swaRopeTheta, layout.swaPartialRotary, null, "swa");
                    }
                    trig = swaTrig;
                } else {
                    if (fullTrig == null) {
                        if (positions == null) {
                            positions = buildPositions(sd, inputIds, positionOffset);
                        }
                        SDVariable ropeFreqs = weights.containsKey("rope_freqs.weight")
                                ? weight(sd, weights, "rope_freqs.weight")
                                : null;
                        fullTrig = buildRotaryTrig(sd, positions, layout.headDim,
                                layout.fullRopeTheta, layout.fullPartialRotary, ropeFreqs, "full");
                    }
                    trig = fullTrig;
                }
                blockOut = buildAttention(sd, inputIds, normed, layer, layout, weights, dtype,
                        positionOffset, cachePosition, causalMask,
                        keyCaches.get(layer), valueCaches.get(layer), isSliding, trig);
            }

            boolean hasPostAttn = weights.containsKey(prefix + "post_attention_norm.weight");
            boolean hasPostFfn = weights.containsKey(prefix + "post_ffw_norm.weight");
            if (hasPostAttn != hasPostFfn) {
                throw new IllegalArgumentException(
                        "LFM-3 layer " + layer + " requires both post_attention_norm and post_ffw_norm or neither");
            }
            if (hasPostAttn) {
                blockOut = rmsNorm(sd, "post_operator_norm_" + layer, blockOut,
                        weight(sd, weights, prefix + "post_attention_norm.weight"), layout.normEps);
            }

            SDVariable postBlock = hidden.add("post_block_" + layer, blockOut);

            SDVariable ffnNormed = rmsNorm(sd, "ffn_norm_" + layer, postBlock,
                    weight(sd, weights, prefix + "ffn_norm.weight"), layout.normEps);
            SDVariable ffnOut = buildSwiGLUFFN(sd, ffnNormed, layer, weights, dtype);
            if (hasPostFfn) {
                ffnOut = rmsNorm(sd, "post_ffn_norm_" + layer, ffnOut,
                        weight(sd, weights, prefix + "post_ffw_norm.weight"), layout.normEps);
            }
            hidden = postBlock.add("layer_out_" + layer, ffnOut);
        }

        // LFM-3 uses standard output_norm.weight (fallback to token_embd_norm.weight if present)
        String finalNormKey = weights.containsKey("output_norm.weight")
                ? "output_norm.weight"
                : "token_embd_norm.weight";
        hidden = rmsNorm(sd, "final_norm", hidden, weight(sd, weights, finalNormKey), layout.normEps);

        String lmHeadKey = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        SDVariable lmHead = weight(sd, weights, lmHeadKey);
        if (!options.isLastPositionLogitsOnly()) {
            QuantizedLinear.matMulFloatOutput(sd, "lm_logits", hidden, lmHead, weights, lmHeadKey, dtype);
            outputNames.add("lm_logits");
        }

        SDVariable batchSize = dim(sd, inputIds, 0);
        SDVariable hiddenDim = sd.sizeAt(hidden, 2);
        SDVariable one = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
        SDVariable actualLast = actualSequenceLength.sub(one);
        SDVariable beginVec = sd.stack("lm_last_begin", 0, zero, actualLast, zero);
        SDVariable sizeVec = sd.stack("lm_last_size", 0, batchSize, one, hiddenDim);
        SDVariable hiddenLast = sd.slice("hidden_last", hidden, beginVec, sizeVec);
        QuantizedLinear.matMulFloatOutput(sd, "lm_logits_last", hiddenLast, lmHead, weights, lmHeadKey, dtype);
        outputNames.add("lm_logits_last");

        sd.setOutputs(outputNames);
        return sd;
    }

    private SDVariable buildAttention(SameDiff sd, SDVariable inputIds, SDVariable normed, int layer,
                                      Layout layout, Map<String, INDArray> weights, DataType dtype,
                                      SDVariable positionOffset, SDVariable cachePosition,
                                      SDVariable causalMask, SDVariable keyCache, SDVariable valueCache,
                                      boolean isSliding, SDVariable[] trig) {
        String prefix = "blk." + layer + ".";
        int headDim = layout.headDim;
        int numKvHeads = layout.kvHeads[layer];
        int qOutDim = QuantizedLinear.logicalOutputDim(weights, prefix + "attn_q.weight",
                required(weights, prefix + "attn_q.weight"));
        int numHeads = qOutDim / headDim;

        SDVariable qProj = linear(sd, weights, "q_" + layer, normed, prefix + "attn_q.weight", dtype);
        SDVariable kProj = linear(sd, weights, "k_" + layer, normed, prefix + "attn_k.weight", dtype);
        SDVariable vProj = linear(sd, weights, "v_" + layer, normed, prefix + "attn_v.weight", dtype);

        SDVariable q = sd.reshape("q_heads_" + layer, qProj, shape(sd, inputIds, numHeads, headDim));
        SDVariable k = sd.reshape("k_heads_" + layer, kProj, shape(sd, inputIds, numKvHeads, headDim));
        SDVariable v = sd.reshape("v_heads_" + layer, vProj, shape(sd, inputIds, numKvHeads, headDim));

        SDVariable qNormW = weight(sd, weights, prefix + "attn_q_norm.weight");
        SDVariable kNormW = weight(sd, weights, prefix + "attn_k_norm.weight");

        if (isSliding && trig == null) {
            SDVariable[] qkRope = sd.nn().fusedQkNormRope(
                    new String[]{"q_rope_" + layer, "k_rope_" + layer},
                    q, k, cast(qNormW, DataType.FLOAT), cast(kNormW, DataType.FLOAT),
                    positionOffset, FusedRoPE.ROPE_TYPE_STANDARD, 0, headDim,
                    layout.normEps, layout.swaRopeTheta, 1.0);
            q = qkRope[0];
            k = qkRope[1];
        } else {
            q = rmsNorm(sd, "q_norm_" + layer, q, qNormW, layout.normEps);
            k = rmsNorm(sd, "k_norm_" + layer, k, kNormW, layout.normEps);
            q = rope(sd, "q_rope_" + layer, q, trig);
            k = rope(sd, "k_rope_" + layer, k, trig);
        }

        v = GGMLDTypePolicy.castTo(v, "v_cast_" + layer, q.dataType());

        int windowSize = (isSliding && layout.slidingWindow > 0) ? layout.slidingWindow : 0;
        // LFM-3 uses standard 1 / sqrt(head_dim) scaling (scaleFactor = 0.0 -> auto 1/sqrt(d))
        SDVariable attnOut = sd.nn().dotProductAttentionV2(
                "attn_out_" + layer, q, v, k, null, null,
                keyCache, valueCache, cachePosition, causalMask,
                0.0, 0.0, false, false, 0, windowSize);

        // Per-head sigmoid output gate: sigmoid(gate_proj(normed)).unsqueeze(-1) * attn_out
        if (weights.containsKey(prefix + "attn_gate.weight")) {
            SDVariable gateLogits = linear(sd, weights, "attn_gate_proj_" + layer, normed,
                    prefix + "attn_gate.weight", dtype);
            SDVariable gate = sd.nn().sigmoid("attn_gate_" + layer, cast(gateLogits, DataType.FLOAT));
            gate = GGMLDTypePolicy.castTo(gate, "attn_gate_cast_" + layer, attnOut.dataType());
            gate = sd.reshape("attn_gate_heads_" + layer, gate, shape(sd, inputIds, numHeads, 1));
            attnOut = attnOut.mul("attn_gated_" + layer, gate);
        }

        SDVariable attnFlat = sd.reshape("attn_flat_" + layer, attnOut, shape(sd, inputIds, numHeads * headDim));
        return linear(sd, weights, "attn_proj_" + layer, attnFlat, prefix + "attn_output.weight", dtype);
    }

    private SDVariable buildShortConv(SameDiff sd, SDVariable input, int layer,
                                      Map<String, INDArray> weights, DataType dtype,
                                      SDVariable convStateIn, SDVariable actualSequenceLength) {
        String prefix = "blk." + layer + ".";
        SDVariable projected = linear(sd, weights, "conv_in_proj_" + layer, input,
                prefix + "shortconv.in_proj.weight", dtype);
        if (weights.containsKey(prefix + "shortconv.in_proj.bias")) {
            projected = projected.add("conv_in_proj_bias_" + layer,
                    cast(weight(sd, weights, prefix + "shortconv.in_proj.bias"), projected.dataType()));
        }

        SDVariable[] bCx = sd.split(new String[]{
                "conv_split_b_" + layer, "conv_split_c_" + layer, "conv_split_x_" + layer
        }, projected, 3, -1);
        SDVariable bx = bCx[0].mul("conv_input_gate_" + layer, bCx[2]);

        SDVariable wConv = weight(sd, weights, prefix + "shortconv.conv.weight");
        SDVariable bConv = weights.containsKey(prefix + "shortconv.conv.bias")
                ? cast(weight(sd, weights, prefix + "shortconv.conv.bias"), bx.dataType())
                : null;
        SDVariable[] convResult = sd.nn().causalConv1d(
                new String[]{"conv_path_" + layer, "conv_state_out_" + layer},
                bx, wConv, bConv, convStateIn, actualSequenceLength, 0, 0);

        SDVariable y = bCx[1].mul("conv_output_gate_" + layer, convResult[0]);
        y = linear(sd, weights, "conv_out_proj_" + layer, y, prefix + "shortconv.out_proj.weight", dtype);
        if (weights.containsKey(prefix + "shortconv.out_proj.bias")) {
            y = y.add("conv_out_proj_bias_" + layer,
                    cast(weight(sd, weights, prefix + "shortconv.out_proj.bias"), y.dataType()));
        }
        return y;
    }

    private SDVariable buildSwiGLUFFN(SameDiff sd, SDVariable input, int layer,
                                      Map<String, INDArray> weights, DataType dtype) {
        String prefix = "blk." + layer + ".";
        SDVariable gate = linear(sd, weights, "gate_" + layer, input, prefix + "ffn_gate.weight", dtype);
        SDVariable up = linear(sd, weights, "up_" + layer, input, prefix + "ffn_up.weight", dtype);
        SDVariable silu = sd.nn().swish(gate);
        SDVariable gated = silu.mul("swiglu_" + layer, up);
        return linear(sd, weights, "down_" + layer, gated, prefix + "ffn_down.weight", dtype);
    }

    private static SDVariable buildPositions(SameDiff sd, SDVariable inputIds, SDVariable positionOffset) {
        return sd.range(sd.constant(0L), dim(sd, inputIds, 1), sd.constant(1L), DataType.INT64)
                .add(positionOffset).castTo(DataType.FLOAT).reshape(-1, 1);
    }

    private static SDVariable[] buildRotaryTrig(SameDiff sd, SDVariable positions, int headDim,
                                                double theta, double partialRotaryFactor,
                                                SDVariable ropeFreqsWeight, String tag) {
        int halfDim = headDim / 2;
        float[] frequencies = new float[halfDim];
        if (ropeFreqsWeight != null) {
            for (int i = 0; i < halfDim; i++) {
                frequencies[i] = (float) Math.pow(theta, -2.0 * i / headDim);
            }
        } else {
            int ropeAngles = ((int) Math.floor(partialRotaryFactor * headDim)) / 2;
            for (int i = 0; i < halfDim; i++) {
                frequencies[i] = i < ropeAngles ? (float) Math.pow(theta, -2.0 * i / headDim) : 0.0f;
            }
        }
        SDVariable inv = sd.constant("lfm3_rope_inv_freq_" + tag, Nd4j.createFromArray(frequencies));
        if (ropeFreqsWeight != null) {
            inv = inv.div(cast(ropeFreqsWeight, DataType.FLOAT));
        }
        SDVariable angle = positions.mul(inv.reshape(1, halfDim));
        return new SDVariable[]{
                sd.math().cos("lfm3_rope_cos_" + tag, angle),
                sd.math().sin("lfm3_rope_sin_" + tag, angle)
        };
    }

    private static SDVariable rope(SameDiff sd, String name, SDVariable x, SDVariable[] trig) {
        SDVariable rotated = new FusedRoPE(sd, x, trig[0], trig[1], FusedRoPE.ROPE_TYPE_STANDARD).outputVariable();
        return sd.updateVariableNameAndReference(rotated, name);
    }

    private static SDVariable rmsNorm(SameDiff sd, String name, SDVariable x, SDVariable gamma, double epsilon) {
        SDVariable g = gamma == null ? null : cast(gamma, DataType.FLOAT);
        SDVariable normalized = new RmsNorm(sd, x, g, epsilon).outputVariable();
        return sd.updateVariableNameAndReference(normalized, name);
    }

    private static SDVariable linear(SameDiff sd, Map<String, INDArray> weights, String name,
                                     SDVariable x, String key, DataType dtype) {
        SDVariable out = QuantizedLinear.matMulDirect(sd, name + "_mm", x,
                weight(sd, weights, key), weights, key, dtype);
        if (out.dataType() != dtype) {
            out = cast(out, dtype);
        }
        return sd.updateVariableNameAndReference(out, name);
    }

    private static SDVariable weight(SameDiff sd, Map<String, INDArray> weights, String key) {
        SDVariable existing = sd.getVariable(key);
        return existing != null ? existing : sd.var(key, required(weights, key));
    }

    private static INDArray required(Map<String, INDArray> weights, String key) {
        INDArray arr = weights.get(key);
        if (arr == null) {
            throw new IllegalArgumentException("Missing required LFM-3 weight: " + key);
        }
        return arr;
    }

    private static SDVariable dim(SameDiff sd, SDVariable ids, int axis) {
        String name = "__shape_" + ids.name() + "_d" + axis;
        return sd.hasVariable(name) ? sd.getVariable(name) : sd.sizeAt(name, ids, axis);
    }

    private static SDVariable shape(SameDiff sd, SDVariable ids, int... tail) {
        StringBuilder key = new StringBuilder("__shape_").append(ids.name());
        for (int t : tail) {
            key.append('_').append(t);
        }
        String name = key.toString();
        if (sd.hasVariable(name)) {
            return sd.getVariable(name);
        }
        SDVariable[] dims = new SDVariable[2 + tail.length];
        dims[0] = dim(sd, ids, 0);
        dims[1] = dim(sd, ids, 1);
        for (int i = 0; i < tail.length; i++) {
            dims[i + 2] = sd.constant((long) tail[i]);
        }
        return sd.stack(name, 0, dims);
    }

    private static SDVariable cast(SDVariable x, DataType dtype) {
        return x.dataType() == dtype ? x : x.castTo(dtype);
    }

    @Override
    public Map<String, String> getTensorNamePatterns() {
        Map<String, String> patterns = new LinkedHashMap<>();
        patterns.put("token_embd.weight", "model.embed_tokens.weight");
        patterns.put("output_norm.weight", "model.embedding_norm.weight");
        patterns.put("output.weight", "lm_head.weight");
        patterns.put("rope_freqs.weight", "model.rotary_emb.full_attention_inv_freq");
        patterns.put("blk.{layer}.attn_norm.weight", "model.layers.{layer}.operator_norm.weight");
        patterns.put("blk.{layer}.post_attention_norm.weight", "model.layers.{layer}.post_operator_norm.weight");
        patterns.put("blk.{layer}.ffn_norm.weight", "model.layers.{layer}.ffn_norm.weight");
        patterns.put("blk.{layer}.post_ffw_norm.weight", "model.layers.{layer}.post_ffn_norm.weight");
        patterns.put("blk.{layer}.attn_q.weight", "model.layers.{layer}.self_attn.q_proj.weight");
        patterns.put("blk.{layer}.attn_k.weight", "model.layers.{layer}.self_attn.k_proj.weight");
        patterns.put("blk.{layer}.attn_v.weight", "model.layers.{layer}.self_attn.v_proj.weight");
        patterns.put("blk.{layer}.attn_output.weight", "model.layers.{layer}.self_attn.o_proj.weight");
        patterns.put("blk.{layer}.attn_gate.weight", "model.layers.{layer}.self_attn.gate_proj.weight");
        patterns.put("blk.{layer}.attn_q_norm.weight", "model.layers.{layer}.self_attn.q_norm.weight");
        patterns.put("blk.{layer}.attn_k_norm.weight", "model.layers.{layer}.self_attn.k_norm.weight");
        patterns.put("blk.{layer}.shortconv.in_proj.weight", "model.layers.{layer}.conv.in_proj.weight");
        patterns.put("blk.{layer}.shortconv.out_proj.weight", "model.layers.{layer}.conv.out_proj.weight");
        patterns.put("blk.{layer}.shortconv.conv.weight", "model.layers.{layer}.conv.conv.weight");
        patterns.put("blk.{layer}.ffn_gate.weight", "model.layers.{layer}.feed_forward.w1.weight");
        patterns.put("blk.{layer}.ffn_up.weight", "model.layers.{layer}.feed_forward.w3.weight");
        patterns.put("blk.{layer}.ffn_down.weight", "model.layers.{layer}.feed_forward.w2.weight");
        return patterns;
    }

    private static final class Layout {
        final int numLayers;
        final int hiddenSize;
        final int intermediateSize;
        final int numHeads;
        final int defaultKvHeads;
        final int headDim;
        final int slidingWindow;
        final double normEps;
        final double fullRopeTheta;
        final double swaRopeTheta;
        final double fullPartialRotary;
        final double swaPartialRotary;
        final boolean[] isConv;
        final boolean[] isSliding;
        final int[] kvHeads;

        Layout(GGMLMetadata metadata, Map<String, INDArray> weights) {
            if (metadata == null) {
                throw new IllegalArgumentException("LFM-3 requires non-null metadata");
            }
            Map<String, Object> raw = metadata.getRawMetadata() != null
                    ? metadata.getRawMetadata()
                    : Map.of();
            this.numLayers = metadata.getNumLayers();
            this.hiddenSize = metadata.getHiddenSize();
            this.intermediateSize = metadata.getIntermediateSize();
            this.numHeads = metadata.getNumAttentionHeads();
            if (numLayers <= 0 || hiddenSize <= 0 || numHeads <= 0) {
                throw new IllegalArgumentException(
                        "Invalid LFM-3 dimensions: layers=" + numLayers + ", hidden=" + hiddenSize + ", heads=" + numHeads);
            }
            this.defaultKvHeads = metadata.getNumKVHeads() > 0 ? metadata.getNumKVHeads() : numHeads;
            int explicitHeadDim = metadata.getAttentionKeyLength();
            this.headDim = explicitHeadDim > 0 ? explicitHeadDim : (hiddenSize / numHeads);
            if (headDim <= 0 || (headDim & 1) != 0) {
                throw new IllegalArgumentException("Invalid LFM-3 headDim: " + headDim);
            }

            float eps = metadata.getLayerNormEpsilon();
            this.normEps = eps > 0 ? eps : DEFAULT_NORM_EPS;

            double fullTheta = metadata.getRopeFreqBase() > 0 ? metadata.getRopeFreqBase() : DEFAULT_FULL_ROPE_THETA;
            Object rawFullTheta = raw.get("lfm3.rope.freq_base");
            if (rawFullTheta instanceof Number) {
                fullTheta = ((Number) rawFullTheta).doubleValue();
            }
            this.fullRopeTheta = fullTheta;

            Object rawSwaTheta = raw.get(RAW_KEY_ROPE_FREQ_BASE_SWA);
            this.swaRopeTheta = rawSwaTheta instanceof Number
                    ? ((Number) rawSwaTheta).doubleValue()
                    : DEFAULT_SWA_ROPE_THETA;

            Object rawFullPartial = raw.get(RAW_KEY_FULL_PARTIAL_ROTARY);
            this.fullPartialRotary = rawFullPartial instanceof Number
                    ? ((Number) rawFullPartial).doubleValue()
                    : DEFAULT_FULL_PARTIAL_ROTARY;

            Object rawSwaPartial = raw.get(RAW_KEY_SWA_PARTIAL_ROTARY);
            this.swaPartialRotary = rawSwaPartial instanceof Number
                    ? ((Number) rawSwaPartial).doubleValue()
                    : DEFAULT_SWA_PARTIAL_ROTARY;

            Object rawWindow = raw.get(RAW_KEY_SLIDING_WINDOW);
            this.slidingWindow = rawWindow instanceof Number
                    ? ((Number) rawWindow).intValue()
                    : DEFAULT_SLIDING_WINDOW;

            this.isConv = new boolean[numLayers];
            this.isSliding = new boolean[numLayers];
            this.kvHeads = new int[numLayers];

            List<String> layerTypes = metadata.getLayerTypes();
            List<Integer> kvPerLayer = metadata.getKvHeadsPerLayer();
            boolean[] swaPattern = readBooleanArray(raw.get(RAW_KEY_SLIDING_WINDOW_PATTERN), numLayers);

            for (int i = 0; i < numLayers; i++) {
                boolean convLayer;
                boolean slidingLayer = false;

                if (layerTypes != null && i < layerTypes.size() && layerTypes.get(i) != null) {
                    String t = layerTypes.get(i).toLowerCase(Locale.ROOT);
                    if (t.contains("conv")) {
                        convLayer = true;
                    } else {
                        convLayer = false;
                        slidingLayer = t.contains("sliding") || t.contains("swa") || t.contains("local");
                    }
                } else if (weights != null && weights.containsKey("blk." + i + ".shortconv.in_proj.weight")) {
                    convLayer = true;
                } else if (weights != null && weights.containsKey("blk." + i + ".attn_q.weight")) {
                    convLayer = false;
                } else if (kvPerLayer != null && i < kvPerLayer.size()) {
                    convLayer = kvPerLayer.get(i) == null || kvPerLayer.get(i) <= 0;
                } else {
                    // Default LFM-3 schedule: full_attention at i % 4 == 2, sliding at i % 4 == 0 && i > 0, else conv
                    convLayer = !(i % 4 == 2 || (i % 4 == 0 && i > 0));
                }

                if (!convLayer && !slidingLayer) {
                    if (swaPattern != null) {
                        slidingLayer = swaPattern[i];
                    } else if (layerTypes == null || i >= layerTypes.size()) {
                        slidingLayer = (i % 4 == 0 && i > 0);
                    }
                }

                this.isConv[i] = convLayer;
                this.isSliding[i] = !convLayer && slidingLayer;

                int layerKv = defaultKvHeads;
                if (convLayer) {
                    layerKv = 0;
                } else if (kvPerLayer != null && i < kvPerLayer.size()
                        && kvPerLayer.get(i) != null && kvPerLayer.get(i) > 0) {
                    layerKv = kvPerLayer.get(i);
                }
                this.kvHeads[i] = layerKv;
            }
        }

        String layerType(int i) {
            if (isConv[i]) {
                return "conv";
            }
            return isSliding[i] ? "sliding_attention" : "full_attention";
        }

        private static boolean[] readBooleanArray(Object raw, int expectedLen) {
            if (raw == null) {
                return null;
            }
            if (raw instanceof boolean[]) {
                boolean[] arr = (boolean[]) raw;
                if (arr.length != expectedLen) {
                    throw new IllegalArgumentException(
                            "lfm3.attention.sliding_window_pattern length " + arr.length + " != " + expectedLen);
                }
                return arr;
            }
            if (raw instanceof List) {
                List<?> list = (List<?>) raw;
                if (list.size() != expectedLen) {
                    throw new IllegalArgumentException(
                            "lfm3.attention.sliding_window_pattern length " + list.size() + " != " + expectedLen);
                }
                boolean[] out = new boolean[expectedLen];
                for (int i = 0; i < expectedLen; i++) {
                    Object entry = list.get(i);
                    if (entry instanceof Boolean) {
                        out[i] = (Boolean) entry;
                    } else if (entry instanceof Number) {
                        out[i] = ((Number) entry).intValue() != 0;
                    } else {
                        throw new IllegalArgumentException("Invalid boolean pattern entry at " + i + ": " + entry);
                    }
                }
                return out;
            }
            return null;
        }
    }
}
