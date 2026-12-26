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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Architecture handler for Ouro (ByteDance Seed Looped / Universal Transformer LM,
 * {@code ByteDance/Ouro-1.4B}, {@code ByteDance/Ouro-2.6B}, arXiv:2510.25741).
 *
 * <p>Matches HuggingFace {@code modeling_ouro.py} and the llama.cpp Ouro port:</p>
 * <ul>
 *   <li><b>Recurrent depth (shared-weight looping)</b>: the physical {@code num_phys} decoder stack
 *       executes {@code num_loops} ({@code total_ut_steps}, default 4 in HF) times per forward pass.
 *       Physical weight {@link SDVariable}s are reused across every loop pass with zero duplication,
 *       while each {@code (loop, phys)} pair owns an independent virtual KV cache slot
 *       {@code past_key_values.(loop * num_phys + phys).{key,value}}.</li>
 *   <li><b>Sandwich RMSNorms</b>: every block applies pre-attention norm ({@code attn_norm}),
 *       post-attention norm ({@code post_attention_norm} / HF {@code input_layernorm_2}) before the
 *       first residual add, pre-FFN norm ({@code ffn_norm} / HF {@code post_attention_layernorm}),
 *       and post-FFN norm ({@code post_ffw_norm} / HF {@code post_attention_layernorm_2}) before
 *       the second residual add.</li>
 *   <li><b>Between-loop norm</b>: applies {@code output_norm.weight} at the end of every loop
 *       iteration (unless {@code ouro.skip_loop_final_norm = true}) and after the final loop.</li>
 *   <li><b>Optional early-exit gate readout</b>: when {@code ouro.use_weighted_exit = true} and
 *       {@code early_exit_gate.weight} is present, combines loop hidden states via the cumulative
 *       geometric exit PDF; at the default {@code early_exit_threshold = 1.0} it emits the final
 *       loop's hidden state directly.</li>
 * </ul>
 */
@Slf4j
public class OuroArchitecture implements ModelArchitecture {

    public static final String RAW_KEY_NUM_LOOPS = "ouro.num_loops";
    public static final String RAW_KEY_SKIP_LOOP_FINAL_NORM = "ouro.skip_loop_final_norm";
    public static final String RAW_KEY_ROPE_TYPE = "ouro.rope.type";
    public static final String RAW_KEY_SLIDING_WINDOW = "ouro.attention.sliding_window";
    public static final String RAW_KEY_USE_WEIGHTED_EXIT = "ouro.use_weighted_exit";

    private static final float DEFAULT_NORM_EPS = 1e-6f;
    private static final double DEFAULT_ROPE_THETA = 1_000_000.0;
    private static final Set<String> SUPPORTED_VARIANTS = Set.of("ouro");

    @Override
    public String getName() {
        return "ouro";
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
        return "ouro.gguf.path";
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
        Layout layout = new Layout(metadata);
        List<String> expandedTypes = new ArrayList<>(layout.totalSlots);
        for (int loop = 0; loop < layout.numLoops; loop++) {
            for (int phys = 0; phys < layout.numPhysLayers; phys++) {
                expandedTypes.add(layout.isSliding[phys] ? "sliding_attention" : "full_attention");
            }
        }
        return ArchitectureConfig.builder()
                .numLayers(layout.totalSlots)
                .hiddenSize(layout.hiddenSize)
                .intermediateSize(layout.intermediateSize)
                .numAttentionHeads(layout.numHeads)
                .numKVHeads(layout.numKvHeads)
                .headDim(layout.headDim)
                .ropeDimensionCount(layout.headDim)
                .vocabSize(metadata.getVocabSize())
                .contextLength(metadata.getContextLength())
                .layerNormEpsilon((float) layout.normEps)
                .ropeFreqBase((float) layout.ropeTheta)
                .ropeType(layout.ropeType)
                .layerTypes(expandedTypes)
                .useRmsNorm(true)
                .useSwiGLU(true)
                .useRotaryEmbeddings(true)
                .decoderOnly(true)
                .build();
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        Layout layout = new Layout(metadata);
        DataType dtype = options.getTargetDataType();
        if (dtype != DataType.FLOAT && dtype != DataType.HALF && dtype != DataType.BFLOAT16) {
            throw new IllegalArgumentException("Ouro requires FLOAT, HALF, or BFLOAT16 activations, got " + dtype);
        }

        SameDiff sd = SameDiff.create();
        log.info("Building Ouro graph: physLayers={}, numLoops={}, virtualSlots={}, hidden={}, heads={}, kvHeads={}, headDim={}, ropeType={}, dtype={}",
                layout.numPhysLayers, layout.numLoops, layout.totalSlots,
                layout.hiddenSize, layout.numHeads, layout.numKvHeads, layout.headDim,
                layout.ropeType, dtype);

        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable positionOffset = sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable actualSequenceLength = sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("_causal_mask", DataType.FLOAT, -1, -1, -1, -1);

        SDVariable[] keyCaches = new SDVariable[layout.totalSlots];
        SDVariable[] valueCaches = new SDVariable[layout.totalSlots];
        for (int slot = 0; slot < layout.totalSlots; slot++) {
            keyCaches[slot] = sd.placeHolder("past_key_values." + slot + ".key",
                    dtype, -1, -1, layout.numKvHeads, layout.headDim);
            valueCaches[slot] = sd.placeHolder("past_key_values." + slot + ".value",
                    dtype, -1, -1, layout.numKvHeads, layout.headDim);
        }

        SDVariable tokenEmbed = weight(sd, weights, "token_embd.weight");
        boolean compactEmbedding = tokenEmbed.dataType() != dtype;
        SDVariable hidden = sd.gather(compactEmbedding ? "embedded_storage" : "embedded", tokenEmbed, inputIds, 0);
        hidden = GGMLDTypePolicy.castTo(hidden, "embedded", dtype);

        SDVariable outputNormW = weight(sd, weights, "output_norm.weight");
        boolean weightedExit = layout.useWeightedExit && weights.containsKey("early_exit_gate.weight");
        List<SDVariable> loopHiddenStates = weightedExit ? new ArrayList<>(layout.numLoops) : null;
        List<SDVariable> loopGateLogits = weightedExit ? new ArrayList<>(layout.numLoops) : null;

        for (int loop = 0; loop < layout.numLoops; loop++) {
            for (int phys = 0; phys < layout.numPhysLayers; phys++) {
                int slot = loop * layout.numPhysLayers + phys;
                hidden = buildBlock(sd, inputIds, hidden, phys, slot, layout, weights, dtype,
                        positionOffset, cachePosition, causalMask, keyCaches[slot], valueCaches[slot]);
            }
            if (loop < layout.numLoops - 1) {
                if (!layout.skipLoopFinalNorm) {
                    hidden = rmsNorm(sd, "loop_norm_" + loop, hidden, outputNormW, layout.normEps);
                }
            } else {
                hidden = rmsNorm(sd, "final_norm", hidden, outputNormW, layout.normEps);
            }
            if (weightedExit) {
                loopHiddenStates.add(hidden);
                SDVariable gate = linear(sd, weights, "early_exit_gate_proj_" + loop,
                        hidden, "early_exit_gate.weight", DataType.FLOAT);
                if (weights.containsKey("early_exit_gate.bias")) {
                    gate = gate.add("early_exit_gate_bias_" + loop,
                            cast(weight(sd, weights, "early_exit_gate.bias"), DataType.FLOAT));
                }
                loopGateLogits.add(gate);
            }
        }

        String lmHeadKey = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        SDVariable lmHead = weight(sd, weights, lmHeadKey);

        List<String> outputNames = new ArrayList<>();
        if (weightedExit) {
            SDVariable[] exitWeights = computeExitWeights(sd, loopGateLogits);
            if (!options.isLastPositionLogitsOnly()) {
                SDVariable expected = null;
                for (int loop = 0; loop < layout.numLoops; loop++) {
                    SDVariable stepLogits = QuantizedLinear.matMulFloatOutput(
                            sd, "lm_logits_step_" + loop, loopHiddenStates.get(loop), lmHead, weights, lmHeadKey, dtype);
                    SDVariable weighted = stepLogits.mul("lm_logits_weighted_" + loop, exitWeights[loop]);
                    expected = expected == null ? weighted : expected.add(weighted);
                }
                sd.updateVariableNameAndReference(expected, "lm_logits");
                outputNames.add("lm_logits");
            }
            SDVariable expectedLast = null;
            for (int loop = 0; loop < layout.numLoops; loop++) {
                SDVariable hLast = sliceLastToken(sd, inputIds, loopHiddenStates.get(loop), actualSequenceLength,
                        "hidden_last_step_" + loop);
                SDVariable wLast = sliceLastToken(sd, inputIds, exitWeights[loop], actualSequenceLength,
                        "exit_w_last_step_" + loop);
                SDVariable stepLastLogits = QuantizedLinear.matMulFloatOutput(
                        sd, "lm_logits_last_step_" + loop, hLast, lmHead, weights, lmHeadKey, dtype);
                SDVariable weightedLast = stepLastLogits.mul("lm_logits_last_weighted_" + loop, wLast);
                expectedLast = expectedLast == null ? weightedLast : expectedLast.add(weightedLast);
            }
            sd.updateVariableNameAndReference(expectedLast, "lm_logits_last");
            outputNames.add("lm_logits_last");
        } else {
            if (!options.isLastPositionLogitsOnly()) {
                QuantizedLinear.matMulFloatOutput(sd, "lm_logits", hidden, lmHead, weights, lmHeadKey, dtype);
                outputNames.add("lm_logits");
            }
            SDVariable hiddenLast = sliceLastToken(sd, inputIds, hidden, actualSequenceLength, "hidden_last");
            QuantizedLinear.matMulFloatOutput(sd, "lm_logits_last", hiddenLast, lmHead, weights, lmHeadKey, dtype);
            outputNames.add("lm_logits_last");
        }

        sd.setOutputs(outputNames);
        return sd;
    }

    private SDVariable buildBlock(SameDiff sd, SDVariable inputIds, SDVariable input,
                                  int phys, int slot, Layout layout, Map<String, INDArray> weights,
                                  DataType dtype, SDVariable positionOffset, SDVariable cachePosition,
                                  SDVariable causalMask, SDVariable keyCache, SDVariable valueCache) {
        String p = "blk." + phys + ".";
        String tag = String.valueOf(slot);

        SDVariable normed = rmsNorm(sd, "attn_norm_" + tag, input, weight(sd, weights, p + "attn_norm.weight"),
                layout.normEps);

        SDVariable qProj = linear(sd, weights, "q_" + tag, normed, p + "attn_q.weight", dtype);
        SDVariable kProj = linear(sd, weights, "k_" + tag, normed, p + "attn_k.weight", dtype);
        SDVariable vProj = linear(sd, weights, "v_" + tag, normed, p + "attn_v.weight", dtype);

        SDVariable q = sd.reshape("q_heads_" + tag, qProj, shape(sd, inputIds, layout.numHeads, layout.headDim));
        SDVariable k = sd.reshape("k_heads_" + tag, kProj, shape(sd, inputIds, layout.numKvHeads, layout.headDim));
        SDVariable v = sd.reshape("v_heads_" + tag, vProj, shape(sd, inputIds, layout.numKvHeads, layout.headDim));

        if (weights.containsKey(p + "attn_q_norm.weight")) {
            q = rmsNorm(sd, "q_norm_" + tag, q, weight(sd, weights, p + "attn_q_norm.weight"), layout.normEps);
        }
        if (weights.containsKey(p + "attn_k_norm.weight")) {
            k = rmsNorm(sd, "k_norm_" + tag, k, weight(sd, weights, p + "attn_k_norm.weight"), layout.normEps);
        }

        q = sd.nn().fusedRoPE("q_rope_" + tag, q, positionOffset,
                layout.ropeType, layout.ropeTheta, 1.0, layout.headDim);
        k = sd.nn().fusedRoPE("k_rope_" + tag, k, positionOffset,
                layout.ropeType, layout.ropeTheta, 1.0, layout.headDim);
        v = GGMLDTypePolicy.castTo(v, "v_cast_" + tag, q.dataType());

        int windowSize = (layout.isSliding[phys] && layout.slidingWindow > 0) ? layout.slidingWindow : 0;
        SDVariable attnOut = sd.nn().dotProductAttentionV2(
                "attn_out_" + tag, q, v, k, null, null,
                keyCache, valueCache, cachePosition, causalMask,
                0.0, 0.0, false, false, 0, windowSize);

        SDVariable attnFlat = sd.reshape("attn_flat_" + tag, attnOut,
                shape(sd, inputIds, layout.numHeads * layout.headDim));
        SDVariable attnProj = linear(sd, weights, "attn_proj_" + tag, attnFlat, p + "attn_output.weight", dtype);

        if (weights.containsKey(p + "post_attention_norm.weight")) {
            attnProj = rmsNorm(sd, "attn_post_norm_" + tag, attnProj,
                    weight(sd, weights, p + "post_attention_norm.weight"), layout.normEps);
        }
        SDVariable postAttn = input.add("post_attn_" + tag, attnProj);

        SDVariable ffnNormed = rmsNorm(sd, "ffn_norm_" + tag, postAttn,
                weight(sd, weights, p + "ffn_norm.weight"), layout.normEps);
        SDVariable gate = linear(sd, weights, "gate_" + tag, ffnNormed, p + "ffn_gate.weight", dtype);
        SDVariable up = linear(sd, weights, "up_" + tag, ffnNormed, p + "ffn_up.weight", dtype);
        SDVariable swiglu = sd.nn().swish(gate).mul("swiglu_" + tag, up);
        SDVariable ffnOut = linear(sd, weights, "down_" + tag, swiglu, p + "ffn_down.weight", dtype);

        if (weights.containsKey(p + "post_ffw_norm.weight")) {
            ffnOut = rmsNorm(sd, "ffn_post_norm_" + tag, ffnOut,
                    weight(sd, weights, p + "post_ffw_norm.weight"), layout.normEps);
        }
        return postAttn.add("layer_out_" + tag, ffnOut);
    }

    private static SDVariable[] computeExitWeights(SameDiff sd, List<SDVariable> gateLogits) {
        int steps = gateLogits.size();
        SDVariable[] pdf = new SDVariable[steps];
        SDVariable remaining = sd.onesLike("exit_remaining_0", gateLogits.get(0));
        SDVariable one = sd.constant("exit_one", 1.0f);
        for (int i = 0; i < steps; i++) {
            SDVariable lambda = sd.nn().sigmoid("exit_lambda_" + i, gateLogits.get(i));
            if (i < steps - 1) {
                pdf[i] = lambda.mul("exit_pdf_" + i, remaining);
                remaining = remaining.mul("exit_remaining_" + (i + 1), one.sub(lambda));
            } else {
                pdf[i] = sd.identity("exit_pdf_" + i, remaining);
            }
        }
        return pdf;
    }

    private static SDVariable sliceLastToken(SameDiff sd, SDVariable inputIds, SDVariable x,
                                             SDVariable actualSequenceLength, String name) {
        SDVariable batchSize = dim(sd, inputIds, 0);
        SDVariable lastDim = sd.sizeAt(x, 2);
        SDVariable one = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
        SDVariable actualLast = actualSequenceLength.sub(one);
        SDVariable beginVec = sd.stack(name + "_begin", 0, zero, actualLast, zero);
        SDVariable sizeVec = sd.stack(name + "_size", 0, batchSize, one, lastDim);
        return sd.slice(name, x, beginVec, sizeVec);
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
            throw new IllegalArgumentException("Missing required Ouro weight: " + key);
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
        patterns.put("output_norm.weight", "model.norm.weight");
        patterns.put("output.weight", "lm_head.weight");
        patterns.put("blk.{layer}.attn_norm.weight", "model.layers.{layer}.input_layernorm.weight");
        patterns.put("blk.{layer}.post_attention_norm.weight", "model.layers.{layer}.input_layernorm_2.weight");
        patterns.put("blk.{layer}.ffn_norm.weight", "model.layers.{layer}.post_attention_layernorm.weight");
        patterns.put("blk.{layer}.post_ffw_norm.weight", "model.layers.{layer}.post_attention_layernorm_2.weight");
        patterns.put("blk.{layer}.attn_q.weight", "model.layers.{layer}.self_attn.q_proj.weight");
        patterns.put("blk.{layer}.attn_k.weight", "model.layers.{layer}.self_attn.k_proj.weight");
        patterns.put("blk.{layer}.attn_v.weight", "model.layers.{layer}.self_attn.v_proj.weight");
        patterns.put("blk.{layer}.attn_output.weight", "model.layers.{layer}.self_attn.o_proj.weight");
        patterns.put("blk.{layer}.ffn_gate.weight", "model.layers.{layer}.mlp.gate_proj.weight");
        patterns.put("blk.{layer}.ffn_up.weight", "model.layers.{layer}.mlp.up_proj.weight");
        patterns.put("blk.{layer}.ffn_down.weight", "model.layers.{layer}.mlp.down_proj.weight");
        return patterns;
    }

    private static final class Layout {
        final int numPhysLayers;
        final int numLoops;
        final int totalSlots;
        final int hiddenSize;
        final int intermediateSize;
        final int numHeads;
        final int numKvHeads;
        final int headDim;
        final int ropeType;
        final int slidingWindow;
        final double normEps;
        final double ropeTheta;
        final boolean skipLoopFinalNorm;
        final boolean useWeightedExit;
        final boolean[] isSliding;

        Layout(GGMLMetadata metadata) {
            if (metadata == null) {
                throw new IllegalArgumentException("Ouro requires non-null metadata");
            }
            Map<String, Object> raw = metadata.getRawMetadata() != null
                    ? metadata.getRawMetadata()
                    : Map.of();
            this.numPhysLayers = metadata.getNumLayers();
            this.hiddenSize = metadata.getHiddenSize();
            this.intermediateSize = metadata.getIntermediateSize();
            this.numHeads = metadata.getNumAttentionHeads();
            this.numKvHeads = metadata.getNumKVHeads() > 0 ? metadata.getNumKVHeads() : numHeads;
            if (numPhysLayers <= 0 || hiddenSize <= 0 || numHeads <= 0 || numKvHeads <= 0) {
                throw new IllegalArgumentException("Invalid Ouro dimensions");
            }
            int explicitHeadDim = metadata.getAttentionKeyLength();
            this.headDim = explicitHeadDim > 0 ? explicitHeadDim : (hiddenSize / numHeads);

            int loops = 1;
            Object rawLoops = raw.get(RAW_KEY_NUM_LOOPS);
            if (rawLoops instanceof Number) {
                loops = ((Number) rawLoops).intValue();
            }
            if (loops < 1) {
                throw new IllegalArgumentException("Ouro num_loops must be >= 1, got " + loops);
            }
            this.numLoops = loops;
            this.totalSlots = Math.multiplyExact(numPhysLayers, numLoops);

            Object rawSkipNorm = raw.get(RAW_KEY_SKIP_LOOP_FINAL_NORM);
            this.skipLoopFinalNorm = rawSkipNorm instanceof Boolean && (Boolean) rawSkipNorm;

            Object rawWeighted = raw.get(RAW_KEY_USE_WEIGHTED_EXIT);
            this.useWeightedExit = rawWeighted instanceof Boolean && (Boolean) rawWeighted;

            // GGUF ouro converter sets undo_permute = True (adjacent/NORM = 1); SafeTensors overrides to 0 (NEOX).
            Object rawRopeType = raw.get(RAW_KEY_ROPE_TYPE);
            this.ropeType = rawRopeType instanceof Number
                    ? ((Number) rawRopeType).intValue()
                    : metadata.getRopeType();

            this.normEps = metadata.getLayerNormEpsilon() > 0 ? metadata.getLayerNormEpsilon() : DEFAULT_NORM_EPS;
            this.ropeTheta = metadata.getRopeFreqBase() > 0 ? metadata.getRopeFreqBase() : DEFAULT_ROPE_THETA;

            Object rawWindow = raw.get(RAW_KEY_SLIDING_WINDOW);
            this.slidingWindow = rawWindow instanceof Number ? ((Number) rawWindow).intValue() : 0;

            this.isSliding = new boolean[numPhysLayers];
            List<String> layerTypes = metadata.getLayerTypes();
            if (layerTypes != null) {
                for (int i = 0; i < Math.min(numPhysLayers, layerTypes.size()); i++) {
                    String t = layerTypes.get(i);
                    if (t != null && t.toLowerCase(Locale.ROOT).contains("sliding")) {
                        isSliding[i] = true;
                    }
                }
            }
        }
    }
}
