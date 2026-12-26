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
 * Architecture handler for HRM-Text (Hierarchical Reasoning Model for text, e.g. DFM Mimir 1B,
 * llama.cpp {@code LLM_ARCH_HRM_TEXT} / {@code src/models/hrm-text.cpp}).
 *
 * <p>Alternates a Low transformer stack ({@code blk.[0, lps)}) and a High transformer stack
 * ({@code blk.[lps, 2*lps)}) over the same token stream across {@code h_cycles} outer cycles and
 * {@code l_cycles} inner cycles:</p>
 * <pre>
 * zH = embed(tokens) * embedding_scale
 * zL = hrm.z_l_init (broadcast over [B, S, H])
 * for h in 0 .. h_cycles - 1:
 *     for l in 0 .. l_cycles - 1:
 *         zL = runStack(lowStack,  zH + zL, slotBase)
 *     zH = runStack(highStack, zH + zL, slotBase)
 * logits = lm_head(zH)
 * </pre>
 *
 * <p>Each stack invocation runs {@code lps} weightless-RMSNorm decoder blocks with sigmoid-gated
 * GQA ({@code attn_gate.weight}) and SwiGLU FFN, followed by a weightless stack-final RMSNorm.
 * Physical weights are shared across all cycles while each {@code (h, l, il)} execution owns an
 * independent KV cache slot {@code past_key_values.<slot>.{key,value}}.</p>
 */
@Slf4j
public class HrmTextArchitecture implements ModelArchitecture {

    public static final String RAW_KEY_LAYERS_PER_STACK = "hrm_text.hrm.layers_per_stack";
    public static final String RAW_KEY_H_CYCLES = "hrm_text.hrm.h_cycles";
    public static final String RAW_KEY_L_CYCLES = "hrm_text.hrm.l_cycles";
    public static final String RAW_KEY_EMBEDDING_SCALE = "hrm_text.embedding_scale";
    public static final String RAW_KEY_ROPE_TYPE = "hrm_text.rope.type";

    private static final float DEFAULT_NORM_EPS = 1e-5f;
    private static final double DEFAULT_ROPE_THETA = 10_000.0;
    private static final Set<String> SUPPORTED_VARIANTS = Set.of("hrm_text", "hrm-text", "hrm");

    @Override
    public String getName() {
        return "hrm_text";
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
        return "hrm_text.gguf.path";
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
            throw new IllegalArgumentException("HRM-Text requires FLOAT, HALF, or BFLOAT16 activations, got " + dtype);
        }

        SameDiff sd = SameDiff.create();
        log.info("Building HRM-Text graph: lps={}, hCycles={}, lCycles={}, totalSlots={}, hidden={}, heads={}, kvHeads={}, headDim={}, dtype={}",
                layout.layersPerStack, layout.hCycles, layout.lCycles, layout.totalSlots,
                layout.hiddenSize, layout.numHeads, layout.numKvHeads, layout.headDim, dtype);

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
        SDVariable zH = sd.gather(compactEmbedding ? "embedded_storage" : "embedded", tokenEmbed, inputIds, 0);
        zH = GGMLDTypePolicy.castTo(zH, "embedded", dtype);
        if (layout.embeddingScale != 1.0) {
            zH = zH.mul("embed_scaled", layout.embeddingScale);
        }

        String zLKey = weights.containsKey("hrm.z_l_init") ? "hrm.z_l_init" : "hrm.z_l_init.weight";
        SDVariable zLInit = cast(weight(sd, weights, zLKey), dtype);
        SDVariable zL = sd.reshape("hrm_z_l_broadcast", zLInit, 1, 1, layout.hiddenSize);

        for (int h = 0; h < layout.hCycles; h++) {
            for (int l = 0; l < layout.lCycles; l++) {
                int slotBase = (h * (layout.lCycles + 1) + l) * layout.layersPerStack;
                SDVariable lIn = zH.add("hrm_l_in_" + h + "_" + l, zL);
                zL = buildStack(sd, inputIds, lIn, 0, slotBase, layout, weights, dtype,
                        positionOffset, cachePosition, causalMask, keyCaches, valueCaches);
            }
            int slotBase = (h * (layout.lCycles + 1) + layout.lCycles) * layout.layersPerStack;
            SDVariable hIn = zH.add("hrm_h_in_" + h, zL);
            zH = buildStack(sd, inputIds, hIn, layout.layersPerStack, slotBase, layout, weights, dtype,
                    positionOffset, cachePosition, causalMask, keyCaches, valueCaches);
        }

        String lmHeadKey = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        SDVariable lmHead = weight(sd, weights, lmHeadKey);

        List<String> outputNames = new ArrayList<>();
        if (!options.isLastPositionLogitsOnly()) {
            QuantizedLinear.matMulFloatOutput(sd, "lm_logits", zH, lmHead, weights, lmHeadKey, dtype);
            outputNames.add("lm_logits");
        }

        SDVariable batchSize = dim(sd, inputIds, 0);
        SDVariable hiddenDim = sd.sizeAt(zH, 2);
        SDVariable one = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
        SDVariable actualLast = actualSequenceLength.sub(one);
        SDVariable beginVec = sd.stack("lm_last_begin", 0, zero, actualLast, zero);
        SDVariable sizeVec = sd.stack("lm_last_size", 0, batchSize, one, hiddenDim);
        SDVariable hiddenLast = sd.slice("hidden_last", zH, beginVec, sizeVec);
        QuantizedLinear.matMulFloatOutput(sd, "lm_logits_last", hiddenLast, lmHead, weights, lmHeadKey, dtype);
        outputNames.add("lm_logits_last");

        sd.setOutputs(outputNames);
        return sd;
    }

    private SDVariable buildStack(SameDiff sd, SDVariable inputIds, SDVariable cur,
                                  int physBase, int slotBase, Layout layout,
                                  Map<String, INDArray> weights, DataType dtype,
                                  SDVariable positionOffset, SDVariable cachePosition,
                                  SDVariable causalMask, SDVariable[] keyCaches, SDVariable[] valueCaches) {
        for (int il = 0; il < layout.layersPerStack; il++) {
            int phys = physBase + il;
            int slot = slotBase + il;
            String p = "blk." + phys + ".";
            String tag = String.valueOf(slot);

            SDVariable inpSA = cur;
            SDVariable normed = rmsNorm(sd, "attn_norm_" + tag, cur, layout.normEps);

            SDVariable gateLogits = linear(sd, weights, "attn_gate_proj_" + tag, normed, p + "attn_gate.weight", dtype);
            SDVariable qProj = linear(sd, weights, "q_" + tag, normed, p + "attn_q.weight", dtype);
            SDVariable kProj = linear(sd, weights, "k_" + tag, normed, p + "attn_k.weight", dtype);
            SDVariable vProj = linear(sd, weights, "v_" + tag, normed, p + "attn_v.weight", dtype);

            SDVariable q = sd.reshape("q_heads_" + tag, qProj, shape(sd, inputIds, layout.numHeads, layout.headDim));
            SDVariable k = sd.reshape("k_heads_" + tag, kProj, shape(sd, inputIds, layout.numKvHeads, layout.headDim));
            SDVariable v = sd.reshape("v_heads_" + tag, vProj, shape(sd, inputIds, layout.numKvHeads, layout.headDim));

            q = sd.nn().fusedRoPE("q_rope_" + tag, q, positionOffset,
                    layout.ropeType, layout.ropeTheta, 1.0, layout.headDim);
            k = sd.nn().fusedRoPE("k_rope_" + tag, k, positionOffset,
                    layout.ropeType, layout.ropeTheta, 1.0, layout.headDim);
            v = GGMLDTypePolicy.castTo(v, "v_cast_" + tag, q.dataType());

            SDVariable attnOut = sd.nn().dotProductAttentionV2(
                    "attn_out_" + tag, q, v, k, null, null,
                    keyCaches[slot], valueCaches[slot], cachePosition, causalMask,
                    0.0, 0.0, false, false);

            SDVariable attnFlat = sd.reshape("attn_flat_" + tag, attnOut,
                    shape(sd, inputIds, layout.numHeads * layout.headDim));
            SDVariable gate = sd.nn().sigmoid("attn_gate_sigmoid_" + tag, cast(gateLogits, DataType.FLOAT));
            gate = GGMLDTypePolicy.castTo(gate, "attn_gate_cast_" + tag, attnFlat.dataType());
            SDVariable gatedAttn = attnFlat.mul("attn_gated_" + tag, gate);
            SDVariable attnProj = linear(sd, weights, "attn_proj_" + tag, gatedAttn, p + "attn_output.weight", dtype);

            cur = inpSA.add("attn_add_" + tag, attnProj);

            SDVariable inpFfn = cur;
            SDVariable ffnNormed = rmsNorm(sd, "ffn_norm_" + tag, cur, layout.normEps);
            SDVariable ffnGate = linear(sd, weights, "gate_" + tag, ffnNormed, p + "ffn_gate.weight", dtype);
            SDVariable ffnUp = linear(sd, weights, "up_" + tag, ffnNormed, p + "ffn_up.weight", dtype);
            SDVariable swiglu = sd.nn().swish(ffnGate).mul("swiglu_" + tag, ffnUp);
            SDVariable ffnOut = linear(sd, weights, "down_" + tag, swiglu, p + "ffn_down.weight", dtype);
            cur = inpFfn.add("layer_out_" + tag, ffnOut);
        }
        return rmsNorm(sd, "stack_norm_" + slotBase, cur, layout.normEps);
    }

    private static SDVariable rmsNorm(SameDiff sd, String name, SDVariable x, double epsilon) {
        SDVariable normalized = new RmsNorm(sd, x, null, epsilon).outputVariable();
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
            throw new IllegalArgumentException("Missing required HRM-Text weight: " + key);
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
        patterns.put("output.weight", "lm_head.weight");
        patterns.put("hrm.z_l_init", "model.z_l_init");
        patterns.put("blk.{layer}.attn_q.weight", "model.layers.{layer}.self_attn.q_proj.weight");
        patterns.put("blk.{layer}.attn_k.weight", "model.layers.{layer}.self_attn.k_proj.weight");
        patterns.put("blk.{layer}.attn_v.weight", "model.layers.{layer}.self_attn.v_proj.weight");
        patterns.put("blk.{layer}.attn_gate.weight", "model.layers.{layer}.self_attn.gate_proj.weight");
        patterns.put("blk.{layer}.attn_output.weight", "model.layers.{layer}.self_attn.o_proj.weight");
        patterns.put("blk.{layer}.ffn_gate.weight", "model.layers.{layer}.mlp.gate_proj.weight");
        patterns.put("blk.{layer}.ffn_up.weight", "model.layers.{layer}.mlp.up_proj.weight");
        patterns.put("blk.{layer}.ffn_down.weight", "model.layers.{layer}.mlp.down_proj.weight");
        return patterns;
    }

    private static final class Layout {
        final int layersPerStack;
        final int hCycles;
        final int lCycles;
        final int totalSlots;
        final int hiddenSize;
        final int intermediateSize;
        final int numHeads;
        final int numKvHeads;
        final int headDim;
        final int ropeType;
        final double normEps;
        final double ropeTheta;
        final double embeddingScale;

        Layout(GGMLMetadata metadata) {
            if (metadata == null) {
                throw new IllegalArgumentException("HRM-Text requires non-null metadata");
            }
            Map<String, Object> raw = metadata.getRawMetadata() != null
                    ? metadata.getRawMetadata()
                    : Map.of();
            this.hiddenSize = metadata.getHiddenSize();
            this.intermediateSize = metadata.getIntermediateSize();
            this.numHeads = metadata.getNumAttentionHeads();
            this.numKvHeads = metadata.getNumKVHeads() > 0 ? metadata.getNumKVHeads() : numHeads;
            if (hiddenSize <= 0 || numHeads <= 0 || numKvHeads <= 0) {
                throw new IllegalArgumentException("Invalid HRM-Text dimensions");
            }
            int explicitHeadDim = metadata.getAttentionKeyLength();
            this.headDim = explicitHeadDim > 0 ? explicitHeadDim : (hiddenSize / numHeads);

            this.layersPerStack = requirePositive(raw, RAW_KEY_LAYERS_PER_STACK);
            this.hCycles = requirePositive(raw, RAW_KEY_H_CYCLES);
            this.lCycles = requirePositive(raw, RAW_KEY_L_CYCLES);
            this.totalSlots = Math.multiplyExact(layersPerStack, Math.multiplyExact(hCycles, lCycles + 1));

            if (metadata.getNumLayers() > 0 && metadata.getNumLayers() != totalSlots) {
                throw new IllegalArgumentException(
                        "HRM-Text block_count " + metadata.getNumLayers() + " != expected cache slots " + totalSlots
                                + " (lps=" + layersPerStack + ", h=" + hCycles + ", l=" + lCycles + ")");
            }

            Object rawScale = raw.get(RAW_KEY_EMBEDDING_SCALE);
            double scale = rawScale instanceof Number ? ((Number) rawScale).doubleValue() : 1.0;
            this.embeddingScale = scale > 0.0 ? scale : 1.0;

            Object rawRopeType = raw.get(RAW_KEY_ROPE_TYPE);
            this.ropeType = rawRopeType instanceof Number
                    ? ((Number) rawRopeType).intValue()
                    : metadata.getRopeType();

            this.normEps = metadata.getLayerNormEpsilon() > 0 ? metadata.getLayerNormEpsilon() : DEFAULT_NORM_EPS;
            this.ropeTheta = metadata.getRopeFreqBase() > 0 ? metadata.getRopeFreqBase() : DEFAULT_ROPE_THETA;
        }

        private static int requirePositive(Map<String, Object> raw, String key) {
            Object v = raw.get(key);
            if (!(v instanceof Number) || ((Number) v).intValue() <= 0) {
                throw new IllegalArgumentException("HRM-Text requires positive metadata key: " + key);
            }
            return ((Number) v).intValue();
        }
    }
}
