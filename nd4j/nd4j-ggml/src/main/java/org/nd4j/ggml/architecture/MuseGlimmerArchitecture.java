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

import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedElementwiseChain;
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
 * Meta Muse Glimmer (1.0 / 1.5) dense decoder architecture ({@code muse-glimmer} in GGUF,
 * {@code muse_glimmer} / {@code MuseGlimmerForConditionalGeneration} in HuggingFace).
 *
 * <p>Architectural specifics matched against HuggingFace {@code modeling_muse_glimmer.py} and
 * llama.cpp {@code src/models/muse-glimmer.cpp}:</p>
 * <ul>
 *   <li><b>Normed token embeddings</b>: weightless RMSNorm ({@code rms_norm_eps = 1e-5}) applied
 *       immediately after {@code token_embd.weight} lookup.</li>
 *   <li><b>Hybrid Sliding-Window + Global NoPE layers</b>: 3 sliding-window layers
 *       ({@code sliding_window = 2048}, RoPE {@code theta = 500000}) followed by 1 full-attention
 *       NoPE layer ({@code layer_rope_theta = 0}, global causal attention, no RoPE).</li>
 *   <li><b>Scaled QK-Norm</b>: per-head RMSNorm on Q and K before RoPE, with Q scaled by
 *       {@code qk_scale_factor} (3.87) folded into {@code attn_q_norm.weight} and identity
 *       {@code attn_k_norm.weight} (1.0).</li>
 *   <li><b>Attention output gate</b>: {@code sigmoid(attn_gate(attn_inp)) * attn_out} applied
 *       before {@code attn_output}, where {@code attn_inp} is the pre-attention normed state.</li>
 *   <li><b>Sandwich norms with split epsilons</b>: pre-attention and pre-FFN norms use
 *       {@code rms_norm_eps} ({@code 1e-5}); post-attention and post-FFN norms use
 *       {@code post_norm_eps} ({@code 1e-8}). GGUF weights already have Muse Glimmer's
 *       {@code weight + 1} centering folded at conversion time; {@code output_norm} is unshifted.</li>
 *   <li><b>Scaled softcapped logits</b>: {@code T * tanh(logits * output_multiplier / T)} in FP32,
 *       with {@code output_multiplier = 0.19611613513818404} and {@code T = 20.0}.</li>
 * </ul>
 *
 * <p>Every 2-D linear routes through {@link QuantizedLinear} so dense BF16/FP16/FP32, GGUF
 * runtime-quantized INT4/INT8/Q4_K/Q8_0, ModelOpt NVFP4, FP8, and MLX affine checkpoints run
 * through the same graph builder.</p>
 */
public final class MuseGlimmerArchitecture implements ModelArchitecture {

    public static final String RAW_KEY_POST_NORM_EPS = "muse-glimmer.post_norm_epsilon";
    public static final String RAW_KEY_QK_SCALE_FACTOR = "muse-glimmer.qk_scale_factor";
    public static final String RAW_KEY_LOGIT_SCALE = "muse-glimmer.logit_scale";
    public static final String RAW_KEY_FINAL_LOGIT_SOFTCAP = "muse-glimmer.final_logit_softcapping";
    public static final String RAW_KEY_SLIDING_WINDOW = "muse-glimmer.attention.sliding_window";
    public static final String RAW_KEY_SLIDING_WINDOW_PATTERN = "muse-glimmer.attention.sliding_window_pattern";
    public static final String RAW_KEY_ROPE_FREQ_BASE_SWA = "muse-glimmer.rope.freq_base_swa";
    public static final String RAW_KEY_ROPE_LAYER_THETA = "muse-glimmer.rope.layer_theta";
    public static final String RAW_KEY_ROPE_TYPE = "muse-glimmer.rope.type";

    private static final double DEFAULT_RMS_NORM_EPS = 1e-5;
    private static final double DEFAULT_POST_NORM_EPS = 1e-8;
    private static final double DEFAULT_QK_SCALE_FACTOR = 3.87;
    private static final double DEFAULT_ROPE_THETA = 500_000.0;
    private static final double DEFAULT_FINAL_LOGIT_SOFTCAP = 20.0;
    private static final int DEFAULT_SLIDING_WINDOW = 2048;
    private static final int DEFAULT_FULL_ATTENTION_INTERVAL = 4;

    private static final Set<String> SUPPORTED_VARIANTS = Set.of(
            "muse-glimmer",
            "muse_glimmer",
            "museglimmer",
            "muse_glimmer_text",
            "muse-glimmer-text"
    );

    @Override
    public String getName() {
        return "muse-glimmer";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return SUPPORTED_VARIANTS;
    }

    @Override
    public boolean canHandle(GGMLMetadata metadata) {
        if (metadata == null || metadata.getArchitecture() == null) {
            return false;
        }
        return SUPPORTED_VARIANTS.contains(metadata.getArchitecture().toLowerCase(Locale.ROOT));
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "muse_glimmer";
    }

    @Override
    public String getModelSystemProperty() {
        return "muse_glimmer.gguf.path";
    }

    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        Layout c = new Layout(metadata);
        List<String> layerTypes = new ArrayList<>(c.layers);
        for (int l = 0; l < c.layers; l++) {
            layerTypes.add(c.isSliding[l] ? "sliding_attention" : "full_attention");
        }
        return ArchitectureConfig.builder()
                .numLayers(c.layers)
                .hiddenSize(c.hidden)
                .intermediateSize(c.intermediate)
                .numAttentionHeads(c.heads)
                .numKVHeads(c.kvHeads)
                .headDim(c.headDim)
                .ropeDimensionCount(c.headDim)
                .vocabSize(metadata.getVocabSize())
                .contextLength(metadata.getContextLength())
                .layerNormEpsilon((float) c.rmsNormEps)
                .ropeFreqBase((float) c.ropeTheta)
                .ropeType(c.ropeType)
                .layerTypes(layerTypes)
                .fullAttentionInterval(DEFAULT_FULL_ATTENTION_INTERVAL)
                .useRmsNorm(true)
                .useSwiGLU(true)
                .useRotaryEmbeddings(true)
                .decoderOnly(true)
                .build();
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        return buildDecoderInternal(metadata, weights, options, false);
    }

    /**
     * Build a standalone token-embedding graph matching {@code MuseGlimmerTextModel}'s normed
     * embedding layer ({@code embed_norm(token_embd(input_ids))}), producing {@code inputs_embeds}
     * ({@code [B, S, hidden]}) ready for {@code EmbeddingMerger}
     * and {@link #buildDecoderGraphWithInputsEmbeds}.
     */
    public SameDiff buildEmbedTokensGraph(GGMLMetadata metadata, Map<String, INDArray> weights,
                                          ConversionOptions options) {
        Layout c = new Layout(metadata);
        DataType dtype = resolveActivationDtype(options);
        required(weights, "token_embd.weight");

        SameDiff sd = SameDiff.create();
        SDVariable ids = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable hidden = sd.gather("embedded", weight(sd, weights, "token_embd.weight"), ids, 0);
        rmsNorm(sd, "inputs_embeds", cast(hidden, dtype), null, c.rmsNormEps);
        sd.setOutputs(List.of("inputs_embeds"));
        return sd;
    }

    /**
     * Build the Muse Glimmer transformer decoder accepting pre-merged {@code inputs_embeds}
     * ({@code [B, S, hidden]}) instead of {@code input_ids}, for multimodal inference where text
     * embeddings (from {@link #buildEmbedTokensGraph}) and vision embeddings (from
     * {@link MuseGlimmerVisionArchitecture}, already normalized by {@code perception_emb_norm}) have
     * been merged into a single sequence.
     */
    public SameDiff buildDecoderGraphWithInputsEmbeds(GGMLMetadata metadata, Map<String, INDArray> weights,
                                                      ConversionOptions options) {
        return buildDecoderInternal(metadata, weights, options, true);
    }

    private static DataType resolveActivationDtype(ConversionOptions options) {
        DataType dtype = options != null ? options.getTargetDataType() : DataType.FLOAT;
        if (dtype != DataType.FLOAT && dtype != DataType.HALF && dtype != DataType.BFLOAT16) {
            throw new IllegalArgumentException(
                    "Muse Glimmer requires FLOAT, HALF, or BFLOAT16 activations, got " + dtype);
        }
        return dtype;
    }

    private SameDiff buildDecoderInternal(GGMLMetadata metadata, Map<String, INDArray> weights,
                                          ConversionOptions options, boolean useInputsEmbeds) {
        Layout c = new Layout(metadata);
        DataType dtype = resolveActivationDtype(options);
        validateWeights(weights, c);

        SameDiff sd = SameDiff.create();
        SDVariable batchSeqRef;
        SDVariable hidden;
        if (useInputsEmbeds) {
            SDVariable inputsEmbeds = sd.placeHolder("inputs_embeds", dtype, -1, -1, c.hidden);
            batchSeqRef = inputsEmbeds;
            hidden = inputsEmbeds;
        } else {
            SDVariable ids = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
            batchSeqRef = ids;
            // Normed token embeddings: weightless RMSNorm immediately after gather.
            SDVariable gathered = sd.gather("embedded", weight(sd, weights, "token_embd.weight"), ids, 0);
            hidden = rmsNorm(sd, "embd_norm", cast(gathered, dtype), null, c.rmsNormEps);
        }
        SDVariable position = sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable actualSequenceLength = sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable mask = sd.placeHolder("_causal_mask", DataType.FLOAT, -1, -1, -1, -1);

        List<String> outputs = new ArrayList<>(c.layers * 2 + 2);

        int qDim = c.heads * c.headDim;
        int kvDim = c.kvHeads * c.headDim;

        for (int l = 0; l < c.layers; l++) {
            String p = "blk." + l + ".";

            // Pre-attention RMSNorm (weight + 1 already folded in GGUF and SafeTensors translation).
            SDVariable attnInp = rmsNorm(sd, "attn_norm_" + l, hidden,
                    weight(sd, weights, p + "attn_norm.weight"), c.rmsNormEps);

            SDVariable qProj;
            SDVariable kProj;
            SDVariable vProj;
            if (!weights.containsKey(p + "attn_q.weight") && weights.containsKey(p + "attn_qkv.weight")) {
                SDVariable qkv = linear(sd, weights, "qkv_proj_" + l, attnInp, p + "attn_qkv.weight", dtype);
                qProj = qkv.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, qDim));
                kProj = qkv.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(qDim, qDim + kvDim));
                vProj = qkv.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(qDim + kvDim, qDim + 2 * kvDim));
            } else {
                qProj = linear(sd, weights, "q_proj_" + l, attnInp, p + "attn_q.weight", dtype);
                kProj = linear(sd, weights, "k_proj_" + l, attnInp, p + "attn_k.weight", dtype);
                vProj = linear(sd, weights, "v_proj_" + l, attnInp, p + "attn_v.weight", dtype);
            }

            SDVariable q = sd.reshape("q_heads_" + l, qProj, shape(sd, batchSeqRef, c.heads, c.headDim));
            SDVariable k = sd.reshape("k_heads_" + l, kProj, shape(sd, batchSeqRef, c.kvHeads, c.headDim));
            SDVariable v = sd.reshape("v_heads_" + l, vProj, shape(sd, batchSeqRef, c.kvHeads, c.headDim));

            SDVariable qNormW = qNormWeight(sd, weights, p + "attn_q_norm.weight", c.headDim, c.qkScaleFactor);
            SDVariable kNormW = kNormWeight(sd, weights, p + "attn_k_norm.weight", c.headDim);

            double layerTheta = c.layerRopeTheta[l];
            if (layerTheta > 0.0) {
                SDVariable[] qkRope = sd.nn().fusedQkNormRope(
                        new String[]{"q_rope_" + l, "k_rope_" + l},
                        q, k, qNormW, kNormW, position,
                        c.ropeType, 0, c.headDim, c.rmsNormEps, layerTheta, 1.0);
                q = qkRope[0];
                k = qkRope[1];
            } else {
                // NoPE layer: per-head QK-norm only, no rotary embedding.
                // Key output stays named k_rope_{l} to preserve the standard KV cache ABI.
                q = rmsNorm(sd, "q_rope_" + l, q, qNormW, c.rmsNormEps);
                k = rmsNorm(sd, "k_rope_" + l, k, kNormW, c.rmsNormEps);
            }

            SDVariable kc = sd.placeHolder("past_key_values." + l + ".key", dtype, -1, -1, c.kvHeads, c.headDim);
            SDVariable vc = sd.placeHolder("past_key_values." + l + ".value", dtype, -1, -1, c.kvHeads, c.headDim);
            int windowSize = (c.isSliding[l] && c.slidingWindow > 0) ? c.slidingWindow : 0;

            // scaleFactor = 0.0 -> auto 1 / sqrt(headDim), matching modeling_muse_glimmer.py and muse-glimmer.cpp.
            // Native windowSize (I_ARG(2)) applies the sliding window inside dot_product_attention_v2 without
            // graph-built range/mask ops, allowing _causal_mask elision and frozen DSP CUDA-graph replay.
            SDVariable attn = sd.nn().dotProductAttentionV2(
                    "attn_out_" + l, q, v, k, null, null, kc, vc, cachePosition,
                    mask, 0.0, 0.0, false, false, 0, windowSize);
            attn = sd.reshape("attn_flat_" + l, attn, shape(sd, batchSeqRef, qDim));

            // Attention output gate: sigmoid(gate_proj(attn_inp)) * attn_out before o_proj.
            // Keep sigmoid/mul in storage dtype (internal FP32 math) so attn_gate has no trailing
            // Cast and fuses horizontally with Q/K/V into a single 4-way projection on attnInp.
            SDVariable attnGate = linear(sd, weights, "attn_gate_" + l, attnInp, p + "attn_gate.weight", dtype);
            SDVariable attnGateSig = sd.nn().sigmoid("attn_gate_sig_" + l, attnGate);
            attn = sd.identity("attn_gated_" + l, attn.mul(attnGateSig));

            attn = linear(sd, weights, "attn_projection_" + l, attn, p + "attn_output.weight", dtype);
            attn = rmsNorm(sd, "post_attention_norm_" + l, attn,
                    weight(sd, weights, p + "post_attention_norm.weight"), c.postNormEps);
            hidden = hidden.add("post_attn_" + l, attn);

            // Pre-FFN RMSNorm + SwiGLU dense FFN + post-FFN RMSNorm (eps = postNormEps).
            // Keep silu/mul in storage dtype (swish_mul computes sigmoid & multiply in FP32 internally)
            // to avoid materializing [B, S, 2*intermediate] FP32 cast buffers on every layer.
            SDVariable ffnIn = rmsNorm(sd, "ffn_norm_" + l, hidden,
                    weight(sd, weights, p + "ffn_norm.weight"), c.rmsNormEps);
            SDVariable ffnGate = linear(sd, weights, "ffn_gate_" + l, ffnIn, p + "ffn_gate.weight", dtype);
            SDVariable ffnUp = linear(sd, weights, "ffn_up_" + l, ffnIn, p + "ffn_up.weight", dtype);
            SDVariable ffnAct = sd.nn().swishMul("ffn_act_" + l, ffnGate, ffnUp);
            SDVariable ffnOut = linear(sd, weights, "ffn_down_" + l, ffnAct, p + "ffn_down.weight", dtype);
            ffnOut = rmsNorm(sd, "post_ffw_norm_" + l, ffnOut,
                    weight(sd, weights, p + "post_ffw_norm.weight"), c.postNormEps);
            hidden = hidden.add("post_ffn_" + l, ffnOut);

            outputs.add(k.name());
            outputs.add(v.name());
        }

        // Final unshifted RMSNorm (eps = rmsNormEps).
        hidden = rmsNorm(sd, "final_norm", hidden, weight(sd, weights, "output_norm.weight"), c.rmsNormEps);

        String head = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        SDVariable rawLogits = QuantizedLinear.matMulFloatOutput(
                sd, "logits_raw", hidden, weight(sd, weights, head), weights, head, dtype);
        scaleAndSoftcap(sd, "logits", rawLogits, c.logitScale, c.finalLogitSoftcap);
        outputs.add("logits");

        // Slice normalized hidden BEFORE vocabulary projection for fast last-position prefill logits.
        SDVariable one = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
        SDVariable begin = sd.stack("lm_last_begin", 0, zero, actualSequenceLength.sub(one), zero);
        SDVariable size = sd.stack("lm_last_size", 0, sd.sizeAt(hidden, 0), one, sd.sizeAt(hidden, 2));
        SDVariable hiddenLast = sd.slice("hidden_last", hidden, begin, size);
        SDVariable rawLogitsLast = QuantizedLinear.matMulFloatOutput(
                sd, "logits_last_raw", hiddenLast, weight(sd, weights, head), weights, head, dtype);
        scaleAndSoftcap(sd, "lm_logits_last", rawLogitsLast, c.logitScale, c.finalLogitSoftcap);
        outputs.add("lm_logits_last");

        sd.setOutputs(outputs);
        return sd;
    }

    @Override
    public Map<String, String> getTensorNamePatterns() {
        Map<String, String> names = new LinkedHashMap<>();
        for (String key : new String[]{"token_embd", "output", "output_norm"}) {
            names.put(key + ".weight", key + ".weight");
        }
        for (String key : new String[]{
                "attn_norm", "post_attention_norm",
                "attn_q", "attn_k", "attn_v", "attn_qkv",
                "attn_q_norm", "attn_k_norm",
                "attn_gate", "attn_output",
                "ffn_norm", "post_ffw_norm",
                "ffn_gate", "ffn_up", "ffn_down"}) {
            names.put("blk.{layer}." + key + ".weight", "blk.{layer}." + key + ".weight");
        }
        return names;
    }

    private static void scaleAndSoftcap(SameDiff sd, String name, SDVariable logits,
                                        double logitScale, double softcap) {
        SDVariable cur = logits;
        if (logitScale > 0.0 && Math.abs(logitScale - 1.0) > 1e-12) {
            cur = cur.mul(name + "_scaled", (float) logitScale);
        }
        if (softcap > 0.0) {
            SDVariable cap = sd.constant(name + "_softcap", (float) softcap);
            sd.nn().fusedElementwiseChain(name, cur, new SDVariable[]{cap, cap},
                    new int[]{
                            FusedElementwiseChain.OP_DIV,
                            FusedElementwiseChain.OP_TANH,
                            FusedElementwiseChain.OP_MUL
                    });
        } else {
            sd.identity(name, cur);
        }
    }

    private static SDVariable rmsNorm(SameDiff sd, String name, SDVariable x, SDVariable gamma, double epsilon) {
        // Native RmsNorm (CUDA, CPU, and direct Triton PTX) accumulates variance and scaling in FP32
        // internally on HALF/BFLOAT16 inputs with FLOAT32 gamma. Avoiding outer Cast wrappers
        // eliminates 416 full-activation BF16<->FP32 casts and unlocks skip_rms_norm residual fusion.
        SDVariable normalized = new RmsNorm(
                sd, x, gamma == null ? null : cast(gamma, DataType.FLOAT), epsilon).outputVariable();
        return sd.identity(name, normalized);
    }

    private static SDVariable qNormWeight(SameDiff sd, Map<String, INDArray> weights, String key,
                                          int headDim, double qkScaleFactor) {
        if (weights.containsKey(key)) {
            return weight(sd, weights, key);
        }
        SDVariable existing = sd.getVariable(key);
        if (existing != null) {
            return existing;
        }
        return sd.constant(key, Nd4j.valueArrayOf(new long[]{headDim}, (float) qkScaleFactor, DataType.FLOAT));
    }

    private static SDVariable kNormWeight(SameDiff sd, Map<String, INDArray> weights, String key, int headDim) {
        if (weights.containsKey(key)) {
            return weight(sd, weights, key);
        }
        SDVariable existing = sd.getVariable(key);
        if (existing != null) {
            return existing;
        }
        return sd.constant(key, Nd4j.ones(DataType.FLOAT, headDim));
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

    private static SDVariable linear(SameDiff sd, Map<String, INDArray> weights, String name,
                                     SDVariable x, String key, DataType dtype) {
        // Dense BF16/FP16 projections stay in storage dtype (FP32-accumulated on Tensor Cores),
        // avoiding an intermediate FP32 tensor + cast per layer while keeping GGML packed
        // projections (which return FP32) cast cleanly back to storage dtype.
        SDVariable proj = QuantizedLinear.matMul(
                sd, name + "_fp32", x, weight(sd, weights, key), weights, key, dtype);
        return sd.identity(name, cast(proj, dtype));
    }

    private static SDVariable weight(SameDiff sd, Map<String, INDArray> weights, String key) {
        SDVariable existing = sd.getVariable(key);
        return existing != null ? existing : sd.var(key, required(weights, key));
    }

    private static INDArray required(Map<String, INDArray> weights, String key) {
        INDArray value = weights.get(key);
        if (value == null) {
            throw new IllegalArgumentException("Missing required Muse Glimmer weight: " + key);
        }
        return value;
    }

    private static void matrix(Map<String, INDArray> weights, String key, int out, int in) {
        INDArray w = required(weights, key);
        boolean ggmlPacked = weights.containsKey(key + ".__q__");
        boolean nvfp4 = weights.containsKey(key + QuantizedLinear.MODELOPT_BLOCK_SCALE);
        boolean fp8 = weights.containsKey(key + QuantizedLinear.MODELOPT_FP8_SCALE)
                || weights.containsKey(key + QuantizedLinear.FP8_BLOCK_SCALE);
        boolean mlxAffine = weights.containsKey(key + QuantizedLinear.MLX_AFFINE_META);
        if (ggmlPacked) {
            if (w.dataType() != DataType.BYTE) {
                throw new IllegalArgumentException("Invalid packed GGUF matrix storage for " + key + ": " + w.dataType());
            }
        } else if (nvfp4) {
            if (w.rank() != 2 || w.dataType() != DataType.UBYTE) {
                throw new IllegalArgumentException("Invalid ModelOpt NVFP4 matrix storage for " + key + ": " + w.dataType());
            }
        } else if (fp8) {
            if (w.rank() != 2 || w.dataType() != DataType.FLOAT8) {
                throw new IllegalArgumentException("Invalid FP8 matrix storage for " + key + ": " + w.dataType());
            }
        } else if (mlxAffine) {
            if (w.rank() != 2 || w.dataType() != DataType.UINT32) {
                throw new IllegalArgumentException("Invalid MLX affine matrix storage for " + key + ": " + w.dataType());
            }
        } else if (w.rank() != 2 || !w.dataType().isFPType()) {
            throw new IllegalArgumentException("Invalid dense matrix storage for " + key + ": rank="
                    + w.rank() + ", dtype=" + w.dataType());
        }
        int actualOut = QuantizedLinear.logicalOutputDim(weights, key, w);
        int actualIn = QuantizedLinear.logicalInputDim(weights, key, w);
        if (actualOut != out || actualIn != in) {
            throw new IllegalArgumentException("Muse Glimmer weight " + key + " must have logical ["
                    + out + "," + in + "], got [" + actualOut + "," + actualIn + "]");
        }
    }

    private static void vector(Map<String, INDArray> weights, String key, int size) {
        INDArray w = required(weights, key);
        if (w.rank() != 1 || w.length() != size || !w.dataType().isFPType()) {
            throw new IllegalArgumentException("Muse Glimmer weight " + key
                    + " must be a floating vector of length " + size
                    + ", got rank=" + w.rank() + ", len=" + w.length() + ", dtype=" + w.dataType());
        }
    }

    private static void validateWeights(Map<String, INDArray> weights, Layout c) {
        INDArray token = required(weights, "token_embd.weight");
        if (token.rank() != 2 || !token.dataType().isFPType()) {
            throw new IllegalArgumentException(
                    "Muse Glimmer token_embd.weight must be a dense 2-D floating table for gather");
        }
        int vocab = Math.toIntExact(token.size(0));
        matrix(weights, "token_embd.weight", vocab, c.hidden);
        vector(weights, "output_norm.weight", c.hidden);
        if (weights.containsKey("output.weight")) {
            matrix(weights, "output.weight", vocab, c.hidden);
        }

        int qDim = c.heads * c.headDim;
        int kvDim = c.kvHeads * c.headDim;
        for (int l = 0; l < c.layers; l++) {
            String p = "blk." + l + ".";
            vector(weights, p + "attn_norm.weight", c.hidden);
            vector(weights, p + "post_attention_norm.weight", c.hidden);
            vector(weights, p + "ffn_norm.weight", c.hidden);
            vector(weights, p + "post_ffw_norm.weight", c.hidden);

            if (!weights.containsKey(p + "attn_q.weight") && weights.containsKey(p + "attn_qkv.weight")) {
                matrix(weights, p + "attn_qkv.weight", qDim + 2 * kvDim, c.hidden);
            } else {
                matrix(weights, p + "attn_q.weight", qDim, c.hidden);
                matrix(weights, p + "attn_k.weight", kvDim, c.hidden);
                matrix(weights, p + "attn_v.weight", kvDim, c.hidden);
            }
            if (weights.containsKey(p + "attn_q_norm.weight")) {
                vector(weights, p + "attn_q_norm.weight", c.headDim);
            }
            if (weights.containsKey(p + "attn_k_norm.weight")) {
                vector(weights, p + "attn_k_norm.weight", c.headDim);
            }
            matrix(weights, p + "attn_gate.weight", qDim, c.hidden);
            matrix(weights, p + "attn_output.weight", c.hidden, qDim);
            matrix(weights, p + "ffn_gate.weight", c.intermediate, c.hidden);
            matrix(weights, p + "ffn_up.weight", c.intermediate, c.hidden);
            matrix(weights, p + "ffn_down.weight", c.hidden, c.intermediate);
        }
    }

    /** Metadata-only Muse Glimmer layout, validated before graph construction. */
    static final class Layout {
        final int layers;
        final int hidden;
        final int intermediate;
        final int heads;
        final int kvHeads;
        final int headDim;
        final int slidingWindow;
        final int ropeType;
        final double rmsNormEps;
        final double postNormEps;
        final double ropeTheta;
        final double qkScaleFactor;
        final double logitScale;
        final double finalLogitSoftcap;
        final boolean[] isSliding;
        final double[] layerRopeTheta;

        Layout(GGMLMetadata m) {
            if (m == null || m.getArchitecture() == null
                    || !SUPPORTED_VARIANTS.contains(m.getArchitecture().toLowerCase(Locale.ROOT))) {
                throw new IllegalArgumentException(
                        "Expected muse-glimmer architecture, got " + (m == null ? "null" : m.getArchitecture()));
            }
            String arch = m.getArchitecture();
            Map<String, Object> raw = m.getRawMetadata() != null ? m.getRawMetadata() : Map.of();

            layers = positive(m.getNumLayers(), "block_count");
            hidden = positive(m.getHiddenSize(), "embedding_length");
            intermediate = positive(m.getIntermediateSize(), "feed_forward_length");
            heads = positive(m.getNumAttentionHeads(), "attention.head_count");
            kvHeads = m.getNumKVHeads() > 0 ? m.getNumKVHeads() : heads;
            if (heads % kvHeads != 0) {
                throw new IllegalArgumentException(
                        "Muse Glimmer head_count (" + heads + ") must be divisible by head_count_kv (" + kvHeads + ")");
            }

            int keyLen = m.getAttentionKeyLength();
            if (keyLen <= 0) {
                keyLen = intOrDefault(raw, arch, "attention.key_length", 0);
            }
            int valLen = m.getAttentionValueLength();
            if (valLen <= 0) {
                valLen = intOrDefault(raw, arch, "attention.value_length", 0);
            }
            headDim = keyLen > 0 ? keyLen : (hidden / heads);
            if (headDim <= 0 || (headDim & 1) != 0) {
                throw new IllegalArgumentException("Muse Glimmer head_dim must be positive and even, got " + headDim);
            }
            if (valLen > 0 && valLen != headDim) {
                throw new IllegalArgumentException(
                        "Muse Glimmer requires equal key_length (" + headDim + ") and value_length (" + valLen + ")");
            }

            rmsNormEps = doubleOrDefault(raw, arch, "attention.layer_norm_rms_epsilon",
                    m.getLayerNormEpsilon() > 0 ? m.getLayerNormEpsilon() : DEFAULT_RMS_NORM_EPS);
            postNormEps = doubleOrDefault(raw, arch, "post_norm_epsilon", DEFAULT_POST_NORM_EPS);
            slidingWindow = intOrDefault(raw, arch, "attention.sliding_window", DEFAULT_SLIDING_WINDOW);
            qkScaleFactor = doubleOrDefault(raw, arch, "qk_scale_factor", DEFAULT_QK_SCALE_FACTOR);

            double defaultLogitScale = 1.0 / Math.sqrt(hidden / 256.0);
            logitScale = doubleOrDefault(raw, arch, "logit_scale", defaultLogitScale);
            finalLogitSoftcap = doubleOrDefault(raw, arch, "final_logit_softcapping", DEFAULT_FINAL_LOGIT_SOFTCAP);

            double baseTheta = doubleOrDefault(raw, arch, "rope.freq_base",
                    m.getRopeFreqBase() > 0 ? m.getRopeFreqBase() : DEFAULT_ROPE_THETA);
            ropeTheta = doubleOrDefault(raw, arch, "rope.freq_base_swa", baseTheta);

            Object explicitRopeType = lookup(raw, arch, "rope.type");
            if (explicitRopeType instanceof Number) {
                ropeType = ((Number) explicitRopeType).intValue();
            } else {
                // llama.cpp muse-glimmer uses LLAMA_ROPE_TYPE_NORM (adjacent pairs = FusedRoPE type 1).
                ropeType = FusedRoPE.ROPE_TYPE_NEOX;
            }

            isSliding = resolveSlidingPattern(m, raw, arch, layers);
            layerRopeTheta = resolveLayerRopeTheta(raw, arch, layers, isSliding, ropeTheta);
        }

        private static boolean[] resolveSlidingPattern(GGMLMetadata m, Map<String, Object> raw,
                                                       String arch, int layers) {
            Object pat = lookup(raw, arch, "attention.sliding_window_pattern");
            if (pat instanceof boolean[]) {
                boolean[] arr = (boolean[]) pat;
                if (arr.length != layers) {
                    throw new IllegalArgumentException("sliding_window_pattern length " + arr.length
                            + " does not match block_count " + layers);
                }
                return arr.clone();
            }
            if (pat instanceof int[]) {
                int[] arr = (int[]) pat;
                if (arr.length != layers) {
                    throw new IllegalArgumentException("sliding_window_pattern length " + arr.length
                            + " does not match block_count " + layers);
                }
                boolean[] out = new boolean[layers];
                for (int i = 0; i < layers; i++) {
                    out[i] = arr[i] != 0;
                }
                return out;
            }
            if (pat instanceof List<?>) {
                List<?> list = (List<?>) pat;
                if (list.size() != layers) {
                    throw new IllegalArgumentException("sliding_window_pattern length " + list.size()
                            + " does not match block_count " + layers);
                }
                boolean[] out = new boolean[layers];
                for (int i = 0; i < layers; i++) {
                    Object elem = list.get(i);
                    if (elem instanceof Boolean) {
                        out[i] = (Boolean) elem;
                    } else if (elem instanceof Number) {
                        out[i] = ((Number) elem).intValue() != 0;
                    } else if (elem != null) {
                        out[i] = Boolean.parseBoolean(elem.toString());
                    }
                }
                return out;
            }
            if (pat instanceof Number) {
                int period = ((Number) pat).intValue();
                boolean[] out = new boolean[layers];
                for (int i = 0; i < layers; i++) {
                    out[i] = period == 0 || (i % period) < (period - 1);
                }
                return out;
            }

            List<String> layerTypes = m.getLayerTypes();
            if (layerTypes != null && layerTypes.size() == layers) {
                boolean[] out = new boolean[layers];
                for (int i = 0; i < layers; i++) {
                    out[i] = "sliding_attention".equalsIgnoreCase(layerTypes.get(i));
                }
                return out;
            }

            // Default from MuseGlimmerTextConfig: full attention every 4th layer counted backward from last.
            boolean[] out = new boolean[layers];
            for (int i = 0; i < layers; i++) {
                out[i] = ((layers - 1 - i) % DEFAULT_FULL_ATTENTION_INTERVAL) != 0;
            }
            return out;
        }

        private static double[] resolveLayerRopeTheta(Map<String, Object> raw, String arch,
                                                      int layers, boolean[] isSliding, double defaultTheta) {
            Object perLayer = lookup(raw, arch, "rope.layer_theta");
            if (perLayer instanceof double[]) {
                double[] arr = (double[]) perLayer;
                if (arr.length != layers) {
                    throw new IllegalArgumentException("rope.layer_theta length " + arr.length
                            + " does not match block_count " + layers);
                }
                return arr.clone();
            }
            if (perLayer instanceof float[]) {
                float[] arr = (float[]) perLayer;
                if (arr.length != layers) {
                    throw new IllegalArgumentException("rope.layer_theta length " + arr.length
                            + " does not match block_count " + layers);
                }
                double[] out = new double[layers];
                for (int i = 0; i < layers; i++) {
                    out[i] = arr[i];
                }
                return out;
            }
            if (perLayer instanceof List<?>) {
                List<?> list = (List<?>) perLayer;
                if (list.size() != layers) {
                    throw new IllegalArgumentException("rope.layer_theta length " + list.size()
                            + " does not match block_count " + layers);
                }
                double[] out = new double[layers];
                for (int i = 0; i < layers; i++) {
                    Object elem = list.get(i);
                    out[i] = elem instanceof Number ? ((Number) elem).doubleValue() : 0.0;
                }
                return out;
            }

            // llama.cpp muse-glimmer: rope_pattern == is_swa_impl (sliding layers get RoPE, full layers are NoPE).
            double[] out = new double[layers];
            for (int i = 0; i < layers; i++) {
                out[i] = isSliding[i] ? defaultTheta : 0.0;
            }
            return out;
        }

        private static Object lookup(Map<String, Object> raw, String arch, String suffix) {
            if (raw == null || raw.isEmpty()) {
                return null;
            }
            if (arch != null) {
                Object v = raw.get(arch + "." + suffix);
                if (v != null) {
                    return v;
                }
            }
            Object v = raw.get("muse-glimmer." + suffix);
            if (v != null) {
                return v;
            }
            v = raw.get("muse_glimmer." + suffix);
            if (v != null) {
                return v;
            }
            return raw.get(suffix);
        }

        private static int intOrDefault(Map<String, Object> raw, String arch, String suffix, int def) {
            Object v = lookup(raw, arch, suffix);
            return v instanceof Number ? ((Number) v).intValue() : def;
        }

        private static double doubleOrDefault(Map<String, Object> raw, String arch, String suffix, double def) {
            Object v = lookup(raw, arch, suffix);
            return v instanceof Number ? ((Number) v).doubleValue() : def;
        }

        private static int positive(int value, String name) {
            if (value <= 0) {
                throw new IllegalArgumentException("Muse Glimmer requires positive " + name + ", got " + value);
            }
            return value;
        }
    }
}
