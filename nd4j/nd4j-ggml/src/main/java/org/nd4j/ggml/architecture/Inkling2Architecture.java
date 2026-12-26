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
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedElementwiseChain;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Architecture handler for Thinking Machines Lab Inkling-2 ({@code inkling2}, e.g.
 * {@code thinkingmachines/Inkling-2-Small}) and Inkling-2-Loop ({@code inkling2_loop}, e.g.
 * {@code thinkingmachines/Inkling-2-Mini}).
 *
 * <p>Matches llama.cpp {@code src/models/inkling2.cpp} and {@code src/models/inkling2-loop.cpp}:</p>
 * <ul>
 *   <li><b>Normed token embeddings</b>: {@code token_embd.weight} followed by {@code token_embd_norm.weight}.</li>
 *   <li><b>Block Attention Residuals (Block AttnRes)</b>: mixes normalized previous block outputs
 *       and current hidden state with learned query vectors ({@code attn_res_query},
 *       {@code ffn_res_query}, {@code output_res_query}) scaled by {@code 1 / sqrt(n_embd)}.</li>
 *   <li><b>Looped Core with Cross-Pass Message Controller ({@code inkling2_loop})</b>: executes
 *       prelude {@code [0, core_start)}, loops core {@code [core_start, core_end)} for
 *       {@code num_passes} passes (restarting from prelude on pass &gt; 0 and modulating Q/K/V/FFN
 *       inputs via {@code (1 - tanh(forget)) * cur + tanh(gain) * msg} fed from previous pass's
 *       block bank via {@code loop_msg_query}), then coda {@code [core_end, n_phys)}. Each visit
 *       owns independent KV and short-conv cache slots while sharing physical weights.</li>
 *   <li><b>No RoPE — Relative Position Bias + Zero-Sink Softmax + Log-Scaled Positions</b>:
 *       {@code tau = 1 + alpha * log(max(1, (pos + 1) / floor))} on full-attention Q/R, L2 clipping
 *       on Q/K/R, weightless V RMSNorm, per-query sink logit, and exact
 *       {@code exp(s - t) / (1 + sum(exp(s - t)))} softmax.</li>
 *   <li><b>Causal Short Convolutions</b> with residual + {@code 1 / sqrt(k)} scaling on K, V
 *       (with dynamic per-head taps on full layers), attention output, and FFN output.</li>
 *   <li><b>SiTU MoE</b>: sigmoid router with optional {@code ffn_exp_probs_b}, top-k normalized
 *       weights scaled by {@code expert_weights_scale}, and softcapped SiTU activation
 *       {@code beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)}.</li>
 *   <li><b>Final logit softcapping</b> and unpadded vocabulary slicing.</li>
 * </ul>
 */
@Slf4j
public class Inkling2Architecture implements ModelArchitecture {

    private static final String[] CTRL_NAMES = {"q", "k", "v", "ffn"};
    private static final float MASK_FILL = -65504.0f;
    private static final double ATTN_RES_NORM_EPS = 1e-6;
    private static final double ROUTER_NORM_EPS = 1e-20;

    private static final Set<String> SUPPORTED_VARIANTS = Set.of("inkling2", "inkling2_loop", "inkling2-loop");

    @Override
    public String getName() {
        return "inkling2";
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
        return "inkling2.gguf.path";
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
        Layout c = new Layout(metadata);
        List<String> types = new ArrayList<>(c.totalSlots);
        for (int slot = 0; slot < c.totalSlots; slot++) {
            int phys = c.slotToPhys(slot);
            types.add(c.isSwa[phys] ? "sliding_attention" : "full_attention");
        }
        return ArchitectureConfig.builder()
                .numLayers(c.totalSlots)
                .hiddenSize(c.hiddenSize)
                .intermediateSize(c.ffnExp)
                .numAttentionHeads(c.numHeads)
                .numKVHeads(c.numKvHeads)
                .headDim(c.headDim)
                .vocabSize(c.vocabUnpadded)
                .contextLength(metadata.getContextLength())
                .layerNormEpsilon((float) c.normEps)
                .layerTypes(types)
                .numExperts(c.numExperts)
                .numExpertsPerToken(c.numExpertsUsed)
                .expertFeedForwardLength(c.ffnExp)
                .useRmsNorm(true)
                .useSwiGLU(false)
                .useRotaryEmbeddings(false)
                .decoderOnly(true)
                .build();
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        Layout c = new Layout(metadata);
        DataType dtype = options.getTargetDataType();
        if (dtype != DataType.FLOAT && dtype != DataType.HALF && dtype != DataType.BFLOAT16) {
            throw new IllegalArgumentException("Inkling-2 requires FLOAT, HALF, or BFLOAT16 activations, got " + dtype);
        }

        SameDiff sd = SameDiff.create();
        log.info("Building {} graph: physLayers={}, looped={}, core=[{},{})x{}, virtualSlots={}, hidden={}, heads={}, kvHeads={}, headDim={}, experts={}/{}",
                c.isLooped ? "Inkling-2-Loop" : "Inkling-2", c.nPhys, c.isLooped,
                c.coreStart, c.coreEnd, c.numPasses, c.totalSlots,
                c.hiddenSize, c.numHeads, c.numKvHeads, c.headDim, c.numExpertsUsed, c.numExperts);

        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable positionOffset = sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable actualSequenceLength = sd.placeHolder("actual_sequence_length", DataType.INT64);

        SDVariable[] pastKeys = new SDVariable[c.totalSlots];
        SDVariable[] pastValues = new SDVariable[c.totalSlots];
        SDVariable[] pastConvK = new SDVariable[c.totalSlots];
        SDVariable[] pastConvV = new SDVariable[c.totalSlots];
        SDVariable[] pastConvAttn = new SDVariable[c.totalSlots];
        SDVariable[] pastConvFfn = new SDVariable[c.totalSlots];
        for (int slot = 0; slot < c.totalSlots; slot++) {
            pastKeys[slot] = sd.placeHolder("past_key_values." + slot + ".key",
                    dtype, -1, -1, c.numKvHeads, c.headDim);
            pastValues[slot] = sd.placeHolder("past_key_values." + slot + ".value",
                    dtype, -1, -1, c.numKvHeads, c.headDim);
            pastConvK[slot] = sd.placeHolder("past_conv_state." + slot + "_k", dtype, -1, -1, -1);
            pastConvV[slot] = sd.placeHolder("past_conv_state." + slot + "_v", dtype, -1, -1, -1);
            pastConvAttn[slot] = sd.placeHolder("past_conv_state." + slot + "_attn", dtype, -1, -1, -1);
            pastConvFfn[slot] = sd.placeHolder("past_conv_state." + slot + "_ffn", dtype, -1, -1, -1);
        }

        // Token embedding + token_embd_norm
        SDVariable tokenEmbed = weight(sd, weights, "token_embd.weight");
        SDVariable cur = sd.gather(tokenEmbed.dataType() != dtype ? "embedded_storage" : "embedded",
                tokenEmbed, inputIds, 0);
        cur = GGMLDTypePolicy.castTo(cur, "embedded", dtype);
        cur = rmsNorm(sd, "tok_norm", cur, weight(sd, weights, "token_embd_norm.weight"), c.normEps);

        // Log-scaled positions: tau = 1 + alpha * log(max(1, (pos + 1) / floor)), shape [1, S, 1, 1]
        SDVariable seqLen = dim(sd, inputIds, 1);
        SDVariable pos1d = sd.range(sd.constant(0L), seqLen, sd.constant(1L), DataType.INT64)
                .add(positionOffset).castTo(DataType.FLOAT);
        SDVariable tau = pos1d.add(1.0).div((double) c.logScaleFloor);
        tau = sd.math().max(tau, sd.constant(1.0f));
        tau = sd.math().log(tau).mul(c.logScaleAlpha).add(1.0);
        tau = sd.reshape("tau", tau, sd.stack("tau_shape", 0,
                sd.constant(1L), seqLen, sd.constant(1L), sd.constant(1L)));

        List<String> outputNames = new ArrayList<>();
        List<SDVariable> blocks = new ArrayList<>();

        if (!c.isLooped) {
            for (int il = 0; il < c.nPhys; il++) {
                cur = buildLayer(sd, inputIds, cur, il, il, blocks, null, c, weights, dtype,
                        positionOffset, cachePosition, actualSequenceLength, tau,
                        pastKeys[il], pastValues[il], pastConvK[il], pastConvV[il],
                        pastConvAttn[il], pastConvFfn[il], outputNames);
            }
        } else {
            // Prelude: [0, coreStart)
            for (int il = 0; il < c.coreStart; il++) {
                cur = buildLayer(sd, inputIds, cur, il, il, blocks, null, c, weights, dtype,
                        positionOffset, cachePosition, actualSequenceLength, tau,
                        pastKeys[il], pastValues[il], pastConvK[il], pastConvV[il],
                        pastConvAttn[il], pastConvFfn[il], outputNames);
            }
            SDVariable prelude = cur;
            List<SDVariable> preludeBlocks = new ArrayList<>(blocks);
            for (int pass = 0; pass < c.numPasses; pass++) {
                List<SDVariable> bank = null;
                SDVariable bankOut = null;
                if (pass > 0) {
                    int bankFrom = Math.min(blocks.size(), preludeBlocks.size() + 1);
                    bank = new ArrayList<>(blocks.subList(bankFrom, blocks.size()));
                    bankOut = cur;
                    cur = prelude;
                    blocks = new ArrayList<>(preludeBlocks);
                }
                for (int ip = c.coreStart; ip < c.coreEnd; ip++) {
                    int slot = pass == 0 ? ip : c.nPhys + (pass - 1) * (c.coreEnd - c.coreStart) + (ip - c.coreStart);
                    SDVariable messages = null;
                    if (pass > 0) {
                        String msgKey = "blk." + ip + ".loop_msg_query.weight";
                        SDVariable msgQuery = weight(sd, weights, msgKey);
                        messages = mix(sd, inputIds, bank, bankOut, msgQuery, weights, msgKey, c.hiddenSize, "loop_msg_" + slot);
                    }
                    cur = buildLayer(sd, inputIds, cur, slot, ip, blocks, messages, c, weights, dtype,
                            positionOffset, cachePosition, actualSequenceLength, tau,
                            pastKeys[slot], pastValues[slot], pastConvK[slot], pastConvV[slot],
                            pastConvAttn[slot], pastConvFfn[slot], outputNames);
                }
            }
            // Coda: [coreEnd, nPhys)
            for (int il = c.coreEnd; il < c.nPhys; il++) {
                cur = buildLayer(sd, inputIds, cur, il, il, blocks, null, c, weights, dtype,
                        positionOffset, cachePosition, actualSequenceLength, tau,
                        pastKeys[il], pastValues[il], pastConvK[il], pastConvV[il],
                        pastConvAttn[il], pastConvFfn[il], outputNames);
            }
        }

        // Output Block AttnRes + final norm
        cur = mixQuery(sd, mix(sd, inputIds, blocks, cur,
                weight(sd, weights, "output_res_query.weight"), weights, "output_res_query.weight",
                c.hiddenSize, "out_res"), 0, "out_res_0");
        cur = rmsNorm(sd, "final_norm", cur, weight(sd, weights, "output_norm.weight"), c.normEps);

        SDVariable lmHead = weight(sd, weights, "output.weight");
        if (!options.isLastPositionLogitsOnly()) {
            SDVariable rawLogits = QuantizedLinear.matMulFloatOutput(sd, "logits_raw", cur, lmHead,
                    weights, "output.weight", dtype);
            SDVariable capped = softcap(sd, "logits_capped", rawLogits, c.finalLogitSoftcap);
            SDVariable unpadded = sliceVocab(sd, "lm_logits", capped, c.vocabUnpadded, c.vocabPadded);
            outputNames.add(unpadded.name());
        }

        SDVariable batchSize = dim(sd, inputIds, 0);
        SDVariable one = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
        SDVariable actualLast = actualSequenceLength.sub(one);
        SDVariable beginVec = sd.stack("lm_last_begin", 0, zero, actualLast, zero);
        SDVariable sizeVec = sd.stack("lm_last_size", 0, batchSize, one, sd.constant((long) c.hiddenSize));
        SDVariable curLast = sd.slice("hidden_last", cur, beginVec, sizeVec);
        SDVariable rawLast = QuantizedLinear.matMulFloatOutput(sd, "logits_last_raw", curLast, lmHead,
                weights, "output.weight", dtype);
        SDVariable cappedLast = softcap(sd, "logits_last_capped", rawLast, c.finalLogitSoftcap);
        SDVariable unpaddedLast = sliceVocab(sd, "lm_logits_last", cappedLast, c.vocabUnpadded, c.vocabPadded);
        outputNames.add(unpaddedLast.name());

        sd.setOutputs(outputNames);
        return sd;
    }

    private SDVariable buildLayer(SameDiff sd, SDVariable inputIds, SDVariable cur, int slot, int phys,
                                  List<SDVariable> blocks, SDVariable messages, Layout c,
                                  Map<String, INDArray> weights, DataType dtype,
                                  SDVariable positionOffset, SDVariable cachePosition,
                                  SDVariable actualSequenceLength, SDVariable tau,
                                  SDVariable pastKey, SDVariable pastValue,
                                  SDVariable pastConvK, SDVariable pastConvV,
                                  SDVariable pastConvAttn, SDVariable pastConvFfn,
                                  List<String> outputNames) {
        String p = "blk." + phys + ".";
        String tag = String.valueOf(slot);
        boolean isSwa = c.isSwa[phys];

        SDVariable inpSA = cur;
        SDVariable[] inputs = new SDVariable[]{cur, cur, cur};

        if (phys > 0 && weights.containsKey(p + "attn_res_query.weight")) {
            String attnResKey = p + "attn_res_query.weight";
            SDVariable mixed = mix(sd, inputIds, blocks, cur,
                    weight(sd, weights, attnResKey), weights, attnResKey, c.hiddenSize, "attn_res_" + tag);
            if (isSwa) {
                SDVariable m0 = mixQuery(sd, mixed, 0, "attn_res_q_" + tag);
                inputs[0] = m0;
                inputs[1] = m0;
                inputs[2] = m0;
            } else {
                inputs[0] = mixQuery(sd, mixed, 0, "attn_res_q_" + tag);
                inputs[1] = mixQuery(sd, mixed, 1, "attn_res_k_" + tag);
                inputs[2] = mixQuery(sd, mixed, 2, "attn_res_v_" + tag);
            }
        }

        if (messages != null) {
            for (int j = 0; j < 3; j++) {
                SDVariable msg = mixQuery(sd, messages, j, "ctrl_msg_" + CTRL_NAMES[j] + "_" + tag);
                inputs[j] = control(sd, inputs[j], msg, p, CTRL_NAMES[j], weights, dtype, tag);
            }
        }

        if (isSwa && messages != null) {
            SDVariable normW = weight(sd, weights, p + "attn_norm.weight");
            for (int j = 0; j < 3; j++) {
                inputs[j] = rmsNorm(sd, "attn_norm_" + j + "_" + tag, inputs[j], normW, c.normEps);
            }
        } else if (isSwa) {
            inputs[0] = rmsNorm(sd, "attn_norm_" + tag, inputs[0],
                    weight(sd, weights, p + "attn_norm.weight"), c.normEps);
            inputs[1] = inputs[0];
            inputs[2] = inputs[0];
        } else {
            inputs[0] = rmsNorm(sd, "attn_q_inp_norm_" + tag, inputs[0],
                    weight(sd, weights, p + "attn_q_inp_norm.weight"), c.normEps);
            inputs[1] = rmsNorm(sd, "attn_k_inp_norm_" + tag, inputs[1],
                    weight(sd, weights, p + "attn_k_inp_norm.weight"), c.normEps);
            inputs[2] = rmsNorm(sd, "attn_v_inp_norm_" + tag, inputs[2],
                    weight(sd, weights, p + "attn_v_inp_norm.weight"), c.normEps);
        }

        // Self-attention with short convs on K/V, L2 clipping on Q/K/R, weightless V norm, relative bias + zero-sink
        SDVariable qProj = linear(sd, weights, "q_" + tag, inputs[0], p + "attn_q.weight", dtype);
        SDVariable kRaw = linear(sd, weights, "k_raw_" + tag, inputs[1], p + "attn_k.weight", dtype);
        SDVariable vRaw = linear(sd, weights, "v_raw_" + tag, inputs[2], p + "attn_v.weight", dtype);
        SDVariable kDyn = isSwa ? null : linear(sd, weights, "k_conv_dyn_" + tag, inputs[1], p + "attn_k_conv_proj.weight", dtype);
        SDVariable vDyn = isSwa ? null : linear(sd, weights, "v_conv_dyn_" + tag, inputs[2], p + "attn_v_conv_proj.weight", dtype);

        SDVariable kConv = convolve(sd, inputIds, kRaw, weight(sd, weights, p + "attn_k_conv.weight"),
                kDyn, pastConvK, actualSequenceLength, c.nConv, c.numKvHeads,
                c.numKvHeads * c.headDim, tag + "_k", outputNames);
        SDVariable vConv = convolve(sd, inputIds, vRaw, weight(sd, weights, p + "attn_v_conv.weight"),
                vDyn, pastConvV, actualSequenceLength, c.nConv, c.numKvHeads,
                c.numKvHeads * c.headDim, tag + "_v", outputNames);
        SDVariable rRaw = linear(sd, weights, "r_raw_" + tag, inputs[0], p + "attn_rel.weight", dtype);

        SDVariable q = sd.reshape("q_heads_" + tag, qProj, shape(sd, inputIds, c.numHeads, c.headDim));
        SDVariable k = sd.reshape("k_heads_" + tag, kConv, shape(sd, inputIds, c.numKvHeads, c.headDim));
        SDVariable v = sd.reshape("v_heads_raw_" + tag, vConv, shape(sd, inputIds, c.numKvHeads, c.headDim));
        SDVariable r = sd.reshape("r_heads_" + tag, rRaw, shape(sd, inputIds, c.numHeads, c.dRel));

        SDVariable qClipW = cast(weight(sd, weights, p + "attn_q_clip.weight"), DataType.FLOAT)
                .reshape(1, 1, c.numHeads, c.headDim);
        SDVariable rClipW = cast(weight(sd, weights, p + "attn_rel_clip.weight"), DataType.FLOAT)
                .reshape(1, 1, c.numHeads, c.dRel);

        q = l2Clip(sd, q, qClipW, c.qkClip, "q_clip_" + tag);
        k = l2Clip(sd, k, null, c.qkClip, "k_clip_" + tag);
        v = rmsNorm(sd, "v_heads_" + tag, v, null, c.normEps);
        r = l2Clip(sd, r, rClipW, c.relClip, "r_clip_" + tag);

        if (!isSwa) {
            q = cast(q, DataType.FLOAT).mul("q_tau_" + tag, tau);
            r = cast(r, DataType.FLOAT).mul("r_tau_" + tag, tau);
        }

        SDVariable sinks = linear(sd, weights, "sinks_raw_" + tag, inputs[0], p + "attn_sink_proj.weight", DataType.FLOAT);
        sinks = sd.reshape("sinks_" + tag, sinks, shape(sd, inputIds, c.numHeads, 1));

        int extent = isSwa ? c.slidingWindow : c.relExtent;
        String relBiasKey = p + "attn_rel_bias.weight";
        SDVariable attnOut = buildRelativeZeroSinkAttention(sd, inputIds, q, k, v, r, sinks,
                weight(sd, weights, relBiasKey), weights, relBiasKey,
                pastKey, pastValue, positionOffset, cachePosition,
                c.numHeads, c.numKvHeads, c.headDim, c.dRel, extent, isSwa, c.slidingWindow,
                dtype, tag, outputNames);

        // Attention output gate + out_proj + attn_post_conv
        SDVariable gate = sd.nn().sigmoid("attn_gate_sig_" + tag,
                cast(linear(sd, weights, "attn_gate_proj_" + tag, inputs[0], p + "attn_gate.weight", dtype), DataType.FLOAT));
        gate = GGMLDTypePolicy.castTo(gate, "attn_gate_cast_" + tag, attnOut.dataType());
        SDVariable gatedAttn = attnOut.mul("attn_gated_" + tag, gate);
        SDVariable attnProj = linear(sd, weights, "attn_proj_" + tag, gatedAttn, p + "attn_output.weight", dtype);
        cur = convolve(sd, inputIds, attnProj, weight(sd, weights, p + "attn_post_conv.weight"),
                null, pastConvAttn, actualSequenceLength, c.nConv, 1,
                c.hiddenSize, tag + "_attn", outputNames);

        if (phys % c.attnResBlockSize == 0) {
            blocks.add(inpSA);
        } else {
            cur = inpSA.add("post_attn_" + tag, cur);
        }

        SDVariable ffnInp = cur;
        // MoE with Block AttnRes + optional loop controller + SiTU activation + ffn_post_conv
        String ffnResKey = p + "ffn_res_query.weight";
        cur = mixQuery(sd, mix(sd, inputIds, blocks, cur,
                weight(sd, weights, ffnResKey), weights, ffnResKey, c.hiddenSize, "ffn_res_" + tag),
                0, "ffn_res_0_" + tag);
        if (messages != null) {
            SDVariable ffnMsg = mixQuery(sd, messages, 3, "ctrl_msg_ffn_" + tag);
            cur = control(sd, cur, ffnMsg, p, "ffn", weights, dtype, tag);
        }
        cur = rmsNorm(sd, "ffn_norm_" + tag, cur, weight(sd, weights, p + "ffn_norm.weight"), c.normEps);
        cur = buildSituMoeFfn(sd, inputIds, cur, p, c, weights, dtype, tag);
        cur = convolve(sd, inputIds, cur, weight(sd, weights, p + "ffn_post_conv.weight"),
                null, pastConvFfn, actualSequenceLength, c.nConv, 1,
                c.hiddenSize, tag + "_ffn", outputNames);
        return ffnInp.add("layer_out_" + tag, cur);
    }

    /**
     * Exact relative-position bias + zero-sink softmax attention with explicit KV cache concatenation:
     * {@code softmax([score_0 + relBias(dist_0) - sink, ..., score_{Tk-1} + relBias(dist_{Tk-1}) - sink, 0])[:-1] @ V}.
     */
    private SDVariable buildRelativeZeroSinkAttention(SameDiff sd, SDVariable inputIds,
                                                      SDVariable q, SDVariable k, SDVariable v,
                                                      SDVariable r, SDVariable sinks, SDVariable relBiasW,
                                                      Map<String, INDArray> weights, String relBiasKey,
                                                      SDVariable pastKey, SDVariable pastValue,
                                                      SDVariable positionOffset, SDVariable cachePosition,
                                                      int numHeads, int numKvHeads, int headDim, int dRel,
                                                      int extent, boolean isSwa, int swaWindow,
                                                      DataType dtype, String tag, List<String> outputNames) {
        SDVariable batch = dim(sd, inputIds, 0);
        SDVariable tq = dim(sd, inputIds, 1);
        SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));

        // Slice valid prefix [0 .. cachePosition) from past KV caches and append current K/V
        SDVariable kvBegin = sd.stack("kv_begin_" + tag, 0, zero, zero, zero, zero);
        SDVariable kvSize = sd.stack("kv_size_" + tag, 0,
                batch, cachePosition, sd.constant((long) numKvHeads), sd.constant((long) headDim));
        SDVariable pastKSlice = sd.slice("past_k_slice_" + tag, pastKey, kvBegin, kvSize);
        SDVariable pastVSlice = sd.slice("past_v_slice_" + tag, pastValue, kvBegin, kvSize);

        SDVariable kCast = GGMLDTypePolicy.castTo(k, "k_cache_cast_" + tag, dtype);
        SDVariable vCast = GGMLDTypePolicy.castTo(v, "v_cache_cast_" + tag, dtype);
        SDVariable kFull = sd.concat("present_key_values." + tag + ".key", 1, pastKSlice, kCast);
        SDVariable vFull = sd.concat("present_key_values." + tag + ".value", 1, pastVSlice, vCast);
        outputNames.add(kFull.name());
        outputNames.add(vFull.name());

        SDVariable tk = sd.sizeAt("tk_" + tag, kFull, 1);

        // Compute scores in FP32: Q [B, H, Tq, D] @ K_expanded [B, H, D, Tk] * 1/sqrt(D)
        SDVariable qF32 = cast(q, DataType.FLOAT).permute(0, 2, 1, 3); // [B, H, Tq, D]
        SDVariable kF32 = expandKvHeads(sd, cast(kFull, DataType.FLOAT), numHeads, numKvHeads, "k_exp_" + tag)
                .permute(0, 2, 3, 1); // [B, H, D, Tk]
        SDVariable vF32 = expandKvHeads(sd, cast(vFull, DataType.FLOAT), numHeads, numKvHeads, "v_exp_" + tag)
                .permute(0, 2, 1, 3); // [B, H, Tk, D]

        SDVariable scores = sd.linalg().mmul("attn_scores_" + tag, qF32, kF32)
                .mul("attn_scores_scaled_" + tag, 1.0 / Math.sqrt(headDim)); // [B, H, Tq, Tk]

        // Relative-position bias table: R [B, H, Tq, dRel] @ relBiasW^T [dRel, extent] -> [B, H, Tq, extent],
        // then append one zero column for out-of-range positions -> [B, H, Tq, extent + 1].
        SDVariable rPerm = cast(r, DataType.FLOAT).permute(0, 2, 1, 3);
        SDVariable r2d = sd.reshape("rel_r2d_" + tag, rPerm, -1, dRel);
        SDVariable relCore2d = QuantizedLinear.matMulFloatOutput(sd, "rel_table_core_" + tag,
                r2d, relBiasW, weights, relBiasKey, DataType.FLOAT);
        SDVariable relZeroCol = sd.zerosLike("rel_zero_col_" + tag, r2d.get(SDIndex.all(), SDIndex.interval(0, 1)));
        SDVariable relTable2d = sd.concat("rel_table_raw_" + tag, 1, relCore2d, relZeroCol);
        SDVariable relTable = sd.reshape("rel_table_4d_" + tag, relTable2d,
                sd.stack("rel_table_shape_" + tag, 0, batch, sd.constant((long) numHeads), tq, sd.constant((long) (extent + 1))));
        // Subtract per-query sink: sinks [B, Tq, H, 1] -> [B, H, Tq, 1]
        SDVariable sinksPerm = cast(sinks, DataType.FLOAT).permute(0, 2, 1, 3);
        relTable = relTable.sub("rel_table_" + tag, sinksPerm);

        // Relative distance indices: qPos [Tq, 1] - kPos [1, Tk] clamped to [0, extent]
        SDVariable qPos = sd.range(sd.constant(0L), tq, sd.constant(1L), DataType.INT64)
                .add(positionOffset).reshape(-1, 1); // [Tq, 1]
        SDVariable kPos = sd.range(sd.constant(0L), tk, sd.constant(1L), DataType.INT64)
                .reshape(1, -1); // [1, Tk]
        SDVariable rawDist = qPos.sub("raw_dist_" + tag, kPos); // [Tq, Tk]
        SDVariable distClamped = sd.math().min(sd.math().max(rawDist, sd.constant(0L)), sd.constant((long) extent));

        // Gather relTable[..., distClamped]:
        // Flatten relTable to [B * H * Tq, extent + 1], gather per row via linear indices
        SDVariable distFlat = distClamped; // [Tq, Tk]
        SDVariable rowIdx = sd.range(sd.constant(0L), tq, sd.constant(1L), DataType.INT64).reshape(-1, 1);
        SDVariable strideExt = sd.constant((long) (extent + 1));
        SDVariable bhSize = batch.mul((long) numHeads);
        SDVariable bhIdx = sd.range(sd.constant(0L), bhSize, sd.constant(1L), DataType.INT64)
                .reshape(-1, 1, 1);
        SDVariable perTqIdx = rowIdx.mul(strideExt).add(distFlat); // [Tq, Tk]
        SDVariable flatIdx = bhIdx.mul(tq.mul(strideExt)).add(sd.expandDims(perTqIdx, 0)); // [B*H, Tq, Tk]
        SDVariable relTable1d = sd.reshape("rel_table_1d_" + tag, relTable,
                sd.stack("rel_1d_shape_" + tag, 0, bhSize.mul(tq).mul(strideExt)));
        SDVariable gatheredBias = sd.gather("rel_bias_flat_" + tag, relTable1d, flatIdx, 0);
        SDVariable relBias = sd.reshape("rel_bias_" + tag, gatheredBias,
                sd.stack("rel_bias_shape_" + tag, 0, batch, sd.constant((long) numHeads), tq, tk));

        // Causal mask (kPos > qPos -> MASK_FILL) and SWA mask (isSwa && qPos - kPos >= swaWindow -> MASK_FILL)
        SDVariable futureMask = rawDist.lt(0L).castTo(DataType.FLOAT).mul(MASK_FILL);
        SDVariable totalMask = futureMask;
        if (isSwa && swaWindow > 0) {
            SDVariable swaMask = rawDist.gte((long) swaWindow).castTo(DataType.FLOAT).mul(MASK_FILL);
            totalMask = totalMask.add(swaMask);
        }
        SDVariable mask4d = sd.reshape("attn_mask_4d_" + tag, totalMask,
                sd.stack("mask4d_shape_" + tag, 0, sd.constant(1L), sd.constant(1L), tq, tk));

        SDVariable logits = scores.add("attn_logits_rel_" + tag, relBias).add("attn_logits_" + tag, mask4d);

        // Append zero-sink column -> softmax -> drop sink column
        SDVariable zeroCol = sd.zerosLike("sink_zero_" + tag,
                logits.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.interval(0, 1)));
        SDVariable logitsWithSink = sd.concat("attn_logits_sink_" + tag, 3, logits, zeroCol);
        SDVariable probsWithSink = sd.nn().softmax("attn_probs_sink_" + tag, logitsWithSink, -1);
        SDVariable probBegin = sd.stack("prob_begin_" + tag, 0, zero, zero, zero, zero);
        SDVariable probSize = sd.stack("prob_size_" + tag, 0, batch, sd.constant((long) numHeads), tq, tk);
        SDVariable probs = sd.slice("attn_probs_" + tag, probsWithSink, probBegin, probSize);

        // Weighted sum: [B, H, Tq, Tk] @ [B, H, Tk, D] -> [B, H, Tq, D] -> [B, Tq, H * D]
        SDVariable ctx = sd.linalg().mmul("attn_ctx_" + tag, probs, vF32).permute(0, 2, 1, 3);
        SDVariable ctxFlat = sd.reshape("attn_flat_" + tag, ctx, shape(sd, inputIds, numHeads * headDim));
        return GGMLDTypePolicy.castTo(ctxFlat, "attn_flat_cast_" + tag, dtype);
    }

    private static SDVariable expandKvHeads(SameDiff sd, SDVariable kv, int numHeads, int numKvHeads, String name) {
        if (numHeads == numKvHeads) {
            return kv;
        }
        int group = numHeads / numKvHeads;
        SDVariable b = sd.sizeAt(kv, 0);
        SDVariable t = sd.sizeAt(kv, 1);
        SDVariable d = sd.sizeAt(kv, 3);
        SDVariable expanded = sd.expandDims(kv, 3); // [B, T, kvH, 1, D]
        SDVariable[] reps = new SDVariable[group];
        for (int i = 0; i < group; i++) {
            reps[i] = expanded;
        }
        SDVariable tiled = sd.concat(3, reps); // [B, T, kvH, group, D]
        return sd.reshape(name, tiled, sd.stack(name + "_shape", 0, b, t, sd.constant((long) numHeads), d));
    }

    /**
     * Causal short convolution with residual and {@code 1 / sqrt((dynamic ? 2 : 1) * nConv + 1)} scaling,
     * plus optional per-head input-dependent taps on full-attention K and V.
     */
    private static SDVariable convolve(SameDiff sd, SDVariable inputIds, SDVariable cur, SDVariable weight,
                                       SDVariable dynamicProj, SDVariable convStateIn,
                                       SDVariable actualSequenceLength, int nConv, int nHeads,
                                       int channels, String tag, List<String> outputNames) {
        SDVariable[] convRes = sd.nn().causalConv1d(
                new String[]{"conv_static_" + tag, "conv_state_out_" + tag},
                cur, weight, null, convStateIn, actualSequenceLength, 0, 0);
        outputNames.add("conv_state_out_" + tag);
        SDVariable out = convRes[0];

        if (dynamicProj != null) {
            // xPadded = concat([convStateIn.permute(0, 2, 1), cur], axis=1) -> [B, (nConv - 1) + S, channels]
            SDVariable pastSeq = GGMLDTypePolicy.castTo(convStateIn.permute(0, 2, 1), "conv_past_" + tag, cur.dataType());
            SDVariable xPad = sd.concat("conv_xpad_" + tag, 1, pastSeq, cur);
            SDVariable dyn = sd.reshape("conv_dyn_" + tag, dynamicProj, shape(sd, inputIds, nHeads, nConv));
            SDVariable b = dim(sd, inputIds, 0);
            SDVariable s = dim(sd, inputIds, 1);
            SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
            int headWidth = channels / nHeads;
            for (int lag = 0; lag < nConv; lag++) {
                SDVariable begin = sd.stack("conv_lag_b_" + lag + "_" + tag, 0,
                        zero, sd.constant((long) (nConv - 1 - lag)), zero);
                SDVariable size = sd.stack("conv_lag_s_" + lag + "_" + tag, 0,
                        b, s, sd.constant((long) channels));
                SDVariable win = sd.slice("conv_win_" + lag + "_" + tag, xPad, begin, size);
                win = sd.reshape("conv_win_h_" + lag + "_" + tag, win, shape(sd, inputIds, nHeads, headWidth));
                SDVariable tap = dyn.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.interval(lag, lag + 1));
                SDVariable term = sd.reshape("conv_dyn_term_" + lag + "_" + tag,
                        win.mul(GGMLDTypePolicy.castTo(tap, "conv_tap_c_" + lag + "_" + tag, win.dataType())),
                        shape(sd, inputIds, channels));
                out = out.add("conv_dyn_acc_" + lag + "_" + tag, term);
            }
        }

        double invScale = 1.0 / Math.sqrt(((dynamicProj != null ? 2 : 1) * nConv) + 1.0);
        return cur.add("conv_res_" + tag, out).mul("conv_out_" + tag, invScale);
    }

    /**
     * Block AttnRes depth mixing: {@code softmax(states @ query / sqrt(D)) @ states}, returning {@code [B, S, nQ, D]}.
     */
    private static SDVariable mix(SameDiff sd, SDVariable inputIds, List<SDVariable> blocks, SDVariable cur,
                                  SDVariable queryWeight, Map<String, INDArray> weights, String queryKey,
                                  int hiddenSize, String tag) {
        int m = blocks.size() + 1;
        SDVariable[] normed = new SDVariable[m];
        for (int i = 0; i < blocks.size(); i++) {
            normed[i] = rmsNorm(sd, tag + "_b" + i, blocks.get(i), null, ATTN_RES_NORM_EPS);
        }
        normed[m - 1] = rmsNorm(sd, tag + "_cur", cur, null, ATTN_RES_NORM_EPS);
        SDVariable states = sd.stack(tag + "_states", 2, normed); // [B, S, M, D]
        SDVariable statesF32 = cast(states, DataType.FLOAT);

        // queryWeight: [nQ, D] (2-D dense or packed quantized) or [D] (1-D dense)
        SDVariable states2d = sd.reshape(tag + "_states_2d", statesF32, -1, hiddenSize);
        INDArray rawQ = weights.get(queryKey);
        boolean is1d = !weights.containsKey(queryKey + ".__q__") && rawQ != null && rawQ.rank() == 1;
        int nQ;
        SDVariable scores2d;
        if (is1d) {
            nQ = 1;
            SDVariable qMat = cast(queryWeight, DataType.FLOAT).reshape(hiddenSize, 1);
            scores2d = sd.mmul(tag + "_scores_2d", states2d, qMat)
                    .mul(tag + "_scores_scaled", 1.0 / Math.sqrt(hiddenSize));
        } else {
            nQ = QuantizedLinear.logicalOutputDim(weights, queryKey, rawQ);
            scores2d = QuantizedLinear.matMulFloatOutput(sd, tag + "_scores_2d",
                    states2d, queryWeight, weights, queryKey, DataType.FLOAT)
                    .mul(tag + "_scores_scaled", 1.0 / Math.sqrt(hiddenSize));
        }
        SDVariable scores = sd.reshape(tag + "_scores", scores2d,
                sd.stack(tag + "_scores_shape", 0,
                        dim(sd, inputIds, 0), dim(sd, inputIds, 1),
                        sd.constant((long) m), sd.constant((long) nQ))); // [B, S, M, nQ]
        SDVariable attnW = sd.nn().softmax(tag + "_weights", scores, 2); // [B, S, M, nQ]
        // [B, S, nQ, M] @ [B, S, M, D] -> [B, S, nQ, D]
        SDVariable mixed = sd.linalg().mmul(tag + "_mixed_f32", attnW.permute(0, 1, 3, 2), statesF32);
        return GGMLDTypePolicy.castTo(mixed, tag + "_mixed", cur.dataType());
    }

    private static SDVariable mixQuery(SameDiff sd, SDVariable mixed, int queryIndex, String name) {
        SDVariable slice = mixed.get(SDIndex.all(), SDIndex.all(), SDIndex.point(queryIndex), SDIndex.all());
        return sd.updateVariableNameAndReference(slice, name);
    }

    /**
     * Cross-pass message controller: {@code (1 - tanh(forget)) * cur + tanh(gain) * message}.
     */
    private static SDVariable control(SameDiff sd, SDVariable cur, SDVariable message,
                                      String physPrefix, String ctrlName,
                                      Map<String, INDArray> weights, DataType dtype, String tag) {
        String cTag = "ctrl_" + ctrlName + "_" + tag;
        SDVariable curNorm = rmsNorm(sd, cTag + "_cur_norm", cur, null, ATTN_RES_NORM_EPS);
        SDVariable msgNorm = rmsNorm(sd, cTag + "_msg_norm", message, null, ATTN_RES_NORM_EPS);
        SDVariable cat = sd.concat(cTag + "_cat", 2, curNorm, msgNorm);

        String downKey = physPrefix + "loop_" + ctrlName + "_ctrl_down.weight";
        String gainKey = physPrefix + "loop_" + ctrlName + "_ctrl_gain.weight";
        String forgetKey = physPrefix + "loop_" + ctrlName + "_ctrl_forget.weight";

        SDVariable gate = linear(sd, weights, cTag + "_down", cat, downKey, dtype);
        SDVariable gain = sd.math().tanh(cTag + "_gain",
                cast(linear(sd, weights, cTag + "_gain_proj", gate, gainKey, dtype), DataType.FLOAT));
        SDVariable forget = sd.math().tanh(cTag + "_forget",
                cast(linear(sd, weights, cTag + "_forget_proj", gate, forgetKey, dtype), DataType.FLOAT));

        gain = GGMLDTypePolicy.castTo(gain, cTag + "_gain_cast", cur.dataType());
        forget = GGMLDTypePolicy.castTo(forget, cTag + "_forget_cast", cur.dataType());

        return cur.sub(cur.mul(forget)).add(cTag + "_out", message.mul(gain));
    }

    /** L2 row clipping: {@code x * min(1, threshold / ||x||_2)} after optional per-channel scale. */
    private static SDVariable l2Clip(SameDiff sd, SDVariable x, SDVariable scale, double threshold, String name) {
        SDVariable cur = cast(x, DataType.FLOAT);
        if (scale != null) {
            cur = cur.mul(name + "_scale", scale);
        }
        SDVariable norm = sd.math().sqrt(cur.mul(cur).sum(true, -1).add(1e-12));
        SDVariable denom = sd.math().max(norm, sd.constant((float) threshold));
        SDVariable clipped = cur.mul(sd.constant((float) threshold).div(denom));
        return sd.updateVariableNameAndReference(GGMLDTypePolicy.castTo(clipped, name + "_cast", x.dataType()), name);
    }

    /**
     * Routed MoE with sigmoid gating, optional bias, top-k normalization * scale, and softcapped SiTU activation:
     * {@code situ(gate, up) = beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)}.
     */
    private static SDVariable buildSituMoeFfn(SameDiff sd, SDVariable inputIds, SDVariable x, String p,
                                              Layout c, Map<String, INDArray> weights, DataType dtype, String tag) {
        int nExp = c.numExperts;
        int topK = c.numExpertsUsed;
        int ffnExp = c.ffnExp;
        int hidden = c.hiddenSize;

        SDVariable routerLogits = linear(sd, weights, "moe_router_" + tag, x, p + "ffn_gate_inp.weight", DataType.FLOAT);
        SDVariable probs = sd.nn().sigmoid("moe_probs_" + tag, routerLogits); // [B, S, nExp]
        SDVariable routingScores = probs;
        if (weights.containsKey(p + "ffn_exp_probs_b.bias")) {
            routingScores = probs.add("moe_scores_bias_" + tag,
                    cast(weight(sd, weights, p + "ffn_exp_probs_b.bias"), DataType.FLOAT));
        } else if (weights.containsKey(p + "ffn_exp_probs_b.weight")) {
            routingScores = probs.add("moe_scores_bias_" + tag,
                    cast(weight(sd, weights, p + "ffn_exp_probs_b.weight"), DataType.FLOAT));
        }

        // Flatten tokens [N, H] where N = B * S
        SDVariable xFlat = sd.reshape("moe_x_flat_" + tag, cast(x, DataType.FLOAT), -1, hidden);
        SDVariable probsFlat = sd.reshape("moe_probs_flat_" + tag, probs, -1, nExp);
        SDVariable scoresFlat = sd.reshape("moe_scores_flat_" + tag, routingScores, -1, nExp);

        SDVariable[] topkOut = sd.nn().topK(scoresFlat, (double) topK, true);
        SDVariable topkIdx = topkOut[1].castTo(DataType.INT64); // [N, topK]

        // Gather unbiased sigmoid probabilities for selected experts and normalize
        SDVariable nTokens = sd.sizeAt(xFlat, 0);
        SDVariable tokIdx = sd.range(sd.constant(0L), nTokens, sd.constant(1L), DataType.INT64).reshape(-1, 1);
        SDVariable flatGatherIdx = tokIdx.mul((long) nExp).add(topkIdx); // [N, topK]
        SDVariable probs1d = sd.reshape(probsFlat, -1);
        SDVariable selW = sd.gather("moe_sel_w_" + tag, probs1d, flatGatherIdx, 0); // [N, topK]
        SDVariable wSum = selW.sum(true, -1).add(ROUTER_NORM_EPS);
        selW = selW.div(wSum).mul(c.expertWeightsScale); // [N, topK]

        // Load stacked expert weights (supports fused ffn_gate_up_exps or separate ffn_gate_exps / ffn_up_exps)
        boolean hasFused = weights.containsKey(p + "ffn_gate_up_exps.weight");
        SDVariable wGateUp = hasFused ? cast(weight(sd, weights, p + "ffn_gate_up_exps.weight"), DataType.FLOAT) : null;
        SDVariable wGate = hasFused ? null : cast(weight(sd, weights, p + "ffn_gate_exps.weight"), DataType.FLOAT);
        SDVariable wUp = hasFused ? null : cast(weight(sd, weights, p + "ffn_up_exps.weight"), DataType.FLOAT);
        SDVariable wDown = cast(weight(sd, weights, p + "ffn_down_exps.weight"), DataType.FLOAT);

        // Compute top-k selected experts: gather [N, topK, ...] weights per token
        SDVariable xRow = sd.expandDims(xFlat, 1); // [N, 1, H]
        SDVariable accum = null;
        for (int k = 0; k < topK; k++) {
            SDVariable eIdx = topkIdx.get(SDIndex.all(), SDIndex.point(k)); // [N]
            SDVariable gateVal;
            SDVariable upVal;
            if (hasFused) {
                SDVariable guW = sd.gather("moe_gu_k" + k + "_" + tag, wGateUp, eIdx, 0); // [N, 2*ffnExp, H]
                SDVariable gu = sd.linalg().mmul("moe_gu_mm_k" + k + "_" + tag, xRow, guW.permute(0, 2, 1)); // [N, 1, 2*ffnExp]
                gateVal = gu.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, ffnExp));
                upVal = gu.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(ffnExp, 2 * ffnExp));
            } else {
                SDVariable gW = sd.gather("moe_g_k" + k + "_" + tag, wGate, eIdx, 0); // [N, ffnExp, H]
                SDVariable uW = sd.gather("moe_u_k" + k + "_" + tag, wUp, eIdx, 0);   // [N, ffnExp, H]
                gateVal = sd.linalg().mmul("moe_g_mm_k" + k + "_" + tag, xRow, gW.permute(0, 2, 1));
                upVal = sd.linalg().mmul("moe_u_mm_k" + k + "_" + tag, xRow, uW.permute(0, 2, 1));
            }
            // situ(gate, up) = beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)
            SDVariable gCap = sd.math().tanh(gateVal.div(c.situBeta)).mul(c.situBeta);
            SDVariable uCap = sd.math().tanh(upVal.div(c.situLinearBeta)).mul(c.situLinearBeta);
            SDVariable act = gCap.mul(sd.nn().sigmoid(gateVal)).mul(uCap); // [N, 1, ffnExp]

            SDVariable dW = sd.gather("moe_d_k" + k + "_" + tag, wDown, eIdx, 0); // [N, H, ffnExp]
            SDVariable expOut = sd.linalg().mmul("moe_d_mm_k" + k + "_" + tag, act, dW.permute(0, 2, 1)); // [N, 1, H]
            expOut = sd.squeeze(expOut, 1); // [N, H]

            SDVariable wK = selW.get(SDIndex.all(), SDIndex.interval(k, k + 1)); // [N, 1]
            SDVariable weighted = expOut.mul(wK);
            accum = accum == null ? weighted : accum.add(weighted);
        }

        SDVariable reshaped = sd.reshape("moe_out_" + tag, accum, shape(sd, inputIds, hidden));
        return GGMLDTypePolicy.castTo(reshaped, "moe_out_cast_" + tag, dtype);
    }

    private static SDVariable softcap(SameDiff sd, String name, SDVariable logits, double cap) {
        if (cap > 0.0) {
            SDVariable c = sd.constant(name + "_cap", (float) cap);
            return sd.nn().fusedElementwiseChain(name, logits, new SDVariable[]{c, c},
                    new int[]{FusedElementwiseChain.OP_DIV, FusedElementwiseChain.OP_TANH, FusedElementwiseChain.OP_MUL});
        }
        return sd.identity(name, logits);
    }

    private static SDVariable sliceVocab(SameDiff sd, String name, SDVariable logits, int unpadded, int padded) {
        if (unpadded > 0 && unpadded < padded) {
            SDVariable sliced = logits.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, unpadded));
            return sd.updateVariableNameAndReference(sliced, name);
        }
        return sd.identity(name, logits);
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
            throw new IllegalArgumentException("Missing required Inkling-2 weight: " + key);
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
        patterns.put("token_embd_norm.weight", "model.embed_norm.weight");
        patterns.put("output_norm.weight", "model.norm.weight");
        patterns.put("output_res_query.weight", "model.output_res_query.weight");
        patterns.put("output.weight", "lm_head.weight");
        patterns.put("blk.{layer}.attn_q.weight", "model.layers.{layer}.self_attn.q_proj.weight");
        patterns.put("blk.{layer}.attn_k.weight", "model.layers.{layer}.self_attn.k_proj.weight");
        patterns.put("blk.{layer}.attn_v.weight", "model.layers.{layer}.self_attn.v_proj.weight");
        patterns.put("blk.{layer}.attn_output.weight", "model.layers.{layer}.self_attn.o_proj.weight");
        patterns.put("blk.{layer}.attn_gate.weight", "model.layers.{layer}.self_attn.gate_proj.weight");
        patterns.put("blk.{layer}.loop_msg_query.weight", "model.layers.{layer}.loop_msg_query.weight");
        return patterns;
    }

    private static final class Layout {
        final boolean isLooped;
        final int nPhys;
        final int coreStart;
        final int coreEnd;
        final int numPasses;
        final int gateRank;
        final boolean varying;
        final int totalSlots;
        final int hiddenSize;
        final int numHeads;
        final int numKvHeads;
        final int headDim;
        final int dRel;
        final int relExtent;
        final int slidingWindow;
        final int attnResBlockSize;
        final int nConv;
        final int logScaleFloor;
        final int vocabPadded;
        final int vocabUnpadded;
        final int numExperts;
        final int numExpertsUsed;
        final int ffnExp;
        final double normEps;
        final double qkClip;
        final double relClip;
        final double logScaleAlpha;
        final double situBeta;
        final double situLinearBeta;
        final double expertWeightsScale;
        final double finalLogitSoftcap;
        final boolean[] isSwa;

        Layout(GGMLMetadata metadata) {
            if (metadata == null) {
                throw new IllegalArgumentException("Inkling-2 requires non-null metadata");
            }
            Map<String, Object> raw = metadata.getRawMetadata() != null ? metadata.getRawMetadata() : Map.of();
            String arch = metadata.getArchitecture() != null
                    ? metadata.getArchitecture().toLowerCase(Locale.ROOT)
                    : "inkling2";
            this.isLooped = arch.contains("loop");
            this.nPhys = metadata.getNumLayers();
            this.hiddenSize = metadata.getHiddenSize();
            this.numHeads = metadata.getNumAttentionHeads();
            this.numKvHeads = metadata.getNumKVHeads() > 0 ? metadata.getNumKVHeads() : numHeads;
            int explicitHeadDim = metadata.getAttentionKeyLength();
            this.headDim = explicitHeadDim > 0 ? explicitHeadDim : (hiddenSize / numHeads);
            this.normEps = metadata.getLayerNormEpsilon() > 0 ? metadata.getLayerNormEpsilon() : 1e-6;

            this.dRel = getInt(raw, arch, "attention.relative_length", 16);
            this.relExtent = getInt(raw, arch, "attention.relative_extent", 1024);
            this.slidingWindow = getInt(raw, arch, "attention.sliding_window", 1024);
            this.attnResBlockSize = getInt(raw, arch, "attn_res.block_size", 6);
            this.nConv = getInt(raw, arch, "shortconv.l_cache", 4);
            this.logScaleFloor = getInt(raw, arch, "attention.log_scale_floor", 8192);
            this.logScaleAlpha = getDouble(raw, arch, "attention.log_scale_alpha", 0.1);
            this.qkClip = getDouble(raw, arch, "attention.qk_clip", 22.627416997969522);
            this.relClip = getDouble(raw, arch, "attention.relative_clip", 8.0);
            this.situBeta = getDouble(raw, arch, "activation.situ_beta", 4.0);
            this.situLinearBeta = getDouble(raw, arch, "activation.situ_linear_beta", 25.0);
            this.expertWeightsScale = getDouble(raw, arch, "expert_weights_scale", 8.0);
            this.finalLogitSoftcap = getDouble(raw, arch, "final_logit_softcapping", 30.0);

            int declaredVocab = getInt(raw, arch, "vocab_size", metadata.getVocabSize());
            this.vocabPadded = declaredVocab > 0 ? declaredVocab : metadata.getVocabSize();
            this.vocabUnpadded = getInt(raw, arch, "vocab_size_unpadded", vocabPadded);
            if (vocabUnpadded <= 0 || vocabUnpadded > vocabPadded) {
                throw new IllegalArgumentException("Inkling-2 invalid vocab sizes: " + vocabUnpadded + " / " + vocabPadded);
            }

            this.numExperts = metadata.getExpertCount() > 0
                    ? metadata.getExpertCount()
                    : getInt(raw, arch, "expert_count", 1);
            this.numExpertsUsed = metadata.getExpertUsedCount() > 0
                    ? metadata.getExpertUsedCount()
                    : getInt(raw, arch, "expert_used_count", 1);
            this.ffnExp = metadata.getExpertFeedForwardLength() > 0
                    ? metadata.getExpertFeedForwardLength()
                    : (metadata.getIntermediateSize() > 0
                            ? metadata.getIntermediateSize()
                            : getInt(raw, arch, "expert_feed_forward_length", hiddenSize));

            if (nPhys <= 0 || hiddenSize <= 0 || numHeads <= 0 || numKvHeads <= 0 || numHeads % numKvHeads != 0
                    || attnResBlockSize <= 0 || nConv < 2 || dRel <= 0 || relExtent <= 0 || slidingWindow <= 0
                    || numExpertsUsed <= 0 || numExpertsUsed > numExperts) {
                throw new IllegalArgumentException("Invalid Inkling-2 dimensions or parameters");
            }

            this.isSwa = readSwaPattern(raw, arch, nPhys);

            if (isLooped) {
                this.coreStart = getInt(raw, arch, "loop.start", 0);
                this.coreEnd = getInt(raw, arch, "loop.end", 0);
                this.numPasses = getInt(raw, arch, "loop.count", 0);
                this.gateRank = getInt(raw, arch, "loop.gate_rank", 0);
                Object rawVarying = getRaw(raw, arch, "loop.varying");
                this.varying = rawVarying instanceof Boolean && (Boolean) rawVarying;
                if (numPasses < (varying ? 1 : 2) || gateRank <= 0 || coreStart <= 0 || coreStart >= coreEnd
                        || coreEnd > nPhys || coreStart % attnResBlockSize != 0 || coreEnd % attnResBlockSize != 0) {
                    throw new IllegalArgumentException("Invalid inkling2_loop config: core=[" + coreStart + ","
                            + coreEnd + "), passes=" + numPasses + ", gateRank=" + gateRank
                            + ", block=" + attnResBlockSize + ", nPhys=" + nPhys);
                }
                this.totalSlots = nPhys + (numPasses - 1) * (coreEnd - coreStart);
            } else {
                this.coreStart = 0;
                this.coreEnd = 0;
                this.numPasses = 1;
                this.gateRank = 0;
                this.varying = false;
                this.totalSlots = nPhys;
            }
        }

        int slotToPhys(int slot) {
            return slot < nPhys ? slot : coreStart + ((slot - nPhys) % (coreEnd - coreStart));
        }

        private static Object getRaw(Map<String, Object> raw, String arch, String suffix) {
            Object v = raw.get(arch + "." + suffix);
            if (v != null) {
                return v;
            }
            v = raw.get("inkling2_loop." + suffix);
            if (v != null) {
                return v;
            }
            return raw.get("inkling2." + suffix);
        }

        private static int getInt(Map<String, Object> raw, String arch, String suffix, int def) {
            Object v = getRaw(raw, arch, suffix);
            return v instanceof Number ? ((Number) v).intValue() : def;
        }

        private static double getDouble(Map<String, Object> raw, String arch, String suffix, double def) {
            Object v = getRaw(raw, arch, suffix);
            return v instanceof Number ? ((Number) v).doubleValue() : def;
        }

        private static boolean[] readSwaPattern(Map<String, Object> raw, String arch, int nPhys) {
            Object pat = getRaw(raw, arch, "attention.sliding_window_pattern");
            boolean[] out = new boolean[nPhys];
            if (pat instanceof boolean[]) {
                boolean[] arr = (boolean[]) pat;
                if (arr.length != nPhys) {
                    throw new IllegalArgumentException("Inkling-2 sliding_window_pattern length mismatch");
                }
                System.arraycopy(arr, 0, out, 0, nPhys);
                return out;
            }
            if (pat instanceof List) {
                List<?> list = (List<?>) pat;
                if (list.size() != nPhys) {
                    throw new IllegalArgumentException("Inkling-2 sliding_window_pattern length mismatch");
                }
                for (int i = 0; i < nPhys; i++) {
                    Object entry = list.get(i);
                    out[i] = entry instanceof Boolean ? (Boolean) entry
                            : (entry instanceof Number && ((Number) entry).intValue() != 0);
                }
                return out;
            }
            // Default: every 6th layer (5, 11, 17, 23) is full attention, others SWA
            for (int i = 0; i < nPhys; i++) {
                out[i] = ((i + 1) % 6 != 0);
            }
            return out;
        }
    }
}
