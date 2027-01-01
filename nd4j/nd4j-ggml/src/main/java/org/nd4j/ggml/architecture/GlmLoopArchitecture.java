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
 * Architecture handler for GLM-Loop ({@code zai-org/GLM-5.4}, GGUF {@code glm-loop} / HF {@code glm_loop},
 * {@code GlmLoopForConditionalGeneration}).
 *
 * <p>Matches llama.cpp {@code LLM_ARCH_GLM_LOOP} in {@code src/models/glm-dsa.cpp}:</p>
 * <ul>
 *   <li><b>MLA + Lightning Indexer DSA</b>: compressed latent KV attention ({@code q_lora_rank},
 *       {@code kv_lora_rank}, absorbed {@code attn_k_b}/{@code attn_v_b}) gated by a Walsh-Hadamard
 *       Lightning Indexer on {@code full} indexer layers and reused across {@code shared} layers.</li>
 *   <li><b>2-cycle Looped Core with Sliding-Window Second Pass</b>: executes prelude
 *       {@code [0, loop_start)}, pass 1 {@code [loop_start, loop_end)} storing DSA top-k masks and
 *       base MLA caches, pass 2 over the SAME physical weights {@code [loop_start, loop_end)}
 *       combining pass-1 indexed keys and pass-2 sliding-window keys ({@code loop_swa_window})
 *       under one joint softmax, then coda {@code [loop_end, n_phys)}.</li>
 *   <li><b>Learned Loop Boundary Gates</b>: {@code loop_gate_0} (cycle 0) and {@code loop_gate_1}
 *       (cycle 1) compute {@code beta = sigmoid(rmsNorm(cycle_input) @ W + b)} and blend
 *       {@code cycle_input + (cur - cycle_input) * beta} at each cycle boundary.</li>
 *   <li><b>Dense-then-MoE FFN</b>: leading dense SwiGLU blocks ({@code first_k_dense_replace})
 *       followed by routed MoE + optional shared expert.</li>
 * </ul>
 */
@Slf4j
public class GlmLoopArchitecture implements ModelArchitecture {

    private static final float MASK_FILL = -65504.0f;
    private static final double ROUTER_NORM_EPS = 1e-20;
    private static final Set<String> SUPPORTED_VARIANTS = Set.of(
            "glm-loop", "glm_loop", "glm-dsa", "glm_dsa", "glm_moe_dsa",
            "xing4_1_flash", "xing4-1-flash", "xing41flash");

    @Override
    public String getName() {
        return "glm-loop";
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
        return "glm_loop.gguf.path";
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
        Layout c = new Layout(metadata, null);
        List<String> types = new ArrayList<>(c.totalSlots);
        for (int slot = 0; slot < c.totalSlots; slot++) {
            types.add(c.hasLoop && slot >= c.nPhys ? "sliding_attention" : "full_attention");
        }
        return ArchitectureConfig.builder()
                .numLayers(c.totalSlots)
                .hiddenSize(c.hiddenSize)
                .intermediateSize(c.intermediateSize)
                .numAttentionHeads(c.numHeads)
                .numKVHeads(1)
                .headDim(c.kvLoraRank + c.qkRopeHeadDim)
                .ropeDimensionCount(c.qkRopeHeadDim)
                .vocabSize(metadata.getVocabSize())
                .contextLength(metadata.getContextLength())
                .layerNormEpsilon((float) c.normEps)
                .ropeFreqBase((float) c.ropeTheta)
                .ropeType(c.ropeType)
                .layerTypes(types)
                .numExperts(c.numExperts)
                .numExpertsPerToken(c.numExpertsUsed)
                .expertFeedForwardLength(c.ffnExp)
                .useRmsNorm(true)
                .useSwiGLU(true)
                .useRotaryEmbeddings(true)
                .decoderOnly(true)
                .build();
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        Layout c = new Layout(metadata, weights);
        DataType dtype = options.getTargetDataType();
        if (dtype != DataType.FLOAT && dtype != DataType.HALF && dtype != DataType.BFLOAT16) {
            throw new IllegalArgumentException("GLM-DSA/GLM-Loop requires FLOAT, HALF, or BFLOAT16 activations, got " + dtype);
        }

        SameDiff sd = SameDiff.create();
        log.info("Building {} graph: physLayers={}, hasLoop={}, loop=[{},{})x{}, totalSlots={}, swa={}, hidden={}, heads={}, kvLora={}, qLora={}, idxHeads={}, idxDim={}, topK={}",
                c.hasLoop ? "GLM-Loop" : "GLM-DSA", c.nPhys, c.hasLoop, c.loopStart, c.loopEnd, c.loopCount,
                c.totalSlots, c.swaWindow, c.hiddenSize, c.numHeads, c.kvLoraRank, c.qLoraRank,
                c.idxHeads, c.idxHeadDim, c.idxTopK);

        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable positionOffset = sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable actualSequenceLength = sd.placeHolder("actual_sequence_length", DataType.INT64);

        int mlaCacheWidth = c.kvLoraRank + c.qkRopeHeadDim;
        SDVariable[] pastMlaK = new SDVariable[c.totalSlots];
        for (int slot = 0; slot < c.totalSlots; slot++) {
            pastMlaK[slot] = sd.placeHolder("past_key_values." + slot + ".key",
                    dtype, -1, -1, 1, mlaCacheWidth);
        }
        Map<Integer, SDVariable> pastIdxK = new LinkedHashMap<>();
        for (int phys = 0; phys < c.nPhys; phys++) {
            if (c.isIndexerFull[phys]) {
                pastIdxK.put(phys, sd.placeHolder("past_indexer_k." + phys,
                        dtype, -1, -1, 1, c.idxHeadDim));
            }
        }

        SDVariable hadamard = c.useIndexerHadamard
                ? sd.constant("glm_loop_hadamard", buildNormalizedHadamard(c.idxHeadDim))
                : null;

        SDVariable tokenEmbed = weight(sd, weights, "token_embd.weight");
        SDVariable inpL = sd.gather(tokenEmbed.dataType() != dtype ? "embedded_storage" : "embedded",
                tokenEmbed, inputIds, 0);
        inpL = GGMLDTypePolicy.castTo(inpL, "embedded", dtype);

        int width = c.hasLoop ? (c.loopEnd - c.loopStart) : 0;
        SDVariable[] loopTopKMasks = new SDVariable[width];
        SDVariable[] pass1BaseK = new SDVariable[width];
        SDVariable prevTopKMask = null;
        SDVariable cycleInput = null;
        SDVariable beta = null;

        List<String> outputNames = new ArrayList<>();

        for (int visit = 0; visit < c.totalSlots; visit++) {
            boolean second = c.hasLoop && visit >= c.loopEnd && visit < c.loopEnd + width;
            int phys = !c.hasLoop ? visit
                    : (second ? (c.loopStart + (visit - c.loopEnd))
                    : (visit < c.loopEnd ? visit : visit - width));
            int slot = second ? (c.nPhys + (visit - c.loopEnd)) : phys;
            String p = "blk." + phys + ".";
            String tag = String.valueOf(visit);

            if (c.hasLoop && (visit == c.loopStart || visit == c.loopEnd)) {
                int cycle = second ? 1 : 0;
                cycleInput = inpL;
                SDVariable gateNorm = rmsNorm(sd, "loop_gate_norm_" + cycle, cycleInput, null, Math.ulp(1.0f));
                String gateKey = "loop_gate_" + cycle + ".weight";
                String gateBiasKey = "loop_gate_" + cycle + ".bias";
                SDVariable gateLogit = linear(sd, weights, "loop_gate_mm_" + cycle, gateNorm, gateKey, DataType.FLOAT);
                if (weights.containsKey(gateBiasKey)) {
                    gateLogit = gateLogit.add("loop_gate_add_" + cycle,
                            cast(weight(sd, weights, gateBiasKey), DataType.FLOAT));
                }
                beta = sd.nn().sigmoid("loop_beta_" + cycle, gateLogit);
                beta = GGMLDTypePolicy.castTo(beta, "loop_beta_cast_" + cycle, inpL.dataType());
            }

            SDVariable inpSA = inpL;
            SDVariable cur = rmsNorm(sd, "attn_norm_" + tag, inpL, weight(sd, weights, p + "attn_norm.weight"), c.normEps);

            // Q low-rank projection + norm
            SDVariable qr = linear(sd, weights, "qr_proj_" + tag, cur, p + "attn_q_a.weight", dtype);
            qr = rmsNorm(sd, "qr_norm_" + tag, qr, weight(sd, weights, p + "attn_q_a_norm.weight"), c.normEps);

            // Lightning Indexer DSA top-k mask
            SDVariable topKMask;
            if (second) {
                topKMask = loopTopKMasks[visit - c.loopEnd];
            } else if (c.isIndexerFull[phys]) {
                topKMask = buildLightningIndexerMask(sd, inputIds, cur, qr, p, phys, tag, c, weights,
                        dtype, positionOffset, cachePosition, hadamard, pastIdxK.get(phys), outputNames);
                prevTopKMask = topKMask;
            } else {
                if (prevTopKMask == null) {
                    throw new IllegalStateException("GLM-DSA/Loop shared indexer layer " + phys + " has no preceding full indexer layer");
                }
                topKMask = prevTopKMask;
            }
            if (c.hasLoop && visit >= c.loopStart && visit < c.loopEnd) {
                loopTopKMasks[visit - c.loopStart] = topKMask;
            }

            // MLA Q/K/V projections
            SDVariable qFull = linear(sd, weights, "q_b_" + tag, qr, p + "attn_q_b.weight", dtype);
            SDVariable qHeads = sd.reshape("q_heads_" + tag, qFull, shape(sd, inputIds, c.numHeads, c.headDimKMla));
            SDVariable qNope = qHeads.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.interval(0, c.qkNopeHeadDim));
            SDVariable qPe = qHeads.get(SDIndex.all(), SDIndex.all(), SDIndex.all(),
                    SDIndex.interval(c.qkNopeHeadDim, c.headDimKMla));

            SDVariable kvCmprPe = linear(sd, weights, "kv_a_" + tag, cur, p + "attn_kv_a_mqa.weight", dtype);
            SDVariable kvCmpr = kvCmprPe.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, c.kvLoraRank));
            SDVariable kPe = kvCmprPe.get(SDIndex.all(), SDIndex.all(),
                    SDIndex.interval(c.kvLoraRank, c.kvLoraRank + c.qkRopeHeadDim));
            kPe = sd.reshape("k_pe_heads_" + tag, kPe, shape(sd, inputIds, 1, c.qkRopeHeadDim));

            qPe = sd.nn().fusedRoPE("q_pe_rope_" + tag, qPe, positionOffset,
                    c.ropeType, c.ropeTheta, 1.0, c.qkRopeHeadDim);
            kPe = sd.nn().fusedRoPE("k_pe_rope_" + tag, kPe, positionOffset,
                    c.ropeType, c.ropeTheta, 1.0, c.qkRopeHeadDim);
            kvCmpr = rmsNorm(sd, "kv_cmpr_norm_" + tag, kvCmpr,
                    weight(sd, weights, p + "attn_kv_a_norm.weight"), c.normEps);

            // Absorb wk_b into qNope: [B, Tq, H, nope] -> [H, B*Tq, nope] @ wk_b[H, nope, kvLora] -> [B, Tq, H, kvLora]
            SDVariable wkB = cast(weight(sd, weights, p + "attn_k_b.weight"), DataType.FLOAT);
            SDVariable wvB = cast(weight(sd, weights, p + "attn_v_b.weight"), DataType.FLOAT);
            SDVariable qAbsorbed = absorbKeyProjection(sd, inputIds, qNope, wkB, c.numHeads, c.qkNopeHeadDim, c.kvLoraRank, tag);
            SDVariable qCur = sd.concat("q_mla_" + tag, 3, qAbsorbed, cast(qPe, DataType.FLOAT)); // [B, Tq, H, kvLora + rope]

            SDVariable kvCmpr4d = sd.reshape("kv_cmpr_4d_" + tag, kvCmpr, shape(sd, inputIds, 1, c.kvLoraRank));
            SDVariable kCur = sd.concat("k_mla_cur_" + tag, 3,
                    GGMLDTypePolicy.castTo(kvCmpr4d, "kv_cmpr_c_" + tag, dtype),
                    GGMLDTypePolicy.castTo(kPe, "k_pe_c_" + tag, dtype)); // [B, Tq, 1, kvLora + rope]

            // Append to this slot's MLA cache
            SDVariable slotKFull = appendKvCache(sd, inputIds, pastMlaK[slot], kCur, cachePosition,
                    mlaCacheWidth, "present_key_values." + slot + ".key", outputNames);
            if (c.hasLoop && visit >= c.loopStart && visit < c.loopEnd) {
                pass1BaseK[visit - c.loopStart] = slotKFull;
            }

            // Attention over either baseK (pass 1 / prelude / coda / non-looped glm-dsa) or concat([baseK, windowK]) (pass 2)
            SDVariable kAttend;
            SDVariable attnMask;
            if (second) {
                SDVariable baseK = pass1BaseK[visit - c.loopEnd];
                SDVariable swaMask = buildSwaMask(sd, inputIds, slotKFull, positionOffset, c.swaWindow, tag);
                kAttend = sd.concat("k_joint_" + tag, 1, cast(baseK, DataType.FLOAT), cast(slotKFull, DataType.FLOAT));
                attnMask = sd.concat("mask_joint_" + tag, 3, topKMask, swaMask);
            } else {
                kAttend = cast(slotKFull, DataType.FLOAT);
                attnMask = topKMask;
            }

            SDVariable attendedLatent = computeAbsorbedMla(sd, qCur, kAttend, attnMask, c.kvLoraRank,
                    c.attnScale, tag); // [B, Tq, H, kvLora]
            SDVariable vProjected = projectValueLatent(sd, inputIds, attendedLatent, wvB,
                    c.numHeads, c.kvLoraRank, c.headDimVMla, dtype, tag);
            SDVariable attnFlat = sd.reshape("attn_flat_" + tag, vProjected, shape(sd, inputIds, c.numHeads * c.headDimVMla));
            SDVariable attnOut = linear(sd, weights, "attn_proj_" + tag, attnFlat, p + "attn_output.weight", dtype);

            SDVariable ffnInp = inpSA.add("ffn_inp_" + tag, attnOut);
            SDVariable ffnNormed = rmsNorm(sd, "ffn_norm_" + tag, ffnInp,
                    weight(sd, weights, p + "ffn_norm.weight"), c.normEps);

            SDVariable ffnOut;
            if (phys < c.firstKDense || c.numExperts <= 0) {
                ffnOut = buildDenseSwiGlu(sd, ffnNormed, p, weights, dtype, tag);
            } else {
                ffnOut = buildMoeWithSharedExpert(sd, inputIds, ffnNormed, p, c, weights, dtype, tag);
            }
            cur = ffnInp.add("ffn_add_" + tag, ffnOut);

            // Apply loop boundary gate at end of cycle 0 and cycle 1 (GLM-Loop only)
            if (c.hasLoop && (visit + 1 == c.loopEnd || visit + 1 == c.loopEnd + width)) {
                SDVariable delta = cur.sub("loop_delta_" + tag, cycleInput);
                cur = cycleInput.add("loop_gated_" + tag, delta.mul("loop_delta_scaled_" + tag, beta));
            }
            inpL = cur;
        }

        SDVariable finalNormed = rmsNorm(sd, "final_norm", inpL, weight(sd, weights, "output_norm.weight"), c.normEps);
        String lmHeadKey = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        SDVariable lmHead = weight(sd, weights, lmHeadKey);

        if (!options.isLastPositionLogitsOnly()) {
            QuantizedLinear.matMulFloatOutput(sd, "lm_logits", finalNormed, lmHead, weights, lmHeadKey, dtype);
            outputNames.add("lm_logits");
        }

        SDVariable batchSize = dim(sd, inputIds, 0);
        SDVariable one = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
        SDVariable actualLast = actualSequenceLength.sub(one);
        SDVariable beginVec = sd.stack("lm_last_begin", 0, zero, actualLast, zero);
        SDVariable sizeVec = sd.stack("lm_last_size", 0, batchSize, one, sd.constant((long) c.hiddenSize));
        SDVariable hiddenLast = sd.slice("hidden_last", finalNormed, beginVec, sizeVec);
        QuantizedLinear.matMulFloatOutput(sd, "lm_logits_last", hiddenLast, lmHead, weights, lmHeadKey, dtype);
        outputNames.add("lm_logits_last");

        sd.setOutputs(outputNames);
        return sd;
    }

    /**
     * Lightning Indexer DSA top-k mask builder matching {@code glm-dsa.cpp}:
     * Walsh-Hadamard transform on RoPE'd indexer Q/K, ReLU weighted sum, causal mask, and top-k selection.
     */
    private SDVariable buildLightningIndexerMask(SameDiff sd, SDVariable inputIds, SDVariable cur, SDVariable qr,
                                                 String p, int phys, String tag, Layout c,
                                                 Map<String, INDArray> weights, DataType dtype,
                                                 SDVariable positionOffset, SDVariable cachePosition,
                                                 SDVariable hadamard, SDVariable pastIdxK,
                                                 List<String> outputNames) {
        SDVariable idxQ = linear(sd, weights, "idx_q_proj_" + tag, qr, p + "indexer.wq_b.weight", dtype);
        idxQ = sd.reshape("idx_q_heads_" + tag, idxQ, shape(sd, inputIds, c.idxHeads, c.idxHeadDim));
        idxQ = sd.nn().fusedRoPE("idx_q_rope_" + tag, idxQ, positionOffset,
                c.indexerRopeType, c.ropeTheta, 1.0, c.qkRopeHeadDim);

        SDVariable idxK = linear(sd, weights, "idx_k_proj_" + tag, cur, p + "indexer.wk.weight", dtype);
        idxK = layerNorm(sd, "idx_k_ln_" + tag, idxK,
                weight(sd, weights, p + "indexer.k_norm.weight"),
                weights.containsKey(p + "indexer.k_norm.bias") ? weight(sd, weights, p + "indexer.k_norm.bias") : null,
                c.normEps);
        idxK = sd.reshape("idx_k_heads_" + tag, idxK, shape(sd, inputIds, 1, c.idxHeadDim));
        idxK = sd.nn().fusedRoPE("idx_k_rope_" + tag, idxK, positionOffset,
                c.indexerRopeType, c.ropeTheta, 1.0, c.qkRopeHeadDim);

        if (c.useIndexerHadamard && hadamard != null) {
            // Orthogonal Walsh-Hadamard rotation on last dimension via 2D matmul
            SDVariable idxQ2d = sd.reshape("idx_q_2d_" + tag, cast(idxQ, DataType.FLOAT), -1, c.idxHeadDim);
            idxQ = sd.reshape("idx_q_had_" + tag, sd.mmul("idx_q_had_mm_" + tag, idxQ2d, hadamard),
                    shape(sd, inputIds, c.idxHeads, c.idxHeadDim));
            SDVariable idxK2d = sd.reshape("idx_k_2d_" + tag, cast(idxK, DataType.FLOAT), -1, c.idxHeadDim);
            idxK = sd.reshape("idx_k_had_" + tag, sd.mmul("idx_k_had_mm_" + tag, idxK2d, hadamard),
                    shape(sd, inputIds, 1, c.idxHeadDim));
        } else {
            idxQ = cast(idxQ, DataType.FLOAT);
            idxK = cast(idxK, DataType.FLOAT);
        }

        SDVariable idxKFull = appendKvCache(sd, inputIds, pastIdxK,
                GGMLDTypePolicy.castTo(idxK, "idx_k_cast_" + tag, dtype),
                cachePosition, c.idxHeadDim, "present_indexer_k." + phys, outputNames);

        SDVariable idxW = linear(sd, weights, "idx_w_proj_" + tag, cur, p + "indexer.proj.weight", DataType.FLOAT)
                .mul("idx_w_scaled_" + tag, 1.0 / Math.sqrt((double) c.idxHeadDim * c.idxHeads)); // [B, Tq, nIdxHead]

        // Score[b, q, k] = sum_h(idxW[b, q, h] * relu(idxQ[b, q, h, :] @ idxKFull[b, k, 0, :]^T))
        SDVariable batch = dim(sd, inputIds, 0);
        SDVariable tq = dim(sd, inputIds, 1);
        SDVariable tk = sd.sizeAt("idx_tk_" + tag, idxKFull, 1);
        SDVariable qPerm = idxQ.permute(0, 2, 1, 3); // [B, nIdxHead, Tq, dIdx]
        SDVariable q3d = sd.reshape("idx_q_3d_" + tag, qPerm,
                sd.stack("idx_q3d_s_" + tag, 0, batch, tq.mul((long) c.idxHeads), sd.constant((long) c.idxHeadDim)));
        SDVariable k3d = sd.reshape("idx_k_3d_" + tag, cast(idxKFull, DataType.FLOAT).permute(0, 2, 3, 1),
                sd.stack("idx_k3d_s_" + tag, 0, batch, sd.constant((long) c.idxHeadDim), tk));
        SDVariable dot3d = sd.linalg().mmul("idx_dot_3d_" + tag, q3d, k3d); // [B, nIdxHead * Tq, Tk]
        SDVariable dot = sd.reshape("idx_dot_" + tag, dot3d,
                sd.stack("idx_dot_s_" + tag, 0, batch, sd.constant((long) c.idxHeads), tq, tk));
        SDVariable reluDot = sd.nn().relu("idx_relu_" + tag, dot, 0.0);
        SDVariable wExpanded = sd.expandDims(idxW.permute(0, 2, 1), 3); // [B, nIdxHead, Tq, 1]
        SDVariable scores = reluDot.mul("idx_weighted_" + tag, wExpanded).sum("idx_score_raw_" + tag, false, 1); // [B, Tq, Tk]

        // Causal mask on indexer scores: kPos > qPos -> MASK_FILL
        SDVariable qPos = sd.range(sd.constant(0L), tq, sd.constant(1L), DataType.INT64)
                .add(positionOffset).reshape(-1, 1);
        SDVariable kPos = sd.range(sd.constant(0L), tk, sd.constant(1L), DataType.INT64).reshape(1, -1);
        SDVariable causalAdd = kPos.gt(qPos).castTo(DataType.FLOAT).mul(MASK_FILL); // [Tq, Tk]
        SDVariable causal3d = sd.expandDims(causalAdd, 0); // [1, Tq, Tk]

        if (c.idxTopK <= 0) {
            return sd.expandDims("idx_mask_" + tag, causal3d, 1); // [1, 1, Tq, Tk]
        }

        // Top-k selection mask: keep entries >= k-th largest score (and causally valid)
        SDVariable maskedScores = scores.add("idx_scores_causal_" + tag, causal3d);
        // For static top-k op, pad scores on right by topK MASK_FILL entries so topK(c.idxTopK) is always valid
        SDVariable padShape = sd.stack("idx_pad_shape_" + tag, 0, batch, tq, sd.constant((long) c.idxTopK));
        SDVariable padFill = sd.fill("idx_pad_fill_" + tag, padShape, DataType.FLOAT, MASK_FILL);
        SDVariable paddedScores = sd.concat("idx_scores_pad_" + tag, 2, maskedScores, padFill);
        SDVariable[] topk = sd.nn().topK(paddedScores, (double) c.idxTopK, true);
        // k-th largest value is topk[0][..., c.idxTopK - 1 : c.idxTopK]
        SDVariable kthVal = topk[0].get(SDIndex.all(), SDIndex.all(), SDIndex.interval(c.idxTopK - 1, c.idxTopK));
        // Keep keys with maskedScores >= kthVal AND causal valid (when Tk <= topK, kthVal == MASK_FILL so all causal keys pass)
        SDVariable dropMask = maskedScores.lt(kthVal).castTo(DataType.FLOAT).mul(MASK_FILL);
        SDVariable combined = sd.math().min(causal3d.add(dropMask), sd.constant(0.0f));
        combined = sd.math().max(combined, sd.constant(MASK_FILL));
        return sd.expandDims("idx_topk_mask_" + tag, combined, 1); // [B, 1, Tq, Tk]
    }

    private static SDVariable buildSwaMask(SameDiff sd, SDVariable inputIds, SDVariable kFull,
                                           SDVariable positionOffset, int swaWindow, String tag) {
        SDVariable tq = dim(sd, inputIds, 1);
        SDVariable tk = sd.sizeAt("swa_tk_" + tag, kFull, 1);
        SDVariable qPos = sd.range(sd.constant(0L), tq, sd.constant(1L), DataType.INT64)
                .add(positionOffset).reshape(-1, 1);
        SDVariable kPos = sd.range(sd.constant(0L), tk, sd.constant(1L), DataType.INT64).reshape(1, -1);
        SDVariable dist = qPos.sub(kPos);
        SDVariable invalid = dist.lt(0L).castTo(DataType.FLOAT).add(dist.gte((long) swaWindow).castTo(DataType.FLOAT));
        SDVariable mask2d = invalid.gt(0.0f).castTo(DataType.FLOAT).mul(MASK_FILL);
        SDVariable batch = dim(sd, inputIds, 0);
        SDVariable mask4d = sd.reshape("swa_mask_raw_" + tag, mask2d,
                sd.stack("swa_mask_shape_" + tag, 0, sd.constant(1L), sd.constant(1L), tq, tk));
        SDVariable bOnes = sd.fill("swa_b_ones_" + tag,
                sd.stack("swa_b_shape_" + tag, 0, batch, sd.constant(1L), sd.constant(1L), sd.constant(1L)),
                DataType.FLOAT, 0.0f);
        return mask4d.add("swa_mask_" + tag, bOnes);
    }

    private static SDVariable appendKvCache(SameDiff sd, SDVariable inputIds, SDVariable pastCache,
                                            SDVariable curK, SDVariable cachePosition, int width,
                                            String outputName, List<String> outputNames) {
        SDVariable batch = dim(sd, inputIds, 0);
        SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
        SDVariable begin = sd.stack(outputName + "_begin", 0, zero, zero, zero, zero);
        SDVariable size = sd.stack(outputName + "_size", 0,
                batch, cachePosition, sd.constant(1L), sd.constant((long) width));
        SDVariable pastSlice = sd.slice(outputName + "_past", pastCache, begin, size);
        SDVariable full = sd.concat(outputName, 1, pastSlice, curK);
        outputNames.add(full.name());
        return full;
    }

    private static SDVariable absorbKeyProjection(SameDiff sd, SDVariable inputIds, SDVariable qNope,
                                                  SDVariable wkB, int numHeads, int nopeDim, int kvLoraRank,
                                                  String tag) {
        // qNope: [B, Tq, H, nopeDim] -> [H, B*Tq, nopeDim] @ wkB[H, nopeDim, kvLoraRank] -> [B, Tq, H, kvLoraRank]
        SDVariable qFlat = sd.reshape("q_nope_flat_" + tag, cast(qNope, DataType.FLOAT).permute(2, 0, 1, 3),
                numHeads, -1, nopeDim);
        SDVariable absorbed = sd.linalg().mmul("q_absorbed_mm_" + tag, qFlat, wkB); // [H, B*Tq, kvLoraRank]
        SDVariable b = dim(sd, inputIds, 0);
        SDVariable tq = dim(sd, inputIds, 1);
        return sd.reshape("q_absorbed_4d_" + tag, absorbed,
                sd.stack("q_abs_shape_" + tag, 0, sd.constant((long) numHeads), b, tq, sd.constant((long) kvLoraRank)))
                .permute(1, 2, 0, 3);
    }

    private static SDVariable computeAbsorbedMla(SameDiff sd, SDVariable qCur, SDVariable kAttend,
                                                 SDVariable attnMask, int kvLoraRank, double scale, String tag) {
        // qCur: [B, Tq, H, C]; kAttend: [B, Tk, 1, C]
        // Use broadcast-free 3D batched matmul: [B, H*Tq, C] @ [B, C, Tk] -> [B, H, Tq, Tk]
        SDVariable batch = sd.sizeAt(qCur, 0);
        SDVariable tq = sd.sizeAt(qCur, 1);
        SDVariable heads = sd.sizeAt(qCur, 2);
        SDVariable width = sd.sizeAt(qCur, 3);
        SDVariable tk = sd.sizeAt(kAttend, 1);

        SDVariable qPerm = qCur.permute(0, 2, 1, 3); // [B, H, Tq, C]
        SDVariable q3d = sd.reshape("mla_q3d_" + tag, qPerm,
                sd.stack("mla_q3d_s_" + tag, 0, batch, heads.mul(tq), width));
        SDVariable k3d = sd.reshape("mla_k3d_" + tag, kAttend.permute(0, 2, 3, 1),
                sd.stack("mla_k3d_s_" + tag, 0, batch, width, tk));
        SDVariable scores3d = sd.linalg().mmul("mla_scores_3d_" + tag, q3d, k3d).mul("mla_scaled_" + tag, scale);
        SDVariable scores = sd.reshape("mla_scores_" + tag, scores3d,
                sd.stack("mla_scores_s_" + tag, 0, batch, heads, tq, tk));
        SDVariable logits = scores.add("mla_logits_" + tag, attnMask);
        SDVariable probs = sd.nn().softmax("mla_probs_" + tag, logits, -1); // [B, H, Tq, Tk]

        SDVariable probs3d = sd.reshape("mla_p3d_" + tag, probs,
                sd.stack("mla_p3d_s_" + tag, 0, batch, heads.mul(tq), tk));
        SDVariable vLatent3d = sd.reshape("mla_v3d_" + tag,
                kAttend.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.interval(0, kvLoraRank)),
                sd.stack("mla_v3d_s_" + tag, 0, batch, tk, sd.constant((long) kvLoraRank)));
        SDVariable ctx3d = sd.linalg().mmul("mla_ctx_3d_" + tag, probs3d, vLatent3d); // [B, H*Tq, kvLora]
        return sd.reshape("mla_ctx_4d_" + tag, ctx3d,
                sd.stack("mla_ctx_s_" + tag, 0, batch, heads, tq, sd.constant((long) kvLoraRank)))
                .permute(0, 2, 1, 3); // [B, Tq, H, kvLora]
    }

    private static SDVariable projectValueLatent(SameDiff sd, SDVariable inputIds, SDVariable latent,
                                                 SDVariable wvB, int numHeads, int kvLoraRank, int vDim,
                                                 DataType dtype, String tag) {
        // latent: [B, Tq, H, kvLoraRank] -> [H, B*Tq, kvLoraRank] @ wvB[H, kvLoraRank, vDim] -> [B, Tq, H, vDim]
        SDVariable flat = sd.reshape("v_lat_flat_" + tag, latent.permute(2, 0, 1, 3), numHeads, -1, kvLoraRank);
        SDVariable proj = sd.linalg().mmul("v_proj_mm_" + tag, flat, wvB); // [H, B*Tq, vDim]
        SDVariable b = dim(sd, inputIds, 0);
        SDVariable tq = dim(sd, inputIds, 1);
        SDVariable reshaped = sd.reshape("v_proj_4d_" + tag, proj,
                sd.stack("v_proj_shape_" + tag, 0, sd.constant((long) numHeads), b, tq, sd.constant((long) vDim)))
                .permute(1, 2, 0, 3);
        return GGMLDTypePolicy.castTo(reshaped, "v_proj_cast_" + tag, dtype);
    }

    private static SDVariable buildDenseSwiGlu(SameDiff sd, SDVariable x, String p,
                                               Map<String, INDArray> weights, DataType dtype, String tag) {
        SDVariable gate = linear(sd, weights, "gate_" + tag, x, p + "ffn_gate.weight", dtype);
        SDVariable up = linear(sd, weights, "up_" + tag, x, p + "ffn_up.weight", dtype);
        return linear(sd, weights, "down_" + tag, sd.nn().swish(gate).mul("swiglu_" + tag, up),
                p + "ffn_down.weight", dtype);
    }

    private static SDVariable buildMoeWithSharedExpert(SameDiff sd, SDVariable inputIds, SDVariable x, String p,
                                                       Layout c, Map<String, INDArray> weights, DataType dtype,
                                                       String tag) {
        int nExp = c.numExperts;
        int topK = c.numExpertsUsed;
        int ffnExp = c.ffnExp;
        int hidden = c.hiddenSize;

        SDVariable routerLogits = linear(sd, weights, "moe_router_" + tag, x, p + "ffn_gate_inp.weight", DataType.FLOAT);
        SDVariable probs = sd.nn().sigmoid("moe_probs_" + tag, routerLogits);
        SDVariable scores = probs;
        if (weights.containsKey(p + "ffn_exp_probs_b.bias")) {
            scores = probs.add(cast(weight(sd, weights, p + "ffn_exp_probs_b.bias"), DataType.FLOAT));
        } else if (weights.containsKey(p + "ffn_exp_probs_b.weight")) {
            scores = probs.add(cast(weight(sd, weights, p + "ffn_exp_probs_b.weight"), DataType.FLOAT));
        }

        SDVariable xFlat = sd.reshape("moe_x_flat_" + tag, cast(x, DataType.FLOAT), -1, hidden);
        SDVariable probsFlat = sd.reshape("moe_probs_flat_" + tag, probs, -1, nExp);
        SDVariable scoresFlat = sd.reshape("moe_scores_flat_" + tag, scores, -1, nExp);

        SDVariable[] topkOut = sd.nn().topK(scoresFlat, (double) topK, true);
        SDVariable topkIdx = topkOut[1].castTo(DataType.INT64);

        SDVariable nTokens = sd.sizeAt(xFlat, 0);
        SDVariable tokIdx = sd.range(sd.constant(0L), nTokens, sd.constant(1L), DataType.INT64).reshape(-1, 1);
        SDVariable flatGatherIdx = tokIdx.mul((long) nExp).add(topkIdx);
        SDVariable selW = sd.gather("moe_sel_w_" + tag, sd.reshape(probsFlat, -1), flatGatherIdx, 0);
        selW = selW.div(selW.sum(true, -1).add(ROUTER_NORM_EPS)).mul(c.expertWeightsScale);

        boolean hasFused = weights.containsKey(p + "ffn_gate_up_exps.weight");
        SDVariable wGateUp = hasFused ? cast(weight(sd, weights, p + "ffn_gate_up_exps.weight"), DataType.FLOAT) : null;
        SDVariable wGate = hasFused ? null : cast(weight(sd, weights, p + "ffn_gate_exps.weight"), DataType.FLOAT);
        SDVariable wUp = hasFused ? null : cast(weight(sd, weights, p + "ffn_up_exps.weight"), DataType.FLOAT);
        SDVariable wDown = cast(weight(sd, weights, p + "ffn_down_exps.weight"), DataType.FLOAT);

        SDVariable xRow = sd.expandDims(xFlat, 1);
        SDVariable accum = null;
        for (int k = 0; k < topK; k++) {
            SDVariable eIdx = topkIdx.get(SDIndex.all(), SDIndex.point(k));
            SDVariable gateVal;
            SDVariable upVal;
            if (hasFused) {
                SDVariable guW = sd.gather("moe_gu_k" + k + "_" + tag, wGateUp, eIdx, 0);
                SDVariable gu = sd.linalg().mmul("moe_gu_mm_k" + k + "_" + tag, xRow, guW.permute(0, 2, 1));
                gateVal = gu.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, ffnExp));
                upVal = gu.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(ffnExp, 2 * ffnExp));
            } else {
                SDVariable gW = sd.gather("moe_g_k" + k + "_" + tag, wGate, eIdx, 0);
                SDVariable uW = sd.gather("moe_u_k" + k + "_" + tag, wUp, eIdx, 0);
                gateVal = sd.linalg().mmul("moe_g_mm_k" + k + "_" + tag, xRow, gW.permute(0, 2, 1));
                upVal = sd.linalg().mmul("moe_u_mm_k" + k + "_" + tag, xRow, uW.permute(0, 2, 1));
            }
            SDVariable act = sd.nn().swish(gateVal).mul(upVal);
            SDVariable dW = sd.gather("moe_d_k" + k + "_" + tag, wDown, eIdx, 0);
            SDVariable expOut = sd.squeeze(sd.linalg().mmul("moe_d_mm_k" + k + "_" + tag, act, dW.permute(0, 2, 1)), 1);
            SDVariable wK = selW.get(SDIndex.all(), SDIndex.interval(k, k + 1));
            SDVariable weighted = expOut.mul(wK);
            accum = accum == null ? weighted : accum.add(weighted);
        }

        SDVariable moeOut = GGMLDTypePolicy.castTo(
                sd.reshape("moe_out_" + tag, accum, shape(sd, inputIds, hidden)),
                "moe_out_cast_" + tag, dtype);

        if (weights.containsKey(p + "ffn_gate_shexp.weight")) {
            SDVariable sg = linear(sd, weights, "shexp_gate_" + tag, x, p + "ffn_gate_shexp.weight", dtype);
            SDVariable su = linear(sd, weights, "shexp_up_" + tag, x, p + "ffn_up_shexp.weight", dtype);
            SDVariable shared = linear(sd, weights, "shexp_down_" + tag,
                    sd.nn().swish(sg).mul(su), p + "ffn_down_shexp.weight", dtype);
            return moeOut.add("ffn_moe_shared_" + tag, shared);
        }
        return moeOut;
    }

    /** Normalized power-of-2 Walsh-Hadamard matrix {@code H_d / sqrt(d)}. */
    static INDArray buildNormalizedHadamard(int dim) {
        if (dim <= 0 || (dim & (dim - 1)) != 0) {
            throw new IllegalArgumentException("GLM-Loop Lightning Indexer head_dim must be a power of 2, got " + dim);
        }
        float[][] h = new float[dim][dim];
        h[0][0] = 1.0f;
        for (int len = 1; len < dim; len <<= 1) {
            for (int r = 0; r < len; r++) {
                for (int c = 0; c < len; c++) {
                    float v = h[r][c];
                    h[r][c + len] = v;
                    h[r + len][c] = v;
                    h[r + len][c + len] = -v;
                }
            }
        }
        float invSqrt = (float) (1.0 / Math.sqrt(dim));
        float[] flat = new float[dim * dim];
        for (int r = 0; r < dim; r++) {
            for (int c = 0; c < dim; c++) {
                flat[r * dim + c] = h[r][c] * invSqrt;
            }
        }
        return Nd4j.create(flat, new long[]{dim, dim}, DataType.FLOAT);
    }

    private static SDVariable layerNorm(SameDiff sd, String name, SDVariable x,
                                        SDVariable gamma, SDVariable beta, double eps) {
        SDVariable xF32 = cast(x, DataType.FLOAT);
        SDVariable mean = xF32.mean(true, -1);
        SDVariable diff = xF32.sub(mean);
        SDVariable var = diff.mul(diff).mean(true, -1);
        SDVariable norm = diff.div(sd.math().sqrt(var.add(eps)));
        norm = norm.mul(cast(gamma, DataType.FLOAT));
        if (beta != null) {
            norm = norm.add(cast(beta, DataType.FLOAT));
        }
        return sd.updateVariableNameAndReference(GGMLDTypePolicy.castTo(norm, name + "_cast", x.dataType()), name);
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
            throw new IllegalArgumentException("Missing required GLM-Loop weight: " + key);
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
        patterns.put("loop_gate_0.weight", "model.loop_gate_0.weight");
        patterns.put("loop_gate_0.bias", "model.loop_gate_0.bias");
        patterns.put("loop_gate_1.weight", "model.loop_gate_1.weight");
        patterns.put("loop_gate_1.bias", "model.loop_gate_1.bias");
        patterns.put("blk.{layer}.attn_norm.weight", "model.layers.{layer}.input_layernorm.weight");
        patterns.put("blk.{layer}.attn_q_a.weight", "model.layers.{layer}.self_attn.q_a_proj.weight");
        patterns.put("blk.{layer}.attn_q_a_norm.weight", "model.layers.{layer}.self_attn.q_a_layernorm.weight");
        patterns.put("blk.{layer}.attn_q_b.weight", "model.layers.{layer}.self_attn.q_b_proj.weight");
        patterns.put("blk.{layer}.attn_kv_a_mqa.weight", "model.layers.{layer}.self_attn.kv_a_proj_with_mqa.weight");
        patterns.put("blk.{layer}.attn_kv_a_norm.weight", "model.layers.{layer}.self_attn.kv_a_layernorm.weight");
        patterns.put("blk.{layer}.attn_k_b.weight", "model.layers.{layer}.self_attn.k_b_proj.weight");
        patterns.put("blk.{layer}.attn_v_b.weight", "model.layers.{layer}.self_attn.v_b_proj.weight");
        patterns.put("blk.{layer}.attn_output.weight", "model.layers.{layer}.self_attn.o_proj.weight");
        patterns.put("blk.{layer}.ffn_norm.weight", "model.layers.{layer}.post_attention_layernorm.weight");
        return patterns;
    }

    private static final class Layout {
        final int nPhys;
        final boolean hasLoop;
        final int loopStart;
        final int loopEnd;
        final int loopCount;
        final int totalSlots;
        final int swaWindow;
        final int hiddenSize;
        final int intermediateSize;
        final int numHeads;
        final int kvLoraRank;
        final int qLoraRank;
        final int headDimKMla;
        final int headDimVMla;
        final int qkRopeHeadDim;
        final int qkNopeHeadDim;
        final int idxHeads;
        final int idxHeadDim;
        final int idxTopK;
        final int firstKDense;
        final int numExperts;
        final int numExpertsUsed;
        final int ffnExp;
        final int ropeType;
        final int indexerRopeType;
        final boolean useIndexerHadamard;
        final double attnScale;
        final double normEps;
        final double ropeTheta;
        final double expertWeightsScale;
        final boolean[] isIndexerFull;

        Layout(GGMLMetadata metadata, Map<String, INDArray> weights) {
            if (metadata == null) {
                throw new IllegalArgumentException("GLM-DSA/GLM-Loop requires non-null metadata");
            }
            Map<String, Object> raw = metadata.getRawMetadata() != null ? metadata.getRawMetadata() : Map.of();
            String arch = metadata.getArchitecture() != null
                    ? metadata.getArchitecture().toLowerCase(Locale.ROOT)
                    : "glm-loop";
            this.nPhys = metadata.getNumLayers();
            this.hiddenSize = metadata.getHiddenSize();
            this.intermediateSize = metadata.getIntermediateSize();
            this.numHeads = metadata.getNumAttentionHeads();
            this.normEps = metadata.getLayerNormEpsilon() > 0 ? metadata.getLayerNormEpsilon() : 1e-5;
            boolean isLoopArch = arch.contains("loop");
            this.ropeTheta = metadata.getRopeFreqBase() > 0
                    ? metadata.getRopeFreqBase()
                    : (isLoopArch ? 8_000_000.0 : 1_000_000.0);

            int rawLoopStart = getInt(raw, arch, "loop.start", -1);
            int rawLoopEnd = getInt(raw, arch, "loop.end", -1);
            int rawLoopCount = getInt(raw, arch, "loop.count", isLoopArch ? 2 : 1);
            this.hasLoop = isLoopArch || rawLoopCount > 1;
            if (this.hasLoop) {
                this.loopStart = rawLoopStart;
                this.loopEnd = rawLoopEnd;
                this.loopCount = rawLoopCount;
                this.swaWindow = getInt(raw, arch, "attention.sliding_window", 128);
                if (loopCount != 2 || loopStart < 0 || loopStart >= loopEnd || loopEnd > nPhys || swaWindow <= 0) {
                    throw new IllegalArgumentException("Invalid GLM-Loop configuration: loop=[" + loopStart
                            + "," + loopEnd + ")x" + loopCount + ", swa=" + swaWindow + ", nPhys=" + nPhys);
                }
                this.totalSlots = nPhys + (loopEnd - loopStart);
            } else {
                this.loopStart = 0;
                this.loopEnd = 0;
                this.loopCount = 1;
                this.swaWindow = 0;
                this.totalSlots = nPhys;
            }

            this.kvLoraRank = getInt(raw, arch, "attention.kv_lora_rank", 512);
            this.qLoraRank = getInt(raw, arch, "attention.q_lora_rank", 2048);
            this.qkRopeHeadDim = metadata.getRopeDimensionCount() > 0
                    ? metadata.getRopeDimensionCount()
                    : getInt(raw, arch, "rope.dimension_count", 64);
            this.headDimKMla = getInt(raw, arch, "attention.key_length_mla",
                    metadata.getAttentionKeyLength() > 0 ? metadata.getAttentionKeyLength() : 192);
            this.headDimVMla = getInt(raw, arch, "attention.value_length_mla",
                    metadata.getAttentionValueLength() > 0 ? metadata.getAttentionValueLength() : 128);
            this.qkNopeHeadDim = headDimKMla - qkRopeHeadDim;
            if (qkNopeHeadDim <= 0 || kvLoraRank <= 0 || qLoraRank <= 0) {
                throw new IllegalArgumentException("Invalid GLM-DSA/GLM-Loop MLA dimensions");
            }

            this.idxHeads = getInt(raw, arch, "attention.indexer.head_count", 32);
            this.idxHeadDim = getInt(raw, arch, "attention.indexer.key_length", 128);
            this.idxTopK = getInt(raw, arch, "attention.indexer.top_k", 2048);

            this.firstKDense = getInt(raw, arch, "leading_dense_block_count", 0);
            this.numExperts = metadata.getExpertCount() > 0
                    ? metadata.getExpertCount()
                    : getInt(raw, arch, "expert_count", 0);
            this.numExpertsUsed = metadata.getExpertUsedCount() > 0
                    ? metadata.getExpertUsedCount()
                    : getInt(raw, arch, "expert_used_count", 0);
            this.ffnExp = metadata.getExpertFeedForwardLength() > 0
                    ? metadata.getExpertFeedForwardLength()
                    : getInt(raw, arch, "expert_feed_forward_length", intermediateSize);
            this.expertWeightsScale = getDouble(raw, arch, "expert_weights_scale", 1.0);

            Object rawRopeType = getRaw(raw, arch, "rope.type");
            boolean isXing41 = arch.startsWith("xing4");
            this.ropeType = rawRopeType instanceof Number
                    ? ((Number) rawRopeType).intValue()
                    : (isXing41 ? FusedRoPE.ROPE_TYPE_STANDARD : FusedRoPE.ROPE_TYPE_NEOX);
            Object rawIdxRopeType = getRaw(raw, arch, "attention.indexer.rope.type");
            this.indexerRopeType = rawIdxRopeType instanceof Number
                    ? ((Number) rawIdxRopeType).intValue()
                    : (isXing41 ? FusedRoPE.ROPE_TYPE_NEOX : this.ropeType);
            Object rawIdxHad = getRaw(raw, arch, "attention.indexer.hadamard");
            this.useIndexerHadamard = rawIdxHad instanceof Boolean
                    ? (Boolean) rawIdxHad
                    : !isXing41;
            double defaultScale = 1.0 / Math.sqrt(headDimKMla);
            this.attnScale = getDouble(raw, arch, "attention.scale", defaultScale);

            this.isIndexerFull = readIndexerTypes(raw, arch, nPhys, weights);
            if (!isIndexerFull[0]) {
                throw new IllegalArgumentException("GLM-DSA/GLM-Loop layer 0 must be a full indexer layer");
            }
        }

        private static Object getRaw(Map<String, Object> raw, String arch, String suffix) {
            Object v = raw.get(arch + "." + suffix);
            if (v != null) {
                return v;
            }
            v = raw.get("glm-loop." + suffix);
            if (v != null) {
                return v;
            }
            v = raw.get("glm_loop." + suffix);
            if (v != null) {
                return v;
            }
            v = raw.get("glm-dsa." + suffix);
            if (v != null) {
                return v;
            }
            v = raw.get("glm_dsa." + suffix);
            if (v != null) {
                return v;
            }
            return raw.get("xing4_1_flash." + suffix);
        }

        private static int getInt(Map<String, Object> raw, String arch, String suffix, int def) {
            Object v = getRaw(raw, arch, suffix);
            return v instanceof Number ? ((Number) v).intValue() : def;
        }

        private static double getDouble(Map<String, Object> raw, String arch, String suffix, double def) {
            Object v = getRaw(raw, arch, suffix);
            return v instanceof Number ? ((Number) v).doubleValue() : def;
        }

        private static boolean[] readIndexerTypes(Map<String, Object> raw, String arch, int nPhys,
                                                  Map<String, INDArray> weights) {
            Object v = getRaw(raw, arch, "attention.indexer.types");
            boolean[] out = new boolean[nPhys];
            if (v instanceof boolean[]) {
                System.arraycopy((boolean[]) v, 0, out, 0, Math.min(nPhys, ((boolean[]) v).length));
                return out;
            }
            if (v instanceof int[]) {
                int[] arr = (int[]) v;
                for (int i = 0; i < Math.min(nPhys, arr.length); i++) {
                    out[i] = arr[i] != 0;
                }
                return out;
            }
            if (v instanceof List) {
                List<?> list = (List<?>) v;
                for (int i = 0; i < Math.min(nPhys, list.size()); i++) {
                    Object entry = list.get(i);
                    if (entry instanceof Boolean) {
                        out[i] = (Boolean) entry;
                    } else if (entry instanceof Number) {
                        out[i] = ((Number) entry).intValue() != 0;
                    } else if (entry != null) {
                        out[i] = "full".equalsIgnoreCase(entry.toString());
                    }
                }
                return out;
            }
            if (weights != null) {
                boolean anyIndexer = false;
                for (int i = 0; i < nPhys; i++) {
                    out[i] = weights.containsKey("blk." + i + ".indexer.wq_b.weight");
                    anyIndexer |= out[i];
                }
                if (anyIndexer) {
                    return out;
                }
            }
            // Default: all full indexer layers (GLM-5 / GLM-5.1)
            for (int i = 0; i < nPhys; i++) {
                out[i] = true;
            }
            return out;
        }
    }
}
