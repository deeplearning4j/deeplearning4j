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
import org.nd4j.autodiff.samediff.ExternalMtpHeadProvider.InjectionResult;
import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DFlashCandidateSelect;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DFlashGroupedConv;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Attaches a DFlash2 parallel block-diffusion speculative drafter (e.g.
 * {@code RadixArk/Qwen4-35B-A3B-Dflash2}) onto an existing {@link SameDiff} target decoder graph.
 *
 * <p>Attaches three isolated components onto the target {@link SameDiff} while sharing the target's
 * immutable token embedding and LM head weights (zero duplicate embedding/vocab VRAM):</p>
 * <ol>
 *   <li><b>Target context tap projection ({@code dflash_target_hidden_states})</b>: taps the
 *       configured target layer hidden states (for Qwen4 HC: {@code model.layers.{t+1}.hc_attn_mixed},
 *       matching SGLang's {@code Qwen4ExpModel.set_dflash_layers_to_capture}), concatenates them
 *       along the hidden axis, projects via {@code fc.weight}, and applies {@code hidden_norm}.</li>
 *   <li><b>Target context KV materialization branch ({@code dflash_kv_*})</b>: given committed
 *       target context hidden states {@code dflash_kv_ctx_hidden [1, S, D]} and
 *       {@code dflash_kv_position_offset []}, projects {@code k_proj}/{@code v_proj}, applies
 *       optional {@code k_norm} + RoPE, and emits {@code dflash_ctx_k_{l}}, {@code dflash_ctx_v_{l}}
 *       for each draft layer {@code l = 0..L-1} (reusing the exact same K/V projection weights as
 *       the draft branch).</li>
 *   <li><b>Fixed-block diffusion draft branch ({@code dflash_*})</b>: given
 *       {@code dflash_input_ids [1, B]} ({@code [anchor, MASK, ..., MASK]}),
 *       {@code dflash_anchor_id [1]}, {@code dflash_position_offset []},
 *       {@code dflash_cache_position []}, {@code dflash_causal_mask [1, 1, B, kvCap]}, and
 *       per-layer KV caches {@code dflash_past_key_values.{l}.{key,value}}, runs {@code L}
 *       {@code DFlashDecoderLayer} blocks (RMSNorm, {@code dflash_grouped_conv} prepare/finish,
 *       GQA + QK-norm + RoPE + {@code dotProductAttentionV2}, SwiGLU MLP), final RMSNorm,
 *       tail slice {@code [1, 1..B-1, D]}, shared LM head + {@code candidate_selector.hidden_projection},
 *       and {@code dflash_candidate_select} to emit {@code dflash_draft_ids [1, B-1]} (INT64).</li>
 * </ol>
 */
@Slf4j
public final class DFlash2GraphBuilder {

    public static final String FORMAT_DFLASH2 = "DFLASH2";

    public static final String DFLASH_META_VAR = "dflash_meta";
    public static final String DFLASH_TARGET_HIDDEN_OUT = "dflash_target_hidden_states";
    public static final String DFLASH_INPUT_IDS_IN = "dflash_input_ids";
    public static final String DFLASH_ANCHOR_ID_IN = "dflash_anchor_id";
    public static final String DFLASH_POSITION_OFFSET_IN = "dflash_position_offset";
    public static final String DFLASH_CACHE_POSITION_IN = "dflash_cache_position";
    public static final String DFLASH_CAUSAL_MASK_IN = "dflash_causal_mask";
    public static final String DFLASH_DRAFT_IDS_OUT = "dflash_draft_ids";

    public static final String DFLASH_KV_CTX_HIDDEN_IN = "dflash_kv_ctx_hidden";
    public static final String DFLASH_KV_POS_OFFSET_IN = "dflash_kv_position_offset";

    public static String pastKeyName(int layer) {
        return "dflash_past_key_values." + layer + ".key";
    }

    public static String pastValueName(int layer) {
        return "dflash_past_key_values." + layer + ".value";
    }

    public static String ctxKeyOutName(int layer) {
        return "dflash_ctx_k_" + layer;
    }

    public static String ctxValueOutName(int layer) {
        return "dflash_ctx_v_" + layer;
    }

    private DFlash2GraphBuilder() {
    }

    public static InjectionResult inject(
            SameDiff sd,
            Map<String, INDArray> rawWeights,
            Map<String, Object> configMap) {
        if (sd == null) {
            throw new IllegalArgumentException("Target decoder SameDiff cannot be null");
        }
        if (rawWeights == null || rawWeights.isEmpty()) {
            throw new IllegalArgumentException("DFlash2 weights map cannot be null or empty");
        }
        if (sd.hasVariable(DFLASH_META_VAR) || sd.hasVariable(DFLASH_DRAFT_IDS_OUT)) {
            throw new IllegalStateException("Target decoder already contains a DFlash2 drafter subgraph");
        }

        Map<String, INDArray> weights = normalizeKeys(rawWeights);
        DFlash2Config cfg = parseConfig(configMap, weights);

        SDVariable baseEmbed = TargetHiddenTapper.resolveTokenEmbedding(sd);
        if (baseEmbed == null) {
            throw new IllegalStateException("Cannot attach DFlash2 drafter: target decoder has no token embedding weight");
        }
        SDVariable baseLmHead = TargetHiddenTapper.resolveLmHead(sd);
        if (baseLmHead == null) {
            throw new IllegalStateException("Cannot attach DFlash2 drafter: target decoder has no LM head weight");
        }

        DataType dtype = resolveWorkingDtype(sd, weights);
        int hiddenD = cfg.hiddenSize;

        // 1. Target context tap fusion: concat(taps) @ fc^T -> rmsNorm(hidden_norm) -> dflash_target_hidden_states
        SDVariable[] tapVars = resolveTargetLayerTaps(sd, cfg.targetLayerIds, dtype);
        SDVariable tapsCat = tapVars.length == 1
                ? tapVars[0]
                : sd.concat("dflash_target_taps_cat", -1, tapVars);
        INDArray fcArr = requireWeight(weights, "fc.weight");
        long expectedFcIn = (long) tapVars.length * hiddenD;
        if (fcArr.rank() != 2 || fcArr.size(0) != hiddenD || fcArr.size(1) != expectedFcIn) {
            throw new IllegalStateException("DFlash2 fc.weight shape " + Arrays.toString(fcArr.shape())
                    + " does not match [" + hiddenD + ", " + expectedFcIn + "] for taps=" + Arrays.toString(cfg.targetLayerIds));
        }
        SDVariable fcVar = varWithDtype(sd, "dflash.fc.weight", fcArr, dtype);
        SDVariable fcOut = mmulTensorCore(sd, "dflash_fc_out", tapsCat, fcVar, dtype, dtype);
        SDVariable targetCtxHidden = weights.containsKey("hidden_norm.weight")
                ? rmsNorm(sd, fcOut, DFLASH_TARGET_HIDDEN_OUT, weights.get("hidden_norm.weight"),
                        cfg.rmsNormEps, cfg.useGemmaNorm, dtype)
                : sd.identity(DFLASH_TARGET_HIDDEN_OUT, fcOut);
        TargetHiddenTapper.appendGraphOutput(sd, DFLASH_TARGET_HIDDEN_OUT);

        // 2. Shared draft + KV-materialize placeholders
        SDVariable draftInputIds = sd.placeHolder(DFLASH_INPUT_IDS_IN, DataType.INT64, -1, -1);
        SDVariable draftAnchorId = sd.placeHolder(DFLASH_ANCHOR_ID_IN, DataType.INT64, -1);
        SDVariable draftPosOffset = sd.placeHolder(DFLASH_POSITION_OFFSET_IN, DataType.INT64);
        SDVariable draftCachePos = sd.placeHolder(DFLASH_CACHE_POSITION_IN, DataType.INT64);
        SDVariable draftCausalMask = sd.placeHolder(DFLASH_CAUSAL_MASK_IN, DataType.FLOAT, -1, -1, -1, -1);

        SDVariable kvCtxHidden = sd.placeHolder(DFLASH_KV_CTX_HIDDEN_IN, dtype, -1, -1, hiddenD);
        SDVariable kvPosOffset = sd.placeHolder(DFLASH_KV_POS_OFFSET_IN, DataType.INT64);

        SDVariable[] keyCaches = new SDVariable[cfg.numLayers];
        SDVariable[] valCaches = new SDVariable[cfg.numLayers];
        for (int l = 0; l < cfg.numLayers; l++) {
            keyCaches[l] = sd.placeHolder(pastKeyName(l), dtype, -1, -1, cfg.numKvHeads, cfg.headDim);
            valCaches[l] = sd.placeHolder(pastValueName(l), dtype, -1, -1, cfg.numKvHeads, cfg.headDim);
        }

        // Embed draft block input_ids via target's shared embedding table (or draft's own if supplied)
        SDVariable embTable = weights.containsKey("embed_tokens.weight")
                ? varWithDtype(sd, "dflash.embed_tokens.weight", weights.get("embed_tokens.weight"), dtype)
                : baseEmbed;
        SDVariable hidden = sd.gather("dflash_embed_raw", embTable, draftInputIds, 0);
        if (hidden.dataType() != dtype) {
            hidden = GGMLDTypePolicy.castTo(hidden, "dflash_embed", dtype);
        }

        SDVariable batchDraft = sd.sizeAt(draftInputIds, 0);
        SDVariable seqDraft = sd.sizeAt(draftInputIds, 1);
        SDVariable qShapeDraft = sd.stack("dflash_q_shape", 0, batchDraft, seqDraft,
                sd.constant(Nd4j.scalar(DataType.INT64, (long) cfg.numAttentionHeads)),
                sd.constant(Nd4j.scalar(DataType.INT64, (long) cfg.headDim)));
        SDVariable kvShapeDraft = sd.stack("dflash_kv_shape", 0, batchDraft, seqDraft,
                sd.constant(Nd4j.scalar(DataType.INT64, (long) cfg.numKvHeads)),
                sd.constant(Nd4j.scalar(DataType.INT64, (long) cfg.headDim)));
        SDVariable attnOutShapeDraft = sd.stack("dflash_attn_out_shape", 0, batchDraft, seqDraft,
                sd.constant(Nd4j.scalar(DataType.INT64, (long) (cfg.numAttentionHeads * cfg.headDim))));
        SDVariable convDeltaShape = sd.stack("dflash_conv_delta_shape", 0, batchDraft, seqDraft,
                sd.constant(Nd4j.scalar(DataType.INT64, (long) cfg.convTaps)),
                sd.constant(Nd4j.scalar(DataType.INT64, (long) cfg.numConvGroups)));

        SDVariable batchKv = sd.sizeAt(kvCtxHidden, 0);
        SDVariable seqKv = sd.sizeAt(kvCtxHidden, 1);
        SDVariable kvShapeCtx = sd.stack("dflash_ctx_kv_shape", 0, batchKv, seqKv,
                sd.constant(Nd4j.scalar(DataType.INT64, (long) cfg.numKvHeads)),
                sd.constant(Nd4j.scalar(DataType.INT64, (long) cfg.headDim)));

        int halfConvProj = cfg.convTaps * cfg.numConvGroups;
        List<String> newOutputs = new ArrayList<>();

        // 3. Build L DFlashDecoderLayer blocks + parallel target-context KV materialization outputs
        for (int l = 0; l < cfg.numLayers; l++) {
            String lp = "layers." + l + ".";
            String np = "dflash.l" + l + ".";

            // Pre-attention RMSNorm
            SDVariable attnNormed = rmsNorm(sd, hidden, "dflash_in_norm_" + l,
                    requireWeight(weights, lp + "input_layernorm.weight"), cfg.rmsNormEps, cfg.useGemmaNorm, dtype);

            // Optional attention_conv.prepare
            SDVariable attnIn = attnNormed;
            SDVariable attnDelta1 = null;
            SDVariable attnBase1 = null;
            if (weights.containsKey(lp + "attention_conv.base_kernel")
                    && weights.containsKey(lp + "attention_conv.kernel_projection.weight")) {
                INDArray baseAll = weights.get(lp + "attention_conv.base_kernel");
                SDVariable attnBase0 = varWithDtype(sd, np + "attn_conv.base0",
                        baseAll.slice(0).dup('c'), dtype);
                attnBase1 = varWithDtype(sd, np + "attn_conv.base1",
                        baseAll.slice(1).dup('c'), dtype);
                SDVariable attnProjW = varWithDtype(sd, np + "attn_conv.proj.weight",
                        weights.get(lp + "attention_conv.kernel_projection.weight"), dtype);
                SDVariable proj = mmulTensorCore(sd, "dflash_attn_conv_proj_" + l, attnNormed, attnProjW, dtype, dtype);
                SDVariable p0 = proj.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, halfConvProj));
                SDVariable p1 = proj.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(halfConvProj, 2 * halfConvProj));
                SDVariable attnDelta0 = sd.reshape("dflash_attn_conv_d0_" + l, p0, convDeltaShape);
                attnDelta1 = sd.reshape("dflash_attn_conv_d1_" + l, p1, convDeltaShape);
                attnIn = new DFlashGroupedConv(sd, attnNormed, attnDelta0, attnBase0,
                        cfg.blockSize, cfg.convGroupSize, cfg.convTaps).outputVariable();
                sd.updateVariableNameAndReference(attnIn, "dflash_attn_conv_pre_" + l);
            }

            // Self-attention Q, K, V, O weights (K, V, k_norm shared with KV-materialize branch!)
            SDVariable wq = varWithDtype(sd, np + "q_proj.weight", requireWeight(weights, lp + "self_attn.q_proj.weight"), dtype);
            SDVariable wk = varWithDtype(sd, np + "k_proj.weight", requireWeight(weights, lp + "self_attn.k_proj.weight"), dtype);
            SDVariable wv = varWithDtype(sd, np + "v_proj.weight", requireWeight(weights, lp + "self_attn.v_proj.weight"), dtype);
            SDVariable wo = varWithDtype(sd, np + "o_proj.weight", requireWeight(weights, lp + "self_attn.o_proj.weight"), dtype);

            SDVariable qNormW = weights.containsKey(lp + "self_attn.q_norm.weight")
                    ? normWeightVar(sd, np + "q_norm.weight", weights.get(lp + "self_attn.q_norm.weight"), cfg.useGemmaNorm, dtype)
                    : null;
            SDVariable kNormW = weights.containsKey(lp + "self_attn.k_norm.weight")
                    ? normWeightVar(sd, np + "k_norm.weight", weights.get(lp + "self_attn.k_norm.weight"), cfg.useGemmaNorm, dtype)
                    : null;

            // Draft branch self-attention
            SDVariable q = sd.reshape("dflash_q_heads_" + l,
                    mmulTensorCore(sd, "dflash_q_" + l, attnIn, wq, dtype, dtype), qShapeDraft);
            SDVariable k = sd.reshape("dflash_k_heads_" + l,
                    mmulTensorCore(sd, "dflash_k_" + l, attnIn, wk, dtype, dtype), kvShapeDraft);
            SDVariable v = sd.reshape("dflash_v_heads_" + l,
                    mmulTensorCore(sd, "dflash_v_" + l, attnIn, wv, dtype, dtype), kvShapeDraft);

            if (qNormW != null) {
                q = sd.nn().rmsNorm("dflash_q_norm_" + l, q, qNormW, cfg.rmsNormEps);
            }
            if (kNormW != null) {
                k = sd.nn().rmsNorm("dflash_k_norm_" + l, k, kNormW, cfg.rmsNormEps);
            }

            q = sd.nn().fusedRoPE("dflash_q_rope_" + l, q, draftPosOffset,
                    cfg.ropeType, cfg.ropeTheta, 1.0, cfg.ropeDim);
            k = sd.nn().fusedRoPE("dflash_k_rope_" + l, k, draftPosOffset,
                    cfg.ropeType, cfg.ropeTheta, 1.0, cfg.ropeDim);
            if (v.dataType() != q.dataType()) {
                v = GGMLDTypePolicy.castTo(v, "dflash_v_attn_" + l, q.dataType());
            }

            SDVariable attnOut = sd.nn().dotProductAttentionV2(
                    "dflash_attn_out_" + l, q, v, k, null, null,
                    keyCaches[l], valCaches[l], draftCachePos, draftCausalMask,
                    0.0, 0.0, false, false);
            attnOut = sd.reshape("dflash_attn_flat_" + l, attnOut, attnOutShapeDraft);
            if (attnOut.dataType() != dtype) {
                attnOut = GGMLDTypePolicy.castTo(attnOut, "dflash_attn_cast_" + l, dtype);
            }
            SDVariable oOut = mmulTensorCore(sd, "dflash_o_" + l, attnOut, wo, dtype, dtype);
            if (attnDelta1 != null && attnBase1 != null) {
                oOut = new DFlashGroupedConv(sd, oOut, attnDelta1, attnBase1,
                        cfg.blockSize, cfg.convGroupSize, cfg.convTaps).outputVariable();
                sd.updateVariableNameAndReference(oOut, "dflash_attn_conv_post_" + l);
            }
            hidden = hidden.add("dflash_attn_res_" + l, oOut);

            // Post-attention RMSNorm + optional mlp_conv + SwiGLU MLP
            SDVariable mlpNormed = rmsNorm(sd, hidden, "dflash_post_norm_" + l,
                    requireWeight(weights, lp + "post_attention_layernorm.weight"), cfg.rmsNormEps, cfg.useGemmaNorm, dtype);
            SDVariable mlpIn = mlpNormed;
            SDVariable mlpDelta1 = null;
            SDVariable mlpBase1 = null;
            if (weights.containsKey(lp + "mlp_conv.base_kernel")
                    && weights.containsKey(lp + "mlp_conv.kernel_projection.weight")) {
                INDArray baseAll = weights.get(lp + "mlp_conv.base_kernel");
                SDVariable mlpBase0 = varWithDtype(sd, np + "mlp_conv.base0",
                        baseAll.slice(0).dup('c'), dtype);
                mlpBase1 = varWithDtype(sd, np + "mlp_conv.base1",
                        baseAll.slice(1).dup('c'), dtype);
                SDVariable mlpProjW = varWithDtype(sd, np + "mlp_conv.proj.weight",
                        weights.get(lp + "mlp_conv.kernel_projection.weight"), dtype);
                SDVariable proj = mmulTensorCore(sd, "dflash_mlp_conv_proj_" + l, mlpNormed, mlpProjW, dtype, dtype);
                SDVariable p0 = proj.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, halfConvProj));
                SDVariable p1 = proj.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(halfConvProj, 2 * halfConvProj));
                SDVariable mlpDelta0 = sd.reshape("dflash_mlp_conv_d0_" + l, p0, convDeltaShape);
                mlpDelta1 = sd.reshape("dflash_mlp_conv_d1_" + l, p1, convDeltaShape);
                mlpIn = new DFlashGroupedConv(sd, mlpNormed, mlpDelta0, mlpBase0,
                        cfg.blockSize, cfg.convGroupSize, cfg.convTaps).outputVariable();
                sd.updateVariableNameAndReference(mlpIn, "dflash_mlp_conv_pre_" + l);
            }

            SDVariable wGate = varWithDtype(sd, np + "gate_proj.weight", requireWeight(weights, lp + "mlp.gate_proj.weight"), dtype);
            SDVariable wUp = varWithDtype(sd, np + "up_proj.weight", requireWeight(weights, lp + "mlp.up_proj.weight"), dtype);
            SDVariable wDown = varWithDtype(sd, np + "down_proj.weight", requireWeight(weights, lp + "mlp.down_proj.weight"), dtype);

            SDVariable gate = mmulTensorCore(sd, "dflash_mlp_gate_" + l, mlpIn, wGate, dtype, dtype);
            SDVariable up = mmulTensorCore(sd, "dflash_mlp_up_" + l, mlpIn, wUp, dtype, dtype);
            SDVariable gated = sd.nn().silu("dflash_mlp_silu_" + l, gate).mul("dflash_mlp_gated_" + l, up);
            SDVariable mlpOut = mmulTensorCore(sd, "dflash_mlp_down_" + l, gated, wDown, dtype, dtype);
            if (mlpDelta1 != null && mlpBase1 != null) {
                mlpOut = new DFlashGroupedConv(sd, mlpOut, mlpDelta1, mlpBase1,
                        cfg.blockSize, cfg.convGroupSize, cfg.convTaps).outputVariable();
                sd.updateVariableNameAndReference(mlpOut, "dflash_mlp_conv_post_" + l);
            }
            hidden = hidden.add("dflash_mlp_res_" + l, mlpOut);

            // Context KV materialization branch for layer l (projects target_hidden directly without input_layernorm/conv)
            SDVariable ctxK = sd.reshape("dflash_ctx_k_heads_" + l,
                    mmulTensorCore(sd, "dflash_ctx_k_proj_" + l, kvCtxHidden, wk, dtype, dtype), kvShapeCtx);
            SDVariable ctxV = sd.reshape("dflash_ctx_v_heads_" + l,
                    mmulTensorCore(sd, "dflash_ctx_v_proj_" + l, kvCtxHidden, wv, dtype, dtype), kvShapeCtx);
            if (kNormW != null) {
                ctxK = sd.nn().rmsNorm("dflash_ctx_k_norm_" + l, ctxK, kNormW, cfg.rmsNormEps);
            }
            ctxK = sd.nn().fusedRoPE("dflash_ctx_k_rope_" + l, ctxK, kvPosOffset,
                    cfg.ropeType, cfg.ropeTheta, 1.0, cfg.ropeDim);
            if (ctxK.dataType() != dtype) {
                ctxK = GGMLDTypePolicy.castTo(ctxK, ctxKeyOutName(l), dtype);
            } else {
                sd.identity(ctxKeyOutName(l), ctxK);
            }
            if (ctxV.dataType() != dtype) {
                ctxV = GGMLDTypePolicy.castTo(ctxV, ctxValueOutName(l), dtype);
            } else {
                sd.identity(ctxValueOutName(l), ctxV);
            }
            newOutputs.add(ctxKeyOutName(l));
            newOutputs.add(ctxValueOutName(l));
        }

        // 4. Final RMSNorm -> tail slice [1, 1..blockSize-1, D] -> shared LM head + candidate selector
        SDVariable finalNormed = weights.containsKey("norm.weight")
                ? rmsNorm(sd, hidden, "dflash_final_norm", weights.get("norm.weight"), cfg.rmsNormEps, cfg.useGemmaNorm, dtype)
                : hidden;
        SDVariable tailHidden = finalNormed.get(SDIndex.all(), SDIndex.interval(1, cfg.blockSize), SDIndex.all());
        sd.updateVariableNameAndReference(tailHidden, "dflash_tail_hidden");

        SDVariable lmHeadVar = weights.containsKey("lm_head.weight")
                ? varWithDtype(sd, "dflash.lm_head.weight", weights.get("lm_head.weight"), dtype)
                : baseLmHead;
        SDVariable lmHeadIn = (lmHeadVar.dataType() != null && lmHeadVar.dataType().isFPType()
                && tailHidden.dataType() != lmHeadVar.dataType())
                ? GGMLDTypePolicy.castTo(tailHidden, "dflash_lm_head_in", lmHeadVar.dataType())
                : tailHidden;
        SDVariable draftLogits = mmulTensorCore(
                sd, "dflash_draft_logits", lmHeadIn, lmHeadVar, lmHeadIn.dataType(), DataType.FLOAT);

        INDArray predCbArr = weights.get("candidate_selector.predecessor_codebook");
        INDArray succCbArr = weights.get("candidate_selector.successor_codebook");
        INDArray hiddenProjArr = weights.get("candidate_selector.hidden_projection.weight");
        if (predCbArr != null && succCbArr != null && hiddenProjArr != null) {
            SDVariable hiddenProjW = varWithDtype(sd, "dflash.candidate_selector.hidden_projection.weight", hiddenProjArr, dtype);
            SDVariable projHidden = mmulTensorCore(sd, "dflash_selector_proj", tailHidden, hiddenProjW, dtype, dtype);
            SDVariable predCb = varWithDtype(sd, "dflash.candidate_selector.predecessor_codebook", predCbArr, dtype);
            SDVariable succCb = varWithDtype(sd, "dflash.candidate_selector.successor_codebook", succCbArr, dtype);
            SDVariable selected = new DFlashCandidateSelect(
                    sd, draftLogits, projHidden, predCb, succCb, draftAnchorId,
                    cfg.selectorTopK, cfg.outputMultiplier, cfg.finalLogitSoftcapping).outputVariable();
            sd.updateVariableNameAndReference(selected, DFLASH_DRAFT_IDS_OUT);
        } else {
            // Fallback for DFlash checkpoints without a transition candidate selector: plain greedy argmax.
            SDVariable argmax = sd.argmax(DFLASH_DRAFT_IDS_OUT, draftLogits, -1);
            if (argmax.dataType() != DataType.INT64) {
                argmax = argmax.castTo(DFLASH_DRAFT_IDS_OUT + "_i64", DataType.INT64);
                sd.updateVariableNameAndReference(argmax, DFLASH_DRAFT_IDS_OUT);
            }
        }
        newOutputs.add(DFLASH_DRAFT_IDS_OUT);

        // 5. Embed immutable metadata constant for GenerationPipeline discovery
        // [blockSize, maskTokenId, numLayers, slidingWindow, numKvHeads, headDim]
        sd.constant(DFLASH_META_VAR, Nd4j.createFromArray(new long[]{
                cfg.blockSize,
                cfg.maskTokenId,
                cfg.numLayers,
                cfg.slidingWindow,
                cfg.numKvHeads,
                cfg.headDim
        }));

        for (String outName : newOutputs) {
            TargetHiddenTapper.appendGraphOutput(sd, outName);
        }
        sd.invalidateAllPlanCaches();

        String detail = "layers=" + cfg.numLayers
                + ", blockSize=" + cfg.blockSize
                + ", maskTokenId=" + cfg.maskTokenId
                + ", slidingWindow=" + cfg.slidingWindow
                + ", taps=" + Arrays.toString(cfg.targetLayerIds)
                + ", selectorTopK=" + cfg.selectorTopK
                + ", dtype=" + dtype;
        log.info("[DFLASH2] Attached DFlash2 parallel block-diffusion drafter ({})", detail);
        return new InjectionResult(FORMAT_DFLASH2, cfg.numLayers, detail);
    }

    private static SDVariable[] resolveTargetLayerTaps(SameDiff sd, int[] targetLayerIds, DataType dtype) {
        SDVariable[] taps = new SDVariable[targetLayerIds.length];
        for (int i = 0; i < targetLayerIds.length; i++) {
            int tid = targetLayerIds[i];
            SDVariable tap = null;
            // SGLang Qwen4 DFlash2 convention: target_layer_ids[i] captures the mixed attention input
            // to layer (tid + 1), which Qwen4Architecture emits as model.layers.{tid+1}.hc_attn_mixed.
            String[] candidates = {
                    "model.layers." + (tid + 1) + ".hc_attn_mixed",
                    "layer_out_" + tid,
                    "blk." + tid + ".ffn_out",
                    "blk." + tid + ".layer_out",
                    "blk." + tid + ".out",
                    "ffn_residual_" + tid,
                    "hidden_" + tid
            };
            for (String cand : candidates) {
                if (sd.hasVariable(cand)) {
                    tap = sd.getVariable(cand);
                    break;
                }
            }
            if (tap == null) {
                throw new IllegalStateException("Cannot attach DFlash2 drafter: target layer tap "
                        + tid + " not found (checked model.layers." + (tid + 1)
                        + ".hc_attn_mixed and layer_out_" + tid + ")");
            }
            if (tap.dataType() != dtype) {
                tap = GGMLDTypePolicy.castTo(tap, "dflash_tap_cast_" + i, dtype);
            }
            taps[i] = tap;
        }
        return taps;
    }

    private static SDVariable mmulTensorCore(SameDiff sd, String name, SDVariable activation,
                                             SDVariable weight, DataType computeDtype, DataType outputDtype) {
        MMulTranspose transposeB = MMulTranspose.builder().transposeB(true).build();
        if (outputDtype == DataType.FLOAT && (computeDtype == DataType.HALF || computeDtype == DataType.BFLOAT16)) {
            return new Mmul(sd, activation, weight, transposeB, Mmul.Arithmetic.LEGACY, DataType.FLOAT)
                    .outputVariable().rename(name);
        }
        SDVariable out = new Mmul(sd, activation, weight, transposeB, Mmul.Arithmetic.LEGACY)
                .outputVariable().rename(outputDtype == computeDtype ? name : name + "_raw");
        return out.dataType() == outputDtype ? out : GGMLDTypePolicy.castTo(out, name, outputDtype);
    }

    private static SDVariable varWithDtype(SameDiff sd, String name, INDArray arr, DataType dtype) {
        INDArray adapted = arr.dataType() == dtype ? arr : arr.castTo(dtype);
        return sd.var(name, adapted);
    }

    private static SDVariable normWeightVar(SameDiff sd, String name, INDArray weight,
                                            boolean useGemmaNorm, DataType dtype) {
        INDArray adapted = useGemmaNorm
                ? weight.castTo(DataType.FLOAT).add(1.0).castTo(dtype)
                : (weight.dataType() == dtype ? weight : weight.castTo(dtype));
        return sd.var(name, adapted);
    }

    private static SDVariable rmsNorm(SameDiff sd, SDVariable x, String name, INDArray weight,
                                      float eps, boolean useGemmaNorm, DataType dtype) {
        SDVariable w = normWeightVar(sd, name + ".weight", weight, useGemmaNorm, dtype);
        SDVariable xIn = x.dataType() == dtype ? x : GGMLDTypePolicy.castTo(x, name + "_in", dtype);
        return sd.nn().rmsNorm(name, xIn, w, eps);
    }

    private static INDArray requireWeight(Map<String, INDArray> weights, String key) {
        INDArray arr = weights.get(key);
        if (arr == null) {
            throw new IllegalStateException("DFlash2 checkpoint is missing required tensor '" + key + "'");
        }
        return arr;
    }

    private static Map<String, INDArray> normalizeKeys(Map<String, INDArray> raw) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : raw.entrySet()) {
            String k = e.getKey();
            if (k == null || e.getValue() == null) continue;
            if (k.startsWith("model.")) {
                k = k.substring("model.".length());
            }
            out.put(k, e.getValue());
        }
        return out;
    }

    private static DataType resolveWorkingDtype(SameDiff sd, Map<String, INDArray> weights) {
        INDArray fc = weights.get("fc.weight");
        if (fc != null && fc.dataType().isFPType()) {
            return fc.dataType();
        }
        return TargetHiddenTapper.inferWorkingDtype(sd);
    }

    private static final class DFlash2Config {
        int hiddenSize;
        int numLayers;
        int numAttentionHeads;
        int numKvHeads;
        int headDim;
        int blockSize;
        long maskTokenId;
        int slidingWindow;
        int convTaps;
        int convGroupSize;
        int numConvGroups;
        int selectorTopK;
        double outputMultiplier;
        double finalLogitSoftcapping;
        float rmsNormEps;
        boolean useGemmaNorm;
        int ropeType;
        float ropeTheta;
        int ropeDim;
        int[] targetLayerIds;
    }

    @SuppressWarnings("unchecked")
    private static DFlash2Config parseConfig(Map<String, Object> configMap, Map<String, INDArray> weights) {
        Map<String, Object> root = configMap != null ? configMap : Collections.emptyMap();
        Map<String, Object> dc = root.get("dflash_config") instanceof Map
                ? (Map<String, Object>) root.get("dflash_config")
                : Collections.emptyMap();

        DFlash2Config c = new DFlash2Config();
        INDArray fc = requireWeight(weights, "fc.weight");
        c.hiddenSize = optInt(root, "hidden_size", (int) fc.size(0));

        int inferredLayers = 0;
        while (weights.containsKey("layers." + inferredLayers + ".self_attn.q_proj.weight")) {
            inferredLayers++;
        }
        c.numLayers = optInt(root, "num_hidden_layers", inferredLayers);
        if (c.numLayers <= 0) {
            throw new IllegalStateException("DFlash2 checkpoint has 0 layers");
        }

        INDArray q0 = requireWeight(weights, "layers.0.self_attn.q_proj.weight");
        INDArray k0 = requireWeight(weights, "layers.0.self_attn.k_proj.weight");
        INDArray qn0 = weights.get("layers.0.self_attn.q_norm.weight");
        int inferredHeadDim = qn0 != null ? (int) qn0.length() : 128;
        c.headDim = optInt(root, "head_dim", inferredHeadDim);
        c.numAttentionHeads = optInt(root, "num_attention_heads", (int) (q0.size(0) / c.headDim));
        c.numKvHeads = optInt(root, "num_key_value_heads", (int) (k0.size(0) / c.headDim));

        c.blockSize = optInt(dc, "block_size", optInt(root, "block_size", 8));
        c.maskTokenId = optLong(dc, "mask_token_id", optLong(root, "mask_token_id", 248077L));
        boolean useSw = optBool(root, "use_sliding_window", true);
        c.slidingWindow = useSw ? optInt(root, "sliding_window", 2048) : 0;

        c.convTaps = optInt(dc, "conv_kernel_size", 2);
        c.convGroupSize = optInt(dc, "conv_group_size", 16);
        if (c.hiddenSize % c.convGroupSize != 0) {
            throw new IllegalStateException("DFlash2 conv_group_size=" + c.convGroupSize
                    + " does not divide hidden_size=" + c.hiddenSize);
        }
        c.numConvGroups = c.hiddenSize / c.convGroupSize;

        c.selectorTopK = optInt(dc, "selector_top_k", 16);
        c.outputMultiplier = optDouble(dc, "output_multiplier", 1.0);
        c.finalLogitSoftcapping = optDouble(dc, "final_logit_softcapping", 0.0);
        c.rmsNormEps = (float) optDouble(root, "rms_norm_eps", 1e-6);
        c.useGemmaNorm = optBool(root, "use_gemma_norm", false);

        boolean neox = optBool(root, "rope_is_neox_style", optBool(root, "is_neox_style", true));
        c.ropeType = neox ? 2 : 0;
        c.ropeTheta = (float) optDouble(root, "rope_theta", 10_000_000.0);
        double partialRotary = optDouble(root, "partial_rotary_factor", 1.0);
        c.ropeDim = Math.max(1, (int) Math.round(c.headDim * partialRotary));

        Object rawTaps = dc.get("target_layer_ids");
        if (rawTaps instanceof List) {
            List<?> list = (List<?>) rawTaps;
            c.targetLayerIds = new int[list.size()];
            for (int i = 0; i < list.size(); i++) {
                c.targetLayerIds[i] = ((Number) list.get(i)).intValue();
            }
        } else {
            int numTaps = (int) (fc.size(1) / c.hiddenSize);
            c.targetLayerIds = new int[numTaps];
            for (int i = 0; i < numTaps; i++) {
                c.targetLayerIds[i] = i;
            }
        }
        return c;
    }

    private static int optInt(Map<String, Object> m, String key, int def) {
        if (m == null) return def;
        Object v = m.get(key);
        return v instanceof Number ? ((Number) v).intValue() : def;
    }

    private static long optLong(Map<String, Object> m, String key, long def) {
        if (m == null) return def;
        Object v = m.get(key);
        return v instanceof Number ? ((Number) v).longValue() : def;
    }

    private static double optDouble(Map<String, Object> m, String key, double def) {
        if (m == null) return def;
        Object v = m.get(key);
        return v instanceof Number ? ((Number) v).doubleValue() : def;
    }

    private static boolean optBool(Map<String, Object> m, String key, boolean def) {
        if (m == null) return def;
        Object v = m.get(key);
        return v instanceof Boolean ? (Boolean) v : def;
    }
}
