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
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.shape.Permute;
import org.nd4j.linalg.api.ops.impl.shape.Transpose;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DFlashCandidateSelect;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DFlashGroupedConv;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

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
    public static final String FORMAT_DSPARK = "DSPARK";

    public static final String DFLASH_META_VAR = "dflash_meta";
    public static final String DFLASH_TARGET_HIDDEN_OUT = "dflash_target_hidden_states";
    public static final String DFLASH_INPUT_IDS_IN = "dflash_input_ids";
    public static final String DFLASH_ANCHOR_ID_IN = "dflash_anchor_id";
    public static final String DFLASH_POSITION_OFFSET_IN = "dflash_position_offset";
    public static final String DFLASH_CACHE_POSITION_IN = "dflash_cache_position";
    public static final String DFLASH_CAUSAL_MASK_IN = "dflash_causal_mask";
    public static final String DFLASH_MTP_LOGITS_IN = "dflash_mtp_logits";
    public static final String DFLASH_DRAFT_LOGITS_NAME = "dflash_draft_logits";
    public static final String DFLASH_DRAFT_REFINED_LOGITS_OUT = "dflash_draft_refined_logits";
    public static final String DFLASH_DRAFT_CONFIDENCE_OUT = "dflash_draft_confidence";
    public static final String DFLASH_DRAFT_IDS_OUT = "dflash_draft_ids";
    public static final String DFLASH_VOCAB_SHORTLIST_VAR = "dflash.vocab_shortlist";
    public static final String DFLASH_SHORTLIST_LM_HEAD_VAR = "dflash.shortlist_lm_head.weight";

    public static final String MOHP_SYS_PROP = "nd4j.dflash2.mohp";
    public static final String MOHP_WEIGHT_PROP = "nd4j.dflash2.mohpWeight";
    public static final String MOHP_SHARPNESS_PROP = "nd4j.dflash2.mohpSharpness";
    public static final String MOHP_EXTRA_PROP = "nd4j.dflash2.mohpExtraCandidates";
    public static final String VOCAB_SHORTLIST_PROP = "nd4j.dflash2.vocabShortlist";

    public static final double DEFAULT_MOHP_WEIGHT = 0.30;
    public static final double DEFAULT_MOHP_SHARPNESS = 1.75;
    public static final int DEFAULT_MOHP_EXTRA_CANDIDATES = 2;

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

        // 4. Final RMSNorm -> draft slice -> shared LM head + DSpark Markov/Confidence or DFlash2 selector
        SDVariable finalNormed = weights.containsKey("norm.weight")
                ? rmsNorm(sd, hidden, "dflash_final_norm", weights.get("norm.weight"), cfg.rmsNormEps, cfg.useGemmaNorm, dtype)
                : hidden;
        int draftBeg = (cfg.isDspark && cfg.sampleFromAnchor) ? 0 : 1;
        int numDraftSlots = cfg.blockSize - draftBeg;
        SDVariable tailHidden = draftBeg == 0
                ? sd.identity("dflash_tail_hidden", finalNormed)
                : finalNormed.get(SDIndex.all(), SDIndex.interval(draftBeg, cfg.blockSize), SDIndex.all());
        if (draftBeg != 0) {
            sd.updateVariableNameAndReference(tailHidden, "dflash_tail_hidden");
        }

        SDVariable lmHeadVar = weights.containsKey("lm_head.weight")
                ? varWithDtype(sd, "dflash.lm_head.weight", weights.get("lm_head.weight"), dtype)
                : baseLmHead;
        SDVariable lmHeadIn = (lmHeadVar.dataType() != null && lmHeadVar.dataType().isFPType()
                && tailHidden.dataType() != lmHeadVar.dataType())
                ? GGMLDTypePolicy.castTo(tailHidden, "dflash_lm_head_in", lmHeadVar.dataType())
                : tailHidden;
        SDVariable draftLogits = mmulTensorCore(
                sd, "dflash_draft_logits", lmHeadIn, lmHeadVar, lmHeadIn.dataType(), DataType.FLOAT);

        INDArray markovW1Arr = weights.get("markov_w1.weight");
        INDArray markovW2Arr = weights.get("markov_w2.weight");
        INDArray predCbArr = weights.get("candidate_selector.predecessor_codebook");
        INDArray succCbArr = weights.get("candidate_selector.successor_codebook");
        INDArray hiddenProjArr = weights.get("candidate_selector.hidden_projection.weight");
        if (markovW1Arr != null && markovW2Arr != null) {
            buildDSparkMarkovAndConfidenceHeads(
                    sd, weights, cfg, dtype, tailHidden, draftLogits, draftAnchorId,
                    markovW1Arr, markovW2Arr, numDraftSlots, newOutputs);
        } else if (predCbArr != null && succCbArr != null && hiddenProjArr != null) {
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
        // [blockSize, maskTokenId, numLayers, slidingWindow, numKvHeads, headDim,
        //  isDspark, hasConfidenceHead, sampleFromAnchor, markovRank]
        sd.constant(DFLASH_META_VAR, Nd4j.createFromArray(new long[]{
                cfg.blockSize,
                cfg.maskTokenId,
                cfg.numLayers,
                cfg.slidingWindow,
                cfg.numKvHeads,
                cfg.headDim,
                cfg.isDspark ? 1L : 0L,
                cfg.hasConfidenceHead ? 1L : 0L,
                cfg.sampleFromAnchor ? 1L : 0L,
                cfg.markovRank
        }));

        for (String outName : newOutputs) {
            TargetHiddenTapper.appendGraphOutput(sd, outName);
        }
        sd.invalidateAllPlanCaches();

        String format = cfg.isDspark ? FORMAT_DSPARK : FORMAT_DFLASH2;
        String detail = "format=" + format
                + ", layers=" + cfg.numLayers
                + ", blockSize=" + cfg.blockSize
                + ", maskTokenId=" + cfg.maskTokenId
                + ", slidingWindow=" + cfg.slidingWindow
                + ", taps=" + Arrays.toString(cfg.targetLayerIds)
                + (cfg.isDspark
                    ? (", markovRank=" + cfg.markovRank
                        + ", hasConfidenceHead=" + cfg.hasConfidenceHead
                        + ", sampleFromAnchor=" + cfg.sampleFromAnchor)
                    : (", selectorTopK=" + cfg.selectorTopK))
                + ", dtype=" + dtype;
        log.info("[{}] Attached parallel block-diffusion drafter ({})", format, detail);
        return new InjectionResult(format, cfg.numLayers, detail);
    }

    /**
     * Attaches the DSpark (arXiv:2607.05147) semi-autoregressive rank-R Markov bigram head and
     * optional scalar confidence early-exit head, matching {@code llama.cpp/src/models/dspark.cpp}.
     *
     * <p>For each draft position {@code p = 0..numDraftSlots-1} starting from {@code prev = anchor}:</p>
     * <ol>
     *   <li>{@code markov_p = markov_w1[prev]} ({@code [B, R]})</li>
     *   <li>{@code logits_p = base_logits[:, p, :] + markov_p @ markov_w2^T (+ markov_w2.bias)}</li>
     *   <li>If {@code conf_proj.weight} is present:
     *       {@code conf_p = sigmoid(alpha * (concat([tailHidden[:, p, :], markov_p]) @ conf_proj^T + b))}</li>
     *   <li>{@code tok_p = argmax(logits_p, axis=-1)}; {@code prev = tok_p}</li>
     * </ol>
     */
    private static void buildDSparkMarkovAndConfidenceHeads(
            SameDiff sd,
            Map<String, INDArray> weights,
            DFlash2Config cfg,
            DataType dtype,
            SDVariable tailHidden,
            SDVariable draftLogits,
            SDVariable draftAnchorId,
            INDArray markovW1Arr,
            INDArray markovW2Arr,
            int numDraftSlots,
            List<String> newOutputs) {
        int rank = cfg.markovRank;
        // Orient markov_w1 as [V_in, R] for row gather
        INDArray w1Table = markovW1Arr;
        if (w1Table.rank() == 2 && w1Table.size(0) == rank && w1Table.size(1) != rank) {
            w1Table = w1Table.transpose().dup('c');
        }
        SDVariable w1Var = varWithDtype(sd, "dflash.markov_w1.weight", w1Table, dtype);

        // Orient markov_w2 as [V_draft, R] for QuantizedLinear.matMulFloatOutput (x [B, R] @ W^T [R, V_draft])
        String w2Key = "markov_w2.weight";
        SDVariable w2Var;
        if (weights.containsKey(w2Key + ".__q__")) {
            w2Var = sd.var("dflash." + w2Key, markovW2Arr);
        } else {
            INDArray w2Mat = markovW2Arr;
            if (w2Mat.rank() == 2 && w2Mat.size(0) == rank && w2Mat.size(1) != rank) {
                w2Mat = w2Mat.transpose().dup('c');
            }
            w2Var = varWithDtype(sd, "dflash." + w2Key, w2Mat, dtype);
        }
        SDVariable w2BiasVar = weights.containsKey("markov_w2.bias")
                ? varWithDtype(sd, "dflash.markov_w2.bias", weights.get("markov_w2.bias"), DataType.FLOAT)
                : null;

        String confKey = "conf_proj.weight";
        INDArray confProjArr = weights.get(confKey);
        boolean hasConf = cfg.hasConfidenceHead && confProjArr != null;
        SDVariable confProjVar = null;
        SDVariable confBiasVar = null;
        if (hasConf) {
            if (weights.containsKey(confKey + ".__q__")) {
                confProjVar = sd.var("dflash." + confKey, confProjArr);
            } else {
                INDArray confMat = confProjArr;
                int expectedFeat = cfg.hiddenSize + rank;
                if (confMat.rank() == 2 && confMat.size(0) == expectedFeat && confMat.size(1) == 1) {
                    confMat = confMat.transpose().dup('c');
                }
                confProjVar = varWithDtype(sd, "dflash." + confKey, confMat, dtype);
            }
            if (weights.containsKey("conf_proj.bias")) {
                confBiasVar = varWithDtype(sd, "dflash.conf_proj.bias", weights.get("conf_proj.bias"), DataType.FLOAT);
            }
        }

        SDVariable prev = draftAnchorId;
        SDVariable[] tokSteps = new SDVariable[numDraftSlots];
        SDVariable[] logitSteps = new SDVariable[numDraftSlots];
        SDVariable[] confSteps = hasConf ? new SDVariable[numDraftSlots] : null;

        for (int p = 0; p < numDraftSlots; p++) {
            SDVariable markov = sd.gather("dspark_w1_" + p, w1Var, prev, 0);
            if (markov.dataType() != dtype) {
                markov = GGMLDTypePolicy.castTo(markov, "dspark_w1_cast_" + p, dtype);
            }

            SDVariable bias = QuantizedLinear.matMulFloatOutput(
                    sd, "dspark_w2_" + p, markov, w2Var, weights, w2Key, dtype);
            if (w2BiasVar != null) {
                bias = bias.add("dspark_w2_b_" + p, w2BiasVar);
            }

            SDVariable baseP = draftLogits.get(SDIndex.all(), SDIndex.point(p), SDIndex.all());
            SDVariable col = baseP.add("dspark_logits_" + p, bias);
            if (cfg.finalLogitSoftcapping > 0.0) {
                col = sd.math().tanh("dspark_softcap_tanh_" + p, col.div(cfg.finalLogitSoftcapping))
                        .mul("dspark_softcap_" + p, cfg.finalLogitSoftcapping);
            }
            logitSteps[p] = col;

            if (hasConf) {
                SDVariable hiddenP = tailHidden.get(SDIndex.all(), SDIndex.point(p), SDIndex.all());
                if (hiddenP.dataType() != dtype) {
                    hiddenP = GGMLDTypePolicy.castTo(hiddenP, "dspark_conf_h_cast_" + p, dtype);
                }
                SDVariable feat = sd.concat("dspark_conf_feat_" + p, -1, hiddenP, markov);
                SDVariable confP = QuantizedLinear.matMulFloatOutput(
                        sd, "dspark_conf_mm_" + p, feat, confProjVar, weights, confKey, dtype);
                if (confBiasVar != null) {
                    confP = confP.add("dspark_conf_b_" + p, confBiasVar);
                }
                if (cfg.confidenceHeadAlpha != 1.0) {
                    confP = confP.mul("dspark_conf_alpha_" + p, cfg.confidenceHeadAlpha);
                }
                confSteps[p] = sd.nn().sigmoid("dspark_conf_sig_" + p, confP); // [B, 1]
            }

            SDVariable tokP = sd.argmax("dspark_tok_" + p, col, -1);
            if (tokP.dataType() != DataType.INT64) {
                tokP = tokP.castTo("dspark_tok_i64_" + p, DataType.INT64);
            }
            tokSteps[p] = tokP;
            prev = tokP;
        }

        SDVariable draftIds = numDraftSlots == 1
                ? sd.expandDims(DFLASH_DRAFT_IDS_OUT, tokSteps[0], 1)
                : sd.stack(DFLASH_DRAFT_IDS_OUT, 1, tokSteps);
        if (draftIds.dataType() != DataType.INT64) {
            draftIds = draftIds.castTo(DFLASH_DRAFT_IDS_OUT + "_i64", DataType.INT64);
            sd.updateVariableNameAndReference(draftIds, DFLASH_DRAFT_IDS_OUT);
        }

        SDVariable refinedLogits = numDraftSlots == 1
                ? sd.expandDims(DFLASH_DRAFT_REFINED_LOGITS_OUT, logitSteps[0], 1)
                : sd.stack(DFLASH_DRAFT_REFINED_LOGITS_OUT, 1, logitSteps);
        newOutputs.add(DFLASH_DRAFT_REFINED_LOGITS_OUT);

        if (hasConf) {
            if (numDraftSlots == 1) {
                sd.identity(DFLASH_DRAFT_CONFIDENCE_OUT, confSteps[0]);
            } else {
                sd.concat(DFLASH_DRAFT_CONFIDENCE_OUT, 1, confSteps);
            }
            newOutputs.add(DFLASH_DRAFT_CONFIDENCE_OUT);
        }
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
            if ("enc.output_norm.weight".equals(k)) {
                k = "hidden_norm.weight";
            } else if ("output_norm.weight".equals(k)) {
                k = "norm.weight";
            } else if ("token_embd.weight".equals(k)) {
                k = "embed_tokens.weight";
            } else if ("output.weight".equals(k)) {
                k = "lm_head.weight";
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

    // ========================================================================
    // On-load MoHP (MTP + DFlash2 token-1 fusion) & Draft Vocab Shortlist rewriters
    // (Zero .sdz re-import required!)
    // ========================================================================

    public static boolean isMohpEnabled() {
        String prop = System.getProperty(MOHP_SYS_PROP);
        if (prop == null || prop.trim().isEmpty()) {
            return true; // Auto-enabled when both DFlash2 and bundled MTP exist on the decoder.
        }
        String norm = prop.trim().toLowerCase();
        return !("false".equals(norm) || "0".equals(norm) || "off".equals(norm));
    }

    public static double configuredMohpWeight() {
        return parseDoubleProp(MOHP_WEIGHT_PROP, DEFAULT_MOHP_WEIGHT);
    }

    public static double configuredMohpSharpness() {
        return parseDoubleProp(MOHP_SHARPNESS_PROP, DEFAULT_MOHP_SHARPNESS);
    }

    public static int configuredMohpExtraCandidates() {
        return parseIntProp(MOHP_EXTRA_PROP, DEFAULT_MOHP_EXTRA_CANDIDATES);
    }

    public static int configuredVocabShortlistSize() {
        return parseIntProp(VOCAB_SHORTLIST_PROP, 0);
    }

    /**
     * On-load rewrite: slices {@code dflash_draft_logits}'s LM head to a draft vocabulary shortlist
     * (when {@code -Dnd4j.dflash2.vocabShortlist=N} is set with {@code 0 < N < V}) and attaches
     * {@code dflash.vocab_shortlist} onto {@code dflash_candidate_select}. Must run BEFORE
     * {@code MtpDraftLmHeadQuantizer} so NVFP4 quantization runs only on the narrowed shortlist slice.
     */
    public static boolean maybeApplyVocabShortlist(SameDiff decoder) {
        int shortlistSize = configuredVocabShortlistSize();
        if (shortlistSize <= 0) {
            return false;
        }
        return applyVocabShortlist(decoder, shortlistSize);
    }

    public static boolean applyVocabShortlist(SameDiff decoder, int prefixShortlistSize) {
        if (decoder == null || prefixShortlistSize <= 0) {
            return false;
        }
        long[] ids = new long[prefixShortlistSize];
        for (int i = 0; i < prefixShortlistSize; i++) {
            ids[i] = i;
        }
        return applyVocabShortlist(decoder, ids);
    }

    /**
     * Rewrites {@code dflash_draft_logits} to project only {@code vocabIds} and attaches the
     * {@code dflash.vocab_shortlist} mapping tensor to {@code dflash_candidate_select}.
     * Supports dense {@link Mmul} (arbitrary {@code vocabIds}) and contiguous prefix {@link GgmlQMatMul}.
     */
    public static boolean applyVocabShortlist(SameDiff decoder, long[] vocabIds) {
        if (decoder == null || vocabIds == null || vocabIds.length == 0
                || !decoder.hasVariable(DFLASH_DRAFT_LOGITS_NAME)
                || !decoder.hasVariable(DFLASH_DRAFT_IDS_OUT)) {
            return false;
        }
        if (decoder.hasVariable(DFLASH_VOCAB_SHORTLIST_VAR)) {
            return true;
        }
        Variable idsVar = decoder.getVariables().get(DFLASH_DRAFT_IDS_OUT);
        if (idsVar == null || idsVar.getOutputOfOp() == null) {
            return false;
        }
        SameDiffOp selSdOp = decoder.getOps().get(idsVar.getOutputOfOp());
        if (selSdOp == null || !(selSdOp.getOp() instanceof DFlashCandidateSelect)) {
            return false;
        }
        Variable logitsVar = decoder.getVariables().get(DFLASH_DRAFT_LOGITS_NAME);
        if (logitsVar == null || logitsVar.getOutputOfOp() == null) {
            return false;
        }
        String logitsOpName = logitsVar.getOutputOfOp();
        SameDiffOp logitsSdOp = decoder.getOps().get(logitsOpName);
        if (logitsSdOp == null || logitsSdOp.getInputsToOp() == null || logitsSdOp.getInputsToOp().size() < 2) {
            return false;
        }

        final int shortV = vocabIds.length;
        boolean contiguousPrefix = true;
        for (int i = 0; i < shortV; i++) {
            if (vocabIds[i] != i) {
                contiguousPrefix = false;
                break;
            }
        }

        if (logitsSdOp.getOp() instanceof GgmlQMatMul) {
            if (!contiguousPrefix) {
                log.warn("[DFLASH2-SHORTLIST] Non-contiguous shortlist requires dense draft LM head; skipping GGML head");
                return false;
            }
            GgmlQMatMul qmm = (GgmlQMatMul) logitsSdOp.getOp();
            if (qmm.numIArguments() < 4) return false;
            int quantType = qmm.getIArgument(0).intValue();
            long fullV = qmm.getIArgument(1);
            long K = qmm.getIArgument(2);
            long outDtypeCode = qmm.getIArgument(3);
            if (shortV >= fullV) return false;
            String origWName = logitsSdOp.getInputsToOp().get(1);
            INDArray origW = decoder.getArrForVarName(origWName);
            if (origW == null) return false;
            long rowBytes = (K / GgmlQMatMul.elemsPerBlock(quantType)) * GgmlQMatMul.bytesPerBlock(quantType);
            long sliceBytes = (long) shortV * rowBytes;
            if (sliceBytes > origW.length()) return false;
            INDArray slicedW = origW.get(NDArrayIndex.interval(0, sliceBytes)).dup('c');
            decoder.constant(DFLASH_SHORTLIST_LM_HEAD_VAR, slicedW);

            GgmlQMatMul newQmm = new GgmlQMatMul();
            newQmm.setOwnName(logitsOpName);
            newQmm.setSameDiff(decoder);
            newQmm.addIArgument(quantType, shortV, K, outDtypeCode);
            replaceInput(decoder, logitsOpName, logitsSdOp, 1, DFLASH_SHORTLIST_LM_HEAD_VAR);
            logitsSdOp.setOp(newQmm);
        } else if (logitsSdOp.getOp() instanceof Mmul) {
            String wInputName = logitsSdOp.getInputsToOp().get(1);
            Mmul origMmul = (Mmul) logitsSdOp.getOp();
            boolean transposeB = origMmul.numIArguments() > 1 && origMmul.getIArgument(1) > 0;
            String resolvedWName = wInputName;
            boolean unpermuted = false;
            Variable wv = decoder.getVariables().get(wInputName);
            if (!transposeB && wv != null && wv.getOutputOfOp() != null) {
                SameDiffOp wOp = decoder.getOps().get(wv.getOutputOfOp());
                if (wOp != null && (wOp.getOp() instanceof Permute || wOp.getOp() instanceof Transpose)
                        && wOp.getInputsToOp() != null && !wOp.getInputsToOp().isEmpty()) {
                    resolvedWName = wOp.getInputsToOp().get(0);
                    unpermuted = true;
                }
            }
            INDArray origW = decoder.getArrForVarName(resolvedWName);
            if (origW == null || origW.rank() != 2) return false;
            long fullV = origW.size(0);
            if (shortV >= fullV) return false;
            for (long id : vocabIds) {
                if (id < 0 || id >= fullV) {
                    throw new IllegalArgumentException("Shortlist token ID out of range: " + id + " vs vocab " + fullV);
                }
            }
            INDArray slicedW;
            if (contiguousPrefix) {
                slicedW = origW.get(NDArrayIndex.interval(0, shortV), NDArrayIndex.all()).dup('c');
            } else {
                slicedW = Nd4j.createUninitialized(origW.dataType(), shortV, origW.size(1));
                for (int i = 0; i < shortV; i++) {
                    slicedW.putRow(i, origW.getRow(vocabIds[i]));
                }
            }
            decoder.constant(DFLASH_SHORTLIST_LM_HEAD_VAR, slicedW);
            if (unpermuted || transposeB) {
                // Keep exact original Mmul attributes (arithmetic, output dtype) while ensuring transposeB=true.
                replaceInput(decoder, logitsOpName, logitsSdOp, 1, DFLASH_SHORTLIST_LM_HEAD_VAR);
                if (!transposeB) {
                    origMmul.clearIArguments();
                    origMmul.addIArgument(0, 1, 0);
                }
            } else {
                INDArray slicedWT = slicedW.transpose().dup('c');
                slicedW.close();
                decoder.associateArrayWithVariable(slicedWT, DFLASH_SHORTLIST_LM_HEAD_VAR);
                replaceInput(decoder, logitsOpName, logitsSdOp, 1, DFLASH_SHORTLIST_LM_HEAD_VAR);
            }
        } else {
            return false;
        }

        INDArray shortlistArr = Nd4j.createFromArray(vocabIds);
        decoder.constant(DFLASH_VOCAB_SHORTLIST_VAR, shortlistArr);
        appendInput(decoder, idsVar.getOutputOfOp(), selSdOp, DFLASH_VOCAB_SHORTLIST_VAR);
        decoder.invalidateAllPlanCaches();
        log.info("[DFLASH2-SHORTLIST] Applied draft vocab shortlist ({} rows, contiguousPrefix={})",
                shortV, contiguousPrefix);
        return true;
    }

    /**
     * On-load rewrite: attaches MoHP token-1 fusion placeholder {@code dflash_mtp_logits} onto
     * {@code dflash_candidate_select} when both DFlash2 and bundled MTP exist on {@code decoder}.
     */
    public static boolean maybeAttachMohp(SameDiff decoder) {
        if (!isMohpEnabled()) {
            return false;
        }
        return attachMohp(decoder, configuredMohpWeight(), configuredMohpSharpness(), configuredMohpExtraCandidates());
    }

    public static boolean attachMohp(SameDiff decoder, double mtpWeight, double sharpness, int extraCandidates) {
        if (decoder == null || mtpWeight <= 0.0 || sharpness <= 0.0
                || !decoder.hasVariable(DFLASH_DRAFT_IDS_OUT)
                || !decoder.hasVariable("mtp_logits")) {
            return false;
        }
        if (decoder.hasVariable(DFLASH_MTP_LOGITS_IN)) {
            return true;
        }
        Variable idsVar = decoder.getVariables().get(DFLASH_DRAFT_IDS_OUT);
        if (idsVar == null || idsVar.getOutputOfOp() == null) {
            return false;
        }
        String selOpName = idsVar.getOutputOfOp();
        SameDiffOp selSdOp = decoder.getOps().get(selOpName);
        if (selSdOp == null || !(selSdOp.getOp() instanceof DFlashCandidateSelect)) {
            return false;
        }
        List<String> selInputs = selSdOp.getInputsToOp();
        if (selInputs == null || selInputs.size() < 5) {
            return false;
        }
        INDArray predCb = decoder.getArrForVarName(selInputs.get(2));
        if (predCb == null || predCb.rank() != 2) {
            return false;
        }
        long fullVocab = predCb.size(0);
        SDVariable mtpLogitsVar = decoder.getVariable("mtp_logits");
        DataType mtpDtype = (mtpLogitsVar != null && mtpLogitsVar.dataType() != null && mtpLogitsVar.dataType().isFPType())
                ? mtpLogitsVar.dataType() : DataType.FLOAT;

        decoder.placeHolder(DFLASH_MTP_LOGITS_IN, mtpDtype, -1, 1, fullVocab);
        DFlashCandidateSelect selOp = (DFlashCandidateSelect) selSdOp.getOp();
        long topK = selOp.numIArguments() >= 1 ? selOp.getIArgument(0) : 16L;
        double outMult = selOp.numTArguments() >= 1 ? selOp.getTArgument(0) : 1.0;
        double softcap = selOp.numTArguments() >= 2 ? selOp.getTArgument(1) : 0.0;

        DFlashCandidateSelect updated = new DFlashCandidateSelect();
        updated.setOwnName(selOpName);
        updated.setSameDiff(decoder);
        updated.addIArgument(topK, Math.max(0, Math.min(16, extraCandidates)));
        updated.addTArgument(outMult, softcap, Math.max(0.0, Math.min(1.0, mtpWeight)), sharpness);
        selSdOp.setOp(updated);
        appendInput(decoder, selOpName, selSdOp, DFLASH_MTP_LOGITS_IN);
        decoder.invalidateAllPlanCaches();
        log.info("[DFLASH2-MOHP] Attached MoHP token-1 fusion (mtpWeight={}, sharpness={}, extra={}, vocab={})",
                mtpWeight, sharpness, extraCandidates, fullVocab);
        return true;
    }

    private static void replaceInput(SameDiff sd, String opName, SameDiffOp sdOp, int idx, String newVarName) {
        List<String> ins = new ArrayList<>(sdOp.getInputsToOp());
        String oldName = ins.get(idx);
        Variable oldVar = sd.getVariables().get(oldName);
        if (oldVar != null && oldVar.getInputsForOp() != null) {
            oldVar.getInputsForOp().remove(opName);
        }
        ins.set(idx, newVarName);
        sdOp.setInputsToOp(ins);
        Variable newVar = sd.getVariables().get(newVarName);
        if (newVar != null) {
            if (newVar.getInputsForOp() == null) newVar.setInputsForOp(new ArrayList<>());
            if (!newVar.getInputsForOp().contains(opName)) newVar.getInputsForOp().add(opName);
        }
    }

    private static void appendInput(SameDiff sd, String opName, SameDiffOp sdOp, String newVarName) {
        List<String> ins = new ArrayList<>(sdOp.getInputsToOp());
        if (!ins.contains(newVarName)) {
            ins.add(newVarName);
            sdOp.setInputsToOp(ins);
        }
        Variable newVar = sd.getVariables().get(newVarName);
        if (newVar != null) {
            if (newVar.getInputsForOp() == null) newVar.setInputsForOp(new ArrayList<>());
            if (!newVar.getInputsForOp().contains(opName)) newVar.getInputsForOp().add(opName);
        }
    }

    private static double parseDoubleProp(String key, double def) {
        String s = System.getProperty(key);
        if (s == null || s.trim().isEmpty()) return def;
        try {
            return Double.parseDouble(s.trim());
        } catch (NumberFormatException e) {
            log.warn("[DFLASH2] Ignoring invalid double {}={}", key, s);
            return def;
        }
    }

    private static int parseIntProp(String key, int def) {
        String s = System.getProperty(key);
        if (s == null || s.trim().isEmpty()) return def;
        try {
            return Integer.parseInt(s.trim());
        } catch (NumberFormatException e) {
            log.warn("[DFLASH2] Ignoring invalid int {}={}", key, s);
            return def;
        }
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
        boolean isDspark;
        int markovRank;
        boolean hasConfidenceHead;
        boolean sampleFromAnchor;
        double confidenceHeadAlpha;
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
        boolean hasGroupedConv = weights.containsKey("layers.0.attention_conv.base_kernel")
                || weights.containsKey("layers.0.mlp_conv.base_kernel");
        if (hasGroupedConv && c.hiddenSize % c.convGroupSize != 0) {
            throw new IllegalStateException("DFlash2 conv_group_size=" + c.convGroupSize
                    + " does not divide hidden_size=" + c.hiddenSize);
        }
        c.numConvGroups = hasGroupedConv ? (c.hiddenSize / c.convGroupSize) : 1;

        c.selectorTopK = optInt(dc, "selector_top_k", 16);
        c.outputMultiplier = optDouble(dc, "output_multiplier", 1.0);
        c.finalLogitSoftcapping = optDouble(dc, "final_logit_softcapping", 0.0);
        c.rmsNormEps = (float) optDouble(root, "rms_norm_eps", 1e-6);
        c.useGemmaNorm = optBool(root, "use_gemma_norm", false);

        Map<String, Object> ropeParams = root.get("rope_parameters") instanceof Map
                ? (Map<String, Object>) root.get("rope_parameters")
                : Collections.emptyMap();
        boolean neox = optBool(root, "rope_is_neox_style", optBool(root, "is_neox_style", true));
        c.ropeType = neox ? 2 : 0;
        c.ropeTheta = (float) optDouble(ropeParams, "rope_theta", optDouble(root, "rope_theta", 10_000_000.0));
        double partialRotary = optDouble(ropeParams, "partial_rotary_factor",
                optDouble(root, "partial_rotary_factor", 1.0));
        int explicitRopeDim = optInt(ropeParams, "rope_dim", optInt(root, "rope_dim", 0));
        c.ropeDim = explicitRopeDim > 0
                ? explicitRopeDim
                : Math.max(1, (int) Math.round(c.headDim * partialRotary));

        // DSpark (arXiv:2607.05147) Markov bigram + scalar confidence head metadata
        INDArray w1 = weights.get("markov_w1.weight");
        INDArray w2 = weights.get("markov_w2.weight");
        c.isDspark = (w1 != null && w2 != null);
        if (c.isDspark) {
            int inferredRank = (w1.rank() == 2) ? (int) Math.min(w1.size(0), w1.size(1)) : 256;
            c.markovRank = optInt(dc, "markov_rank", optInt(root, "markov_rank", inferredRank));
            boolean defaultHasConf = weights.containsKey("conf_proj.weight");
            c.hasConfidenceHead = optBool(dc, "enable_confidence_head",
                    optBool(root, "enable_confidence_head",
                            optBool(root, "has_confidence_head", defaultHasConf)));
            c.sampleFromAnchor = optBool(dc, "sample_from_anchor",
                    optBool(root, "sample_from_anchor", true));
            c.confidenceHeadAlpha = optDouble(dc, "confidence_head_alpha",
                    optDouble(root, "confidence_head_alpha", 1.0));
        } else {
            c.markovRank = 0;
            c.hasConfidenceHead = false;
            c.sampleFromAnchor = false;
            c.confidenceHeadAlpha = 1.0;
        }

        Object rawTaps = dc.get("target_layer_ids");
        if (rawTaps == null) {
            rawTaps = root.get("target_layer_ids");
        }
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
