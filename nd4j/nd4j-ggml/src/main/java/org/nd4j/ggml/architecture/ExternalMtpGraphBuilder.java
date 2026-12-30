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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Attaches an external sidecar MTP / EAGLE-1/2 / EAGLE-3 predictor head directly onto any
 * existing {@link SameDiff} decoder graph, emitting the standard {@code mtp_*} ABI consumed
 * by native {@code AutoregressiveDecode} (CUDA &amp; CPU).
 *
 * <p>Supported sidecar formats:</p>
 * <ul>
 *   <li><b>{@code NEXTN}</b> — Standard NextN head ({@code enorm}, {@code hnorm}, {@code eh_proj}
 *       or split {@code e_proj}/{@code h_proj}, 1 transformer block, optional {@code shared_head_norm}
 *       and {@code shared_head_head}). Reuses base {@code token_embd}, {@code output_norm}, and
 *       {@code lm_head} when omitted.</li>
 *   <li><b>{@code EAGLE}</b> — EAGLE-1 / EAGLE-2 sidecar head ({@code fc.weight} {@code [D, 2*D]},
 *       single {@code midlayer} transformer block, base {@code token_embd} + {@code output_norm} +
 *       {@code lm_head}).</li>
 *   <li><b>{@code EAGLE3}</b> — EAGLE-3 sidecar head (optional 3-layer {@code fc.weight}
 *       {@code [D, 3*D]} attached on the target branch, {@code input_layernorm} + {@code hidden_norm},
 *       2D-input {@code midlayer.self_attn.q/k/v_proj} {@code [out, 2*D]}, SwiGLU MLP, optional
 *       draft-vocab {@code lm_head} + {@code d2t} inverse-gather expansion to target vocab).</li>
 * </ul>
 */
@Slf4j
public final class ExternalMtpGraphBuilder {

    public static final String FORMAT_NEXTN = "NEXTN";
    public static final String FORMAT_EAGLE = "EAGLE";
    public static final String FORMAT_EAGLE3 = "EAGLE3";
    /** Fine-tuned overlay on top of NemoChonk's bundled {@code mtp_layers.0} + optional 3-tap {@code fc_3tap.weight}. */
    public static final String FORMAT_NEMOCHONK_OVERLAY = "EAGLE3_OVERLAY";

    private static final Pattern NEXTN_EH_PROJ_PATTERN = Pattern.compile("^blk\\.([0-9]+)\\.nextn\\.eh_proj\\.weight$");

    private ExternalMtpGraphBuilder() {
    }

    /**
     * Injects normalized sidecar head weights into {@code sd}.
     *
     * <p>Expected canonical key conventions inside {@code headWeights}:</p>
     * <ul>
     *   <li>NextN: {@code blk.0.nextn.enorm.weight}, {@code blk.0.nextn.hnorm.weight},
     *       {@code blk.0.nextn.eh_proj.weight} (or {@code e_proj}/{@code h_proj}),
     *       {@code blk.0.attn_norm.weight}, {@code blk.0.attn_q/k/v/output.weight},
     *       {@code blk.0.ffn_norm.weight}, {@code blk.0.ffn_gate/up/down.weight},
     *       optional {@code blk.0.nextn.shared_head_norm.weight}, {@code blk.0.nextn.shared_head_head.weight}.</li>
     *   <li>EAGLE-1/2: {@code fc.weight} ({@code [D, 2*D]}), optional {@code fc.bias},
     *       {@code blk.0.attn_q/k/v/output.weight}, optional {@code blk.0.attn_norm.weight},
     *       {@code blk.0.ffn_norm.weight}, {@code blk.0.ffn_gate/up/down.weight}.</li>
     *   <li>EAGLE-3: {@code blk.0.attn_q.weight} with {@code inDim == 2*D} (or {@code hidden_norm.weight} / {@code d2t}),
     *       optional {@code fc.weight} ({@code [D, 3*D]}), {@code hidden_norm.weight},
     *       {@code blk.0.attn_norm.weight}, {@code blk.0.attn_q/k/v/output.weight},
     *       {@code blk.0.ffn_norm.weight}, {@code blk.0.ffn_gate/up/down.weight},
     *       optional {@code norm.weight}, {@code lm_head.weight}, {@code d2t}.</li>
     * </ul>
     */
    public static InjectionResult inject(
            SameDiff sd,
            Map<String, INDArray> headWeights,
            ArchitectureConfig headConfig,
            String formatHint) {
        if (sd == null) {
            throw new IllegalArgumentException("Target SameDiff decoder must not be null");
        }
        if (headWeights == null || headWeights.isEmpty()) {
            throw new IllegalArgumentException("External MTP head weights map is empty");
        }
        if (FORMAT_NEMOCHONK_OVERLAY.equals(formatHint)
                || (sd.hasVariable("mtp_logits") && headWeights.containsKey("blk.0.nextn.fc_3tap.weight"))) {
            return applyNemoChonkMtpOverlay(sd, headWeights);
        }
        if (sd.hasVariable("mtp_logits")) {
            log.info("[EXT-MTP] Target graph already exposes mtp_logits; skipping duplicate injection");
            return new InjectionResult("BUNDLED", 1, "already present on decoder graph");
        }

        int hiddenD = TargetHiddenTapper.inferHiddenSize(sd);
        int targetVocab = TargetHiddenTapper.inferVocabSize(sd);
        DataType dtype = TargetHiddenTapper.inferWorkingDtype(sd);
        SDVariable baseEmbed = TargetHiddenTapper.resolveTokenEmbedding(sd);
        SDVariable baseLmHead = TargetHiddenTapper.resolveLmHead(sd);
        SDVariable baseOutNorm = TargetHiddenTapper.resolveOutputNormWeight(sd);
        if (baseEmbed == null || baseLmHead == null) {
            throw new IllegalStateException(
                    "Target decoder graph must contain token embeddings and an LM head to attach an external MTP head");
        }

        String format = detectFormat(headWeights, hiddenD, formatHint);
        TargetHiddenTapper.ensureFullWindowLogits(sd, dtype);

        INDArray eagle3Fc = null;
        INDArray eagle3FcBias = null;
        if (FORMAT_EAGLE3.equals(format)) {
            INDArray fc = headWeights.get("fc.weight");
            if (fc != null && fc.rank() == 2 && fc.size(0) == hiddenD && fc.size(1) == 3L * hiddenD) {
                eagle3Fc = fc;
                eagle3FcBias = headWeights.get("fc.bias");
            }
        }
        TargetHiddenTapper.ensureTargetHiddenStates(sd, dtype, eagle3Fc, eagle3FcBias);

        ArchitectureConfig resolvedCfg = resolveHeadConfig(headConfig, headWeights, hiddenD, targetVocab, format);
        List<String> outputNames = new ArrayList<>();
        if (sd.outputs() != null) {
            outputNames.addAll(sd.outputs());
        }

        if (FORMAT_NEXTN.equals(format)) {
            buildNextNHead(sd, headWeights, resolvedCfg, dtype, baseEmbed, baseLmHead, baseOutNorm, outputNames);
        } else if (FORMAT_EAGLE.equals(format)) {
            buildEagle12Head(sd, headWeights, resolvedCfg, dtype, baseEmbed, baseLmHead, baseOutNorm, outputNames);
        } else {
            buildEagle3Head(sd, headWeights, resolvedCfg, dtype, baseEmbed, baseLmHead, baseOutNorm, targetVocab, outputNames);
        }

        sd.setOutputs(outputNames);
        String detail = "hidden=" + hiddenD + ", kvHeads=" + resolvedCfg.getNumKVHeads()
                + ", headDim=" + resolvedCfg.getHeadDimension()
                + (headWeights.containsKey("d2t") ? ", d2tVocab=" + headWeights.get("d2t").length() : "");
        log.info("[EXT-MTP] Attached external {} predictor head ({})", format, detail);
        return new InjectionResult(format, 1, detail);
    }

    /**
     * Applies a NemoChonk EAGLE-3 MTP overlay (e.g. {@code eagle3_v10_crown.safetensors}) directly onto
     * a loaded NemoChonk decoder that already bundles {@code mtp_layers.0} (including its 512 MXFP4 routed
     * experts), replacing the fine-tuned MTP weights in-place and wiring the 3-tap {@code fc_3tap.weight}
     * residual fusion onto {@code target_hidden_states}.
     */
    private static InjectionResult applyNemoChonkMtpOverlay(SameDiff sd, Map<String, INDArray> overlayWeights) {
        int mtpLayerIdx = -1;
        for (String name : sd.variableMap().keySet()) {
            Matcher m = NEXTN_EH_PROJ_PATTERN.matcher(name);
            if (m.matches()) {
                mtpLayerIdx = Integer.parseInt(m.group(1));
                break;
            }
        }
        if (mtpLayerIdx < 0) {
            throw new IllegalStateException(
                    "NemoChonk EAGLE-3 MTP overlay requires a base decoder with bundled mtp_layers.0 "
                            + "(missing blk.<N>.nextn.eh_proj.weight). Use a checkpoint that retains mtp_layers.0 "
                            + "(e.g. NemoChonk-Nano-95B-A7B-Preview or NVFP4-Spark).");
        }

        int replaced = 0;
        String targetPrefix = "blk." + mtpLayerIdx + ".";
        for (Map.Entry<String, INDArray> e : overlayWeights.entrySet()) {
            String key = e.getKey();
            if (!key.startsWith("blk.0.") || "blk.0.nextn.fc_3tap.weight".equals(key)) {
                continue;
            }
            String targetVarName = targetPrefix + key.substring("blk.0.".length());
            if (!sd.hasVariable(targetVarName)) {
                continue;
            }
            SDVariable existing = sd.getVariable(targetVarName);
            INDArray incoming = e.getValue();
            DataType targetDt = existing.dataType();
            INDArray adapted = (targetDt != null && incoming.dataType() != targetDt)
                    ? incoming.castTo(targetDt) : incoming;
            sd.associateArrayWithVariable(adapted, targetVarName);
            replaced++;
        }

        boolean wired3Tap = false;
        INDArray fc3Tap = overlayWeights.get("blk.0.nextn.fc_3tap.weight");
        if (fc3Tap != null) {
            int hiddenD = (int) fc3Tap.size(0);
            SDVariable mtpTargetPh = sd.getVariable("mtp_target_hidden_states");
            DataType dtype = (mtpTargetPh != null && mtpTargetPh.dataType() != null && mtpTargetPh.dataType().isFPType())
                    ? mtpTargetPh.dataType()
                    : TargetHiddenTapper.inferWorkingDtype(sd);
            int tap0Block = NemoChonkArchitecture.resolveEagle3Tap0Block(mtpLayerIdx);
            int tap1Block = NemoChonkArchitecture.resolveEagle3Tap1Block(mtpLayerIdx);
            SDVariable tap0 = sd.getVariable("attn_norm_" + tap0Block);
            SDVariable tap1 = sd.getVariable("attn_norm_" + tap1Block);
            SDVariable finalHidden = sd.getVariable("last_hidden_state");
            if (tap0 == null || tap1 == null || finalHidden == null) {
                throw new IllegalStateException(
                        "Cannot attach NemoChonk 3-tap fc_3tap: missing tap variables (attn_norm_"
                                + tap0Block + "=" + (tap0 != null) + ", attn_norm_" + tap1Block + "="
                                + (tap1 != null) + ", last_hidden_state=" + (finalHidden != null) + ")");
            }
            SDVariable h0 = NemoChonkArchitecture.unitRmsNorm(sd, "ext_mtp_3tap_h0", tap0, hiddenD, 1e-5);
            SDVariable h1 = NemoChonkArchitecture.unitRmsNorm(sd, "ext_mtp_3tap_h1", tap1, hiddenD, 1e-5);
            SDVariable h2Unit = NemoChonkArchitecture.unitRmsNorm(sd, "ext_mtp_3tap_h2_unit", finalHidden, hiddenD, 1e-5);
            SDVariable hCat = sd.concat("ext_mtp_3tap_cat", -1, h0, h1, h2Unit);
            String fcVarName = targetPrefix + "nextn.fc_3tap.weight";
            INDArray fcAdapted = fc3Tap.dataType() == dtype ? fc3Tap : fc3Tap.castTo(dtype);
            SDVariable fcVar = sd.hasVariable(fcVarName) ? sd.getVariable(fcVarName) : sd.var(fcVarName, fcAdapted);
            if (sd.hasVariable(fcVarName)) {
                sd.associateArrayWithVariable(fcAdapted, fcVarName);
            }
            SDVariable delta;
            if ((dtype == DataType.HALF || dtype == DataType.BFLOAT16) && hasQuantizedTargetOps(sd)) {
                MMulTranspose transposeB = MMulTranspose.builder().transposeB(true).build();
                delta = new Mmul(sd, hCat, fcVar, transposeB, Mmul.Arithmetic.LEGACY)
                        .outputVariable().rename("ext_mtp_3tap_delta");
            } else {
                Map<String, INDArray> fcMap = Collections.singletonMap(fcVarName, fcAdapted);
                delta = QuantizedLinear.matMul(sd, "ext_mtp_3tap_delta", hCat, fcVar, fcMap, fcVarName, dtype);
            }
            SDVariable baseHidden = finalHidden.dataType() == dtype
                    ? finalHidden
                    : GGMLDTypePolicy.castTo(finalHidden, "ext_mtp_3tap_base_cast", dtype);
            SDVariable deltaAligned = delta.dataType() == dtype
                    ? delta
                    : GGMLDTypePolicy.castTo(delta, "ext_mtp_3tap_delta_cast", dtype);
            SDVariable fused = baseHidden.add("ext_mtp_3tap_fused", deltaAligned);
            if (fused.dataType() != dtype) {
                fused = GGMLDTypePolicy.castTo(fused, "ext_mtp_3tap_fused_cast", dtype);
            }

            if (sd.hasVariable(TargetHiddenTapper.TARGET_HIDDEN_STATES)) {
                Variable thVar = sd.getVariables().get(TargetHiddenTapper.TARGET_HIDDEN_STATES);
                String prodOpName = thVar != null ? thVar.getOutputOfOp() : null;
                SameDiffOp prodSdOp = prodOpName != null ? sd.getOps().get(prodOpName) : null;
                if (prodSdOp != null && prodSdOp.getOp() != null
                        && "identity".equalsIgnoreCase(prodSdOp.getOp().opName())) {
                    List<String> oldIns = prodSdOp.getInputsToOp();
                    if (oldIns != null) {
                        for (String oldIn : oldIns) {
                            Variable ov = sd.getVariables().get(oldIn);
                            if (ov != null && ov.getInputsForOp() != null) {
                                ov.getInputsForOp().remove(prodOpName);
                            }
                        }
                    }
                    prodSdOp.setInputsToOp(new ArrayList<>(Collections.singletonList(fused.name())));
                    Variable fv = sd.getVariables().get(fused.name());
                    if (fv != null) {
                        List<String> consumers = fv.getInputsForOp();
                        if (consumers == null) {
                            consumers = new ArrayList<>();
                            fv.setInputsForOp(consumers);
                        }
                        if (!consumers.contains(prodOpName)) {
                            consumers.add(prodOpName);
                        }
                    }
                } else {
                    throw new IllegalStateException(
                            "Existing target_hidden_states on NemoChonk decoder is not an identity export; "
                                    + "cannot rewire 3-tap overlay cleanly");
                }
            } else {
                sd.identity(TargetHiddenTapper.TARGET_HIDDEN_STATES, fused);
                TargetHiddenTapper.appendGraphOutput(sd, TargetHiddenTapper.TARGET_HIDDEN_STATES);
            }
            wired3Tap = true;
        }
        sd.invalidateAllPlanCaches();
        String detail = "mtpLayer=" + mtpLayerIdx + ", overlaidTensors=" + replaced
                + (wired3Tap ? ", 3tap=true(blocks " + NemoChonkArchitecture.resolveEagle3Tap0Block(mtpLayerIdx)
                + "," + NemoChonkArchitecture.resolveEagle3Tap1Block(mtpLayerIdx) + ",final)" : ", 3tap=false");
        log.info("[EXT-MTP] Applied NemoChonk EAGLE-3 MTP overlay ({})", detail);
        return new InjectionResult(FORMAT_NEMOCHONK_OVERLAY, 1, detail);
    }

    public static String detectFormat(Map<String, INDArray> weights, int hiddenD, String formatHint) {
        if (formatHint != null && !formatHint.isBlank()) {
            String upper = formatHint.trim().toUpperCase();
            if (FORMAT_NEXTN.equals(upper) || FORMAT_EAGLE.equals(upper) || FORMAT_EAGLE3.equals(upper)) {
                return upper;
            }
        }
        INDArray qProj = weights.get("blk.0.attn_q.weight");
        if (weights.containsKey("d2t") || weights.containsKey("hidden_norm.weight")
                || (qProj != null && qProj.rank() == 2 && qProj.size(1) == 2L * hiddenD)) {
            return FORMAT_EAGLE3;
        }
        if (weights.containsKey("blk.0.nextn.eh_proj.weight")
                || weights.containsKey("blk.0.nextn.e_proj.weight")
                || weights.containsKey("blk.0.nextn.enorm.weight")) {
            return FORMAT_NEXTN;
        }
        INDArray fc = weights.get("fc.weight");
        if (fc != null && fc.rank() == 2 && fc.size(1) == 2L * hiddenD) {
            return FORMAT_EAGLE;
        }
        if (fc != null && fc.rank() == 2 && fc.size(1) == 3L * hiddenD) {
            return FORMAT_EAGLE3;
        }
        throw new IllegalArgumentException(
                "Unrecognized external MTP head layout (expected NextN eh_proj/enorm, EAGLE fc [D,2D], "
                        + "or EAGLE-3 2D-input q_proj/hidden_norm/d2t). Keys sample: "
                        + new ArrayList<>(weights.keySet()).subList(0, Math.min(12, weights.size())));
    }

    private static ArchitectureConfig resolveHeadConfig(
            ArchitectureConfig cfg,
            Map<String, INDArray> weights,
            int hiddenD,
            int targetVocab,
            String format) {
        int numHeads = cfg != null ? cfg.getNumAttentionHeads() : 0;
        int numKvHeads = cfg != null ? cfg.getNumKVHeads() : 0;
        int headDim = cfg != null ? cfg.getHeadDimension() : 0;
        int intermediate = cfg != null ? cfg.getIntermediateSize() : 0;
        float eps = (cfg != null && cfg.getLayerNormEpsilon() > 0f) ? cfg.getLayerNormEpsilon() : 1e-6f;
        float ropeTheta = (cfg != null && cfg.getRopeFreqBase() > 0f) ? cfg.getRopeFreqBase() : 10000.0f;
        int ropeDim = (cfg != null && cfg.getRopeDimensionCount() > 0) ? cfg.getRopeDimensionCount() : 0;
        int ropeType = cfg != null ? cfg.getRopeType() : 0;

        INDArray qW = weights.get("blk.0.attn_q.weight");
        INDArray kW = weights.get("blk.0.attn_k.weight");
        INDArray gateW = weights.get("blk.0.ffn_gate.weight");
        int qOut = qW != null ? QuantizedLinear.logicalOutputDim(weights, "blk.0.attn_q.weight", qW) : hiddenD;
        int kOut = kW != null ? QuantizedLinear.logicalOutputDim(weights, "blk.0.attn_k.weight", kW) : qOut;

        if (headDim <= 0) {
            if (numHeads > 0) {
                headDim = qOut / numHeads;
            } else if (numKvHeads > 0) {
                headDim = kOut / numKvHeads;
            } else {
                headDim = Math.min(128, Math.min(qOut, kOut));
                while (headDim > 1 && (qOut % headDim != 0 || kOut % headDim != 0)) {
                    headDim /= 2;
                }
            }
        }
        if (numHeads <= 0) {
            numHeads = Math.max(1, qOut / headDim);
        }
        if (numKvHeads <= 0) {
            numKvHeads = Math.max(1, kOut / headDim);
        }
        if (intermediate <= 0 && gateW != null) {
            intermediate = QuantizedLinear.logicalOutputDim(weights, "blk.0.ffn_gate.weight", gateW);
        }
        if (ropeDim <= 0) {
            ropeDim = headDim;
        }

        // Use a high virtual layer index so external MTP variable names never collide with trunk blk.0..N-1.
        int virtualTrunkLayers = 900;
        return ArchitectureConfig.builder()
                .numLayers(virtualTrunkLayers)
                .numMtpLayers(1)
                .hiddenSize(hiddenD)
                .intermediateSize(intermediate > 0 ? intermediate : hiddenD * 2)
                .numAttentionHeads(numHeads)
                .numKVHeads(numKvHeads)
                .headDim(headDim)
                .vocabSize(targetVocab)
                .layerNormEpsilon(eps)
                .useRotaryEmbeddings(true)
                .ropeFreqBase(ropeTheta)
                .ropeDimensionCount(ropeDim)
                .ropeType(ropeType)
                .build();
    }

    /**
     * Reuses {@link NextNPredictorBuilder} + {@link GenericNextNMtpStrategy} for standard external NextN heads.
     */
    private static void buildNextNHead(
            SameDiff sd,
            Map<String, INDArray> rawWeights,
            ArchitectureConfig cfg,
            DataType dtype,
            SDVariable baseEmbed,
            SDVariable baseLmHead,
            SDVariable baseOutNorm,
            List<String> outputNames) {
        int mtpLayerIdx = cfg.getNumLayers();
        Map<String, INDArray> rekeyed = new HashMap<>();
        for (Map.Entry<String, INDArray> e : rawWeights.entrySet()) {
            String k = e.getKey();
            if (k.startsWith("blk.0.")) {
                rekeyed.put("blk." + mtpLayerIdx + "." + k.substring("blk.0.".length()), e.getValue());
            } else {
                rekeyed.put(k, e.getValue());
            }
        }
        if (!rekeyed.containsKey("output_norm.weight") && baseOutNorm != null && baseOutNorm.getArr() != null) {
            rekeyed.put("output_norm.weight", baseOutNorm.getArr());
        }
        if (!rekeyed.containsKey("output.weight") && baseLmHead.getArr() != null) {
            rekeyed.put("output.weight", baseLmHead.getArr());
        }
        if (!rekeyed.containsKey("token_embd.weight") && baseEmbed.getArr() != null) {
            rekeyed.put("token_embd.weight", baseEmbed.getArr());
        }

        LLaMAArchitecture host = new LLaMAArchitecture();
        GenericNextNMtpStrategy strategy = new GenericNextNMtpStrategy("ExternalNextN", host, MtpSpec.standard());
        NextNPredictorBuilder.build(host, strategy, sd, cfg, rekeyed, dtype, baseEmbed, baseLmHead, outputNames);
    }

    /**
     * Builds an EAGLE-1/2 sidecar head: {@code fc([embed(t), target_hidden]) -> midlayer -> output_norm -> lm_head}.
     */
    private static void buildEagle12Head(
            SameDiff sd,
            Map<String, INDArray> weights,
            ArchitectureConfig cfg,
            DataType dtype,
            SDVariable baseEmbed,
            SDVariable baseLmHead,
            SDVariable baseOutNorm,
            List<String> outputNames) {
        int hiddenD = cfg.getHiddenSize();
        int kvHeads = cfg.getNumKVHeads();
        int headDim = cfg.getHeadDimension();

        SDVariable inputIds = sd.placeHolder("mtp_input_ids", DataType.INT64, -1, -1);
        SDVariable targetHidden = sd.placeHolder("mtp_target_hidden_states", dtype, -1, -1, hiddenD);
        SDVariable positionOffset = sd.placeHolder("mtp_position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("mtp_cache_position", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("mtp_causal_mask", DataType.FLOAT, -1, -1, -1, -1);
        SDVariable keyCache = sd.placeHolder("mtp_past_key_values.0.key", dtype, -1, -1, kvHeads, headDim);
        SDVariable valueCache = sd.placeHolder("mtp_past_key_values.0.value", dtype, -1, -1, kvHeads, headDim);

        SDVariable embTable = weights.containsKey("embed_tokens.weight")
                ? sd.var("ext_mtp.embed_tokens.weight", weights.get("embed_tokens.weight"))
                : baseEmbed;
        SDVariable tokenHidden = GGMLDTypePolicy.castTo(
                sd.gather("ext_mtp_embed_storage", embTable, inputIds, 0), "ext_mtp_embed", dtype);

        // EAGLE-1/2 concatenates [embed, hidden] -> fc [D, 2*D]
        SDVariable concat = sd.concat("ext_eagle_concat", -1, tokenHidden, targetHidden);
        SDVariable fcW = sd.var("ext_eagle.fc.weight", weights.get("fc.weight"));
        SDVariable hidden = QuantizedLinear.matMul(sd, "ext_eagle_fc", concat, fcW, weights, "fc.weight", dtype);
        if (weights.containsKey("fc.bias")) {
            SDVariable fcB = GGMLDTypePolicy.castTo(
                    sd.var("ext_eagle.fc.bias", weights.get("fc.bias")), "ext_eagle_fc_bias", dtype);
            hidden = hidden.add("ext_eagle_fc_biased", fcB);
        }

        // Single midlayer transformer block (optional input_layernorm — EAGLE-1 skips it on layer 0)
        SDVariable attnIn = hidden;
        if (weights.containsKey("blk.0.attn_norm.weight")) {
            attnIn = rmsNorm(sd, hidden, "ext_eagle_attn_norm", weights.get("blk.0.attn_norm.weight"),
                    cfg.getLayerNormEpsilon(), dtype);
        }
        SDVariable[] attnResult = buildSidecarAttention(
                sd, attnIn, weights, cfg, dtype, positionOffset, cachePosition, causalMask, keyCache, valueCache);
        hidden = hidden.add("ext_eagle_attn_res", attnResult[0]);

        SDVariable ffnIn = weights.containsKey("blk.0.ffn_norm.weight")
                ? rmsNorm(sd, hidden, "ext_eagle_ffn_norm", weights.get("blk.0.ffn_norm.weight"),
                        cfg.getLayerNormEpsilon(), dtype)
                : hidden;
        SDVariable ffnOut = buildSidecarSwiGluFfn(sd, ffnIn, weights, dtype);
        hidden = hidden.add("mtp_hidden_states", ffnOut);

        emitMtpLogitsAndKv(sd, hidden, attnResult[1], attnResult[2], weights, baseLmHead, baseOutNorm,
                cfg.getLayerNormEpsilon(), cfg.getVocabSize(), dtype, outputNames);
    }

    /**
     * Builds an EAGLE-3 sidecar head:
     * {@code [input_layernorm(embed), hidden_norm(target_hidden)] -> 2D-input midlayer Q/K/V -> residual + target_hidden -> SwiGLU -> norm -> lm_head (+ optional d2t)}.
     */
    private static void buildEagle3Head(
            SameDiff sd,
            Map<String, INDArray> weights,
            ArchitectureConfig cfg,
            DataType dtype,
            SDVariable baseEmbed,
            SDVariable baseLmHead,
            SDVariable baseOutNorm,
            int targetVocab,
            List<String> outputNames) {
        int hiddenD = cfg.getHiddenSize();
        int kvHeads = cfg.getNumKVHeads();
        int headDim = cfg.getHeadDimension();

        SDVariable inputIds = sd.placeHolder("mtp_input_ids", DataType.INT64, -1, -1);
        SDVariable targetHidden = sd.placeHolder("mtp_target_hidden_states", dtype, -1, -1, hiddenD);
        SDVariable positionOffset = sd.placeHolder("mtp_position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("mtp_cache_position", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("mtp_causal_mask", DataType.FLOAT, -1, -1, -1, -1);
        SDVariable keyCache = sd.placeHolder("mtp_past_key_values.0.key", dtype, -1, -1, kvHeads, headDim);
        SDVariable valueCache = sd.placeHolder("mtp_past_key_values.0.value", dtype, -1, -1, kvHeads, headDim);

        SDVariable embTable = weights.containsKey("embed_tokens.weight")
                ? sd.var("ext_eagle3.embed_tokens.weight", weights.get("embed_tokens.weight"))
                : baseEmbed;
        SDVariable tokenHidden = GGMLDTypePolicy.castTo(
                sd.gather("ext_eagle3_embed_storage", embTable, inputIds, 0), "ext_eagle3_embed", dtype);

        SDVariable normEmbed = weights.containsKey("blk.0.attn_norm.weight")
                ? rmsNorm(sd, tokenHidden, "ext_eagle3_input_norm", weights.get("blk.0.attn_norm.weight"),
                        cfg.getLayerNormEpsilon(), dtype)
                : tokenHidden;
        SDVariable normHidden = weights.containsKey("hidden_norm.weight")
                ? rmsNorm(sd, targetHidden, "ext_eagle3_hidden_norm", weights.get("hidden_norm.weight"),
                        cfg.getLayerNormEpsilon(), dtype)
                : targetHidden;

        // EAGLE-3 feeds concat([norm(embed), norm(target_hidden)]) [B, S, 2*D] into Q/K/V projections
        // and uses unnormalized target_hidden as the attention residual stream.
        SDVariable qkvIn = sd.concat("ext_eagle3_qkv_in", -1, normEmbed, normHidden);
        SDVariable[] attnResult = buildSidecarAttention(
                sd, qkvIn, weights, cfg, dtype, positionOffset, cachePosition, causalMask, keyCache, valueCache);
        SDVariable hidden = targetHidden.add("ext_eagle3_attn_res", attnResult[0]);

        SDVariable ffnIn = weights.containsKey("blk.0.ffn_norm.weight")
                ? rmsNorm(sd, hidden, "ext_eagle3_ffn_norm", weights.get("blk.0.ffn_norm.weight"),
                        cfg.getLayerNormEpsilon(), dtype)
                : hidden;
        SDVariable ffnOut = buildSidecarSwiGluFfn(sd, ffnIn, weights, dtype);
        hidden = hidden.add("mtp_hidden_states", ffnOut);

        emitMtpLogitsAndKv(sd, hidden, attnResult[1], attnResult[2], weights, baseLmHead, baseOutNorm,
                cfg.getLayerNormEpsilon(), targetVocab, dtype, outputNames);
    }

    private static SDVariable[] buildSidecarAttention(
            SameDiff sd,
            SDVariable attnIn,
            Map<String, INDArray> weights,
            ArchitectureConfig cfg,
            DataType dtype,
            SDVariable positionOffset,
            SDVariable cachePosition,
            SDVariable causalMask,
            SDVariable keyCache,
            SDVariable valueCache) {
        INDArray qW = weights.get("blk.0.attn_q.weight");
        INDArray kW = weights.get("blk.0.attn_k.weight");
        INDArray vW = weights.get("blk.0.attn_v.weight");
        INDArray oW = weights.get("blk.0.attn_output.weight");
        if (qW == null || kW == null || vW == null || oW == null) {
            throw new IllegalStateException("External MTP head is missing blk.0.attn_{q,k,v,output}.weight");
        }
        int numHeads = cfg.getNumAttentionHeads();
        int kvHeads = cfg.getNumKVHeads();
        int headDim = cfg.getHeadDimension();

        SDVariable wq = sd.var("ext_mtp.attn_q.weight", qW);
        SDVariable wk = sd.var("ext_mtp.attn_k.weight", kW);
        SDVariable wv = sd.var("ext_mtp.attn_v.weight", vW);
        SDVariable wo = sd.var("ext_mtp.attn_output.weight", oW);

        SDVariable q = QuantizedLinear.matMul(sd, "ext_mtp_q", attnIn, wq, weights, "blk.0.attn_q.weight", dtype);
        SDVariable k = QuantizedLinear.matMul(sd, "ext_mtp_k", attnIn, wk, weights, "blk.0.attn_k.weight", dtype);
        SDVariable v = QuantizedLinear.matMul(sd, "ext_mtp_v", attnIn, wv, weights, "blk.0.attn_v.weight", dtype);

        if (weights.containsKey("blk.0.attn_q.bias")) {
            q = q.add(GGMLDTypePolicy.castTo(sd.var("ext_mtp.attn_q.bias", weights.get("blk.0.attn_q.bias")),
                    "ext_mtp_qb", dtype));
        }
        if (weights.containsKey("blk.0.attn_k.bias")) {
            k = k.add(GGMLDTypePolicy.castTo(sd.var("ext_mtp.attn_k.bias", weights.get("blk.0.attn_k.bias")),
                    "ext_mtp_kb", dtype));
        }
        if (weights.containsKey("blk.0.attn_v.bias")) {
            v = v.add(GGMLDTypePolicy.castTo(sd.var("ext_mtp.attn_v.bias", weights.get("blk.0.attn_v.bias")),
                    "ext_mtp_vb", dtype));
        }

        SDVariable batch = sd.sizeAt(attnIn, 0);
        SDVariable seq = sd.sizeAt(attnIn, 1);
        SDVariable qShape = sd.stack("ext_mtp_q_shape", 0, batch, seq,
                sd.constant(Nd4j.scalar(DataType.INT64, (long) numHeads)),
                sd.constant(Nd4j.scalar(DataType.INT64, (long) headDim)));
        SDVariable kvShape = sd.stack("ext_mtp_kv_shape", 0, batch, seq,
                sd.constant(Nd4j.scalar(DataType.INT64, (long) kvHeads)),
                sd.constant(Nd4j.scalar(DataType.INT64, (long) headDim)));

        q = sd.reshape("ext_mtp_q_heads", q, qShape);
        k = sd.reshape("ext_mtp_k_heads", k, kvShape);
        v = sd.reshape("ext_mtp_v_heads", v, kvShape);

        if (weights.containsKey("blk.0.attn_q_norm.weight")) {
            q = rmsNorm(sd, q, "ext_mtp_q_norm", weights.get("blk.0.attn_q_norm.weight"),
                    cfg.getLayerNormEpsilon(), dtype);
        }
        if (weights.containsKey("blk.0.attn_k_norm.weight")) {
            k = rmsNorm(sd, k, "ext_mtp_k_norm", weights.get("blk.0.attn_k_norm.weight"),
                    cfg.getLayerNormEpsilon(), dtype);
        }

        q = sd.nn().fusedRoPE("ext_mtp_q_rope", q, positionOffset,
                cfg.getRopeType(), cfg.getRopeFreqBase(), 1.0, cfg.getRopeDimensionCount());
        k = sd.nn().fusedRoPE("ext_mtp_k_rope", k, positionOffset,
                cfg.getRopeType(), cfg.getRopeFreqBase(), 1.0, cfg.getRopeDimensionCount());
        v = GGMLDTypePolicy.castTo(v, "ext_mtp_v_attn", q.dataType());

        SDVariable attnOut = sd.nn().dotProductAttentionV2(
                "ext_mtp_attn_out", q, v, k, null, null,
                keyCache, valueCache, cachePosition, causalMask,
                0.0, 0.0, false, false);
        SDVariable outShape = sd.stack("ext_mtp_out_shape", 0, batch, seq,
                sd.constant(Nd4j.scalar(DataType.INT64, (long) (numHeads * headDim))));
        attnOut = sd.reshape("ext_mtp_attn_flat", attnOut, outShape);
        attnOut = GGMLDTypePolicy.castTo(attnOut, "ext_mtp_attn_cast", dtype);
        SDVariable projOut = QuantizedLinear.matMul(sd, "ext_mtp_o_proj", attnOut, wo, weights, "blk.0.attn_output.weight", dtype);
        if (weights.containsKey("blk.0.attn_output.bias")) {
            projOut = projOut.add(GGMLDTypePolicy.castTo(
                    sd.var("ext_mtp.attn_output.bias", weights.get("blk.0.attn_output.bias")),
                    "ext_mtp_ob", dtype));
        }

        SDVariable keyOut = GGMLDTypePolicy.castTo(k, "ext_mtp_key_cast", dtype);
        SDVariable valOut = GGMLDTypePolicy.castTo(v, "ext_mtp_val_cast", dtype);
        return new SDVariable[]{projOut, keyOut, valOut};
    }

    private static SDVariable buildSidecarSwiGluFfn(
            SameDiff sd, SDVariable ffnIn, Map<String, INDArray> weights, DataType dtype) {
        INDArray gateW = weights.get("blk.0.ffn_gate.weight");
        INDArray upW = weights.get("blk.0.ffn_up.weight");
        INDArray downW = weights.get("blk.0.ffn_down.weight");
        if (gateW == null || upW == null || downW == null) {
            throw new IllegalStateException("External MTP head is missing blk.0.ffn_{gate,up,down}.weight");
        }
        SDVariable wGate = sd.var("ext_mtp.ffn_gate.weight", gateW);
        SDVariable wUp = sd.var("ext_mtp.ffn_up.weight", upW);
        SDVariable wDown = sd.var("ext_mtp.ffn_down.weight", downW);

        SDVariable gate = QuantizedLinear.matMul(sd, "ext_mtp_ffn_gate", ffnIn, wGate, weights, "blk.0.ffn_gate.weight", dtype);
        SDVariable up = QuantizedLinear.matMul(sd, "ext_mtp_ffn_up", ffnIn, wUp, weights, "blk.0.ffn_up.weight", dtype);
        SDVariable act = sd.nn().silu("ext_mtp_ffn_silu", gate).mul("ext_mtp_ffn_gated", up);
        return QuantizedLinear.matMul(sd, "ext_mtp_ffn_down", act, wDown, weights, "blk.0.ffn_down.weight", dtype);
    }

    private static void emitMtpLogitsAndKv(
            SameDiff sd,
            SDVariable hidden,
            SDVariable keyStates,
            SDVariable valueStates,
            Map<String, INDArray> weights,
            SDVariable baseLmHead,
            SDVariable baseOutNorm,
            float eps,
            int targetVocab,
            DataType dtype,
            List<String> outputNames) {
        SDVariable normed = hidden;
        if (weights.containsKey("norm.weight")) {
            normed = rmsNorm(sd, hidden, "ext_mtp_final_norm", weights.get("norm.weight"), eps, dtype);
        } else if (baseOutNorm != null) {
            normed = rmsNormVar(sd, hidden, "ext_mtp_final_norm", baseOutNorm, eps, dtype);
        }

        SDVariable lmHeadVar = baseLmHead;
        String lmHeadKey = "output.weight";
        Map<String, INDArray> lmMap = new HashMap<>(weights);
        if (weights.containsKey("lm_head.weight")) {
            lmHeadVar = sd.var("ext_mtp.lm_head.weight", weights.get("lm_head.weight"));
            lmHeadKey = "lm_head.weight";
        } else if (!lmMap.containsKey("output.weight") && baseLmHead.getArr() != null) {
            lmMap.put("output.weight", baseLmHead.getArr());
        }

        INDArray d2t = weights.get("d2t");
        if (d2t != null && d2t.length() > 0 && d2t.length() < targetVocab) {
            // EAGLE-3 compressed draft vocabulary -> expand [B, S, V_draft] to [B, S, V_target]
            // via pure read-only gather over a precomputed inverse table t2d[target] = draft (or sentinel V_draft).
            int draftVocab = (int) d2t.length();
            int[] t2d = new int[targetVocab];
            java.util.Arrays.fill(t2d, draftVocab);
            long[] d2tHost = d2t.castTo(DataType.INT64).data().asLong();
            for (int d = 0; d < draftVocab; d++) {
                long t = (long) d + d2tHost[d];
                if (t >= 0 && t < targetVocab) {
                    t2d[(int) t] = d;
                }
            }
            SDVariable draftLogits = QuantizedLinear.matMulFloatOutput(
                    sd, "ext_eagle3_draft_logits", normed, lmHeadVar, lmMap, lmHeadKey, dtype);
            SDVariable batch = sd.sizeAt(draftLogits, 0);
            SDVariable seq = sd.sizeAt(draftLogits, 1);
            SDVariable sentShape = sd.stack("ext_eagle3_sent_shape", 0, batch, seq,
                    sd.constant(Nd4j.scalar(DataType.INT64, 1L)));
            SDVariable sentinel = sd.fill("ext_eagle3_sentinel", sentShape, DataType.FLOAT, -1.0e4);
            SDVariable padded = sd.concat("ext_eagle3_draft_padded", 2, draftLogits, sentinel);
            SDVariable t2dConst = sd.constant("ext_eagle3_t2d", Nd4j.createFromArray(t2d));
            sd.gather("mtp_logits", padded, t2dConst, 2);
        } else {
            QuantizedLinear.matMulFloatOutput(sd, "mtp_logits", normed, lmHeadVar, lmMap, lmHeadKey, dtype);
        }

        sd.identity("mtp_key_states", keyStates);
        sd.identity("mtp_value_states", valueStates);
        for (String out : new String[]{"mtp_key_states", "mtp_value_states", "mtp_hidden_states", "mtp_logits"}) {
            if (!outputNames.contains(out)) {
                outputNames.add(out);
            }
        }
    }

    private static SDVariable rmsNorm(
            SameDiff sd, SDVariable x, String name, INDArray weight, float eps, DataType dtype) {
        SDVariable w = sd.var(name + ".weight", weight);
        return rmsNormVar(sd, x, name, w, eps, dtype);
    }

    private static SDVariable rmsNormVar(
            SameDiff sd, SDVariable x, String name, SDVariable weightVar, float eps, DataType dtype) {
        SDVariable xIn = GGMLDTypePolicy.castTo(x, name + "_in", dtype);
        SDVariable wIn = GGMLDTypePolicy.castTo(weightVar, name + "_w", dtype);
        return sd.nn().rmsNorm(name, xIn, wIn, eps);
    }

    private static boolean hasQuantizedTargetOps(SameDiff sd) {
        if (sd == null || sd.getOps() == null) {
            return false;
        }
        for (SameDiffOp sdOp : sd.getOps().values()) {
            if (sdOp == null || sdOp.getOp() == null) {
                continue;
            }
            String opName = sdOp.getOp().opName();
            if ("modelopt_nvfp4_linear".equals(opName)
                    || "modelopt_fp8_linear".equals(opName)
                    || "moe_indexed_ffn".equals(opName)
                    || "ggml_qmatmul".equals(opName)
                    || "mlx_affine_linear".equals(opName)) {
                return true;
            }
        }
        return false;
    }
}
