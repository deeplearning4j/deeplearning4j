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
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Inspects any existing {@link SameDiff} decoder graph (loaded from {@code .sdz}, GGUF, or
 * SafeTensors) to locate its token embedding, LM head, final norm, working dtype, hidden size,
 * and pre-final-norm hidden states — and lazily taps {@code target_hidden_states} without
 * re-importing the base model.
 *
 * <p>Supports both single-layer hidden taps (NextN / EAGLE-1 / EAGLE-2 / 1-layer EAGLE-3) and
 * 3-layer intermediate feature taps fused through an EAGLE-3 {@code fc} {@code [D, 3*D]}
 * projection directly on the target branch so {@code target_hidden_states},
 * {@code mtp_target_hidden_states}, and {@code mtp_hidden_states} all keep width {@code D}
 * for recursive multi-step native drafting.</p>
 */
@Slf4j
public final class TargetHiddenTapper {

    public static final String TARGET_HIDDEN_STATES = "target_hidden_states";

    private static final String[] EMBED_CANDIDATES = {
            "model.embed_tokens.weight",
            "token_embd.weight",
            "transformer.wte.weight",
            "embed_tokens.weight",
            "embeddings.word_embeddings.weight"
    };

    private static final String[] LM_HEAD_CANDIDATES = {
            "lm_head.weight",
            "output.weight",
            "lm_head_weight"
    };

    private static final String[] OUTPUT_NORM_CANDIDATES = {
            "model.norm.weight",
            "output_norm.weight",
            "final_norm.weight",
            "norm.weight",
            "transformer.ln_f.weight",
            "model.embedding_norm.weight"
    };

    private static final Pattern LAYER_RESIDUAL_PATTERN = Pattern.compile(
            "^(?:blk\\.([0-9]+)\\.(?:ffn_out|layer_out|out)|layer_([0-9]+)(?:_out|_ffn_out|_residual)?|ffn_residual_([0-9]+)|hidden_([0-9]+))$");

    private TargetHiddenTapper() {
    }

    /**
     * Resolves the trunk's token embedding weight variable, or {@code null} if not found.
     */
    public static SDVariable resolveTokenEmbedding(SameDiff sd) {
        for (String name : EMBED_CANDIDATES) {
            if (sd.hasVariable(name)) {
                return sd.getVariable(name);
            }
        }
        // Fallback: look for gather op consuming input_ids
        Variable inputIdsVar = sd.getVariables().get("input_ids");
        if (inputIdsVar != null && inputIdsVar.getInputsForOp() != null) {
            for (String opId : inputIdsVar.getInputsForOp()) {
                DifferentialFunction op = sd.getOpById(opId);
                if (op != null && "gather".equalsIgnoreCase(op.opName())) {
                    String[] ins = sd.getInputsForOp(op);
                    if (ins != null && ins.length >= 2 && "input_ids".equals(ins[1])) {
                        return sd.getVariable(ins[0]);
                    }
                }
            }
        }
        return null;
    }

    /**
     * Resolves the trunk's LM head weight variable (falling back to tied token embeddings).
     */
    public static SDVariable resolveLmHead(SameDiff sd) {
        for (String name : LM_HEAD_CANDIDATES) {
            if (sd.hasVariable(name)) {
                return sd.getVariable(name);
            }
        }
        // Fallback: trace the op that produces lm_logits or lm_logits_last
        for (String logitsName : new String[]{"lm_logits", "lm_logits_last", "logits"}) {
            Variable v = sd.getVariables().get(logitsName);
            if (v != null && v.getOutputOfOp() != null) {
                DifferentialFunction op = sd.getOpById(v.getOutputOfOp());
                if (op != null) {
                    String[] ins = sd.getInputsForOp(op);
                    if (ins != null && ins.length >= 2) {
                        for (int i = 1; i < ins.length; i++) {
                            SDVariable cand = sd.getVariable(ins[i]);
                            if (cand != null && cand.getArr() != null && cand.getArr().rank() == 2) {
                                return cand;
                            }
                        }
                    }
                }
            }
        }
        return resolveTokenEmbedding(sd);
    }

    /**
     * Resolves the trunk's final norm weight variable, or {@code null} if not found.
     */
    public static SDVariable resolveOutputNormWeight(SameDiff sd) {
        for (String name : OUTPUT_NORM_CANDIDATES) {
            if (sd.hasVariable(name)) {
                return sd.getVariable(name);
            }
        }
        return null;
    }

    /**
     * Infers the trunk hidden dimension {@code D} from embeddings, output norm, or LM head.
     */
    public static int inferHiddenSize(SameDiff sd) {
        SDVariable normW = resolveOutputNormWeight(sd);
        if (normW != null && normW.getArr() != null && normW.getArr().rank() == 1) {
            return (int) normW.getArr().size(0);
        }
        SDVariable emb = resolveTokenEmbedding(sd);
        if (emb != null && emb.getArr() != null && emb.getArr().rank() == 2) {
            return (int) emb.getArr().size(1);
        }
        SDVariable head = resolveLmHead(sd);
        if (head != null && head.getArr() != null && head.getArr().rank() == 2) {
            return (int) head.getArr().size(1);
        }
        throw new IllegalStateException("Cannot infer hidden size D from target SameDiff graph");
    }

    /**
     * Infers the trunk vocabulary size {@code V} from embeddings or LM head.
     */
    public static int inferVocabSize(SameDiff sd) {
        SDVariable emb = resolveTokenEmbedding(sd);
        if (emb != null && emb.getArr() != null && emb.getArr().rank() == 2) {
            return (int) emb.getArr().size(0);
        }
        SDVariable head = resolveLmHead(sd);
        if (head != null && head.getArr() != null && head.getArr().rank() == 2) {
            return (int) head.getArr().size(0);
        }
        throw new IllegalStateException("Cannot infer vocabulary size from target SameDiff graph");
    }

    /**
     * Infers the trunk working compute {@link DataType} from its KV caches or embeddings.
     */
    public static DataType inferWorkingDtype(SameDiff sd) {
        // Check MTP/hidden/KV variables BEFORE recurrent GDN state (past_gdn_state.* is always FP32
        // even on BF16/FP16 hybrid models like NemoChonk/Qwen4).
        for (String name : new String[]{"mtp_target_hidden_states", "last_hidden_state",
                "past_key_values.0.key", "past_key_values.1.key"}) {
            if (sd.hasVariable(name)) {
                DataType dt = sd.getVariable(name).dataType();
                if (dt != null && dt.isFPType()) {
                    return dt;
                }
            }
        }
        for (String varName : sd.variableMap().keySet()) {
            if (varName.startsWith("past_key_values.") && varName.endsWith(".key")) {
                DataType dt = sd.getVariable(varName).dataType();
                if (dt != null && dt.isFPType()) {
                    return dt;
                }
            }
        }
        SDVariable emb = resolveTokenEmbedding(sd);
        if (emb != null && emb.dataType() != null && emb.dataType().isFPType()) {
            return emb.dataType();
        }
        if (sd.hasVariable("past_gdn_state.0")) {
            DataType dt = sd.getVariable("past_gdn_state.0").dataType();
            if (dt != null && dt.isFPType()) {
                return dt;
            }
        }
        return DataType.FLOAT;
    }

    /**
     * Ensures the target graph exports {@code lm_logits} (full-window logits required by
     * speculative verification). Some mobile/last-position graphs only export {@code lm_logits_last};
     * if {@code lm_logits} is already present this is a no-op.
     */
    public static void ensureFullWindowLogits(SameDiff sd, DataType dtype) {
        if (sd.hasVariable("lm_logits")) {
            return;
        }
        SDVariable postNormHidden = findPostFinalNormHidden(sd);
        SDVariable lmHead = resolveLmHead(sd);
        if (postNormHidden == null || lmHead == null) {
            throw new IllegalStateException(
                    "Target graph lacks lm_logits and pre-head hidden state could not be tapped");
        }
        Map<String, INDArray> headWeights = new HashMap<>();
        if (lmHead.getArr() != null) {
            headWeights.put("output.weight", lmHead.getArr());
        }
        QuantizedLinear.matMulFloatOutput(sd, "lm_logits", postNormHidden, lmHead, headWeights, "output.weight", dtype);
        appendGraphOutput(sd, "lm_logits");
    }

    /**
     * Lazily taps {@code target_hidden_states} ({@code [B, S, D]}) on the target decoder graph.
     *
     * <p>When {@code eagle3FusionFcWeight} is non-null and has shape {@code [D, 3*D]}, taps 3
     * intermediate decoder layer outputs (low, mid, high — falling back cleanly to the closest
     * available layers or repeating pre-final-norm hidden when layer outputs cannot be resolved),
     * concatenates them along axis {@code -1} to {@code [B, S, 3*D]}, and applies {@code fc}
     * on the target branch so {@code target_hidden_states} has shape {@code [B, S, D]} — matching
     * the exact EAGLE-3 algorithm and keeping recursive draft steps width {@code D}.</p>
     */
    public static SDVariable ensureTargetHiddenStates(
            SameDiff sd,
            DataType dtype,
            INDArray eagle3FusionFcWeight,
            INDArray eagle3FusionFcBias) {
        if (sd.hasVariable(TARGET_HIDDEN_STATES)) {
            SDVariable existing = sd.getVariable(TARGET_HIDDEN_STATES);
            if (eagle3FusionFcWeight == null) {
                appendGraphOutput(sd, TARGET_HIDDEN_STATES);
                return existing;
            }
            // Existing target_hidden_states already present on graph
            appendGraphOutput(sd, TARGET_HIDDEN_STATES);
            return existing;
        }

        SDVariable preNormHidden = findPreFinalNormHidden(sd);
        if (preNormHidden == null) {
            throw new IllegalStateException(
                    "Cannot locate pre-final-norm hidden state in target SameDiff graph to tap target_hidden_states");
        }
        preNormHidden = GGMLDTypePolicy.castTo(preNormHidden, "ext_mtp_pre_norm_hidden", dtype);

        SDVariable targetHiddenExpr = preNormHidden;
        if (eagle3FusionFcWeight != null && eagle3FusionFcWeight.rank() == 2) {
            int hiddenD = (int) eagle3FusionFcWeight.size(0);
            int fcInDim = (int) eagle3FusionFcWeight.size(1);
            if (fcInDim == 3 * hiddenD) {
                List<SDVariable> threeLayers = findThreeIntermediateLayerOutputs(sd, preNormHidden, dtype);
                SDVariable fusedIn = sd.concat("ext_eagle3_3layer_concat", -1,
                        threeLayers.get(0), threeLayers.get(1), threeLayers.get(2));
                SDVariable fcW = sd.var("ext_eagle3.fc.weight", eagle3FusionFcWeight);
                Map<String, INDArray> fcMap = Collections.singletonMap("ext_eagle3.fc.weight", eagle3FusionFcWeight);
                targetHiddenExpr = QuantizedLinear.matMul(
                        sd, "ext_eagle3_fc_out", fusedIn, fcW, fcMap, "ext_eagle3.fc.weight", dtype);
                if (eagle3FusionFcBias != null) {
                    SDVariable fcB = GGMLDTypePolicy.castTo(
                            sd.var("ext_eagle3.fc.bias", eagle3FusionFcBias), "ext_eagle3_fc_bias_cast", dtype);
                    targetHiddenExpr = targetHiddenExpr.add("ext_eagle3_fc_biased", fcB);
                }
                log.info("[EXT-MTP] Tapped 3 intermediate layers and attached EAGLE-3 fc [{}, {}] -> target_hidden_states",
                        hiddenD, fcInDim);
            }
        }

        SDVariable exported = sd.identity(TARGET_HIDDEN_STATES, targetHiddenExpr);
        appendGraphOutput(sd, TARGET_HIDDEN_STATES);
        log.info("[EXT-MTP] Lazily tapped target_hidden_states from '{}'", preNormHidden.name());
        return exported;
    }

    /**
     * Locates the pre-final-norm hidden tensor {@code [B, S, D]} in any decoder graph.
     */
    public static SDVariable findPreFinalNormHidden(SameDiff sd) {
        // Strategy 1: find the norm op consuming output_norm.weight / model.norm.weight
        SDVariable normW = resolveOutputNormWeight(sd);
        if (normW != null) {
            Variable v = sd.getVariables().get(normW.name());
            if (v != null && v.getInputsForOp() != null) {
                for (String opId : v.getInputsForOp()) {
                    DifferentialFunction op = sd.getOpById(opId);
                    if (op == null) continue;
                    String opName = op.opName() != null ? op.opName().toLowerCase() : "";
                    if (opName.contains("norm") || opName.equals("mul") || opName.equals("multiply")) {
                        String[] ins = sd.getInputsForOp(op);
                        if (ins != null && ins.length >= 1 && !ins[0].equals(normW.name())) {
                            SDVariable cand = sd.getVariable(ins[0]);
                            if (cand != null) {
                                // For manual RMSNorm (mul(x * rsqrt(...), w)), step up through the norm if needed
                                if (opName.contains("rms_norm") || opName.contains("layer_norm")) {
                                    return cand;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Strategy 2: trace back from lm_logits (or lm_logits_last) through matmul -> norm
        SDVariable postNorm = findPostFinalNormHidden(sd);
        if (postNorm != null) {
            Variable pv = sd.getVariables().get(postNorm.name());
            if (pv != null && pv.getOutputOfOp() != null) {
                DifferentialFunction normOp = sd.getOpById(pv.getOutputOfOp());
                if (normOp != null) {
                    String opName = normOp.opName() != null ? normOp.opName().toLowerCase() : "";
                    String[] ins = sd.getInputsForOp(normOp);
                    if (ins != null && ins.length >= 1) {
                        if (opName.contains("norm") || opName.contains("cast")) {
                            SDVariable up = sd.getVariable(ins[0]);
                            if (up != null) {
                                // If cast wrapped rms_norm, unwrap one more hop
                                if (opName.contains("cast")) {
                                    Variable uv = sd.getVariables().get(up.name());
                                    if (uv != null && uv.getOutputOfOp() != null) {
                                        DifferentialFunction innerOp = sd.getOpById(uv.getOutputOfOp());
                                        if (innerOp != null && innerOp.opName() != null
                                                && innerOp.opName().toLowerCase().contains("norm")) {
                                            String[] innerIns = sd.getInputsForOp(innerOp);
                                            if (innerIns != null && innerIns.length >= 1) {
                                                return sd.getVariable(innerIns[0]);
                                            }
                                        }
                                    }
                                }
                                return up;
                            }
                        }
                    }
                }
            }
            return postNorm;
        }
        return null;
    }

    /**
     * Locates the post-final-norm hidden tensor feeding {@code lm_logits} (or {@code hidden_last}).
     */
    public static SDVariable findPostFinalNormHidden(SameDiff sd) {
        for (String logitsName : new String[]{"lm_logits", "logits"}) {
            Variable lv = sd.getVariables().get(logitsName);
            if (lv != null && lv.getOutputOfOp() != null) {
                DifferentialFunction op = sd.getOpById(lv.getOutputOfOp());
                if (op != null) {
                    String[] ins = sd.getInputsForOp(op);
                    if (ins != null && ins.length >= 1) {
                        SDVariable act = sd.getVariable(ins[0]);
                        if (act != null) {
                            return unwrapCast(sd, act);
                        }
                    }
                }
            }
        }
        // Fallback: slice feeding hidden_last -> lm_logits_last
        Variable hl = sd.getVariables().get("hidden_last");
        if (hl != null && hl.getOutputOfOp() != null) {
            DifferentialFunction sliceOp = sd.getOpById(hl.getOutputOfOp());
            if (sliceOp != null) {
                String[] ins = sd.getInputsForOp(sliceOp);
                if (ins != null && ins.length >= 1) {
                    return sd.getVariable(ins[0]);
                }
            }
        }
        return null;
    }

    private static SDVariable unwrapCast(SameDiff sd, SDVariable var) {
        Variable v = sd.getVariables().get(var.name());
        if (v != null && v.getOutputOfOp() != null) {
            DifferentialFunction op = sd.getOpById(v.getOutputOfOp());
            if (op != null && op.opName() != null && op.opName().toLowerCase().contains("cast")) {
                String[] ins = sd.getInputsForOp(op);
                if (ins != null && ins.length >= 1) {
                    SDVariable src = sd.getVariable(ins[0]);
                    if (src != null) return src;
                }
            }
        }
        return var;
    }

    private static List<SDVariable> findThreeIntermediateLayerOutputs(
            SameDiff sd, SDVariable fallbackHidden, DataType dtype) {
        TreeMap<Integer, SDVariable> layerOutputs = new TreeMap<>();
        for (String name : sd.variableMap().keySet()) {
            Matcher m = LAYER_RESIDUAL_PATTERN.matcher(name);
            if (m.matches()) {
                String idxStr = m.group(1) != null ? m.group(1)
                        : (m.group(2) != null ? m.group(2)
                        : (m.group(3) != null ? m.group(3) : m.group(4)));
                try {
                    int idx = Integer.parseInt(idxStr);
                    // Prefer ffn_residual / layer_out over earlier partial outputs
                    if (!layerOutputs.containsKey(idx) || name.contains("ffn") || name.endsWith("_out")) {
                        layerOutputs.put(idx, sd.getVariable(name));
                    }
                } catch (NumberFormatException ignored) {
                }
            }
        }
        if (layerOutputs.isEmpty()) {
            return Arrays.asList(fallbackHidden, fallbackHidden, fallbackHidden);
        }
        List<Integer> keys = new ArrayList<>(layerOutputs.keySet());
        int n = keys.size();
        // Standard EAGLE-3 tap positions: [2, L/2, L-3], clamped for small models
        int lowIdx = keys.get(Math.min(2, n - 1));
        int midIdx = keys.get(n / 2);
        int highIdx = keys.get(Math.max(0, n - 3));
        SDVariable low = GGMLDTypePolicy.castTo(layerOutputs.get(lowIdx), "ext_eagle3_tap_low", dtype);
        SDVariable mid = GGMLDTypePolicy.castTo(layerOutputs.get(midIdx), "ext_eagle3_tap_mid", dtype);
        SDVariable high = GGMLDTypePolicy.castTo(layerOutputs.get(highIdx), "ext_eagle3_tap_high", dtype);
        return Arrays.asList(low, mid, high);
    }

    public static void appendGraphOutput(SameDiff sd, String outputName) {
        List<String> existing = sd.outputs();
        List<String> updated = existing != null ? new ArrayList<>(existing) : new ArrayList<>();
        if (!updated.contains(outputName)) {
            updated.add(outputName);
            sd.setOutputs(updated);
        }
    }
}
