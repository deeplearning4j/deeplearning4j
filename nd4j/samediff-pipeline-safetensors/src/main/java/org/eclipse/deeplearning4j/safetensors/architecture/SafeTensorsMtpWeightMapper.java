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

package org.eclipse.deeplearning4j.safetensors.architecture;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.pipeline.PipelineLoader;
import org.nd4j.common.config.ND4JInferenceWeightDataType;
import org.nd4j.ggml.architecture.MtpSpec;
import org.nd4j.ggml.architecture.QuantizedLinear;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Shared HuggingFace SafeTensors weight-translation and NextN/MTP extraction utilities.
 *
 * <p>Unifies MTP configuration parsing, HF→GGUF NextN glue tensor translation
 * ({@code blk.<N>.nextn.*}), expert weight stacking, and quantized linear mapping (dense,
 * block/per-channel/static FP8, ModelOpt NVFP4, compressed-tensors NVFP4, and MLX affine)
 * across built-in SafeTensors builders, {@link DeclarativeSafeTensorsArchitecture}, and custom
 * user-registered {@link SafeTensorsArchitecture} plugins.</p>
 */
@Slf4j
public final class SafeTensorsMtpWeightMapper {

    private SafeTensorsMtpWeightMapper() {
    }

    // ========================================================================
    // Config extraction
    // ========================================================================

    /**
     * Resolve the text configuration map (handling nested {@code text_config} on multimodal checkpoints).
     */
    @SuppressWarnings("unchecked")
    public static Map<String, Object> extractTextConfig(Map<String, Object> rootConfig) {
        if (rootConfig == null) {
            return Collections.emptyMap();
        }
        Object nested = rootConfig.get("text_config");
        if (nested instanceof Map) {
            return (Map<String, Object>) nested;
        }
        return rootConfig;
    }

    /**
     * Extract the declared NextN/MTP layer count from standard HF config keys:
     * {@code mtp_num_hidden_layers}, {@code num_nextn_predict_layers}, {@code num_mtp_layers},
     * {@code n_predict}, or nested {@code mtp_config.{num_layers,num_hidden_layers,n_predict}}.
     */
    public static int extractNumMtpLayers(Map<String, Object> rootConfig, Map<String, Object> textConfig) {
        Map<String, Object> tc = textConfig != null ? textConfig : extractTextConfig(rootConfig);
        for (String key : new String[]{
                "mtp_num_hidden_layers",
                "num_nextn_predict_layers",
                "num_mtp_layers",
                "n_predict"}) {
            int val = getInt(tc, key, -1);
            if (val >= 0) {
                return val;
            }
            if (rootConfig != null && rootConfig != tc) {
                val = getInt(rootConfig, key, -1);
                if (val >= 0) {
                    return val;
                }
            }
        }
        Map<String, Object> mtpCfg = asMap(tc.get("mtp_config"));
        if (mtpCfg == null && rootConfig != null) {
            mtpCfg = asMap(rootConfig.get("mtp_config"));
        }
        if (mtpCfg != null) {
            for (String key : new String[]{"num_layers", "num_hidden_layers", "num_nextn_predict_layers", "n_predict"}) {
                int val = getInt(mtpCfg, key, -1);
                if (val >= 0) {
                    return val;
                }
            }
            if (!mtpCfg.isEmpty()) {
                return 1;
            }
        }
        return 0;
    }

    /**
     * Build an {@link MtpSpec} combining {@code defaults} with any explicit HF config hints
     * ({@code mtp_hidden_states_first}, {@code mtp_mask_position_zero}, {@code mtp_config.*}).
     */
    public static MtpSpec extractMtpSpec(Map<String, Object> rootConfig, Map<String, Object> textConfig,
                                         MtpSpec defaults) {
        MtpSpec base = defaults != null ? defaults : MtpSpec.standard();
        MtpSpec.MtpSpecBuilder builder = base.toBuilder();
        Map<String, Object> tc = textConfig != null ? textConfig : extractTextConfig(rootConfig);
        Map<String, Object> mtpCfg = asMap(tc.get("mtp_config"));
        if (mtpCfg == null && rootConfig != null) {
            mtpCfg = asMap(rootConfig.get("mtp_config"));
        }

        Boolean hiddenFirst = getOptionalBoolean(tc, "mtp_hidden_states_first");
        if (hiddenFirst == null && mtpCfg != null) {
            hiddenFirst = getOptionalBoolean(mtpCfg, "hidden_states_first");
        }
        if (hiddenFirst != null) {
            builder.concatOrder(hiddenFirst ? MtpSpec.ConcatOrder.HIDDEN_FIRST : MtpSpec.ConcatOrder.EMBED_FIRST);
        }

        Boolean maskPos0 = getOptionalBoolean(tc, "mtp_mask_position_zero");
        if (maskPos0 == null && mtpCfg != null) {
            maskPos0 = getOptionalBoolean(mtpCfg, "mask_position_zero");
        }
        if (maskPos0 != null) {
            builder.maskPositionZero(maskPos0);
        }

        return builder.build();
    }

    // ========================================================================
    // MTP weight discovery & glue translation
    // ========================================================================

    /**
     * Detect the HF tensor prefix of predictor block {@code mtpIndex} (0-based).
     * Supports:
     * <ul>
     *   <li>{@code mtp.layers.{m}.mtp_block.} (HF Transformers 5.20+ {@code MtpModel})</li>
     *   <li>{@code mtp.layers.{m}.} (Qwen3.5 / Qwen4 / MiMo-V2)</li>
     *   <li>{@code model.mtp_layers.{m}.}</li>
     *   <li>{@code {lmPrefix}layers.{trunkLayers + m}.mtp_block.}</li>
     *   <li>{@code {lmPrefix}layers.{trunkLayers + m}.} (DeepSeek-V3 / GLM-4.5 / ERNIE / MiMo)</li>
     *   <li>{@code mtp.} (single-layer flat layout)</li>
     * </ul>
     */
    public static String resolveMtpLayerPrefix(Map<String, INDArray> hfWeights, String lmPrefix,
                                               int trunkLayers, int mtpIndex) {
        int absLayer = trunkLayers + mtpIndex;
        String[] candidates = {
                "mtp.layers." + mtpIndex + ".mtp_block.",
                "mtp.layers." + mtpIndex + ".",
                "model.mtp_layers." + mtpIndex + ".mtp_block.",
                "model.mtp_layers." + mtpIndex + ".",
                lmPrefix + "layers." + absLayer + ".mtp_block.",
                lmPrefix + "layers." + absLayer + ".",
                "mtp."
        };
        for (String prefix : candidates) {
            if (hasAnyKeyWithPrefix(hfWeights, prefix)) {
                return prefix;
            }
        }
        return lmPrefix + "layers." + absLayer + ".";
    }

    /**
     * Translate NextN glue weights ({@code enorm}, {@code hnorm}, {@code eh_proj} or split
     * {@code e_proj}/{@code h_proj}, {@code shared_head_norm}, {@code shared_head_head},
     * {@code embed_tokens}) into canonical {@code blk.<trunkLayers + mtpIndex>.nextn.*}.
     */
    public static void translateNextnGlueWeights(Map<String, INDArray> out,
                                                 Map<String, INDArray> hfWeights,
                                                 String lmPrefix,
                                                 int trunkLayers,
                                                 int mtpIndex,
                                                 boolean rmsNormPlusOne,
                                                 long[] fp8BlockSize,
                                                 DataType targetDtype,
                                                 Map<String, Object> mlxQuantCfg,
                                                 boolean releaseConsumedWeights) {
        int layerIdx = trunkLayers + mtpIndex;
        String nextn = "blk." + layerIdx + ".nextn.";
        String absLayer = lmPrefix + "layers." + layerIdx + ".";
        String mtpLayer = "mtp.layers." + mtpIndex + ".";
        String modelMtpLayer = "model.mtp_layers." + mtpIndex + ".";
        Map<String, Object> quantCfg = mlxQuantCfg != null ? mlxQuantCfg : Collections.emptyMap();

        putRmsNormAny(out, hfWeights, nextn + "enorm.weight", rmsNormPlusOne,
                mtpLayer + "pre_fc_norm_embedding.weight",
                mtpLayer + "enorm.weight",
                mtpLayer + "token_layernorm.weight",
                modelMtpLayer + "enorm.weight",
                modelMtpLayer + "token_layernorm.weight",
                absLayer + "enorm.weight",
                absLayer + "token_layernorm.weight",
                absLayer + "pre_fc_norm_embedding.weight",
                "mtp.pre_fc_norm_embedding.weight",
                "mtp.enorm.weight",
                "mtp.token_layernorm.weight",
                "mtp_norm_e.weight");

        putRmsNormAny(out, hfWeights, nextn + "hnorm.weight", rmsNormPlusOne,
                mtpLayer + "pre_fc_norm_hidden.weight",
                mtpLayer + "hnorm.weight",
                mtpLayer + "hidden_layernorm.weight",
                modelMtpLayer + "hnorm.weight",
                modelMtpLayer + "hidden_layernorm.weight",
                absLayer + "hnorm.weight",
                absLayer + "hidden_layernorm.weight",
                absLayer + "pre_fc_norm_hidden.weight",
                "mtp.pre_fc_norm_hidden.weight",
                "mtp.hnorm.weight",
                "mtp.hidden_layernorm.weight",
                "mtp_norm_h.weight");

        putRmsNormAny(out, hfWeights, nextn + "shared_head_norm.weight", rmsNormPlusOne,
                mtpLayer + "shared_head.norm.weight",
                mtpLayer + "post_norm.weight",
                mtpLayer + "final_layernorm.weight",
                mtpLayer + "norm.weight",
                modelMtpLayer + "shared_head.norm.weight",
                modelMtpLayer + "final_layernorm.weight",
                absLayer + "shared_head.norm.weight",
                absLayer + "final_layernorm.weight",
                absLayer + "post_norm.weight",
                "mtp.shared_head.norm.weight",
                "mtp.norm.weight",
                "mtp.final_layernorm.weight",
                "mtp_norm.weight");

        putLinearAny(out, hfWeights, nextn + "eh_proj.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights,
                mtpLayer + "fc",
                mtpLayer + "eh_proj",
                mtpLayer + "input_proj",
                modelMtpLayer + "eh_proj",
                modelMtpLayer + "input_proj",
                absLayer + "eh_proj",
                absLayer + "input_proj",
                absLayer + "fc",
                "mtp.fc",
                "mtp.eh_proj",
                "mtp.input_proj",
                "mtp_linear");

        if (!out.containsKey(nextn + "eh_proj.weight")) {
            putLinearAny(out, hfWeights, nextn + "e_proj.weight", fp8BlockSize, targetDtype, quantCfg,
                    releaseConsumedWeights,
                    mtpLayer + "e_proj",
                    mtpLayer + "fc_embedding",
                    absLayer + "e_proj",
                    absLayer + "fc_embedding",
                    "mtp.e_proj",
                    "mtp.fc_embedding");
            putLinearAny(out, hfWeights, nextn + "h_proj.weight", fp8BlockSize, targetDtype, quantCfg,
                    releaseConsumedWeights,
                    mtpLayer + "h_proj",
                    mtpLayer + "fc_hidden",
                    absLayer + "h_proj",
                    absLayer + "fc_hidden",
                    "mtp.h_proj",
                    "mtp.fc_hidden");
        }

        putLinearAny(out, hfWeights, nextn + "shared_head_head.weight", fp8BlockSize, targetDtype, quantCfg,
                releaseConsumedWeights,
                mtpLayer + "shared_head.head",
                mtpLayer + "lm_head",
                modelMtpLayer + "shared_head.head",
                absLayer + "shared_head.head",
                "mtp.shared_head.head",
                "mtp.lm_head");

        for (String embKey : new String[]{
                mtpLayer + "embed_tokens.weight",
                modelMtpLayer + "embed_tokens.weight",
                absLayer + "embed_tokens.weight",
                "mtp.embed_tokens.weight"}) {
            if (hfWeights.containsKey(embKey)) {
                out.put(nextn + "embed_tokens.weight",
                        dequantizeOrConvertEmbed(hfWeights, embKey, quantCfg, targetDtype, releaseConsumedWeights));
                break;
            }
        }
    }

    /**
     * Returns {@code true} if the canonical weight map contains the projection tensor(s) required
     * for a NextN predictor at {@code layerIdx} (either fused {@code eh_proj} or split
     * {@code e_proj} + {@code h_proj}).
     */
    public static boolean hasNextnProjection(Map<String, INDArray> canonical, int layerIdx) {
        String nextn = "blk." + layerIdx + ".nextn.";
        return canonical.containsKey(nextn + "eh_proj.weight")
                || (canonical.containsKey(nextn + "e_proj.weight")
                && canonical.containsKey(nextn + "h_proj.weight"));
    }

    // ========================================================================
    // Shared linear, norm, bias, and MoE weight helpers
    // ========================================================================

    /**
     * Map a linear projection from HF/ModelOpt/compressed-tensors/MLX keys into canonical
     * {@link QuantizedLinear} weight + companion entries.
     */
    public static void putLinearAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                    String canonicalKey, long[] fp8BlockSize, DataType targetDtype,
                                    Map<String, Object> quantCfg, boolean releaseConsumedWeights,
                                    String... hfBases) {
        for (String base : hfBases) {
            INDArray packed = hfWeights.get(base + ".weight_packed");
            if (packed != null) {
                INDArray blockScale = hfWeights.get(base + ".weight_scale");
                INDArray globalScaleDivisor = hfWeights.get(base + ".weight_global_scale");
                if (blockScale != null && globalScaleDivisor != null) {
                    float rawDivisor = globalScaleDivisor.getFloat(0);
                    if (!Float.isFinite(rawDivisor) || rawDivisor <= 0.0f) {
                        throw new IllegalArgumentException(
                                "Invalid compressed-tensors weight_global_scale for " + base + ": " + rawDivisor);
                    }
                    INDArray globalScaleMul = Nd4j.scalar(DataType.FLOAT, 1.0f / rawDivisor);
                    out.put(canonicalKey, packed);
                    out.put(canonicalKey + QuantizedLinear.MODELOPT_BLOCK_SCALE, blockScale);
                    out.put(canonicalKey + QuantizedLinear.MODELOPT_GLOBAL_SCALE, globalScaleMul);
                    if (releaseConsumedWeights) {
                        closeRemoved(hfWeights, base + ".weight_global_scale");
                    }
                    return;
                }
            }

            INDArray weight = hfWeights.get(base + ".weight");
            if (weight == null) {
                continue;
            }

            INDArray modelOptGlobal = hfWeights.get(base + ".weight_scale_2");
            INDArray weightScale = hfWeights.get(base + ".weight_scale");
            if (weight.dataType() == DataType.UBYTE && weightScale != null && modelOptGlobal != null) {
                INDArray scalarGlobal = toPositiveScalarFloat(modelOptGlobal, base + ".weight_scale_2",
                        releaseConsumedWeights ? hfWeights : null);
                out.put(canonicalKey, weight);
                out.put(canonicalKey + QuantizedLinear.MODELOPT_BLOCK_SCALE, weightScale);
                out.put(canonicalKey + QuantizedLinear.MODELOPT_GLOBAL_SCALE, scalarGlobal);
                return;
            }

            if (weight.dataType() == DataType.UINT32) {
                INDArray mlxScales = hfWeights.get(base + ".scales");
                INDArray mlxBiases = hfWeights.get(base + ".biases");
                if (mlxScales != null && mlxBiases != null) {
                    out.put(canonicalKey, weight);
                    out.put(canonicalKey + QuantizedLinear.MLX_AFFINE_SCALES, mlxScales);
                    out.put(canonicalKey + QuantizedLinear.MLX_AFFINE_BIASES, mlxBiases);
                    out.put(canonicalKey + QuantizedLinear.MLX_AFFINE_META,
                            buildMlxMeta(weight, mlxScales, base, quantCfg));
                    return;
                }
            }

            if (weight.dataType() == DataType.FLOAT8) {
                INDArray inputScale = hfWeights.get(base + ".input_scale");
                if (weightScale != null && inputScale != null && weightScale.length() == 1 && inputScale.length() == 1) {
                    out.put(canonicalKey, weight);
                    out.put(canonicalKey + QuantizedLinear.MODELOPT_FP8_SCALE,
                            toPositiveScalarFloat(weightScale, base + ".weight_scale",
                                    releaseConsumedWeights ? hfWeights : null));
                    out.put(canonicalKey + QuantizedLinear.MODELOPT_INPUT_SCALE,
                            toPositiveScalarFloat(inputScale, base + ".input_scale",
                                    releaseConsumedWeights ? hfWeights : null));
                    return;
                }
                INDArray scaleInv = hfWeights.get(base + ".weight_scale_inv");
                if (scaleInv != null) {
                    out.put(canonicalKey, weight);
                    out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SCALE, scaleInv);
                    out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SIZE, Nd4j.createFromArray(fp8BlockSize));
                    return;
                }
                if (weightScale != null && weight.rank() == 2) {
                    long n = weight.size(0);
                    long k = weight.size(1);
                    INDArray scale2d;
                    long[] blkSize;
                    if (weightScale.length() == 1) {
                        scale2d = weightScale.castTo(DataType.FLOAT).reshape(1, 1).dup('c');
                        blkSize = new long[]{n, k};
                    } else if (weightScale.rank() == 1 && weightScale.size(0) == n) {
                        scale2d = weightScale.reshape(n, 1).dup('c');
                        blkSize = new long[]{1L, k};
                    } else if (weightScale.rank() == 2 && weightScale.size(0) == n && weightScale.size(1) == 1) {
                        scale2d = weightScale;
                        blkSize = new long[]{1L, k};
                    } else {
                        scale2d = weightScale;
                        blkSize = fp8BlockSize;
                    }
                    out.put(canonicalKey, weight);
                    out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SCALE, scale2d);
                    out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SIZE, Nd4j.createFromArray(blkSize));
                    if (releaseConsumedWeights && scale2d != weightScale) {
                        closeRemoved(hfWeights, base + ".weight_scale");
                    }
                    return;
                }
            }

            INDArray converted = convertDenseWeight(weight, targetDtype);
            if (releaseConsumedWeights && converted != weight) {
                closeRemoved(hfWeights, base + ".weight");
            }
            out.put(canonicalKey, converted);
            return;
        }
    }

    /**
     * Map an RMSNorm weight (optionally adding +1.0 for zero-centered conventions like Qwen3.5/Gemma).
     */
    public static void putRmsNormAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                     String canonicalKey, boolean plusOne, String... hfKeys) {
        for (String hfKey : hfKeys) {
            INDArray arr = hfWeights.get(hfKey);
            if (arr != null) {
                if (plusOne) {
                    INDArray f = arr.dataType() == DataType.FLOAT ? arr.dup() : arr.castTo(DataType.FLOAT);
                    out.put(canonicalKey, f.addi(1.0f));
                } else {
                    out.put(canonicalKey, arr.dataType() == DataType.FLOAT ? arr : arr.castTo(DataType.FLOAT));
                }
                return;
            }
        }
    }

    /**
     * Map a 1-D bias vector (e.g. attention QKV bias or MoE router correction bias).
     */
    public static void putBiasAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                  String canonicalKey, DataType targetDtype, String... hfKeys) {
        for (String hfKey : hfKeys) {
            INDArray arr = hfWeights.get(hfKey);
            if (arr != null) {
                out.put(canonicalKey, convertDenseWeight(arr, targetDtype));
                return;
            }
        }
    }

    /**
     * Map a 1-D depthwise conv weight (squeezing singleton channel axis {@code [C, 1, K] -> [C, K]}).
     */
    public static void putConv1dWeightAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                          String canonicalKey, DataType targetDtype, String... hfKeys) {
        for (String hfKey : hfKeys) {
            INDArray arr = hfWeights.get(hfKey);
            if (arr != null) {
                INDArray shaped = (arr.rank() == 3 && arr.size(1) == 1)
                        ? arr.reshape(arr.size(0), arr.size(2)).dup()
                        : arr;
                INDArray converted = convertDenseWeight(shaped, targetDtype);
                if (shaped != arr && converted != shaped && !shaped.wasClosed()) {
                    shaped.close();
                }
                out.put(canonicalKey, converted);
                return;
            }
        }
    }

    /**
     * Stack HuggingFace per-expert weights ({@code mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight})
     * or pass through already-stacked 3-D expert tensors ({@code mlp.experts.gate_up_proj} /
     * {@code down_proj}) into canonical GGUF {@code blk.{i}.ffn_{gate,up,down,gate_up}_exps.weight}.
     */
    public static void translateRoutedExperts(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                              String hfLayer, String blk, int numExperts,
                                              DataType targetDtype, boolean releaseConsumedWeights) {
        String expPrefix = hfLayer + "mlp.experts.";
        // Case 1: Already-stacked 3-D tensors (e.g. Qwen3.5-MoE / newer transformers)
        INDArray stackedGateUp = firstNonNull(hfWeights,
                expPrefix + "gate_up_proj.weight", expPrefix + "gate_up_proj");
        INDArray stackedDown = firstNonNull(hfWeights,
                expPrefix + "down_proj.weight", expPrefix + "down_proj");
        if (stackedGateUp != null && stackedDown != null) {
            out.put(blk + "ffn_gate_up_exps.weight", convertDenseWeight(stackedGateUp, targetDtype));
            out.put(blk + "ffn_down_exps.weight", convertDenseWeight(stackedDown, targetDtype));
            return;
        }
        INDArray stackedGate = firstNonNull(hfWeights, expPrefix + "gate_proj.weight", expPrefix + "gate_proj");
        INDArray stackedUp = firstNonNull(hfWeights, expPrefix + "up_proj.weight", expPrefix + "up_proj");
        if (stackedGate != null && stackedUp != null && stackedDown != null) {
            out.put(blk + "ffn_gate_exps.weight", convertDenseWeight(stackedGate, targetDtype));
            out.put(blk + "ffn_up_exps.weight", convertDenseWeight(stackedUp, targetDtype));
            out.put(blk + "ffn_down_exps.weight", convertDenseWeight(stackedDown, targetDtype));
            return;
        }

        // Case 2: Individual per-expert tensors mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight
        if (numExperts <= 0 || !hfWeights.containsKey(expPrefix + "0.gate_proj.weight")) {
            return;
        }
        INDArray[] gates = new INDArray[numExperts];
        INDArray[] ups = new INDArray[numExperts];
        INDArray[] downs = new INDArray[numExperts];
        for (int e = 0; e < numExperts; e++) {
            String ep = expPrefix + e + ".";
            INDArray g = hfWeights.get(ep + "gate_proj.weight");
            INDArray u = hfWeights.get(ep + "up_proj.weight");
            INDArray d = hfWeights.get(ep + "down_proj.weight");
            if (g == null || u == null || d == null) {
                throw new IllegalStateException("Incomplete per-expert SafeTensors weights at " + ep);
            }
            gates[e] = convertDenseWeight(g, targetDtype);
            ups[e] = convertDenseWeight(u, targetDtype);
            downs[e] = convertDenseWeight(d, targetDtype);
        }
        out.put(blk + "ffn_gate_exps.weight", Nd4j.stack(0, gates));
        out.put(blk + "ffn_up_exps.weight", Nd4j.stack(0, ups));
        out.put(blk + "ffn_down_exps.weight", Nd4j.stack(0, downs));
        if (releaseConsumedWeights) {
            for (int e = 0; e < numExperts; e++) {
                String ep = expPrefix + e + ".";
                if (gates[e] != hfWeights.get(ep + "gate_proj.weight") && !gates[e].wasClosed()) gates[e].close();
                if (ups[e] != hfWeights.get(ep + "up_proj.weight") && !ups[e].wasClosed()) ups[e].close();
                if (downs[e] != hfWeights.get(ep + "down_proj.weight") && !downs[e].wasClosed()) downs[e].close();
                closeRemoved(hfWeights, ep + "gate_proj.weight");
                closeRemoved(hfWeights, ep + "up_proj.weight");
                closeRemoved(hfWeights, ep + "down_proj.weight");
            }
        }
    }

    public static INDArray dequantizeOrConvertEmbed(Map<String, INDArray> hfWeights, String weightKey,
                                                    Map<String, Object> quantCfg, DataType targetDtype,
                                                    boolean releaseConsumedWeights) {
        INDArray arr = hfWeights.get(weightKey);
        if (arr == null) {
            return null;
        }
        if (arr.dataType() == DataType.UINT32 && weightKey.endsWith(".weight")) {
            String base = weightKey.substring(0, weightKey.length() - ".weight".length());
            INDArray scales = hfWeights.get(base + ".scales");
            INDArray biases = hfWeights.get(base + ".biases");
            if (scales != null && biases != null) {
                int groupSize = resolveMlxGroupSize(quantCfg, base);
                DataType outType = targetDtype != null
                        ? targetDtype
                        : (scales.dataType().isFPType() ? scales.dataType() : DataType.BFLOAT16);
                INDArray deq = Qwen4SafeTensorsBuilder.dequantizeMlxAffine2d(arr, scales, biases, groupSize, outType);
                if (releaseConsumedWeights) {
                    closeRemoved(hfWeights, weightKey);
                    closeRemoved(hfWeights, base + ".scales");
                    closeRemoved(hfWeights, base + ".biases");
                }
                return deq;
            }
        }
        INDArray converted = convertDenseWeight(arr, targetDtype);
        if (releaseConsumedWeights && converted != arr) {
            closeRemoved(hfWeights, weightKey);
        }
        return converted;
    }

    public static INDArray convertDenseWeight(INDArray arr, DataType targetDtype) {
        if (arr == null || targetDtype == null) {
            return arr;
        }
        DataType src = arr.dataType();
        if (src == targetDtype || !src.isFPType()
                || src == DataType.FLOAT8 || src == DataType.FLOAT8_E5M2) {
            return arr;
        }
        return arr.castTo(targetDtype);
    }

    public static String detectLanguageModelPrefix(Map<String, INDArray> hfWeights) {
        for (String key : hfWeights.keySet()) {
            if (key.startsWith("model.language_model.")) {
                return "model.language_model.";
            }
            if (key.startsWith("language_model.model.")) {
                return "language_model.model.";
            }
        }
        return "model.";
    }

    public static boolean hasAnyKeyWithPrefix(Map<String, INDArray> map, String prefix) {
        for (String key : map.keySet()) {
            if (key.startsWith(prefix)) {
                return true;
            }
        }
        return false;
    }

    public static long[] parseFp8BlockSize(Map<String, Object> rootConfig, Map<String, Object> textCfg) {
        Map<String, Object> quantCfg = asMap(rootConfig != null ? rootConfig.get("quantization_config") : null);
        if (quantCfg == null && textCfg != null) {
            quantCfg = asMap(textCfg.get("quantization_config"));
        }
        if (quantCfg != null) {
            Object bs = quantCfg.get("weight_block_size");
            if (bs instanceof List) {
                List<?> list = (List<?>) bs;
                if (list.size() == 2 && list.get(0) instanceof Number && list.get(1) instanceof Number) {
                    return new long[]{((Number) list.get(0)).longValue(), ((Number) list.get(1)).longValue()};
                }
            }
        }
        return new long[]{128L, 128L};
    }

    public static Map<String, Object> extractMlxQuantConfig(Map<String, Object> rootConfig,
                                                            Map<String, Object> textCfg) {
        Map<String, Object> q = asMap(rootConfig != null ? rootConfig.get("quantization") : null);
        if (q != null) {
            return q;
        }
        q = asMap(textCfg != null ? textCfg.get("quantization") : null);
        return q != null ? q : Collections.emptyMap();
    }

    public static DataType resolveTargetDataType(PipelineLoader.LoadConfig loadConfig,
                                                 Map<String, Object> rootConfig,
                                                 Map<String, Object> textCfg) {
        if (loadConfig != null) {
            if (loadConfig.convertToFloat32()) {
                return DataType.FLOAT;
            }
            String req = loadConfig.getDataType();
            if (req != null && !req.isBlank() && !"auto".equalsIgnoreCase(req.trim())) {
                ND4JInferenceWeightDataType parsed = ND4JInferenceWeightDataType.fromString(req);
                switch (parsed) {
                    case FLOAT32:
                        return DataType.FLOAT;
                    case FLOAT16:
                        return DataType.HALF;
                    case BFLOAT16:
                        return DataType.BFLOAT16;
                    default:
                        break;
                }
            }
        }
        String nativeDtype = getString(textCfg, "dtype",
                getString(textCfg, "torch_dtype",
                        getString(rootConfig, "dtype", getString(rootConfig, "torch_dtype", "bfloat16"))));
        String lower = nativeDtype.toLowerCase(Locale.ROOT);
        if (lower.contains("bfloat16") || "bf16".equals(lower)) {
            return DataType.BFLOAT16;
        }
        if (lower.contains("float32") || "fp32".equals(lower)) {
            return DataType.FLOAT;
        }
        return DataType.HALF;
    }

    // ========================================================================
    // Generic JSON map accessors
    // ========================================================================

    @SuppressWarnings("unchecked")
    public static Map<String, Object> asMap(Object obj) {
        return obj instanceof Map ? (Map<String, Object>) obj : null;
    }

    public static int getInt(Map<String, Object> map, String key, int defaultValue) {
        if (map == null) return defaultValue;
        Object val = map.get(key);
        return val instanceof Number ? ((Number) val).intValue() : defaultValue;
    }

    public static float getFloat(Map<String, Object> map, String key, float defaultValue) {
        if (map == null) return defaultValue;
        Object val = map.get(key);
        return val instanceof Number ? ((Number) val).floatValue() : defaultValue;
    }

    public static boolean getBoolean(Map<String, Object> map, String key, boolean defaultValue) {
        if (map == null) return defaultValue;
        Object val = map.get(key);
        return val instanceof Boolean ? (Boolean) val : defaultValue;
    }

    public static Boolean getOptionalBoolean(Map<String, Object> map, String key) {
        if (map == null) return null;
        Object val = map.get(key);
        return val instanceof Boolean ? (Boolean) val : null;
    }

    public static String getString(Map<String, Object> map, String key, String defaultValue) {
        if (map == null) return defaultValue;
        Object val = map.get(key);
        return val instanceof String ? (String) val : defaultValue;
    }

    public static List<String> getStringList(Map<String, Object> map, String key) {
        if (map == null) return Collections.emptyList();
        Object val = map.get(key);
        if (!(val instanceof List)) return Collections.emptyList();
        List<?> raw = (List<?>) val;
        List<String> out = new ArrayList<>(raw.size());
        for (Object item : raw) {
            if (item != null) {
                out.add(item.toString());
            }
        }
        return out;
    }

    public static List<Integer> getIntList(Map<String, Object> map, String key) {
        if (map == null) return Collections.emptyList();
        Object val = map.get(key);
        if (!(val instanceof List)) return Collections.emptyList();
        List<?> raw = (List<?>) val;
        List<Integer> out = new ArrayList<>(raw.size());
        for (Object item : raw) {
            if (item instanceof Number) {
                out.add(((Number) item).intValue());
            }
        }
        return out;
    }

    private static INDArray firstNonNull(Map<String, INDArray> map, String... keys) {
        for (String key : keys) {
            INDArray val = map.get(key);
            if (val != null) {
                return val;
            }
        }
        return null;
    }

    private static INDArray toPositiveScalarFloat(INDArray raw, String key, Map<String, INDArray> releaseMap) {
        float val = raw.getFloat(0);
        if (!Float.isFinite(val) || val <= 0.0f) {
            throw new IllegalArgumentException("Invalid positive scalar scale for " + key + ": " + val);
        }
        if (raw.dataType() == DataType.FLOAT && raw.rank() == 0) {
            return raw;
        }
        INDArray scalar = Nd4j.scalar(DataType.FLOAT, val);
        if (releaseMap != null) {
            closeRemoved(releaseMap, key);
        }
        return scalar;
    }

    private static INDArray buildMlxMeta(INDArray packedW, INDArray scales, String tensorBase,
                                         Map<String, Object> quantCfg) {
        int groupSize = resolveMlxGroupSize(quantCfg, tensorBase);
        long packedK = packedW.size(packedW.rank() - 1);
        long numGroups = scales.size(scales.rank() - 1);
        long logicalK = numGroups * groupSize;
        int bits = (int) ((packedK * 32L) / logicalK);
        return Nd4j.createFromArray(new long[]{groupSize, bits, logicalK});
    }

    private static int resolveMlxGroupSize(Map<String, Object> quantCfg, String tensorBase) {
        if (quantCfg != null && !quantCfg.isEmpty()) {
            Map<String, Object> perTensor = asMap(quantCfg.get(tensorBase));
            if (perTensor != null) {
                int gs = getInt(perTensor, "group_size", -1);
                if (gs > 0) {
                    return gs;
                }
            }
            int def = getInt(quantCfg, "group_size", -1);
            if (def > 0) {
                return def;
            }
        }
        return 64;
    }

    private static void closeRemoved(Map<String, INDArray> map, String key) {
        INDArray removed = map.remove(key);
        if (removed != null && !removed.wasClosed()) {
            removed.close();
        }
    }
}
