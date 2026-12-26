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
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Mistral 5 / NemoChonk hybrid decoder architecture ({@code mistralai/NemoChonk-Nano-95B-A7B-Preview},
 * {@code mistralai/NemoChonk-Flash-422B-A24B-Preview}, {@code elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark},
 * and {@code ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF}, GGUF architecture {@code nemochonk}).
 *
 * <p>Implements the exact architecture specified in {@code llama.cpp/src/models/nemochonk.cpp} and
 * {@code hyperflare-recipes/recipes/mistral5}:</p>
 * <ul>
 *   <li><b>3-stream static-logit Wide Residual</b> ({@code hc_attn_{read,write,mix}}, {@code hc_ffn_{read,write,mix}},
 *       {@code hc_moe_read}, {@code hc_head_read}).</li>
 *   <li><b>Gated Delta Product (GDP)</b> linear-attention layers ({@code n_head_kv == 0}, {@code num_householder = 3}):
 *       separate Q/K/V projections, depthwise causal conv1d + SiLU, L2-normalized Q/K, softplus log-decay with optional
 *       lower clamp ({@code ssm.decay_min}), 3-step Householder expansion directly onto native {@code gated_delta_rule}
 *       with non-square {@code [B, H, D_k=128, D_v=64]} state, and Mamba-2 gated RMSNorm
 *       ({@code RMSNorm(out * SiLU(z)) * ssm_norm}).</li>
 *   <li><b>NoPE Sparse-MQA + DSA Lightning Indexer</b> attention layers ({@code n_head_kv = 1}, no RoPE):
 *       standard in-graph KV cache via {@code dotProductAttentionV2} plus token-level DSA lightning indexer
 *       ({@code indexer.{q_norm,k_norm,attn_q_b,attn_k,proj}}) on the {@code past_qsa_k_cache.N} /
 *       {@code qsa_k_cache_out_N} ABI.</li>
 *   <li><b>Clamped Squared-ReLU</b> activation ({@code relu(clamp * tanh(x / clamp))^2}, default {@code clamp = 16.0})
 *       for dense FFNs, shared experts, and routed experts.</li>
 *   <li><b>Shortcut Latent MoE</b>: pre-mixer wide-residual shortcut read ({@code hc_moe_read} +
 *       {@code ffn_pre_exp_norm}), normalized-sigmoid top-K routing with {@code score}-space (Nano) or
 *       {@code logit}-space (Flash) load-balancing bias, {@code ffn_latent_down}, sparse top-K routed experts,
 *       {@code ffn_routed_norm}, {@code ffn_latent_up}, plus always-on clamped squared-ReLU shared expert.</li>
 *   <li><b>Optional bundled NextN/MTP predictor</b> on the standard {@code mtp_*} ABI.</li>
 *   <li><b>FP32 output logits</b> ({@code unemb_logits_in_fp32}), with every 2-D linear routed through
 *       {@link QuantizedLinear} so packed GGUF (Q4_K/Q8_0/MXFP4) and native NVFP4 ({@code modelopt_nvfp4_linear})
 *       execute without dequantizing weights.</li>
 * </ul>
 */
@Slf4j
public class NemoChonkArchitecture implements ModelArchitecture {

    private static final Set<String> VARIANTS = Set.of(
            "nemochonk", "nemo_chonk", "nemo-chonk",
            "mistral5", "mistral_5", "mistral-5");

    /** Indexer raw-key cache placeholder prefix matching {@code Qwen4Architecture} / {@code DecoderInputBuilder}. */
    public static final String QSA_K_CACHE_PREFIX = "past_qsa_k_cache.";
    /** Indexer raw-key cache output prefix matching {@code Qwen4Architecture}. */
    public static final String QSA_K_CACHE_OUT_PREFIX = "qsa_k_cache_out_";

    private static final double DEFAULT_RMS_NORM_EPS = 1e-5;
    private static final double DEFAULT_INDEXER_NORM_EPS = 1e-6;
    private static final double L2_NORM_EPS = 1e-6;
    private static final float DEFAULT_RELU_CLAMP = 16.0f;
    private static final float ROUTER_NORM_EPS = 1e-20f;
    private static final double MASK_FILL = -1.0e9;

    public static boolean handles(String architecture) {
        return architecture != null && VARIANTS.contains(architecture.toLowerCase(Locale.ROOT));
    }

    @Override
    public String getName() {
        return "nemochonk";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return VARIANTS;
    }

    @Override
    public boolean canHandle(GGMLMetadata metadata) {
        return metadata != null && handles(metadata.getArchitecture());
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "nemochonk";
    }

    @Override
    public String getModelSystemProperty() {
        return "nemochonk.gguf.path";
    }

    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        Layout c = Layout.fromMetadata(metadata, null);
        return ArchitectureConfig.builder()
                .numLayers(c.numTrunkLayers)
                .numMtpLayers(c.numMtpLayers)
                .hiddenSize(c.hiddenSize)
                .intermediateSize(c.maxDenseFfn)
                .numAttentionHeads(c.numHeads)
                .numKVHeads(c.attnKvHeads)
                .headDim(c.headDim)
                .vocabSize(c.vocabSize)
                .contextLength(c.contextLength)
                .layerNormEpsilon((float) c.rmsNormEps)
                .ropeFreqBase(10000.0f)
                .useSwiGLU(false)
                .useRotaryEmbeddings(false)
                .decoderOnly(true)
                .numExperts(c.numExperts)
                .numExpertsPerToken(c.numExpertsUsed)
                .expertFeedForwardLength(c.maxExpFfn)
                .expertWeightsScale(c.expertWeightsScale)
                .expertWeightsNorm(c.expertWeightsNorm)
                .expertGatingFunc(ArchitectureConfig.EXPERT_GATING_SIGMOID)
                .ssmGroupCount(c.ssmHeads)
                .kvHeadsPerLayer(c.kvHeadsPerLayerList())
                .build();
    }

    @Override
    public Map<String, String> getTensorNamePatterns() {
        Map<String, String> patterns = new LinkedHashMap<>();
        patterns.put("token_embd.weight", "token_embd.weight");
        patterns.put("output_norm.weight", "output_norm.weight");
        patterns.put("output.weight", "output.weight");
        patterns.put("hc_head_read.weight", "hc_head_read.weight");
        patterns.put("blk.{layer}.attn_norm.weight", "blk.{layer}.attn_norm.weight");
        patterns.put("blk.{layer}.attn_q.weight", "blk.{layer}.attn_q.weight");
        patterns.put("blk.{layer}.attn_k.weight", "blk.{layer}.attn_k.weight");
        patterns.put("blk.{layer}.attn_v.weight", "blk.{layer}.attn_v.weight");
        patterns.put("blk.{layer}.attn_output.weight", "blk.{layer}.attn_output.weight");
        patterns.put("blk.{layer}.attn_gate.weight", "blk.{layer}.attn_gate.weight");
        patterns.put("blk.{layer}.ssm_conv1d.weight", "blk.{layer}.ssm_conv1d.weight");
        patterns.put("blk.{layer}.ssm_alpha.weight", "blk.{layer}.ssm_alpha.weight");
        patterns.put("blk.{layer}.ssm_beta.weight", "blk.{layer}.ssm_beta.weight");
        patterns.put("blk.{layer}.ssm_a", "blk.{layer}.ssm_a");
        patterns.put("blk.{layer}.ssm_dt.bias", "blk.{layer}.ssm_dt.bias");
        patterns.put("blk.{layer}.ssm_norm.weight", "blk.{layer}.ssm_norm.weight");
        patterns.put("blk.{layer}.hc_attn_read.weight", "blk.{layer}.hc_attn_read.weight");
        patterns.put("blk.{layer}.hc_attn_write.weight", "blk.{layer}.hc_attn_write.weight");
        patterns.put("blk.{layer}.hc_attn_mix.weight", "blk.{layer}.hc_attn_mix.weight");
        patterns.put("blk.{layer}.hc_ffn_read.weight", "blk.{layer}.hc_ffn_read.weight");
        patterns.put("blk.{layer}.hc_ffn_write.weight", "blk.{layer}.hc_ffn_write.weight");
        patterns.put("blk.{layer}.hc_ffn_mix.weight", "blk.{layer}.hc_ffn_mix.weight");
        patterns.put("blk.{layer}.hc_moe_read.weight", "blk.{layer}.hc_moe_read.weight");
        patterns.put("blk.{layer}.ffn_norm.weight", "blk.{layer}.ffn_norm.weight");
        patterns.put("blk.{layer}.ffn_up.weight", "blk.{layer}.ffn_up.weight");
        patterns.put("blk.{layer}.ffn_down.weight", "blk.{layer}.ffn_down.weight");
        patterns.put("blk.{layer}.ffn_pre_exp_norm.weight", "blk.{layer}.ffn_pre_exp_norm.weight");
        patterns.put("blk.{layer}.ffn_gate_inp.weight", "blk.{layer}.ffn_gate_inp.weight");
        patterns.put("blk.{layer}.ffn_exp_probs_b.bias", "blk.{layer}.ffn_exp_probs_b.bias");
        patterns.put("blk.{layer}.ffn_latent_down.weight", "blk.{layer}.ffn_latent_down.weight");
        patterns.put("blk.{layer}.ffn_routed_norm.weight", "blk.{layer}.ffn_routed_norm.weight");
        patterns.put("blk.{layer}.ffn_latent_up.weight", "blk.{layer}.ffn_latent_up.weight");
        patterns.put("blk.{layer}.ffn_up_exps.weight", "blk.{layer}.ffn_up_exps.weight");
        patterns.put("blk.{layer}.ffn_down_exps.weight", "blk.{layer}.ffn_down_exps.weight");
        patterns.put("blk.{layer}.ffn_up_shexp.weight", "blk.{layer}.ffn_up_shexp.weight");
        patterns.put("blk.{layer}.ffn_down_shexp.weight", "blk.{layer}.ffn_down_shexp.weight");
        return patterns;
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        return buildGraph(SameDiff.create(), metadata, weights, options);
    }

    public SameDiff buildGraph(SameDiff sd, GGMLMetadata metadata, Map<String, INDArray> weights,
                               ConversionOptions options) {
        Layout c = Layout.fromMetadata(metadata, weights);
        DataType dtype = options != null && options.getTargetDataType() != null
                ? options.getTargetDataType() : DataType.FLOAT;

        log.info("Building NemoChonk graph: trunkLayers={}, mtpLayers={}, hidden={}, heads={}, headDim={}, "
                        + "nStream={}, gdpHeads={}, dK={}, dV={}, householder={}, experts={}(top-{}, latent={}), "
                        + "idxHeads={}, idxDim={}, topK={}, biasSpace={}, dtype={}",
                c.numTrunkLayers, c.numMtpLayers, c.hiddenSize, c.numHeads, c.headDim,
                c.numStreams, c.ssmHeads, c.ssmStateSize, c.ssmHeadV, c.numHouseholder,
                c.numExperts, c.numExpertsUsed, c.moeLatentSize,
                c.idxHeads, c.idxHeadDim, c.idxTopK,
                c.routerBiasOnLogits ? "logit" : "score", dtype);

        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable positionOffset = sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable actualSequenceLength = sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("_causal_mask", DataType.FLOAT, -1, -1, -1, -1);

        SDVariable tokEmbedW = weight(sd, weights, "token_embd.weight");
        SDVariable xEmbed = GGMLDTypePolicy.castTo(
                sd.gather("embed_raw", tokEmbedW, inputIds, 0), "embed_tokens", dtype);

        // Initialize wide-residual stream tensor [B, L, nStream, hidden] in FLOAT for numerical fidelity.
        SDVariable xEmbedF32 = cast(xEmbed, DataType.FLOAT);
        SDVariable xExp = sd.expandDims("wide_init_exp", xEmbedF32, 2);
        SDVariable[] initCopies = new SDVariable[c.numStreams];
        for (int s = 0; s < c.numStreams; s++) {
            initCopies[s] = xExp;
        }
        SDVariable streams = c.numStreams == 1
                ? xExp
                : sd.concat("wide_streams_init", 2, initCopies);

        List<String> outputs = new ArrayList<>();
        SDVariable actualLenGdp = null;

        for (int l = 0; l < c.numTrunkLayers; l++) {
            String p = "blk." + l + ".";
            SDVariable cur = readWideStream(sd, streams,
                    weight(sd, weights, p + "hc_attn_read.weight"),
                    weight(sd, weights, p + "attn_norm.weight"),
                    c.rmsNormEps, "attn_norm_" + l, dtype);

            boolean hasShortcut = weights.containsKey(p + "hc_moe_read.weight")
                    && weights.containsKey(p + "ffn_pre_exp_norm.weight");
            SDVariable shortcut = hasShortcut
                    ? readWideStream(sd, streams,
                            weight(sd, weights, p + "hc_moe_read.weight"),
                            weight(sd, weights, p + "ffn_pre_exp_norm.weight"),
                            c.rmsNormEps, "moe_shortcut_" + l, dtype)
                    : null;

            SDVariable mixerOut;
            if (c.isRecurrent[l]) {
                if (actualLenGdp == null) {
                    actualLenGdp = actualSequenceLength.mul("actual_len_gdp", (long) c.numHouseholder);
                }
                SDVariable gdnStateIn = sd.placeHolder("past_gdn_state." + l, DataType.FLOAT,
                        -1, c.ssmHeads, c.ssmStateSize, c.ssmHeadV);
                SDVariable convStateIn = sd.placeHolder("past_conv_state." + l, dtype,
                        -1, c.gdpConvChannels(), c.ssmConvKernel - 1);
                mixerOut = buildGdp(sd, inputIds, cur, l, c, weights, dtype,
                        gdnStateIn, convStateIn, actualSequenceLength, actualLenGdp, outputs);
            } else {
                SDVariable kc = sd.placeHolder("past_key_values." + l + ".key", dtype,
                        -1, -1, c.kvHeadsPerLayer[l], c.headDim);
                SDVariable vc = sd.placeHolder("past_key_values." + l + ".value", dtype,
                        -1, -1, c.kvHeadsPerLayer[l], c.headDim);
                SDVariable qsaKCache = hasIndexer(weights, p)
                        ? sd.placeHolder(QSA_K_CACHE_PREFIX + l, dtype, -1, -1, c.idxHeadDim)
                        : null;
                mixerOut = buildSparseMqa(sd, inputIds, cur, l, p, "l" + l, c, weights, dtype,
                        positionOffset, cachePosition, causalMask, kc, vc, qsaKCache,
                        "k_rope_" + l, "v_heads_" + l, QSA_K_CACHE_OUT_PREFIX + l, outputs);
            }

            streams = writeWideStream(sd, streams,
                    weight(sd, weights, p + "hc_attn_mix.weight"),
                    weight(sd, weights, p + "hc_attn_write.weight"),
                    mixerOut, "wide_post_attn_" + l);

            if (weights.containsKey(p + "ffn_norm.weight")) {
                SDVariable ffnIn = readWideStream(sd, streams,
                        weight(sd, weights, p + "hc_ffn_read.weight"),
                        weight(sd, weights, p + "ffn_norm.weight"),
                        c.rmsNormEps, "ffn_norm_" + l, dtype);
                SDVariable ffnOut;
                if (c.expFfnPerLayer[l] > 0 || weights.containsKey(p + "ffn_gate_inp.weight")) {
                    SDVariable routedIn = shortcut != null ? shortcut : ffnIn;
                    ffnOut = buildLatentMoe(sd, ffnIn, routedIn, l, p, "l" + l, c, weights, dtype);
                } else {
                    ffnOut = buildDenseClampedRelu2Ffn(sd, ffnIn, p, "l" + l, c.reluClamp, weights, dtype);
                }
                streams = writeWideStream(sd, streams,
                        weight(sd, weights, p + "hc_ffn_mix.weight"),
                        weight(sd, weights, p + "hc_ffn_write.weight"),
                        ffnOut, "wide_post_ffn_" + l);
            }
        }

        // Final wide-residual readout + RMSNorm -> last_hidden_state
        SDVariable finalHidden = readWideStream(sd, streams,
                weight(sd, weights, "hc_head_read.weight"),
                weight(sd, weights, "output_norm.weight"),
                c.rmsNormEps, "last_hidden_state", dtype);
        outputs.add("last_hidden_state");

        String headKey = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        SDVariable lmHeadW = weight(sd, weights, headKey);
        QuantizedLinear.matMulFloatOutput(sd, "logits", finalHidden, lmHeadW, weights, headKey, dtype);
        outputs.add("logits");

        if (c.numMtpLayers > 0 && hasMtpWeights(weights, c.numTrunkLayers)) {
            buildMtpBranch(sd, c, weights, dtype, tokEmbedW, lmHeadW, headKey, outputs);
        }

        sd.setOutputs(outputs);
        return sd;
    }

    // -------------------------------------------------------------------------
    // Wide Residual helpers
    // -------------------------------------------------------------------------

    private static SDVariable readWideStream(SameDiff sd, SDVariable streams,
                                             SDVariable readW, SDVariable normW,
                                             double eps, String outName, DataType dtype) {
        SDVariable w = sd.reshape(outName + "_rw", cast(readW, DataType.FLOAT), 1, 1, -1, 1);
        SDVariable sum = streams.mul(outName + "_rmul", w).sum(outName + "_rsum", false, 2);
        return rmsNorm(sd, outName, GGMLDTypePolicy.castTo(sum, outName + "_rcast", dtype), normW, eps);
    }

    private static SDVariable writeWideStream(SameDiff sd, SDVariable streams,
                                              SDVariable mixW, SDVariable writeW,
                                              SDVariable update, String outName) {
        // streams: [B, L, S, H]; mixW: [S, S]; writeW: [S]; update: [B, L, H]
        SDVariable mixF32 = cast(mixW, DataType.FLOAT);
        SDVariable streamsPerm = streams.permute(0, 1, 3, 2); // [B, L, H, S]
        SDVariable mixedPerm = sd.mmul(outName + "_mix_mm", streamsPerm, mixF32.permute(1, 0));
        SDVariable mixed = mixedPerm.permute(0, 1, 3, 2); // [B, L, S, H]

        SDVariable w = sd.reshape(outName + "_ww", cast(writeW, DataType.FLOAT), 1, 1, -1, 1);
        SDVariable updExp = sd.expandDims(outName + "_uexp", cast(update, DataType.FLOAT), 2);
        return mixed.add(outName, updExp.mul(outName + "_wmul", w));
    }

    // -------------------------------------------------------------------------
    // Gated Delta Product (GDP, num_householder = 3)
    // -------------------------------------------------------------------------

    private SDVariable buildGdp(SameDiff sd, SDVariable inputIds, SDVariable x, int layerIdx,
                                Layout c, Map<String, INDArray> weights, DataType dtype,
                                SDVariable gdnStateIn, SDVariable convStateIn,
                                SDVariable actualSequenceLength, SDVariable actualLenGdp,
                                List<String> outputs) {
        String p = "blk." + layerIdx + ".";
        int h = c.ssmHeads;
        int d = c.ssmStateSize;
        int v = c.ssmHeadV;
        int r = c.numHouseholder;
        int qDim = h * d;
        int kDim = r * h * d;
        int vDim = r * h * v;
        int channels = qDim + kDim + vDim;

        // 1. Separate Q, K, V projections through QuantizedLinear, concatenated for depthwise causal conv1d
        SDVariable qProj = linear(sd, weights, "gdp_q_proj_" + layerIdx, x, p + "attn_q.weight", dtype);
        SDVariable kProj = linear(sd, weights, "gdp_k_proj_" + layerIdx, x, p + "attn_k.weight", dtype);
        SDVariable vProj = linear(sd, weights, "gdp_v_proj_" + layerIdx, x, p + "attn_v.weight", dtype);
        SDVariable qkv = sd.concat("gdp_qkv_" + layerIdx, -1, qProj, kProj, vProj);

        // 2. Depthwise causal conv1d + SiLU
        SDVariable convW = weight(sd, weights, p + "ssm_conv1d.weight");
        SDVariable[] convRes = sd.nn().causalConv1d(
                new String[]{"gdp_conv_" + layerIdx, "conv_state_out_" + layerIdx},
                qkv, convW, null, convStateIn, actualSequenceLength, 1, 0);
        SDVariable mixed = cast(convRes[0], DataType.FLOAT);
        outputs.add("conv_state_out_" + layerIdx);

        // 3. Slice into Q [B, L, 1, H, d], K [B, L, r, H, d], V [B, L, r, H, v]
        SDVariable batch = sd.sizeAt("gdp_b_" + layerIdx, inputIds, 0);
        SDVariable seqLen = sd.sizeAt("gdp_l_" + layerIdx, inputIds, 1);
        SDVariable seqLenR = seqLen.mul("gdp_lr_" + layerIdx, (long) r);
        SDVariable one64 = sd.constant(1L);
        SDVariable rConst = sd.constant((long) r);
        SDVariable hConst = sd.constant((long) h);
        SDVariable dConst = sd.constant((long) d);
        SDVariable vConst = sd.constant((long) v);

        SDVariable qRaw = mixed.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, qDim));
        SDVariable kRaw = mixed.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(qDim, qDim + kDim));
        SDVariable vRaw = mixed.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(qDim + kDim, channels));

        SDVariable q5d = sd.reshape("gdp_q_5d_" + layerIdx, qRaw,
                sd.stack("gdp_q5s_" + layerIdx, 0, batch, seqLen, one64, hConst, dConst));
        SDVariable k5d = sd.reshape("gdp_k_5d_" + layerIdx, kRaw,
                sd.stack("gdp_k5s_" + layerIdx, 0, batch, seqLen, rConst, hConst, dConst));
        SDVariable v5d = sd.reshape("gdp_v_5d_" + layerIdx, vRaw,
                sd.stack("gdp_v5s_" + layerIdx, 0, batch, seqLen, rConst, hConst, vConst));

        // 4. L2-normalize Q and K along last dim (eps = 1e-6), matching llama.cpp build_gdn_l2_norm
        SDVariable qNorm = l2Norm(sd, "gdp_q_l2_" + layerIdx, q5d, d);
        SDVariable kNorm = l2Norm(sd, "gdp_k_l2_" + layerIdx, k5d, d);

        // 5. Beta [B, L, r, H] and log-decay g [B, L, 1, H]
        SDVariable betaLin = linearFloat(sd, weights, "gdp_beta_lin_" + layerIdx, x, p + "ssm_beta.weight", dtype);
        SDVariable beta = sd.nn().sigmoid("gdp_beta_sig_" + layerIdx, betaLin);
        SDVariable beta4d = sd.reshape("gdp_beta_4d_" + layerIdx, beta,
                sd.stack("gdp_b4s_" + layerIdx, 0, batch, seqLen, rConst, hConst));

        SDVariable alphaLin = linearFloat(sd, weights, "gdp_alpha_lin_" + layerIdx, x, p + "ssm_alpha.weight", dtype);
        SDVariable dtBias = cast(weight(sd, weights, p + "ssm_dt.bias"), DataType.FLOAT);
        SDVariable ssmA = cast(weight(sd, weights, p + "ssm_a"), DataType.FLOAT);
        SDVariable g = sd.nn().softplus("gdp_sp_" + layerIdx, alphaLin.add("gdp_ab_" + layerIdx, dtBias))
                .mul("gdp_g_raw_" + layerIdx, ssmA);
        if (c.ssmDecayMin < 0.0f) {
            g = sd.math().min("gdp_g_hi_" + layerIdx,
                    sd.math().max("gdp_g_lo_" + layerIdx, g, sd.constant(c.ssmDecayMin)),
                    sd.constant(0.0f));
        }

        // 6. Householder step layout: decay on first update (g padded right with 0), read on last (q padded left with 0)
        SDVariable qSteps;
        SDVariable gSteps;
        if (r > 1) {
            SDVariable rMinus1 = sd.constant((long) (r - 1));
            SDVariable qPad = sd.fill("gdp_q_pad_" + layerIdx,
                    sd.stack("gdp_qps_" + layerIdx, 0, batch, seqLen, rMinus1, hConst, dConst),
                    DataType.FLOAT, 0.0);
            qSteps = sd.concat("gdp_q_steps_" + layerIdx, 2, qPad, qNorm);

            SDVariable gExp = sd.expandDims("gdp_g_exp_" + layerIdx, g, 2);
            SDVariable gPad = sd.fill("gdp_g_pad_" + layerIdx,
                    sd.stack("gdp_gps_" + layerIdx, 0, batch, seqLen, rMinus1, hConst),
                    DataType.FLOAT, 0.0);
            gSteps = sd.concat("gdp_g_steps_" + layerIdx, 2, gExp, gPad);
        } else {
            qSteps = qNorm;
            gSteps = sd.expandDims("gdp_g_steps_" + layerIdx, g, 2);
        }

        // Flatten (L, r) -> L*r for native GatedDeltaRule with non-square [B, H, D_k, D_v] state
        SDVariable qFlat = sd.reshape("gdp_q_flat_" + layerIdx, qSteps,
                sd.stack("gdp_qfs_" + layerIdx, 0, batch, seqLenR, hConst, dConst));
        SDVariable kFlat = sd.reshape("gdp_k_flat_" + layerIdx, kNorm,
                sd.stack("gdp_kfs_" + layerIdx, 0, batch, seqLenR, hConst, dConst));
        SDVariable vFlat = sd.reshape("gdp_v_flat_" + layerIdx, v5d,
                sd.stack("gdp_vfs_" + layerIdx, 0, batch, seqLenR, hConst, vConst));
        SDVariable betaFlat = sd.reshape("gdp_beta_flat_" + layerIdx, beta4d,
                sd.stack("gdp_bfs_" + layerIdx, 0, batch, seqLenR, hConst));
        SDVariable gFlat = sd.reshape("gdp_g_flat_" + layerIdx, gSteps,
                sd.stack("gdp_gfs_" + layerIdx, 0, batch, seqLenR, hConst));

        SDVariable[] gdr = sd.nn().gatedDeltaRule(
                new String[]{"gdp_gdr_out_" + layerIdx, "gdn_state_out_" + layerIdx},
                qFlat, kFlat, vFlat, betaFlat, gFlat, gdnStateIn, actualLenGdp);
        outputs.add("gdn_state_out_" + layerIdx);

        // Extract every r-th output at step (r - 1): [B, L, H, D_v]
        SDVariable gdr5d = sd.reshape("gdp_gdr_5d_" + layerIdx, gdr[0],
                sd.stack("gdp_g5s_" + layerIdx, 0, batch, seqLen, rConst, hConst, vConst));
        SDVariable outHeads = gdr5d.get(SDIndex.all(), SDIndex.all(), SDIndex.point(r - 1),
                SDIndex.all(), SDIndex.all()); // [B, L, H, v]

        // 7. Mamba-2 gated RMSNorm (norm_before_gate = false): RMSNorm(out * SiLU(gate)) * ssm_norm
        SDVariable gateLin = linear(sd, weights, "gdp_gate_lin_" + layerIdx, x, p + "attn_gate.weight", dtype);
        SDVariable gateSilu = cast(sd.nn().silu("gdp_gate_silu_" + layerIdx, gateLin), DataType.FLOAT);
        SDVariable gateHeads = sd.reshape("gdp_gate_4d_" + layerIdx, gateSilu,
                sd.stack("gdp_gt4s_" + layerIdx, 0, batch, seqLen, hConst, vConst));
        SDVariable gated = outHeads.mul("gdp_gated_" + layerIdx, gateHeads);
        SDVariable normedHeads = rmsNorm(sd, "gdp_out_rms_" + layerIdx, gated, null, c.rmsNormEps);
        SDVariable normedFlat = sd.reshape("gdp_out_flat_" + layerIdx, normedHeads,
                sd.stack("gdp_ofs_" + layerIdx, 0, batch, seqLen, sd.constant((long) (h * v))));
        SDVariable ssmNormW = cast(weight(sd, weights, p + "ssm_norm.weight"), DataType.FLOAT);
        SDVariable scaled = GGMLDTypePolicy.castTo(
                normedFlat.mul("gdp_ssm_norm_" + layerIdx, ssmNormW), "gdp_o_in_" + layerIdx, dtype);

        return linear(sd, weights, "gdp_out_" + layerIdx, scaled, p + "attn_output.weight", dtype);
    }

    // -------------------------------------------------------------------------
    // NoPE Sparse-MQA + DSA Lightning Indexer
    // -------------------------------------------------------------------------

    private SDVariable buildSparseMqa(SameDiff sd, SDVariable inputIds, SDVariable x, int layerIdx,
                                      String p, String tag, Layout c, Map<String, INDArray> weights,
                                      DataType dtype, SDVariable positionOffset, SDVariable cachePosition,
                                      SDVariable causalMask, SDVariable kc, SDVariable vc, SDVariable qsaKCache,
                                      String kOutName, String vOutName, String qsaKOutName,
                                      List<String> outputs) {
        int kvHeads = layerIdx < c.kvHeadsPerLayer.length ? c.kvHeadsPerLayer[layerIdx] : c.attnKvHeads;
        int qDim = c.numHeads * c.headDim;

        SDVariable qProj = linear(sd, weights, "mqa_q_" + tag, x, p + "attn_q.weight", dtype);
        SDVariable kProj = linear(sd, weights, "mqa_k_" + tag, x, p + "attn_k.weight", dtype);
        SDVariable vProj = linear(sd, weights, "mqa_v_" + tag, x, p + "attn_v.weight", dtype);

        SDVariable q = sd.reshape("q_heads_" + tag, qProj, shape4d(sd, inputIds, c.numHeads, c.headDim));
        SDVariable k = sd.reshape(kOutName, kProj, shape4d(sd, inputIds, kvHeads, c.headDim));
        SDVariable v = sd.reshape(vOutName, vProj, shape4d(sd, inputIds, kvHeads, c.headDim));

        SDVariable effectiveMask = causalMask;
        if (qsaKCache != null && hasIndexer(weights, p)) {
            effectiveMask = buildDsaIndexerMask(sd, inputIds, x, p, tag, c, weights, dtype,
                    positionOffset, cachePosition, causalMask, qsaKCache, qsaKOutName, outputs);
        }

        // NoPE MQA attention with in-graph KV cache update and 1/sqrt(headDim) scaling (scaleFactor = 0.0 -> auto).
        SDVariable attn = sd.nn().dotProductAttentionV2(
                "attn_out_" + tag, q, v, k, null, null, kc, vc, cachePosition,
                effectiveMask, 0.0, 0.0, false, false, 0, 0);
        SDVariable attnFlat = sd.reshape("attn_flat_" + tag, attn, shape3d(sd, inputIds, qDim));
        outputs.add(kOutName);
        outputs.add(vOutName);
        return linear(sd, weights, "attn_proj_" + tag, attnFlat, p + "attn_output.weight", dtype);
    }

    private SDVariable buildDsaIndexerMask(SameDiff sd, SDVariable inputIds, SDVariable x,
                                           String p, String tag, Layout c, Map<String, INDArray> weights,
                                           DataType dtype, SDVariable positionOffset, SDVariable cachePosition,
                                           SDVariable causalMask, SDVariable qsaKCache, String qsaKOutName,
                                           List<String> outputs) {
        SDVariable batch = sd.sizeAt("idx_b_" + tag, inputIds, 0);
        SDVariable tq = sd.sizeAt("idx_tq_" + tag, inputIds, 1);
        SDVariable tk = sd.sizeAt("idx_tk_" + tag, qsaKCache, 1);
        SDVariable zero64 = sd.constant(0L);
        SDVariable one64 = sd.constant(1L);

        // 1. Indexer keys: LayerNorm(x @ W_k^T) and append to past_qsa_k_cache
        SDVariable idxKRaw = linear(sd, weights, "idx_k_proj_" + tag, x, p + "indexer.attn_k.weight", dtype);
        SDVariable idxK = layerNorm(sd, "idx_k_ln_" + tag, idxKRaw,
                weight(sd, weights, p + "indexer.k_norm.weight"),
                optionalWeight(sd, weights, p + "indexer.k_norm.bias"), c.indexerNormEps);

        SDVariable kvRange = sd.range(zero64, tk, one64, DataType.INT64);
        SDVariable relPos = kvRange.sub(cachePosition);
        SDVariable isNew = sd.math().and(kvRange.gte(cachePosition), kvRange.lt(cachePosition.add(tq)));
        SDVariable maxRel = sd.math().max(tq.sub(one64), zero64);
        SDVariable clampedRel = sd.math().min(sd.math().max(relPos, zero64), maxRel);
        SDVariable gatheredNew = sd.gather("idx_k_gath_" + tag, idxK, clampedRel, 1);
        gatheredNew = GGMLDTypePolicy.castTo(gatheredNew, "idx_k_gath_c_" + tag, qsaKCache.dataType());
        SDVariable isNew3d = sd.reshape("idx_k_new3d_" + tag, isNew, sd.stack(0, one64, tk, one64));
        SDVariable fullK = sd.where(qsaKOutName, gatheredNew, qsaKCache, isNew3d);
        outputs.add(qsaKOutName);

        // 2. Indexer queries: W_qb @ LayerNorm(x), weights: (W_proj @ x) / sqrt(idxHeads * idxHeadDim)
        SDVariable qNormed = layerNorm(sd, "idx_q_ln_" + tag, x,
                weight(sd, weights, p + "indexer.q_norm.weight"),
                optionalWeight(sd, weights, p + "indexer.q_norm.bias"), c.indexerNormEps);
        SDVariable idxQFlat = linear(sd, weights, "idx_q_proj_" + tag, qNormed, p + "indexer.attn_q_b.weight", dtype);
        SDVariable idxQ = sd.reshape("idx_q_4d_" + tag, cast(idxQFlat, DataType.FLOAT),
                shape4d(sd, inputIds, c.idxHeads, c.idxHeadDim));
        SDVariable idxW = linearFloat(sd, weights, "idx_w_proj_" + tag, x, p + "indexer.proj.weight", dtype)
                .mul("idx_w_scale_" + tag, 1.0 / Math.sqrt((double) c.idxHeads * c.idxHeadDim));

        // 3. Lightning indexer score[b, q, k] = sum_h(idxW[b, q, h] * ReLU(idxQ[b, q, h, :] . fullK[b, k, :]))
        SDVariable qPerm = idxQ.permute(0, 2, 1, 3); // [B, H_idx, Tq, D_idx]
        SDVariable q3d = sd.reshape("idx_q_3d_" + tag, qPerm,
                sd.stack(0, batch, tq.mul((long) c.idxHeads), sd.constant((long) c.idxHeadDim)));
        SDVariable k3d = cast(fullK, DataType.FLOAT).permute(0, 2, 1); // [B, D_idx, Tk]
        SDVariable dot3d = sd.linalg().mmul("idx_dot_3d_" + tag, q3d, k3d); // [B, H_idx * Tq, Tk]
        SDVariable dot = sd.reshape("idx_dot_4d_" + tag, dot3d,
                sd.stack(0, batch, sd.constant((long) c.idxHeads), tq, tk));
        SDVariable reluDot = sd.nn().relu("idx_relu_" + tag, dot, 0.0);
        SDVariable wExp = sd.expandDims("idx_w_exp_" + tag, idxW.permute(0, 2, 1), 3); // [B, H_idx, Tq, 1]
        SDVariable scores = reluDot.mul("idx_wmul_" + tag, wExp).sum("idx_scores_" + tag, false, 1); // [B, Tq, Tk]

        // 4. Causal + top-K sparse mask: pad scores by topK MASK_FILL entries so static topK always succeeds;
        //    when Tk <= topK, kthVal == MASK_FILL so every causally valid key passes unchanged.
        SDVariable causal3d = sd.squeeze("idx_cmask_3d_" + tag, causalMask, 1); // [1 or B, Tq, Tk]
        if (c.idxTopK <= 0) {
            return causalMask;
        }
        SDVariable maskedScores = scores.add("idx_scores_c_" + tag, causal3d);
        SDVariable padShape = sd.stack("idx_pad_s_" + tag, 0, batch, tq, sd.constant((long) c.idxTopK));
        SDVariable padFill = sd.fill("idx_pad_f_" + tag, padShape, DataType.FLOAT, MASK_FILL);
        SDVariable paddedScores = sd.concat("idx_scores_pad_" + tag, 2, maskedScores, padFill);
        SDVariable[] topk = sd.nn().topK(paddedScores, (double) c.idxTopK, true);
        SDVariable kthVal = topk[0].get(SDIndex.all(), SDIndex.all(),
                SDIndex.interval(c.idxTopK - 1, c.idxTopK));
        SDVariable isCausal = causal3d.gt(-1.0e4);
        SDVariable keep = sd.math().and(maskedScores.gte(kthVal), isCausal);
        SDVariable keep4d = sd.expandDims("idx_keep_4d_" + tag, keep, 1);
        SDVariable fill4d = sd.fill("idx_mfill_" + tag, sd.shape(keep4d), DataType.FLOAT, MASK_FILL);
        return sd.where("idx_eff_mask_" + tag, causalMask, fill4d, keep4d);
    }

    // -------------------------------------------------------------------------
    // Clamped Squared-ReLU Dense FFN & Shortcut Latent MoE
    // -------------------------------------------------------------------------

    private SDVariable buildDenseClampedRelu2Ffn(SameDiff sd, SDVariable x, String p, String tag,
                                                 float clampScale, Map<String, INDArray> weights, DataType dtype) {
        SDVariable up = linear(sd, weights, "ffn_up_" + tag, x, p + "ffn_up.weight", dtype);
        SDVariable act = clampedSquaredRelu(sd, "ffn_act_" + tag, up, clampScale);
        return linear(sd, weights, "ffn_down_" + tag, act, p + "ffn_down.weight", dtype);
    }

    private SDVariable buildLatentMoe(SameDiff sd, SDVariable sharedIn, SDVariable routedIn, int layerIdx,
                                      String p, String tag, Layout c, Map<String, INDArray> weights, DataType dtype) {
        int nExp = c.numExperts;
        int topK = c.numExpertsUsed;
        int latentDim = c.moeLatentSize;
        int hidden = c.hiddenSize;

        // 1. Router (FP32): normalized sigmoid with score-space (Nano) or logit-space (Flash) bias
        SDVariable routerLogits = linearFloat(sd, weights, "moe_router_" + tag,
                routedIn, p + "ffn_gate_inp.weight", dtype);
        SDVariable probs = sd.nn().sigmoid("moe_probs_" + tag, routerLogits);
        INDArray biasArr = weights.containsKey(p + "ffn_exp_probs_b.bias")
                ? weights.get(p + "ffn_exp_probs_b.bias")
                : weights.get(p + "ffn_exp_probs_b.weight");
        SDVariable selScores = c.routerBiasOnLogits ? routerLogits : probs;
        if (biasArr != null) {
            String biasName = weights.containsKey(p + "ffn_exp_probs_b.bias")
                    ? p + "ffn_exp_probs_b.bias" : p + "ffn_exp_probs_b.weight";
            SDVariable biasVar = cast(weight(sd, weights, biasName), DataType.FLOAT);
            selScores = selScores.add("moe_sel_scores_" + tag, biasVar);
        }

        SDVariable latent = linear(sd, weights, "moe_latent_down_" + tag,
                routedIn, p + "ffn_latent_down.weight", dtype);
        SDVariable latentFlat = sd.reshape("moe_lat_flat_" + tag, cast(latent, DataType.FLOAT), -1, latentDim);
        SDVariable probsFlat = sd.reshape("moe_probs_flat_" + tag, probs, -1, nExp);
        SDVariable scoresFlat = sd.reshape("moe_scores_flat_" + tag, selScores, -1, nExp);

        SDVariable[] topkOut = sd.nn().topK(scoresFlat, (double) topK, true);
        SDVariable topkIdx = topkOut[1].castTo(DataType.INT64);

        SDVariable nTokens = sd.sizeAt("moe_ntok_" + tag, latentFlat, 0);
        SDVariable tokIdx = sd.range(sd.constant(0L), nTokens, sd.constant(1L), DataType.INT64).reshape(-1, 1);
        SDVariable flatGatherIdx = tokIdx.mul((long) nExp).add(topkIdx);
        SDVariable selW = sd.gather("moe_sel_w_" + tag, sd.reshape(probsFlat, -1), flatGatherIdx, 0);
        if (c.expertWeightsNorm) {
            selW = selW.div("moe_sel_wnorm_" + tag, selW.sum(true, -1).add(ROUTER_NORM_EPS));
        }
        if (c.expertWeightsScale != 0.0f && c.expertWeightsScale != 1.0f) {
            selW = selW.mul("moe_sel_wscale_" + tag, c.expertWeightsScale);
        }

        // 2. Sparse top-K routed experts in latent space with clamped squared-ReLU
        SDVariable wUpExps = cast(weight(sd, weights, p + "ffn_up_exps.weight"), DataType.FLOAT);
        SDVariable wDownExps = cast(weight(sd, weights, p + "ffn_down_exps.weight"), DataType.FLOAT);
        SDVariable xRow = sd.expandDims("moe_xrow_" + tag, latentFlat, 1); // [T, 1, latentDim]
        SDVariable accum = null;
        for (int k = 0; k < topK; k++) {
            SDVariable eIdx = topkIdx.get(SDIndex.all(), SDIndex.point(k));
            SDVariable uW = sd.gather("moe_u_k" + k + "_" + tag, wUpExps, eIdx, 0);
            SDVariable dW = sd.gather("moe_d_k" + k + "_" + tag, wDownExps, eIdx, 0);
            SDVariable hUp = sd.linalg().mmul("moe_up_k" + k + "_" + tag, xRow, uW.permute(0, 2, 1));
            SDVariable hAct = clampedSquaredRelu(sd, "moe_act_k" + k + "_" + tag, hUp, c.reluClamp);
            SDVariable hDown = sd.linalg().mmul("moe_dn_k" + k + "_" + tag, hAct, dW.permute(0, 2, 1));
            SDVariable hSqueezed = sd.squeeze("moe_sq_k" + k + "_" + tag, hDown, 1); // [T, latentDim]
            SDVariable wk = sd.expandDims("moe_wk_k" + k + "_" + tag,
                    selW.get(SDIndex.all(), SDIndex.point(k)), 1); // [T, 1]
            SDVariable weighted = hSqueezed.mul("moe_w_k" + k + "_" + tag, wk);
            accum = accum == null ? weighted : accum.add("moe_acc_k" + k + "_" + tag, weighted);
        }

        SDVariable latentOut = sd.reshape("moe_lat_out_" + tag, accum,
                shape3d(sd, sharedIn, latentDim));
        if (weights.containsKey(p + "ffn_routed_norm.weight")) {
            latentOut = rmsNorm(sd, "moe_routed_norm_" + tag,
                    GGMLDTypePolicy.castTo(latentOut, "moe_lat_c_" + tag, dtype),
                    weight(sd, weights, p + "ffn_routed_norm.weight"), c.rmsNormEps);
        } else {
            latentOut = GGMLDTypePolicy.castTo(latentOut, "moe_lat_c_" + tag, dtype);
        }
        SDVariable routedOut = linear(sd, weights, "moe_latent_up_" + tag,
                latentOut, p + "ffn_latent_up.weight", dtype);

        // 3. Always-on shared expert (clamped squared-ReLU)
        SDVariable shUp = linear(sd, weights, "moe_sh_up_" + tag, sharedIn, p + "ffn_up_shexp.weight", dtype);
        SDVariable shAct = clampedSquaredRelu(sd, "moe_sh_act_" + tag, shUp, c.reluClamp);
        SDVariable shOut = linear(sd, weights, "moe_sh_dn_" + tag, shAct, p + "ffn_down_shexp.weight", dtype);

        return shOut.add("moe_out_" + tag, routedOut);
    }

    /** Clamped squared-ReLU: {@code relu(clamp * tanh(x / clamp))^2}, computed in FP32. */
    static SDVariable clampedSquaredRelu(SameDiff sd, String name, SDVariable x, float clampScale) {
        SDVariable xF32 = cast(x, DataType.FLOAT);
        SDVariable clamped = xF32;
        if (clampScale > 0.0f) {
            clamped = sd.math().tanh(name + "_tanh", xF32.mul(name + "_inv", 1.0f / clampScale))
                    .mul(name + "_scl", clampScale);
        }
        SDVariable relu = sd.nn().relu(name + "_relu", clamped, 0.0);
        if (x.dataType() == DataType.FLOAT) {
            return relu.mul(name, relu);
        }
        SDVariable sq = relu.mul(name + "_sq", relu);
        return GGMLDTypePolicy.castTo(sq, name, x.dataType());
    }

    // -------------------------------------------------------------------------
    // Optional Bundled NextN / MTP Predictor (llama.cpp build_mtp)
    // -------------------------------------------------------------------------

    private void buildMtpBranch(SameDiff sd, Layout c, Map<String, INDArray> weights, DataType dtype,
                                SDVariable tokEmbedW, SDVariable lmHeadW, String headKey,
                                List<String> outputs) {
        int il = c.numTrunkLayers;
        String p = "blk." + il + ".";
        String np = p + "nextn.";

        SDVariable mtpInputIds = sd.placeHolder("mtp_input_ids", DataType.INT64, -1, -1);
        SDVariable mtpTargetHidden = sd.placeHolder("mtp_target_hidden_states", dtype, -1, -1, c.hiddenSize);
        SDVariable mtpPosOffset = sd.placeHolder("mtp_position_offset", DataType.INT64);
        SDVariable mtpCachePos = sd.placeHolder("mtp_cache_position", DataType.INT64);
        SDVariable mtpCausalMask = sd.placeHolder("mtp_causal_mask", DataType.FLOAT, -1, -1, -1, -1);
        SDVariable mtpKc = sd.placeHolder("mtp_past_key_values.0.key", dtype, -1, -1, c.attnKvHeads, c.headDim);
        SDVariable mtpVc = sd.placeHolder("mtp_past_key_values.0.value", dtype, -1, -1, c.attnKvHeads, c.headDim);
        SDVariable mtpQsaKc = hasIndexer(weights, p)
                ? sd.placeHolder(QSA_K_CACHE_PREFIX + il, dtype, -1, -1, c.idxHeadDim)
                : null;

        SDVariable eRaw = GGMLDTypePolicy.castTo(
                sd.gather("mtp_emb_raw", tokEmbedW, mtpInputIds, 0), "mtp_emb", dtype);
        SDVariable e = rmsNorm(sd, "mtp_enorm", eRaw, weight(sd, weights, np + "enorm.weight"), c.rmsNormEps);
        SDVariable h = rmsNorm(sd, "mtp_hnorm", mtpTargetHidden, weight(sd, weights, np + "hnorm.weight"), c.rmsNormEps);
        SDVariable eh = sd.concat("mtp_eh_cat", -1, e, h);
        SDVariable x = linear(sd, weights, "mtp_eh_proj", eh, np + "eh_proj.weight", dtype);

        SDVariable cur = rmsNorm(sd, "mtp_attn_norm", x, weight(sd, weights, p + "attn_norm.weight"), c.rmsNormEps);
        SDVariable mqaOut = buildSparseMqa(sd, mtpInputIds, cur, il, p, "mtp", c, weights, dtype,
                mtpPosOffset, mtpCachePos, mtpCausalMask, mtpKc, mtpVc, mtpQsaKc,
                "mtp_key_states", "mtp_value_states", QSA_K_CACHE_OUT_PREFIX + il, outputs);
        SDVariable residual = x.add("mtp_post_attn", mqaOut);

        SDVariable ffnIn = rmsNorm(sd, "mtp_ffn_norm", residual,
                weight(sd, weights, p + "ffn_norm.weight"), c.rmsNormEps);
        SDVariable routed = weights.containsKey(p + "ffn_pre_exp_norm.weight")
                ? rmsNorm(sd, "mtp_pre_exp_norm", x, weight(sd, weights, p + "ffn_pre_exp_norm.weight"), c.rmsNormEps)
                : ffnIn;
        SDVariable moeOut = buildLatentMoe(sd, ffnIn, routed, il, p, "mtp", c, weights, dtype);
        SDVariable mtpPost = residual.add("mtp_post_ffn", moeOut);

        String headNormKey = weights.containsKey(np + "shared_head_norm.weight")
                ? np + "shared_head_norm.weight" : "output_norm.weight";
        SDVariable mtpHidden = rmsNorm(sd, "mtp_hidden_states", mtpPost,
                weight(sd, weights, headNormKey), c.rmsNormEps);
        outputs.add("mtp_hidden_states");

        QuantizedLinear.matMulFloatOutput(sd, "mtp_logits", mtpHidden, lmHeadW, weights, headKey, dtype);
        outputs.add("mtp_logits");
    }

    // -------------------------------------------------------------------------
    // Math & Tensor helpers
    // -------------------------------------------------------------------------

    private static SDVariable l2Norm(SameDiff sd, String name, SDVariable x, int dim) {
        // RMSNorm(x, gamma=1/sqrt(D), eps/D) = x / sqrt(sum(x^2) + eps)
        String gammaName = "shared_nemochonk_l2_gamma_" + dim;
        SDVariable gamma = sd.hasVariable(gammaName)
                ? sd.getVariable(gammaName)
                : sd.constant(gammaName, Nd4j.valueArrayOf(new long[]{dim}, (float) (1.0 / Math.sqrt(dim)), DataType.FLOAT));
        return rmsNorm(sd, name, x, gamma, L2_NORM_EPS / dim);
    }

    private static SDVariable rmsNorm(SameDiff sd, String name, SDVariable x, SDVariable gamma, double eps) {
        SDVariable g = gamma == null ? null : cast(gamma, DataType.FLOAT);
        SDVariable normalized = new RmsNorm(sd, x, g, eps).outputVariable();
        return sd.updateVariableNameAndReference(normalized, name);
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
        return sd.updateVariableNameAndReference(
                GGMLDTypePolicy.castTo(norm, name + "_cast", x.dataType()), name);
    }

    private static SDVariable linear(SameDiff sd, Map<String, INDArray> weights, String name,
                                     SDVariable input, String weightKey, DataType dtype) {
        return QuantizedLinear.matMul(sd, name, input, weight(sd, weights, weightKey), weights, weightKey, dtype);
    }

    private static SDVariable linearFloat(SameDiff sd, Map<String, INDArray> weights, String name,
                                          SDVariable input, String weightKey, DataType dtype) {
        return QuantizedLinear.matMulFloatOutput(sd, name, input, weight(sd, weights, weightKey), weights, weightKey, dtype);
    }

    private static SDVariable weight(SameDiff sd, Map<String, INDArray> weights, String key) {
        SDVariable existing = sd.getVariable(key);
        if (existing != null) {
            return existing;
        }
        INDArray arr = weights.get(key);
        if (arr == null) {
            throw new IllegalStateException("Missing NemoChonk weight tensor: " + key);
        }
        return sd.var(key, arr);
    }

    private static SDVariable optionalWeight(SameDiff sd, Map<String, INDArray> weights, String key) {
        return weights.containsKey(key) ? weight(sd, weights, key) : null;
    }

    private static SDVariable cast(SDVariable x, DataType target) {
        return x.dataType() == target ? x : x.castTo(target);
    }

    private static SDVariable shape3d(SameDiff sd, SDVariable ref, int lastDim) {
        SDVariable b = sd.sizeAt(ref, 0);
        SDVariable s = sd.sizeAt(ref, 1);
        return sd.stack(0, b, s, sd.constant((long) lastDim));
    }

    private static SDVariable shape4d(SameDiff sd, SDVariable ref, int d2, int d3) {
        SDVariable b = sd.sizeAt(ref, 0);
        SDVariable s = sd.sizeAt(ref, 1);
        return sd.stack(0, b, s, sd.constant((long) d2), sd.constant((long) d3));
    }

    private static boolean hasIndexer(Map<String, INDArray> weights, String prefix) {
        return weights != null
                && weights.containsKey(prefix + "indexer.attn_k.weight")
                && weights.containsKey(prefix + "indexer.attn_q_b.weight")
                && weights.containsKey(prefix + "indexer.proj.weight");
    }

    private static boolean hasMtpWeights(Map<String, INDArray> weights, int mtpLayerIdx) {
        return weights != null && weights.containsKey("blk." + mtpLayerIdx + ".nextn.eh_proj.weight");
    }

    // -------------------------------------------------------------------------
    // Metadata / Layout resolution
    // -------------------------------------------------------------------------

    static final class Layout {
        final int numLayersAll;
        final int numMtpLayers;
        final int numTrunkLayers;
        final int hiddenSize;
        final int numHeads;
        final int attnKvHeads;
        final int headDim;
        final int vocabSize;
        final int contextLength;
        final double rmsNormEps;
        final double indexerNormEps;
        final int idxHeads;
        final int idxHeadDim;
        final int idxTopK;
        final int ssmConvKernel;
        final int ssmInnerSize;
        final int ssmStateSize;
        final int ssmHeads;
        final int ssmHeadV;
        final int numHouseholder;
        final float ssmDecayMin;
        final int numStreams;
        final int numExperts;
        final int numExpertsUsed;
        final int moeLatentSize;
        final float expertWeightsScale;
        final boolean expertWeightsNorm;
        final boolean routerBiasOnLogits;
        final float reluClamp;
        final int[] kvHeadsPerLayer;
        final boolean[] isRecurrent;
        final int[] denseFfnPerLayer;
        final int[] expFfnPerLayer;
        final int maxDenseFfn;
        final int maxExpFfn;

        private Layout(int numLayersAll, int numMtpLayers, int hiddenSize, int numHeads, int attnKvHeads,
                       int headDim, int vocabSize, int contextLength, double rmsNormEps, double indexerNormEps,
                       int idxHeads, int idxHeadDim, int idxTopK,
                       int ssmConvKernel, int ssmInnerSize, int ssmStateSize, int ssmHeads, int numHouseholder,
                       float ssmDecayMin, int numStreams,
                       int numExperts, int numExpertsUsed, int moeLatentSize,
                       float expertWeightsScale, boolean expertWeightsNorm, boolean routerBiasOnLogits,
                       float reluClamp, int[] kvHeadsPerLayer, int[] denseFfnPerLayer, int[] expFfnPerLayer) {
            this.numLayersAll = numLayersAll;
            this.numMtpLayers = numMtpLayers;
            this.numTrunkLayers = numLayersAll - numMtpLayers;
            this.hiddenSize = hiddenSize;
            this.numHeads = numHeads;
            this.attnKvHeads = attnKvHeads;
            this.headDim = headDim;
            this.vocabSize = vocabSize;
            this.contextLength = contextLength;
            this.rmsNormEps = rmsNormEps;
            this.indexerNormEps = indexerNormEps;
            this.idxHeads = idxHeads;
            this.idxHeadDim = idxHeadDim;
            this.idxTopK = idxTopK;
            this.ssmConvKernel = ssmConvKernel;
            this.ssmInnerSize = ssmInnerSize;
            this.ssmStateSize = ssmStateSize;
            this.ssmHeads = ssmHeads;
            this.ssmHeadV = ssmHeads > 0 ? ssmInnerSize / ssmHeads : 0;
            this.numHouseholder = numHouseholder;
            this.ssmDecayMin = ssmDecayMin;
            this.numStreams = numStreams;
            this.numExperts = numExperts;
            this.numExpertsUsed = numExpertsUsed;
            this.moeLatentSize = moeLatentSize;
            this.expertWeightsScale = expertWeightsScale;
            this.expertWeightsNorm = expertWeightsNorm;
            this.routerBiasOnLogits = routerBiasOnLogits;
            this.reluClamp = reluClamp;
            this.kvHeadsPerLayer = kvHeadsPerLayer;
            this.isRecurrent = new boolean[numLayersAll];
            for (int i = 0; i < numLayersAll; i++) {
                this.isRecurrent[i] = kvHeadsPerLayer[i] == 0;
            }
            this.denseFfnPerLayer = denseFfnPerLayer;
            this.expFfnPerLayer = expFfnPerLayer;
            int maxD = 0;
            int maxE = 0;
            for (int v : denseFfnPerLayer) {
                if (v > maxD) maxD = v;
            }
            for (int v : expFfnPerLayer) {
                if (v > maxE) maxE = v;
            }
            this.maxDenseFfn = maxD;
            this.maxExpFfn = maxE;
        }

        int gdpConvChannels() {
            return ssmHeads * (ssmStateSize + numHouseholder * (ssmStateSize + ssmHeadV));
        }

        List<Integer> kvHeadsPerLayerList() {
            List<Integer> list = new ArrayList<>(numTrunkLayers);
            for (int i = 0; i < numTrunkLayers; i++) {
                list.add(kvHeadsPerLayer[i]);
            }
            return list;
        }

        static Layout fromMetadata(GGMLMetadata metadata, Map<String, INDArray> weights) {
            Map<String, Object> raw = metadata.getRawMetadata() != null
                    ? metadata.getRawMetadata() : new HashMap<>();
            String arch = metadata.getArchitecture() != null ? metadata.getArchitecture() : "nemochonk";

            int numLayersAll = metadata.getNumLayers() > 0
                    ? metadata.getNumLayers() : getInt(raw, arch, "block_count", 0);
            if (numLayersAll <= 0) {
                throw new IllegalArgumentException("NemoChonk requires positive block_count, got " + numLayersAll);
            }
            int numMtp = getInt(raw, arch, "nextn_predict_layers", 0);
            if (numMtp < 0 || numMtp > 1 || numMtp >= numLayersAll) {
                throw new IllegalArgumentException("Invalid NemoChonk nextn_predict_layers=" + numMtp
                        + " for block_count=" + numLayersAll);
            }
            int hiddenSize = metadata.getHiddenSize() > 0
                    ? metadata.getHiddenSize() : getInt(raw, arch, "embedding_length", 0);
            int numHeads = metadata.getNumAttentionHeads() > 0
                    ? metadata.getNumAttentionHeads() : getInt(raw, arch, "attention.head_count", 0);
            int headDim = metadata.getAttentionKeyLength() > 0
                    ? metadata.getAttentionKeyLength()
                    : getInt(raw, arch, "attention.key_length", numHeads > 0 ? hiddenSize / numHeads : 256);
            int vocabSize = metadata.getVocabSize();
            if (vocabSize <= 0 && weights != null && weights.containsKey("token_embd.weight")) {
                vocabSize = (int) weights.get("token_embd.weight").size(0);
            }
            int contextLength = metadata.getContextLength() > 0
                    ? metadata.getContextLength() : getInt(raw, arch, "context_length", 1048576);
            double rmsNormEps = metadata.getLayerNormEpsilon() > 0
                    ? metadata.getLayerNormEpsilon()
                    : getDouble(raw, arch, "attention.layer_norm_rms_epsilon", DEFAULT_RMS_NORM_EPS);
            double indexerNormEps = getDouble(raw, arch, "attention.layer_norm_epsilon", DEFAULT_INDEXER_NORM_EPS);

            int idxHeads = getInt(raw, arch, "attention.indexer.head_count", 4);
            int idxHeadDim = getInt(raw, arch, "attention.indexer.key_length", 128);
            int idxTopK = getInt(raw, arch, "attention.indexer.top_k", 2048);

            int ssmConvKernel = getInt(raw, arch, "ssm.conv_kernel", 4);
            int ssmHeads = metadata.getSsmGroupCount() > 0
                    ? metadata.getSsmGroupCount() : getInt(raw, arch, "ssm.group_count", 24);
            int ssmStateSize = getInt(raw, arch, "ssm.state_size", 128);
            int ssmInnerSize = getInt(raw, arch, "ssm.inner_size", ssmHeads * 64);
            int numHouseholder = getInt(raw, arch, "ssm.householder_count", 3);
            float ssmDecayMin = (float) getDouble(raw, arch, "ssm.decay_min", 0.0);

            int numStreams = getInt(raw, arch, "hyper_connection.count", 3);
            int numExperts = metadata.getExpertCount() > 0
                    ? metadata.getExpertCount() : getInt(raw, arch, "expert_count", 0);
            int numExpertsUsed = metadata.getExpertUsedCount() > 0
                    ? metadata.getExpertUsedCount() : getInt(raw, arch, "expert_used_count", 0);
            int moeLatentSize = getInt(raw, arch, "moe_latent_size",
                    getInt(raw, arch, "expert_latent_length", 0));
            float expertWeightsScale = (float) getDouble(raw, arch, "expert_weights_scale", 1.0);
            boolean expertWeightsNorm = getBoolean(raw, arch, "expert_weights_norm", true);
            String biasSpace = getString(raw, arch, "router_bias_space", "score");
            if (!"score".equalsIgnoreCase(biasSpace) && !"logit".equalsIgnoreCase(biasSpace)) {
                throw new IllegalArgumentException("Unsupported NemoChonk router_bias_space: " + biasSpace);
            }
            boolean routerBiasOnLogits = "logit".equalsIgnoreCase(biasSpace);
            float reluClamp = (float) getDouble(raw, arch, "relu_clamp",
                    getDouble(raw, arch, "squared_relu_tanh_clamp_scale", DEFAULT_RELU_CLAMP));

            int[] kvPerLayer = getIntArrayOrScalar(raw, arch, "attention.head_count_kv",
                    metadata.getKvHeadsPerLayer(), numLayersAll, metadata.getNumKVHeads() > 0 ? metadata.getNumKVHeads() : 1);
            int attnKvHeads = 1;
            for (int v : kvPerLayer) {
                if (v > 0) {
                    attnKvHeads = v;
                    break;
                }
            }
            int[] denseFfnPerLayer = getIntArrayOrScalar(raw, arch, "feed_forward_length",
                    null, numLayersAll, metadata.getIntermediateSize());
            int[] expFfnPerLayer = getIntArrayOrScalar(raw, arch, "expert_feed_forward_length",
                    null, numLayersAll, metadata.getExpertFeedForwardLength());

            // Validate GDP/head dimensions cleanly when recurrent layers exist
            boolean anyRecurrent = false;
            for (int v : kvPerLayer) {
                if (v == 0) {
                    anyRecurrent = true;
                    break;
                }
            }
            if (anyRecurrent && (ssmHeads <= 0 || ssmStateSize <= 0 || ssmInnerSize <= 0
                    || ssmInnerSize % ssmHeads != 0 || numHouseholder <= 0 || ssmConvKernel < 2)) {
                throw new IllegalArgumentException("Invalid NemoChonk GDP configuration: ssmHeads=" + ssmHeads
                        + ", ssmStateSize=" + ssmStateSize + ", ssmInnerSize=" + ssmInnerSize
                        + ", householder=" + numHouseholder + ", convKernel=" + ssmConvKernel);
            }
            if (numStreams <= 0) {
                throw new IllegalArgumentException("Invalid NemoChonk hyper_connection.count: " + numStreams);
            }

            return new Layout(numLayersAll, numMtp, hiddenSize, numHeads, attnKvHeads, headDim,
                    vocabSize, contextLength, rmsNormEps, indexerNormEps,
                    idxHeads, idxHeadDim, idxTopK,
                    ssmConvKernel, ssmInnerSize, ssmStateSize, ssmHeads, numHouseholder,
                    ssmDecayMin, numStreams,
                    numExperts, numExpertsUsed, moeLatentSize,
                    expertWeightsScale, expertWeightsNorm, routerBiasOnLogits,
                    reluClamp, kvPerLayer, denseFfnPerLayer, expFfnPerLayer);
        }

        private static Object getRaw(Map<String, Object> raw, String arch, String suffix) {
            Object v = raw.get(arch + "." + suffix);
            if (v != null) return v;
            v = raw.get("nemochonk." + suffix);
            if (v != null) return v;
            return raw.get(suffix);
        }

        private static int getInt(Map<String, Object> raw, String arch, String suffix, int def) {
            Object v = getRaw(raw, arch, suffix);
            return v instanceof Number ? ((Number) v).intValue() : def;
        }

        private static double getDouble(Map<String, Object> raw, String arch, String suffix, double def) {
            Object v = getRaw(raw, arch, suffix);
            return v instanceof Number ? ((Number) v).doubleValue() : def;
        }

        private static boolean getBoolean(Map<String, Object> raw, String arch, String suffix, boolean def) {
            Object v = getRaw(raw, arch, suffix);
            if (v instanceof Boolean) return (Boolean) v;
            if (v instanceof Number) return ((Number) v).intValue() != 0;
            return def;
        }

        private static String getString(Map<String, Object> raw, String arch, String suffix, String def) {
            Object v = getRaw(raw, arch, suffix);
            return v != null ? v.toString() : def;
        }

        private static int[] getIntArrayOrScalar(Map<String, Object> raw, String arch, String suffix,
                                                 List<Integer> fallbackList, int len, int defaultScalar) {
            Object v = getRaw(raw, arch, suffix);
            int[] out = new int[len];
            if (v instanceof int[]) {
                int[] arr = (int[]) v;
                for (int i = 0; i < len; i++) {
                    out[i] = i < arr.length ? arr[i] : defaultScalar;
                }
                return out;
            }
            if (v instanceof long[]) {
                long[] arr = (long[]) v;
                for (int i = 0; i < len; i++) {
                    out[i] = i < arr.length ? (int) arr[i] : defaultScalar;
                }
                return out;
            }
            if (v instanceof List) {
                List<?> list = (List<?>) v;
                for (int i = 0; i < len; i++) {
                    Object entry = i < list.size() ? list.get(i) : null;
                    out[i] = entry instanceof Number ? ((Number) entry).intValue() : defaultScalar;
                }
                return out;
            }
            if (v instanceof Number) {
                int val = ((Number) v).intValue();
                for (int i = 0; i < len; i++) {
                    out[i] = val;
                }
                return out;
            }
            if (fallbackList != null && !fallbackList.isEmpty()) {
                for (int i = 0; i < len; i++) {
                    out[i] = i < fallbackList.size() ? fallbackList.get(i) : defaultScalar;
                }
                return out;
            }
            for (int i = 0; i < len; i++) {
                out[i] = defaultScalar;
            }
            return out;
        }
    }
}
