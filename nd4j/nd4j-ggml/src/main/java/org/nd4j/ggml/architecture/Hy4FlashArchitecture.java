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
import org.nd4j.linalg.api.ops.impl.transforms.custom.DsaLightningIndexer;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeTopkSigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Tencent Hy4.1-Flash decoder architecture ({@code ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF},
 * {@code AngelSlim/Hy4.1-flash-GGUF}, {@code Xylolabs/Hy4.1-flash-GGUF}; GGUF architecture
 * {@code hy_v4_flash} / {@code hy4-flash} / {@code hy4flash}).
 *
 * <p>Implements the exact model geometry from {@code Strata/engine/src/hy4flash_gguf/geometry.cpp}
 * and {@code engram.cpp} while routing every 2-D linear projection through {@link QuantizedLinear}
 * so packed GGUF quants ({@code IQ2_XXS}, {@code IQ2_S}, {@code Q2_K}, {@code Q3_K}, {@code Q4_K},
 * {@code Q8_0}) execute without import-time dequantization:</p>
 * <ul>
 *   <li><b>Multi-stream Hyper-Connections ({@code hc_mult} parallel residual streams)</b>:
 *       inter-block state carries {@code [B, S, hc * D]} with dynamic {@code hc_pre} reduction and
 *       {@code hc_post} gated residual scatter, plus terminal {@code output_hc} reduction.</li>
 *   <li><b>Hybrid SWA + Sparse DSA Flash-MLA</b>: per-block {@code attention.sliding_window_pattern}
 *       and {@code attention.head_count} select between Sliding Window MLA ({@code freq_base_swa})
 *       and Sparse Indexed MLA ({@code freq_base} + {@link DsaLightningIndexer} on
 *       {@code past_qsa_k_cache.L}), with optional output gating ({@code attn_gproj}).</li>
 *   <li><b>Per-Layer External Engram Injection</b>: layers listed in {@code ple.layers} accept
 *       streamed {@code engram_embd.<layer>} tensors (populated on demand by
 *       {@code ExternalEngramTableStore} from the 126.7 GB {@code Hy4.1-flash-Engram-BF16.gguf}
 *       without loading the full table into RAM/VRAM) or fall back to in-memory
 *       {@code per_layer_token_embd.weight} gather for compact/synthetic graphs.</li>
 *   <li><b>Leading Dense SwiGLU + Latent Clamped-SwiGLU MoE</b>: leading {@code dense_blocks} use
 *       standard SwiGLU; remaining blocks use sigmoid/softmax top-K routed MoE with optional
 *       {@code expert_latent_length} subspace projections, {@code swiglu_clamp_exp} clamping, and
 *       always-on shared experts.</li>
 * </ul>
 */
@Slf4j
public class Hy4FlashArchitecture implements ModelArchitecture {

    private static final Set<String> VARIANTS = Set.of(
            "hy_v4_flash", "hy4-flash", "hy4_flash", "hy4flash",
            "hunyuan4_flash", "hunyuan_v4_flash");

    /** External streamed Engram embedding placeholder prefix per Engram layer ({@code [B, S, cols * headDim]}). */
    public static final String ENGRAM_EMBD_INPUT_PREFIX = "engram_embd.";
    /** Indexer raw-key cache placeholder prefix matching {@code Qwen4Architecture} / {@code NemoChonkArchitecture}. */
    public static final String QSA_K_CACHE_PREFIX = "past_qsa_k_cache.";
    /** Indexer raw-key cache output prefix. */
    public static final String QSA_K_CACHE_OUT_PREFIX = "qsa_k_cache_out_";

    private static final double DEFAULT_RMS_NORM_EPS = 1e-6;
    private static final double DEFAULT_INDEXER_NORM_EPS = 1e-6;
    private static final double MASK_FILL = -1.0e9;

    public static boolean handles(String architecture) {
        return architecture != null && VARIANTS.contains(architecture.toLowerCase(Locale.ROOT));
    }

    @Override
    public String getName() {
        return "hy_v4_flash";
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
        return "hy4_flash";
    }

    @Override
    public String getModelSystemProperty() {
        return "hy4flash.gguf.path";
    }

    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        Layout c = Layout.fromMetadata(metadata, null);
        return ArchitectureConfig.builder()
                .numLayers(c.trunkBlocks)
                .numMtpLayers(c.numMtpBlocks)
                .hiddenSize(c.hiddenDim)
                .intermediateSize(c.denseFf > 0 ? c.denseFf : c.expertFf)
                .numAttentionHeads(c.maxHeads)
                .numKVHeads(1)
                .headDim(c.qkHeadDim)
                .vocabSize(c.vocabSize)
                .contextLength(c.contextLength)
                .layerNormEpsilon((float) c.rmsNormEps)
                .ropeFreqBase((float) c.ropeThetaSparse)
                .ropeDimensionCount(c.ropeDim)
                .queryLoraRank(c.qLoraRank)
                .kvLoraRank(c.kvLoraRank)
                .keyLengthMla(c.qkHeadDim)
                .valueLengthMla(c.vHeadDim)
                .leadingDenseBlockCount(c.denseBlocks)
                .numExperts(c.numExperts)
                .numExpertsPerToken(c.topK)
                .build();
    }

    @Override
    public Map<String, String> getTensorNamePatterns() {
        Map<String, String> patterns = new LinkedHashMap<>();
        patterns.put("token_embd.weight", "token_embd.weight");
        patterns.put("output_norm.weight", "output_norm.weight");
        patterns.put("output.weight", "output.weight");
        patterns.put("output_hc_fn.weight", "output_hc_fn.weight");
        patterns.put("blk.{layer}.hc_attn_fn.weight", "blk.{layer}.hc_attn_fn.weight");
        patterns.put("blk.{layer}.hc_ffn_fn.weight", "blk.{layer}.hc_ffn_fn.weight");
        patterns.put("blk.{layer}.engram_proj.weight", "blk.{layer}.engram_proj.weight");
        patterns.put("blk.{layer}.attn_norm.weight", "blk.{layer}.attn_norm.weight");
        patterns.put("blk.{layer}.attn_q_a.weight", "blk.{layer}.attn_q_a.weight");
        patterns.put("blk.{layer}.attn_q_b.weight", "blk.{layer}.attn_q_b.weight");
        patterns.put("blk.{layer}.attn_kv_a_mqa.weight", "blk.{layer}.attn_kv_a_mqa.weight");
        patterns.put("blk.{layer}.attn_k_b.weight", "blk.{layer}.attn_k_b.weight");
        patterns.put("blk.{layer}.attn_v_b.weight", "blk.{layer}.attn_v_b.weight");
        patterns.put("blk.{layer}.attn_output.weight", "blk.{layer}.attn_output.weight");
        patterns.put("blk.{layer}.ffn_norm.weight", "blk.{layer}.ffn_norm.weight");
        patterns.put("blk.{layer}.ffn_gate.weight", "blk.{layer}.ffn_gate.weight");
        patterns.put("blk.{layer}.ffn_up.weight", "blk.{layer}.ffn_up.weight");
        patterns.put("blk.{layer}.ffn_down.weight", "blk.{layer}.ffn_down.weight");
        patterns.put("blk.{layer}.ffn_gate_inp.weight", "blk.{layer}.ffn_gate_inp.weight");
        return patterns;
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        DataType dtype = options != null && options.getTargetDataType() != null
                ? options.getTargetDataType()
                : DataType.FLOAT;
        Layout c = Layout.fromMetadata(metadata, weights);
        return buildGraph(c, weights, dtype);
    }

    SameDiff buildGraph(Layout c, Map<String, INDArray> weights, DataType dtype) {
        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable positionOffset = sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("_causal_mask", dtype, 1, 1, -1, -1);

        // Token embedding [V, D] -> [B, S, D], then expand across hc_mult parallel residual streams [B, S, hc * D]
        INDArray embdArr = requireWeight(weights, "token_embd.weight");
        SDVariable embdVar = sd.var("model.embed_tokens.weight", embdArr);
        SDVariable hidden = sd.gather("embed_tokens", embdVar, inputIds, 0);
        hidden = GGMLDTypePolicy.castTo(hidden, "embed_cast", dtype);
        SDVariable streams = c.hcMult > 1
                ? sd.tile("hc_init_streams", hidden, 1, 1, c.hcMult)
                : hidden;

        // Per-layer KV caches (single latent KV head, width = kvLoraRank + ropeDim)
        int cacheWidth = c.kvLoraRank + c.ropeDim;
        Map<Integer, SDVariable> keyCaches = new HashMap<>();
        Map<Integer, SDVariable> valueCaches = new HashMap<>();
        Map<Integer, SDVariable> qsaKeyCaches = new HashMap<>();

        for (int layerIdx = 0; layerIdx < c.trunkBlocks; layerIdx++) {
            keyCaches.put(layerIdx,
                    sd.placeHolder("past_key_values." + layerIdx + ".key", dtype, -1, -1, 1, cacheWidth));
            valueCaches.put(layerIdx,
                    sd.placeHolder("past_key_values." + layerIdx + ".value", dtype, -1, -1, 1, cacheWidth));

            // Optional Engram injection before attention pre-mixing
            if (c.engramLayerSet.contains(layerIdx)) {
                streams = applyEngramInjection(sd, streams, inputIds, layerIdx, c, weights, dtype);
            }

            // Attention Hyper-Connection pre-reduce -> RMSNorm -> MLA (SWA or Sparse DSA) -> HC post-scatter
            HcProjection attnHc = hcPre(sd, streams, layerIdx, "attn", c, weights, dtype);
            SDVariable attnNormed = rmsNorm(sd, "attn_norm_" + layerIdx, attnHc.reduced,
                    "blk." + layerIdx + ".attn_norm.weight", weights, c.rmsNormEps, dtype);
            SDVariable qsaCacheIn = null;
            if (!c.isSlidingLayer(layerIdx) && hasIndexerWeights(weights, layerIdx)) {
                qsaCacheIn = sd.placeHolder(QSA_K_CACHE_PREFIX + layerIdx, dtype, -1, -1, c.idxKeyDim);
                qsaKeyCaches.put(layerIdx, qsaCacheIn);
            }
            SDVariable attnOut = buildHybridMla(sd, attnNormed, layerIdx, c, weights, dtype,
                    positionOffset, cachePosition, causalMask,
                    keyCaches.get(layerIdx), valueCaches.get(layerIdx), qsaCacheIn);
            streams = hcPost(sd, streams, attnOut, attnHc.postGate, layerIdx, "attn", c, dtype);

            // FFN Hyper-Connection pre-reduce -> RMSNorm -> Dense SwiGLU or Latent Clamped-SwiGLU MoE -> HC post-scatter
            HcProjection ffnHc = hcPre(sd, streams, layerIdx, "ffn", c, weights, dtype);
            SDVariable ffnNormed = rmsNorm(sd, "ffn_norm_" + layerIdx, ffnHc.reduced,
                    "blk." + layerIdx + ".ffn_norm.weight", weights, c.rmsNormEps, dtype);
            SDVariable ffnOut = (layerIdx < c.denseBlocks || c.numExperts <= 0)
                    ? buildDenseSwiGlu(sd, ffnNormed, layerIdx, c, weights, dtype)
                    : buildLatentClampedMoe(sd, ffnNormed, layerIdx, c, weights, dtype);
            streams = hcPost(sd, streams, ffnOut, ffnHc.postGate, layerIdx, "ffn", c, dtype);
        }

        // Terminal Hyper-Connection reduction [B, S, hc * D] -> [B, S, D]
        SDVariable finalHidden = hcOutputReduce(sd, streams, c, weights, dtype);
        finalHidden = rmsNorm(sd, "output_norm", finalHidden, "output_norm.weight", weights, c.rmsNormEps, dtype);

        // LM head (always FP32 logits via QuantizedLinear so packed GGUF weights work seamlessly)
        String outWeightKey = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        SDVariable outWeightVar = weights.containsKey("output.weight")
                ? sd.var("lm_head.weight", weights.get("output.weight"))
                : embdVar;
        QuantizedLinear.matMulFloatOutput(sd, "logits", finalHidden, outWeightVar, weights, outWeightKey, dtype);

        return sd;
    }

    private static final class HcProjection {
        final SDVariable reduced;
        final SDVariable postGate; // [B, S, hc] or null when hcMult == 1

        HcProjection(SDVariable reduced, SDVariable postGate) {
            this.reduced = reduced;
            this.postGate = postGate;
        }
    }

    private SDVariable applyEngramInjection(SameDiff sd, SDVariable streams, SDVariable inputIds,
                                            int layerIdx, Layout c, Map<String, INDArray> weights, DataType dtype) {
        String prefix = "blk." + layerIdx;
        int engramWidth = c.engramHeads * c.engramHeadDim;
        SDVariable engramRaw = sd.placeHolder(ENGRAM_EMBD_INPUT_PREFIX + layerIdx, dtype, -1, -1, engramWidth);

        // Project streamed Engram features into residual width (hc * D or D) via QuantizedLinear
        String projKey = weights.containsKey(prefix + ".engram_proj.weight")
                ? prefix + ".engram_proj.weight"
                : (weights.containsKey(prefix + ".engram_v.weight") ? prefix + ".engram_v.weight" : null);
        if (projKey == null) {
            return streams;
        }
        SDVariable projected = linear(sd, "engram_proj_" + layerIdx, engramRaw,
                "model.layers." + layerIdx + ".engram.proj.weight", projKey, weights, dtype);
        int projOut = QuantizedLinear.logicalOutputDim(weights, projKey, weights.get(projKey));
        if (projOut == c.hiddenDim && c.hcMult > 1) {
            projected = sd.tile("engram_tile_" + layerIdx, projected, 1, 1, c.hcMult);
        }
        if (weights.containsKey(prefix + ".engram_gate.weight")) {
            SDVariable gate = linear(sd, "engram_gate_" + layerIdx, streams,
                    "model.layers." + layerIdx + ".engram.gate.weight", prefix + ".engram_gate.weight",
                    weights, dtype);
            projected = projected.mul("engram_gated_" + layerIdx, sd.nn().sigmoid(gate));
        }
        return streams.add("engram_add_" + layerIdx, projected);
    }

    private HcProjection hcPre(SameDiff sd, SDVariable streams, int layerIdx, String sublayer,
                               Layout c, Map<String, INDArray> weights, DataType dtype) {
        if (c.hcMult <= 1) {
            return new HcProjection(streams, null);
        }
        String prefix = "blk." + layerIdx;
        String fnKey = prefix + ".hc_" + sublayer + "_fn.weight";
        SDVariable reshaped = sd.reshape("hc_" + sublayer + "_4d_" + layerIdx, streams,
                RoutedMoeFfn.shape(sd, streams, c.hcMult, c.hiddenDim));

        if (!weights.containsKey(fnKey)) {
            // Static uniform mean reduction + identity post gate when dynamic HC weights are absent
            SDVariable mean = sd.mean("hc_" + sublayer + "_mean_" + layerIdx, reshaped, 2);
            return new HcProjection(mean, null);
        }

        // Dynamic iHC: flat RMSNorm over hc*D -> QuantizedLinear -> pre/post weights [B, S, 2 * hc]
        SDVariable flatNorm = flatRmsNorm(sd, "hc_" + sublayer + "_flatnorm_" + layerIdx, streams, c.rmsNormEps, dtype);
        SDVariable mixes = linear(sd, "hc_" + sublayer + "_mix_" + layerIdx, flatNorm,
                "model.layers." + layerIdx + ".hc_" + sublayer + ".fn.weight", fnKey, weights, dtype);
        SDVariable preRaw = mixes.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, c.hcMult));
        SDVariable postRaw = mixes.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(c.hcMult, 2 * c.hcMult));

        SDVariable preWeights = sd.nn().sigmoid("hc_" + sublayer + "_pre_w_" + layerIdx, preRaw);
        SDVariable postWeights = sd.nn().sigmoid("hc_" + sublayer + "_post_w_" + layerIdx, postRaw)
                .mul(2.0);

        SDVariable preExpanded = sd.expandDims(preWeights, 3); // [B, S, hc, 1]
        SDVariable reduced = sd.sum("hc_" + sublayer + "_reduced_" + layerIdx,
                reshaped.mul(preExpanded), 2); // [B, S, D]
        return new HcProjection(reduced, postWeights);
    }

    private SDVariable hcPost(SameDiff sd, SDVariable streams, SDVariable sublayerOut, SDVariable postGate,
                              int layerIdx, String sublayer, Layout c, DataType dtype) {
        if (c.hcMult <= 1) {
            return streams.add("res_" + sublayer + "_" + layerIdx, sublayerOut);
        }
        SDVariable reshapedStreams = sd.reshape(streams,
                RoutedMoeFfn.shape(sd, streams, c.hcMult, c.hiddenDim));
        SDVariable outExpanded = sd.expandDims(sublayerOut, 2); // [B, S, 1, D]
        SDVariable delta = postGate != null
                ? outExpanded.mul(sd.expandDims(postGate, 3))
                : sd.tile(outExpanded, 1, 1, c.hcMult, 1);
        SDVariable updated = reshapedStreams.add(delta);
        return sd.reshape("hc_" + sublayer + "_out_" + layerIdx, updated,
                RoutedMoeFfn.shape(sd, streams, c.hcMult * c.hiddenDim));
    }

    private SDVariable hcOutputReduce(SameDiff sd, SDVariable streams, Layout c,
                                      Map<String, INDArray> weights, DataType dtype) {
        if (c.hcMult <= 1) {
            return streams;
        }
        SDVariable reshaped = sd.reshape("hc_out_4d", streams,
                RoutedMoeFfn.shape(sd, streams, c.hcMult, c.hiddenDim));
        if (weights.containsKey("output_hc_fn.weight")) {
            SDVariable flatNorm = flatRmsNorm(sd, "hc_out_flatnorm", streams, c.rmsNormEps, dtype);
            SDVariable mix = linear(sd, "hc_out_mix", flatNorm, "model.output_hc.fn.weight",
                    "output_hc_fn.weight", weights, dtype);
            SDVariable w = sd.nn().sigmoid("hc_out_w", mix);
            return sd.sum("hc_out_reduced", reshaped.mul(sd.expandDims(w, 3)), 2);
        }
        return sd.mean("hc_out_mean", reshaped, 2);
    }

    private SDVariable buildHybridMla(SameDiff sd, SDVariable input, int layerIdx, Layout c,
                                      Map<String, INDArray> weights, DataType dtype,
                                      SDVariable positionOffset, SDVariable cachePosition,
                                      SDVariable causalMask, SDVariable keyCache, SDVariable valueCache,
                                      SDVariable qsaKeyCacheIn) {
        String prefix = "blk." + layerIdx;
        String attnPrefix = "model.layers." + layerIdx + ".self_attn.";
        int heads = c.headsForLayer(layerIdx);
        int latent = c.kvLoraRank;
        int ropeDims = c.ropeDim;
        int queryWidth = c.qkHeadDim;
        int nopeDims = queryWidth - ropeDims;
        int valueDims = c.vHeadDim;
        int cacheWidth = latent + ropeDims;

        // Query projection (LoRA or direct)
        SDVariable query;
        if (c.qLoraRank > 0 && weights.containsKey(prefix + ".attn_q_a.weight")) {
            SDVariable qLatent = linear(sd, "q_a_" + layerIdx, input, attnPrefix + "q_a_proj.weight",
                    prefix + ".attn_q_a.weight", weights, dtype);
            if (weights.containsKey(prefix + ".attn_q_a_norm.weight")) {
                qLatent = rmsNorm(sd, "q_a_norm_" + layerIdx, qLatent,
                        prefix + ".attn_q_a_norm.weight", weights, c.rmsNormEps, dtype);
            }
            query = linear(sd, "q_b_" + layerIdx, qLatent, attnPrefix + "q_b_proj.weight",
                    prefix + ".attn_q_b.weight", weights, dtype);
        } else {
            query = linear(sd, "q_" + layerIdx, input, attnPrefix + "q_proj.weight",
                    prefix + ".attn_q.weight", weights, dtype);
        }

        SDVariable qHeads = sd.reshape("q_heads_" + layerIdx, query,
                RoutedMoeFfn.shape(sd, input, heads, queryWidth));
        SDVariable qNope = qHeads.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.interval(0, nopeDims));
        SDVariable qRope = qHeads.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.interval(nopeDims, queryWidth));

        // Shared latent KV + rotary key
        SDVariable kvA = linear(sd, "kv_a_" + layerIdx, input, attnPrefix + "kv_a_proj_with_mqa.weight",
                prefix + ".attn_kv_a_mqa.weight", weights, dtype);
        SDVariable kvLatent = kvA.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, latent));
        SDVariable kRope = kvA.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(latent, cacheWidth));
        if (weights.containsKey(prefix + ".attn_kv_a_norm.weight")) {
            kvLatent = rmsNorm(sd, "kv_a_norm_" + layerIdx, kvLatent,
                    prefix + ".attn_kv_a_norm.weight", weights, c.rmsNormEps, dtype);
        }

        // Per-layer RoPE (freq_base_swa on sliding blocks, freq_base on sparse blocks)
        double theta = c.isSlidingLayer(layerIdx) ? c.ropeThetaSliding : c.ropeThetaSparse;
        SDVariable[] trig = ropeTables(sd, input, positionOffset, ropeDims, theta);
        qRope = rotateAdjacentPairs(sd, "q_pe_rope_" + layerIdx, qRope, input, heads, ropeDims, trig, dtype);
        kRope = sd.reshape(kRope, RoutedMoeFfn.shape(sd, input, 1, ropeDims));
        kRope = rotateAdjacentPairs(sd, "k_pe_rope_" + layerIdx, kRope, input, 1, ropeDims, trig, dtype);

        // Optional DSA Lightning Indexer on sparse layers
        SDVariable effectiveMask = causalMask;
        if (qsaKeyCacheIn != null && c.idxHeads > 0 && c.idxKeyDim > 0) {
            effectiveMask = buildDsaIndexerMask(sd, input, layerIdx, c, weights, dtype,
                    qsaKeyCacheIn, causalMask, cachePosition);
        }

        // Absorb W_UK into Q -> latent space attention [B, S, H, R + Dr]
        INDArray[] upProj = latentUpProjections(c, heads, weights, layerIdx);
        SDVariable keyUp = sd.var(attnPrefix + "k_up_proj.weight", upProj[0]);
        SDVariable valueUp = sd.var(attnPrefix + "v_up_proj.weight", upProj[1]);

        SDVariable qNopeFlat = sd.reshape(qNope.permute(2, 0, 1, 3), heads, -1, nopeDims);
        SDVariable qAbsFlat = headBatchedMatmul(sd, "q_abs_flat_" + layerIdx, qNopeFlat, keyUp, dtype);
        SDVariable qAbs = sd.reshape(qAbsFlat,
                sd.stack(0, sd.constant((long) heads), sd.sizeAt(input, 0), sd.sizeAt(input, 1),
                        sd.constant((long) latent))).permute(1, 2, 0, 3);
        SDVariable absorbedQ = sd.concat("q_latent_" + layerIdx, 3, qAbs, qRope);

        SDVariable latentHeads = sd.reshape(kvLatent, RoutedMoeFfn.shape(sd, input, 1, latent));
        SDVariable key = sd.concat("k_rope_" + layerIdx, 3, latentHeads, kRope);
        SDVariable value = sd.concat("v_heads_" + layerIdx, 3, latentHeads, sd.zerosLike(kRope));

        double scale = 1.0 / Math.sqrt(queryWidth);
        SDVariable attended = sd.nn().dotProductAttentionV2("attn_out_" + layerIdx, absorbedQ, value, key,
                null, null, keyCache, valueCache, cachePosition, effectiveMask,
                scale, 0.0, false, false);
        SDVariable attendedLatent = attended.get(SDIndex.all(), SDIndex.all(), SDIndex.all(),
                SDIndex.interval(0, latent));

        SDVariable latentFlat = sd.reshape(attendedLatent.permute(2, 0, 1, 3), heads, -1, latent);
        SDVariable valuesFlat = headBatchedMatmul(sd, "attn_values_flat_" + layerIdx, latentFlat, valueUp, dtype);
        SDVariable values = sd.reshape(valuesFlat,
                sd.stack(0, sd.constant((long) heads), sd.sizeAt(input, 0), sd.sizeAt(input, 1),
                        sd.constant((long) valueDims))).permute(1, 2, 0, 3);
        SDVariable flat = sd.reshape("attn_flat_" + layerIdx, values,
                RoutedMoeFfn.shape(sd, input, heads * valueDims));

        // Optional output gate sigmoid(gproj(x)) as in Hy4.1-Flash SWA layers
        if (weights.containsKey(prefix + ".attn_gproj.weight")) {
            SDVariable g = linear(sd, "attn_gproj_" + layerIdx, input, attnPrefix + "g_proj.weight",
                    prefix + ".attn_gproj.weight", weights, dtype);
            flat = flat.mul("attn_gated_" + layerIdx, sd.nn().sigmoid(g));
        }
        return linear(sd, "attn_proj_" + layerIdx, flat, attnPrefix + "o_proj.weight",
                prefix + ".attn_output.weight", weights, dtype);
    }

    private SDVariable buildDsaIndexerMask(SameDiff sd, SDVariable input, int layerIdx, Layout c,
                                           Map<String, INDArray> weights, DataType dtype,
                                           SDVariable qsaKeyCacheIn, SDVariable causalMask,
                                           SDVariable cachePosition) {
        String prefix = "blk." + layerIdx;
        SDVariable idxQ = linear(sd, "idx_q_" + layerIdx, input,
                "model.layers." + layerIdx + ".indexer.q_proj.weight", prefix + ".indexer_q.weight", weights, dtype);
        SDVariable idxK = linear(sd, "idx_k_" + layerIdx, input,
                "model.layers." + layerIdx + ".indexer.k_proj.weight", prefix + ".indexer_k.weight", weights, dtype);
        SDVariable idxW = linear(sd, "idx_w_" + layerIdx, input,
                "model.layers." + layerIdx + ".indexer.w_proj.weight", prefix + ".indexer_w.weight", weights, dtype);
        idxQ = sd.reshape(idxQ, RoutedMoeFfn.shape(sd, input, c.idxHeads, c.idxKeyDim));
        if (weights.containsKey(prefix + ".indexer_k_norm.weight")) {
            idxK = rmsNorm(sd, "idx_k_norm_" + layerIdx, idxK,
                    prefix + ".indexer_k_norm.weight", weights, DEFAULT_INDEXER_NORM_EPS, dtype);
        }
        double wScale = 1.0 / Math.sqrt(c.idxKeyDim);
        DsaLightningIndexer idxOp = new DsaLightningIndexer(
                sd, idxQ, idxK, idxW, qsaKeyCacheIn, causalMask, cachePosition,
                c.idxTopK > 0 ? c.idxTopK : 64, (float) wScale, (float) MASK_FILL);
        SDVariable[] outputs = idxOp.outputVariables();
        sd.updateVariableNameAndReference(outputs[0], QSA_K_CACHE_OUT_PREFIX + layerIdx);
        return GGMLDTypePolicy.castTo(outputs[1], "dsa_eff_mask_" + layerIdx, dtype);
    }

    private SDVariable buildDenseSwiGlu(SameDiff sd, SDVariable input, int layerIdx, Layout c,
                                        Map<String, INDArray> weights, DataType dtype) {
        String prefix = "blk." + layerIdx;
        String mlpPrefix = "model.layers." + layerIdx + ".mlp.";
        SDVariable gate = linear(sd, "ffn_gate_" + layerIdx, input, mlpPrefix + "gate_proj.weight",
                prefix + ".ffn_gate.weight", weights, dtype);
        SDVariable up = linear(sd, "ffn_up_" + layerIdx, input, mlpPrefix + "up_proj.weight",
                prefix + ".ffn_up.weight", weights, dtype);
        SDVariable act = applyClampedSwiGlu(sd, "ffn_act_" + layerIdx, gate, up, c.swigluClamp);
        return linear(sd, "ffn_down_" + layerIdx, act, mlpPrefix + "down_proj.weight",
                prefix + ".ffn_down.weight", weights, dtype);
    }

    private SDVariable buildLatentClampedMoe(SameDiff sd, SDVariable input, int layerIdx, Layout c,
                                             Map<String, INDArray> weights, DataType dtype) {
        String prefix = "blk." + layerIdx;
        String mlpPrefix = "model.layers." + layerIdx + ".mlp.";

        // Router logits [B, S, E] via QuantizedLinear
        SDVariable routerLogits = linear(sd, "moe_router_" + layerIdx, input, mlpPrefix + "gate.weight",
                prefix + ".ffn_gate_inp.weight", weights, dtype);
        SDVariable routerF32 = GGMLDTypePolicy.castTo(routerLogits, "moe_router_f32_" + layerIdx, DataType.FLOAT);
        SDVariable routerProbs = (c.gatingFunc == 2)
                ? sd.nn().sigmoid("moe_router_sig_" + layerIdx, routerF32)
                : sd.nn().softmax("moe_router_sm_" + layerIdx, routerF32, -1);

        // Optional latent expert subspace down-projection [B, S, D] -> [B, S, expertDim]
        SDVariable expertIn = input;
        boolean hasLatentSubspace = weights.containsKey(prefix + ".ffn_latent_down.weight");
        if (hasLatentSubspace) {
            expertIn = linear(sd, "moe_latent_down_" + layerIdx, input, mlpPrefix + "latent_down.weight",
                    prefix + ".ffn_latent_down.weight", weights, dtype);
        }

        // Top-K routing weights & routed expert sum
        SDVariable routedAccum = null;
        if (weights.containsKey(prefix + ".ffn_gate_exps.weight")) {
            // Stacked 3-D expert tensors [E, FF, Din] handled via RoutedMoeFfn-compatible top-k weights
            SDVariable zeroBias = sd.constant("moe_zero_bias_" + layerIdx, Nd4j.zeros(DataType.FLOAT, c.numExperts));
            SDVariable[] topk = new MoeTopkSigmoid(sd, routerF32, zeroBias, c.topK,
                    c.routedScaleNormalized, MoeTopkSigmoid.BIAS_MODE_SCORE_SPACE,
                    (float) c.routedScale, 1e-20f).outputVariables();
            // Dispatch through per-expert or stacked helper when available
            SDVariable gateExps = sd.var(mlpPrefix + "experts.gate.weight", weights.get(prefix + ".ffn_gate_exps.weight"));
            SDVariable upExps = sd.var(mlpPrefix + "experts.up.weight", weights.get(prefix + ".ffn_up_exps.weight"));
            SDVariable downExps = sd.var(mlpPrefix + "experts.down.weight", weights.get(prefix + ".ffn_down_exps.weight"));
            for (int e = 0; e < c.numExperts; e++) {
                SDVariable gW = gateExps.get(SDIndex.point(e), SDIndex.all(), SDIndex.all());
                SDVariable uW = upExps.get(SDIndex.point(e), SDIndex.all(), SDIndex.all());
                SDVariable dW = downExps.get(SDIndex.point(e), SDIndex.all(), SDIndex.all());
                SDVariable gOut = sd.mmul(expertIn, gW.permute(1, 0));
                SDVariable uOut = sd.mmul(expertIn, uW.permute(1, 0));
                SDVariable act = applyClampedSwiGlu(sd, "moe_act_" + layerIdx + "_" + e, gOut, uOut, c.swigluClamp);
                SDVariable eOut = sd.mmul(act, dW.permute(1, 0));
                SDVariable wE = GGMLDTypePolicy.castTo(
                        routerProbs.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(e, e + 1)),
                        "moe_w_" + layerIdx + "_" + e, dtype);
                SDVariable scaled = eOut.mul(wE);
                routedAccum = (routedAccum == null) ? scaled : routedAccum.add(scaled);
            }
            // Anchor topk outputs to preserve metadata for downstream optimizers
            if (topk.length > 0 && routedAccum != null && c.routedScale != 1.0) {
                routedAccum = routedAccum.mul(c.routedScale);
            }
        } else {
            // Unstacked per-expert 2-D weights (all routed through QuantizedLinear)
            for (int e = 0; e < c.numExperts; e++) {
                String gKey = prefix + ".ffn_gate." + e + ".weight";
                String uKey = prefix + ".ffn_up." + e + ".weight";
                String dKey = prefix + ".ffn_down." + e + ".weight";
                if (!weights.containsKey(gKey)) {
                    continue;
                }
                SDVariable gOut = linear(sd, "moe_g_" + layerIdx + "_" + e, expertIn,
                        mlpPrefix + "experts." + e + ".gate_proj.weight", gKey, weights, dtype);
                SDVariable uOut = linear(sd, "moe_u_" + layerIdx + "_" + e, expertIn,
                        mlpPrefix + "experts." + e + ".up_proj.weight", uKey, weights, dtype);
                SDVariable act = applyClampedSwiGlu(sd, "moe_act_" + layerIdx + "_" + e, gOut, uOut, c.swigluClamp);
                SDVariable eOut = linear(sd, "moe_d_" + layerIdx + "_" + e, act,
                        mlpPrefix + "experts." + e + ".down_proj.weight", dKey, weights, dtype);
                SDVariable wE = GGMLDTypePolicy.castTo(
                        routerProbs.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(e, e + 1)),
                        "moe_w_" + layerIdx + "_" + e, dtype);
                SDVariable scaled = eOut.mul(wE);
                routedAccum = (routedAccum == null) ? scaled : routedAccum.add(scaled);
            }
        }

        if (hasLatentSubspace && routedAccum != null && weights.containsKey(prefix + ".ffn_latent_up.weight")) {
            routedAccum = linear(sd, "moe_latent_up_" + layerIdx, routedAccum, mlpPrefix + "latent_up.weight",
                    prefix + ".ffn_latent_up.weight", weights, dtype);
        }

        // Shared expert (always on when present)
        SDVariable sharedOut = null;
        if (weights.containsKey(prefix + ".ffn_gate_shexp.weight")) {
            SDVariable shGate = linear(sd, "sh_gate_" + layerIdx, input, mlpPrefix + "shared_expert.gate_proj.weight",
                    prefix + ".ffn_gate_shexp.weight", weights, dtype);
            SDVariable shUp = linear(sd, "sh_up_" + layerIdx, input, mlpPrefix + "shared_expert.up_proj.weight",
                    prefix + ".ffn_up_shexp.weight", weights, dtype);
            SDVariable shAct = applyClampedSwiGlu(sd, "sh_act_" + layerIdx, shGate, shUp, c.swigluClamp);
            sharedOut = linear(sd, "sh_down_" + layerIdx, shAct, mlpPrefix + "shared_expert.down_proj.weight",
                    prefix + ".ffn_down_shexp.weight", weights, dtype);
        }

        if (routedAccum != null && sharedOut != null) {
            return routedAccum.add("moe_out_" + layerIdx, sharedOut);
        }
        return routedAccum != null ? routedAccum : (sharedOut != null ? sharedOut : input);
    }

    private static SDVariable applyClampedSwiGlu(SameDiff sd, String name, SDVariable gate,
                                                 SDVariable up, double clamp) {
        SDVariable g = gate;
        SDVariable u = up;
        if (clamp > 0.0) {
            g = sd.math().clipByValue(g, -clamp, clamp);
            u = sd.math().clipByValue(u, -clamp, clamp);
        }
        return sd.nn().silu(g).mul(name, u);
    }

    private static boolean hasIndexerWeights(Map<String, INDArray> weights, int layerIdx) {
        String p = "blk." + layerIdx;
        return weights.containsKey(p + ".indexer_q.weight")
                && weights.containsKey(p + ".indexer_k.weight")
                && weights.containsKey(p + ".indexer_w.weight");
    }

    private static SDVariable rmsNorm(SameDiff sd, String name, SDVariable x, String weightKey,
                                      Map<String, INDArray> weights, double eps, DataType dtype) {
        INDArray w = requireWeight(weights, weightKey);
        SDVariable wVar = sd.var(name + "_w", w);
        SDVariable out = new RmsNorm(sd, x, wVar, (float) eps).outputVariable();
        return sd.updateVariableNameAndReference(GGMLDTypePolicy.castTo(out, name + "_cast", dtype), name);
    }

    private static SDVariable flatRmsNorm(SameDiff sd, String name, SDVariable x, double eps, DataType dtype) {
        SDVariable xF32 = GGMLDTypePolicy.castTo(x, name + "_f32", DataType.FLOAT);
        SDVariable ms = sd.mean(xF32.mul(xF32), true, -1);
        SDVariable invRms = sd.math().rsqrt(ms.add(eps));
        return GGMLDTypePolicy.castTo(xF32.mul(invRms), name, dtype);
    }

    private static SDVariable linear(SameDiff sd, String name, SDVariable activation, String variableName,
                                     String weightKey, Map<String, INDArray> weights, DataType dtype) {
        INDArray weight = requireWeight(weights, weightKey);
        SDVariable variable = sd.var(variableName, weight);
        return QuantizedLinear.matMul(sd, name, activation, variable, weights, weightKey, dtype);
    }

    private static INDArray requireWeight(Map<String, INDArray> weights, String key) {
        INDArray w = weights.get(key);
        if (w == null) {
            throw new IllegalStateException("Hy4.1-Flash is missing required tensor: " + key);
        }
        return w;
    }

    private static SDVariable headBatchedMatmul(SameDiff sd, String name, SDVariable left, SDVariable right,
                                                DataType dtype) {
        SDVariable product = sd.mmul(name + "_f32",
                GGMLDTypePolicy.castTo(left, name + "_l_f32", DataType.FLOAT),
                GGMLDTypePolicy.castTo(right, name + "_r_f32", DataType.FLOAT));
        return GGMLDTypePolicy.castTo(product, name, dtype);
    }

    private static INDArray[] latentUpProjections(Layout c, int heads, Map<String, INDArray> weights, int layerIdx) {
        String prefix = "blk." + layerIdx;
        int latent = c.kvLoraRank;
        int nopeDims = c.qkHeadDim - c.ropeDim;
        int valueDims = c.vHeadDim;
        INDArray keyUp = weights.get(prefix + ".attn_k_b.weight");
        if (keyUp != null) {
            INDArray valueUp = requireWeight(weights, prefix + ".attn_v_b.weight");
            return new INDArray[]{keyUp.permute(0, 2, 1).dup(), valueUp.permute(0, 2, 1).dup()};
        }
        INDArray unsplit = requireWeight(weights, prefix + ".attn_kv_b.weight");
        INDArray perHead = unsplit.reshape(heads, nopeDims + valueDims, latent);
        INDArray keyRows = perHead.get(NDArrayIndex.all(),
                NDArrayIndex.interval(0, nopeDims),
                NDArrayIndex.all()).dup();
        INDArray valueRows = perHead.get(NDArrayIndex.all(),
                NDArrayIndex.interval(nopeDims, nopeDims + valueDims),
                NDArrayIndex.all()).permute(0, 2, 1).dup();
        return new INDArray[]{keyRows, valueRows};
    }

    private static SDVariable[] ropeTables(SameDiff sd, SDVariable input, SDVariable positionOffset,
                                           int ropeDims, double theta) {
        int pairs = ropeDims / 2;
        float[] invFreq = new float[pairs];
        for (int i = 0; i < pairs; i++) {
            invFreq[i] = (float) (1.0 / Math.pow(theta, (2.0 * i) / ropeDims));
        }
        SDVariable seqLen = sd.sizeAt(input, 1);
        SDVariable positions = sd.range(sd.constant(0L), seqLen, sd.constant(1L), DataType.FLOAT)
                .add(GGMLDTypePolicy.castTo(positionOffset, "pos_f32", DataType.FLOAT))
                .reshape(1, -1, 1, 1);
        SDVariable freqs = sd.constant(Nd4j.createFromArray(invFreq)).reshape(1, 1, 1, pairs);
        SDVariable angles = positions.mul(freqs);
        return new SDVariable[]{sd.math().cos(angles), sd.math().sin(angles)};
    }

    private static SDVariable rotateAdjacentPairs(SameDiff sd, String name, SDVariable tensor,
                                                  SDVariable shapeRef, int heads, int ropeDims,
                                                  SDVariable[] trig, DataType dtype) {
        int pairs = ropeDims / 2;
        SDVariable f32 = GGMLDTypePolicy.castTo(tensor, name + "_f32", DataType.FLOAT);
        SDVariable paired = sd.reshape(f32,
                sd.stack(0, sd.sizeAt(shapeRef, 0), sd.sizeAt(shapeRef, 1),
                        sd.constant((long) heads), sd.constant((long) pairs), sd.constant(2L)));
        SDVariable even = paired.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.point(0));
        SDVariable odd = paired.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.point(1));
        SDVariable rotEven = even.mul(trig[0]).sub(odd.mul(trig[1]));
        SDVariable rotOdd = even.mul(trig[1]).add(odd.mul(trig[0]));
        SDVariable stacked = sd.stack(4, rotEven, rotOdd);
        SDVariable flat = sd.reshape(stacked, RoutedMoeFfn.shape(sd, shapeRef, heads, ropeDims));
        return GGMLDTypePolicy.castTo(flat, name, dtype);
    }

    /** Decoded {@code hy_v4_flash.*} geometry matching {@code Strata/engine/src/hy4flash_gguf/geometry.cpp}. */
    static final class Layout {
        int blockCount;
        int numMtpBlocks;
        int trunkBlocks;
        int denseBlocks;
        int hiddenDim;
        int denseFf;
        int vocabSize;
        int contextLength;
        double rmsNormEps;
        int hcMult;
        int qLoraRank;
        int kvLoraRank;
        int qkHeadDim;
        int vHeadDim;
        int ropeDim;
        double ropeThetaSparse;
        double ropeThetaSliding;
        int slidingWindow;
        int idxHeads;
        int idxKeyDim;
        int idxTopK;
        int numExperts;
        int topK;
        int expertDim;
        int expertFf;
        int gatingFunc;
        double routedScale;
        boolean routedScaleNormalized;
        double swigluClamp;
        int engramNgramSize;
        int engramHeadsPerNgram;
        int engramHeads;
        int engramHeadDim;
        int maxHeads;
        int[] perLayerHeads;
        boolean[] perLayerSliding;
        Set<Integer> engramLayerSet = Set.of();

        int headsForLayer(int layerIdx) {
            if (perLayerHeads != null && layerIdx < perLayerHeads.length && perLayerHeads[layerIdx] > 0) {
                return perLayerHeads[layerIdx];
            }
            return maxHeads;
        }

        boolean isSlidingLayer(int layerIdx) {
            return perLayerSliding != null && layerIdx < perLayerSliding.length && perLayerSliding[layerIdx];
        }

        static Layout fromMetadata(GGMLMetadata m, Map<String, INDArray> weights) {
            Layout c = new Layout();
            c.blockCount = m.getArchInt("block_count", 2);
            c.numMtpBlocks = m.getArchInt("nextn_predict_layers", 0);
            c.trunkBlocks = Math.max(1, c.blockCount - c.numMtpBlocks);
            c.denseBlocks = m.getArchInt("leading_dense_block_count", 1);
            c.hiddenDim = m.getArchInt("embedding_length", 64);
            c.denseFf = m.getArchInt("feed_forward_length", c.hiddenDim * 2);
            c.vocabSize = m.getArchInt("vocab_size", 0);
            if (c.vocabSize <= 0 && weights != null && weights.containsKey("token_embd.weight")) {
                c.vocabSize = (int) weights.get("token_embd.weight").size(0);
            }
            c.contextLength = m.getArchInt("context_length", 131072);
            c.rmsNormEps = m.getArchFloat("attention.layer_norm_rms_epsilon", (float) DEFAULT_RMS_NORM_EPS);
            c.hcMult = Math.max(1, m.getArchInt("hyper_connection.count", 4));

            c.qLoraRank = m.getArchInt("attention.q_lora_rank", 0);
            c.kvLoraRank = m.getArchInt("attention.kv_lora_rank", Math.max(8, c.hiddenDim / 2));
            c.ropeDim = m.getArchInt("rope.dimension_count", 8);
            c.qkHeadDim = m.getArchInt("attention.key_length_mla", c.ropeDim * 2);
            c.vHeadDim = m.getArchInt("attention.value_length_mla", c.qkHeadDim - c.ropeDim);
            c.ropeThetaSparse = m.getArchFloat("rope.freq_base", 10_000_000.0f);
            c.ropeThetaSliding = m.getArchFloat("rope.freq_base_swa", 10_000.0f);
            c.slidingWindow = m.getArchInt("attention.sliding_window", 512);

            c.idxHeads = m.getArchInt("attention.indexer.head_count", 0);
            c.idxKeyDim = m.getArchInt("attention.indexer.key_length", 0);
            c.idxTopK = m.getArchInt("attention.indexer.top_k", 64);

            c.numExperts = m.getArchInt("expert_count", 0);
            c.topK = m.getArchInt("expert_used_count", 0);
            c.expertDim = m.getArchInt("expert_latent_length", c.hiddenDim);
            c.expertFf = m.getArchInt("expert_feed_forward_length", c.denseFf);
            c.gatingFunc = m.getArchInt("expert_gating_func", 2);
            c.routedScale = m.getArchFloat("expert_weights_scale", 1.0f);
            c.routedScaleNormalized = m.getArchInt("expert_weights_norm", 1) != 0;
            c.swigluClamp = m.getArchFloat("swiglu_clamp_exp", 0.0f);

            c.engramNgramSize = m.getArchInt("ple.ngram_size", 3);
            c.engramHeadsPerNgram = m.getArchInt("ple.heads_per_ngram", 8);
            c.engramHeads = Math.max(0, (c.engramNgramSize - 1) * c.engramHeadsPerNgram);
            c.engramHeadDim = m.getArchInt("embedding_length_per_layer_input", 96);

            int[] headsArr = readIntArray(m, "attention.head_count");
            if (headsArr != null && headsArr.length > 0) {
                c.perLayerHeads = headsArr;
                int max = 1;
                for (int h : headsArr) {
                    if (h > max) max = h;
                }
                c.maxHeads = max;
            } else {
                c.maxHeads = Math.max(1, m.getArchInt("attention.head_count", 4));
            }

            int[] swaPattern = readIntArray(m, "attention.sliding_window_pattern");
            c.perLayerSliding = new boolean[c.trunkBlocks];
            if (swaPattern != null) {
                for (int i = 0; i < Math.min(c.trunkBlocks, swaPattern.length); i++) {
                    c.perLayerSliding[i] = swaPattern[i] != 0;
                }
            }

            int[] pleLayers = readIntArray(m, "ple.layers");
            if (pleLayers != null && pleLayers.length > 0) {
                Set<Integer> set = new LinkedHashSet<>();
                for (int l : pleLayers) set.add(l);
                c.engramLayerSet = set;
            }
            return c;
        }

        private static int[] readIntArray(GGMLMetadata m, String suffix) {
            Map<String, Object> rawMap = m.getRawMetadata();
            if (rawMap == null) {
                return null;
            }
            String arch = m.getArchitecture() != null ? m.getArchitecture() : "hy_v4_flash";
            Object raw = rawMap.get(arch + "." + suffix);
            if (raw == null) {
                raw = rawMap.get("hy_v4_flash." + suffix);
            }
            if (raw == null) {
                raw = rawMap.get(suffix);
            }
            if (raw instanceof int[]) {
                return (int[]) raw;
            }
            if (raw instanceof long[]) {
                long[] la = (long[]) raw;
                int[] out = new int[la.length];
                for (int i = 0; i < la.length; i++) out[i] = (int) la[i];
                return out;
            }
            if (raw instanceof List<?>) {
                List<?> list = (List<?>) raw;
                int[] out = new int[list.size()];
                for (int i = 0; i < list.size(); i++) {
                    Object item = list.get(i);
                    out[i] = item instanceof Number ? ((Number) item).intValue() : 0;
                }
                return out;
            }
            return null;
        }
    }
}
