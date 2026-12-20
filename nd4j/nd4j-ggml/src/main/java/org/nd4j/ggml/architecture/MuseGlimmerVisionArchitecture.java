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
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Meta Muse Glimmer (1.0 / 1.5) vision encoder + multimodal adapter/projection architecture
 * ({@code clip.projector_type = "muse_glimmer"} or {@code "muse_glimmer_1_5"} in GGUF {@code mmproj},
 * and {@code model.vision_tower.*} / {@code model.vision_adapter.*} / {@code model.vision_projection.*}
 * in HuggingFace SafeTensors).
 *
 * <p>Graph structure matched against HuggingFace {@code modeling_muse_glimmer.py} and llama.cpp
 * {@code tools/mtmd/models/muse-glimmer.cpp}:</p>
 * <ol>
 *   <li><b>Patch embedding</b>: linear projection over flattened {@code [num_patches, pt * 3 * ps * ps]}
 *       patches (supporting both unified 2-D HuggingFace {@code patch_embedding.weight} and split 4-D
 *       GGUF {@code v.patch_embd.weight} + {@code v.patch_embd.weight.1}).</li>
 *   <li><b>Bilinear 2-D learned position embedding</b>: 4-tap gather + weighted sum from
 *       {@code v.position_embd.weight} ({@code [pos_h * pos_w, hidden]}) using dynamic
 *       {@code pos_indices} ({@code [num_patches, 4]}) and {@code pos_weights} ({@code [num_patches, 4]}).</li>
 *   <li><b>Pre-LayerNorm + window grouping permutation</b>: {@code v.pre_ln} ({@code eps = 1e-5})
 *       followed by {@code gather(..., window_index, 0)}.</li>
 *   <li><b>ViT encoder blocks ({@code v.blk.{l}.*})</b>: LayerNorm -> QKV linear + bias ->
 *       1-indexed 2-D axial RoPE (supporting both HF split-half {@code ropeType = 0} and GGUF
 *       interleaved-pair {@code ropeType = 1}) -> Flash/SDPA attention (unmasked on full-attention
 *       layers {@code (l + 1) % 4 == 0 || l == numLayers - 1}, block-diagonal {@code window_mask} on
 *       window-attention layers) -> output projection + bias + residual -> LayerNorm -> exact erf
 *       GELU MLP ({@code ffn_up} -> {@code 0.5 * x * (1 + erf(x / sqrt(2)))} -> {@code ffn_down}) +
 *       residual.</li>
 *   <li><b>Window un-permutation + Post-LayerNorm + channel-outer pixel shuffle</b>:
 *       {@code gather(..., reverse_window_index, 0)} -> {@code v.post_ln} ->
 *       {@code gather(..., pixel_shuffle_index, 0)} -> reshape {@code [n_out, merge^2, C]} ->
 *       permute {@code (0, 2, 1)} -> reshape {@code [n_out, C * merge^2]}.</li>
 *   <li><b>3-layer adapter + projection + weightless {@code perception_emb_norm}</b>:
 *       {@code mm.0} -> exact erf GELU -> {@code mm.1} -> exact erf GELU -> {@code mm.2} ->
 *       weightless RMSNorm ({@code eps = 1e-5}) -> {@code image_embeds} ({@code [1, n_out, llm_hidden]}).</li>
 * </ol>
 *
 * <p>Every 2-D linear projection routes through {@link QuantizedLinear} so dense BF16/FP16/FP32,
 * GGUF runtime-quantized {@code mmproj} (Q4_K/Q8_0/Q4_1), ModelOpt NVFP4/FP8, and INT4-affine/INT8-symmetric
 * SafeTensors vision checkpoints all execute through the same graph builder.</p>
 */
public final class MuseGlimmerVisionArchitecture implements ModelArchitecture {

    public static final String RAW_KEY_PROJECTOR_TYPE = "clip.projector_type";
    public static final String RAW_KEY_HAS_VISION_ENCODER = "clip.has_vision_encoder";
    public static final String RAW_KEY_VISION_EMBEDDING_LENGTH = "clip.vision.embedding_length";
    public static final String RAW_KEY_VISION_BLOCK_COUNT = "clip.vision.block_count";
    public static final String RAW_KEY_VISION_FFN_LENGTH = "clip.vision.feed_forward_length";
    public static final String RAW_KEY_VISION_HEAD_COUNT = "clip.vision.attention.head_count";
    public static final String RAW_KEY_VISION_LN_EPS = "clip.vision.attention.layer_norm_epsilon";
    public static final String RAW_KEY_VISION_PATCH_SIZE = "clip.vision.patch_size";
    public static final String RAW_KEY_VISION_SPATIAL_MERGE_SIZE = "clip.vision.spatial_merge_size";
    public static final String RAW_KEY_VISION_ROPE_FREQ_BASE = "clip.vision.rope.freq_base";

    public static final String RAW_KEY_PATCH_TEMPORAL = "muse-glimmer.vision.patch_temporal";
    public static final String RAW_KEY_POS_EMB_HEIGHT = "muse-glimmer.vision.pos_emb_height";
    public static final String RAW_KEY_POS_EMB_WIDTH = "muse-glimmer.vision.pos_emb_width";
    public static final String RAW_KEY_ROPE_TYPE = "muse-glimmer.vision.rope.type";
    public static final String RAW_KEY_LAYER_TYPES = "muse-glimmer.vision.layer_types";
    public static final String RAW_KEY_USE_IJ_POS_ENCODING = "muse-glimmer.vision.use_ij_pos_encoding";
    public static final String RAW_KEY_APPLY_PERCEPTION_NORM = "muse-glimmer.vision.apply_perception_norm";
    public static final String RAW_KEY_PERCEPTION_NORM_EPS = "muse-glimmer.vision.perception_norm_eps";

    public static final String PROJECTOR_TYPE_V1 = "muse_glimmer";
    public static final String PROJECTOR_TYPE_V1_5 = "muse_glimmer_1_5";

    /** Standard input/output placeholder names discovered by {@code VisionEncoderIOConfig} and {@code MuseGlimmerVisionEncoder}. */
    public static final String INPUT_PIXEL_VALUES = "pixel_values";
    public static final String INPUT_POS_INDICES = "pos_indices";
    public static final String INPUT_POS_WEIGHTS = "pos_weights";
    public static final String INPUT_WINDOW_INDEX = "window_index";
    public static final String INPUT_REVERSE_WINDOW_INDEX = "reverse_window_index";
    public static final String INPUT_POS_W = "pos_w";
    public static final String INPUT_POS_H = "pos_h";
    public static final String INPUT_WINDOW_MASK = "window_mask";
    public static final String INPUT_PIXEL_SHUFFLE_INDEX = "pixel_shuffle_index";
    public static final String OUTPUT_IMAGE_EMBEDS = "image_embeds";

    private static final int DEFAULT_HIDDEN = 1536;
    private static final int DEFAULT_INTERMEDIATE = 8960;
    private static final int DEFAULT_LAYERS = 50;
    private static final int DEFAULT_HEADS = 16;
    private static final int DEFAULT_PATCH_SIZE = 14;
    private static final int DEFAULT_PATCH_TEMPORAL = 2;
    private static final int DEFAULT_MERGE_SIZE = 2;
    private static final int DEFAULT_POS_EMB_HEIGHT = 32;
    private static final int DEFAULT_POS_EMB_WIDTH = 32;
    private static final double DEFAULT_LN_EPS = 1e-5;
    private static final double DEFAULT_ROPE_THETA = 10_000.0;
    private static final double DEFAULT_PERCEPTION_NORM_EPS = 1e-5;
    private static final float INV_SQRT_2 = (float) (1.0 / Math.sqrt(2.0));

    private static final Set<String> SUPPORTED_VARIANTS = Set.of(
            "muse-glimmer-vision",
            "muse_glimmer_vision",
            "muse-glimmer-1.5-vision",
            "muse_glimmer_1_5_vision",
            "museglimmer-vision"
    );

    @Override
    public String getName() {
        return "muse-glimmer-vision";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return SUPPORTED_VARIANTS;
    }

    @Override
    public boolean canHandle(GGMLMetadata metadata) {
        if (metadata == null) {
            return false;
        }
        String arch = metadata.getArchitecture();
        if (arch != null && SUPPORTED_VARIANTS.contains(arch.toLowerCase(Locale.ROOT))) {
            return true;
        }
        if (arch != null && "clip".equalsIgnoreCase(arch)) {
            return isMuseGlimmerProjectorType(metadata);
        }
        return false;
    }

    /**
     * Returns {@code true} when {@code metadata} declares a Muse Glimmer CLIP/mmproj projector type
     * ({@code muse_glimmer} or {@code muse_glimmer_1_5}).
     */
    public static boolean isMuseGlimmerProjectorType(GGMLMetadata metadata) {
        if (metadata == null || metadata.getRawMetadata() == null) {
            return false;
        }
        Object proj = metadata.getRawMetadata().get(RAW_KEY_PROJECTOR_TYPE);
        if (proj == null) {
            return false;
        }
        String norm = proj.toString().trim().toLowerCase(Locale.ROOT).replace('-', '_');
        return PROJECTOR_TYPE_V1.equals(norm) || PROJECTOR_TYPE_V1_5.equals(norm);
    }

    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        VisionLayout c = new VisionLayout(metadata);
        List<String> layerTypes = new ArrayList<>(c.layers);
        for (int l = 0; l < c.layers; l++) {
            layerTypes.add(c.isFullAttention[l] ? "full_attention" : "window_attention");
        }
        return ArchitectureConfig.builder()
                .numLayers(c.layers)
                .hiddenSize(c.hidden)
                .intermediateSize(c.intermediate)
                .numAttentionHeads(c.heads)
                .numKVHeads(c.heads)
                .headDim(c.headDim)
                .ropeDimensionCount(c.headDim)
                .layerNormEpsilon((float) c.layerNormEps)
                .ropeFreqBase((float) c.ropeTheta)
                .ropeType(c.ropeType)
                .layerTypes(layerTypes)
                .useRmsNorm(false)
                .useSwiGLU(false)
                .useRotaryEmbeddings(true)
                .decoderOnly(false)
                .build();
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        VisionLayout c = new VisionLayout(metadata);
        DataType dtype = options != null ? options.getTargetDataType() : DataType.FLOAT;
        if (dtype != DataType.FLOAT && dtype != DataType.HALF && dtype != DataType.BFLOAT16) {
            throw new IllegalArgumentException(
                    "Muse Glimmer vision encoder requires FLOAT, HALF, or BFLOAT16 activations, got " + dtype);
        }

        // Normalize split 4-D GGUF patch embedding slabs into a single 2-D [hidden, patchInputDim] matrix.
        Map<String, INDArray> resolvedWeights = normalizePatchEmbeddingWeights(weights, dtype);
        validateWeights(resolvedWeights, c);

        int patchInputDim = QuantizedLinear.logicalInputDim(
                resolvedWeights, "v.patch_embd.weight", resolvedWeights.get("v.patch_embd.weight"));

        SameDiff sd = SameDiff.create();
        SDVariable pixelValues = sd.placeHolder(INPUT_PIXEL_VALUES, dtype, -1, patchInputDim);
        SDVariable posIndices = sd.placeHolder(INPUT_POS_INDICES, DataType.INT64, -1, 4);
        SDVariable posWeights = sd.placeHolder(INPUT_POS_WEIGHTS, DataType.FLOAT, -1, 4);
        SDVariable windowIndex = sd.placeHolder(INPUT_WINDOW_INDEX, DataType.INT64, -1);
        SDVariable reverseWindowIndex = sd.placeHolder(INPUT_REVERSE_WINDOW_INDEX, DataType.INT64, -1);
        SDVariable posW = sd.placeHolder(INPUT_POS_W, DataType.FLOAT, -1);
        SDVariable posH = sd.placeHolder(INPUT_POS_H, DataType.FLOAT, -1);
        SDVariable windowMask = sd.placeHolder(INPUT_WINDOW_MASK, DataType.FLOAT, 1, 1, -1, -1);
        SDVariable pixelShuffleIndex = sd.placeHolder(INPUT_PIXEL_SHUFFLE_INDEX, DataType.INT64, -1);

        SDVariable nTok = sd.sizeAt(pixelValues, 0);
        SDVariable one64 = sd.constant("const_one_i64", Nd4j.scalar(DataType.INT64, 1L));

        // 1. Patch embedding linear projection: [n_tok, patchInputDim] -> [n_tok, hidden]
        SDVariable patchEmb = linearWithOptionalBias(
                sd, resolvedWeights, "patch_embd", pixelValues, "v.patch_embd.weight", "v.patch_embd.bias", dtype);

        // 2. Bilinear 2-D learned position embedding: gather 4 corners + weighted sum in FP32
        SDVariable posTable = cast(weight(sd, resolvedWeights, "v.position_embd.weight"), DataType.FLOAT);
        SDVariable gatheredPos = sd.gather("pos_emb_gather", posTable, posIndices, 0); // [n_tok, 4, hidden]
        SDVariable posEmb = sd.sum("pos_emb", gatheredPos.mul(sd.expandDims(posWeights, -1)), false, 1);
        SDVariable hidden = sd.identity("patch_plus_pos", cast(cast(patchEmb, DataType.FLOAT).add(posEmb), dtype));

        // 3. Pre-LayerNorm + window grouping permutation
        hidden = layerNorm(sd, "pre_ln", hidden,
                weight(sd, resolvedWeights, "v.pre_ln.weight"),
                weight(sd, resolvedWeights, "v.pre_ln.bias"),
                c.layerNormEps);
        hidden = sd.gather("window_perm", hidden, windowIndex, 0);

        // 4. Precompute 2-D axial RoPE cos/sin once: [1, n_tok, 1, headDim / 2]
        int halfHead = c.headDim / 2;
        int quarterHead = c.headDim / 4;
        float[] invFreqData = new float[quarterHead];
        for (int k = 0; k < quarterHead; k++) {
            invFreqData[k] = (float) (1.0 / Math.pow(c.ropeTheta, (2.0 * k) / halfHead));
        }
        SDVariable invFreqVar = sd.constant("rope_inv_freq", Nd4j.create(invFreqData, new long[]{1, quarterHead}, 'c'));
        SDVariable anglesW = sd.expandDims(posW, -1).mul(invFreqVar); // [n_tok, quarterHead]
        SDVariable anglesH = sd.expandDims(posH, -1).mul(invFreqVar); // [n_tok, quarterHead]
        SDVariable anglesHalf = sd.concat("rope_angles_half", 1, anglesW, anglesH); // [n_tok, halfHead]
        SDVariable ropeShape = sd.stack(0, one64, nTok, one64, sd.constant((long) halfHead));
        SDVariable cosHalf = sd.reshape("rope_cos_half", sd.math().cos(anglesHalf), ropeShape);
        SDVariable sinHalf = sd.reshape("rope_sin_half", sd.math().sin(anglesHalf), ropeShape);

        SDVariable qkvHeadShape = sd.stack(0, one64, nTok, sd.constant((long) c.heads), sd.constant((long) c.headDim));
        SDVariable qkvPairShape = sd.stack(0, one64, nTok, sd.constant((long) c.heads),
                sd.constant((long) halfHead), sd.constant(2L));
        SDVariable flatHiddenShape = sd.stack(0, nTok, sd.constant((long) c.hidden));

        // 5. ViT encoder blocks
        for (int l = 0; l < c.layers; l++) {
            String p = "v.blk." + l + ".";
            SDVariable normed1 = layerNorm(sd, "ln1_" + l, hidden,
                    weight(sd, resolvedWeights, p + "ln1.weight"),
                    weight(sd, resolvedWeights, p + "ln1.bias"),
                    c.layerNormEps);

            SDVariable qProj;
            SDVariable kProj;
            SDVariable vProj;
            if (!resolvedWeights.containsKey(p + "attn_q.weight") && resolvedWeights.containsKey(p + "attn_qkv.weight")) {
                SDVariable qkv = linearWithOptionalBias(sd, resolvedWeights, "qkv_proj_" + l, normed1,
                        p + "attn_qkv.weight", p + "attn_qkv.bias", dtype);
                qProj = qkv.get(SDIndex.all(), SDIndex.interval(0, c.hidden));
                kProj = qkv.get(SDIndex.all(), SDIndex.interval(c.hidden, 2 * c.hidden));
                vProj = qkv.get(SDIndex.all(), SDIndex.interval(2 * c.hidden, 3 * c.hidden));
            } else {
                qProj = linearWithOptionalBias(sd, resolvedWeights, "q_proj_" + l, normed1,
                        p + "attn_q.weight", p + "attn_q.bias", dtype);
                kProj = linearWithOptionalBias(sd, resolvedWeights, "k_proj_" + l, normed1,
                        p + "attn_k.weight", p + "attn_k.bias", dtype);
                vProj = linearWithOptionalBias(sd, resolvedWeights, "v_proj_" + l, normed1,
                        p + "attn_v.weight", p + "attn_v.bias", dtype);
            }

            SDVariable q = sd.reshape("q_heads_" + l, qProj, qkvHeadShape);
            SDVariable k = sd.reshape("k_heads_" + l, kProj, qkvHeadShape);
            SDVariable v = sd.reshape("v_heads_" + l, vProj, qkvHeadShape);

            q = apply2dAxialRope(sd, "q_rope_" + l, q, cosHalf, sinHalf, c.ropeType, halfHead,
                    qkvPairShape, qkvHeadShape, dtype);
            k = apply2dAxialRope(sd, "k_rope_" + l, k, cosHalf, sinHalf, c.ropeType, halfHead,
                    qkvPairShape, qkvHeadShape, dtype);

            // Bidirectional attention: full-attention layers have no mask; window-attention layers use window_mask.
            SDVariable attnBias = c.isFullAttention[l] ? null : windowMask;
            SDVariable attn = sd.nn().dotProductAttentionV2(
                    "attn_out_" + l, q, v, k, null, null, null, null, null,
                    attnBias, 0.0, 0.0, false, false);
            attn = sd.reshape("attn_flat_" + l, attn, flatHiddenShape);
            attn = linearWithOptionalBias(sd, resolvedWeights, "attn_proj_" + l, attn,
                    p + "attn_out.weight", p + "attn_out.bias", dtype);
            hidden = hidden.add("post_attn_" + l, attn);

            // MLP: LayerNorm -> ffn_up -> exact erf GELU -> ffn_down -> residual
            SDVariable normed2 = layerNorm(sd, "ln2_" + l, hidden,
                    weight(sd, resolvedWeights, p + "ln2.weight"),
                    weight(sd, resolvedWeights, p + "ln2.bias"),
                    c.layerNormEps);
            SDVariable ffnUp = linearWithOptionalBias(sd, resolvedWeights, "ffn_up_" + l, normed2,
                    p + "ffn_up.weight", p + "ffn_up.bias", dtype);
            SDVariable ffnAct = exactErfGelu(sd, "ffn_gelu_" + l, ffnUp, dtype);
            SDVariable ffnDown = linearWithOptionalBias(sd, resolvedWeights, "ffn_down_" + l, ffnAct,
                    p + "ffn_down.weight", p + "ffn_down.bias", dtype);
            hidden = hidden.add("post_ffn_" + l, ffnDown);
        }

        // 6. Un-permute back to raster grid + post-LayerNorm + channel-outer pixel shuffle
        hidden = sd.gather("window_unperm", hidden, reverseWindowIndex, 0);
        hidden = layerNorm(sd, "post_ln", hidden,
                weight(sd, resolvedWeights, "v.post_ln.weight"),
                weight(sd, resolvedWeights, "v.post_ln.bias"),
                c.layerNormEps);

        int mergeSq = c.mergeSize * c.mergeSize;
        SDVariable shuffled = sd.gather("pixel_shuffle_gather", hidden, pixelShuffleIndex, 0);
        SDVariable nOut = sd.sizeAt(pixelShuffleIndex, 0).div(sd.constant((long) mergeSq));
        SDVariable shufflePreShape = sd.stack(0, nOut, sd.constant((long) mergeSq), sd.constant((long) c.hidden));
        SDVariable shufflePostShape = sd.stack(0, nOut, sd.constant((long) c.hidden * mergeSq));
        // Channel-outer order matching modeling_muse_glimmer.py:807 & mtmd_graph_muse_glimmer:122
        shuffled = sd.reshape("pixel_shuffle_3d", shuffled, shufflePreShape);
        shuffled = sd.permute("pixel_shuffle_perm", shuffled, 0, 2, 1);
        shuffled = sd.reshape("pixel_shuffle_out", shuffled, shufflePostShape);

        // 7. Multimodal adapter (mm.0 -> exact erf GELU -> mm.1 -> exact erf GELU) + projection (mm.2)
        SDVariable proj = linearWithOptionalBias(sd, resolvedWeights, "mm_0", shuffled,
                "mm.0.weight", "mm.0.bias", dtype);
        proj = exactErfGelu(sd, "mm_0_gelu", proj, dtype);
        proj = linearWithOptionalBias(sd, resolvedWeights, "mm_1", proj,
                "mm.1.weight", "mm.1.bias", dtype);
        proj = exactErfGelu(sd, "mm_1_gelu", proj, dtype);
        proj = linearWithOptionalBias(sd, resolvedWeights, "mm_2", proj,
                "mm.2.weight", "mm.2.bias", dtype);

        // 8. Weightless perception_emb_norm RMSNorm matching MuseGlimmerModel.get_image_features
        if (c.applyPerceptionNorm) {
            proj = rmsNormWeightless(sd, "perception_emb_norm", proj, c.perceptionNormEps, dtype);
        }

        // Batch-leading [1, n_out, llm_hidden] output matching VisionEncoderIOConfig & EmbeddingMerger
        sd.expandDims(OUTPUT_IMAGE_EMBEDS, proj, 0);
        sd.setOutputs(List.of(OUTPUT_IMAGE_EMBEDS));
        return sd;
    }

    @Override
    public Map<String, String> getTensorNamePatterns() {
        Map<String, String> names = new LinkedHashMap<>();
        names.put("v.patch_embd.weight", "v.patch_embd.weight");
        names.put("v.patch_embd.weight.1", "v.patch_embd.weight.1");
        names.put("v.position_embd.weight", "v.position_embd.weight");
        names.put("v.pre_ln.weight", "v.pre_ln.weight");
        names.put("v.pre_ln.bias", "v.pre_ln.bias");
        names.put("v.post_ln.weight", "v.post_ln.weight");
        names.put("v.post_ln.bias", "v.post_ln.bias");
        for (String key : new String[]{
                "ln1", "ln2", "attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"}) {
            names.put("v.blk.{layer}." + key + ".weight", "v.blk.{layer}." + key + ".weight");
            names.put("v.blk.{layer}." + key + ".bias", "v.blk.{layer}." + key + ".bias");
        }
        names.put("mm.0.weight", "mm.0.weight");
        names.put("mm.1.weight", "mm.1.weight");
        names.put("mm.2.weight", "mm.2.weight");
        return names;
    }

    private static Map<String, INDArray> normalizePatchEmbeddingWeights(Map<String, INDArray> weights, DataType dtype) {
        INDArray slab0 = weights.get("v.patch_embd.weight");
        if (slab0 == null || slab0.rank() == 2) {
            return weights;
        }
        if (slab0.rank() != 4) {
            throw new IllegalArgumentException(
                    "v.patch_embd.weight must be rank-2 [hidden, pt*3*ps*ps] or rank-4 [hidden, 3, ps, ps], got rank "
                            + slab0.rank());
        }
        long hidden = slab0.size(0);
        long slabCols = slab0.size(1) * slab0.size(2) * slab0.size(3);
        INDArray flat0 = slab0.reshape('c', hidden, slabCols);
        INDArray combined;
        INDArray slab1 = weights.get("v.patch_embd.weight.1");
        if (slab1 != null) {
            if (slab1.rank() != 4 || slab1.size(0) != hidden) {
                throw new IllegalArgumentException("v.patch_embd.weight.1 shape mismatch with v.patch_embd.weight");
            }
            long slab1Cols = slab1.size(1) * slab1.size(2) * slab1.size(3);
            INDArray flat1 = slab1.reshape('c', hidden, slab1Cols);
            combined = Nd4j.concat(1, flat0, flat1);
        } else {
            combined = flat0.dup('c');
        }
        if (combined.dataType() != dtype && combined.dataType().isFPType()) {
            INDArray cast = combined.castTo(dtype);
            combined.close();
            combined = cast;
        }
        Map<String, INDArray> out = new LinkedHashMap<>(weights);
        out.put("v.patch_embd.weight", combined);
        return out;
    }

    private static SDVariable apply2dAxialRope(SameDiff sd, String name, SDVariable x,
                                               SDVariable cosHalf, SDVariable sinHalf,
                                               int ropeType, int halfHead,
                                               SDVariable pairShape, SDVariable headShape,
                                               DataType dtype) {
        SDVariable xf = cast(x, DataType.FLOAT);
        SDVariable rotated;
        if (ropeType == 1) {
            // GGUF mmproj interleaved adjacent pairs (2p, 2p+1)
            SDVariable pairs = sd.reshape(name + "_pairs", xf, pairShape);
            SDVariable x0 = pairs.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.point(0));
            SDVariable x1 = pairs.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.point(1));
            SDVariable y0 = x0.mul(cosHalf).sub(x1.mul(sinHalf));
            SDVariable y1 = x1.mul(cosHalf).add(x0.mul(sinHalf));
            SDVariable stacked = sd.stack(name + "_stack", 4, y0, y1);
            rotated = sd.reshape(name + "_unpair", stacked, headShape);
        } else {
            // HuggingFace split-half (p, p + headDim/2)
            SDVariable x0 = xf.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.interval(0, halfHead));
            SDVariable x1 = xf.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.interval(halfHead, 2 * halfHead));
            SDVariable y0 = x0.mul(cosHalf).sub(x1.mul(sinHalf));
            SDVariable y1 = x1.mul(cosHalf).add(x0.mul(sinHalf));
            rotated = sd.concat(name + "_concat", 3, y0, y1);
        }
        return sd.identity(name, cast(rotated, dtype));
    }

    private static SDVariable exactErfGelu(SameDiff sd, String name, SDVariable x, DataType dtype) {
        SDVariable xf = cast(x, DataType.FLOAT);
        SDVariable erf = sd.math().erf(xf.mul(INV_SQRT_2));
        SDVariable out = xf.mul(0.5f).mul(erf.add(1.0f));
        return sd.identity(name, cast(out, dtype));
    }

    private static SDVariable layerNorm(SameDiff sd, String name, SDVariable x,
                                        SDVariable gain, SDVariable bias, double epsilon) {
        SDVariable f = cast(x, DataType.FLOAT);
        SDVariable g = cast(gain, DataType.FLOAT);
        SDVariable b = cast(bias, DataType.FLOAT);
        SDVariable norm = sd.nn().fusedLayerNorm(name + "_fp32", f, g, b, epsilon);
        return sd.identity(name, cast(norm, x.dataType()));
    }

    private static SDVariable rmsNormWeightless(SameDiff sd, String name, SDVariable x,
                                                double epsilon, DataType dtype) {
        SDVariable f = cast(x, DataType.FLOAT);
        SDVariable normalized = new RmsNorm(sd, f, null, epsilon).outputVariable();
        return sd.identity(name, cast(normalized, dtype));
    }

    private static SDVariable linearWithOptionalBias(SameDiff sd, Map<String, INDArray> weights, String name,
                                                     SDVariable x, String weightKey, String biasKey,
                                                     DataType dtype) {
        SDVariable outFp32 = QuantizedLinear.matMulFloatOutput(
                sd, name + "_fp32", x, weight(sd, weights, weightKey), weights, weightKey, dtype);
        if (biasKey != null && weights.containsKey(biasKey)) {
            outFp32 = outFp32.add(name + "_biased", cast(weight(sd, weights, biasKey), DataType.FLOAT));
        }
        return sd.identity(name, cast(outFp32, dtype));
    }

    private static SDVariable cast(SDVariable x, DataType dtype) {
        return x.dataType() == dtype ? x : x.castTo(dtype);
    }

    private static SDVariable weight(SameDiff sd, Map<String, INDArray> weights, String key) {
        SDVariable existing = sd.getVariable(key);
        return existing != null ? existing : sd.var(key, required(weights, key));
    }

    private static INDArray required(Map<String, INDArray> weights, String key) {
        INDArray value = weights.get(key);
        if (value == null) {
            throw new IllegalArgumentException("Missing required Muse Glimmer vision weight: " + key);
        }
        return value;
    }

    private static void validateWeights(Map<String, INDArray> weights, VisionLayout c) {
        required(weights, "v.patch_embd.weight");
        required(weights, "v.position_embd.weight");
        required(weights, "v.pre_ln.weight");
        required(weights, "v.pre_ln.bias");
        required(weights, "v.post_ln.weight");
        required(weights, "v.post_ln.bias");
        required(weights, "mm.0.weight");
        required(weights, "mm.1.weight");
        required(weights, "mm.2.weight");
        for (int l = 0; l < c.layers; l++) {
            String p = "v.blk." + l + ".";
            required(weights, p + "ln1.weight");
            required(weights, p + "ln1.bias");
            required(weights, p + "ln2.weight");
            required(weights, p + "ln2.bias");
            if (!weights.containsKey(p + "attn_qkv.weight")) {
                required(weights, p + "attn_q.weight");
                required(weights, p + "attn_k.weight");
                required(weights, p + "attn_v.weight");
            }
            required(weights, p + "attn_out.weight");
            required(weights, p + "ffn_up.weight");
            required(weights, p + "ffn_down.weight");
        }
    }

    /**
     * Resolved Muse Glimmer vision encoder dimensions and scheduling parameters.
     */
    public static final class VisionLayout {
        public final int layers;
        public final int hidden;
        public final int intermediate;
        public final int heads;
        public final int headDim;
        public final int patchSize;
        public final int patchTemporal;
        public final int mergeSize;
        public final int posEmbHeight;
        public final int posEmbWidth;
        public final double layerNormEps;
        public final double ropeTheta;
        public final int ropeType;
        public final boolean useIjPosEncoding;
        public final boolean applyPerceptionNorm;
        public final double perceptionNormEps;
        public final boolean[] isFullAttention;

        public VisionLayout(GGMLMetadata m) {
            Map<String, Object> raw = m != null ? m.getRawMetadata() : null;
            this.layers = positiveInt(raw, RAW_KEY_VISION_BLOCK_COUNT,
                    m != null && m.getNumLayers() > 0 ? m.getNumLayers() : DEFAULT_LAYERS);
            this.hidden = positiveInt(raw, RAW_KEY_VISION_EMBEDDING_LENGTH,
                    m != null && m.getHiddenSize() > 0 ? m.getHiddenSize() : DEFAULT_HIDDEN);
            this.intermediate = positiveInt(raw, RAW_KEY_VISION_FFN_LENGTH,
                    m != null && m.getIntermediateSize() > 0 ? m.getIntermediateSize() : DEFAULT_INTERMEDIATE);
            this.heads = positiveInt(raw, RAW_KEY_VISION_HEAD_COUNT,
                    m != null && m.getNumAttentionHeads() > 0 ? m.getNumAttentionHeads() : DEFAULT_HEADS);
            if (this.hidden % this.heads != 0) {
                throw new IllegalArgumentException(
                        "Muse Glimmer vision hiddenSize (" + this.hidden
                                + ") must be divisible by numHeads (" + this.heads + ")");
            }
            this.headDim = this.hidden / this.heads;
            if (this.headDim % 4 != 0) {
                throw new IllegalArgumentException(
                        "Muse Glimmer vision headDim (" + this.headDim + ") must be divisible by 4 for 2-D axial RoPE");
            }
            this.patchSize = positiveInt(raw, RAW_KEY_VISION_PATCH_SIZE, DEFAULT_PATCH_SIZE);
            this.patchTemporal = positiveInt(raw, RAW_KEY_PATCH_TEMPORAL, DEFAULT_PATCH_TEMPORAL);
            this.mergeSize = positiveInt(raw, RAW_KEY_VISION_SPATIAL_MERGE_SIZE, DEFAULT_MERGE_SIZE);
            this.posEmbHeight = positiveInt(raw, RAW_KEY_POS_EMB_HEIGHT, DEFAULT_POS_EMB_HEIGHT);
            this.posEmbWidth = positiveInt(raw, RAW_KEY_POS_EMB_WIDTH, DEFAULT_POS_EMB_WIDTH);
            this.layerNormEps = positiveDouble(raw, RAW_KEY_VISION_LN_EPS,
                    m != null && m.getLayerNormEpsilon() > 0 ? m.getLayerNormEpsilon() : DEFAULT_LN_EPS);
            this.ropeTheta = positiveDouble(raw, RAW_KEY_VISION_ROPE_FREQ_BASE,
                    m != null && m.getRopeFreqBase() > 0 ? m.getRopeFreqBase() : DEFAULT_ROPE_THETA);
            // GGUF mmproj unpermutes q_proj/k_proj into adjacent pairs (ropeType=1); HF SafeTensors passes ropeType=0.
            this.ropeType = rawInt(raw, RAW_KEY_ROPE_TYPE, 1);

            Object projType = raw != null ? raw.get(RAW_KEY_PROJECTOR_TYPE) : null;
            boolean defaultUseIj = projType == null
                    || !PROJECTOR_TYPE_V1.equalsIgnoreCase(projType.toString().trim().replace('-', '_'));
            this.useIjPosEncoding = rawBoolean(raw, RAW_KEY_USE_IJ_POS_ENCODING, defaultUseIj);
            this.applyPerceptionNorm = rawBoolean(raw, RAW_KEY_APPLY_PERCEPTION_NORM, true);
            this.perceptionNormEps = positiveDouble(raw, RAW_KEY_PERCEPTION_NORM_EPS, DEFAULT_PERCEPTION_NORM_EPS);
            this.isFullAttention = resolveFullAttentionFlags(raw, this.layers);
        }

        private static boolean[] resolveFullAttentionFlags(Map<String, Object> raw, int layers) {
            boolean[] flags = new boolean[layers];
            Object rawTypes = raw != null ? raw.get(RAW_KEY_LAYER_TYPES) : null;
            if (rawTypes instanceof List<?>) {
                List<?> list = (List<?>) rawTypes;
                if (list.size() == layers) {
                    for (int i = 0; i < layers; i++) {
                        String s = String.valueOf(list.get(i)).toLowerCase(Locale.ROOT);
                        flags[i] = s.contains("full") || s.contains("global");
                    }
                    return flags;
                }
            }
            for (int i = 0; i < layers; i++) {
                flags[i] = ((i + 1) % 4 == 0) || (i == layers - 1);
            }
            return flags;
        }

        private static int positiveInt(Map<String, Object> raw, String key, int fallback) {
            if (raw != null && raw.get(key) instanceof Number) {
                int v = ((Number) raw.get(key)).intValue();
                if (v > 0) {
                    return v;
                }
            }
            return fallback;
        }

        private static int rawInt(Map<String, Object> raw, String key, int fallback) {
            if (raw != null && raw.get(key) instanceof Number) {
                return ((Number) raw.get(key)).intValue();
            }
            return fallback;
        }

        private static double positiveDouble(Map<String, Object> raw, String key, double fallback) {
            if (raw != null && raw.get(key) instanceof Number) {
                double v = ((Number) raw.get(key)).doubleValue();
                if (v > 0.0) {
                    return v;
                }
            }
            return fallback;
        }

        private static boolean rawBoolean(Map<String, Object> raw, String key, boolean fallback) {
            if (raw != null && raw.containsKey(key)) {
                Object v = raw.get(key);
                if (v instanceof Boolean) {
                    return (Boolean) v;
                }
                if (v instanceof Number) {
                    return ((Number) v).intValue() != 0;
                }
                if (v != null) {
                    return Boolean.parseBoolean(v.toString());
                }
            }
            return fallback;
        }
    }
}
