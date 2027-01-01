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
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * MiniCPM-o 5.5 / MiniCPM-V 4.7 vision encoder + 16x hierarchical spatial merger architecture
 * ({@code clip.projector_type = "minicpmo5"} / {@code "minicpmo5_5"} / {@code "minicpmv4_7"} in GGUF
 * {@code mmproj}, and {@code vpm.*} / {@code resampler.mlp.0.*} in HuggingFace SafeTensors).
 *
 * <p>Graph structure matched against {@code openbmb/MiniCPM-o-5_5} ({@code modeling_minicpmo.py},
 * {@code MiniCPMV4_7VisionModel}, {@code BatchedMiniCPMOMerger}) and
 * {@code vision/MiniCPM-o-5_5-vision-F16.gguf}:</p>
 * <ol>
 *   <li><b>Patch embedding + 4-tap bilinear 2-D learned position embedding</b>:
 *       {@code v.patch_embd.weight} + {@code v.patch_embd.bias} over flattened {@code [num_patches, 3*ps*ps]}
 *       patches plus bilinearly interpolated {@code v.position_embd.weight} ({@code 70x70 = 4900}).</li>
 *   <li><b>Pre-merger ViT encoder blocks ({@code 0 .. insertLayerId - 1})</b>: pre-LN bidirectional
 *       multi-head self-attention + pre-LN GELU-tanh MLP.</li>
 *   <li><b>Mid-ViT 2x2 window-attention spatial merger ({@code v.vit_merger.*}, default after layer 5)</b>:
 *       groups {@code [H, W, C]} into {@code (H/2)*(W/2)} local {@code 2x2} windows of 4 tokens, applies
 *       pre-LN window self-attention ({@code v.vit_merger.ln1} + {@code attn_{q,k,v,out}}) with residual,
 *       concatenates the 4 window tokens to {@code 4*C}, and projects through {@code v.vit_merger.ds_ln}
 *       -&gt; {@code ds_ffn_up} -&gt; GELU-tanh -&gt; {@code ds_ffn_down} back to {@code C}.</li>
 *   <li><b>Post-merger ViT encoder blocks ({@code insertLayerId .. numLayers - 1})</b> on the
 *       {@code (H/2) * (W/2)} downsampled token grid, followed by optional {@code v.post_ln}.</li>
 *   <li><b>Final 2x2 spatial merger + LLM projector ({@code mm.*} / {@code resampler.mlp.0.*})</b>:
 *       concatenates each {@code 2x2} block to {@code 4*C} (total {@code 16x} patch compression), applies
 *       {@code mm.input_norm} -&gt; {@code mm.up} -&gt; GELU-tanh -&gt; {@code mm.down} into {@code llm_hidden},
 *       emitting {@code image_embeds} of shape {@code [1, (H/4)*(W/4), llm_hidden]}.</li>
 * </ol>
 *
 * <p>Every 2-D linear projection routes through {@link QuantizedLinear} so dense BF16/FP16/FP32 and
 * runtime-packed INT4/INT8/GGUF vision checkpoints execute uniformly.</p>
 */
public final class MiniCpmO55VisionArchitecture implements ModelArchitecture {

    public static final String RAW_KEY_PROJECTOR_TYPE = "clip.projector_type";
    public static final String RAW_KEY_VISION_LAYERS = "clip.vision.block_count";
    public static final String RAW_KEY_VISION_HIDDEN = "clip.vision.embedding_length";
    public static final String RAW_KEY_VISION_INTERMEDIATE = "clip.vision.feed_forward_length";
    public static final String RAW_KEY_VISION_HEADS = "clip.vision.attention.head_count";
    public static final String RAW_KEY_VISION_PATCH_SIZE = "clip.vision.patch_size";
    public static final String RAW_KEY_VISION_IMAGE_SIZE = "clip.vision.image_size";
    public static final String RAW_KEY_VISION_LN_EPS = "clip.vision.attention.layer_norm_epsilon";
    public static final String RAW_KEY_VISION_WA_LAYER_INDEXES = "clip.vision.wa_layer_indexes";
    public static final String RAW_KEY_VISION_SCALE_FACTOR = "clip.vision.projector.scale_factor";
    public static final String RAW_KEY_INSERT_LAYER_ID = "minicpmo.vision.insert_layer_id";
    public static final String RAW_KEY_POS_EMB_SIZE = "minicpmo.vision.pos_emb_size";

    public static final String INPUT_PIXEL_VALUES = "pixel_values";
    public static final String INPUT_POS_INDICES = "pos_indices";
    public static final String INPUT_POS_WEIGHTS = "pos_weights";
    public static final String INPUT_GRID_HW = "grid_hw";
    public static final String OUTPUT_IMAGE_EMBEDS = "image_embeds";

    private static final int DEFAULT_LAYERS = 27;
    private static final int DEFAULT_HIDDEN = 1152;
    private static final int DEFAULT_INTERMEDIATE = 4304;
    private static final int DEFAULT_HEADS = 16;
    private static final int DEFAULT_PATCH_SIZE = 14;
    private static final int DEFAULT_INSERT_LAYER_ID = 6;
    private static final int DEFAULT_POS_EMB_SIZE = 70;
    private static final double DEFAULT_LN_EPS = 1e-6;
    private static final float SQRT_2_OVER_PI = (float) Math.sqrt(2.0 / Math.PI);
    private static final float GELU_TANH_COEFF = 0.044715f;

    private static final Set<String> SUPPORTED_VARIANTS = Set.of(
            "minicpmo-vision",
            "minicpmo5-vision",
            "minicpmo55-vision",
            "minicpmo_5_5_vision",
            "minicpmv4_7_vision",
            "minicpmv47-vision"
    );

    private static final Set<String> SUPPORTED_PROJECTOR_TYPES = Set.of(
            "minicpmo5",
            "minicpmo5_5",
            "minicpmo55",
            "minicpmv4_7",
            "minicpmv47"
    );

    @Override
    public String getName() {
        return "minicpmo55-vision";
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
            return isMiniCpmO55ProjectorType(metadata);
        }
        return false;
    }

    public static boolean isMiniCpmO55ProjectorType(GGMLMetadata metadata) {
        if (metadata == null || metadata.getRawMetadata() == null) {
            return false;
        }
        Object proj = metadata.getRawMetadata().get(RAW_KEY_PROJECTOR_TYPE);
        if (proj == null) {
            return false;
        }
        return SUPPORTED_PROJECTOR_TYPES.contains(proj.toString().trim().toLowerCase(Locale.ROOT));
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "chatml";
    }

    @Override
    public String getModelSystemProperty() {
        return "minicpmo55.vision.gguf.path";
    }

    @Override
    public String getReferencePrompt() {
        return "Describe this image.";
    }

    @Override
    public String[] getReferenceExpected() {
        return new String[]{"image"};
    }

    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        VisionLayout c = new VisionLayout(metadata);
        return ArchitectureConfig.builder()
                .numLayers(c.layers)
                .hiddenSize(c.hidden)
                .intermediateSize(c.intermediate)
                .numAttentionHeads(c.heads)
                .numKVHeads(c.heads)
                .headDim(c.headDim)
                .layerNormEpsilon((float) c.layerNormEps)
                .useRmsNorm(false)
                .useSwiGLU(false)
                .useRotaryEmbeddings(false)
                .decoderOnly(false)
                .build();
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        VisionLayout c = new VisionLayout(metadata);
        DataType dtype = options != null ? options.getTargetDataType() : DataType.FLOAT;
        if (dtype != DataType.FLOAT && dtype != DataType.HALF && dtype != DataType.BFLOAT16) {
            throw new IllegalArgumentException(
                    "MiniCPM-o 5.5 vision encoder requires FLOAT, HALF, or BFLOAT16 activations, got " + dtype);
        }

        Map<String, INDArray> resolvedWeights = normalizeVisionWeights(weights, c, dtype);
        validateWeights(resolvedWeights, c);

        int patchInputDim = QuantizedLinear.logicalInputDim(
                resolvedWeights, "v.patch_embd.weight", resolvedWeights.get("v.patch_embd.weight"));

        SameDiff sd = SameDiff.create();
        SDVariable pixelValues = sd.placeHolder(INPUT_PIXEL_VALUES, dtype, -1, patchInputDim);
        SDVariable posIndices = sd.placeHolder(INPUT_POS_INDICES, DataType.INT64, -1, 4);
        SDVariable posWeights = sd.placeHolder(INPUT_POS_WEIGHTS, DataType.FLOAT, -1, 4);
        SDVariable gridHw = sd.placeHolder(INPUT_GRID_HW, DataType.INT64, 2);

        SDVariable one64 = sd.constant("const_one_i64", Nd4j.scalar(DataType.INT64, 1L));
        SDVariable two64 = sd.constant("const_two_i64", Nd4j.scalar(DataType.INT64, 2L));
        SDVariable four64 = sd.constant("const_four_i64", Nd4j.scalar(DataType.INT64, 4L));
        SDVariable hidden64 = sd.constant("const_hidden_i64", Nd4j.scalar(DataType.INT64, (long) c.hidden));
        SDVariable fourHidden64 = sd.constant("const_4hidden_i64", Nd4j.scalar(DataType.INT64, 4L * c.hidden));
        SDVariable heads64 = sd.constant("const_heads_i64", Nd4j.scalar(DataType.INT64, (long) c.heads));
        SDVariable headDim64 = sd.constant("const_head_dim_i64", Nd4j.scalar(DataType.INT64, (long) c.headDim));

        SDVariable gridH = gridHw.get(SDIndex.point(0));
        SDVariable gridW = gridHw.get(SDIndex.point(1));

        // 1. Patch embedding linear projection: [n_tok, patchInputDim] -> [n_tok, hidden]
        SDVariable patchEmb = linearWithOptionalBias(
                sd, resolvedWeights, "patch_embd", pixelValues, "v.patch_embd.weight", "v.patch_embd.bias", dtype);

        // 2. 4-tap bilinear 2-D learned position embedding in FP32
        SDVariable posTable = cast(weight(sd, resolvedWeights, "v.position_embd.weight"), DataType.FLOAT);
        SDVariable gatheredPos = sd.gather("pos_emb_gather", posTable, posIndices, 0); // [n_tok, 4, hidden]
        SDVariable posEmb = sd.sum("pos_emb", gatheredPos.mul(sd.expandDims(posWeights, -1)), false, 1);
        SDVariable hidden = sd.identity("patch_plus_pos", cast(cast(patchEmb, DataType.FLOAT).add(posEmb), dtype));

        boolean hasMidMerger = resolvedWeights.containsKey("v.vit_merger.ds_ffn_up.weight")
                && resolvedWeights.containsKey("v.vit_merger.ds_ffn_down.weight");
        SDVariable curH = gridH;
        SDVariable curW = gridW;

        // 3. ViT encoder blocks with optional mid-ViT 2x2 window-attention spatial merger
        for (int l = 0; l < c.layers; l++) {
            SDVariable curTok = sd.sizeAt(hidden, 0);
            SDVariable qkvHeadShape = sd.stack(0, one64, curTok, heads64, headDim64);
            SDVariable flatHiddenShape = sd.stack(0, curTok, hidden64);
            hidden = buildVitBlock(sd, resolvedWeights, l, hidden, c, dtype, qkvHeadShape, flatHiddenShape);

            if (hasMidMerger && l == c.insertLayerId - 1) {
                SDVariable nextH = curH.div(two64);
                SDVariable nextW = curW.div(two64);
                SDVariable numWin = nextH.mul(nextW);

                // Group [curH * curW, C] -> [nextH, 2, nextW, 2, C] -> permute(0,2,1,3,4) -> [numWin, 4, C]
                SDVariable grid5dShape = sd.stack(0, nextH, two64, nextW, two64, hidden64);
                SDVariable win3dShape = sd.stack(0, numWin, four64, hidden64);
                SDVariable winFlat2dShape = sd.stack(0, numWin.mul(four64), hidden64);

                SDVariable windows = sd.reshape("vit_merger_grid5d", hidden, grid5dShape);
                windows = sd.permute("vit_merger_perm", windows, 0, 2, 1, 3, 4);
                windows = sd.reshape("vit_merger_win3d", windows, win3dShape);

                // Optional local 2x2 window self-attention before 2x2 spatial downsampling
                if (resolvedWeights.containsKey("v.vit_merger.attn_q.weight")
                        && resolvedWeights.containsKey("v.vit_merger.attn_out.weight")) {
                    SDVariable winNorm = resolvedWeights.containsKey("v.vit_merger.ln1.weight")
                            ? layerNorm(sd, "vit_merger_ln1", windows,
                                    weight(sd, resolvedWeights, "v.vit_merger.ln1.weight"),
                                    optionalWeight(sd, resolvedWeights, "v.vit_merger.ln1.bias"),
                                    c.layerNormEps)
                            : windows;
                    SDVariable winFlat = sd.reshape("vit_merger_norm_flat", winNorm, winFlat2dShape);
                    SDVariable wq = linearWithOptionalBias(sd, resolvedWeights, "vit_merger_q", winFlat,
                            "v.vit_merger.attn_q.weight", "v.vit_merger.attn_q.bias", dtype);
                    SDVariable wk = linearWithOptionalBias(sd, resolvedWeights, "vit_merger_k", winFlat,
                            "v.vit_merger.attn_k.weight", "v.vit_merger.attn_k.bias", dtype);
                    SDVariable wv = linearWithOptionalBias(sd, resolvedWeights, "vit_merger_v", winFlat,
                            "v.vit_merger.attn_v.weight", "v.vit_merger.attn_v.bias", dtype);

                    SDVariable winHeadShape = sd.stack(0, numWin, four64, heads64, headDim64);
                    SDVariable wqH = sd.reshape("vit_merger_q_heads", wq, winHeadShape);
                    SDVariable wkH = sd.reshape("vit_merger_k_heads", wk, winHeadShape);
                    SDVariable wvH = sd.reshape("vit_merger_v_heads", wv, winHeadShape);

                    SDVariable wAttn = sd.nn().dotProductAttentionV2(
                            "vit_merger_attn", wqH, wvH, wkH, null, null, null, null, null,
                            null, 0.0, 0.0, false, false);
                    wAttn = sd.reshape("vit_merger_attn_flat", wAttn, winFlat2dShape);
                    wAttn = linearWithOptionalBias(sd, resolvedWeights, "vit_merger_attn_out", wAttn,
                            "v.vit_merger.attn_out.weight", "v.vit_merger.attn_out.bias", dtype);
                    wAttn = sd.reshape("vit_merger_attn_3d", wAttn, win3dShape);
                    windows = windows.add("vit_merger_post_attn", wAttn);
                }

                // Concatenate 2x2 tokens -> [numWin, 4*C] -> ds_ln -> ds_ffn_up -> GELU-tanh -> ds_ffn_down -> [numWin, C]
                SDVariable merged2d = sd.reshape("vit_merger_concat", windows, sd.stack(0, numWin, fourHidden64));
                if (resolvedWeights.containsKey("v.vit_merger.ds_ln.weight")) {
                    merged2d = layerNorm(sd, "vit_merger_ds_ln", merged2d,
                            weight(sd, resolvedWeights, "v.vit_merger.ds_ln.weight"),
                            optionalWeight(sd, resolvedWeights, "v.vit_merger.ds_ln.bias"),
                            c.layerNormEps);
                }
                SDVariable dsUp = linearWithOptionalBias(sd, resolvedWeights, "vit_merger_ds_up", merged2d,
                        "v.vit_merger.ds_ffn_up.weight", "v.vit_merger.ds_ffn_up.bias", dtype);
                SDVariable dsAct = geluTanh(sd, "vit_merger_ds_gelu", dsUp, dtype);
                hidden = linearWithOptionalBias(sd, resolvedWeights, "vit_merger_ds_down", dsAct,
                        "v.vit_merger.ds_ffn_down.weight", "v.vit_merger.ds_ffn_down.bias", dtype);

                curH = nextH;
                curW = nextW;
            }
        }

        // 4. Optional post-ViT LayerNorm (present in HF SafeTensors as vpm.post_layernorm.*)
        if (resolvedWeights.containsKey("v.post_ln.weight")) {
            hidden = layerNorm(sd, "post_ln", hidden,
                    weight(sd, resolvedWeights, "v.post_ln.weight"),
                    optionalWeight(sd, resolvedWeights, "v.post_ln.bias"),
                    c.layerNormEps);
        }

        // 5. Final 2x2 spatial merger + LLM projector (mm.* / resampler.mlp.0.*) -> [1, (H/4)*(W/4), llm_hidden]
        SDVariable outH = curH.div(two64);
        SDVariable outW = curW.div(two64);
        SDVariable outTok = outH.mul(outW);
        SDVariable final5d = sd.reshape("mm_grid5d", hidden, sd.stack(0, outH, two64, outW, two64, hidden64));
        SDVariable finalPerm = sd.permute("mm_perm", final5d, 0, 2, 1, 3, 4);
        SDVariable proj = sd.reshape("mm_concat", finalPerm, sd.stack(0, outTok, fourHidden64));

        if (resolvedWeights.containsKey("mm.input_norm.weight")) {
            proj = layerNorm(sd, "mm_input_norm", proj,
                    weight(sd, resolvedWeights, "mm.input_norm.weight"),
                    optionalWeight(sd, resolvedWeights, "mm.input_norm.bias"),
                    c.layerNormEps);
        }
        proj = linearWithOptionalBias(sd, resolvedWeights, "mm_up", proj,
                "mm.up.weight", "mm.up.bias", dtype);
        proj = geluTanh(sd, "mm_gelu", proj, dtype);
        proj = linearWithOptionalBias(sd, resolvedWeights, "mm_down", proj,
                "mm.down.weight", "mm.down.bias", dtype);

        sd.expandDims(OUTPUT_IMAGE_EMBEDS, proj, 0);
        sd.setOutputs(List.of(OUTPUT_IMAGE_EMBEDS));
        return sd;
    }

    private static SDVariable buildVitBlock(SameDiff sd, Map<String, INDArray> weights, int l,
                                            SDVariable hidden, VisionLayout c, DataType dtype,
                                            SDVariable qkvHeadShape, SDVariable flatHiddenShape) {
        String p = "v.blk." + l + ".";
        SDVariable normed1 = layerNorm(sd, "ln1_" + l, hidden,
                weight(sd, weights, p + "ln1.weight"),
                optionalWeight(sd, weights, p + "ln1.bias"),
                c.layerNormEps);

        SDVariable qProj = linearWithOptionalBias(sd, weights, "q_proj_" + l, normed1,
                p + "attn_q.weight", p + "attn_q.bias", dtype);
        SDVariable kProj = linearWithOptionalBias(sd, weights, "k_proj_" + l, normed1,
                p + "attn_k.weight", p + "attn_k.bias", dtype);
        SDVariable vProj = linearWithOptionalBias(sd, weights, "v_proj_" + l, normed1,
                p + "attn_v.weight", p + "attn_v.bias", dtype);

        SDVariable q = sd.reshape("q_heads_" + l, qProj, qkvHeadShape);
        SDVariable k = sd.reshape("k_heads_" + l, kProj, qkvHeadShape);
        SDVariable v = sd.reshape("v_heads_" + l, vProj, qkvHeadShape);

        SDVariable attn = sd.nn().dotProductAttentionV2(
                "attn_out_" + l, q, v, k, null, null, null, null, null,
                null, 0.0, 0.0, false, false);
        attn = sd.reshape("attn_flat_" + l, attn, flatHiddenShape);
        attn = linearWithOptionalBias(sd, weights, "attn_proj_" + l, attn,
                p + "attn_out.weight", p + "attn_out.bias", dtype);
        hidden = hidden.add("post_attn_" + l, attn);

        SDVariable normed2 = layerNorm(sd, "ln2_" + l, hidden,
                weight(sd, weights, p + "ln2.weight"),
                optionalWeight(sd, weights, p + "ln2.bias"),
                c.layerNormEps);

        // MiniCPM-o GGUF exports swap ffn_down (fc1: hidden->inter) and ffn_up (fc2: inter->hidden);
        // resolve fc1/fc2 cleanly by logical dimensions so both GGUF and canonical layouts match identically.
        String upKey = p + "ffn_up.weight";
        String downKey = p + "ffn_down.weight";
        String upBiasKey = p + "ffn_up.bias";
        String downBiasKey = p + "ffn_down.bias";
        int upIn = QuantizedLinear.logicalInputDim(weights, upKey, weights.get(upKey));
        int downIn = QuantizedLinear.logicalInputDim(weights, downKey, weights.get(downKey));
        String fc1W = (upIn == c.hidden) ? upKey : downKey;
        String fc1B = (upIn == c.hidden) ? upBiasKey : downBiasKey;
        String fc2W = (upIn == c.hidden) ? downKey : upKey;
        String fc2B = (upIn == c.hidden) ? downBiasKey : upBiasKey;
        if (upIn != c.hidden && downIn != c.hidden) {
            fc1W = upKey;
            fc1B = upBiasKey;
            fc2W = downKey;
            fc2B = downBiasKey;
        }

        SDVariable fc1 = linearWithOptionalBias(sd, weights, "ffn_fc1_" + l, normed2, fc1W, fc1B, dtype);
        SDVariable act = geluTanh(sd, "ffn_gelu_" + l, fc1, dtype);
        SDVariable fc2 = linearWithOptionalBias(sd, weights, "ffn_fc2_" + l, act, fc2W, fc2B, dtype);
        return hidden.add("post_ffn_" + l, fc2);
    }

    @Override
    public Map<String, String> getTensorNamePatterns() {
        Map<String, String> names = new LinkedHashMap<>();
        names.put("v.patch_embd.weight", "v.patch_embd.weight");
        names.put("v.patch_embd.bias", "v.patch_embd.bias");
        names.put("v.position_embd.weight", "v.position_embd.weight");
        names.put("v.post_ln.weight", "v.post_ln.weight");
        names.put("v.post_ln.bias", "v.post_ln.bias");
        for (String key : new String[]{
                "ln1", "attn_q", "attn_k", "attn_v", "attn_out", "ds_ln", "ds_ffn_up", "ds_ffn_down"}) {
            names.put("v.vit_merger." + key + ".weight", "v.vit_merger." + key + ".weight");
            names.put("v.vit_merger." + key + ".bias", "v.vit_merger." + key + ".bias");
        }
        for (String key : new String[]{
                "ln1", "ln2", "attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"}) {
            names.put("v.blk.{layer}." + key + ".weight", "v.blk.{layer}." + key + ".weight");
            names.put("v.blk.{layer}." + key + ".bias", "v.blk.{layer}." + key + ".bias");
        }
        names.put("mm.input_norm.weight", "mm.input_norm.weight");
        names.put("mm.input_norm.bias", "mm.input_norm.bias");
        names.put("mm.up.weight", "mm.up.weight");
        names.put("mm.up.bias", "mm.up.bias");
        names.put("mm.down.weight", "mm.down.weight");
        names.put("mm.down.bias", "mm.down.bias");
        return names;
    }

    private static Map<String, INDArray> normalizeVisionWeights(Map<String, INDArray> weights,
                                                                VisionLayout c,
                                                                DataType dtype) {
        Map<String, INDArray> out = new LinkedHashMap<>(weights);

        // Flatten rank-4 patch_embd [hidden, 3, ps, ps] -> [hidden, 3*ps*ps]
        INDArray patchW = out.get("v.patch_embd.weight");
        if (patchW != null && patchW.rank() == 4) {
            long hidden = patchW.size(0);
            long cols = patchW.size(1) * patchW.size(2) * patchW.size(3);
            INDArray flat = patchW.reshape('c', hidden, cols).dup('c');
            if (flat.dataType() != dtype && flat.dataType().isFPType()) {
                INDArray cast = flat.castTo(dtype);
                flat.close();
                flat = cast;
            }
            out.put("v.patch_embd.weight", flat);
        }

        // Normalize position_embd to [numPositions, hidden] (GGUF stores [hidden, numPositions])
        INDArray posW = out.get("v.position_embd.weight");
        if (posW != null && posW.rank() == 2 && posW.size(0) == c.hidden && posW.size(1) != c.hidden) {
            out.put("v.position_embd.weight", posW.transpose().dup('c'));
        }

        return out;
    }

    private static void validateWeights(Map<String, INDArray> weights, VisionLayout c) {
        required(weights, "v.patch_embd.weight");
        required(weights, "v.position_embd.weight");
        required(weights, "mm.up.weight");
        required(weights, "mm.down.weight");
        for (int l = 0; l < c.layers; l++) {
            String p = "v.blk." + l + ".";
            required(weights, p + "ln1.weight");
            required(weights, p + "ln2.weight");
            required(weights, p + "attn_q.weight");
            required(weights, p + "attn_k.weight");
            required(weights, p + "attn_v.weight");
            required(weights, p + "attn_out.weight");
            required(weights, p + "ffn_up.weight");
            required(weights, p + "ffn_down.weight");
        }
    }

    private static SDVariable geluTanh(SameDiff sd, String name, SDVariable x, DataType dtype) {
        SDVariable xf = cast(x, DataType.FLOAT);
        SDVariable inner = xf.add(xf.mul(xf).mul(xf).mul(GELU_TANH_COEFF)).mul(SQRT_2_OVER_PI);
        SDVariable out = xf.mul(0.5f).mul(sd.math().tanh(inner).add(1.0f));
        return sd.identity(name, cast(out, dtype));
    }

    private static SDVariable layerNorm(SameDiff sd, String name, SDVariable x,
                                        SDVariable gain, SDVariable bias, double epsilon) {
        SDVariable f = cast(x, DataType.FLOAT);
        SDVariable g = cast(gain, DataType.FLOAT);
        SDVariable b = bias != null ? cast(bias, DataType.FLOAT) : null;
        SDVariable norm = sd.nn().fusedLayerNorm(name + "_fp32", f, g, b, epsilon);
        return sd.identity(name, cast(norm, x.dataType()));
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

    private static SDVariable optionalWeight(SameDiff sd, Map<String, INDArray> weights, String key) {
        if (!weights.containsKey(key)) {
            return null;
        }
        return weight(sd, weights, key);
    }

    private static INDArray required(Map<String, INDArray> weights, String key) {
        INDArray value = weights.get(key);
        if (value == null) {
            throw new IllegalArgumentException("Missing required MiniCPM-o 5.5 vision weight: " + key);
        }
        return value;
    }

    /**
     * Resolved MiniCPM-o 5.5 / MiniCPM-V 4.7 vision encoder hyperparameters.
     */
    public static final class VisionLayout {
        public final int layers;
        public final int hidden;
        public final int intermediate;
        public final int heads;
        public final int headDim;
        public final int patchSize;
        public final int insertLayerId;
        public final int posEmbSize;
        public final double layerNormEps;

        public VisionLayout(GGMLMetadata m) {
            Map<String, Object> raw = m != null && m.getRawMetadata() != null
                    ? m.getRawMetadata() : Map.of();
            this.layers = intMeta(raw, RAW_KEY_VISION_LAYERS, DEFAULT_LAYERS);
            this.hidden = intMeta(raw, RAW_KEY_VISION_HIDDEN, DEFAULT_HIDDEN);
            this.intermediate = intMeta(raw, RAW_KEY_VISION_INTERMEDIATE, DEFAULT_INTERMEDIATE);
            this.heads = intMeta(raw, RAW_KEY_VISION_HEADS, DEFAULT_HEADS);
            this.headDim = this.hidden / Math.max(this.heads, 1);
            this.patchSize = intMeta(raw, RAW_KEY_VISION_PATCH_SIZE, DEFAULT_PATCH_SIZE);
            this.insertLayerId = resolveInsertLayerId(raw, DEFAULT_INSERT_LAYER_ID);
            this.posEmbSize = intMeta(raw, RAW_KEY_POS_EMB_SIZE, DEFAULT_POS_EMB_SIZE);
            this.layerNormEps = doubleMeta(raw, RAW_KEY_VISION_LN_EPS, DEFAULT_LN_EPS);
        }

        private static int resolveInsertLayerId(Map<String, Object> raw, int defaultVal) {
            Object direct = raw.get(RAW_KEY_INSERT_LAYER_ID);
            if (direct instanceof Number) {
                return ((Number) direct).intValue();
            }
            Object waIdx = raw.get(RAW_KEY_VISION_WA_LAYER_INDEXES);
            if (waIdx instanceof List && !((List<?>) waIdx).isEmpty() && ((List<?>) waIdx).get(0) instanceof Number) {
                return ((Number) ((List<?>) waIdx).get(0)).intValue();
            }
            if (waIdx instanceof int[] && ((int[]) waIdx).length > 0) {
                return ((int[]) waIdx)[0];
            }
            if (waIdx instanceof long[] && ((long[]) waIdx).length > 0) {
                return (int) ((long[]) waIdx)[0];
            }
            return defaultVal;
        }

        private static int intMeta(Map<String, Object> raw, String key, int defaultVal) {
            Object v = raw.get(key);
            if (v instanceof Number) {
                return ((Number) v).intValue();
            }
            if (v instanceof String) {
                try {
                    return Integer.parseInt(((String) v).trim());
                } catch (NumberFormatException ignored) {
                    return defaultVal;
                }
            }
            return defaultVal;
        }

        private static double doubleMeta(Map<String, Object> raw, String key, double defaultVal) {
            Object v = raw.get(key);
            if (v instanceof Number) {
                return ((Number) v).doubleValue();
            }
            if (v instanceof String) {
                try {
                    return Double.parseDouble(((String) v).trim());
                } catch (NumberFormatException ignored) {
                    return defaultVal;
                }
            }
            return defaultVal;
        }
    }
}
