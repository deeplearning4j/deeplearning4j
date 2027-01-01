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

import org.eclipse.deeplearning4j.pipeline.PipelineLoader;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.MiniCpmO55AudioArchitecture;
import org.nd4j.ggml.architecture.MiniCpmO55VisionArchitecture;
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
 * SafeTensors architecture builder for {@code openbmb/MiniCPM-o-5_5} ({@code model_type = "minicpmo"},
 * {@code architectures = ["MiniCPMO"]}).
 *
 * <p>Reuses {@link Qwen35SafeTensorsBuilder} / {@code Qwen35MoeArchitecture} for the 40-layer hybrid
 * GDN + GQA + 256-expert MoE text trunk ({@code llm.model.*} / {@code llm.lm_head.weight}), and exposes:</p>
 * <ul>
 *   <li>{@link #buildVisionGraph(Map, Map, ConversionOptions)} for {@code vpm.*} + {@code resampler.mlp.0.*}
 *       via {@link MiniCpmO55VisionArchitecture} ({@code minicpmv4_7_vision} + 16x hierarchical merger);</li>
 *   <li>{@link #buildAudioGraph(Map, Map, ConversionOptions)} for {@code apm.*} + {@code audio_projection_layer.*}
 *       via {@link MiniCpmO55AudioArchitecture} ({@code MiniCPMWhisperEncoder} + ReLU MLP + {@code AvgPool1d});</li>
 *   <li>{@link #computeCanvasPositionIds(long[], int[][], int[][], long)} implementing MiniCPM-o 5.5's
 *       {@code mrope_mode = "canvas"} 3-D {@code [3, seqLen]} position IDs.</li>
 * </ul>
 */
public class MiniCpmO55SafeTensorsBuilder implements SafeTensorsArchitecture {

    private static final Set<String> SUPPORTED = Set.of(
            "minicpmo",
            "minicpmo_5_5",
            "minicpm-o-5_5",
            "MiniCPMO",
            "MiniCPMOForConditionalGeneration",
            "MiniCPMOForCausalLM"
    );

    private final Qwen35SafeTensorsBuilder textDelegate = new Qwen35SafeTensorsBuilder();

    @Override
    public String getName() {
        return "minicpmo";
    }

    @Override
    public Set<String> getSupportedArchitectures() {
        return SUPPORTED;
    }

    @Override
    public boolean canHandle(Map<String, Object> config) {
        if (config == null) {
            return false;
        }
        Object archField = config.get("architectures");
        if (archField instanceof List) {
            for (Object arch : (List<?>) archField) {
                if (arch == null) {
                    continue;
                }
                String norm = arch.toString().toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]", "");
                if (norm.startsWith("minicpmo")) {
                    return true;
                }
            }
        }
        Object modelType = config.get("model_type");
        if (modelType != null) {
            String mt = modelType.toString().toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]", "");
            if (mt.startsWith("minicpmo")) {
                return true;
            }
        }
        return false;
    }

    @Override
    public Map<String, String> getWeightNameMappings() {
        return textDelegate.getWeightNameMappings();
    }

    @Override
    public boolean shouldLoadTensor(String tensorName, Map<String, Object> config) {
        return textDelegate.shouldLoadTensor(tensorName, config);
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config) {
        return textDelegate.buildGraph(weights, config);
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               PipelineLoader.LoadConfig loadConfig) {
        return textDelegate.buildGraph(weights, config, loadConfig);
    }

    @Override
    public SameDiff buildGraphOwned(Map<String, INDArray> weights, Map<String, Object> config,
                                    PipelineLoader.LoadConfig loadConfig) {
        return textDelegate.buildGraphOwned(weights, config, loadConfig);
    }

    /**
     * Build the executable {@code minicpmv4_7_vision} + 16x merger vision graph from HuggingFace SafeTensors
     * weights ({@code vpm.*} and {@code resampler.mlp.0.*}).
     */
    public SameDiff buildVisionGraph(Map<String, INDArray> hfWeights, Map<String, Object> config,
                                     ConversionOptions options) {
        Map<String, Object> visionCfg = asMap(config != null ? config.get("vision_config") : null);
        int layers = getInt(visionCfg, "num_hidden_layers", 27);
        int hidden = getInt(visionCfg, "hidden_size", 1152);
        int inter = getInt(visionCfg, "intermediate_size", 4304);
        int heads = getInt(visionCfg, "num_attention_heads", 16);
        int patchSize = getInt(visionCfg, "patch_size", 14);
        int imageSize = getInt(visionCfg, "image_size", 980);
        int insertLayerId = getInt(visionCfg, "insert_layer_id", getInt(config, "insert_layer_id", 6));
        double lnEps = getDouble(visionCfg, "layer_norm_eps", 1e-6);

        Map<String, Object> rawMeta = new LinkedHashMap<>();
        rawMeta.put(MiniCpmO55VisionArchitecture.RAW_KEY_PROJECTOR_TYPE, "minicpmo5");
        rawMeta.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_LAYERS, layers);
        rawMeta.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_HIDDEN, hidden);
        rawMeta.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_INTERMEDIATE, inter);
        rawMeta.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_HEADS, heads);
        rawMeta.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_PATCH_SIZE, patchSize);
        rawMeta.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_IMAGE_SIZE, imageSize);
        rawMeta.put(MiniCpmO55VisionArchitecture.RAW_KEY_INSERT_LAYER_ID, insertLayerId);
        rawMeta.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_LN_EPS, lnEps);
        rawMeta.put(MiniCpmO55VisionArchitecture.RAW_KEY_POS_EMB_SIZE, imageSize / Math.max(patchSize, 1));

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("clip")
                .rawMetadata(rawMeta)
                .build();

        Map<String, INDArray> canonical = translateVisionWeights(hfWeights, layers);
        ConversionOptions effective = options != null ? options : ConversionOptions.forInference();
        return new MiniCpmO55VisionArchitecture().buildGraph(metadata, canonical, effective);
    }

    /**
     * Build the executable {@code MiniCPMWhisperEncoder} + {@code MultiModalProjector} + {@code AvgPool1d}
     * audio encoder graph from HuggingFace SafeTensors weights ({@code apm.*} and {@code audio_projection_layer.*}).
     */
    public SameDiff buildAudioGraph(Map<String, INDArray> hfWeights, Map<String, Object> config,
                                    ConversionOptions options) {
        Map<String, Object> audioCfg = asMap(config != null ? config.get("audio_config") : null);
        int layers = getInt(audioCfg, "encoder_layers", getInt(audioCfg, "num_hidden_layers", 24));
        int dModel = getInt(audioCfg, "d_model", 1024);
        int heads = getInt(audioCfg, "encoder_attention_heads", 16);
        int ffnDim = getInt(audioCfg, "encoder_ffn_dim", 4096);
        int nMel = getInt(audioCfg, "num_mel_bins", 80);
        int poolStep = getInt(config, "audio_pool_step", 5);

        Map<String, Object> rawMeta = new LinkedHashMap<>();
        rawMeta.put(MiniCpmO55AudioArchitecture.RAW_KEY_ENCODER_LAYERS, layers);
        rawMeta.put(MiniCpmO55AudioArchitecture.RAW_KEY_D_MODEL, dModel);
        rawMeta.put(MiniCpmO55AudioArchitecture.RAW_KEY_ENCODER_HEADS, heads);
        rawMeta.put(MiniCpmO55AudioArchitecture.RAW_KEY_ENCODER_FFN_DIM, ffnDim);
        rawMeta.put(MiniCpmO55AudioArchitecture.RAW_KEY_N_MEL, nMel);
        rawMeta.put(MiniCpmO55AudioArchitecture.RAW_KEY_AUDIO_POOL_STEP, poolStep);

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("whisper")
                .rawMetadata(rawMeta)
                .build();

        Map<String, INDArray> canonical = translateAudioWeights(hfWeights, layers);
        ConversionOptions effective = options != null ? options : ConversionOptions.forInference();
        return new MiniCpmO55AudioArchitecture().buildGraph(metadata, canonical, effective);
    }

    /**
     * Translate HuggingFace {@code vpm.*} and {@code resampler.mlp.0.*} tensors into
     * {@link MiniCpmO55VisionArchitecture}'s canonical GGUF tensor names.
     */
    public static Map<String, INDArray> translateVisionWeights(Map<String, INDArray> hfWeights, int numLayers) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        copyIfPresent(out, hfWeights, "v.patch_embd.weight", "vpm.embeddings.patch_embedding.weight");
        copyIfPresent(out, hfWeights, "v.patch_embd.bias", "vpm.embeddings.patch_embedding.bias");
        copyIfPresent(out, hfWeights, "v.position_embd.weight", "vpm.embeddings.position_embedding.weight");
        copyIfPresent(out, hfWeights, "v.post_ln.weight", "vpm.post_layernorm.weight");
        copyIfPresent(out, hfWeights, "v.post_ln.bias", "vpm.post_layernorm.bias");

        // Mid-ViT 2x2 window-attention spatial merger (supports both vpm.vit_merger.* and legacy vit_merger.*)
        copyAny(out, hfWeights, "v.vit_merger.ln1.weight",
                "vpm.vit_merger.layer_norm1.weight", "vit_merger.layer_norm1.weight");
        copyAny(out, hfWeights, "v.vit_merger.ln1.bias",
                "vpm.vit_merger.layer_norm1.bias", "vit_merger.layer_norm1.bias");
        copyAny(out, hfWeights, "v.vit_merger.attn_q.weight",
                "vpm.vit_merger.self_attn.q_proj.weight", "vit_merger.self_attn.q_proj.weight");
        copyAny(out, hfWeights, "v.vit_merger.attn_q.bias",
                "vpm.vit_merger.self_attn.q_proj.bias", "vit_merger.self_attn.q_proj.bias");
        copyAny(out, hfWeights, "v.vit_merger.attn_k.weight",
                "vpm.vit_merger.self_attn.k_proj.weight", "vit_merger.self_attn.k_proj.weight");
        copyAny(out, hfWeights, "v.vit_merger.attn_k.bias",
                "vpm.vit_merger.self_attn.k_proj.bias", "vit_merger.self_attn.k_proj.bias");
        copyAny(out, hfWeights, "v.vit_merger.attn_v.weight",
                "vpm.vit_merger.self_attn.v_proj.weight", "vit_merger.self_attn.v_proj.weight");
        copyAny(out, hfWeights, "v.vit_merger.attn_v.bias",
                "vpm.vit_merger.self_attn.v_proj.bias", "vit_merger.self_attn.v_proj.bias");
        copyAny(out, hfWeights, "v.vit_merger.attn_out.weight",
                "vpm.vit_merger.self_attn.out_proj.weight", "vit_merger.self_attn.out_proj.weight");
        copyAny(out, hfWeights, "v.vit_merger.attn_out.bias",
                "vpm.vit_merger.self_attn.out_proj.bias", "vit_merger.self_attn.out_proj.bias");
        copyAny(out, hfWeights, "v.vit_merger.ds_ln.weight",
                "vpm.vit_merger.pre_norm.weight", "vit_merger.pre_norm.weight");
        copyAny(out, hfWeights, "v.vit_merger.ds_ln.bias",
                "vpm.vit_merger.pre_norm.bias", "vit_merger.pre_norm.bias");
        copyAny(out, hfWeights, "v.vit_merger.ds_ffn_up.weight",
                "vpm.vit_merger.linear_1.weight", "vit_merger.linear_1.weight");
        copyAny(out, hfWeights, "v.vit_merger.ds_ffn_up.bias",
                "vpm.vit_merger.linear_1.bias", "vit_merger.linear_1.bias");
        copyAny(out, hfWeights, "v.vit_merger.ds_ffn_down.weight",
                "vpm.vit_merger.linear_2.weight", "vit_merger.linear_2.weight");
        copyAny(out, hfWeights, "v.vit_merger.ds_ffn_down.bias",
                "vpm.vit_merger.linear_2.bias", "vit_merger.linear_2.bias");

        // ViT layers
        for (int i = 0; i < numLayers; i++) {
            String src = "vpm.encoder.layers." + i + ".";
            String dst = "v.blk." + i + ".";
            copyIfPresent(out, hfWeights, dst + "ln1.weight", src + "layer_norm1.weight");
            copyIfPresent(out, hfWeights, dst + "ln1.bias", src + "layer_norm1.bias");
            copyIfPresent(out, hfWeights, dst + "ln2.weight", src + "layer_norm2.weight");
            copyIfPresent(out, hfWeights, dst + "ln2.bias", src + "layer_norm2.bias");
            copyIfPresent(out, hfWeights, dst + "attn_q.weight", src + "self_attn.q_proj.weight");
            copyIfPresent(out, hfWeights, dst + "attn_q.bias", src + "self_attn.q_proj.bias");
            copyIfPresent(out, hfWeights, dst + "attn_k.weight", src + "self_attn.k_proj.weight");
            copyIfPresent(out, hfWeights, dst + "attn_k.bias", src + "self_attn.k_proj.bias");
            copyIfPresent(out, hfWeights, dst + "attn_v.weight", src + "self_attn.v_proj.weight");
            copyIfPresent(out, hfWeights, dst + "attn_v.bias", src + "self_attn.v_proj.bias");
            copyIfPresent(out, hfWeights, dst + "attn_out.weight", src + "self_attn.out_proj.weight");
            copyIfPresent(out, hfWeights, dst + "attn_out.bias", src + "self_attn.out_proj.bias");
            copyIfPresent(out, hfWeights, dst + "ffn_up.weight", src + "mlp.fc1.weight");
            copyIfPresent(out, hfWeights, dst + "ffn_up.bias", src + "mlp.fc1.bias");
            copyIfPresent(out, hfWeights, dst + "ffn_down.weight", src + "mlp.fc2.weight");
            copyIfPresent(out, hfWeights, dst + "ffn_down.bias", src + "mlp.fc2.bias");
        }

        // Final 2x2 merger / resampler projector (supports both linear_1/linear_2 and legacy mlp.0/mlp.2)
        copyAny(out, hfWeights, "mm.input_norm.weight", "resampler.mlp.0.pre_norm.weight");
        copyAny(out, hfWeights, "mm.input_norm.bias", "resampler.mlp.0.pre_norm.bias");
        copyAny(out, hfWeights, "mm.up.weight",
                "resampler.mlp.0.linear_1.weight", "resampler.mlp.0.mlp.0.weight");
        copyAny(out, hfWeights, "mm.up.bias",
                "resampler.mlp.0.linear_1.bias", "resampler.mlp.0.mlp.0.bias");
        copyAny(out, hfWeights, "mm.down.weight",
                "resampler.mlp.0.linear_2.weight", "resampler.mlp.0.mlp.2.weight");
        copyAny(out, hfWeights, "mm.down.bias",
                "resampler.mlp.0.linear_2.bias", "resampler.mlp.0.mlp.2.bias");

        return out;
    }

    /**
     * Translate HuggingFace {@code apm.*} and {@code audio_projection_layer.*} tensors into
     * {@link MiniCpmO55AudioArchitecture}'s canonical tensor names.
     */
    public static Map<String, INDArray> translateAudioWeights(Map<String, INDArray> hfWeights, int numLayers) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        copyIfPresent(out, hfWeights, "encoder.conv1.weight", "apm.conv1.weight");
        copyIfPresent(out, hfWeights, "encoder.conv1.bias", "apm.conv1.bias");
        copyIfPresent(out, hfWeights, "encoder.conv2.weight", "apm.conv2.weight");
        copyIfPresent(out, hfWeights, "encoder.conv2.bias", "apm.conv2.bias");
        copyIfPresent(out, hfWeights, "encoder.positional_embedding", "apm.embed_positions.weight");
        copyIfPresent(out, hfWeights, "encoder.ln_post.weight", "apm.layer_norm.weight");
        copyIfPresent(out, hfWeights, "encoder.ln_post.bias", "apm.layer_norm.bias");

        for (int i = 0; i < numLayers; i++) {
            String src = "apm.layers." + i + ".";
            String dst = "encoder.blocks." + i + ".";
            copyIfPresent(out, hfWeights, dst + "attn_ln.weight", src + "self_attn_layer_norm.weight");
            copyIfPresent(out, hfWeights, dst + "attn_ln.bias", src + "self_attn_layer_norm.bias");
            copyIfPresent(out, hfWeights, dst + "attn.query.weight", src + "self_attn.q_proj.weight");
            copyIfPresent(out, hfWeights, dst + "attn.query.bias", src + "self_attn.q_proj.bias");
            copyIfPresent(out, hfWeights, dst + "attn.key.weight", src + "self_attn.k_proj.weight");
            copyIfPresent(out, hfWeights, dst + "attn.key.bias", src + "self_attn.k_proj.bias");
            copyIfPresent(out, hfWeights, dst + "attn.value.weight", src + "self_attn.v_proj.weight");
            copyIfPresent(out, hfWeights, dst + "attn.value.bias", src + "self_attn.v_proj.bias");
            copyIfPresent(out, hfWeights, dst + "attn.out.weight", src + "self_attn.out_proj.weight");
            copyIfPresent(out, hfWeights, dst + "attn.out.bias", src + "self_attn.out_proj.bias");
            copyIfPresent(out, hfWeights, dst + "mlp_ln.weight", src + "final_layer_norm.weight");
            copyIfPresent(out, hfWeights, dst + "mlp_ln.bias", src + "final_layer_norm.bias");
            copyIfPresent(out, hfWeights, dst + "mlp.0.weight", src + "fc1.weight");
            copyIfPresent(out, hfWeights, dst + "mlp.0.bias", src + "fc1.bias");
            copyIfPresent(out, hfWeights, dst + "mlp.2.weight", src + "fc2.weight");
            copyIfPresent(out, hfWeights, dst + "mlp.2.bias", src + "fc2.bias");
        }

        copyIfPresent(out, hfWeights, "audio_projection_layer.linear1.weight", "audio_projection_layer.linear1.weight");
        copyIfPresent(out, hfWeights, "audio_projection_layer.linear1.bias", "audio_projection_layer.linear1.bias");
        copyIfPresent(out, hfWeights, "audio_projection_layer.linear2.weight", "audio_projection_layer.linear2.weight");
        copyIfPresent(out, hfWeights, "audio_projection_layer.linear2.bias", "audio_projection_layer.linear2.bias");
        return out;
    }

    /**
     * Compute MiniCPM-o 5.5 {@code mrope_mode = "canvas"} 3-D MRoPE position IDs ({@code [3, seqLen]}:
     * temporal, height, width) matching {@code mrope_canvas.py}.
     *
     * <p>Non-image tokens advance linearly {@code (p, p, p)}; each image span {@code [start, end)} with
     * post-merger grid {@code (gridH, gridW)} receives constant temporal coordinate {@code base} and 2-D
     * spatial coordinates {@code (base + row, base + col)}, advancing the stream cursor to
     * {@code base + max(gridH, gridW)}.</p>
     */
    public static INDArray computeCanvasPositionIds(long[] inputIds,
                                                    int[][] imageBounds,
                                                    int[][] llmGridSizes,
                                                    long startPos) {
        int seqLen = inputIds != null ? inputIds.length : 0;
        long[] posT = new long[seqLen];
        long[] posH = new long[seqLen];
        long[] posW = new long[seqLen];

        int numImages = (imageBounds != null && llmGridSizes != null)
                ? Math.min(imageBounds.length, llmGridSizes.length) : 0;
        long cursor = startPos;
        int idx = 0;
        int imgIdx = 0;

        while (idx < seqLen) {
            if (imgIdx < numImages && idx == imageBounds[imgIdx][0]) {
                int start = imageBounds[imgIdx][0];
                int end = Math.min(seqLen, imageBounds[imgIdx][1]);
                int gridH = Math.max(1, llmGridSizes[imgIdx][0]);
                int gridW = Math.max(1, llmGridSizes[imgIdx][1]);
                long base = cursor;
                int spanLen = end - start;
                for (int k = 0; k < spanLen; k++) {
                    int r = Math.min(gridH - 1, k / gridW);
                    int c = k % gridW;
                    posT[start + k] = base;
                    posH[start + k] = base + r;
                    posW[start + k] = base + c;
                }
                cursor = base + Math.max(gridH, gridW);
                idx = end;
                imgIdx++;
            } else {
                posT[idx] = cursor;
                posH[idx] = cursor;
                posW[idx] = cursor;
                cursor++;
                idx++;
            }
        }

        long[][] stacked = new long[][]{posT, posH, posW};
        return Nd4j.createFromArray(stacked).castTo(DataType.INT64);
    }

    /**
     * Check whether a MiniCPM-o config enables {@code mrope_mode = "canvas"}.
     */
    public static boolean usesCanvasMRoPE(Map<String, Object> config) {
        if (config == null) {
            return false;
        }
        Object mode = config.get("mrope_mode");
        return mode != null && "canvas".equalsIgnoreCase(mode.toString().trim());
    }

    private static void copyIfPresent(Map<String, INDArray> dst, Map<String, INDArray> src,
                                      String dstKey, String srcKey) {
        INDArray arr = src.get(srcKey);
        if (arr != null) {
            dst.put(dstKey, arr);
        }
    }

    private static void copyAny(Map<String, INDArray> dst, Map<String, INDArray> src,
                                String dstKey, String... candidates) {
        for (String c : candidates) {
            INDArray arr = src.get(c);
            if (arr != null) {
                dst.put(dstKey, arr);
                return;
            }
        }
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> asMap(Object obj) {
        return obj instanceof Map ? (Map<String, Object>) obj : null;
    }

    private static int getInt(Map<String, Object> map, String key, int defaultVal) {
        if (map == null || !map.containsKey(key) || map.get(key) == null) {
            return defaultVal;
        }
        Object v = map.get(key);
        if (v instanceof Number) {
            return ((Number) v).intValue();
        }
        try {
            return Integer.parseInt(v.toString().trim());
        } catch (NumberFormatException ignored) {
            return defaultVal;
        }
    }

    private static double getDouble(Map<String, Object> map, String key, double defaultVal) {
        if (map == null || !map.containsKey(key) || map.get(key) == null) {
            return defaultVal;
        }
        Object v = map.get(key);
        if (v instanceof Number) {
            return ((Number) v).doubleValue();
        }
        try {
            return Double.parseDouble(v.toString().trim());
        } catch (NumberFormatException ignored) {
            return defaultVal;
        }
    }
}
