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
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.MuseGlimmerArchitecture;
import org.nd4j.ggml.architecture.MuseGlimmerVisionArchitecture;
import org.nd4j.ggml.architecture.QuantizedLinear;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.common.config.ND4JInferenceWeightDataType;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.IntConsumer;
import java.util.stream.IntStream;

/**
 * SafeTensors architecture builder for Meta Muse Glimmer 1.0 / 1.5 models
 * ({@code meta-models/Muse-Glimmer-1.5-30B}, {@code Muse-Glimmer-1.5-30B-NVFP4},
 * {@code Muse-Glimmer-1.5-30B-INT4}, {@code Muse-Glimmer-30B}).
 *
 * <p>Translates HuggingFace {@code config.json} and SafeTensors weights into the canonical
 * {@link MuseGlimmerArchitecture} layout and delegates graph construction to it. Supports:</p>
 * <ul>
 *   <li>Dense BF16 / FP16 / FP32 checkpoints ({@code meta-models/Muse-Glimmer-1.5-30B}, {@code Muse-Glimmer-30B});</li>
 *   <li>NVIDIA ModelOpt NVFP4 checkpoints ({@code meta-models/Muse-Glimmer-1.5-30B-NVFP4}):
 *       linear projections stay natively packed via {@code modelopt_nvfp4_linear}
 *       ({@code weight} + {@code weight_scale} + {@code weight_scale_2}), while NVFP4
 *       {@code embed_tokens} is strip-dequantized for {@code sd.gather};</li>
 *   <li>Fractional Q4 INT4 checkpoints ({@code meta-models/Muse-Glimmer-1.5-30B-INT4}):
 *       {@code weight_packed} (U8) + {@code weight_scale} (F16) + {@code weight_offset} (F16)
 *       strip-dequantized bit-exact via {@code (q + weight_offset) * weight_scale};</li>
 *   <li>{@code compressed-tensors} NVFP4 and FP8 ({@code weight_scale_inv} / {@code weight_scale}) checkpoints.</li>
 * </ul>
 *
 * <p>Per-layer norms ({@code input_layernorm}, {@code post_attention_layernorm},
 * {@code pre_feedforward_layernorm}, {@code post_feedforward_layernorm}) are 0-centered in HF
 * ({@code MuseGlimmerTextCenteredRMSNorm}) and have {@code +1.0} folded here, whereas the final
 * {@code norm.weight} is unshifted ({@code MuseGlimmerRMSNorm}). Q/K weights stay in HuggingFace's
 * split-half ({@code rotate_half}) layout by setting {@link MuseGlimmerArchitecture#RAW_KEY_ROPE_TYPE}
 * to {@link FusedRoPE#ROPE_TYPE_STANDARD} (0), avoiding any weight permutation on quantized checkpoints.</p>
 */
@Slf4j
public class MuseGlimmerSafeTensorsBuilder implements SafeTensorsArchitecture {

    private static final float[] E2M1_LUT = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    private static final float[] E4M3_MAGNITUDE = new float[128];

    static {
        for (int code = 0; code < 127; code++) {
            int exponent = code >>> 3;
            int mantissa = code & 7;
            E4M3_MAGNITUDE[code] = exponent == 0
                    ? Math.scalb((float) mantissa, -9)
                    : Math.scalb(1.0f + mantissa / 8.0f, exponent - 7);
        }
        E4M3_MAGNITUDE[127] = Float.NaN;
    }

    private static final Set<String> SUPPORTED = Set.of(
            "muse_glimmer",
            "muse_glimmer_text",
            "muse-glimmer",
            "MuseGlimmerForConditionalGeneration",
            "MuseGlimmerForCausalLM",
            "MuseGlimmerTextModel"
    );

    @Override
    public String getName() {
        return "muse_glimmer";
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
        if (archField instanceof List<?>) {
            for (Object arch : (List<?>) archField) {
                if (arch == null) {
                    continue;
                }
                String norm = arch.toString().toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]", "");
                if (norm.startsWith("museglimmer")) {
                    return true;
                }
            }
        }
        Object modelType = config.get("model_type");
        if (modelType != null) {
            String mt = modelType.toString().toLowerCase(Locale.ROOT);
            if (mt.startsWith("muse_glimmer") || mt.startsWith("muse-glimmer")) {
                return true;
            }
        }
        return false;
    }

    @Override
    public boolean shouldLoadTensor(String tensorName, Map<String, Object> config) {
        if (tensorName == null) {
            return false;
        }
        // Skip vision tower/adapter/projection weights and activation/KV scales unused by the text decoder.
        return !tensorName.startsWith("model.vision_tower.")
                && !tensorName.startsWith("vision_tower.")
                && !tensorName.startsWith("model.vision_adapter.")
                && !tensorName.startsWith("vision_adapter.")
                && !tensorName.startsWith("model.vision_projection.")
                && !tensorName.startsWith("vision_projection.")
                && !tensorName.endsWith(".input_scale")
                && !tensorName.endsWith(".input_global_scale")
                && !tensorName.endsWith(".k_scale")
                && !tensorName.endsWith(".v_scale");
    }

    @Override
    public boolean hasVisionEncoder(Map<String, Object> config) {
        return config != null && asMap(config.get("vision_config")) != null;
    }

    @Override
    public boolean shouldLoadVisionTensor(String tensorName, Map<String, Object> config) {
        if (tensorName == null) {
            return false;
        }
        boolean isVision = tensorName.startsWith("model.vision_tower.")
                || tensorName.startsWith("vision_tower.")
                || tensorName.startsWith("model.vision_adapter.")
                || tensorName.startsWith("vision_adapter.")
                || tensorName.startsWith("model.vision_projection.")
                || tensorName.startsWith("vision_projection.");
        return isVision
                && !tensorName.endsWith(".input_scale")
                && !tensorName.endsWith(".input_global_scale");
    }

    @Override
    public SameDiff buildVisionGraph(Map<String, INDArray> weights, Map<String, Object> config,
                                     PipelineLoader.LoadConfig loadConfig) {
        return buildVisionGraphWithOwnership(weights, config, loadConfig, false);
    }

    @Override
    public SameDiff buildVisionGraphOwned(Map<String, INDArray> weights, Map<String, Object> config,
                                          PipelineLoader.LoadConfig loadConfig) {
        return buildVisionGraphWithOwnership(weights, config, loadConfig, true);
    }

    private SameDiff buildVisionGraphWithOwnership(Map<String, INDArray> weights, Map<String, Object> config,
                                                   PipelineLoader.LoadConfig loadConfig,
                                                   boolean releaseConsumedWeights) {
        Map<String, Object> visionCfg = extractVisionConfig(config);
        DataType targetDtype = resolveTargetDataType(loadConfig, config, visionCfg);
        ConversionOptions options = ConversionOptions.forInference();
        options.setTargetDataType(targetDtype);
        options.setReleaseConsumedWeights(releaseConsumedWeights);
        return buildVisionGraph(weights, config, options);
    }

    /**
     * Build an executable Muse Glimmer vision encoder + multimodal adapter/projection SameDiff graph
     * from HuggingFace SafeTensors weights and {@code config.json}.
     *
     * <p>Supports dense BF16/FP16/FP32, mixed FP8 + NVFP4 ({@code Muse-Glimmer-1.5-30B-NVFP4}),
     * and mixed {@code int4_affine} + {@code int8_symmetric} ({@code Muse-Glimmer-1.5-30B-INT4})
     * vision checkpoints.</p>
     */
    public SameDiff buildVisionGraph(Map<String, INDArray> weights, Map<String, Object> config,
                                     ConversionOptions options) {
        Map<String, Object> visionCfg = extractVisionConfig(config);
        Map<String, Object> textCfg = extractTextConfig(config);
        GGMLMetadata metadata = buildSyntheticVisionMetadata(config, visionCfg, textCfg);
        ConversionOptions effectiveOptions = options != null ? options : ConversionOptions.forInference();
        DataType targetDtype = effectiveOptions.getTargetDataType();

        long[] fp8BlockSize = parseFp8BlockSize(config, visionCfg);
        int fractionalQ4GroupSize = parseFractionalQ4GroupSize(config, visionCfg);

        Map<String, INDArray> canonical = translateVisionWeights(
                weights, visionCfg, metadata, fp8BlockSize, fractionalQ4GroupSize,
                targetDtype, effectiveOptions.isReleaseConsumedWeights());

        return new MuseGlimmerVisionArchitecture().buildGraph(metadata, canonical, effectiveOptions);
    }

    /**
     * Build the full multimodal graph suite ({@code language_model}, {@code embed_tokens},
     * {@code decoder_inputs_embeds}, and when {@code vision_config} is present {@code vision_encoder})
     * from a single SafeTensors weight map and {@code config.json}.
     */
    public Map<String, SameDiff> buildMultimodalGraphs(Map<String, INDArray> weights,
                                                       Map<String, Object> config,
                                                       ConversionOptions options) {
        ConversionOptions effectiveOptions = options != null ? options : ConversionOptions.forInference();
        Map<String, Object> textCfg = extractTextConfig(config);
        GGMLMetadata textMeta = buildSyntheticMetadata(config, textCfg);
        long[] fp8BlockSize = parseFp8BlockSize(config, textCfg);
        int fractionalQ4GroupSize = parseFractionalQ4GroupSize(config, textCfg);
        Map<String, INDArray> canonicalText = translateWeights(
                weights, textCfg, textMeta, fp8BlockSize, fractionalQ4GroupSize,
                effectiveOptions.getTargetDataType(), false);

        MuseGlimmerArchitecture textArch = new MuseGlimmerArchitecture();
        Map<String, SameDiff> graphs = new LinkedHashMap<>();
        graphs.put("language_model", textArch.buildGraph(textMeta, canonicalText, effectiveOptions));
        graphs.put("embed_tokens", textArch.buildEmbedTokensGraph(textMeta, canonicalText, effectiveOptions));
        graphs.put("decoder_inputs_embeds",
                textArch.buildDecoderGraphWithInputsEmbeds(textMeta, canonicalText, effectiveOptions));
        if (hasVisionEncoder(config)) {
            graphs.put("vision_encoder", buildVisionGraph(weights, config, effectiveOptions));
        }
        return graphs;
    }

    /**
     * Build synthetic {@link GGMLMetadata} for {@link MuseGlimmerVisionArchitecture} from a
     * HuggingFace Muse Glimmer {@code config.json}.
     */
    public static GGMLMetadata buildSyntheticVisionMetadata(Map<String, Object> rootConfig,
                                                            Map<String, Object> visionCfg,
                                                            Map<String, Object> textCfg) {
        int numLayers = getInt(visionCfg, "num_hidden_layers", 50);
        int hiddenSize = getInt(visionCfg, "hidden_size", 1536);
        int intermediateSize = getInt(visionCfg, "intermediate_size", 8960);
        int numHeads = getInt(visionCfg, "num_attention_heads", 16);
        int patchSize = getInt(visionCfg, "patch_size", 14);
        int patchTemporal = getInt(visionCfg, "patch_temporal", 2);
        int mergeSize = getInt(visionCfg, "merge_size", 2);
        int posEmbHeight = getInt(visionCfg, "pos_emb_height", 32);
        int posEmbWidth = getInt(visionCfg, "pos_emb_width", 32);
        double lnEps = getDouble(visionCfg, "layer_norm_eps", 1e-5);
        double ropeTheta = getDouble(visionCfg, "rope_theta", 10_000.0);
        boolean useIj = getBoolean(visionCfg, "use_ij_pos_encoding", true);
        double perceptionNormEps = getDouble(textCfg, "rms_norm_eps", 1e-5);

        Map<String, Object> raw = new HashMap<>();
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_HAS_VISION_ENCODER, Boolean.TRUE);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_PROJECTOR_TYPE,
                useIj ? MuseGlimmerVisionArchitecture.PROJECTOR_TYPE_V1_5
                        : MuseGlimmerVisionArchitecture.PROJECTOR_TYPE_V1);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_EMBEDDING_LENGTH, hiddenSize);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_BLOCK_COUNT, numLayers);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_FFN_LENGTH, intermediateSize);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_HEAD_COUNT, numHeads);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_LN_EPS, lnEps);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_PATCH_SIZE, patchSize);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_SPATIAL_MERGE_SIZE, mergeSize);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_ROPE_FREQ_BASE, ropeTheta);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_PATCH_TEMPORAL, patchTemporal);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_POS_EMB_HEIGHT, posEmbHeight);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_POS_EMB_WIDTH, posEmbWidth);
        // HF SafeTensors stores q_proj/k_proj in split-half RoPE layout (ropeType=0).
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_ROPE_TYPE, 0);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_USE_IJ_POS_ENCODING, useIj);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_APPLY_PERCEPTION_NORM, Boolean.TRUE);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_PERCEPTION_NORM_EPS, perceptionNormEps);

        List<String> layerTypes = getStringList(visionCfg, "layer_types");
        if (layerTypes.size() == numLayers) {
            raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_LAYER_TYPES, layerTypes);
        }

        return GGMLMetadata.builder()
                .architecture("muse-glimmer-vision")
                .numLayers(numLayers)
                .hiddenSize(hiddenSize)
                .intermediateSize(intermediateSize)
                .numAttentionHeads(numHeads)
                .numKVHeads(numHeads)
                .layerNormEpsilon((float) lnEps)
                .ropeFreqBase((float) ropeTheta)
                .rawMetadata(raw)
                .build();
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config) {
        return buildGraph(weights, config, (PipelineLoader.LoadConfig) null);
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               PipelineLoader.LoadConfig loadConfig) {
        return buildGraphWithOwnership(weights, config, loadConfig, false);
    }

    @Override
    public SameDiff buildGraphOwned(Map<String, INDArray> weights, Map<String, Object> config,
                                    PipelineLoader.LoadConfig loadConfig) {
        return buildGraphWithOwnership(weights, config, loadConfig, true);
    }

    private SameDiff buildGraphWithOwnership(Map<String, INDArray> weights, Map<String, Object> config,
                                             PipelineLoader.LoadConfig loadConfig,
                                             boolean releaseConsumedWeights) {
        Map<String, Object> textCfg = extractTextConfig(config);
        DataType targetDtype = resolveTargetDataType(loadConfig, config, textCfg);
        ConversionOptions options = ConversionOptions.forInference();
        options.setTargetDataType(targetDtype);
        options.setReleaseConsumedWeights(releaseConsumedWeights);
        return buildGraph(weights, config, options);
    }

    /**
     * Build an executable Muse Glimmer SameDiff graph with explicit {@link ConversionOptions}.
     */
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               ConversionOptions options) {
        Map<String, Object> textCfg = extractTextConfig(config);
        GGMLMetadata metadata = buildSyntheticMetadata(config, textCfg);
        ConversionOptions effectiveOptions = options != null ? options : ConversionOptions.forInference();
        DataType targetDtype = effectiveOptions.getTargetDataType();

        long[] fp8BlockSize = parseFp8BlockSize(config, textCfg);
        int fractionalQ4GroupSize = parseFractionalQ4GroupSize(config, textCfg);

        Map<String, INDArray> canonical = translateWeights(
                weights, textCfg, metadata, fp8BlockSize, fractionalQ4GroupSize,
                targetDtype, effectiveOptions.isReleaseConsumedWeights());

        return new MuseGlimmerArchitecture().buildGraph(metadata, canonical, effectiveOptions);
    }

    /**
     * Build synthetic {@link GGMLMetadata} from a HuggingFace Muse Glimmer {@code config.json}.
     */
    public static GGMLMetadata buildSyntheticMetadata(Map<String, Object> rootConfig,
                                                      Map<String, Object> textCfg) {
        int numLayers = getInt(textCfg, "num_hidden_layers", 52);
        int hiddenSize = getInt(textCfg, "hidden_size", 6656);
        int intermediateSize = getInt(textCfg, "intermediate_size", 19968);
        int numHeads = getInt(textCfg, "num_attention_heads", 32);
        int numKvHeads = getInt(textCfg, "num_key_value_heads", 2);
        int headDim = getInt(textCfg, "head_dim", hiddenSize / Math.max(numHeads, 1));
        int vocabSize = getInt(textCfg, "vocab_size", 202048);
        int maxPos = getInt(textCfg, "max_position_embeddings", 1048576);
        double rmsEps = getDouble(textCfg, "rms_norm_eps", 1e-5);
        double postNormEps = getDouble(textCfg, "post_norm_eps", 1e-8);
        double qkScaleFactor = getDouble(textCfg, "qk_scale_factor", 3.87);
        double defaultOutputMult = 1.0 / Math.sqrt(hiddenSize / 256.0);
        double outputMultiplier = getDouble(textCfg, "output_multiplier", defaultOutputMult);
        double finalSoftcap = getDouble(textCfg, "final_logit_softcapping", 20.0);
        int slidingWindow = getInt(textCfg, "sliding_window", 2048);

        Map<String, Object> ropeParams = asMap(textCfg.get("rope_parameters"));
        double ropeTheta = ropeParams != null
                ? getDouble(ropeParams, "rope_theta", getDouble(textCfg, "rope_theta", 500_000.0))
                : getDouble(textCfg, "rope_theta", 500_000.0);

        List<String> layerTypes = getStringList(textCfg, "layer_types");
        boolean[] swaPattern = new boolean[numLayers];
        if (layerTypes.size() == numLayers) {
            for (int i = 0; i < numLayers; i++) {
                swaPattern[i] = "sliding_attention".equalsIgnoreCase(layerTypes.get(i));
            }
        } else {
            layerTypes = new ArrayList<>(numLayers);
            for (int i = 0; i < numLayers; i++) {
                boolean sliding = ((numLayers - 1 - i) % 4) != 0;
                swaPattern[i] = sliding;
                layerTypes.add(sliding ? "sliding_attention" : "full_attention");
            }
        }

        List<Double> rawLayerTheta = getDoubleList(textCfg, "layer_rope_theta");
        double[] layerRopeTheta = new double[numLayers];
        if (rawLayerTheta.size() == numLayers) {
            for (int i = 0; i < numLayers; i++) {
                layerRopeTheta[i] = rawLayerTheta.get(i);
            }
        } else {
            for (int i = 0; i < numLayers; i++) {
                layerRopeTheta[i] = swaPattern[i] ? ropeTheta : 0.0;
            }
        }

        Map<String, Object> rawMetadata = new HashMap<>();
        rawMetadata.put("muse-glimmer.attention.layer_norm_rms_epsilon", rmsEps);
        rawMetadata.put(MuseGlimmerArchitecture.RAW_KEY_POST_NORM_EPS, postNormEps);
        rawMetadata.put(MuseGlimmerArchitecture.RAW_KEY_QK_SCALE_FACTOR, qkScaleFactor);
        rawMetadata.put(MuseGlimmerArchitecture.RAW_KEY_LOGIT_SCALE, outputMultiplier);
        rawMetadata.put(MuseGlimmerArchitecture.RAW_KEY_FINAL_LOGIT_SOFTCAP, finalSoftcap);
        rawMetadata.put(MuseGlimmerArchitecture.RAW_KEY_SLIDING_WINDOW, slidingWindow);
        rawMetadata.put(MuseGlimmerArchitecture.RAW_KEY_SLIDING_WINDOW_PATTERN, swaPattern);
        rawMetadata.put(MuseGlimmerArchitecture.RAW_KEY_ROPE_FREQ_BASE_SWA, ropeTheta);
        rawMetadata.put(MuseGlimmerArchitecture.RAW_KEY_ROPE_LAYER_THETA, layerRopeTheta);
        // HuggingFace checkpoints store Q/K in split-half (rotate_half) order = FusedRoPE type 0.
        rawMetadata.put(MuseGlimmerArchitecture.RAW_KEY_ROPE_TYPE, FusedRoPE.ROPE_TYPE_STANDARD);

        return GGMLMetadata.builder()
                .architecture("muse-glimmer")
                .numLayers(numLayers)
                .hiddenSize(hiddenSize)
                .intermediateSize(intermediateSize)
                .numAttentionHeads(numHeads)
                .numKVHeads(numKvHeads)
                .attentionKeyLength(headDim)
                .attentionValueLength(headDim)
                .vocabSize(vocabSize)
                .contextLength(maxPos)
                .layerNormEpsilon((float) rmsEps)
                .ropeFreqBase((float) ropeTheta)
                .ropeDimensionCount(headDim)
                .ropeType(FusedRoPE.ROPE_TYPE_STANDARD)
                .layerTypes(layerTypes)
                .fullAttentionInterval(4)
                .rawMetadata(rawMetadata)
                .build();
    }

    /**
     * Translate HuggingFace Muse Glimmer weights to canonical GGUF-keyed weights consumed by
     * {@link MuseGlimmerArchitecture}.
     */
    public static Map<String, INDArray> translateWeights(Map<String, INDArray> hfWeights,
                                                         Map<String, Object> textCfg,
                                                         GGMLMetadata metadata,
                                                         long[] fp8BlockSize,
                                                         int fractionalQ4GroupSize,
                                                         DataType targetDtype,
                                                         boolean releaseConsumedWeights) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        String lmPrefix = detectLanguageModelPrefix(hfWeights);

        // Embeddings (dequantize NVFP4 or fractional_q4 embed_tokens so sd.gather runs densely).
        INDArray embed = resolveEmbedding(hfWeights, lmPrefix + "embed_tokens",
                fractionalQ4GroupSize, targetDtype, releaseConsumedWeights);
        if (embed == null && !lmPrefix.equals("model.")) {
            embed = resolveEmbedding(hfWeights, "model.embed_tokens",
                    fractionalQ4GroupSize, targetDtype, releaseConsumedWeights);
        }
        if (embed != null) {
            out.put("token_embd.weight", embed);
        }

        // LM head (untied by default in Muse Glimmer).
        putLinearAny(out, hfWeights, "output.weight", fp8BlockSize, fractionalQ4GroupSize,
                targetDtype, releaseConsumedWeights,
                "lm_head", "language_model.lm_head", lmPrefix + "lm_head");

        // Final norm: MuseGlimmerRMSNorm uses direct weight (NO +1.0 shift).
        putRmsNormDirectAny(out, hfWeights, "output_norm.weight",
                lmPrefix + "norm.weight", "model.norm.weight");

        int numLayers = metadata.getNumLayers();
        int headDim = metadata.getAttentionKeyLength();
        float qkScaleFactor = (float) getDouble(textCfg, "qk_scale_factor", 3.87);

        for (int i = 0; i < numLayers; i++) {
            String hfLayer = lmPrefix + "layers." + i + ".";
            String blk = "blk." + i + ".";

            // All 4 per-layer norms use MuseGlimmerTextCenteredRMSNorm (weight + 1.0).
            putRmsNormPlusOneAny(out, hfWeights, blk + "attn_norm.weight",
                    hfLayer + "input_layernorm.weight");
            putRmsNormPlusOneAny(out, hfWeights, blk + "post_attention_norm.weight",
                    hfLayer + "post_attention_layernorm.weight");
            putRmsNormPlusOneAny(out, hfWeights, blk + "ffn_norm.weight",
                    hfLayer + "pre_feedforward_layernorm.weight");
            putRmsNormPlusOneAny(out, hfWeights, blk + "post_ffw_norm.weight",
                    hfLayer + "post_feedforward_layernorm.weight");

            // Attention projections + output gate.
            putLinearAny(out, hfWeights, blk + "attn_q.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "self_attn.q_proj");
            putLinearAny(out, hfWeights, blk + "attn_k.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "self_attn.k_proj");
            putLinearAny(out, hfWeights, blk + "attn_v.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "self_attn.v_proj");
            putLinearAny(out, hfWeights, blk + "attn_gate.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "self_attn.gate_proj");
            putLinearAny(out, hfWeights, blk + "attn_output.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "self_attn.o_proj");

            // Synthesize QK-norm weights matching conversion/muse_glimmer.py (absorbs qk_scale_factor).
            out.put(blk + "attn_q_norm.weight",
                    Nd4j.valueArrayOf(new long[]{headDim}, qkScaleFactor, DataType.FLOAT));
            out.put(blk + "attn_k_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));

            // Dense SwiGLU FFN.
            putLinearAny(out, hfWeights, blk + "ffn_gate.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "mlp.gate_proj");
            putLinearAny(out, hfWeights, blk + "ffn_up.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "mlp.up_proj");
            putLinearAny(out, hfWeights, blk + "ffn_down.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "mlp.down_proj");
        }

        return out;
    }

    private static Map<String, INDArray> translateVisionWeights(Map<String, INDArray> hfWeights,
                                                                Map<String, Object> visionCfg,
                                                                GGMLMetadata metadata,
                                                                long[] fp8BlockSize,
                                                                int fractionalQ4GroupSize,
                                                                DataType targetDtype,
                                                                boolean releaseConsumedWeights) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        String vtPrefix = detectVisionTowerPrefix(hfWeights);
        String vaPrefix = detectPrefix(hfWeights, "model.vision_adapter.", "vision_adapter.");
        String vpPrefix = detectPrefix(hfWeights, "model.vision_projection.", "vision_projection.");

        // Patch embedding + 2-D learned position embedding table + pre/post LayerNorm
        putLinearAny(out, hfWeights, "v.patch_embd.weight", fp8BlockSize, fractionalQ4GroupSize,
                targetDtype, releaseConsumedWeights,
                vtPrefix + "patch_embedder.patch_embedding",
                vtPrefix + "patch_embedding");
        putOptionalVectorAny(out, hfWeights, "v.patch_embd.bias",
                vtPrefix + "patch_embedder.patch_embedding.bias",
                vtPrefix + "patch_embedding.bias");
        putDenseAny(out, hfWeights, "v.position_embd.weight", targetDtype, releaseConsumedWeights,
                vtPrefix + "patch_embedder.position_embedding_table.weight",
                vtPrefix + "position_embedding_table.weight");
        putRmsNormDirectAny(out, hfWeights, "v.pre_ln.weight", vtPrefix + "ln_pre.weight");
        putRmsNormDirectAny(out, hfWeights, "v.pre_ln.bias", vtPrefix + "ln_pre.bias");
        putRmsNormDirectAny(out, hfWeights, "v.post_ln.weight", vtPrefix + "ln_post.weight");
        putRmsNormDirectAny(out, hfWeights, "v.post_ln.bias", vtPrefix + "ln_post.bias");

        int numLayers = metadata.getNumLayers();
        for (int l = 0; l < numLayers; l++) {
            String hfLayer = vtPrefix + "layers." + l + ".";
            String blk = "v.blk." + l + ".";

            putRmsNormDirectAny(out, hfWeights, blk + "ln1.weight", hfLayer + "norm1.weight");
            putRmsNormDirectAny(out, hfWeights, blk + "ln1.bias", hfLayer + "norm1.bias");
            putRmsNormDirectAny(out, hfWeights, blk + "ln2.weight", hfLayer + "norm2.weight");
            putRmsNormDirectAny(out, hfWeights, blk + "ln2.bias", hfLayer + "norm2.bias");

            putLinearAny(out, hfWeights, blk + "attn_q.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "self_attn.q_proj");
            putOptionalVectorAny(out, hfWeights, blk + "attn_q.bias", hfLayer + "self_attn.q_proj.bias");
            putLinearAny(out, hfWeights, blk + "attn_k.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "self_attn.k_proj");
            putOptionalVectorAny(out, hfWeights, blk + "attn_k.bias", hfLayer + "self_attn.k_proj.bias");
            putLinearAny(out, hfWeights, blk + "attn_v.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "self_attn.v_proj");
            putOptionalVectorAny(out, hfWeights, blk + "attn_v.bias", hfLayer + "self_attn.v_proj.bias");
            putLinearAny(out, hfWeights, blk + "attn_out.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights,
                    hfLayer + "self_attn.proj", hfLayer + "self_attn.out_proj");
            putOptionalVectorAny(out, hfWeights, blk + "attn_out.bias",
                    hfLayer + "self_attn.proj.bias", hfLayer + "self_attn.out_proj.bias");

            putLinearAny(out, hfWeights, blk + "ffn_up.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "mlp.fc1");
            putOptionalVectorAny(out, hfWeights, blk + "ffn_up.bias", hfLayer + "mlp.fc1.bias");
            putLinearAny(out, hfWeights, blk + "ffn_down.weight", fp8BlockSize, fractionalQ4GroupSize,
                    targetDtype, releaseConsumedWeights, hfLayer + "mlp.fc2");
            putOptionalVectorAny(out, hfWeights, blk + "ffn_down.bias", hfLayer + "mlp.fc2.bias");
        }

        // Multimodal adapter (fc1 -> erf GELU -> fc2 -> erf GELU) + projection (vision_projection)
        putLinearAny(out, hfWeights, "mm.0.weight", fp8BlockSize, fractionalQ4GroupSize,
                targetDtype, releaseConsumedWeights, vaPrefix + "fc1");
        putOptionalVectorAny(out, hfWeights, "mm.0.bias", vaPrefix + "fc1.bias");
        putLinearAny(out, hfWeights, "mm.1.weight", fp8BlockSize, fractionalQ4GroupSize,
                targetDtype, releaseConsumedWeights, vaPrefix + "fc2");
        putOptionalVectorAny(out, hfWeights, "mm.1.bias", vaPrefix + "fc2.bias");
        String vpBase = vpPrefix.endsWith(".") ? vpPrefix.substring(0, vpPrefix.length() - 1) : vpPrefix;
        putLinearAny(out, hfWeights, "mm.2.weight", fp8BlockSize, fractionalQ4GroupSize,
                targetDtype, releaseConsumedWeights, vpBase);
        putOptionalVectorAny(out, hfWeights, "mm.2.bias", vpPrefix + "bias");

        return out;
    }

    private static void putDenseAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                    String canonicalKey, DataType targetDtype, boolean releaseConsumedWeights,
                                    String... hfKeys) {
        for (String hfKey : hfKeys) {
            INDArray arr = hfWeights.get(hfKey);
            if (arr != null) {
                INDArray converted = convertDenseWeight(arr, targetDtype);
                if (releaseConsumedWeights && converted != arr) {
                    closeRemoved(hfWeights, hfKey);
                }
                out.put(canonicalKey, converted);
                return;
            }
        }
    }

    private static void putOptionalVectorAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                             String canonicalKey, String... hfKeys) {
        for (String hfKey : hfKeys) {
            INDArray arr = hfWeights.get(hfKey);
            if (arr != null) {
                INDArray f = arr.dataType() == DataType.FLOAT ? arr.dup() : arr.castTo(DataType.FLOAT);
                out.put(canonicalKey, f);
                return;
            }
        }
    }

    private static String detectVisionTowerPrefix(Map<String, INDArray> hfWeights) {
        for (String key : hfWeights.keySet()) {
            if (key.startsWith("model.vision_tower.")) {
                return "model.vision_tower.";
            }
            if (key.startsWith("vision_tower.")) {
                return "vision_tower.";
            }
        }
        return "model.vision_tower.";
    }

    private static String detectPrefix(Map<String, INDArray> hfWeights, String primary, String fallback) {
        for (String key : hfWeights.keySet()) {
            if (key.startsWith(primary)) {
                return primary;
            }
            if (key.startsWith(fallback)) {
                return fallback;
            }
        }
        return primary;
    }

    private static long[] resolveFp8BlockSizeForTensor(INDArray weight, INDArray scale, long[] configBlockSize) {
        if (weight == null || weight.rank() != 2 || scale == null) {
            return configBlockSize;
        }
        long n = weight.size(0);
        long k = weight.size(1);
        long[] sShape = scale.shape();
        boolean scalarScale = (sShape == null || sShape.length == 0)
                || (sShape.length == 1 && sShape[0] == 1L)
                || (sShape.length == 2 && sShape[0] == 1L && sShape[1] == 1L);
        if (scalarScale) {
            return new long[]{n, k};
        }
        boolean perRowScale = (sShape.length == 1 && sShape[0] == n)
                || (sShape.length == 2 && sShape[0] == n && sShape[1] == 1L);
        if (perRowScale) {
            return new long[]{1L, k};
        }
        if (sShape.length == 2 && sShape[0] > 0 && sShape[1] > 0) {
            if (configBlockSize != null && configBlockSize.length == 2
                    && configBlockSize[0] > 0 && configBlockSize[1] > 0
                    && ((n + configBlockSize[0] - 1L) / configBlockSize[0]) == sShape[0]
                    && ((k + configBlockSize[1] - 1L) / configBlockSize[1]) == sShape[1]) {
                return configBlockSize;
            }
            long bN = (n + sShape[0] - 1L) / sShape[0];
            long bK = (k + sShape[1] - 1L) / sShape[1];
            return new long[]{bN, bK};
        }
        return configBlockSize;
    }

    @Override
    public Map<String, String> getWeightNameMappings() {
        Map<String, String> map = new LinkedHashMap<>();
        map.put("model.language_model.embed_tokens.weight", "token_embd.weight");
        map.put("lm_head.weight", "output.weight");
        map.put("model.language_model.norm.weight", "output_norm.weight");
        map.put("model.language_model.layers.{layer}.input_layernorm.weight", "blk.{layer}.attn_norm.weight");
        map.put("model.language_model.layers.{layer}.post_attention_layernorm.weight",
                "blk.{layer}.post_attention_norm.weight");
        map.put("model.language_model.layers.{layer}.pre_feedforward_layernorm.weight", "blk.{layer}.ffn_norm.weight");
        map.put("model.language_model.layers.{layer}.post_feedforward_layernorm.weight",
                "blk.{layer}.post_ffw_norm.weight");
        map.put("model.language_model.layers.{layer}.self_attn.q_proj.weight", "blk.{layer}.attn_q.weight");
        map.put("model.language_model.layers.{layer}.self_attn.k_proj.weight", "blk.{layer}.attn_k.weight");
        map.put("model.language_model.layers.{layer}.self_attn.v_proj.weight", "blk.{layer}.attn_v.weight");
        map.put("model.language_model.layers.{layer}.self_attn.gate_proj.weight", "blk.{layer}.attn_gate.weight");
        map.put("model.language_model.layers.{layer}.self_attn.o_proj.weight", "blk.{layer}.attn_output.weight");
        map.put("model.language_model.layers.{layer}.mlp.gate_proj.weight", "blk.{layer}.ffn_gate.weight");
        map.put("model.language_model.layers.{layer}.mlp.up_proj.weight", "blk.{layer}.ffn_up.weight");
        map.put("model.language_model.layers.{layer}.mlp.down_proj.weight", "blk.{layer}.ffn_down.weight");
        return map;
    }

    private static INDArray resolveEmbedding(Map<String, INDArray> hfWeights, String base,
                                             int fractionalQ4GroupSize, DataType targetDtype,
                                             boolean releaseConsumedWeights) {
        // 1. Fractional Q4 INT4: weight_packed (U8) + weight_scale (FP) + weight_offset (FP)
        INDArray packed = hfWeights.get(base + ".weight_packed");
        INDArray scale = hfWeights.get(base + ".weight_scale");
        INDArray offset = hfWeights.get(base + ".weight_offset");
        if (packed != null && scale != null && offset != null) {
            INDArray deq = dequantizeFractionalQ4(packed, scale, offset, fractionalQ4GroupSize, targetDtype);
            if (releaseConsumedWeights) {
                closeRemoved(hfWeights, base + ".weight_packed");
                closeRemoved(hfWeights, base + ".weight_scale");
                closeRemoved(hfWeights, base + ".weight_offset");
            }
            return deq;
        }

        INDArray weight = hfWeights.get(base + ".weight");
        if (weight == null) {
            return null;
        }

        // 2. NVIDIA ModelOpt NVFP4 embed_tokens: weight (U8) + weight_scale (F8_E4M3) + weight_scale_2 (F32)
        INDArray globalScale = hfWeights.get(base + ".weight_scale_2");
        if (weight.dataType() == DataType.UBYTE && scale != null && globalScale != null) {
            float g = toPositiveScalarFloatValue(globalScale, base + ".weight_scale_2");
            INDArray deq = dequantizeNvfp4(weight, scale, g, targetDtype);
            if (releaseConsumedWeights) {
                closeRemoved(hfWeights, base + ".weight");
                closeRemoved(hfWeights, base + ".weight_scale");
                closeRemoved(hfWeights, base + ".weight_scale_2");
            }
            return deq;
        }

        // 3. Dense floating embedding
        INDArray converted = convertDenseWeight(weight, targetDtype);
        if (releaseConsumedWeights && converted != weight) {
            closeRemoved(hfWeights, base + ".weight");
        }
        return converted;
    }

    private static void putLinearAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                     String canonicalKey, long[] fp8BlockSize, int fractionalQ4GroupSize,
                                     DataType targetDtype, boolean releaseConsumedWeights,
                                     String... hfBases) {
        for (String base : hfBases) {
            INDArray packed = hfWeights.get(base + ".weight_packed");
            if (packed != null) {
                // 1a. Muse Glimmer INT4 fractional_q4: weight_packed + weight_scale + weight_offset
                INDArray weightScale = hfWeights.get(base + ".weight_scale");
                INDArray weightOffset = hfWeights.get(base + ".weight_offset");
                if (weightScale != null && weightOffset != null) {
                    INDArray deq = dequantizeFractionalQ4(
                            packed, weightScale, weightOffset, fractionalQ4GroupSize, targetDtype);
                    out.put(canonicalKey, deq);
                    if (releaseConsumedWeights) {
                        closeRemoved(hfWeights, base + ".weight_packed");
                        closeRemoved(hfWeights, base + ".weight_scale");
                        closeRemoved(hfWeights, base + ".weight_offset");
                    }
                    return;
                }
                // 1b. Muse Glimmer INT4 vision int4_affine: weight_packed + weight_scale + weight_min (q * scale + min)
                INDArray weightMin = hfWeights.get(base + ".weight_min");
                if (weightScale != null && weightMin != null) {
                    INDArray deq = dequantizeInt4Affine(
                            packed, weightScale, weightMin, fractionalQ4GroupSize, targetDtype);
                    out.put(canonicalKey, deq);
                    if (releaseConsumedWeights) {
                        closeRemoved(hfWeights, base + ".weight_packed");
                        closeRemoved(hfWeights, base + ".weight_scale");
                        closeRemoved(hfWeights, base + ".weight_min");
                    }
                    return;
                }
                // 1c. compressed-tensors NVFP4: weight_packed + weight_scale + reciprocal weight_global_scale
                INDArray globalScaleDivisor = hfWeights.get(base + ".weight_global_scale");
                if (weightScale != null && globalScaleDivisor != null) {
                    float rawDivisor = toPositiveScalarFloatValue(globalScaleDivisor, base + ".weight_global_scale");
                    out.put(canonicalKey, packed);
                    out.put(canonicalKey + QuantizedLinear.MODELOPT_BLOCK_SCALE, weightScale);
                    out.put(canonicalKey + QuantizedLinear.MODELOPT_GLOBAL_SCALE,
                            Nd4j.scalar(DataType.FLOAT, 1.0f / rawDivisor));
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

            // 2. NVIDIA ModelOpt NVFP4: weight (U8) + weight_scale (F8_E4M3) + weight_scale_2 (F32 multiplier)
            INDArray weightScale = hfWeights.get(base + ".weight_scale");
            INDArray modelOptGlobal = hfWeights.get(base + ".weight_scale_2");
            if (weight.dataType() == DataType.UBYTE && weightScale != null && modelOptGlobal != null) {
                float g = toPositiveScalarFloatValue(modelOptGlobal, base + ".weight_scale_2");
                INDArray scalarGlobal = Nd4j.scalar(DataType.FLOAT, g);
                if (releaseConsumedWeights) {
                    closeRemoved(hfWeights, base + ".weight_scale_2");
                }
                out.put(canonicalKey, weight);
                out.put(canonicalKey + QuantizedLinear.MODELOPT_BLOCK_SCALE, weightScale);
                out.put(canonicalKey + QuantizedLinear.MODELOPT_GLOBAL_SCALE, scalarGlobal);
                return;
            }

            // 2b. Muse Glimmer INT4 vision int8_symmetric: weight (INT8 [N, K]) + weight_scale ([N, K/gs])
            if (weight.dataType() == DataType.INT8 && weightScale != null && weight.rank() == 2) {
                INDArray deq = dequantizeInt8Symmetric(weight, weightScale, targetDtype);
                out.put(canonicalKey, deq);
                if (releaseConsumedWeights) {
                    closeRemoved(hfWeights, base + ".weight");
                    closeRemoved(hfWeights, base + ".weight_scale");
                }
                return;
            }

            // 3. FP8 projections (block-wise weight_scale_inv OR per-tensor / per-channel weight_scale[_inv])
            if (weight.dataType() == DataType.FLOAT8) {
                INDArray scaleInv = hfWeights.get(base + ".weight_scale_inv");
                INDArray scale = scaleInv != null ? scaleInv : weightScale;
                if (scale != null) {
                    out.put(canonicalKey, weight);
                    out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SCALE, scale);
                    long[] resolvedBlockSize = resolveFp8BlockSizeForTensor(weight, scale, fp8BlockSize);
                    if (resolvedBlockSize != null && resolvedBlockSize.length == 2) {
                        out.put(canonicalKey + QuantizedLinear.FP8_BLOCK_SIZE,
                                Nd4j.createFromArray(resolvedBlockSize));
                    }
                    return;
                }
            }

            // 4. Dense floating projection
            INDArray converted = convertDenseWeight(weight, targetDtype);
            if (releaseConsumedWeights && converted != weight) {
                closeRemoved(hfWeights, base + ".weight");
            }
            out.put(canonicalKey, converted);
            return;
        }
    }

    /**
     * Strip-dequantize NVIDIA ModelOpt NVFP4 weights ({@code UBYTE [N, K/2]} + {@code F8_E4M3 [N, K/16]}
     * + scalar {@code globalScale}) to a dense 2-D floating array in {@code targetDtype}.
     */
    static INDArray dequantizeNvfp4(INDArray packed, INDArray blockScale, float globalScale, DataType targetDtype) {
        if (packed.rank() != 2 || blockScale.rank() != 2) {
            throw new IllegalArgumentException("dequantizeNvfp4 requires rank-2 packed and blockScale tensors");
        }
        long rows = packed.size(0);
        long packedK = packed.size(1);
        long logicalK = Math.multiplyExact(packedK, 2L);
        long numBlocks = blockScale.size(1);
        if (blockScale.size(0) != rows || numBlocks * 16L != logicalK) {
            throw new IllegalArgumentException("NVFP4 blockScale shape mismatch: packed=[" + rows + "," + packedK
                    + "] (logical K=" + logicalK + "), blockScale=[" + blockScale.size(0) + "," + numBlocks + "]");
        }

        DataType outType = targetDtype != null && targetDtype.isFPType() ? targetDtype : DataType.BFLOAT16;
        INDArray result = Nd4j.createUninitialized(outType, new long[]{rows, logicalK}, 'c');
        int stripRows = (int) Math.max(1L, Math.min(rows, (8L * 1024L * 1024L) / Math.max(1L, logicalK)));
        int pK = Math.toIntExact(packedK);
        int lK = Math.toIntExact(logicalK);
        int nB = Math.toIntExact(numBlocks);

        for (long r0 = 0; r0 < rows; r0 += stripRows) {
            int count = (int) Math.min(stripRows, rows - r0);
            INDArray pSlice = packed.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all()).dup('c');
            INDArray sSlice = blockScale.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all()).dup('c');
            try {
                byte[] pBytes = readRawBytes(pSlice);
                byte[] sBytes = readRawBytes(sSlice);
                float[] outBuf = new float[count * lK];
                IntConsumer rowOp = r -> {
                    int pRow = r * pK;
                    int sRow = r * nB;
                    int oRow = r * lK;
                    for (int b = 0; b < nB; b++) {
                        int code = sBytes[sRow + b] & 0xFF;
                        float sVal = E4M3_MAGNITUDE[code & 0x7F] * ((code & 0x80) != 0 ? -1.0f : 1.0f);
                        float scale = sVal * globalScale;
                        int pOff = pRow + b * 8;
                        int oOff = oRow + b * 16;
                        for (int j = 0; j < 8; j++) {
                            int packedByte = pBytes[pOff + j] & 0xFF;
                            outBuf[oOff + 2 * j] = E2M1_LUT[packedByte & 0x0F] * scale;
                            outBuf[oOff + 2 * j + 1] = E2M1_LUT[(packedByte >>> 4) & 0x0F] * scale;
                        }
                    }
                };
                if (count >= 64) {
                    IntStream.range(0, count).parallel().forEach(rowOp);
                } else {
                    for (int r = 0; r < count; r++) {
                        rowOp.accept(r);
                    }
                }
                INDArray stripFloat = Nd4j.create(outBuf, new long[]{count, logicalK}, 'c');
                INDArray stripOut = outType == DataType.FLOAT ? stripFloat : stripFloat.castTo(outType);
                try {
                    result.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all()).assign(stripOut);
                } finally {
                    if (stripOut != stripFloat) {
                        stripOut.close();
                    }
                    stripFloat.close();
                }
            } finally {
                pSlice.close();
                sSlice.close();
            }
        }
        return result;
    }

    /**
     * Strip-dequantize Muse Glimmer INT4 {@code fractional_q4} weights:
     * {@code ((q + weight_offset) * weight_scale)}, where {@code weight_packed} is {@code UINT8 [N, K/2]}
     * with even column in low nibble and odd column in high nibble, and {@code weight_scale} /
     * {@code weight_offset} are {@code [N, K / groupSize]}.
     */
    static INDArray dequantizeFractionalQ4(INDArray packed, INDArray scales, INDArray offsets,
                                           int groupSize, DataType targetDtype) {
        if (packed.rank() != 2 || scales.rank() != 2 || offsets.rank() != 2) {
            throw new IllegalArgumentException("dequantizeFractionalQ4 requires rank-2 tensors");
        }
        long rows = packed.size(0);
        long packedK = packed.size(1);
        long logicalK = Math.multiplyExact(packedK, 2L);
        long numGroups = scales.size(1);
        int effGroupSize = groupSize > 0 ? groupSize : Math.toIntExact(logicalK / Math.max(1L, numGroups));
        if (scales.size(0) != rows || offsets.size(0) != rows || offsets.size(1) != numGroups
                || numGroups * effGroupSize != logicalK) {
            throw new IllegalArgumentException("fractional_q4 shape mismatch: packed=[" + rows + "," + packedK
                    + "] (logical K=" + logicalK + "), scales=[" + scales.size(0) + "," + numGroups
                    + "], groupSize=" + effGroupSize);
        }

        DataType outType = targetDtype != null && targetDtype.isFPType() ? targetDtype : DataType.BFLOAT16;
        INDArray result = Nd4j.createUninitialized(outType, new long[]{rows, logicalK}, 'c');
        int stripRows = (int) Math.max(1L, Math.min(rows, (8L * 1024L * 1024L) / Math.max(1L, logicalK)));
        int pK = Math.toIntExact(packedK);
        int lK = Math.toIntExact(logicalK);
        int nG = Math.toIntExact(numGroups);

        for (long r0 = 0; r0 < rows; r0 += stripRows) {
            int count = (int) Math.min(stripRows, rows - r0);
            INDArray pSlice = packed.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all()).dup('c');
            INDArray sView = scales.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all());
            INDArray sCast = sView.dataType() == DataType.FLOAT ? sView : sView.castTo(DataType.FLOAT);
            INDArray sSlice = (sCast != sView && sCast.ordering() == 'c') ? sCast : sCast.dup('c');
            INDArray oView = offsets.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all());
            INDArray oCast = oView.dataType() == DataType.FLOAT ? oView : oView.castTo(DataType.FLOAT);
            INDArray oSlice = (oCast != oView && oCast.ordering() == 'c') ? oCast : oCast.dup('c');
            try {
                byte[] pBytes = readRawBytes(pSlice);
                float[] sData = sSlice.data().asFloat();
                float[] oData = oSlice.data().asFloat();
                float[] outBuf = new float[count * lK];
                IntConsumer rowOp = r -> {
                    int pRow = r * pK;
                    int gRow = r * nG;
                    int outRow = r * lK;
                    for (int g = 0; g < nG; g++) {
                        float sc = sData[gRow + g];
                        float off = oData[gRow + g];
                        int kStart = g * effGroupSize;
                        int byteCount = effGroupSize >>> 1;
                        int pStart = pRow + (kStart >>> 1);
                        int oStart = outRow + kStart;
                        for (int j = 0; j < byteCount; j++) {
                            int b = pBytes[pStart + j] & 0xFF;
                            outBuf[oStart + 2 * j] = ((b & 0x0F) + off) * sc;
                            outBuf[oStart + 2 * j + 1] = (((b >>> 4) & 0x0F) + off) * sc;
                        }
                    }
                };
                if (count >= 64) {
                    IntStream.range(0, count).parallel().forEach(rowOp);
                } else {
                    for (int r = 0; r < count; r++) {
                        rowOp.accept(r);
                    }
                }
                INDArray stripFloat = Nd4j.create(outBuf, new long[]{count, logicalK}, 'c');
                INDArray stripOut = outType == DataType.FLOAT ? stripFloat : stripFloat.castTo(outType);
                try {
                    result.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all()).assign(stripOut);
                } finally {
                    if (stripOut != stripFloat) {
                        stripOut.close();
                    }
                    stripFloat.close();
                }
            } finally {
                pSlice.close();
                if (sSlice != sView) {
                    sSlice.close();
                }
                if (sCast != sView && sCast != sSlice) {
                    sCast.close();
                }
                if (oSlice != oView) {
                    oSlice.close();
                }
                if (oCast != oView && oCast != oSlice) {
                    oCast.close();
                }
            }
        }
        return result;
    }

    /**
     * Strip-dequantize Muse Glimmer INT4 vision {@code int4_affine} weights:
     * {@code q * weight_scale + weight_min}, where {@code weight_packed} is {@code UINT8 [N, K/2]}
     * with even column in low nibble and odd column in high nibble, and {@code weight_scale} /
     * {@code weight_min} are {@code [N, K / groupSize]}.
     */
    static INDArray dequantizeInt4Affine(INDArray packed, INDArray scales, INDArray mins,
                                         int groupSize, DataType targetDtype) {
        if (packed.rank() != 2 || scales.rank() != 2 || mins.rank() != 2) {
            throw new IllegalArgumentException("dequantizeInt4Affine requires rank-2 tensors");
        }
        long rows = packed.size(0);
        long packedK = packed.size(1);
        long logicalK = Math.multiplyExact(packedK, 2L);
        long numGroups = scales.size(1);
        int effGroupSize = groupSize > 0 && numGroups * groupSize == logicalK
                ? groupSize : Math.toIntExact(logicalK / Math.max(1L, numGroups));
        if (scales.size(0) != rows || mins.size(0) != rows || mins.size(1) != numGroups
                || numGroups * effGroupSize != logicalK) {
            throw new IllegalArgumentException("int4_affine shape mismatch: packed=[" + rows + "," + packedK
                    + "], scales=[" + scales.size(0) + "," + numGroups + "], mins=["
                    + mins.size(0) + "," + mins.size(1) + "]");
        }

        DataType outType = (targetDtype != null && targetDtype.isFPType()) ? targetDtype : DataType.FLOAT;
        INDArray result = Nd4j.createUninitialized(outType, new long[]{rows, logicalK}, 'c');
        int stripRows = (int) Math.max(1L, Math.min(rows, (8L * 1024L * 1024L) / Math.max(1L, logicalK)));
        int pK = Math.toIntExact(packedK);
        int lK = Math.toIntExact(logicalK);
        int nG = Math.toIntExact(numGroups);

        for (long r0 = 0; r0 < rows; r0 += stripRows) {
            int count = (int) Math.min(stripRows, rows - r0);
            INDArray pSlice = packed.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all()).dup('c');
            INDArray sView = scales.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all());
            INDArray sCast = sView.dataType() == DataType.FLOAT ? sView : sView.castTo(DataType.FLOAT);
            INDArray sSlice = (sCast != sView && sCast.ordering() == 'c') ? sCast : sCast.dup('c');
            INDArray mView = mins.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all());
            INDArray mCast = mView.dataType() == DataType.FLOAT ? mView : mView.castTo(DataType.FLOAT);
            INDArray mSlice = (mCast != mView && mCast.ordering() == 'c') ? mCast : mCast.dup('c');
            try {
                byte[] pBytes = readRawBytes(pSlice);
                float[] sData = sSlice.data().asFloat();
                float[] mData = mSlice.data().asFloat();
                float[] outBuf = new float[count * lK];
                IntConsumer rowOp = r -> {
                    int pRow = r * pK;
                    int gRow = r * nG;
                    int outRow = r * lK;
                    for (int g = 0; g < nG; g++) {
                        float sc = sData[gRow + g];
                        float mn = mData[gRow + g];
                        int kStart = g * effGroupSize;
                        int byteCount = effGroupSize >>> 1;
                        int pStart = pRow + (kStart >>> 1);
                        int oStart = outRow + kStart;
                        for (int j = 0; j < byteCount; j++) {
                            int b = pBytes[pStart + j] & 0xFF;
                            outBuf[oStart + 2 * j] = (b & 0x0F) * sc + mn;
                            outBuf[oStart + 2 * j + 1] = ((b >>> 4) & 0x0F) * sc + mn;
                        }
                    }
                };
                if (count >= 64) {
                    IntStream.range(0, count).parallel().forEach(rowOp);
                } else {
                    for (int r = 0; r < count; r++) {
                        rowOp.accept(r);
                    }
                }
                INDArray stripFloat = Nd4j.create(outBuf, new long[]{count, logicalK}, 'c');
                INDArray stripOut = outType == DataType.FLOAT ? stripFloat : stripFloat.castTo(outType);
                try {
                    result.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all()).assign(stripOut);
                } finally {
                    if (stripOut != stripFloat) {
                        stripOut.close();
                    }
                    stripFloat.close();
                }
            } finally {
                pSlice.close();
                if (sSlice != sView) {
                    sSlice.close();
                }
                if (sCast != sView && sCast != sSlice) {
                    sCast.close();
                }
                if (mSlice != mView) {
                    mSlice.close();
                }
                if (mCast != mView && mCast != mSlice) {
                    mCast.close();
                }
            }
        }
        return result;
    }

    /**
     * Strip-dequantize Muse Glimmer INT4 vision {@code int8_symmetric} weights:
     * {@code signedWeight * weight_scale}, where {@code weight} is {@code INT8 [N, K]} and
     * {@code weight_scale} is {@code [N, K / groupSize]}.
     */
    static INDArray dequantizeInt8Symmetric(INDArray weight, INDArray scales, DataType targetDtype) {
        if (weight.rank() != 2 || scales.rank() != 2) {
            throw new IllegalArgumentException("dequantizeInt8Symmetric requires rank-2 tensors");
        }
        long rows = weight.size(0);
        long cols = weight.size(1);
        long numGroups = scales.size(1);
        if (scales.size(0) != rows || numGroups <= 0 || cols % numGroups != 0) {
            throw new IllegalArgumentException("int8_symmetric shape mismatch: weight=[" + rows + "," + cols
                    + "], scales=[" + scales.size(0) + "," + numGroups + "]");
        }
        int groupSize = Math.toIntExact(cols / numGroups);
        DataType outType = (targetDtype != null && targetDtype.isFPType()) ? targetDtype : DataType.FLOAT;
        INDArray result = Nd4j.createUninitialized(outType, new long[]{rows, cols}, 'c');
        int stripRows = (int) Math.max(1L, Math.min(rows, (8L * 1024L * 1024L) / Math.max(1L, cols)));
        int lK = Math.toIntExact(cols);
        int nG = Math.toIntExact(numGroups);

        for (long r0 = 0; r0 < rows; r0 += stripRows) {
            int count = (int) Math.min(stripRows, rows - r0);
            INDArray wSlice = weight.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all()).dup('c');
            INDArray sView = scales.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all());
            INDArray sCast = sView.dataType() == DataType.FLOAT ? sView : sView.castTo(DataType.FLOAT);
            INDArray sSlice = (sCast != sView && sCast.ordering() == 'c') ? sCast : sCast.dup('c');
            try {
                byte[] wBytes = readRawBytes(wSlice);
                float[] sData = sSlice.data().asFloat();
                float[] outBuf = new float[count * lK];
                IntConsumer rowOp = r -> {
                    int wRow = r * lK;
                    int gRow = r * nG;
                    for (int g = 0; g < nG; g++) {
                        float sc = sData[gRow + g];
                        int kStart = g * groupSize;
                        for (int j = 0; j < groupSize; j++) {
                            outBuf[wRow + kStart + j] = wBytes[wRow + kStart + j] * sc;
                        }
                    }
                };
                if (count >= 64) {
                    IntStream.range(0, count).parallel().forEach(rowOp);
                } else {
                    for (int r = 0; r < count; r++) {
                        rowOp.accept(r);
                    }
                }
                INDArray stripFloat = Nd4j.create(outBuf, new long[]{count, cols}, 'c');
                INDArray stripOut = outType == DataType.FLOAT ? stripFloat : stripFloat.castTo(outType);
                try {
                    result.get(NDArrayIndex.interval(r0, r0 + count), NDArrayIndex.all()).assign(stripOut);
                } finally {
                    if (stripOut != stripFloat) {
                        stripOut.close();
                    }
                    stripFloat.close();
                }
            } finally {
                wSlice.close();
                if (sSlice != sView) {
                    sSlice.close();
                }
                if (sCast != sView && sCast != sSlice) {
                    sCast.close();
                }
            }
        }
        return result;
    }

    private static byte[] readRawBytes(INDArray contiguous) {
        Nd4j.getAffinityManager().ensureLocation(contiguous, AffinityManager.Location.HOST);
        ByteBuffer buf = contiguous.data().asNio().duplicate();
        buf.rewind();
        byte[] bytes = new byte[buf.remaining()];
        buf.get(bytes);
        return bytes;
    }

    private static float toPositiveScalarFloatValue(INDArray arr, String name) {
        if (arr == null || arr.length() != 1) {
            throw new IllegalArgumentException("Expected scalar scale tensor for " + name);
        }
        float v = arr.getFloat(0);
        if (!Float.isFinite(v) || v <= 0.0f) {
            throw new IllegalArgumentException("Invalid non-positive scale for " + name + ": " + v);
        }
        return v;
    }

    private static void putRmsNormPlusOneAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                             String canonicalKey, String... hfKeys) {
        for (String hfKey : hfKeys) {
            INDArray arr = hfWeights.get(hfKey);
            if (arr != null) {
                INDArray f = arr.dataType() == DataType.FLOAT ? arr.dup() : arr.castTo(DataType.FLOAT);
                out.put(canonicalKey, f.addi(1.0f));
                return;
            }
        }
    }

    private static void putRmsNormDirectAny(Map<String, INDArray> out, Map<String, INDArray> hfWeights,
                                            String canonicalKey, String... hfKeys) {
        for (String hfKey : hfKeys) {
            INDArray arr = hfWeights.get(hfKey);
            if (arr != null) {
                INDArray f = arr.dataType() == DataType.FLOAT ? arr.dup() : arr.castTo(DataType.FLOAT);
                out.put(canonicalKey, f);
                return;
            }
        }
    }

    private static INDArray convertDenseWeight(INDArray arr, DataType targetDtype) {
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

    private static void closeRemoved(Map<String, INDArray> map, String key) {
        INDArray removed = map.remove(key);
        if (removed != null && !removed.wasClosed()) {
            removed.close();
        }
    }

    private static String detectLanguageModelPrefix(Map<String, INDArray> hfWeights) {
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

    private static DataType resolveTargetDataType(PipelineLoader.LoadConfig loadConfig,
                                                  Map<String, Object> rootConfig,
                                                  Map<String, Object> textConfig) {
        if (loadConfig != null) {
            if (loadConfig.convertToFloat32()) {
                return DataType.FLOAT;
            }
            String req = loadConfig.getDataType();
            if (req != null && !req.isBlank() && !"auto".equalsIgnoreCase(req.trim())) {
                ND4JInferenceWeightDataType parsed = ND4JInferenceWeightDataType.fromString(req);
                switch (parsed) {
                    case FLOAT32: return DataType.FLOAT;
                    case FLOAT16: return DataType.HALF;
                    case BFLOAT16: return DataType.BFLOAT16;
                    default: break;
                }
            }
        }
        String nativeDtype = getString(textConfig, "dtype",
                getString(textConfig, "torch_dtype",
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

    private static long[] parseFp8BlockSize(Map<String, Object> rootCfg, Map<String, Object> textCfg) {
        Map<String, Object> qCfg = asMap(rootCfg != null ? rootCfg.get("quantization_config") : null);
        if (qCfg == null && textCfg != null) {
            qCfg = asMap(textCfg.get("quantization_config"));
        }
        if (qCfg != null) {
            List<Integer> bs = getIntList(qCfg, "weight_block_size");
            if (bs.size() >= 2 && bs.get(0) > 0 && bs.get(1) > 0) {
                return new long[]{bs.get(0), bs.get(1)};
            }
        }
        return new long[]{128L, 128L};
    }

    private static int parseFractionalQ4GroupSize(Map<String, Object> rootCfg, Map<String, Object> textCfg) {
        Map<String, Object> qCfg = asMap(rootCfg != null ? rootCfg.get("quantization_config") : null);
        if (qCfg == null && textCfg != null) {
            qCfg = asMap(textCfg.get("quantization_config"));
        }
        if (qCfg != null) {
            int gs = getInt(qCfg, "group_size", -1);
            if (gs > 0) {
                return gs;
            }
        }
        return 256;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> extractVisionConfig(Map<String, Object> rawConfig) {
        if (rawConfig == null) {
            return Collections.emptyMap();
        }
        Object nested = rawConfig.get("vision_config");
        if (nested instanceof Map) {
            return (Map<String, Object>) nested;
        }
        return rawConfig;
    }

    private static boolean getBoolean(Map<String, Object> map, String key, boolean def) {
        Object v = map != null ? map.get(key) : null;
        if (v instanceof Boolean) {
            return (Boolean) v;
        }
        if (v instanceof Number) {
            return ((Number) v).intValue() != 0;
        }
        if (v != null) {
            return Boolean.parseBoolean(v.toString());
        }
        return def;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> extractTextConfig(Map<String, Object> rawConfig) {
        if (rawConfig == null) {
            return Collections.emptyMap();
        }
        Object nested = rawConfig.get("text_config");
        if (nested instanceof Map) {
            return (Map<String, Object>) nested;
        }
        return rawConfig;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> asMap(Object obj) {
        return obj instanceof Map ? (Map<String, Object>) obj : null;
    }

    private static int getInt(Map<String, Object> map, String key, int def) {
        Object v = map != null ? map.get(key) : null;
        return v instanceof Number ? ((Number) v).intValue() : def;
    }

    private static double getDouble(Map<String, Object> map, String key, double def) {
        Object v = map != null ? map.get(key) : null;
        return v instanceof Number ? ((Number) v).doubleValue() : def;
    }

    private static String getString(Map<String, Object> map, String key, String def) {
        Object v = map != null ? map.get(key) : null;
        return v != null ? v.toString() : def;
    }

    private static List<String> getStringList(Map<String, Object> map, String key) {
        Object v = map != null ? map.get(key) : null;
        if (!(v instanceof List<?>)) {
            return Collections.emptyList();
        }
        List<?> raw = (List<?>) v;
        List<String> out = new ArrayList<>(raw.size());
        for (Object item : raw) {
            if (item != null) {
                out.add(item.toString());
            }
        }
        return out;
    }

    private static List<Integer> getIntList(Map<String, Object> map, String key) {
        Object v = map != null ? map.get(key) : null;
        if (!(v instanceof List<?>)) {
            return Collections.emptyList();
        }
        List<?> raw = (List<?>) v;
        List<Integer> out = new ArrayList<>(raw.size());
        for (Object item : raw) {
            if (item instanceof Number) {
                out.add(((Number) item).intValue());
            }
        }
        return out;
    }

    private static List<Double> getDoubleList(Map<String, Object> map, String key) {
        Object v = map != null ? map.get(key) : null;
        if (!(v instanceof List<?>)) {
            return Collections.emptyList();
        }
        List<?> raw = (List<?>) v;
        List<Double> out = new ArrayList<>(raw.size());
        for (Object item : raw) {
            if (item instanceof Number) {
                out.add(((Number) item).doubleValue());
            }
        }
        return out;
    }
}
