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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * MiniCPM-o 5.5 audio encoder + multimodal projector architecture
 * ({@code MiniCPMWhisperEncoder} + {@code MultiModalProjector} + {@code AvgPool1d(audio_pool_step)}).
 *
 * <p>Supports both official {@code audio/MiniCPM-o-5_5-audio-F16.gguf} ({@code general.architecture="whisper"}
 * with {@code audio_pool_step} metadata) and HuggingFace SafeTensors ({@code apm.*} +
 * {@code audio_projection_layer.*} translated by {@code MiniCpmO55SafeTensorsBuilder}):</p>
 * <ol>
 *   <li><b>2-layer Whisper Conv1D stem</b>: {@code encoder.conv1} (k=3, s=1, p=1) + GELU
 *       -&gt; {@code encoder.conv2} (k=3, s=2, p=1) + GELU -&gt; transpose to {@code [batch, T, d_model]}.</li>
 *   <li><b>Dynamic sliced learned positional embeddings</b>: slices {@code encoder.positional_embedding}
 *       to {@code [0, T)} so arbitrary streaming chunk durations work without fixed 30 s padding.</li>
 *   <li><b>Whisper encoder blocks ({@code encoder.blocks.{l}.*})</b>: pre-LN bidirectional self-attention
 *       + pre-LN exact-erf GELU MLP, routed through {@link QuantizedLinear} for every 2-D linear.</li>
 *   <li><b>Final LayerNorm ({@code encoder.ln_post})</b> -&gt; optional <b>2-layer ReLU MLP projector</b>
 *       ({@code audio_projection_layer.linear1} -&gt; ReLU -&gt; {@code audio_projection_layer.linear2}).</li>
 *   <li><b>Temporal AvgPool1d ({@code audio_pool_step}, default 5)</b>: exact stride-{@code S} average
 *       pooling over time, producing {@code audio_embeds} of shape {@code [batch, T / S, out_dim]}.</li>
 * </ol>
 */
public final class MiniCpmO55AudioArchitecture implements ModelArchitecture {

    public static final String RAW_KEY_ENCODER_LAYERS = "encoder_layers";
    public static final String RAW_KEY_D_MODEL = "d_model";
    public static final String RAW_KEY_ENCODER_HEADS = "encoder_attention_heads";
    public static final String RAW_KEY_ENCODER_FFN_DIM = "encoder_ffn_dim";
    public static final String RAW_KEY_AUDIO_POOL_STEP = "audio_pool_step";
    public static final String RAW_KEY_N_MEL = "n_mel";

    public static final String INPUT_FEATURES = "input_features";
    public static final String OUTPUT_AUDIO_EMBEDS = "audio_embeds";

    private static final int DEFAULT_LAYERS = 24;
    private static final int DEFAULT_D_MODEL = 1024;
    private static final int DEFAULT_HEADS = 16;
    private static final int DEFAULT_FFN_DIM = 4096;
    private static final int DEFAULT_POOL_STEP = 5;
    private static final int DEFAULT_N_MEL = 80;
    private static final double DEFAULT_LN_EPS = 1e-5;
    private static final float INV_SQRT_2 = (float) (1.0 / Math.sqrt(2.0));

    private static final Set<String> SUPPORTED_VARIANTS = Set.of(
            "minicpmo-audio",
            "minicpmo5-audio",
            "minicpmo55-audio",
            "minicpmo_5_5_audio",
            "minicpm-whisper-encoder"
    );

    @Override
    public String getName() {
        return "minicpmo55-audio";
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
        return arch != null && "whisper".equalsIgnoreCase(arch) && isMiniCpmOmniAudioMetadata(metadata);
    }

    public static boolean isMiniCpmOmniAudioMetadata(GGMLMetadata metadata) {
        if (metadata == null || metadata.getRawMetadata() == null) {
            return false;
        }
        return metadata.getRawMetadata().containsKey(RAW_KEY_AUDIO_POOL_STEP);
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "none";
    }

    @Override
    public String getModelSystemProperty() {
        return "minicpmo55.audio.gguf.path";
    }

    @Override
    public String getReferencePrompt() {
        return "";
    }

    @Override
    public String[] getReferenceExpected() {
        return new String[0];
    }

    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        AudioLayout c = new AudioLayout(metadata);
        return ArchitectureConfig.builder()
                .numLayers(c.layers)
                .hiddenSize(c.dModel)
                .intermediateSize(c.ffnDim)
                .numAttentionHeads(c.heads)
                .numKVHeads(c.heads)
                .headDim(c.headDim)
                .layerNormEpsilon((float) DEFAULT_LN_EPS)
                .useRmsNorm(false)
                .useSwiGLU(false)
                .useRotaryEmbeddings(false)
                .decoderOnly(false)
                .build();
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        AudioLayout c = new AudioLayout(metadata);
        DataType dtype = options != null ? options.getTargetDataType() : DataType.FLOAT;
        if (dtype != DataType.FLOAT && dtype != DataType.HALF && dtype != DataType.BFLOAT16) {
            throw new IllegalArgumentException(
                    "MiniCPM-o 5.5 audio encoder requires FLOAT, HALF, or BFLOAT16 activations, got " + dtype);
        }

        Map<String, INDArray> resolvedWeights = normalizeAudioWeights(weights, c);

        SameDiff sd = SameDiff.create();
        // Mel spectrogram input: [batch, nMel, melFrames]
        SDVariable inputFeatures = sd.placeHolder(INPUT_FEATURES, dtype, -1, c.nMel, -1);

        // 1. Conv1D stem (k=3, s=1, p=1) + GELU -> Conv1D (k=3, s=2, p=1) + GELU
        SDVariable x = cast(inputFeatures, DataType.FLOAT);
        x = applyWhisperConv1d(sd, resolvedWeights, "conv1", x,
                "encoder.conv1.weight", "encoder.conv1.bias", 1);
        x = exactErfGelu(sd, "conv1_gelu", x, DataType.FLOAT);
        x = applyWhisperConv1d(sd, resolvedWeights, "conv2", x,
                "encoder.conv2.weight", "encoder.conv2.bias", 2);
        x = exactErfGelu(sd, "conv2_gelu", x, DataType.FLOAT);

        // [batch, dModel, T] -> [batch, T, dModel]
        x = sd.permute("conv_to_btc", x, 0, 2, 1);

        // 2. Dynamic sliced positional embedding: [0, T)
        if (resolvedWeights.containsKey("encoder.positional_embedding")) {
            SDVariable posEmbVar = cast(weight(sd, resolvedWeights, "encoder.positional_embedding"), DataType.FLOAT);
            SDVariable seqLen = sd.sizeAt(x, 1);
            SDVariable posIdx = sd.range(
                    sd.constant("pos_start_0", Nd4j.scalar(DataType.INT64, 0L)),
                    seqLen.castTo(DataType.INT64),
                    sd.constant("pos_step_1", Nd4j.scalar(DataType.INT64, 1L)),
                    DataType.INT64);
            SDVariable posSlice = sd.gather("audio_pos_slice", posEmbVar, posIdx, 0);
            x = x.add("audio_plus_pos", posSlice);
        }
        x = cast(x, dtype);

        SDVariable batch64 = sd.sizeAt(x, 0);
        SDVariable seq64 = sd.sizeAt(x, 1);
        SDVariable heads64 = sd.constant("audio_heads_i64", Nd4j.scalar(DataType.INT64, (long) c.heads));
        SDVariable headDim64 = sd.constant("audio_head_dim_i64", Nd4j.scalar(DataType.INT64, (long) c.headDim));
        SDVariable dModel64 = sd.constant("audio_dmodel_i64", Nd4j.scalar(DataType.INT64, (long) c.dModel));
        SDVariable qkvShape = sd.stack(0, batch64, seq64, heads64, headDim64);
        SDVariable btcShape = sd.stack(0, batch64, seq64, dModel64);

        // 3. Whisper encoder blocks
        for (int l = 0; l < c.layers; l++) {
            String p = "encoder.blocks." + l + ".";
            SDVariable normed1 = layerNorm(sd, "audio_attn_ln_" + l, x,
                    weight(sd, resolvedWeights, p + "attn_ln.weight"),
                    optionalWeight(sd, resolvedWeights, p + "attn_ln.bias"),
                    DEFAULT_LN_EPS);

            SDVariable q = linearWithOptionalBias(sd, resolvedWeights, "audio_q_" + l, normed1,
                    p + "attn.query.weight", p + "attn.query.bias", dtype);
            SDVariable k = linearWithOptionalBias(sd, resolvedWeights, "audio_k_" + l, normed1,
                    p + "attn.key.weight", p + "attn.key.bias", dtype);
            SDVariable v = linearWithOptionalBias(sd, resolvedWeights, "audio_v_" + l, normed1,
                    p + "attn.value.weight", p + "attn.value.bias", dtype);

            q = sd.reshape("audio_q_heads_" + l, q, qkvShape);
            k = sd.reshape("audio_k_heads_" + l, k, qkvShape);
            v = sd.reshape("audio_v_heads_" + l, v, qkvShape);

            SDVariable attn = sd.nn().dotProductAttentionV2(
                    "audio_sdpa_" + l, q, v, k, null, null, null, null, null,
                    null, 0.0, 0.0, false, false);
            attn = sd.reshape("audio_attn_btc_" + l, attn, btcShape);
            attn = linearWithOptionalBias(sd, resolvedWeights, "audio_attn_out_" + l, attn,
                    p + "attn.out.weight", p + "attn.out.bias", dtype);
            x = x.add("audio_post_attn_" + l, attn);

            SDVariable normed2 = layerNorm(sd, "audio_mlp_ln_" + l, x,
                    weight(sd, resolvedWeights, p + "mlp_ln.weight"),
                    optionalWeight(sd, resolvedWeights, p + "mlp_ln.bias"),
                    DEFAULT_LN_EPS);
            SDVariable fc1 = linearWithOptionalBias(sd, resolvedWeights, "audio_fc1_" + l, normed2,
                    p + "mlp.0.weight", p + "mlp.0.bias", dtype);
            SDVariable act = exactErfGelu(sd, "audio_gelu_" + l, fc1, dtype);
            SDVariable fc2 = linearWithOptionalBias(sd, resolvedWeights, "audio_fc2_" + l, act,
                    p + "mlp.2.weight", p + "mlp.2.bias", dtype);
            x = x.add("audio_post_mlp_" + l, fc2);
        }

        // 4. Final Whisper LayerNorm
        if (resolvedWeights.containsKey("encoder.ln_post.weight")) {
            x = layerNorm(sd, "audio_ln_post", x,
                    weight(sd, resolvedWeights, "encoder.ln_post.weight"),
                    optionalWeight(sd, resolvedWeights, "encoder.ln_post.bias"),
                    DEFAULT_LN_EPS);
        }

        // 5. Optional MultiModalProjector: linear1 -> ReLU -> linear2 (d_model -> llm_hidden)
        int outDim = c.dModel;
        if (resolvedWeights.containsKey("audio_projection_layer.linear1.weight")
                && resolvedWeights.containsKey("audio_projection_layer.linear2.weight")) {
            SDVariable p1 = linearWithOptionalBias(sd, resolvedWeights, "audio_proj_1", x,
                    "audio_projection_layer.linear1.weight", "audio_projection_layer.linear1.bias", dtype);
            p1 = sd.nn().relu("audio_proj_relu", p1, 0.0);
            x = linearWithOptionalBias(sd, resolvedWeights, "audio_proj_2", p1,
                    "audio_projection_layer.linear2.weight", "audio_projection_layer.linear2.bias", dtype);
            outDim = QuantizedLinear.logicalOutputDim(
                    resolvedWeights, "audio_projection_layer.linear2.weight",
                    resolvedWeights.get("audio_projection_layer.linear2.weight"));
        }

        // 6. Temporal AvgPool1d(kernel_size=audio_pool_step, stride=audio_pool_step)
        SDVariable pooled;
        if (c.poolStep > 1) {
            SDVariable step64 = sd.constant("audio_pool_step_i64", Nd4j.scalar(DataType.INT64, (long) c.poolStep));
            SDVariable outDim64 = sd.constant("audio_out_dim_i64", Nd4j.scalar(DataType.INT64, (long) outDim));
            SDVariable pooledSteps = seq64.div(step64);
            SDVariable usableLen = pooledSteps.mul(step64);
            SDVariable keepIdx = sd.range(
                    sd.constant("pool_trim_0", Nd4j.scalar(DataType.INT64, 0L)),
                    usableLen,
                    sd.constant("pool_trim_1", Nd4j.scalar(DataType.INT64, 1L)),
                    DataType.INT64);
            SDVariable trimmed = sd.gather("audio_pool_trim", cast(x, DataType.FLOAT), keepIdx, 1);
            SDVariable groupedShape = sd.stack(0, batch64, pooledSteps, step64, outDim64);
            SDVariable grouped = sd.reshape("audio_pool_group", trimmed, groupedShape);
            pooled = cast(sd.mean("audio_pool_mean", grouped, false, 2), dtype);
        } else {
            pooled = x;
        }

        sd.identity(OUTPUT_AUDIO_EMBEDS, pooled);
        sd.setOutputs(List.of(OUTPUT_AUDIO_EMBEDS));
        return sd;
    }

    private static SDVariable applyWhisperConv1d(SameDiff sd, Map<String, INDArray> weights, String name,
                                                 SDVariable x, String weightKey, String biasKey, int stride) {
        INDArray w = required(weights, weightKey);
        // Expected SameDiff Conv1D NWC/NCW kernel shape: [kW, inChannels, outChannels]
        // HF PyTorch stores [outChannels, inChannels, kW]; permute (2, 1, 0) when rank-3 matches PyTorch layout.
        SDVariable wVar = cast(weight(sd, weights, weightKey), DataType.FLOAT);
        if (w.rank() == 3 && w.size(2) == 3 && w.size(0) != 3) {
            wVar = sd.permute(name + "_w_perm", wVar, 2, 1, 0);
        }
        Conv1DConfig cfg = Conv1DConfig.builder()
                .k(3)
                .s(stride)
                .p(1)
                .d(1)
                .dataFormat("NCW")
                .paddingMode(PaddingMode.VALID)
                .build();
        SDVariable y = sd.cnn().conv1d(name, x, wVar, cfg);
        if (biasKey != null && weights.containsKey(biasKey)) {
            INDArray b = weights.get(biasKey);
            SDVariable bVar = cast(weight(sd, weights, biasKey), DataType.FLOAT);
            long outCh = b.length();
            bVar = sd.reshape(name + "_bias_ncw", bVar, 1, outCh, 1);
            y = y.add(name + "_biased", bVar);
        }
        return y;
    }

    private static Map<String, INDArray> normalizeAudioWeights(Map<String, INDArray> weights, AudioLayout c) {
        Map<String, INDArray> out = new LinkedHashMap<>(weights);
        // Normalize encoder.positional_embedding to [maxPos, dModel] (GGUF stores [dModel, maxPos])
        INDArray pos = out.get("encoder.positional_embedding");
        if (pos != null && pos.rank() == 2 && pos.size(0) == c.dModel && pos.size(1) != c.dModel) {
            out.put("encoder.positional_embedding", pos.transpose().dup('c'));
        }
        return out;
    }

    @Override
    public Map<String, String> getTensorNamePatterns() {
        Map<String, String> names = new LinkedHashMap<>();
        names.put("encoder.conv1.weight", "encoder.conv1.weight");
        names.put("encoder.conv1.bias", "encoder.conv1.bias");
        names.put("encoder.conv2.weight", "encoder.conv2.weight");
        names.put("encoder.conv2.bias", "encoder.conv2.bias");
        names.put("encoder.positional_embedding", "encoder.positional_embedding");
        names.put("encoder.ln_post.weight", "encoder.ln_post.weight");
        names.put("encoder.ln_post.bias", "encoder.ln_post.bias");
        names.put("audio_projection_layer.linear1.weight", "audio_projection_layer.linear1.weight");
        names.put("audio_projection_layer.linear1.bias", "audio_projection_layer.linear1.bias");
        names.put("audio_projection_layer.linear2.weight", "audio_projection_layer.linear2.weight");
        names.put("audio_projection_layer.linear2.bias", "audio_projection_layer.linear2.bias");
        return names;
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
            throw new IllegalArgumentException("Missing required MiniCPM-o 5.5 audio weight: " + key);
        }
        return value;
    }

    public static final class AudioLayout {
        public final int layers;
        public final int dModel;
        public final int heads;
        public final int headDim;
        public final int ffnDim;
        public final int poolStep;
        public final int nMel;

        public AudioLayout(GGMLMetadata m) {
            Map<String, Object> raw = m != null && m.getRawMetadata() != null
                    ? m.getRawMetadata() : Map.of();
            this.layers = intMeta(raw, RAW_KEY_ENCODER_LAYERS,
                    intMeta(raw, "num_hidden_layers", DEFAULT_LAYERS));
            this.dModel = intMeta(raw, RAW_KEY_D_MODEL, DEFAULT_D_MODEL);
            this.heads = intMeta(raw, RAW_KEY_ENCODER_HEADS, DEFAULT_HEADS);
            this.headDim = this.dModel / Math.max(this.heads, 1);
            this.ffnDim = intMeta(raw, RAW_KEY_ENCODER_FFN_DIM, DEFAULT_FFN_DIM);
            this.poolStep = Math.max(1, intMeta(raw, RAW_KEY_AUDIO_POOL_STEP, DEFAULT_POOL_STEP));
            this.nMel = intMeta(raw, RAW_KEY_N_MEL, DEFAULT_N_MEL);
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
    }
}
