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

package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.safetensors.architecture.DeclarativeSafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.DeepSeekSafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.Glm4MoeSafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.Qwen3NextSafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsMappingSpec;
import org.eclipse.deeplearning4j.safetensors.architecture.StandardDecoderSafeTensorsBuilder;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.ArchitectureRegistry;
import org.nd4j.ggml.architecture.GenericNextNMtpStrategy;
import org.nd4j.ggml.architecture.LLaMAArchitecture;
import org.nd4j.ggml.architecture.ModelArchitecture;
import org.nd4j.ggml.architecture.MtpBlockHost;
import org.nd4j.ggml.architecture.MtpPredictorStrategy;
import org.nd4j.ggml.architecture.MtpPredictorStrategyProvider;
import org.nd4j.ggml.architecture.MtpSpec;
import org.nd4j.ggml.architecture.MtpStrategyRegistry;
import org.nd4j.ggml.architecture.NextNPredictorBuilder;
import org.nd4j.ggml.architecture.QuantizedLinear;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end verification of generic NextN/MTP support, declarative SafeTensors specs,
 * custom architecture/strategy registration, and newly wired SafeTensors+MTP builders
 * (DeepSeek-V3, GLM-4.5 MoE, Qwen3-Next, MiMo, LLaMA).
 */
@DisplayName("Generic MTP strategies, custom architecture registration, and SafeTensors MTP families")
public class TestGenericMtpAndCustomRegistry {

    private static final int HIDDEN = 8;
    private static final int INTERMEDIATE = 16;
    private static final int VOCAB = 16;
    private static final int HEADS = 2;
    private static final int KV_HEADS = 2;
    private static final int HEAD_DIM = 4;
    private static final int SEQ = 3;
    private static final long MAX_KV = 8L;

    private static final class SynthWeights {
        private final Map<String, INDArray> map = new LinkedHashMap<>();
        private int phase = 1;

        INDArray rand(double scale, long... shape) {
            long n = 1;
            for (long s : shape) n *= s;
            float[] data = new float[(int) n];
            int p = phase++;
            for (int i = 0; i < data.length; i++) {
                data[i] = (float) (scale * Math.sin(0.57 * i + 1.93 * p + 0.25 * Math.cos(1.3 * i * p)));
            }
            return Nd4j.createFromArray(data).reshape(shape);
        }

        void proj(String key, long... shape) {
            map.put(key, rand(0.25, shape));
        }

        void norm(String key, long size) {
            float[] data = new float[(int) size];
            int p = phase++;
            for (int i = 0; i < data.length; i++) {
                data[i] = (float) (1.0 + 0.08 * Math.sin(1.1 * i + p));
            }
            map.put(key, Nd4j.createFromArray(data));
        }

        void zeroCenteredNorm(String key, long size) {
            float[] data = new float[(int) size];
            int p = phase++;
            for (int i = 0; i < data.length; i++) {
                data[i] = (float) (0.08 * Math.sin(1.1 * i + p));
            }
            map.put(key, Nd4j.createFromArray(data));
        }

        void bias(String key, long size) {
            map.put(key, rand(0.05, size));
        }

        Map<String, INDArray> build() {
            return map;
        }
    }

    private static ConversionOptions f32Options() {
        return ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .lastPositionLogitsOnly(false)
                .build();
    }

    private static Map<String, INDArray> runMtpForward(SameDiff sd, long[] tokenIds, long posOffset,
                                                       int kvHeads, int keyDim, int valDim) {
        int seq = tokenIds.length;
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("mtp_input_ids", Nd4j.createFromArray(tokenIds).reshape(1, seq));
        INDArray hidden = Nd4j.linspace(DataType.FLOAT, -0.5, 0.5, (long) seq * HIDDEN)
                .reshape(1, seq, HIDDEN);
        inputs.put("mtp_target_hidden_states", hidden);
        inputs.put("mtp_position_offset", Nd4j.scalar(DataType.INT64, posOffset));
        inputs.put("mtp_cache_position", Nd4j.scalar(DataType.INT64, posOffset));
        inputs.put("mtp_causal_mask", DecoderInputBuilder.buildInGraphCausalMask(seq, MAX_KV, DataType.FLOAT));
        inputs.put("mtp_past_key_values.0.key", Nd4j.zeros(DataType.FLOAT, 1, MAX_KV, kvHeads, keyDim));
        inputs.put("mtp_past_key_values.0.value", Nd4j.zeros(DataType.FLOAT, 1, MAX_KV, kvHeads, valDim));
        return sd.output(inputs, "mtp_logits", "mtp_hidden_states", "mtp_key_states", "mtp_value_states");
    }

    private static void assertAllFinite(INDArray arr, String label) {
        assertNotNull(arr, label + " must not be null");
        float[] vals = arr.castTo(DataType.FLOAT).data().asFloat();
        for (int i = 0; i < vals.length; i++) {
            assertTrue(Float.isFinite(vals[i]), label + "[" + i + "] was non-finite: " + vals[i]);
        }
    }

    private static Map<String, INDArray> standardGgufWeights(int totalLayers, boolean withNextn, boolean splitEh) {
        SynthWeights w = new SynthWeights();
        w.proj("token_embd.weight", VOCAB, HIDDEN);
        w.norm("output_norm.weight", HIDDEN);
        w.proj("output.weight", VOCAB, HIDDEN);
        for (int i = 0; i < totalLayers; i++) {
            String p = "blk." + i;
            w.norm(p + ".attn_norm.weight", HIDDEN);
            w.proj(p + ".attn_q.weight", (long) HEADS * HEAD_DIM, HIDDEN);
            w.proj(p + ".attn_k.weight", (long) KV_HEADS * HEAD_DIM, HIDDEN);
            w.proj(p + ".attn_v.weight", (long) KV_HEADS * HEAD_DIM, HIDDEN);
            w.proj(p + ".attn_output.weight", HIDDEN, (long) HEADS * HEAD_DIM);
            w.norm(p + ".ffn_norm.weight", HIDDEN);
            w.proj(p + ".ffn_gate.weight", INTERMEDIATE, HIDDEN);
            w.proj(p + ".ffn_up.weight", INTERMEDIATE, HIDDEN);
            w.proj(p + ".ffn_down.weight", HIDDEN, INTERMEDIATE);
        }
        if (withNextn) {
            String np = "blk." + (totalLayers - 1) + ".nextn";
            w.norm(np + ".enorm.weight", HIDDEN);
            w.norm(np + ".hnorm.weight", HIDDEN);
            w.norm(np + ".shared_head_norm.weight", HIDDEN);
            if (splitEh) {
                w.proj(np + ".e_proj.weight", HIDDEN, HIDDEN);
                w.proj(np + ".h_proj.weight", HIDDEN, HIDDEN);
            } else {
                w.proj(np + ".eh_proj.weight", HIDDEN, 2L * HIDDEN);
            }
        }
        return w.build();
    }

    // ========================================================================
    // 1. GenericNextNMtpStrategy + MtpSpec (EMBED_FIRST vs HIDDEN_FIRST, pos0 mask, split e/h, multi-layer)
    // ========================================================================

    @Test
    @DisplayName("MtpSpec EMBED_FIRST vs HIDDEN_FIRST matches column-swapped eh_proj exactly")
    void mtpSpecConcatOrderAndPositionZeroMasking() {
        Map<String, INDArray> baseWeights = standardGgufWeights(2, true, false);
        INDArray ehOrig = baseWeights.get("blk.1.nextn.eh_proj.weight");
        // Swap left and right [HIDDEN, HIDDEN] halves so HIDDEN_FIRST([h, e]) * W_swapped == EMBED_FIRST([e, h]) * W
        INDArray left = ehOrig.get(NDArrayIndex.all(), NDArrayIndex.interval(0, HIDDEN));
        INDArray right = ehOrig.get(NDArrayIndex.all(), NDArrayIndex.interval(HIDDEN, 2 * HIDDEN));
        INDArray ehSwapped = Nd4j.concat(1, right, left);

        Map<String, INDArray> swappedWeights = new LinkedHashMap<>(baseWeights);
        swappedWeights.put("blk.1.nextn.eh_proj.weight", ehSwapped);

        Map<String, Object> rawEmbedFirst = new LinkedHashMap<>();
        rawEmbedFirst.put("llama.nextn_predict_layers", 1);
        rawEmbedFirst.put("llama.mtp.hidden_states_first", false);
        rawEmbedFirst.put("llama.mtp.mask_position_zero", false);

        Map<String, Object> rawHiddenFirst = new LinkedHashMap<>();
        rawHiddenFirst.put("llama.nextn_predict_layers", 1);
        rawHiddenFirst.put("llama.mtp.hidden_states_first", true);
        rawHiddenFirst.put("llama.mtp.mask_position_zero", false);

        GGMLMetadata metaE = GGMLMetadata.builder()
                .architecture("llama").numLayers(2).hiddenSize(HIDDEN).intermediateSize(INTERMEDIATE)
                .numAttentionHeads(HEADS).numKVHeads(KV_HEADS).attentionKeyLength(HEAD_DIM)
                .vocabSize(VOCAB).contextLength(32).ropeDimensionCount(HEAD_DIM).ropeType(0)
                .rawMetadata(rawEmbedFirst).build();
        GGMLMetadata metaH = GGMLMetadata.builder()
                .architecture("llama").numLayers(2).hiddenSize(HIDDEN).intermediateSize(INTERMEDIATE)
                .numAttentionHeads(HEADS).numKVHeads(KV_HEADS).attentionKeyLength(HEAD_DIM)
                .vocabSize(VOCAB).contextLength(32).ropeDimensionCount(HEAD_DIM).ropeType(0)
                .rawMetadata(rawHiddenFirst).build();

        LLaMAArchitecture llama = new LLaMAArchitecture();
        SameDiff sdE = llama.buildGraph(metaE, baseWeights, f32Options());
        SameDiff sdH = llama.buildGraph(metaH, swappedWeights, f32Options());

        assertTrue(GenerationPipeline.hasBundledMtpGraph(sdE));
        assertTrue(GenerationPipeline.hasBundledMtpGraph(sdH));

        long[] ids = {2L, 5L, 9L};
        Map<String, INDArray> outE = runMtpForward(sdE, ids, 0L, KV_HEADS, HEAD_DIM, HEAD_DIM);
        Map<String, INDArray> outH = runMtpForward(sdH, ids, 0L, KV_HEADS, HEAD_DIM, HEAD_DIM);

        assertAllFinite(outE.get("mtp_logits"), "embedFirst logits");
        assertAllFinite(outH.get("mtp_logits"), "hiddenFirst logits");
        double maxDiff = outE.get("mtp_logits").sub(outH.get("mtp_logits")).amaxNumber().doubleValue();
        assertTrue(maxDiff < 1e-4, "Swapped HIDDEN_FIRST must match EMBED_FIRST, maxDiff=" + maxDiff);

        // Verify maskPositionZero zeros token embedding at absPos == 0 only
        Map<String, Object> rawMasked = new LinkedHashMap<>();
        rawMasked.put("llama.nextn_predict_layers", 1);
        rawMasked.put("llama.mtp.hidden_states_first", true);
        rawMasked.put("llama.mtp.mask_position_zero", true);
        GGMLMetadata metaMasked = GGMLMetadata.builder()
                .architecture("llama").numLayers(2).hiddenSize(HIDDEN).intermediateSize(INTERMEDIATE)
                .numAttentionHeads(HEADS).numKVHeads(KV_HEADS).attentionKeyLength(HEAD_DIM)
                .vocabSize(VOCAB).contextLength(32).ropeDimensionCount(HEAD_DIM).ropeType(0)
                .rawMetadata(rawMasked).build();
        SameDiff sdMasked = llama.buildGraph(metaMasked, swappedWeights, f32Options());

        INDArray logitsA = runMtpForward(sdMasked, new long[]{1L, 5L, 9L}, 0L, KV_HEADS, HEAD_DIM, HEAD_DIM)
                .get("mtp_logits");
        INDArray logitsB = runMtpForward(sdMasked, new long[]{14L, 5L, 9L}, 0L, KV_HEADS, HEAD_DIM, HEAD_DIM)
                .get("mtp_logits");
        double row0Diff = logitsA.get(NDArrayIndex.point(0), NDArrayIndex.point(0), NDArrayIndex.all())
                .sub(logitsB.get(NDArrayIndex.point(0), NDArrayIndex.point(0), NDArrayIndex.all()))
                .amaxNumber().doubleValue();
        assertTrue(row0Diff < 1e-5, "Position 0 must be invariant to token id when maskPositionZero=true, diff=" + row0Diff);
    }

    @Test
    @DisplayName("Split e_proj + h_proj matches fused eh_proj = concat([e_proj, h_proj])")
    void splitProjectionMatchesFusedEhProj() {
        Map<String, INDArray> splitWeights = standardGgufWeights(2, true, true);
        INDArray eProj = splitWeights.get("blk.1.nextn.e_proj.weight");
        INDArray hProj = splitWeights.get("blk.1.nextn.h_proj.weight");

        Map<String, INDArray> fusedWeights = new LinkedHashMap<>(splitWeights);
        fusedWeights.remove("blk.1.nextn.e_proj.weight");
        fusedWeights.remove("blk.1.nextn.h_proj.weight");
        fusedWeights.put("blk.1.nextn.eh_proj.weight", Nd4j.concat(1, eProj, hProj));

        Map<String, Object> raw = Map.of("llama.nextn_predict_layers", 1);
        GGMLMetadata meta = GGMLMetadata.builder()
                .architecture("llama").numLayers(2).hiddenSize(HIDDEN).intermediateSize(INTERMEDIATE)
                .numAttentionHeads(HEADS).numKVHeads(KV_HEADS).attentionKeyLength(HEAD_DIM)
                .vocabSize(VOCAB).contextLength(32).ropeDimensionCount(HEAD_DIM).ropeType(0)
                .rawMetadata(raw).build();

        LLaMAArchitecture llama = new LLaMAArchitecture();
        SameDiff sdSplit = llama.buildGraph(meta, splitWeights, f32Options());
        SameDiff sdFused = llama.buildGraph(meta, fusedWeights, f32Options());

        assertTrue(GenerationPipeline.hasBundledMtpGraph(sdSplit));
        assertTrue(GenerationPipeline.hasBundledMtpGraph(sdFused));

        long[] ids = {3L, 7L, 11L};
        INDArray outSplit = runMtpForward(sdSplit, ids, 0L, KV_HEADS, HEAD_DIM, HEAD_DIM).get("mtp_logits");
        INDArray outFused = runMtpForward(sdFused, ids, 0L, KV_HEADS, HEAD_DIM, HEAD_DIM).get("mtp_logits");
        double maxDiff = outSplit.sub(outFused).amaxNumber().doubleValue();
        assertTrue(maxDiff < 1e-4, "Split e_proj+h_proj must match fused eh_proj, maxDiff=" + maxDiff);
    }

    @Test
    @DisplayName("Multi-layer MTP checkpoint (numMtpLayers=3) binds layer 0 to single-layer native ABI")
    void multiLayerMtpCheckpointBuildsAndRunsLayerZero() {
        // 1 trunk layer + 3 MTP layers = 4 total layers; layer 1 is MTP layer 0
        Map<String, INDArray> weights = standardGgufWeights(2, true, false);
        Map<String, Object> raw = Map.of("llama.nextn_predict_layers", 3);
        GGMLMetadata meta = GGMLMetadata.builder()
                .architecture("llama").numLayers(4).hiddenSize(HIDDEN).intermediateSize(INTERMEDIATE)
                .numAttentionHeads(HEADS).numKVHeads(KV_HEADS).attentionKeyLength(HEAD_DIM)
                .vocabSize(VOCAB).contextLength(32).ropeDimensionCount(HEAD_DIM).ropeType(0)
                .rawMetadata(raw).build();

        LLaMAArchitecture llama = new LLaMAArchitecture();
        ArchitectureConfig cfg = llama.getConfig(meta);
        assertEquals(1, cfg.getNumLayers());
        assertEquals(3, cfg.getNumMtpLayers());

        SameDiff sd = llama.buildGraph(meta, weights, f32Options());
        assertTrue(GenerationPipeline.hasBundledMtpGraph(sd));
        Map<String, INDArray> out = runMtpForward(sd, new long[]{1L, 2L, 3L}, 0L, KV_HEADS, HEAD_DIM, HEAD_DIM);
        assertAllFinite(out.get("mtp_logits"), "multi-layer MTP layer-0 logits");
        assertArrayEquals(new long[]{1, 3, VOCAB}, out.get("mtp_logits").shape());
    }

    // ========================================================================
    // 2. Non-LLaMA MtpBlockHost + Custom Architecture & Strategy Registration
    // ========================================================================

    @Test
    @DisplayName("Custom non-LLaMA MtpBlockHost + ArchitectureRegistry & MtpStrategyRegistry SPI lifecycle")
    void customMtpBlockHostAndRegistries() {
        String customArchName = "acme_custom_host_test";
        ModelArchitecture customHost = new CustomHostArchitecture(customArchName);
        MtpPredictorStrategyProvider customProvider = new MtpPredictorStrategyProvider() {
            @Override
            public Set<String> getSupportedArchitectures() {
                return Set.of(customArchName);
            }

            @Override
            public MtpPredictorStrategy create(MtpBlockHost host, ArchitectureConfig config) {
                return new GenericNextNMtpStrategy("AcmeCustom", host, MtpSpec.hiddenFirst());
            }
        };

        try {
            ArchitectureRegistry.register(customHost, false);
            assertThrows(IllegalStateException.class, () -> ArchitectureRegistry.register(customHost, false));
            ArchitectureRegistry.register(customHost, true);

            MtpStrategyRegistry.register(customProvider, false);
            assertThrows(IllegalStateException.class, () -> MtpStrategyRegistry.register(customProvider, false));
            MtpStrategyRegistry.register(customProvider, true);

            GGMLMetadata meta = GGMLMetadata.builder()
                    .architecture(customArchName).numLayers(2).hiddenSize(HIDDEN).intermediateSize(INTERMEDIATE)
                    .numAttentionHeads(HEADS).numKVHeads(KV_HEADS).attentionKeyLength(HEAD_DIM)
                    .vocabSize(VOCAB).contextLength(32).ropeDimensionCount(HEAD_DIM).ropeType(0)
                    .rawMetadata(Map.of(customArchName + ".nextn_predict_layers", 1)).build();

            ModelArchitecture detected = ArchitectureRegistry.detectArchitecture(meta);
            assertSame(customHost, detected);

            SameDiff sd = detected.buildGraph(meta, standardGgufWeights(2, true, false), f32Options());
            assertTrue(GenerationPipeline.hasBundledMtpGraph(sd));
            assertNotNull(sd.getVariable("mtp_embedded_pos0_masked"));
        } finally {
            ArchitectureRegistry.unregister(customArchName);
            MtpStrategyRegistry.unregister(customArchName);
        }
        assertNull(ArchitectureRegistry.getArchitecture(customArchName));
        assertFalse(MtpStrategyRegistry.hasStrategy(customArchName));
    }

    /** Minimal standalone ModelArchitecture + MtpBlockHost that does NOT extend LLaMAArchitecture. */
    private static final class CustomHostArchitecture implements ModelArchitecture, MtpBlockHost {
        private final String name;

        CustomHostArchitecture(String name) {
            this.name = name;
        }

        @Override
        public String getName() {
            return name;
        }

        @Override
        public Set<String> getSupportedVariants() {
            return Set.of(name);
        }

        @Override
        public boolean canHandle(GGMLMetadata metadata) {
            return metadata != null && name.equalsIgnoreCase(metadata.getArchitecture());
        }

        @Override
        public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
            ArchitectureConfig config = getConfig(metadata);
            DataType dtype = options.getTargetDataType();
            SameDiff sd = SameDiff.create();
            SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
            SDVariable tokEmbed = sd.var("token_embd.weight", weights.get("token_embd.weight"));
            SDVariable lmHead = sd.var("output.weight", weights.get("output.weight"));
            SDVariable hidden = sd.gather("embedded", tokEmbed, inputIds, 0).castTo(dtype);
            hidden = buildMtpNorm(sd, hidden, "model.norm", "output_norm", weights, config, dtype);
            sd.identity("target_hidden_states", hidden);
            QuantizedLinear.matMulFloatOutput(sd, "logits", hidden, lmHead, weights, "output.weight", dtype);

            List<String> outputs = new ArrayList<>(List.of("logits", "target_hidden_states"));
            if (config.getNumMtpLayers() > 0) {
                MtpPredictorStrategy strategy = MtpStrategyRegistry.resolve(name, this, config);
                assertNotNull(strategy, "Custom MTP strategy must resolve");
                NextNPredictorBuilder.build(this, strategy, sd, config, weights, dtype, tokEmbed, lmHead, outputs);
            }
            sd.setOutputs(outputs);
            return sd;
        }

        @Override
        public SDVariable buildMtpNorm(SameDiff sd, SDVariable input, String normName, String weightPrefix,
                                       Map<String, INDArray> weights, ArchitectureConfig config, DataType dtype) {
            SDVariable gamma = sd.var(normName + ".weight", weights.get(weightPrefix + ".weight"));
            SDVariable out = new RmsNorm(sd, input, gamma, config.getLayerNormEpsilon()).outputVariable();
            return sd.updateVariableNameAndReference(out, normName);
        }

        @Override
        public SDVariable buildMtpDecoderBlock(SameDiff sd, SDVariable input, int layerIdx,
                                               ArchitectureConfig config, Map<String, INDArray> weights,
                                               DataType dtype, SDVariable positionOffset,
                                               SDVariable cachePosition, SDVariable causalMask,
                                               SDVariable keyCache, SDVariable valueCache) {
            // Minimal block producing k_rope_<layerIdx> and v_heads_<layerIdx> via QuantizedLinear
            String p = "blk." + layerIdx;
            SDVariable wk = sd.var("k_" + layerIdx, weights.get(p + ".attn_k.weight"));
            SDVariable wv = sd.var("v_" + layerIdx, weights.get(p + ".attn_v.weight"));
            SDVariable k = QuantizedLinear.matMul(sd, "k_proj_" + layerIdx, input, wk, weights, p + ".attn_k.weight", dtype);
            SDVariable v = QuantizedLinear.matMul(sd, "v_proj_" + layerIdx, input, wv, weights, p + ".attn_v.weight", dtype);
            SDVariable kHeads = sd.reshape("k_rope_" + layerIdx, k, 1, -1, config.getNumKVHeads(), config.getHeadDimension());
            SDVariable vHeads = sd.reshape("v_heads_" + layerIdx, v, 1, -1, config.getNumKVHeads(), config.getHeadDimension());
            // Keep kHeads/vHeads referenced on the graph
            assertNotNull(kHeads);
            assertNotNull(vHeads);
            return input;
        }

        @Override
        public Map<String, String> getTensorNamePatterns() {
            return Map.of();
        }
    }

    // ========================================================================
    // 3. Declarative JSON SafeTensorsMappingSpec + Custom Regex Rules + MTP
    // ========================================================================

    @Test
    @DisplayName("Declarative SafeTensorsMappingSpec registers a zero-code custom SafeTensors+MTP architecture from JSON")
    void declarativeJsonSpecBuildsAndRunsMtpGraph() {
        String specName = "acme_json_mtp_test";
        String archClass = "AcmeJsonMtpForCausalLM";
        String json = "{\n"
                + "  \"name\": \"" + specName + "\",\n"
                + "  \"supportedArchitectures\": [\"" + archClass + "\"],\n"
                + "  \"targetGgmlArchitecture\": \"llama\",\n"
                + "  \"rmsNormPlusOne\": false,\n"
                + "  \"defaultRopeType\": 0,\n"
                + "  \"weightRules\": [\n"
                + "    {\"pattern\": \"^acme\\\\.blocks\\\\.(\\\\d+)\\\\.q_linear$\", \"replacement\": \"blk.$1.attn_q.weight\", \"kind\": \"LINEAR\"}\n"
                + "  ],\n"
                + "  \"mtp\": {\n"
                + "    \"enabled\": true,\n"
                + "    \"concatOrder\": \"HIDDEN_FIRST\",\n"
                + "    \"maskPositionZero\": true\n"
                + "  }\n"
                + "}";

        try {
            DeclarativeSafeTensorsArchitecture registered = SafeTensorsArchitectureRegistry.registerSpecFromJson(json);
            assertNotNull(registered);
            assertEquals(specName, registered.getName());

            Map<String, Object> hfConfig = new LinkedHashMap<>();
            hfConfig.put("architectures", List.of(archClass));
            hfConfig.put("model_type", specName);
            hfConfig.put("num_hidden_layers", 1);
            hfConfig.put("hidden_size", HIDDEN);
            hfConfig.put("intermediate_size", INTERMEDIATE);
            hfConfig.put("num_attention_heads", HEADS);
            hfConfig.put("num_key_value_heads", KV_HEADS);
            hfConfig.put("head_dim", HEAD_DIM);
            hfConfig.put("vocab_size", VOCAB);
            hfConfig.put("max_position_embeddings", 32);
            hfConfig.put("num_nextn_predict_layers", 1);
            hfConfig.put("torch_dtype", "float32");

            SafeTensorsArchitecture detected = SafeTensorsArchitectureRegistry.detect(hfConfig);
            assertSame(registered, detected);

            Map<String, INDArray> hfWeights = standardHfWeights(1, true, false);
            // Move layer 0 q_proj to custom HF key to verify regex weightRules execution
            INDArray q0 = hfWeights.remove("model.layers.0.self_attn.q_proj.weight");
            hfWeights.put("acme.blocks.0.q_linear.weight", q0);

            SameDiff sd = detected.buildGraph(hfWeights, hfConfig);
            assertTrue(GenerationPipeline.hasBundledMtpGraph(sd));
            assertNotNull(sd.getVariable("mtp_embedded_pos0_masked"));

            Map<String, INDArray> out = runMtpForward(sd, new long[]{1L, 4L, 6L}, 0L, KV_HEADS, HEAD_DIM, HEAD_DIM);
            assertAllFinite(out.get("mtp_logits"), "declarative spec MTP logits");
            assertArrayEquals(new long[]{1, SEQ, VOCAB}, out.get("mtp_logits").shape());
        } finally {
            SafeTensorsArchitectureRegistry.unregister(specName);
            SafeTensorsArchitectureRegistry.unregister(archClass);
        }
    }

    // ========================================================================
    // 4. Built-in SafeTensors + MTP Builders: DeepSeek-V3, GLM-4.5 MoE, Qwen3-Next, MiMo, LLaMA
    // ========================================================================

    @Test
    @DisplayName("DeepSeekSafeTensorsBuilder builds MLA + MoE + NextN/MTP graph and executes forward")
    void deepSeekSafeTensorsWithMtp() {
        int qLora = 4;
        int kvLora = 4;
        int nope = 2;
        int rope = 4;
        int vDim = 3;
        int experts = 4;
        int expertsPerTok = 2;
        int expInter = 6;
        int trunkLayers = 2;

        Map<String, Object> hfConfig = new LinkedHashMap<>();
        hfConfig.put("architectures", List.of("DeepseekV3ForCausalLM"));
        hfConfig.put("model_type", "deepseek_v3");
        hfConfig.put("num_hidden_layers", trunkLayers);
        hfConfig.put("hidden_size", HIDDEN);
        hfConfig.put("intermediate_size", INTERMEDIATE);
        hfConfig.put("moe_intermediate_size", expInter);
        hfConfig.put("num_attention_heads", HEADS);
        hfConfig.put("num_key_value_heads", HEADS);
        hfConfig.put("q_lora_rank", qLora);
        hfConfig.put("kv_lora_rank", kvLora);
        hfConfig.put("qk_nope_head_dim", nope);
        hfConfig.put("qk_rope_head_dim", rope);
        hfConfig.put("v_head_dim", vDim);
        hfConfig.put("vocab_size", VOCAB);
        hfConfig.put("max_position_embeddings", 32);
        hfConfig.put("rms_norm_eps", 1e-6f);
        hfConfig.put("n_routed_experts", experts);
        hfConfig.put("num_experts_per_tok", expertsPerTok);
        hfConfig.put("n_shared_experts", 1);
        hfConfig.put("first_k_dense_replace", 1);
        hfConfig.put("scoring_func", "sigmoid");
        hfConfig.put("norm_topk_prob", true);
        hfConfig.put("routed_scaling_factor", 2.5f);
        hfConfig.put("n_group", 2);
        hfConfig.put("topk_group", 1);
        hfConfig.put("num_nextn_predict_layers", 1);
        hfConfig.put("torch_dtype", "float32");

        SafeTensorsArchitecture detected = SafeTensorsArchitectureRegistry.detect(hfConfig);
        assertNotNull(detected);
        assertEquals(DeepSeekSafeTensorsBuilder.class, detected.getClass());

        SynthWeights w = new SynthWeights();
        w.proj("model.embed_tokens.weight", VOCAB, HIDDEN);
        w.norm("model.norm.weight", HIDDEN);
        w.proj("lm_head.weight", VOCAB, HIDDEN);
        for (int i = 0; i < trunkLayers + 1; i++) {
            String lp = "model.layers." + i + ".";
            w.norm(lp + "input_layernorm.weight", HIDDEN);
            w.proj(lp + "self_attn.q_a_proj.weight", qLora, HIDDEN);
            w.norm(lp + "self_attn.q_a_layernorm.weight", qLora);
            w.proj(lp + "self_attn.q_b_proj.weight", (long) HEADS * (nope + rope), qLora);
            w.proj(lp + "self_attn.kv_a_proj_with_mqa.weight", kvLora + rope, HIDDEN);
            w.norm(lp + "self_attn.kv_a_layernorm.weight", kvLora);
            w.proj(lp + "self_attn.kv_b_proj.weight", (long) HEADS * (nope + vDim), kvLora);
            w.proj(lp + "self_attn.o_proj.weight", HIDDEN, (long) HEADS * vDim);
            w.norm(lp + "post_attention_layernorm.weight", HIDDEN);
            if (i < 1) {
                w.proj(lp + "mlp.gate_proj.weight", INTERMEDIATE, HIDDEN);
                w.proj(lp + "mlp.up_proj.weight", INTERMEDIATE, HIDDEN);
                w.proj(lp + "mlp.down_proj.weight", HIDDEN, INTERMEDIATE);
            } else {
                w.proj(lp + "mlp.gate.weight", experts, HIDDEN);
                w.bias(lp + "mlp.gate.e_score_correction_bias", experts);
                for (int e = 0; e < experts; e++) {
                    w.proj(lp + "mlp.experts." + e + ".gate_proj.weight", expInter, HIDDEN);
                    w.proj(lp + "mlp.experts." + e + ".up_proj.weight", expInter, HIDDEN);
                    w.proj(lp + "mlp.experts." + e + ".down_proj.weight", HIDDEN, expInter);
                }
                w.proj(lp + "mlp.shared_experts.gate_proj.weight", expInter, HIDDEN);
                w.proj(lp + "mlp.shared_experts.up_proj.weight", expInter, HIDDEN);
                w.proj(lp + "mlp.shared_experts.down_proj.weight", HIDDEN, expInter);
            }
        }
        String mtp = "model.layers." + trunkLayers + ".";
        w.norm(mtp + "enorm.weight", HIDDEN);
        w.norm(mtp + "hnorm.weight", HIDDEN);
        w.proj(mtp + "eh_proj.weight", HIDDEN, 2L * HIDDEN);
        w.norm(mtp + "shared_head.norm.weight", HIDDEN);
        w.proj(mtp + "shared_head.head.weight", VOCAB, HIDDEN);

        SameDiff sd = detected.buildGraph(w.build(), hfConfig);
        assertTrue(GenerationPipeline.hasBundledMtpGraph(sd));
        Map<String, INDArray> out = runMtpForward(sd, new long[]{1L, 3L, 5L}, 0L, 1, kvLora + rope, kvLora + rope);
        assertAllFinite(out.get("mtp_logits"), "DeepSeek SafeTensors MTP logits");
        assertArrayEquals(new long[]{1, SEQ, VOCAB}, out.get("mtp_logits").shape());
    }

    @Test
    @DisplayName("Glm4MoeSafeTensorsBuilder builds GQA + QKV bias + QK norm + MoE + NextN/MTP graph")
    void glm4MoeSafeTensorsWithMtp() {
        int experts = 4;
        int expertsPerTok = 2;
        int expInter = 6;
        int trunkLayers = 2;

        Map<String, Object> hfConfig = new LinkedHashMap<>();
        hfConfig.put("architectures", List.of("Glm4MoeForCausalLM"));
        hfConfig.put("model_type", "glm4_moe");
        hfConfig.put("num_hidden_layers", trunkLayers);
        hfConfig.put("hidden_size", HIDDEN);
        hfConfig.put("intermediate_size", INTERMEDIATE);
        hfConfig.put("moe_intermediate_size", expInter);
        hfConfig.put("num_attention_heads", HEADS);
        hfConfig.put("num_key_value_heads", 1);
        hfConfig.put("head_dim", HEAD_DIM);
        hfConfig.put("partial_rotary_factor", 0.5f);
        hfConfig.put("vocab_size", VOCAB);
        hfConfig.put("max_position_embeddings", 32);
        hfConfig.put("rms_norm_eps", 1e-5f);
        hfConfig.put("n_routed_experts", experts);
        hfConfig.put("num_experts_per_tok", expertsPerTok);
        hfConfig.put("n_shared_experts", 1);
        hfConfig.put("first_k_dense_replace", 1);
        hfConfig.put("norm_topk_prob", true);
        hfConfig.put("num_nextn_predict_layers", 1);
        hfConfig.put("torch_dtype", "float32");

        SafeTensorsArchitecture detected = SafeTensorsArchitectureRegistry.detect(hfConfig);
        assertNotNull(detected);
        assertEquals(Glm4MoeSafeTensorsBuilder.class, detected.getClass());

        SynthWeights w = new SynthWeights();
        w.proj("model.embed_tokens.weight", VOCAB, HIDDEN);
        w.norm("model.norm.weight", HIDDEN);
        w.proj("lm_head.weight", VOCAB, HIDDEN);
        for (int i = 0; i < trunkLayers + 1; i++) {
            String lp = "model.layers." + i + ".";
            w.norm(lp + "input_layernorm.weight", HIDDEN);
            w.proj(lp + "self_attn.q_proj.weight", (long) HEADS * HEAD_DIM, HIDDEN);
            w.bias(lp + "self_attn.q_proj.bias", (long) HEADS * HEAD_DIM);
            w.proj(lp + "self_attn.k_proj.weight", HEAD_DIM, HIDDEN);
            w.bias(lp + "self_attn.k_proj.bias", HEAD_DIM);
            w.proj(lp + "self_attn.v_proj.weight", HEAD_DIM, HIDDEN);
            w.bias(lp + "self_attn.v_proj.bias", HEAD_DIM);
            w.proj(lp + "self_attn.o_proj.weight", HIDDEN, (long) HEADS * HEAD_DIM);
            w.norm(lp + "self_attn.q_norm.weight", HEAD_DIM);
            w.norm(lp + "self_attn.k_norm.weight", HEAD_DIM);
            w.norm(lp + "post_attention_layernorm.weight", HIDDEN);
            if (i < 1) {
                w.proj(lp + "mlp.gate_proj.weight", INTERMEDIATE, HIDDEN);
                w.proj(lp + "mlp.up_proj.weight", INTERMEDIATE, HIDDEN);
                w.proj(lp + "mlp.down_proj.weight", HIDDEN, INTERMEDIATE);
            } else {
                w.proj(lp + "mlp.gate.weight", experts, HIDDEN);
                w.bias(lp + "mlp.gate.e_score_correction_bias", experts);
                for (int e = 0; e < experts; e++) {
                    w.proj(lp + "mlp.experts." + e + ".gate_proj.weight", expInter, HIDDEN);
                    w.proj(lp + "mlp.experts." + e + ".up_proj.weight", expInter, HIDDEN);
                    w.proj(lp + "mlp.experts." + e + ".down_proj.weight", HIDDEN, expInter);
                }
                w.proj(lp + "mlp.shared_experts.gate_proj.weight", expInter, HIDDEN);
                w.proj(lp + "mlp.shared_experts.up_proj.weight", expInter, HIDDEN);
                w.proj(lp + "mlp.shared_experts.down_proj.weight", HIDDEN, expInter);
            }
        }
        String mtp = "model.layers." + trunkLayers + ".";
        w.norm(mtp + "enorm.weight", HIDDEN);
        w.norm(mtp + "hnorm.weight", HIDDEN);
        w.proj(mtp + "eh_proj.weight", HIDDEN, 2L * HIDDEN);
        w.norm(mtp + "shared_head.norm.weight", HIDDEN);

        SameDiff sd = detected.buildGraph(w.build(), hfConfig);
        assertTrue(GenerationPipeline.hasBundledMtpGraph(sd));
        Map<String, INDArray> out = runMtpForward(sd, new long[]{2L, 4L, 6L}, 0L, 1, HEAD_DIM, HEAD_DIM);
        assertAllFinite(out.get("mtp_logits"), "GLM-4.5 SafeTensors MTP logits");
        assertArrayEquals(new long[]{1, SEQ, VOCAB}, out.get("mtp_logits").shape());
    }

    @Test
    @DisplayName("Qwen3NextSafeTensorsBuilder builds full-attention MoE + NextN/MTP graph")
    void qwen3NextSafeTensorsWithMtp() {
        int experts = 4;
        int expertsPerTok = 2;
        int expInter = 6;
        int trunkLayers = 1;

        Map<String, Object> hfConfig = new LinkedHashMap<>();
        hfConfig.put("architectures", List.of("Qwen3NextForCausalLM"));
        hfConfig.put("model_type", "qwen3_next");
        hfConfig.put("num_hidden_layers", trunkLayers);
        hfConfig.put("hidden_size", HIDDEN);
        hfConfig.put("intermediate_size", INTERMEDIATE);
        hfConfig.put("moe_intermediate_size", expInter);
        hfConfig.put("shared_expert_intermediate_size", expInter);
        hfConfig.put("num_attention_heads", HEADS);
        hfConfig.put("num_key_value_heads", KV_HEADS);
        hfConfig.put("head_dim", HEAD_DIM);
        hfConfig.put("partial_rotary_factor", 0.5f);
        hfConfig.put("full_attention_interval", 1);
        hfConfig.put("linear_num_key_heads", 2);
        hfConfig.put("linear_num_value_heads", 4);
        hfConfig.put("vocab_size", VOCAB);
        hfConfig.put("max_position_embeddings", 32);
        hfConfig.put("rms_norm_eps", 1e-6f);
        hfConfig.put("num_experts", experts);
        hfConfig.put("num_experts_per_tok", expertsPerTok);
        hfConfig.put("mtp_num_hidden_layers", 1);
        hfConfig.put("torch_dtype", "float32");

        SafeTensorsArchitecture detected = SafeTensorsArchitectureRegistry.detect(hfConfig);
        assertNotNull(detected);
        assertEquals(Qwen3NextSafeTensorsBuilder.class, detected.getClass());

        SynthWeights w = new SynthWeights();
        w.proj("model.embed_tokens.weight", VOCAB, HIDDEN);
        w.zeroCenteredNorm("model.norm.weight", HIDDEN);
        w.proj("lm_head.weight", VOCAB, HIDDEN);

        // Layer 0 (trunk) + mtp.layers.0 (predictor) — both gated full-attention + routed MoE
        for (String lp : List.of("model.layers.0.", "mtp.layers.0.")) {
            w.zeroCenteredNorm(lp + "input_layernorm.weight", HIDDEN);
            // Qwen3-Next / Qwen3.5 full_attention uses 2x gated Q projection
            w.proj(lp + "self_attn.q_proj.weight", 2L * HEADS * HEAD_DIM, HIDDEN);
            w.proj(lp + "self_attn.k_proj.weight", (long) KV_HEADS * HEAD_DIM, HIDDEN);
            w.proj(lp + "self_attn.v_proj.weight", (long) KV_HEADS * HEAD_DIM, HIDDEN);
            w.proj(lp + "self_attn.o_proj.weight", HIDDEN, (long) HEADS * HEAD_DIM);
            w.zeroCenteredNorm(lp + "self_attn.q_norm.weight", HEAD_DIM);
            w.zeroCenteredNorm(lp + "self_attn.k_norm.weight", HEAD_DIM);
            w.zeroCenteredNorm(lp + "post_attention_layernorm.weight", HIDDEN);
            w.proj(lp + "mlp.gate.weight", experts, HIDDEN);
            for (int e = 0; e < experts; e++) {
                w.proj(lp + "mlp.experts." + e + ".gate_proj.weight", expInter, HIDDEN);
                w.proj(lp + "mlp.experts." + e + ".up_proj.weight", expInter, HIDDEN);
                w.proj(lp + "mlp.experts." + e + ".down_proj.weight", HIDDEN, expInter);
            }
            w.proj(lp + "mlp.shared_expert.gate_proj.weight", expInter, HIDDEN);
            w.proj(lp + "mlp.shared_expert.up_proj.weight", expInter, HIDDEN);
            w.proj(lp + "mlp.shared_expert.down_proj.weight", HIDDEN, expInter);
            w.proj(lp + "mlp.shared_expert_gate.weight", 1, HIDDEN);
        }
        w.zeroCenteredNorm("mtp.pre_fc_norm_embedding.weight", HIDDEN);
        w.zeroCenteredNorm("mtp.pre_fc_norm_hidden.weight", HIDDEN);
        w.proj("mtp.fc.weight", HIDDEN, 2L * HIDDEN);
        w.zeroCenteredNorm("mtp.norm.weight", HIDDEN);

        SameDiff sd = detected.buildGraph(w.build(), hfConfig);
        assertTrue(GenerationPipeline.hasBundledMtpGraph(sd));
        Map<String, INDArray> out = runMtpForward(sd, new long[]{0L, 2L, 4L}, 0L, KV_HEADS, HEAD_DIM, HEAD_DIM);
        assertAllFinite(out.get("mtp_logits"), "Qwen3-Next SafeTensors MTP logits");
        assertArrayEquals(new long[]{1, SEQ, VOCAB}, out.get("mtp_logits").shape());
    }

    @Test
    @DisplayName("StandardDecoderSafeTensorsBuilder supports MiMo HIDDEN_FIRST MTP and graceful stripped-MTP fallback")
    void standardDecoderSafeTensorsMiMoAndGracefulFallback() {
        // 1. MiMo with HF token_layernorm / hidden_layernorm / input_proj / final_layernorm
        Map<String, Object> mimoConfig = new LinkedHashMap<>();
        mimoConfig.put("architectures", List.of("MiMoForCausalLM"));
        mimoConfig.put("model_type", "mimo");
        mimoConfig.put("num_hidden_layers", 1);
        mimoConfig.put("hidden_size", HIDDEN);
        mimoConfig.put("intermediate_size", INTERMEDIATE);
        mimoConfig.put("num_attention_heads", HEADS);
        mimoConfig.put("num_key_value_heads", KV_HEADS);
        mimoConfig.put("head_dim", HEAD_DIM);
        mimoConfig.put("vocab_size", VOCAB);
        mimoConfig.put("max_position_embeddings", 32);
        mimoConfig.put("num_nextn_predict_layers", 1);
        mimoConfig.put("torch_dtype", "float32");

        SafeTensorsArchitecture detected = SafeTensorsArchitectureRegistry.detect(mimoConfig);
        assertNotNull(detected);
        assertEquals(StandardDecoderSafeTensorsBuilder.class, detected.getClass());

        Map<String, INDArray> mimoWeights = standardHfWeights(1, true, true);
        SameDiff sdMimo = detected.buildGraph(mimoWeights, mimoConfig);
        assertTrue(GenerationPipeline.hasBundledMtpGraph(sdMimo));
        assertNotNull(sdMimo.getVariable("mtp_embedded_pos0_masked"),
                "MiMo SafeTensors must enable position-0 masking via MtpSpec.hiddenFirst()");
        Map<String, INDArray> out = runMtpForward(sdMimo, new long[]{1L, 3L, 5L}, 0L, KV_HEADS, HEAD_DIM, HEAD_DIM);
        assertAllFinite(out.get("mtp_logits"), "MiMo SafeTensors MTP logits");

        // 2. LlamaForCausalLM declaring MTP in config but with stripped MTP weights -> graceful trunk-only
        Map<String, Object> llamaConfig = new LinkedHashMap<>(mimoConfig);
        llamaConfig.put("architectures", List.of("LlamaForCausalLM"));
        llamaConfig.put("model_type", "llama");
        Map<String, INDArray> trunkOnlyWeights = standardHfWeights(1, false, false);
        SameDiff sdTrunkOnly = SafeTensorsArchitectureRegistry.detect(llamaConfig).buildGraph(trunkOnlyWeights, llamaConfig);
        assertFalse(GenerationPipeline.hasBundledMtpGraph(sdTrunkOnly),
                "Stripped MTP checkpoint must build trunk-only graph cleanly");
        assertTrue(sdTrunkOnly.hasVariable("lm_logits") || sdTrunkOnly.hasVariable("lm_logits_last"),
                "Trunk-only graph must export lm_logits or lm_logits_last");
    }

    private static Map<String, INDArray> standardHfWeights(int trunkLayers, boolean withMtp, boolean mimoAliases) {
        SynthWeights w = new SynthWeights();
        w.proj("model.embed_tokens.weight", VOCAB, HIDDEN);
        w.norm("model.norm.weight", HIDDEN);
        w.proj("lm_head.weight", VOCAB, HIDDEN);
        int total = trunkLayers + (withMtp ? 1 : 0);
        for (int i = 0; i < total; i++) {
            String lp = "model.layers." + i + ".";
            w.norm(lp + "input_layernorm.weight", HIDDEN);
            w.proj(lp + "self_attn.q_proj.weight", (long) HEADS * HEAD_DIM, HIDDEN);
            w.proj(lp + "self_attn.k_proj.weight", (long) KV_HEADS * HEAD_DIM, HIDDEN);
            w.proj(lp + "self_attn.v_proj.weight", (long) KV_HEADS * HEAD_DIM, HIDDEN);
            w.proj(lp + "self_attn.o_proj.weight", HIDDEN, (long) HEADS * HEAD_DIM);
            w.norm(lp + "post_attention_layernorm.weight", HIDDEN);
            w.proj(lp + "mlp.gate_proj.weight", INTERMEDIATE, HIDDEN);
            w.proj(lp + "mlp.up_proj.weight", INTERMEDIATE, HIDDEN);
            w.proj(lp + "mlp.down_proj.weight", HIDDEN, INTERMEDIATE);
        }
        if (withMtp) {
            String lp = "model.layers." + trunkLayers + ".";
            if (mimoAliases) {
                w.norm(lp + "token_layernorm.weight", HIDDEN);
                w.norm(lp + "hidden_layernorm.weight", HIDDEN);
                w.proj(lp + "input_proj.weight", HIDDEN, 2L * HIDDEN);
                w.norm(lp + "final_layernorm.weight", HIDDEN);
            } else {
                w.norm(lp + "enorm.weight", HIDDEN);
                w.norm(lp + "hnorm.weight", HIDDEN);
                w.proj(lp + "eh_proj.weight", HIDDEN, 2L * HIDDEN);
                w.norm(lp + "shared_head.norm.weight", HIDDEN);
            }
        }
        return w.build();
    }
}
