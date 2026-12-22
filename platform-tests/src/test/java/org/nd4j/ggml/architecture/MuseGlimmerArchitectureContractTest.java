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

import com.google.gson.Gson;
import org.eclipse.deeplearning4j.llm.generation.ModelIOConfig;
import org.eclipse.deeplearning4j.pipeline.PipelineLoader;
import org.eclipse.deeplearning4j.safetensors.ModelOptNvfp4Quantizer;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsDtype;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsPipelineLoader;
import org.eclipse.deeplearning4j.safetensors.architecture.MuseGlimmerSafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptNvfp4Linear;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end contract and numerical oracle tests for Meta Muse Glimmer 1.0 / 1.5
 * across both GGUF ({@link MuseGlimmerArchitecture}) and HuggingFace SafeTensors
 * ({@link MuseGlimmerSafeTensorsBuilder}, dense BF16/FP32, ModelOpt NVFP4, and
 * {@code fractional_q4} INT4).
 */
@Tag(TagNames.SAMEDIFF)
@DisplayName("Muse Glimmer Architecture Contract & SafeTensors Import Tests")
class MuseGlimmerArchitectureContractTest {

    private static final int LAYERS = 4;
    private static final int HIDDEN = 16;
    private static final int INTERMEDIATE = 32;
    private static final int HEADS = 4;
    private static final int KV_HEADS = 2;
    private static final int HEAD_DIM = 4;
    private static final int VOCAB = 12;
    private static final int SLIDING_WINDOW = 2;
    private static final double RMS_EPS = 1e-5;
    private static final double POST_NORM_EPS = 1e-8;
    private static final double ROPE_THETA = 500_000.0;
    private static final double QK_SCALE = 3.87;
    private static final double OUTPUT_MULTIPLIER = 0.25;
    private static final double SOFTCAP = 20.0;
    private static final boolean[] SWA_PATTERN = {true, true, true, false};

    @Test
    @DisplayName("GGUF Muse Glimmer matches FP64 reference oracle across FLOAT, HALF, and BFLOAT16")
    void ggufForwardMatchesReferenceOracleAcrossDtypes() {
        Map<String, INDArray> ggufWeights = syntheticGgufWeights(42L);
        GGMLMetadata metadata = syntheticGgufMetadata();
        MuseGlimmerArchitecture arch = new MuseGlimmerArchitecture();

        long[] tokens = {1, 4, 7, 2};
        double[][] expectedLogits = referenceForward(ggufWeights, tokens, true);

        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            ConversionOptions opts = ConversionOptions.forInference();
            opts.setTargetDataType(dtype);
            SameDiff sd = arch.buildGraph(metadata, ggufWeights, opts);

            ModelIOConfig io = ModelIOConfig.discover(sd);
            assertEquals("input_ids", io.getInputIdsName());
            ModelIOConfig.KVCacheNames kvInputs = ModelIOConfig.findKVCacheInputNames(sd);
            assertNotNull(kvInputs);
            assertEquals(LAYERS, kvInputs.keyNames.size());
            assertEquals(LAYERS, kvInputs.valueNames.size());

            Map<String, INDArray> feed = buildFeed(tokens, 0L, 0L, tokens.length, 8, dtype);
            Map<String, INDArray> out = sd.output(feed, "logits", "lm_logits_last", "k_rope_0", "k_rope_3", "v_heads_3");

            INDArray logits = out.get("logits").castTo(DataType.FLOAT);
            INDArray logitsLast = out.get("lm_logits_last").castTo(DataType.FLOAT);
            assertArrayEquals(new long[]{1, tokens.length, VOCAB}, logits.shape());
            assertArrayEquals(new long[]{1, 1, VOCAB}, logitsLast.shape());
            assertArrayEquals(new long[]{1, tokens.length, KV_HEADS, HEAD_DIM}, out.get("k_rope_0").shape());
            assertArrayEquals(new long[]{1, tokens.length, KV_HEADS, HEAD_DIM}, out.get("k_rope_3").shape());

            double tol = dtype == DataType.FLOAT ? 1e-4 : (dtype == DataType.HALF ? 5e-2 : 1.5e-1);
            for (int t = 0; t < tokens.length; t++) {
                for (int v = 0; v < VOCAB; v++) {
                    double actual = logits.getDouble(0, t, v);
                    assertTrue(Double.isFinite(actual), "Non-finite logit at t=" + t + " v=" + v);
                    assertEquals(expectedLogits[t][v], actual, tol,
                            "dtype=" + dtype + " mismatch at t=" + t + ", v=" + v);
                }
            }
            for (int v = 0; v < VOCAB; v++) {
                assertEquals(logits.getDouble(0, tokens.length - 1, v), logitsLast.getDouble(0, 0, v), 1e-5,
                        "lm_logits_last must match last position of logits for dtype=" + dtype);
            }
        }
    }

    @Test
    @DisplayName("Prefill + autoregressive KV-cache decode step matches full-sequence prefill")
    void prefillPlusDecodeMatchesFullPrefill() {
        Map<String, INDArray> ggufWeights = syntheticGgufWeights(101L);
        GGMLMetadata metadata = syntheticGgufMetadata();
        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        SameDiff sd = new MuseGlimmerArchitecture().buildGraph(metadata, ggufWeights, opts);

        long[] fullTokens = {2, 5, 1, 9};
        int maxKv = 8;

        // Reference: full 4-token prefill
        Map<String, INDArray> fullFeed = buildFeed(fullTokens, 0L, 0L, 4, maxKv, DataType.FLOAT);
        INDArray fullLastLogits = sd.outputSingle(fullFeed, "lm_logits_last").dup();

        // Incremental: 3-token prefill followed by 1-token decode at position 3
        long[] prefix = {2, 5, 1};
        Map<String, INDArray> prefillFeed = buildFeed(prefix, 0L, 0L, 3, maxKv, DataType.FLOAT);
        sd.output(prefillFeed, "lm_logits_last",
                "k_rope_0", "v_heads_0", "k_rope_1", "v_heads_1",
                "k_rope_2", "v_heads_2", "k_rope_3", "v_heads_3");

        Map<String, INDArray> decodeFeed = new HashMap<>();
        decodeFeed.put("input_ids", Nd4j.createFromArray(new long[][]{{9}}));
        decodeFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 3L));
        decodeFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 3L));
        decodeFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 1L));
        decodeFeed.put("_causal_mask", causalMask(1, 3, maxKv));
        for (int l = 0; l < LAYERS; l++) {
            decodeFeed.put("past_key_values." + l + ".key", prefillFeed.get("past_key_values." + l + ".key"));
            decodeFeed.put("past_key_values." + l + ".value", prefillFeed.get("past_key_values." + l + ".value"));
        }
        INDArray decodeLogits = sd.outputSingle(decodeFeed, "lm_logits_last");

        for (int v = 0; v < VOCAB; v++) {
            assertEquals(fullLastLogits.getDouble(0, 0, v), decodeLogits.getDouble(0, 0, v), 1e-4,
                    "Decode step logit mismatch at vocab=" + v);
        }
    }

    @Test
    @DisplayName("Sliding window masks older tokens on layers 0..2 while full-attention NoPE layer 3 sees all tokens")
    void slidingWindowAndNopeLayerSemantics() {
        Map<String, INDArray> ggufWeights = syntheticGgufWeights(77L);
        GGMLMetadata metadata = syntheticGgufMetadata();
        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        SameDiff sd = new MuseGlimmerArchitecture().buildGraph(metadata, ggufWeights, opts);

        // Native sliding window contract: no graph-built range/local_mask ops; every attention layer
        // consumes _causal_mask directly so GenerationPipeline can elide materialized masks and freeze DSP replay.
        assertNull(sd.getVariable("muse_glimmer_local_mask"),
                "MuseGlimmer must use native DotProductAttentionV2 windowSize instead of a graph-built mask");
        assertTrue(sd.getOps().values().stream().noneMatch(op -> "range".equals(op.getOp().opName())),
                "MuseGlimmer decoder must contain zero value-dependent range ops");
        for (int l = 0; l < LAYERS; l++) {
            var attnOp = sd.getVariableOutputOp("attn_out_" + l);
            assertInstanceOf(DotProductAttentionV2.class, attnOp);
            assertEquals(l < 3 ? SLIDING_WINDOW : 0, ((DotProductAttentionV2) attnOp).getWindowSize(),
                    "Layer " + l + " native windowSize mismatch");
            assertEquals("_causal_mask", sd.getOps().get(attnOp.getOwnName()).getInputsToOp().get(8),
                    "Layer " + l + " must consume _causal_mask directly");
        }

        // Two sequences differing ONLY at token 0; at query position 3 with sliding_window=2,
        // layer 0 only attends to positions {2, 3}, so attn_out_0 at t=3 must be identical,
        // while layer 3 (full attention) attends to {0, 1, 2, 3}, so logits at t=3 must differ.
        long[] seqA = {1, 3, 5, 7};
        long[] seqB = {9, 3, 5, 7};

        Map<String, INDArray> outA = sd.output(buildFeed(seqA, 0L, 0L, 4, 8, DataType.FLOAT),
                "attn_out_0", "logits");
        Map<String, INDArray> outB = sd.output(buildFeed(seqB, 0L, 0L, 4, 8, DataType.FLOAT),
                "attn_out_0", "logits");

        INDArray attn0A = outA.get("attn_out_0");
        INDArray attn0B = outB.get("attn_out_0");
        for (int h = 0; h < HEADS; h++) {
            for (int d = 0; d < HEAD_DIM; d++) {
                assertEquals(attn0A.getDouble(0, 3, h, d), attn0B.getDouble(0, 3, h, d), 1e-6,
                        "Layer 0 sliding window=2 must completely mask token 0 at query pos 3");
            }
        }

        double maxLogitDiff = 0.0;
        for (int v = 0; v < VOCAB; v++) {
            maxLogitDiff = Math.max(maxLogitDiff,
                    Math.abs(outA.get("logits").getDouble(0, 3, v) - outB.get("logits").getDouble(0, 3, v)));
        }
        assertTrue(maxLogitDiff > 1e-4,
                "Full-attention layer 3 must propagate token 0 signal to position 3 (diff=" + maxLogitDiff + ")");

        // Elided-mask path: switching every DotProductAttentionV2 to native causal masking on a fresh
        // graph (matching GenerationPipeline.enableNativeCausalMaskOnDecoder before first plan compile)
        // and feeding an empty _causal_mask must produce identical logits and preserve sliding-window masking.
        try (SameDiff sdElided = new MuseGlimmerArchitecture().buildGraph(metadata, ggufWeights, opts)) {
            for (int l = 0; l < LAYERS; l++) {
                ((DotProductAttentionV2) sdElided.getVariableOutputOp("attn_out_" + l)).setUseCausalMask(true);
            }
            Map<String, INDArray> elidedFeedA = buildFeed(seqA, 0L, 0L, 4, 8, DataType.FLOAT);
            elidedFeedA.put("_causal_mask", Nd4j.empty(DataType.FLOAT));
            Map<String, INDArray> elidedOutA = sdElided.output(elidedFeedA, "attn_out_0", "logits");
            for (int v = 0; v < VOCAB; v++) {
                assertEquals(outA.get("logits").getDouble(0, 3, v), elidedOutA.get("logits").getDouble(0, 3, v), 1e-4,
                        "Elided-mask native causal + sliding window logit mismatch at vocab=" + v);
            }
        }
    }

    @Test
    @DisplayName("Sharded HF SafeTensors (Muse-Glimmer-1.5 layout) loads via SafeTensorsPipelineLoader, matches GGUF bit-closely, and round-trips SDZ")
    void shardedSafeTensorsMatchesGgufAndRoundTripsSdz(@TempDir Path tempDir) throws IOException {
        Map<String, Object> hfConfig = syntheticHfConfig("bfloat16", null);
        SafeTensorsArchitecture detected = SafeTensorsArchitectureRegistry.detect(hfConfig);
        assertInstanceOf(MuseGlimmerSafeTensorsBuilder.class, detected);
        assertFalse(detected.shouldLoadTensor("model.vision_tower.layers.0.attn.q_proj.weight", hfConfig));
        assertFalse(detected.shouldLoadTensor("model.vision_adapter.fc1.weight", hfConfig));
        assertFalse(detected.shouldLoadTensor("model.vision_projection.weight", hfConfig));
        assertTrue(detected.shouldLoadTensor("model.language_model.layers.0.self_attn.gate_proj.weight", hfConfig));

        // Create HF weights (split-half RoPE, 0-centered layer norms, unshifted final norm)
        Map<String, INDArray> hfWeights = syntheticHfWeights(2026L);

        // Convert the exact same HF weights into GGUF form using conversion/muse_glimmer.py rules
        Map<String, INDArray> ggufWeights = convertHfToGgufEquivalent(hfWeights);

        // Write sharded SafeTensors directory (2 shards + unused vision tensor + index.json + config.json)
        Map<String, INDArray> shard1 = new LinkedHashMap<>();
        Map<String, INDArray> shard2 = new LinkedHashMap<>();
        Map<String, String> weightMap = new LinkedHashMap<>();
        int idx = 0;
        for (Map.Entry<String, INDArray> e : hfWeights.entrySet()) {
            if (idx % 2 == 0) {
                shard1.put(e.getKey(), e.getValue());
                weightMap.put(e.getKey(), "model-00001-of-00002.safetensors");
            } else {
                shard2.put(e.getKey(), e.getValue());
                weightMap.put(e.getKey(), "model-00002-of-00002.safetensors");
            }
            idx++;
        }
        // Include vision tower weights in shard 2 to confirm shouldLoadTensor filters them out cleanly
        shard2.put("model.vision_tower.layers.0.attn.q_proj.weight", Nd4j.zeros(DataType.FLOAT, 8, 8));
        weightMap.put("model.vision_tower.layers.0.attn.q_proj.weight", "model-00002-of-00002.safetensors");

        File f1 = tempDir.resolve("model-00001-of-00002.safetensors").toFile();
        File f2 = tempDir.resolve("model-00002-of-00002.safetensors").toFile();
        writeSafeTensorsFile(f1, shard1);
        writeSafeTensorsFile(f2, shard2);

        Gson gson = new Gson();
        Files.writeString(tempDir.resolve("config.json"), gson.toJson(hfConfig), StandardCharsets.UTF_8);
        Map<String, Object> indexJson = new LinkedHashMap<>();
        indexJson.put("weight_map", weightMap);
        Files.writeString(tempDir.resolve("model.safetensors.index.json"), gson.toJson(indexJson), StandardCharsets.UTF_8);

        PipelineLoader.LoadConfig loadConfig = PipelineLoader.LoadConfig.builder()
                .convertToFloat32(true)
                .build();
        SameDiff stGraph = new SafeTensorsPipelineLoader().loadModel(f1, loadConfig);
        assertTrue(stGraph.ops().length > 0, "SafeTensorsPipelineLoader must build executable Muse Glimmer graph");

        ConversionOptions ggufOpts = ConversionOptions.forInference();
        ggufOpts.setTargetDataType(DataType.FLOAT);
        SameDiff ggufGraph = new MuseGlimmerArchitecture().buildGraph(syntheticGgufMetadata(), ggufWeights, ggufOpts);

        long[] tokens = {0, 3, 6, 11};
        INDArray stLogits = stGraph.outputSingle(buildFeed(tokens, 0L, 0L, 4, 8, DataType.FLOAT), "logits");
        INDArray ggufLogits = ggufGraph.outputSingle(buildFeed(tokens, 0L, 0L, 4, 8, DataType.FLOAT), "logits");

        // HF SafeTensors (ropeType=0) and GGUF (ropeType=1 + unpermuted Q/K) must produce identical logits!
        for (int t = 0; t < tokens.length; t++) {
            for (int v = 0; v < VOCAB; v++) {
                assertEquals(ggufLogits.getDouble(0, t, v), stLogits.getDouble(0, t, v), 1e-4,
                        "HF SafeTensors vs GGUF mismatch at t=" + t + ", v=" + v);
            }
        }

        // SDZ save & reload round-trip
        File sdzFile = tempDir.resolve("muse-glimmer.sdz").toFile();
        SDZSerializer.save(stGraph, sdzFile, false, Map.of());
        SameDiff reloaded = SDZSerializer.load(sdzFile, false);
        INDArray reloadedLogits = reloaded.outputSingle(buildFeed(tokens, 0L, 0L, 4, 8, DataType.FLOAT), "logits");
        for (int t = 0; t < tokens.length; t++) {
            for (int v = 0; v < VOCAB; v++) {
                assertEquals(stLogits.getDouble(0, t, v), reloadedLogits.getDouble(0, t, v), 1e-5,
                        "SDZ round-trip mismatch at t=" + t + ", v=" + v);
            }
        }
    }

    @Test
    @DisplayName("NVIDIA ModelOpt NVFP4 SafeTensors (Muse-Glimmer-1.5-30B-NVFP4 layout incl. NVFP4 embed_tokens) builds and runs")
    void modelOptNvfp4SafeTensorsBuildsAndRuns() {
        // Use K=16 (multiple of NVFP4 block size 16) for all linear layers and embed_tokens
        int hidden = 16;
        int intermediate = 32;
        int heads = 4;
        int kvHeads = 2;
        int headDim = 4;
        int vocab = 12;

        Map<String, INDArray> denseHf = syntheticHfWeights(555L);
        Map<String, INDArray> nvfp4Hf = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : denseHf.entrySet()) {
            String key = e.getKey();
            INDArray val = e.getValue();
            if (val.rank() == 2 && val.size(1) % ModelOptNvfp4Quantizer.BLOCK == 0) {
                String base = key.substring(0, key.length() - ".weight".length());
                ModelOptNvfp4Quantizer.Quantized q = ModelOptNvfp4Quantizer.quantize(val);
                nvfp4Hf.put(base + ".weight", q.packed);
                nvfp4Hf.put(base + ".weight_scale", q.blockScales);
                nvfp4Hf.put(base + ".weight_scale_2", q.globalScale);
            } else {
                nvfp4Hf.put(key, val);
            }
        }

        Map<String, Object> hfConfig = syntheticHfConfig("bfloat16", null);
        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        SameDiff sd = new MuseGlimmerSafeTensorsBuilder().buildGraph(nvfp4Hf, hfConfig, opts);

        long nvfp4Ops = Arrays.stream(sd.ops()).filter(op -> op instanceof ModelOptNvfp4Linear).count();
        assertTrue(nvfp4Ops >= LAYERS * 8 + 1,
                "Expected native ModelOptNvfp4Linear ops for all projections + lm_head, got " + nvfp4Ops);

        long[] tokens = {1, 2, 3, 4};
        INDArray logits = sd.outputSingle(buildFeed(tokens, 0L, 0L, 4, 8, DataType.FLOAT), "logits");
        assertArrayEquals(new long[]{1, 4, vocab}, logits.shape());

        // Compare NVFP4 logits against the original dense model to confirm NVFP4 dequantized embed_tokens
        // and native ModelOptNvfp4Linear projections track the dense reference closely.
        SameDiff denseRef = new MuseGlimmerSafeTensorsBuilder().buildGraph(denseHf, hfConfig, opts);
        INDArray denseLogits = denseRef.outputSingle(buildFeed(tokens, 0L, 0L, 4, 8, DataType.FLOAT), "logits");
        double maxAbsDiff = 0.0;
        for (int t = 0; t < 4; t++) {
            for (int v = 0; v < vocab; v++) {
                double nv = logits.getDouble(0, t, v);
                double dn = denseLogits.getDouble(0, t, v);
                assertTrue(Double.isFinite(nv), "Non-finite NVFP4 logit");
                maxAbsDiff = Math.max(maxAbsDiff, Math.abs(nv - dn));
            }
        }
        assertTrue(maxAbsDiff < 0.75, "NVFP4 logits diverged too far from dense reference: maxAbsDiff=" + maxAbsDiff);
    }

    @Test
    @DisplayName("Fractional Q4 INT4 SafeTensors (Muse-Glimmer-1.5-30B-INT4 layout) dequantizes bit-exact and matches dense oracle")
    void fractionalQ4Int4SafeTensorsMatchesOracle() {
        int groupSize = 16;
        Map<String, Object> qCfg = new LinkedHashMap<>();
        qCfg.put("quant_method", "fractional_q4");
        qCfg.put("group_size", groupSize);
        Map<String, Object> hfConfig = syntheticHfConfig("bfloat16", qCfg);

        Random rng = new Random(999L);
        Map<String, INDArray> denseHf = new LinkedHashMap<>();
        Map<String, INDArray> q4Hf = new LinkedHashMap<>();

        Map<String, INDArray> template = syntheticHfWeights(999L);
        for (Map.Entry<String, INDArray> e : template.entrySet()) {
            String key = e.getKey();
            INDArray val = e.getValue();
            if (val.rank() == 2 && val.size(1) % groupSize == 0) {
                int n = (int) val.size(0);
                int k = (int) val.size(1);
                int numGroups = k / groupSize;
                byte[] packed = new byte[n * (k / 2)];
                float[] scales = new float[n * numGroups];
                float[] offsets = new float[n * numGroups];
                float[] reconstructed = new float[n * k];
                for (int r = 0; r < n; r++) {
                    for (int g = 0; g < numGroups; g++) {
                        float sc = 0.02f + 0.03f * rng.nextFloat();
                        float off = -7.5f + rng.nextFloat();
                        scales[r * numGroups + g] = sc;
                        offsets[r * numGroups + g] = off;
                        for (int j = 0; j < groupSize; j += 2) {
                            int q0 = rng.nextInt(16);
                            int q1 = rng.nextInt(16);
                            packed[r * (k / 2) + (g * groupSize + j) / 2] = (byte) ((q1 << 4) | q0);
                            reconstructed[r * k + g * groupSize + j] = (q0 + off) * sc;
                            reconstructed[r * k + g * groupSize + j + 1] = (q1 + off) * sc;
                        }
                    }
                }
                String base = key.substring(0, key.length() - ".weight".length());
                q4Hf.put(base + ".weight_packed", Nd4j.createFromArray(packed).reshape(n, k / 2).castTo(DataType.UBYTE));
                q4Hf.put(base + ".weight_scale", Nd4j.create(scales, new long[]{n, numGroups}, 'c'));
                q4Hf.put(base + ".weight_offset", Nd4j.create(offsets, new long[]{n, numGroups}, 'c'));
                denseHf.put(key, Nd4j.create(reconstructed, new long[]{n, k}, 'c'));
            } else {
                q4Hf.put(key, val);
                denseHf.put(key, val);
            }
        }

        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        SameDiff q4Graph = new MuseGlimmerSafeTensorsBuilder().buildGraph(q4Hf, hfConfig, opts);
        SameDiff denseGraph = new MuseGlimmerSafeTensorsBuilder().buildGraph(denseHf, syntheticHfConfig("float32", null), opts);

        long[] tokens = {2, 6, 1, 8};
        INDArray q4Logits = q4Graph.outputSingle(buildFeed(tokens, 0L, 0L, 4, 8, DataType.FLOAT), "logits");
        INDArray denseLogits = denseGraph.outputSingle(buildFeed(tokens, 0L, 0L, 4, 8, DataType.FLOAT), "logits");

        for (int t = 0; t < tokens.length; t++) {
            for (int v = 0; v < VOCAB; v++) {
                assertEquals(denseLogits.getDouble(0, t, v), q4Logits.getDouble(0, t, v), 1e-4,
                        "fractional_q4 mismatch at t=" + t + ", v=" + v);
            }
        }
    }

    @Test
    @DisplayName("Missing required weights fail fast during graph construction")
    void missingWeightFailsFast() {
        Map<String, INDArray> w = syntheticGgufWeights(7L);
        w.remove("blk.0.attn_gate.weight");
        assertThrows(IllegalArgumentException.class, () ->
                new MuseGlimmerArchitecture().buildGraph(syntheticGgufMetadata(), w, ConversionOptions.forInference()));
    }

    // ========================================================================
    // Synthetic fixtures & FP64 reference oracle
    // ========================================================================

    private static GGMLMetadata syntheticGgufMetadata() {
        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put("muse-glimmer.attention.layer_norm_rms_epsilon", RMS_EPS);
        raw.put(MuseGlimmerArchitecture.RAW_KEY_POST_NORM_EPS, POST_NORM_EPS);
        raw.put(MuseGlimmerArchitecture.RAW_KEY_SLIDING_WINDOW, SLIDING_WINDOW);
        raw.put(MuseGlimmerArchitecture.RAW_KEY_SLIDING_WINDOW_PATTERN, SWA_PATTERN.clone());
        raw.put(MuseGlimmerArchitecture.RAW_KEY_ROPE_FREQ_BASE_SWA, ROPE_THETA);
        raw.put(MuseGlimmerArchitecture.RAW_KEY_QK_SCALE_FACTOR, QK_SCALE);
        raw.put(MuseGlimmerArchitecture.RAW_KEY_LOGIT_SCALE, OUTPUT_MULTIPLIER);
        raw.put(MuseGlimmerArchitecture.RAW_KEY_FINAL_LOGIT_SOFTCAP, SOFTCAP);

        return GGMLMetadata.builder()
                .architecture("muse-glimmer")
                .numLayers(LAYERS)
                .hiddenSize(HIDDEN)
                .intermediateSize(INTERMEDIATE)
                .numAttentionHeads(HEADS)
                .numKVHeads(KV_HEADS)
                .attentionKeyLength(HEAD_DIM)
                .attentionValueLength(HEAD_DIM)
                .vocabSize(VOCAB)
                .contextLength(128)
                .layerNormEpsilon((float) RMS_EPS)
                .ropeFreqBase((float) ROPE_THETA)
                .ropeDimensionCount(HEAD_DIM)
                .rawMetadata(raw)
                .build();
    }

    private static Map<String, Object> syntheticHfConfig(String dtype, Map<String, Object> quantConfig) {
        Map<String, Object> text = new LinkedHashMap<>();
        text.put("model_type", "muse_glimmer_text");
        text.put("vocab_size", VOCAB);
        text.put("hidden_size", HIDDEN);
        text.put("intermediate_size", INTERMEDIATE);
        text.put("num_hidden_layers", LAYERS);
        text.put("num_attention_heads", HEADS);
        text.put("num_key_value_heads", KV_HEADS);
        text.put("head_dim", HEAD_DIM);
        text.put("rms_norm_eps", RMS_EPS);
        text.put("post_norm_eps", POST_NORM_EPS);
        text.put("qk_scale_factor", QK_SCALE);
        text.put("output_multiplier", OUTPUT_MULTIPLIER);
        text.put("final_logit_softcapping", SOFTCAP);
        text.put("sliding_window", SLIDING_WINDOW);
        text.put("max_position_embeddings", 128);
        text.put("layer_types", List.of("sliding_attention", "sliding_attention", "sliding_attention", "full_attention"));
        text.put("layer_rope_theta", List.of(ROPE_THETA, ROPE_THETA, ROPE_THETA, 0.0));
        Map<String, Object> ropeParams = new LinkedHashMap<>();
        ropeParams.put("rope_theta", ROPE_THETA);
        ropeParams.put("rope_type", "default");
        text.put("rope_parameters", ropeParams);

        Map<String, Object> root = new LinkedHashMap<>();
        root.put("architectures", List.of("MuseGlimmerForConditionalGeneration"));
        root.put("model_type", "muse_glimmer");
        root.put("dtype", dtype);
        root.put("image_token_id", 200092);
        root.put("video_token_id", 200091);
        root.put("text_config", text);
        if (quantConfig != null) {
            root.put("quantization_config", quantConfig);
        }
        return root;
    }

    private static Map<String, INDArray> syntheticGgufWeights(long seed) {
        Random rng = new Random(seed);
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand2d(rng, VOCAB, HIDDEN, 0.25));
        w.put("output.weight", rand2d(rng, VOCAB, HIDDEN, 0.25));
        w.put("output_norm.weight", rand1d(rng, HIDDEN, 0.9, 0.2));

        int qDim = HEADS * HEAD_DIM;
        int kvDim = KV_HEADS * HEAD_DIM;
        for (int l = 0; l < LAYERS; l++) {
            String p = "blk." + l + ".";
            w.put(p + "attn_norm.weight", rand1d(rng, HIDDEN, 1.0, 0.15));
            w.put(p + "post_attention_norm.weight", rand1d(rng, HIDDEN, 1.0, 0.15));
            w.put(p + "ffn_norm.weight", rand1d(rng, HIDDEN, 1.0, 0.15));
            w.put(p + "post_ffw_norm.weight", rand1d(rng, HIDDEN, 1.0, 0.15));
            w.put(p + "attn_q.weight", rand2d(rng, qDim, HIDDEN, 0.2));
            w.put(p + "attn_k.weight", rand2d(rng, kvDim, HIDDEN, 0.2));
            w.put(p + "attn_v.weight", rand2d(rng, kvDim, HIDDEN, 0.2));
            w.put(p + "attn_q_norm.weight", Nd4j.valueArrayOf(new long[]{HEAD_DIM}, (float) QK_SCALE, DataType.FLOAT));
            w.put(p + "attn_k_norm.weight", Nd4j.ones(DataType.FLOAT, HEAD_DIM));
            w.put(p + "attn_gate.weight", rand2d(rng, qDim, HIDDEN, 0.2));
            w.put(p + "attn_output.weight", rand2d(rng, HIDDEN, qDim, 0.2));
            w.put(p + "ffn_gate.weight", rand2d(rng, INTERMEDIATE, HIDDEN, 0.2));
            w.put(p + "ffn_up.weight", rand2d(rng, INTERMEDIATE, HIDDEN, 0.2));
            w.put(p + "ffn_down.weight", rand2d(rng, HIDDEN, INTERMEDIATE, 0.2));
        }
        return w;
    }

    private static Map<String, INDArray> syntheticHfWeights(long seed) {
        Random rng = new Random(seed);
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("model.language_model.embed_tokens.weight", rand2d(rng, VOCAB, HIDDEN, 0.25));
        w.put("lm_head.weight", rand2d(rng, VOCAB, HIDDEN, 0.25));
        // Final norm is unshifted (around 1.0)
        w.put("model.language_model.norm.weight", rand1d(rng, HIDDEN, 0.9, 0.2));

        int qDim = HEADS * HEAD_DIM;
        int kvDim = KV_HEADS * HEAD_DIM;
        for (int l = 0; l < LAYERS; l++) {
            String p = "model.language_model.layers." + l + ".";
            // Centered RMSNorm: stored around 0.0 (forward applies 1.0 + weight)
            w.put(p + "input_layernorm.weight", rand1d(rng, HIDDEN, 0.0, 0.15));
            w.put(p + "post_attention_layernorm.weight", rand1d(rng, HIDDEN, 0.0, 0.15));
            w.put(p + "pre_feedforward_layernorm.weight", rand1d(rng, HIDDEN, 0.0, 0.15));
            w.put(p + "post_feedforward_layernorm.weight", rand1d(rng, HIDDEN, 0.0, 0.15));
            w.put(p + "self_attn.q_proj.weight", rand2d(rng, qDim, HIDDEN, 0.2));
            w.put(p + "self_attn.k_proj.weight", rand2d(rng, kvDim, HIDDEN, 0.2));
            w.put(p + "self_attn.v_proj.weight", rand2d(rng, kvDim, HIDDEN, 0.2));
            w.put(p + "self_attn.gate_proj.weight", rand2d(rng, qDim, HIDDEN, 0.2));
            w.put(p + "self_attn.o_proj.weight", rand2d(rng, HIDDEN, qDim, 0.2));
            w.put(p + "mlp.gate_proj.weight", rand2d(rng, INTERMEDIATE, HIDDEN, 0.2));
            w.put(p + "mlp.up_proj.weight", rand2d(rng, INTERMEDIATE, HIDDEN, 0.2));
            w.put(p + "mlp.down_proj.weight", rand2d(rng, HIDDEN, INTERMEDIATE, 0.2));
        }
        return w;
    }

    /** Mirrors llama.cpp conversion/muse_glimmer.py exactly: +1 on 4 layer norms, unpermute Q/K for NORM RoPE. */
    private static Map<String, INDArray> convertHfToGgufEquivalent(Map<String, INDArray> hf) {
        Map<String, INDArray> g = new LinkedHashMap<>();
        g.put("token_embd.weight", hf.get("model.language_model.embed_tokens.weight").dup());
        g.put("output.weight", hf.get("lm_head.weight").dup());
        g.put("output_norm.weight", hf.get("model.language_model.norm.weight").dup());

        for (int l = 0; l < LAYERS; l++) {
            String hp = "model.language_model.layers." + l + ".";
            String gp = "blk." + l + ".";
            g.put(gp + "attn_norm.weight", hf.get(hp + "input_layernorm.weight").add(1.0f));
            g.put(gp + "post_attention_norm.weight", hf.get(hp + "post_attention_layernorm.weight").add(1.0f));
            g.put(gp + "ffn_norm.weight", hf.get(hp + "pre_feedforward_layernorm.weight").add(1.0f));
            g.put(gp + "post_ffw_norm.weight", hf.get(hp + "post_feedforward_layernorm.weight").add(1.0f));
            g.put(gp + "attn_q.weight", unpermuteForRope(hf.get(hp + "self_attn.q_proj.weight"), HEADS));
            g.put(gp + "attn_k.weight", unpermuteForRope(hf.get(hp + "self_attn.k_proj.weight"), KV_HEADS));
            g.put(gp + "attn_v.weight", hf.get(hp + "self_attn.v_proj.weight").dup());
            g.put(gp + "attn_q_norm.weight", Nd4j.valueArrayOf(new long[]{HEAD_DIM}, (float) QK_SCALE, DataType.FLOAT));
            g.put(gp + "attn_k_norm.weight", Nd4j.ones(DataType.FLOAT, HEAD_DIM));
            g.put(gp + "attn_gate.weight", hf.get(hp + "self_attn.gate_proj.weight").dup());
            g.put(gp + "attn_output.weight", hf.get(hp + "self_attn.o_proj.weight").dup());
            g.put(gp + "ffn_gate.weight", hf.get(hp + "mlp.gate_proj.weight").dup());
            g.put(gp + "ffn_up.weight", hf.get(hp + "mlp.up_proj.weight").dup());
            g.put(gp + "ffn_down.weight", hf.get(hp + "mlp.down_proj.weight").dup());
        }
        return g;
    }

    private static INDArray unpermuteForRope(INDArray w, int numHeads) {
        long rows = w.size(0);
        long cols = w.size(1);
        int halfHead = (int) (rows / numHeads / 2);
        float[] src = w.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] dst = new float[src.length];
        for (int h = 0; h < numHeads; h++) {
            for (int p = 0; p < halfHead; p++) {
                int srcEven = (h * 2 * halfHead + p) * (int) cols;
                int srcOdd = (h * 2 * halfHead + halfHead + p) * (int) cols;
                int dstEven = (h * 2 * halfHead + 2 * p) * (int) cols;
                int dstOdd = (h * 2 * halfHead + 2 * p + 1) * (int) cols;
                System.arraycopy(src, srcEven, dst, dstEven, (int) cols);
                System.arraycopy(src, srcOdd, dst, dstOdd, (int) cols);
            }
        }
        return Nd4j.create(dst, new long[]{rows, cols}, 'c');
    }

    /** Independent FP64 reference implementation of modeling_muse_glimmer.py / muse-glimmer.cpp. */
    private static double[][] referenceForward(Map<String, INDArray> w, long[] tokens, boolean interleavedRope) {
        int seq = tokens.length;
        double[][] embTable = toDouble2d(w.get("token_embd.weight"));
        double[][] hidden = new double[seq][HIDDEN];
        for (int t = 0; t < seq; t++) {
            hidden[t] = rmsNormVec(embTable[(int) tokens[t]], null, RMS_EPS);
        }

        int qDim = HEADS * HEAD_DIM;
        int kvDim = KV_HEADS * HEAD_DIM;
        int gqaRatio = HEADS / KV_HEADS;
        double scale = 1.0 / Math.sqrt(HEAD_DIM);

        for (int l = 0; l < LAYERS; l++) {
            String p = "blk." + l + ".";
            double[] attnNormW = toDouble1d(w.get(p + "attn_norm.weight"));
            double[] postAttnNormW = toDouble1d(w.get(p + "post_attention_norm.weight"));
            double[] ffnNormW = toDouble1d(w.get(p + "ffn_norm.weight"));
            double[] postFfnNormW = toDouble1d(w.get(p + "post_ffw_norm.weight"));
            double[][] wq = toDouble2d(w.get(p + "attn_q.weight"));
            double[][] wk = toDouble2d(w.get(p + "attn_k.weight"));
            double[][] wv = toDouble2d(w.get(p + "attn_v.weight"));
            double[] qNormW = toDouble1d(w.get(p + "attn_q_norm.weight"));
            double[] kNormW = toDouble1d(w.get(p + "attn_k_norm.weight"));
            double[][] wGate = toDouble2d(w.get(p + "attn_gate.weight"));
            double[][] wo = toDouble2d(w.get(p + "attn_output.weight"));
            double[][] ffnGate = toDouble2d(w.get(p + "ffn_gate.weight"));
            double[][] ffnUp = toDouble2d(w.get(p + "ffn_up.weight"));
            double[][] ffnDown = toDouble2d(w.get(p + "ffn_down.weight"));

            double[][] attnInp = new double[seq][];
            double[][][] q = new double[seq][HEADS][HEAD_DIM];
            double[][][] k = new double[seq][KV_HEADS][HEAD_DIM];
            double[][][] v = new double[seq][KV_HEADS][HEAD_DIM];

            for (int t = 0; t < seq; t++) {
                attnInp[t] = rmsNormVec(hidden[t], attnNormW, RMS_EPS);
                double[] qp = matvec(wq, attnInp[t]);
                double[] kp = matvec(wk, attnInp[t]);
                double[] vp = matvec(wv, attnInp[t]);
                for (int h = 0; h < HEADS; h++) {
                    double[] slice = Arrays.copyOfRange(qp, h * HEAD_DIM, (h + 1) * HEAD_DIM);
                    slice = rmsNormVec(slice, qNormW, RMS_EPS);
                    if (SWA_PATTERN[l]) {
                        slice = applyRope(slice, t, ROPE_THETA, interleavedRope);
                    }
                    q[t][h] = slice;
                }
                for (int h = 0; h < KV_HEADS; h++) {
                    double[] ks = Arrays.copyOfRange(kp, h * HEAD_DIM, (h + 1) * HEAD_DIM);
                    ks = rmsNormVec(ks, kNormW, RMS_EPS);
                    if (SWA_PATTERN[l]) {
                        ks = applyRope(ks, t, ROPE_THETA, interleavedRope);
                    }
                    k[t][h] = ks;
                    v[t][h] = Arrays.copyOfRange(vp, h * HEAD_DIM, (h + 1) * HEAD_DIM);
                }
            }

            double[][] nextHidden = new double[seq][HIDDEN];
            for (int t = 0; t < seq; t++) {
                double[] flatAttn = new double[qDim];
                int minK = SWA_PATTERN[l] ? Math.max(0, t - SLIDING_WINDOW + 1) : 0;
                for (int h = 0; h < HEADS; h++) {
                    int kvh = h / gqaRatio;
                    double[] scores = new double[t - minK + 1];
                    double maxScore = Double.NEGATIVE_INFINITY;
                    for (int s = minK; s <= t; s++) {
                        double dot = 0.0;
                        for (int d = 0; d < HEAD_DIM; d++) {
                            dot += q[t][h][d] * k[s][kvh][d];
                        }
                        scores[s - minK] = dot * scale;
                        maxScore = Math.max(maxScore, scores[s - minK]);
                    }
                    double sumExp = 0.0;
                    for (int idx = 0; idx < scores.length; idx++) {
                        scores[idx] = Math.exp(scores[idx] - maxScore);
                        sumExp += scores[idx];
                    }
                    for (int d = 0; d < HEAD_DIM; d++) {
                        double acc = 0.0;
                        for (int s = minK; s <= t; s++) {
                            acc += (scores[s - minK] / sumExp) * v[s][kvh][d];
                        }
                        flatAttn[h * HEAD_DIM + d] = acc;
                    }
                }
                double[] gate = matvec(wGate, attnInp[t]);
                for (int i = 0; i < qDim; i++) {
                    flatAttn[i] *= 1.0 / (1.0 + Math.exp(-gate[i]));
                }
                double[] attnOut = rmsNormVec(matvec(wo, flatAttn), postAttnNormW, POST_NORM_EPS);
                double[] afterAttn = new double[HIDDEN];
                for (int i = 0; i < HIDDEN; i++) {
                    afterAttn[i] = hidden[t][i] + attnOut[i];
                }

                double[] ffnIn = rmsNormVec(afterAttn, ffnNormW, RMS_EPS);
                double[] fg = matvec(ffnGate, ffnIn);
                double[] fu = matvec(ffnUp, ffnIn);
                double[] fact = new double[INTERMEDIATE];
                for (int i = 0; i < INTERMEDIATE; i++) {
                    double sig = 1.0 / (1.0 + Math.exp(-fg[i]));
                    fact[i] = (fg[i] * sig) * fu[i];
                }
                double[] ffnOut = rmsNormVec(matvec(ffnDown, fact), postFfnNormW, POST_NORM_EPS);
                for (int i = 0; i < HIDDEN; i++) {
                    nextHidden[t][i] = afterAttn[i] + ffnOut[i];
                }
            }
            hidden = nextHidden;
        }

        double[] finalNormW = toDouble1d(w.get("output_norm.weight"));
        double[][] lmHead = toDouble2d(w.get("output.weight"));
        double[][] logits = new double[seq][VOCAB];
        for (int t = 0; t < seq; t++) {
            double[] normed = rmsNormVec(hidden[t], finalNormW, RMS_EPS);
            double[] raw = matvec(lmHead, normed);
            for (int v = 0; v < VOCAB; v++) {
                double scaled = raw[v] * OUTPUT_MULTIPLIER;
                logits[t][v] = SOFTCAP * Math.tanh(scaled / SOFTCAP);
            }
        }
        return logits;
    }

    private static double[] rmsNormVec(double[] x, double[] gamma, double eps) {
        double sumSq = 0.0;
        for (double v : x) {
            sumSq += v * v;
        }
        double invRms = 1.0 / Math.sqrt(sumSq / x.length + eps);
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = x[i] * invRms * (gamma != null ? gamma[i] : 1.0);
        }
        return out;
    }

    private static double[] applyRope(double[] x, int pos, double theta, boolean interleaved) {
        int d = x.length;
        int half = d / 2;
        double[] out = new double[d];
        for (int p = 0; p < half; p++) {
            double invFreq = 1.0 / Math.pow(theta, (2.0 * p) / d);
            double angle = pos * invFreq;
            double c = Math.cos(angle);
            double s = Math.sin(angle);
            int i0 = interleaved ? 2 * p : p;
            int i1 = interleaved ? 2 * p + 1 : p + half;
            out[i0] = x[i0] * c - x[i1] * s;
            out[i1] = x[i0] * s + x[i1] * c;
        }
        return out;
    }

    private static double[] matvec(double[][] w, double[] x) {
        double[] out = new double[w.length];
        for (int i = 0; i < w.length; i++) {
            double acc = 0.0;
            for (int j = 0; j < x.length; j++) {
                acc += w[i][j] * x[j];
            }
            out[i] = acc;
        }
        return out;
    }

    private static double[] toDouble1d(INDArray a) {
        float[] f = a.castTo(DataType.FLOAT).dup('c').data().asFloat();
        double[] d = new double[f.length];
        for (int i = 0; i < f.length; i++) {
            d[i] = f[i];
        }
        return d;
    }

    private static double[][] toDouble2d(INDArray a) {
        int r = (int) a.size(0);
        int c = (int) a.size(1);
        float[] f = a.castTo(DataType.FLOAT).dup('c').data().asFloat();
        double[][] d = new double[r][c];
        for (int i = 0; i < r; i++) {
            for (int j = 0; j < c; j++) {
                d[i][j] = f[i * c + j];
            }
        }
        return d;
    }

    private static Map<String, INDArray> buildFeed(long[] tokens, long posOffset, long cachePos,
                                                   int actualLen, int maxKv, DataType dtype) {
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(tokens).reshape(1, tokens.length));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, posOffset));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, cachePos));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) actualLen));
        feed.put("_causal_mask", causalMask(tokens.length, (int) cachePos, maxKv));
        for (int l = 0; l < LAYERS; l++) {
            feed.put("past_key_values." + l + ".key", Nd4j.zeros(dtype, 1, maxKv, KV_HEADS, HEAD_DIM));
            feed.put("past_key_values." + l + ".value", Nd4j.zeros(dtype, 1, maxKv, KV_HEADS, HEAD_DIM));
        }
        return feed;
    }

    private static INDArray causalMask(int qLen, int cachePos, int maxKv) {
        float[] bias = new float[qLen * maxKv];
        for (int q = 0; q < qLen; q++) {
            int absQ = cachePos + q;
            for (int k = 0; k < maxKv; k++) {
                bias[q * maxKv + k] = k <= absQ ? 0.0f : -1e9f;
            }
        }
        return Nd4j.create(bias, new long[]{1, 1, qLen, maxKv}, 'c');
    }

    private static INDArray rand2d(Random rng, int rows, int cols, double scale) {
        float[] data = new float[rows * cols];
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) ((rng.nextDouble() * 2.0 - 1.0) * scale);
        }
        return Nd4j.create(data, new long[]{rows, cols}, 'c');
    }

    private static INDArray rand1d(Random rng, int len, double center, double spread) {
        float[] data = new float[len];
        for (int i = 0; i < len; i++) {
            data[i] = (float) (center + (rng.nextDouble() * 2.0 - 1.0) * spread);
        }
        return Nd4j.create(data, new long[]{len}, 'c');
    }

    private static void writeSafeTensorsFile(File file, Map<String, INDArray> tensors) throws IOException {
        Map<String, Object> headerMap = new LinkedHashMap<>();
        List<byte[]> payloads = new ArrayList<>(tensors.size());
        long offset = 0;
        for (Map.Entry<String, INDArray> e : tensors.entrySet()) {
            INDArray arr = e.getValue().dup('c');
            SafeTensorsDtype stDtype = SafeTensorsDtype.fromNd4jType(arr.dataType());
            ByteBuffer nio = arr.data().asNio().duplicate();
            nio.rewind();
            byte[] raw = new byte[nio.remaining()];
            nio.get(raw);
            Map<String, Object> meta = new LinkedHashMap<>();
            meta.put("dtype", stDtype.getName());
            long[] shape = arr.shape();
            List<Long> shapeList = new ArrayList<>(shape.length);
            for (long dim : shape) {
                shapeList.add(dim);
            }
            meta.put("shape", shapeList);
            meta.put("data_offsets", List.of(offset, offset + raw.length));
            headerMap.put(e.getKey(), meta);
            payloads.add(raw);
            offset += raw.length;
        }
        byte[] headerBytes = new Gson().toJson(headerMap).getBytes(StandardCharsets.UTF_8);
        try (FileOutputStream fos = new FileOutputStream(file)) {
            ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            lenBuf.putLong(headerBytes.length);
            fos.write(lenBuf.array());
            fos.write(headerBytes);
            for (byte[] p : payloads) {
                fos.write(p);
            }
        }
    }
}
