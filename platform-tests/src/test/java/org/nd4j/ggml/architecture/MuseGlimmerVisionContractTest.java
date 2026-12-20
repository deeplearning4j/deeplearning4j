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
import org.eclipse.deeplearning4j.pipeline.PipelineLoader;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsPipelineLoader;
import org.eclipse.deeplearning4j.safetensors.architecture.MuseGlimmerSafeTensorsBuilder;
import org.eclipse.deeplearning4j.vlm.model.encoder.MuseGlimmerVisionEncoder;
import org.eclipse.deeplearning4j.vlm.model.encoder.VisionEncoderIOConfig;
import org.eclipse.deeplearning4j.vlm.preprocessing.MuseGlimmerImageProcessor;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.common.config.ND4JInferenceWeightDataType;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.awt.image.BufferedImage;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Contract tests for Meta Muse Glimmer (1.0 / 1.5) vision encoder + multimodal adapter/projection:
 * <ul>
 *   <li>Exact FP64 mathematical oracle across {@code FLOAT}, {@code HALF}, and {@code BFLOAT16},
 *       including bilinear 2-D pos-emb, window vs full attention isolation, 2-D axial RoPE, exact
 *       erf GELU, channel-outer pixel shuffle, 3-layer adapter/projection, and weightless
 *       {@code perception_emb_norm};</li>
 *   <li>GGUF {@code mmproj} ({@code ropeType=1} interleaved pairs + split 4-D temporal patch slabs)
 *       equivalence against sharded HuggingFace SafeTensors ({@code ropeType=0} split-half) via
 *       {@link SafeTensorsPipelineLoader#loadVisionModel} + SDZ save/reload round-trip;</li>
 *   <li>Mixed ModelOpt NVFP4 + FP8 ({@code Muse-Glimmer-1.5-30B-NVFP4}) vision checkpoints;</li>
 *   <li>Mixed {@code int4_affine} + {@code int8_symmetric} ({@code Muse-Glimmer-1.5-30B-INT4}) vision checkpoints;</li>
 *   <li>End-to-end {@link MuseGlimmerImageProcessor} + {@link MuseGlimmerVisionEncoder} +
 *       {@link VisionEncoderIOConfig#discover} + {@link MuseGlimmerSafeTensorsBuilder#buildMultimodalGraphs}
 *       + merged {@code inputs_embeds} decoder execution.</li>
 * </ul>
 */
@DisplayName("Muse Glimmer Vision Encoder & Multimodal Contract Tests")
class MuseGlimmerVisionContractTest {

    private static final int HIDDEN = 32;
    private static final int INTERMEDIATE = 64;
    private static final int HEADS = 4;
    private static final int HEAD_DIM = HIDDEN / HEADS; // 8 (divisible by 4)
    private static final int PATCH_SIZE = 2;
    private static final int PATCH_TEMPORAL = 2;
    private static final int MERGE_SIZE = 2;
    private static final int POS_H = 2;
    private static final int POS_W = 2;
    private static final int LAYERS = 2; // layer 0 = window_attention, layer 1 = full_attention
    private static final int OUT_HIDDEN = HIDDEN * MERGE_SIZE * MERGE_SIZE; // 128
    private static final int PROJ_HIDDEN = 32;
    private static final int LLM_HIDDEN = 32;
    private static final double LN_EPS = 1e-5;
    private static final double ROPE_THETA = 10_000.0;

    private static final float[] E2M1_LUT = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    private static final float[] E4M3_MAGNITUDE = buildE4M3Table();

    private static float[] buildE4M3Table() {
        float[] lut = new float[128];
        for (int i = 0; i < 128; i++) {
            int exp = (i >>> 3) & 0x0F;
            int mant = i & 0x07;
            if (exp == 0) {
                lut[i] = (float) (Math.scalb((double) mant / 8.0, -6));
            } else if (exp == 15 && mant == 7) {
                lut[i] = 0.0f;
            } else {
                lut[i] = (float) (Math.scalb(1.0 + (double) mant / 8.0, exp - 7));
            }
        }
        return lut;
    }

    @Test
    @DisplayName("Vision graph matches standalone FP64 oracle across FLOAT, HALF, BFLOAT16 and isolates windows")
    void matchesFp64OracleAcrossFloatHalfAndBfloat16() {
        // 4x4 patch grid over 2x2 windows -> 4 distinct windows (exercises multi-window permutation & masking!)
        int gridH = 4;
        int gridW = 4;
        Map<String, INDArray> hfWeights = createVisionHfWeights(new Random(20261221L), LAYERS);
        Map<String, Object> config = createVisionRootConfig(LAYERS, true);

        MuseGlimmerImageProcessor processor = MuseGlimmerImageProcessor.builder()
                .patchSize(PATCH_SIZE)
                .patchTemporal(PATCH_TEMPORAL)
                .mergeSize(MERGE_SIZE)
                .posEmbHeight(POS_H)
                .posEmbWidth(POS_W)
                .useIjPosEncoding(true)
                .build();

        float[] chw = randomFloats(new Random(99L), 3 * (gridH * PATCH_SIZE) * (gridW * PATCH_SIZE), 0.7f);
        double[][] expected;
        try (MuseGlimmerImageProcessor.ProcessedInputs inputsF32 =
                     processor.preprocessNormalizedChw(chw, gridH * PATCH_SIZE, gridW * PATCH_SIZE, DataType.FLOAT)) {
            expected = fp64VisionOracle(hfWeights, inputsF32, LAYERS, true);
        }

        MuseGlimmerSafeTensorsBuilder builder = new MuseGlimmerSafeTensorsBuilder();
        DataType[] dtypes = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};
        double[] tolerances = {1e-4, 3e-2, 6e-2};

        for (int i = 0; i < dtypes.length; i++) {
            DataType dt = dtypes[i];
            ConversionOptions opts = ConversionOptions.forInference();
            opts.setTargetDataType(dt);
            SameDiff graph = builder.buildVisionGraph(hfWeights, config, opts);

            try (MuseGlimmerImageProcessor.ProcessedInputs inputs =
                         processor.preprocessNormalizedChw(chw, gridH * PATCH_SIZE, gridW * PATCH_SIZE, dt)) {
                INDArray out = graph.output(inputs.toInputMap(), MuseGlimmerVisionArchitecture.OUTPUT_IMAGE_EMBEDS)
                        .get(MuseGlimmerVisionArchitecture.OUTPUT_IMAGE_EMBEDS);
                assertNotNull(out);
                assertArrayEquals(new long[]{1, (gridH / MERGE_SIZE) * (gridW / MERGE_SIZE), LLM_HIDDEN}, out.shape());
                double maxDiff = maxAbsDiff(out, expected);
                assertTrue(maxDiff <= tolerances[i],
                        "dtype=" + dt + " maxDiff=" + maxDiff + " > tol=" + tolerances[i]);
            }
        }

        // Window-attention isolation check: with ONLY window-attention layers, perturbing patch (3,3) in
        // window (1,1) must not alter the output token for cell (0,0) in window (0,0)!
        Map<String, Object> windowOnlyConfig = createVisionRootConfig(1, true);
        Map<String, Object> vCfg = castMap(windowOnlyConfig.get("vision_config"));
        vCfg.put("layer_types", List.of("window_attention"));
        Map<String, INDArray> oneLayerWeights = createVisionHfWeights(new Random(20261221L), 1);
        SameDiff windowOnlyGraph = builder.buildVisionGraph(
                oneLayerWeights, windowOnlyConfig, ConversionOptions.forInference(ND4JInferenceWeightDataType.FLOAT32));

        float[] chwPerturbed = chw.clone();
        // Perturb bottom-right patch (gh=3, gw=3) pixels
        int imgH = gridH * PATCH_SIZE;
        int imgW = gridW * PATCH_SIZE;
        for (int y = 3 * PATCH_SIZE; y < imgH; y++) {
            for (int x = 3 * PATCH_SIZE; x < imgW; x++) {
                chwPerturbed[y * imgW + x] += 5.0f;
            }
        }
        try (MuseGlimmerImageProcessor.ProcessedInputs inBase =
                     processor.preprocessNormalizedChw(chw, imgH, imgW, DataType.FLOAT);
             MuseGlimmerImageProcessor.ProcessedInputs inPert =
                     processor.preprocessNormalizedChw(chwPerturbed, imgH, imgW, DataType.FLOAT)) {
            INDArray baseOut = windowOnlyGraph.output(inBase.toInputMap(), "image_embeds").get("image_embeds");
            INDArray pertOut = windowOnlyGraph.output(inPert.toInputMap(), "image_embeds").get("image_embeds");
            double cell0Diff = 0.0;
            double cell3Diff = 0.0;
            for (int d = 0; d < LLM_HIDDEN; d++) {
                cell0Diff = Math.max(cell0Diff, Math.abs(baseOut.getFloat(0, 0, d) - pertOut.getFloat(0, 0, d)));
                cell3Diff = Math.max(cell3Diff, Math.abs(baseOut.getFloat(0, 3, d) - pertOut.getFloat(0, 3, d)));
            }
            assertTrue(cell0Diff <= 1e-5, "Window isolation violated for cell (0,0): diff=" + cell0Diff);
            assertTrue(cell3Diff > 1e-2, "Perturbed cell (1,1) should change noticeably: diff=" + cell3Diff);
        }
    }

    @Test
    @DisplayName("GGUF mmproj (split 4-D patch slabs + interleaved RoPE) matches sharded SafeTensors + SDZ round-trip")
    void ggufMmprojInterleavedRopeMatchesHfSafeTensorsSplitHalfRopeAndRoundTripsSdz(@TempDir Path tempDir)
            throws IOException {
        int gridH = 4;
        int gridW = 4;
        Map<String, INDArray> hfWeights = createVisionHfWeights(new Random(777L), LAYERS);
        Map<String, Object> config = createVisionRootConfig(LAYERS, true);

        // 1. Write sharded SafeTensors + config.json + model.safetensors.index.json and load via SafeTensorsPipelineLoader
        writeShardedSafeTensorsDir(tempDir, config, hfWeights);
        SafeTensorsPipelineLoader loader = new SafeTensorsPipelineLoader();
        PipelineLoader.LoadConfig fp32LoadConfig = PipelineLoader.LoadConfig.builder()
                .convertToFloat32(true)
                .build();
        SameDiff hfVisionGraph = loader.loadVisionModel(tempDir.toFile(), fp32LoadConfig);

        // 2. Build equivalent GGUF mmproj weights:
        //    - Split patch_embedding [C, 2*3*ps*ps] into 4-D v.patch_embd.weight & v.patch_embd.weight.1 [C, 3, ps, ps]
        //    - Unpermute q_proj & k_proj weights AND biases from split-half to interleaved adjacent pairs (ropeType=1)
        Map<String, INDArray> ggufWeights = convertHfVisionToGgufMmprojWeights(hfWeights, LAYERS);
        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_HAS_VISION_ENCODER, Boolean.TRUE);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_PROJECTOR_TYPE, MuseGlimmerVisionArchitecture.PROJECTOR_TYPE_V1_5);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_EMBEDDING_LENGTH, HIDDEN);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_BLOCK_COUNT, LAYERS);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_FFN_LENGTH, INTERMEDIATE);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_HEAD_COUNT, HEADS);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_LN_EPS, LN_EPS);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_PATCH_SIZE, PATCH_SIZE);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_SPATIAL_MERGE_SIZE, MERGE_SIZE);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_POS_EMB_HEIGHT, POS_H);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_POS_EMB_WIDTH, POS_W);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_ROPE_FREQ_BASE, ROPE_THETA);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_ROPE_TYPE, 1);

        GGMLMetadata ggufMeta = GGMLMetadata.builder()
                .architecture("clip")
                .numLayers(LAYERS)
                .hiddenSize(HIDDEN)
                .intermediateSize(INTERMEDIATE)
                .numAttentionHeads(HEADS)
                .numKVHeads(HEADS)
                .layerNormEpsilon((float) LN_EPS)
                .ropeFreqBase((float) ROPE_THETA)
                .rawMetadata(raw)
                .build();

        SameDiff ggufVisionGraph = new MuseGlimmerVisionArchitecture()
                .buildGraph(ggufMeta, ggufWeights, ConversionOptions.forInference(ND4JInferenceWeightDataType.FLOAT32));

        MuseGlimmerImageProcessor processor = MuseGlimmerImageProcessor.builder()
                .patchSize(PATCH_SIZE)
                .patchTemporal(PATCH_TEMPORAL)
                .mergeSize(MERGE_SIZE)
                .posEmbHeight(POS_H)
                .posEmbWidth(POS_W)
                .useIjPosEncoding(true)
                .build();

        float[] chw = randomFloats(new Random(42L), 3 * (gridH * PATCH_SIZE) * (gridW * PATCH_SIZE), 0.8f);
        try (MuseGlimmerImageProcessor.ProcessedInputs inputs =
                     processor.preprocessNormalizedChw(chw, gridH * PATCH_SIZE, gridW * PATCH_SIZE, DataType.FLOAT)) {
            INDArray hfOut = hfVisionGraph.output(inputs.toInputMap(), "image_embeds").get("image_embeds");
            INDArray ggufOut = ggufVisionGraph.output(inputs.toInputMap(), "image_embeds").get("image_embeds");

            double diff = maxAbsDiff(hfOut, ggufOut);
            assertTrue(diff <= 1e-4, "HF SafeTensors vs GGUF mmproj vision diff=" + diff);

            // 3. SDZ round-trip
            File sdzFile = tempDir.resolve("muse-glimmer-vision.sdz").toFile();
            SDZSerializer.save(ggufVisionGraph, sdzFile, false, Map.of());
            SameDiff reloaded = SDZSerializer.load(sdzFile, false);
            INDArray sdzOut = reloaded.output(inputs.toInputMap(), "image_embeds").get("image_embeds");
            double sdzDiff = maxAbsDiff(ggufOut, sdzOut);
            assertTrue(sdzDiff <= 1e-5, "SDZ round-trip vision diff=" + sdzDiff);
        }
    }

    @Test
    @DisplayName("ModelOpt NVFP4 + FP8 mixed vision checkpoint (Muse-Glimmer-1.5-30B-NVFP4 layout) matches reference")
    void modelOptNvfp4AndFp8MixedVisionMatchesDequantizedReference() {
        int gridH = 2;
        int gridW = 2;
        Random rng = new Random(1530L);
        Map<String, INDArray> denseWeights = createVisionHfWeights(rng, LAYERS);
        Map<String, INDArray> mixedWeights = new LinkedHashMap<>(denseWeights);
        Map<String, INDArray> refDequantWeights = new LinkedHashMap<>(denseWeights);

        // Layer 0: q/k/v/proj/fc2 as per-tensor FP8 weight_scale_inv; fc1 as ModelOpt NVFP4 (matching Muse-Glimmer-1.5-30B-NVFP4)
        // Layer 1: q/k as 16x16 block-wise FP8 weight_scale_inv; fc1 as ModelOpt NVFP4
        String[] fp8PerTensorKeys = {
                "model.vision_tower.layers.0.self_attn.q_proj",
                "model.vision_tower.layers.0.self_attn.k_proj",
                "model.vision_tower.layers.0.self_attn.v_proj",
                "model.vision_tower.layers.0.self_attn.proj",
                "model.vision_tower.layers.0.mlp.fc2"
        };
        for (String base : fp8PerTensorKeys) {
            replaceWithPerTensorFp8(mixedWeights, refDequantWeights, base, 0.25f);
        }
        replaceWithBlockFp8(mixedWeights, refDequantWeights, "model.vision_tower.layers.1.self_attn.q_proj", 16, 16, rng);
        replaceWithBlockFp8(mixedWeights, refDequantWeights, "model.vision_tower.layers.1.self_attn.k_proj", 16, 16, rng);
        replaceWithNvfp4(mixedWeights, refDequantWeights, "model.vision_tower.layers.0.mlp.fc1", rng);
        replaceWithNvfp4(mixedWeights, refDequantWeights, "model.vision_tower.layers.1.mlp.fc1", rng);

        Map<String, Object> config = createVisionRootConfig(LAYERS, true);
        MuseGlimmerSafeTensorsBuilder builder = new MuseGlimmerSafeTensorsBuilder();
        ConversionOptions fp32Opts = ConversionOptions.forInference(ND4JInferenceWeightDataType.FLOAT32);
        SameDiff mixedGraph = builder.buildVisionGraph(mixedWeights, config, fp32Opts);
        SameDiff refGraph = builder.buildVisionGraph(refDequantWeights, config, fp32Opts);

        MuseGlimmerImageProcessor processor = MuseGlimmerImageProcessor.builder()
                .patchSize(PATCH_SIZE)
                .patchTemporal(PATCH_TEMPORAL)
                .mergeSize(MERGE_SIZE)
                .posEmbHeight(POS_H)
                .posEmbWidth(POS_W)
                .useIjPosEncoding(true)
                .build();
        float[] chw = randomFloats(new Random(314L), 3 * (gridH * PATCH_SIZE) * (gridW * PATCH_SIZE), 0.7f);
        try (MuseGlimmerImageProcessor.ProcessedInputs inputs =
                     processor.preprocessNormalizedChw(chw, gridH * PATCH_SIZE, gridW * PATCH_SIZE, DataType.FLOAT)) {
            INDArray mixedOut = mixedGraph.output(inputs.toInputMap(), "image_embeds").get("image_embeds");
            INDArray refOut = refGraph.output(inputs.toInputMap(), "image_embeds").get("image_embeds");
            double diff = maxAbsDiff(mixedOut, refOut);
            assertTrue(diff <= 5e-3, "NVFP4 + FP8 mixed vision diff=" + diff);
        }
    }

    @Test
    @DisplayName("INT4-affine + INT8-symmetric vision checkpoint (Muse-Glimmer-1.5-30B-INT4 layout) matches reference")
    void int4AffineAndInt8SymmetricVisionMatchesDequantizedReference() {
        int gridH = 2;
        int gridW = 2;
        int groupSize = 16;
        Random rng = new Random(404L);
        Map<String, INDArray> denseWeights = createVisionHfWeights(rng, LAYERS);
        Map<String, INDArray> quantWeights = new LinkedHashMap<>(denseWeights);
        Map<String, INDArray> refDequantWeights = new LinkedHashMap<>(denseWeights);

        for (int l = 0; l < LAYERS; l++) {
            String p = "model.vision_tower.layers." + l + ".";
            // int4_affine: q_proj, k_proj, proj, fc1
            for (String proj : new String[]{"self_attn.q_proj", "self_attn.k_proj", "self_attn.proj", "mlp.fc1"}) {
                replaceWithInt4Affine(quantWeights, refDequantWeights, p + proj, groupSize, rng);
            }
            // int8_symmetric: v_proj, fc2
            for (String proj : new String[]{"self_attn.v_proj", "mlp.fc2"}) {
                replaceWithInt8Symmetric(quantWeights, refDequantWeights, p + proj, groupSize, rng);
            }
        }

        Map<String, Object> config = createVisionRootConfig(LAYERS, true);
        MuseGlimmerSafeTensorsBuilder builder = new MuseGlimmerSafeTensorsBuilder();
        ConversionOptions fp32Opts = ConversionOptions.forInference(ND4JInferenceWeightDataType.FLOAT32);
        SameDiff quantGraph = builder.buildVisionGraph(quantWeights, config, fp32Opts);
        SameDiff refGraph = builder.buildVisionGraph(refDequantWeights, config, fp32Opts);

        MuseGlimmerImageProcessor processor = MuseGlimmerImageProcessor.builder()
                .patchSize(PATCH_SIZE)
                .patchTemporal(PATCH_TEMPORAL)
                .mergeSize(MERGE_SIZE)
                .posEmbHeight(POS_H)
                .posEmbWidth(POS_W)
                .useIjPosEncoding(true)
                .build();
        float[] chw = randomFloats(new Random(2718L), 3 * (gridH * PATCH_SIZE) * (gridW * PATCH_SIZE), 0.6f);
        try (MuseGlimmerImageProcessor.ProcessedInputs inputs =
                     processor.preprocessNormalizedChw(chw, gridH * PATCH_SIZE, gridW * PATCH_SIZE, DataType.FLOAT)) {
            INDArray quantOut = quantGraph.output(inputs.toInputMap(), "image_embeds").get("image_embeds");
            INDArray refOut = refGraph.output(inputs.toInputMap(), "image_embeds").get("image_embeds");
            double diff = maxAbsDiff(quantOut, refOut);
            assertTrue(diff <= 1e-4, "int4_affine + int8_symmetric vision diff=" + diff);
        }
    }

    @Test
    @DisplayName("End-to-end VLM: MuseGlimmerImageProcessor + MuseGlimmerVisionEncoder + EmbeddingMerger + multimodal decoder")
    void vlmImageProcessorAndVisionEncoderAndMultimodalDecoderEndToEnd() {
        // 1. Smart resize contract check (factor = 14 * 2 = 28)
        MuseGlimmerImageProcessor defaultProc = MuseGlimmerImageProcessor.museGlimmer15();
        int[] resized = defaultProc.smartResize(1000, 1500);
        assertEquals(0, resized[0] % 28);
        assertEquals(0, resized[1] % 28);
        assertTrue((long) resized[0] * resized[1] <= 1024L * 28L * 28L);

        // 2. Verify v1.5 (use_ij=true) vs v1.0 (use_ij=false) coordinate swap on non-square grid (2x4)
        MuseGlimmerImageProcessor procV15 = MuseGlimmerImageProcessor.builder()
                .patchSize(PATCH_SIZE).patchTemporal(PATCH_TEMPORAL).mergeSize(MERGE_SIZE)
                .posEmbHeight(POS_H).posEmbWidth(POS_W).useIjPosEncoding(true).build();
        MuseGlimmerImageProcessor procV10 = MuseGlimmerImageProcessor.builder()
                .patchSize(PATCH_SIZE).patchTemporal(PATCH_TEMPORAL).mergeSize(MERGE_SIZE)
                .posEmbHeight(POS_H).posEmbWidth(POS_W).useIjPosEncoding(false).build();
        float[] rectChw = randomFloats(new Random(55L), 3 * (2 * PATCH_SIZE) * (4 * PATCH_SIZE), 0.5f);
        try (MuseGlimmerImageProcessor.ProcessedInputs in15 = procV15.preprocessNormalizedChw(rectChw, 4, 8, DataType.FLOAT);
             MuseGlimmerImageProcessor.ProcessedInputs in10 = procV10.preprocessNormalizedChw(rectChw, 4, 8, DataType.FLOAT)) {
            assertEquals(2, in15.getNumOutputTokens());
            // Token (h=0, w=3) maps to different pos-table coords when (h, w) is swapped!
            double posWeightDiff = maxAbsDiff(in15.getPosWeights(), in10.getPosWeights());
            assertTrue(posWeightDiff > 1e-3, "v1.5 and v1.0 pos_weights must differ on non-square grids");
        }

        // 3. Full multimodal SafeTensors build: language_model + embed_tokens + decoder_inputs_embeds + vision_encoder
        Map<String, INDArray> fullWeights = createCombinedMultimodalHfWeights(new Random(888L));
        Map<String, Object> fullConfig = createCombinedMultimodalConfig();

        MuseGlimmerSafeTensorsBuilder builder = new MuseGlimmerSafeTensorsBuilder();
        Map<String, SameDiff> graphs = builder.buildMultimodalGraphs(
                fullWeights, fullConfig, ConversionOptions.forInference(ND4JInferenceWeightDataType.FLOAT32));
        assertTrue(graphs.containsKey("language_model"));
        assertTrue(graphs.containsKey("embed_tokens"));
        assertTrue(graphs.containsKey("decoder_inputs_embeds"));
        assertTrue(graphs.containsKey("vision_encoder"));

        SameDiff visionGraph = graphs.get("vision_encoder");
        VisionEncoderIOConfig ioConfig = VisionEncoderIOConfig.discover(visionGraph);
        assertEquals("pixel_values", ioConfig.getPixelValuesName());
        assertEquals("image_embeds", ioConfig.getPrimaryOutputName());

        MuseGlimmerVisionEncoder encoder = new MuseGlimmerVisionEncoder(visionGraph, procV15);
        BufferedImage img = new BufferedImage(8, 8, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < 8; y++) {
            for (int x = 0; x < 8; x++) {
                img.setRGB(x, y, ((x * 31) << 16) | ((y * 31) << 8) | ((x + y) * 15));
            }
        }
        INDArray imageEmbeds = encoder.encode(img);
        assertArrayEquals(new long[]{1, 4, LLM_HIDDEN}, imageEmbeds.shape());

        // 4. First verify text-only parity between language_model(input_ids) and embed_tokens + decoder_inputs_embeds
        int vocab = 64;
        int seqLen = 6;
        int[] textTokens = {1, 5, 9, 12, 3, 7};
        INDArray inputIds = Nd4j.createFromArray(new long[][]{{1, 5, 9, 12, 3, 7}});
        SameDiff embedTokens = graphs.get("embed_tokens");
        INDArray textEmbeds = embedTokens.output(Map.of("input_ids", inputIds), "inputs_embeds").get("inputs_embeds");
        assertArrayEquals(new long[]{1, seqLen, LLM_HIDDEN}, textEmbeds.shape());

        INDArray lmLogits = runDecoderPrefill(graphs.get("language_model"), "input_ids", inputIds, seqLen, 2, 2, 16);
        INDArray embedsLogits = runDecoderPrefill(
                graphs.get("decoder_inputs_embeds"), "inputs_embeds", textEmbeds, seqLen, 2, 2, 16);
        double textParityDiff = maxAbsDiff(lmLogits, embedsLogits);
        assertTrue(textParityDiff <= 1e-4, "language_model vs embed_tokens+decoder_inputs_embeds diff=" + textParityDiff);

        // 5. Now merge 4 image embeddings into a 6-token prompt (positions 1..4 are image_token_id) and run decoder!
        int imgTokId = 63; // within tiny vocab=64 for synthetic test
        MuseGlimmerVisionEncoder customTokEncoder = new MuseGlimmerVisionEncoder(visionGraph, procV15, imgTokId, 62);
        int[] mmPrompt = {1, imgTokId, imgTokId, imgTokId, imgTokId, 7};
        INDArray mmIds = Nd4j.createFromArray(new long[][]{{1, imgTokId, imgTokId, imgTokId, imgTokId, 7}});
        INDArray mmTextEmbeds = embedTokens.output(Map.of("input_ids", mmIds), "inputs_embeds").get("inputs_embeds");
        INDArray mergedEmbeds = customTokEncoder.mergeIntoTextEmbeddings(mmTextEmbeds, imageEmbeds, mmPrompt);
        assertArrayEquals(new long[]{1, seqLen, LLM_HIDDEN}, mergedEmbeds.shape());

        INDArray mmLogits = runDecoderPrefill(
                graphs.get("decoder_inputs_embeds"), "inputs_embeds", mergedEmbeds, seqLen, 2, 2, 16);
        assertArrayEquals(new long[]{1, seqLen, vocab}, mmLogits.shape());
        assertTrue(maxAbsDiff(mmLogits, embedsLogits) > 1e-3,
                "Merged multimodal embeddings must produce distinct decoder logits from text-only embeddings");
    }

    // =========================================================================
    // Standalone FP64 Mathematical Oracle
    // =========================================================================

    private static double[][] fp64VisionOracle(Map<String, INDArray> hf,
                                               MuseGlimmerImageProcessor.ProcessedInputs inputs,
                                               int numLayers, boolean applyPerceptionNorm) {
        int nTok = (int) inputs.getPixelValues().size(0);
        int patchDim = (int) inputs.getPixelValues().size(1);

        double[][] x = toDouble2d(inputs.getPixelValues());
        double[][] patchW = toDouble2d(hf.get("model.vision_tower.patch_embedder.patch_embedding.weight"));
        double[][] h = linear2d(x, patchW, null); // [nTok, HIDDEN]

        // Bilinear 2-D learned position embedding
        double[][] posTable = toDouble2d(hf.get("model.vision_tower.patch_embedder.position_embedding_table.weight"));
        for (int t = 0; t < nTok; t++) {
            for (int k = 0; k < 4; k++) {
                int idx = (int) inputs.getPosIndices().getLong(t, k);
                double wgt = inputs.getPosWeights().getDouble(t, k);
                if (wgt != 0.0) {
                    for (int d = 0; d < HIDDEN; d++) {
                        h[t][d] += posTable[idx][d] * wgt;
                    }
                }
            }
        }

        // Pre-LayerNorm + window permutation
        h = layerNorm2d(h, toDouble1d(hf.get("model.vision_tower.ln_pre.weight")),
                toDouble1d(hf.get("model.vision_tower.ln_pre.bias")), LN_EPS);
        h = gatherRows(h, toLong1d(inputs.getWindowIndex()));

        // Precompute 2-D axial RoPE (HF split-half)
        int halfHead = HEAD_DIM / 2;
        int quarterHead = HEAD_DIM / 4;
        double[] invFreq = new double[quarterHead];
        for (int k = 0; k < quarterHead; k++) {
            invFreq[k] = 1.0 / Math.pow(ROPE_THETA, (2.0 * k) / halfHead);
        }
        double[][] cosHalf = new double[nTok][halfHead];
        double[][] sinHalf = new double[nTok][halfHead];
        for (int t = 0; t < nTok; t++) {
            double pw = inputs.getPosW().getDouble(t);
            double ph = inputs.getPosH().getDouble(t);
            for (int k = 0; k < quarterHead; k++) {
                double aw = pw * invFreq[k];
                double ah = ph * invFreq[k];
                cosHalf[t][k] = Math.cos(aw);
                sinHalf[t][k] = Math.sin(aw);
                cosHalf[t][quarterHead + k] = Math.cos(ah);
                sinHalf[t][quarterHead + k] = Math.sin(ah);
            }
        }

        double[][] winMask = new double[nTok][nTok];
        for (int i = 0; i < nTok; i++) {
            for (int j = 0; j < nTok; j++) {
                winMask[i][j] = inputs.getWindowMask().getDouble(0, 0, i, j);
            }
        }

        double scale = 1.0 / Math.sqrt(HEAD_DIM);
        for (int l = 0; l < numLayers; l++) {
            String p = "model.vision_tower.layers." + l + ".";
            boolean isFull = ((l + 1) % 4 == 0) || (l == numLayers - 1);

            double[][] n1 = layerNorm2d(h, toDouble1d(hf.get(p + "norm1.weight")),
                    toDouble1d(hf.get(p + "norm1.bias")), LN_EPS);
            double[][] q = linear2d(n1, toDouble2d(hf.get(p + "self_attn.q_proj.weight")),
                    toDouble1d(hf.get(p + "self_attn.q_proj.bias")));
            double[][] k = linear2d(n1, toDouble2d(hf.get(p + "self_attn.k_proj.weight")),
                    toDouble1d(hf.get(p + "self_attn.k_proj.bias")));
            double[][] v = linear2d(n1, toDouble2d(hf.get(p + "self_attn.v_proj.weight")),
                    toDouble1d(hf.get(p + "self_attn.v_proj.bias")));

            // Apply HF split-half 2-D axial RoPE per head
            double[][][] qH = reshapeHeads(q, HEADS, HEAD_DIM);
            double[][][] kH = reshapeHeads(k, HEADS, HEAD_DIM);
            double[][][] vH = reshapeHeads(v, HEADS, HEAD_DIM);
            applySplitHalfRopeInPlace(qH, cosHalf, sinHalf);
            applySplitHalfRopeInPlace(kH, cosHalf, sinHalf);

            double[][] attnFlat = new double[nTok][HIDDEN];
            for (int hd = 0; hd < HEADS; hd++) {
                for (int i = 0; i < nTok; i++) {
                    double[] scores = new double[nTok];
                    double maxS = Double.NEGATIVE_INFINITY;
                    for (int j = 0; j < nTok; j++) {
                        double dot = 0.0;
                        for (int d = 0; d < HEAD_DIM; d++) {
                            dot += qH[i][hd][d] * kH[j][hd][d];
                        }
                        double s = dot * scale + (isFull ? 0.0 : winMask[i][j]);
                        scores[j] = s;
                        if (s > maxS) {
                            maxS = s;
                        }
                    }
                    double sumExp = 0.0;
                    for (int j = 0; j < nTok; j++) {
                        scores[j] = Math.exp(scores[j] - maxS);
                        sumExp += scores[j];
                    }
                    for (int d = 0; d < HEAD_DIM; d++) {
                        double acc = 0.0;
                        for (int j = 0; j < nTok; j++) {
                            acc += (scores[j] / sumExp) * vH[j][hd][d];
                        }
                        attnFlat[i][hd * HEAD_DIM + d] = acc;
                    }
                }
            }

            double[][] attnProj = linear2d(attnFlat, toDouble2d(hf.get(p + "self_attn.proj.weight")),
                    toDouble1d(hf.get(p + "self_attn.proj.bias")));
            h = add2d(h, attnProj);

            double[][] n2 = layerNorm2d(h, toDouble1d(hf.get(p + "norm2.weight")),
                    toDouble1d(hf.get(p + "norm2.bias")), LN_EPS);
            double[][] up = linear2d(n2, toDouble2d(hf.get(p + "mlp.fc1.weight")),
                    toDouble1d(hf.get(p + "mlp.fc1.bias")));
            for (int i = 0; i < nTok; i++) {
                for (int d = 0; d < up[i].length; d++) {
                    up[i][d] = exactErfGeluScalar(up[i][d]);
                }
            }
            double[][] down = linear2d(up, toDouble2d(hf.get(p + "mlp.fc2.weight")),
                    toDouble1d(hf.get(p + "mlp.fc2.bias")));
            h = add2d(h, down);
        }

        // Un-permute + post-LayerNorm + channel-outer pixel shuffle
        h = gatherRows(h, toLong1d(inputs.getReverseWindowIndex()));
        h = layerNorm2d(h, toDouble1d(hf.get("model.vision_tower.ln_post.weight")),
                toDouble1d(hf.get("model.vision_tower.ln_post.bias")), LN_EPS);

        long[] shuffleIdx = toLong1d(inputs.getPixelShuffleIndex());
        int mergeSq = MERGE_SIZE * MERGE_SIZE;
        int nOut = shuffleIdx.length / mergeSq;
        double[][] shuffled = new double[nOut][HIDDEN * mergeSq];
        for (int o = 0; o < nOut; o++) {
            for (int c = 0; c < HIDDEN; c++) {
                for (int m = 0; m < mergeSq; m++) {
                    int srcTok = (int) shuffleIdx[o * mergeSq + m];
                    shuffled[o][c * mergeSq + m] = h[srcTok][c];
                }
            }
        }

        // Adapter + Projection + weightless perception_emb_norm
        double[][] mm0 = linear2d(shuffled, toDouble2d(hf.get("model.vision_adapter.fc1.weight")), null);
        for (double[] row : mm0) {
            for (int d = 0; d < row.length; d++) {
                row[d] = exactErfGeluScalar(row[d]);
            }
        }
        double[][] mm1 = linear2d(mm0, toDouble2d(hf.get("model.vision_adapter.fc2.weight")), null);
        for (double[] row : mm1) {
            for (int d = 0; d < row.length; d++) {
                row[d] = exactErfGeluScalar(row[d]);
            }
        }
        double[][] mm2 = linear2d(mm1, toDouble2d(hf.get("model.vision_projection.weight")), null);
        if (applyPerceptionNorm) {
            mm2 = rmsNormWeightless2d(mm2, LN_EPS);
        }
        return mm2;
    }

    private static double exactErfGeluScalar(double x) {
        return 0.5 * x * (1.0 + erf(x / Math.sqrt(2.0)));
    }

    private static double erf(double x) {
        double sign = x < 0 ? -1.0 : 1.0;
        double ax = Math.abs(x);
        // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
        double t = 1.0 / (1.0 + 0.3275911 * ax);
        double poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        return sign * (1.0 - poly * Math.exp(-ax * ax));
    }

    private static double[][] layerNorm2d(double[][] x, double[] gain, double[] bias, double eps) {
        double[][] out = new double[x.length][x[0].length];
        for (int i = 0; i < x.length; i++) {
            double mean = 0.0;
            for (double v : x[i]) {
                mean += v;
            }
            mean /= x[i].length;
            double var = 0.0;
            for (double v : x[i]) {
                double d = v - mean;
                var += d * d;
            }
            double invStd = 1.0 / Math.sqrt(var / x[i].length + eps);
            for (int j = 0; j < x[i].length; j++) {
                out[i][j] = (x[i][j] - mean) * invStd * gain[j] + bias[j];
            }
        }
        return out;
    }

    private static double[][] rmsNormWeightless2d(double[][] x, double eps) {
        double[][] out = new double[x.length][x[0].length];
        for (int i = 0; i < x.length; i++) {
            double sq = 0.0;
            for (double v : x[i]) {
                sq += v * v;
            }
            double inv = 1.0 / Math.sqrt(sq / x[i].length + eps);
            for (int j = 0; j < x[i].length; j++) {
                out[i][j] = x[i][j] * inv;
            }
        }
        return out;
    }

    private static double[][] linear2d(double[][] x, double[][] w, double[] bias) {
        int m = x.length;
        int n = w.length;
        int k = w[0].length;
        double[][] out = new double[m][n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double acc = bias != null ? bias[j] : 0.0;
                for (int c = 0; c < k; c++) {
                    acc += x[i][c] * w[j][c];
                }
                out[i][j] = acc;
            }
        }
        return out;
    }

    private static double[][] gatherRows(double[][] x, long[] idx) {
        double[][] out = new double[idx.length][x[0].length];
        for (int i = 0; i < idx.length; i++) {
            System.arraycopy(x[(int) idx[i]], 0, out[i], 0, x[0].length);
        }
        return out;
    }

    private static double[][] add2d(double[][] a, double[][] b) {
        double[][] out = new double[a.length][a[0].length];
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < a[0].length; j++) {
                out[i][j] = a[i][j] + b[i][j];
            }
        }
        return out;
    }

    private static double[][][] reshapeHeads(double[][] x, int heads, int headDim) {
        double[][][] out = new double[x.length][heads][headDim];
        for (int t = 0; t < x.length; t++) {
            for (int h = 0; h < heads; h++) {
                System.arraycopy(x[t], h * headDim, out[t][h], 0, headDim);
            }
        }
        return out;
    }

    private static void applySplitHalfRopeInPlace(double[][][] x, double[][] cosHalf, double[][] sinHalf) {
        int half = cosHalf[0].length;
        for (int t = 0; t < x.length; t++) {
            for (int h = 0; h < x[t].length; h++) {
                for (int d = 0; d < half; d++) {
                    double x0 = x[t][h][d];
                    double x1 = x[t][h][d + half];
                    double c = cosHalf[t][d];
                    double s = sinHalf[t][d];
                    x[t][h][d] = x0 * c - x1 * s;
                    x[t][h][d + half] = x1 * c + x0 * s;
                }
            }
        }
    }

    // =========================================================================
    // Fixture & Weight Builders
    // =========================================================================

    private static Map<String, Object> createVisionRootConfig(int numLayers, boolean useIj) {
        Map<String, Object> visionCfg = new LinkedHashMap<>();
        visionCfg.put("model_type", "muse_glimmer_vision");
        visionCfg.put("hidden_size", HIDDEN);
        visionCfg.put("intermediate_size", INTERMEDIATE);
        visionCfg.put("num_hidden_layers", numLayers);
        visionCfg.put("num_attention_heads", HEADS);
        visionCfg.put("patch_size", PATCH_SIZE);
        visionCfg.put("patch_temporal", PATCH_TEMPORAL);
        visionCfg.put("merge_size", MERGE_SIZE);
        visionCfg.put("pos_emb_height", POS_H);
        visionCfg.put("pos_emb_width", POS_W);
        visionCfg.put("layer_norm_eps", LN_EPS);
        visionCfg.put("rope_theta", ROPE_THETA);
        visionCfg.put("use_ij_pos_encoding", useIj);
        visionCfg.put("hidden_act", "gelu");

        Map<String, Object> textCfg = new LinkedHashMap<>();
        textCfg.put("hidden_size", LLM_HIDDEN);
        textCfg.put("rms_norm_eps", LN_EPS);

        Map<String, Object> root = new LinkedHashMap<>();
        root.put("model_type", "muse_glimmer");
        root.put("architectures", List.of("MuseGlimmerForConditionalGeneration"));
        root.put("out_hidden_size", OUT_HIDDEN);
        root.put("projector_hidden_size", PROJ_HIDDEN);
        root.put("projector_hidden_act", "gelu");
        root.put("image_token_id", MuseGlimmerVisionEncoder.DEFAULT_IMAGE_TOKEN_ID);
        root.put("video_token_id", MuseGlimmerVisionEncoder.DEFAULT_VIDEO_TOKEN_ID);
        root.put("vision_config", visionCfg);
        root.put("text_config", textCfg);
        return root;
    }

    private static Map<String, INDArray> createVisionHfWeights(Random rng, int numLayers) {
        int patchInputDim = PATCH_TEMPORAL * 3 * PATCH_SIZE * PATCH_SIZE;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("model.vision_tower.patch_embedder.patch_embedding.weight", rand2d(rng, HIDDEN, patchInputDim, 0.15f));
        w.put("model.vision_tower.patch_embedder.position_embedding_table.weight",
                rand2d(rng, POS_H * POS_W, HIDDEN, 0.2f));
        w.put("model.vision_tower.ln_pre.weight", rand1dAround(rng, HIDDEN, 1.0f, 0.1f));
        w.put("model.vision_tower.ln_pre.bias", rand1dAround(rng, HIDDEN, 0.0f, 0.05f));
        w.put("model.vision_tower.ln_post.weight", rand1dAround(rng, HIDDEN, 1.0f, 0.1f));
        w.put("model.vision_tower.ln_post.bias", rand1dAround(rng, HIDDEN, 0.0f, 0.05f));

        for (int l = 0; l < numLayers; l++) {
            String p = "model.vision_tower.layers." + l + ".";
            w.put(p + "norm1.weight", rand1dAround(rng, HIDDEN, 1.0f, 0.1f));
            w.put(p + "norm1.bias", rand1dAround(rng, HIDDEN, 0.0f, 0.05f));
            w.put(p + "norm2.weight", rand1dAround(rng, HIDDEN, 1.0f, 0.1f));
            w.put(p + "norm2.bias", rand1dAround(rng, HIDDEN, 0.0f, 0.05f));
            w.put(p + "self_attn.q_proj.weight", rand2d(rng, HIDDEN, HIDDEN, 0.15f));
            w.put(p + "self_attn.q_proj.bias", rand1dAround(rng, HIDDEN, 0.0f, 0.05f));
            w.put(p + "self_attn.k_proj.weight", rand2d(rng, HIDDEN, HIDDEN, 0.15f));
            w.put(p + "self_attn.k_proj.bias", rand1dAround(rng, HIDDEN, 0.0f, 0.05f));
            w.put(p + "self_attn.v_proj.weight", rand2d(rng, HIDDEN, HIDDEN, 0.15f));
            w.put(p + "self_attn.v_proj.bias", rand1dAround(rng, HIDDEN, 0.0f, 0.05f));
            w.put(p + "self_attn.proj.weight", rand2d(rng, HIDDEN, HIDDEN, 0.15f));
            w.put(p + "self_attn.proj.bias", rand1dAround(rng, HIDDEN, 0.0f, 0.05f));
            w.put(p + "mlp.fc1.weight", rand2d(rng, INTERMEDIATE, HIDDEN, 0.15f));
            w.put(p + "mlp.fc1.bias", rand1dAround(rng, INTERMEDIATE, 0.0f, 0.05f));
            w.put(p + "mlp.fc2.weight", rand2d(rng, HIDDEN, INTERMEDIATE, 0.15f));
            w.put(p + "mlp.fc2.bias", rand1dAround(rng, HIDDEN, 0.0f, 0.05f));
        }

        w.put("model.vision_adapter.fc1.weight", rand2d(rng, PROJ_HIDDEN, OUT_HIDDEN, 0.12f));
        w.put("model.vision_adapter.fc2.weight", rand2d(rng, PROJ_HIDDEN, PROJ_HIDDEN, 0.12f));
        w.put("model.vision_projection.weight", rand2d(rng, LLM_HIDDEN, PROJ_HIDDEN, 0.12f));
        return w;
    }

    private static Map<String, Object> createCombinedMultimodalConfig() {
        Map<String, Object> root = createVisionRootConfig(LAYERS, true);
        Map<String, Object> textCfg = new LinkedHashMap<>();
        textCfg.put("model_type", "muse_glimmer_text");
        textCfg.put("vocab_size", 64);
        textCfg.put("hidden_size", LLM_HIDDEN);
        textCfg.put("intermediate_size", 64);
        textCfg.put("num_hidden_layers", 2);
        textCfg.put("num_attention_heads", 2);
        textCfg.put("num_key_value_heads", 2);
        textCfg.put("head_dim", 16);
        textCfg.put("max_position_embeddings", 64);
        textCfg.put("rms_norm_eps", LN_EPS);
        textCfg.put("post_norm_eps", 1e-8);
        textCfg.put("qk_scale_factor", 3.87);
        textCfg.put("output_multiplier", 0.25);
        textCfg.put("final_logit_softcapping", 20.0);
        textCfg.put("sliding_window", 8);
        textCfg.put("layer_types", List.of("sliding_attention", "full_attention"));
        textCfg.put("layer_rope_theta", List.of(500_000.0, 0.0));
        root.put("text_config", textCfg);
        return root;
    }

    private static Map<String, INDArray> createCombinedMultimodalHfWeights(Random rng) {
        Map<String, INDArray> w = createVisionHfWeights(rng, LAYERS);
        int vocab = 64;
        int hidden = LLM_HIDDEN;
        int inter = 64;
        w.put("model.language_model.embed_tokens.weight", rand2d(rng, vocab, hidden, 0.2f));
        w.put("model.language_model.norm.weight", rand1dAround(rng, hidden, 1.0f, 0.05f));
        w.put("lm_head.weight", rand2d(rng, vocab, hidden, 0.15f));
        for (int l = 0; l < 2; l++) {
            String p = "model.language_model.layers." + l + ".";
            w.put(p + "input_layernorm.weight", rand1dAround(rng, hidden, 0.0f, 0.05f));
            w.put(p + "post_attention_layernorm.weight", rand1dAround(rng, hidden, 0.0f, 0.05f));
            w.put(p + "pre_feedforward_layernorm.weight", rand1dAround(rng, hidden, 0.0f, 0.05f));
            w.put(p + "post_feedforward_layernorm.weight", rand1dAround(rng, hidden, 0.0f, 0.05f));
            w.put(p + "self_attn.q_proj.weight", rand2d(rng, hidden, hidden, 0.15f));
            w.put(p + "self_attn.k_proj.weight", rand2d(rng, hidden, hidden, 0.15f));
            w.put(p + "self_attn.v_proj.weight", rand2d(rng, hidden, hidden, 0.15f));
            w.put(p + "self_attn.gate_proj.weight", rand2d(rng, hidden, hidden, 0.15f));
            w.put(p + "self_attn.o_proj.weight", rand2d(rng, hidden, hidden, 0.15f));
            w.put(p + "mlp.gate_proj.weight", rand2d(rng, inter, hidden, 0.15f));
            w.put(p + "mlp.up_proj.weight", rand2d(rng, inter, hidden, 0.15f));
            w.put(p + "mlp.down_proj.weight", rand2d(rng, hidden, inter, 0.15f));
        }
        return w;
    }

    /**
     * Converts HF vision weights to GGUF mmproj layout matching {@code conversion/muse_glimmer.py}:
     * splits {@code patch_embedding.weight} into 4-D {@code v.patch_embd.weight} & {@code v.patch_embd.weight.1}
     * and applies {@code _unpermute_for_rope} to {@code q_proj} and {@code k_proj} weights & biases.
     */
    private static Map<String, INDArray> convertHfVisionToGgufMmprojWeights(Map<String, INDArray> hf, int numLayers) {
        Map<String, INDArray> g = new LinkedHashMap<>();
        INDArray patchW = hf.get("model.vision_tower.patch_embedder.patch_embedding.weight");
        long slabCols = 3L * PATCH_SIZE * PATCH_SIZE;
        INDArray patch5d = patchW.reshape('c', HIDDEN, PATCH_TEMPORAL, 3, PATCH_SIZE, PATCH_SIZE);
        INDArray slab0 = patch5d.slice(0, 1).dup('c'); // [HIDDEN, 3, ps, ps]
        INDArray slab1 = patch5d.slice(1, 1).dup('c'); // [HIDDEN, 3, ps, ps]
        assertEquals(slabCols, slab0.size(1) * slab0.size(2) * slab0.size(3));
        g.put("v.patch_embd.weight", slab0);
        g.put("v.patch_embd.weight.1", slab1);
        g.put("v.position_embd.weight", hf.get("model.vision_tower.patch_embedder.position_embedding_table.weight").dup('c'));
        g.put("v.pre_ln.weight", hf.get("model.vision_tower.ln_pre.weight").dup('c'));
        g.put("v.pre_ln.bias", hf.get("model.vision_tower.ln_pre.bias").dup('c'));
        g.put("v.post_ln.weight", hf.get("model.vision_tower.ln_post.weight").dup('c'));
        g.put("v.post_ln.bias", hf.get("model.vision_tower.ln_post.bias").dup('c'));

        for (int l = 0; l < numLayers; l++) {
            String p = "model.vision_tower.layers." + l + ".";
            String b = "v.blk." + l + ".";
            g.put(b + "ln1.weight", hf.get(p + "norm1.weight").dup('c'));
            g.put(b + "ln1.bias", hf.get(p + "norm1.bias").dup('c'));
            g.put(b + "ln2.weight", hf.get(p + "norm2.weight").dup('c'));
            g.put(b + "ln2.bias", hf.get(p + "norm2.bias").dup('c'));

            g.put(b + "attn_q.weight", unpermuteForRope2d(hf.get(p + "self_attn.q_proj.weight"), HEADS, HEAD_DIM));
            g.put(b + "attn_q.bias", unpermuteForRope1d(hf.get(p + "self_attn.q_proj.bias"), HEADS, HEAD_DIM));
            g.put(b + "attn_k.weight", unpermuteForRope2d(hf.get(p + "self_attn.k_proj.weight"), HEADS, HEAD_DIM));
            g.put(b + "attn_k.bias", unpermuteForRope1d(hf.get(p + "self_attn.k_proj.bias"), HEADS, HEAD_DIM));
            g.put(b + "attn_v.weight", hf.get(p + "self_attn.v_proj.weight").dup('c'));
            g.put(b + "attn_v.bias", hf.get(p + "self_attn.v_proj.bias").dup('c'));
            g.put(b + "attn_out.weight", hf.get(p + "self_attn.proj.weight").dup('c'));
            g.put(b + "attn_out.bias", hf.get(p + "self_attn.proj.bias").dup('c'));
            g.put(b + "ffn_up.weight", hf.get(p + "mlp.fc1.weight").dup('c'));
            g.put(b + "ffn_up.bias", hf.get(p + "mlp.fc1.bias").dup('c'));
            g.put(b + "ffn_down.weight", hf.get(p + "mlp.fc2.weight").dup('c'));
            g.put(b + "ffn_down.bias", hf.get(p + "mlp.fc2.bias").dup('c'));
        }

        g.put("mm.0.weight", hf.get("model.vision_adapter.fc1.weight").dup('c'));
        g.put("mm.1.weight", hf.get("model.vision_adapter.fc2.weight").dup('c'));
        g.put("mm.2.weight", hf.get("model.vision_projection.weight").dup('c'));
        return g;
    }

    /** Matches {@code conversion/muse_glimmer.py:_unpermute_for_rope} on [heads*headDim, inDim]. */
    private static INDArray unpermuteForRope2d(INDArray w, int heads, int headDim) {
        int inDim = (int) w.size(1);
        int half = headDim / 2;
        float[] src = w.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] dst = new float[src.length];
        for (int h = 0; h < heads; h++) {
            for (int p = 0; p < half; p++) {
                int srcEvenRow = h * headDim + p;
                int srcOddRow = h * headDim + half + p;
                int dstEvenRow = h * headDim + 2 * p;
                int dstOddRow = h * headDim + 2 * p + 1;
                System.arraycopy(src, srcEvenRow * inDim, dst, dstEvenRow * inDim, inDim);
                System.arraycopy(src, srcOddRow * inDim, dst, dstOddRow * inDim, inDim);
            }
        }
        return Nd4j.create(dst, w.shape(), 'c');
    }

    /** Matches {@code conversion/muse_glimmer.py:_unpermute_for_rope} on [heads*headDim]. */
    private static INDArray unpermuteForRope1d(INDArray b, int heads, int headDim) {
        int half = headDim / 2;
        float[] src = b.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] dst = new float[src.length];
        for (int h = 0; h < heads; h++) {
            for (int p = 0; p < half; p++) {
                dst[h * headDim + 2 * p] = src[h * headDim + p];
                dst[h * headDim + 2 * p + 1] = src[h * headDim + half + p];
            }
        }
        return Nd4j.create(dst, b.shape(), 'c');
    }

    private static void replaceWithPerTensorFp8(Map<String, INDArray> target, Map<String, INDArray> ref,
                                                String base, float scaleInv) {
        INDArray w = target.remove(base + ".weight");
        INDArray wFp8 = w.div(scaleInv).castTo(DataType.FLOAT8);
        INDArray scaleArr = Nd4j.scalar(DataType.FLOAT, scaleInv);
        target.put(base + ".weight", wFp8);
        target.put(base + ".weight_scale_inv", scaleArr);
        ref.put(base + ".weight", wFp8.castTo(DataType.FLOAT).mul(scaleInv));
    }

    private static void replaceWithBlockFp8(Map<String, INDArray> target, Map<String, INDArray> ref,
                                            String base, int bN, int bK, Random rng) {
        INDArray w = target.remove(base + ".weight");
        int n = (int) w.size(0);
        int k = (int) w.size(1);
        int sN = (n + bN - 1) / bN;
        int sK = (k + bK - 1) / bK;
        float[] scales = new float[sN * sK];
        for (int i = 0; i < scales.length; i++) {
            scales[i] = 0.1f + rng.nextFloat() * 0.4f;
        }
        INDArray scaleInv = Nd4j.create(scales, new long[]{sN, sK}, 'c');
        float[] wVals = w.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] scaled = new float[n * k];
        for (int r = 0; r < n; r++) {
            for (int c = 0; c < k; c++) {
                scaled[r * k + c] = wVals[r * k + c] / scales[(r / bN) * sK + (c / bK)];
            }
        }
        INDArray wFp8 = Nd4j.create(scaled, new long[]{n, k}, 'c').castTo(DataType.FLOAT8);
        float[] fp8AsFloat = wFp8.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] deq = new float[n * k];
        for (int r = 0; r < n; r++) {
            for (int c = 0; c < k; c++) {
                deq[r * k + c] = fp8AsFloat[r * k + c] * scales[(r / bN) * sK + (c / bK)];
            }
        }
        target.put(base + ".weight", wFp8);
        target.put(base + ".weight_scale_inv", scaleInv);
        ref.put(base + ".weight", Nd4j.create(deq, new long[]{n, k}, 'c'));
    }

    private static void replaceWithNvfp4(Map<String, INDArray> target, Map<String, INDArray> ref,
                                         String base, Random rng) {
        INDArray orig = target.remove(base + ".weight");
        int rows = (int) orig.size(0);
        int cols = (int) orig.size(1);
        int blocksPerRow = cols / 16;
        byte[] packed = new byte[rows * (cols / 2)];
        byte[] blockScales = new byte[rows * blocksPerRow];
        float globalScale = 0.25f;
        float[] deq = new float[rows * cols];

        for (int r = 0; r < rows; r++) {
            for (int b = 0; b < blocksPerRow; b++) {
                int code = 0x30 + rng.nextInt(16); // positive finite E4M3 codes
                blockScales[r * blocksPerRow + b] = (byte) code;
                float scale = E4M3_MAGNITUDE[code & 0x7F] * globalScale;
                for (int j = 0; j < 8; j++) {
                    int lo = rng.nextInt(16);
                    int hi = rng.nextInt(16);
                    packed[r * (cols / 2) + b * 8 + j] = (byte) ((hi << 4) | lo);
                    deq[r * cols + b * 16 + 2 * j] = E2M1_LUT[lo] * scale;
                    deq[r * cols + b * 16 + 2 * j + 1] = E2M1_LUT[hi] * scale;
                }
            }
        }

        INDArray packedArr = Nd4j.createUninitialized(DataType.UBYTE, new long[]{rows, cols / 2}, 'c');
        writeRawBytes(packedArr, packed);
        INDArray scaleArr = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{rows, blocksPerRow}, 'c');
        writeRawBytes(scaleArr, blockScales);

        target.put(base + ".weight", packedArr);
        target.put(base + ".weight_scale", scaleArr);
        target.put(base + ".weight_scale_2", Nd4j.scalar(DataType.FLOAT, globalScale));
        ref.put(base + ".weight", Nd4j.create(deq, new long[]{rows, cols}, 'c'));
    }

    private static void replaceWithInt4Affine(Map<String, INDArray> target, Map<String, INDArray> ref,
                                              String base, int groupSize, Random rng) {
        INDArray orig = target.remove(base + ".weight");
        int rows = (int) orig.size(0);
        int cols = (int) orig.size(1);
        int numGroups = cols / groupSize;
        byte[] packed = new byte[rows * (cols / 2)];
        float[] scales = new float[rows * numGroups];
        float[] mins = new float[rows * numGroups];
        float[] deq = new float[rows * cols];

        for (int r = 0; r < rows; r++) {
            for (int g = 0; g < numGroups; g++) {
                float sc = 0.02f + rng.nextFloat() * 0.03f;
                float mn = -0.25f + rng.nextFloat() * 0.1f;
                scales[r * numGroups + g] = sc;
                mins[r * numGroups + g] = mn;
                for (int j = 0; j < groupSize / 2; j++) {
                    int lo = rng.nextInt(16);
                    int hi = rng.nextInt(16);
                    packed[r * (cols / 2) + (g * groupSize) / 2 + j] = (byte) ((hi << 4) | lo);
                    deq[r * cols + g * groupSize + 2 * j] = lo * sc + mn;
                    deq[r * cols + g * groupSize + 2 * j + 1] = hi * sc + mn;
                }
            }
        }
        INDArray packedArr = Nd4j.createUninitialized(DataType.UBYTE, new long[]{rows, cols / 2}, 'c');
        writeRawBytes(packedArr, packed);
        target.put(base + ".weight_packed", packedArr);
        target.put(base + ".weight_scale", Nd4j.create(scales, new long[]{rows, numGroups}, 'c'));
        target.put(base + ".weight_min", Nd4j.create(mins, new long[]{rows, numGroups}, 'c'));
        ref.put(base + ".weight", Nd4j.create(deq, new long[]{rows, cols}, 'c'));
    }

    private static void replaceWithInt8Symmetric(Map<String, INDArray> target, Map<String, INDArray> ref,
                                                 String base, int groupSize, Random rng) {
        INDArray orig = target.remove(base + ".weight");
        int rows = (int) orig.size(0);
        int cols = (int) orig.size(1);
        int numGroups = cols / groupSize;
        byte[] q = new byte[rows * cols];
        float[] scales = new float[rows * numGroups];
        float[] deq = new float[rows * cols];

        for (int r = 0; r < rows; r++) {
            for (int g = 0; g < numGroups; g++) {
                float sc = 0.004f + rng.nextFloat() * 0.005f;
                scales[r * numGroups + g] = sc;
                for (int j = 0; j < groupSize; j++) {
                    byte v = (byte) (rng.nextInt(255) - 127);
                    q[r * cols + g * groupSize + j] = v;
                    deq[r * cols + g * groupSize + j] = v * sc;
                }
            }
        }
        INDArray qArr = Nd4j.createUninitialized(DataType.INT8, new long[]{rows, cols}, 'c');
        writeRawBytes(qArr, q);
        target.put(base + ".weight", qArr);
        target.put(base + ".weight_scale", Nd4j.create(scales, new long[]{rows, numGroups}, 'c'));
        ref.put(base + ".weight", Nd4j.create(deq, new long[]{rows, cols}, 'c'));
    }

    private static INDArray runDecoderPrefill(SameDiff decoder, String inputKey, INDArray primaryInput,
                                              int seqLen, int numLayers, int kvHeads, int headDim) {
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put(inputKey, primaryInput);
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) seqLen));
        feed.put("_causal_mask", buildCausalMask(seqLen));
        for (int l = 0; l < numLayers; l++) {
            feed.put("past_key_values." + l + ".key", Nd4j.zeros(DataType.FLOAT, 1, seqLen, kvHeads, headDim));
            feed.put("past_key_values." + l + ".value", Nd4j.zeros(DataType.FLOAT, 1, seqLen, kvHeads, headDim));
        }
        return decoder.output(feed, "logits").get("logits");
    }

    private static INDArray buildCausalMask(int seqLen) {
        float[] data = new float[seqLen * seqLen];
        for (int q = 0; q < seqLen; q++) {
            for (int k = 0; k < seqLen; k++) {
                data[q * seqLen + k] = k > q ? -1e9f : 0.0f;
            }
        }
        return Nd4j.create(data, new long[]{1, 1, seqLen, seqLen}, 'c');
    }

    private static void writeShardedSafeTensorsDir(Path dir, Map<String, Object> config,
                                                   Map<String, INDArray> weights) throws IOException {
        Gson gson = new Gson();
        Files.writeString(dir.resolve("config.json"), gson.toJson(config), StandardCharsets.UTF_8);

        Map<String, INDArray> shard1 = new LinkedHashMap<>();
        Map<String, INDArray> shard2 = new LinkedHashMap<>();
        Map<String, String> weightMap = new LinkedHashMap<>();
        int idx = 0;
        int half = weights.size() / 2;
        for (Map.Entry<String, INDArray> e : weights.entrySet()) {
            if (idx++ < half) {
                shard1.put(e.getKey(), e.getValue());
                weightMap.put(e.getKey(), "model-00001-of-00002.safetensors");
            } else {
                shard2.put(e.getKey(), e.getValue());
                weightMap.put(e.getKey(), "model-00002-of-00002.safetensors");
            }
        }
        writeSafeTensorsFile(dir.resolve("model-00001-of-00002.safetensors").toFile(), shard1);
        writeSafeTensorsFile(dir.resolve("model-00002-of-00002.safetensors").toFile(), shard2);

        Map<String, Object> indexJson = new LinkedHashMap<>();
        indexJson.put("metadata", Map.of("total_size", 0));
        indexJson.put("weight_map", weightMap);
        Files.writeString(dir.resolve("model.safetensors.index.json"), gson.toJson(indexJson), StandardCharsets.UTF_8);
    }

    private static void writeSafeTensorsFile(File file, Map<String, INDArray> tensors) throws IOException {
        Map<String, Object> header = new LinkedHashMap<>();
        List<byte[]> payloads = new ArrayList<>(tensors.size());
        long offset = 0;
        for (Map.Entry<String, INDArray> entry : tensors.entrySet()) {
            INDArray arr = entry.getValue().castTo(DataType.FLOAT).dup('c');
            byte[] raw = readRawBytes(arr);
            Map<String, Object> meta = new LinkedHashMap<>();
            meta.put("dtype", "F32");
            List<Long> shapeList = new ArrayList<>();
            for (long s : arr.shape()) {
                shapeList.add(s);
            }
            meta.put("shape", shapeList);
            meta.put("data_offsets", List.of(offset, offset + raw.length));
            header.put(entry.getKey(), meta);
            payloads.add(raw);
            offset += raw.length;
        }
        byte[] headerBytes = new Gson().toJson(header).getBytes(StandardCharsets.UTF_8);
        ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(headerBytes.length);
        try (FileOutputStream fos = new FileOutputStream(file)) {
            fos.write(lenBuf.array());
            fos.write(headerBytes);
            for (byte[] p : payloads) {
                fos.write(p);
            }
        }
    }

    private static byte[] readRawBytes(INDArray contiguous) {
        Nd4j.getAffinityManager().ensureLocation(contiguous, AffinityManager.Location.HOST);
        ByteBuffer buf = contiguous.data().asNio().duplicate();
        buf.rewind();
        byte[] bytes = new byte[buf.remaining()];
        buf.get(bytes);
        return bytes;
    }

    private static void writeRawBytes(INDArray target, byte[] bytes) {
        Nd4j.getAffinityManager().ensureLocation(target, AffinityManager.Location.HOST);
        ByteBuffer buf = target.data().asNio().duplicate();
        buf.rewind();
        buf.put(bytes);
        Nd4j.getAffinityManager().tagLocation(target, AffinityManager.Location.HOST);
    }

    private static INDArray rand2d(Random rng, int rows, int cols, float scale) {
        return Nd4j.create(randomFloats(rng, rows * cols, scale), new long[]{rows, cols}, 'c');
    }

    private static INDArray rand1dAround(Random rng, int len, float center, float scale) {
        float[] data = new float[len];
        for (int i = 0; i < len; i++) {
            data[i] = center + (float) (rng.nextGaussian() * scale);
        }
        return Nd4j.create(data, new long[]{len}, 'c');
    }

    private static float[] randomFloats(Random rng, int n, float scale) {
        float[] data = new float[n];
        for (int i = 0; i < n; i++) {
            data[i] = (float) (rng.nextGaussian() * scale);
        }
        return data;
    }

    private static double[][] toDouble2d(INDArray arr) {
        INDArray f = arr.castTo(DataType.FLOAT).dup('c');
        int r = (int) f.size(0);
        int c = (int) f.size(1);
        float[] flat = f.data().asFloat();
        double[][] out = new double[r][c];
        for (int i = 0; i < r; i++) {
            for (int j = 0; j < c; j++) {
                out[i][j] = flat[i * c + j];
            }
        }
        return out;
    }

    private static double[] toDouble1d(INDArray arr) {
        INDArray f = arr.castTo(DataType.FLOAT).dup('c');
        float[] flat = f.data().asFloat();
        double[] out = new double[flat.length];
        for (int i = 0; i < flat.length; i++) {
            out[i] = flat[i];
        }
        return out;
    }

    private static long[] toLong1d(INDArray arr) {
        int n = (int) arr.length();
        long[] out = new long[n];
        for (int i = 0; i < n; i++) {
            out[i] = arr.getLong(i);
        }
        return out;
    }

    private static double maxAbsDiff(INDArray actual3d, double[][] expected2d) {
        INDArray f = actual3d.castTo(DataType.FLOAT).dup('c');
        double max = 0.0;
        for (int i = 0; i < expected2d.length; i++) {
            for (int j = 0; j < expected2d[i].length; j++) {
                double d = Math.abs(f.getFloat(0, i, j) - expected2d[i][j]);
                if (d > max) {
                    max = d;
                }
            }
        }
        return max;
    }

    private static double maxAbsDiff(INDArray a, INDArray b) {
        float[] fa = a.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] fb = b.castTo(DataType.FLOAT).dup('c').data().asFloat();
        assertEquals(fa.length, fb.length);
        double max = 0.0;
        for (int i = 0; i < fa.length; i++) {
            double d = Math.abs(fa[i] - fb[i]);
            if (d > max) {
                max = d;
            }
        }
        return max;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> castMap(Object o) {
        return (Map<String, Object>) o;
    }
}
