/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.safetensors;

import org.eclipse.deeplearning4j.safetensors.architecture.MiniCpmO55SafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.Qwen35SafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.eclipse.deeplearning4j.vlm.model.encoder.MiniCpmO55VisionEncoder;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.ArchitectureRegistry;
import org.nd4j.ggml.architecture.MiniCpmO55AudioArchitecture;
import org.nd4j.ggml.architecture.MiniCpmO55VisionArchitecture;
import org.nd4j.ggml.architecture.ModelArchitecture;
import org.nd4j.ggml.architecture.WhisperArchitecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.awt.image.BufferedImage;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Contract & numerical parity tests for {@code openbmb/MiniCPM-o-5_5}:
 * <ul>
 *   <li>{@link SafeTensorsArchitectureRegistry} resolution for {@code model_type = "minicpmo"} / {@code ["MiniCPMO"]}</li>
 *   <li>{@code llm.model.*} / {@code llm.lm_head.weight} text trunk delegation to {@link Qwen35SafeTensorsBuilder}</li>
 *   <li>{@code mrope_mode = "canvas"} 3-D position ID computation</li>
 *   <li>{@link MiniCpmO55VisionArchitecture} ({@code minicpmv4_7_vision} + 16x hierarchical merger) GGUF vs SafeTensors parity</li>
 *   <li>{@link MiniCpmO55AudioArchitecture} ({@code MiniCPMWhisperEncoder} + ReLU MLP + {@code AvgPool1d}) GGUF vs SafeTensors parity</li>
 * </ul>
 */
public class MiniCpmO55ArchitectureTest {

    @Test
    public void testRegistryAndConfigResolution() {
        Map<String, Object> config = buildRealLikeMiniCpmO55Config();

        SafeTensorsArchitecture arch = SafeTensorsArchitectureRegistry.detect(config);
        assertNotNull(arch, "SafeTensorsArchitectureRegistry should resolve model_type=minicpmo");
        assertInstanceOf(MiniCpmO55SafeTensorsBuilder.class, arch);
        assertTrue(MiniCpmO55SafeTensorsBuilder.usesCanvasMRoPE(config));

        assertTrue(arch.shouldLoadTensor("llm.model.embed_tokens.weight", config));
        assertTrue(arch.shouldLoadTensor("llm.lm_head.weight", config));
        assertTrue(arch.shouldLoadTensor("llm.model.layers.0.linear_attn.in_proj_qkv.weight", config));
        assertFalse(arch.shouldLoadTensor("vpm.embeddings.patch_embedding.weight", config));
        assertFalse(arch.shouldLoadTensor("resampler.mlp.0.linear_1.weight", config));
        assertFalse(arch.shouldLoadTensor("apm.conv1.weight", config));
        assertFalse(arch.shouldLoadTensor("audio_projection_layer.linear1.weight", config));
        assertFalse(arch.shouldLoadTensor("tts.model.layers.0.self_attn.q_proj.weight", config));

        ArchitectureConfig parsed = Qwen35SafeTensorsBuilder.parseArchitectureConfig(config);
        assertEquals(40, parsed.getNumLayers());
        assertEquals(2048, parsed.getHiddenSize());
        assertEquals(16, parsed.getNumAttentionHeads());
        assertEquals(2, parsed.getNumKVHeads());
        assertEquals(256, parsed.getHeadDimension());
        assertEquals(256, parsed.getNumExperts());
        assertEquals(8, parsed.getNumExpertsPerToken());
        assertEquals(512, parsed.getExpertFeedForwardLength());
        assertEquals(512, parsed.getSharedIntermediateSize());
        assertEquals(262144, parsed.getContextLength());
        assertEquals(16, parsed.getSsmGroupCount());
    }

    @Test
    public void testCanvasMRoPEPositionIds() {
        // Sequence: 2 text tokens, then 4 image tokens (2x2 grid), then 2 text tokens
        long[] inputIds = new long[]{10, 11, 999, 999, 999, 999, 12, 13};
        int[][] imageBounds = new int[][]{{2, 6}};
        int[][] llmGridSizes = new int[][]{{2, 2}};

        INDArray pos3d = MiniCpmO55SafeTensorsBuilder.computeCanvasPositionIds(
                inputIds, imageBounds, llmGridSizes, 0L);
        assertArrayEquals(new long[]{3, 8}, pos3d.shape());

        // T: [0, 1, 2, 2, 2, 2, 4, 5]
        assertArrayEquals(new long[]{0, 1, 2, 2, 2, 2, 4, 5}, pos3d.getRow(0).toLongVector());
        // H: [0, 1, 2, 2, 3, 3, 4, 5]
        assertArrayEquals(new long[]{0, 1, 2, 2, 3, 3, 4, 5}, pos3d.getRow(1).toLongVector());
        // W: [0, 1, 2, 3, 2, 3, 4, 5]
        assertArrayEquals(new long[]{0, 1, 2, 3, 2, 3, 4, 5}, pos3d.getRow(2).toLongVector());
    }

    @Test
    public void testSafeTensorsTextTrunkTranslationAndBuild() {
        Random rng = new Random(42L);
        int hidden = 32;
        int heads = 2;
        int kvHeads = 2;
        int headDim = 16;
        int vocab = 64;
        int numExperts = 4;
        int topK = 2;
        int moeInter = 16;
        int sharedInter = 16;
        int gdnKeyHeads = 2;
        int gdnValHeads = 2;
        int gdnKeyDim = 8;
        int gdnValDim = 8;
        int convK = 4;

        Map<String, Object> cfg = new LinkedHashMap<>();
        cfg.put("architectures", List.of("MiniCPMO"));
        cfg.put("model_type", "minicpmo");
        cfg.put("text_model_type", "qwen3_5_moe_text");
        cfg.put("mrope_mode", "canvas");
        cfg.put("num_hidden_layers", 2);
        cfg.put("hidden_size", hidden);
        cfg.put("num_attention_heads", heads);
        cfg.put("num_key_value_heads", kvHeads);
        cfg.put("head_dim", headDim);
        cfg.put("vocab_size", vocab);
        cfg.put("max_position_embeddings", 128);
        cfg.put("rms_norm_eps", 1e-6);
        cfg.put("num_experts", numExperts);
        cfg.put("num_experts_per_tok", topK);
        cfg.put("moe_intermediate_size", moeInter);
        cfg.put("shared_expert_intermediate_size", sharedInter);
        cfg.put("layer_types", List.of("linear_attention", "full_attention"));
        cfg.put("linear_conv_kernel_dim", convK);
        cfg.put("linear_key_head_dim", gdnKeyDim);
        cfg.put("linear_num_key_heads", gdnKeyHeads);
        cfg.put("linear_value_head_dim", gdnValDim);
        cfg.put("linear_num_value_heads", gdnValHeads);
        cfg.put("partial_rotary_factor", 0.5);
        cfg.put("rope_parameters", Map.of("rope_theta", 10000.0, "partial_rotary_factor", 0.5));

        Map<String, INDArray> weights = new LinkedHashMap<>();
        weights.put("llm.model.embed_tokens.weight", rand(rng, vocab, hidden));
        weights.put("llm.lm_head.weight", rand(rng, vocab, hidden));
        weights.put("llm.model.norm.weight", Nd4j.zeros(DataType.FLOAT, hidden));

        // Layer 0: linear_attention (GDN) + MoE
        String l0 = "llm.model.layers.0.";
        int qkvDim = gdnKeyHeads * gdnKeyDim * 2 + gdnValHeads * gdnValDim;
        weights.put(l0 + "input_layernorm.weight", Nd4j.zeros(DataType.FLOAT, hidden));
        weights.put(l0 + "post_attention_layernorm.weight", Nd4j.zeros(DataType.FLOAT, hidden));
        weights.put(l0 + "linear_attn.in_proj_qkv.weight", rand(rng, qkvDim, hidden));
        weights.put(l0 + "linear_attn.in_proj_z.weight", rand(rng, gdnValHeads * gdnValDim, hidden));
        weights.put(l0 + "linear_attn.in_proj_a.weight", rand(rng, gdnValHeads, hidden));
        weights.put(l0 + "linear_attn.in_proj_b.weight", rand(rng, gdnValHeads, hidden));
        weights.put(l0 + "linear_attn.conv1d.weight", rand(rng, qkvDim, 1, convK));
        weights.put(l0 + "linear_attn.A_log", Nd4j.zeros(DataType.FLOAT, gdnValHeads));
        weights.put(l0 + "linear_attn.dt_bias", Nd4j.zeros(DataType.FLOAT, gdnValHeads));
        weights.put(l0 + "linear_attn.norm.weight", Nd4j.ones(DataType.FLOAT, gdnValDim));
        weights.put(l0 + "linear_attn.out_proj.weight", rand(rng, hidden, gdnValHeads * gdnValDim));
        populateMoeLayer(weights, rng, l0, hidden, numExperts, moeInter, sharedInter);

        // Layer 1: full_attention (gated Q) + MoE
        String l1 = "llm.model.layers.1.";
        weights.put(l1 + "input_layernorm.weight", Nd4j.zeros(DataType.FLOAT, hidden));
        weights.put(l1 + "post_attention_layernorm.weight", Nd4j.zeros(DataType.FLOAT, hidden));
        weights.put(l1 + "self_attn.q_proj.weight", rand(rng, heads * headDim * 2, hidden));
        weights.put(l1 + "self_attn.k_proj.weight", rand(rng, kvHeads * headDim, hidden));
        weights.put(l1 + "self_attn.v_proj.weight", rand(rng, kvHeads * headDim, hidden));
        weights.put(l1 + "self_attn.o_proj.weight", rand(rng, hidden, heads * headDim));
        weights.put(l1 + "self_attn.q_norm.weight", Nd4j.zeros(DataType.FLOAT, headDim));
        weights.put(l1 + "self_attn.k_norm.weight", Nd4j.zeros(DataType.FLOAT, headDim));
        populateMoeLayer(weights, rng, l1, hidden, numExperts, moeInter, sharedInter);

        MiniCpmO55SafeTensorsBuilder builder = new MiniCpmO55SafeTensorsBuilder();
        assertTrue(builder.canHandle(cfg));
        SameDiff sd = builder.buildGraph(weights, cfg);
        assertNotNull(sd);
        assertNotNull(sd.getVariable("lm_logits"), "MiniCPM-o 5.5 text trunk graph must expose lm_logits output");
    }

    @Test
    public void testVisionArchitectureGgufAndSafeTensorsParity() {
        Random rng = new Random(1337L);
        int patchSize = 2;
        int hidden = 16;
        int inter = 32;
        int heads = 4;
        int layers = 2;
        int insertLayerId = 1;
        int posEmbSize = 6; // 6*6=36 != hidden=16 so GGUF [hidden, numPos] transpose is unambiguous
        int llmHidden = 24;
        int patchDim = 3 * patchSize * patchSize;

        // Build HF SafeTensors weights
        Map<String, INDArray> hfWeights = new LinkedHashMap<>();
        INDArray patchW = rand(rng, hidden, 3, patchSize, patchSize);
        INDArray patchB = rand(rng, hidden);
        INDArray posW = rand(rng, posEmbSize * posEmbSize, hidden);
        INDArray postLnW = Nd4j.ones(DataType.FLOAT, hidden);
        INDArray postLnB = Nd4j.zeros(DataType.FLOAT, hidden);

        hfWeights.put("vpm.embeddings.patch_embedding.weight", patchW);
        hfWeights.put("vpm.embeddings.patch_embedding.bias", patchB);
        hfWeights.put("vpm.embeddings.position_embedding.weight", posW);
        hfWeights.put("vpm.post_layernorm.weight", postLnW);
        hfWeights.put("vpm.post_layernorm.bias", postLnB);

        // Mid-ViT 2x2 window-attention spatial merger
        hfWeights.put("vpm.vit_merger.layer_norm1.weight", Nd4j.ones(DataType.FLOAT, hidden));
        hfWeights.put("vpm.vit_merger.layer_norm1.bias", Nd4j.zeros(DataType.FLOAT, hidden));
        hfWeights.put("vpm.vit_merger.self_attn.q_proj.weight", rand(rng, hidden, hidden));
        hfWeights.put("vpm.vit_merger.self_attn.q_proj.bias", rand(rng, hidden));
        hfWeights.put("vpm.vit_merger.self_attn.k_proj.weight", rand(rng, hidden, hidden));
        hfWeights.put("vpm.vit_merger.self_attn.k_proj.bias", rand(rng, hidden));
        hfWeights.put("vpm.vit_merger.self_attn.v_proj.weight", rand(rng, hidden, hidden));
        hfWeights.put("vpm.vit_merger.self_attn.v_proj.bias", rand(rng, hidden));
        hfWeights.put("vpm.vit_merger.self_attn.out_proj.weight", rand(rng, hidden, hidden));
        hfWeights.put("vpm.vit_merger.self_attn.out_proj.bias", rand(rng, hidden));
        hfWeights.put("vpm.vit_merger.pre_norm.weight", Nd4j.ones(DataType.FLOAT, 4 * hidden));
        hfWeights.put("vpm.vit_merger.pre_norm.bias", Nd4j.zeros(DataType.FLOAT, 4 * hidden));
        hfWeights.put("vpm.vit_merger.linear_1.weight", rand(rng, 2 * hidden, 4 * hidden));
        hfWeights.put("vpm.vit_merger.linear_1.bias", rand(rng, 2 * hidden));
        hfWeights.put("vpm.vit_merger.linear_2.weight", rand(rng, hidden, 2 * hidden));
        hfWeights.put("vpm.vit_merger.linear_2.bias", rand(rng, hidden));

        for (int l = 0; l < layers; l++) {
            String p = "vpm.encoder.layers." + l + ".";
            hfWeights.put(p + "layer_norm1.weight", Nd4j.ones(DataType.FLOAT, hidden));
            hfWeights.put(p + "layer_norm1.bias", Nd4j.zeros(DataType.FLOAT, hidden));
            hfWeights.put(p + "layer_norm2.weight", Nd4j.ones(DataType.FLOAT, hidden));
            hfWeights.put(p + "layer_norm2.bias", Nd4j.zeros(DataType.FLOAT, hidden));
            hfWeights.put(p + "self_attn.q_proj.weight", rand(rng, hidden, hidden));
            hfWeights.put(p + "self_attn.q_proj.bias", rand(rng, hidden));
            hfWeights.put(p + "self_attn.k_proj.weight", rand(rng, hidden, hidden));
            hfWeights.put(p + "self_attn.k_proj.bias", rand(rng, hidden));
            hfWeights.put(p + "self_attn.v_proj.weight", rand(rng, hidden, hidden));
            hfWeights.put(p + "self_attn.v_proj.bias", rand(rng, hidden));
            hfWeights.put(p + "self_attn.out_proj.weight", rand(rng, hidden, hidden));
            hfWeights.put(p + "self_attn.out_proj.bias", rand(rng, hidden));
            hfWeights.put(p + "mlp.fc1.weight", rand(rng, inter, hidden));
            hfWeights.put(p + "mlp.fc1.bias", rand(rng, inter));
            hfWeights.put(p + "mlp.fc2.weight", rand(rng, hidden, inter));
            hfWeights.put(p + "mlp.fc2.bias", rand(rng, hidden));
        }

        // Final 2x2 merger / resampler projector (testing legacy mlp.0/mlp.2 weight renaming too)
        hfWeights.put("resampler.mlp.0.pre_norm.weight", Nd4j.ones(DataType.FLOAT, 4 * hidden));
        hfWeights.put("resampler.mlp.0.pre_norm.bias", Nd4j.zeros(DataType.FLOAT, 4 * hidden));
        hfWeights.put("resampler.mlp.0.mlp.0.weight", rand(rng, 4 * hidden, 4 * hidden));
        hfWeights.put("resampler.mlp.0.mlp.0.bias", rand(rng, 4 * hidden));
        hfWeights.put("resampler.mlp.0.mlp.2.weight", rand(rng, llmHidden, 4 * hidden));
        hfWeights.put("resampler.mlp.0.mlp.2.bias", rand(rng, llmHidden));

        Map<String, Object> config = Map.of(
                "insert_layer_id", insertLayerId,
                "vision_config", Map.of(
                        "num_hidden_layers", layers,
                        "hidden_size", hidden,
                        "intermediate_size", inter,
                        "num_attention_heads", heads,
                        "patch_size", patchSize,
                        "image_size", posEmbSize * patchSize,
                        "insert_layer_id", insertLayerId,
                        "layer_norm_eps", 1e-6
                )
        );

        MiniCpmO55SafeTensorsBuilder stBuilder = new MiniCpmO55SafeTensorsBuilder();
        SameDiff stGraph = stBuilder.buildVisionGraph(hfWeights, config, ConversionOptions.forInference());

        // Now construct GGUF metadata + GGUF-layout weights (with GGUF's transposed pos_embd and swapped ffn_down/ffn_up!)
        Map<String, Object> ggufRaw = new LinkedHashMap<>();
        ggufRaw.put(MiniCpmO55VisionArchitecture.RAW_KEY_PROJECTOR_TYPE, "minicpmo5");
        ggufRaw.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_LAYERS, layers);
        ggufRaw.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_HIDDEN, hidden);
        ggufRaw.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_INTERMEDIATE, inter);
        ggufRaw.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_HEADS, heads);
        ggufRaw.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_PATCH_SIZE, patchSize);
        ggufRaw.put(MiniCpmO55VisionArchitecture.RAW_KEY_VISION_WA_LAYER_INDEXES, List.of(insertLayerId));
        ggufRaw.put(MiniCpmO55VisionArchitecture.RAW_KEY_POS_EMB_SIZE, posEmbSize);
        GGMLMetadata ggufMeta = GGMLMetadata.builder().architecture("clip").rawMetadata(ggufRaw).build();

        ModelArchitecture detected = ArchitectureRegistry.detectArchitecture(ggufMeta);
        assertInstanceOf(MiniCpmO55VisionArchitecture.class, detected);

        Map<String, INDArray> ggufWeights = MiniCpmO55SafeTensorsBuilder.translateVisionWeights(hfWeights, layers);
        // Simulate GGUF quirks: [hidden, numPos] position embedding + swapped ffn_down/ffn_up
        ggufWeights.put("v.position_embd.weight", posW.transpose().dup('c'));
        for (int l = 0; l < layers; l++) {
            String p = "v.blk." + l + ".";
            INDArray upW = ggufWeights.get(p + "ffn_up.weight");
            INDArray upB = ggufWeights.get(p + "ffn_up.bias");
            INDArray downW = ggufWeights.get(p + "ffn_down.weight");
            INDArray downB = ggufWeights.get(p + "ffn_down.bias");
            ggufWeights.put(p + "ffn_down.weight", upW);
            ggufWeights.put(p + "ffn_down.bias", upB);
            ggufWeights.put(p + "ffn_up.weight", downW);
            ggufWeights.put(p + "ffn_up.bias", downB);
        }
        SameDiff ggufGraph = detected.buildGraph(ggufMeta, ggufWeights, ConversionOptions.forInference());

        // Execute both graphs via MiniCpmO55VisionEncoder on 8x4 patch grid -> 16x downsample -> 2 tokens
        MiniCpmO55VisionEncoder stEnc = new MiniCpmO55VisionEncoder(stGraph, patchSize, posEmbSize, 999);
        MiniCpmO55VisionEncoder ggufEnc = new MiniCpmO55VisionEncoder(ggufGraph, patchSize, posEmbSize, 999);

        INDArray patches = rand(rng, 8 * 4, patchDim);
        INDArray stOut = stEnc.encodePatches(patches, 8, 4);
        INDArray ggufOut = ggufEnc.encodePatches(patches, 8, 4);

        assertArrayEquals(new long[]{1, 2, llmHidden}, stOut.shape());
        assertArrayEquals(new long[]{1, 2, llmHidden}, ggufOut.shape());
        assertFalse(stOut.isNaN().any(), "SafeTensors vision output must not contain NaN");
        assertFalse(stOut.isInfinite().any(), "SafeTensors vision output must not contain Inf");

        double maxDiff = Transforms.abs(stOut.sub(ggufOut)).maxNumber().doubleValue();
        assertTrue(maxDiff < 1e-4, "SafeTensors vs GGUF MiniCPM-o 5.5 vision parity maxDiff=" + maxDiff);

        // Also test BufferedImage end-to-end encode path
        BufferedImage img = new BufferedImage(16, 8, BufferedImage.TYPE_INT_RGB);
        INDArray imgOut = stEnc.encode(img);
        assertArrayEquals(new long[]{1, 2, llmHidden}, imgOut.shape());
    }

    @Test
    public void testAudioArchitectureGgufAndSafeTensorsParity() {
        Random rng = new Random(2026L);
        int nMel = 8;
        int dModel = 16;
        int heads = 4;
        int ffnDim = 32;
        int layers = 2;
        int maxPos = 64;
        int llmHidden = 24;
        int poolStep = 5;

        // Standard Whisper GGUF without audio_pool_step still resolves to WhisperArchitecture
        GGMLMetadata plainWhisperMeta = GGMLMetadata.builder()
                .architecture("whisper")
                .rawMetadata(Map.of("encoder_layers", layers))
                .build();
        assertInstanceOf(WhisperArchitecture.class, ArchitectureRegistry.detectArchitecture(plainWhisperMeta));

        // MiniCPM-o audio GGUF (general.architecture="whisper" + audio_pool_step=5) resolves to MiniCpmO55AudioArchitecture
        Map<String, Object> audioRaw = new LinkedHashMap<>();
        audioRaw.put(MiniCpmO55AudioArchitecture.RAW_KEY_ENCODER_LAYERS, layers);
        audioRaw.put(MiniCpmO55AudioArchitecture.RAW_KEY_D_MODEL, dModel);
        audioRaw.put(MiniCpmO55AudioArchitecture.RAW_KEY_ENCODER_HEADS, heads);
        audioRaw.put(MiniCpmO55AudioArchitecture.RAW_KEY_ENCODER_FFN_DIM, ffnDim);
        audioRaw.put(MiniCpmO55AudioArchitecture.RAW_KEY_N_MEL, nMel);
        audioRaw.put(MiniCpmO55AudioArchitecture.RAW_KEY_AUDIO_POOL_STEP, poolStep);
        GGMLMetadata audioGgufMeta = GGMLMetadata.builder()
                .architecture("whisper")
                .rawMetadata(audioRaw)
                .build();
        ModelArchitecture detected = ArchitectureRegistry.detectArchitecture(audioGgufMeta);
        assertInstanceOf(MiniCpmO55AudioArchitecture.class, detected);

        // Build HF SafeTensors weights (PyTorch Conv1d shape [outCh, inCh, kW=3])
        Map<String, INDArray> hfWeights = new LinkedHashMap<>();
        INDArray conv1W = rand(rng, dModel, nMel, 3);
        INDArray conv1B = rand(rng, dModel);
        INDArray conv2W = rand(rng, dModel, dModel, 3);
        INDArray conv2B = rand(rng, dModel);
        INDArray posEmb = rand(rng, maxPos, dModel);

        hfWeights.put("apm.conv1.weight", conv1W);
        hfWeights.put("apm.conv1.bias", conv1B);
        hfWeights.put("apm.conv2.weight", conv2W);
        hfWeights.put("apm.conv2.bias", conv2B);
        hfWeights.put("apm.embed_positions.weight", posEmb);
        hfWeights.put("apm.layer_norm.weight", Nd4j.ones(DataType.FLOAT, dModel));
        hfWeights.put("apm.layer_norm.bias", Nd4j.zeros(DataType.FLOAT, dModel));

        for (int l = 0; l < layers; l++) {
            String p = "apm.layers." + l + ".";
            hfWeights.put(p + "self_attn_layer_norm.weight", Nd4j.ones(DataType.FLOAT, dModel));
            hfWeights.put(p + "self_attn_layer_norm.bias", Nd4j.zeros(DataType.FLOAT, dModel));
            hfWeights.put(p + "self_attn.q_proj.weight", rand(rng, dModel, dModel));
            hfWeights.put(p + "self_attn.q_proj.bias", rand(rng, dModel));
            hfWeights.put(p + "self_attn.k_proj.weight", rand(rng, dModel, dModel));
            hfWeights.put(p + "self_attn.v_proj.weight", rand(rng, dModel, dModel));
            hfWeights.put(p + "self_attn.v_proj.bias", rand(rng, dModel));
            hfWeights.put(p + "self_attn.out_proj.weight", rand(rng, dModel, dModel));
            hfWeights.put(p + "self_attn.out_proj.bias", rand(rng, dModel));
            hfWeights.put(p + "final_layer_norm.weight", Nd4j.ones(DataType.FLOAT, dModel));
            hfWeights.put(p + "final_layer_norm.bias", Nd4j.zeros(DataType.FLOAT, dModel));
            hfWeights.put(p + "fc1.weight", rand(rng, ffnDim, dModel));
            hfWeights.put(p + "fc1.bias", rand(rng, ffnDim));
            hfWeights.put(p + "fc2.weight", rand(rng, dModel, ffnDim));
            hfWeights.put(p + "fc2.bias", rand(rng, dModel));
        }
        hfWeights.put("audio_projection_layer.linear1.weight", rand(rng, llmHidden, dModel));
        hfWeights.put("audio_projection_layer.linear1.bias", rand(rng, llmHidden));
        hfWeights.put("audio_projection_layer.linear2.weight", rand(rng, llmHidden, llmHidden));
        hfWeights.put("audio_projection_layer.linear2.bias", rand(rng, llmHidden));

        Map<String, Object> config = Map.of(
                "audio_pool_step", poolStep,
                "audio_config", Map.of(
                        "encoder_layers", layers,
                        "d_model", dModel,
                        "encoder_attention_heads", heads,
                        "encoder_ffn_dim", ffnDim,
                        "num_mel_bins", nMel
                )
        );

        MiniCpmO55SafeTensorsBuilder stBuilder = new MiniCpmO55SafeTensorsBuilder();
        SameDiff stGraph = stBuilder.buildAudioGraph(hfWeights, config, ConversionOptions.forInference());

        // Translate to GGUF layout (conv weights [kW=3, inCh, outCh], transposed [dModel, maxPos] posEmb)
        Map<String, INDArray> ggufWeights = MiniCpmO55SafeTensorsBuilder.translateAudioWeights(hfWeights, layers);
        ggufWeights.put("encoder.conv1.weight", conv1W.permute(2, 1, 0).dup('c'));
        ggufWeights.put("encoder.conv2.weight", conv2W.permute(2, 1, 0).dup('c'));
        ggufWeights.put("encoder.positional_embedding", posEmb.transpose().dup('c'));
        SameDiff ggufGraph = detected.buildGraph(audioGgufMeta, ggufWeights, ConversionOptions.forInference());

        // Mel input: [1, nMel=8, melFrames=20] -> Conv2(s=2) -> T=10 -> AvgPool1d(5) -> T_pool=2
        INDArray mel = rand(rng, 1, nMel, 20);
        INDArray stOut = stGraph.output(Map.of(MiniCpmO55AudioArchitecture.INPUT_FEATURES, mel),
                MiniCpmO55AudioArchitecture.OUTPUT_AUDIO_EMBEDS).get(MiniCpmO55AudioArchitecture.OUTPUT_AUDIO_EMBEDS);
        INDArray ggufOut = ggufGraph.output(Map.of(MiniCpmO55AudioArchitecture.INPUT_FEATURES, mel),
                MiniCpmO55AudioArchitecture.OUTPUT_AUDIO_EMBEDS).get(MiniCpmO55AudioArchitecture.OUTPUT_AUDIO_EMBEDS);

        assertArrayEquals(new long[]{1, 2, llmHidden}, stOut.shape());
        assertArrayEquals(new long[]{1, 2, llmHidden}, ggufOut.shape());
        assertFalse(stOut.isNaN().any(), "Audio encoder output must not contain NaN");
        assertFalse(stOut.isInfinite().any(), "Audio encoder output must not contain Inf");

        double maxDiff = Transforms.abs(stOut.sub(ggufOut)).maxNumber().doubleValue();
        assertTrue(maxDiff < 1e-4, "SafeTensors vs GGUF MiniCPM-o 5.5 audio parity maxDiff=" + maxDiff);
    }

    private static void populateMoeLayer(Map<String, INDArray> weights, Random rng, String prefix,
                                         int hidden, int numExperts, int moeInter, int sharedInter) {
        weights.put(prefix + "mlp.gate.weight", rand(rng, numExperts, hidden));
        weights.put(prefix + "mlp.experts.gate_up_proj", rand(rng, numExperts, 2 * moeInter, hidden));
        weights.put(prefix + "mlp.experts.down_proj", rand(rng, numExperts, hidden, moeInter));
        weights.put(prefix + "mlp.shared_expert.gate_proj.weight", rand(rng, sharedInter, hidden));
        weights.put(prefix + "mlp.shared_expert.up_proj.weight", rand(rng, sharedInter, hidden));
        weights.put(prefix + "mlp.shared_expert.down_proj.weight", rand(rng, hidden, sharedInter));
        weights.put(prefix + "mlp.shared_expert_gate.weight", rand(rng, 1, hidden));
    }

    private static Map<String, Object> buildRealLikeMiniCpmO55Config() {
        Map<String, Object> cfg = new LinkedHashMap<>();
        cfg.put("architectures", List.of("MiniCPMO"));
        cfg.put("model_type", "minicpmo");
        cfg.put("text_model_type", "qwen3_5_moe_text");
        cfg.put("mrope_mode", "canvas");
        cfg.put("version", "5.5");
        cfg.put("num_hidden_layers", 40);
        cfg.put("hidden_size", 2048);
        cfg.put("intermediate_size", 512);
        cfg.put("num_attention_heads", 16);
        cfg.put("num_key_value_heads", 2);
        cfg.put("head_dim", 256);
        cfg.put("num_experts", 256);
        cfg.put("num_experts_per_tok", 8);
        cfg.put("moe_intermediate_size", 512);
        cfg.put("shared_expert_intermediate_size", 512);
        cfg.put("max_position_embeddings", 262144);
        cfg.put("vocab_size", 248168);
        cfg.put("rms_norm_eps", 1e-6);
        cfg.put("linear_num_key_heads", 16);
        cfg.put("linear_num_value_heads", 32);
        cfg.put("partial_rotary_factor", 0.25);
        cfg.put("rope_parameters", Map.of("rope_theta", 10000000.0, "partial_rotary_factor", 0.25));
        return cfg;
    }

    private static INDArray rand(Random rng, long... shape) {
        long len = 1;
        for (long d : shape) {
            len *= d;
        }
        float[] data = new float[(int) len];
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) (rng.nextGaussian() * 0.05);
        }
        return Nd4j.create(data, shape, 'c');
    }
}
