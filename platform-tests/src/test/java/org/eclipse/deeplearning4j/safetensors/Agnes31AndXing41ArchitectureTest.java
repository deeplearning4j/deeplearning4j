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

package org.eclipse.deeplearning4j.safetensors;

import org.eclipse.deeplearning4j.llm.generation.DecoderInputBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.GlmLoopSafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.Qwen4SafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.GlmLoopArchitecture;
import org.nd4j.ggml.architecture.ModelArchitecture;
import org.nd4j.ggml.architecture.Qwen4Architecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies zero-kernel SafeTensors and GGUF architecture aliases for:
 * <ul>
 *   <li>{@code Agnes-AI/Agnes-3.1-Flash} ({@code agnes_moe}) and {@code Agnes-AI/Agnes-3.1-Pro}
 *       ({@code agnes_pro}) routed through {@link Qwen4SafeTensorsBuilder} / {@link Qwen4Architecture}.</li>
 *   <li>{@code XingChen-AGI/Xing4.1-Flash} ({@code xing4_1_flash}, MLA + DSA IndexShare + YaRN mscale)
 *       routed through {@link GlmLoopSafeTensorsBuilder} / {@link GlmLoopArchitecture}.</li>
 * </ul>
 */
@DisplayName("Agnes-3.1-Flash/Pro & Xing4.1-Flash zero-kernel architecture aliases")
public class Agnes31AndXing41ArchitectureTest {

    @BeforeEach
    void seed() {
        Nd4j.getRandom().setSeed(20270101L);
    }

    @Test
    @DisplayName("Agnes-3.1-Flash & Agnes-3.1-Pro detect via Qwen4SafeTensorsBuilder and normalize layer_types")
    void testAgnes31RegistryConfigAndGgufCanHandle() {
        Map<String, Object> flashRoot = buildAgnesConfig("AgnesMoeForConditionalGeneration", "agnes_moe", "agnes_moe_text");
        SafeTensorsArchitecture flashArch = SafeTensorsArchitectureRegistry.detect(flashRoot);
        assertInstanceOf(Qwen4SafeTensorsBuilder.class, flashArch);

        ArchitectureConfig flashParsed = Qwen4SafeTensorsBuilder.parseArchitectureConfig(flashRoot);
        assertEquals(List.of("linear_attention", "full_attention"), flashParsed.getLayerTypes(),
                "agnes_delta_attention / agnes_global_attention must normalize to linear_attention / full_attention");
        assertEquals("sigmoid", flashParsed.getGdnOutputGateType());
        assertEquals(List.of(0), flashParsed.getPleLayerIds());

        Map<String, Object> proRoot = buildAgnesConfig("AgnesProForConditionalGeneration", "agnes_pro", "agnes_pro_text");
        SafeTensorsArchitecture proArch = SafeTensorsArchitectureRegistry.detect(proRoot);
        assertInstanceOf(Qwen4SafeTensorsBuilder.class, proArch);

        ArchitectureConfig proParsed = Qwen4SafeTensorsBuilder.parseArchitectureConfig(proRoot);
        assertEquals(List.of("linear_attention", "full_attention"), proParsed.getLayerTypes());

        Qwen4Architecture qwen4 = new Qwen4Architecture();
        assertTrue(qwen4.canHandle(GGMLMetadata.builder().architecture("agnes_moe").build()));
        assertTrue(qwen4.canHandle(GGMLMetadata.builder().architecture("agnes_pro").build()));
        assertTrue(qwen4.canHandle(GGMLMetadata.builder().architecture("agnes-moe").build()));
        assertTrue(qwen4.canHandle(GGMLMetadata.builder().architecture("agnes-pro").build()));
    }

    @Test
    @DisplayName("Agnes-3.1-Flash & Agnes-3.1-Pro SafeTensors forward pass matches Qwen4 bit-for-bit")
    void testAgnes31ForwardParityWithQwen4() {
        Map<String, Object> qwen4Cfg = buildAgnesConfig("Qwen4MoeForConditionalGeneration", "qwen4_moe", "qwen4_moe_text");
        @SuppressWarnings("unchecked")
        Map<String, Object> qwen4Text = (Map<String, Object>) qwen4Cfg.get("text_config");
        qwen4Text.put("layer_types", List.of("linear_attention", "full_attention"));

        Map<String, Object> agnesFlashCfg = buildAgnesConfig("AgnesMoeForConditionalGeneration", "agnes_moe", "agnes_moe_text");
        Map<String, Object> agnesProCfg = buildAgnesConfig("AgnesProForConditionalGeneration", "agnes_pro", "agnes_pro_text");

        Map<String, INDArray> sharedWeights = buildCompactAgnesWeights();

        SameDiff qwen4Sd = SafeTensorsArchitectureRegistry.detect(qwen4Cfg).buildGraph(sharedWeights, qwen4Cfg);
        SameDiff flashSd = SafeTensorsArchitectureRegistry.detect(agnesFlashCfg).buildGraph(sharedWeights, agnesFlashCfg);
        SameDiff proSd = SafeTensorsArchitectureRegistry.detect(agnesProCfg).buildGraph(sharedWeights, agnesProCfg);

        INDArray refLogits = runAgnesForward(qwen4Sd);
        INDArray flashLogits = runAgnesForward(flashSd);
        INDArray proLogits = runAgnesForward(proSd);

        assertArrayEquals(new long[]{1, 1, 64}, flashLogits.shape());
        assertArrayEquals(new long[]{1, 1, 64}, proLogits.shape());
        assertAllFiniteAndNonZero(flashLogits, "Agnes-3.1-Flash logits");
        assertAllFiniteAndNonZero(proLogits, "Agnes-3.1-Pro logits");

        double flashDiff = refLogits.sub(flashLogits).normmaxNumber().doubleValue();
        double proDiff = refLogits.sub(proLogits).normmaxNumber().doubleValue();
        assertTrue(flashDiff <= 1e-5, "Agnes-3.1-Flash logits must match Qwen4 reference, diff=" + flashDiff);
        assertTrue(proDiff <= 1e-5, "Agnes-3.1-Pro logits must match Qwen4 reference, diff=" + proDiff);
    }

    @Test
    @DisplayName("Xing4.1-Flash detects via GlmLoopSafeTensorsBuilder with exact MLA/Indexer/YaRN metadata")
    void testXing41RegistryAndMetadata() {
        Map<String, Object> cfg = buildXing41Config();
        SafeTensorsArchitecture arch = SafeTensorsArchitectureRegistry.detect(cfg);
        assertInstanceOf(GlmLoopSafeTensorsBuilder.class, arch);

        assertTrue(arch.shouldLoadTensor("model.layers.0.self_attn.q_a_proj.weight", cfg));
        assertTrue(arch.shouldLoadTensor("model.layers.2.mlp.gate.weight", cfg));
        assertFalse(arch.shouldLoadTensor("model.layers.3.self_attn.q_a_proj.weight", cfg),
                "NextN MTP layer >= num_hidden_layers must be skipped when loading trunk");

        GGMLMetadata meta = GlmLoopSafeTensorsBuilder.buildMetadata(cfg);
        assertEquals("xing4_1_flash", meta.getArchitecture());
        assertEquals(FusedRoPE.ROPE_TYPE_STANDARD, meta.getRopeType());
        assertEquals(FusedRoPE.ROPE_TYPE_NEOX, meta.getRawMetadata().get("xing4_1_flash.attention.indexer.rope.type"));
        assertEquals(Boolean.FALSE, meta.getRawMetadata().get("xing4_1_flash.attention.indexer.hadamard"));

        // Verify YaRN mscale attention scaling: (qkHeadDim^-0.5) * (0.1 * mscale_all_dim * ln(factor) + 1.0)^2
        double expectedMscale = 0.1 * 1.0 * Math.log(32.0) + 1.0;
        double expectedScale = (1.0 / Math.sqrt(12.0)) * expectedMscale * expectedMscale;
        double actualScale = ((Number) meta.getRawMetadata().get("xing4_1_flash.attention.scale")).doubleValue();
        assertEquals(expectedScale, actualScale, 1e-9);

        GlmLoopArchitecture ggmlArch = new GlmLoopArchitecture();
        assertTrue(ggmlArch.canHandle(meta));
    }

    @Test
    @DisplayName("Xing4.1-Flash SafeTensors weight translation & IndexShare forward execution (prefill + decode)")
    void testXing41FlashIndexShareForward() {
        Map<String, Object> cfg = buildXing41Config();
        Map<String, INDArray> hfWeights = buildCompactXing41HfWeights();

        GlmLoopSafeTensorsBuilder builder = new GlmLoopSafeTensorsBuilder();
        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        SameDiff sdFromHf = builder.buildGraph(hfWeights, cfg, opts);
        assertNotNull(sdFromHf);

        // Build identical graph directly via GlmLoopArchitecture using translated GGUF-style weights
        GGMLMetadata meta = GlmLoopSafeTensorsBuilder.buildMetadata(cfg);
        Map<String, INDArray> canonical = GlmLoopSafeTensorsBuilder.translateWeights(hfWeights, cfg, meta);
        assertTrue(canonical.containsKey("blk.0.indexer.proj.weight"), "Layer 0 is full indexer");
        assertTrue(canonical.containsKey("blk.1.indexer.proj.weight"), "Layer 1 is full indexer");
        assertFalse(canonical.containsKey("blk.2.indexer.proj.weight"), "Layer 2 is shared indexer");
        assertTrue(canonical.containsKey("blk.0.attn_k_b.weight"));
        assertTrue(canonical.containsKey("blk.0.attn_v_b.weight"));
        assertArrayEquals(new long[]{2, 8, 8}, canonical.get("blk.0.attn_k_b.weight").shape());
        assertArrayEquals(new long[]{2, 8, 8}, canonical.get("blk.0.attn_v_b.weight").shape());
        assertArrayEquals(new long[]{4, 16, 16}, canonical.get("blk.1.ffn_gate_exps.weight").shape());

        SameDiff sdDirect = new GlmLoopArchitecture().buildGraph(meta, canonical, opts);

        // Prefill step (S = 4)
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(new long[][]{{1, 5, 9, 12}}));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 4L));
        for (int i = 0; i < 3; i++) {
            feed.put("past_key_values." + i + ".key", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 12));
        }
        // Only layers 0 and 1 have full indexers; layer 2 shares layer 1's top-k mask
        feed.put("past_indexer_k.0", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 8));
        feed.put("past_indexer_k.1", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 8));

        Map<String, INDArray> outHf = sdFromHf.output(feed,
                "lm_logits_last",
                "present_key_values.0.key", "present_key_values.1.key", "present_key_values.2.key",
                "present_indexer_k.0", "present_indexer_k.1");
        Map<String, INDArray> outDirect = sdDirect.output(feed, "lm_logits_last");

        INDArray hfLogits = outHf.get("lm_logits_last");
        INDArray directLogits = outDirect.get("lm_logits_last");
        assertArrayEquals(new long[]{1, 1, 32}, hfLogits.shape());
        assertAllFiniteAndNonZero(hfLogits, "Xing4.1-Flash prefill logits");

        double diff = hfLogits.sub(directLogits).normmaxNumber().doubleValue();
        assertTrue(diff <= 1e-5, "HF SafeTensors Xing4.1-Flash must match direct GlmLoopArchitecture, diff=" + diff);

        // Incremental decode step (S = 1, pos = 4) consuming cached MLA KV and indexer K
        Map<String, INDArray> decodeFeed = new LinkedHashMap<>();
        decodeFeed.put("input_ids", Nd4j.createFromArray(new long[][]{{7}}));
        decodeFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 4L));
        decodeFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 4L));
        decodeFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 1L));
        for (int i = 0; i < 3; i++) {
            decodeFeed.put("past_key_values." + i + ".key", outHf.get("present_key_values." + i + ".key"));
        }
        decodeFeed.put("past_indexer_k.0", outHf.get("present_indexer_k.0"));
        decodeFeed.put("past_indexer_k.1", outHf.get("present_indexer_k.1"));

        INDArray decodeLogits = sdFromHf.outputSingle(decodeFeed, "lm_logits_last");
        assertArrayEquals(new long[]{1, 1, 32}, decodeLogits.shape());
        assertAllFiniteAndNonZero(decodeLogits, "Xing4.1-Flash decode logits");
    }

    private static Map<String, Object> buildAgnesConfig(String archClass, String modelType, String textModelType) {
        Map<String, Object> textCfg = new HashMap<>();
        textCfg.put("model_type", textModelType);
        textCfg.put("num_hidden_layers", 2);
        textCfg.put("hidden_size", 32);
        textCfg.put("intermediate_size", 32);
        textCfg.put("num_attention_heads", 4);
        textCfg.put("num_key_value_heads", 2);
        textCfg.put("head_dim", 16);
        textCfg.put("vocab_size", 64);
        textCfg.put("max_position_embeddings", 64);
        textCfg.put("rms_norm_eps", 1e-6);
        textCfg.put("layer_types", List.of("agnes_delta_attention", "agnes_global_attention"));
        textCfg.put("hc_count", 2);
        textCfg.put("hc_lowrank", 16);
        textCfg.put("linear_num_key_heads", 2);
        textCfg.put("output_gate_type", "sigmoid");
        textCfg.put("indexer_n_heads", 2);
        textCfg.put("indexer_kv_heads", 1);
        textCfg.put("indexer_head_dim", 16);
        textCfg.put("indexer_budget", 8);
        textCfg.put("indexer_compress_ratio", 2);
        textCfg.put("ple_layer_ids", List.of(1));
        textCfg.put("ple_embed_dim", 32);
        textCfg.put("ple_conv_kernel_size", 4);
        textCfg.put("ngram_size", 3);
        textCfg.put("heads_per_ngram", 2);
        textCfg.put("eos_token_id", 0);
        textCfg.put("rope_parameters", Map.of(
                "rope_theta", 10_000_000.0,
                "partial_rotary_factor", 0.5,
                "mrope_section", List.of(2, 1, 1)
        ));

        Map<String, Object> root = new HashMap<>();
        root.put("architectures", List.of(archClass));
        root.put("model_type", modelType);
        root.put("text_config", textCfg);
        return root;
    }

    private static Map<String, INDArray> buildCompactAgnesWeights() {
        Map<String, INDArray> hf = new LinkedHashMap<>();
        String p = "model.language_model.";
        int D = 32, hc = 2, hcD = hc * D, lo = 16;
        hf.put(p + "embed_tokens.weight", rand(64, D));
        hf.put("lm_head.weight", rand(64, D));
        hf.put(p + "hyper_connection_mixer.hc_norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
        hf.put(p + "hyper_connection_mixer.input_mix_weight_down.weight", rand(lo, hcD));
        hf.put(p + "hyper_connection_mixer.input_mix_weight_up.weight", rand(hcD, lo));
        hf.put(p + "norm.weight", Nd4j.zeros(DataType.FLOAT, D));

        hf.put(p + "layers.0.ple.ple_embedding.ngram_embedding_parts.0.weight", rand(32, 8));
        hf.put(p + "layers.0.ple.ple_embedding.ngram_embedding_parts.1.weight", rand(32, 8));
        hf.put(p + "layers.0.ple.key_proj.weight", rand(hcD, 32));
        hf.put(p + "layers.0.ple.value_proj.weight", rand(D, 32));
        hf.put(p + "layers.0.ple.key_norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
        hf.put(p + "layers.0.ple.query_norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
        hf.put(p + "layers.0.ple.conv_norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
        hf.put(p + "layers.0.ple.conv.weight", rand(hcD, 1, 4));

        for (int i = 0; i < 2; i++) {
            String lp = p + "layers." + i + ".";
            hf.put(lp + "attn_hyper_connection.hc_norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
            hf.put(lp + "attn_hyper_connection.input_mix_weight_down.weight", rand(lo, hcD));
            hf.put(lp + "attn_hyper_connection.input_mix_weight_up.weight", rand(hcD, lo));
            hf.put(lp + "attn_hyper_connection.block_inject_weight.weight", rand(hc, hcD));
            hf.put(lp + "mlp_hyper_connection.hc_norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
            hf.put(lp + "mlp_hyper_connection.input_mix_weight_down.weight", rand(lo, hcD));
            hf.put(lp + "mlp_hyper_connection.input_mix_weight_up.weight", rand(hcD, lo));
            hf.put(lp + "mlp_hyper_connection.block_inject_weight.weight", rand(hc, hcD));

            hf.put(lp + "mlp.gate_proj.weight", rand(D, D));
            hf.put(lp + "mlp.up_proj.weight", rand(D, D));
            hf.put(lp + "mlp.down_proj.weight", rand(D, D));
        }

        // Layer 0: agnes_delta_attention (GDN)
        String l0 = p + "layers.0.linear_attn.";
        int qkDim = 2 * 8, vDim = 4 * 8, qkvDim = 2 * qkDim + vDim;
        hf.put(l0 + "in_proj_qkv.weight", rand(qkvDim, D));
        hf.put(l0 + "in_proj_z.weight", rand(vDim, D));
        hf.put(l0 + "in_proj_b.weight", rand(4, D));
        hf.put(l0 + "in_proj_a.weight", rand(4, D));
        hf.put(l0 + "conv1d.weight", rand(qkvDim, 1, 4));
        hf.put(l0 + "A_log", Nd4j.zeros(DataType.FLOAT, 4));
        hf.put(l0 + "dt_bias", Nd4j.zeros(DataType.FLOAT, 4));
        hf.put(l0 + "norm.weight", Nd4j.ones(DataType.FLOAT, 8));
        hf.put(l0 + "out_proj.weight", rand(D, vDim));

        // Layer 1: agnes_global_attention (QSA)
        String l1 = p + "layers.1.self_attn.";
        hf.put(l1 + "q_proj.weight", rand(2 * 4 * 16, D));
        hf.put(l1 + "k_proj.weight", rand(2 * 16, D));
        hf.put(l1 + "v_proj.weight", rand(2 * 16, D));
        hf.put(l1 + "o_proj.weight", rand(D, 4 * 16));
        hf.put(l1 + "q_norm.weight", Nd4j.zeros(DataType.FLOAT, 16));
        hf.put(l1 + "k_norm.weight", Nd4j.zeros(DataType.FLOAT, 16));
        hf.put(l1 + "indexer.index_qk_proj.weight", rand(3 * 16, D));
        hf.put(l1 + "indexer.q_layernorm.weight", Nd4j.zeros(DataType.FLOAT, 16));
        hf.put(l1 + "indexer.k_layernorm.weight", Nd4j.zeros(DataType.FLOAT, 16));
        return hf;
    }

    private static INDArray runAgnesForward(SameDiff sd) {
        int hcD = 64, qkvDim = 64;
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(new long[][]{{1, 2, 3, 4}}));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 4L));
        feed.put("_causal_mask", DecoderInputBuilder.buildInGraphCausalMask(4, 4, DataType.FLOAT));
        feed.put(Qwen4Architecture.PLE_NGRAM_IDS_INPUT, Nd4j.zeros(DataType.INT64, 1, 4, 4));
        feed.put("past_gdn_state.0", Nd4j.zeros(DataType.FLOAT, 1, 4, 8, 8));
        feed.put("past_conv_state.0", Nd4j.zeros(DataType.FLOAT, 1, qkvDim, 3));
        feed.put(Qwen4Architecture.PLE_CONV_STATE_PREFIX + 0, Nd4j.zeros(DataType.FLOAT, 1, hcD, 9));
        feed.put("past_key_values.1.key", Nd4j.zeros(DataType.FLOAT, 1, 4, 2, 16));
        feed.put("past_key_values.1.value", Nd4j.zeros(DataType.FLOAT, 1, 4, 2, 16));
        feed.put(Qwen4Architecture.QSA_K_CACHE_PREFIX + 1, Nd4j.zeros(DataType.FLOAT, 1, 4, 16));
        if (sd.hasVariable(ModelArchitecture.RECURRENT_STATE_COMMIT_NAME)) {
            feed.put(ModelArchitecture.RECURRENT_STATE_COMMIT_NAME, Nd4j.scalar(DataType.INT32, 0));
        }
        return sd.outputSingle(feed, "lm_logits_last");
    }

    private static Map<String, Object> buildXing41Config() {
        Map<String, Object> cfg = new LinkedHashMap<>();
        cfg.put("architectures", List.of("Xing4_1FlashForCausalLM"));
        cfg.put("model_type", "xing4_1_flash");
        cfg.put("num_hidden_layers", 3);
        cfg.put("hidden_size", 16);
        cfg.put("intermediate_size", 32);
        cfg.put("num_attention_heads", 2);
        cfg.put("num_key_value_heads", 2);
        cfg.put("vocab_size", 32);
        cfg.put("max_position_embeddings", 1048576);
        cfg.put("rms_norm_eps", 1e-5);
        cfg.put("q_lora_rank", 12);
        cfg.put("kv_lora_rank", 8);
        cfg.put("qk_nope_head_dim", 8);
        cfg.put("qk_rope_head_dim", 4);
        cfg.put("v_head_dim", 8);
        cfg.put("index_n_heads", 2);
        cfg.put("index_head_dim", 8);
        cfg.put("index_topk", 2);
        cfg.put("indexer_types", List.of("full", "full", "shared"));
        cfg.put("first_k_dense_replace", 1);
        cfg.put("n_routed_experts", 4);
        cfg.put("n_shared_experts", 1);
        cfg.put("num_experts_per_tok", 2);
        cfg.put("moe_intermediate_size", 16);
        cfg.put("routed_scaling_factor", 2.5);
        cfg.put("scoring_func", "sigmoid");
        cfg.put("rope_theta", 100000.0);
        cfg.put("rope_scaling", Map.of(
                "type", "yarn",
                "factor", 32.0,
                "mscale", 1.0,
                "mscale_all_dim", 1.0,
                "original_max_position_embeddings", 32768
        ));
        cfg.put("dtype", "float32");
        return cfg;
    }

    private static Map<String, INDArray> buildCompactXing41HfWeights() {
        Map<String, INDArray> hf = new LinkedHashMap<>();
        int D = 16, inter = 32, moeInter = 16, V = 32, H = 2;
        int qLora = 12, kvLora = 8, qkNope = 8, qkRope = 4, vHead = 8;
        int idxHeads = 2, idxDim = 8, nExp = 4;

        hf.put("model.embed_tokens.weight", rand(V, D));
        hf.put("model.norm.weight", Nd4j.ones(DataType.FLOAT, D));
        hf.put("lm_head.weight", rand(V, D));

        for (int i = 0; i < 3; i++) {
            String hp = "model.layers." + i + ".";
            hf.put(hp + "input_layernorm.weight", Nd4j.ones(DataType.FLOAT, D));
            hf.put(hp + "post_attention_layernorm.weight", Nd4j.ones(DataType.FLOAT, D));
            hf.put(hp + "self_attn.q_a_proj.weight", rand(qLora, D));
            hf.put(hp + "self_attn.q_a_layernorm.weight", Nd4j.ones(DataType.FLOAT, qLora));
            hf.put(hp + "self_attn.q_b_proj.weight", rand(H * (qkNope + qkRope), qLora));
            hf.put(hp + "self_attn.kv_a_proj_with_mqa.weight", rand(kvLora + qkRope, D));
            hf.put(hp + "self_attn.kv_a_layernorm.weight", Nd4j.ones(DataType.FLOAT, kvLora));
            hf.put(hp + "self_attn.kv_b_proj.weight", rand(H * (qkNope + vHead), kvLora));
            hf.put(hp + "self_attn.o_proj.weight", rand(D, H * vHead));

            // Full indexer only on layers 0 and 1; layer 2 is "shared" with NO indexer weights
            if (i < 2) {
                hf.put(hp + "self_attn.indexer.wq_b.weight", rand(idxHeads * idxDim, qLora));
                hf.put(hp + "self_attn.indexer.wk.weight", rand(idxDim, D));
                hf.put(hp + "self_attn.indexer.k_norm.weight", Nd4j.ones(DataType.FLOAT, idxDim));
                hf.put(hp + "self_attn.indexer.k_norm.bias", Nd4j.zeros(DataType.FLOAT, idxDim));
                hf.put(hp + "self_attn.indexer.weights_proj.weight", rand(idxHeads, D));
            }

            if (i == 0) {
                // Dense leading layer
                hf.put(hp + "mlp.gate_proj.weight", rand(inter, D));
                hf.put(hp + "mlp.up_proj.weight", rand(inter, D));
                hf.put(hp + "mlp.down_proj.weight", rand(D, inter));
            } else {
                // MoE + shared expert (per-expert HF layout matching Xing4.1-Flash)
                hf.put(hp + "mlp.gate.weight", rand(nExp, D));
                hf.put(hp + "mlp.gate.e_score_correction_bias", Nd4j.zeros(DataType.FLOAT, nExp));
                for (int e = 0; e < nExp; e++) {
                    hf.put(hp + "mlp.experts." + e + ".gate_proj.weight", rand(moeInter, D));
                    hf.put(hp + "mlp.experts." + e + ".up_proj.weight", rand(moeInter, D));
                    hf.put(hp + "mlp.experts." + e + ".down_proj.weight", rand(D, moeInter));
                }
                hf.put(hp + "mlp.shared_experts.gate_proj.weight", rand(moeInter, D));
                hf.put(hp + "mlp.shared_experts.up_proj.weight", rand(moeInter, D));
                hf.put(hp + "mlp.shared_experts.down_proj.weight", rand(D, moeInter));
            }
        }
        return hf;
    }

    private static INDArray rand(long... shape) {
        return Nd4j.randn(DataType.FLOAT, shape).muli(0.05f);
    }

    private static void assertAllFiniteAndNonZero(INDArray arr, String label) {
        double maxAbs = 0.0;
        INDArray flat = arr.castTo(DataType.FLOAT).reshape(-1);
        for (long i = 0; i < flat.length(); i++) {
            float v = flat.getFloat(i);
            assertTrue(Float.isFinite(v), label + " contains non-finite value at " + i + ": " + v);
            maxAbs = Math.max(maxAbs, Math.abs(v));
        }
        assertTrue(maxAbs > 1e-6, label + " collapsed to zero (maxAbs=" + maxAbs + ")");
    }
}
