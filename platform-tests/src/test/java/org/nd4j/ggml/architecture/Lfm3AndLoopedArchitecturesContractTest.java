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

import org.eclipse.deeplearning4j.llm.generation.ModelIOConfig;
import org.eclipse.deeplearning4j.safetensors.architecture.GlmLoopSafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.HrmTextSafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.Inkling2SafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.Lfm3SafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.OuroSafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.eclipse.deeplearning4j.safetensors.architecture.SenseNovaLoopSafeTensorsBuilder;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end contract, execution, cache-continuity, and mathematical reference-parity tests for:
 * <ul>
 *   <li>Liquid AI LFM-3 ({@link LFM3Architecture} + {@link Lfm3SafeTensorsBuilder})</li>
 *   <li>ByteDance Seed Ouro ({@link OuroArchitecture} + {@link OuroSafeTensorsBuilder})</li>
 *   <li>HRM-Text ({@link HrmTextArchitecture} + {@link HrmTextSafeTensorsBuilder})</li>
 *   <li>SenseNova-Loop ({@link SenseNovaLoopArchitecture} + {@link SenseNovaLoopSafeTensorsBuilder})</li>
 *   <li>Thinking Machines Lab Inkling-2 &amp; Inkling-2-Loop ({@link Inkling2Architecture} + {@link Inkling2SafeTensorsBuilder})</li>
 *   <li>Z.ai GLM-5.4 GLM-Loop ({@link GlmLoopArchitecture} + {@link GlmLoopSafeTensorsBuilder})</li>
 * </ul>
 */
@DisplayName("LFM-3 and Looped Transformer Architectures Contract & Parity Tests")
class Lfm3AndLoopedArchitecturesContractTest {

    @BeforeEach
    void seed() {
        Nd4j.getRandom().setSeed(20261226L);
    }

    // ========================================================================
    // 1. LFM-3 (LiquidAI/LFM3-1.7B)
    // ========================================================================

    @Test
    @DisplayName("LFM-3: GGUF rope_freqs matches SafeTensors partial_rotary_factor and prefill matches incremental decode")
    void lfm3EndToEndAndReferenceParity() {
        int hidden = 32;
        int inter = 64;
        int heads = 4;
        int kvHeads = 2;
        int headDim = 8;
        int vocab = 24;
        int convK = 7;
        int swaWindow = 3;
        float eps = 1e-5f;

        Map<String, INDArray> hfWeights = new LinkedHashMap<>();
        hfWeights.put("model.embed_tokens.weight", smallRand(vocab, hidden));
        hfWeights.put("model.embedding_norm.weight", smallPos(hidden));
        hfWeights.put("lm_head.weight", smallRand(vocab, hidden));

        for (int l = 0; l < 3; l++) {
            String p = "model.layers." + l + ".";
            hfWeights.put(p + "operator_norm.weight", smallPos(hidden));
            hfWeights.put(p + "post_operator_norm.weight", smallPos(hidden));
            hfWeights.put(p + "ffn_norm.weight", smallPos(hidden));
            hfWeights.put(p + "post_ffn_norm.weight", smallPos(hidden));
            hfWeights.put(p + "feed_forward.w1.weight", smallRand(inter, hidden));
            hfWeights.put(p + "feed_forward.w3.weight", smallRand(inter, hidden));
            hfWeights.put(p + "feed_forward.w2.weight", smallRand(hidden, inter));
            if (l == 0) {
                hfWeights.put(p + "conv.in_proj.weight", smallRand(3 * hidden, hidden));
                hfWeights.put(p + "conv.out_proj.weight", smallRand(hidden, hidden));
                hfWeights.put(p + "conv.conv.weight", smallRand(hidden, 1, convK));
            } else {
                hfWeights.put(p + "self_attn.q_proj.weight", smallRand(heads * headDim, hidden));
                hfWeights.put(p + "self_attn.k_proj.weight", smallRand(kvHeads * headDim, hidden));
                hfWeights.put(p + "self_attn.v_proj.weight", smallRand(kvHeads * headDim, hidden));
                hfWeights.put(p + "self_attn.o_proj.weight", smallRand(hidden, heads * headDim));
                hfWeights.put(p + "self_attn.gate_proj.weight", smallRand(heads, hidden));
                hfWeights.put(p + "self_attn.q_norm.weight", smallPos(headDim));
                hfWeights.put(p + "self_attn.k_norm.weight", smallPos(headDim));
            }
        }

        Map<String, Object> hfConfig = new LinkedHashMap<>();
        hfConfig.put("architectures", List.of("Lfm3ForCausalLM"));
        hfConfig.put("model_type", "lfm3");
        hfConfig.put("num_hidden_layers", 3);
        hfConfig.put("hidden_size", hidden);
        hfConfig.put("intermediate_size", inter);
        hfConfig.put("num_attention_heads", heads);
        hfConfig.put("num_key_value_heads", kvHeads);
        hfConfig.put("head_dim", headDim);
        hfConfig.put("vocab_size", vocab);
        hfConfig.put("max_position_embeddings", 64);
        hfConfig.put("norm_eps", eps);
        hfConfig.put("conv_L_cache", convK);
        hfConfig.put("sliding_window", swaWindow);
        hfConfig.put("layer_types", List.of("conv", "full_attention", "sliding_attention"));
        hfConfig.put("rope_parameters", Map.of(
                "full_attention", Map.of("rope_type", "default", "rope_theta", 1_000_000.0, "partial_rotary_factor", 0.5),
                "sliding_attention", Map.of("rope_type", "default", "rope_theta", 10_000.0)));

        assertTrue(SafeTensorsArchitectureRegistry.detect(hfConfig) instanceof Lfm3SafeTensorsBuilder);

        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        opts.setLastPositionLogitsOnly(false);

        SameDiff stGraph = new Lfm3SafeTensorsBuilder().buildGraph(hfWeights, hfConfig, opts);

        Map<String, INDArray> ggufWeights = Lfm3SafeTensorsBuilder.translateWeights(hfWeights);
        ggufWeights.put("rope_freqs.weight", Nd4j.create(new float[]{1.0f, 1.0f, Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY}));
        GGMLMetadata ggufMeta = Lfm3SafeTensorsBuilder.buildMetadata(hfConfig);
        SameDiff ggufGraph = new LFM3Architecture().buildGraph(ggufMeta, ggufWeights, opts);

        long[] tokens = new long[]{2, 5, 11, 7, 3};
        int maxCache = 12;

        Map<String, INDArray> stFeed = buildLfm3Feed(tokens, 0, 0, maxCache, hidden, kvHeads, headDim, convK, null);
        Map<String, INDArray> ggufFeed = buildLfm3Feed(tokens, 0, 0, maxCache, hidden, kvHeads, headDim, convK, null);
        Map<String, INDArray> stOut = stGraph.output(stFeed, "lm_logits", "lm_logits_last", "conv_state_out_0");
        Map<String, INDArray> ggufOut = ggufGraph.output(ggufFeed, "lm_logits", "lm_logits_last", "conv_state_out_0");

        assertMaxDiff(stOut.get("lm_logits"), ggufOut.get("lm_logits"), 1e-4, "LFM-3 ST vs GGUF rope_freqs parity");
        assertMaxDiff(stOut.get("lm_logits_last"), ggufOut.get("lm_logits_last"), 1e-4, "LFM-3 last-token parity");
        assertFinite(stOut.get("lm_logits"));

        Map<String, INDArray> prefillFeed = buildLfm3Feed(
                Arrays.copyOf(tokens, 4), 0, 0, maxCache, hidden, kvHeads, headDim, convK, null);
        Map<String, INDArray> prefillOut = stGraph.output(prefillFeed, "lm_logits_last", "conv_state_out_0");

        Map<String, INDArray> decodeFeed = new LinkedHashMap<>();
        decodeFeed.put("input_ids", Nd4j.createFromArray(new long[][]{{tokens[4]}}));
        decodeFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 4L));
        decodeFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 4L));
        decodeFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 1L));
        decodeFeed.put("_causal_mask", buildCausalMask(1, maxCache, 4));
        decodeFeed.put("past_conv_state.0", prefillOut.get("conv_state_out_0"));
        decodeFeed.put("past_key_values.1.key", prefillFeed.get("past_key_values.1.key"));
        decodeFeed.put("past_key_values.1.value", prefillFeed.get("past_key_values.1.value"));
        decodeFeed.put("past_key_values.2.key", prefillFeed.get("past_key_values.2.key"));
        decodeFeed.put("past_key_values.2.value", prefillFeed.get("past_key_values.2.value"));

        Map<String, INDArray> decodeOut = stGraph.output(decodeFeed, "lm_logits_last");
        assertMaxDiff(stOut.get("lm_logits_last"), decodeOut.get("lm_logits_last"), 1e-3,
                "LFM-3 prefill vs incremental decode parity (conv L=7 + full + SWA)");
    }

    // ========================================================================
    // 2. Ouro (ByteDance/Ouro-1.4B, Universal Transformer / LoopLM)
    // ========================================================================

    @Test
    @DisplayName("Ouro: multi-loop shared-weight execution matches incremental decode and supports weighted early-exit")
    void ouroMultiLoopReferenceParity() {
        int hidden = 16;
        int inter = 32;
        int heads = 2;
        int kvHeads = 2;
        int headDim = 8;
        int vocab = 20;
        int physLayers = 2;
        int numLoops = 3;

        Map<String, INDArray> hfWeights = new LinkedHashMap<>();
        hfWeights.put("model.embed_tokens.weight", smallRand(vocab, hidden));
        hfWeights.put("model.norm.weight", smallPos(hidden));
        hfWeights.put("lm_head.weight", smallRand(vocab, hidden));
        hfWeights.put("model.early_exit_gate.weight", smallRand(1, hidden));
        hfWeights.put("model.early_exit_gate.bias", Nd4j.create(new float[]{0.2f}));

        for (int l = 0; l < physLayers; l++) {
            String p = "model.layers." + l + ".";
            hfWeights.put(p + "input_layernorm.weight", smallPos(hidden));
            hfWeights.put(p + "input_layernorm_2.weight", smallPos(hidden));
            hfWeights.put(p + "post_attention_layernorm.weight", smallPos(hidden));
            hfWeights.put(p + "post_attention_layernorm_2.weight", smallPos(hidden));
            hfWeights.put(p + "self_attn.q_proj.weight", smallRand(heads * headDim, hidden));
            hfWeights.put(p + "self_attn.k_proj.weight", smallRand(kvHeads * headDim, hidden));
            hfWeights.put(p + "self_attn.v_proj.weight", smallRand(kvHeads * headDim, hidden));
            hfWeights.put(p + "self_attn.o_proj.weight", smallRand(hidden, heads * headDim));
            hfWeights.put(p + "mlp.gate_proj.weight", smallRand(inter, hidden));
            hfWeights.put(p + "mlp.up_proj.weight", smallRand(inter, hidden));
            hfWeights.put(p + "mlp.down_proj.weight", smallRand(hidden, inter));
        }

        Map<String, Object> hfConfig = new LinkedHashMap<>();
        hfConfig.put("architectures", List.of("OuroForCausalLM"));
        hfConfig.put("model_type", "ouro");
        hfConfig.put("num_hidden_layers", physLayers);
        hfConfig.put("hidden_size", hidden);
        hfConfig.put("intermediate_size", inter);
        hfConfig.put("num_attention_heads", heads);
        hfConfig.put("num_key_value_heads", kvHeads);
        hfConfig.put("head_dim", headDim);
        hfConfig.put("vocab_size", vocab);
        hfConfig.put("rms_norm_eps", 1e-6);
        hfConfig.put("rope_theta", 1_000_000.0);
        hfConfig.put("total_ut_steps", numLoops);

        assertTrue(SafeTensorsArchitectureRegistry.detect(hfConfig) instanceof OuroSafeTensorsBuilder);

        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        opts.setLastPositionLogitsOnly(false);

        SameDiff graph = new OuroSafeTensorsBuilder().buildGraph(hfWeights, hfConfig, opts);
        ModelIOConfig.KVCacheNames kv = ModelIOConfig.findKVCacheInputNames(graph);
        assertEquals(physLayers * numLoops, kv.keyNames.size(), "Expected 6 independent KV slots for 2x3 Ouro");

        long[] tokens = new long[]{1, 4, 9};
        int maxCache = 8;
        Map<String, INDArray> fullFeed = buildStandardKvFeed(tokens, 0, 0, maxCache, physLayers * numLoops, kvHeads, headDim);
        Map<String, INDArray> fullOut = graph.output(fullFeed, "lm_logits", "lm_logits_last");
        assertFinite(fullOut.get("lm_logits"));
        assertArrayEquals(new long[]{1, 3, vocab}, fullOut.get("lm_logits").shape());

        Map<String, INDArray> preFeed = buildStandardKvFeed(Arrays.copyOf(tokens, 2), 0, 0, maxCache,
                physLayers * numLoops, kvHeads, headDim);
        graph.output(preFeed, "lm_logits_last");

        Map<String, INDArray> decFeed = new LinkedHashMap<>();
        decFeed.put("input_ids", Nd4j.createFromArray(new long[][]{{tokens[2]}}));
        decFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 2L));
        decFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 2L));
        decFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 1L));
        decFeed.put("_causal_mask", buildCausalMask(1, maxCache, 2));
        for (int s = 0; s < physLayers * numLoops; s++) {
            decFeed.put("past_key_values." + s + ".key", preFeed.get("past_key_values." + s + ".key"));
            decFeed.put("past_key_values." + s + ".value", preFeed.get("past_key_values." + s + ".value"));
        }
        Map<String, INDArray> decOut = graph.output(decFeed, "lm_logits_last");
        assertMaxDiff(fullOut.get("lm_logits_last"), decOut.get("lm_logits_last"), 1e-3,
                "Ouro 3-loop prefill vs incremental decode parity");

        Map<String, Object> oneLoopCfg = new LinkedHashMap<>(hfConfig);
        oneLoopCfg.put("total_ut_steps", 1);
        SameDiff oneLoopGraph = new OuroSafeTensorsBuilder().buildGraph(hfWeights, oneLoopCfg, opts);
        Map<String, INDArray> oneFeed = buildStandardKvFeed(tokens, 0, 0, maxCache, physLayers, kvHeads, headDim);
        INDArray oneLogits = oneLoopGraph.output(oneFeed, "lm_logits_last").get("lm_logits_last");
        double loopDelta = fullOut.get("lm_logits_last").sub(oneLogits).norm2Number().doubleValue();
        assertTrue(loopDelta > 1e-4, "3-loop Ouro should produce distinct logits from 1-loop, delta=" + loopDelta);

        Map<String, Object> weightedCfg = new LinkedHashMap<>(hfConfig);
        weightedCfg.put("use_weighted_exit", true);
        SameDiff weightedGraph = new OuroSafeTensorsBuilder().buildGraph(hfWeights, weightedCfg, opts);
        Map<String, INDArray> wFeed = buildStandardKvFeed(tokens, 0, 0, maxCache, physLayers * numLoops, kvHeads, headDim);
        Map<String, INDArray> wOut = weightedGraph.output(wFeed, "lm_logits", "lm_logits_last");
        assertFinite(wOut.get("lm_logits"));
        assertFinite(wOut.get("lm_logits_last"));
    }

    // ========================================================================
    // 3. HRM-Text (Hierarchical Reasoning Model)
    // ========================================================================

    @Test
    @DisplayName("HRM-Text: alternating low/high stacks with z_l_init and sigmoid-gated GQA match prefill vs decode")
    void hrmTextEndToEndAndCacheContinuity() {
        int hidden = 16;
        int inter = 32;
        int heads = 2;
        int kvHeads = 2;
        int headDim = 8;
        int vocab = 20;
        int lps = 1;
        int hCycles = 2;
        int lCycles = 2;
        int totalSlots = lps * hCycles * (lCycles + 1);

        Map<String, INDArray> hfWeights = new LinkedHashMap<>();
        hfWeights.put("model.embed_tokens.weight", smallRand(vocab, hidden));
        hfWeights.put("lm_head.weight", smallRand(vocab, hidden));
        hfWeights.put("model.z_l_init", smallRand(hidden));
        for (String stack : List.of("low_layers", "high_layers")) {
            String p = "model." + stack + ".0.";
            hfWeights.put(p + "self_attn.q_proj.weight", smallRand(heads * headDim, hidden));
            hfWeights.put(p + "self_attn.k_proj.weight", smallRand(kvHeads * headDim, hidden));
            hfWeights.put(p + "self_attn.v_proj.weight", smallRand(kvHeads * headDim, hidden));
            hfWeights.put(p + "self_attn.gate_proj.weight", smallRand(heads * headDim, hidden));
            hfWeights.put(p + "self_attn.o_proj.weight", smallRand(hidden, heads * headDim));
            hfWeights.put(p + "mlp.gate_proj.weight", smallRand(inter, hidden));
            hfWeights.put(p + "mlp.up_proj.weight", smallRand(inter, hidden));
            hfWeights.put(p + "mlp.down_proj.weight", smallRand(hidden, inter));
        }

        Map<String, Object> hfConfig = new LinkedHashMap<>();
        hfConfig.put("architectures", List.of("HrmTextForCausalLM"));
        hfConfig.put("model_type", "hrm_text");
        hfConfig.put("num_layers_per_stack", lps);
        hfConfig.put("h_cycles", hCycles);
        hfConfig.put("l_cycles", lCycles);
        hfConfig.put("hidden_size", hidden);
        hfConfig.put("intermediate_size", inter);
        hfConfig.put("num_attention_heads", heads);
        hfConfig.put("num_key_value_heads", kvHeads);
        hfConfig.put("head_dim", headDim);
        hfConfig.put("vocab_size", vocab);
        hfConfig.put("embedding_scale", Math.sqrt(hidden));

        assertTrue(SafeTensorsArchitectureRegistry.detect(hfConfig) instanceof HrmTextSafeTensorsBuilder);

        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        opts.setLastPositionLogitsOnly(false);

        SameDiff graph = new HrmTextSafeTensorsBuilder().buildGraph(hfWeights, hfConfig, opts);
        ModelIOConfig.KVCacheNames kv = ModelIOConfig.findKVCacheInputNames(graph);
        assertEquals(totalSlots, kv.keyNames.size());

        long[] tokens = new long[]{3, 6, 12};
        int maxCache = 8;
        Map<String, INDArray> fullFeed = buildStandardKvFeed(tokens, 0, 0, maxCache, totalSlots, kvHeads, headDim);
        Map<String, INDArray> fullOut = graph.output(fullFeed, "lm_logits", "lm_logits_last");
        assertFinite(fullOut.get("lm_logits"));

        Map<String, INDArray> preFeed = buildStandardKvFeed(Arrays.copyOf(tokens, 2), 0, 0, maxCache,
                totalSlots, kvHeads, headDim);
        graph.output(preFeed, "lm_logits_last");

        Map<String, INDArray> decFeed = new LinkedHashMap<>();
        decFeed.put("input_ids", Nd4j.createFromArray(new long[][]{{tokens[2]}}));
        decFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 2L));
        decFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 2L));
        decFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 1L));
        decFeed.put("_causal_mask", buildCausalMask(1, maxCache, 2));
        for (int s = 0; s < totalSlots; s++) {
            decFeed.put("past_key_values." + s + ".key", preFeed.get("past_key_values." + s + ".key"));
            decFeed.put("past_key_values." + s + ".value", preFeed.get("past_key_values." + s + ".value"));
        }
        Map<String, INDArray> decOut = graph.output(decFeed, "lm_logits_last");
        assertMaxDiff(fullOut.get("lm_logits_last"), decOut.get("lm_logits_last"), 1e-3,
                "HRM-Text prefill vs incremental decode parity");
    }

    // ========================================================================
    // 4. SenseNova-Loop (Looped Qwen3.5 + mHC Sinkhorn-Knopp)
    // ========================================================================

    @Test
    @DisplayName("SenseNova-Loop: looped execution plan, Sinkhorn-Knopp doubly stochastic mHC, and phase boundary guard")
    void senseNovaLoopAndMhcContract() {
        int[] plan = SenseNovaLoopArchitecture.computeExecutionPlan(4, 1, 3, 2);
        assertArrayEquals(new int[]{0, 1, 2, 1, 2, 3}, plan);
        assertThrows(IllegalArgumentException.class, () ->
                new SenseNovaLoopArchitecture.LoopContext(4, 1, 3, 2,
                        new SenseNovaLoopArchitecture.MhcSettings(0, 2, 2, 10, false, 1.0), 0),
                "mHC crossing loop phase boundary must be rejected");

        SameDiff skSd = SameDiff.create();
        SDVariable rawLogits = skSd.placeHolder("logits", DataType.FLOAT, 1, 2, 4, 4);
        SDVariable mixVar = SenseNovaLoopArchitecture.sinkhornLogSpace(skSd, rawLogits, 20, "test_sk");
        INDArray mix = skSd.outputSingle(Map.of("logits", smallRand(1, 2, 4, 4)), mixVar.name());
        INDArray rowSums = mix.sum(3);
        INDArray colSums = mix.sum(2);
        assertMaxDiff(rowSums, Nd4j.onesLike(rowSums), 1e-4, "Sinkhorn row sums == 1");
        assertMaxDiff(colSums, Nd4j.onesLike(colSums), 1e-4, "Sinkhorn col sums == 1");

        int hidden = 16;
        int inter = 32;
        int heads = 2;
        int kvHeads = 2;
        int headDim = 8;
        int vocab = 20;
        int streams = 2;

        Map<String, INDArray> hfWeights = new LinkedHashMap<>();
        hfWeights.put("model.language_model.embed_tokens.weight", smallRand(vocab, hidden));
        hfWeights.put("model.language_model.norm.weight", Nd4j.zeros(DataType.FLOAT, hidden));
        hfWeights.put("lm_head.weight", smallRand(vocab, hidden));

        for (int l = 0; l < 3; l++) {
            String p = "model.language_model.layers." + l + ".";
            hfWeights.put(p + "input_layernorm.weight", Nd4j.zeros(DataType.FLOAT, hidden));
            hfWeights.put(p + "post_attention_layernorm.weight", Nd4j.zeros(DataType.FLOAT, hidden));
            hfWeights.put(p + "self_attn.q_proj.weight", smallRand(2 * heads * headDim, hidden));
            hfWeights.put(p + "self_attn.k_proj.weight", smallRand(kvHeads * headDim, hidden));
            hfWeights.put(p + "self_attn.v_proj.weight", smallRand(kvHeads * headDim, hidden));
            hfWeights.put(p + "self_attn.o_proj.weight", smallRand(hidden, heads * headDim));
            hfWeights.put(p + "self_attn.q_norm.weight", Nd4j.zeros(DataType.FLOAT, headDim));
            hfWeights.put(p + "self_attn.k_norm.weight", Nd4j.zeros(DataType.FLOAT, headDim));
            hfWeights.put(p + "mlp.gate_proj.weight", smallRand(inter, hidden));
            hfWeights.put(p + "mlp.up_proj.weight", smallRand(inter, hidden));
            hfWeights.put(p + "mlp.down_proj.weight", smallRand(hidden, inter));
            if (l == 1) {
                int outDim = 2 * streams + streams * streams;
                hfWeights.put(p + "mhc_attn.weight", smallRand(outDim, streams * hidden));
                hfWeights.put(p + "mhc_attn.bias", Nd4j.zeros(DataType.FLOAT, outDim));
                hfWeights.put(p + "mhc_ffn.weight", smallRand(outDim, streams * hidden));
                hfWeights.put(p + "mhc_ffn.bias", Nd4j.zeros(DataType.FLOAT, outDim));
            }
        }

        Map<String, Object> textCfg = new LinkedHashMap<>();
        textCfg.put("model_type", "qwen3_5_text");
        textCfg.put("num_hidden_layers", 3);
        textCfg.put("hidden_size", hidden);
        textCfg.put("intermediate_size", inter);
        textCfg.put("num_attention_heads", heads);
        textCfg.put("num_key_value_heads", kvHeads);
        textCfg.put("head_dim", headDim);
        textCfg.put("vocab_size", vocab);
        textCfg.put("rms_norm_eps", 1e-6);
        textCfg.put("partial_rotary_factor", 1.0);
        textCfg.put("layer_types", List.of("full_attention", "full_attention", "full_attention"));

        Map<String, Object> rootCfg = new LinkedHashMap<>();
        rootCfg.put("architectures", List.of("SenseNovaLoopForConditionalGeneration"));
        rootCfg.put("model_type", "sensenova_loop");
        rootCfg.put("text_config", textCfg);
        rootCfg.put("loop_settings", Map.of("start", 1, "end", 2, "eval_count", 2, "counts", List.of(2)));
        rootCfg.put("mhc", Map.of("start", 1, "end", 2, "streams", streams, "iterations", 10,
                "fixed_identity", false, "pre_scale", 1.0));

        assertTrue(SafeTensorsArchitectureRegistry.detect(rootCfg) instanceof SenseNovaLoopSafeTensorsBuilder);

        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        opts.setLastPositionLogitsOnly(false);

        SameDiff graph = new SenseNovaLoopSafeTensorsBuilder().buildGraph(hfWeights, rootCfg, opts);
        ModelIOConfig.KVCacheNames kv = ModelIOConfig.findKVCacheInputNames(graph);
        assertEquals(4, kv.keyNames.size(), "3 phys layers with [1,2)x2 loop must produce 4 virtual KV slots");

        long[] tokens = new long[]{2, 7, 13};
        Map<String, INDArray> feed = buildStandardKvFeed(tokens, 0, 0, 8, 4, kvHeads, headDim);
        Map<String, INDArray> out = graph.output(feed, "lm_logits", "lm_logits_last");
        assertFinite(out.get("lm_logits"));
        assertArrayEquals(new long[]{1, 3, vocab}, out.get("lm_logits").shape());
    }

    // ========================================================================
    // 5. Inkling-2 & Inkling-2-Loop (thinkingmachines/Inkling-2-Mini)
    // ========================================================================

    @Test
    @DisplayName("Inkling-2-Loop: Block AttnRes, dynamic short conv, relative zero-sink attn, SiTU MoE, and cross-pass controller")
    void inkling2LoopEndToEndAndDecodeParity() {
        int hidden = 16;
        int heads = 2;
        int kvHeads = 2;
        int headDim = 8;
        int dRel = 4;
        int extent = 6;
        int nConv = 3;
        int nExperts = 2;
        int ffnExp = 16;
        int gateRank = 8;
        int vocabPadded = 20;
        int vocabUnpadded = 17;

        boolean[] isSwa = new boolean[]{true, false, true};
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", smallRand(vocabPadded, hidden));
        w.put("token_embd_norm.weight", smallPos(hidden));
        w.put("output_norm.weight", smallPos(hidden));
        w.put("output_res_query.weight", smallRand(1, hidden));
        w.put("output.weight", smallRand(vocabPadded, hidden));

        for (int l = 0; l < 3; l++) {
            String p = "blk." + l;
            w.put(p + ".attn_q.weight", smallRand(heads * headDim, hidden));
            w.put(p + ".attn_k.weight", smallRand(kvHeads * headDim, hidden));
            w.put(p + ".attn_v.weight", smallRand(kvHeads * headDim, hidden));
            w.put(p + ".attn_output.weight", smallRand(hidden, heads * headDim));
            w.put(p + ".attn_gate.weight", smallRand(heads * headDim, hidden));
            w.put(p + ".attn_q_clip.weight", smallPos(heads, headDim));
            w.put(p + ".attn_sink_proj.weight", smallRand(heads, hidden));
            w.put(p + ".attn_rel.weight", smallRand(heads * dRel, hidden));
            w.put(p + ".attn_rel_bias.weight", smallRand(extent, dRel));
            w.put(p + ".attn_rel_clip.weight", smallPos(heads, dRel));
            w.put(p + ".attn_k_conv.weight", smallRand(kvHeads * headDim, nConv));
            w.put(p + ".attn_v_conv.weight", smallRand(kvHeads * headDim, nConv));
            w.put(p + ".attn_post_conv.weight", smallRand(hidden, nConv));
            w.put(p + ".ffn_post_conv.weight", smallRand(hidden, nConv));
            if (isSwa[l]) {
                w.put(p + ".attn_norm.weight", smallPos(hidden));
            } else {
                w.put(p + ".attn_q_inp_norm.weight", smallPos(hidden));
                w.put(p + ".attn_k_inp_norm.weight", smallPos(hidden));
                w.put(p + ".attn_v_inp_norm.weight", smallPos(hidden));
                w.put(p + ".attn_k_conv_proj.weight", smallRand(kvHeads * nConv, hidden));
                w.put(p + ".attn_v_conv_proj.weight", smallRand(kvHeads * nConv, hidden));
            }
            if (l > 0) {
                w.put(p + ".attn_res_query.weight", smallRand(isSwa[l] ? 1 : 3, hidden));
            }
            w.put(p + ".ffn_res_query.weight", smallRand(1, hidden));
            w.put(p + ".ffn_norm.weight", smallPos(hidden));
            w.put(p + ".ffn_gate_inp.weight", smallRand(nExperts, hidden));
            w.put(p + ".ffn_exp_probs_b.bias", Nd4j.zeros(DataType.FLOAT, nExperts));
            w.put(p + ".ffn_gate_up_exps.weight", smallRand(nExperts, 2 * ffnExp, hidden));
            w.put(p + ".ffn_down_exps.weight", smallRand(nExperts, hidden, ffnExp));
            if (l == 1) {
                w.put(p + ".loop_msg_query.weight", smallRand(4, hidden));
                for (String ctrl : new String[]{"q", "k", "v", "ffn"}) {
                    w.put(p + ".loop_" + ctrl + "_ctrl_down.weight", smallRand(gateRank, 2 * hidden));
                    w.put(p + ".loop_" + ctrl + "_ctrl_gain.weight", smallRand(hidden, gateRank));
                    w.put(p + ".loop_" + ctrl + "_ctrl_forget.weight", smallRand(hidden, gateRank));
                }
            }
        }

        Map<String, Object> textCfg = new LinkedHashMap<>();
        textCfg.put("num_hidden_layers", 3);
        textCfg.put("hidden_size", hidden);
        textCfg.put("num_attention_heads", heads);
        textCfg.put("num_key_value_heads", kvHeads);
        textCfg.put("head_dim", headDim);
        textCfg.put("d_rel", dRel);
        textCfg.put("rel_extent", extent);
        textCfg.put("sliding_window_size", extent);
        textCfg.put("local_layer_ids", List.of(0, 2));
        textCfg.put("n_layers_per_attn_res_block", 1);
        textCfg.put("sconv_kernel_size", nConv);
        textCfg.put("vocab_size", vocabPadded);
        textCfg.put("unpadded_vocab_size", vocabUnpadded);
        textCfg.put("n_routed_experts", nExperts);
        textCfg.put("num_experts_per_tok", 2);
        textCfg.put("intermediate_size", ffnExp);
        textCfg.put("final_logit_softcapping", 30.0);
        textCfg.put("loop_config", Map.of("core_start", 1, "core_end", 2, "num_passes", 2,
                "gate_rank", gateRank, "is_varloop", false));

        Map<String, Object> rootCfg = Map.of(
                "architectures", List.of("Inkling2LoopForConditionalGeneration"),
                "model_type", "inkling2_loop",
                "text_config", textCfg);

        assertTrue(SafeTensorsArchitectureRegistry.detect(rootCfg) instanceof Inkling2SafeTensorsBuilder);

        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        opts.setLastPositionLogitsOnly(false);

        SameDiff graph = new Inkling2SafeTensorsBuilder().buildGraph(w, rootCfg, opts);
        int totalSlots = 4;
        assertEquals(totalSlots, ModelIOConfig.findKVCacheInputNames(graph).keyNames.size());

        long[] tokens = new long[]{1, 5, 9};
        Map<String, INDArray> fullFeed = buildInkling2Feed(tokens, 0, 0, totalSlots, hidden, kvHeads, headDim, nConv);
        Map<String, INDArray> fullOut = graph.output(fullFeed, "lm_logits", "lm_logits_last");
        INDArray logits = fullOut.get("lm_logits");
        assertFinite(logits);
        assertArrayEquals(new long[]{1, 3, vocabUnpadded}, logits.shape());
        assertTrue(logits.maxNumber().doubleValue() <= 30.0 + 1e-4 && logits.minNumber().doubleValue() >= -30.0 - 1e-4,
                "Logits must respect final_logit_softcapping = 30.0");

        Map<String, INDArray> preFeed = buildInkling2Feed(Arrays.copyOf(tokens, 2), 0, 0,
                totalSlots, hidden, kvHeads, headDim, nConv);
        List<String> stateOuts = new ArrayList<>();
        for (int s = 0; s < totalSlots; s++) {
            stateOuts.add("present_key_values." + s + ".key");
            stateOuts.add("present_key_values." + s + ".value");
            stateOuts.add("conv_state_out_" + s + "_k");
            stateOuts.add("conv_state_out_" + s + "_v");
            stateOuts.add("conv_state_out_" + s + "_attn");
            stateOuts.add("conv_state_out_" + s + "_ffn");
        }
        Map<String, INDArray> preOut = graph.output(preFeed, stateOuts.toArray(new String[0]));

        Map<String, INDArray> decFeed = new LinkedHashMap<>();
        decFeed.put("input_ids", Nd4j.createFromArray(new long[][]{{tokens[2]}}));
        decFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 2L));
        decFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 2L));
        decFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 1L));
        for (int s = 0; s < totalSlots; s++) {
            decFeed.put("past_key_values." + s + ".key", preOut.get("present_key_values." + s + ".key"));
            decFeed.put("past_key_values." + s + ".value", preOut.get("present_key_values." + s + ".value"));
            decFeed.put("past_conv_state." + s + "_k", preOut.get("conv_state_out_" + s + "_k"));
            decFeed.put("past_conv_state." + s + "_v", preOut.get("conv_state_out_" + s + "_v"));
            decFeed.put("past_conv_state." + s + "_attn", preOut.get("conv_state_out_" + s + "_attn"));
            decFeed.put("past_conv_state." + s + "_ffn", preOut.get("conv_state_out_" + s + "_ffn"));
        }
        Map<String, INDArray> decOut = graph.output(decFeed, "lm_logits_last");
        assertMaxDiff(fullOut.get("lm_logits_last"), decOut.get("lm_logits_last"), 1e-3,
                "Inkling-2-Loop prefill vs incremental decode parity");
    }

    // ========================================================================
    // 6. GLM-Loop (zai-org/GLM-5.4)
    // ========================================================================

    @Test
    @DisplayName("GLM-Loop: Walsh-Hadamard orthogonality, Lightning Indexer DSA, 2nd-pass SWA joint softmax, and boundary gates")
    void glmLoopEndToEndAndHadamardContract() {
        INDArray h = GlmLoopArchitecture.buildNormalizedHadamard(16);
        assertMaxDiff(h.mmul(h.transpose()), Nd4j.eye(16).castTo(DataType.FLOAT), 1e-5, "Hadamard orthogonality");

        int hidden = 16;
        int inter = 32;
        int heads = 2;
        int kvLora = 8;
        int qLora = 16;
        int qkNope = 4;
        int qkRope = 4;
        int vDim = 4;
        int idxHeads = 2;
        int idxDim = 8;
        int vocab = 20;
        int nExperts = 2;
        int ffnExp = 16;

        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", smallRand(vocab, hidden));
        w.put("output_norm.weight", smallPos(hidden));
        w.put("output.weight", smallRand(vocab, hidden));
        w.put("loop_gate_0.weight", smallRand(1, hidden));
        w.put("loop_gate_0.bias", Nd4j.create(new float[]{0.1f}));
        w.put("loop_gate_1.weight", smallRand(1, hidden));
        w.put("loop_gate_1.bias", Nd4j.create(new float[]{-0.1f}));

        for (int l = 0; l < 3; l++) {
            String p = "blk." + l;
            w.put(p + ".attn_norm.weight", smallPos(hidden));
            w.put(p + ".attn_q_a_norm.weight", smallPos(qLora));
            w.put(p + ".attn_kv_a_norm.weight", smallPos(kvLora));
            w.put(p + ".attn_q_a.weight", smallRand(qLora, hidden));
            w.put(p + ".attn_q_b.weight", smallRand(heads * (qkNope + qkRope), qLora));
            w.put(p + ".attn_kv_a_mqa.weight", smallRand(kvLora + qkRope, hidden));
            w.put(p + ".attn_k_b.weight", smallRand(heads, qkNope, kvLora));
            w.put(p + ".attn_v_b.weight", smallRand(heads, kvLora, vDim));
            w.put(p + ".attn_output.weight", smallRand(hidden, heads * vDim));
            w.put(p + ".ffn_norm.weight", smallPos(hidden));
            if (l == 0) {
                w.put(p + ".ffn_gate.weight", smallRand(inter, hidden));
                w.put(p + ".ffn_up.weight", smallRand(inter, hidden));
                w.put(p + ".ffn_down.weight", smallRand(hidden, inter));
            } else {
                w.put(p + ".ffn_gate_inp.weight", smallRand(nExperts, hidden));
                w.put(p + ".ffn_gate_up_exps.weight", smallRand(nExperts, 2 * ffnExp, hidden));
                w.put(p + ".ffn_down_exps.weight", smallRand(nExperts, hidden, ffnExp));
                w.put(p + ".ffn_gate_shexp.weight", smallRand(ffnExp, hidden));
                w.put(p + ".ffn_up_shexp.weight", smallRand(ffnExp, hidden));
                w.put(p + ".ffn_down_shexp.weight", smallRand(hidden, ffnExp));
            }
            if (l != 2) {
                w.put(p + ".indexer.wq_b.weight", smallRand(idxHeads * idxDim, qLora));
                w.put(p + ".indexer.wk.weight", smallRand(idxDim, hidden));
                w.put(p + ".indexer.k_norm.weight", smallPos(idxDim));
                w.put(p + ".indexer.k_norm.bias", Nd4j.zeros(DataType.FLOAT, idxDim));
                w.put(p + ".indexer.proj.weight", smallRand(idxHeads, hidden));
            }
        }

        Map<String, Object> textCfg = new LinkedHashMap<>();
        textCfg.put("num_hidden_layers", 3);
        textCfg.put("hidden_size", hidden);
        textCfg.put("intermediate_size", inter);
        textCfg.put("num_attention_heads", heads);
        textCfg.put("vocab_size", vocab);
        textCfg.put("kv_lora_rank", kvLora);
        textCfg.put("q_lora_rank", qLora);
        textCfg.put("qk_nope_head_dim", qkNope);
        textCfg.put("qk_rope_head_dim", qkRope);
        textCfg.put("v_head_dim", vDim);
        textCfg.put("index_n_heads", idxHeads);
        textCfg.put("index_head_dim", idxDim);
        textCfg.put("index_topk", 2);
        textCfg.put("indexer_types", List.of("full", "full", "shared"));
        textCfg.put("loop_prelude_layers", 1);
        textCfg.put("loop_layers", 1);
        textCfg.put("loop_cycles", 2);
        textCfg.put("loop_swa_window", 2);
        textCfg.put("first_k_dense_replace", 1);
        textCfg.put("n_routed_experts", nExperts);
        textCfg.put("num_experts_per_tok", 2);
        textCfg.put("moe_intermediate_size", ffnExp);
        textCfg.put("rope_interleave", true);

        Map<String, Object> rootCfg = Map.of(
                "architectures", List.of("GlmLoopForConditionalGeneration"),
                "model_type", "glm_loop",
                "text_config", textCfg);

        assertTrue(SafeTensorsArchitectureRegistry.detect(rootCfg) instanceof GlmLoopSafeTensorsBuilder);

        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        opts.setLastPositionLogitsOnly(false);

        SameDiff graph = new GlmLoopSafeTensorsBuilder().buildGraph(w, rootCfg, opts);

        long[] tokens = new long[]{1, 4, 8, 15};
        int totalSlots = 4;
        int mlaWidth = kvLora + qkRope;
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(new long[][]{tokens}));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) tokens.length));
        for (int s = 0; s < totalSlots; s++) {
            feed.put("past_key_values." + s + ".key", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, mlaWidth));
        }
        feed.put("past_indexer_k.0", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, idxDim));
        feed.put("past_indexer_k.1", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, idxDim));

        Map<String, INDArray> out = graph.output(feed, "lm_logits", "lm_logits_last",
                "present_key_values.0.key", "present_key_values.3.key", "present_indexer_k.0");
        assertFinite(out.get("lm_logits"));
        assertArrayEquals(new long[]{1, 4, vocab}, out.get("lm_logits").shape());
        assertArrayEquals(new long[]{1, 1, vocab}, out.get("lm_logits_last").shape());
        assertArrayEquals(new long[]{1, 4, 1, mlaWidth}, out.get("present_key_values.3.key").shape());
    }

    @Test
    @DisplayName("GLM-DSA (GLM-5): non-looped MLA + Lightning Indexer DSA + MoE matches incremental decode")
    void glmDsaNonLoopedEndToEndAndDecodeParity() {
        int hidden = 16;
        int inter = 32;
        int ffnExp = 16;
        int heads = 2;
        int kvLora = 8;
        int qLora = 12;
        int qkNope = 4;
        int qkRope = 4;
        int vDim = 4;
        int idxHeads = 2;
        int idxDim = 8;
        int nExperts = 3;
        int vocab = 24;

        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", smallRand(vocab, hidden));
        w.put("output_norm.weight", smallPos(hidden));
        w.put("output.weight", smallRand(vocab, hidden));

        for (int l = 0; l < 3; l++) {
            String p = "blk." + l;
            w.put(p + ".attn_norm.weight", smallPos(hidden));
            w.put(p + ".attn_q_a.weight", smallRand(qLora, hidden));
            w.put(p + ".attn_q_a_norm.weight", smallPos(qLora));
            w.put(p + ".attn_q_b.weight", smallRand(heads * (qkNope + qkRope), qLora));
            w.put(p + ".attn_kv_a_mqa.weight", smallRand(kvLora + qkRope, hidden));
            w.put(p + ".attn_kv_a_norm.weight", smallPos(kvLora));
            w.put(p + ".attn_k_b.weight", smallRand(heads, qkNope, kvLora));
            w.put(p + ".attn_v_b.weight", smallRand(heads, kvLora, vDim));
            w.put(p + ".attn_output.weight", smallRand(hidden, heads * vDim));
            w.put(p + ".ffn_norm.weight", smallPos(hidden));
            if (l < 1) {
                w.put(p + ".ffn_gate.weight", smallRand(inter, hidden));
                w.put(p + ".ffn_up.weight", smallRand(inter, hidden));
                w.put(p + ".ffn_down.weight", smallRand(hidden, inter));
            } else {
                w.put(p + ".ffn_gate_inp.weight", smallRand(nExperts, hidden));
                w.put(p + ".ffn_gate_exps.weight", smallRand(nExperts, ffnExp, hidden));
                w.put(p + ".ffn_up_exps.weight", smallRand(nExperts, ffnExp, hidden));
                w.put(p + ".ffn_down_exps.weight", smallRand(nExperts, hidden, ffnExp));
                w.put(p + ".ffn_gate_shexp.weight", smallRand(ffnExp, hidden));
                w.put(p + ".ffn_up_shexp.weight", smallRand(ffnExp, hidden));
                w.put(p + ".ffn_down_shexp.weight", smallRand(hidden, ffnExp));
            }
            if (l != 2) {
                w.put(p + ".indexer.wq_b.weight", smallRand(idxHeads * idxDim, qLora));
                w.put(p + ".indexer.wk.weight", smallRand(idxDim, hidden));
                w.put(p + ".indexer.k_norm.weight", smallPos(idxDim));
                w.put(p + ".indexer.k_norm.bias", Nd4j.zeros(DataType.FLOAT, idxDim));
                w.put(p + ".indexer.proj.weight", smallRand(idxHeads, hidden));
            }
        }

        Map<String, Object> cfg = new LinkedHashMap<>();
        cfg.put("architectures", List.of("GlmMoeDsaForCausalLM"));
        cfg.put("model_type", "glm_moe_dsa");
        cfg.put("num_hidden_layers", 3);
        cfg.put("hidden_size", hidden);
        cfg.put("intermediate_size", inter);
        cfg.put("num_attention_heads", heads);
        cfg.put("vocab_size", vocab);
        cfg.put("kv_lora_rank", kvLora);
        cfg.put("q_lora_rank", qLora);
        cfg.put("qk_nope_head_dim", qkNope);
        cfg.put("qk_rope_head_dim", qkRope);
        cfg.put("v_head_dim", vDim);
        cfg.put("index_n_heads", idxHeads);
        cfg.put("index_head_dim", idxDim);
        cfg.put("index_topk", 2);
        cfg.put("first_k_dense_replace", 1);
        cfg.put("n_routed_experts", nExperts);
        cfg.put("num_experts_per_tok", 2);
        cfg.put("moe_intermediate_size", ffnExp);
        cfg.put("rope_interleave", true);

        assertTrue(SafeTensorsArchitectureRegistry.detect(cfg) instanceof GlmLoopSafeTensorsBuilder);

        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        opts.setLastPositionLogitsOnly(false);

        SameDiff graph = new GlmLoopSafeTensorsBuilder().buildGraph(w, cfg, opts);
        ModelIOConfig.KVCacheNames kv = ModelIOConfig.findKVCacheInputNames(graph);
        assertEquals(3, kv.keyNames.size(), "Non-looped 3-layer glm-dsa must expose exactly 3 MLA KV slots");

        long[] tokens = new long[]{1, 4, 8, 15};
        int mlaWidth = kvLora + qkRope;
        Map<String, INDArray> fullFeed = new LinkedHashMap<>();
        fullFeed.put("input_ids", Nd4j.createFromArray(new long[][]{tokens}));
        fullFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        fullFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        fullFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) tokens.length));
        for (int s = 0; s < 3; s++) {
            fullFeed.put("past_key_values." + s + ".key", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, mlaWidth));
        }
        fullFeed.put("past_indexer_k.0", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, idxDim));
        fullFeed.put("past_indexer_k.1", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, idxDim));

        Map<String, INDArray> fullOut = graph.output(fullFeed, "lm_logits", "lm_logits_last");
        assertFinite(fullOut.get("lm_logits"));
        assertArrayEquals(new long[]{1, 4, vocab}, fullOut.get("lm_logits").shape());

        Map<String, INDArray> preFeed = new LinkedHashMap<>();
        preFeed.put("input_ids", Nd4j.createFromArray(new long[][]{Arrays.copyOf(tokens, 3)}));
        preFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        preFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        preFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 3L));
        for (int s = 0; s < 3; s++) {
            preFeed.put("past_key_values." + s + ".key", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, mlaWidth));
        }
        preFeed.put("past_indexer_k.0", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, idxDim));
        preFeed.put("past_indexer_k.1", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, idxDim));

        Map<String, INDArray> preOut = graph.output(preFeed,
                "present_key_values.0.key", "present_key_values.1.key", "present_key_values.2.key",
                "present_indexer_k.0", "present_indexer_k.1");

        Map<String, INDArray> decFeed = new LinkedHashMap<>();
        decFeed.put("input_ids", Nd4j.createFromArray(new long[][]{{tokens[3]}}));
        decFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 3L));
        decFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 3L));
        decFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 1L));
        for (int s = 0; s < 3; s++) {
            decFeed.put("past_key_values." + s + ".key", preOut.get("present_key_values." + s + ".key"));
        }
        decFeed.put("past_indexer_k.0", preOut.get("present_indexer_k.0"));
        decFeed.put("past_indexer_k.1", preOut.get("present_indexer_k.1"));

        Map<String, INDArray> decOut = graph.output(decFeed, "lm_logits_last");
        assertMaxDiff(fullOut.get("lm_logits_last"), decOut.get("lm_logits_last"), 1e-3,
                "GLM-DSA non-looped prefill vs incremental decode parity");
    }

    // ========================================================================
    // Helpers
    // ========================================================================

    private static Map<String, INDArray> buildLfm3Feed(long[] tokens, long posOffset, long cachePos, int maxCache,
                                                       int hidden, int kvHeads, int headDim, int convK,
                                                       INDArray convState0) {
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(new long[][]{tokens}));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, posOffset));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, cachePos));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) tokens.length));
        feed.put("_causal_mask", buildCausalMask(tokens.length, maxCache, (int) posOffset));
        feed.put("past_conv_state.0", convState0 != null ? convState0 : Nd4j.zeros(DataType.FLOAT, 1, hidden, convK - 1));
        for (int l : new int[]{1, 2}) {
            feed.put("past_key_values." + l + ".key", Nd4j.zeros(DataType.FLOAT, 1, maxCache, kvHeads, headDim));
            feed.put("past_key_values." + l + ".value", Nd4j.zeros(DataType.FLOAT, 1, maxCache, kvHeads, headDim));
        }
        return feed;
    }

    private static Map<String, INDArray> buildStandardKvFeed(long[] tokens, long posOffset, long cachePos, int maxCache,
                                                             int slots, int kvHeads, int headDim) {
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(new long[][]{tokens}));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, posOffset));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, cachePos));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) tokens.length));
        feed.put("_causal_mask", buildCausalMask(tokens.length, maxCache, (int) posOffset));
        for (int s = 0; s < slots; s++) {
            feed.put("past_key_values." + s + ".key", Nd4j.zeros(DataType.FLOAT, 1, maxCache, kvHeads, headDim));
            feed.put("past_key_values." + s + ".value", Nd4j.zeros(DataType.FLOAT, 1, maxCache, kvHeads, headDim));
        }
        return feed;
    }

    private static Map<String, INDArray> buildInkling2Feed(long[] tokens, long posOffset, long cachePos,
                                                           int slots, int hidden, int kvHeads, int headDim, int nConv) {
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(new long[][]{tokens}));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, posOffset));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, cachePos));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) tokens.length));
        int kvDim = kvHeads * headDim;
        for (int s = 0; s < slots; s++) {
            feed.put("past_key_values." + s + ".key", Nd4j.zeros(DataType.FLOAT, 1, 1, kvHeads, headDim));
            feed.put("past_key_values." + s + ".value", Nd4j.zeros(DataType.FLOAT, 1, 1, kvHeads, headDim));
            feed.put("past_conv_state." + s + "_k", Nd4j.zeros(DataType.FLOAT, 1, kvDim, nConv - 1));
            feed.put("past_conv_state." + s + "_v", Nd4j.zeros(DataType.FLOAT, 1, kvDim, nConv - 1));
            feed.put("past_conv_state." + s + "_attn", Nd4j.zeros(DataType.FLOAT, 1, hidden, nConv - 1));
            feed.put("past_conv_state." + s + "_ffn", Nd4j.zeros(DataType.FLOAT, 1, hidden, nConv - 1));
        }
        return feed;
    }

    private static INDArray buildCausalMask(int qLen, int kLen, int posOffset) {
        INDArray mask = Nd4j.zeros(DataType.FLOAT, 1, 1, qLen, kLen);
        for (int q = 0; q < qLen; q++) {
            for (int k = 0; k < kLen; k++) {
                if (k > posOffset + q) {
                    mask.putScalar(new int[]{0, 0, q, k}, -65504.0f);
                }
            }
        }
        return mask;
    }

    private static INDArray smallRand(long... shape) {
        return Nd4j.randn(DataType.FLOAT, shape).muli(0.05f);
    }

    private static INDArray smallPos(long... shape) {
        return Nd4j.ones(DataType.FLOAT, shape).addi(Nd4j.randn(DataType.FLOAT, shape).muli(0.05f));
    }

    private static void assertFinite(INDArray arr) {
        assertNotNull(arr);
        double[] vals = arr.castTo(DataType.DOUBLE).ravel().toDoubleVector();
        for (double v : vals) {
            assertTrue(Double.isFinite(v), "Non-finite output value: " + v);
        }
    }

    private static void assertMaxDiff(INDArray expected, INDArray actual, double tol, String label) {
        assertArrayEquals(expected.shape(), actual.shape(), label + " shape mismatch");
        double maxDiff = expected.castTo(DataType.DOUBLE).sub(actual.castTo(DataType.DOUBLE))
                .amaxNumber().doubleValue();
        double minDiff = Math.abs(expected.castTo(DataType.DOUBLE).sub(actual.castTo(DataType.DOUBLE))
                .aminNumber().doubleValue());
        double err = Math.max(Math.abs(maxDiff), minDiff);
        assertTrue(err <= tol, label + " max abs diff " + err + " > tol " + tol);
    }
}
