/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.nd4j.ggml.architecture;

import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Piece tests for the gated-delta head-order facts the qwen-gdn-fixes unit landed
 * (LLaMAArchitecture, same package for the package-private gathers). The two gathers are the
 * whole semantics of the value-head orders and the fused {@code ssm_ba} row split: a grouped
 * GGUF's value head h reads stored row h (identity), a tiled GGUF's stored position
 * {@code k + r * n_k} holds grouped head {@code k * g + r}, and the fused {@code ssm_ba} holds
 * grouped head {@code k * g + r}'s beta at row {@code k * 2g + r} and its alpha at row
 * {@code k * 2g + g + r}.
 *
 * <p>The unequal-head validations (a GROUPED declaration whose value-head count is not a
 * multiple of the key-head count, a TILED declaration on an equal-head model) live in
 * {@code buildGDNAttention}'s own argument checks and fire at graph build. The full-model
 * comparison is the GgufReferenceLogitsTest rows this unit's report lists (qwen3 / qwen35 /
 * qwen against {@code llamacpp_reference_logits.py}), post-build.
 */
class GdnHeadOrderPieceTest {

    /** Equal heads: the tiled and grouped orders coincide (identity). */
    @Test
    void groupedOrderIsTheIdentity() {
        // Equal heads: tiled-to-grouped is the identity.
        assertArrayEquals(identity(4), LLaMAArchitecture.tiledToGroupedHeadGather(4, 4));
        // 16 key / 32 value heads (g = 2): grouped head k*2+r reads tiled stored position k + r*16.
        int[] expected = new int[32];
        for (int h = 0; h < 32; h++) {
            expected[h] = (h / 2) + (h % 2) * 16;
        }
        assertArrayEquals(expected, LLaMAArchitecture.tiledToGroupedHeadGather(32, 16));
    }

    /** TILED: stored position k + r * n_k holds grouped head k * g + r. */
    @Test
    void tiledOrderReordersIntoTheGroupedHeads() {
        // 4 key / 8 value heads (g = 2): grouped [k0r0, k0r1, k1r0, k1r1, k2r0, k2r1, k3r0, k3r1]
        // reads tiled positions [0, 4, 1, 5, 2, 6, 3, 7].
        assertArrayEquals(new int[] {0, 4, 1, 5, 2, 6, 3, 7},
                LLaMAArchitecture.tiledToGroupedHeadGather(8, 4));
        // 2 key / 6 value heads (g = 3): grouped [k0r0, k0r1, k0r2, k1r0, k1r1, k1r2]
        // reads tiled positions [0, 2, 4, 1, 3, 5].
        assertArrayEquals(new int[] {0, 2, 4, 1, 3, 5},
                LLaMAArchitecture.tiledToGroupedHeadGather(6, 2));
    }

    /** The fused ssm_ba split: beta rows first half of each key head's 2g-row block, alpha second. */
    @Test
    void ssmBaRowsSplitBetaAndAlphaPerKeyHead() {
        // 4 key / 8 value heads (g = 2): grouped head k*2+r reads beta row k*4+r and
        // alpha row k*4+2+r.
        assertArrayEquals(new int[] {0, 1, 4, 5, 8, 9, 12, 13},
                LLaMAArchitecture.ssmBaRowGather(8, 4, false));
        assertArrayEquals(new int[] {2, 3, 6, 7, 10, 11, 14, 15},
                LLaMAArchitecture.ssmBaRowGather(8, 4, true));
        // 2 key / 6 value heads (g = 3): beta rows k*6+r, alpha rows k*6+3+r.
        assertArrayEquals(new int[] {0, 1, 2, 6, 7, 8},
                LLaMAArchitecture.ssmBaRowGather(6, 2, false));
        assertArrayEquals(new int[] {3, 4, 5, 9, 10, 11},
                LLaMAArchitecture.ssmBaRowGather(6, 2, true));
    }

    /** The two splits disagree (a beta row is never an alpha row), so mixing them up is observable. */
    @Test
    void betaAndAlphaSplitsAreDisjoint() {
        int[] beta = LLaMAArchitecture.ssmBaRowGather(8, 4, false);
        int[] alpha = LLaMAArchitecture.ssmBaRowGather(8, 4, true);
        for (int b : beta) {
            for (int a : alpha) {
                assertTrue(b != a, "beta row " + b + " collides with alpha row " + a);
            }
        }
    }

    /** groupedToTiledHeadGather is the exact inverse of tiledToGroupedHeadGather for every geometry. */
    @Test
    void groupedToTiledIsExactInverseOfTiledToGrouped() {
        int[][] geometries = new int[][] {{4, 4}, {8, 4}, {6, 2}, {32, 16}};
        for (int[] geom : geometries) {
            int valueHeads = geom[0];
            int keyHeads = geom[1];
            int[] t2g = LLaMAArchitecture.tiledToGroupedHeadGather(valueHeads, keyHeads);
            int[] g2t = LLaMAArchitecture.groupedToTiledHeadGather(valueHeads, keyHeads);
            int[] composed1 = new int[valueHeads];
            int[] composed2 = new int[valueHeads];
            for (int h = 0; h < valueHeads; h++) {
                composed1[h] = g2t[t2g[h]];
                composed2[h] = t2g[g2t[h]];
            }
            assertArrayEquals(identity(valueHeads), composed1,
                    "g2t(t2g) must be identity for (" + valueHeads + ", " + keyHeads + ")");
            assertArrayEquals(identity(valueHeads), composed2,
                    "t2g(g2t) must be identity for (" + valueHeads + ", " + keyHeads + ")");
        }
        assertArrayEquals(new int[] {0, 2, 4, 6, 1, 3, 5, 7},
                LLaMAArchitecture.groupedToTiledHeadGather(8, 4));
    }

    /**
     * Dense qwen35 GGUFs with unequal key/value heads (e.g. Qwen3.5-4B: 16 key / 32 value) must
     * declare TILED value heads; equal-head qwen35 (e.g. 0.8B: 16 / 16) stays GROUPED.
     */
    @Test
    void denseQwen35MetadataDeclaresTiledWhenHeadsDiffer() {
        LLaMAArchitecture arch = new LLaMAArchitecture();

        GGMLMetadata qwen35FourB = GGMLMetadata.builder()
                .architecture("qwen35")
                .numLayers(32)
                .hiddenSize(2560)
                .intermediateSize(9216)
                .numAttentionHeads(16)
                .numKVHeads(4)
                .attentionKeyLength(256)
                .vocabSize(248320)
                .contextLength(262144)
                .fullAttentionInterval(4)
                .ssmGroupCount(16)
                .ssmTimeStepRank(32)
                .build();
        ArchitectureConfig fourBCfg = arch.getConfig(qwen35FourB);
        assertEquals(ArchitectureConfig.GDN_V_HEADS_TILED, fourBCfg.getGdnValueHeadOrder(),
                "Dense qwen35 with 16 key / 32 value heads must declare GDN_V_HEADS_TILED");

        GGMLMetadata qwen35Small = GGMLMetadata.builder()
                .architecture("qwen35")
                .numLayers(24)
                .hiddenSize(1024)
                .intermediateSize(3584)
                .numAttentionHeads(8)
                .numKVHeads(2)
                .attentionKeyLength(256)
                .vocabSize(248320)
                .contextLength(262144)
                .fullAttentionInterval(4)
                .ssmGroupCount(16)
                .ssmTimeStepRank(16)
                .build();
        ArchitectureConfig smallCfg = arch.getConfig(qwen35Small);
        assertEquals(0, smallCfg.getGdnValueHeadOrder(),
                "Equal-head dense qwen35 does not need TILED head gathers");
    }

    /**
     * End-to-end 1-layer GDN parity: permuting every value-side weight (including V rows of
     * attn_qkv/ssm_conv1d, attn_gate, ssm_beta, ssm_alpha, ssm_a, ssm_dt.bias, and the input
     * columns of ssm_out) from GROUPED to TILED order must produce identical lm_logits when
     * built with GDN_V_HEADS_TILED vs the original weights built with GDN_V_HEADS_GROUPED.
     */
    @Test
    void tiledGdnGraphMatchesPermutedGroupedGraph() {
        Nd4j.getRandom().setSeed(12345L);
        final int vocab = 16;
        final int hidden = 8;
        final int intermediate = 8;
        final int keyHeads = 2;
        final int valueHeads = 4;
        final int headDim = 4;
        final int qkDim = keyHeads * headDim;
        final int vDim = valueHeads * headDim;
        final int qkvDim = 2 * qkDim + vDim;
        final int convKernel = 4;
        final int seqLen = 3;

        Map<String, INDArray> groupedWeights = new HashMap<>();
        INDArray embd = Nd4j.randn(DataType.FLOAT, vocab, hidden).muli(0.25f);
        INDArray outNorm = Nd4j.ones(DataType.FLOAT, hidden);
        INDArray attnNorm = Nd4j.ones(DataType.FLOAT, hidden);
        INDArray postNorm = Nd4j.ones(DataType.FLOAT, hidden);
        INDArray qkvW = Nd4j.randn(DataType.FLOAT, qkvDim, hidden).muli(0.25f);
        INDArray gateW = Nd4j.randn(DataType.FLOAT, vDim, hidden).muli(0.25f);
        INDArray convW = Nd4j.randn(DataType.FLOAT, qkvDim, convKernel).muli(0.25f);
        INDArray ssmA = Nd4j.createFromArray(new float[] {-0.15f, -0.35f, -0.05f, -0.25f});
        INDArray alphaW = Nd4j.randn(DataType.FLOAT, valueHeads, hidden).muli(0.25f);
        INDArray betaW = Nd4j.randn(DataType.FLOAT, valueHeads, hidden).muli(0.25f);
        INDArray dtBias = Nd4j.createFromArray(new float[] {-1.2f, 0.8f, 2.5f, -0.4f});
        INDArray ssmNorm = Nd4j.createFromArray(new float[] {0.9f, 1.1f, 0.95f, 1.05f});
        INDArray ssmOutW = Nd4j.randn(DataType.FLOAT, hidden, vDim).muli(0.25f);
        INDArray ffnGate = Nd4j.randn(DataType.FLOAT, intermediate, hidden).muli(0.2f);
        INDArray ffnUp = Nd4j.randn(DataType.FLOAT, intermediate, hidden).muli(0.2f);
        INDArray ffnDown = Nd4j.randn(DataType.FLOAT, hidden, intermediate).muli(0.2f);

        groupedWeights.put("token_embd.weight", embd.dup());
        groupedWeights.put("output_norm.weight", outNorm.dup());
        groupedWeights.put("blk.0.attn_norm.weight", attnNorm.dup());
        groupedWeights.put("blk.0.post_attention_norm.weight", postNorm.dup());
        groupedWeights.put("blk.0.attn_qkv.weight", qkvW.dup());
        groupedWeights.put("blk.0.attn_gate.weight", gateW.dup());
        groupedWeights.put("blk.0.ssm_conv1d.weight", convW.dup());
        groupedWeights.put("blk.0.ssm_a", ssmA.dup());
        groupedWeights.put("blk.0.ssm_alpha.weight", alphaW.dup());
        groupedWeights.put("blk.0.ssm_beta.weight", betaW.dup());
        groupedWeights.put("blk.0.ssm_dt.bias", dtBias.dup());
        groupedWeights.put("blk.0.ssm_norm.weight", ssmNorm.dup());
        groupedWeights.put("blk.0.ssm_out.weight", ssmOutW.dup());
        groupedWeights.put("blk.0.ffn_gate.weight", ffnGate.dup());
        groupedWeights.put("blk.0.ffn_up.weight", ffnUp.dup());
        groupedWeights.put("blk.0.ffn_down.weight", ffnDown.dup());

        // Permute all value-side tensors from GROUPED order into TILED GGUF order:
        // tiled position t stores grouped head g2t[t].
        int[] g2t = LLaMAArchitecture.groupedToTiledHeadGather(valueHeads, keyHeads);
        Map<String, INDArray> tiledWeights = new HashMap<>();
        tiledWeights.put("token_embd.weight", embd.dup());
        tiledWeights.put("output_norm.weight", outNorm.dup());
        tiledWeights.put("blk.0.attn_norm.weight", attnNorm.dup());
        tiledWeights.put("blk.0.post_attention_norm.weight", postNorm.dup());
        tiledWeights.put("blk.0.attn_qkv.weight", permuteVSliceRows(qkvW, 2 * qkDim, valueHeads, headDim, g2t));
        tiledWeights.put("blk.0.attn_gate.weight", permuteHeadRows(gateW, valueHeads, headDim, g2t));
        tiledWeights.put("blk.0.ssm_conv1d.weight", permuteVSliceRows(convW, 2 * qkDim, valueHeads, headDim, g2t));
        tiledWeights.put("blk.0.ssm_a", permuteVector(ssmA, g2t));
        tiledWeights.put("blk.0.ssm_alpha.weight", permuteHeadRows(alphaW, valueHeads, 1, g2t));
        tiledWeights.put("blk.0.ssm_beta.weight", permuteHeadRows(betaW, valueHeads, 1, g2t));
        tiledWeights.put("blk.0.ssm_dt.bias", permuteVector(dtBias, g2t));
        tiledWeights.put("blk.0.ssm_norm.weight", ssmNorm.dup());
        tiledWeights.put("blk.0.ssm_out.weight", permuteHeadCols(ssmOutW, valueHeads, headDim, g2t));
        tiledWeights.put("blk.0.ffn_gate.weight", ffnGate.dup());
        tiledWeights.put("blk.0.ffn_up.weight", ffnUp.dup());
        tiledWeights.put("blk.0.ffn_down.weight", ffnDown.dup());

        ArchitectureConfig groupedCfg = ArchitectureConfig.builder()
                .numLayers(1)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(2)
                .numKVHeads(2)
                .headDim(headDim)
                .vocabSize(vocab)
                .contextLength(32)
                .fullAttentionInterval(4)
                .ssmGroupCount(keyHeads)
                .gdnValueHeadOrder(ArchitectureConfig.GDN_V_HEADS_GROUPED)
                .exportRecurrentStatePrefixes(false)
                .inPlaceRecurrentStateCommit(false)
                .build();

        ArchitectureConfig tiledCfg = ArchitectureConfig.builder()
                .numLayers(1)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(2)
                .numKVHeads(2)
                .headDim(headDim)
                .vocabSize(vocab)
                .contextLength(32)
                .fullAttentionInterval(4)
                .ssmGroupCount(keyHeads)
                .gdnValueHeadOrder(ArchitectureConfig.GDN_V_HEADS_TILED)
                .exportRecurrentStatePrefixes(false)
                .inPlaceRecurrentStateCommit(false)
                .build();

        ConversionOptions opts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .build();

        LLaMAArchitecture arch = new LLaMAArchitecture();
        SameDiff groupedSd = arch.buildGraph(groupedCfg, groupedWeights, opts);
        SameDiff tiledSd = arch.buildGraph(tiledCfg, tiledWeights, opts);

        assertNotNull(tiledSd.getVariable("gdn_v_gather_0"));
        assertNotNull(tiledSd.getVariable("gdn_out_ungather_0"));

        INDArray inputIds = Nd4j.createFromArray(new long[][] {{1L, 5L, 11L}});
        Map<String, INDArray> ph = new HashMap<>();
        ph.put("input_ids", inputIds);
        ph.put("position_offset", Nd4j.scalar(0L));
        ph.put("cache_position", Nd4j.scalar(0L));
        ph.put("actual_sequence_length", Nd4j.scalar((long) seqLen));
        ph.put("past_gdn_state.0", Nd4j.zeros(DataType.FLOAT, 1, valueHeads, headDim, headDim));
        ph.put("past_conv_state.0", Nd4j.zeros(DataType.FLOAT, 1, qkvDim, convKernel - 1));

        INDArray groupedLogits = groupedSd.output(ph, "lm_logits").get("lm_logits");
        INDArray tiledLogits = tiledSd.output(ph, "lm_logits").get("lm_logits");
        double maxDiff = Transforms.abs(groupedLogits.sub(tiledLogits)).maxNumber().doubleValue();
        assertTrue(maxDiff < 1e-4,
                "TILED GDN graph must match permuted GROUPED graph (including ssm_out un-gather); maxDiff=" + maxDiff);
    }

    /**
     * Real-model verification for dense Qwen3.5-4B (16 key heads / 32 value heads).
     * Gated on {@code -Dqwen35.4b.gguf.path} and {@code -Dqwen35.4b.tokenizer.path}.
     */
    @Test
    void qwen35FourBillionGgufGeneratesCoherentAnswers() throws Exception {
        String ggufProp = System.getProperty("qwen35.4b.gguf.path");
        String tokProp = System.getProperty("qwen35.4b.tokenizer.path");
        Assumptions.assumeTrue(ggufProp != null && !ggufProp.isBlank() && Files.isRegularFile(Paths.get(ggufProp)),
                "Set -Dqwen35.4b.gguf.path to run real Qwen3.5-4B verification");
        Assumptions.assumeTrue(tokProp != null && !tokProp.isBlank() && Files.isRegularFile(Paths.get(tokProp)),
                "Set -Dqwen35.4b.tokenizer.path to run real Qwen3.5-4B verification");

        Path ggufPath = Paths.get(ggufProp);
        Path tokPath = Paths.get(tokProp);
        ConversionOptions options = ConversionOptions.runtimeQuantizedMatmul();
        SameDiff sd = GGMLModelImport.importModel(ggufPath.toFile(), options);
        assertNotNull(sd.getVariable("gdn_v_gather_0"),
                "Qwen3.5-4B GGUF must emit TILED input gathers");
        assertNotNull(sd.getVariable("gdn_out_ungather_0"),
                "Qwen3.5-4B GGUF must emit TILED output un-gathers before ssm_out");

        HuggingFaceTokenizer tokenizer = HuggingFaceTokenizer.fromFile(tokPath.toString());
        GenerationPipelineConfig pipeCfg = GenerationPipelineConfig.builder()
                .decoder(sd)
                .tokenizer(tokenizer)
                .maxNewTokens(24)
                .maxKvCacheLength(256)
                .samplingConfig(SamplingConfig.greedy())
                .build();
        try (GenerationPipeline pipeline = GenerationPipeline.create(pipeCfg)) {
            String mathPrompt = "<|im_start|>user\nWhat is 2+2? Answer in one word.<|im_end|>\n"
                    + "<|im_start|>assistant\n<think>\n\n</think>\n\n";
            GenerationResult mathRes = pipeline.generate(mathPrompt, 16);
            String mathAnswer = mathRes.getText() == null ? "" : mathRes.getText().trim();
            assertTrue(mathAnswer.toLowerCase(Locale.ROOT).contains("four") || mathAnswer.contains("4"),
                    "Expected 'Four' or '4' for 2+2, got: " + mathAnswer);

            String capPrompt = "<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n"
                    + "<|im_start|>assistant\n<think>\n\n</think>\n\n";
            GenerationResult capRes = pipeline.generate(capPrompt, 16);
            String capAnswer = capRes.getText() == null ? "" : capRes.getText().trim();
            assertTrue(capAnswer.toLowerCase(Locale.ROOT).contains("paris"),
                    "Expected 'Paris' for capital of France, got: " + capAnswer);
        }
    }

    private static INDArray permuteVector(INDArray vec, int[] gather) {
        INDArray out = Nd4j.create(vec.dataType(), vec.shape());
        for (int t = 0; t < gather.length; t++) {
            out.putScalar(t, vec.getFloat(gather[t]));
        }
        return out;
    }

    private static INDArray permuteHeadRows(INDArray mat, int heads, int headDim, int[] gather) {
        INDArray out = Nd4j.create(mat.dataType(), mat.shape());
        for (int t = 0; t < heads; t++) {
            int src = gather[t];
            out.get(NDArrayIndex.interval(t * headDim, (t + 1) * headDim), NDArrayIndex.all())
                    .assign(mat.get(NDArrayIndex.interval(src * headDim, (src + 1) * headDim), NDArrayIndex.all()));
        }
        return out;
    }

    private static INDArray permuteVSliceRows(INDArray mat, int vOffset, int heads, int headDim, int[] gather) {
        INDArray out = mat.dup();
        for (int t = 0; t < heads; t++) {
            int src = gather[t];
            out.get(NDArrayIndex.interval(vOffset + t * headDim, vOffset + (t + 1) * headDim), NDArrayIndex.all())
                    .assign(mat.get(NDArrayIndex.interval(vOffset + src * headDim, vOffset + (src + 1) * headDim),
                            NDArrayIndex.all()));
        }
        return out;
    }

    private static INDArray permuteHeadCols(INDArray mat, int heads, int headDim, int[] gather) {
        INDArray out = Nd4j.create(mat.dataType(), mat.shape());
        for (int t = 0; t < heads; t++) {
            int src = gather[t];
            out.get(NDArrayIndex.all(), NDArrayIndex.interval(t * headDim, (t + 1) * headDim))
                    .assign(mat.get(NDArrayIndex.all(), NDArrayIndex.interval(src * headDim, (src + 1) * headDim)));
        }
        return out;
    }

    private static int[] identity(int n) {
        int[] ids = new int[n];
        for (int i = 0; i < n; i++) ids[i] = i;
        return ids;
    }
}
