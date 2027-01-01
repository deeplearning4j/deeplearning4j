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

import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsExternalMtpHeadProvider;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.ExternalMtpHeadProvider.InjectionResult;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.DFlash2GraphBuilder;
import org.nd4j.ggml.architecture.GgufExternalMtpHeadProvider;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies DSpark (arXiv:2607.05147) semi-autoregressive Markov bigram refinement and scalar
 * confidence early-exit head support across {@link DFlash2GraphBuilder},
 * {@link GgufExternalMtpHeadProvider}, {@link SafeTensorsExternalMtpHeadProvider}, and
 * {@link DFlash2SessionState} (matching {@code openbmb/MiniCPM-o-5_5-VL-only-DSpark-gguf} and
 * {@code llama.cpp/src/models/dspark.cpp}).
 */
@DisplayName("DSpark Markov bigram & confidence early-exit draft head")
public class DSparkDraftHeadTest {

    @BeforeEach
    void seed() {
        Nd4j.getRandom().setSeed(260705147L);
    }

    @Test
    @DisplayName("GGUF & SafeTensors providers detect MiniCPM-o 5.5 DSpark metadata and translate keys")
    void testDSparkMetadataDetectionAndNormalization() {
        Map<String, Object> rawMeta = new LinkedHashMap<>();
        rawMeta.put("dflash.block_size", 15);
        rawMeta.put("dflash.target_layers", List.of(3, 11, 19, 27, 35));
        rawMeta.put("dflash.has_confidence_head", Boolean.TRUE);
        rawMeta.put("dflash.sample_from_anchor", Boolean.TRUE);
        rawMeta.put("dflash.rope.dimension_sections", List.of(128, 0, 0, 0));

        GGMLMetadata meta = GGMLMetadata.builder()
                .architecture("dflash")
                .numLayers(5)
                .hiddenSize(2048)
                .numAttentionHeads(8)
                .numKVHeads(2)
                .attentionKeyLength(256)
                .ropeFreqBase(10_000_000.0f)
                .layerNormEpsilon(1e-6f)
                .rawMetadata(rawMeta)
                .build();

        Map<String, INDArray> rawGgufWeights = new LinkedHashMap<>();
        rawGgufWeights.put("fc.weight", Nd4j.zeros(DataType.FLOAT, 4, 8));
        rawGgufWeights.put("enc.output_norm.weight", Nd4j.ones(DataType.FLOAT, 4));
        rawGgufWeights.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, 4));
        rawGgufWeights.put("blk.0.attn_norm.weight", Nd4j.ones(DataType.FLOAT, 4));
        rawGgufWeights.put("blk.0.attn_q.weight", Nd4j.zeros(DataType.FLOAT, 4, 4));
        rawGgufWeights.put("blk.0.attn_k.weight", Nd4j.zeros(DataType.FLOAT, 4, 4));
        rawGgufWeights.put("blk.0.attn_v.weight", Nd4j.zeros(DataType.FLOAT, 4, 4));
        rawGgufWeights.put("blk.0.attn_output.weight", Nd4j.zeros(DataType.FLOAT, 4, 4));
        rawGgufWeights.put("blk.0.attn_q_norm.weight", Nd4j.ones(DataType.FLOAT, 4));
        rawGgufWeights.put("blk.0.attn_k_norm.weight", Nd4j.ones(DataType.FLOAT, 4));
        rawGgufWeights.put("blk.0.ffn_norm.weight", Nd4j.ones(DataType.FLOAT, 4));
        rawGgufWeights.put("blk.0.ffn_gate.weight", Nd4j.zeros(DataType.FLOAT, 8, 4));
        rawGgufWeights.put("blk.0.ffn_up.weight", Nd4j.zeros(DataType.FLOAT, 8, 4));
        rawGgufWeights.put("blk.0.ffn_down.weight", Nd4j.zeros(DataType.FLOAT, 4, 8));
        rawGgufWeights.put("markov_w1.weight", Nd4j.zeros(DataType.FLOAT, 16, 4));
        rawGgufWeights.put("markov_w2.weight", Nd4j.zeros(DataType.FLOAT, 16, 4));
        rawGgufWeights.put("conf_proj.weight", Nd4j.zeros(DataType.FLOAT, 1, 8));
        rawGgufWeights.put("conf_proj.bias", Nd4j.zeros(DataType.FLOAT, 1));

        assertTrue(GgufExternalMtpHeadProvider.isDFlashOrDSparkGguf(meta, rawGgufWeights));

        Map<String, Object> parsedCfg = GgufExternalMtpHeadProvider.buildDFlashConfigFromGguf(meta, rawGgufWeights);
        assertEquals(15, parsedCfg.get("block_size"));
        assertEquals(Boolean.TRUE, parsedCfg.get("enable_confidence_head"));
        assertEquals(Boolean.TRUE, parsedCfg.get("sample_from_anchor"));
        assertEquals(256, parsedCfg.get("rope_dim"));
        @SuppressWarnings("unchecked")
        Map<String, Object> dc = (Map<String, Object>) parsedCfg.get("dflash_config");
        assertEquals(List.of(3, 11, 19, 27, 35), dc.get("target_layer_ids"));

        Map<String, INDArray> normWeights = GgufExternalMtpHeadProvider.normalizeGgufDFlashWeights(rawGgufWeights);
        assertTrue(normWeights.containsKey("hidden_norm.weight"));
        assertTrue(normWeights.containsKey("norm.weight"));
        assertTrue(normWeights.containsKey("layers.0.self_attn.q_proj.weight"));
        assertTrue(normWeights.containsKey("layers.0.mlp.gate_proj.weight"));
        assertTrue(normWeights.containsKey("markov_w1.weight"));
        assertTrue(normWeights.containsKey("markov_w2.weight"));
        assertTrue(normWeights.containsKey("conf_proj.weight"));

        // SafeTensors detection for openbmb/MiniCPM-o-5_5-VL-only-DSpark
        Map<String, Object> stCfg = Map.of("architectures", List.of("Qwen3DSparkModel"), "model_type", "qwen3");
        assertTrue(SafeTensorsExternalMtpHeadProvider.isDFlash2Checkpoint(Map.of(), stCfg));
        assertTrue(SafeTensorsExternalMtpHeadProvider.isDFlash2Checkpoint(
                Map.of("markov_w1.weight", Nd4j.zeros(DataType.FLOAT, 16, 4)), Map.of()));
    }

    @Test
    @DisplayName("DSpark Markov bigram chain & scalar confidence head match reference math bit-accurately")
    void testDSparkMarkovAndConfidenceParity() {
        int V = 16, D = 8, H = 2, KV = 1, HD = 4, inter = 16;
        int blockSize = 4, rank = 4, maskTokenId = 15, kvCap = 12;

        SameDiff target = buildMinimalTargetDecoder(V, D);
        Map<String, INDArray> weights = buildCompactDSparkWeights(V, D, H, KV, HD, inter, rank, true);
        Map<String, Object> cfg = buildCompactDSparkConfig(D, H, KV, HD, blockSize, maskTokenId, rank, true, true);

        InjectionResult res = DFlash2GraphBuilder.inject(target, weights, cfg);
        assertEquals(DFlash2GraphBuilder.FORMAT_DSPARK, res.getFormat());
        assertTrue(target.hasVariable(DFlash2GraphBuilder.DFLASH_DRAFT_CONFIDENCE_OUT));
        assertTrue(target.hasVariable(DFlash2GraphBuilder.DFLASH_DRAFT_REFINED_LOGITS_OUT));

        long[] meta = DFlash2SessionState.readMeta(target);
        assertEquals(blockSize, meta[0]);
        assertEquals(maskTokenId, meta[1]);
        assertEquals(1L, meta[6], "isDspark flag must be 1");
        assertEquals(1L, meta[7], "hasConfidenceHead flag must be 1");
        assertEquals(1L, meta[8], "sampleFromAnchor flag must be 1");
        assertEquals(rank, meta[9], "markovRank must be stored in dflash_meta");

        // Run draft subgraph and capture base logits, tail hidden states, refined logits, confidence, and draft IDs
        long anchorId = 3L;
        Map<String, INDArray> feed = buildDraftFeed(blockSize, anchorId, maskTokenId, kvCap, KV, HD);
        Map<String, INDArray> out = target.output(feed,
                "dflash_tail_hidden",
                DFlash2GraphBuilder.DFLASH_DRAFT_LOGITS_NAME,
                DFlash2GraphBuilder.DFLASH_DRAFT_REFINED_LOGITS_OUT,
                DFlash2GraphBuilder.DFLASH_DRAFT_CONFIDENCE_OUT,
                DFlash2GraphBuilder.DFLASH_DRAFT_IDS_OUT);

        INDArray tailHidden = out.get("dflash_tail_hidden"); // [1, blockSize, D]
        INDArray baseLogits = out.get(DFlash2GraphBuilder.DFLASH_DRAFT_LOGITS_NAME); // [1, blockSize, V]
        INDArray refinedLogits = out.get(DFlash2GraphBuilder.DFLASH_DRAFT_REFINED_LOGITS_OUT); // [1, blockSize, V]
        INDArray confidence = out.get(DFlash2GraphBuilder.DFLASH_DRAFT_CONFIDENCE_OUT); // [1, blockSize]
        INDArray draftIds = out.get(DFlash2GraphBuilder.DFLASH_DRAFT_IDS_OUT); // [1, blockSize]

        assertArrayEquals(new long[]{1, blockSize, V}, refinedLogits.shape());
        assertArrayEquals(new long[]{1, blockSize}, confidence.shape());
        assertArrayEquals(new long[]{1, blockSize}, draftIds.shape());

        // Compute exact reference chained Markov bigram + confidence math in pure Java
        INDArray w1 = weights.get("markov_w1.weight"); // [V, R]
        INDArray w2 = weights.get("markov_w2.weight"); // [V, R]
        INDArray w2b = weights.get("markov_w2.bias"); // [V]
        INDArray confW = weights.get("conf_proj.weight"); // [1, D + R]
        float confB = weights.get("conf_proj.bias").getFloat(0);

        long prev = anchorId;
        long[] expectedIds = new long[blockSize];
        for (int p = 0; p < blockSize; p++) {
            float[] mVec = new float[rank];
            for (int r = 0; r < rank; r++) {
                mVec[r] = w1.getFloat(prev, r);
            }
            int bestTok = 0;
            float bestVal = Float.NEGATIVE_INFINITY;
            for (int v = 0; v < V; v++) {
                float bias = w2b.getFloat(v);
                for (int r = 0; r < rank; r++) {
                    bias += mVec[r] * w2.getFloat(v, r);
                }
                float expectedLogit = baseLogits.getFloat(0, p, v) + bias;
                float actualLogit = refinedLogits.getFloat(0, p, v);
                assertEquals(expectedLogit, actualLogit, 1e-4f,
                        "Refined logit mismatch at pos=" + p + " vocab=" + v);
                if (expectedLogit > bestVal) {
                    bestVal = expectedLogit;
                    bestTok = v;
                }
            }
            expectedIds[p] = bestTok;
            assertEquals(bestTok, draftIds.getLong(0, p), "Draft token mismatch at pos=" + p);

            // Confidence = sigmoid(confW . [tailHidden[0, p, :], mVec] + confB)
            float z = confB;
            for (int d = 0; d < D; d++) {
                z += tailHidden.getFloat(0, p, d) * confW.getFloat(0, d);
            }
            for (int r = 0; r < rank; r++) {
                z += mVec[r] * confW.getFloat(0, D + r);
            }
            float expectedConf = (float) (1.0 / (1.0 + Math.exp(-z)));
            float actualConf = confidence.getFloat(0, p);
            assertTrue(actualConf > 0.0f && actualConf < 1.0f, "Confidence must be in (0, 1)");
            assertEquals(expectedConf, actualConf, 1e-4f, "Confidence mismatch at pos=" + p);

            prev = bestTok;
        }
        assertArrayEquals(expectedIds, draftIds.reshape(-1).data().asLong());
    }

    @Test
    @DisplayName("DSpark bonus-anchor mode (sample_from_anchor=false) & confidence early-exit truncation")
    void testBonusAnchorAndConfidenceEarlyExit() {
        int V = 16, D = 8, H = 2, KV = 1, HD = 4, inter = 16;
        int blockSize = 4, rank = 4, maskTokenId = 15, kvCap = 12;

        SameDiff target = buildMinimalTargetDecoder(V, D);
        Map<String, INDArray> weights = buildCompactDSparkWeights(V, D, H, KV, HD, inter, rank, false);
        Map<String, Object> cfg = buildCompactDSparkConfig(D, H, KV, HD, blockSize, maskTokenId, rank, false, false);

        InjectionResult res = DFlash2GraphBuilder.inject(target, weights, cfg);
        assertEquals(DFlash2GraphBuilder.FORMAT_DSPARK, res.getFormat());
        assertFalse(target.hasVariable(DFlash2GraphBuilder.DFLASH_DRAFT_CONFIDENCE_OUT));

        Map<String, INDArray> feed = buildDraftFeed(blockSize, 2L, maskTokenId, kvCap, KV, HD);
        INDArray draftIds = target.outputSingle(feed, DFlash2GraphBuilder.DFLASH_DRAFT_IDS_OUT);
        assertArrayEquals(new long[]{1, blockSize - 1}, draftIds.shape(),
                "sample_from_anchor=false must draft blockSize-1 mask slots");

        // Verify DFlash2SessionState confidence early-exit truncation rules
        INDArray conf = Nd4j.create(new float[]{0.92f, 0.81f, 0.45f, 0.99f}, new long[]{1, 4}, DataType.FLOAT);
        INDArray ids = Nd4j.createFromArray(new long[][]{{10L, 20L, 30L, 40L}});

        // Threshold 0.60 stops at index 2 (0.45 < 0.60), keeping [10, 20] even though index 3 is 0.99
        assertEquals(2, DFlash2SessionState.truncateByConfidence(conf, 0.60, 1));
        assertArrayEquals(new long[]{10L, 20L},
                DFlash2SessionState.selectConfidentDraftTokens(ids, conf, 0.60, 1));

        // Threshold 0.95 drops everything (0 < minDraftTokens=1)
        assertEquals(0, DFlash2SessionState.truncateByConfidence(conf, 0.95, 1));
        assertArrayEquals(new long[0],
                DFlash2SessionState.selectConfidentDraftTokens(ids, conf, 0.95, 1));

        // Threshold 0.60 with minDraftTokens=3 returns 0 (only 2 survive < 3)
        assertEquals(0, DFlash2SessionState.truncateByConfidence(conf, 0.60, 3));

        // Disabled threshold (0.0) keeps full block
        assertEquals(4, DFlash2SessionState.truncateByConfidence(conf, 0.0, 1));
        assertArrayEquals(new long[]{10L, 20L, 30L, 40L},
                DFlash2SessionState.selectConfidentDraftTokens(ids, conf, 0.0, 1));
    }

    private static SameDiff buildMinimalTargetDecoder(int vocab, int hiddenD) {
        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable embedW = sd.var("token_embd.weight", Nd4j.randn(DataType.FLOAT, vocab, hiddenD).muli(0.1f));
        SDVariable lmHeadW = sd.var("output.weight", Nd4j.randn(DataType.FLOAT, vocab, hiddenD).muli(0.1f));
        SDVariable h = sd.gather("layer_out_0", embedW, inputIds, 0);
        SDVariable h1 = sd.identity("layer_out_1", h);
        SDVariable logits = sd.linalg().mmul("lm_logits", h1, lmHeadW, false, true, false);
        sd.setOutputs(List.of(logits.name()));
        return sd;
    }

    private static Map<String, Object> buildCompactDSparkConfig(
            int D, int H, int KV, int HD, int blockSize, int maskTokenId, int rank,
            boolean hasConf, boolean sampleFromAnchor) {
        Map<String, Object> dc = new LinkedHashMap<>();
        dc.put("block_size", blockSize);
        dc.put("mask_token_id", maskTokenId);
        dc.put("target_layer_ids", List.of(0, 1));
        dc.put("markov_rank", rank);
        dc.put("enable_confidence_head", hasConf);
        dc.put("sample_from_anchor", sampleFromAnchor);
        dc.put("confidence_head_alpha", 1.0);

        Map<String, Object> cfg = new LinkedHashMap<>();
        cfg.put("architectures", List.of("Qwen3DSparkModel"));
        cfg.put("hidden_size", D);
        cfg.put("num_hidden_layers", 1);
        cfg.put("num_attention_heads", H);
        cfg.put("num_key_value_heads", KV);
        cfg.put("head_dim", HD);
        cfg.put("use_sliding_window", false);
        cfg.put("rms_norm_eps", 1e-6);
        cfg.put("rope_parameters", Map.of("rope_theta", 10_000_000.0, "rope_dim", HD));
        cfg.put("dflash_config", dc);
        return cfg;
    }

    private static Map<String, INDArray> buildCompactDSparkWeights(
            int V, int D, int H, int KV, int HD, int inter, int rank, boolean includeConf) {
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("fc.weight", Nd4j.randn(DataType.FLOAT, D, 2 * D).muli(0.1f));
        w.put("enc.output_norm.weight", Nd4j.ones(DataType.FLOAT, D));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, D));

        String lp = "layers.0.";
        w.put(lp + "input_layernorm.weight", Nd4j.ones(DataType.FLOAT, D));
        w.put(lp + "self_attn.q_proj.weight", Nd4j.randn(DataType.FLOAT, H * HD, D).muli(0.1f));
        w.put(lp + "self_attn.k_proj.weight", Nd4j.randn(DataType.FLOAT, KV * HD, D).muli(0.1f));
        w.put(lp + "self_attn.v_proj.weight", Nd4j.randn(DataType.FLOAT, KV * HD, D).muli(0.1f));
        w.put(lp + "self_attn.o_proj.weight", Nd4j.randn(DataType.FLOAT, D, H * HD).muli(0.1f));
        w.put(lp + "self_attn.q_norm.weight", Nd4j.ones(DataType.FLOAT, HD));
        w.put(lp + "self_attn.k_norm.weight", Nd4j.ones(DataType.FLOAT, HD));
        w.put(lp + "post_attention_layernorm.weight", Nd4j.ones(DataType.FLOAT, D));
        w.put(lp + "mlp.gate_proj.weight", Nd4j.randn(DataType.FLOAT, inter, D).muli(0.1f));
        w.put(lp + "mlp.up_proj.weight", Nd4j.randn(DataType.FLOAT, inter, D).muli(0.1f));
        w.put(lp + "mlp.down_proj.weight", Nd4j.randn(DataType.FLOAT, D, inter).muli(0.1f));

        // Strong distinct Markov bigram signal so chained argmax depends meaningfully on prev token
        w.put("markov_w1.weight", Nd4j.randn(DataType.FLOAT, V, rank).muli(0.8f));
        w.put("markov_w2.weight", Nd4j.randn(DataType.FLOAT, V, rank).muli(0.8f));
        w.put("markov_w2.bias", Nd4j.randn(DataType.FLOAT, V).muli(0.2f));
        if (includeConf) {
            w.put("conf_proj.weight", Nd4j.randn(DataType.FLOAT, 1, D + rank).muli(0.5f));
            w.put("conf_proj.bias", Nd4j.create(new float[]{0.25f}, new long[]{1}, DataType.FLOAT));
        }
        return w;
    }

    private static Map<String, INDArray> buildDraftFeed(
            int blockSize, long anchorId, int maskTokenId, int kvCap, int kvHeads, int headDim) {
        long[][] ids = new long[1][blockSize];
        ids[0][0] = anchorId;
        for (int i = 1; i < blockSize; i++) {
            ids[0][i] = maskTokenId;
        }
        float[] mask = new float[blockSize * kvCap];
        for (int q = 0; q < blockSize; q++) {
            for (int k = 0; k < kvCap; k++) {
                mask[q * kvCap + k] = (k <= q) ? 0.0f : -1e9f;
            }
        }
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put(DFlash2GraphBuilder.DFLASH_INPUT_IDS_IN, Nd4j.createFromArray(ids));
        feed.put(DFlash2GraphBuilder.DFLASH_ANCHOR_ID_IN, Nd4j.createFromArray(new long[]{anchorId}));
        feed.put(DFlash2GraphBuilder.DFLASH_POSITION_OFFSET_IN, Nd4j.scalar(DataType.INT64, 0L));
        feed.put(DFlash2GraphBuilder.DFLASH_CACHE_POSITION_IN, Nd4j.scalar(DataType.INT64, 0L));
        feed.put(DFlash2GraphBuilder.DFLASH_CAUSAL_MASK_IN,
                Nd4j.create(mask, new long[]{1, 1, blockSize, kvCap}, DataType.FLOAT));
        feed.put(DFlash2GraphBuilder.pastKeyName(0), Nd4j.zeros(DataType.FLOAT, 1, kvCap, kvHeads, headDim));
        feed.put(DFlash2GraphBuilder.pastValueName(0), Nd4j.zeros(DataType.FLOAT, 1, kvCap, kvHeads, headDim));
        return feed;
    }
}
