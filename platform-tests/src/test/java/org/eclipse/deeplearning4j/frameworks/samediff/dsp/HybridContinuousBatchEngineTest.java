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

package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.ModelIOConfig;
import org.eclipse.deeplearning4j.llm.generation.PleNgramHasher;
import org.eclipse.deeplearning4j.llm.generation.batch.ContinuousBatchConfig;
import org.eclipse.deeplearning4j.llm.generation.batch.ContinuousBatchEngine;
import org.eclipse.deeplearning4j.llm.generation.batch.HybridStatefulStepBackend;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.CompletableFuture;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit and real-execution (CPU/CUDA) verification for Round 187 Track 3:
 * {@link HybridStatefulStepBackend} driving {@link ContinuousBatchEngine} for hybrid
 * in-graph KV + GDN + CausalConv1d + PLE n-gram architectures (e.g. Qwen4-35B-A3B).
 */
public class HybridContinuousBatchEngineTest {

    private static final int VOCAB_SIZE = 32;
    private static final int HIDDEN_DIM = 16;
    private static final int NUM_HEADS = 2;
    private static final int HEAD_DIM = 8;
    private static final int CONV_KERNEL = 3;
    private static final int PLE_NGRAM_SIZE = 3;
    private static final int PLE_HEADS_PER_NGRAM = 2;
    private static final int PLE_TOTAL_HEADS = (PLE_NGRAM_SIZE - 1) * PLE_HEADS_PER_NGRAM;
    private static final int PLE_TABLE_ROWS = 64;

    private static INDArray detWeight(Random rng, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] data = new float[(int) n];
        float scale = (float) (0.25 / Math.sqrt(Math.max(1L, shape[shape.length - 1])));
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) (rng.nextGaussian() * scale);
        }
        return Nd4j.createFromArray(data).reshape('c', shape);
    }

    /**
     * Build a compact 2-layer Qwen4-style hybrid decoder graph with:
     * <ul>
     *   <li>PLE n-gram embedding table lookup via {@code ple_ngram_ids} + {@code qwen4_ple_*} constants</li>
     *   <li>Layer 0: {@code causal_conv1d} ({@code past_conv_state.0 -> conv_state_out_0})
     *       + {@code gated_delta_rule} ({@code past_gdn_state.0 -> gdn_state_out_0})</li>
     *   <li>Layer 1: {@code fused_rope} ({@code position_offset}) + in-graph KV-cache
     *       {@code dot_product_attention_v2} ({@code past_key_values.1.key/value},
     *       {@code cache_position}, {@code _causal_mask})</li>
     *   <li>Output projection {@code lm_logits} of shape {@code [B, S, VOCAB_SIZE]}</li>
     * </ul>
     */
    private static SameDiff buildSyntheticHybridDecoder(long seed) {
        return buildSyntheticHybridDecoder(seed, false);
    }

    private static SameDiff buildSyntheticHybridDecoder(long seed, boolean withRecurrentCommit) {
        return buildSyntheticHybridDecoder(seed, withRecurrentCommit, true);
    }

    private static SameDiff buildSyntheticHybridDecoder(long seed, boolean withRecurrentCommit, boolean useCausalMaskOnAttn) {
        Random rng = new Random(seed);
        SameDiff sd = SameDiff.create();

        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable positionOffset = sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable actualSeqLen = sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("_causal_mask", DataType.FLOAT, -1, -1, -1, -1);
        SDVariable recurrentCommit = withRecurrentCommit
                ? sd.placeHolder(ModelIOConfig.RECURRENT_STATE_COMMIT_NAME, DataType.INT)
                : null;

        // PLE n-gram metadata constants matching PleNgramHasher.fromGraph contract
        SDVariable pleNgramIds = sd.placeHolder(PleNgramHasher.PLE_NGRAM_IDS_INPUT, DataType.INT64, -1, -1, PLE_TOTAL_HEADS);
        sd.constant("qwen4_ple_meta", Nd4j.createFromArray(new long[]{PLE_NGRAM_SIZE, PLE_HEADS_PER_NGRAM, 31L}));
        sd.constant("qwen4_ple_multipliers", Nd4j.createFromArray(new long[]{1315423911L, 2654435761L, 2246822519L}));
        sd.constant("qwen4_ple_head_offsets", Nd4j.createFromArray(new long[]{0L, 16L, 32L, 48L}));
        sd.constant("qwen4_ple_head_vocab_sizes", Nd4j.createFromArray(new long[]{16L, 16L, 16L, 16L}));

        // Per-layer hybrid state placeholders
        SDVariable convState0 = sd.placeHolder("past_conv_state.0", DataType.FLOAT, -1, HIDDEN_DIM, CONV_KERNEL - 1);
        SDVariable gdnState0 = sd.placeHolder("past_gdn_state.0", DataType.FLOAT, -1, NUM_HEADS, HEAD_DIM, HEAD_DIM);
        SDVariable kCache1 = sd.placeHolder("past_key_values.1.key", DataType.FLOAT, -1, -1, NUM_HEADS, HEAD_DIM);
        SDVariable vCache1 = sd.placeHolder("past_key_values.1.value", DataType.FLOAT, -1, -1, NUM_HEADS, HEAD_DIM);

        // Token embedding + PLE n-gram embedding sum
        SDVariable tokTable = sd.var("embed_tokens.weight", detWeight(rng, VOCAB_SIZE, HIDDEN_DIM));
        SDVariable pleTable = sd.var("model.per_layer_token_embd.weight", detWeight(rng, PLE_TABLE_ROWS, HIDDEN_DIM));
        SDVariable hidden = sd.gather("tok_emb", tokTable, inputIds, 0);
        SDVariable pleGathered = sd.gather("ple_emb", pleTable, pleNgramIds, 0); // [B, S, totalHeads, H]
        SDVariable pleMean = sd.mean("ple_mean", pleGathered, false, 2);        // [B, S, H]
        hidden = hidden.add("hidden_with_ple", pleMean.mul(0.25));

        // Layer 0: CausalConv1d + GatedDeltaRule (recurrent linear attention)
        SDVariable wConv0 = sd.var("blk.0.ssm_conv1d.weight", detWeight(rng, HIDDEN_DIM, CONV_KERNEL));
        SDVariable[] convRes = new CausalConv1d(
                sd, hidden, wConv0, null, convState0, actualSeqLen, 1, 0, 1).outputVariables();
        SDVariable convOut = sd.updateVariableNameAndReference(convRes[0], "conv_out_0");
        sd.updateVariableNameAndReference(convRes[1], "conv_state_out_0");

        SDVariable wGdnQ = sd.var("blk.0.gdn_q.weight", detWeight(rng, HIDDEN_DIM, HIDDEN_DIM));
        SDVariable wGdnK = sd.var("blk.0.gdn_k.weight", detWeight(rng, HIDDEN_DIM, HIDDEN_DIM));
        SDVariable wGdnV = sd.var("blk.0.gdn_v.weight", detWeight(rng, HIDDEN_DIM, HIDDEN_DIM));
        SDVariable wGdnBeta = sd.var("blk.0.gdn_beta.weight", detWeight(rng, HIDDEN_DIM, NUM_HEADS));
        SDVariable wGdnGate = sd.var("blk.0.gdn_gate.weight", detWeight(rng, HIDDEN_DIM, NUM_HEADS));

        SDVariable bDim = sd.sizeAt(hidden, 0);
        SDVariable sDim = sd.sizeAt(hidden, 1);
        SDVariable shape4d = sd.stack("gdn_shape4d", 0,
                bDim, sDim, sd.constant(Nd4j.scalar(DataType.INT64, (long) NUM_HEADS)),
                sd.constant(Nd4j.scalar(DataType.INT64, (long) HEAD_DIM)));

        SDVariable gQ = sd.nn().tanh("gdn_q_act", sd.mmul(convOut, wGdnQ)).reshape(shape4d);
        SDVariable gK = sd.nn().tanh("gdn_k_act", sd.mmul(convOut, wGdnK)).reshape(shape4d);
        SDVariable gV = sd.mmul(convOut, wGdnV).reshape(shape4d);
        SDVariable gBeta = sd.nn().sigmoid("gdn_beta", sd.mmul(convOut, wGdnBeta));
        SDVariable gGate = sd.nn().sigmoid("gdn_gate", sd.mmul(convOut, wGdnGate)).mul(-0.5);

        SDVariable[] gdnRes = (recurrentCommit != null
                ? new GatedDeltaRule(sd, gQ, gK, gV, gBeta, gGate, gdnState0, actualSeqLen, recurrentCommit)
                : new GatedDeltaRule(sd, gQ, gK, gV, gBeta, gGate, gdnState0, actualSeqLen)).outputVariables();
        SDVariable gdnOut = sd.updateVariableNameAndReference(gdnRes[0], "gdn_out_0");
        sd.updateVariableNameAndReference(gdnRes[1], "gdn_state_out_0");

        SDVariable shape3d = sd.stack("hidden_shape3d", 0,
                bDim, sDim, sd.constant(Nd4j.scalar(DataType.INT64, (long) HIDDEN_DIM)));
        hidden = hidden.add("post_gdn_0", gdnOut.reshape(shape3d));

        // Layer 1: FusedRoPE + DotProductAttentionV2 with in-graph static KV cache
        SDVariable wQ1 = sd.var("blk.1.attn_q.weight", detWeight(rng, HIDDEN_DIM, HIDDEN_DIM));
        SDVariable wK1 = sd.var("blk.1.attn_k.weight", detWeight(rng, HIDDEN_DIM, HIDDEN_DIM));
        SDVariable wV1 = sd.var("blk.1.attn_v.weight", detWeight(rng, HIDDEN_DIM, HIDDEN_DIM));
        SDVariable wO1 = sd.var("blk.1.attn_o.weight", detWeight(rng, HIDDEN_DIM, HIDDEN_DIM));

        SDVariable q1 = sd.mmul(hidden, wQ1).reshape(shape4d);
        SDVariable k1 = sd.mmul(hidden, wK1).reshape(shape4d);
        SDVariable v1 = sd.mmul(hidden, wV1).reshape(shape4d);

        q1 = sd.nn().fusedRoPE("q_rope_1", q1, positionOffset, 0, 10000.0, 1.0, HEAD_DIM);
        k1 = sd.nn().fusedRoPE("k_rope_1", k1, positionOffset, 0, 10000.0, 1.0, HEAD_DIM);

        DotProductAttentionV2 dpa = new DotProductAttentionV2(
                sd, q1, v1, k1, null, null,
                kCache1, vCache1, cachePosition, causalMask,
                0.0, 0.0, useCausalMaskOnAttn, false);
        SDVariable attnOut = sd.updateVariableNameAndReference(dpa.outputVariables()[0], "attn_out_1");
        hidden = hidden.add("post_attn_1", sd.mmul(attnOut.reshape(shape3d), wO1));

        SDVariable lmHead = sd.var("lm_head.weight", detWeight(rng, HIDDEN_DIM, VOCAB_SIZE));
        sd.mmul("lm_logits", hidden, lmHead);
        sd.setOutputs(Arrays.asList("lm_logits", "conv_state_out_0", "gdn_state_out_0"));
        return sd;
    }

    private static int[] runSingleStreamReference(SameDiff decoder, int[] prompt, int maxNewTokens, int maxKvLen) {
        ContinuousBatchConfig c1Cfg = ContinuousBatchConfig.builder()
                .maxStreams(1)
                .maxContextLength(maxKvLen)
                .blockSize(8)
                .prefillChunkSize(maxKvLen)
                .enablePrefixSharing(false)
                .enablePersistentPrefixCache(false)
                .enableKvPreemption(false)
                .availableMemoryBytesOverride(4L * 1024L * 1024L * 1024L)
                .build();
        HybridStatefulStepBackend backend = new HybridStatefulStepBackend(
                decoder, ModelIOConfig.discover(decoder), GenerationPipelineConfig.builder().build(),
                1, maxKvLen, null, false);
        try (ContinuousBatchEngine engine = new ContinuousBatchEngine(
                c1Cfg, backend, null,
                GenerationPipeline.ModelMetadata.empty().withGeometry(maxKvLen, 2, NUM_HEADS, NUM_HEADS, HEAD_DIM, VOCAB_SIZE, 0L, 0),
                2, NUM_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {
            CompletableFuture<GenerationResult> fut = engine.submitTokenIds(
                    prompt, maxNewTokens, SamplingConfig.greedy(), null);
            engine.drainAll();
            return fut.join().getTokenIds();
        }
    }

    @Test
    public void testDecodeGroupPlannerSafeContiguousAndHeterogeneousSplit() {
        // 1. Steady-state C4 full occupancy with heterogeneous positions + Round 187 per-batch support -> 1 group [0..4)
        boolean[] allOcc = new boolean[]{true, true, true, true};
        List<HybridStatefulStepBackend.DecodeGroup> g1 = HybridStatefulStepBackend.planDecodeGroups(
                new int[]{0, 1, 2, 3}, new int[]{10, 11, 12, 13}, new int[]{12, 45, 7, 100},
                4, allOcc, 4, true);
        assertEquals(1, g1.size());
        assertEquals(0, g1.get(0).startLane);
        assertEquals(4, g1.get(0).span);
        assertFalse(g1.get(0).allEqualPosition);

        // 2. Same heterogeneous positions with allowPerBatchPositions=false -> splits into equal-position runs
        List<HybridStatefulStepBackend.DecodeGroup> g2 = HybridStatefulStepBackend.planDecodeGroups(
                new int[]{0, 1, 2, 3}, new int[]{10, 11, 12, 13}, new int[]{12, 12, 45, 45},
                4, allOcc, 4, false);
        assertEquals(2, g2.size());
        assertEquals(0, g2.get(0).startLane);
        assertEquals(2, g2.get(0).span);
        assertTrue(g2.get(0).allEqualPosition);
        assertEquals(12, g2.get(0).commonPosition);
        assertEquals(2, g2.get(1).startLane);
        assertEquals(2, g2.get(1).span);
        assertTrue(g2.get(1).allEqualPosition);
        assertEquals(45, g2.get(1).commonPosition);

        // 3. C4 with slots {0, 2} active and {1, 3} FREE -> 1 padded zero-copy group [0..4)
        boolean[] freeGap = new boolean[]{true, false, true, false};
        List<HybridStatefulStepBackend.DecodeGroup> g3 = HybridStatefulStepBackend.planDecodeGroups(
                new int[]{0, 2}, new int[]{21, 22}, new int[]{9, 9},
                4, freeGap, 4, false);
        assertEquals(1, g3.size());
        assertEquals(0, g3.get(0).startLane);
        assertEquals(4, g3.get(0).span);
        assertTrue(g3.get(0).allEqualPosition);
        assertEquals(9, g3.get(0).commonPosition);
        assertTrue(g3.get(0).laneActive[0] && !g3.get(0).laneActive[1]
                && g3.get(0).laneActive[2] && !g3.get(0).laneActive[3]);

        // 4. C4 with slots {0, 2} decoding while slot 1 is OCCUPIED (mid-prefill!) -> MUST split cleanly!
        boolean[] occupiedGap = new boolean[]{true, true, true, false};
        List<HybridStatefulStepBackend.DecodeGroup> g4 = HybridStatefulStepBackend.planDecodeGroups(
                new int[]{0, 2}, new int[]{21, 22}, new int[]{9, 9},
                4, occupiedGap, 4, true);
        assertEquals(2, g4.size(), "Must NEVER span over an occupied non-active (mid-prefill) slot");
        assertEquals(0, g4.get(0).startLane);
        assertEquals(1, g4.get(0).span);
        assertEquals(2, g4.get(1).startLane);
        assertEquals(1, g4.get(1).span);
    }

    @Test
    public void testHybridC4EqualPositionMatchesSingleStreamBitForBit() {
        SameDiff decoder = buildSyntheticHybridDecoder(20261231L);
        int maxKvLen = 32;
        int maxNewTokens = 6;
        int[][] prompts = new int[][]{
                {1, 4, 7, 10, 13},
                {2, 5, 8, 11, 14},
                {3, 6, 9, 12, 15},
                {4, 9, 14, 19, 24}
        };

        int[][] refs = new int[prompts.length][];
        for (int i = 0; i < prompts.length; i++) {
            refs[i] = runSingleStreamReference(decoder, prompts[i], maxNewTokens, maxKvLen);
            assertEquals(maxNewTokens, refs[i].length);
        }

        ContinuousBatchConfig c4Cfg = ContinuousBatchConfig.builder()
                .maxStreams(4)
                .maxContextLength(maxKvLen)
                .blockSize(8)
                .prefillChunkSize(8)
                .maxPrefillChunksPerTick(4)
                .enablePrefixSharing(false)
                .enablePersistentPrefixCache(false)
                .enableKvPreemption(false)
                .availableMemoryBytesOverride(4L * 1024L * 1024L * 1024L)
                .build();
        HybridStatefulStepBackend backend = new HybridStatefulStepBackend(
                decoder, ModelIOConfig.discover(decoder), GenerationPipelineConfig.builder().build(),
                4, maxKvLen);
        assertTrue(backend.managesOwnKvState());
        assertTrue(backend.hasPleHasher());
        assertEquals(2, backend.getKvTensorCount(), "Layer 1 key+value caches");
        assertEquals(2, backend.getRecurrentTensorCount(), "Layer 0 conv+gdn states");

        try (ContinuousBatchEngine engine = new ContinuousBatchEngine(
                c4Cfg, backend, null,
                GenerationPipeline.ModelMetadata.empty().withGeometry(maxKvLen, 2, NUM_HEADS, NUM_HEADS, HEAD_DIM, VOCAB_SIZE, 0L, 0),
                2, NUM_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {
            assertEquals(0, engine.getLayerKvCacheCount(),
                    "HybridStatefulStepBackend must skip allocating unused PagedKVCache pools");

            List<CompletableFuture<GenerationResult>> futures = new ArrayList<>();
            for (int[] prompt : prompts) {
                futures.add(engine.submitTokenIds(prompt, maxNewTokens, SamplingConfig.greedy(), null));
            }
            engine.drainAll();

            for (int i = 0; i < prompts.length; i++) {
                int[] actual = futures.get(i).join().getTokenIds();
                assertArrayEquals(refs[i], actual,
                        "C4 stream " + i + " must match C1 single-stream reference token-for-token");
            }
            assertTrue(backend.getMultiStreamBatchedGroupExecutions() >= maxNewTokens - 1,
                    "Expected real B=4 batched decode executions, got "
                            + backend.getMultiStreamBatchedGroupExecutions());
            assertTrue(engine.getActiveKvMemoryBytes() > 0L,
                    "Active KV memory telemetry must report allocated hybrid slab bytes");
            assertEquals(backend.getManagedStateMemoryBytes(), engine.getActiveKvMemoryBytes());
        }

        assertTrue(backend.isClosed(), "ContinuousBatchEngine.close() must deterministically close hybrid slabs");
        assertEquals(0L, backend.getManagedStateMemoryBytes());
        decoder.close();
    }

    @Test
    public void testHybridInterleavedPrefillDecodeAndSlotReuseParity() {
        SameDiff decoder = buildSyntheticHybridDecoder(987654321L);
        int maxKvLen = 32;
        int maxNewTokens = 5;
        // 6 prompts of varying lengths on maxStreams=3 with prefillChunkSize=3 so chunked prefill
        // runs concurrently alongside active decode slots AND slots are recycled across requests!
        int[][] prompts = new int[][]{
                {1, 2, 3, 4, 5, 6, 7},
                {8, 9, 10},
                {11, 12, 13, 14, 15},
                {16, 17, 18, 19},
                {20, 21, 22, 23, 24, 25},
                {26, 27, 28, 29, 30}
        };

        int[][] refs = new int[prompts.length][];
        for (int i = 0; i < prompts.length; i++) {
            refs[i] = runSingleStreamReference(decoder, prompts[i], maxNewTokens, maxKvLen);
        }

        ContinuousBatchConfig cfg = ContinuousBatchConfig.builder()
                .maxStreams(3)
                .maxContextLength(maxKvLen)
                .blockSize(4)
                .prefillChunkSize(3)
                .maxPrefillChunksPerTick(1)
                .enablePrefixSharing(false)
                .enablePersistentPrefixCache(false)
                .enableKvPreemption(false)
                .availableMemoryBytesOverride(4L * 1024L * 1024L * 1024L)
                .build();
        HybridStatefulStepBackend backend = new HybridStatefulStepBackend(
                decoder, ModelIOConfig.discover(decoder), GenerationPipelineConfig.builder().build(),
                3, maxKvLen);

        try (ContinuousBatchEngine engine = new ContinuousBatchEngine(
                cfg, backend, null,
                GenerationPipeline.ModelMetadata.empty().withGeometry(maxKvLen, 2, NUM_HEADS, NUM_HEADS, HEAD_DIM, VOCAB_SIZE, 0L, 0),
                2, NUM_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {
            List<CompletableFuture<GenerationResult>> futures = new ArrayList<>();
            for (int[] prompt : prompts) {
                futures.add(engine.submitTokenIds(prompt, maxNewTokens, SamplingConfig.greedy(), null));
            }
            engine.drainAll();

            for (int i = 0; i < prompts.length; i++) {
                int[] actual = futures.get(i).join().getTokenIds();
                assertArrayEquals(refs[i], actual,
                        "Heterogeneous interleaved/reused stream " + i + " must match C1 bit-for-bit");
            }
        }
        assertTrue(backend.isClosed());
        decoder.close();
    }

    @Test
    public void testGenerationPipelineCreatesHybridBatchEngineAndFailClosedAdmission() throws Exception {
        SameDiff decoder = buildSyntheticHybridDecoder(424242L);
        Tokenizer stubTokenizer = new Tokenizer() {
            @Override public Encoding encode(String text, boolean addSpecialTokens) {
                return Encoding.builder().ids(new int[]{1, 2, 3}).build();
            }
            @Override public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                List<Encoding> res = new ArrayList<>();
                for (String t : texts) res.add(encode(t, addSpecialTokens));
                return res;
            }
            @Override public String decode(int[] ids, boolean skipSpecialTokens) {
                return Arrays.toString(ids);
            }
            @Override public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
                List<String> res = new ArrayList<>();
                for (int[] ids : idsBatch) res.add(decode(ids, skipSpecialTokens));
                return res;
            }
            @Override public int getVocabSize() { return VOCAB_SIZE; }
            @Override public Integer getTokenId(String token) { return 0; }
            @Override public String getToken(int id) { return "t" + id; }
            @Override public Map<String, Integer> getVocab() { return Collections.emptyMap(); }
            @Override public int getEosTokenId() { return VOCAB_SIZE - 1; }
            @Override public int getBosTokenId() { return 0; }
            @Override public int getPadTokenId() { return 0; }
            @Override public int getUnkTokenId() { return 0; }
            @Override public boolean isValid() { return true; }
            @Override public void close() {}
        };
        GenerationPipeline pipeline = GenerationPipeline.create(
                GenerationPipelineConfig.builder()
                        .decoder(decoder)
                        .tokenizer(stubTokenizer)
                        .maxKvCacheLength(32)
                        .build());
        try {
            assertTrue(pipeline.supportsHybridContinuousBatching());

            ContinuousBatchConfig okCfg = ContinuousBatchConfig.builder()
                    .maxStreams(2)
                    .maxContextLength(32)
                    .blockSize(8)
                    .prefillChunkSize(8)
                    .availableMemoryBytesOverride(4L * 1024L * 1024L * 1024L)
                    .failClosedMemoryAdmission(true)
                    .build();
            try (ContinuousBatchEngine engine = pipeline.createUniversalContinuousBatchEngine(okCfg)) {
                assertEquals(0, engine.getLayerKvCacheCount(),
                        "Universal factory must auto-select HybridStatefulStepBackend for hybrid decoders");
                CompletableFuture<GenerationResult> f0 = engine.submitTokenIds(
                        new int[]{1, 2, 3}, 3, SamplingConfig.greedy(), null);
                CompletableFuture<GenerationResult> f1 = engine.submitTokenIds(
                        new int[]{4, 5, 6}, 3, SamplingConfig.greedy(), null);
                engine.drainAll();
                assertEquals(3, f0.join().getTokenIds().length);
                assertEquals(3, f1.join().getTokenIds().length);
            }

            // Fail-closed admission must refuse when available memory cannot fit hybrid slabs.
            ContinuousBatchConfig tinyMemCfg = ContinuousBatchConfig.builder()
                    .maxStreams(8)
                    .maxContextLength(32)
                    .blockSize(8)
                    .prefillChunkSize(8)
                    .availableMemoryBytesOverride(512L)
                    .failClosedMemoryAdmission(true)
                    .build();
            IllegalStateException refused = assertThrows(IllegalStateException.class,
                    () -> pipeline.createHybridContinuousBatchEngine(tinyMemCfg));
            assertTrue(refused.getMessage().contains("fail-closed hybrid memory admission refused"),
                    "Unexpected refusal message: " + refused.getMessage());
        } finally {
            pipeline.close();
            decoder.close();
        }
    }

    @Test
    public void testInPlaceGdnCommitReusableFeedsAndLazyStagingFlushParity() {
        final int maxKvLen = 32;
        final int maxNewTokens = 6;
        int[][] prompts = new int[][]{
                {1, 4, 7, 10},
                {2, 5, 8, 11},
                {3, 6, 9, 12},
                {13, 14, 15, 16}
        };

        int[][] refs = new int[prompts.length][];
        for (int i = 0; i < prompts.length; i++) {
            SameDiff refDec = buildSyntheticHybridDecoder(551234L, false);
            refs[i] = runSingleStreamReference(refDec, prompts[i], maxNewTokens, maxKvLen);
            refDec.close();
        }

        SameDiff decoder = buildSyntheticHybridDecoder(551234L, true);
        ContinuousBatchConfig cfg = ContinuousBatchConfig.builder()
                .maxStreams(4)
                .maxContextLength(maxKvLen)
                .blockSize(8)
                .prefillChunkSize(8)
                .maxPrefillChunksPerTick(1) // Default 1: prefersBatchedPrefillDrain() must still synchronize C4!
                .enablePrefixSharing(false)
                .enablePersistentPrefixCache(false)
                .enableKvPreemption(false)
                .availableMemoryBytesOverride(4L * 1024L * 1024L * 1024L)
                .build();
        HybridStatefulStepBackend backend = new HybridStatefulStepBackend(
                decoder, ModelIOConfig.discover(decoder), GenerationPipelineConfig.builder().build(),
                4, maxKvLen);
        assertTrue(backend.hasInPlaceGdnCommit(), "In-place GDN commit must activate when recurrent_state_commit is wired");

        try (ContinuousBatchEngine engine = new ContinuousBatchEngine(
                cfg, backend, null,
                GenerationPipeline.ModelMetadata.empty().withGeometry(maxKvLen, 2, NUM_HEADS, NUM_HEADS, HEAD_DIM, VOCAB_SIZE, 0L, 0),
                2, NUM_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {

            // Phase 1: Pure C1 request on maxStreams=4 must keep hot state in staging with ZERO slab flushes.
            CompletableFuture<GenerationResult> c1 = engine.submitTokenIds(
                    prompts[0], maxNewTokens, SamplingConfig.greedy(), null);
            engine.drainAll();
            assertArrayEquals(refs[0], c1.join().getTokenIds(),
                    "In-place GDN commit C1 output must match non-commit reference bit-for-bit");
            assertEquals(0L, backend.getStagingFlushes(),
                    "Pure C1 steady-state decode on maxStreams=4 must incur zero slab staging flushes");
            assertTrue(backend.getReusableFeedHits() >= maxNewTokens - 2,
                    "Expected reusable bucket feed hits across C1 decode steps, got " + backend.getReusableFeedHits());

            // Phase 2: Simultaneous C2 arrival on maxStreams=4 MUST allocate lowest slots [0, 1]
            // (startLane == 0 via min-heap freeSlots) and execute true batched B=2 without splitting.
            long batchedBeforeC2 = backend.getMultiStreamBatchedGroupExecutions();
            CompletableFuture<GenerationResult> c2a = engine.submitTokenIds(
                    prompts[0], maxNewTokens, SamplingConfig.greedy(), null);
            CompletableFuture<GenerationResult> c2b = engine.submitTokenIds(
                    prompts[1], maxNewTokens, SamplingConfig.greedy(), null);
            engine.drainAll();
            assertArrayEquals(refs[0], c2a.join().getTokenIds(),
                    "In-place GDN commit C2 stream 0 must match reference bit-for-bit");
            assertArrayEquals(refs[1], c2b.join().getTokenIds(),
                    "In-place GDN commit C2 stream 1 must match reference bit-for-bit");
            assertTrue(backend.getMultiStreamBatchedGroupExecutions() - batchedBeforeC2 >= maxNewTokens - 1,
                    "Expected true batched C2 executions at startLane=0 on maxStreams=4, got "
                            + (backend.getMultiStreamBatchedGroupExecutions() - batchedBeforeC2));

            // Phase 3: Simultaneous C4 equal-length arrivals with maxPrefillChunksPerTick=1 must drain
            // prefills in one tick and execute true B=4 batched decode with bit-for-bit parity.
            long batchedBeforeC4 = backend.getMultiStreamBatchedGroupExecutions();
            List<CompletableFuture<GenerationResult>> futures = new ArrayList<>();
            for (int[] p : prompts) {
                futures.add(engine.submitTokenIds(p, maxNewTokens, SamplingConfig.greedy(), null));
            }
            engine.drainAll();
            for (int i = 0; i < prompts.length; i++) {
                assertArrayEquals(refs[i], futures.get(i).join().getTokenIds(),
                        "In-place GDN commit C4 stream " + i + " must match reference bit-for-bit");
            }
            assertTrue(backend.getMultiStreamBatchedGroupExecutions() - batchedBeforeC4 >= maxNewTokens - 1,
                    "Expected batched C4 group executions via prefersBatchedPrefillDrain, got "
                            + (backend.getMultiStreamBatchedGroupExecutions() - batchedBeforeC4));
        }
        assertTrue(backend.isClosed());
        decoder.close();
    }

    @Test
    public void testElidedCausalMaskEnablesNativeCausalityWhenGraphBuiltWithUseCausalMaskFalse() {
        // Guards Gemma-4 / GGUF architectures whose DotProductAttentionV2 ops start with
        // useCausalMask=false (relying on _causal_mask until enableNativeCausalMaskOnDecoder runs).
        final int maxKvLen = 32;
        final int maxNewTokens = 6;
        int[][] prompts = new int[][]{
                {1, 4, 7, 10, 13},
                {2, 5, 8, 11, 14}
        };

        int[][] refs = new int[prompts.length][];
        for (int i = 0; i < prompts.length; i++) {
            SameDiff refDec = buildSyntheticHybridDecoder(771234L, false, true);
            refs[i] = runSingleStreamReference(refDec, prompts[i], maxNewTokens, maxKvLen);
            refDec.close();
        }

        SameDiff unmaskedDec = buildSyntheticHybridDecoder(771234L, false, false);
        ContinuousBatchConfig cfg = ContinuousBatchConfig.builder()
                .maxStreams(2)
                .maxContextLength(maxKvLen)
                .blockSize(8)
                .prefillChunkSize(8)
                .enablePrefixSharing(false)
                .enablePersistentPrefixCache(false)
                .enableKvPreemption(false)
                .availableMemoryBytesOverride(4L * 1024L * 1024L * 1024L)
                .build();
        HybridStatefulStepBackend backend = new HybridStatefulStepBackend(
                unmaskedDec, ModelIOConfig.discover(unmaskedDec), GenerationPipelineConfig.builder().build(),
                2, maxKvLen);
        assertTrue(backend.isElideCausalMask(), "Expected _causal_mask elision to activate");

        try (ContinuousBatchEngine engine = new ContinuousBatchEngine(
                cfg, backend, null,
                GenerationPipeline.ModelMetadata.empty().withGeometry(maxKvLen, 2, NUM_HEADS, NUM_HEADS, HEAD_DIM, VOCAB_SIZE, 0L, 0),
                2, NUM_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {
            CompletableFuture<GenerationResult> f0 = engine.submitTokenIds(
                    prompts[0], maxNewTokens, SamplingConfig.greedy(), null);
            CompletableFuture<GenerationResult> f1 = engine.submitTokenIds(
                    prompts[1], maxNewTokens, SamplingConfig.greedy(), null);
            engine.drainAll();
            assertArrayEquals(refs[0], f0.join().getTokenIds(),
                    "C2 stream 0 on useCausalMask=false graph must match causal reference bit-for-bit");
            assertArrayEquals(refs[1], f1.join().getTokenIds(),
                    "C2 stream 1 on useCausalMask=false graph must match causal reference bit-for-bit");
        }
        assertTrue(backend.isClosed());
        unmaskedDec.close();
    }

    @Test
    public void testHeterogeneousLengthMultiStreamSinglePassBatchingParity() {
        final int maxKvLen = 40;
        final int maxNewTokens = 6;
        int[][] prompts = new int[][]{
                {1, 4, 7},
                {2, 5, 8, 11, 14},
                {3, 6, 9, 12, 15, 18, 21},
                {13, 14, 15, 16, 17, 18, 19, 20, 21}
        };

        int[][] refs = new int[prompts.length][];
        for (int i = 0; i < prompts.length; i++) {
            SameDiff refDec = buildSyntheticHybridDecoder(881234L, false);
            refs[i] = runSingleStreamReference(refDec, prompts[i], maxNewTokens, maxKvLen);
            refDec.close();
        }

        SameDiff decoder = buildSyntheticHybridDecoder(881234L, true);
        ContinuousBatchConfig cfg = ContinuousBatchConfig.builder()
                .maxStreams(4)
                .maxContextLength(maxKvLen)
                .blockSize(8)
                .prefillChunkSize(16)
                .maxPrefillChunksPerTick(4)
                .enablePrefixSharing(false)
                .enablePersistentPrefixCache(false)
                .enableKvPreemption(false)
                .availableMemoryBytesOverride(4L * 1024L * 1024L * 1024L)
                .build();
        HybridStatefulStepBackend backend = new HybridStatefulStepBackend(
                decoder, ModelIOConfig.discover(decoder), GenerationPipelineConfig.builder().build(),
                4, maxKvLen);
        assertTrue(backend.isPerBatchPositionsEnabled(),
                "Round 188 native backend must auto-detect per-batch [B] position_offset/cache_position support");

        try (ContinuousBatchEngine engine = new ContinuousBatchEngine(
                cfg, backend, null,
                GenerationPipeline.ModelMetadata.empty().withGeometry(maxKvLen, 2, NUM_HEADS, NUM_HEADS, HEAD_DIM, VOCAB_SIZE, 0L, 0),
                2, NUM_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {
            List<CompletableFuture<GenerationResult>> futures = new ArrayList<>();
            for (int[] p : prompts) {
                futures.add(engine.submitTokenIds(p, maxNewTokens, SamplingConfig.greedy(), null));
            }
            engine.drainAll();

            for (int i = 0; i < prompts.length; i++) {
                assertArrayEquals(refs[i], futures.get(i).join().getTokenIds(),
                        "Heterogeneous C4 stream " + i + " (len=" + prompts[i].length
                                + ") must match single-stream reference bit-for-bit");
            }
            assertTrue(backend.getHeterogeneousBatchGroupExecutions() >= maxNewTokens - 1,
                    "Expected heterogeneous single-pass B=4 decode executions >= " + (maxNewTokens - 1)
                            + ", got " + backend.getHeterogeneousBatchGroupExecutions());
        }
        assertTrue(backend.isClosed());
        decoder.close();
    }
}
