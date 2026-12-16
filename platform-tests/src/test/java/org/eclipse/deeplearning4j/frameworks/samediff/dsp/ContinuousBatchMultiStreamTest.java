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
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.batch.BatchRequestOptions;
import org.eclipse.deeplearning4j.llm.generation.batch.ContinuousBatchConfig;
import org.eclipse.deeplearning4j.llm.generation.batch.ContinuousBatchEngine;
import org.eclipse.deeplearning4j.llm.generation.batch.ContinuousBatchScheduler;
import org.eclipse.deeplearning4j.llm.generation.batch.StreamingStopFilter;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.LLaMAArchitecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end multi-stream continuous batching parity and contract tests on a real 2-layer GQA
 * {@link LLaMAArchitecture} transformer:
 * <ul>
 *   <li>Exact token-for-token parity between single-stream {@link LLaMAArchitecture#buildGraph}
 *       and multi-stream {@link ContinuousBatchEngine} backed by {@link LLaMAArchitecture#buildPagedDecodeGraph}</li>
 *   <li>Dynamic slot reuse ({@code 4} requests on {@code maxStreams=2})</li>
 *   <li>Chunked prefill interleaving ({@code prefillChunkSize=3})</li>
 *   <li>Zero-copy ref-counted prefix block sharing ({@link PagedKVCache#sharePrefixBlocks})</li>
 *   <li>Batched paged KV append, deterministic sequence rollback, cancellation, and fail-closed admission</li>
 * </ul>
 */
class ContinuousBatchMultiStreamTest {

    private static final int NUM_LAYERS = 2;
    private static final int HIDDEN = 16;
    private static final int NUM_HEADS = 4;
    private static final int NUM_KV_HEADS = 2;
    private static final int HEAD_DIM = 4;
    private static final int FF_DIM = 24;
    private static final int VOCAB = 32;
    private static final int BLOCK_SIZE = 4;

    private static INDArray detWeight(int seed, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] data = new float[(int) n];
        for (int i = 0; i < n; i++) {
            data[i] = (float) (0.25 * Math.sin(0.43 * i + 1.17 * seed + 0.19 * Math.cos(0.71 * i * seed)));
        }
        return Nd4j.createFromArray(data).reshape(shape);
    }

    private static INDArray onesWeight(long... shape) {
        return Nd4j.ones(DataType.FLOAT, shape);
    }

    private static ArchitectureConfig llamaConfig() {
        return ArchitectureConfig.builder()
                .numLayers(NUM_LAYERS)
                .hiddenSize(HIDDEN)
                .numAttentionHeads(NUM_HEADS)
                .numKVHeads(NUM_KV_HEADS)
                .headDim(HEAD_DIM)
                .intermediateSize(FF_DIM)
                .vocabSize(VOCAB)
                .contextLength(64)
                .layerNormEpsilon(1e-5f)
                .useRotaryEmbeddings(true)
                .ropeType(0)
                .ropeFreqBase(10000.0f)
                .ropeDimensionCount(HEAD_DIM)
                .build();
    }

    private static Map<String, INDArray> llamaWeights() {
        Map<String, INDArray> w = new HashMap<>();
        w.put("token_embd.weight", detWeight(1, VOCAB, HIDDEN));
        w.put("output_norm.weight", onesWeight(HIDDEN));
        w.put("output.weight", detWeight(2, VOCAB, HIDDEN));
        for (int l = 0; l < NUM_LAYERS; l++) {
            String p = "blk." + l;
            int s = 10 + l * 20;
            w.put(p + ".attn_norm.weight", onesWeight(HIDDEN));
            w.put(p + ".attn_q.weight", detWeight(s + 1, NUM_HEADS * HEAD_DIM, HIDDEN));
            w.put(p + ".attn_k.weight", detWeight(s + 2, NUM_KV_HEADS * HEAD_DIM, HIDDEN));
            w.put(p + ".attn_v.weight", detWeight(s + 3, NUM_KV_HEADS * HEAD_DIM, HIDDEN));
            w.put(p + ".attn_output.weight", detWeight(s + 4, HIDDEN, NUM_HEADS * HEAD_DIM));
            w.put(p + ".ffn_norm.weight", onesWeight(HIDDEN));
            w.put(p + ".ffn_gate.weight", detWeight(s + 5, FF_DIM, HIDDEN));
            w.put(p + ".ffn_up.weight", detWeight(s + 6, FF_DIM, HIDDEN));
            w.put(p + ".ffn_down.weight", detWeight(s + 7, HIDDEN, FF_DIM));
        }
        return w;
    }

    private static Map<String, INDArray> cloneWeights(Map<String, INDArray> src) {
        Map<String, INDArray> copy = new HashMap<>();
        for (Map.Entry<String, INDArray> e : src.entrySet()) {
            copy.put(e.getKey(), e.getValue().dup('c'));
        }
        return copy;
    }

    /** Single-stream gold-standard greedy decode using LLaMAArchitecture.buildGraph directly. */
    private static int[] runSingleStreamReference(SameDiff graph, int[] prompt, int maxNewTokens) {
        int maxKv = prompt.length + maxNewTokens + 1;
        INDArray[] kCaches = new INDArray[NUM_LAYERS];
        INDArray[] vCaches = new INDArray[NUM_LAYERS];
        for (int l = 0; l < NUM_LAYERS; l++) {
            kCaches[l] = Nd4j.zeros(DataType.FLOAT, 1, maxKv, NUM_KV_HEADS, HEAD_DIM);
            vCaches[l] = Nd4j.zeros(DataType.FLOAT, 1, maxKv, NUM_KV_HEADS, HEAD_DIM);
        }
        int[] generated = new int[maxNewTokens];
        try {
            // Prefill full prompt in one monolithic pass
            long[] pLong = new long[prompt.length];
            for (int i = 0; i < prompt.length; i++) pLong[i] = prompt[i];
            INDArray logits = runSingleStep(graph, pLong, 0, maxKv, kCaches, vCaches);
            generated[0] = argmax(logits.get(NDArrayIndex.point(0), NDArrayIndex.point(prompt.length - 1), NDArrayIndex.all()));
            logits.close();

            int pos = prompt.length;
            for (int step = 1; step < maxNewTokens; step++) {
                INDArray stepLogits = runSingleStep(graph, new long[]{generated[step - 1]}, pos, maxKv, kCaches, vCaches);
                generated[step] = argmax(stepLogits.get(NDArrayIndex.point(0), NDArrayIndex.point(0), NDArrayIndex.all()));
                stepLogits.close();
                pos++;
            }
            return generated;
        } finally {
            for (int l = 0; l < NUM_LAYERS; l++) {
                kCaches[l].close();
                vCaches[l].close();
            }
        }
    }

    private static INDArray runSingleStep(SameDiff graph, long[] tokenIds, int pos, int maxKv,
                                          INDArray[] kCaches, INDArray[] vCaches) {
        int seq = tokenIds.length;
        float[] maskData = new float[seq * maxKv];
        for (int q = 0; q < seq; q++) {
            int maxVis = pos + q;
            for (int k = 0; k < maxKv; k++) {
                maskData[q * maxKv + k] = k <= maxVis ? 0.0f : -1e9f;
            }
        }
        Map<String, INDArray> feeds = new HashMap<>();
        INDArray inIds = Nd4j.createFromArray(tokenIds).reshape(1, seq);
        INDArray posOff = Nd4j.scalar(DataType.INT64, (long) pos);
        INDArray cachePos = Nd4j.scalar(DataType.INT64, (long) pos);
        INDArray actualLen = Nd4j.scalar(DataType.INT64, (long) seq);
        INDArray mask = Nd4j.create(maskData, new long[]{1, 1, seq, maxKv}, 'c');
        feeds.put("input_ids", inIds);
        feeds.put("position_offset", posOff);
        feeds.put("cache_position", cachePos);
        feeds.put("actual_sequence_length", actualLen);
        feeds.put("_causal_mask", mask);
        for (int l = 0; l < NUM_LAYERS; l++) {
            feeds.put("past_key_values." + l + ".key", kCaches[l]);
            feeds.put("past_key_values." + l + ".value", vCaches[l]);
        }
        try {
            Map<String, INDArray> out = graph.output(feeds, "lm_logits");
            return out.get("lm_logits").dup('c');
        } finally {
            inIds.close();
            posOff.close();
            cachePos.close();
            actualLen.close();
            mask.close();
        }
    }

    private static int argmax(INDArray vec) {
        float[] vals = vec.toFloatVector();
        int best = 0;
        float bestVal = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < vals.length; i++) {
            if (vals[i] > bestVal) {
                bestVal = vals[i];
                best = i;
            }
        }
        return best;
    }

    @Test
    @DisplayName("Multi-stream ContinuousBatchEngine with PagedAttentionForward matches single-stream LLaMA token-for-token")
    void multiStreamPagedContinuousBatchMatchesSingleStreamLLaMAExactly() {
        ArchitectureConfig cfg = llamaConfig();
        Map<String, INDArray> baseWeights = llamaWeights();
        LLaMAArchitecture arch = new LLaMAArchitecture();
        ConversionOptions opts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .pagedKvAttention(true)
                .pagedKvBlockSize(BLOCK_SIZE)
                .build();

        // 4 prompts of different lengths: prompt 2 shares a full 4-token block with prompt 0;
        // prompt 3 exceeds prefillChunkSize=3 so chunked prefill interleaves with active decoders.
        int[][] prompts = new int[][]{
                {1, 5, 9, 13, 17, 21},
                {2, 6, 10},
                {1, 5, 9, 13, 25, 29},
                {3, 7, 11, 15, 19, 23, 27}
        };
        int[] budgets = new int[]{5, 4, 4, 3};

        int[][] expected = new int[prompts.length][];
        try (SameDiff refGraph = arch.buildGraph(cfg, cloneWeights(baseWeights), opts)) {
            for (int i = 0; i < prompts.length; i++) {
                expected[i] = runSingleStreamReference(refGraph, prompts[i], budgets[i]);
            }
        }

        ContinuousBatchConfig batchCfg = ContinuousBatchConfig.builder()
                .maxStreams(2)
                .maxContextLength(32)
                .blockSize(BLOCK_SIZE)
                .prefillChunkSize(3)
                .maxPrefillChunksPerTick(1)
                .bucketBatchSizes(new int[]{1, 2})
                .enablePrefixSharing(true)
                .ropeFreqBase(cfg.getRopeFreqBase())
                .ropeFreqScale(1.0)
                .ropeRotaryDims(HEAD_DIM)
                .build();

        try (SameDiff prefillGraph = arch.buildGraph(cfg, cloneWeights(baseWeights), opts);
             SameDiff pagedDecodeGraph = arch.buildPagedDecodeGraph(cfg, cloneWeights(baseWeights), opts);
             ContinuousBatchEngine engine = new ContinuousBatchEngine(
                     batchCfg,
                     new ContinuousBatchEngine.PagedSameDiffStepBackend(
                             prefillGraph, pagedDecodeGraph,
                             NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                             cfg.getRopeFreqBase(), 1.0, HEAD_DIM),
                     null,
                     GenerationPipeline.ModelMetadata.empty(),
                     NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                     Collections.emptySet())) {

            List<CompletableFuture<GenerationResult>> futures = new ArrayList<>();
            List<List<Integer>> streamedPerReq = new ArrayList<>();
            for (int i = 0; i < prompts.length; i++) {
                List<Integer> streamed = new ArrayList<>();
                streamedPerReq.add(streamed);
                futures.add(engine.submitTokenIds(prompts[i], budgets[i], SamplingConfig.greedy(), streamed::add));
            }

            engine.drainAll();

            for (int i = 0; i < prompts.length; i++) {
                assertTrue(futures.get(i).isDone(), "Request " + i + " must complete");
                GenerationResult res = futures.get(i).join();
                assertEquals(GenerationResult.FinishReason.MAX_TOKENS, res.getFinishReason());
                assertArrayEquals(expected[i], res.getTokenIds(),
                        "Multi-stream paged output diverged from single-stream reference on request " + i);
                int[] streamedArr = streamedPerReq.get(i).stream().mapToInt(Integer::intValue).toArray();
                assertArrayEquals(expected[i], streamedArr,
                        "Streaming callback tokens diverged on request " + i);
            }

            ContinuousBatchEngine.EngineStats stats = engine.getStats();
            assertEquals(4L, stats.getRequestsCompleted());
            assertTrue(stats.getBatchedDecodeSteps() > 0, "Expected batched decode steps");
            assertTrue(stats.averageDecodeBatchSize() > 1.0,
                    "Expected multi-stream batching average > 1.0, got " + stats.averageDecodeBatchSize());
            assertTrue(stats.getPrefillChunksExecuted() > prompts.length,
                    "Expected chunked prefill to split long prompts across multiple chunks");
            assertTrue(stats.getPrefixBlocksShared() >= 1L && stats.getPrefixTokensSkipped() >= BLOCK_SIZE,
                    "Expected zero-copy prefix sharing on shared 4-token prompt prefix");

            // Every physical KV block across all layers must be returned to the free pool.
            for (int l = 0; l < NUM_LAYERS; l++) {
                PagedKVCache cache = engine.getLayerKvCache(l);
                assertEquals(cache.getNumBlocks(), cache.getNumFreeBlocks(),
                        "Layer " + l + " leaked physical KV blocks after drainAll()");
            }
        } finally {
            for (INDArray w : baseWeights.values()) {
                if (!w.wasClosed()) w.close();
            }
        }
    }

    @Test
    @DisplayName("PagedKVCache appendBatch/rollbackSequence, request cancellation, and fail-closed admission")
    void pagedBatchAppendRollbackCancellationAndFailClosedAdmission() {
        // 1. PagedKVCache.appendBatch + rollbackSequence frees trailing blocks cleanly
        try (PagedKVCache cache = new PagedKVCache(4, 16, 2, 4, 4, DataType.FLOAT, 1.25)) {
            int totalBlocks = cache.getNumBlocks();
            INDArray kBatch = Nd4j.ones(DataType.FLOAT, 2, 5, 2, 4);
            INDArray vBatch = Nd4j.ones(DataType.FLOAT, 2, 5, 2, 4);
            try {
                cache.appendBatch(new int[]{0, 2}, kBatch, vBatch);
            } finally {
                kBatch.close();
                vBatch.close();
            }
            assertEquals(5, cache.getSequenceLength(0));
            assertEquals(0, cache.getSequenceLength(1));
            assertEquals(5, cache.getSequenceLength(2));
            assertEquals(totalBlocks - 4, cache.getNumFreeBlocks(), "2 sequences * 2 blocks each = 4 blocks allocated");

            // Roll back slot 2 from length 5 -> length 3 (frees trailing block #1)
            int freed = cache.rollbackSequence(2, 3);
            assertEquals(1, freed);
            assertEquals(3, cache.getSequenceLength(2));
            assertEquals(totalBlocks - 3, cache.getNumFreeBlocks());

            cache.freeSequence(0);
            cache.freeSequence(2);
            assertEquals(totalBlocks, cache.getNumFreeBlocks());
        }

        // 2. Fail-closed admission refuses impossible maxStreams * maxContextLength before allocating pools
        GenerationPipeline.ModelMetadata bigModel = GenerationPipeline.ModelMetadata.of(
                        1, 2, 0, Boolean.TRUE, null, Collections.singleton(2), Collections.singleton(1))
                .withGeometry(131072, 32, 32, 4096, 8, 128, 0L, 2);
        ContinuousBatchConfig impossibleCfg = ContinuousBatchConfig.builder()
                .maxStreams(16)
                .maxContextLength(131072)
                .failClosedMemoryAdmission(true)
                .availableMemoryBytesOverride(1L * 1024L * 1024L * 1024L)
                .build();
        ContinuousBatchEngine.BatchStepBackend dummyBackend = new ContinuousBatchEngine.BatchStepBackend() {
            @Override
            public INDArray prefillChunk(int slotIdx, int[] chunkTokenIds, int startPosition, PagedKVCache[] layerCaches) {
                return Nd4j.zeros(DataType.FLOAT, 16);
            }

            @Override
            public INDArray decodeBatch(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                        int bucketBatchSize, PagedKVCache[] layerCaches) {
                return Nd4j.zeros(DataType.FLOAT, activeSlots.length, 16);
            }
        };
        assertThrows(IllegalStateException.class, () -> new ContinuousBatchEngine(
                impossibleCfg, dummyBackend, null, bigModel, 2, 2, 4, DataType.FLOAT, Collections.emptySet()));

        // 3. Cancellation reclaims slot & KV blocks on next tick
        ContinuousBatchConfig cancelCfg = ContinuousBatchConfig.builder()
                .maxStreams(2)
                .maxContextLength(16)
                .blockSize(4)
                .prefillChunkSize(4)
                .enablePrefixSharing(false)
                .build();
        try (ContinuousBatchEngine engine = new ContinuousBatchEngine(
                cancelCfg, dummyBackend, null, GenerationPipeline.ModelMetadata.empty(),
                1, 2, 4, DataType.FLOAT, Collections.emptySet())) {
            CompletableFuture<GenerationResult> f0 = engine.submitTokenIds(new int[]{1, 2}, 4, SamplingConfig.greedy(), null);
            assertTrue(engine.cancel(0));
            engine.drainAll();
            assertEquals(GenerationResult.FinishReason.CANCELLED, f0.join().getFinishReason());
            assertEquals(1L, engine.getStats().getRequestsCancelled());
            assertEquals(engine.getLayerKvCache(0).getNumBlocks(), engine.getLayerKvCache(0).getNumFreeBlocks());
        }
    }

    @Test
    @DisplayName("Persistent LRU prefix cache, priority + backpressure + deadlines, N-gram speculation, and streaming stop holdback")
    void realtimeServingControlsPersistentPrefixPriorityBackpressureSpeculationAndStopHoldback() {
        // 1. StreamingStopFilter never leaks partial stop tokens spanning multiple chunks
        StreamingStopFilter filter = new StreamingStopFilter(List.of("</tool>", "STOP"));
        StringBuilder emitted = new StringBuilder();
        emitted.append(filter.push("Hello "));
        emitted.append(filter.push("<"));
        emitted.append(filter.push("/to"));
        assertEquals("Hello ", emitted.toString(), "partial stop prefix must be held back");
        emitted.append(filter.push("ol>ignored tail"));
        assertTrue(filter.isStopped());
        assertEquals("</tool>", filter.getMatchedStopSequence());
        assertEquals("Hello ", emitted.toString(), "stop sequence and tail must never leak");

        // 2. Persistent LRU prefix cache survives idle gap after first request finishes + LRU evicts under pressure
        ContinuousBatchEngine.BatchStepBackend deterministicBackend = new ContinuousBatchEngine.BatchStepBackend() {
            @Override
            public INDArray prefillChunk(int slotIdx, int[] chunkTokenIds, int startPosition, PagedKVCache[] layerCaches) {
                INDArray k = Nd4j.ones(DataType.FLOAT, chunkTokenIds.length, 2, 4);
                INDArray v = Nd4j.ones(DataType.FLOAT, chunkTokenIds.length, 2, 4);
                try {
                    layerCaches[0].append(slotIdx, k, v);
                } finally {
                    k.close();
                    v.close();
                }
                INDArray logits = Nd4j.zeros(DataType.FLOAT, 16);
                // Emit token 2 (which matches repeating 2,3,4 pattern for N-gram speculation test)
                logits.putScalar(2, 10.0f);
                return logits;
            }

            @Override
            public INDArray decodeBatch(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                        int bucketBatchSize, PagedKVCache[] layerCaches) {
                INDArray k = Nd4j.ones(DataType.FLOAT, activeSlots.length, 1, 2, 4);
                INDArray v = Nd4j.ones(DataType.FLOAT, activeSlots.length, 1, 2, 4);
                try {
                    layerCaches[0].appendBatch(activeSlots, k, v);
                } finally {
                    k.close();
                    v.close();
                }
                INDArray logits = Nd4j.zeros(DataType.FLOAT, activeSlots.length, 16);
                for (int i = 0; i < activeSlots.length; i++) {
                    int next = (inputTokenIds[i] == 2) ? 3 : ((inputTokenIds[i] == 3) ? 4 : 2);
                    logits.putScalar(new int[]{i, next}, 10.0f);
                }
                return logits;
            }
        };

        ContinuousBatchConfig cfg = ContinuousBatchConfig.builder()
                .maxStreams(1)
                .maxContextLength(32)
                .blockSize(4)
                .prefillChunkSize(8)
                .maxQueueDepth(2)
                .enablePrefixSharing(true)
                .enablePersistentPrefixCache(true)
                .enableNgramSpeculation(true)
                .speculativeNgramSize(2)
                .speculativeDraftTokens(3)
                .build();

        try (ContinuousBatchEngine engine = new ContinuousBatchEngine(
                cfg, deterministicBackend, null, GenerationPipeline.ModelMetadata.empty(),
                1, 2, 4, DataType.FLOAT, Collections.emptySet())) {
            // Turn 1: fills & registers persistent prefix block [1, 2, 3, 4], then finishes (idle gap!)
            int[] prompt1 = new int[]{1, 2, 3, 4, 2, 3};
            CompletableFuture<GenerationResult> turn1 = engine.submitTokenIds(
                    prompt1, 6, SamplingConfig.greedy(), null);
            engine.drainAll();
            assertEquals(GenerationResult.FinishReason.MAX_TOKENS, turn1.join().getFinishReason());
            assertTrue(engine.getResidentPrefixBlockCount() >= 1,
                    "Completed turn must retain full prefix blocks in persistent LRU pool");
            assertTrue(engine.getEvictablePrefixBlockCount() >= 1,
                    "Idle prefix blocks must sit in evictable LRU queue");

            // Turn 2 (after idle gap): must hit persistent prefix cache with zero-copy reuse!
            int[] prompt2 = new int[]{1, 2, 3, 4, 5, 6};
            CompletableFuture<GenerationResult> turn2 = engine.submitTokenIds(
                    prompt2, 4, SamplingConfig.greedy(), null);
            engine.drainAll();
            assertEquals(GenerationResult.FinishReason.MAX_TOKENS, turn2.join().getFinishReason());
            assertTrue(engine.getStats().getPersistentPrefixHits() >= 1L,
                    "Sequential turn after idle gap must hit persistent LRU prefix cache");
            assertTrue(engine.getStats().getSpeculativeTokensProposed() >= 1L
                            && engine.getStats().getSpeculativeTokensAccepted() >= 1L,
                    "Repeating prompt pattern must trigger and accept N-gram speculative drafts");

            // 3. Priority ordering + maxQueueDepth=2 backpressure (QueueFullException) + deadline expiration
            List<Integer> completionOrder = new ArrayList<>();
            CompletableFuture<GenerationResult> lowPri = engine.submitTokenIds(
                    new int[]{7, 8}, 2, SamplingConfig.greedy(), null,
                    BatchRequestOptions.builder().priority(1).build());
            lowPri.thenRun(() -> completionOrder.add(1));

            CompletableFuture<GenerationResult> highPri = engine.submitTokenIds(
                    new int[]{9, 10}, 2, SamplingConfig.greedy(), null,
                    BatchRequestOptions.builder().priority(10).build());
            highPri.thenRun(() -> completionOrder.add(10));

            // 3rd waiting item exceeds maxQueueDepth=2 -> must throw QueueFullException (HTTP 429)
            assertThrows(ContinuousBatchScheduler.QueueFullException.class, () ->
                    engine.submitTokenIds(new int[]{11, 12}, 2, SamplingConfig.greedy(), null));

            engine.drainAll();
            assertEquals(List.of(10, 1), completionOrder,
                    "Higher priority request must be scheduled ahead of lower priority request");

            // Already-expired deadline must be evicted cleanly without running prefill
            CompletableFuture<GenerationResult> expired = engine.submitTokenIds(
                    new int[]{13, 14}, 2, SamplingConfig.greedy(), null,
                    BatchRequestOptions.builder().deadlineEpochMs(System.currentTimeMillis() - 1000L).build());
            engine.drainAll();
            assertEquals(GenerationResult.FinishReason.CANCELLED, expired.join().getFinishReason());
            assertTrue(engine.getStats().getRequestsExpired() >= 1L);

            // Rolling SLO latency stats must be populated
            assertTrue(engine.getStats().getTtftP50Ms() >= 0.0);
            assertTrue(engine.getStats().getItlP50Ms() >= 0.0);
            assertTrue(engine.getKvPoolUtilization() >= 0.0 && engine.getKvPoolUtilization() <= 1.0);
        }
    }

    @Test
    @DisplayName("Host-RAM KV swap preemption (zero recompute), single-pass speculative verify, logit_bias, and logprobs")
    void hostSwapPreemptionSinglePassSpeculationAndLogprobsWorkEndToEnd() {
        // 1. Host-RAM KV swap-out / swap-in preemption under tight block budget (3 total blocks for 2 streams)
        ContinuousBatchEngine.BatchStepBackend swapBackend = new ContinuousBatchEngine.BatchStepBackend() {
            @Override
            public INDArray prefillChunk(int slotIdx, int[] chunkTokenIds, int startPosition, PagedKVCache[] layerCaches) {
                INDArray k = Nd4j.ones(DataType.FLOAT, chunkTokenIds.length, 2, 4).mul(slotIdx + 1);
                INDArray v = Nd4j.ones(DataType.FLOAT, chunkTokenIds.length, 2, 4).mul(slotIdx + 1);
                try {
                    layerCaches[0].append(slotIdx, k, v);
                } finally {
                    k.close();
                    v.close();
                }
                INDArray logits = Nd4j.zeros(DataType.FLOAT, 16);
                logits.putScalar(3, 10.0f);
                return logits;
            }

            @Override
            public INDArray decodeBatch(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                        int bucketBatchSize, PagedKVCache[] layerCaches) {
                INDArray k = Nd4j.ones(DataType.FLOAT, activeSlots.length, 1, 2, 4);
                INDArray v = Nd4j.ones(DataType.FLOAT, activeSlots.length, 1, 2, 4);
                try {
                    layerCaches[0].appendBatch(activeSlots, k, v);
                } finally {
                    k.close();
                    v.close();
                }
                INDArray logits = Nd4j.zeros(DataType.FLOAT, activeSlots.length, 16);
                for (int i = 0; i < activeSlots.length; i++) {
                    logits.putScalar(new int[]{i, (inputTokenIds[i] + 1) % 12}, 10.0f);
                }
                return logits;
            }
        };

        // maxStreams=2, maxContextLength=8, blockSize=4, headroom=0.75 => 3 physical blocks total
        ContinuousBatchConfig swapCfg = ContinuousBatchConfig.builder()
                .maxStreams(2)
                .maxContextLength(8)
                .blockSize(4)
                .prefillChunkSize(8)
                .poolHeadroomFactor(0.75)
                .enablePrefixSharing(false)
                .enableKvPreemption(true)
                .enableKvHostSwap(true)
                .build();

        try (ContinuousBatchEngine engine = new ContinuousBatchEngine(
                swapCfg, swapBackend, null, GenerationPipeline.ModelMetadata.empty(),
                1, 2, 4, DataType.FLOAT, Collections.emptySet())) {
            assertEquals(3, engine.getLayerKvCache(0).getNumBlocks());

            // Low-priority request consumes 2 of 3 blocks and enters DECODE after tick 1
            CompletableFuture<GenerationResult> lowPri = engine.submitTokenIds(
                    new int[]{1, 2, 3, 4, 5}, 3, SamplingConfig.greedy(), null,
                    BatchRequestOptions.builder().priority(1).build());
            engine.step();
            assertEquals(1, engine.getLayerKvCache(0).getNumFreeBlocks(),
                    "Low-priority stream must hold 2 blocks, leaving 1 free");

            // High-priority request needs 2 blocks -> must swap out lowPri to host RAM and run immediately
            CompletableFuture<GenerationResult> highPri = engine.submitTokenIds(
                    new int[]{6, 7, 8, 9, 10}, 2, SamplingConfig.greedy(), null,
                    BatchRequestOptions.builder().priority(10).build());
            engine.drainAll();

            GenerationResult lowRes = lowPri.join();
            GenerationResult highRes = highPri.join();
            assertEquals(GenerationResult.FinishReason.MAX_TOKENS, highRes.getFinishReason());
            assertEquals(GenerationResult.FinishReason.MAX_TOKENS, lowRes.getFinishReason());
            assertEquals(3, lowRes.getTokenIds().length,
                    "Host-swapped stream must retain pre-preemption tokens and complete its full budget");
            assertTrue(engine.getStats().getKvSwapOuts() >= 1L, "Expected at least 1 KV host swap-out");
            assertTrue(engine.getStats().getKvSwapIns() >= 1L, "Expected at least 1 KV host swap-in");
            assertEquals(2L, engine.getStats().getPrefillChunksExecuted(),
                    "Host swap-in must resume directly in DECODE with ZERO recompute prefill chunks");

            // 2. logit_bias + includeLogprobs / topLogprobs
            CompletableFuture<GenerationResult> biased = engine.submitTokenIds(
                    new int[]{1, 2}, 3, SamplingConfig.greedy(), null,
                    BatchRequestOptions.builder()
                            .logitBias(Map.of(9, 50.0f))
                            .includeLogprobs(true)
                            .topLogprobs(3)
                            .build());
            engine.drainAll();
            GenerationResult biasRes = biased.join();
            assertEquals(3, biasRes.getTokenIds().length);
            for (int tok : biasRes.getTokenIds()) {
                assertEquals(9, tok, "logitBias=+50 on token 9 must force token 9 at every step");
            }
            assertEquals(3, biasRes.getTokenLogprobs().size());
            for (GenerationResult.TokenLogprob tlp : biasRes.getTokenLogprobs()) {
                assertEquals(9, tlp.getTokenId());
                assertTrue(tlp.getLogprob() <= 0.0 && Double.isFinite(tlp.getLogprob()));
                assertEquals(3, tlp.getTopLogprobs().size());
                assertEquals(9, tlp.getTopLogprobs().get(0).getTokenId());
            }
        }

        // 3. Single-pass PagedSameDiffStepBackend.verifyDraftTokens returns [1 + K, vocabSize] in one pass
        ArchitectureConfig archCfg = llamaConfig();
        Map<String, INDArray> weights = llamaWeights();
        LLaMAArchitecture llama = new LLaMAArchitecture();
        ConversionOptions convOpts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .pagedKvAttention(true)
                .pagedKvBlockSize(BLOCK_SIZE)
                .build();
        try (SameDiff prefillGraph = llama.buildGraph(archCfg, cloneWeights(weights), convOpts);
             SameDiff pagedDecodeGraph = llama.buildPagedDecodeGraph(archCfg, cloneWeights(weights), convOpts)) {
            ContinuousBatchEngine.PagedSameDiffStepBackend pagedBackend =
                    new ContinuousBatchEngine.PagedSameDiffStepBackend(
                            prefillGraph, pagedDecodeGraph,
                            NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                            archCfg.getRopeFreqBase(), 1.0, HEAD_DIM);
            PagedKVCache[] caches = new PagedKVCache[NUM_LAYERS];
            for (int l = 0; l < NUM_LAYERS; l++) {
                caches[l] = new PagedKVCache(1, 32, NUM_KV_HEADS, HEAD_DIM, BLOCK_SIZE, DataType.FLOAT, 1.0);
            }
            try {
                try (INDArray pLogits = pagedBackend.prefillChunk(0, new int[]{1, 2, 3}, 0, caches)) {
                    assertTrue(pLogits != null && pLogits.length() == VOCAB);
                }
                int[] drafts = new int[]{5, 6};
                try (INDArray verifyLogits = pagedBackend.verifyDraftTokens(0, 4, drafts, 3, caches)) {
                    assertArrayEquals(new long[]{3, VOCAB}, verifyLogits.shape(),
                            "Single-pass verifyDraftTokens must return [1 + K, vocabSize]");
                    assertEquals(6, caches[0].getSequenceLength(0),
                            "Single-pass verifyDraftTokens must append anchor + all draft K/V positions");
                }
            } finally {
                for (PagedKVCache c : caches) {
                    c.close();
                }
            }
        } finally {
            for (INDArray w : weights.values()) {
                if (w != null && !w.wasClosed()) {
                    w.close();
                }
            }
        }
    }
}
