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

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.batch.BatchRequestOptions;
import org.eclipse.deeplearning4j.llm.generation.batch.ContinuousBatchConfig;
import org.eclipse.deeplearning4j.llm.generation.batch.ContinuousBatchEngine;
import org.eclipse.deeplearning4j.llm.generation.batch.DisaggregatedPrefillDecodeRouter;
import org.eclipse.deeplearning4j.llm.generation.batch.MultiLoraAdapterRegistry;
import org.eclipse.deeplearning4j.llm.generation.batch.TensorParallelBatchCoordinator;
import org.eclipse.deeplearning4j.llm.generation.constraint.JsonSchemaConstraint;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.kvcache.QuantizedPagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.DeepSeek2Architecture;
import org.nd4j.ggml.architecture.GemmaArchitecture;
import org.nd4j.ggml.architecture.LLaMAArchitecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tier 3 real-time serving verification & live concurrent serving soak benchmark covering:
 * <ol>
 *   <li>Active-tier quantized paged KV pools (INT8 & INT4 compression ratio + multi-stream decode)</li>
 *   <li>Draft-model & MTP/NextN speculative decoding with lossless single-pass verification</li>
 *   <li>Multi-rank Tensor Parallelism (column-parallel vocab AllGather & row-parallel AllReduce-Sum)</li>
 *   <li>Disaggregated Prefill-Decode (PD) KV snapshot handoff with zero recomputation</li>
 *   <li>Gemma 4 shared-KV & DeepSeek-V2/V3 MLA paged decode graphs + PEFT SafeTensors LoRA loading</li>
 *   <li>Concurrent 24-request serving soak benchmark reporting TTFT/ITL/tok-s & zero KV leaks</li>
 * </ol>
 */
@Slf4j
@DisplayName("Continuous Batching Tier 3 Serving & Soak Benchmark")
public class ContinuousBatchServingBenchmarkTest {

    private static final int VOCAB = 16;
    private static final int HIDDEN = 16;
    private static final int NUM_HEADS = 4;
    private static final int NUM_KV_HEADS = 2;
    private static final int HEAD_DIM = 4;
    private static final int FF_DIM = 24;
    private static final int NUM_LAYERS = 2;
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

    private static Map<String, INDArray> llamaWeights() {
        Map<String, INDArray> w = new HashMap<>();
        w.put("token_embd.weight", detWeight(1, VOCAB, HIDDEN));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, HIDDEN));
        w.put("output.weight", detWeight(2, VOCAB, HIDDEN));
        for (int l = 0; l < NUM_LAYERS; l++) {
            String p = "blk." + l;
            int s = 10 + l * 20;
            w.put(p + ".attn_norm.weight", Nd4j.ones(DataType.FLOAT, HIDDEN));
            w.put(p + ".attn_q.weight", detWeight(s + 1, NUM_HEADS * HEAD_DIM, HIDDEN));
            w.put(p + ".attn_k.weight", detWeight(s + 2, NUM_KV_HEADS * HEAD_DIM, HIDDEN));
            w.put(p + ".attn_v.weight", detWeight(s + 3, NUM_KV_HEADS * HEAD_DIM, HIDDEN));
            w.put(p + ".attn_output.weight", detWeight(s + 4, HIDDEN, NUM_HEADS * HEAD_DIM));
            w.put(p + ".ffn_norm.weight", Nd4j.ones(DataType.FLOAT, HIDDEN));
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

    private static void closeWeights(Map<String, INDArray> map) {
        for (INDArray w : map.values()) {
            if (w != null && !w.wasClosed()) w.close();
        }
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

    @Test
    @DisplayName("Active-tier INT8 and INT4 quantized paged KV pools compress active VRAM and decode cleanly")
    void activeQuantizedKvPoolInt8AndInt4CompressionAndDecode() {
        ArchitectureConfig archCfg = llamaConfig();
        LLaMAArchitecture llama = new LLaMAArchitecture();
        ConversionOptions convOpts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .pagedKvAttention(true)
                .pagedKvBlockSize(BLOCK_SIZE)
                .build();
        Map<String, INDArray> baseWeights = llamaWeights();

        try {
            for (QuantizedPagedKVCache.QuantFormat fmt : new QuantizedPagedKVCache.QuantFormat[]{
                    QuantizedPagedKVCache.QuantFormat.INT8,
                    QuantizedPagedKVCache.QuantFormat.INT4}) {
                ContinuousBatchConfig cfg = ContinuousBatchConfig.builder()
                        .maxStreams(4)
                        .maxContextLength(32)
                        .blockSize(BLOCK_SIZE)
                        .prefillChunkSize(8)
                        .activeKvQuantFormat(fmt)
                        .kvCacheQuantFormat(fmt)
                        .enablePersistentPrefixCache(true)
                        .ropeFreqBase(archCfg.getRopeFreqBase())
                        .ropeFreqScale(1.0)
                        .ropeRotaryDims(HEAD_DIM)
                        .build();
                try (SameDiff prefill = llama.buildGraph(archCfg, cloneWeights(baseWeights), convOpts);
                     SameDiff decode = llama.buildPagedDecodeGraph(archCfg, cloneWeights(baseWeights), convOpts);
                     ContinuousBatchEngine engine = new ContinuousBatchEngine(
                             cfg,
                             new ContinuousBatchEngine.PagedSameDiffStepBackend(
                                     prefill, decode, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                                     archCfg.getRopeFreqBase(), 1.0, HEAD_DIM),
                             null,
                             GenerationPipeline.ModelMetadata.empty(),
                             NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                             Collections.emptySet())) {
                    assertTrue(engine.getActiveKvMemoryBytes() < engine.getUnquantizedKvMemoryBytes(),
                            "Active quantized KV pool (" + fmt + ") must use less memory than FP32");
                    double ratio = engine.getKvMemoryCompressionRatio();
                    assertTrue(ratio >= (fmt == QuantizedPagedKVCache.QuantFormat.INT4 ? 2.5 : 1.8),
                            "Expected >=1.8x (INT8) / >=2.5x (INT4) compression for " + fmt + ", got " + ratio);

                    CompletableFuture<GenerationResult> f1 = engine.submitTokenIds(
                            new int[]{1, 2, 3, 4, 5}, 4, SamplingConfig.greedy(), null);
                    CompletableFuture<GenerationResult> f2 = engine.submitTokenIds(
                            new int[]{1, 2, 3, 4, 6}, 4, SamplingConfig.greedy(), null);
                    engine.drainAll();

                    GenerationResult r1 = f1.join();
                    GenerationResult r2 = f2.join();
                    assertEquals(4, r1.getTokenIds().length);
                    assertEquals(4, r2.getTokenIds().length);
                    assertEquals(0.0, engine.getKvPoolUtilization(), 1e-6,
                            "Active quantized KV pool must reclaim all blocks on drain");
                }
            }
        } finally {
            closeWeights(baseWeights);
        }
    }

    @Test
    @DisplayName("Draft-model and MTP/NextN speculative proposers achieve lossless greedy token parity")
    void draftModelAndMtpSpeculativeDecodingParity() {
        ArchitectureConfig archCfg = llamaConfig();
        LLaMAArchitecture llama = new LLaMAArchitecture();
        ConversionOptions convOpts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .pagedKvAttention(true)
                .pagedKvBlockSize(BLOCK_SIZE)
                .build();
        Map<String, INDArray> baseWeights = llamaWeights();
        int[] prompt = new int[]{2, 4, 6, 8};
        int maxNew = 6;

        try {
            // 1. Gold-standard non-speculative greedy tokens
            int[] referenceTokens;
            ContinuousBatchConfig refCfg = ContinuousBatchConfig.builder()
                    .maxStreams(2).maxContextLength(32).blockSize(BLOCK_SIZE).prefillChunkSize(8)
                    .enableNgramSpeculation(false)
                    .ropeFreqBase(archCfg.getRopeFreqBase()).ropeFreqScale(1.0).ropeRotaryDims(HEAD_DIM)
                    .build();
            try (SameDiff prefill = llama.buildGraph(archCfg, cloneWeights(baseWeights), convOpts);
                 SameDiff decode = llama.buildPagedDecodeGraph(archCfg, cloneWeights(baseWeights), convOpts);
                 ContinuousBatchEngine refEngine = new ContinuousBatchEngine(
                         refCfg,
                         new ContinuousBatchEngine.PagedSameDiffStepBackend(
                                 prefill, decode, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                                 archCfg.getRopeFreqBase(), 1.0, HEAD_DIM),
                         null, GenerationPipeline.ModelMetadata.empty(),
                         NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {
                CompletableFuture<GenerationResult> fut = refEngine.submitTokenIds(
                        prompt, maxNew, SamplingConfig.greedy(), null);
                refEngine.drainAll();
                referenceTokens = fut.join().getTokenIds();
            }

            // 2. DraftModelBatchProposer (same weights as draft model => 100% acceptance, bit-exact match!)
            ContinuousBatchConfig specCfg = refCfg.toBuilder().speculativeDraftTokens(3).build();
            try (SameDiff prefill = llama.buildGraph(archCfg, cloneWeights(baseWeights), convOpts);
                 SameDiff decode = llama.buildPagedDecodeGraph(archCfg, cloneWeights(baseWeights), convOpts);
                 SameDiff draftPrefill = llama.buildGraph(archCfg, cloneWeights(baseWeights), convOpts);
                 SameDiff draftDecode = llama.buildPagedDecodeGraph(archCfg, cloneWeights(baseWeights), convOpts);
                 ContinuousBatchEngine draftEngine = new ContinuousBatchEngine(
                         specCfg,
                         new ContinuousBatchEngine.PagedSameDiffStepBackend(
                                 prefill, decode, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                                 archCfg.getRopeFreqBase(), 1.0, HEAD_DIM),
                         null, GenerationPipeline.ModelMetadata.empty(),
                         NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {
                ContinuousBatchEngine.PagedSameDiffStepBackend draftBackend =
                        new ContinuousBatchEngine.PagedSameDiffStepBackend(
                                draftPrefill, draftDecode, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                                archCfg.getRopeFreqBase(), 1.0, HEAD_DIM);
                draftEngine.setSpeculativeProposer(new ContinuousBatchEngine.DraftModelBatchProposer(
                        draftBackend, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, 32, BLOCK_SIZE, DataType.FLOAT));
                assertEquals("DRAFT", draftEngine.getSpeculativeDrafterName());

                CompletableFuture<GenerationResult> fut = draftEngine.submitTokenIds(
                        prompt, maxNew, SamplingConfig.greedy(), null);
                draftEngine.drainAll();
                assertArrayEquals(referenceTokens, fut.join().getTokenIds(),
                        "DraftModelBatchProposer must produce bit-identical greedy tokens");
                assertTrue(draftEngine.getStats().getSpeculativeTokensProposed() >= 3L);
                assertEquals(draftEngine.getStats().getSpeculativeTokensProposed(),
                        draftEngine.getStats().getSpeculativeTokensAccepted(),
                        "Identical draft model must achieve 100% speculative acceptance");
            }

            // 3. MtpBatchProposer consuming live model.norm hidden states (even imperfect drafts verify losslessly!)
            AtomicInteger mtpInvocations = new AtomicInteger(0);
            try (SameDiff prefill = llama.buildGraph(archCfg, cloneWeights(baseWeights), convOpts);
                 SameDiff decode = llama.buildPagedDecodeGraph(archCfg, cloneWeights(baseWeights), convOpts);
                 ContinuousBatchEngine mtpEngine = new ContinuousBatchEngine(
                         specCfg,
                         new ContinuousBatchEngine.PagedSameDiffStepBackend(
                                 prefill, decode, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                                 archCfg.getRopeFreqBase(), 1.0, HEAD_DIM),
                         null, GenerationPipeline.ModelMetadata.empty(),
                         NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {
                mtpEngine.setSpeculativeProposer(new ContinuousBatchEngine.MtpBatchProposer(hidden -> {
                    assertEquals(HIDDEN, hidden.length());
                    mtpInvocations.incrementAndGet();
                    return new int[]{referenceTokens[Math.min(2, referenceTokens.length - 1)], 0};
                }));
                assertEquals("MTP", mtpEngine.getSpeculativeDrafterName());

                // First step prefills + enters DECODE; step 2 decodes and captures model.norm; subsequent steps invoke MTP!
                CompletableFuture<GenerationResult> fut = mtpEngine.submitTokenIds(
                        prompt, maxNew, SamplingConfig.greedy(), null);
                mtpEngine.drainAll();
                assertArrayEquals(referenceTokens, fut.join().getTokenIds(),
                        "MtpBatchProposer must remain 100% lossless even on rejected drafts");
                assertTrue(mtpInvocations.get() >= 1, "MTP head must receive live model.norm hidden states");
                assertTrue(mtpEngine.getStats().getSpeculativeTokensProposed() >= 1L);
            }
        } finally {
            closeWeights(baseWeights);
        }
    }

    @Test
    @DisplayName("2-rank Tensor Parallelism (vocab AllGather & AllReduce-Sum) matches 1-rank reference")
    void tensorParallelTwoRankShardedDecodeParity() {
        INDArray fullLmHead = detWeight(77, VOCAB, HIDDEN);
        INDArray[] colShards = TensorParallelBatchCoordinator.shardColumnParallel(fullLmHead, 2);
        INDArray[] rowShards = TensorParallelBatchCoordinator.shardRowParallel(fullLmHead, 2);
        INDArray x = detWeight(88, 3, HIDDEN);

        try (TensorParallelBatchCoordinator tp = new TensorParallelBatchCoordinator(2)) {
            // Verify column-parallel lm_head sharding + AllGather == full matmul
            INDArray refOut = x.mmul(fullLmHead.transpose());
            List<INDArray> colPartials = tp.executeOnAllRanks(List.of(
                    () -> x.mmul(colShards[0].transpose()),
                    () -> x.mmul(colShards[1].transpose())));
            INDArray gathered = tp.allGatherLastDim(colPartials.toArray(new INDArray[0]), true);
            assertEquals(0.0, Transforms.abs(refOut.sub(gathered)).maxNumber().doubleValue(), 1e-4,
                    "Column-parallel AllGather must match unsharded matmul");
            gathered.close();

            // Verify row-parallel sharding + AllReduce-Sum == full matmul
            INDArray[] xSplit = TensorParallelBatchCoordinator.shardRowParallel(x, 2);
            List<INDArray> rowPartials = tp.executeOnAllRanks(List.of(
                    () -> xSplit[0].mmul(rowShards[0].transpose()),
                    () -> xSplit[1].mmul(rowShards[1].transpose())));
            INDArray reduced = tp.allReduceSum(rowPartials.toArray(new INDArray[0]), true);
            assertEquals(0.0, Transforms.abs(refOut.sub(reduced)).maxNumber().doubleValue(), 1e-4,
                    "Row-parallel AllReduce-Sum must match unsharded matmul");
            reduced.close();
            refOut.close();
            for (INDArray s : xSplit) s.close();

            // End-to-end ContinuousBatchEngine running over TensorParallelStepBackend (2 ranks, ALL_GATHER_VOCAB)
            List<PagedKVCache[]> rankCaches = new ArrayList<>();
            List<ContinuousBatchEngine.BatchStepBackend> rankBackends = new ArrayList<>();
            for (int r = 0; r < 2; r++) {
                final int rank = r;
                rankCaches.add(new PagedKVCache[]{new PagedKVCache(4, 32, 1, 4, BLOCK_SIZE, DataType.FLOAT, 1.2)});
                rankBackends.add(new ContinuousBatchEngine.BatchStepBackend() {
                    @Override
                    public boolean supportsMixedPrefillDecode() {
                        return true;
                    }

                    @Override
                    public INDArray prefillChunk(int slotIdx, int[] chunkTokenIds, int startPosition, PagedKVCache[] caches) {
                        INDArray k = Nd4j.zeros(DataType.FLOAT, chunkTokenIds.length, 1, 4);
                        INDArray v = Nd4j.zeros(DataType.FLOAT, chunkTokenIds.length, 1, 4);
                        try {
                            caches[0].append(slotIdx, k, v);
                        } finally {
                            k.close();
                            v.close();
                        }
                        INDArray halfLogits = Nd4j.zeros(DataType.FLOAT, VOCAB / 2);
                        int target = (chunkTokenIds[chunkTokenIds.length - 1] + 3) % VOCAB;
                        if (target / (VOCAB / 2) == rank) {
                            halfLogits.putScalar(target % (VOCAB / 2), 10.0f);
                        }
                        return halfLogits;
                    }

                    @Override
                    public INDArray decodeBatch(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                                int bucketBatchSize, PagedKVCache[] caches) {
                        INDArray k = Nd4j.zeros(DataType.FLOAT, activeSlots.length, 1, 1, 4);
                        INDArray v = Nd4j.zeros(DataType.FLOAT, activeSlots.length, 1, 1, 4);
                        try {
                            caches[0].appendBatch(activeSlots, k, v);
                        } finally {
                            k.close();
                            v.close();
                        }
                        INDArray halfLogits = Nd4j.zeros(DataType.FLOAT, activeSlots.length, VOCAB / 2);
                        for (int i = 0; i < activeSlots.length; i++) {
                            int target = (inputTokenIds[i] + 3) % VOCAB;
                            if (target / (VOCAB / 2) == rank) {
                                halfLogits.putScalar(new int[]{i, target % (VOCAB / 2)}, 10.0f);
                            }
                        }
                        return halfLogits;
                    }
                });
            }

            TensorParallelBatchCoordinator.TensorParallelStepBackend tpBackend = tp.wrapRankBackends(
                    rankBackends, rankCaches, TensorParallelBatchCoordinator.LogitAggregationMode.ALL_GATHER_VOCAB);
            ContinuousBatchConfig tpCfg = ContinuousBatchConfig.builder()
                    .maxStreams(4).maxContextLength(32).blockSize(BLOCK_SIZE).prefillChunkSize(8).build();
            try (ContinuousBatchEngine tpEngine = new ContinuousBatchEngine(
                    tpCfg, tpBackend, null, GenerationPipeline.ModelMetadata.empty(),
                    1, 1, 4, DataType.FLOAT, Collections.emptySet())) {
                CompletableFuture<GenerationResult> f = tpEngine.submitTokenIds(
                        new int[]{1, 2}, 4, SamplingConfig.greedy(), null);
                tpEngine.drainAll();
                // Starting from last prompt token 2, each step adds +3 mod 16 => 5, 8, 11, 14 (spans both ranks!)
                assertArrayEquals(new int[]{5, 8, 11, 14}, f.join().getTokenIds());
                assertTrue(tp.getCollectiveCalls() >= 4L);
            } finally {
                for (PagedKVCache[] rc : rankCaches) {
                    for (PagedKVCache c : rc) c.close();
                }
            }
        } finally {
            fullLmHead.close();
            x.close();
            for (INDArray s : colShards) s.close();
            for (INDArray s : rowShards) s.close();
        }
    }

    @Test
    @DisplayName("Disaggregated Prefill-Decode router transfers KV snapshots cleanly with bit-exact token parity")
    void disaggregatedPrefillDecodeRouterKvTransferParity() {
        ArchitectureConfig archCfg = llamaConfig();
        LLaMAArchitecture llama = new LLaMAArchitecture();
        ConversionOptions convOpts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .pagedKvAttention(true)
                .pagedKvBlockSize(BLOCK_SIZE)
                .build();
        Map<String, INDArray> baseWeights = llamaWeights();
        int[] promptA = new int[]{1, 2, 3, 4, 5};
        int[] promptB = new int[]{7, 8, 9, 10, 11};
        int maxNew = 5;

        ContinuousBatchConfig cfg = ContinuousBatchConfig.builder()
                .maxStreams(4).maxContextLength(32).blockSize(BLOCK_SIZE).prefillChunkSize(8)
                .ropeFreqBase(archCfg.getRopeFreqBase()).ropeFreqScale(1.0).ropeRotaryDims(HEAD_DIM)
                .build();

        try (SameDiff monoPrefill = llama.buildGraph(archCfg, cloneWeights(baseWeights), convOpts);
             SameDiff monoDecode = llama.buildPagedDecodeGraph(archCfg, cloneWeights(baseWeights), convOpts);
             ContinuousBatchEngine monolithic = new ContinuousBatchEngine(
                     cfg,
                     new ContinuousBatchEngine.PagedSameDiffStepBackend(
                             monoPrefill, monoDecode, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                             archCfg.getRopeFreqBase(), 1.0, HEAD_DIM),
                     null, GenerationPipeline.ModelMetadata.empty(),
                     NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet());
             SameDiff pPrefill = llama.buildGraph(archCfg, cloneWeights(baseWeights), convOpts);
             SameDiff pDecode = llama.buildPagedDecodeGraph(archCfg, cloneWeights(baseWeights), convOpts);
             ContinuousBatchEngine prefillWorker = new ContinuousBatchEngine(
                     cfg,
                     new ContinuousBatchEngine.PagedSameDiffStepBackend(
                             pPrefill, pDecode, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                             archCfg.getRopeFreqBase(), 1.0, HEAD_DIM),
                     null, GenerationPipeline.ModelMetadata.empty(),
                     NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet());
             SameDiff dPrefill = llama.buildGraph(archCfg, cloneWeights(baseWeights), convOpts);
             SameDiff dDecode = llama.buildPagedDecodeGraph(archCfg, cloneWeights(baseWeights), convOpts);
             ContinuousBatchEngine decodeWorker = new ContinuousBatchEngine(
                     cfg,
                     new ContinuousBatchEngine.PagedSameDiffStepBackend(
                             dPrefill, dDecode, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                             archCfg.getRopeFreqBase(), 1.0, HEAD_DIM),
                     null, GenerationPipeline.ModelMetadata.empty(),
                     NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet());
             DisaggregatedPrefillDecodeRouter router = new DisaggregatedPrefillDecodeRouter(prefillWorker, decodeWorker)) {

            CompletableFuture<GenerationResult> mA = monolithic.submitTokenIds(promptA, maxNew, SamplingConfig.greedy(), null);
            CompletableFuture<GenerationResult> mB = monolithic.submitTokenIds(promptB, maxNew, SamplingConfig.greedy(), null);
            monolithic.drainAll();

            CompletableFuture<GenerationResult> pdA = router.submitTokenIds(
                    promptA, maxNew, SamplingConfig.greedy(), null, BatchRequestOptions.DEFAULT);
            CompletableFuture<GenerationResult> pdB = router.submitTokenIds(
                    promptB, maxNew, SamplingConfig.greedy(), null, BatchRequestOptions.DEFAULT);
            // Prefill worker slots must be immediately free right after KV handoff!
            assertEquals(0.0, prefillWorker.getKvPoolUtilization(), 1e-6,
                    "Prefill worker must release KV blocks immediately after disaggregated handoff");
            router.drainDecodeWorkers();

            assertArrayEquals(mA.join().getTokenIds(), pdA.join().getTokenIds(),
                    "PD-disaggregated tokens for prompt A must match monolithic engine");
            assertArrayEquals(mB.join().getTokenIds(), pdB.join().getTokenIds(),
                    "PD-disaggregated tokens for prompt B must match monolithic engine");
            assertEquals(2L, router.getTransfersCompleted());
            assertTrue(router.getKvBlocksTransferred() >= 4L);
            assertTrue(router.getKvBytesTransferred() > 0L);
            assertEquals(0.0, decodeWorker.getKvPoolUtilization(), 1e-6);
        } finally {
            closeWeights(baseWeights);
        }
    }

    @Test
    @DisplayName("Gemma 4 shared-KV & DeepSeek-V2 MLA paged decode graphs + PEFT SafeTensors LoRA loader")
    void gemma4SharedKvDeepSeek2MlaAndPeftSafeTensorsLora(@TempDir Path tempDir) throws Exception {
        ConversionOptions convOpts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .pagedKvAttention(true)
                .pagedKvBlockSize(BLOCK_SIZE)
                .build();

        // 1. Gemma 4 shared-KV paged decode graph (layer 0 owns KV pool; layer 1 shares layer 0's pool!)
        GGMLMetadata gemma4Meta = GGMLMetadata.builder()
                .architecture("gemma4")
                .numLayers(2)
                .hiddenSize(HIDDEN)
                .numAttentionHeads(NUM_HEADS)
                .numKVHeads(NUM_KV_HEADS)
                .attentionKeyLength(HEAD_DIM)
                .intermediateSize(FF_DIM)
                .contextLength(32)
                .vocabSize(VOCAB)
                .build();
        Map<String, Object> g4Raw = gemma4Meta.getRawMetadata();
        g4Raw.put("gemma4.attention.key_length_swa", HEAD_DIM);
        g4Raw.put("gemma4.attention.key_length", HEAD_DIM);
        g4Raw.put("gemma4.attention.value_length_swa", HEAD_DIM);
        g4Raw.put("gemma4.attention.value_length", HEAD_DIM);
        g4Raw.put("gemma4.rope.dimension_count_swa", HEAD_DIM);
        g4Raw.put("gemma4.rope.dimension_count", HEAD_DIM);
        g4Raw.put("gemma4.attention.sliding_window", 16);
        g4Raw.put("gemma4.embedding_length_per_layer_input", 0);
        g4Raw.put("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
        g4Raw.put("gemma4.rope.freq_base_swa", 10000.0f);
        g4Raw.put("gemma4.rope.freq_base", 1000000.0f);
        g4Raw.put("gemma4.attention.shared_kv_layers", 1);
        g4Raw.put("gemma4.attention.sliding_window_pattern", List.of(Boolean.FALSE, Boolean.FALSE));
        g4Raw.put("gemma4.attention.head_count", NUM_HEADS);
        g4Raw.put("gemma4.attention.head_count_kv", NUM_KV_HEADS);
        g4Raw.put("gemma4.feed_forward_length", FF_DIM);
        GemmaArchitecture gemma4 = new GemmaArchitecture();
        assertTrue(gemma4.supportsPagedDecodeGraph(gemma4Meta),
                "Gemma 4 shared-KV metadata must advertise paged decode graph support");

        Map<String, INDArray> g4Weights = new HashMap<>();
        g4Weights.put("token_embd.weight", detWeight(1, VOCAB, HIDDEN));
        g4Weights.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, HIDDEN));
        for (int l = 0; l < 2; l++) {
            String p = "blk." + l;
            g4Weights.put(p + ".attn_norm.weight", Nd4j.ones(DataType.FLOAT, HIDDEN));
            g4Weights.put(p + ".attn_q.weight", detWeight(20 + l, NUM_HEADS * HEAD_DIM, HIDDEN));
            if (l == 0) {
                g4Weights.put(p + ".attn_k.weight", detWeight(30 + l, NUM_KV_HEADS * HEAD_DIM, HIDDEN));
                g4Weights.put(p + ".attn_v.weight", detWeight(40 + l, NUM_KV_HEADS * HEAD_DIM, HIDDEN));
            }
            g4Weights.put(p + ".attn_output.weight", detWeight(50 + l, HIDDEN, NUM_HEADS * HEAD_DIM));
            g4Weights.put(p + ".ffn_norm.weight", Nd4j.ones(DataType.FLOAT, HIDDEN));
            g4Weights.put(p + ".ffn_gate.weight", detWeight(60 + l, FF_DIM, HIDDEN));
            g4Weights.put(p + ".ffn_up.weight", detWeight(70 + l, FF_DIM, HIDDEN));
            g4Weights.put(p + ".ffn_down.weight", detWeight(80 + l, HIDDEN, FF_DIM));
        }
        try (SameDiff g4Paged = gemma4.buildPagedDecodeGraph(gemma4Meta, g4Weights, convOpts)) {
            assertTrue(g4Paged.hasVariable("logits"));
            assertTrue(g4Paged.hasVariable("kv_pool_key.0"), "Donor layer 0 must allocate paged KV pool");
            assertFalse(g4Paged.hasVariable("kv_pool_key.1"), "Shared-KV layer 1 must reuse donor layer 0's pool");
        } finally {
            closeWeights(g4Weights);
        }

        // 2. DeepSeek-V2/V3 absorbed MLA paged decode graph (numKvHeads=1, cacheWidth=kvLoraRank+ropeDims)
        int kvLoraRank = 8;
        int ropeDims = 4;
        int nopeDims = 4;
        int valueDims = 4;
        int keyLenMla = nopeDims + ropeDims;
        GGMLMetadata dsMeta = GGMLMetadata.builder()
                .architecture("deepseek2")
                .numLayers(1)
                .hiddenSize(HIDDEN)
                .numAttentionHeads(NUM_HEADS)
                .numKVHeads(NUM_HEADS)
                .intermediateSize(FF_DIM)
                .contextLength(32)
                .vocabSize(VOCAB)
                .ropeDimensionCount(ropeDims)
                .expertCount(4)
                .expertUsedCount(2)
                .build();
        dsMeta.getRawMetadata().put("deepseek2.attention.kv_lora_rank", kvLoraRank);
        dsMeta.getRawMetadata().put("deepseek2.attention.key_length_mla", keyLenMla);
        dsMeta.getRawMetadata().put("deepseek2.attention.value_length_mla", valueDims);
        dsMeta.getRawMetadata().put("deepseek2.leading_dense_block_count", 1);

        DeepSeek2Architecture ds2 = new DeepSeek2Architecture();
        assertTrue(ds2.supportsPagedDecodeGraph(dsMeta), "DeepSeek2 MLA must advertise paged decode graph support");
        assertEquals(1, ds2.pagedKvHeads(dsMeta));
        assertEquals(kvLoraRank + ropeDims, ds2.pagedKvHeadDim(dsMeta));

        Map<String, INDArray> dsWeights = new HashMap<>();
        dsWeights.put("token_embd.weight", detWeight(101, VOCAB, HIDDEN));
        dsWeights.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, HIDDEN));
        dsWeights.put("output.weight", detWeight(102, VOCAB, HIDDEN));
        dsWeights.put("blk.0.attn_norm.weight", Nd4j.ones(DataType.FLOAT, HIDDEN));
        dsWeights.put("blk.0.attn_q.weight", detWeight(103, NUM_HEADS * keyLenMla, HIDDEN));
        dsWeights.put("blk.0.attn_kv_a_mqa.weight", detWeight(104, kvLoraRank + ropeDims, HIDDEN));
        dsWeights.put("blk.0.attn_kv_a_norm.weight", Nd4j.ones(DataType.FLOAT, kvLoraRank));
        dsWeights.put("blk.0.attn_k_b.weight", detWeight(105, NUM_HEADS, kvLoraRank, nopeDims));
        dsWeights.put("blk.0.attn_v_b.weight", detWeight(106, NUM_HEADS, valueDims, kvLoraRank));
        dsWeights.put("blk.0.attn_output.weight", detWeight(107, HIDDEN, NUM_HEADS * valueDims));
        dsWeights.put("blk.0.ffn_norm.weight", Nd4j.ones(DataType.FLOAT, HIDDEN));
        dsWeights.put("blk.0.ffn_gate.weight", detWeight(108, FF_DIM, HIDDEN));
        dsWeights.put("blk.0.ffn_up.weight", detWeight(109, FF_DIM, HIDDEN));
        dsWeights.put("blk.0.ffn_down.weight", detWeight(110, HIDDEN, FF_DIM));
        try (SameDiff dsPaged = ds2.buildPagedDecodeGraph(dsMeta, dsWeights, convOpts)) {
            assertTrue(dsPaged.hasVariable("logits"));
            assertTrue(dsPaged.hasVariable("kv_pool_key.0"));
            assertTrue(dsPaged.hasVariable("k_rope_0"));
            assertTrue(dsPaged.hasVariable("v_heads_0"));
        } finally {
            closeWeights(dsWeights);
        }

        // 3. HuggingFace PEFT adapter_config.json + adapter_model.safetensors loader (F32 + BF16)
        Path adapterDir = tempDir.resolve("peft-lora-test");
        Files.createDirectories(adapterDir);
        Files.writeString(adapterDir.resolve("adapter_config.json"),
                "{\"r\": 2, \"lora_alpha\": 4.0, \"target_modules\": [\"q_proj\", \"lm_head\"]}",
                StandardCharsets.UTF_8);
        writeMinimalSafeTensors(adapterDir.resolve("adapter_model.safetensors"), HIDDEN, VOCAB, 2);

        try (MultiLoraAdapterRegistry registry = new MultiLoraAdapterRegistry()) {
            MultiLoraAdapterRegistry.LoraAdapter loaded = registry.loadFromDirectory("peft-tenant", adapterDir);
            assertEquals("peft-tenant", loaded.getAdapterId());
            assertEquals(2, loaded.getRank());
            assertEquals(4.0f, loaded.getAlpha(), 1e-6f);
            assertNotNull(loaded.getLmHeadAdapter(), "PEFT lm_head pair must be loaded");
            assertNotNull(loaded.getProjection("blk.0.attn_q"), "PEFT per-layer q_proj pair must be normalized & loaded");
            assertEquals(1, registry.describeAdapters().size());
            assertTrue(registry.unregister("peft-tenant"));
            assertEquals(0, registry.size());
        }
    }

    @Test
    @DisplayName("Concurrent 24-request serving soak benchmark reports TTFT/ITL/tok-s and zero KV leaks")
    void concurrentServingSoakBenchmarkReportsSloAndZeroLeaks() {
        ArchitectureConfig archCfg = llamaConfig();
        LLaMAArchitecture llama = new LLaMAArchitecture();
        ConversionOptions convOpts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .pagedKvAttention(true)
                .pagedKvBlockSize(BLOCK_SIZE)
                .build();
        Map<String, INDArray> baseWeights = llamaWeights();

        ContinuousBatchConfig soakCfg = ContinuousBatchConfig.builder()
                .maxStreams(6)
                .maxContextLength(40)
                .blockSize(BLOCK_SIZE)
                .prefillChunkSize(8)
                .enablePrefixSharing(true)
                .enablePersistentPrefixCache(true)
                .kvCacheQuantFormat(QuantizedPagedKVCache.QuantFormat.INT8)
                .enableCoBatchedPrefillDecode(true)
                .enableAsyncDetokenization(true)
                .enableKvPreemption(true)
                .enableKvHostSwap(true)
                .ropeFreqBase(archCfg.getRopeFreqBase())
                .ropeFreqScale(1.0)
                .ropeRotaryDims(HEAD_DIM)
                .build();

        try (SameDiff prefill = llama.buildGraph(archCfg, cloneWeights(baseWeights), convOpts);
             SameDiff decode = llama.buildPagedDecodeGraph(archCfg, cloneWeights(baseWeights), convOpts);
             ContinuousBatchEngine engine = new ContinuousBatchEngine(
                     soakCfg,
                     new ContinuousBatchEngine.PagedSameDiffStepBackend(
                             prefill, decode, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                             archCfg.getRopeFreqBase(), 1.0, HEAD_DIM),
                     null, GenerationPipeline.ModelMetadata.empty(),
                     NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {

            // Register two runtime LoRA adapters used across tenant traffic
            INDArray a1 = Nd4j.ones(DataType.FLOAT, HIDDEN, 2);
            INDArray b1 = Nd4j.zeros(DataType.FLOAT, 2, VOCAB);
            b1.putScalar(new int[]{0, 3}, 1.0f);
            engine.getAdapterRegistry().register(MultiLoraAdapterRegistry.LoraAdapter.forLmHead("tenant-1", a1, b1, 2.0f));

            int numRequests = 24;
            int tokensPerReq = 6;
            List<CompletableFuture<GenerationResult>> futures = new ArrayList<>(numRequests);
            long startNs = System.nanoTime();
            for (int r = 0; r < numRequests; r++) {
                // Shared 8-token system prefix across all requests + unique user suffix
                int[] prompt = new int[]{1, 2, 3, 4, 5, 6, 7, 8, (r % 7) + 1, ((r * 3) % 7) + 2};
                BatchRequestOptions opts = (r % 3 == 0)
                        ? BatchRequestOptions.builder().adapterId("tenant-1").priority(r % 2).build()
                        : BatchRequestOptions.builder().priority(r % 2).build();
                futures.add(engine.submitTokenIds(prompt, tokensPerReq, SamplingConfig.greedy(), null, opts));
                if (r % 4 == 3) {
                    // Interleave arrivals with active decode ticks to exercise co-batching & prefix reuse
                    engine.step();
                }
            }
            engine.drainAll();
            double totalSec = Math.max(1e-6, (System.nanoTime() - startNs) / 1e9);

            int totalGenerated = 0;
            for (CompletableFuture<GenerationResult> f : futures) {
                GenerationResult res = f.join();
                assertEquals(tokensPerReq, res.getTokenIds().length);
                totalGenerated += res.getTokenIds().length;
            }
            ContinuousBatchEngine.EngineStats s = engine.getStats();
            double tokPerSec = totalGenerated / totalSec;
            log.info("Tier 3 Soak Benchmark ({} reqs, {} tokens): throughput={} tok/s, avgBatch={}, "
                            + "ttft(p50/p95/p99)={}/{}/{} ms, itl(p50/p95/p99)={}/{}/{} ms, "
                            + "prefixTokensSkipped={}, coBatchedSteps={}, adapterTokens={}",
                    numRequests, totalGenerated, String.format("%.1f", tokPerSec),
                    String.format("%.2f", s.averageDecodeBatchSize()),
                    String.format("%.2f", s.getTtftP50Ms()), String.format("%.2f", s.getTtftP95Ms()),
                    String.format("%.2f", s.getTtftP99Ms()),
                    String.format("%.2f", s.getItlP50Ms()), String.format("%.2f", s.getItlP95Ms()),
                    String.format("%.2f", s.getItlP99Ms()),
                    s.getPrefixTokensSkipped(), s.getCoBatchedSteps(), s.getAdapterRoutedTokens());

            assertEquals(numRequests, s.getRequestsCompleted());
            assertTrue(s.getPrefixTokensSkipped() > 0L, "Shared system prefix must skip redundant prefill tokens");
            assertTrue(s.getCoBatchedSteps() > 0L, "Interleaved arrivals must co-batch into mixedStep");
            assertTrue(s.getAdapterRoutedTokens() > 0L, "Tenant-1 LoRA requests must route through SGMV delta path");
            assertEquals(0.0, engine.getKvPoolUtilization(), 1e-6, "All KV blocks must be reclaimed after soak");
        } finally {
            closeWeights(baseWeights);
        }
    }

    @Test
    @DisplayName("In-graph per-layer Q/K/V runtime LoRA hooks preserve base parity and steer mixed-rank concurrent tenants")
    void inGraphPerLayerQkvRuntimeLoraMultiTenantParity() {
        ArchitectureConfig archCfg = llamaConfig();
        LLaMAArchitecture llama = new LLaMAArchitecture();
        ConversionOptions baseConvOpts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .pagedKvAttention(true)
                .pagedKvBlockSize(BLOCK_SIZE)
                .enableRuntimeLoraHooks(false)
                .build();
        ConversionOptions loraConvOpts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .pagedKvAttention(true)
                .pagedKvBlockSize(BLOCK_SIZE)
                .enableRuntimeLoraHooks(true)
                .build();
        Map<String, INDArray> baseWeights = llamaWeights();

        ContinuousBatchConfig cfg = ContinuousBatchConfig.builder()
                .maxStreams(4)
                .maxContextLength(32)
                .blockSize(BLOCK_SIZE)
                .prefillChunkSize(8)
                .enablePrefixSharing(false)
                .ropeFreqBase(archCfg.getRopeFreqBase())
                .ropeFreqScale(1.0)
                .ropeRotaryDims(HEAD_DIM)
                .build();

        int[] prompt = new int[]{1, 2, 3, 4};
        int maxNew = 5;
        int[] refTokens;

        try (SameDiff prefillRef = llama.buildGraph(archCfg, cloneWeights(baseWeights), baseConvOpts);
             SameDiff decodeRef = llama.buildPagedDecodeGraph(archCfg, cloneWeights(baseWeights), baseConvOpts);
             ContinuousBatchEngine refEngine = new ContinuousBatchEngine(
                     cfg,
                     new ContinuousBatchEngine.PagedSameDiffStepBackend(
                             prefillRef, decodeRef, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                             archCfg.getRopeFreqBase(), 1.0, HEAD_DIM),
                     null, GenerationPipeline.ModelMetadata.empty(),
                     NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {
            assertFalse(decodeRef.hasVariable("lora_q_a.0"),
                    "Non-hooked paged decode graph must not emit runtime LoRA placeholders");
            CompletableFuture<GenerationResult> fut = refEngine.submitTokenIds(
                    prompt, maxNew, SamplingConfig.greedy(), null);
            refEngine.drainAll();
            refTokens = fut.join().getTokenIds();
            assertEquals(maxNew, refTokens.length);
        }

        try (SameDiff prefill = llama.buildGraph(archCfg, cloneWeights(baseWeights), baseConvOpts);
             SameDiff decodeHooked = llama.buildPagedDecodeGraph(archCfg, cloneWeights(baseWeights), loraConvOpts);
             ContinuousBatchEngine hookedEngine = new ContinuousBatchEngine(
                     cfg,
                     new ContinuousBatchEngine.PagedSameDiffStepBackend(
                             prefill, decodeHooked, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                             archCfg.getRopeFreqBase(), 1.0, HEAD_DIM),
                     null, GenerationPipeline.ModelMetadata.empty(),
                     NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {

            assertTrue(decodeHooked.hasVariable("lora_q_a.0"));
            assertTrue(decodeHooked.hasVariable("lora_q_b.0"));
            assertTrue(decodeHooked.hasVariable("lora_k_a.0"));
            assertTrue(decodeHooked.hasVariable("lora_k_b.0"));
            assertTrue(decodeHooked.hasVariable("lora_v_a.0"));
            assertTrue(decodeHooked.hasVariable("lora_v_b.0"));
            assertTrue(decodeHooked.hasVariable("lora_o_a.0"));
            assertTrue(decodeHooked.hasVariable("lora_o_b.0"));
            assertTrue(decodeHooked.hasVariable("lora_gate_a.0"));
            assertTrue(decodeHooked.hasVariable("lora_up_a.0"));
            assertTrue(decodeHooked.hasVariable("lora_down_a.0"));

            int kvDim = NUM_KV_HEADS * HEAD_DIM;
            int qDim = NUM_HEADS * HEAD_DIM;

            // Tenant A (rank 2): per-layer Q/V adapters only (no lm_head adapter)
            hookedEngine.getAdapterRegistry().register(
                    MultiLoraAdapterRegistry.LoraAdapter.builder("tenant-qkv-pos", 2, 4.0f)
                            .projection("blk.0.attn_q",
                                    Nd4j.ones(DataType.FLOAT, HIDDEN, 2),
                                    Nd4j.ones(DataType.FLOAT, 2, qDim).muli(4.0f))
                            .projection("blk.0.attn_v",
                                    Nd4j.ones(DataType.FLOAT, HIDDEN, 2),
                                    Nd4j.ones(DataType.FLOAT, 2, kvDim).muli(6.0f))
                            .build());

            // Tenant B (rank 1, mixed rank in the same batch): opposite-sign per-layer V adapter
            INDArray vB = Nd4j.zeros(DataType.FLOAT, 1, kvDim);
            for (int i = 0; i < kvDim; i++) {
                vB.putScalar(new int[]{0, i}, (i % 2 == 0) ? -8.0f : 8.0f);
            }
            hookedEngine.getAdapterRegistry().register(
                    MultiLoraAdapterRegistry.LoraAdapter.builder("tenant-qkv-alt", 1, 2.0f)
                            .projection("blk.0.attn_v",
                                    Nd4j.ones(DataType.FLOAT, HIDDEN, 1),
                                    vB)
                            .build());

            // Submit all three streams simultaneously on the exact same prompt
            CompletableFuture<GenerationResult> fBase = hookedEngine.submitTokenIds(
                    prompt, maxNew, SamplingConfig.greedy(), null, BatchRequestOptions.DEFAULT);
            CompletableFuture<GenerationResult> fPos = hookedEngine.submitTokenIds(
                    prompt, maxNew, SamplingConfig.greedy(), null,
                    BatchRequestOptions.builder().adapterId("tenant-qkv-pos").build());
            CompletableFuture<GenerationResult> fAlt = hookedEngine.submitTokenIds(
                    prompt, maxNew, SamplingConfig.greedy(), null,
                    BatchRequestOptions.builder().adapterId("tenant-qkv-alt").build());
            hookedEngine.drainAll();

            int[] baseTokens = fBase.join().getTokenIds();
            int[] posTokens = fPos.join().getTokenIds();
            int[] altTokens = fAlt.join().getTokenIds();

            assertArrayEquals(refTokens, baseTokens,
                    "Base lane in hooked paged decode graph must match non-hooked reference bit-identically");
            assertFalse(Arrays.equals(baseTokens, posTokens) && Arrays.equals(baseTokens, altTokens),
                    "Per-layer in-graph Q/K/V LoRA hooks must steer tenant decode tokens away from base");
            assertFalse(Arrays.equals(posTokens, altTokens),
                    "Distinct mixed-rank per-layer Q/K/V adapters in one batch must produce distinct outputs");
            assertEquals(0.0, hookedEngine.getKvPoolUtilization(), 1e-6,
                    "All KV blocks must be reclaimed after hooked multi-tenant batch");
        } finally {
            closeWeights(baseWeights);
        }
    }

    @Test
    @DisplayName("FFN/O-proj runtime LoRA hooks (LLaMA + Gemma 4) and incremental JsonSchemaConstraint enforcement")
    void ffnAndOProjRuntimeLoraHooksAndJsonSchemaConstraint() throws Exception {
        // 1. Verify FFN down + O-proj LoRA steering on LLaMA without any Q/K/V or lm_head adapters
        ArchitectureConfig archCfg = llamaConfig();
        LLaMAArchitecture llama = new LLaMAArchitecture();
        ConversionOptions baseConvOpts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .pagedKvAttention(true)
                .pagedKvBlockSize(BLOCK_SIZE)
                .enableRuntimeLoraHooks(false)
                .build();
        ConversionOptions loraConvOpts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .pagedKvAttention(true)
                .pagedKvBlockSize(BLOCK_SIZE)
                .enableRuntimeLoraHooks(true)
                .build();
        Map<String, INDArray> baseWeights = llamaWeights();
        ContinuousBatchConfig cfg = ContinuousBatchConfig.builder()
                .maxStreams(4)
                .maxContextLength(32)
                .blockSize(BLOCK_SIZE)
                .prefillChunkSize(8)
                .enablePrefixSharing(false)
                .ropeFreqBase(archCfg.getRopeFreqBase())
                .ropeFreqScale(1.0)
                .ropeRotaryDims(HEAD_DIM)
                .build();
        int[] prompt = new int[]{2, 3, 4, 5};
        int maxNew = 4;

        try (SameDiff prefill = llama.buildGraph(archCfg, cloneWeights(baseWeights), baseConvOpts);
             SameDiff decodeHooked = llama.buildPagedDecodeGraph(archCfg, cloneWeights(baseWeights), loraConvOpts);
             ContinuousBatchEngine engine = new ContinuousBatchEngine(
                     cfg,
                     new ContinuousBatchEngine.PagedSameDiffStepBackend(
                             prefill, decodeHooked, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT,
                             archCfg.getRopeFreqBase(), 1.0, HEAD_DIM),
                     null, GenerationPipeline.ModelMetadata.empty(),
                     NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, DataType.FLOAT, Collections.emptySet())) {

            INDArray ffnDownB = Nd4j.zeros(DataType.FLOAT, 1, HIDDEN);
            for (int i = 0; i < HIDDEN; i++) {
                ffnDownB.putScalar(new int[]{0, i}, (i % 2 == 0) ? 10.0f : -10.0f);
            }
            engine.getAdapterRegistry().register(
                    MultiLoraAdapterRegistry.LoraAdapter.builder("tenant-ffn-o", 1, 4.0f)
                            .projection("blk.0.attn_output",
                                    Nd4j.ones(DataType.FLOAT, NUM_HEADS * HEAD_DIM, 1),
                                    Nd4j.ones(DataType.FLOAT, 1, HIDDEN).muli(5.0f))
                            .projection("blk.0.ffn_down",
                                    Nd4j.ones(DataType.FLOAT, FF_DIM, 1),
                                    ffnDownB)
                            .build());

            CompletableFuture<GenerationResult> fBase = engine.submitTokenIds(
                    prompt, maxNew, SamplingConfig.greedy(), null, BatchRequestOptions.DEFAULT);
            CompletableFuture<GenerationResult> fFfn = engine.submitTokenIds(
                    prompt, maxNew, SamplingConfig.greedy(), null,
                    BatchRequestOptions.builder().adapterId("tenant-ffn-o").build());
            engine.drainAll();

            assertFalse(Arrays.equals(fBase.join().getTokenIds(), fFfn.join().getTokenIds()),
                    "In-graph O-proj + FFN-down LoRA hooks must steer decode output away from base");
            assertEquals(0.0, engine.getKvPoolUtilization(), 1e-6);
        } finally {
            closeWeights(baseWeights);
        }

        // 2. Verify Gemma 4 shared-KV paged decode graph emits LoRA hooks for donor and shared layers
        GGMLMetadata g4Meta = GGMLMetadata.builder()
                .architecture("gemma4").numLayers(2).hiddenSize(HIDDEN)
                .numAttentionHeads(NUM_HEADS).numKVHeads(NUM_KV_HEADS)
                .attentionKeyLength(HEAD_DIM).intermediateSize(FF_DIM)
                .contextLength(32).vocabSize(VOCAB).build();
        Map<String, Object> raw = g4Meta.getRawMetadata();
        raw.put("gemma4.attention.key_length_swa", HEAD_DIM);
        raw.put("gemma4.attention.key_length", HEAD_DIM);
        raw.put("gemma4.attention.value_length_swa", HEAD_DIM);
        raw.put("gemma4.attention.value_length", HEAD_DIM);
        raw.put("gemma4.rope.dimension_count_swa", HEAD_DIM);
        raw.put("gemma4.rope.dimension_count", HEAD_DIM);
        raw.put("gemma4.attention.sliding_window", 16);
        raw.put("gemma4.embedding_length_per_layer_input", 0);
        raw.put("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
        raw.put("gemma4.rope.freq_base_swa", 10000.0f);
        raw.put("gemma4.rope.freq_base", 1000000.0f);
        raw.put("gemma4.attention.shared_kv_layers", 1);
        raw.put("gemma4.attention.sliding_window_pattern", List.of(Boolean.FALSE, Boolean.FALSE));
        raw.put("gemma4.attention.head_count", NUM_HEADS);
        raw.put("gemma4.attention.head_count_kv", NUM_KV_HEADS);
        raw.put("gemma4.feed_forward_length", FF_DIM);
        Map<String, INDArray> g4Weights = new HashMap<>();
        g4Weights.put("token_embd.weight", detWeight(1, VOCAB, HIDDEN));
        g4Weights.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, HIDDEN));
        for (int l = 0; l < 2; l++) {
            String p = "blk." + l;
            g4Weights.put(p + ".attn_norm.weight", Nd4j.ones(DataType.FLOAT, HIDDEN));
            g4Weights.put(p + ".attn_q.weight", detWeight(20 + l, NUM_HEADS * HEAD_DIM, HIDDEN));
            if (l == 0) {
                g4Weights.put(p + ".attn_k.weight", detWeight(30 + l, NUM_KV_HEADS * HEAD_DIM, HIDDEN));
                g4Weights.put(p + ".attn_v.weight", detWeight(40 + l, NUM_KV_HEADS * HEAD_DIM, HIDDEN));
            }
            g4Weights.put(p + ".attn_output.weight", detWeight(50 + l, HIDDEN, NUM_HEADS * HEAD_DIM));
            g4Weights.put(p + ".ffn_norm.weight", Nd4j.ones(DataType.FLOAT, HIDDEN));
            g4Weights.put(p + ".ffn_gate.weight", detWeight(60 + l, FF_DIM, HIDDEN));
            g4Weights.put(p + ".ffn_up.weight", detWeight(70 + l, FF_DIM, HIDDEN));
            g4Weights.put(p + ".ffn_down.weight", detWeight(80 + l, HIDDEN, FF_DIM));
        }
        try (SameDiff g4Hooked = new GemmaArchitecture().buildPagedDecodeGraph(g4Meta, g4Weights, loraConvOpts)) {
            assertTrue(g4Hooked.hasVariable("lora_q_a.0"));
            assertTrue(g4Hooked.hasVariable("lora_k_a.0"));
            assertTrue(g4Hooked.hasVariable("lora_v_a.0"));
            assertTrue(g4Hooked.hasVariable("lora_o_a.0"));
            assertTrue(g4Hooked.hasVariable("lora_gate_a.0"));
            assertTrue(g4Hooked.hasVariable("lora_down_a.0"));
            assertTrue(g4Hooked.hasVariable("lora_q_a.1"));
            assertFalse(g4Hooked.hasVariable("lora_k_a.1"), "Shared-KV layer 1 has no own K projection");
            assertTrue(g4Hooked.hasVariable("lora_o_a.1"));
            assertTrue(g4Hooked.hasVariable("lora_down_a.1"));
        } finally {
            closeWeights(g4Weights);
        }

        // 3. Verify incremental JsonSchemaConstraint (OpenAI envelope, additionalProperties:false, required, enum, integer)
        String schemaJson = "{"
                + "\"name\":\"trade_action\","
                + "\"strict\":true,"
                + "\"schema\":{"
                + "  \"type\":\"object\","
                + "  \"additionalProperties\":false,"
                + "  \"required\":[\"action\",\"qty\"],"
                + "  \"properties\":{"
                + "    \"action\":{\"type\":\"string\",\"enum\":[\"buy\",\"sell\",\"hold\"]},"
                + "    \"qty\":{\"type\":\"integer\"},"
                + "    \"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}"
                + "  }"
                + "}}";
        JsonSchemaConstraint schema = JsonSchemaConstraint.fromJson(schemaJson);
        assertEquals("json_schema", schema.type());
        assertTrue(schema.canExtend("", "{"));
        assertFalse(schema.canExtend("", "["), "Root object schema must reject array start");
        assertTrue(schema.canExtend("{\"ac", "tion\":"));
        assertFalse(schema.canExtend("{\"un", "known\":"), "additionalProperties:false must reject unknown key prefix");
        assertTrue(schema.canExtend("{\"action\":\"b", "uy\""));
        assertFalse(schema.canExtend("{\"action\":\"m", "aybe\""), "enum must reject non-matching string prefix");
        assertFalse(schema.canExtend("{\"action\":\"buy\"", "}"), "required:[qty] must prevent closing object early");
        assertFalse(schema.canExtend("{\"action\":\"buy\",\"qty\":12", ".5"), "integer type must reject float decimal");
        assertFalse(schema.canExtend("{\"action\":\"buy\",\"qty\":", "\"ten\""), "integer type must reject string");
        assertTrue(schema.canExtend("{\"action\":\"buy\",\"qty\":10,\"tags\":[\"fast\"", "]}"));
        assertTrue(schema.isAccepting("{\"action\":\"buy\",\"qty\":10,\"tags\":[\"fast\"]}"));
        assertFalse(schema.isAccepting("{\"action\":\"buy\",\"qty\":10} extra"), "Trailing tokens after root must be rejected");
    }

    private static void writeMinimalSafeTensors(Path outPath, int hidden, int vocab, int rank) throws Exception {
        // Two PEFT pairs: lm_head (F32) and blk.0 q_proj (BF16) in PyTorch [rank, in] / [out, rank] shapes.
        int lmABytes = rank * hidden * 4;
        int lmBBytes = vocab * rank * 4;
        int qABytes = rank * hidden * 2;
        int qBBytes = hidden * rank * 2;
        int o0 = 0;
        int o1 = o0 + lmABytes;
        int o2 = o1 + lmBBytes;
        int o3 = o2 + qABytes;
        int o4 = o3 + qBBytes;

        String headerJson = "{"
                + "\"base_model.model.lm_head.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[" + rank + "," + hidden + "],\"data_offsets\":[" + o0 + "," + o1 + "]},"
                + "\"base_model.model.lm_head.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[" + vocab + "," + rank + "],\"data_offsets\":[" + o1 + "," + o2 + "]},"
                + "\"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight\":{\"dtype\":\"BF16\",\"shape\":[" + rank + "," + hidden + "],\"data_offsets\":[" + o2 + "," + o3 + "]},"
                + "\"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight\":{\"dtype\":\"BF16\",\"shape\":[" + hidden + "," + rank + "],\"data_offsets\":[" + o3 + "," + o4 + "]}"
                + "}";
        byte[] headerBytes = headerJson.getBytes(StandardCharsets.UTF_8);
        ByteBuffer buf = ByteBuffer.allocate(8 + headerBytes.length + o4).order(ByteOrder.LITTLE_ENDIAN);
        buf.putLong(headerBytes.length);
        buf.put(headerBytes);
        for (int i = 0; i < rank * hidden; i++) buf.putFloat(0.25f);
        for (int i = 0; i < vocab * rank; i++) buf.putFloat(0.5f);
        short bfOne = (short) (Float.floatToRawIntBits(1.0f) >>> 16);
        for (int i = 0; i < rank * hidden; i++) buf.putShort(bfOne);
        for (int i = 0; i < hidden * rank; i++) buf.putShort(bfOne);
        Files.write(outPath, buf.array());
    }
}
