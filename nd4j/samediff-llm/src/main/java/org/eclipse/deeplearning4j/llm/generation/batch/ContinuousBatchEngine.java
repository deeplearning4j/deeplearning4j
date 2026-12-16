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

package org.eclipse.deeplearning4j.llm.generation.batch;

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.GenerationRuntimeBudget;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.AutoFitAdmissionPlanner;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Consumer;

/**
 * End-to-end multi-stream continuous-batching serving engine.
 *
 * <p>Combines {@link ContinuousBatchScheduler}, shared per-layer {@link PagedKVCache} block pools,
 * zero-copy prefix sharing ({@link PagedKVCache#sharePrefixBlocks}), chunked-prefill interleaving,
 * bucketed batched multi-stream decode (with per-stream positions and page tables), and fail-closed
 * pre-allocation memory admission ({@link AutoFitAdmissionPlanner}).</p>
 */
@Slf4j
public class ContinuousBatchEngine implements AutoCloseable {

    /**
     * Execution backend driving chunked single-stream prefill and batched multi-stream decode
     * over the shared per-layer {@link PagedKVCache} pools.
     */
    public interface BatchStepBackend {
        /**
         * Prefill one chunk of prompt tokens for {@code slotIdx} starting at {@code startPosition},
         * appending the chunk's K/V entries into {@code layerCaches}, and return the last-position
         * logits tensor of shape {@code [vocabSize]}.
         */
        INDArray prefillChunk(int slotIdx, int[] chunkTokenIds, int startPosition, PagedKVCache[] layerCaches);

        /**
         * Advance all {@code activeSlots} by 1 decode token in a single batched forward pass padded
         * to {@code bucketBatchSize}, updating {@code layerCaches} for every active slot, and return
         * logits of shape {@code [activeSlots.length, vocabSize]}.
         */
        INDArray decodeBatch(int[] activeSlots, int[] inputTokenIds, int[] positions,
                             int bucketBatchSize, PagedKVCache[] layerCaches);
    }

    /**
     * Concrete {@link BatchStepBackend} executing real {@link SameDiff} graphs:
     * a standard prefill graph (returning {@code k_rope_L}, {@code v_heads_L}, {@code lm_logits})
     * and a paged multi-stream decode graph (built via {@code LLaMAArchitecture.buildPagedDecodeGraph}).
     */
    public static class PagedSameDiffStepBackend implements BatchStepBackend {
        private final SameDiff prefillGraph;
        private final SameDiff pagedDecodeGraph;
        private final int numLayers;
        private final int numKvHeads;
        private final int headDim;
        private final DataType kvDtype;
        private final double ropeFreqBase;
        private final double ropeFreqScale;
        private final int rotaryDims;
        private final String logitsOutputName;

        public PagedSameDiffStepBackend(SameDiff prefillGraph,
                                        SameDiff pagedDecodeGraph,
                                        int numLayers,
                                        int numKvHeads,
                                        int headDim,
                                        DataType kvDtype,
                                        double ropeFreqBase,
                                        double ropeFreqScale,
                                        int rotaryDims) {
            this.prefillGraph = Objects.requireNonNull(prefillGraph, "prefillGraph");
            this.pagedDecodeGraph = Objects.requireNonNull(pagedDecodeGraph, "pagedDecodeGraph");
            this.numLayers = numLayers;
            this.numKvHeads = numKvHeads;
            this.headDim = headDim;
            this.kvDtype = kvDtype == null ? DataType.FLOAT : kvDtype;
            this.ropeFreqBase = ropeFreqBase > 0.0 ? ropeFreqBase : 10000.0;
            this.ropeFreqScale = ropeFreqScale > 0.0 ? ropeFreqScale : 1.0;
            this.rotaryDims = rotaryDims;
            this.logitsOutputName = prefillGraph.hasVariable("lm_logits") ? "lm_logits" : "logits";
        }

        @Override
        public INDArray prefillChunk(int slotIdx, int[] chunkTokenIds, int startPosition, PagedKVCache[] layerCaches) {
            int chunkLen = chunkTokenIds.length;
            int totalKvLen = startPosition + chunkLen;
            long[] tokenLongs = new long[chunkLen];
            for (int i = 0; i < chunkLen; i++) {
                tokenLongs[i] = chunkTokenIds[i];
            }

            Map<String, INDArray> feeds = new HashMap<>();
            List<INDArray> toClose = new ArrayList<>();
            try {
                INDArray inputIds = Nd4j.createFromArray(tokenLongs).reshape(1, chunkLen);
                feeds.put("input_ids", inputIds);
                toClose.add(inputIds);

                if (prefillGraph.hasVariable("position_offset")) {
                    INDArray posOff = Nd4j.scalar(DataType.INT64, (long) startPosition);
                    feeds.put("position_offset", posOff);
                    toClose.add(posOff);
                }
                if (prefillGraph.hasVariable("cache_position")) {
                    INDArray cachePos = Nd4j.scalar(DataType.INT64, (long) startPosition);
                    feeds.put("cache_position", cachePos);
                    toClose.add(cachePos);
                }
                if (prefillGraph.hasVariable("actual_sequence_length")) {
                    INDArray actualLen = Nd4j.scalar(DataType.INT64, (long) chunkLen);
                    feeds.put("actual_sequence_length", actualLen);
                    toClose.add(actualLen);
                }
                if (prefillGraph.hasVariable("_causal_mask")) {
                    INDArray mask = buildChunkCausalMask(startPosition, chunkLen);
                    feeds.put("_causal_mask", mask);
                    toClose.add(mask);
                }

                for (int layer = 0; layer < numLayers; layer++) {
                    String kName = "past_key_values." + layer + ".key";
                    String vName = "past_key_values." + layer + ".value";
                    if (prefillGraph.hasVariable(kName) && prefillGraph.hasVariable(vName)) {
                        INDArray kBuf = Nd4j.zeros(kvDtype, 1, totalKvLen, numKvHeads, headDim);
                        INDArray vBuf = Nd4j.zeros(kvDtype, 1, totalKvLen, numKvHeads, headDim);
                        if (startPosition > 0) {
                            try (INDArray existingK = layerCaches[layer].gatherKeys(slotIdx);
                                 INDArray existingV = layerCaches[layer].gatherValues(slotIdx)) {
                                kBuf.get(NDArrayIndex.point(0), NDArrayIndex.interval(0, startPosition),
                                        NDArrayIndex.all(), NDArrayIndex.all()).assign(existingK);
                                vBuf.get(NDArrayIndex.point(0), NDArrayIndex.interval(0, startPosition),
                                        NDArrayIndex.all(), NDArrayIndex.all()).assign(existingV);
                            }
                        }
                        feeds.put(kName, kBuf);
                        feeds.put(vName, vBuf);
                        toClose.add(kBuf);
                        toClose.add(vBuf);
                    }
                }

                List<String> outs = new ArrayList<>();
                outs.add(logitsOutputName);
                for (int layer = 0; layer < numLayers; layer++) {
                    if (prefillGraph.hasVariable("k_rope_" + layer) && prefillGraph.hasVariable("v_heads_" + layer)) {
                        outs.add("k_rope_" + layer);
                        outs.add("v_heads_" + layer);
                    }
                }

                Map<String, INDArray> results = prefillGraph.output(feeds, outs.toArray(new String[0]));
                try {
                    for (int layer = 0; layer < numLayers; layer++) {
                        INDArray kOut = results.get("k_rope_" + layer);
                        INDArray vOut = results.get("v_heads_" + layer);
                        if (kOut != null && vOut != null) {
                            layerCaches[layer].append(slotIdx, kOut, vOut);
                        }
                    }
                    INDArray logits = results.get(logitsOutputName);
                    return logits.get(NDArrayIndex.point(0), NDArrayIndex.point(chunkLen - 1), NDArrayIndex.all()).dup('c');
                } finally {
                    for (INDArray arr : results.values()) {
                        if (arr != null && !arr.wasClosed()) {
                            arr.close();
                        }
                    }
                }
            } finally {
                for (INDArray arr : toClose) {
                    if (arr != null && !arr.wasClosed()) {
                        arr.close();
                    }
                }
            }
        }

        @Override
        public INDArray decodeBatch(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                    int bucketBatchSize, PagedKVCache[] layerCaches) {
            int activeCount = activeSlots.length;
            int bucketB = Math.max(activeCount, bucketBatchSize);
            int maxBlocks = layerCaches[0].getMaxBlocksPerSeq();

            // Pre-allocate physical blocks for all active slots across all layers.
            for (int layer = 0; layer < numLayers; layer++) {
                for (int i = 0; i < activeCount; i++) {
                    layerCaches[layer].ensureBlocksAllocated(activeSlots[i], positions[i] + 1);
                }
            }

            long[][] tokensArr = new long[bucketB][1];
            int[][] pageTablesArr = new int[bucketB][maxBlocks];
            int[] preLensArr = new int[bucketB];
            int[] postLensArr = new int[bucketB];
            int[] ropePositions = new int[bucketB];

            try (INDArray activeTables = layerCaches[0].getPageTablesForSlots(activeSlots)) {
                for (int i = 0; i < bucketB; i++) {
                    if (i < activeCount) {
                        tokensArr[i][0] = inputTokenIds[i];
                        preLensArr[i] = positions[i];
                        postLensArr[i] = positions[i] + 1;
                        ropePositions[i] = positions[i];
                        for (int b = 0; b < maxBlocks; b++) {
                            pageTablesArr[i][b] = activeTables.getInt(i, b);
                        }
                    } else {
                        // Padding lane: pre_context_lens=-1 and page_tables=-1 make PagedKvAppend a no-op;
                        // context_lens=0 makes PagedAttentionForward zero the lane without reading pools.
                        tokensArr[i][0] = 0L;
                        preLensArr[i] = -1;
                        postLensArr[i] = 0;
                        ropePositions[i] = 0;
                        Arrays.fill(pageTablesArr[i], -1);
                    }
                }
            }

            INDArray[] cosSin = computeBatchedRopeCosSin(ropePositions, headDim, rotaryDims, ropeFreqBase, ropeFreqScale);
            INDArray ropeCos = cosSin[0];
            INDArray ropeSin = cosSin[1];
            List<INDArray> toClose = new ArrayList<>();
            toClose.add(ropeCos);
            toClose.add(ropeSin);

            try {
                Map<String, INDArray> feeds = new HashMap<>();
                INDArray inputIds = Nd4j.createFromArray(tokensArr);
                INDArray pageTables = Nd4j.createFromArray(pageTablesArr);
                INDArray preLens = Nd4j.createFromArray(preLensArr);
                INDArray postLens = Nd4j.createFromArray(postLensArr);
                toClose.add(inputIds);
                toClose.add(pageTables);
                toClose.add(preLens);
                toClose.add(postLens);

                feeds.put("input_ids", inputIds);
                feeds.put("rope_cos", ropeCos);
                feeds.put("rope_sin", ropeSin);
                feeds.put("page_tables", pageTables);
                feeds.put("pre_context_lens", preLens);
                feeds.put("context_lens", postLens);

                List<String> outs = new ArrayList<>();
                String decodeLogitsName = pagedDecodeGraph.hasVariable("lm_logits") ? "lm_logits" : "logits";
                outs.add(decodeLogitsName);
                for (int layer = 0; layer < numLayers; layer++) {
                    feeds.put("kv_pool_key." + layer, layerCaches[layer].getKeyBlockPool());
                    feeds.put("kv_pool_value." + layer, layerCaches[layer].getValueBlockPool());
                    if (pagedDecodeGraph.hasVariable("k_rope_" + layer)
                            && pagedDecodeGraph.hasVariable("v_heads_" + layer)) {
                        outs.add("k_rope_" + layer);
                        outs.add("v_heads_" + layer);
                    }
                }

                Map<String, INDArray> results = pagedDecodeGraph.output(feeds, outs.toArray(new String[0]));
                try {
                    // Commit active slices into each layer's PagedKVCache via batched native PagedKvAppend
                    // so keyBlockPool + seqLengths stay authoritative regardless of DSP copy semantics.
                    for (int layer = 0; layer < numLayers; layer++) {
                        INDArray kOut = results.get("k_rope_" + layer);
                        INDArray vOut = results.get("v_heads_" + layer);
                        if (kOut != null && vOut != null) {
                            INDArray kActive = activeCount == bucketB ? kOut
                                    : kOut.get(NDArrayIndex.interval(0, activeCount), NDArrayIndex.all(),
                                            NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
                            INDArray vActive = activeCount == bucketB ? vOut
                                    : vOut.get(NDArrayIndex.interval(0, activeCount), NDArrayIndex.all(),
                                            NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
                            try {
                                layerCaches[layer].appendBatch(activeSlots, kActive, vActive);
                            } finally {
                                if (kActive != kOut) kActive.close();
                                if (vActive != vOut) vActive.close();
                            }
                        } else {
                            for (int slot : activeSlots) {
                                layerCaches[layer].advanceSequenceLength(slot, 1);
                            }
                        }
                    }

                    INDArray logits = results.get(decodeLogitsName);
                    return logits.get(NDArrayIndex.interval(0, activeCount), NDArrayIndex.point(0), NDArrayIndex.all())
                            .dup('c');
                } finally {
                    for (INDArray arr : results.values()) {
                        if (arr != null && !arr.wasClosed()) {
                            arr.close();
                        }
                    }
                }
            } finally {
                for (INDArray arr : toClose) {
                    if (arr != null && !arr.wasClosed()) {
                        arr.close();
                    }
                }
            }
        }

        private static INDArray buildChunkCausalMask(int startPosition, int chunkLen) {
            int totalKv = startPosition + chunkLen;
            float[] mask = new float[chunkLen * totalKv];
            for (int q = 0; q < chunkLen; q++) {
                int maxVisible = startPosition + q;
                for (int k = 0; k < totalKv; k++) {
                    mask[q * totalKv + k] = (k <= maxVisible) ? 0.0f : -1e9f;
                }
            }
            return Nd4j.create(mask, new long[]{1, 1, chunkLen, totalKv}, 'c');
        }
    }

    /**
     * Compute per-stream batched RoPE {@code cos} and {@code sin} tables of shape
     * {@code [positions.length, 1, headDim/2]} matching libnd4j's {@code ropeInverseFrequency}.
     */
    public static INDArray[] computeBatchedRopeCosSin(int[] positions,
                                                      int headDim,
                                                      int rotaryDims,
                                                      double freqBase,
                                                      double freqScale) {
        int batch = positions.length;
        int halfDim = headDim / 2;
        int rotDims = (rotaryDims > 0 && rotaryDims < headDim) ? rotaryDims : headDim;
        int halfRot = rotDims / 2;
        float[] invFreq = new float[halfDim];
        for (int p = 0; p < halfRot; p++) {
            double exp = (2.0 * p) / (double) rotDims;
            invFreq[p] = (float) (freqScale / Math.pow(freqBase, exp));
        }

        float[] cosData = new float[batch * halfDim];
        float[] sinData = new float[batch * halfDim];
        for (int b = 0; b < batch; b++) {
            float pos = (float) positions[b];
            int base = b * halfDim;
            for (int p = 0; p < halfDim; p++) {
                if (p < halfRot) {
                    double theta = (double) pos * (double) invFreq[p];
                    cosData[base + p] = (float) Math.cos(theta);
                    sinData[base + p] = (float) Math.sin(theta);
                } else {
                    cosData[base + p] = 1.0f;
                    sinData[base + p] = 0.0f;
                }
            }
        }
        INDArray cos = Nd4j.create(cosData, new long[]{batch, 1, halfDim}, 'c');
        INDArray sin = Nd4j.create(sinData, new long[]{batch, 1, halfDim}, 'c');
        return new INDArray[]{cos, sin};
    }

    /** Live telemetry for continuous batching execution. */
    @Getter
    public static final class EngineStats {
        private long requestsSubmitted;
        private long requestsCompleted;
        private long requestsCancelled;
        private long prefillChunksExecuted;
        private long batchedDecodeSteps;
        private long totalDecodeTokens;
        private long prefixBlocksShared;
        private long prefixTokensSkipped;

        public double averageDecodeBatchSize() {
            return batchedDecodeSteps > 0 ? (double) totalDecodeTokens / (double) batchedDecodeSteps : 0.0;
        }
    }

    private static final class RequestMeta {
        final int requestId;
        final int[] promptTokenIds;
        final int maxNewTokens;
        final SamplingConfig sampling;
        final Set<Integer> stopTokenIds;
        final Consumer<Integer> tokenCallback;
        final CompletableFuture<GenerationResult> future;
        final Random rng;
        final long startTimeMs;
        volatile boolean cancelled;
        int prefillCursor;
        int kvPosition;
        int lastToken;
        int sharedPrefixTokens;

        RequestMeta(int requestId,
                    int[] promptTokenIds,
                    int maxNewTokens,
                    SamplingConfig sampling,
                    Set<Integer> stopTokenIds,
                    Consumer<Integer> tokenCallback) {
            this.requestId = requestId;
            this.promptTokenIds = promptTokenIds.clone();
            this.maxNewTokens = maxNewTokens;
            this.sampling = sampling != null ? sampling : SamplingConfig.greedy();
            this.stopTokenIds = stopTokenIds != null ? new HashSet<>(stopTokenIds) : Collections.emptySet();
            this.tokenCallback = tokenCallback;
            this.future = new CompletableFuture<>();
            Long seed = this.sampling.getSeed();
            this.rng = (seed != null && seed >= 0L) ? new Random(seed) : new Random(42L + requestId);
            this.startTimeMs = System.currentTimeMillis();
        }
    }

    @Getter private final ContinuousBatchConfig config;
    @Getter private final ContinuousBatchScheduler scheduler;
    private final PagedKVCache[] layerCaches;
    private final BatchStepBackend backend;
    private final Tokenizer tokenizer;
    private final Set<Integer> defaultStopTokenIds;
    @Getter private final AutoFitAdmissionPlanner.AdmissionReceipt admissionReceipt;
    @Getter private final EngineStats stats = new EngineStats();

    private final Map<Integer, RequestMeta> requestMetas = new ConcurrentHashMap<>();
    private final Map<Integer, RequestMeta> slotMetas = new HashMap<>();
    private final Map<Integer, GenerationResult> completedResults = new LinkedHashMap<>();

    public ContinuousBatchEngine(ContinuousBatchConfig config,
                                 BatchStepBackend backend,
                                 Tokenizer tokenizer,
                                 GenerationPipeline.ModelMetadata modelMetadata,
                                 int numLayers,
                                 int numKvHeads,
                                 int headDim,
                                 DataType kvDtype,
                                 Set<Integer> defaultStopTokenIds) {
        this.config = Objects.requireNonNull(config, "config");
        this.backend = Objects.requireNonNull(backend, "backend");
        this.tokenizer = tokenizer;
        this.defaultStopTokenIds = defaultStopTokenIds != null
                ? new HashSet<>(defaultStopTokenIds) : Collections.emptySet();
        if (config.getMaxStreams() <= 0) {
            throw new IllegalArgumentException("maxStreams must be positive");
        }
        if (numLayers <= 0 || numKvHeads <= 0 || headDim <= 0) {
            throw new IllegalArgumentException("numLayers, numKvHeads, and headDim must be positive");
        }

        long availableMem = config.getAvailableMemoryBytesOverride() > 0L
                ? config.getAvailableMemoryBytesOverride()
                : GenerationRuntimeBudget.detectPostLoadAvailableMemoryBytes();
        this.admissionReceipt = GenerationRuntimeBudget.evaluateAdmission(
                modelMetadata,
                KvCacheStrategy.PAGED,
                0,
                3,
                availableMem,
                false,
                config.getMaxContextLength(),
                0L,
                config.getMaxStreams(),
                GenerationRuntimeBudget.estimatePrefillActivationBytes(
                        modelMetadata, config.getPrefillChunkSize(), config.getMaxContextLength()));
        if (config.isFailClosedMemoryAdmission() && !admissionReceipt.isAdmitted()) {
            throw new IllegalStateException("ContinuousBatchEngine fail-closed memory admission refused: "
                    + admissionReceipt.getRefusalReason());
        }

        DataType resolvedKvDtype = kvDtype == null ? DataType.FLOAT : kvDtype;
        this.layerCaches = new PagedKVCache[numLayers];
        for (int layer = 0; layer < numLayers; layer++) {
            this.layerCaches[layer] = new PagedKVCache(
                    config.getMaxStreams(),
                    config.getMaxContextLength(),
                    numKvHeads,
                    headDim,
                    config.getBlockSize(),
                    resolvedKvDtype,
                    config.getPoolHeadroomFactor());
        }
        this.scheduler = new ContinuousBatchScheduler(config.getMaxStreams());
        // Layer 0 cache is attached to scheduler for reference; finishAndCleanup frees all layers cleanly.
        this.scheduler.setKvCache(this.layerCaches[0]);
    }

    /** Submit a text prompt request to the continuous batching queue. */
    public CompletableFuture<GenerationResult> submit(String prompt,
                                                      int maxNewTokens,
                                                      SamplingConfig sampling,
                                                      Consumer<Integer> tokenCallback) {
        if (tokenizer == null) {
            throw new IllegalStateException("Tokenizer is required to submit text prompts; use submitTokenIds()");
        }
        int[] promptIds = tokenizer.encode(prompt, true).getIds();
        return submitTokenIds(promptIds, maxNewTokens, sampling, tokenCallback);
    }

    /** Submit pre-tokenized prompt IDs to the continuous batching queue. */
    public CompletableFuture<GenerationResult> submitTokenIds(int[] promptTokenIds,
                                                              int maxNewTokens,
                                                              SamplingConfig sampling,
                                                              Consumer<Integer> tokenCallback) {
        Objects.requireNonNull(promptTokenIds, "promptTokenIds");
        if (promptTokenIds.length == 0) {
            throw new IllegalArgumentException("promptTokenIds must be non-empty");
        }
        if (maxNewTokens <= 0) {
            throw new IllegalArgumentException("maxNewTokens must be positive");
        }
        if (promptTokenIds.length + maxNewTokens > config.getMaxContextLength()) {
            throw new IllegalArgumentException("Prompt + maxNewTokens (" + (promptTokenIds.length + maxNewTokens)
                    + ") exceeds maxContextLength (" + config.getMaxContextLength() + ")");
        }

        int requestId = scheduler.submit(promptTokenIds, maxNewTokens);
        Set<Integer> stops = new HashSet<>(defaultStopTokenIds);
        if (tokenizer != null && tokenizer.getEosTokenId() >= 0) {
            stops.add(tokenizer.getEosTokenId());
        }
        RequestMeta meta = new RequestMeta(requestId, promptTokenIds, maxNewTokens, sampling, stops, tokenCallback);
        requestMetas.put(requestId, meta);
        stats.requestsSubmitted++;
        return meta.future;
    }

    /** Cancel a queued or active request; its slot and KV blocks are reclaimed on the next tick. */
    public boolean cancel(int requestId) {
        RequestMeta meta = requestMetas.get(requestId);
        if (meta == null) {
            return false;
        }
        meta.cancelled = true;
        return true;
    }

    /**
     * Execute one continuous-batching scheduler tick:
     * <ol>
     *   <li>Admit waiting requests into free slots (with zero-copy prefix block sharing when enabled).</li>
     *   <li>Reclaim any cancelled slots immediately.</li>
     *   <li>Run up to {@code maxPrefillChunksPerTick} chunked prefill steps.</li>
     *   <li>Run ONE batched multi-stream decode step advancing all active {@code DECODE} streams together.</li>
     * </ol>
     *
     * @return number of tokens generated across all streams during this tick
     */
    public int step() {
        // 1. Admit newly scheduled requests into free slots + try zero-copy prefix sharing.
        List<ContinuousBatchScheduler.SlotAssignment> newlyAssigned = scheduler.scheduleNewRequests();
        for (ContinuousBatchScheduler.SlotAssignment assignment : newlyAssigned) {
            int slotIdx = assignment.getSlotIndex();
            RequestMeta meta = requestMetas.get(assignment.getRequest().getRequestId());
            if (meta == null || meta.cancelled) {
                finishAndCleanup(slotIdx, meta, GenerationResult.FinishReason.CANCELLED);
                continue;
            }
            slotMetas.put(slotIdx, meta);
            if (config.isEnablePrefixSharing()) {
                trySharePrefixFromActiveDonor(slotIdx, meta);
            }
        }

        // 2. Reclaim any active slots that were cancelled between ticks.
        for (int s = 0; s < config.getMaxStreams(); s++) {
            RequestMeta meta = slotMetas.get(s);
            if (meta != null && meta.cancelled) {
                finishAndCleanup(s, meta, GenerationResult.FinishReason.CANCELLED);
            }
        }

        int tokensProduced = 0;

        // 3. Interleaved chunked prefill (bounded chunks per tick so active decoders never stall).
        List<ContinuousBatchScheduler.SlotAssignment> prefillSlots = scheduler.getPrefillSlots();
        int prefillBudget = Math.max(1, config.getMaxPrefillChunksPerTick());
        int prefillRan = 0;
        for (ContinuousBatchScheduler.SlotAssignment assignment : prefillSlots) {
            if (prefillRan >= prefillBudget) {
                break;
            }
            int slotIdx = assignment.getSlotIndex();
            RequestMeta meta = slotMetas.get(slotIdx);
            if (meta == null || meta.cancelled) {
                finishAndCleanup(slotIdx, meta, GenerationResult.FinishReason.CANCELLED);
                continue;
            }
            int remainingPrompt = meta.promptTokenIds.length - meta.prefillCursor;
            int take = Math.min(config.getPrefillChunkSize(), remainingPrompt);
            int[] chunk = Arrays.copyOfRange(meta.promptTokenIds, meta.prefillCursor, meta.prefillCursor + take);
            INDArray logits = backend.prefillChunk(slotIdx, chunk, meta.prefillCursor, layerCaches);
            stats.prefillChunksExecuted++;
            prefillRan++;
            meta.prefillCursor += take;
            meta.kvPosition += take;

            try {
                if (meta.prefillCursor >= meta.promptTokenIds.length) {
                    int firstTok = sampleToken(logits, meta.sampling, meta.rng);
                    assignment.addToken(firstTok);
                    meta.lastToken = firstTok;
                    tokensProduced++;
                    if (meta.tokenCallback != null) {
                        meta.tokenCallback.accept(firstTok);
                    }
                    if (meta.stopTokenIds.contains(firstTok)) {
                        finishAndCleanup(slotIdx, meta, GenerationResult.FinishReason.EOS);
                    } else if (assignment.hasReachedMaxTokens()) {
                        finishAndCleanup(slotIdx, meta, GenerationResult.FinishReason.MAX_TOKENS);
                    } else {
                        scheduler.transitionToDecode(slotIdx);
                    }
                }
            } finally {
                if (logits != null && !logits.wasClosed()) {
                    logits.close();
                }
            }
        }

        // 4. Batched multi-stream decode step across ALL active DECODE slots in ONE forward pass.
        List<ContinuousBatchScheduler.SlotAssignment> decodeSlots = scheduler.getDecodeSlots();
        if (!decodeSlots.isEmpty()) {
            int n = decodeSlots.size();
            int[] activeSlots = new int[n];
            int[] inputTokenIds = new int[n];
            int[] positions = new int[n];
            for (int i = 0; i < n; i++) {
                ContinuousBatchScheduler.SlotAssignment a = decodeSlots.get(i);
                int slotIdx = a.getSlotIndex();
                RequestMeta meta = slotMetas.get(slotIdx);
                activeSlots[i] = slotIdx;
                inputTokenIds[i] = meta.lastToken;
                positions[i] = meta.kvPosition;
            }

            int bucketB = config.selectBucket(n);
            INDArray batchLogits = backend.decodeBatch(activeSlots, inputTokenIds, positions, bucketB, layerCaches);
            stats.batchedDecodeSteps++;
            stats.totalDecodeTokens += n;

            try {
                for (int i = 0; i < n; i++) {
                    ContinuousBatchScheduler.SlotAssignment a = decodeSlots.get(i);
                    int slotIdx = activeSlots[i];
                    RequestMeta meta = slotMetas.get(slotIdx);
                    INDArray rowLogits = batchLogits.rank() == 2 ? batchLogits.getRow(i) : batchLogits;
                    int nextTok = sampleToken(rowLogits, meta.sampling, meta.rng);
                    a.addToken(nextTok);
                    meta.kvPosition++;
                    meta.lastToken = nextTok;
                    tokensProduced++;
                    if (meta.tokenCallback != null) {
                        meta.tokenCallback.accept(nextTok);
                    }
                    if (meta.stopTokenIds.contains(nextTok)) {
                        finishAndCleanup(slotIdx, meta, GenerationResult.FinishReason.EOS);
                    } else if (a.hasReachedMaxTokens()) {
                        finishAndCleanup(slotIdx, meta, GenerationResult.FinishReason.MAX_TOKENS);
                    }
                }
            } finally {
                if (batchLogits != null && !batchLogits.wasClosed()) {
                    batchLogits.close();
                }
            }
        }

        return tokensProduced;
    }

    /** Run scheduler ticks until all queued and active streams complete. */
    public Map<Integer, GenerationResult> drainAll() {
        while (scheduler.hasWork()) {
            step();
        }
        return Collections.unmodifiableMap(new LinkedHashMap<>(completedResults));
    }

    /** Return the shared paged KV cache for {@code layerIdx} (for inspection/testing). */
    public PagedKVCache getLayerKvCache(int layerIdx) {
        return layerCaches[layerIdx];
    }

    private void trySharePrefixFromActiveDonor(int targetSlot, RequestMeta targetMeta) {
        int blockSize = config.getBlockSize();
        if (targetMeta.promptTokenIds.length <= blockSize) {
            return;
        }
        int bestDonor = -1;
        int bestBlocks = 0;
        for (Map.Entry<Integer, RequestMeta> entry : slotMetas.entrySet()) {
            int donorSlot = entry.getKey();
            if (donorSlot == targetSlot) {
                continue;
            }
            RequestMeta donorMeta = entry.getValue();
            if (donorMeta == null || donorMeta.cancelled) {
                continue;
            }
            int donorFilled = Math.min(donorMeta.prefillCursor, layerCaches[0].getSequenceLength(donorSlot));
            if (donorFilled < blockSize) {
                continue;
            }
            int maxComparable = Math.min(donorFilled, targetMeta.promptTokenIds.length - 1);
            int common = 0;
            while (common < maxComparable
                    && common < donorMeta.promptTokenIds.length
                    && donorMeta.promptTokenIds[common] == targetMeta.promptTokenIds[common]) {
                common++;
            }
            int fullBlocks = common / blockSize;
            if (fullBlocks > bestBlocks) {
                bestBlocks = fullBlocks;
                bestDonor = donorSlot;
            }
        }

        if (bestDonor >= 0 && bestBlocks > 0) {
            for (PagedKVCache cache : layerCaches) {
                cache.sharePrefixBlocks(bestDonor, bestBlocks, targetSlot);
            }
            int sharedTokens = bestBlocks * blockSize;
            targetMeta.prefillCursor = sharedTokens;
            targetMeta.kvPosition = sharedTokens;
            targetMeta.sharedPrefixTokens = sharedTokens;
            stats.prefixBlocksShared += bestBlocks;
            stats.prefixTokensSkipped += sharedTokens;
            log.debug("Zero-copy shared {} prefix blocks ({} tokens) from slot {} -> slot {}",
                    bestBlocks, sharedTokens, bestDonor, targetSlot);
        }
    }

    private void finishAndCleanup(int slotIdx, RequestMeta meta, GenerationResult.FinishReason reason) {
        ContinuousBatchScheduler.SlotAssignment assignment = scheduler.getSlot(slotIdx);
        int[] tokenIds = assignment != null
                ? assignment.getGeneratedTokens().stream().mapToInt(Integer::intValue).toArray()
                : new int[0];

        // Free KV blocks on layers 1..N-1 explicitly (scheduler frees layer 0 via setKvCache).
        for (int layer = 1; layer < layerCaches.length; layer++) {
            layerCaches[layer].freeSequence(slotIdx);
        }
        scheduler.finishSlot(slotIdx, reason);
        slotMetas.remove(slotIdx);

        if (meta != null) {
            String text = tokenizer != null ? tokenizer.decode(tokenIds, true) : "";
            long elapsedMs = Math.max(1L, System.currentTimeMillis() - meta.startTimeMs);
            GenerationResult result = GenerationResult.builder()
                    .text(text)
                    .tokenIds(tokenIds)
                    .generatedTokenCount(tokenIds.length)
                    .promptTokenCount(meta.promptTokenIds.length)
                    .totalTokenCount(meta.promptTokenIds.length + tokenIds.length)
                    .finishReason(reason)
                    .generationTimeMs(elapsedMs)
                    .tokensPerSecond((tokenIds.length * 1000.0) / elapsedMs)
                    .build();
            completedResults.put(meta.requestId, result);
            if (reason == GenerationResult.FinishReason.CANCELLED) {
                stats.requestsCancelled++;
            } else {
                stats.requestsCompleted++;
            }
            meta.future.complete(result);
        }
    }

    private static int sampleToken(INDArray logitsRow, SamplingConfig sampling, Random rng) {
        float[] scores = logitsRow.toFloatVector();
        if (sampling == null || sampling.isGreedy() || sampling.getTemperature() <= 0.0) {
            int bestIdx = 0;
            float bestVal = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < scores.length; i++) {
                if (scores[i] > bestVal) {
                    bestVal = scores[i];
                    bestIdx = i;
                }
            }
            return bestIdx;
        }
        double invTemp = 1.0 / sampling.getTemperature();
        double max = Double.NEGATIVE_INFINITY;
        double[] scaled = new double[scores.length];
        for (int i = 0; i < scores.length; i++) {
            scaled[i] = scores[i] * invTemp;
            if (scaled[i] > max) max = scaled[i];
        }
        double sum = 0.0;
        for (int i = 0; i < scaled.length; i++) {
            scaled[i] = Math.exp(scaled[i] - max);
            sum += scaled[i];
        }
        double r = rng.nextDouble() * sum;
        double acc = 0.0;
        for (int i = 0; i < scaled.length; i++) {
            acc += scaled[i];
            if (acc >= r) return i;
        }
        return scaled.length - 1;
    }

    @Override
    public void close() {
        for (PagedKVCache cache : layerCaches) {
            if (cache != null) {
                cache.close();
            }
        }
    }
}
