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
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintMasker;
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintPieceTable;
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintVocabCache;
import org.eclipse.deeplearning4j.llm.generation.constraint.TextConstraint;
import org.eclipse.deeplearning4j.llm.generation.constraint.TokenMask;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KVCacheHostOffloader;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvChunkDiskStore;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.generation.sampling.StopTokenSuppression;
import org.eclipse.deeplearning4j.llm.generation.speculative.NgramSpeculator;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.AutoFitAdmissionPlanner;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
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
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Consumer;
import java.util.function.Function;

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

        /**
         * Adapter-aware batched decode hook for multi-LoRA serving (each lane carries an optional
         * adapter ID; {@code null} selects base weights). Defaults to {@link #decodeBatch}.
         */
        default INDArray decodeBatchWithAdapters(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                                 int bucketBatchSize, String[] adapterIds,
                                                 PagedKVCache[] layerCaches) {
            return decodeBatch(activeSlots, inputTokenIds, positions, bucketBatchSize, layerCaches);
        }

        /**
         * Optional co-batched ragged prefill+decode hook (Sarathi / vLLM V1 style) so prefill
         * tokens and decode steps share ONE forward pass when supported by the backend.
         * Returning {@code false} falls back to interleaved chunked prefill + batched decode.
         */
        default boolean supportsMixedPrefillDecode() {
            return false;
        }

        /**
         * Execute a unified co-batched step mixing active decode lanes and single-token prefill
         * lanes in ONE forward pass. Defaults to {@link #decodeBatchWithAdapters}.
         */
        default INDArray mixedStep(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                   int bucketBatchSize, String[] adapterIds,
                                   PagedKVCache[] layerCaches) {
            return decodeBatchWithAdapters(activeSlots, inputTokenIds, positions, bucketBatchSize, adapterIds, layerCaches);
        }

        /**
         * Prefill a chunk of pre-computed multimodal (VLM) embeddings {@code [1, chunkLen, hiddenSize]}
         * for {@code slotIdx} starting at {@code startPosition}, appending K/V into {@code layerCaches}
         * and returning last-position logits {@code [vocabSize]}.
         */
        default INDArray prefillEmbeddingsChunk(int slotIdx, INDArray chunkEmbeds, int startPosition,
                                                PagedKVCache[] layerCaches) {
            throw new UnsupportedOperationException(
                    "Backend " + getClass().getSimpleName() + " does not support multimodal inputs_embeds prefill");
        }

        /**
         * Verify {@code draftTokens} for {@code slotIdx} starting after {@code anchorToken} at
         * {@code startPosition}. Returns {@code [1 + draftTokens.length, vocabSize]} logits so
         * the engine can accept matching tokens and emit one bonus token, rolling back rejected
         * KV positions via {@link PagedKVCache#rollbackSequence}.
         */
        default INDArray verifyDraftTokens(int slotIdx, int anchorToken, int[] draftTokens,
                                           int startPosition, PagedKVCache[] layerCaches) {
            int steps = 1 + draftTokens.length;
            INDArray[] rows = new INDArray[steps];
            try {
                for (int i = 0; i < steps; i++) {
                    int tok = i == 0 ? anchorToken : draftTokens[i - 1];
                    INDArray stepLogits = decodeBatch(
                            new int[]{slotIdx}, new int[]{tok}, new int[]{startPosition + i}, 1, layerCaches);
                    try {
                        rows[i] = stepLogits.rank() == 2
                                ? stepLogits.getRow(0).dup()
                                : stepLogits.reshape(1, stepLogits.length()).getRow(0).dup();
                    } finally {
                        if (!stepLogits.wasClosed()) {
                            stepLogits.close();
                        }
                    }
                }
                return Nd4j.vstack(rows);
            } finally {
                for (INDArray r : rows) {
                    if (r != null && !r.wasClosed()) {
                        r.close();
                    }
                }
            }
        }

        /**
         * Returns {@code true} when this backend manages its own native per-slot KV and/or
         * recurrent state buffers (e.g. {@link HybridStatefulStepBackend}), allowing
         * {@link ContinuousBatchEngine} to skip allocating unused {@link PagedKVCache} pools.
         */
        default boolean managesOwnKvState() {
            return false;
        }

        /**
         * Live device/host memory bytes currently held by backend-owned state slabs (0 when
         * {@link #managesOwnKvState()} is {@code false}).
         */
        default long getManagedStateMemoryBytes() {
            return 0L;
        }

        /**
         * Estimated state bytes per concurrent stream at {@code maxContextLength} for
         * fail-closed admission checks (0 if unknown or managed by {@link PagedKVCache}).
         */
        default long estimateStateMemoryBytesPerSlot(int maxContextLength) {
            return 0L;
        }

        /** Notification that {@code slotIdx} has finished or been cancelled and may be recycled. */
        default void onSlotReleased(int slotIdx) {
        }

        /** Notification that {@code slotIdx}'s logical position was rolled back to {@code newLength}. */
        default void onSlotRollback(int slotIdx, int newLength) {
        }

        /**
         * Whether the backend benefits from draining all ready admitted prefill slots in the same
         * scheduler tick so concurrently arriving streams enter decode synchronized (e.g. hybrid
         * slab backends before per-batch heterogeneous {@code position_offset} kernels are active).
         */
        default boolean prefersBatchedPrefillDrain() {
            return false;
        }

        /** Deterministically release any native buffers owned by this backend on engine close. */
        default void closeBackend() {
        }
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
        private final String decodeLogitsName;
        private final boolean decodeHasModelNorm;
        private final boolean[] layerHasKvPool;
        private final boolean[] layerHasKvOutputs;
        private final List<LoraHookSpec> activeLoraHooks;
        private final float[] ropeInvFreq;
        private final int ropeHalfDim;
        private final int ropeHalfRot;
        private float[] cachedRopeCos = new float[0];
        private float[] cachedRopeSin = new float[0];
        private int cachedRopePositions = 0;
        private final Map<Long, BucketFeedBuffers> bucketFeedCache = new HashMap<>();
        private final AtomicLong reusableFeedBufferHits = new AtomicLong(0L);
        private volatile MultiLoraAdapterRegistry adapterRegistry;
        private volatile boolean captureSlotHiddenStates;
        private final Map<Integer, INDArray> latestSlotHiddenStates = new ConcurrentHashMap<>();
        private static final int MAX_LORA_PACK_CACHE_ENTRIES = 128;
        private final Map<String, CachedLoraBatchPair> loraPackCache = new LinkedHashMap<>();
        private long loraPackCacheRegistryVersion = -1L;
        private final AtomicLong loraPackCacheHits = new AtomicLong(0L);
        private final AtomicLong sgmvSegmentsExecuted = new AtomicLong(0L);
        private final AtomicLong sgmvZeroPadWorkSaved = new AtomicLong(0L);

        private static final String[][] LORA_HOOK_TARGETS = new String[][]{
                {"lora_q", "attn_q"},
                {"lora_q_a", "attn_q_a"},
                {"lora_q_b", "attn_q_b"},
                {"lora_kv_a", "attn_kv_a_mqa"},
                {"lora_k", "attn_k"},
                {"lora_v", "attn_v"},
                {"lora_o", "attn_output"},
                {"lora_gate", "ffn_gate"},
                {"lora_up", "ffn_up"},
                {"lora_down", "ffn_down"}
        };

        private static final class LoraHookSpec {
            final String targetKey;
            final String aName;
            final String bName;
            final long inDim;
            final long outDim;
            final DataType factorDtype;

            LoraHookSpec(String targetKey, String aName, String bName,
                         long inDim, long outDim, DataType factorDtype) {
                this.targetKey = targetKey;
                this.aName = aName;
                this.bName = bName;
                this.inDim = inDim;
                this.outDim = outDim;
                this.factorDtype = factorDtype;
            }
        }

        private static final class BucketFeedBuffers implements AutoCloseable {
            final int bucketB;
            final int maxBlocks;
            final int halfDim;
            final long[] tokensFlat;
            final int[] pageTablesFlat;
            final int[] preLensArr;
            final int[] postLensArr;
            final int[] ropePositions;
            final float[] cosFlat;
            final float[] sinFlat;
            final INDArray inputIds;
            final INDArray pageTables;
            final INDArray preLens;
            final INDArray postLens;
            final INDArray ropeCos;
            final INDArray ropeSin;

            BucketFeedBuffers(int bucketB, int maxBlocks, int halfDim) {
                this.bucketB = bucketB;
                this.maxBlocks = maxBlocks;
                this.halfDim = halfDim;
                this.tokensFlat = new long[bucketB];
                this.pageTablesFlat = new int[bucketB * maxBlocks];
                this.preLensArr = new int[bucketB];
                this.postLensArr = new int[bucketB];
                this.ropePositions = new int[bucketB];
                this.cosFlat = new float[bucketB * halfDim];
                this.sinFlat = new float[bucketB * halfDim];
                this.inputIds = Nd4j.create(DataType.INT64, bucketB, 1);
                this.pageTables = Nd4j.create(DataType.INT32, bucketB, maxBlocks);
                this.preLens = Nd4j.create(DataType.INT32, bucketB);
                this.postLens = Nd4j.create(DataType.INT32, bucketB);
                this.ropeCos = Nd4j.create(DataType.FLOAT, bucketB, 1, halfDim);
                this.ropeSin = Nd4j.create(DataType.FLOAT, bucketB, 1, halfDim);
            }

            void syncHostToDevice() {
                AffinityManager am = Nd4j.getAffinityManager();
                inputIds.data().setData(tokensFlat);
                am.tagLocation(inputIds, AffinityManager.Location.HOST);
                pageTables.data().setData(pageTablesFlat);
                am.tagLocation(pageTables, AffinityManager.Location.HOST);
                preLens.data().setData(preLensArr);
                am.tagLocation(preLens, AffinityManager.Location.HOST);
                postLens.data().setData(postLensArr);
                am.tagLocation(postLens, AffinityManager.Location.HOST);
                ropeCos.data().setData(cosFlat);
                am.tagLocation(ropeCos, AffinityManager.Location.HOST);
                ropeSin.data().setData(sinFlat);
                am.tagLocation(ropeSin, AffinityManager.Location.HOST);
            }

            @Override
            public void close() {
                if (!inputIds.wasClosed()) inputIds.close();
                if (!pageTables.wasClosed()) pageTables.close();
                if (!preLens.wasClosed()) preLens.close();
                if (!postLens.wasClosed()) postLens.close();
                if (!ropeCos.wasClosed()) ropeCos.close();
                if (!ropeSin.wasClosed()) ropeSin.close();
            }
        }

        private static final class CachedLoraBatchPair implements AutoCloseable {
            final INDArray batchA;
            final INDArray batchB;

            CachedLoraBatchPair(INDArray batchA, INDArray batchB) {
                this.batchA = batchA;
                this.batchB = batchB;
            }

            @Override
            public void close() {
                if (batchA != null && !batchA.wasClosed()) {
                    batchA.close();
                }
                if (batchB != null && !batchB.wasClosed()) {
                    batchB.close();
                }
            }
        }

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
            this.decodeLogitsName = pagedDecodeGraph.hasVariable("lm_logits") ? "lm_logits" : "logits";
            this.decodeHasModelNorm = pagedDecodeGraph.hasVariable("model.norm");
            this.layerHasKvPool = new boolean[numLayers];
            this.layerHasKvOutputs = new boolean[numLayers];
            List<LoraHookSpec> hooks = new ArrayList<>();
            for (int layer = 0; layer < numLayers; layer++) {
                this.layerHasKvPool[layer] = pagedDecodeGraph.hasVariable("kv_pool_key." + layer);
                this.layerHasKvOutputs[layer] = pagedDecodeGraph.hasVariable("k_rope_" + layer)
                        && pagedDecodeGraph.hasVariable("v_heads_" + layer);
                for (String[] spec : LORA_HOOK_TARGETS) {
                    String aName = spec[0] + "_a." + layer;
                    String bName = spec[0] + "_b." + layer;
                    if (pagedDecodeGraph.hasVariable(aName) && pagedDecodeGraph.hasVariable(bName)) {
                        SDVariable aVar = pagedDecodeGraph.getVariable(aName);
                        SDVariable bVar = pagedDecodeGraph.getVariable(bName);
                        long[] aShape = aVar.getShape();
                        long[] bShape = bVar.getShape();
                        long inDim = aShape != null && aShape.length >= 2 && aShape[1] > 0 ? aShape[1] : 0L;
                        long outDim = bShape != null && bShape.length >= 3 && bShape[2] > 0 ? bShape[2] : 0L;
                        DataType factorDtype = aVar.dataType() != null ? aVar.dataType() : DataType.FLOAT;
                        hooks.add(new LoraHookSpec("blk." + layer + "." + spec[1], aName, bName,
                                inDim, outDim, factorDtype));
                    }
                }
            }
            this.activeLoraHooks = Collections.unmodifiableList(hooks);
            this.ropeHalfDim = headDim / 2;
            int rotDims = (rotaryDims > 0 && rotaryDims < headDim) ? rotaryDims : headDim;
            this.ropeHalfRot = rotDims / 2;
            this.ropeInvFreq = new float[this.ropeHalfDim];
            for (int p = 0; p < this.ropeHalfRot; p++) {
                double exp = (2.0 * p) / (double) rotDims;
                this.ropeInvFreq[p] = (float) (this.ropeFreqScale / Math.pow(this.ropeFreqBase, exp));
            }
        }

        public void setAdapterRegistry(MultiLoraAdapterRegistry adapterRegistry) {
            this.adapterRegistry = adapterRegistry;
            clearLoraPackCache();
        }

        public MultiLoraAdapterRegistry getAdapterRegistry() {
            return adapterRegistry;
        }

        public long getLoraPackCacheHits() {
            return loraPackCacheHits.get();
        }

        public long getSgmvSegmentsExecuted() {
            return sgmvSegmentsExecuted.get();
        }

        public long getSgmvZeroPadWorkSaved() {
            return sgmvZeroPadWorkSaved.get();
        }

        public long getReusableFeedBufferHits() {
            return reusableFeedBufferHits.get();
        }

        public synchronized void clearReusableFeedBuffers() {
            for (BucketFeedBuffers buf : bucketFeedCache.values()) {
                if (buf != null) {
                    buf.close();
                }
            }
            bucketFeedCache.clear();
        }

        private synchronized BucketFeedBuffers acquireBucketFeedBuffers(int bucketB, int maxBlocks) {
            long key = (((long) bucketB) << 32) | (maxBlocks & 0xFFFFFFFFL);
            BucketFeedBuffers existing = bucketFeedCache.get(key);
            if (existing != null && !existing.inputIds.wasClosed()) {
                reusableFeedBufferHits.incrementAndGet();
                return existing;
            }
            BucketFeedBuffers created = new BucketFeedBuffers(bucketB, maxBlocks, ropeHalfDim);
            bucketFeedCache.put(key, created);
            return created;
        }

        private synchronized void fillBatchedRopeCosSin(int[] ropePositions, int count,
                                                        float[] cosOut, float[] sinOut) {
            if (ropeHalfDim <= 0) {
                return;
            }
            int maxPos = 0;
            for (int b = 0; b < count; b++) {
                if (ropePositions[b] > maxPos) {
                    maxPos = ropePositions[b];
                }
            }
            if (maxPos >= cachedRopePositions) {
                int newCap = Math.max(64, Math.max(maxPos + 1, cachedRopePositions * 2));
                float[] nextCos = new float[newCap * ropeHalfDim];
                float[] nextSin = new float[newCap * ropeHalfDim];
                if (cachedRopePositions > 0) {
                    System.arraycopy(cachedRopeCos, 0, nextCos, 0, cachedRopePositions * ropeHalfDim);
                    System.arraycopy(cachedRopeSin, 0, nextSin, 0, cachedRopePositions * ropeHalfDim);
                }
                for (int pos = cachedRopePositions; pos < newCap; pos++) {
                    int base = pos * ropeHalfDim;
                    for (int p = 0; p < ropeHalfDim; p++) {
                        if (p < ropeHalfRot) {
                            double theta = (double) pos * (double) ropeInvFreq[p];
                            nextCos[base + p] = (float) Math.cos(theta);
                            nextSin[base + p] = (float) Math.sin(theta);
                        } else {
                            nextCos[base + p] = 1.0f;
                            nextSin[base + p] = 0.0f;
                        }
                    }
                }
                cachedRopeCos = nextCos;
                cachedRopeSin = nextSin;
                cachedRopePositions = newCap;
            }
            for (int b = 0; b < count; b++) {
                int pos = Math.max(0, ropePositions[b]);
                System.arraycopy(cachedRopeCos, pos * ropeHalfDim, cosOut, b * ropeHalfDim, ropeHalfDim);
                System.arraycopy(cachedRopeSin, pos * ropeHalfDim, sinOut, b * ropeHalfDim, ropeHalfDim);
            }
        }

        public synchronized void clearLoraPackCache() {
            for (CachedLoraBatchPair pair : loraPackCache.values()) {
                if (pair != null) {
                    pair.close();
                }
            }
            loraPackCache.clear();
            loraPackCacheRegistryVersion = -1L;
        }

        public void setCaptureSlotHiddenStates(boolean capture) {
            this.captureSlotHiddenStates = capture;
            if (!capture) {
                clearSlotHiddenStates();
            }
        }

        public INDArray getLatestSlotHiddenState(int slotIdx) {
            return latestSlotHiddenStates.get(slotIdx);
        }

        public void clearSlotHiddenState(int slotIdx) {
            INDArray prev = latestSlotHiddenStates.remove(slotIdx);
            if (prev != null && !prev.wasClosed()) {
                prev.close();
            }
        }

        public void clearSlotHiddenStates() {
            for (INDArray arr : latestSlotHiddenStates.values()) {
                if (arr != null && !arr.wasClosed()) {
                    arr.close();
                }
            }
            latestSlotHiddenStates.clear();
        }

        @Override
        public boolean supportsMixedPrefillDecode() {
            return true;
        }

        @Override
        public INDArray prefillEmbeddingsChunk(int slotIdx, INDArray chunkEmbeds, int startPosition,
                                               PagedKVCache[] layerCaches) {
            if (!prefillGraph.hasVariable("inputs_embeds")) {
                throw new UnsupportedOperationException(
                        "Prefill graph does not declare an 'inputs_embeds' placeholder for VLM prefill");
            }
            int chunkLen = (int) (chunkEmbeds.rank() == 3 ? chunkEmbeds.size(1) : chunkEmbeds.size(0));
            INDArray embeds3d = chunkEmbeds.rank() == 3
                    ? chunkEmbeds
                    : chunkEmbeds.reshape(1, chunkLen, chunkEmbeds.size(chunkEmbeds.rank() - 1));
            return prefillChunkWithPrimaryInput(slotIdx, "inputs_embeds", embeds3d, false, chunkLen, startPosition, layerCaches, false);
        }

        @Override
        public INDArray prefillChunk(int slotIdx, int[] chunkTokenIds, int startPosition, PagedKVCache[] layerCaches) {
            return prefillChunkInternal(slotIdx, chunkTokenIds, startPosition, layerCaches, false);
        }

        /**
         * Single-pass parallel speculative verification: evaluates {@code [anchorToken, draftTokens...]}
         * in ONE forward pass of {@code prefillGraph}, appends all {@code 1 + K} K/V positions, and
         * returns {@code [1 + K, vocabSize]} logits so rejected trailing positions can be rolled back
         * without paying {@code 1 + K} sequential weight reads.
         */
        @Override
        public INDArray verifyDraftTokens(int slotIdx, int anchorToken, int[] draftTokens,
                                          int startPosition, PagedKVCache[] layerCaches) {
            int[] verifySeq = new int[1 + draftTokens.length];
            verifySeq[0] = anchorToken;
            System.arraycopy(draftTokens, 0, verifySeq, 1, draftTokens.length);
            return prefillChunkInternal(slotIdx, verifySeq, startPosition, layerCaches, true);
        }

        private INDArray prefillChunkInternal(int slotIdx, int[] chunkTokenIds, int startPosition,
                                              PagedKVCache[] layerCaches, boolean returnAllPositions) {
            int chunkLen = chunkTokenIds.length;
            long[] tokenLongs = new long[chunkLen];
            for (int i = 0; i < chunkLen; i++) {
                tokenLongs[i] = chunkTokenIds[i];
            }
            INDArray inputIds = Nd4j.createFromArray(tokenLongs).reshape(1, chunkLen);
            return prefillChunkWithPrimaryInput(slotIdx, "input_ids", inputIds, true, chunkLen, startPosition, layerCaches, returnAllPositions);
        }

        private INDArray prefillChunkWithPrimaryInput(int slotIdx, String primaryInputName, INDArray primaryInput,
                                                      boolean ownsPrimaryInput, int chunkLen, int startPosition,
                                                      PagedKVCache[] layerCaches, boolean returnAllPositions) {
            int totalKvLen = startPosition + chunkLen;
            Map<String, INDArray> feeds = new HashMap<>();
            List<INDArray> toClose = new ArrayList<>();
            try {
                feeds.put(primaryInputName, primaryInput);
                if (ownsPrimaryInput) {
                    toClose.add(primaryInput);
                }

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
                    if (returnAllPositions) {
                        INDArray allPos = logits.rank() == 3
                                ? logits.get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all())
                                : logits;
                        long vocab = allPos.size(allPos.rank() - 1);
                        return allPos.dup('c').reshape(chunkLen, vocab);
                    }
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
            return decodeBatchInternal(activeSlots, inputTokenIds, positions, bucketBatchSize, null, layerCaches);
        }

        @Override
        public INDArray decodeBatchWithAdapters(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                                int bucketBatchSize, String[] adapterIds,
                                                PagedKVCache[] layerCaches) {
            return decodeBatchInternal(activeSlots, inputTokenIds, positions, bucketBatchSize, adapterIds, layerCaches);
        }

        private INDArray decodeBatchInternal(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                             int bucketBatchSize, String[] adapterIds,
                                             PagedKVCache[] layerCaches) {
            int activeCount = activeSlots.length;
            int bucketB = Math.max(activeCount, bucketBatchSize);
            int maxBlocks = layerCaches[0].getMaxBlocksPerSeq();

            // Pre-allocate physical blocks for all active slots across all layers.
            for (int layer = 0; layer < numLayers; layer++) {
                for (int i = 0; i < activeCount; i++) {
                    layerCaches[layer].ensureBlocksAllocated(activeSlots[i], positions[i] + 1);
                }
            }

            BucketFeedBuffers fb = acquireBucketFeedBuffers(bucketB, maxBlocks);
            boolean activeQuantized = layerCaches[0].isActiveQuantized();
            PagedKVCache.WorkingPoolView[] workingViews = activeQuantized
                    ? new PagedKVCache.WorkingPoolView[numLayers] : null;
            try {
                if (activeQuantized) {
                    for (int layer = 0; layer < numLayers; layer++) {
                        if (layerHasKvPool[layer]) {
                            workingViews[layer] = layerCaches[layer].materializeActiveWorkingPools(activeSlots);
                        }
                    }
                    int[][] remapped = workingViews[0].getRemappedPageTables();
                    for (int i = 0; i < bucketB; i++) {
                        int rowBase = i * maxBlocks;
                        if (i < activeCount) {
                            fb.tokensFlat[i] = inputTokenIds[i];
                            fb.preLensArr[i] = positions[i];
                            fb.postLensArr[i] = positions[i] + 1;
                            fb.ropePositions[i] = positions[i];
                            System.arraycopy(remapped[i], 0, fb.pageTablesFlat, rowBase, maxBlocks);
                        } else {
                            fb.tokensFlat[i] = 0L;
                            fb.preLensArr[i] = -1;
                            fb.postLensArr[i] = 0;
                            fb.ropePositions[i] = 0;
                            Arrays.fill(fb.pageTablesFlat, rowBase, rowBase + maxBlocks, -1);
                        }
                    }
                } else {
                    layerCaches[0].copyPageTablesInto(activeSlots, fb.pageTablesFlat, maxBlocks);
                    for (int i = 0; i < bucketB; i++) {
                        if (i < activeCount) {
                            fb.tokensFlat[i] = inputTokenIds[i];
                            fb.preLensArr[i] = positions[i];
                            fb.postLensArr[i] = positions[i] + 1;
                            fb.ropePositions[i] = positions[i];
                        } else {
                            // Padding lane: pre_context_lens=-1 and page_tables=-1 make PagedKvAppend a no-op;
                            // context_lens=0 makes PagedAttentionForward zero the lane without reading pools.
                            fb.tokensFlat[i] = 0L;
                            fb.preLensArr[i] = -1;
                            fb.postLensArr[i] = 0;
                            fb.ropePositions[i] = 0;
                            int rowBase = i * maxBlocks;
                            Arrays.fill(fb.pageTablesFlat, rowBase, rowBase + maxBlocks, -1);
                        }
                    }
                }

                fillBatchedRopeCosSin(fb.ropePositions, bucketB, fb.cosFlat, fb.sinFlat);
                fb.syncHostToDevice();

                Map<String, INDArray> feeds = new HashMap<>(8 + numLayers * 2 + activeLoraHooks.size() * 2);
                feeds.put("input_ids", fb.inputIds);
                feeds.put("rope_cos", fb.ropeCos);
                feeds.put("rope_sin", fb.ropeSin);
                feeds.put("page_tables", fb.pageTables);
                feeds.put("pre_context_lens", fb.preLens);
                feeds.put("context_lens", fb.postLens);

                List<String> outs = new ArrayList<>(2 + numLayers * 2);
                outs.add(decodeLogitsName);
                boolean needsFinalHidden = decodeHasModelNorm
                        && (hasActiveLmHeadAdapter(adapterIds) || captureSlotHiddenStates);
                if (needsFinalHidden) {
                    outs.add("model.norm");
                }
                for (int layer = 0; layer < numLayers; layer++) {
                    if (layerHasKvPool[layer]) {
                        if (activeQuantized) {
                            feeds.put("kv_pool_key." + layer, workingViews[layer].getKeyPool());
                            feeds.put("kv_pool_value." + layer, workingViews[layer].getValuePool());
                        } else {
                            feeds.put("kv_pool_key." + layer, layerCaches[layer].getKeyBlockPool());
                            feeds.put("kv_pool_value." + layer, layerCaches[layer].getValueBlockPool());
                        }
                    }
                    if (layerHasKvOutputs[layer]) {
                        outs.add("k_rope_" + layer);
                        outs.add("v_heads_" + layer);
                    }
                }
                if (!activeLoraHooks.isEmpty()) {
                    feedAllInGraphPerLayerLoras(feeds, bucketB, activeCount, adapterIds, adapterRegistry);
                }

                Map<String, INDArray> results = pagedDecodeGraph.output(feeds, outs.toArray(new String[0]));
                try {
                    // Commit new KV entries into each layer's PagedKVCache reusing already-resident
                    // bucket pageTables & preLens (zero dup('c') slicing and zero metadata H2D copies).
                    for (int layer = 0; layer < numLayers; layer++) {
                        INDArray kOut = layerHasKvOutputs[layer] ? results.get("k_rope_" + layer) : null;
                        INDArray vOut = layerHasKvOutputs[layer] ? results.get("v_heads_" + layer) : null;
                        if (kOut != null && vOut != null) {
                            layerCaches[layer].appendBatchWithDeviceMetadata(
                                    activeSlots, kOut, vOut, fb.pageTables, fb.preLens);
                        } else {
                            for (int slot : activeSlots) {
                                layerCaches[layer].advanceSequenceLength(slot, 1);
                            }
                        }
                    }

                    INDArray logits = results.get(decodeLogitsName);
                    INDArray activeLogits = logits.get(NDArrayIndex.interval(0, activeCount), NDArrayIndex.point(0), NDArrayIndex.all())
                            .dup('c');
                    if (activeLogits.rank() == 1) {
                        activeLogits = activeLogits.reshape(1, activeLogits.length());
                    }
                    INDArray finalHidden = needsFinalHidden ? results.get("model.norm") : null;
                    if (captureSlotHiddenStates && finalHidden != null) {
                        for (int i = 0; i < activeCount; i++) {
                            INDArray row = finalHidden.rank() == 3
                                    ? finalHidden.get(NDArrayIndex.point(i), NDArrayIndex.point(0), NDArrayIndex.all()).dup('c')
                                    : finalHidden.getRow(i).dup('c');
                            INDArray prev = latestSlotHiddenStates.put(activeSlots[i], row);
                            if (prev != null && !prev.wasClosed()) {
                                prev.close();
                            }
                        }
                    }
                    if (adapterRegistry != null && adapterIds != null) {
                        MultiLoraSgmv.SgmvStepStats sgmvStats = applyGroupedLoraDeltas(
                                activeLogits, finalHidden, activeCount, adapterIds, adapterRegistry);
                        if (sgmvStats.getSegmentsExecuted() > 0) {
                            sgmvSegmentsExecuted.addAndGet(sgmvStats.getSegmentsExecuted());
                            sgmvZeroPadWorkSaved.addAndGet(sgmvStats.getZeroPadWorkSaved());
                        }
                    }
                    return activeLogits;
                } finally {
                    for (INDArray arr : results.values()) {
                        if (arr != null && !arr.wasClosed()) {
                            arr.close();
                        }
                    }
                }
            } finally {
                if (workingViews != null) {
                    for (PagedKVCache.WorkingPoolView view : workingViews) {
                        if (view != null) {
                            view.close();
                        }
                    }
                }
            }
        }

        private boolean hasActiveLmHeadAdapter(String[] adapterIds) {
            if (adapterRegistry == null || adapterIds == null) {
                return false;
            }
            for (String id : adapterIds) {
                MultiLoraAdapterRegistry.LoraAdapter adapter = adapterRegistry.get(id);
                if (adapter != null && adapter.getLmHeadAdapter() != null) {
                    return true;
                }
            }
            return false;
        }

        private synchronized void feedAllInGraphPerLayerLoras(
                Map<String, INDArray> feeds, int bucketB, int activeCount,
                String[] adapterIds, MultiLoraAdapterRegistry registry) {
            long regVersion = registry == null ? 0L : registry.getVersion();
            if (loraPackCacheRegistryVersion != regVersion) {
                clearLoraPackCache();
                loraPackCacheRegistryVersion = regVersion;
            }
            int effectiveActive = adapterIds == null ? 0 : Math.min(activeCount, adapterIds.length);
            for (LoraHookSpec hook : activeLoraHooks) {
                long inDim = hook.inDim;
                long outDim = hook.outDim;
                DataType factorDtype = hook.factorDtype;
                StringBuilder sig = new StringBuilder(hook.aName.length() + 32);
                sig.append(hook.aName).append('|').append(bucketB).append('|').append(factorDtype.name()).append('|');
                int maxRank = 1;
                if (registry != null && effectiveActive > 0) {
                    for (int i = 0; i < effectiveActive; i++) {
                        String rawId = adapterIds[i];
                        String id = (rawId == null || rawId.isBlank()) ? "" : rawId.trim();
                        MultiLoraAdapterRegistry.LoraAdapter adapter = id.isEmpty() ? null : registry.get(id);
                        MultiLoraAdapterRegistry.LoraMatrixPair pair =
                                adapter == null ? null : adapter.getProjection(hook.targetKey);
                        if (pair != null) {
                            sig.append(i).append('=').append(id).append(';');
                            maxRank = Math.max(maxRank, (int) pair.getRank());
                            if (inDim <= 0L) inDim = pair.getInputDim();
                            if (outDim <= 0L) outDim = pair.getOutputDim();
                        }
                    }
                }
                if (inDim <= 0L || outDim <= 0L) {
                    continue;
                }
                String cacheKey = sig.toString();
                CachedLoraBatchPair cached = loraPackCache.get(cacheKey);
                if (cached != null && !cached.batchA.wasClosed() && !cached.batchB.wasClosed()) {
                    loraPackCacheHits.incrementAndGet();
                    feeds.put(hook.aName, cached.batchA);
                    feeds.put(hook.bName, cached.batchB);
                    continue;
                }
                INDArray batchA = Nd4j.zeros(factorDtype, bucketB, inDim, maxRank);
                INDArray batchB = Nd4j.zeros(factorDtype, bucketB, maxRank, outDim);
                if (registry != null && effectiveActive > 0) {
                    for (int i = 0; i < effectiveActive; i++) {
                        MultiLoraAdapterRegistry.LoraAdapter adapter = registry.get(adapterIds[i]);
                        MultiLoraAdapterRegistry.LoraMatrixPair pair =
                                adapter == null ? null : adapter.getProjection(hook.targetKey);
                        if (pair == null || pair.getInputDim() != inDim || pair.getOutputDim() != outDim) {
                            continue;
                        }
                        long r = pair.getRank();
                        INDArray aSrc = pair.getLoraA(factorDtype);
                        INDArray bSrc = pair.getScaledLoraB(factorDtype);
                        batchA.get(NDArrayIndex.point(i), NDArrayIndex.all(), NDArrayIndex.interval(0, r)).assign(aSrc);
                        batchB.get(NDArrayIndex.point(i), NDArrayIndex.interval(0, r), NDArrayIndex.all()).assign(bSrc);
                    }
                }
                if (loraPackCache.size() >= MAX_LORA_PACK_CACHE_ENTRIES) {
                    String oldestKey = loraPackCache.keySet().iterator().next();
                    CachedLoraBatchPair evicted = loraPackCache.remove(oldestKey);
                    if (evicted != null) {
                        evicted.close();
                    }
                }
                loraPackCache.put(cacheKey, new CachedLoraBatchPair(batchA, batchB));
                feeds.put(hook.aName, batchA);
                feeds.put(hook.bName, batchB);
            }
        }

        private static MultiLoraSgmv.SgmvStepStats applyGroupedLoraDeltas(INDArray activeLogits,
                                                                          INDArray finalHidden,
                                                                          int activeCount,
                                                                          String[] adapterIds,
                                                                          MultiLoraAdapterRegistry registry) {
            MultiLoraSgmv.SgmvStepStats total = MultiLoraSgmv.SgmvStepStats.EMPTY;
            if (finalHidden != null) {
                total = total.plus(MultiLoraSgmv.applyLmHeadInPlace(
                        finalHidden, activeLogits, activeCount, adapterIds, registry));
            }
            total = total.plus(MultiLoraSgmv.applyLogitsInPlace(
                    activeLogits, activeCount, adapterIds, registry));
            return total;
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

    /**
     * Universal {@link BatchStepBackend} for any standard {@link SameDiff} autoregressive decoder
     * (such as HuggingFace {@code AutoModel} or non-LLaMA architectures without a paged decode
     * graph). Maintains per-slot token history and runs batched {@code [B, S]} forward passes on
     * {@code decoder}, unlocking priority scheduling, backpressure, deadlines, cancellation,
     * streaming stop holdback, N-gram speculation, constrained decoding, and SLO telemetry for
     * every model family.
     */
    public static class StandardDecoderStepBackend implements BatchStepBackend {
        private final SameDiff decoder;
        private final String inputIdsName;
        private final String logitsName;
        private final Map<Integer, List<Integer>> slotHistories = new ConcurrentHashMap<>();

        public StandardDecoderStepBackend(SameDiff decoder, String inputIdsName, String logitsName) {
            this.decoder = Objects.requireNonNull(decoder, "decoder");
            this.inputIdsName = (inputIdsName != null && !inputIdsName.isBlank()) ? inputIdsName : "input_ids";
            this.logitsName = (logitsName != null && !logitsName.isBlank()) ? logitsName : "logits";
        }

        @Override
        public INDArray prefillChunk(int slotIdx, int[] chunkTokenIds, int startPosition,
                                     PagedKVCache[] layerCaches) {
            List<Integer> hist = slotHistories.computeIfAbsent(slotIdx, k -> new ArrayList<>());
            if (startPosition == 0) {
                hist.clear();
            } else if (hist.size() > startPosition) {
                hist.subList(startPosition, hist.size()).clear();
            }
            for (int id : chunkTokenIds) {
                hist.add(id);
            }
            long[] full = new long[hist.size()];
            for (int i = 0; i < full.length; i++) {
                full[i] = hist.get(i);
            }
            return evalLastPositionLogits(full);
        }

        @Override
        public INDArray decodeBatch(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                    int bucketBatchSize, PagedKVCache[] layerCaches) {
            INDArray[] rows = new INDArray[activeSlots.length];
            try {
                for (int i = 0; i < activeSlots.length; i++) {
                    int slotIdx = activeSlots[i];
                    List<Integer> hist = slotHistories.computeIfAbsent(slotIdx, k -> new ArrayList<>());
                    if (hist.size() > positions[i]) {
                        hist.subList(positions[i], hist.size()).clear();
                    }
                    hist.add(inputTokenIds[i]);
                    long[] full = new long[hist.size()];
                    for (int j = 0; j < full.length; j++) {
                        full[j] = hist.get(j);
                    }
                    rows[i] = evalLastPositionLogits(full);
                }
                return Nd4j.vstack(rows);
            } finally {
                for (INDArray r : rows) {
                    if (r != null && !r.wasClosed()) {
                        r.close();
                    }
                }
            }
        }

        @Override
        public INDArray verifyDraftTokens(int slotIdx, int anchorToken, int[] draftTokens,
                                          int startPosition, PagedKVCache[] layerCaches) {
            List<Integer> hist = slotHistories.computeIfAbsent(slotIdx, k -> new ArrayList<>());
            if (hist.size() > startPosition) {
                hist.subList(startPosition, hist.size()).clear();
            }
            hist.add(anchorToken);
            for (int d : draftTokens) {
                hist.add(d);
            }
            long[] full = new long[hist.size()];
            for (int i = 0; i < full.length; i++) {
                full[i] = hist.get(i);
            }
            int steps = 1 + draftTokens.length;
            INDArray ids = Nd4j.createFromArray(full).reshape(1, full.length);
            try {
                Map<String, INDArray> ph = new HashMap<>();
                ph.put(inputIdsName, ids);
                Map<String, INDArray> out = decoder.output(ph, logitsName);
                INDArray logits = out.get(logitsName);
                if (logits == null && !out.isEmpty()) {
                    logits = out.values().iterator().next();
                }
                try {
                    long totalPos = logits.rank() == 3 ? logits.size(1) : logits.size(0);
                    long startRow = Math.max(0L, totalPos - steps);
                    long vocab = logits.size(logits.rank() - 1);
                    INDArray slice = logits.rank() == 3
                            ? logits.get(NDArrayIndex.point(0), NDArrayIndex.interval(startRow, totalPos), NDArrayIndex.all())
                            : logits.get(NDArrayIndex.interval(startRow, totalPos), NDArrayIndex.all());
                    return slice.dup('c').reshape(steps, vocab);
                } finally {
                    for (INDArray arr : out.values()) {
                        if (arr != null && !arr.wasClosed()) {
                            arr.close();
                        }
                    }
                }
            } finally {
                ids.close();
            }
        }

        private INDArray evalLastPositionLogits(long[] tokenIds) {
            INDArray ids = Nd4j.createFromArray(tokenIds).reshape(1, tokenIds.length);
            try {
                Map<String, INDArray> ph = new HashMap<>();
                ph.put(inputIdsName, ids);
                Map<String, INDArray> out = decoder.output(ph, logitsName);
                INDArray logits = out.get(logitsName);
                if (logits == null && !out.isEmpty()) {
                    logits = out.values().iterator().next();
                }
                try {
                    if (logits.rank() == 3) {
                        long last = logits.size(1) - 1;
                        return logits.get(NDArrayIndex.point(0), NDArrayIndex.point(last), NDArrayIndex.all()).dup();
                    }
                    if (logits.rank() == 2) {
                        return logits.getRow(logits.size(0) - 1).dup();
                    }
                    return logits.dup();
                } finally {
                    for (INDArray arr : out.values()) {
                        if (arr != null && !arr.wasClosed()) {
                            arr.close();
                        }
                    }
                }
            } finally {
                ids.close();
            }
        }
    }

    /** Bounded ring buffer for O(1) latency recording and P50/P95/P99 SLO queries. */
    public static final class LatencyRing {
        private static final int CAPACITY = 1024;
        private final double[] samples = new double[CAPACITY];
        private int count = 0;
        private int cursor = 0;

        synchronized void record(double ms) {
            if (ms < 0.0 || !Double.isFinite(ms)) {
                return;
            }
            samples[cursor] = ms;
            cursor = (cursor + 1) % CAPACITY;
            if (count < CAPACITY) {
                count++;
            }
        }

        public synchronized int sampleCount() {
            return count;
        }

        public synchronized double percentile(double q) {
            if (count == 0) {
                return 0.0;
            }
            double[] copy = Arrays.copyOf(samples, count);
            Arrays.sort(copy);
            int idx = (int) Math.ceil(q * count) - 1;
            idx = Math.max(0, Math.min(idx, count - 1));
            return copy[idx];
        }
    }

    /** Live telemetry and rolling latency SLOs for continuous batching execution. */
    @Getter
    public static final class EngineStats {
        private long requestsSubmitted;
        private long requestsCompleted;
        private long requestsCancelled;
        private long requestsExpired;
        private long prefillChunksExecuted;
        private long batchedDecodeSteps;
        private long totalDecodeTokens;
        private long prefixBlocksShared;
        private long prefixTokensSkipped;
        private long persistentPrefixHits;
        private long preemptionsExecuted;
        private long kvSwapOuts;
        private long kvSwapIns;
        private long kvBlocksSwappedOut;
        private long kvBlocksSwappedIn;
        private long coBatchedSteps;
        private long coBatchedPrefillTokens;
        private long adapterRoutedTokens;
        private long multimodalRequestsSubmitted;
        private long speculativeTokensProposed;
        private long speculativeTokensAccepted;
        private final LatencyRing ttftMs = new LatencyRing();
        private final LatencyRing itlMs = new LatencyRing();
        private final LatencyRing queueWaitMs = new LatencyRing();

        public double averageDecodeBatchSize() {
            return batchedDecodeSteps > 0 ? (double) totalDecodeTokens / (double) batchedDecodeSteps : 0.0;
        }

        public double speculativeAcceptanceRate() {
            return speculativeTokensProposed > 0
                    ? (double) speculativeTokensAccepted / (double) speculativeTokensProposed
                    : 0.0;
        }

        public double getTtftP50Ms() { return ttftMs.percentile(0.50); }
        public double getTtftP95Ms() { return ttftMs.percentile(0.95); }
        public double getTtftP99Ms() { return ttftMs.percentile(0.99); }
        public double getItlP50Ms() { return itlMs.percentile(0.50); }
        public double getItlP95Ms() { return itlMs.percentile(0.95); }
        public double getItlP99Ms() { return itlMs.percentile(0.99); }
        public double getQueueWaitP50Ms() { return queueWaitMs.percentile(0.50); }
        public double getQueueWaitP95Ms() { return queueWaitMs.percentile(0.95); }
        public double getQueueWaitP99Ms() { return queueWaitMs.percentile(0.99); }
    }

    private static final class RequestMeta {
        final int requestId;
        int[] promptTokenIds;
        final int originalPromptLen;
        final int maxNewTokens;
        final SamplingConfig sampling;
        final Set<Integer> stopTokenIds;
        final Consumer<Integer> tokenCallback;
        final BatchRequestOptions options;
        final StreamingStopFilter stopFilter;
        final List<Integer> fullTokenHistory = new ArrayList<>();
        final CompletableFuture<GenerationResult> future;
        final Random rng;
        final long startTimeMs;
        final long startTimeNanos;
        volatile boolean cancelled;
        int prefillCursor;
        int kvPosition;
        int lastToken;
        int sharedPrefixTokens;
        long firstTokenTimeNanos;
        long lastTokenTimeNanos;
        String decodedPrefixSoFar = "";
        int preemptionCount;
        boolean swappedToHost;
        int swappedKvPosition;
        List<Integer> swappedGeneratedTokens;
        List<Integer> preemptedRecomputeTokens;
        final List<GenerationResult.TokenLogprob> tokenLogprobs = new ArrayList<>();
        final List<Double> logProbs = new ArrayList<>();
        ConstraintMasker constraintMasker;
        INDArray multimodalEmbeddings;
        int multimodalSeqLen;

        RequestMeta(int requestId,
                    int[] promptTokenIds,
                    int maxNewTokens,
                    SamplingConfig sampling,
                    Set<Integer> stopTokenIds,
                    Consumer<Integer> tokenCallback,
                    BatchRequestOptions options) {
            this.requestId = requestId;
            this.promptTokenIds = promptTokenIds.clone();
            this.originalPromptLen = promptTokenIds.length;
            this.maxNewTokens = maxNewTokens;
            this.sampling = sampling != null ? sampling : SamplingConfig.greedy();
            this.stopTokenIds = stopTokenIds != null ? new HashSet<>(stopTokenIds) : Collections.emptySet();
            this.tokenCallback = tokenCallback;
            this.options = options != null ? options : BatchRequestOptions.DEFAULT;
            this.stopFilter = new StreamingStopFilter(this.options.getStopSequences());
            for (int tok : promptTokenIds) {
                this.fullTokenHistory.add(tok);
            }
            this.future = new CompletableFuture<>();
            Long seed = this.sampling.getSeed();
            this.rng = (seed != null && seed >= 0L) ? new Random(seed) : new Random(42L + requestId);
            this.startTimeMs = System.currentTimeMillis();
            this.startTimeNanos = System.nanoTime();
        }
    }

    @Getter private final ContinuousBatchConfig config;
    @Getter private final ContinuousBatchScheduler scheduler;
    private final PagedKVCache[] layerCaches;
    private final KVCacheHostOffloader[] hostOffloaders;
    private final int numKvHeads;
    private final int headDim;
    private final DataType kvDtype;
    private final BatchStepBackend backend;
    private final Tokenizer tokenizer;
    private final GenerationPipeline.ModelMetadata modelMetadata;
    private final Set<Integer> defaultStopTokenIds;
    @Getter private final AutoFitAdmissionPlanner.AdmissionReceipt admissionReceipt;
    @Getter private final EngineStats stats = new EngineStats();
    @Getter private final MultiLoraAdapterRegistry adapterRegistry = new MultiLoraAdapterRegistry();
    private volatile BatchSpeculativeProposer speculativeProposer;
    private final ConstraintVocabCache constraintVocabCache = new ConstraintVocabCache();
    private volatile ConstraintPieceTable constraintPieceTable;
    private final ExecutorService asyncCallbackExecutor;

    private final Map<Integer, RequestMeta> requestMetas = new ConcurrentHashMap<>();
    private final Map<Integer, RequestMeta> slotMetas = new HashMap<>();
    private final Map<Integer, GenerationResult> completedResults = new LinkedHashMap<>();
    private volatile KvChunkDiskStore diskStore;
    private final Map<Integer, CompletableFuture<Integer>> pendingDiskRestores = new ConcurrentHashMap<>();
    private final Map<Integer, KvChunkDiskStore.KnownPrefix> slotKnownDiskPrefixes = new ConcurrentHashMap<>();

    /**
     * Attach an optional L3 {@link KvChunkDiskStore} so returning conversations can restore
     * asynchronously beside active decode windows without pausing running slots (Basalt PR #5410).
     */
    public void setDiskStore(KvChunkDiskStore diskStore) {
        this.diskStore = diskStore;
    }

    /**
     * Submit a non-blocking background disk-tier prefix restore for {@code requestId}.
     * Active decode slots continue stepping while the reader pool loads chunks from disk.
     */
    public CompletableFuture<Integer> submitAsyncDiskRestore(int requestId,
                                                             KvChunkDiskStore.DiskMatch match,
                                                             Map<String, INDArray> targetBuffers,
                                                             List<String> layerNames,
                                                             Map<String, INDArray> recurrentOut) {
        return submitAsyncDiskRestore(requestId, match, targetBuffers, layerNames, recurrentOut, null);
    }

    /**
     * Submit a non-blocking background disk-tier prefix restore for {@code requestId} and record
     * the restored {@link KvChunkDiskStore.KnownPrefix} on completion so subsequent re-parks skip
     * D2H transfer and SHA-256 rehashing for unchanged prefix blocks (Basalt PR #5410 + PR #5183).
     */
    public CompletableFuture<Integer> submitAsyncDiskRestore(int requestId,
                                                             KvChunkDiskStore.DiskMatch match,
                                                             Map<String, INDArray> targetBuffers,
                                                             List<String> layerNames,
                                                             Map<String, INDArray> recurrentOut,
                                                             int[] promptTokenIds) {
        KvChunkDiskStore store = this.diskStore;
        if (store == null || match == null || !match.hasMatch()) {
            return CompletableFuture.completedFuture(0);
        }
        CompletableFuture<Integer> fut = store.loadPrefixChunksAsync(match, targetBuffers, layerNames, recurrentOut);
        pendingDiskRestores.put(requestId, fut);
        fut.whenComplete((tokens, err) -> {
            pendingDiskRestores.remove(requestId, fut);
            if (err == null && tokens != null && tokens > 0 && promptTokenIds != null) {
                KvChunkDiskStore.KnownPrefix kp = match.toKnownPrefix(promptTokenIds);
                if (!kp.isEmpty()) {
                    slotKnownDiskPrefixes.put(requestId, kp);
                }
            }
        });
        return fut;
    }

    /** Return the tracked immutable disk prefix for {@code requestId}, or {@link KvChunkDiskStore.KnownPrefix#EMPTY}. */
    public KvChunkDiskStore.KnownPrefix getKnownDiskPrefix(int requestId) {
        return slotKnownDiskPrefixes.getOrDefault(requestId, KvChunkDiskStore.KnownPrefix.EMPTY);
    }

    /** Narrow or invalidate a slot's tracked disk prefix fail-closed on truncation, slot reuse, or adapter change. */
    public void invalidateKnownDiskPrefix(int requestId) {
        slotKnownDiskPrefixes.remove(requestId);
    }

    /** Narrow a slot's tracked disk prefix to at most {@code survivingTokens} tokens (fail-closed). */
    public void narrowKnownDiskPrefix(int requestId, int survivingTokens) {
        slotKnownDiskPrefixes.computeIfPresent(requestId, (id, existing) -> {
            KvChunkDiskStore.KnownPrefix narrowed = existing.narrowTo(survivingTokens);
            return narrowed.isEmpty() ? null : narrowed;
        });
    }

    /**
     * Re-park a slot's KV prefix to the attached {@link KvChunkDiskStore}, skipping GPU-to-host
     * D2H copies and SHA-256 rehashing for leading blocks already tracked in the slot's
     * {@link KvChunkDiskStore.KnownPrefix} (Basalt PR #5183).
     */
    public void reparkSlotToDisk(int requestId,
                                 int[] tokenIds,
                                 int prefillLen,
                                 Map<String, INDArray> staticKvBuffers,
                                 List<String> layerNames,
                                 Map<String, INDArray> recurrentState) {
        KvChunkDiskStore store = this.diskStore;
        if (store == null) {
            return;
        }
        KvChunkDiskStore.KnownPrefix known = slotKnownDiskPrefixes.get(requestId);
        store.submitPrefixChunks(tokenIds, prefillLen, staticKvBuffers, layerNames, recurrentState, known);
    }

    /** Number of background disk-tier KV restores currently running beside active decode slots. */
    public int getPendingDiskRestoreCount() {
        return pendingDiskRestores.size();
    }

    /** Host RAM bytes currently reserved by in-flight background disk restores. */
    public long getDiskRestoreAdmittedBytes() {
        KvChunkDiskStore store = this.diskStore;
        return store != null ? store.getAdmitReservedBytes() : 0L;
    }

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
        this.modelMetadata = modelMetadata;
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
        boolean backendManagesKv = backend.managesOwnKvState();
        long prefillActBytes = GenerationRuntimeBudget.estimatePrefillActivationBytes(
                modelMetadata, config.getPrefillChunkSize(), config.getMaxContextLength());
        long perSlotManagedBytes = backendManagesKv
                ? backend.estimateStateMemoryBytesPerSlot(config.getMaxContextLength())
                : 0L;
        this.admissionReceipt = GenerationRuntimeBudget.evaluateAdmission(
                modelMetadata,
                backendManagesKv ? KvCacheStrategy.STATIC : KvCacheStrategy.PAGED,
                0,
                3,
                availableMem,
                false,
                config.getMaxContextLength(),
                0L,
                config.getMaxStreams(),
                prefillActBytes);
        if (config.isFailClosedMemoryAdmission()) {
            if (backendManagesKv && perSlotManagedBytes > 0L && availableMem > 0L) {
                long requiredHybridBytes = perSlotManagedBytes * (long) config.getMaxStreams() + prefillActBytes;
                if (requiredHybridBytes > availableMem) {
                    throw new IllegalStateException("ContinuousBatchEngine fail-closed hybrid memory admission refused: "
                            + "required=" + requiredHybridBytes + " bytes (maxStreams=" + config.getMaxStreams()
                            + ", perSlot=" + perSlotManagedBytes + ", prefillAct=" + prefillActBytes
                            + ") > available=" + availableMem + " bytes");
                }
            } else if (!admissionReceipt.isAdmitted()) {
                throw new IllegalStateException("ContinuousBatchEngine fail-closed memory admission refused: "
                        + admissionReceipt.getRefusalReason());
            }
        }

        DataType resolvedKvDtype = kvDtype == null ? DataType.FLOAT : kvDtype;
        this.numKvHeads = numKvHeads;
        this.headDim = headDim;
        this.kvDtype = resolvedKvDtype;
        this.layerCaches = backendManagesKv ? new PagedKVCache[0] : new PagedKVCache[numLayers];
        this.hostOffloaders = backendManagesKv ? new KVCacheHostOffloader[0] : new KVCacheHostOffloader[numLayers];
        ExecutorService createdAsyncExecutor = null;
        ContinuousBatchScheduler createdScheduler = null;
        try {
            if (!backendManagesKv) {
                for (int layer = 0; layer < numLayers; layer++) {
                    this.layerCaches[layer] = new PagedKVCache(
                            config.getMaxStreams(),
                            config.getMaxContextLength(),
                            numKvHeads,
                            headDim,
                            config.getBlockSize(),
                            resolvedKvDtype,
                            config.getPoolHeadroomFactor(),
                            config.getActiveKvQuantFormat());
                    this.layerCaches[layer].setPersistentPrefixCacheEnabled(config.isEnablePersistentPrefixCache());
                    if (config.getKvCacheQuantFormat() != null) {
                        this.layerCaches[layer].setColdBlockQuantFormat(config.getKvCacheQuantFormat());
                    }
                }
            }
            if (config.isEnableNgramSpeculation()) {
                this.speculativeProposer = new NgramBatchProposer(
                        Math.max(1, config.getSpeculativeNgramSize()));
            }
            if (this.backend instanceof PagedSameDiffStepBackend) {
                ((PagedSameDiffStepBackend) this.backend).setAdapterRegistry(this.adapterRegistry);
            }
            createdAsyncExecutor = config.isEnableAsyncDetokenization()
                    ? Executors.newSingleThreadExecutor(r -> {
                        Thread t = new Thread(r, "continuous-batch-detok");
                        t.setDaemon(true);
                        return t;
                    })
                    : null;
            createdScheduler = new ContinuousBatchScheduler(config.getMaxStreams(), config.getMaxQueueDepth());
            // Layer 0 cache is attached to scheduler for reference; finishAndCleanup frees all layers cleanly.
            if (this.layerCaches.length > 0) {
                createdScheduler.setKvCache(this.layerCaches[0]);
            }
        } catch (Throwable t) {
            // Release all already-allocated layer KV pools before propagating OOM/init failure;
            // under org.nd4j.noarraygc=true, unclosed pools stay pinned on GPU indefinitely.
            if (createdAsyncExecutor != null) {
                createdAsyncExecutor.shutdownNow();
            }
            if (this.speculativeProposer != null) {
                try {
                    this.speculativeProposer.close();
                } catch (Exception ignored) {
                }
                this.speculativeProposer = null;
            }
            for (int layer = 0; layer < this.layerCaches.length; layer++) {
                if (this.layerCaches[layer] != null) {
                    try {
                        this.layerCaches[layer].close();
                    } catch (Exception ignored) {
                    }
                    this.layerCaches[layer] = null;
                }
                if (this.hostOffloaders[layer] != null) {
                    try {
                        this.hostOffloaders[layer].close();
                    } catch (Exception ignored) {
                    }
                    this.hostOffloaders[layer] = null;
                }
            }
            throw t;
        }
        this.asyncCallbackExecutor = createdAsyncExecutor;
        this.scheduler = createdScheduler;
    }

    /** Submit a text prompt request to the continuous batching queue. */
    public CompletableFuture<GenerationResult> submit(String prompt,
                                                      int maxNewTokens,
                                                      SamplingConfig sampling,
                                                      Consumer<Integer> tokenCallback) {
        return submit(prompt, maxNewTokens, sampling, tokenCallback, BatchRequestOptions.DEFAULT);
    }

    /** Submit a text prompt request with priority, deadline, adapterId, stops, and grammar constraint. */
    public CompletableFuture<GenerationResult> submit(String prompt,
                                                      int maxNewTokens,
                                                      SamplingConfig sampling,
                                                      Consumer<Integer> tokenCallback,
                                                      BatchRequestOptions options) {
        if (tokenizer == null) {
            throw new IllegalStateException("Tokenizer is required to submit text prompts; use submitTokenIds()");
        }
        Boolean metaAddBos = modelMetadata != null ? modelMetadata.getAddBosToken() : null;
        int metaBosId = modelMetadata != null ? modelMetadata.getBosTokenId() : -1;
        boolean addBos = tokenizer.resolveAddBos(metaAddBos);
        int bosId = tokenizer.getBosTokenId() >= 0 ? tokenizer.getBosTokenId() : metaBosId;
        int[] promptIds = tokenizer.ensureLeadingBos(
                tokenizer.encode(prompt, true), bosId, addBos).getIds();
        return submitTokenIds(promptIds, maxNewTokens, sampling, tokenCallback, options);
    }

    /** Submit pre-tokenized prompt IDs to the continuous batching queue. */
    public CompletableFuture<GenerationResult> submitTokenIds(int[] promptTokenIds,
                                                              int maxNewTokens,
                                                              SamplingConfig sampling,
                                                              Consumer<Integer> tokenCallback) {
        return submitTokenIds(promptTokenIds, maxNewTokens, sampling, tokenCallback, BatchRequestOptions.DEFAULT);
    }

    /** Submit pre-tokenized prompt IDs with full real-time serving options. */
    public CompletableFuture<GenerationResult> submitTokenIds(int[] promptTokenIds,
                                                              int maxNewTokens,
                                                              SamplingConfig sampling,
                                                              Consumer<Integer> tokenCallback,
                                                              BatchRequestOptions options) {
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

        BatchRequestOptions resolvedOpts = options != null ? options : BatchRequestOptions.DEFAULT;
        int requestId = scheduler.submit(
                promptTokenIds, maxNewTokens,
                resolvedOpts.getPriority(), resolvedOpts.getDeadlineEpochMs(), resolvedOpts.getAdapterId());
        Set<Integer> stops = resolveRequestStopTokenIds(sampling, resolvedOpts);
        RequestMeta meta = new RequestMeta(
                requestId, promptTokenIds, maxNewTokens, sampling, stops, tokenCallback, resolvedOpts);
        requestMetas.put(requestId, meta);
        stats.requestsSubmitted++;
        return meta.future;
    }

    /**
     * Submit a multimodal (VLM) request whose vision+text embeddings {@code [1, seqLen, hiddenSize]}
     * have already been computed by a vision encoder + projector. Embeddings are chunk-prefilled into
     * the shared {@link PagedKVCache} and then co-batched in {@code DECODE} alongside text streams.
     */
    public CompletableFuture<GenerationResult> submitMultimodalEmbeddings(INDArray inputsEmbeds,
                                                                          int maxNewTokens,
                                                                          SamplingConfig sampling,
                                                                          Consumer<Integer> tokenCallback,
                                                                          BatchRequestOptions options) {
        Objects.requireNonNull(inputsEmbeds, "inputsEmbeds");
        int seqLen = (int) (inputsEmbeds.rank() == 3 ? inputsEmbeds.size(1) : inputsEmbeds.size(0));
        if (seqLen <= 0) {
            throw new IllegalArgumentException("inputsEmbeds sequence length must be positive");
        }
        if (maxNewTokens <= 0) {
            throw new IllegalArgumentException("maxNewTokens must be positive");
        }
        if (seqLen + maxNewTokens > config.getMaxContextLength()) {
            throw new IllegalArgumentException("Multimodal sequence length + maxNewTokens ("
                    + (seqLen + maxNewTokens) + ") exceeds maxContextLength (" + config.getMaxContextLength() + ")");
        }
        BatchRequestOptions resolvedOpts = options != null ? options : BatchRequestOptions.DEFAULT;
        int[] placeholderIds = new int[seqLen];
        int requestId = scheduler.submit(placeholderIds, maxNewTokens,
                resolvedOpts.getPriority(), resolvedOpts.getDeadlineEpochMs(), resolvedOpts.getAdapterId());
        Set<Integer> stops = resolveRequestStopTokenIds(sampling, resolvedOpts);
        RequestMeta meta = new RequestMeta(
                requestId, placeholderIds, maxNewTokens, sampling, stops, tokenCallback, resolvedOpts);
        meta.multimodalEmbeddings = inputsEmbeds.dup('c');
        meta.multimodalSeqLen = seqLen;
        requestMetas.put(requestId, meta);
        stats.requestsSubmitted++;
        stats.multimodalRequestsSubmitted++;
        return meta.future;
    }

    /** Number of prefix blocks retained in the quantized cold tier (INT8/FP8/INT4, layer 0). */
    public int getQuantizedPrefixBlockCount() {
        return layerCaches.length > 0 ? layerCaches[0].getNumQuantizedColdPrefixBlocks() : 0;
    }

    /** Total quantized prefix block compressions across layer 0. */
    public long getQuantizedBlockCompressions() {
        return layerCaches.length > 0 ? layerCaches[0].getQuantizedBlockCompressions() : 0L;
    }

    /** Total quantized prefix block decompressions across layer 0. */
    public long getQuantizedBlockDecompressions() {
        return layerCaches.length > 0 ? layerCaches[0].getQuantizedBlockDecompressions() : 0L;
    }

    /** Live active KV block pool utilization in {@code [0.0, 1.0]}. */
    public double getKvPoolUtilization() {
        return layerCaches.length > 0 ? layerCaches[0].getUtilization() : 0.0;
    }

    /** Number of prefix blocks indexed in the persistent LRU prefix cache (layer 0). */
    public int getResidentPrefixBlockCount() {
        return layerCaches.length > 0 ? layerCaches[0].getNumResidentPrefixBlocks() : 0;
    }

    /** Number of idle (refCount == 0) cached prefix blocks waiting for zero-copy reuse or LRU eviction. */
    public int getEvictablePrefixBlockCount() {
        return layerCaches.length > 0 ? layerCaches[0].getNumEvictablePrefixBlocks() : 0;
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
     * Resolve all model-owned and request-owned terminal stop token IDs for a submitted request:
     * engine defaults, model metadata stop IDs, tokenizer generation stop IDs (including
     * {@code generation_config.json} / {@code config.json} EOS arrays and {@code eot_token}),
     * explicit sampling EOS, and per-request stop token IDs (e.g. chat-template turn stop tokens).
     */
    private Set<Integer> resolveRequestStopTokenIds(SamplingConfig sampling, BatchRequestOptions options) {
        Set<Integer> stops = new HashSet<>(defaultStopTokenIds);
        if (modelMetadata != null && modelMetadata.getStopTokenIds() != null) {
            stops.addAll(modelMetadata.getStopTokenIds());
        }
        if (tokenizer != null) {
            if (tokenizer.getEosTokenId() >= 0) {
                stops.add(tokenizer.getEosTokenId());
            }
            Set<Integer> generationStops = tokenizer.getGenerationStopTokenIds();
            if (generationStops != null) {
                stops.addAll(generationStops);
            }
        }
        if (sampling != null && sampling.getEosTokenId() >= 0) {
            stops.add(sampling.getEosTokenId());
        }
        if (options != null && options.getStopTokenIds() != null) {
            stops.addAll(options.getStopTokenIds());
        }
        return stops;
    }

    /**
     * Abort every active and waiting request after a tick failure, releasing scheduler slots
     * and failing all pending futures so {@code scheduler.hasWork()} immediately returns {@code false}.
     */
    public void abortAllPendingAndActive(Throwable failure) {
        Throwable cause = failure != null
                ? failure
                : new IllegalStateException("ContinuousBatchEngine aborted active batch");
        List<Integer> releasedSlots = scheduler.clearAll();
        for (int slotIdx : releasedSlots) {
            try {
                for (PagedKVCache cache : layerCaches) {
                    if (cache != null) {
                        cache.freeSequence(slotIdx);
                    }
                }
            } catch (Throwable ignored) {
                // Best-effort KV release when device context may already be faulted.
            }
            try {
                backend.onSlotReleased(slotIdx);
            } catch (Throwable ignored) {
                // Best-effort backend slot cleanup.
            }
        }
        slotMetas.clear();
        for (RequestMeta meta : requestMetas.values()) {
            try {
                discardHostSwappedBlocks(meta);
            } catch (Throwable ignored) {
                // Best-effort swap block cleanup.
            }
            if (!meta.future.isDone()) {
                meta.future.completeExceptionally(cause);
            }
        }
        requestMetas.clear();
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
        long nowEpochMs = System.currentTimeMillis();

        // 0. Evict any waiting requests whose wall-clock deadline has expired.
        for (ContinuousBatchScheduler.Request expired : scheduler.evictExpiredWaitingRequests(nowEpochMs)) {
            RequestMeta meta = requestMetas.remove(expired.getRequestId());
            if (meta != null) {
                discardHostSwappedBlocks(meta);
            }
            if (meta != null && !meta.future.isDone()) {
                stats.requestsExpired++;
                GenerationResult result = GenerationResult.builder()
                        .text("")
                        .tokenIds(new int[0])
                        .promptTokenCount(meta.originalPromptLen)
                        .generatedTokenCount(0)
                        .totalTokenCount(meta.originalPromptLen)
                        .finishReason(GenerationResult.FinishReason.CANCELLED)
                        .generationTimeMs(Math.max(1L, nowEpochMs - meta.startTimeMs))
                        .build();
                completedResults.put(meta.requestId, result);
                meta.future.complete(result);
            }
        }

        // 1. Admit newly scheduled requests into free slots + restore host-swapped KV or share prefix blocks.
        List<ContinuousBatchScheduler.SlotAssignment> newlyAssigned = scheduler.scheduleNewRequests();
        for (ContinuousBatchScheduler.SlotAssignment assignment : newlyAssigned) {
            int slotIdx = assignment.getSlotIndex();
            RequestMeta meta = requestMetas.get(assignment.getRequest().getRequestId());
            if (meta == null || meta.cancelled || assignment.getRequest().isExpired(nowEpochMs)) {
                if (meta != null) {
                    discardHostSwappedBlocks(meta);
                }
                if (meta != null && assignment.getRequest().isExpired(nowEpochMs)) {
                    stats.requestsExpired++;
                }
                finishAndCleanup(slotIdx, meta, GenerationResult.FinishReason.CANCELLED);
                continue;
            }
            stats.queueWaitMs.record(assignment.getRequest().getWaitTimeMs());
            slotMetas.put(slotIdx, meta);
            if (meta.swappedToHost) {
                if (trySwapInPreemptedSlot(slotIdx, assignment, meta)) {
                    continue;
                }
            } else if (meta.preemptedRecomputeTokens != null) {
                for (int tok : meta.preemptedRecomputeTokens) {
                    assignment.addToken(tok);
                }
                meta.preemptedRecomputeTokens = null;
            }
            if (config.isEnablePrefixSharing()) {
                boolean persistentHit = tryAttachPersistentPrefix(slotIdx, meta);
                if (!persistentHit) {
                    trySharePrefixFromActiveDonor(slotIdx, meta);
                }
            }
        }

        // 2. Reclaim any active slots that were cancelled or expired between ticks.
        for (int s = 0; s < config.getMaxStreams(); s++) {
            RequestMeta meta = slotMetas.get(s);
            if (meta != null && (meta.cancelled || isExpired(meta, nowEpochMs))) {
                if (!meta.cancelled && isExpired(meta, nowEpochMs)) {
                    stats.requestsExpired++;
                }
                finishAndCleanup(s, meta, GenerationResult.FinishReason.CANCELLED);
            }
        }

        int tokensProduced = 0;

        // 3. Interleaved chunked prefill (bounded chunks per tick so active decoders never stall).
        // When co-batched prefill+decode is enabled and active decoders exist, leave the final prompt
        // token for co-batching into ONE unified mixedStep forward pass with the decode lanes!
        boolean canCoBatch = config.isEnableCoBatchedPrefillDecode() && backend.supportsMixedPrefillDecode();
        boolean hasExistingDecoders = !scheduler.getDecodeSlots().isEmpty();
        List<ContinuousBatchScheduler.SlotAssignment> prefillSlots = scheduler.getPrefillSlots();
        List<ContinuousBatchScheduler.SlotAssignment> coBatchedPrefillSlots = new ArrayList<>();
        int prefillBudget = Math.max(1, config.getMaxPrefillChunksPerTick());
        if (backend.prefersBatchedPrefillDrain() && prefillSlots.size() > prefillBudget) {
            prefillBudget = prefillSlots.size();
        }
        int prefillRan = 0;
        for (ContinuousBatchScheduler.SlotAssignment assignment : prefillSlots) {
            int slotIdx = assignment.getSlotIndex();
            RequestMeta meta = slotMetas.get(slotIdx);
            if (meta == null || meta.cancelled || isExpired(meta, nowEpochMs)) {
                finishAndCleanup(slotIdx, meta, GenerationResult.FinishReason.CANCELLED);
                continue;
            }
            int remainingPrompt = meta.promptTokenIds.length - meta.prefillCursor;
            boolean isMultimodal = meta.multimodalEmbeddings != null;
            if (!isMultimodal && canCoBatch && hasExistingDecoders && remainingPrompt == 1) {
                coBatchedPrefillSlots.add(assignment);
                continue;
            }
            if (prefillRan >= prefillBudget) {
                continue;
            }
            int take;
            if (!isMultimodal && canCoBatch && hasExistingDecoders && remainingPrompt > 1) {
                take = Math.min(config.getPrefillChunkSize(), remainingPrompt - 1);
            } else {
                take = Math.min(config.getPrefillChunkSize(), remainingPrompt);
            }
            int neededBlocks = Math.max(1, (take + config.getBlockSize() - 1) / config.getBlockSize());
            if (!ensureKvHeadroomOrPreempt(slotIdx, neededBlocks)) {
                continue;
            }
            INDArray logits;
            if (isMultimodal) {
                INDArray chunkEmbeds = meta.multimodalEmbeddings.rank() == 3
                        ? meta.multimodalEmbeddings.get(NDArrayIndex.point(0),
                                NDArrayIndex.interval(meta.prefillCursor, meta.prefillCursor + take),
                                NDArrayIndex.all()).dup('c').reshape(1, take, meta.multimodalEmbeddings.size(2))
                        : meta.multimodalEmbeddings.get(
                                NDArrayIndex.interval(meta.prefillCursor, meta.prefillCursor + take),
                                NDArrayIndex.all()).dup('c').reshape(1, take, meta.multimodalEmbeddings.size(1));
                try {
                    logits = backend.prefillEmbeddingsChunk(slotIdx, chunkEmbeds, meta.prefillCursor, layerCaches);
                } finally {
                    if (!chunkEmbeds.wasClosed()) {
                        chunkEmbeds.close();
                    }
                }
            } else {
                int[] chunk = Arrays.copyOfRange(meta.promptTokenIds, meta.prefillCursor, meta.prefillCursor + take);
                logits = backend.prefillChunk(slotIdx, chunk, meta.prefillCursor, layerCaches);
            }
            stats.prefillChunksExecuted++;
            prefillRan++;
            meta.prefillCursor += take;
            meta.kvPosition += take;

            try {
                if (meta.prefillCursor >= meta.promptTokenIds.length) {
                    if (!isMultimodal && config.isEnablePrefixSharing() && config.isEnablePersistentPrefixCache()) {
                        for (PagedKVCache cache : layerCaches) {
                            cache.registerPrefixBlocks(slotIdx, meta.promptTokenIds);
                        }
                    }
                    if (isMultimodal && meta.multimodalEmbeddings != null && !meta.multimodalEmbeddings.wasClosed()) {
                        meta.multimodalEmbeddings.close();
                        meta.multimodalEmbeddings = null;
                    }
                    int firstTok = sampleTokenForStream(logits, meta);
                    recordEmittedToken(slotIdx, assignment, meta, firstTok);
                    tokensProduced++;
                    if (checkAndFinishIfTerminal(slotIdx, assignment, meta, firstTok)) {
                        continue;
                    }
                    scheduler.transitionToDecode(slotIdx);
                } else if (!isMultimodal && canCoBatch && hasExistingDecoders
                        && (meta.promptTokenIds.length - meta.prefillCursor) == 1) {
                    coBatchedPrefillSlots.add(assignment);
                }
            } finally {
                if (logits != null && !logits.wasClosed()) {
                    logits.close();
                }
            }
        }

        // 4. Optional speculative drafting (N-gram, Draft Model, or NextN/MTP head) verified in ONE target pass.
        Set<Integer> speculativelyAdvancedSlots = Collections.emptySet();
        if (speculativeProposer != null) {
            speculativelyAdvancedSlots = runSpeculationPass(speculativeProposer);
            tokensProduced += speculativelyAdvancedSlots.size();
        }

        // 5. Batched multi-stream decode (+ optional co-batched single-token prefill lanes) in ONE forward pass.
        List<ContinuousBatchScheduler.SlotAssignment> allDecodeSlots = scheduler.getDecodeSlots();
        List<ContinuousBatchScheduler.SlotAssignment> decodeSlots = new ArrayList<>(allDecodeSlots.size());
        for (ContinuousBatchScheduler.SlotAssignment a : allDecodeSlots) {
            if (!speculativelyAdvancedSlots.contains(a.getSlotIndex())) {
                decodeSlots.add(a);
            }
        }
        int totalStepLanes = decodeSlots.size() + coBatchedPrefillSlots.size();
        if (totalStepLanes > 0) {
            // Ensure KV headroom for this batched step, preempting lowest-priority slot if needed.
            if (layerCaches.length > 0 && config.isEnableKvPreemption() && layerCaches[0].getNumFreeBlocks() < totalStepLanes) {
                preemptForKvHeadroom(totalStepLanes, -1);
                decodeSlots.removeIf(a -> scheduler.getSlotState(a.getSlotIndex())
                        != ContinuousBatchScheduler.SlotState.DECODE);
                coBatchedPrefillSlots.removeIf(a -> scheduler.getSlotState(a.getSlotIndex())
                        != ContinuousBatchScheduler.SlotState.PREFILL);
            }
        }
        int decodeCount = decodeSlots.size();
        int coPrefillCount = coBatchedPrefillSlots.size();
        int n = decodeCount + coPrefillCount;
        if (n > 0) {
            int[] activeSlots = new int[n];
            int[] inputTokenIds = new int[n];
            int[] positions = new int[n];
            String[] adapterIds = new String[n];
            boolean anyAdapter = false;
            for (int i = 0; i < decodeCount; i++) {
                ContinuousBatchScheduler.SlotAssignment a = decodeSlots.get(i);
                int slotIdx = a.getSlotIndex();
                RequestMeta meta = slotMetas.get(slotIdx);
                activeSlots[i] = slotIdx;
                inputTokenIds[i] = meta.lastToken;
                positions[i] = meta.kvPosition;
                adapterIds[i] = meta.options.getAdapterId();
                if (adapterIds[i] != null && !adapterIds[i].isBlank()) {
                    anyAdapter = true;
                    stats.adapterRoutedTokens++;
                }
            }
            for (int j = 0; j < coPrefillCount; j++) {
                int idx = decodeCount + j;
                ContinuousBatchScheduler.SlotAssignment a = coBatchedPrefillSlots.get(j);
                int slotIdx = a.getSlotIndex();
                RequestMeta meta = slotMetas.get(slotIdx);
                activeSlots[idx] = slotIdx;
                inputTokenIds[idx] = meta.promptTokenIds[meta.prefillCursor];
                positions[idx] = meta.kvPosition;
                adapterIds[idx] = meta.options.getAdapterId();
                if (adapterIds[idx] != null && !adapterIds[idx].isBlank()) {
                    anyAdapter = true;
                    stats.adapterRoutedTokens++;
                }
            }

            int bucketB = config.selectBucket(n);
            INDArray batchLogits;
            if (coPrefillCount > 0) {
                batchLogits = backend.mixedStep(activeSlots, inputTokenIds, positions, bucketB, adapterIds, layerCaches);
                stats.coBatchedSteps++;
                stats.coBatchedPrefillTokens += coPrefillCount;
            } else if (anyAdapter) {
                batchLogits = backend.decodeBatchWithAdapters(activeSlots, inputTokenIds, positions, bucketB, adapterIds, layerCaches);
            } else {
                batchLogits = backend.decodeBatch(activeSlots, inputTokenIds, positions, bucketB, layerCaches);
            }
            // Also apply logit-space adapters for non-PagedSameDiffStepBackend custom backends.
            if (anyAdapter && !(backend instanceof PagedSameDiffStepBackend) && adapterRegistry.size() > 0) {
                PagedSameDiffStepBackend.applyGroupedLoraDeltas(batchLogits, null, n, adapterIds, adapterRegistry);
            }
            stats.batchedDecodeSteps++;
            stats.totalDecodeTokens += n;

            try {
                // Fast batched GPU argMax when every stream in the co-batched step uses plain
                // greedy sampling (1 GPU reduction + 1 tiny D2H transfer of N ints instead of N launches).
                int[] batchedGreedyTokens = null;
                if (n > 1 && batchLogits.rank() == 2 && canUseBatchedGreedySampling(activeSlots, n)) {
                    try (INDArray argMax = Nd4j.argMax(batchLogits, 1)) {
                        batchedGreedyTokens = new int[n];
                        for (int i = 0; i < n; i++) {
                            batchedGreedyTokens[i] = argMax.getInt(i);
                        }
                    }
                }
                for (int i = 0; i < decodeCount; i++) {
                    ContinuousBatchScheduler.SlotAssignment a = decodeSlots.get(i);
                    int slotIdx = activeSlots[i];
                    RequestMeta meta = slotMetas.get(slotIdx);
                    int nextTok;
                    if (batchedGreedyTokens != null) {
                        nextTok = batchedGreedyTokens[i];
                    } else {
                        INDArray rowLogits = batchLogits.rank() == 2 ? batchLogits.getRow(i) : batchLogits;
                        nextTok = sampleTokenForStream(rowLogits, meta);
                    }
                    meta.kvPosition++;
                    recordEmittedToken(slotIdx, a, meta, nextTok);
                    tokensProduced++;
                    checkAndFinishIfTerminal(slotIdx, a, meta, nextTok);
                }
                for (int j = 0; j < coPrefillCount; j++) {
                    int idx = decodeCount + j;
                    ContinuousBatchScheduler.SlotAssignment a = coBatchedPrefillSlots.get(j);
                    int slotIdx = activeSlots[idx];
                    RequestMeta meta = slotMetas.get(slotIdx);
                    meta.prefillCursor++;
                    meta.kvPosition++;
                    if (config.isEnablePrefixSharing() && config.isEnablePersistentPrefixCache()) {
                        for (PagedKVCache cache : layerCaches) {
                            cache.registerPrefixBlocks(slotIdx, meta.promptTokenIds);
                        }
                    }
                    int firstTok;
                    if (batchedGreedyTokens != null) {
                        firstTok = batchedGreedyTokens[idx];
                    } else {
                        INDArray rowLogits = batchLogits.rank() == 2 ? batchLogits.getRow(idx) : batchLogits;
                        firstTok = sampleTokenForStream(rowLogits, meta);
                    }
                    recordEmittedToken(slotIdx, a, meta, firstTok);
                    tokensProduced++;
                    if (!checkAndFinishIfTerminal(slotIdx, a, meta, firstTok)) {
                        scheduler.transitionToDecode(slotIdx);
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

    private boolean isExpired(RequestMeta meta, long nowEpochMs) {
        long deadline = meta.options.getDeadlineEpochMs();
        return deadline > 0L && nowEpochMs >= deadline;
    }

    private boolean tryAttachPersistentPrefix(int targetSlot, RequestMeta targetMeta) {
        if (layerCaches.length == 0 || !config.isEnablePersistentPrefixCache()
                || targetMeta.promptTokenIds.length <= config.getBlockSize()) {
            return false;
        }
        int matchedBlocks = layerCaches[0].attachCachedPrefix(targetSlot, targetMeta.promptTokenIds);
        if (matchedBlocks <= 0) {
            return false;
        }
        for (int layer = 1; layer < layerCaches.length; layer++) {
            int layerMatched = layerCaches[layer].attachCachedPrefix(targetSlot, targetMeta.promptTokenIds);
            if (layerMatched != matchedBlocks) {
                for (int undo = 0; undo <= layer; undo++) {
                    layerCaches[undo].freeSequence(targetSlot);
                }
                return false;
            }
        }
        int sharedTokens = matchedBlocks * config.getBlockSize();
        targetMeta.prefillCursor = sharedTokens;
        targetMeta.kvPosition = sharedTokens;
        targetMeta.sharedPrefixTokens = sharedTokens;
        stats.prefixBlocksShared += matchedBlocks;
        stats.prefixTokensSkipped += sharedTokens;
        stats.persistentPrefixHits++;
        log.debug("Persistent LRU prefix hit: attached {} blocks ({} tokens) to slot {}",
                matchedBlocks, sharedTokens, targetSlot);
        return true;
    }

    private boolean ensureKvHeadroomOrPreempt(int protectedSlot, int neededBlocks) {
        if (layerCaches.length == 0 || !config.isEnableKvPreemption() || layerCaches[0].getNumFreeBlocks() >= neededBlocks) {
            return true;
        }
        preemptForKvHeadroom(neededBlocks, protectedSlot);
        return layerCaches[0].getNumFreeBlocks() >= neededBlocks;
    }

    private static String swapKeyFor(int requestId) {
        return "req-" + requestId;
    }

    private KVCacheHostOffloader getOrCreateOffloader(int layer) {
        if (hostOffloaders[layer] == null) {
            int cap = config.getMaxHostSwapBlocksPerLayer() > 0
                    ? config.getMaxHostSwapBlocksPerLayer()
                    : KVCacheHostOffloader.DEFAULT_MAX_HOST_BLOCKS;
            hostOffloaders[layer] = new KVCacheHostOffloader(
                    config.getBlockSize(), numKvHeads, headDim, kvDtype, cap, 0);
        }
        return hostOffloaders[layer];
    }

    private void discardHostSwappedBlocks(RequestMeta meta) {
        if (meta == null || !meta.swappedToHost) {
            return;
        }
        String key = swapKeyFor(meta.requestId);
        for (int layer = 0; layer < layerCaches.length; layer++) {
            if (layerCaches[layer].isSwappedOut(key)) {
                layerCaches[layer].discardSwappedSequence(key, hostOffloaders[layer]);
            }
        }
        meta.swappedToHost = false;
        meta.swappedKvPosition = 0;
        meta.swappedGeneratedTokens = null;
    }

    private boolean trySwapInPreemptedSlot(int slotIdx,
                                           ContinuousBatchScheduler.SlotAssignment assignment,
                                           RequestMeta meta) {
        if (layerCaches.length == 0) {
            fallbackFromHostSwapToRecompute(assignment, meta);
            return false;
        }
        String key = swapKeyFor(meta.requestId);
        int neededBlocks = layerCaches[0].getSwappedBlockCount(key);
        if (neededBlocks <= 0 || layerCaches[0].getNumFreeBlocks() < neededBlocks) {
            fallbackFromHostSwapToRecompute(assignment, meta);
            return false;
        }
        int restoredPerLayer = 0;
        try {
            for (int layer = 0; layer < layerCaches.length; layer++) {
                KVCacheHostOffloader offloader = hostOffloaders[layer];
                if (offloader == null || !layerCaches[layer].isSwappedOut(key)) {
                    throw new IllegalStateException("Missing host-swapped blocks on layer " + layer);
                }
                restoredPerLayer = layerCaches[layer].swapInSequence(key, slotIdx, offloader);
            }
        } catch (RuntimeException ex) {
            log.warn("KV host swap-in failed for request {} ({}); falling back to recompute",
                    meta.requestId, ex.getMessage());
            for (PagedKVCache cache : layerCaches) {
                cache.freeSequence(slotIdx);
            }
            fallbackFromHostSwapToRecompute(assignment, meta);
            return false;
        }
        // Restore generated tokens and resume directly in DECODE with zero prefill recompute.
        if (meta.swappedGeneratedTokens != null) {
            for (int tok : meta.swappedGeneratedTokens) {
                assignment.addToken(tok);
            }
        }
        meta.kvPosition = meta.swappedKvPosition;
        meta.prefillCursor = meta.promptTokenIds.length;
        meta.swappedToHost = false;
        meta.swappedKvPosition = 0;
        meta.swappedGeneratedTokens = null;
        scheduler.transitionToDecode(slotIdx);
        stats.kvSwapIns++;
        stats.kvBlocksSwappedIn += (long) restoredPerLayer * layerCaches.length;
        log.info("Swapped in request {} into slot {} ({} blocks/layer, kvPos={}) with zero recompute",
                meta.requestId, slotIdx, restoredPerLayer, meta.kvPosition);
        return true;
    }

    private void fallbackFromHostSwapToRecompute(ContinuousBatchScheduler.SlotAssignment assignment,
                                                 RequestMeta meta) {
        List<Integer> gen = meta.swappedGeneratedTokens != null
                ? meta.swappedGeneratedTokens : Collections.emptyList();
        discardHostSwappedBlocks(meta);
        if (!gen.isEmpty()) {
            int[] resumedPrompt = new int[meta.promptTokenIds.length + gen.size()];
            System.arraycopy(meta.promptTokenIds, 0, resumedPrompt, 0, meta.promptTokenIds.length);
            for (int i = 0; i < gen.size(); i++) {
                resumedPrompt[meta.promptTokenIds.length + i] = gen.get(i);
                assignment.addToken(gen.get(i));
            }
            meta.promptTokenIds = resumedPrompt;
        }
        meta.prefillCursor = 0;
        meta.kvPosition = 0;
    }

    private void preemptForKvHeadroom(int neededBlocks, int protectedSlot) {
        if (layerCaches.length == 0) {
            return;
        }
        while (layerCaches[0].getNumFreeBlocks() < neededBlocks) {
            int victim = scheduler.selectPreemptionVictim();
            if (victim < 0 || victim == protectedSlot) {
                return;
            }
            RequestMeta victimMeta = slotMetas.remove(victim);
            ContinuousBatchScheduler.SlotAssignment assignment = scheduler.preemptSlot(victim, false);
            boolean swapped = false;
            if (config.isEnableKvHostSwap()
                    && victimMeta != null
                    && assignment != null
                    && victimMeta.kvPosition > 0
                    && !assignment.getGeneratedTokens().isEmpty()
                    && layerCaches[0].getNumAllocatedBlocks(victim) > 0) {
                String key = swapKeyFor(victimMeta.requestId);
                int swappedPerLayer = 0;
                try {
                    for (int layer = 0; layer < layerCaches.length; layer++) {
                        swappedPerLayer = layerCaches[layer].swapOutSequence(victim, key, getOrCreateOffloader(layer));
                    }
                    victimMeta.swappedToHost = true;
                    victimMeta.swappedKvPosition = victimMeta.kvPosition;
                    victimMeta.swappedGeneratedTokens = new ArrayList<>(assignment.getGeneratedTokens());
                    stats.kvSwapOuts++;
                    stats.kvBlocksSwappedOut += (long) swappedPerLayer * layerCaches.length;
                    swapped = true;
                } catch (RuntimeException ex) {
                    log.warn("KV host swap-out failed for slot {} ({}); falling back to drop+recompute",
                            victim, ex.getMessage());
                    discardHostSwappedBlocks(victimMeta);
                }
            }
            if (!swapped) {
                for (PagedKVCache cache : layerCaches) {
                    cache.freeSequence(victim);
                }
            }
            if (victimMeta != null && assignment != null) {
                List<Integer> gen = assignment.getGeneratedTokens();
                victimMeta.preemptionCount++;
                int[] requeuePrompt;
                if (swapped) {
                    requeuePrompt = victimMeta.promptTokenIds;
                } else {
                    requeuePrompt = new int[victimMeta.promptTokenIds.length + gen.size()];
                    System.arraycopy(victimMeta.promptTokenIds, 0, requeuePrompt, 0, victimMeta.promptTokenIds.length);
                    for (int i = 0; i < gen.size(); i++) {
                        requeuePrompt[victimMeta.promptTokenIds.length + i] = gen.get(i);
                    }
                    victimMeta.promptTokenIds = requeuePrompt;
                    victimMeta.prefillCursor = 0;
                    victimMeta.kvPosition = 0;
                    victimMeta.preemptedRecomputeTokens = new ArrayList<>(gen);
                }
                ContinuousBatchScheduler.Request requeued = new ContinuousBatchScheduler.Request(
                        requeuePrompt, victimMeta.maxNewTokens, victimMeta.requestId,
                        victimMeta.options.getPriority(), victimMeta.options.getDeadlineEpochMs(),
                        victimMeta.options.getAdapterId());
                scheduler.submit(requeued);
                stats.preemptionsExecuted++;
                log.info("Preempted slot {} (request {}, priority={}, generated={}, hostSwapped={}) under KV pressure; requeued",
                        victim, victimMeta.requestId, victimMeta.options.getPriority(), gen.size(), swapped);
            }
        }
    }

    /**
     * Pluggable speculative token proposer for {@link ContinuousBatchEngine}. All proposers
     * (N-gram, Draft Model, or NextN/MTP head) feed into the same lossless single-pass
     * {@link BatchStepBackend#verifyDraftTokens} verifier.
     */
    public interface BatchSpeculativeProposer extends AutoCloseable {
        String getName();

        /** Whether this proposer consumes the last transformer hidden state ({@code model.norm}). */
        default boolean requiresHiddenState() {
            return false;
        }

        /** Propose up to {@code maxDraftTokens} draft token IDs for {@code slotIdx} (or empty array to skip). */
        int[] propose(int slotIdx, List<Integer> fullTokenHistory, int lastToken,
                      INDArray lastHiddenState, int maxDraftTokens);

        @Override
        default void close() {
        }
    }

    /** Zero-VRAM N-gram suffix speculative proposer. */
    public static final class NgramBatchProposer implements BatchSpeculativeProposer {
        private final int ngramSize;
        private final Tokenizer tokenizer;

        public NgramBatchProposer(int ngramSize) {
            this(ngramSize, null);
        }

        public NgramBatchProposer(int ngramSize, Tokenizer tokenizer) {
            this.ngramSize = Math.max(1, ngramSize);
            this.tokenizer = tokenizer;
        }

        @Override
        public String getName() {
            return "NGRAM";
        }

        @Override
        public int[] propose(int slotIdx, List<Integer> fullTokenHistory, int lastToken,
                             INDArray lastHiddenState, int maxDraftTokens) {
            NgramSpeculator speculator = new NgramSpeculator(ngramSize, Math.max(1, maxDraftTokens));
            return tokenizer != null
                    ? speculator.speculate(fullTokenHistory, tokenizer)
                    : speculator.speculate(fullTokenHistory);
        }
    }

    /**
     * Draft-model speculative proposer: runs a smaller {@link BatchStepBackend} draft model
     * autoregressively for {@code K} cheap steps and feeds the proposed tokens into the target
     * engine's single-pass batch verifier.
     */
    public static final class DraftModelBatchProposer implements BatchSpeculativeProposer {
        private final BatchStepBackend draftBackend;
        private final PagedKVCache[] draftCaches;

        public DraftModelBatchProposer(BatchStepBackend draftBackend,
                                       int draftLayers, int draftKvHeads, int draftHeadDim,
                                       int maxContextLength, int blockSize, DataType kvDtype) {
            this.draftBackend = Objects.requireNonNull(draftBackend, "draftBackend");
            this.draftCaches = new PagedKVCache[Math.max(1, draftLayers)];
            for (int l = 0; l < this.draftCaches.length; l++) {
                this.draftCaches[l] = new PagedKVCache(1, maxContextLength, draftKvHeads, draftHeadDim,
                        blockSize, kvDtype == null ? DataType.FLOAT : kvDtype, 1.2);
            }
        }

        @Override
        public String getName() {
            return "DRAFT";
        }

        @Override
        public int[] propose(int slotIdx, List<Integer> fullTokenHistory, int lastToken,
                             INDArray lastHiddenState, int maxDraftTokens) {
            if (fullTokenHistory == null || fullTokenHistory.isEmpty() || maxDraftTokens <= 0) {
                return new int[0];
            }
            for (PagedKVCache cache : draftCaches) {
                cache.freeSequence(0);
            }
            int[] historyArr = fullTokenHistory.stream().mapToInt(Integer::intValue).toArray();
            int[] draft = new int[maxDraftTokens];
            try {
                INDArray prefillLogits = draftBackend.prefillChunk(0, historyArr, 0, draftCaches);
                int curTok;
                try {
                    curTok = sampleToken(prefillLogits, SamplingConfig.greedy(), historyArr, null, null);
                } finally {
                    if (prefillLogits != null && !prefillLogits.wasClosed()) prefillLogits.close();
                }
                draft[0] = curTok;
                int pos = historyArr.length;
                for (int k = 1; k < maxDraftTokens; k++) {
                    INDArray stepLogits = draftBackend.decodeBatch(
                            new int[]{0}, new int[]{curTok}, new int[]{pos}, 1, draftCaches);
                    try {
                        INDArray row = stepLogits.rank() == 2 ? stepLogits.getRow(0) : stepLogits;
                        curTok = sampleToken(row, SamplingConfig.greedy(), historyArr, null, null);
                    } finally {
                        if (stepLogits != null && !stepLogits.wasClosed()) stepLogits.close();
                    }
                    draft[k] = curTok;
                    pos++;
                }
                return draft;
            } finally {
                for (PagedKVCache cache : draftCaches) {
                    cache.freeSequence(0);
                }
            }
        }

        @Override
        public void close() {
            for (PagedKVCache cache : draftCaches) {
                if (cache != null) cache.close();
            }
        }
    }

    /**
     * Multi-Token Prediction (MTP / NextN / EAGLE) speculative proposer operating directly on the
     * target model's last transformer hidden state ({@code model.norm}) with zero extra full-model
     * layers.
     */
    public static final class MtpBatchProposer implements BatchSpeculativeProposer {
        private final Function<INDArray, int[]> mtpHead;

        public MtpBatchProposer(Function<INDArray, int[]> mtpHead) {
            this.mtpHead = Objects.requireNonNull(mtpHead, "mtpHead");
        }

        @Override
        public String getName() {
            return "MTP";
        }

        @Override
        public boolean requiresHiddenState() {
            return true;
        }

        @Override
        public int[] propose(int slotIdx, List<Integer> fullTokenHistory, int lastToken,
                             INDArray lastHiddenState, int maxDraftTokens) {
            if (lastHiddenState == null || lastHiddenState.wasClosed() || maxDraftTokens <= 0) {
                return new int[0];
            }
            int[] raw = mtpHead.apply(lastHiddenState);
            if (raw == null || raw.length == 0) {
                return new int[0];
            }
            return raw.length <= maxDraftTokens ? raw : Arrays.copyOf(raw, maxDraftTokens);
        }
    }

    /** Attach or replace the speculative proposer (N-gram, Draft Model, or MTP/NextN head). */
    public void setSpeculativeProposer(BatchSpeculativeProposer proposer) {
        BatchSpeculativeProposer prev = this.speculativeProposer;
        this.speculativeProposer = proposer;
        if (this.backend instanceof PagedSameDiffStepBackend) {
            ((PagedSameDiffStepBackend) this.backend).setCaptureSlotHiddenStates(
                    proposer != null && proposer.requiresHiddenState());
        }
        if (prev != null && prev != proposer) {
            try {
                prev.close();
            } catch (Exception ignored) {
            }
        }
    }

    /** Active speculative drafter name ("NONE", "NGRAM", "DRAFT", or "MTP"). */
    public String getSpeculativeDrafterName() {
        BatchSpeculativeProposer p = this.speculativeProposer;
        return p == null ? "NONE" : p.getName();
    }

    /** Total active KV pool bytes across all layers (quantized footprint when active-quantized). */
    public long getActiveKvMemoryBytes() {
        long total = backend.getManagedStateMemoryBytes();
        for (PagedKVCache cache : layerCaches) {
            total += cache.getActiveKvMemoryBytes();
        }
        return total;
    }

    /** Equivalent unquantized FP KV pool bytes across all layers. */
    public long getUnquantizedKvMemoryBytes() {
        long total = 0L;
        for (PagedKVCache cache : layerCaches) {
            total += cache.getUnquantizedKvMemoryBytes();
        }
        return total;
    }

    /** Active KV memory compression ratio across all layers (>1.0 when activeKvQuantFormat is set). */
    public double getKvMemoryCompressionRatio() {
        long active = getActiveKvMemoryBytes();
        return active > 0L ? (double) getUnquantizedKvMemoryBytes() / (double) active : 1.0;
    }

    PagedKVCache[] getLayerCachesInternal() {
        return layerCaches;
    }

    /**
     * Execute prefill-only for {@code promptTokenIds} on this engine, export the populated per-layer
     * KV snapshots + first sampled token for PD-disaggregated handoff to a decode engine, and
     * immediately free the prefill slot.
     */
    public DisaggregatedPrefillDecodeRouter.KvTransferEnvelope prefillAndExportForDecode(
            int[] promptTokenIds, SamplingConfig sampling, BatchRequestOptions options) {
        Objects.requireNonNull(promptTokenIds, "promptTokenIds");
        if (promptTokenIds.length == 0) {
            throw new IllegalArgumentException("promptTokenIds must be non-empty");
        }
        BatchRequestOptions resolvedOpts = options != null ? options : BatchRequestOptions.DEFAULT;
        int requestId = scheduler.submit(
                promptTokenIds, 1,
                resolvedOpts.getPriority(), resolvedOpts.getDeadlineEpochMs(), resolvedOpts.getAdapterId());
        List<ContinuousBatchScheduler.SlotAssignment> admitted = scheduler.scheduleNewRequests();
        int slotIdx = -1;
        for (ContinuousBatchScheduler.SlotAssignment a : admitted) {
            if (a.getRequest().getRequestId() == requestId) {
                slotIdx = a.getSlotIndex();
                break;
            }
        }
        if (slotIdx < 0) {
            throw new IllegalStateException("Prefill engine has no free slot for disaggregated prefill");
        }
        long startNs = System.nanoTime();
        try {
            int cursor = 0;
            INDArray lastLogits = null;
            while (cursor < promptTokenIds.length) {
                int take = Math.min(config.getPrefillChunkSize(), promptTokenIds.length - cursor);
                int[] chunk = Arrays.copyOfRange(promptTokenIds, cursor, cursor + take);
                if (lastLogits != null && !lastLogits.wasClosed()) {
                    lastLogits.close();
                }
                lastLogits = backend.prefillChunk(slotIdx, chunk, cursor, layerCaches);
                stats.prefillChunksExecuted++;
                cursor += take;
            }
            int firstToken;
            try {
                long seed = (sampling != null && sampling.getSeed() != null) ? sampling.getSeed() : 42L;
                firstToken = sampleToken(lastLogits, sampling, promptTokenIds, new Random(seed), null);
            } finally {
                if (lastLogits != null && !lastLogits.wasClosed()) {
                    lastLogits.close();
                }
            }
            PagedKVCache.SlotKvSnapshot[] snapshots = new PagedKVCache.SlotKvSnapshot[layerCaches.length];
            long payloadBytes = 0L;
            int blocksPerLayer = 0;
            for (int l = 0; l < layerCaches.length; l++) {
                snapshots[l] = layerCaches[l].exportSlotKvBlocks(slotIdx);
                payloadBytes += snapshots[l].getPayloadBytes();
                if (l == 0) {
                    blocksPerLayer = snapshots[l].getNumBlocks();
                }
            }
            long prefillNs = System.nanoTime() - startNs;
            return new DisaggregatedPrefillDecodeRouter.KvTransferEnvelope(
                    promptTokenIds.clone(), firstToken, promptTokenIds.length,
                    snapshots, blocksPerLayer, payloadBytes, prefillNs);
        } finally {
            for (int l = 1; l < layerCaches.length; l++) {
                layerCaches[l].freeSequence(slotIdx);
            }
            scheduler.finishSlot(slotIdx, GenerationResult.FinishReason.MAX_TOKENS);
        }
    }

    /**
     * Admit a request directly into DECODE state on this engine by importing a
     * {@link DisaggregatedPrefillDecodeRouter.KvTransferEnvelope} produced by a separate prefill
     * worker (zero prefill recomputation on the decode worker).
     */
    public CompletableFuture<GenerationResult> submitImportedDecodeSlot(
            DisaggregatedPrefillDecodeRouter.KvTransferEnvelope envelope,
            int maxNewTokens,
            SamplingConfig sampling,
            Consumer<Integer> tokenCallback,
            BatchRequestOptions options) {
        Objects.requireNonNull(envelope, "envelope");
        if (maxNewTokens <= 0) {
            throw new IllegalArgumentException("maxNewTokens must be positive");
        }
        if (envelope.getLayerSnapshots().length != layerCaches.length) {
            throw new IllegalArgumentException("Layer count mismatch between prefill snapshot ("
                    + envelope.getLayerSnapshots().length + ") and decode engine (" + layerCaches.length + ")");
        }
        BatchRequestOptions resolvedOpts = options != null ? options : BatchRequestOptions.DEFAULT;
        int requestId = scheduler.submit(
                envelope.getPromptTokenIds(), maxNewTokens,
                resolvedOpts.getPriority(), resolvedOpts.getDeadlineEpochMs(), resolvedOpts.getAdapterId());
        Set<Integer> stops = resolveRequestStopTokenIds(sampling, resolvedOpts);
        RequestMeta meta = new RequestMeta(
                requestId, envelope.getPromptTokenIds(), maxNewTokens,
                sampling != null ? sampling : SamplingConfig.greedy(),
                stops, tokenCallback, resolvedOpts);
        requestMetas.put(requestId, meta);
        stats.requestsSubmitted++;

        List<ContinuousBatchScheduler.SlotAssignment> admitted = scheduler.scheduleNewRequests();
        ContinuousBatchScheduler.SlotAssignment target = null;
        for (ContinuousBatchScheduler.SlotAssignment a : admitted) {
            if (a.getRequest().getRequestId() == requestId) {
                target = a;
                break;
            }
        }
        if (target == null) {
            requestMetas.remove(requestId);
            throw new IllegalStateException("Decode engine has no free slot for imported KV envelope");
        }
        int slotIdx = target.getSlotIndex();
        slotMetas.put(slotIdx, meta);
        for (int l = 0; l < layerCaches.length; l++) {
            layerCaches[l].importSlotKvBlocks(slotIdx, envelope.getLayerSnapshots()[l]);
        }
        meta.prefillCursor = envelope.getPromptLength();
        meta.kvPosition = envelope.getPromptLength();
        recordEmittedToken(slotIdx, target, meta, envelope.getFirstToken());
        if (!checkAndFinishIfTerminal(slotIdx, target, meta, envelope.getFirstToken())) {
            scheduler.transitionToDecode(slotIdx);
        }
        return meta.future;
    }

    private Set<Integer> runSpeculationPass(BatchSpeculativeProposer proposer) {
        List<ContinuousBatchScheduler.SlotAssignment> decodeSlots = scheduler.getDecodeSlots();
        if (decodeSlots.isEmpty()) {
            return Collections.emptySet();
        }
        int maxDraft = Math.max(1, config.getSpeculativeDraftTokens());
        PagedSameDiffStepBackend pagedBackend = (backend instanceof PagedSameDiffStepBackend)
                ? (PagedSameDiffStepBackend) backend : null;
        Set<Integer> advanced = new HashSet<>();
        for (ContinuousBatchScheduler.SlotAssignment a : decodeSlots) {
            int slotIdx = a.getSlotIndex();
            RequestMeta meta = slotMetas.get(slotIdx);
            if (meta == null || meta.cancelled || meta.options.getTextConstraint() != null) {
                continue;
            }
            int remainingBudget = meta.maxNewTokens - a.getTokensGenerated();
            if (remainingBudget <= 1) {
                continue;
            }
            INDArray lastHidden = pagedBackend != null ? pagedBackend.getLatestSlotHiddenState(slotIdx) : null;
            int[] draft = proposer.propose(slotIdx, meta.fullTokenHistory, meta.lastToken, lastHidden, maxDraft);
            if (draft == null || draft.length == 0) {
                continue;
            }
            int cappedDraftLen = Math.min(draft.length, remainingBudget - 1);
            if (cappedDraftLen <= 0) {
                continue;
            }
            int[] activeDraft = cappedDraftLen == draft.length ? draft : Arrays.copyOf(draft, cappedDraftLen);
            int baseKvPos = meta.kvPosition;
            stats.speculativeTokensProposed += activeDraft.length;
            INDArray verifyLogits = backend.verifyDraftTokens(
                    slotIdx, meta.lastToken, activeDraft, baseKvPos, layerCaches);
            try {
                int accepted = 0;
                int finalToken = -1;
                boolean terminated = false;
                for (int i = 0; i < activeDraft.length; i++) {
                    INDArray row = verifyLogits.getRow(i);
                    int targetTok = sampleTokenForStream(row, meta);
                    if (targetTok == activeDraft[i]) {
                        accepted++;
                        stats.speculativeTokensAccepted++;
                        meta.kvPosition = baseKvPos + accepted;
                        recordEmittedToken(slotIdx, a, meta, targetTok);
                        if (checkAndFinishIfTerminal(slotIdx, a, meta, targetTok)) {
                            terminated = true;
                            break;
                        }
                    } else {
                        finalToken = targetTok;
                        break;
                    }
                }
                if (!terminated) {
                    if (accepted == activeDraft.length) {
                        INDArray bonusRow = verifyLogits.getRow(activeDraft.length);
                        finalToken = sampleTokenForStream(bonusRow, meta);
                    }
                    int rollbackTarget = baseKvPos + accepted + 1;
                    for (PagedKVCache cache : layerCaches) {
                        if (cache.getSequenceLength(slotIdx) > rollbackTarget) {
                            cache.rollbackSequence(slotIdx, rollbackTarget);
                        }
                    }
                    backend.onSlotRollback(slotIdx, rollbackTarget);
                    meta.kvPosition = rollbackTarget;
                    recordEmittedToken(slotIdx, a, meta, finalToken);
                    checkAndFinishIfTerminal(slotIdx, a, meta, finalToken);
                }
                advanced.add(slotIdx);
            } finally {
                if (verifyLogits != null && !verifyLogits.wasClosed()) {
                    verifyLogits.close();
                }
            }
        }
        return advanced;
    }

    private void recordEmittedToken(int slotIdx,
                                    ContinuousBatchScheduler.SlotAssignment assignment,
                                    RequestMeta meta,
                                    int tokenId) {
        long nowNanos = System.nanoTime();
        if (meta.firstTokenTimeNanos == 0L) {
            meta.firstTokenTimeNanos = nowNanos;
            stats.ttftMs.record((nowNanos - meta.startTimeNanos) / 1_000_000.0);
        } else {
            stats.itlMs.record((nowNanos - meta.lastTokenTimeNanos) / 1_000_000.0);
        }
        meta.lastTokenTimeNanos = nowNanos;
        assignment.addToken(tokenId);
        meta.fullTokenHistory.add(tokenId);
        meta.lastToken = tokenId;

        if (meta.stopFilter.hasStopSequences() && tokenizer != null) {
            int[] genIds = assignment.getGeneratedTokens().stream().mapToInt(Integer::intValue).toArray();
            String decoded = tokenizer.decode(genIds, true);
            if (decoded != null && decoded.length() > meta.decodedPrefixSoFar.length()
                    && decoded.startsWith(meta.decodedPrefixSoFar)) {
                String delta = decoded.substring(meta.decodedPrefixSoFar.length());
                meta.decodedPrefixSoFar = decoded;
                meta.stopFilter.push(delta);
            }
        }
        if (meta.tokenCallback != null && !meta.stopFilter.isStopped()) {
            if (asyncCallbackExecutor != null) {
                Consumer<Integer> cb = meta.tokenCallback;
                asyncCallbackExecutor.execute(() -> cb.accept(tokenId));
            } else {
                meta.tokenCallback.accept(tokenId);
            }
        }
    }

    private boolean checkAndFinishIfTerminal(int slotIdx,
                                             ContinuousBatchScheduler.SlotAssignment assignment,
                                             RequestMeta meta,
                                             int tokenId) {
        if (meta.stopTokenIds.contains(tokenId)) {
            finishAndCleanup(slotIdx, meta, GenerationResult.FinishReason.EOS);
            return true;
        }
        if (meta.stopFilter.isStopped()) {
            finishAndCleanup(slotIdx, meta, GenerationResult.FinishReason.STOP_SEQUENCE);
            return true;
        }
        if (assignment.hasReachedMaxTokens()) {
            finishAndCleanup(slotIdx, meta, GenerationResult.FinishReason.MAX_TOKENS);
            return true;
        }
        return false;
    }

    private boolean canUseBatchedGreedySampling(int[] activeSlots, int count) {
        for (int i = 0; i < count; i++) {
            RequestMeta meta = slotMetas.get(activeSlots[i]);
            if (meta == null || meta.sampling == null) {
                return false;
            }
            if (meta.sampling.getTemperature() > 0.0f
                    || meta.sampling.hasTokenPenalties()
                    || meta.options.getLogitMaskSupplier() != null
                    || (meta.options.getLogitBias() != null && !meta.options.getLogitBias().isEmpty())
                    || meta.options.getTextConstraint() != null
                    || meta.options.isIncludeLogprobs()) {
                return false;
            }
        }
        return true;
    }

    private int sampleTokenForStream(INDArray logitsRow, RequestMeta meta) {
        INDArray effectiveRow = logitsRow;
        boolean ownsEffectiveRow = false;
        try {
            if (meta.options.getLogitMaskSupplier() != null) {
                int[] history = meta.fullTokenHistory.stream().mapToInt(Integer::intValue).toArray();
                INDArray mask = meta.options.getLogitMaskSupplier().apply(history);
                if (mask != null) {
                    try {
                        effectiveRow = applyBinaryMask(logitsRow, mask);
                        ownsEffectiveRow = true;
                    } finally {
                        if (!mask.wasClosed()) {
                            mask.close();
                        }
                    }
                }
            }
            if (meta.options.getLogitBias() != null && !meta.options.getLogitBias().isEmpty()) {
                INDArray biased = applyLogitBias(effectiveRow, meta.options.getLogitBias());
                if (ownsEffectiveRow && !effectiveRow.wasClosed()) {
                    effectiveRow.close();
                }
                effectiveRow = biased;
                ownsEffectiveRow = true;
            }
            INDArray deviceTokenMask = null;
            ConstraintPieceTable pieceTable = null;
            int vocabSize = (int) effectiveRow.length();
            try {
                if (meta.options.getTextConstraint() != null && tokenizer != null && vocabSize > 0) {
                    pieceTable = getOrBuildPieceTable(vocabSize);
                    if (meta.constraintMasker == null) {
                        meta.constraintMasker = new ConstraintMasker(
                                meta.options.getTextConstraint(),
                                Math.max(1, config.getConstraintEvalTopK()),
                                constraintVocabCache);
                    }
                    int k = meta.constraintMasker.candidateLimit(vocabSize);
                    INDArray flat = effectiveRow.rank() == 1 ? effectiveRow : effectiveRow.reshape(vocabSize);
                    int[] rankedIds = new int[k];
                    INDArray[] topK = Nd4j.exec(new TopK(flat, k, true));
                    try {
                        INDArray indices = topK[1];
                        for (int i = 0; i < k; i++) {
                            rankedIds[i] = indices.getInt(i);
                        }
                    } finally {
                        for (INDArray arr : topK) {
                            if (arr != null && !arr.wasClosed()) {
                                arr.close();
                            }
                        }
                    }
                    TokenMask tokenMask = meta.constraintMasker.allowedTokens(
                            vocabSize, rankedIds, meta.stopTokenIds, Collections.emptySet(), pieceTable);
                    if (tokenMask.allowedCount() > 0) {
                        deviceTokenMask = Nd4j.createFromArray(tokenMask.words());
                    }
                }
                int[] history = meta.sampling.hasTokenPenalties()
                        ? meta.fullTokenHistory.stream().mapToInt(Integer::intValue).toArray()
                        : null;
                int sampled = sampleToken(effectiveRow, meta.sampling, history, meta.rng, deviceTokenMask);
                if (meta.constraintMasker != null && pieceTable != null) {
                    meta.constraintMasker.tokenEmitted(sampled, pieceTable);
                    // Overlap next grammar-state bitmask computation on background daemon thread.
                    if (!meta.stopTokenIds.contains(sampled)) {
                        constraintVocabCache.prefetch(
                                meta.options.getTextConstraint(),
                                meta.constraintMasker.getEmittedText(),
                                vocabSize,
                                pieceTable);
                    }
                }
                if (meta.options.isIncludeLogprobs()) {
                    recordTokenLogprob(effectiveRow, sampled, meta);
                }
                return sampled;
            } finally {
                if (deviceTokenMask != null && !deviceTokenMask.wasClosed()) {
                    deviceTokenMask.close();
                }
            }
        } finally {
            if (ownsEffectiveRow && effectiveRow != null && !effectiveRow.wasClosed()) {
                effectiveRow.close();
            }
        }
    }

    private static INDArray applyLogitBias(INDArray row, Map<Integer, Float> logitBias) {
        INDArray biased = row.dup();
        long vocab = biased.length();
        for (Map.Entry<Integer, Float> entry : logitBias.entrySet()) {
            Integer tokId = entry.getKey();
            Float delta = entry.getValue();
            if (tokId != null && delta != null && tokId >= 0 && tokId < vocab && Float.isFinite(delta)) {
                float clamped = Math.max(-100.0f, Math.min(100.0f, delta));
                biased.putScalar(tokId, biased.getFloat(tokId) + clamped);
            }
        }
        return biased;
    }

    private void recordTokenLogprob(INDArray logitsRow, int chosenTokenId, RequestMeta meta) {
        INDArray row1d = logitsRow.rank() == 1 ? logitsRow : logitsRow.reshape(logitsRow.length());
        INDArray row2d = row1d.reshape(1, row1d.length());
        try (INDArray rowFloat = row2d.castTo(DataType.FLOAT);
             INDArray logSm = Nd4j.nn().logSoftmax(rowFloat, -1)) {
            INDArray flat = logSm.reshape(row1d.length());
            double chosenLp = flat.getDouble(chosenTokenId);
            meta.logProbs.add(chosenLp);
            int topK = Math.max(0, Math.min(20, meta.options.getTopLogprobs()));
            List<GenerationResult.TopLogprob> topList = Collections.emptyList();
            if (topK > 0) {
                int k = (int) Math.min(flat.length(), (long) topK);
                INDArray[] tk = Nd4j.exec(new TopK(flat, k, true));
                try {
                    INDArray vals = tk[0];
                    INDArray idxs = tk[1];
                    topList = new ArrayList<>(k);
                    for (int i = 0; i < k; i++) {
                        int tid = idxs.getInt(i);
                        String tokText = tokenizer != null ? tokenizer.decode(new int[]{tid}, false) : "";
                        topList.add(GenerationResult.TopLogprob.builder()
                                .token(tokText != null ? tokText : "")
                                .tokenId(tid)
                                .logprob(vals.getDouble(i))
                                .build());
                    }
                } finally {
                    for (INDArray arr : tk) {
                        if (arr != null && !arr.wasClosed()) {
                            arr.close();
                        }
                    }
                }
            }
            String chosenText = tokenizer != null ? tokenizer.decode(new int[]{chosenTokenId}, false) : "";
            meta.tokenLogprobs.add(GenerationResult.TokenLogprob.builder()
                    .token(chosenText != null ? chosenText : "")
                    .tokenId(chosenTokenId)
                    .logprob(chosenLp)
                    .topLogprobs(topList)
                    .build());
        }
    }

    private static INDArray applyBinaryMask(INDArray row, INDArray mask) {
        INDArray masked = row.dup();
        long len = Math.min(masked.length(), mask.length());
        for (long i = 0; i < len; i++) {
            if (mask.getDouble(i) <= 0.0) {
                masked.putScalar(i, -1e9f);
            }
        }
        return masked;
    }

    private ConstraintPieceTable getOrBuildPieceTable(int vocabSize) {
        ConstraintPieceTable existing = this.constraintPieceTable;
        if (existing != null && existing.isFor(tokenizer, vocabSize)) {
            return existing;
        }
        ConstraintPieceTable built = ConstraintPieceTable.build(
                tokenizer, vocabSize, id -> tokenizer.decode(new int[]{id}, false));
        this.constraintPieceTable = built;
        return built;
    }

    /** Run scheduler ticks until all queued and active streams complete. */
    public Map<Integer, GenerationResult> drainAll() {
        while (scheduler.hasWork()) {
            step();
        }
        return Collections.unmodifiableMap(new LinkedHashMap<>(completedResults));
    }

    /** Return the number of allocated paged KV layer pools (0 when backend manages its own state). */
    public int getLayerKvCacheCount() {
        return layerCaches.length;
    }

    /** Return the shared paged KV cache for {@code layerIdx} (for inspection/testing). */
    public PagedKVCache getLayerKvCache(int layerIdx) {
        return layerCaches[layerIdx];
    }

    private void trySharePrefixFromActiveDonor(int targetSlot, RequestMeta targetMeta) {
        if (layerCaches.length == 0) {
            return;
        }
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
        backend.onSlotReleased(slotIdx);
        if (backend instanceof PagedSameDiffStepBackend) {
            ((PagedSameDiffStepBackend) backend).clearSlotHiddenState(slotIdx);
        }

        if (meta != null) {
            if (meta.multimodalEmbeddings != null && !meta.multimodalEmbeddings.wasClosed()) {
                meta.multimodalEmbeddings.close();
                meta.multimodalEmbeddings = null;
            }
            if (asyncCallbackExecutor != null && meta.tokenCallback != null) {
                // Drain any pending async callbacks for this stream before completing its future.
                try {
                    asyncCallbackExecutor.submit(() -> {}).get();
                } catch (Exception ignored) {
                    Thread.currentThread().interrupt();
                }
            }
            String text = tokenizer != null ? tokenizer.decode(tokenIds, true) : "";
            if (reason == GenerationResult.FinishReason.STOP_SEQUENCE
                    && meta.stopFilter.getMatchedStopSequence() != null && text != null) {
                int stopIdx = text.indexOf(meta.stopFilter.getMatchedStopSequence());
                if (stopIdx >= 0) {
                    text = text.substring(0, stopIdx);
                }
            }
            long elapsedMs = Math.max(1L, System.currentTimeMillis() - meta.startTimeMs);
            long ttftMs = meta.firstTokenTimeNanos > 0L
                    ? Math.max(0L, (meta.firstTokenTimeNanos - meta.startTimeNanos) / 1_000_000L)
                    : 0L;
            GenerationResult result = GenerationResult.builder()
                    .text(text)
                    .tokenIds(tokenIds)
                    .generatedTokenCount(tokenIds.length)
                    .promptTokenCount(meta.originalPromptLen)
                    .totalTokenCount(meta.originalPromptLen + tokenIds.length)
                    .finishReason(reason)
                    .generationTimeMs(elapsedMs)
                    .firstTokenLatencyMs(ttftMs)
                    .tokensPerSecond((tokenIds.length * 1000.0) / elapsedMs)
                    .logProbs(meta.logProbs.isEmpty() ? null : new ArrayList<>(meta.logProbs))
                    .tokenLogprobs(meta.tokenLogprobs.isEmpty()
                            ? Collections.emptyList()
                            : new ArrayList<>(meta.tokenLogprobs))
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

    /**
     * Device-side token sampling via native {@link SamplerUtils#sampleToken}: avoids copying
     * {@code [vocabSize]} floats back to the host on every decode step and honors full
     * {@link SamplingConfig} penalties, top-k, top-p, min-p, typical-p, and XTC filters.
     */
    private static int sampleToken(INDArray logitsRow, SamplingConfig sampling, int[] history, Random rng,
                                   INDArray tokenMask) {
        SamplingConfig effective = sampling != null ? sampling : SamplingConfig.greedy();
        long seed = rng != null ? rng.nextLong() : 42L;
        INDArray row1d = logitsRow.rank() == 1 ? logitsRow : logitsRow.reshape(logitsRow.length());
        long sampled;
        if (tokenMask != null) {
            INDArray filtered = SamplerUtils.applyPreSampleFiltersForPick(
                    row1d, effective, history, seed, StopTokenSuppression.none(), tokenMask);
            try {
                sampled = SamplerUtils.sampleFilteredToken(
                        filtered, effective, seed, StopTokenSuppression.none(),
                        SamplerUtils.pickTokenMask(effective, history, tokenMask));
            } finally {
                if (filtered != row1d && !filtered.wasClosed()) {
                    filtered.close();
                }
            }
        } else {
            sampled = SamplerUtils.sampleToken(row1d, effective, history, seed);
        }
        int vocab = (int) row1d.length();
        if (sampled >= 0L && sampled < vocab) {
            return (int) sampled;
        }
        // Terminal fallback if every column was masked: return argmax directly on device.
        INDArray argmax = Nd4j.argMax(row1d, 0);
        try {
            return (int) argmax.getLong(0);
        } finally {
            if (!argmax.wasClosed()) {
                argmax.close();
            }
        }
    }

    @Override
    public void close() {
        if (asyncCallbackExecutor != null) {
            asyncCallbackExecutor.shutdownNow();
        }
        if (speculativeProposer != null) {
            try {
                speculativeProposer.close();
            } catch (Exception ignored) {
            }
            speculativeProposer = null;
        }
        if (backend instanceof PagedSameDiffStepBackend) {
            PagedSameDiffStepBackend pagedBackend = (PagedSameDiffStepBackend) backend;
            pagedBackend.clearSlotHiddenStates();
            pagedBackend.clearLoraPackCache();
            pagedBackend.clearReusableFeedBuffers();
        }
        backend.closeBackend();
        adapterRegistry.close();
        for (RequestMeta meta : requestMetas.values()) {
            if (meta != null && meta.multimodalEmbeddings != null && !meta.multimodalEmbeddings.wasClosed()) {
                meta.multimodalEmbeddings.close();
                meta.multimodalEmbeddings = null;
            }
        }
        for (int layer = 0; layer < layerCaches.length; layer++) {
            if (layerCaches[layer] != null) {
                layerCaches[layer].close();
            }
            if (hostOffloaders[layer] != null) {
                hostOffloaders[layer].close();
                hostOffloaders[layer] = null;
            }
        }
    }
}
