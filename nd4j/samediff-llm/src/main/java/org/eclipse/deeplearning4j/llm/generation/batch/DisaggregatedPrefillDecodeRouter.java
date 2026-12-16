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
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Consumer;

/**
 * Disaggregated Prefill-Decode (PD) router separating compute-bound prompt prefill workers from
 * memory-bandwidth-bound autoregressive decode workers (DistServe / Mooncake / vLLM-PD style).
 *
 * <p>Incoming requests run chunked prefill on a dedicated prefill {@link ContinuousBatchEngine},
 * export their populated per-layer {@link PagedKVCache.SlotKvSnapshot}s + first token in a
 * {@link KvTransferEnvelope}, immediately release the prefill slot, and import those KV blocks
 * directly into a decode {@link ContinuousBatchEngine} with zero prefill recomputation so long
 * prompts never spike active decoders' inter-token latency (ITL).</p>
 */
public final class DisaggregatedPrefillDecodeRouter implements AutoCloseable {

    /** Self-contained per-request KV handoff payload from a prefill worker to a decode worker. */
    @Getter
    public static final class KvTransferEnvelope implements AutoCloseable {
        private final int[] promptTokenIds;
        private final int firstToken;
        private final int promptLength;
        private final PagedKVCache.SlotKvSnapshot[] layerSnapshots;
        private final int blocksPerLayer;
        private final long payloadBytes;
        private final long prefillNanos;

        public KvTransferEnvelope(int[] promptTokenIds,
                                  int firstToken,
                                  int promptLength,
                                  PagedKVCache.SlotKvSnapshot[] layerSnapshots,
                                  int blocksPerLayer,
                                  long payloadBytes,
                                  long prefillNanos) {
            this.promptTokenIds = promptTokenIds;
            this.firstToken = firstToken;
            this.promptLength = promptLength;
            this.layerSnapshots = layerSnapshots;
            this.blocksPerLayer = blocksPerLayer;
            this.payloadBytes = payloadBytes;
            this.prefillNanos = prefillNanos;
        }

        @Override
        public void close() {
            if (layerSnapshots != null) {
                for (PagedKVCache.SlotKvSnapshot snap : layerSnapshots) {
                    if (snap != null) {
                        snap.close();
                    }
                }
            }
        }
    }

    private final List<ContinuousBatchEngine> prefillWorkers;
    private final List<ContinuousBatchEngine> decodeWorkers;
    private final boolean ownsEngines;
    private final AtomicInteger prefillRr = new AtomicInteger(0);
    private final AtomicInteger decodeRr = new AtomicInteger(0);

    private final AtomicLong transfersCompleted = new AtomicLong(0L);
    private final AtomicLong kvBlocksTransferred = new AtomicLong(0L);
    private final AtomicLong kvBytesTransferred = new AtomicLong(0L);
    private final AtomicLong totalTransferNanos = new AtomicLong(0L);

    public DisaggregatedPrefillDecodeRouter(ContinuousBatchEngine prefillWorker,
                                            ContinuousBatchEngine decodeWorker) {
        this(Collections.singletonList(Objects.requireNonNull(prefillWorker, "prefillWorker")),
                Collections.singletonList(Objects.requireNonNull(decodeWorker, "decodeWorker")),
                false);
    }

    public DisaggregatedPrefillDecodeRouter(List<ContinuousBatchEngine> prefillWorkers,
                                            List<ContinuousBatchEngine> decodeWorkers,
                                            boolean ownsEngines) {
        if (prefillWorkers == null || prefillWorkers.isEmpty()) {
            throw new IllegalArgumentException("At least one prefill worker is required");
        }
        if (decodeWorkers == null || decodeWorkers.isEmpty()) {
            throw new IllegalArgumentException("At least one decode worker is required");
        }
        this.prefillWorkers = new ArrayList<>(prefillWorkers);
        this.decodeWorkers = new ArrayList<>(decodeWorkers);
        this.ownsEngines = ownsEngines;
    }

    /**
     * Execute disaggregated prefill on a prefill worker, transfer the populated KV blocks into a
     * decode worker without recomputing prefill, and enqueue the stream for batched decode.
     */
    public CompletableFuture<GenerationResult> submitTokenIds(int[] promptTokenIds,
                                                              int maxNewTokens,
                                                              SamplingConfig sampling,
                                                              Consumer<Integer> tokenCallback,
                                                              BatchRequestOptions options) {
        ContinuousBatchEngine prefillEngine = selectPrefillWorker();
        ContinuousBatchEngine decodeEngine = selectDecodeWorker();
        long transferStartNs = System.nanoTime();
        try (KvTransferEnvelope envelope = prefillEngine.prefillAndExportForDecode(
                promptTokenIds, sampling, options)) {
            CompletableFuture<GenerationResult> future = decodeEngine.submitImportedDecodeSlot(
                    envelope, maxNewTokens, sampling, tokenCallback, options);
            long elapsedNs = System.nanoTime() - transferStartNs;
            transfersCompleted.incrementAndGet();
            kvBlocksTransferred.addAndGet((long) envelope.getBlocksPerLayer() * envelope.getLayerSnapshots().length);
            kvBytesTransferred.addAndGet(envelope.getPayloadBytes());
            totalTransferNanos.addAndGet(elapsedNs);
            return future;
        }
    }

    /** Drain all decode workers until every imported stream finishes. */
    public void drainDecodeWorkers() {
        for (ContinuousBatchEngine decode : decodeWorkers) {
            decode.drainAll();
        }
    }

    /** Execute one decode tick across all decode workers. */
    public int stepDecodeWorkers() {
        int produced = 0;
        for (ContinuousBatchEngine decode : decodeWorkers) {
            produced += decode.step();
        }
        return produced;
    }

    public long getTransfersCompleted() {
        return transfersCompleted.get();
    }

    public long getKvBlocksTransferred() {
        return kvBlocksTransferred.get();
    }

    public long getKvBytesTransferred() {
        return kvBytesTransferred.get();
    }

    public double getAverageTransferMs() {
        long count = transfersCompleted.get();
        return count == 0L ? 0.0 : (totalTransferNanos.get() / 1_000_000.0) / count;
    }

    private ContinuousBatchEngine selectPrefillWorker() {
        int idx = Math.floorMod(prefillRr.getAndIncrement(), prefillWorkers.size());
        return prefillWorkers.get(idx);
    }

    private ContinuousBatchEngine selectDecodeWorker() {
        // Pick least-loaded decode worker (tie-break round-robin).
        int start = Math.floorMod(decodeRr.getAndIncrement(), decodeWorkers.size());
        ContinuousBatchEngine best = decodeWorkers.get(start);
        int bestActive = best.getScheduler().getActiveCount();
        for (int i = 1; i < decodeWorkers.size(); i++) {
            ContinuousBatchEngine candidate = decodeWorkers.get((start + i) % decodeWorkers.size());
            int active = candidate.getScheduler().getActiveCount();
            if (active < bestActive) {
                best = candidate;
                bestActive = active;
            }
        }
        return best;
    }

    @Override
    public void close() {
        if (ownsEngines) {
            for (ContinuousBatchEngine e : prefillWorkers) {
                if (e != null) e.close();
            }
            for (ContinuousBatchEngine e : decodeWorkers) {
                if (e != null) e.close();
            }
        }
    }
}
