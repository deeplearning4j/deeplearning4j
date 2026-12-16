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
import org.eclipse.deeplearning4j.llm.generation.kvcache.PagedKVCache;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Multi-GPU / multi-rank Tensor Parallelism (TP) sharding and collective execution coordinator
 * for {@link ContinuousBatchEngine}.
 *
 * <p>Provides standard Megatron-LM column/row weight sharding utilities, cross-rank collective
 * reductions ({@link #allReduceSum} and {@link #allGatherLastDim}), device-pinned rank worker
 * threads, and {@link TensorParallelStepBackend} so a {@link ContinuousBatchEngine} can dispatch
 * sharded prefill, batched decode, and co-batched mixed steps across {@code worldSize} ranks.</p>
 */
public final class TensorParallelBatchCoordinator implements AutoCloseable {

    /** Collective aggregation mode across tensor-parallel rank logit outputs. */
    public enum LogitAggregationMode {
        /** Row-parallel or residual partial outputs summed via AllReduce-Sum across ranks. */
        ALL_REDUCE_SUM,
        /** Vocab-parallel column-sharded lm_head slices concatenated along the vocabulary axis. */
        ALL_GATHER_VOCAB
    }

    @Getter private final int worldSize;
    @Getter private final int[] deviceIds;
    private final ExecutorService[] rankExecutors;
    private final AtomicLong collectiveCalls = new AtomicLong(0L);

    public TensorParallelBatchCoordinator(int worldSize) {
        this(defaultDeviceIds(worldSize));
    }

    public TensorParallelBatchCoordinator(int[] deviceIds) {
        if (deviceIds == null || deviceIds.length == 0) {
            throw new IllegalArgumentException("deviceIds must be non-empty");
        }
        this.worldSize = deviceIds.length;
        this.deviceIds = deviceIds.clone();
        this.rankExecutors = new ExecutorService[worldSize];
        AtomicInteger rankIdxCounter = new AtomicInteger(0);
        for (int r = 0; r < worldSize; r++) {
            final int rank = rankIdxCounter.getAndIncrement();
            final int deviceId = this.deviceIds[rank];
            this.rankExecutors[rank] = Executors.newSingleThreadExecutor(runnable -> {
                Thread t = new Thread(() -> {
                    bindThreadToDeviceIfAvailable(deviceId);
                    runnable.run();
                }, "tp-rank-" + rank + "-dev-" + deviceId);
                t.setDaemon(true);
                return t;
            });
        }
    }

    private static int[] defaultDeviceIds(int worldSize) {
        if (worldSize <= 0) {
            throw new IllegalArgumentException("worldSize must be positive: " + worldSize);
        }
        int numDevices = Math.max(1, Nd4j.getAffinityManager().getNumberOfDevices());
        int[] ids = new int[worldSize];
        for (int r = 0; r < worldSize; r++) {
            ids[r] = r % numDevices;
        }
        return ids;
    }

    private static void bindThreadToDeviceIfAvailable(int deviceId) {
        try {
            int numDevices = Nd4j.getAffinityManager().getNumberOfDevices();
            if (numDevices > 1 && deviceId >= 0 && deviceId < numDevices) {
                Nd4j.getAffinityManager().setDeviceForCurrentThread(deviceId);
            }
        } catch (Throwable ignored) {
            // CPU backend or single-device backend does not require device attachment.
        }
    }

    /**
     * Column-parallel shard for GGUF-layout {@code [outDim, inDim]} weights (splits {@code outDim}
     * evenly across {@code worldSize} ranks; used for Q/K/V, FFN gate/up, and vocab-parallel lm_head).
     */
    public static INDArray[] shardColumnParallel(INDArray weight, int worldSize) {
        Objects.requireNonNull(weight, "weight");
        if (weight.rank() != 2 || worldSize <= 0) {
            throw new IllegalArgumentException("Column-parallel sharding requires a rank-2 weight and worldSize > 0");
        }
        long outDim = weight.size(0);
        if (outDim % worldSize != 0) {
            throw new IllegalArgumentException("outDim (" + outDim + ") must be divisible by worldSize (" + worldSize + ")");
        }
        long slice = outDim / worldSize;
        INDArray[] shards = new INDArray[worldSize];
        for (int r = 0; r < worldSize; r++) {
            shards[r] = weight.get(NDArrayIndex.interval(r * slice, (r + 1) * slice), NDArrayIndex.all()).dup('c');
        }
        return shards;
    }

    /**
     * Row-parallel shard for GGUF-layout {@code [outDim, inDim]} weights (splits {@code inDim} evenly
     * across {@code worldSize} ranks; used for attention output projection and FFN down projection).
     */
    public static INDArray[] shardRowParallel(INDArray weight, int worldSize) {
        Objects.requireNonNull(weight, "weight");
        if (weight.rank() != 2 || worldSize <= 0) {
            throw new IllegalArgumentException("Row-parallel sharding requires a rank-2 weight and worldSize > 0");
        }
        long inDim = weight.size(1);
        if (inDim % worldSize != 0) {
            throw new IllegalArgumentException("inDim (" + inDim + ") must be divisible by worldSize (" + worldSize + ")");
        }
        long slice = inDim / worldSize;
        INDArray[] shards = new INDArray[worldSize];
        for (int r = 0; r < worldSize; r++) {
            shards[r] = weight.get(NDArrayIndex.all(), NDArrayIndex.interval(r * slice, (r + 1) * slice)).dup('c');
        }
        return shards;
    }

    /** Replicate a shared weight (embedding, norm) across {@code worldSize} ranks. */
    public static INDArray[] replicate(INDArray weight, int worldSize) {
        Objects.requireNonNull(weight, "weight");
        INDArray[] copies = new INDArray[worldSize];
        for (int r = 0; r < worldSize; r++) {
            copies[r] = weight.dup('c');
        }
        return copies;
    }

    /** Collective AllReduce-Sum across rank partial tensors (closes inputs when {@code closeInputs} is true). */
    public INDArray allReduceSum(INDArray[] rankPartials, boolean closeInputs) {
        if (rankPartials == null || rankPartials.length == 0) {
            throw new IllegalArgumentException("rankPartials must be non-empty");
        }
        collectiveCalls.incrementAndGet();
        INDArray acc = rankPartials[0].dup('c');
        try {
            for (int r = 1; r < rankPartials.length; r++) {
                acc.addi(rankPartials[r]);
            }
            return acc;
        } finally {
            if (closeInputs) {
                for (INDArray p : rankPartials) {
                    if (p != null && !p.wasClosed()) p.close();
                }
            }
        }
    }

    /** Collective AllGather along the last dimension (e.g., vocab-parallel logits). */
    public INDArray allGatherLastDim(INDArray[] rankShards, boolean closeInputs) {
        if (rankShards == null || rankShards.length == 0) {
            throw new IllegalArgumentException("rankShards must be non-empty");
        }
        collectiveCalls.incrementAndGet();
        try {
            int lastDim = rankShards[0].rank() - 1;
            return rankShards.length == 1
                    ? rankShards[0].dup('c')
                    : Nd4j.concat(lastDim, rankShards);
        } finally {
            if (closeInputs) {
                for (INDArray s : rankShards) {
                    if (s != null && !s.wasClosed()) s.close();
                }
            }
        }
    }

    /** Execute per-rank tasks in parallel on device-pinned rank executors and collect results in rank order. */
    public <T> List<T> executeOnAllRanks(List<Callable<T>> rankTasks) {
        if (rankTasks.size() != worldSize) {
            throw new IllegalArgumentException("Expected " + worldSize + " rank tasks, got " + rankTasks.size());
        }
        List<Future<T>> futures = new ArrayList<>(worldSize);
        for (int r = 0; r < worldSize; r++) {
            futures.add(rankExecutors[r].submit(rankTasks.get(r)));
        }
        List<T> results = new ArrayList<>(worldSize);
        for (int r = 0; r < worldSize; r++) {
            try {
                results.add(futures.get(r).get());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Interrupted waiting for tensor-parallel rank " + r, e);
            } catch (ExecutionException e) {
                Throwable cause = e.getCause();
                if (cause instanceof RuntimeException) {
                    throw (RuntimeException) cause;
                }
                throw new IllegalStateException("Tensor-parallel rank " + r + " failed", cause);
            }
        }
        return results;
    }

    public long getCollectiveCalls() {
        return collectiveCalls.get();
    }

    /**
     * {@link ContinuousBatchEngine.BatchStepBackend} wrapping {@code worldSize} sharded rank
     * backends (each owning its own per-rank KV caches), executing all ranks concurrently and
     * combining their outputs via {@link LogitAggregationMode}.
     */
    public TensorParallelStepBackend wrapRankBackends(
            List<ContinuousBatchEngine.BatchStepBackend> rankBackends,
            List<PagedKVCache[]> rankLayerCaches,
            LogitAggregationMode aggregationMode) {
        return new TensorParallelStepBackend(this, rankBackends, rankLayerCaches, aggregationMode);
    }

    public static final class TensorParallelStepBackend implements ContinuousBatchEngine.BatchStepBackend {
        private final TensorParallelBatchCoordinator coordinator;
        private final List<ContinuousBatchEngine.BatchStepBackend> rankBackends;
        private final List<PagedKVCache[]> rankLayerCaches;
        private final LogitAggregationMode aggregationMode;

        TensorParallelStepBackend(TensorParallelBatchCoordinator coordinator,
                                  List<ContinuousBatchEngine.BatchStepBackend> rankBackends,
                                  List<PagedKVCache[]> rankLayerCaches,
                                  LogitAggregationMode aggregationMode) {
            this.coordinator = Objects.requireNonNull(coordinator, "coordinator");
            this.rankBackends = new ArrayList<>(Objects.requireNonNull(rankBackends, "rankBackends"));
            this.rankLayerCaches = new ArrayList<>(Objects.requireNonNull(rankLayerCaches, "rankLayerCaches"));
            this.aggregationMode = Objects.requireNonNull(aggregationMode, "aggregationMode");
            if (this.rankBackends.size() != coordinator.getWorldSize()
                    || this.rankLayerCaches.size() != coordinator.getWorldSize()) {
                throw new IllegalArgumentException("Rank backends and rank KV caches must match worldSize="
                        + coordinator.getWorldSize());
            }
        }

        @Override
        public boolean supportsMixedPrefillDecode() {
            for (ContinuousBatchEngine.BatchStepBackend b : rankBackends) {
                if (!b.supportsMixedPrefillDecode()) {
                    return false;
                }
            }
            return true;
        }

        @Override
        public INDArray prefillChunk(int slotIdx, int[] chunkTokenIds, int startPosition, PagedKVCache[] layerCaches) {
            List<Callable<INDArray>> tasks = new ArrayList<>(rankBackends.size());
            for (int r = 0; r < rankBackends.size(); r++) {
                final int rank = r;
                tasks.add(() -> rankBackends.get(rank).prefillChunk(
                        slotIdx, chunkTokenIds, startPosition, rankLayerCaches.get(rank)));
            }
            List<INDArray> outputs = coordinator.executeOnAllRanks(tasks);
            syncCoordinatorCaches(slotIdx, chunkTokenIds.length, layerCaches);
            return aggregate(outputs);
        }

        @Override
        public INDArray decodeBatch(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                    int bucketBatchSize, PagedKVCache[] layerCaches) {
            List<Callable<INDArray>> tasks = new ArrayList<>(rankBackends.size());
            for (int r = 0; r < rankBackends.size(); r++) {
                final int rank = r;
                tasks.add(() -> rankBackends.get(rank).decodeBatch(
                        activeSlots, inputTokenIds, positions, bucketBatchSize, rankLayerCaches.get(rank)));
            }
            List<INDArray> outputs = coordinator.executeOnAllRanks(tasks);
            for (int slot : activeSlots) {
                syncCoordinatorCaches(slot, 1, layerCaches);
            }
            return aggregate(outputs);
        }

        @Override
        public INDArray mixedStep(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                  int bucketBatchSize, String[] adapterIds, PagedKVCache[] layerCaches) {
            List<Callable<INDArray>> tasks = new ArrayList<>(rankBackends.size());
            for (int r = 0; r < rankBackends.size(); r++) {
                final int rank = r;
                tasks.add(() -> rankBackends.get(rank).mixedStep(
                        activeSlots, inputTokenIds, positions, bucketBatchSize, adapterIds, rankLayerCaches.get(rank)));
            }
            List<INDArray> outputs = coordinator.executeOnAllRanks(tasks);
            for (int slot : activeSlots) {
                syncCoordinatorCaches(slot, 1, layerCaches);
            }
            return aggregate(outputs);
        }

        private void syncCoordinatorCaches(int slotIdx, int tokenDelta, PagedKVCache[] coordinatorCaches) {
            if (coordinatorCaches == null) {
                return;
            }
            for (PagedKVCache cache : coordinatorCaches) {
                if (cache != null) {
                    int target = cache.getSequenceLength(slotIdx) + tokenDelta;
                    cache.ensureBlocksAllocated(slotIdx, target);
                    cache.advanceSequenceLength(slotIdx, tokenDelta);
                }
            }
        }

        private INDArray aggregate(List<INDArray> rankOutputs) {
            INDArray[] arr = rankOutputs.toArray(new INDArray[0]);
            return aggregationMode == LogitAggregationMode.ALL_GATHER_VOCAB
                    ? coordinator.allGatherLastDim(arr, true)
                    : coordinator.allReduceSum(arr, true);
        }
    }

    @Override
    public void close() {
        for (ExecutorService exec : rankExecutors) {
            if (exec != null) {
                exec.shutdownNow();
            }
        }
    }
}
