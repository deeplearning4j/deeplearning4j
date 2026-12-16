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

import lombok.Builder;
import lombok.Getter;
import org.eclipse.deeplearning4j.llm.generation.kvcache.QuantizedPagedKVCache;
import org.nd4j.autodiff.samediff.execution.AutoFitAdmissionPlanner;
import org.nd4j.autodiff.samediff.execution.PipelinedDecodeFeedbackController;

/**
 * Configuration for {@link ContinuousBatchEngine} multi-stream serving.
 */
@Getter
@Builder(toBuilder = true)
public class ContinuousBatchConfig {

    /** Maximum number of concurrent generation streams (request slots). */
    @Builder.Default
    private final int maxStreams = 8;

    /** Maximum sequence length (prompt + generated tokens) per stream. */
    @Builder.Default
    private final int maxContextLength = 4096;

    /** Tokens per physical KV block in the shared paged pool. */
    @Builder.Default
    private final int blockSize = 64;

    /** Maximum prompt tokens prefilled per chunk before yielding to active decoders. */
    @Builder.Default
    private final int prefillChunkSize = 512;

    /** Maximum number of prefill chunks executed per scheduler tick. */
    @Builder.Default
    private final int maxPrefillChunksPerTick = 1;

    /**
     * Ascending batch-size buckets used to pad active decode streams into fixed shapes
     * so DSP plans and CUDA graphs remain captured across dynamic stream join/leave churn.
     */
    @Builder.Default
    private final int[] bucketBatchSizes = new int[]{1, 2, 4, 8, 16, 32};

    /**
     * Pipeline depth for {@link PipelinedDecodeFeedbackController} when driving multi-lane
     * decode steps ({@code 1} = synchronous; {@code > 1} = pipelined with KV rollback on overrun).
     */
    @Builder.Default
    private final int decodePipelineDepth = 1;

    /** Enable O(1) ref-counted zero-copy prefix block sharing across concurrent streams. */
    @Builder.Default
    private final boolean enablePrefixSharing = true;

    /**
     * Retain refCount-0 prefix blocks in an LRU eviction pool inside {@link PagedKVCache}
     * so sequential turns separated by idle gaps still get zero-copy TTFT cache hits.
     */
    @Builder.Default
    private final boolean enablePersistentPrefixCache = true;

    /**
     * Maximum waiting queue depth before rejecting new submissions with
     * {@link ContinuousBatchScheduler.QueueFullException} (HTTP 429). {@code 0} = unbounded.
     */
    @Builder.Default
    private final int maxQueueDepth = 0;

    /**
     * Enable KV-pressure preemption: when physical blocks run low, pause the lowest-priority
     * active stream, free/swap its blocks, and requeue it cleanly instead of failing with OOM.
     */
    @Builder.Default
    private final boolean enableKvPreemption = true;

    /**
     * Offload preempted streams' KV blocks to pinned host RAM via {@code KVCacheHostOffloader}
     * and swap them back in on resume instead of dropping and recomputing from token 0.
     */
    @Builder.Default
    private final boolean enableKvHostSwap = true;

    /**
     * Maximum host-swapped KV blocks retained per layer when {@link #enableKvHostSwap} is enabled
     * (0 = default {@code KVCacheHostOffloader.DEFAULT_MAX_HOST_BLOCKS}).
     */
    @Builder.Default
    private final int maxHostSwapBlocksPerLayer = 0;

    /**
     * Enable zero-VRAM prompt/history N-gram speculative drafting per active decode stream
     * (verified against the target model and rolled back cleanly on mismatch).
     */
    @Builder.Default
    private final boolean enableNgramSpeculation = false;

    /** N-gram window length used when {@link #enableNgramSpeculation} is enabled. */
    @Builder.Default
    private final int speculativeNgramSize = 3;

    /** Maximum speculative draft tokens proposed per decode step when speculation is enabled. */
    @Builder.Default
    private final int speculativeDraftTokens = 4;

    /**
     * Prefer co-batched prefill+decode steps via {@link ContinuousBatchEngine.BatchStepBackend#mixedStep}
     * when the active backend supports unified ragged prefill/decode execution.
     */
    @Builder.Default
    private final boolean enableCoBatchedPrefillDecode = true;

    /**
     * Optional quantized KV cache format (INT8, FP8_E4M3, FP8_E5M2, or INT4) for compressing
     * evicted persistent prefix blocks (2x-4x VRAM reduction) via native KVCacheQuantize/Dequantize.
     * {@code null} disables quantized cold prefix storage.
     */
    @Builder.Default
    private final QuantizedPagedKVCache.QuantFormat kvCacheQuantFormat = null;

    /**
     * Optional active-tier quantized KV cache format (INT8, FP8_E4M3, FP8_E5M2, or INT4).
     * When set, ALL active KV block pools reside in compact quantized storage (2x-4x lower active
     * KV VRAM) and only the active batch's referenced blocks are transiently materialized for
     * {@code PagedAttentionForward}. {@code null} keeps unquantized FP active KV pools.
     */
    @Builder.Default
    private final QuantizedPagedKVCache.QuantFormat activeKvQuantFormat = null;

    /**
     * Offload per-token streaming callback dispatch onto a dedicated FIFO daemon thread so step N+1
     * GPU decode launches without blocking on host detokenization/SSE callbacks.
     */
    @Builder.Default
    private final boolean enableAsyncDetokenization = false;

    /** Top-K candidate count evaluated by {@code ConstraintMasker} before full-vocab widening. */
    @Builder.Default
    private final int constraintEvalTopK = 64;

    /**
     * Enforce fail-closed pre-allocation memory admission via {@link AutoFitAdmissionPlanner}
     * before allocating the shared paged KV block pools.
     */
    @Builder.Default
    private final boolean failClosedMemoryAdmission = false;

    /** Optional override for available device memory bytes (0 = auto-detect). */
    @Builder.Default
    private final long availableMemoryBytesOverride = 0L;

    /** Headroom multiplier for paged KV block pool sizing. */
    @Builder.Default
    private final double poolHeadroomFactor = 1.25;

    /** RoPE frequency base for per-stream cos/sin computation. */
    @Builder.Default
    private final double ropeFreqBase = 10000.0;

    /** RoPE frequency scale for per-stream cos/sin computation. */
    @Builder.Default
    private final double ropeFreqScale = 1.0;

    /** Partial rotary dimensions (0 = full headDim). */
    @Builder.Default
    private final int ropeRotaryDims = 0;

    /** Select the smallest configured batch bucket {@code >= activeCount}, capped at {@code maxStreams}. */
    public int selectBucket(int activeCount) {
        int clamped = Math.max(1, Math.min(activeCount, maxStreams));
        if (bucketBatchSizes != null) {
            for (int b : bucketBatchSizes) {
                if (b >= clamped && b <= maxStreams) {
                    return b;
                }
            }
        }
        return maxStreams;
    }
}
