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

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.nd4j.autodiff.samediff.execution.AutoFitAdmissionPlanner;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.factory.Nd4j;

import java.lang.management.ManagementFactory;
import java.lang.management.OperatingSystemMXBean;
import java.lang.reflect.Method;

/**
 * Hardware- and model-aware runtime envelope planner for {@link GenerationPipeline}.
 *
 * <p>Computes the effective {@code maxKvCacheLength}, {@code maxPrefillLength}, and
 * {@code prefillChunkSize} from model geometry ({@link GenerationPipeline.ModelMetadata}),
 * KV cache representation, and available device/host memory while always honoring explicit
 * manual overrides.</p>
 */
@Slf4j
public final class GenerationRuntimeBudget {

    /** Standard DSP-cache-friendly KV cache capacity buckets (in tokens). */
    static final int[] KV_BUCKETS = new int[]{
            2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072
    };

    private static final long MIB = 1024L * 1024L;
    private static final long GIB = 1024L * MIB;
    private static final long RUNTIME_OVERHEAD_BYTES = 256L * MIB;
    private static final long MIN_SAFETY_RESERVE_BYTES = 512L * MIB;
    private static final long PRE_LOAD_MIN_RESERVE_BYTES = 1024L * MIB;
    private static final int DEFAULT_FALLBACK_DECLARED_CONTEXT = 32768;
    private static final int MIN_DECODE_HEADROOM = 256;
    private static final int MAX_DECODE_HEADROOM = 4096;
    private static final int WIDE_PREFILL_CHUNK_SIZE = 8192;
    private static final int MEDIUM_WIDE_CHUNK_SIZE = 4096;
    private static final int LARGE_CHUNK_SIZE = 2048;
    private static final int MEDIUM_CHUNK_SIZE = 1024;
    private static final int SMALL_CHUNK_SIZE = 512;
    private static final int TINY_CHUNK_SIZE = 256;
    private static final int[] AUTO_CHUNK_CANDIDATES = new int[]{
            LARGE_CHUNK_SIZE, MEDIUM_CHUNK_SIZE, SMALL_CHUNK_SIZE, TINY_CHUNK_SIZE
    };
    /**
     * Wide prefill chunk ladder used when NVMe SSD MoE expert streaming is active:
     * larger prefill batches amortize each SSD expert read across 4x more tokens
     * while still stepping down cleanly when activation scratch exceeds headroom.
     */
    private static final int[] SSD_OFFLOAD_WIDE_CHUNK_CANDIDATES = new int[]{
            WIDE_PREFILL_CHUNK_SIZE, MEDIUM_WIDE_CHUNK_SIZE,
            LARGE_CHUNK_SIZE, MEDIUM_CHUNK_SIZE, SMALL_CHUNK_SIZE, TINY_CHUNK_SIZE
    };
    private static final int PREFERRED_LARGE_CHUNK_MIN_KV = 16384;

    private GenerationRuntimeBudget() {
    }

    /** How the runtime envelope was determined. */
    public enum SizingMode {
        /** Automatically derived from model geometry and available memory. */
        AUTO,
        /** One or more envelope bounds were explicitly requested by caller/config. */
        MANUAL,
        /** Variable-shape / unbounded mode (no fixed-buffer prefill or KV ceiling configured). */
        UNBOUNDED
    }

    /**
     * Immutable runtime sizing envelope resolved for a {@link GenerationPipeline}.
     */
    public static final class RuntimeEnvelope {
        private final int declaredContextLength;
        private final int maxPrefillLength;
        private final int maxKvCacheLength;
        private final int prefillChunkSize;
        private final long estimatedWeightBytes;
        private final long estimatedKvBytes;
        private final long estimatedPrefillActivationBytes;
        private final long availableMemoryBytes;
        private final SizingMode sizingMode;
        private final String summary;
        private final AutoFitAdmissionPlanner.AdmissionReceipt admissionReceipt;

        public RuntimeEnvelope(
                int declaredContextLength,
                int maxPrefillLength,
                int maxKvCacheLength,
                int prefillChunkSize,
                long estimatedWeightBytes,
                long estimatedKvBytes,
                long estimatedPrefillActivationBytes,
                long availableMemoryBytes,
                SizingMode sizingMode,
                String summary) {
            this(declaredContextLength, maxPrefillLength, maxKvCacheLength, prefillChunkSize,
                    estimatedWeightBytes, estimatedKvBytes, estimatedPrefillActivationBytes,
                    availableMemoryBytes, sizingMode, summary, null);
        }

        public RuntimeEnvelope(
                int declaredContextLength,
                int maxPrefillLength,
                int maxKvCacheLength,
                int prefillChunkSize,
                long estimatedWeightBytes,
                long estimatedKvBytes,
                long estimatedPrefillActivationBytes,
                long availableMemoryBytes,
                SizingMode sizingMode,
                String summary,
                AutoFitAdmissionPlanner.AdmissionReceipt admissionReceipt) {
            this.declaredContextLength = Math.max(0, declaredContextLength);
            this.maxPrefillLength = Math.max(0, maxPrefillLength);
            this.maxKvCacheLength = Math.max(0, maxKvCacheLength);
            this.prefillChunkSize = Math.max(0, prefillChunkSize);
            this.estimatedWeightBytes = Math.max(0L, estimatedWeightBytes);
            this.estimatedKvBytes = Math.max(0L, estimatedKvBytes);
            this.estimatedPrefillActivationBytes = Math.max(0L, estimatedPrefillActivationBytes);
            this.availableMemoryBytes = Math.max(0L, availableMemoryBytes);
            this.sizingMode = sizingMode == null ? SizingMode.UNBOUNDED : sizingMode;
            this.summary = summary == null ? "" : summary;
            this.admissionReceipt = admissionReceipt;
        }

        /** Pre-allocation auto-fit admission receipt computed by {@link AutoFitAdmissionPlanner}. */
        public AutoFitAdmissionPlanner.AdmissionReceipt getAdmissionReceipt() {
            return admissionReceipt;
        }

        public int getDeclaredContextLength() {
            return declaredContextLength;
        }

        public int getMaxPrefillLength() {
            return maxPrefillLength;
        }

        public int getMaxKvCacheLength() {
            return maxKvCacheLength;
        }

        public int getPrefillChunkSize() {
            return prefillChunkSize;
        }

        public long getEstimatedWeightBytes() {
            return estimatedWeightBytes;
        }

        public long getEstimatedKvBytes() {
            return estimatedKvBytes;
        }

        public long getEstimatedPrefillActivationBytes() {
            return estimatedPrefillActivationBytes;
        }

        public long getAvailableMemoryBytes() {
            return availableMemoryBytes;
        }

        public SizingMode getSizingMode() {
            return sizingMode;
        }

        public String getSummary() {
            return summary;
        }

        /** Estimated working memory for KV cache + prefill activations (excluding weights). */
        public long estimatedWorkingMemoryBytes() {
            return estimatedKvBytes + estimatedPrefillActivationBytes;
        }

        /** Estimated total memory including model weights, KV cache, and prefill activations. */
        public long estimatedTotalMemoryBytes() {
            return estimatedWeightBytes + estimatedKvBytes + estimatedPrefillActivationBytes;
        }

        /**
         * Effective maximum prompt input length enforced at prefill admission.
         * Prefers {@code maxPrefillLength}, falls back to {@code maxKvCacheLength - 1},
         * then {@code declaredContextLength}.
         */
        public int effectiveInputCeiling() {
            if (maxPrefillLength > 0) {
                return maxPrefillLength;
            }
            if (maxKvCacheLength > 1) {
                return maxKvCacheLength - 1;
            }
            return declaredContextLength;
        }

        @Override
        public String toString() {
            return summary;
        }
    }

    /**
     * Plan a runtime envelope using live device/host memory detection (post-model-load:
     * weights are already resident in memory when called from {@link GenerationPipeline#create}).
     */
    public static RuntimeEnvelope planForLoadedPipeline(
            GenerationPipeline.ModelMetadata metadata,
            KvCacheStrategy kvStrategy,
            int kvQuantFormat,
            int turboQuantBits,
            int requestedMaxPrefill,
            int requestedMaxKv,
            int requestedPrefillChunk,
            boolean autoSize) {
        return planForLoadedPipeline(
                metadata, kvStrategy, kvQuantFormat, turboQuantBits,
                requestedMaxPrefill, requestedMaxKv, requestedPrefillChunk,
                autoSize, false, WIDE_PREFILL_CHUNK_SIZE);
    }

    /**
     * Plan a runtime envelope using live device/host memory detection with optional wide-prefill
     * chunk amortization for NVMe SSD MoE expert streaming.
     */
    public static RuntimeEnvelope planForLoadedPipeline(
            GenerationPipeline.ModelMetadata metadata,
            KvCacheStrategy kvStrategy,
            int kvQuantFormat,
            int turboQuantBits,
            int requestedMaxPrefill,
            int requestedMaxKv,
            int requestedPrefillChunk,
            boolean autoSize,
            boolean ssdExpertOffloadWidePrefill,
            int widePrefillMaxChunk) {
        long availableBytes = detectPostLoadAvailableMemoryBytes();
        return plan(
                metadata,
                kvStrategy,
                kvQuantFormat,
                turboQuantBits,
                availableBytes,
                false,
                requestedMaxPrefill,
                requestedMaxKv,
                requestedPrefillChunk,
                autoSize,
                ssdExpertOffloadWidePrefill,
                widePrefillMaxChunk);
    }

    /**
     * Plan a runtime envelope before model weights are loaded (e.g., CLI/UI preview or pre-flight sizing).
     */
    public static RuntimeEnvelope planBeforeModelLoad(
            GenerationPipeline.ModelMetadata metadata,
            KvCacheStrategy kvStrategy,
            int kvQuantFormat,
            int turboQuantBits,
            long totalAvailableMemoryBytes,
            int requestedMaxPrefill,
            int requestedMaxKv,
            int requestedPrefillChunk,
            boolean autoSize) {
        long mem = totalAvailableMemoryBytes > 0 ? totalAvailableMemoryBytes : detectTotalHostOrDeviceMemoryBytes();
        return plan(
                metadata,
                kvStrategy,
                kvQuantFormat,
                turboQuantBits,
                mem,
                true,
                requestedMaxPrefill,
                requestedMaxKv,
                requestedPrefillChunk,
                autoSize);
    }

    /**
     * Deterministic runtime envelope planner.
     *
     * @param metadata                  model geometry metadata (may be empty)
     * @param kvStrategy                active KV cache strategy
     * @param kvQuantFormat             KV quantization format (when strategy is QUANTIZED)
     * @param turboQuantBits            TurboQuant bit width (when strategy is TURBOQUANT)
     * @param availableMemoryBytes      available device/host bytes
     * @param availableIncludesWeights  true if model weights must be subtracted from {@code availableMemoryBytes};
     *                                  false if {@code availableMemoryBytes} is already post-load free memory
     * @param requestedMaxPrefill       caller-requested maxPrefillLength (0 = unspecified)
     * @param requestedMaxKv            caller-requested maxKvCacheLength (0 = unspecified)
     * @param requestedPrefillChunk     caller-requested prefillChunkSize (0 = unspecified)
     * @param autoSize                  whether automatic envelope sizing is enabled
     */
    public static RuntimeEnvelope plan(
            GenerationPipeline.ModelMetadata metadata,
            KvCacheStrategy kvStrategy,
            int kvQuantFormat,
            int turboQuantBits,
            long availableMemoryBytes,
            boolean availableIncludesWeights,
            int requestedMaxPrefill,
            int requestedMaxKv,
            int requestedPrefillChunk,
            boolean autoSize) {
        return plan(
                metadata, kvStrategy, kvQuantFormat, turboQuantBits,
                availableMemoryBytes, availableIncludesWeights,
                requestedMaxPrefill, requestedMaxKv, requestedPrefillChunk,
                autoSize, false, WIDE_PREFILL_CHUNK_SIZE);
    }

    /**
     * Deterministic runtime envelope planner with optional wide-prefill chunk ladder for
     * SSD-offloaded MoE models.
     */
    public static RuntimeEnvelope plan(
            GenerationPipeline.ModelMetadata metadata,
            KvCacheStrategy kvStrategy,
            int kvQuantFormat,
            int turboQuantBits,
            long availableMemoryBytes,
            boolean availableIncludesWeights,
            int requestedMaxPrefill,
            int requestedMaxKv,
            int requestedPrefillChunk,
            boolean autoSize,
            boolean ssdExpertOffloadWidePrefill,
            int widePrefillMaxChunk) {
        GenerationPipeline.ModelMetadata meta = metadata == null ? GenerationPipeline.ModelMetadata.empty() : metadata;
        KvCacheStrategy strategy = kvStrategy == null ? KvCacheStrategy.STATIC : kvStrategy;
        int declaredCtx = Math.max(0, meta.getContextLength());
        long weightBytes = Math.max(0L, meta.getModelBytes());
        long kvBytesPerToken = estimateKvBytesPerToken(meta, strategy, kvQuantFormat, turboQuantBits);

        int reqPrefill = Math.max(0, requestedMaxPrefill);
        int reqKv = Math.max(0, requestedMaxKv);
        int reqChunk = Math.max(0, requestedPrefillChunk);
        boolean hasManualRequest = reqPrefill > 0 || reqKv > 0 || reqChunk > 0;

        if (!autoSize && !hasManualRequest) {
            int estTokens = declaredCtx > 0 ? declaredCtx : 0;
            long kvEst = estTokens > 0 ? safeMul(kvBytesPerToken, estTokens) : 0L;
            String summary = formatSummary(SizingMode.UNBOUNDED, declaredCtx, 0, 0, 0, weightBytes, kvEst, 0L, availableMemoryBytes);
            AutoFitAdmissionPlanner.AdmissionReceipt receipt = evaluateAdmission(
                    meta, strategy, kvQuantFormat, turboQuantBits,
                    availableMemoryBytes, availableIncludesWeights,
                    0, 0L, 1, 0L);
            return new RuntimeEnvelope(
                    declaredCtx, 0, 0, 0,
                    weightBytes, kvEst, 0L, availableMemoryBytes,
                    SizingMode.UNBOUNDED, summary, receipt);
        }

        long usableRuntimeBytes = computeUsableRuntimeBytes(availableMemoryBytes, weightBytes, availableIncludesWeights);

        if (!autoSize) {
            // Preserve legacy non-auto manual behavior while reporting accurate memory estimates.
            int effPrefill = reqPrefill;
            int effKv = reqKv;
            if (effPrefill > 0 && effKv > 0 && effKv <= effPrefill) {
                effKv = effPrefill + MIN_DECODE_HEADROOM;
            }
            int effChunk = clampChunkSize(reqChunk, effPrefill, effKv, strategy);
            int kvForEstimate = effKv > 0 ? effKv : (effPrefill > 0 ? effPrefill + 1024 : declaredCtx);
            int stepLen = effChunk > 0 ? effChunk : (effPrefill > 0 ? effPrefill : Math.min(2048, kvForEstimate));
            long kvBytes = kvForEstimate > 0 ? safeMul(kvBytesPerToken, kvForEstimate) : 0L;
            long actBytes = stepLen > 0 ? estimatePrefillActivationBytes(meta, stepLen, Math.max(kvForEstimate, stepLen)) : 0L;
            String summary = formatSummary(SizingMode.MANUAL, declaredCtx, effPrefill, effKv, effChunk,
                    weightBytes, kvBytes, actBytes, availableMemoryBytes);
            AutoFitAdmissionPlanner.AdmissionReceipt receipt = evaluateAdmission(
                    meta, strategy, kvQuantFormat, turboQuantBits,
                    availableMemoryBytes, availableIncludesWeights,
                    effKv, 0L, 1, actBytes);
            return new RuntimeEnvelope(
                    declaredCtx, effPrefill, effKv, effChunk,
                    weightBytes, kvBytes, actBytes, availableMemoryBytes,
                    SizingMode.MANUAL, summary, receipt);
        }

        // Auto-sizing active (with optional partial or full manual overrides).
        int upperCap = declaredCtx > 0 ? declaredCtx : DEFAULT_FALLBACK_DECLARED_CONTEXT;

        if (reqKv > 0) {
            int effKv = reqKv;
            int effPrefill;
            if (reqPrefill > 0) {
                effPrefill = reqPrefill;
                if (effKv <= effPrefill) {
                    effKv = effPrefill + MIN_DECODE_HEADROOM;
                }
            } else {
                effPrefill = Math.max(Math.min(512, effKv - 1), effKv - decodeHeadroomFor(effKv));
            }
            int effChunk = resolveAutoOrRequestedChunk(reqChunk, effPrefill, effKv, strategy);
            int stepLen = effChunk > 0 ? effChunk : effPrefill;
            long kvBytes = safeMul(kvBytesPerToken, effKv);
            long actBytes = estimatePrefillActivationBytes(meta, stepLen, effKv);
            String summary = formatSummary(SizingMode.MANUAL, declaredCtx, effPrefill, effKv, effChunk,
                    weightBytes, kvBytes, actBytes, availableMemoryBytes);
            AutoFitAdmissionPlanner.AdmissionReceipt receipt = evaluateAdmission(
                    meta, strategy, kvQuantFormat, turboQuantBits,
                    availableMemoryBytes, availableIncludesWeights,
                    effKv, 0L, 1, actBytes);
            return new RuntimeEnvelope(
                    declaredCtx, effPrefill, effKv, effChunk,
                    weightBytes, kvBytes, actBytes, availableMemoryBytes,
                    SizingMode.MANUAL, summary, receipt);
        }

        if (reqPrefill > 0) {
            int minRequiredKv = reqPrefill + decodeHeadroomFor(reqPrefill + MIN_DECODE_HEADROOM);
            int effKv = pickFittingKvAtLeast(minRequiredKv, Math.max(upperCap, minRequiredKv),
                    reqPrefill, reqChunk, meta, strategy, kvBytesPerToken, usableRuntimeBytes);
            if (effKv <= reqPrefill) {
                effKv = reqPrefill + MIN_DECODE_HEADROOM;
            }
            int effChunk = resolveAutoOrRequestedChunk(reqChunk, reqPrefill, effKv, strategy);
            int stepLen = effChunk > 0 ? effChunk : reqPrefill;
            long kvBytes = safeMul(kvBytesPerToken, effKv);
            long actBytes = estimatePrefillActivationBytes(meta, stepLen, effKv);
            String summary = formatSummary(SizingMode.MANUAL, declaredCtx, reqPrefill, effKv, effChunk,
                    weightBytes, kvBytes, actBytes, availableMemoryBytes);
            AutoFitAdmissionPlanner.AdmissionReceipt receipt = evaluateAdmission(
                    meta, strategy, kvQuantFormat, turboQuantBits,
                    availableMemoryBytes, availableIncludesWeights,
                    effKv, 0L, 1, actBytes);
            return new RuntimeEnvelope(
                    declaredCtx, reqPrefill, effKv, effChunk,
                    weightBytes, kvBytes, actBytes, availableMemoryBytes,
                    SizingMode.MANUAL, summary, receipt);
        }

        // Pure AUTO mode (optionally with an explicit prefillChunkSize override).
        SizingMode mode = reqChunk > 0 ? SizingMode.MANUAL : SizingMode.AUTO;
        int autoUpperCap = (meta.getAutoMaxKvCap() > 0)
                ? Math.min(upperCap, meta.getAutoMaxKvCap()) : upperCap;
        int chosenKv = 0;
        int chosenPrefill = 0;
        int chosenChunk = 0;
        long chosenKvBytes = 0L;
        long chosenActBytes = 0L;

        int[] candidates = candidateBucketsForCap(autoUpperCap);
        if (reqChunk == 0 && supportsChunkedPrefill(strategy)) {
            // Prefer the largest prefill chunk that still admits a full multi-10k KV window;
            // on deep / wide-head models (e.g. 60-layer 31B with headDim=512), automatically step
            // prefillChunkSize down (2048 -> 1024 -> 512 -> 256) so per-layer DSP prefill slot
            // allocations stay well inside device memory instead of OOMing mid-prefill.
            int minPreferredKv = Math.min(autoUpperCap, PREFERRED_LARGE_CHUNK_MIN_KV);
            int[] chunkLadder = ssdExpertOffloadWidePrefill ? SSD_OFFLOAD_WIDE_CHUNK_CANDIDATES : AUTO_CHUNK_CANDIDATES;
            int maxAllowedWide = widePrefillMaxChunk > 0 ? widePrefillMaxChunk : WIDE_PREFILL_CHUNK_SIZE;
            for (int chunkCandidate : chunkLadder) {
                if (ssdExpertOffloadWidePrefill && chunkCandidate > maxAllowedWide) {
                    continue;
                }
                for (int i = candidates.length - 1; i >= 0; i--) {
                    int kv = candidates[i];
                    int prefill = Math.max(Math.min(512, kv - 1), kv - decodeHeadroomFor(kv));
                    int chunk = ssdExpertOffloadWidePrefill
                            ? resolveWideAutoChunkWithCap(chunkCandidate, prefill, kv, strategy)
                            : resolveAutoChunkWithCap(chunkCandidate, prefill, kv, strategy);
                    int stepLen = chunk > 0 ? chunk : prefill;
                    long kvBytes = safeMul(kvBytesPerToken, kv);
                    long actBytes = estimatePrefillActivationBytes(meta, stepLen, kv);
                    long needed = safeAdd(safeAdd(kvBytes, actBytes), RUNTIME_OVERHEAD_BYTES);
                    if (usableRuntimeBytes <= 0 || needed <= usableRuntimeBytes) {
                        if (kv > chosenKv) {
                            chosenKv = kv;
                            chosenPrefill = prefill;
                            chosenChunk = chunk;
                            chosenKvBytes = kvBytes;
                            chosenActBytes = actBytes;
                        }
                        break;
                    }
                }
                if (chosenKv >= minPreferredKv) {
                    break;
                }
            }
        } else {
            for (int i = candidates.length - 1; i >= 0; i--) {
                int kv = candidates[i];
                int prefill = Math.max(Math.min(512, kv - 1), kv - decodeHeadroomFor(kv));
                int chunk = resolveAutoOrRequestedChunk(reqChunk, prefill, kv, strategy);
                int stepLen = chunk > 0 ? chunk : prefill;
                long kvBytes = safeMul(kvBytesPerToken, kv);
                long actBytes = estimatePrefillActivationBytes(meta, stepLen, kv);
                long needed = safeAdd(safeAdd(kvBytes, actBytes), RUNTIME_OVERHEAD_BYTES);
                if (usableRuntimeBytes <= 0 || needed <= usableRuntimeBytes) {
                    chosenKv = kv;
                    chosenPrefill = prefill;
                    chosenChunk = chunk;
                    chosenKvBytes = kvBytes;
                    chosenActBytes = actBytes;
                    break;
                }
            }
        }

        if (chosenKv <= 0) {
            // Even the smallest bucket exceeded the budget — select the tightest safe floor.
            chosenKv = Math.min(upperCap, KV_BUCKETS[0]);
            if (chosenKv < 512) {
                chosenKv = Math.max(64, upperCap);
            }
            chosenPrefill = Math.max(Math.min(512, chosenKv - 1), chosenKv - decodeHeadroomFor(chosenKv));
            chosenChunk = resolveAutoOrRequestedChunk(
                    reqChunk > 0 ? reqChunk : (supportsChunkedPrefill(strategy) && chosenPrefill > TINY_CHUNK_SIZE ? TINY_CHUNK_SIZE : 0),
                    chosenPrefill, chosenKv, strategy);
            int stepLen = chosenChunk > 0 ? chosenChunk : chosenPrefill;
            chosenKvBytes = safeMul(kvBytesPerToken, chosenKv);
            chosenActBytes = estimatePrefillActivationBytes(meta, stepLen, chosenKv);
        }

        String summary = formatSummary(mode, declaredCtx, chosenPrefill, chosenKv, chosenChunk,
                weightBytes, chosenKvBytes, chosenActBytes, availableMemoryBytes);
        AutoFitAdmissionPlanner.AdmissionReceipt receipt = evaluateAdmission(
                meta, strategy, kvQuantFormat, turboQuantBits,
                availableMemoryBytes, availableIncludesWeights,
                0, 0L, 1, chosenActBytes);
        return new RuntimeEnvelope(
                declaredCtx, chosenPrefill, chosenKv, chosenChunk,
                weightBytes, chosenKvBytes, chosenActBytes, availableMemoryBytes,
                mode, summary, receipt);
    }

    /**
     * Evaluate fail-closed pre-allocation memory admission via {@link AutoFitAdmissionPlanner}.
     *
     * <p>Prices weights (when {@code availableIncludesWeights}), KV cache per token,
     * hybrid recurrent state, prefill activation scratch, optional prompt-prefix cache,
     * and runtime reserve against {@code availableMemoryBytes}.</p>
     */
    public static AutoFitAdmissionPlanner.AdmissionReceipt evaluateAdmission(
            GenerationPipeline.ModelMetadata metadata,
            KvCacheStrategy kvStrategy,
            int kvQuantFormat,
            int turboQuantBits,
            long availableMemoryBytes,
            boolean availableIncludesWeights,
            int fixedContextTokens,
            long promptCacheBytes,
            int parallelStreams,
            long executionScratchBytes) {
        GenerationPipeline.ModelMetadata meta = metadata == null ? GenerationPipeline.ModelMetadata.empty() : metadata;
        KvCacheStrategy strategy = kvStrategy == null ? KvCacheStrategy.STATIC : kvStrategy;
        int declaredCtx = Math.max(0, meta.getContextLength());
        int upperCap = declaredCtx > 0 ? declaredCtx : DEFAULT_FALLBACK_DECLARED_CONTEXT;

        long weightBytes = availableIncludesWeights ? Math.max(0L, meta.getModelBytes()) : 0L;
        long kvPerToken = estimateKvBytesPerToken(meta, strategy, kvQuantFormat, turboQuantBits);
        long recurrentBytes = estimateRecurrentStateBytes(meta);
        long scratch = Math.max(0L, executionScratchBytes);
        long reserve = safeAdd(
                availableIncludesWeights ? PRE_LOAD_MIN_RESERVE_BYTES : MIN_SAFETY_RESERVE_BYTES,
                RUNTIME_OVERHEAD_BYTES);

        AutoFitAdmissionPlanner.CostProfile profile = new AutoFitAdmissionPlanner.CostProfile(
                "GenerationPipeline",
                weightBytes,
                kvPerToken,
                recurrentBytes,
                scratch,
                reserve,
                null);

        int[] ascBuckets = candidateBucketsForCap(upperCap);
        int[] descBuckets = new int[ascBuckets.length];
        for (int i = 0; i < ascBuckets.length; i++) {
            descBuckets[i] = ascBuckets[ascBuckets.length - 1 - i];
        }
        int streams = Math.max(1, parallelStreams);
        long promptBytes = Math.max(0L, promptCacheBytes);
        AutoFitAdmissionPlanner.FitRequest request = new AutoFitAdmissionPlanner.FitRequest(
                availableMemoryBytes,
                fixedContextTokens > 0 ? fixedContextTokens : null,
                streams,
                promptBytes > 0L ? promptBytes : null,
                descBuckets,
                new int[]{streams},
                0L);
        return AutoFitAdmissionPlanner.plan(profile, request);
    }

    /**
     * Estimate per-stream recurrent state memory (GDN / SSM / conv state) for hybrid models.
     */
    static long estimateRecurrentStateBytes(GenerationPipeline.ModelMetadata meta) {
        if (meta == null) {
            return 0L;
        }
        int totalLayers = Math.max(0, meta.getNumLayers());
        int attnLayers = Math.max(0, meta.getAttentionLayers());
        int recurrentLayers = Math.max(0, totalLayers - attnLayers);
        if (recurrentLayers == 0) {
            return 0L;
        }
        long hidden = meta.getHiddenSize() > 0 ? meta.getHiddenSize() : 4096L;
        long headDim = meta.getHeadDim() > 0 ? meta.getHeadDim() : 128L;
        // Recurrent state matrix [heads, headDim, headDim] + conv window per recurrent layer in FP32
        return safeMul(safeMul(recurrentLayers, hidden), safeMul(headDim, 4L));
    }

    /**
     * Estimate KV cache memory in bytes per cached token across all attention layers (K + V).
     */
    public static long estimateKvBytesPerToken(
            GenerationPipeline.ModelMetadata meta,
            KvCacheStrategy strategy,
            int kvQuantFormat,
            int turboQuantBits) {
        int attentionLayers = meta != null && meta.getAttentionLayers() > 0
                ? meta.getAttentionLayers()
                : (meta != null && meta.getNumLayers() > 0 ? meta.getNumLayers() : 32);
        int kvHeads = meta != null && meta.getNumKvHeads() > 0 ? meta.getNumKvHeads() : 8;
        int headDim = meta != null && meta.getHeadDim() > 0 ? meta.getHeadDim() : 128;
        int baseElemBytes = meta != null && meta.getKvElementBytes() > 0 ? meta.getKvElementBytes() : 2;

        double bytesPerElem;
        if (strategy == KvCacheStrategy.TURBOQUANT) {
            int bits = Math.max(2, Math.min(8, turboQuantBits > 0 ? turboQuantBits : 3));
            bytesPerElem = (bits / 8.0) + 0.125;
        } else if (strategy == KvCacheStrategy.QUANTIZED && kvQuantFormat > 0) {
            bytesPerElem = (kvQuantFormat == 4) ? 0.625 : 1.125;
        } else {
            bytesPerElem = baseElemBytes;
        }
        double totalKvChannels = (meta != null && meta.getTotalKvChannels() > 0L)
                ? (double) meta.getTotalKvChannels()
                : (double) attentionLayers * kvHeads * headDim;
        double total = 2.0 * totalKvChannels * bytesPerElem;
        return Math.max(1024L, Math.round(total));
    }

    /**
     * Estimate peak prefill activation &amp; mask workspace bytes for a prefill step of length {@code stepLen}
     * against a KV cache of length {@code kvLen}.
     */
    public static long estimatePrefillActivationBytes(
            GenerationPipeline.ModelMetadata meta, int stepLen, int kvLen) {
        if (stepLen <= 0) {
            return 0L;
        }
        int layers = meta != null && meta.getNumLayers() > 0
                ? meta.getNumLayers()
                : (meta != null && meta.getAttentionLayers() > 0 ? meta.getAttentionLayers() : 32);
        int attnLayers = meta != null && meta.getAttentionLayers() > 0
                ? meta.getAttentionLayers() : layers;
        long hidden = meta != null && meta.getHiddenSize() > 0 ? meta.getHiddenSize() : 4096L;
        long kvHeads = meta != null && meta.getNumKvHeads() > 0 ? meta.getNumKvHeads() : 8L;
        long headDim = meta != null && meta.getHeadDim() > 0 ? meta.getHeadDim() : 128L;
        // DynamicShapePlan reuses aliased activation buffers across layers via liveness pooling;
        // 16 B per hidden + 16 B per KV channel across attention layers per step token keeps a
        // ~2.5x-5x safety margin above measured peak poolReserved across 48-64L models without
        // forcing deep 31B models down to 1024-token chunks when plenty of unified/device RAM is free.
        long hiddenActPerToken = safeMul(layers, safeMul(hidden, 16L));
        long kvActPerToken = (meta != null && meta.getTotalKvChannels() > 0L)
                ? safeMul(meta.getTotalKvChannels(), 16L)
                : safeMul(attnLayers, safeMul(safeMul(kvHeads, headDim), 16L));
        long mlpAndNormScratch = safeMul(stepLen, safeAdd(hiddenActPerToken, kvActPerToken));
        // Causal mask + attention scratch for [stepLen, kvLen]
        long maskAndAttnScratch = safeMul(safeMul(stepLen, Math.max(stepLen, kvLen)), 4L);
        return safeAdd(mlpAndNormScratch, maskAndAttnScratch);
    }

    /**
     * Detect available free memory for KV + prefill activations AFTER model weights are loaded.
     */
    public static long detectPostLoadAvailableMemoryBytes() {
        try {
            if (Nd4j.getBackendDeviceType().isGpu()) {
                DeviceMemoryManager mgr = DeviceMemoryManager.getInstance();
                int deviceId = mgr.getCurrentDeviceId();
                long free = mgr.getPoolAwareFreeMemory(deviceId);
                if (free > 0) {
                    return free;
                }
                if (mgr.getDefaultDevice() != null && mgr.getDefaultDevice().getTotalMemory() > 0) {
                    return mgr.getDefaultDevice().getTotalMemory() / 2;
                }
            }
        } catch (Throwable t) {
            log.debug("GPU memory detection unavailable during runtime sizing: {}", t.getMessage());
        }
        return detectHostAvailableMemoryBytes();
    }

    /**
     * Detect total device (GPU) or host (CPU) memory bytes before model weights are loaded.
     */
    public static long detectTotalHostOrDeviceMemoryBytes() {
        try {
            if (Nd4j.getBackendDeviceType().isGpu()) {
                DeviceMemoryManager mgr = DeviceMemoryManager.getInstance();
                int deviceId = mgr.getCurrentDeviceId();
                long free = mgr.getPoolAwareFreeMemory(deviceId);
                if (free > 0) {
                    return free;
                }
                if (mgr.getDefaultDevice() != null && mgr.getDefaultDevice().getTotalMemory() > 0) {
                    return mgr.getDefaultDevice().getTotalMemory();
                }
            }
        } catch (Throwable t) {
            log.debug("GPU total memory detection unavailable: {}", t.getMessage());
        }
        return detectHostAvailableMemoryBytes();
    }

    private static long detectHostAvailableMemoryBytes() {
        long javacppCap = parseByteProperty(System.getProperty("org.bytedeco.javacpp.maxphysicalbytes"));
        if (javacppCap <= 0) {
            javacppCap = parseByteProperty(System.getProperty("org.bytedeco.javacpp.maxbytes"));
        }
        long osFree = queryOsMemoryBytes("getFreeMemorySize", "getFreePhysicalMemorySize");
        long osTotal = queryOsMemoryBytes("getTotalMemorySize", "getTotalPhysicalMemorySize");
        long hostCandidate = osFree > 0 ? osFree : (osTotal > 0 ? osTotal / 2 : 0L);
        if (javacppCap > 0 && hostCandidate > 0) {
            return Math.min(javacppCap, hostCandidate);
        }
        if (javacppCap > 0) {
            return javacppCap;
        }
        if (hostCandidate > 0) {
            return hostCandidate;
        }
        return 8L * GIB;
    }

    private static long queryOsMemoryBytes(String primaryMethod, String fallbackMethod) {
        try {
            OperatingSystemMXBean bean = ManagementFactory.getOperatingSystemMXBean();
            for (String methodName : new String[]{primaryMethod, fallbackMethod}) {
                try {
                    Method m = bean.getClass().getMethod(methodName);
                    m.setAccessible(true);
                    Object result = m.invoke(bean);
                    if (result instanceof Number) {
                        long v = ((Number) result).longValue();
                        if (v > 0) {
                            return v;
                        }
                    }
                } catch (NoSuchMethodException ignored) {
                    // try next
                }
            }
        } catch (Throwable ignored) {
            // fall through
        }
        return 0L;
    }

    static long parseByteProperty(String raw) {
        if (raw == null) {
            return 0L;
        }
        String s = raw.trim().toUpperCase();
        if (s.isEmpty()) {
            return 0L;
        }
        long mult = 1L;
        if (s.endsWith("G") || s.endsWith("GB") || s.endsWith("GIB")) {
            mult = GIB;
            s = s.replaceAll("(GIB|GB|G)$", "");
        } else if (s.endsWith("M") || s.endsWith("MB") || s.endsWith("MIB")) {
            mult = MIB;
            s = s.replaceAll("(MIB|MB|M)$", "");
        } else if (s.endsWith("K") || s.endsWith("KB") || s.endsWith("KIB")) {
            mult = 1024L;
            s = s.replaceAll("(KIB|KB|K)$", "");
        }
        try {
            long value = Long.parseLong(s.trim());
            return value > 0 ? safeMul(value, mult) : 0L;
        } catch (NumberFormatException e) {
            return 0L;
        }
    }

    private static long computeUsableRuntimeBytes(
            long availableMemoryBytes, long weightBytes, boolean availableIncludesWeights) {
        if (availableMemoryBytes <= 0) {
            return 0L;
        }
        long afterWeights = availableIncludesWeights
                ? Math.max(0L, availableMemoryBytes - weightBytes)
                : availableMemoryBytes;
        long reserveFloor = availableIncludesWeights ? PRE_LOAD_MIN_RESERVE_BYTES : MIN_SAFETY_RESERVE_BYTES;
        long reserve = Math.max(reserveFloor, afterWeights / 5L);
        return Math.max(0L, afterWeights - reserve);
    }

    private static int decodeHeadroomFor(int kvLen) {
        if (kvLen <= 512) {
            return Math.max(64, kvLen / 4);
        }
        int quarter = kvLen / 4;
        return Math.max(MIN_DECODE_HEADROOM, Math.min(MAX_DECODE_HEADROOM, quarter));
    }

    private static boolean supportsChunkedPrefill(KvCacheStrategy strategy) {
        return strategy == KvCacheStrategy.STATIC || strategy == KvCacheStrategy.QUANTIZED;
    }

    private static int resolveAutoOrRequestedChunk(
            int requestedChunk, int maxPrefill, int maxKv, KvCacheStrategy strategy) {
        if (requestedChunk > 0) {
            return clampChunkSize(requestedChunk, maxPrefill, maxKv, strategy);
        }
        if (!supportsChunkedPrefill(strategy)) {
            return 0;
        }
        if (maxKv >= 8192 && maxPrefill > LARGE_CHUNK_SIZE) {
            return LARGE_CHUNK_SIZE;
        }
        if (maxKv >= 4096 && maxPrefill > MEDIUM_CHUNK_SIZE) {
            return MEDIUM_CHUNK_SIZE;
        }
        return 0;
    }

    private static int resolveAutoChunkWithCap(
            int chunkCap, int maxPrefill, int maxKv, KvCacheStrategy strategy) {
        if (!supportsChunkedPrefill(strategy)) {
            return 0;
        }
        int defaultChunk = resolveAutoOrRequestedChunk(0, maxPrefill, maxKv, strategy);
        if (defaultChunk > 0) {
            return Math.min(defaultChunk, chunkCap);
        }
        return (maxPrefill > chunkCap && chunkCap > 0) ? chunkCap : 0;
    }

    private static int resolveWideAutoChunkWithCap(
            int chunkCap, int maxPrefill, int maxKv, KvCacheStrategy strategy) {
        if (!supportsChunkedPrefill(strategy) || chunkCap <= 0) {
            return 0;
        }
        if (maxPrefill > chunkCap) {
            return chunkCap;
        }
        return (maxKv >= 4096 && maxPrefill > TINY_CHUNK_SIZE) ? Math.min(maxPrefill, chunkCap) : 0;
    }

    private static int clampChunkSize(int chunk, int maxPrefill, int maxKv, KvCacheStrategy strategy) {
        if (chunk <= 0 || !supportsChunkedPrefill(strategy)) {
            return 0;
        }
        int upper = maxPrefill > 0 ? maxPrefill : (maxKv > 1 ? maxKv - 1 : chunk);
        return Math.max(1, Math.min(chunk, upper));
    }

    private static int[] candidateBucketsForCap(int upperCap) {
        if (upperCap <= KV_BUCKETS[0]) {
            return new int[]{Math.max(64, upperCap)};
        }
        int count = 0;
        for (int b : KV_BUCKETS) {
            if (b <= upperCap) {
                count++;
            }
        }
        boolean addExactCap = count > 0 && KV_BUCKETS[count - 1] < upperCap && upperCap <= KV_BUCKETS[KV_BUCKETS.length - 1];
        int[] result = new int[count + (addExactCap ? 1 : 0)];
        System.arraycopy(KV_BUCKETS, 0, result, 0, count);
        if (addExactCap) {
            result[count] = upperCap;
        }
        return result;
    }

    private static int pickFittingKvAtLeast(
            int minKv,
            int upperCap,
            int reqPrefill,
            int reqChunk,
            GenerationPipeline.ModelMetadata meta,
            KvCacheStrategy strategy,
            long kvBytesPerToken,
            long usableRuntimeBytes) {
        int[] candidates = candidateBucketsForCap(upperCap);
        for (int i = candidates.length - 1; i >= 0; i--) {
            int kv = candidates[i];
            if (kv < minKv) {
                continue;
            }
            int chunk = resolveAutoOrRequestedChunk(reqChunk, reqPrefill, kv, strategy);
            int stepLen = chunk > 0 ? chunk : reqPrefill;
            long needed = safeAdd(
                    safeAdd(safeMul(kvBytesPerToken, kv), estimatePrefillActivationBytes(meta, stepLen, kv)),
                    RUNTIME_OVERHEAD_BYTES);
            if (usableRuntimeBytes <= 0 || needed <= usableRuntimeBytes) {
                return kv;
            }
        }
        // Always satisfy the user's explicit prefill length plus decode headroom.
        return minKv;
    }

    private static String formatSummary(
            SizingMode mode,
            int declaredCtx,
            int maxPrefill,
            int maxKv,
            int chunkSize,
            long weightBytes,
            long kvBytes,
            long actBytes,
            long availableBytes) {
        StringBuilder sb = new StringBuilder();
        sb.append(mode.name().toLowerCase());
        if (declaredCtx > 0) {
            sb.append(" (declared=").append(declaredCtx);
        } else {
            sb.append(" (declared=unknown");
        }
        sb.append(", maxPrefill=").append(maxPrefill);
        sb.append(", maxKv=").append(maxKv);
        if (chunkSize > 0) {
            sb.append(", chunk=").append(chunkSize);
        }
        sb.append(", kvEst=").append(formatMiB(kvBytes));
        sb.append(", actEst=").append(formatMiB(actBytes));
        if (weightBytes > 0) {
            sb.append(", weights=").append(formatMiB(weightBytes));
        }
        if (availableBytes > 0) {
            sb.append(", avail=").append(formatMiB(availableBytes));
        }
        sb.append(')');
        return sb.toString();
    }

    private static String formatMiB(long bytes) {
        if (bytes <= 0) {
            return "0MB";
        }
        if (bytes >= GIB) {
            return String.format("%.1fGB", bytes / (double) GIB);
        }
        return (bytes / MIB) + "MB";
    }

    private static long safeMul(long a, long b) {
        if (a <= 0 || b <= 0) {
            return 0L;
        }
        if (a > Long.MAX_VALUE / b) {
            return Long.MAX_VALUE;
        }
        return a * b;
    }

    private static long safeAdd(long a, long b) {
        if (a <= 0) {
            return Math.max(0L, b);
        }
        if (b <= 0) {
            return a;
        }
        if (a > Long.MAX_VALUE - b) {
            return Long.MAX_VALUE;
        }
        return a + b;
    }
}
