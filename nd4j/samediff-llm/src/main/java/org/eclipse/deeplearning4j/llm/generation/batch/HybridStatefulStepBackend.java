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

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.generation.DecoderInputBuilder;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.ModelIOConfig;
import org.eclipse.deeplearning4j.llm.generation.PleNgramHasher;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PagedKVCache;
import org.nd4j.autodiff.listeners.At;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.config.ExecutionResult;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Stateful zero-copy slab {@link ContinuousBatchEngine.BatchStepBackend} for hybrid and in-graph
 * KV-cache {@link SameDiff} decoders (such as Qwen4-35B-A3B GDN+QSA+PLE, Qwen3.5/3.6/3.8 GDN,
 * NemoChonk DSA, Gemma-4 sliding+full, and static-KV GGUF decoders without a dedicated paged
 * decode graph).
 *
 * <p>Manages contiguous {@code [maxStreams, ...]} native GPU slabs for every per-slot state
 * placeholder declared by {@code decoder}:
 * <ul>
 *   <li>Sparse/full in-graph KV caches ({@code past_key_values.<L>.key/value}, both float/BF16/FP16
 *       and row-inline quantized INT8/FP8/INT4 V2 caches)</li>
 *   <li>QSA compressed-key caches ({@code past_qsa_k_cache.<L>}, respecting zero-copy in-place
 *       indexer updates)</li>
 *   <li>Linear-attention GDN state ({@code past_gdn_state.<L> -> gdn_state_out_<L>})</li>
 *   <li>Causal Conv1d &amp; PLE dilated Conv1d states ({@code past_conv_state.<L>},
 *       {@code past_ple_conv_state.<L>})</li>
 *   <li>Per-slot PLE n-gram predecessor windows for {@code ple_ngram_ids}</li>
 * </ul>
 *
 * <p>During prefill, each slot operates on a zero-copy {@code [1, ...]} batch slice of the slabs.
 * During batched decode ({@code C2/C4/C8}), active slots execute over zero-copy contiguous
 * {@code [span, ...]} sub-slab views without copying KV caches across device memory. When the
 * loaded native library supports Round 187 per-batch {@code [B]} {@code position_offset} and
 * {@code cache_position} tensors, heterogeneous-position active streams batch in a single forward
 * pass; otherwise streams automatically group by equal position and safe contiguous spans.</p>
 */
@Slf4j
public class HybridStatefulStepBackend implements ContinuousBatchEngine.BatchStepBackend {

    public static final String PER_BATCH_POSITIONS_PROP = "nd4j.llm.hybridBatch.perBatchPositions";
    private static final String ACTUAL_SEQUENCE_LENGTH_NAME = "actual_sequence_length";

    private static volatile Boolean cachedNativePerBatchPositionSupport;

    static final class RecurrentSlotSpec {
        final ModelIOConfig.RecurrentStatePair pair;
        final long[] perSlotShape;
        final DataType dtype;
        final boolean inPlace;

        RecurrentSlotSpec(ModelIOConfig.RecurrentStatePair pair,
                          long[] perSlotShape,
                          DataType dtype,
                          boolean inPlace) {
            this.pair = pair;
            this.perSlotShape = perSlotShape;
            this.dtype = dtype;
            this.inPlace = inPlace;
        }
    }

    public static final class DecodeGroup {
        public final int startLane;
        public final int span;
        public final int[] activeRequestIndices;
        public final int[] lanePositions;
        public final int[] laneTokenIds;
        public final boolean[] laneActive;
        public final boolean allEqualPosition;
        public final int commonPosition;

        DecodeGroup(int startLane,
                    int span,
                    int[] activeRequestIndices,
                    int[] lanePositions,
                    int[] laneTokenIds,
                    boolean[] laneActive,
                    boolean allEqualPosition,
                    int commonPosition) {
            this.startLane = startLane;
            this.span = span;
            this.activeRequestIndices = activeRequestIndices;
            this.lanePositions = lanePositions;
            this.laneTokenIds = laneTokenIds;
            this.laneActive = laneActive;
            this.allEqualPosition = allEqualPosition;
            this.commonPosition = commonPosition;
        }
    }

    private final SameDiff decoder;
    private final ModelIOConfig ioConfig;
    private final GenerationPipelineConfig pipelineConfig;
    private final int maxStreams;
    private final int maxKvLen;
    private final String inputIdsName;
    private final String logitsName;
    private final String posOffsetName;
    private final String cachePosName;
    private final String causalMaskName;
    private final boolean hasPosOffset;
    private final boolean hasCachePos;
    private final boolean hasActualSeqLen;
    private final boolean hasCausalMask;
    private final boolean hasRecurrentCommit;
    private final boolean hasInPlaceGdnCommit;
    private final boolean elideCausalMask;
    private final DataType maskDtype;
    private final boolean quantizedKv;
    private final int nativeKvFormat;
    private final Map<String, long[]> kvPlaceholderOriginalShapes;
    private final ModelIOConfig.KVCacheNames kvInputs;
    private final List<RecurrentSlotSpec> recurrentSpecs;
    private final List<String> cachedRequestedOutputs;
    private final PleNgramHasher pleHasher;
    private final boolean perBatchPositionsEnabled;
    private final long estimatedBytesPerSlot;

    /**
     * Stable-address per-bucket decode feed tensors and dedicated {@link InferenceSession} so each
     * decode bucket ({@code B=1,2,4,8}) keeps its own captured DSP CUDA graph in {@code REPLAYING}
     * without prefill or other buckets triggering {@code REPLAYING -> SLOT_BY_SLOT} full resets.
     */
    private static final class HybridBucketFeeds implements AutoCloseable {
        final int batchSize;
        final boolean rank1Positions;
        final InferenceSession session;
        final INDArray inputIds;
        final INDArray posOffset;
        final INDArray cachePos;
        final INDArray actualSeqLen;
        final INDArray pleIds;
        final long[] pleFlat;
        final long[][] pleGroupHistories;

        HybridBucketFeeds(SameDiff decoder, int batchSize, boolean rank1Positions,
                          boolean hasPosOffset, boolean hasCachePos, boolean hasActualSeqLen,
                          PleNgramHasher pleHasher) {
            this.batchSize = batchSize;
            this.rank1Positions = rank1Positions;
            this.session = decoder.getInferenceFactory().create(decoder);
            this.inputIds = Nd4j.create(DataType.INT64, batchSize, 1);
            if (hasPosOffset) {
                this.posOffset = rank1Positions
                        ? Nd4j.create(DataType.INT64, batchSize)
                        : Nd4j.scalar(DataType.INT64, 0L);
            } else {
                this.posOffset = null;
            }
            if (hasCachePos) {
                this.cachePos = rank1Positions
                        ? Nd4j.create(DataType.INT64, batchSize)
                        : Nd4j.scalar(DataType.INT64, 0L);
            } else {
                this.cachePos = null;
            }
            if (hasActualSeqLen) {
                this.actualSeqLen = Nd4j.scalar(DataType.INT64, 1L);
                this.actualSeqLen.syncToDevice();
            } else {
                this.actualSeqLen = null;
            }
            if (pleHasher != null) {
                int totalHeads = pleHasher.getTotalHeads();
                this.pleIds = Nd4j.create(DataType.INT64, batchSize, 1, totalHeads);
                this.pleFlat = new long[batchSize * totalHeads];
                this.pleGroupHistories = new long[batchSize][];
            } else {
                this.pleIds = null;
                this.pleFlat = null;
                this.pleGroupHistories = null;
            }
        }

        void updateAndSync(DecodeGroup group, PleNgramHasher pleHasher, long[][] slotPleHistory) {
            for (int b = 0; b < batchSize; b++) {
                inputIds.putScalar(new long[]{b, 0}, (long) group.laneTokenIds[b]);
            }
            if (rank1Positions) {
                for (int b = 0; b < batchSize; b++) {
                    long p = group.lanePositions[b];
                    if (posOffset != null) posOffset.putScalar(new long[]{b}, p);
                    if (cachePos != null) cachePos.putScalar(new long[]{b}, p);
                }
            } else {
                long p = group.commonPosition;
                if (posOffset != null) posOffset.putScalar(new long[]{}, p);
                if (cachePos != null) cachePos.putScalar(new long[]{}, p);
            }
            if (pleIds != null && pleHasher != null) {
                long[][] histories = null;
                if (slotPleHistory != null) {
                    for (int b = 0; b < batchSize; b++) {
                        pleGroupHistories[b] = slotPleHistory[group.startLane + b];
                    }
                    histories = pleGroupHistories;
                }
                pleHasher.fillBatchSingleTokenHashIds(
                        group.laneTokenIds, histories, group.laneActive, true, pleFlat);
                pleIds.data().setData(pleFlat);
                Nd4j.getAffinityManager().tagLocation(pleIds, AffinityManager.Location.HOST);
            }
            Nd4j.getExecutioner().commit();
            inputIds.syncToDevice();
            if (posOffset != null) posOffset.syncToDevice();
            if (cachePos != null) cachePos.syncToDevice();
            if (pleIds != null) pleIds.syncToDevice();
        }

        void closeSession() {
            if (session != null) {
                try {
                    session.closePooledResources();
                } catch (Exception ignored) {
                }
            }
        }

        @Override
        public void close() {
            closeSession();
            safeClose(pleIds);
            safeClose(actualSeqLen);
            safeClose(cachePos);
            safeClose(posOffset);
            safeClose(inputIds);
        }
    }

    // Lazily allocated contiguous [maxStreams, ...] state slabs on the active ND4J device.
    private boolean slabsAllocated;
    private boolean closed;
    private InferenceSession prefillSession;
    private final Map<String, INDArray> kvSlabs = new LinkedHashMap<>();
    private final Map<String, INDArray> recurrentSlabs = new LinkedHashMap<>();
    private final Map<String, INDArray> cachedSlabViews = new HashMap<>();
    // Stable-address [1, ...] staging buffers used for single-stream prefill (and B=1 decode
    // steps when maxStreams > 1) so frozen DSP/CUDA-graph plans always observe the exact same
    // offset-0 GPU buffer address across every slot. Writes back to slab lazily on slot switch
    // or before a B > 1 batched decode step touches the staging owner.
    private final Map<String, INDArray> singleSlotKvStaging = new LinkedHashMap<>();
    private final Map<String, INDArray> singleSlotRecurrentStaging = new LinkedHashMap<>();
    private int singleSlotStagingOwner = -1;
    private int singleSlotStagingSyncedKvLen = 0;
    private boolean singleSlotStagingDirty = false;
    private int singleSlotStagingDirtyKvStart = Integer.MAX_VALUE;
    private int singleSlotStagingDirtyKvEnd = 0;
    private final Map<Integer, HybridBucketFeeds> decodeBucketFeeds = new HashMap<>();
    private INDArray prefillPosOffset;
    private INDArray prefillCachePos;
    private INDArray prefillActualSeqLen;
    private INDArray recurrentCommitFlag;
    private INDArray emptyCausalMask;
    private long allocatedSlabBytes;

    // Per-slot lifecycle tracking (index = scheduler slotIdx in [0 .. maxStreams - 1]).
    private final boolean[] slotOccupied;
    private final int[] slotPositions;
    private final long[][] slotPleHistory;

    // Diagnostic counters for tests and serving telemetry.
    private long prefillChunkCalls;
    private long decodeBatchCalls;
    private long decodeGroupExecutions;
    private long multiStreamBatchedGroupExecutions;
    private long heterogeneousBatchGroupExecutions;
    private long reusableFeedHits;
    private long stagingFlushes;

    public HybridStatefulStepBackend(SameDiff decoder,
                                     ModelIOConfig ioConfig,
                                     GenerationPipelineConfig pipelineConfig,
                                     int maxStreams,
                                     int maxKvLen) {
        this(decoder, ioConfig, pipelineConfig, maxStreams, maxKvLen, null, resolvePerBatchPositionsEnabled());
    }

    public HybridStatefulStepBackend(SameDiff decoder,
                                     ModelIOConfig ioConfig,
                                     GenerationPipelineConfig pipelineConfig,
                                     int maxStreams,
                                     int maxKvLen,
                                     Map<String, long[]> kvPlaceholderOriginalShapes,
                                     boolean perBatchPositionsEnabled) {
        this.decoder = Objects.requireNonNull(decoder, "decoder");
        this.ioConfig = ioConfig != null ? ioConfig : ModelIOConfig.discover(decoder);
        this.pipelineConfig = pipelineConfig != null ? pipelineConfig : GenerationPipelineConfig.builder().build();
        if (maxStreams <= 0) {
            throw new IllegalArgumentException("maxStreams must be positive, got " + maxStreams);
        }
        if (maxKvLen <= 0) {
            throw new IllegalArgumentException("maxKvLen must be positive, got " + maxKvLen);
        }
        this.maxStreams = maxStreams;
        this.maxKvLen = maxKvLen;
        this.kvPlaceholderOriginalShapes = kvPlaceholderOriginalShapes != null
                ? new LinkedHashMap<>(kvPlaceholderOriginalShapes) : Collections.emptyMap();
        this.perBatchPositionsEnabled = perBatchPositionsEnabled;

        String discoveredInputIds = this.ioConfig.getInputIdsName();
        this.inputIdsName = (discoveredInputIds != null && !discoveredInputIds.isBlank())
                ? discoveredInputIds : "input_ids";
        String discoveredLogits = this.ioConfig.getLogitsOutputName();
        if (discoveredLogits == null || discoveredLogits.isBlank() || !decoder.hasVariable(discoveredLogits)) {
            discoveredLogits = ModelIOConfig.findLogitsOutputName(decoder);
        }
        this.logitsName = (discoveredLogits != null && !discoveredLogits.isBlank()) ? discoveredLogits : "lm_logits";
        this.posOffsetName = this.ioConfig.getPositionOffsetName();
        this.cachePosName = this.ioConfig.getCachePositionName();
        this.causalMaskName = this.ioConfig.getCausalMaskName();
        this.hasPosOffset = this.posOffsetName != null && decoder.hasVariable(this.posOffsetName);
        this.hasCachePos = this.cachePosName != null && decoder.hasVariable(this.cachePosName);
        this.hasActualSeqLen = decoder.hasVariable(ACTUAL_SEQUENCE_LENGTH_NAME);
        this.hasCausalMask = this.causalMaskName != null && decoder.hasVariable(this.causalMaskName);
        this.hasRecurrentCommit = decoder.hasVariable(ModelIOConfig.RECURRENT_STATE_COMMIT_NAME);
        this.maskDtype = this.hasCausalMask
                && decoder.getVariable(this.causalMaskName).dataType() != null
                && decoder.getVariable(this.causalMaskName).dataType() != DataType.UNKNOWN
                ? decoder.getVariable(this.causalMaskName).dataType()
                : DataType.FLOAT;
        this.elideCausalMask = this.hasCausalMask && GenerationPipeline.canElideMaterializedCausalMask(
                decoder, this.causalMaskName, this.pipelineConfig, false, false, 1);
        if (this.elideCausalMask) {
            int updatedCausalOps = GenerationPipeline.enableNativeCausalMaskOnDecoder(decoder, this.causalMaskName);
            if (updatedCausalOps > 0) {
                log.info("[HYBRID-BATCH] Enabled native causal mask on {} attention op(s) before eliding '{}'",
                        updatedCausalOps, this.causalMaskName);
            }
        }

        this.quantizedKv = this.pipelineConfig.getKvCacheStrategy() == KvCacheStrategy.QUANTIZED
                && this.pipelineConfig.getKvQuantFormat() > 0;
        this.nativeKvFormat = this.quantizedKv
                ? GenerationPipeline.mapConfiguredKvQuantFormat(this.pipelineConfig.getKvQuantFormat()) : 0;

        this.kvInputs = ModelIOConfig.findKVCacheInputNames(decoder);
        this.recurrentSpecs = discoverRecurrentSpecs(decoder, this.ioConfig, maxKvLen, this.hasRecurrentCommit);
        boolean anyInPlaceGdn = false;
        for (RecurrentSlotSpec spec : this.recurrentSpecs) {
            if (spec.pair.isGdn() && spec.inPlace) {
                anyInPlaceGdn = true;
                break;
            }
        }
        this.hasInPlaceGdnCommit = anyInPlaceGdn;
        this.cachedRequestedOutputs = Collections.unmodifiableList(buildRequestedOutputs());
        this.pleHasher = PleNgramHasher.fromGraph(decoder);

        this.slotOccupied = new boolean[maxStreams];
        this.slotPositions = new int[maxStreams];
        if (this.pleHasher != null && this.pleHasher.getHistoryLength() > 0) {
            this.slotPleHistory = new long[maxStreams][this.pleHasher.getHistoryLength()];
            for (int s = 0; s < maxStreams; s++) {
                Arrays.fill(this.slotPleHistory[s], -1L);
            }
        } else {
            this.slotPleHistory = null;
        }
        this.estimatedBytesPerSlot = computeEstimatedBytesPerSlot(maxKvLen);
        declareDynamicInputsMutable();
    }

    /**
     * Mark every per-step and per-slot placeholder as mutable on {@code decoder} before DSP plan
     * compilation so frozen plans never snapshot a single slot's slab view address as an immutable
     * weight pointer across prefill/decode calls for different slots.
     */
    private void declareDynamicInputsMutable() {
        Set<String> mutable = new LinkedHashSet<>();
        if (inputIdsName != null && decoder.hasVariable(inputIdsName)) mutable.add(inputIdsName);
        if (pleHasher != null && decoder.hasVariable(PleNgramHasher.PLE_NGRAM_IDS_INPUT)) {
            mutable.add(PleNgramHasher.PLE_NGRAM_IDS_INPUT);
        }
        if (hasPosOffset) mutable.add(posOffsetName);
        if (hasCachePos) mutable.add(cachePosName);
        if (hasActualSeqLen) mutable.add(ACTUAL_SEQUENCE_LENGTH_NAME);
        if (hasCausalMask) mutable.add(causalMaskName);
        if (hasRecurrentCommit) mutable.add(ModelIOConfig.RECURRENT_STATE_COMMIT_NAME);
        if (kvInputs != null) {
            for (String k : kvInputs.keyNames) {
                if (decoder.hasVariable(k)) mutable.add(k);
            }
            for (String v : kvInputs.valueNames) {
                if (decoder.hasVariable(v)) mutable.add(v);
            }
        }
        for (RecurrentSlotSpec spec : recurrentSpecs) {
            if (decoder.hasVariable(spec.pair.inputName)) {
                mutable.add(spec.pair.inputName);
            }
        }
        if (!mutable.isEmpty()) {
            decoder.markDynamicShapePlanInputsMutable(mutable);
        }
    }

    /**
     * Check whether {@code decoder} declares in-graph KV cache or recurrent/QSA state placeholders
     * suitable for {@link HybridStatefulStepBackend}.
     */
    public static boolean supportsDecoder(SameDiff decoder, ModelIOConfig ioConfig) {
        if (decoder == null) {
            return false;
        }
        if (ModelIOConfig.isInGraphKvCache(decoder)) {
            return true;
        }
        ModelIOConfig resolved = ioConfig != null ? ioConfig : ModelIOConfig.discover(decoder);
        if (!ModelIOConfig.findRecurrentStatePairs(decoder, resolved).isEmpty()) {
            return true;
        }
        return !ModelIOConfig.findQsaKeyCachePairs(decoder).isEmpty();
    }

    /**
     * Resolve whether per-batch {@code [B]} {@code position_offset}/{@code cache_position} tensors
     * are supported by the loaded native backend. Honors explicit {@code -Dnd4j.llm.hybridBatch.perBatchPositions}
     * override; otherwise executes a one-shot 2-lane {@code fused_rope} probe cached for the JVM lifetime.
     */
    public static boolean resolvePerBatchPositionsEnabled() {
        String prop = System.getProperty(PER_BATCH_POSITIONS_PROP);
        if (prop != null && !prop.isBlank()) {
            return Boolean.parseBoolean(prop.trim());
        }
        Boolean cached = cachedNativePerBatchPositionSupport;
        if (cached != null) {
            return cached;
        }
        boolean detected = probeNativePerBatchPositionSupport();
        cachedNativePerBatchPositionSupport = detected;
        log.info("[HYBRID-BATCH] Native per-batch [B] position_offset/cache_position support detected={}", detected);
        return detected;
    }

    /**
     * One-shot native probe testing whether {@code fused_rope} reads distinct {@code pos[b]}
     * entries when given a rank-1 {@code [2]} INT64 {@code position_offset} tensor.
     * Pre-Round-187 native libraries read only {@code pos[0]} for every batch row, yielding
     * identical output rows; Round 187+ native libraries rotate row 0 by {@code pos[0]=0}
     * and row 1 by {@code pos[1]=5}.
     */
    private static boolean probeNativePerBatchPositionSupport() {
        INDArray x = null;
        INDArray pos = null;
        INDArray out = null;
        try {
            x = Nd4j.ones(DataType.FLOAT, 2, 1, 1, 4);
            pos = Nd4j.createFromArray(new long[]{0L, 5L});
            out = Nd4j.createUninitialized(DataType.FLOAT, 2, 1, 1, 4);
            DynamicCustomOp op = DynamicCustomOp.builder("fused_rope")
                    .addInputs(x, pos)
                    .addOutputs(out)
                    .addIntegerArguments(4L, 0L)
                    .addFloatingPointArguments(10000.0)
                    .build();
            Nd4j.getExecutioner().exec(op);
            float[] flat = out.data().asFloat();
            if (flat.length < 8) {
                return false;
            }
            float maxDiff = 0.0f;
            for (int i = 0; i < 4; i++) {
                float d = Math.abs(flat[i] - flat[4 + i]);
                if (Float.isNaN(d) || Float.isInfinite(d)) {
                    return false;
                }
                if (d > maxDiff) {
                    maxDiff = d;
                }
            }
            return maxDiff > 1e-3f;
        } catch (Throwable t) {
            log.debug("[HYBRID-BATCH] Native per-batch position probe fell back to equal-position grouping: {}",
                    t.getMessage());
            return false;
        } finally {
            safeClose(out);
            safeClose(pos);
            safeClose(x);
        }
    }

    private static List<RecurrentSlotSpec> discoverRecurrentSpecs(SameDiff decoder,
                                                                  ModelIOConfig ioConfig,
                                                                  int maxKvLen,
                                                                  boolean hasRecurrentCommit) {
        List<ModelIOConfig.RecurrentStatePair> combined = new ArrayList<>();
        Set<String> seenInputs = new LinkedHashSet<>();
        for (ModelIOConfig.RecurrentStatePair p : ModelIOConfig.findRecurrentStatePairs(decoder, ioConfig)) {
            if (p != null && p.inputName != null && seenInputs.add(p.inputName)) {
                combined.add(p);
            }
        }
        for (ModelIOConfig.RecurrentStatePair p : ModelIOConfig.findQsaKeyCachePairs(decoder)) {
            if (p != null && p.inputName != null && seenInputs.add(p.inputName)) {
                combined.add(p);
            }
        }
        List<RecurrentSlotSpec> specs = new ArrayList<>(combined.size());
        for (ModelIOConfig.RecurrentStatePair pair : combined) {
            if (!decoder.hasVariable(pair.inputName)) {
                continue;
            }
            long[] shape = GenerationPipeline.requireRecurrentStateShape(decoder, pair, maxKvLen);
            SDVariable v = decoder.getVariable(pair.inputName);
            DataType dt = (v != null && v.dataType() != null && v.dataType() != DataType.UNKNOWN)
                    ? v.dataType() : DataType.FLOAT;
            boolean inPlace = GenerationPipeline.isInPlaceQsaKeyCache(decoder, pair)
                    || isGdnInPlaceCommitSupported(decoder, pair, hasRecurrentCommit);
            specs.add(new RecurrentSlotSpec(pair, shape, dt, inPlace));
        }
        return specs;
    }

    private static boolean isGdnInPlaceCommitSupported(SameDiff sd,
                                                       ModelIOConfig.RecurrentStatePair pair,
                                                       boolean hasRecurrentCommit) {
        if (!hasRecurrentCommit || sd == null || pair == null || !pair.isGdn() || pair.outputName == null) {
            return false;
        }
        Variable outVar = sd.getVariables().get(pair.outputName);
        if (outVar == null || outVar.getOutputOfOp() == null) {
            return false;
        }
        SameDiffOp op = sd.getOps().get(outVar.getOutputOfOp());
        if (op == null || op.getOp() == null || !(op.getOp() instanceof CustomOp)) {
            return false;
        }
        String opName = op.getOp().opName();
        if (!"gated_delta_rule".equals(opName) && !"gated_delta_rule_with_prefix".equals(opName)) {
            return false;
        }
        long[] iArgs = ((CustomOp) op.getOp()).iArgs();
        if (iArgs == null || iArgs.length < 1 || iArgs[0] != 1L) {
            return false;
        }
        List<String> inputs = op.getInputsToOp();
        return inputs != null && inputs.contains(ModelIOConfig.RECURRENT_STATE_COMMIT_NAME);
    }

    private long computeEstimatedBytesPerSlot(int contextLen) {
        long bytes = 0L;
        if (kvInputs != null) {
            for (int i = 0; i < kvInputs.keyNames.size(); i++) {
                bytes += estimateKvTensorBytes(kvInputs.keyNames.get(i), contextLen);
                bytes += estimateKvTensorBytes(kvInputs.valueNames.get(i), contextLen);
            }
        }
        for (RecurrentSlotSpec spec : recurrentSpecs) {
            long elems = 1L;
            for (int d = 1; d < spec.perSlotShape.length; d++) {
                long dim = (spec.pair.isQsaKeyCache() && d == 1) ? contextLen : spec.perSlotShape[d];
                elems *= Math.max(1L, dim);
            }
            bytes += elems * Math.max(1, spec.dtype.width());
        }
        return bytes;
    }

    private long estimateKvTensorBytes(String varName, int contextLen) {
        if (!decoder.hasVariable(varName)) {
            return 0L;
        }
        SDVariable v = decoder.getVariable(varName);
        long[] shape = v.getShape();
        if (shape == null || shape.length < 4) {
            return 0L;
        }
        long kvHeads = Math.max(1L, shape[2]);
        if (quantizedKv) {
            long[] origShape = kvPlaceholderOriginalShapes.get(varName);
            long headDim = (origShape != null && origShape.length >= 4 && origShape[3] > 0)
                    ? origShape[3] : Math.max(1L, shape[3]);
            long rowWidth = KVCacheQuantize.quantizedRowWidth(nativeKvFormat, headDim, true);
            return (long) contextLen * kvHeads * rowWidth;
        }
        long headDim = Math.max(1L, shape[3]);
        DataType dt = (v.dataType() != null && v.dataType() != DataType.UNKNOWN) ? v.dataType() : DataType.FLOAT;
        return (long) contextLen * kvHeads * headDim * Math.max(1, dt.width());
    }

    private void ensureSlabsAllocated() {
        if (closed) {
            throw new IllegalStateException("HybridStatefulStepBackend has already been closed");
        }
        if (slabsAllocated) {
            return;
        }
        long totalBytes = 0L;
        try {
            this.prefillSession = decoder.getInferenceFactory().create(decoder);
            if (kvInputs != null) {
                for (int i = 0; i < kvInputs.keyNames.size(); i++) {
                    String keyName = kvInputs.keyNames.get(i);
                    String valName = kvInputs.valueNames.get(i);
                    INDArray kSlab = allocateKvSlab(keyName);
                    kvSlabs.put(keyName, kSlab);
                    totalBytes += kSlab.length() * Math.max(1L, kSlab.dataType().width());

                    INDArray vSlab = allocateKvSlab(valName);
                    kvSlabs.put(valName, vSlab);
                    totalBytes += vSlab.length() * Math.max(1L, vSlab.dataType().width());
                }
            }
            for (RecurrentSlotSpec spec : recurrentSpecs) {
                long[] slabShape = Arrays.copyOf(spec.perSlotShape, spec.perSlotShape.length);
                slabShape[0] = maxStreams;
                INDArray recSlab = Nd4j.zeros(spec.dtype, slabShape);
                recurrentSlabs.put(spec.pair.inputName, recSlab);
                totalBytes += recSlab.length() * Math.max(1L, recSlab.dataType().width());
            }
            if (hasRecurrentCommit) {
                recurrentCommitFlag = Nd4j.scalar(DataType.INT, hasInPlaceGdnCommit ? 1 : 0);
                recurrentCommitFlag.syncToDevice();
            }
            if (hasPosOffset) {
                prefillPosOffset = Nd4j.scalar(DataType.INT64, 0L);
                prefillPosOffset.syncToDevice();
            }
            if (hasCachePos) {
                prefillCachePos = Nd4j.scalar(DataType.INT64, 0L);
                prefillCachePos.syncToDevice();
            }
            if (hasActualSeqLen) {
                prefillActualSeqLen = Nd4j.scalar(DataType.INT64, 1L);
                prefillActualSeqLen.syncToDevice();
            }
            if (elideCausalMask) {
                emptyCausalMask = Nd4j.empty(maskDtype);
            }
            if (maxStreams > 1) {
                if (kvInputs != null) {
                    for (int i = 0; i < kvInputs.keyNames.size(); i++) {
                        String keyName = kvInputs.keyNames.get(i);
                        String valName = kvInputs.valueNames.get(i);
                        INDArray kStage = allocateKvBuffer(keyName, 1);
                        singleSlotKvStaging.put(keyName, kStage);
                        totalBytes += kStage.length() * Math.max(1L, kStage.dataType().width());
                        INDArray vStage = allocateKvBuffer(valName, 1);
                        singleSlotKvStaging.put(valName, vStage);
                        totalBytes += vStage.length() * Math.max(1L, vStage.dataType().width());
                    }
                }
                for (RecurrentSlotSpec spec : recurrentSpecs) {
                    long[] stageShape = Arrays.copyOf(spec.perSlotShape, spec.perSlotShape.length);
                    stageShape[0] = 1L;
                    INDArray recStage = Nd4j.zeros(spec.dtype, stageShape);
                    singleSlotRecurrentStaging.put(spec.pair.inputName, recStage);
                    totalBytes += recStage.length() * Math.max(1L, recStage.dataType().width());
                }
            }
            singleSlotStagingOwner = -1;
            singleSlotStagingSyncedKvLen = 0;
            singleSlotStagingDirty = false;
            singleSlotStagingDirtyKvStart = Integer.MAX_VALUE;
            singleSlotStagingDirtyKvEnd = 0;
            allocatedSlabBytes = totalBytes;
            slabsAllocated = true;
            log.info("[HYBRID-BATCH] Allocated zero-copy hybrid slabs: maxStreams={}, maxKvLen={}, kvTensors={}, "
                            + "recurrentTensors={}, inPlaceGdn={}, ple={}, quantizedKv={}, elideCausalMask={}, perBatchPos={}, slabMB={}",
                    maxStreams, maxKvLen, kvSlabs.size(), recurrentSlabs.size(), hasInPlaceGdnCommit,
                    pleHasher != null, quantizedKv, elideCausalMask, perBatchPositionsEnabled,
                    String.format("%.1f", totalBytes / (1024.0 * 1024.0)));
        } catch (Throwable t) {
            releaseAllSlabs();
            throw t;
        }
    }

    private INDArray allocateKvSlab(String varName) {
        return allocateKvBuffer(varName, maxStreams);
    }

    private INDArray allocateKvBuffer(String varName, int batchSize) {
        SDVariable v = decoder.getVariable(varName);
        long[] shape = v.getShape();
        if (shape == null || shape.length < 4 || shape[2] <= 0) {
            throw new IllegalStateException("Cannot allocate KV slab for '" + varName
                    + "' with shape " + Arrays.toString(shape));
        }
        if (quantizedKv) {
            long[] origShape = kvPlaceholderOriginalShapes.get(varName);
            long headDim = (origShape != null && origShape.length >= 4 && origShape[3] > 0)
                    ? origShape[3] : shape[3];
            if (headDim <= 0) {
                throw new IllegalStateException("Cannot resolve headDim for quantized KV slab '" + varName + "'");
            }
            long rowWidth = KVCacheQuantize.quantizedRowWidth(nativeKvFormat, headDim, true);
            return Nd4j.zeros(DataType.INT8, batchSize, maxKvLen, shape[2], rowWidth);
        }
        if (shape[3] <= 0) {
            throw new IllegalStateException("Cannot allocate KV slab for '" + varName
                    + "' with dynamic headDim in shape " + Arrays.toString(shape));
        }
        DataType dt = (v.dataType() != null && v.dataType() != DataType.UNKNOWN) ? v.dataType() : DataType.FLOAT;
        return Nd4j.zeros(dt, batchSize, maxKvLen, shape[2], shape[3]);
    }

    @Override
    public boolean managesOwnKvState() {
        return true;
    }

    @Override
    public long getManagedStateMemoryBytes() {
        return allocatedSlabBytes;
    }

    @Override
    public long estimateStateMemoryBytesPerSlot(int maxContextLength) {
        if (maxContextLength <= 0 || maxContextLength == maxKvLen) {
            return estimatedBytesPerSlot;
        }
        return computeEstimatedBytesPerSlot(maxContextLength);
    }

    @Override
    public void onSlotReleased(int slotIdx) {
        if (slotIdx < 0 || slotIdx >= maxStreams) {
            return;
        }
        slotOccupied[slotIdx] = false;
        slotPositions[slotIdx] = 0;
        if (singleSlotStagingOwner == slotIdx) {
            // Finished slot's staged state is discarded directly without copying back to the slab.
            singleSlotStagingOwner = -1;
            singleSlotStagingSyncedKvLen = 0;
            singleSlotStagingDirty = false;
            singleSlotStagingDirtyKvStart = Integer.MAX_VALUE;
            singleSlotStagingDirtyKvEnd = 0;
        }
        if (slotPleHistory != null) {
            Arrays.fill(slotPleHistory[slotIdx], -1L);
        }
    }

    @Override
    public void onSlotRollback(int slotIdx, int newLength) {
        if (slotIdx < 0 || slotIdx >= maxStreams) {
            return;
        }
        int clamped = Math.max(0, newLength);
        slotPositions[slotIdx] = clamped;
        if (singleSlotStagingOwner == slotIdx) {
            singleSlotStagingSyncedKvLen = Math.min(singleSlotStagingSyncedKvLen, clamped);
            if (singleSlotStagingDirty) {
                singleSlotStagingDirtyKvEnd = Math.min(singleSlotStagingDirtyKvEnd, clamped);
                if (singleSlotStagingDirtyKvEnd <= singleSlotStagingDirtyKvStart) {
                    singleSlotStagingDirtyKvStart = Integer.MAX_VALUE;
                    singleSlotStagingDirtyKvEnd = 0;
                }
            }
        }
    }

    @Override
    public boolean prefersBatchedPrefillDrain() {
        return !perBatchPositionsEnabled;
    }

    @Override
    public void closeBackend() {
        if (closed) {
            return;
        }
        closed = true;
        releaseAllSlabs();
    }

    private void releaseAllSlabs() {
        // Destroy native DSP plan executors FIRST while every borrowed slab/feed buffer is still
        // alive, preventing any dangling external-input references during plan teardown.
        for (HybridBucketFeeds bucketFeeds : decodeBucketFeeds.values()) {
            if (bucketFeeds != null) {
                bucketFeeds.closeSession();
            }
        }
        if (prefillSession != null) {
            try {
                prefillSession.closePooledResources();
            } catch (Exception ignored) {
            }
            prefillSession = null;
        }
        // Cached views share the underlying DataBuffer with their owning slab; clear references
        // first and close only the owning parent slabs so buffers are freed exactly once.
        cachedSlabViews.clear();
        for (HybridBucketFeeds bucketFeeds : decodeBucketFeeds.values()) {
            if (bucketFeeds != null) {
                bucketFeeds.close();
            }
        }
        decodeBucketFeeds.clear();
        for (INDArray arr : kvSlabs.values()) {
            safeClose(arr);
        }
        kvSlabs.clear();
        for (INDArray arr : recurrentSlabs.values()) {
            safeClose(arr);
        }
        recurrentSlabs.clear();
        for (INDArray arr : singleSlotKvStaging.values()) {
            safeClose(arr);
        }
        singleSlotKvStaging.clear();
        for (INDArray arr : singleSlotRecurrentStaging.values()) {
            safeClose(arr);
        }
        singleSlotRecurrentStaging.clear();
        singleSlotStagingOwner = -1;
        singleSlotStagingSyncedKvLen = 0;
        singleSlotStagingDirty = false;
        singleSlotStagingDirtyKvStart = Integer.MAX_VALUE;
        singleSlotStagingDirtyKvEnd = 0;
        safeClose(prefillPosOffset);
        prefillPosOffset = null;
        safeClose(prefillCachePos);
        prefillCachePos = null;
        safeClose(prefillActualSeqLen);
        prefillActualSeqLen = null;
        safeClose(recurrentCommitFlag);
        recurrentCommitFlag = null;
        safeClose(emptyCausalMask);
        emptyCausalMask = null;
        allocatedSlabBytes = 0L;
        slabsAllocated = false;
    }

    @Override
    public INDArray prefillChunk(int slotIdx, int[] chunkTokenIds, int startPosition, PagedKVCache[] layerCaches) {
        validateSlotIdx(slotIdx);
        Objects.requireNonNull(chunkTokenIds, "chunkTokenIds");
        if (chunkTokenIds.length == 0) {
            throw new IllegalArgumentException("chunkTokenIds must be non-empty");
        }
        if (startPosition < 0 || startPosition + chunkTokenIds.length > maxKvLen) {
            throw new IllegalArgumentException("Prefill range [" + startPosition + ", "
                    + (startPosition + chunkTokenIds.length) + ") exceeds maxKvLen=" + maxKvLen);
        }
        ensureSlabsAllocated();
        prefillChunkCalls++;

        if (startPosition == 0) {
            if (singleSlotStagingOwner == slotIdx) {
                singleSlotStagingOwner = -1;
                singleSlotStagingSyncedKvLen = 0;
                singleSlotStagingDirty = false;
                singleSlotStagingDirtyKvStart = Integer.MAX_VALUE;
                singleSlotStagingDirtyKvEnd = 0;
            }
            resetSlotRecurrentState(slotIdx);
            if (slotPleHistory != null) {
                Arrays.fill(slotPleHistory[slotIdx], -1L);
            }
        }
        slotOccupied[slotIdx] = true;

        int chunkLen = chunkTokenIds.length;
        boolean useStaging = maxStreams > 1;
        if (useStaging) {
            prepareSingleSlotStagingForInput(slotIdx, startPosition);
        }

        long[] idsLong = new long[chunkLen];
        for (int i = 0; i < chunkLen; i++) {
            idsLong[i] = chunkTokenIds[i];
        }

        INDArray inputIds = Nd4j.createFromArray(idsLong).reshape('c', 1, chunkLen);
        INDArray pleIds = null;
        INDArray causalMask = null;
        boolean ownsCausalMask = false;
        Map<String, INDArray> out = null;

        try {
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put(inputIdsName, inputIds);
            if (pleHasher != null) {
                long[] hist = slotPleHistory != null ? slotPleHistory[slotIdx] : null;
                pleIds = pleHasher.computeHashIds(chunkTokenIds, 0, chunkLen, chunkLen, hist, true);
                feeds.put(PleNgramHasher.PLE_NGRAM_IDS_INPUT, pleIds);
            }
            if (hasPosOffset) {
                prefillPosOffset.putScalar(new long[]{}, (long) startPosition);
            }
            if (hasCachePos) {
                prefillCachePos.putScalar(new long[]{}, (long) startPosition);
            }
            if (hasActualSeqLen) {
                prefillActualSeqLen.putScalar(new long[]{}, (long) chunkLen);
            }
            if (hasPosOffset || hasCachePos || hasActualSeqLen) {
                Nd4j.getExecutioner().commit();
                if (hasPosOffset) {
                    prefillPosOffset.syncToDevice();
                    feeds.put(posOffsetName, prefillPosOffset);
                }
                if (hasCachePos) {
                    prefillCachePos.syncToDevice();
                    feeds.put(cachePosName, prefillCachePos);
                }
                if (hasActualSeqLen) {
                    prefillActualSeqLen.syncToDevice();
                    feeds.put(ACTUAL_SEQUENCE_LENGTH_NAME, prefillActualSeqLen);
                }
            }
            if (hasCausalMask) {
                if (elideCausalMask) {
                    causalMask = emptyCausalMask;
                } else {
                    causalMask = buildPrefillChunkCausalMask(startPosition, chunkLen, maxKvLen, maskDtype);
                    ownsCausalMask = true;
                }
                feeds.put(causalMaskName, causalMask);
            }
            if (hasRecurrentCommit) {
                feeds.put(ModelIOConfig.RECURRENT_STATE_COMMIT_NAME, recurrentCommitFlag);
            }
            for (Map.Entry<String, INDArray> e : kvSlabs.entrySet()) {
                INDArray target = useStaging
                        ? singleSlotKvStaging.get(e.getKey())
                        : e.getValue();
                feeds.put(e.getKey(), target);
            }
            for (RecurrentSlotSpec spec : recurrentSpecs) {
                INDArray target = useStaging
                        ? singleSlotRecurrentStaging.get(spec.pair.inputName)
                        : recurrentSlabs.get(spec.pair.inputName);
                feeds.put(spec.pair.inputName, target);
            }

            out = outputWithSession(prefillSession, feeds, cachedRequestedOutputs);

            for (RecurrentSlotSpec spec : recurrentSpecs) {
                if (spec.inPlace) {
                    continue;
                }
                INDArray stateOut = out.get(spec.pair.outputName);
                if (stateOut != null) {
                    INDArray target = feeds.get(spec.pair.inputName);
                    target.assign(stateOut);
                }
            }
            if (useStaging) {
                markSingleSlotStagingDirty(slotIdx, startPosition, startPosition + chunkLen);
            }
            slotPositions[slotIdx] = startPosition + chunkLen;

            INDArray logits = out.get(logitsName);
            if (logits == null && !out.isEmpty()) {
                logits = out.get(cachedRequestedOutputs.get(0));
            }
            return extractLastPositionLogits1D(logits);
        } finally {
            closeOutputMap(out);
            if (ownsCausalMask) {
                safeClose(causalMask);
            }
            safeClose(pleIds);
            safeClose(inputIds);
        }
    }

    @Override
    public INDArray decodeBatch(int[] activeSlots,
                                int[] inputTokenIds,
                                int[] positions,
                                int bucketBatchSize,
                                PagedKVCache[] layerCaches) {
        Objects.requireNonNull(activeSlots, "activeSlots");
        Objects.requireNonNull(inputTokenIds, "inputTokenIds");
        Objects.requireNonNull(positions, "positions");
        int n = activeSlots.length;
        if (n == 0) {
            throw new IllegalArgumentException("activeSlots must be non-empty");
        }
        if (inputTokenIds.length != n || positions.length != n) {
            throw new IllegalArgumentException("activeSlots, inputTokenIds, and positions must share length " + n);
        }
        for (int i = 0; i < n; i++) {
            validateSlotIdx(activeSlots[i]);
            if (positions[i] < 0 || positions[i] >= maxKvLen) {
                throw new IllegalArgumentException("Decode position " + positions[i]
                        + " for slot " + activeSlots[i] + " outside [0, " + maxKvLen + ")");
            }
        }
        ensureSlabsAllocated();
        decodeBatchCalls++;

        List<DecodeGroup> groups = planDecodeGroups(
                activeSlots, inputTokenIds, positions, bucketBatchSize,
                slotOccupied, maxStreams, perBatchPositionsEnabled);

        if (groups.size() == 1 && (groups.get(0).startLane == 0 || groups.get(0).span == 1)) {
            return executeDecodeGroup(groups.get(0), true);
        }

        // Expand any non-zero-start multi-lane group into B=1 stable-address staging steps so
        // native DSP plans never receive non-zero DataBuffer view offsets.
        List<DecodeGroup> execGroups = new ArrayList<>(groups.size());
        for (DecodeGroup group : groups) {
            if (group.startLane == 0 || group.span == 1) {
                execGroups.add(group);
            } else {
                int ord = 0;
                for (int b = 0; b < group.span; b++) {
                    if (!group.laneActive[b]) {
                        continue;
                    }
                    int reqIdx = group.activeRequestIndices[ord++];
                    execGroups.add(new DecodeGroup(
                            group.startLane + b, 1,
                            new int[]{reqIdx},
                            new int[]{group.lanePositions[b]},
                            new int[]{group.laneTokenIds[b]},
                            new boolean[]{true},
                            true,
                            group.lanePositions[b]));
                }
            }
        }
        if (execGroups.size() == 1) {
            return executeDecodeGroup(execGroups.get(0), true);
        }

        // Multiple disjoint safe sub-slabs: assemble rows into [n, vocabSize] in caller order.
        INDArray assembled = null;
        try {
            for (DecodeGroup group : execGroups) {
                INDArray groupLogits = executeDecodeGroup(group, false);
                try {
                    long vocab = groupLogits.rank() == 2 ? groupLogits.size(1) : groupLogits.length();
                    if (assembled == null) {
                        assembled = Nd4j.createUninitialized(groupLogits.dataType(), n, vocab);
                    }
                    for (int g = 0; g < group.activeRequestIndices.length; g++) {
                        int callerIdx = group.activeRequestIndices[g];
                        INDArray srcRow = groupLogits.rank() == 2 ? groupLogits.getRow(g) : groupLogits;
                        assembled.getRow(callerIdx).assign(srcRow);
                    }
                } finally {
                    safeClose(groupLogits);
                }
            }
            return assembled;
        } catch (Throwable t) {
            safeClose(assembled);
            throw t;
        }
    }

    /**
     * Partition {@code activeSlots} into the minimum number of zero-copy contiguous sub-slab
     * execution groups {@code [startLane, startLane + span)} that:
     * <ol>
     *   <li>Never include any occupied non-active slot (protecting in-progress PREFILL slots).</li>
     *   <li>Pad to {@code bucketBatchSize} whenever safe unoccupied lanes are available, maximizing
     *       DSP plan cache reuse for {@code C2/C4/C8}.</li>
     *   <li>Split heterogeneous positions cleanly into equal-position groups when
     *       {@code allowPerBatchPositions == false}.</li>
     * </ol>
     */
    public static List<DecodeGroup> planDecodeGroups(int[] activeSlots,
                                                     int[] inputTokenIds,
                                                     int[] positions,
                                                     int bucketBatchSize,
                                                     boolean[] slotOccupied,
                                                     int maxStreams,
                                                     boolean allowPerBatchPositions) {
        int n = activeSlots.length;
        // Sort active entries by slot index to find contiguous runs in the [maxStreams, ...] slab.
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Integer.compare(activeSlots[a], activeSlots[b]));

        boolean[] isActiveLane = new boolean[maxStreams];
        for (int s : activeSlots) {
            isActiveLane[s] = true;
        }

        List<List<Integer>> runs = new ArrayList<>();
        List<Integer> current = new ArrayList<>();
        for (int idx : order) {
            if (current.isEmpty()) {
                current.add(idx);
                continue;
            }
            int prevIdx = current.get(current.size() - 1);
            int prevSlot = activeSlots[prevIdx];
            int curSlot = activeSlots[idx];

            boolean safeGap = true;
            for (int lane = prevSlot + 1; lane < curSlot; lane++) {
                if (slotOccupied[lane] && !isActiveLane[lane]) {
                    safeGap = false;
                    break;
                }
            }
            boolean positionCompatible = allowPerBatchPositions || (positions[prevIdx] == positions[idx]);
            if (safeGap && positionCompatible) {
                current.add(idx);
            } else {
                runs.add(current);
                current = new ArrayList<>();
                current.add(idx);
            }
        }
        if (!current.isEmpty()) {
            runs.add(current);
        }

        int targetBucket = Math.max(1, Math.min(bucketBatchSize, maxStreams));
        List<DecodeGroup> groups = new ArrayList<>(runs.size());
        for (List<Integer> run : runs) {
            int minSlot = activeSlots[run.get(0)];
            int maxSlot = activeSlots[run.get(run.size() - 1)];
            int startLane = minSlot;
            int endLane = maxSlot + 1; // exclusive

            // When all active requests fit in a single run, expand into adjacent unoccupied FREE
            // lanes up to targetBucket (preferring startLane == 0) so DSP reuses the cached bucket plan.
            if (runs.size() == 1 && (endLane - startLane) < targetBucket) {
                int desiredEnd = Math.max(endLane, targetBucket);
                if (desiredEnd <= maxStreams && isRangeSafeForPadding(0, desiredEnd, slotOccupied, isActiveLane)) {
                    startLane = 0;
                    endLane = desiredEnd;
                } else {
                    while ((endLane - startLane) < targetBucket && endLane < maxStreams
                            && (!slotOccupied[endLane] || isActiveLane[endLane])) {
                        endLane++;
                    }
                    while ((endLane - startLane) < targetBucket && startLane > 0
                            && (!slotOccupied[startLane - 1] || isActiveLane[startLane - 1])) {
                        startLane--;
                    }
                }
            }

            int span = endLane - startLane;
            int[] reqIndices = new int[run.size()];
            int[] laneToks = new int[span];
            int[] lanePos = new int[span];
            boolean[] laneAct = new boolean[span];

            int firstPos = positions[run.get(0)];
            boolean allEqual = true;
            for (int r = 0; r < run.size(); r++) {
                int reqIdx = run.get(r);
                reqIndices[r] = reqIdx;
                int rel = activeSlots[reqIdx] - startLane;
                laneAct[rel] = true;
                laneToks[rel] = inputTokenIds[reqIdx];
                lanePos[rel] = positions[reqIdx];
                if (positions[reqIdx] != firstPos) {
                    allEqual = false;
                }
            }
            // Give FREE padding lanes a valid in-range position (commonPos when allEqual so equal-pos
            // scalar fast path stays active even with padded FREE lanes!).
            for (int b = 0; b < span; b++) {
                if (!laneAct[b]) {
                    laneToks[b] = 0;
                    lanePos[b] = allEqual ? firstPos : 0;
                }
            }
            groups.add(new DecodeGroup(startLane, span, reqIndices, lanePos, laneToks, laneAct, allEqual, firstPos));
        }
        return groups;
    }

    private static boolean isRangeSafeForPadding(int start, int endExclusive,
                                                 boolean[] slotOccupied, boolean[] isActiveLane) {
        for (int lane = start; lane < endExclusive; lane++) {
            if (slotOccupied[lane] && !isActiveLane[lane]) {
                return false;
            }
        }
        return true;
    }

    private HybridBucketFeeds acquireBucketFeeds(int batchSize, boolean useRank1Positions) {
        int key = (batchSize << 1) | (useRank1Positions ? 1 : 0);
        HybridBucketFeeds existing = decodeBucketFeeds.get(key);
        if (existing != null && !existing.inputIds.wasClosed()) {
            reusableFeedHits++;
            return existing;
        }
        HybridBucketFeeds created = new HybridBucketFeeds(
                decoder, batchSize, useRank1Positions, hasPosOffset, hasCachePos, hasActualSeqLen, pleHasher);
        decodeBucketFeeds.put(key, created);
        return created;
    }

    /**
     * Execute {@code decoder} through a dedicated {@link InferenceSession} (matching
     * {@link GenerationPipeline}'s session-isolated contract) so prefill and each decode batch
     * bucket ({@code B=1,2,4,8}) retain their own captured CUDA graphs without resetting each other.
     */
    private static Map<String, INDArray> outputWithSession(
            InferenceSession session, Map<String, INDArray> placeholders, List<String> outputs) {
        for (INDArray array : placeholders.values()) {
            if (array != null) {
                array.setCloseable(false);
            }
        }
        try {
            ExecutionResult result = session.output(
                    outputs,
                    placeholders,
                    Collections.emptyMap(),
                    null,
                    Collections.emptyList(),
                    Collections.emptyList(),
                    At.defaultAt());
            if (result.getOutputs() != null) {
                return ExecutionResult.unpack(result.getOutputs());
            }
            Map<String, INDArray> unpacked = new LinkedHashMap<>();
            if (result.getValueOutputs() != null) {
                result.getValueOutputs().forEach((name, value) ->
                        unpacked.put(name, value != null ? value.getTensorValue() : null));
            }
            return unpacked;
        } finally {
            for (INDArray array : placeholders.values()) {
                if (array != null) {
                    try {
                        array.setCloseable(true);
                    } catch (Exception ignored) {
                    }
                }
            }
        }
    }

    private INDArray executeDecodeGroup(DecodeGroup group, boolean scatterToCallerIndices) {
        decodeGroupExecutions++;
        int B = group.span;
        if (B > 1 && group.activeRequestIndices.length > 1) {
            multiStreamBatchedGroupExecutions++;
        }
        if (!group.allEqualPosition) {
            heterogeneousBatchGroupExecutions++;
        }

        // Round 187 C++ contract: scalar [1] / rank-0 when B==1 or equal-position without
        // heterogeneous positions; rank-1 [B] INT64 when B > 1 with heterogeneous positions.
        boolean useRank1Positions = B > 1 && perBatchPositionsEnabled && !group.allEqualPosition;
        HybridBucketFeeds bucketFeeds = acquireBucketFeeds(B, useRank1Positions);
        bucketFeeds.updateAndSync(group, pleHasher, slotPleHistory);

        INDArray causalMask = null;
        boolean ownsCausalMask = false;
        Map<String, INDArray> out = null;

        try {
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put(inputIdsName, bucketFeeds.inputIds);
            if (bucketFeeds.pleIds != null) {
                feeds.put(PleNgramHasher.PLE_NGRAM_IDS_INPUT, bucketFeeds.pleIds);
            }
            if (bucketFeeds.posOffset != null) {
                feeds.put(posOffsetName, bucketFeeds.posOffset);
            }
            if (bucketFeeds.cachePos != null) {
                feeds.put(cachePosName, bucketFeeds.cachePos);
            }
            if (bucketFeeds.actualSeqLen != null) {
                feeds.put(ACTUAL_SEQUENCE_LENGTH_NAME, bucketFeeds.actualSeqLen);
            }
            if (hasCausalMask) {
                if (elideCausalMask) {
                    causalMask = emptyCausalMask;
                } else {
                    causalMask = buildBatchedDecodeCausalMask(group, maxKvLen, maskDtype);
                    ownsCausalMask = true;
                }
                feeds.put(causalMaskName, causalMask);
            }
            if (hasRecurrentCommit) {
                feeds.put(ModelIOConfig.RECURRENT_STATE_COMMIT_NAME, recurrentCommitFlag);
            }

            int endLane = group.startLane + B;
            boolean useSingleStaging = (maxStreams > 1 && B == 1);
            if (useSingleStaging) {
                prepareSingleSlotStagingForInput(group.startLane, group.lanePositions[0]);
            } else if (singleSlotStagingOwner >= group.startLane && singleSlotStagingOwner < endLane) {
                // Flush the staged slot's dirty KV/recurrent state into the slab once before the
                // B > 1 batched step executes directly on the zero-copy offset-0 slab.
                flushSingleSlotStagingIfDirty();
            }
            for (Map.Entry<String, INDArray> e : kvSlabs.entrySet()) {
                INDArray target = useSingleStaging
                        ? singleSlotKvStaging.get(e.getKey())
                        : getOrCreateSlabView(e.getKey(), e.getValue(), group.startLane, endLane);
                feeds.put(e.getKey(), target);
            }
            for (RecurrentSlotSpec spec : recurrentSpecs) {
                INDArray target = useSingleStaging
                        ? singleSlotRecurrentStaging.get(spec.pair.inputName)
                        : getOrCreateSlabView(spec.pair.inputName, recurrentSlabs.get(spec.pair.inputName),
                                group.startLane, endLane);
                feeds.put(spec.pair.inputName, target);
            }

            out = outputWithSession(bucketFeeds.session, feeds, cachedRequestedOutputs);

            for (RecurrentSlotSpec spec : recurrentSpecs) {
                if (spec.inPlace) {
                    continue;
                }
                INDArray stateOut = out.get(spec.pair.outputName);
                if (stateOut != null) {
                    INDArray targetView = feeds.get(spec.pair.inputName);
                    targetView.assign(stateOut);
                }
            }
            if (useSingleStaging) {
                // Keep updated single-slot state hot in offset-0 staging; flush lazily only on
                // slot switch or before a B > 1 batched decode step touches this lane.
                markSingleSlotStagingDirty(group.startLane, group.lanePositions[0], group.lanePositions[0] + 1);
            } else if (singleSlotStagingOwner >= group.startLane && singleSlotStagingOwner < endLane) {
                // Slab state advanced in place directly; invalidate cached staging copy for that slot.
                singleSlotStagingOwner = -1;
                singleSlotStagingSyncedKvLen = 0;
                singleSlotStagingDirty = false;
                singleSlotStagingDirtyKvStart = Integer.MAX_VALUE;
                singleSlotStagingDirtyKvEnd = 0;
            }

            for (int b = 0; b < B; b++) {
                if (group.laneActive[b]) {
                    slotPositions[group.startLane + b] = group.lanePositions[b] + 1;
                }
            }

            INDArray logits = out.get(logitsName);
            if (logits == null && !out.isEmpty()) {
                logits = out.get(cachedRequestedOutputs.get(0));
            }
            return extractGroupActiveLogits(logits, group, scatterToCallerIndices);
        } finally {
            closeOutputMap(out);
            if (ownsCausalMask) {
                safeClose(causalMask);
            }
        }
    }

    private static INDArray buildPositionTensor(DecodeGroup group, boolean useRank1) {
        if (!useRank1) {
            return Nd4j.scalar(DataType.INT64, (long) group.commonPosition);
        }
        long[] vals = new long[group.span];
        for (int b = 0; b < group.span; b++) {
            vals[b] = group.lanePositions[b];
        }
        return Nd4j.createFromArray(vals);
    }

    private static INDArray buildPrefillChunkCausalMask(int startPosition, int chunkLen,
                                                        int maxKvLen, DataType dtype) {
        if (startPosition == 0) {
            return DecoderInputBuilder.buildInGraphCausalMask(chunkLen, maxKvLen, dtype);
        }
        float[] flat = new float[chunkLen * maxKvLen];
        Arrays.fill(flat, ModelIOConfig.MASK_FILL);
        for (int q = 0; q < chunkLen; q++) {
            int maxAllowed = Math.min(maxKvLen - 1, startPosition + q);
            int rowBase = q * maxKvLen;
            Arrays.fill(flat, rowBase, rowBase + maxAllowed + 1, 0.0f);
        }
        INDArray f32 = Nd4j.createFromArray(flat).reshape('c', 1, 1, chunkLen, maxKvLen);
        if (dtype == DataType.FLOAT) {
            return f32;
        }
        try {
            return f32.castTo(dtype);
        } finally {
            f32.close();
        }
    }

    private static INDArray buildBatchedDecodeCausalMask(DecodeGroup group, int maxKvLen, DataType dtype) {
        int B = group.span;
        if (group.allEqualPosition) {
            INDArray single = DecoderInputBuilder.buildInGraphDecodeMask(group.commonPosition, maxKvLen, dtype);
            if (B == 1) {
                return single;
            }
            try {
                return Nd4j.tile(single, B, 1, 1, 1);
            } finally {
                single.close();
            }
        }
        float[] flat = new float[B * maxKvLen];
        Arrays.fill(flat, ModelIOConfig.MASK_FILL);
        for (int b = 0; b < B; b++) {
            int maxAllowed = Math.min(maxKvLen - 1, Math.max(0, group.lanePositions[b]));
            int rowBase = b * maxKvLen;
            Arrays.fill(flat, rowBase, rowBase + maxAllowed + 1, 0.0f);
        }
        INDArray f32 = Nd4j.createFromArray(flat).reshape('c', B, 1, 1, maxKvLen);
        if (dtype == DataType.FLOAT) {
            return f32;
        }
        try {
            return f32.castTo(dtype);
        } finally {
            f32.close();
        }
    }

    private List<String> buildRequestedOutputs() {
        List<String> outs = new ArrayList<>(1 + recurrentSpecs.size());
        outs.add(logitsName);
        for (RecurrentSlotSpec spec : recurrentSpecs) {
            if (!spec.inPlace && spec.pair.outputName != null) {
                outs.add(spec.pair.outputName);
            }
        }
        return outs;
    }

    private void markSingleSlotStagingDirty(int slotIdx, int startPos, int endPos) {
        singleSlotStagingOwner = slotIdx;
        singleSlotStagingSyncedKvLen = endPos;
        singleSlotStagingDirty = true;
        if (startPos < singleSlotStagingDirtyKvStart) {
            singleSlotStagingDirtyKvStart = startPos;
        }
        if (endPos > singleSlotStagingDirtyKvEnd) {
            singleSlotStagingDirtyKvEnd = endPos;
        }
    }

    private void flushSingleSlotStagingIfDirty() {
        if (!singleSlotStagingDirty || singleSlotStagingOwner < 0) {
            return;
        }
        int owner = singleSlotStagingOwner;
        if (owner >= maxStreams || !slotOccupied[owner]) {
            singleSlotStagingOwner = -1;
            singleSlotStagingSyncedKvLen = 0;
            singleSlotStagingDirty = false;
            singleSlotStagingDirtyKvStart = Integer.MAX_VALUE;
            singleSlotStagingDirtyKvEnd = 0;
            return;
        }
        int start = Math.max(0, singleSlotStagingDirtyKvStart);
        int end = Math.min(maxKvLen, singleSlotStagingDirtyKvEnd);
        int len = Math.max(0, end - start);
        commitSingleSlotStagingToSlab(owner, start, len);
        stagingFlushes++;
        singleSlotStagingDirty = false;
        singleSlotStagingDirtyKvStart = Integer.MAX_VALUE;
        singleSlotStagingDirtyKvEnd = 0;
    }

    private void prepareSingleSlotStagingForInput(int slotIdx, int validKvLen) {
        if (singleSlotStagingOwner == slotIdx && singleSlotStagingSyncedKvLen == validKvLen) {
            return; // Staging already holds this exact slot's live KV & recurrent state.
        }
        if (singleSlotStagingOwner >= 0) {
            flushSingleSlotStagingIfDirty();
        }
        if (validKvLen <= 0) {
            for (RecurrentSlotSpec spec : recurrentSpecs) {
                if (spec.pair.isQsaKeyCache()) {
                    continue;
                }
                INDArray stage = singleSlotRecurrentStaging.get(spec.pair.inputName);
                if (stage != null && !stage.wasClosed()) {
                    stage.assign(0);
                }
            }
            singleSlotStagingOwner = slotIdx;
            singleSlotStagingSyncedKvLen = 0;
            singleSlotStagingDirty = false;
            singleSlotStagingDirtyKvStart = Integer.MAX_VALUE;
            singleSlotStagingDirtyKvEnd = 0;
            return;
        }
        // Copy only the active prefix [0 .. validKvLen) from slab[slotIdx] into offset-0 staging.
        for (Map.Entry<String, INDArray> e : kvSlabs.entrySet()) {
            INDArray slab = e.getValue();
            INDArray stage = singleSlotKvStaging.get(e.getKey());
            INDArray src = slab.get(
                    NDArrayIndex.interval(slotIdx, slotIdx + 1),
                    NDArrayIndex.interval(0, validKvLen),
                    NDArrayIndex.all(),
                    NDArrayIndex.all());
            INDArray dst = stage.get(
                    NDArrayIndex.interval(0, 1),
                    NDArrayIndex.interval(0, validKvLen),
                    NDArrayIndex.all(),
                    NDArrayIndex.all());
            dst.assign(src);
        }
        for (RecurrentSlotSpec spec : recurrentSpecs) {
            INDArray slab = recurrentSlabs.get(spec.pair.inputName);
            INDArray stage = singleSlotRecurrentStaging.get(spec.pair.inputName);
            if (spec.pair.isQsaKeyCache()) {
                INDArray src = slab.get(
                        NDArrayIndex.interval(slotIdx, slotIdx + 1),
                        NDArrayIndex.interval(0, validKvLen),
                        NDArrayIndex.all());
                INDArray dst = stage.get(
                        NDArrayIndex.interval(0, 1),
                        NDArrayIndex.interval(0, validKvLen),
                        NDArrayIndex.all());
                dst.assign(src);
            } else {
                stage.assign(getOrCreateSlabView(spec.pair.inputName, slab, slotIdx, slotIdx + 1));
            }
        }
        singleSlotStagingOwner = slotIdx;
        singleSlotStagingSyncedKvLen = validKvLen;
        singleSlotStagingDirty = false;
        singleSlotStagingDirtyKvStart = Integer.MAX_VALUE;
        singleSlotStagingDirtyKvEnd = 0;
    }

    private void commitSingleSlotStagingToSlab(int slotIdx, int startPosition, int writtenLen) {
        int endPos = startPosition + writtenLen;
        if (writtenLen > 0) {
            for (Map.Entry<String, INDArray> e : kvSlabs.entrySet()) {
                INDArray slab = e.getValue();
                INDArray stage = singleSlotKvStaging.get(e.getKey());
                INDArray src = stage.get(
                        NDArrayIndex.interval(0, 1),
                        NDArrayIndex.interval(startPosition, endPos),
                        NDArrayIndex.all(),
                        NDArrayIndex.all());
                INDArray dst = slab.get(
                        NDArrayIndex.interval(slotIdx, slotIdx + 1),
                        NDArrayIndex.interval(startPosition, endPos),
                        NDArrayIndex.all(),
                        NDArrayIndex.all());
                dst.assign(src);
            }
        }
        for (RecurrentSlotSpec spec : recurrentSpecs) {
            INDArray slab = recurrentSlabs.get(spec.pair.inputName);
            INDArray stage = singleSlotRecurrentStaging.get(spec.pair.inputName);
            if (spec.pair.isQsaKeyCache()) {
                if (writtenLen > 0) {
                    INDArray src = stage.get(
                            NDArrayIndex.interval(0, 1),
                            NDArrayIndex.interval(startPosition, endPos),
                            NDArrayIndex.all());
                    INDArray dst = slab.get(
                            NDArrayIndex.interval(slotIdx, slotIdx + 1),
                            NDArrayIndex.interval(startPosition, endPos),
                            NDArrayIndex.all());
                    dst.assign(src);
                }
            } else {
                getOrCreateSlabView(spec.pair.inputName, slab, slotIdx, slotIdx + 1).assign(stage);
            }
        }
    }

    private void resetSlotRecurrentState(int slotIdx) {
        for (RecurrentSlotSpec spec : recurrentSpecs) {
            if (spec.pair.isQsaKeyCache()) {
                // QSA indexer key cache is strictly causally bounded by position; skip zeroing maxKvLen.
                continue;
            }
            INDArray slab = recurrentSlabs.get(spec.pair.inputName);
            if (slab != null && !slab.wasClosed()) {
                getOrCreateSlabView(spec.pair.inputName, slab, slotIdx, slotIdx + 1).assign(0);
            }
        }
    }

    private INDArray getOrCreateSlabView(String name, INDArray slab, int startLane, int endLaneExclusive) {
        if (startLane == 0 && endLaneExclusive == maxStreams) {
            return slab;
        }
        String key = name + "#" + startLane + ":" + endLaneExclusive;
        INDArray cached = cachedSlabViews.get(key);
        if (cached != null && !cached.wasClosed()) {
            return cached;
        }
        INDArray view = sliceBatchContiguous(slab, startLane, endLaneExclusive);
        cachedSlabViews.put(key, view);
        return view;
    }

    private static INDArray sliceBatchContiguous(INDArray slab, int startLane, int endLaneExclusive) {
        int rank = slab.rank();
        INDArrayIndex[] idx = new INDArrayIndex[rank];
        idx[0] = NDArrayIndex.interval(startLane, endLaneExclusive);
        for (int d = 1; d < rank; d++) {
            idx[d] = NDArrayIndex.all();
        }
        return slab.get(idx);
    }

    private static INDArray extractLastPositionLogits1D(INDArray logits) {
        if (logits.rank() == 3) {
            long last = logits.size(1) - 1;
            return logits.get(NDArrayIndex.point(0), NDArrayIndex.point(last), NDArrayIndex.all()).dup('c');
        }
        if (logits.rank() == 2) {
            return logits.getRow(logits.size(0) - 1).dup('c');
        }
        return logits.dup('c');
    }

    private static INDArray extractGroupActiveLogits(INDArray logits, DecodeGroup group,
                                                     boolean scatterToCallerIndices) {
        long vocab = logits.size(logits.rank() - 1);
        int activeCount = group.activeRequestIndices.length;
        // Fast path when active slots sit contiguously at [0 .. activeCount) in caller order.
        boolean identityPrefix = (activeCount <= group.span);
        if (identityPrefix) {
            for (int i = 0; i < activeCount; i++) {
                if (!group.laneActive[i] || (scatterToCallerIndices && group.activeRequestIndices[i] != i)) {
                    identityPrefix = false;
                    break;
                }
            }
        }
        if (identityPrefix) {
            if (logits.rank() == 3) {
                long lastSeq = logits.size(1) - 1;
                INDArray sliced = logits.get(
                        NDArrayIndex.interval(0, activeCount),
                        NDArrayIndex.point(lastSeq),
                        NDArrayIndex.all()).dup('c');
                return sliced.rank() == 2 ? sliced : sliced.reshape('c', activeCount, vocab);
            }
            if (logits.rank() == 2 && logits.size(0) == activeCount) {
                return logits.dup('c');
            }
        }

        INDArray result = Nd4j.createUninitialized(logits.dataType(), activeCount, vocab);
        try {
            long lastSeq = logits.rank() == 3 ? (logits.size(1) - 1) : 0L;
            int writeIdx = 0;
            for (int b = 0; b < group.span; b++) {
                if (!group.laneActive[b]) {
                    continue;
                }
                int dstRow = scatterToCallerIndices ? group.activeRequestIndices[writeIdx] : writeIdx;
                writeIdx++;
                INDArray srcRow;
                if (logits.rank() == 3) {
                    srcRow = logits.get(NDArrayIndex.point(b), NDArrayIndex.point(lastSeq), NDArrayIndex.all());
                } else if (logits.rank() == 2) {
                    srcRow = logits.getRow(b);
                } else {
                    srcRow = logits;
                }
                result.getRow(dstRow).assign(srcRow);
            }
            return result;
        } catch (Throwable t) {
            safeClose(result);
            throw t;
        }
    }

    private void validateSlotIdx(int slotIdx) {
        if (slotIdx < 0 || slotIdx >= maxStreams) {
            throw new IllegalArgumentException("slotIdx " + slotIdx + " out of range [0, " + maxStreams + ")");
        }
    }

    private static void closeOutputMap(Map<String, INDArray> out) {
        if (out == null) {
            return;
        }
        for (INDArray arr : out.values()) {
            safeClose(arr);
        }
    }

    private static void safeClose(INDArray arr) {
        if (arr != null && !arr.wasClosed()) {
            try {
                arr.close();
            } catch (Exception ignored) {
            }
        }
    }

    // ── Read-only accessors for diagnostics & verification tests ─────────────────────────

    public int getMaxStreams() {
        return maxStreams;
    }

    public int getMaxKvLen() {
        return maxKvLen;
    }

    public boolean isPerBatchPositionsEnabled() {
        return perBatchPositionsEnabled;
    }

    public boolean isElideCausalMask() {
        return elideCausalMask;
    }

    public boolean isQuantizedKv() {
        return quantizedKv;
    }

    public boolean hasPleHasher() {
        return pleHasher != null;
    }

    public int getKvTensorCount() {
        return kvInputs != null ? (kvInputs.keyNames.size() + kvInputs.valueNames.size()) : 0;
    }

    public int getRecurrentTensorCount() {
        return recurrentSpecs.size();
    }

    public boolean isSlabsAllocated() {
        return slabsAllocated;
    }

    public boolean isClosed() {
        return closed;
    }

    public long getPrefillChunkCalls() {
        return prefillChunkCalls;
    }

    public long getDecodeBatchCalls() {
        return decodeBatchCalls;
    }

    public long getDecodeGroupExecutions() {
        return decodeGroupExecutions;
    }

    public long getMultiStreamBatchedGroupExecutions() {
        return multiStreamBatchedGroupExecutions;
    }

    public long getHeterogeneousBatchGroupExecutions() {
        return heterogeneousBatchGroupExecutions;
    }

    public boolean hasInPlaceGdnCommit() {
        return hasInPlaceGdnCommit;
    }

    public long getReusableFeedHits() {
        return reusableFeedHits;
    }

    public long getStagingFlushes() {
        return stagingFlushes;
    }
}
