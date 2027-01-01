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
import org.bytedeco.javacpp.Pointer;
import org.nd4j.autodiff.listeners.At;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.config.ExecutionResult;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.shape.Permute;
import org.nd4j.linalg.api.ops.impl.shape.Transpose;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DFlashCandidateSelect;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Per-session runtime state for a DFlash2 parallel block-diffusion drafter ({@code speculatorType = 4})
 * attached onto a target {@link SameDiff} decoder.
 *
 * <p>Owns two isolated {@link InferenceSession}s sharing the target decoder's immutable weights:</p>
 * <ul>
 *   <li>{@code draftSession}: frozen at fixed block width {@code [1, blockSize]}, executing the
 *       {@code L}-layer DFlash2 transformer + {@code dflash_grouped_conv} + shared LM head +
 *       {@code dflash_candidate_select} to emit {@code dflash_draft_ids [1, blockSize-1]}.</li>
 *   <li>{@code kvSession}: frozen at fixed block width {@code [1, blockSize, hiddenD]}, projecting
 *       committed target context hidden states into per-layer {@code dflash_ctx_k_{l}} /
 *       {@code dflash_ctx_v_{l}} rows scattered into {@code kvBuffers} by the native decode loop.</li>
 * </ul>
 */
@Slf4j
final class DFlash2SessionState implements AutoCloseable {

    static final String DFLASH_META_VAR = "dflash_meta";
    static final String DFLASH_TARGET_HIDDEN_OUT = "dflash_target_hidden_states";
    static final String DFLASH_INPUT_IDS_IN = "dflash_input_ids";
    static final String DFLASH_ANCHOR_ID_IN = "dflash_anchor_id";
    static final String DFLASH_POSITION_OFFSET_IN = "dflash_position_offset";
    static final String DFLASH_CACHE_POSITION_IN = "dflash_cache_position";
    static final String DFLASH_CAUSAL_MASK_IN = "dflash_causal_mask";
    static final String DFLASH_MTP_LOGITS_IN = "dflash_mtp_logits";
    static final String DFLASH_DRAFT_LOGITS_NAME = "dflash_draft_logits";
    static final String DFLASH_DRAFT_REFINED_LOGITS_OUT = "dflash_draft_refined_logits";
    static final String DFLASH_DRAFT_CONFIDENCE_OUT = "dflash_draft_confidence";
    static final String DFLASH_DRAFT_IDS_OUT = "dflash_draft_ids";
    static final String DSPARK_CONFIDENCE_THRESHOLD_PROP = "nd4j.dspark.confidenceThreshold";
    static final String DSPARK_MIN_DRAFT_TOKENS_PROP = "nd4j.dspark.minDraftTokens";
    static final String DFLASH_VOCAB_SHORTLIST_VAR = "dflash.vocab_shortlist";
    static final String DFLASH_SHORTLIST_LM_HEAD_VAR = "dflash.shortlist_lm_head.weight";
    static final String MOHP_SYS_PROP = "nd4j.dflash2.mohp";
    static final String MOHP_WEIGHT_PROP = "nd4j.dflash2.mohpWeight";
    static final String MOHP_SHARPNESS_PROP = "nd4j.dflash2.mohpSharpness";
    static final String MOHP_EXTRA_PROP = "nd4j.dflash2.mohpExtraCandidates";
    static final String VOCAB_SHORTLIST_PROP = "nd4j.dflash2.vocabShortlist";
    static final String VOCAB_SHORTLIST_PATH_PROP = "nd4j.dflash2.vocabShortlistPath";
    static final String VOCAB_SHORTLIST_PATH_ENV = "ND4J_DFLASH2_VOCAB_SHORTLIST_PATH";
    static final double DEFAULT_MOHP_WEIGHT = 0.30;
    static final double DEFAULT_MOHP_SHARPNESS = 1.75;
    static final int DEFAULT_MOHP_EXTRA_CANDIDATES = 2;
    static final String DFLASH_KV_CTX_HIDDEN_IN = "dflash_kv_ctx_hidden";
    static final String DFLASH_KV_POS_OFFSET_IN = "dflash_kv_position_offset";

    static String pastKeyName(int layer) {
        return "dflash_past_key_values." + layer + ".key";
    }

    static String pastValueName(int layer) {
        return "dflash_past_key_values." + layer + ".value";
    }

    static String ctxKeyOutName(int layer) {
        return "dflash_ctx_k_" + layer;
    }

    static String ctxValueOutName(int layer) {
        return "dflash_ctx_v_" + layer;
    }

    static boolean hasDflash2Graph(SameDiff decoder) {
        return decoder != null
                && decoder.hasVariable(DFLASH_META_VAR)
                && decoder.hasVariable(DFLASH_TARGET_HIDDEN_OUT)
                && decoder.hasVariable(DFLASH_INPUT_IDS_IN)
                && decoder.hasVariable(DFLASH_ANCHOR_ID_IN)
                && decoder.hasVariable(DFLASH_POSITION_OFFSET_IN)
                && decoder.hasVariable(DFLASH_CACHE_POSITION_IN)
                && decoder.hasVariable(DFLASH_CAUSAL_MASK_IN)
                && decoder.hasVariable(DFLASH_DRAFT_IDS_OUT)
                && decoder.hasVariable(DFLASH_KV_CTX_HIDDEN_IN)
                && decoder.hasVariable(DFLASH_KV_POS_OFFSET_IN);
    }

    static long[] readMeta(SameDiff decoder) {
        SDVariable metaVar = decoder.getVariable(DFLASH_META_VAR);
        if (metaVar == null || metaVar.getArr() == null || metaVar.getArr().length() < 6) {
            throw new IllegalStateException("DFlash2 graph has invalid dflash_meta constant");
        }
        return metaVar.getArr().castTo(DataType.INT64).data().asLong();
    }

    static List<String> allMutablePlaceholderNames(SameDiff decoder) {
        List<String> names = new ArrayList<>();
        if (!hasDflash2Graph(decoder)) {
            return names;
        }
        names.add(DFLASH_INPUT_IDS_IN);
        names.add(DFLASH_ANCHOR_ID_IN);
        names.add(DFLASH_POSITION_OFFSET_IN);
        names.add(DFLASH_CACHE_POSITION_IN);
        names.add(DFLASH_CAUSAL_MASK_IN);
        if (decoder.hasVariable(DFLASH_MTP_LOGITS_IN)) {
            names.add(DFLASH_MTP_LOGITS_IN);
        }
        names.add(DFLASH_KV_CTX_HIDDEN_IN);
        names.add(DFLASH_KV_POS_OFFSET_IN);
        long[] meta = readMeta(decoder);
        int numLayers = (int) meta[2];
        for (int l = 0; l < numLayers; l++) {
            names.add(pastKeyName(l));
            names.add(pastValueName(l));
        }
        return names;
    }

    private final SameDiff decoder;
    final int blockSize;
    final long maskTokenId;
    final int numLayers;
    final int slidingWindow;
    final int numKvHeads;
    final int headDim;
    final boolean isDspark;
    final boolean hasConfidenceHead;
    final boolean sampleFromAnchor;
    final int markovRank;
    final DataType kvDtype;
    final long kvCap;

    private InferenceSession draftSession;
    private DynamicShapePlanExecutor draftExecutor;
    private Pointer draftPlanHandle;
    private Pointer draftContextHandle;
    private int draftNumPlanExternalInputs;
    private int draftNumPlanOutputs;
    private int draftInputIdsExtIdx = -1;
    private int draftAnchorIdExtIdx = -1;
    private int draftCausalMaskExtIdx = -1;
    private int draftPosOffsetExtIdx = -1;
    private int draftCachePosExtIdx = -1;
    private int draftMtpLogitsExtIdx = -1;
    private int draftIdsOutputIdx = -1;
    private int[] draftKvInputExtIndices;

    private InferenceSession kvSession;
    private DynamicShapePlanExecutor kvExecutor;
    private Pointer kvPlanHandle;
    private Pointer kvContextHandle;
    private int kvNumPlanExternalInputs;
    private int kvNumPlanOutputs;
    private int kvCtxHiddenExtIdx = -1;
    private int kvPosOffsetExtIdx = -1;
    private int[] kvOutputIndices;

    private final Map<String, INDArray> kvBuffers = new LinkedHashMap<>();
    private INDArray draftInputIds;
    private INDArray draftAnchorId;
    private INDArray draftPosOffset;
    private INDArray draftCachePos;
    private INDArray draftCausalMask;
    private INDArray draftMtpLogits;
    private INDArray kvCtxHidden;
    private INDArray kvPosOffset;

    private volatile boolean closed;

    private DFlash2SessionState(SameDiff decoder, long maxKvLen) {
        this.decoder = decoder;
        long[] meta = readMeta(decoder);
        this.blockSize = (int) meta[0];
        this.maskTokenId = meta[1];
        this.numLayers = (int) meta[2];
        this.slidingWindow = (int) meta[3];
        this.numKvHeads = (int) meta[4];
        this.headDim = (int) meta[5];
        this.isDspark = meta.length > 6 && meta[6] != 0L;
        this.hasConfidenceHead = meta.length > 7 && meta[7] != 0L;
        this.sampleFromAnchor = meta.length > 8 && meta[8] != 0L;
        this.markovRank = meta.length > 9 ? (int) meta[9] : 0;
        this.kvDtype = decoder.getVariable(DFLASH_KV_CTX_HIDDEN_IN).dataType();
        // Extra blockSize slots ensure currentPosition + blockSize <= kvCap for every admitted position.
        this.kvCap = maxKvLen + blockSize;
        for (int l = 0; l < numLayers; l++) {
            kvBuffers.put(pastKeyName(l), Nd4j.zeros(kvDtype, 1, kvCap, numKvHeads, headDim));
            kvBuffers.put(pastValueName(l), Nd4j.zeros(kvDtype, 1, kvCap, numKvHeads, headDim));
        }
    }

    static DFlash2SessionState createOrReuse(SameDiff decoder, DFlash2SessionState retained, long maxKvLen) {
        if (retained != null && !retained.closed && retained.kvCap == maxKvLen + retained.blockSize) {
            return retained;
        }
        return new DFlash2SessionState(decoder, maxKvLen);
    }

    boolean hasAllocatedKvBuffers() {
        return !closed && kvBuffers.size() == 2 * numLayers;
    }

    /**
     * Materializes the subset of {@code targetHiddenChunk} (covering positions
     * {@code [chunkOffset, chunkOffset + actualChunkLen)}) that falls within the active sliding
     * window {@code [tailStart, actualPrefillLen]} into this session's DFlash2 KV cache buffers.
     */
    void materializeContextRange(INDArray targetHiddenChunk, int chunkOffset, int actualChunkLen, int tailStart) {
        if (targetHiddenChunk == null || actualChunkLen <= 0) {
            return;
        }
        int startPos = Math.max(chunkOffset, tailStart);
        int endPos = chunkOffset + actualChunkLen;
        if (startPos >= endPos) {
            return;
        }
        int localStart = startPos - chunkOffset;
        int len = endPos - startPos;
        INDArray slice = targetHiddenChunk.get(
                NDArrayIndex.all(),
                NDArrayIndex.interval(localStart, localStart + len),
                NDArrayIndex.all()).dup('c');
        if (slice.dataType() != kvDtype) {
            INDArray cast = slice.castTo(kvDtype);
            slice.close();
            slice = cast;
        }

        List<String> kvOuts = kvOutputNames();
        InferenceSession prefillSession = decoder.getInferenceFactory().create(decoder);
        INDArray posScalar = Nd4j.scalar(DataType.INT64, (long) startPos);
        try {
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put(DFLASH_KV_CTX_HIDDEN_IN, slice);
            inputs.put(DFLASH_KV_POS_OFFSET_IN, posScalar);
            Map<String, INDArray> outs = runSession(prefillSession, inputs, kvOuts);
            try {
                for (int l = 0; l < numLayers; l++) {
                    INDArray kOut = outs.get(ctxKeyOutName(l));
                    INDArray vOut = outs.get(ctxValueOutName(l));
                    if (kOut == null || vOut == null) {
                        throw new IllegalStateException("DFlash2 KV prefill missing outputs for layer " + l);
                    }
                    kvBuffers.get(pastKeyName(l)).get(
                            NDArrayIndex.all(),
                            NDArrayIndex.interval(startPos, startPos + len),
                            NDArrayIndex.all(),
                            NDArrayIndex.all()).assign(kOut);
                    kvBuffers.get(pastValueName(l)).get(
                            NDArrayIndex.all(),
                            NDArrayIndex.interval(startPos, startPos + len),
                            NDArrayIndex.all(),
                            NDArrayIndex.all()).assign(vOut);
                }
                Nd4j.getExecutioner().commit();
            } finally {
                for (INDArray a : outs.values()) {
                    safeClose(a);
                }
            }
        } finally {
            try {
                prefillSession.clearAllCaches();
            } catch (Exception ignored) {
            }
            safeClose(slice);
            safeClose(posScalar);
        }
    }

    /**
     * Completes DFlash2 prefill with the target warmup hidden row at {@code firstDecodePos} and
     * compiles/freezes both fixed-width {@code [1, blockSize]} native DSP plans ({@code kvSession}
     * and {@code draftSession}).
     */
    void finalizeWarmupAndFreeze(
            INDArray targetWarmupHidden,
            int firstDecodePos,
            int secondTokenId) {
        if (targetWarmupHidden == null || targetWarmupHidden.rank() != 3) {
            throw new IllegalStateException("DFlash2 targetWarmupHidden must be rank 3");
        }
        long hiddenD = targetWarmupHidden.size(2);

        // Materialize the target warmup row (position firstDecodePos) so positions
        // [tailStart .. firstDecodePos] all hold exact target context KV before decode starts.
        materializeContextRange(targetWarmupHidden, firstDecodePos, 1, 0);

        // 1. Allocate/reuse fixed-width [1, blockSize] KV-materialization inputs & freeze kvSession
        if (kvCtxHidden == null || kvCtxHidden.wasClosed()) {
            kvCtxHidden = Nd4j.zeros(kvDtype, 1, blockSize, hiddenD);
        }
        if (kvPosOffset == null || kvPosOffset.wasClosed()) {
            kvPosOffset = Nd4j.scalar(DataType.INT64, (long) firstDecodePos);
        } else {
            kvPosOffset.putScalar(new long[]{}, (long) firstDecodePos);
        }

        List<String> kvOuts = kvOutputNames();
        if (kvSession == null) {
            kvSession = decoder.getInferenceFactory().create(decoder);
        }
        Map<String, INDArray> kvInputs = new LinkedHashMap<>();
        kvInputs.put(DFLASH_KV_CTX_HIDDEN_IN, kvCtxHidden);
        kvInputs.put(DFLASH_KV_POS_OFFSET_IN, kvPosOffset);
        Map<String, INDArray> kvWarmupOut = runSession(kvSession, kvInputs, kvOuts);
        for (INDArray a : kvWarmupOut.values()) {
            safeClose(a);
        }

        kvExecutor = kvSession.getDynamicShapePlanExecutor();
        kvPlanHandle = kvExecutor != null ? kvExecutor.getNativePlanHandle() : null;
        if (kvExecutor == null || kvPlanHandle == null || kvPlanHandle.isNull()) {
            throw new IllegalStateException("Native DFlash2 KV DSP plan handle unavailable after warmup");
        }
        if (kvExecutor.getCurrentPlan() != null) {
            boolean forcedSlotBySlot = decoder.getGraphExecutionMode() == GraphExecutionMode.SLOT_BY_SLOT
                    || Nd4j.getEnvironment().tritonSkipKernels();
            if (!forcedSlotBySlot) {
                kvExecutor.setShapesFrozen(true);
            }
        }
        kvContextHandle = kvExecutor.getCachedOpContext();
        kvNumPlanExternalInputs = kvExecutor.getCurrentPlan().getExternalInputKeys().length;
        kvNumPlanOutputs = kvOuts.size();
        kvCtxHiddenExtIdx = resolveExtInputIdx(kvExecutor, DFLASH_KV_CTX_HIDDEN_IN);
        kvPosOffsetExtIdx = resolveExtInputIdx(kvExecutor, DFLASH_KV_POS_OFFSET_IN);
        kvOutputIndices = new int[2 * numLayers];
        for (int l = 0; l < numLayers; l++) {
            kvOutputIndices[l] = resolveOutputIdx(kvExecutor, ctxKeyOutName(l));
            kvOutputIndices[numLayers + l] = resolveOutputIdx(kvExecutor, ctxValueOutName(l));
        }

        // 2. Allocate/reuse fixed-width [1, blockSize] draft inputs & freeze draftSession
        long startPos = (long) firstDecodePos + 1L;
        if (draftInputIds == null || draftInputIds.wasClosed()) {
            draftInputIds = Nd4j.zeros(DataType.INT64, 1, blockSize);
        }
        draftInputIds.putScalar(new long[]{0, 0}, (long) secondTokenId);
        for (int s = 1; s < blockSize; s++) {
            draftInputIds.putScalar(new long[]{0, s}, maskTokenId);
        }
        if (draftAnchorId == null || draftAnchorId.wasClosed()) {
            draftAnchorId = Nd4j.zeros(DataType.INT64, 1);
        }
        draftAnchorId.putScalar(new long[]{0}, (long) secondTokenId);
        if (draftPosOffset == null || draftPosOffset.wasClosed()) {
            draftPosOffset = Nd4j.scalar(DataType.INT64, startPos);
        } else {
            draftPosOffset.putScalar(new long[]{}, startPos);
        }
        if (draftCachePos == null || draftCachePos.wasClosed()) {
            draftCachePos = Nd4j.scalar(DataType.INT64, startPos);
        } else {
            draftCachePos.putScalar(new long[]{}, startPos);
        }
        INDArray freshMask = buildDraftBlockMask(startPos, blockSize, kvCap, slidingWindow);
        if (draftCausalMask == null || draftCausalMask.wasClosed()) {
            draftCausalMask = freshMask;
        } else {
            draftCausalMask.assign(freshMask);
            freshMask.close();
        }

        if (draftSession == null) {
            draftSession = decoder.getInferenceFactory().create(decoder);
        }
        Map<String, INDArray> draftInputs = new LinkedHashMap<>();
        draftInputs.put(DFLASH_INPUT_IDS_IN, draftInputIds);
        draftInputs.put(DFLASH_ANCHOR_ID_IN, draftAnchorId);
        draftInputs.put(DFLASH_POSITION_OFFSET_IN, draftPosOffset);
        draftInputs.put(DFLASH_CACHE_POSITION_IN, draftCachePos);
        draftInputs.put(DFLASH_CAUSAL_MASK_IN, draftCausalMask);
        boolean hasMohpInput = decoder.hasVariable(DFLASH_MTP_LOGITS_IN);
        if (hasMohpInput) {
            SDVariable mtpInVar = decoder.getVariable(DFLASH_MTP_LOGITS_IN);
            long[] shape = mtpInVar.getShape();
            long vocab = (shape != null && shape.length >= 3 && shape[2] > 0) ? shape[2] : -1;
            if (vocab <= 0 && decoder.hasVariable("dflash.candidate_selector.predecessor_codebook")) {
                INDArray predCb = decoder.getArrForVarName("dflash.candidate_selector.predecessor_codebook");
                if (predCb != null && predCb.rank() == 2) vocab = predCb.size(0);
            }
            if (vocab <= 0) {
                throw new IllegalStateException("Cannot resolve vocab size for MoHP placeholder " + DFLASH_MTP_LOGITS_IN);
            }
            DataType mtpDt = (mtpInVar.dataType() != null && mtpInVar.dataType().isFPType())
                    ? mtpInVar.dataType() : DataType.FLOAT;
            if (draftMtpLogits == null || draftMtpLogits.wasClosed()
                    || draftMtpLogits.size(2) != vocab || draftMtpLogits.dataType() != mtpDt) {
                safeClose(draftMtpLogits);
                draftMtpLogits = Nd4j.zeros(mtpDt, 1, 1, vocab);
            }
            draftInputs.put(DFLASH_MTP_LOGITS_IN, draftMtpLogits);
        }
        draftInputs.putAll(kvBuffers);

        List<String> draftOuts = Collections.singletonList(DFLASH_DRAFT_IDS_OUT);
        Map<String, INDArray> draftWarmupOut = runSession(draftSession, draftInputs, draftOuts);
        try {
            draftExecutor = draftSession.getDynamicShapePlanExecutor();
            draftPlanHandle = draftExecutor != null ? draftExecutor.getNativePlanHandle() : null;
            if (draftExecutor == null || draftPlanHandle == null || draftPlanHandle.isNull()) {
                throw new IllegalStateException("Native DFlash2 draft DSP plan handle unavailable after warmup");
            }
            if (draftExecutor.getCurrentPlan() != null) {
                draftExecutor.setMaxKvCacheLength((int) kvCap);
                draftExecutor.configureMaxAllocationForKvCache(draftWarmupOut);
                boolean forcedSlotBySlot = decoder.getGraphExecutionMode() == GraphExecutionMode.SLOT_BY_SLOT
                        || Nd4j.getEnvironment().tritonSkipKernels();
                if (!forcedSlotBySlot) {
                    draftExecutor.setShapesFrozen(true);
                }
            }
        } finally {
            for (INDArray a : draftWarmupOut.values()) {
                safeClose(a);
            }
        }
        draftContextHandle = draftExecutor.getCachedOpContext();
        draftNumPlanExternalInputs = draftExecutor.getCurrentPlan().getExternalInputKeys().length;
        draftNumPlanOutputs = draftOuts.size();
        draftInputIdsExtIdx = resolveExtInputIdx(draftExecutor, DFLASH_INPUT_IDS_IN);
        draftAnchorIdExtIdx = resolveExtInputIdx(draftExecutor, DFLASH_ANCHOR_ID_IN);
        draftCausalMaskExtIdx = resolveExtInputIdx(draftExecutor, DFLASH_CAUSAL_MASK_IN);
        draftPosOffsetExtIdx = resolveExtInputIdx(draftExecutor, DFLASH_POSITION_OFFSET_IN);
        draftCachePosExtIdx = resolveExtInputIdx(draftExecutor, DFLASH_CACHE_POSITION_IN);
        draftMtpLogitsExtIdx = hasMohpInput ? resolveExtInputIdx(draftExecutor, DFLASH_MTP_LOGITS_IN) : -1;
        draftIdsOutputIdx = resolveOutputIdx(draftExecutor, DFLASH_DRAFT_IDS_OUT);
        draftKvInputExtIndices = new int[2 * numLayers];
        for (int l = 0; l < numLayers; l++) {
            draftKvInputExtIndices[l] = resolveExtInputIdx(draftExecutor, pastKeyName(l));
            draftKvInputExtIndices[numLayers + l] = resolveExtInputIdx(draftExecutor, pastValueName(l));
        }

        Nd4j.getExecutioner().commit();
        log.info("[DFLASH2] Warmup & plan freeze complete: blockSize={} layers={} slidingWindow={} kvCap={} startPos={}",
                blockSize, numLayers, slidingWindow, kvCap, startPos);
    }

    void attachTo(AutoregressiveDecode op, int effectiveK, int actualSeqLenExtIdx, int targetHiddenOutputIdx) {
        if (closed) {
            throw new IllegalStateException("DFlash2SessionState is closed");
        }
        int maxDraftSlots = (isDspark && sampleFromAnchor) ? blockSize : (blockSize - 1);
        int clampedK = Math.min(effectiveK, maxDraftSlots);
        op.withSpeculativeDecoding(clampedK, AutoregressiveDecode.SPECULATOR_TYPE_DFLASH2);
        op.withActualSequenceLengthExtIdx(actualSeqLenExtIdx);
        op.withDflash2Plan(
                draftPlanHandle, draftContextHandle,
                draftNumPlanExternalInputs, draftNumPlanOutputs,
                draftInputIdsExtIdx, draftAnchorIdExtIdx,
                draftCausalMaskExtIdx, draftPosOffsetExtIdx, draftCachePosExtIdx,
                draftIdsOutputIdx, targetHiddenOutputIdx,
                blockSize, maskTokenId, slidingWindow,
                kvPlanHandle, kvContextHandle,
                kvNumPlanExternalInputs, kvNumPlanOutputs,
                kvCtxHiddenExtIdx, kvPosOffsetExtIdx,
                draftKvInputExtIndices, kvOutputIndices);
    }

    boolean isDspark() {
        return isDspark;
    }

    boolean hasConfidenceHead() {
        return hasConfidenceHead && decoder.hasVariable(DFLASH_DRAFT_CONFIDENCE_OUT);
    }

    boolean isSampleFromAnchor() {
        return sampleFromAnchor;
    }

    int getMarkovRank() {
        return markovRank;
    }

    static double configuredDSparkConfidenceThreshold() {
        String s = System.getProperty(DSPARK_CONFIDENCE_THRESHOLD_PROP);
        if (s == null || s.trim().isEmpty()) {
            return 0.0;
        }
        try {
            return Double.parseDouble(s.trim());
        } catch (NumberFormatException e) {
            return 0.0;
        }
    }

    static int configuredDSparkMinDraftTokens() {
        String s = System.getProperty(DSPARK_MIN_DRAFT_TOKENS_PROP);
        if (s == null || s.trim().isEmpty()) {
            return 1;
        }
        try {
            return Math.max(0, Integer.parseInt(s.trim()));
        } catch (NumberFormatException e) {
            return 1;
        }
    }

    /**
     * Computes the DSpark confidence-scheduled prefix length matching
     * {@code llama.cpp/common/speculative.cpp} ({@code common_speculative_impl_draft_dspark}):
     * walks positions {@code 0..n-1}, stops at the first position whose confidence falls below
     * {@code minConfidence}, and returns {@code 0} if fewer than {@code minDraftTokens} survive.
     */
    static int truncateByConfidence(INDArray confidence, double minConfidence, int minDraftTokens) {
        if (confidence == null || confidence.length() == 0) {
            return 0;
        }
        INDArray flat = confidence.rank() == 1 ? confidence : confidence.reshape(-1);
        int n = (int) flat.length();
        if (minConfidence <= 0.0) {
            return n >= minDraftTokens ? n : 0;
        }
        int accepted = 0;
        for (int i = 0; i < n; i++) {
            double c = flat.getDouble(i);
            if (Double.isNaN(c) || c < minConfidence) {
                break;
            }
            accepted++;
        }
        return accepted >= minDraftTokens ? accepted : 0;
    }

    /**
     * Returns the confidence-gated draft token sequence from a DSpark forward pass.
     */
    static long[] selectConfidentDraftTokens(INDArray draftIds, INDArray confidence,
                                             double minConfidence, int minDraftTokens) {
        if (draftIds == null || draftIds.length() == 0) {
            return new long[0];
        }
        INDArray flatIds = draftIds.rank() == 1 ? draftIds : draftIds.reshape(-1);
        int n = (int) flatIds.length();
        int keep = confidence != null
                ? Math.min(n, truncateByConfidence(confidence, minConfidence, minDraftTokens))
                : (n >= minDraftTokens ? n : 0);
        long[] out = new long[keep];
        for (int i = 0; i < keep; i++) {
            out[i] = flatIds.getLong(i);
        }
        return out;
    }

    boolean isMohpReady() {
        return !closed && draftMtpLogitsExtIdx >= 0 && draftPlanHandle != null && !draftPlanHandle.isNull();
    }

    void attachMohpTo(AutoregressiveDecode op, int dflashTargetHiddenOutputIdx) {
        if (closed) {
            throw new IllegalStateException("DFlash2SessionState is closed");
        }
        if (draftMtpLogitsExtIdx < 0) {
            throw new IllegalStateException("DFlash2SessionState was not warmed with MoHP dflash_mtp_logits");
        }
        op.withDflash2MohpPlan(
                draftPlanHandle, draftContextHandle,
                draftNumPlanExternalInputs, draftNumPlanOutputs,
                draftInputIdsExtIdx, draftAnchorIdExtIdx,
                draftCausalMaskExtIdx, draftPosOffsetExtIdx, draftCachePosExtIdx,
                draftMtpLogitsExtIdx,
                draftIdsOutputIdx, dflashTargetHiddenOutputIdx,
                blockSize, maskTokenId, slidingWindow,
                kvPlanHandle, kvContextHandle,
                kvNumPlanExternalInputs, kvNumPlanOutputs,
                kvCtxHiddenExtIdx, kvPosOffsetExtIdx,
                draftKvInputExtIndices, kvOutputIndices);
    }

    private List<String> kvOutputNames() {
        List<String> outs = new ArrayList<>(2 * numLayers);
        for (int l = 0; l < numLayers; l++) outs.add(ctxKeyOutName(l));
        for (int l = 0; l < numLayers; l++) outs.add(ctxValueOutName(l));
        return outs;
    }

    private static INDArray buildDraftBlockMask(long startPos, int blockSize, long kvCap, int slidingWindow) {
        float[] mask = new float[(int) (blockSize * kvCap)];
        for (int q = 0; q < blockSize; q++) {
            long qPos = startPos + q;
            long minAttend = (slidingWindow > 0 && qPos >= slidingWindow) ? (qPos - slidingWindow + 1L) : 0L;
            int rowBase = (int) (q * kvCap);
            for (long k = 0; k < kvCap; k++) {
                mask[rowBase + (int) k] = (k >= minAttend && k <= qPos) ? 0.0f : -1e9f;
            }
        }
        return Nd4j.create(mask, new long[]{1, 1, blockSize, kvCap}, DataType.FLOAT);
    }

    private static Map<String, INDArray> runSession(
            InferenceSession session, Map<String, INDArray> placeholders, List<String> outputs) {
        for (INDArray array : placeholders.values()) {
            if (array != null) array.setCloseable(false);
        }
        try {
            ExecutionResult result = session.output(
                    outputs, placeholders, Collections.emptyMap(), null,
                    Collections.emptyList(), Collections.emptyList(), At.defaultAt());
            if (result.getOutputs() != null) {
                return ExecutionResult.unpack(result.getOutputs());
            }
            Map<String, INDArray> unpacked = new LinkedHashMap<>();
            if (result.getValueOutputs() != null) {
                result.getValueOutputs().forEach((name, val) ->
                        unpacked.put(name, val != null ? val.getTensorValue() : null));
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

    private static int resolveExtInputIdx(DynamicShapePlanExecutor exec, String name) {
        String[] keys = exec.getCurrentPlan().getExternalInputKeys();
        for (int i = 0; i < keys.length; i++) {
            if (name.equals(keys[i])) return i;
        }
        throw new IllegalStateException("DFlash2 DSP plan missing external input '" + name + "'");
    }

    private static int resolveOutputIdx(DynamicShapePlanExecutor exec, String name) {
        List<String> outs = new ArrayList<>(exec.getCurrentPlan().getRequestedOutputs());
        int idx = outs.indexOf(name);
        if (idx < 0) {
            throw new IllegalStateException("DFlash2 DSP plan missing requested output '" + name + "'");
        }
        return idx;
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        if (draftSession != null) {
            try {
                draftSession.clearAllCaches();
            } catch (Exception e) {
                log.warn("[DFLASH2] error clearing draft session: {}", e.getMessage());
            } finally {
                draftSession = null;
                draftExecutor = null;
                draftPlanHandle = null;
                draftContextHandle = null;
            }
        }
        if (kvSession != null) {
            try {
                kvSession.clearAllCaches();
            } catch (Exception e) {
                log.warn("[DFLASH2] error clearing KV session: {}", e.getMessage());
            } finally {
                kvSession = null;
                kvExecutor = null;
                kvPlanHandle = null;
                kvContextHandle = null;
            }
        }
        for (INDArray arr : kvBuffers.values()) safeClose(arr);
        kvBuffers.clear();
        safeClose(draftInputIds);
        safeClose(draftAnchorId);
        safeClose(draftPosOffset);
        safeClose(draftCachePos);
        safeClose(draftCausalMask);
        safeClose(draftMtpLogits);
        safeClose(kvCtxHidden);
        safeClose(kvPosOffset);
        draftInputIds = null;
        draftAnchorId = null;
        draftPosOffset = null;
        draftCachePos = null;
        draftCausalMask = null;
        draftMtpLogits = null;
        kvCtxHidden = null;
        kvPosOffset = null;
    }

    private static void safeClose(INDArray a) {
        if (a == null || a.wasClosed()) return;
        try {
            a.close();
        } catch (Exception ignored) {
        }
    }

    static boolean isMohpEnabled() {
        String prop = System.getProperty(MOHP_SYS_PROP);
        if (prop == null || prop.trim().isEmpty()) {
            return true;
        }
        String norm = prop.trim().toLowerCase();
        return !("false".equals(norm) || "0".equals(norm) || "off".equals(norm));
    }

    static boolean maybeApplyVocabShortlist(SameDiff decoder) {
        String pathStr = System.getProperty(VOCAB_SHORTLIST_PATH_PROP);
        if (pathStr == null || pathStr.trim().isEmpty()) {
            pathStr = System.getenv(VOCAB_SHORTLIST_PATH_ENV);
        }
        if (pathStr != null && !pathStr.trim().isEmpty()) {
            try {
                long[] ids = DFlash2VocabShortlistBuilder.loadIds(java.nio.file.Paths.get(pathStr.trim()));
                return applyVocabShortlist(decoder, ids);
            } catch (Exception e) {
                log.warn("[DFLASH2-SHORTLIST] Failed to load calibrated shortlist from '{}': {}",
                        pathStr.trim(), e.getMessage());
                return false;
            }
        }
        int shortlistSize = parseIntProp(VOCAB_SHORTLIST_PROP, 0);
        if (shortlistSize <= 0) {
            return false;
        }
        long[] ids = new long[shortlistSize];
        for (int i = 0; i < shortlistSize; i++) {
            ids[i] = i;
        }
        return applyVocabShortlist(decoder, ids);
    }

    static boolean applyVocabShortlist(SameDiff decoder, long[] vocabIds) {
        if (decoder == null || vocabIds == null || vocabIds.length == 0
                || !decoder.hasVariable(DFLASH_DRAFT_LOGITS_NAME)
                || !decoder.hasVariable(DFLASH_DRAFT_IDS_OUT)) {
            return false;
        }
        if (decoder.hasVariable(DFLASH_VOCAB_SHORTLIST_VAR)) {
            return true;
        }
        Variable idsVar = decoder.getVariables().get(DFLASH_DRAFT_IDS_OUT);
        if (idsVar == null || idsVar.getOutputOfOp() == null) return false;
        SameDiffOp selSdOp = decoder.getOps().get(idsVar.getOutputOfOp());
        if (selSdOp == null || !(selSdOp.getOp() instanceof DFlashCandidateSelect)) return false;
        Variable logitsVar = decoder.getVariables().get(DFLASH_DRAFT_LOGITS_NAME);
        if (logitsVar == null || logitsVar.getOutputOfOp() == null) return false;
        String logitsOpName = logitsVar.getOutputOfOp();
        SameDiffOp logitsSdOp = decoder.getOps().get(logitsOpName);
        if (logitsSdOp == null || logitsSdOp.getInputsToOp() == null || logitsSdOp.getInputsToOp().size() < 2) {
            return false;
        }

        final int shortV = vocabIds.length;
        boolean contiguousPrefix = true;
        for (int i = 0; i < shortV; i++) {
            if (vocabIds[i] != i) {
                contiguousPrefix = false;
                break;
            }
        }

        if (logitsSdOp.getOp() instanceof GgmlQMatMul) {
            GgmlQMatMul qmm = (GgmlQMatMul) logitsSdOp.getOp();
            if (qmm.numIArguments() < 4) return false;
            int quantType = qmm.getIArgument(0).intValue();
            long fullV = qmm.getIArgument(1);
            long K = qmm.getIArgument(2);
            long outDtypeCode = qmm.getIArgument(3);
            if (shortV >= fullV) return false;
            INDArray origW = decoder.getArrForVarName(logitsSdOp.getInputsToOp().get(1));
            if (origW == null) return false;
            long rowBytes = (K / GgmlQMatMul.elemsPerBlock(quantType)) * GgmlQMatMul.bytesPerBlock(quantType);
            long sliceBytes = (long) shortV * rowBytes;
            if (rowBytes <= 0 || fullV * rowBytes > origW.length()) return false;
            INDArray slicedW;
            if (contiguousPrefix) {
                slicedW = origW.get(NDArrayIndex.interval(0, sliceBytes)).dup('c');
            } else {
                // Gather frequency-calibrated non-contiguous quantized weight rows directly in packed byte space.
                if (rowBytes > Integer.MAX_VALUE || sliceBytes > Integer.MAX_VALUE) return false;
                INDArray orig2d = origW.reshape(fullV, rowBytes);
                INDArray gathered2d = Nd4j.createUninitialized(origW.dataType(), shortV, rowBytes);
                for (int i = 0; i < shortV; i++) {
                    long rowId = vocabIds[i];
                    if (rowId < 0 || rowId >= fullV) {
                        gathered2d.close();
                        return false;
                    }
                    gathered2d.putRow(i, orig2d.getRow(rowId));
                }
                slicedW = gathered2d.reshape(sliceBytes).dup('c');
                gathered2d.close();
            }
            decoder.constant(DFLASH_SHORTLIST_LM_HEAD_VAR, slicedW);

            GgmlQMatMul newQmm = new GgmlQMatMul();
            newQmm.setOwnName(logitsOpName);
            newQmm.setSameDiff(decoder);
            newQmm.addIArgument(quantType, shortV, K, outDtypeCode);
            replaceOpInput(decoder, logitsOpName, logitsSdOp, 1, DFLASH_SHORTLIST_LM_HEAD_VAR);
            logitsSdOp.setOp(newQmm);
        } else if (logitsSdOp.getOp() instanceof Mmul) {
            String wInputName = logitsSdOp.getInputsToOp().get(1);
            Mmul origMmul = (Mmul) logitsSdOp.getOp();
            boolean transposeB = origMmul.numIArguments() > 1 && origMmul.getIArgument(1) > 0;
            String resolvedWName = wInputName;
            boolean unpermuted = false;
            Variable wv = decoder.getVariables().get(wInputName);
            if (!transposeB && wv != null && wv.getOutputOfOp() != null) {
                SameDiffOp wOp = decoder.getOps().get(wv.getOutputOfOp());
                if (wOp != null && (wOp.getOp() instanceof Permute || wOp.getOp() instanceof Transpose)
                        && wOp.getInputsToOp() != null && !wOp.getInputsToOp().isEmpty()) {
                    resolvedWName = wOp.getInputsToOp().get(0);
                    unpermuted = true;
                }
            }
            INDArray origW = decoder.getArrForVarName(resolvedWName);
            if (origW == null || origW.rank() != 2) return false;
            long fullV = origW.size(0);
            if (shortV >= fullV) return false;
            INDArray slicedW;
            if (contiguousPrefix) {
                slicedW = origW.get(NDArrayIndex.interval(0, shortV), NDArrayIndex.all()).dup('c');
            } else {
                slicedW = Nd4j.createUninitialized(origW.dataType(), shortV, origW.size(1));
                for (int i = 0; i < shortV; i++) {
                    slicedW.putRow(i, origW.getRow(vocabIds[i]));
                }
            }
            decoder.constant(DFLASH_SHORTLIST_LM_HEAD_VAR, slicedW);
            if (unpermuted || transposeB) {
                replaceOpInput(decoder, logitsOpName, logitsSdOp, 1, DFLASH_SHORTLIST_LM_HEAD_VAR);
                if (!transposeB) {
                    origMmul.clearIArguments();
                    origMmul.addIArgument(0, 1, 0);
                }
            } else {
                INDArray slicedWT = slicedW.transpose().dup('c');
                slicedW.close();
                decoder.associateArrayWithVariable(slicedWT, DFLASH_SHORTLIST_LM_HEAD_VAR);
                replaceOpInput(decoder, logitsOpName, logitsSdOp, 1, DFLASH_SHORTLIST_LM_HEAD_VAR);
            }
        } else {
            return false;
        }

        decoder.constant(DFLASH_VOCAB_SHORTLIST_VAR, Nd4j.createFromArray(vocabIds));
        appendOpInput(decoder, idsVar.getOutputOfOp(), selSdOp, DFLASH_VOCAB_SHORTLIST_VAR);
        decoder.invalidateAllPlanCaches();
        log.info("[DFLASH2-SHORTLIST] Applied draft vocab shortlist ({} rows, contiguousPrefix={})",
                shortV, contiguousPrefix);
        return true;
    }

    static boolean maybeAttachMohp(SameDiff decoder) {
        if (!isMohpEnabled()) {
            return false;
        }
        double weight = parseDoubleProp(MOHP_WEIGHT_PROP, DEFAULT_MOHP_WEIGHT);
        double sharpness = parseDoubleProp(MOHP_SHARPNESS_PROP, DEFAULT_MOHP_SHARPNESS);
        int extra = parseIntProp(MOHP_EXTRA_PROP, DEFAULT_MOHP_EXTRA_CANDIDATES);
        return attachMohp(decoder, weight, sharpness, extra);
    }

    static boolean attachMohp(SameDiff decoder, double mtpWeight, double sharpness, int extraCandidates) {
        if (decoder == null || mtpWeight <= 0.0 || sharpness <= 0.0
                || !decoder.hasVariable(DFLASH_DRAFT_IDS_OUT)
                || !decoder.hasVariable("mtp_logits")) {
            return false;
        }
        if (decoder.hasVariable(DFLASH_MTP_LOGITS_IN)) {
            return true;
        }
        Variable idsVar = decoder.getVariables().get(DFLASH_DRAFT_IDS_OUT);
        if (idsVar == null || idsVar.getOutputOfOp() == null) return false;
        String selOpName = idsVar.getOutputOfOp();
        SameDiffOp selSdOp = decoder.getOps().get(selOpName);
        if (selSdOp == null || !(selSdOp.getOp() instanceof DFlashCandidateSelect)) return false;
        List<String> selInputs = selSdOp.getInputsToOp();
        if (selInputs == null || selInputs.size() < 5) return false;
        INDArray predCb = decoder.getArrForVarName(selInputs.get(2));
        if (predCb == null || predCb.rank() != 2) return false;
        long fullVocab = predCb.size(0);
        SDVariable mtpLogitsVar = decoder.getVariable("mtp_logits");
        DataType mtpDtype = (mtpLogitsVar != null && mtpLogitsVar.dataType() != null && mtpLogitsVar.dataType().isFPType())
                ? mtpLogitsVar.dataType() : DataType.FLOAT;

        decoder.placeHolder(DFLASH_MTP_LOGITS_IN, mtpDtype, -1, 1, fullVocab);
        DFlashCandidateSelect selOp = (DFlashCandidateSelect) selSdOp.getOp();
        long topK = selOp.numIArguments() >= 1 ? selOp.getIArgument(0) : 16L;
        double outMult = selOp.numTArguments() >= 1 ? selOp.getTArgument(0) : 1.0;
        double softcap = selOp.numTArguments() >= 2 ? selOp.getTArgument(1) : 0.0;

        DFlashCandidateSelect updated = new DFlashCandidateSelect();
        updated.setOwnName(selOpName);
        updated.setSameDiff(decoder);
        updated.addIArgument(topK, Math.max(0, Math.min(16, extraCandidates)));
        updated.addTArgument(outMult, softcap, Math.max(0.0, Math.min(1.0, mtpWeight)), sharpness);
        selSdOp.setOp(updated);
        appendOpInput(decoder, selOpName, selSdOp, DFLASH_MTP_LOGITS_IN);
        decoder.invalidateAllPlanCaches();
        log.info("[DFLASH2-MOHP] Attached MoHP token-1 fusion (mtpWeight={}, sharpness={}, extra={}, vocab={})",
                mtpWeight, sharpness, extraCandidates, fullVocab);
        return true;
    }

    private static void replaceOpInput(SameDiff sd, String opName, SameDiffOp sdOp, int idx, String newVarName) {
        List<String> ins = new ArrayList<>(sdOp.getInputsToOp());
        String oldName = ins.get(idx);
        Variable oldVar = sd.getVariables().get(oldName);
        if (oldVar != null && oldVar.getInputsForOp() != null) {
            oldVar.getInputsForOp().remove(opName);
        }
        ins.set(idx, newVarName);
        sdOp.setInputsToOp(ins);
        Variable newVar = sd.getVariables().get(newVarName);
        if (newVar != null) {
            if (newVar.getInputsForOp() == null) newVar.setInputsForOp(new ArrayList<>());
            if (!newVar.getInputsForOp().contains(opName)) newVar.getInputsForOp().add(opName);
        }
    }

    private static void appendOpInput(SameDiff sd, String opName, SameDiffOp sdOp, String newVarName) {
        List<String> ins = new ArrayList<>(sdOp.getInputsToOp());
        if (!ins.contains(newVarName)) {
            ins.add(newVarName);
            sdOp.setInputsToOp(ins);
        }
        Variable newVar = sd.getVariables().get(newVarName);
        if (newVar != null) {
            if (newVar.getInputsForOp() == null) newVar.setInputsForOp(new ArrayList<>());
            if (!newVar.getInputsForOp().contains(opName)) newVar.getInputsForOp().add(opName);
        }
    }

    private static double parseDoubleProp(String key, double def) {
        String s = System.getProperty(key);
        if (s == null || s.trim().isEmpty()) return def;
        try {
            return Double.parseDouble(s.trim());
        } catch (NumberFormatException e) {
            return def;
        }
    }

    private static int parseIntProp(String key, int def) {
        String s = System.getProperty(key);
        if (s == null || s.trim().isEmpty()) return def;
        try {
            return Integer.parseInt(s.trim());
        } catch (NumberFormatException e) {
            return def;
        }
    }
}
