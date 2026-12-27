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
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Retained state of the draft-model drafter of the native speculative decode
 * ({@link SpeculativeDrafter#DRAFT}, {@code AutoregressiveDecode.SPECULATOR_TYPE_DRAFT}).
 *
 * <p>The draft is a second, smaller in-graph-KV decoder. Like the bundled MTP predictor it runs as its own
 * SameDiff session and DSP plan with its own KV caches, and the native {@code autoregressive_decode} loop
 * drives that plan directly: it proposes {@code K} tokens per window, the target verifies them in the same
 * window, and the draft KV is repaired lazily from the committed tokens when a window is rejected. This class
 * owns everything the draft plan reads (its token-id, position and mask inputs, its KV caches) so the arrays
 * keep stable device addresses across the frozen plan's lifetime, and the plan identity the op needs
 * ({@code planHandle}, {@code contextHandle}, the resolved external-input / output indices).</p>
 *
 * <p><strong>KV row convention.</strong> Row {@code p} of every draft KV cache holds the K/V of the
 * <em>committed</em> token at target position {@code p}. {@link #validRows} rows {@code [0, validRows)} are
 * known to hold exactly that; rows beyond it are never visible to a draft forward because every forward builds
 * its causal mask from its own position. After {@link #prepare} the rows {@code [0, N]} are valid ({@code N} =
 * prompt length: the prompt prefill plus the first sampled token fed through the decode plan), which is the
 * position the target's native loop starts from ({@code N + 1}). A native call advances the draft through every
 * token it commits ({@link #commitNative}); anything else that moves the target forward (appended tokens, a
 * constrained decode, a zero-depth speculation) is brought up to date by {@link #syncTo} before the next native
 * call, one decode forward per missing committed token.</p>
 *
 * <p><strong>Contract.</strong> The draft decoder must expose the same in-graph KV contract the pipeline drives
 * for a target ({@code past_key_values.N.key/value} inputs without {@code present} outputs, prefill outputs
 * {@code k_rope_N}/{@code v_heads_N}, an {@code input_ids} token input, an optional position offset, cache position,
 * additive causal mask and {@code actual_sequence_length}) and nothing else: a decoder with recurrent state,
 * external-scatter KV, an embeddings-mode input or any other placeholder cannot be driven by the native draft
 * loop and is rejected with an {@link IllegalStateException} naming the offending placeholders. The draft embeds
 * the tokens it consumes through its own graph; there is no embedding table on this path. The vocabulary of its
 * logits must equal the target's, or {@link #prepare} throws.</p>
 *
 * <p><strong>Ownership.</strong> The arrays are owned by this object and freed exactly once in {@link #close()}.
 * The executor / plan / context are owned by the draft decoder's session and are not freed here. Thread
 * affinity follows the draft decoder's session, which is the creating thread's.</p>
 */
@Slf4j
final class DraftModelState implements AutoCloseable {

    /** The optional fixed-buffer length placeholder. A decode forward feeds the constant 1 (one query row). */
    private static final String ACTUAL_SEQUENCE_LENGTH_NAME = "actual_sequence_length";

    private final SameDiff decoder;
    private InferenceSession session;
    private final String inputIdsName;
    private final String logitsName;
    private final String positionOffsetName;
    private final String cachePositionName;
    private final String causalMaskName;
    private final boolean hasActualSequenceLength;
    private final ModelIOConfig.KVCacheNames kvNames;
    private final DataType maskDtype;
    private final String[] logitsOnly;
    private final long maxKvLen;
    private final int prefillSeqLen;

    /** The committed prompt (positions {@code [0, N)}); the generated tokens follow it. */
    private int[] promptTokenIds;

    // ── Retained arrays: stable addresses for the frozen draft plan ──────────────────────────────
    private final Map<String, INDArray> prefillInputs = new LinkedHashMap<>();
    private final Map<Integer, Map<String, INDArray>> chunkedPrefillInputsBySeqLen = new HashMap<>();
    private final Map<Integer, INDArray> chunkIdsScratchBySeqLen = new HashMap<>();
    private final Map<String, INDArray> kvBuffers = new LinkedHashMap<>();
    private INDArray decodeInputIds;
    private INDArray decodePositionOffset;
    private INDArray decodeCachePosition;
    private INDArray decodeCausalMask;
    private INDArray decodeActualSequenceLength;

    // ── Frozen plan identity (the draft decoder's session owns the plan) ─────────────────────────
    private DynamicShapePlanExecutor executor;
    Pointer planHandle;
    Pointer contextHandle;
    int inputIdsExtIdx = -1;
    int positionOffsetExtIdx = -1;
    int cachePositionExtIdx = -1;
    int causalMaskExtIdx = -1;
    int logitsOutputIdx = -1;
    int[] kvInputExtIndices;
    int numPlanExternalInputs;
    int numPlanOutputs;
    /** The draft logits' vocabulary, read from the first decode forward. */
    long vocabSize;

    /** Rows {@code [0, validRows)} of every draft KV cache hold the K/V of the committed tokens. */
    private long validRows;
    private boolean closed;

    /** The names the draft decode loop drives, resolved from a draft decoder and validated against its contract. */
    private static final class Contract {
        final String inputIdsName;
        final String logitsName;
        final String positionOffsetName;
        final String cachePositionName;
        final String causalMaskName;
        final boolean hasActualSequenceLength;
        final ModelIOConfig.KVCacheNames kvNames;
        final DataType maskDtype;

        Contract(SameDiff decoder) {
            Objects.requireNonNull(decoder, "draft decoder");
            ModelIOConfig io = ModelIOConfig.discover(decoder);
            this.inputIdsName = io.getInputIdsName() != null ? io.getInputIdsName() : "input_ids";
            this.logitsName = io.getLogitsOutputName() != null ? io.getLogitsOutputName() : "lm_logits";
            this.positionOffsetName = declaredOrNull(decoder, io.getPositionOffsetName());
            this.cachePositionName = declaredOrNull(decoder, io.getCachePositionName());
            this.causalMaskName = declaredOrNull(decoder, io.getCausalMaskName());
            this.hasActualSequenceLength = decoder.hasVariable(ACTUAL_SEQUENCE_LENGTH_NAME);

            ModelIOConfig.KVCacheNames kv = ModelIOConfig.findKVCacheInputNames(decoder);
            if (kv == null || kv.keyNames.isEmpty() || kv.keyNames.size() != kv.valueNames.size()
                    || !ModelIOConfig.isInGraphKvCache(decoder)) {
                throw new IllegalStateException("speculativeDrafter=DRAFT requires an in-graph-KV draft decoder "
                        + "(past_key_values.N.key/value inputs, equal key and value counts, no present_* outputs)");
            }
            List<ModelIOConfig.RecurrentStatePair> recurrent = ModelIOConfig.findRecurrentStatePairs(decoder, io);
            if (!recurrent.isEmpty()) {
                throw new IllegalStateException("speculativeDrafter=DRAFT cannot drive a draft decoder with "
                        + "recurrent state (the draft KV is rewritten by position, a recurrent state is not): "
                        + recurrent);
            }
            if (!decoder.hasVariable(inputIdsName)) {
                throw new IllegalStateException("speculativeDrafter=DRAFT: the draft decoder has no token-id input '"
                        + inputIdsName + "' (an embeddings-mode draft has no in-graph id path)");
            }
            if (!decoder.hasVariable(logitsName)) {
                throw new IllegalStateException("speculativeDrafter=DRAFT: the draft decoder has no logits output '"
                        + logitsName + "'");
            }
            this.kvNames = kv;

            Set<String> driven = new LinkedHashSet<>();
            driven.add(inputIdsName);
            if (positionOffsetName != null) driven.add(positionOffsetName);
            if (cachePositionName != null) driven.add(cachePositionName);
            if (causalMaskName != null) driven.add(causalMaskName);
            if (hasActualSequenceLength) driven.add(ACTUAL_SEQUENCE_LENGTH_NAME);
            driven.addAll(kv.keyNames);
            driven.addAll(kv.valueNames);
            List<String> unsupported = new ArrayList<>();
            for (String placeholder : decoder.inputs()) {
                if (!driven.contains(placeholder)) unsupported.add(placeholder);
            }
            if (!unsupported.isEmpty()) {
                throw new IllegalStateException("speculativeDrafter=DRAFT: the draft decoder declares placeholders "
                        + "the native draft loop does not drive: " + unsupported + " (driven: " + driven + ")");
            }
            this.maskDtype = causalMaskName != null
                    ? decoder.getVariable(causalMaskName).dataType() : DataType.FLOAT;
        }
    }

    private static String declaredOrNull(SameDiff decoder, String name) {
        return name != null && decoder.hasVariable(name) ? name : null;
    }

    /**
     * Reject, with an {@link IllegalStateException} naming what is unsupported, a draft decoder the native draft
     * loop cannot drive. A property of the model, so the pipeline checks it once at construction.
     */
    static void requireSupported(SameDiff draftDecoder) {
        new Contract(draftDecoder);
    }

    private DraftModelState(SameDiff decoder, long maxKvLen, int prefillSeqLen) {
        Contract contract = new Contract(decoder);
        this.decoder = decoder;
        this.maxKvLen = maxKvLen;
        this.prefillSeqLen = prefillSeqLen;
        this.inputIdsName = contract.inputIdsName;
        this.logitsName = contract.logitsName;
        this.positionOffsetName = contract.positionOffsetName;
        this.cachePositionName = contract.cachePositionName;
        this.causalMaskName = contract.causalMaskName;
        this.hasActualSequenceLength = contract.hasActualSequenceLength;
        this.kvNames = contract.kvNames;
        this.maskDtype = contract.maskDtype;
        this.logitsOnly = new String[]{logitsName};
        this.session = decoder.getOrCreateSession();
    }

    /**
     * Prefill the draft over the prompt, feed the first sampled token through its decode plan, freeze that plan
     * and resolve the plan identity the native op needs.
     *
     * @param draftDecoder    the draft decoder
     * @param retained        the state retained from a previous generation of a fixed-buffer pipeline (refilled
     *                        in place so the frozen plan keeps its addresses), or {@code null} for a fresh one
     * @param promptTokenIds  the prompt (positions {@code [0, N)}), unpadded
     * @param prefillSeqLen   the physical prefill length: {@code N}, or the padded fixed-buffer length
     * @param maxKvLen        the KV / mask capacity; equal to the target's so the draft can follow every
     *                        position the target commits
     * @param firstTokenId    the first token sampled from the prompt, committed at position {@code N}
     * @param targetVocabSize the target logits' vocabulary, which the draft vocabulary must equal
     * @return the prepared state ({@code retained} when one was passed)
     */
    static boolean canUseChunkedPrefill(
            SameDiff decoder,
            ModelIOConfig.KVCacheNames kvNames,
            String cachePositionName) {
        if (decoder == null || kvNames == null || cachePositionName == null
                || kvNames.keyNames == null || kvNames.keyNames.isEmpty()
                || kvNames.valueNames == null
                || kvNames.keyNames.size() != kvNames.valueNames.size()) {
            return false;
        }
        for (int i = 0; i < kvNames.keyNames.size(); i++) {
            SDVariable kVar = decoder.getVariable(kvNames.keyNames.get(i));
            SDVariable vVar = decoder.getVariable(kvNames.valueNames.get(i));
            if (kVar == null || vVar == null) {
                return false;
            }
            long[] ks = kVar.getShape();
            long[] vs = vVar.getShape();
            if (ks == null || ks.length < 4 || ks[2] <= 0 || ks[3] <= 0
                    || vs == null || vs.length < 4 || vs[2] <= 0 || vs[3] <= 0) {
                return false;
            }
        }
        return true;
    }

    static DraftModelState prepare(SameDiff draftDecoder, DraftModelState retained, int[] promptTokenIds,
                                   int prefillSeqLen, long maxKvLen, int firstTokenId, long targetVocabSize) {
        return prepare(draftDecoder, retained, promptTokenIds, prefillSeqLen, maxKvLen, firstTokenId,
                targetVocabSize, 0);
    }

    static DraftModelState prepare(SameDiff draftDecoder, DraftModelState retained, int[] promptTokenIds,
                                   int prefillSeqLen, long maxKvLen, int firstTokenId, long targetVocabSize,
                                   int prefillChunkSize) {
        Objects.requireNonNull(promptTokenIds, "promptTokenIds");
        final int actualLen = promptTokenIds.length;
        final boolean chunkedRequested = prefillChunkSize > 0
                && prefillChunkSize < maxKvLen
                && (((long) Math.max(0, actualLen - 1) / prefillChunkSize) * prefillChunkSize
                        + prefillChunkSize <= maxKvLen);
        if (actualLen < 1 || (!chunkedRequested && prefillSeqLen < actualLen) || maxKvLen <= actualLen) {
            throw new IllegalArgumentException("Invalid draft geometry: promptLen=" + actualLen
                    + " prefillSeqLen=" + prefillSeqLen + " maxKvLen=" + maxKvLen
                    + " prefillChunkSize=" + prefillChunkSize);
        }
        final boolean fresh = retained == null;
        DraftModelState state;
        if (fresh) {
            state = new DraftModelState(draftDecoder, maxKvLen, prefillSeqLen);
        } else {
            state = retained;
            if (state.closed || state.decoder != draftDecoder || state.maxKvLen != maxKvLen
                    || state.prefillSeqLen != prefillSeqLen) {
                throw new IllegalStateException("The retained draft state does not match this generation: "
                        + "closed=" + state.closed + " sameDecoder=" + (state.decoder == draftDecoder)
                        + " maxKvLen=" + state.maxKvLen + "/" + maxKvLen
                        + " prefillSeqLen=" + state.prefillSeqLen + "/" + prefillSeqLen);
            }
        }
        try {
            state.promptTokenIds = promptTokenIds.clone();
            if (chunkedRequested && canUseChunkedPrefill(state.decoder, state.kvNames, state.cachePositionName)) {
                state.prefillChunked(actualLen, prefillChunkSize);
            } else {
                if (state.prefillSeqLen < actualLen) {
                    throw new IllegalArgumentException("Draft decoder does not support chunked prefill for promptLen="
                            + actualLen + " > prefillSeqLen=" + state.prefillSeqLen);
                }
                state.prefill(actualLen);
            }
            state.warmupDecode(firstTokenId, actualLen, fresh);
            if (state.vocabSize != targetVocabSize) {
                throw new IllegalStateException("The draft decoder's vocabulary (" + state.vocabSize
                        + ") does not match the target's (" + targetVocabSize + "): the target verifies draft "
                        + "token ids, so both models must share one tokenizer vocabulary");
            }
        } catch (RuntimeException | Error failure) {
            if (fresh) state.close();
            throw failure;
        }
        return state;
    }

    private void prefillChunked(int actualLen, int chunkSize) {
        boolean skipKvReadback = GenerationPipeline.canSkipChunkedKvReadback(decoder, kvNames, cachePositionName);
        boolean skipKvZeroInit = skipKvReadback && Nd4j.getBackendDeviceType().isGpu();
        boolean elidePrefillCausalMask = causalMaskName != null
                && GenerationPipeline.canElideMaterializedCausalMask(
                        decoder, causalMaskName, GenerationPipelineConfig.builder().build(), false, false, 1);
        if (elidePrefillCausalMask) {
            GenerationPipeline.enableNativeCausalMaskOnDecoder(decoder, causalMaskName);
        }

        for (int i = 0; i < kvNames.keyNames.size(); i++) {
            String keyName = kvNames.keyNames.get(i);
            String valueName = kvNames.valueNames.get(i);
            SDVariable kVar = decoder.getVariable(keyName);
            SDVariable vVar = decoder.getVariable(valueName);
            long[] ks = kVar.getShape();
            long[] vs = vVar.getShape();
            DataType kDtype = kVar.dataType() != null && kVar.dataType() != DataType.UNKNOWN
                    ? kVar.dataType() : DataType.FLOAT;
            DataType vDtype = vVar.dataType() != null && vVar.dataType() != DataType.UNKNOWN
                    ? vVar.dataType() : DataType.FLOAT;
            kvBufferChunked(keyName, kDtype, ks[2], ks[3], skipKvZeroInit);
            kvBufferChunked(valueName, vDtype, vs[2], vs[3], skipKvZeroInit);
        }

        Nd4j.getExecutioner().commit();
        for (INDArray buf : kvBuffers.values()) {
            if (buf != null && !buf.wasClosed() && buf.length() > 0) {
                buf.syncToDevice();
            }
        }

        String[] chunkOutputNames;
        if (skipKvReadback) {
            String lastPos = "lm_logits_last";
            String chunkOut = (decoder.hasVariable(lastPos) && decoder.outputs().contains(lastPos))
                    ? lastPos : logitsName;
            chunkOutputNames = new String[]{chunkOut};
        } else {
            List<String> kvOuts = new ArrayList<>(kvNames.keyNames.size() * 2);
            for (String keyName : kvNames.keyNames) {
                int layer = GenerationPipeline.extractLayerIndex(keyName);
                kvOuts.add("k_rope_" + layer);
                kvOuts.add("v_heads_" + layer);
            }
            chunkOutputNames = kvOuts.toArray(new String[0]);
        }

        int totalChunks = 0;
        for (int chunkOffset = 0; chunkOffset < actualLen; ) {
            totalChunks++;
            int remaining = actualLen - chunkOffset;
            int activeChunkSeqLen = GenerationPipeline.resolveChunkedPrefillBucket(
                    chunkSize, remaining, chunkOffset, maxKvLen);
            int actualChunkLen = Math.min(activeChunkSeqLen, remaining);

            Map<String, INDArray> bucketMap = chunkedPrefillInputsBySeqLen.get(activeChunkSeqLen);
            if (bucketMap == null) {
                bucketMap = new LinkedHashMap<>();
                bucketMap.put(inputIdsName, Nd4j.zeros(DataType.INT64, 1, activeChunkSeqLen));
                if (positionOffsetName != null) {
                    bucketMap.put(positionOffsetName, Nd4j.scalar(DataType.INT64, 0L));
                }
                if (cachePositionName != null) {
                    bucketMap.put(cachePositionName, Nd4j.scalar(DataType.INT64, 0L));
                }
                if (hasActualSequenceLength) {
                    bucketMap.put(ACTUAL_SEQUENCE_LENGTH_NAME, Nd4j.scalar(DataType.INT64, 0L));
                }
                if (causalMaskName != null) {
                    bucketMap.put(causalMaskName, elidePrefillCausalMask
                            ? Nd4j.empty(maskDtype)
                            : Nd4j.zeros(maskDtype, 1, 1, activeChunkSeqLen, maxKvLen));
                }
                for (Map.Entry<String, INDArray> kv : kvBuffers.entrySet()) {
                    if (decoder.hasVariable(kv.getKey())) {
                        bucketMap.put(kv.getKey(), kv.getValue());
                    }
                }
                chunkedPrefillInputsBySeqLen.put(activeChunkSeqLen, bucketMap);
            }

            INDArray chunkIdsScratch = chunkIdsScratchBySeqLen.get(activeChunkSeqLen);
            if (chunkIdsScratch == null) {
                chunkIdsScratch = Nd4j.zeros(DataType.INT64, 1, activeChunkSeqLen);
                chunkIdsScratchBySeqLen.put(activeChunkSeqLen, chunkIdsScratch);
            }
            long[] chunkTokenBuf = new long[activeChunkSeqLen];
            for (int i = 0; i < actualChunkLen; i++) {
                chunkTokenBuf[i] = promptTokenIds[chunkOffset + i];
            }
            Nd4j.getAffinityManager().tagLocation(chunkIdsScratch, AffinityManager.Location.HOST);
            new LongPointer(chunkIdsScratch.data().addressPointer()).put(chunkTokenBuf, 0, activeChunkSeqLen);
            INDArray bucketInputIds = bucketMap.get(inputIdsName);
            bucketInputIds.assign(chunkIdsScratch);
            if (positionOffsetName != null) {
                bucketMap.get(positionOffsetName).assign((long) chunkOffset);
            }
            if (cachePositionName != null) {
                bucketMap.get(cachePositionName).assign((long) chunkOffset);
            }
            if (hasActualSequenceLength) {
                bucketMap.get(ACTUAL_SEQUENCE_LENGTH_NAME).assign((long) actualChunkLen);
            }
            INDArray builtMask = null;
            if (!elidePrefillCausalMask && causalMaskName != null) {
                builtMask = GenerationPipeline.buildChunkedPrefillCausalMask(
                        chunkOffset, actualChunkLen, activeChunkSeqLen, maxKvLen, maskDtype);
                bucketMap.get(causalMaskName).assign(builtMask);
            }
            Nd4j.getExecutioner().commit();
            if (builtMask != null && !builtMask.wasClosed()) {
                builtMask.close();
            }
            bucketInputIds.syncToDevice();
            if (positionOffsetName != null) bucketMap.get(positionOffsetName).syncToDevice();
            if (cachePositionName != null) bucketMap.get(cachePositionName).syncToDevice();
            if (hasActualSequenceLength) bucketMap.get(ACTUAL_SEQUENCE_LENGTH_NAME).syncToDevice();
            if (!elidePrefillCausalMask && causalMaskName != null) bucketMap.get(causalMaskName).syncToDevice();

            Map<String, INDArray> outputs = decoder.output(bucketMap, chunkOutputNames);
            if (!skipKvReadback) {
                for (int i = 0; i < kvNames.keyNames.size(); i++) {
                    String keyName = kvNames.keyNames.get(i);
                    String valueName = kvNames.valueNames.get(i);
                    int layer = GenerationPipeline.extractLayerIndex(keyName);
                    INDArray keys = outputs.get("k_rope_" + layer);
                    INDArray values = outputs.get("v_heads_" + layer);
                    if (keys == null || values == null) {
                        throw new IllegalStateException("The draft chunked prefill did not return k_rope_" + layer
                                + "/v_heads_" + layer + " (returned " + outputs.keySet() + ")");
                    }
                    INDArray keyBuf = kvBuffers.get(keyName);
                    INDArray valBuf = kvBuffers.get(valueName);
                    INDArray k4d = keys.rank() == 4
                            ? keys : keys.reshape(1, activeChunkSeqLen, keyBuf.size(2), keyBuf.size(3));
                    INDArray v4d = values.rank() == 4
                            ? values : values.reshape(1, activeChunkSeqLen, valBuf.size(2), valBuf.size(3));
                    keyBuf.get(NDArrayIndex.all(), NDArrayIndex.interval(chunkOffset, chunkOffset + actualChunkLen),
                                    NDArrayIndex.all(), NDArrayIndex.all())
                            .assign(k4d.get(NDArrayIndex.all(), NDArrayIndex.interval(0, actualChunkLen),
                                    NDArrayIndex.all(), NDArrayIndex.all()));
                    valBuf.get(NDArrayIndex.all(), NDArrayIndex.interval(chunkOffset, chunkOffset + actualChunkLen),
                                    NDArrayIndex.all(), NDArrayIndex.all())
                            .assign(v4d.get(NDArrayIndex.all(), NDArrayIndex.interval(0, actualChunkLen),
                                    NDArrayIndex.all(), NDArrayIndex.all()));
                }
                Nd4j.getExecutioner().commit();
            }
            for (INDArray out : outputs.values()) {
                safeClose(out);
            }
            chunkOffset += actualChunkLen;
        }
        this.validRows = actualLen;
        log.info("[Draft] chunked prefill done: actualLen={} chunkSize={} chunks={} maxKvLen={} skipKvReadback={} elideMask={}",
                actualLen, chunkSize, totalChunks, maxKvLen, skipKvReadback, elidePrefillCausalMask);
    }

    private INDArray kvBufferChunked(String name, DataType dtype, long kvHeads, long headDim, boolean skipZeroInit) {
        INDArray buffer = kvBuffers.get(name);
        if (buffer == null) {
            buffer = skipZeroInit
                    ? Nd4j.createUninitialized(dtype, 1, maxKvLen, kvHeads, headDim)
                    : Nd4j.zeros(dtype, 1, maxKvLen, kvHeads, headDim);
            kvBuffers.put(name, buffer);
            return buffer;
        }
        if (buffer.dataType() != dtype || buffer.size(2) != kvHeads || buffer.size(3) != headDim) {
            throw new IllegalStateException("The retained draft KV buffer " + name + " changed geometry: "
                    + buffer.dataType() + Arrays.toString(buffer.shape()) + " vs " + dtype
                    + "[1, " + maxKvLen + ", " + kvHeads + ", " + headDim + "]");
        }
        if (!skipZeroInit) {
            buffer.assign(0);
        }
        return buffer;
    }

    // ───────────────────────────────── prefill ─────────────────────────────────

    private void prefill(int actualLen) {
        List<INDArray> temporaries = new ArrayList<>();
        int[] effective = prefillSeqLen > actualLen ? Arrays.copyOf(promptTokenIds, prefillSeqLen) : promptTokenIds;
        stage(prefillInputs, inputIdsName,
                Nd4j.createFromArray(effective).reshape(1, prefillSeqLen).castTo(DataType.INT64), temporaries);
        if (positionOffsetName != null) {
            stage(prefillInputs, positionOffsetName, Nd4j.scalar(DataType.INT64, 0L), temporaries);
        }
        if (cachePositionName != null) {
            stage(prefillInputs, cachePositionName, Nd4j.scalar(DataType.INT64, 0L), temporaries);
        }
        if (hasActualSequenceLength) {
            stage(prefillInputs, ACTUAL_SEQUENCE_LENGTH_NAME, Nd4j.scalar(DataType.INT64, (long) actualLen), temporaries);
        }
        if (causalMaskName != null) {
            INDArray mask = prefillSeqLen > actualLen
                    ? GenerationPipeline.buildPaddedPrefillCausalMask(actualLen, prefillSeqLen, maxKvLen, maskDtype)
                    : DecoderInputBuilder.buildInGraphCausalMask(prefillSeqLen, maxKvLen, maskDtype);
            stage(prefillInputs, causalMaskName, mask, temporaries);
        }
        // Empty KV inputs tell the attention op to skip the in-place scatter and return the prefill K/V instead.
        for (String name : kvNames.keyNames) {
            prefillInputs.computeIfAbsent(name, n -> Nd4j.empty(decoder.getVariable(n).dataType()));
        }
        for (String name : kvNames.valueNames) {
            prefillInputs.computeIfAbsent(name, n -> Nd4j.empty(decoder.getVariable(n).dataType()));
        }
        // The staging assigns are queued asynchronously on CUDA: the scratch sources stay alive through commit.
        Nd4j.getExecutioner().commit();
        for (INDArray temporary : temporaries) {
            if (!temporary.wasClosed()) temporary.close();
        }
        for (INDArray input : prefillInputs.values()) {
            if (input != null && !input.wasClosed() && input.length() > 0) input.syncToDevice();
        }

        List<String> kvOutputs = new ArrayList<>();
        for (String keyName : kvNames.keyNames) {
            int layer = GenerationPipeline.extractLayerIndex(keyName);
            kvOutputs.add("k_rope_" + layer);
            kvOutputs.add("v_heads_" + layer);
        }
        Map<String, INDArray> outputs = decoder.output(prefillInputs, kvOutputs.toArray(new String[0]));

        List<INDArray> sources = new ArrayList<>();
        for (int i = 0; i < kvNames.keyNames.size(); i++) {
            String keyName = kvNames.keyNames.get(i);
            String valueName = kvNames.valueNames.get(i);
            int layer = GenerationPipeline.extractLayerIndex(keyName);
            INDArray keys = outputs.get("k_rope_" + layer);
            INDArray values = outputs.get("v_heads_" + layer);
            if (keys == null || values == null) {
                throw new IllegalStateException("The draft prefill did not return k_rope_" + layer + "/v_heads_"
                        + layer + " (returned " + outputs.keySet() + ")");
            }
            sources.add(keys);
            sources.add(values);
            long kvHeads;
            long headDim;
            INDArray keyRows = keys;
            INDArray valueRows = values;
            if (keys.rank() == 4) {
                requireSingleBatch(keys, layer);
                kvHeads = keys.size(2);
                headDim = keys.size(3);
            } else {
                long[] cacheShape = decoder.getVariable(keyName).getShape();
                if (cacheShape == null || cacheShape.length != 4 || cacheShape[2] <= 0 || cacheShape[3] <= 0) {
                    throw new IllegalStateException("The draft prefill returned rank-" + keys.rank()
                            + " K/V for layer " + layer + " and the cache placeholder " + keyName
                            + " declares no [batch, seq, heads, dim] shape to reshape it with");
                }
                kvHeads = cacheShape[2];
                headDim = cacheShape[3];
                keyRows = keys.reshape(1, prefillSeqLen, kvHeads, headDim);
                valueRows = values.reshape(1, prefillSeqLen, kvHeads, headDim);
            }
            INDArray keyBuffer = kvBuffer(keyName, declaredDtype(keyName, keys), kvHeads, headDim);
            INDArray valueBuffer = kvBuffer(valueName, declaredDtype(valueName, values), kvHeads, headDim);
            // Only the live prompt rows [0, N) enter the cache; padding rows stay zero and masked.
            keyBuffer.get(NDArrayIndex.all(), NDArrayIndex.interval(0, actualLen),
                    NDArrayIndex.all(), NDArrayIndex.all()).assign(
                    keyRows.get(NDArrayIndex.all(), NDArrayIndex.interval(0, actualLen),
                            NDArrayIndex.all(), NDArrayIndex.all()));
            valueBuffer.get(NDArrayIndex.all(), NDArrayIndex.interval(0, actualLen),
                    NDArrayIndex.all(), NDArrayIndex.all()).assign(
                    valueRows.get(NDArrayIndex.all(), NDArrayIndex.interval(0, actualLen),
                            NDArrayIndex.all(), NDArrayIndex.all()));
        }
        Nd4j.getExecutioner().commit();
        for (INDArray source : sources) {
            if (!source.wasClosed()) source.close();
        }
        this.validRows = actualLen;
    }

    private static void requireSingleBatch(INDArray kv, int layer) {
        if (kv.size(0) != 1) {
            throw new IllegalStateException("The draft decode loop is single-sequence: layer " + layer
                    + " prefill K/V has batch " + kv.size(0));
        }
    }

    private DataType declaredDtype(String name, INDArray prefillOutput) {
        DataType declared = decoder.getVariable(name).dataType();
        return declared == null || declared == DataType.UNKNOWN ? prefillOutput.dataType() : declared;
    }

    private INDArray kvBuffer(String name, DataType dtype, long kvHeads, long headDim) {
        INDArray buffer = kvBuffers.get(name);
        if (buffer == null) {
            buffer = Nd4j.zeros(dtype, 1, maxKvLen, kvHeads, headDim);
            kvBuffers.put(name, buffer);
            return buffer;
        }
        if (buffer.dataType() != dtype || buffer.size(2) != kvHeads || buffer.size(3) != headDim) {
            throw new IllegalStateException("The retained draft KV buffer " + name + " changed geometry: "
                    + buffer.dataType() + Arrays.toString(buffer.shape()) + " vs " + dtype
                    + "[1, " + maxKvLen + ", " + kvHeads + ", " + headDim + "]");
        }
        buffer.assign(0);
        return buffer;
    }

    /**
     * Stage {@code fresh} as the array bound to {@code name}: adopted on first use, otherwise copied over the
     * retained array so its device address stays stable. The scratch is closed by the caller after a commit.
     */
    private static void stage(Map<String, INDArray> inputs, String name, INDArray fresh, List<INDArray> temporaries) {
        INDArray retained = inputs.get(name);
        if (retained == null) {
            inputs.put(name, fresh);
            return;
        }
        if (retained.dataType() != fresh.dataType() || !Arrays.equals(retained.shape(), fresh.shape())) {
            throw new IllegalStateException("The retained draft input '" + name + "' changed geometry: "
                    + retained.dataType() + Arrays.toString(retained.shape()) + " vs "
                    + fresh.dataType() + Arrays.toString(fresh.shape()));
        }
        retained.assign(fresh);
        temporaries.add(fresh);
    }

    // ───────────────────────────────── decode ─────────────────────────────────

    /**
     * The first decode forward: feeds {@code firstTokenId} at position {@code actualLen}, which writes KV row
     * {@code actualLen} and builds the scalar decode plan; the plan is then frozen (first generation only) and
     * its identity resolved.
     */
    private void warmupDecode(int firstTokenId, int actualLen, boolean fresh) {
        decodeInputIds = adoptDecodeArray(decodeInputIds, Nd4j.zeros(DataType.INT64, 1, 1));
        if (positionOffsetName != null) {
            decodePositionOffset = adoptDecodeArray(decodePositionOffset, Nd4j.scalar(DataType.INT64, 0L));
        }
        if (cachePositionName != null) {
            decodeCachePosition = adoptDecodeArray(decodeCachePosition, Nd4j.scalar(DataType.INT64, 0L));
        }
        if (causalMaskName != null) {
            decodeCausalMask = adoptDecodeArray(decodeCausalMask,
                    DecoderInputBuilder.buildInGraphDecodeMask(actualLen, maxKvLen, maskDtype));
        }
        if (hasActualSequenceLength) {
            decodeActualSequenceLength = adoptDecodeArray(decodeActualSequenceLength,
                    Nd4j.scalar(DataType.INT64, 1L));
        }

        stepInputs(firstTokenId, actualLen);
        Map<String, INDArray> outputs = decoder.output(decodeInputs(), logitsOnly);
        INDArray logits = outputs.get(logitsName);
        if (logits == null || logits.rank() < 2 || logits.rank() > 3) {
            throw new IllegalStateException("The draft decode forward did not return rank-2/3 logits '" + logitsName
                    + "' (returned " + outputs.keySet() + ")");
        }
        this.vocabSize = logits.size(logits.rank() - 1);
        // Reading one logit is the host-visible completion boundary for the prefill copies this forward consumed.
        final double completionProbe = logits.getDouble(0);
        logits.close();
        log.info("[Draft] decode plan built: promptLen={} prefillSeqLen={} maxKvLen={} vocab={} layers={} probe={}",
                actualLen, prefillSeqLen, maxKvLen, vocabSize, kvNames.keyNames.size(), completionProbe);

        // Re-fetch the decoder's live session: prefillChunked() may have enabled native causal
        // masking on DotProductAttentionV2 and invalidated/replaced the pre-existing session.
        session = decoder.getOrCreateSession();
        executor = session != null ? session.getDynamicShapePlanExecutor() : null;
        planHandle = executor != null ? executor.getNativePlanHandle() : null;
        if (executor == null || planHandle == null || planHandle.isNull()) {
            throw new IllegalStateException("The native draft DSP plan handle is unavailable after the draft "
                    + "decode forward");
        }
        DynamicShapePlan plan = executor.getCurrentPlan();
        if (plan == null) {
            throw new IllegalStateException("The draft executor has no current plan after the draft decode forward");
        }
        if (fresh) {
            executor.setMaxKvCacheLength((int) maxKvLen);
            // Only logits are requested on the decode plan: no KV output slot exists to max-allocate.
            executor.configureMaxAllocationForKvCache(outputs);
            boolean forcedSlotBySlot = decoder.getGraphExecutionMode() == GraphExecutionMode.SLOT_BY_SLOT
                    || Nd4j.getEnvironment().tritonSkipKernels();
            if (!forcedSlotBySlot) executor.setShapesFrozen(true);
        }
        contextHandle = executor.getCachedOpContext();
        numPlanExternalInputs = plan.getExternalInputKeys().length;
        numPlanOutputs = plan.getRequestedOutputs().size();
        inputIdsExtIdx = resolveInput(inputIdsName);
        positionOffsetExtIdx = positionOffsetName != null ? resolveInput(positionOffsetName) : -1;
        cachePositionExtIdx = cachePositionName != null ? resolveInput(cachePositionName) : -1;
        causalMaskExtIdx = causalMaskName != null ? resolveInput(causalMaskName) : -1;
        logitsOutputIdx = executor.findOutputIndex(logitsName);
        if (logitsOutputIdx < 0) {
            throw new IllegalStateException("The draft decode plan does not list the logits output '" + logitsName
                    + "' among its requested outputs");
        }
        kvInputExtIndices = new int[2 * kvNames.keyNames.size()];
        int k = 0;
        for (String name : kvNames.keyNames) kvInputExtIndices[k++] = resolveInput(name);
        for (String name : kvNames.valueNames) kvInputExtIndices[k++] = resolveInput(name);
        // Rows [0, N) from the prefill plus row N written by this forward.
        this.validRows = actualLen + 1L;
    }

    private int resolveInput(String name) {
        int index = executor.findExternalInputIndex(name);
        if (index < 0) {
            throw new IllegalStateException("The draft decode plan does not register the external input '" + name
                    + "'");
        }
        return index;
    }

    /** Adopt {@code fresh} on first use, else overwrite the retained array so its address stays stable. */
    private static INDArray adoptDecodeArray(INDArray retained, INDArray fresh) {
        if (retained == null) return fresh;
        if (retained.dataType() != fresh.dataType() || !Arrays.equals(retained.shape(), fresh.shape())) {
            throw new IllegalStateException("The retained draft decode input changed geometry: "
                    + retained.dataType() + Arrays.toString(retained.shape()) + " vs "
                    + fresh.dataType() + Arrays.toString(fresh.shape()));
        }
        retained.assign(fresh);
        Nd4j.getExecutioner().commit();
        fresh.close();
        return retained;
    }

    /** The decode inputs, in a stable order, bound to the retained arrays. */
    private Map<String, INDArray> decodeInputs() {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put(inputIdsName, decodeInputIds);
        if (causalMaskName != null) inputs.put(causalMaskName, decodeCausalMask);
        if (positionOffsetName != null) inputs.put(positionOffsetName, decodePositionOffset);
        if (cachePositionName != null) inputs.put(cachePositionName, decodeCachePosition);
        if (hasActualSequenceLength) inputs.put(ACTUAL_SEQUENCE_LENGTH_NAME, decodeActualSequenceLength);
        for (Map.Entry<String, INDArray> kv : kvBuffers.entrySet()) {
            if (decoder.hasVariable(kv.getKey())) inputs.put(kv.getKey(), kv.getValue());
        }
        return inputs;
    }

    /** Write one decode step's inputs: the token at {@code position}, the position scalars and the one-row mask. */
    private void stepInputs(long token, long position) {
        decodeInputIds.putScalar(new long[]{0, 0}, token);
        if (decodePositionOffset != null) decodePositionOffset.putScalar(new long[]{}, position);
        if (decodeCachePosition != null) decodeCachePosition.putScalar(new long[]{}, position);
        if (decodeActualSequenceLength != null) decodeActualSequenceLength.putScalar(new long[]{}, 1L);
        INDArray mask = null;
        if (decodeCausalMask != null) {
            // Every forward rewrites its full mask: rows a rejected window left behind are never visible.
            mask = DecoderInputBuilder.buildInGraphDecodeMask(position, maxKvLen, maskDtype);
            decodeCausalMask.assign(mask);
        }
        Nd4j.getExecutioner().commit();
        if (mask != null) mask.close();
        decodeInputIds.syncToDevice();
        if (decodePositionOffset != null) decodePositionOffset.syncToDevice();
        if (decodeCachePosition != null) decodeCachePosition.syncToDevice();
        if (decodeCausalMask != null) decodeCausalMask.syncToDevice();
        if (decodeActualSequenceLength != null) decodeActualSequenceLength.syncToDevice();
    }

    /** One decode forward of the frozen draft plan: consume {@code token} at {@code position}, write its KV row. */
    private void forward(long token, long position) {
        stepInputs(token, position);
        // outputDirect stays on the frozen plan; the requested outputs are exactly the plan's (logits only).
        Map<String, INDArray> outputs = decoder.outputDirect(decodeInputs(), logitsOnly);
        for (INDArray output : outputs.values()) {
            if (output != null && !output.wasClosed()) output.close();
        }
    }

    // ───────────────────────────── committed-token bookkeeping ─────────────────────────────

    /**
     * Bring the draft KV up to date with the target's committed tokens: forward every committed token whose row
     * {@code [validRows, position)} the draft has not consumed. Called before every native decode, so appended
     * tokens, a constrained decode or a zero-depth speculation never leave the draft behind.
     *
     * @param generatedSoFar every token generated so far, across calls; element {@code j} sits at position
     *                       {@code N + j}
     * @param position       the target's next write position (the position of the unwritten last token); the
     *                       committed rows are {@code [0, position)}
     */
    void syncTo(List<Integer> generatedSoFar, long position) {
        requireOpen();
        // Rows past `position` hold the K/V of rejected drafts: invisible (every mask is rebuilt from the
        // forward's own position) and overwritten before they could matter.
        if (validRows > position) validRows = position;
        if (validRows == position) return;
        final long first = validRows;
        while (validRows < position) {
            forward(committedToken(generatedSoFar, validRows), validRows);
            validRows++;
        }
        log.info("[Draft] caught up {} committed tokens [{}, {})", position - first, first, position);
    }

    /** The native loop forwarded the draft through every token it committed: rows {@code [0, position)} are valid. */
    void commitNative(long position) {
        requireOpen();
        this.validRows = position;
    }

    private long committedToken(List<Integer> generatedSoFar, long position) {
        if (position < promptTokenIds.length) return promptTokenIds[(int) position];
        long index = position - promptTokenIds.length;
        if (generatedSoFar == null || index >= generatedSoFar.size()) {
            throw new IllegalStateException("The draft catch-up needs the committed token at position " + position
                    + " but only " + (generatedSoFar == null ? 0 : generatedSoFar.size())
                    + " tokens were generated after the " + promptTokenIds.length + "-token prompt");
        }
        return generatedSoFar.get((int) index);
    }

    /** Rows {@code [0, validRows)} of the draft KV hold the committed tokens (diagnostics and tests). */
    long validRows() {
        return validRows;
    }

    /**
     * Attach this draft to {@code op}: {@code SPECULATOR_TYPE_DRAFT} with depth {@code effectiveK} and the draft
     * plan. Must precede {@code withMtpPrefixSelect}, like every trailer.
     */
    void attachTo(AutoregressiveDecode op, int effectiveK, int actualSeqLenExtIdx) {
        requireOpen();
        op.withSpeculativeDecoding(effectiveK, AutoregressiveDecode.SPECULATOR_TYPE_DRAFT);
        op.withActualSequenceLengthExtIdx(actualSeqLenExtIdx);
        op.withDraftPlan(planHandle, contextHandle, numPlanExternalInputs, numPlanOutputs,
                inputIdsExtIdx, -1 /* position ids: not driven */, causalMaskExtIdx,
                positionOffsetExtIdx, cachePositionExtIdx,
                -1 /* attention mask: not driven */, -1 /* attention-mask reformat: not driven */,
                logitsOutputIdx, kvInputExtIndices);
    }

    private void requireOpen() {
        if (closed) throw new IllegalStateException("The draft-model state is closed");
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        try {
            session.clearAllCaches();
        } catch (Exception e) {
            log.warn("[Draft] error clearing the draft session: {}", e.getMessage());
        }
        executor = null;
        planHandle = null;
        contextHandle = null;
        closeAll(prefillInputs);
        for (Map<String, INDArray> bucketMap : chunkedPrefillInputsBySeqLen.values()) {
            for (Map.Entry<String, INDArray> entry : bucketMap.entrySet()) {
                if (!kvBuffers.containsKey(entry.getKey())) {
                    safeClose(entry.getValue());
                }
            }
            bucketMap.clear();
        }
        chunkedPrefillInputsBySeqLen.clear();
        for (INDArray scratch : chunkIdsScratchBySeqLen.values()) {
            safeClose(scratch);
        }
        chunkIdsScratchBySeqLen.clear();
        closeAll(kvBuffers);
        safeClose(decodeInputIds);
        safeClose(decodePositionOffset);
        safeClose(decodeCachePosition);
        safeClose(decodeCausalMask);
        safeClose(decodeActualSequenceLength);
        decodeInputIds = null;
        decodePositionOffset = null;
        decodeCachePosition = null;
        decodeCausalMask = null;
        decodeActualSequenceLength = null;
    }

    private static void closeAll(Map<String, INDArray> arrays) {
        for (INDArray array : arrays.values()) safeClose(array);
        arrays.clear();
    }

    private static void safeClose(INDArray array) {
        if (array == null || array.wasClosed()) return;
        try {
            array.close();
        } catch (Exception e) {
            log.warn("[Draft] error closing a draft array: {}", e.getMessage());
        }
    }
}
