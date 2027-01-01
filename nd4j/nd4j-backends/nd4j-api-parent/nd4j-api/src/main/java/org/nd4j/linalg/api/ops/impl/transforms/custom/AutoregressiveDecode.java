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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import lombok.Getter;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.bytedeco.javacpp.Pointer;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Autoregressive decode loop as a single native op.
 *
 * Runs the full autoregressive decode loop in C++, eliminating per-step
 * Java to C++ round-trips. Handles: plan execute, KV scatter, token sample,
 * embedding lookup, input buffer advance, repeat.
 *
 * Inputs:
 *   0: prefillEmbeddings [1, seqLen, hidden]
 *   1: embeddingTable [vocabSize, hidden]
 *   2: inputIds [1, seqLen] INT64
 *   3: attentionMask [1, 1, 1, maxKvLen] (optional via mask)
 *   4: positionIds [1, 1] INT64 (optional via mask)
 *   5..5+2N-1: staticKvBuffers (N key + N value) (optional via mask)
 *   after KV: planExternalInputs[numPlanExternalInputs]
 *
 * Outputs:
 *   0: generatedTokenIds [maxNewTokens] INT64
 *   1: tokenCount [1] INT64
 *   2: timingInfo [16] FLOAT (timing/speculative metrics; negative [6] means repetition finish;
 *      [5]/[6] and [10]-[15] describe the settled window - steps that compiled, captured,
 *      warmed up or failed a segment are excluded, see the native shape function)
 *
 * iArgs layout (when plan config is present):
 *   0: maxNewTokens
 *   1: eosTokenId
 *   2: numKvPairs
 *   3: prefillSeqLen
 *   4: optionalInputMask (bits 12-13 are not input flags: they carry the native KVQuantFormat of the
 *      INT8-stored KV caches, see {@link #withKvQuantFormat(int)}; 0 = INT8 = absent)
 *   5: planHandleLow (lower 32 bits)
 *   6: planHandleHigh (upper 32 bits)
 *   7: contextHandleLow (lower 32 bits of OpaqueContext pointer)
 *   8: contextHandleHigh (upper 32 bits of OpaqueContext pointer)
 *   9: numPlanExternalInputs
 *  10: numPlanOutputs
 *  11: embeddingsExtIdx
 *  12: maskExtIdx
 *  13: causalMaskExtIdx (-1 if unused)
 *  14: posIdsExtIdx
 *  15: inputIdsExtIdx
 *  16: logitsOutputIdx
 *  17..17+2*numKvPairs-1: kvInputExtIndices
 *  17+2*numKvPairs..17+4*numKvPairs-1: kvOutputIndices
 *  after kv indices: additional stop token IDs
 *
 * tArgs:
 *   0: temperature
 *   1: topP
 *   2: topK (as double)
 *   3: repetitionPenalty (1.0 = disabled)
 *   4: decodeStrategy (SamplingConfig.DecodeStrategy ordinal: AUTO/GREEDY/SAMPLE/SPECULATIVE/CONTRASTIVE/BEAM)
 *   5: batchMax (ADR 0106 B dimension)
 *   6: windowMax (ADR 0106 W dimension)
 *   7: activeBatch
 *   8: activeWindow
 *   9: hiddenOutputIdx (-1 when unused)
 *   10: numBeams
 *   11: lengthPenalty
 *   12: penaltyAlpha
 *   13: contrastiveTopK
 *   14: minP
 *   15: frequencyPenalty
 *   16: presencePenalty
 *   17: minNewTokens
 *   18: generatedTokenOffset
 *   19: seed low 32 bits
 *   20: seed high 32 bits
 *   21: typicalP (1.0 = off)
 *   22: xtcProbability (0.0 = off)
 *   23: xtcThreshold (default 0.1)
 *   24: speculativeK (0 = off; ADR 0106 Phase 2 n-gram speculation)
 *   25: speculatorType (0=none, 1=NGRAM, 2=bundled MTP predictor, 3=draft model; ADR 0106 Phase 2)
 *   26: actualSequenceLengthExtIdx (-1 when the target graph has no recurrent-length control)
 *   27..42: optional MTP metadata, or the draft-model metadata (see {@link #withDraftPlan})
 *   43: nativeRepetitionLoopMaxPeriod (0 = disabled)
 *   44: nativeRepetitionLoopMaxRepeats (0 = disabled)
 *   45..: draft-model trailer (marker, then the draft KV ext-input indices), then the optional prefix-select trailer
 */
@NoArgsConstructor
public class AutoregressiveDecode extends DynamicCustomOp {
    private static final long STOP_SEQUENCE_TRAILER_MAGIC = -1398034256L;
    private static final long STOP_SEQUENCE_TRAILER_VERSION = 1L;
    private static final long STOP_SEQUENCE_MASK = 512L;
    /**
     * optionalMask bits 12-13 are a value field, not input flags: the native {@code KVQuantFormat} of the
     * INT8-stored KV caches (0 = INT8, 1 = FP8 E4M3, 2 = FP8 E5M2, 3 = INT4). It is the only way the DSP_DIAG
     * KV row readers can tell those row encodings apart, since every one of them is an INT8-typed cache.
     */
    private static final int KV_QUANT_FORMAT_MASK_SHIFT = 12;
    private static final long KV_QUANT_FORMAT_MASK = 3L << KV_QUANT_FORMAT_MASK_SHIFT;
    /**
     * optionalMask bit 15 (32768): non-final streaming chunk soft-stop boundary for speculative
     * decoding. Stops cleanly once {@code tokensGenerated >= maxNewTokens - speculativeK} so every
     * speculative step in the chunk runs at full depth {@code speculativeK} without tail-clamping.
     */
    public static final long SOFT_CHUNK_STOP_MASK = 32768L;
    /** optionalMask bit 16 (65536): native PLE n-gram hasher trailer at end of iArgs. */
    public static final long PLE_NGRAM_TRAILER_MASK = 65536L;
    private static final long PLE_NGRAM_TRAILER_MAGIC = 0x504C454EL; // "PLEN"
    /** optionalMask bit 17 (131072): optional MTP QSA indexer key-cache trailer at end of iArgs. */
    public static final long MTP_QSA_TRAILER_MASK = 131072L;
    private static final long MTP_QSA_TRAILER_MAGIC = 0x4D515341L; // "MQSA"
    /** optionalMask bit 18 (262144): DFlash2 block-diffusion drafter (speculatorType 4 or 5 MoHP). */
    public static final long DFLASH2_PLAN_MASK = 262144L;
    private static final long DFLASH2_TRAILER_MARKER = 0x44464C32L; // "DFL2"
    private static final long DFLASH2_MOHP_TRAILER_MARKER = 0x44464D48L; // "DFMH"
    public static final int DFLASH2_MAX_LAYERS = 16;

    public static final int DECODE_STRATEGY_AUTO = 0;
    public static final int DECODE_STRATEGY_GREEDY = 1;
    public static final int DECODE_STRATEGY_SAMPLE = 2;
    public static final int DECODE_STRATEGY_SPECULATIVE = 3;
    public static final int DECODE_STRATEGY_CONTRASTIVE = 4;
    public static final int DECODE_STRATEGY_BEAM = 5;
    public static final int SPECULATOR_TYPE_NONE = 0;
    public static final int SPECULATOR_TYPE_NGRAM = 1;
    public static final int SPECULATOR_TYPE_MTP = 2;
    /** A second full decoder (its own plan, context and KV caches) proposes the drafts; see {@link #withDraftPlan}. */
    public static final int SPECULATOR_TYPE_DRAFT = 3;
    /** DFlash2 block-diffusion drafter (fixed-block parallel draft + target context KV materialization). */
    public static final int SPECULATOR_TYPE_DFLASH2 = 4;
    /** MoHP: DFlash2 block-diffusion drafter fused on token #1 with bundled MTP predictor. */
    public static final int SPECULATOR_TYPE_DFLASH2_MOHP = 5;
    /** Most KV-cache ext inputs a draft model may declare (native AutoregressiveDecodeConfig.DRAFT_MAX_KV_INPUTS). */
    public static final int DRAFT_MAX_KV_INPUTS = 256;
    public static final int NATIVE_FINISH_NONE = 0;
    public static final int NATIVE_FINISH_REPETITION = 1;

    @Getter private int maxNewTokens;
    @Getter private int eosTokenId;
    @Getter private int numKvPairs;
    @Getter private int prefillSeqLen;
    @Getter private double temperature;
    @Getter private double topP;
    @Getter private int topK;
    @Getter private double repetitionPenalty;
    @Getter private int optionalInputMask;
    /** Native KVQuantFormat of the INT8-stored KV caches (optionalMask bits 12-13); 0 = INT8. */
    @Getter private int kvQuantFormat = KVCacheQuantize.FORMAT_INT8;
    private boolean hasPlanLayout;
    private boolean stopSequencesConfigured;
    private boolean pleTrailerAttached;
    private boolean mtpQsaTrailerAttached;
    @Getter private int decodeStrategy = DECODE_STRATEGY_AUTO;
    @Getter private int batchMax = 1;
    @Getter private int windowMax = 1;
    @Getter private int activeBatch = 1;
    @Getter private int activeWindow = 1;
    @Getter private int hiddenOutputIdx = -1;
    @Getter private int numBeams = 1;
    @Getter private double lengthPenalty = 1.0;
    @Getter private double penaltyAlpha = 0.0;
    @Getter private int contrastiveTopK = 0;
    @Getter private double minP = 0.0;
    @Getter private double frequencyPenalty = 0.0;
    @Getter private double presencePenalty = 0.0;
    @Getter private int minNewTokens = 0;
    @Getter private int generatedTokenOffset = 0;
    @Getter private long seed = 0L;
    @Getter private double typicalP = 1.0;
    @Getter private double xtcProbability = 0.0;
    @Getter private double xtcThreshold = 0.1;
    // ADR 0106 Phase 2: n-gram speculative decoding parameters (tArgs[24/25]).
    // speculativeK=0 (default) leaves the W=1 path completely unchanged.
    @Getter private int speculativeK = 0;     // 0=off; >0 enables speculation
    @Getter private int speculatorType = 0;   // 0=none, 1=NGRAM, 2=MTP, 3=DRAFT MODEL
    @Getter private int actualSequenceLengthExtIdx = -1;
    @Getter private int nativeRepetitionLoopMaxPeriod = 0;
    @Getter private int nativeRepetitionLoopMaxRepeats = 0;

    private static int resolveScalarDecodeStrategy(double temperature, int topK, double topP) {
        return (temperature <= 0.0 || (topK <= 1 && topP <= 0.0))
                ? DECODE_STRATEGY_GREEDY : DECODE_STRATEGY_SAMPLE;
    }

    private static double seedLowBits(long seed) {
        return (double) (seed & 0xFFFFFFFFL);
    }

    private static double seedHighBits(long seed) {
        return (double) ((seed >>> 32) & 0xFFFFFFFFL);
    }

    private static long combineSeed(double lowBits, double highBits) {
        long low = ((long) lowBits) & 0xFFFFFFFFL;
        long high = ((long) highBits) & 0xFFFFFFFFL;
        return (high << 32) | low;
    }

    private void addSamplingPolicyArguments(double temperature, double topP, int topK, double repetitionPenalty) {
        this.decodeStrategy = resolveScalarDecodeStrategy(temperature, topK, topP);
        addSamplingPolicyArguments(temperature, topP, topK, repetitionPenalty,
                this.decodeStrategy, 1, 1, 1, 1, -1, 1, 1.0, 0.0, 0,
                0.0, 0.0, 0.0, 0, 0, 0L,
                1.0, 0.0, 0.1);
    }

    private void addSamplingPolicyArguments(double temperature, double topP, int topK, double repetitionPenalty,
                                            int decodeStrategy, int batchMax, int windowMax,
                                            int activeBatch, int activeWindow, int hiddenOutputIdx,
                                            int numBeams, double lengthPenalty,
                                            double penaltyAlpha, int contrastiveTopK,
                                            double minP, double frequencyPenalty,
                                            double presencePenalty, int minNewTokens,
                                            int generatedTokenOffset, long seed) {
        addSamplingPolicyArguments(temperature, topP, topK, repetitionPenalty,
                decodeStrategy, batchMax, windowMax, activeBatch, activeWindow, hiddenOutputIdx,
                numBeams, lengthPenalty, penaltyAlpha, contrastiveTopK,
                minP, frequencyPenalty, presencePenalty, minNewTokens, generatedTokenOffset, seed,
                this.typicalP, this.xtcProbability, this.xtcThreshold);
    }

    private void addSamplingPolicyArguments(double temperature, double topP, int topK, double repetitionPenalty,
                                            int decodeStrategy, int batchMax, int windowMax,
                                            int activeBatch, int activeWindow, int hiddenOutputIdx,
                                            int numBeams, double lengthPenalty,
                                            double penaltyAlpha, int contrastiveTopK,
                                            double minP, double frequencyPenalty,
                                            double presencePenalty, int minNewTokens,
                                            int generatedTokenOffset, long seed,
                                            double typicalP, double xtcProbability,
                                            double xtcThreshold) {
        this.temperature = temperature;
        this.topP = topP;
        this.topK = topK;
        this.repetitionPenalty = repetitionPenalty;
        this.decodeStrategy = decodeStrategy;
        this.batchMax = batchMax;
        this.windowMax = windowMax;
        this.activeBatch = activeBatch;
        this.activeWindow = activeWindow;
        this.hiddenOutputIdx = hiddenOutputIdx;
        this.numBeams = numBeams;
        this.lengthPenalty = lengthPenalty;
        this.penaltyAlpha = penaltyAlpha;
        this.contrastiveTopK = contrastiveTopK;
        this.minP = minP;
        this.frequencyPenalty = frequencyPenalty;
        this.presencePenalty = presencePenalty;
        this.minNewTokens = minNewTokens;
        this.generatedTokenOffset = generatedTokenOffset;
        this.seed = seed;
        this.typicalP = typicalP;
        this.xtcProbability = xtcProbability;
        this.xtcThreshold = xtcThreshold;

        // Args 0..3 are the legacy scalar sampler contract. Args 4+ are the ADR 0106 policy envelope.
        // Args 21-23 are typical-p / XTC (appended; existing indices never renumbered).
        addTArgument(temperature, topP, (double) topK, repetitionPenalty,
                (double) decodeStrategy,
                (double) batchMax,
                (double) windowMax,
                (double) activeBatch,
                (double) activeWindow,
                (double) hiddenOutputIdx,
                (double) numBeams,
                lengthPenalty,
                penaltyAlpha,
                (double) contrastiveTopK,
                minP,
                frequencyPenalty,
                presencePenalty,
                (double) minNewTokens,
                (double) generatedTokenOffset,
                seedLowBits(seed),
                seedHighBits(seed),
                typicalP,
                xtcProbability,
                xtcThreshold);
        appendNativeRepetitionArgumentsIfEnabled();
    }

    private void appendNativeRepetitionArgumentsIfEnabled() {
        if (nativeRepetitionLoopMaxPeriod <= 0 || nativeRepetitionLoopMaxRepeats <= 0) {
            if (tArguments.size() > 43) tArguments.set(43, 0.0);
            if (tArguments.size() > 44) tArguments.set(44, 0.0);
            return;
        }
        while (tArguments.size() < 43) {
            tArguments.add(tArguments.size() == 26 ? -1.0 : 0.0);
        }
        if (tArguments.size() == 43) tArguments.add((double) nativeRepetitionLoopMaxPeriod);
        else tArguments.set(43, (double) nativeRepetitionLoopMaxPeriod);
        if (tArguments.size() == 44) tArguments.add((double) nativeRepetitionLoopMaxRepeats);
        else tArguments.set(44, (double) nativeRepetitionLoopMaxRepeats);
    }

    /**
     * Full constructor for native decode loop with plan handle.
     *
     * @param prefillEmbeddings  merged embeddings for step 0 [1, seqLen, hidden]
     * @param embeddingTable     token embedding table [vocabSize, hidden]
     * @param inputIds           prompt token IDs [1, seqLen] INT64
     * @param attentionMask      initial attention mask [1, 1, 1, maxKvLen] (nullable)
     * @param positionIds        initial position IDs [1, 1] INT64 (nullable)
     * @param staticKvBuffers    pre-allocated static KV cache tensors (nullable)
     * @param planHandle         native plan pointer (from DynamicShapePlanExecutor)
     * @param contextHandle      OpaqueContext pointer with ext inputs registered (persistent)
     * @param numPlanExternalInputs number of external inputs in the plan
     * @param numPlanOutputs     number of plan outputs
     * @param embeddingsExtIdx   index of inputs_embeds in plan ext inputs
     * @param maskExtIdx         index of attention_mask in plan ext inputs
     * @param causalMaskExtIdx   index of causal_mask (-1 if unused)
     * @param posIdsExtIdx       index of position_ids in plan ext inputs
     * @param inputIdsExtIdx     index of input_ids in plan ext inputs
     * @param logitsOutputIdx    which plan output is the logits tensor
     * @param attnMaskReformatExtIdx index of attn_mask_reformat (-1 if unused)
     * @param cachePositionExtIdx ext input index for cache_position / seqlens_k (-1 if unused).
     *                            When &gt;= 0, enables in-place KV write: the onnx_mha op writes
     *                            new K/V at this position into pastKey/pastValue, skipping the
     *                            bulk past→present copy. The decode loop updates the device-side
     *                            value each step. Sets planOwnsKvScatter to skip external KV scatter.
     * @param kvInputExtIndices  ext input indices for past_key_values (2*numKvPairs)
     * @param kvOutputIndices    plan output indices for present KVs (2*numKvPairs)
     * @param maxNewTokens       maximum decode steps
     * @param eosTokenId         end-of-sequence token
     * @param numKvPairs         number of KV layer pairs
     * @param prefillSeqLen      length of the prefill sequence
     * @param temperature        sampling temperature (0 = greedy)
     * @param topK               top-K sampling (0 = disabled)
     * @param topP               nucleus sampling threshold (0 = disabled)
     * @param repetitionPenalty  repetition penalty (1.0 = disabled)
     * @param additionalStopIds  additional stop token IDs (may be null)
     */
    public AutoregressiveDecode(INDArray prefillEmbeddings,
                                 INDArray embeddingTable,
                                 INDArray inputIds,
                                 INDArray attentionMask,
                                 INDArray positionIds,
                                 INDArray[] staticKvBuffers,
                                 Pointer planHandle,
                                 Pointer contextHandle,
                                 int numPlanExternalInputs,
                                 int numPlanOutputs,
                                 int embeddingsExtIdx,
                                 int maskExtIdx,
                                 int causalMaskExtIdx,
                                 int posIdsExtIdx,
                                 int inputIdsExtIdx,
                                 int logitsOutputIdx,
                                 int attnMaskReformatExtIdx,
                                 int cachePositionExtIdx,
                                 int[] kvInputExtIndices,
                                 int[] kvOutputIndices,
                                 int maxNewTokens,
                                 int eosTokenId,
                                 int numKvPairs,
                                 int prefillSeqLen,
                                 double temperature,
                                 int topK,
                                 double topP,
                                 double repetitionPenalty,
                                 Set<Integer> additionalStopIds) {
        // Build input array
        int optionalMask = 0;
        List<INDArray> inputList = new ArrayList<>();
        inputList.add(prefillEmbeddings);
        inputList.add(embeddingTable);
        inputList.add(inputIds);
        if (attentionMask != null) {
            inputList.add(attentionMask);
            optionalMask |= 1;
        }
        if (positionIds != null) {
            inputList.add(positionIds);
            optionalMask |= 2;
        }
        if (staticKvBuffers != null) {
            optionalMask |= 4;
            for (INDArray kv : staticKvBuffers) {
                if (kv != null) inputList.add(kv);
            }
        }
        // optionalMask bit 3 signals attnMaskReformatExtIdx is present in iArgs.
        if (attnMaskReformatExtIdx >= 0) {
            optionalMask |= 8;
        }
        // optionalMask bit 4: in-place KV write mode.
        // When cachePositionExtIdx >= 0, the onnx_mha op writes K/V directly into
        // pastKey/pastValue at cache_position, eliminating the bulk copy.
        // planOwnsKvScatter is set in C++ so the decode loop skips external KV scatter.
        if (cachePositionExtIdx >= 0) {
            optionalMask |= 16;
        }
        // Plan ext inputs read from the persistent OpaqueContext in C++.
        this.hasPlanLayout = true;
        this.optionalInputMask = optionalMask;

        addInputArgument(inputList.toArray(new INDArray[0]));

        this.maxNewTokens = maxNewTokens;
        this.eosTokenId = eosTokenId;
        this.numKvPairs = numKvPairs;
        this.prefillSeqLen = prefillSeqLen;
        this.temperature = temperature;
        this.topK = topK;
        this.topP = topP;
        this.repetitionPenalty = repetitionPenalty;

        // Encode plan handle as two 32-bit integers
        long planAddr = planHandle != null ? planHandle.address() : 0L;
        long planLow = planAddr & 0xFFFFFFFFL;
        long planHigh = (planAddr >>> 32) & 0xFFFFFFFFL;

        // Encode context handle as two 32-bit integers
        long ctxAddr = contextHandle != null ? contextHandle.address() : 0L;
        long ctxLow = ctxAddr & 0xFFFFFFFFL;
        long ctxHigh = (ctxAddr >>> 32) & 0xFFFFFFFFL;

        // iArgs: fixed layout
        // 0: maxNewTokens, 1: eosTokenId, 2: numKvPairs, 3: prefillSeqLen, 4: optionalMask
        // 5: planHandleLow, 6: planHandleHigh
        // 7: contextHandleLow, 8: contextHandleHigh
        // 9: numPlanExternalInputs, 10: numPlanOutputs
        // 11: embeddingsExtIdx, 12: maskExtIdx, 13: causalMaskExtIdx
        // 14: posIdsExtIdx, 15: inputIdsExtIdx, 16: logitsOutputIdx
        // 17: attnMaskReformatExtIdx (when optionalMask bit 3 is set)
        // 18..18+2N-1: kvInputExtIndices
        // 18+2N..18+4N-1: kvOutputIndices
        // after kv indices: additional stop token IDs
        List<Long> iArgs = new ArrayList<>();
        iArgs.add((long) maxNewTokens);          // 0
        iArgs.add((long) eosTokenId);            // 1
        iArgs.add((long) numKvPairs);            // 2
        iArgs.add((long) prefillSeqLen);         // 3
        iArgs.add((long) optionalMask);          // 4
        iArgs.add(planLow);                      // 5
        iArgs.add(planHigh);                     // 6
        iArgs.add(ctxLow);                       // 7
        iArgs.add(ctxHigh);                      // 8
        iArgs.add((long) numPlanExternalInputs); // 9
        iArgs.add((long) numPlanOutputs);        // 10
        iArgs.add((long) embeddingsExtIdx);      // 11
        iArgs.add((long) maskExtIdx);            // 12
        iArgs.add((long) causalMaskExtIdx);      // 13
        iArgs.add((long) posIdsExtIdx);          // 14
        iArgs.add((long) inputIdsExtIdx);        // 15
        iArgs.add((long) logitsOutputIdx);       // 16
        if ((optionalMask & 8) != 0) {
            iArgs.add((long) attnMaskReformatExtIdx); // 17 when present
        }
        // In-place KV: positionOffsetExtIdx (-1 for ONNX, unused) + cachePositionExtIdx
        if ((optionalMask & 16) != 0) {
            iArgs.add(-1L);  // positionOffsetExtIdx — not used by ONNX models
            iArgs.add((long) cachePositionExtIdx);
        }

        // KV input ext indices
        if (kvInputExtIndices != null) {
            for (int idx : kvInputExtIndices) {
                iArgs.add((long) idx);
            }
        }
        // KV output indices — only for non-in-graph KV mode.
        // When bit 4 is set (planOwnsKvScatter), attention writes KV in-place;
        // the decode loop skips external KV scatter and doesn't need output indices.
        // Matching the GGUF constructor which sends 0 kvOutputIndices.
        if ((optionalMask & 16) == 0 && kvOutputIndices != null) {
            for (int idx : kvOutputIndices) {
                iArgs.add((long) idx);
            }
        }
        // Additional stop IDs
        if (additionalStopIds != null) {
            for (int stopId : additionalStopIds) {
                iArgs.add((long) stopId);
            }
        }

        addIArgument(iArgs.stream().mapToLong(Long::longValue).toArray());

        // Float args: legacy scalar sampler config + ADR 0106 policy envelope.
        addSamplingPolicyArguments(temperature, topP, topK, repetitionPenalty);
    }

    /**
     * Append versioned multi-token stop sequences without changing the legacy scalar-stop layout.
     * Existing callers that do not use this method produce byte-for-byte identical iArgs.
     */
    public AutoregressiveDecode withStopSequences(List<int[]> stopSequences) {
        return withStopSequences(stopSequences, new int[0]);
    }

    /** Append stop sequences plus the preceding generated suffix for cross-call matching. */
    public AutoregressiveDecode withStopSequences(List<int[]> stopSequences, int[] precedingTokens) {
        boolean hasSequences = stopSequences != null && !stopSequences.isEmpty();
        boolean hasRepetitionHistory = nativeRepetitionLoopMaxPeriod > 0
                && nativeRepetitionLoopMaxRepeats > 0
                && precedingTokens != null && precedingTokens.length > 0;
        if (!hasSequences && !hasRepetitionHistory) return this;
        if (stopSequencesConfigured) {
            throw new IllegalStateException("Stop sequences were already configured for this op");
        }
        if (pleTrailerAttached || mtpQsaTrailerAttached) {
            throw new IllegalStateException("withStopSequences must precede withPleNgramHasher and withMtpQsaKeyCache");
        }
        if (iArguments.size() <= 4) {
            throw new IllegalStateException("autoregressive_decode iArgs are not initialized");
        }
        List<int[]> valid = new ArrayList<>();
        for (int[] sequence : hasSequences ? stopSequences : Collections.<int[]>emptyList()) {
            if (sequence == null || sequence.length == 0) {
                throw new IllegalArgumentException("Stop sequences must contain at least one token");
            }
            int[] copy = sequence.clone();
            for (int token : copy) {
                if (token < 0) throw new IllegalArgumentException("Stop token IDs must be non-negative");
            }
            valid.add(copy);
        }
        int maxSequenceLength = valid.stream().mapToInt(sequence -> sequence.length).max().orElse(1);
        int repetitionHistoryLength = nativeRepetitionLoopMaxPeriod > 0
                ? nativeRepetitionLoopMaxPeriod * nativeRepetitionLoopMaxRepeats - 1 : 0;
        int[] history = precedingTokens == null ? new int[0] : precedingTokens;
        int historyLength = Math.min(history.length,
                Math.max(Math.max(0, maxSequenceLength - 1), repetitionHistoryLength));
        for (int i = history.length - historyLength; i < history.length; i++) {
            if (history[i] < 0) {
                throw new IllegalArgumentException("Stop history token IDs must be non-negative");
            }
        }
        long mask = iArguments.get(4) | STOP_SEQUENCE_MASK;
        iArguments.set(4, mask);
        this.optionalInputMask = (int) mask;
        int trailerStart = iArguments.size();
        iArguments.add(STOP_SEQUENCE_TRAILER_MAGIC);
        iArguments.add(STOP_SEQUENCE_TRAILER_VERSION);
        iArguments.add(hasPlanLayout ? 1L : 0L);
        iArguments.add((long) valid.size());
        for (int[] sequence : valid) {
            iArguments.add((long) sequence.length);
            for (int token : sequence) iArguments.add((long) token);
        }
        iArguments.add((long) historyLength);
        for (int i = history.length - historyLength; i < history.length; i++) {
            iArguments.add((long) history[i]);
        }
        // Final length word makes the trailer deterministically addressable from the end.
        iArguments.add((long) (iArguments.size() - trailerStart + 1));
        stopSequencesConfigured = true;
        return this;
    }

    /**
     * Constructor for in-graph KV cache mode (GGUF pattern).
     *
     * <p>The attention op writes K/V in-place at cachePosition. No present outputs,
     * no external KV scatter. positionOffsetExtIdx and cachePositionExtIdx point to
     * scalar ext inputs updated per step by the C++ decode loop.</p>
     *
     * @param positionOffsetExtIdx ext input index for position_offset scalar (-1 if unused)
     * @param cachePositionExtIdx  ext input index for cache_position scalar (-1 if unused)
     */
    public AutoregressiveDecode(INDArray prefillEmbeddings,
                                 INDArray embeddingTable,
                                 INDArray inputIds,
                                 INDArray attentionMask,
                                 INDArray positionIds,
                                 INDArray[] staticKvBuffers,
                                 Pointer planHandle,
                                 Pointer contextHandle,
                                 int numPlanExternalInputs,
                                 int numPlanOutputs,
                                 int embeddingsExtIdx,
                                 int maskExtIdx,
                                 int causalMaskExtIdx,
                                 int posIdsExtIdx,
                                 int inputIdsExtIdx,
                                 int logitsOutputIdx,
                                 int attnMaskReformatExtIdx,
                                 int positionOffsetExtIdx,
                                 int cachePositionExtIdx,
                                 int[] kvInputExtIndices,
                                 int[] kvOutputIndices,
                                 int[] gdnStateExtIndices,
                                 int[] gdnStateOutputIndices,
                                 int[] convStateExtIndices,
                                 int[] convStateOutputIndices,
                                 int maxNewTokens,
                                 int eosTokenId,
                                 int numKvPairs,
                                 int prefillSeqLen,
                                 double temperature,
                                 int topK,
                                 double topP,
                                 double repetitionPenalty,
                                 Set<Integer> additionalStopIds) {
        // Build input array
        int optionalMask = 0;
        List<INDArray> inputList = new ArrayList<>();
        inputList.add(prefillEmbeddings);
        inputList.add(embeddingTable);
        inputList.add(inputIds);
        if (attentionMask != null) {
            inputList.add(attentionMask);
            optionalMask |= 1;
        }
        if (positionIds != null) {
            inputList.add(positionIds);
            optionalMask |= 2;
        }
        if (staticKvBuffers != null) {
            optionalMask |= 4;
            for (INDArray kv : staticKvBuffers) {
                if (kv != null) inputList.add(kv);
            }
        }
        if (attnMaskReformatExtIdx >= 0) {
            optionalMask |= 8;
        }
        // Bit 4: in-graph KV cache mode (GGUF pattern)
        optionalMask |= 16;
        // Bit 5: GDN/conv recurrent state feedback
        boolean hasRecurrentState = (gdnStateExtIndices != null && gdnStateExtIndices.length > 0)
                || (convStateExtIndices != null && convStateExtIndices.length > 0);
        if (hasRecurrentState) {
            optionalMask |= 32;
        }
        this.hasPlanLayout = true;
        this.optionalInputMask = optionalMask;

        addInputArgument(inputList.toArray(new INDArray[0]));

        this.maxNewTokens = maxNewTokens;
        this.eosTokenId = eosTokenId;
        this.numKvPairs = numKvPairs;
        this.prefillSeqLen = prefillSeqLen;
        this.temperature = temperature;
        this.topK = topK;
        this.topP = topP;
        this.repetitionPenalty = repetitionPenalty;

        long planAddr = planHandle != null ? planHandle.address() : 0L;
        long planLow = planAddr & 0xFFFFFFFFL;
        long planHigh = (planAddr >>> 32) & 0xFFFFFFFFL;

        long ctxAddr = contextHandle != null ? contextHandle.address() : 0L;
        long ctxLow = ctxAddr & 0xFFFFFFFFL;
        long ctxHigh = (ctxAddr >>> 32) & 0xFFFFFFFFL;

        List<Long> iArgs = new ArrayList<>();
        iArgs.add((long) maxNewTokens);          // 0
        iArgs.add((long) eosTokenId);            // 1
        iArgs.add((long) numKvPairs);            // 2
        iArgs.add((long) prefillSeqLen);         // 3
        iArgs.add((long) optionalMask);          // 4
        iArgs.add(planLow);                      // 5
        iArgs.add(planHigh);                     // 6
        iArgs.add(ctxLow);                       // 7
        iArgs.add(ctxHigh);                      // 8
        iArgs.add((long) numPlanExternalInputs); // 9
        iArgs.add((long) numPlanOutputs);        // 10
        iArgs.add((long) embeddingsExtIdx);      // 11
        iArgs.add((long) maskExtIdx);            // 12
        iArgs.add((long) causalMaskExtIdx);      // 13
        iArgs.add((long) posIdsExtIdx);          // 14
        iArgs.add((long) inputIdsExtIdx);        // 15
        iArgs.add((long) logitsOutputIdx);       // 16
        if ((optionalMask & 8) != 0) {
            iArgs.add((long) attnMaskReformatExtIdx); // 17 when present
        }
        // In-graph KV cache: positionOffsetExtIdx + cachePositionExtIdx
        iArgs.add((long) positionOffsetExtIdx);
        iArgs.add((long) cachePositionExtIdx);

        // KV input ext indices
        if (kvInputExtIndices != null) {
            for (int idx : kvInputExtIndices) {
                iArgs.add((long) idx);
            }
        }
        // KV output indices (empty for in-graph KV — no present outputs)
        if (kvOutputIndices != null) {
            for (int idx : kvOutputIndices) {
                iArgs.add((long) idx);
            }
        }
        // GDN/conv recurrent state indices (bit 5)
        if (hasRecurrentState) {
            int numGdn = gdnStateExtIndices != null ? gdnStateExtIndices.length : 0;
            int numConv = convStateExtIndices != null ? convStateExtIndices.length : 0;
            iArgs.add((long) numGdn);
            iArgs.add((long) numConv);
            if (gdnStateExtIndices != null) {
                for (int idx : gdnStateExtIndices) iArgs.add((long) idx);
            }
            if (gdnStateOutputIndices != null) {
                for (int idx : gdnStateOutputIndices) iArgs.add((long) idx);
            }
            if (convStateExtIndices != null) {
                for (int idx : convStateExtIndices) iArgs.add((long) idx);
            }
            if (convStateOutputIndices != null) {
                for (int idx : convStateOutputIndices) iArgs.add((long) idx);
            }
        }
        // Additional stop IDs
        if (additionalStopIds != null) {
            for (int stopId : additionalStopIds) {
                iArgs.add((long) stopId);
            }
        }

        addIArgument(iArgs.stream().mapToLong(Long::longValue).toArray());
        addSamplingPolicyArguments(temperature, topP, topK, repetitionPenalty);
    }

    /**
     * Simplified constructor without plan handle (legacy/testing).
     */
    public AutoregressiveDecode(INDArray prefillEmbeddings,
                                 INDArray embeddingTable,
                                 INDArray inputIds,
                                 INDArray attentionMask,
                                 INDArray positionIds,
                                 INDArray[] staticKvBuffers,
                                 int maxNewTokens,
                                 int eosTokenId,
                                 int numKvPairs,
                                 int prefillSeqLen,
                                 double temperature,
                                 int topK,
                                 double topP,
                                 Set<Integer> additionalStopIds) {
        // Build input array
        int optionalMask = 0;
        List<INDArray> inputList = new ArrayList<>();
        inputList.add(prefillEmbeddings);
        inputList.add(embeddingTable);
        inputList.add(inputIds);
        if (attentionMask != null) {
            inputList.add(attentionMask);
            optionalMask |= 1;
        }
        if (positionIds != null) {
            inputList.add(positionIds);
            optionalMask |= 2;
        }
        if (staticKvBuffers != null) {
            optionalMask |= 4;
            for (INDArray kv : staticKvBuffers) {
                if (kv != null) inputList.add(kv);
            }
        }
        this.optionalInputMask = optionalMask;

        addInputArgument(inputList.toArray(new INDArray[0]));

        this.maxNewTokens = maxNewTokens;
        this.eosTokenId = eosTokenId;
        this.numKvPairs = numKvPairs;
        this.prefillSeqLen = prefillSeqLen;
        this.temperature = temperature;
        this.topK = topK;
        this.topP = topP;

        // iArgs: only the first 5 (no plan config)
        addIArgument((long) maxNewTokens, (long) eosTokenId, (long) numKvPairs,
                     (long) prefillSeqLen, (long) optionalMask);
        if (additionalStopIds != null) {
            for (int stopId : additionalStopIds) {
                addIArgument((long) stopId);
            }
        }

        // Float args: legacy scalar sampler config + ADR 0106 policy envelope.
        addSamplingPolicyArguments(temperature, topP, topK, 1.0);
    }

    /**
     * In-place recurrent state commit flag (optionalMask bit 11 / 2048): the INT32 scalar
     * the target graph's gated-delta-rule layers read at run time. It must be the SAME
     * array fed to the target plan as its commit-flag placeholder (the native loop finds it
     * among the plan's external inputs by buffer); the loop sets it only around steps that
     * replay each op once, so those commit the GDN states without a copy. It becomes the
     * LAST input, so call this after every other input-appending builder.
     */
    public AutoregressiveDecode withRecurrentCommitFlag(INDArray commitFlag) {
        if (commitFlag == null) return this;
        if (commitFlag.rank() != 0 || commitFlag.dataType() != DataType.INT) {
            throw new IllegalArgumentException("withRecurrentCommitFlag requires an INT32 scalar, got "
                    + commitFlag.dataType() + " rank " + commitFlag.rank());
        }
        inputArguments.add(commitFlag);
        long prevMask = iArguments.get(4);
        iArguments.set(4, prevMask | 2048L);
        this.optionalInputMask = (int) (prevMask | 2048L);
        return this;
    }

    /**
     * Native {@code KVQuantFormat} of the INT8-stored KV caches the decode loop's target graph reads and writes
     * (optionalMask bits 12-13, which are a value field rather than input flags). The loop never decodes the cache
     * bytes itself; this is what lets its DSP_DIAG KV row dumps decode them correctly, because INT8, FP8 and packed
     * INT4 rows are all INT8-typed and only the format says which one a row holds.
     *
     * <p>The argument is the NATIVE numbering ({@link KVCacheQuantize#FORMAT_INT8} = 0, {@link
     * KVCacheQuantize#FORMAT_FP8_E4M3} = 1, {@link KVCacheQuantize#FORMAT_FP8_E5M2} = 2, {@link
     * KVCacheQuantize#FORMAT_INT4} = 3), the one {@code dot_product_attention_v2} takes as its {@code kvQuantFormat}
     * argument - not the CONFIGURED 1..4 numbering of {@code InGraphKvState}. INT8, the default, leaves the mask
     * untouched. It does not append an input, so unlike {@link #withRecurrentCommitFlag} it may be called in any order.
     */
    public AutoregressiveDecode withKvQuantFormat(int nativeFormat) {
        if (nativeFormat < KVCacheQuantize.FORMAT_INT8 || nativeFormat > KVCacheQuantize.FORMAT_INT4) {
            throw new IllegalArgumentException("withKvQuantFormat requires a native KV quant format in "
                    + KVCacheQuantize.FORMAT_INT8 + ".." + KVCacheQuantize.FORMAT_INT4 + ", got " + nativeFormat);
        }
        long prevMask = iArguments.get(4);
        long newMask = (prevMask & ~KV_QUANT_FORMAT_MASK) | ((long) nativeFormat << KV_QUANT_FORMAT_MASK_SHIFT);
        iArguments.set(4, newMask);
        this.optionalInputMask = (int) newMask;
        this.kvQuantFormat = nativeFormat;
        return this;
    }

    /**
     * Mark this native decode call as a non-final speculative streaming chunk (optionalMask bit 15 / 32768).
     * When enabled with {@code speculativeK > 0} and {@code maxNewTokens > speculativeK}, the native loop
     * exits cleanly once {@code tokensGenerated >= maxNewTokens - speculativeK}, avoiding tail-clamped
     * speculative steps while never exceeding {@code maxNewTokens}.
     */
    public AutoregressiveDecode withSoftChunkStop(boolean enabled) {
        long prevMask = iArguments.get(4);
        long newMask = enabled ? (prevMask | SOFT_CHUNK_STOP_MASK) : (prevMask & ~SOFT_CHUNK_STOP_MASK);
        iArguments.set(4, newMask);
        this.optionalInputMask = (int) newMask;
        return this;
    }

    /**
     * Attach native Per-Layer Embedding (PLE / Engram) n-gram hashing metadata (optionalMask bit 16 / 65536).
     * Appends an exact 64-bit {@code PLEN} trailer to {@code iArguments} (must be called AFTER
     * {@link #withStopSequences} when both are used) so the native decode loop updates
     * {@code extInputs[pleNgramExtIdx]} in lockstep with {@code input_ids}.
     */
    public AutoregressiveDecode withPleNgramHasher(int pleNgramExtIdx, int ngramSize, int headsPerNgram,
                                                   long eosTokenId, long[] multipliers,
                                                   long[] headVocabSizes, long[] headOffsets,
                                                   long[] initialHistory) {
        if (pleTrailerAttached) {
            throw new IllegalStateException("PLE n-gram hasher already attached to this AutoregressiveDecode op");
        }
        if (mtpQsaTrailerAttached) {
            throw new IllegalStateException("withPleNgramHasher must precede withMtpQsaKeyCache");
        }
        if (pleNgramExtIdx < 0 || ngramSize < 2 || headsPerNgram < 1) {
            throw new IllegalArgumentException("Invalid PLE config: extIdx=" + pleNgramExtIdx
                    + ", ngramSize=" + ngramSize + ", headsPerNgram=" + headsPerNgram);
        }
        int nPrev = ngramSize - 1;
        int totalHeads = nPrev * headsPerNgram;
        if (multipliers == null || multipliers.length != ngramSize
                || headVocabSizes == null || headVocabSizes.length != totalHeads
                || headOffsets == null || headOffsets.length != totalHeads) {
            throw new IllegalArgumentException("PLE table lengths do not match ngramSize=" + ngramSize
                    + ", totalHeads=" + totalHeads);
        }
        long trailerLen = 5L + ngramSize + 2L * totalHeads + nPrev + 1L;
        iArguments.add(PLE_NGRAM_TRAILER_MAGIC);
        iArguments.add((long) pleNgramExtIdx);
        iArguments.add((long) ngramSize);
        iArguments.add((long) headsPerNgram);
        iArguments.add(eosTokenId);
        for (long m : multipliers) iArguments.add(m);
        for (long v : headVocabSizes) iArguments.add(v);
        for (long o : headOffsets) iArguments.add(o);
        for (int i = 0; i < nPrev; i++) {
            long h = (initialHistory != null && i < initialHistory.length) ? initialHistory[i] : -1L;
            iArguments.add(h);
        }
        iArguments.add(trailerLen);
        long prevMask = iArguments.get(4);
        long newMask = prevMask | PLE_NGRAM_TRAILER_MASK;
        iArguments.set(4, newMask);
        this.optionalInputMask = (int) newMask;
        this.pleTrailerAttached = true;
        return this;
    }

    /**
     * Attach optional QSA indexer key-cache metadata for bundled MTP predictors carrying
     * {@code mtp_past_qsa_k_cache} (e.g. Qwen4-35B-A3B blk.40). Must be called AFTER
     * {@link #withStopSequences} and {@link #withPleNgramHasher} when present.
     */
    public AutoregressiveDecode withMtpQsaKeyCache(int mtpQsaKeyCacheExtIdx,
                                                   int mtpQsaKRawOutputIdx,
                                                   int mtpRepairQsaKRawOutputIdx,
                                                   int mtpRepairBatchQsaKRawOutputIdx) {
        if (mtpQsaTrailerAttached) {
            throw new IllegalStateException("MTP QSA key cache already attached to this AutoregressiveDecode op");
        }
        if (mtpQsaKeyCacheExtIdx < 0 || mtpQsaKRawOutputIdx < 0) {
            throw new IllegalArgumentException("Invalid MTP QSA indices: extIdx=" + mtpQsaKeyCacheExtIdx
                    + ", kRawOutIdx=" + mtpQsaKRawOutputIdx);
        }
        iArguments.add(MTP_QSA_TRAILER_MAGIC);
        iArguments.add((long) mtpQsaKeyCacheExtIdx);
        iArguments.add((long) mtpQsaKRawOutputIdx);
        iArguments.add((long) mtpRepairQsaKRawOutputIdx);
        iArguments.add((long) mtpRepairBatchQsaKRawOutputIdx);
        iArguments.add(6L);
        long prevMask = iArguments.get(4);
        long newMask = prevMask | MTP_QSA_TRAILER_MASK;
        iArguments.set(4, newMask);
        this.optionalInputMask = (int) newMask;
        this.mtpQsaTrailerAttached = true;
        return this;
    }

    /**
     * Override the decode-policy envelope carried in {@code tArgs[4..13]} while preserving the scalar
     * sampler args and extended sampler policy. This is the Java-side handoff point for ADR 0106 once
     * GenerationPipeline starts constructing B/W substrate calls.
     */
    public AutoregressiveDecode withDecodePolicy(int decodeStrategy, int batchMax, int windowMax,
                                                 int activeBatch, int activeWindow, int hiddenOutputIdx,
                                                 int numBeams, double lengthPenalty,
                                                 double penaltyAlpha, int contrastiveTopK) {
        tArguments.clear();
        addSamplingPolicyArguments(temperature, topP, topK, repetitionPenalty,
                decodeStrategy, batchMax, windowMax, activeBatch, activeWindow,
                hiddenOutputIdx, numBeams, lengthPenalty, penaltyAlpha, contrastiveTopK,
                minP, frequencyPenalty, presencePenalty, minNewTokens, generatedTokenOffset, seed,
                typicalP, xtcProbability, xtcThreshold);
        return this;
    }

    /**
     * Override scalar sampler policy metadata carried in {@code tArgs[14..20]} while preserving iArgs
     * and the ADR 0106 decode policy envelope.
     */
    public AutoregressiveDecode withSamplingPolicy(double minP, double frequencyPenalty,
                                                   double presencePenalty, int minNewTokens,
                                                   int generatedTokenOffset, long seed) {
        tArguments.clear();
        addSamplingPolicyArguments(temperature, topP, topK, repetitionPenalty,
                decodeStrategy, batchMax, windowMax, activeBatch, activeWindow,
                hiddenOutputIdx, numBeams, lengthPenalty, penaltyAlpha, contrastiveTopK,
                minP, frequencyPenalty, presencePenalty, minNewTokens, generatedTokenOffset, seed,
                typicalP, xtcProbability, xtcThreshold);
        return this;
    }

    /**
     * Override typical-p and XTC parameters while preserving all other policy arguments.
     */
    public AutoregressiveDecode withTypicalPAndXtc(double typicalP, double xtcProbability,
                                                   double xtcThreshold) {
        tArguments.clear();
        addSamplingPolicyArguments(temperature, topP, topK, repetitionPenalty,
                decodeStrategy, batchMax, windowMax, activeBatch, activeWindow,
                hiddenOutputIdx, numBeams, lengthPenalty, penaltyAlpha, contrastiveTopK,
                minP, frequencyPenalty, presencePenalty, minNewTokens, generatedTokenOffset, seed,
                typicalP, xtcProbability, xtcThreshold);
        return this;
    }

    /**
     * Wire ADR 0106 Phase 2 n-gram speculative decoding parameters into tArgs[24/25].
     *
     * <p>Must be called AFTER all other tArg-building methods (withDecodePolicy,
     * withSamplingPolicy, withTypicalPAndXtc) since it appends at fixed offsets 24 and 25.
     * speculativeK=0 disables speculation and leaves the W=1 path completely unchanged.</p>
     *
     * <p>The C++ decode loop reads these optional args with a size() guard so older
     * callers that do not call this method see speculativeK=0 (off) automatically.</p>
     *
     * @param k              max draft tokens per step (0 to disable)
     * @param speculatorType 0=none, 1=NGRAM (bigram proposer, host-side)
     * @return this op (for chaining)
     */
    public AutoregressiveDecode withSpeculativeDecoding(int k, int speculatorType) {
        this.speculativeK = k;
        this.speculatorType = speculatorType;
        // Ensure tArguments has exactly 24 entries before appending [24] and [25].
        // The standard sampling path writes 24 args (indices 0..23); we extend to 26.
        while (tArguments.size() < 24) {
            tArguments.add(0.0);
        }
        if (tArguments.size() == 24) {
            tArguments.add((double) k);
            tArguments.add((double) speculatorType);
        } else if (tArguments.size() == 25) {
            tArguments.set(24, (double) k);
            tArguments.add((double) speculatorType);
        } else {
            // tArguments.size() >= 26: overwrite in-place
            tArguments.set(24, (double) k);
            tArguments.set(25, (double) speculatorType);
        }
        return this;
    }

    /**
     * Identify the target plan's {@code actual_sequence_length} scalar so the native
     * speculative loop can set it to the live verification width before each replay.
     * This argument is appended after the Phase 2 parameters and is ignored by callers
     * whose target graph has no recurrent sequence-length control.
     */
    public AutoregressiveDecode withActualSequenceLengthExtIdx(int extIdx) {
        this.actualSequenceLengthExtIdx = extIdx;
        while (tArguments.size() < 26) {
            tArguments.add(0.0);
        }
        if (tArguments.size() == 26) {
            tArguments.add((double) extIdx);
        } else {
            tArguments.set(26, (double) extIdx);
        }
        return this;
    }

    /**
     * Enable explicit native periodic-tail termination. Disabled by default, so callers that
     * do not opt in retain byte-for-byte ordinary generation behavior.
     */
    public AutoregressiveDecode withNativeRepetitionLoopTermination(int maxPeriod, int maxRepeats) {
        if (maxPeriod < 0 || maxPeriod > 1024 || maxRepeats < 0 || maxRepeats > 1024) {
            throw new IllegalArgumentException("Native repetition limits must be in [0, 1024]");
        }
        if ((maxPeriod == 0) != (maxRepeats == 0) || (maxRepeats > 0 && maxRepeats < 2)) {
            throw new IllegalArgumentException(
                    "Native repetition termination requires maxPeriod >= 1 and maxRepeats >= 2, or 0/0");
        }
        this.nativeRepetitionLoopMaxPeriod = maxPeriod;
        this.nativeRepetitionLoopMaxRepeats = maxRepeats;
        appendNativeRepetitionArgumentsIfEnabled();
        return this;
    }

    /**
     * Attach the isolated Qwen3.5 MTP predictor plan to this target decode invocation.
     *
     * <p>The seven arrays are appended after the target KV inputs. MTP plan metadata is
     * encoded in tArgs[27..42], preserving every existing iArg and stop-token offset. All
     * pointer halves are unsigned 32-bit values and are therefore exactly representable as
     * doubles.</p>
     */
    public AutoregressiveDecode withMtpPlan(
            INDArray mtpInputIds,
            INDArray mtpTargetHiddenStates,
            INDArray mtpCausalMask,
            INDArray mtpPositionOffset,
            INDArray mtpCachePosition,
            INDArray[] mtpKvBuffers,
            Pointer mtpPlanHandle,
            Pointer mtpContextHandle,
            int mtpNumPlanExternalInputs,
            int mtpNumPlanOutputs,
            int mtpInputIdsExtIdx,
            int mtpTargetHiddenExtIdx,
            int mtpCausalMaskExtIdx,
            int mtpPositionOffsetExtIdx,
            int mtpCachePositionExtIdx,
            int[] mtpKvInputExtIndices,
            int mtpLogitsOutputIdx,
            int mtpHiddenOutputIdx,
            int targetHiddenOutputIdx) {


        if (mtpInputIds == null || mtpTargetHiddenStates == null || mtpCausalMask == null
                || mtpPositionOffset == null || mtpCachePosition == null) {
            throw new IllegalArgumentException("withMtpPlan requires all five mutable MTP inputs");
        }
        if (mtpKvBuffers == null || mtpKvBuffers.length != 2
                || mtpKvBuffers[0] == null || mtpKvBuffers[1] == null) {
            throw new IllegalArgumentException("withMtpPlan requires exactly one MTP key/value cache pair");
        }
        if (mtpKvInputExtIndices == null || mtpKvInputExtIndices.length != 2) {
            throw new IllegalArgumentException("withMtpPlan requires exactly two MTP KV external-input indices");
        }
        if (mtpPlanHandle == null || mtpPlanHandle.isNull()
                || mtpContextHandle == null || mtpContextHandle.isNull()) {
            throw new IllegalArgumentException("withMtpPlan requires non-null native plan and context handles");
        }
        if (targetHiddenOutputIdx < 0 || mtpLogitsOutputIdx < 0 || mtpHiddenOutputIdx < 0) {
            throw new IllegalArgumentException("withMtpPlan requires resolved target/MTP output indices");
        }

        inputArguments.add(mtpInputIds);
        inputArguments.add(mtpTargetHiddenStates);
        inputArguments.add(mtpCausalMask);
        inputArguments.add(mtpPositionOffset);
        inputArguments.add(mtpCachePosition);
        inputArguments.add(mtpKvBuffers[0]);
        inputArguments.add(mtpKvBuffers[1]);

        long prevMask = iArguments.get(4);
        iArguments.set(4, prevMask | 256L);
        this.optionalInputMask = (int) (prevMask | 256L);
        this.speculatorType = SPECULATOR_TYPE_MTP;

        while (tArguments.size() < 27) {
            tArguments.add(0.0);
        }
        tArguments.set(25, (double) SPECULATOR_TYPE_MTP);

        long planAddr = mtpPlanHandle.address();
        long contextAddr = mtpContextHandle.address();
        double[] metadata = {
                (double) (planAddr & 0xFFFFFFFFL),
                (double) ((planAddr >>> 32) & 0xFFFFFFFFL),
                (double) (contextAddr & 0xFFFFFFFFL),
                (double) ((contextAddr >>> 32) & 0xFFFFFFFFL),
                (double) mtpNumPlanExternalInputs,
                (double) mtpNumPlanOutputs,
                (double) mtpInputIdsExtIdx,
                (double) mtpTargetHiddenExtIdx,
                (double) mtpCausalMaskExtIdx,
                (double) mtpPositionOffsetExtIdx,
                (double) mtpCachePositionExtIdx,
                (double) mtpKvInputExtIndices[0],
                (double) mtpKvInputExtIndices[1],
                (double) mtpLogitsOutputIdx,
                (double) mtpHiddenOutputIdx,
                (double) targetHiddenOutputIdx
        };
        for (int i = 0; i < metadata.length; i++) {
            int index = 27 + i;
            if (tArguments.size() == index) tArguments.add(metadata[i]);
            else tArguments.set(index, metadata[i]);
        }
        return this;
    }

    /** Marker ("DRFT") of the draft-model trailer at tArgs[45]. */
    private static final long DRAFT_TRAILER_MARKER = 0x44524654L;
    /** optionalMask bit 14: the draft-model drafter (speculatorType 3) is attached. */
    private static final long DRAFT_PLAN_MASK = 16384L;

    /**
     * Attach a draft-model drafter (speculatorType 3): a second full decoder that runs as its own DSP plan with its
     * own KV caches and proposes the K draft tokens every speculative window is verified against, like the bundled
     * MTP predictor does for the Qwen3.5 head. Unlike the predictor its arrays are NOT op inputs: every array the
     * draft plan reads (token id, positions, masks, KV caches) is registered in the draft's own ext-input context,
     * which the native loop reads, and the loop rewrites the per-step inputs on the decode stream before each
     * forward. The caller keeps the draft plan, context and arrays alive until the op has executed, and prefills the
     * draft KV caches over the same prompt the target was prefilled with (rows [0, prefillSeqLen) must be valid).
     *
     * <p>Wire layout: tArgs[27,28] plan handle low/high 32 bits, [29,30] context handle low/high 32 bits, [31]
     * numPlanExternalInputs, [32] numPlanOutputs, [33] token-id ext index, [34] position-id (-1 = none), [35]
     * causal-mask (-1), [36] position-offset (-1), [37] cache-position (-1), [38] attention-mask (-1), [39]
     * attention-mask-reformat (-1), [40] logits output index, [41] number of KV-cache ext inputs, [42] reserved 0;
     * tArgs[43,44] stay the repetition-loop words; tArgs[45] is {@code 0x44524654} followed by the KV ext-input
     * indices (keys, then values). The accepted-prefix state-selection trailer, when used, follows it, so this must
     * be attached BEFORE {@link #withMtpPrefixSelect}. Mutually exclusive with {@link #withMtpPlan}.</p>
     *
     * <p>The draft decodes ONE token per forward (token-id input of one INT64 element, one-row masks, rank-4
     * {@code [batch, maxSeqLen, heads, dim]} KV caches written in-graph at cache_position) and must share the
     * target's vocabulary: the native loop verifies the logits' vocabulary against the target's and throws on a
     * mismatch.</p>
     */
    public AutoregressiveDecode withDraftPlan(
            Pointer draftPlanHandle, Pointer draftContextHandle,
            int draftNumPlanExternalInputs, int draftNumPlanOutputs,
            int draftInputIdsExtIdx, int draftPositionIdsExtIdx, int draftCausalMaskExtIdx,
            int draftPositionOffsetExtIdx, int draftCachePositionExtIdx,
            int draftAttentionMaskExtIdx, int draftAttnMaskReformatExtIdx,
            int draftLogitsOutputIdx, int[] draftKvInputExtIndices) {
        if (draftPlanHandle == null || draftPlanHandle.isNull()
                || draftContextHandle == null || draftContextHandle.isNull()) {
            throw new IllegalArgumentException("withDraftPlan requires non-null native plan and context handles");
        }
        if (draftNumPlanExternalInputs <= 0 || draftNumPlanOutputs <= 0) {
            throw new IllegalArgumentException("withDraftPlan requires positive plan input/output counts, got "
                    + draftNumPlanExternalInputs + "/" + draftNumPlanOutputs);
        }
        if (draftInputIdsExtIdx < 0 || draftInputIdsExtIdx >= draftNumPlanExternalInputs) {
            throw new IllegalArgumentException("withDraftPlan requires a resolved token-id external-input index, got "
                    + draftInputIdsExtIdx);
        }
        for (int optionalIndex : new int[]{draftPositionIdsExtIdx, draftCausalMaskExtIdx, draftPositionOffsetExtIdx,
                draftCachePositionExtIdx, draftAttentionMaskExtIdx, draftAttnMaskReformatExtIdx}) {
            if (optionalIndex < -1 || optionalIndex >= draftNumPlanExternalInputs) {
                throw new IllegalArgumentException("withDraftPlan external-input index " + optionalIndex
                        + " is outside [-1," + draftNumPlanExternalInputs + ")");
            }
        }
        if (draftLogitsOutputIdx < 0 || draftLogitsOutputIdx >= draftNumPlanOutputs) {
            throw new IllegalArgumentException("withDraftPlan requires a resolved logits output index in [0,"
                    + draftNumPlanOutputs + "), got " + draftLogitsOutputIdx);
        }
        if (draftKvInputExtIndices == null || draftKvInputExtIndices.length == 0
                || draftKvInputExtIndices.length % 2 != 0 || draftKvInputExtIndices.length > DRAFT_MAX_KV_INPUTS) {
            throw new IllegalArgumentException("withDraftPlan requires an even, non-empty KV external-input list of at "
                    + "most " + DRAFT_MAX_KV_INPUTS + " (keys, then values)");
        }
        for (int kvIndex : draftKvInputExtIndices) {
            if (kvIndex < 0 || kvIndex >= draftNumPlanExternalInputs) {
                throw new IllegalArgumentException("withDraftPlan KV external-input index " + kvIndex
                        + " is outside [0," + draftNumPlanExternalInputs + ")");
            }
        }
        if (prefixTrailerAttached) {
            throw new IllegalArgumentException("the draft-model attachment must precede the prefix trailer");
        }
        long prevMask = iArguments.get(4);
        if ((prevMask & 256L) != 0 || (prevMask & DRAFT_PLAN_MASK) != 0) {
            throw new IllegalArgumentException(
                    "a draft model is mutually exclusive with the bundled MTP predictor and can be attached once");
        }
        if (tArguments.size() > 45) {
            throw new IllegalArgumentException("withDraftPlan must be the first trailer attached (tArgs already hold "
                    + tArguments.size() + " words)");
        }
        iArguments.set(4, prevMask | DRAFT_PLAN_MASK);
        this.optionalInputMask = (int) (prevMask | DRAFT_PLAN_MASK);
        this.speculatorType = SPECULATOR_TYPE_DRAFT;

        while (tArguments.size() < 26) {
            tArguments.add(0.0);
        }
        if (tArguments.size() == 26) {
            // tArgs[26] is the actual-sequence-length ext index: -1 = the target graph has no recurrent-length
            // control. Padding it with 0 would make the native loop write the live window width into ext input 0.
            tArguments.add(-1.0);
        }
        tArguments.set(25, (double) SPECULATOR_TYPE_DRAFT);

        long planAddr = draftPlanHandle.address();
        long contextAddr = draftContextHandle.address();
        double[] metadata = {
                (double) (planAddr & 0xFFFFFFFFL),
                (double) ((planAddr >>> 32) & 0xFFFFFFFFL),
                (double) (contextAddr & 0xFFFFFFFFL),
                (double) ((contextAddr >>> 32) & 0xFFFFFFFFL),
                (double) draftNumPlanExternalInputs,
                (double) draftNumPlanOutputs,
                (double) draftInputIdsExtIdx,
                (double) draftPositionIdsExtIdx,
                (double) draftCausalMaskExtIdx,
                (double) draftPositionOffsetExtIdx,
                (double) draftCachePositionExtIdx,
                (double) draftAttentionMaskExtIdx,
                (double) draftAttnMaskReformatExtIdx,
                (double) draftLogitsOutputIdx,
                (double) draftKvInputExtIndices.length,
                0.0
        };
        for (int i = 0; i < metadata.length; i++) {
            int index = 27 + i;
            if (tArguments.size() == index) tArguments.add(metadata[i]);
            else tArguments.set(index, metadata[i]);
        }
        // tArgs[43,44] are the repetition-loop words (0 until withNativeRepetitionLoopTermination sets them).
        while (tArguments.size() < 45) {
            tArguments.add(0.0);
        }
        tArguments.add((double) DRAFT_TRAILER_MARKER);
        for (int kvIndex : draftKvInputExtIndices) {
            tArguments.add((double) kvIndex);
        }
        return this;
    }

    /**
     * Attach a DFlash2 block-diffusion drafter (speculatorType 4, optionalMask bit 18 / 262144).
     * Must be attached BEFORE {@link #withMtpPrefixSelect} and is mutually exclusive with
     * {@link #withMtpPlan} and {@link #withDraftPlan}.
     */
    public AutoregressiveDecode withDflash2Plan(
            Pointer draftPlanHandle, Pointer draftContextHandle,
            int draftNumPlanExternalInputs, int draftNumPlanOutputs,
            int draftInputIdsExtIdx, int draftAnchorIdExtIdx,
            int draftCausalMaskExtIdx, int draftPositionOffsetExtIdx, int draftCachePositionExtIdx,
            int draftIdsOutputIdx, int targetHiddenOutputIdx,
            int blockSize, long maskTokenId, int slidingWindow,
            Pointer kvPlanHandle, Pointer kvContextHandle,
            int kvNumPlanExternalInputs, int kvNumPlanOutputs,
            int kvCtxHiddenExtIdx, int kvPositionOffsetExtIdx,
            int[] draftKvInputExtIndices, int[] kvOutputIndices) {
        if (draftPlanHandle == null || draftPlanHandle.isNull()
                || draftContextHandle == null || draftContextHandle.isNull()
                || kvPlanHandle == null || kvPlanHandle.isNull()
                || kvContextHandle == null || kvContextHandle.isNull()) {
            throw new IllegalArgumentException("withDflash2Plan requires non-null draft and KV plan/context handles");
        }
        if (draftKvInputExtIndices == null || kvOutputIndices == null
                || draftKvInputExtIndices.length == 0
                || draftKvInputExtIndices.length != kvOutputIndices.length
                || (draftKvInputExtIndices.length % 2) != 0
                || (draftKvInputExtIndices.length / 2) > DFLASH2_MAX_LAYERS) {
            throw new IllegalArgumentException("withDflash2Plan requires matching non-empty even KV index arrays");
        }
        if (prefixTrailerAttached) {
            throw new IllegalArgumentException("withDflash2Plan must precede withMtpPrefixSelect");
        }
        long prevMask = iArguments.get(4);
        if ((prevMask & 256L) != 0 || (prevMask & DRAFT_PLAN_MASK) != 0 || (prevMask & DFLASH2_PLAN_MASK) != 0) {
            throw new IllegalArgumentException("DFlash2 is mutually exclusive with MTP and DraftModel drafters");
        }
        if (tArguments.size() > 45) {
            throw new IllegalArgumentException("withDflash2Plan must be the first trailer attached (tArgs=" + tArguments.size() + ")");
        }
        iArguments.set(4, prevMask | DFLASH2_PLAN_MASK);
        this.optionalInputMask = (int) (prevMask | DFLASH2_PLAN_MASK);
        this.speculatorType = SPECULATOR_TYPE_DFLASH2;

        while (tArguments.size() < 26) {
            tArguments.add(0.0);
        }
        if (tArguments.size() == 26) {
            tArguments.add(-1.0);
        }
        tArguments.set(25, (double) SPECULATOR_TYPE_DFLASH2);

        long dPlanAddr = draftPlanHandle.address();
        long dCtxAddr = draftContextHandle.address();
        double[] header = {
                (double) (dPlanAddr & 0xFFFFFFFFL),
                (double) ((dPlanAddr >>> 32) & 0xFFFFFFFFL),
                (double) (dCtxAddr & 0xFFFFFFFFL),
                (double) ((dCtxAddr >>> 32) & 0xFFFFFFFFL),
                (double) draftNumPlanExternalInputs,
                (double) draftNumPlanOutputs,
                (double) draftInputIdsExtIdx,
                (double) draftAnchorIdExtIdx,
                (double) draftCausalMaskExtIdx,
                (double) draftPositionOffsetExtIdx,
                (double) draftCachePositionExtIdx,
                (double) draftIdsOutputIdx,
                (double) targetHiddenOutputIdx,
                (double) blockSize,
                (double) maskTokenId,
                (double) slidingWindow
        };
        for (int i = 0; i < header.length; i++) {
            int idx = 27 + i;
            if (tArguments.size() == idx) tArguments.add(header[i]);
            else tArguments.set(idx, header[i]);
        }
        while (tArguments.size() < 45) {
            tArguments.add(0.0);
        }
        long kPlanAddr = kvPlanHandle.address();
        long kCtxAddr = kvContextHandle.address();
        int numLayers = draftKvInputExtIndices.length / 2;
        tArguments.add((double) DFLASH2_TRAILER_MARKER);
        tArguments.add((double) (kPlanAddr & 0xFFFFFFFFL));
        tArguments.add((double) ((kPlanAddr >>> 32) & 0xFFFFFFFFL));
        tArguments.add((double) (kCtxAddr & 0xFFFFFFFFL));
        tArguments.add((double) ((kCtxAddr >>> 32) & 0xFFFFFFFFL));
        tArguments.add((double) kvNumPlanExternalInputs);
        tArguments.add((double) kvNumPlanOutputs);
        tArguments.add((double) kvCtxHiddenExtIdx);
        tArguments.add((double) kvPositionOffsetExtIdx);
        tArguments.add((double) numLayers);
        for (int idx : draftKvInputExtIndices) {
            tArguments.add((double) idx);
        }
        for (int idx : kvOutputIndices) {
            tArguments.add((double) idx);
        }
        return this;
    }

    /**
     * Attach a DFlash2 drafter in MoHP token-1 fusion mode ({@link #SPECULATOR_TYPE_DFLASH2_MOHP})
     * onto an invocation that already carries {@link #withMtpPlan} (and optional MTP repair trailers).
     * Must be attached AFTER {@link #withMtpPlan} / repair trailers and BEFORE {@link #withMtpPrefixSelect}.
     */
    public AutoregressiveDecode withDflash2MohpPlan(
            Pointer draftPlanHandle, Pointer draftContextHandle,
            int draftNumPlanExternalInputs, int draftNumPlanOutputs,
            int draftInputIdsExtIdx, int draftAnchorIdExtIdx,
            int draftCausalMaskExtIdx, int draftPositionOffsetExtIdx, int draftCachePositionExtIdx,
            int draftMtpLogitsExtIdx,
            int draftIdsOutputIdx, int targetHiddenOutputIdx,
            int blockSize, long maskTokenId, int slidingWindow,
            Pointer kvPlanHandle, Pointer kvContextHandle,
            int kvNumPlanExternalInputs, int kvNumPlanOutputs,
            int kvCtxHiddenExtIdx, int kvPositionOffsetExtIdx,
            int[] draftKvInputExtIndices, int[] kvOutputIndices) {
        if (draftPlanHandle == null || draftPlanHandle.isNull()
                || draftContextHandle == null || draftContextHandle.isNull()
                || kvPlanHandle == null || kvPlanHandle.isNull()
                || kvContextHandle == null || kvContextHandle.isNull()) {
            throw new IllegalArgumentException("withDflash2MohpPlan requires non-null draft and KV plan/context handles");
        }
        if (draftKvInputExtIndices == null || kvOutputIndices == null
                || draftKvInputExtIndices.length == 0
                || draftKvInputExtIndices.length != kvOutputIndices.length
                || (draftKvInputExtIndices.length % 2) != 0
                || (draftKvInputExtIndices.length / 2) > DFLASH2_MAX_LAYERS) {
            throw new IllegalArgumentException("withDflash2MohpPlan requires matching non-empty even KV index arrays");
        }
        if (draftMtpLogitsExtIdx < 0 || draftMtpLogitsExtIdx >= draftNumPlanExternalInputs) {
            throw new IllegalArgumentException("withDflash2MohpPlan requires valid draftMtpLogitsExtIdx");
        }
        if (prefixTrailerAttached) {
            throw new IllegalArgumentException("withDflash2MohpPlan must precede withMtpPrefixSelect");
        }
        long prevMask = iArguments.get(4);
        if ((prevMask & 256L) == 0) {
            throw new IllegalStateException("withDflash2MohpPlan requires withMtpPlan to be attached first");
        }
        if ((prevMask & DRAFT_PLAN_MASK) != 0 || (prevMask & DFLASH2_PLAN_MASK) != 0) {
            throw new IllegalArgumentException("withDflash2MohpPlan cannot be combined with DraftModel or attached twice");
        }
        iArguments.set(4, prevMask | DFLASH2_PLAN_MASK);
        this.optionalInputMask = (int) (prevMask | DFLASH2_PLAN_MASK);
        this.speculatorType = SPECULATOR_TYPE_DFLASH2_MOHP;
        tArguments.set(25, (double) SPECULATOR_TYPE_DFLASH2_MOHP);

        while (tArguments.size() < 45) {
            tArguments.add(0.0);
        }

        long dPlanAddr = draftPlanHandle.address();
        long dCtxAddr = draftContextHandle.address();
        long kPlanAddr = kvPlanHandle.address();
        long kCtxAddr = kvContextHandle.address();
        int numLayers = draftKvInputExtIndices.length / 2;

        tArguments.add((double) DFLASH2_MOHP_TRAILER_MARKER);
        tArguments.add((double) (dPlanAddr & 0xFFFFFFFFL));
        tArguments.add((double) ((dPlanAddr >>> 32) & 0xFFFFFFFFL));
        tArguments.add((double) (dCtxAddr & 0xFFFFFFFFL));
        tArguments.add((double) ((dCtxAddr >>> 32) & 0xFFFFFFFFL));
        tArguments.add((double) draftNumPlanExternalInputs);
        tArguments.add((double) draftNumPlanOutputs);
        tArguments.add((double) draftInputIdsExtIdx);
        tArguments.add((double) draftAnchorIdExtIdx);
        tArguments.add((double) draftCausalMaskExtIdx);
        tArguments.add((double) draftPositionOffsetExtIdx);
        tArguments.add((double) draftCachePositionExtIdx);
        tArguments.add((double) draftIdsOutputIdx);
        tArguments.add((double) targetHiddenOutputIdx);
        tArguments.add((double) blockSize);
        tArguments.add((double) maskTokenId);
        tArguments.add((double) slidingWindow);
        tArguments.add((double) draftMtpLogitsExtIdx);
        tArguments.add((double) (kPlanAddr & 0xFFFFFFFFL));
        tArguments.add((double) ((kPlanAddr >>> 32) & 0xFFFFFFFFL));
        tArguments.add((double) (kCtxAddr & 0xFFFFFFFFL));
        tArguments.add((double) ((kCtxAddr >>> 32) & 0xFFFFFFFFL));
        tArguments.add((double) kvNumPlanExternalInputs);
        tArguments.add((double) kvNumPlanOutputs);
        tArguments.add((double) kvCtxHiddenExtIdx);
        tArguments.add((double) kvPositionOffsetExtIdx);
        tArguments.add((double) numLayers);
        for (int idx : draftKvInputExtIndices) {
            tArguments.add((double) idx);
        }
        for (int idx : kvOutputIndices) {
            tArguments.add((double) idx);
        }
        return this;
    }

    /**
     * Attach a leased width-one target execution. The caller owns the binding and its inputs,
     * and brackets execution AND readback with beginNativeUse/completeNativeUse.
     * No output or external-input ordering is inferred from the window plan.
     *
     * <p>tArgs 43/44 remain repetition limits. Scalar ABI: 45..48 plan/context unsigned
     * pointer halves; 49 logits; 50 target hidden; 51/52 captured input/output counts;
     * 53..57 ids/mask/position/cache/active-length indices; 58/59 mapping lengths;
     * 60+ scalar-input-to-window-input map, then window-output-to-scalar-output map.</p>
     */
    private static final long MTP_REPAIR_TRAILER_MARKER = 0x4D545052L;
    /** Optional trailer marker for the fixed-width B=1 repair plan. */
    private static final long MTP_BATCH_REPAIR_TRAILER_MARKER = 0x4D545042L;
    /** Optional trailer marker for accepted-prefix checkpoint capture (GDN/conv companions). */
    private static final long MTP_PREFIX_TRAILER_MARKER = 0x4D545050L;

    /** True once the prefix-select trailer has been appended; it must be the LAST trailer. */
    private boolean prefixTrailerAttached = false;

    /**
     * Attach accepted-prefix checkpoint capture metadata for the verification
     * graph's recurrent companions.
     *
     * <p>mode: 0=off (NO trailer is appended at all), 1=shadow (capture +
     * independent comparison against legacy recovery), 2=select (controller
     * commits checkpoint[consumed-1]; ordinary partial acceptance requires zero
     * full-target reruns).</p>
     *
     * <p>Canonical wire layout, N=G+C total layers:</p>
     * <pre>
     *   magic (0x4D545050)
     *   mode
     *   G
     *   C
     *   G state input indices
     *   G ordinary state output indices
     *   C state input indices
     *   C ordinary state output indices
     *   G prefix output indices
     *   C prefix output indices
     * </pre>
     * Total words = 4 + 3*N. prefixOutputIndices is the COMBINED prefix list in
     * GDN-first then conv order (packet 04 supplies it paired correctly); it is
     * serialized as G prefix entries followed by C prefix entries. Ordinary
     * state-output indices and prefix indices are DISTINCT arrays with distinct
     * meanings - never reinterpret one as the other.
     *
     * <p>The prefix trailer must be the LAST attachment: any scalar-target or
     * repair attachment after it is rejected, and duplicate prefix attachment is
     * rejected.</p>
     */
    public AutoregressiveDecode withMtpPrefixSelect(
            int mode,
            int[] gdnStateInputIndices, int[] gdnStateOutputIndices,
            int[] convStateInputIndices, int[] convStateOutputIndices,
            int[] prefixOutputIndices) {
        if (mode != 0 && mode != 1 && mode != 2) {
            throw new IllegalArgumentException("prefix select mode must be 0, 1, or 2");
        }
        if (mode == 1) {
            // Packet 08: shadow is a COMPARISON transaction, not a capture-only mode
            // value. The comparison is not implemented, so mode 1 is rejected here
            // rather than silently behaving as capture-only while claiming validation.
            throw new IllegalArgumentException(
                    "prefix select mode 1 (shadow) is unsupported: the checkpoint-vs-reference "
                    + "comparison transaction is not implemented. Use mode 0 (off) or 2 (select).");
        }
        if (prefixTrailerAttached) {
            throw new IllegalArgumentException("prefix select trailer already attached");
        }
        if (mode == 0) {
            // OFF is represented by NO trailer: return without appending any
            // words and without touching null/absent prefix arrays.
            return this;
        }
        if (gdnStateInputIndices == null || gdnStateOutputIndices == null
                || convStateInputIndices == null || convStateOutputIndices == null
                || prefixOutputIndices == null) {
            throw new IllegalArgumentException("prefix select requires the recurrent and prefix index arrays");
        }
        if (gdnStateInputIndices.length != gdnStateOutputIndices.length
                || convStateInputIndices.length != convStateOutputIndices.length) {
            throw new IllegalArgumentException("GDN/conv input/output index arrays must be paired");
        }
        int g = gdnStateInputIndices.length;
        int c = convStateInputIndices.length;
        // The native config holds up to 64 layer indices per kind (GDN, conv).
        if (g + c == 0 || g > 64 || c > 64) {
            throw new IllegalArgumentException("prefix layer counts gdn=" + g + " conv=" + c
                    + " out of bounds (each 0..64, at least one layer)");
        }
        if (prefixOutputIndices.length != g + c) {
            throw new IllegalArgumentException("one prefix output index per recurrent layer required: got "
                    + prefixOutputIndices.length + " for " + (g + c) + " layers");
        }
        requireNonNegativeUnique("gdn input", gdnStateInputIndices);
        requireNonNegativeUnique("gdn ordinary output", gdnStateOutputIndices);
        requireNonNegativeUnique("conv input", convStateInputIndices);
        requireNonNegativeUnique("conv ordinary output", convStateOutputIndices);
        requireNonNegativeUnique("prefix output", prefixOutputIndices);
        while (tArguments.size() < 45) tArguments.add(0.0);
        tArguments.add((double) MTP_PREFIX_TRAILER_MARKER);
        tArguments.add((double) mode);
        tArguments.add((double) g);
        tArguments.add((double) c);
        for (int idx : gdnStateInputIndices) tArguments.add((double) idx);
        for (int idx : gdnStateOutputIndices) tArguments.add((double) idx);
        for (int idx : convStateInputIndices) tArguments.add((double) idx);
        for (int idx : convStateOutputIndices) tArguments.add((double) idx);
        for (int idx : prefixOutputIndices) tArguments.add((double) idx);
        prefixTrailerAttached = true;
        return this;
    }

    private static void requireNonNegativeUnique(String label, int[] indices) {
        Set<Integer> seen = new HashSet<>();
        for (int idx : indices) {
            if (idx < 0) {
                throw new IllegalArgumentException(label + " indices must be resolved, got " + idx);
            }
            if (!seen.add(idx)) {
                throw new IllegalArgumentException(label + " indices contain duplicate " + idx);
            }
        }
    }

    /**
     * Attach an optional KV-only predictor repair plan. The trailer is appended
     * after the existing scalar-target trailer and is versioned by a marker so
     * older callers keep the established ABI unchanged.
     */
    public AutoregressiveDecode withMtpRepairPlan(
            Pointer planHandle, Pointer contextHandle,
            int numPlanExternalInputs, int numPlanOutputs,
            int inputIdsExtIdx, int targetHiddenExtIdx, int causalMaskExtIdx,
            int positionOffsetExtIdx, int cachePositionExtIdx,
            int keyOutputIdx, int valueOutputIdx,
            int keyInputExtIdx, int valueInputExtIdx) {
        if (prefixTrailerAttached) {
            throw new IllegalArgumentException("MTP repair attachment must precede the prefix trailer");
        }
        if (planHandle == null || planHandle.isNull() || contextHandle == null || contextHandle.isNull()) {
            throw new IllegalArgumentException("MTP repair requires non-null plan and context handles");
        }
        if (numPlanExternalInputs <= 0 || numPlanOutputs <= 0
                || inputIdsExtIdx < 0 || targetHiddenExtIdx < 0
                || positionOffsetExtIdx < -1 || positionOffsetExtIdx >= numPlanExternalInputs
                || keyOutputIdx < 0 || valueOutputIdx < 0) {
            throw new IllegalArgumentException("MTP repair metadata is incomplete");
        }
        while (tArguments.size() < 45) tArguments.add(0.0);
        long planAddress = planHandle.address();
        long contextAddress = contextHandle.address();
        for (double value : new double[]{
                (double) MTP_REPAIR_TRAILER_MARKER,
                (double) (planAddress & 0xFFFFFFFFL),
                (double) ((planAddress >>> 32) & 0xFFFFFFFFL),
                (double) (contextAddress & 0xFFFFFFFFL),
                (double) ((contextAddress >>> 32) & 0xFFFFFFFFL),
                (double) numPlanExternalInputs, (double) numPlanOutputs,
                (double) inputIdsExtIdx, (double) targetHiddenExtIdx,
                (double) causalMaskExtIdx, (double) positionOffsetExtIdx,
                (double) cachePositionExtIdx, (double) keyOutputIdx,
                (double) valueOutputIdx, (double) keyInputExtIdx,
                (double) valueInputExtIdx}) {
            tArguments.add(value);
        }
        return this;
    }

    /**
     * Attach an independent fixed-width B=1 K/V-only predictor repair plan.
     *
     * <p>The scalar repair trailer remains the compatibility fallback. This optional extension
     * appends five stable input arrays after the seven scalar MTP arrays and a second versioned
     * metadata trailer. The native helper selects this plan only when the 1024 input-mask bit is
     * present; old callers and the scalar ABI remain unchanged.</p>
     */
    public AutoregressiveDecode withMtpBatchedRepairPlan(
            INDArray repairInputIds, INDArray repairTargetHiddenStates,
            INDArray repairCausalMask, INDArray repairPositionOffset,
            INDArray repairCachePosition, int width,
            Pointer planHandle, Pointer contextHandle,
            int numPlanExternalInputs, int numPlanOutputs,
            int inputIdsExtIdx, int targetHiddenExtIdx, int causalMaskExtIdx,
            int positionOffsetExtIdx, int cachePositionExtIdx,
            int keyOutputIdx, int valueOutputIdx,
            int keyInputExtIdx, int valueInputExtIdx) {
        if (prefixTrailerAttached) {
            throw new IllegalArgumentException("batched MTP repair attachment must precede the prefix trailer");
        }
        if ((iArguments.get(4) & 256L) == 0L) {
            throw new IllegalStateException("Batched MTP repair requires withMtpPlan first");
        }
        if (repairInputIds == null || repairTargetHiddenStates == null || repairCausalMask == null
                || repairPositionOffset == null || repairCachePosition == null) {
            throw new IllegalArgumentException("Batched MTP repair requires five stable input arrays");
        }
        if (width <= 0 || repairInputIds.rank() != 2 || repairInputIds.size(0) != 1
                || repairInputIds.size(1) != width || repairInputIds.dataType() != DataType.INT64
                || repairTargetHiddenStates.rank() != 3 || repairTargetHiddenStates.size(0) != 1
                || repairTargetHiddenStates.size(1) != width
                || repairCausalMask.rank() != 4 || repairCausalMask.size(0) != 1
                || repairCausalMask.size(1) != 1 || repairCausalMask.size(2) != width
                || repairCausalMask.size(3) <= 0
                || repairPositionOffset.length() != 1 || repairCachePosition.length() != 1
                || repairPositionOffset.dataType() != DataType.INT64
                || repairCachePosition.dataType() != DataType.INT64) {
            throw new IllegalArgumentException("Batched MTP repair requires ids [1,W] INT64, hidden [1,W,H], "
                    + "mask [1,1,W,L], and INT64 position/cache scalars");
        }
        if (planHandle == null || planHandle.isNull() || contextHandle == null || contextHandle.isNull()) {
            throw new IllegalArgumentException("Batched MTP repair requires non-null plan and context handles");
        }
        if (numPlanExternalInputs <= 0 || numPlanOutputs <= 0
                || inputIdsExtIdx < 0 || targetHiddenExtIdx < 0
                || keyOutputIdx < 0 || valueOutputIdx < 0) {
            throw new IllegalArgumentException("Batched MTP repair metadata is incomplete");
        }
        // K/V-only pruning legitimately removes the attention mask, position offset
        // (NoPE predictors such as NemoChonk), cache position, and past-K/V graph inputs;
        // -1 marks an absent binding. Required ids/hidden/output mappings stay mandatory above.
        if (causalMaskExtIdx < -1 || positionOffsetExtIdx < -1 || cachePositionExtIdx < -1
                || keyInputExtIdx < -1 || valueInputExtIdx < -1
                || causalMaskExtIdx >= numPlanExternalInputs
                || positionOffsetExtIdx >= numPlanExternalInputs
                || cachePositionExtIdx >= numPlanExternalInputs
                || keyInputExtIdx >= numPlanExternalInputs
                || valueInputExtIdx >= numPlanExternalInputs) {
            throw new IllegalArgumentException("Batched MTP repair optional indices are malformed");
        }
        inputArguments.add(repairInputIds);
        inputArguments.add(repairTargetHiddenStates);
        inputArguments.add(repairCausalMask);
        inputArguments.add(repairPositionOffset);
        inputArguments.add(repairCachePosition);

        long previousMask = iArguments.get(4);
        long batchedMask = previousMask | 1024L;
        iArguments.set(4, batchedMask);
        this.optionalInputMask = (int) batchedMask;

        while (tArguments.size() < 45) tArguments.add(0.0);
        long planAddress = planHandle.address();
        long contextAddress = contextHandle.address();
        for (double value : new double[]{
                (double) MTP_BATCH_REPAIR_TRAILER_MARKER,
                (double) (planAddress & 0xFFFFFFFFL),
                (double) ((planAddress >>> 32) & 0xFFFFFFFFL),
                (double) (contextAddress & 0xFFFFFFFFL),
                (double) ((contextAddress >>> 32) & 0xFFFFFFFFL),
                (double) numPlanExternalInputs, (double) numPlanOutputs,
                (double) inputIdsExtIdx, (double) targetHiddenExtIdx,
                (double) causalMaskExtIdx, (double) positionOffsetExtIdx,
                (double) cachePositionExtIdx, (double) keyOutputIdx,
                (double) valueOutputIdx, (double) keyInputExtIdx,
                (double) valueInputExtIdx}) {
            tArguments.add(value);
        }
        return this;
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() > 0) this.maxNewTokens = iArguments.get(0).intValue();
        if (iArguments.size() > 1) this.eosTokenId = iArguments.get(1).intValue();
        if (iArguments.size() > 2) this.numKvPairs = iArguments.get(2).intValue();
        if (iArguments.size() > 3) this.prefillSeqLen = iArguments.get(3).intValue();
        if (iArguments.size() > 4) {
            this.kvQuantFormat = (int) ((iArguments.get(4) & KV_QUANT_FORMAT_MASK) >>> KV_QUANT_FORMAT_MASK_SHIFT);
        }
        if (tArguments.size() > 0) this.temperature = tArguments.get(0);
        if (tArguments.size() > 1) this.topP = tArguments.get(1);
        if (tArguments.size() > 2) this.topK = tArguments.get(2).intValue();
        if (tArguments.size() > 3) this.repetitionPenalty = tArguments.get(3);
        this.decodeStrategy = resolveScalarDecodeStrategy(this.temperature, this.topK, this.topP);
        if (tArguments.size() > 4) this.decodeStrategy = tArguments.get(4).intValue();
        if (tArguments.size() > 5) this.batchMax = tArguments.get(5).intValue();
        if (tArguments.size() > 6) this.windowMax = tArguments.get(6).intValue();
        if (tArguments.size() > 7) this.activeBatch = tArguments.get(7).intValue();
        if (tArguments.size() > 8) this.activeWindow = tArguments.get(8).intValue();
        if (tArguments.size() > 9) this.hiddenOutputIdx = tArguments.get(9).intValue();
        if (tArguments.size() > 10) this.numBeams = tArguments.get(10).intValue();
        if (tArguments.size() > 11) this.lengthPenalty = tArguments.get(11);
        if (tArguments.size() > 12) this.penaltyAlpha = tArguments.get(12);
        if (tArguments.size() > 13) this.contrastiveTopK = tArguments.get(13).intValue();
        if (tArguments.size() > 14) this.minP = tArguments.get(14);
        if (tArguments.size() > 15) this.frequencyPenalty = tArguments.get(15);
        if (tArguments.size() > 16) this.presencePenalty = tArguments.get(16);
        if (tArguments.size() > 17) this.minNewTokens = tArguments.get(17).intValue();
        if (tArguments.size() > 18) this.generatedTokenOffset = tArguments.get(18).intValue();
        if (tArguments.size() > 20) this.seed = combineSeed(tArguments.get(19), tArguments.get(20));
        if (tArguments.size() > 21) this.typicalP = tArguments.get(21);
        if (tArguments.size() > 22) this.xtcProbability = tArguments.get(22);
        if (tArguments.size() > 23) this.xtcThreshold = tArguments.get(23);
        // ADR 0106 Phase 2: n-gram speculative decoding (tArgs 24/25, optional)
        if (tArguments.size() > 24) this.speculativeK = tArguments.get(24).intValue();
        if (tArguments.size() > 25) this.speculatorType = tArguments.get(25).intValue();
        if (tArguments.size() > 26) this.actualSequenceLengthExtIdx = tArguments.get(26).intValue();
        if (tArguments.size() > 43) this.nativeRepetitionLoopMaxPeriod = tArguments.get(43).intValue();
        if (tArguments.size() > 44) this.nativeRepetitionLoopMaxRepeats = tArguments.get(44).intValue();
    }

    @Override
    public String opName() {
        return "autoregressive_decode";
    }

    /**
     * The static KV buffers (bit 4), the seven MTP arrays (bit 256) and the five batched-repair
     * arrays (bit 1024) are stable-address state the decode loop and its plans write every step.
     */
    @Override
    public boolean writesInputInPlace(int index, int wiredInputs) {
        if (iArguments.size() <= 4 || index >= wiredInputs) {
            return false;
        }
        long mask = iArguments.get(4);
        int stateStart = 3 + ((mask & 1L) != 0 ? 1 : 0) + ((mask & 2L) != 0 ? 1 : 0);
        int stateEnd = stateStart
                + ((mask & 4L) != 0 ? 2 * iArguments.get(2).intValue() : 0)
                + ((mask & 256L) != 0 ? 7 : 0)
                + ((mask & 1024L) != 0 ? 5 : 0);
        return index >= stateStart && index < stateEnd;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Arrays.asList(DataType.INT64, DataType.INT64, DataType.FLOAT);
    }

    @Override
    public int getNumOutputs() {
        return 3;
    }
}
