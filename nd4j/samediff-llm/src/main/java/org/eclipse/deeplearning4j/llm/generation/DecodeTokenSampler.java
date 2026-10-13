/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */
package org.eclipse.deeplearning4j.llm.generation;

import lombok.Builder;
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintMasker;
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintPieceTable;
import org.eclipse.deeplearning4j.llm.generation.constraint.TokenMask;
import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.generation.sampling.StopTokenSuppression;
import org.eclipse.deeplearning4j.llm.generation.sampling.TokenCandidates;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Random;
import java.util.Set;

/**
 * Picks the next token from ONE logits row - the sampling decision of
 * {@link GenerationPipeline}'s Java-side decode loops, without a model: logits, sampling config,
 * history and (optionally) grammar state in, token id out.
 *
 * <h2>Unconstrained</h2>
 * <p>The native op chain shared with the device decode paths (token_sample_semantics.h):
 * {@code sampling_penalties} (penalties + min-p) -> {@code typical_p_filter} ->
 * {@code xtc_filter} -> {@code token_sample}; greedy is one {@code token_sample} launch. The
 * min-new-tokens stop floor rides on the first launch. A fully masked row is the native
 * no-candidate terminal {@code V}.</p>
 *
 * <h2>Constrained ({@link ConstraintMasker})</h2>
 * <p>The logits row never crosses to the host:</p>
 * <ol>
 *   <li>The stop floor is written into the row copy (one launch, as the plain copy would be).</li>
 *   <li>{@link TokenCandidates#rank}: ONE device {@code top_k} over
 *       {@link ConstraintMasker#candidateLimit} columns - only those ids / values (plus every NaN
 *       and +inf column) are read back. Rank order: value desc, equal values by lower id, NaN and
 *       -inf never candidates ({@code ConstraintMasker.topKIndices}, exactly).</li>
 *   <li>No finite value in the row: terminal; the one full-row read feeds the non-finite
 *       diagnostics ({@link IllegalStateException}).</li>
 *   <li>The masker builds the {@link TokenMask} from the candidate ids alone
 *       ({@link ConstraintMasker#allowedTokensByDecodedCandidate}). NaN columns are cleared; an
 *       allowed +inf column is the constraint dead end ({@link IllegalStateException}).</li>
 *   <li>The packed mask ({@code [ceil(V/32)]} INT32) is uploaded once and rides on the first
 *       native sampler launch as its token-mask input - a cleared token reads as the dtype mask
 *       sentinel; no extra launch. A candidate the exact sequence decode rejects is cleared and
 *       its one mask word rewritten; the pick re-runs with the mask (fresh seed when
 *       sampling).</li>
 *   <li>An empty mask, or every allowed candidate rejected, or every allowed logit at or below
 *       the dtype sentinel: the no-candidate terminal
 *       ({@link SampledTokenContract.NoValidCandidateException}, carrying the constraint dead-end
 *       context). Nothing is read from the device for it.</li>
 *   <li>On a device backend the vocabulary scan of the NEXT state starts on the prefetch thread
 *       right after the token is accepted, overlapping the next forward pass.</li>
 * </ol>
 *
 * <p>A full logits row is read on the host only by the terminal failure diagnostics; the success
 * paths read scalars and top-k results only. Proven by the DataBuffer-level
 * {@code org.eclipse.deeplearning4j.nd4j.diagnostics.HostReadCounter}. Not thread-safe per decode
 * stream; the piece table is shared safely.</p>
 */
final class DecodeTokenSampler {

    /**
     * Extra context appended to the no-finite-logits failure (the pipeline's compiled-plan
     * storage observation); empty when there is none.
     */
    @FunctionalInterface
    interface NonFiniteContext {
        String describe();
    }

    private final Set<Integer> specialTokenIds;
    private final List<String> specialTokenPieces;
    private final ConstraintCandidateDiagnostics diagnostics;
    private final NonFiniteContext nonFiniteContext;
    private final boolean prefetchNextState;
    private volatile ConstraintPieceTable pieceTable;

    /**
     * @param specialTokenIds    tokenizer special / protocol token ids (constraint transitions by id)
     * @param specialTokenPieces their decoded pieces
     * @param diagnostics        candidate diagnostics; null = from system properties
     * @param nonFiniteContext   no-finite-logits failure context; null = none
     * @param prefetchNextState  prefetch the next constraint state; null = on device backends only
     *                           (on the CPU backend the forward pass and the scan share cores)
     */
    @Builder
    DecodeTokenSampler(Set<Integer> specialTokenIds,
                       List<String> specialTokenPieces,
                       ConstraintCandidateDiagnostics diagnostics,
                       NonFiniteContext nonFiniteContext,
                       Boolean prefetchNextState) {
        this.specialTokenIds = specialTokenIds == null ? Collections.emptySet() : specialTokenIds;
        this.specialTokenPieces = specialTokenPieces == null ? Collections.emptyList() : specialTokenPieces;
        this.diagnostics = diagnostics == null ? ConstraintCandidateDiagnostics.fromSystemProperties() : diagnostics;
        this.nonFiniteContext = nonFiniteContext == null ? () -> "" : nonFiniteContext;
        this.prefetchNextState = prefetchNextState == null
                ? !Nd4j.getEnvironment().isCPU() : prefetchNextState;
    }

    /**
     * Pick the next token from one logits row.
     *
     * @param row            one logits row ({@code V} elements, e.g. a {@code [V]} view); never modified
     * @param sampling       sampling configuration
     * @param generatedSoFar previously generated ids (penalties history, exact constraint decode)
     * @param rng            seeds the native draws (ignored for greedy)
     * @param masker         constraint state; null = unconstrained
     * @param tokenizer      decodes candidates for the masker; null = unconstrained
     * @param stopTokenIds   terminal ids; null = {@code {eos}} (when the config has one)
     * @param stops          the step's min-new-tokens stop floor; null = none
     * @return the token id, always in {@code [0, V)}
     */
    int sample(INDArray row, SamplingConfig sampling, List<Integer> generatedSoFar, Random rng,
               ConstraintMasker masker, Tokenizer tokenizer, Set<Integer> stopTokenIds,
               StopTokenSuppression stops) {
        final StopTokenSuppression floor = stops == null ? StopTokenSuppression.none() : stops;
        if (masker != null && tokenizer != null) {
            int eosId = sampling.getEosTokenId();
            Set<Integer> terminals = stopTokenIds != null
                    ? stopTokenIds
                    : (eosId >= 0 ? Collections.singleton(eosId) : Collections.emptySet());
            return sampleConstrained(row, sampling, generatedSoFar, rng, masker, tokenizer, terminals, floor);
        }
        return sampleUnconstrained(row, sampling, generatedSoFar, rng, floor);
    }

    // -------------------------------------------------------------------------------------------
    // Unconstrained
    // -------------------------------------------------------------------------------------------

    private int sampleUnconstrained(INDArray row, SamplingConfig sampling, List<Integer> generatedSoFar,
                                    Random rng, StopTokenSuppression stops) {
        final INDArray slice = row.dup();
        final long vocabSize = slice.length();
        final int step = stepOf(generatedSoFar);

        if (sampling.isGreedy()) {
            try {
                // token_sample greedy contract (masked columns - -inf, or the finite HALF/BFLOAT16
                // sentinel - are never selected). Two scalar readbacks: the token, then its logit
                // (a one-element device copy - a getDouble on the row would move the whole row)
                // for the non-finite check. The stop floor rides on this launch as its Int-args tail.
                long sampled = SamplerUtils.greedyToken(slice, stops);
                if (sampled == vocabSize) {
                    throw noValidCandidate(slice.toFloatVector(), generatedSoFar);
                }
                int token = SampledTokenContract.requireCandidate(
                        sampled, vocabSize, "GenerationPipeline.sampleToken", step);
                double selectedLogit = SamplerUtils.deviceElement(slice, token);
                if (!Double.isFinite(selectedLogit)) {
                    throw new IllegalStateException(
                            nonFiniteLogitsFailure(slice.toFloatVector(), null, generatedSoFar));
                }
                return token;
            } finally {
                slice.close();
            }
        }

        // The mask decision is taken on the raw (pre-temperature) logit and every scaling stage
        // saturates, so a finite unmasked column - e.g. an all -Float.MAX_VALUE FLOAT row at
        // temperature < 1, or a HALF/BFLOAT16 sentinel neighbour - is always a candidate, and a
        // fully masked row yields the no-candidate id V. The native draws are seeded from `rng`.
        //
        // A +inf / NaN maximum is a broken forward pass, not a distribution: fail with the
        // diagnostics instead of sampling it - one scalar reduction.
        final double rowMax = slice.maxNumber().doubleValue();
        if (Double.isNaN(rowMax) || rowMax == Double.POSITIVE_INFINITY) {
            String failure = nonFiniteRowMaxFailure(slice, rowMax, generatedSoFar);
            slice.close();
            throw new IllegalStateException(failure);
        }
        final int[] history = history(sampling, generatedSoFar);
        final long seed = SamplerUtils.nativeSeed(rng);
        // The stop floor rides on the first filter launch, or - with no filter stage - on the
        // token_sample launch (pickSuppression), never on a launch of its own.
        final INDArray filtered = SamplerUtils.applyPreSampleFiltersForPick(slice, sampling, history, seed, stops);
        final StopTokenSuppression pickStops = SamplerUtils.pickSuppression(sampling, history, stops);
        if (filtered != slice) {
            slice.close();
        }
        try {
            long sampled = SamplerUtils.sampleFilteredToken(filtered, sampling, seed, pickStops);
            if (sampled == vocabSize) {
                // Filters left every column masked: terminal, one bulk read on this path only.
                throw noValidCandidate(filtered.toFloatVector(), generatedSoFar);
            }
            return SampledTokenContract.requireCandidate(
                    sampled, vocabSize, "GenerationPipeline.sampleToken", step);
        } finally {
            filtered.close();
        }
    }

    // -------------------------------------------------------------------------------------------
    // Constrained
    // -------------------------------------------------------------------------------------------

    private int sampleConstrained(INDArray row, SamplingConfig sampling, List<Integer> generatedSoFar,
                                  Random rng, ConstraintMasker masker, Tokenizer tokenizer,
                                  Set<Integer> stopTokenIds, StopTokenSuppression stops) {
        final int step = stepOf(generatedSoFar);
        masker.enforceOutputBlockBudget(step);
        final long width = row.length();
        if (width <= 0 || width > Integer.MAX_VALUE) {
            throw new IllegalStateException("GenerationPipeline.sampleToken: constrained decoding needs a "
                    + "positive vocabulary that fits an int, got " + width);
        }
        final int vocabSize = (int) width;
        // The row copy carries the stop floor (the suppression op writes it in place of the plain
        // copy), so the ranking sees the suppressed row and no later launch applies it again.
        final INDArray slice = stops.suppresses(width)
                ? SamplerUtils.suppressStopTokensCopy(row, stops)
                : row.dup();
        INDArray deviceMask = null;
        try {
            final TokenCandidates candidates = TokenCandidates.rank(slice, masker.candidateLimit(vocabSize));
            if (!candidates.hasFiniteValue()) {
                String failure = nonFiniteLogitsFailure(slice.toFloatVector(), masker, generatedSoFar);
                throw new IllegalStateException(
                        failure != null ? failure : constraintDeadEndMessage(masker, generatedSoFar));
            }
            final ConstraintPieceTable pieces = pieceTable(tokenizer, vocabSize);
            final TokenMask mask = masker.allowedTokensByDecodedCandidate(
                    vocabSize,
                    candidates.rankedIds(),
                    stopTokenIds,
                    specialTokenIds,
                    pieces,
                    token -> decodeCandidate(token, generatedSoFar, tokenizer),
                    specialTokenPieces);
            // A NaN logit is no distribution value: never a candidate.
            for (int nanId : candidates.nanIds()) {
                mask.clear(nanId);
            }
            // An allowed +inf logit would win every pick: a broken forward pass at a constraint
            // state - the constraint dead end.
            for (int infId : candidates.positiveInfinityIds()) {
                if (mask.allows(infId)) {
                    throw new IllegalStateException(constraintDeadEndMessage(masker, generatedSoFar));
                }
            }
            if (mask.isEmpty()) {
                throw constraintNoCandidate(vocabSize, masker, generatedSoFar);
            }
            deviceMask = Nd4j.createFromArray(mask.words());
            captureDiagnostics(slice, candidates, mask, deviceMask, masker, sampling.isGreedy(),
                    generatedSoFar, tokenizer);

            if (sampling.isGreedy()) {
                while (true) {
                    // One token_sample launch with the mask on its optional input, one scalar
                    // readback; the floor already lives in the row.
                    long sampled = SamplerUtils.greedyToken(slice, StopTokenSuppression.none(), deviceMask);
                    if (sampled == vocabSize) {
                        throw constraintNoCandidate(vocabSize, masker, generatedSoFar);
                    }
                    int token = SampledTokenContract.requireCandidate(
                            sampled, vocabSize, "GenerationPipeline.sampleToken", step);
                    if (acceptCandidate(token, generatedSoFar, masker, tokenizer, stopTokenIds)) {
                        prefetch(masker, token, step, vocabSize, stopTokenIds, pieces);
                        return token;
                    }
                    exclude(mask, deviceMask, token);
                }
            }

            final int[] history = history(sampling, generatedSoFar);
            long seed = SamplerUtils.nativeSeed(rng);
            // The mask rides on the first filter launch, or - with no filter stage - on the
            // token_sample launch (pickTokenMask), never on a launch of its own.
            final INDArray filtered = SamplerUtils.applyPreSampleFiltersForPick(
                    slice, sampling, history, seed, StopTokenSuppression.none(), deviceMask);
            INDArray pickMask = SamplerUtils.pickTokenMask(sampling, history, deviceMask);
            try {
                while (true) {
                    long sampled = SamplerUtils.sampleFilteredToken(
                            filtered, sampling, seed, StopTokenSuppression.none(), pickMask);
                    if (sampled == vocabSize) {
                        throw constraintNoCandidate(vocabSize, masker, generatedSoFar);
                    }
                    int token = SampledTokenContract.requireCandidate(
                            sampled, vocabSize, "GenerationPipeline.sampleToken", step);
                    if (acceptCandidate(token, generatedSoFar, masker, tokenizer, stopTokenIds)) {
                        prefetch(masker, token, step, vocabSize, stopTokenIds, pieces);
                        return token;
                    }
                    // Exact full-sequence decoding rejected the candidate: clear its bit and
                    // redraw with a fresh seed; the pick now carries the mask (top-k / top-p are
                    // re-applied over the remaining candidates). Re-applying the mask to a
                    // filtered row that already holds it is idempotent.
                    exclude(mask, deviceMask, token);
                    pickMask = deviceMask;
                    seed = SamplerUtils.nativeSeed(rng);
                }
            } finally {
                if (filtered != slice) {
                    filtered.close();
                }
            }
        } finally {
            if (deviceMask != null) {
                deviceMask.close();
            }
            slice.close();
        }
    }

    /** Clear a rejected candidate in the host mask and rewrite its single word on the device. */
    private static void exclude(TokenMask mask, INDArray deviceMask, int token) {
        mask.clear(token);
        final int word = token >>> 5;
        deviceMask.putScalar(word, mask.word(word));
    }

    /** Start the next state's vocabulary scan on the prefetch thread (never after a terminal). */
    private void prefetch(ConstraintMasker masker, int token, int step, int vocabSize,
                          Set<Integer> stopTokenIds, ConstraintPieceTable pieces) {
        if (!prefetchNextState || stopTokenIds.contains(token)) {
            return;
        }
        masker.prefetchAllowedTokens(step + 1, vocabSize, pieces);
    }

    /**
     * The token-id to piece table of {@code tokenizer} over a {@code vocabSize}-wide row, built
     * once and reused by every constrained step (and safe for the prefetch thread).
     */
    ConstraintPieceTable pieceTable(Tokenizer tokenizer, int vocabSize) {
        ConstraintPieceTable table = pieceTable;
        if (table == null || !table.isFor(tokenizer, vocabSize)) {
            table = ConstraintPieceTable.build(tokenizer, vocabSize, id -> tokenPiece(tokenizer, id));
            pieceTable = table;
        }
        return table;
    }

    /**
     * Opt-in candidate diagnostics from device rankings: the raw row's top candidates and the
     * masked row's ({@link SamplerUtils#applyTokenMaskCopy}, one launch) - {@code topK}-entry
     * readbacks only, and only while a capture would be recorded.
     */
    private void captureDiagnostics(INDArray slice, TokenCandidates candidates, TokenMask mask,
                                    INDArray deviceMask, ConstraintMasker masker, boolean greedy,
                                    List<Integer> generatedSoFar, Tokenizer tokenizer) {
        final String emittedText = masker.getEmittedText();
        if (!diagnostics.wouldCapture(emittedText)) {
            return;
        }
        final int limit = diagnostics.topK();
        // The step's own ranking already covers the raw top when it is at least `limit` deep.
        final TokenCandidates raw = candidates.rankedIds().length >= limit
                ? candidates : TokenCandidates.rank(slice, limit);
        final TokenCandidates allowedRank;
        try (INDArray masked = SamplerUtils.applyTokenMaskCopy(slice, deviceMask)) {
            allowedRank = TokenCandidates.rank(masked, limit);
        }
        // Keep the allowed ids only (a HALF/BFLOAT16 masked column holds a finite sentinel).
        final int[] ranked = allowedRank.rankedIds();
        final float[] rankedValues = allowedRank.rankedValues();
        final int[] allowedIds = new int[ranked.length];
        final float[] allowedValues = new float[ranked.length];
        int kept = 0;
        for (int i = 0; i < ranked.length; i++) {
            if (mask.allows(ranked[i])) {
                allowedIds[kept] = ranked[i];
                allowedValues[kept] = rankedValues[i];
                kept++;
            }
        }
        diagnostics.captureAndLog(
                emittedText,
                raw.rankedIds(),
                raw.rankedValues(),
                Arrays.copyOf(allowedIds, kept),
                Arrays.copyOf(allowedValues, kept),
                mask.allowedCount(),
                mask.vocabSize(),
                greedy,
                token -> diagnosticTokenText(token, emittedText, generatedSoFar, tokenizer));
    }

    /**
     * Emits {@code tokenId} against the constraint. Returns false when the exact decode of the
     * candidate sequence is invalid, which makes the caller exclude the candidate and pick again.
     */
    private boolean acceptCandidate(int token, List<Integer> generatedSoFar, ConstraintMasker masker,
                                    Tokenizer tokenizer, Set<Integer> stopTokenIds) {
        if (stopTokenIds.contains(token) && masker.isComplete()) {
            return true;
        }
        if (specialTokenIds.contains(token)) {
            String piece = tokenPiece(tokenizer, token);
            if (!masker.allowsSpecialToken(piece)) {
                return false;
            }
            masker.specialTokenEmitted(piece);
            return true;
        }
        String decoded = decodeCandidate(token, generatedSoFar, tokenizer);
        if (!masker.allowsDecodedText(decoded, specialTokenPieces)) {
            return false;
        }
        masker.decodedTextEmitted(decoded);
        return true;
    }

    // -------------------------------------------------------------------------------------------
    // Failure messages
    // -------------------------------------------------------------------------------------------

    /**
     * The no-candidate terminal of a constrained step: the native out-of-range message plus the
     * constraint dead-end context. Nothing is read from the device.
     */
    private static SampledTokenContract.NoValidCandidateException constraintNoCandidate(
            int vocabSize, ConstraintMasker masker, List<Integer> generatedSoFar) {
        int step = stepOf(generatedSoFar);
        String message = SampledTokenContract.outOfRangeMessage("GenerationPipeline", vocabSize, step, vocabSize);
        return new SampledTokenContract.NoValidCandidateException(
                message + " " + constraintDeadEndMessage(masker, generatedSoFar), vocabSize, step);
    }

    /**
     * The native no-candidate terminal (token_sample returns V for a fully masked row) for an
     * unconstrained row: same message as the native readback check, plus the non-finite
     * diagnostics when the row holds no finite value at all.
     */
    private SampledTokenContract.NoValidCandidateException noValidCandidate(
            float[] hostRow, List<Integer> generatedSoFar) {
        long vocab = hostRow.length;
        int step = stepOf(generatedSoFar);
        String message = SampledTokenContract.outOfRangeMessage("GenerationPipeline", vocab, step, vocab);
        String diagnostics = nonFiniteLogitsFailure(hostRow, null, generatedSoFar);
        return new SampledTokenContract.NoValidCandidateException(
                diagnostics == null ? message : message + " " + diagnostics, vocab, step);
    }

    /**
     * Failure text for an unconstrained row whose maximum is +inf or NaN: the full non-finite
     * diagnostics when the row holds no finite value, otherwise the offending maximum itself.
     */
    private String nonFiniteRowMaxFailure(INDArray slice, double rowMax, List<Integer> generatedSoFar) {
        String diagnostics = nonFiniteLogitsFailure(slice.toFloatVector(), null, generatedSoFar);
        if (diagnostics != null) {
            return diagnostics;
        }
        return "GenerationPipeline.sampleToken: logits row maximum is " + rowMax + " at step "
                + stepOf(generatedSoFar)
                + " (a +inf or NaN logit from the forward pass); generation cannot continue.";
    }

    /** Null when the row holds a finite value; otherwise the non-finite failure text. */
    String nonFiniteLogitsFailure(float[] rawLogits, ConstraintMasker masker, List<Integer> generatedSoFar) {
        int finite = 0;
        int nan = 0;
        int positiveInfinity = 0;
        int negativeInfinity = 0;
        for (float value : rawLogits) {
            if (Float.isFinite(value)) {
                finite++;
            } else if (Float.isNaN(value)) {
                nan++;
            } else if (value > 0.0f) {
                positiveInfinity++;
            } else {
                negativeInfinity++;
            }
        }
        if (finite > 0) {
            return null;
        }
        String context = nonFiniteContext.describe();
        String constraintType = masker == null || masker.getConstraint() == null
                ? "none" : masker.getConstraint().getClass().getSimpleName();
        return "Model produced no finite logits before constraint masking"
                + " [constraint=" + constraintType
                + ", generatedTokens=" + stepOf(generatedSoFar)
                + ", finite=" + finite
                + ", nan=" + nan
                + ", positiveInfinity=" + positiveInfinity
                + ", negativeInfinity=" + negativeInfinity
                + (context == null ? "" : context) + "]";
    }

    static String constraintDeadEndMessage(ConstraintMasker masker, List<Integer> generatedSoFar) {
        String emitted = masker == null ? "" : masker.getEmittedText();
        String escaped = emitted == null ? "" : emitted
                .replace("\\", "\\\\")
                .replace("\r", "\\r")
                .replace("\n", "\\n")
                .replace("\t", "\\t");
        int maxChars = 512;
        String bounded = escaped.length() <= maxChars
                ? escaped : "…" + escaped.substring(escaped.length() - maxChars);
        String constraintType = masker == null || masker.getConstraint() == null
                ? "none" : masker.getConstraint().getClass().getSimpleName();
        return "Constraint rejected every candidate token after exact sequence decode"
                + " [constraint=" + constraintType
                + ", generatedTokens=" + stepOf(generatedSoFar)
                + ", complete=" + (masker != null && masker.isComplete())
                + ", emitted=\"" + bounded + "\"]";
    }

    // -------------------------------------------------------------------------------------------
    // Token text
    // -------------------------------------------------------------------------------------------

    /**
     * Resolve the text actually contributed by one token. Added/special tokens are often absent
     * from {@link Tokenizer#getToken(int)} even though decode retains them; native tool sentinels
     * are one such case in LFM2.5. Prefer the cheap vocabulary lookup and fall back to a one-token
     * decode so a valid sentinel is never mistaken for an unavailable constraint transition.
     */
    static String tokenPiece(Tokenizer tokenizer, int tokenId) {
        String piece = tokenizer.getToken(tokenId);
        return piece == null || piece.isEmpty()
                ? tokenizer.decode(new int[]{tokenId}, false)
                : piece;
    }

    private static String decodeCandidate(int token, List<Integer> generatedSoFar, Tokenizer tokenizer) {
        int size = stepOf(generatedSoFar);
        int[] candidateIds = new int[size + 1];
        for (int index = 0; index < size; index++) {
            candidateIds[index] = generatedSoFar.get(index);
        }
        candidateIds[size] = token;
        return tokenizer.decode(candidateIds, false);
    }

    private static String diagnosticTokenText(int token, String emittedText, List<Integer> generatedSoFar,
                                              Tokenizer tokenizer) {
        String piece = tokenPiece(tokenizer, token);
        String decodedCandidate = decodeCandidate(token, generatedSoFar, tokenizer);
        String emitted = emittedText == null ? "" : emittedText;
        String extension = decodedCandidate != null && decodedCandidate.startsWith(emitted)
                ? decodedCandidate.substring(emitted.length()) : decodedCandidate;
        if (Objects.equals(piece, extension)) {
            return extension;
        }
        return "piece=" + piece + " extension=" + extension;
    }

    private static int[] history(SamplingConfig sampling, List<Integer> generatedSoFar) {
        return sampling.hasTokenPenalties() && generatedSoFar != null && !generatedSoFar.isEmpty()
                ? generatedSoFar.stream().mapToInt(Integer::intValue).toArray()
                : null;
    }

    private static int stepOf(List<Integer> generatedSoFar) {
        return generatedSoFar == null ? 0 : generatedSoFar.size();
    }
}
