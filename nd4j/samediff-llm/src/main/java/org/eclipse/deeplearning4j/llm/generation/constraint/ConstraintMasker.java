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

package org.eclipse.deeplearning4j.llm.generation.constraint;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Set;
import java.util.function.IntFunction;

/**
 * The main integration point for constrained decoding.
 *
 * <p>{@code ConstraintMasker} wraps a {@link TextConstraint} and a
 * {@link ConstraintVocabCache}, tracks the accumulated text emitted so far, and turns the
 * ranked candidate ids of a decode step into the allowed-token {@link TokenMask} the device
 * sampler applies ({@link #allowedTokensByDecodedCandidate}, {@link #allowedTokens}). The masker
 * never sees logit values: the caller ranks the row on the device (top-K) and reads back only
 * the candidate ids. {@link #maskLogits} / {@link #maskLogitsByDecodedCandidate} are the host
 * references over a {@code float[]} row built on the same API.</p>
 *
 * <h2>Masking strategy</h2>
 * <ol>
 *   <li>Rank the top-{@code evalTopK} token ids by raw logit (larger first, equal logits by
 *       lower id; NaN and -inf columns are never candidates).</li>
 *   <li>Check each against the constraint.</li>
 *   <li>If at least one top-K token is allowed: allow exactly the allowed top-K tokens.</li>
 *   <li>If <em>none</em> of the top-K tokens are allowed: widen to the full vocabulary
 *       and mask only the disallowed tokens. This prevents generation from getting
 *       permanently stuck on a low-probability constraint-satisfying token.</li>
 *   <li>Terminal tokens are allowed only when the constraint is in an
 *       {@link TextConstraint#isAccepting(String) accepting} state or owns the terminal
 *       transition.</li>
 * </ol>
 *
 * <h2>Thread safety</h2>
 * <p>Not thread-safe. Each concurrent generation stream should own its own
 * {@code ConstraintMasker} instance (a {@link ConstraintVocabCache} may be shared).</p>
 *
 * <h2>Typical usage</h2>
 * <pre>{@code
 * ConstraintConfig cfg = ConstraintConfig.jsonObject();
 * ConstraintMasker masker = new ConstraintMasker(cfg.buildConstraint(), cfg.getEvalTopK());
 *
 * while (!masker.isComplete()) {
 *     int[] ranked = deviceTopK(logits, masker.candidateLimit(vocabSize)); // ids only
 *     TokenMask mask = masker.allowedTokens(vocabSize, ranked, Set.of(eosId), Set.of(), idToPiece);
 *     int tokenId = deviceSample(logits, mask.words());                   // mask applied on device
 *     masker.tokenEmitted(tokenId, idToPiece);
 *     if (tokenId == eosId) break;
 * }
 * String output = masker.getEmittedText();
 * }</pre>
 *
 * @author Eclipse Deeplearning4j Contributors
 * @see ConstraintConfig
 * @see TextConstraint
 * @see ConstraintVocabCache
 */
public class ConstraintMasker {

    private TextConstraint constraint;
    private final ConstraintVocabCache cache;
    /** Number of top-logit candidates evaluated before falling back to full vocab. */
    private final int evalTopK;
    /** Generated-token count at which open output blocks must start closing. */
    private final int outputBlockClosureToken;
    /** Whether the budget boundary has already narrowed the active constraint. */
    private boolean outputBlockClosureRequired;
    /** Accumulated text emitted by the model so far. */
    private String emittedText;

    /**
     * Constructs a masker with a shared {@link ConstraintVocabCache}.
     *
     * @param constraint the constraint automaton to enforce
     * @param evalTopK   how many top-logit candidates to evaluate first (must be &gt; 0)
     */
    public ConstraintMasker(TextConstraint constraint, int evalTopK) {
        this(constraint, evalTopK, new ConstraintVocabCache(), Integer.MAX_VALUE, 0, 0);
    }

    /**
     * Constructs a masker with a generated-token budget for template-owned output blocks.
     * A zero block limit or payload reserve disables that individual boundary.
     *
     * @param constraint                  constraint automaton to enforce
     * @param evalTopK                    number of top-logit candidates evaluated first
     * @param maxGeneratedTokens          total generation budget for this run
     * @param maxOutputBlockTokens        maximum tokens allowed before closing output blocks; zero disables
     * @param structuredOutputTokenReserve tokens protected for block closures and the structured payload; zero disables
     */
    public ConstraintMasker(
            TextConstraint constraint,
            int evalTopK,
            int maxGeneratedTokens,
            int maxOutputBlockTokens,
            int structuredOutputTokenReserve) {
        this(constraint, evalTopK, new ConstraintVocabCache(), maxGeneratedTokens,
                maxOutputBlockTokens, structuredOutputTokenReserve);
    }

    /**
     * Constructs a masker with a caller-supplied vocab cache.
     * Useful when sharing one cache across multiple maskers over the same vocabulary.
     *
     * @param constraint the constraint automaton to enforce
     * @param evalTopK   how many top-logit candidates to evaluate first (must be &gt; 0)
     * @param cache      the vocab cache to use
     */
    public ConstraintMasker(TextConstraint constraint, int evalTopK, ConstraintVocabCache cache) {
        this(constraint, evalTopK, cache, Integer.MAX_VALUE, 0, 0);
    }

    ConstraintMasker(
            TextConstraint constraint,
            int evalTopK,
            ConstraintVocabCache cache,
            int maxGeneratedTokens,
            int maxOutputBlockTokens,
            int structuredOutputTokenReserve) {
        if (constraint == null) throw new IllegalArgumentException("constraint must not be null");
        if (evalTopK <= 0) throw new IllegalArgumentException("evalTopK must be > 0; got: " + evalTopK);
        if (cache == null) throw new IllegalArgumentException("cache must not be null");
        if (maxGeneratedTokens <= 0) {
            throw new IllegalArgumentException(
                    "maxGeneratedTokens must be positive; got: " + maxGeneratedTokens);
        }
        if (maxOutputBlockTokens < 0) {
            throw new IllegalArgumentException(
                    "maxOutputBlockTokens must be >= 0; got: " + maxOutputBlockTokens);
        }
        if (structuredOutputTokenReserve < 0
                || structuredOutputTokenReserve > maxGeneratedTokens) {
            throw new IllegalArgumentException(
                    "structuredOutputTokenReserve must be between 0 and maxGeneratedTokens; got: "
                            + structuredOutputTokenReserve + " for " + maxGeneratedTokens);
        }
        this.constraint = constraint;
        this.evalTopK = evalTopK;
        this.cache = cache;
        int blockBoundary = maxOutputBlockTokens > 0
                ? maxOutputBlockTokens : Integer.MAX_VALUE;
        int reserveBoundary = structuredOutputTokenReserve > 0
                ? maxGeneratedTokens - structuredOutputTokenReserve : Integer.MAX_VALUE;
        this.outputBlockClosureToken = Math.min(blockBoundary, reserveBoundary);
        this.outputBlockClosureRequired = false;
        this.emittedText = "";
    }

    // -------------------------------------------------------------------------
    // Core masking logic
    // -------------------------------------------------------------------------

    /**
     * Narrows the active constraint once the configured output-block budget is exhausted.
     * The transition is monotonic and template-generic: constraints without open output
     * blocks simply return themselves.
     *
     * @param generatedTokenCount tokens already emitted before the next sampling step
     */
    public void enforceOutputBlockBudget(int generatedTokenCount) {
        if (generatedTokenCount < 0) {
            throw new IllegalArgumentException(
                    "generatedTokenCount must be >= 0; got: " + generatedTokenCount);
        }
        if (outputBlockClosureRequired || generatedTokenCount < outputBlockClosureToken) {
            return;
        }
        constraint = constraint.requireOutputBlockClosure(emittedText);
        outputBlockClosureRequired = true;
    }

    /** Returns whether the configured budget boundary has been reached. */
    public boolean isOutputBlockClosureRequired() {
        return outputBlockClosureRequired;
    }

    /** Number of top-ranked candidates evaluated before widening to the full vocabulary. */
    public int getEvalTopK() {
        return evalTopK;
    }

    /**
     * How many ranked candidates a step over a {@code vocabSize}-wide row evaluates:
     * {@code min(evalTopK, vocabSize)}. The caller ranks exactly this many (device top-K).
     */
    public int candidateLimit(int vocabSize) {
        return Math.min(evalTopK, Math.max(0, vocabSize));
    }

    // -------------------------------------------------------------------------
    // Candidate-only masking (the device decode path)
    //
    // The allowed-token set depends on the constraint state, the tokenizer and WHICH tokens rank
    // highest - never on logit values. The decode path ranks the row on the device (top-K) and
    // passes only the ranked ids; the result is a packed TokenMask the sampler applies on the
    // device (token_sample / sampling_penalties / typical_p_filter / xtc_filter mask input).
    //
    // rankedCandidates contract: token ids in rank order - larger logit first, equal logits by
    // LOWER id - excluding every NaN and -inf column (and, when the row is HALF/BFLOAT16, the
    // caller may keep finite sentinel columns: they are ordinary values here). Only the first
    // candidateLimit(vocabSize) entries are evaluated; every id must lie in [0, vocabSize).
    // -------------------------------------------------------------------------

    /**
     * Piece-level mask from the ranked candidates (strategy of {@link #maskLogits}):
     * <ol>
     *   <li>A: when some evaluated candidate is a non-terminal whose piece the constraint allows,
     *       exactly those candidates are allowed.</li>
     *   <li>B: otherwise every token whose piece the constraint allows (the cached per-state
     *       vocabulary scan).</li>
     *   <li>Terminals in {@code [0, V)} are then allowed iff the constraint is accepting or owns
     *       the terminal's piece as a special-token transition, overriding A/B.</li>
     * </ol>
     */
    public TokenMask allowedTokens(
            int vocabSize,
            int[] rankedCandidates,
            Set<Integer> stopTokenIds,
            Set<Integer> specialTokenIds,
            IntFunction<String> idToPiece) {
        if (idToPiece == null) {
            throw new IllegalArgumentException("idToPiece must not be null");
        }
        int evaluated = evaluatedCandidates(vocabSize, rankedCandidates);
        boolean accepting = constraint.isAccepting(emittedText);
        Set<Integer> terminals = stopTokenIds == null ? Collections.emptySet() : stopTokenIds;
        Set<Integer> specials = specialTokenIds == null ? Collections.emptySet() : specialTokenIds;
        List<String> specialPieces = specialTokenPieces(specials, idToPiece);
        boolean[] allowed = cache.getAllowedTokens(constraint, emittedText, vocabSize, idToPiece);

        boolean anyTopKAllowed = false;
        for (int i = 0; i < evaluated && !anyTopKAllowed; i++) {
            int idx = rankedCandidates[i];
            anyTopKAllowed = !terminals.contains(idx)
                    && isAllowedToken(idx, allowed, specials, specialPieces, idToPiece);
        }

        TokenMask mask = new TokenMask(vocabSize, anyTopKAllowed);
        if (anyTopKAllowed) {
            for (int i = 0; i < evaluated; i++) {
                int idx = rankedCandidates[i];
                if (!terminals.contains(idx)
                        && isAllowedToken(idx, allowed, specials, specialPieces, idToPiece)) {
                    mask.allow(idx);
                }
            }
        } else {
            for (int idx : cache.getAllowedTokenIds(constraint, emittedText, vocabSize, idToPiece)) {
                if (isAllowedToken(idx, allowed, specials, specialPieces, idToPiece)) {
                    mask.allow(idx);
                }
            }
        }

        for (Integer terminal : terminals) {
            if (terminal == null || terminal < 0 || terminal >= vocabSize) {
                continue;
            }
            String piece = idToPiece.apply(terminal);
            boolean ownedTransition = constraint.allowsSpecialToken(emittedText, piece)
                    && constraint.canExtend(emittedText, piece);
            mask.set(terminal, accepting || ownedTransition);
        }
        return mask;
    }

    /**
     * Exact mask from the ranked candidates (strategy of {@link #maskLogitsByDecodedCandidate}):
     * <ol>
     *   <li>A: when some evaluated candidate is a non-terminal whose exact full-sequence decode
     *       the constraint accepts, exactly those candidates are allowed.</li>
     *   <li>B: otherwise every non-terminal that passes the cached piece-level scan AND the exact
     *       decode; when that is empty (piece lookup is a false negative for byte-level /
     *       boundary rewrites), every non-terminal over the full vocabulary that passes the exact
     *       decode.</li>
     *   <li>Terminals in {@code [0, V)} are then allowed iff the constraint is complete or the
     *       terminal itself passes the exact check, overriding A/B.</li>
     * </ol>
     * Registered special-token ids are checked by token identity against the constraint-owned
     * protocol transition, never by their (possibly omitted) decoded text.
     */
    public TokenMask allowedTokensByDecodedCandidate(
            int vocabSize,
            int[] rankedCandidates,
            Set<Integer> stopTokenIds,
            Set<Integer> specialTokenIds,
            IntFunction<String> idToPiece,
            IntFunction<String> idToDecodedCandidate,
            List<String> specialPieces) {
        if (idToDecodedCandidate == null) {
            throw new IllegalArgumentException("idToDecodedCandidate must not be null");
        }
        int evaluated = evaluatedCandidates(vocabSize, rankedCandidates);
        Set<Integer> terminals = stopTokenIds == null ? Collections.emptySet() : stopTokenIds;
        Set<Integer> specialsById = specialTokenIds == null ? Collections.emptySet() : specialTokenIds;
        IntFunction<String> pieceLookup = idToPiece == null ? ignored -> null : idToPiece;
        List<String> specials = specialPieces == null ? Collections.emptyList() : specialPieces;
        boolean accepting = isComplete();

        // Each evaluated candidate is exact-decoded once; strategy A reuses the verdicts.
        boolean[] candidateAllowed = new boolean[evaluated];
        boolean anyTopKAllowed = false;
        for (int i = 0; i < evaluated; i++) {
            int tokenId = rankedCandidates[i];
            candidateAllowed[i] = !terminals.contains(tokenId)
                    && allowsDecodedCandidate(
                    tokenId, specialsById, pieceLookup, idToDecodedCandidate, specials);
            anyTopKAllowed |= candidateAllowed[i];
        }

        TokenMask mask = new TokenMask(vocabSize, anyTopKAllowed);
        if (anyTopKAllowed) {
            for (int i = 0; i < evaluated; i++) {
                if (candidateAllowed[i]) {
                    mask.allow(rankedCandidates[i]);
                }
            }
        } else {
            // Narrow the exact widening pass with the inexpensive piece-level automaton first.
            // Exact full-sequence decode remains the authority, but decoding every vocabulary item
            // through a native tokenizer at every structural boundary is prohibitively expensive.
            boolean[] approximatelyAllowed = cache.getAllowedTokens(
                    constraint, emittedText, vocabSize, pieceLookup);
            for (int tokenId : cache.getAllowedTokenIds(constraint, emittedText, vocabSize, pieceLookup)) {
                if (!terminals.contains(tokenId)
                        && isAllowedToken(
                        tokenId, approximatelyAllowed, specialsById, specials, pieceLookup)
                        && allowsDecodedCandidate(
                        tokenId, specialsById, pieceLookup, idToDecodedCandidate, specials)) {
                    mask.allow(tokenId);
                }
            }
            // Piece lookup can be a false negative for byte-level/token-boundary rewrites. Preserve
            // the exact decoder's widening guarantee when the fast candidate set finds nothing.
            if (mask.isEmpty()) {
                for (int tokenId = 0; tokenId < vocabSize; tokenId++) {
                    if (!terminals.contains(tokenId)
                            && allowsDecodedCandidate(
                            tokenId, specialsById, pieceLookup, idToDecodedCandidate, specials)) {
                        mask.allow(tokenId);
                    }
                }
            }
        }

        // Terminal semantics: an already complete constraint may stop, and a constraint-owned
        // terminal may itself be the exact transition that closes the envelope.
        for (Integer terminal : terminals) {
            if (terminal == null || terminal < 0 || terminal >= vocabSize) {
                continue;
            }
            mask.set(terminal, accepting
                    || allowsDecodedCandidate(
                    terminal, specialsById, pieceLookup, idToDecodedCandidate, specials));
        }
        return mask;
    }

    /**
     * Start the piece-level vocabulary scan of the CURRENT state (the one the next step masks
     * against) on the shared prefetch thread, so it overlaps the device forward pass. Skipped
     * when the next step would first narrow the constraint ({@link #enforceOutputBlockBudget}),
     * since that step masks against another automaton. {@code idToPiece} must be safe to call
     * from another thread (a {@link ConstraintPieceTable}).
     *
     * @param nextGeneratedTokenCount tokens generated before the next sampling step
     */
    public void prefetchAllowedTokens(int nextGeneratedTokenCount, int vocabSize, IntFunction<String> idToPiece) {
        if (!outputBlockClosureRequired && nextGeneratedTokenCount >= outputBlockClosureToken) {
            return;
        }
        cache.prefetch(constraint, emittedText, vocabSize, idToPiece);
    }

    private int evaluatedCandidates(int vocabSize, int[] rankedCandidates) {
        if (vocabSize <= 0) {
            throw new IllegalArgumentException("vocabSize must be positive; got: " + vocabSize);
        }
        if (rankedCandidates == null) {
            throw new IllegalArgumentException("rankedCandidates must not be null");
        }
        int evaluated = Math.min(rankedCandidates.length, candidateLimit(vocabSize));
        for (int i = 0; i < evaluated; i++) {
            int id = rankedCandidates[i];
            if (id < 0 || id >= vocabSize) {
                throw new IllegalArgumentException("ranked candidate " + id + " at rank " + i
                        + " is outside [0, " + vocabSize + ")");
            }
        }
        return evaluated;
    }

    // -------------------------------------------------------------------------
    // Host references over a logits array
    //
    // Rank the row on the host exactly as the device path ranks it (topKIndices: value desc, ties
    // to the lower id, NaN and -inf excluded), build the same TokenMask, and apply it on the
    // host (TokenMask#applyTo: allowed non-NaN columns keep their value, everything else -inf).
    // -------------------------------------------------------------------------

    /**
     * Applies the constraint mask to the raw logits array (host reference of
     * {@link #allowedTokens}). The input is not mutated; a new array is returned.
     *
     * <p>EOS is allowed only when the constraint is in an accepting state.</p>
     *
     * @param logits      1-D float array of shape [vocabSize], raw model output
     * @param eosTokenId  the end-of-sequence token ID; pass {@code -1} to disable
     *                    EOS gating
     * @param idToPiece   maps a token ID to its decoded string piece; may return
     *                    {@code null} for special / out-of-vocab tokens
     * @return a new {@code float[vocabSize]} with disallowed (and NaN) tokens set to
     *         {@link Float#NEGATIVE_INFINITY}
     */
    public float[] maskLogits(
            float[] logits,
            int eosTokenId,
            IntFunction<String> idToPiece) {
        Set<Integer> stopTokenIds = eosTokenId >= 0
                ? Collections.singleton(eosTokenId)
                : Collections.emptySet();
        return maskLogits(logits, stopTokenIds, idToPiece);
    }

    /**
     * Applies the constraint mask while gating every configured terminal token.
     *
     * <p>Models commonly expose multiple stop sentinels (for example both
     * {@code <|tool_call_end|>} and {@code <|im_end|>}). Treating only the primary EOS
     * specially lets another stop sentinel leak through while a quoted argument is still
     * open, because it is otherwise just another text piece to the automaton. All terminal
     * tokens are therefore suppressed until the constraint reaches an accepting state.</p>
     *
     * @param logits       raw vocabulary logits
     * @param stopTokenIds all tokens that terminate generation
     * @param idToPiece    token-ID to decoded-piece mapping
     * @return masked logits
     */
    public float[] maskLogits(
            float[] logits,
            Set<Integer> stopTokenIds,
            IntFunction<String> idToPiece) {
        return maskLogits(logits, stopTokenIds, Collections.emptySet(), idToPiece);
    }

    /**
     * Applies terminal gating and blocks tokenizer-declared special tokens unless
     * the active constraint explicitly owns that token at the current state.
     */
    public float[] maskLogits(
            float[] logits,
            Set<Integer> stopTokenIds,
            Set<Integer> specialTokenIds,
            IntFunction<String> idToPiece) {
        if (logits == null) {
            throw new IllegalArgumentException("logits must not be null");
        }
        TokenMask mask = allowedTokens(
                logits.length,
                topKIndices(logits, candidateLimit(logits.length)),
                stopTokenIds,
                specialTokenIds,
                idToPiece);
        return mask.applyTo(logits);
    }

    /**
     * Builds a constraint mask from the tokenizer's exact decode of the complete candidate
     * sequence (host reference of {@link #allowedTokensByDecodedCandidate}). Token-piece lookup
     * is deliberately approximate: for tokenizers with whitespace cleanup or byte-level
     * composition, {@code decode(prefix + token)} is not necessarily equal to
     * {@code decode(prefix) + decode(token)}. This method therefore checks the top-K candidates
     * using their exact sequence decodes and widens to the full vocabulary only when none is legal.
     *
     * @param logits raw vocabulary logits
     * @param stopTokenIds tokens that terminate generation
     * @param idToDecodedCandidate maps a token ID to the exact decode of prefix plus that token
     * @param specialPieces tokenizer control lexemes that must be owned by the constraint
     * @return a fresh exact mask, limited to legal top-K candidates when possible
     */
    public float[] maskLogitsByDecodedCandidate(
            float[] logits,
            Set<Integer> stopTokenIds,
            IntFunction<String> idToDecodedCandidate,
            List<String> specialPieces) {
        return maskLogitsByDecodedCandidate(
                logits,
                stopTokenIds,
                Collections.emptySet(),
                ignored -> null,
                idToDecodedCandidate,
                specialPieces);
    }

    /**
     * Exact candidate masking that retains tokenizer control-token identity.
     *
     * <p>A tokenizer may omit a control token from a full-sequence decode. Text-only validation
     * cannot distinguish that disappearance from a legitimate byte-boundary rewrite and can
     * accidentally reset the constraint state. Registered special-token IDs are therefore checked
     * against the constraint-owned protocol transition before their decoded text is considered.</p>
     */
    public float[] maskLogitsByDecodedCandidate(
            float[] logits,
            Set<Integer> stopTokenIds,
            Set<Integer> specialTokenIds,
            IntFunction<String> idToPiece,
            IntFunction<String> idToDecodedCandidate,
            List<String> specialPieces) {
        if (logits == null) {
            throw new IllegalArgumentException("logits must not be null");
        }
        TokenMask mask = allowedTokensByDecodedCandidate(
                logits.length,
                topKIndices(logits, candidateLimit(logits.length)),
                stopTokenIds,
                specialTokenIds,
                idToPiece,
                idToDecodedCandidate,
                specialPieces);
        return mask.applyTo(logits);
    }

    private boolean allowsDecodedCandidate(
            int tokenId,
            Set<Integer> specialTokenIds,
            IntFunction<String> idToPiece,
            IntFunction<String> idToDecodedCandidate,
            List<String> specialPieces) {
        if (specialTokenIds.contains(tokenId)) {
            return allowsSpecialToken(idToPiece.apply(tokenId));
        }
        return allowsDecodedText(idToDecodedCandidate.apply(tokenId), specialPieces);
    }

    private boolean isAllowedToken(
            int tokenId,
            boolean[] allowed,
            Set<Integer> specialTokenIds,
            List<String> specialPieces,
            IntFunction<String> idToPiece) {
        if (!allowed[tokenId]) {
            return false;
        }
        String piece = idToPiece.apply(tokenId);
        if (specialTokenIds.contains(tokenId)) {
            return constraint.allowsSpecialToken(emittedText, piece);
        }
        return !completesUnownedSpecialToken(emittedText, piece, specialPieces);
    }

    private static List<String> specialTokenPieces(
            Set<Integer> specialTokenIds,
            IntFunction<String> idToPiece) {
        if (specialTokenIds.isEmpty()) {
            return Collections.emptyList();
        }
        List<String> pieces = new ArrayList<>(specialTokenIds.size());
        for (Integer tokenId : specialTokenIds) {
            if (tokenId == null || tokenId < 0) {
                continue;
            }
            String piece = idToPiece.apply(tokenId);
            if (piece != null && !piece.isEmpty() && !pieces.contains(piece)) {
                pieces.add(piece);
            }
        }
        return pieces;
    }

    /**
     * Token-ID gating is insufficient when an ordinary-token sequence can spell the same control
     * lexeme. Reject the token that would complete such a lexeme unless the constraint owns that
     * exact protocol transition. This remains tokenizer-driven and does not hard-code model tokens.
     */
    private boolean completesUnownedSpecialToken(
            String currentText,
            String piece,
            List<String> specialPieces) {
        if (piece == null || piece.isEmpty() || specialPieces.isEmpty()) {
            return false;
        }
        String current = currentText == null ? "" : currentText;
        String candidate = current + piece;
        int boundary = current.length();
        for (String special : specialPieces) {
            int searchFrom = Math.max(0, boundary - special.length() + 1);
            int occurrence = candidate.indexOf(special, searchFrom);
            while (occurrence >= 0) {
                int end = occurrence + special.length();
                if (end > boundary
                        && !constraint.allowsSpecialToken(
                                candidate.substring(0, occurrence), special)) {
                    return true;
                }
                occurrence = candidate.indexOf(special, occurrence + 1);
            }
        }
        return false;
    }

    // -------------------------------------------------------------------------
    // State updates
    // -------------------------------------------------------------------------

    /**
     * Notifies the masker that a token was selected and emitted by the sampler.
     * Updates the internal accumulated-text state.
     *
     * <p>Must be called once per token, in order, before the next {@link #maskLogits}
     * call.</p>
     *
     * @param tokenId   the emitted token ID
     * @param idToPiece maps token ID to its decoded string piece
     */
    public void tokenEmitted(int tokenId, IntFunction<String> idToPiece) {
        String piece = idToPiece.apply(tokenId);
        if (piece != null && !piece.isEmpty()) {
            emittedText += piece;
        }
    }

    /**
     * Validates the exact text produced by decoding the complete candidate token sequence.
     * Singleton token decoding is only an efficient vocabulary approximation and is not
     * compositionally equivalent for every tokenizer.
     */
    public boolean allowsDecodedText(String decodedText, List<String> specialPieces) {
        if (decodedText == null || decodedText.isEmpty()) {
            return false;
        }
        boolean validContinuation;
        if (decodedText.startsWith(emittedText)) {
            String extension = decodedText.substring(emittedText.length());
            validContinuation = !extension.isEmpty()
                    && (constraint.canExtend(emittedText, extension)
                    || constraint.isAccepting(decodedText));
        } else {
            // Some tokenizers rewrite an earlier byte-level boundary when the next token is
            // decoded. In that case there is no stable suffix to validate incrementally. A
            // state-derived constraint cannot validate the whole decode as one giant extension
            // from the empty state: it must observe each protocol transition in order.
            validContinuation = isValidDecodedPrefixFromInitialState(decodedText);
        }
        if (!validContinuation) {
            return false;
        }
        List<String> specials = specialPieces == null
                ? Collections.emptyList() : specialPieces;
        for (String special : specials) {
            if (special == null || special.isEmpty()) {
                continue;
            }
            int occurrence = decodedText.indexOf(special);
            while (occurrence >= 0) {
                if (!constraint.allowsSpecialToken(
                        decodedText.substring(0, occurrence), special)) {
                    return false;
                }
                occurrence = decodedText.indexOf(special, occurrence + 1);
            }
        }
        return true;
    }

    private boolean isValidDecodedPrefixFromInitialState(String decodedText) {
        StringBuilder prefix = new StringBuilder(decodedText.length());
        for (int offset = 0; offset < decodedText.length();) {
            int codePoint = decodedText.codePointAt(offset);
            String piece = new String(Character.toChars(codePoint));
            if (!constraint.canExtend(prefix.toString(), piece)) {
                return false;
            }
            prefix.append(piece);
            offset += Character.charCount(codePoint);
        }
        return true;
    }

    /** Replaces approximate per-token state with the tokenizer's exact sequence decode. */
    public void decodedTextEmitted(String decodedText) {
        if (decodedText == null) {
            throw new IllegalArgumentException("decodedText must not be null");
        }
        emittedText = decodedText;
    }

    /** Returns whether a tokenizer-declared control token is owned at the current protocol state. */
    public boolean allowsSpecialToken(String piece) {
        return piece != null
                && !piece.isEmpty()
                && constraint.allowsSpecialToken(emittedText, piece)
                && constraint.canExtend(emittedText, piece);
    }

    /** Advances the exact state through a constraint-owned tokenizer control token. */
    public void specialTokenEmitted(String piece) {
        if (!allowsSpecialToken(piece)) {
            throw new IllegalArgumentException(
                    "Special token is not allowed at the current constraint state: " + piece);
        }
        emittedText += piece;
    }

    // -------------------------------------------------------------------------
    // Accessors
    // -------------------------------------------------------------------------

    /**
     * Returns the accumulated text emitted so far.
     *
     * @return the text generated under this constraint
     */
    public String getEmittedText() {
        return emittedText;
    }

    /**
     * Returns {@code true} if the constraint is in an accepting (complete) state for
     * the current emitted text — i.e., a structurally valid output has been produced.
     *
     * @return {@code true} if the constraint is satisfied
     */
    public boolean isComplete() {
        return constraint.isAccepting(emittedText);
    }

    /**
     * Returns the underlying constraint.
     *
     * @return the active {@link TextConstraint}
     */
    public TextConstraint getConstraint() {
        return constraint;
    }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    /**
     * The ranked candidate ids of a host logit row, in the SAME order the device ranking
     * ({@code top_k}, sorted) produces once its NaN entries are dropped: larger value first,
     * equal values by LOWER index. NaN and -inf columns are never candidates, so the result
     * holds {@code min(k, #columns that are neither NaN nor -inf)} ids.
     *
     * @param values the full logit array
     * @param k      maximum number of ids to return
     * @return the ranked ids (length &lt;= k)
     */
    static int[] topKIndices(float[] values, int k) {
        if (values == null) {
            throw new IllegalArgumentException("values must not be null");
        }
        int limit = Math.max(0, Math.min(k, values.length));
        int[] indices = new int[limit];
        float[] topValues = new float[limit];
        int count = 0;
        for (int i = 0; i < values.length && limit > 0; i++) {
            float v = values[i];
            if (Float.isNaN(v) || v == Float.NEGATIVE_INFINITY) {
                continue;
            }
            // Ascending index scan: an equal value already held ranks first (lower index), so
            // the new entry goes after every held value >= v.
            if (count == limit && !(v > topValues[limit - 1])) {
                continue;
            }
            int lo = 0;
            int hi = count;
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                if (topValues[mid] >= v) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            int last = count < limit ? count : limit - 1;
            System.arraycopy(indices, lo, indices, lo + 1, last - lo);
            System.arraycopy(topValues, lo, topValues, lo + 1, last - lo);
            indices[lo] = i;
            topValues[lo] = v;
            if (count < limit) {
                count++;
            }
        }
        return count == limit ? indices : Arrays.copyOf(indices, count);
    }
}
