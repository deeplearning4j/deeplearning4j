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

package org.eclipse.deeplearning4j.llm.generation.speculative;

import java.util.ArrayList;
import java.util.List;
import lombok.AllArgsConstructor;
import lombok.Getter;
import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.linalg.api.buffer.DataType;

/**
 * N-gram based speculative token predictor for autoregressive decoding.
 *
 * <p>Instead of requiring a separate draft model, this speculator uses n-gram
 * matching on the already-generated token sequence to predict future tokens.
 * This works well for structured/repetitive outputs like DocTags, HTML, JSON,
 * code, and other formats where patterns recur.</p>
 *
 * <p>Algorithm:</p>
 * <ol>
 *   <li>Look at the last {@code ngramSize} tokens in the generated sequence</li>
 *   <li>Search for that n-gram pattern earlier in the sequence</li>
 *   <li>If found, propose the next {@code maxSpeculativeTokens} tokens that
 *       followed that pattern as speculative candidates</li>
 *   <li>The caller verifies these against the full model in a single forward pass</li>
 * </ol>
 *
 * <p>Example: if the generated sequence contains "... &lt;text&gt; Hello &lt;/text&gt; &lt;text&gt; ..."
 * and the last 2 tokens are "&lt;text&gt;", the speculator finds the earlier occurrence
 * and proposes "Hello &lt;/text&gt;" as speculative tokens.</p>
 *
 * @author Eclipse Deeplearning4j Contributors
 */
@Getter
public class NgramSpeculator {

    /** Strata v0.2.47 E9 ({@code 11bc601358}): wide lossless suffix-copy verification ceiling. */
    public static final int DEFAULT_WIDE_MAX_TOKENS = 32;
    /** Minimum longest-suffix match length before ramping into wide copy-burst mode. */
    public static final int DEFAULT_WIDE_MIN_MATCH_LEN = 6;
    /** Maximum suffix length scanned when probing for verbatim prompt/code copy bursts. */
    private static final int MAX_SUFFIX_PROBE_LEN = 32;

    private final int ngramSize;
    private final int maxSpeculativeTokens;
    private final boolean wideSuffixCopyEnabled;
    private final int wideMaxTokens;
    private final int wideMinMatchLen;

    /** Adaptive burst window state (updated via {@link #recordOutcome(int, int)}). */
    private int currentAdaptiveMaxTokens;
    private int consecutiveHighAcceptRounds;

    /**
     * Create an n-gram speculator.
     *
     * @param ngramSize size of the n-gram to match (typically 2-4)
     * @param maxSpeculativeTokens maximum number of tokens to speculate (typically 3-8)
     */
    public NgramSpeculator(int ngramSize, int maxSpeculativeTokens) {
        this(ngramSize, maxSpeculativeTokens, false, maxSpeculativeTokens, DEFAULT_WIDE_MIN_MATCH_LEN);
    }

    /**
     * Create an n-gram speculator with optional wide lossless suffix-copy verification up to {@code wideMaxTokens}
     * (Strata v0.2.47 E9: {@code 11bc601358}, {@code 965ae966b8}, {@code b25b8b5c56}).
     */
    public NgramSpeculator(int ngramSize, int maxSpeculativeTokens,
                           boolean wideSuffixCopyEnabled, int wideMaxTokens, int wideMinMatchLen) {
        if (ngramSize < 1) throw new IllegalArgumentException("ngramSize must be >= 1, got " + ngramSize);
        if (maxSpeculativeTokens < 1) throw new IllegalArgumentException("maxSpeculativeTokens must be >= 1, got " + maxSpeculativeTokens);
        this.ngramSize = ngramSize;
        this.maxSpeculativeTokens = maxSpeculativeTokens;
        this.wideSuffixCopyEnabled = wideSuffixCopyEnabled;
        this.wideMaxTokens = Math.max(maxSpeculativeTokens, Math.min(DEFAULT_WIDE_MAX_TOKENS, wideMaxTokens));
        this.wideMinMatchLen = Math.max(ngramSize, wideMinMatchLen);
        this.currentAdaptiveMaxTokens = maxSpeculativeTokens;
        this.consecutiveHighAcceptRounds = 0;
    }

    /**
     * Factory for wide lossless suffix-copy mode (ramping dynamically from {@code baseMaxTokens} up to
     * {@code wideMaxTokens <= 32} on long suffix matches and high acceptance streaks).
     */
    public static NgramSpeculator withWideSuffixCopy(int ngramSize, int baseMaxTokens, int wideMaxTokens) {
        int clampedBase = Math.max(1, baseMaxTokens);
        int clampedWide = Math.max(clampedBase, Math.min(DEFAULT_WIDE_MAX_TOKENS, wideMaxTokens));
        return new NgramSpeculator(ngramSize, clampedBase, true, clampedWide, DEFAULT_WIDE_MIN_MATCH_LEN);
    }

    /**
     * Create a speculator with default settings (n=3, k=5).
     */
    public NgramSpeculator() {
        this(3, 5);
    }

    /**
     * Feed back the verification outcome of the previous speculative round so wide suffix-copy
     * mode ramps up to {@code wideMaxTokens} during verbatim edit/copy bursts and snaps back
     * immediately on low acceptance (Strata v0.2.47 E9 hysteresis).
     */
    public void recordOutcome(int proposed, int accepted) {
        if (!wideSuffixCopyEnabled || proposed <= 0) {
            return;
        }
        double ratio = (double) accepted / (double) proposed;
        if (accepted >= Math.max(3, (int) Math.ceil(proposed * 0.75))) {
            consecutiveHighAcceptRounds++;
            int stepUp = consecutiveHighAcceptRounds >= 2
                    ? wideMaxTokens
                    : Math.min(wideMaxTokens, Math.max(16, currentAdaptiveMaxTokens * 2));
            currentAdaptiveMaxTokens = Math.min(wideMaxTokens, Math.max(currentAdaptiveMaxTokens, stepUp));
        } else if (ratio < 0.4) {
            consecutiveHighAcceptRounds = 0;
            currentAdaptiveMaxTokens = maxSpeculativeTokens;
        } else {
            consecutiveHighAcceptRounds = 0;
            currentAdaptiveMaxTokens = Math.max(maxSpeculativeTokens, currentAdaptiveMaxTokens / 2);
        }
    }

    /**
     * Speculate the next tokens based on n-gram / longest-suffix matching in the generated sequence.
     *
     * <p>When wide suffix-copy mode is disabled, matches the most recent {@code ngramSize}-gram and
     * proposes up to {@code maxSpeculativeTokens}. When wide suffix-copy mode is enabled, locates the
     * longest matching suffix ({@code >= ngramSize}) and expands proposals up to {@code wideMaxTokens}
     * (up to 32 tokens) when the match length reaches {@code wideMinMatchLen} or acceptance hysteresis
     * is elevated.</p>
     *
     * @param generatedTokens the full sequence of tokens generated so far
     * @return speculative token IDs (may be empty if no n-gram match found)
     */
    public int[] speculate(List<Integer> generatedTokens) {
        if (wideSuffixCopyEnabled) {
            return speculateAdaptive(generatedTokens, wideMaxTokens);
        }
        return speculateFixed(generatedTokens, maxSpeculativeTokens);
    }

    /**
     * Speculate next tokens with literal n-gram lookup first, falling back to a JSON-escaped
     * prompt n-gram scanner when inside an open JSON string value (llama.cpp PR #36404).
     *
     * <p>Escaped newlines ({@code \n}) and quotes ({@code \"}) inside tool-call JSON payloads
     * shift BPE token boundaries and cause literal token-ID lookups to miss throughout copied
     * source files. On a literal miss, this fallback checks whether the tail is inside an open
     * JSON string value, unescapes the trailing anchor, locates the longest matching suffix in
     * the decoded prompt prefix, JSON-escapes the continuation, and re-tokenizes it.</p>
     *
     * @param generatedTokens full token sequence (prompt + generated output so far)
     * @param tokenizer optional tokenizer used only on a literal miss (if null, literal-only)
     * @return speculative token IDs (empty if neither literal nor JSON-escaped fallback matches)
     */
    public int[] speculate(List<Integer> generatedTokens, Tokenizer tokenizer) {
        int[] literal = speculate(generatedTokens);
        if (literal.length > 0 || tokenizer == null || generatedTokens == null) {
            return literal;
        }
        int budget = wideSuffixCopyEnabled
                ? Math.max(currentAdaptiveMaxTokens, maxSpeculativeTokens)
                : maxSpeculativeTokens;
        return speculateJsonEscapedFallback(generatedTokens, tokenizer, budget);
    }

    /**
     * Per-sequence JSON-escaped prompt n-gram fallback (llama.cpp PR #36404).
     * Package/public entry point so callers and unit tests can verify escaped tool-call recovery directly.
     */
    public int[] speculateJsonEscapedFallback(List<Integer> generatedTokens, Tokenizer tokenizer, int maxWindow) {
        if (generatedTokens == null || tokenizer == null || maxWindow <= 0) {
            return new int[0];
        }
        int seqLen = generatedTokens.size();
        if (seqLen < Math.max(ngramSize + 2, 6)) {
            return new int[0];
        }

        int tailTokenCount = Math.min(128, seqLen);
        int tailStartIdx = seqLen - tailTokenCount;
        int[] tailIds = new int[tailTokenCount];
        for (int i = 0; i < tailTokenCount; i++) {
            tailIds[i] = generatedTokens.get(tailStartIdx + i);
        }
        String tailText = tokenizer.decode(tailIds, false);
        if (tailText == null || tailText.isEmpty()) {
            return new int[0];
        }

        int openQuotePos = findOpenJsonStringValueStart(tailText);
        if (openQuotePos < 0 || openQuotePos + 1 >= tailText.length()) {
            return new int[0];
        }

        String rawInsideString = tailText.substring(openQuotePos + 1);
        // Only engage fallback when escaped sequences are present or we are deep inside a JSON string value.
        if (rawInsideString.indexOf('\\') < 0 && rawInsideString.length() < 16) {
            return new int[0];
        }

        // If the tail ends on an incomplete trailing escape (odd count of trailing backslashes), skip fallback this step.
        if (hasIncompleteTrailingEscape(rawInsideString)) {
            return new int[0];
        }

        String unescapedTail = unescapeJsonStringFragment(rawInsideString);
        if (unescapedTail.length() < 10) {
            return new int[0];
        }

        // Decode the full sequence text and search strictly before the current open JSON string start.
        int[] allIds = new int[seqLen];
        for (int i = 0; i < seqLen; i++) {
            allIds[i] = generatedTokens.get(i);
        }
        String fullText = tokenizer.decode(allIds, false);
        if (fullText == null || fullText.length() <= rawInsideString.length() + 4) {
            return new int[0];
        }
        int searchLimit = fullText.length() - rawInsideString.length() - 1;
        if (searchLimit < 10) {
            return new int[0];
        }
        String haystack = fullText.substring(0, searchLimit);

        // Probe longest suffix of unescapedTail (up to 160 chars, down to 10 chars) from most recent match.
        int maxProbe = Math.min(160, unescapedTail.length());
        int minProbe = Math.min(10, maxProbe);
        int matchedEndInHaystack = -1;
        int matchedChars = 0;

        // Fast anchor check on the last minProbe characters, then expand backward to maximize match length.
        String anchor = unescapedTail.substring(unescapedTail.length() - minProbe);
        int searchFrom = haystack.length() - minProbe;
        while (searchFrom >= 0) {
            int pos = haystack.lastIndexOf(anchor, searchFrom);
            if (pos < 0) {
                break;
            }
            int endInHaystack = pos + minProbe;
            int len = minProbe;
            while (len < maxProbe
                    && (pos - (len - minProbe) - 1) >= 0
                    && haystack.charAt(pos - (len - minProbe) - 1)
                            == unescapedTail.charAt(unescapedTail.length() - len - 1)) {
                len++;
            }
            if (endInHaystack < haystack.length() && len > matchedChars) {
                matchedChars = len;
                matchedEndInHaystack = endInHaystack;
                if (matchedChars >= maxProbe) {
                    break;
                }
            }
            searchFrom = pos - 1;
        }

        if (matchedEndInHaystack < 0 || matchedEndInHaystack >= haystack.length()) {
            return new int[0];
        }

        int effectiveCap = Math.min(Math.max(1, maxWindow), wideSuffixCopyEnabled ? wideMaxTokens : maxSpeculativeTokens);
        if (wideSuffixCopyEnabled && matchedChars >= 24) {
            effectiveCap = Math.min(wideMaxTokens, Math.max(effectiveCap, Math.min(wideMaxTokens, matchedChars / 2)));
        }

        int maxContChars = Math.min(512, effectiveCap * 16);
        int contEnd = Math.min(haystack.length(), matchedEndInHaystack + maxContChars);
        String rawContinuation = haystack.substring(matchedEndInHaystack, contEnd);
        if (rawContinuation.isEmpty()) {
            return new int[0];
        }

        String escapedContinuation = escapeJsonStringContent(rawContinuation);
        Encoding encoded = tokenizer.encode(escapedContinuation, false);
        if (encoded == null || encoded.getIds() == null || encoded.getIds().length == 0) {
            return new int[0];
        }
        int[] ids = encoded.getIds();
        int count = Math.min(effectiveCap, ids.length);
        if (count == ids.length) {
            return ids;
        }
        int[] truncated = new int[count];
        System.arraycopy(ids, 0, truncated, 0, count);
        return truncated;
    }

    /**
     * Returns the index of the opening {@code "} of an unclosed JSON object string value in {@code text},
     * or {@code -1} if {@code text} does not end inside an open JSON string value.
     */
    static int findOpenJsonStringValueStart(String text) {
        boolean inString = false;
        boolean escaped = false;
        int lastOpenQuote = -1;
        int lastNonWsBeforeOpenQuote = -1;
        int lastNonWs = -1;

        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (inString) {
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    inString = false;
                    lastOpenQuote = -1;
                    lastNonWs = '"';
                }
            } else {
                if (c == '"') {
                    inString = true;
                    lastOpenQuote = i;
                    lastNonWsBeforeOpenQuote = lastNonWs;
                } else if (!Character.isWhitespace(c)) {
                    lastNonWs = c;
                }
            }
        }
        if (!inString || lastOpenQuote < 0) {
            return -1;
        }
        // Require JSON value context (preceded by ':' for object value or ','/'[' for string array value).
        return (lastNonWsBeforeOpenQuote == ':' || lastNonWsBeforeOpenQuote == ',' || lastNonWsBeforeOpenQuote == '[')
                ? lastOpenQuote
                : -1;
    }

    static boolean hasIncompleteTrailingEscape(String s) {
        int bs = 0;
        for (int i = s.length() - 1; i >= 0 && s.charAt(i) == '\\'; i--) {
            bs++;
        }
        if ((bs & 1) == 1) {
            return true;
        }
        // Also detect truncated unicode escape (backslash-u-XXXX) at the very end.
        int uIdx = s.lastIndexOf("\\u");
        return uIdx >= 0 && (s.length() - uIdx) < 6;
    }

    static String unescapeJsonStringFragment(String escaped) {
        StringBuilder sb = new StringBuilder(escaped.length());
        for (int i = 0; i < escaped.length(); i++) {
            char c = escaped.charAt(i);
            if (c == '\\' && i + 1 < escaped.length()) {
                char next = escaped.charAt(++i);
                switch (next) {
                    case 'n': sb.append('\n'); break;
                    case 'r': sb.append('\r'); break;
                    case 't': sb.append('\t'); break;
                    case '"': sb.append('"'); break;
                    case '\\': sb.append('\\'); break;
                    case '/': sb.append('/'); break;
                    case 'b': sb.append('\b'); break;
                    case 'f': sb.append('\f'); break;
                    case 'u':
                        if (i + 4 < escaped.length()) {
                            try {
                                int cp = Integer.parseInt(escaped.substring(i + 1, i + 5), 16);
                                sb.append((char) cp);
                                i += 4;
                            } catch (NumberFormatException ignored) {
                                sb.append("\\u");
                            }
                        } else {
                            sb.append("\\u");
                        }
                        break;
                    default:
                        sb.append('\\').append(next);
                        break;
                }
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    static String escapeJsonStringContent(String raw) {
        StringBuilder sb = new StringBuilder(raw.length() + 16);
        for (int i = 0; i < raw.length(); i++) {
            char c = raw.charAt(i);
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                case '\b': sb.append("\\b"); break;
                case '\f': sb.append("\\f"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                    break;
            }
        }
        return sb.toString();
    }

    /**
     * Longest-suffix adaptive speculative proposal capped by {@code maxWindow} (up to 32 tokens).
     */
    public int[] speculateAdaptive(List<Integer> generatedTokens, int maxWindow) {
        int seqLen = generatedTokens.size();
        if (seqLen < ngramSize || maxWindow <= 0) {
            return new int[0];
        }
        int effectiveCap = Math.min(Math.max(1, maxWindow), wideSuffixCopyEnabled ? wideMaxTokens : maxSpeculativeTokens);
        int lastTok = generatedTokens.get(seqLen - 1);

        int bestPos = -1;
        int bestMatchLen = 0;

        for (int endPos = seqLen - 2; endPos >= ngramSize - 1; endPos--) {
            if (generatedTokens.get(endPos) != lastTok) {
                continue;
            }
            int maxPossible = Math.min(MAX_SUFFIX_PROBE_LEN, endPos + 1);
            int matchLen = 1;
            while (matchLen < maxPossible
                    && generatedTokens.get(endPos - matchLen).equals(generatedTokens.get(seqLen - 1 - matchLen))) {
                matchLen++;
            }
            if (matchLen < ngramSize) {
                continue;
            }
            int proposalStart = endPos + 1;
            int tailStart = seqLen - matchLen;
            int available = tailStart - proposalStart;
            if (available <= 0) {
                continue;
            }
            if (matchLen > bestMatchLen) {
                bestMatchLen = matchLen;
                bestPos = proposalStart;
                if (bestMatchLen >= MAX_SUFFIX_PROBE_LEN) {
                    break;
                }
            }
        }

        if (bestPos < 0) {
            return new int[0];
        }

        int targetBudget = currentAdaptiveMaxTokens;
        if (wideSuffixCopyEnabled && bestMatchLen >= wideMinMatchLen) {
            int matchScaled = Math.min(wideMaxTokens, Math.max(16, bestMatchLen * 2));
            targetBudget = Math.max(targetBudget, matchScaled);
        }
        int maxAllowed = Math.min(effectiveCap, targetBudget);
        int available = (seqLen - bestMatchLen) - bestPos;
        int numProposed = Math.min(available, maxAllowed);
        if (numProposed <= 0) {
            return new int[0];
        }
        int[] proposed = new int[numProposed];
        for (int i = 0; i < numProposed; i++) {
            proposed[i] = generatedTokens.get(bestPos + i);
        }
        return proposed;
    }

    private int[] speculateFixed(List<Integer> generatedTokens, int maxTokens) {
        int seqLen = generatedTokens.size();
        if (seqLen < ngramSize) {
            return new int[0];
        }

        // Extract the n-gram to search for (last ngramSize tokens)
        int[] needle = new int[ngramSize];
        for (int i = 0; i < ngramSize; i++) {
            needle[i] = generatedTokens.get(seqLen - ngramSize + i);
        }

        // Search backwards for the most recent occurrence (excluding the current one)
        int searchEnd = seqLen - ngramSize;
        for (int pos = searchEnd - 1; pos >= 0; pos--) {
            boolean match = true;
            for (int j = 0; j < ngramSize; j++) {
                if (generatedTokens.get(pos + j) != needle[j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                // Found a match at position pos. Propose tokens starting at pos + ngramSize.
                int proposalStart = pos + ngramSize;
                int available = seqLen - proposalStart;
                // Don't include the current tail (that's what we're trying to predict beyond)
                available = Math.min(available, searchEnd - proposalStart);
                int numProposed = Math.min(available, maxTokens);
                if (numProposed <= 0) continue; // Match was too close to end, try earlier

                int[] proposed = new int[numProposed];
                for (int i = 0; i < numProposed; i++) {
                    proposed[i] = generatedTokens.get(proposalStart + i);
                }
                return proposed;
            }
        }

        return new int[0]; // No match found
    }

    /**
     * Speculate tokens for multiple sequences in a batch.
     *
     * <p>Returns the speculative tokens for each sequence. If a sequence has no
     * n-gram match, its entry will be empty. Only returns speculative tokens
     * up to the minimum length across all active (non-empty) sequences, so
     * the batch can be processed uniformly.</p>
     *
     * @param batchGeneratedTokens list of token lists, one per batch sequence
     * @param finished which sequences are already finished (skip speculation)
     * @return speculative tokens per sequence (may be empty arrays), and a common
     *         speculation length (0 if no speculation possible)
     */
    public SpeculationResult speculateBatch(List<List<Integer>> batchGeneratedTokens, boolean[] finished) {
        int batchSize = batchGeneratedTokens.size();
        int[][] perSequenceSpeculation = new int[batchSize][];
        int minLen = Integer.MAX_VALUE;
        int numSpeculating = 0;

        for (int i = 0; i < batchSize; i++) {
            if (finished[i]) {
                perSequenceSpeculation[i] = new int[0];
                continue;
            }
            perSequenceSpeculation[i] = speculate(batchGeneratedTokens.get(i));
            if (perSequenceSpeculation[i].length > 0) {
                minLen = Math.min(minLen, perSequenceSpeculation[i].length);
                numSpeculating++;
            }
        }

        // If not all active sequences can speculate, don't speculate at all
        // (batched verification requires all sequences to have the same length)
        int activeCount = 0;
        for (int i = 0; i < batchSize; i++) {
            if (!finished[i]) activeCount++;
        }

        if (numSpeculating < activeCount || minLen == Integer.MAX_VALUE) {
            // Can't speculate uniformly — fall back to normal decode
            return new SpeculationResult(new int[batchSize][], 0);
        }

        // Truncate all to common length
        int[][] truncated = new int[batchSize][];
        for (int i = 0; i < batchSize; i++) {
            if (finished[i] || perSequenceSpeculation[i].length == 0) {
                truncated[i] = new int[0];
            } else {
                truncated[i] = new int[minLen];
                System.arraycopy(perSequenceSpeculation[i], 0, truncated[i], 0, minLen);
            }
        }

        return new SpeculationResult(truncated, minLen);
    }

    /**
     * Verify speculative tokens against the model's actual logits.
     *
     * <p>Given logits from a verification forward pass (which processed the
     * original token + K speculative tokens), check how many speculative tokens
     * match what the model would have actually produced via greedy decoding.</p>
     *
     * <p>The logits shape is [seqLen, vocabSize] where seqLen = 1 + K.
     * Position 0 corresponds to the real next token (model's prediction for the
     * position where speculation started). Positions 1..K are the model's
     * predictions conditioned on seeing the speculative tokens.</p>
     *
     * @param speculativeTokens the K proposed tokens
     * @param logitsPerPosition logits for each position, shape [1+K, vocabSize].
     *        Position i has logits for the token AFTER seeing tokens 0..i-1.
     * @return number of accepted speculative tokens (0 to K). The token at
     *         position {@code accepted} in logitsPerPosition is the correct
     *         next token to use (either the last accepted speculation or the
     *         model's correction).
     */
    public static int verifySpeculation(int[] speculativeTokens, float[][] logitsPerPosition) {
        return verifySpeculation(speculativeTokens, logitsPerPosition, DataType.FLOAT);
    }

    /**
     * {@link #verifySpeculation(int[], float[][])} for rows read from a {@code logitsType} buffer.
     * Selection follows the native {@code token_sample} greedy contract
     * ({@link SampledTokenContract#greedyArgmax}): a row whose columns are all masked yields the
     * no-candidate id {@code V}, which never equals a proposed token, so acceptance stops there.
     */
    public static int verifySpeculation(int[] speculativeTokens, float[][] logitsPerPosition,
                                        DataType logitsType) {
        // Position 0 logits predict what the model thinks the next token should be.
        // If it matches speculativeTokens[0], accept and check position 1, etc.
        int accepted = 0;
        for (int i = 0; i < speculativeTokens.length; i++) {
            int modelToken = SampledTokenContract.greedyArgmax(logitsPerPosition[i], logitsType);

            if (modelToken == speculativeTokens[i]) {
                accepted++;
            } else {
                break; // First mismatch — reject from here
            }
        }
        return accepted;
    }

    /**
     * Get the correct next token from verification logits.
     *
     * <p>After verification accepts M tokens, the correct "bonus" token is the
     * argmax of logitsPerPosition[M] (the model's prediction at the position
     * right after the last accepted token).</p>
     *
     * @param logitsAtPosition logits at the correction position
     * @return the correct next token ID, or {@code logitsAtPosition.length} (the no-candidate
     *         id {@code V}) when every logit is masked - pass it through
     *         {@link SampledTokenContract#requireCandidate} before use
     */
    public static int getCorrectionToken(float[] logitsAtPosition) {
        return getCorrectionToken(logitsAtPosition, DataType.FLOAT);
    }

    /**
     * {@link #getCorrectionToken(float[])} for a row read from a {@code logitsType} buffer
     * (selects the dtype mask sentinel).
     */
    public static int getCorrectionToken(float[] logitsAtPosition, DataType logitsType) {
        return SampledTokenContract.greedyArgmax(logitsAtPosition, logitsType);
    }

    /**
     * Result of batch speculation: per-sequence speculative tokens and common length.
     */
    @Getter
    @AllArgsConstructor
    public static class SpeculationResult {
        private final int[][] perSequenceTokens;
        private final int commonLength;

        public boolean hasSpeculation() { return commonLength > 0; }
    }
}
