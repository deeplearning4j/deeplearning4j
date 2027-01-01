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

import lombok.Getter;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Degenerate-loop ("thinking trap") detector for unattended continuation and reasoning streams.
 *
 * <p>Supports two complementary layers:</p>
 * <ol>
 *   <li><b>Exact periodic-tail guard</b> ({@link #isDegenerate(List)}): checks whether the tail of
 *       the accumulated token sequence repeats a cycle of length {@code 1..repeatNgram} at least
 *       {@code maxRepeats} times.</li>
 *   <li><b>O(1) bounded 5-gram thinking-loop watch</b> ({@link ThinkingLoopWatch}, ported from
 *       Basalt PRs #5028 &amp; #4999): tracks single-token runs, periodic short-phrase loops up to
 *       64 tokens, and bounded 5-gram novelty stagnation ({@code window = max(512, 3 * limit)},
 *       {@code history = 4 * window}, 92% repeated 5-gram trigger) in strict O(1) time and O(1)
 *       memory per token. Catches non-periodic shuffled-phrase loops and long verbatim monologue
 *       loops with near-zero false positives on structured JSON, Markdown, and dense math. When
 *       {@code thinkCloseTokenIds} are configured, {@link GenerationPipeline.GenerationSession#continueToCompletion}
 *       can gracefully close {@code </think>} so the model emits its answer instead of hard-aborting.</li>
 * </ol>
 *
 * <p><strong>Scope:</strong> applied only by {@code continueToCompletion} and explicit streaming
 * callers — never inside the numerically-pure {@code generate} / {@code continueGeneration}
 * primitives, so it cannot perturb the "continue == single-shot" contract.</p>
 */
@Getter
public final class RepetitionGuard {

    /** Default thinking-loop token threshold (matches Basalt --thinking-loop-tokens). 0 disables. */
    public static final int DEFAULT_THINKING_LOOP_TOKENS = 256;
    /** Default n-gram width for novelty-stagnation detection. */
    public static final int DEFAULT_NGRAM_SIZE = 5;
    /** Trailing-window repeated 5-gram fraction required to trip stagnation detection. */
    public static final double DEFAULT_REPEAT_RATIO_THRESHOLD = 0.92;
    /** Maximum short-phrase period checked by the back-to-back phrase loop detector. */
    public static final int MAX_PHRASE_PERIOD = 64;
    /** Minimum consecutive repeats required for a periodic short-phrase loop. */
    public static final int MIN_PHRASE_REPEATS = 8;

    private final boolean enabled;
    /** Maximum cycle length (n-gram size) to test for in exact-tail mode, inclusive. */
    private final int repeatNgram;
    /** Number of consecutive repeats of a cycle that trips exact-tail mode. */
    private final int maxRepeats;
    /** Token threshold for the O(1) thinking-loop watch; 0 disables the thinking-loop watch. */
    private final int thinkingLoopTokens;
    /** Trailing-window repeated 5-gram threshold in (0, 1]. */
    private final double repeatRatioThreshold;
    /** Optional token sequence marking reasoning entry (e.g. {@code <think>}). */
    private final int[] thinkOpenTokenIds;
    /** Optional token sequence injected to close reasoning gracefully (e.g. {@code </think>}). */
    private final int[] thinkCloseTokenIds;
    /** Whether generation begins already inside a prompt-prefilled reasoning block. */
    private final boolean startsInReasoning;

    public RepetitionGuard(boolean enabled, int repeatNgram, int maxRepeats) {
        this(enabled, repeatNgram, maxRepeats, 0, DEFAULT_REPEAT_RATIO_THRESHOLD, null, null, false);
    }

    public RepetitionGuard(boolean enabled, int repeatNgram, int maxRepeats,
                           int thinkingLoopTokens, double repeatRatioThreshold,
                           int[] thinkOpenTokenIds, int[] thinkCloseTokenIds,
                           boolean startsInReasoning) {
        this.enabled = enabled;
        this.repeatNgram = Math.max(1, repeatNgram);
        this.maxRepeats = Math.max(2, maxRepeats);
        this.thinkingLoopTokens = Math.max(0, thinkingLoopTokens);
        this.repeatRatioThreshold = (repeatRatioThreshold > 0.0 && repeatRatioThreshold <= 1.0)
                ? repeatRatioThreshold : DEFAULT_REPEAT_RATIO_THRESHOLD;
        this.thinkOpenTokenIds = copyOrNull(thinkOpenTokenIds);
        this.thinkCloseTokenIds = copyOrNull(thinkCloseTokenIds);
        this.startsInReasoning = startsInReasoning;
    }

    private static int[] copyOrNull(int[] arr) {
        return (arr == null || arr.length == 0) ? null : arr.clone();
    }

    /**
     * Default guard, enabled. Catches exact cycles of length 1..4 repeated at least 3 times.
     */
    public static RepetitionGuard defaultOn() {
        return new RepetitionGuard(true, 4, 3);
    }

    /**
     * Guard with both exact-tail protection and the O(1) bounded 5-gram thinking-loop watch.
     */
    public static RepetitionGuard withThinkingLoopGuard(int thinkingLoopTokens) {
        return new RepetitionGuard(true, 4, 3, thinkingLoopTokens, DEFAULT_REPEAT_RATIO_THRESHOLD, null, null, false);
    }

    /**
     * Guard with the O(1) bounded 5-gram thinking-loop watch and graceful {@code </think>} wrap-up.
     */
    public static RepetitionGuard withGracefulThinkWrapUp(int thinkingLoopTokens,
                                                          int[] thinkOpenTokenIds,
                                                          int[] thinkCloseTokenIds,
                                                          boolean startsInReasoning) {
        return new RepetitionGuard(true, 4, 3, thinkingLoopTokens, DEFAULT_REPEAT_RATIO_THRESHOLD,
                thinkOpenTokenIds, thinkCloseTokenIds, startsInReasoning);
    }

    /** A disabled guard — {@link #isDegenerate(List)} always returns {@code false}. */
    public static RepetitionGuard disabled() {
        return new RepetitionGuard(false, 0, 0, 0, DEFAULT_REPEAT_RATIO_THRESHOLD, null, null, false);
    }

    /** Whether the O(1) 5-gram thinking-loop watch is enabled on this guard. */
    public boolean isThinkingLoopWatchEnabled() {
        return enabled && thinkingLoopTokens > 0;
    }

    /** Whether graceful {@code </think>} wrap-up tokens are configured. */
    public boolean hasGracefulThinkWrapUp() {
        return isThinkingLoopWatchEnabled() && thinkCloseTokenIds != null && thinkCloseTokenIds.length > 0;
    }

    public int[] getThinkOpenTokenIds() {
        return copyOrNull(thinkOpenTokenIds);
    }

    public int[] getThinkCloseTokenIds() {
        return copyOrNull(thinkCloseTokenIds);
    }

    /** Create a fresh O(1) streaming thinking-loop watch configured from this guard. */
    public ThinkingLoopWatch newThinkingLoopWatch() {
        return new ThinkingLoopWatch(thinkingLoopTokens, repeatRatioThreshold,
                thinkOpenTokenIds, thinkCloseTokenIds, startsInReasoning);
    }

    /**
     * @param tokens the full accumulated generated-token sequence
     * @return {@code true} if the tail of {@code tokens} is a degenerate periodic repetition
     *         or trips the O(1) thinking-loop watch when enabled
     */
    public boolean isDegenerate(List<Integer> tokens) {
        if (!enabled || tokens == null) return false;
        int n = tokens.size();
        for (int period = 1; period <= repeatNgram; period++) {
            int need = period * maxRepeats;
            if (n < need) continue;
            boolean periodic = true;
            // Compare the last `need` tokens against themselves shifted by `period`.
            for (int i = n - need; i < n - period; i++) {
                if (!tokens.get(i).equals(tokens.get(i + period))) {
                    periodic = false;
                    break;
                }
            }
            if (periodic) return true;
        }
        if (thinkingLoopTokens > 0) {
            ThinkingLoopWatch watch = newThinkingLoopWatch();
            // When no explicit think delimiters are configured, watch the entire token sequence.
            boolean watchAll = (thinkOpenTokenIds == null && thinkCloseTokenIds == null);
            for (int i = 0; i < n; i++) {
                TriggerReason reason = watchAll
                        ? watch.observeReasoningToken(tokens.get(i))
                        : watch.observeToken(tokens.get(i));
                if (reason != TriggerReason.NONE) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Reason why {@link ThinkingLoopWatch} tripped. */
    public enum TriggerReason {
        NONE,
        SINGLE_TOKEN_RUN,
        PERIODIC_PHRASE,
        NGRAM_STAGNATION
    }

    /** Immutable 5-token value key (exact equality; zero hash-collision false positives). */
    private static final class Ngram5 {
        final int t0;
        final int t1;
        final int t2;
        final int t3;
        final int t4;
        final int hash;

        Ngram5(int t0, int t1, int t2, int t3, int t4) {
            this.t0 = t0;
            this.t1 = t1;
            this.t2 = t2;
            this.t3 = t3;
            this.t4 = t4;
            int h = t0 * 0x9E3779B1;
            h = (h ^ t1) * 0x85EBCA77;
            h = (h ^ t2) * 0xC2B2AE3D;
            h = (h ^ t3) * 0x27D4EB2F;
            h = (h ^ t4) * 0x165667B1;
            this.hash = h ^ (h >>> 16);
        }

        @Override
        public int hashCode() {
            return hash;
        }

        @Override
        public boolean equals(Object o) {
            if (this == o) return true;
            if (!(o instanceof Ngram5)) return false;
            Ngram5 other = (Ngram5) o;
            return t0 == other.t0 && t1 == other.t1 && t2 == other.t2 && t3 == other.t3 && t4 == other.t4;
        }
    }

    /**
     * Stateful O(1)-time, O(1)-memory reasoning-loop detector (ported from Basalt PRs #5028 &amp; #4999).
     *
     * <p>Detects three degenerate patterns inside reasoning blocks:</p>
     * <ul>
     *   <li>Single-token runs of length {@code >= limit}.</li>
     *   <li>Periodic short-phrase loops of period {@code 2..64} repeated back-to-back over at least
     *       {@code max(limit, 8 * period)} tokens.</li>
     *   <li>5-gram novelty stagnation: over a trailing window of {@code window = max(512, 3 * limit)}
     *       5-grams against a bounded recent history of {@code 4 * window} 5-grams, triggers when
     *       at least {@code repeatRatioThreshold} (default 92%) of the trailing window repeats
     *       previously seen 5-grams.</li>
     * </ul>
     */
    public static final class ThinkingLoopWatch {
        private final int limit;
        private final int windowSize;
        private final int historySize;
        private final int stagnationTriggerCount;
        private final int[] openSeq;
        private final int[] closeSeq;

        private boolean inReasoning;
        private boolean wrappedUp;
        private int openMatchLen;
        private int closeMatchLen;

        // Single-token run state
        private int lastToken = Integer.MIN_VALUE;
        private int consecutiveSame;
        private int reasoningTokensSeen;

        // Last 4 tokens for 5-gram assembly
        private int prev0;
        private int prev1;
        private int prev2;
        private int prev3;

        // Bounded O(1) trailing window ring + recent history ring & ref-counted multiset
        private final boolean[] repeatRing;
        private int windowCursor;
        private int windowFilled;
        private int repeatedInWindow;

        private final Ngram5[] historyRing;
        private int historyCursor;
        private final Map<Ngram5, Integer> historyCounts;

        // Bounded ring for periodic short-phrase check (periods 2..64)
        private final int[] recentTokens;
        private int recentCursor;
        private int recentFilled;
        private final int[] periodRunLen;

        public ThinkingLoopWatch(int limit, double repeatRatioThreshold,
                                 int[] openSeq, int[] closeSeq, boolean startsInReasoning) {
            this.limit = Math.max(0, limit);
            this.windowSize = this.limit > 0 ? Math.max(512, 3 * this.limit) : 0;
            this.historySize = 4 * this.windowSize;
            this.stagnationTriggerCount = this.windowSize > 0
                    ? (int) Math.ceil(repeatRatioThreshold * this.windowSize) : Integer.MAX_VALUE;
            this.openSeq = copyOrNull(openSeq);
            this.closeSeq = copyOrNull(closeSeq);
            this.inReasoning = startsInReasoning || (this.openSeq == null && this.closeSeq == null);
            this.repeatRing = this.windowSize > 0 ? new boolean[this.windowSize] : new boolean[0];
            this.historyRing = this.historySize > 0 ? new Ngram5[this.historySize] : new Ngram5[0];
            this.historyCounts = this.historySize > 0 ? new HashMap<>(Math.min(this.historySize, 4096)) : Map.of();
            int ringCap = MAX_PHRASE_PERIOD + 1;
            this.recentTokens = this.limit > 0 ? new int[ringCap] : new int[0];
            this.periodRunLen = this.limit > 0 ? new int[MAX_PHRASE_PERIOD + 1] : new int[0];
        }

        public boolean isInReasoning() {
            return inReasoning;
        }

        public boolean isWrappedUp() {
            return wrappedUp;
        }

        public int getWindowSize() {
            return windowSize;
        }

        public int getHistorySize() {
            return historySize;
        }

        public int getRepeatedInWindow() {
            return repeatedInWindow;
        }

        public double getCurrentRepeatRatio() {
            return windowFilled == 0 ? 0.0 : (double) repeatedInWindow / (double) windowFilled;
        }

        /** Mark that reasoning has been gracefully wrapped up and reset loop counters. */
        public void markWrappedUp() {
            this.wrappedUp = true;
            this.inReasoning = false;
            resetCounters();
        }

        /** Reset all loop counters and bounded buffers (e.g. upon exiting a reasoning block). */
        public void resetCounters() {
            lastToken = Integer.MIN_VALUE;
            consecutiveSame = 0;
            reasoningTokensSeen = 0;
            windowCursor = 0;
            windowFilled = 0;
            repeatedInWindow = 0;
            historyCursor = 0;
            recentCursor = 0;
            recentFilled = 0;
            if (repeatRing.length > 0) {
                Arrays.fill(repeatRing, false);
                Arrays.fill(historyRing, null);
                historyCounts.clear();
                Arrays.fill(periodRunLen, 0);
            }
        }

        /**
         * Observe a generated token while tracking {@code openSeq}/{@code closeSeq} reasoning
         * transitions. Only tokens emitted while inside reasoning are watched.
         */
        public TriggerReason observeToken(int tokenId) {
            if (limit <= 0) {
                return TriggerReason.NONE;
            }
            if (!inReasoning) {
                if (!wrappedUp && openSeq != null && matchDelimiter(tokenId, openSeq, true)) {
                    inReasoning = true;
                    closeMatchLen = 0;
                    resetCounters();
                }
                return TriggerReason.NONE;
            }
            if (closeSeq != null && matchDelimiter(tokenId, closeSeq, false)) {
                inReasoning = false;
                openMatchLen = 0;
                resetCounters();
                return TriggerReason.NONE;
            }
            return observeReasoningToken(tokenId);
        }

        /**
         * Observe a token known to be inside reasoning, in strict O(1) time and O(1) memory.
         */
        public TriggerReason observeReasoningToken(int tokenId) {
            if (limit <= 0) {
                return TriggerReason.NONE;
            }
            // 1. Single-token consecutive run check.
            if (reasoningTokensSeen > 0 && tokenId == lastToken) {
                consecutiveSame++;
                if (consecutiveSame >= limit) {
                    return TriggerReason.SINGLE_TOKEN_RUN;
                }
            } else {
                lastToken = tokenId;
                consecutiveSame = 1;
            }

            // 2. Bounded periodic short-phrase check (periods 2..64, O(64) = O(1) per token).
            int ringLen = recentTokens.length;
            if (ringLen > 0) {
                int maxP = Math.min(MAX_PHRASE_PERIOD, recentFilled);
                for (int p = 2; p <= maxP; p++) {
                    int prevIdx = recentCursor - p;
                    if (prevIdx < 0) prevIdx += ringLen;
                    if (recentTokens[prevIdx] == tokenId) {
                        int run = ++periodRunLen[p];
                        // Total matching phrase span = p (initial copy) + run matching follow-up tokens.
                        int span = p + run;
                        int requiredSpan = Math.max(limit, p * MIN_PHRASE_REPEATS);
                        if (span >= requiredSpan) {
                            return TriggerReason.PERIODIC_PHRASE;
                        }
                    } else {
                        periodRunLen[p] = 0;
                    }
                }
                recentTokens[recentCursor] = tokenId;
                recentCursor++;
                if (recentCursor == ringLen) recentCursor = 0;
                if (recentFilled < ringLen) recentFilled++;
            }

            // 3. O(1) bounded 5-gram novelty stagnation check (Basalt PR #5028).
            if (reasoningTokensSeen >= DEFAULT_NGRAM_SIZE - 1) {
                Ngram5 key = new Ngram5(prev0, prev1, prev2, prev3, tokenId);
                boolean isRepeat = historyCounts.getOrDefault(key, 0) > 0;

                if (windowFilled == windowSize) {
                    if (repeatRing[windowCursor]) {
                        repeatedInWindow--;
                    }
                } else {
                    windowFilled++;
                }
                repeatRing[windowCursor] = isRepeat;
                if (isRepeat) {
                    repeatedInWindow++;
                }
                windowCursor++;
                if (windowCursor == windowSize) windowCursor = 0;

                Ngram5 evicted = historyRing[historyCursor];
                if (evicted != null) {
                    Integer c = historyCounts.get(evicted);
                    if (c != null) {
                        if (c <= 1) {
                            historyCounts.remove(evicted);
                        } else {
                            historyCounts.put(evicted, c - 1);
                        }
                    }
                }
                historyRing[historyCursor] = key;
                historyCounts.merge(key, 1, Integer::sum);
                historyCursor++;
                if (historyCursor == historySize) historyCursor = 0;

                if (windowFilled == windowSize && repeatedInWindow >= stagnationTriggerCount) {
                    return TriggerReason.NGRAM_STAGNATION;
                }
            }

            prev0 = prev1;
            prev1 = prev2;
            prev2 = prev3;
            prev3 = tokenId;
            reasoningTokensSeen++;
            return TriggerReason.NONE;
        }

        private boolean matchDelimiter(int tokenId, int[] seq, boolean isOpen) {
            int matched = isOpen ? openMatchLen : closeMatchLen;
            if (tokenId == seq[matched]) {
                matched++;
                if (matched == seq.length) {
                    if (isOpen) openMatchLen = 0; else closeMatchLen = 0;
                    return true;
                }
            } else {
                matched = (tokenId == seq[0]) ? 1 : 0;
            }
            if (isOpen) openMatchLen = matched; else closeMatchLen = matched;
            return false;
        }
    }
}
