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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit tests for Basalt PR #5028 / #4999 O(1) bounded 5-gram thinking-loop watch and
 * graceful {@code </think>} wrap-up state transitions in {@link RepetitionGuard}.
 */
@Tag(TagNames.JAVA_ONLY)
@DisplayName("Thinking loop guard and graceful </think> wrap-up tests")
class ThinkingLoopGuardTest {

    private static final int THINK_OPEN = 90001;
    private static final int THINK_CLOSE = 90002;

    @Test
    @DisplayName("Legacy defaultOn exact periodic-tail behavior stays intact")
    void testLegacyExactTailUnchanged() {
        RepetitionGuard guard = RepetitionGuard.defaultOn();
        assertFalse(guard.isThinkingLoopWatchEnabled());
        assertFalse(guard.hasGracefulThinkWrapUp());
        assertTrue(guard.isDegenerate(List.of(10, 20, 30, 10, 20, 30, 10, 20, 30)));
        assertFalse(guard.isDegenerate(List.of(10, 20, 30, 40, 50, 60, 70, 80)));
    }

    @Test
    @DisplayName("Catches single-token runs at limit")
    void testSingleTokenRun() {
        RepetitionGuard guard = RepetitionGuard.withThinkingLoopGuard(64);
        RepetitionGuard.ThinkingLoopWatch watch = guard.newThinkingLoopWatch();
        for (int i = 0; i < 63; i++) {
            assertEquals(RepetitionGuard.TriggerReason.NONE, watch.observeReasoningToken(42));
        }
        assertEquals(RepetitionGuard.TriggerReason.SINGLE_TOKEN_RUN, watch.observeReasoningToken(42));
    }

    @Test
    @DisplayName("Catches periodic short-phrase loops (periods 3..64, Basalt #4999)")
    void testPeriodicShortPhraseLoops() {
        RepetitionGuard guard = RepetitionGuard.withThinkingLoopGuard(256);

        // 3-token phrase ("run the tunnel") -> should trip at 256 tokens
        RepetitionGuard.ThinkingLoopWatch w3 = guard.newThinkingLoopWatch();
        int[] phrase3 = {101, 102, 103};
        int trippedAt3 = -1;
        for (int i = 0; i < 400; i++) {
            if (w3.observeReasoningToken(phrase3[i % phrase3.length]) != RepetitionGuard.TriggerReason.NONE) {
                trippedAt3 = i + 1;
                break;
            }
        }
        assertEquals(256, trippedAt3, "3-token periodic phrase should trip at limit=256");

        // 64-token phrase -> should trip at 8 * 64 = 512 tokens
        RepetitionGuard.ThinkingLoopWatch w64 = guard.newThinkingLoopWatch();
        int trippedAt64 = -1;
        for (int i = 0; i < 600; i++) {
            int tok = 1000 + (i % 64);
            if (w64.observeReasoningToken(tok) != RepetitionGuard.TriggerReason.NONE) {
                trippedAt64 = i + 1;
                break;
            }
        }
        assertEquals(512, trippedAt64, "64-token periodic phrase should trip at 8 * 64 = 512");
    }

    @Test
    @DisplayName("Catches non-periodic shuffled-phrase thinking loops via O(1) 5-gram stagnation (Basalt #5028)")
    void testShuffledPhraseLoopCaught() {
        RepetitionGuard guard = RepetitionGuard.withThinkingLoopGuard(256);
        RepetitionGuard.ThinkingLoopWatch watch = guard.newThinkingLoopWatch();
        assertEquals(768, watch.getWindowSize());
        assertEquals(3072, watch.getHistorySize());

        // 5 distinct short filler phrases shuffled pseudo-randomly (never periodic!)
        int[][] phrases = {
                {11, 12, 13, 14, 15, 16},
                {21, 22, 23, 24, 25, 26, 27},
                {31, 32, 33, 34, 35, 36},
                {41, 42, 43, 44, 45, 46, 47, 48},
                {51, 52, 53, 54, 55, 56}
        };
        Random rng = new Random(12345L);
        int trippedAt = -1;
        RepetitionGuard.TriggerReason reason = RepetitionGuard.TriggerReason.NONE;
        int totalTokens = 0;
        for (int iter = 0; iter < 500 && trippedAt < 0; iter++) {
            int[] p = phrases[rng.nextInt(phrases.length)];
            for (int tok : p) {
                totalTokens++;
                reason = watch.observeReasoningToken(tok);
                if (reason != RepetitionGuard.TriggerReason.NONE) {
                    trippedAt = totalTokens;
                    break;
                }
            }
        }
        assertEquals(RepetitionGuard.TriggerReason.NGRAM_STAGNATION, reason);
        assertTrue(trippedAt > 0 && trippedAt < 1500, "Expected early trip on shuffled phrase loop, tripped at " + trippedAt);
    }

    @Test
    @DisplayName("Catches long verbatim monologue loops (~1500-token period)")
    void testLongVerbatimMonologueLoopCaught() {
        RepetitionGuard guard = RepetitionGuard.withThinkingLoopGuard(256);
        RepetitionGuard.ThinkingLoopWatch watch = guard.newThinkingLoopWatch();

        int period = 1500;
        int[] monologue = new int[period];
        for (int i = 0; i < period; i++) {
            monologue[i] = 10_000 + i;
        }
        int trippedAt = -1;
        RepetitionGuard.TriggerReason reason = RepetitionGuard.TriggerReason.NONE;
        for (int step = 0; step < period * 3; step++) {
            reason = watch.observeReasoningToken(monologue[step % period]);
            if (reason != RepetitionGuard.TriggerReason.NONE) {
                trippedAt = step + 1;
                break;
            }
        }
        assertEquals(RepetitionGuard.TriggerReason.NGRAM_STAGNATION, reason);
        assertTrue(trippedAt >= period + 700 && trippedAt <= period + 900,
                "Long verbatim monologue should trip during second pass, got " + trippedAt);
    }

    @Test
    @DisplayName("Zero false positives on structured JSON arrays, Markdown tables, and dense math grids")
    void testZeroFalsePositivesOnStructuredCleanOutput() {
        RepetitionGuard guard = RepetitionGuard.withThinkingLoopGuard(256);

        // 1. 120-item structured JSON array with unique IDs/values
        RepetitionGuard.ThinkingLoopWatch jsonWatch = guard.newThinkingLoopWatch();
        for (int item = 0; item < 120; item++) {
            int[] row = {1, 2, 3, 2000 + item, 4, 5, 3000 + item * 3, 6, 7, 4000 + item * 7, 8};
            for (int tok : row) {
                assertEquals(RepetitionGuard.TriggerReason.NONE, jsonWatch.observeReasoningToken(tok));
            }
        }

        // 2. 100-row Markdown table with unique cell numbers
        RepetitionGuard.ThinkingLoopWatch mdWatch = guard.newThinkingLoopWatch();
        for (int r = 0; r < 100; r++) {
            int[] row = {90, 5000 + r, 91, 6000 + r * 2, 91, 7000 + r * 5, 91, 8000 + r * 11, 92};
            for (int tok : row) {
                assertEquals(RepetitionGuard.TriggerReason.NONE, mdWatch.observeReasoningToken(tok));
            }
        }

        // 3. 2000-token diverse prose/math stream
        RepetitionGuard.ThinkingLoopWatch mathWatch = guard.newThinkingLoopWatch();
        Random rng = new Random(99L);
        for (int i = 0; i < 2000; i++) {
            int tok = rng.nextInt(500);
            assertEquals(RepetitionGuard.TriggerReason.NONE, mathWatch.observeReasoningToken(tok));
        }
    }

    @Test
    @DisplayName("Watches only inside <think>...</think> and resets cleanly on wrap-up or exit")
    void testReasoningDelimitedWatchAndWrapUp() {
        RepetitionGuard guard = RepetitionGuard.withGracefulThinkWrapUp(
                64, new int[]{THINK_OPEN}, new int[]{THINK_CLOSE}, false);
        assertTrue(guard.hasGracefulThinkWrapUp());
        RepetitionGuard.ThinkingLoopWatch watch = guard.newThinkingLoopWatch();
        assertFalse(watch.isInReasoning());

        // Outside reasoning: even repeated single tokens must NOT trigger
        for (int i = 0; i < 120; i++) {
            assertEquals(RepetitionGuard.TriggerReason.NONE, watch.observeToken(77));
        }
        // Enter reasoning
        assertEquals(RepetitionGuard.TriggerReason.NONE, watch.observeToken(THINK_OPEN));
        assertTrue(watch.isInReasoning());

        // Loop inside reasoning trips the watch
        RepetitionGuard.TriggerReason tripped = RepetitionGuard.TriggerReason.NONE;
        for (int i = 0; i < 100; i++) {
            tripped = watch.observeToken(88);
            if (tripped != RepetitionGuard.TriggerReason.NONE) break;
        }
        assertNotEquals(RepetitionGuard.TriggerReason.NONE, tripped);

        // Graceful wrap-up transitions out of reasoning and prevents re-entry
        watch.markWrappedUp();
        assertTrue(watch.isWrappedUp());
        assertFalse(watch.isInReasoning());
        assertEquals(0, watch.getRepeatedInWindow());

        // Subsequent answer tokens (even repeated) do not trip thinking watch
        for (int i = 0; i < 120; i++) {
            assertEquals(RepetitionGuard.TriggerReason.NONE, watch.observeToken(88));
        }
        // Closed via normal </think> also resets
        RepetitionGuard.ThinkingLoopWatch w2 = guard.newThinkingLoopWatch();
        w2.observeToken(THINK_OPEN);
        for (int i = 0; i < 30; i++) {
            assertEquals(RepetitionGuard.TriggerReason.NONE, w2.observeToken(99));
        }
        w2.observeToken(THINK_CLOSE);
        assertFalse(w2.isInReasoning());
        List<Integer> seq = new ArrayList<>();
        seq.add(THINK_OPEN);
        for (int i = 0; i < 70; i++) seq.add(55);
        assertTrue(guard.isDegenerate(seq));
    }
}
