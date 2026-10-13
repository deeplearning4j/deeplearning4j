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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.factory.Nd4jBackend;

import org.eclipse.deeplearning4j.llm.generation.batch.BatchGenerationState;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

@NativeTag
@Tag(TagNames.SAMEDIFF)
public class BatchGenerationStateTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRecordTokensMarksEOS(Nd4jBackend backend) {
        int eosTokenId = 2;
        BatchGenerationState state = new BatchGenerationState(2, eosTokenId);

        assertFalse(state.allFinished());
        assertEquals(2, state.activeCount());

        // Step 1: normal tokens
        state.recordTokens(new int[]{10, 20}, 1_000_000);
        assertFalse(state.isFinished(0));
        assertFalse(state.isFinished(1));
        assertEquals(1, state.getTokenCount(0));
        assertEquals(1, state.getTokenCount(1));

        // Step 2: sequence 0 hits EOS
        state.recordTokens(new int[]{eosTokenId, 30}, 2_000_000);
        assertTrue(state.isFinished(0));
        assertFalse(state.isFinished(1));
        assertEquals(1, state.activeCount());

        // Step 3: sequence 1 hits EOS
        state.recordTokens(new int[]{99, eosTokenId}, 3_000_000);
        assertTrue(state.isFinished(1));
        assertTrue(state.allFinished());
        assertEquals(0, state.activeCount());

        // Finished sequence 0 should not record more tokens
        assertEquals(2, state.getTokenCount(0)); // Only 2 tokens (10, EOS)
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMultipleStopTokens(Nd4jBackend backend) {
        int eosTokenId = 2;
        int endOfUtterance = 49155;
        BatchGenerationState state = new BatchGenerationState(2, eosTokenId, endOfUtterance);

        // Sequence 0 hits the custom stop token
        state.recordTokens(new int[]{endOfUtterance, 10}, 1_000_000);
        assertTrue(state.isFinished(0));
        assertEquals(GenerationResult.FinishReason.EOS, state.getFinishReasons()[0]);

        // Sequence 1 hits the normal EOS
        state.recordTokens(new int[]{99, eosTokenId}, 2_000_000);
        assertTrue(state.isFinished(1));
        assertTrue(state.allFinished());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAllFinished(Nd4jBackend backend) {
        BatchGenerationState state = new BatchGenerationState(3, 0);

        assertFalse(state.allFinished());

        state.markMaxTokens(0);
        assertFalse(state.allFinished());

        state.markStopSequence(1);
        assertFalse(state.allFinished());

        state.recordTokens(new int[]{99, 99, 0}, 1_000_000); // seq 2 hits EOS
        assertTrue(state.allFinished());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBuildResults(Nd4jBackend backend) {
        int eosTokenId = 2;
        BatchGenerationState state = new BatchGenerationState(2, eosTokenId);

        state.recordTokens(new int[]{10, 20}, 100_000_000); // 100ms
        state.recordTokens(new int[]{eosTokenId, 30}, 200_000_000);
        state.recordTokens(new int[]{99, eosTokenId}, 300_000_000);

        String[] texts = {"Hello", "World"};
        int[] promptCounts = {5, 5};
        long totalNanos = 300_000_000L;

        GenerationResult[] results = state.buildResults(texts, promptCounts, totalNanos);

        assertEquals(2, results.length);

        // Sequence 0: 2 tokens (10, EOS)
        assertEquals("Hello", results[0].getText());
        assertEquals(2, results[0].getGeneratedTokenCount());
        assertEquals(5, results[0].getPromptTokenCount());
        assertEquals(7, results[0].getTotalTokenCount());
        assertEquals(GenerationResult.FinishReason.EOS, results[0].getFinishReason());
        assertTrue(results[0].getFirstTokenLatencyMs() > 0);

        // Sequence 1: 3 tokens (20, 30, EOS)
        assertEquals("World", results[1].getText());
        assertEquals(3, results[1].getGeneratedTokenCount());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testFinishReasons(Nd4jBackend backend) {
        BatchGenerationState state = new BatchGenerationState(3, 999);

        state.markMaxTokens(0);
        assertEquals(GenerationResult.FinishReason.MAX_TOKENS, state.getFinishReasons()[0]);

        state.markStopSequence(1);
        assertEquals(GenerationResult.FinishReason.STOP_SEQUENCE, state.getFinishReasons()[1]);

        state.recordTokens(new int[]{99, 99, 999}, 1_000_000);
        assertEquals(GenerationResult.FinishReason.EOS, state.getFinishReasons()[2]);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGetTokenArrayForSequence(Nd4jBackend backend) {
        BatchGenerationState state = new BatchGenerationState(1, 99);

        state.recordTokens(new int[]{10}, 1_000_000);
        state.recordTokens(new int[]{20}, 2_000_000);
        state.recordTokens(new int[]{30}, 3_000_000);

        int[] tokens = state.getTokenArrayForSequence(0);
        assertArrayEquals(new int[]{10, 20, 30}, tokens);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMaxTokenCount(Nd4jBackend backend) {
        BatchGenerationState state = new BatchGenerationState(2, 0);

        state.recordTokens(new int[]{10, 20}, 1_000_000);
        state.recordTokens(new int[]{0, 30}, 2_000_000); // seq 0 finishes
        state.recordTokens(new int[]{99, 40}, 3_000_000); // seq 0 doesn't record

        assertEquals(2, state.getTokenCount(0)); // 10, EOS
        assertEquals(3, state.getTokenCount(1)); // 20, 30, 40
        assertEquals(3, state.getMaxTokenCount());
    }

    // ------------------------------------------------------------------ stop sequences

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMultiTokenStopSequencesPerRow(Nd4jBackend backend) {
        int eos = 2;
        List<int[]> sequences = Arrays.asList(new int[]{7, 8, 9}, new int[]{5}, new int[0], null, new int[]{eos});
        int[][] prompts = {{1, 7}, {3}, {4, 4}, {6}};
        BatchGenerationState state = new BatchGenerationState(4, eos, null, sequences, prompts);
        assertEquals(3, state.getStopSequences().size(), "null and empty sequences are dropped");

        // Row 0 continues its prompt's 7; row 2 emits the single-token stop; the empty sequence
        // never finishes a row.
        state.recordTokens(new int[]{8, 7, 5, 11}, 1_000_000);
        assertFalse(state.isFinished(0));
        assertFalse(state.isFinished(1));
        assertTrue(state.isFinished(2));
        assertEquals(GenerationResult.FinishReason.STOP_SEQUENCE, state.getFinishReasons()[2]);
        assertFalse(state.isFinished(3));

        // Row 0: prompt 7 + generated 8, 9 spans the prompt boundary, as in generateWithMetrics.
        // Row 3: EOS (also configured as a sequence) is an EOS finish, checked first.
        state.recordTokens(new int[]{9, 8, 0, eos}, 2_000_000);
        assertTrue(state.isFinished(0));
        assertEquals(GenerationResult.FinishReason.STOP_SEQUENCE, state.getFinishReasons()[0]);
        assertFalse(state.isFinished(1));
        assertTrue(state.isFinished(3));
        assertEquals(GenerationResult.FinishReason.EOS, state.getFinishReasons()[3]);

        state.recordTokens(new int[]{0, 9, 0, 0}, 3_000_000);
        assertTrue(state.isFinished(1));
        assertEquals(GenerationResult.FinishReason.STOP_SEQUENCE, state.getFinishReasons()[1]);
        assertTrue(state.allFinished());

        // The stop-sequence tokens stay in the row's output, as in generateWithMetrics.
        assertArrayEquals(new int[]{8, 9}, state.getTokenArrayForSequence(0));
        assertArrayEquals(new int[]{7, 8, 9}, state.getTokenArrayForSequence(1));
        assertArrayEquals(new int[]{5}, state.getTokenArrayForSequence(2));
    }

    /**
     * Each row finishes at exactly the step, and with exactly the reason, the single-sequence loop
     * ({@code TextGenerator.generateWithMetrics}) would: EOS first, otherwise the full prompt +
     * generated history matched by the shared {@link StopSequenceMatcher}.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testStopSequencesMatchTheSingleSequenceLoop(Nd4jBackend backend) {
        int eos = 0;
        int vocab = 6;
        int steps = 200;
        List<int[]> sequences = Arrays.asList(new int[]{1, 2, 3, 4}, new int[]{3, 3, 3}, new int[]{5, 1});
        Random random = new Random(12345);
        int rows = 16;
        int[][] prompts = new int[rows][];
        int[][] streams = new int[rows][steps];
        for (int r = 0; r < rows; r++) {
            prompts[r] = random.ints(random.nextInt(5), 1, vocab).toArray();
            for (int s = 0; s < steps; s++) {
                // EOS is rare so the stop sequences decide most rows.
                streams[r][s] = random.nextInt(40) == 0 ? eos : 1 + random.nextInt(vocab - 1);
            }
        }

        BatchGenerationState state = new BatchGenerationState(rows, eos, null, sequences, prompts);
        for (int s = 0; s < steps && !state.allFinished(); s++) {
            int[] step = new int[rows];
            for (int r = 0; r < rows; r++) step[r] = streams[r][s];
            state.recordTokens(step, s + 1);
        }

        for (int r = 0; r < rows; r++) {
            // The generateWithMetrics loop over this row's stream.
            List<Integer> allTokens = new ArrayList<>();
            for (int id : prompts[r]) allTokens.add(id);
            List<Integer> generated = new ArrayList<>();
            GenerationResult.FinishReason reason = GenerationResult.FinishReason.MAX_TOKENS;
            for (int s = 0; s < steps; s++) {
                int token = streams[r][s];
                generated.add(token);
                if (token == eos) {
                    reason = GenerationResult.FinishReason.EOS;
                    break;
                }
                allTokens.add(token);
                if (StopSequenceMatcher.endsWithAny(allTokens, sequences)) {
                    reason = GenerationResult.FinishReason.STOP_SEQUENCE;
                    break;
                }
            }
            assertEquals(reason, state.getFinishReasons()[r], "row " + r);
            assertArrayEquals(generated.stream().mapToInt(Integer::intValue).toArray(),
                    state.getTokenArrayForSequence(r), "row " + r);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testStopSequenceMatcher(Nd4jBackend backend) {
        List<int[]> sequences = Arrays.asList(null, new int[0], new int[]{4, 5});
        assertTrue(StopSequenceMatcher.endsWithAny(Arrays.asList(1, 4, 5), sequences));
        assertTrue(StopSequenceMatcher.endsWithAny(new int[]{1, 4, 5}, sequences));
        assertFalse(StopSequenceMatcher.endsWithAny(Arrays.asList(4, 5, 1), sequences));
        assertFalse(StopSequenceMatcher.endsWithAny(new int[]{5}, sequences), "shorter than the sequence");
        assertFalse(StopSequenceMatcher.endsWithAny(new int[]{1}, Collections.singletonList(new int[0])),
                "an empty sequence never matches");
        assertFalse(StopSequenceMatcher.endsWithAny((List<Integer>) null, sequences));
        assertFalse(StopSequenceMatcher.endsWithAny(new int[]{4, 5}, null));
        assertEquals(2, StopSequenceMatcher.longest(sequences));
        assertEquals(0, StopSequenceMatcher.longest(null));
    }
}
