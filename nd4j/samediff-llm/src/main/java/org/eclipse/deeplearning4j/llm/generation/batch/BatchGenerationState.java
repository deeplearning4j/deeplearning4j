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

import lombok.AccessLevel;
import lombok.Getter;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.StopSequenceMatcher;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Tracks state for batch text generation with multiple sequences.
 *
 * <p>Each sequence in the batch has its own:
 * <ul>
 *   <li>Generated token list</li>
 *   <li>Finished flag (hit EOS, a stop sequence, or max tokens)</li>
 *   <li>Finish reason</li>
 *   <li>Stop-sequence context: the row's history as the single-sequence decode matches it -
 *       prompt tail plus generated tokens, through the shared {@link StopSequenceMatcher}</li>
 * </ul>
 *
 * <p>All sequences share the same KV cache (batched along dim 0) and
 * are processed together through the decoder for efficiency.</p>
 *
 * @author Eclipse Deeplearning4j Contributors
 */
@Getter
public class BatchGenerationState {

    private final int batchSize;
    private final List<List<Integer>> generatedTokens;
    private final boolean[] finished;
    private final GenerationResult.FinishReason[] finishReasons;
    private final long[] firstTokenLatencyNanos;
    private final int eosTokenId;
    private final Set<Integer> stopTokenIds;
    /** Token stop sequences (single- and multi-token); a match finishes the row with STOP_SEQUENCE. */
    private final List<int[]> stopSequences;
    /** Longest stop sequence; each context keeps at most this many trailing tokens. */
    @Getter(AccessLevel.NONE)
    private final int longestStopSequence;
    /** Per row: the trailing history the stop sequences are matched against. */
    @Getter(AccessLevel.NONE)
    private final List<List<Integer>> stopContexts;

    /**
     * Create a new batch generation state.
     *
     * @param batchSize number of sequences in the batch
     * @param eosTokenId end-of-sequence token ID
     */
    public BatchGenerationState(int batchSize, int eosTokenId) {
        this(batchSize, eosTokenId, new int[0]);
    }

    /**
     * Create a new batch generation state with additional stop token IDs.
     *
     * <p>The EOS token is always included. Additional stop tokens (e.g.,
     * {@code <end_of_utterance>}) can be provided to terminate generation
     * on multiple conditions.</p>
     *
     * @param batchSize number of sequences in the batch
     * @param eosTokenId end-of-sequence token ID
     * @param additionalStopTokenIds extra token IDs that should also terminate generation
     */
    public BatchGenerationState(int batchSize, int eosTokenId, int... additionalStopTokenIds) {
        this(batchSize, eosTokenId, additionalStopTokenIds, null, null);
    }

    /**
     * Create a batch generation state that also ends a row on token stop sequences, with the
     * single-sequence semantics ({@code TextGenerator.generateWithMetrics}): after each recorded
     * token that is not a stop token, the row's history - its prompt followed by its generated
     * tokens - is matched by {@link StopSequenceMatcher#endsWithAny}; a match finishes the row
     * with {@link GenerationResult.FinishReason#STOP_SEQUENCE}. A sequence may therefore span the
     * prompt / generation boundary, exactly as in the single-sequence loop.
     *
     * @param batchSize              number of sequences in the batch
     * @param eosTokenId             end-of-sequence token ID
     * @param additionalStopTokenIds extra ids that end a row with {@code EOS} (nullable)
     * @param stopSequences          token stop sequences (nullable; null / empty entries never match)
     * @param promptTokenIds         per-row prompt ids (unpadded), the history a match may start in;
     *                               null when no row has a prompt context
     */
    public BatchGenerationState(int batchSize, int eosTokenId, int[] additionalStopTokenIds,
                                List<int[]> stopSequences, int[][] promptTokenIds) {
        if (promptTokenIds != null && promptTokenIds.length != batchSize) {
            throw new IllegalArgumentException("promptTokenIds has " + promptTokenIds.length
                    + " rows for a batch of " + batchSize);
        }
        this.batchSize = batchSize;
        this.eosTokenId = eosTokenId;
        List<int[]> sequences = new ArrayList<>();
        if (stopSequences != null) {
            for (int[] sequence : stopSequences) {
                if (sequence != null && sequence.length > 0) sequences.add(sequence.clone());
            }
        }
        this.stopSequences = Collections.unmodifiableList(sequences);
        this.longestStopSequence = StopSequenceMatcher.longest(sequences);
        this.stopContexts = new ArrayList<>(batchSize);
        for (int i = 0; i < batchSize; i++) {
            List<Integer> context = new ArrayList<>(Math.max(longestStopSequence, 1));
            int[] prompt = promptTokenIds == null ? null : promptTokenIds[i];
            if (prompt != null && longestStopSequence > 1) {
                // Only the last (longest - 1) prompt tokens can take part in a match.
                for (int j = Math.max(0, prompt.length - (longestStopSequence - 1)); j < prompt.length; j++) {
                    context.add(prompt[j]);
                }
            }
            stopContexts.add(context);
        }

        Set<Integer> stops = new HashSet<>();
        stops.add(eosTokenId);
        if (additionalStopTokenIds != null) {
            for (int id : additionalStopTokenIds) {
                stops.add(id);
            }
        }
        this.stopTokenIds = Collections.unmodifiableSet(stops);

        this.generatedTokens = new ArrayList<>(batchSize);
        this.finished = new boolean[batchSize];
        this.finishReasons = new GenerationResult.FinishReason[batchSize];
        this.firstTokenLatencyNanos = new long[batchSize];

        for (int i = 0; i < batchSize; i++) {
            generatedTokens.add(new ArrayList<>());
            finishReasons[i] = GenerationResult.FinishReason.MAX_TOKENS;
        }
    }

    /**
     * Record generated tokens for this step.
     *
     * @param tokenIds array of token IDs, one per sequence
     * @param stepNanos nanoseconds since generation started
     */
    public void recordTokens(int[] tokenIds, long stepNanos) {
        for (int i = 0; i < batchSize; i++) {
            if (!finished[i]) {
                int tokenId = tokenIds[i];
                generatedTokens.get(i).add(tokenId);

                // Record first token latency
                if (generatedTokens.get(i).size() == 1) {
                    firstTokenLatencyNanos[i] = stepNanos;
                }

                // Check for EOS or any stop token
                if (stopTokenIds.contains(tokenId)) {
                    finished[i] = true;
                    finishReasons[i] = GenerationResult.FinishReason.EOS;
                } else if (longestStopSequence > 0 && matchesStopSequence(i, tokenId)) {
                    finished[i] = true;
                    finishReasons[i] = GenerationResult.FinishReason.STOP_SEQUENCE;
                }
            }
        }
    }

    /** Appends {@code tokenId} to row {@code index}'s context and matches the stop sequences. */
    private boolean matchesStopSequence(int index, int tokenId) {
        List<Integer> context = stopContexts.get(index);
        context.add(tokenId);
        if (StopSequenceMatcher.endsWithAny(context, stopSequences)) {
            return true;
        }
        // A future match uses at most the last (longest - 1) tokens of this context.
        while (context.size() >= longestStopSequence) {
            context.remove(0);
        }
        return false;
    }

    /**
     * Mark a sequence as finished due to max tokens.
     *
     * @param index the sequence index
     */
    public void markMaxTokens(int index) {
        if (!finished[index]) {
            finished[index] = true;
            finishReasons[index] = GenerationResult.FinishReason.MAX_TOKENS;
        }
    }

    /**
     * Mark a sequence as finished due to stop sequence.
     *
     * @param index the sequence index
     */
    public void markStopSequence(int index) {
        if (!finished[index]) {
            finished[index] = true;
            finishReasons[index] = GenerationResult.FinishReason.STOP_SEQUENCE;
        }
    }

    /**
     * Check if all sequences are finished.
     *
     * @return true if all sequences have finished generating
     */
    public boolean allFinished() {
        for (boolean f : finished) {
            if (!f) return false;
        }
        return true;
    }

    /**
     * Get the number of sequences still active.
     *
     * @return count of unfinished sequences
     */
    public int activeCount() {
        int count = 0;
        for (boolean f : finished) {
            if (!f) count++;
        }
        return count;
    }

    /**
     * Check if a specific sequence is finished.
     *
     * @param index the sequence index
     * @return true if finished
     */
    public boolean isFinished(int index) {
        return finished[index];
    }

    /**
     * Get generated tokens for a sequence.
     *
     * @param index the sequence index
     * @return list of generated token IDs
     */
    public List<Integer> getTokensForSequence(int index) {
        return generatedTokens.get(index);
    }

    /**
     * Get token count for a sequence.
     *
     * @param index the sequence index
     * @return number of tokens generated
     */
    public int getTokenCount(int index) {
        return generatedTokens.get(index).size();
    }

    /**
     * Get the maximum token count across all sequences.
     *
     * @return max tokens generated by any sequence
     */
    public int getMaxTokenCount() {
        int max = 0;
        for (List<Integer> tokens : generatedTokens) {
            max = Math.max(max, tokens.size());
        }
        return max;
    }

    /**
     * Get tokens as array for a sequence.
     *
     * @param index the sequence index
     * @return int array of token IDs
     */
    public int[] getTokenArrayForSequence(int index) {
        List<Integer> tokens = generatedTokens.get(index);
        return tokens.stream().mapToInt(Integer::intValue).toArray();
    }

    /**
     * Build generation results for all sequences.
     *
     * @param texts decoded text for each sequence
     * @param promptTokenCounts prompt token counts per sequence
     * @param totalNanos total generation time in nanoseconds
     * @return array of generation results
     */
    public GenerationResult[] buildResults(String[] texts, int[] promptTokenCounts, long totalNanos) {
        GenerationResult[] results = new GenerationResult[batchSize];
        long totalMs = totalNanos / 1_000_000;

        for (int i = 0; i < batchSize; i++) {
            int[] tokenIds = getTokenArrayForSequence(i);
            int genCount = tokenIds.length;
            int promptCount = promptTokenCounts[i];
            long firstTokenMs = firstTokenLatencyNanos[i] / 1_000_000;

            results[i] = GenerationResult.builder()
                    .text(texts[i])
                    .tokenIds(tokenIds)
                    .generatedTokenCount(genCount)
                    .promptTokenCount(promptCount)
                    .totalTokenCount(promptCount + genCount)
                    .finishReason(finishReasons[i])
                    .firstTokenLatencyMs(firstTokenMs)
                    .generationTimeMs(totalMs)
                    .tokensPerSecond(totalNanos > 0 ? (genCount * 1_000_000_000.0) / totalNanos : 0)
                    .build();
        }

        return results;
    }
}
