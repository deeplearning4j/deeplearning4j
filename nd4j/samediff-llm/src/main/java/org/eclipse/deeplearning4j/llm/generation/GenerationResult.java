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

import lombok.Builder;
import lombok.Data;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline.GenerationSession;

import java.util.Collections;
import java.util.List;

/**
 * Container for text generation results with metadata.
 *
 * <p>Provides access to the generated text along with useful metadata
 * about the generation process such as token count, finish reason,
 * and timing information.</p>
 *
 * Adam Gibson
 */
@Data
@Builder(toBuilder = true)
public class GenerationResult {

    /**
     * The generated text.
     */
    private final String text;

    /**
     * The generated token IDs.
     */
    private final int[] tokenIds;

    /**
     * Number of tokens generated.
     */
    private final int generatedTokenCount;

    /**
     * Number of prompt tokens.
     */
    private final int promptTokenCount;

    /**
     * Total tokens (prompt + generated).
     */
    private final int totalTokenCount;

    /**
     * Reason generation finished.
     */
    private final FinishReason finishReason;

    /**
     * Time from start of generation to first token produced, in milliseconds.
     */
    private final long firstTokenLatencyMs;

    /**
     * Total wall-clock generation time in milliseconds.
     */
    private final long generationTimeMs;

    /**
     * Tokens per second throughput (generatedTokenCount / (generationTimeMs / 1000.0)).
     */
    private final double tokensPerSecond;

    /**
     * Decode-only throughput excluding prefill (step 0), in tokens per second.
     */
    private final double decodeTokensPerSecond;

    /**
     * Steady-state throughput after warmup/capture settling, in tokens per second.
     *
     * <p>This is the average over fast-path decode steps 3+.</p>
     */
    private final double steadyStateTokensPerSecond;

    /**
     * Throughput over the settled window, in tokens per second.
     *
     * <p>For the native decode loop this is measured only over the steps after the last
     * step that was not settled ({@link #settledWindowStartStep} on). A step is not settled
     * when any plan forward it ran changed the plan phase, compiled, or ran a segment as
     * warmup, capture or failure, so compile and capture time is never in this number.
     * 0 when the decode never settled ({@link #settledStepCount} == 0).</p>
     */
    private final double lateSteadyStateTokensPerSecond;

    /**
     * First decode step of the settled window, or -1 when the decode never settled.
     */
    @Builder.Default
    private final int settledWindowStartStep = -1;

    /**
     * Decode steps in the settled window that {@link #lateSteadyStateTokensPerSecond} is
     * measured over.
     */
    @Builder.Default
    private final int settledStepCount = 0;

    /**
     * Number of decode steps that were not settled (compilation, capture, warmup or a failed
     * segment in at least one of the step's plan forwards).
     */
    @Builder.Default
    private final int warmupStepCount = 0;

    /**
     * Maximum wall-clock time (ms) of any single warmup step.
     * Useful for understanding the worst-case compilation overhead.
     */
    @Builder.Default
    private final long maxWarmupStepMs = 0;

    /**
     * Total wall-clock time (ms) spent in steps that were not settled (compilation/capture).
     */
    @Builder.Default
    private final long totalWarmupMs = 0;

    /**
     * Log probabilities for each generated token (if requested).
     */
    private final List<Double> logProbs;

    /**
     * Detailed per-token log probabilities and optional top-K alternatives (OpenAI {@code logprobs} / {@code top_logprobs}).
     */
    @Builder.Default
    private final List<TokenLogprob> tokenLogprobs = Collections.emptyList();

    @Data
    @Builder
    public static class TopLogprob {
        private final String token;
        private final int tokenId;
        private final double logprob;
    }

    @Data
    @Builder
    public static class TokenLogprob {
        private final String token;
        private final int tokenId;
        private final double logprob;
        @Builder.Default
        private final List<TopLogprob> topLogprobs = Collections.emptyList();
    }

    // ==================== Speculative Decoding Statistics ====================

    /**
     * Total number of speculative tokens proposed across all steps.
     */
    @Builder.Default
    private final int totalSpeculativeTokens = 0;

    /**
     * Total number of speculative tokens accepted (matched model's greedy output).
     */
    @Builder.Default
    private final int totalAcceptedTokens = 0;

    /**
     * Number of speculative decode steps executed.
     */
    @Builder.Default
    private final int speculativeSteps = 0;

    /**
     * Average acceptance rate (totalAcceptedTokens / totalSpeculativeTokens).
     */
    @Builder.Default
    private final double averageAcceptanceRate = 0.0;

    /**
     * Effective tokens per second accounting for multi-token steps.
     * For speculative decoding: total tokens / wall time, where each step
     * may produce multiple tokens.
     */
    @Builder.Default
    private final double effectiveTokensPerSecond = 0.0;

    /**
     * Opaque identifier of the {@link GenerationSession} that produced this result, or {@code 0}
     * for results from a one-shot {@code generate(...)} call.
     *
     * <p>Used by {@link GenerationPipeline#continueFrom(GenerationResult, int)} to verify that a
     * result being continued actually belongs to the pipeline's currently-active session, since
     * {@code GenerationResult} is otherwise a pure value object with no session identity.</p>
     */
    @Builder.Default
    private final long sessionId = 0L;

    /**
     * Reason why generation stopped.
     */
    public enum FinishReason {
        /**
         * EOS token was generated.
         */
        EOS,

        /**
         * Maximum token limit reached.
         */
        MAX_TOKENS,

        /**
         * Stop sequence was matched.
         */
        STOP_SEQUENCE,

        /**
         * Generation was cancelled.
         */
        CANCELLED,

        /**
         * An error occurred.
         */
        ERROR,

        /**
         * Generation was stopped early because the model entered a degenerate repetition loop
         * (a "thinking trap") with no natural EOS. Produced either by the explicit opt-in native
         * periodic-tail policy in {@code SamplingConfig}, or by
         * {@link GenerationSession#continueToCompletion(int)} when its Java
         * repetition guard trips. Ordinary generation remains unchanged when the native policy is disabled.
         */
        REPETITION
    }

    /**
     * Create a result for successful EOS termination.
     */
    public static GenerationResult eos(String text, int[] tokenIds, int promptTokens,
                                       long firstTokenLatencyMs, long timeMs) {
        int generated = tokenIds.length;
        return GenerationResult.builder()
                .text(text)
                .tokenIds(tokenIds)
                .generatedTokenCount(generated)
                .promptTokenCount(promptTokens)
                .totalTokenCount(promptTokens + generated)
                .finishReason(FinishReason.EOS)
                .firstTokenLatencyMs(firstTokenLatencyMs)
                .generationTimeMs(timeMs)
                .tokensPerSecond(timeMs > 0 ? (generated * 1000.0 / timeMs) : 0)
                .build();
    }

    /**
     * Create a result for successful EOS termination (backward-compatible overload).
     */
    public static GenerationResult eos(String text, int[] tokenIds, int promptTokens, long timeMs) {
        return eos(text, tokenIds, promptTokens, 0, timeMs);
    }

    /**
     * Create a result for max token limit.
     */
    public static GenerationResult maxTokens(String text, int[] tokenIds, int promptTokens,
                                              long firstTokenLatencyMs, long timeMs) {
        int generated = tokenIds.length;
        return GenerationResult.builder()
                .text(text)
                .tokenIds(tokenIds)
                .generatedTokenCount(generated)
                .promptTokenCount(promptTokens)
                .totalTokenCount(promptTokens + generated)
                .finishReason(FinishReason.MAX_TOKENS)
                .firstTokenLatencyMs(firstTokenLatencyMs)
                .generationTimeMs(timeMs)
                .tokensPerSecond(timeMs > 0 ? (generated * 1000.0 / timeMs) : 0)
                .build();
    }

    /**
     * Create a result for max token limit (backward-compatible overload).
     */
    public static GenerationResult maxTokens(String text, int[] tokenIds, int promptTokens, long timeMs) {
        return maxTokens(text, tokenIds, promptTokens, 0, timeMs);
    }

    /**
     * Create a result for stop sequence match.
     */
    public static GenerationResult stopSequence(String text, int[] tokenIds, int promptTokens,
                                                 long firstTokenLatencyMs, long timeMs) {
        int generated = tokenIds.length;
        return GenerationResult.builder()
                .text(text)
                .tokenIds(tokenIds)
                .generatedTokenCount(generated)
                .promptTokenCount(promptTokens)
                .totalTokenCount(promptTokens + generated)
                .finishReason(FinishReason.STOP_SEQUENCE)
                .firstTokenLatencyMs(firstTokenLatencyMs)
                .generationTimeMs(timeMs)
                .tokensPerSecond(timeMs > 0 ? (generated * 1000.0 / timeMs) : 0)
                .build();
    }

    /**
     * Create a result for stop sequence match (backward-compatible overload).
     */
    public static GenerationResult stopSequence(String text, int[] tokenIds, int promptTokens, long timeMs) {
        return stopSequence(text, tokenIds, promptTokens, 0, timeMs);
    }

    /**
     * Check if generation completed normally (EOS or stop sequence).
     */
    public boolean isComplete() {
        return finishReason == FinishReason.EOS || finishReason == FinishReason.STOP_SEQUENCE;
    }

    /**
     * Check if generation was truncated due to max tokens.
     */
    public boolean isTruncated() {
        return finishReason == FinishReason.MAX_TOKENS;
    }

    /**
     * Builder for {@link GenerationResult} (populated by Lombok {@code @Builder}).
     */
    public static class GenerationResultBuilder {}
}
