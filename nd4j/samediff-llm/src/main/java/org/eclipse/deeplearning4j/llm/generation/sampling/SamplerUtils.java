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

package org.eclipse.deeplearning4j.llm.generation.sampling;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.longer.MatchCondition;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SamplingPenalties;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.BooleanIndexing;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.indexing.conditions.Conditions;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Arrays;
import java.util.Random;

/**
 * Utility methods for token sampling operations.
 * Vectorized implementations using ND4J operations.
 *
 * @author Eclipse Deeplearning4j Contributors
 */
public final class SamplerUtils {

    private static final double NEG_INF = Double.NEGATIVE_INFINITY;

    private SamplerUtils() {}

    /**
     * Positive native sampler seed drawn from {@code random}: the same {@code Random} state always
     * yields the same seed, so a seeded host decode is reproducible. Never 0 or negative - the
     * native samplers ({@code resolveTokenSampleSeed}) treat {@code seed <= 0} as a request for a
     * nondeterministic wall-clock stream.
     */
    public static long nativeSeed(Random random) {
        final long seed = random.nextLong() & Long.MAX_VALUE;
        return seed != 0L ? seed : 1L;
    }

    /**
     * The pre-sample stages of the native sampling chain on ONE logits row ({@code [V]} or
     * {@code [1, V]}), in the native order and through the native ops - exactly the eager chain
     * every backend runs for {@code tokenSampleWithPenalties} (Vulkan {@code sampleChain}, CPU/CUDA
     * {@code tokenSampleWithPenalties}): {@code sampling_penalties} (repetition / frequency /
     * presence penalties plus the fused min-p filter, ONE launch) -&gt; {@code typical_p_filter}
     * -&gt; {@code xtc_filter}. Temperature, top-k, top-p and the pick are NOT applied here; pass the
     * result to {@link #sampleFilteredToken} with the SAME {@code seed}.
     *
     * <p>Every stage keeps the shared contract ({@code token_sample_semantics.h}): a masked column
     * stays masked, a penalized unmasked logit saturates and is stored clamped to the dtype's finite
     * unmasked range, and filters store the dtype mask sentinel. No host loop and no
     * device-to-host read.</p>
     *
     * @param row      one logits row; never modified
     * @param sampling sampling configuration (penalties, min-p, typical-p, XTC)
     * @param history  previously generated token ids for the penalties (nullable / empty: no
     *                 penalty applies, exactly the native {@code inputIds} gate)
     * @param seed     native seed for the XTC gate draw; must be the one later passed to
     *                 {@link #sampleFilteredToken} (the native chain shares one root seed)
     * @return {@code row} itself when no pre-sample stage is active, otherwise a new array the
     *         caller owns
     */
    public static INDArray applyPreSampleFilters(INDArray row, SamplingConfig sampling, int[] history,
                                                 long seed) {
        if (!sampling.hasTokenPenalties() || history == null || history.length == 0) {
            return applyPreSampleFilters(row, sampling, (INDArray) null, seed);
        }
        // One small host->device upload of the id history (never of the logits row).
        final INDArray historyIds = Nd4j.createFromArray(history);
        try {
            return applyPreSampleFilters(row, sampling, historyIds, seed);
        } finally {
            historyIds.close();
        }
    }

    /**
     * {@link #applyPreSampleFilters(INDArray, SamplingConfig, int[], long)} with the penalty
     * history already on the device - the decode-loop form: the caller passes the token ids it
     * already holds as an {@link INDArray} (for example the model's {@code input_ids}), so a step
     * moves NO history and NO logits between host and device.
     *
     * <p>Accepts one row ({@code [V]}, {@code [1, V]}) or a batch ({@code [B, V]}); every row is
     * filtered, exactly as the native ops do. {@code historyIds} follows the native
     * {@code sampling_penalties} {@code inputIds} contract: {@code [L]} (or {@code [1, L]}) is the
     * history of EVERY row, {@code [B, L]} is one history per row; INT32 or INT64; ids outside
     * {@code [0, V)} (for example a {@code -1} pad) are not counted.</p>
     *
     * @param logits     logits rows; never modified
     * @param sampling   sampling configuration (penalties, min-p, typical-p, XTC)
     * @param historyIds device-resident token history (nullable / empty: no penalty applies)
     * @param seed       native seed for the XTC gate draw; the same one the pick must use
     * @return {@code logits} itself when no pre-sample stage is active, otherwise a new array the
     *         caller owns
     */
    public static INDArray applyPreSampleFilters(INDArray logits, SamplingConfig sampling, INDArray historyIds,
                                                 long seed) {
        return preSampleStages(logits, sampling, historyIds, seed, StopTokenSuppression.none(), true);
    }

    /**
     * {@link #applyPreSampleFilters(INDArray, SamplingConfig, INDArray, long)} preceded by the
     * native min-new-tokens stop-token suppression - stage 1 of the native pipeline: while
     * {@code stops} is open ({@link StopTokenSuppression#gateOpen}) its ids in {@code [0, V)} are
     * masked before the penalties and filters. The suppression rides on the first active stage's
     * launch (the decode-policy Int-args tail); when no filter stage is active but the suppression
     * masks a column, ONE {@code sampling_penalties} launch with every penalty off carries it, so
     * the returned rows are always suppressed.
     *
     * @return {@code logits} itself when no stage (suppression included) is active, otherwise a
     *         new array the caller owns; {@code logits} is never modified
     */
    public static INDArray applyPreSampleFilters(INDArray logits, SamplingConfig sampling, INDArray historyIds,
                                                 long seed, StopTokenSuppression stops) {
        return preSampleStages(logits, sampling, historyIds, seed, stops, true);
    }

    /**
     * True when {@link #applyPreSampleFilters} runs at least one filter stage (penalties with a
     * non-empty history, min-p, typical-p or XTC) - the stage the stop-token suppression rides on.
     */
    static boolean filterStageActive(SamplingConfig sampling, INDArray historyIds) {
        return filterStageActive(sampling, hasHistory(historyIds));
    }

    private static boolean filterStageActive(SamplingConfig sampling, boolean history) {
        return (sampling.hasTokenPenalties() && history)
                || sampling.hasMinP() || sampling.hasTypicalP() || sampling.hasXtc();
    }

    /**
     * The pre-sample chain of a pick that may be redrawn (a rejected candidate is masked in the
     * returned row and {@link #sampleFilteredToken} runs again): the stop-token suppression rides
     * on the first active filter stage; when no filter stage runs it is NOT applied here - pass
     * {@link #pickSuppression} to {@link #sampleFilteredToken} so every {@code token_sample}
     * launch carries it as its Int-args tail. Either way the suppression costs no launch of its
     * own and nothing crosses to the host.
     *
     * @param row     one logits row; never modified
     * @param history previously generated ids for the penalties (nullable / empty: none)
     * @return {@code row} itself when no filter stage runs, otherwise a new array the caller owns
     */
    public static INDArray applyPreSampleFiltersForPick(INDArray row, SamplingConfig sampling, int[] history,
                                                        long seed, StopTokenSuppression stops) {
        return applyPreSampleFiltersForPick(row, sampling, history, seed, stops, null);
    }

    /**
     * {@link #applyPreSampleFiltersForPick(INDArray, SamplingConfig, int[], long, StopTokenSuppression)}
     * with an optional device token mask (the INT32 packed allow-bitmask of
     * {@link TokenSample#withTokenMask}): like the stop-token suppression it rides on the FIRST
     * active filter stage (the op's optional mask input - cleared tokens read as the dtype mask
     * sentinel, fused with the stage's input read, no extra launch). When no filter stage runs it
     * is NOT applied here: pass {@link #pickTokenMask} to {@link #sampleFilteredToken}.
     *
     * @param tokenMask INT32 {@code [W]} / {@code [1, W]} mask; null = every token allowed
     */
    public static INDArray applyPreSampleFiltersForPick(INDArray row, SamplingConfig sampling, int[] history,
                                                        long seed, StopTokenSuppression stops, INDArray tokenMask) {
        if (!sampling.hasTokenPenalties() || history == null || history.length == 0) {
            return preSampleStages(row, sampling, null, seed, stops, false, tokenMask);
        }
        // One small host->device upload of the id history (never of the logits row).
        final INDArray historyIds = Nd4j.createFromArray(history);
        try {
            return preSampleStages(row, sampling, historyIds, seed, stops, false, tokenMask);
        } finally {
            historyIds.close();
        }
    }

    /**
     * The token mask the {@code token_sample} launch must carry after
     * {@link #applyPreSampleFiltersForPick(INDArray, SamplingConfig, int[], long, StopTokenSuppression, INDArray)}:
     * {@code tokenMask} when no filter stage ran (so the pick applies it), null when a filter
     * stage already did.
     */
    public static INDArray pickTokenMask(SamplingConfig sampling, int[] history, INDArray tokenMask) {
        return filterStageActive(sampling, history != null && history.length > 0) ? null : tokenMask;
    }

    /**
     * A copy of {@code logits} with every token {@code tokenMask} clears set to the dtype mask
     * sentinel (-inf FLOAT/DOUBLE, the finite dtype minimum HALF/BFLOAT16): ONE
     * {@code sampling_penalties} launch with every penalty and min-p off and the mask on its
     * optional input, nothing read back.
     *
     * @return a new array the caller owns; {@code logits} is never modified
     */
    public static INDArray applyTokenMaskCopy(INDArray logits, INDArray tokenMask) {
        if (tokenMask == null) {
            return logits.dup();
        }
        return execSamplingPenalties(logits, null, 1.0, 0.0, 0.0, 0.0, StopTokenSuppression.none(), NO_STOP_IDS,
                tokenMask);
    }

    /**
     * The suppression the {@code token_sample} launch must carry after
     * {@link #applyPreSampleFiltersForPick}: {@code stops} when no filter stage ran (so the pick
     * applies it), {@link StopTokenSuppression#none()} when a filter stage already did.
     */
    public static StopTokenSuppression pickSuppression(SamplingConfig sampling, int[] history,
                                                       StopTokenSuppression stops) {
        return filterStageActive(sampling, history != null && history.length > 0)
                ? StopTokenSuppression.none() : stops;
    }

    /**
     * The stop-token suppression ALONE, for a caller that must read the suppressed row before
     * any other stage (a host-side constraint masker): ONE {@code sampling_penalties} launch with
     * every penalty and min-p off carrying the Int-args tail, which writes a fresh suppressed copy
     * - so it replaces, not adds to, the row copy such a caller makes anyway.
     *
     * @param logits logits rows; never modified
     * @return a new array the caller owns (a plain copy when {@code stops} masks no column)
     */
    public static INDArray suppressStopTokensCopy(INDArray logits, StopTokenSuppression stops) {
        final long[] stopIds = stopIdsFor(stops, logits);
        if (stopIds.length == 0) {
            return logits.dup();
        }
        return execSamplingPenalties(logits, null, 1.0, 0.0, 0.0, 0.0, stops, stopIds);
    }

    /**
     * The pre-sample chain with the stop-token suppression on the FIRST launched stage.
     * {@code suppressWithoutFilters} decides what happens when no filter stage is active: true
     * runs the suppression as its own penalties-off {@code sampling_penalties} launch, false
     * leaves it to the caller, which attaches it to the {@code token_sample} launch (no extra
     * launch) - see {@link #filterStageActive}.
     */
    static INDArray preSampleStages(INDArray logits, SamplingConfig sampling, INDArray historyIds, long seed,
                                    StopTokenSuppression stops, boolean suppressWithoutFilters) {
        return preSampleStages(logits, sampling, historyIds, seed, stops, suppressWithoutFilters, null);
    }

    /**
     * {@link #preSampleStages(INDArray, SamplingConfig, INDArray, long, StopTokenSuppression, boolean)}
     * with an optional token mask that, like the suppression, rides on the FIRST launched stage
     * (and, with {@code suppressWithoutFilters}, gets a penalties-off launch of its own when no
     * filter stage runs).
     */
    static INDArray preSampleStages(INDArray logits, SamplingConfig sampling, INDArray historyIds, long seed,
                                    StopTokenSuppression stops, boolean suppressWithoutFilters,
                                    INDArray tokenMask) {
        final boolean history = hasHistory(historyIds);
        final boolean penalties = sampling.hasTokenPenalties() && history;
        final boolean minP = sampling.hasMinP();
        final boolean typicalP = sampling.hasTypicalP();
        final boolean xtc = sampling.hasXtc();
        // Ids of the pending suppression tail; emptied once a launch carries it.
        long[] pendingStops = stopIdsFor(stops, logits);
        // The pending token mask; null once a launch carries it.
        INDArray pendingMask = tokenMask;
        final INDArray row = logits;
        INDArray stage = row;
        if (penalties || minP
                || ((pendingStops.length > 0 || pendingMask != null) && suppressWithoutFilters && !typicalP && !xtc)) {
            // Penalties and min-p are ONE sampling_penalties launch (the native chain's fused
            // stage). With the penalties off the history is only the op's required operand.
            stage = execSamplingPenalties(stage, history ? historyIds : null,
                    penalties ? sampling.getRepetitionPenalty() : 1.0,
                    penalties ? sampling.getFrequencyPenalty() : 0.0,
                    penalties ? sampling.getPresencePenalty() : 0.0,
                    minP ? sampling.getMinP() : 0.0, stops, pendingStops, pendingMask);
            pendingStops = NO_STOP_IDS;
            pendingMask = null;
        }
        if (typicalP) {
            final INDArray filtered = typicalPFilterStage(stage, sampling.getTypicalP(), stops, pendingStops,
                    pendingMask);
            pendingStops = NO_STOP_IDS;
            pendingMask = null;
            if (stage != row && filtered != stage) stage.close();
            stage = filtered;
        }
        if (xtc) {
            final INDArray filtered = xtcFilterSeeded(stage, sampling.getXtcProbability(),
                    sampling.getXtcThreshold(), seed, stops, pendingStops, pendingMask);
            if (stage != row && filtered != stage) stage.close();
            stage = filtered;
        }
        return stage;
    }

    private static final long[] NO_STOP_IDS = new long[0];

    /** The stop ids {@code stops} masks on rows of {@code logits}' last-axis width (empty: none). */
    static long[] stopIdsFor(StopTokenSuppression stops, INDArray logits) {
        if (stops == null || !stops.gateOpen() || logits.rank() == 0) {
            return NO_STOP_IDS;
        }
        return stops.policyTailIds(logits.size(logits.rank() - 1));
    }

    /**
     * The final stage of the native sampling chain: ONE {@code token_sample} launch (temperature
     * by the saturating inverse-temperature multiply, top-k, softmax, top-p, multinomial pick) on
     * a row already filtered by {@link #applyPreSampleFilters}, and ONE scalar readback. The mask
     * decision is taken on the op's input (the raw, pre-temperature logit), so a FLOAT
     * {@code -Float.MAX_VALUE} column at temperature &lt; 1 stays a candidate instead of turning
     * into -inf.
     *
     * <p>Temperature, top-k and top-p go to the op exactly as the device decode paths pass them
     * (non-greedy: the configured temperature, top-k when &gt; 0, top-p when in (0, 1)).</p>
     *
     * @return the sampled id, or the no-candidate id {@code V} (the row length) when every column
     *         is masked - pass it through {@link SampledTokenContract#requireCandidate}
     */
    public static long sampleFilteredToken(INDArray filteredRow, SamplingConfig sampling, long seed) {
        return sampleFilteredToken(filteredRow, sampling, seed, StopTokenSuppression.none());
    }

    /**
     * {@link #sampleFilteredToken(INDArray, SamplingConfig, long)} with the min-new-tokens
     * stop-token suppression carried by the {@code token_sample} launch itself (the decode-policy
     * Int-args tail: the op masks the stop ids in a device-side working copy before sampling, so
     * no extra launch and the input is never written). Pass {@link StopTokenSuppression#none()}
     * when an earlier stage already carried it.
     */
    public static long sampleFilteredToken(INDArray filteredRow, SamplingConfig sampling, long seed,
                                           StopTokenSuppression stops) {
        return sampleFilteredToken(filteredRow, sampling, seed, stops, null);
    }

    /**
     * {@link #sampleFilteredToken(INDArray, SamplingConfig, long, StopTokenSuppression)} with an
     * optional device token mask on the {@code token_sample} launch (its optional input 1): a
     * cleared token reads as the dtype mask sentinel inside the sampling kernel, so the pick equals
     * sampling a masked copy, without the copy. An all-masked row yields {@code V}.
     *
     * @param tokenMask INT32 {@code [W]} mask ({@link TokenSample#withTokenMask}); null = none
     */
    public static long sampleFilteredToken(INDArray filteredRow, SamplingConfig sampling, long seed,
                                           StopTokenSuppression stops, INDArray tokenMask) {
        final INDArray flat = filteredRow.rank() == 1 ? filteredRow : filteredRow.reshape(filteredRow.length());
        final TokenSample op = new TokenSample(flat,
                sampling.getTemperature(),
                sampling.hasTopK() ? sampling.getTopK() : 0,
                sampling.hasTopP() ? sampling.getTopP() : 0.0,
                seed);
        if (tokenMask != null) {
            op.withTokenMask(tokenMask);
        }
        attachStops(op, stops, stopIdsFor(stops, flat));
        final INDArray[] out = Nd4j.exec(op);
        final long token = out[0].getLong(0);
        out[0].close();
        return token;
    }

    /**
     * The whole native sampling chain for ONE logits row: {@link #applyPreSampleFilters} then
     * {@link #sampleFilteredToken} with the same {@code seed}. Same stages, order, seed sharing and
     * results as the native {@code tokenSampleWithPenalties}.
     *
     * @return the sampled id, or {@code V} when every column is masked
     */
    public static long sampleToken(INDArray row, SamplingConfig sampling, int[] history, long seed) {
        return sampleToken(row, sampling, history, seed, StopTokenSuppression.none());
    }

    /**
     * {@link #sampleToken(INDArray, SamplingConfig, int[], long)} with the min-new-tokens
     * stop-token suppression first - the native {@code tokenSamplePolicy} order: suppression,
     * penalties (+ min-p), typical-p, XTC, temperature / top-k / top-p and the pick. The
     * suppression rides on the first launched stage (the {@code token_sample} launch when no
     * filter is active), so it costs no extra launch.
     *
     * @return the sampled id, or {@code V} when every column is masked
     */
    public static long sampleToken(INDArray row, SamplingConfig sampling, int[] history, long seed,
                                   StopTokenSuppression stops) {
        if (!sampling.hasTokenPenalties() || history == null || history.length == 0) {
            return sampleToken(row, sampling, (INDArray) null, seed, stops);
        }
        // One small host->device upload of the id history (never of the logits row).
        final INDArray historyIds = Nd4j.createFromArray(history);
        try {
            return sampleToken(row, sampling, historyIds, seed, stops);
        } finally {
            historyIds.close();
        }
    }

    /**
     * {@link #sampleToken(INDArray, SamplingConfig, int[], long, StopTokenSuppression)} with the
     * penalty history already on the device ({@code [L]} or {@code [1, L]}; null / empty: none).
     */
    public static long sampleToken(INDArray row, SamplingConfig sampling, INDArray historyIds, long seed,
                                   StopTokenSuppression stops) {
        final INDArray filtered = preSampleStages(row, sampling, historyIds, seed, stops, false);
        final StopTokenSuppression pickStops = filterStageActive(sampling, historyIds)
                ? StopTokenSuppression.none() : stops;
        try {
            return sampleFilteredToken(filtered, sampling, seed, pickStops);
        } finally {
            if (filtered != row) filtered.close();
        }
    }

    /**
     * Append the suppression tail to the first op of a step when it masks at least one column
     * ({@code stopIds} from {@link #stopIdsFor}); a closed gate keeps the op's plain arity.
     */
    private static void attachStops(TokenSample op, StopTokenSuppression stops, long[] stopIds) {
        if (stopIds.length > 0) {
            op.withStopTokenSuppression(stops.getMinNewTokens(), stops.policyTailOffset(), stopIds);
        }
    }

    /**
     * Stochastic tokens for a batch under the native sampled-token contract with ONE
     * {@code token_sample} launch (temperature / top-k / top-p / pick) and ONE bulk readback.
     * Accepts {@code [V]}, {@code [B, V]} or {@code [B, S, V]} (the op samples the last sequence
     * position). Every row is passed through {@link SampledTokenContract#requireCandidate}; the
     * first fully masked row raises {@link SampledTokenContract.NoValidCandidateException}.
     *
     * @param seed native seed (see {@link #nativeSeed}); row {@code b} uses the native per-row draw
     */
    public static int[] sampleCandidates(INDArray logits, double temperature, int topK, double topP,
                                         long seed, String loop, int step) {
        return sampleCandidates(logits, temperature, topK, topP, seed, StopTokenSuppression.none(), loop, step);
    }

    /**
     * {@link #sampleCandidates(INDArray, double, int, double, long, String, int)} with the
     * min-new-tokens stop-token suppression carried by the same {@code token_sample} launch (every
     * row, or the last sequence position of {@code [B, S, V]}).
     */
    public static int[] sampleCandidates(INDArray logits, double temperature, int topK, double topP,
                                         long seed, StopTokenSuppression stops, String loop, int step) {
        final long vocabSize = logits.size(logits.rank() - 1);
        final TokenSample op = new TokenSample(logits, temperature, topK, topP, seed);
        attachStops(op, stops, stopIdsFor(stops, logits));
        final INDArray[] out = Nd4j.exec(op);
        final long[] tokens = out[0].rank() == 0 ? new long[]{out[0].getLong(0)} : out[0].toLongVector();
        out[0].close();
        final int[] result = new int[tokens.length];
        for (int b = 0; b < tokens.length; b++) {
            result[b] = SampledTokenContract.requireCandidate(tokens[b], vocabSize, loop, step);
        }
        return result;
    }

    /**
     * Convert logits to probabilities using softmax.
     */
    public static INDArray softmax(INDArray logits) {
        return Nd4j.nn().softmax(logits, logits.rank() == 1 ? 0 : 1);
    }

    /**
     * One element of {@code array} (linear index) without moving the rest of it to the host.
     *
     * <p>On a device backend a host read refreshes the WHOLE buffer's host copy, whatever element
     * asked for it ({@code getDouble} - and {@code getScalar}, which reads through it - on a
     * vocabulary row transfers the row). There the element is copied into a one-element buffer
     * on the device and only that is read back. The CPU backend reads it in place.</p>
     */
    public static double deviceElement(INDArray array, long index) {
        if (Nd4j.getEnvironment().isCPU()) {
            return array.getDouble(index);
        }
        final INDArray flat = array.rank() == 1 ? array : array.reshape(array.length());
        try (INDArray element = flat.get(NDArrayIndex.interval(index, index + 1)).dup()) {
            return element.getDouble(0);
        }
    }

    /**
     * Apply top-K filtering to logits.
     */
    public static INDArray topKFilter(INDArray logits, int k) {
        if (k <= 0) {
            return logits;
        }

        long vocabSize = logits.rank() == 1 ? logits.length() : logits.size(1);
        if (k >= vocabSize) {
            return logits;
        }

        boolean was1D = logits.rank() == 1;
        INDArray input = was1D ? logits.reshape(1, logits.length()) : logits;
        INDArray result = input.dup();

        long batchSize = result.size(0);
        for (int b = 0; b < batchSize; b++) {
            INDArray row = result.getRow(b);

            // Sort to find k-th largest value
            INDArray sorted = Nd4j.sort(row.dup(), false);
            double threshold = deviceElement(sorted, k - 1);
            sorted.close();

            // Set values below threshold to -inf using BooleanIndexing
            BooleanIndexing.replaceWhere(row, NEG_INF, Conditions.lessThan(threshold));
        }

        return was1D ? result.reshape(result.length()) : result;
    }

    /**
     * Apply top-P (nucleus) filtering to logits.
     *
     * <p>Runs on the device: per row, the cutoff (first sorted index whose running mass exceeds
     * {@code p}) is a {@link MatchCondition} count over the monotone cumulative sum, the
     * threshold is ONE scalar read, and the mask is a device select. Only two scalars per row
     * cross to the host; the row itself never does.</p>
     */
    public static INDArray topPFilter(INDArray logits, double p) {
        if (p <= 0 || p >= 1.0) {
            return logits;
        }

        boolean was1D = logits.rank() == 1;
        INDArray input = was1D ? logits.reshape(1, logits.length()) : logits;
        INDArray result = input.dup();

        long batchSize = result.size(0);
        for (int b = 0; b < batchSize; b++) {
            INDArray row = result.getRow(b);

            // Get probabilities for this row
            INDArray probs = softmax(row);

            // Sort probabilities descending and get cumsum
            INDArray sortedProbs = Nd4j.sort(probs.dup(), false);
            INDArray cumsum = sortedProbs.cumsum(0);

            // Cutoff = first index where cumsum > p. The cumsum of non-negative probabilities is
            // non-decreasing, so that index is the number of entries with cumsum <= p (clamped to
            // the last index when the mass never exceeds p). The compare runs on the exact
            // widened cumsum values against the double p, as the former host loop did.
            final long rowLength = cumsum.length();
            final INDArray cumsumWide = cumsum.castTo(DataType.DOUBLE);
            final INDArray withinP = Nd4j.getExecutioner().exec(
                    new MatchCondition(cumsumWide, Conditions.lessThanOrEqual(p)));
            final long cutoffIdx = Math.min(withinP.getLong(0), rowLength - 1);
            withinP.close();
            if (cumsumWide != cumsum) cumsumWide.close();

            final double threshold = deviceElement(sortedProbs, cutoffIdx);

            // Mask every column whose probability is below the threshold, on the device.
            final INDArray belowThreshold = probs.lt(threshold);
            final INDArray masked = row.putWhereWithMask(belowThreshold, NEG_INF);
            row.assign(masked);
            masked.close();
            belowThreshold.close();
            cumsum.close();
            sortedProbs.close();
            probs.close();
        }

        return was1D ? result.reshape(result.length()) : result;
    }

    /**
     * Apply repetition penalty; see {@link #applyTokenPenalties(INDArray, int[], double, double, double)}.
     */
    public static INDArray applyRepetitionPenalty(INDArray logits, int[] generatedTokens, double penalty) {
        return applyTokenPenalties(logits, generatedTokens, penalty, 0.0, 0.0);
    }

    /**
     * Apply repetition, frequency, and presence penalties to the seen-token logits of the FIRST
     * row ({@code [V]} is the row itself; for rank &gt;= 2 the row {@code [0, ..., 0, :]}, the row
     * {@link CompositeSampler#sample} draws from - every other row is copied unchanged).
     *
     * <p>Runs the native {@code sampling_penalties} op on the device - the same op and helper the
     * native decode chain runs on CPU, CUDA and Vulkan ({@code applyLogitPenalties}) - so the
     * logits never leave the device; only the {@code generatedTokens} ids are uploaded. Semantics
     * are the shared contract ({@code token_sample_semantics.h}): every in-range id counts (ids
     * outside {@code [0, V)} are ignored), a MASKED logit (at or below the dtype sentinel) is left
     * untouched, the penalty runs in float with saturation after every step
     * ({@code tokenSamplePenalize}) and the result is stored clamped to the dtype's finite
     * unmasked range ({@code tokenSampleStorePenalized}: {@code +-Float.MAX_VALUE} for FLOAT and
     * DOUBLE, {@code [-65472, 65504]} for HALF, {@code [0xFF7E, 0x7F7F]} for BFLOAT16).</p>
     *
     * @return {@code logits} itself when every penalty is off or there is no history, otherwise a
     *         new array the caller owns; {@code logits} is never modified
     * @throws IllegalArgumentException when the logits are not FLOAT, DOUBLE, HALF or BFLOAT16
     *                                  (the op's type list)
     */
    public static INDArray applyTokenPenalties(INDArray logits, int[] generatedTokens,
                                               double repetitionPenalty,
                                               double frequencyPenalty,
                                               double presencePenalty) {
        if (!penaltiesActive(repetitionPenalty, frequencyPenalty, presencePenalty)
                || generatedTokens == null || generatedTokens.length == 0) {
            return logits;
        }
        CompositeSampler.requireSamplerLogits(logits);
        final INDArray historyIds = Nd4j.createFromArray(generatedTokens);
        try {
            if (logits.rank() <= 1) {
                return execSamplingPenalties(logits, historyIds, repetitionPenalty, frequencyPenalty,
                        presencePenalty, 0.0);
            }
            // First-row contract: copy the input once on the device, then let the op read the
            // input's first row and write the penalized row straight into the copy's first row
            // (input and output never alias).
            final INDArray result = logits.dup();
            final INDArray source = logits.tensorAlongDimension(0, logits.rank() - 1);
            final INDArray target = result.tensorAlongDimension(0, result.rank() - 1);
            final SamplingPenalties op = new SamplingPenalties(source, historyIds, repetitionPenalty,
                    frequencyPenalty, presencePenalty, 0.0);
            op.addOutputArgument(target);
            Nd4j.exec(op);
            return result;
        } finally {
            historyIds.close();
        }
    }

    /**
     * Repetition, frequency and presence penalties for EVERY logits row with a device-resident
     * history - the decode-loop form: nothing is read back and nothing but the op launch happens.
     * One native {@code sampling_penalties} launch with the same contract as
     * {@link #applyTokenPenalties(INDArray, int[], double, double, double)}.
     *
     * @param logits     {@code [V]}, {@code [B, V]} (or {@code [B, S, V]}: the op penalizes the
     *                   last sequence position)
     * @param historyIds {@code [L]} / {@code [1, L]} (shared by every row) or {@code [B, L]} (per
     *                   row), INT32 or INT64; ids outside {@code [0, V)} are not counted
     * @return {@code logits} itself when every penalty is off or the history is empty, otherwise a
     *         new array the caller owns; {@code logits} is never modified
     */
    public static INDArray applyTokenPenalties(INDArray logits, INDArray historyIds,
                                               double repetitionPenalty,
                                               double frequencyPenalty,
                                               double presencePenalty) {
        if (!penaltiesActive(repetitionPenalty, frequencyPenalty, presencePenalty) || !hasHistory(historyIds)) {
            return logits;
        }
        CompositeSampler.requireSamplerLogits(logits);
        return execSamplingPenalties(logits, historyIds, repetitionPenalty, frequencyPenalty, presencePenalty, 0.0);
    }

    /**
     * {@link #applyTokenPenalties(INDArray, INDArray, double, double, double)} with the penalties
     * of {@code sampling}.
     */
    public static INDArray applyTokenPenalties(INDArray logits, INDArray historyIds, SamplingConfig sampling) {
        return applyTokenPenalties(logits, historyIds, sampling.getRepetitionPenalty(),
                sampling.getFrequencyPenalty(), sampling.getPresencePenalty());
    }

    /**
     * The native GREEDY policy's pre-pick stages ({@code tokenSamplePolicy}): the min-new-tokens
     * stop-token suppression, then the repetition / frequency / presence penalties of
     * {@code sampling} - ONE {@code sampling_penalties} launch carrying both (min-p, typical-p and
     * XTC are sampling filters and are not applied). Nothing runs when neither is active.
     *
     * @param sampling penalties; {@code null} = none
     * @return {@code logits} itself when nothing is active, otherwise a new array the caller owns
     */
    public static INDArray applyTokenPenalties(INDArray logits, INDArray historyIds, SamplingConfig sampling,
                                               StopTokenSuppression stops) {
        final boolean penalties = sampling != null && sampling.hasTokenPenalties() && hasHistory(historyIds);
        final long[] stopIds = stopIdsFor(stops, logits);
        if (!penalties && stopIds.length == 0) {
            return logits;
        }
        CompositeSampler.requireSamplerLogits(logits);
        return execSamplingPenalties(logits, penalties ? historyIds : null,
                penalties ? sampling.getRepetitionPenalty() : 1.0,
                penalties ? sampling.getFrequencyPenalty() : 0.0,
                penalties ? sampling.getPresencePenalty() : 0.0,
                0.0, stops, stopIds);
    }

    /** True when {@code sampling} has a token penalty and {@code historyIds} a token to count. */
    static boolean tokenPenaltiesActive(SamplingConfig sampling, INDArray historyIds) {
        return sampling != null && sampling.hasTokenPenalties() && hasHistory(historyIds);
    }

    private static boolean penaltiesActive(double repetitionPenalty, double frequencyPenalty,
                                           double presencePenalty) {
        return repetitionPenalty != 1.0 || frequencyPenalty != 0.0 || presencePenalty != 0.0;
    }

    /** The native {@code inputIds} gate: a null or empty history penalizes nothing. */
    static boolean hasHistory(INDArray historyIds) {
        return historyIds != null && !historyIds.isEmpty() && historyIds.length() > 0;
    }

    private static INDArray execSamplingPenalties(INDArray logits, INDArray historyIds, double repetitionPenalty,
                                                  double frequencyPenalty, double presencePenalty, double minP) {
        return execSamplingPenalties(logits, historyIds, repetitionPenalty, frequencyPenalty, presencePenalty,
                minP, StopTokenSuppression.none(), NO_STOP_IDS);
    }

    /**
     * ONE native {@code sampling_penalties} launch into a new output array. {@code historyIds}
     * null means "no history": the op still needs an inputIds operand, so a {@code [1]} INT64
     * {@code {-1}} (an id the counts stage ignores) is passed - the same no-history operand the
     * native Vulkan chain binds; callers pass the penalties as their off values then. A non-empty
     * {@code stopIds} ({@link #stopIdsFor}) attaches the stop-token suppression, which the op
     * runs before the penalties.
     */
    private static INDArray execSamplingPenalties(INDArray logits, INDArray historyIds, double repetitionPenalty,
                                                  double frequencyPenalty, double presencePenalty, double minP,
                                                  StopTokenSuppression stops, long[] stopIds) {
        return execSamplingPenalties(logits, historyIds, repetitionPenalty, frequencyPenalty, presencePenalty, minP,
                stops, stopIds, null);
    }

    /**
     * {@link #execSamplingPenalties(INDArray, INDArray, double, double, double, double,
     * StopTokenSuppression, long[])} with an optional token mask on the op's input 2 (cleared
     * tokens masked in the op's input copy, before the suppression and the penalties).
     */
    private static INDArray execSamplingPenalties(INDArray logits, INDArray historyIds, double repetitionPenalty,
                                                  double frequencyPenalty, double presencePenalty, double minP,
                                                  StopTokenSuppression stops, long[] stopIds, INDArray tokenMask) {
        // `owned` is the array this call allocated (the placeholder or a device-side cast of an
        // id dtype the op does not take); a view of the caller's history is never closed.
        final INDArray owned;
        final INDArray ids;
        if (historyIds == null) {
            owned = Nd4j.createFromArray(new long[]{-1L});
            ids = owned;
        } else {
            final DataType idsType = historyIds.dataType();
            owned = idsType == DataType.INT || idsType == DataType.LONG ? null : historyIds.castTo(DataType.LONG);
            ids = penaltyIdsForRows(owned != null ? owned : historyIds, penaltyRows(logits));
        }
        try {
            final SamplingPenalties op = new SamplingPenalties(logits, ids, repetitionPenalty, frequencyPenalty,
                    presencePenalty, minP);
            if (tokenMask != null) {
                op.withTokenMask(tokenMask);
            }
            if (stopIds.length > 0) {
                op.withStopTokenSuppression(stops.getMinNewTokens(), stops.policyTailOffset(), stopIds);
            }
            return Nd4j.exec(op)[0];
        } finally {
            if (owned != null) owned.close();
        }
    }

    /** Rows the native op penalizes: 1 for {@code [V]}, B for {@code [B, V]} and {@code [B, S, V]}. */
    private static long penaltyRows(INDArray logits) {
        return logits.rank() <= 1 ? 1L : logits.size(0);
    }

    /**
     * The native op reads a rank-2 {@code inputIds} as one history PER logits row (row stride
     * {@code ids.stride(0)}). A {@code [1, L]} history (a single sequence's {@code input_ids})
     * is the history of every row, so it is passed as the rank-1 {@code [L]} view (row stride 0);
     * a {@code [B, L]} history must match the B logits rows.
     */
    private static INDArray penaltyIdsForRows(INDArray ids, long rows) {
        if (ids.rank() != 2) {
            return ids;
        }
        if (ids.size(0) == 1) {
            return ids.reshape(ids.length());
        }
        if (ids.size(0) != rows) {
            throw new IllegalArgumentException("sampling penalties: a rank-2 history needs one row per logits row "
                    + "(or a single shared row), got history shape " + Arrays.toString(ids.shape())
                    + " for " + rows + " logits rows");
        }
        return ids;
    }

    /**
     * Apply typical-p (locally typical sampling) filtering to logits.
     *
     * Algorithm (Meister et al. 2023):
     *   1. p = softmax(logits)
     *   2. H = -sum_i p_i * log(p_i)  (Shannon entropy)
     *   3. deviation_i = |(-log p_i) - H|
     *   4. Sort by deviation ascending; accumulate mass until &gt;= typicalP
     *   5. Mask the rest to -inf
     *
     * typicalP in (0, 1) enables; 1.0 is a no-op.
     *
     * @param logits   rank-1 [vocabSize] or rank-2 [batch, vocabSize]
     * @param typicalP cumulative probability mass to keep (1.0 = disabled)
     * @return filtered logits (new array)
     */
    public static INDArray typicalPFilter(INDArray logits, double typicalP) {
        if (typicalP >= 1.0 || typicalP <= 0.0) return logits;

        boolean was1D = logits.rank() == 1;
        INDArray input = was1D ? logits.reshape(1, logits.length()) : logits;
        // Route to the generated NN op. Dtype-preserving: double stays double, float stays float —
        // the op's AccType kernels accumulate in the element type. Replaces the former hardcoded-float
        // toFloatVector() reimplementation (single source of truth).
        INDArray output = Nd4j.nn().typicalPFilter(input, typicalP);
        return was1D ? output.reshape(output.length()) : output;
    }

    /**
     * {@link #typicalPFilter} as a chain stage: a non-empty {@code stopIds} ({@link #stopIdsFor})
     * attaches the stop-token suppression, which the op runs before the filter.
     */
    private static INDArray typicalPFilterStage(INDArray logits, double typicalP, StopTokenSuppression stops,
                                                long[] stopIds, INDArray tokenMask) {
        if (stopIds.length == 0 && tokenMask == null) {
            return typicalPFilter(logits, typicalP);
        }
        final boolean was1D = logits.rank() == 1;
        final INDArray input = was1D ? logits.reshape(1, logits.length()) : logits;
        final TypicalPFilter op = new TypicalPFilter(input, typicalP);
        if (tokenMask != null) {
            op.withTokenMask(tokenMask);
        }
        if (stopIds.length > 0) {
            op.withStopTokenSuppression(stops.getMinNewTokens(), stops.policyTailOffset(), stopIds);
        }
        final INDArray output = Nd4j.exec(op)[0];
        return was1D ? output.reshape(output.length()) : output;
    }

    /**
     * Apply XTC (Exclude Top Choices) sampling filter to logits.
     *
     * With probability xtcProbability: among tokens whose softmax probability &gt;= xtcThreshold,
     * if there are &gt;= 2 such tokens, mask all EXCEPT the lowest-probability one.
     * This encourages diversity by excluding the most confident choices.
     *
     * With probability (1 - xtcProbability) the logits are returned unchanged.
     *
     * @param logits          rank-1 [vocabSize] or rank-2 [batch, vocabSize]
     * @param xtcProbability  probability of applying XTC (0 = never, 1 = always)
     * @param xtcThreshold    minimum softmax probability to qualify for exclusion (default 0.1)
     * @param random          RNG source; pass {@code new Random(seed)} for reproducibility
     * @return filtered logits (new array if modified, same reference otherwise)
     */
    public static INDArray xtcFilter(INDArray logits, double xtcProbability, double xtcThreshold,
                                     Random random) {
        if (xtcProbability <= 0.0) return logits;
        // The op's apply/skip gate is the shared native draw (tokenSampleUniform, XTC gate index);
        // the seed is derived from the caller's Random so the same Random state gives the same
        // output. nativeSeed keeps it positive: a seed <= 0 would ask the native side for a
        // nondeterministic wall-clock stream.
        return xtcFilterSeeded(logits, xtcProbability, xtcThreshold, nativeSeed(random));
    }

    /** {@link #xtcFilter} with an explicit native seed (see {@link #nativeSeed}). */
    private static INDArray xtcFilterSeeded(INDArray logits, double xtcProbability, double xtcThreshold,
                                            long seed) {
        return xtcFilterSeeded(logits, xtcProbability, xtcThreshold, seed, StopTokenSuppression.none(), NO_STOP_IDS,
                null);
    }

    /**
     * {@link #xtcFilterSeeded(INDArray, double, double, long)} as a chain stage: a non-empty
     * {@code stopIds} ({@link #stopIdsFor}) attaches the stop-token suppression, which the op runs
     * before the filter.
     */
    private static INDArray xtcFilterSeeded(INDArray logits, double xtcProbability, double xtcThreshold,
                                            long seed, StopTokenSuppression stops, long[] stopIds,
                                            INDArray tokenMask) {
        if (xtcProbability <= 0.0) return logits;
        boolean was1D = logits.rank() == 1;
        INDArray input = was1D ? logits.reshape(1, logits.length()) : logits;
        final INDArray output;
        if (stopIds.length == 0 && tokenMask == null) {
            output = Nd4j.nn().xtcFilter(input, xtcProbability, xtcThreshold, seed);
        } else {
            final XtcFilter op = new XtcFilter(input, xtcProbability, xtcThreshold, seed);
            if (tokenMask != null) {
                op.withTokenMask(tokenMask);
            }
            if (stopIds.length > 0) {
                op.withStopTokenSuppression(stops.getMinNewTokens(), stops.policyTailOffset(), stopIds);
            }
            output = Nd4j.exec(op)[0];
        }
        return was1D ? output.reshape(output.length()) : output;
    }

    /**
     * Sample a token using cumulative probability.
     *
     * <p>Runs on the device: the double-precision cumulative sum is non-decreasing, so the first
     * index whose running mass reaches the draw {@code r} is the number of entries whose
     * running mass is below {@code r} - one {@link MatchCondition} count, ONE scalar readback.
     * The probabilities never leave the device. A draw past the total mass returns the last
     * index.</p>
     */
    public static int multinomialSample(INDArray probs, Random random) {
        INDArray flat = probs.rank() == 1 ? probs : probs.reshape(probs.length());
        final long length = flat.length();
        final double r = random.nextDouble();
        final INDArray wide = flat.castTo(DataType.DOUBLE);
        final INDArray cumsum = wide.cumsum(0);
        try {
            final INDArray below = Nd4j.getExecutioner().exec(new MatchCondition(cumsum, Conditions.lessThan(r)));
            final long firstReaching = below.getLong(0);
            below.close();
            return (int) Math.min(firstReaching, length - 1);
        } finally {
            cumsum.close();
            if (wide != flat) wide.close();
        }
    }

    /**
     * Batch multinomial sampling.
     */
    public static int[] multinomialSampleBatch(INDArray probs, Random random) {
        if (probs.rank() == 1) {
            return new int[]{multinomialSample(probs, random)};
        }

        int batchSize = (int) probs.size(0);
        int[] result = new int[batchSize];

        for (int b = 0; b < batchSize; b++) {
            result[b] = multinomialSample(probs.getRow(b), random);
        }

        return result;
    }

    /**
     * Argmax - find the index of the maximum value.
     *
     * Uses GPU-side argmax to avoid transferring the entire logits tensor to host.
     * getInt(0) implicitly syncs if needed before the D2H read.
     */
    public static int argmax(INDArray logits) {
        INDArray flat = logits.rank() == 1 ? logits : logits.reshape(logits.length());
        INDArray result = Nd4j.argMax(flat);
        int idx = result.getInt(0);
        result.close();
        return idx;
    }

    /**
     * Greedy token for ONE logits row under the native sampled-token contract: runs the
     * {@code token_sample} op in greedy mode (masked columns are never candidates, exact ties go
     * to the lowest index) and returns its single INT64 result - the same one-kernel,
     * one-scalar-readback cost as {@link #argmax(INDArray)}.
     *
     * <p>Unlike {@link #argmax(INDArray)} (a raw index-of-max, also used on probabilities), a row
     * whose columns are ALL masked yields the no-candidate id {@code V} (the row length), never
     * token 0. Callers must pass the result through
     * {@link SampledTokenContract#requireCandidate} before it reaches any consumer.</p>
     *
     * @param logitsRow rank-1 {@code [vocabSize]} logits (a contiguous row view is fine)
     */
    public static long greedyToken(INDArray logitsRow) {
        return greedyToken(logitsRow, StopTokenSuppression.none());
    }

    /**
     * {@link #greedyToken(INDArray)} with the min-new-tokens stop-token suppression carried by the
     * same {@code token_sample} launch - the native GREEDY policy masks the stop ids before the
     * argmax, so a suppressed EOS can never be picked while another column is unmasked.
     */
    public static long greedyToken(INDArray logitsRow, StopTokenSuppression stops) {
        return greedyToken(logitsRow, stops, null);
    }

    /**
     * {@link #greedyToken(INDArray, StopTokenSuppression)} with an optional device token mask on
     * the same {@code token_sample} launch: cleared tokens are never candidates (they read as the
     * dtype mask sentinel), ties still go to the lowest index, and a row whose allowed columns are
     * all masked yields {@code V}. One launch, one scalar readback - the logits never leave the
     * device.
     *
     * @param tokenMask INT32 {@code [W]} mask ({@link TokenSample#withTokenMask}); null = none
     */
    public static long greedyToken(INDArray logitsRow, StopTokenSuppression stops, INDArray tokenMask) {
        INDArray row = logitsRow.rank() == 1 ? logitsRow : logitsRow.reshape(logitsRow.length());
        final TokenSample op = new TokenSample(row);
        if (tokenMask != null) {
            op.withTokenMask(tokenMask);
        }
        attachStops(op, stops, stopIdsFor(stops, row));
        INDArray[] out = Nd4j.exec(op);
        long token = out[0].getLong(0);
        out[0].close();
        return token;
    }

    /**
     * Greedy tokens for a batch under the native sampled-token contract, with ONE
     * {@code token_sample} launch and ONE bulk device-to-host read (the same cost as
     * {@link #argmaxBatch(INDArray)}).
     *
     * <p>Accepts {@code [V]} (one token), {@code [B, V]} (one token per row; row/element strided
     * views are read in place, no dup) or {@code [B, S, V]} (the native op selects the last
     * sequence position, so callers need not slice it). An all-masked row yields the no-candidate
     * id {@code V}; pass the result through {@link SampledTokenContract#requireCandidate} (or use
     * {@link #greedyCandidates}).</p>
     */
    public static long[] greedyTokens(INDArray logits) {
        return greedyTokens(logits, StopTokenSuppression.none());
    }

    /**
     * {@link #greedyTokens(INDArray)} with the min-new-tokens stop-token suppression carried by
     * the same {@code token_sample} launch (every row; the last sequence position of
     * {@code [B, S, V]}).
     */
    public static long[] greedyTokens(INDArray logits, StopTokenSuppression stops) {
        if (logits.rank() == 1) {
            return new long[]{greedyToken(logits, stops)};
        }
        final TokenSample op = new TokenSample(logits);
        attachStops(op, stops, stopIdsFor(stops, logits));
        INDArray[] out = Nd4j.exec(op);
        long[] tokens = out[0].toLongVector();
        out[0].close();
        return tokens;
    }

    /**
     * {@link #greedyToken} followed by {@link SampledTokenContract#requireCandidate}: the greedy
     * id for one logits row ({@code [V]} or {@code [1, V]}), or {@link
     * SampledTokenContract.NoValidCandidateException} when every column is masked.
     */
    public static int greedyCandidate(INDArray logitsRow, String loop, int step) {
        return greedyCandidate(logitsRow, StopTokenSuppression.none(), loop, step);
    }

    /** {@link #greedyCandidate(INDArray, String, int)} with the stop-token suppression. */
    public static int greedyCandidate(INDArray logitsRow, StopTokenSuppression stops, String loop, int step) {
        final long vocabSize = logitsRow.size(logitsRow.rank() - 1);
        return SampledTokenContract.requireCandidate(greedyToken(logitsRow, stops), vocabSize, loop, step);
    }

    /**
     * {@link #greedyTokens} followed by {@link SampledTokenContract#requireCandidate} on every row;
     * the first fully masked row raises {@link SampledTokenContract.NoValidCandidateException}.
     */
    public static int[] greedyCandidates(INDArray logits, String loop, int step) {
        return greedyCandidates(logits, StopTokenSuppression.none(), loop, step);
    }

    /** {@link #greedyCandidates(INDArray, String, int)} with the stop-token suppression. */
    public static int[] greedyCandidates(INDArray logits, StopTokenSuppression stops, String loop, int step) {
        final long vocabSize = logits.size(logits.rank() - 1);
        long[] tokens = greedyTokens(logits, stops);
        int[] result = new int[tokens.length];
        for (int b = 0; b < tokens.length; b++) {
            result[b] = SampledTokenContract.requireCandidate(tokens[b], vocabSize, loop, step);
        }
        return result;
    }

    /**
     * Batch argmax - find the index of the maximum value for each row.
     *
     * Uses GPU-side argmax (Nd4j.argMax) to avoid transferring the entire logits
     * tensor to host. Only the result indices (one int per batch) are transferred
     * via a single bulk toIntVector() call instead of O(batchSize) getInt() calls.
     * Input is dup'd to ensure contiguity (argMax has issues with views).
     */
    public static int[] argmaxBatch(INDArray logits) {
        if (logits.rank() == 1) {
            return new int[]{argmax(logits)};
        }
        // Ensure contiguous — argMax has issues with views/non-contiguous arrays
        INDArray contiguous = logits.isView() ? logits.dup() : logits;
        try {
            INDArray indices = Nd4j.argMax(contiguous, 1);
            int[] result = indices.toIntVector();
            indices.close();
            return result;
        } finally {
            if (contiguous != logits) {
                contiguous.close();
            }
        }
    }

    /**
     * Normalize logits.
     */
    public static INDArray normalizeLogits(INDArray logits) {
        if (logits.rank() == 1) {
            return logits.sub(logits.maxNumber());
        } else {
            INDArray maxVal = logits.max(true, 1);
            return logits.sub(maxVal);
        }
    }

    /**
     * Log-softmax computation.
     */
    public static INDArray logSoftmax(INDArray logits) {
        boolean was1D = logits.rank() == 1;
        INDArray input = was1D ? logits.reshape(1, logits.length()) : logits;

        INDArray maxVal = input.max(true, 1);
        INDArray shifted = input.sub(maxVal);
        INDArray expShifted = Transforms.exp(shifted);
        INDArray sumExp = expShifted.sum(true, 1);
        INDArray logSumExp = Transforms.log(sumExp);
        INDArray result = shifted.sub(logSumExp);

        return was1D ? result.reshape(result.length()) : result;
    }

    /**
     * Entropy computation: H = -sum(p * log(p))
     */
    public static double entropy(INDArray probs) {
        INDArray flat = probs.rank() == 1 ? probs : probs.reshape(probs.length());
        INDArray logProbs = Transforms.log(flat.add(1e-10));
        INDArray pLogP = flat.mul(logProbs);
        return -pLogP.sumNumber().doubleValue();
    }

    /**
     * Check if probability distribution is valid.
     */
    public static boolean isValidDistribution(INDArray probs, double tolerance) {
        double sum = probs.sumNumber().doubleValue();
        double min = probs.minNumber().doubleValue();
        return min >= 0 && Math.abs(sum - 1.0) <= tolerance;
    }

    /**
     * Get top-K indices and values.
     */
    public static INDArray[] topK(INDArray logits, int k) {
        k = (int) Math.min(k, logits.length());

        INDArray[] sortResult = Nd4j.sortWithIndices(logits.dup(), 0, false);
        INDArray sortedIndices = sortResult[0];
        INDArray sortedValues = sortResult[1];

        INDArray topIndices = sortedIndices.get(NDArrayIndex.interval(0, k));
        INDArray topValues = sortedValues.get(NDArrayIndex.interval(0, k));

        return new INDArray[]{topIndices, topValues};
    }
}
