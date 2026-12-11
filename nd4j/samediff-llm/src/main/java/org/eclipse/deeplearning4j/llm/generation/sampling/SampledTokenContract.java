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

import java.util.Arrays;

/**
 * Host-side mirror of the native sampled-token contract
 * ({@code libnd4j/include/ops/declarable/helpers/token_sample_semantics.h}).
 *
 * <p>A logits column at or below the dtype mask sentinel ({@code -infOrMax<T>}: -inf for
 * FLOAT/DOUBLE, -65504 for HALF, -(2 - 2^-7) * 2^127 for BFLOAT16) is masked and is never a
 * candidate. A row with no unmasked column has no valid candidate: the native
 * {@code token_sample} op (CPU, CUDA and Vulkan) returns the vocabulary size {@code V} for it,
 * and every native decode loop rejects any id outside {@code [0, V)} with an explicit error
 * before the id reaches a callback, stop check, output buffer, {@code input_ids} or embedding
 * gather. The Java decode loops apply the same terminal rule through this class, so the
 * no-candidate id is never remapped to token 0 and never indexes an embedding table.</p>
 */
public final class SampledTokenContract {

    /** Raised when a sampler yields the no-candidate id {@code V} (every logit masked). */
    public static final class NoValidCandidateException extends IllegalStateException {
        private final long vocabSize;
        private final int step;

        public NoValidCandidateException(String message, long vocabSize, int step) {
            super(message);
            this.vocabSize = vocabSize;
            this.step = step;
        }

        public long getVocabSize() {
            return vocabSize;
        }

        public int getStep() {
            return step;
        }
    }

    private SampledTokenContract() {
    }

    /**
     * The value every native filter stage stores into a masked column of a {@code logitsType}
     * buffer ({@code -sd::DataTypeUtils::infOrMax<T>()}), widened to double.
     */
    public static double maskSentinel(DataType logitsType) {
        switch (logitsType) {
            case FLOAT:
            case DOUBLE:
                return Double.NEGATIVE_INFINITY;
            case HALF:
                return -65504.0;
            case BFLOAT16:
                return Float.intBitsToFloat(0xFF7F0000);
            default:
                throw new IllegalArgumentException(
                        "SampledTokenContract: not a sampler logits dtype: " + logitsType);
        }
    }

    /**
     * Mirrors {@code tokenSampleIsMasked<T>}: a raw (pre-temperature) logit read from a
     * {@code logitsType} buffer is masked iff it is NaN or at or below {@link #maskSentinel}. NaN
     * is never a candidate (INC-513f's named exception to the NaN-first rule), so a partially-NaN
     * row samples the same wherever its NaN sits.
     */
    public static boolean isMasked(double logit, DataType logitsType) {
        return Double.isNaN(logit) || logit <= maskSentinel(logitsType);
    }

    /**
     * Clamps a penalized logit to the finite, UNMASKED range of a {@code logitsType} buffer
     * ({@code tokenSampleStorePenalized<T>}): {@code +-Float.MAX_VALUE} for FLOAT AND DOUBLE (the
     * native penalty runs in float - {@code tokenSamplePenalize} - so a penalized DOUBLE logit
     * is a float value stored widened; the sentinel of both is -inf), {@code [-65472, 65504]}
     * for HALF (-65504 is the sentinel) and {@code [0xFF7E, 0x7F7F]} for BFLOAT16 (-max is the
     * sentinel). Both bounds are exact values of the type, so storing the result keeps it finite
     * and unmasked; any value already inside the range is returned unchanged, and NaN passes
     * through.
     */
    public static double clampUnmaskedStore(double value, DataType logitsType) {
        final double highest;
        final double lowest;
        switch (logitsType) {
            case FLOAT:
                highest = Float.MAX_VALUE;
                lowest = -Float.MAX_VALUE;
                break;
            case DOUBLE:
                highest = Double.MAX_VALUE;
                lowest = -Double.MAX_VALUE;
                break;
            case HALF:
                highest = 65504.0;
                lowest = -65472.0;
                break;
            case BFLOAT16:
                highest = Float.intBitsToFloat(0x7F7F0000);
                lowest = Float.intBitsToFloat(0xFF7E0000);
                break;
            default:
                throw new IllegalArgumentException(
                        "SampledTokenContract: not a sampler logits dtype: " + logitsType);
        }
        if (value > highest) {
            return highest;
        }
        if (value < lowest) {
            return lowest;
        }
        return value;
    }

    /**
     * Same terminal text as the native {@code autoregressive_decode} readback check.
     */
    public static String outOfRangeMessage(String loop, long token, int step, long vocabSize) {
        return loop + ": token_sample returned token " + token + " at step " + step
                + ", outside [0," + vocabSize + "). "
                + (token == vocabSize
                        ? "Every logit in the row is masked (stop suppression or filters left no "
                          + "valid candidate); generation cannot continue."
                        : "The sampler produced an invalid token id.");
    }

    /**
     * Returns {@code token} when it lies in {@code [0, vocabSize)}. The no-candidate id
     * ({@code token == vocabSize}) raises {@link NoValidCandidateException}; any other
     * out-of-range id raises {@link IllegalStateException}. Call this before the id reaches any
     * consumer (output list, tokenizer, stop check, embedding lookup, input_ids).
     */
    public static int requireCandidate(long token, long vocabSize, String loop, int step) {
        if (vocabSize <= 0) {
            throw new IllegalArgumentException(loop + ": vocabulary size must be positive, got " + vocabSize);
        }
        if (token >= 0 && token < vocabSize) {
            return (int) token;
        }
        String message = outOfRangeMessage(loop, token, step, vocabSize);
        if (token == vocabSize) {
            throw new NoValidCandidateException(message, vocabSize, step);
        }
        throw new IllegalStateException(message);
    }

    /**
     * Host greedy selection with the exact native {@code token_sample} greedy rule
     * ({@code greedyTakeOther} over unmasked columns): a masked column is never a candidate, the
     * first candidate seen replaces the absent one, a strictly larger value wins, and exact ties
     * keep the lowest index. Returns {@code row.length} (the no-candidate id {@code V}) when every
     * column is masked - callers pass the result through {@link #requireCandidate} before it
     * reaches any consumer.
     *
     * @param row        one logits row, already on the host (e.g. {@code toFloatVector()})
     * @param logitsType dtype of the device buffer the row was read from (selects the sentinel)
     */
    public static int greedyArgmax(float[] row, DataType logitsType) {
        int best = row.length;
        float bestVal = Float.NEGATIVE_INFINITY;
        for (int v = 0; v < row.length; v++) {
            final float val = row[v];
            if (isMasked(val, logitsType)) {
                continue;
            }
            if (best == row.length || val > bestVal) {
                best = v;
                bestVal = val;
            }
        }
        return best;
    }

    /**
     * Host multinomial pick with the exact native {@code token_sample} rule over ONE filtered row
     * ({@code token_sample_semantics.h}, "Multinomial pick" and "Masked columns"): a masked column
     * (at or below {@link #maskSentinel}) has weight EXACTLY 0 and is never picked, not even with
     * {@code u == 0}; a kept column weighs {@code exp(v - rowMax)}; the pick is the first kept
     * column, scanned in index order, whose running mass reaches {@code u * keptMass}; when
     * rounding leaves none, it is the kept argmax under the greedy rule ({@link #greedyArgmax}).
     * Returns {@code row.length} (the no-candidate id {@code V}) when every column is masked -
     * callers pass the result through {@link #requireCandidate} before it reaches any consumer.
     *
     * @param row        one filtered logits row, already on the host (e.g. {@code toDoubleVector()})
     * @param logitsType dtype of the device buffer the row was read from (selects the sentinel)
     * @param u          uniform draw in {@code [0, 1)}
     */
    public static int multinomialPick(double[] row, DataType logitsType, double u) {
        final int vocab = row.length;
        int best = vocab;
        double rowMax = Double.NEGATIVE_INFINITY;
        for (int v = 0; v < vocab; v++) {
            final double val = row[v];
            if (isMasked(val, logitsType)) {
                continue;
            }
            if (best == vocab || val > rowMax) {
                best = v;
                rowMax = val;
            }
        }
        if (best == vocab) {
            return vocab;
        }
        final double[] weight = new double[vocab];
        double keptMass = 0.0;
        for (int v = 0; v < vocab; v++) {
            if (isMasked(row[v], logitsType)) {
                continue;
            }
            weight[v] = Math.exp(row[v] - rowMax);
            keptMass += weight[v];
        }
        final double target = u * keptMass;
        double running = 0.0;
        for (int v = 0; v < vocab; v++) {
            if (isMasked(row[v], logitsType)) {
                continue;
            }
            running += weight[v];
            if (running >= target) {
                return v;
            }
        }
        return best;
    }

    /** {@code sd_exp}'s input clamp ({@code templatemath.h}): the argument is clamped to [-88, 88]. */
    static final double EXP_CLAMP = 88.0;

    /**
     * Rounds to the native accumulation type {@code AccT}: double for DOUBLE storage, float for
     * FLOAT / HALF / BFLOAT16 storage. One IEEE operation on two AccT values evaluated in double
     * and rounded here equals the same operation evaluated in AccT (double carries more than
     * 2 * 24 + 2 significand bits, so the double rounding is innocuous for + - * /).
     */
    private static double acc(double value, boolean f64) {
        return f64 ? value : (double) (float) value;
    }

    /**
     * {@code tokenSampleSaturate<AccT>}: {@code +-inf} becomes {@code +-max} of {@code AccT}
     * ({@code Float.MAX_VALUE}, or {@code Double.MAX_VALUE} for DOUBLE storage); every finite value
     * and NaN pass through unchanged.
     */
    static double saturate(double value, boolean f64) {
        final double finiteMax = f64 ? Double.MAX_VALUE : Float.MAX_VALUE;
        if (value > finiteMax) {
            return finiteMax;
        }
        if (value < -finiteMax) {
            return -finiteMax;
        }
        return value;
    }

    /**
     * {@code tokenSampleInverseTemperature}: {@code (float) (1 / temperature)} for a positive
     * temperature, saturated to {@code Float.MAX_VALUE} when the quotient exceeds the float range;
     * 1 otherwise.
     */
    static double inverseTemperature(double temperature) {
        if (!(temperature > 0.0)) {
            return 1.0;
        }
        final double inverse = 1.0 / temperature;
        return inverse >= Float.MAX_VALUE ? Float.MAX_VALUE : (double) (float) inverse;
    }

    /** {@code sd_exp<AccT, AccT>}: the argument is clamped to [-88, 88]; NaN passes through. */
    private static double sdExp(double value, boolean f64) {
        double clamped = value;
        if (clamped > EXP_CLAMP) clamped = EXP_CLAMP;
        if (clamped < -EXP_CLAMP) clamped = -EXP_CLAMP;
        return acc(Math.exp(clamped), f64);
    }

    /**
     * Host mirror of the native {@code token_sample} sampling branch (CPU {@code tokenSample_} in
     * {@code helpers/cpu/token_sample.cpp}) for ONE raw logits row, up to the pick: returns the
     * weight of every column after temperature -&gt; top-K -&gt; softmax -&gt; top-P, in the
     * native accumulation precision ({@code AccT}).
     *
     * <ul>
     *   <li>Mask: decided on the RAW (pre-temperature) logit widened to {@code AccT}, exactly
     *       {@code tokenSampleIsMasked<T, AccT>}: {@code raw <= -infOrMax<T>}
     *       ({@link #maskSentinel}) or NaN (a NaN column reads as the sentinel). A masked column weighs exactly 0. A
     *       FLOAT {@code -Float.MAX_VALUE} is NOT masked, even when temperature &lt; 1 would
     *       scale it past the float range: it keeps the native weight
     *       {@code sd_exp(tv - rowMax)}.</li>
     *   <li>Temperature: {@code tv = saturate(raw * (AccT) invTemp)}
     *       ({@code tokenSampleTemperatureScale}), {@code invTemp = (float) (1 / temperature)}
     *       saturated to {@code Float.MAX_VALUE} when {@code temperature > 0}, else 1
     *       ({@code tokenSampleInverseTemperature}). The product saturates to the finite
     *       {@code AccT} range ({@link #saturate}), so a finite logit never becomes
     *       {@code +-inf}.</li>
     *   <li>Top-K ({@code 0 < topK < V}): threshold = k-th largest {@code tv} over EVERY column;
     *       a column with {@code tv < threshold} is dropped (ties kept).</li>
     *   <li>Softmax: {@code rowMax} = maximum {@code tv} over every column; a kept column weighs
     *       {@code sd_exp(tv - rowMax)} (argument clamped to [-88, 88]); the weights are
     *       normalized when their sum is positive.</li>
     *   <li>Top-P ({@code 0 < (float) topP < 1}): the smallest descending prefix whose mass
     *       reaches {@code topP}; every weight below the boundary weight is zeroed (ties kept),
     *       then the row is renormalized.</li>
     * </ul>
     *
     * <p>Every step rounds to {@code AccT} as the native loop does, so the result equals the
     * native CPU weights except for the last rounding of {@code exp}. An all-masked row returns
     * all zeros. A row whose unmasked logits all overflow under the temperature (FLOAT
     * {@code -Float.MAX_VALUE} at temperature &lt; 1) saturates every such {@code tv} to
     * {@code -Float.MAX_VALUE}: {@code rowMax} stays finite, each of those columns weighs
     * {@code exp(0) = 1} before normalization, and {@link #tokenSamplePick} returns a real
     * column, exactly as native.</p>
     *
     * @param raw        one raw logits row, already on the host (exact widening of the buffer)
     * @param logitsType dtype of the device buffer (FLOAT, DOUBLE, HALF or BFLOAT16)
     */
    public static double[] tokenSampleWeights(double[] raw, DataType logitsType, double temperature,
                                              int topK, double topP) {
        final double sentinel = maskSentinel(logitsType);
        final boolean f64 = logitsType == DataType.DOUBLE;
        final int vocab = raw.length;
        final double[] w = new double[vocab];
        if (vocab == 0) {
            return w;
        }
        final boolean[] masked = new boolean[vocab];
        for (int v = 0; v < vocab; v++) {
            w[v] = acc(raw[v], f64);
            // tokenSampleMaskedRead: a NaN column reads as the dtype sentinel, like a mask-cleared one.
            if (Double.isNaN(w[v])) {
                w[v] = sentinel;
            }
            masked[v] = w[v] <= sentinel;
        }

        // tokenSampleTemperatureScale: tv = saturate(raw * invTemp), applied to every column
        // (invTemp = 1 when temperature <= 0, exactly the native kernels' tv).
        final double invTemp = inverseTemperature(temperature);
        for (int v = 0; v < vocab; v++) {
            w[v] = saturate(acc(w[v] * invTemp, f64), f64);
        }

        final boolean topKActive = topK > 0 && topK < vocab;
        double topKThreshold = Double.NEGATIVE_INFINITY;
        if (topKActive) {
            final double[] sorted = w.clone();
            Arrays.sort(sorted);
            topKThreshold = sorted[vocab - topK];
        }

        // std::max_element over every tv: the first element, replaced by any larger one.
        double rowMax = w[0];
        for (int v = 1; v < vocab; v++) {
            if (rowMax < w[v]) {
                rowMax = w[v];
            }
        }
        double sum = 0.0;
        for (int v = 0; v < vocab; v++) {
            final boolean dropped = masked[v] || (topKActive && w[v] < topKThreshold);
            w[v] = dropped ? 0.0 : sdExp(acc(w[v] - rowMax, f64), f64);
            sum = acc(sum + w[v], f64);
        }
        if (sum > 0.0) {
            for (int v = 0; v < vocab; v++) {
                w[v] = acc(w[v] / sum, f64);
            }
        }

        final double topPAcc = (float) topP;
        if (topPAcc > 0.0 && topPAcc < 1.0 && sum > 0.0) {
            // Descending walk over the sorted weights: the partial sums depend only on the
            // sorted value sequence, so ascending sort + reverse walk equals the native sort.
            final double[] sorted = w.clone();
            Arrays.sort(sorted);
            double cumProb = 0.0;
            double cutoffWeight = -1.0;
            for (int k = vocab - 1; k >= 0; k--) {
                final double weight = sorted[k];
                if (!(weight > 0.0)) {
                    break;
                }
                cumProb = acc(cumProb + weight, f64);
                if (cumProb >= topPAcc) {
                    cutoffWeight = weight;
                    break;
                }
            }
            if (cutoffWeight >= 0.0) {
                for (int v = 0; v < vocab; v++) {
                    if (w[v] < cutoffWeight) {
                        w[v] = 0.0;
                    }
                }
                sum = 0.0;
                for (int v = 0; v < vocab; v++) {
                    sum = acc(sum + w[v], f64);
                }
                for (int v = 0; v < vocab; v++) {
                    w[v] = acc(w[v] / sum, f64);
                }
            }
        }
        return w;
    }

    /**
     * Host mirror of the native {@code token_sample} sampling branch for ONE raw logits row:
     * {@link #tokenSampleWeights}, then the native multinomial pick - {@code target = u *
     * keptMass}, scan the kept (positive-weight) columns in INDEX order and take the first whose
     * running mass reaches the target; if rounding leaves none, the kept argmax under the greedy
     * rule. Returns {@code raw.length} (the no-candidate id {@code V}) when no column is kept -
     * callers pass the result through {@link #requireCandidate} before it reaches any consumer.
     *
     * @param raw        one raw logits row, already on the host (exact widening of the buffer)
     * @param logitsType dtype of the device buffer (FLOAT, DOUBLE, HALF or BFLOAT16)
     * @param u          uniform draw in {@code [0, 1)}; rounded to {@code AccT} (kept below 1)
     */
    public static int tokenSamplePick(double[] raw, DataType logitsType, double temperature, int topK,
                                      double topP, double u) {
        final double[] w = tokenSampleWeights(raw, logitsType, temperature, topK, topP);
        final boolean f64 = logitsType == DataType.DOUBLE;
        final int vocab = w.length;
        double uAcc = acc(u, f64);
        if (uAcc >= 1.0) {
            uAcc = f64 ? Math.nextDown(1.0) : Math.nextDown(1.0f);
        }
        double keptMass = 0.0;
        for (int v = 0; v < vocab; v++) {
            keptMass = acc(keptMass + w[v], f64);
        }
        final double target = acc(uAcc * keptMass, f64);
        double running = 0.0;
        for (int v = 0; v < vocab; v++) {
            if (!(w[v] > 0.0)) {
                continue;
            }
            running = acc(running + w[v], f64);
            if (running >= target) {
                return v;
            }
        }
        int best = vocab;
        double bestVal = Double.NEGATIVE_INFINITY;
        for (int v = 0; v < vocab; v++) {
            if (!(w[v] > 0.0)) {
                continue;
            }
            if (best == vocab || w[v] > bestVal) {
                best = v;
                bestVal = w[v];
            }
        }
        return best;
    }

    /**
     * Host-side selector analog of the native no-candidate rule: when the logit a Java selector
     * picked (the row maximum for greedy) is masked, the whole row is masked, so the selection
     * is the no-candidate terminal rather than a real token.
     */
    public static void requireUnmaskedSelection(double selectedLogit, DataType logitsType,
                                                long vocabSize, String loop, int step) {
        if (isMasked(selectedLogit, logitsType)) {
            throw new NoValidCandidateException(
                    outOfRangeMessage(loop, vocabSize, step, vocabSize), vocabSize, step);
        }
    }
}
