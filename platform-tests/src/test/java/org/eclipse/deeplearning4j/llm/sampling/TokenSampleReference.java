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

package org.eclipse.deeplearning4j.llm.sampling;

import org.eclipse.deeplearning4j.nd4j.linalg.rng.PhiloxReference;
import org.nd4j.linalg.api.buffer.DataType;

import java.util.Arrays;
import java.util.Set;
import java.util.TreeSet;

/**
 * Pure-Java, independent re-derivation of the shared native token-sampling RNG/selection contract
 * defined in {@code libnd4j/include/ops/declarable/helpers/token_sample_semantics.h}, used ONLY to
 * verify (never to implement) that the CPU ({@code cpu/token_sample.cpp},
 * {@code cpu/sampling_penalties.cpp}) and CUDA ({@code cuda/token_sample.cu},
 * {@code cuda/sampling_penalties.cu}) backends draw from, and apply, that one contract
 * identically.
 *
 * <p>Every method below is a literal one-to-one translation of its C++ counterpart (named in each
 * Javadoc). Java {@code long}/{@code int} two's-complement wraparound reproduces the native
 * {@code uint64_t}/{@code uint32_t} wraparound for {@code +, -, *, ^} bit-for-bit; the one place
 * this requires care is right shift, where the native code shifts an unsigned value (zero-fill)
 * and Java's {@code >>} on {@code int}/{@code long} is sign-extending — every such spot below uses
 * {@code >>>} instead, called out inline.
 *
 * <p><b>Known, accepted limitation:</b> {@link #sample} and {@link #applyXtc} exponentiate through
 * {@link #sdExp}, which reproduces the native {@code sd::math::sd_exp<float,float>} argument clamp
 * ([-88, 88]) exactly but evaluates the exponential with {@code Math.exp}; that is not
 * contractually guaranteed bit-identical to the native libm on every platform. This can only matter at the exact
 * boundary of a renormalized CDF scan (a sub-ULP difference flips which kept token the scan
 * selects). Use {@link #nearCdfBoundary} to skip such (row, seed) pairs in exact-match parity
 * assertions rather than asserting unconditional equality.
 */
public final class TokenSampleReference {

    private TokenSampleReference() {}

    /** Mirrors {@code kTokenSampleNodeState}. */
    public static final long NODE_STATE = 0x6B53414DL;
    /** Mirrors {@code kTokenSampleDrawXtcGate}. */
    public static final long DRAW_XTC_GATE = 0L;
    /** Mirrors {@code kTokenSampleDrawTarget}. */
    public static final long DRAW_TARGET = 1L;
    /** Mirrors {@code kTokenSampleDrawsPerRow}. */
    public static final long DRAWS_PER_ROW = 2L;

    // ------------------------------------------------------------------
    // Seed resolution
    // ------------------------------------------------------------------

    /**
     * Mirrors {@code resolveTokenSampleSeed}. The native fallback (seed &lt;= 0) draws from
     * {@code RandomGenerator}'s wall-clock-seeded root state, which cannot be reproduced
     * bit-exactly from Java — parity tests must only exercise {@code seed > 0}; this method throws
     * on anything else so a test cannot silently compare against a meaningless value.
     */
    public static long resolveSeed(long seed) {
        if (seed > 0) return seed;
        throw new IllegalArgumentException(
                "resolveSeed: seed<=0 resolves to a nondeterministic, wall-clock-seeded root on the "
                        + "native side and cannot be reproduced bit-exactly from Java; parity tests must use seed>0");
    }

    /** Mirrors {@code tokenSampleStepSeed(resolvedSeed, step)}. */
    public static long resolveStepSeed(long resolvedSeed, long step) {
        long root = resolvedSeed + step;
        return root != 0 ? root : 1L;
    }

    // ------------------------------------------------------------------
    // Uniform draw
    // ------------------------------------------------------------------

    /**
     * Bit-exact mirror of {@code tokenSampleUniform(rootSeed, row, draw)} (token_sample_semantics.h):
     * Philox4x32-10 (RandomGenerator::philoxBlock) over the counter (index, NODE_STATE) keyed by
     * rootSeed, through {@link PhiloxReference}, the same reference every other native/Java RNG
     * parity test compares against.
     */
    public static float uniform(long rootSeed, long row, long draw) {
        long rootState = (rootSeed != 0) ? rootSeed : 1L;
        long index = row * DRAWS_PER_ROW + draw;
        return PhiloxReference.uniformFloat(rootState, NODE_STATE, index);
    }

    // ------------------------------------------------------------------
    // Greedy tie/absent-candidate rule
    // ------------------------------------------------------------------

    /** Mirrors {@code greedyTakeOther<AccT>}: true iff "other" should replace "current". */
    public static boolean greedyTakeOther(float currentVal, int currentIdx, float otherVal, int otherIdx,
                                           int vocabSize) {
        boolean currentValid = currentIdx < vocabSize;
        boolean otherValid = otherIdx < vocabSize;
        if (!otherValid) return false;
        if (!currentValid) return true;
        if (otherVal > currentVal) return true;
        return otherVal == currentVal && otherIdx < currentIdx;
    }

    /** Greedy argmax over FLOAT {@code logits}; see {@link #greedy(float[], DataType)}. */
    public static int greedy(float[] logits) {
        return greedy(logits, DataType.FLOAT);
    }

    /**
     * Greedy argmax over {@code logitsType} logits (widened to float) under the shared
     * tie/absent-candidate rule. A masked column ({@link #isMasked}) is never a candidate, so a row
     * with no unmasked column yields {@code logits.length} (V), as CUDA greedyArgmaxKernel does.
     */
    public static int greedy(float[] logits, DataType logitsType) {
        float bestVal = Float.NEGATIVE_INFINITY;
        int bestIdx = logits.length;
        for (int v = 0; v < logits.length; v++) {
            if (isMasked(logits[v], logitsType)) continue;
            if (greedyTakeOther(bestVal, bestIdx, logits[v], v, logits.length)) {
                bestVal = logits[v];
                bestIdx = v;
            }
        }
        return bestIdx;
    }

    // ------------------------------------------------------------------
    // Temperature / penalties / min-p / xtc scalar primitives
    // ------------------------------------------------------------------

    /**
     * Mirrors {@code tokenSampleInverseTemperature}: {@code (float) (1 / temperature)}, saturated
     * to {@code Float.MAX_VALUE} (a subnormal temperature never yields an infinite factor), or 1
     * when {@code temperature <= 0}.
     */
    public static float inverseTemperature(double temperature) {
        if (!(temperature > 0.0)) return 1.0f;
        double inverse = 1.0 / temperature;
        return inverse >= Float.MAX_VALUE ? Float.MAX_VALUE : (float) inverse;
    }

    /**
     * Mirrors {@code tokenSampleSaturate<float>}: clamps {@code +-inf} to {@code +-Float.MAX_VALUE}.
     * Finite values and NaN pass through unchanged, so non-overflowing inputs are bit-identical.
     */
    public static float saturate(float value) {
        return value > Float.MAX_VALUE ? Float.MAX_VALUE : (value < -Float.MAX_VALUE ? -Float.MAX_VALUE : value);
    }

    /** Mirrors {@code tokenSampleTemperatureScale<float>}: {@code saturate(logit * invTemp)}. */
    public static float temperatureScale(float logit, float invTemp) {
        return saturate(logit * invTemp);
    }

    /** Mirrors {@code tokenSamplePenalize}: every step saturates to the finite float range. */
    public static float penalize(float logit, int count, float repPenalty, float freqPenalty, float presPenalty) {
        if (repPenalty != 1.0f) logit = saturate(logit > 0.0f ? logit / repPenalty : logit * repPenalty);
        if (freqPenalty != 0.0f) logit = saturate(logit - (float) count * freqPenalty);
        if (presPenalty != 0.0f) logit = saturate(logit - presPenalty);
        return logit;
    }

    /** Mirrors {@code tokenSampleSaturate<double>}: clamps {@code +-inf} to {@code +-Double.MAX_VALUE}. */
    public static double saturate(double value) {
        return value > Double.MAX_VALUE ? Double.MAX_VALUE : (value < -Double.MAX_VALUE ? -Double.MAX_VALUE : value);
    }

    /** Mirrors {@code tokenSamplePenalize<double>}: every step saturates to the finite double range. */
    public static double penalize(double logit, int count, double repPenalty, double freqPenalty, double presPenalty) {
        if (repPenalty != 1.0) logit = saturate(logit > 0.0 ? logit / repPenalty : logit * repPenalty);
        if (freqPenalty != 0.0) logit = saturate(logit - (double) count * freqPenalty);
        if (presPenalty != 0.0) logit = saturate(logit - presPenalty);
        return logit;
    }

    /**
     * Mirrors {@code tokenSampleStorePenalized<T>} widened back to float: a penalized UNMASKED
     * logit is clamped to the finite unmasked range of {@code logitsType} before the store, so it
     * never rounds to -inf or onto the HALF / BFLOAT16 mask sentinel. FLOAT/DOUBLE:
     * {@code +-Float.MAX_VALUE} (the float penalty arithmetic never exceeds it); HALF:
     * [-65472, 65504]; BFLOAT16: [bits 0xFF7E, bits 0x7F7F].
     */
    public static float storePenalized(float logit, DataType logitsType) {
        final float highest;
        final float lowest;
        switch (logitsType) {
            case HALF:
                highest = 65504.0f;
                lowest = -65472.0f;
                break;
            case BFLOAT16:
                highest = Float.intBitsToFloat(0x7F7F0000);
                lowest = Float.intBitsToFloat(0xFF7E0000);
                break;
            default:
                highest = Float.MAX_VALUE;
                lowest = -Float.MAX_VALUE;
                break;
        }
        return logit > highest ? highest : (logit < lowest ? lowest : logit);
    }

    /** Mirrors {@code tokenSampleMinPLogThreshold}. */
    public static float minPLogThreshold(double minP) {
        return (float) Math.log(minP);
    }

    /** Mirrors {@code tokenSampleMinPKeeps}. */
    public static boolean minPKeeps(float logit, float rowMax, float logMinP) {
        return (logit - rowMax) >= logMinP;
    }

    /** Mirrors {@code tokenSampleXtcFires}. */
    public static boolean xtcFires(float gateDraw, float xtcProbability) {
        return gateDraw < xtcProbability;
    }

    /**
     * Mirrors {@code tokenSampleXtcTakeOther<AccT>}: the XTC argmin compare. Smaller probability
     * wins, exact ties go to the smaller index, an absent candidate (index &gt;= vocabSize) never
     * wins.
     */
    public static boolean xtcTakeOther(float currentVal, int currentIdx, float otherVal, int otherIdx,
                                       int vocabSize) {
        boolean currentValid = currentIdx < vocabSize;
        boolean otherValid = otherIdx < vocabSize;
        if (!otherValid) return false;
        if (!currentValid) return true;
        if (otherVal < currentVal) return true;
        return otherVal == currentVal && otherIdx < currentIdx;
    }

    /**
     * Mirrors {@code sd::math::sd_exp<float, float>} (templatemath.h): the argument is clamped to
     * [-88, 88] before exponentiating (NaN passes through unclamped). A masked column never reaches
     * it: every stage gives a masked column ({@link #isMasked}) weight exactly 0 instead of the
     * clamped {@code exp(-88)}.
     */
    public static float sdExp(float x) {
        float clamped = x;
        if (clamped > 88.0f) clamped = 88.0f;
        if (clamped < -88.0f) clamped = -88.0f;
        return (float) Math.exp(clamped);
    }

    /** {@code sd::math::sd_exp<double, double>}: the same [-88, 88] clamp in double. */
    public static double sdExp(double x) {
        double clamped = x;
        if (clamped > 88.0) clamped = 88.0;
        if (clamped < -88.0) clamped = -88.0;
        return Math.exp(clamped);
    }

    /**
     * Mirrors {@code tokenSampleIsMasked<T>}: a {@code logitsType} logit (widened to float) at or
     * below the dtype mask sentinel {@link #maskSentinel} -- including a true -inf -- is masked. A
     * masked column has weight exactly 0: it is never kept, sampled (not even with u == 0), an XTC
     * qualifier or a greedy candidate, and penalties leave it untouched. A NaN is masked too (NaN is
     * never a candidate: INC-513f's named exception to the NaN-first rule).
     */
    public static boolean isMasked(float value, DataType logitsType) {
        return Float.isNaN(value) || value <= maskSentinel(logitsType);
    }

    /** {@link #isMasked(float, DataType)} for DOUBLE logits: masked iff NaN or -inf. */
    public static boolean isMasked(double value) {
        return Double.isNaN(value) || value == Double.NEGATIVE_INFINITY;
    }

    /**
     * Mirrors {@code -sd::DataTypeUtils::infOrMax<T>()} widened to float: the value every native
     * filter stage (stop suppression, min-p, typical-p, XTC) stores into a masked column of a
     * {@code T} logits buffer, and Vulkan's {@code samplerStopSentinel}. -inf for FLOAT/DOUBLE,
     * -65504 for HALF, -(2 - 2^-7) * 2^127 (bits 0xFF7F) for BFLOAT16.
     */
    public static float maskSentinel(DataType logitsType) {
        switch (logitsType) {
            case FLOAT:
            case DOUBLE:
                return Float.NEGATIVE_INFINITY;
            case HALF:
                return -65504.0f;
            case BFLOAT16:
                return Float.intBitsToFloat(0xFF7F0000);
            default:
                throw new IllegalArgumentException("maskSentinel: not a sampler logits dtype: " + logitsType);
        }
    }

    /**
     * The reference filters mask to -inf; returns a copy with every -inf replaced by
     * {@link #maskSentinel}{@code (logitsType)}, i.e. what the native stage stores for {@code T}.
     */
    public static float[] withNativeMask(float[] reference, DataType logitsType) {
        float sentinel = maskSentinel(logitsType);
        float[] out = reference.clone();
        for (int v = 0; v < out.length; v++) {
            if (out[v] == Float.NEGATIVE_INFINITY) out[v] = sentinel;
        }
        return out;
    }

    // ------------------------------------------------------------------
    // Shared temperature -> top-k -> softmax -> top-p filtering + multinomial target
    // ------------------------------------------------------------------

    /** Renormalized kept-probability distribution plus the resolved multinomial target. */
    private static final class FilteredDistribution {
        final float[] probs;
        final float target;

        FilteredDistribution(float[] probs, float target) {
            this.probs = probs;
            this.target = target;
        }
    }

    /**
     * Re-derives the exact stage sequence implemented identically by cpu/token_sample.cpp and
     * cuda/token_sample.cu (temperature -&gt; top-k, exact ties kept -&gt; softmax -&gt; top-p
     * nucleus, exact ties kept -&gt; renormalize), then resolves the multinomial draw target. Both
     * {@link #sample} and {@link #nearCdfBoundary} are built on this so they can never drift apart.
     */
    private static FilteredDistribution computeFilteredDistribution(float[] logitsIn, double temperature,
                                                                      int topK, double topP,
                                                                      long rootSeed, long row,
                                                                      DataType logitsType) {
        int vocabSize = logitsIn.length;
        float[] logits = logitsIn.clone();

        // tokenSampleIsMasked on the raw (pre-temperature) value.
        boolean[] masked = new boolean[vocabSize];
        for (int v = 0; v < vocabSize; v++) masked[v] = isMasked(logitsIn[v], logitsType);

        // tokenSampleTemperatureScale on every column (invTemp = 1 when temperature <= 0): a finite
        // unmasked logit never becomes +-inf, so a row whose unmasked logits all overflow (FLOAT
        // -Float.MAX_VALUE at temperature < 1) keeps a finite row max and real candidates.
        float invTemp = inverseTemperature(temperature);
        for (int v = 0; v < vocabSize; v++) logits[v] = temperatureScale(logits[v], invTemp);

        // A top-k-dropped column and a masked column weigh exactly 0 (the CUDA/Vulkan weightOf /
        // isKept gates and the CPU `dropped` branch); every other column weighs sd_exp(tv - max),
        // clamped like the native exp. Masked columns still enter the top-k threshold and the row
        // max, where they sit below every unmasked column and so change neither.
        final boolean topKActive = topK > 0 && topK < vocabSize;
        float topKThreshold = Float.NEGATIVE_INFINITY;
        if (topKActive) {
            float[] sorted = logits.clone();
            Arrays.sort(sorted);
            topKThreshold = sorted[vocabSize - topK];
        }

        float maxLogit = Float.NEGATIVE_INFINITY;
        for (float x : logits) if (x > maxLogit) maxLogit = x;
        float sumExp = 0.0f;
        for (int v = 0; v < vocabSize; v++) {
            boolean dropped = masked[v] || (topKActive && logits[v] < topKThreshold);
            logits[v] = dropped ? 0.0f : sdExp(logits[v] - maxLogit);
            sumExp += logits[v];
        }
        // A row with nothing kept (all masked) keeps every weight 0 and samples V.
        if (sumExp > 0.0f) {
            for (int v = 0; v < vocabSize; v++) logits[v] /= sumExp;
        }

        if (topP > 0.0 && topP < 1.0) {
            Integer[] idx = new Integer[vocabSize];
            for (int i = 0; i < vocabSize; i++) idx[i] = i;
            final float[] probs = logits;
            Arrays.sort(idx, (a, b) -> Float.compare(probs[b], probs[a]));
            float cumProb = 0.0f;
            float cutoffWeight = -1.0f;
            for (int k = 0; k < vocabSize; k++) {
                float w = logits[idx[k]];
                if (w <= 0.0f) break;
                cumProb += w;
                if (cumProb >= topP) {
                    cutoffWeight = w;
                    break;
                }
            }
            if (cutoffWeight >= 0.0f) {
                for (int v = 0; v < vocabSize; v++) {
                    if (logits[v] < cutoffWeight) logits[v] = 0.0f;
                }
                sumExp = 0.0f;
                for (int v = 0; v < vocabSize; v++) sumExp += logits[v];
                for (int v = 0; v < vocabSize; v++) logits[v] /= sumExp;
            }
        }

        float u = uniform(rootSeed, row, DRAW_TARGET);
        float keptMass = 0.0f;
        for (float p : logits) keptMass += p;
        float target = u * keptMass;
        return new FilteredDistribution(logits, target);
    }

    // ------------------------------------------------------------------
    // Full tokenSample pipeline
    // ------------------------------------------------------------------

    /**
     * Reference re-derivation of the full non-greedy sampling pipeline implemented identically by
     * cpu/token_sample.cpp and cuda/token_sample.cu (see token_sample.h for the canonical stage
     * order). {@code rootSeed} must already be resolved (see {@link #resolveSeed}); {@code row} is
     * the batch row index used as the RNG row for {@link #uniform}.
     */
    public static int sample(float[] logitsIn, double temperature, int topK, double topP,
                              long rootSeed, long row) {
        return sample(logitsIn, temperature, topK, topP, rootSeed, row, DataType.FLOAT);
    }

    /**
     * {@link #sample(float[], double, int, double, long, long)} over {@code logitsType} logits
     * widened to float: a column at or below {@link #maskSentinel}{@code (logitsType)} is masked
     * (weight 0, never sampled even with u == 0); a row with no kept column yields V.
     */
    public static int sample(float[] logitsIn, double temperature, int topK, double topP,
                              long rootSeed, long row, DataType logitsType) {
        FilteredDistribution fd = computeFilteredDistribution(logitsIn, temperature, topK, topP, rootSeed, row,
                logitsType);
        int vocabSize = fd.probs.length;

        float running = 0.0f;
        for (int v = 0; v < vocabSize; v++) {
            if (fd.probs[v] <= 0.0f) continue;
            running += fd.probs[v];
            if (running >= fd.target) {
                return v;
            }
        }
        return fallbackToken(fd);
    }

    /** Greedy fallback taken when the running sum never reaches the draw target. */
    private static int fallbackToken(FilteredDistribution fd) {
        int vocabSize = fd.probs.length;
        float bestVal = Float.NEGATIVE_INFINITY;
        int bestIdx = vocabSize;
        for (int v = 0; v < vocabSize; v++) {
            if (fd.probs[v] <= 0.0f) continue;
            if (greedyTakeOther(bestVal, bestIdx, fd.probs[v], v, vocabSize)) {
                bestVal = fd.probs[v];
                bestIdx = v;
            }
        }
        return bestIdx;
    }

    /** Convenience overload that resolves {@code seed} internally (must be &gt; 0). */
    public static int sample(float[] logits, double temperature, int topK, double topP, long seed, int row) {
        return sample(logits, temperature, topK, topP, resolveSeed(seed), (long) row);
    }

    // ------------------------------------------------------------------
    // Pipeline filters (penalties / min-p / xtc) - mirrors sampling_penalties.{cpp,cu}
    // ------------------------------------------------------------------

    /** Applies repetition/frequency/presence penalties in place, mirroring applyLogitPenalties_. */
    public static void applyPenalties(float[] logits, int[] tokenCounts, double repPenalty,
                                       double freqPenalty, double presPenalty) {
        applyPenalties(logits, tokenCounts, repPenalty, freqPenalty, presPenalty, DataType.FLOAT);
    }

    /**
     * {@link #applyPenalties(float[], int[], double, double, double)} over {@code logitsType}
     * logits: a masked column ({@link #isMasked}) is left untouched, so no penalty (a rewarding
     * repetition penalty &lt; 1 in particular) can lift a -infOrMax&lt;T&gt; sentinel off the mask.
     */
    public static void applyPenalties(float[] logits, int[] tokenCounts, double repPenalty,
                                       double freqPenalty, double presPenalty, DataType logitsType) {
        float repF = (float) repPenalty, freqF = (float) freqPenalty, presF = (float) presPenalty;
        for (int v = 0; v < logits.length; v++) {
            int count = tokenCounts[v];
            if (count <= 0) continue;
            if (isMasked(logits[v], logitsType)) continue;
            logits[v] = storePenalized(penalize(logits[v], count, repF, freqF, presF), logitsType);
        }
    }

    /**
     * Penalties over DOUBLE logits, mirroring applyLogitPenalties_ for {@code T = double}: the
     * arithmetic runs in double ({@link #penalize(double, int, double, double, double)}) and the
     * store range is {@code +-Double.MAX_VALUE}, which the saturating steps already stay inside.
     * A masked column ({@link #isMasked(double)}) is left untouched.
     */
    public static void applyPenalties(double[] logits, int[] tokenCounts, double repPenalty,
                                       double freqPenalty, double presPenalty) {
        for (int v = 0; v < logits.length; v++) {
            int count = tokenCounts[v];
            if (count <= 0) continue;
            if (isMasked(logits[v])) continue;
            logits[v] = penalize(logits[v], count, repPenalty, freqPenalty, presPenalty);
        }
    }

    /** Applies the min-p filter in place (mirroring applyMinPFilter_: mask below threshold to -inf). */
    public static void applyMinP(float[] logits, double minP) {
        float logMinP = minPLogThreshold(minP);
        float rowMax = Float.NEGATIVE_INFINITY;
        for (float x : logits) if (x > rowMax) rowMax = x;
        for (int v = 0; v < logits.length; v++) {
            if (!minPKeeps(logits[v], rowMax, logMinP)) {
                logits[v] = Float.NEGATIVE_INFINITY;
            }
        }
    }

    /**
     * Applies the typical-p filter in place, mirroring CUDA {@code typicalPFilterKernel} in float
     * (the AccType of float/half/bfloat16 logits; Vulkan lowerTypicalP is the same kernel): row max
     * from {@code -FLT_MAX}, {@code sumExp} and the entropy {@code H} over {@code p = sd_exp(x - max)
     * / sumExp}, deviation {@code |-log p - H|} ({@code FLT_MAX} for {@code p == 0}), 48 bisection
     * steps on [0, log(V) + 2] for the smallest threshold whose kept mass reaches typicalP, then
     * every token with deviation &gt; threshold + 1e-6 is masked to -inf. CPU's sort-based cutoff
     * keeps the same whole deviation classes; summation order differs between backends, so parity
     * fixtures must keep typicalP away from every cumulative class-mass boundary. A masked column
     * ({@link #isMasked}) adds nothing to sumExp and has p == 0 (never exp(-88) / sumExp), so its
     * deviation is FLT_MAX and it is masked again.
     */
    public static void applyTypicalP(float[] logits, double typicalP) {
        applyTypicalP(logits, typicalP, DataType.FLOAT);
    }

    /** {@link #applyTypicalP(float[], double)} over {@code logitsType} logits widened to float. */
    public static void applyTypicalP(float[] logits, double typicalP, DataType logitsType) {
        if (!(typicalP > 0.0 && typicalP < 1.0)) return;
        int vocabSize = logits.length;
        float typical = (float) typicalP;
        float rowMax = -Float.MAX_VALUE;
        for (float x : logits) if (x > rowMax) rowMax = x;
        boolean[] masked = new boolean[vocabSize];
        float sumExp = 0.0f;
        for (int v = 0; v < vocabSize; v++) {
            masked[v] = isMasked(logits[v], logitsType);
            if (!masked[v]) sumExp += sdExp(logits[v] - rowMax);
        }
        float[] probs = new float[vocabSize];
        float entropy = 0.0f;
        for (int v = 0; v < vocabSize; v++) {
            probs[v] = masked[v] ? 0.0f : sdExp(logits[v] - rowMax) / sumExp;
            if (probs[v] > 0.0f) entropy -= probs[v] * (float) Math.log(probs[v]);
        }
        float[] deviation = new float[vocabSize];
        for (int v = 0; v < vocabSize; v++) {
            float negLogP = probs[v] > 0.0f ? -(float) Math.log(probs[v]) : Float.MAX_VALUE;
            deviation[v] = Math.abs(negLogP - entropy);
        }
        float lo = 0.0f;
        float hi = (float) Math.log((float) vocabSize) + 2.0f;
        float threshold = hi;
        for (int iter = 0; iter < 48; iter++) {
            float mid = (lo + hi) * 0.5f;
            float kept = 0.0f;
            for (int v = 0; v < vocabSize; v++) {
                if (deviation[v] <= mid) kept += probs[v];
            }
            if (kept >= typical) {
                threshold = mid;
                hi = mid;
            } else {
                lo = mid;
            }
        }
        for (int v = 0; v < vocabSize; v++) {
            if (deviation[v] > threshold + 1e-6f) logits[v] = Float.NEGATIVE_INFINITY;
        }
    }

    /**
     * {@link #applyTypicalP(float[], double)} for DOUBLE logits: CUDA {@code typicalPFilterKernel}
     * with AccType&lt;double&gt; = double throughout (typicalP as (double)(float)typicalP, deviation
     * {@code Double.MAX_VALUE} for p == 0, tie epsilon 1e-6), the precision every backend uses for
     * DOUBLE logits.
     */
    public static void applyTypicalP(double[] logits, double typicalP) {
        if (!(typicalP > 0.0 && typicalP < 1.0)) return;
        int vocabSize = logits.length;
        double typical = (float) typicalP;
        double rowMax = -Double.MAX_VALUE;
        for (double x : logits) if (x > rowMax) rowMax = x;
        double sumExp = 0.0;
        for (double x : logits) if (!isMasked(x)) sumExp += sdExp(x - rowMax);
        double[] probs = new double[vocabSize];
        double entropy = 0.0;
        for (int v = 0; v < vocabSize; v++) {
            probs[v] = isMasked(logits[v]) ? 0.0 : sdExp(logits[v] - rowMax) / sumExp;
            if (probs[v] > 0.0) entropy -= probs[v] * Math.log(probs[v]);
        }
        double[] deviation = new double[vocabSize];
        for (int v = 0; v < vocabSize; v++) {
            double negLogP = probs[v] > 0.0 ? -Math.log(probs[v]) : Double.MAX_VALUE;
            deviation[v] = Math.abs(negLogP - entropy);
        }
        double lo = 0.0;
        double hi = Math.log((double) vocabSize) + 2.0;
        double threshold = hi;
        for (int iter = 0; iter < 48; iter++) {
            double mid = (lo + hi) * 0.5;
            double kept = 0.0;
            for (int v = 0; v < vocabSize; v++) {
                if (deviation[v] <= mid) kept += probs[v];
            }
            if (kept >= typical) {
                threshold = mid;
                hi = mid;
            } else {
                lo = mid;
            }
        }
        for (int v = 0; v < vocabSize; v++) {
            if (deviation[v] > threshold + 1e-6) logits[v] = Double.NEGATIVE_INFINITY;
        }
    }

    /**
     * Applies the XTC filter in place using the shared gate draw at {@code row}, mirroring
     * applyXtcFilter_: if the gate fires and &gt;= 2 tokens have softmax prob &gt;= xtcThreshold,
     * mask all qualifying tokens except the lowest-probability one. Ties go to the lowest index
     * on EVERY backend: CPU's ascending scan, CUDA xtcFilterKernel's (probability, index) tree and
     * Vulkan lowerXtc's tree all compare with {@code tokenSampleXtcTakeOther}
     * ({@link #xtcTakeOther}), so the survivor does not depend on the launch geometry. A masked
     * column ({@link #isMasked}) adds nothing to sumExp and never qualifies, even for a threshold
     * &lt;= 0.
     */
    public static void applyXtc(float[] logits, double xtcProbability, double xtcThreshold,
                                 long rootSeed, long row) {
        applyXtc(logits, xtcProbability, xtcThreshold, rootSeed, row, DataType.FLOAT);
    }

    /** {@link #applyXtc(float[], double, double, long, long)} over {@code logitsType} logits widened to float. */
    public static void applyXtc(float[] logits, double xtcProbability, double xtcThreshold,
                                 long rootSeed, long row, DataType logitsType) {
        float u = uniform(rootSeed, row, DRAW_XTC_GATE);
        if (!xtcFires(u, (float) xtcProbability)) return;

        int vocabSize = logits.length;
        float rowMax = Float.NEGATIVE_INFINITY;
        for (float x : logits) if (x > rowMax) rowMax = x;
        float sumExp = 0.0f;
        float[] probs = new float[vocabSize];
        boolean[] masked = new boolean[vocabSize];
        for (int v = 0; v < vocabSize; v++) {
            masked[v] = isMasked(logits[v], logitsType);
            probs[v] = masked[v] ? 0.0f : sdExp(logits[v] - rowMax);
            sumExp += probs[v];
        }
        float xtcThr = (float) xtcThreshold;
        int countAbove = 0;
        float minP = Float.MAX_VALUE;
        int minIdx = vocabSize; // absent: never wins
        for (int v = 0; v < vocabSize; v++) {
            if (masked[v]) continue;
            float p = probs[v] / sumExp;
            if (p >= xtcThr) {
                countAbove++;
                if (xtcTakeOther(minP, minIdx, p, v, vocabSize)) {
                    minP = p;
                    minIdx = v;
                }
            }
        }
        if (countAbove < 2) return;
        for (int v = 0; v < vocabSize; v++) {
            if (v == minIdx || masked[v]) continue;
            float p = probs[v] / sumExp;
            if (p >= xtcThr) {
                logits[v] = Float.NEGATIVE_INFINITY;
            }
        }
    }

    /**
     * {@link #applyXtc(float[], double, double, long, long)} for DOUBLE logits: CUDA
     * {@code xtcFilterKernel} with AccType&lt;double&gt; = double (rowMax from -DBL_MAX, sumExp and
     * p in double, threshold (double)(float)xtcThreshold, gate draw in float).
     */
    public static void applyXtc(double[] logits, double xtcProbability, double xtcThreshold,
                                 long rootSeed, long row) {
        float u = uniform(rootSeed, row, DRAW_XTC_GATE);
        if (!xtcFires(u, (float) xtcProbability)) return;

        int vocabSize = logits.length;
        double rowMax = -Double.MAX_VALUE;
        for (double x : logits) if (x > rowMax) rowMax = x;
        double sumExp = 0.0;
        for (double x : logits) if (!isMasked(x)) sumExp += sdExp(x - rowMax);
        double xtcThr = (float) xtcThreshold;
        int countAbove = 0;
        double minP = Double.MAX_VALUE;
        int minIdx = vocabSize; // absent: never wins
        for (int v = 0; v < vocabSize; v++) {
            if (isMasked(logits[v])) continue;
            double p = sdExp(logits[v] - rowMax) / sumExp;
            if (p >= xtcThr) {
                countAbove++;
                boolean take = minIdx >= vocabSize || p < minP || (p == minP && v < minIdx);
                if (take) {
                    minP = p;
                    minIdx = v;
                }
            }
        }
        if (countAbove < 2) return;
        for (int v = 0; v < vocabSize; v++) {
            if (v == minIdx || isMasked(logits[v])) continue;
            if (sdExp(logits[v] - rowMax) / sumExp >= xtcThr) logits[v] = Double.NEGATIVE_INFINITY;
        }
    }

    /**
     * Runs the full reference pipeline: penalties -&gt; min-p -&gt; xtc -&gt;
     * temperature/top-k/top-p/sample, and returns the sampled token.
     *
     * <p>Typical-p is not part of this convenience chain. Compose it manually in contract order
     * (penalties -&gt; min-p -&gt; {@link #applyTypicalP} -&gt; XTC -&gt; {@link #sample}), or run the
     * native {@code typical_p_filter} op first and pass its output in here.
     */
    public static int filtered(float[] logitsIn, int[] tokenCounts, double repPenalty, double freqPenalty,
                                double presPenalty, double minP, double xtcProbability, double xtcThreshold,
                                double temperature, int topK, double topP, long seed, int row) {
        long rootSeed = resolveSeed(seed);
        float[] logits = logitsIn.clone();
        if (tokenCounts != null && (repPenalty != 1.0 || freqPenalty != 0.0 || presPenalty != 0.0)) {
            applyPenalties(logits, tokenCounts, repPenalty, freqPenalty, presPenalty);
        }
        if (minP > 0.0) {
            applyMinP(logits, minP);
        }
        if (xtcProbability > 0.0) {
            applyXtc(logits, xtcProbability, xtcThreshold, rootSeed, row);
        }
        return sample(logits, temperature, topK, topP, rootSeed, row);
    }

    // ------------------------------------------------------------------
    // CDF-boundary risk detector (for skipping float-precision-fragile seeds)
    // ------------------------------------------------------------------

    /**
     * Re-derives the same filtered/renormalized distribution as {@link #sample} and reports
     * whether the multinomial target lands within {@code epsilon} of absolute probability mass of
     * any running-sum boundary between consecutive kept tokens (index order) — the exact condition
     * under which a sub-ULP difference between this reference's {@code Math.exp} and the native
     * {@code sd::math::sd_exp} could flip the selected token. Exact-match parity tests should skip
     * (row, seed) pairs flagged by this method rather than asserting unconditional equality.
     */
    public static boolean nearCdfBoundary(float[] logitsIn, double temperature, int topK, double topP,
                                           long rootSeed, long row, float epsilon) {
        return nearCdfBoundary(logitsIn, temperature, topK, topP, rootSeed, row, epsilon, DataType.FLOAT);
    }

    /**
     * {@link #nearCdfBoundary(float[], double, int, double, long, long, float)} over
     * {@code logitsType} logits widened to float: the HALF / BFLOAT16 sentinel is masked, exactly as
     * {@link #sample(float[], double, int, double, long, long, DataType)} sees it.
     */
    public static boolean nearCdfBoundary(float[] logitsIn, double temperature, int topK, double topP,
                                           long rootSeed, long row, float epsilon, DataType logitsType) {
        FilteredDistribution fd = computeFilteredDistribution(logitsIn, temperature, topK, topP, rootSeed, row,
                logitsType);
        float running = 0.0f;
        for (float p : fd.probs) {
            if (p <= 0.0f) continue;
            running += p;
            if (Math.abs(running - fd.target) < epsilon) {
                return true;
            }
        }
        return false;
    }

    /** Convenience overload that resolves {@code seed} internally (must be &gt; 0). */
    public static boolean nearCdfBoundary(float[] logits, double temperature, int topK, double topP,
                                           long seed, int row, float epsilon) {
        return nearCdfBoundary(logits, temperature, topK, topP, resolveSeed(seed), (long) row, epsilon);
    }

    // ------------------------------------------------------------------
    // Processed distribution (tokenSampleProbabilities, speculative_decoding.h)
    // ------------------------------------------------------------------

    /**
     * Re-derives {@code tokenSampleProbabilities}: the probability every token has under {@link #sample}'s
     * temperature -&gt; top-k -&gt; softmax -&gt; top-p pipeline, the kept weights divided by their own sum so that the
     * sampler draws token {@code v} with exactly {@code result[v]}. A masked or dropped column weighs exactly 0 and a
     * row that keeps nothing is all zero. Greedy parameters ({@code temperature <= 0 && topK <= 0 && topP <= 0},
     * {@code tokenSampleIsGreedy}) give the one-hot of {@link #greedy(float[], DataType)}. It is built on the same
     * {@code computeFilteredDistribution} as {@link #sample}, so the two cannot drift apart.
     */
    public static float[] processedProbabilities(float[] logitsIn, double temperature, int topK, double topP,
                                                  DataType logitsType) {
        float[] probabilities = new float[logitsIn.length];
        if (temperature <= 0.0 && topK <= 0 && topP <= 0.0) {
            int best = greedy(logitsIn, logitsType);
            if (best < logitsIn.length) probabilities[best] = 1.0f;
            return probabilities;
        }
        // The draw target is not read here, so the root seed and row are immaterial.
        FilteredDistribution fd = computeFilteredDistribution(logitsIn, temperature, topK, topP, 1L, 0L, logitsType);
        float keptMass = 0.0f;
        for (float p : fd.probs) keptMass += p;
        if (!(keptMass > 0.0f)) return probabilities;
        for (int v = 0; v < probabilities.length; v++) {
            probabilities[v] = fd.probs[v] > 0.0f ? fd.probs[v] / keptMass : 0.0f;
        }
        return probabilities;
    }

    /**
     * Fixture guard for {@link #applyTypicalP}: whether the typical-p cutoff of {@code logits} is
     * fragile under backend summation order. Evaluated in double: deviation classes are the runs of
     * ascending deviation within 1e-5 of each other; the cutoff class is the first whose cumulative
     * mass reaches {@code typicalP}. Fragile when {@code typicalP} lies within {@code massMargin} of
     * that class's lower or upper cumulative mass, or when the next class's deviation is within
     * {@code deviationGap} of the cutoff class (so the bisection threshold could admit it).
     */
    public static boolean typicalPNearCut(float[] logits, double typicalP, double massMargin,
                                          double deviationGap) {
        if (!(typicalP > 0.0 && typicalP < 1.0)) return false;
        int vocabSize = logits.length;
        double rowMax = -Double.MAX_VALUE;
        for (float x : logits) if (x > rowMax) rowMax = x;
        double[] probs = new double[vocabSize];
        double sum = 0.0;
        for (int v = 0; v < vocabSize; v++) {
            probs[v] = isMasked(logits[v], DataType.FLOAT) ? 0.0
                    : Math.exp(Math.max(-88.0, Math.min(88.0, logits[v] - rowMax)));
            sum += probs[v];
        }
        double entropy = 0.0;
        for (int v = 0; v < vocabSize; v++) {
            probs[v] /= sum;
            if (probs[v] > 0.0) entropy -= probs[v] * Math.log(probs[v]);
        }
        final double[] deviation = new double[vocabSize];
        for (int v = 0; v < vocabSize; v++) {
            deviation[v] = probs[v] > 0.0 ? Math.abs(-Math.log(probs[v]) - entropy) : Double.MAX_VALUE;
        }
        Integer[] order = new Integer[vocabSize];
        for (int v = 0; v < vocabSize; v++) order[v] = v;
        Arrays.sort(order, (a, b) -> Double.compare(deviation[a], deviation[b]));
        double cumulative = 0.0;
        int k = 0;
        while (k < vocabSize) {
            int end = k;
            double mass = 0.0;
            while (end < vocabSize && deviation[order[end]] - deviation[order[k]] <= 1e-5) {
                mass += probs[order[end]];
                end++;
            }
            double before = cumulative;
            cumulative += mass;
            if (cumulative >= typicalP) {
                if (typicalP - before < massMargin || cumulative - typicalP < massMargin) return true;
                return end < vocabSize && deviation[order[end]] - deviation[order[end - 1]] < deviationGap;
            }
            k = end;
        }
        return false;
    }

    /**
     * Every token the multinomial draw can select when the running sum is perturbed by less than
     * {@code epsilon} of absolute probability mass: each kept token whose CDF interval meets
     * {@code [target - epsilon, target + epsilon]}, plus the greedy fallback when the final running
     * sum may fall short of the target. For a pair {@link #nearCdfBoundary} does not flag, this is
     * exactly {@code {sample(...)}}; for a flagged pair it is the set a device implementation with a
     * different (but sub-epsilon) summation order may legitimately return.
     */
    public static Set<Integer> admissibleTokens(float[] logitsIn, double temperature, int topK, double topP,
                                                long rootSeed, long row, float epsilon) {
        FilteredDistribution fd = computeFilteredDistribution(logitsIn, temperature, topK, topP, rootSeed, row,
                DataType.FLOAT);
        float lo = fd.target - epsilon;
        float hi = fd.target + epsilon;
        Set<Integer> admissible = new TreeSet<>();
        float running = 0.0f;
        for (int v = 0; v < fd.probs.length; v++) {
            if (fd.probs[v] <= 0.0f) continue;
            float start = running;
            running += fd.probs[v];
            if (running >= lo && start <= hi) admissible.add(v);
        }
        if (running < hi) admissible.add(fallbackToken(fd));
        return admissible;
    }
}
