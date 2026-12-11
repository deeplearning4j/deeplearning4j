/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.sampling;

import org.eclipse.deeplearning4j.llm.generation.sampling.CompositeSampler;
import org.eclipse.deeplearning4j.llm.generation.sampling.GreedySampler;
import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract.NoValidCandidateException;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Random;
import java.util.Set;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * {@link CompositeSampler} under the sampled-token contract ({@code token_sample_semantics.h}):
 * masked columns weigh exactly 0 and are never sampled, masking is decided on the RAW
 * (pre-temperature) logit, and a row with no unmasked column is the no-candidate terminal
 * ({@link NoValidCandidateException} through {@link SampledTokenContract#requireCandidate}) -
 * never a multinomial over NaN probabilities that silently returns the last column.
 */
public class CompositeSamplerNoCandidateTest {
    private static final String NO_CANDIDATE = "Every logit in the row is masked";
    private static final String LOOP_PREFIX = "CompositeSampler: token_sample returned token ";

    static Stream<Arguments> samplerConfigs() {
        return Stream.of(
                Arguments.of("no filters", 1.0, 0, 1.0),
                Arguments.of("temperature only", 0.7, 0, 1.0),
                Arguments.of("topK only", 1.0, 3, 1.0),
                Arguments.of("topP only", 1.0, 0, 0.9),
                Arguments.of("combined", 0.8, 4, 0.95));
    }

    private static CompositeSampler sampler(double temperature, int topK, double topP, long seed) {
        return CompositeSampler.builder()
                .temperature(temperature)
                .topK(topK)
                .topP(topP)
                .seed(seed)
                .build();
    }

    // ---------------------------------------------------------------- fully masked input row

    @ParameterizedTest(name = "{0}: fully masked FLOAT row is terminal")
    @MethodSource("samplerConfigs")
    public void fullyMaskedRowThrowsNoCandidate(String name, double temperature, int topK, double topP) {
        int vocab = 9;
        CompositeSampler s = sampler(temperature, topK, topP, 7L);
        try (INDArray row = Nd4j.valueArrayOf(new long[]{1, vocab}, Double.NEGATIVE_INFINITY, DataType.FLOAT);
             INDArray flat = Nd4j.valueArrayOf(new long[]{vocab}, Double.NEGATIVE_INFINITY, DataType.FLOAT)) {
            NoValidCandidateException e = assertThrows(NoValidCandidateException.class, () -> s.sample(row),
                    name + ": the old path ran a multinomial over NaN probabilities and returned " + (vocab - 1));
            assertEquals(vocab, e.getVocabSize());
            assertEquals(-1, e.getStep());
            assertTrue(e.getMessage().startsWith(LOOP_PREFIX + vocab), e.getMessage());
            assertTrue(e.getMessage().contains(NO_CANDIDATE), e.getMessage());

            assertThrows(NoValidCandidateException.class, () -> s.sample(flat), name + ": rank-1 row");
            assertThrows(NoValidCandidateException.class, () -> s.sampleBatch(row), name + ": sampleBatch");
            assertThrows(NoValidCandidateException.class, () -> s.sampleBatch(flat), name + ": rank-1 sampleBatch");
        }
    }

    // ---------------------------------------------------------------- masked by the sampler's own filters

    /**
     * A row at the dtype mask sentinel. Before the fix, temperature 2.0 divided a HALF -65504
     * (or BFLOAT16 -max) mask into a FINITE value, and top-K / top-P / softmax then treated every
     * column as a uniform candidate. The mask is now decided on the raw logit, so the filtered
     * row stays fully masked and is terminal for every dtype.
     */
    @ParameterizedTest(name = "{0} sentinel row stays terminal through temperature 2 + topK + topP")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    public void sentinelRowIsTerminalAfterTheSamplersFilters(DataType dt) {
        double sentinel = SampledTokenContract.maskSentinel(dt);
        CompositeSampler s = sampler(2.0, 3, 0.9, 11L);
        try (INDArray row = Nd4j.valueArrayOf(new long[]{1, 6}, sentinel, dt)) {
            NoValidCandidateException e = assertThrows(NoValidCandidateException.class, () -> s.sample(row),
                    dt + ": a masked row must not be unmasked by temperature scaling");
            assertEquals(6, e.getVocabSize());
            assertTrue(e.getMessage().contains(NO_CANDIDATE), e.getMessage());
            assertThrows(NoValidCandidateException.class, () -> s.sampleBatch(row), dt + ": sampleBatch");
        }
    }

    /**
     * Control for the predicate: one column just ABOVE the dtype sentinel is a real candidate and
     * is the only token the sampler may return, through the same temperature-2 filter chain that
     * used to lift the masked columns into near-uniform finite values.
     */
    @ParameterizedTest(name = "just above the {0} sentinel is the only candidate")
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF", "BFLOAT16"})
    public void valueJustAboveSentinelIsTheOnlyCandidate(DataType dt) {
        float sentinel = (float) SampledTokenContract.maskSentinel(dt);
        float justAbove;
        switch (dt) {
            case HALF: justAbove = -65472.0f; break;                               // next fp16 above -65504
            case BFLOAT16: justAbove = Float.intBitsToFloat(0xFF7E0000); break;    // next bf16 above -max
            default: justAbove = -Float.MAX_VALUE; break;                          // FLOAT sentinel is -inf
        }
        assertFalse(SampledTokenContract.isMasked(justAbove, dt), "fixture: value must be unmasked");
        float[] values = new float[6];
        Arrays.fill(values, sentinel);
        values[4] = justAbove;
        CompositeSampler s = sampler(2.0, 3, 0.9, 13L);
        try (INDArray f32 = Nd4j.create(values, new long[]{1, values.length}, DataType.FLOAT);
             INDArray row = dt == DataType.FLOAT ? f32.dup() : f32.castTo(dt)) {
            for (int i = 0; i < 32; i++) {
                assertEquals(4, s.sample(row), dt + " draw " + i + ": a masked column was sampled");
            }
            assertArrayEquals(new int[]{4}, s.sampleBatch(row));
        }
    }

    // ---------------------------------------------------------------- batch

    @Test
    public void sampleBatchRejectsAnyFullyMaskedRow() {
        int vocab = 6;
        float[] flat = new float[3 * vocab];
        Arrays.fill(flat, Float.NEGATIVE_INFINITY);
        flat[4] = 3f;                                                           // row 0: only column 4
        flat[2 * vocab + 1] = 7f;                                               // row 2: only column 1
        CompositeSampler s = sampler(0.9, 2, 0.95, 5L);
        try (INDArray logits = Nd4j.create(flat, new long[]{3, vocab}, DataType.FLOAT)) {
            NoValidCandidateException e = assertThrows(NoValidCandidateException.class, () -> s.sampleBatch(logits),
                    "row 1 has no candidate");
            assertEquals(vocab, e.getVocabSize());
            assertTrue(e.getMessage().contains(NO_CANDIDATE), e.getMessage());
        }
        flat[vocab + 2] = -1e30f;                                               // row 1 gets one candidate
        try (INDArray logits = Nd4j.create(flat, new long[]{3, vocab}, DataType.FLOAT)) {
            assertArrayEquals(new int[]{4, 2, 1}, s.sampleBatch(logits));
        }
    }

    /**
     * sample() over more than one row draws from the FIRST row, as the pre-contract
     * implementation did (its flattened cumulative scan reached row 0's mass first), and never
     * returns a flattened index past V. Covers [N, V] in C and F order and a rank-3 input.
     */
    @Test
    public void sampleOnMultiRowInputSamplesTheFirstRow() {
        int vocab = 5;
        float ninf = Float.NEGATIVE_INFINITY;
        float[] flat = new float[3 * vocab];
        Arrays.fill(flat, ninf);
        flat[2] = 1f;                                                           // row 0: only column 2
        flat[vocab + 4] = 9f;                                                   // row 1: only column 4
        flat[2 * vocab] = 9f;                                                   // row 2: only column 0
        CompositeSampler s = sampler(0.8, 3, 0.9, 1L);
        try (INDArray c = Nd4j.create(flat, new long[]{3, vocab}, DataType.FLOAT);
             INDArray f = c.dup('f');
             INDArray rank3 = c.reshape(1, 3, vocab).dup()) {
            for (int i = 0; i < 16; i++) {
                assertEquals(2, s.sample(c), "C-order draw " + i);
                assertEquals(2, s.sample(f), "F-order draw " + i);
                assertEquals(2, s.sample(rank3), "rank-3 draw " + i);
            }
            assertArrayEquals(new int[]{2, 4, 0}, s.sampleBatch(c));
            assertArrayEquals(new int[]{2, 4, 0}, s.sampleBatch(f));
        }
        // A fully masked FIRST row is terminal even when later rows have candidates.
        flat[2] = ninf;
        try (INDArray c = Nd4j.create(flat, new long[]{3, vocab}, DataType.FLOAT)) {
            assertThrows(NoValidCandidateException.class, () -> s.sample(c));
        }
    }

    /**
     * {@link GreedySampler#sample} follows {@link CompositeSampler#sample}: it takes the greedy
     * token of the FIRST row for [N, V] in C and F order and for a rank-3 input. Row 0's best column
     * (2, logit 1) is below row 1's (4, logit 9) and row 2's (0, logit 9), so the former flattened
     * argmax returned {@code V + 4 = 9} and raised the no-candidate error instead of 2.
     */
    @Test
    public void greedySampleOnMultiRowInputTakesTheFirstRow() {
        int vocab = 5;
        float[] flat = new float[3 * vocab];
        Arrays.fill(flat, -5f);
        flat[2] = 1f;                                                           // row 0: best column 2
        flat[vocab + 4] = 9f;                                                   // row 1: best column 4
        flat[2 * vocab] = 9f;                                                   // row 2: best column 0
        GreedySampler g = new GreedySampler();
        CompositeSampler s = sampler(0.8, 1, 1.0, 3L);
        try (INDArray c = Nd4j.create(flat, new long[]{3, vocab}, DataType.FLOAT);
             INDArray f = c.dup('f');
             INDArray rank3 = c.reshape(1, 3, vocab).dup();
             INDArray flatRow = Nd4j.create(Arrays.copyOf(flat, vocab), new long[]{vocab}, DataType.FLOAT);
             INDArray oneRow = Nd4j.create(Arrays.copyOf(flat, vocab), new long[]{1, vocab}, DataType.FLOAT)) {
            assertEquals('f', f.ordering(), "fixture: F-order copy");
            assertEquals(2, g.sample(c), "C-order [N, V]");
            assertEquals(2, g.sample(f), "F-order [N, V]");
            assertEquals(2, g.sample(rank3), "rank-3 [1, N, V]");
            assertEquals(2, g.sample(flatRow), "[V]");
            assertEquals(2, g.sample(oneRow), "[1, V]");
            // Same row as CompositeSampler (top-K 1 makes it deterministic).
            assertEquals(s.sample(c), g.sample(c));
            assertEquals(s.sample(f), g.sample(f));
            assertEquals(s.sample(rank3), g.sample(rank3));
            // sampleBatch still returns one token per row.
            assertArrayEquals(new int[]{2, 4, 0}, g.sampleBatch(c));
            assertArrayEquals(new int[]{2, 4, 0}, g.sampleBatch(f));
            // The input is read in place, not modified.
            assertEquals(9f, c.getFloat(1, 4), 0f);
        }
        // A fully masked FIRST row is terminal for greedy too, even when later rows have candidates.
        Arrays.fill(flat, 0, vocab, Float.NEGATIVE_INFINITY);
        GreedySampler g2 = new GreedySampler();
        try (INDArray c = Nd4j.create(flat, new long[]{3, vocab}, DataType.FLOAT);
             INDArray f = c.dup('f')) {
            NoValidCandidateException e = assertThrows(NoValidCandidateException.class, () -> g2.sample(c));
            assertEquals(vocab, e.getVocabSize(), "the error carries the row length V, not N * V");
            assertThrows(NoValidCandidateException.class, () -> g2.sample(f));
        }
    }

    // ---------------------------------------------------------------- dtype contract

    /** The native token_sample / softmax ops are ALL_FLOATS: integer logits were never sampleable. */
    @ParameterizedTest(name = "{0} logits are rejected")
    @EnumSource(value = DataType.class, names = {"INT", "LONG", "BYTE", "BOOL"})
    public void nonFloatLogitsAreRejected(DataType dt) {
        CompositeSampler s = sampler(0.7, 2, 0.9, 2L);
        try (INDArray logits = Nd4j.ones(DataType.FLOAT, 2, 4).castTo(dt)) {
            for (IllegalArgumentException e : new IllegalArgumentException[]{
                    assertThrows(IllegalArgumentException.class, () -> s.sample(logits)),
                    assertThrows(IllegalArgumentException.class, () -> s.sampleBatch(logits)),
                    assertThrows(IllegalArgumentException.class, () -> s.getDistribution(logits))}) {
                assertTrue(e.getMessage().contains("logits must be FLOAT, DOUBLE, HALF or BFLOAT16"), e.getMessage());
            }
        }
    }

    /** getDistribution keeps the input dtype and shape; masked columns are exactly 0. */
    @ParameterizedTest(name = "getDistribution keeps {0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    public void getDistributionKeepsTheInputDtype(DataType dt) {
        float sentinel = (float) SampledTokenContract.maskSentinel(dt);
        float[] values = {0.5f, sentinel, 1.5f, 1.0f, sentinel, -0.25f};
        CompositeSampler s = sampler(1.5, 0, 1.0, 4L);
        try (INDArray f32 = Nd4j.create(values, new long[]{2, 3}, DataType.FLOAT);
             INDArray logits = f32.castTo(dt);
             INDArray dist = s.getDistribution(logits)) {
            assertEquals(dt, dist.dataType());
            assertArrayEquals(logits.shape(), dist.shape());
            double tolerance = dt == DataType.DOUBLE || dt == DataType.FLOAT ? 1e-6 : 1e-2;
            for (int r = 0; r < 2; r++) {
                assertEquals(1.0, dist.getRow(r).sumNumber().doubleValue(), tolerance, dt + " row " + r);
            }
            assertEquals(0.0, dist.getDouble(0, 1), 0.0, dt + ": masked column must weigh exactly 0");
            assertEquals(0.0, dist.getDouble(1, 1), 0.0, dt + ": masked column must weigh exactly 0");
        }
    }

    // ---------------------------------------------------------------- near -FLT_MAX, temperature < 1

    /**
     * The mask is decided on the RAW logit ({@code tokenSampleIsMasked<T, AccT>}): a FLOAT
     * {@code -Float.MAX_VALUE} (DOUBLE {@code -Double.MAX_VALUE}) is NOT masked, even though
     * temperature 0.5 would scale it past the AccT range. The scaled value saturates to
     * {@code -MAX} ({@code tokenSampleTemperatureScale}), so next to a finite column it keeps
     * the weight {@code sd_exp(-MAX - rowMax) = exp(-88)} (the clamped exponent) and a u == 0 draw
     * picks it (first kept column in index order). The pre-fix Java path decided the mask AFTER
     * temperature, treated the overflowed -inf as masked, and returned column 2.
     */
    @ParameterizedTest(name = "{0}: lowest finite logit stays unmasked under temperature 0.5")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    public void lowestFiniteLogitIsUnmaskedUnderTemperatureBelowOne(DataType dt) {
        double lowest = dt == DataType.FLOAT ? -Float.MAX_VALUE : -Double.MAX_VALUE;
        double ninf = Double.NEGATIVE_INFINITY;
        assertFalse(SampledTokenContract.isMasked(lowest, dt), "fixture: the raw logit is unmasked");
        double scaled = dt == DataType.FLOAT ? (double) ((float) lowest * (float) (1.0 / 0.5)) : lowest * (1.0 / 0.5);
        assertEquals(ninf, scaled, "fixture: the unsaturated product overflows AccT at temperature 0.5");

        double[] raw = {ninf, lowest, 0.0, ninf};
        double[] w = SampledTokenContract.tokenSampleWeights(raw, dt, 0.5, 0, 1.0);
        double expWeight = dt == DataType.FLOAT ? (double) (float) Math.exp(-88.0) : Math.exp(-88.0);
        assertEquals(0.0, w[0], 0.0);
        assertEquals(expWeight, w[1], 0.0, dt + ": unmasked overflowed column weighs sd_exp(-88), not 0");
        assertEquals(0.0, w[3], 0.0);
        assertTrue(w[2] > 0.99, dt + ": the finite column holds the mass: " + w[2]);

        assertEquals(1, SampledTokenContract.tokenSamplePick(raw, dt, 0.5, 0, 1.0, 0.0),
                dt + ": u == 0 picks the first kept column (the unmasked -MAX one)");
        assertEquals(2, SampledTokenContract.tokenSamplePick(raw, dt, 0.5, 0, 1.0, 0.5));
        // Top-K 1: the threshold is 0 and the overflowed column's -inf is below it (native drop).
        assertEquals(2, SampledTokenContract.tokenSamplePick(raw, dt, 0.5, 1, 1.0, 0.0));
        // Temperature > 1 does not overflow: the column is an ordinary (tiny) candidate.
        assertEquals(1, SampledTokenContract.tokenSamplePick(raw, dt, 2.0, 0, 1.0, 0.0));

        // Through the sampler: the distribution keeps the unmasked column's nonzero weight.
        CompositeSampler s = sampler(0.5, 0, 1.0, 21L);
        try (INDArray row = Nd4j.create(raw, new long[]{1, raw.length}, dt);
             INDArray dist = s.getDistribution(row)) {
            assertEquals(expWeight, dist.getDouble(0, 1), 0.0, dt + ": getDistribution");
            for (int i = 0; i < 16; i++) {
                assertEquals(2, s.sample(row), dt + " draw " + i);
            }
        }

        // Every unmasked column would overflow: the saturated tv is -MAX, so rowMax is the finite
        // -MAX (not -inf), the column weighs exp(0) = 1 (not -inf - -inf = NaN) and it is the
        // sampled token for every draw - a valid candidate, never V and never the terminal.
        double[] allOverflow = {ninf, lowest, ninf};
        double[] wAll = SampledTokenContract.tokenSampleWeights(allOverflow, dt, 0.5, 0, 1.0);
        assertArrayEquals(new double[]{0.0, 1.0, 0.0}, wAll, 0.0,
                dt + ": the only unmasked column holds all the mass after saturation");
        for (double u : new double[]{0.0, 0.25, 0.999}) {
            assertEquals(1, SampledTokenContract.tokenSamplePick(allOverflow, dt, 0.5, 0, 1.0, u),
                    dt + ": u = " + u + " picks the unmasked column");
        }
        // Top-K 1 and top-P keep it: it is the k-th largest tv and the whole mass.
        assertEquals(1, SampledTokenContract.tokenSamplePick(allOverflow, dt, 0.5, 1, 0.5, 0.25));
        try (INDArray row = Nd4j.create(allOverflow, new long[]{1, allOverflow.length}, dt)) {
            for (int i = 0; i < 16; i++) {
                assertEquals(1, s.sample(row), dt + " draw " + i + ": the overflowed column is the candidate");
            }
            assertArrayEquals(new int[]{1}, s.sampleBatch(row));
            assertEquals(1, sampler(2.0, 0, 1.0, 22L).sample(row),
                    dt + ": without the overflow the column is the only candidate too");
        }

        // Two unmasked overflowing columns tie at -MAX: equal weights, both reachable, the lower
        // index first in the index-order CDF scan.
        double[] twoOverflow = {lowest, ninf, lowest};
        assertEquals(0, SampledTokenContract.tokenSamplePick(twoOverflow, dt, 0.5, 0, 1.0, 0.25));
        assertEquals(2, SampledTokenContract.tokenSamplePick(twoOverflow, dt, 0.5, 0, 1.0, 0.75));
    }

    /**
     * The penalty half of the overflow rule ({@code tokenSamplePenalize} /
     * {@code tokenSampleStorePenalized}) on the device penalty path ({@code sampling_penalties}):
     * a repetition penalty &gt; 1 on an unmasked lowest-finite logit stores the lowest finite
     * UNMASKED value of the penalty's store range, never -inf or the HALF / BFLOAT16 sentinel, so
     * the column stays a candidate; a masked column stays masked; a non-overflowing logit is the
     * plain product. The native penalty runs in FLOAT for every dtype, so a DOUBLE
     * {@code -Double.MAX_VALUE} is stored as {@code -Float.MAX_VALUE} (the DOUBLE store range is
     * {@code +-FLT_MAX}).
     */
    @ParameterizedTest(name = "{0}: repetition penalty never overflows an unmasked logit into the mask")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    public void repetitionPenaltyKeepsTheLowestFiniteLogitUnmasked(DataType dt) {
        final double lowestUnmasked;
        final double lowestPenalized;
        switch (dt) {
            case HALF: lowestUnmasked = -65472.0; lowestPenalized = lowestUnmasked; break;
            case BFLOAT16: lowestUnmasked = Float.intBitsToFloat(0xFF7E0000); lowestPenalized = lowestUnmasked; break;
            case DOUBLE: lowestUnmasked = -Double.MAX_VALUE; lowestPenalized = -Double.MAX_VALUE; break;
            default: lowestUnmasked = -Float.MAX_VALUE; lowestPenalized = lowestUnmasked; break;
        }
        assertEquals(lowestPenalized, SampledTokenContract.clampUnmaskedStore(lowestUnmasked * 1.5, dt), 0.0,
                dt + ": host mirror of tokenSampleStorePenalized");
        double sentinel = SampledTokenContract.maskSentinel(dt);
        double[] values = {lowestUnmasked, sentinel, -2.0, 1.0};
        try (INDArray logits = Nd4j.create(values, new long[]{values.length}, dt);
             INDArray penalized = SamplerUtils.applyRepetitionPenalty(logits, new int[]{0, 1, 2}, 1.5)) {
            double[] out = penalized.toDoubleVector();
            assertEquals(lowestPenalized, out[0], 0.0, dt + ": saturates to the lowest unmasked stored value");
            assertFalse(SampledTokenContract.isMasked(out[0], dt), dt + ": the penalized column stays a candidate");
            assertEquals(sentinel, out[1], 0.0, dt + ": a masked column is left untouched");
            assertEquals(-3.0, out[2], 0.0, dt + ": non-overflowing penalty is the plain product");
            assertEquals(1.0, out[3], 0.0, dt + ": unseen column untouched");
        }
        // A rewarding penalty (< 1) must not lift the finite HALF/BFLOAT16 sentinel off the mask
        // (-65504 * 0.5 = -32752 would be a candidate): masked columns skip the penalty, as native.
        try (INDArray logits = Nd4j.create(values, new long[]{1, values.length}, dt);
             INDArray rewarded = SamplerUtils.applyTokenPenalties(logits, new int[]{0, 1, 2}, 0.5, -0.125, 0.0)) {
            double[] out = rewarded.toDoubleVector();
            assertEquals(sentinel, out[1], 0.0, dt + ": rewarding penalties leave the masked column at the sentinel");
            assertTrue(SampledTokenContract.isMasked(out[1], dt));
            assertEquals(-0.875, out[2], 0.0, dt + ": -2 * 0.5 + 0.125");
            assertFalse(SampledTokenContract.isMasked(out[0], dt), dt + ": the lowest unmasked logit stays a candidate");
        }
    }

    // ---------------------------------------------------------------- normal rows still sample

    @Test
    public void partiallyMaskedRowNeverSamplesAMaskedColumn() {
        float ninf = Float.NEGATIVE_INFINITY;
        float[] values = {ninf, 1.0f, ninf, 1.5f, ninf, ninf};
        // topK above the candidate count: the k-th value is -inf and nothing extra is cut.
        CompositeSampler s = sampler(1.3, 5, 0.99, 3L);
        Set<Integer> seen = new HashSet<>();
        try (INDArray row = Nd4j.createFromArray(values)) {
            for (int i = 0; i < 200; i++) {
                int token = s.sample(row);
                assertTrue(token == 1 || token == 3, "draw " + i + " sampled masked column " + token);
                seen.add(token);
            }
        }
        assertEquals(Set.of(1, 3), seen, "both candidates must be reachable");
    }

    /**
     * A normal row samples a valid token on the device, draw for draw equal to a host reference
     * of the native multinomial rule. The sampler's {@link Random} (seeded like the sampler) only
     * supplies one native seed per sample ({@link SamplerUtils#nativeSeed}); the uniform itself is
     * the native {@code tokenSampleUniform(seed, row 0, DRAW_TARGET)}. Draws whose target lands
     * within float noise of a CDF boundary are skipped (Math.exp vs the native expf).
     */
    @Test
    public void temperatureOnlyMatchesHostReferenceDrawForDraw() {
        float[] values = {0.5f, 2.0f, -1.0f, 1.25f, Float.NEGATIVE_INFINITY, 0.0f, 3.0f};
        double temperature = 0.7;
        long seed = 1234L;
        CompositeSampler s = sampler(temperature, 0, 1.0, seed);
        Random reference = new Random(seed);
        Set<Integer> seen = new HashSet<>();
        int compared = 0;
        try (INDArray row = Nd4j.createFromArray(values)) {
            for (int i = 0; i < 64; i++) {
                long nativeSeed = SamplerUtils.nativeSeed(reference);
                double u = TokenSampleReference.uniform(nativeSeed, 0, TokenSampleReference.DRAW_TARGET);
                int expected = referencePick(values, temperature, u);
                int actual = s.sample(row);
                assertTrue(actual >= 0 && actual < values.length, "draw " + i + " out of range: " + actual);
                assertNotEquals(4, actual, "draw " + i + " sampled the masked column");
                if (!TokenSampleReference.nearCdfBoundary(values, temperature, 0, 0.0, nativeSeed, 0L, 1e-5f)) {
                    assertEquals(expected, actual, "draw " + i);
                    compared++;
                }
                seen.add(actual);
            }
        }
        assertTrue(compared > 32, "too many draws landed on a CDF boundary: " + compared);
        assertTrue(seen.size() > 1, "a temperature-0.7 row over 64 draws must vary: " + seen);
    }

    /**
     * {@link CompositeSampler#sample(INDArray, long)} is a pure function of (row, seed): the same
     * explicit seed gives the same token as a direct {@code token_sample} launch, and a sampler's
     * seed stream ({@link CompositeSampler#nextNativeSeed}) is {@link SamplerUtils#nativeSeed} of a
     * {@code Random} seeded like the sampler.
     */
    @Test
    public void explicitSeedMatchesTheNativeOpAndTheSeedStream() {
        float[] values = {0.5f, 2.0f, -1.0f, 1.25f, Float.NEGATIVE_INFINITY, 0.0f, 3.0f};
        CompositeSampler s = sampler(0.9, 4, 0.95, 77L);
        Random mirror = new Random(77L);
        for (int i = 0; i < 8; i++) {
            assertEquals(SamplerUtils.nativeSeed(mirror), s.nextNativeSeed(), "seed " + i);
        }
        try (INDArray row = Nd4j.createFromArray(values);
             INDArray batch = Nd4j.create(new float[][]{values, values})) {
            for (long seed : new long[]{1L, 42L, 987654321L}) {
                int[] direct = SamplerUtils.sampleCandidates(batch, 0.9, 4, 0.95, seed, "test", 0);
                assertEquals(direct[0], s.sample(row, seed), "sample(row, " + seed + ") vs token_sample row 0");
                assertArrayEquals(direct, s.sampleBatch(batch, seed), "sampleBatch(batch, " + seed + ")");
            }
        }
    }

    // ---------------------------------------------------------------- host pick rule

    @Test
    public void multinomialPickFollowsTheNativeRule() {
        float ninf = Float.NEGATIVE_INFINITY;
        // u == 0: the old cumulative scan returned masked column 0 (0 <= cumsum 0); masked columns
        // weigh exactly 0 and are never picked, not even with u == 0.
        assertEquals(1, SampledTokenContract.multinomialPick(new double[]{ninf, 2, 3}, DataType.FLOAT, 0.0));
        // weights {1, 3}: target u * 4 reaches column 0 for u < 0.25, column 1 above it.
        double[] twoToOne = {ninf, 0.0, ninf, Math.log(3.0)};
        assertEquals(1, SampledTokenContract.multinomialPick(twoToOne, DataType.FLOAT, 0.24));
        assertEquals(3, SampledTokenContract.multinomialPick(twoToOne, DataType.FLOAT, 0.26));
        assertEquals(3, SampledTokenContract.multinomialPick(twoToOne, DataType.FLOAT, Math.nextDown(1.0)));
        // Fully masked: the no-candidate id V, for the dtype's own sentinel.
        assertEquals(3, SampledTokenContract.multinomialPick(new double[]{ninf, ninf, ninf}, DataType.FLOAT, 0.5));
        assertEquals(4, SampledTokenContract.multinomialPick(new double[]{-65504, -65504, -70000, ninf},
                DataType.HALF, 0.5));
        // The HALF sentinel is not a mask for a FLOAT row.
        assertEquals(0, SampledTokenContract.multinomialPick(new double[]{-65504, ninf}, DataType.FLOAT, 0.5));
        // NaN is masked (tokenSampleIsMasked, INC-513f's named exception to NaN-first): a NaN column is never a
        // candidate, so {NaN, -inf} is fully masked and yields the no-candidate id V, wherever the NaN sits.
        assertEquals(2, SampledTokenContract.multinomialPick(new double[]{Double.NaN, ninf}, DataType.FLOAT, 0.5));
        assertEquals(2, SampledTokenContract.multinomialPick(new double[]{ninf, Double.NaN}, DataType.FLOAT, 0.5));
        // A partially-NaN row picks among its finite columns, a NaN never taking the pick.
        assertEquals(1, SampledTokenContract.multinomialPick(new double[]{Double.NaN, 1.0}, DataType.FLOAT, 0.5));
        assertEquals(0, SampledTokenContract.multinomialPick(new double[]{1.0, Double.NaN}, DataType.FLOAT, 0.5));
        assertThrows(NoValidCandidateException.class, () -> SampledTokenContract.requireCandidate(
                SampledTokenContract.multinomialPick(new double[]{ninf, ninf}, DataType.FLOAT, 0.1), 2, "pick", 0));
    }

    /**
     * Native FLOAT multinomial rule over temperature-scaled logits, written out independently in
     * f32 arithmetic (AccT = float): tv = logit * (float) (1 / T), weights exp(tv - max)
     * normalized by their sum, target = (float) u * keptMass, index-order scan. The fixture's
     * exponents stay far inside sd_exp's [-88, 88] clamp.
     */
    private static int referencePick(float[] logits, double temperature, double u) {
        final float invTemp = (float) (1.0 / temperature);
        final int vocab = logits.length;
        float[] scaled = new float[vocab];
        float max = Float.NEGATIVE_INFINITY;
        for (int v = 0; v < vocab; v++) {
            scaled[v] = logits[v] * invTemp;
            max = Math.max(max, scaled[v]);
        }
        float[] weight = new float[vocab];
        float sum = 0f;
        for (int v = 0; v < vocab; v++) {
            weight[v] = logits[v] == Float.NEGATIVE_INFINITY ? 0f : (float) Math.exp(scaled[v] - max);
            sum += weight[v];
        }
        float keptMass = 0f;
        for (int v = 0; v < vocab; v++) {
            weight[v] /= sum;
            keptMass += weight[v];
        }
        float target = (float) u * keptMass;
        float running = 0f;
        int best = vocab;
        for (int v = 0; v < vocab; v++) {
            if (!(weight[v] > 0f)) {
                continue;
            }
            if (best == vocab || weight[v] > weight[best]) {
                best = v;
            }
            running += weight[v];
            if (running >= target) {
                return v;
            }
        }
        return best;
    }
}
