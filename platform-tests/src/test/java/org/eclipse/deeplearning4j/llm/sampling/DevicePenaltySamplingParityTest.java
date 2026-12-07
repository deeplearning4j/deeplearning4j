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

import org.eclipse.deeplearning4j.llm.generation.sampling.CompositeSampler;
import org.eclipse.deeplearning4j.llm.generation.sampling.GreedySampler;
import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.eclipse.deeplearning4j.llm.generation.sampling.Sampler;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The decode-loop samplers ({@link CompositeSampler}, {@link GreedySampler} through
 * {@link Sampler#sample(INDArray, SamplingConfig, INDArray)}, as {@code TextGenerator} drives them)
 * apply the repetition / frequency / presence penalties ON THE DEVICE through the native
 * {@code sampling_penalties} op against a device-resident token history, instead of the former
 * host loop (full logits row to the host, per-token get/put, row back to the device).
 *
 * <p>Parity contract checked here, for fixed seeds across penalty configurations:</p>
 * <ul>
 *   <li>the device penalties equal the host reference ({@link TokenSampleReference#applyPenalties},
 *       the bit-exact mirror of {@code tokenSamplePenalize} / {@code tokenSampleStorePenalized})
 *       element for element;</li>
 *   <li>the device path gives IDENTICAL tokens to the host-penalty reference path (penalties
 *       applied on the host, then the same native min-p / typical-p / XTC / token_sample stages
 *       with the same seed) - so the only thing that changed is where the penalty runs;</li>
 *   <li>without typical-p, the tokens also equal the fully host reference pipeline (skipping
 *       draws within float noise of a CDF boundary);</li>
 *   <li>which tokens count: every in-range history id (prompt AND generated, repeats counted),
 *       ids outside {@code [0, V)} (a {@code -1} pad in particular) never;</li>
 *   <li>the no-candidate terminal (id {@code V}) still raises
 *       {@link SampledTokenContract.NoValidCandidateException}; the input row is never modified.</li>
 * </ul>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class DevicePenaltySamplingParityTest extends BaseNd4jTestWithBackends {

    private static final int VOCAB = 64;
    private static final float CDF_EPSILON = 1e-5f;
    private static final long[] SAMPLER_SEEDS = {11L, 1234L, 987654321L};
    private static final int DRAWS_PER_SEED = 8;
    /** Prompt + generated history: repeats, and out-of-range ids (-1 pad, V, V + 6) that never count. */
    private static final int[] HISTORY = {3, 3, 7, 10, 0, 63, -1, VOCAB, VOCAB + 6, 3, 12, 7};

    /** One penalty / filter configuration. */
    private static final class Case {
        final String name;
        final double rep, freq, pres, minP, typicalP, xtcProbability, xtcThreshold;
        final double temperature;
        final int topK;
        final double topP;

        Case(String name, double rep, double freq, double pres, double minP, double typicalP,
             double xtcProbability, double xtcThreshold, double temperature, int topK, double topP) {
            this.name = name;
            this.rep = rep;
            this.freq = freq;
            this.pres = pres;
            this.minP = minP;
            this.typicalP = typicalP;
            this.xtcProbability = xtcProbability;
            this.xtcThreshold = xtcThreshold;
            this.temperature = temperature;
            this.topK = topK;
            this.topP = topP;
        }

        SamplingConfig config(long seed) {
            return build(rep, freq, pres, seed);
        }

        /** Same filters, penalties off: what runs after the host-side penalties of the reference. */
        SamplingConfig withoutPenalties(long seed) {
            return build(1.0, 0.0, 0.0, seed);
        }

        private SamplingConfig build(double r, double f, double p, long seed) {
            return SamplingConfig.builder()
                    .doSample(true)
                    .temperature(temperature).topK(topK).topP(topP)
                    .repetitionPenalty(r).frequencyPenalty(f).presencePenalty(p)
                    .minP(minP).typicalP(typicalP)
                    .xtcProbability(xtcProbability).xtcThreshold(xtcThreshold)
                    .seed(seed)
                    .build();
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static Case[] cases() {
        return new Case[]{
                new Case("repetition", 1.3, 0.0, 0.0, 0.0, 1.0, 0.0, 0.1, 0.8, 0, 1.0),
                new Case("rewarding repetition", 0.7, 0.0, 0.0, 0.0, 1.0, 0.0, 0.1, 0.8, 0, 1.0),
                new Case("frequency", 1.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.1, 0.9, 0, 0.95),
                new Case("presence", 1.0, 0.0, 0.75, 0.0, 1.0, 0.0, 0.1, 0.9, 16, 1.0),
                new Case("negative frequency", 1.0, -0.25, 0.0, 0.0, 1.0, 0.0, 0.1, 1.0, 0, 1.0),
                new Case("combined", 1.2, 0.3, 0.2, 0.0, 1.0, 0.0, 0.1, 0.8, 20, 0.9),
                new Case("combined + min-p", 1.2, 0.3, 0.2, 0.05, 1.0, 0.0, 0.1, 0.8, 20, 0.9),
                new Case("combined + typical-p", 1.2, 0.3, 0.2, 0.0, 0.9, 0.0, 0.1, 0.7, 0, 1.0),
                new Case("combined + xtc", 1.2, 0.3, 0.2, 0.0, 1.0, 0.5, 0.05, 0.9, 0, 0.95)};
    }

    private static float[] rawRow() {
        float[] raw = new float[VOCAB];
        for (int i = 0; i < VOCAB; i++) {
            raw[i] = (float) (3.0 * Math.cos(i * 0.21) - 0.02 * i);
        }
        return raw;
    }

    private static int[] counts(int[] history) {
        int[] counts = new int[VOCAB];
        for (int id : history) {
            if (id >= 0 && id < VOCAB) counts[id]++;
        }
        return counts;
    }

    /** The history exactly as TextGenerator holds it: its {@code input_ids}, [1, L] INT32 on the device. */
    private static INDArray deviceHistory(int[] history) {
        return Nd4j.createFromArray(history).reshape(1, history.length);
    }

    private static float[] hostPenalized(float[] raw, int[] counts, Case c, DataType type) {
        float[] out = raw.clone();
        TokenSampleReference.applyPenalties(out, counts, c.rep, c.freq, c.pres, type);
        return out;
    }

    /**
     * Host-penalty reference token: the penalties on the HOST (bit-exact reference), then the
     * remaining native stages and token_sample with the same seed and the sampler's parameters.
     */
    private static int hostPenaltyReferenceToken(float[] hostPenalized, Case c, CompositeSampler sampler, long seed) {
        try (INDArray penalizedRow = Nd4j.createFromArray(hostPenalized)) {
            INDArray filtered = SamplerUtils.applyPreSampleFilters(penalizedRow, c.withoutPenalties(seed),
                    (INDArray) null, seed);
            try {
                return SamplerUtils.sampleCandidates(filtered, sampler.getTemperature(), sampler.getTopK(),
                        sampler.getTopP(), seed, "hostPenaltyReference", 0)[0];
            } finally {
                if (filtered != penalizedRow) filtered.close();
            }
        }
    }

    // ------------------------------------------------------------------ penalties alone

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void devicePenaltiesEqualTheHostReference(Nd4jBackend backend) {
        final float[] raw = rawRow();
        final int[] counts = counts(HISTORY);
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
            for (Case c : cases()) {
                try (INDArray floats = Nd4j.createFromArray(raw.clone());
                     INDArray row = floats.castTo(type);
                     INDArray history = deviceHistory(HISTORY)) {
                    // Device history (the decode-loop form) and the int[] convenience form.
                    INDArray viaDevice = SamplerUtils.applyTokenPenalties(row, history, c.rep, c.freq, c.pres);
                    INDArray viaInts = SamplerUtils.applyTokenPenalties(row, HISTORY, c.rep, c.freq, c.pres);
                    try {
                        if (type == DataType.DOUBLE) {
                            // Native CPU & CUDA applyLogitPenalties_ compute DOUBLE logits in double (SamplerAcc<double>).
                            final double[] storedDouble = row.toDoubleVector();
                            final double[] expectedDouble = storedDouble.clone();
                            TokenSampleReference.applyPenalties(expectedDouble, counts, c.rep, c.freq, c.pres);
                            assertArrayEquals(expectedDouble, viaDevice.toDoubleVector(), 0.0,
                                    type + " " + c + ": device-history penalties vs host reference");
                            assertArrayEquals(expectedDouble, viaInts.toDoubleVector(), 0.0,
                                    type + " " + c + ": int[] penalties vs host reference");
                            assertArrayEquals(storedDouble, row.toDoubleVector(), 0.0, type + " " + c + ": input row modified");
                        } else {
                            // The reference penalizes the stored (dtype-rounded) logits in float and stores
                            // the clamped result back in the logits dtype, as tokenSampleStorePenalized does.
                            final float[] stored = row.toFloatVector();
                            final float[] expected;
                            try (INDArray penalizedFloats = Nd4j.createFromArray(hostPenalized(stored, counts, c, type));
                                 INDArray rounded = penalizedFloats.castTo(type)) {
                                expected = rounded.toFloatVector();
                            }
                            assertArrayEquals(expected, viaDevice.toFloatVector(), 0.0f,
                                    type + " " + c + ": device-history penalties vs host reference");
                            assertArrayEquals(expected, viaInts.toFloatVector(), 0.0f,
                                    type + " " + c + ": int[] penalties vs host reference");
                            assertArrayEquals(stored, row.toFloatVector(), 0.0f, type + " " + c + ": input row modified");
                        }
                    } finally {
                        if (viaDevice != row) viaDevice.close();
                        if (viaInts != row) viaInts.close();
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void penaltiesOffOrEmptyHistoryReturnTheInputItself(Nd4jBackend backend) {
        try (INDArray row = Nd4j.createFromArray(rawRow());
             INDArray history = deviceHistory(HISTORY);
             INDArray empty = Nd4j.createFromArray(new int[0])) {
            assertTrue(row == SamplerUtils.applyTokenPenalties(row, history, 1.0, 0.0, 0.0), "penalties off");
            assertTrue(row == SamplerUtils.applyTokenPenalties(row, empty, 1.3, 0.2, 0.1), "empty history");
            assertTrue(row == SamplerUtils.applyTokenPenalties(row, (INDArray) null, 1.3, 0.2, 0.1), "no history");
            assertTrue(row == SamplerUtils.applyTokenPenalties(row, new int[0], 1.3, 0.2, 0.1), "empty int[]");
        }
    }

    // ------------------------------------------------------------------ sampled tokens

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void compositeSamplerTokensMatchTheHostPenaltyReference(Nd4jBackend backend) {
        final float[] raw = rawRow();
        final int[] counts = counts(HISTORY);
        for (Case c : cases()) {
            final float[] penalized = hostPenalized(raw, counts, c, DataType.FLOAT);
            int fullReferenceCompared = 0;
            for (long samplerSeed : SAMPLER_SEEDS) {
                // Exactly the sampler TextGenerator builds from the config.
                Sampler built = Sampler.fromConfig(c.config(samplerSeed));
                assertTrue(built instanceof CompositeSampler, c + ": sampling config builds a CompositeSampler");
                CompositeSampler sampler = (CompositeSampler) built;
                Random seedMirror = new Random(samplerSeed);
                try (INDArray row = Nd4j.createFromArray(raw.clone());
                     INDArray history = deviceHistory(HISTORY)) {
                    for (int draw = 0; draw < DRAWS_PER_SEED; draw++) {
                        final long seed = SamplerUtils.nativeSeed(seedMirror);
                        final int device = sampler.sample(row, c.config(samplerSeed), history);
                        final String where = c + " samplerSeed=" + samplerSeed + " draw=" + draw;

                        assertEquals(hostPenaltyReferenceToken(penalized, c, sampler, seed), device,
                                where + ": device penalties vs host-penalty reference");
                        assertEquals(SamplerUtils.sampleToken(row, c.config(samplerSeed), HISTORY, seed), device,
                                where + ": device history vs int[] history chain");

                        if (c.typicalP >= 1.0) {
                            float[] filtered = penalized.clone();
                            if (c.minP > 0.0) TokenSampleReference.applyMinP(filtered, c.minP);
                            if (c.xtcProbability > 0.0) {
                                TokenSampleReference.applyXtc(filtered, c.xtcProbability, c.xtcThreshold, seed, 0L);
                            }
                            if (!TokenSampleReference.nearCdfBoundary(filtered, sampler.getTemperature(),
                                    sampler.getTopK(), sampler.getTopP(), seed, 0L, CDF_EPSILON)) {
                                assertEquals(TokenSampleReference.sample(filtered, sampler.getTemperature(),
                                                sampler.getTopK(), sampler.getTopP(), seed, 0L), device,
                                        where + ": device path vs full host reference");
                                fullReferenceCompared++;
                            }
                        }
                    }
                    assertArrayEquals(raw, row.toFloatVector(), 0.0f, c + ": the input row must not be modified");
                }
            }
            if (c.typicalP >= 1.0) {
                assertTrue(fullReferenceCompared > 0, c + ": every draw landed on a CDF boundary; pick other seeds");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void greedySamplerAppliesTheDevicePenalties(Nd4jBackend backend) {
        final float[] raw = rawRow();
        final int[] counts = counts(HISTORY);
        GreedySampler greedy = new GreedySampler();
        for (Case c : cases()) {
            SamplingConfig config = SamplingConfig.builder()
                    .doSample(false)
                    .repetitionPenalty(c.rep).frequencyPenalty(c.freq).presencePenalty(c.pres)
                    .build();
            float[] penalized = hostPenalized(raw, counts, c, DataType.FLOAT);
            try (INDArray row = Nd4j.createFromArray(raw.clone());
                 INDArray history = deviceHistory(HISTORY)) {
                int expected = TokenSampleReference.greedy(penalized);
                assertEquals(expected, greedy.sample(row, config, history), c + ": greedy over the penalized row");
                assertEquals(TokenSampleReference.greedy(raw), greedy.sample(row, null, history),
                        c + ": no config, no penalty");
            }
        }
        // The penalties change the greedy pick here: the raw argmax (column 0, logit 3.0) is
        // seen twice and pushed below column 1 by a frequency penalty.
        SamplingConfig strong = SamplingConfig.builder().doSample(false).frequencyPenalty(1.0).build();
        try (INDArray row = Nd4j.createFromArray(raw.clone());
             INDArray history = deviceHistory(new int[]{0, 0})) {
            assertEquals(0, greedy.sample(row));
            assertEquals(1, greedy.sample(row, strong, history));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void batchUsesOneHistoryPerRowAndNeverCountsPadding(Nd4jBackend backend) {
        final float[] raw = rawRow();
        final int rows = 3;
        // Per-row histories, left-padded with -1 to one length (TextGenerator.generateBatch's layout).
        final int[][] histories = {
                {-1, -1, 3, 3, 7},
                {0, 0, 0, 63, 12},
                {-1, -1, -1, -1, 10}};
        // INT64, as TextGenerator.generateBatch builds it.
        final long[][] longHistories = new long[rows][];
        for (int r = 0; r < rows; r++) {
            longHistories[r] = Arrays.stream(histories[r]).asLongStream().toArray();
        }
        float[][] logits = new float[rows][];
        for (int r = 0; r < rows; r++) {
            logits[r] = raw.clone();
            for (int v = 0; v < VOCAB; v++) logits[r][v] += 0.05f * r * (v % 5);
        }
        for (Case c : cases()) {
            float[][] penalized = new float[rows][];
            for (int r = 0; r < rows; r++) {
                penalized[r] = hostPenalized(logits[r], counts(histories[r]), c, DataType.FLOAT);
            }
            for (long samplerSeed : SAMPLER_SEEDS) {
                CompositeSampler sampler = (CompositeSampler) Sampler.fromConfig(c.config(samplerSeed));
                Random seedMirror = new Random(samplerSeed);
                try (INDArray batch = Nd4j.createFromArray(logits);
                     INDArray history = Nd4j.createFromArray(longHistories);
                     INDArray hostPenalizedBatch = Nd4j.createFromArray(penalized)) {
                    final long seed = SamplerUtils.nativeSeed(seedMirror);
                    int[] device = sampler.sampleBatch(batch, c.config(samplerSeed), history);

                    INDArray filtered = SamplerUtils.applyPreSampleFilters(hostPenalizedBatch,
                            c.withoutPenalties(samplerSeed), (INDArray) null, seed);
                    try {
                        int[] reference = SamplerUtils.sampleCandidates(filtered, sampler.getTemperature(),
                                sampler.getTopK(), sampler.getTopP(), seed, "batchReference", 0);
                        assertArrayEquals(reference, device, c + " samplerSeed=" + samplerSeed
                                + ": per-row device penalties vs per-row host-penalty reference");
                    } finally {
                        if (filtered != hostPenalizedBatch) filtered.close();
                    }
                }
            }
        }
        // A [B, L] history must match the B logits rows.
        CompositeSampler sampler = (CompositeSampler) Sampler.fromConfig(cases()[0].config(5L));
        try (INDArray batch = Nd4j.createFromArray(logits);
             INDArray mismatched = Nd4j.createFromArray(new int[][]{{1, 2}, {3, 4}})) {
            assertThrows(IllegalArgumentException.class,
                    () -> sampler.sampleBatch(batch, cases()[0].config(5L), mismatched));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void noCandidateTerminalSurvivesThePenalties(Nd4jBackend backend) {
        float[] masked = new float[VOCAB];
        Arrays.fill(masked, Float.NEGATIVE_INFINITY);
        for (Case c : cases()) {
            CompositeSampler sampler = (CompositeSampler) Sampler.fromConfig(c.config(3L));
            try (INDArray row = Nd4j.createFromArray(masked.clone());
                 INDArray history = deviceHistory(HISTORY)) {
                SampledTokenContract.NoValidCandidateException e = assertThrows(
                        SampledTokenContract.NoValidCandidateException.class,
                        () -> sampler.sample(row, c.config(3L), history),
                        c + ": a fully masked row stays terminal - a penalty never unmasks a column");
                assertEquals(VOCAB, e.getVocabSize());
                assertThrows(SampledTokenContract.NoValidCandidateException.class,
                        () -> new GreedySampler().sample(row, c.config(3L), history), c + ": greedy");
            }
        }
    }
}
