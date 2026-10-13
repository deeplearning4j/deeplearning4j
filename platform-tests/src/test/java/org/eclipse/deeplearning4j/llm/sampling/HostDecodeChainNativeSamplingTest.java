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

import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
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
import org.nd4j.linalg.api.ops.impl.transforms.custom.SamplingPenalties;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The host decode chain ({@code GenerationPipeline.sampleToken}'s stochastic branch, i.e.
 * {@link SamplerUtils#applyPreSampleFilters} + {@link SamplerUtils#sampleFilteredToken}) runs the
 * native sampling ops under the shared {@code token_sample_semantics.h} contract instead of
 * host-side elementwise steps.
 *
 * <p>Regression: the former host chain divided the row by the temperature, so a FLOAT row whose
 * logits are all {@code -Float.MAX_VALUE} became all -inf at temperature &lt; 1 and failed with a
 * spurious "no valid candidate". The native op takes the mask decision on the raw logit and
 * saturates the scaled value, so every such column stays a candidate.</p>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class HostDecodeChainNativeSamplingTest extends BaseNd4jTestWithBackends {

    private static final long[] SEEDS = {1L, 7L, 42L, 12345L, 987654321L, 0x5DEECE66DL};
    private static final float CDF_EPSILON = 1e-5f;

    private static SamplingConfig sampleConfig(double temperature, int topK, double topP) {
        return SamplingConfig.builder()
                .doSample(true)
                .temperature(temperature)
                .topK(topK)
                .topP(topP)
                .build();
    }

    private static double[] widen(float[] values) {
        double[] out = new double[values.length];
        for (int i = 0; i < values.length; i++) out[i] = values[i];
        return out;
    }

    private static float[] filledRow(int vocab, float value) {
        float[] row = new float[vocab];
        Arrays.fill(row, value);
        return row;
    }

    /** One token through the host decode chain exactly as GenerationPipeline runs it. */
    private static long hostChain(INDArray row, SamplingConfig sampling, int[] history, long seed) {
        INDArray filtered = SamplerUtils.applyPreSampleFilters(row, sampling, history, seed);
        try {
            return SamplerUtils.sampleFilteredToken(filtered, sampling, seed);
        } finally {
            if (filtered != row) filtered.close();
        }
    }

    private static long directTokenSample(INDArray row, double temperature, int topK, double topP, long seed) {
        INDArray[] out = Nd4j.exec(new TokenSample(row, temperature, topK, topP, seed));
        long token = out[0].getLong(0);
        out[0].close();
        return token;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAllOverflowFloatRowAtLowTemperatureYieldsCandidate(Nd4jBackend backend) {
        // V = 8 (a power of two): every column weighs exactly 1, so the CDF boundaries u*8 are
        // exact in float and the native pick, the Java reference and the contract mirror agree
        // bit for bit - no near-boundary skips are needed.
        final int vocab = 8;
        final float[] raw = filledRow(vocab, -Float.MAX_VALUE);

        try (INDArray row = Nd4j.createFromArray(raw.clone())) {
            // The trap the old host chain fell into: a plain divide overflows to -inf (= masked).
            try (INDArray divided = row.div(0.5)) {
                assertEquals(Double.NEGATIVE_INFINITY, divided.maxNumber().doubleValue(), 0.0,
                        "precondition: -FLT_MAX / 0.5 overflows to -inf in FLOAT");
            }

            for (double temperature : new double[]{0.5, 0.25}) {
                SamplingConfig sampling = sampleConfig(temperature, 0, 1.0);
                for (long seed : SEEDS) {
                    long token = hostChain(row, sampling, null, seed);
                    int candidate = SampledTokenContract.requireCandidate(
                            token, vocab, "HostDecodeChainNativeSamplingTest", 0);
                    int reference = TokenSampleReference.sample(raw, temperature, 0, 0.0, seed, 0);
                    int contract = SampledTokenContract.tokenSamplePick(widen(raw), DataType.FLOAT,
                            temperature, 0, 0.0, TokenSampleReference.uniform(seed, 0, TokenSampleReference.DRAW_TARGET));
                    assertEquals(reference, candidate,
                            "host chain vs TokenSampleReference, T=" + temperature + " seed=" + seed);
                    assertEquals(contract, candidate,
                            "host chain vs SampledTokenContract, T=" + temperature + " seed=" + seed);
                }
            }

            // Same row with a repetition penalty > 1 on seen tokens: the saturating penalty keeps
            // -FLT_MAX finite and unmasked (never stored as -inf), so the row is unchanged.
            SamplingConfig penalized = SamplingConfig.builder()
                    .doSample(true).temperature(0.25).repetitionPenalty(1.3).build();
            int[] history = {1, 3, 3};
            int[] counts = new int[vocab];
            for (int id : history) counts[id]++;
            for (long seed : SEEDS) {
                long token = hostChain(row, penalized, history, seed);
                int candidate = SampledTokenContract.requireCandidate(
                        token, vocab, "HostDecodeChainNativeSamplingTest", 0);
                int reference = TokenSampleReference.filtered(raw, counts, 1.3, 0.0, 0.0, 0.0, 0.0, 0.1,
                        0.25, 0, 0.0, seed, 0);
                assertEquals(reference, candidate, "penalized all -FLT_MAX row, seed=" + seed);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSingleOverflowColumnAmongMaskedIsSelected(Nd4jBackend backend) {
        // One -FLT_MAX column, every other column masked (-inf): it is the ONLY candidate at any
        // temperature. The old host divide turned it into -inf and reported "no valid candidate".
        final int vocab = 16;
        final int survivor = 11;
        float[] raw = filledRow(vocab, Float.NEGATIVE_INFINITY);
        raw[survivor] = -Float.MAX_VALUE;
        try (INDArray row = Nd4j.createFromArray(raw)) {
            for (double temperature : new double[]{0.9, 0.5, 1e-3}) {
                SamplingConfig sampling = sampleConfig(temperature, 4, 0.9);
                for (long seed : SEEDS) {
                    assertEquals(survivor, hostChain(row, sampling, null, seed),
                            "T=" + temperature + " seed=" + seed);
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testHalfLowestUnmaskedRowAtLowTemperatureYieldsCandidate(Nd4jBackend backend) {
        // HALF -65472 (0xFBFE) is the lowest UNMASKED half; dividing by T < 1 in HALF overflows past
        // the -65504 sentinel. The native sampler scales in float and keeps every column.
        final int vocab = 8;
        final float[] raw = filledRow(vocab, -65472.0f);
        try (INDArray floats = Nd4j.createFromArray(raw.clone());
             INDArray row = floats.castTo(DataType.HALF)) {
            for (long seed : SEEDS) {
                long token = hostChain(row, sampleConfig(0.25, 0, 1.0), null, seed);
                int candidate = SampledTokenContract.requireCandidate(
                        token, vocab, "HostDecodeChainNativeSamplingTest", 0);
                int reference = TokenSampleReference.sample(raw, 0.25, 0, 0.0,
                        TokenSampleReference.resolveSeed(seed), 0L, DataType.HALF);
                assertEquals(reference, candidate, "HALF -65472 row, seed=" + seed);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testFullyMaskedRowYieldsNoCandidate(Nd4jBackend backend) {
        final int vocab = 8;
        try (INDArray floatRow = Nd4j.createFromArray(filledRow(vocab, Float.NEGATIVE_INFINITY));
             INDArray sentinelFloats = Nd4j.createFromArray(filledRow(vocab, -65504.0f));
             INDArray halfRow = sentinelFloats.castTo(DataType.HALF)) {
            for (INDArray row : new INDArray[]{floatRow, halfRow}) {
                long token = hostChain(row, sampleConfig(0.5, 0, 1.0), null, 42L);
                assertEquals(vocab, token, "fully masked " + row.dataType() + " row must yield V");
                assertThrows(SampledTokenContract.NoValidCandidateException.class,
                        () -> SampledTokenContract.requireCandidate(token, vocab, "HostDecodeChainNativeSamplingTest", 0));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNormalRowParityWithNativeOpAndReference(Nd4jBackend backend) {
        final int vocab = 64;
        final double temperature = 0.7;
        final int topK = 20;
        final double topP = 0.9;
        float[] raw = new float[vocab];
        for (int i = 0; i < vocab; i++) {
            raw[i] = (float) (4.0 * Math.sin(i * 0.37) + 0.05 * i);
        }
        SamplingConfig sampling = sampleConfig(temperature, topK, topP);
        try (INDArray row = Nd4j.createFromArray(raw)) {
            int compared = 0;
            for (long seed : SEEDS) {
                long chain = hostChain(row, sampling, null, seed);
                assertEquals(directTokenSample(row, temperature, topK, topP, seed), chain,
                        "host chain vs direct token_sample, seed=" + seed);
                if (!TokenSampleReference.nearCdfBoundary(raw, temperature, topK, topP, seed, 0, CDF_EPSILON)) {
                    assertEquals(TokenSampleReference.sample(raw, temperature, topK, topP, seed, 0), chain,
                            "host chain vs TokenSampleReference, seed=" + seed);
                    compared++;
                }
            }
            assertTrue(compared > 0, "every seed landed on a CDF boundary; pick other seeds");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPenaltiesAndMinPParityWithNativeOps(Nd4jBackend backend) {
        final int vocab = 64;
        final double temperature = 0.8;
        final int topK = 0;
        final double topP = 0.95;
        final double rep = 1.2, freq = 0.3, pres = 0.2, minP = 0.05;
        float[] raw = new float[vocab];
        for (int i = 0; i < vocab; i++) {
            raw[i] = (float) (3.0 * Math.cos(i * 0.21) - 0.02 * i);
        }
        int[] history = {3, 3, 7, 10, 0, 63};
        int[] counts = new int[vocab];
        for (int id : history) counts[id]++;

        SamplingConfig sampling = SamplingConfig.builder()
                .doSample(true).temperature(temperature).topK(topK).topP(topP)
                .repetitionPenalty(rep).frequencyPenalty(freq).presencePenalty(pres).minP(minP)
                .build();

        try (INDArray row = Nd4j.createFromArray(raw);
             INDArray ids = Nd4j.createFromArray(Arrays.stream(history).asLongStream().toArray())) {
            float[] expectedFiltered = raw.clone();
            TokenSampleReference.applyPenalties(expectedFiltered, counts, rep, freq, pres);
            TokenSampleReference.applyMinP(expectedFiltered, minP);

            int compared = 0;
            for (long seed : SEEDS) {
                long chain = hostChain(row, sampling, history, seed);

                INDArray[] penalized = Nd4j.exec(new SamplingPenalties(row, ids, rep, freq, pres, minP));
                long explicit = directTokenSample(penalized[0], temperature, topK, topP, seed);
                penalized[0].close();
                assertEquals(explicit, chain, "host chain vs sampling_penalties -> token_sample, seed=" + seed);

                if (!TokenSampleReference.nearCdfBoundary(expectedFiltered, temperature, topK, topP, seed, 0,
                        CDF_EPSILON)) {
                    assertEquals(TokenSampleReference.filtered(raw, counts, rep, freq, pres, minP, 0.0, 0.1,
                                    temperature, topK, topP, seed, 0), chain,
                            "host chain vs TokenSampleReference.filtered, seed=" + seed);
                    compared++;
                }
            }
            assertTrue(compared > 0, "every seed landed on a CDF boundary; pick other seeds");
        }
        // The op chain never mutates the caller's row.
        float[] after;
        try (INDArray row = Nd4j.createFromArray(raw.clone())) {
            hostChain(row, sampling, history, 42L);
            after = row.toFloatVector();
        }
        assertTrue(Arrays.equals(raw, after), "host chain must not modify the input row");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTypicalPAndXtcParityWithNativeOps(Nd4jBackend backend) {
        final int vocab = 32;
        final double temperature = 0.6;
        final double typicalP = 0.9;
        final double xtcProbability = 0.75, xtcThreshold = 0.05;
        float[] raw = new float[vocab];
        for (int i = 0; i < vocab; i++) {
            raw[i] = (float) (2.5 * Math.sin(i * 0.53 + 0.3));
        }
        SamplingConfig sampling = SamplingConfig.builder()
                .doSample(true).temperature(temperature)
                .typicalP(typicalP).xtcProbability(xtcProbability).xtcThreshold(xtcThreshold)
                .build();
        try (INDArray row = Nd4j.createFromArray(raw)) {
            // A reshape view sharing row's buffer: never closed on its own.
            INDArray row2d = row.reshape(1, vocab);
            for (long seed : SEEDS) {
                long chain = hostChain(row, sampling, null, seed);

                // The explicit native chain with ONE seed shared by the XTC gate and the pick, as
                // the native tokenSampleWithPenalties / Vulkan sampleChain run it.
                INDArray typical = Nd4j.nn().typicalPFilter(row2d, typicalP);
                INDArray xtc = Nd4j.nn().xtcFilter(typical, xtcProbability, xtcThreshold, seed);
                long explicit = directTokenSample(xtc.reshape(vocab), temperature, 0, 0.0, seed);
                typical.close();
                xtc.close();
                assertEquals(explicit, chain, "host chain vs typical_p -> xtc -> token_sample, seed=" + seed);
                assertTrue(chain >= 0 && chain < vocab, "token out of range: " + chain);
            }
        }
    }
}
