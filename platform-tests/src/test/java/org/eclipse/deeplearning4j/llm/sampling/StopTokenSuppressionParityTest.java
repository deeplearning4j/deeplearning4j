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
import org.eclipse.deeplearning4j.llm.generation.sampling.StopTokenSuppression;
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
import org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The min-new-tokens stop-token suppression on the device - stage 1 of the native sampler pipeline
 * ({@code tokenSamplePolicy}, {@code autoregressive_decode}), exposed to Java as the decode-policy
 * Int-args tail of the sampler ops and driven by {@code TextGenerator} through
 * {@link Sampler#sample(INDArray, SamplingConfig, INDArray, StopTokenSuppression)}.
 *
 * <p>Contract checked against a host reference that writes the dtype mask sentinel
 * ({@link TokenSampleReference#maskSentinel}: -inf FLOAT/DOUBLE, -65504 HALF, bits 0xFF7F
 * BFLOAT16) into every stop id in {@code [0, V)} BEFORE the penalties and filters:</p>
 * <ul>
 *   <li>the gate: {@code minNewTokens > 0 && generatedTokenOffset < minNewTokens} and at least one
 *       stop id; ids outside {@code [0, V)} are skipped;</li>
 *   <li>the suppression rides on whichever op launches first (sampling_penalties, typical_p_filter,
 *       xtc_filter or token_sample) and gives exactly the host-suppressed chain's values / tokens;</li>
 *   <li>a penalty never lifts a suppressed column (the history counts the stop ids here);</li>
 *   <li>greedy and sampled picks never return a suppressed id while another column is unmasked;
 *       when every other column is masked the no-candidate terminal is raised;</li>
 *   <li>the caller's logits are never modified; a malformed tail is rejected by the op.</li>
 * </ul>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class StopTokenSuppressionParityTest extends BaseNd4jTestWithBackends {

    private static final int VOCAB = 48;
    private static final int EOS = 2;
    private static final int STOP = 17;
    /** As TextGenerator passes them: EOS, a single-token stop, and ids outside [0, V) that are skipped. */
    private static final int[] STOPS = {EOS, STOP, -1, VOCAB, VOCAB + 9};
    /** The history counts both stop ids, so the penalties meet suppressed columns. */
    private static final int[] HISTORY = {EOS, 5, 5, STOP, 9, -1, 30};
    private static final long[] SAMPLER_SEEDS = {7L, 4242L, 123456789L};
    private static final int DRAWS_PER_SEED = 8;
    private static final DataType[] TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    /** Open gate: 1 token generated, 3 required. */
    private static StopTokenSuppression open() {
        return StopTokenSuppression.of(3, 1, STOPS);
    }

    /** Closed gate: the offset reached minNewTokens. */
    private static StopTokenSuppression closed() {
        return StopTokenSuppression.of(3, 3, STOPS);
    }

    /** A row whose two largest logits are the stop ids, so an unsuppressed pick favours them. */
    private static float[] rawRow(float shift) {
        float[] raw = new float[VOCAB];
        for (int i = 0; i < VOCAB; i++) {
            raw[i] = (float) (1.5 * Math.sin(i * 0.37 + shift) - 0.01 * i);
        }
        raw[EOS] = 6.0f;
        raw[STOP] = 5.5f;
        return raw;
    }

    private static int[] counts(int[] history) {
        int[] counts = new int[VOCAB];
        for (int id : history) {
            if (id >= 0 && id < VOCAB) counts[id]++;
        }
        return counts;
    }

    /** The host reference of the suppression stage: the dtype sentinel in every in-range stop id. */
    private static float[] hostSuppressed(float[] stored, DataType type) {
        float[] out = stored.clone();
        for (int id : STOPS) {
            if (id >= 0 && id < out.length) out[id] = TokenSampleReference.maskSentinel(type);
        }
        return out;
    }

    /** {@code values} stored in {@code type} and widened back to float. */
    private static float[] storedAs(float[] values, DataType type) {
        try (INDArray floats = Nd4j.createFromArray(values.clone());
             INDArray typed = floats.castTo(type)) {
            return typed.toFloatVector();
        }
    }

    private static SamplingConfig.SamplingConfigBuilder sampling() {
        return SamplingConfig.builder().doSample(true).temperature(0.9).topK(0).topP(0.95);
    }

    private static INDArray deviceHistory() {
        return Nd4j.createFromArray(HISTORY).reshape(1, HISTORY.length);
    }

    // ------------------------------------------------------------------ the descriptor

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gateAndTailMirrorTheNativeSelection(Nd4jBackend backend) {
        assertTrue(open().gateOpen());
        assertArrayEquals(new long[]{EOS, STOP}, open().policyTailIds(VOCAB), "in-range ids, configured order");
        assertEquals(1, open().policyTailOffset());
        assertTrue(open().suppresses(VOCAB));

        assertFalse(closed().gateOpen(), "offset == minNewTokens closes the gate");
        assertEquals(0, closed().policyTailIds(VOCAB).length);
        assertFalse(StopTokenSuppression.of(0, 0, STOPS).gateOpen(), "minNewTokens 0 disables");
        assertFalse(StopTokenSuppression.of(3, 0).gateOpen(), "no stop ids");
        assertFalse(StopTokenSuppression.none().gateOpen());
        assertFalse(StopTokenSuppression.of(3, 0, -1, VOCAB).suppresses(VOCAB), "only out-of-range ids");

        StopTokenSuppression negativeOffset = StopTokenSuppression.of(3, -4, STOPS);
        assertTrue(negativeOffset.gateOpen());
        assertEquals(0, negativeOffset.policyTailOffset(), "the tail word is max(0, offset)");

        int[] ids = {EOS};
        StopTokenSuppression copied = StopTokenSuppression.of(3, 0, ids);
        ids[0] = 40;
        assertArrayEquals(new int[]{EOS}, copied.getStopTokenIds(), "ids are copied in");
        copied.getStopTokenIds()[0] = 41;
        assertArrayEquals(new int[]{EOS}, copied.getStopTokenIds(), "ids are copied out");
    }

    // ------------------------------------------------------------------ pre-sample stages

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void suppressionRunsBeforeThePenaltiesOnEveryDtype(Nd4jBackend backend) {
        final float[] raw = rawRow(0.0f);
        final int[] counts = counts(HISTORY);
        final SamplingConfig penalties = sampling()
                .repetitionPenalty(0.7).frequencyPenalty(-0.4).presencePenalty(0.2).build();
        for (DataType type : TYPES) {
            try (INDArray floats = Nd4j.createFromArray(raw.clone());
                 INDArray row = floats.castTo(type);
                 INDArray history = deviceHistory()) {
                final float[] stored = row.toFloatVector();
                // Suppress, then penalize (a rewarding repetition penalty and a negative frequency
                // penalty would lift an unmasked stop id - the suppressed one must stay masked).
                INDArray device = SamplerUtils.applyPreSampleFilters(row, penalties, history, 1L, open());
                try {
                    assertNotSame(row, device);
                    if (type == DataType.DOUBLE) {
                        final double[] referenceDouble = row.toDoubleVector();
                        for (int id : STOPS) {
                            if (id >= 0 && id < referenceDouble.length) {
                                referenceDouble[id] = Double.NEGATIVE_INFINITY;
                            }
                        }
                        TokenSampleReference.applyPenalties(referenceDouble, counts, 0.7, -0.4, 0.2);
                        assertArrayEquals(referenceDouble, device.toDoubleVector(), 0.0,
                                type + ": suppression then penalties");
                    } else {
                        final float[] reference = hostSuppressed(stored, type);
                        TokenSampleReference.applyPenalties(reference, counts, 0.7, -0.4, 0.2, type);
                        final float[] expected = storedAs(reference, type);
                        assertArrayEquals(expected, device.toFloatVector(), 0.0f,
                                type + ": suppression then penalties");
                    }
                    assertTrue(TokenSampleReference.isMasked(device.toFloatVector()[EOS], type), type + ": EOS masked");
                    assertTrue(TokenSampleReference.isMasked(device.toFloatVector()[STOP], type), type + ": stop masked");
                    assertArrayEquals(stored, row.toFloatVector(), 0.0f, type + ": input row modified");
                } finally {
                    if (device != row) device.close();
                }

                // No filter stage: the suppression alone (one penalties-off launch), still a copy.
                INDArray suppressedOnly = SamplerUtils.applyPreSampleFilters(row, sampling().build(),
                        (INDArray) null, 1L, open());
                try {
                    assertNotSame(row, suppressedOnly);
                    assertArrayEquals(storedAs(hostSuppressed(stored, type), type), suppressedOnly.toFloatVector(),
                            0.0f, type + ": suppression alone");
                } finally {
                    if (suppressedOnly != row) suppressedOnly.close();
                }

                // Closed gate / only out-of-range ids: nothing runs, the input itself comes back.
                assertSame(row, SamplerUtils.applyPreSampleFilters(row, sampling().build(), (INDArray) null, 1L,
                        closed()), type + ": closed gate");
                assertSame(row, SamplerUtils.applyPreSampleFilters(row, sampling().build(), (INDArray) null, 1L,
                        StopTokenSuppression.of(3, 0, -1, VOCAB)), type + ": out-of-range ids only");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void suppressionOnTheFilterStagesEqualsTheHostSuppressedChain(Nd4jBackend backend) {
        final float[] raw = rawRow(0.4f);
        final SamplingConfig[] configs = {
                sampling().minP(0.05).build(),          // rides on sampling_penalties (min-p)
                sampling().typicalP(0.9).build(),       // rides on typical_p_filter
                sampling().xtcProbability(1.0).xtcThreshold(0.05).build()}; // rides on xtc_filter
        for (DataType type : TYPES) {
            for (SamplingConfig config : configs) {
                try (INDArray floats = Nd4j.createFromArray(raw.clone());
                     INDArray row = floats.castTo(type);
                     INDArray hostSuppressedRow = Nd4j.createFromArray(hostSuppressed(row.toFloatVector(), type));
                     INDArray suppressedTyped = hostSuppressedRow.castTo(type)) {
                    final float[] stored = row.toFloatVector();
                    final long seed = 99L;
                    INDArray device = SamplerUtils.applyPreSampleFilters(row, config, (INDArray) null, seed, open());
                    INDArray reference = SamplerUtils.applyPreSampleFilters(suppressedTyped, config, (INDArray) null,
                            seed, StopTokenSuppression.none());
                    try {
                        assertArrayEquals(reference.toFloatVector(), device.toFloatVector(), 0.0f,
                                type + " " + config + ": device suppression vs host-suppressed chain");
                        assertArrayEquals(stored, row.toFloatVector(), 0.0f, type + ": input row modified");
                    } finally {
                        if (device != row) device.close();
                        if (reference != suppressedTyped) reference.close();
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ picks

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void greedyNeverPicksASuppressedStop(Nd4jBackend backend) {
        final float[] raw = rawRow(0.0f);
        final GreedySampler greedy = new GreedySampler();
        final float[] suppressed = hostSuppressed(raw, DataType.FLOAT);
        try (INDArray row = Nd4j.createFromArray(raw.clone());
             INDArray history = deviceHistory()) {
            assertEquals(EOS, greedy.sample(row), "unsuppressed argmax is EOS");
            final int picked = greedy.sample(row, null, null, open());
            assertEquals(TokenSampleReference.greedy(suppressed), picked, "greedy over the host-suppressed row");
            assertTrue(picked != EOS && picked != STOP);
            assertEquals(EOS, greedy.sample(row, null, null, closed()), "closed gate");
            assertEquals(EOS, greedy.sample(row, null, null, StopTokenSuppression.of(0, 0, STOPS)), "minNewTokens 0");

            // With a penalty the suppression rides on sampling_penalties, before the penalties.
            SamplingConfig penalties = SamplingConfig.builder().doSample(false)
                    .repetitionPenalty(0.5).frequencyPenalty(-1.0).build();
            float[] reference = suppressed.clone();
            TokenSampleReference.applyPenalties(reference, counts(HISTORY), 0.5, -1.0, 0.0);
            assertEquals(TokenSampleReference.greedy(reference), greedy.sample(row, penalties, history, open()),
                    "greedy: suppression, penalties, argmax");
            assertArrayEquals(raw, row.toFloatVector(), 0.0f, "input row modified");
        }

        // Every row of a batch, one token_sample launch.
        float[][] batch = {rawRow(0.0f), rawRow(1.3f)};
        batch[1][STOP] = 9.0f;
        try (INDArray logits = Nd4j.createFromArray(batch)) {
            int[] picked = greedy.sampleBatch(logits, null, null, open());
            for (int r = 0; r < batch.length; r++) {
                assertEquals(TokenSampleReference.greedy(hostSuppressed(batch[r], DataType.FLOAT)), picked[r], "row " + r);
            }
            assertArrayEquals(new int[]{EOS, STOP}, greedy.sampleBatch(logits, null, null, closed()), "closed gate");
        }

        // Only stop ids unmasked: the suppression leaves no candidate - the native terminal.
        float[] onlyStops = new float[VOCAB];
        Arrays.fill(onlyStops, Float.NEGATIVE_INFINITY);
        onlyStops[EOS] = 1.0f;
        onlyStops[STOP] = 0.5f;
        try (INDArray row = Nd4j.createFromArray(onlyStops)) {
            assertEquals(EOS, greedy.sample(row, null, null, closed()));
            SampledTokenContract.NoValidCandidateException e = assertThrows(
                    SampledTokenContract.NoValidCandidateException.class,
                    () -> greedy.sample(row, null, null, open()));
            assertEquals(VOCAB, e.getVocabSize());
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void compositeSamplerMatchesTheHostSuppressedChain(Nd4jBackend backend) {
        final float[] raw = rawRow(0.2f);
        final float[] suppressed = hostSuppressed(raw, DataType.FLOAT);
        final SamplingConfig.SamplingConfigBuilder[] configs = {
                sampling(),                                                       // tail on token_sample
                sampling().repetitionPenalty(1.2).frequencyPenalty(0.3),          // tail on sampling_penalties
                sampling().minP(0.05),                                            // tail on sampling_penalties
                sampling().typicalP(0.9),                                         // tail on typical_p_filter
                sampling().xtcProbability(0.5).xtcThreshold(0.05)};               // tail on xtc_filter
        for (SamplingConfig.SamplingConfigBuilder builder : configs) {
            for (long samplerSeed : SAMPLER_SEEDS) {
                final SamplingConfig config = builder.seed(samplerSeed).build();
                final CompositeSampler sampler = (CompositeSampler) Sampler.fromConfig(config);
                final Random seedMirror = new Random(samplerSeed);
                try (INDArray row = Nd4j.createFromArray(raw.clone());
                     INDArray suppressedRow = Nd4j.createFromArray(suppressed.clone());
                     INDArray history = deviceHistory()) {
                    for (int draw = 0; draw < DRAWS_PER_SEED; draw++) {
                        final String where = config + " samplerSeed=" + samplerSeed + " draw=" + draw;
                        long seed = SamplerUtils.nativeSeed(seedMirror);
                        final int device = sampler.sample(row, config, history, open());
                        assertEquals(SamplerUtils.sampleToken(suppressedRow, config, HISTORY, seed), (long) device,
                                where + ": device suppression vs host-suppressed chain");
                        assertTrue(device != EOS && device != STOP, where + ": a suppressed stop was sampled");

                        seed = SamplerUtils.nativeSeed(seedMirror);
                        assertEquals(SamplerUtils.sampleToken(row, config, HISTORY, seed),
                                (long) sampler.sample(row, config, history, closed()), where + ": closed gate");
                    }
                    assertArrayEquals(raw, row.toFloatVector(), 0.0f, config + ": input row modified");
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void compositeBatchSuppressesEveryRow(Nd4jBackend backend) {
        float[][] batch = {rawRow(0.0f), rawRow(0.9f), rawRow(2.1f)};
        float[][] suppressed = new float[batch.length][];
        for (int r = 0; r < batch.length; r++) suppressed[r] = hostSuppressed(batch[r], DataType.FLOAT);
        for (long samplerSeed : SAMPLER_SEEDS) {
            final SamplingConfig config = sampling().seed(samplerSeed).build();
            final CompositeSampler sampler = (CompositeSampler) Sampler.fromConfig(config);
            final Random seedMirror = new Random(samplerSeed);
            try (INDArray logits = Nd4j.createFromArray(batch);
                 INDArray reference = Nd4j.createFromArray(suppressed)) {
                for (int draw = 0; draw < DRAWS_PER_SEED; draw++) {
                    final long seed = SamplerUtils.nativeSeed(seedMirror);
                    final int[] device = sampler.sampleBatch(logits, config, null, open());
                    assertArrayEquals(SamplerUtils.sampleCandidates(reference, sampler.getTemperature(),
                                    sampler.getTopK(), sampler.getTopP(), seed, "batchReference", draw), device,
                            "samplerSeed=" + samplerSeed + " draw=" + draw);
                    for (int token : device) {
                        assertTrue(token != EOS && token != STOP, "a suppressed stop was sampled");
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ the op tail

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void everyOpTailMasksTheSameColumns(Nd4jBackend backend) {
        final float[] raw = rawRow(0.0f);
        final float[] expected = hostSuppressed(raw, DataType.FLOAT);
        try (INDArray row = Nd4j.createFromArray(raw.clone());
             INDArray noHistory = Nd4j.createFromArray(new long[]{-1L})) {
            // sampling_penalties with every knob off, typical_p_filter at 1.0, xtc_filter at 0:
            // the tail's suppression is all that runs.
            INDArray[] penalties = Nd4j.exec(new SamplingPenalties(row, noHistory, 1.0, 0.0, 0.0, 0.0)
                    .withStopTokenSuppression(3, 1, EOS, STOP));
            INDArray[] typical = Nd4j.exec(new TypicalPFilter(row, 1.0)
                    .withStopTokenSuppression(3, 1, EOS, STOP));
            INDArray[] xtc = Nd4j.exec(new XtcFilter(row, 0.0, 0.1, 5L)
                    .withStopTokenSuppression(3, 1, EOS, STOP));
            INDArray[] pick = Nd4j.exec(new TokenSample(row).withStopTokenSuppression(3, 1, EOS, STOP));
            try {
                assertArrayEquals(expected, penalties[0].toFloatVector(), 0.0f, "sampling_penalties tail");
                assertArrayEquals(expected, typical[0].toFloatVector(), 0.0f, "typical_p_filter tail");
                assertArrayEquals(expected, xtc[0].toFloatVector(), 0.0f, "xtc_filter tail");
                assertEquals(TokenSampleReference.greedy(expected), pick[0].getLong(0), "token_sample tail");
                assertArrayEquals(raw, row.toFloatVector(), 0.0f, "token_sample wrote its input");
            } finally {
                penalties[0].close();
                typical[0].close();
                xtc[0].close();
                pick[0].close();
            }

            // Out-of-range ids in the tail are skipped; a closed gate masks nothing.
            INDArray[] skipped = Nd4j.exec(new TokenSample(row).withStopTokenSuppression(3, 1, -1L, VOCAB, EOS));
            INDArray[] closedGate = Nd4j.exec(new TokenSample(row).withStopTokenSuppression(3, 3, EOS, STOP));
            try {
                assertEquals(STOP, skipped[0].getLong(0), "EOS masked, STOP not listed");
                assertEquals(EOS, closedGate[0].getLong(0), "closed gate");
            } finally {
                skipped[0].close();
                closedGate[0].close();
            }

            // A malformed tail is rejected by the op: stopCount 4 with one id, a negative word.
            TokenSample countMismatch = new TokenSample(row);
            countMismatch.addIArgument(3L, 1L, 4L, (long) EOS);
            assertThrows(RuntimeException.class, () -> Nd4j.exec(countMismatch), "stopCount mismatch");
            TokenSample negative = new TokenSample(row);
            negative.addIArgument(-1L, 0L, 0L);
            assertThrows(RuntimeException.class, () -> Nd4j.exec(negative), "negative minNewTokens");
            TokenSample truncated = new TokenSample(row);
            truncated.addIArgument(3L, 1L);
            assertThrows(RuntimeException.class, () -> Nd4j.exec(truncated), "tail shorter than 3 words");
        }

        // The Java builder: positional, once, non-negative words.
        try (INDArray row = Nd4j.createFromArray(raw.clone())) {
            assertThrows(IllegalStateException.class,
                    () -> new TokenSample(row).withStopTokenSuppression(3, 1, EOS).withStopTokenSuppression(3, 1, EOS));
            assertThrows(IllegalArgumentException.class, () -> new TokenSample(row).withStopTokenSuppression(-1, 0, EOS));
            assertThrows(IllegalArgumentException.class, () -> new TokenSample(row).withStopTokenSuppression(3, -1, EOS));
            TokenSample withTail = new TokenSample(row, 0.8, 4, 0.9, 11L).withStopTokenSuppression(3, 1, EOS, STOP);
            assertArrayEquals(new long[]{4L, 11L, 3L, 1L, 2L, EOS, STOP}, withTail.iArgs(),
                    "[topK, seed, minNewTokens, offset, stopCount, ids...]");
        }
    }

    // ------------------------------------------------------------------ [B, S, V], many stop ids

    private static final int WIDE_VOCAB = 256;
    private static final int BATCH = 2;
    private static final int SEQ = 3;
    /** In-range stop ids: 100 of them, well above the 64 a fixed-size params block could carry. */
    private static final int IN_RANGE_STOPS = 100;

    /** 1, 3, ..., 199 (all in range) plus -1 and V + 3, which every backend skips. */
    private static long[] manyStopIds() {
        long[] ids = new long[IN_RANGE_STOPS + 2];
        for (int k = 0; k < IN_RANGE_STOPS; k++) ids[k] = 2L * k + 1;
        ids[IN_RANGE_STOPS] = -1L;
        ids[IN_RANGE_STOPS + 1] = WIDE_VOCAB + 3;
        return ids;
    }

    /**
     * [BATCH, SEQ, WIDE_VOCAB] logits whose LAST position ranks every stop id above every other
     * column, so an unsuppressed pick always lands on a stop id; earlier positions carry distinct
     * values so any write to them is visible.
     */
    private static INDArray rank3Logits(DataType type) {
        float[][][] raw = new float[BATCH][SEQ][WIDE_VOCAB];
        for (int b = 0; b < BATCH; b++) {
            for (int s = 0; s < SEQ; s++) {
                for (int v = 0; v < WIDE_VOCAB; v++) {
                    raw[b][s][v] = (float) (Math.sin(0.11 * v + 0.7 * b + 0.3 * s) - 0.001 * v);
                }
            }
            for (long id : manyStopIds()) {
                if (id >= 0 && id < WIDE_VOCAB) raw[b][SEQ - 1][(int) id] = 8.0f + 0.01f * b - 0.001f * id;
            }
        }
        INDArray floats = Nd4j.create(raw);
        if (type == DataType.FLOAT) {
            return floats;
        }
        try (INDArray ignored = floats) {
            return floats.castTo(type);
        }
    }

    /** Flat c-order index of {@code [b, s, v]}. */
    private static int at(int b, int s, int v) {
        return (b * SEQ + s) * WIDE_VOCAB + v;
    }

    /** The host reference: the dtype sentinel at every in-range stop id of the LAST position only. */
    private static float[] hostSuppressedLastPosition(float[] stored, DataType type) {
        float[] out = stored.clone();
        for (int b = 0; b < BATCH; b++) {
            for (long id : manyStopIds()) {
                if (id >= 0 && id < WIDE_VOCAB) out[at(b, SEQ - 1, (int) id)] = TokenSampleReference.maskSentinel(type);
            }
        }
        return out;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void rank3TailMasksOnlyTheLastPositionForMoreThan64Ids(Nd4jBackend backend) {
        final long[] ids = manyStopIds();
        for (DataType type : TYPES) {
            try (INDArray logits = rank3Logits(type);
                 INDArray noHistory = Nd4j.createFromArray(new long[]{-1L})) {
                final float[] stored = logits.ravel().toFloatVector();
                final float[] expected = hostSuppressedLastPosition(stored, type);

                INDArray[] penalties = Nd4j.exec(new SamplingPenalties(logits, noHistory, 1.0, 0.0, 0.0, 0.0)
                        .withStopTokenSuppression(3, 1, ids));
                INDArray[] typical = Nd4j.exec(new TypicalPFilter(logits, 1.0).withStopTokenSuppression(3, 1, ids));
                INDArray[] xtc = Nd4j.exec(new XtcFilter(logits, 0.0, 0.1, 5L).withStopTokenSuppression(3, 1, ids));
                INDArray[] pick = Nd4j.exec(new TokenSample(logits).withStopTokenSuppression(3, 1, ids));
                try {
                    assertArrayEquals(expected, penalties[0].ravel().toFloatVector(), 0.0f,
                            type + ": sampling_penalties tail, rank 3");
                    assertArrayEquals(expected, typical[0].ravel().toFloatVector(), 0.0f,
                            type + ": typical_p_filter tail, rank 3");
                    assertArrayEquals(expected, xtc[0].ravel().toFloatVector(), 0.0f,
                            type + ": xtc_filter tail, rank 3");
                    for (int b = 0; b < BATCH; b++) {
                        float[] lastRow = Arrays.copyOfRange(expected, at(b, SEQ - 1, 0), at(b, SEQ - 1, 0) + WIDE_VOCAB);
                        long token = pick[0].getLong(b);
                        assertEquals(TokenSampleReference.greedy(lastRow, type), token, type + ": token_sample tail, row " + b);
                        assertTrue(token % 2 == 0 || token >= 2L * IN_RANGE_STOPS,
                                type + ": a suppressed stop id was picked in row " + b);
                    }
                    assertArrayEquals(stored, logits.ravel().toFloatVector(), 0.0f, type + ": input modified");
                } finally {
                    penalties[0].close();
                    typical[0].close();
                    xtc[0].close();
                    pick[0].close();
                }

                // Closed gate: nothing masked, a stop id wins.
                INDArray[] closedGate = Nd4j.exec(new TokenSample(logits).withStopTokenSuppression(3, 3, ids));
                try {
                    for (int b = 0; b < BATCH; b++) {
                        float[] lastRow = Arrays.copyOfRange(stored, at(b, SEQ - 1, 0), at(b, SEQ - 1, 0) + WIDE_VOCAB);
                        long token = closedGate[0].getLong(b);
                        assertEquals(TokenSampleReference.greedy(lastRow, type), token, type + ": closed gate, row " + b);
                        assertTrue(token % 2 == 1 && token < 2L * IN_RANGE_STOPS, type + ": closed gate picks a stop id");
                    }
                } finally {
                    closedGate[0].close();
                }
            }
        }
    }

    /**
     * The in-place filter path with S > 1: every filter on {@code [B, S, V]} writes exactly what
     * it writes on the {@code [B, V]} last-position slice, and positions {@code 0..S-2} come back
     * untouched - with the many-id suppression tail riding along.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void rank3FiltersEqualTheLastPositionRank2Filters(Nd4jBackend backend) {
        final long[] ids = manyStopIds();
        final long[] history = {1L, 5L, 5L, 3L, 9L, -1L, 30L, 220L};
        for (DataType type : TYPES) {
            for (int stage = 0; stage < 3; stage++) {
                try (INDArray logits = rank3Logits(type);
                     INDArray lastPosition = logits.get(NDArrayIndex.all(), NDArrayIndex.point(SEQ - 1),
                             NDArrayIndex.all()).dup();
                     INDArray ids3 = Nd4j.createFromArray(history.clone());
                     INDArray ids2 = Nd4j.createFromArray(history.clone())) {
                    final float[] stored = logits.ravel().toFloatVector();
                    final INDArray[] full;
                    final INDArray[] slice;
                    final String name;
                    if (stage == 0) {
                        name = "sampling_penalties + min-p";
                        full = Nd4j.exec(new SamplingPenalties(logits, ids3, 0.7, -0.4, 0.2, 0.05)
                                .withStopTokenSuppression(3, 1, ids));
                        slice = Nd4j.exec(new SamplingPenalties(lastPosition, ids2, 0.7, -0.4, 0.2, 0.05)
                                .withStopTokenSuppression(3, 1, ids));
                    } else if (stage == 1) {
                        name = "typical_p_filter";
                        full = Nd4j.exec(new TypicalPFilter(logits, 0.9).withStopTokenSuppression(3, 1, ids));
                        slice = Nd4j.exec(new TypicalPFilter(lastPosition, 0.9).withStopTokenSuppression(3, 1, ids));
                    } else {
                        name = "xtc_filter";
                        full = Nd4j.exec(new XtcFilter(logits, 1.0, 0.05, 5L).withStopTokenSuppression(3, 1, ids));
                        slice = Nd4j.exec(new XtcFilter(lastPosition, 1.0, 0.05, 5L).withStopTokenSuppression(3, 1, ids));
                    }
                    try {
                        final float[] got = full[0].ravel().toFloatVector();
                        final float[] last = slice[0].ravel().toFloatVector();
                        for (int b = 0; b < BATCH; b++) {
                            for (int s = 0; s < SEQ - 1; s++) {
                                float[] want = Arrays.copyOfRange(stored, at(b, s, 0), at(b, s, 0) + WIDE_VOCAB);
                                float[] have = Arrays.copyOfRange(got, at(b, s, 0), at(b, s, 0) + WIDE_VOCAB);
                                assertArrayEquals(want, have, 0.0f,
                                        type + " " + name + ": position " + s + " of row " + b + " was written");
                            }
                            float[] want = Arrays.copyOfRange(last, b * WIDE_VOCAB, (b + 1) * WIDE_VOCAB);
                            float[] have = Arrays.copyOfRange(got, at(b, SEQ - 1, 0), at(b, SEQ - 1, 0) + WIDE_VOCAB);
                            assertArrayEquals(want, have, 0.0f,
                                    type + " " + name + ": last position of row " + b + " vs the rank-2 slice");
                            for (long id : ids) {
                                if (id >= 0 && id < WIDE_VOCAB) {
                                    assertTrue(TokenSampleReference.isMasked(have[(int) id], type),
                                            type + " " + name + ": stop " + id + " unmasked in row " + b);
                                }
                            }
                        }
                        assertArrayEquals(stored, logits.ravel().toFloatVector(), 0.0f,
                                type + " " + name + ": input modified");
                    } finally {
                        full[0].close();
                        slice[0].close();
                    }
                }
            }
        }
    }
}
