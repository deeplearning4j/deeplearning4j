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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SamplingPenalties;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The token programs on the MLX lane: {@code token_sample} (greedy and sampled) and the three token filters
 * ({@code sampling_penalties} with min-p, {@code typical_p_filter}, {@code xtc_filter}).
 *
 * <p>MLX is a whole-space lane, so it cannot stream one invocation per row. {@code TokenTensorPrograms.h} composes the
 * same program as whole {@code [rows, vocab]} tensors over the lane's primitives: a serial prefix scan for every sum
 * native folds in column order, ordered sorts for every order statistic (the row maximum, the k-th largest, the
 * descending cumulative mass), the Philox draw the native helper uses (its stream, not a lookalike) and an
 * inverse-CDF pick of the first column that reaches the target. Token ids are integers and every filter output is
 * compared to native's own eager result, bit for bit unless the catalog declares a transcendental share for the row on
 * this engine.
 *
 * <p>What runs where:
 * <ul>
 *   <li>Any host whose MLX lane is available, including nd4j-native on Linux with MLX's CPU backend: every case
 *       below, with the segment pinned to the lane and compiled with no native supplier inside.</li>
 *   <li>Any build whose artifact registers the StableHLO engine's tables: the census cells for the same rows. The
 *       StableHLO execution path needs a PJRT device and is covered with the TPU backend's own tests.</li>
 * </ul>
 *
 * <p>A context-seeded sampler (seed 0) draws from the process generator, so the generator is put back to its entry
 * state before every execution of both runs and each run draws what a fresh {@code setSeed} would.
 */
@Tag("dsp")
@Isolated("Changes the process-wide DSP and vendor-helper switches and reads the context generator")
class MlxTokenProgramLaneParityTest {

    private static final String MLX = WholeSpaceLaneRun.MLX;
    private static final DataType[] DTYPES = {DataType.FLOAT, DataType.DOUBLE};
    private static final List<String> TOKEN_ROWS =
            Arrays.asList("token_sample", "sampling_penalties", "typical_p_filter", "xtc_filter");
    /** The stop ids the decode policy suppresses while fewer than {@link #MIN_NEW_TOKENS} tokens are generated. */
    private static final long[] STOP_IDS = {1L, 3L};
    private static final int MIN_NEW_TOKENS = 3;
    private static final long CONTEXT_SEED = 4242L;

    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    // ── 1. what the lanes' tables declare ───────────────────────────────────────────────────────

    static Stream<Arguments> censusCells() {
        List<Arguments> cells = new ArrayList<>();
        for (String row : TOKEN_ROWS)
            for (DataType dtype : DTYPES) cells.add(Arguments.of(row, dtype));
        return cells.stream();
    }

    /**
     * The token rows are IMPLEMENTED by the MLX lane: the coverage verdict is the lane's own typed admission of the
     * whole-tensor program, never a decline of the whole-space presentation and never a native supply.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("censusCells")
    void mlxAdmitsTheTokenRowsCentrally(String row, DataType dtype) {
        WholeSpaceLaneRun.assertMlxAdmitsCentrally(row, dtype);
    }

    /**
     * The same rows on the StableHLO lowering. A DOUBLE cell is asserted when the lowering holds DOUBLE storage at
     * all (a plain elementwise add is admitted at DOUBLE): a type the lowering converts is converted for the token
     * rows too, never declined.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("censusCells")
    void stableHloAdmitsTheTokenRowsCentrally(String row, DataType dtype) {
        WholeSpaceLaneRun.assertStableHloAdmitsCentrally(row, dtype);
    }

    // ── data ────────────────────────────────────────────────────────────────────────────────────

    private enum MaskKind { NONE, SHARED, PER_ROW, ALL_MASKED }

    /** {@code rows * vocab} logits (row-major) of the named pattern. */
    private static double[] logitValues(String pattern, long rows, long vocab, long seed) {
        Random random = new Random(seed);
        final double[] tieLevels = {-1.0, 0.0, 0.5, 2.0};
        double[] values = new double[Math.toIntExact(rows * vocab)];
        for (int i = 0; i < values.length; i++) {
            switch (pattern) {
                case "ties":
                    values[i] = tieLevels[random.nextInt(tieLevels.length)];
                    break;
                case "flat":
                    values[i] = 0.25;
                    break;
                default:
                    values[i] = (random.nextDouble() - 0.5) * 6.0;
                    break;
            }
        }
        for (int r = 0; r < rows; r++) {
            int base = (int) (r * vocab);
            switch (pattern) {
                case "nan":
                    values[base + (int) (vocab / 2)] = Double.NaN;
                    if (r % 2 == 0) values[base] = Double.NaN;
                    break;
                case "peaked":
                    values[base + (int) (3 % vocab)] = 15.0;
                    break;
                case "infinities":
                    if (r % 3 == 0) {
                        values[base] = Double.POSITIVE_INFINITY;
                    } else if (r % 3 == 1) {
                        values[base + (int) (vocab - 1)] = Double.NEGATIVE_INFINITY;
                    } else if (vocab > 2) {
                        values[base + 1] = Double.POSITIVE_INFINITY;
                        values[base + 2] = Double.POSITIVE_INFINITY;
                    }
                    break;
                default:
                    break;
            }
        }
        return values;
    }

    /** The token ids row {@code row} allows: every id but each third one, shifted by the row. */
    private static int[] allowedIds(long vocab, int row) {
        List<Integer> ids = new ArrayList<>();
        for (int v = 0; v < vocab; v++) {
            if ((v + row) % 3 != 0) ids.add(v);
        }
        int[] allowed = new int[ids.size()];
        for (int i = 0; i < allowed.length; i++) allowed[i] = ids.get(i);
        return allowed;
    }

    private static long[] maskShape(MaskKind kind, long rows, long vocab) {
        int words = TokenSample.tokenMaskWords(vocab);
        return kind == MaskKind.SHARED ? new long[]{words} : new long[]{rows, words};
    }

    private static INDArray tokenMask(MaskKind kind, long rows, long vocab) {
        int words = TokenSample.tokenMaskWords(vocab);
        if (kind == MaskKind.SHARED) {
            return Nd4j.createFromArray(TokenSample.packTokenMask(vocab, allowedIds(vocab, 0)));
        }
        int[] packed = new int[Math.toIntExact(rows * words)];
        if (kind == MaskKind.PER_ROW) {
            for (int r = 0; r < rows; r++) {
                int[] rowWords = TokenSample.packTokenMask(vocab, allowedIds(vocab, r));
                System.arraycopy(rowWords, 0, packed, r * words, words);
            }
        }
        return Nd4j.createFromArray(packed).reshape(rows, words);
    }

    // ── 2. token_sample ─────────────────────────────────────────────────────────────────────────

    /** One token_sample call: {@code rows == 0} is rank-1 logits {@code [vocab]}; {@code seed == 0} draws from the
     *  context generator, a positive seed fixes the draw. */
    private static final class SampleCase {
        final String name;
        final long rows;
        final long vocab;
        final String pattern;
        final double temperature;
        final int topK;
        final double topP;
        final long seed;
        final MaskKind mask;
        final boolean suppressStops;
        final int generated;

        SampleCase(String name, long rows, long vocab, String pattern, double temperature, int topK, double topP,
                   long seed, MaskKind mask, boolean suppressStops, int generated) {
            this.name = name;
            this.rows = rows;
            this.vocab = vocab;
            this.pattern = pattern;
            this.temperature = temperature;
            this.topK = topK;
            this.topP = topP;
            this.seed = seed;
            this.mask = mask;
            this.suppressStops = suppressStops;
            this.generated = generated;
        }

        long[] shape() {
            return rows == 0 ? new long[]{vocab} : new long[]{rows, vocab};
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static SampleCase greedy(String name, long rows, long vocab, String pattern, MaskKind mask,
                                     boolean suppressStops, int generated) {
        return new SampleCase("greedy/" + name, rows, vocab, pattern, 0.0, 0, 0.0, 0L, mask, suppressStops, generated);
    }

    private static SampleCase sampled(String name, long rows, long vocab, String pattern, double temperature,
                                      int topK, double topP, long seed, MaskKind mask, boolean suppressStops) {
        return new SampleCase("sample/" + name, rows, vocab, pattern, temperature, topK, topP, seed, mask,
                suppressStops, 1);
    }

    private static List<SampleCase> greedyCases() {
        return Arrays.asList(
                greedy("distinct/rows4/v33", 4, 33, "distinct", MaskKind.NONE, false, 0),
                greedy("ties/rows4/v33", 4, 33, "ties", MaskKind.NONE, false, 0),
                greedy("flat/rows3/v9", 3, 9, "flat", MaskKind.NONE, false, 0),
                greedy("nan/rows3/v33", 3, 33, "nan", MaskKind.NONE, false, 0),
                greedy("infinities/rows3/v17", 3, 17, "infinities", MaskKind.NONE, false, 0),
                greedy("rankOne/v50", 0, 50, "distinct", MaskKind.NONE, false, 0),
                greedy("singleColumn/rows2/v1", 2, 1, "distinct", MaskKind.NONE, false, 0),
                greedy("wideVocab/rows2/v1000", 2, 1000, "distinct", MaskKind.NONE, false, 0),
                greedy("sharedMask/rows4/v70", 4, 70, "distinct", MaskKind.SHARED, false, 0),
                greedy("perRowMask/rows4/v70", 4, 70, "ties", MaskKind.PER_ROW, false, 0),
                greedy("allMasked/rows2/v40", 2, 40, "distinct", MaskKind.ALL_MASKED, false, 0),
                greedy("stopSuppressed/rows3/v33", 3, 33, "peaked", MaskKind.NONE, true, 1),
                greedy("stopGateClosed/rows3/v33", 3, 33, "peaked", MaskKind.NONE, true, 3),
                greedy("maskAndStop/rows3/v66", 3, 66, "peaked", MaskKind.PER_ROW, true, 1));
    }

    private static List<SampleCase> sampledCases() {
        return Arrays.asList(
                sampled("temperature/rows4/v33", 4, 33, "distinct", 1.0, 0, 0.0, 42L, MaskKind.NONE, false),
                sampled("topK/rows4/v33", 4, 33, "distinct", 0.7, 5, 0.0, 20260101L, MaskKind.NONE, false),
                sampled("topP/rows4/v64", 4, 64, "distinct", 1.0, 0, 0.9, 7L, MaskKind.NONE, false),
                sampled("topKTopP/rows4/v130", 4, 130, "distinct", 0.8, 4, 0.85, 123456789L, MaskKind.NONE, false),
                sampled("topKTies/rows3/v20", 3, 20, "ties", 1.0, 3, 0.0, 11L, MaskKind.NONE, false),
                sampled("topPTies/rows3/v20", 3, 20, "ties", 1.0, 0, 0.6, 12L, MaskKind.NONE, false),
                sampled("nan/rows3/v33", 3, 33, "nan", 0.9, 8, 0.95, 5L, MaskKind.NONE, false),
                sampled("peaked/rows3/v33", 3, 33, "peaked", 1.0, 0, 0.5, 9L, MaskKind.NONE, false),
                sampled("flat/rows3/v8", 3, 8, "flat", 1.0, 0, 0.0, 13L, MaskKind.NONE, false),
                sampled("rankOne/v64", 0, 64, "distinct", 1.0, 5, 0.9, 77L, MaskKind.NONE, false),
                sampled("topKAtVocab/rows2/v8", 2, 8, "distinct", 1.0, 8, 0.0, 3L, MaskKind.NONE, false),
                sampled("topPOne/rows2/v16", 2, 16, "distinct", 1.0, 0, 1.0, 21L, MaskKind.NONE, false),
                sampled("singleColumn/rows2/v1", 2, 1, "distinct", 1.0, 0, 0.0, 8L, MaskKind.NONE, false),
                sampled("wideSeed/rows4/v33", 4, 33, "distinct", 1.0, 6, 0.9, 4294967296L + 11L, MaskKind.NONE, false),
                sampled("sharedMask/rows4/v70", 4, 70, "distinct", 1.0, 6, 0.9, 31L, MaskKind.SHARED, false),
                sampled("perRowMask/rows4/v70", 4, 70, "distinct", 1.0, 6, 0.9, 32L, MaskKind.PER_ROW, false),
                sampled("allMasked/rows2/v40", 2, 40, "distinct", 1.0, 6, 0.9, 33L, MaskKind.ALL_MASKED, false),
                sampled("stop/rows3/v33", 3, 33, "peaked", 0.9, 0, 0.9, 17L, MaskKind.NONE, true),
                sampled("contextRoot/rows4/v33", 4, 33, "distinct", 1.0, 5, 0.9, 0L, MaskKind.NONE, false),
                sampled("contextRoot/topKOne/rows3/v20", 3, 20, "distinct", 0.5, 1, 0.0, 0L, MaskKind.NONE, false),
                sampled("contextRoot/perRowMask/rows4/v70", 4, 70, "ties", 1.0, 6, 0.9, 0L, MaskKind.PER_ROW, true));
    }

    private static Stream<Arguments> crossed(List<SampleCase> cases) {
        List<Arguments> all = new ArrayList<>();
        for (DataType dtype : DTYPES)
            for (SampleCase c : cases) all.add(Arguments.of(dtype, c));
        return all.stream();
    }

    static Stream<Arguments> greedyArguments() {
        return crossed(greedyCases());
    }

    static Stream<Arguments> sampledArguments() {
        return crossed(sampledCases());
    }

    private static SameDiff sampleGraph(DataType dtype, SampleCase c) {
        SameDiff sd = SameDiff.create();
        SDVariable logits = sd.placeHolder("logits", dtype, c.shape());
        TokenSample op;
        if (c.mask == MaskKind.NONE) {
            op = new TokenSample(sd, logits, c.temperature, c.topK, c.topP, c.seed);
        } else {
            SDVariable mask = sd.placeHolder("mask", DataType.INT32, maskShape(c.mask, Math.max(1, c.rows), c.vocab));
            op = new TokenSample(sd, logits, mask, c.temperature, c.topK, c.topP, c.seed);
        }
        if (c.suppressStops) op.withStopTokenSuppression(MIN_NEW_TOKENS, c.generated, STOP_IDS);
        op.outputVariable().rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> sampleInputs(DataType dtype, SampleCase c) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        long rows = Math.max(1, c.rows);
        inputs.put("logits", WholeSpaceLaneRun.array(logitValues(c.pattern, rows, c.vocab, c.name.hashCode()), dtype,
                c.shape()));
        if (c.mask != MaskKind.NONE) inputs.put("mask", tokenMask(c.mask, rows, c.vocab));
        return inputs;
    }

    private void assertSampleMatchesNative(DataType dtype, SampleCase c) {
        String testName = MLX + " token_sample " + dtype + " " + c.name;
        assumeTrue(WholeSpaceLaneRun.mlxAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        Map<String, INDArray> inputs = sampleInputs(dtype, c);
        Runnable generator = c.seed > 0 ? WholeSpaceLaneRun.noGenerator() : WholeSpaceLaneRun.contextGenerator(CONTEXT_SEED);

        Map<String, INDArray> expected;
        try (SameDiff eager = sampleGraph(dtype, c)) {
            expected = WholeSpaceLaneRun.runEager(eager, inputs, generator, "out");
        }
        Map<String, INDArray> actual;
        try (SameDiff sd = sampleGraph(dtype, c)) {
            actual = WholeSpaceLaneRun.runMlxPinned(testName, sd, inputs, generator, "out");
        }
        WholeSpaceLaneRun.assertBitExact(testName, expected.get("out"), actual.get("out"));
    }

    /**
     * Greedy decoding: the larger logit, then the lower column. A NaN column and a masked column are never a
     * candidate, a tie keeps the lowest index, an all-masked row answers the vocabulary size, and the stop ids are
     * suppressed exactly while the decode policy's gate is open.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("greedyArguments")
    void mlxGreedyPickMatchesNative(DataType dtype, SampleCase c) {
        assertSampleMatchesNative(dtype, c);
    }

    /**
     * Sampling: temperature, the exact k-th largest threshold with ties kept, softmax with native's serial sum, the
     * top-p nucleus whose ending weight is kept with its ties, and the inverse CDF over the draw of native's own
     * Philox stream, from a fixed seed or from the context generator. The picked token must equal native's, so the
     * draw, the masses and the cumulative walk all agree with the helper's.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("sampledArguments")
    void mlxSampledPickMatchesNative(DataType dtype, SampleCase c) {
        assumeFalse(dtype == DataType.DOUBLE && WholeSpaceLaneRun.mlxIsMetalGpu(), WholeSpaceLaneRun.METAL_DOUBLE_LIBM);
        assertSampleMatchesNative(dtype, c);
    }

    // ── 3. the token filters ────────────────────────────────────────────────────────────────────

    private enum FilterKind { PENALTIES, TYPICAL_P, XTC }

    private enum HistoryKind { SHARED_VECTOR, SHARED_ROW, PER_ROW }

    /** One filter call over logits {@code [rows, vocab]} ({@code seq == 1}) or {@code [rows, seq, vocab]}. */
    private static final class FilterCase {
        final String name;
        final FilterKind kind;
        final long rows;
        final long seq;
        final long vocab;
        final String pattern;
        final MaskKind mask;
        final boolean suppressStops;
        final int generated;
        // sampling_penalties
        double repetition = 1.0;
        double frequency = 0.0;
        double presence = 0.0;
        double minP = 0.0;
        HistoryKind history = HistoryKind.SHARED_VECTOR;
        int historyLength = 8;
        // typical_p_filter
        double typicalP = 1.0;
        // xtc_filter
        double probability = 0.0;
        double threshold = 0.1;
        long seed = 1L;

        FilterCase(String name, FilterKind kind, long rows, long seq, long vocab, String pattern, MaskKind mask,
                   boolean suppressStops, int generated) {
            this.name = name;
            this.kind = kind;
            this.rows = rows;
            this.seq = seq;
            this.vocab = vocab;
            this.pattern = pattern;
            this.mask = mask;
            this.suppressStops = suppressStops;
            this.generated = generated;
        }

        FilterCase penalties(double repetition, double frequency, double presence, double minP, HistoryKind history,
                             int historyLength) {
            this.repetition = repetition;
            this.frequency = frequency;
            this.presence = presence;
            this.minP = minP;
            this.history = history;
            this.historyLength = historyLength;
            return this;
        }

        FilterCase typical(double typicalP) {
            this.typicalP = typicalP;
            return this;
        }

        FilterCase xtc(double probability, double threshold, long seed) {
            this.probability = probability;
            this.threshold = threshold;
            this.seed = seed;
            return this;
        }

        long[] logitsShape() {
            return seq == 1 ? new long[]{rows, vocab} : new long[]{rows, seq, vocab};
        }

        long[] historyShape() {
            switch (history) {
                case SHARED_VECTOR:
                    return new long[]{historyLength};
                case SHARED_ROW:
                    return new long[]{1, historyLength};
                default:
                    return new long[]{rows, historyLength};
            }
        }

        String row() {
            switch (kind) {
                case PENALTIES:
                    return "sampling_penalties";
                case TYPICAL_P:
                    return "typical_p_filter";
                default:
                    return "xtc_filter";
            }
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static FilterCase penaltiesCase(String name, long rows, long seq, long vocab, String pattern,
                                            MaskKind mask, boolean suppressStops, int generated) {
        return new FilterCase("penalties/" + name, FilterKind.PENALTIES, rows, seq, vocab, pattern, mask,
                suppressStops, generated);
    }

    private static FilterCase typicalCase(String name, long rows, long seq, long vocab, String pattern,
                                          MaskKind mask, boolean suppressStops, int generated) {
        return new FilterCase("typicalP/" + name, FilterKind.TYPICAL_P, rows, seq, vocab, pattern, mask,
                suppressStops, generated);
    }

    private static FilterCase xtcCase(String name, long rows, long seq, long vocab, String pattern, MaskKind mask,
                                      boolean suppressStops, int generated) {
        return new FilterCase("xtc/" + name, FilterKind.XTC, rows, seq, vocab, pattern, mask, suppressStops,
                generated);
    }

    private static List<FilterCase> penaltyCases() {
        return Arrays.asList(
                penaltiesCase("all/sharedVector/rows3/v11", 3, 1, 11, "distinct", MaskKind.NONE, false, 0)
                        .penalties(1.3, 0.2, 0.5, 0.0, HistoryKind.SHARED_VECTOR, 8),
                penaltiesCase("all/sharedRow/rows3/v11", 3, 1, 11, "distinct", MaskKind.NONE, false, 0)
                        .penalties(1.3, 0.2, 0.5, 0.0, HistoryKind.SHARED_ROW, 8),
                penaltiesCase("all/perRow/rows3/v11", 3, 1, 11, "distinct", MaskKind.NONE, false, 0)
                        .penalties(1.3, 0.2, 0.5, 0.0, HistoryKind.PER_ROW, 8),
                penaltiesCase("repetitionOnly/rows3/v33", 3, 1, 33, "distinct", MaskKind.NONE, false, 0)
                        .penalties(1.7, 0.0, 0.0, 0.0, HistoryKind.PER_ROW, 12),
                penaltiesCase("frequencyPresence/rows3/v33", 3, 1, 33, "distinct", MaskKind.NONE, false, 0)
                        .penalties(1.0, 0.4, 0.3, 0.0, HistoryKind.PER_ROW, 12),
                penaltiesCase("minPOnly/rows3/v33", 3, 1, 33, "distinct", MaskKind.NONE, false, 0)
                        .penalties(1.0, 0.0, 0.0, 0.05, HistoryKind.SHARED_VECTOR, 4),
                penaltiesCase("penaltiesAndMinP/rows3/v33", 3, 1, 33, "distinct", MaskKind.NONE, false, 0)
                        .penalties(1.2, 0.1, 0.2, 0.02, HistoryKind.PER_ROW, 10),
                penaltiesCase("ties/rows3/v20", 3, 1, 20, "ties", MaskKind.NONE, false, 0)
                        .penalties(1.0, 0.0, 0.0, 0.3, HistoryKind.SHARED_VECTOR, 4),
                penaltiesCase("nan/rows2/v17", 2, 1, 17, "nan", MaskKind.NONE, false, 0)
                        .penalties(1.3, 0.2, 0.5, 0.05, HistoryKind.PER_ROW, 8),
                penaltiesCase("rankThree/rows2/seq3/v17", 2, 3, 17, "distinct", MaskKind.NONE, false, 0)
                        .penalties(1.3, 0.2, 0.5, 0.05, HistoryKind.PER_ROW, 8),
                penaltiesCase("maskAndStop/rows3/v66", 3, 1, 66, "distinct", MaskKind.PER_ROW, true, 1)
                        .penalties(1.3, 0.2, 0.5, 0.05, HistoryKind.PER_ROW, 10),
                penaltiesCase("historyBlocks/rows2/v1000", 2, 1, 1000, "distinct", MaskKind.NONE, false, 0)
                        .penalties(1.3, 0.05, 0.1, 0.01, HistoryKind.PER_ROW, 3000));
    }

    private static List<FilterCase> typicalCases() {
        return Arrays.asList(
                typicalCase("p0.9/rows3/v33", 3, 1, 33, "distinct", MaskKind.NONE, false, 0).typical(0.9),
                typicalCase("p0.5/rows3/v33", 3, 1, 33, "distinct", MaskKind.NONE, false, 0).typical(0.5),
                typicalCase("ties/rows3/v20", 3, 1, 20, "ties", MaskKind.NONE, false, 0).typical(0.7),
                typicalCase("disabled/rows3/v33", 3, 1, 33, "distinct", MaskKind.NONE, false, 0).typical(1.0),
                typicalCase("peaked/rows3/v33", 3, 1, 33, "peaked", MaskKind.NONE, false, 0).typical(0.8),
                typicalCase("rankThree/rows2/seq3/v17", 2, 3, 17, "distinct", MaskKind.NONE, false, 0).typical(0.8),
                typicalCase("perRowMask/rows3/v66", 3, 1, 66, "distinct", MaskKind.PER_ROW, false, 0).typical(0.9),
                typicalCase("maskAndStop/rows3/v66", 3, 1, 66, "distinct", MaskKind.SHARED, true, 1).typical(0.9),
                typicalCase("wideVocab/rows2/v1000", 2, 1, 1000, "distinct", MaskKind.NONE, false, 0).typical(0.9));
    }

    private static List<FilterCase> xtcCases() {
        return Arrays.asList(
                xtcCase("alwaysFires/rows3/v33", 3, 1, 33, "distinct", MaskKind.NONE, false, 0).xtc(1.0, 0.1, 5L),
                xtcCase("gate/rows6/v33", 6, 1, 33, "distinct", MaskKind.NONE, false, 0).xtc(0.5, 0.05, 123L),
                xtcCase("contextRoot/rows6/v33", 6, 1, 33, "distinct", MaskKind.NONE, false, 0).xtc(0.5, 0.05, 0L),
                xtcCase("ties/rows3/v20", 3, 1, 20, "ties", MaskKind.NONE, false, 0).xtc(1.0, 0.05, 9L),
                xtcCase("highThreshold/rows3/v33", 3, 1, 33, "distinct", MaskKind.NONE, false, 0).xtc(1.0, 0.6, 7L),
                xtcCase("peaked/rows3/v33", 3, 1, 33, "peaked", MaskKind.NONE, false, 0).xtc(1.0, 0.05, 6L),
                xtcCase("rankThree/rows2/seq3/v17", 2, 3, 17, "distinct", MaskKind.NONE, false, 0).xtc(1.0, 0.1, 5L),
                xtcCase("maskAndStop/rows4/v66", 4, 1, 66, "distinct", MaskKind.PER_ROW, true, 1).xtc(0.5, 0.05, 15L),
                xtcCase("wideSeed/rows4/v33", 4, 1, 33, "distinct", MaskKind.NONE, false, 0)
                        .xtc(0.5, 0.05, 4294967296L + 5L));
    }

    private static Stream<Arguments> crossedFilters(List<FilterCase> cases) {
        List<Arguments> all = new ArrayList<>();
        for (DataType dtype : DTYPES)
            for (FilterCase c : cases) all.add(Arguments.of(dtype, c));
        return all.stream();
    }

    static Stream<Arguments> penaltyArguments() {
        return crossedFilters(penaltyCases());
    }

    static Stream<Arguments> typicalArguments() {
        return crossedFilters(typicalCases());
    }

    static Stream<Arguments> xtcArguments() {
        return crossedFilters(xtcCases());
    }

    private static SameDiff filterGraph(DataType dtype, FilterCase c) {
        SameDiff sd = SameDiff.create();
        SDVariable logits = sd.placeHolder("logits", dtype, c.logitsShape());
        SDVariable mask = c.mask == MaskKind.NONE
                ? null
                : sd.placeHolder("mask", DataType.INT32, maskShape(c.mask, c.rows, c.vocab));
        switch (c.kind) {
            case PENALTIES: {
                SDVariable history = sd.placeHolder("history", DataType.INT32, c.historyShape());
                SamplingPenalties op = mask == null
                        ? new SamplingPenalties(sd, logits, history, c.repetition, c.frequency, c.presence, c.minP)
                        : new SamplingPenalties(sd, logits, history, mask, c.repetition, c.frequency, c.presence,
                                c.minP);
                if (c.suppressStops) op.withStopTokenSuppression(MIN_NEW_TOKENS, c.generated, STOP_IDS);
                op.outputVariable().rename("out");
                break;
            }
            case TYPICAL_P: {
                TypicalPFilter op = mask == null
                        ? new TypicalPFilter(sd, logits, c.typicalP)
                        : new TypicalPFilter(sd, logits, mask, c.typicalP);
                if (c.suppressStops) op.withStopTokenSuppression(MIN_NEW_TOKENS, c.generated, STOP_IDS);
                op.outputVariable().rename("out");
                break;
            }
            default: {
                XtcFilter op = mask == null
                        ? new XtcFilter(sd, logits, c.probability, c.threshold, c.seed)
                        : new XtcFilter(sd, logits, mask, c.probability, c.threshold, c.seed);
                if (c.suppressStops) op.withStopTokenSuppression(MIN_NEW_TOKENS, c.generated, STOP_IDS);
                op.outputVariable().rename("out");
                break;
            }
        }
        sd.setOutputs("out");
        return sd;
    }

    /** History ids that repeat (so the counts exceed one) and, in every other row, name ids outside the vocabulary,
     *  which native skips. */
    private static INDArray historyIds(FilterCase c, long seed) {
        long[] shape = c.historyShape();
        int length = c.historyLength;
        int rows = shape.length == 2 ? (int) shape[0] : 1;
        Random random = new Random(seed);
        int[] ids = new int[rows * length];
        for (int r = 0; r < rows; r++) {
            for (int s = 0; s < length; s++) ids[r * length + s] = random.nextInt((int) c.vocab);
            if (length > 4) {
                ids[r * length + 2] = ids[r * length + 3];
                ids[r * length + 4] = ids[r * length + 3];
                if (r % 2 == 0) {
                    ids[r * length] = -1;
                } else {
                    ids[r * length + 1] = (int) c.vocab + 5;
                }
            }
        }
        return Nd4j.createFromArray(ids).reshape(shape);
    }

    private static Map<String, INDArray> filterInputs(DataType dtype, FilterCase c) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        long positions = c.rows * c.seq;
        inputs.put("logits", WholeSpaceLaneRun.array(logitValues(c.pattern, positions, c.vocab, c.name.hashCode()),
                dtype, c.logitsShape()));
        if (c.mask != MaskKind.NONE) inputs.put("mask", tokenMask(c.mask, c.rows, c.vocab));
        if (c.kind == FilterKind.PENALTIES) inputs.put("history", historyIds(c, c.name.hashCode() + 1L));
        return inputs;
    }

    private void assertFilterMatchesNative(DataType dtype, FilterCase c) {
        String testName = MLX + " " + c.row() + " " + dtype + " " + c.name;
        assumeTrue(WholeSpaceLaneRun.mlxAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        Map<String, INDArray> inputs = filterInputs(dtype, c);
        boolean contextDraw = c.kind == FilterKind.XTC && c.seed == 0L;
        Runnable generator = contextDraw ? WholeSpaceLaneRun.contextGenerator(CONTEXT_SEED) : WholeSpaceLaneRun.noGenerator();

        Map<String, INDArray> expected;
        try (SameDiff eager = filterGraph(dtype, c)) {
            expected = WholeSpaceLaneRun.runEager(eager, inputs, generator, "out");
        }
        Map<String, INDArray> actual;
        try (SameDiff sd = filterGraph(dtype, c)) {
            actual = WholeSpaceLaneRun.runMlxPinned(testName, sd, inputs, generator, "out");
        }
        WholeSpaceLaneRun.assertLaneParity(testName, Collections.singletonList(c.row()), expected.get("out"),
                actual.get("out"));
    }

    /**
     * sampling_penalties (repetition, frequency and presence penalties by the token counts of the history, then the
     * log-space min-p drop) over the last sequence position, leaving the leading positions verbatim. A masked column
     * stays masked, an id outside the vocabulary names no column, and the counts are built in blocks for a long
     * history.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("penaltyArguments")
    void mlxSamplingPenaltiesMatchNative(DataType dtype, FilterCase c) {
        assertFilterMatchesNative(dtype, c);
    }

    /** typical_p_filter: the entropy-deviation order, the cumulative cutoff with the tie-inclusive widening. */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("typicalArguments")
    void mlxTypicalPFilterMatchesNative(DataType dtype, FilterCase c) {
        assumeFalse(dtype == DataType.DOUBLE && WholeSpaceLaneRun.mlxIsMetalGpu(), WholeSpaceLaneRun.METAL_DOUBLE_LIBM);
        assertFilterMatchesNative(dtype, c);
    }

    /**
     * xtc_filter: the gate draw of native's Philox stream decides whether the exclusion fires, then every qualifier
     * but the least probable one is removed. Seeds are fixed (including one above 32 bits) or drawn from the
     * context generator.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("xtcArguments")
    void mlxXtcFilterMatchesNative(DataType dtype, FilterCase c) {
        assumeFalse(dtype == DataType.DOUBLE && WholeSpaceLaneRun.mlxIsMetalGpu(), WholeSpaceLaneRun.METAL_DOUBLE_LIBM);
        assertFilterMatchesNative(dtype, c);
    }
}
