/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.generation;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Native speculative decoding over a first-order Markov target: the n-gram, bundled-MTP and draft-model
 * drafters under greedy and sampled verification (CPU, CUDA and Vulkan -- every backend implements the
 * sampled path, helpers/{cpu,cuda}/speculative_decoding.cpp and helpers/vulkan/speculative_decoding.cpp).
 *
 * <p>Every plan is a tiny SameDiff graph run by the DSP native executor, and the logits of window row r are
 * {@code table[token at window position r]}. A row therefore depends on the draft token in front of it, so a
 * verifier that reads the wrong row for a draft, for the residual or for the bonus token emits a different
 * stream. The MTP predictor and the draft model embed the token they consume through their own graph (the
 * table gather); the op carries no embedding table for either drafter.</p>
 *
 * <ul>
 *   <li>Greedy: for every drafter, competent and wrong, with multi-row commit on and off, the speculative
 *       stream equals the non-speculative scalar greedy stream; a competent drafter is accepted, a wrong one
 *       never is, and multi-row commit emits several tokens per accepted window.</li>
 *   <li>Sampled, deterministic structure: every row after the start row is a point mass on the successor of
 *       its token, so the sampled stream is exact only if each draft is checked against its own row and the
 *       residual and bonus tokens come from the right rows, whatever the drafter distribution (the target's,
 *       a wrong point mass, uniform).</li>
 *   <li>Sampled, statistical: the transition counts of the emitted stream follow the target's table
 *       (chi-square) for every drafter and both commit modes, against the same bound the non-speculative
 *       sampler meets; a stream is a function of its seed.</li>
 *   <li>Guards: sampled speculation rejects XTC; a draft model must share the target vocabulary.</li>
 *   <li>Draft contract: {@code DraftModelState.requireSupported} accepts the in-graph-KV decoder with no
 *       embedding table and rejects every decoder the native draft loop cannot drive.</li>
 * </ul>
 */
public class TestSampledAndDraftSpeculation {
    private static final int BASE_POSITION = 1;
    private static final int CACHE_SLACK = 16;
    private static final int GREEDY_START = 0;
    private static final int GREEDY_TOKENS = 48;
    private static final int STRUCTURAL_TOKENS = 160;
    private static final int STATISTICAL_TOKENS = 1600;
    private static final int REPRODUCIBLE_TOKENS = 64;
    private static final long SEED = 1_234_567_890_123L;
    /** Seeds are spaced further apart than any decode has steps, so no two runs share a per-step seed. */
    private static final long SEED_SPACING = 100_000L;
    /** The 12-degree-of-freedom chi-square tail beyond this bound is below 1e-7. */
    private static final double CHI_SQUARE_BOUND = 60.0;
    private static final float LOGIT_GAP = 40.0f;

    /** Greedy fixture: a six-token cycle, the row of token t peaks at SUCCESSOR[t]. */
    private static final int[] SUCCESSOR = {3, 4, 5, 1, 2, 0};

    /** Structural fixture: tokens 0..4 form a deterministic cycle, token 5 is the stochastic start state. */
    private static final int CYCLE = 5;
    private static final int START_STATE = 5;

    /** Statistical fixture: target rows and a drafter whose rows disagree with them. */
    private static final double[][] TARGET_P = {
            {0.40, 0.30, 0.20, 0.10},
            {0.10, 0.40, 0.30, 0.20},
            {0.25, 0.25, 0.25, 0.25},
            {0.05, 0.15, 0.30, 0.50}};
    private static final double[][] DRAFT_Q = {
            {0.10, 0.20, 0.30, 0.40},
            {0.40, 0.10, 0.10, 0.40},
            {0.25, 0.25, 0.25, 0.25},
            {0.50, 0.30, 0.10, 0.10}};

    private enum Drafter {
        NGRAM(3), MTP(2), DRAFT(2);

        final int depth;

        Drafter(int depth) {
            this.depth = depth;
        }
    }

    /** How the structural drafter's distribution relates to the target's. */
    private enum Quality {
        /** The drafter's rows are the target's rows. */
        SAME,
        /** Every cycle row is a point mass on a token other than the successor. */
        WRONG,
        /** Every row is uniform over the vocabulary. */
        NOISY
    }

    // ---------------------------------------------------------------------------------------
    // Multi-row commit setting
    // ---------------------------------------------------------------------------------------

    /**
     * Multi-row commit is on unless explicitly switched off (SD_MTP_MULTI_ROW_COMMIT=0 or the matching system
     * property); the Environment and the native export read the same setting, and the off switch round-trips.
     */
    @Test
    public void multiRowCommitIsOnAndSwitchable() {
        Environment env = Nd4j.getEnvironment();
        boolean initial = env.mtpMultiRowCommit();
        try {
            assertTrue(initial, "multi-row commit must be on unless the run switches it off explicitly");
            assertTrue(Nd4j.getNativeOps().getMtpMultiRowCommit(), "the native export must report the same setting");
            env.setMtpMultiRowCommit(false);
            assertFalse(env.mtpMultiRowCommit());
            assertFalse(Nd4j.getNativeOps().getMtpMultiRowCommit());
            env.setMtpMultiRowCommit(true);
            assertTrue(env.mtpMultiRowCommit());
            assertTrue(Nd4j.getNativeOps().getMtpMultiRowCommit());
        } finally {
            env.setMtpMultiRowCommit(initial);
        }
        assertEquals(initial, env.mtpMultiRowCommit(), "the setting must be restored");
    }

    // ---------------------------------------------------------------------------------------
    // Greedy speculation equals greedy decode
    // ---------------------------------------------------------------------------------------

    static Stream<Arguments> greedyCases() {
        List<Arguments> cases = new ArrayList<>();
        for (boolean multiRow : new boolean[]{true, false}) {
            cases.add(Arguments.of(Drafter.NGRAM, true, multiRow));
            for (Drafter drafter : new Drafter[]{Drafter.MTP, Drafter.DRAFT}) {
                cases.add(Arguments.of(drafter, true, multiRow));
                cases.add(Arguments.of(drafter, false, multiRow));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "greedy {0} (competent={1}, multiRow={2}) equals the scalar greedy decode")
    @MethodSource("greedyCases")
    public void greedySpeculationEqualsScalarGreedy(Drafter drafter, boolean competent, boolean multiRow) {
        float[][] target = successorLogits(0);
        Run reference = decode(Settings.greedy(null, target, null, GREEDY_START, GREEDY_TOKENS));
        assertEquals(GREEDY_TOKENS, reference.tokens.length);
        int previous = GREEDY_START;
        for (int i = 0; i < reference.tokens.length; i++) {
            assertEquals(SUCCESSOR[previous], reference.tokens[i],
                    "the scalar greedy decode must follow the successor table at token " + i);
            previous = (int) reference.tokens[i];
        }

        float[][] drafterTable = drafter == Drafter.NGRAM ? null : successorLogits(competent ? 0 : 2);
        Run run = decodeWithMultiRowCommit(multiRow,
                Settings.greedy(drafter, target, drafterTable, GREEDY_START, GREEDY_TOKENS));
        assertArrayEquals(reference.tokens, run.tokens,
                drafter + " greedy speculation must emit exactly the scalar greedy stream");
        assertTrue(run.proposed > 0, drafter + " must propose drafts");
        if (competent) {
            assertTrue(run.accepted > 0, "a drafter that predicts the target's successor must be accepted");
            assertTrue(run.accepted <= run.proposed, "accepted " + run.accepted + " of " + run.proposed);
            assertMultiRowSteps(multiRow, run);
        } else {
            assertEquals(0, run.accepted, "a drafter that never predicts the target's argmax is never accepted");
        }
    }

    // ---------------------------------------------------------------------------------------
    // Sampled speculation: deterministic structure
    // ---------------------------------------------------------------------------------------

    static Stream<Arguments> structuralCases() {
        List<Arguments> cases = new ArrayList<>();
        for (boolean multiRow : new boolean[]{true, false}) {
            cases.add(Arguments.of(Drafter.NGRAM, Quality.SAME, multiRow));
            for (Drafter drafter : new Drafter[]{Drafter.MTP, Drafter.DRAFT}) {
                for (Quality quality : Quality.values()) {
                    cases.add(Arguments.of(drafter, quality, multiRow));
                }
            }
        }
        return cases.stream();
    }

    /**
     * The start row is uniform over the cycle tokens; every other row is a point mass on the successor of its
     * token. Whatever the drafter proposes, an exact sampled verification emits the successor chain: a draft
     * is accepted only on the token its own row allows, a rejection resamples from the residual (the
     * successor), and the bonus token after a fully accepted window comes from the last row.
     */
    @ParameterizedTest(name = "sampled {0} with a {1} drafter (multiRow={2}) emits the successor chain")
    @MethodSource("structuralCases")
    public void sampledSpeculationEmitsTheSuccessorChain(Drafter drafter, Quality quality, boolean multiRow) {
        long seed = SEED + SEED_SPACING * (drafter.ordinal() * 6L + quality.ordinal() * 2L + (multiRow ? 1 : 0));
        Settings settings = Settings.sampled(drafter, structuralTarget(),
                drafter == Drafter.NGRAM ? null : structuralDrafter(quality), START_STATE, STRUCTURAL_TOKENS, seed);
        Run run = decodeWithMultiRowCommit(multiRow, settings);

        assertEquals(STRUCTURAL_TOKENS, run.tokens.length, "the decode must emit its whole budget");
        assertTrue(run.proposed > 0, drafter + " must propose drafts");
        assertTrue(run.tokens[0] >= 0 && run.tokens[0] < CYCLE,
                "the start row is uniform over the cycle tokens, got " + run.tokens[0]);
        for (int i = 1; i < run.tokens.length; i++) {
            final int index = i;
            assertEquals(cycleNext((int) run.tokens[i - 1]), run.tokens[i],
                    () -> "token " + index + " must be the successor of token " + (index - 1) + " in "
                            + Arrays.toString(Arrays.copyOf(run.tokens, index + 1)));
        }
        if (quality == Quality.SAME) {
            assertTrue(run.accepted > 0, "a drafter with the target's rows must be accepted");
            assertMultiRowSteps(multiRow, run);
        }
    }

    // ---------------------------------------------------------------------------------------
    // Sampled speculation: distribution
    // ---------------------------------------------------------------------------------------

    static Stream<Arguments> statisticalCases() {
        List<Arguments> cases = new ArrayList<>();
        for (Drafter drafter : Drafter.values()) {
            for (boolean multiRow : new boolean[]{true, false}) {
                cases.add(Arguments.of(drafter, multiRow));
            }
        }
        return cases.stream();
    }

    /** Control: the non-speculative sampler meets the bound the speculative runs are held to. */
    @Test
    public void scalarSamplingFollowsTheTargetTable() {
        Run run = decode(Settings.sampled(null, logOf(TARGET_P), null, 0, STATISTICAL_TOKENS, SEED));
        assertEquals(STATISTICAL_TOKENS, run.tokens.length);
        double chiSquare = transitionChiSquare(0, run.tokens, TARGET_P);
        assertTrue(chiSquare < CHI_SQUARE_BOUND,
                "the scalar sampler's transitions must follow the table: chi-square " + chiSquare);
    }

    /**
     * Speculative sampling preserves the target distribution whatever the drafter: the transitions of the
     * emitted stream follow the target's table, with a drafter whose own rows differ from it (so both the
     * acceptance ratio and the residual are exercised), and with the point-mass n-gram proposer.
     */
    @ParameterizedTest(name = "sampled {0} speculation (multiRow={1}) follows the target transition table")
    @MethodSource("statisticalCases")
    public void sampledSpeculationFollowsTheTargetTable(Drafter drafter, boolean multiRow) {
        long seed = SEED + SEED_SPACING * (1 + drafter.ordinal() * 2L + (multiRow ? 1 : 0));
        Settings settings = Settings.sampled(drafter, logOf(TARGET_P),
                drafter == Drafter.NGRAM ? null : logOf(DRAFT_Q), 0, STATISTICAL_TOKENS, seed);
        Run run = decodeWithMultiRowCommit(multiRow, settings);

        assertEquals(STATISTICAL_TOKENS, run.tokens.length);
        for (long token : run.tokens) {
            assertTrue(token >= 0 && token < TARGET_P.length, "token " + token + " is outside the vocabulary");
        }
        assertTrue(run.proposed > 0 && run.accepted > 0,
                drafter + " must propose and sometimes be accepted: proposed " + run.proposed
                        + ", accepted " + run.accepted);
        assertTrue(run.accepted < run.proposed,
                "a verifier that rubber-stamps every draft is not sampling: accepted " + run.accepted
                        + " of " + run.proposed);
        double chiSquare = transitionChiSquare(0, run.tokens, TARGET_P);
        assertTrue(chiSquare < CHI_SQUARE_BOUND,
                drafter + " speculation (multiRow=" + multiRow + ") must keep the target's transition "
                        + "distribution: chi-square " + chiSquare + " over " + STATISTICAL_TOKENS + " tokens");
    }

    static Stream<Arguments> drafters() {
        return Stream.of(Arguments.of(Drafter.NGRAM), Arguments.of(Drafter.MTP), Arguments.of(Drafter.DRAFT));
    }

    /** The draws are a function of the seed: the same seed replays the stream, another seed does not. */
    @ParameterizedTest(name = "sampled {0} speculation is reproducible per seed")
    @MethodSource("drafters")
    public void sampledSpeculationIsReproduciblePerSeed(Drafter drafter) {
        float[][] target = logOf(TARGET_P);
        float[][] drafterTable = drafter == Drafter.NGRAM ? null : logOf(DRAFT_Q);
        long seed = SEED + SEED_SPACING * (20 + drafter.ordinal());
        Run first = decode(Settings.sampled(drafter, target, drafterTable, 0, REPRODUCIBLE_TOKENS, seed));
        Run second = decode(Settings.sampled(drafter, target, drafterTable, 0, REPRODUCIBLE_TOKENS, seed));
        Run other = decode(Settings.sampled(drafter, target, drafterTable, 0, REPRODUCIBLE_TOKENS,
                seed + SEED_SPACING));
        assertArrayEquals(first.tokens, second.tokens, drafter + " must replay its stream for the same seed");
        assertFalse(Arrays.equals(first.tokens, other.tokens),
                drafter + " must draw a different stream for a different seed");
    }

    // ---------------------------------------------------------------------------------------
    // Guards
    // ---------------------------------------------------------------------------------------

    /** XTC is a randomized exclusion, not a distribution a window can be verified against. */
    @Test
    public void sampledSpeculationRejectsXtc() {
        Settings settings = Settings.sampled(Drafter.MTP, logOf(TARGET_P), logOf(DRAFT_Q), 0, 16, SEED)
                .withXtc(0.5);
        RuntimeException thrown = assertThrows(RuntimeException.class, () -> decode(settings),
                "sampled speculation with XTC must fail the call");
        assertCauseChainContains(thrown, "cannot apply XTC", "sampled speculation with XTC");
    }

    /** A draft model's ids are fed into the target window, so its vocabulary must equal the target's. */
    @Test
    public void draftVocabularyMustMatchTheTarget() {
        float[][] wide = new float[SUCCESSOR.length + 1][SUCCESSOR.length + 1];
        for (int token = 0; token < SUCCESSOR.length; token++) {
            wide[token][SUCCESSOR[token]] = 8.0f;
        }
        Settings settings = Settings.greedy(Drafter.DRAFT, successorLogits(0), wide, GREEDY_START, GREEDY_TOKENS);
        RuntimeException thrown = assertThrows(RuntimeException.class, () -> decode(settings),
                "a draft model with a different vocabulary must fail the call");
        assertCauseChainContains(thrown, "differs from the target vocabulary", "draft vocabulary mismatch");
    }

    // ---------------------------------------------------------------------------------------
    // Draft decoder contract
    // ---------------------------------------------------------------------------------------

    /**
     * The contract names a token-id input, the in-graph KV caches and an optional position offset, cache
     * position, causal mask and actual sequence length. There is no embedding-table input: the draft embeds
     * the tokens it consumes through its own graph.
     */
    @Test
    public void draftContractAcceptsAnInGraphKvDecoderWithoutAnEmbeddingTable() {
        SameDiff minimal = new ToyDecoder().tokenIds().kvLayer(0, true, true).output("logits").build();
        SameDiff full = new ToyDecoder().tokenIds()
                .kvLayer(0, true, true).kvLayer(1, true, true)
                .placeholder("position_offset", DataType.INT64, 1)
                .placeholder("cache_position", DataType.INT64, 1)
                .placeholder("causal_mask", DataType.FLOAT, 1, 1, 1, 8)
                .placeholder("actual_sequence_length", DataType.INT64, 1)
                .output("logits").build();
        try {
            assertDoesNotThrow(() -> DraftModelState.requireSupported(minimal));
            assertDoesNotThrow(() -> DraftModelState.requireSupported(full));
        } finally {
            minimal.close();
            full.close();
        }
    }

    static Stream<Arguments> unsupportedDrafts() {
        return Stream.of(
                Arguments.of("no KV inputs",
                        (Supplier<SameDiff>) () -> new ToyDecoder().tokenIds().output("logits").build(),
                        "requires an in-graph-KV draft decoder"),
                Arguments.of("a key cache without its value cache",
                        (Supplier<SameDiff>) () -> new ToyDecoder().tokenIds().kvLayer(0, true, false)
                                .output("logits").build(),
                        "requires an in-graph-KV draft decoder"),
                Arguments.of("an external-scatter decoder with present KV outputs",
                        (Supplier<SameDiff>) () -> new ToyDecoder().tokenIds().kvLayer(0, true, true)
                                .output("logits").output("present.0.key").output("present.0.value").build(),
                        "requires an in-graph-KV draft decoder"),
                Arguments.of("recurrent state",
                        (Supplier<SameDiff>) () -> new ToyDecoder().tokenIds().kvLayer(0, true, true)
                                .placeholder("past_gdn_state.0", DataType.FLOAT, 1, 1)
                                .output("logits").stateOutput("past_gdn_state.0", "gdn_state_out_0").build(),
                        "recurrent state"),
                Arguments.of("an embeddings-mode decoder with no token-id input",
                        (Supplier<SameDiff>) () -> new ToyDecoder().embeddings().kvLayer(0, true, true)
                                .output("logits").build(),
                        "no token-id input"),
                Arguments.of("no logits output",
                        (Supplier<SameDiff>) () -> new ToyDecoder().tokenIds().kvLayer(0, true, true).build(),
                        "no logits output"),
                Arguments.of("a placeholder the draft loop does not drive",
                        (Supplier<SameDiff>) () -> new ToyDecoder().tokenIds().kvLayer(0, true, true)
                                .placeholder("pixel_values", DataType.FLOAT, 1, 3).output("logits").build(),
                        "pixel_values"));
    }

    @ParameterizedTest(name = "draft decoder rejected: {0}")
    @MethodSource("unsupportedDrafts")
    public void unsupportedDraftDecodersAreRejected(String label, Supplier<SameDiff> decoder, String expected) {
        SameDiff graph = decoder.get();
        try {
            IllegalStateException thrown = assertThrows(IllegalStateException.class,
                    () -> DraftModelState.requireSupported(graph), label + " must be rejected");
            assertNotNull(thrown.getMessage());
            assertTrue(thrown.getMessage().contains(expected),
                    label + ": the failure must name '" + expected + "' but was: " + thrown.getMessage());
        } finally {
            graph.close();
        }
    }

    // ---------------------------------------------------------------------------------------
    // Fixtures
    // ---------------------------------------------------------------------------------------

    /** Logits whose row t peaks at {@code (SUCCESSOR[t] + shift) % vocab}; shift 0 is the target's successor. */
    private static float[][] successorLogits(int shift) {
        int vocab = SUCCESSOR.length;
        float[][] logits = new float[vocab][vocab];
        for (int token = 0; token < vocab; token++) {
            logits[token][(SUCCESSOR[token] + shift) % vocab] = 8.0f;
            logits[token][(SUCCESSOR[token] + shift + 1) % vocab] = 2.0f;
        }
        return logits;
    }

    private static int cycleNext(int token) {
        return (token + 2) % CYCLE;
    }

    /** Cycle rows are point masses on the successor; the start row is uniform over the cycle tokens. */
    private static float[][] structuralTarget() {
        float[][] logits = new float[CYCLE + 1][CYCLE + 1];
        for (int token = 0; token < CYCLE; token++) {
            logits[token][cycleNext(token)] = LOGIT_GAP;
        }
        logits[START_STATE][START_STATE] = -LOGIT_GAP;
        return logits;
    }

    private static float[][] structuralDrafter(Quality quality) {
        switch (quality) {
            case SAME:
                return structuralTarget();
            case WRONG: {
                float[][] logits = structuralTarget();
                for (int token = 0; token < CYCLE; token++) {
                    Arrays.fill(logits[token], 0.0f);
                    logits[token][(cycleNext(token) + 1) % CYCLE] = LOGIT_GAP;
                }
                return logits;
            }
            case NOISY:
                return new float[CYCLE + 1][CYCLE + 1];
            default:
                throw new IllegalArgumentException("unknown drafter quality " + quality);
        }
    }

    private static float[][] logOf(double[][] probabilities) {
        float[][] logits = new float[probabilities.length][];
        for (int row = 0; row < probabilities.length; row++) {
            logits[row] = new float[probabilities[row].length];
            for (int column = 0; column < probabilities[row].length; column++) {
                logits[row][column] = (float) Math.log(probabilities[row][column]);
            }
        }
        return logits;
    }

    /**
     * Pearson statistic of the transition counts of {@code start} followed by {@code tokens} against the rows of
     * {@code probabilities}; a transition out of a state is a draw from that state's row.
     */
    private static double transitionChiSquare(int start, long[] tokens, double[][] probabilities) {
        int vocab = probabilities.length;
        double[][] counts = new double[vocab][vocab];
        int previous = start;
        for (long token : tokens) {
            counts[previous][(int) token]++;
            previous = (int) token;
        }
        double chiSquare = 0.0;
        for (int from = 0; from < vocab; from++) {
            double visits = 0.0;
            for (int to = 0; to < vocab; to++) visits += counts[from][to];
            for (int to = 0; to < vocab; to++) {
                double expected = visits * probabilities[from][to];
                if (expected > 0.0) {
                    double difference = counts[from][to] - expected;
                    chiSquare += difference * difference / expected;
                }
            }
        }
        return chiSquare;
    }

    private static void assertMultiRowSteps(boolean multiRow, Run run) {
        if (multiRow) {
            assertTrue(2 * run.steps <= run.tokens.length,
                    "multi-row commit must emit several tokens per accepted window: " + run.steps
                            + " speculative steps for " + run.tokens.length + " tokens");
        } else {
            assertTrue(2 * run.steps > run.tokens.length,
                    "single-row commit emits one token per speculative step: " + run.steps
                            + " speculative steps for " + run.tokens.length + " tokens");
        }
    }

    private static void assertCauseChainContains(Throwable thrown, String needle, String message) {
        StringBuilder text = new StringBuilder();
        for (Throwable cause = thrown; cause != null; cause = cause.getCause()) {
            text.append(cause.getMessage()).append(" | ");
        }
        assertTrue(text.toString().contains(needle), message + " - wrong failure: " + text);
    }

    // ---------------------------------------------------------------------------------------
    // Decode driver
    // ---------------------------------------------------------------------------------------

    private static final class Settings {
        /** Null runs the non-speculative scalar loop. */
        final Drafter drafter;
        final float[][] target;
        /** The MTP predictor's or the draft model's table; null for the n-gram proposer and the scalar loop. */
        final float[][] drafterTable;
        final int startToken;
        final int maxNewTokens;
        final boolean sampled;
        final long seed;
        final double xtcProbability;

        private Settings(Drafter drafter, float[][] target, float[][] drafterTable, int startToken,
                         int maxNewTokens, boolean sampled, long seed, double xtcProbability) {
            this.drafter = drafter;
            this.target = target;
            this.drafterTable = drafterTable;
            this.startToken = startToken;
            this.maxNewTokens = maxNewTokens;
            this.sampled = sampled;
            this.seed = seed;
            this.xtcProbability = xtcProbability;
        }

        static Settings greedy(Drafter drafter, float[][] target, float[][] drafterTable, int startToken,
                               int maxNewTokens) {
            return new Settings(drafter, target, drafterTable, startToken, maxNewTokens, false, 0L, 0.0);
        }

        static Settings sampled(Drafter drafter, float[][] target, float[][] drafterTable, int startToken,
                                int maxNewTokens, long seed) {
            return new Settings(drafter, target, drafterTable, startToken, maxNewTokens, true, seed, 0.0);
        }

        Settings withXtc(double probability) {
            return new Settings(drafter, target, drafterTable, startToken, maxNewTokens, sampled, seed, probability);
        }
    }

    private static final class Run {
        final long[] tokens;
        final long proposed;
        final long accepted;
        final long steps;

        Run(long[] tokens, long proposed, long accepted, long steps) {
            this.tokens = tokens;
            this.proposed = proposed;
            this.accepted = accepted;
            this.steps = steps;
        }
    }

    private static Run decodeWithMultiRowCommit(boolean enabled, Settings settings) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.mtpMultiRowCommit();
        try {
            env.setMtpMultiRowCommit(enabled);
            assertEquals(enabled, Nd4j.getNativeOps().getMtpMultiRowCommit(),
                    "the native export must read the setting the Environment holds");
            return decode(settings);
        } finally {
            env.setMtpMultiRowCommit(previous);
        }
    }

    private static Run decode(Settings settings) {
        int width = settings.drafter == null ? 1 : settings.drafter.depth + 1;
        int cache = settings.maxNewTokens + width + CACHE_SLACK;
        TargetPlan target = null;
        PredictorPlan predictor = null;
        DraftPlan draft = null;
        try {
            target = new TargetPlan(settings.target, width, cache, settings.startToken);
            if (settings.drafter == Drafter.MTP) predictor = new PredictorPlan(settings.drafterTable, cache);
            if (settings.drafter == Drafter.DRAFT) draft = new DraftPlan(settings.drafterTable, cache);
            try (INDArray embeddings = Nd4j.zeros(DataType.FLOAT, 1, 1, 1);
                 INDArray table = Nd4j.ones(DataType.FLOAT, 2, 1);
                 INDArray positions = Nd4j.valueArrayOf(new long[]{1, 1}, BASE_POSITION, DataType.INT64)) {
                DynamicShapePlanExecutor t = target.executor;
                AutoregressiveDecode op = new AutoregressiveDecode(
                        embeddings, table, target.input("ids"), target.input("mask"), positions,
                        null, t.getNativePlanHandle(), t.getCachedOpContext(),
                        t.getCurrentPlan().getExternalInputKeys().length, target.outputs.size(),
                        -1, -1, target.ext("mask"), -1, target.ext("ids"), target.out("logits"),
                        -1, target.ext("position"), target.ext("cache_position"),
                        new int[0], new int[0], new int[0], new int[0], new int[0], new int[0],
                        settings.maxNewTokens, -1, 0, BASE_POSITION,
                        settings.sampled ? 1.0 : 0.0, 0, settings.sampled ? 1.0 : 0.0, 1.0, Set.of());
                configure(op, settings, target, predictor, draft);
                return read(Nd4j.getExecutioner().exec(op), settings.drafter != null);
            }
        } finally {
            close(draft);
            close(predictor);
            close(target);
        }
    }

    private static void configure(AutoregressiveDecode op, Settings settings, TargetPlan target,
                                  PredictorPlan predictor, DraftPlan draft) {
        if (settings.sampled) op.withSamplingPolicy(0.0, 0.0, 0.0, 0, 0, settings.seed);
        if (settings.xtcProbability > 0.0) op.withTypicalPAndXtc(1.0, settings.xtcProbability, 0.1);
        if (settings.drafter == null) return;
        op.withDecodePolicy(settings.sampled ? AutoregressiveDecode.DECODE_STRATEGY_SAMPLE
                        : AutoregressiveDecode.DECODE_STRATEGY_SPECULATIVE,
                1, target.width, 1, 1, -1, 1, 1.0, 0.0, 0);
        int depth = settings.drafter.depth;
        switch (settings.drafter) {
            case NGRAM:
                op.withSpeculativeDecoding(depth, AutoregressiveDecode.SPECULATOR_TYPE_NGRAM)
                        .withActualSequenceLengthExtIdx(target.ext("actual_length"));
                break;
            case MTP: {
                DynamicShapePlanExecutor p = predictor.executor;
                op.withSpeculativeDecoding(depth, AutoregressiveDecode.SPECULATOR_TYPE_MTP)
                        .withActualSequenceLengthExtIdx(target.ext("actual_length"))
                        .withMtpPlan(predictor.input("ids"), predictor.input("carry"),
                                predictor.input("mask"), predictor.input("position"),
                                predictor.input("cache_position"),
                                new INDArray[]{predictor.input("key"), predictor.input("value")},
                                p.getNativePlanHandle(), p.getCachedOpContext(),
                                p.getCurrentPlan().getExternalInputKeys().length, predictor.outputs.size(),
                                predictor.ext("ids"), predictor.ext("carry"), predictor.ext("mask"),
                                predictor.ext("position"), predictor.ext("cache_position"),
                                new int[]{predictor.ext("key"), predictor.ext("value")},
                                predictor.out("logits"), predictor.out("hidden"), target.out("hidden"));
                break;
            }
            case DRAFT: {
                DynamicShapePlanExecutor d = draft.executor;
                op.withSpeculativeDecoding(depth, AutoregressiveDecode.SPECULATOR_TYPE_DRAFT)
                        .withActualSequenceLengthExtIdx(target.ext("actual_length"))
                        .withDraftPlan(d.getNativePlanHandle(), d.getCachedOpContext(),
                                d.getCurrentPlan().getExternalInputKeys().length, draft.outputs.size(),
                                draft.ext("ids"), -1, draft.ext("mask"), draft.ext("position"),
                                draft.ext("cache_position"), -1, -1, draft.out("logits"),
                                new int[]{draft.ext("key"), draft.ext("value")});
                break;
            }
            default:
                throw new IllegalArgumentException("unknown drafter " + settings.drafter);
        }
    }

    private static Run read(INDArray[] result, boolean speculative) {
        try {
            int count = Math.toIntExact(result[1].getLong(0));
            long[] tokens = new long[count];
            for (int i = 0; i < count; i++) tokens[i] = result[0].getLong(i);
            if (!speculative) return new Run(tokens, 0, 0, 0);
            return new Run(tokens, (long) result[2].getFloat(7), (long) result[2].getFloat(8),
                    (long) result[2].getFloat(9));
        } finally {
            for (INDArray array : result) array.close();
        }
    }

    private static void close(TinyPlan plan) {
        if (plan != null) plan.close();
    }

    // ---------------------------------------------------------------------------------------
    // Plans
    // ---------------------------------------------------------------------------------------

    /** Placeholder / index bookkeeping shared by the tiny plans. */
    private abstract static class TinyPlan implements AutoCloseable {
        final SameDiff graph = SameDiff.create();
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        final List<String> outputs = new ArrayList<>();
        DynamicShapePlanExecutor executor;

        SDVariable placeholder(String name, INDArray value) {
            inputs.put(name, value);
            return graph.placeHolder(name, value.dataType(), value.shape());
        }

        void output(SDVariable value) {
            outputs.add(value.name());
        }

        INDArray input(String name) {
            return inputs.get(name);
        }

        int ext(String name) {
            int index = executor.findExternalInputIndex(name);
            assertTrue(index >= 0, "missing input " + name);
            return index;
        }

        int out(String name) {
            int index = executor.findOutputIndex(name);
            assertTrue(index >= 0, "missing output " + name);
            return index;
        }

        void compile() {
            graph.setDspAutoCompileEnabled(true);
            graph.setDspNativeAutoCompileEnabled(true);
            for (int i = 0; i < 8; i++) graph.output(inputs, outputs.toArray(new String[0]));
            executor = graph.getOrCreateSession().getDynamicShapePlanExecutor();
            assertNotNull(executor);
            assertNotNull(executor.getNativePlanHandle());
            assertFalse(executor.getNativePlanHandle().isNull());
        }

        @Override
        public void close() {
            graph.close();
        }
    }

    /**
     * The target: a window of {@code width} token ids (the first is the start token) whose logits row r is the
     * table row of the id at window position r. Width 1 is the scalar loop's plan.
     */
    private static final class TargetPlan extends TinyPlan {
        final int width;

        TargetPlan(float[][] table, int width, int cache, int startToken) {
            this.width = width;
            SDVariable ids = placeholder("ids", Nd4j.valueArrayOf(new long[]{1, width}, startToken, DataType.INT64));
            INDArray mask = Nd4j.valueArrayOf(new long[]{1, 1, width, cache}, -Float.MAX_VALUE, DataType.FLOAT);
            for (int row = 0; row < width; row++) {
                for (int k = 0; k < BASE_POSITION; k++) mask.putScalar(new long[]{0, 0, row, k}, 0);
            }
            output(placeholder("mask", mask).add("mask_echo", 1));
            output(placeholder("position", Nd4j.valueArrayOf(new long[]{1}, BASE_POSITION, DataType.INT64))
                    .add("position_echo", 1));
            output(placeholder("cache_position", Nd4j.valueArrayOf(new long[]{1}, BASE_POSITION, DataType.INT64))
                    .add("cache_echo", 1));
            output(placeholder("actual_length", Nd4j.ones(DataType.INT64, 1)).add("len_echo", 1));
            SDVariable rows = graph.constant(Nd4j.createFromArray(table));
            output(graph.gather("logits", rows, ids, 0));
            // Token-dependent hidden for the predictor's carry publication.
            output(graph.reshape("hidden", ids.castTo(DataType.FLOAT).mul(11).reshape(1, width, 1), 1, width, 1));
            compile();
        }
    }

    /** The bundled MTP predictor: BSHD KV layout, logits row = the table row of the token it consumes. */
    private static final class PredictorPlan extends TinyPlan {
        PredictorPlan(float[][] table, int cache) {
            SDVariable ids = placeholder("ids", Nd4j.ones(DataType.INT64, 1, 1));
            SDVariable carry = placeholder("carry", Nd4j.valueArrayOf(new long[]{1, 1, 1}, 5, DataType.FLOAT));
            SDVariable mask = placeholder("mask",
                    Nd4j.valueArrayOf(new long[]{1, 1, 1, cache}, -Float.MAX_VALUE, DataType.FLOAT));
            output(placeholder("position", Nd4j.zeros(DataType.INT64, 1)).add("position_echo", 1));
            SDVariable position = placeholder("cache_position", Nd4j.zeros(DataType.INT64, 1));
            SDVariable key = placeholder("key", Nd4j.zeros(DataType.FLOAT, 1, cache, 1, 1));
            SDVariable value = placeholder("value", Nd4j.zeros(DataType.FLOAT, 1, cache, 1, 1));
            SDVariable tokenF = ids.reshape(1, 1, 1, 1).castTo(DataType.FLOAT);
            SDVariable k = carry.reshape(1, 1, 1, 1).mul(100).add(tokenF);
            SDVariable v = k.add(0.5);
            output(graph.nn().dotProductAttentionV2("attention", k, v, k, null, null,
                    key, value, position, mask, 0.0, 0.0, false, false));
            output(carry.add("hidden", 1));
            output(graph.gather("logits", graph.constant(Nd4j.createFromArray(table)), ids, 0));
            compile();
        }
    }

    /**
     * The draft model: its own in-graph-KV plan (token id, position, cache position, additive mask, rank-4
     * caches) that embeds the token it consumes through the table gather; nothing but the plan is handed to the
     * op.
     */
    private static final class DraftPlan extends TinyPlan {
        DraftPlan(float[][] table, int cache) {
            SDVariable ids = placeholder("ids", Nd4j.ones(DataType.INT64, 1, 1));
            SDVariable mask = placeholder("mask",
                    Nd4j.valueArrayOf(new long[]{1, 1, 1, cache}, -Float.MAX_VALUE, DataType.FLOAT));
            output(placeholder("position", Nd4j.zeros(DataType.INT64, 1)).add("position_echo", 1));
            SDVariable position = placeholder("cache_position", Nd4j.zeros(DataType.INT64, 1));
            SDVariable key = placeholder("key", Nd4j.zeros(DataType.FLOAT, 1, cache, 1, 1));
            SDVariable value = placeholder("value", Nd4j.zeros(DataType.FLOAT, 1, cache, 1, 1));
            SDVariable k = ids.reshape(1, 1, 1, 1).castTo(DataType.FLOAT);
            SDVariable v = k.add(0.5);
            output(graph.nn().dotProductAttentionV2("attention", k, v, k, null, null,
                    key, value, position, mask, 0.0, 0.0, false, false));
            output(graph.gather("logits", graph.constant(Nd4j.createFromArray(table)), ids, 0));
            compile();
        }
    }

    /** A decoder graph with the placeholders and outputs a draft decoder contract inspects; it is never run. */
    private static final class ToyDecoder {
        private final SameDiff graph = SameDiff.create();
        private final List<String> outputs = new ArrayList<>();
        private SDVariable source;

        ToyDecoder tokenIds() {
            source = graph.placeHolder("input_ids", DataType.INT64, 1, 1);
            return this;
        }

        ToyDecoder embeddings() {
            source = graph.placeHolder("inputs_embeds", DataType.FLOAT, 1, 1, 4);
            return this;
        }

        ToyDecoder kvLayer(int layer, boolean key, boolean value) {
            if (key) graph.placeHolder("past_key_values." + layer + ".key", DataType.FLOAT, 1, 8, 1, 1);
            if (value) graph.placeHolder("past_key_values." + layer + ".value", DataType.FLOAT, 1, 8, 1, 1);
            return this;
        }

        ToyDecoder placeholder(String name, DataType type, long... shape) {
            graph.placeHolder(name, type, shape);
            return this;
        }

        /** A graph output named {@code name}, computed from the token-id (or embeddings) input. */
        ToyDecoder output(String name) {
            source.castTo(DataType.FLOAT).add(name, 0.0);
            outputs.add(name);
            return this;
        }

        /** A graph output {@code name} produced by an op that consumes the placeholder {@code stateInput}. */
        ToyDecoder stateOutput(String stateInput, String name) {
            graph.getVariable(stateInput).add(name, 1.0);
            outputs.add(name);
            return this;
        }

        SameDiff build() {
            graph.setOutputs(outputs);
            return graph;
        }
    }
}
