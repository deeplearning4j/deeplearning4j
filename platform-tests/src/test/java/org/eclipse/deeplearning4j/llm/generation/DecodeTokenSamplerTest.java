/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */
package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintMasker;
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintPieceTable;
import org.eclipse.deeplearning4j.llm.generation.constraint.TextConstraint;
import org.eclipse.deeplearning4j.llm.generation.constraint.TokenMask;
import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.generation.sampling.StopTokenSuppression;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.eclipse.deeplearning4j.nd4j.diagnostics.HostReadCounter;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.IntFunction;

import static org.junit.jupiter.api.Assertions.*;

/**
 * {@link DecodeTokenSampler} driven directly - logits row, sampling config, history and grammar
 * state in, token id out, no model.
 *
 * <p>Covers the device-masked constrained decode: greedy and sampled picks against the host
 * masked-copy reference (FLOAT / HALF / BFLOAT16), the exact-decode rejection re-pick (one mask
 * word rewritten on the device), both no-candidate terminals (empty mask, and allowed columns all
 * masked on the device: {@code token_sample} returns {@code V}), NaN / +inf columns, the stop
 * floor and the prefetch / diagnostics paths.</p>
 *
 * <p>"No full-row host read" is proven with the DataBuffer-level {@link HostReadCounter} - the
 * one host-read mechanism, ticked where a device-to-host copy actually happens - watching reads
 * of at least one row width ({@code V} elements) while the sampler runs. A transfer moves a
 * whole buffer, so even a one-element {@code getDouble} on the row counts. The CPU backend has
 * no device copy and records no read. The masker side is proven by a {@link ConstraintMasker}
 * subclass that records the candidate list it receives: only the device-ranked
 * {@code candidateLimit(V)} ids, never logits.</p>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class DecodeTokenSamplerTest extends BaseNd4jTestWithBackends {

    @BeforeEach
    public void watchRowWideReads() {
        HostReadCounter.watchReadsOfAtLeast(V);
    }

    @AfterEach
    public void stopWatchingRowWideReads() {
        HostReadCounter.stopWatchingWideReads();
    }

    /** Ids 0..38 decode to one character each; id 39 is the end-of-sequence token. */
    private static final String ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789{}:";
    private static final int EOS = ALPHABET.length();
    private static final int V = EOS + 1;
    private static final String EOS_PIECE = "</s>";
    private static final Set<Integer> STOPS = Collections.singleton(EOS);

    /** 'b'=1, 'x'=23, '7'=33, '{'=36 - two allowed ids in mask word 0, two in word 1. */
    private static final String ALLOWED = "bx7{";
    private static final int B = 1;
    private static final int X = 23;
    private static final int SEVEN = 33;
    private static final int BRACE = 36;
    private static final int Q = 16;

    private static final DataType[] DTYPES = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    @Override
    public char ordering() {
        return 'c';
    }

    // ---------------------------------------------------------------------------------------------
    // Fixtures
    // ---------------------------------------------------------------------------------------------

    /** Character-level tokenizer over {@link #ALPHABET} plus the EOS id. */
    private static final class CharTokenizer implements Tokenizer {
        private final Map<String, Integer> vocab = new HashMap<>();

        CharTokenizer() {
            for (int id = 0; id < V; id++) {
                vocab.put(piece(id), id);
            }
        }

        private static String piece(int id) {
            if (id == EOS) {
                return EOS_PIECE;
            }
            return id >= 0 && id < ALPHABET.length() ? String.valueOf(ALPHABET.charAt(id)) : "";
        }

        @Override
        public Encoding encode(String text, boolean addSpecialTokens) {
            int[] ids = text.chars().map(c -> ALPHABET.indexOf(c)).filter(id -> id >= 0).toArray();
            return Encoding.builder().ids(ids).attentionMask(new int[ids.length]).build();
        }

        @Override
        public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
            List<Encoding> result = new ArrayList<>();
            texts.forEach(text -> result.add(encode(text, addSpecialTokens)));
            return result;
        }

        @Override
        public String decode(int[] ids, boolean skipSpecialTokens) {
            StringBuilder text = new StringBuilder();
            Arrays.stream(ids)
                    .filter(id -> !(skipSpecialTokens && id == EOS))
                    .forEach(id -> text.append(piece(id)));
            return text.toString();
        }

        @Override
        public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
            List<String> result = new ArrayList<>();
            idsBatch.forEach(ids -> result.add(decode(ids, skipSpecialTokens)));
            return result;
        }

        @Override public int getVocabSize() { return V; }
        @Override public Integer getTokenId(String token) { return vocab.get(token); }
        @Override public String getToken(int id) { return piece(id); }
        @Override public Map<String, Integer> getVocab() { return vocab; }
        @Override public int getPadTokenId() { return -1; }
        @Override public int getBosTokenId() { return -1; }
        @Override public int getEosTokenId() { return EOS; }
        @Override public int getUnkTokenId() { return -1; }
        @Override public boolean isValid() { return true; }
        @Override public void close() { }
    }

    /** Text of {@code minLength..maxLength} characters drawn from {@code allowed}. */
    private static final class CharSetConstraint implements TextConstraint {
        private final String allowed;
        private final int minLength;
        private final int maxLength;

        CharSetConstraint(String allowed, int minLength, int maxLength) {
            this.allowed = allowed;
            this.minLength = minLength;
            this.maxLength = maxLength;
        }

        @Override
        public boolean canExtend(String currentText, String piece) {
            String text = currentText + piece;
            return text.length() <= maxLength && onlyAllowed(text);
        }

        @Override
        public boolean isAccepting(String currentText) {
            return currentText.length() >= minLength && currentText.length() <= maxLength
                    && onlyAllowed(currentText);
        }

        @Override
        public TextConstraint reset() {
            return this;
        }

        @Override
        public String type() {
            return "char_set";
        }

        private boolean onlyAllowed(String text) {
            return text.chars().allMatch(c -> allowed.indexOf(c) >= 0);
        }
    }

    /**
     * Records the candidate list the sampler hands to the mask builder, and optionally makes the
     * exact decode reject chosen candidates at ACCEPT time (after the mask was built), forcing the
     * sampler's exclusion re-pick.
     */
    private static final class RecordingMasker extends ConstraintMasker {
        final List<int[]> rankedCalls = new ArrayList<>();
        final Set<String> rejectAtAccept = new HashSet<>();
        int rejections;
        private boolean building;

        RecordingMasker(TextConstraint constraint, int evalTopK) {
            super(constraint, evalTopK);
        }

        @Override
        public TokenMask allowedTokensByDecodedCandidate(int vocabSize, int[] rankedCandidates,
                                                         Set<Integer> stopTokenIds, Set<Integer> specialTokenIds,
                                                         IntFunction<String> idToPiece,
                                                         IntFunction<String> idToDecodedCandidate,
                                                         List<String> specialPieces) {
            rankedCalls.add(rankedCandidates.clone());
            building = true;
            try {
                return super.allowedTokensByDecodedCandidate(vocabSize, rankedCandidates, stopTokenIds,
                        specialTokenIds, idToPiece, idToDecodedCandidate, specialPieces);
            } finally {
                building = false;
            }
        }

        @Override
        public boolean allowsDecodedText(String decodedText, List<String> specialPieces) {
            if (!building && rejectAtAccept.contains(decodedText)) {
                rejections++;
                return false;
            }
            return super.allowsDecodedText(decodedText, specialPieces);
        }

        int[] lastRanked() {
            assertFalse(rankedCalls.isEmpty(), "the mask builder was never called");
            return rankedCalls.get(rankedCalls.size() - 1);
        }
    }

    /**
     * The host reads of a buffer at least one row wide ({@link HostReadCounter} wide reads,
     * watched at {@code V}) performed while a {@link ProbedSampler} ran.
     */
    private static final class RowReadProbe {
        long reads;
    }

    /** A sampler whose every call adds its row-wide host reads to a probe. */
    private static final class ProbedSampler {
        private final DecodeTokenSampler sampler;
        private final RowReadProbe probe;

        ProbedSampler(DecodeTokenSampler sampler, RowReadProbe probe) {
            this.sampler = sampler;
            this.probe = probe;
        }

        int sample(INDArray row, SamplingConfig sampling, List<Integer> generatedSoFar, Random rng,
                   ConstraintMasker masker, Tokenizer tokenizer, Set<Integer> stopTokenIds,
                   StopTokenSuppression stops) {
            HostReadCounter.Snapshot before = HostReadCounter.snapshot();
            try {
                return sampler.sample(row, sampling, generatedSoFar, rng, masker, tokenizer, stopTokenIds, stops);
            } finally {
                probe.reads += HostReadCounter.snapshot().since(before).getWideReads();
            }
        }

        ConstraintPieceTable pieceTable(Tokenizer tokenizer, int vocabSize) {
            return sampler.pieceTable(tokenizer, vocabSize);
        }
    }

    private static ProbedSampler sampler(RowReadProbe reader, boolean prefetch,
                                         ConstraintCandidateDiagnostics diagnostics) {
        return new ProbedSampler(DecodeTokenSampler.builder()
                .prefetchNextState(prefetch)
                .diagnostics(diagnostics != null ? diagnostics
                        : ConstraintCandidateDiagnostics.configuredForTest(false, 10, "", 1, 64))
                .build(), reader);
    }

    /**
     * The base row: EOS highest (10), then disallowed 'a' (9) and 'f' (8), then the allowed
     * '7' (7), '{' (6.5), 'b' (6), 'x' (1); every other column -4. All values are exact in HALF
     * and BFLOAT16.
     */
    private static float[] baseLogits() {
        float[] row = new float[V];
        Arrays.fill(row, -4.0f);
        row[EOS] = 10.0f;
        row[0] = 9.0f;
        row[5] = 8.0f;
        row[SEVEN] = 7.0f;
        row[BRACE] = 6.5f;
        row[B] = 6.0f;
        row[X] = 1.0f;
        return row;
    }

    private static INDArray row(float[] values, DataType dtype) {
        INDArray result = Nd4j.createFromArray(values.clone()).castTo(dtype);
        // Even FLOAT must be device-written before the measured sampler call.
        // A host-current fixture otherwise hides a full-row read from the
        // actual-transfer counter because no device-to-host copy is needed.
        result.addi(0.0);
        return result;
    }

    /** {@code values} with every column outside {@code allowed} at the dtype mask sentinel. */
    private static INDArray hostMaskedCopy(float[] values, DataType dtype, int... allowed) {
        float[] masked = new float[values.length];
        Arrays.fill(masked, (float) SampledTokenContract.maskSentinel(dtype));
        Arrays.stream(allowed).forEach(id -> masked[id] = values[id]);
        return Nd4j.createFromArray(masked).castTo(dtype);
    }

    private static int sample(ProbedSampler sampler, INDArray row, SamplingConfig config,
                              List<Integer> history, long seed, ConstraintMasker masker,
                              StopTokenSuppression stops) {
        return sampler.sample(row, config, history, new Random(seed), masker, new CharTokenizer(), STOPS, stops);
    }

    private static ConstraintMasker oneCharMasker(int evalTopK) {
        return new RecordingMasker(new CharSetConstraint(ALLOWED, 1, 1), evalTopK);
    }

    private static void assertNoCandidateTerminal(Throwable thrown, String context) {
        assertTrue(thrown instanceof SampledTokenContract.NoValidCandidateException,
                context + ": expected the no-candidate terminal, got " + thrown);
        assertTrue(thrown.getMessage().contains("Every logit in the row is masked"),
                context + ": wrong terminal text: " + thrown.getMessage());
        assertEquals(V, ((SampledTokenContract.NoValidCandidateException) thrown).getVocabSize());
    }

    // ---------------------------------------------------------------------------------------------
    // Constrained greedy
    // ---------------------------------------------------------------------------------------------

    /**
     * Strategy A (evalTopK 5: the ranked candidates hold allowed ids) and strategy B (evalTopK 3:
     * no ranked candidate allowed, the mask widens to every allowed token) both pick the highest
     * allowed logit; the masker receives exactly the device ranking, never more than
     * candidateLimit(V) ids; nothing reads the row on the host.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void constrainedGreedyPicksHighestAllowedToken(Nd4jBackend backend) {
        int[][] expectedRanks = {
                {EOS, 0, 5, SEVEN, BRACE},
                {EOS, 0, 5}
        };
        int[] evalTopKs = {5, 3};
        for (DataType dtype : DTYPES) {
            for (int c = 0; c < evalTopKs.length; c++) {
                RowReadProbe reader = new RowReadProbe();
                RecordingMasker masker = new RecordingMasker(new CharSetConstraint(ALLOWED, 1, 1), evalTopKs[c]);
                try (INDArray logits = row(baseLogits(), dtype)) {
                    int token = sample(sampler(reader, false, null), logits, SamplingConfig.greedy(),
                            Collections.emptyList(), 1L, masker, null);
                    String context = dtype + " evalTopK=" + evalTopKs[c];
                    assertEquals(SEVEN, token, context + ": highest allowed logit");
                    assertEquals("7", masker.getEmittedText(), context);
                    assertEquals(1, masker.rankedCalls.size(), context + ": one mask build per step");
                    assertTrue(masker.lastRanked().length <= masker.candidateLimit(V),
                            context + ": the masker must receive at most candidateLimit(V) ids");
                    assertArrayEquals(expectedRanks[c], masker.lastRanked(),
                            context + ": the masker must receive the device ranking (value desc, ties to lower id)");
                    assertEquals(0, reader.reads, context + ": a constrained greedy step must not read the row");
                    assertEquals(baseLogits()[SEVEN], logits.getFloat(SEVEN), 0.0f,
                            context + ": the input row must never be modified");
                }
            }
        }
    }

    /**
     * The exact decode rejects the best allowed candidate at accept time: the sampler clears its
     * bit, rewrites that ONE device mask word (ids 33 and 36 share word 1) and picks the next.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void rejectedCandidateIsExcludedAndRepicked(Nd4jBackend backend) {
        for (DataType dtype : DTYPES) {
            for (int evalTopK : new int[]{5, 3}) {
                RowReadProbe reader = new RowReadProbe();
                RecordingMasker masker = new RecordingMasker(new CharSetConstraint(ALLOWED, 1, 1), evalTopK);
                masker.rejectAtAccept.add("7");
                try (INDArray logits = row(baseLogits(), dtype)) {
                    int token = sample(sampler(reader, false, null), logits, SamplingConfig.greedy(),
                            Collections.emptyList(), 1L, masker, null);
                    String context = dtype + " evalTopK=" + evalTopK;
                    assertEquals(BRACE, token, context + ": the next allowed candidate after the rejection");
                    assertEquals(1, masker.rejections, context);
                    assertEquals(1, masker.rankedCalls.size(), context + ": the re-pick reuses the step's mask");
                    assertEquals(0, reader.reads, context);
                }
            }
        }
    }

    /** Sampled re-pick: rejected '7' is never returned again; every draw is an allowed id. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sampledRejectionRedrawsOnlyRemainingCandidates(Nd4jBackend backend) {
        for (DataType dtype : DTYPES) {
            RowReadProbe reader = new RowReadProbe();
            ProbedSampler sampler = sampler(reader, false, null);
            try (INDArray logits = row(baseLogits(), dtype)) {
                for (long seed = 0; seed < 24; seed++) {
                    RecordingMasker masker = new RecordingMasker(new CharSetConstraint(ALLOWED, 1, 1), 5);
                    masker.rejectAtAccept.add("7");
                    int token = sample(sampler, logits, SamplingConfig.sample(1.0, 0, 1.0),
                            Collections.emptyList(), seed, masker, null);
                    assertEquals(BRACE, token, dtype + " seed " + seed + ": only '{' remains allowed");
                }
            }
            assertEquals(0, reader.reads, dtype.toString());
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Constrained sampling
    // ---------------------------------------------------------------------------------------------

    /**
     * Sampled picks are allowed ids only and EQUAL the native chain over the host-masked copy with
     * the same seed - for the plain pick (mask on token_sample) and with each filter stage (mask on
     * the first filter launch).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void constrainedSampledPicksMatchHostMaskedCopy(Nd4jBackend backend) {
        SamplingConfig plain = SamplingConfig.sample(1.0, 0, 1.0);
        SamplingConfig[] configs = {
                plain,
                SamplingConfig.sample(0.7, 2, 0.95),
                plain.toBuilder().minP(0.01).build(),
                plain.toBuilder().typicalP(0.99).build(),
                plain.toBuilder().xtcProbability(1.0).xtcThreshold(0.05).build()
        };
        for (DataType dtype : DTYPES) {
            RowReadProbe reader = new RowReadProbe();
            ProbedSampler sampler = sampler(reader, false, null);
            try (INDArray logits = row(baseLogits(), dtype);
                 INDArray masked = hostMaskedCopy(baseLogits(), dtype, SEVEN, BRACE)) {
                for (int c = 0; c < configs.length; c++) {
                    Set<Integer> seen = new HashSet<>();
                    for (long seed = 0; seed < 64; seed++) {
                        int token = sample(sampler, logits, configs[c], Collections.emptyList(), seed,
                                oneCharMasker(5), null);
                        long reference = SamplerUtils.sampleToken(masked, configs[c], new int[0],
                                SamplerUtils.nativeSeed(new Random(seed)));
                        String context = dtype + " config " + c + " seed " + seed;
                        assertTrue(token == SEVEN || token == BRACE, context + ": disallowed pick " + token);
                        assertEquals(reference, token, context + ": device mask != host masked copy");
                        seen.add(token);
                    }
                    if (c == 0) {
                        assertEquals(new HashSet<>(Arrays.asList(SEVEN, BRACE)), seen,
                                dtype + ": the plain pick must reach both allowed ids");
                    }
                }
            }
            assertEquals(0, reader.reads, dtype + ": constrained sampling must not read the row");
        }
    }

    // ---------------------------------------------------------------------------------------------
    // No-candidate terminals
    // ---------------------------------------------------------------------------------------------

    /** The constraint allows nothing: the empty mask is the terminal, nothing read from the device. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void emptyMaskIsNoCandidateTerminal(Nd4jBackend backend) {
        for (DataType dtype : DTYPES) {
            for (SamplingConfig config : new SamplingConfig[]{SamplingConfig.greedy(), SamplingConfig.sample(1.0, 0, 1.0)}) {
                RowReadProbe reader = new RowReadProbe();
                ConstraintMasker masker = new ConstraintMasker(new CharSetConstraint("", 1, 1), 5);
                try (INDArray logits = row(baseLogits(), dtype)) {
                    Throwable thrown = assertThrows(IllegalStateException.class,
                            () -> sample(sampler(reader, false, null), logits, config,
                                    Collections.emptyList(), 3L, masker, null));
                    String context = dtype + (config.isGreedy() ? " greedy" : " sampled");
                    assertNoCandidateTerminal(thrown, context);
                    assertTrue(thrown.getMessage().contains("Constraint rejected every candidate token"),
                            context + ": the constraint dead-end context is missing: " + thrown.getMessage());
                    assertEquals(0, reader.reads, context);
                }
            }
        }
    }

    /**
     * Every allowed column holds a masked value (-inf, or the HALF/BFLOAT16 finite sentinel): the
     * mask is non-empty, the device pick returns {@code V} and the sampler reports the
     * no-candidate terminal - nothing read from the device.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void allowedColumnsMaskedOnDeviceIsNoCandidateTerminal(Nd4jBackend backend) {
        for (DataType dtype : DTYPES) {
            float[] maskedValues = {Float.NEGATIVE_INFINITY, (float) SampledTokenContract.maskSentinel(dtype)};
            for (float maskedValue : maskedValues) {
                for (SamplingConfig config : new SamplingConfig[]{
                        SamplingConfig.greedy(), SamplingConfig.sample(1.0, 0, 1.0),
                        SamplingConfig.sample(1.0, 0, 1.0).toBuilder().minP(0.05).build()}) {
                    float[] values = baseLogits();
                    values[Q] = maskedValue;
                    RowReadProbe reader = new RowReadProbe();
                    RecordingMasker masker = new RecordingMasker(new CharSetConstraint("q", 1, 1), 3);
                    try (INDArray logits = row(values, dtype)) {
                        Throwable thrown = assertThrows(IllegalStateException.class,
                                () -> sample(sampler(reader, false, null), logits, config,
                                        Collections.emptyList(), 5L, masker, null));
                        String context = dtype + " allowed value " + maskedValue
                                + (config.isGreedy() ? " greedy" : " sampled");
                        assertNoCandidateTerminal(thrown, context);
                        assertEquals(0, reader.reads, context);
                    }
                }
            }
        }
    }

    /** Every allowed candidate is rejected at accept time: the re-pick loop ends in the terminal. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void rejectingEveryAllowedCandidateIsNoCandidateTerminal(Nd4jBackend backend) {
        for (DataType dtype : DTYPES) {
            for (SamplingConfig config : new SamplingConfig[]{SamplingConfig.greedy(), SamplingConfig.sample(1.0, 0, 1.0)}) {
                RowReadProbe reader = new RowReadProbe();
                RecordingMasker masker = new RecordingMasker(new CharSetConstraint(ALLOWED, 1, 1), 5);
                masker.rejectAtAccept.addAll(Arrays.asList("7", "{"));
                try (INDArray logits = row(baseLogits(), dtype)) {
                    Throwable thrown = assertThrows(IllegalStateException.class,
                            () -> sample(sampler(reader, false, null), logits, config,
                                    Collections.emptyList(), 9L, masker, null));
                    String context = dtype + (config.isGreedy() ? " greedy" : " sampled");
                    assertNoCandidateTerminal(thrown, context);
                    assertEquals(2, masker.rejections, context);
                    assertEquals(0, reader.reads, context);
                }
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Non-finite columns
    // ---------------------------------------------------------------------------------------------

    /** A NaN column is never a candidate - not in the ranking, never picked, even when allowed. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void nanColumnIsNeverChosen(Nd4jBackend backend) {
        for (DataType dtype : DTYPES) {
            float[] values = baseLogits();
            values[SEVEN] = Float.NaN;
            for (int evalTopK : new int[]{5, 3}) {
                RowReadProbe reader = new RowReadProbe();
                ProbedSampler sampler = sampler(reader, false, null);
                try (INDArray logits = row(values, dtype)) {
                    RecordingMasker greedyMasker = new RecordingMasker(new CharSetConstraint(ALLOWED, 1, 1), evalTopK);
                    int greedy = sample(sampler, logits, SamplingConfig.greedy(), Collections.emptyList(), 1L,
                            greedyMasker, null);
                    String context = dtype + " evalTopK=" + evalTopK;
                    assertEquals(BRACE, greedy, context);
                    assertFalse(Arrays.stream(greedyMasker.lastRanked()).anyMatch(id -> id == SEVEN),
                            context + ": a NaN column must not be ranked");
                    for (long seed = 0; seed < 32; seed++) {
                        int token = sample(sampler, logits, SamplingConfig.sample(1.0, 0, 1.0),
                                Collections.emptyList(), seed,
                                new RecordingMasker(new CharSetConstraint(ALLOWED, 1, 1), evalTopK), null);
                        assertNotEquals(SEVEN, token, context + " seed " + seed + ": NaN column picked");
                        assertTrue(token == B || token == X || token == BRACE, context + ": disallowed " + token);
                    }
                }
                assertEquals(0, reader.reads, context(dtype, evalTopK));
            }
        }
    }

    /**
     * An ALLOWED +inf column is the constraint dead end (a broken forward pass at a constraint
     * state); a DISALLOWED +inf column is simply masked.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void positiveInfinityColumns(Nd4jBackend backend) {
        for (DataType dtype : DTYPES) {
            float[] allowedInf = baseLogits();
            allowedInf[BRACE] = Float.POSITIVE_INFINITY;
            RowReadProbe reader = new RowReadProbe();
            try (INDArray logits = row(allowedInf, dtype)) {
                Throwable thrown = assertThrows(IllegalStateException.class,
                        () -> sample(sampler(reader, false, null), logits, SamplingConfig.greedy(),
                                Collections.emptyList(), 1L, oneCharMasker(5), null));
                assertFalse(thrown instanceof SampledTokenContract.NoValidCandidateException,
                        dtype + ": an allowed +inf is the dead end, not the no-candidate terminal");
                assertTrue(thrown.getMessage().contains("Constraint rejected every candidate token"),
                        dtype + ": " + thrown.getMessage());
            }

            float[] disallowedInf = baseLogits();
            disallowedInf[0] = Float.POSITIVE_INFINITY;
            try (INDArray logits = row(disallowedInf, dtype)) {
                int token = sample(sampler(reader, false, null), logits, SamplingConfig.greedy(),
                        Collections.emptyList(), 1L, oneCharMasker(5), null);
                assertEquals(SEVEN, token, dtype + ": a disallowed +inf column is masked");
            }
            assertEquals(0, reader.reads, dtype.toString());
        }
    }

    /** A row with no finite value is a terminal: its diagnostics are the only path that reads the row. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void noFiniteLogitIsTerminalWithOneRowRead(Nd4jBackend backend) {
        for (DataType dtype : DTYPES) {
            float[] values = new float[V];
            Arrays.fill(values, Float.NEGATIVE_INFINITY);
            values[3] = Float.NaN;
            RowReadProbe reader = new RowReadProbe();
            try (INDArray logits = row(values, dtype)) {
                Throwable thrown = assertThrows(IllegalStateException.class,
                        () -> sample(sampler(reader, false, null), logits, SamplingConfig.greedy(),
                                Collections.emptyList(), 1L, oneCharMasker(5), null));
                assertTrue(thrown.getMessage().contains("Model produced no finite logits"),
                        dtype + ": " + thrown.getMessage());
                assertTrue(thrown.getMessage().contains("nan=1"), dtype + ": " + thrown.getMessage());
            }
            if (Nd4j.getEnvironment().isCPU()) {
                assertEquals(0, reader.reads, dtype + ": the CPU backend has no device copy to read");
            } else {
                // The terminal's diagnostics read the row (and the widening ranking reads a
                // row-wide top-k): only this failure path ever moves a whole row.
                assertTrue(reader.reads >= 1, dtype + ": the terminal's diagnostics must read the row");
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Stop floor, prefetch, diagnostics, unconstrained
    // ---------------------------------------------------------------------------------------------

    /**
     * The constraint accepts the empty text, so EOS (the row maximum) is allowed - unless the
     * min-new-tokens floor suppresses it, which rides on the row copy.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stopFloorSuppressesAllowedTerminal(Nd4jBackend backend) {
        for (DataType dtype : DTYPES) {
            RowReadProbe reader = new RowReadProbe();
            ProbedSampler sampler = sampler(reader, false, null);
            try (INDArray logits = row(baseLogits(), dtype)) {
                int free = sample(sampler, logits, SamplingConfig.greedy(), Collections.emptyList(), 1L,
                        new ConstraintMasker(new CharSetConstraint(ALLOWED, 0, 2), 5), null);
                assertEquals(EOS, free, dtype + ": an accepting constraint allows EOS");
                int floored = sample(sampler, logits, SamplingConfig.greedy(), Collections.emptyList(), 1L,
                        new ConstraintMasker(new CharSetConstraint(ALLOWED, 0, 2), 5),
                        StopTokenSuppression.of(1, 0, EOS));
                assertEquals(SEVEN, floored, dtype + ": the floor masks EOS");
                for (long seed = 0; seed < 16; seed++) {
                    int token = sample(sampler, logits, SamplingConfig.sample(1.0, 0, 1.0), Collections.emptyList(),
                            seed, new ConstraintMasker(new CharSetConstraint(ALLOWED, 0, 2), 5),
                            StopTokenSuppression.of(1, 0, EOS));
                    assertNotEquals(EOS, token, dtype + " seed " + seed + ": the floor masks EOS when sampling");
                }
            }
            assertEquals(0, reader.reads, dtype.toString());
        }
    }

    /**
     * Two constrained steps with the next-state prefetch on and the candidate diagnostics
     * recording: same tokens as without either, still no full-row read.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void prefetchAndDiagnosticsKeepPicksAndReadNoRow(Nd4jBackend backend) {
        for (DataType dtype : DTYPES) {
            RowReadProbe plainReader = new RowReadProbe();
            RowReadProbe tracedReader = new RowReadProbe();
            ConstraintCandidateDiagnostics diagnostics =
                    ConstraintCandidateDiagnostics.configuredForTest(true, 4, "", 1, 64);
            assertTrue(diagnostics.wouldCapture(""), "fixture: diagnostics must be recording");
            ProbedSampler plain = sampler(plainReader, false, null);
            ProbedSampler traced = sampler(tracedReader, true, diagnostics);
            ConstraintMasker plainMasker = new ConstraintMasker(new CharSetConstraint(ALLOWED, 2, 2), 5);
            ConstraintMasker tracedMasker = new ConstraintMasker(new CharSetConstraint(ALLOWED, 2, 2), 5);
            List<Integer> plainHistory = new ArrayList<>();
            List<Integer> tracedHistory = new ArrayList<>();
            try (INDArray logits = row(baseLogits(), dtype)) {
                for (int step = 0; step < 2; step++) {
                    plainHistory.add(sample(plain, logits, SamplingConfig.greedy(), plainHistory, 1L, plainMasker, null));
                    tracedHistory.add(sample(traced, logits, SamplingConfig.greedy(), tracedHistory, 1L, tracedMasker, null));
                }
            }
            assertEquals(Arrays.asList(SEVEN, SEVEN), plainHistory, dtype.toString());
            assertEquals(plainHistory, tracedHistory, dtype + ": prefetch / diagnostics changed the picks");
            assertEquals("77", tracedMasker.getEmittedText(), dtype.toString());
            assertTrue(tracedMasker.isComplete(), dtype.toString());
            assertFalse(diagnostics.wouldCapture(""), dtype + ": the diagnostics event was recorded");
            assertEquals(0, plainReader.reads, dtype.toString());
            assertEquals(0, tracedReader.reads, dtype + ": diagnostics rank on the device, never read the row");
        }
    }

    /** Unconstrained picks equal the shared native chain and read no row. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void unconstrainedMatchesNativeChain(Nd4jBackend backend) {
        SamplingConfig[] sampledConfigs = {
                SamplingConfig.sample(1.0, 0, 1.0),
                SamplingConfig.sample(0.8, 3, 0.9),
                SamplingConfig.sample(1.0, 0, 1.0).toBuilder().minP(0.02).typicalP(0.97).build()
        };
        for (DataType dtype : DTYPES) {
            RowReadProbe reader = new RowReadProbe();
            ProbedSampler sampler = sampler(reader, false, null);
            try (INDArray logits = row(baseLogits(), dtype)) {
                int greedy = sampler.sample(logits, SamplingConfig.greedy(), Collections.emptyList(),
                        new Random(1), null, null, null, null);
                assertEquals(SamplerUtils.greedyToken(logits), greedy, dtype.toString());
                assertEquals(EOS, greedy, dtype.toString());
                for (SamplingConfig config : sampledConfigs) {
                    for (long seed = 0; seed < 16; seed++) {
                        int token = sampler.sample(logits, config, Collections.emptyList(), new Random(seed),
                                null, null, null, null);
                        long reference = SamplerUtils.sampleToken(logits, config, new int[0],
                                SamplerUtils.nativeSeed(new Random(seed)));
                        assertEquals(reference, token, dtype + " seed " + seed);
                    }
                }
            }
            assertEquals(0, reader.reads, dtype + ": an unconstrained step must not read the row");
        }
    }

    /**
     * Large-vocab (>= 2048) unconstrained sampled decode exercises the 2-stage 64-WG parallel
     * select_part + select_merge path (including non-multiple-of-64 vocab, min-p sparse < topK,
     * repetition/frequency/presence penalties, single-slice >256 tie overflow beaten by another
     * slice, global >256 tie overflow fallback, and all-masked no-candidate).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void largeVocabTwoStageSampledMatchesNativeChain(Nd4jBackend backend) {
        final int[] vocabs = {4099, 32768};
        final DataType[] dtypes = {DataType.FLOAT, DataType.HALF};
        final List<Integer> history = Arrays.asList(7, 42, 42, 1024, 3001, 4098);
        final int[] historyArr = history.stream().mapToInt(Integer::intValue).toArray();
        SamplingConfig[] configs = {
                SamplingConfig.sample(0.7, 20, 0.9),
                SamplingConfig.sample(0.8, 40, 0.95).toBuilder().minP(0.05).build(),
                SamplingConfig.sample(0.6, 50, 0.9).toBuilder().minP(0.5).build(), // sparse (< topK) after min-p
                SamplingConfig.sample(0.7, 20, 0.9).toBuilder()
                        .repetitionPenalty(1.15).frequencyPenalty(0.1).presencePenalty(0.05).build()
        };
        for (int vocab : vocabs) {
            float[] peaked = new float[vocab];
            Arrays.fill(peaked, -4.0f);
            // Spread distinct peaks across multiple 64-WG slices (all exact in FP16 and FP32).
            int[] peakCols = {7, 42, 311, 1024, 1500, 2047, 2048, 2501, 3001, 3555, 4098, vocab - 1};
            float[] peakVals = {8.5f, 8.0f, 7.75f, 7.5f, 7.25f, 7.0f, 6.75f, 6.5f, 6.25f, 6.0f, 5.75f, 5.5f};
            for (int i = 0; i < peakCols.length; i++) {
                peaked[peakCols[i]] = peakVals[i];
            }
            // Single-slice >256 tie overflow beaten by higher logits in other slices.
            float[] localTieOverflow = peaked.clone();
            for (int c = 0; c < 300; c++) {
                localTieOverflow[c] = 5.0f;
            }
            // Global >256 tie overflow at the top value (triggers clean fallback sentinel -> exact match).
            float[] globalTieOverflow = new float[vocab];
            Arrays.fill(globalTieOverflow, 2.0f);

            for (DataType dtype : dtypes) {
                RowReadProbe reader = new RowReadProbe();
                ProbedSampler sampler = sampler(reader, false, null);
                try (INDArray logits = row(peaked, dtype);
                     INDArray localOv = row(localTieOverflow, dtype);
                     INDArray globalOv = row(globalTieOverflow, dtype)) {
                    for (SamplingConfig config : configs) {
                        boolean usesHistory = config.getRepetitionPenalty() != 1.0
                                || config.getFrequencyPenalty() != 0.0
                                || config.getPresencePenalty() != 0.0;
                        List<Integer> hList = usesHistory ? history : Collections.emptyList();
                        int[] hArr = usesHistory ? historyArr : new int[0];
                        for (long seed = 0; seed < 12; seed++) {
                            int got = sampler.sample(logits, config, hList, new Random(seed),
                                    null, null, null, null);
                            long expected = SamplerUtils.sampleToken(logits, config, hArr,
                                    SamplerUtils.nativeSeed(new Random(seed)));
                            assertEquals(expected, got,
                                    "peaked vocab=" + vocab + " dtype=" + dtype + " seed=" + seed);
                        }
                    }
                    SamplingConfig tieCfg = SamplingConfig.sample(0.7, 20, 0.9);
                    for (long seed = 0; seed < 8; seed++) {
                        int gotLocal = sampler.sample(localOv, tieCfg, Collections.emptyList(),
                                new Random(seed), null, null, null, null);
                        long expLocal = SamplerUtils.sampleToken(localOv, tieCfg, new int[0],
                                SamplerUtils.nativeSeed(new Random(seed)));
                        assertEquals(expLocal, gotLocal,
                                "localTieOverflow vocab=" + vocab + " dtype=" + dtype + " seed=" + seed);

                        int gotGlobal = sampler.sample(globalOv, tieCfg, Collections.emptyList(),
                                new Random(seed), null, null, null, null);
                        long expGlobal = SamplerUtils.sampleToken(globalOv, tieCfg, new int[0],
                                SamplerUtils.nativeSeed(new Random(seed)));
                        assertEquals(expGlobal, gotGlobal,
                                "globalTieOverflow vocab=" + vocab + " dtype=" + dtype + " seed=" + seed);
                    }
                }
                assertEquals(0, reader.reads, vocab + " " + dtype + ": must never read row on host");
            }
        }
    }

    /** The token-to-piece table is built once per tokenizer and vocabulary width. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void pieceTableIsCachedPerTokenizer(Nd4jBackend backend) {
        ProbedSampler sampler = sampler(new RowReadProbe(), false, null);
        CharTokenizer tokenizer = new CharTokenizer();
        ConstraintPieceTable first = sampler.pieceTable(tokenizer, V);
        assertSame(first, sampler.pieceTable(tokenizer, V), "same tokenizer and width: cached table");
        assertEquals("7", first.apply(SEVEN));
        assertEquals(EOS_PIECE, first.apply(EOS));
        assertNotSame(first, sampler.pieceTable(new CharTokenizer(), V), "another tokenizer: a new table");
    }

    private static String context(DataType dtype, int evalTopK) {
        return dtype + " evalTopK=" + evalTopK;
    }
}
