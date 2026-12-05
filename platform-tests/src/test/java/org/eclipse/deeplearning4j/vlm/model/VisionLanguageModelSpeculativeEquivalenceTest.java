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

package org.eclipse.deeplearning4j.vlm.model;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.config.ModelConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.SameDiffMemoryUtils;
import org.eclipse.deeplearning4j.llm.generation.speculative.NgramSpeculator;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.eclipse.deeplearning4j.vlm.model.encoder.VisionEncoderIOConfig;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.config.ND4JSystemProperties;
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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The batched n-gram speculative decode loop of {@link VisionLanguageModel#generateBatch} must produce
 * exactly the tokens of the non-speculative greedy loop - the speculation may only change how many decoder
 * passes it takes.
 *
 * <p>The decoder is a small SameDiff "toy language model" whose next token depends on the whole KV
 * history it is given and on every position id, so a rejected draft row left in the cache, a position that
 * drifts, or a missing K/V row changes the generated tokens. It is a plain checksum machine over the
 * visible history: each fed value contributes {@code value * (position + 1)} to a key cache and
 * {@code value} to a value cache; the next token is {@code value + 1}, plus one extra when the checksum of
 * both caches over the rows the causal mask lets the query see is a multiple of 6, modulo 5. The stream
 * counts up with occasional jumps, so the n-gram speculator proposes plausible drafts that a jump then
 * rejects.</p>
 *
 * <p>The same arithmetic runs in plain Java ({@link ToyState}) as an independent reference of the graph, as
 * the engine of an ideal speculative loop built from {@link SpeculativeCommit}, and as the pre-fix
 * bookkeeping, which proves the toy is sensitive to the defect. The prompts are chosen by that ideal loop
 * so that the verify passes provably include rejected drafts.</p>
 *
 * <p>The decoder's declared {@code logits} output comes in three {@link LogitsOutput} variants: one row per
 * fed position, only the last position sliced out of a per-position variable the graph keeps (the verify pass
 * requests that variable), and only the last position with no per-position variable at all (speculation fails
 * with a message instead of quietly not running). The speculative runs also assert that verify passes ran
 * ({@link GenerationResult#getSpeculativeSteps()}): equal tokens alone would hold if speculation never happened.</p>
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@Tag("vlm")
public class VisionLanguageModelSpeculativeEquivalenceTest extends BaseNd4jTestWithBackends {

    /** Generated tokens are 0..4; the EOS id 5 is an embeddable row the toy never generates. */
    private static final int TOKEN_MODULUS = 5;
    private static final int EOS_ID = TOKEN_MODULUS;
    private static final int VOCAB_SIZE = TOKEN_MODULUS + 1;
    /** The next token jumps one extra when the history checksum is a multiple of this. */
    private static final int GLITCH_MODULUS = 6;
    private static final int[] TEXT_PROMPT_IDS = {1, 3};
    /** A 1 x 1 x 2 x 2 image: four image "tokens". */
    private static final int IMAGE_TOKENS = 4;
    private static final int IMAGE_CANDIDATES = 625;
    private static final int PAIR_POOL = 40;
    private static final int MAX_NEW_TOKENS = 48;

    // ---------------------------------------------------------------- tests

    @Test
    public void commitSemanticsReproduceGreedyForEveryToyPrompt() {
        int ngramSize = ngramSize();
        int maxDraft = maxDraftTokens();
        int forcedRejections = 0;
        for (int candidate = 0; candidate < IMAGE_CANDIDATES; candidate++) {
            int[] prompt = promptValues(imageValuesOf(candidate));
            Profile profile = idealLoop(new int[][]{prompt}, MAX_NEW_TOKENS, ngramSize, maxDraft);
            assertArrayEquals(referenceGreedy(prompt, MAX_NEW_TOKENS), profile.tokens[0],
                    "ideal speculative loop diverged from greedy for single prompt " + candidate);
            if (profile.forcesRejections()) {
                forcedRejections++;
            }
        }
        assertTrue(forcedRejections > 0, "no toy prompt forces a rejected draft: the equivalence would be vacuous");

        for (int candidate = 0; candidate < 200; candidate++) {
            int[][] prompts = {
                    promptValues(imageValuesOf(candidate)),
                    promptValues(imageValuesOf((candidate * 37 + 11) % IMAGE_CANDIDATES))};
            Profile profile = idealLoop(prompts, MAX_NEW_TOKENS, ngramSize, maxDraft);
            for (int b = 0; b < prompts.length; b++) {
                assertArrayEquals(referenceGreedy(prompts[b], MAX_NEW_TOKENS), profile.tokens[b],
                        "ideal batched speculative loop diverged from greedy: pair " + candidate + " sequence " + b);
            }
        }
    }

    /**
     * Sensitivity proof for the toy: the pre-fix bookkeeping (drafts-only verify rows, the whole verify
     * present adopted, {@code pastSeqLen} advanced by K and again by the step length on a full rejection)
     * does not reproduce greedy decoding on it.
     */
    @Test
    public void preFixBookkeepingDivergesFromGreedyOnTheToyModel() {
        int diverged = 0;
        for (int candidate = 0; candidate < IMAGE_CANDIDATES; candidate++) {
            int[] prompt = promptValues(imageValuesOf(candidate));
            int[] legacy = legacyTokens(prompt, MAX_NEW_TOKENS, ngramSize(), maxDraftTokens());
            if (!Arrays.equals(referenceGreedy(prompt, MAX_NEW_TOKENS), legacy)) {
                diverged++;
            }
        }
        assertTrue(diverged > 0, "the toy model does not detect the pre-fix cache/position bookkeeping");
        log.info("pre-fix bookkeeping diverged from greedy on {}/{} toy prompts", diverged, IMAGE_CANDIDATES);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void speculativeDecodeEqualsGreedyTokenForTokenForOneSequence(Nd4jBackend backend) {
        assertSpeculativeDecodeEqualsGreedy(1, LogitsOutput.PER_POSITION);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void speculativeDecodeEqualsGreedyTokenForTokenForTwoSequences(Nd4jBackend backend) {
        assertSpeculativeDecodeEqualsGreedy(2, LogitsOutput.PER_POSITION);
    }

    /**
     * A decoder whose declared logits output keeps only the last position - a slice of the per-position logits
     * variable {@code logits_all} - still gets its verify passes: they request the variable the output was sliced
     * from. Such a decoder never speculated at all before (the loop saw no row per fed position and skipped the
     * verify pass), and the token equivalence alone would have held vacuously, so the passes are observed as well
     * as the tokens ({@link GenerationResult#getSpeculativeSteps()}).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void speculativeDecodeEqualsGreedyForOneSequenceWhenTheDecoderEmitsOnlyTheLastPosition(
            Nd4jBackend backend) {
        assertSpeculativeDecodeEqualsGreedy(1, LogitsOutput.SLICED_LAST_POSITION);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void speculativeDecodeEqualsGreedyForTwoSequencesWhenTheDecoderEmitsOnlyTheLastPosition(
            Nd4jBackend backend) {
        assertSpeculativeDecodeEqualsGreedy(2, LogitsOutput.SLICED_LAST_POSITION);
    }

    /**
     * A decoder that computes its logits for the last position alone has no logits of the other fed positions
     * anywhere in its graph: the drafts cannot be verified. Greedy decoding is fine, but speculation that was
     * asked for fails with a message naming the output, its shape and the property - it does not quietly decode
     * without speculation.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void speculationFailsClearlyWhenTheDecoderHasNoFullSequenceLogitsVariable(Nd4jBackend backend) {
        int[][] images = imagesForcingRejections(1);
        GenerationResult[] plain = generate(images, false, LogitsOutput.LAST_POSITION_ONLY);
        assertArrayEquals(referenceGreedy(promptValues(images[0]), MAX_NEW_TOKENS), plain[0].getTokenIds(),
                "greedy decode of the last-position-only decoder must equal the Java reference of the toy model");
        assertEquals(0, plain[0].getSpeculativeSteps(), "greedy decode runs no verify pass");

        IllegalStateException failure = assertThrows(IllegalStateException.class,
                () -> generate(images, true, LogitsOutput.LAST_POSITION_ONLY));
        String message = failure.getMessage();
        assertTrue(message.contains(ND4JSystemProperties.VLM_SPECULATIVE), "names the property: " + message);
        assertTrue(message.contains("'logits'"), "names the logits output: " + message);
        assertTrue(message.contains("keeps only the last position"), "says why: " + message);
        assertTrue(message.contains("=false"), "says how to proceed: " + message);
    }

    private void assertSpeculativeDecodeEqualsGreedy(int batch, LogitsOutput logitsOutput) {
        int[][] images = imagesForcingRejections(batch);
        GenerationResult[] plain = generate(images, false, logitsOutput);
        GenerationResult[] speculative = generate(images, true, logitsOutput);
        assertEquals(batch, plain.length);
        assertEquals(batch, speculative.length);
        for (int b = 0; b < batch; b++) {
            int[] expected = referenceGreedy(promptValues(images[b]), MAX_NEW_TOKENS);
            assertArrayEquals(expected, plain[b].getTokenIds(),
                    "non-speculative decode of sequence " + b + " must equal the Java reference of the toy model");
            assertArrayEquals(plain[b].getTokenIds(), speculative[b].getTokenIds(),
                    "speculative decode of sequence " + b + " must equal greedy decoding token for token");
            assertEquals(0, plain[b].getSpeculativeSteps(), "greedy decode runs no verify pass");
            assertTrue(speculative[b].getSpeculativeSteps() > 0,
                    "the speculative decode of sequence " + b + " must run verify passes (" + logitsOutput + ")");
            assertTrue(speculative[b].getTotalSpeculativeTokens() >= speculative[b].getSpeculativeSteps(),
                    "every verify pass proposes at least one draft");
        }
    }

    // ------------------------------------------------- the toy model in Java

    /** The toy language model over the positions fed so far: checksums of the visible K/V history. */
    private static final class ToyState {
        private long keySum;
        private long valueSum;

        ToyState copy() {
            ToyState copy = new ToyState();
            copy.keySum = keySum;
            copy.valueSum = valueSum;
            return copy;
        }

        /** Feeds {@code value} at {@code position}; returns the model's token after it. */
        int feed(int value, int position) {
            keySum += (long) value * (position + 1);
            valueSum += value;
            long glitch = Math.floorMod(keySum + valueSum, (long) GLITCH_MODULUS) == 0 ? 1 : 0;
            return (int) ((value + 1 + glitch) % TOKEN_MODULUS);
        }
    }

    /** The non-speculative greedy continuation of a prompt (the values fed at positions 0..). */
    private static int[] referenceGreedy(int[] prompt, int maxNewTokens) {
        ToyState model = new ToyState();
        int next = 0;
        for (int p = 0; p < prompt.length; p++) {
            next = model.feed(prompt[p], p);
        }
        int[] tokens = new int[maxNewTokens];
        for (int i = 0; i < maxNewTokens; i++) {
            tokens[i] = next;
            next = model.feed(next, prompt.length + i);
        }
        return tokens;
    }

    /** How an ideal speculative loop's verify passes ended, and the tokens it generated. */
    private static final class Profile {
        final int[][] tokens;
        int attempts;
        int fullRejections;
        int partialAcceptances;
        int fullAcceptances;

        Profile(int batch) {
            tokens = new int[batch][];
        }

        int score() {
            return Math.min(attempts, 8)
                    + (fullRejections > 0 ? 10 : 0)
                    + (partialAcceptances > 0 ? 10 : 0)
                    + (fullAcceptances > 0 ? 10 : 0);
        }

        boolean forcesRejections() {
            return attempts >= 2 && fullRejections + partialAcceptances >= 1;
        }

        @Override
        public String toString() {
            return "attempts=" + attempts + " fullRejections=" + fullRejections + " partialAcceptances="
                    + partialAcceptances + " fullAcceptances=" + fullAcceptances;
        }
    }

    /**
     * The loop of {@link VisionLanguageModel#generateBatch} with the fixed bookkeeping, on the Java toy
     * model: the same step counter, budget cap, n-gram speculator and {@link SpeculativeCommit}.
     */
    private static Profile idealLoop(int[][] prompts, int maxNewTokens, int ngramSize, int maxDraft) {
        int batch = prompts.length;
        int promptLength = prompts[0].length;
        NgramSpeculator speculator = new NgramSpeculator(ngramSize, maxDraft);
        ToyState[] model = new ToyState[batch];
        List<List<Integer>> generated = new ArrayList<>();
        for (int b = 0; b < batch; b++) {
            model[b] = new ToyState();
            generated.add(new ArrayList<>());
        }
        boolean[] finished = new boolean[batch];
        Profile profile = new Profile(batch);
        long cacheLength = 0;
        int step = 0;
        while (step < maxNewTokens) {
            // the greedy pass: the prompt first, then the last recorded token; it records one token
            for (int b = 0; b < batch; b++) {
                int produced = 0;
                if (step == 0) {
                    for (int p = 0; p < promptLength; p++) {
                        produced = model[b].feed(prompts[b][p], p);
                    }
                } else {
                    List<Integer> tokens = generated.get(b);
                    produced = model[b].feed(tokens.get(tokens.size() - 1), (int) cacheLength);
                }
                generated.get(b).add(produced);
            }
            cacheLength = step == 0 ? promptLength : cacheLength + 1;

            if (step >= ngramSize) {
                NgramSpeculator.SpeculationResult proposal = speculator.speculateBatch(generated, finished);
                int draftLength = SpeculativeCommit.draftBudget(proposal.getCommonLength(), step, maxNewTokens);
                if (draftLength > 0) {
                    int[][] drafts = proposal.getPerSequenceTokens();
                    // the verify rows: [recorded token, d_0 .. d_{K-1}] on a copy of the state
                    int[][] verified = new int[batch][draftLength + 1];
                    for (int b = 0; b < batch; b++) {
                        ToyState probe = model[b].copy();
                        List<Integer> tokens = generated.get(b);
                        int input = tokens.get(tokens.size() - 1);
                        for (int row = 0; row <= draftLength; row++) {
                            verified[b][row] = probe.feed(input, (int) cacheLength + row);
                            if (row < draftLength) {
                                input = drafts[b][row];
                            }
                        }
                    }
                    SpeculativeCommit commit = SpeculativeCommit.resolve(drafts, verified, finished,
                            draftLength, cacheLength);
                    for (int b = 0; b < batch; b++) {
                        List<Integer> tokens = generated.get(b);
                        // the committed cache rows: the recorded token and the accepted drafts
                        model[b].feed(tokens.get(tokens.size() - 1), (int) cacheLength);
                        for (int row = 1; row <= commit.acceptedDrafts(); row++) {
                            model[b].feed(drafts[b][row - 1], (int) cacheLength + row);
                        }
                        for (int i = 0; i < commit.committedCount(); i++) {
                            tokens.add(commit.tokensAt(i)[b]);
                        }
                    }
                    cacheLength = commit.committedCacheLength();
                    step += commit.committedCount();
                    profile.attempts++;
                    if (commit.acceptedDrafts() == 0) {
                        profile.fullRejections++;
                    } else if (commit.acceptedDrafts() < draftLength) {
                        profile.partialAcceptances++;
                    } else {
                        profile.fullAcceptances++;
                    }
                }
            }
            step++;
        }
        for (int b = 0; b < batch; b++) {
            profile.tokens[b] = generated.get(b).stream().mapToInt(Integer::intValue).toArray();
        }
        return profile;
    }

    /** The pre-fix loop bookkeeping (one sequence) on the Java toy model. */
    private static int[] legacyTokens(int[] prompt, int maxNewTokens, int ngramSize, int maxDraft) {
        NgramSpeculator speculator = new NgramSpeculator(ngramSize, maxDraft);
        // every K/V row the cache holds, rejected draft rows included
        ToyState cache = new ToyState();
        List<Integer> generated = new ArrayList<>();
        long pastSeqLen = 0;
        for (int step = 0; step < maxNewTokens; step++) {
            long currentSeqLen = step == 0 ? prompt.length : 1;
            int produced = 0;
            if (step == 0) {
                for (int p = 0; p < prompt.length; p++) {
                    produced = cache.feed(prompt[p], p);
                }
            } else {
                produced = cache.feed(generated.get(generated.size() - 1), (int) pastSeqLen);
            }
            generated.add(produced);
            int accepted = 0;
            if (step >= ngramSize) {
                NgramSpeculator.SpeculationResult proposal = speculator.speculateBatch(
                        Collections.singletonList(generated), new boolean[]{false});
                if (proposal.hasSpeculation()) {
                    int draftLength = proposal.getCommonLength();
                    int[] drafts = proposal.getPerSequenceTokens()[0];
                    long specPastSeqLen = pastSeqLen + currentSeqLen;
                    // only the drafts are fed, at the position of the recorded token, and compared with
                    // the token after each draft itself
                    int[] rows = new int[draftLength];
                    for (int row = 0; row < draftLength; row++) {
                        rows[row] = cache.feed(drafts[row], (int) specPastSeqLen + row);
                    }
                    accepted = SpeculativeCommit.leadingMatches(drafts, rows, draftLength);
                    for (int a = 0; a < accepted; a++) {
                        generated.add(drafts[a]);
                        step++;
                    }
                    pastSeqLen = specPastSeqLen + draftLength;
                }
            }
            if (accepted == 0) {
                pastSeqLen += currentSeqLen;
            }
        }
        int[] tokens = new int[maxNewTokens];
        for (int i = 0; i < maxNewTokens; i++) {
            tokens[i] = generated.get(i);
        }
        return tokens;
    }

    // ------------------------------------------------------ prompt selection

    private static int ngramSize() {
        return Integer.getInteger(ND4JSystemProperties.VLM_SPECULATIVE_NGRAM_SIZE, 3);
    }

    private static int maxDraftTokens() {
        return Integer.getInteger(ND4JSystemProperties.VLM_SPECULATIVE_MAX_TOKENS, 5);
    }

    /** Image pixel values 0..4 for a candidate number: its base-5 digits. */
    private static int[] imageValuesOf(int candidate) {
        int[] values = new int[IMAGE_TOKENS];
        int rest = candidate;
        for (int i = 0; i < IMAGE_TOKENS; i++) {
            values[i] = rest % TOKEN_MODULUS;
            rest /= TOKEN_MODULUS;
        }
        return values;
    }

    /** The values the decoder is fed at positions 0..: the image tokens, then the text prompt ids. */
    private static int[] promptValues(int[] imageValues) {
        int[] prompt = new int[imageValues.length + TEXT_PROMPT_IDS.length];
        System.arraycopy(imageValues, 0, prompt, 0, imageValues.length);
        System.arraycopy(TEXT_PROMPT_IDS, 0, prompt, imageValues.length, TEXT_PROMPT_IDS.length);
        return prompt;
    }

    /**
     * The image set (one image per sequence) whose ideal speculative loop has the richest verify passes,
     * required to include rejected drafts so that the equivalence assertions cannot pass vacuously.
     */
    private static int[][] imagesForcingRejections(int batch) {
        List<int[][]> candidates = new ArrayList<>();
        if (batch == 1) {
            for (int c = 0; c < IMAGE_CANDIDATES; c++) {
                candidates.add(new int[][]{imageValuesOf(c)});
            }
        } else {
            for (int i = 0; i < PAIR_POOL; i++) {
                for (int j = i + 1; j < PAIR_POOL; j++) {
                    candidates.add(new int[][]{imageValuesOf(i), imageValuesOf(j)});
                }
            }
        }
        int[][] best = null;
        Profile bestProfile = null;
        for (int[][] images : candidates) {
            int[][] prompts = new int[images.length][];
            for (int b = 0; b < images.length; b++) {
                prompts[b] = promptValues(images[b]);
            }
            Profile profile = idealLoop(prompts, MAX_NEW_TOKENS, ngramSize(), maxDraftTokens());
            if (bestProfile == null || profile.score() > bestProfile.score()) {
                best = images;
                bestProfile = profile;
            }
        }
        assertTrue(bestProfile != null && bestProfile.forcesRejections(),
                "no toy image set forces a rejected draft for batch " + batch + ": " + bestProfile);
        log.info("batch {} images {} -> {}", batch, Arrays.deepToString(best), bestProfile);
        return best;
    }

    // ----------------------------------------------------- the toy SameDiff VLM

    /** Where the toy decoder's declared {@code logits} output comes from. */
    private enum LogitsOutput {
        /** One row per fed position: {@code [batch, seq, vocab]}. */
        PER_POSITION,
        /**
         * Only the last position, sliced out of the per-position logits variable {@code logits_all} that the graph
         * keeps ahead of the slice (not a declared output): a verify pass can request that variable.
         */
        SLICED_LAST_POSITION,
        /**
         * Only the last position, computed from the last position's target alone: no variable of the graph holds
         * the logits of the other fed positions.
         */
        LAST_POSITION_ONLY
    }

    private static GenerationResult[] generate(int[][] imageValues, boolean speculative, LogitsOutput logitsOutput) {
        String saved = System.getProperty(ND4JSystemProperties.VLM_SPECULATIVE);
        System.setProperty(ND4JSystemProperties.VLM_SPECULATIVE, Boolean.toString(speculative));
        VisionLanguageModel model = null;
        List<INDArray> images = new ArrayList<>();
        try {
            model = toyModel(logitsOutput);
            for (int[] values : imageValues) {
                images.add(imageOf(values));
            }
            return model.generateBatch(images, "toy", MAX_NEW_TOKENS, false, 0.0);
        } finally {
            if (saved == null) {
                System.clearProperty(ND4JSystemProperties.VLM_SPECULATIVE);
            } else {
                System.setProperty(ND4JSystemProperties.VLM_SPECULATIVE, saved);
            }
            // The model first: closing it drops the vision encoder's references to the caller's images
            if (model != null) {
                model.close();
            }
            for (INDArray image : images) {
                SameDiffMemoryUtils.safeClose(image);
            }
        }
    }

    private static VisionLanguageModel toyModel(LogitsOutput logitsOutput) {
        return VisionLanguageModel.builder()
                .visionEncoder(toyVisionEncoder())
                .embedTokens(toyEmbedTokens())
                .decoder(toyDecoder(logitsOutput))
                .tokenizer(new ToyTokenizer())
                .config(new ModelConfig())
                .visionEncoderIOConfig(VisionEncoderIOConfig.builder().build())
                .build();
    }

    /** {@code [1, 1, 2, 2]} pixel values; the toy vision encoder turns them into four image "tokens". */
    private static INDArray imageOf(int[] values) {
        float[] pixels = new float[values.length];
        for (int i = 0; i < values.length; i++) {
            pixels[i] = values[i];
        }
        return Nd4j.createFromArray(pixels).reshape(1, 1, 2, 2);
    }

    /** {@code pixel_values -> image_embeds [1, pixels, 1]}: every pixel value is an image token value. */
    private static SameDiff toyVisionEncoder() {
        SameDiff sd = SameDiff.create();
        SDVariable pixels = sd.placeHolder("pixel_values", DataType.FLOAT, -1, 1, -1, -1);
        sd.reshape("image_embeds", pixels, 1, -1, 1);
        sd.setOutputs("image_embeds");
        return sd;
    }

    /** {@code input_ids -> inputs_embeds [batch, seq, 1]}: the embedding of token {@code t} is the value {@code t}. */
    private static SameDiff toyEmbedTokens() {
        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable table = sd.constant("embed_table", vocabIds().reshape(VOCAB_SIZE, 1));
        sd.gather("inputs_embeds", table, inputIds, 0);
        sd.setOutputs("inputs_embeds");
        return sd;
    }

    private static INDArray vocabIds() {
        float[] ids = new float[VOCAB_SIZE];
        for (int i = 0; i < VOCAB_SIZE; i++) {
            ids[i] = i;
        }
        return Nd4j.createFromArray(ids);
    }

    /**
     * The decoder: the KV cache stores {@code value * (position + 1)} (key) and {@code value} (value) per
     * position, every query row sums both over the rows the additive causal mask makes visible, and the
     * logits peak at {@code (value + 1 + [checksum % 6 == 0]) % 5}. The declared {@code logits} output keeps a row
     * per fed position or only the last one, per {@link LogitsOutput}; every variant yields the same token after
     * the last fed position.
     */
    private static SameDiff toyDecoder(LogitsOutput logitsOutput) {
        SameDiff sd = SameDiff.create();
        SDVariable embeds = sd.placeHolder("inputs_embeds", DataType.FLOAT, -1, -1, 1);
        SDVariable positionIds = sd.placeHolder("position_ids", DataType.INT64, -1, -1);
        SDVariable causalMask = sd.placeHolder("_causal_mask", DataType.FLOAT, -1, 1, -1, -1);
        SDVariable pastKey = sd.placeHolder("past_key_values.0.key", DataType.FLOAT, -1, 1, -1, 1);
        SDVariable pastValue = sd.placeHolder("past_key_values.0.value", DataType.FLOAT, -1, 1, -1, 1);

        // this pass's rows: [batch, 1, seq, 1]
        SDVariable positions = sd.expandDims(positionIds.castTo(DataType.FLOAT), 2);
        SDVariable newKey = sd.expandDims(embeds.mul(positions.add(1.0)), 1);
        SDVariable newValue = sd.expandDims(embeds, 1);
        SDVariable presentKey = sd.concat("present.0.key", 2, pastKey, newKey);
        SDVariable presentValue = sd.concat("present.0.value", 2, pastValue, newValue);

        // 1 where the additive mask lets a query row see a cache row, 0 where it is masked: [batch, 1, seq, total]
        SDVariable visible = sd.math.clipByValue(causalMask, -1.0, 0.0).add(1.0);
        SDVariable keyRow = sd.permute(presentKey, 0, 1, 3, 2);
        SDVariable valueRow = sd.permute(presentValue, 0, 1, 3, 2);
        SDVariable keySum = sd.sum(visible.mul(keyRow), true, 3);
        SDVariable valueSum = sd.sum(visible.mul(valueRow), true, 3);
        SDVariable checksum = sd.squeeze(keySum.add(valueSum), 1);

        // 1 when the checksum is a multiple of GLITCH_MODULUS, else 0: [batch, seq, 1]
        SDVariable remainder = sd.math.floorMod(checksum, (double) GLITCH_MODULUS);
        SDVariable glitch = sd.math.clipByValue(remainder, 0.0, 1.0).neg().add(1.0);
        SDVariable target = sd.math.floorMod(embeds.add(1.0).add(glitch), (double) TOKEN_MODULUS);

        SDVariable vocab = sd.constant("vocab_ids", vocabIds().reshape(1, 1, VOCAB_SIZE));
        switch (logitsOutput) {
            case PER_POSITION:
                sd.math.abs(vocab.sub(target)).neg("logits");
                break;
            case SLICED_LAST_POSITION: {
                // the per-position logits stay in the graph as an intermediate variable; only the slice is declared
                SDVariable all = sd.math.abs(vocab.sub(target)).neg("logits_all");
                lastPosition("logits", all);
                break;
            }
            case LAST_POSITION_ONLY: {
                // the head sees the last position's target only: no variable holds the other positions' logits
                SDVariable lastTarget = lastPosition("target_last", target);
                sd.math.abs(vocab.sub(lastTarget)).neg("logits");
                break;
            }
            default:
                throw new IllegalArgumentException("Unknown toy logits output " + logitsOutput);
        }
        sd.setOutputs("logits", "present.0.key", "present.0.value");
        return sd;
    }

    /**
     * The last position of {@code x} ({@code [batch, seq, width]}) as {@code [batch, 1, width]}, selected by a
     * {@code slice} whose begin and size are derived from the runtime shape, as the production decoders do.
     */
    private static SDVariable lastPosition(String name, SDVariable x) {
        SameDiff sd = x.getSameDiff();
        SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
        SDVariable one = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable batch = sd.sizeAt(x, 0);
        SDVariable last = sd.sizeAt(x, 1).sub(one);
        SDVariable width = sd.sizeAt(x, 2);
        SDVariable begin = sd.stack(name + "_begin", 0, zero, last, zero);
        SDVariable size = sd.stack(name + "_size", 0, batch, one, width);
        return sd.slice(name, x, begin, size);
    }

    /** One prompt for every image: {@link #TEXT_PROMPT_IDS}; EOS is an id the toy never generates. */
    private static final class ToyTokenizer implements Tokenizer {
        private final Map<String, Integer> vocab = new LinkedHashMap<>();

        @Override
        public Encoding encode(String text, boolean addSpecialTokens) {
            return Encoding.builder()
                    .ids(TEXT_PROMPT_IDS.clone())
                    .attentionMask(new int[]{1, 1})
                    .build();
        }

        @Override
        public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
            List<Encoding> encodings = new ArrayList<>(texts.size());
            for (String text : texts) {
                encodings.add(encode(text, addSpecialTokens));
            }
            return encodings;
        }

        @Override
        public String decode(int[] ids, boolean skipSpecialTokens) {
            return Arrays.toString(ids);
        }

        @Override
        public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
            List<String> texts = new ArrayList<>(idsBatch.size());
            for (int[] ids : idsBatch) {
                texts.add(decode(ids, skipSpecialTokens));
            }
            return texts;
        }

        @Override
        public int getVocabSize() {
            return VOCAB_SIZE;
        }

        @Override
        public Integer getTokenId(String token) {
            return vocab.get(token);
        }

        @Override
        public String getToken(int id) {
            return "t" + id;
        }

        @Override
        public Map<String, Integer> getVocab() {
            return vocab;
        }

        @Override
        public int getPadTokenId() {
            return -1;
        }

        @Override
        public int getBosTokenId() {
            return -1;
        }

        @Override
        public int getEosTokenId() {
            return EOS_ID;
        }

        @Override
        public int getUnkTokenId() {
            return -1;
        }

        @Override
        public boolean isValid() {
            return true;
        }

        @Override
        public void close() {
        }
    }
}
