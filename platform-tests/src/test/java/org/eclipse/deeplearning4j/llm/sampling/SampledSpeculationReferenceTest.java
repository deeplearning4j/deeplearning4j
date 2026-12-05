/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.sampling;

import org.eclipse.deeplearning4j.llm.sampling.SampledSpeculationReference.Verification;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The sampled-verification reference is itself checked before any backend is held to it: its random stream is the
 * decode sampler's Philox stream at the documented rows, its draw is the sampler's index-order inverse CDF, its accept
 * rule and residual are the ones written in {@code helpers/speculative_decoding.h}, and, by exact integration over the
 * two uniforms, the committed token is distributed as the target for any drafter. A backend's verification step
 * (CPU, CUDA, Vulkan) is then compared against this class on the same distributions and uniforms.
 */
public class SampledSpeculationReferenceTest {
    private static final long ROOT =
            TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(1_234_567L), 3L);

    /** Midpoint grid per uniform for the exact-integration checks; the quadrature error is below 1.5 / GRID. */
    private static final int GRID = 1024;
    private static final double INTEGRATION_TOLERANCE = 4e-3;

    // ---------------------------------------------------------------------------------------
    // The random stream
    // ---------------------------------------------------------------------------------------

    @Test
    public void verificationUniformsAreTheSamplerStreamFromRowOne() {
        assertEquals(1L, SampledSpeculationReference.VERIFY_ROW_BASE, "row 0 belongs to the scalar sampler");
        assertEquals(64L, SampledSpeculationReference.DRAFT_ROW_BASE, "drafts sit beyond the deepest window");
        assertEquals(32, SampledSpeculationReference.MAX_DRAFTS);

        float[] uniforms = SampledSpeculationReference.uniforms(ROOT, SampledSpeculationReference.VERIFY_ROW_BASE, 5);
        assertEquals(5, uniforms.length);
        for (int i = 0; i < uniforms.length; i++) {
            assertEquals(TokenSampleReference.uniform(ROOT, 1L + i, TokenSampleReference.DRAW_TARGET), uniforms[i], 0.0f,
                    "uniform " + i + " is the sampler's target draw of Philox row " + (1 + i));
            assertTrue(uniforms[i] >= 0.0f && uniforms[i] < 1.0f, "uniform " + i + " = " + uniforms[i]);
        }
    }

    // ---------------------------------------------------------------------------------------
    // The index-order inverse CDF
    // ---------------------------------------------------------------------------------------

    @Test
    public void indexOrderDrawSkipsWeightlessColumnsAndDrawsInIndexOrder() {
        float[] weights = {0.0f, 0.25f, 0.0f, 0.75f};
        assertEquals(1L, SampledSpeculationReference.indexOrderDraw(weights, 0.0f), "u = 0 takes the first positive weight");
        assertEquals(1L, SampledSpeculationReference.indexOrderDraw(weights, 0.25f), "the running mass reaches the target");
        assertEquals(3L, SampledSpeculationReference.indexOrderDraw(weights, Math.nextUp(0.25f)));
        assertEquals(3L, SampledSpeculationReference.indexOrderDraw(weights, Math.nextDown(1.0f)));
        assertEquals(2L, SampledSpeculationReference.indexOrderDraw(new float[] {Float.NaN, 0.0f, 3.0f}, 0.1f),
                "a NaN weight is never drawn");
        assertEquals(-1L, SampledSpeculationReference.indexOrderDraw(new float[] {0.0f, 0.0f}, 0.5f));
        assertEquals(-1L, SampledSpeculationReference.indexOrderDraw(new float[] {Float.NaN, -1.0f}, 0.5f));
        assertEquals(0L, SampledSpeculationReference.probabilityRowSample(new float[] {0.0f, 0.0f}, 0.5f),
                "a row without mass maps to token 0");
    }

    // ---------------------------------------------------------------------------------------
    // Accept test, residual, bonus
    // ---------------------------------------------------------------------------------------

    @Test
    public void aPointMassDraftIsAcceptedWithItsTargetProbabilityAndResampledFromTheResidual() {
        float[][] target = {{0.1f, 0.6f, 0.3f}, {0.5f, 0.25f, 0.25f}};
        long[] drafts = {1L};

        Verification accepted = SampledSpeculationReference.verify(target, null, drafts, new float[] {0.59f, 0.9f});
        assertEquals(1, accepted.numAccepted);
        assertArrayEquals(new long[] {1L, 2L}, accepted.tokens, "the bonus row is the second row: " + accepted);

        Verification low = SampledSpeculationReference.verify(target, null, drafts, new float[] {0.61f, 0.2f});
        assertEquals(0, low.numAccepted);
        assertArrayEquals(new long[] {0L, -1L}, low.tokens, "the residual is {0.1, 0, 0.3}: " + low);

        Verification high = SampledSpeculationReference.verify(target, null, drafts, new float[] {0.61f, 0.5f});
        assertArrayEquals(new long[] {2L, -1L}, high.tokens, "the same residual at u = 0.5: " + high);

        assertEquals(0, SampledSpeculationReference.verify(target, null, drafts, new float[] {0.6f, 0.2f}).numAccepted,
                "the test is strict: u == p rejects");
    }

    @Test
    public void aDraftWithoutTargetMassIsNeverAccepted() {
        float[][] target = {{0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
        for (long draft : new long[] {0L, 2L, 7L}) {
            Verification verification = SampledSpeculationReference.verify(target, null, new long[] {draft},
                    new float[] {0.0f, 0.5f});
            assertEquals(0, verification.numAccepted, "draft " + draft + " has no target mass");
            assertArrayEquals(new long[] {1L, -1L}, verification.tokens, "the residual is the target's own mass");
        }
    }

    @Test
    public void aDrafterThatSharesTheTargetRowsIsAlwaysAccepted() {
        float[][] target = {{0.5f, 0.3f, 0.2f}, {0.2f, 0.2f, 0.6f}, {0.1f, 0.7f, 0.2f}, {0.4f, 0.4f, 0.2f}};
        float[][] draft = {target[0], target[1], target[2]};
        long[] drafts = {0L, 2L, 1L};
        for (long seed = 1; seed <= 200; seed++) {
            long root = TokenSampleReference.resolveStepSeed(seed * 7919L, seed);
            float[] uniforms = SampledSpeculationReference.uniforms(root, SampledSpeculationReference.VERIFY_ROW_BASE, 4);
            Verification verification = SampledSpeculationReference.verify(target, draft, drafts, uniforms);
            assertEquals(3, verification.numAccepted, "p / q = 1 accepts every draft, seed " + seed);
            assertArrayEquals(new long[] {0L, 2L, 1L}, Arrays.copyOf(verification.tokens, 3));
            assertEquals(SampledSpeculationReference.probabilityRowSample(target[3], uniforms[3]), verification.tokens[3],
                    "the bonus token is drawn from the last row with the last uniform");
        }
    }

    @Test
    public void aNegativeDraftIdEndsTheProposalAndTheBonusRowIsTheOneAtThatIndex() {
        float[][] target = {{0.0f, 1.0f, 0.0f}, {0.25f, 0.25f, 0.5f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}};
        long[] drafts = {1L, -1L, 2L};
        Verification verification = SampledSpeculationReference.verify(target, null, drafts,
                new float[] {0.5f, 0.5f, 0.5f, 0.6f});
        assertEquals(1, verification.numAccepted);
        assertArrayEquals(new long[] {1L, 2L, -1L, -1L}, verification.tokens,
                "row 1 is drawn with the uniform of index K = 3: " + verification);
        assertArrayEquals(new long[] {1L, 2L}, verification.committed());
    }

    @Test
    public void mismatchedOperandsAreRejected() {
        float[][] target = {{1.0f}, {1.0f}};
        assertThrows(IllegalArgumentException.class,
                () -> SampledSpeculationReference.verify(target, null, new long[] {0L, 0L}, new float[] {0.0f, 0.0f}));
        assertThrows(IllegalArgumentException.class,
                () -> SampledSpeculationReference.verify(target, null, new long[] {0L}, new float[] {0.0f}));
        assertThrows(IllegalArgumentException.class,
                () -> SampledSpeculationReference.verify(target, new float[][] {{1.0f}, {1.0f}}, new long[] {0L},
                        new float[] {0.0f, 0.0f}));
    }

    // ---------------------------------------------------------------------------------------
    // The committed token is distributed as the target (exact integration over the uniforms)
    // ---------------------------------------------------------------------------------------

    /**
     * With K = 1 the first committed token is the accepted draft or the residual draw. Integrating the reference over
     * the draft distribution and a midpoint grid of the two uniforms gives the emitted distribution, which must equal
     * the target for a drafter whose own distribution differs from it.
     */
    @Test
    public void stochasticDraftsPreserveTheTargetDistribution() {
        float[] p = {0.5f, 0.3f, 0.2f};
        float[] q = {0.2f, 0.2f, 0.6f};
        float[][] target = {p, p};
        float[][] draft = {q};
        double[] emitted = new double[p.length];
        double accepted = 0.0;
        final double cell = 1.0 / ((double) GRID * GRID);
        float[] uniforms = new float[2];
        for (int d = 0; d < p.length; d++) {
            long[] drafts = {d};
            for (int i = 0; i < GRID; i++) {
                uniforms[0] = (i + 0.5f) / GRID;
                for (int j = 0; j < GRID; j++) {
                    uniforms[1] = (j + 0.5f) / GRID;
                    Verification verification = SampledSpeculationReference.verify(target, draft, drafts, uniforms);
                    emitted[(int) verification.tokens[0]] += q[d] * cell;
                    if (verification.numAccepted == 1) accepted += q[d] * cell;
                }
            }
        }
        for (int t = 0; t < p.length; t++) {
            assertEquals(p[t], emitted[t], INTEGRATION_TOLERANCE, "P(first committed token = " + t + ")");
        }
        assertEquals(0.6, accepted, INTEGRATION_TOLERANCE, "the acceptance probability is the overlap sum_t min(p, q)");
    }

    /** A deterministic proposal (q = point mass) preserves the target for every proposed token. */
    @Test
    public void pointMassDraftsPreserveTheTargetDistributionForEveryProposedToken() {
        float[] p = {0.5f, 0.3f, 0.2f};
        float[][] target = {p, p};
        final double cell = 1.0 / ((double) GRID * GRID);
        float[] uniforms = new float[2];
        for (int d = 0; d < p.length; d++) {
            long[] drafts = {d};
            double[] emitted = new double[p.length];
            for (int i = 0; i < GRID; i++) {
                uniforms[0] = (i + 0.5f) / GRID;
                for (int j = 0; j < GRID; j++) {
                    uniforms[1] = (j + 0.5f) / GRID;
                    emitted[(int) SampledSpeculationReference.verify(target, null, drafts, uniforms).tokens[0]] += cell;
                }
            }
            for (int t = 0; t < p.length; t++) {
                assertEquals(p[t], emitted[t], INTEGRATION_TOLERANCE,
                        "P(first committed token = " + t + ") for the proposal " + d);
            }
        }
    }

    // ---------------------------------------------------------------------------------------
    // The processed distribution and the window composition
    // ---------------------------------------------------------------------------------------

    /** The verifier's p is the distribution the scalar sampler draws from, so it is drawn with the sampler's tokens. */
    @Test
    public void processedProbabilitiesAreTheDistributionTheSamplerDrawsFrom() {
        float[] logits = {2.0f, 0.5f, -1.0f, 1.5f, 0.0f, 3.0f, 1.0f, -0.5f};
        double[][] configs = {{1.0, 0, 0.0}, {0.7, 4, 0.0}, {1.3, 0, 0.8}, {0.9, 5, 0.9}};
        for (double[] config : configs) {
            final double temperature = config[0];
            final int topK = (int) config[1];
            final double topP = config[2];
            float[] probabilities =
                    TokenSampleReference.processedProbabilities(logits, temperature, topK, topP, DataType.FLOAT);
            float sum = 0.0f;
            for (float p : probabilities) {
                assertTrue(p >= 0.0f);
                sum += p;
            }
            assertEquals(1.0f, sum, 1e-5f, "a kept row is normalized: T=" + temperature + " k=" + topK + " p=" + topP);

            int compared = 0;
            for (long seed = 1; seed <= 400; seed++) {
                long root = TokenSampleReference.resolveStepSeed(seed * 104729L, seed % 5L);
                long row = seed % 3L;
                if (TokenSampleReference.nearCdfBoundary(logits, temperature, topK, topP, root, row, 1e-4f)) continue;
                float uniform = TokenSampleReference.uniform(root, row, TokenSampleReference.DRAW_TARGET);
                assertEquals((long) TokenSampleReference.sample(logits, temperature, topK, topP, root, row),
                        SampledSpeculationReference.probabilityRowSample(probabilities, uniform),
                        "seed " + seed + " row " + row + " T=" + temperature + " k=" + topK + " p=" + topP);
                compared++;
            }
            assertTrue(compared > 300, "the boundary guard skipped too many draws: " + compared + " compared");
        }
    }

    @Test
    public void greedyParametersGiveTheOneHotOfTheGreedyArgmax() {
        assertArrayEquals(new float[] {0.0f, 1.0f, 0.0f, 0.0f},
                TokenSampleReference.processedProbabilities(new float[] {1.0f, 5.0f, 5.0f, 2.0f}, 0.0, 0, 0.0,
                        DataType.FLOAT), 0.0f, "a tie goes to the lower index");
        float masked = TokenSampleReference.maskSentinel(DataType.FLOAT);
        assertArrayEquals(new float[] {0.0f, 0.0f},
                TokenSampleReference.processedProbabilities(new float[] {masked, masked}, 0.0, 0, 0.0, DataType.FLOAT),
                0.0f, "a fully masked row keeps nothing");
        assertArrayEquals(new float[] {0.0f, 0.0f},
                TokenSampleReference.processedProbabilities(new float[] {masked, masked}, 1.0, 0, 0.0, DataType.FLOAT),
                0.0f, "a fully masked row keeps nothing when sampling");
    }

    /** Rows are point masses on token r + 1; the masked columns weigh exactly 0. */
    private static float[][] successorWindow(int rows, int vocab) {
        float masked = TokenSampleReference.maskSentinel(DataType.FLOAT);
        float[][] window = new float[rows][vocab];
        for (float[] row : window) Arrays.fill(row, masked);
        for (int r = 0; r < rows; r++) window[r][r + 1] = 0.0f;
        return window;
    }

    @Test
    public void aWindowOfPointMassRowsEmitsTheSuccessorChain() {
        float[][] window = successorWindow(4, 5);

        // Rows 0 and 1 agree with the drafts 1 and 2; row 2 expects 3, so the draft 4 is rejected and the residual is
        // the point mass on 3.
        Verification rejected = SampledSpeculationReference.verifyWindow(window, DataType.FLOAT, 1.0, 0, 0.0, null,
                new long[] {1L, 2L, 4L}, ROOT);
        assertEquals(2, rejected.numAccepted);
        assertArrayEquals(new long[] {1L, 2L, 3L, -1L}, rejected.tokens);

        // Every draft agrees: the bonus token is drawn from the last row, the point mass on 4.
        Verification all = SampledSpeculationReference.verifyWindow(window, DataType.FLOAT, 1.0, 0, 0.0, null,
                new long[] {1L, 2L, 3L}, ROOT);
        assertEquals(3, all.numAccepted);
        assertArrayEquals(new long[] {1L, 2L, 3L, 4L}, all.tokens);
    }

    /** The residual or bonus uniform sits at index K of the window CAPACITY, however many drafts were proposed. */
    @Test
    public void theDrawUniformIsTheCapacityRowWhateverWasProposed() {
        float[][] window = {{0.0f, 2.0f, 1.0f, 0.5f}, {1.0f, 0.0f, 3.0f, 2.0f}};
        long[] drafts = {1L, -1L, -1L};
        float[] first = TokenSampleReference.processedProbabilities(window[0], 1.0, 0, 0.0, DataType.FLOAT);
        float[] second = TokenSampleReference.processedProbabilities(window[1], 1.0, 0, 0.0, DataType.FLOAT);
        for (long seed = 1; seed <= 50; seed++) {
            long root = TokenSampleReference.resolveStepSeed(seed * 6007L, seed);
            Verification verification = SampledSpeculationReference.verifyWindow(window, DataType.FLOAT, 1.0, 0, 0.0,
                    null, drafts, root);
            float[] uniforms =
                    SampledSpeculationReference.uniforms(root, SampledSpeculationReference.VERIFY_ROW_BASE, 4);
            if (uniforms[0] < first[1]) {
                assertEquals(1, verification.numAccepted, "seed " + seed);
                assertEquals(SampledSpeculationReference.probabilityRowSample(second, uniforms[3]),
                        verification.tokens[1], "the bonus draw uses the uniform of Philox row 1 + K = 4, seed " + seed);
            } else {
                assertEquals(0, verification.numAccepted, "seed " + seed);
            }
        }
        assertThrows(IllegalArgumentException.class, () -> SampledSpeculationReference.verifyWindow(
                new float[][] {window[0]}, DataType.FLOAT, 1.0, 0, 0.0, null, drafts, ROOT));
    }

    @Test
    public void aStochasticDraftIsDrawnFromItsOwnRow() {
        float[] logits = {0.3f, 1.2f, -0.4f, 0.9f, 2.0f};
        for (int slot = 0; slot < 4; slot++) {
            float[] probabilities = TokenSampleReference.processedProbabilities(logits, 1.0, 0, 0.0, DataType.FLOAT);
            float uniform = TokenSampleReference.uniform(ROOT, 64L + slot, TokenSampleReference.DRAW_TARGET);
            assertEquals(SampledSpeculationReference.probabilityRowSample(probabilities, uniform),
                    SampledSpeculationReference.drawDraft(logits, DataType.FLOAT, 1.0, 0, 0.0, ROOT, slot),
                    "slot " + slot + " draws Philox row " + (64 + slot));
        }
        assertThrows(IllegalArgumentException.class,
                () -> SampledSpeculationReference.drawDraft(logits, DataType.FLOAT, 1.0, 0, 0.0, ROOT, 32));
    }
}
