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
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ProbabilityRowSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SpeculativeVerify;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSampleProbabilities;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies the multi-SM split-vocab CUDA paths for {@link TokenSampleProbabilities},
 * {@link ProbabilityRowSample}, and {@link SpeculativeVerify} at large LLM vocabularies
 * ({@code V = 16,384} and Qwen3.8's {@code V = 248,320}) against {@link SampledSpeculationReference}.
 */
public class SpeculativeSplitVocabParityTest {

    @Test
    public void largeVocabTokenSampleProbabilitiesMatchesExactSoftmaxAndSentinels() {
        final int[] vocabs = {16_384, 248_320};
        final double temperature = 0.7;
        final float invTemp = (float) (1.0 / temperature);
        final Random rng = new Random(20261219L);

        for (int vocab : vocabs) {
            for (int batch : new int[] {1, 5}) {
                float[] raw = new float[batch * vocab];
                for (int b = 0; b < batch; b++) {
                    int base = b * vocab;
                    for (int v = 0; v < vocab; v++) {
                        // Sparse peaks plus broad noise, matching real LLM logit distributions.
                        raw[base + v] = (rng.nextFloat() - 0.5f) * 6.0f;
                    }
                    raw[base + (b * 131 + 17) % vocab] = 11.5f;
                    raw[base + (b * 701 + 99) % vocab] = 10.8f;
                    raw[base + (b * 997 + 3) % vocab] = Float.NEGATIVE_INFINITY;
                }
                INDArray logits = Nd4j.create(raw, new long[] {batch, vocab}, DataType.FLOAT);
                INDArray probs = Nd4j.exec(new TokenSampleProbabilities(logits, temperature, 0, 1.0))[0];
                float[] got = probs.dup('c').data().asFloat();

                for (int b = 0; b < batch; b++) {
                    int base = b * vocab;
                    float max = -Float.MAX_VALUE;
                    for (int v = 0; v < vocab; v++) {
                        float x = raw[base + v];
                        float s = Float.isFinite(x) ? x * invTemp : Float.NEGATIVE_INFINITY;
                        if (s > max) max = s;
                    }
                    double sum = 0.0;
                    double[] w = new double[vocab];
                    for (int v = 0; v < vocab; v++) {
                        float x = raw[base + v];
                        if (Float.isFinite(x)) {
                            w[v] = Math.exp(x * invTemp - max);
                            sum += w[v];
                        }
                    }
                    double gotSum = 0.0;
                    double maxAbsErr = 0.0;
                    for (int v = 0; v < vocab; v++) {
                        gotSum += got[base + v];
                        double expP = w[v] / sum;
                        double err = Math.abs(got[base + v] - expP);
                        if (err > maxAbsErr) maxAbsErr = err;
                        if (!Float.isFinite(raw[base + v])) {
                            assertEquals(0.0f, got[base + v], "sentinel -inf must map to exact 0");
                        }
                    }
                    assertEquals(1.0, gotSum, 1e-4, "row sum V=" + vocab + " b=" + b);
                    assertTrue(maxAbsErr < 1e-5, "maxAbsErr=" + maxAbsErr + " V=" + vocab + " b=" + b);
                }

                // All -inf row must produce exact all-zero probabilities (no NaN).
                float[] negInf = new float[vocab];
                java.util.Arrays.fill(negInf, Float.NEGATIVE_INFINITY);
                INDArray negInfArr = Nd4j.create(negInf, new long[] {1, vocab}, DataType.FLOAT);
                float[] gotZero = Nd4j.exec(new TokenSampleProbabilities(negInfArr, temperature, 0, 1.0))[0]
                        .dup('c').data().asFloat();
                for (int v = 0; v < vocab; v++) {
                    assertEquals(0.0f, gotZero[v], "all -inf row must yield 0 at v=" + v);
                }
            }
        }
    }

    @Test
    public void largeVocabProbabilityRowSampleAndSpeculativeVerifyMatchReference() {
        final int[] vocabs = {16_384, 248_320};
        final int k = 4;
        final Random rng = new Random(20261220L);

        for (int vocab : vocabs) {
            float[][] target = sparsePeakedRows(rng, k + 1, vocab);
            float[][] draft = sparsePeakedRows(rng, k, vocab);
            long[] drafts = new long[k];
            for (int r = 0; r < k; r++) {
                // Pick a high-mass token in draft[r] support.
                int best = 0;
                for (int v = 1; v < vocab; v++) {
                    if (draft[r][v] > draft[r][best]) best = v;
                }
                drafts[r] = best;
            }

            long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(991_234L + vocab), 7L);
            // 1. ProbabilityRowSample (rows=1 and rows=k+1)
            INDArray target2d = Nd4j.create(flatten(target), new long[] {k + 1, vocab}, DataType.FLOAT);
            long[] gotRows = Nd4j.exec(new ProbabilityRowSample(target2d, root, 64L))[0].dup('c').data().asLong();
            float[] uRows = SampledSpeculationReference.uniforms(root, 64L, k + 1);
            for (int r = 0; r <= k; r++) {
                long exp = SampledSpeculationReference.probabilityRowSample(target[r], uRows[r]);
                assertEquals(exp, gotRows[r], "ProbabilityRowSample V=" + vocab + " r=" + r);
            }

            // 2. SpeculativeVerify (stochastic drafts + point-mass drafts, seeded)
            INDArray target3d = Nd4j.create(flatten(target), new long[] {1, k + 1, vocab}, DataType.FLOAT);
            INDArray draft3d = Nd4j.create(flatten(draft), new long[] {1, k, vocab}, DataType.FLOAT);
            INDArray draftIds = Nd4j.createFromArray(drafts);

            for (long step = 0; step < 6; step++) {
                long stepRoot = TokenSampleReference.resolveStepSeed(
                        TokenSampleReference.resolveSeed(777_001L + vocab), step);
                float[] uniforms = SampledSpeculationReference.uniforms(stepRoot, 1L, k + 1);

                // Stochastic drafts
                INDArray[] stochOut = Nd4j.exec(new SpeculativeVerify(target3d, draft3d, draftIds, stepRoot, 1L));
                Verification expStoch = SampledSpeculationReference.verify(target, draft, drafts, uniforms);
                assertArrayEquals(expStoch.tokens, stochOut[0].dup('c').data().asLong(),
                        "stochastic SpeculativeVerify V=" + vocab + " step=" + step);
                assertEquals(expStoch.numAccepted, stochOut[1].getLong(0),
                        "stochastic numAccepted V=" + vocab + " step=" + step);

                // Point-mass drafts
                INDArray[] pmOut = Nd4j.exec(new SpeculativeVerify(target3d, draftIds, stepRoot, 1L));
                Verification expPm = SampledSpeculationReference.verify(target, null, drafts, uniforms);
                assertArrayEquals(expPm.tokens, pmOut[0].dup('c').data().asLong(),
                        "point-mass SpeculativeVerify V=" + vocab + " step=" + step);
                assertEquals(expPm.numAccepted, pmOut[1].getLong(0),
                        "point-mass numAccepted V=" + vocab + " step=" + step);
            }
        }
    }

    private static float[][] sparsePeakedRows(Random rng, int rows, int vocab) {
        float[][] out = new float[rows][vocab];
        for (int r = 0; r < rows; r++) {
            float sum = 0.0f;
            // Put 64 distinct positive weights spread across the entire vocab (hitting multiple split chunks).
            for (int i = 0; i < 64; i++) {
                int idx = (i * (vocab / 64) + rng.nextInt(Math.max(1, vocab / 128))) % vocab;
                float w = 0.01f + rng.nextFloat();
                out[r][idx] += w;
                sum += w;
            }
            for (int v = 0; v < vocab; v++) {
                if (out[r][v] > 0.0f) out[r][v] /= sum;
            }
        }
        return out;
    }

    private static float[] flatten(float[][] rows) {
        int cols = rows[0].length;
        float[] flat = new float[rows.length * cols];
        for (int r = 0; r < rows.length; r++) {
            System.arraycopy(rows[r], 0, flat, r * cols, cols);
        }
        return flat;
    }
}
