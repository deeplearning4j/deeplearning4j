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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ProbabilityRowSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SpeculativeVerify;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The seeded entry points of speculative_verify and probability_row_sample draw their Philox uniforms
 * tokenSampleUniform(rootSeed, row, draw target) inside the kernel instead of storing them in a per-call uniforms
 * array first. The draw must be bit-identical: every result here is held exactly to
 * {@link SampledSpeculationReference} over {@link SampledSpeculationReference#uniforms}, the host draw.
 *
 * <p>The class uses only the public ops, so it runs unchanged on the jars from before and after the change: green on
 * both against the one oracle is the before-vs-after golden. Every case names the backend whose helper it runs; it is
 * skipped only outside that backend's own batch.</p>
 */
public class SpeculativeVerifySeededDrawGoldenTest {
    /** 300 spans several chunks of the CUDA cooperative draw at any registry block size up to 256. */
    private static final int[] VOCABS = {7, 300};

    @ParameterizedTest(name = "speculative_verify seeded draw golden/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void seededVerificationMatchesTheHostDrawOverKVocabAndRowBase(String backend) {
        requireBackend(backend);
        Random random = new Random(20261210L);
        int cases = 0;
        for (int k : new int[] {1, 2, 3, 5, 8}) {
            for (int vocab : VOCABS) {
                for (long rowBase : new long[] {1L, 4L, 1000L}) {
                    for (long s = 1; s <= 6; s++) {
                        long root = root(s * 97L + k * 13L + vocab);
                        float[][] target = randomRows(random, k + 1, vocab);
                        long[] drafts = new long[k];
                        for (int r = 0; r < k; r++) drafts[r] = random.nextInt(vocab);
                        String what = "K " + k + ", V " + vocab + ", rowBase " + rowBase + ", root " + root;
                        assertVerification(target, null, drafts, root, rowBase, what + ", point-mass drafts");
                        float[][] draft = randomRows(random, k, vocab);
                        for (int r = 0; r < k; r++) draft[r][(int) drafts[r]] += 0.05f;  // the draft lies in q's support
                        normalize(draft);
                        assertVerification(target, draft, drafts, root, rowBase, what + ", stochastic drafts");
                        cases += 2;
                    }
                }
            }
        }
        assertEquals(5 * VOCABS.length * 3 * 6 * 2, cases);
    }

    @ParameterizedTest(name = "probability_row_sample seeded draw golden/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void seededRowSampleMatchesTheHostDrawOverRowsVocabAndFirstRow(String backend) {
        requireBackend(backend);
        Random random = new Random(20261211L);
        for (int rows : new int[] {1, 3, 17}) {
            for (int vocab : VOCABS) {
                for (long firstRow : new long[] {0L, 1L, 77L}) {
                    for (long s = 1; s <= 6; s++) {
                        long root = root(s * 89L + rows * 7L + vocab);
                        float[][] weights = randomRows(random, rows, vocab);
                        INDArray probabilities = Nd4j.create(flatten(weights), new long[] {rows, vocab}, DataType.FLOAT);
                        long[] actual = Nd4j.exec(new ProbabilityRowSample(probabilities, root, firstRow))[0]
                                .dup('c').data().asLong();
                        float[] u = SampledSpeculationReference.uniforms(root, firstRow, rows);
                        long[] expected = new long[rows];
                        for (int r = 0; r < rows; r++) expected[r] = SampledSpeculationReference.probabilityRowSample(weights[r], u[r]);
                        assertArrayEquals(expected, actual,
                                "rows " + rows + ", V " + vocab + ", firstRow " + firstRow + ", root " + root);
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------------------------------

    private static void assertVerification(float[][] target, float[][] draft, long[] drafts, long root, long rowBase,
                                           String what) {
        int k = drafts.length;
        int vocab = target[0].length;
        INDArray targetArray = Nd4j.create(flatten(target), new long[] {1, k + 1, vocab}, DataType.FLOAT);
        INDArray ids = Nd4j.createFromArray(drafts);
        INDArray[] out = draft == null
                ? Nd4j.exec(new SpeculativeVerify(targetArray, ids, root, rowBase))
                : Nd4j.exec(new SpeculativeVerify(targetArray,
                        Nd4j.create(flatten(draft), new long[] {1, k, vocab}, DataType.FLOAT), ids, root, rowBase));
        Verification expected = SampledSpeculationReference.verify(target, draft, drafts,
                SampledSpeculationReference.uniforms(root, rowBase, k + 1));
        long[] tokens = out[0].dup('c').data().asLong();
        assertArrayEquals(expected.tokens, tokens, what + ": tokens " + Arrays.toString(tokens) + ", reference " + expected);
        assertEquals(expected.numAccepted, out[1].getLong(0), what + ": accepted, reference " + expected);
    }

    private static long root(long s) {
        return TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(5_551_212L + s), s);
    }

    /** {@code count} rows of {@code vocab} normalized weights, about a quarter of them zero, never an all-zero row. */
    private static float[][] randomRows(Random random, int count, int vocab) {
        float[][] rows = new float[count][vocab];
        for (int r = 0; r < count; r++) {
            for (int v = 0; v < vocab; v++) rows[r][v] = random.nextInt(4) == 0 ? 0.0f : random.nextFloat() + 0.01f;
            rows[r][random.nextInt(vocab)] += 0.01f;
        }
        normalize(rows);
        return rows;
    }

    private static void normalize(float[][] rows) {
        for (float[] row : rows) {
            float sum = 0.0f;
            for (float w : row) sum += w;
            assertTrue(sum > 0.0f, "a row carries mass");
            for (int v = 0; v < row.length; v++) row[v] /= sum;
        }
    }

    private static float[] flatten(float[][] rows) {
        int vocab = rows[0].length;
        float[] flat = new float[rows.length * vocab];
        for (int r = 0; r < rows.length; r++) System.arraycopy(rows[r], 0, flat, r * vocab, vocab);
        return flat;
    }

    /** Skips outside {@code backend}'s own batch; inside it the case runs, and the CUDA batch must hold a device. */
    private static void requireBackend(String backend) {
        String here = Nd4j.getBackend().getBackendId();
        assumeTrue(backend.equals(here),
                "the " + backend + " case runs in the nd4j-" + backend + " batch; this batch is " + here);
        if ("cuda".equals(backend))
            assertTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 0, "the nd4j-cuda batch has no CUDA device");
    }
}
