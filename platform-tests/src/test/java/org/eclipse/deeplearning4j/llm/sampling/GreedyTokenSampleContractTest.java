/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.sampling;

import org.eclipse.deeplearning4j.llm.generation.sampling.GreedySampler;
import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract.NoValidCandidateException;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Greedy decode paths under the {@code token_sample} greedy contract (masked columns are never
 * candidates, exact ties keep the lowest index, a fully masked row yields {@code V} and is
 * terminal), plus parity of the row-split greedy reductions against the serial host rule.
 *
 * <p>The vocab sizes straddle both split thresholds: the CUDA launcher splits a row across
 * blocks once {@code V >= 256 threads * 8 columns} (4096) and the CPU helper chunks a row once
 * {@code V > 16384}. Every expected token comes from {@link SampledTokenContract#greedyArgmax}
 * over the values read back from the very array that was sampled (so HALF/BFLOAT16 rounding is
 * part of the oracle), never from a second device op.</p>
 */
public class GreedyTokenSampleContractTest {
    private static final String NO_CANDIDATE = "Every logit in the row is masked";

    // ---------------------------------------------------------------- GreedySampler

    @ParameterizedTest(name = "GreedySampler: fully masked {0} row is terminal")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    public void greedySamplerFullyMaskedRowThrowsNoCandidate(DataType dt) {
        double sentinel = SampledTokenContract.maskSentinel(dt);
        try (INDArray row = Nd4j.valueArrayOf(new long[]{1, 9}, sentinel, dt)) {
            NoValidCandidateException e = assertThrows(NoValidCandidateException.class,
                    () -> new GreedySampler().sample(row));
            assertEquals(9, e.getVocabSize());
            assertTrue(e.getMessage().contains(NO_CANDIDATE), e.getMessage());
            assertTrue(e.getMessage().startsWith("GreedySampler: token_sample returned token 9"), e.getMessage());
        }
    }

    @Test
    public void greedySamplerSkipsMaskedColumnsInsteadOfReturningZero() {
        // Old argmax picked index 0 here only by accident of the tie rule; the contract picks the
        // single finite column, however negative.
        float[] values = {Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, -1e30f, Float.NEGATIVE_INFINITY};
        try (INDArray row = Nd4j.createFromArray(values)) {
            assertEquals(2, new GreedySampler().sample(row));
        }
        float[] ties = {1f, 5f, 2f, 5f};
        try (INDArray row = Nd4j.createFromArray(ties)) {
            assertEquals(1, new GreedySampler().sample(row), "exact ties keep the lowest index");
        }
    }

    @Test
    public void greedySamplerBatchRejectsAnyFullyMaskedRow() {
        int vocab = 6;
        float[] flat = new float[3 * vocab];
        flat[4] = 3f;                                                           // row 0 -> 4
        Arrays.fill(flat, vocab, 2 * vocab, Float.NEGATIVE_INFINITY);           // row 1: no candidate
        flat[2 * vocab + 1] = 7f;                                               // row 2 -> 1
        try (INDArray logits = Nd4j.create(flat, new long[]{3, vocab}, DataType.FLOAT)) {
            NoValidCandidateException e = assertThrows(NoValidCandidateException.class,
                    () -> new GreedySampler().sampleBatch(logits));
            assertEquals(vocab, e.getVocabSize());
            assertTrue(e.getMessage().contains(NO_CANDIDATE), e.getMessage());
        }
        flat[vocab + 2] = -1e30f;                                               // row 1 gets one candidate
        try (INDArray logits = Nd4j.create(flat, new long[]{3, vocab}, DataType.FLOAT)) {
            assertArrayEquals(new int[]{4, 2, 1}, new GreedySampler().sampleBatch(logits));
        }
    }

    @Test
    public void greedyCandidatesRank3UsesLastPositionAndChecksEveryRow() {
        int batch = 2, seq = 3, vocab = 5;
        float[] flat = new float[batch * seq * vocab];
        Random rng = new Random(11);
        for (int i = 0; i < flat.length; i++) {
            flat[i] = rng.nextFloat();
        }
        // Last position: row 0 -> 3, row 1 fully masked.
        int last0 = (0 * seq + seq - 1) * vocab;
        int last1 = (1 * seq + seq - 1) * vocab;
        flat[last0 + 3] = 50f;
        Arrays.fill(flat, last1, last1 + vocab, Float.NEGATIVE_INFINITY);
        try (INDArray logits = Nd4j.create(flat, new long[]{batch, seq, vocab}, DataType.FLOAT)) {
            long[] tokens = SamplerUtils.greedyTokens(logits);
            assertArrayEquals(new long[]{3, vocab}, tokens);
            assertThrows(NoValidCandidateException.class,
                    () -> SamplerUtils.greedyCandidates(logits, "rank3", 4));
            INDArray lastPos = logits.get(NDArrayIndex.all(), NDArrayIndex.point(seq - 1), NDArrayIndex.all());
            assertArrayEquals(tokens, SamplerUtils.greedyTokens(lastPos),
                    "a row-strided [B,V] view of the last position samples the same tokens");
        }
    }

    // ---------------------------------------------------------------- split-path parity

    static Stream<Arguments> splitCases() {
        return Stream.of(
                Arguments.of(DataType.FLOAT, 1, 4095),
                Arguments.of(DataType.FLOAT, 1, 4096),
                Arguments.of(DataType.FLOAT, 1, 3 * 4096 + 7),
                Arguments.of(DataType.FLOAT, 1, 16384),
                Arguments.of(DataType.FLOAT, 1, 16385),
                Arguments.of(DataType.FLOAT, 1, 151_936),
                Arguments.of(DataType.FLOAT, 1, 262_147),
                Arguments.of(DataType.FLOAT, 3, 2 * 16384 + 1),
                Arguments.of(DataType.FLOAT, 100, 20_000),
                Arguments.of(DataType.FLOAT, 300, 4_200),
                Arguments.of(DataType.DOUBLE, 2, 40_001),
                Arguments.of(DataType.HALF, 1, 151_936),
                Arguments.of(DataType.HALF, 4, 33_000),
                Arguments.of(DataType.BFLOAT16, 1, 262_147),
                Arguments.of(DataType.BFLOAT16, 4, 33_000));
    }

    @ParameterizedTest(name = "{0} B={1} V={2}")
    @MethodSource("splitCases")
    public void splitGreedyMatchesSerialHostRule(DataType dt, int batch, int vocab) {
        float sentinel = (float) SampledTokenContract.maskSentinel(dt);
        float[] flat = new float[batch * vocab];
        Random rng = new Random(31L * vocab + batch);
        for (int b = 0; b < batch; b++) {
            int base = b * vocab;
            for (int v = 0; v < vocab; v++) {
                flat[base + v] = rng.nextFloat() * 20f - 10f;
            }
            switch (b % 4) {
                case 0:
                    // Cross-chunk tie: the same maximum in the first and the last column.
                    flat[base] = 100f;
                    flat[base + vocab - 1] = 100f;
                    break;
                case 1:
                    // Maximum in the last column only; a masked prefix covers the first half.
                    Arrays.fill(flat, base, base + vocab / 2, sentinel);
                    flat[base + vocab - 1] = 100f;
                    break;
                case 2:
                    // Every column masked except the last: earlier chunks have no candidate.
                    Arrays.fill(flat, base, base + vocab - 1, sentinel);
                    flat[base + vocab - 1] = -9f;
                    break;
                default:
                    // Fully masked row: no-candidate id V.
                    Arrays.fill(flat, base, base + vocab, sentinel);
                    break;
            }
        }
        try (INDArray f32 = Nd4j.create(flat, new long[]{batch, vocab}, DataType.FLOAT);
             INDArray logits = dt == DataType.FLOAT ? f32.dup() : f32.castTo(dt)) {
            long[] expected = hostGreedy(logits, dt);
            long[] actual = SamplerUtils.greedyTokens(logits);
            assertArrayEquals(expected, actual, dt + " B=" + batch + " V=" + vocab);
            for (int b = 0; b < batch; b++) {
                long want = b % 4 == 0 ? 0 : b % 4 == 3 ? vocab : vocab - 1;
                assertEquals(want, actual[b], "row " + b + " (case " + (b % 4) + ")");
            }
            if (batch == 1) {
                assertEquals(expected[0], SamplerUtils.greedyToken(logits), "rank-1 path");
            }
        }
    }

    @Test
    public void splitGreedyOnColumnStridedViewMatchesHostRule() {
        int batch = 3, vocab = 3 * 16384 + 11;
        Random rng = new Random(5);
        float[] flat = new float[vocab * batch];
        for (int i = 0; i < flat.length; i++) {
            flat[i] = rng.nextFloat();
        }
        // [V, B] c-order, transposed -> [B, V] view with element stride B and row stride 1.
        try (INDArray vb = Nd4j.create(flat, new long[]{vocab, batch}, DataType.FLOAT)) {
            vb.putScalar(new long[]{vocab - 2, 0}, 9f);
            vb.putScalar(new long[]{17, 1}, 9f);
            vb.putScalar(new long[]{vocab - 1, 1}, 9f);
            for (int v = 0; v < vocab; v++) {
                vb.putScalar(new long[]{v, 2}, Float.NEGATIVE_INFINITY);
            }
            INDArray view = vb.transpose();
            assertArrayEquals(new long[]{vocab - 2, 17, vocab}, SamplerUtils.greedyTokens(view));
            assertArrayEquals(hostGreedy(view, DataType.FLOAT), SamplerUtils.greedyTokens(view));
        }
    }

    @Test
    public void splitGreedyWritesStridedCallerOutput() {
        int batch = 4, vocab = 2 * 16384 + 3;
        Random rng = new Random(9);
        float[] flat = new float[batch * vocab];
        for (int i = 0; i < flat.length; i++) {
            flat[i] = rng.nextFloat();
        }
        for (int b = 0; b < batch; b++) {
            flat[b * vocab + (b * 7919) % vocab] = 42f;
        }
        try (INDArray logits = Nd4j.create(flat, new long[]{batch, vocab}, DataType.FLOAT);
             INDArray backing = Nd4j.valueArrayOf(new long[]{2 * batch}, -7L, DataType.INT64)) {
            INDArray strided = backing.get(NDArrayIndex.interval(0, 2, 2 * batch));
            assertEquals(2L, strided.stride(0), "the caller output must be strided for this test");
            TokenSample op = new TokenSample(logits);
            op.addOutputArgument(strided);
            Nd4j.exec(op);
            long[] all = backing.toLongVector();
            for (int b = 0; b < batch; b++) {
                assertEquals((b * 7919) % vocab, all[2 * b], "token for row " + b);
                assertEquals(-7L, all[2 * b + 1], "gap element " + (2 * b + 1) + " must stay untouched");
            }
        }
    }

    private static long[] hostGreedy(INDArray logits, DataType dt) {
        long batch = logits.size(0);
        long[] out = new long[(int) batch];
        for (int b = 0; b < batch; b++) {
            float[] row = logits.get(NDArrayIndex.point(b), NDArrayIndex.all()).toFloatVector();
            out[b] = SampledTokenContract.greedyArgmax(row, dt);
        }
        return out;
    }
}
