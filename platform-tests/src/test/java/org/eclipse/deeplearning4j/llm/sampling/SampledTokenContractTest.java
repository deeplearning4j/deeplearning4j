/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.sampling;

import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract.NoValidCandidateException;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.eclipse.deeplearning4j.llm.generation.speculative.NgramSpeculator;
import org.eclipse.deeplearning4j.llm.generation.speculative.TreeAttentionVerifier;
import org.eclipse.deeplearning4j.llm.generation.speculative.TreeAttentionVerifier.TreeNode;
import org.eclipse.deeplearning4j.llm.generation.speculative.TreeAttentionVerifier.TreeVerificationResult;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Java side of the sampled-token contract: {@code token_sample} yields {@code V} for a fully
 * masked row, and every Java consumer (speculative verifiers, correction tokens, host decode
 * loops) treats {@code V} as the TERMINAL no-candidate signal instead of remapping it to token 0.
 */
public class SampledTokenContractTest {
    private static final String NO_CANDIDATE = "Every logit in the row is masked";

    // ---------------------------------------------------------------- requireCandidate

    @Test
    public void requireCandidatePassesInRangeIds() {
        assertEquals(0, SampledTokenContract.requireCandidate(0, 8, "loop", 0));
        assertEquals(7, SampledTokenContract.requireCandidate(7, 8, "loop", 3));
    }

    @Test
    public void requireCandidateRejectsVocabSizeAsNoCandidate() {
        NoValidCandidateException e = assertThrows(NoValidCandidateException.class,
                () -> SampledTokenContract.requireCandidate(8, 8, "loop", 5));
        assertEquals(8, e.getVocabSize());
        assertEquals(5, e.getStep());
        assertTrue(e.getMessage().contains(NO_CANDIDATE), e.getMessage());
        assertTrue(e.getMessage().startsWith("loop: token_sample returned token 8 at step 5, outside [0,8)"),
                e.getMessage());
    }

    @Test
    public void requireCandidateRejectsOtherOutOfRangeIdsAsInvalid() {
        for (long bad : new long[]{-1, 9, Long.MAX_VALUE}) {
            IllegalStateException e = assertThrows(IllegalStateException.class,
                    () -> SampledTokenContract.requireCandidate(bad, 8, "loop", 0));
            assertFalse(e instanceof NoValidCandidateException, "only id == V is the no-candidate terminal");
            assertFalse(e.getMessage().contains(NO_CANDIDATE), e.getMessage());
        }
    }

    @Test
    public void requireCandidateRejectsNonPositiveVocab() {
        assertThrows(IllegalArgumentException.class, () -> SampledTokenContract.requireCandidate(0, 0, "loop", 0));
        assertThrows(IllegalArgumentException.class, () -> SampledTokenContract.requireCandidate(0, -4, "loop", 0));
    }

    // ---------------------------------------------------------------- mask sentinel

    @Test
    public void maskSentinelMatchesNativeInfOrMax() {
        assertEquals(Double.NEGATIVE_INFINITY, SampledTokenContract.maskSentinel(DataType.FLOAT));
        assertEquals(Double.NEGATIVE_INFINITY, SampledTokenContract.maskSentinel(DataType.DOUBLE));
        assertEquals(-65504.0, SampledTokenContract.maskSentinel(DataType.HALF));
        assertEquals(Float.intBitsToFloat(0xFF7F0000), SampledTokenContract.maskSentinel(DataType.BFLOAT16));
        assertThrows(IllegalArgumentException.class, () -> SampledTokenContract.maskSentinel(DataType.INT32));
    }

    @Test
    public void isMaskedIsDtypeExactAndNanIsMasked() {
        assertTrue(SampledTokenContract.isMasked(Double.NEGATIVE_INFINITY, DataType.FLOAT));
        assertFalse(SampledTokenContract.isMasked(-Float.MAX_VALUE, DataType.FLOAT));
        assertTrue(SampledTokenContract.isMasked(-65504.0, DataType.HALF));
        assertFalse(SampledTokenContract.isMasked(-65472.0, DataType.HALF));
        assertTrue(SampledTokenContract.isMasked(Float.intBitsToFloat(0xFF7F0000), DataType.BFLOAT16));
        assertFalse(SampledTokenContract.isMasked(Float.intBitsToFloat(0xFF7E0000), DataType.BFLOAT16));
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
            assertTrue(SampledTokenContract.isMasked(Double.NaN, dt),
                    "NaN is masked: never a candidate, INC-513f named exception (" + dt + ")");
        }
    }

    // ---------------------------------------------------------------- greedyArgmax

    @ParameterizedTest(name = "fully masked {0} row yields V")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    public void greedyArgmaxFullyMaskedRowYieldsVocabSize(DataType dt) {
        float[] row = new float[6];
        Arrays.fill(row, (float) SampledTokenContract.maskSentinel(dt));
        row[2] = Float.NEGATIVE_INFINITY;
        assertEquals(row.length, SampledTokenContract.greedyArgmax(row, dt));
    }

    @Test
    public void greedyArgmaxSkipsMaskedColumnsAndKeepsLowestTie() {
        float[] row = {Float.NEGATIVE_INFINITY, -Float.MAX_VALUE, -Float.MAX_VALUE};
        assertEquals(1, SampledTokenContract.greedyArgmax(row, DataType.FLOAT),
                "the most negative finite value beats -inf (no remap to 0)");
        float[] ties = {1f, 3f, 2f, 3f};
        assertEquals(1, SampledTokenContract.greedyArgmax(ties, DataType.FLOAT), "ties keep the lowest index");
        float[] half = {-65504f, -65504f, -65472f, -65504f};
        assertEquals(2, SampledTokenContract.greedyArgmax(half, DataType.HALF),
                "only the column above the HALF sentinel is a candidate");
        assertEquals(2, SampledTokenContract.greedyArgmax(half, DataType.FLOAT),
                "-65472 is strictly greater than -65504 in FLOAT as well");
        float[] allHalfSentinel = {-65504f, -65504f, -65504f, -65504f};
        assertEquals(4, SampledTokenContract.greedyArgmax(allHalfSentinel, DataType.HALF),
                "every column is at the HALF sentinel");
        assertEquals(0, SampledTokenContract.greedyArgmax(allHalfSentinel, DataType.FLOAT),
                "for FLOAT logits -65504 is an ordinary finite value");
    }

    @Test
    public void greedyArgmaxEmptyRowYieldsZeroVocab() {
        assertEquals(0, SampledTokenContract.greedyArgmax(new float[0], DataType.FLOAT));
    }

    // ---------------------------------------------------------------- NgramSpeculator

    @Test
    public void ngramCorrectionTokenOnFullyMaskedRowIsVocabSize() {
        float[] masked = new float[5];
        Arrays.fill(masked, Float.NEGATIVE_INFINITY);
        assertEquals(5, NgramSpeculator.getCorrectionToken(masked));
        float[] halfMasked = new float[5];
        Arrays.fill(halfMasked, -65504f);
        assertEquals(5, NgramSpeculator.getCorrectionToken(halfMasked, DataType.HALF));
        assertThrows(NoValidCandidateException.class, () -> SampledTokenContract.requireCandidate(
                NgramSpeculator.getCorrectionToken(masked), masked.length, "ngram", 0));
    }

    @Test
    public void ngramVerificationStopsAtFullyMaskedRow() {
        float[] accept0 = {0f, 9f, 0f, 0f};
        float[] masked = new float[4];
        Arrays.fill(masked, Float.NEGATIVE_INFINITY);
        // Old raw argmax mapped a masked row to token 0, which falsely "accepted" a draft of 0.
        int accepted = NgramSpeculator.verifySpeculation(new int[]{1, 0}, new float[][]{accept0, masked, accept0});
        assertEquals(1, accepted, "a fully masked row has no candidate and cannot accept draft token 0");
        assertEquals(0, NgramSpeculator.verifySpeculation(new int[]{0}, new float[][]{masked, accept0}));
    }

    // ---------------------------------------------------------------- device greedy (token_sample)

    @Test
    public void samplerUtilsGreedyTokenOnFullyMaskedRowIsVocabSize() {
        try (INDArray row = Nd4j.valueArrayOf(new long[]{7}, Float.NEGATIVE_INFINITY, DataType.FLOAT)) {
            assertEquals(7L, SamplerUtils.greedyToken(row));
        }
        try (INDArray rank2 = Nd4j.valueArrayOf(new long[]{1, 7}, Float.NEGATIVE_INFINITY, DataType.FLOAT)) {
            assertEquals(7L, SamplerUtils.greedyToken(rank2));
        }
    }

    @Test
    public void samplerUtilsGreedyTokenMatchesHostRule() {
        float[] row = {Float.NEGATIVE_INFINITY, -Float.MAX_VALUE, -3f, 2f, 2f};
        try (INDArray arr = Nd4j.createFromArray(row)) {
            assertEquals(SampledTokenContract.greedyArgmax(row, DataType.FLOAT), SamplerUtils.greedyToken(arr));
            assertEquals(3L, SamplerUtils.greedyToken(arr));
        }
    }

    // ---------------------------------------------------------------- TreeAttentionVerifier

    @Test
    public void treeVerifierFullyMaskedCorrectionRowIsTerminal() {
        int vocab = 6;
        TreeNode root = new TreeNode(4, 0, null, 0);
        root.addChild(1, 1);
        float[] flat = new float[2 * vocab];
        flat[1] = 10f;                                                          // row 0 accepts child token 1
        Arrays.fill(flat, vocab, 2 * vocab, Float.NEGATIVE_INFINITY);           // row 1: no candidate
        try (INDArray logits = Nd4j.create(flat, new long[]{1, 2, vocab}, DataType.FLOAT)) {
            NoValidCandidateException e = assertThrows(NoValidCandidateException.class,
                    () -> TreeAttentionVerifier.verifyTree(root, 2, logits));
            assertEquals(vocab, e.getVocabSize());
            assertTrue(e.getMessage().contains(NO_CANDIDATE), e.getMessage());
        }
    }

    @Test
    public void treeVerifierControlWithCandidateReturnsCorrection() {
        int vocab = 6;
        TreeNode root = new TreeNode(4, 0, null, 0);
        root.addChild(1, 1);
        float[] flat = new float[2 * vocab];
        flat[1] = 10f;
        Arrays.fill(flat, vocab, 2 * vocab, Float.NEGATIVE_INFINITY);
        flat[vocab + 5] = -1e30f;                                               // the only candidate in row 1
        try (INDArray logits = Nd4j.create(flat, new long[]{1, 2, vocab}, DataType.FLOAT)) {
            TreeVerificationResult result = TreeAttentionVerifier.verifyTree(root, 2, logits);
            assertArrayEquals(new int[]{1}, result.getAcceptedTokens());
            assertEquals(5, result.getCorrectionToken());
        }
    }
}
