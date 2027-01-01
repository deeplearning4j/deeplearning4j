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

package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.generation.kvcache.SpeculativeKVCacheManager;
import org.eclipse.deeplearning4j.llm.generation.speculative.SpeculativeDecodeLoop;
import org.eclipse.deeplearning4j.llm.generation.speculative.TreeAttentionVerifier;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests for Basalt PR #5325 spare-row 2nd-choice speculative verification, depth-discounted
 * alternate ranking, KV compaction, and accepted-row-only deferred indexer updates.
 */
@Tag(TagNames.JAVA_ONLY)
class SpareRowTwoBranchSpeculativeVerifyTest {

    @Test
    @DisplayName("Alternate selector applies 0.6 pair weight and 0.9^depth discount (Basalt #5325)")
    void testAlternateSelectorRanking() {
        int[] primary = {10, 20, 30};
        int[] alts = {11, 21, 31};
        double[] probs = {0.30, 0.32, 0.35};
        // Scores: pos0 = 0.6*0.30*1.0 = 0.180, pos1 = 0.6*0.32*0.9 = 0.1728, pos2 = 0.6*0.35*0.81 = 0.1701
        TreeAttentionVerifier.SpareRowCandidate best = TreeAttentionVerifier.selectBestAlternate(
                primary, alts, probs,
                TreeAttentionVerifier.DEFAULT_SPARE_ROW_PAIR_WEIGHT,
                TreeAttentionVerifier.DEFAULT_SPARE_ROW_DEPTH_DISCOUNT);
        assertNotNull(best);
        assertEquals(0, best.getForkPos());
        assertEquals(11, best.getAltTokenId());
        assertEquals(0.180, best.getScore(), 1e-9);
    }

    @Test
    @DisplayName("SpareRowPlan builds exact tree attention mask and shared position IDs")
    void testSpareRowPlanMaskAndPositions() {
        long pastSeqLen = 5L;
        int[] primary = {101, 102, 103};
        // Fork at pos 1 (after accepting primary[0]=101): alt row index = 4, parent = flat node 1
        TreeAttentionVerifier.SpareRowPlan plan = TreeAttentionVerifier.buildSpareRowTwoBranchPlan(
                100, primary, 1, 202, pastSeqLen);
        try {
            assertEquals(5, plan.getTreeSize());
            assertEquals(4, plan.getAltRowIndex());
            assertArrayEquals(new int[]{100, 101, 102, 103, 202}, plan.getFlatTokenIds());

            // Position IDs: root=5, p0=6, p1=7, p2=8, alt(child of p0)=7 (shared with p1!)
            long[] pos = plan.getPositionIds().toLongVector();
            assertArrayEquals(new long[]{5, 6, 7, 8, 7}, pos);

            // Attention mask for altRow=4: attends to past [0..4], root (5), p0 (6), self (9); masks p1 (7) and p2 (8)
            INDArray mask = plan.getAttentionMask();
            for (int k = 0; k < pastSeqLen; k++) {
                assertEquals(0.0f, mask.getFloat(0, 0, 4, k), 1e-6f);
            }
            assertEquals(0.0f, mask.getFloat(0, 0, 4, (int) pastSeqLen + 0), 1e-6f);
            assertEquals(0.0f, mask.getFloat(0, 0, 4, (int) pastSeqLen + 1), 1e-6f);
            assertTrue(mask.getFloat(0, 0, 4, (int) pastSeqLen + 2) < -1e4f, "altRow must mask primary row 2");
            assertTrue(mask.getFloat(0, 0, 4, (int) pastSeqLen + 3) < -1e4f, "altRow must mask primary row 3");
            assertEquals(0.0f, mask.getFloat(0, 0, 4, (int) pastSeqLen + 4), 1e-6f);
        } finally {
            plan.close();
        }
    }

    @Test
    @DisplayName("Greedy spare-row hit accepts alternate branch and emits bonus token in one verify pass")
    void testGreedySpareRowHitAndKvCompaction() {
        int vocab = 16;
        int[] primary = {2, 3, 4};
        TreeAttentionVerifier.SpareRowPlan plan = TreeAttentionVerifier.buildSpareRowTwoBranchPlan(
                1, primary, 1, 7, 4L);
        try {
            // Logits [1, 5, 16]:
            // row 0 -> predicts 2 (matches primary[0])
            // row 1 -> predicts 7 (mismatches primary[1]=3, MATCHES alt=7!)
            // row 4 (altRow) -> predicts 9 (bonus token!)
            INDArray logits = Nd4j.zeros(DataType.FLOAT, 1, 5, vocab);
            logits.putScalar(new int[]{0, 0, 2}, 10.0f);
            logits.putScalar(new int[]{0, 1, 7}, 10.0f);
            logits.putScalar(new int[]{0, 2, 4}, 10.0f);
            logits.putScalar(new int[]{0, 3, 5}, 10.0f);
            logits.putScalar(new int[]{0, 4, 9}, 10.0f);

            TreeAttentionVerifier.SpareRowVerificationResult res =
                    TreeAttentionVerifier.verifySpareRowTwoBranch(plan, logits);
            assertTrue(res.isUsedAlternateBranch());
            assertArrayEquals(new int[]{2, 7}, res.getAcceptedTokens());
            assertEquals(9, res.getCorrectionToken());
            assertArrayEquals(new int[]{0, 1, 4}, res.getAcceptedFlatRowIndices());

            // Verify KV cache compaction copies altRow (past+4 = 8) into logical slot (past+2 = 6)
            // and invokes deferred indexer callback ONLY with committed positions [4, 5, 6]
            INDArray kBuf = Nd4j.zeros(DataType.FLOAT, 1, 12, 2, 4);
            kBuf.putScalar(new int[]{0, 8, 0, 0}, 42.5f);
            kBuf.putScalar(new int[]{0, 8, 1, 3}, -7.25f);
            SpeculativeKVCacheManager kvMgr = new SpeculativeKVCacheManager();
            AtomicReference<long[]> indexedPos = new AtomicReference<>();
            long newPos = kvMgr.commitSpareRowAcceptedRows(
                    Map.of("k0", kBuf), res.getAcceptedFlatRowIndices(), 4L, 1, indexedPos::set);

            assertEquals(7L, newPos);
            assertEquals(42.5f, kBuf.getFloat(0, 6, 0, 0), 1e-6f);
            assertEquals(-7.25f, kBuf.getFloat(0, 6, 1, 3), 1e-6f);
            assertArrayEquals(new long[]{4L, 5L, 6L}, indexedPos.get());

            SpeculativeDecodeLoop loop = new SpeculativeDecodeLoop();
            loop.recordSpareRowOutcome(true);
            loop.recordSpareRowOutcome(false);
            assertEquals(2L, loop.getSpareRowAttempts());
            assertEquals(1L, loop.getSpareRowHits());
            assertTrue(loop.getStats().contains("spareRow=1/2"));

            logits.close();
            kBuf.close();
        } finally {
            plan.close();
        }
    }

    @Test
    @DisplayName("Stochastic spare-row verification preserves lossless single-draw rejection & promotes altRow")
    void testStochasticSpareRowHitAndMiss() {
        int vocab = 8;
        int[] primary = {1, 2};
        TreeAttentionVerifier.SpareRowPlan plan = TreeAttentionVerifier.buildSpareRowTwoBranchPlan(
                0, primary, 1, 5, 0L);
        try {
            // [1, 4, 8] target probabilities:
            // row 0: p(1)=1.0 (accept primary[0]=1)
            // row 1: p(2)=0.0, p(5)=1.0 (reject primary[1]=2; residual draws 5 == alt!)
            // row 3 (altRow): p(6)=1.0 (bonus draw = 6!)
            INDArray targetProbs = Nd4j.zeros(DataType.FLOAT, 1, 4, vocab);
            targetProbs.putScalar(new int[]{0, 0, 1}, 1.0f);
            targetProbs.putScalar(new int[]{0, 1, 5}, 1.0f);
            targetProbs.putScalar(new int[]{0, 2, 3}, 1.0f);
            targetProbs.putScalar(new int[]{0, 3, 6}, 1.0f);

            TreeAttentionVerifier.SpareRowVerificationResult hit =
                    TreeAttentionVerifier.verifySpareRowTwoBranchSampled(
                            plan, targetProbs, null, new double[]{0.5, 0.5}, 0.25, 0.25);
            assertTrue(hit.isUsedAlternateBranch());
            assertArrayEquals(new int[]{1, 5}, hit.getAcceptedTokens());
            assertEquals(6, hit.getCorrectionToken());
            assertArrayEquals(new int[]{0, 1, 3}, hit.getAcceptedFlatRowIndices());

            // Now primary matches all the way: altRow must NOT be used
            targetProbs.putScalar(new int[]{0, 1, 5}, 0.0f);
            targetProbs.putScalar(new int[]{0, 1, 2}, 1.0f);
            TreeAttentionVerifier.SpareRowVerificationResult primaryAll =
                    TreeAttentionVerifier.verifySpareRowTwoBranchSampled(
                            plan, targetProbs, null, new double[]{0.5, 0.5}, 0.25, 0.25);
            assertFalse(primaryAll.isUsedAlternateBranch());
            assertArrayEquals(new int[]{1, 2}, primaryAll.getAcceptedTokens());
            assertEquals(3, primaryAll.getCorrectionToken());
            assertArrayEquals(new int[]{0, 1, 2}, primaryAll.getAcceptedFlatRowIndices());

            targetProbs.close();
        } finally {
            plan.close();
        }
    }
}
