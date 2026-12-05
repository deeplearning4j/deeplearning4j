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

import org.eclipse.deeplearning4j.llm.generation.SameDiffMemoryUtils;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Model-free tests of the n-gram speculative commit bookkeeping of
 * {@link VisionLanguageModel#generateBatch}: how many tokens a verify pass commits, where the KV cache
 * is cut and what {@code pastSeqLen} becomes afterwards. The end-to-end equivalence with greedy decoding
 * is {@link VisionLanguageModelSpeculativeEquivalenceTest}.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class SpeculativeCommitTest extends BaseNd4jTestWithBackends {

    private static final boolean[] ACTIVE = {false};

    @Test
    public void draftBudgetKeepsTheCommitWithinMaxNewTokens() {
        assertEquals(5, SpeculativeCommit.draftBudget(5, 0, 100));
        // step 5 of 10 has recorded the 6th token: a commit of K + 1 more tokens must end at the 10th
        assertEquals(3, SpeculativeCommit.draftBudget(5, 5, 10));
        assertEquals(1, SpeculativeCommit.draftBudget(5, 7, 10));
        // one token left: only the plain step, no draft
        assertEquals(0, SpeculativeCommit.draftBudget(5, 8, 10));
        assertEquals(0, SpeculativeCommit.draftBudget(5, 9, 10));
        assertEquals(0, SpeculativeCommit.draftBudget(0, 0, 10));

        for (int max = 1; max <= 12; max++) {
            for (int step = 0; step < max; step++) {
                for (int proposed = 0; proposed <= 6; proposed++) {
                    int k = SpeculativeCommit.draftBudget(proposed, step, max);
                    String at = "max=" + max + " step=" + step + " proposed=" + proposed;
                    assertTrue(k >= 0 && k <= proposed, at);
                    if (k > 0) {
                        assertTrue(step + 1 + k + 1 <= max, "the commit of " + at + " overruns the budget");
                    }
                    if (k < proposed) {
                        assertTrue(step + 1 + (k + 1) + 1 > max, "one more draft would still fit: " + at);
                    }
                }
            }
        }
    }

    @Test
    public void everyDraftAcceptedCommitsTheBonusTokenToo() {
        int[][] drafts = {{7, 8, 9}};
        int[][] verified = {{7, 8, 9, 4}};
        SpeculativeCommit commit = SpeculativeCommit.resolve(drafts, verified, ACTIVE, 3, 15);

        assertEquals(3, commit.draftLength());
        assertEquals(3, commit.acceptedDrafts());
        assertEquals(4, commit.committedCount());
        assertArrayEquals(new int[]{7}, commit.tokensAt(0));
        assertArrayEquals(new int[]{8}, commit.tokensAt(1));
        assertArrayEquals(new int[]{9}, commit.tokensAt(2));
        assertArrayEquals(new int[]{4}, commit.tokensAt(3));
        // L + recorded token + 3 accepted drafts; the bonus token is fed by the next iteration
        assertEquals(15 + 3 + 1, commit.committedCacheLength());
    }

    @Test
    public void firstMismatchCommitsTheModelsTokenAndDropsTheRest() {
        int[][] drafts = {{7, 8, 9}};
        // row 1 disagrees with draft 8; the later agreement of row 2 must not count
        int[][] verified = {{7, 5, 9, 4}};
        SpeculativeCommit commit = SpeculativeCommit.resolve(drafts, verified, ACTIVE, 3, 15);

        assertEquals(1, commit.acceptedDrafts());
        assertEquals(2, commit.committedCount());
        assertArrayEquals(new int[]{7}, commit.tokensAt(0));
        assertArrayEquals(new int[]{5}, commit.tokensAt(1));
        assertEquals(15 + 1 + 1, commit.committedCacheLength());
    }

    @Test
    public void fullRejectionStillCommitsOneTokenAndKeepsOnlyTheRecordedTokenRow() {
        int[][] drafts = {{7, 8, 9}};
        int[][] verified = {{2, 8, 9, 4}};
        SpeculativeCommit commit = SpeculativeCommit.resolve(drafts, verified, ACTIVE, 3, 15);

        assertEquals(0, commit.acceptedDrafts());
        assertEquals(1, commit.committedCount());
        assertArrayEquals(new int[]{2}, commit.tokensAt(0));
        // only the recorded greedy token's row survives, not the three rejected draft rows
        assertEquals(15 + 1, commit.committedCacheLength());
    }

    @Test
    public void batchCommitsTheMinimumAcceptedLengthWithEachSequencesOwnTokens() {
        int[][] drafts = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
        // accepted prefixes: 3, 1, 2
        int[][] verified = {{1, 2, 3, 0}, {4, 0, 6, 1}, {7, 8, 0, 2}};
        SpeculativeCommit commit = SpeculativeCommit.resolve(drafts, verified, new boolean[3], 3, 20);

        assertEquals(1, commit.acceptedDrafts());
        assertEquals(2, commit.committedCount());
        assertArrayEquals(new int[]{1, 4, 7}, commit.tokensAt(0));
        // sequence 1 takes its correction token, the others the (identical) model token
        assertArrayEquals(new int[]{2, 0, 8}, commit.tokensAt(1));
        assertEquals(20 + 1 + 1, commit.committedCacheLength());
    }

    @Test
    public void finishedSequencesNeverConstrainAcceptance() {
        int[][] drafts = {{1, 2, 3}, new int[0]};
        int[][] verified = {{1, 2, 3, 5}, {99, 99, 99, 99}};
        SpeculativeCommit commit = SpeculativeCommit.resolve(drafts, verified, new boolean[]{false, true}, 3, 8);

        assertEquals(3, commit.acceptedDrafts());
        assertEquals(4, commit.committedCount());
        assertEquals(5, commit.tokensAt(3)[0]);
        assertEquals(8 + 3 + 1, commit.committedCacheLength());
    }

    @Test
    public void cacheLengthAndPositionsFollowTheCommitAcrossRepeatedVerifyPasses() {
        // The decode loop invariant: the cache holds every committed position except the last token.
        long promptLength = 11;
        for (int draftLength = 1; draftLength <= 5; draftLength++) {
            for (int accepted = 0; accepted <= draftLength; accepted++) {
                int[] draft = new int[draftLength];
                int[] verified = new int[draftLength + 1];
                for (int i = 0; i < draftLength; i++) {
                    draft[i] = 100 + i;
                }
                for (int row = 0; row <= draftLength; row++) {
                    // the model reproduces the first `accepted` drafts, then disagrees
                    verified[row] = row < accepted ? draft[row] : 200 + row;
                }

                // tokens recorded so far, the last one (just recorded by the greedy pass) not in the cache
                for (int recorded = 4; recorded <= 40; recorded += 9) {
                    long cacheAfterGreedyPass = promptLength + recorded - 1;
                    SpeculativeCommit commit = SpeculativeCommit.resolve(new int[][]{draft},
                            new int[][]{verified}, ACTIVE, draftLength, cacheAfterGreedyPass);

                    String at = "K=" + draftLength + " accepted=" + accepted + " recorded=" + recorded;
                    assertEquals(accepted, commit.acceptedDrafts(), at);
                    long recordedAfter = recorded + commit.committedCount();
                    // the next iteration feeds the last committed token at exactly this position
                    assertEquals(promptLength + recordedAfter - 1, commit.committedCacheLength(), at);
                    // rejected draft rows are never kept
                    assertTrue(commit.committedCacheLength() <= cacheAfterGreedyPass + draftLength + 1, at);
                    if (accepted < draftLength) {
                        assertTrue(commit.committedCacheLength() < cacheAfterGreedyPass + draftLength + 1, at);
                    }
                }
            }
        }
    }

    @Test
    public void leadingMatchesStopsAtTheFirstMismatch() {
        assertEquals(0, SpeculativeCommit.leadingMatches(new int[]{1, 2}, new int[]{9, 2, 3}, 2));
        assertEquals(1, SpeculativeCommit.leadingMatches(new int[]{1, 2}, new int[]{1, 9, 2}, 2));
        assertEquals(2, SpeculativeCommit.leadingMatches(new int[]{1, 2, 3}, new int[]{1, 2, 3, 4}, 2));
    }

    @Test
    public void malformedVerifyPassesAreRejected() {
        int[][] drafts = {{1, 2, 3}};
        assertThrows(IllegalArgumentException.class,
                () -> SpeculativeCommit.resolve(drafts, new int[][]{{1, 2, 3, 4}}, ACTIVE, 0, 5));
        // K drafts need K + 1 verified rows
        assertThrows(IllegalArgumentException.class,
                () -> SpeculativeCommit.resolve(drafts, new int[][]{{1, 2, 3}}, ACTIVE, 3, 5));
        // fewer drafts than the verified length
        assertThrows(IllegalArgumentException.class,
                () -> SpeculativeCommit.resolve(new int[][]{{1, 2}}, new int[][]{{1, 2, 3, 4}}, ACTIVE, 3, 5));
        // nothing active
        assertThrows(IllegalArgumentException.class,
                () -> SpeculativeCommit.resolve(drafts, new int[][]{{1, 2, 3, 4}}, new boolean[]{true}, 3, 5));
        // batch size disagreement
        assertThrows(IllegalArgumentException.class,
                () -> SpeculativeCommit.resolve(drafts, new int[][]{{1, 2, 3, 4}, {1, 2, 3, 4}}, ACTIVE, 3, 5));

        SpeculativeCommit commit = SpeculativeCommit.resolve(drafts, new int[][]{{1, 2, 3, 4}}, ACTIVE, 3, 5);
        assertThrows(IndexOutOfBoundsException.class, () -> commit.tokensAt(-1));
        assertThrows(IndexOutOfBoundsException.class, () -> commit.tokensAt(commit.committedCount()));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void trimKeepsExactlyTheCommittedPrefixAsAnIndependentCopy(Nd4jBackend backend) {
        long batch = 2;
        long heads = 3;
        long fedLength = 7;
        long dim = 4;
        INDArray present = positionCodedCache(batch, heads, fedLength, dim);

        long keepLength = 5;
        INDArray kept = SpeculativeCommit.trimToCommitted(present, fedLength, keepLength);

        assertNotSame(present, kept);
        assertArrayEquals(new long[]{batch, heads, keepLength, dim}, kept.shape());
        // the original is freed by the loop right after the adoption; the kept copy must not depend on it
        SameDiffMemoryUtils.safeClose(present);
        for (long b = 0; b < batch; b++) {
            for (long h = 0; h < heads; h++) {
                for (long s = 0; s < keepLength; s++) {
                    for (long d = 0; d < dim; d++) {
                        assertEquals(code(b, h, s, d), kept.getFloat(b, h, s, d), 0.0f,
                                "kept[" + b + "," + h + "," + s + "," + d + "]");
                    }
                }
            }
        }
        SameDiffMemoryUtils.safeClose(kept);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void keepingEveryPositionReturnsTheOriginalTensor(Nd4jBackend backend) {
        INDArray present = positionCodedCache(1, 2, 6, 3);
        assertSame(present, SpeculativeCommit.trimToCommitted(present, 6, 6));
        SameDiffMemoryUtils.safeClose(present);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void trimRejectsAPresentTensorThatIsNotTheFedCache(Nd4jBackend backend) {
        INDArray present = positionCodedCache(1, 2, 6, 3);
        // the verify pass must have produced cache + K + 1 positions
        assertThrows(IllegalStateException.class, () -> SpeculativeCommit.trimToCommitted(present, 7, 4));
        assertThrows(IllegalArgumentException.class, () -> SpeculativeCommit.trimToCommitted(present, 6, 0));
        assertThrows(IllegalArgumentException.class, () -> SpeculativeCommit.trimToCommitted(present, 6, 7));
        INDArray rank3 = Nd4j.zeros(DataType.FLOAT, 2, 6, 3);
        assertThrows(IllegalStateException.class, () -> SpeculativeCommit.trimToCommitted(rank3, 6, 4));
        SameDiffMemoryUtils.safeClose(present);
        SameDiffMemoryUtils.safeClose(rank3);
    }

    /** A {@code [batch, heads, seq, dim]} tensor whose every element encodes its own coordinates. */
    private static INDArray positionCodedCache(long batch, long heads, long length, long dim) {
        INDArray cache = Nd4j.zeros(DataType.FLOAT, batch, heads, length, dim);
        for (long b = 0; b < batch; b++) {
            for (long h = 0; h < heads; h++) {
                for (long s = 0; s < length; s++) {
                    for (long d = 0; d < dim; d++) {
                        cache.putScalar(new long[]{b, h, s, d}, code(b, h, s, d));
                    }
                }
            }
        }
        return cache;
    }

    private static float code(long b, long h, long s, long d) {
        return b * 1000 + h * 100 + s * 10 + d;
    }
}
