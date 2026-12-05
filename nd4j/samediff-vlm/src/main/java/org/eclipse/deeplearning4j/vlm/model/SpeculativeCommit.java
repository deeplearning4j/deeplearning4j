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

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;

/**
 * Commit bookkeeping for one n-gram speculative verify pass of the batched VLM decode loop
 * ({@link VisionLanguageModel#generateBatch}).
 *
 * <p>The decode loop keeps one invariant: at the top of every iteration the KV cache holds exactly the
 * first {@code pastSeqLen} positions of the committed sequence, and the last recorded token is
 * <em>not</em> in the cache (the iteration feeds it, at position {@code pastSeqLen}). A greedy pass
 * records one token {@code t} and leaves the cache at {@code L = pastSeqLen + currentSeqLen}
 * positions without {@code t}'s own K/V.</p>
 *
 * <p>The verify pass therefore feeds {@code [t, d_0 .. d_{K-1}]} (K + 1 rows) at positions
 * {@code L .. L + K}. Row {@code i} of its logits is the model's own token after
 * {@code t, d_0 .. d_{i-1}}, i.e. what the non-speculative loop would produce next once
 * {@code d_0 .. d_{i-1}} are committed; it is compared with {@code d_i}. With {@code m} leading rows
 * matching, the commit is the substrate's <em>accepted + 1</em> semantics (see
 * {@code SpeculativeDecodeLoop}): the model's tokens of rows {@code 0 .. m}
 * ({@code d_0 .. d_{m-1}} plus the correction at the first mismatch, or the bonus token when all
 * {@code K} drafts matched), the KV cache cut back to {@code L + m + 1} positions
 * ({@code t, d_0 .. d_{m-1}}; the last committed token stays out of the cache) and
 * {@code pastSeqLen = L + m + 1}. Every committed token is the model's own token computed from
 * committed inputs only, so the output equals the non-speculative loop token for token.</p>
 *
 * <p>For a batch the common accepted length is the minimum over the active sequences; sequences that
 * accepted more simply take the model's (identical) token at that row and lose their extra verified
 * positions.</p>
 */
final class SpeculativeCommit {

    private final int draftLength;
    private final int accepted;
    private final int[][] committed;
    private final long committedCacheLength;

    private SpeculativeCommit(int draftLength, int accepted, int[][] committed, long committedCacheLength) {
        this.draftLength = draftLength;
        this.accepted = accepted;
        this.committed = committed;
        this.committedCacheLength = committedCacheLength;
    }

    /**
     * The largest draft length whose commit cannot overrun the generation budget. A verify pass at
     * loop {@code step} (zero-based, {@code step + 1} tokens recorded) commits at most
     * {@code draftLength + 1} tokens, so the total stays within {@code maxNewTokens} exactly when
     * {@code step + 1 + draftLength + 1 <= maxNewTokens}.
     *
     * @param proposedLength the speculator's common draft length
     * @param step           the loop step whose greedy token has just been recorded
     * @param maxNewTokens   the generation budget
     * @return the draft length to verify; 0 when the budget leaves no room for a draft
     */
    static int draftBudget(int proposedLength, int step, int maxNewTokens) {
        long remainingAfterRecorded = (long) maxNewTokens - (step + 1L);
        long budget = Math.min(proposedLength, remainingAfterRecorded - 1L);
        return budget > 0 ? (int) budget : 0;
    }

    /**
     * Resolves one verify pass.
     *
     * @param drafts                 per sequence the proposed draft tokens (at least {@code draftLength}
     *                               for every unfinished sequence)
     * @param verifiedTokens         per sequence the model's own token at each of the
     *                               {@code draftLength + 1} verify rows
     * @param finished               sequences finished before the verify pass; they never constrain the
     *                               accepted length
     * @param draftLength            K, the number of drafts verified
     * @param cacheLengthBeforeVerify {@code L}, the KV length fed to the verify pass (the position of
     *                               its first row)
     * @return the commit
     * @throws IllegalArgumentException when the inputs do not describe a K + 1 row verify pass or no
     *                                  sequence is active
     */
    static SpeculativeCommit resolve(int[][] drafts, int[][] verifiedTokens, boolean[] finished,
                                     int draftLength, long cacheLengthBeforeVerify) {
        if (draftLength < 1) {
            throw new IllegalArgumentException("draftLength must be >= 1, got " + draftLength);
        }
        int batch = verifiedTokens.length;
        if (drafts.length != batch || finished.length != batch) {
            throw new IllegalArgumentException("drafts/verifiedTokens/finished disagree on the batch size: "
                    + drafts.length + "/" + batch + "/" + finished.length);
        }
        int accepted = draftLength;
        int active = 0;
        for (int b = 0; b < batch; b++) {
            if (verifiedTokens[b].length != draftLength + 1) {
                throw new IllegalArgumentException("sequence " + b + " has " + verifiedTokens[b].length
                        + " verified rows, a verify pass of " + draftLength + " drafts has " + (draftLength + 1));
            }
            if (finished[b]) {
                continue;
            }
            if (drafts[b] == null || drafts[b].length < draftLength) {
                throw new IllegalArgumentException("sequence " + b + " has fewer than " + draftLength + " drafts");
            }
            active++;
            accepted = Math.min(accepted, leadingMatches(drafts[b], verifiedTokens[b], draftLength));
        }
        if (active == 0) {
            throw new IllegalArgumentException("every sequence is finished: nothing to verify");
        }
        int[][] committed = new int[batch][];
        for (int b = 0; b < batch; b++) {
            committed[b] = Arrays.copyOf(verifiedTokens[b], accepted + 1);
        }
        return new SpeculativeCommit(draftLength, accepted, committed, cacheLengthBeforeVerify + accepted + 1L);
    }

    /** Number of leading rows (at most {@code limit}) at which the model's token equals the draft. */
    static int leadingMatches(int[] draft, int[] verified, int limit) {
        int matches = 0;
        while (matches < limit && verified[matches] == draft[matches]) {
            matches++;
        }
        return matches;
    }

    /**
     * Cuts a {@code [batch, heads, seq, dim]} {@code present} tensor produced by a verify pass back to
     * its first {@code keepLength} positions - the committed prefix.
     *
     * @param present    the verify pass's present tensor; still owned by the caller
     * @param fedLength  the sequence length the verify pass must have produced
     *                   ({@code L + K + 1})
     * @param keepLength positions to keep ({@code L + accepted + 1})
     * @return {@code present} itself when nothing is cut, otherwise an independent copy of the kept
     *         prefix (the caller still owns, and must close, {@code present})
     * @throws IllegalStateException    when the tensor is not rank 4 or does not hold {@code fedLength} positions
     * @throws IllegalArgumentException when {@code keepLength} is outside {@code [1, fedLength]}
     */
    static INDArray trimToCommitted(INDArray present, long fedLength, long keepLength) {
        if (present.rank() != 4) {
            throw new IllegalStateException("A KV present tensor must be [batch, heads, seq, dim], got shape "
                    + Arrays.toString(present.shape()));
        }
        long length = present.size(2);
        if (length != fedLength) {
            throw new IllegalStateException("The verify pass produced a KV present tensor of " + length
                    + " positions, expected the cache plus the fed rows = " + fedLength);
        }
        if (keepLength < 1 || keepLength > length) {
            throw new IllegalArgumentException("keepLength " + keepLength + " is outside [1, " + length + "]");
        }
        if (keepLength == length) {
            return present;
        }
        return present.get(NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.interval(0, keepLength), NDArrayIndex.all()).dup();
    }

    /** K, the number of drafts that were verified. */
    int draftLength() {
        return draftLength;
    }

    /** Leading drafts every active sequence reproduced (0 .. K). */
    int acceptedDrafts() {
        return accepted;
    }

    /** Tokens committed for every sequence: the accepted drafts plus the model's correction/bonus token. */
    int committedCount() {
        return accepted + 1;
    }

    /**
     * The {@code index}-th committed token of every sequence, in the order {@code recordTokens} takes them.
     *
     * @param index {@code 0 .. acceptedDrafts()}
     */
    int[] tokensAt(int index) {
        if (index < 0 || index > accepted) {
            throw new IndexOutOfBoundsException("committed token " + index + " of " + (accepted + 1));
        }
        int[] row = new int[committed.length];
        for (int b = 0; b < committed.length; b++) {
            row[b] = committed[b][index];
        }
        return row;
    }

    /**
     * The KV length after the commit, which is also the next {@code pastSeqLen}: the cache before the
     * verify pass, the recorded greedy token and the accepted drafts. The last committed token is not
     * part of it - the next iteration feeds that token.
     */
    long committedCacheLength() {
        return committedCacheLength;
    }
}
