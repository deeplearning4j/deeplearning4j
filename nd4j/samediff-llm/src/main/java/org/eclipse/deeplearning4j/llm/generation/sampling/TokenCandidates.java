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

package org.eclipse.deeplearning4j.llm.generation.sampling;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;

/**
 * The value-dependent part of one constrained decode step, computed on the device: the ranked
 * top candidates of a logits row plus the row's non-finite columns, read back as {@code k}
 * values and ids - never the full row.
 *
 * <p>Ranking is the native {@code top_k} (sorted) order of {@code helpers/top_k.h}: NaN above
 * everything, then larger value first, equal values by LOWER index ({@code -0 == +0}). From it:</p>
 * <ul>
 *   <li>{@link #rankedIds()}: the first {@code limit} ids by value that are neither NaN nor
 *       -inf (+inf included) - exactly {@code ConstraintMasker.topKIndices} on the host row.</li>
 *   <li>{@link #nanIds()} / {@link #positiveInfinityIds()}: EVERY NaN / +inf column of the row.</li>
 *   <li>{@link #hasFiniteValue()}: whether any column is finite.</li>
 * </ul>
 *
 * <p>Cost: one {@code top_k} launch over {@code k = limit} and two {@code k}-element readbacks.
 * Only a row with NaN or more than {@code limit} +inf columns (a broken forward pass) needs a
 * wider {@code k}: it doubles until every NaN / +inf column and {@code limit} ordinary ranks are
 * covered (at most {@code V}).</p>
 */
public final class TokenCandidates {

    private final int vocabSize;
    private final int[] rankedIds;
    private final float[] rankedValues;
    private final int[] nanIds;
    private final int[] positiveInfinityIds;
    private final boolean finiteValue;

    private TokenCandidates(int vocabSize, int[] rankedIds, float[] rankedValues, int[] nanIds,
                            int[] positiveInfinityIds, boolean finiteValue) {
        this.vocabSize = vocabSize;
        this.rankedIds = rankedIds;
        this.rankedValues = rankedValues;
        this.nanIds = nanIds;
        this.positiveInfinityIds = positiveInfinityIds;
        this.finiteValue = finiteValue;
    }

    /**
     * Rank one logits row on the device.
     *
     * @param row   one logits row ({@code [V]} or {@code [1, V]}); never modified
     * @param limit number of ordinary (non-NaN, non -inf) ranks wanted; clamped to {@code [0, V]}
     */
    public static TokenCandidates rank(INDArray row, int limit) {
        final int vocabSize = vocabSize(row.length());
        final int want = Math.max(0, Math.min(limit, vocabSize));
        final INDArray rows = row.rank() == 2 && row.size(0) == 1 ? row : row.reshape(1, vocabSize);
        int k = Math.max(1, want);
        while (true) {
            final INDArray[] out = Nd4j.exec(new TopK(rows, k, true));
            final float[] values;
            final long[] ids;
            try {
                values = out[0].toFloatVector();
                ids = out[1].toLongVector();
            } finally {
                for (INDArray array : out) {
                    array.close();
                }
            }
            int nan = 0;
            while (nan < k && Float.isNaN(values[nan])) {
                nan++;
            }
            int positiveInfinity = 0;
            while (nan + positiveInfinity < k && values[nan + positiveInfinity] == Float.POSITIVE_INFINITY) {
                positiveInfinity++;
            }
            final boolean ordinarySeen = nan + positiveInfinity < k;
            if (k == vocabSize || (ordinarySeen && nan + want <= k)) {
                return fromSorted(vocabSize, want, values, ids, nan, positiveInfinity, ordinarySeen);
            }
            k = (int) Math.min(vocabSize, Math.max(2L * k, (long) nan + want));
        }
    }

    /**
     * Host reference of {@link #rank(INDArray, int)} over a host row (tests and host-only
     * callers): identical fields for identical values.
     */
    public static TokenCandidates rank(float[] row, int limit) {
        final int vocabSize = vocabSize(row.length);
        final int want = Math.max(0, Math.min(limit, vocabSize));
        Integer[] order = new Integer[vocabSize];
        for (int i = 0; i < vocabSize; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> {
            float va = row[a];
            float vb = row[b];
            boolean na = Float.isNaN(va);
            boolean nb = Float.isNaN(vb);
            if (na || nb) {
                return na && nb ? Integer.compare(a, b) : (na ? -1 : 1);
            }
            if (va > vb) {
                return -1;
            }
            if (va < vb) {
                return 1;
            }
            return Integer.compare(a, b);
        });
        float[] values = new float[vocabSize];
        long[] ids = new long[vocabSize];
        for (int i = 0; i < vocabSize; i++) {
            ids[i] = order[i];
            values[i] = row[order[i]];
        }
        int nan = 0;
        while (nan < vocabSize && Float.isNaN(values[nan])) {
            nan++;
        }
        int positiveInfinity = 0;
        while (nan + positiveInfinity < vocabSize && values[nan + positiveInfinity] == Float.POSITIVE_INFINITY) {
            positiveInfinity++;
        }
        return fromSorted(vocabSize, want, values, ids, nan, positiveInfinity, nan + positiveInfinity < vocabSize);
    }

    private static TokenCandidates fromSorted(int vocabSize, int want, float[] values, long[] ids, int nan,
                                              int positiveInfinity, boolean ordinarySeen) {
        final int[] nanIds = new int[nan];
        for (int i = 0; i < nan; i++) {
            nanIds[i] = (int) ids[i];
        }
        final int[] positiveInfinityIds = new int[positiveInfinity];
        for (int i = 0; i < positiveInfinity; i++) {
            positiveInfinityIds[i] = (int) ids[nan + i];
        }
        int ranked = 0;
        while (ranked < want && nan + ranked < values.length
                && values[nan + ranked] != Float.NEGATIVE_INFINITY) {
            ranked++;
        }
        final int[] rankedIds = new int[ranked];
        final float[] rankedValues = new float[ranked];
        for (int i = 0; i < ranked; i++) {
            rankedIds[i] = (int) ids[nan + i];
            rankedValues[i] = values[nan + i];
        }
        final boolean finiteValue = ordinarySeen
                && values[nan + positiveInfinity] != Float.NEGATIVE_INFINITY;
        return new TokenCandidates(vocabSize, rankedIds, rankedValues, nanIds, positiveInfinityIds, finiteValue);
    }

    private static int vocabSize(long length) {
        if (length <= 0 || length > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("logits row needs a positive vocabulary that fits an int, got "
                    + length);
        }
        return (int) length;
    }

    /** Row width {@code V}. */
    public int vocabSize() {
        return vocabSize;
    }

    /** Ranked ids (value desc, ties to the lower id), NaN and -inf excluded. Do not mutate. */
    public int[] rankedIds() {
        return rankedIds;
    }

    /** The values of {@link #rankedIds()}, widened to float. Do not mutate. */
    public float[] rankedValues() {
        return rankedValues;
    }

    /** Every NaN column of the row, ascending. Do not mutate. */
    public int[] nanIds() {
        return nanIds;
    }

    /** Every +inf column of the row, ascending. Do not mutate. */
    public int[] positiveInfinityIds() {
        return positiveInfinityIds;
    }

    /** Whether the row holds at least one finite value. */
    public boolean hasFiniteValue() {
        return finiteValue;
    }
}
