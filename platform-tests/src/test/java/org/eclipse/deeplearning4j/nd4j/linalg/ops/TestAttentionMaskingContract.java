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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.validation.OpValidation;
import org.nd4j.autodiff.validation.TestCase;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Attention masking contract of dot_product_attention_v2 on every backend route (CUDA direct GQA
 * kernels, the no-GQA/hpk==1 routes, the host row kernel, the shared fallback and the oneDNN
 * helper).
 *
 * <p>In-place KV contract (cache_position input present):
 * <pre>
 *   writtenKV = min(cache_position + currentSeq, seqKV)
 *   maxKV     = isCausal ? min(cache_position + row + 1, writtenKV) : writtenKV
 * </pre>
 * Cache rows at or past maxKV are never attended: their logit is -inf and their score 0, whatever
 * the cache holds. A row whose every key is excluded (an all -inf additive bias) yields zero
 * scores and a zero output on every path, never NaN.
 *
 * <p>Eager {@code Nd4j.exec} allocates the scores/logits outputs, so those calls exercise the
 * with-scores routes; the SameDiff DSP runs fetch output 0 only, so the executor passes empty
 * auxiliary outputs and the output-only routes (CUDA decode kernel, oneDNN) run.
 */
public class TestAttentionMaskingContract {

    private static final double TOLERANCE = 1e-5;

    // ─────────────────────────────────────────────────────────────────────────────
    // No-GQA (numHeads == numKvHeads) in-place decode with scores requested
    // ─────────────────────────────────────────────────────────────────────────────

    /**
     * No-GQA in-place decode with all three outputs: only the written prefix
     * [0, cache_position] is attended. Unwritten cache rows hold large values, so any read of them
     * moves the output far outside the tolerance.
     */
    @Test
    @DisplayName("No-GQA in-place decode with scores - only the written prefix is attended")
    public void testNoGqaInPlaceDecodeWithScoresHonoursWrittenPrefix() {
        int batch = 1, heads = 4, headDim = 64, maxKv = 40, position = 11;
        Nd4j.getRandom().setSeed(1357L);
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, heads, headDim).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, 1, heads, headDim).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, 1, heads, headDim).muli(0.1);
        INDArray keyCache = staleCache(batch, maxKv, heads, headDim, position);
        INDArray valueCache = staleCache(batch, maxKv, heads, headDim, position);
        INDArray expectedKeys = writeWindow(keyCache, key, position);
        INDArray expectedValues = writeWindow(valueCache, value, position);

        INDArray[] actual = Nd4j.exec(new DotProductAttentionV2(
                query, value, key, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT),
                keyCache, valueCache, Nd4j.scalar(DataType.INT64, position), null,
                0.0, 0.0, false, false));
        assertEquals(3, actual.length);

        INDArray[] expected = reference(query, expectedKeys, expectedValues, null,
                new int[]{position + 1}, 1.0 / Math.sqrt(headDim));
        assertClose(expected[0], actual[0], "output");
        assertClose(expected[1], actual[1], "scores");
        assertMaskedTail(actual[1], actual[2], new int[]{position + 1});
        assertClose(sliceSeq(expectedKeys, position, 1), sliceSeq(keyCache, position, 1), "key cache write");
    }

    /**
     * No-GQA multi-row window (causal) with all three outputs: every row of the window equals the
     * chained single-row decode bit for bit, and matches the reference bounded at
     * cache_position + row + 1.
     */
    @Test
    @DisplayName("No-GQA in-place window with scores - rows equal chained single-row decode")
    public void testNoGqaInPlaceWindowWithScoresMatchesChainedDecode() {
        int batch = 1, heads = 4, headDim = 64, maxKv = 40, position = 9, window = 3;
        Nd4j.getRandom().setSeed(2468L);
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, window, heads, headDim).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, window, heads, headDim).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, window, heads, headDim).muli(0.1);
        INDArray initialKeys = staleCache(batch, maxKv, heads, headDim, position);
        INDArray initialValues = staleCache(batch, maxKv, heads, headDim, position);

        INDArray[] windowed = Nd4j.exec(new DotProductAttentionV2(
                query, value, key, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT),
                initialKeys.dup(), initialValues.dup(), Nd4j.scalar(DataType.INT64, position), null,
                0.0, 0.0, true, false));

        int[] rowBounds = new int[window];
        for (int row = 0; row < window; row++) rowBounds[row] = position + row + 1;
        INDArray[] expected = reference(query, writeWindow(initialKeys, key, position),
                writeWindow(initialValues, value, position), null, rowBounds, 1.0 / Math.sqrt(headDim));
        assertClose(expected[0], windowed[0], "window output");
        assertClose(expected[1], windowed[1], "window scores");
        assertMaskedTail(windowed[1], windowed[2], rowBounds);

        INDArray chainedKeys = initialKeys.dup();
        INDArray chainedValues = initialValues.dup();
        for (int row = 0; row < window; row++) {
            INDArray[] single = Nd4j.exec(new DotProductAttentionV2(
                    sliceSeq(query, row, 1), sliceSeq(value, row, 1), sliceSeq(key, row, 1),
                    Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT),
                    chainedKeys, chainedValues, Nd4j.scalar(DataType.INT64, position + row), null,
                    0.0, 0.0, true, false));
            assertBitEqual(single[0], sliceSeq(windowed[0], row, 1), "output row " + row);
            assertBitEqual(single[1], sliceQueryRow(windowed[1], row), "scores row " + row);
            assertBitEqual(single[2], sliceQueryRow(windowed[2], row), "logits row " + row);
        }
    }

    /**
     * Rank-3 [batch, seq, features] in-place window with all three outputs: the rank-3 route
     * carries the current window too, so unwritten rows are never attended and each row matches the
     * chained single-row decode.
     */
    @Test
    @DisplayName("Rank-3 in-place window with scores - written prefix only, rows equal chained decode")
    public void testRank3InPlaceWindowWithScoresHonoursWrittenPrefix() {
        int batch = 1, features = 32, maxKv = 24, position = 7, window = 2;
        Nd4j.getRandom().setSeed(97531L);
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, window, features).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, window, features).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, window, features).muli(0.1);
        INDArray initialKeys = staleCache(batch, maxKv, 1, features, position).reshape(batch, maxKv, features);
        INDArray initialValues = staleCache(batch, maxKv, 1, features, position).reshape(batch, maxKv, features);

        INDArray[] windowed = Nd4j.exec(new DotProductAttentionV2(
                query, value, key, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT),
                initialKeys.dup(), initialValues.dup(), Nd4j.scalar(DataType.INT64, position), null,
                0.0, 0.0, true, false));
        assertArrayEquals(new long[]{batch, window, maxKv}, windowed[1].shape());

        int[] rowBounds = {position + 1, position + 2};
        INDArray query4 = query.reshape(batch, window, 1, features);
        INDArray[] expected = reference(query4,
                writeWindow(initialKeys.reshape(batch, maxKv, 1, features), key.reshape(batch, window, 1, features), position),
                writeWindow(initialValues.reshape(batch, maxKv, 1, features), value.reshape(batch, window, 1, features), position),
                null, rowBounds, 1.0 / Math.sqrt(features));
        assertClose(expected[0].reshape(batch, window, features), windowed[0], "rank-3 output");
        assertClose(expected[1].reshape(batch, window, maxKv), windowed[1], "rank-3 scores");
        assertMaskedTail(windowed[1].reshape(batch, 1, window, maxKv),
                windowed[2].reshape(batch, 1, window, maxKv), rowBounds);

        INDArray chainedKeys = initialKeys.dup();
        INDArray chainedValues = initialValues.dup();
        for (int row = 0; row < window; row++) {
            INDArray[] single = Nd4j.exec(new DotProductAttentionV2(
                    sliceSeq(query, row, 1), sliceSeq(value, row, 1), sliceSeq(key, row, 1),
                    Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT),
                    chainedKeys, chainedValues, Nd4j.scalar(DataType.INT64, position + row), null,
                    0.0, 0.0, true, false));
            assertBitEqual(single[0], sliceSeq(windowed[0], row, 1), "rank-3 output row " + row);
            assertBitEqual(single[1], sliceSeq(windowed[1], row, 1), "rank-3 scores row " + row);
            assertBitEqual(single[2], sliceSeq(windowed[2], row, 1), "rank-3 logits row " + row);
        }
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Fully masked rows: zeros on every path
    // ─────────────────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("Fully masked row - GQA prefill without cache gives zero scores and output")
    public void testFullyMaskedRowGqaPrefill() {
        runFullyMaskedPrefill(4, 2, true);
        runFullyMaskedPrefill(4, 2, false);
    }

    @Test
    @DisplayName("Fully masked row - no-GQA prefill without cache gives zero scores and output")
    public void testFullyMaskedRowNoGqaPrefill() {
        runFullyMaskedPrefill(4, 4, true);
        runFullyMaskedPrefill(4, 4, false);
    }

    @Test
    @DisplayName("Fully masked row - rank-3 prefill without cache gives zero scores and output")
    public void testFullyMaskedRowRank3Prefill() {
        int batch = 1, seqQ = 3, seqKV = 7, features = 16, maskedRow = 1;
        Nd4j.getRandom().setSeed(4242L);
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, seqQ, features).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqKV, features).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqKV, features).muli(0.1);
        INDArray bias = Nd4j.zeros(DataType.FLOAT, batch, seqQ, seqKV);
        bias.get(NDArrayIndex.all(), NDArrayIndex.point(maskedRow), NDArrayIndex.all())
                .assign(Float.NEGATIVE_INFINITY);

        INDArray[] out = Nd4j.exec(new DotProductAttentionV2(
                query, value, key, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT), bias,
                0.0, 0.0, false, false));
        assertNoNaN(out, "rank-3 prefill");
        assertAllZero(sliceSeq(out[0], maskedRow, 1), "rank-3 masked output row");
        assertAllZero(sliceSeq(out[1], maskedRow, 1), "rank-3 masked scores row");
        for (int row = 0; row < seqQ; row++) {
            if (row == maskedRow) continue;
            assertEquals(1.0, sliceSeq(out[1], row, 1).sumNumber().doubleValue(), 1e-5,
                    "rank-3 unmasked scores row " + row + " must sum to 1");
        }
    }

    /**
     * In-place GQA and no-GQA decode with an all -inf bias row, through the with-scores route
     * (eager) and the output-only route (DSP): zero output, zero scores, no NaN.
     */
    @Test
    @DisplayName("Fully masked row - in-place decode gives zeros on with-scores and output-only routes")
    public void testFullyMaskedRowInPlaceDecode() {
        for (int[] heads : new int[][]{{8, 2}, {4, 4}}) {
            int batch = 1, headDim = 64, maxKv = 32, position = 13;
            Nd4j.getRandom().setSeed(777L + heads[1]);
            INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, heads[0], headDim).muli(0.1);
            INDArray key = Nd4j.randn(DataType.FLOAT, batch, 1, heads[1], headDim).muli(0.1);
            INDArray value = Nd4j.randn(DataType.FLOAT, batch, 1, heads[1], headDim).muli(0.1);
            INDArray keyCache = staleCache(batch, maxKv, heads[1], headDim, position);
            INDArray valueCache = staleCache(batch, maxKv, heads[1], headDim, position);
            INDArray bias = Nd4j.valueArrayOf(new long[]{1, 1, 1, maxKv}, Float.NEGATIVE_INFINITY)
                    .castTo(DataType.FLOAT);
            String label = "heads " + heads[0] + "/" + heads[1];

            INDArray[] eager = Nd4j.exec(new DotProductAttentionV2(
                    query, value, key, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT),
                    keyCache.dup(), valueCache.dup(), Nd4j.scalar(DataType.INT64, position), bias,
                    0.0, 0.0, false, false));
            assertNoNaN(eager, label + " eager");
            assertAllZero(eager[0], label + " eager output");
            assertAllZero(eager[1], label + " eager scores");

            INDArray outputOnly = runInPlaceOutputOnlyDsp(query, key, value, keyCache, valueCache,
                    position, bias, false);
            assertFalse(outputOnly.isNaN().any(), label + " output-only route produced NaN");
            assertAllZero(outputOnly, label + " output-only output");
        }
    }

    private void runFullyMaskedPrefill(int numHeads, int numKvHeads, boolean causal) {
        int batch = 1, seqQ = 3, seqKV = 7, headDim = 16, maskedRow = 1;
        Nd4j.getRandom().setSeed(31L * numKvHeads + (causal ? 1 : 0));
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, seqQ, numHeads, headDim).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqKV, numKvHeads, headDim).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqKV, numKvHeads, headDim).muli(0.1);
        INDArray bias = Nd4j.zeros(DataType.FLOAT, 1, 1, seqQ, seqKV);
        bias.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.point(maskedRow), NDArrayIndex.all())
                .assign(Float.NEGATIVE_INFINITY);
        // A partially excluded row next to the fully excluded one must still normalise to 1.
        bias.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.point(0), NDArrayIndex.interval(0, 2))
                .assign(Float.NEGATIVE_INFINITY);
        String label = "heads " + numHeads + "/" + numKvHeads + " causal=" + causal;

        INDArray[] out = Nd4j.exec(new DotProductAttentionV2(
                query, value, key, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT), bias,
                0.0, 0.0, causal, false));
        assertNoNaN(out, label);
        assertAllZero(sliceSeq(out[0], maskedRow, 1), label + " masked output row");
        assertAllZero(sliceQueryRow(out[1], maskedRow), label + " masked scores row");
        for (int row = 0; row < seqQ; row++) {
            if (row == maskedRow) continue;
            INDArray rowSums = sliceQueryRow(out[1], row).sum(3);
            double worst = rowSums.sub(1.0).amaxNumber().doubleValue();
            assertTrue(worst < 1e-5, label + " unmasked scores row " + row + " must sum to 1, off by " + worst);
        }
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // In-place KV with a value mask and/or dropout
    // ─────────────────────────────────────────────────────────────────────────────

    /**
     * In-place decode with a [batch, seqKV] value mask (GQA and no-GQA): the written-prefix bound
     * AND the mask both apply. The mask keeps every unwritten cache row, so only the bound excludes
     * those; masked written keys get logit -inf and score 0. An all-zero mask yields zeros, no NaN.
     */
    @Test
    @DisplayName("In-place decode with a value mask honours the written prefix and the mask")
    public void testInPlaceDecodeWithValueMaskHonoursBoundAndMask() {
        int[] maskedKeys = {2, 5, 9};
        for (int[] heads : new int[][]{{8, 2}, {4, 4}}) {
            int batch = 1, headDim = 64, maxKv = 32, position = 13;
            Nd4j.getRandom().setSeed(9091L + heads[1]);
            INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, heads[0], headDim).muli(0.1);
            INDArray key = Nd4j.randn(DataType.FLOAT, batch, 1, heads[1], headDim).muli(0.1);
            INDArray value = Nd4j.randn(DataType.FLOAT, batch, 1, heads[1], headDim).muli(0.1);
            INDArray keyCache = staleCache(batch, maxKv, heads[1], headDim, position);
            INDArray valueCache = staleCache(batch, maxKv, heads[1], headDim, position);
            String label = "heads " + heads[0] + "/" + heads[1];

            INDArray[] actual = Nd4j.exec(new DotProductAttentionV2(
                    query, value, key, Nd4j.empty(DataType.FLOAT), valueMask(batch, maxKv, maskedKeys),
                    keyCache.dup(), valueCache.dup(), Nd4j.scalar(DataType.INT64, position), null,
                    0.0, 0.0, false, false));
            assertEquals(3, actual.length, label + " output count");
            assertNoNaN(actual, label);

            INDArray[] expected = reference(query, writeWindow(keyCache, key, position),
                    writeWindow(valueCache, value, position), exclusionBias(maxKv, maskedKeys),
                    new int[]{position + 1}, 1.0 / Math.sqrt(headDim));
            assertClose(expected[0], actual[0], label + " masked decode output");
            assertClose(expected[1], actual[1], label + " masked decode scores");
            assertMaskedTail(actual[1], actual[2], new int[]{position + 1});
            assertExcludedKeys(actual[1], actual[2], maskedKeys, label);

            INDArray[] fullyMasked = Nd4j.exec(new DotProductAttentionV2(
                    query, value, key, Nd4j.empty(DataType.FLOAT), Nd4j.zeros(DataType.FLOAT, batch, maxKv),
                    keyCache.dup(), valueCache.dup(), Nd4j.scalar(DataType.INT64, position), null,
                    0.0, 0.0, false, false));
            assertNoNaN(fullyMasked, label + " fully masked");
            assertAllZero(fullyMasked[0], label + " fully masked output");
            assertAllZero(fullyMasked[1], label + " fully masked scores");
        }
    }

    /**
     * Causal in-place window with a value mask: row r is bounded at cache_position + r + 1 and the
     * masked keys are excluded on every row.
     */
    @Test
    @DisplayName("In-place causal window with a value mask honours the per-row bound and the mask")
    public void testInPlaceCausalWindowWithValueMask() {
        int batch = 1, numHeads = 8, numKvHeads = 2, headDim = 64, maxKv = 40, position = 9, window = 3;
        int[] maskedKeys = {1, 4, 10};
        Nd4j.getRandom().setSeed(3131L);
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, window, numHeads, headDim).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, window, numKvHeads, headDim).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, window, numKvHeads, headDim).muli(0.1);
        INDArray keyCache = staleCache(batch, maxKv, numKvHeads, headDim, position);
        INDArray valueCache = staleCache(batch, maxKv, numKvHeads, headDim, position);

        INDArray[] actual = Nd4j.exec(new DotProductAttentionV2(
                query, value, key, Nd4j.empty(DataType.FLOAT), valueMask(batch, maxKv, maskedKeys),
                keyCache.dup(), valueCache.dup(), Nd4j.scalar(DataType.INT64, position), null,
                0.0, 0.0, true, false));
        assertNoNaN(actual, "masked causal window");

        int[] rowBounds = new int[window];
        for (int row = 0; row < window; row++) rowBounds[row] = position + row + 1;
        INDArray[] expected = reference(query, writeWindow(keyCache, key, position),
                writeWindow(valueCache, value, position), exclusionBias(maxKv, maskedKeys), rowBounds,
                1.0 / Math.sqrt(headDim));
        assertClose(expected[0], actual[0], "masked causal window output");
        assertClose(expected[1], actual[1], "masked causal window scores");
        assertMaskedTail(actual[1], actual[2], rowBounds);
        assertExcludedKeys(actual[1], actual[2], maskedKeys, "masked causal window");
    }

    /**
     * In-place decode with dropout, with and without a value mask. dropout=0 in training equals the
     * reference; dropout>0 in training returns the dropout mask as a fourth output, leaves the
     * logits untouched, drops only kept weights (every excluded weight stays exactly 0, every kept
     * one is either 0 or the undropped weight times one common scale), and the output is exactly
     * the dropped weights times the written V. A fully masked row stays zero under dropout.
     */
    @Test
    @DisplayName("In-place decode with dropout applies it to kept weights only")
    public void testInPlaceDecodeDropoutAppliesToKeptWeightsOnly() {
        int batch = 1, numHeads = 8, numKvHeads = 2, headDim = 64, maxKv = 32, position = 15;
        double dropout = 0.5;
        for (int[] maskedKeys : new int[][]{{}, {3, 6, 11}}) {
            Nd4j.getRandom().setSeed(6060L + maskedKeys.length);
            INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, numHeads, headDim).muli(0.1);
            INDArray key = Nd4j.randn(DataType.FLOAT, batch, 1, numKvHeads, headDim).muli(0.1);
            INDArray value = Nd4j.randn(DataType.FLOAT, batch, 1, numKvHeads, headDim).muli(0.1);
            INDArray keyCache = staleCache(batch, maxKv, numKvHeads, headDim, position);
            INDArray valueCache = staleCache(batch, maxKv, numKvHeads, headDim, position);
            INDArray mask = maskedKeys.length == 0 ? Nd4j.empty(DataType.FLOAT)
                    : valueMask(batch, maxKv, maskedKeys);
            String label = maskedKeys.length == 0 ? "no mask" : "value mask";
            INDArray writtenValues = writeWindow(valueCache, value, position);

            INDArray[] undropped = Nd4j.exec(new DotProductAttentionV2(
                    query, value, key, Nd4j.empty(DataType.FLOAT), mask,
                    keyCache.dup(), valueCache.dup(), Nd4j.scalar(DataType.INT64, position), null,
                    0.0, 0.0, false, true));
            assertEquals(3, undropped.length, label + " dropout=0 output count");
            INDArray[] expected = reference(query, writeWindow(keyCache, key, position), writtenValues,
                    maskedKeys.length == 0 ? null : exclusionBias(maxKv, maskedKeys), new int[]{position + 1},
                    1.0 / Math.sqrt(headDim));
            assertClose(expected[0], undropped[0], label + " dropout=0 output");
            assertClose(expected[1], undropped[1], label + " dropout=0 scores");

            INDArray[] dropped = Nd4j.exec(new DotProductAttentionV2(
                    query, value, key, Nd4j.empty(DataType.FLOAT), mask,
                    keyCache.dup(), valueCache.dup(), Nd4j.scalar(DataType.INT64, position), null,
                    0.0, dropout, false, true));
            assertEquals(4, dropped.length, label + " dropout>0 output count");
            assertNoNaN(dropped, label + " dropout");
            long[] weightsShape = {batch, numHeads, 1, maxKv};
            assertArrayEquals(query.shape(), dropped[0].shape(), label + " dropout output shape");
            assertArrayEquals(weightsShape, dropped[1].shape(), label + " dropout scores shape");
            assertArrayEquals(weightsShape, dropped[2].shape(), label + " dropout logits shape");
            assertArrayEquals(weightsShape, dropped[3].shape(), label + " dropout mask shape");
            assertBitEqual(undropped[2], dropped[2], label + " logits are taken before dropout");

            float[] before = undropped[1].dup('c').data().asFloat();
            float[] after = dropped[1].dup('c').data().asFloat();
            float[] keep = dropped[3].castTo(DataType.FLOAT).dup('c').data().asFloat();
            double commonScale = Double.NaN;
            for (int h = 0; h < numHeads; h++) {
                for (int t = 0; t < maxKv; t++) {
                    int idx = h * maxKv + t;
                    assertTrue(keep[idx] == 0.0f || keep[idx] == 1.0f,
                            label + " dropout mask must be binary, got " + keep[idx]);
                    boolean excluded = t > position || contains(maskedKeys, t);
                    if (excluded || keep[idx] == 0.0f) {
                        assertTrue(after[idx] == 0.0f, label + " head " + h + " key " + t
                                + " must be 0 after dropout (excluded=" + excluded + "), got " + after[idx]);
                        continue;
                    }
                    double scale = after[idx] / (double) before[idx];
                    if (Double.isNaN(commonScale)) commonScale = scale;
                    assertEquals(commonScale, scale, 1e-4 * Math.abs(commonScale),
                            label + " head " + h + " key " + t + " kept weight scale");
                }
            }
            assertFalse(Double.isNaN(commonScale), label + " dropout kept no weight at all");
            assertTrue(commonScale > 0.0, label + " kept weights must keep their sign");
            assertClose(weightedValues(dropped[1], writtenValues, numKvHeads), dropped[0],
                    label + " dropout output equals dropped weights times written V");

            if (maskedKeys.length > 0) {
                INDArray[] fullyMasked = Nd4j.exec(new DotProductAttentionV2(
                        query, value, key, Nd4j.empty(DataType.FLOAT), Nd4j.zeros(DataType.FLOAT, batch, maxKv),
                        keyCache.dup(), valueCache.dup(), Nd4j.scalar(DataType.INT64, position), null,
                        0.0, dropout, false, true));
                assertNoNaN(fullyMasked, "fully masked dropout");
                assertAllZero(fullyMasked[0], "fully masked dropout output");
                assertAllZero(fullyMasked[1], "fully masked dropout scores");
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Backward uses the forward's masked softmax
    // ─────────────────────────────────────────────────────────────────────────────

    /**
     * dot_product_attention_v2_bp on a causal rank-4 call with seqKV > seqQ: the backward recomputes
     * P with the forward's right-aligned causal masked softmax (row r sees keys up to
     * r + seqKV - seqQ), so the analytic gradient matches finite differences of the forward.
     */
    @Test
    @DisplayName("Causal rank-4 backward with seqKV > seqQ matches the forward's masked softmax")
    public void testCausalBackwardRightAlignedMatchesForward() {
        int batch = 2, seqQ = 2, seqKV = 5, heads = 2, headDim = 4;
        Nd4j.getRandom().setSeed(4711L);
        SameDiff sd = SameDiff.create();
        SDVariable q = sd.var("q", Nd4j.randn(DataType.DOUBLE, batch, seqQ, heads, headDim));
        SDVariable k = sd.var("k", Nd4j.randn(DataType.DOUBLE, batch, seqKV, heads, headDim));
        SDVariable v = sd.var("v", Nd4j.randn(DataType.DOUBLE, batch, seqKV, heads, headDim));
        SDVariable attention = sd.nn.dotProductAttentionV2(q, v, k, null, null, 0.5, 0.0, true, true);
        SDVariable loss = attention.norm1("loss");
        loss.markAsLoss();

        // GradCheckUtil requires the GLOBAL default dtype to be DOUBLE (the graph above is DOUBLE
        // throughout); switch it for the check only and restore it for the other tests.
        DataType previousDefault = Nd4j.dataType();
        DataType previousFloatingPoint = Nd4j.defaultFloatingPointType();
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);
        String err;
        try {
            err = OpValidation.validate(new TestCase(sd)
                    .gradientCheck(true)
                    .gradCheckMaxRelativeError(1e-3)
                    .gradCheckMinAbsError(1e-5));
        } finally {
            Nd4j.setDefaultDataTypes(previousDefault, previousFloatingPoint);
        }
        assertNull(err, "right-aligned causal backward grad check failed: " + err);
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Transposed / mixed-dtype bias on decode
    // ─────────────────────────────────────────────────────────────────────────────

    /**
     * ONNX source/target ordering [..., seqKV, seqQ] on an in-place GQA decode: the kernels normalise
     * it to [..., seqQ, seqKV], so every output equals the [..., 1, seqKV] bias bit for bit, on the
     * with-scores route (eager) and the output-only decode route (DSP).
     */
    @Test
    @DisplayName("Transposed bias on in-place GQA decode equals the normalised bias")
    public void testTransposedBiasOnInPlaceDecode() {
        int batch = 1, numHeads = 8, numKvHeads = 2, headDim = 64, maxKv = 40, position = 17;
        Nd4j.getRandom().setSeed(8642L);
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, numHeads, headDim).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, 1, numKvHeads, headDim).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, 1, numKvHeads, headDim).muli(0.1);
        INDArray keyCache = staleCache(batch, maxKv, numKvHeads, headDim, position);
        INDArray valueCache = staleCache(batch, maxKv, numKvHeads, headDim, position);

        float[] biasData = new float[maxKv];
        INDArray noise = Nd4j.randn(DataType.FLOAT, maxKv).muli(0.5);
        for (int k = 0; k < maxKv; k++) {
            biasData[k] = k <= position ? noise.getFloat(k) : -1.0e9f;
        }
        INDArray biasRow = Nd4j.create(biasData, new long[]{1, 1, 1, maxKv});
        INDArray biasTransposed = Nd4j.create(biasData, new long[]{1, 1, maxKv, 1});

        INDArray[] normal = execInPlace(query, key, value, keyCache, valueCache, position, biasRow);
        INDArray[] transposed = execInPlace(query, key, value, keyCache, valueCache, position, biasTransposed);
        for (int i = 0; i < 3; i++) {
            assertBitEqual(normal[i], transposed[i], "transposed bias eager output " + i);
        }

        INDArray[] expected = reference(query, writeWindow(keyCache, key, position),
                writeWindow(valueCache, value, position), biasRow, new int[]{position + 1},
                1.0 / Math.sqrt(headDim));
        assertClose(expected[0], normal[0], "biased decode output");
        assertClose(expected[1], normal[1], "biased decode scores");

        INDArray dspNormal = runInPlaceOutputOnlyDsp(query, key, value, keyCache, valueCache, position, biasRow, false);
        INDArray dspTransposed = runInPlaceOutputOnlyDsp(query, key, value, keyCache, valueCache, position,
                biasTransposed, false);
        assertBitEqual(dspNormal, dspTransposed, "transposed bias output-only decode");
        assertClose(expected[0], dspNormal, "output-only biased decode output");
    }

    /**
     * A HALF bias on a FLOAT decode is applied as its FLOAT value: identical to a FLOAT bias holding
     * the same (HALF-representable) values, in either ordering.
     */
    @Test
    @DisplayName("Half-precision bias on FLOAT decode equals the FLOAT bias, either ordering")
    public void testHalfBiasOnDecodeEqualsFloatBias() {
        int batch = 1, numHeads = 8, numKvHeads = 2, headDim = 64, maxKv = 40, position = 21;
        Nd4j.getRandom().setSeed(1122L);
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, numHeads, headDim).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, 1, numKvHeads, headDim).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, 1, numKvHeads, headDim).muli(0.1);
        INDArray keyCache = staleCache(batch, maxKv, numKvHeads, headDim, position);
        INDArray valueCache = staleCache(batch, maxKv, numKvHeads, headDim, position);

        INDArray halfBias = Nd4j.randn(DataType.FLOAT, 1, 1, 1, maxKv).muli(0.5).castTo(DataType.HALF);
        INDArray floatBias = halfBias.castTo(DataType.FLOAT);
        INDArray halfTransposed = halfBias.reshape(1, 1, maxKv, 1).dup();

        INDArray[] fromFloat = execInPlace(query, key, value, keyCache, valueCache, position, floatBias);
        INDArray[] fromHalf = execInPlace(query, key, value, keyCache, valueCache, position, halfBias);
        INDArray[] fromHalfTransposed = execInPlace(query, key, value, keyCache, valueCache, position, halfTransposed);
        for (int i = 0; i < 3; i++) {
            assertBitEqual(fromFloat[i], fromHalf[i], "HALF bias output " + i);
            assertBitEqual(fromFloat[i], fromHalfTransposed[i], "transposed HALF bias output " + i);
        }

        INDArray dspFloat = runInPlaceOutputOnlyDsp(query, key, value, keyCache, valueCache, position, floatBias, false);
        INDArray dspHalf = runInPlaceOutputOnlyDsp(query, key, value, keyCache, valueCache, position, halfBias, false);
        assertBitEqual(dspFloat, dspHalf, "HALF bias output-only decode");
    }

    /**
     * Transposed bias on a no-cache no-GQA decode (seqQ == 1): equal to the normalised bias.
     */
    @Test
    @DisplayName("Transposed bias on no-cache no-GQA decode equals the normalised bias")
    public void testTransposedBiasOnNoCacheDecode() {
        int batch = 1, heads = 4, headDim = 32, seqKV = 9;
        Nd4j.getRandom().setSeed(5566L);
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, heads, headDim).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1);
        INDArray biasRow = Nd4j.randn(DataType.FLOAT, 1, 1, 1, seqKV).muli(0.5);
        INDArray biasTransposed = biasRow.reshape(1, 1, seqKV, 1).dup();

        INDArray[] normal = Nd4j.exec(new DotProductAttentionV2(
                query, value, key, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT), biasRow,
                0.0, 0.0, false, false));
        INDArray[] transposed = Nd4j.exec(new DotProductAttentionV2(
                query, value, key, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT), biasTransposed,
                0.0, 0.0, false, false));
        for (int i = 0; i < 3; i++) {
            assertBitEqual(normal[i], transposed[i], "no-cache transposed bias output " + i);
        }
        INDArray[] expected = reference(query, key, value, biasRow, new int[]{seqKV}, 1.0 / Math.sqrt(headDim));
        assertClose(expected[0], normal[0], "no-cache biased decode output");
        assertClose(expected[1], normal[1], "no-cache biased decode scores");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Helpers
    // ─────────────────────────────────────────────────────────────────────────────

    private static INDArray[] execInPlace(INDArray query, INDArray key, INDArray value,
                                          INDArray keyCache, INDArray valueCache, long position,
                                          INDArray bias) {
        return Nd4j.exec(new DotProductAttentionV2(
                query, value, key, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT),
                keyCache.dup(), valueCache.dup(), Nd4j.scalar(DataType.INT64, position), bias,
                0.0, 0.0, false, false));
    }

    /**
     * Runs an in-place KV dot_product_attention_v2 through a frozen DSP plan fetching output 0 only,
     * so the executor hands the op empty scores/logits outputs (the output-only routes). Executes
     * several times so the replayed plan is the one returning the result.
     */
    private static INDArray runInPlaceOutputOnlyDsp(INDArray query, INDArray key, INDArray value,
                                                    INDArray keyCache, INDArray valueCache, long position,
                                                    INDArray bias, boolean causal) {
        String previousDspProperty = System.getProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
        boolean previousDspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = SameDiff.create();
        try {
            System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
            InferenceSession.setDynamicShapePlanEnabled(true);

            SDVariable q = sd.placeHolder("query", query.dataType(), query.shape());
            SDVariable k = sd.placeHolder("key", key.dataType(), key.shape());
            SDVariable v = sd.placeHolder("value", value.dataType(), value.shape());
            SDVariable kc = sd.placeHolder("key_cache", keyCache.dataType(), keyCache.shape());
            SDVariable vc = sd.placeHolder("value_cache", valueCache.dataType(), valueCache.shape());
            SDVariable pos = sd.placeHolder("cache_position", DataType.INT64);
            SDVariable b = sd.placeHolder("attention_bias", bias.dataType(), bias.shape());
            DotProductAttentionV2 op = new DotProductAttentionV2(
                    sd, q, v, k, null, null, kc, vc, pos, b, 0.0, 0.0, causal, false);
            String outputName = op.outputVariables()[0].name();

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("query", query);
            inputs.put("key", key);
            inputs.put("value", value);
            inputs.put("key_cache", keyCache.dup());
            inputs.put("value_cache", valueCache.dup());
            inputs.put("cache_position", Nd4j.scalar(DataType.INT64, position));
            inputs.put("attention_bias", bias);

            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            INDArray last = null;
            for (int execution = 0; execution < 4; execution++) {
                INDArray out = sd.output(inputs, outputName).get(outputName);
                assertNotNull(out, "Missing DPA output at execution " + execution);
                if (last != null) {
                    assertBitEqual(last, out, "output-only replay " + execution);
                }
                last = out.dup();
            }
            return last;
        } finally {
            sd.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDspEnabled);
            if (previousDspProperty == null) {
                System.clearProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
            } else {
                System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, previousDspProperty);
            }
        }
    }

    /** A BSHD cache whose rows past {@code position} hold large stale values. */
    private static INDArray staleCache(int batch, int maxKv, int kvHeads, int headDim, int position) {
        INDArray cache = Nd4j.randn(DataType.FLOAT, batch, maxKv, kvHeads, headDim).muli(0.1);
        if (position + 1 < maxKv) {
            cache.get(NDArrayIndex.all(), NDArrayIndex.interval(position + 1, maxKv),
                    NDArrayIndex.all(), NDArrayIndex.all()).assign(25.0);
        }
        return cache;
    }

    /** The cache contents after the op scatters {@code window} at {@code position}. */
    private static INDArray writeWindow(INDArray cache, INDArray window, int position) {
        INDArray written = cache.dup();
        written.get(NDArrayIndex.all(), NDArrayIndex.interval(position, position + window.size(1)),
                NDArrayIndex.all(), NDArrayIndex.all()).assign(window);
        return written;
    }

    /** Rows [start, start + length) of dimension 1, as an owned copy. */
    private static INDArray sliceSeq(INDArray array, int start, int length) {
        INDArrayIndex[] indices = new INDArrayIndex[array.rank()];
        Arrays.fill(indices, NDArrayIndex.all());
        indices[1] = NDArrayIndex.interval(start, start + length);
        return array.get(indices).dup();
    }

    /** Query row {@code row} of a [batch, heads, seqQ, seqKV] scores/logits tensor. */
    private static INDArray sliceQueryRow(INDArray array, int row) {
        return array.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(row, row + 1),
                NDArrayIndex.all()).dup();
    }

    /**
     * Reference attention in double precision over BSHD inputs. Row {@code r} attends keys
     * [0, rowBounds[r]) (one bound per query row); keys past it have logit -inf and score 0, and a
     * row whose every logit is -inf yields zeros. Bias is [1, 1, seqQ|1, seqKV] or null.
     *
     * @return {output [b, seqQ, heads, dim], scores [b, heads, seqQ, seqKV], logits [b, heads, seqQ, seqKV]}
     */
    private static INDArray[] reference(INDArray query, INDArray keys, INDArray values, INDArray bias,
                                        int[] rowBounds, double scale) {
        int batch = (int) query.size(0), seqQ = (int) query.size(1), heads = (int) query.size(2);
        int dim = (int) query.size(3), seqKV = (int) keys.size(1), kvHeads = (int) keys.size(2);
        int headsPerKv = heads / kvHeads;
        double[] q = query.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] k = keys.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] v = values.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] bb = bias == null ? null : bias.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        long biasRows = bias == null ? 1 : bias.size(2);

        double[] out = new double[batch * seqQ * heads * dim];
        double[] scores = new double[batch * heads * seqQ * seqKV];
        double[] logits = new double[batch * heads * seqQ * seqKV];
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < heads; h++) {
                int kvh = h / headsPerKv;
                for (int r = 0; r < seqQ; r++) {
                    int bound = rowBounds.length == 1 ? rowBounds[0] : rowBounds[r];
                    int rowBase = ((b * heads + h) * seqQ + r) * seqKV;
                    double max = Double.NEGATIVE_INFINITY;
                    for (int t = 0; t < seqKV; t++) {
                        double logit = Double.NEGATIVE_INFINITY;
                        if (t < bound) {
                            double dot = 0;
                            for (int d = 0; d < dim; d++) {
                                dot += q[((b * seqQ + r) * heads + h) * dim + d]
                                        * k[((b * seqKV + t) * kvHeads + kvh) * dim + d];
                            }
                            logit = dot * scale;
                            if (bb != null) logit += bb[(int) ((biasRows == 1 ? 0 : r) * seqKV + t)];
                        }
                        logits[rowBase + t] = logit;
                        max = Math.max(max, logit);
                    }
                    double sum = 0;
                    for (int t = 0; t < seqKV; t++) {
                        double e = logits[rowBase + t] == Double.NEGATIVE_INFINITY ? 0 : Math.exp(logits[rowBase + t] - max);
                        scores[rowBase + t] = e;
                        sum += e;
                    }
                    double inv = sum > 0 ? 1.0 / sum : 0.0;
                    for (int t = 0; t < seqKV; t++) scores[rowBase + t] *= inv;
                    for (int d = 0; d < dim; d++) {
                        double acc = 0;
                        for (int t = 0; t < seqKV; t++) {
                            acc += scores[rowBase + t] * v[((b * seqKV + t) * kvHeads + kvh) * dim + d];
                        }
                        out[((b * seqQ + r) * heads + h) * dim + d] = acc;
                    }
                }
            }
        }
        return new INDArray[]{
                Nd4j.create(out, new long[]{batch, seqQ, heads, dim}, DataType.DOUBLE),
                Nd4j.create(scores, new long[]{batch, heads, seqQ, seqKV}, DataType.DOUBLE),
                Nd4j.create(logits, new long[]{batch, heads, seqQ, seqKV}, DataType.DOUBLE)
        };
    }

    /** A [batch, seqKV] keep mask: 1 everywhere (unwritten cache rows included) except maskedKeys. */
    private static INDArray valueMask(int batch, int seqKV, int[] maskedKeys) {
        INDArray mask = Nd4j.ones(DataType.FLOAT, batch, seqKV);
        for (int k : maskedKeys) {
            mask.get(NDArrayIndex.all(), NDArrayIndex.point(k)).assign(0.0);
        }
        return mask;
    }

    /** The reference's view of a value mask: a [1, 1, 1, seqKV] bias, -inf at the masked keys. */
    private static INDArray exclusionBias(int seqKV, int[] maskedKeys) {
        INDArray bias = Nd4j.zeros(DataType.FLOAT, 1, 1, 1, seqKV);
        for (int k : maskedKeys) {
            bias.putScalar(new long[]{0, 0, 0, k}, Float.NEGATIVE_INFINITY);
        }
        return bias;
    }

    private static boolean contains(int[] values, int value) {
        for (int v : values) {
            if (v == value) return true;
        }
        return false;
    }

    /** Excluded keys have score exactly 0 and logit -inf on every head and query row. */
    private static void assertExcludedKeys(INDArray scores, INDArray logits, int[] keys, String what) {
        int heads = (int) scores.size(1), seqQ = (int) scores.size(2), seqKV = (int) scores.size(3);
        float[] s = scores.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] l = logits.castTo(DataType.FLOAT).dup('c').data().asFloat();
        for (int h = 0; h < heads; h++) {
            for (int r = 0; r < seqQ; r++) {
                for (int t : keys) {
                    int idx = (h * seqQ + r) * seqKV + t;
                    assertTrue(s[idx] == 0.0f, what + ": masked key " + t + " head " + h + " row " + r
                            + " must have score 0, got " + s[idx]);
                    assertEquals(Float.NEGATIVE_INFINITY, l[idx], what + ": masked key " + t + " head " + h
                            + " row " + r + " must have logit -inf");
                }
            }
        }
    }

    /**
     * Double-precision weights [b, heads, seqQ, seqKV] times BSHD values [b, seqKV, kvHeads, dim],
     * as BSHD [b, seqQ, heads, dim]. Zero weights contribute nothing, whatever the V row holds.
     */
    private static INDArray weightedValues(INDArray weights, INDArray values, int kvHeads) {
        int batch = (int) weights.size(0), heads = (int) weights.size(1), seqQ = (int) weights.size(2);
        int seqKV = (int) weights.size(3), dim = (int) values.size(3), headsPerKv = heads / kvHeads;
        double[] w = weights.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] v = values.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] out = new double[batch * seqQ * heads * dim];
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < heads; h++) {
                for (int r = 0; r < seqQ; r++) {
                    int rowBase = ((b * heads + h) * seqQ + r) * seqKV;
                    for (int d = 0; d < dim; d++) {
                        double acc = 0;
                        for (int t = 0; t < seqKV; t++) {
                            if (w[rowBase + t] == 0.0) continue;
                            acc += w[rowBase + t] * v[((b * seqKV + t) * kvHeads + h / headsPerKv) * dim + d];
                        }
                        out[((b * seqQ + r) * heads + h) * dim + d] = acc;
                    }
                }
            }
        }
        return Nd4j.create(out, new long[]{batch, seqQ, heads, dim}, DataType.DOUBLE);
    }

    /** Scores past each row's bound are exactly 0 and logits there are -inf. */
    private static void assertMaskedTail(INDArray scores, INDArray logits, int[] rowBounds) {
        int heads = (int) scores.size(1), seqQ = (int) scores.size(2), seqKV = (int) scores.size(3);
        float[] s = scores.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] l = logits.castTo(DataType.FLOAT).dup('c').data().asFloat();
        for (int h = 0; h < heads; h++) {
            for (int r = 0; r < seqQ; r++) {
                int bound = rowBounds.length == 1 ? rowBounds[0] : rowBounds[r];
                for (int t = bound; t < seqKV; t++) {
                    int idx = (h * seqQ + r) * seqKV + t;
                    // Value comparison: a signed zero is a zero score (JUnit's float equality
                    // compares bit patterns).
                    assertTrue(s[idx] == 0.0f,
                            "score at head " + h + " row " + r + " key " + t + " must be 0, got " + s[idx]);
                    assertEquals(Float.NEGATIVE_INFINITY, l[idx],
                            "logit at head " + h + " row " + r + " key " + t + " must be -inf");
                }
            }
        }
    }

    private static void assertClose(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + " shape");
        double maxDiff = expected.castTo(DataType.DOUBLE).sub(actual.castTo(DataType.DOUBLE))
                .amaxNumber().doubleValue();
        assertTrue(maxDiff < TOLERANCE, what + " differs from reference by " + maxDiff);
    }

    private static void assertBitEqual(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + " shape");
        float[] e = expected.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] a = actual.castTo(DataType.FLOAT).dup('c').data().asFloat();
        for (int i = 0; i < e.length; i++) {
            assertEquals(Float.floatToIntBits(e[i]), Float.floatToIntBits(a[i]),
                    what + " differs at flat index " + i + ": " + e[i] + " vs " + a[i]);
        }
    }

    private static void assertAllZero(INDArray array, String what) {
        float[] values = array.castTo(DataType.FLOAT).dup('c').data().asFloat();
        for (int i = 0; i < values.length; i++) {
            // Value comparison: -0.0 (a sum of 0 * negative V terms) is a zero output.
            assertTrue(values[i] == 0.0f, what + " must be zero at flat index " + i + ", got " + values[i]);
        }
    }

    private static void assertNoNaN(INDArray[] outputs, String what) {
        assertFalse(outputs[0].isNaN().any(), what + ": output contains NaN");
        assertFalse(outputs[1].isNaN().any(), what + ": scores contain NaN");
        assertFalse(outputs[2].isNaN().any(), what + ": logits contain NaN");
    }
}
