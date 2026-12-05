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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * Closed-form gradient checks of {@code dot_product_attention_v2_bp} (rank 3, and rank 4 BSHD head by head, with as
 * many and with fewer key/value heads than query heads) with query and value masks, in DOUBLE and FLOAT32, with and
 * without training dropout.
 *
 * <p>The contract these tests pin down is Keras' Attention layer, which the forward op implements:
 * <pre>
 *   logits  = scale * Q K^T, with values where valueMask == 0 excluded
 *   weights = softmax(logits)               (last axis)
 *   dropped = weights * keep / (1 - p)      (training dropout; returned unmasked as output 1)
 *   out     = (dropped @ V) * queryMask[..., None]
 * </pre>
 * A masked query's output row is zero, and the weights it attended with stay visible. (The op once multiplied the
 * returned weights by the query mask instead, left the output unmasked, and then read the masked weights back in the
 * backward as if they were the softmax: every gradient of a masked query's batch was zero.)
 *
 * <p>Math of the expected gradients, for upstream gradient E of {@code out}, E' = E * queryMask[..., None], W the
 * softmax weights and {@code dW = E' V^T}:
 * <pre>
 *   dV = W^T E'
 *   dLogits = W * (dW - rowsum(dW * W))     (zero at masked values, where W == 0)
 *   dQ = scale * dLogits K
 *   dK = scale * dLogits^T Q
 * </pre>
 * The reference below evaluates these with plain loops, independent of libnd4j.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
@Tag(TagNames.FULL_CI)
@DisplayName("DotProductAttentionV2 query/value mask gradients (closed form)")
public class TestDotProductAttentionV2MaskGradients extends BaseOpValidation {

    private static final int BATCH = 4;
    private static final int QUERY_LENGTH = 3;
    private static final int VALUE_LENGTH = 5;
    private static final int DIM = 4;
    // Exactly representable in float32: the fused (unmasked) path narrows the scale to float
    private static final double SCALE = 0.625;
    private static final double TOLERANCE = 1e-8;
    private static final double FLOAT_TOLERANCE = 1e-5;
    // Rank 4 BSHD: every head with its own keys and values
    private static final int HEADS = 2;
    // Training drop probability; the keep mask the forward drew (output 3) is replayed by the backward
    private static final double DROPOUT = 0.3;
    // Rank 4 GQA: query head h reads key/value head h / (GQA_QUERY_HEADS / GQA_KV_HEADS)
    private static final int GQA_QUERY_HEADS = 4;
    private static final int GQA_KV_HEADS = 2;

    // queryMask [batch, Tq]: batch 0 is masked entirely, batch 3 partially
    private static final double[][] QUERY_MASK = {{0, 0, 0}, {1, 0, 1}, {1, 1, 1}, {0, 1, 0}};
    // valueMask [batch, Tv]: every batch keeps at least one value
    private static final double[][] VALUE_MASK = {{1, 1, 0, 1, 1}, {1, 0, 1, 1, 0}, {0, 1, 1, 1, 1}, {1, 1, 1, 0, 1}};

    @Override
    public long getTimeoutMilliseconds() {
        return 90000L;
    }

    // ========================= op level =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("query + value mask: dQ, dK, dV match the closed form")
    public void testBackwardWithQueryAndValueMask(Nd4jBackend backend) {
        checkAgainstClosedForm("query+value mask", QUERY_MASK, VALUE_MASK);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("query mask only: dQ, dK, dV match the closed form")
    public void testBackwardWithQueryMaskOnly(Nd4jBackend backend) {
        checkAgainstClosedForm("query mask only", QUERY_MASK, null);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("value mask only: dQ, dK, dV match the closed form")
    public void testBackwardWithValueMaskOnly(Nd4jBackend backend) {
        checkAgainstClosedForm("value mask only", null, VALUE_MASK);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("no masks: dQ, dK, dV match the closed form")
    public void testBackwardWithoutMasks(Nd4jBackend backend) {
        checkAgainstClosedForm("no masks", null, null);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("rank 4 BSHD, query + value mask: the mask scales every head's output and gradient")
    public void testRank4BackwardWithQueryAndValueMask(Nd4jBackend backend) {
        checkAgainstClosedForm("rank 4 query+value mask", QUERY_MASK, VALUE_MASK, DataType.DOUBLE, HEADS, 0.0,
                TOLERANCE);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("FLOAT32 rank 3 and rank 4, query + value mask: dQ, dK, dV match the closed form")
    public void testFloatBackwardWithQueryAndValueMask(Nd4jBackend backend) {
        checkAgainstClosedForm("float query+value mask", QUERY_MASK, VALUE_MASK, DataType.FLOAT, 1, 0.0,
                FLOAT_TOLERANCE);
        checkAgainstClosedForm("float rank 4 query+value mask", QUERY_MASK, VALUE_MASK, DataType.FLOAT, HEADS, 0.0,
                FLOAT_TOLERANCE);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("rank 4 GQA, query + value mask: one [batch, length] mask serves every query head of a group")
    public void testGqaBackwardWithQueryAndValueMask(Nd4jBackend backend) {
        checkGqaAgainstClosedForm("gqa query+value mask", DataType.DOUBLE, TOLERANCE);
        checkGqaAgainstClosedForm("float gqa query+value mask", DataType.FLOAT, FLOAT_TOLERANCE);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("training dropout + query mask: the mask scales the dropped output, the weights stay unmasked")
    public void testBackwardWithQueryMaskAndDropout(Nd4jBackend backend) {
        checkAgainstClosedForm("dropout query+value mask", QUERY_MASK, VALUE_MASK, DataType.DOUBLE, 1, DROPOUT,
                TOLERANCE);
        checkAgainstClosedForm("dropout rank 4 query mask", QUERY_MASK, null, DataType.DOUBLE, HEADS, DROPOUT,
                TOLERANCE);
    }

    // ========================= SameDiff level =========================

    /**
     * The failing scenario of {@code TestReductionOpValidation#testDotProductAttentionV2WithMask} with fixed data:
     * a norm1 loss over positive outputs (upstream gradient of ones), a query mask that masks a whole batch, and the
     * gradients taken through {@code DotProductAttentionV2#doDiff}.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("SameDiff gradients keep a fully query-masked batch")
    public void testSameDiffGradientsWithMaskedQueryBatch(Nd4jBackend backend) {
        double[][][] query = queries();
        double[][][] keys = keys();
        double[][][] values = values();
        double[][][] ones = filled(BATCH, QUERY_LENGTH, DIM, 1.0);

        SameDiff sd = SameDiff.create();
        SDVariable sdQuery = sd.var("q", Nd4j.createFromArray(query));
        SDVariable sdValues = sd.var("values", Nd4j.createFromArray(values));
        SDVariable sdKeys = sd.var("keys", Nd4j.createFromArray(keys));
        SDVariable sdQueryMask = sd.constant("queryMask", Nd4j.createFromArray(QUERY_MASK));
        SDVariable sdValueMask = sd.constant("valueMask", Nd4j.createFromArray(VALUE_MASK));

        SDVariable attention = sd.nn().dotProductAttentionV2(sdQuery, sdValues, sdKeys, sdQueryMask, sdValueMask,
                SCALE, 0.0, false, true);
        SDVariable loss = attention.norm1("loss");
        loss.markAsLoss();

        Map<String, INDArray> gradients = sd.calculateGradients(null, "q", "values", "keys");
        Expected expected = reference(query, keys, values, QUERY_MASK, VALUE_MASK, ones, SCALE, null, 0.0);

        assertClose("dQ", expected.dQ, gradients.get("q"));
        assertClose("dValues", expected.dV, gradients.get("values"));
        assertClose("dKeys", expected.dK, gradients.get("keys"));
        sd.close();
    }

    // ========================= helpers =========================

    /**
     * Runs {@code dot_product_attention_v2} and {@code dot_product_attention_v2_bp} on the same inputs and compares
     * the forward output and the three gradients with the closed form.
     */
    private static void checkAgainstClosedForm(String label, double[][] queryMask, double[][] valueMask) {
        checkAgainstClosedForm(label, queryMask, valueMask, DataType.DOUBLE, 1, 0.0, TOLERANCE);
    }

    /**
     * {@code heads == 1} runs rank 3 [batch, seq, DIM]; {@code heads > 1} runs rank 4 BSHD [batch, seq, heads, DIM],
     * whose expected values are the rank-3 closed form of every head. With {@code dropout > 0} the forward trains,
     * and the keep mask it returns (output 3) is replayed by the backward and by the reference.
     */
    private static void checkAgainstClosedForm(String label, double[][] queryMask, double[][] valueMask,
                                               DataType dtype, int heads, double dropout, double tolerance) {
        double[][][] query = queries(heads);
        double[][][] keys = keys(heads);
        double[][][] values = values(heads);
        double[][][] upstream = upstreamGradient(heads);

        INDArray queryArray = asInput(query, heads, dtype);
        INDArray keysArray = asInput(keys, heads, dtype);
        INDArray valuesArray = asInput(values, heads, dtype);
        INDArray upstreamArray = asInput(upstream, heads, dtype);

        DynamicCustomOp forward = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(queryArray, valuesArray, keysArray, maskOrEmpty(queryMask), maskOrEmpty(valueMask))
                .addFloatingPointArguments(SCALE, dropout)  // T_ARG: scale, dropout
                .addBooleanArguments(false, true, true)     // B_ARG: useCausalMask, training, useFlashAttention
                .build();
        INDArray[] forwardOutputs = Nd4j.exec(forward);
        INDArray keepMask = dropout > 0.0 ? forwardOutputs[3] : Nd4j.empty(dtype);

        // Backward inputs: queries, values, keys, out, weights, logits, eps, dropoutMask, queryMask, valueMask
        DynamicCustomOp backward = DynamicCustomOp.builder("dot_product_attention_v2_bp")
                .addInputs(queryArray, valuesArray, keysArray, forwardOutputs[0], forwardOutputs[1],
                        forwardOutputs[2], upstreamArray, keepMask, maskOrEmpty(queryMask), maskOrEmpty(valueMask))
                .addFloatingPointArguments(SCALE, dropout)  // T_ARG: scale, dropout
                .addBooleanArguments(false, true)           // B_ARG: useCausalMask, training
                .build();
        INDArray[] gradients = Nd4j.exec(backward);

        for (int h = 0; h < heads; h++) {
            String head = heads == 1 ? label : label + " head " + h;
            double[][][] keep = dropout > 0.0 ? keepOfHead(forwardOutputs[3], h, heads) : null;
            Expected expected = reference(headOf(query, h), headOf(keys, h), headOf(values, h), queryMask, valueMask,
                    headOf(upstream, h), SCALE, keep, dropout);

            // The query mask zeroes a masked query's output row and leaves the returned weights alone (class comment)
            assertClose(head + " out", expected.out, sequenceView(forwardOutputs[0], h, heads), tolerance);
            assertClose(head + " weights", expected.weights, weightsView(forwardOutputs[1], h, heads), tolerance);
            // Backward outputs are ordered like the forward inputs: queries, values, keys
            assertClose(head + " dQ", expected.dQ, sequenceView(gradients[0], h, heads), tolerance);
            assertClose(head + " dV", expected.dV, sequenceView(gradients[1], h, heads), tolerance);
            assertClose(head + " dK", expected.dK, sequenceView(gradients[2], h, heads), tolerance);
        }
    }

    /**
     * Rank 4 BSHD with {@code GQA_QUERY_HEADS} query heads over {@code GQA_KV_HEADS} key/value heads and the
     * [batch, length] query and value masks. Query head h attends with key/value head g = h / group, so its output,
     * weights and dQ are the rank-3 closed form of (h, g), and dK/dV of head g sum the closed forms of its group.
     */
    private static void checkGqaAgainstClosedForm(String label, DataType dtype, double tolerance) {
        double[][][] query = queries(GQA_QUERY_HEADS);
        double[][][] keys = keys(GQA_KV_HEADS);
        double[][][] values = values(GQA_KV_HEADS);
        double[][][] upstream = upstreamGradient(GQA_QUERY_HEADS);

        INDArray queryArray = asInput(query, GQA_QUERY_HEADS, dtype);
        INDArray keysArray = asInput(keys, GQA_KV_HEADS, dtype);
        INDArray valuesArray = asInput(values, GQA_KV_HEADS, dtype);
        INDArray upstreamArray = asInput(upstream, GQA_QUERY_HEADS, dtype);

        DynamicCustomOp forward = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(queryArray, valuesArray, keysArray, maskOrEmpty(QUERY_MASK), maskOrEmpty(VALUE_MASK))
                .addFloatingPointArguments(SCALE, 0.0)      // T_ARG: scale, dropout
                .addBooleanArguments(false, true, true)     // B_ARG: useCausalMask, training, useFlashAttention
                .build();
        INDArray[] forwardOutputs = Nd4j.exec(forward);

        DynamicCustomOp backward = DynamicCustomOp.builder("dot_product_attention_v2_bp")
                .addInputs(queryArray, valuesArray, keysArray, forwardOutputs[0], forwardOutputs[1],
                        forwardOutputs[2], upstreamArray, Nd4j.empty(dtype), maskOrEmpty(QUERY_MASK),
                        maskOrEmpty(VALUE_MASK))
                .addFloatingPointArguments(SCALE, 0.0)      // T_ARG: scale, dropout
                .addBooleanArguments(false, true)           // B_ARG: useCausalMask, training
                .build();
        INDArray[] gradients = Nd4j.exec(backward);

        int group = GQA_QUERY_HEADS / GQA_KV_HEADS;
        double[][][][] expectedDV = new double[GQA_KV_HEADS][BATCH][VALUE_LENGTH][DIM];
        double[][][][] expectedDK = new double[GQA_KV_HEADS][BATCH][VALUE_LENGTH][DIM];
        for (int h = 0; h < GQA_QUERY_HEADS; h++) {
            int g = h / group;
            String head = label + " query head " + h;
            Expected expected = reference(headOf(query, h), headOf(keys, g), headOf(values, g), QUERY_MASK,
                    VALUE_MASK, headOf(upstream, h), SCALE, null, 0.0);
            assertClose(head + " out", expected.out, sequenceView(forwardOutputs[0], h, GQA_QUERY_HEADS), tolerance);
            assertClose(head + " weights", expected.weights, weightsView(forwardOutputs[1], h, GQA_QUERY_HEADS),
                    tolerance);
            assertClose(head + " dQ", expected.dQ, sequenceView(gradients[0], h, GQA_QUERY_HEADS), tolerance);
            addInto(expectedDV[g], expected.dV);
            addInto(expectedDK[g], expected.dK);
        }
        for (int g = 0; g < GQA_KV_HEADS; g++) {
            String head = label + " key/value head " + g;
            assertClose(head + " dV", expectedDV[g], sequenceView(gradients[1], g, GQA_KV_HEADS), tolerance);
            assertClose(head + " dK", expectedDK[g], sequenceView(gradients[2], g, GQA_KV_HEADS), tolerance);
        }
    }

    private static void addInto(double[][][] target, double[][][] source) {
        for (int b = 0; b < target.length; b++) {
            for (int r = 0; r < target[b].length; r++) {
                for (int c = 0; c < target[b][r].length; c++) {
                    target[b][r][c] += source[b][r][c];
                }
            }
        }
    }

    private static INDArray maskOrEmpty(double[][] mask) {
        return mask == null ? Nd4j.empty(DataType.DOUBLE) : Nd4j.createFromArray(mask);
    }

    /** [batch, seq, heads * DIM] data as the op input: rank 3 for one head, rank 4 BSHD otherwise. */
    private static INDArray asInput(double[][][] data, int heads, DataType dtype) {
        INDArray array = Nd4j.createFromArray(data).castTo(dtype);
        return heads == 1 ? array : array.reshape('c', data.length, data[0].length, heads, DIM).dup('c');
    }

    /** Head {@code h} of [batch, seq, heads * DIM] data, as [batch, seq, DIM]. */
    private static double[][][] headOf(double[][][] data, int h) {
        double[][][] head = new double[data.length][data[0].length][DIM];
        for (int b = 0; b < data.length; b++) {
            for (int t = 0; t < data[b].length; t++) {
                System.arraycopy(data[b][t], h * DIM, head[b][t], 0, DIM);
            }
        }
        return head;
    }

    /** Head {@code h} of a [batch, seq, DIM] (rank 3) or BSHD (rank 4) array, as a [batch, seq, DIM] view. */
    private static INDArray sequenceView(INDArray array, int h, int heads) {
        return heads == 1 ? array : array.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.point(h),
                NDArrayIndex.all());
    }

    /** Head {@code h} of [batch, Tq, Tv] (rank 3) or [batch, heads, Tq, Tv] (rank 4) weights, as [batch, Tq, Tv]. */
    private static INDArray weightsView(INDArray array, int h, int heads) {
        return heads == 1 ? array : array.get(NDArrayIndex.all(), NDArrayIndex.point(h), NDArrayIndex.all(),
                NDArrayIndex.all());
    }

    private static double[][][] keepOfHead(INDArray keepMask, int h, int heads) {
        INDArray view = weightsView(keepMask, h, heads);
        double[][][] keep = new double[BATCH][QUERY_LENGTH][VALUE_LENGTH];
        for (int b = 0; b < BATCH; b++) {
            for (int i = 0; i < QUERY_LENGTH; i++) {
                for (int j = 0; j < VALUE_LENGTH; j++) {
                    keep[b][i][j] = view.getDouble(b, i, j);
                }
            }
        }
        return keep;
    }

    private static double[][][] queries() {
        return queries(1);
    }

    private static double[][][] keys() {
        return keys(1);
    }

    private static double[][][] values() {
        return values(1);
    }

    private static double[][][] queries(int heads) {
        return pattern(BATCH, QUERY_LENGTH, heads * DIM, 0.37, 0.11, 0.0, 0.8);
    }

    private static double[][][] keys(int heads) {
        return pattern(BATCH, VALUE_LENGTH, heads * DIM, 0.23, 0.5, 0.0, 0.9);
    }

    /** Strictly positive, so that a norm1 loss over the attention output has an upstream gradient of ones. */
    private static double[][][] values(int heads) {
        return pattern(BATCH, VALUE_LENGTH, heads * DIM, 0.31, 1.0, 1.0, 0.4);
    }

    private static double[][][] upstreamGradient(int heads) {
        return pattern(BATCH, QUERY_LENGTH, heads * DIM, 0.17, 0.3, 0.0, 1.0);
    }

    private static double[][][] pattern(int batch, int rows, int cols, double frequency, double phase,
                                        double offset, double amplitude) {
        double[][][] tensor = new double[batch][rows][cols];
        int n = 0;
        for (int b = 0; b < batch; b++) {
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++, n++) {
                    tensor[b][r][c] = offset + amplitude * Math.sin(frequency * n + phase);
                }
            }
        }
        return tensor;
    }

    private static double[][][] filled(int batch, int rows, int cols, double value) {
        double[][][] tensor = new double[batch][rows][cols];
        for (int b = 0; b < batch; b++) {
            for (int r = 0; r < rows; r++) {
                Arrays.fill(tensor[b][r], value);
            }
        }
        return tensor;
    }

    private static void assertClose(String name, double[][][] expected, INDArray actual) {
        assertClose(name, expected, actual, TOLERANCE);
    }

    private static void assertClose(String name, double[][][] expected, INDArray actual, double tolerance) {
        assertNotNull(actual, name + ": no array");
        assertEquals(expected.length, actual.size(0), name + ": batch size");
        assertEquals(expected[0].length, actual.size(1), name + ": rows");
        assertEquals(expected[0][0].length, actual.size(2), name + ": columns");
        for (int b = 0; b < expected.length; b++) {
            for (int r = 0; r < expected[b].length; r++) {
                for (int c = 0; c < expected[b][r].length; c++) {
                    assertEquals(expected[b][r][c], actual.getDouble(b, r, c), tolerance,
                            name + "[" + b + "," + r + "," + c + "]");
                }
            }
        }
    }

    private static final class Expected {
        final double[][][] out;
        final double[][][] weights;
        final double[][][] dQ;
        final double[][][] dV;
        final double[][][] dK;

        Expected(double[][][] out, double[][][] weights, double[][][] dQ, double[][][] dV, double[][][] dK) {
            this.out = out;
            this.weights = weights;
            this.dQ = dQ;
            this.dV = dV;
            this.dK = dK;
        }
    }

    /**
     * Forward output, weights and gradients of {@code out = (Pd V) * queryMask[..., None]} with
     * {@code Pd = W * keep / (1 - dropout)} (just W without a keep mask) and {@code W = softmax(scale * Q K^T masked)},
     * for the upstream gradient {@code upstream}, evaluated with plain loops. The returned weights are Pd. Values with
     * {@code valueMask == 0} are excluded from the softmax. Every batch must keep at least one value.
     */
    private static Expected reference(double[][][] q, double[][][] keys, double[][][] values, double[][] queryMask,
                                      double[][] valueMask, double[][][] upstream, double scale, double[][][] keep,
                                      double dropout) {
        int batch = q.length;
        int queryLength = q[0].length;
        int dim = q[0][0].length;
        int valueLength = keys[0].length;
        int valueDim = values[0][0].length;

        double[][][] out = new double[batch][queryLength][valueDim];
        double[][][] weightsOut = new double[batch][queryLength][valueLength];
        double[][][] dQ = new double[batch][queryLength][dim];
        double[][][] dV = new double[batch][valueLength][valueDim];
        double[][][] dK = new double[batch][valueLength][dim];

        for (int b = 0; b < batch; b++) {
            for (int i = 0; i < queryLength; i++) {
                double[] logits = new double[valueLength];
                boolean[] kept = new boolean[valueLength];
                double max = Double.NEGATIVE_INFINITY;
                for (int j = 0; j < valueLength; j++) {
                    kept[j] = valueMask == null || valueMask[b][j] != 0.0;
                    if (!kept[j]) {
                        continue;
                    }
                    double dot = 0.0;
                    for (int k = 0; k < dim; k++) {
                        dot += q[b][i][k] * keys[b][j][k];
                    }
                    logits[j] = scale * dot;
                    max = Math.max(max, logits[j]);
                }

                double[] weights = new double[valueLength];
                double sum = 0.0;
                for (int j = 0; j < valueLength; j++) {
                    weights[j] = kept[j] ? Math.exp(logits[j] - max) : 0.0;
                    sum += weights[j];
                }
                for (int j = 0; j < valueLength; j++) {
                    weights[j] /= sum;
                }

                // Pd = W * keep / (1 - p): the returned weights and what multiplies V
                double[] dropped = new double[valueLength];
                for (int j = 0; j < valueLength; j++) {
                    dropped[j] = keep == null ? weights[j] : weights[j] * keep[b][i][j] / (1.0 - dropout);
                }
                weightsOut[b][i] = dropped.clone();

                // out = (Pd V) * queryMask, and the gradient of Pd V is E' = E * queryMask
                double queryKept = queryMask == null ? 1.0 : queryMask[b][i];
                for (int j = 0; j < valueLength; j++) {
                    for (int d = 0; d < valueDim; d++) {
                        out[b][i][d] += queryKept * dropped[j] * values[b][j][d];
                    }
                }

                // dPd = E' V^T, dV = Pd^T E', and dW = dPd * keep / (1 - p)
                double[] dWeights = new double[valueLength];
                for (int j = 0; j < valueLength; j++) {
                    for (int d = 0; d < valueDim; d++) {
                        double gradient = queryKept * upstream[b][i][d];
                        dWeights[j] += gradient * values[b][j][d];
                        dV[b][j][d] += dropped[j] * gradient;
                    }
                    if (keep != null) {
                        dWeights[j] *= keep[b][i][j] / (1.0 - dropout);
                    }
                }

                // dLogits = W * (dW - rowsum(dW * W)); dQ = scale * dLogits K; dK = scale * dLogits^T Q
                double weighted = 0.0;
                for (int j = 0; j < valueLength; j++) {
                    weighted += weights[j] * dWeights[j];
                }
                for (int j = 0; j < valueLength; j++) {
                    double dLogit = scale * weights[j] * (dWeights[j] - weighted);
                    for (int k = 0; k < dim; k++) {
                        dQ[b][i][k] += dLogit * keys[b][j][k];
                        dK[b][j][k] += dLogit * q[b][i][k];
                    }
                }
            }
        }
        return new Expected(out, weightsOut, dQ, dV, dK);
    }
}
