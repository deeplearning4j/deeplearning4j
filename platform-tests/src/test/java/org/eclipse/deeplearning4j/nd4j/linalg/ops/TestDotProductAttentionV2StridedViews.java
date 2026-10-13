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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Rank-3 dot_product_attention_v2 forward on layouts and sizes the fused kernels must handle
 * without copies: permuted and sliced Q/K/V views, a value width different from the query/key
 * width, an ONNX (source, target) bias and causal attention with more query rows than one grid
 * axis can hold (65535).
 *
 * <p>A single requested output runs the fused 3D kernel on CUDA (one block per query row, Q/K/V
 * read through their own strides); requesting the weights and logits as well runs Q K^T, the
 * bias add and the fused causal row softmax (a grid-stride loop over batch * seqQ rows). Both
 * are checked against a double-precision reference:
 * <pre>
 *   logits[b, i, j] = scale * sum_d Q[b, i, d] K[b, j, d] + bias(b, i, j)
 *   causal: key j is excluded (weight 0) when j &gt; i + max(seqKV - seqQ, 0)
 *   P = row softmax(logits), out[b, i, :] = sum_j P[b, i, j] V[b, j, :]
 * </pre>
 * A bias given as [..., seqKV, seqQ] with seqQ != seqKV is the transposed (source, target) form:
 * bias(b, i, j) = bias[b, j, i].
 */
public class TestDotProductAttentionV2StridedViews {

    /** FLOAT op vs the double reference. */
    private static final double FLOAT_TOLERANCE = 1e-4;
    /** The same op on a view and on its contiguous copy (identical math, possibly another gemm path). */
    private static final double VIEW_TOLERANCE = 1e-5;

    @Test
    @DisplayName("Permuted and sliced rank-3 Q/K/V views (dk != dv) match contiguous copies and the reference")
    public void testPermutedAndSlicedViewsMatchContiguousCopies() {
        int batch = 3, seqQ = 37, seqKV = 53, qkDim = 24, valueDim = 40;
        Nd4j.getRandom().setSeed(4242L);
        // Q: a permuted view of [batch, qkDim, seqQ] -> [batch, seqQ, qkDim] (unit stride on seqQ).
        INDArray q = Nd4j.randn(DataType.FLOAT, batch, qkDim, seqQ).muli(0.5).permute(0, 2, 1);
        // K: a slice of the feature axis of a wider array (row stride qkDim + 5, offset 2).
        INDArray kWide = Nd4j.randn(DataType.FLOAT, batch, seqKV, qkDim + 5).muli(0.5);
        INDArray k = kWide.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(2, 2 + qkDim));
        // V: batch and sequence axes swapped, [seqKV, batch, valueDim] -> [batch, seqKV, valueDim].
        INDArray v = Nd4j.randn(DataType.FLOAT, seqKV, batch, valueDim).muli(0.5).permute(1, 0, 2);
        assertNotContiguous(q, "q");
        assertNotContiguous(k, "k");
        assertNotContiguous(v, "v");

        double scale = 1.0 / Math.sqrt(qkDim);
        for (boolean causal : new boolean[] {false, true}) {
            INDArray viewOut = execSingleOutput(q, v, k, null, scale, causal);
            INDArray copyOut = execSingleOutput(q.dup('c'), v.dup('c'), k.dup('c'), null, scale, causal);
            assertArrayEquals(new long[] {batch, seqQ, valueDim}, viewOut.shape(), "output shape, causal=" + causal);
            assertClose(copyOut, viewOut, VIEW_TOLERANCE, "views vs contiguous copies, causal=" + causal);
            Reference ref = reference(q, k, v, null, false, scale, causal);
            assertClose(ref.out, viewOut, FLOAT_TOLERANCE, "views vs reference, causal=" + causal);

            // The weights/logits route (Q K^T + fused row softmax) on the same views.
            INDArray[] withScores = execWithScores(q, v, k, null, scale, causal);
            assertClose(ref.out, withScores[0], FLOAT_TOLERANCE, "weights route output, causal=" + causal);
            assertClose(ref.weights, withScores[1], FLOAT_TOLERANCE, "weights route weights, causal=" + causal);
        }
    }

    @Test
    @DisplayName("ONNX (source, target) bias [batch, seqKV, seqQ] is read transposed on every route")
    public void testOnnxTransposedBiasMatchesNormalizedBias() {
        int batch = 2, seqQ = 19, seqKV = 29, qkDim = 16, valueDim = 12;
        Nd4j.getRandom().setSeed(777L);
        INDArray q = Nd4j.randn(DataType.FLOAT, batch, seqQ, qkDim).muli(0.5);
        INDArray k = Nd4j.randn(DataType.FLOAT, batch, seqKV, qkDim).muli(0.5);
        INDArray v = Nd4j.randn(DataType.FLOAT, batch, seqKV, valueDim).muli(0.5);
        INDArray sourceTarget = Nd4j.randn(DataType.FLOAT, batch, seqKV, seqQ);
        INDArray targetSource = sourceTarget.permute(0, 2, 1).dup('c');
        double scale = 1.0 / Math.sqrt(qkDim);

        for (boolean causal : new boolean[] {false, true}) {
            Reference ref = reference(q, k, v, sourceTarget, true, scale, causal);
            INDArray flipped = execSingleOutput(q, v, k, sourceTarget, scale, causal);
            INDArray normal = execSingleOutput(q, v, k, targetSource, scale, causal);
            assertClose(ref.out, flipped, FLOAT_TOLERANCE, "fused route, [b, seqKV, seqQ] bias, causal=" + causal);
            assertClose(normal, flipped, VIEW_TOLERANCE, "fused route, flipped vs normalized bias, causal=" + causal);

            INDArray[] flippedScores = execWithScores(q, v, k, sourceTarget, scale, causal);
            assertClose(ref.out, flippedScores[0], FLOAT_TOLERANCE, "weights route output, causal=" + causal);
            assertClose(ref.weights, flippedScores[1], FLOAT_TOLERANCE, "weights route weights, causal=" + causal);
        }

        // A shared rank-2 [seqKV, seqQ] bias follows the same rule.
        INDArray shared = Nd4j.randn(DataType.FLOAT, seqKV, seqQ);
        INDArray sharedBatched = Nd4j.create(DataType.FLOAT, batch, seqKV, seqQ);
        for (int b = 0; b < batch; b++) {
            sharedBatched.get(NDArrayIndex.point(b), NDArrayIndex.all(), NDArrayIndex.all()).assign(shared);
        }
        Reference ref = reference(q, k, v, sharedBatched, true, scale, false);
        assertClose(ref.out, execSingleOutput(q, v, k, shared, scale, false), FLOAT_TOLERANCE,
                "fused route, rank-2 [seqKV, seqQ] bias");
    }

    @Test
    @DisplayName("Causal attention over more than 65535 query rows covers every row")
    public void testCausalManyRows() {
        // Weights route: batch * seqQ = 70,000 softmax rows (> 65535, the row-block grid cap).
        int batch = 70, seqQ = 1000, seqKV = 8, qkDim = 8, valueDim = 6;
        Nd4j.getRandom().setSeed(31337L);
        INDArray q = Nd4j.randn(DataType.FLOAT, batch, seqQ, qkDim);
        INDArray k = Nd4j.randn(DataType.FLOAT, batch, seqKV, qkDim);
        INDArray v = Nd4j.randn(DataType.FLOAT, batch, seqKV, valueDim);
        double scale = 1.0 / Math.sqrt(qkDim);
        Reference ref = reference(q, k, v, null, false, scale, true);
        INDArray[] withScores = execWithScores(q, v, k, null, scale, true);
        assertClose(ref.weights, withScores[1], FLOAT_TOLERANCE, "causal weights over 70,000 rows");
        assertClose(ref.out, withScores[0], FLOAT_TOLERANCE, "causal output over 70,000 rows");
        assertClose(ref.out, execSingleOutput(q, v, k, null, scale, true), FLOAT_TOLERANCE,
                "fused route, causal output over 70,000 rows");

        // Fused route: 70,000 query rows of one batch on the query grid axis.
        int longSeqQ = 70_000, longSeqKV = 16;
        INDArray qLong = Nd4j.randn(DataType.FLOAT, 1, longSeqQ, qkDim);
        INDArray kLong = Nd4j.randn(DataType.FLOAT, 1, longSeqKV, qkDim);
        INDArray vLong = Nd4j.randn(DataType.FLOAT, 1, longSeqKV, valueDim);
        Reference longRef = reference(qLong, kLong, vLong, null, false, scale, true);
        assertClose(longRef.out, execSingleOutput(qLong, vLong, kLong, null, scale, true), FLOAT_TOLERANCE,
                "fused route, causal output over 70,000 query rows of one batch");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Op execution
    // ─────────────────────────────────────────────────────────────────────────────

    /** One output only: the fused rank-3 kernel on CUDA. Inputs: q, v, k[, qMask, vMask, bias]. */
    private static INDArray execSingleOutput(INDArray q, INDArray v, INDArray k, INDArray bias, double scale,
                                             boolean causal) {
        INDArray out = Nd4j.create(q.dataType(), q.size(0), q.size(1), v.size(2));
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("dot_product_attention_v2");
        if (bias == null) {
            builder.addInputs(q, v, k);
        } else {
            builder.addInputs(q, v, k, Nd4j.empty(q.dataType()), Nd4j.empty(q.dataType()), bias);
        }
        DynamicCustomOp op = builder.addOutputs(out)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(causal, false, true)
                .build();
        Nd4j.exec(op);
        return out;
    }

    /** Output, weights and logits: Q K^T, the bias add and the fused causal row softmax. */
    private static INDArray[] execWithScores(INDArray q, INDArray v, INDArray k, INDArray bias, double scale,
                                             boolean causal) {
        long batch = q.size(0), seqQ = q.size(1), seqKV = k.size(1);
        INDArray out = Nd4j.create(q.dataType(), batch, seqQ, v.size(2));
        INDArray weights = Nd4j.create(q.dataType(), batch, seqQ, seqKV);
        INDArray logits = Nd4j.create(q.dataType(), batch, seqQ, seqKV);
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("dot_product_attention_v2");
        if (bias == null) {
            builder.addInputs(q, v, k);
        } else {
            builder.addInputs(q, v, k, Nd4j.empty(q.dataType()), Nd4j.empty(q.dataType()), bias);
        }
        DynamicCustomOp op = builder.addOutputs(out, weights, logits)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(causal, false, true)
                .build();
        Nd4j.exec(op);
        return new INDArray[] {out, weights, logits};
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Double-precision reference
    // ─────────────────────────────────────────────────────────────────────────────

    private static final class Reference {
        double[] out;      // [batch, seqQ, valueDim]
        double[] weights;  // [batch, seqQ, seqKV]
    }

    /**
     * @param bias           null, or rank 3: [batch, seqQ, seqKV], or [batch, seqKV, seqQ] when
     *                       {@code sourceTarget}
     */
    private static Reference reference(INDArray qArr, INDArray kArr, INDArray vArr, INDArray bias,
                                       boolean sourceTarget, double scale, boolean causal) {
        int batch = (int) qArr.size(0), seqQ = (int) qArr.size(1), qkDim = (int) qArr.size(2);
        int seqKV = (int) kArr.size(1), valueDim = (int) vArr.size(2);
        double[] q = flat(qArr), k = flat(kArr), v = flat(vArr);
        double[] bb = bias == null ? null : flat(bias);
        int causalOffset = Math.max(seqKV - seqQ, 0);
        Reference ref = new Reference();
        ref.out = new double[batch * seqQ * valueDim];
        ref.weights = new double[batch * seqQ * seqKV];
        double[] logits = new double[seqKV];
        for (int b = 0; b < batch; b++) {
            for (int i = 0; i < seqQ; i++) {
                double max = Double.NEGATIVE_INFINITY;
                for (int j = 0; j < seqKV; j++) {
                    if (causal && j > i + causalOffset) {
                        logits[j] = Double.NEGATIVE_INFINITY;
                        continue;
                    }
                    double dot = 0.0;
                    for (int d = 0; d < qkDim; d++) {
                        dot += q[(b * seqQ + i) * qkDim + d] * k[(b * seqKV + j) * qkDim + d];
                    }
                    double logit = scale * dot;
                    if (bb != null) {
                        logit += sourceTarget ? bb[(b * seqKV + j) * seqQ + i] : bb[(b * seqQ + i) * seqKV + j];
                    }
                    logits[j] = logit;
                    max = Math.max(max, logit);
                }
                double sum = 0.0;
                for (int j = 0; j < seqKV; j++) {
                    sum += logits[j] == Double.NEGATIVE_INFINITY ? 0.0 : Math.exp(logits[j] - max);
                }
                int row = b * seqQ + i;
                for (int j = 0; j < seqKV; j++) {
                    double w = logits[j] == Double.NEGATIVE_INFINITY || sum == 0.0 ? 0.0 : Math.exp(logits[j] - max) / sum;
                    ref.weights[row * seqKV + j] = w;
                    for (int d = 0; d < valueDim; d++) {
                        ref.out[row * valueDim + d] += w * v[(b * seqKV + j) * valueDim + d];
                    }
                }
            }
        }
        return ref;
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Assertions
    // ─────────────────────────────────────────────────────────────────────────────

    /** Row-major (c order) values of any layout, in double. */
    private static double[] flat(INDArray arr) {
        return arr.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static void assertNotContiguous(INDArray arr, String name) {
        INDArray copy = arr.dup('c');
        assertFalse(Arrays.equals(arr.stride(), copy.stride()) && arr.offset() == 0,
                name + " must be a non-contiguous view for this test");
    }

    private static void assertClose(INDArray expected, INDArray actual, double tol, String what) {
        assertClose(flat(expected), actual, tol, what);
    }

    private static void assertClose(double[] expected, INDArray actual, double tol, String what) {
        double[] got = flat(actual);
        assertEquals(expected.length, got.length, what + ": length");
        for (int i = 0; i < got.length; i++) {
            assertFalse(Double.isNaN(got[i]), what + ": NaN at " + i);
            assertEquals(expected[i], got[i], tol * Math.max(1.0, Math.abs(expected[i])), what + ": element " + i);
        }
    }
}
