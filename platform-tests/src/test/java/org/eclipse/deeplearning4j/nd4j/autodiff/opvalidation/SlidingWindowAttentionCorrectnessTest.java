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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SlidingWindowAttention;
import org.nd4j.linalg.factory.Nd4j;

import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Regression coverage for the {@code sliding_window_attention} custom op.
 *
 * <p>{@code FlashAttentionHelper::Config::windowSize} must be parsed from the op's I_ARG(0)
 * and honored by every CPU/CUDA code path, not silently ignored -- ignoring it would make
 * {@code sliding_window_attention} compute plain causal (GQA) attention regardless of the
 * requested window. This test calls the real native op (not a hand-rolled SameDiff mask, which
 * other attention tests use) and compares it against an independent Java-only reference that
 * explicitly implements the
 * window: query row {@code qi} sits at key position {@code p = qi + max(seqKV - seqQ, 0)}
 * (the framework's right-aligned causal convention) and, for {@code windowSize W > 0}, attends
 * keys {@code j} with {@code p - W < j <= p} (W keys including itself).</p>
 */
class SlidingWindowAttentionCorrectnessTest {

    static Stream<Arguments> cases() {
        return Stream.of(
            // label, batch, seqQ, seqKV, windowSize, numHeads, numKvHeads, headDim, dtype
            Arguments.of("seqQ==seqKV, W<seq", 2, 6, 6, 3, 2, 2, 4, DataType.FLOAT),
            Arguments.of("seqQ<seqKV right-aligned, W<seq", 2, 3, 7, 3, 2, 2, 4, DataType.FLOAT),
            Arguments.of("W>=seq == plain causal", 2, 6, 6, 100, 2, 2, 4, DataType.FLOAT),
            Arguments.of("GQA numHeads=2*numKvHeads", 2, 6, 6, 3, 4, 2, 4, DataType.FLOAT),
            Arguments.of("seqQ<seqKV, GQA, W<seq", 2, 3, 7, 2, 4, 2, 4, DataType.FLOAT),
            Arguments.of("HALF dtype, W<seq", 2, 6, 6, 3, 2, 2, 4, DataType.FLOAT16),
            Arguments.of("HALF dtype, GQA, W<seq", 2, 4, 4, 2, 4, 2, 4, DataType.FLOAT16)
        );
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void slidingWindowMatchesJavaReference(String label, int batch, int seqQ, int seqKV, int windowSize,
                                            int numHeads, int numKvHeads, int headDim, DataType dtype) {
        Nd4j.getRandom().setSeed(20261016L + seqQ * 31L + seqKV * 17L + windowSize * 7L + numHeads);

        INDArray qD = Nd4j.rand(DataType.DOUBLE, batch, seqQ, numHeads, headDim).subi(0.5);
        INDArray kD = Nd4j.rand(DataType.DOUBLE, batch, seqKV, numKvHeads, headDim).subi(0.5);
        INDArray vD = Nd4j.rand(DataType.DOUBLE, batch, seqKV, numKvHeads, headDim).subi(0.5);

        // Round-trip through the target dtype first so the Java reference computes from exactly
        // the same (possibly precision-reduced) values the native op reads.
        INDArray q = qD.castTo(dtype);
        INDArray k = kD.castTo(dtype);
        INDArray v = vD.castTo(dtype);

        double scale = 1.0 / Math.sqrt(headDim);

        INDArray actual = Nd4j.exec(new SlidingWindowAttention(
                q, k, v, windowSize, numHeads, numKvHeads, scale))[0];

        INDArray expected = reference(q.castTo(DataType.DOUBLE), k.castTo(DataType.DOUBLE),
                v.castTo(DataType.DOUBLE), windowSize, numHeads, numKvHeads, scale);

        double tolerance = dtype == DataType.FLOAT16 ? 3e-2 : 1e-6;
        assertClose(expected, actual.castTo(DataType.DOUBLE), tolerance, label);
    }

    /**
     * Independent host reference. BSHD rank 4: query [batch, seqQ, numHeads, headDim], key/value
     * [batch, seqKV, numKvHeads, headDim]. Causal + sliding window via an explicit -inf mask
     * outside [p - W + 1, p], softmax, then a matmul with V - no shared code with
     * FlashAttentionHelper.
     */
    private static INDArray reference(INDArray q, INDArray k, INDArray v, int windowSize,
                                       int numHeads, int numKvHeads, double scale) {
        long batch = q.size(0), seqQ = q.size(1), headDim = q.size(3);
        long seqKV = k.size(1);
        long causalOffset = Math.max(seqKV - seqQ, 0);
        int headsPerKvHead = numHeads / numKvHeads;
        INDArray out = Nd4j.zeros(DataType.DOUBLE, batch, seqQ, numHeads, headDim);

        for (long b = 0; b < batch; b++) {
            for (int h = 0; h < numHeads; h++) {
                int kvHead = h / headsPerKvHead;
                for (long qi = 0; qi < seqQ; qi++) {
                    long p = qi + causalOffset;
                    long lo = windowSize > 0 ? Math.max(0, p - windowSize + 1) : 0;
                    long hi = p;
                    int n = (int) (hi - lo + 1);
                    if (n <= 0) {
                        // A fully excluded row must give zero output, never NaN.
                        continue;
                    }
                    double[] scores = new double[n];
                    double max = Double.NEGATIVE_INFINITY;
                    for (long j = lo; j <= hi; j++) {
                        double s = 0;
                        for (long d = 0; d < headDim; d++) {
                            s += q.getDouble(b, qi, h, d) * k.getDouble(b, j, kvHead, d);
                        }
                        s *= scale;
                        scores[(int) (j - lo)] = s;
                        max = Math.max(max, s);
                    }
                    double sum = 0;
                    for (int idx = 0; idx < n; idx++) {
                        scores[idx] = Math.exp(scores[idx] - max);
                        sum += scores[idx];
                    }
                    for (long d = 0; d < headDim; d++) {
                        double acc = 0;
                        for (int idx = 0; idx < n; idx++) {
                            acc += (scores[idx] / sum) * v.getDouble(b, lo + idx, kvHead, d);
                        }
                        out.putScalar(new long[]{b, qi, h, d}, acc);
                    }
                }
            }
        }
        return out;
    }

    private static void assertClose(INDArray expected, INDArray actual, double tolerance, String label) {
        assertEquals(expected.length(), actual.length(), label + ": length mismatch");
        double[] e = expected.dup('c').data().asDouble();
        double[] a = actual.dup('c').data().asDouble();
        for (int i = 0; i < e.length; i++) {
            assertEquals(e[i], a[i], tolerance * Math.max(1.0, Math.abs(e[i])),
                    label + ": element " + i);
        }
    }
}
