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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.WindowedAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@code windowed_attention} against an independent double-precision Java oracle of the
 * documented semantics (ops/declarable/generic/nn/attention/windowed_attention.cpp,
 * attention_mask_semantics.h): for query position {@code q} (optionally shifted by
 * {@code shiftSize}), the attended window is {@code [max(0, shiftedQ - windowSize/2),
 * min(seqLen, shiftedQ + windowSize/2 + 1))} -- which can hold {@code windowSize + 1} positions
 * when {@code windowSize} is even. Scores are {@code scale * dot(query, key)} plus an optional
 * relative-position bias indexed by {@code (head, q % windowSize, k % windowSize)}, with any
 * key position whose dense {@code [batch, seq, seq]} mask entry is "masked" (value below -1e30,
 * matching {@code isAttentionMaskMasked()}) replaced by the finite masked sentinel before the
 * softmax, never a raw {@code -inf}.
 *
 * <p>This guards the regressions found auditing {@code helpers/cpu/windowed_attention.cpp} and
 * its CUDA counterpart: a fixed-size scratch buffer that overran by one element for even window
 * sizes; key/value/bias/mask/weights addressed through query's strides (or as dense arrays)
 * instead of their own; a HALF-overflowing masked-score literal and a mask threshold comparison
 * that silently never matched on HALF; T-precision accumulation; and attentionWeights entries
 * outside the window left as stale/uninitialized memory instead of zero. The CUDA kernel also
 * broadcast its softmax max/sum from thread 0 through a plain register, which never reached any
 * other thread -- fixed here by a real block-wide reduction.</p>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class WindowedAttentionCorrectnessTest extends BaseNd4jTestWithBackends {

    private static final long BATCH = 2;
    private static final long SEQ = 6;
    private static final long HEADS = 2;
    private static final long DIM = 3;

    /** One rounding of the result to the type, with headroom for accumulated windowed sums. */
    private static double tolerance(DataType type) {
        switch (type) {
            case DOUBLE:
                return 1e-9;
            case FLOAT:
                return 1e-5;
            case HALF:
                return 0.05;
            default:
                return 0.05;
        }
    }

    /** Small-magnitude values of {@code type}, generated in DOUBLE and rounded down. */
    private static INDArray randomArray(DataType type, long seed, long... shape) {
        Nd4j.getRandom().setSeed(seed);
        INDArray values = Nd4j.randn(DataType.DOUBLE, shape).muli(0.1);
        return type == DataType.DOUBLE ? values : values.castTo(type);
    }

    /** [batch, seq, seq] additive-threshold mask: -inf at a deterministic scattered subset, 0 elsewhere. */
    private static INDArray maskArray(long batch, long seq) {
        INDArray mask = Nd4j.zeros(DataType.DOUBLE, batch, seq, seq);
        for (long b = 0; b < batch; b++) {
            for (long q = 0; q < seq; q++) {
                for (long k = 0; k < seq; k++) {
                    if (((b + 1) * 7 + q * 3 + k * 5) % 4 == 0) {
                        mask.putScalar(new long[]{b, q, k}, Double.NEGATIVE_INFINITY);
                    }
                }
            }
        }
        return mask;
    }

    private static boolean isMasked(double maskValue) {
        return maskValue < -1e30;
    }

    /**
     * Reference output/weights for the documented windowed_attention semantics, computed in
     * DOUBLE from whatever values are actually stored in {@code query/key/value/bias/mask}
     * (already rounded to the dtype under test), so the only remaining source of difference
     * against the native result is accumulation precision.
     */
    private static INDArray[] oracle(INDArray query, INDArray key, INDArray value, INDArray bias, INDArray mask,
                                      int windowSize, int numHeads, int shiftSize, double scale) {
        long batch = query.size(0);
        long seq = query.size(1);
        long dim = query.size(3);
        int halfWindow = windowSize / 2;

        INDArray output = Nd4j.zeros(DataType.DOUBLE, batch, seq, numHeads, dim);
        INDArray weights = Nd4j.zeros(DataType.DOUBLE, batch, numHeads, seq, seq);

        for (long b = 0; b < batch; b++) {
            for (int h = 0; h < numHeads; h++) {
                for (long q = 0; q < seq; q++) {
                    long shiftedQ = shiftSize > 0 ? (q + shiftSize) % seq : q;
                    long windowStart = Math.max(0, shiftedQ - halfWindow);
                    long windowEnd = Math.min(seq, shiftedQ + halfWindow + 1);
                    int windowLen = (int) (windowEnd - windowStart);

                    double[] scores = new double[windowLen];
                    double maxScore = Double.NEGATIVE_INFINITY;
                    for (int w = 0; w < windowLen; w++) {
                        long k = windowStart + w;
                        double score = 0.0;
                        for (long d = 0; d < dim; d++) {
                            score += query.getDouble(b, q, h, d) * key.getDouble(b, k, h, d);
                        }
                        score *= scale;
                        if (bias != null) {
                            score += bias.getDouble(h, q % windowSize, k % windowSize);
                        }
                        if (mask != null) {
                            double maskVal = mask.getDouble(b, q, k);
                            if (isMasked(maskVal)) {
                                score = -1e30;
                            }
                        }
                        scores[w] = score;
                        maxScore = Math.max(maxScore, score);
                    }

                    double sumExp = 0.0;
                    double[] softmax = new double[windowLen];
                    for (int w = 0; w < windowLen; w++) {
                        softmax[w] = Math.exp(scores[w] - maxScore);
                        sumExp += softmax[w];
                    }
                    for (int w = 0; w < windowLen; w++) {
                        softmax[w] /= sumExp;
                        weights.putScalar(new long[]{b, h, q, windowStart + w}, softmax[w]);
                    }

                    for (long d = 0; d < dim; d++) {
                        double sum = 0.0;
                        for (int w = 0; w < windowLen; w++) {
                            sum += softmax[w] * value.getDouble(b, windowStart + w, h, d);
                        }
                        output.putScalar(new long[]{b, q, h, d}, sum);
                    }
                }
            }
        }
        return new INDArray[]{output, weights};
    }

    private static void assertClose(String label, INDArray expected, INDArray actual, double tol,
                                      List<String> failures) {
        if (!Arrays.equals(expected.shape(), actual.shape())) {
            failures.add(label + ": shape mismatch expected=" + Arrays.toString(expected.shape())
                    + " actual=" + Arrays.toString(actual.shape()));
            return;
        }
        double[] expectedValues = expected.dup('c').data().asDouble();
        double[] actualValues = actual.dup('c').data().asDouble();
        for (int i = 0; i < expectedValues.length; i++) {
            double e = expectedValues[i];
            double a = actualValues[i];
            if (Double.isNaN(a) || Double.isInfinite(a)) {
                failures.add(label + " at " + i + ": non-finite actual value " + a + " (expected " + e + ")");
                continue;
            }
            double diff = Math.abs(e - a);
            double allowed = tol * Math.max(1.0, Math.abs(e));
            if (diff > allowed) {
                failures.add(label + " at " + i + ": expected " + e + " actual " + a + " diff " + diff + " > " + allowed);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void forwardAndWeightsMatchOracle(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        int[] windowSizes = {3, 4};
        int[] shiftSizes = {0, 1};
        boolean[] bools = {false, true};
        DataType[] dtypes = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF};

        long seed = 100000;
        for (int windowSize : windowSizes) {
            for (int shiftSize : shiftSizes) {
                for (boolean useMask : bools) {
                    for (boolean useBias : bools) {
                        for (DataType dtype : dtypes) {
                            seed += 7;
                            String label = "windowSize=" + windowSize + " shift=" + shiftSize + " mask=" + useMask
                                    + " bias=" + useBias + " dtype=" + dtype;

                            INDArray query = randomArray(dtype, seed, BATCH, SEQ, HEADS, DIM);
                            INDArray key = randomArray(dtype, seed + 1, BATCH, SEQ, HEADS, DIM);
                            INDArray value = randomArray(dtype, seed + 2, BATCH, SEQ, HEADS, DIM);

                            INDArray realBias = useBias
                                    ? randomArray(dtype, seed + 3, HEADS, windowSize, windowSize) : null;
                            INDArray realMask = useMask ? maskArray(BATCH, SEQ).castTo(dtype) : null;

                            // windowed_attention reads input index 3 as bias and index 4 as mask purely by
                            // position (block.width()), so a mask without a bias must still be preceded by
                            // a placeholder (empty) bias input to keep the mask at index 4 -- otherwise the
                            // op would misread the mask tensor as the bias.
                            INDArray biasArg = useBias ? realBias : (useMask ? Nd4j.empty(dtype) : null);

                            double scale = 1.0 / Math.sqrt(DIM);
                            WindowedAttention op = new WindowedAttention(query, key, value, biasArg, realMask,
                                    windowSize, (int) HEADS, shiftSize, scale, true);
                            INDArray[] result = Nd4j.exec(op);
                            INDArray actualOutput = result[0];
                            INDArray actualWeights = result[1];

                            INDArray[] expected = oracle(query, key, value, realBias, realMask, windowSize,
                                    (int) HEADS, shiftSize, scale);

                            double tol = tolerance(dtype);
                            assertClose(label + " output", expected[0], actualOutput, tol, failures);
                            assertClose(label + " weights", expected[1], actualWeights, tol, failures);

                            // Zero outside the window, exactly -- attentionWeights is FULLY_WRITING but the
                            // kernel only ever touches in-window entries; everything else must be the
                            // pre-zeroed value, not stale/uninitialized memory.
                            int halfWindow = windowSize / 2;
                            for (long b = 0; b < BATCH; b++) {
                                for (int h = 0; h < HEADS; h++) {
                                    for (long q = 0; q < SEQ; q++) {
                                        long shiftedQ = shiftSize > 0 ? (q + shiftSize) % SEQ : q;
                                        long windowStart = Math.max(0, shiftedQ - halfWindow);
                                        long windowEnd = Math.min(SEQ, shiftedQ + halfWindow + 1);
                                        for (long k = 0; k < SEQ; k++) {
                                            if (k < windowStart || k >= windowEnd) {
                                                double w = actualWeights.getDouble(b, h, q, k);
                                                if (w != 0.0) {
                                                    failures.add(label + " weights[" + b + "," + h + "," + q + ","
                                                            + k + "] outside window is " + w + ", expected exactly 0");
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    /** query/key/value through permuted and offset-sliced views -- never ews(), and never another
     *  operand's strides -- so each must be read through its own shape/strides. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void nonContiguousViewsMatchOracle(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        DataType[] dtypes = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF};
        int windowSize = 3;
        int shiftSize = 1;
        double scale = 1.0 / Math.sqrt(DIM);

        for (DataType dtype : dtypes) {
            // query: permuted from [BATCH, HEADS, SEQ, DIM] -> logical [BATCH, SEQ, HEADS, DIM]; its
            // seq/head strides are swapped relative to a dense array of this logical shape.
            INDArray query = randomArray(dtype, 500001, BATCH, HEADS, SEQ, DIM).permute(0, 2, 1, 3);

            // key: permuted the same way, but from an independently seeded base -- so query and key
            // are NOT each other's dense layout, and reusing query's strides for key would read the
            // wrong elements entirely.
            INDArray key = randomArray(dtype, 500002, BATCH, HEADS, SEQ, DIM).permute(0, 2, 1, 3);

            // value: a nonzero-base-offset slice of a parent padded along the seq axis, so its batch
            // stride is larger than a fresh dense [BATCH, SEQ, HEADS, DIM] array would have.
            INDArray valueParent = randomArray(dtype, 500003, BATCH, SEQ + 2, HEADS, DIM);
            INDArray value = valueParent.get(NDArrayIndex.all(), NDArrayIndex.interval(1, 1 + SEQ),
                    NDArrayIndex.all(), NDArrayIndex.all());

            WindowedAttention op = new WindowedAttention(query, key, value, null, null, windowSize,
                    (int) HEADS, shiftSize, scale, true);
            INDArray[] result = Nd4j.exec(op);

            INDArray[] expected = oracle(query, key, value, null, null, windowSize, (int) HEADS, shiftSize, scale);

            String label = "non-contiguous views dtype=" + dtype;
            assertClose(label + " output", expected[0], result[0], tolerance(dtype), failures);
            assertClose(label + " weights", expected[1], result[1], tolerance(dtype), failures);
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    /**
     * A query row masked out at every in-window key position must still produce a finite, uniform
     * softmax (average of the in-window values) on every dtype -- never {@code (-inf) - (-inf) ==
     * NaN} -- and FLOAT and HALF must agree.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void fullyMaskedRowIsUniformAndFinite(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        int windowSize = 3;
        int shiftSize = 0;
        double scale = 1.0 / Math.sqrt(DIM);
        long maskedQuery = 2;

        DataType[] dtypes = {DataType.FLOAT, DataType.HALF};
        INDArray[] outputsByDtype = new INDArray[dtypes.length];

        int halfWindow = windowSize / 2;
        long windowStart = Math.max(0, maskedQuery - halfWindow);
        long windowEnd = Math.min(SEQ, maskedQuery + halfWindow + 1);
        int windowLen = (int) (windowEnd - windowStart);
        double expectedWeight = 1.0 / windowLen;

        for (int i = 0; i < dtypes.length; i++) {
            DataType dtype = dtypes[i];
            INDArray query = randomArray(dtype, 600001, BATCH, SEQ, HEADS, DIM);
            INDArray key = randomArray(dtype, 600002, BATCH, SEQ, HEADS, DIM);
            INDArray value = randomArray(dtype, 600003, BATCH, SEQ, HEADS, DIM);

            INDArray mask = Nd4j.zeros(DataType.DOUBLE, BATCH, SEQ, SEQ);
            for (long b = 0; b < BATCH; b++) {
                for (long k = 0; k < SEQ; k++) {
                    mask.putScalar(new long[]{b, maskedQuery, k}, Double.NEGATIVE_INFINITY);
                }
            }
            INDArray maskTyped = mask.castTo(dtype);

            // bias omitted (null) but mask present: a placeholder empty bias keeps the mask at the
            // correct positional input index (see the positional-argument note above).
            WindowedAttention op = new WindowedAttention(query, key, value, Nd4j.empty(dtype), maskTyped,
                    windowSize, (int) HEADS, shiftSize, scale, true);
            INDArray[] result = Nd4j.exec(op);
            INDArray output = result[0];
            INDArray weights = result[1];
            outputsByDtype[i] = output;

            String label = "fully masked row dtype=" + dtype;
            for (double v : output.dup('c').data().asDouble()) {
                if (Double.isNaN(v) || Double.isInfinite(v)) {
                    failures.add(label + ": non-finite value in output: " + v);
                }
            }

            for (long b = 0; b < BATCH; b++) {
                for (int h = 0; h < HEADS; h++) {
                    for (long k = windowStart; k < windowEnd; k++) {
                        double w = weights.getDouble(b, h, maskedQuery, k);
                        if (Math.abs(w - expectedWeight) > tolerance(dtype)) {
                            failures.add(label + ": weight[" + b + "," + h + "," + maskedQuery + "," + k + "]=" + w
                                    + " expected uniform " + expectedWeight);
                        }
                    }
                    for (long d = 0; d < DIM; d++) {
                        double avg = 0.0;
                        for (long k = windowStart; k < windowEnd; k++) {
                            avg += value.getDouble(b, k, h, d);
                        }
                        avg /= windowLen;
                        double actual = output.getDouble(b, maskedQuery, h, d);
                        double tol = tolerance(dtype) * Math.max(1.0, Math.abs(avg));
                        if (Math.abs(avg - actual) > tol) {
                            failures.add(label + ": output[" + b + "," + maskedQuery + "," + h + "," + d + "]="
                                    + actual + " expected average " + avg);
                        }
                    }
                }
            }
        }

        // FLOAT and HALF must agree on the masked row.
        for (long b = 0; b < BATCH; b++) {
            for (int h = 0; h < HEADS; h++) {
                for (long d = 0; d < DIM; d++) {
                    double floatVal = outputsByDtype[0].getDouble(b, maskedQuery, h, d);
                    double halfVal = outputsByDtype[1].getDouble(b, maskedQuery, h, d);
                    if (Math.abs(floatVal - halfVal) > tolerance(DataType.HALF) * Math.max(1.0, Math.abs(floatVal))) {
                        failures.add("FLOAT vs HALF mismatch on fully-masked row at [" + b + "," + maskedQuery + ","
                                + h + "," + d + "]: FLOAT=" + floatVal + " HALF=" + halfVal);
                    }
                }
            }
        }

        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    /**
     * The helpers split the (batch, head) work with numHeads, take the window geometry from windowSize, and read the
     * bias as a dense [numHeads, windowSize, windowSize] array and the mask as a dense [batch, seq, seq] array: an
     * argument or operand that disagrees is rejected instead of leaving heads of the output unwritten, dividing by a
     * zero window or reading past the operands. (headers/nn.h still documents the stale rank-4 bias shape.)
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void argumentsAndOperandsOfWrongExtentsAreRejected(Nd4jBackend backend) {
        int windowSize = 3;
        double scale = 1.0 / Math.sqrt(DIM);
        INDArray query = randomArray(DataType.FLOAT, 650001, BATCH, SEQ, HEADS, DIM);
        INDArray key = randomArray(DataType.FLOAT, 650002, BATCH, SEQ, HEADS, DIM);
        INDArray value = randomArray(DataType.FLOAT, 650003, BATCH, SEQ, HEADS, DIM);
        INDArray bias = randomArray(DataType.FLOAT, 650004, HEADS, windowSize, windowSize);
        INDArray mask = maskArray(BATCH, SEQ).castTo(DataType.FLOAT);

        // the well-formed call runs
        Nd4j.exec(new WindowedAttention(query, key, value, bias, mask, windowSize, (int) HEADS, 0, scale, true));

        // a head count that is not the query's head extent (more heads than the query has, and fewer)
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new WindowedAttention(query, key, value, null, null,
                windowSize, (int) HEADS * 2, 0, scale, true)));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new WindowedAttention(query, key, value, null, null,
                windowSize, (int) HEADS - 1, 0, scale, true)));
        // a window that is not positive
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new WindowedAttention(query, key, value, null, null, 0,
                (int) HEADS, 0, scale, true)));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new WindowedAttention(query, key, value, null, null, -2,
                (int) HEADS, 0, scale, true)));
        // relative-position biases that are not [numHeads, windowSize, windowSize]: wider window, more heads, rank 4
        INDArray wideBias = randomArray(DataType.FLOAT, 650005, HEADS, windowSize + 1, windowSize + 1);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new WindowedAttention(query, key, value, wideBias, null,
                windowSize, (int) HEADS, 0, scale, true)));
        INDArray manyHeadBias = randomArray(DataType.FLOAT, 650006, HEADS + 1, windowSize, windowSize);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new WindowedAttention(query, key, value, manyHeadBias,
                null, windowSize, (int) HEADS, 0, scale, true)));
        INDArray rank4Bias = randomArray(DataType.FLOAT, 650007, BATCH, HEADS, windowSize, windowSize);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new WindowedAttention(query, key, value, rank4Bias, null,
                windowSize, (int) HEADS, 0, scale, true)));
        // masks that are not [batch, seq, seq]: a shorter sequence, another batch, and another rank
        INDArray emptyBias = Nd4j.empty(DataType.FLOAT);
        INDArray shortMask = maskArray(BATCH, SEQ - 1).castTo(DataType.FLOAT);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new WindowedAttention(query, key, value, emptyBias,
                shortMask, windowSize, (int) HEADS, 0, scale, true)));
        INDArray otherBatchMask = maskArray(BATCH + 1, SEQ).castTo(DataType.FLOAT);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new WindowedAttention(query, key, value, emptyBias,
                otherBatchMask, windowSize, (int) HEADS, 0, scale, true)));
        INDArray rank4Mask = Nd4j.zeros(DataType.FLOAT, BATCH, 1, SEQ, SEQ);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new WindowedAttention(query, key, value, emptyBias,
                rank4Mask, windowSize, (int) HEADS, 0, scale, true)));
    }
}
