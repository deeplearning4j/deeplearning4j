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
import org.nd4j.linalg.api.ops.impl.transforms.custom.SharedKvAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@code shared_kv_attention} against an independent double-precision Java oracle of the
 * documented semantics (ops/declarable/generic/nn/shared_kv_attention.cpp,
 * attention_mask_semantics.h): grouped-query attention where query head {@code h} reads from KV
 * head {@code h / (numHeads / numKvHeads)}, {@code score = scale * dot(query, key)}, causal
 * masking (future positions) and the sliding window each replace a masked score with the finite
 * {@code attentionMaskedScore<T>()} sentinel (never {@code -inf}), and the optional external
 * {@code [batch, 1, qSeqLen, kvSeqLen]} mask is added directly to the score UNLESS
 * {@code isAttentionMaskMasked()} calls it masked (below -1e30, or at/below the sentinel), in
 * which case it also replaces rather than adds.
 *
 * <p>This guards the regression found auditing {@code helpers/cpu/shared_kv_attention.cpp:64}
 * (a HALF-overflowing {@code -3.4028235e+38f} masked-score literal, which turns a fully-masked
 * row's softmax into NaN) plus the matching precision fix (T-precision accumulation) and a
 * latent companion bug in the external additive mask: a mask built in FLOAT/DOUBLE with a very
 * large negative bias (or literal {@code -inf}) and then cast down to HALF/BFLOAT16 for a
 * lower-precision run would silently become {@code -inf} once added to the score, which could
 * reproduce the same NaN failure through the "additive" mask path even after the causal/window
 * sentinel fix.</p>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class SharedKvAttentionCorrectnessTest extends BaseNd4jTestWithBackends {

    private static final long BATCH = 2;
    private static final long NUM_HEADS = 4;
    private static final long NUM_KV_HEADS = 2;
    private static final long Q_SEQ = 5;
    private static final long KV_SEQ = 6;
    private static final long DIM = 3;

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

    private static INDArray randomArray(DataType type, long seed, long... shape) {
        Nd4j.getRandom().setSeed(seed);
        INDArray values = Nd4j.randn(DataType.DOUBLE, shape).muli(0.1);
        return type == DataType.DOUBLE ? values : values.castTo(type);
    }

    /** [batch, 1, qSeqLen, kvSeqLen] small-magnitude additive mask -- stays well clear of the
     *  "masked" threshold, so every entry takes the plain additive path. */
    private static INDArray smallAdditiveMask(long batch, long qSeq, long kvSeq) {
        INDArray mask = Nd4j.zeros(DataType.DOUBLE, batch, 1, qSeq, kvSeq);
        for (long b = 0; b < batch; b++) {
            for (long q = 0; q < qSeq; q++) {
                for (long k = 0; k < kvSeq; k++) {
                    mask.putScalar(new long[]{b, 0, q, k}, 0.2 * Math.sin(b + 1.0 + 3.0 * q + 5.0 * k));
                }
            }
        }
        return mask;
    }

    private static boolean isMasked(double maskValue) {
        return maskValue < -1e30;
    }

    /**
     * Rounds {@code value} through a single {@code float} round-trip when {@code f32} is set.
     *
     * <p>{@code AccType<T>} in shared_kv_attention.{cpp,cu} accumulates in {@code float} for
     * every dtype except DOUBLE (which accumulates in {@code double}) -- see the "Accumulator
     * type" comment at the top of each file. Computing one arithmetic step in {@code double} and
     * then rounding the result to {@code float} is exactly equivalent to performing that same
     * step directly in {@code float}, PROVIDED the operands were themselves already float-exact
     * (i.e. already the result of a previous {@code acc()} call, or an input value already
     * stored as the dtype under test). Calling this after every step the native kernel performs
     * in {@code AccT} reproduces its precision step-for-step, including catastrophic cancellation
     * when a huge term (e.g. an external mask value of -1e9) swamps a tiny one (e.g. a ~0.02
     * dot-product score): float32 has ~7 decimal digits of precision, so adding 0.02 to -1e9 in
     * float32 rounds away the 0.02 entirely (the ULP near 1e9 in float32 is ~64), while the same
     * addition in double preserves it exactly. A double-only oracle would then expect the
     * fully-biased row to stay non-uniform (preserving the real score differences), while the
     * actual FLOAT32 kernel produces an (almost) exactly uniform result instead -- not a kernel
     * bug, just float32 arithmetic on grossly mismatched magnitudes. Skipping this rounding was
     * the root cause of a spurious failure in {@code fullyMaskedRowIsUniformAndFinite}'s FLOAT
     * "ordinary additive bias" row: the oracle expected the real-score pattern to survive a +(-1e9)
     * shift that float32 actually erases.
     */
    private static double acc(double value, boolean f32) {
        return f32 ? (double) (float) value : value;
    }

    /**
     * Reference output for the documented shared_kv_attention semantics, computed in the same
     * precision the native op actually accumulates in for {@code dtype} (see {@link #acc}).
     */
    private static INDArray oracle(INDArray query, INDArray sharedKey, INDArray sharedValue, INDArray mask,
                                    int numHeads, int numKvHeads, boolean causal, int slidingWindowSize,
                                    double scale, DataType dtype) {
        boolean f32 = dtype != DataType.DOUBLE;
        long batch = query.size(0);
        long qSeq = query.size(2);
        long kvSeq = sharedKey.size(2);
        long dim = query.size(3);
        int headsPerGroup = numHeads / numKvHeads;

        INDArray output = Nd4j.zeros(DataType.DOUBLE, batch, numHeads, qSeq, dim);

        for (long b = 0; b < batch; b++) {
            for (int h = 0; h < numHeads; h++) {
                int kvHead = h / headsPerGroup;
                for (long q = 0; q < qSeq; q++) {
                    double[] scores = new double[(int) kvSeq];
                    double maxScore = Double.NEGATIVE_INFINITY;
                    for (long k = 0; k < kvSeq; k++) {
                        double dot = 0.0;
                        for (long d = 0; d < dim; d++) {
                            dot = acc(dot + query.getDouble(b, h, q, d) * sharedKey.getDouble(b, kvHead, k, d), f32);
                        }
                        dot = acc(dot * scale, f32);

                        if (causal && k > q) {
                            dot = -1e30;
                        }
                        if (slidingWindowSize > 0 && (q - k) > slidingWindowSize) {
                            dot = -1e30;
                        }
                        if (mask != null) {
                            double maskVal = mask.getDouble(b, 0, q, k);
                            if (isMasked(maskVal)) {
                                dot = -1e30;
                            } else {
                                dot = acc(dot + maskVal, f32);
                            }
                        }

                        scores[(int) k] = dot;
                        maxScore = Math.max(maxScore, dot);
                    }

                    double sumExp = 0.0;
                    for (int k = 0; k < kvSeq; k++) {
                        scores[k] = acc(Math.exp(acc(scores[k] - maxScore, f32)), f32);
                        sumExp = acc(sumExp + scores[k], f32);
                    }
                    double invSum = acc(1.0 / sumExp, f32);
                    for (int k = 0; k < kvSeq; k++) {
                        scores[k] = acc(scores[k] * invSum, f32);
                    }

                    for (long d = 0; d < dim; d++) {
                        double sum = 0.0;
                        for (int k = 0; k < kvSeq; k++) {
                            sum = acc(sum + scores[k] * sharedValue.getDouble(b, kvHead, k, d), f32);
                        }
                        output.putScalar(new long[]{b, h, q, d}, sum);
                    }
                }
            }
        }
        return output;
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
    public void forwardMatchesOracle(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        boolean[] causals = {false, true};
        int[] slidingWindowSizes = {0, 2};
        boolean[] bools = {false, true};
        DataType[] dtypes = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF};

        long seed = 200000;
        for (boolean causal : causals) {
            for (int slidingWindowSize : slidingWindowSizes) {
                for (boolean useMask : bools) {
                    for (DataType dtype : dtypes) {
                        seed += 7;
                        String label = "causal=" + causal + " slidingWindow=" + slidingWindowSize + " mask="
                                + useMask + " dtype=" + dtype;

                        INDArray query = randomArray(dtype, seed, BATCH, NUM_HEADS, Q_SEQ, DIM);
                        INDArray sharedKey = randomArray(dtype, seed + 1, BATCH, NUM_KV_HEADS, KV_SEQ, DIM);
                        INDArray sharedValue = randomArray(dtype, seed + 2, BATCH, NUM_KV_HEADS, KV_SEQ, DIM);
                        INDArray mask = useMask ? smallAdditiveMask(BATCH, Q_SEQ, KV_SEQ).castTo(dtype) : null;

                        double scale = 1.0 / Math.sqrt(DIM);
                        SharedKvAttention op = new SharedKvAttention(query, sharedKey, sharedValue, mask,
                                (int) NUM_HEADS, (int) NUM_KV_HEADS, causal ? 1 : 0, slidingWindowSize, scale);
                        INDArray actual = Nd4j.exec(op)[0];

                        INDArray expected = oracle(query, sharedKey, sharedValue, mask, (int) NUM_HEADS,
                                (int) NUM_KV_HEADS, causal, slidingWindowSize, scale, dtype);

                        assertClose(label, expected, actual, tolerance(dtype), failures);
                    }
                }
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    /** query/sharedKey/sharedValue through permuted and offset-sliced views, each read through its
     *  own shape/strides rather than query's or a dense-array assumption. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void nonContiguousViewsMatchOracle(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        DataType[] dtypes = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF};
        double scale = 1.0 / Math.sqrt(DIM);

        for (DataType dtype : dtypes) {
            // query: permuted from [BATCH, Q_SEQ, NUM_HEADS, DIM] -> logical [BATCH, NUM_HEADS, Q_SEQ, DIM].
            INDArray query = randomArray(dtype, 700001, BATCH, Q_SEQ, NUM_HEADS, DIM).permute(0, 2, 1, 3);

            // sharedKey: a nonzero-base-offset slice of a parent padded along the kvSeqLen axis, so
            // its batch/head strides are both larger than a fresh dense array of this shape would have.
            INDArray keyParent = randomArray(dtype, 700002, BATCH, NUM_KV_HEADS, KV_SEQ + 2, DIM);
            INDArray sharedKey = keyParent.get(NDArrayIndex.all(), NDArrayIndex.all(),
                    NDArrayIndex.interval(1, 1 + KV_SEQ), NDArrayIndex.all());

            // sharedValue: permuted from [BATCH, KV_SEQ, NUM_KV_HEADS, DIM] -> logical
            // [BATCH, NUM_KV_HEADS, KV_SEQ, DIM], from an independently seeded base.
            INDArray sharedValue = randomArray(dtype, 700003, BATCH, KV_SEQ, NUM_KV_HEADS, DIM).permute(0, 2, 1, 3);

            SharedKvAttention op = new SharedKvAttention(query, sharedKey, sharedValue, null, (int) NUM_HEADS,
                    (int) NUM_KV_HEADS, 1, 0, scale);
            INDArray actual = Nd4j.exec(op)[0];

            INDArray expected = oracle(query, sharedKey, sharedValue, null, (int) NUM_HEADS, (int) NUM_KV_HEADS,
                    true, 0, scale, dtype);

            assertClose("non-contiguous views dtype=" + dtype, expected, actual, tolerance(dtype), failures);
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    /**
     * A query row masked out at every kv position (via the external additive mask, since causal
     * and sliding-window masking always leave at least the diagonal position open) must still
     * produce a finite, uniform softmax on every dtype, and FLOAT/HALF must agree. Also exercises a
     * second row carrying the common "-1e9" very-negative-but-finite bias convention through
     * {@link #oracle}, which reads it back from the SAME dtype-cast mask tensor the native op
     * consumes: on FLOAT/DOUBLE -1e9 survives the cast and stays on the plain additive path, while
     * on HALF it overflows to -inf during the cast and is correctly treated as masked by both the
     * oracle and the native kernel -- the two must still agree with each other either way.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void fullyMaskedRowIsUniformAndFinite(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        double scale = 1.0 / Math.sqrt(DIM);
        long maskedQuery = 1;

        DataType[] dtypes = {DataType.FLOAT, DataType.HALF};
        INDArray[] outputsByDtype = new INDArray[dtypes.length];

        for (int i = 0; i < dtypes.length; i++) {
            DataType dtype = dtypes[i];
            INDArray query = randomArray(dtype, 800001, BATCH, NUM_HEADS, Q_SEQ, DIM);
            INDArray sharedKey = randomArray(dtype, 800002, BATCH, NUM_KV_HEADS, KV_SEQ, DIM);
            INDArray sharedValue = randomArray(dtype, 800003, BATCH, NUM_KV_HEADS, KV_SEQ, DIM);

            INDArray mask = Nd4j.zeros(DataType.DOUBLE, BATCH, 1, Q_SEQ, KV_SEQ);
            for (long b = 0; b < BATCH; b++) {
                for (long k = 0; k < KV_SEQ; k++) {
                    mask.putScalar(new long[]{b, 0, maskedQuery, k}, Double.NEGATIVE_INFINITY);
                }
                // A different row gets an ordinary very-negative-but-finite bias: must stay additive,
                // not be treated as masked.
                for (long k = 0; k < KV_SEQ; k++) {
                    mask.putScalar(new long[]{b, 0, 0, k}, -1e9);
                }
            }
            INDArray maskTyped = mask.castTo(dtype);

            SharedKvAttention op = new SharedKvAttention(query, sharedKey, sharedValue, maskTyped,
                    (int) NUM_HEADS, (int) NUM_KV_HEADS, 0, 0, scale);
            INDArray actual = Nd4j.exec(op)[0];
            outputsByDtype[i] = actual;

            String label = "fully masked row dtype=" + dtype;
            for (double v : actual.dup('c').data().asDouble()) {
                if (Double.isNaN(v) || Double.isInfinite(v)) {
                    failures.add(label + ": non-finite value in output: " + v);
                }
            }

            double expectedWeight = 1.0 / KV_SEQ;
            for (long b = 0; b < BATCH; b++) {
                for (int h = 0; h < NUM_HEADS; h++) {
                    int kvHead = h / ((int) NUM_HEADS / (int) NUM_KV_HEADS);
                    for (long d = 0; d < DIM; d++) {
                        double avg = 0.0;
                        for (long k = 0; k < KV_SEQ; k++) {
                            avg += sharedValue.getDouble(b, kvHead, k, d);
                        }
                        avg *= expectedWeight;
                        double actualVal = actual.getDouble(b, h, maskedQuery, d);
                        double tol = tolerance(dtype) * Math.max(1.0, Math.abs(avg));
                        if (Math.abs(avg - actualVal) > tol) {
                            failures.add(label + ": output[" + b + "," + h + "," + maskedQuery + "," + d + "]="
                                    + actualVal + " expected uniform average " + avg);
                        }
                    }
                }
            }

            // Row "query 0" carries the -1e9 bias: the oracle reads it back from maskTyped exactly
            // as the native kernel does, so both see -1e9 (FLOAT, additive, non-uniform result) or
            // -inf (HALF, masked override, uniform result) consistently -- this just confirms the
            // native op and the oracle agree on whichever path that dtype actually takes.
            INDArray expected = oracle(query, sharedKey, sharedValue, maskTyped, (int) NUM_HEADS,
                    (int) NUM_KV_HEADS, false, 0, scale, dtype);
            for (long b = 0; b < BATCH; b++) {
                for (int h = 0; h < NUM_HEADS; h++) {
                    for (long d = 0; d < DIM; d++) {
                        double e = expected.getDouble(b, h, 0, d);
                        double a = actual.getDouble(b, h, 0, d);
                        double tol = tolerance(dtype) * Math.max(1.0, Math.abs(e));
                        if (Math.abs(e - a) > tol) {
                            failures.add(label + ": additive-bias row output[" + b + "," + h + ",0," + d + "]=" + a
                                    + " expected " + e);
                        }
                    }
                }
            }
        }

        for (long b = 0; b < BATCH; b++) {
            for (int h = 0; h < NUM_HEADS; h++) {
                for (long d = 0; d < DIM; d++) {
                    double floatVal = outputsByDtype[0].getDouble(b, h, maskedQuery, d);
                    double halfVal = outputsByDtype[1].getDouble(b, h, maskedQuery, d);
                    if (Math.abs(floatVal - halfVal) > tolerance(DataType.HALF) * Math.max(1.0, Math.abs(floatVal))) {
                        failures.add("FLOAT vs HALF mismatch on fully-masked row at [" + b + "," + h + ","
                                + maskedQuery + "," + d + "]: FLOAT=" + floatVal + " HALF=" + halfVal);
                    }
                }
            }
        }

        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    /**
     * The helpers walk query/output over numHeads heads and key/value over numKvHeads heads, and read the mask as a
     * dense head-broadcast [batch, 1, qSeq, kvSeq] bias: a head count, batch, rank or mask shape that disagrees with the
     * operand's actual extent is rejected instead of leaving heads of the output unwritten or reading past the operands.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void operandsOfExtentsTheArgumentsDoNotPromiseAreRejected(Nd4jBackend backend) {
        double scale = 1.0 / Math.sqrt(DIM);
        INDArray query = randomArray(DataType.FLOAT, 900001, BATCH, NUM_HEADS, Q_SEQ, DIM);
        INDArray sharedKey = randomArray(DataType.FLOAT, 900002, BATCH, NUM_KV_HEADS, KV_SEQ, DIM);
        INDArray sharedValue = randomArray(DataType.FLOAT, 900003, BATCH, NUM_KV_HEADS, KV_SEQ, DIM);
        INDArray mask = smallAdditiveMask(BATCH, Q_SEQ, KV_SEQ).castTo(DataType.FLOAT);

        // the well-formed call runs
        Nd4j.exec(new SharedKvAttention(query, sharedKey, sharedValue, mask, (int) NUM_HEADS, (int) NUM_KV_HEADS, 1, 0,
                scale));

        // a head count that is not the query's head extent (more heads than the query has, and fewer)
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new SharedKvAttention(query, sharedKey, sharedValue, null,
                (int) NUM_HEADS * 2, (int) NUM_KV_HEADS, 1, 0, scale)));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new SharedKvAttention(query, sharedKey, sharedValue, null,
                (int) NUM_KV_HEADS, (int) NUM_KV_HEADS, 1, 0, scale)));
        // a KV head count that is not the key/value head extent, and a non-positive one
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new SharedKvAttention(query, sharedKey, sharedValue, null,
                (int) NUM_HEADS, (int) NUM_HEADS, 1, 0, scale)));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new SharedKvAttention(query, sharedKey, sharedValue, null,
                (int) NUM_HEADS, 0, 1, 0, scale)));
        // shared key / value of another batch than the query
        INDArray otherBatchKey = randomArray(DataType.FLOAT, 900004, BATCH + 1, NUM_KV_HEADS, KV_SEQ, DIM);
        INDArray otherBatchValue = randomArray(DataType.FLOAT, 900005, BATCH + 1, NUM_KV_HEADS, KV_SEQ, DIM);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new SharedKvAttention(query, otherBatchKey, sharedValue,
                null, (int) NUM_HEADS, (int) NUM_KV_HEADS, 1, 0, scale)));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new SharedKvAttention(query, sharedKey, otherBatchValue,
                null, (int) NUM_HEADS, (int) NUM_KV_HEADS, 1, 0, scale)));
        // a rank-3 query: the rank is checked before any extent is read
        INDArray rank3Query = randomArray(DataType.FLOAT, 900006, BATCH, Q_SEQ, DIM);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new SharedKvAttention(rank3Query, sharedKey, sharedValue,
                null, (int) NUM_HEADS, (int) NUM_KV_HEADS, 1, 0, scale)));
        // masks that are not [batch, 1, qSeq, kvSeq]: a shorter key axis, a per-head mask, and another rank
        INDArray shortMask = smallAdditiveMask(BATCH, Q_SEQ, KV_SEQ - 1).castTo(DataType.FLOAT);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new SharedKvAttention(query, sharedKey, sharedValue,
                shortMask, (int) NUM_HEADS, (int) NUM_KV_HEADS, 1, 0, scale)));
        INDArray perHeadMask = Nd4j.zeros(DataType.FLOAT, BATCH, NUM_HEADS, Q_SEQ, KV_SEQ);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new SharedKvAttention(query, sharedKey, sharedValue,
                perHeadMask, (int) NUM_HEADS, (int) NUM_KV_HEADS, 1, 0, scale)));
        INDArray rank3Mask = Nd4j.zeros(DataType.FLOAT, BATCH, Q_SEQ, KV_SEQ);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new SharedKvAttention(query, sharedKey, sharedValue,
                rank3Mask, (int) NUM_HEADS, (int) NUM_KV_HEADS, 1, 0, scale)));
    }
}
