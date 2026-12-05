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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ApplyAlibi;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * apply_alibi against an independent double-precision oracle of the apply_alibi KernelSpec row
 * (graph/kernelspec/RotationContract.h, positionBiasProgram): base = powf(2, -8 / numHeads) in float, the
 * slope of head h the double power base^(h + 1) narrowed to float, and the value stored
 * T(double(score) + double(-slope) * |sq - sk|). Row r = flat / (seq * kv) of the [batch, heads, seq, kv]
 * scores takes head r % numHeads while r < batch * numHeads; the rows after it are copied unchanged.
 *
 * <p>The op used to copy the scores into the output with a device assign and then read and write every
 * element through the host accessors. On CUDA every write pushed the host copy to the device, and under a
 * DSP CUDA-graph capture the assign was recorded but not run, so the host reads saw the previous call's
 * output: replay stored score + 2 * bias. The CPU and CUDA helpers now read the scores and write the output
 * through their own strides, on the device for CUDA, so every dtype, layout and caller-provided output
 * holds the oracle and every DSP call matches eager execution.</p>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class ApplyAlibiTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FLOAT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final long BATCH = 2;
    private static final long HEADS = 4;
    private static final long SEQ = 5;
    private static final long KV = 6;
    /** Every head count of the heads extent and below: 3 has inexact slopes, and below 4 rows are copied. */
    private static final int[] HEAD_COUNTS = {4, 3, 2, 1, 0};
    /** exactly representable in every type, so untouched elements compare exactly */
    private static final double SENTINEL = 7.0;
    /** DSP calls: warmup, freeze and several replays. */
    private static final int DSP_CALLS = 8;
    private static final int LAYOUTS = 6;

    /** One rounding of the result to the type (half a unit in the last place), with room for the slope's. */
    private static double tolerance(DataType type) {
        switch (type) {
            case DOUBLE:
                return 1e-12;
            case FLOAT:
                return 1e-5;
            case HALF:
                return 1e-3;
            default:
                return 8e-3;
        }
    }

    /** Normal values of the given type: generated in DOUBLE and rounded to the type. */
    private static INDArray random(DataType type, long seed, long... shape) {
        Nd4j.getRandom().setSeed(seed);
        INDArray values = Nd4j.randn(DataType.DOUBLE, shape);
        return type == DataType.DOUBLE ? values : values.castTo(type);
    }

    /** Layouts of one [batch, heads, seq, kv] array, numbered 0 to 5. */
    private static INDArray layout(int layout, DataType type, long seed) {
        switch (layout) {
            case 0: // dense C order
                return random(type, seed, BATCH, HEADS, SEQ, KV);
            case 1: // F order
                return random(type, seed, BATCH, HEADS, SEQ, KV).dup('f');
            case 2: // [batch, seq, heads, kv] permuted to [batch, heads, seq, kv]
                return random(type, seed, BATCH, SEQ, HEADS, KV).permute(0, 2, 1, 3);
            case 3: // every second element of the last dimension
                return random(type, seed, BATCH, HEADS, SEQ, 2 * KV).get(NDArrayIndex.all(), NDArrayIndex.all(),
                        NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * KV));
            case 4: // a nonzero base offset, dense strides
                return random(type, seed, BATCH + 2, HEADS, SEQ, KV).get(NDArrayIndex.interval(1, 1 + BATCH),
                        NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all());
            default: // fully reversed axes
                return random(type, seed, KV, SEQ, HEADS, BATCH).permute(3, 2, 1, 0);
        }
    }

    /** The slopes: base = powf(2, -8 / numHeads) in float, slope[h] = (float) pow(base, h + 1) in double. */
    private static float[] slopes(int numHeads) {
        float[] slopes = new float[numHeads];
        if (numHeads == 0) return slopes;
        float base = (float) Math.pow(2.0, -8.0f / numHeads);
        for (int h = 0; h < numHeads; h++) {
            slopes[h] = (float) Math.pow(base, h + 1);
        }
        return slopes;
    }

    /** The row's value at every element of {@code scores}, flat in C order, in double. */
    private static double[] oracle(INDArray scores, int numHeads) {
        long seq = scores.size(2);
        long kv = scores.size(3);
        long plane = seq * kv;
        long biasedRows = scores.size(0) * numHeads;
        float[] slopes = slopes(numHeads);
        double[] values = scores.dup('c').data().asDouble();
        for (int i = 0; i < values.length; i++) {
            long row = i / plane;
            if (row >= biasedRows) continue;
            long sq = (i / kv) % seq;
            long sk = i % kv;
            float negativeSlope = -slopes[(int) (row % numHeads)];
            values[i] = values[i] + (double) negativeSlope * Math.abs((double) sq - (double) sk);
        }
        return values;
    }

    /**
     * {@code actual} holds {@code scale} times the oracle: within the type's rounding on the biased rows and
     * exactly on the copied rows (a copy, times a power of two, is exact in every type).
     */
    private static void assertOracle(String label, INDArray scores, int numHeads, double scale, INDArray actual) {
        assertEquals(scores.dataType(), actual.dataType(), label + " dtype");
        assertArrayEquals(scores.shape(), actual.shape(), label + " shape");
        double[] expected = oracle(scores, numHeads);
        double[] values = actual.dup('c').data().asDouble();
        assertEquals(expected.length, values.length, label + " length");
        long plane = scores.size(2) * scores.size(3);
        long biasedRows = scores.size(0) * numHeads;
        double tolerance = tolerance(scores.dataType());
        for (int i = 0; i < expected.length; i++) {
            double e = scale * expected[i];
            if (i / plane >= biasedRows) {
                assertEquals(e, values[i], 0.0, label + ": row " + (i / plane) + " is past batch * numHeads = "
                        + biasedRows + " and holds its score, at " + i);
            } else {
                assertEquals(e, values[i], tolerance * Math.max(1.0, Math.abs(e)), label + " at " + i);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void everyTypeAndHeadCountMatchesTheOracle(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            for (int numHeads : HEAD_COUNTS) {
                INDArray scores = random(type, 11, BATCH, HEADS, SEQ, KV);
                INDArray out = Nd4j.exec(new ApplyAlibi(scores, numHeads))[0];
                assertOracle("apply_alibi " + type + " numHeads=" + numHeads, scores, numHeads, 1.0, out);
            }
        }
    }

    /** Without the head-count argument the op takes the scores' heads extent. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void absentHeadCountIsTheHeadsExtent(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            INDArray scores = random(type, 13, BATCH, HEADS, SEQ, KV);
            ApplyAlibi op = new ApplyAlibi();
            op.addInputArgument(scores);
            INDArray out = Nd4j.exec(op)[0];
            assertOracle("apply_alibi " + type + " without numHeads", scores, (int) HEADS, 1.0, out);
        }
    }

    /** F order, permuted, stepped, offset and reversed scores are read through their own strides. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void everyScoresLayoutMatchesTheOracle(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            for (int layout = 0; layout < LAYOUTS; layout++) {
                for (int numHeads : new int[] {4, 3}) {
                    INDArray scores = layout(layout, type, 17 + layout);
                    INDArray out = Nd4j.exec(new ApplyAlibi(scores, numHeads))[0];
                    assertOracle("apply_alibi " + type + " layout " + layout + " numHeads=" + numHeads, scores,
                            numHeads, 1.0, out);
                }
            }
        }
    }

    /**
     * A caller-provided output is written in place through its own strides: an F-ordered array, and every second
     * element of the last dimension of a sentinel-filled parent, whose other elements stay untouched.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void callerProvidedOutputsAreWrittenInPlace(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            for (int numHeads : new int[] {4, 3}) {
                String label = "apply_alibi " + type + " numHeads=" + numHeads;
                INDArray scores = layout(3, type, 19);

                INDArray fOrder = Nd4j.create(type, new long[] {BATCH, HEADS, SEQ, KV}, 'f');
                Nd4j.exec(new ApplyAlibi(scores, fOrder, numHeads));
                assertOracle(label + " F-order output", scores, numHeads, 1.0, fOrder);

                INDArray parent = Nd4j.valueArrayOf(new long[] {BATCH, HEADS, SEQ, 2 * KV}, SENTINEL, type);
                INDArray stepped = parent.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                        NDArrayIndex.interval(1, 2, 2 * KV));
                Nd4j.exec(new ApplyAlibi(scores, stepped, numHeads));
                assertOracle(label + " stepped output view", scores, numHeads, 1.0, stepped);
                INDArray untouched = parent.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                        NDArrayIndex.interval(0, 2, 2 * KV));
                for (double value : untouched.dup('c').data().asDouble()) {
                    assertEquals(SENTINEL, value, 0.0, label + ": an element outside the output view was written");
                }
            }
        }
    }

    /** Rank, head count, output shape and output dtype outside the row's contract are rejected. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void contractViolationsAreRejected(Nd4jBackend backend) {
        INDArray scores = random(DataType.FLOAT, 23, BATCH, HEADS, SEQ, KV);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new ApplyAlibi(scores, (int) HEADS + 1)),
                "a head count above the heads extent addresses rows past the last score");
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new ApplyAlibi(scores, -1)), "a negative head count");
        INDArray rank3 = random(DataType.FLOAT, 29, HEADS, SEQ, KV);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new ApplyAlibi(rank3, (int) HEADS)), "rank 3 scores");
        INDArray otherShape = Nd4j.create(DataType.FLOAT, BATCH, HEADS, SEQ, KV + 1);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new ApplyAlibi(scores, otherShape, (int) HEADS)),
                "an output of another shape");
        INDArray otherType = Nd4j.create(DataType.DOUBLE, BATCH, HEADS, SEQ, KV);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new ApplyAlibi(scores, otherType, (int) HEADS)),
                "an output of another dtype");
    }

    // ------------------------------------------------------------------------------------------------------------
    // DSP: warmup, freeze and replay calls all match eager execution and the oracle.
    // ------------------------------------------------------------------------------------------------------------

    /** apply_alibi's output doubled, as the graph's output, over a placeholder of the given type. */
    private static String graph(SameDiff sd, DataType type, int numHeads) {
        SDVariable scores = sd.placeHolder("scores", type, BATCH, HEADS, SEQ, KV);
        return new ApplyAlibi(sd, scores, numHeads).outputVariable().mul(2.0).name();
    }

    /** Equal values (including NaN and infinities) match; anything else names the first divergence. */
    private static void assertIdentical(String label, INDArray expected, INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType(), label + " dtype");
        assertArrayEquals(expected.shape(), actual.shape(), label + " shape");
        double[] e = expected.dup('c').data().asDouble();
        double[] a = actual.dup('c').data().asDouble();
        for (int i = 0; i < e.length; i++) {
            if (Double.compare(e[i], a[i]) != 0) {
                fail(label + ": first mismatch with eager at element " + i + ": expected " + e[i] + ", actual " + a[i]);
            }
        }
    }

    /**
     * The graph runs through SameDiff with the DSP enabled for {@link #DSP_CALLS} calls, each over new score
     * values, and every call holds the eager output of the same graph (the op runs natively on both sides, so
     * exactly) and twice the oracle. The plan must have frozen and run after the freeze.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void dspCallsMatchEagerOnEveryCall(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            for (int numHeads : new int[] {4, 3}) {
                dspCallsMatchEager(type, numHeads);
            }
        }
    }

    private static void dspCallsMatchEager(DataType type, int numHeads) {
        String label = "apply_alibi DSP " + type + " numHeads=" + numHeads;
        INDArray[] feeds = new INDArray[DSP_CALLS];
        INDArray[] eager = new INDArray[DSP_CALLS];
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (SameDiff sd = SameDiff.create()) {
                String out = graph(sd, type, numHeads);
                for (int call = 0; call < DSP_CALLS; call++) {
                    feeds[call] = random(type, 31 + call, BATCH, HEADS, SEQ, KV);
                    Map<String, INDArray> feed = Collections.singletonMap("scores", feeds[call]);
                    eager[call] = sd.output(feed, out).get(out).dup('c');
                    assertOracle(label + " eager call " + call, feeds[call], numHeads, 2.0, eager[call]);
                }
            }

            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = SameDiff.create()) {
                String out = graph(sd, type, numHeads);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                for (int call = 0; call < DSP_CALLS; call++) {
                    Map<String, INDArray> feed = Collections.singletonMap("scores", feeds[call]);
                    INDArray actual = sd.output(feed, out).get(out);
                    assertIdentical(label + " call " + call, eager[call], actual);
                    assertOracle(label + " call " + call, feeds[call], numHeads, 2.0, actual);
                }
                DspHandle handle = sd.dsp();
                assertTrue(handle.isCompiled(), label + ": the plan never compiled");
                assertTrue(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(), label + ": the plan never froze");
                assertTrue(handle.frozenExecCount() > 0, label + ": no call ran after the freeze");
                assertEquals(0, handle.lastExecSegmentsFailed(), label + ": failed segments");
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
