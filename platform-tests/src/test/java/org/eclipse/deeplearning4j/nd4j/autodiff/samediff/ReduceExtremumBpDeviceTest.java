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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.reduce.bp.MaxBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.MinBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.NormMaxBp;
import org.nd4j.linalg.api.ops.impl.reduce.custom.LogSumExp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * reduce_max_bp, reduce_min_bp and reduce_norm_max_bp give the gradient of every tensor along the reduced axes to the
 * first element holding its extremum (for norm_max: the largest |x|, NaN first, times Sign(x) of that element) and
 * exactly +0 to every other element, and reduce_logsumexp follows its input, on every execution of a graph whose input
 * changes. The ops run on the device with no host read, host write or synchronization: on CUDA the plan captures them
 * into a CUDA graph, replays it, and reports no host-only slot.
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class ReduceExtremumBpDeviceTest extends BaseNd4jTestWithBackends {

    private static final long ROWS = 4;
    private static final long COLS = 33;
    private static final int EXECUTIONS = 12;

    private enum Kind { MAX, MIN, NORM_MAX }

    private static boolean onCuda() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA;
    }

    private static float[] gaussianValues(Random rnd, int n) {
        float[] v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float) rnd.nextGaussian();
        return v;
    }

    private static INDArray gaussian(Random rnd, long... shape) {
        int n = 1;
        for (long extent : shape) n *= (int) extent;
        return Nd4j.createFromArray(gaussianValues(rnd, n)).reshape(shape);
    }

    private static void enableCapture(SameDiff sd, boolean cuda) {
        if (cuda) sd.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
    }

    /** On CUDA: the graph ran as a DSP plan, was captured, replayed, and no slot ran on the host. */
    private static void requireCaptured(SameDiff sd, String label, List<String> failures) {
        DspHandle plan = sd.dsp();
        log.info("{}: captured={}/{} replays={} hostOnly={} ({}) complete={} stats={}", label,
                plan.numCapturedGraphSegments(), plan.numSegments(), plan.totalGraphReplays(),
                plan.numHostOnlyOps(), plan.hostOnlyOpNames(), plan.isCaptureComplete(), plan.captureStats());
        if (!plan.isCompiled()) failures.add(label + ": the graph did not run as a DSP plan");
        if (plan.numCapturedGraphSegments() <= 0) failures.add(label + ": no CUDA graph was captured");
        if (plan.totalGraphReplays() <= 0) failures.add(label + ": the captured graph never replayed");
        if (plan.numHostOnlyOps() != 0) failures.add(label + ": host-only slots " + plan.hostOnlyOpNames());
        if (!plan.isCaptureComplete()) failures.add(label + ": the captured graph does not cover every slot");
    }

    private static boolean better(Kind kind, float candidate, float best) {
        switch (kind) {
            case MAX: return candidate > best;
            case MIN: return candidate < best;
            default: return Math.abs(candidate) > Math.abs(best);
        }
    }

    private static float gradientAt(Kind kind, float selected, float gradO) {
        return kind == Kind.NORM_MAX ? gradO * Math.signum(selected) : gradO;
    }

    /** The gradient for finite x: the first extremum of every tensor gets its gradO, zero elsewhere (C order). */
    private static float[] expected(float[] x, float[] gradO, long[] axes, Kind kind) {
        int rows = (int) ROWS;
        int cols = (int) COLS;
        float[] out = new float[x.length];
        if (axes.length == 0) {
            int best = 0;
            for (int i = 1; i < x.length; i++) if (better(kind, x[i], x[best])) best = i;
            out[best] = gradientAt(kind, x[best], gradO[0]);
        } else if (axes[0] == 1) {
            for (int r = 0; r < rows; r++) {
                int best = 0;
                for (int c = 1; c < cols; c++) if (better(kind, x[r * cols + c], x[r * cols + best])) best = c;
                out[r * cols + best] = gradientAt(kind, x[r * cols + best], gradO[r]);
            }
        } else {
            for (int c = 0; c < cols; c++) {
                int best = 0;
                for (int r = 1; r < rows; r++) if (better(kind, x[r * cols + c], x[best * cols + c])) best = r;
                out[best * cols + c] = gradientAt(kind, x[best * cols + c], gradO[c]);
            }
        }
        return out;
    }

    private static long[] gradShape(long[] axes) {
        if (axes.length == 0) return new long[0];
        return axes[0] == 1 ? new long[]{ROWS} : new long[]{COLS};
    }

    private static SDVariable bp(SameDiff sd, Kind kind, SDVariable x, SDVariable g, long[] axes) {
        switch (kind) {
            case MAX: return new MaxBp(sd, x, g, false, axes).outputVariable();
            case MIN: return new MinBp(sd, x, g, false, axes).outputVariable();
            default: return new NormMaxBp(sd, x, g, false, axes).outputVariable();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(900)
    public void gradientFollowsTheExtremumOnEveryExecution(Nd4jBackend backend) {
        boolean cuda = onCuda();
        Random rnd = new Random(20261126L);
        List<String> failures = new ArrayList<>();
        for (Kind kind : Kind.values()) {
            for (long[] axes : new long[][]{{}, {1}, {0}}) {
                String label = kind + " bp axes " + Arrays.toString(axes);
                try (SameDiff sd = SameDiff.create()) {
                    SDVariable x = sd.placeHolder("x", DataType.FLOAT, ROWS, COLS);
                    SDVariable g = sd.placeHolder("g", DataType.FLOAT, gradShape(axes));
                    String name = bp(sd, kind, x, g, axes).name();
                    enableCapture(sd, cuda);

                    for (int i = 0; i < EXECUTIONS; i++) {
                        INDArray xArr = gaussian(rnd, ROWS, COLS);
                        INDArray gArr = gaussian(rnd, gradShape(axes));
                        Map<String, INDArray> feed = new HashMap<>();
                        feed.put("x", xArr);
                        feed.put("g", gArr);
                        INDArray got = sd.output(feed, name).get(name);
                        float[] want = expected(xArr.dup('c').data().asFloat(), gArr.dup('c').data().asFloat(),
                                axes, kind);
                        float[] have = got.castTo(DataType.FLOAT).dup('c').data().asFloat();
                        if (!Arrays.equals(want, have)) {
                            failures.add(label + ": execution " + i + " differs bitwise from the one-hot at the extremum");
                            break;
                        }
                    }
                    if (cuda) requireCaptured(sd, label, failures);
                }
            }
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    private static void requirePositiveZero(List<String> failures, String label, float[] have, int index) {
        if (Float.floatToRawIntBits(have[index]) != 0)
            failures.add(label + ": element " + index + " is not selected and must be +0, got " + have[index]
                    + " (bits 0x" + Integer.toHexString(Float.floatToRawIntBits(have[index])) + ")");
    }

    /**
     * Sign is applied to the selected element only (ADR-0182 NaN-first selection): a second NaN and a negative element
     * that are not selected get exactly +0, the selected NaN gets NaN, and a selected -0 gets a zero gradient.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void normMaxSignOnlyAtTheSelection(Nd4jBackend backend) {
        float[] x = {1f, Float.NaN, -3f, Float.NaN, 2f, -0f, 0f, 0f, 0f, 0f};
        List<String> failures = new ArrayList<>();

        try (SameDiff sd = SameDiff.create()) {
            SDVariable xv = sd.placeHolder("x", DataType.FLOAT, 2, 5);
            SDVariable gv = sd.placeHolder("g", DataType.FLOAT, 2);
            String name = new NormMaxBp(sd, xv, gv, false, 1).outputVariable().name();
            Map<String, INDArray> feed = new HashMap<>();
            feed.put("x", Nd4j.createFromArray(x).reshape(2, 5));
            feed.put("g", Nd4j.createFromArray(2.5f, -1.5f));
            float[] have = sd.output(feed, name).get(name).castTo(DataType.FLOAT).dup('c').data().asFloat();
            String label = "norm_max_bp axes [1]";
            if (!Float.isNaN(have[1])) failures.add(label + ": the selected NaN (index 1) must get NaN, got " + have[1]);
            for (int i : new int[]{0, 2, 3, 4}) requirePositiveZero(failures, label, have, i);
            if (have[5] != 0f) failures.add(label + ": the selected -0 (index 5) must get a zero gradient, got " + have[5]);
            for (int i = 6; i < 10; i++) requirePositiveZero(failures, label, have, i);
        }

        try (SameDiff sd = SameDiff.create()) {
            SDVariable xv = sd.placeHolder("x", DataType.FLOAT, 2, 5);
            SDVariable gv = sd.placeHolder("g", DataType.FLOAT);
            String name = new NormMaxBp(sd, xv, gv, false).outputVariable().name();
            Map<String, INDArray> feed = new HashMap<>();
            feed.put("x", Nd4j.createFromArray(x).reshape(2, 5));
            feed.put("g", Nd4j.scalar(4f));
            float[] have = sd.output(feed, name).get(name).castTo(DataType.FLOAT).dup('c').data().asFloat();
            String label = "norm_max_bp axes []";
            if (!Float.isNaN(have[1])) failures.add(label + ": the selected NaN (index 1) must get NaN, got " + have[1]);
            for (int i = 0; i < 10; i++) if (i != 1) requirePositiveZero(failures, label, have, i);
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    /** TF logsumexp over x[from, from + n): m + log(sum(exp(x - m))), with a non-finite max m shifted by 0. */
    private static double logSumExp(float[] x, int from, int n) {
        double m = Double.NEGATIVE_INFINITY;
        for (int i = from; i < from + n; i++) m = Math.max(m, x[i]);
        if (Double.isInfinite(m)) m = 0.0;
        double sum = 0.0;
        for (int i = from; i < from + n; i++) sum += Math.exp(x[i] - m);
        return m + Math.log(sum);
    }

    private static boolean matches(double want, float have) {
        if (Double.isNaN(want) || Double.isInfinite(want)) return Double.compare(want, (double) have) == 0;
        return Math.abs(want - have) <= 1e-5 * Math.max(1.0, Math.abs(want));
    }

    /**
     * reduce_logsumexp follows its input on every execution: the full reduction (no axes) computes its max shift and
     * its sum on the device, so neither is frozen at a captured execution's value. An all -inf input reduces to -inf
     * and a +inf element to +inf (the non-finite shift is replaced by 0 on the device); along axis 1 a row of -inf
     * reduces to -inf beside finite rows.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(600)
    public void logSumExpFollowsTheInputOnEveryExecution(Nd4jBackend backend) {
        boolean cuda = onCuda();
        Random rnd = new Random(20261127L);
        int rows = (int) ROWS;
        int cols = (int) COLS;
        int n = rows * cols;
        List<String> failures = new ArrayList<>();

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, ROWS, COLS);
            String name = new LogSumExp(sd, x, false, new long[0]).outputVariable().name();
            enableCapture(sd, cuda);
            String label = "reduce_logsumexp full reduction";
            for (int i = 0; i < EXECUTIONS; i++) {
                float[] values = gaussianValues(rnd, n);
                if (i == 5) Arrays.fill(values, Float.NEGATIVE_INFINITY);
                if (i == 8) values[17] = Float.POSITIVE_INFINITY;
                Map<String, INDArray> feed = new HashMap<>();
                feed.put("x", Nd4j.createFromArray(values).reshape(ROWS, COLS));
                float have = sd.output(feed, name).get(name).castTo(DataType.FLOAT).getFloat(0);
                double want = logSumExp(values, 0, n);
                if (!matches(want, have)) {
                    failures.add(label + ": execution " + i + " expected " + want + ", got " + have);
                    break;
                }
            }
            if (cuda) requireCaptured(sd, label, failures);
        }

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, ROWS, COLS);
            String name = new LogSumExp(sd, x, false, new long[]{1}).outputVariable().name();
            enableCapture(sd, cuda);
            String label = "reduce_logsumexp axes [1] with an all -inf row";
            for (int i = 0; i < EXECUTIONS; i++) {
                float[] values = gaussianValues(rnd, n);
                Arrays.fill(values, 2 * cols, 3 * cols, Float.NEGATIVE_INFINITY);
                Map<String, INDArray> feed = new HashMap<>();
                feed.put("x", Nd4j.createFromArray(values).reshape(ROWS, COLS));
                float[] have = sd.output(feed, name).get(name).castTo(DataType.FLOAT).dup('c').data().asFloat();
                boolean ok = have.length == rows;
                for (int r = 0; ok && r < rows; r++) ok = matches(logSumExp(values, r * cols, cols), have[r]);
                if (!ok) {
                    failures.add(label + ": execution " + i + " got " + Arrays.toString(have));
                    break;
                }
            }
            if (cuda) requireCaptured(sd, label, failures);
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }
}
