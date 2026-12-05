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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.eclipse.deeplearning4j.nd4j.backends.PjrtCpuOracle;
import org.eclipse.deeplearning4j.nd4j.linalg.mixed.HelperEngineTiming;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNorm;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.opentest4j.TestAbortedException;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Measures the ULP an engine's FOLD leaves after its translation has set every numeric knob the vendor exposes, next
 * to the fold order {@code FoldUlpBounds.h} reads off the engine's registration and the worst-case envelope a
 * comparison holds it to (ADR-0184 decision 5, {@link FoldUlp}). It is a diagnostic: no figure is declared from it.
 * An engine whose fold order owes native its bits ({@code owesBits=true}) should measure 0; any other figure sits under
 * the printed ceiling. The test states no figure and asserts none.
 *
 * <p><b>What is measured.</b> For one fold of a family (the table of {@link #cases}) native computes the result in its
 * own association, with every vendor helper off and DSP off, and the engine under test computes it again from the
 * same operands. Each output element contributes
 *
 * <pre>
 *   |native - engine| / (unit(dtype) * M),   M = the family's magnitude ({@link FoldMagnitude})
 * </pre>
 *
 * which is the envelope's own unit ({@code |native - engine| <= ceiling * unit * M}); {@code unit(dtype)} is
 * {@link ContractionUlp#unit}. An element on which both sides agree contributes 0; an element on which either side
 * is not finite, or whose {@code M} is not positive, is counted apart and never scaled.
 *
 * <p><b>The corpus</b> is fixed: operands drawn uniformly from a family-specific range by {@link Random} with seeds
 * that depend on the case and the trial only, rounded once to the dtype under test, so every dtype and every engine
 * sees the same values. Reductions and rows fold {@code FoldUlpBounds.h}'s {@code kFoldMeasurementN} = 4096 elements,
 * a pooling or LRN window {@code kFoldMeasurementWindow} = 49, a recurrence carries a K = 256 contraction for T = 64
 * steps; each case asserts its fold length is the one the catalog states its worst-case ceiling at, so a figure
 * printed here is comparable with that ceiling.
 *
 * <p><b>Two kinds of engine</b>, each one case per (engine, dtype, fold case):
 * <ul>
 *   <li>a compiled lane ({@link LaneUnderTest}, every lane {@link LaneUnderTest#available}): the same graph through
 *       the lane under DSP, held to the lane's own coverage contract on the first trial and to the per-call execution
 *       proof on every later one, so a figure is never taken from a run native supplied. A lane that does not take
 *       the row at the dtype is skipped with the reason;</li>
 *   <li>an eager vendor helper (an engine of {@code Environment#compiledInHelperEngines} the inventory states a fold
 *       order for): the op
 *       pinned to that engine by the exclusive routing rule {@code declarable/<row>=<engine>}, which fails closed
 *       when the engine cannot realize the call, and the engine's own operation-timing receipt proves a helper, and
 *       no native body, ran.</li>
 * </ul>
 * The TPU artifact has no libnd4j CPU kernels, so a native run there would compare the lane with itself; its cases
 * skip with that reason.
 *
 * <p><b>What is printed</b> ({@code <engine>} is the table's spelling):
 * <pre>
 *   FOLD_ULP_MEASURED &lt;engine&gt; &lt;family&gt; &lt;dtype&gt; &lt;value&gt;     one per case: the largest ratio of its trials
 *   FOLD_ULP_CASE engine=... family=... dtype=... case=... n=... elements=... identical=... worst=&lt;trial:element&gt;
 *                 ceiling=&lt;worst-case envelope in the same unit&gt; order=&lt;engine's&gt; native=&lt;native's&gt; owesBits=&lt;b&gt;
 *   FOLD_ULP_SKIPPED &lt;engine&gt; &lt;family&gt; &lt;dtype&gt; &lt;case&gt; &lt;reason&gt;
 *   FOLD_ULP_MEASURED_MAX &lt;engine&gt; &lt;family&gt; &lt;dtype&gt; &lt;value&gt; cases=&lt;n&gt;   once per (engine, family, dtype), at the end
 *   FOLD_ULP_MAXTHREADS maxThreads=&lt;n&gt;                                  once: native's CPU fold depends on it
 * </pre>
 * A line that is absent is not a zero: an engine this run could not measure appears in a {@code SKIPPED} line. Native
 * CPU's whole-array fold association is a function of {@code env_maxThreads()} for folds of 2048 or more elements
 * (FoldUlpBounds.h), so run it at the default and at one thread.
 *
 * <p><b>What is asserted</b> is only that the measurement is of what it claims to be: the engine really ran the call,
 * its output has the operands' dtype and native's shape, and the case's fold length is the ceiling's. No figure is
 * compared with a bound.
 *
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native -Dtest=FoldUlpMeasurementTest \
 *       2&gt;&amp;1 | tee /tmp/fold-ulp-measurement-cpu.log
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-cuda-12.9 -Dtest=FoldUlpMeasurementTest \
 *       2&gt;&amp;1 | tee /tmp/fold-ulp-measurement-cuda.log
 * </pre>
 */
@NativeTag
@Tag("dsp")
@Isolated("Changes the process-wide DSP, vendor-helper and routing-policy switches")
public class FoldUlpMeasurementTest extends BaseNd4jTestWithBackends {

    private static final DataType[] DTYPES = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    private static final String MEASURED = "FOLD_ULP_MEASURED";
    /** The epsilon native's layer_norm hard-codes (layer_norm.cpp). */
    private static final double LAYER_NORM_EPSILON = 1e-5;
    private static final double RMS_NORM_EPSILON = 1e-5;
    private static final double BATCH_NORM_EPSILON = 1e-5;

    /** (engine + ' ' + family + ' ' + dtype) -> {largest ratio over the cases measured, number of cases}. */
    private static final Map<String, double[]> MAXIMA = new ConcurrentHashMap<>();

    // ── the corpus' shapes ───────────────────────────────────────────────────────────────────────

    private static final long ROWS = 64;
    /** FoldUlpBounds.h kFoldMeasurementN. */
    private static final long N = 4096;
    /** FoldUlpBounds.h kFoldMeasurementWindow: a 7 x 7 pooling window, a 49-wide LRN window. */
    private static final long WINDOW = 49;
    /** FoldUlpBounds.h kFoldMeasurementRecurrenceK / kFoldMeasurementRecurrenceT. */
    private static final long RECURRENCE_K = 256;
    private static final long RECURRENCE_T = 64;

    // ── a fold case ──────────────────────────────────────────────────────────────────────────────

    /** The operands of one trial, by name, in the op's input order. */
    private interface InputFactory {
        Map<String, INDArray> make(DataType dtype, int trial, long seedBase);
    }

    /** The op as a node of a SameDiff graph over {@code placeholders} (by name, in input order). */
    private interface GraphFactory {
        SDVariable build(SameDiff sd, Map<String, SDVariable> placeholders);
    }

    /** The op run eagerly over {@code inputs}. */
    private interface EagerRunner {
        INDArray run(Map<String, INDArray> inputs);
    }

    /** M of the fold, shaped like native's {@code result}. */
    private interface MagnitudeFactory {
        INDArray magnitude(Map<String, INDArray> inputs, INDArray result);
    }

    private static final class FoldCase {
        final FoldUlp.Family family;
        /** The registered row (and declarable op) the case runs; also the coverage-census key and the routing key. */
        final String row;
        final String label;
        /** The fold length the ceiling is stated at (elements folded per output, a window, or K of a recurrence). */
        final long fold;
        /** The recurrence's step count; 0 for every other family. */
        final long steps;
        final int trials;
        final InputFactory inputs;
        final GraphFactory graph;
        final EagerRunner eager;
        final MagnitudeFactory magnitude;

        FoldCase(FoldUlp.Family family, String row, String label, long fold, long steps, int trials,
                 InputFactory inputs, GraphFactory graph, EagerRunner eager, MagnitudeFactory magnitude) {
            this.family = family;
            this.row = row;
            this.label = label;
            this.fold = fold;
            this.steps = steps;
            this.trials = trials;
            this.inputs = inputs;
            this.graph = graph;
            this.eager = eager;
            this.magnitude = magnitude;
        }

        long seed(int trial, int operand) {
            return 1_000_003L * (label.hashCode() & 0xffff) + 7_919L * trial + operand;
        }

        @Override
        public String toString() {
            return label;
        }
    }

    // ── building blocks of the cases ─────────────────────────────────────────────────────────────

    /** Operand values drawn uniformly from [low, high) and rounded once to {@code dtype}. */
    private static INDArray operand(long seed, DataType dtype, double low, double high, long... shape) {
        long length = 1;
        for (long extent : shape) length *= extent;
        final double[] raw = new double[Math.toIntExact(length)];
        final Random random = new Random(seed);
        for (int i = 0; i < raw.length; i++) raw[i] = low + random.nextDouble() * (high - low);
        final INDArray wide = Nd4j.createFromArray(raw);
        final INDArray stored = wide.castTo(dtype);
        final INDArray shaped = stored.reshape(shape).dup('c');
        if (stored != wide) stored.close();
        wide.close();
        return shaped;
    }

    private static double[] doubles(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    /** One named operand per entry, in the order given: {@code {name, low, high, shape...}} flattened by the caller. */
    private static Map<String, INDArray> named(Object... nameValue) {
        final Map<String, INDArray> operands = new LinkedHashMap<>();
        for (int i = 0; i < nameValue.length; i += 2) operands.put((String) nameValue[i], (INDArray) nameValue[i + 1]);
        return operands;
    }

    private static INDArray[] arrays(Map<String, INDArray> inputs) {
        return inputs.values().toArray(new INDArray[0]);
    }

    /** A declarable op by name as a node of a graph: its inputs in order, then its arguments. */
    private static SDVariable customNode(SameDiff sd, String opName, Map<String, SDVariable> placeholders, long[] iArgs,
                                         boolean[] bArgs, double[] tArgs) {
        final DynamicCustomOp op = new DynamicCustomOp(opName, sd, placeholders.values().toArray(new SDVariable[0]));
        if (iArgs.length > 0) op.addIArgument(iArgs);
        if (bArgs.length > 0) op.addBArgument(bArgs);
        if (tArgs.length > 0) op.addTArgument(tArgs);
        return op.outputVariable();
    }

    /** A declarable op by name, run eagerly: its inputs in order, then its arguments. */
    private static INDArray customRun(String opName, INDArray[] inputs, long[] iArgs, boolean[] bArgs, double[] tArgs) {
        final DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(opName).addInputs(inputs);
        if (iArgs.length > 0) builder.addIntegerArguments(iArgs);
        if (bArgs.length > 0) builder.addBooleanArguments(bArgs);
        if (tArgs.length > 0) {
            final Double[] boxed = new Double[tArgs.length];
            for (int i = 0; i < tArgs.length; i++) boxed[i] = tArgs[i];
            builder.addFloatingPointArguments(boxed);
        }
        return Nd4j.exec(builder.build())[0];
    }

    private static final long[] NONE_I = new long[0];
    private static final boolean[] NONE_B = new boolean[0];
    private static final double[] NONE_T = new double[0];
    private static final long[] LAST_AXIS = {1};
    private static final boolean[] NO_KEEP_DIMS = {false};
    /** avgpool2d: kH kW sH sW pH pW dH dW sameMode extra NCHW(0). */
    private static final long[] AVG_POOL_7X7 = {7, 7, 1, 1, 0, 0, 1, 1, 0, 0, 0};

    /** A plain reduction of {@code [ROWS, N]} over the last axis. */
    private static FoldCase reduction(FoldUlp.Family family, String row, double low, double high,
                                      MagnitudeFactory magnitude) {
        return new FoldCase(family, row, row, N, 0, 3,
                (dtype, trial, base) -> named("x", operand(base, dtype, low, high, ROWS, N)),
                (sd, p) -> customNode(sd, row, p, LAST_AXIS, NO_KEEP_DIMS, NONE_T),
                in -> customRun(row, arrays(in), LAST_AXIS, NO_KEEP_DIMS, NONE_T), magnitude);
    }

    /** softmax / log_softmax / reduce_logsumexp-style row ops with no arguments beyond the default last axis. */
    private static FoldCase row(FoldUlp.Family family, String row, MagnitudeFactory magnitude) {
        return new FoldCase(family, row, row, N, 0, 3,
                (dtype, trial, base) -> named("x", operand(base, dtype, -2.0, 2.0, ROWS, N)),
                (sd, p) -> customNode(sd, row, p, NONE_I, NONE_B, NONE_T),
                in -> customRun(row, arrays(in), NONE_I, NONE_B, NONE_T), magnitude);
    }

    private static List<FoldCase> buildCases() {
        final List<FoldCase> cases = new ArrayList<>();
        cases.add(reduction(FoldUlp.Family.SUM, "reduce_sum", -2.0, 2.0,
                (in, out) -> FoldMagnitude.absSum(in.get("x"), false, 1)));
        cases.add(reduction(FoldUlp.Family.MEAN, "reduce_mean", -2.0, 2.0,
                (in, out) -> FoldMagnitude.absMean(in.get("x"), false, 1)));
        // 4096 factors in [-2, 2) under- or overflow; factors near 1 keep the product finite and nonzero while its
        // rounding still depends on the association (ADR-0180's REASSOCIATED_RANGE is exactly the case this avoids).
        cases.add(reduction(FoldUlp.Family.PROD, "reduce_prod", 0.999, 1.001,
                (in, out) -> FoldMagnitude.absProduct(in.get("x"), false, 1)));
        cases.add(reduction(FoldUlp.Family.NORM1, "reduce_norm1", -2.0, 2.0,
                (in, out) -> FoldMagnitude.absSum(in.get("x"), false, 1)));
        cases.add(reduction(FoldUlp.Family.NORM2, "reduce_norm2", -2.0, 2.0,
                (in, out) -> FoldMagnitude.l2Norm(in.get("x"), false, 1)));
        cases.add(row(FoldUlp.Family.LOGSUMEXP, "reduce_logsumexp",
                (in, out) -> FoldMagnitude.onePlusMagnitudeOfResult(out)));
        cases.add(row(FoldUlp.Family.SOFTMAX, "softmax", (in, out) -> FoldMagnitude.magnitudeOfResult(out)));
        cases.add(row(FoldUlp.Family.LOG_SOFTMAX, "log_softmax",
                (in, out) -> FoldMagnitude.onePlusMagnitudeOfResult(out)));

        cases.add(new FoldCase(FoldUlp.Family.SOFTMAX_BP, "softmax_bp", "softmax_bp", N, 0, 3,
                (dtype, trial, base) -> {
                    final INDArray x = operand(base, dtype, -2.0, 2.0, ROWS, N);
                    final INDArray softmax = Nd4j.exec(DynamicCustomOp.builder("softmax").addInputs(x).build())[0];
                    return named("x", x, "grad", operand(base + 1, dtype, -2.0, 2.0, ROWS, N), "softmax", softmax);
                },
                (sd, p) -> customNode(sd, "softmax_bp", p, NONE_I, NONE_B, NONE_T),
                in -> customRun("softmax_bp", arrays(in), NONE_I, NONE_B, NONE_T),
                (in, out) -> FoldMagnitude.softmaxBackward(in.get("softmax"), in.get("grad"))));

        cases.add(new FoldCase(FoldUlp.Family.LAYER_NORM, "layer_norm", "layer_norm", N, 0, 3,
                (dtype, trial, base) -> named("x", operand(base, dtype, -2.0, 2.0, ROWS, N),
                        "gain", operand(base + 1, dtype, 0.5, 1.5, N), "bias", operand(base + 2, dtype, -0.5, 0.5, N)),
                (sd, p) -> customNode(sd, "layer_norm", p, LAST_AXIS, NO_KEEP_DIMS, NONE_T),
                in -> customRun("layer_norm", arrays(in), LAST_AXIS, NO_KEEP_DIMS, NONE_T),
                (in, out) -> FoldMagnitude.layerNorm(in.get("x"), in.get("gain"), in.get("bias"),
                        LAYER_NORM_EPSILON)));

        cases.add(new FoldCase(FoldUlp.Family.RMS_NORM, "rms_norm", "rms_norm", N, 0, 3,
                (dtype, trial, base) -> named("x", operand(base, dtype, -2.0, 2.0, ROWS, N),
                        "gamma", operand(base + 1, dtype, 0.5, 1.5, N)),
                (sd, p) -> customNode(sd, "rms_norm", p, NONE_I, NONE_B, new double[] {RMS_NORM_EPSILON}),
                in -> customRun("rms_norm", arrays(in), NONE_I, NONE_B, new double[] {RMS_NORM_EPSILON}),
                (in, out) -> FoldMagnitude.rmsNorm(in.get("x"), in.get("gamma"), null, RMS_NORM_EPSILON)));

        // batchnorm: the moments are supplied (no fold); the residual is the vendor's evaluation order of the
        // elementwise epilogue. The corpus length is the table's: 4096 rows of 64 channels.
        cases.add(new FoldCase(FoldUlp.Family.BATCH_NORM, "batchnorm", "batchnorm", N, 0, 3,
                (dtype, trial, base) -> named("x", operand(base, dtype, -2.0, 2.0, N, 64),
                        "mean", operand(base + 1, dtype, -0.5, 0.5, 64),
                        "variance", operand(base + 2, dtype, 0.5, 1.5, 64),
                        "gamma", operand(base + 3, dtype, 0.5, 1.5, 64),
                        "beta", operand(base + 4, dtype, -0.5, 0.5, 64)),
                (sd, p) -> sd.nn().batchNorm(p.get("x"), p.get("mean"), p.get("variance"), p.get("gamma"),
                        p.get("beta"), BATCH_NORM_EPSILON, 1),
                in -> Nd4j.exec(new BatchNorm(in.get("x"), in.get("mean"), in.get("variance"), in.get("gamma"),
                        in.get("beta"), BATCH_NORM_EPSILON, 1))[0],
                (in, out) -> FoldMagnitude.batchNorm(in.get("x"), in.get("mean"), in.get("variance"),
                        in.get("gamma"), in.get("beta"), BATCH_NORM_EPSILON)));

        // avgpool2d: a 7 x 7 window folds 49 taps per output.
        cases.add(new FoldCase(FoldUlp.Family.AVG_POOL, "avgpool2d", "avgpool2d", WINDOW, 0, 3,
                (dtype, trial, base) -> named("x", operand(base, dtype, -2.0, 2.0, 2, 4, 64, 64)),
                (sd, p) -> customNode(sd, "avgpool2d", p, AVG_POOL_7X7, NONE_B, NONE_T),
                in -> customRun("avgpool2d", arrays(in), AVG_POOL_7X7, NONE_B, NONE_T),
                (in, out) -> customRun("avgpool2d",
                        new INDArray[] {Transforms.abs(in.get("x").castTo(DataType.DOUBLE), true)},
                        AVG_POOL_7X7, NONE_B, NONE_T)));

        // lrn: a 2 * 24 + 1 = 49-wide window along the last axis; (bias, alpha, beta) are the Java op's T arguments.
        final double[] lrnArguments = {1.0, 1e-4, 0.75};
        final long[] lrnDepth = {24};
        cases.add(new FoldCase(FoldUlp.Family.LRN, "lrn", "lrn", WINDOW, 0, 3,
                (dtype, trial, base) -> named("x", operand(base, dtype, -2.0, 2.0, 4, 4, 4, 512)),
                (sd, p) -> customNode(sd, "lrn", p, lrnDepth, NONE_B, lrnArguments),
                in -> customRun("lrn", arrays(in), lrnDepth, NONE_B, lrnArguments),
                (in, out) -> FoldMagnitude.magnitudeOfResult(out)));

        // gru over T = 64 steps of a K = 256 contraction (nIn = nOut = 256). M is one scalar for every element.
        cases.add(new FoldCase(FoldUlp.Family.RECURRENCE, "gru", "gru", RECURRENCE_K, RECURRENCE_T, 2,
                (dtype, trial, base) -> named("x", operand(base, dtype, -1.0, 1.0, RECURRENCE_T, 4, RECURRENCE_K),
                        "hLast", operand(base + 1, dtype, -0.5, 0.5, 4, RECURRENCE_K),
                        "Wx", operand(base + 2, dtype, -0.1, 0.1, RECURRENCE_K, 3 * RECURRENCE_K),
                        "Wh", operand(base + 3, dtype, -0.1, 0.1, RECURRENCE_K, 3 * RECURRENCE_K),
                        "b", operand(base + 4, dtype, -0.1, 0.1, 3 * RECURRENCE_K)),
                (sd, p) -> customNode(sd, "gru", p, NONE_I, NONE_B, NONE_T),
                in -> customRun("gru", arrays(in), NONE_I, NONE_B, NONE_T),
                (in, out) -> {
                    // FoldMagnitude.recurrenceStep takes the weights as [gate rows, features].
                    final double step = FoldMagnitude.recurrenceStep(in.get("Wh").transpose(), in.get("Wx").transpose(),
                            in.get("x"), in.get("b"));
                    return Nd4j.zeros(DataType.DOUBLE, out.shape()).addi(step);
                }));
        return cases;
    }

    private static final List<FoldCase> CASES = buildCases();

    // ── the case switches ────────────────────────────────────────────────────────────────────────

    private boolean captured;
    private boolean previousHelpers;
    private boolean previousDsp;
    private String previousRule;

    /** Native's reference is computed with DSP and every helper off; a case switches on only what it measures. */
    @BeforeEach
    public void captureSwitches() {
        final Environment env = Nd4j.getEnvironment();
        previousHelpers = env.helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        previousRule = env.opHelperPriority();
        captured = true;
        env.allowHelpers(false);
        env.setOpHelperPriority("");
        InferenceSession.setDynamicShapePlanEnabled(false);
    }

    @AfterEach
    public void restoreSwitches() {
        if (!captured) return;
        final Environment env = Nd4j.getEnvironment();
        env.setOpHelperPriority(previousRule);
        env.allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        captured = false;
    }

    @Override
    public long getTimeoutMilliseconds() {
        return 3_600_000L;
    }

    // ── cases ────────────────────────────────────────────────────────────────────────────────────

    /**
     * One case per (backend, available lane, dtype, fold case). A JVM with no available lane gets one placeholder
     * case, which skips with that statement: a parameterized test with no case at all is a configuration error.
     */
    static Stream<Arguments> laneCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (Nd4jBackend backend : BACKENDS) {
            for (LaneUnderTest lane : LaneUnderTest.values()) {
                if (!lane.available()) continue;
                for (DataType dtype : DTYPES) {
                    for (FoldCase foldCase : CASES) cases.add(Arguments.of(backend, lane, dtype, foldCase));
                }
            }
        }
        if (cases.isEmpty()) cases.add(Arguments.of(null, null, DataType.FLOAT, CASES.get(0)));
        return cases.stream();
    }

    /**
     * One case per (backend, compiled-in helper engine the inventory states a fold order for, dtype, fold case); one
     * placeholder case when this artifact compiled in no such engine.
     */
    static Stream<Arguments> helperCases() {
        final Set<String> declared = FoldUlp.helperEngines(inventory());
        final List<String> engines = new ArrayList<>();
        for (String name : Nd4j.getEnvironment().compiledInHelperEngines().split(",")) {
            final String engine = name.trim();
            if (declared.contains(engine) && !engines.contains(engine)) engines.add(engine);
        }
        final List<Arguments> cases = new ArrayList<>();
        for (Nd4jBackend backend : BACKENDS) {
            for (String engine : engines) {
                for (DataType dtype : DTYPES) {
                    for (FoldCase foldCase : CASES) cases.add(Arguments.of(backend, engine, dtype, foldCase));
                }
            }
        }
        if (cases.isEmpty()) cases.add(Arguments.of(null, null, DataType.FLOAT, CASES.get(0)));
        return cases.stream();
    }

    // ── a compiled lane ──────────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{1} {2} {3}")
    @MethodSource("laneCases")
    public void measureLane(Nd4jBackend backend, LaneUnderTest lane, DataType dtype, FoldCase foldCase) {
        if (lane == null) {
            throw skipped("none", foldCase, dtype, "no lane of LaneUnderTest is available on this artifact");
        }
        final String engine = lane.coverageEngineName;
        final String cannotExecute = lane.executionRefusal();
        if (cannotExecute != null) throw skipped(engine, foldCase, dtype, cannotExecute);
        requireIndependentNative(engine, foldCase, dtype);
        if (!lane.takes(foldCase.row, dtype)) {
            throw skipped(engine, foldCase, dtype, "the lane does not take " + foldCase.row + " at " + dtype + ": "
                    + lane.coverageVerdict(foldCase.row, dtype) + " " + lane.coverageCause(foldCase.row, dtype));
        }
        requireCorpusLength(foldCase, dtype);

        final String context = engine + " " + foldCase.row + " " + dtype;
        final Corpus corpus = nativeCorpus(engine, foldCase, dtype);
        Runnable restoreEnvironment = () -> { };
        try {
            restoreEnvironment = lane.applyEnvironment();
            final Measurement measurement = new Measurement(engine, backend, dtype, foldCase);
            runLane(lane, corpus, measurement, context);
            publish(measurement);
        } finally {
            restoreEnvironment.run();
            corpus.close();
        }
    }

    /**
     * The corpus through {@code lane} under DSP. The plan's first call compiles it; trial 0 then runs under the
     * lane's coverage contract, which selects the lane and proves the output came from its compiled body; every later
     * trial is a call of the same plan accepted only once every segment's compiled lane executed during it.
     */
    private static void runLane(LaneUnderTest lane, Corpus corpus, Measurement measurement, String context) {
        final FoldCase foldCase = corpus.foldCase;
        InferenceSession.setDynamicShapePlanEnabled(true);
        // The lane takes the cell (the caller's lane.takes precondition): pinned EXCLUSIVE before the first, compiling call,
        // closed before the graph.
        try (SameDiff sd = graph(foldCase, corpus.dtype, corpus.inputs.get(0));
             LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, context)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(lane.mode);
            final int[] trial = {0};
            final Supplier<INDArray> call = () -> sd.output(corpus.inputs.get(trial[0]), "out").get("out").dup();
            try {
                call.get().close();
            } catch (RuntimeException failure) {
                throw pin.attributed(failure, null, context);
            }
            final DspHandle handle = sd.dsp();
            // A decline of the admitted cell is a defect, never a skip (fails here).
            lane.declineRoutingCause(foldCase.row, corpus.dtype, lane.selectForPlan(handle, context), context);
            lane.assertCoverageContract(sd, foldCase.row, corpus.dtype, call,
                    actual -> corpus.accept(measurement, 0, actual, context), context);
            for (int t = 1; t < foldCase.trials; t++) {
                trial[0] = t;
                final INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(), call,
                        context + " trial " + t);
                corpus.accept(measurement, t, actual, context);
            }
        }
    }

    // ── an eager vendor helper ───────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{1} {2} {3}")
    @MethodSource("helperCases")
    public void measureHelper(Nd4jBackend backend, String engine, DataType dtype, FoldCase foldCase) {
        if (engine == null) {
            throw skipped("none", foldCase, dtype, "this artifact compiled in no helper engine the table declares");
        }
        requireIndependentNative(engine, foldCase, dtype);
        requireCorpusLength(foldCase, dtype);

        final Environment env = Nd4j.getEnvironment();
        final String rule = "declarable/" + foldCase.row + "=" + engine;
        final Corpus corpus = nativeCorpus(engine, foldCase, dtype);
        try {
            env.allowHelpers(true);
            env.setOpHelperPriority(rule);
            // The exclusive rule fails closed when the engine cannot realize the call; that refusal is asked of the
            // plain call, so it never unwinds through the timing capture below (which leaves timing enabled when its
            // body throws).
            final INDArray first;
            try {
                first = foldCase.eager.run(corpus.inputs.get(0));
            } catch (RuntimeException failure) {
                final String refusal = ruleRefusal(failure, rule);
                if (refusal == null) throw failure;
                throw skipped(engine, foldCase, dtype, "the exclusive rule '" + rule + "' cannot realize this call: " + refusal);
            }
            final HelperEngineTiming.Row receipt = HelperEngineTiming.observe(foldCase.row,
                    () -> foldCase.eager.run(corpus.inputs.get(0)).close());
            if (!ranOn(receipt, engine)) {
                throw skipped(engine, foldCase, dtype, "no '" + engine + "' helper replaced the native body of "
                        + foldCase.row + ": " + receipt);
            }
            final String context = engine + " " + foldCase.row + " " + dtype;
            final Measurement measurement = new Measurement(engine, backend, dtype, foldCase);
            corpus.accept(measurement, 0, first, context);
            for (int t = 1; t < foldCase.trials; t++) {
                corpus.accept(measurement, t, foldCase.eager.run(corpus.inputs.get(t)), context);
            }
            publish(measurement);
        } finally {
            env.setOpHelperPriority("");
            env.allowHelpers(false);
            corpus.close();
        }
    }

    /** Whether the receipt records a helper of {@code engine} (the table's lower-case spelling) on the op. */
    private static boolean ranOn(HelperEngineTiming.Row receipt, String engine) {
        if (!receipt.helperRan()) return false;
        for (String label : receipt.engines) {
            if (label.equalsIgnoreCase(engine)) return true;
        }
        return false;
    }

    /**
     * The message of {@code failure} or of the first of its causes that carries the text of the routing rule that
     * declined the call (the routing refusal itself, not the wrapper above it); {@code null} when none names it.
     */
    private static String ruleRefusal(Throwable failure, String rule) {
        for (Throwable t = failure; t != null; t = t.getCause()) {
            if (t.getMessage() != null && t.getMessage().contains(rule)) return t.getMessage();
        }
        return null;
    }

    // ── preconditions of a measurement ───────────────────────────────────────────────────────────

    /** A native run in the TPU artifact is the lane itself; a figure measured against it would be zero by construction. */
    private static void requireIndependentNative(String engine, FoldCase foldCase, DataType dtype) {
        if (PjrtCpuOracle.activeArtifactHasNoNativeKernels()) {
            throw skipped(engine, foldCase, dtype, "a descriptor artifact (TPU, Vulkan) has no libnd4j CPU kernels, so a native run here "
                    + "compares the lane with itself; the native reference of this corpus comes from an nd4j-native JVM");
        }
    }

    /**
     * The case's fold length is the one the catalog states the family's worst-case ceiling at: the figures printed
     * for it are compared with that ceiling, so the two must agree (and for a recurrence, so must the step count).
     */
    private static void requireCorpusLength(FoldCase foldCase, DataType dtype) {
        final double[] corpus = FoldUlp.corpusPoint(foldCase.family, dtype, inventory());
        assertEquals((long) corpus[0], foldCase.fold, "the fold length of case " + foldCase + " must be the length "
                + "the catalog states FOLD_ULP_CEILING at for " + foldCase.family + "/" + dtype);
        if (foldCase.family == FoldUlp.Family.RECURRENCE) {
            assertEquals((long) corpus[1], foldCase.steps, "the step count of case " + foldCase + " must be the T "
                    + "the catalog states FOLD_ULP_CEILING at");
        }
    }

    private static TestAbortedException skipped(String engine, FoldCase foldCase, DataType dtype, String reason) {
        final String line = "FOLD_ULP_SKIPPED " + engine + " " + foldCase.family + " " + dtype + " " + foldCase + " "
                + reason;
        System.out.println(line);
        return new TestAbortedException(line);
    }

    // ── the corpus ───────────────────────────────────────────────────────────────────────────────

    private static SameDiff graph(FoldCase foldCase, DataType dtype, Map<String, INDArray> sample) {
        final SameDiff sd = SameDiff.create();
        final Map<String, SDVariable> placeholders = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> operand : sample.entrySet()) {
            placeholders.put(operand.getKey(), sd.placeHolder(operand.getKey(), dtype, operand.getValue().shape()));
        }
        foldCase.graph.build(sd, placeholders).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /**
     * The corpus of one case: native's result (helpers and DSP off, as the case is entered). A dtype native itself
     * cannot run the op at is not a measurement of any engine: the case skips with native's own refusal.
     */
    private static Corpus nativeCorpus(String engine, FoldCase foldCase, DataType dtype) {
        try {
            return new Corpus(foldCase, dtype);
        } catch (RuntimeException failure) {
            throw skipped(engine, foldCase, dtype, "native cannot run " + foldCase.row + " at " + dtype + ": "
                    + failure.getMessage());
        }
    }

    /**
     * The operands of every trial of one (case, dtype), native's result for each (eager, helpers and DSP off) and the
     * magnitude {@code M} of each result element.
     */
    private static final class Corpus {
        final FoldCase foldCase;
        final DataType dtype;
        final List<Map<String, INDArray>> inputs = new ArrayList<>();
        final List<double[]> nativeValues = new ArrayList<>();
        final List<double[]> magnitudes = new ArrayList<>();
        long[] outputShape;

        Corpus(FoldCase foldCase, DataType dtype) {
            this.foldCase = foldCase;
            this.dtype = dtype;
            for (int trial = 0; trial < foldCase.trials; trial++) {
                final Map<String, INDArray> trialInputs = foldCase.inputs.make(dtype, trial, foldCase.seed(trial, 0));
                inputs.add(trialInputs);
                final INDArray expected = foldCase.eager.run(trialInputs);
                assertEquals(dtype, expected.dataType(), "native's " + foldCase.row + " of " + dtype
                        + " operands returned " + expected.dataType());
                if (outputShape == null) outputShape = expected.shape();
                nativeValues.add(doubles(expected));
                final INDArray magnitude = foldCase.magnitude.magnitude(trialInputs, expected);
                magnitudes.add(doubles(magnitude));
                magnitude.close();
                expected.close();
            }
        }

        /** Adds the engine's output of {@code trial} to {@code measurement}, after checking it is a result of the op. */
        void accept(Measurement measurement, int trial, INDArray actual, String context) {
            assertEquals(dtype, actual.dataType(), context + ": the engine's output is not of its operands' dtype");
            assertArrayEquals(outputShape, actual.shape(),
                    context + ": the engine's output has another shape than native's");
            measurement.accept(trial, nativeValues.get(trial), doubles(actual), magnitudes.get(trial));
        }

        void close() {
            for (Map<String, INDArray> trialInputs : inputs) {
                for (INDArray operand : trialInputs.values()) operand.close();
            }
        }
    }

    // ── the measurement ──────────────────────────────────────────────────────────────────────────

    /** Everything one case measured against native for one (engine, case, dtype). */
    private static final class Measurement {
        final String engine;
        final String backend;
        final DataType dtype;
        final FoldCase foldCase;
        final double unit;
        long elements;
        long identical;
        long nonFinite;
        long nonFiniteDisagree;
        long unscaled;
        double max;
        String worstAt = "none";

        Measurement(String engine, Nd4jBackend backend, DataType dtype, FoldCase foldCase) {
            this.engine = engine;
            this.backend = backend == null ? "none" : backend.getClass().getSimpleName();
            this.dtype = dtype;
            this.foldCase = foldCase;
            this.unit = ContractionUlp.unit(dtype);
        }

        void accept(int trial, double[] expected, double[] actual, double[] magnitude) {
            assertEquals(expected.length, actual.length, engine + " " + dtype + " " + foldCase
                    + ": the engine's output and native's differ in element count");
            assertEquals(expected.length, magnitude.length, engine + " " + dtype + " " + foldCase
                    + ": the magnitude and native's output differ in element count");
            for (int i = 0; i < expected.length; i++) {
                elements++;
                final double n = expected[i];
                final double l = actual[i];
                if (!Double.isFinite(n) || !Double.isFinite(l)) {
                    nonFinite++;
                    if (Double.compare(n, l) != 0) nonFiniteDisagree++;
                    continue;
                }
                if (n == l) {
                    identical++;
                    continue;
                }
                final double m = magnitude[i];
                if (!(m > 0.0) || !Double.isFinite(m)) {
                    unscaled++;
                    continue;
                }
                final double ratio = Math.abs(n - l) / (unit * m);
                if (ratio > max) {
                    max = ratio;
                    worstAt = trial + ":" + i;
                }
            }
        }
    }

    // ── what the central table says, and what is printed ─────────────────────────────────────────

    private static volatile String inventory;

    /** The catalog inventory the declared facts are read from; one native call per JVM. */
    private static String inventory() {
        String report = inventory;
        if (report == null) {
            report = FoldUlp.inventoryReport();
            inventory = report;
        }
        return report;
    }

    private static String key(String engine, FoldUlp.Family family, DataType dtype) {
        return engine + " " + family + " " + dtype;
    }

    private static void publish(Measurement m) {
        final String report = inventory();
        final String declaredText = "order=" + FoldUlp.engineOrder(m.engine, report) + " native="
                + FoldUlp.nativeOrder(report) + " owesBits="
                + FoldUlp.oweBits(m.engine, m.foldCase.family, m.dtype, report);
        System.out.println("FOLD_ULP_MAXTHREADS maxThreads=" + Nd4j.getEnvironment().maxThreads());
        System.out.println("FOLD_ULP_CASE engine=" + m.engine + " family=" + m.foldCase.family + " dtype=" + m.dtype
                + " case=" + m.foldCase + " backend=" + m.backend + " n=" + m.foldCase.fold + " steps="
                + m.foldCase.steps + " trials=" + m.foldCase.trials + " elements=" + m.elements + " identical="
                + m.identical + " nonFinite=" + m.nonFinite + " nonFiniteDisagree=" + m.nonFiniteDisagree
                + " unscaled=" + m.unscaled + " worst=" + m.worstAt + " ceiling="
                + FoldUlp.ceilingUlp(m.foldCase.family, m.dtype, report) + " " + declaredText);
        System.out.println(MEASURED + " " + m.engine + " " + m.foldCase.family + " " + m.dtype + " " + m.max);
        MAXIMA.merge(key(m.engine, m.foldCase.family, m.dtype), new double[] {m.max, 1},
                (a, b) -> new double[] {Math.max(a[0], b[0]), a[1] + b[1]});
    }

    /** The largest figure of each (engine, family, dtype) this run measured. */
    @AfterAll
    public static void publishMeasuredMaxima() {
        for (Map.Entry<String, double[]> entry : new TreeMap<>(MAXIMA).entrySet()) {
            System.out.println("FOLD_ULP_MEASURED_MAX " + entry.getKey() + " " + entry.getValue()[0] + " cases="
                    + (long) entry.getValue()[1]);
        }
    }
}
