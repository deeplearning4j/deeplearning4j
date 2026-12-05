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

import org.junit.jupiter.api.TestReporter;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.IntFunction;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane-vs-native parity of the transcendental rows through the ONE central ULP declaration
 * ({@link TranscendentalUlp}, {@code TranscendentalUlpBounds.h}, ADR-0179), on the lanes an nd4j-native
 * artifact runs: the MLX lane (its CPU device class) and cpu_mlir.
 *
 * <p>Parity against native is bit-exact except for a transcendental the lane evaluates with its target's own
 * library, which may differ by the ULP bound declared per (evaluator, op, output dtype). This class states no
 * bound: for each (lane, dtype, row) it reads whether the live catalog declares a share for the row on the
 * lane's engine and compares the lane's output with native's through the one comparator that share belongs to
 * ({@link KernelCatalogComparison#assertWithinDeclaredEngineBound}); a row with no declared share is held to
 * {@link TranscendentalUlp#assertWithin} at zero ULP, which is the bit-exact rule with NaN, infinity and signed
 * zero exact. The lanes of this artifact register the EXACT evaluator (MLX's CPU device class composes its
 * transcendentals from the shared bodies native's libm leaf matches; cpu_mlir calls the process libm), so every
 * cell here is bit-exact -- the same comparison a lane declaring a vendor evaluator is held to, with its bound
 * read from the catalog instead of zero. The largest observed distance of a cell that does carry a declared
 * bound is published beside it, so a default figure is replaced by a measurement and never a guess.
 *
 * <p>The non-transcendental rows (arithmetic, comparisons-free unary maps, extrema) are swept the same way and
 * must be bit-exact: the declaration names no op outside the transcendental class, so no lane gets an allowance
 * for them whatever its evaluator.
 */
@Isolated("Changes the process-wide DSP/helper switches and diagnostics")
class TranscendentalLaneUlpParityTest {

    private static final int ROWS = 4;
    private static final int COLS = 250;
    private static final int ITERATIONS = 2;
    private static final int REPLAYS = 2;

    private static final DataType[] DTYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final LaneUnderTest[] LANES = {LaneUnderTest.MLX, LaneUnderTest.CPU_MLIR};

    /** The rows of {@link LaneOp} that are the ruling's transcendentals. */
    private static final LaneOp[] TRANSCENDENTAL = {LaneOp.EXP, LaneOp.LOG, LaneOp.LOG1P, LaneOp.SQRT, LaneOp.TANH,
            LaneOp.SIN, LaneOp.COS, LaneOp.ERF, LaneOp.ERFC, LaneOp.POW, LaneOp.ATAN2};

    /** Rows that depend on no transcendental: bit-exact on every lane. */
    private static final LaneOp[] NON_TRANSCENDENTAL = {LaneOp.ADD, LaneOp.SUBTRACT, LaneOp.MULTIPLY, LaneOp.DIVIDE,
            LaneOp.MAXIMUM, LaneOp.MINIMUM, LaneOp.ABS, LaneOp.NEG, LaneOp.SQUARE};

    /** Edge values kept in double so each target dtype's own overflow, underflow and rounding boundary is hit. */
    private static final double[] EDGES = {
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -2.5, 2.0, 3.0,
            88.0, -88.0, 88.5, -88.5, 89.0, -104.0, 710.0, -745.0,
            1e-30, -1e-30, 1.1754944e-38, 1e-40, -1e-42,
            65504.0, -65504.0, 65520.0, 1e6, -1e6, 3e38, -3e38,
            Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN,
            0.1, -0.7, 20.0, -20.0, 7.0, -9.0, 3.1415927, 1.5707964, 6.0, -6.0};

    private static Stream<Arguments> cells(LaneOp[] ops) {
        final List<Arguments> cells = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : DTYPES)
                for (LaneOp op : ops) cells.add(Arguments.of(lane, dtype, op));
        return cells.stream();
    }

    static Stream<Arguments> transcendentalCells() {
        return cells(TRANSCENDENTAL);
    }

    static Stream<Arguments> nonTranscendentalCells() {
        return cells(NON_TRANSCENDENTAL);
    }

    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("transcendentalCells")
    void transcendentalRowIsWithinItsDeclaredBound(LaneUnderTest lane, DataType dtype, LaneOp op,
                                                   TestReporter reporter) {
        parity(lane, dtype, op, true, reporter);
    }

    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("nonTranscendentalCells")
    void nonTranscendentalRowStaysBitExact(LaneUnderTest lane, DataType dtype, LaneOp op, TestReporter reporter) {
        parity(lane, dtype, op, false, reporter);
    }

    private static void parity(LaneUnderTest lane, DataType dtype, LaneOp op, boolean transcendental,
                               TestReporter reporter) {
        lane.requireRunnable();
        final String context = lane + "/" + dtype + "/" + op;
        final String report = TranscendentalUlp.inventoryReport();
        final String engine = lane.coverageEngineName;

        // The central declaration decides the class: this row depends on a declared transcendental or it does not.
        assertEquals(transcendental,
                TranscendentalUlp.declaredOps(report).contains(op.name().toLowerCase(Locale.ROOT)),
                context + ": the row's op is in the declared transcendental class exactly when it is a transcendental");
        final TranscendentalUlp.RowBound share = TranscendentalUlp.rowBound(op.spec, engine, dtype, report);
        final String evaluator = TranscendentalUlp.evaluatorOf(engine, report);
        reporter.publishEntry("evaluator", context + ": " + evaluator);
        if (!transcendental || "EXACT".equals(evaluator)) {
            assertNull(share, context + ": a row that is not a vendor-evaluated transcendental has no declared share");
        }

        final List<INDArray> xs = new ArrayList<>();
        final List<INDArray> ys = new ArrayList<>();
        final List<INDArray> expected = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            xs.add(operand(dtype, iteration, 0));
            ys.add(op.arity == 2 ? operand(dtype, iteration, 1) : null);
            expected.add(nativeOutput(dtype, op, xs.get(iteration), ys.get(iteration)));
        }
        // A call the lane does not take runs the native op (ADR-0168): there is nothing to prove for it.
        final String verdict = lane.coverageVerdict(op.spec, dtype);
        assumeTrue("CENTRAL_TYPED_ADMISSION".equals(verdict),
                context + ": the lane does not take this call (" + verdict + ")");

        final boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        final Runnable restore = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.ALL)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            buildGraph(sd, dtype, op);
            sd.setGraphExecutionMode(lane.mode);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                final Map<String, INDArray> feed = inputs(xs.get(iteration), ys.get(iteration));
                final Supplier<INDArray> call = () -> sd.output(feed, "out").get("out");
                final INDArray actual = iteration == 0 ? lane.executeInLane(sd, call, context) : call.get();
                compare(lane, op, context + " iteration=" + iteration, xs.get(iteration), ys.get(iteration),
                        expected.get(iteration), actual, reporter);
                if (iteration == 0) {
                    lane.assertEmittedInLane(sd.dsp(), sd.getVariableOutputOp("out").opName(),
                            DspDiagnostics.getJsonReport(), context);
                    for (int replay = 0; replay < REPLAYS; replay++) {
                        compare(lane, op, context + " replay=" + replay, xs.get(iteration), ys.get(iteration),
                                expected.get(iteration), call.get(), reporter);
                    }
                }
            }
        } finally {
            restore.run();
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    /**
     * The lane's output against native's through the one declaration: the share the catalog declares for the row on
     * this lane's engine when it has one, else zero ULP (bit-exact; NaN, infinity and signed zero exact in both).
     */
    private static void compare(LaneUnderTest lane, LaneOp op, String context, INDArray x, INDArray y,
                                INDArray expected, INDArray actual, TestReporter reporter) {
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        final double[] xv = x.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] yv = y == null ? null : y.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final IntFunction<String> operands = i -> " x=" + xv[i] + (yv == null ? "" : " y=" + yv[i]);
        if (KernelCatalogComparison.assertWithinDeclaredEngineBound(lane.coverageEngineName,
                Collections.singletonList(op.spec), context, expected, actual)) {
            final TranscendentalUlp.Result observed = TranscendentalUlp.compare(context, expected, actual,
                    Double.POSITIVE_INFINITY, operands);
            reporter.publishEntry("observed-ulp", context + ": inside the declared bound, largest observed "
                    + observed.maxObservedUlp + " ULP");
            return;
        }
        TranscendentalUlp.assertWithin(context, expected, actual, 0.0, operands);
    }

    /** Native's own result: the eager graph with DSP and vendor helpers off, the oracle every lane is held to. */
    private static INDArray nativeOutput(DataType dtype, LaneOp op, INDArray x, INDArray y) {
        final Environment env = Nd4j.getEnvironment();
        final boolean helpers = env.helpersAllowed();
        final boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff reference = SameDiff.create()) {
            buildGraph(reference, dtype, op);
            return reference.output(inputs(x, y), "out").get("out").dup();
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    private static void buildGraph(SameDiff sd, DataType dtype, LaneOp op) {
        final SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
        // The op reads a value its own segment produced, not a bare placeholder: multiplying by 1.0 is an identity
        // for every finite, infinite and NaN value at these dtypes and keeps the sign of zero.
        final SDVariable fed = x.mul(1.0);
        final SDVariable y = op.arity == 2 ? sd.placeHolder("y", dtype, ROWS, COLS) : null;
        op.graph.build(sd, fed, y).rename("out");
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> inputs(INDArray x, INDArray y) {
        final Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        if (y != null) placeholders.put("y", y);
        return placeholders;
    }

    /** A deterministic sweep over several magnitudes and both signs, with the edge catalog laid over its head. */
    private static INDArray operand(DataType dtype, int iteration, int operand) {
        final int n = ROWS * COLS;
        final double[] linearRange = {1.0, 6.0, 30.0, 120.0};
        final double[] values = new double[n];
        for (int i = 0; i < n; i++) {
            final int step = (i * (37 + 16 * operand) + iteration * (13 + 16 * operand)) % 1009;
            final double t = step / 1009.0;
            switch (i % 3) {
                case 0:
                    values[i] = (t * 2.0 - 1.0) * linearRange[(iteration + operand) % linearRange.length];
                    break;
                case 1:
                    values[i] = ((i / 3 + iteration + operand) % 2 == 0 ? 1.0 : -1.0) * Math.pow(10.0, t * 12.0 - 6.0);
                    break;
                default:
                    values[i] = ((i * 7 + iteration * 3 + operand * 5) % 41 - 20) * 0.25;
                    break;
            }
        }
        for (int e = 0; e < EDGES.length; e++) values[e] = EDGES[(e + operand * 3) % EDGES.length];
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(dtype);
    }
}
