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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.audio.PreEmphasis;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Lane parity for {@code pre_emphasis} at every input rank the op accepts, through the oracle-vs-lane
 * template {@link CrossMergeLaneParityTest} uses: one native eager run with helpers disabled per
 * {@code OpContext} is the oracle, each cell then runs DSP with the lane forced, bit-exact against the
 * oracle, and is held to the lane's live {@code COVERAGE} verdict for the row
 * ({@link LaneUnderTest#assertCoverageContract}). The catalog is the only admission authority: no
 * lane or rank list is kept here.
 *
 * <p>The row's body reads the sample axis (the last axis, whatever the rank) through
 * {@code ExprOp::OUTPUT_COORD(-1)} and the previous sample through
 * {@code ExprOp::INPUT_SHIFTED(0, -1)}: sample 0 of each row is copied, sample i is
 * {@code x[i] - T(coefficient) * x[i - 1]} with the product and the difference each rounded to the
 * storage type. The cells cover:
 * <ul>
 *   <li>rank 1, 2 and 3 (one signal, a batch of signals, a batch of batches), each over a prime
 *       sample count, at FLOAT, DOUBLE, HALF and BFLOAT16;</li>
 *   <li>the default coefficient (0.97, which HALF and BFLOAT16 round) and non-default ones (0.5 and
 *       -1.25, a negative one included);</li>
 *   <li>sample 0 and the sample sample 0 would wrap to ({@code INPUT_SHIFTED} at offset -1 reads
 *       index {@code extent - 1} there, which the select never takes): NaN at sample 0, -0.0 at both
 *       (an unselected {@code x[0] - c * x[n - 1]} would turn -0.0 into +0.0), +Infinity at both (it
 *       would turn it into NaN), and NaN only at the wrapped sample (a mask built by arithmetic would
 *       carry it into sample 0);</li>
 *   <li>a closed-form probe of the negative offset: values every storage type holds exactly, so the
 *       oracle itself is held to {@code x[i] - 0.5 * x[i - 1]} and a lane that reads the next sample,
 *       or loses the sign of the offset, cannot match; the probe runs at rank 1, 2 and 3 and over rows
 *       of one and of two samples, where the sample axis' extent is the modulus of the shifted read.</li>
 * </ul>
 */
class PreEmphasisLastAxisLaneParityTest {

    private static final long SEED = 20261119L;

    /** Every lane the enum names: a lane the active backend does not load skips through its own
     *  assumption, and one whose verdict declines the row is held to that decline. */
    private static final LaneUnderTest[] LANES = LaneUnderTest.values();

    /** pre_emphasis is SD_FLOAT_TYPES-templated (helpers/cpu/audio.cpp's preEmphasis). */
    private static final DataType[] DTYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16
    };

    /** Rank 1, 2 and 3 over a prime sample count: no axis is degenerate, and no fold or tile
     *  boundary lines up with a row boundary. */
    private static final long[][] SHAPES = {{17}, {3, 17}, {2, 3, 17}};

    /** The row's own default coefficient (the op reads T_ARG(0) when it is given, else 0.97). */
    private static final double DEFAULT_COEFFICIENT = 0.97;

    /**
     * What sample 0 and the sample it would wrap to hold in every row of the signal, and the
     * coefficient the cell runs at.
     */
    private enum Edge {
        /** Sample 0 is NaN: the copy keeps it, and sample 1 reads it as its previous sample. */
        NAN_FIRST(0.5, Double.NaN, 3.0),
        /** Sample 0 and the wrapped sample are -0.0: the copy keeps the sign, {@code -0.0 - c * -0.0} would not. */
        NEGATIVE_ZERO_FIRST(-1.25, -0.0, -0.0),
        /** Sample 0 and the wrapped sample are +Infinity: the copy keeps it, {@code inf - c * inf} would be NaN. */
        INFINITY_FIRST(DEFAULT_COEFFICIENT, Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY),
        /** Only the wrapped sample is NaN: sample 0 is still the plain copy of a finite value. */
        NAN_WRAP(DEFAULT_COEFFICIENT, 2.5, Double.NaN);

        final double coefficient;
        final double first;
        final double wrapped;

        Edge(double coefficient, double first, double wrapped) {
            this.coefficient = coefficient;
            this.first = first;
            this.wrapped = wrapped;
        }
    }

    // ==================================================================
    // Shared helpers
    // ==================================================================

    /** Native ground truth via a real eager execution with helpers disabled through a scoped
     *  {@link OpContext} (never the global helpers toggle: other tests in this JVM must not
     *  observe it). */
    private static void nativeEagerExec(DynamicCustomOp op, INDArray... outputs) {
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(outputs);
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            Nd4j.exec(op, ctx);
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new RuntimeException("native eager execution failed", e);
        }
    }

    /** Values widened to double and compared bit for bit (every NaN equals every NaN, -0.0 differs
     *  from +0.0 by its raw bits): bit-exact against the native helpers-off run, never a tolerance. */
    private static void assertBitExact(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype mismatch");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape mismatch");
        double[] ed = expected.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        double[] ad = actual.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        for (int i = 0; i < ed.length; i++) {
            assertSameDouble(ed[i], ad[i], context + ": element " + i);
        }
    }

    private static void assertSameDouble(double expected, double actual, String context) {
        boolean bothNaN = Double.isNaN(expected) && Double.isNaN(actual);
        boolean sameBits = Double.doubleToLongBits(expected) == Double.doubleToLongBits(actual);
        assertTrue(bothNaN || sameBits, context + ": expected=" + expected + " (bits="
                + Double.doubleToLongBits(expected) + ") actual=" + actual + " (bits="
                + Double.doubleToLongBits(actual) + ")");
    }

    private static long rowsOf(long[] shape) {
        long rows = 1;
        for (int d = 0; d < shape.length - 1; d++) rows *= shape[d];
        return rows;
    }

    /** A signal of {@code shape} whose every row has {@code edge}'s values at its first and its last
     *  sample and finite values of mixed sign (multiples of 1/64, so none is an accident of one
     *  storage type's rounding) in between, stored at {@code dtype}. */
    private static INDArray buildSignal(DataType dtype, long[] shape, Edge edge) {
        final int samples = (int) shape[shape.length - 1];
        final int rows = (int) rowsOf(shape);
        double[] values = new double[rows * samples];
        Random random = new Random(SEED + shape.length);
        for (int i = 0; i < values.length; i++) {
            values[i] = (random.nextInt(2001) - 1000) / 64.0;
        }
        for (int row = 0; row < rows; row++) {
            values[row * samples] = edge.first;
            values[row * samples + samples - 1] = edge.wrapped;
        }
        return Nd4j.createFromArray(values).reshape(shape).castTo(dtype);
    }

    /** The oracle must itself hold the contract the lanes are compared against: sample 0 of every row
     *  is the input's sample 0, bit for bit. */
    private static void assertFirstSampleIsACopy(INDArray input, INDArray output, long[] shape, String context) {
        double[] in = input.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        double[] out = output.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        final int samples = (int) shape[shape.length - 1];
        for (int first = 0; first < in.length; first += samples) {
            assertSameDouble(in[first], out[first], context + ": sample 0 of the row at flat index " + first);
        }
    }

    /**
     * Forces {@code lane}, runs the graph twice (replay stability), asserts bit-exact parity with the
     * native oracle, then holds the plan to the lane's live coverage verdict for the row at
     * {@code dtype}, with the in-lane result bit-exact against the oracle as well.
     */
    private static void assertLaneMatchesNative(LaneUnderTest lane, DataType dtype, INDArray signal,
                                                double coefficient, INDArray expected, String context) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | lane.proofDiagnosticCategories())) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            SDVariable input = sd.var("signal", signal);
            SDVariable out = new PreEmphasis(sd, input, coefficient).outputVariable();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Runnable restoreEnv = lane.applyEnvironment();
            // Pinned before the first, compiling call, by the verdict the contract holds the lane to.
            LaneUnderTest.LanePin pin = lane.pinForVerdict(sd, "pre_emphasis", dtype, context);
            try {
                if (lane.declineFailsClosed("pre_emphasis", dtype)) {
                    // A complete-lowering lane (ADR-0201 7.1) cannot run the declined row native: it fails closed.
                    lane.assertDeclineFailsClosed(sd, () -> sd.output(Collections.emptyMap(), out.name()),
                            "pre_emphasis", dtype, "pre_emphasis", context);
                    return;
                }
                for (int run = 0; run < 2; run++) {
                    Map<String, INDArray> result;
                    try {
                        result = sd.output(Collections.emptyMap(), out.name());
                    } catch (RuntimeException failure) {
                        throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey("pre_emphasis"), context);
                    }
                    assertBitExact(expected, result.get(out.name()), context + ":run=" + run);
                }
                lane.assertCoverageContract(sd, "pre_emphasis", dtype,
                        () -> sd.output(Collections.emptyMap(), out.name()).get(out.name()),
                        inLane -> assertBitExact(expected, inLane, context + ":inLane"), context);
            } finally {
                pin.close();
                restoreEnv.run();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ==================================================================
    // lane x rank x dtype x edge
    // ==================================================================

    static Stream<Arguments> matrixCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (int rank = 1; rank <= SHAPES.length; rank++) {
                for (DataType dtype : DTYPES) {
                    for (Edge edge : Edge.values()) {
                        out.add(Arguments.of(lane, rank, dtype, edge));
                    }
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-pre_emphasis-rank{1}-{2}-{3}")
    @MethodSource("matrixCases")
    void testPreEmphasisLaneMatrix(LaneUnderTest lane, int rank, DataType dtype, Edge edge) {
        lane.requireRunnable();
        long[] shape = SHAPES[rank - 1];
        INDArray signal = buildSignal(dtype, shape, edge);

        INDArray expected = Nd4j.create(dtype, shape);
        nativeEagerExec(new PreEmphasis(signal, edge.coefficient), expected);

        String context = lane + ":pre_emphasis:rank" + rank + ":" + dtype + ":" + edge + ":c=" + edge.coefficient;
        assertFirstSampleIsACopy(signal, expected, shape, context + ":native");
        assertLaneMatchesNative(lane, dtype, signal, edge.coefficient, expected, context);
    }

    // ==================================================================
    // The negative offset, against closed-form values
    // ==================================================================

    /** One row of samples every storage type holds exactly, and so does each {@code x[i] - 0.5 * x[i - 1]}
     *  built from them (a power-of-two coefficient, differences of at most seven significant bits). */
    private static final double[] PROBE_ROW = {4, 8, 2, 1, 16, 0.5, 32, 6};

    private static final double PROBE_COEFFICIENT = 0.5;

    private static final long[][] PROBE_SHAPES = {{8}, {2, 8}, {2, 2, 8}};

    /** Rows of one and of two samples: the sample axis' extent is the modulus of the shifted read and the
     *  divisor of the coordinate, so the degenerate extents get their own cells. */
    private static final long[][] SHORT_ROW_SHAPES = {{5, 1}, {3, 2}};

    static Stream<Arguments> negativeOffsetCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (int rank = 1; rank <= PROBE_SHAPES.length; rank++) {
                for (DataType dtype : DTYPES) {
                    out.add(Arguments.of(lane, rank, dtype));
                }
            }
        }
        return out.stream();
    }

    static Stream<Arguments> shortRowCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (int shape = 0; shape < SHORT_ROW_SHAPES.length; shape++) {
                for (DataType dtype : DTYPES) {
                    out.add(Arguments.of(lane, shape, dtype));
                }
            }
        }
        return out.stream();
    }

    /**
     * Row r of the probe holds {@link #PROBE_ROW} rotated by r, so the rows differ and a lane that reads
     * across a row boundary, reads the successor, or drops the sign of the offset produces other values
     * than {@code x[i] - 0.5 * x[i - 1]} (sample 0 stays the copy). The native oracle is held to that
     * closed form first, then the lane to the oracle.
     */
    private static void assertClosedFormProbe(LaneUnderTest lane, DataType dtype, long[] shape, String context) {
        final int samples = (int) shape[shape.length - 1];
        final int rows = (int) rowsOf(shape);

        double[] input = new double[rows * samples];
        double[] closedForm = new double[rows * samples];
        for (int row = 0; row < rows; row++) {
            for (int i = 0; i < samples; i++) {
                input[row * samples + i] = PROBE_ROW[(i + row) % PROBE_ROW.length];
            }
            closedForm[row * samples] = input[row * samples];
            for (int i = 1; i < samples; i++) {
                closedForm[row * samples + i] =
                        input[row * samples + i] - PROBE_COEFFICIENT * input[row * samples + i - 1];
            }
        }
        INDArray signal = Nd4j.createFromArray(input).reshape(shape).castTo(dtype);

        INDArray expected = Nd4j.create(dtype, shape);
        nativeEagerExec(new PreEmphasis(signal, PROBE_COEFFICIENT), expected);

        assertArrayEquals(closedForm, expected.dup('c').castTo(DataType.DOUBLE).data().asDouble(),
                context + ":native closed form");
        assertLaneMatchesNative(lane, dtype, signal, PROBE_COEFFICIENT, expected, context);
    }

    /**
     * {@code ExprOp::INPUT_SHIFTED} at offset -1 reads each sample's predecessor, at every rank.
     */
    @ParameterizedTest(name = "{0}-pre_emphasis-negative-offset-rank{1}-{2}")
    @MethodSource("negativeOffsetCases")
    void testNegativeOffsetReadsThePreviousSample(LaneUnderTest lane, int rank, DataType dtype) {
        lane.requireRunnable();
        assertClosedFormProbe(lane, dtype, PROBE_SHAPES[rank - 1],
                lane + ":pre_emphasis:negative-offset:rank" + rank + ":" + dtype);
    }

    /**
     * Rows of one sample are the plain copy (the shifted read wraps onto the sample itself and sample 0
     * never takes it); rows of two samples read sample 0 for sample 1 and wrap sample 0 onto sample 1.
     */
    @ParameterizedTest(name = "{0}-pre_emphasis-short-rows-shape{1}-{2}")
    @MethodSource("shortRowCases")
    void testShortRowsReadThePreviousSample(LaneUnderTest lane, int shape, DataType dtype) {
        lane.requireRunnable();
        assertClosedFormProbe(lane, dtype, SHORT_ROW_SHAPES[shape],
                lane + ":pre_emphasis:short-rows:shape" + shape + ":" + dtype);
    }
}
