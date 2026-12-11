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

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.TritonLegacyClipByValueParityTest.LegacyClipByValueTransform;
import org.eclipse.deeplearning4j.nd4j.linalg.mixed.HelperEngineTiming;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByValue;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * clipbyvalue's ADR-0194 BOUND_WORDS (libnd4j clip_bound_words.h) on the compiled lanes, bit for bit
 * against eager.
 *
 * <p>The bounds are runtime operands, not literals: per bound, a value word v (what native returns:
 * {@code T(b)}, saturated for integer T) and a compare word c, exact in T ({@code c_hi = floor_T(b)},
 * {@code c_lo = ceil_T(b)}; a DOUBLE bound is its own compare word). Native evaluates
 * {@code x > c_hi ? v_hi : x < c_lo ? v_lo : x}. So one compiled artifact serves every bound pair, and
 * the segment emission identity (the key the shared-artifact caches use) folds the bound tArgs to
 * their ordinals: two plans that differ only in bounds lower to one key. The lowering boundary
 * records that key as the COMPILE receipt {@code SEGMENT_EMISSION_IDENTITY}.
 *
 * <p>Every result is compared with eager bit for bit. Rows whose answer clip_bound_words.h pins on
 * its own (signed zeros at underflowing bounds, saturated integer bounds, exact integer compares
 * above 2^53) also check eager against that value.
 */
@Tag("dsp")
class ClipByValueBoundWordsLaneParityTest {

    private static final String CLIP_OP = "ClipByValue";
    private static final long TWO_53 = 1L << 53;
    private static final long TWO_62 = 1L << 62;
    private static final Pattern IDENTITY = Pattern.compile(
            "SEGMENT_EMISSION_IDENTITY backend=([^\"\\\\]*?) slots=\\[(\\d+)-(\\d+)\\] identity=(0x[0-9a-f]{16})");

    /**
     * Every compiling lane. Each backend run (nd4j-cuda-12.9, nd4j-native, nd4j-vulkan, ...) executes the lanes it
     * carries; a lane the active artifact does not build skips with its reason ({@link #requireLaneBuilt}). A lane
     * that is built and declines a row fails: the user ruling admits every row on every lane, and ruling 6 (tArg
     * bounds stay out of the segment identity) holds for every compiling lane.
     */
    static Stream<LaneUnderTest> lanes() {
        return Stream.of(LaneUnderTest.values());
    }

    /** Skips, naming the lane and backend, when the active artifact does not build {@code lane} as an executable lane. */
    private static void requireLaneBuilt(LaneUnderTest lane) {
        lane.requireRunnable();
        String refusal = lane.executionRefusal();
        assumeTrue(refusal == null, "lane not built: " + refusal);
    }

    // ─── Rows ───────────────────────────────────────────────────────────────────

    /** One tArg-bound row: storage, bounds, input and, where clip_bound_words.h pins it, the expected output. */
    static final class Row {
        final String name;
        final DataType dtype;
        final double lo;
        final double hi;
        final double[] x;
        final long[] xl;
        final double[] expected;
        final long[] expectedl;

        private Row(String name, DataType dtype, double lo, double hi, double[] x, long[] xl, double[] expected,
                    long[] expectedl) {
            this.name = name;
            this.dtype = dtype;
            this.lo = lo;
            this.hi = hi;
            this.x = x;
            this.xl = xl;
            this.expected = expected;
            this.expectedl = expectedl;
        }

        static Row floating(String name, DataType dtype, double lo, double hi, double[] x, double[] expected) {
            return new Row(name, dtype, lo, hi, x, null, expected, null);
        }

        static Row integral(String name, DataType dtype, double lo, double hi, long[] x, long[] expected) {
            return new Row(name, dtype, lo, hi, null, x, null, expected);
        }

        boolean isIntegral() {
            return xl != null;
        }

        INDArray input() {
            INDArray values = isIntegral() ? Nd4j.createFromArray(xl) : Nd4j.createFromArray(x);
            return values.dataType() == dtype ? values : values.castTo(dtype);
        }

        INDArray expectedArray() {
            if (isIntegral()) {
                INDArray values = Nd4j.createFromArray(expectedl);
                return values.dataType() == dtype ? values : values.castTo(dtype);
            }
            if (expected == null) return null;
            INDArray values = Nd4j.createFromArray(expected);
            return values.dataType() == dtype ? values : values.castTo(dtype);
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static double[] gapInputs(double lo, double hi, DataType dtype) {
        // The bound itself, the T neighbours around T(bound), signed zeros, NaN and both infinities.
        List<Double> values = new ArrayList<>();
        for (double b : new double[]{lo, hi}) {
            if (dtype == DataType.DOUBLE) {
                values.add(b);
                values.add(Math.nextDown(b));
                values.add(Math.nextUp(b));
            } else {
                float f = (float) b;
                values.add((double) f);
                values.add((double) Math.nextDown(f));
                values.add((double) Math.nextUp(f));
            }
        }
        values.add(-0.0);
        values.add(0.0);
        values.add(Double.NaN);
        values.add(Double.POSITIVE_INFINITY);
        values.add(Double.NEGATIVE_INFINITY);
        double[] out = new double[values.size()];
        for (int i = 0; i < out.length; i++) out[i] = values.get(i);
        return out;
    }

    static Stream<Row> rows() {
        return Stream.of(
                // Bounds between T values: the compare uses floor_T/ceil_T, the store T(b).
                Row.floating("float_gap", DataType.FLOAT, -0.1, 0.3, gapInputs(-0.1, 0.3, DataType.FLOAT), null),
                Row.floating("half_gap", DataType.HALF, -0.1, 0.3, gapInputs(-0.1, 0.3, DataType.HALF), null),
                Row.floating("bfloat16_gap", DataType.BFLOAT16, -0.1, 0.3,
                        gapInputs(-0.1, 0.3, DataType.BFLOAT16), null),
                Row.floating("double_gap", DataType.DOUBLE, -0.1, 0.3, gapInputs(-0.1, 0.3, DataType.DOUBLE), null),
                // HALF b_hi = -1e-10: v_hi = -0, c_hi = -2^-24, so +0 and -0 both exceed c_hi and become -0.
                Row.floating("half_hi_neg_1e-10_at_pos_zero", DataType.HALF, -1.0, -1e-10,
                        new double[]{0.0, -0.0, -0.0009765625, 5.0},
                        new double[]{-0.0, -0.0, -0.0009765625, -0.0}),
                // HALF b_lo = +1e-10: v_lo = +0, c_lo = 2^-24, so -0 and +0 are below c_lo and become +0.
                Row.floating("half_lo_pos_1e-10_at_neg_zero", DataType.HALF, 1e-10, 1.0,
                        new double[]{-0.0, 0.0, 0.5, -3.0},
                        new double[]{0.0, 0.0, 0.5, 0.0}),
                // Controls: a zero bound is its own compare word; +0 > -0 is false, -0 < +0 is false.
                Row.floating("half_hi_neg_zero_control", DataType.HALF, -1.0, -0.0,
                        new double[]{0.0, -0.0, 3.0},
                        new double[]{0.0, -0.0, -0.0}),
                Row.floating("half_lo_pos_zero_control", DataType.HALF, 0.0, 1.0,
                        new double[]{-0.0, 0.0, -2.0},
                        new double[]{-0.0, 0.0, 0.0}),
                // FLOAT b_hi = -1e-46 underflows: v_hi = -0, c_hi = -Float.MIN_VALUE.
                Row.floating("float_hi_neg_1e-46", DataType.FLOAT, -1.0, -1e-46,
                        new double[]{0.0, -0.0, 2.0},
                        new double[]{-0.0, -0.0, -0.0}),
                // -1e-330 underflows to -0.0 when parsed at runtime: a DOUBLE bound is its own compare word.
                // (As a source literal it is a compile error, JLS 3.10.2: a nonzero literal that rounds to zero.)
                Row.floating("double_hi_neg_1e-330", DataType.DOUBLE, -1.0, Double.parseDouble("-1e-330"),
                        new double[]{0.0, -0.0, 2.0},
                        new double[]{0.0, -0.0, -0.0}),
                // Integer T: v = sat(trunc b), c_hi = sat(floor b), c_lo = sat(ceil b), compared exactly in T.
                Row.integral("int8_bounds_beyond_range", DataType.INT8, -1000, 1000,
                        new long[]{-128, 127, 0}, new long[]{-128, 127, 0}),
                Row.integral("int8_bounds_above_range", DataType.INT8, 200, 300,
                        new long[]{-128, 0, 127}, new long[]{127, 127, 127}),
                Row.integral("int8_bounds_below_range", DataType.INT8, -300, -200,
                        new long[]{-128, 0, 127}, new long[]{-128, -128, -128}),
                Row.integral("int8_fractional_bounds", DataType.INT8, -2.5, 3.5,
                        new long[]{-3, -2, 3, 4}, new long[]{-2, -2, 3, 3}),
                Row.integral("uint8_bounds_below_range", DataType.UINT8, -5, -1,
                        new long[]{0, 1, 255}, new long[]{0, 0, 0}),
                Row.integral("uint8_bounds_above_range", DataType.UINT8, 300, 400,
                        new long[]{0, 255}, new long[]{255, 255}),
                Row.integral("int32_bounds_beyond_range", DataType.INT32, -3e9, 3e9,
                        new long[]{Integer.MIN_VALUE, Integer.MAX_VALUE, 0},
                        new long[]{Integer.MIN_VALUE, Integer.MAX_VALUE, 0}),
                Row.integral("int32_bounds_above_range", DataType.INT32, 3e9, 4e9,
                        new long[]{Integer.MIN_VALUE, 0, Integer.MAX_VALUE},
                        new long[]{Integer.MAX_VALUE, Integer.MAX_VALUE, Integer.MAX_VALUE}),
                // Above 2^53 a double compare would round x onto the bound; the compare is exact in T.
                Row.integral("int64_bounds_at_2^53", DataType.INT64, -(double) TWO_53, (double) TWO_53,
                        new long[]{TWO_53 + 1, -TWO_53 - 1, TWO_53, TWO_53 - 1, 0, Long.MAX_VALUE, Long.MIN_VALUE},
                        new long[]{TWO_53, -TWO_53, TWO_53, TWO_53 - 1, 0, TWO_53, -TWO_53}),
                Row.integral("int64_bounds_at_2^62", DataType.INT64, -(double) TWO_62, (double) TWO_62,
                        new long[]{TWO_62 + 1, -TWO_62 - 1, TWO_62 - 1},
                        new long[]{TWO_62, -TWO_62, TWO_62 - 1}),
                // +-2^63 saturate to INT64's range: nothing is clipped.
                Row.integral("int64_bounds_at_2^63", DataType.INT64, -0x1p63, 0x1p63,
                        new long[]{Long.MIN_VALUE, Long.MAX_VALUE, 0},
                        new long[]{Long.MIN_VALUE, Long.MAX_VALUE, 0}),
                Row.integral("int64_bounds_beyond_range", DataType.INT64, -1e19, 1e19,
                        new long[]{Long.MIN_VALUE, Long.MAX_VALUE, 0},
                        new long[]{Long.MIN_VALUE, Long.MAX_VALUE, 0}),
                Row.integral("uint64_bounds_below_range", DataType.UINT64, -5, -1,
                        new long[]{0, 1, 5}, new long[]{0, 0, 0}));
    }

    static Stream<Arguments> laneRows() {
        List<Arguments> out = new ArrayList<>();
        lanes().forEach(lane -> rows().forEach(row -> out.add(Arguments.of(lane, row))));
        return out.stream();
    }

    // ─── Lane execution ─────────────────────────────────────────────────────────

    /** A lane's result and the SEGMENT_EMISSION_IDENTITY receipts its plan's lowering recorded. */
    static final class LaneRun {
        final INDArray result;
        final Set<String> identities;

        LaneRun(INDArray result, Set<String> identities) {
            this.result = result;
            this.identities = identities;
        }
    }

    /**
     * Builds the graph with {@code build}, forces it down {@code lane} ({@link LaneUnderTest#executeInLane}: a
     * forced mode, or the plan's backend priority and per-segment pins for an AUTO-tagged lane, with any decline
     * failing the case) and returns the lane's own output. {@code auditOp} names the op the lane's segment audit
     * must carry; null for a graph whose op the audit names differently (the legacy transform) or that fusion folds
     * (an epilogue), where the lane must still own a compiled segment.
     *
     * <p>Diagnostics are this test's own: the scope adds COMPILE (the SEGMENT_EMISSION_IDENTITY receipt) and the
     * lane's proof categories to the native mask and restores the previous mask and level when it closes; the ring
     * records at every level. The receipts are read from the ring through {@link DspDiagnostics#getJsonReport()}
     * (native dspDiagGetJsonReport, which drains every ring event with its message), never from stdout and never
     * from a -D property the batch would have to pass.
     */
    private static LaneRun runInLane(LaneUnderTest lane, Function<SameDiff, SDVariable> build,
                                     Map<String, INDArray> feeds, String auditOp, String context) {
        requireLaneBuilt(lane);
        Runnable restoreEnvironment = lane.applyEnvironment();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope ignored =
                     DspDiagnostics.scope(DspDiagnostics.COMPILE | lane.proofDiagnosticCategories())) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            SDVariable out = build.apply(sd);
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(lane.mode);
            INDArray result = lane.executeInLane(sd,
                    () -> sd.output(feeds, out.name()).get(out.name()).dup(), context);
            DspHandle handle = sd.dsp();
            if (auditOp != null) {
                lane.assertOpSegmentCompiledByLane(handle, auditOp, context);
            } else {
                boolean owned = false;
                StringBuilder backends = new StringBuilder();
                for (int i = 0; i < handle.numSegments(); i++) {
                    String backend = handle.segmentCompiledBackend(i);
                    backends.append(i).append('=').append(backend).append("; ");
                    owned |= lane.ownsCompiledSegment(backend);
                }
                assertTrue(owned, context + ": no segment was compiled by lane " + lane + ". Segments: " + backends);
            }
            Set<String> identities = new LinkedHashSet<>();
            Matcher m = IDENTITY.matcher(DspDiagnostics.getJsonReport());
            while (m.find()) identities.add(m.group(1) + " [" + m.group(2) + "-" + m.group(3) + "] " + m.group(4));
            return new LaneRun(result, identities);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnvironment.run();
        }
    }

    /** neg(neg(x)): a bit-preserving element-wise producer, so the clip is a member of a fused range. */
    private static SDVariable producer(SameDiff sd, String name, DataType dtype, long... shape) {
        SDVariable x = sd.placeHolder(name, dtype, shape);
        return sd.math().neg(name + "_neg1", sd.math().neg(name + "_neg0", x));
    }

    // ─── Comparison ─────────────────────────────────────────────────────────────

    /** Raw-bit equality: every non-NaN element's bits (signed zeros distinct), NaN against NaN. */
    static void assertSameBits(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        if (expected.dataType().isFPType()) {
            // HALF/BFLOAT16/FLOAT widen to DOUBLE exactly, keeping the sign of zero.
            double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
            double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
            for (int i = 0; i < e.length; i++) {
                if (Double.isNaN(e[i])) {
                    assertTrue(Double.isNaN(a[i]), context + ": element " + i + " expected NaN, got " + a[i]);
                } else {
                    assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]),
                            context + ": element " + i + " expected " + e[i] + ", got " + a[i]);
                }
            }
        } else {
            long[] e = expected.dup('c').data().asLong();
            long[] a = actual.dup('c').data().asLong();
            assertArrayEquals(e, a, context);
        }
    }

    private static INDArray eagerClip(INDArray x, double lo, double hi) {
        boolean prevHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            return Nd4j.exec(new ClipByValue(x, lo, hi))[0];
        } finally {
            Nd4j.getEnvironment().allowHelpers(prevHelpers);
        }
    }

    private static INDArray eagerLegacyClip(INDArray x, double lo, double hi) {
        boolean prevHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            return Nd4j.exec(new LegacyClipByValueTransform(x, x.ulike(), lo, hi));
        } finally {
            Nd4j.getEnvironment().allowHelpers(prevHelpers);
        }
    }

    // ─── Tests ──────────────────────────────────────────────────────────────────

    /**
     * Two plans that differ only in their tArg bounds lower to ONE segment emission identity (ruling 6:
     * the identity folds the bound tArgs to their ordinals), and both are bit-exact. The plans run
     * A, B, A so a shared artifact that captured the first plan's bounds would fail B, and one
     * recompiled for B would fail the second A.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("lanes")
    void twoBoundPairsShareOneSegmentKey(LaneUnderTest lane) {
        final double[][] bounds = {{-0.5, 0.75}, {-0.25, 1.5}, {-0.5, 0.75}};
        INDArray x = Nd4j.createFromArray(gapInputs(-0.5, 1.5, DataType.FLOAT)).castTo(DataType.FLOAT);
        long[] shape = x.shape();
        List<Set<String>> identities = new ArrayList<>();
        for (int plan = 0; plan < bounds.length; plan++) {
            final double lo = bounds[plan][0];
            final double hi = bounds[plan][1];
            String context = lane + "/plan" + plan + "/[" + lo + ", " + hi + "]";
            LaneRun run = runInLane(lane,
                    sd -> new ClipByValue(sd, producer(sd, "x", DataType.FLOAT, shape), lo, hi).outputVariable(),
                    Collections.singletonMap("x", x), CLIP_OP, context);
            assertSameBits(eagerClip(x, lo, hi), run.result, context + ": lane vs eager");
            assertFalse(run.identities.isEmpty(), context + ": the lowering recorded no SEGMENT_EMISSION_IDENTITY");
            identities.add(run.identities);
        }
        assertEquals(identities.get(0), identities.get(1),
                lane + ": plans differing only in tArg bounds lowered to different segment emission identities");
        assertEquals(identities.get(0), identities.get(2), lane + ": the identity of a repeated plan changed");
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("laneRows")
    void tArgRowsMatchEager(LaneUnderTest lane, Row row) {
        requireLaneBuilt(lane);
        assumeFalse("DECLINE".equals(lane.coverageVerdict("clipbyvalue", row.dtype)),
                lane + " census declines clipbyvalue at " + row.dtype);
        INDArray x = row.input();
        INDArray pinned = row.expectedArray();
        long[] shape = x.shape();

        // clipbyvalue: bound words from clip_bound_words.h.
        String context = lane + "/" + row + "/clipbyvalue";
        INDArray eager = eagerClip(x, row.lo, row.hi);
        if (pinned != null) assertSameBits(pinned, eager, context + ": eager vs clip_bound_words.h");
        LaneRun run = runInLane(lane,
                sd -> new ClipByValue(sd, producer(sd, "x", row.dtype, shape), row.lo, row.hi).outputVariable(),
                Collections.singletonMap("x", x), CLIP_OP, context);
        assertSameBits(eager, run.result, context + ": lane vs eager");

        // Legacy TRANSFORM_SAME ClipByValue: bounds narrowed to T (saturated for integer T), compared in T.
        // For integer T that is the same answer as the bound words.
        String legacyContext = lane + "/" + row + "/legacy";
        INDArray legacyEager = eagerLegacyClip(x, row.lo, row.hi);
        if (row.isIntegral()) assertSameBits(pinned, legacyEager, legacyContext + ": eager vs saturated bounds");
        LaneRun legacyRun = runInLane(lane,
                sd -> new LegacyClipByValueTransform(sd, producer(sd, "x", row.dtype, shape), row.lo, row.hi)
                        .outputVariable(),
                Collections.singletonMap("x", x), null, legacyContext);
        assertSameBits(legacyEager, legacyRun.result, legacyContext + ": lane vs eager");
    }

    /**
     * Tensor bounds: a bound held in T is read as T (its own compare word), so HALF x with a FLOAT bound tensor
     * b_hi = -1e-10f reads -0 and keeps x = +0 (+0 > -0 is false). The compiled body storage-rounds the bound
     * before comparing. An integer T with a floating bound uses the exact doubles rule: INT64 around 2^53.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("lanes")
    void tensorBoundRowsMatchEager(LaneUnderTest lane) {
        INDArray halfX = Nd4j.createFromArray(0.0, -0.0, -0.5, 3.0).castTo(DataType.HALF);
        INDArray halfLo = Nd4j.createFromArray(new float[]{-1.0f});
        INDArray halfHi = Nd4j.createFromArray(new float[]{-1e-10f});
        INDArray halfPinned = Nd4j.createFromArray(0.0, -0.0, -0.5, -0.0).castTo(DataType.HALF);
        tensorRow(lane, "half_x_float_bound_tensor_neg_1e-10", halfX, halfLo, halfHi, halfPinned);

        INDArray longX = Nd4j.createFromArray(new long[]{TWO_53 + 1, -TWO_53 - 1, TWO_53 - 1, 0});
        INDArray longLo = Nd4j.createFromArray(new double[]{-(double) TWO_53});
        INDArray longHi = Nd4j.createFromArray(new double[]{(double) TWO_53});
        INDArray longPinned = Nd4j.createFromArray(new long[]{TWO_53, -TWO_53, TWO_53 - 1, 0});
        tensorRow(lane, "int64_x_double_bound_tensor_2^53", longX, longLo, longHi, longPinned);
    }

    private static void tensorRow(LaneUnderTest lane, String name, INDArray x, INDArray lo, INDArray hi,
                                  INDArray pinned) {
        requireLaneBuilt(lane);
        if ("DECLINE".equals(lane.coverageVerdict("clipbyvalue", x.dataType()))
                || "DECLINE".equals(lane.coverageVerdict("clipbyvalue", lo.dataType()))
                || "DECLINE".equals(lane.coverageVerdict("clipbyvalue", hi.dataType()))) {
            return;
        }
        String context = lane + "/" + name;
        INDArray eager;
        boolean prevHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            eager = Nd4j.exec(new ClipByValue(x, lo, hi))[0];
        } finally {
            Nd4j.getEnvironment().allowHelpers(prevHelpers);
        }
        assertSameBits(pinned, eager, context + ": eager vs clip_bound_words.h");
        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("x", x);
        feeds.put("lo", lo);
        feeds.put("hi", hi);
        LaneRun run = runInLane(lane, sd -> {
            SDVariable p = producer(sd, "x", x.dataType(), x.shape());
            SDVariable loPh = sd.placeHolder("lo", lo.dataType(), lo.shape());
            SDVariable hiPh = sd.placeHolder("hi", hi.dataType(), hi.shape());
            return new ClipByValue(sd, p, loPh, hiPh).outputVariable();
        }, feeds, CLIP_OP, context);
        assertSameBits(eager, run.result, context + ": lane vs eager");
    }

    /** Two tArg clips in one range: each member binds its own bound words (range-wide runtime operands). */
    @ParameterizedTest(name = "{0}")
    @MethodSource("lanes")
    void chainedClipsMatchEager(LaneUnderTest lane) {
        INDArray x = Nd4j.createFromArray(gapInputs(-0.5, 0.75, DataType.FLOAT)).castTo(DataType.FLOAT);
        long[] shape = x.shape();
        String context = lane + "/producer_clip_clip";
        INDArray eager = eagerClip(eagerClip(x, -0.5, 0.75), -0.25, 0.5);
        LaneRun run = runInLane(lane, sd -> {
            SDVariable first = new ClipByValue(sd, producer(sd, "x", DataType.FLOAT, shape), -0.5, 0.75)
                    .outputVariable();
            return new ClipByValue(sd, first, -0.25, 0.5).outputVariable();
        }, Collections.singletonMap("x", x), CLIP_OP, context);
        assertSameBits(eager, run.result, context + ": lane vs eager");
    }

    /**
     * matmul followed by a tArg clip (the epilogue form). Integer-valued FLOAT operands keep every partial sum
     * exact, so the comparison stays bit for bit whatever order a lane accumulates in.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("lanes")
    void matmulClipEpilogueMatchesEager(LaneUnderTest lane) {
        INDArray a = Nd4j.linspace(-8, 7, 32, DataType.FLOAT).reshape(4, 8);
        INDArray w = Nd4j.linspace(-3, 4, 32, DataType.FLOAT).reshape(8, 4);
        a = a.castTo(DataType.INT32).castTo(DataType.FLOAT);
        w = w.castTo(DataType.INT32).castTo(DataType.FLOAT);
        final double lo = -3.5;
        final double hi = 7.25;
        String context = lane + "/matmul_clip";
        INDArray eager = eagerClip(a.mmul(w), lo, hi);
        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("a", a);
        feeds.put("w", w);
        LaneRun run = runInLane(lane, sd -> {
            SDVariable aPh = sd.placeHolder("a", DataType.FLOAT, 4, 8);
            SDVariable wPh = sd.placeHolder("w", DataType.FLOAT, 8, 4);
            return new ClipByValue(sd, aPh.mmul(wPh), lo, hi).outputVariable();
        }, feeds, null, context);
        assertSameBits(eager, run.result, context + ": lane vs eager");
    }

    /**
     * The vendor CLAMP ceiling is the T-rounded value word, never the raw double: cuDNN/MIOpen keep the
     * coefficient as float for 16-bit compute, so a raw b = (T midpoint) + 2^-40 would round to float onto the
     * midpoint and then tie to even, the other way. Lower bound 0, as CLIPPED_RELU requires.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16"})
    void cudnnClampCeilingIsTheValueWord(DataType dtype) {
        assumeTrue(!Nd4j.getEnvironment().isCPU()
                        && Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_CUDNN"),
                "needs the CUDA backend with HAVE_CUDNN");
        // T's spacing just above 1: 2^-10 (HALF), 2^-7 (BFLOAT16). b sits 2^-40 above the midpoint
        // 1 + spacing/2, so round_T(b) = 1 + spacing while round_T(round_float(b)) = 1.
        final double spacing = dtype == DataType.HALF ? 0x1p-10 : 0x1p-7;
        final double b = 1.0 + spacing / 2 + 0x1p-40;
        final double ceiling = 1.0 + spacing;
        INDArray x = Nd4j.createFromArray(2.0, 1.5, ceiling, 1.0, 0.5, -0.0, 0.0, -1.0).castTo(dtype);
        INDArray pinned = Nd4j.createFromArray(ceiling, ceiling, ceiling, 1.0, 0.5, 0.0, 0.0, 0.0).castTo(dtype);
        String context = "cudnn/" + dtype;

        INDArray nativeResult = withHelpers(false, () -> eagerClip(x, 0.0, b));
        assertSameBits(pinned, nativeResult, context + ": native vs clip_bound_words.h");
        final INDArray[] vendor = new INDArray[1];
        boolean ran = HelperEngineTiming.helperRanOn(CLIP_OP, HelperEngineTiming.CUDA,
                () -> vendor[0] = withHelpers(true, () -> eagerClip(x, 0.0, b)));
        assertTrue(ran, context + ": the cuDNN delegation did not execute clipbyvalue");
        assertSameBits(nativeResult, vendor[0], context + ": vendor vs native");
    }

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }
}
