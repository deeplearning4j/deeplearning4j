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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Min;
import org.nd4j.linalg.api.ops.impl.reduce.same.Prod;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Bit-exact parity of integer- and BOOL-accumulator REDUCTION rows through the Vulkan SIMT lane
 * ({@code VulkanOpLowerings.cpp}'s {@code VulkanSimtLane::fillConst} / {@code
 * VulkanSimtLane::comparePick} / {@code vulkanReduceLaneTypes}) against the eager native reference
 * on the same (Vulkan) backend, modeled directly on {@code CpuMlirIntegerReductionParityTest} (the
 * integer sweep/overflow/extremes/ties matrix) and {@code KernelReduceBoolAndAggregateParityTest}'s
 * BOOL same-mode REDUCTION coverage, with the lane-attribution step swapped for the Vulkan
 * compilation audit instead of an MLIR CPU JIT segment-backend override.
 *
 * <p>This class covers {@code vulkanReduceLaneTypes} admitting an integer or BOOL
 * accumulator (per {@code ReduceContract.h}'s {@code describeReduceContractCore}, which never
 * declines an integer or BOOL {@code accumulatorType} for a value monoid) while binding
 * {@code lane.integral} / {@code lane.computeInt} / {@code lane.computeSigned} on the {@code
 * VulkanSimtLane}. Without that binding, {@code VulkanSimtLane::fillConst} would throw (or silently
 * fall through a float-only identity path) and {@code VulkanSimtPrimitives::comparePick} would
 * always compare with signed predicates (sgt/slt) regardless of the accumulator's true signedness,
 * so an UNSIGNED ARGMAX/ARGMIN or MAX/MIN reduction could silently misorder near the top of its
 * unsigned range. {@code VulkanSimtLane::fillConst} binds the exact accumulator type {@code
 * describeReduceContractCore} reports (never a guess): {@code BOOL} binds an unsigned 8-bit
 * integral lane, every other integer {@code DataType} binds through the existing {@code
 * kernelExprIntegerComputeType} helper (the same one {@code vulkanMapLaneTypes} already uses for
 * MAP-row integer casts), and {@code comparePick} reads {@code simtInner().computeSigned} to choose
 * {@code ugt}/{@code ult} (unsigned) or {@code sgt}/{@code slt} (signed) instead of hardcoding the
 * signed predicate.
 *
 * <p>{@code NormContract.h}'s {@code accumulatorType} is always {@code FLOAT32} or {@code DOUBLE}
 * (never integer or BOOL) for every NORM row, so {@code vulkanNormLaneTypes} never needing an
 * integral branch is correct behavior, not a second instance of this bug -- there is
 * no NORM analog of the cases below.
 *
 * <p>Ground truth for the two integer-identity edge cases this class stresses (identical reasoning
 * to {@code CpuMlirIntegerReductionParityTest}, restated here because the corresponding code lives
 * in a different file): a naive {@code -infinityOrMax<X>()} identity is wrong for integer X ({@code
 * ops.h:2489-2499}), so MAX's identity is the true signed/unsigned minimum and MIN's identity is the
 * true signed/unsigned maximum -- the exact two bit patterns {@code VulkanSimtLane::fillConst}'s
 * integral branch computes via {@code kernelspec::kspecIntegerConstant}, mirroring Triton's
 * {@code tokenFill}.
 *
 * <p>Every case first proves bit-exactness against this backend's own eager (DSP-disabled,
 * platform-helpers-disabled) reference across at least 3 repeated {@code sd.output()} calls on the
 * SAME compiled plan (steady-state replay, not just the warm-up call), independent of which backend
 * the DSP plan resolves a given row/dtype to. Separately (best-effort, tracked across all cases of
 * a run, exactly like {@code CpuMlirIntegerReductionParityTest#everyIntegerReductionRowLaneRan}),
 * each row must have compiled on the Vulkan lane for at least one dtype in the whole matrix -- a
 * row that always fell back to native/Functional execution for every dtype would be a real coverage
 * gap (the device-capability gate added to {@code validateKernelExprReduceOp} legitimately declines
 * a specific too-narrow dtype on a GPU lacking the matching storage feature, so completeness is
 * checked per-row across the whole dtype matrix, never per-dtype).
 *
 * <pre>
 *   cd platform-tests &amp;&amp;
 *     /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan -Dbackend.artifactId=nd4j-vulkan \
 *       -Dtest=VulkanIntegerBoolReductionParityTest \
 *       2&gt;&amp;1 | tee /tmp/vulkan-int-bool-reduce.log
 * </pre>
 */
@DisplayName("Vulkan SIMT integer/bool-accumulator REDUCTION lane parity")
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
class VulkanIntegerBoolReductionParityTest {

    /** At least 3 {@code sd.output()} calls per case: the first settles warm-up/compile/capture,
     *  the rest prove the SAME compiled plan replays bit-exactly in steady state. */
    private static final int VULKAN_STEPS = 3;

    /** Rows that compiled on the Vulkan lane for at least one dtype/scenario of this run. */
    private static final Set<Op> VULKAN_RAN_OPS = ConcurrentHashMap.newKeySet();
    private static final Set<BoolOp> VULKAN_RAN_BOOL_OPS = ConcurrentHashMap.newKeySet();

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    /**
     * True only when {@code opUnderTest}'s compilation audit shows {@code wasCompiled=true} on a
     * segment whose compiled backend name contains {@code backendSubstring} -- the same audit shape
     * {@code RecurrentScanLaneParityTest#assertVulkanExecution}/{@code assertTritonExecution} use,
     * factored so it can be recorded as a non-fatal, best-effort signal per case instead of an
     * immediate per-case assertion (a specific dtype legitimately declining Vulkan admission via the
     * device-capability gate is not itself a failure).
     */
    private static boolean ranOnBackend(DspHandle handle, String opUnderTest, String backendSubstring) {
        if (handle == null || !handle.isCompiled()) return false;
        Pattern auditEntry = Pattern.compile(
                "\"opName\":\"" + Pattern.quote(opUnderTest) + "\",\"wasCompiled\":(true|false)");
        for (int i = 0; i < handle.numSegments(); i++) {
            String backend = handle.segmentCompiledBackend(i);
            if (backend == null || !backend.contains(backendSubstring)) continue;
            String audit = handle.segmentCompilationAudit(i);
            Matcher matcher = auditEntry.matcher(audit == null ? "" : audit);
            while (matcher.find()) {
                if (Boolean.parseBoolean(matcher.group(1))) return true;
            }
        }
        return false;
    }

    // ═══════════════════════ integer-accumulator REDUCTION (sweep/overflow/extremes/ties) ═══════

    /** Every integer storage dtype a native reduction accepts: 4 signed widths, 4 unsigned. */
    private static final DataType[] INT_DTYPES = {
            DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64
    };

    private static final long[] SWEEP_SHAPE = {2, 3, 5};
    private static final long[] SWEEP_FULL_AXES = {0, 1, 2};
    private static final long[] SWEEP_PARTIAL_AXES = {1};

    private static final int SUM_OVERFLOW_LEN = 10;
    private static final int PROD_OVERFLOW_LEN = 70;

    enum Op { SUM, PROD, MAX, MIN, ARGMAX, ARGMIN }

    private static boolean isIndexOp(Op op) {
        return op == Op.ARGMAX || op == Op.ARGMIN;
    }

    private static SDVariable apply(Op op, SDVariable x, boolean keepDims, long... axes) {
        switch (op) {
            case SUM: return x.sum("out", keepDims, axes);
            case PROD: return x.prod("out", keepDims, axes);
            case MAX: return x.max("out", keepDims, axes);
            case MIN: return x.min("out", keepDims, axes);
            case ARGMAX: return x.argmax("out", keepDims, axes);
            case ARGMIN: return x.argmin("out", keepDims, axes);
            default: throw new IllegalArgumentException("unhandled op " + op);
        }
    }

    /** The native row name the Vulkan compilation audit attributes a segment's op entry to --
     *  must match {@code KernelSpec::name} for each of these rows exactly. */
    private static String rowName(Op op) {
        switch (op) {
            case SUM: return "reduce_sum";
            case PROD: return "reduce_prod";
            case MAX: return "reduce_max";
            case MIN: return "reduce_min";
            case ARGMAX: return "argmax";
            case ARGMIN: return "argmin";
            default: throw new IllegalArgumentException("unhandled op " + op);
        }
    }

    // ───────────────────────── dtype bit-pattern helpers ─────────────────────────

    private static boolean isUnsigned(DataType dt) {
        return dt == DataType.UINT8 || dt == DataType.UINT16 || dt == DataType.UINT32 || dt == DataType.UINT64;
    }

    private static int bitsOf(DataType dt) {
        if (dt == DataType.INT8 || dt == DataType.UINT8) return 8;
        if (dt == DataType.INT16 || dt == DataType.UINT16) return 16;
        if (dt == DataType.INT32 || dt == DataType.UINT32) return 32;
        if (dt == DataType.INT64 || dt == DataType.UINT64) return 64;
        throw new IllegalArgumentException("not an integer storage type: " + dt);
    }

    /** The exact bit pattern (held in a Java long) of dt's minimum representable value: 0 for
     *  unsigned, the true signed minimum otherwise. */
    private static long minValueBits(DataType dt) {
        if (isUnsigned(dt)) return 0L;
        int bits = bitsOf(dt);
        return bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1));
    }

    /** The exact bit pattern of dt's maximum representable value. UINT64's max has no positive
     *  Java long representation; {@code -1L} IS that bit pattern (all ones), not a sentinel. */
    private static long maxValueBits(DataType dt) {
        int bits = bitsOf(dt);
        if (isUnsigned(dt)) return bits == 64 ? -1L : (1L << bits) - 1L;
        return bits == 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1L;
    }

    /** Builds an INDArray of dtype dt and the given shape from raw bit patterns (each held in a
     *  Java long): widens to LONG, reshapes, then narrows with {@code castTo} (narrowing-cast
     *  truncation is the same two's-complement operation regardless of the source value's sign). */
    private static INDArray fromBits(DataType dt, long[] bits, long... shape) {
        INDArray flat = Nd4j.createFromArray(bits.clone());
        try {
            INDArray shaped = flat.reshape(shape);
            return dt == DataType.LONG ? shaped.dup() : shaped.castTo(dt);
        } finally {
            flat.close();
        }
    }

    // ───────────────────────── scenario data builders ─────────────────────────

    /** General mixed-magnitude coverage: every 4th element pinned near the type's true minimum,
     *  every 4th near its true maximum, interleaved with small always-in-range mixed-sign and
     *  ascending runs. */
    private static long[] sweepData(DataType dt, long seed) {
        long min = minValueBits(dt);
        long max = maxValueBits(dt);
        long[] data = new long[30];
        for (int i = 0; i < data.length; i++) {
            switch (i % 4) {
                case 0: data[i] = min + (i % 7); break;
                case 1: data[i] = max - (i % 7); break;
                case 2: data[i] = (i * 13 + seed) % 97 - 48; break;
                default: data[i] = i; break;
            }
        }
        return data;
    }

    /** dt's true maximum repeated: summed, this overflows (wraps) for every width. */
    private static long[] overflowSumData(DataType dt, int length) {
        long[] data = new long[length];
        Arrays.fill(data, maxValueBits(dt));
        return data;
    }

    /** Shape {2, rowLength}: row 0 is dt's true maximum repeated (positive wrap), row 1 is dt's
     *  true minimum repeated (the opposite wrap direction). */
    private static long[] overflowSumAxisData(DataType dt, int rowLength) {
        long[] data = new long[2 * rowLength];
        long max = maxValueBits(dt);
        long min = minValueBits(dt);
        for (int i = 0; i < rowLength; i++) data[i] = max;
        for (int i = 0; i < rowLength; i++) data[rowLength + i] = min;
        return data;
    }

    /** length repeats of 2: the running product overflows (wraps) for every width at 2^length. */
    private static long[] overflowProdData(int length) {
        long[] data = new long[length];
        Arrays.fill(data, 2L);
        return data;
    }

    /** Shape {2, rowLength}: row 0 is repeated 2s, row 1 is repeated 3s. */
    private static long[] overflowProdAxisData(int rowLength) {
        long[] data = new long[2 * rowLength];
        for (int i = 0; i < rowLength; i++) data[i] = 2L;
        for (int i = 0; i < rowLength; i++) data[rowLength + i] = 3L;
        return data;
    }

    /** Shape {2, 4}: dt's true minimum at flat index 0 (unique), dt's true maximum at flat index
     *  6 (unique); every other element is a small, distinct, in-range value. */
    private static long[] extremesData(DataType dt) {
        long min = minValueBits(dt);
        long max = maxValueBits(dt);
        return new long[] {min, 1L, 2L, 3L, 4L, 5L, max, 6L};
    }

    /** dt's true maximum at flat indices 0, 2 and 4 of a 6-element array: ARGMAX must settle on
     *  the first occurrence, index 0. */
    private static long[] tiesArgmaxData(DataType dt) {
        long max = maxValueBits(dt);
        return new long[] {max, 1L, max, 2L, max, 3L};
    }

    /** dt's true minimum at flat indices 1, 3 and 5 of a 6-element array: ARGMIN must settle on
     *  the first occurrence, index 1. */
    private static long[] tiesArgminData(DataType dt) {
        long min = minValueBits(dt);
        return new long[] {1L, min, 2L, min, 3L, min};
    }

    // ───────────────────────── case catalog ─────────────────────────

    static final class Case {
        final Op op;
        final DataType dtype;
        final String scenario;
        final long[] shape;
        final long[] axes;
        final boolean keepDims;
        final long[] data;
        /** Non-null only when this case's output is a single element whose value this class can
         *  independently hand-verify (the tie and unique-extreme index cases). */
        final Long expectedIndex;

        Case(Op op, DataType dtype, String scenario, long[] shape, long[] axes, boolean keepDims, long[] data,
             Long expectedIndex) {
            this.op = op;
            this.dtype = dtype;
            this.scenario = scenario;
            this.shape = shape;
            this.axes = axes;
            this.keepDims = keepDims;
            this.data = data;
            this.expectedIndex = expectedIndex;
        }

        @Override
        public String toString() {
            return dtype + "_" + op + "_" + scenario + "_axes" + Arrays.toString(axes)
                    + (keepDims ? "_keepDims" : "");
        }
    }

    static Stream<Case> allCases() {
        List<Case> cases = new ArrayList<>();
        for (DataType dt : INT_DTYPES) {
            for (Op op : Op.values()) {
                long[] sweep = sweepData(dt, dt.ordinal() * 97L + op.ordinal());
                cases.add(new Case(op, dt, "sweep", SWEEP_SHAPE, SWEEP_FULL_AXES, false, sweep, null));
                cases.add(new Case(op, dt, "sweep", SWEEP_SHAPE, SWEEP_PARTIAL_AXES, true, sweep, null));

                if (op == Op.SUM) {
                    cases.add(new Case(op, dt, "overflow", new long[] {SUM_OVERFLOW_LEN}, new long[] {0}, false,
                            overflowSumData(dt, SUM_OVERFLOW_LEN), null));
                    cases.add(new Case(op, dt, "overflow", new long[] {2, SUM_OVERFLOW_LEN}, new long[] {1}, true,
                            overflowSumAxisData(dt, SUM_OVERFLOW_LEN), null));
                }
                if (op == Op.PROD) {
                    cases.add(new Case(op, dt, "overflow", new long[] {PROD_OVERFLOW_LEN}, new long[] {0}, false,
                            overflowProdData(PROD_OVERFLOW_LEN), null));
                    cases.add(new Case(op, dt, "overflow", new long[] {2, PROD_OVERFLOW_LEN}, new long[] {1}, true,
                            overflowProdAxisData(PROD_OVERFLOW_LEN), null));
                }
                if (op == Op.MAX || op == Op.MIN || op == Op.ARGMAX || op == Op.ARGMIN) {
                    long[] extremes = extremesData(dt);
                    Long expectedIdx = op == Op.ARGMAX ? Long.valueOf(6L) : op == Op.ARGMIN ? Long.valueOf(0L) : null;
                    cases.add(new Case(op, dt, "extremes", new long[] {2, 4}, new long[] {0, 1}, false, extremes,
                            expectedIdx));
                    cases.add(new Case(op, dt, "extremes", new long[] {2, 4}, new long[] {1}, true, extremes, null));
                }
                if (op == Op.ARGMAX) {
                    long[] ties = tiesArgmaxData(dt);
                    cases.add(new Case(op, dt, "ties", new long[] {6}, new long[] {0}, false, ties, 0L));
                    cases.add(new Case(op, dt, "ties", new long[] {6}, new long[] {0}, true, ties, 0L));
                }
                if (op == Op.ARGMIN) {
                    long[] ties = tiesArgminData(dt);
                    cases.add(new Case(op, dt, "ties", new long[] {6}, new long[] {0}, false, ties, 1L));
                    cases.add(new Case(op, dt, "ties", new long[] {6}, new long[] {0}, true, ties, 1L));
                }
            }
        }
        return cases.stream();
    }

    /**
     * Eager, no-DSP reference with platform helpers disabled (this backend's own ground truth):
     * the plain op-by-op path, never a second DSP execution mode.
     */
    private static INDArray nativeReference(Case c, INDArray input) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            SDVariable x = reference.placeHolder("x", c.dtype, c.shape);
            apply(c.op, x, c.keepDims, c.axes);
            reference.setOutputs("out");
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", input);
            return reference.output(placeholders, "out").get("out").dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("allCases")
    @Order(1)
    void integerReductionIsVulkanBitExact(Case c) {
        assumeTrue(isVulkanBackend(), "Vulkan integer/bool reduction parity targets an active Vulkan backend");

        INDArray input = fromBits(c.dtype, c.data, c.shape);
        try {
            INDArray expected = nativeReference(c, input);
            try {
                DataType expectedDtype = isIndexOp(c.op) ? DataType.INT64 : c.dtype;
                assertEquals(expectedDtype, expected.dataType(), c + ": reference dtype sanity");
                long[] expectedLongs = expected.data().asLong();

                final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
                try (SameDiff sd = SameDiff.create()) {
                    InferenceSession.setDynamicShapePlanEnabled(true);
                    DspDiagnostics.clear();
                    DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FALLBACK);
                    DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

                    sd.setDspAutoCompileEnabled(true);
                    sd.setDspNativeAutoCompileEnabled(true);

                    SDVariable x = sd.placeHolder("x", c.dtype, c.shape);
                    apply(c.op, x, c.keepDims, c.axes);
                    sd.setOutputs("out");

                    Map<String, INDArray> placeholders = new HashMap<>();
                    placeholders.put("x", input);

                    // >=3 calls on the SAME compiled plan: the first settles warm-up/compile/
                    // capture, the rest prove steady-state replay stays bit-exact.
                    for (int call = 0; call < VULKAN_STEPS; call++) {
                        INDArray actual = sd.output(placeholders, "out").get("out");
                        assertEquals(expectedDtype, actual.dataType(), c + ": dtype on call " + call);
                        assertArrayEquals(expected.shape(), actual.shape(), c + ": shape on call " + call);
                        long[] actualLongs = actual.dup().data().asLong();
                        assertArrayEquals(expectedLongs, actualLongs,
                                c + ": call " + call + " output is not exact with native. native="
                                        + Arrays.toString(expectedLongs) + " compiled="
                                        + Arrays.toString(actualLongs));
                        if (c.expectedIndex != null) {
                            assertEquals(c.expectedIndex.longValue(), actualLongs[0],
                                    c + ": expected first-occurrence index on call " + call);
                        }
                    }

                    if (ranOnBackend(sd.dsp(), rowName(c.op), "Vulkan")) {
                        VULKAN_RAN_OPS.add(c.op);
                    }
                } finally {
                    InferenceSession.setDynamicShapePlanEnabled(previousDsp);
                }
            } finally {
                expected.close();
            }
        } finally {
            input.close();
        }
    }

    /**
     * Every integer row must have compiled on the Vulkan lane for at least one dtype/scenario in
     * this run; a row whose cases all passed on bit-exactness alone because every dtype fell back
     * to native/Functional execution (for example the lane declining every integer accumulator
     * entirely) is a real coverage gap, not a silent pass. Ordered after
     * {@link #integerReductionIsVulkanBitExact}, which records the rows that ran on Vulkan.
     */
    @Test
    @Order(3)
    void everyIntegerReductionRowRanOnVulkanAtLeastOnce() {
        assumeTrue(isVulkanBackend(), "Vulkan integer/bool reduction parity targets an active Vulkan backend");
        EnumSet<Op> missing = EnumSet.allOf(Op.class);
        missing.removeAll(VULKAN_RAN_OPS);
        assertTrue(missing.isEmpty(),
                "integer REDUCTION rows never compiled on the Vulkan lane (VulkanOpLowerings.cpp) for any "
                        + "dtype in this run: " + missing + " -- either every dtype legitimately declined via "
                        + "the device-capability gate (selectMlirScalarTypes) on this GPU for every case, or "
                        + "the Vulkan reduce lane declines these rows outright.");
    }

    // ═══════════════════════ BOOL same-mode REDUCTION ═══════════════════════

    enum BoolOp { SUM, PROD, MAX, MIN }

    private static String rowName(BoolOp op) {
        switch (op) {
            case SUM: return "reduce_sum";
            case PROD: return "reduce_prod";
            case MAX: return "reduce_max";
            case MIN: return "reduce_min";
            default: throw new IllegalArgumentException("unhandled op " + op);
        }
    }

    /**
     * Builds the op directly from its {@code reduce.same} implementation class instead of the
     * named {@code SDVariable}/{@code SameDiff} wrapper ({@code x.sum(...)} etc.): those wrappers
     * call {@code SDValidation.validateNumerical}, which rejects BOOL before the graph is ever
     * built, even though the native op (and the whole KernelSpec/lane stack under test) is
     * same-mode and genuinely supports a BOOL accumulator. This mirrors exactly what the generated
     * wrapper does internally, minus that Java-side convenience gate -- the same technique {@code
     * KernelReduceBoolAndAggregateParityTest#applyBoolRaw} uses.
     */
    private static SDVariable applyBoolRaw(BoolOp op, SameDiff sd, SDVariable x, boolean keepDims, long[] axes) {
        switch (op) {
            case SUM: return new Sum(sd, x, keepDims, axes).outputVariable();
            case PROD: return new Prod(sd, x, keepDims, axes).outputVariable();
            case MAX: return new Max(sd, x, keepDims, axes).outputVariable();
            case MIN: return new Min(sd, x, keepDims, axes).outputVariable();
            default: throw new IllegalArgumentException("unhandled op " + op);
        }
    }

    private static boolean[] allTrue(int n) {
        boolean[] data = new boolean[n];
        Arrays.fill(data, true);
        return data;
    }

    private static boolean[] allFalse(int n) {
        return new boolean[n];
    }

    private static boolean[] singleTrue(int n, int idx) {
        boolean[] data = new boolean[n];
        data[idx] = true;
        return data;
    }

    /** Deterministic ~40% true pattern, distinct per seed so every op gets its own layout. */
    private static boolean[] mixed(int n, long seed) {
        boolean[] data = new boolean[n];
        for (int i = 0; i < n; i++) data[i] = ((i * 13 + seed) % 5) < 2;
        return data;
    }

    private static INDArray fromBoolData(boolean[] data, long... shape) {
        INDArray flat = Nd4j.createFromArray(data.clone());
        try {
            return flat.reshape(shape).dup();
        } finally {
            flat.close();
        }
    }

    static final class BoolCase {
        final BoolOp op;
        final String scenario;
        final long[] shape;
        final long[] axes;
        final boolean keepDims;
        final boolean[] data;

        BoolCase(BoolOp op, String scenario, long[] shape, long[] axes, boolean keepDims, boolean[] data) {
            this.op = op;
            this.scenario = scenario;
            this.shape = shape;
            this.axes = axes;
            this.keepDims = keepDims;
            this.data = data;
        }

        @Override
        public String toString() {
            return "BOOL_" + op + "_" + scenario + "_axes" + Arrays.toString(axes) + (keepDims ? "_keepDims" : "");
        }
    }

    static Stream<BoolCase> boolCases() {
        List<BoolCase> cases = new ArrayList<>();
        long[] full = {6};
        long[] partial = {2, 3};
        // A reduced length >= 256 exercises any multi-chunk/multi-workgroup merge path a backend
        // may have, not just the short sequential fold the 6-element cases above exercise.
        final int longLen = 300;
        long[] longFull = {longLen};
        long[] longPartial = {2, longLen};
        for (BoolOp op : BoolOp.values()) {
            Map<String, boolean[]> scenarios = new HashMap<>();
            scenarios.put("allTrue", allTrue(6));
            scenarios.put("allFalse", allFalse(6));
            scenarios.put("singleTrue", singleTrue(6, 2));
            scenarios.put("mixed", mixed(6, op.ordinal() * 17L + 3));
            for (Map.Entry<String, boolean[]> e : scenarios.entrySet()) {
                cases.add(new BoolCase(op, e.getKey(), full, new long[] {0}, false, e.getValue()));
                cases.add(new BoolCase(op, e.getKey(), partial, new long[] {1}, true, e.getValue()));
            }

            Map<String, boolean[]> longScenarios = new HashMap<>();
            longScenarios.put("allTrueLong", allTrue(longLen));
            longScenarios.put("allFalseLong", allFalse(longLen));
            longScenarios.put("singleTrueLastLong", singleTrue(longLen, longLen - 1));
            longScenarios.put("mixedLong", mixed(longLen, op.ordinal() * 29L + 11));
            for (Map.Entry<String, boolean[]> e : longScenarios.entrySet()) {
                cases.add(new BoolCase(op, e.getKey(), longFull, new long[] {0}, false, e.getValue()));
                boolean[] rowData = e.getValue();
                boolean[] partialData = new boolean[2 * longLen];
                System.arraycopy(rowData, 0, partialData, 0, longLen);
                System.arraycopy(rowData, 0, partialData, longLen, longLen);
                cases.add(new BoolCase(op, e.getKey(), longPartial, new long[] {1}, true, partialData));
            }
        }
        return cases.stream();
    }

    /**
     * Eager, no-DSP reference with platform helpers disabled, built from the same raw {@code
     * reduce.same} class so BOOL input reaches it the same way the compiled graph below does.
     */
    private static INDArray nativeBoolReference(BoolCase c, INDArray input) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            SDVariable x = reference.placeHolder("x", DataType.BOOL, c.shape);
            SDVariable out = applyBoolRaw(c.op, reference, x, c.keepDims, c.axes);
            reference.setOutputs(out.name());
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", input);
            return reference.output(placeholders, out.name()).get(out.name()).dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("boolCases")
    @Order(2)
    void boolSameModeReductionIsVulkanBitExact(BoolCase c) {
        assumeTrue(isVulkanBackend(), "Vulkan integer/bool reduction parity targets an active Vulkan backend");

        INDArray input = fromBoolData(c.data, c.shape);
        try {
            boolean[] expected;
            try (INDArray ref = nativeBoolReference(c, input)) {
                assertEquals(DataType.BOOL, ref.dataType(), c + ": reference dtype sanity");
                expected = ref.data().asBoolean();
            }

            final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
            try (SameDiff sd = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                DspDiagnostics.clear();
                DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FALLBACK);
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                SDVariable x = sd.placeHolder("x", DataType.BOOL, c.shape);
                SDVariable out = applyBoolRaw(c.op, sd, x, c.keepDims, c.axes);
                sd.setOutputs(out.name());

                Map<String, INDArray> placeholders = new HashMap<>();
                placeholders.put("x", input);

                for (int call = 0; call < VULKAN_STEPS; call++) {
                    INDArray actual = sd.output(placeholders, out.name()).get(out.name());
                    assertEquals(DataType.BOOL, actual.dataType(), c + ": dtype on call " + call);
                    boolean[] actualBits = actual.dup().data().asBoolean();
                    assertArrayEquals(expected, actualBits,
                            c + ": call " + call + " output is not exact with native. native="
                                    + Arrays.toString(expected) + " compiled=" + Arrays.toString(actualBits));
                }

                if (ranOnBackend(sd.dsp(), rowName(c.op), "Vulkan")) {
                    VULKAN_RAN_BOOL_OPS.add(c.op);
                }
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }
        } finally {
            input.close();
        }
    }

    /**
     * Every BOOL row must have compiled on the Vulkan lane for at least one scenario in this run,
     * mirroring {@link #everyIntegerReductionRowRanOnVulkanAtLeastOnce} for the BOOL matrix.
     */
    @Test
    @Order(4)
    void everyBoolReductionRowRanOnVulkanAtLeastOnce() {
        assumeTrue(isVulkanBackend(), "Vulkan integer/bool reduction parity targets an active Vulkan backend");
        EnumSet<BoolOp> missing = EnumSet.allOf(BoolOp.class);
        missing.removeAll(VULKAN_RAN_BOOL_OPS);
        assertTrue(missing.isEmpty(),
                "BOOL same-mode REDUCTION rows never compiled on the Vulkan lane for any scenario in this "
                        + "run: " + missing);
    }
}
