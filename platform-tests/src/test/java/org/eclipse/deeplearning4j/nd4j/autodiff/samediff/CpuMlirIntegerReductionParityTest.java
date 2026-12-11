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
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMax;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMin;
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
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Bit-exact parity of integer-accumulator REDUCTION rows through the CPU-MLIR
 * {@code CpuKernelExprLane} (ADR-0141 M3; the fold is the central reduce template, emitted by
 * {@code kernelspec::emitDispatchRange} through the CPU-MLIR lane tables in
 * {@code CpuKernelExprLane.cpp}) against the eager native CPU ops, closing two gaps:
 *
 * <ul>
 *   <li><b>Integer accumulator admission</b>: the lane admits every integer/bool accumulator
 *       type that the shared kernelspec contract layer documents as supported ({@code
 *       ReduceContract.h}'s {@code accumulatorType} doc: "A value reduction to an integer or bool
 *       output folds in that output type"). The native ops agree: {@code reduce_sum}/{@code
 *       reduce_max}/{@code reduce_min}/{@code reduce_prod} are all declared {@code
 *       setSameMode(true)} (output dtype == input dtype, including every integer width --
 *       libnd4j/include/ops/declarable/generic/reduce/reduce_sum.cpp:100, reduce_max.cpp:111,
 *       reduce_min.cpp:101, reduce_prod.cpp:107-108, the last of which carries a comment
 *       documenting that this accumulator type must match its {@code reduce_sum}/{@code
 *       reduce_max}/{@code reduce_min} siblings for integer input). {@code argmax}/{@code
 *       argmin} default their output dtype to INT64 (argmax.cpp:84,100,104) regardless of the
 *       input's dtype. The single-type-parameter {@code template<typename X>} shape of {@code
 *       DECLARE_REDUCE_OP}/{@code DECLARE_INDEX_REDUCE_OP} (ops.h:2487-2528) confirms the
 *       accumulator is never implicitly widened for integer X either -- {@code
 *       AggregateType<Z>::type} is the identity for every integer type.</li>
 *   <li><b>Dtype-aware admission</b>: admission is the central dispatcher's
 *       ({@code kernelspec::admitDispatchRange}), which checks the slot's real (row, dtype)
 *       combination, not the row alone, so coverage cannot claim EMIT for a combination real
 *       admission would decline. Every case here only reaches "MLIR CPU JIT" at all because that
 *       admission agrees the (row, dtype) combination is admissible.</li>
 * </ul>
 *
 * <p>Ground truth for the two integer-identity edge cases this class is built to stress:
 * <ul>
 *   <li><b>MAX/MIN identity.</b> ops.h:2489-2499's own comment explains why a naive
 *       {@code -infinityOrMax<X>()} identity is wrong for integer X (it falls back to
 *       {@code max<X>()}, and negating that wraps for unsigned X or is off-by-one for signed X)
 *       and why {@code Max}'s identity is {@code DataTypeUtils::min<X>()} for integral X instead.
 *       {@code Min}'s identity is {@code infinityOrMax<X>()}, which for integral X is
 *       {@code max<X>()}. {@code CpuKernelExprLane.cpp}'s {@code laneConstant} now computes the
 *       exact same two bit patterns (true signed/unsigned minimum for MAX/ARGMAX, true
 *       signed/unsigned maximum for MIN/ARGMIN) instead of casting an IEEE infinity sentinel.</li>
 *   <li><b>ARGMAX/ARGMIN tie-break.</b> {@code DECLARE_INDEX_REDUCE_OP(IndexMax, ...)} (ops.h:2519-
 *       2525) only replaces the running winner when {@code opOutput.value > old.value ||
 *       (opOutput.value == old.value && opOutput.index < old.index)}; since the candidate side of
 *       every fold (sequential or chunked-merge) is always a strictly later position than the
 *       accumulator side, the index-tie clause is never reachable and the lowest (first) index
 *       always wins. The central index-fold template ({@code KernelTemplates.h}'s index passes,
 *       {@code indexPickOf}) therefore needs only a plain strict compare for the integral path.</li>
 * </ul>
 *
 * <p>Models {@link CpuMlirKernelExprLaneParityTest}'s MLIR-CPU-JIT segment-override harness and
 * {@link TritonReduceRawBitParityTest}'s reduce-row coverage shape (whole-array vs axis-restricted,
 * keepDims, per-row case matrix), generalized to the 8 integer storage dtypes
 * (INT8/INT16/INT32/INT64 and UINT8/UINT16/UINT32/UINT64) across sum/prod/max/min/argmax/argmin, with
 * dedicated scenarios for accumulator overflow-wrap (sum/prod), the type's true min/max extremes
 * (max/min/argmax/argmin), and argmax/argmin ties (duplicate extremal values; first index wins).
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=CpuMlirIntegerReductionParityTest \
 *       -Dbackend.artifactId=nd4j-native \
 *       2&gt;&amp;1 | tee /tmp/cpu-int-reduce.log
 * </pre>
 */
@DisplayName("CPU-MLIR integer-accumulator REDUCTION lane parity (ADR-0141)")
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
class CpuMlirIntegerReductionParityTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";
    private static final Pattern LANE_GENERATED = LaneUnderTest.CPU_MLIR.laneGeneratedPattern();

    /** Rows CpuKernelExprLane generated a slot for in at least one case of this run. */
    private static final Set<Op> LANE_GENERATED_OPS = ConcurrentHashMap.newKeySet();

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
        if (x.dataType() == DataType.BOOL) {
            SameDiff sd = x.getSameDiff();
            SDVariable out;
            switch (op) {
                case SUM: out = new Sum(sd, x, keepDims, axes).outputVariable(); break;
                case PROD: out = new Prod(sd, x, keepDims, axes).outputVariable(); break;
                case MAX: out = new Max(sd, x, keepDims, axes).outputVariable(); break;
                case MIN: out = new Min(sd, x, keepDims, axes).outputVariable(); break;
                case ARGMAX: out = new ArgMax(sd, x, keepDims, axes).outputVariable(); break;
                case ARGMIN: out = new ArgMin(sd, x, keepDims, axes).outputVariable(); break;
                default: throw new IllegalArgumentException("unhandled op " + op);
            }
            return out.rename("out");
        }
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

    /** The native row name the lane's "is generated from KernelSpec" proof line attributes a
     *  generated slot to -- must match {@code KernelSpec::name} for each of these rows exactly. */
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
     *  Java long): widens to LONG, reshapes, then narrows with {@code castTo}, exactly the
     *  {@code TritonUnsignedIntegerRawBitParityTest#fromUnsignedBits} idiom generalized to every
     *  signed width too (narrowing-cast truncation is the same two's-complement operation
     *  regardless of the source value's sign). */
    private static INDArray fromBits(DataType dt, long[] bits, long... shape) {
        INDArray flat = Nd4j.createFromArray(bits.clone());
        try {
            INDArray shaped = flat.reshape(shape);
            // castTo(LONG) on LONG returns the reshape view itself, which shares flat's buffer;
            // detach it before flat is closed.
            return dt == DataType.LONG ? shaped.dup() : shaped.castTo(dt);
        } finally {
            flat.close();
        }
    }

    // ───────────────────────── scenario data builders ─────────────────────────

    /** General mixed-magnitude coverage: every 4th element pinned near the type's true minimum,
     *  every 4th near its true maximum, interleaved with small always-in-range mixed-sign and
     *  ascending runs. The arithmetic constructing this data never itself risks overflowing
     *  Java's long (every offset is a single-digit magnitude), independent of what the reduction
     *  under test then does with it. */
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
     *  true minimum repeated (the opposite wrap direction), so axis-restricted (per-row) overflow
     *  is checked in both directions independently. */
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

    /** Shape {2, rowLength}: row 0 is repeated 2s, row 1 is repeated 3s -- two different
     *  overflow-wrap patterns, each confined to (and only visible through) its own row. */
    private static long[] overflowProdAxisData(int rowLength) {
        long[] data = new long[2 * rowLength];
        for (int i = 0; i < rowLength; i++) data[i] = 2L;
        for (int i = 0; i < rowLength; i++) data[rowLength + i] = 3L;
        return data;
    }

    /** Shape {2, 4}: dt's true minimum at flat index 0 (unique), dt's true maximum at flat index
     *  6 (unique); every other element is a small, always-in-range, mutually distinct value, so
     *  there is exactly one minimum and one maximum across the whole array (no incidental ties --
     *  ties are covered separately). Row 0 (indices 0-3) holds the minimum, row 1 (indices 4-7)
     *  holds the maximum, so the axis-restricted variant exercises an extremal value inside each
     *  of two independent per-row (BLOCK) reductions. */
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
         *  independently hand-verify (the tie and unique-extreme index cases); asserted in
         *  addition to (never instead of) the native-vs-lane comparison. */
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
                // General sweep: whole-array (no keepDims) and axis-restricted (keepDims) --
                // covers every op x every dtype with ordinary mixed-magnitude data.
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
                    // Boxed arms: a primitive 6L arm would make the whole conditional a long and
                    // unbox the null arm.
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
        // W2 BOOL storage is i8, while the reduction lane computes predicates in i1.
        // Exercise mixed, all-false and all-true input, axes, keepDims and first-index ties.
        for (Op op : Op.values()) {
            long[] mixed = {0, 1, 1, 0, 1, 0, 0, 1};
            Long first = op == Op.ARGMAX ? Long.valueOf(1) : op == Op.ARGMIN ? Long.valueOf(0) : null;
            cases.add(new Case(op, DataType.BOOL, "bool_mixed_full", new long[] {2, 4},
                    new long[] {0, 1}, false, mixed, first));
            cases.add(new Case(op, DataType.BOOL, "bool_mixed_axis", new long[] {2, 4},
                    new long[] {1}, true, mixed, null));
            for (long bit : new long[] {0, 1}) {
                long[] uniform = new long[8];
                Arrays.fill(uniform, bit);
                cases.add(new Case(op, DataType.BOOL, "bool_uniform_" + bit, new long[] {2, 4},
                        new long[] {0, 1}, true, uniform, isIndexOp(op) ? Long.valueOf(0) : null));
            }
        }
        return cases.stream();
    }

    // ── Test ────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0}")
    @MethodSource("allCases")
    @Order(1)
    void integerReductionIsBitExact(Case c) {
        // CpuIRBuilder/MlirCpuGraphBackend is a CPU-only path; under CUDA this graph would run
        // through the CUDA executor instead and the lane-generation diagnostics below would
        // never fire.
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");

        INDArray input = fromBits(c.dtype, c.data, c.shape);
        try {
            INDArray expected = nativeReference(c, input);
            try {
                DataType expectedDtype = isIndexOp(c.op) ? DataType.INT64 : c.dtype;
                assertEquals(expectedDtype, expected.dataType(), c + ": reference dtype sanity");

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

                    // Warm-up: routes through DSP's native fallback (no MLIR override installed
                    // yet), compiling the plan so its segments can be overridden below.
                    sd.output(placeholders, "out");

                    DspHandle handle = sd.dsp();
                    DspPlanCompilation.requireCompiled(handle, c + " warm-up before MLIR override");
                    DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
                    for (int i = 0; i < handle.numSegments(); i++) {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                        handle.invalidateSegmentCache(i);
                    }

                    // The call that first recompiles under the override only warms up and
                    // compiles the segment; it does not itself run the MLIR lane. Settle on a
                    // call proven to have actually executed it before asserting on the output.
                    INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                            () -> sd.output(placeholders, "out").get("out"), c.toString());

                    assertEquals(expectedDtype, actual.dataType(), c + ": dtype");
                    assertArrayEquals(expected.shape(), actual.shape(), c + ": shape");
                    long[] expectedLongs = expected.data().asLong();
                    long[] actualLongs = actual.dup().data().asLong();
                    assertArrayEquals(expectedLongs, actualLongs,
                            c + ": compiled output is not exact with native. native=" + Arrays.toString(expectedLongs)
                                    + " compiled=" + Arrays.toString(actualLongs));

                    if (c.expectedIndex != null) {
                        assertEquals(c.expectedIndex.longValue(), actualLongs[0],
                                c + ": expected first-occurrence index");
                    }

                    String diagnostics = DspDiagnostics.getJsonReport();
                    assertLaneGeneratedWhenMlirCompiled(handle, c, diagnostics);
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
     * Every row must actually be generated from its KernelSpec by the CPU-MLIR lane in at least
     * one case; a row whose cases all passed on bit-exactness alone because its segment fell back
     * to native (a regression back to declining every integer accumulator) is a real
     * coverage gap, not a silent pass. Ordered after {@link #integerReductionIsBitExact}, which
     * records the generated rows.
     */
    @Test
    @Order(2)
    void everyIntegerReductionRowLaneRan() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        EnumSet<Op> missing = EnumSet.allOf(Op.class);
        missing.removeAll(LANE_GENERATED_OPS);
        assertTrue(missing.isEmpty(),
                "rows never generated from their KernelSpec by the CPU-MLIR lane (CpuKernelExprLane.cpp) for "
                        + "an integer accumulator in any case: " + missing + " -- either MlirCpuGraphBackend "
                        + "never resolved on this build, or those integer REDUCTION rows declined.");
    }

    // ── Harness ─────────────────────────────────────────────────────────────────

    /**
     * Eager, no-DSP reference with platform helpers disabled (ADR-0141's oracle contract): the
     * plain op-by-op native path, never a second DSP execution mode.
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

    /**
     * Only when the DSP handle shows "MLIR CPU JIT" actually compiled this op's segment does the
     * CpuKernelExprLane generation diagnostic become mandatory; oneDNN/ACL (or plain native
     * fallback) winning resolution for this op is not a lane failure -- there is no vendor integer
     * reduction helper in this codebase to contend with, but the same defensive shape as
     * {@link CpuMlirKernelExprLaneParityTest} is kept for consistency and future-proofing.
     */
    private static void assertLaneGeneratedWhenMlirCompiled(DspHandle handle, Case c, String diagnosticJson) {
        boolean mlirCompiledThisOp = false;
        if (handle != null && handle.isCompiled()) {
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                if (backend != null && backend.contains("MLIR")) {
                    mlirCompiledThisOp = true;
                    break;
                }
            }
        }
        if (!mlirCompiledThisOp) return;

        Matcher matcher = LANE_GENERATED.matcher(diagnosticJson == null ? "" : diagnosticJson);
        while (matcher.find()) {
            if (matcher.group(2).equals(rowName(c.op))) {
                LANE_GENERATED_OPS.add(c.op);
                return;
            }
        }
        fail(c + ": MLIR CPU JIT compiled this op's segment but no slot was generated from KernelSpec "
                + rowName(c.op) + " through CpuKernelExprLane. Diagnostics: " + diagnosticJson);
    }
}
