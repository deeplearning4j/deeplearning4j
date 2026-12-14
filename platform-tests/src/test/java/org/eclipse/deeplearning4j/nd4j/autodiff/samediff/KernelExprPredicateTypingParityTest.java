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
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.controlflow.Select;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.BiFunction;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Typed-predicate parity for every KernelExpr lane (ADR-0141): a selection's
 * condition is a declared predicate ({@code KernelTypeSignature::predicateInputs}) that each lane
 * reads unwidened in its own storage type and tests as native Where/select's {@code cond != (C)0};
 * comparisons, NOT, AND/OR and SELECT are typed for both compute classes (float and INTEGRAL).
 *
 * <p>{@link KernelSpecLaneRowParityTest} sweeps every {@code (lane, row, dtype)} with one uniform
 * dtype for every operand, so it never reaches a condition whose type differs from the selected
 * values -- exactly where a lane that widens or narrows the condition goes wrong: a DOUBLE
 * {@code 1e-300} narrowed to f32 reads false, an INT64 {@code 2^32} truncated to 32 bits reads
 * false, a HALF condition read as a float register misinterprets its bits, a {@code 0.5} truncated
 * to an integer compute type reads false. This harness covers those directly:
 * <ul>
 *   <li>{@link #whereConditionParity}: {@code c1 ? (c0 ? x : y) : x} for every condition type
 *       {@code Where}'s KernelSpec row describes against every value type -- two Where nodes so the
 *       segment holds two members while both conditions stay graph inputs.</li>
 *   <li>{@link #selectConditionParity}: the same matrix for the {@code select} row, which shares
 *       Where's body and signatures but is a MAP-kind row, so a lane admits it through its map
 *       check rather than its compaction check.</li>
 *   <li>{@link #comparisonSelectParity}: {@code (x OP y) ? x : y} for every relation at every
 *       comparable dtype, with signed/unsigned-distinguishing values, NaN and signed zero, so an
 *       INTEGRAL comparison must pick the right signedness and a float {@code !=} must be
 *       unordered.</li>
 * </ul>
 * Each case runs a native-eager oracle (DSP off, helpers off) and the lane-forced plan, demands
 * raw-bit equality, and proves each op's placement against the lane's {@code COVERAGE} verdict via
 * {@link LaneUnderTest}.
 */
class KernelExprPredicateTypingParityTest {

    private static final int ITERATIONS = 3;
    private static final int ROWS = 4;
    private static final int COLS = 48;

    private static final DataType[] CONDITION_TYPES = {
            DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.INT8, DataType.UINT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT64, DataType.BOOL
    };
    private static final DataType[] WHERE_VALUE_TYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.INT8, DataType.UINT8, DataType.INT32, DataType.INT64, DataType.UINT32, DataType.BOOL
    };
    private static final DataType[] COMPARISON_TYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16, DataType.INT32,
            DataType.UINT32, DataType.INT64
    };
    /** The value types narrower than a DOUBLE condition. Every Where signature takes every common
     *  condition type ({@code KernelSpecOpTable.cpp}'s {@code truthSelectionSignatures()}); the
     *  DOUBLE-condition cases of these value types come last in {@link #whereCases()}, after the
     *  cases that existed before the row admitted them, so those keep their invocation indices.
     *  The DOUBLE catalog's 1e-300, 4.9e-324 and 3e-39 are zero in FLOAT32: a lane that converted
     *  the condition to the value type would select the other operand there. */
    private static final Set<DataType> NARROW_FLOAT_VALUES =
            EnumSet.of(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16);

    private static final double TWO_32 = 4294967296.0;
    private static final double TWO_40 = 1099511627776.0;
    private static final double TWO_52 = 4503599627370496.0;

    /** Per condition type: zero and signed zero, values a widening/narrowing lane would misread
     *  (subnormals, NaN, fractions, bits above a narrower container), and plain truthy values. */
    private static double[] conditionCatalog(DataType type) {
        double nan = Double.NaN;
        switch (type) {
            case DOUBLE:
                return new double[] {0.0, -0.0, 1e-300, 4.9e-324, nan, 0.5, -0.25, 1.0, -1.0, 1e300,
                        Double.POSITIVE_INFINITY, 3e-39};
            case FLOAT:
                return new double[] {0.0, -0.0, 1e-40, 1.17549435e-38, nan, 0.5, -0.25, 1.0, -1.0, 3e38,
                        Double.NEGATIVE_INFINITY, 1.4e-45};
            case HALF:
                return new double[] {0.0, -0.0, 6e-8, 6.1e-5, nan, 0.5, -0.25, 1.0, -1.0, 65504.0,
                        Double.POSITIVE_INFINITY, 0.0};
            case BFLOAT16:
                return new double[] {0.0, -0.0, 1e-38, 2e-38, nan, 0.5, -0.25, 1.0, -1.0, 3e38,
                        Double.NEGATIVE_INFINITY, 0.0};
            case BYTE:
                return new double[] {0, 1, -1, 127, -128, 0, 2, 64, 0, -2, 16, 0};
            case UBYTE:
                return new double[] {0, 1, 255, 128, 0, 2, 64, 0, 200, 0, 16, 3};
            case SHORT:
                return new double[] {0, 1, -1, 256, -32768, 0, 512, 32767, 0, -256, 0, 3};
            case INT:
                return new double[] {0, 1, -1, 65536, -2147483648.0, 0, 16777216, 2147483647.0, 0, -65536,
                        256, 0};
            case LONG:
                return new double[] {0, 1, -1, TWO_32, -TWO_32, 0, TWO_40, 65536, 0, TWO_52, -TWO_52, 0};
            case UINT64:
                return new double[] {0, 1, TWO_32, TWO_40, 0, 65536, TWO_52, 0, 3, 256, 0, 2 * TWO_32};
            case BOOL:
                return new double[] {0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1};
            default:
                throw new IllegalArgumentException("no condition catalog for " + type);
        }
    }

    // ── Cases ───────────────────────────────────────────────────────────────────

    /** The two rows that share the body {@code select(truthy(in0), in1, in2)} and the signature list
     *  {@code truthSelectionSignatures()}: {@code Where} (a COMPACTION-kind row) and {@code select}
     *  (a MAP-kind row). A lane reaches them through different admission checks. */
    private static final String ROW_WHERE = "Where";
    private static final String ROW_SELECT = "select";

    private static final class WhereCase {
        final LaneUnderTest lane;
        final String row;
        final DataType condition;
        final DataType value;

        WhereCase(LaneUnderTest lane, DataType condition, DataType value) {
            this(lane, ROW_WHERE, condition, value);
        }

        WhereCase(LaneUnderTest lane, String row, DataType condition, DataType value) {
            this.lane = lane;
            this.row = row;
            this.condition = condition;
            this.value = value;
        }

        /** {@code condition ? whenTrue : whenFalse} as this case's row. */
        SDVariable select(SameDiff sd, String name, SDVariable condition, SDVariable whenTrue, SDVariable whenFalse) {
            if (ROW_WHERE.equals(row)) {
                return name == null ? sd.where(whenTrue, whenFalse, condition)
                        : sd.where(name, whenTrue, whenFalse, condition);
            }
            SDVariable out = new Select(sd, new SDVariable[]{condition, whenTrue, whenFalse}).outputVariable();
            return name == null ? out : out.rename(name);
        }

        @Override
        public String toString() {
            return lane.name() + "/" + row + "/cond=" + condition + "/value=" + value;
        }
    }

    private enum Relation {
        GT("greater", SDVariable::gt),
        GTE("greater_equal", SDVariable::gte),
        LT("less", SDVariable::lt),
        LTE("less_equal", SDVariable::lte),
        EQ("equals", SDVariable::eq),
        NEQ("not_equals", SDVariable::neq);

        final String opName;
        final BiFunction<SDVariable, SDVariable, SDVariable> build;

        Relation(String opName, BiFunction<SDVariable, SDVariable, SDVariable> build) {
            this.opName = opName;
            this.build = build;
        }
    }

    private static final class ComparisonCase {
        final LaneUnderTest lane;
        final Relation relation;
        final DataType dtype;

        ComparisonCase(LaneUnderTest lane, Relation relation, DataType dtype) {
            this.lane = lane;
            this.relation = relation;
            this.dtype = dtype;
        }

        @Override
        public String toString() {
            return lane.name() + "/" + relation.opName + "/" + dtype;
        }
    }

    static Stream<WhereCase> whereCases() {
        List<WhereCase> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            for (DataType value : WHERE_VALUE_TYPES) {
                for (DataType condition : CONDITION_TYPES) {
                    if (condition == DataType.DOUBLE && NARROW_FLOAT_VALUES.contains(value)) continue;
                    cases.add(new WhereCase(lane, condition, value));
                }
            }
        }
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType value : NARROW_FLOAT_VALUES) cases.add(new WhereCase(lane, DataType.DOUBLE, value));
        return cases.stream();
    }

    /** The same condition-by-value matrix for the {@code select} row. */
    static Stream<WhereCase> selectCases() {
        List<WhereCase> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType value : WHERE_VALUE_TYPES)
                for (DataType condition : CONDITION_TYPES) cases.add(new WhereCase(lane, ROW_SELECT, condition, value));
        return cases.stream();
    }

    static Stream<ComparisonCase> comparisonCases() {
        List<ComparisonCase> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            for (Relation relation : Relation.values()) {
                for (DataType dtype : COMPARISON_TYPES) {
                    cases.add(new ComparisonCase(lane, relation, dtype));
                }
            }
        }
        return cases.stream();
    }

    // ── Tests ───────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0}")
    @MethodSource("whereCases")
    void whereConditionParity(WhereCase c) {
        truthSelectionParity(c);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("selectCases")
    void selectConditionParity(WhereCase c) {
        truthSelectionParity(c);
    }

    private static void truthSelectionParity(WhereCase c) {
        c.lane.requireRunnable();
        double[] catalog = conditionCatalog(c.condition);
        List<Map<String, INDArray>> feeds = new ArrayList<>();
        for (int it = 0; it < ITERATIONS; it++) {
            Map<String, INDArray> feed = new HashMap<>();
            feed.put("c0", array(c.condition, cycle(catalog, it)));
            feed.put("c1", array(c.condition, cycle(catalog, it + 5)));
            feed.put("x", array(c.value, whereValues(c.value, true, it)));
            feed.put("y", array(c.value, whereValues(c.value, false, it)));
            feeds.add(feed);
        }
        runParity(c.toString(), c.lane, feeds, sd -> {
            SDVariable c0 = sd.placeHolder("c0", c.condition, ROWS, COLS);
            SDVariable c1 = sd.placeHolder("c1", c.condition, ROWS, COLS);
            SDVariable x = sd.placeHolder("x", c.value, ROWS, COLS);
            SDVariable y = sd.placeHolder("y", c.value, ROWS, COLS);
            SDVariable inner = c.select(sd, null, c0, x, y);
            c.select(sd, "out", c1, inner, x);
        }, new OpUnderTest(c.row, c.value, c.condition == c.value ? null : c.condition));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("comparisonCases")
    void comparisonSelectParity(ComparisonCase c) {
        c.lane.requireRunnable();
        List<Map<String, INDArray>> feeds = new ArrayList<>();
        for (int it = 0; it < ITERATIONS; it++) {
            Map<String, INDArray> feed = new HashMap<>();
            feed.put("x", array(c.dtype, comparisonValues(c.dtype, true, it)));
            feed.put("y", array(c.dtype, comparisonValues(c.dtype, false, it)));
            feeds.add(feed);
        }
        runParity(c.toString(), c.lane, feeds, sd -> {
            SDVariable x = sd.placeHolder("x", c.dtype, ROWS, COLS);
            SDVariable y = sd.placeHolder("y", c.dtype, ROWS, COLS);
            SDVariable predicate = c.relation.build.apply(x, y);
            sd.where("out", x, y, predicate);
        }, new OpUnderTest("Where", c.dtype, DataType.BOOL), new OpUnderTest(c.relation.opName, c.dtype, null));
    }

    // ── Harness ─────────────────────────────────────────────────────────────────

    private interface GraphBuilder {
        void build(SameDiff sd);
    }

    /**
     * An op whose placement the case proves. {@code name} is both the audit's {@code opName} and the
     * KernelSpec row; {@code probe} is the dtype the lane's typed coverage probe judged the row at
     * (one dtype axis: a predicate operand probes at {@code probe} when that is legal for it).
     * {@code unprobed} is an operand dtype the case adds that the probe never judged -- Where's
     * condition when it differs from the values, or the BOOL a comparison feeds Where -- or null.
     */
    private static final class OpUnderTest {
        final String name;
        final DataType probe;
        final DataType unprobed;

        OpUnderTest(String name, DataType probe, DataType unprobed) {
            this.name = name;
            this.probe = probe;
            this.unprobed = unprobed;
        }
    }

    /**
     * Expectations come from the lane's live {@code COVERAGE} verdict for each op's row at its probe
     * dtype, never from a hand-kept list: SUPPLY must run native inside the lane's plan; DECLINE must
     * not be compiled by the lane; EMIT must run in the lane's compiled body. An op the lane declined
     * -- in its audit reason or a segment pin's reason -- for exactly the {@code unprobed} dtype the
     * registry never judged is held to DECLINE's expectation instead.
     */
    private static void runParity(String context, LaneUnderTest lane, List<Map<String, INDArray>> feeds,
                                  GraphBuilder graph, OpUnderTest... opsUnderTest) {
        String[] verdicts = new String[opsUnderTest.length];
        boolean anyAdmitted = false;
        boolean anyUnprobed = false;
        int firstDeclined = -1;
        for (int i = 0; i < opsUnderTest.length; i++) {
            verdicts[i] = lane.coverageVerdict(opsUnderTest[i].name, opsUnderTest[i].probe);
            anyAdmitted |= !"DECLINE".equals(verdicts[i]);
            anyUnprobed |= opsUnderTest[i].unprobed != null;
            if (firstDeclined < 0 && "DECLINE".equals(verdicts[i])) firstDeclined = i;
        }

        List<INDArray> expected = new ArrayList<>();
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            Nd4j.getEnvironment().allowHelpers(false);
            graph.build(reference);
            reference.setOutputs("out");
            for (Map<String, INDArray> feed : feeds) {
                expected.add(reference.output(feed, "out").get("out").dup());
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope ignored = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | lane.proofDiagnosticCategories())) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            graph.build(sd);
            sd.setOutputs("out");
            // When OpenVINO runs a mixed graph (one op DECLINE, another admitted), GEM_OPENVINO enables
            // capability partitioning so the declined slot splits out cleanly instead of fusing into one
            // rejected segment under AUTO.
            GraphExecutionMode mode = (lane == LaneUnderTest.OPENVINO && firstDeclined >= 0 && anyAdmitted)
                    ? GraphExecutionMode.OPENVINO : lane.mode;
            sd.setGraphExecutionMode(mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            // A lane whose mode requires complete lowering (e.g. ONEDNN_GRAPH under GEM_ONEDNN) fails closed
            // when any op under test has a census DECLINE verdict.
            if (firstDeclined >= 0 && lane.requiresCompleteLowering()) {
                OpUnderTest declined = opsUnderTest[firstDeclined];
                lane.assertDeclineFailsClosed(sd, () -> sd.output(feeds.get(0), "out"),
                        declined.name, declined.probe, declined.name, context);
                return;
            }

            // Pinned before the first, compiling call: PREFERRED (the lane, then native) when an op under test's
            // census verdict is DECLINE or carries an unprobed operand dtype that the lane may decline at runtime;
            // EXCLUSIVE otherwise.
            pin = firstDeclined >= 0
                    ? lane.preferBeforeFirstCompile(sd, opsUnderTest[firstDeclined].name,
                            opsUnderTest[firstDeclined].probe, context)
                    : (anyUnprobed ? lane.preferredPin(sd, context) : lane.pinBeforeFirstCompile(sd, context));

            List<String> declines = new ArrayList<>();
            for (int it = 0; it < feeds.size(); it++) {
                INDArray actual;
                try {
                    actual = sd.output(feeds.get(it), "out").get("out");
                } catch (RuntimeException failure) {
                    if (lane.requiresCompleteLowering() && anyUnprobed
                            && failedClosedForUnprobedDtype(failure, opsUnderTest)) {
                        return;
                    }
                    throw pin.attributed(failure, null, context + " iteration " + it);
                }
                assertRawBitsEqual(context + " iteration " + it, feeds.get(it), expected.get(it), actual);
                if (it == 0 && anyAdmitted) {
                    declines = lane.selectForPlan(sd.dsp(), context);
                    // selectForPlan's invalidateSegmentCache means the NEXT call only warms up
                    // and compiles the pinned lane; it does not itself run it. Absorb that call
                    // here so iteration it==1 below is a genuine post-override execution.
                    // When an op in the graph has a census DECLINE verdict, its segment stays
                    // native by design while the admitted segment compiles, so settle to frozen
                    // execution rather than waiting for the declined segment to compile.
                    if (firstDeclined >= 0) {
                        DspPlanCompilation.executeUntilFrozenExecuted(sd.dsp(),
                                () -> sd.output(feeds.get(0), "out").get("out"), context + " settle after lane pin");
                    } else {
                        DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                                () -> sd.output(feeds.get(0), "out").get("out"), context + " settle after lane pin");
                    }
                }
            }
            String diagnostics = DspDiagnostics.getJsonReport();
            for (int i = 0; i < opsUnderTest.length; i++) {
                OpUnderTest op = opsUnderTest[i];
                if ("DECLINE".equals(verdicts[i]) && op.unprobed != null
                        && compiledInPlanAudit(sd.dsp(), op.name)) {
                    // The single-dtype census probed cond=value=<probe> and declined, whereas the mixed-dtype
                    // runtime graph used cond=<unprobed> and the lane legitimately compiled and matched bit-for-bit.
                    continue;
                }
                lane.assertCoverageVerdict(sd.dsp(), op.name, verdicts[i], op.unprobed, declines, diagnostics,
                        lane.coverageContext(context + " op " + op.name, op.name, op.probe, verdicts[i]));
            }
        } finally {
            if (pin != null) pin.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static boolean failedClosedForUnprobedDtype(RuntimeException failure, OpUnderTest[] opsUnderTest) {
        StringBuilder chain = new StringBuilder();
        for (Throwable t = failure; t != null; t = t.getCause()) {
            if (t.getMessage() != null) chain.append(t.getMessage()).append('\n');
        }
        String text = chain.toString();
        if (!text.contains("complete graph lowering required")) return false;
        for (OpUnderTest op : opsUnderTest) {
            if (op.unprobed == null) continue;
            Pattern named = Pattern.compile("\\b" + Pattern.quote(LaneUnderTest.nativeDtypeName(op.unprobed)) + "\\b");
            if (named.matcher(text).find()) return true;
        }
        return false;
    }

    private static boolean compiledInPlanAudit(DspHandle handle, String opName) {
        String marker = "\"opName\":\"" + opName + "\",\"wasCompiled\":true";
        for (int i = 0; i < handle.numSegments(); i++) {
            String audit = handle.segmentCompilationAudit(i);
            if (audit != null && audit.contains(marker)) return true;
        }
        return false;
    }

    /** Every value here is exact in DOUBLE, and the widen is bijective for every stored dtype, so
     *  equal doubles are equal stored bits -- except NaN, whose payload the raw long compares. */
    private static void assertRawBitsEqual(String context, Map<String, INDArray> feed, INDArray expected,
                                           INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": output dtype");
        assertEquals(Arrays.toString(expected.shape()), Arrays.toString(actual.shape()), context + ": shape");
        double[] e = expected.castTo(DataType.DOUBLE).dup().data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).dup().data().asDouble();
        StringBuilder mismatches = new StringBuilder();
        int count = 0;
        for (int i = 0; i < e.length; i++) {
            if (Double.doubleToRawLongBits(e[i]) == Double.doubleToRawLongBits(a[i])) continue;
            if (count++ < 8) {
                mismatches.append("\n  [").append(i).append("] expected=").append(e[i])
                        .append(" actual=").append(a[i]).append(" inputs:");
                for (Map.Entry<String, INDArray> input : feed.entrySet()) {
                    mismatches.append(' ').append(input.getKey()).append('=')
                            .append(input.getValue().castTo(DataType.DOUBLE).dup().data().asDouble()[i]);
                }
            }
        }
        if (count > 0) fail(context + ": " + count + " of " + e.length + " elements differ" + mismatches);
    }

    // ── Operands ────────────────────────────────────────────────────────────────

    private static INDArray array(DataType dtype, double[] values) {
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(dtype);
    }

    private static double[] cycle(double[] catalog, int offset) {
        double[] out = new double[ROWS * COLS];
        for (int i = 0; i < out.length; i++) out[i] = catalog[(i + offset * 7 + i / catalog.length) % catalog.length];
        return out;
    }

    private static boolean isFloating(DataType dtype) {
        return dtype == DataType.FLOAT || dtype == DataType.DOUBLE || dtype == DataType.HALF
                || dtype == DataType.BFLOAT16;
    }

    private static boolean isUnsigned(DataType dtype) {
        return dtype == DataType.UINT8 || dtype == DataType.UINT16 || dtype == DataType.UINT32
                || dtype == DataType.UINT64;
    }

    /** x and y differ everywhere, so every selected element names the branch taken; x holds a
     *  signed zero so a float copy that is not a bit copy shows. */
    private static double[] whereValues(DataType dtype, boolean first, int iteration) {
        double[] out = new double[ROWS * COLS];
        for (int i = 0; i < out.length; i++) {
            int k = i + iteration * 3;
            if (dtype == DataType.BOOL) {
                out[i] = first ? (k % 2) : 1 - (k % 2);
            } else if (isFloating(dtype)) {
                out[i] = first ? (k % 13 == 0 ? -0.0 : (k % 13) - 6 + 0.25) : 100 + (k % 7) * 0.5;
            } else if (isUnsigned(dtype)) {
                out[i] = first ? (k % 13) + 1 : 200 + (k % 7);
            } else {
                out[i] = first ? (k % 13) - 6 : 100 + (k % 7);
            }
        }
        return out;
    }

    /** Equal elements for EQ/LTE/GTE, NaN and signed zero for the float relations, and, for the
     *  unsigned types, values whose top bit is set so a signed compare orders them wrongly. */
    private static double[] comparisonValues(DataType dtype, boolean first, int iteration) {
        double[] out = new double[ROWS * COLS];
        double high;
        switch (dtype) {
            case UBYTE: high = 200; break;
            case UINT16: high = 40000; break;
            case UINT32: high = 3000000000.0; break;
            default: high = 0; break;
        }
        for (int i = 0; i < out.length; i++) {
            int k = i + iteration * 5;
            if (isFloating(dtype)) {
                if (k % 17 == 5) out[i] = first ? Double.NaN : 1.0;
                else if (k % 19 == 3) out[i] = first ? -0.0 : 0.0;
                else out[i] = first ? ((k % 9) - 4) * 0.5 : ((k % 7) - 3) * 0.5;
            } else if (isUnsigned(dtype)) {
                out[i] = first ? (k % 3 == 0 ? high : k % 9) : (k % 5 == 0 ? high - (k % 2) : k % 7);
            } else if (dtype == DataType.INT8) {
                out[i] = first ? (k % 11 == 0 ? -128 : (k % 9) - 4) : (k % 13 == 0 ? 127 : (k % 7) - 3);
            } else {
                out[i] = first ? (k % 9) - 4 : (k % 7) - 3;
            }
        }
        return out;
    }
}
