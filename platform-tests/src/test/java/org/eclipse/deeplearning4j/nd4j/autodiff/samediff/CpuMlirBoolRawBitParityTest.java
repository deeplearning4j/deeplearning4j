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
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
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
import org.nd4j.linalg.api.ops.impl.controlflow.Select;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Raw-bit parity gate for the BOOL/LOGICAL/COMPARISON/TERNARY rows admitted into the CPU-MLIR
 * KernelExpr lane ({@code CpuKernelExprLane.cpp}, ADR-0141 M1), the CPU sibling of
 * {@link TritonBoolRawBitParityTest} and the CPU-only BOOL complement to
 * {@link CpuMlirKernelExprLaneParityTest} (which only exercises the float/transcendental
 * LaneOp table, never BOOL).
 *
 * <p>Every op spec string asserted below is the literal {@code name} passed to
 * {@code KernelSpecBuilder(name)} in {@code KernelSpecOpTable.cpp} -- confirmed by reading the
 * table directly, not guessed -- because that is exactly the string the central dispatcher
 * prints for this lane in its {@code "cpu_mlir: ... is generated from KernelSpec %s"}
 * proof line ({@code kernelspec::emitDispatch}, {@code spec->name}):
 * <ul>
 *   <li>Logical: {@code boolean_and} / {@code boolean_or} / {@code boolean_xor}
 *       ({@code binaryPredicateRow(op, LOGICAL, kLogicalTraits)}, {@code dtypes(KDT_COMMON_TYPES)},
 *       two signatures: {@code predicateSignature(2, KDT_FLOAT_TYPES|KDT_BOOL)} and
 *       {@code predicateSignature(2, KDT_INTEGER_TYPES)}) and {@code boolean_not} (its own row,
 *       {@code dtypes(KDT_BOOL)}, the single signature {@code predicateSignature(1, KDT_BOOL)} --
 *       no float or integer signature at all).</li>
 *   <li>Compare: {@code greater} / {@code greater_equal} / {@code less} / {@code less_equal} /
 *       {@code equals} / {@code not_equals} ({@code binaryPredicateRow(op, COMPARISON, ...)},
 *       same two signatures as the logical rows) -- BOOL operands accepted directly, BOOL out.</li>
 *   <li>{@code select} and {@code Where}: two ternary rows with one body,
 *       {@code select(truthy(in0), in1, in2)}, and one signature list,
 *       {@code truthSelectionSignatures()}; they differ only in how the condition aligns with the
 *       values. The condition is any common type, {@code KDT_COMMON_TYPES}, beside every float
 *       value type (a DOUBLE condition beside FLOAT values is tested in DOUBLE).
 *       Integer/bool values are each their own signature -- one {@code integralSelectionSignature
 *       (value)} call per {I8, I16, I32, I64, U8, U16, U32, U64, BOOL} (also condition-masked by
 *       {@code KDT_COMMON_TYPES}), not one wide-mask signature, so that each value dtype's
 *       {@code bodyDescribes} can be independently verified true -- so both rows accept a BOOL,
 *       INT32 <em>or</em> FLOAT condition, as both native ops do
 *       (truthy = {@code x != 0}, {@code KernelSpecOpTable.cpp}'s {@code truthy()}: "NaN is true
 *       and both zeros are false"). The per-type truthiness test for a condition that doesn't
 *       already match the lane's compute type is resolved in {@code CpuKernelExprLane.cpp}'s
 *       {@code kexprWiden} (FLOAT: {@code CmpFOp}/{@code UNE}, NaN/-0.0-correct; wider INTEGER:
 *       {@code CmpIOp}/{@code ne}), not by widening raw bits.</li>
 * </ul>
 *
 * <p>Structural admission: a shape-free pre-filter that probes every row with ONE uniform type
 * (FLOAT32 if the row's {@code dtypes} names a float type, else INT32) can never match
 * {@code boolean_not} (no float/int signature to probe with), and it reaches {@code select} and
 * {@code Where} only at the one cell whose condition has the values' type, never at a BOOL
 * condition beside float/integer values. The CPU-MLIR lane has no such pre-filter: admission is the central
 * dispatcher's per-tensor check ({@code kernelspec::admitDispatchRange} over the slot's real
 * operand types, reached through {@code MlirCpuGraphBackend::kernelLaneEngine()}), which handles
 * BOOL and non-uniform ternary typing directly. These cases fail if a uniform pre-filter returns.
 *
 * <p>Oracle = eager SameDiff with DSP off and {@code Environment.allowHelpers(false)} (ADR-0141's
 * "oracle = native op with helpers OFF"). None of the ops here are reachable through a vendor
 * eager override with BOOL operands: oneDNN's {@code eltwise_comparison.cpp} requires
 * {@code z->dataType() == FLOAT32}, which a comparison's always-BOOL output can never satisfy;
 * ARM Compute's logical/select helpers and the legacy eager {@code ENGINE_MLIR} comparison helper
 * (@code comparison_ops.cpp}) are gated out identically with helpers off -- so helpers are kept
 * off for the entire test body (reference, warm-up and every replay iteration), not just the
 * reference, with no risk of the warm-up diverging from the reference the way
 * {@link CpuMlirKernelExprLaneParityTest}'s TANH case must guard against.
 *
 * <p>"MLIR CPU JIT" is an explicit-only segment backend: after the warm-up compiles the plan,
 * each case names it in the plan's priority and overrides every segment to it
 * ({@link BackendPlanManager#setSegmentBackendOverride}). Raw-bit exactness is asserted for the
 * warm-up and every replay iteration regardless of which backend actually claimed the segment;
 * the {@code CpuKernelExprLane} generation diagnostic is required only when a segment is actually
 * attributed to "MLIR CPU JIT" (a segment a backend declines runs natively and is still
 * compared), so this class never passes on native-vs-native luck alone -- a case whose segment
 * was claimed by "MLIR CPU JIT" without the matching KernelSpec generation diagnostic fails.
 *
 * <p>This class intentionally keeps its own private copy of the harness pattern used by
 * {@link CpuMlirKernelExprLaneParityTest} and {@link TritonBoolRawBitParityTest} rather than
 * sharing code across test classes, per house convention.
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=CpuMlirBoolRawBitParityTest \
 *       -Dbackend.artifactId=nd4j-native \
 *       2&gt;&amp;1 | tee /tmp/cpu-mlir-bool-raw-bit-parity.log
 * </pre>
 */
@Tag("dsp")
@DisplayName("CPU-MLIR KernelExprLane BOOL/LOGICAL/COMPARISON/TERNARY raw-bit parity against native CPU (helpers off)")
class CpuMlirBoolRawBitParityTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";
    private static final int ITERATIONS = 4;
    private static final int REPORTED_MISMATCHES = 8;

    /** Representative lengths: 1 (scalar), 63/4097 (odd, non-power-of-two), 256 (power-of-two /
     *  warp-multiple grid-stride boundary) -- mirrors {@link TritonBoolRawBitParityTest}. */
    private static final long[] LENGTHS = {1, 63, 256, 4097};
    /** Reduced length set for the ternary (ADR-0141 M1 select/Where) cases: the shape-keyed DSP
     *  plan cache compiles one plan per distinct shape, and the ternary matrix already combines
     *  op x condition-dtype x value-dtype, so this keeps the full cross product's cost bounded
     *  while still covering scalar, odd and large. */
    private static final long[] TERNARY_LENGTHS = {1, 63, 4097};

    private static final Pattern LANE_GENERATED = LaneUnderTest.CPU_MLIR.laneGeneratedPattern();
    private static final Pattern COMPILE_DECISION = LaneUnderTest.CPU_MLIR.compileDecisionPattern();

    private static volatile boolean anyLaneGenerated = false;

    // ───────────────────────── BOOL / value data helpers ─────────────────────────

    /** Deterministic BOOL data, 0/1 as {@code long}. */
    private static long[] deterministicBool(int length, long seed) {
        Random random = new Random(seed);
        long[] data = new long[length];
        for (int i = 0; i < length; i++) data[i] = random.nextBoolean() ? 1L : 0L;
        return data;
    }

    private static INDArray fromBoolBits(long[] bits) {
        try (INDArray wide = Nd4j.createFromArray(bits.clone())) {
            return wide.castTo(DataType.BOOL);
        }
    }

    /** Forces the first four (when present) elements through all four (x, y)-independent truth
     *  assignments (FF/FT/TF/TT) so every binary row deterministically exercises every branch
     *  rather than hoping random fill does; the rest is random fill. */
    private static void forceTruthTable(long[] xBits, long[] yBits) {
        int len = xBits.length;
        if (len > 0) { xBits[0] = 0; yBits[0] = 0; }
        if (len > 1) { xBits[1] = 0; yBits[1] = 1; }
        if (len > 2) { xBits[2] = 1; yBits[2] = 0; }
        if (len > 3) { xBits[3] = 1; yBits[3] = 1; }
    }

    /**
     * Deterministic data for one of the ternary value/condition dtypes, with the first few
     * elements forced to the edge cases that matter for {@code truthy(x) = (x != 0)}: both zeros
     * (0.0 and -0.0, which compare equal under {@code !=} and are therefore both falsy) and NaN
     * (unordered under {@code !=}, therefore truthy) for the floating dtypes; a zero (falsy) and
     * a nonzero negative (truthy) for the integer dtypes. Used both for ternary VALUE data (test
     * D) and for the non-BOOL CONDITION data of both rows (test E) -- the same edge cases matter
     * for the condition truthy test regardless of which role the array plays.
     */
    private static INDArray deterministicValues(DataType dtype, int length, long seed) {
        Random random = new Random(seed);
        switch (dtype) {
            case BOOL: {
                // select/Where's BOOL-value signature (x, y, z all BOOL,
                // KernelSpecOpTable.cpp's integralSelectionSignature(KDT_BOOL))
                // -- same 0/1 long[]
                // + castTo(BOOL) pattern as fromBoolBits/deterministicBool, with
                // both truth values forced into the first two elements so a
                // length-1 case still gets a real (non-degenerate) bit.
                long[] data = new long[length];
                for (int i = 0; i < length; i++) data[i] = random.nextBoolean() ? 1L : 0L;
                if (length > 0) data[0] = 0L;
                if (length > 1) data[1] = 1L;
                try (INDArray w = Nd4j.createFromArray(data)) {
                    return w.castTo(DataType.BOOL);
                }
            }
            case FLOAT: {
                float[] data = new float[length];
                for (int i = 0; i < length; i++) data[i] = (float) ((random.nextDouble() * 2 - 1) * 1000.0);
                if (length > 0) data[0] = 0.0f;
                if (length > 1) data[1] = -0.0f;
                if (length > 2) data[2] = Float.NaN;
                if (length > 3) data[3] = Float.POSITIVE_INFINITY;
                return Nd4j.createFromArray(data);
            }
            case DOUBLE: {
                double[] data = new double[length];
                for (int i = 0; i < length; i++) data[i] = (random.nextDouble() * 2 - 1) * 1000.0;
                if (length > 0) data[0] = 0.0;
                if (length > 1) data[1] = -0.0;
                if (length > 2) data[2] = Double.NaN;
                if (length > 3) data[3] = Double.POSITIVE_INFINITY;
                // Nonzero only in DOUBLE: each reads as zero in FLOAT32, so a DOUBLE condition
                // converted to a narrower value type would select the other operand here.
                if (length > 4) data[4] = 1e-300;
                if (length > 5) data[5] = -1e-320;
                if (length > 6) data[6] = Double.MIN_VALUE;
                return Nd4j.createFromArray(data);
            }
            case LONG: {
                long[] data = new long[length];
                for (int i = 0; i < length; i++) data[i] = random.nextLong() % 1_000_000L;
                if (length > 0) data[0] = 0L;
                if (length > 1) data[1] = -1L;
                if (length > 2) data[2] = Long.MIN_VALUE;
                return Nd4j.createFromArray(data);
            }
            default: { // INT32
                long[] wide = new long[length];
                for (int i = 0; i < length; i++) wide[i] = random.nextInt(2_000_001) - 1_000_000;
                if (length > 0) wide[0] = 0L;
                if (length > 1) wide[1] = -1L;
                try (INDArray w = Nd4j.createFromArray(wide)) {
                    return w.castTo(DataType.INT32);
                }
            }
        }
    }

    // ───────────────────────── Test A: boolean_and / boolean_or / boolean_xor ────────────

    enum LogicalOp { BOOLEAN_AND, BOOLEAN_OR, BOOLEAN_XOR }

    private static String rowName(LogicalOp op) {
        switch (op) {
            case BOOLEAN_AND: return "boolean_and";
            case BOOLEAN_OR: return "boolean_or";
            case BOOLEAN_XOR: return "boolean_xor";
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    private static SDVariable applyLogical(LogicalOp op, SameDiff sd, SDVariable x, SDVariable y) {
        switch (op) {
            case BOOLEAN_AND: return sd.math().and("out", x, y);
            case BOOLEAN_OR: return sd.math().or("out", x, y);
            case BOOLEAN_XOR: return sd.math().xor("out", x, y);
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    static final class LogicalCase {
        final LogicalOp op;
        final long length;

        LogicalCase(LogicalOp op, long length) {
            this.op = op;
            this.length = length;
        }

        @Override
        public String toString() {
            return op + "_L" + length;
        }
    }

    static Stream<LogicalCase> logicalCases() {
        List<LogicalCase> cases = new ArrayList<>();
        for (LogicalOp op : LogicalOp.values()) for (long length : LENGTHS) cases.add(new LogicalCase(op, length));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("logicalCases")
    @DisplayName("boolean_and/or/xor: every truth-table combination forced, plus random fill")
    void testLogicalRows(LogicalCase c) {
        int len = (int) c.length;
        long[] xBits = deterministicBool(len, c.op.ordinal() * 1_000_003L + c.length);
        long[] yBits = deterministicBool(len, c.op.ordinal() * 7_000_001L + c.length + 17);
        forceTruthTable(xBits, yBits);

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.BOOL, c.length);
            SDVariable y = sd.placeHolder("y", DataType.BOOL, c.length);
            applyLogical(c.op, sd, x, y);
            sd.setOutputs("out");
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromBoolBits(xBits));
        placeholders.put("y", fromBoolBits(yBits));
        try {
            runBoolParityCase(c.toString(), rowName(c.op), factory, placeholders, "out");
        } finally {
            placeholders.get("x").close();
            placeholders.get("y").close();
        }
    }

    // ───────────────────────── Test B: boolean_not (unary) ─────────────────────────

    static final class UnaryCase {
        final long length;

        UnaryCase(long length) {
            this.length = length;
        }

        @Override
        public String toString() {
            return "boolean_not_L" + length;
        }
    }

    static Stream<UnaryCase> unaryCases() {
        List<UnaryCase> cases = new ArrayList<>();
        for (long length : LENGTHS) cases.add(new UnaryCase(length));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("unaryCases")
    @DisplayName("boolean_not (!x): every representative length, both truth values forced")
    void testBooleanNot(UnaryCase c) {
        int len = (int) c.length;
        long[] xBits = deterministicBool(len, c.length * 3_000_017L);
        if (len > 0) xBits[0] = 0;
        if (len > 1) xBits[1] = 1;

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.BOOL, c.length);
            sd.booleanNot("out", x);
            sd.setOutputs("out");
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromBoolBits(xBits));
        try {
            runBoolParityCase(c.toString(), "boolean_not", factory, placeholders, "out");
        } finally {
            placeholders.get("x").close();
        }
    }

    // ───────────────────────── Test C: COMPARISON rows on BOOL operands ──────────────────

    enum CompareOp { GREATER, GREATER_EQUAL, LESS, LESS_EQUAL, EQUALS, NOT_EQUALS }

    private static String rowName(CompareOp op) {
        switch (op) {
            case GREATER: return "greater";
            case GREATER_EQUAL: return "greater_equal";
            case LESS: return "less";
            case LESS_EQUAL: return "less_equal";
            case EQUALS: return "equals";
            case NOT_EQUALS: return "not_equals";
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    private static SDVariable applyCompare(CompareOp op, SameDiff sd, SDVariable x, SDVariable y) {
        switch (op) {
            case GREATER: return sd.gt("out", x, y);
            case GREATER_EQUAL: return sd.gte("out", x, y);
            case LESS: return sd.lt("out", x, y);
            // sd.lte(...)'s x/y are NDARRAY (not NUMERIC) in SDBaseOps.kt, matching its
            // gt/gte/lt/eq/neq siblings and native less_equal's DECLARE_TYPES
            // (libnd4j/include/ops/declarable/generic/broadcastable/less_equal.cpp:51-57,
            // setAllowedInputTypes(0, ANY) / (1, ANY)) -- SDBaseOps.java regenerated via
            // codegen/op-codegen's CLI (namespace "base") so the public API accepts BOOL
            // operands directly; no bypass needed.
            case LESS_EQUAL: return sd.lte("out", x, y);
            case EQUALS: return sd.eq("out", x, y);
            case NOT_EQUALS: return sd.neq("out", x, y);
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    static final class CompareCase {
        final CompareOp op;
        final long length;

        CompareCase(CompareOp op, long length) {
            this.op = op;
            this.length = length;
        }

        @Override
        public String toString() {
            return op + "_BOOL_L" + length;
        }
    }

    static Stream<CompareCase> compareCases() {
        List<CompareCase> cases = new ArrayList<>();
        for (CompareOp op : CompareOp.values()) for (long length : LENGTHS) cases.add(new CompareCase(op, length));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("compareCases")
    @DisplayName("greater/greater_equal/less/less_equal/equals/not_equals: BOOL operands, BOOL out")
    void testCompareRows(CompareCase c) {
        int len = (int) c.length;
        long[] xBits = deterministicBool(len, c.op.ordinal() * 11_000_003L + c.length);
        long[] yBits = deterministicBool(len, c.op.ordinal() * 13_000_001L + c.length + 29);
        forceTruthTable(xBits, yBits);

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.BOOL, c.length);
            SDVariable y = sd.placeHolder("y", DataType.BOOL, c.length);
            applyCompare(c.op, sd, x, y);
            sd.setOutputs("out");
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromBoolBits(xBits));
        placeholders.put("y", fromBoolBits(yBits));
        try {
            runBoolParityCase(c.toString(), rowName(c.op), factory, placeholders, "out");
        } finally {
            placeholders.get("x").close();
            placeholders.get("y").close();
        }
    }

    // ───── Test D: select / Where, BOOL condition, FLOAT/DOUBLE/INT32/INT64 values ─────

    enum TernaryOp { SELECT, WHERE }

    static final class SelectWhereCase {
        final TernaryOp op;
        final DataType valueType;
        final long length;

        SelectWhereCase(TernaryOp op, DataType valueType, long length) {
            this.op = op;
            this.valueType = valueType;
            this.length = length;
        }

        @Override
        public String toString() {
            return op + "_boolCond_" + valueType + "_L" + length;
        }
    }

    static Stream<SelectWhereCase> selectWhereCases() {
        List<SelectWhereCase> cases = new ArrayList<>();
        DataType[] valueTypes = {DataType.FLOAT, DataType.DOUBLE, DataType.INT32, DataType.INT64, DataType.BOOL};
        for (TernaryOp op : TernaryOp.values())
            for (DataType valueType : valueTypes)
                for (long length : TERNARY_LENGTHS)
                    cases.add(new SelectWhereCase(op, valueType, length));
        return cases.stream();
    }

    /**
     * Both rows with the condition held as BOOL; test E holds it as INT32 and as FLOAT.
     *
     * <p>{@code DataType.BOOL} in {@link #selectWhereCases} exercises x/y/z all BOOL -- the
     * body-described BOOL-value signature ({@code integralSelectionSignature(KDT_BOOL)}),
     * which runs unconditionally with no
     * separate unblock gating it. That row runs the same INTEGRAL
     * compute/value path as the I8..U64 rows above it (not the predicate/truthy path -- the
     * condition here is still BOOL and still goes through {@code predicateInputs}/rawTruthiness
     * exactly as the FLOAT/DOUBLE/INT32/INT64 cases above do; only x/y/z's storage type changes).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("selectWhereCases")
    @DisplayName("select/Where: BOOL condition, FLOAT/DOUBLE/INT32/INT64/BOOL values")
    void testSelectAndWhereBoolCondition(SelectWhereCase c) {
        int len = (int) c.length;
        long[] condBits = deterministicBool(len, c.op.ordinal() * 17_000_003L + c.valueType.ordinal() * 19 + c.length);
        if (len > 0) condBits[0] = 0;
        if (len > 1) condBits[1] = 1;

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable cond = sd.placeHolder("cond", DataType.BOOL, c.length);
            SDVariable x = sd.placeHolder("x", c.valueType, c.length);
            SDVariable y = sd.placeHolder("y", c.valueType, c.length);
            if (c.op == TernaryOp.SELECT) {
                new Select(sd, new SDVariable[]{cond, x, y}).outputVariable().rename("out");
            } else {
                sd.where("out", x, y, cond);
            }
            sd.setOutputs("out");
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("cond", fromBoolBits(condBits));
        placeholders.put("x", deterministicValues(c.valueType, len, c.length * 23_000_001L + c.op.ordinal()));
        placeholders.put("y", deterministicValues(c.valueType, len, c.length * 29_000_003L + c.op.ordinal() + 7));
        try {
            runBoolParityCase(c.toString(), c.op == TernaryOp.SELECT ? "select" : "Where", factory, placeholders, "out");
        } finally {
            placeholders.get("cond").close();
            placeholders.get("x").close();
            placeholders.get("y").close();
        }
    }

    // ───── Test E: select / Where, condition held as INT32, FLOAT and DOUBLE (truthy = x != 0) ─────

    static final class WhereConditionCase {
        final TernaryOp op;
        final DataType conditionType;
        final DataType valueType;
        final long length;

        WhereConditionCase(TernaryOp op, DataType conditionType, DataType valueType, long length) {
            this.op = op;
            this.conditionType = conditionType;
            this.valueType = valueType;
            this.length = length;
        }

        String row() {
            return op == TernaryOp.SELECT ? "select" : "Where";
        }

        @Override
        public String toString() {
            return row() + "_" + conditionType + "Cond_" + valueType + "_L" + length;
        }
    }

    static Stream<WhereConditionCase> whereConditionCases() {
        List<WhereConditionCase> cases = new ArrayList<>();
        DataType[] conditionTypes = {DataType.INT32, DataType.FLOAT};
        DataType[] valueTypes = {DataType.FLOAT, DataType.DOUBLE, DataType.INT32, DataType.INT64};
        // Where first: its cases keep the invocation indices they had before select joined.
        for (TernaryOp op : new TernaryOp[] {TernaryOp.WHERE, TernaryOp.SELECT})
            for (DataType conditionType : conditionTypes)
                for (DataType valueType : valueTypes)
                    for (long length : TERNARY_LENGTHS)
                        cases.add(new WhereConditionCase(op, conditionType, valueType, length));
        // A DOUBLE condition, after the cases above so those keep their invocation indices.
        for (TernaryOp op : new TernaryOp[] {TernaryOp.WHERE, TernaryOp.SELECT})
            for (DataType valueType : valueTypes)
                for (long length : TERNARY_LENGTHS)
                    cases.add(new WhereConditionCase(op, DataType.DOUBLE, valueType, length));
        return cases.stream();
    }

    /**
     * The condition slot of both rows is any common type ({@code truthSelectionSignatures()}:
     * {@code KDT_COMMON_TYPES} beside every value type), so INT32, FLOAT and DOUBLE are each
     * a condition both rows compile regardless of the value dtype tested here. A DOUBLE
     * condition beside FLOAT or integer values is tested in DOUBLE: its data holds 1e-300,
     * -1e-320 and {@code Double.MIN_VALUE}, nonzero only at that width. Native
     * {@code select} and {@code Where} read the condition through the same
     * {@code cond != 0} in the condition's own type, so the two rows are one selection that
     * differs only in how the condition aligns with the values.
     *
     * <p>{@link #deterministicValues} forces the truthy edge cases the condition data must cover
     * regardless of its role: both zeros (0.0 and -0.0, both falsy because {@code -0.0 != 0.0}
     * is false) and NaN (truthy because {@code NaN != 0.0} is true, unordered) for a FLOAT
     * condition; a zero (falsy) and a nonzero negative (truthy) for an INT32 condition. The
     * expected output comes entirely from the native CPU oracle's own {@code truthy()} formula
     * (same {@code x != 0} the KernelSpec body computes) -- this class does not hand-derive which
     * rows should be true or false, so it cannot pass on a hand-derived expectation being wrong
     * in the same way the implementation is wrong.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("whereConditionCases")
    @DisplayName("select/Where: INT32, FLOAT and DOUBLE condition (truthy = x != 0, including -0.0 and NaN)")
    void testWhereNonBoolCondition(WhereConditionCase c) {
        int len = (int) c.length;
        INDArray condition = deterministicValues(c.conditionType, len,
                c.conditionType.ordinal() * 31_000_001L + c.valueType.ordinal() * 37 + c.length);
        INDArray x = deterministicValues(c.valueType, len, c.length * 41_000_003L + c.conditionType.ordinal());
        INDArray y = deterministicValues(c.valueType, len, c.length * 43_000_001L + c.conditionType.ordinal() + 11);

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable cond = sd.placeHolder("cond", c.conditionType, c.length);
            SDVariable xVar = sd.placeHolder("x", c.valueType, c.length);
            SDVariable yVar = sd.placeHolder("y", c.valueType, c.length);
            if (c.op == TernaryOp.SELECT) {
                new Select(sd, new SDVariable[]{cond, xVar, yVar}).outputVariable().rename("out");
                sd.setOutputs("out");
                return sd;
            }
            // sd.where(...)'s condition is NDARRAY (not BOOL) in SDBaseOps.kt, matching
            // native Where's DECLARE_TYPES (libnd4j/include/ops/declarable/generic/
            // boolean/where.cpp:209-214, setAllowedInputTypes(0, ANY)) and
            // helpers/cpu/where.cpp's conditionAt<C> (cond != (C)0 in the condition's own
            // dtype) -- SDBaseOps.java regenerated via codegen/op-codegen's CLI (namespace
            // "base") so the public API accepts any non-bool condition directly; no
            // bypass needed.
            sd.where("out", xVar, yVar, cond);
            sd.setOutputs("out");
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("cond", condition);
        placeholders.put("x", x);
        placeholders.put("y", y);
        try {
            runBoolParityCase(c.toString(), c.row(), factory, placeholders, "out");
        } finally {
            placeholders.get("cond").close();
            placeholders.get("x").close();
            placeholders.get("y").close();
        }
    }

    // ───────────────────────── Test F: one strided/permuted view operand ─────────────────

    /**
     * One operand is a transposed (non-contiguous) view over a contiguous BOOL base buffer,
     * rather than a freshly materialized contiguous array -- proving the lane (or its native
     * fallback, when the segment is not claimed by "MLIR CPU JIT") reads a BOOL operand through
     * its real strides rather than assuming a flat, contiguous layout.
     */
    @Test
    @DisplayName("boolean_and: one transposed (non-contiguous) BOOL operand")
    void testTransposedBoolOperandView() {
        final int rows = 5;
        final int cols = 7;
        long[] baseBits = deterministicBool(rows * cols, 777_001L);
        long[] yBits = deterministicBool(cols * rows, 777_002L);

        INDArray baseX = fromBoolBits(baseBits).reshape(rows, cols);
        INDArray transposedX = baseX.transpose(); // view: shape [cols, rows], non-contiguous
        INDArray y = fromBoolBits(yBits).reshape(cols, rows);

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.BOOL, cols, rows);
            SDVariable yVar = sd.placeHolder("y", DataType.BOOL, cols, rows);
            sd.math().and("out", x, yVar);
            sd.setOutputs("out");
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", transposedX);
        placeholders.put("y", y);
        try {
            runBoolParityCase("boolean_and_transposed_view", "boolean_and", factory, placeholders, "out");
        } finally {
            baseX.close();
            y.close();
        }
    }

    // ───────────────────────── Test G: a comparison feeding a Where condition ────────────

    /**
     * {@code cond}'s producer ({@code greater}) and {@code Where}'s consumer are adjacent
     * elementwise rows admitted into the same shape-keyed segment: the central segment admission
     * (GraphBackend's default {@code canFuseSegment}, through {@code kernelLaneSegmentRejection})
     * groups any contiguous run of admitted slots regardless of KernelCategory, so a backend
     * claiming this segment can hand the comparison's raw i1 predicate value straight to Where's
     * condition as a forwarded internal edge (the central dispatcher's {@code DispatchIO} hands a
     * same-segment producer's value directly to its consumer) instead of round-tripping it
     * through a materialized one-byte BOOL tensor. Every other case in this class reads its BOOL
     * operand from a placeholder on both ends of a link; this is the one shape that exercises the
     * i1-compute/i8-storage boundary purely between two fused KernelExpr rows.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("comparisonFeedsWhereCases")
    @DisplayName("comparison output feeds Where's condition directly (fused producer/consumer)")
    void testComparisonFeedsWhere(ComparisonFeedsWhereCase c) {
        int len = (int) c.length;
        INDArray a = deterministicValues(DataType.FLOAT, len, c.length * 53_000_003L + 1);
        INDArray b = deterministicValues(DataType.FLOAT, len, c.length * 59_000_001L + 2);
        INDArray x = deterministicValues(c.valueType, len, c.length * 61_000_003L + 3);
        INDArray y = deterministicValues(c.valueType, len, c.length * 67_000_001L + 4);

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable aVar = sd.placeHolder("a", DataType.FLOAT, c.length);
            SDVariable bVar = sd.placeHolder("b", DataType.FLOAT, c.length);
            SDVariable xVar = sd.placeHolder("x", c.valueType, c.length);
            SDVariable yVar = sd.placeHolder("y", c.valueType, c.length);
            SDVariable cond = sd.gt("cond", aVar, bVar);
            sd.where("out", xVar, yVar, cond);
            sd.setOutputs("out");
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("a", a);
        placeholders.put("b", b);
        placeholders.put("x", x);
        placeholders.put("y", y);
        try {
            runBoolParityCase(c.toString(), new String[] {"greater", "Where"}, factory, placeholders, "out");
        } finally {
            a.close();
            b.close();
            x.close();
            y.close();
        }
    }

    static final class ComparisonFeedsWhereCase {
        final DataType valueType;
        final long length;

        ComparisonFeedsWhereCase(DataType valueType, long length) {
            this.valueType = valueType;
            this.length = length;
        }

        @Override
        public String toString() {
            return "greater_feeds_Where_" + valueType + "_L" + length;
        }
    }

    static Stream<ComparisonFeedsWhereCase> comparisonFeedsWhereCases() {
        List<ComparisonFeedsWhereCase> cases = new ArrayList<>();
        for (DataType valueType : new DataType[] {DataType.FLOAT, DataType.DOUBLE, DataType.INT32}) {
            for (long length : TERNARY_LENGTHS) {
                cases.add(new ComparisonFeedsWhereCase(valueType, length));
            }
        }
        return cases.stream();
    }

    // ───────────────────────── Test H: BOOL in/out of a multi-op fused chain ─────────────

    /**
     * Three LOGICAL rows chained in one graph -- {@code not(x)}, {@code or(y, z)}, then {@code
     * and(not(x), or(y, z))} -- so both inner results are simultaneously a BOOL OUTPUT of their
     * own producing row and a BOOL INPUT to the final {@code and} row. The central segment
     * admission (GraphBackend's default {@code canFuseSegment}, through
     * {@code kernelLaneSegmentRejection}) groups any contiguous run of admitted slots into one
     * segment regardless of KernelCategory, so a backend that claims this segment keeps every
     * intermediate i1 value live across all three rows (the central dispatcher's
     * {@code DispatchIO} forwards a same-segment producer's value directly to its consumer)
     * rather than materializing {@code boolean_not}'s
     * and {@code boolean_or}'s BOOL output to memory and reloading it. This is the one case in the
     * class where a BOOL value is never read from a placeholder on both ends of a link, proving
     * the i1-compute/i8-storage boundary is correct purely between fused KernelExpr rows.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("fusedBooleanChainCases")
    @DisplayName("boolean chain: and(not(x), or(y, z)) -- BOOL flows producer-to-consumer, never through a placeholder")
    void testFusedBooleanChain(FusedBooleanChainCase c) {
        int len = (int) c.length;
        long[] xBits = deterministicBool(len, c.length * 71_000_003L + 1);
        long[] yBits = deterministicBool(len, c.length * 73_000_001L + 2);
        long[] zBits = deterministicBool(len, c.length * 79_000_003L + 3);
        forceTruthTable(xBits, yBits);
        if (len > 0) zBits[0] = 1L;
        if (len > 1) zBits[1] = 0L;

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.BOOL, c.length);
            SDVariable y = sd.placeHolder("y", DataType.BOOL, c.length);
            SDVariable z = sd.placeHolder("z", DataType.BOOL, c.length);
            SDVariable notX = sd.booleanNot("notX", x);
            SDVariable orYZ = sd.math().or("orYZ", y, z);
            sd.math().and("out", notX, orYZ);
            sd.setOutputs("out");
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromBoolBits(xBits));
        placeholders.put("y", fromBoolBits(yBits));
        placeholders.put("z", fromBoolBits(zBits));
        try {
            runBoolParityCase(c.toString(), new String[] {"boolean_not", "boolean_or", "boolean_and"},
                    factory, placeholders, "out");
        } finally {
            placeholders.get("x").close();
            placeholders.get("y").close();
            placeholders.get("z").close();
        }
    }

    static final class FusedBooleanChainCase {
        final long length;

        FusedBooleanChainCase(long length) {
            this.length = length;
        }

        @Override
        public String toString() {
            return "fusedBooleanChain_and_not_or_L" + length;
        }
    }

    static Stream<FusedBooleanChainCase> fusedBooleanChainCases() {
        List<FusedBooleanChainCase> cases = new ArrayList<>();
        for (long length : LENGTHS) {
            cases.add(new FusedBooleanChainCase(length));
        }
        return cases.stream();
    }

    /**
     * At least one case above must actually be generated from its KernelSpec by the CPU-MLIR
     * lane. If the whole class passes on bit-exactness alone because oneDNN/ACL (or no backend)
     * claimed every segment, that is a real coverage gap to escalate, not a silent pass -- mirrors
     * {@link CpuMlirKernelExprLaneParityTest#atLeastOneLaneRan()}.
     */
    @Test
    void atLeastOneBoolLaneRan() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        assertTrue(anyLaneGenerated,
                "no case above was ever generated from its KernelSpec by the CPU-MLIR lane "
                        + "(CpuKernelExprLane.cpp) -- either MlirCpuGraphBackend never resolved on this build, "
                        + "or oneDNN/ACL claimed every elementwise segment ahead of it. Run the other cases first.");
    }

    // ── Harness ─────────────────────────────────────────────────────────────────

    /**
     * Runs {@code factory}'s graph once eagerly (DSP off, helpers off) as the native oracle, then
     * again through DSP with "MLIR CPU JIT" named and overridden onto every segment, asserting
     * raw-bit exactness against the oracle for the warm-up and every replay iteration. Helpers
     * stay off for the whole method (see the class javadoc): none of the ops this class tests are
     * reachable through a vendor eager override with the dtypes used here, so there is no
     * warm-up-vs-reference divergence risk to guard against the way
     * {@link CpuMlirKernelExprLaneParityTest}'s TANH case must.
     */
    private void runBoolParityCase(String label, String kernelSpec, Supplier<SameDiff> factory,
            Map<String, INDArray> placeholders, String outputName) {
        runBoolParityCase(label, new String[] {kernelSpec}, factory, placeholders, outputName);
    }

    /**
     * Overload for a case whose segment fuses more than one KernelSpec row together (a producer
     * row's BOOL result consumed directly by another row in the same segment, never materialized
     * through a placeholder on both ends). Every name in {@code kernelSpecs} must have logged its
     * own "generated from KernelSpec" diagnostic whenever the segment is attributed to
     * "MLIR CPU JIT", proving the whole chain ran through the lane rather than only its last row.
     */
    private void runBoolParityCase(String label, String[] kernelSpecs, Supplier<SameDiff> factory,
            Map<String, INDArray> placeholders, String outputName) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");

        Environment env = Nd4j.getEnvironment();
        boolean helpersBefore = env.helpersAllowed();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        try {
            INDArray expected;
            try (SameDiff reference = factory.get()) {
                InferenceSession.setDynamicShapePlanEnabled(false);
                expected = reference.output(placeholders, outputName).get(outputName).dup();
            }

            try (SameDiff sd = factory.get()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                DspDiagnostics.clear();
                DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FALLBACK);
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                INDArray warm = sd.output(placeholders, outputName).get(outputName);
                assertRawBitExact(label + " warm-up", expected, warm);

                DspHandle handle = sd.dsp();
                DspPlanCompilation.requireCompiled(handle, label + " warm-up before MLIR override");
                DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
                for (int i = 0; i < handle.numSegments(); i++) {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                    handle.invalidateSegmentCache(i);
                }

                // The call that first recompiles under the override only warms up and compiles
                // the segment; it does not itself run the MLIR lane. Absorb that call here so
                // every iteration below (including iteration 0) is a genuine post-override run.
                DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(placeholders, outputName).get(outputName), label + " settle after MLIR override");

                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    INDArray actual = sd.output(placeholders, outputName).get(outputName);
                    assertRawBitExact(label + " iteration=" + iteration, expected, actual);
                }

                String diagnostics = DspDiagnostics.getJsonReport();
                for (String kernelSpec : kernelSpecs) {
                    assertLaneGeneratedWhenMlirCompiled(label, kernelSpec, handle, diagnostics);
                }
            } finally {
                expected.close();
            }
        } finally {
            env.allowHelpers(helpersBefore);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Only when the DSP handle shows "MLIR CPU JIT" actually compiled this op's segment does the
     * CpuKernelExprLane generation diagnostic become mandatory; oneDNN/ACL/native winning
     * resolution for this op is not a lane failure.
     */
    private static void assertLaneGeneratedWhenMlirCompiled(String label, String kernelSpec, DspHandle handle,
            String diagnosticJson) {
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

        Set<String> generated = new LinkedHashSet<>();
        Matcher matcher = LANE_GENERATED.matcher(diagnosticJson == null ? "" : diagnosticJson);
        while (matcher.find()) {
            generated.add(matcher.group(1) + "<-" + matcher.group(2));
            if (matcher.group(2).equals(kernelSpec)) {
                anyLaneGenerated = true;
                assertNoSilentFallbackWithinMlirSegment(label, diagnosticJson);
                return;
            }
        }
        fail(label + ": MLIR CPU JIT compiled this op's segment but no slot was generated from KernelSpec "
                + kernelSpec + " through CpuKernelExprLane. Lane-generated slots: " + generated
                + " Compile decisions: " + compileDecisions(diagnosticJson));
    }

    /**
     * An MLIR-compiled segment must never contain an elementwise op that did not log "generated
     * from KernelSpec" -- that combination means a decline was papered over instead of failing
     * the module (the banned hand-written-fallback pattern); mirrors
     * {@code CpuMlirKernelExprLaneParityTest#assertNoSilentFallbackWithinMlirSegment}.
     */
    private static void assertNoSilentFallbackWithinMlirSegment(String label, String diagnosticJson) {
        List<String> decisions = compileDecisions(diagnosticJson);
        assertTrue(decisions.isEmpty(),
                label + ": segment was attributed to the CPU-MLIR lane but the diagnostics also logged a "
                        + "decline/fallback decision in the same run: " + decisions + ". An MLIR-compiled segment "
                        + "must never contain an elementwise op that did not log \"generated from KernelSpec\".");
    }

    private static List<String> compileDecisions(String diagnosticJson) {
        Set<String> decisions = new LinkedHashSet<>();
        if (diagnosticJson == null) return new ArrayList<>(decisions);
        Matcher matcher = COMPILE_DECISION.matcher(diagnosticJson);
        while (matcher.find()) {
            decisions.add(matcher.group());
        }
        return new ArrayList<>(decisions);
    }

    /**
     * Raw-bit comparison across every dtype this class produces: FLOAT/DOUBLE compare via their
     * raw IEEE-754 bit patterns (so a NaN or -0.0 divergence is caught exactly, the same
     * motivation as {@code CpuMlirKernelExprLaneParityTest#assertBitExact}), everything else
     * (BOOL/INT32/INT64) compares via {@code getLong} (the same exact-long comparison
     * {@link TritonBoolRawBitParityTest#assertTritonMatchesNativeLong} uses for its all-BOOL
     * outputs).
     */
    private static void assertRawBitExact(String context, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        INDArray expC = expected.ordering() == 'c' ? expected : expected.dup('c');
        INDArray actC = actual.ordering() == 'c' ? actual : actual.dup('c');
        try {
            DataType dtype = expC.dataType();
            long length = expC.length();
            int mismatches = 0;
            StringBuilder report = new StringBuilder();
            for (long i = 0; i < length; i++) {
                boolean equal;
                String expectedStr;
                String actualStr;
                if (dtype == DataType.FLOAT) {
                    int e = Float.floatToRawIntBits(expC.getFloat(i));
                    int a = Float.floatToRawIntBits(actC.getFloat(i));
                    equal = e == a;
                    expectedStr = expC.getFloat(i) + " (0x" + Integer.toHexString(e) + ")";
                    actualStr = actC.getFloat(i) + " (0x" + Integer.toHexString(a) + ")";
                } else if (dtype == DataType.DOUBLE) {
                    long e = Double.doubleToRawLongBits(expC.getDouble(i));
                    long a = Double.doubleToRawLongBits(actC.getDouble(i));
                    equal = e == a;
                    expectedStr = expC.getDouble(i) + " (0x" + Long.toHexString(e) + ")";
                    actualStr = actC.getDouble(i) + " (0x" + Long.toHexString(a) + ")";
                } else {
                    long e = expC.getLong(i);
                    long a = actC.getLong(i);
                    equal = e == a;
                    expectedStr = Long.toString(e);
                    actualStr = Long.toString(a);
                }
                if (!equal && mismatches++ < REPORTED_MISMATCHES) {
                    report.append("\n  [").append(i).append("] native=").append(expectedStr)
                            .append(" compiled=").append(actualStr);
                }
            }
            if (mismatches > 0) {
                fail(context + ": compiled output is not bit-exact with native in " + mismatches + "/" + length
                        + " elements:" + report);
            }
        } finally {
            if (expC != expected) expC.close();
            if (actC != actual) actC.close();
        }
    }
}
