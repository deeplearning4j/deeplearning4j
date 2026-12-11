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
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Raw-bit parity gate for the BOOL rows admitted into the shared-catalog Triton ELEMENTWISE
 * lane (KernelSpecOpTable.cpp, confirmed by reading the table directly). BOOL's admission is
 * narrower than the integer types: the bitwise rows ({@code bitwise_and}/{@code bitwise_or}/
 * {@code bitwise_xor}/{@code shift_bits}/{@code rshift_bits}/{@code toggle_bits}) all declare
 * {@code dtypes(KDT_INTEGER_TYPES)}, which excludes BOOL by construction (KernelSpec.h:127-128),
 * and the legacy scalar-arithmetic rows ({@code add_scalar} etc.) declare
 * {@code KDT_FLOAT_TYPES | KDT_INTEGER_TYPES} — also BOOL-exclusive. What remains admitted for
 * BOOL is exactly:
 * <ul>
 *   <li>Logical: {@code boolean_and} / {@code boolean_or} / {@code boolean_xor}
 *       (binaryPredicateRow, LOGICAL category, {@code dtypes(KDT_COMMON_TYPES)}) and
 *       {@code boolean_not} (unary NOT, same family).</li>
 *   <li>Compare: {@code greater} / {@code greater_equal} / {@code less} / {@code less_equal}
 *       / {@code equals} / {@code not_equals} (binaryPredicateRow, COMPARISON category,
 *       {@code dtypes(KDT_COMMON_TYPES)}) — accepting BOOL operands directly (true &gt; false
 *       exactly as 1 &gt; 0), BOOL out.</li>
 *   <li>Select: the ternary {@code Where} row's {@code integral} signature
 *       ({@code selectionSignature(KDT_COMMON_TYPES, KDT_INTEGER_TYPES | KDT_BOOL)}) — x, y and
 *       the BOOL condition all exercised as BOOL here.</li>
 *   <li>{@code cast}: BOOL &lt;-&gt; INT32/INT64/UINT8 (plain 0/1 widening, {@code x != 0}
 *       narrowing) and BOOL &lt;-&gt; FLOAT/DOUBLE ({@code x != 0}, including the NaN/-0.0/inf
 *       edge cases the float-source cast-exactness rule singles out).</li>
 * </ul>
 *
 * <p>Oracle = native CUDA SLOT_BY_SLOT with platform helpers disabled
 * ({@code Environment.allowHelpers(false)}) per ADR-0141's "oracle = native op with helpers
 * OFF" — not a second DSP execution mode. {@link #assertActuallyCompiledInTriton} proves the
 * row actually compiled into a Triton island (island unit count &gt; 0, every segment
 * attributed to "Triton GPU") rather than having silently taken the ADR-0141 "supply"
 * (native-fallback) path while the test still passed on native-vs-native luck.
 *
 * <p>This class intentionally keeps its own private copy of the harness pattern used by
 * {@code TritonUnsignedIntegerRawBitParityTest} and {@code TritonReduceRawBitParityTest}
 * rather than sharing code across test classes, per house convention.
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=TritonBoolRawBitParityTest \
 *       -Dbackend.artifactId=nd4j-cuda-12.9 \
 *       2&gt;&amp;1 | tee /tmp/triton-bool-raw-bit-parity.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("Triton BOOL raw-bit parity against native CUDA (helpers off)")
public class TritonBoolRawBitParityTest {

    private static final int TRITON_STEPS = 3;
    private static final String TRITON_INCLUDE_TYPES = "ELEMENTWISE";
    /** Representative non-boundary lengths: 1 (scalar), 63/4097 (odd, non-power-of-two),
     *  256 (power-of-two / warp-multiple grid-stride boundary) — mirrors the UINT sibling. */
    private static final long[] LENGTHS = {1, 63, 256, 4097};

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    // ───────────────────────── BOOL data helpers ─────────────────────────

    /** Deterministic BOOL data. For {@code forTruthTable}, the first {@code min(4, length)}
     *  elements are forced through all four (lhs, rhs)-independent truth assignments in the
     *  caller-supplied {@code firstBits} slot plan (see below); every remaining element is
     *  random fill. Kept as a plain boolean-as-long array (0/1) so it can feed
     *  {@code Nd4j.createFromArray(long[]).castTo(BOOL)} exactly like the UINT harness. */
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
    public void testLogicalRows(LogicalCase c) {
        int len = (int) c.length;
        long[] xBits = deterministicBool(len, c.op.ordinal() * 1_000_003L + c.length);
        long[] yBits = deterministicBool(len, c.op.ordinal() * 7_000_001L + c.length + 17);
        // Force all four (x, y) truth combinations into the first 4 elements (when present) so
        // every row deterministically exercises FF/FT/TF/TT rather than hoping random fill does.
        if (len > 0) { xBits[0] = 0; yBits[0] = 0; }
        if (len > 1) { xBits[1] = 0; yBits[1] = 1; }
        if (len > 2) { xBits[2] = 1; yBits[2] = 0; }
        if (len > 3) { xBits[3] = 1; yBits[3] = 1; }

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.BOOL, c.length);
            SDVariable y = sd.placeHolder("y", DataType.BOOL, c.length);
            applyLogical(c.op, sd, x, y);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromBoolBits(xBits));
        placeholders.put("y", fromBoolBits(yBits));
        try {
            assertTritonMatchesNativeLong(c.toString(), rowName(c.op), factory, placeholders);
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
    public void testBooleanNot(UnaryCase c) {
        int len = (int) c.length;
        long[] xBits = deterministicBool(len, c.length * 3_000_017L);
        if (len > 0) xBits[0] = 0;
        if (len > 1) xBits[1] = 1;

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.BOOL, c.length);
            sd.booleanNot("out", x);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromBoolBits(xBits));
        try {
            assertTritonMatchesNativeLong(c.toString(), "boolean_not", factory, placeholders);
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
    public void testCompareRows(CompareCase c) {
        int len = (int) c.length;
        long[] xBits = deterministicBool(len, c.op.ordinal() * 11_000_003L + c.length);
        long[] yBits = deterministicBool(len, c.op.ordinal() * 13_000_001L + c.length + 29);
        if (len > 0) { xBits[0] = 0; yBits[0] = 0; }
        if (len > 1) { xBits[1] = 0; yBits[1] = 1; }
        if (len > 2) { xBits[2] = 1; yBits[2] = 0; }
        if (len > 3) { xBits[3] = 1; yBits[3] = 1; }

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.BOOL, c.length);
            SDVariable y = sd.placeHolder("y", DataType.BOOL, c.length);
            applyCompare(c.op, sd, x, y);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromBoolBits(xBits));
        placeholders.put("y", fromBoolBits(yBits));
        try {
            assertTritonMatchesNativeLong(c.toString(), rowName(c.op), factory, placeholders);
        } finally {
            placeholders.get("x").close();
            placeholders.get("y").close();
        }
    }

    // ───────────────────────── Test D: Where (ternary select), all-BOOL ──────────────────

    static final class SelectCase {
        final long length;

        SelectCase(long length) {
            this.length = length;
        }

        @Override
        public String toString() {
            return "Where_BOOL_L" + length;
        }
    }

    static Stream<SelectCase> selectCases() {
        List<SelectCase> cases = new ArrayList<>();
        for (long length : LENGTHS) cases.add(new SelectCase(length));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("selectCases")
    @DisplayName("Where (select): x, y and the condition are all BOOL")
    public void testSelect(SelectCase c) {
        int len = (int) c.length;
        long[] xBits = deterministicBool(len, c.length * 17_000_003L);
        long[] yBits = deterministicBool(len, c.length * 19_000_001L + 31);
        long[] condBits = new long[len];
        for (int i = 0; i < len; i++) condBits[i] = (i % 2 == 0) ? 1L : 0L;

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.BOOL, c.length);
            SDVariable y = sd.placeHolder("y", DataType.BOOL, c.length);
            SDVariable cond = sd.placeHolder("cond", DataType.BOOL, c.length);
            sd.where("out", x, y, cond);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromBoolBits(xBits));
        placeholders.put("y", fromBoolBits(yBits));
        placeholders.put("cond", fromBoolBits(condBits));
        try {
            assertTritonMatchesNativeLong(c.toString(), "Where", factory, placeholders);
        } finally {
            placeholders.get("x").close();
            placeholders.get("y").close();
            placeholders.get("cond").close();
        }
    }

    // ───────────────────────── Test E: cast, BOOL <-> {INT32, INT64, UINT8, FLOAT, DOUBLE} ─

    static final class CastCase {
        final DataType source;
        final DataType target;
        final long[] integers;
        final double[] floats;

        private CastCase(DataType source, DataType target, long[] integers, double[] floats) {
            this.source = source;
            this.target = target;
            this.integers = integers;
            this.floats = floats;
        }

        static CastCase integer(DataType source, DataType target, long... values) {
            return new CastCase(source, target, values, null);
        }

        static CastCase floating(DataType source, DataType target, double... values) {
            return new CastCase(source, target, null, values);
        }

        boolean sourceIsFloating() {
            return source == DataType.FLOAT || source == DataType.DOUBLE;
        }

        boolean targetIsFloating() {
            return target == DataType.FLOAT || target == DataType.DOUBLE;
        }

        INDArray input() {
            if (floats != null) {
                try (INDArray wide = Nd4j.createFromArray(floats.clone())) {
                    return wide.dataType() == source ? wide.dup() : wide.castTo(source);
                }
            }
            try (INDArray wide = Nd4j.createFromArray(integers.clone())) {
                return wide.dataType() == source ? wide.dup() : wide.castTo(source);
            }
        }

        long length() {
            return integers != null ? integers.length : floats.length;
        }

        @Override
        public String toString() {
            return "cast_" + source + "_to_" + target;
        }
    }

    static Stream<CastCase> castCases() {
        List<CastCase> cases = new ArrayList<>();
        // bool -> int: plain 0/1 widening.
        cases.add(CastCase.integer(DataType.BOOL, DataType.INT32, 0, 1));
        cases.add(CastCase.integer(DataType.BOOL, DataType.INT64, 0, 1));
        cases.add(CastCase.integer(DataType.BOOL, DataType.UINT8, 0, 1));
        // int -> bool: x != 0 (negative values count as nonzero too).
        cases.add(CastCase.integer(DataType.INT32, DataType.BOOL, 0, 1, -1, 7, -42));
        cases.add(CastCase.integer(DataType.INT64, DataType.BOOL, 0, 1, -1L, 123456789L, Long.MIN_VALUE));
        cases.add(CastCase.integer(DataType.UINT8, DataType.BOOL, 0, 1, 255));
        // bool -> float/double: plain 0.0/1.0 widening.
        cases.add(CastCase.integer(DataType.BOOL, DataType.FLOAT, 0, 1));
        cases.add(CastCase.integer(DataType.BOOL, DataType.DOUBLE, 0, 1));
        // float/double -> bool: x != 0, including the NaN/-0.0/+-inf edge cases the
        // cast-exactness rule calls out by name for float sources, even though that rule's text
        // targets int destinations — the oracle comparison below is what actually proves
        // Triton's behavior here, not a hand-derived expectation.
        cases.add(CastCase.floating(DataType.DOUBLE, DataType.BOOL,
                0.0, -0.0, 1.0, -1.0, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, 1e-300));
        cases.add(CastCase.floating(DataType.FLOAT, DataType.BOOL,
                0.0f, -0.0f, 1.0f, -1.0f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("castCases")
    @DisplayName("cast: BOOL<->INT32/INT64/UINT8 (0/1, x!=0) and BOOL<->FLOAT/DOUBLE (x!=0)")
    public void testCast(CastCase c) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(),
                "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean helpersBefore = environment.helpersAllowed();
        boolean compileAllBefore = environment.tritonCompileAll();
        boolean alwaysCompileBefore = environment.tritonAlwaysCompile();
        String includeBefore = environment.tritonIncludeTypes();
        try (INDArray input = c.input()) {
            INDArray reference;
            environment.allowHelpers(false);
            try (SameDiff nativeGraph = castGraph(c)) {
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                reference = nativeGraph.output(Map.of("input", input), "output").get("output").dup();
            } finally {
                environment.allowHelpers(helpersBefore);
            }
            try {
                environment.setTritonCompileAll(true);
                environment.setTritonAlwaysCompile(true);
                environment.setTritonIncludeTypes(TRITON_INCLUDE_TYPES);
                try (SameDiff tritonGraph = castGraph(c)) {
                    tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                    for (int step = 0; step < TRITON_STEPS; step++) {
                        INDArray actual = tritonGraph.output(Map.of("input", input), "output").get("output");
                        assertEquals(c.target, actual.dataType(), c + " TRITON step " + step + " output type");
                        assertEquals(reference.length(), actual.length(), c + " TRITON step " + step + " length");
                        for (int i = 0; i < reference.length(); i++) {
                            if (c.targetIsFloating()) {
                                long nativeBits = Double.doubleToRawLongBits(reference.getDouble(i));
                                long tritonBits = Double.doubleToRawLongBits(actual.getDouble(i));
                                assertEquals(nativeBits, tritonBits, c + " step " + step + " element " + i
                                        + ": native=" + reference.getDouble(i) + " triton=" + actual.getDouble(i));
                            } else {
                                assertEquals(reference.getLong(i), actual.getLong(i), c + " step " + step
                                        + " element " + i + ": native=" + reference.getLong(i)
                                        + " triton=" + actual.getLong(i));
                            }
                        }
                    }
                    assertActuallyCompiledInTriton(c.toString(), tritonGraph, "cast");
                }
            } finally {
                environment.setTritonCompileAll(compileAllBefore);
                environment.setTritonAlwaysCompile(alwaysCompileBefore);
                environment.setTritonIncludeTypes(includeBefore);
                reference.close();
            }
        }
    }

    private static SameDiff castGraph(CastCase c) {
        SameDiff graph = SameDiff.create();
        graph.placeHolder("input", c.source, c.length()).castTo("output", c.target);
        return graph;
    }

    // ───────────────────────── shared harness (private copy, see class javadoc) ──────────

    /** Native SLOT_BY_SLOT reference, platform helpers OFF (ADR-0141's oracle), vs TRITON-mode
     *  raw bits, replayed {@link #TRITON_STEPS} times. Every output row in this class is BOOL
     *  storage, so a direct {@code long ==} compare via {@code INDArray.getLong} (0/1) is
     *  exact. */
    private void assertTritonMatchesNativeLong(String label, String opName, Supplier<SameDiff> factory,
            Map<String, INDArray> placeholders) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "raw-bit parity targets native CUDA — skipping without CUDA");
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton unavailable — skipping");

        Environment env = Nd4j.getEnvironment();
        boolean helpersBefore = env.helpersAllowed();
        long[] reference;
        try {
            env.allowHelpers(false);
            try (SameDiff nativeGraph = factory.get()) {
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                reference = nativeGraph.output(placeholders, "out").get("out").dup().data().asLong();
            }
        } finally {
            env.allowHelpers(helpersBefore);
        }

        boolean compileAllBefore = env.tritonCompileAll();
        boolean alwaysCompileBefore = env.tritonAlwaysCompile();
        String includeBefore = env.tritonIncludeTypes();
        try {
            env.setTritonCompileAll(true);
            env.setTritonAlwaysCompile(true);
            env.setTritonIncludeTypes(TRITON_INCLUDE_TYPES);
            try (SameDiff tritonGraph = factory.get()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    long[] actual = tritonGraph.output(placeholders, "out").get("out").dup().data().asLong();
                    assertEquals(reference.length, actual.length, label + " output length");
                    for (int i = 0; i < reference.length; i++) {
                        assertEquals(reference[i], actual[i], String.format(
                                "%s step %d index %d: native=%d triton=%d", label, step, i, reference[i], actual[i]));
                    }
                }
                assertActuallyCompiledInTriton(label, tritonGraph, opName);
            }
        } finally {
            env.setTritonCompileAll(compileAllBefore);
            env.setTritonAlwaysCompile(alwaysCompileBefore);
            env.setTritonIncludeTypes(includeBefore);
        }
    }

    /** Proves the row actually compiled into a Triton island — not merely that DSP ran the
     *  graph end to end while the row went through the ADR-0141 "supply" (native) path. */
    private static void assertActuallyCompiledInTriton(String label, SameDiff tritonGraph, String opName) {
        DspDebugger.PlanReport report = DspDebugger.attach(tritonGraph).analyzePlan();
        String expectedTritonBackend = Nd4j.getEnvironment().isCPU() ? "Triton CPU" : "Triton GPU";
        if (Nd4j.getEnvironment().isCPU()) {
            boolean compiledOp = false;
            String needle = "\"opName\":\"" + opName + "\",\"wasCompiled\":true";
            for (int seg = 0; seg < report.numSegments; seg++) {
                String audit = tritonGraph.dsp().segmentCompilationAudit(seg);
                if (audit != null && audit.contains(needle)) {
                    compiledOp = true;
                    break;
                }
            }
            assertTrue(compiledOp, label + ": op " + opName + " has no wasCompiled=true entry across "
                    + report.numSegments + " Triton CPU segment(s), so the raw-bit comparison exercised native only");
        } else {
            int islands = 0;
            for (int seg = 0; seg < report.numSegments; seg++) {
                islands += DspPlanAssertions.getSegmentIslandUnitCount(tritonGraph, seg);
            }
            assertTrue(islands > 0, label + ": no Triton island compiled across " + report.numSegments
                    + " segment(s) for op " + opName + ", so the raw-bit comparison exercised native only");
        }
        DspPlanAssertions.assertOpPresentInPlan(tritonGraph, opName, label);
        DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, expectedTritonBackend, label);
        DspPlanAssertions.assertPhaseReached(tritonGraph, PlanPhase.SHAPES_FROZEN, label);
        DspPlanAssertions.assertNoPhaseContractViolations(tritonGraph, label);
    }
}
