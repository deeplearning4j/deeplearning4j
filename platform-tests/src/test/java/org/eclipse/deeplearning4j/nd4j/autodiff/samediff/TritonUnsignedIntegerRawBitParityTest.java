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
import org.nd4j.linalg.api.ops.custom.ToggleBits;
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
 * Raw-bit parity gate for the UINT8/16/32/64 rows admitted into the shared-catalog
 * Triton ELEMENTWISE lane (KernelSpecOpTable.cpp, confirmed by reading the table directly
 * rather than assuming coverage):
 * <ul>
 *   <li>Bitwise: {@code bitwise_and} / {@code bitwise_or} / {@code bitwise_xor}
 *       (integerExpressionRow, {@code dtypes(KDT_INTEGER_TYPES)}) and {@code toggle_bits}
 *       (same row family, unary).</li>
 *   <li>Shift: {@code shift_bits} / {@code rshift_bits} (same {@code KDT_INTEGER_TYPES} row
 *       family as the bitwise ops above).</li>
 *   <li>Rotate: {@code cyclic_shift_bits} / {@code cyclic_rshift_bits}
 *       (integerExpressionRow over {@code ExprOp::ROTL}/{@code ExprOp::ROTR}, bit-exact
 *       against platformmath.h's {@code sdRotateBits<T>} -- the count is masked to
 *       bits(T)-1 so it is well-defined for every count, not only {@code [0, bits-1)} like
 *       shift_bits/rshift_bits above).</li>
 *   <li>Compare: {@code greater} / {@code greater_equal} / {@code less} / {@code less_equal}
 *       / {@code equals} / {@code not_equals} (binaryPredicateRow,
 *       {@code dtypes(KDT_COMMON_TYPES)}, BOOL out).</li>
 *   <li>Elementwise-with-scalar: {@code add_scalar} / {@code sub_scalar} / {@code mul_scalar}
 *       / {@code div_scalar} (legacyScalarRow with {@code integerDescribed=true}, dtypes
 *       {@code KDT_FLOAT_TYPES | KDT_INTEGER_TYPES}).</li>
 *   <li>Elementwise tensor-tensor: {@code add} / {@code subtract} / {@code multiply} /
 *       {@code divide} — bare pairwise rows registered in KernelSpecPilots.cpp (not
 *       KernelSpecOpTable.cpp), each {@code BINARY_ELEMENTWISE} with both
 *       {@code builtinNativeFloatSignature(2)} and {@code builtinIntegerSignature(2)} — and
 *       {@code mod}, registered as a fused member in KernelSpecFusedMembers.cpp
 *       ({@code f = floor(x / y); x - f * y}, which over an integer T is exactly C's
 *       {@code %}). These rows, not only the scalar family above, are where integer storage
 *       reaches tensor-tensor "elementwise arithmetic."</li>
 *   <li>Select: the ternary {@code Where} row — its {@code integral} signature
 *       ({@code selectionSignature(KDT_COMMON_TYPES, KDT_INTEGER_TYPES | KDT_BOOL)}) states
 *       x, y and z share one integer-or-bool type, copied unchanged.</li>
 *   <li>{@code cast}, both narrowing (wraps) and to/from FLOAT/DOUBLE (round-to-nearest-even
 *       widening, saturating narrowing per types/saturating_cast.h) and BOOL (x != 0).</li>
 * </ul>
 *
 * <p>Oracle = native CUDA, DSP off ({@code InferenceSession.setDynamicShapePlanEnabled(false)})
 * with platform helpers disabled ({@code Environment.allowHelpers(false)}) — ADR-0141's
 * "oracle = native op with helpers OFF" — the plain op-by-op path, not merely a second DSP
 * execution mode (forcing a {@code GraphExecutionMode} on the oracle, e.g. SLOT_BY_SLOT, is
 * banned: AGENTS.md). A compiled Triton island must reproduce
 * that oracle bit for bit; {@link #assertActuallyCompiledInTriton} additionally proves the
 * row actually compiled into a Triton island (island unit count &gt; 0, every segment
 * attributed to "Triton GPU") rather than having silently gone through the ADR-0141
 * "supply" (native-fallback) path while the test still passed on native-vs-native luck.
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=TritonUnsignedIntegerRawBitParityTest \
 *       -Dbackend.artifactId=nd4j-cuda-12.9 \
 *       2&gt;&amp;1 | tee /tmp/triton-uint-raw-bit-parity.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("Triton UINT8/16/32/64 raw-bit parity against native CUDA (helpers off)")
public class TritonUnsignedIntegerRawBitParityTest {

    private static final int TRITON_STEPS = 3;
    private static final String TRITON_INCLUDE_TYPES = "ELEMENTWISE";
    private static final DataType[] UINT_TYPES =
            {DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64};
    /** Representative non-boundary lengths: 1 (scalar), 63/4097 (odd, non-power-of-two),
     *  256 (power-of-two / warp-multiple grid-stride boundary). */
    private static final long[] LENGTHS = {1, 63, 256, 4097};

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    // ───────────────────────── dtype helpers ─────────────────────────

    private static int bitsOf(DataType dt) {
        switch (dt) {
            case UBYTE: return 8;
            case UINT16: return 16;
            case UINT32: return 32;
            case UINT64: return 64;
            default: throw new IllegalArgumentException("not an unsigned integer type: " + dt);
        }
    }

    /** The all-ones bit pattern for dt's width (its maximum unsigned value), expressed as
     *  the Java long holding the identical raw bits. UINT64's max has no positive Java long
     *  representation; {@code -1L} IS that bit pattern, not a sentinel. */
    private static long maxValueBits(DataType dt) {
        int bits = bitsOf(dt);
        return bits == 64 ? -1L : (1L << bits) - 1L;
    }

    /** Deterministic data filling dt's full bit range (masking against max so UINT64's
     *  {@code -1L} mask is a no-op and every other width truncates to its range), with
     *  element 0 forced to 0 and element 1 (when present) forced to dt's maximum so every
     *  case touches both ends of the range regardless of what the RNG draws. */
    private static long[] deterministicUnsigned(DataType dt, int length, long seed) {
        Random random = new Random(seed);
        long max = maxValueBits(dt);
        long[] data = new long[length];
        for (int i = 0; i < length; i++) data[i] = random.nextLong() & max;
        if (length > 0) data[0] = 0L;
        if (length > 1) data[1] = max;
        return data;
    }

    private static INDArray fromUnsignedBits(DataType dt, long[] bits) {
        try (INDArray wide = Nd4j.createFromArray(bits.clone())) {
            return wide.castTo(dt);
        }
    }

    // ───────────────────────── Test A: binary bitwise + compare rows ─────────────────────

    enum BinaryOp { BITWISE_AND, BITWISE_OR, BITWISE_XOR, GREATER, GREATER_EQUAL, LESS, LESS_EQUAL, EQUALS, NOT_EQUALS }

    private static String rowName(BinaryOp op) {
        switch (op) {
            case BITWISE_AND: return "bitwise_and";
            case BITWISE_OR: return "bitwise_or";
            case BITWISE_XOR: return "bitwise_xor";
            case GREATER: return "greater";
            case GREATER_EQUAL: return "greater_equal";
            case LESS: return "less";
            case LESS_EQUAL: return "less_equal";
            case EQUALS: return "equals";
            case NOT_EQUALS: return "not_equals";
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    private static SDVariable applyBinary(BinaryOp op, SameDiff sd, SDVariable x, SDVariable y) {
        switch (op) {
            case BITWISE_AND: return sd.bitwise().and("out", x, y);
            case BITWISE_OR: return sd.bitwise().or("out", x, y);
            case BITWISE_XOR: return sd.bitwise().xor("out", x, y);
            case GREATER: return sd.gt("out", x, y);
            case GREATER_EQUAL: return sd.gte("out", x, y);
            case LESS: return sd.lt("out", x, y);
            case LESS_EQUAL: return sd.lte("out", x, y);
            case EQUALS: return sd.eq("out", x, y);
            case NOT_EQUALS: return sd.neq("out", x, y);
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    static final class BinaryCase {
        final BinaryOp op;
        final DataType dtype;
        final long length;

        BinaryCase(BinaryOp op, DataType dtype, long length) {
            this.op = op;
            this.dtype = dtype;
            this.length = length;
        }

        @Override
        public String toString() {
            return op + "_" + dtype + "_L" + length;
        }
    }

    static Stream<BinaryCase> binaryCases() {
        List<BinaryCase> cases = new ArrayList<>();
        for (BinaryOp op : BinaryOp.values()) {
            for (DataType dt : UINT_TYPES) {
                for (long length : LENGTHS) cases.add(new BinaryCase(op, dt, length));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("binaryCases")
    @DisplayName("bitwise_and/or/xor and the 6 COMPARISON rows: every UINT width x representative lengths")
    public void testBinaryRows(BinaryCase c) {
        int len = (int) c.length;
        long[] xBits = deterministicUnsigned(c.dtype, len, c.op.ordinal() * 1_000_003L + c.length);
        long[] yBits = deterministicUnsigned(c.dtype, len, c.op.ordinal() * 7_000_001L + c.length + 17);
        // Force a tied element (x == y) whenever there is room, so EQUALS/NOT_EQUALS/GREATER_EQUAL/
        // LESS_EQUAL exercise their "equal" branch deterministically rather than hoping two
        // independent random draws collide.
        if (len > 2) yBits[2] = xBits[2];

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", c.dtype, c.length);
            SDVariable y = sd.placeHolder("y", c.dtype, c.length);
            applyBinary(c.op, sd, x, y);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromUnsignedBits(c.dtype, xBits));
        placeholders.put("y", fromUnsignedBits(c.dtype, yBits));
        try {
            assertTritonMatchesNativeLong(c.toString(), rowName(c.op), factory, placeholders);
        } finally {
            placeholders.get("x").close();
            placeholders.get("y").close();
        }
    }

    // ───────────────────────── Test B: toggle_bits (unary NOT) ─────────────────────────

    static final class UnaryCase {
        final DataType dtype;
        final long length;

        UnaryCase(DataType dtype, long length) {
            this.dtype = dtype;
            this.length = length;
        }

        @Override
        public String toString() {
            return "toggle_bits_" + dtype + "_L" + length;
        }
    }

    static Stream<UnaryCase> unaryCases() {
        List<UnaryCase> cases = new ArrayList<>();
        for (DataType dt : UINT_TYPES) for (long length : LENGTHS) cases.add(new UnaryCase(dt, length));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("unaryCases")
    @DisplayName("toggle_bits (~x): every UINT width x representative lengths")
    public void testToggleBits(UnaryCase c) {
        int len = (int) c.length;
        long[] xBits = deterministicUnsigned(c.dtype, len, c.dtype.ordinal() * 3_000_017L + c.length);

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", c.dtype, c.length);
            SDVariable out = new ToggleBits(sd, x).outputVariable();
            sd.updateVariableNameAndReference(out, "out");
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromUnsignedBits(c.dtype, xBits));
        try {
            assertTritonMatchesNativeLong(c.toString(), "toggle_bits", factory, placeholders);
        } finally {
            placeholders.get("x").close();
        }
    }

    // ───────────────────────── Test C: scalar elementwise rows (wraparound) ──────────────

    enum ScalarOp { ADD_SCALAR, SUB_SCALAR, MUL_SCALAR, DIV_SCALAR }

    private static String rowName(ScalarOp op) {
        switch (op) {
            case ADD_SCALAR: return "add_scalar";
            case SUB_SCALAR: return "sub_scalar";
            case MUL_SCALAR: return "mul_scalar";
            case DIV_SCALAR: return "div_scalar";
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    /** add_scalar/sub_scalar use exactly half of dt's range so that adding/subtracting it
     *  from an input already spanning the full range forces wraparound for roughly half the
     *  elements (every power-of-two scalar up to 2^63 is exactly representable as a double,
     *  so the scalar itself never rounds en route to the op's tArg). mul_scalar uses a small
     *  constant that overflows any input past dt's range divided by 3. div_scalar uses a
     *  small odd divisor so the truncating-integer-division rule is exercised too. */
    private static double scalarValueFor(ScalarOp op, DataType dt) {
        int bits = bitsOf(dt);
        switch (op) {
            case ADD_SCALAR:
            case SUB_SCALAR:
                return bits == 64 ? Math.pow(2, 63) : (double) (1L << (bits - 1));
            case MUL_SCALAR: return 3.0;
            case DIV_SCALAR: return 7.0;
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    private static SDVariable applyScalar(ScalarOp op, SDVariable x, double scalar) {
        switch (op) {
            case ADD_SCALAR: return x.add("out", scalar);
            case SUB_SCALAR: return x.sub("out", scalar);
            case MUL_SCALAR: return x.mul("out", scalar);
            case DIV_SCALAR: return x.div("out", scalar);
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    static final class ScalarCase {
        final ScalarOp op;
        final DataType dtype;
        final long length;

        ScalarCase(ScalarOp op, DataType dtype, long length) {
            this.op = op;
            this.dtype = dtype;
            this.length = length;
        }

        @Override
        public String toString() {
            return op + "_" + dtype + "_L" + length;
        }
    }

    static Stream<ScalarCase> scalarCases() {
        List<ScalarCase> cases = new ArrayList<>();
        for (ScalarOp op : ScalarOp.values()) {
            for (DataType dt : UINT_TYPES) for (long length : LENGTHS) cases.add(new ScalarCase(op, dt, length));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("scalarCases")
    @DisplayName("add_scalar/sub_scalar/mul_scalar/div_scalar: every UINT width, scalar forces wraparound")
    public void testScalarRows(ScalarCase c) {
        int len = (int) c.length;
        long[] xBits = deterministicUnsigned(c.dtype, len, c.op.ordinal() * 11_000_003L + c.length);
        if (c.op == ScalarOp.DIV_SCALAR && len > 0) xBits[0] = Math.max(xBits[0], 1L); // avoid a 0 / 7 edge the row does not special-case differently, just keep inputs varied
        double scalar = scalarValueFor(c.op, c.dtype);

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", c.dtype, c.length);
            applyScalar(c.op, x, scalar);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromUnsignedBits(c.dtype, xBits));
        try {
            assertTritonMatchesNativeLong(c.toString(), rowName(c.op), factory, placeholders);
        } finally {
            placeholders.get("x").close();
        }
    }

    // ───────────────────────── Test D: shift_bits / rshift_bits, every shift count ────────

    enum ShiftDirection { LEFT, RIGHT }

    static final class ShiftCase {
        final DataType dtype;
        final ShiftDirection direction;
        final int shiftCount;

        ShiftCase(DataType dtype, ShiftDirection direction, int shiftCount) {
            this.dtype = dtype;
            this.direction = direction;
            this.shiftCount = shiftCount;
        }

        @Override
        public String toString() {
            return (direction == ShiftDirection.LEFT ? "shift_bits_" : "rshift_bits_") + dtype + "_by" + shiftCount;
        }
    }

    /** Every shift count in [0, bits(dt) - 1] for every UINT width, both directions — the
     *  task's explicit "shift counts 0..bits-1" requirement, covering the no-op (0), the
     *  single-bit, and the maximum in-range shift for every width. */
    static Stream<ShiftCase> shiftCases() {
        List<ShiftCase> cases = new ArrayList<>();
        for (DataType dt : UINT_TYPES) {
            int bits = bitsOf(dt);
            for (int shift = 0; shift < bits; shift++) {
                cases.add(new ShiftCase(dt, ShiftDirection.LEFT, shift));
                cases.add(new ShiftCase(dt, ShiftDirection.RIGHT, shift));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("shiftCases")
    @DisplayName("shift_bits / rshift_bits: every shift count 0..bits-1, every UINT width")
    public void testShiftRows(ShiftCase c) {
        int len = 32;
        long[] xBits = deterministicUnsigned(c.dtype, len, c.dtype.ordinal() * 13_000_001L + c.shiftCount
                + (c.direction == ShiftDirection.LEFT ? 0 : 500_000_000L));

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", c.dtype, len);
            // shift_bits/rshift_bits are same-dtype ops (setSameMode(true), one BroadcastIntOps
            // type, KernelSpecOpTable integerExpressionRow): the count shares x's dtype.
            SDVariable shift = sd.constant("shift", fromUnsignedBits(c.dtype, new long[] {c.shiftCount}));
            if (c.direction == ShiftDirection.LEFT) {
                sd.bitwise().leftShift("out", x, shift);
            } else {
                sd.bitwise().rightShift("out", x, shift);
            }
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromUnsignedBits(c.dtype, xBits));
        try {
            assertTritonMatchesNativeLong(c.toString(),
                    c.direction == ShiftDirection.LEFT ? "shift_bits" : "rshift_bits", factory, placeholders);
        } finally {
            placeholders.get("x").close();
        }
    }

    // ───────── Test D2: cyclic_shift_bits / cyclic_rshift_bits (rotate), every count ───────

    enum RotateDirection { LEFT, RIGHT }

    static final class RotateCase {
        final DataType dtype;
        final RotateDirection direction;
        final long count;

        RotateCase(DataType dtype, RotateDirection direction, long count) {
            this.dtype = dtype;
            this.direction = direction;
            this.count = count;
        }

        @Override
        public String toString() {
            return (direction == RotateDirection.LEFT ? "cyclic_shift_bits_" : "cyclic_rshift_bits_")
                    + dtype + "_by" + count;
        }
    }

    /** platformmath.h's sdRotateBits&lt;T&gt; (reached via the native {@code _rotate_left}/
     *  {@code _rotate_right} specializations) reads the count as the SAME unsigned type T as
     *  the data and masks it to bits(T)-1, so -- unlike shiftCases above, deliberately bounded
     *  to [0, bits-1) because an out-of-range ordinary shift is UB in C/CUDA/PTX -- every count
     *  here is well-defined by construction. The sweep goes past that range on purpose: 0
     *  (identity), 1, bits-1 (the in-range boundary shiftCases also covers), then bits and
     *  bits+1 (both wrap back to the 0/1 case through the mask) and -1 (every bit of T set,
     *  masking down to bits-1). This is the same edge set
     *  KernelExprLaneDtypeParityTest's IntOp.CYCLIC_SHIFT_LEFT/CYCLIC_SHIFT_RIGHT branch
     *  exercises in that harness's signed-domain sweep; this one instead drives Triton's own
     *  raw unsigned bits straight through {@link #assertTritonMatchesNativeLong}. */
    static Stream<RotateCase> rotateCases() {
        List<RotateCase> cases = new ArrayList<>();
        for (DataType dt : UINT_TYPES) {
            long bits = bitsOf(dt);
            for (long count : new long[] {0L, 1L, bits - 1L, bits, bits + 1L, -1L}) {
                cases.add(new RotateCase(dt, RotateDirection.LEFT, count));
                cases.add(new RotateCase(dt, RotateDirection.RIGHT, count));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("rotateCases")
    @DisplayName("cyclic_shift_bits / cyclic_rshift_bits: counts 0/1/bits-1/bits/bits+1/-1, every UINT width")
    public void testRotateRows(RotateCase c) {
        int len = 32;
        long[] xBits = deterministicUnsigned(c.dtype, len, c.dtype.ordinal() * 17_000_003L + c.count
                + (c.direction == RotateDirection.LEFT ? 0 : 700_000_000L));

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", c.dtype, len);
            // cyclic_shift_bits/cyclic_rshift_bits declare setSameMode(true) (cyclic_shift.cpp /
            // cyclic_rshift.cpp): x and the count operand share one dtype, as in the plain
            // shift_bits/rshift_bits rows above. The
            // count constant is therefore built the same way xBits is -- through
            // fromUnsignedBits's raw-bit INT64-to-unsigned-dt cast -- so that count == -1L
            // lands as "every bit of dt set" rather than being clamped at a signed/unsigned
            // boundary.
            SDVariable count = sd.constant("count", fromUnsignedBits(c.dtype, new long[] {c.count}));
            if (c.direction == RotateDirection.LEFT) {
                sd.bitwise().bitRotl("out", x, count);
            } else {
                sd.bitwise().rightShiftCyclic("out", x, count);
            }
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromUnsignedBits(c.dtype, xBits));
        try {
            assertTritonMatchesNativeLong(c.toString(),
                    c.direction == RotateDirection.LEFT ? "cyclic_shift_bits" : "cyclic_rshift_bits",
                    factory, placeholders);
        } finally {
            placeholders.get("x").close();
        }
    }

    // ───────────────────────── Test E: Where (ternary select) ─────────────────────────

    static final class SelectCase {
        final DataType dtype;
        final long length;

        SelectCase(DataType dtype, long length) {
            this.dtype = dtype;
            this.length = length;
        }

        @Override
        public String toString() {
            return "Where_" + dtype + "_L" + length;
        }
    }

    static Stream<SelectCase> selectCases() {
        List<SelectCase> cases = new ArrayList<>();
        for (DataType dt : UINT_TYPES) for (long length : LENGTHS) cases.add(new SelectCase(dt, length));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("selectCases")
    @DisplayName("Where (select): x, y share a UINT width, BOOL condition, every width x length")
    public void testSelect(SelectCase c) {
        int len = (int) c.length;
        long[] xBits = deterministicUnsigned(c.dtype, len, c.dtype.ordinal() * 17_000_003L + c.length);
        long[] yBits = deterministicUnsigned(c.dtype, len, c.dtype.ordinal() * 19_000_001L + c.length + 29);
        long[] condBits = new long[len];
        for (int i = 0; i < len; i++) condBits[i] = (i % 2 == 0) ? 1L : 0L;

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", c.dtype, c.length);
            SDVariable y = sd.placeHolder("y", c.dtype, c.length);
            SDVariable cond = sd.placeHolder("cond", DataType.BOOL, c.length);
            sd.where("out", x, y, cond);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromUnsignedBits(c.dtype, xBits));
        placeholders.put("y", fromUnsignedBits(c.dtype, yBits));
        try (INDArray cond = Nd4j.createFromArray(condBits).castTo(DataType.BOOL)) {
            placeholders.put("cond", cond);
            assertTritonMatchesNativeLong(c.toString(), "Where", factory, placeholders);
        } finally {
            placeholders.get("x").close();
            placeholders.get("y").close();
        }
    }

    // ───────────────────────── Test F: cast ─────────────────────────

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

        boolean targetIsFloating() {
            return target == DataType.FLOAT || target == DataType.DOUBLE
                    || target == DataType.HALF || target == DataType.BFLOAT16;
        }

        INDArray input() {
            if (floats != null) return Nd4j.createFromArray(floats.clone()).castTo(source);
            try (INDArray wide = Nd4j.createFromArray(integers.clone())) {
                return source == DataType.LONG ? wide.dup() : wide.castTo(source);
            }
        }

        @Override
        public String toString() {
            return "cast_" + source + "_to_" + target;
        }
    }

    static Stream<CastCase> castCases() {
        List<CastCase> cases = new ArrayList<>();
        // int -> int, same width family: widening is exact, narrowing wraps.
        cases.add(CastCase.integer(DataType.UINT8, DataType.UINT16, 0, 1, 255));
        cases.add(CastCase.integer(DataType.UINT16, DataType.UINT8, 0, 44, 255, 300, 65535));
        cases.add(CastCase.integer(DataType.UINT32, DataType.UINT64, 0, 1, 4294967295L));
        // UINT64's max has no positive Java long; -1L IS that raw bit pattern.
        cases.add(CastCase.integer(DataType.UINT64, DataType.UINT32, 0, 1, -1L, -5L));
        cases.add(CastCase.integer(DataType.LONG, DataType.UINT64, -1L, -5L, 0, 123456789L));
        // int -> bool: x != 0.
        cases.add(CastCase.integer(DataType.UINT16, DataType.BOOL, 0, 5, 65535));
        cases.add(CastCase.integer(DataType.UINT64, DataType.BOOL, 0, -1L, 7));
        // bool -> int: plain 0/1.
        cases.add(CastCase.integer(DataType.BOOL, DataType.UINT32, 0, 1));
        // int -> float/double: round-to-nearest-even widening. 2^24 + 1 is the first odd
        // integer float32 cannot represent exactly, forcing a real rounding decision.
        cases.add(CastCase.integer(DataType.UINT32, DataType.FLOAT, 0, (1L << 24) + 1, 4294967295L));
        cases.add(CastCase.integer(DataType.UINT64, DataType.DOUBLE, 0, (1L << 24) + 1, -1L));
        // float -> int: NaN -> 0, truncate, saturate (negative and +inf both saturate; the
        // unsigned lower bound 0 absorbs every negative finite value too, confirmed in
        // types/saturating_cast.h's SaturatingIntBounds<uint*_t>::lower == 0.0).
        cases.add(CastCase.floating(DataType.DOUBLE, DataType.UINT8,
                Double.NaN, -5.5, -0.0, 3.7, 255.4, 1e20, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY));
        cases.add(CastCase.floating(DataType.FLOAT, DataType.UINT32,
                Float.NaN, -1.5, 0.0, 4294967040.0, 1e20));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("castCases")
    @DisplayName("cast: UINT narrowing/widening (wraps), int<->bool (x!=0), int<->float (round/saturate)")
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
            // Oracle = DSP-off, helpers-off eager (ADR-0141) -- see the identical note
            // in assertTritonMatchesNativeLong below. Never force a GraphExecutionMode
            // on the oracle; take DSP out of the loop entirely instead.
            boolean dspBefore = InferenceSession.isDynamicShapePlanEnabled();
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (SameDiff nativeGraph = castGraph(c)) {
                reference = nativeGraph.output(Map.of("input", input), "output").get("output").dup();
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(dspBefore);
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
        long length = c.integers != null ? c.integers.length : c.floats.length;
        graph.placeHolder("input", c.source, length).castTo("output", c.target);
        return graph;
    }

    // ───────────────────────── Test G: pairwise tensor-tensor arithmetic (wraparound) ─────

    enum PairwiseOp { ADD, SUBTRACT, MULTIPLY, DIVIDE, MOD }

    private static String rowName(PairwiseOp op) {
        switch (op) {
            case ADD: return "add";
            case SUBTRACT: return "subtract";
            case MULTIPLY: return "multiply";
            case DIVIDE: return "divide";
            case MOD: return "mod";
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    private static SDVariable applyPairwise(PairwiseOp op, SDVariable x, SDVariable y) {
        switch (op) {
            case ADD: return x.add("out", y);
            case SUBTRACT: return x.sub("out", y);
            case MULTIPLY: return x.mul("out", y);
            case DIVIDE: return x.div("out", y);
            case MOD: return x.mod("out", y);
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    static final class PairwiseCase {
        final PairwiseOp op;
        final DataType dtype;
        final long length;

        PairwiseCase(PairwiseOp op, DataType dtype, long length) {
            this.op = op;
            this.dtype = dtype;
            this.length = length;
        }

        @Override
        public String toString() {
            return op + "_" + dtype + "_L" + length;
        }
    }

    static Stream<PairwiseCase> pairwiseCases() {
        List<PairwiseCase> cases = new ArrayList<>();
        for (PairwiseOp op : PairwiseOp.values()) {
            for (DataType dt : UINT_TYPES) {
                for (long length : LENGTHS) cases.add(new PairwiseCase(op, dt, length));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("pairwiseCases")
    @DisplayName("add/subtract/multiply/divide/mod (tensor-tensor): every UINT width, operands forced to wrap")
    public void testPairwiseRows(PairwiseCase c) {
        int len = (int) c.length;
        long max = maxValueBits(c.dtype);
        long[] xBits = deterministicUnsigned(c.dtype, len, c.op.ordinal() * 23_000_003L + c.length);
        long[] yBits = deterministicUnsigned(c.dtype, len, c.op.ordinal() * 29_000_009L + c.length + 31);
        // Index 1 is already (max, max) from deterministicUnsigned on both operands: add and
        // multiply both wrap there for every width (max+max and max*max both exceed dt's
        // range). Subtract does not wrap at (max, max) -- it is the one case that cancels to
        // 0 -- so force a second, independent shape at index 2 (0 - max) that only subtract's
        // underflow needs.
        if (len > 2) {
            xBits[2] = 0L;
            yBits[2] = max;
        }
        // divide/mod: integer division and remainder by zero are undefined behavior in native
        // C++ on both CPU and CUDA, not a row property this parity test is gating, so every
        // divisor element is pushed off zero rather than left to crash the process.
        if (c.op == PairwiseOp.DIVIDE || c.op == PairwiseOp.MOD) {
            for (int i = 0; i < len; i++) if (yBits[i] == 0L) yBits[i] = 1L;
        }

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", c.dtype, c.length);
            SDVariable y = sd.placeHolder("y", c.dtype, c.length);
            applyPairwise(c.op, x, y);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", fromUnsignedBits(c.dtype, xBits));
        placeholders.put("y", fromUnsignedBits(c.dtype, yBits));
        try {
            assertTritonMatchesNativeLong(c.toString(), rowName(c.op), factory, placeholders);
        } finally {
            placeholders.get("x").close();
            placeholders.get("y").close();
        }
    }

    // ───────────────────────── shared harness ─────────────────────────

    /** Native SLOT_BY_SLOT reference, platform helpers OFF (ADR-0141's oracle), vs TRITON-mode
     *  raw integer/bool bits, replayed {@link #TRITON_STEPS} times. Every output row in this
     *  class is integer or BOOL storage (never float), so a direct {@code long ==} compare via
     *  {@code INDArray.getLong} is exact — no float-domain rounding to detour through. */
    private void assertTritonMatchesNativeLong(String label, String opName, Supplier<SameDiff> factory,
            Map<String, INDArray> placeholders) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "raw-bit parity targets native CUDA — skipping without CUDA");
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton unavailable — skipping");

        Environment env = Nd4j.getEnvironment();
        boolean helpersBefore = env.helpersAllowed();
        long[] reference;
        try {
            env.allowHelpers(false);
            // Oracle = DSP-off, helpers-off eager (ADR-0141): the plain op-by-op
            // InferenceSession path, never a DSP execution mode. Forcing
            // GraphExecutionMode.SLOT_BY_SLOT here would still route through DSP's
            // plan compiler/executor -- a second DSP mode, not an independent
            // oracle -- which is also the banned "hardcode GraphExecutionMode"
            // pattern (AGENTS.md). setDynamicShapePlanEnabled(false) keeps this
            // graph off DSP entirely; it is restored before the Triton side below
            // even runs, since that side (and every other test in this class, via
            // @BeforeEach) requires DSP enabled.
            boolean dspBefore = InferenceSession.isDynamicShapePlanEnabled();
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (SameDiff nativeGraph = factory.get()) {
                reference = nativeGraph.output(placeholders, "out").get("out").dup().data().asLong();
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(dspBefore);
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
