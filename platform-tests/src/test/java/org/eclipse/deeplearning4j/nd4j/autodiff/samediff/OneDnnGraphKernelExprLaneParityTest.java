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

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.bool.BooleanNot;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Rint;
import org.nd4j.linalg.factory.Nd4j;

import java.lang.ref.Reference;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Parity of the oneDNN Graph delegation lane ({@code OneDnnGraphKernelExprLane.cpp}, ADR-0141 oneDNN section,
 * ADR-0184) against the eager native CPU ops.
 *
 * <p>ADR-0184: the lane IS the list of ops the installed oneDNN Graph library implements
 * ({@code dnnl::graph::op::kind}) plus the central automatic translation of a row's primitive program onto
 * them. It composes nothing, supplies no {@code NativeSlotRegion}, carries no native callback and re-implements
 * no op. An op the vendor lacks is simply not on the list: the central dispatcher runs it on another lane or as
 * the native op, and strict {@link GraphExecutionMode#ONEDNN} (unsupported ranges fail closed instead of
 * switching backends) refuses the plan. {@link LaneOp}'s {@link Tier} states the outcome each op has on the list;
 * {@code DelegationVendorOpListTest} asserts the list itself (the {@code onednn_graph} block of the vendor op
 * report), this class asserts what the list means at run time:
 * <ul>
 *   <li>{@link Tier#LISTED}: the vendor op implements the primitive exactly. The op runs under strict ONEDNN,
 *       compiles into a oneDNN-owned segment, is bit-exact with the eager native reference, and no audit entry is
 *       native-handled or a {@code NativeSlotRegion} (the lane has none to supply).</li>
 *   <li>{@link Tier#BOUNDED}: the vendor op evaluates a transcendental with its own polynomial, so it is not
 *       bit-exact with native. It is on the list and compiles on the vendor op, and equals native by the one parity
 *       rule: native's bits, or the bound the central catalog declares for the row on this lane
 *       ({@link KernelCatalogComparison#assertLaneMatchesNative}).</li>
 *   <li>{@link Tier#DECLINED}: the op is not on the list. Under AUTO the plan runs bit-exact with native outside
 *       oneDNN (no oneDNN-owned segment); under strict ONEDNN it throws.</li>
 *   <li>{@link Tier#ADMISSION_DECIDED}: a central composition whose leaves the lane may or may not all list. Either
 *       outcome is asserted in full: admitted, it compiles on the vendor ops and equals native by the one parity rule;
 *       declined, strict ONEDNN fails closed and AUTO runs it outside oneDNN, bit-exact.</li>
 * </ul>
 *
 * <p>Every sweep is the EDGES-seeded, iteration-rotating structured sweep of
 * {@link CpuMlirKernelExprLaneParityTest} (never the literal 2^32 float32 domain), extended with BOOL and INT32
 * operand domains for the comparison / logic and bitwise / shift families.
 *
 * <p>SELECT and WHERE are not exercised directly: both are control-flow-tagged op classes, so they are never a
 * standalone dispatchable slot; the lane only reaches the vendor {@code Select} inside a composed body, and the
 * Maximum / Minimum / relu cases below exercise it that way. BIT_NOT has no standalone SameDiff-level op and is
 * excluded for the same reason.
 *
 * <p>Host note: the narrow-storage and BF16 / HALF matmul cases assume a host whose effective ISA does not run
 * bf16 / f16 arithmetic natively (no avx512_core_bf16, avx512_core_fp16 or AMX), which is what
 * {@code kernelspec::oneDnnIsaComputes} reads; this validation host (AVX2 + FMA) is one.
 */
class OneDnnGraphKernelExprLaneParityTest {

    private boolean previousHelpersAllowed;

    @BeforeEach
    void disableEagerHelpers() {
        previousHelpersAllowed = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void restoreEagerHelpers() {
        Nd4j.getEnvironment().allowHelpers(previousHelpersAllowed);
    }

    private static final int ITERATIONS = 8;
    private static final int ROWS = 4;
    private static final int COLS = 250;
    private static final int REPORTED_MISMATCHES = 8;

    private static final float[] EDGES = {
            0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 1.5f, -2.5f, 2.0f, 3.0f,
            88.0f, -88.0f, 88.5f, -88.5f, 89.0f, -104.0f, 710.0f, -745.0f,
            1e-30f, -1e-30f, Float.MIN_NORMAL, 1e-40f, -1e-42f,
            65504.0f, -65504.0f, 65520.0f, 1e6f, -1e6f, 3e38f, -3e38f,
            Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN,
            0.1f, -0.7f, 20.0f, -20.0f, 7.0f, -9.0f, 3.1415927f, 1.5707964f, 6.0f, -6.0f,
            // RNE narrowing ties for the BFLOAT16/HALF narrow-storage sweep below: HALF's tie sits at bit12 of the
            // 13 f32 mantissa bits it drops, BFLOAT16's at the literal 0x8000 halfway of the 16 bits it drops --
            // one pair with an even narrow LSB (stays put under ties-to-even) and one with an odd LSB (rounds up
            // to its even neighbour), per width.
            Float.intBitsToFloat(0x3F801000), Float.intBitsToFloat(0x3F803000),
            Float.intBitsToFloat(0x3F808000), Float.intBitsToFloat(0x3F818000),
    };

    private static final int[] INT_EDGES = {
            0, 1, -1, 2, -2, Integer.MAX_VALUE, Integer.MIN_VALUE,
            0x55555555, 0xAAAAAAAA, 0x0F0F0F0F, 0xF0F0F0F0,
            1 << 30, -(1 << 30), 7, -7, 1000000, -1000000
    };

    /**
     * How a case's operands are generated and how its output is compared bit-exactly. FLOAT_COMPARE is two float
     * operands and a BOOL output.
     */
    enum Kind { FLOAT_UNARY, FLOAT_BINARY, FLOAT_COMPARE, BOOL_BINARY, BOOL_UNARY, INT_BINARY, INT_SHIFT }

    /**
     * The op's outcome on the oneDNN Graph lane's vendor op list (ADR-0184). Selects the assertion, nothing else.
     * {@link #ADMISSION_DECIDED} is a central composition whose admission depends on every leaf it reaches; both of
     * its outcomes are asserted in full ({@link #admissionDecidedRowMatchesNativeEitherWay}).
     */
    enum Tier { LISTED, BOUNDED, DECLINED, ADMISSION_DECIDED }

    @FunctionalInterface
    interface UnaryGraph { SDVariable build(SameDiff sd, SDVariable x); }

    @FunctionalInterface
    interface BinaryGraph { SDVariable build(SameDiff sd, SDVariable x, SDVariable y); }

    enum LaneOp {
        // ── LISTED: the vendor op implements the primitive exactly ─────────────────────────────────────────────
        ADD(Tier.LISTED, Kind.FLOAT_BINARY, (sd, x, y) -> sd.math().add(x, y)),
        SUBTRACT(Tier.LISTED, Kind.FLOAT_BINARY, (sd, x, y) -> sd.math().sub(x, y)),
        MULTIPLY(Tier.LISTED, Kind.FLOAT_BINARY, (sd, x, y) -> sd.math().mul(x, y)),
        DIVIDE(Tier.LISTED, Kind.FLOAT_BINARY, (sd, x, y) -> sd.math().div(x, y)),
        // Maximum / Minimum: the row bodies are select-over-compare (select(a>b,a,b) / select(a<b,a,b)); the
        // shared ExprLaneTable::mapIdiom mechanism folds each structurally onto the vendor Maximum / Minimum, which
        // is proven bit-exact to native's sd_max / sd_min (NaN in either operand, +-0, +-Inf, denormals).
        MAXIMUM(Tier.LISTED, Kind.FLOAT_BINARY, (sd, x, y) -> sd.math().max(x, y)),
        MINIMUM(Tier.LISTED, Kind.FLOAT_BINARY, (sd, x, y) -> sd.math().min(x, y)),
        // Sqrt: IEEE 754 mandates correct rounding, so the vendor Sqrt is exact (measured: 0 of 12038 sweep
        // mismatches, the only one of the transcendental-class ops the library gets bit-exact).
        SQRT(Tier.LISTED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().sqrt(x)),
        ABS(Tier.LISTED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().abs(x)),
        // NEG: the vendor has no negation op; the lane flips the sign byte through exact u8 byte forms (kexprNeg).
        // The canonical-NaN comparison below cannot see a NaN's sign: negFlipsTheSignBitOfEveryFloatWordOnTheVendor
        // compares NEG raw-bit.
        NEG(Tier.LISTED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().neg(x)),
        // RINT: the vendor Round (ties to even), which the library implements for an f32 input only; the
        // FLOAT32 rows of this sweep are exactly that.
        RINT(Tier.LISTED, Kind.FLOAT_UNARY, (sd, x) -> new Rint(sd, x, false).outputVariable()),
        // RELU: select(x < threshold, threshold, x), classified structurally as SelectCompareIdiom::MAX_SWAPPED and
        // folded onto one vendor Maximum (threshold operand first, data operand second: x86-64's vmaxps returns its
        // second source on a NaN and on a tie, where native returns x; the reversed order clobbers NaN with the
        // threshold). The idiom is registered where kOneDnnOrderedPick is that compile-time slot rule (x86-64);
        // elsewhere relu reaches the lane as its select over CMP_LT, carried by the exact comparison builder.
        RELU(Tier.LISTED, Kind.FLOAT_UNARY, (sd, x) -> sd.nn().relu(x, 0.0)),
        // Selects over a comparison that is not the Maximum / Minimum / relu idiom: leaky relu x < 0 ? alpha * x : x
        // (LT), thresholded relu x > t ? x : 0 (GT) and hard tanh x < -1 ? -1 : (x > 1 ? 1 : x) (LT and GT). Each
        // comparison is the static builder over the operands' FLOAT32 words (oneDnnExactCompare, ADR-0201 Decision 7),
        // IEEE's on NaN, +-0, +-Inf and denormals, the operands the sweep holds.
        LEAKY_RELU(Tier.LISTED, Kind.FLOAT_UNARY, (sd, x) -> sd.nn().leakyRelu(x, 0.01)),
        THRESHOLDED_RELU(Tier.LISTED, Kind.FLOAT_UNARY, (sd, x) -> sd.nn().thresholdedRelu(x, 0.5)),
        HARD_TANH(Tier.LISTED, Kind.FLOAT_UNARY, (sd, x) -> sd.nn().hardTanh(x)),
        // A comparison stored as the op's BOOL output: the static builder's boolean, every operand pair native's.
        CMP_GE(Tier.LISTED, Kind.FLOAT_COMPARE, (sd, x, y) -> sd.gte(x, y)),
        CMP_LE(Tier.LISTED, Kind.FLOAT_COMPARE, (sd, x, y) -> sd.lte(x, y)),
        CMP_EQ(Tier.LISTED, Kind.FLOAT_COMPARE, (sd, x, y) -> sd.eq(x, y)),
        CMP_NE(Tier.LISTED, Kind.FLOAT_COMPARE, (sd, x, y) -> sd.neq(x, y)),
        CMP_LT(Tier.LISTED, Kind.FLOAT_COMPARE, (sd, x, y) -> sd.lt(x, y)),
        CMP_GT(Tier.LISTED, Kind.FLOAT_COMPARE, (sd, x, y) -> sd.gt(x, y)),

        // ── BOUNDED: the vendor op is the polynomial the library evaluates itself ─────────────────────────────
        // Tanh's row body is the single primitive sdTanh(x), which maps to the vendor Tanh. Measured at no more
        // than 4 ULP of native, so it is listed as a bounded row: its parity is the bound TranscendentalUlpBounds.h
        // declares for it.
        TANH(Tier.BOUNDED, Kind.FLOAT_UNARY, (sd, x) -> sd.nn().tanh(x)),
        // Exp and Log: expEquation carries select(eq(r, +inf), 65504, r) and logEquation log(select(eq(x, 0), eps, x)),
        // whose eq is the static builder. The leaves restore native's NaN from x's word and its subnormal results
        // (kexprExpLeaf's tail, kexprLogLeaf's composed log); the rest is the ONEDNN_ELTWISE bound the lane declares
        // for EXP and LOG.
        LOG(Tier.BOUNDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().log(x)),
        EXP(Tier.BOUNDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().exp(x)),

        // ── DECLINED: transcendental rows whose body reaches a primitive the vendor lacks or evaluates unboundedly ─
        // POW: op::kind::Pow is declared (one data input, the exponent as the float attribute beta) but this
        // build's CPU backend registers no pattern or kernel for it, so a Pow partition is never is_supported().
        POW(Tier.DECLINED, Kind.FLOAT_BINARY, (sd, x, y) -> sd.math().pow(x, y)),
        // No op::kind for any trigonometric function.
        SIN(Tier.DECLINED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().sin(x)),
        // The remaining transcendental rows are central compositions over comparisons, rounding and the vendor's own
        // leaves. With every comparison listed, each is admitted exactly when every other leaf it reaches is (SIN,
        // POW and the logical ops are not); either outcome is asserted in full (ADMISSION_DECIDED).
        COS(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().cos(x)),
        TAN(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().tan(x)),
        ASIN(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().asin(x)),
        ACOS(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().acos(x)),
        ATAN(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().atan(x)),
        // sd.math().atan2 builds the tf_atan2 custom op; "atan2" names no registered row.
        ATAN2(Tier.ADMISSION_DECIDED, Kind.FLOAT_BINARY, "tf_atan2", (sd, x, y) -> sd.math().atan2(x, y)),
        ERF(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().erf(x)),
        ERFC(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().erfc(x)),
        ASINH(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().asinh(x)),
        ACOSH(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().acosh(x)),
        ATANH(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().atanh(x)),
        SINH(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().sinh(x)),
        COSH(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().cosh(x)),
        EXPM1(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().expm1(x)),
        // sd.math().log1p builds the legacy transform_strict op 44 (Log1p.java), row transform_strict/Log1p.
        // "log1p" is the DECLARE_SYN of the declarable Log1p (log1p.cpp), a different registered operation.
        LOG1P(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, "transform_strict/Log1p", (sd, x) -> sd.math().log1p(x)),

        // ── ADMISSION_DECIDED: sign and round, compositions over comparisons, Round and Floor ─────────────
        // SIGN is x < 0 ? -1 : (x > 0 ? 1 : 0), an inner select over two scalar constants (oneDNN Graph's Select
        // broadcasts its condition into its branches' shape, infer_select_output_shape); ROUND (away from zero) is the
        // Round-class composition over comparisons and Floor. Each is admitted exactly when every leaf it reaches is.
        SIGN(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().sign(x)),
        ROUND(Tier.ADMISSION_DECIDED, Kind.FLOAT_UNARY, (sd, x) -> sd.math().round(x)),

        // ── LISTED: logic ── ───────────────────────────────────────────────────────────────────────
        // LISTED: there is no LogicalAnd, LogicalOr or LogicalNot; the lane composes each exactly over {0, 1} keys
        // (a b, a + b - a b, 1 - a, then GreaterEqual(truth, 0.5): kexprLogical, ADR-0201 Decision 7 item 10).
        LOGIC_AND(Tier.LISTED, Kind.BOOL_BINARY, (sd, x, y) -> sd.math().and(x, y)),
        LOGIC_OR(Tier.LISTED, Kind.BOOL_BINARY, (sd, x, y) -> sd.math().or(x, y)),
        LOGIC_NOT(Tier.LISTED, Kind.BOOL_UNARY, (sd, x) -> new BooleanNot(sd, x).outputVariable()),

        // ── DECLINED: integer arithmetic ─────────────────────────────────────────────────────────────────────────
        // oneDNN Graph has no integer arithmetic: every compute op takes f32 / bf16 / f16 only (s8 / u8 appear
        // only in Quantize / Dequantize, s32 only in GenIndex / GreaterEqual).
        BIT_AND(Tier.DECLINED, Kind.INT_BINARY, (sd, x, y) -> sd.bitwise().and(x, y)),
        BIT_OR(Tier.DECLINED, Kind.INT_BINARY, (sd, x, y) -> sd.bitwise().or(x, y)),
        BIT_XOR(Tier.DECLINED, Kind.INT_BINARY, (sd, x, y) -> sd.bitwise().xor(x, y)),
        SHL(Tier.DECLINED, Kind.INT_SHIFT, (sd, x, y) -> sd.bitwise().leftShift(x, y)),
        SHR(Tier.DECLINED, Kind.INT_SHIFT, (sd, x, y) -> sd.bitwise().rightShift(x, y));

        final Tier tier;
        final Kind kind;
        final UnaryGraph unary;
        final BinaryGraph binary;
        /** The KernelSpec row the graph builds, where the lower-cased label is not a registered spelling of it. */
        private final String row;

        LaneOp(Tier tier, Kind kind, UnaryGraph unary) {
            this(tier, kind, null, unary);
        }

        LaneOp(Tier tier, Kind kind, BinaryGraph binary) {
            this(tier, kind, null, binary);
        }

        LaneOp(Tier tier, Kind kind, String row, UnaryGraph unary) {
            this.tier = tier;
            this.kind = kind;
            this.row = row;
            this.unary = unary;
            this.binary = null;
        }

        LaneOp(Tier tier, Kind kind, String row, BinaryGraph binary) {
            this.tier = tier;
            this.kind = kind;
            this.row = row;
            this.unary = null;
            this.binary = binary;
        }

        boolean isBinary() { return binary != null; }

        /**
         * The registered name or alias of the KernelSpec row this op's graph builds: the row the catalog keys its
         * declared bounds by (CONTRACT_ROW_ULP, KernelCatalogComparison#assertWithinDeclaredEngineBound).
         */
        String row() { return row != null ? row : name().toLowerCase(Locale.ROOT); }
    }

    /** Ops on the vendor op list: run under strict ONEDNN, bit-exact, compiled on the vendor op. */
    static Stream<LaneOp> listedCases() {
        return Stream.of(LaneOp.values()).filter(op -> op.tier == Tier.LISTED);
    }

    /** Ops listed as bounded rows: on the vendor op list, equal to native within the bound the catalog declares. */
    static Stream<LaneOp> boundedCases() {
        return Stream.of(LaneOp.values()).filter(op -> op.tier == Tier.BOUNDED);
    }

    /** Ops the lane does not list: every DECLINED op. */
    static Stream<LaneOp> declinedCases() {
        return Stream.of(LaneOp.values()).filter(op -> op.tier == Tier.DECLINED);
    }

    /** Central compositions whose admission depends on every leaf they reach. */
    static Stream<LaneOp> admissionDecidedCases() {
        return Stream.of(LaneOp.values()).filter(op -> op.tier == Tier.ADMISSION_DECIDED);
    }

    /** Every comparison at each float storage, for the raw BOOL byte witness. */
    static Stream<Arguments> comparisonStorageCases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType storage : new DataType[]{DataType.FLOAT, DataType.BFLOAT16, DataType.HALF}) {
            for (LaneOp op : LaneOp.values()) {
                if (op.kind == Kind.FLOAT_COMPARE) cases.add(Arguments.of(op, storage));
            }
        }
        return cases.stream();
    }

    /**
     * Every listed float op under a BFLOAT16 and a HALF storage. The FLOAT32-compute row WIDENs each narrow input
     * into its compute and NARROWs the result back through the lane's exact conversion forms (oneDnnExactWiden /
     * oneDnnExactNarrow: the TypeCast where the measured facts say it is exact, byte-level patches for the classes
     * where it is not), so every storage word is native's, signed zeros, subnormals and canonical NaNs included. Only
     * a build with no exact form declines the slot, with the limit oneDnnExactConvertLimit names.
     */
    static Stream<Arguments> narrowStorageCases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType storage : new DataType[]{DataType.BFLOAT16, DataType.HALF}) {
            for (LaneOp op : LaneOp.values()) {
                if (op.tier == Tier.LISTED && (op.kind == Kind.FLOAT_UNARY || op.kind == Kind.FLOAT_BINARY)) {
                    cases.add(Arguments.of(op, storage));
                }
            }
        }
        return cases.stream();
    }

    // ── LISTED ops ───────────────────────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0}")
    @MethodSource("listedCases")
    void listedOpIsBitExactOnTheVendorOp(LaneOp op) {
        assumeOneDnnGraph();
        assertListedOpRunsOnTheVendorOp(op);
    }

    // ── BOUNDED ops ───────────────────────────────────────────────────────────────────────────────────────────

    /**
     * The Tanh row compiles on the vendor Tanh in a oneDNN-owned segment, with no native region, and equals native by
     * the one parity rule: native's bits, or the bound the central catalog declares for the row on this lane
     * ({@link KernelCatalogComparison#assertLaneMatchesNative}).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("boundedCases")
    void boundedOpRunsOnTheVendorOpAndMatchesNative(LaneOp op) {
        assumeOneDnnGraph();
        assertBoundedOpRunsOnTheVendorOp(op);
    }

    /**
     * On the vendor ops under strict ONEDNN, compiled in a oneDNN-owned segment with no native region, equal to native
     * by the one parity rule ({@link KernelCatalogComparison#assertLaneMatchesNative}).
     */
    private static void assertBoundedOpRunsOnTheVendorOp(LaneOp op) {
        // A name no row registers carries no declared bound, so the comparison would silently fall back to bit-exact.
        assertTrue(KernelSpecContract.contract(op.row()) != null,
                op + ": '" + op.row() + "' names no registered KernelSpec row; name the row the graph builds");
        DataType dtype = dtypeFor(op.kind);
        List<INDArray> xs = new ArrayList<>();
        List<INDArray> ys = new ArrayList<>();
        List<INDArray> expected = new ArrayList<>();
        sweep(op, null, xs, ys);
        nativeReference(op, dtype, xs, ys, expected);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildGraph(sd, op, dtype);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                KernelCatalogComparison.assertLaneMatchesNative(LaneUnderTest.ONEDNN_GRAPH,
                        List.of(op.row()), op + " iteration=" + iteration,
                        expected.get(iteration), actual);
            }

            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), op + ": strict oneDNN plan was not compiled");
            assertCompiledOnOneDnnWithoutSupply(op.toString(), handle);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ── DECLINED ops ─────────────────────────────────────────────────────────────────────────────────────────────

    /**
     * Strict {@link GraphExecutionMode#ONEDNN} refuses an op the lane does not list: the plan fails with the
     * complete-lowering error rather than running the op natively in a oneDNN-owned segment, which is the supply
     * ADR-0184 removed.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("declinedCases")
    void declinedOpFailsClosedUnderStrictOneDnn(LaneOp op) {
        assumeOneDnnGraph();
        assertFailsClosedUnderStrictOneDnn(op, null);
    }

    /**
     * Under AUTO the central dispatcher runs the op on another lane or as the native op: the result is bit-exact
     * with the eager native reference and no segment is owned by oneDNN.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("declinedCases")
    void declinedOpRunsOutsideOneDnnBitExactUnderAuto(LaneOp op) {
        assumeOneDnnGraph();
        assertRunsOutsideOneDnnUnderAuto(op, null);
    }

    // ── ADMISSION_DECIDED ops ─────────────────────────────────────────────────────────────────────────────────────

    /**
     * A composition the lane admits exactly when every leaf it reaches is listed. Strict ONEDNN decides which: a plan
     * that compiles must run on the vendor ops with no native region and equal native by the one parity rule (native's
     * bits, or the bound the catalog declares for the row on this lane); a plan that fails must fail with the
     * complete-lowering error, and AUTO must then run the row outside oneDNN, bit-exact.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("admissionDecidedCases")
    void admissionDecidedRowMatchesNativeEitherWay(LaneOp op) {
        assumeOneDnnGraph();
        if (strictOneDnnAdmits(op)) {
            assertBoundedOpRunsOnTheVendorOp(op);
        } else {
            assertFailsClosedUnderStrictOneDnn(op, null);
            assertRunsOutsideOneDnnUnderAuto(op, null);
        }
    }

    /**
     * The declared bound of the composed inverse hyperbolics on this lane, split by who owns each share. ASINH and
     * ATANH declare no bound of their own (KernelExprMath.cpp's exprCompositionEntry) and compose, on this lane,
     * over the compensated LOG1P (1 ULP, a composition the lane also composes) whose LOG the vendor evaluates
     * (ONEDNN_ELTWISE, 2 ULP at FLOAT). The composed share is the catalog's {@code CONTRACT_ROW_ULP}, the vendor
     * share its {@code CONTRACT_ROW_VENDOR_ULP}; the parity comparison sums the two. Measured: native and the lane
     * differ by exactly 3.0 FLOAT ULP, which a bound that drops LOG1P's share (2) fails.
     */
    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"transform_strict/ASinh", "transform_strict/ATanh"})
    void composedInverseHyperbolicDeclaresLog1pAndVendorLogShares(String row) {
        assumeOneDnnGraph();
        String report = TranscendentalUlp.inventoryReport();
        String engine = "onednn_graph";
        double composed = KernelCatalogComparison.composedEngineUlpBound(engine, row, report);
        TranscendentalUlp.RowBound vendor = TranscendentalUlp.rowBound(row, engine, DataType.FLOAT, report);
        assertNotNull(vendor, row + " declares no CONTRACT_ROW_VENDOR_ULP on " + engine + " at FLOAT");
        assertEquals(1.0, composed, row + " composed share on " + engine + " (LOG1P's 1 ULP below the row's own 0)");
        assertEquals(2.0, vendor.ulp, row + " vendor share on " + engine + " (ONEDNN_ELTWISE LOG at FLOAT)");
        assertEquals(3.0, composed + vendor.ulp, row + " total declared bound on " + engine);
    }

    /**
     * Whether strict ONEDNN compiles {@code op} over its first sweep iteration. A failure other than the
     * complete-lowering error is a defect, never a decline, and fails the case.
     */
    private static boolean strictOneDnnAdmits(LaneOp op) {
        List<INDArray> xs = new ArrayList<>();
        List<INDArray> ys = new ArrayList<>();
        sweep(op, null, xs, ys);
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildGraph(sd, op, dtypeFor(op.kind));
            try {
                sd.output(inputs(xs.get(0), ys.get(0)), "out");
                return true;
            } catch (RuntimeException failure) {
                assertIsALoweringFailure(op.toString(), failure);
                return false;
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * A comparison over {@code storage} operands under strict ONEDNN stores native's BOOL bytes, true as 0x01, over
     * every ordered pair of {@link #comparisonEdges}: a NaN of either sign on either side, both zeros, the storage's
     * smallest and largest subnormal and smallest normal of both signs, and both infinities, then the float sweep. A
     * BFLOAT16 / HALF operand is widened exactly before its FLOAT32 word is compared (oneDnnExactCompare).
     */
    @ParameterizedTest(name = "{0} storage={1}")
    @MethodSource("comparisonStorageCases")
    void comparisonStoresNativeBooleanBytes(LaneOp op, DataType storage) {
        assumeOneDnnGraph();
        final String context = op + " storage=" + storage;
        final INDArray x = comparisonOperand(storage, 0);
        final INDArray y = comparisonOperand(storage, 1);
        final float[] xv = x.castTo(DataType.FLOAT).data().asFloat();
        final float[] yv = y.castTo(DataType.FLOAT).data().asFloat();

        final INDArray expected;
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildGraph(reference, op, storage);
            expected = reference.output(inputs(x, y), "out").get("out").dup('c');
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
        assertEquals(DataType.BOOL, expected.dataType(), context + ": native output dtype");
        final byte[] eb = storedBytes(expected, (int) expected.length());

        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildGraph(sd, op, storage);
            for (int iteration = 0; iteration < 2; iteration++) {
                final INDArray actual = sd.output(inputs(x, y), "out").get("out").dup('c');
                assertEquals(DataType.BOOL, actual.dataType(), context + ": output dtype");
                assertArrayEquals(expected.shape(), actual.shape(), context + ": output shape");
                final byte[] ab = storedBytes(actual, eb.length);
                final StringBuilder diff = new StringBuilder();
                int mismatches = 0;
                for (int i = 0; i < eb.length; i++) {
                    final int want = eb[i] & 0xff;
                    final int have = ab[i] & 0xff;
                    assertTrue(want == 0 || want == 1,
                            context + ": native stored a BOOL byte that is neither 0x00 nor 0x01: " + want);
                    if (want != have && mismatches++ < REPORTED_MISMATCHES) {
                        diff.append(String.format(Locale.ROOT,
                                "%n  [%d] x=%s (0x%08x) y=%s (0x%08x) native=0x%02x lane=0x%02x", i, xv[i],
                                Float.floatToRawIntBits(xv[i]), yv[i], Float.floatToRawIntBits(yv[i]), want, have));
                    }
                }
                assertTrue(mismatches == 0, context + " iteration=" + iteration + ": " + mismatches
                        + " stored BOOL bytes differ from native's:" + diff);
            }
            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), context + ": strict oneDNN plan was not compiled");
            assertCompiledOnOneDnnWithoutSupply(context, handle);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * The comparison edges of {@code storage}, as FLOAT32 values {@code storage} holds exactly: NaN of both signs, both
     * zeros, the smallest and largest subnormal and the smallest normal of both signs, both infinities, and +-1.
     */
    private static float[] comparisonEdges(DataType storage) {
        final float minSubnormal;
        final float maxSubnormal;
        final float minNormal;
        switch (storage) {
            case BFLOAT16:
                minSubnormal = Float.intBitsToFloat(0x00010000);
                maxSubnormal = Float.intBitsToFloat(0x007F0000);
                minNormal = Float.MIN_NORMAL;
                break;
            case HALF:
                minSubnormal = (float) Math.scalb(1.0, -24);
                maxSubnormal = (float) (1023 * Math.scalb(1.0, -24));
                minNormal = (float) Math.scalb(1.0, -14);
                break;
            default:
                minSubnormal = Float.MIN_VALUE;
                maxSubnormal = Float.intBitsToFloat(0x007FFFFF);
                minNormal = Float.MIN_NORMAL;
                break;
        }
        return new float[]{Float.NaN, Float.intBitsToFloat(0xFFC00000), 0.0f, -0.0f, minSubnormal, -minSubnormal,
                maxSubnormal, -maxSubnormal, minNormal, -minNormal, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY,
                1.0f, -1.0f};
    }

    /** One boolean-logic graph over BOOL operands {@code xb}, {@code yb} and FLOAT operands {@code xf}, {@code yf}. */
    interface BoolLogicGraph {
        SDVariable build(SameDiff sd, SDVariable xb, SDVariable yb, SDVariable xf, SDVariable yf);
    }

    /**
     * Unit (iii) cells: the BOOL truth tables of AND / OR / NOT, every comparison over BOOL operands, the logical ops
     * over comparisons of floats (NaN, both zeros and both infinities among them), a comparison of a comparison
     * against a BOOL input, and one nested form.
     */
    enum BoolLogicCase {
        AND_BOOL((sd, xb, yb, xf, yf) -> sd.math().and(xb, yb)),
        OR_BOOL((sd, xb, yb, xf, yf) -> sd.math().or(xb, yb)),
        NOT_BOOL((sd, xb, yb, xf, yf) -> new BooleanNot(sd, xb).outputVariable()),
        EQ_BOOL((sd, xb, yb, xf, yf) -> xb.eq(yb)),
        NE_BOOL((sd, xb, yb, xf, yf) -> xb.neq(yb)),
        LT_BOOL((sd, xb, yb, xf, yf) -> xb.lt(yb)),
        LE_BOOL((sd, xb, yb, xf, yf) -> xb.lte(yb)),
        GT_BOOL((sd, xb, yb, xf, yf) -> xb.gt(yb)),
        GE_BOOL((sd, xb, yb, xf, yf) -> xb.gte(yb)),
        AND_OF_COMPARISONS((sd, xb, yb, xf, yf) -> sd.math().and(xf.lt(yf), xf.neq(yf))),
        OR_OF_COMPARISONS((sd, xb, yb, xf, yf) -> sd.math().or(xf.gt(yf), xf.eq(yf))),
        NOT_OF_COMPARISON((sd, xb, yb, xf, yf) -> new BooleanNot(sd, xf.gte(yf)).outputVariable()),
        COMPARISON_OF_COMPARISON((sd, xb, yb, xf, yf) -> xf.lt(yf).eq(xb)),
        NESTED((sd, xb, yb, xf, yf) -> sd.math().or(sd.math().and(xb, xf.lte(yf)),
                new BooleanNot(sd, yb).outputVariable()));

        final BoolLogicGraph graph;

        BoolLogicCase(BoolLogicGraph graph) {
            this.graph = graph;
        }
    }

    private static void buildBoolLogicGraph(SameDiff sd, BoolLogicCase logicCase) {
        SDVariable xb = sd.placeHolder("xb", DataType.BOOL, ROWS, COLS);
        SDVariable yb = sd.placeHolder("yb", DataType.BOOL, ROWS, COLS);
        SDVariable xf = sd.placeHolder("xf", DataType.FLOAT, ROWS, COLS);
        SDVariable yf = sd.placeHolder("yf", DataType.FLOAT, ROWS, COLS);
        logicCase.graph.build(sd, xb, yb, xf, yf).rename("out");
        sd.setOutputs("out");
    }

    /**
     * The first {@code count} stored bytes of {@code array}, copied while it is reachable. A buffer's {@code asNio()} is
     * a view over native memory that does not keep the buffer alive (BaseDataBuffer.wrappedBuffer is JavaCPP's
     * asByteBuffer), so a view read after the array's last use can read memory the deallocator has freed and reused.
     */
    private static byte[] storedBytes(INDArray array, int count) {
        final ByteBuffer view = array.data().asNio();
        final byte[] bytes = new byte[count];
        for (int i = 0; i < count; i++) bytes[i] = view.get(i);
        Reference.reachabilityFence(array);
        return bytes;
    }

    /**
     * A boolean-logic case under strict ONEDNN stores native's BOOL bytes, true as 0x01, element for element: the BOOL
     * operands cycle every (x, y) pair of the truth table ({@link #boolOperand}), and the FLOAT operands are the
     * comparison witness's ordered edge pairs then the float sweep ({@link #comparisonOperand}). Each iteration
     * shifts the truth table so a replay of the one compiled plan reads different pairs at every position. The plan
     * compiles in a oneDNN-owned segment with no supply.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(BoolLogicCase.class)
    void booleanLogicStoresNativeBooleanBytes(BoolLogicCase logicCase) {
        assumeOneDnnGraph();
        final String context = logicCase.toString();
        final INDArray xf = comparisonOperand(DataType.FLOAT, 0);
        final INDArray yf = comparisonOperand(DataType.FLOAT, 1);
        final List<Map<String, INDArray>> feeds = new ArrayList<>();
        final List<byte[]> expected = new ArrayList<>();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildBoolLogicGraph(reference, logicCase);
            for (int iteration = 0; iteration < 4; iteration++) {
                Map<String, INDArray> feed = new HashMap<>();
                feed.put("xb", boolOperand(iteration, 0));
                feed.put("yb", boolOperand(iteration, 1));
                feed.put("xf", xf);
                feed.put("yf", yf);
                feeds.add(feed);
                final INDArray out = reference.output(feed, "out").get("out").dup('c');
                assertEquals(DataType.BOOL, out.dataType(), context + ": native output dtype");
                expected.add(storedBytes(out, ROWS * COLS));
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }

        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildBoolLogicGraph(sd, logicCase);
            final float[] xv = xf.data().asFloat();
            final float[] yv = yf.data().asFloat();
            for (int iteration = 0; iteration < feeds.size(); iteration++) {
                final INDArray actual = sd.output(feeds.get(iteration), "out").get("out").dup('c');
                assertEquals(DataType.BOOL, actual.dataType(), context + ": output dtype");
                assertArrayEquals(new long[]{ROWS, COLS}, actual.shape(), context + ": output shape");
                final byte[] eb = expected.get(iteration);
                final byte[] ab = storedBytes(actual, ROWS * COLS);
                final byte[] xbb = storedBytes(feeds.get(iteration).get("xb"), ROWS * COLS);
                final byte[] ybb = storedBytes(feeds.get(iteration).get("yb"), ROWS * COLS);
                final StringBuilder diff = new StringBuilder();
                int mismatches = 0;
                for (int i = 0; i < ROWS * COLS; i++) {
                    final int want = eb[i] & 0xff;
                    final int have = ab[i] & 0xff;
                    assertTrue(want == 0 || want == 1,
                            context + ": native stored a BOOL byte that is neither 0x00 nor 0x01: " + want);
                    if (want != have && mismatches++ < REPORTED_MISMATCHES) {
                        diff.append(String.format(Locale.ROOT,
                                "%n  [%d] xb=%d yb=%d xf=%s (0x%08x) yf=%s (0x%08x) native=0x%02x lane=0x%02x", i,
                                xbb[i] & 0xff, ybb[i] & 0xff, xv[i], Float.floatToRawIntBits(xv[i]), yv[i],
                                Float.floatToRawIntBits(yv[i]), want, have));
                    }
                }
                assertTrue(mismatches == 0, context + " iteration=" + iteration + ": " + mismatches
                        + " stored BOOL bytes differ from native's:" + diff);
            }
            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), context + ": strict oneDNN plan was not compiled");
            assertCompiledOnOneDnnWithoutSupply(context, handle);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Operand {@code operand} (0 = x, 1 = y) of the comparison witness at {@code storage}: every ordered pair of
     * {@link #comparisonEdges} first (x walks the pair grid's rows, y its columns), then the float sweep.
     */
    private static INDArray comparisonOperand(DataType storage, int operand) {
        final float[] edges = comparisonEdges(storage);
        final float[] values = floatOperand(0, operand).data().asFloat();
        int i = 0;
        for (float a : edges) {
            for (float b : edges) {
                values[i++] = operand == 0 ? a : b;
            }
        }
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(storage);
    }

    /**
     * Under strict ONEDNN a narrow-storage slot runs on the vendor op wherever the lane casts the storage, and matches
     * native up to TypeCast's reported conventions ({@link #assertNarrowStorageMatchesNative}); a build that cannot
     * run the cast fails closed, the one decline left for it.
     */
    @ParameterizedTest(name = "{0} storage={1}")
    @MethodSource("narrowStorageCases")
    void narrowStorageRunsOnTheVendorOpUnderStrictOneDnn(LaneOp op, DataType storage) {
        assumeOneDnnGraph();
        if (laneCastsStorage(Nd4j.getNativeOps().delegationVendorOpListReport(), storage)) {
            assertNarrowStorageRunsOnTheVendorOp(op, storage, GraphExecutionMode.ONEDNN);
        } else {
            assertFailsClosedUnderStrictOneDnn(op, storage);
        }
    }

    /** The same slot under AUTO: native's values up to TypeCast's reported conventions, wherever it runs. */
    @ParameterizedTest(name = "{0} storage={1}")
    @MethodSource("narrowStorageCases")
    void narrowStorageMatchesNativeUnderAuto(LaneOp op, DataType storage) {
        assumeOneDnnGraph();
        if (laneCastsStorage(Nd4j.getNativeOps().delegationVendorOpListReport(), storage)) {
            assertNarrowStorageRunsOnTheVendorOp(op, storage, GraphExecutionMode.AUTO);
        } else {
            assertRunsOutsideOneDnnUnderAuto(op, storage);
        }
    }

    /**
     * Whether the report's onednn_graph block covers {@code storage} for both {@code TensorOp:WIDEN} and
     * {@code TensorOp:NARROW}: the TypeCast the lane states only where this build can run it.
     */
    private static boolean laneCastsStorage(String report, DataType storage) {
        return typeCastCovers(report, "WIDEN", storage) && typeCastCovers(report, "NARROW", storage);
    }

    private static boolean typeCastCovers(String report, String tensorOp, DataType storage) {
        final String prefix = "DELEGATION_VENDOR_OP onednn_graph dnnl::graph::op::kind::TypeCast covers=TensorOp:"
                + tensorOp + " ";
        for (String line : report.split("\n")) {
            if (!line.startsWith(prefix)) continue;
            final int at = line.indexOf(" dtypes=");
            if (at < 0) return false;
            for (String type : line.substring(at + " dtypes=".length()).trim().split("[/,]")) {
                if (type.equals(storage.name())) return true;
            }
            return false;
        }
        return false;
    }

    /**
     * A LISTED op over the narrowed float sweep under {@code mode}: every iteration matches the eager native reference
     * ({@link #assertNarrowStorageMatchesNative}); under strict ONEDNN the plan compiled on the vendor op with no
     * native region.
     */
    private static void assertNarrowStorageRunsOnTheVendorOp(LaneOp op, DataType storage, GraphExecutionMode mode) {
        final String context = op + " storage=" + storage + " mode=" + mode;
        List<INDArray> xs = new ArrayList<>();
        List<INDArray> ys = new ArrayList<>();
        List<INDArray> expected = new ArrayList<>();
        sweep(op, storage, xs, ys);
        nativeReference(op, storage, xs, ys, expected);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(mode);
            buildGraph(sd, op, storage);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                assertNarrowStorageMatchesNative(context + " iteration=" + iteration, storage, expected.get(iteration),
                        actual);
            }
            if (mode == GraphExecutionMode.ONEDNN) {
                DspHandle handle = sd.dsp();
                assertTrue(handle.isCompiled(), context + ": strict oneDNN plan was not compiled");
                assertCompiledOnOneDnnWithoutSupply(context, handle);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * A narrow-storage output against native's: dtype and shape equal, and every element's raw storage word equal to
     * native's (read from the buffer, never through a conversion that could fold a zero's sign). The exception is a
     * NaN word, which matches any NaN word ({@link KernelCatalogComparison#storageWordsAgree}, ADR-0154 Rule 1).
     */
    private static void assertNarrowStorageMatchesNative(String context, DataType storage, INDArray expected,
                                                         INDArray actual) {
        assertEquals(storage, expected.dataType(), context + ": native output dtype");
        assertEquals(expected.dataType(), actual.dataType(), context + ": output dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": output shape");
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            final ByteBuffer eb = e.data().asNio();
            final ByteBuffer ab = a.data().asNio();
            final StringBuilder diff = new StringBuilder();
            for (int i = 0; i < e.length(); i++) {
                final int want = (eb.get(2 * i) & 0xff) | (eb.get(2 * i + 1) & 0xff) << 8;
                final int have = (ab.get(2 * i) & 0xff) | (ab.get(2 * i + 1) & 0xff) << 8;
                if (!KernelCatalogComparison.storageWordsAgree(storage, want, have)) {
                    diff.append(String.format(Locale.ROOT, " [%d] native=0x%04x lane=0x%04x", i, want, have));
                }
            }
            assertTrue(diff.length() == 0, context + ": the narrow-storage output is not native's, word for word:" + diff);
        }
    }

    /**
     * Both outcomes of the list occur in one process: a listed op compiles on the vendor op and an off-list op
     * fails closed. A suite whose listed cases all silently declined, or whose declined cases all silently
     * compiled, would pass the per-op sweeps above vacuously; this method builds one representative of each itself
     * so it does not depend on the order or the outcome of any other test.
     */
    @Test
    void aListedOpCompilesAndAnOffListOpFailsClosed() {
        assumeOneDnnGraph();
        assertListedOpRunsOnTheVendorOp(LaneOp.ADD);
        assertFailsClosedUnderStrictOneDnn(LaneOp.SIN, null);
    }

    // ── Float reductions ─────────────────────────────────────────────────────────────────────────────────────────

    enum ReduceCase { SUM, MAX, MIN, PROD }

    /**
     * oneDNN Graph implements {@code ReduceSum / ReduceMax / ReduceMin / ReduceProd}. The central
     * {@code reduceMonoidLegality} (ReduceContract.cpp) decides each floating fold from the library's declared
     * semantics.
     *
     * <p>SUM and PROD: the library folds in its own order (no accumulation-order attribute, nativeFoldOrder false), and
     * fold order is a tolerance a parity test applies, never a decline (NumericsPermission.h): the rows are listed with
     * the REASSOCIATED property (KernelLaneTables.h, ADR-0180). Strict ONEDNN compiles them in a oneDNN-owned segment
     * with no supply, and every result, strict and AUTO, is held to the fold envelope {@code ceiling(n) * M}
     * ({@link KernelCatalogComparison#assertFoldMatchesNative}, M = {@link FoldMagnitude#absSum} /
     * {@link FoldMagnitude#absProduct}). The operands are finite and keep every partial sum and product inside the
     * range, the domain REASSOCIATED_RANGE states the envelope for ({@link #reassociatedOperand}).
     *
     * <p>MAX and MIN: the library's vmaxps / vminps fold returns its second operand on a NaN and on a tie, so the lane
     * never asks it for the extreme of the values. It declares native's first-NaN rule (FIRST_NAN_EXACT) statically and
     * composes it exactly (OneDnnGraphKernelExprLane.cpp's oneDnnExactExtreme: the library reduces integer keys and
     * positions only, and the kept element's word is rebuilt from its halves), with no measurement and no host pass, so
     * the rows are listed on every build ({@link #maxMinKeepNativesFirstNanAndEarlierTieOnTheVendor} holds the rows
     * that rule decides). A listed row runs on the vendor in a oneDNN-owned segment with no supply and is bit-exact
     * with native over a sweep that holds NaN, +-0 and +-Inf; an unlisted row fails closed under strict ONEDNN and runs
     * outside oneDNN, bit-exact, under AUTO.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(ReduceCase.class)
    void floatReductionIsListedOnlyWhereTheLaneProvedNativesRule(ReduceCase reduceCase) {
        assumeOneDnnGraph();
        final boolean reassociated = reduceCase == ReduceCase.SUM || reduceCase == ReduceCase.PROD;
        List<INDArray> xs = new ArrayList<>();
        List<INDArray> expected = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            xs.add(reassociated ? reassociatedOperand(iteration, reduceCase) : floatOperand(iteration, 0));
        }
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildReduceGraph(reference, reduceCase);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                expected.add(reference.output(inputs(xs.get(iteration), null), "out").get("out").dup());
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            // SUM and PROD are listed REASSOCIATED, held to the fold envelope. MAX and MIN are native's rule composed
            // exactly. Every case is on the list.
            try (SameDiff strict = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                strict.setDspAutoCompileEnabled(true);
                strict.setDspNativeAutoCompileEnabled(true);
                strict.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
                buildReduceGraph(strict, reduceCase);
                RuntimeException failure = null;
                final List<INDArray> strictResults = new ArrayList<>();
                try {
                    for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                        strictResults.add(strict.output(inputs(xs.get(iteration), null), "out").get("out").dup());
                    }
                } catch (RuntimeException e) {
                    failure = e;
                }
                if (failure != null) {
                    throw new AssertionError(reduceCase + ": strict ONEDNN failed closed on a floating " + reduceCase
                            + (reassociated ? ", which reduceMonoidLegality lists REASSOCIATED on a library-order lane"
                                    : ", which the lane composes exactly on every build") + ": " + failure, failure);
                }
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    assertReduceMatchesNative(reduceCase, reduceCase + " strict iteration=" + iteration,
                            xs.get(iteration), expected.get(iteration), strictResults.get(iteration));
                }
                assertCompiledOnOneDnnWithoutSupply(reduceCase.toString(), strict.dsp());
            }
            try (SameDiff sd = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                buildReduceGraph(sd, reduceCase);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    INDArray actual = sd.output(inputs(xs.get(iteration), null), "out").get("out");
                    assertReduceMatchesNative(reduceCase, reduceCase + " iteration=" + iteration, xs.get(iteration),
                            expected.get(iteration), actual);
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * One reduction result against native's: MAX / MIN raw-bit (native's first-NaN rule composed exactly); SUM / PROD
     * by the fold rule on this lane's engine ({@link KernelCatalogComparison#assertFoldMatchesNative}: the envelope
     * when the lane's fold order and native's do not owe each other their bits, bit-exact when they do), over the
     * {@code COLS} elements of each row.
     */
    private static void assertReduceMatchesNative(ReduceCase reduceCase, String context, INDArray x, INDArray expected,
                                                  INDArray actual) {
        switch (reduceCase) {
            case SUM:
                KernelCatalogComparison.assertFoldMatchesNative(LaneUnderTest.ONEDNN_GRAPH.coverageEngineName,
                        FoldUlp.Family.SUM, context, expected, actual, FoldMagnitude.absSum(x, true, 1), COLS, 0.0);
                break;
            case PROD:
                KernelCatalogComparison.assertFoldMatchesNative(LaneUnderTest.ONEDNN_GRAPH.coverageEngineName,
                        FoldUlp.Family.PROD, context, expected, actual, FoldMagnitude.absProduct(x, true, 1), COLS,
                        0.0);
                break;
            default:
                assertMatmulBitExact(context, expected, actual);
                break;
        }
    }

    /**
     * A finite {@code ROWS x COLS} operand whose every partial sum (SUM) or partial product (PROD) stays inside the
     * FLOAT32 normal range, so the fold envelope holds for any association (REASSOCIATED_RANGE, ADR-0180), and moves
     * every iteration. SUM: a linear sweep over +-120 interleaved with a log-spaced sweep over 1e-6..1e3 of both signs
     * and signed zeros. PROD: factors in [0.97, 1.03] of both signs, so |prod| over a row of COLS factors stays within
     * [0.97^COLS, 1.03^COLS].
     */
    private static INDArray reassociatedOperand(int iteration, ReduceCase reduceCase) {
        final int n = ROWS * COLS;
        float[] values = new float[n];
        for (int i = 0; i < n; i++) {
            final int step = (i * 37 + iteration * 13) % 1009;
            final double t = step / 1009.0;
            final double sign = (i / 3 + iteration) % 2 == 0 ? 1.0 : -1.0;
            double v;
            if (reduceCase == ReduceCase.PROD) {
                v = sign * (0.97 + 0.06 * t);
            } else {
                switch (i % 3) {
                    case 0:
                        v = (t * 2.0 - 1.0) * 120.0;
                        break;
                    case 1:
                        v = sign * Math.pow(10.0, t * 9.0 - 6.0);
                        break;
                    default:
                        v = step % 7 == 0 ? sign * 0.0 : sign * t;
                        break;
                }
            }
            values[i] = (float) v;
        }
        return Nd4j.createFromArray(values).reshape(ROWS, COLS);
    }

    private static void buildReduceGraph(SameDiff sd, ReduceCase reduceCase) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, ROWS, COLS);
        switch (reduceCase) {
            case SUM:
                x.sum("out", true, 1);
                break;
            case MAX:
                x.max("out", true, 1);
                break;
            case MIN:
                x.min("out", true, 1);
                break;
            default:
                x.prod("out", true, 1);
                break;
        }
        sd.setOutputs("out");
    }

    private static final int FIRST_NAN_ROWS = 12;
    private static final int FIRST_NAN_COLS = 37;

    /**
     * Which axes a first-NaN case reduces: the last; the first (the same rows laid out as columns); or both at once, so
     * the whole matrix is one row whose C order crosses the row boundary.
     */
    enum ReduceAxes { LAST, FIRST, BOTH }

    /**
     * The rows native's floating MAX / MIN rule decides beyond the plain extreme (ADR-0182, INC-513): a NaN anywhere
     * makes the result a NaN (a later number, a later NaN, a signalling NaN, the payload 0x123 and a sign-negative NaN
     * included), and of tied elements the EARLIER one wins (+0 / -0 included). Which NaN is free: a MAX / MIN value is
     * VALUE_COMPUTE (ADR-0154 Rule 1, 2026-11-28), so a NaN matches any NaN. oneDNN Graph's
     * ReduceMax / ReduceMin cannot keep either (its fold returns an operand by position), so the lane composes the rule
     * from integer keys and positions and rebuilds the kept element's word (oneDnnExactExtreme). Each row runs under
     * strict ONEDNN and is compared raw-bit with the native op; the special positions move every iteration, so every
     * replay of the one compiled plan keeps different elements. 37 columns reach the library's vector body and its
     * tail; FIRST and BOTH reach a non-last axis and a multi-axis C order.
     *
     * <p>BFLOAT16 and HALF run the same rows narrowed once (as {@link #floatOperand(int, int, DataType)} narrows):
     * their rows compute in float (NATIVE_FLOAT), so the lane widens the input exactly, keeps one element in f32 and
     * narrows it exactly, on every host: the +-0 tie stays exact and a NaN stays a NaN. Their outputs compare raw-bit
     * too, a NaN against any NaN.
     */
    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("firstNanCases")
    void maxMinKeepNativesFirstNanAndEarlierTieOnTheVendor(ReduceCase reduceCase, DataType storage, ReduceAxes axes) {
        assumeOneDnnGraph();
        final boolean isMax = reduceCase == ReduceCase.MAX;
        final String context = reduceCase + "/" + storage + "/" + axes;
        List<INDArray> xs = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            INDArray rows = firstNanRows(isMax, iteration);
            if (axes == ReduceAxes.FIRST) rows = rows.transpose().dup('c');
            xs.add(rows.castTo(storage));
        }
        List<INDArray> expected = new ArrayList<>();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            try (SameDiff reference = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(false);
                buildFirstNanReduceGraph(reference, isMax, storage, axes);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    expected.add(reference.output(inputs(xs.get(iteration), null), "out").get("out").dup());
                }
            }
            try (SameDiff strict = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                strict.setDspAutoCompileEnabled(true);
                strict.setDspNativeAutoCompileEnabled(true);
                strict.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
                buildFirstNanReduceGraph(strict, isMax, storage, axes);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    INDArray actual = strict.output(inputs(xs.get(iteration), null), "out").get("out");
                    assertRawBitExact(context + " strict iteration=" + iteration, expected.get(iteration), actual);
                }
                assertCompiledOnOneDnnWithoutSupply(context, strict.dsp());
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
        if (storage == DataType.FLOAT && axes == ReduceAxes.LAST) {
            // Native's own answers for the payload rows are NaNs, so a native regression that loses the NaN cannot pass
            // both sides. Which NaN is free (ADR-0154 Rule 1).
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                final INDArray answer = expected.get(iteration);
                assertTrue(Float.isNaN(answer.getFloat(11, 0)),
                        context + ": native propagates the NaN of row 11, iteration=" + iteration);
                assertTrue(Float.isNaN(answer.getFloat(3, 0)),
                        context + ": native propagates the NaN of row 3, iteration=" + iteration);
            }
        }
    }

    private static Stream<Arguments> firstNanCases() {
        List<Arguments> cases = new ArrayList<>();
        for (ReduceCase reduceCase : new ReduceCase[] {ReduceCase.MAX, ReduceCase.MIN}) {
            for (DataType storage : new DataType[] {DataType.FLOAT, DataType.BFLOAT16, DataType.HALF}) {
                for (ReduceAxes axes : ReduceAxes.values()) {
                    cases.add(Arguments.of(reduceCase, storage, axes));
                }
            }
        }
        return cases.stream();
    }

    // ── MAX / MIN ordered picks: NaN in either slot, signed-zero ties, broadcast ──────────────────────────────────────

    enum PickOp { MAX, MIN }

    /** Which operand, if either, is the [1, C] row the other's rows broadcast against. */
    enum PickShape { SAME, SECOND_BROADCAST, FIRST_BROADCAST }

    /**
     * The FLOAT32 (first, second) words each ordered-pick cell pairs: NaNs of both signs and payloads in either slot
     * against a number, -0, +inf and another NaN; +0 / -0 ties in both orders and equal ties; +-inf; +-subnormal.
     */
    private static final int[][] PICK_PAIRS = {
            {0x7fc00000, 0x3f800000}, {0x3f800000, 0x7fc00000}, {0xffc00000, 0xbf800000}, {0xbf800000, 0xffc00000},
            {0x7fc00123, 0x80000000}, {0x80000000, 0x7fc00123}, {0xffc54321, 0x7f800000}, {0xff800000, 0xffc54321},
            {0x7fc00000, 0xffc00000}, {0xffc00000, 0x7fc00000}, {0x00000000, 0x80000000}, {0x80000000, 0x00000000},
            {0x00000000, 0x00000000}, {0x80000000, 0x80000000}, {0x3f800000, 0x3f800000}, {0x7f800000, 0xff800000},
            {0xff800000, 0x7f800000}, {0x00000001, 0x80000001}, {0x80000001, 0x00000001}, {0x40490fdb, 0xc2b00000}};
    private static final int PICK_ROWS = 3;
    /** 37 columns reach the library's vector body and its tail. */
    private static final int PICK_COLS = 37;

    /**
     * Native's sd_max / sd_min are {@code a > b ? a : b} / {@code a < b ? a : b}: the SECOND operand on a NaN in either
     * slot and on a tie, +0 against -0 included. The lane maps MAX / MIN onto the vendor Maximum / Minimum in that
     * (a, b) order where the compile-time contract kOneDnnOrderedPick is RETURNS_SECOND_SLOT (x86-64: every
     * implementation oneDNN Graph dispatches returns src1 there). This cell pairs each special word with each other in
     * both slots, at the same shape and with either operand a broadcast [1, C] row (which oneDNN keeps in its own slot
     * for max / min), and compares the result raw-bit with the eager native op: a zero's sign and every narrow-storage
     * word that is not a NaN. A NaN matches any NaN (ADR-0154 Rule 1), but a NaN against a number still fails. That is
     * how a pick of the wrong slot shows. BFLOAT16 / HALF operands are narrowed once (castTo). FLOAT pins native's own
     * answer under the same rule, so a native regression cannot pass both sides. Strict ONEDNN wherever the lane casts the storage (always for FLOAT), AUTO otherwise.
     */
    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("orderedPickCases")
    void orderedPickKeepsNativesOperandOnNanAndSignedZeroTies(PickOp op, PickShape shape, DataType storage) {
        assumeOneDnnGraph();
        final String context = op + "/" + shape + "/" + storage;
        final boolean strict = storage == DataType.FLOAT
                || laneCastsStorage(Nd4j.getNativeOps().delegationVendorOpListReport(), storage);
        final int firstRows = shape == PickShape.FIRST_BROADCAST ? 1 : PICK_ROWS;
        final int secondRows = shape == PickShape.SECOND_BROADCAST ? 1 : PICK_ROWS;
        List<INDArray> xs = new ArrayList<>();
        List<INDArray> ys = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            xs.add(pickOperand(0, firstRows, iteration, storage));
            ys.add(pickOperand(1, secondRows, iteration, storage));
        }
        List<INDArray> expected = new ArrayList<>();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            try (SameDiff reference = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(false);
                buildPickGraph(reference, op, firstRows, secondRows, storage);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    INDArray answer = reference.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out")
                            .dup();
                    if (storage == DataType.FLOAT && shape == PickShape.SAME) {
                        float[] x = xs.get(iteration).dup().data().asFloat();
                        float[] y = ys.get(iteration).dup().data().asFloat();
                        float[] z = answer.data().asFloat();
                        for (int i = 0; i < z.length; i++) {
                            final float pick = op == PickOp.MAX ? (x[i] > y[i] ? x[i] : y[i]) : (x[i] < y[i] ? x[i] : y[i]);
                            assertTrue(KernelCatalogComparison.storageWordsAgree(DataType.FLOAT,
                                            Float.floatToRawIntBits(pick), Float.floatToRawIntBits(z[i])),
                                    context + ": native's own pick of (0x" + Integer.toHexString(Float.floatToRawIntBits(x[i]))
                                            + ", 0x" + Integer.toHexString(Float.floatToRawIntBits(y[i])) + ") at [" + i
                                            + "], iteration=" + iteration);
                        }
                    }
                    expected.add(answer);
                }
            }
            try (SameDiff lane = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                lane.setDspAutoCompileEnabled(true);
                lane.setDspNativeAutoCompileEnabled(true);
                lane.setGraphExecutionMode(strict ? GraphExecutionMode.ONEDNN : GraphExecutionMode.AUTO);
                buildPickGraph(lane, op, firstRows, secondRows, storage);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    INDArray actual = lane.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                    final String at = context + (strict ? " strict" : " auto") + " iteration=" + iteration;
                    if (storage == DataType.FLOAT) {
                        assertRawBitExact(at, expected.get(iteration), actual);
                    } else {
                        assertNarrowStorageMatchesNative(at, storage, expected.get(iteration), actual);
                    }
                }
                if (strict) assertCompiledOnOneDnnWithoutSupply(context, lane.dsp());
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static Stream<Arguments> orderedPickCases() {
        List<Arguments> cases = new ArrayList<>();
        for (PickOp op : PickOp.values()) {
            for (PickShape shape : PickShape.values()) {
                for (DataType storage : new DataType[] {DataType.FLOAT, DataType.BFLOAT16, DataType.HALF}) {
                    cases.add(Arguments.of(op, shape, storage));
                }
            }
        }
        return cases.stream();
    }

    /**
     * Slot {@code slot} of {@link #PICK_PAIRS} over a [rows, PICK_COLS] tile: column c of row r holds pair
     * (c + 7 r + 3 iteration), so row 0 of a broadcast operand meets the other operand's row 0 pair for pair.
     */
    private static INDArray pickOperand(int slot, int rows, int iteration, DataType storage) {
        float[] values = new float[rows * PICK_COLS];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < PICK_COLS; c++) {
                values[r * PICK_COLS + c] =
                        Float.intBitsToFloat(PICK_PAIRS[(c + 7 * r + 3 * iteration) % PICK_PAIRS.length][slot]);
            }
        }
        INDArray tile = Nd4j.createFromArray(values).reshape(rows, PICK_COLS);
        return storage == DataType.FLOAT ? tile : tile.castTo(storage);
    }

    private static void buildPickGraph(SameDiff sd, PickOp op, int firstRows, int secondRows, DataType storage) {
        SDVariable x = sd.placeHolder("x", storage, firstRows, PICK_COLS);
        SDVariable y = sd.placeHolder("y", storage, secondRows, PICK_COLS);
        (op == PickOp.MAX ? sd.math().max(x, y) : sd.math().min(x, y)).rename("out");
        sd.setOutputs("out");
    }

    private static void buildFirstNanReduceGraph(SameDiff sd, boolean isMax, DataType storage, ReduceAxes axes) {
        final SDVariable x = axes == ReduceAxes.FIRST
                ? sd.placeHolder("x", storage, FIRST_NAN_COLS, FIRST_NAN_ROWS)
                : sd.placeHolder("x", storage, FIRST_NAN_ROWS, FIRST_NAN_COLS);
        final long[] dimensions = axes == ReduceAxes.LAST ? new long[] {1}
                : axes == ReduceAxes.FIRST ? new long[] {0} : new long[] {0, 1};
        if (isMax) {
            x.max("out", true, dimensions);
        } else {
            x.min("out", true, dimensions);
        }
        sd.setOutputs("out");
    }

    /**
     * DOUBLE MAX / MIN keep a NaN (rows holding the payload 0x123 and a sign-negative NaN) and the earlier of +0 / -0
     * on whichever lane AUTO picks: REDUCE covers FLOAT32 alone on oneDNN Graph, so a DOUBLE row runs on another lane
     * or as the native op, and must keep native's bits there too, except that a NaN matches any NaN (ADR-0154 Rule 1).
     * Native's own answers are pinned under the same rule.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = ReduceCase.class, names = {"MAX", "MIN"})
    void doubleMaxMinKeepsTheFirstNanWordAndTheEarlierZero(ReduceCase reduceCase) {
        assumeOneDnnGraph();
        final boolean isMax = reduceCase == ReduceCase.MAX;
        final long payload = 0x7ff8000000000123L;
        final long negativeNan = 0xfff8000000000456L;
        final long positiveZero = 0L;
        final long negativeZero = 0x8000000000000000L;
        final double side = isMax ? -1.0 : 1.0;
        final double[] values = new double[FIRST_NAN_ROWS * FIRST_NAN_COLS];
        for (int i = 0; i < values.length; i++) {
            values[i] = side * (1.0 + (i * 13 % 89) * 0.0625);
        }
        // 0: the payload NaN, then a winning number. 1: the sign-negative NaN, then the payload NaN.
        // 2: +0 then -0. 3: -0 then +0. The rest: the filler alone.
        values[2] = Double.longBitsToDouble(payload);
        values[20] = isMax ? 1.0e300 : -1.0e300;
        values[FIRST_NAN_COLS] = Double.longBitsToDouble(negativeNan);
        values[FIRST_NAN_COLS + 30] = Double.longBitsToDouble(payload);
        values[2 * FIRST_NAN_COLS + 4] = Double.longBitsToDouble(positiveZero);
        values[2 * FIRST_NAN_COLS + 25] = Double.longBitsToDouble(negativeZero);
        values[3 * FIRST_NAN_COLS + 4] = Double.longBitsToDouble(negativeZero);
        values[3 * FIRST_NAN_COLS + 25] = Double.longBitsToDouble(positiveZero);
        final INDArray x = Nd4j.createFromArray(values).reshape(FIRST_NAN_ROWS, FIRST_NAN_COLS);
        final INDArray expected;
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            try (SameDiff reference = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(false);
                buildFirstNanReduceGraph(reference, isMax, DataType.DOUBLE, ReduceAxes.LAST);
                expected = reference.output(inputs(x, null), "out").get("out").dup();
            }
            assertTrue(Double.isNaN(expected.getDouble(0, 0)), reduceCase + ": native row 0 propagates the NaN");
            assertTrue(Double.isNaN(expected.getDouble(1, 0)), reduceCase + ": native row 1 propagates the NaN");
            assertEquals(positiveZero, Double.doubleToRawLongBits(expected.getDouble(2, 0)), reduceCase + ": native row 2");
            assertEquals(negativeZero, Double.doubleToRawLongBits(expected.getDouble(3, 0)), reduceCase + ": native row 3");
            try (SameDiff sd = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                buildFirstNanReduceGraph(sd, isMax, DataType.DOUBLE, ReduceAxes.LAST);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    final INDArray actual = sd.output(inputs(x, null), "out").get("out");
                    final double[] e = expected.dup().data().asDouble();
                    final double[] a = actual.dup().data().asDouble();
                    assertEquals(e.length, a.length, reduceCase + ": length");
                    for (int i = 0; i < e.length; i++) {
                        assertTrue(KernelCatalogComparison.storageWordsAgree(DataType.DOUBLE,
                                        Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i])),
                                reduceCase + "/DOUBLE iteration=" + iteration + " row=" + i + ": native=0x"
                                        + Long.toHexString(Double.doubleToRawLongBits(e[i])) + " lane=0x"
                                        + Long.toHexString(Double.doubleToRawLongBits(a[i])));
                    }
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static final int BEYOND_EXACT_POSITIONS = (1 << 24) + 3;

    /**
     * A reduced axis longer than 2^24, past which an f32 no longer holds every position: the lane holds the positions as
     * base-4096 digits (oneDnnPositionDigits) and still keeps native's element, under strict ONEDNN, raw-bit. One plan
     * runs two inputs:
     * <ul>
     *   <li>a NaN wins: the payload-0x123 NaN at 2^24 + 1, before a sign-negative NaN at 2^24 + 2, makes the result a
     *   NaN, and which NaN is free (ADR-0154 Rule 1);</li>
     *   <li>the extreme is a zero tie across the boundary, -0 at 3 and +0 at 2^24 + 1, and the earlier -0 wins.</li>
     * </ul>
     * Native's own answers are pinned. Run alone: the composition holds tens of full-length f32 intermediates (a few
     * GiB).
     */
    @Test
    @Tag(TagNames.LONG_TEST)
    @Tag(TagNames.LARGE_RESOURCES)
    void maxOverAnAxisLongerThan2To24KeepsNativesElement() {
        assumeOneDnnGraph();
        final float[] nanValues = new float[BEYOND_EXACT_POSITIONS];
        final float[] tieValues = new float[BEYOND_EXACT_POSITIONS];
        for (int i = 0; i < BEYOND_EXACT_POSITIONS; i++) {
            nanValues[i] = -1.0f - (i % 1021) * 0.0625f;
            tieValues[i] = nanValues[i];
        }
        nanValues[(1 << 24) + 1] = Float.intBitsToFloat(0x7fc00123);
        nanValues[(1 << 24) + 2] = Float.intBitsToFloat(0xffc00456);
        tieValues[3] = Float.intBitsToFloat(0x80000000);
        tieValues[(1 << 24) + 1] = 0.0f;
        final List<INDArray> xs = new ArrayList<>();
        xs.add(Nd4j.createFromArray(nanValues).reshape(1, BEYOND_EXACT_POSITIONS));
        xs.add(Nd4j.createFromArray(tieValues).reshape(1, BEYOND_EXACT_POSITIONS));
        final int[] nativeBits = {0x7fc00123, 0x80000000};
        final List<INDArray> expected = new ArrayList<>();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            try (SameDiff reference = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(false);
                buildLongMaxGraph(reference);
                for (int i = 0; i < xs.size(); i++) {
                    expected.add(reference.output(inputs(xs.get(i), null), "out").get("out").dup());
                    assertTrue(KernelCatalogComparison.storageWordsAgree(DataType.FLOAT, nativeBits[i],
                                    Float.floatToRawIntBits(expected.get(i).getFloat(0, 0))),
                            "native's answer for input " + i + ": 0x"
                                    + Integer.toHexString(Float.floatToRawIntBits(expected.get(i).getFloat(0, 0))));
                }
            }
            try (SameDiff strict = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                strict.setDspAutoCompileEnabled(true);
                strict.setDspNativeAutoCompileEnabled(true);
                strict.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
                buildLongMaxGraph(strict);
                for (int i = 0; i < xs.size(); i++) {
                    assertRawBitExact("MAX over 2^24 + 3 input " + i, expected.get(i),
                            strict.output(inputs(xs.get(i), null), "out").get("out"));
                }
                assertCompiledOnOneDnnWithoutSupply("MAX over 2^24 + 3", strict.dsp());
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildLongMaxGraph(SameDiff sd) {
        sd.placeHolder("x", DataType.FLOAT, 1, BEYOND_EXACT_POSITIONS).max("out", true, 1);
        sd.setOutputs("out");
    }

    /**
     * MAX / MIN over an empty reduced axis ([3, 0] along axis 1) under strict ONEDNN equal native's empty reduction,
     * raw-bit: the lane writes the monoid's identity (the library refuses a zero-extent reduction) and the central pass
     * joins the row's own start. The call must not fail closed.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = ReduceCase.class, names = {"MAX", "MIN"})
    void maxMinOverAnEmptyAxisEqualNativeUnderStrictOneDnn(ReduceCase reduceCase) {
        assumeOneDnnGraph();
        final boolean isMax = reduceCase == ReduceCase.MAX;
        final INDArray x = Nd4j.create(DataType.FLOAT, 3, 0);
        final INDArray expected;
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            try (SameDiff reference = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(false);
                buildEmptyAxisGraph(reference, isMax);
                expected = reference.output(inputs(x, null), "out").get("out").dup();
            }
            try (SameDiff strict = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                strict.setDspAutoCompileEnabled(true);
                strict.setDspNativeAutoCompileEnabled(true);
                strict.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
                buildEmptyAxisGraph(strict, isMax);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    assertRawBitExact(reduceCase + " over an empty axis, iteration=" + iteration, expected,
                            strict.output(inputs(x, null), "out").get("out"));
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildEmptyAxisGraph(SameDiff sd, boolean isMax) {
        final SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 0);
        if (isMax) {
            x.max("out", true, 1);
        } else {
            x.min("out", true, 1);
        }
        sd.setOutputs("out");
    }

    enum SoftmaxCase { SOFTMAX, LOG_SOFTMAX }

    /**
     * softmax / log_softmax over rows holding a NaN (the payload 0x123, a sign-negative NaN), a +-0 tie at the row's
     * extreme and infinities. Their row max is a skip-update MAX pass, which the central legality lets onto this lane
     * only with FIRST_NAN_EXACT declared and a map that drops every NaN (reduceMapDropsNaN). Under strict ONEDNN the
     * graph either compiles on the vendor with no supply or fails closed as a lowering failure; under AUTO it runs
     * wherever the dispatcher places it. Either way every element keeps native's NaN-ness and infinities exactly, and
     * every finite value agrees within the exp-sum's reported fold bound.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(SoftmaxCase.class)
    void softmaxRowsHoldingNanKeepNativesNanRule(SoftmaxCase softmaxCase) {
        assumeOneDnnGraph();
        final int rows = 6;
        final float[] values = new float[rows * FIRST_NAN_COLS];
        for (int i = 0; i < values.length; i++) {
            values[i] = -2.0f + (i * 7 % 33) * 0.125f;
        }
        values[3] = Float.intBitsToFloat(0x7fc00123);
        values[FIRST_NAN_COLS] = Float.intBitsToFloat(0xffc00456);
        values[FIRST_NAN_COLS + 30] = Float.intBitsToFloat(0x7fc00123);
        for (int c = 0; c < FIRST_NAN_COLS; c++) {
            values[2 * FIRST_NAN_COLS + c] = -1.0f - c * 0.25f;
        }
        values[2 * FIRST_NAN_COLS + 6] = Float.intBitsToFloat(0x80000000);
        values[2 * FIRST_NAN_COLS + 19] = 0.0f;
        values[3 * FIRST_NAN_COLS + 5] = Float.POSITIVE_INFINITY;
        values[4 * FIRST_NAN_COLS + 7] = Float.NEGATIVE_INFINITY;
        final INDArray x = Nd4j.createFromArray(values).reshape(rows, FIRST_NAN_COLS);
        final INDArray expected;
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            try (SameDiff reference = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(false);
                buildSoftmaxGraph(reference, softmaxCase, rows);
                expected = reference.output(inputs(x, null), "out").get("out").dup();
            }
            try (SameDiff strict = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                strict.setDspAutoCompileEnabled(true);
                strict.setDspNativeAutoCompileEnabled(true);
                strict.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
                buildSoftmaxGraph(strict, softmaxCase, rows);
                final List<INDArray> results = new ArrayList<>();
                RuntimeException failure = null;
                try {
                    for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                        results.add(strict.output(inputs(x, null), "out").get("out").dup());
                    }
                } catch (RuntimeException e) {
                    failure = e;
                }
                if (failure != null) {
                    assertIsALoweringFailure(softmaxCase.toString(), failure);
                } else {
                    for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                        assertSoftmaxMatchesNative(softmaxCase + " strict iteration=" + iteration, expected,
                                results.get(iteration));
                    }
                    assertCompiledOnOneDnnWithoutSupply(softmaxCase.toString(), strict.dsp());
                }
            }
            try (SameDiff sd = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                buildSoftmaxGraph(sd, softmaxCase, rows);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    assertSoftmaxMatchesNative(softmaxCase + " iteration=" + iteration, expected,
                            sd.output(inputs(x, null), "out").get("out"));
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildSoftmaxGraph(SameDiff sd, SoftmaxCase softmaxCase, int rows) {
        final SDVariable x = sd.placeHolder("x", DataType.FLOAT, rows, FIRST_NAN_COLS);
        if (softmaxCase == SoftmaxCase.SOFTMAX) {
            sd.nn().softmax("out", x, 1);
        } else {
            sd.nn().logSoftmax("out", x, 1);
        }
        sd.setOutputs("out");
    }

    /** NaN-ness and infinities exactly; finite values within 1e-5 relative (the exp-sum's reported fold bound). */
    private static void assertSoftmaxMatchesNative(String context, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        final float[] e = expected.dup().data().asFloat();
        final float[] a = actual.dup().data().asFloat();
        for (int i = 0; i < e.length; i++) {
            if (Float.isNaN(e[i]) || Float.isNaN(a[i])) {
                assertTrue(Float.isNaN(e[i]) && Float.isNaN(a[i]),
                        context + "[" + i + "]: native=" + e[i] + " compiled=" + a[i]);
            } else if (Float.isInfinite(e[i]) || Float.isInfinite(a[i])) {
                assertEquals(e[i], a[i], context + "[" + i + "]");
            } else {
                assertEquals(e[i], a[i], 1.0e-5f * Math.max(1.0f, Math.abs(e[i])), context + "[" + i + "]");
            }
        }
    }

    /**
     * One row per case, over a filler on the losing side of every special value (negative for MAX, positive for MIN,
     * so a zero or a subnormal is the row's extreme where a row holds one). {@code shift} moves every special position
     * each iteration.
     */
    private static INDArray firstNanRows(boolean isMax, int iteration) {
        final int quietA = 0x7fc12345;
        final int quietB = 0xffc54321;
        final int signalling = 0x7fa00001;
        final int positiveZero = 0x00000000;
        final int negativeZero = 0x80000000;
        final float side = isMax ? -1.0f : 1.0f;
        final int winner = Float.floatToRawIntBits(isMax ? 1.0e30f : -1.0e30f);
        final int infinity = Float.floatToRawIntBits(isMax ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY);
        final int shift = iteration % 5;
        final int later = 20 + shift;
        int[][] bits = new int[FIRST_NAN_ROWS][FIRST_NAN_COLS];
        for (int r = 0; r < FIRST_NAN_ROWS; r++) {
            for (int c = 0; c < FIRST_NAN_COLS; c++) {
                bits[r][c] = Float.floatToRawIntBits(side * (1.0f + ((r * 31 + c * 7 + iteration * 5) % 97) * 0.125f));
            }
        }
        // 0: a NaN, then a number that beats every other element.
        bits[0][shift] = quietA;
        bits[0][later] = winner;
        // 1: that number first, then a NaN: the NaN still wins.
        bits[1][shift] = winner;
        bits[1][later] = quietA;
        // 2 / 3: two NaNs of different payloads and signs, in both orders: the first keeps its bits.
        bits[2][shift] = quietA;
        bits[2][later] = quietB;
        bits[3][shift] = quietB;
        bits[3][later] = quietA;
        // 4 / 5: +0 and -0 are the extreme, in both orders: the earlier zero wins.
        bits[4][shift] = positiveZero;
        bits[4][later] = negativeZero;
        bits[5][shift] = negativeZero;
        bits[5][later] = positiveZero;
        // 6: a signalling NaN, then a quiet one: the signalling NaN's own bits.
        bits[6][shift] = signalling;
        bits[6][later] = quietB;
        // 7: every element a NaN, alternating payloads: the first.
        for (int c = 0; c < FIRST_NAN_COLS; c++) {
            bits[7][c] = (c + shift) % 2 == 0 ? quietA : quietB;
        }
        // 8: the extreme's infinity, then a NaN.
        bits[8][shift] = infinity;
        bits[8][later] = quietB;
        // 9: a zero, then the smallest subnormal beyond it: the subnormal, not a denormals-are-zero tie.
        bits[9][shift] = isMax ? positiveZero : negativeZero;
        bits[9][later] = isMax ? 0x00000001 : 0x80000001;
        // 10: the plain filler alone.
        // 11: a -0 at the extreme's side, then the payload-0x123 NaN, then a sign-negative NaN: 0x7fc00123.
        bits[11][shift] = negativeZero;
        bits[11][shift + 3] = 0x7fc00123;
        bits[11][later] = 0xffc00456;
        float[] values = new float[FIRST_NAN_ROWS * FIRST_NAN_COLS];
        for (int r = 0; r < FIRST_NAN_ROWS; r++) {
            for (int c = 0; c < FIRST_NAN_COLS; c++) {
                values[r * FIRST_NAN_COLS + c] = Float.intBitsToFloat(bits[r][c]);
            }
        }
        return Nd4j.createFromArray(values).reshape(FIRST_NAN_ROWS, FIRST_NAN_COLS);
    }

    /**
     * Raw-bit comparison: the sign of a zero and every word that is not a NaN must match. A NaN matches any NaN, of
     * any payload and sign, signalling or quiet ({@link KernelCatalogComparison#storageWordsAgree}, ADR-0154 Rule 1),
     * and never a number.
     */
    private static void assertRawBitExact(String context, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        float[] e = expected.dup().data().asFloat();
        float[] a = actual.dup().data().asFloat();
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        for (int i = 0; i < e.length; i++) {
            final int eb = Float.floatToRawIntBits(e[i]);
            final int ab = Float.floatToRawIntBits(a[i]);
            if (KernelCatalogComparison.storageWordsAgree(DataType.FLOAT, eb, ab)) continue;
            if (mismatches++ < REPORTED_MISMATCHES) {
                report.append("\n  [").append(i).append("] native=0x").append(Integer.toHexString(eb))
                        .append(" compiled=0x").append(Integer.toHexString(ab));
            }
        }
        if (mismatches > 0) {
            fail(context + ": compiled output is not raw-bit exact with native in " + mismatches + "/" + e.length
                    + " elements:" + report);
        }
    }

    // ── NEG: the sign-bit operation, raw bits ────────────────────────────────────────────────────────────────────

    /**
     * The FLOAT32 words NEG's raw-bit cell negates: quiet NaNs of both signs with several payloads, signalling NaNs of
     * both signs, +-0, +-inf, the smallest and largest subnormals, the smallest normals, +-1, the largest finite
     * values, pi and -88.
     */
    private static final int[] NEG_WORDS = {
            0x7fc00000, 0xffc00000, 0x7fc00123, 0xffc54321, 0x7fffffff, 0xffffffff, 0x7f800001, 0xff812345,
            0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff,
            0x00800000, 0x80800000, 0x3f800000, 0xbf800000, 0x7f7fffff, 0xff7fffff, 0x40490fdb, 0xc2b00000};
    /** 37 columns reach the library's vector body and its tail, as the first-NaN rows do. */
    private static final int NEG_COLS = 37;

    /**
     * NEG in native is IEEE 754's sign-bit operation: a float's operator- (and float16 / bfloat16's, ^0x8000) flips the
     * sign bit of every word. NEG is VALUE_COMPUTE (ADR-0154 Rule 1, 2026-11-28), so on a NaN only NaN-ness is
     * contract. On every other word (±0, ±inf, subnormals, normals) the flip is exact, which a {@code floatToIntBits}
     * value sweep could not see on a zero. This cell runs NEG over {@link #NEG_WORDS}, rotated every iteration so each
     * replay of the one compiled plan sees each word at a different position, under strict ONEDNN, and compares raw
     * bits with the eager native op ({@link #assertRawBitExact}). Native's own answer is pinned to the input word with
     * its sign bit flipped under the same rule, so a native regression cannot pass both sides.
     */
    @Test
    void negFlipsTheSignBitOfEveryFloatWordOnTheVendor() {
        assumeOneDnnGraph();
        List<INDArray> xs = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            float[] values = new float[ROWS * NEG_COLS];
            for (int i = 0; i < values.length; i++) {
                values[i] = Float.intBitsToFloat(NEG_WORDS[(i + iteration * 5) % NEG_WORDS.length]);
            }
            xs.add(Nd4j.createFromArray(values).reshape(ROWS, NEG_COLS));
        }
        List<INDArray> expected = new ArrayList<>();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            try (SameDiff reference = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(false);
                buildNegGraph(reference);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    INDArray answer = reference.output(inputs(xs.get(iteration), null), "out").get("out").dup();
                    float[] in = xs.get(iteration).dup().data().asFloat();
                    float[] out = answer.data().asFloat();
                    for (int i = 0; i < in.length; i++) {
                        assertTrue(KernelCatalogComparison.storageWordsAgree(DataType.FLOAT,
                                        Float.floatToRawIntBits(in[i]) ^ 0x80000000, Float.floatToRawIntBits(out[i])),
                                "native NEG flips the sign bit of word 0x"
                                        + Integer.toHexString(Float.floatToRawIntBits(in[i])) + " at [" + i
                                        + "], iteration=" + iteration);
                    }
                    expected.add(answer);
                }
            }
            try (SameDiff strict = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                strict.setDspAutoCompileEnabled(true);
                strict.setDspNativeAutoCompileEnabled(true);
                strict.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
                buildNegGraph(strict);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    INDArray actual = strict.output(inputs(xs.get(iteration), null), "out").get("out");
                    assertRawBitExact("NEG strict iteration=" + iteration, expected.get(iteration), actual);
                }
                assertCompiledOnOneDnnWithoutSupply("NEG raw bits", strict.dsp());
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildNegGraph(SameDiff sd) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, ROWS, NEG_COLS);
        sd.math().neg(x).rename("out");
        sd.setOutputs("out");
    }

    // ── relu Maximum idiom thresholds ────────────────────────────────────────────────────────────────────────────

    /**
     * RELU's LISTED entry above is only exercised at its default threshold (0.0) by
     * {@link #listedOpIsBitExactOnTheVendorOp}'s generic sweep. kexprReluIdiom folds
     * {@code select(x<threshold,threshold,x)} for an arbitrary threshold, not just zero, under the compile-time
     * ordered-pick contract {@code kOneDnnOrderedPick} (OneDnnGraphKernelExprLane.cpp) -- this test exercises the
     * compiled oneDNN path at three thresholds {0.0, 1.5, -2.5},
     * over the same EDGES-seeded operand sweep {@link #floatOperand(int, int)} uses (NaN, +-0, +-Inf, a denormal,
     * and the structured pseudo-random fill), and asserts both bit-exactness against the eager native reference and
     * that the slot compiled into the oneDNN graph with no native region.
     */
    @ParameterizedTest(name = "threshold={0}")
    @ValueSource(doubles = {0.0, 1.5, -2.5})
    void reluCompiledAcrossThresholds(double threshold) {
        assumeOneDnnGraph();

        List<INDArray> xs = new ArrayList<>();
        List<INDArray> expected = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            xs.add(floatOperand(iteration, 0));
        }

        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildReluThresholdGraph(reference, threshold);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray out = reference.output(inputs(xs.get(iteration), null), "out").get("out");
                expected.add(out.dup());
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildReluThresholdGraph(sd, threshold);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs(xs.get(iteration), null), "out").get("out");
                assertMatmulBitExact("threshold=" + threshold + " iteration=" + iteration,
                        expected.get(iteration), actual);
            }

            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), "threshold=" + threshold + ": strict oneDNN plan was not compiled");
            assertCompiledOnOneDnnWithoutSupply("relu threshold=" + threshold, handle);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildReluThresholdGraph(SameDiff sd, double threshold) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, ROWS, COLS);
        sd.nn().relu(x, threshold).rename("out");
        sd.setOutputs("out");
    }

    // ── Harness ──────────────────────────────────────────────────────────────────────────────────────────────────

    private static void assumeOneDnnGraph() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "oneDNN Graph lane targets the native CPU backend");
        assumeTrue(Nd4j.getBackend().buildInfo().contains("HAVE_ONEDNN"),
                "oneDNN Graph lane requires a build with the oneDNN Graph API");
    }

    private static DataType dtypeFor(Kind kind) {
        switch (kind) {
            case BOOL_BINARY:
            case BOOL_UNARY:
                return DataType.BOOL;
            case INT_BINARY:
            case INT_SHIFT:
                return DataType.INT32;
            default:
                return DataType.FLOAT;
        }
    }

    private static void buildGraph(SameDiff sd, LaneOp op, DataType dtype) {
        SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
        if (op.isBinary()) {
            DataType yDtype = op.kind == Kind.INT_SHIFT ? DataType.INT32 : dtype;
            SDVariable y = sd.placeHolder("y", yDtype, ROWS, COLS);
            op.binary.build(sd, x, y).rename("out");
        } else {
            op.unary.build(sd, x).rename("out");
        }
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> inputs(INDArray x, INDArray y) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        if (y != null) placeholders.put("y", y);
        return placeholders;
    }

    /**
     * Fills {@code xs} / {@code ys} with the sweep for {@code op}: the operand domain of its {@link Kind} when
     * {@code storage} is null, the FLOAT sweep narrowed to {@code storage} otherwise.
     */
    private static void sweep(LaneOp op, DataType storage, List<INDArray> xs, List<INDArray> ys) {
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            xs.add(storage == null ? operand(op.kind, iteration, 0) : floatOperand(iteration, 0, storage));
            if (!op.isBinary()) {
                ys.add(null);
            } else {
                ys.add(storage == null ? operand(op.kind, iteration, 1) : floatOperand(iteration, 1, storage));
            }
        }
    }

    /** Runs the same graph eagerly (no DSP plan, helpers off) to produce the native CPU reference. */
    private static void nativeReference(LaneOp op, DataType dtype, List<INDArray> xs, List<INDArray> ys,
                                        List<INDArray> expected) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            Nd4j.getEnvironment().allowHelpers(false);
            buildGraph(reference, op, dtype);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray out = reference.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                expected.add(out.dup());
            }
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** A LISTED op under strict ONEDNN: bit-exact with native for every sweep iteration, compiled on the vendor op. */
    private static void assertListedOpRunsOnTheVendorOp(LaneOp op) {
        DataType dtype = dtypeFor(op.kind);
        List<INDArray> xs = new ArrayList<>();
        List<INDArray> ys = new ArrayList<>();
        List<INDArray> expected = new ArrayList<>();
        sweep(op, null, xs, ys);
        nativeReference(op, dtype, xs, ys, expected);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildGraph(sd, op, dtype);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                assertBitExact(op, iteration, xs.get(iteration), ys.get(iteration), expected.get(iteration), actual);
            }

            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), op + ": strict oneDNN plan was not compiled");
            assertCompiledOnOneDnnWithoutSupply(op.toString(), handle);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * An op off the list under strict ONEDNN: the plan throws a complete-lowering error. {@code storage} null runs the
     * op over its own {@link Kind}'s operand domain, otherwise over the narrowed float sweep.
     */
    private static void assertFailsClosedUnderStrictOneDnn(LaneOp op, DataType storage) {
        DataType dtype = storage == null ? dtypeFor(op.kind) : storage;
        String context = storage == null ? op.toString() : op + " storage=" + storage;
        List<INDArray> xs = new ArrayList<>();
        List<INDArray> ys = new ArrayList<>();
        sweep(op, storage, xs, ys);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildGraph(sd, op, dtype);
            RuntimeException failure = assertThrows(RuntimeException.class, () -> {
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    sd.output(inputs(xs.get(iteration), ys.get(iteration)), "out");
                }
            }, context + ": strict ONEDNN must fail closed for an op the lane does not list, never run it natively");
            assertIsALoweringFailure(context, failure);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * An op off the list under AUTO: bit-exact with the eager native reference every iteration, and no segment of the
     * plan owned by oneDNN.
     */
    private static void assertRunsOutsideOneDnnUnderAuto(LaneOp op, DataType storage) {
        DataType dtype = storage == null ? dtypeFor(op.kind) : storage;
        String context = storage == null ? op.toString() : op + " storage=" + storage;
        List<INDArray> xs = new ArrayList<>();
        List<INDArray> ys = new ArrayList<>();
        List<INDArray> expected = new ArrayList<>();
        sweep(op, storage, xs, ys);
        nativeReference(op, dtype, xs, ys, expected);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            buildGraph(sd, op, dtype);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                assertBitExact(op, iteration, xs.get(iteration), ys.get(iteration), expected.get(iteration), actual);
            }
            assertNoOneDnnOwnedSegment(context, sd.dsp());
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** The messages of {@code failure} and every cause, lowercased, for the fail-closed message guard. */
    private static String failureMessage(Throwable failure) {
        StringBuilder message = new StringBuilder();
        for (Throwable current = failure; current != null; current = current.getCause()) {
            if (current.getMessage() != null) message.append(current.getMessage()).append(' ');
        }
        return message.toString().toLowerCase();
    }

    private static void assertIsALoweringFailure(String context, Throwable failure) {
        String message = failureMessage(failure);
        assertTrue(message.contains("lower") || message.contains("compile") || message.contains("admit"),
                context + ": the failure must identify the missing lowering, not an unrelated error: " + message);
    }

    /**
     * The audit of a slot the lane lists: some segment is attributed to oneDNN, every op in the audits compiled, and no
     * op is native-handled or a {@code NativeSlotRegion} -- a delegation lane supplies neither (ADR-0184).
     */
    private static void assertCompiledOnOneDnnWithoutSupply(String context, DspHandle handle) {
        StringBuilder combinedAudit = new StringBuilder();
        boolean anySegmentIsOneDnn = false;
        for (int i = 0; i < handle.numSegments(); i++) {
            String backend = handle.segmentCompiledBackend(i);
            if (backend != null && backend.contains("OneDNN")) anySegmentIsOneDnn = true;
            String audit = handle.segmentCompilationAudit(i);
            if (audit != null) combinedAudit.append(audit).append('\n');
        }
        String audit = combinedAudit.toString();
        assertTrue(anySegmentIsOneDnn,
                context + ": no segment was attributed to OneDNN -- the lane never owned this slot at all");
        assertFalse(audit.contains("\"wasCompiled\":false"),
                context + ": a listed slot was not compiled into the oneDNN graph. Audit: " + audit);
        assertFalse(audit.contains("\"isNativeHandled\":true"),
                context + ": a delegation lane runs no op natively, yet an audit entry is native-handled. Audit: "
                        + audit);
        assertFalse(audit.contains("NativeSlotRegion"),
                context + ": a delegation lane supplies no native region. Audit: " + audit);
    }

    /** No segment of {@code handle} is owned by the oneDNN Graph backend: the lane did not list the op. */
    private static void assertNoOneDnnOwnedSegment(String context, DspHandle handle) {
        for (int i = 0; i < handle.numSegments(); i++) {
            String backend = handle.segmentCompiledBackend(i);
            assertFalse(backend != null && backend.contains("OneDNN"),
                    context + ": the oneDNN Graph lane does not list this op, so it must not own segment " + i
                            + ": " + backend);
        }
    }

    // ── Inputs ───────────────────────────────────────────────────────────────────────────────────────────────────

    private static INDArray operand(Kind kind, int iteration, int operand) {
        switch (kind) {
            case BOOL_BINARY:
            case BOOL_UNARY:
                return boolOperand(iteration, operand);
            case INT_BINARY:
                return intOperand(iteration, operand, false);
            case INT_SHIFT:
                return intOperand(iteration, operand, operand == 1);
            default:
                return floatOperand(iteration, operand);
        }
    }

    /**
     * Edge values first (rotated per operand so binary ops pair different edges), then three
     * interleaved sweeps that move every iteration: a linear sweep whose range grows with the
     * iteration, a log-spaced sweep over 1e-6..1e6 of both signs, and a quarter grid that hits
     * the rounding ties of round/floor/ceil and the integer exponents of pow. Identical to
     * {@link CpuMlirKernelExprLaneParityTest#operand} -- the same structured, non-exhaustive
     * float32 sweep strategy applies to any CPU elementwise lane.
     */
    private static INDArray floatOperand(int iteration, int operand) {
        final int n = ROWS * COLS;
        final double[] linearRange = {1.0, 6.0, 30.0, 120.0};
        float[] values = new float[n];
        for (int i = 0; i < n; i++) {
            int step = (i * (37 + 16 * operand) + iteration * (13 + 16 * operand)) % 1009;
            double t = step / 1009.0;
            double v;
            switch (i % 3) {
                case 0:
                    v = (t * 2.0 - 1.0) * linearRange[(iteration + operand) % linearRange.length];
                    break;
                case 1:
                    v = ((i / 3 + iteration + operand) % 2 == 0 ? 1.0 : -1.0) * Math.pow(10.0, t * 12.0 - 6.0);
                    break;
                default:
                    v = ((i * 7 + iteration * 3 + operand * 5) % 41 - 20) * 0.25;
                    break;
            }
            values[i] = (float) v;
        }
        for (int e = 0; e < EDGES.length; e++) {
            values[e] = EDGES[(e + operand * 3) % EDGES.length];
        }
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(DataType.FLOAT);
    }

    /**
     * Same structured sweep as {@link #floatOperand(int, int)}, narrowed to {@code storage}
     * (BFLOAT16 or HALF -- see {@link #narrowStorageCases()}). The narrowing cast happens once, here, so both the
     * native eager reference and the plan under test start from the identical already-rounded operand -- any EDGES
     * value outside HALF's finite range (e.g. 1e6, 3e38, 710.0) becomes the same Infinity for both paths rather than
     * a divergence, so this does not need its own edge table.
     */
    private static INDArray floatOperand(int iteration, int operand, DataType storage) {
        return floatOperand(iteration, operand).castTo(storage);
    }

    /**
     * Exhaustive truth-table coverage: element {@code i}'s combo {@code (i + iteration) % 4}
     * cycles (T,T) (T,F) (F,T) (F,F) for the two operands, so every AND/OR/NOT input pairing
     * appears in every iteration regardless of shape, shifted by {@code iteration} so repeated
     * runs do not sample the same positions.
     */
    private static INDArray boolOperand(int iteration, int operand) {
        final int n = ROWS * COLS;
        boolean[] values = new boolean[n];
        for (int i = 0; i < n; i++) {
            int combo = (i + iteration + operand * 2) % 4;
            values[i] = operand == 0 ? combo < 2 : (combo % 2 == 0);
        }
        double[] asDouble = new double[n];
        for (int i = 0; i < n; i++) asDouble[i] = values[i] ? 1.0 : 0.0;
        return Nd4j.create(asDouble, new long[]{ROWS, COLS}).castTo(DataType.BOOL);
    }

    /**
     * Edge bit patterns first (all-ones, all-zeros, alternating nibbles, {@code MIN_VALUE} /
     * {@code MAX_VALUE}), then a walking single-bit sweep across all 32 positions, shifted by
     * iteration and operand so the two operands of a binary op never walk the same bit in the
     * same element. Shift amounts ({@code isShiftAmount}) are folded into {@code [0, 31]} --
     * shifting a 32-bit value by >= 32 is undefined in both the native reference and the
     * compiled path, so sampling outside that range would not be a meaningful comparison.
     */
    private static INDArray intOperand(int iteration, int operand, boolean isShiftAmount) {
        final int n = ROWS * COLS;
        int[] values = new int[n];
        for (int i = 0; i < n; i++) {
            if (isShiftAmount) {
                values[i] = (i + iteration * 5 + operand) % 32;
            } else {
                int bit = (i + iteration * 3 + operand * 17) % 32;
                int walking = 1 << bit;
                values[i] = ((i + operand) % 2 == 0) ? walking : ~walking;
            }
        }
        if (!isShiftAmount) {
            for (int e = 0; e < INT_EDGES.length; e++) {
                values[e] = INT_EDGES[(e + operand * 3) % INT_EDGES.length];
            }
        }
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(DataType.INT32);
    }

    // ── Comparison ───────────────────────────────────────────────────────────────────────────────────────────────

    private static void assertBitExact(LaneOp op, int iteration, INDArray x, INDArray y, INDArray expected,
                                        INDArray actual) {
        String context = op + " iteration=" + iteration;
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");

        if (expected.dataType() == DataType.FLOAT || expected.dataType() == DataType.BFLOAT16
                || expected.dataType() == DataType.HALF) {
            // .data().asFloat() widens whatever storage dtype holds the buffer to float32; that
            // widening is lossless for FLOAT/BFLOAT16/HALF (all three convert into float32's
            // value set exactly), so comparing the widened bit patterns is equivalent to
            // comparing the original narrower bit patterns exactly -- no separate bf16/f16
            // comparison path is needed.
            assertFloatBitExact(op, context, x, y, expected, actual);
        } else {
            // BOOL / INT32: no NaN or rounding-tie ambiguity, so a plain value comparison is
            // exact by construction -- cast both to INT32 so BOOL's underlying 0/1 storage and
            // INT32 compare the same way.
            int[] e = expected.castTo(DataType.INT32).data().asInt();
            int[] a = actual.castTo(DataType.INT32).data().asInt();
            assertArrayEquals(e, a, context + ": compiled output is not exact with native");
        }
    }

    private static void assertFloatBitExact(LaneOp op, String context, INDArray x, INDArray y, INDArray expected,
                                             INDArray actual) {
        double[] xv = x.castTo(DataType.DOUBLE).data().asDouble();
        double[] yv = y == null ? null : y.castTo(DataType.DOUBLE).data().asDouble();
        float[] e = expected.data().asFloat();
        float[] a = actual.data().asFloat();
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        for (int i = 0; i < e.length; i++) {
            if (Float.floatToIntBits(e[i]) != Float.floatToIntBits(a[i])) {
                if (mismatches++ < REPORTED_MISMATCHES) {
                    report.append("\n  [").append(i).append("] x=").append((float) xv[i])
                            .append(yv == null ? "" : " y=" + (float) yv[i])
                            .append(" native=").append(e[i]).append(" (0x")
                            .append(Integer.toHexString(Float.floatToRawIntBits(e[i])))
                            .append(") compiled=").append(a[i]).append(" (0x")
                            .append(Integer.toHexString(Float.floatToRawIntBits(a[i]))).append(')');
                }
            }
        }
        if (mismatches > 0) {
            fail(context + ": compiled output is not bit-exact with native in " + mismatches + "/"
                    + expected.length() + " elements:" + report);
        }
    }

    // ── CONTRACT: SERIAL_FMA matmul ──────────────────────────────────────────────────────────────────────────────

    /**
     * matmul(iArgs[3]=SERIAL_FMA) + add + relu. A SERIAL_FMA matmul is not on the oneDNN Graph lane's list: oneDNN's
     * MatMul accumulates in its own order and the lane declares no SERIAL_FMA contraction, so the central CONTRACT
     * admission declines the slot ({@code hasNonLegacyMatmulArithmetic}), and the lane supplies no native region to
     * run it as. Strict {@link GraphExecutionMode#ONEDNN} therefore fails closed for the whole segment; under AUTO the
     * plan runs bit-exact with a SLOT_BY_SLOT, helpers-disabled baseline and no oneDNN-owned segment lists the
     * matmul. FLOAT / HALF / BFLOAT16 all take the same decline.
     */
    @ParameterizedTest(name = "storage={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF", "BFLOAT16"})
    void matmulSerialFmaIsDeclinedByTheLane(DataType storage) {
        assumeOneDnnGraph();

        final int m = 4, k = 6, n = 4;
        Nd4j.getRandom().setSeed(4201);
        INDArray x = Nd4j.rand(DataType.FLOAT, m, k).subi(0.5).castTo(storage);
        INDArray y = Nd4j.rand(DataType.FLOAT, k, n).subi(0.5).castTo(storage);
        INDArray bias = Nd4j.rand(DataType.FLOAT, m, n).subi(0.5).castTo(storage);

        INDArray expected;
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        final boolean previousHelpersRef = Nd4j.getEnvironment().helpersAllowed();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            reference.setDspAutoCompileEnabled(true);
            reference.setDspNativeAutoCompileEnabled(true);
            reference.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            buildMatmulSerialFmaAddReluGraph(reference, storage, m, k, n);
            expected = reference.output(matmulInputs(x, y, bias), "out").get("out").dup();
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpersRef);
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            try (SameDiff strict = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                strict.setDspAutoCompileEnabled(true);
                strict.setDspNativeAutoCompileEnabled(true);
                strict.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
                buildMatmulSerialFmaAddReluGraph(strict, storage, m, k, n);
                RuntimeException failure = assertThrows(RuntimeException.class, () -> {
                    for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                        strict.output(matmulInputs(x, y, bias), "out");
                    }
                }, "storage=" + storage + ": strict ONEDNN must fail closed for a SERIAL_FMA matmul, never run it "
                        + "natively");
                assertIsALoweringFailure("storage=" + storage + " SERIAL_FMA matmul", failure);
            }
            try (SameDiff sd = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                buildMatmulSerialFmaAddReluGraph(sd, storage, m, k, n);

                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    INDArray actual = sd.output(matmulInputs(x, y, bias), "out").get("out");
                    assertMatmulBitExact("storage=" + storage + " iteration=" + iteration
                            + ": SERIAL_FMA matmul+add+relu", expected, actual);
                }

                DspHandle handle = sd.dsp();
                for (int i = 0; i < handle.numSegments(); i++) {
                    String backend = handle.segmentCompiledBackend(i);
                    String audit = handle.segmentCompilationAudit(i);
                    if (backend == null || !backend.contains("OneDNN") || audit == null) continue;
                    assertFalse(audit.contains("\"opName\":\"matmul\""),
                            "storage=" + storage + ": a oneDNN-owned segment lists the SERIAL_FMA matmul the lane "
                                    + "does not carry. Audit: " + audit);
                    assertFalse(audit.contains("\"isNativeHandled\":true") || audit.contains("NativeSlotRegion"),
                            "storage=" + storage + ": a delegation lane supplies no native region (segment " + i
                                    + "). Audit: " + audit);
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildMatmulSerialFmaAddReluGraph(SameDiff sd, DataType storage, int m, int k, int n) {
        SDVariable x = sd.placeHolder("x", storage, m, k);
        SDVariable y = sd.placeHolder("y", storage, k, n);
        SDVariable bias = sd.placeHolder("bias", storage, m, n);
        SDVariable mm = new Mmul(sd, x, y, MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA).outputVariable();
        SDVariable added = mm.add(bias);
        sd.nn().relu(added, 0.0).rename("out");
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> matmulInputs(INDArray x, INDArray y, INDArray bias) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        placeholders.put("y", y);
        placeholders.put("bias", bias);
        return placeholders;
    }

    // ── CONTRACT: matmul alpha epilogue ──────────────────────────────────────────────────────────────────────────

    /**
     * matmul alpha (beta left at 0). {@code matmulArgsPrecheck}
     * ({@code OneDnnGraphEmitterCatalog.cpp}) admits alpha, and
     * {@code OneDnnGraphBackend::buildGraph} composes one extra Multiply
     * op -- a scalar oneDNN Graph constant tensor under {@code numpy} auto-broadcast -- chained
     * onto MatMul's own raw product, mirroring the KernelExpr lane's own constant-tensor
     * convention ({@code requestConstant} in {@code OneDnnGraphKernelExprLane.cpp}). The MatMul + Multiply pair is
     * what the lane's MATMUL_POST_OPS lowering rule recognizes (OneDnnGraphPartitionCountGateTest pins that the rule
     * fires).
     *
     * <p>matmul is ADR-0141's CONTRACT token ("matmul contract, epilogue MAP"): oneDNN's MatMul keeps
     * its own accumulation order against {@code MmulHelper::matmul}'s BLAS-backed one, so the one
     * special case applies -- unlike every ExprOp case above, the result is held to
     * {@link MatmulContractionBound}'s bound over this call's own operands and alpha ({@link
     * KernelCatalogComparison#assertContractionBound}) instead of bit-exactness. beta stays declined ({@code matmulArgsPrecheck}'s unresolved
     * output-buffer-aliasing question: beta*C requires reading the destination array's
     * pre-existing contents, i.e. binding the same physical buffer as both a partition INPUT and
     * its OUTPUT, which is unverified for a compiled multi-op oneDNN Graph partition) and is
     * intentionally not exercised here.
     */
    @Test
    void matmulAlphaEpilogueComposesWithinTheContractionBound() {
        assumeOneDnnGraph();

        final int m = 4, k = 6, n = 4;
        final double alpha = 0.3125; // exact in binary (5/16): isolates GEMM rounding from any
                                      // rounding in alpha's own float representation
        Nd4j.getRandom().setSeed(4202);
        INDArray x = Nd4j.rand(DataType.FLOAT, m, k).subi(0.5);
        INDArray y = Nd4j.rand(DataType.FLOAT, k, n).subi(0.5);

        INDArray expected;
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildMatmulAlphaGraph(reference, m, k, n, alpha);
            expected = reference.output(matmulAlphaInputs(x, y), "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildMatmulAlphaGraph(sd, m, k, n, alpha);

            INDArray actual = sd.output(matmulAlphaInputs(x, y), "out").get("out");

            // The composed oneDNN form (MatMul -> Multiply(alpha)) fuses into one partition and keeps oneDNN's
            // own accumulation order, so the lane's DECLARED contraction ULP holds it (ADR-0184 decision 5).
            KernelCatalogComparison.assertContractionBound(LaneUnderTest.ONEDNN_GRAPH, DataType.FLOAT,
                    "oneDNN alpha epilogue vs native", x, y, alpha, expected, actual);

            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), "strict oneDNN plan was not compiled");
            boolean anySegmentIsOneDnn = false;
            StringBuilder combinedAudit = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                if (backend != null && backend.contains("OneDNN")) anySegmentIsOneDnn = true;
                String audit = handle.segmentCompilationAudit(i);
                if (audit != null) combinedAudit.append(audit).append('\n');
            }
            assertTrue(anySegmentIsOneDnn, "no segment was attributed to OneDNN for the alpha-epilogue matmul");
            assertFalse(combinedAudit.toString().contains("\"wasCompiled\":false"),
                    "alpha-epilogue matmul was not compiled into the oneDNN graph. Audit: " + combinedAudit);
            assertFalse(combinedAudit.toString().contains("\"isNativeHandled\":true"),
                    "alpha-epilogue matmul ran natively although a delegation lane runs no op natively. Audit: "
                            + combinedAudit);
            assertFalse(combinedAudit.toString().contains("NativeSlotRegion"),
                    "alpha-epilogue matmul executed as a NativeSlotRegion instead of the composed "
                            + "oneDNN partition -- matmulArgsPrecheck's alpha admission did not take "
                            + "effect. Audit: " + combinedAudit);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildMatmulAlphaGraph(SameDiff sd, int m, int k, int n, double alpha) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, m, k);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, k, n);
        new Mmul(sd, x, y, alpha, 0.0, false, false).outputVariable().rename("out");
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> matmulAlphaInputs(INDArray x, INDArray y) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        placeholders.put("y", y);
        return placeholders;
    }

    /** Self-contained raw-bit comparison for the matmul tests (not keyed to a {@code LaneOp}). */
    private static void assertMatmulBitExact(String context, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        float[] e = expected.dup().data().asFloat();
        float[] a = actual.dup().data().asFloat();
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        for (int i = 0; i < e.length; i++) {
            if (Float.floatToIntBits(e[i]) != Float.floatToIntBits(a[i])) {
                if (mismatches++ < REPORTED_MISMATCHES) {
                    report.append("\n  [").append(i).append("] native=").append(e[i]).append(" (0x")
                            .append(Integer.toHexString(Float.floatToRawIntBits(e[i])))
                            .append(") compiled=").append(a[i]).append(" (0x")
                            .append(Integer.toHexString(Float.floatToRawIntBits(a[i]))).append(')');
                }
            }
        }
        if (mismatches > 0) {
            fail(context + ": compiled output is not bit-exact with native in " + mismatches + "/"
                    + e.length + " elements:" + report);
        }
    }

    /**
     * BF16/F16 matmul on the lane (ADR-0201 D5, positive parity). The row computes in FLOAT32 at BFLOAT16 / HALF
     * storage (NATIVE_FLOAT): the lane widens both operands exactly (oneDnnExactWiden), contracts them on
     * {@code dg::op::kind::MatMul} with FLOAT32 accumulation (the CONTRACT/1 row, or the ISA-gated bf16/f16 row where
     * {@code kernelspec::oneDnnIsaHalfTypes} admits it), and narrows the result into the storage through the exact
     * conversion forms (oneDnnExactNarrow: native's own narrowing, the sign of zero, subnormals and the canonical NaNs
     * included). The standalone TypeCast that lost the sign of zero and flushed bf16 denormals is no longer the
     * narrow, so the earlier decline has no ground.
     *
     * <p>Strict {@code GraphExecutionMode.ONEDNN} compiles the matmul in a oneDNN-owned segment with no supply, and
     * the result, strict and AUTO, is held to the contraction ULP the lane declares at the storage dtype
     * ({@link KernelCatalogComparison#assertContractionBound}, ADR-0184 decision 5): oneDNN's MatMul keeps its own
     * accumulation order against native's.
     */
    @ParameterizedTest(name = "storage={0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16"})
    void matmulBf16HalfRunsOnTheLaneWithinTheContractionBound(DataType storage) {
        assumeOneDnnGraph();

        final int m = 4, k = 6, n = 4;
        Nd4j.getRandom().setSeed(4202);
        INDArray x = Nd4j.rand(DataType.FLOAT, m, k).subi(0.5).castTo(storage);
        INDArray y = Nd4j.rand(DataType.FLOAT, k, n).subi(0.5).castTo(storage);

        INDArray expected;
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildMatmulBf16HalfGraph(reference, storage, m, k, n);
            expected = reference.output(matmulBf16HalfInputs(x, y), "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            try (SameDiff strict = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                strict.setDspAutoCompileEnabled(true);
                strict.setDspNativeAutoCompileEnabled(true);
                strict.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
                buildMatmulBf16HalfGraph(strict, storage, m, k, n);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    INDArray actual = strict.output(matmulBf16HalfInputs(x, y), "out").get("out");
                    KernelCatalogComparison.assertContractionBound(LaneUnderTest.ONEDNN_GRAPH, storage,
                            storage + " matmul strict ONEDNN vs native reference, iteration=" + iteration, x, y, 1.0,
                            expected, actual);
                }
                assertCompiledOnOneDnnWithoutSupply(storage + " matmul", strict.dsp());
            }
            try (SameDiff sd = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                buildMatmulBf16HalfGraph(sd, storage, m, k, n);

                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    INDArray actual = sd.output(matmulBf16HalfInputs(x, y), "out").get("out");
                    KernelCatalogComparison.assertContractionBound(LaneUnderTest.ONEDNN_GRAPH, storage,
                            storage + " matmul AUTO vs native reference, iteration=" + iteration, x, y, 1.0,
                            expected, actual);
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildMatmulBf16HalfGraph(SameDiff sd, DataType storage, int m, int k, int n) {
        SDVariable x = sd.placeHolder("x", storage, m, k);
        SDVariable y = sd.placeHolder("y", storage, k, n);
        new Mmul(sd, x, y, 1.0, 0.0, false, false).outputVariable().rename("out");
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> matmulBf16HalfInputs(INDArray x, INDArray y) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        placeholders.put("y", y);
        return placeholders;
    }

    // ── matmul + relu ────────────────────────────────────────────────────────────────────────────────────────────

    /**
     * matmul (plain LEGACY arithmetic, lowered by the MATMUL contract lane) chained directly into relu, with no
     * intervening add. The lane emits relu as {@code Maximum(threshold, x)}, exact when Maximum anchors its
     * partition. Fused onto the MatMul, oneDNN Graph evaluates it as {@code x > threshold ? x : threshold} with x the
     * accumulator, so a NaN row becomes the threshold where native relu ({@code x < t ? t : x}) keeps the NaN.
     * oneDNN's ReLU/Clamp also turn NaN and -0 into +0, and the exact {@code Select(GreaterEqual(x, t), x, t)} never
     * fuses (three partitions). So {@code OneDnnGraphBackend.cpp} opens a new graph island at the relu: the matmul
     * stays one oneDNN partition and relu compiles to a partition of its own, its data operand a partition input
     * rather than a post-op accumulator. Row 0 of x carries a NaN so the product's row 0 is NaN; the result must be
     * bit-exact with the eager native reference, and both the matmul and the relu compiled, neither native-handled.
     */
    @Test
    void matmulReluKeepsNativeNaNRuleInAnIslandOfItsOwn() {
        assumeOneDnnGraph();

        final int m = 4, k = 6, n = 4;
        float[] xVals = new float[m * k];
        for (int i = 0; i < xVals.length; i++) xVals[i] = ((i % 9) - 4) * 0.125f;
        float[] yVals = new float[k * n];
        for (int i = 0; i < yVals.length; i++) yVals[i] = (((i * 3) % 9) - 4) * 0.125f;
        INDArray x = Nd4j.createFromArray(xVals).reshape(m, k);
        INDArray y = Nd4j.createFromArray(yVals).reshape(k, n);
        x.putScalar(0, 0, Float.NaN);

        INDArray expected;
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        final boolean previousHelpersRef = Nd4j.getEnvironment().helpersAllowed();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            Nd4j.getEnvironment().allowHelpers(false);
            buildMatmulReluGraph(reference, m, k, n);
            expected = reference.output(matmulAlphaInputs(x, y), "out").get("out").dup();
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpersRef);
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildMatmulReluGraph(sd, m, k, n);

            INDArray actual = sd.output(matmulAlphaInputs(x, y), "out").get("out");
            assertTrue(Float.isNaN(expected.getFloat(0, 0)), "native relu must keep the NaN product row");
            assertMatmulBitExact("matmul+relu", expected, actual);

            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), "strict oneDNN plan was not compiled");

            boolean matmulCompiled = false;
            boolean reluCompiled = false;
            StringBuilder combinedAudit = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String audit = handle.segmentCompilationAudit(i);
                if (audit == null || audit.isEmpty()) continue;
                combinedAudit.append(audit).append('\n');
                String backend = handle.segmentCompiledBackend(i);
                if (backend == null || !backend.contains("OneDNN")) continue;
                JsonObject parsed = new JsonParser().parse(audit).getAsJsonObject();
                if (!parsed.has("operations")) continue;
                for (JsonElement element : parsed.getAsJsonArray("operations")) {
                    JsonObject op = element.getAsJsonObject();
                    String opName = op.get("opName").getAsString();
                    boolean compiled = op.get("wasCompiled").getAsBoolean();
                    boolean nativeHandled = op.get("isNativeHandled").getAsBoolean();
                    assertTrue(compiled && !nativeHandled,
                            "every op of a oneDNN-owned segment compiles on the vendor ops, " + opName
                                    + " did not. Audit: " + audit);
                    if ("matmul".equals(opName)) matmulCompiled = true;
                    if ("relu".equals(opName)) reluCompiled = true;
                }
            }
            assertTrue(matmulCompiled, "the matmul did not compile into the oneDNN graph. Audit: " + combinedAudit);
            assertTrue(reluCompiled,
                    "relu did not compile into the oneDNN graph (its own partition: the lane opens a new island at "
                            + "the Maximum's data operand). Audit: " + combinedAudit);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildMatmulReluGraph(SameDiff sd, int m, int k, int n) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, m, k);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, k, n);
        SDVariable mm = new Mmul(sd, x, y, MMulTranspose.allFalse()).outputVariable();
        sd.nn().relu(mm, 0.0).rename("out");
        sd.setOutputs("out");
    }
}
