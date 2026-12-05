/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RemainderOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.TruncateDivOp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Rint;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Numerical ABI gate for PtxLibmModule, not an approximate mathematical oracle.
 *
 * <p>Every entry in KernelExprMath.cpp::buildMathTable is covered, including TRUNC
 * through truncatediv (there is no standalone native trunc op). SQRT and RSQRT are
 * also covered: SQRT is sqrt.rn rather than a PTX wrapper; RSQRT is 1 / storageRound(sqrt),
 * NOT libdevice rsqrt. LGAMMA/TGAMMA/CBRT are not KernelExpr primitives or libm mappings;
 * native sd_lgamma/sd_gamma are framework algorithms, not lgamma/tgamma aliases.
 *
 * <p>The per-op bound below is <b>zero ULP relative to native CUDA</b>, not zero ULP
 * relative to the real mathematical function. platformmath.h calls the SAME float/double
 * C math entry point as exprMathFunction; PTX compiles that entry point with the same
 * IEEE options as NVRTC (--ftz=false, --prec-div=true, --prec-sqrt=true). Triton uses
 * that same table through emitLibdeviceMath. Therefore a relaxed mathematical-libm
 * accuracy allowance would hide a compiler/lane mismatch here. FLOOR/CEIL/RINT/TRUNC
 * and ROUND are exact rounding functions; SQRT is correctly rounded; FMOD/REMAINDER
 * are exact remainders. Other functions need not be correctly rounded mathematically,
 * but must reproduce their native implementation. NaN payload/sign are not a native
 * contract: require NaN classification, and compare all non-NaNs as raw STORAGE bits
 * (including both zero signs and infinities). HALF/BFLOAT16 promote to float and
 * round at the same explicit storage boundaries as the native functor.
 *
 * <p>Native semantics are intentional: exp/expm1 clamp x to [-88,88] (HALF also caps
 * the result at 65504), log substitutes storage-rounded SD_EPSILON=1e-5 at BOTH zeros,
 * log1p does the same at x=-1. The oracle is the native op at its actual dtype, never
 * a DOUBLE oracle cast after evaluation. The padding multiply by 1 preserves zero
 * signs and keeps the op under test on an in-segment intermediate. No execution mode is
 * forced; the supported segment compiler override chooses the lane before settling. Whether
 * the lane compiles the op is the central KernelSpec dispatcher's decision, held to the
 * registry's live coverage verdict for the row at the case's dtype; the zero-ULP storage
 * comparison holds on every path.
 */
@Tag("dsp")
@Execution(ExecutionMode.SAME_THREAD)
class PtxNvrtcLibmParityTest {
    // Zero-ULP native-relative bound is explicit for EVERY mapped primitive.
    enum MathOp {
        FLOOR("transform_same/Floor", 1, 0), CEIL("transform_same/Ceiling", 1, 0),
        ROUND("transform_same/Round", 1, 0), RINT("rint", 1, 0),
        TRUNC("truncatediv", 2, 0), EXP("transform_strict/Exp", 1, 0),
        LOG("transform_strict/Log", 1, 0), TANH("tanh", 1, 0),
        SIN("transform_strict/Sin", 1, 0), COS("transform_strict/Cosine", 1, 0),
        TAN("transform_strict/Tan", 1, 0), ERF("transform_strict/Erf", 1, 0),
        ERFC("transform_strict/Erfc", 1, 0), EXPM1("transform_strict/Expm1", 1, 0),
        LOG1P("transform_strict/Log1p", 1, 0), ASIN("transform_strict/ASin", 1, 0),
        ACOS("transform_strict/ACos", 1, 0), ATAN("transform_strict/ATan", 1, 0),
        SINH("transform_strict/Sinh", 1, 0), COSH("transform_strict/Cosh", 1, 0),
        ASINH("transform_strict/ASinh", 1, 0), ACOSH("transform_strict/ACosh", 1, 0),
        ATANH("transform_strict/ATanh", 1, 0), ATAN2("tf_atan2", 2, 0),
        FMOD("pairwise/FMod", 2, 0), REMAINDER("pairwise/Remainder", 2, 0),
        POW("Pow", 2, 0), SQRT("transform_float/Sqrt", 1, 0),
        RSQRT("transform_float/RSqrt", 1, 0);

        final String spec;
        final int arity;
        final int nativeUlps;
        MathOp(String spec, int arity, int nativeUlps) {
            this.spec = spec;
            this.arity = arity;
            this.nativeUlps = nativeUlps;
        }
        boolean admitsInteger(DataType t) {
            switch (this) {
                // Sqrt/RSqrt are TRANSFORM_FLOAT (integer input, float output) natively.
                // sd.math().log1p is the TRANSFORM_STRICT op: BaseTransformStrictOp
                // rejects an integer x when the graph is built, so this surface has no
                // integer Log1p. The integer -> float contract belongs to the Log1p
                // declarable's D-arg output (VulkanKernelEmitterStrictReplayTest).
                case FLOOR: case CEIL: case ROUND: case FMOD: case REMAINDER:
                case SQRT: case RSQRT:
                    return true;
                case TRUNC:
                    // The shared signature admits exactly types held by native's int.
                    return t == DataType.INT8 || t == DataType.UINT8 || t == DataType.INT16
                            || t == DataType.UINT16 || t == DataType.INT32;
                default: return false;
            }
        }
        SDVariable apply(SameDiff sd, SDVariable x, SDVariable y) {
            switch (this) {
                case FLOOR: return sd.math().floor(x);
                case CEIL: return sd.math().ceil(x);
                case ROUND: return sd.math().round(x);
                case RINT: return new Rint(sd, x, false).outputVariable();
                case TRUNC: return new TruncateDivOp(sd, x, y).outputVariable();
                case EXP: return sd.math().exp(x);
                case LOG: return sd.math().log(x);
                case TANH: return sd.math().tanh(x);
                case SIN: return sd.math().sin(x);
                case COS: return sd.math().cos(x);
                case TAN: return sd.math().tan(x);
                case ERF: return sd.math().erf(x);
                case ERFC: return sd.math().erfc(x);
                case EXPM1: return sd.math().expm1(x);
                case LOG1P: return sd.math().log1p(x);
                case ASIN: return sd.math().asin(x);
                case ACOS: return sd.math().acos(x);
                case ATAN: return sd.math().atan(x);
                case SINH: return sd.math().sinh(x);
                case COSH: return sd.math().cosh(x);
                case ASINH: return sd.math().asinh(x);
                case ACOSH: return sd.math().acosh(x);
                case ATANH: return sd.math().atanh(x);
                case ATAN2: return sd.math().atan2(x, y);
                case FMOD: return new FModOp(sd, x, y).outputVariable();
                case REMAINDER: return new RemainderOp(sd, x, y).outputVariable();
                case POW: return sd.math().pow(x, y);
                case SQRT: return sd.math().sqrt(x);
                case RSQRT: return sd.math().rsqrt(x);
                default: throw new AssertionError(this);
            }
        }
    }

    private static final DataType[] FLOATS = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final DataType[] INTS = {
            DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16,
            DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64};
    private static final double[] EDGES = {
            0.0, -0.0, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN,
            Double.longBitsToDouble(0xfff8000000001234L),
            Double.MIN_VALUE, -Double.MIN_VALUE, Double.MIN_NORMAL, -Double.MIN_NORMAL,
            Float.MIN_VALUE, -Float.MIN_VALUE, Float.MIN_NORMAL, -Float.MIN_NORMAL,
            0x1p-133, -0x1p-133, 0x1p-24, -0x1p-24, 0x1p-14, -0x1p-14,
            1e-5, Math.nextDown(1e-5), Math.nextUp(1e-5), 1e-10, -1e-10,
            -3.0, -2.5, -2.0, -1.5, -1.0, Math.nextDown(-1.0), Math.nextUp(-1.0),
            -0.75, -0.5, Math.nextDown(-0.5), Math.nextUp(-0.5), -0.1,
            0.1, 0.5, Math.nextDown(0.5), Math.nextUp(0.5), 0.75,
            1.0, Math.nextDown(1.0), Math.nextUp(1.0), 1.5, 2.0, 2.5, 3.0,
            Math.nextDown(1.0f), Math.nextUp(1.0f), Math.nextDown(-1.0f), Math.nextUp(-1.0f),
            0x1.ffcp-1, 0x1.004p0, -0x1.ffcp-1, -0x1.004p0,
            0x1.fep-1, 0x1.02p0, -0x1.fep-1, -0x1.02p0,
            Math.nextDown(0.5f), Math.nextUp(0.5f), 0x1.ffcp-2, 0x1.004p-1,
            0x1.fep-2, 0x1.02p-1,
            11.0, 11.09, 12.0, 88.0, Math.nextDown(88.0), Math.nextUp(88.0),
            Math.nextDown(88.0f), Math.nextUp(88.0f), 87.9375, 88.0625, 87.5, 88.5,
            -88.0, Math.nextDown(-88.0), Math.nextUp(-88.0), 89.0, -89.0,
            710.0, -745.0, 65504.0, 65520.0, 65536.0, -65504.0,
            Math.PI, Math.PI / 2, -Math.PI / 2, 1e20, -1e20, 1e100, -1e100,
            Float.MAX_VALUE, -Float.MAX_VALUE, Double.MAX_VALUE, -Double.MAX_VALUE
    };

    private static Stream<Arguments> cases() {
        List<Arguments> result = new ArrayList<>();
        for (String lane : new String[]{"PTX Template", "NVRTC"}) {
            for (MathOp op : MathOp.values()) {
                for (DataType t : FLOATS) result.add(Arguments.of(lane, t, op));
                for (DataType t : INTS) if (op.admitsInteger(t)) result.add(Arguments.of(lane, t, op));
            }
        }
        return result.stream();
    }

    private static Stream<Arguments> requiredEmissionCases() {
        return Stream.of("PTX Template", "NVRTC").flatMap(lane ->
                Stream.of(MathOp.FLOOR, MathOp.LOG1P).map(op -> Arguments.of(lane, op)));
    }

    private static INDArray operand(DataType dtype, int which) {
        if (!dtype.isFPType()) {
            // Construct integers without a DOUBLE detour; high bits beyond 2^53 must survive.
            long[] anchors = {0, 1, -1, 2, -2, 3, -3, 127, -128, 255, 256, 32767, -32768,
                    65535, 65536, Integer.MAX_VALUE, Integer.MIN_VALUE, 0xffffffffL,
                    (1L << 53) - 1, (1L << 53) + 1, Long.MAX_VALUE, Long.MIN_VALUE};
            long[] data = new long[anchors.length * anchors.length];
            for (int i = 0; i < data.length; ++i)
                data[i] = anchors[which == 0 ? i / anchors.length : i % anchors.length];
            return castOwnedInput(Nd4j.createFromArray(data), dtype);
        }
        // The Cartesian product, not a rotated edge list: pow(+-0,negative), NaN^0,
        // 1^NaN, (-1)^+-inf, all atan2 quadrants and zero remainder divisors all occur.
        int square = EDGES.length * EDGES.length;
        double[] data = new double[square + 2048];
        for (int i = 0; i < square; ++i)
            data[i] = EDGES[which == 0 ? i / EDGES.length : i % EDGES.length];
        for (int i = square; i < data.length; ++i) {
            int j = i - square;
            double value = which == 0 ? (j - 1024) / 32.0 : (j % 33 - 16) / 4.0;
            data[i] = value;
        }
        return castOwnedInput(Nd4j.createFromArray(data), dtype);
    }

    private static INDArray castOwnedInput(INDArray raw, DataType dtype) {
        if (raw.dataType() == dtype) return raw;
        try (INDArray owned = raw) {
            return owned.castTo(dtype);
        }
    }

    private static String graph(SameDiff sd, MathOp op, DataType dtype, long[] shape) {
        SDVariable x = sd.placeHolder("x", dtype, shape);
        SDVariable y = op.arity == 2 ? sd.placeHolder("y", dtype, shape) : null;
        op.apply(sd, x.mul(1.0), y).rename("out");
        sd.setOutputs("out");
        return sd.getVariableOutputOp("out").opName();
    }

    private static INDArray nativeOracle(MathOp op, DataType dtype, Map<String, INDArray> feeds) {
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff nativeGraph = SameDiff.create()) {
            // Separate eager oracle only; never disable DSP on the lane under test.
            InferenceSession.setDynamicShapePlanEnabled(false);
            graph(nativeGraph, op, dtype, feeds.get("x").shape());
            return nativeGraph.output(feeds, "out").get("out").dup('c');
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }

    private static void assertStorageExact(INDArray expected, INDArray actual, MathOp op, String context) {
        assertEquals(0, op.nativeUlps, "this gate must not gain an approximate tolerance");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            ByteBuffer eb = e.data().asNio().order(ByteOrder.nativeOrder());
            ByteBuffer ab = a.data().asNio().order(ByteOrder.nativeOrder());
            int width = e.dataType().width();
            for (int i = 0; i < e.length(); ++i) {
                long expectedBits = storageBits(eb, i * width, width);
                long actualBits = storageBits(ab, i * width, width);
                // NaN sign and payload are intentionally unspecified, not its classification.
                if (isNaN(expectedBits, e.dataType())) {
                    assertTrue(isNaN(actualBits, a.dataType()), context + ": lost NaN at " + i);
                } else if (expectedBits != actualBits) {
                    fail(context + ": native-relative bound 0 ULP exceeded at element " + i
                            + "; native=0x" + Long.toHexString(expectedBits)
                            + " lane=0x" + Long.toHexString(actualBits));
                }
            }
        }
    }

    private static long storageBits(ByteBuffer data, int offset, int width) {
        switch (width) {
            case 8: return data.getLong(offset);
            case 4: return Integer.toUnsignedLong(data.getInt(offset));
            case 2: return Short.toUnsignedLong(data.getShort(offset));
            case 1: return Byte.toUnsignedLong(data.get(offset));
            default: throw new AssertionError(width);
        }
    }

    private static boolean isNaN(long bits, DataType type) {
        switch (type) {
            case DOUBLE: return (bits & 0x7fffffffffffffffL) > 0x7ff0000000000000L;
            case FLOAT: return (bits & 0x7fffffffL) > 0x7f800000L;
            case HALF: return (bits & 0x7fffL) > 0x7c00L;
            case BFLOAT16: return (bits & 0x7fffL) > 0x7f80L;
            default: return false;
        }
    }

    private static LaneUnderTest laneUnderTest(String lane) {
        return lane.equals("PTX Template") ? LaneUnderTest.PTX : LaneUnderTest.NVRTC;
    }

    /**
     * Every segment the requested lane owns is a clean compile, and the op under test is held
     * to the central registry's verdict for its row at {@code dtype}: EMIT compiles it into the
     * lane's body exactly once, SUPPLY runs it native inside the lane's plan.
     */
    private static void assertCompiled(DspHandle handle, String lane, String opName, String row, DataType dtype,
                                       String verdict, String context) {
        assertTrue(handle.isCompiled(), context + ": plan not compiled");
        assertTrue(handle.numSegments() > 0, context + ": no segments");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        int opEntries = 0;
        for (int s = 0; s < handle.numSegments(); ++s) {
            assertFalse(handle.isSegmentCaptureFailed(s), context + ": capture failed");
            if (!lane.equals(handle.segmentCompiledBackend(s))) continue;
            String json = handle.segmentCompilationAudit(s);
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            assertEquals(lane, audit.get("compiledByBackend").getAsString(), context + ": " + json);
            assertFalse(audit.get("compilationFailed").getAsBoolean(), context + ": " + json);
            for (JsonElement entry : audit.getAsJsonArray("operations")) {
                JsonObject operation = entry.getAsJsonObject();
                if (opName.equals(operation.get("opName").getAsString())
                        && operation.get("wasCompiled").getAsBoolean()) ++opEntries;
            }
        }
        if ("CENTRAL_TYPED_ADMISSION".equals(verdict)) {
            assertEquals(1, opEntries, context + ": the registry admits the op, so the lane must compile it once");
        }
        LaneUnderTest under = laneUnderTest(lane);
        under.assertCoverageVerdict(handle, opName, verdict, null, new ArrayList<>(), DspDiagnostics.getJsonReport(),
                under.coverageContext(context, row, dtype, verdict));
    }

    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("cases")
    void libmMatchesNativeAtStorageBits(String lane, DataType dtype, MathOp op) {
        verifyNativeStorageBits(lane, dtype, op, false);
    }

    /** These restored paths must emit; a native DECLINE cannot satisfy this gate. */
    @ParameterizedTest(name = "{0}/FLOAT/{1}/required-emission")
    @MethodSource("requiredEmissionCases")
    void requiredKernelSpecPathsEmitAndReplay(String lane, MathOp op) {
        verifyNativeStorageBits(lane, DataType.FLOAT, op, true);
    }

    private void verifyNativeStorageBits(String lane, DataType dtype, MathOp op, boolean requireEmission) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "requires nd4j-cuda-12.9");
        Environment env = Nd4j.getEnvironment();
        boolean previousHelpers = env.helpersAllowed();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        String context = lane + "/" + dtype + "/" + op;
        try (INDArray x = operand(dtype, 0); INDArray y = operand(dtype, 1)) {
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("x", x);
            if (op.arity == 2) feeds.put("y", y);
            try (INDArray expected = nativeOracle(op, dtype, feeds);
                 SameDiff sd = SameDiff.create();
                 DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.COMPILE)) {
                DspDiagnostics.clear();
                String opName = graph(sd, op, dtype, x.shape());
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.output(feeds, "out");
                DspHandle handle = sd.dsp();
                assertTrue(handle.isCompiled(), context + ": DSP unavailable or plan never compiled");
                String verdict = laneUnderTest(lane).coverageVerdict(op.spec, dtype);
                if (requireEmission) {
                    assertEquals("CENTRAL_TYPED_ADMISSION", verdict,
                            context + ": restored KernelSpec path must emit, not run through native supply");
                }
                if ("DECLINE".equals(verdict)) {
                    // The registry does not admit this row to the lane: it runs native on the
                    // plan as its own mode compiled it, still exact on every replay.
                    for (int replay = 0; replay < 4; ++replay) {
                        INDArray actual = sd.output(feeds, "out").get("out");
                        assertStorageExact(expected, actual, op, context + " native replay=" + replay);
                    }
                    LaneUnderTest under = laneUnderTest(lane);
                    under.assertCoverageVerdict(handle, opName, verdict, null, new ArrayList<>(),
                            DspDiagnostics.getJsonReport(), under.coverageContext(context, op.spec, dtype, verdict));
                    return;
                }
                handle.setBackendPriority(lane);
                boolean available = false;
                for (JsonElement candidate : new JsonParser().parse(handle.availableBackends()).getAsJsonArray())
                    available |= lane.equals(candidate.getAsJsonObject().get("name").getAsString());
                assertTrue(available, context + ": exact requested lane unavailable");
                assertTrue(handle.numSegments() > 0, context + ": no segment to override");
                for (int s = 0; s < handle.numSegments(); ++s) {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, lane);
                    handle.invalidateSegmentCache(s);
                }
                INDArray settled = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(feeds, "out").get("out"), context);
                assertCompiled(handle, lane, opName, op.spec, dtype, verdict, context);
                assertStorageExact(expected, settled, op, context + " settle");
                for (int replay = 0; replay < 4; ++replay) {
                    INDArray actual = sd.output(feeds, "out").get("out");
                    assertCompiled(handle, lane, opName, op.spec, dtype, verdict, context);
                    assertStorageExact(expected, actual, op, context + " replay=" + replay);
                }
                if ("CENTRAL_TYPED_ADMISSION".equals(verdict)) {
                    Pattern generated = laneUnderTest(lane).laneGeneratedPattern();
                    Matcher matches = generated.matcher(DspDiagnostics.getJsonReport());
                    boolean fromSpec = false;
                    while (matches.find()) fromSpec |= op.spec.equals(matches.group(2));
                    assertTrue(fromSpec, context + ": missing shared KernelSpec generation for " + op.spec);
                }
            }
        } finally {
            env.allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
