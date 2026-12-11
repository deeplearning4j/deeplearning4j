/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** P-norm's scalar ABI, zero subgradient, clamp derivative and emitted window program. */
class PNormPoolingRegressionTest extends BaseNd4jTestWithBackends {
    private static final int H = 4, W = 5, C = 2;
    private static final List<LaneUnderTest> LANES = Arrays.asList(
            LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.VULKAN,
            LaneUnderTest.NVRTC, LaneUnderTest.PTX);
    private DataType initialType;

    @BeforeEach
    void selectDoubleForGradientChecks() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    void restoreDataType() {
        Nd4j.setDataType(initialType);
    }

    static Stream<Arguments> nativeCases() {
        List<Arguments> cases = new ArrayList<>();
        for (Nd4jBackend backend : BACKENDS)
            for (DataType dtype : Arrays.asList(DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16))
                for (int p : new int[]{1, 2, 3})
                    for (boolean nhwc : new boolean[]{false, true})
                        for (PaddingMode pad : Arrays.asList(PaddingMode.VALID, PaddingMode.SAME))
                            cases.add(Arguments.of(backend, dtype, p, nhwc, pad));
        return cases.stream();
    }

    private static Pooling2DConfig config(int p, boolean nhwc, PaddingMode padding, double eps) {
        return Pooling2DConfig.builder().kH(2).kW(2).sH(1).sW(1).dH(1).dW(1)
                .type(Pooling2D.Pooling2DType.PNORM).extra(p).eps(eps)
                .paddingMode(padding).isNHWC(nhwc).build();
    }

    private static long[] imageShape(boolean nhwc, int h, int w) {
        return nhwc ? new long[]{1, h, w, C} : new long[]{1, C, h, w};
    }

    private static int outH(PaddingMode pad) { return pad == PaddingMode.SAME ? H : H - 1; }
    private static int outW(PaddingMode pad) { return pad == PaddingMode.SAME ? W : W - 1; }

    private static INDArray image(DataType dtype, boolean nhwc, int kind) {
        INDArray nchw = Nd4j.zeros(dtype, 1, C, H, W);
        if (kind != 0) {
            for (int c = 0; c < C; c++)
                for (int y = 0; y < H; y++)
                    for (int x = 0; x < W; x++) {
                        // Top-left windows are zero; others contain signed and zero taps.
                        if (y < 2 && x < 3) continue;
                        double value = ((y * W + x + c) % 5 - 2) * (kind == 2 ? 0.003 : 0.25);
                        nchw.putScalar(new long[]{0, c, y, x}, value);
                    }
        }
        return nhwc ? nchw.permute(0, 2, 3, 1).dup() : nchw;
    }

    private static INDArray upstream(DataType dtype, boolean nhwc, PaddingMode pad) {
        INDArray result = Nd4j.create(dtype, imageShape(nhwc, outH(pad), outW(pad)));
        for (long i = 0; i < result.length(); i++) result.putScalar(i, (i % 7 - 3) * 0.125);
        return result;
    }

    private static long[] at(boolean nhwc, int c, int y, int x) {
        return nhwc ? new long[]{0, y, x, c} : new long[]{0, c, y, x};
    }

    private static double rounded(double value, DataType dtype) {
        return Nd4j.scalar(dtype, value).getDouble(0);
    }

    /** Independent INDArray reference matching native AccT (f32 for HALF/BFLOAT16) accumulation with zero-tap guard. */
    private static INDArray reference(INDArray input, INDArray grad, int p, boolean nhwc, PaddingMode pad, double eps) {
        DataType dtype = input.dataType();
        DataType accType = (dtype == DataType.HALF || dtype == DataType.BFLOAT16) ? DataType.FLOAT : dtype;
        INDArray expectedAcc = Nd4j.zeros(accType, imageShape(nhwc, H, W));
        double accP = rounded(p, accType);
        double exponent = rounded(rounded(1.0 - accP, accType) / accP, accType);
        double factorExponent = rounded(accP - 1.0, accType);
        double floor = rounded(eps, accType);
        // With kernel=2,stride=1,SAME's odd extra padding is on the trailing side.
        for (int c = 0; c < C; c++)
            for (int oy = 0; oy < outH(pad); oy++)
                for (int ox = 0; ox < outW(pad); ox++) {
                    double sum = 0;
                    for (int ky = 0; ky < 2; ky++)
                        for (int kx = 0; kx < 2; kx++)
                            if (oy + ky < H && ox + kx < W) {
                                double v = input.getDouble(at(nhwc, c, oy + ky, ox + kx));
                                sum = rounded(sum + rounded(Math.pow(Math.abs(v), accP), accType), accType);
                            }
                    double guarded = Math.max(sum, floor);
                    double scale = guarded == 0 ? 0 : rounded(Math.pow(guarded, exponent), accType);
                    double weighted = rounded(rounded(grad.getDouble(at(nhwc, c, oy, ox)), accType) * scale, accType);
                    for (int ky = 0; ky < 2; ky++)
                        for (int kx = 0; kx < 2; kx++)
                            if (oy + ky < H && ox + kx < W) {
                                long[] index = at(nhwc, c, oy + ky, ox + kx);
                                double v = input.getDouble(index);
                                if (v == 0.0) continue;
                                double factor = rounded(Math.pow(Math.abs(v), factorExponent), accType);
                                double contribution = rounded(rounded(weighted * factor, accType) * Math.signum(v), accType);
                                expectedAcc.putScalar(index, rounded(expectedAcc.getDouble(index) + contribution, accType));
                            }
                }
        return expectedAcc.castTo(dtype);
    }

    private static INDArray nativeBackward(INDArray x, INDArray g, Pooling2DConfig cfg) throws Exception {
        INDArray z = Nd4j.create(x.dataType(), imageShape(cfg.isNHWC(), H, W));
        Pooling2DDerivative op = new Pooling2DDerivative(x, g, z, cfg);
        assertArrayEquals(new double[]{cfg.getEps()}, op.tArgs(), 0.0);
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.allowHelpers(false);
            context.setInputArrays(x, g);
            context.setOutputArrays(z);
            context.setIArguments(op.iArgs());
            context.setTArguments(op.tArgs());
            Nd4j.exec(op, context);
        }
        return z;
    }

    private static void assertFiniteClose(INDArray expected, INDArray actual, double tolerance, String message) {
        assertEquals(expected.length(), actual.length(), message);
        for (long i = 0; i < actual.length(); i++) {
            double value = actual.getDouble(i);
            assertTrue(Double.isFinite(value), message + ": nonfinite at " + i);
            assertEquals(expected.getDouble(i), value, tolerance * Math.max(1, Math.abs(expected.getDouble(i))),
                    message + ": element " + i);
        }
    }

    /**
     * An emitted lane's output against native's (ADR-0184 decision 5): finite, then native's bits, or the bound the
     * central catalog declares for the row and its {@code pow} leaf on that lane.
     */
    private static void assertLaneMatchesNativeFinite(LaneUnderTest lane, String row, INDArray expected,
                                                      INDArray actual, String message) {
        assertEquals(expected.length(), actual.length(), message);
        for (long i = 0; i < actual.length(); i++) {
            assertTrue(Double.isFinite(actual.getDouble(i)), message + ": nonfinite at " + i);
        }
        KernelCatalogComparison.assertLaneMatchesNative(lane, Arrays.asList(row, "pow"), message, expected, actual);
    }

    private static void assertZeroInputGradients(INDArray input, INDArray gradient) {
        for (long i = 0; i < input.length(); i++)
            if (input.getDouble(i) == 0.0) assertEquals(0.0, gradient.getDouble(i), 0.0, "zero tap at " + i);
    }

    private static double tolerance(DataType dtype) {
        return dtype == DataType.DOUBLE ? 1e-11 : dtype == DataType.FLOAT ? 2e-5
                : dtype == DataType.HALF ? 0.008 : 0.08;
    }

    @ParameterizedTest(name = "{0}/{1}/p={2}/NHWC={3}/{4}")
    @MethodSource("nativeCases")
    void zeroMixedAndFlooredWindows(Nd4jBackend backend, DataType dtype, int p, boolean nhwc, PaddingMode pad) throws Exception {
        for (double eps : new double[]{1e-8, 0.125, 0.0})
            for (int kind = 0; kind < 3; kind++) {
                INDArray x = image(dtype, nhwc, kind);
                INDArray g = upstream(dtype, nhwc, pad);
                Pooling2DConfig cfg = config(p, nhwc, pad, eps);
                INDArray expected = reference(x, g, p, nhwc, pad, eps);
                INDArray actual = nativeBackward(x, g, cfg);
                assertZeroInputGradients(x, actual);
                assertFiniteClose(expected, actual, tolerance(dtype), dtype + "/" + p + "/" + nhwc + "/" + pad + "/" + eps);
                // F-order and offset input views exercise the helper's independent-stride path.
                INDArray parent = Nd4j.zeros(dtype, 2, C, H, W);
                INDArray view = parent.get(NDArrayIndex.interval(1, 2), NDArrayIndex.all(),
                        NDArrayIndex.all(), NDArrayIndex.all());
                if (nhwc) view = view.permute(0, 2, 3, 1);
                view.assign(x);
                assertFiniteClose(expected, nativeBackward(view, g.dup('f'), cfg), tolerance(dtype), "offset/F-order");
            }
    }

    static Stream<Arguments> gradientCases() {
        List<Arguments> cases = new ArrayList<>();
        for (Nd4jBackend backend : BACKENDS)
            for (int p : new int[]{1, 2, 3})
                for (boolean nhwc : new boolean[]{false, true})
                    for (PaddingMode pad : Arrays.asList(PaddingMode.VALID, PaddingMode.SAME))
                        cases.add(Arguments.of(backend, p, nhwc, pad));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/p={1}/NHWC={2}/{3}")
    @MethodSource("gradientCases")
    void firstAndSecondOrderGradientChecks(Nd4jBackend backend, int p, boolean nhwc, PaddingMode pad) {
        for (boolean backward : new boolean[]{false, true})
            for (double eps : backward ? new double[]{1e-8, 10.0} : new double[]{1e-8}) {
                try (SameDiff sd = SameDiff.create()) {
                    INDArray values = Nd4j.create(DataType.DOUBLE, imageShape(nhwc, H, W));
                    for (long i = 0; i < values.length(); i++) values.putScalar(i, (i % 2 == 0 ? 1 : -1) * (0.4 + i * 0.003));
                    SDVariable x = sd.var("x", values);
                    Pooling2DConfig cfg = config(p, nhwc, pad, eps);
                    // Config extra follows the integer IArg ABI, including fractional caller values.
                    if (p == 2) cfg.setExtra(2.9);
                    SDVariable result;
                    if (backward) {
                        SDVariable g = sd.var("g", upstream(DataType.DOUBLE, nhwc, pad));
                        result = Pooling2DDerivative.derivativeBuilder().sameDiff(sd)
                                .inputs(new SDVariable[]{x, g}).config(cfg).build().outputVariable();
                    } else {
                        result = Pooling2D.sameDiffBuilder().sameDiff(sd).inputs(new SDVariable[]{x})
                                .config(cfg).build().outputVariable();
                    }
                    INDArray weights = Nd4j.create(DataType.DOUBLE, imageShape(nhwc,
                            backward ? H : outH(pad), backward ? W : outW(pad)));
                    for (long i = 0; i < weights.length(); i++) weights.putScalar(i, ((i * 7) % 11 - 5) * 0.03125);
                    result.mul(sd.constant("weights", weights)).sum().markAsLoss();
                    assertTrue(GradCheckUtil.checkGradients(sd, null), "p=" + p + "/" + nhwc + "/" + pad + "/bp=" + backward + "/eps=" + eps);
                }
            }
    }

    @ParameterizedTest(name = "{0}/p={1}/NHWC={2}/{3}/zero-Hessian")
    @MethodSource("gradientCases")
    void zeroWindowSecondDerivativesAreFiniteAndMatchTheClamp(Nd4jBackend backend, int p,
                                                              boolean nhwc, PaddingMode pad) {
        try (SameDiff sd = SameDiff.create()) {
            INDArray zero = Nd4j.zeros(DataType.DOUBLE, imageShape(nhwc, H, W));
            INDArray grad = upstream(DataType.DOUBLE, nhwc, pad);
            INDArray weights = Nd4j.create(DataType.DOUBLE, imageShape(nhwc, H, W));
            for (long i = 0; i < weights.length(); i++) weights.putScalar(i, ((i * 7) % 11 - 5) * 0.03125);
            SDVariable x = sd.var("x", zero);
            SDVariable g = sd.var("g", grad);
            SDVariable bp = Pooling2DDerivative.derivativeBuilder().sameDiff(sd)
                    .inputs(new SDVariable[]{x, g}).config(config(p, nhwc, pad, 0.125)).build().outputVariable();
            bp.mul(sd.constant("weights", weights)).sum().markAsLoss();
            Map<String, INDArray> gradients = sd.calculateGradients(Collections.emptyMap(), "x", "g");
            INDArray expectedX = Nd4j.zeros(DataType.DOUBLE, imageShape(nhwc, H, W));
            if (p == 2) {
                for (int c = 0; c < C; c++)
                    for (int y = 0; y < H; y++)
                        for (int xPos = 0; xPos < W; xPos++) {
                            double sum = 0;
                            for (int oy = Math.max(0, y - 1); oy <= Math.min(y, outH(pad) - 1); oy++)
                                for (int ox = Math.max(0, xPos - 1); ox <= Math.min(xPos, outW(pad) - 1); ox++)
                                    sum += grad.getDouble(at(nhwc, c, oy, ox));
                            long[] index = at(nhwc, c, y, xPos);
                            expectedX.putScalar(index, weights.getDouble(index) * sum / Math.sqrt(0.125));
                        }
            }
            assertFiniteClose(expectedX, gradients.get("x"), 1e-11, "zero-window Hessian p=" + p);
            assertFiniteClose(Nd4j.zeros(DataType.DOUBLE, imageShape(nhwc, outH(pad), outW(pad))),
                    gradients.get("g"), 1e-11, "zero-window gradient adjoint p=" + p);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void epsilonSurvivesConfigConstructorsDifferentiationAndFlatBuffers(Nd4jBackend backend) throws Exception {
        assertEquals(1e-8, new Pooling2DConfig().getEps(), 0.0);
        Pooling2DConfig legacy = new Pooling2DConfig(2, 2, 1, 1, 0, 0, 2,
                Pooling2D.Pooling2DType.PNORM, Pooling2D.Divisor.EXCLUDE_PADDING, PaddingMode.SAME, 1, 1, false);
        assertEquals(1e-8, legacy.getEps(), 0.0);
        INDArray input = image(DataType.DOUBLE, false, 2);
        INDArray upstream = upstream(DataType.DOUBLE, false, PaddingMode.SAME);
        Pooling2DDerivative explicit = new Pooling2DDerivative(input, upstream, null, legacy);
        explicit.addTArgument(0.125);
        assertArrayEquals(new double[]{0.125}, explicit.tArgs(), 0.0);
        assertEquals(0.125, explicit.getConfig().getEps(), 0.0);
        Pooling2DDerivative defaulted = new Pooling2DDerivative(input, upstream, null,
                config(2, false, PaddingMode.SAME, 1e-8));
        assertEquals(1e-8, defaulted.getTArgument(0), 0.0);
        assertEquals(1, defaulted.numTArguments());
        assertArrayEquals(new double[]{1e-8}, defaulted.tArgs(), 0.0);
        try (SameDiff sd = SameDiff.create()) {
            Pooling2DConfig cfg = config(3, false, PaddingMode.SAME, 0.125);
            SDVariable x = sd.placeHolder("x", DataType.DOUBLE, -1, C, -1, -1);
            Pooling2D forward = Pooling2D.sameDiffBuilder().sameDiff(sd).inputs(new SDVariable[]{x}).config(cfg).build();
            SDVariable output = forward.outputVariable();
            SDVariable gradient = forward.doDiff(Collections.singletonList(sd.onesLike(output))).get(0);
            try (SameDiff restored = SameDiff.fromFlatBuffers(sd.asFlatBuffers(false))) {
                List<Pooling2D> pools = restored.getOps().values().stream().map(SameDiffOp::getOp)
                        .filter(Pooling2D.class::isInstance).map(Pooling2D.class::cast).collect(Collectors.toList());
                assertEquals(2, pools.size());
                for (Pooling2D pool : pools) {
                    assertEquals(0.125, pool.getConfig().getEps(), 0.0);
                    assertEquals(Pooling2D.Pooling2DType.PNORM, pool.getConfig().getType());
                    assertEquals(3, pool.iArgs()[9]);
                    if (pool instanceof Pooling2DDerivative) assertArrayEquals(new double[]{0.125}, pool.tArgs(), 0.0);
                }
                INDArray values = image(DataType.DOUBLE, false, 2);
                INDArray expected = reference(values, Nd4j.ones(DataType.DOUBLE, imageShape(false, H, W)),
                        3, false, PaddingMode.SAME, 0.125);
                INDArray actual = restored.output(Collections.singletonMap("x", values), gradient.name()).get(gradient.name());
                assertFiniteClose(expected, actual, 1e-11, "FlatBuffers dynamic placeholder gradient");
            }
        }
    }

    static Stream<Arguments> catalogCases() {
        List<Arguments> cases = new ArrayList<>();
        for (Nd4jBackend backend : BACKENDS)
            for (LaneUnderTest lane : LANES)
                for (String row : Arrays.asList("pnormpool2d", "pnormpool2d_bp"))
                    for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16))
                        cases.add(Arguments.of(backend, lane, row, dtype));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/{3}")
    @MethodSource("catalogCases")
    void catalogRowsEmitTheirSharedWindowProgram(Nd4jBackend backend, LaneUnderTest lane, String row, DataType dtype) {
        lane.requireRunnable();
        assertEquals("CENTRAL_TYPED_ADMISSION", lane.coverageVerdict(row, dtype));
        Map<String, Set<DataType>> rows = Collections.singletonMap(row, Collections.singleton(dtype));
        List<Object[]> cases = KernelSpecLaneRowParityTest.primitiveConformanceCases(rows, Collections.singleton(lane))
                .collect(Collectors.toList());
        assertEquals(1, cases.size(), "Required p-norm catalog cell must be present");
        ((Runnable) cases.get(0)[1]).run();
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/{3}")
    @MethodSource("catalogCases")
    void emittedZeroAndMixedWindowsMatchNative(Nd4jBackend backend, LaneUnderTest lane, String row, DataType dtype) throws Exception {
        lane.requireRunnable();
        assertEquals("CENTRAL_TYPED_ADMISSION", lane.coverageVerdict(row, dtype));
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        Runnable restore = lane.applyEnvironment();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            for (int p : new int[]{1, 2, 3})
                for (boolean nhwc : new boolean[]{false, true})
                    for (PaddingMode pad : Arrays.asList(PaddingMode.VALID, PaddingMode.SAME))
                        for (int kind = 0; kind < 3; kind++)
                            try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                                    DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                                            | DspDiagnostics.FUSION | DspDiagnostics.GRAPH_REPLAY)) {
                                DspDiagnostics.clear();
                                DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
                                INDArray x = image(dtype, nhwc, kind);
                                INDArray g = upstream(dtype, nhwc, pad);
                                Pooling2DConfig cfg = config(p, nhwc, pad, 0.125);
                                boolean bp = row.equals("pnormpool2d_bp");
                                INDArray expected = bp ? nativeBackward(x, g, cfg)
                                        : Nd4j.exec(new Pooling2D(x, null, cfg))[0];
                                DspDiagnostics.clear();
                                SDVariable vx = sd.placeHolder("x", dtype, imageShape(nhwc, H, W));
                                Map<String, INDArray> feeds = new LinkedHashMap<>();
                                feeds.put("x", x);
                                DynamicCustomOp op;
                                if (bp) {
                                    SDVariable vg = sd.placeHolder("g", dtype, imageShape(nhwc, outH(pad), outW(pad)));
                                    feeds.put("g", g);
                                    op = Pooling2DDerivative.derivativeBuilder().sameDiff(sd)
                                            .inputs(new SDVariable[]{vx, vg}).config(cfg).build();
                                } else {
                                    op = Pooling2D.sameDiffBuilder().sameDiff(sd).inputs(new SDVariable[]{vx}).config(cfg).build();
                                }
                                String out = op.outputVariable().name();
                                sd.setGraphExecutionMode(lane.mode);
                                sd.setDspAutoCompileEnabled(true);
                                sd.setDspNativeAutoCompileEnabled(true);
                                String context = lane + "/" + row + "/" + dtype + "/" + p + "/" + nhwc + "/" + pad + "/" + kind;
                                INDArray actual = lane.executeInLane(sd, () -> sd.output(feeds, out).get(out), context);
                                assertLaneMatchesNativeFinite(lane, row, expected, actual, context);
                                if (bp) assertZeroInputGradients(x, actual);
                                lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
                            }
        } finally {
            restore.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            DspDiagnostics.setLevel(previousLevel);
        }
    }
}
