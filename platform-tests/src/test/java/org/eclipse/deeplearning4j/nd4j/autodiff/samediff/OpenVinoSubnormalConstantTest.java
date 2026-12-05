/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Map;
import java.util.function.BiFunction;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * INC-f21ba5e2d546: an OpenVINO island must compute with the exact bits of every constant, subnormals and signed zero
 * included, as native does under the lane's {@code denormals_optimization(false)} contract.
 *
 * <p>The OpenVINO CPU plugin's {@code Input::cloneBlobIfRequired} flushes subnormal f32 Constant data unless hardware
 * DAZ is on (intel_cpu nodes/input.cpp:431-437, :551 → cpu_memory.cpp:72-77). DAZ is on only under
 * {@code denormals_optimization(true)}, so under the lane's {@code false} the constants are zeroed by hand and the
 * sign is lost. The cases below separate where the value enters the island:</p>
 * <ul>
 *   <li>LITERAL: a scalar op's scalar ({@code x.add(c)}, {@code x.mul(c)}) becomes an {@code ov::op::v0::Constant}
 *   through the lane's {@code scalarConstant} (OpenVinoKernelExprLane.cpp:712-718). This is the defect path and is
 *   expected RED until the patch_openvino.cmake root fix lands. It is a ledgered DEFECT: never skip, disable or mark
 *   these cases expected-failure.</li>
 *   <li>CONSTANT_ARRAY: {@code sd.constant(...)} reaches an island as a runtime-bound Parameter
 *   (OpenVinoGraphBackend.cpp:3125-3158, set_input_tensor), not as a Constant node. It is a control and expected GREEN.</li>
 *   <li>RUNTIME_SUBNORMAL: a subnormal placeholder with a normal literal. It shows that OV's worker threads do not
 *   flush runtime values (the only MXCSR writer, Plugin::compile_model, clears FTZ/DAZ under DO_Off). Expected GREEN.</li>
 * </ul>
 * <p>Every case compares raw output bits against native with DSP off. Each case also checks that the native
 * reference itself kept the subnormal, so a case cannot pass vacuously.</p>
 */
class OpenVinoSubnormalConstantTest {
    // float32: 3·2^-149 (three ULPs above zero) and -2^-140, both subnormal. bfloat16: 3·2^-133, subnormal in bf16
    // and, after the plugin widens it on a host without bf16 compute, an f32 subnormal too.
    private static final float F32_TINY = 3 * Float.MIN_VALUE;
    private static final float F32_NEG = -Math.scalb(1.0f, -140);
    private static final float BF16_TINY = Math.scalb(3.0f, -133);

    private boolean previousDsp;
    private boolean previousHelpers;

    @BeforeEach
    void setUp() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "OpenVINO is a CPU-artifact lane");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_OPENVINO"), "HAVE_OPENVINO");
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    /** How the graph is built: placeholder x in, one op, "out". */
    private interface Body extends BiFunction<SameDiff, SDVariable, SDVariable> {}

    static Stream<Arguments> cases() {
        float[] zeros = {0f, 0f, 0f, 0f};
        float[] large = {1048576f, -1048576f, 3f, 0.5f};                     // x * c lands normal: no output flush
        float[] subnormalX = {F32_TINY, -F32_TINY, Math.scalb(5.0f, -145), 0f};
        return Stream.of(
                // LITERAL (defect path, expected RED until the patch_openvino.cmake fix)
                Arguments.of("LITERAL f32 x + 3·2^-149", DataType.FLOAT, zeros, (Body) (sd, x) -> x.add(F32_TINY)),
                Arguments.of("LITERAL f32 x + -2^-140", DataType.FLOAT, zeros, (Body) (sd, x) -> x.add(F32_NEG)),
                Arguments.of("LITERAL f32 x * 3·2^-149", DataType.FLOAT, large, (Body) (sd, x) -> x.mul(F32_TINY)),
                Arguments.of("LITERAL f32 x * -2^-140", DataType.FLOAT, large, (Body) (sd, x) -> x.mul(F32_NEG)),
                Arguments.of("LITERAL bf16 x + 3·2^-133", DataType.BFLOAT16, zeros, (Body) (sd, x) -> x.add(BF16_TINY)),
                Arguments.of("LITERAL bf16 x * 3·2^-133", DataType.BFLOAT16, large, (Body) (sd, x) -> x.mul(BF16_TINY)),
                // CONSTANT_ARRAY (Parameter-bound, control, expected GREEN)
                Arguments.of("CONSTANT_ARRAY f32 x + c", DataType.FLOAT, zeros,
                        (Body) (sd, x) -> x.add(sd.constant("c", Nd4j.createFromArray(F32_TINY, F32_NEG, F32_TINY, F32_NEG)))),
                Arguments.of("CONSTANT_ARRAY bf16 x + c", DataType.BFLOAT16, zeros,
                        (Body) (sd, x) -> x.add(sd.constant("c", Nd4j.createFromArray(BF16_TINY, -BF16_TINY, BF16_TINY, 0f)
                                .castTo(DataType.BFLOAT16)))),
                // RUNTIME_SUBNORMAL (workers do not flush runtime values, control, expected GREEN)
                Arguments.of("RUNTIME_SUBNORMAL f32 x * 1.0 + 0.0", DataType.FLOAT, subnormalX,
                        (Body) (sd, x) -> x.mul(1.0).add(0.0)));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void openVinoKeepsSubnormalBits(String name, DataType type, float[] xValues, Body body) {
        byte[] reference = run(type, xValues, body, false);
        assertTrue(hasNonZeroLane(reference),
                name + ": the native reference must itself keep a nonzero result, or the case proves nothing");
        byte[] openVino = run(type, xValues, body, true);
        assertArrayEquals(reference, openVino, name + " (INC-f21ba5e2d546): the OpenVINO island must match native's "
                + "raw bits; a zero where native has a subnormal-derived value is the plugin's constant flush");
    }

    private static boolean hasNonZeroLane(byte[] bits) {
        for (byte b : bits) if (b != 0) return true;
        return false;
    }

    private static byte[] run(DataType type, float[] xValues, Body body, boolean openVino) {
        try (INDArray x = Nd4j.createFromArray(xValues).castTo(type);
             SameDiff sd = SameDiff.create()) {
            SDVariable in = sd.placeHolder("x", type, xValues.length);
            body.apply(sd, in).rename("out");
            sd.setOutputs("out");
            // The reference runs with DSP off, as VendorCentralArtifactEvidenceTest's reference does; no mode is forced.
            InferenceSession.setDynamicShapePlanEnabled(openVino);
            if (!openVino) return sd.output(Map.of("x", x), "out").get("out").dup().data().asBytes();
            INDArray out = runPinnedToOpenVino(sd, Map.of("x", x), false);
            assertEquals(type, out.dataType());
            assertNotEquals(0, out.length());
            return out.dup().data().asBytes();
        }
    }

    /**
     * Runs {@code sd} with DSP on, every segment pinned to OpenVINO, and returns "out". The execution mode is never
     * set: DSP manages its own lifecycle from the AUTO default. When {@code singleSegment} is set, the case requires
     * the whole graph in one OpenVINO island, because the plugin pattern it targets only exists within one island.
     */
    private static INDArray runPinnedToOpenVino(SameDiff sd, Map<String, INDArray> feeds, boolean singleSegment) {
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.output(feeds, "out");
        DspHandle handle = sd.dsp();
        assertTrue(handle.isCompiled(), "plan must compile");
        assertTrue(handle.availableBackends().contains("OpenVINO"), handle.availableBackends().toString());
        if (singleSegment)
            assertEquals(1, handle.numSegments(), "UNREACHED (not the defect): the case needs one island; segments="
                    + handle.numSegments());
        handle.setBackendPriority("OpenVINO");
        for (int s = 0; s < handle.numSegments(); s++) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "OpenVINO");
            handle.invalidateSegmentCache(s);
        }
        INDArray out = sd.output(feeds, "out").get("out");
        for (int s = 0; s < handle.numSegments(); s++)
            assertEquals("OpenVINO", handle.segmentCompiledBackend(s),
                    "UNREACHED (not the defect): the case must actually run on OpenVINO, segment " + s);
        return out;
    }

    /**
     * Sibling of INC-f21ba5e2d546 under the same contract: intel_cpu {@code Convolution::executeDynamicImpl}
     * (nodes/conv.cpp:754) copies a fused-sum output with {@code load(outMem, ftz=true, false)} in every denormals mode,
     * a RUNTIME flush. It is reached only when all of these hold:
     * <ul>
     *   <li>the Convolution is a dynamic node (conv.cpp:352). Here concat's axis makes the batch axis of its sources
     *   dynamic (OpenVinoGraphBackend.cpp:1726-1733), and that propagates to the conv;</li>
     *   <li>the Add over the conv output and a non-constant peer passes FuseConvolutionSumAndConvolutionSumActivation
     *   (graph_optimizer.cpp:1600-1787): no static broadcast, equal rank, and no UNDEFINED-vs-1 spatial pattern. The
     *   peer z is pinned fully dynamic by the per-element sideways pass (OpenVinoGraphBackend.cpp:1602-1606), so this
     *   holds;</li>
     *   <li>at run time the peer's shape differs from the conv output's ({@code redefineOutputMemory},
     *   conv.cpp:707-711). z is bound with batch 1 against a batch-2 conv output.</li>
     * </ul>
     * <p>x is zero, so the conv output is exactly +0 and out = z broadcast: subnormal lanes that native keeps. Expected
     * RED until the patch_openvino.cmake P2 fix. An "UNREACHED" failure means the lane did not build this pattern in one
     * OpenVINO island. It is not the defect, and it means P2 is ledgered "latent, fixed by contract".</p>
     */
    @Test
    void openVinoConvSumBroadcastKeepsSubnormalBits() {
        float[] zValues = new float[2 * 3 * 3];
        for (int i = 0; i < zValues.length; i++) zValues[i] = (i % 2 == 0) ? F32_TINY : F32_NEG;
        Map<String, INDArray> feeds = Map.of(
                "xa", Nd4j.zeros(DataType.FLOAT, 1, 2, 3, 3),
                "xb", Nd4j.zeros(DataType.FLOAT, 1, 2, 3, 3),
                "z", Nd4j.createFromArray(zValues).reshape(1, 2, 3, 3));
        byte[] reference = convSumBroadcast(feeds, false);
        assertTrue(hasNonZeroLane(reference), "the native reference must keep the subnormal sum");
        byte[] openVino = convSumBroadcast(feeds, true);
        assertArrayEquals(reference, openVino, "conv.cpp:754 fused-sum broadcast copy flushed subnormal outputs "
                + "(same DO_Off contract as INC-f21ba5e2d546)");
    }

    private static byte[] convSumBroadcast(Map<String, INDArray> feeds, boolean openVino) {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable xa = sd.placeHolder("xa", DataType.FLOAT, 1, 2, 3, 3);
            SDVariable xb = sd.placeHolder("xb", DataType.FLOAT, 1, 2, 3, 3);
            SDVariable z = sd.placeHolder("z", DataType.FLOAT, 1, 2, 3, 3);
            // 1x1 identity filters, [kH, kW, iC, oC].
            SDVariable w = sd.constant("w", Nd4j.createFromArray(1f, 0f, 0f, 1f).reshape(1, 1, 2, 2));
            SDVariable x = sd.concat("xc", 0, xa, xb);
            Conv2DConfig config = Conv2DConfig.builder().kH(1).kW(1).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
            sd.cnn().conv2d("conv", x, w, config).add(z).rename("out");
            sd.setOutputs("out");
            InferenceSession.setDynamicShapePlanEnabled(openVino);
            INDArray out = openVino ? runPinnedToOpenVino(sd, feeds, true) : sd.output(feeds, "out").get("out");
            assertEquals(DataType.FLOAT, out.dataType());
            assertArrayEquals(new long[]{2, 2, 3, 3}, out.shape());
            return out.dup().data().asBytes();
        }
    }
}
