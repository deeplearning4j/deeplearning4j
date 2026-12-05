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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Regression tests for the {@code calcPadding2D}/{@code calcPadding3D}/{@code calcPaddingDeconv2D}
 * "VALID-with-explicit-padding" ({@code paddingMode == 0}) contract fixed alongside this test in
 * {@code libnd4j/include/ops/declarable/helpers/convolutions.h}.
 *
 * <p>Root cause: {@code calcPadding2D}/{@code calcPadding3D}/{@code calcPaddingDeconv2D} zeroed {@code pH}/{@code
 * pW}/{@code pD} whenever {@code paddingMode == 0}, treating mode 0 as pure VALID (no padding). Their shape-sizing
 * siblings {@code calcOutDimConv} (via {@code calcOutSizePool2D}) and {@code calcOutSizePool3D} instead treat mode 0
 * as "VALID WITH EXPLICIT PADDING": they size the output using {@code 2 * padding}. Any caller that passed a
 * non-zero explicit padding with {@code paddingMode == 0} therefore got an output shaped for padded execution, but
 * the convolution actually ran with the padding silently zeroed -- every op built on
 * {@code ConvolutionUtils::calcPadding2D}/{@code calcPadding3D}/{@code calcPaddingDeconv2D} with mode 0 and a
 * non-zero pad was affected, including {@code conv2d}, {@code conv2d_bp}, {@code depthwise_conv2d}, {@code sconv2d}
 * and {@code conv3dnew}/{@code conv3dnew_bp} (via their cuDNN/MIOpen/oneDNN/ArmCompute platform helpers as well as
 * the generic op).
 *
 * <p>Each forward case below checks two independent things:
 * <ol>
 *     <li>helpers-on (platform/{@code mkldnn,cudnn,armcompute}) vs helpers-off (generic op body) parity -- the
 *     AGENTS.md contract that an admitted platform helper must match the generic op;</li>
 *     <li>the generic (helpers-off) explicit-padding result vs an <b>independent</b> reference built by manually
 *     zero-padding the input by {@code p} on each spatial side and then running the exact same op with
 *     {@code paddingMode = VALID} and {@code p = 0}. Because "VALID with explicit padding p" is defined as reading
 *     zero for any access that falls outside the original input by up to {@code p} (see the native semantics
 *     comment in {@code platform/miopen/conv3d.cpp}: {@code out[o] = sum in[o*s - p + k*d]} with out-of-range reads
 *     returning zero), this pad-then-VALID construction is mathematically identical to VALID-with-explicit-padding,
 *     not merely an approximation -- so the two must match exactly, up to floating point tolerance.</li>
 * </ol>
 *
 * <p>Backward cases ({@code conv2d_bp}, {@code conv3dnew_bp}) extend the same two checks to the input/weight/bias
 * gradients: {@code dLdX} from the direct explicit-padding run must equal the <b>cropped core region</b> of
 * {@code dLdX} from the pad-then-VALID reference run (the extra zero-padded border in the reference has no
 * counterpart in the unpadded input, so only the core region is comparable), while {@code dLdW}/{@code dLdB} must
 * match the reference exactly (they depend only on forward activation values, which are identical between the two
 * constructions).
 */
@Isolated("Toggles the process-wide helper switch")
public class ConvExplicitPaddingParityTest {

    private static float[] seqFloats(int n, float start, float step) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) out[i] = start + i * step;
        return out;
    }

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    private static void assertParity(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape mismatch");
        float[] e = expected.toFloatVector();
        float[] a = actual.toFloatVector();
        assertEquals(e.length, a.length, what + ": length mismatch");
        for (int i = 0; i < e.length; i++) {
            float tol = Math.max(1e-4f, Math.abs(e[i]) * 1e-3f);
            assertEquals(e[i], a[i], tol, what + " @ flat index " + i);
        }
    }

    /**
     * CPU-only: dnnl::algorithm::convolution_auto (oneDNN) is the one platform helper admitted here for
     * mC==1 regardless of paddingMode (PLATFORM_CHECK never excludes CAUSAL), and is free to pick a
     * different internal kernel -- hence a different floating-point reduction order -- for the CAUSAL
     * geometry than for the pad-then-VALID reference's VALID geometry. That is expected vendor rounding
     * behavior, checked with assertParity's measured bound. CUDA is left on assertBitExact: the admitted
     * CUDA helper path for this op is already bit-exact against the same reference and is not touched.
     */
    private static void assertBitExactOrHelperParity(INDArray expected, INDArray actual, String what) {
        if (Nd4j.getEnvironment().isCPU()) {
            assertParity(expected, actual, what);
        } else {
            assertBitExact(expected, actual, what);
        }
    }

    /**
     * The one platform helper each backend in scope here actually ships by default: oneDNN on CPU, cuDNN on CUDA
     * -- <b>if and only if</b> the loaded native library was compiled with it. The standard CUDA/DSP build
     * deliberately leaves {@code HELPERS_cudnn} off (extra download dependency outside the production path), so on
     * CUDA this is a real runtime fact to query, never an assumption.
     */
    private static String platformHelperName() {
        return Nd4j.getEnvironment().isCPU() ? "oneDNN" : "cuDNN";
    }

    private static String platformHelperBuildFlag() {
        return Nd4j.getEnvironment().isCPU() ? "HAVE_ONEDNN" : "HAVE_CUDNN";
    }

    /**
     * Whether the loaded native library was actually compiled with this backend's platform helper, read from the
     * existing {@code buildInfo()} capability report (one bare {@code HAVE_*} line per compiled-in capability) via
     * {@link Environment#buildInfoDeclares}. This is a build-time fact of the artifact under test, not a runtime
     * toggle -- {@code Environment.allowHelpers}/{@code helpersAllowed()} only controls whether an *admitted*
     * helper is *tried*; it says nothing about whether one was ever compiled in to try.
     */
    private static boolean platformHelperCompiledIn() {
        return Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), platformHelperBuildFlag());
    }

    /**
     * Runs {@code body} (expected to invoke, under helpers=true, the native op named {@code opName}) with native
     * op-timing enabled, then proves from the exported {@code HelperPct} CSV column whether the platform helper
     * actually executed for that op, matching what the real build can actually do:
     * {@code expectHelperUsed = platformHelperCompiledIn() && contractAdmitted}.
     * <ul>
     *     <li>helper compiled in AND the contract is one {@code PLATFORM_CHECK} admits ({@code contractAdmitted}
     *     {@code == true}): the helper MUST execute -- a miss here means {@code PLATFORM_CHECK} is silently
     *     rejecting an admissible contract, which would make the surrounding parity assertion vacuous;</li>
     *     <li>helper not compiled in (this build): the helper MUST NOT execute regardless of {@code contractAdmitted}
     *     -- there is no helper translation unit in this binary to run, so any execution would itself be a bug
     *     (e.g. a stale/mismatched native artifact);</li>
     *     <li>contract not admitted (e.g. {@code depthwise_conv2d}/{@code sconv2d} with channel multiplier != 1):
     *     the helper MUST NOT execute regardless of whether it is compiled in -- {@code PLATFORM_CHECK} declines
     *     this specific contract on its own terms, independent of build configuration.</li>
     * </ul>
     * In every case the generic-vs-pad-then-VALID reference check that follows this call still runs and must pass.
     */
    /**
     * The engine this backend's platform helper registers on: oneDNN on CPU, ENGINE_CUDA for cuDNN. Admission is
     * proven on this engine only -- an MLIR helper running the same op is not the vendor helper this test checks.
     */
    private static String platformHelperEngine() {
        return Nd4j.getEnvironment().isCPU() ? HelperEngineTiming.ONEDNN : HelperEngineTiming.CUDA;
    }

    private static <T> T assertHelperUsage(String opName, boolean contractAdmitted, Supplier<T> body) {
        boolean helperCompiledIn = platformHelperCompiledIn();
        boolean expectHelperUsed = helperCompiledIn && contractAdmitted;
        List<T> result = new ArrayList<>(1);
        // observe() fails when the op was never timed: admission is then unprovable either way.
        HelperEngineTiming.Row row = HelperEngineTiming.observe(opName, () -> result.add(body.get()));
        boolean helperUsed = row.ranOn(platformHelperEngine());
        if (expectHelperUsed) {
            assertTrue(helperUsed, platformHelperName() + " for '" + opName
                    + "' was never observed executing on its own engine (" + row + "), even though it is "
                    + "compiled into this build (" + platformHelperBuildFlag() + ") and the contract is one "
                    + "PLATFORM_CHECK should admit -- PLATFORM_CHECK likely rejected it silently, making the "
                    + "parity check vacuous");
        } else if (!helperCompiledIn) {
            assertFalse(helperUsed, platformHelperName() + " for '" + opName + "' executed, but this build "
                    + "was not compiled with " + platformHelperBuildFlag()
                    + " -- there is no helper translation unit in this binary to run this from, which points "
                    + "at a stale or mismatched native artifact");
        } else {
            assertFalse(helperUsed, platformHelperName() + " for '" + opName
                    + "' unexpectedly executed -- expected a legitimate PLATFORM_CHECK rejection for this contract");
        }
        return result.get(0);
    }

    /** Zero-pads the H/W spatial axes of a 4D NCHW/NHWC tensor -- the independent "pad-then-VALID" reference. */
    private static INDArray padHW(INDArray x, boolean nhwc, long pH, long pW) {
        int hAxis = nhwc ? 1 : 2;
        int wAxis = nhwc ? 2 : 3;
        int[][] pads = new int[4][2];
        pads[hAxis][0] = pads[hAxis][1] = (int) pH;
        pads[wAxis][0] = pads[wAxis][1] = (int) pW;
        return Nd4j.pad(x, pads);
    }

    /** Zero-pads the D/H/W spatial axes of a 5D NCDHW/NDHWC tensor. */
    private static INDArray padDHW(INDArray x, boolean ncdhw, long pD, long pH, long pW) {
        int dAxis = ncdhw ? 2 : 1;
        int hAxis = ncdhw ? 3 : 2;
        int wAxis = ncdhw ? 4 : 3;
        int[][] pads = new int[5][2];
        pads[dAxis][0] = pads[dAxis][1] = (int) pD;
        pads[hAxis][0] = pads[hAxis][1] = (int) pH;
        pads[wAxis][0] = pads[wAxis][1] = (int) pW;
        return Nd4j.pad(x, pads);
    }

    /** Crops the H/W spatial axes of a 4D tensor back down to the core region (inverse of {@link #padHW}). */
    private static INDArray cropHW(INDArray x, boolean nhwc, long pH, long pW, long iH, long iW) {
        INDArrayIndex all = NDArrayIndex.all();
        INDArrayIndex hIdx = NDArrayIndex.interval(pH, pH + iH);
        INDArrayIndex wIdx = NDArrayIndex.interval(pW, pW + iW);
        return nhwc ? x.get(all, hIdx, wIdx, all) : x.get(all, all, hIdx, wIdx);
    }

    /** Crops the D/H/W spatial axes of a 5D tensor back down to the core region (inverse of {@link #padDHW}). */
    private static INDArray cropDHW(INDArray x, boolean ncdhw, long pD, long pH, long pW, long iD, long iH, long iW) {
        INDArrayIndex all = NDArrayIndex.all();
        INDArrayIndex dIdx = NDArrayIndex.interval(pD, pD + iD);
        INDArrayIndex hIdx = NDArrayIndex.interval(pH, pH + iH);
        INDArrayIndex wIdx = NDArrayIndex.interval(pW, pW + iW);
        return ncdhw ? x.get(all, all, dIdx, hIdx, wIdx) : x.get(all, dIdx, hIdx, wIdx, all);
    }

    // ================================================================================================
    // conv2d forward: VALID + explicit (asymmetric, non-zero) padding.
    // ================================================================================================

    private static INDArray conv2dFwd(boolean helpers, INDArray x, INDArray w, INDArray bias, String dataFormat,
                                       long kH, long kW, long sH, long sW, long pH, long pW, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable wVar = sd.constant("w", w);
            SDVariable bVar = sd.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(dataFormat)
                    .build();
            sd.cnn().conv2d("out", xVar, wVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    static Stream<Arguments> dataFormats2d() {
        return Stream.of(Arguments.of(Conv2DConfig.NCHW), Arguments.of(Conv2DConfig.NHWC));
    }

    @ParameterizedTest(name = "dataFormat={0}")
    @MethodSource("dataFormats2d")
    void conv2dExplicitPaddingMatchesGenericAndPadThenValidReference(String dataFormat) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 5, iW = 6, oC = 3;
        long kH = 2, kW = 3, sH = 1, sW = 1, pH = 1, pW = 2, dH = 1, dW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW});
        INDArray w = Nd4j.create(seqFloats((int) (kH * kW * iC * oC), -0.5f, 0.021f),
                new long[]{kH, kW, iC, oC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f, 0.3f);

        INDArray helperOut = assertHelperUsage("conv2d", true,
                () -> conv2dFwd(true, x, w, bias, dataFormat, kH, kW, sH, sW, pH, pW, dH, dW));
        INDArray nativeOut = conv2dFwd(false, x, w, bias, dataFormat, kH, kW, sH, sW, pH, pW, dH, dW);
        assertParity(nativeOut, helperOut, "conv2d VALID+explicit-padding " + dataFormat + ": helper vs native");

        INDArray xPadded = padHW(x, nhwc, pH, pW);
        INDArray refOut = conv2dFwd(false, xPadded, w, bias, dataFormat, kH, kW, sH, sW, 0, 0, dH, dW);
        assertParity(refOut, nativeOut,
                "conv2d VALID+explicit-padding " + dataFormat + ": native vs pad-then-VALID reference");
    }

    @ParameterizedTest(name = "dataFormat={0}")
    @MethodSource("dataFormats2d")
    void conv2dExplicitPaddingWithStrideAndDilationMatchesReference(String dataFormat) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 9, iW = 10, oC = 2;
        long kH = 3, kW = 2, sH = 2, sW = 2, pH = 2, pW = 1, dH = 2, dW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1.2f, 0.021f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW});
        INDArray w = Nd4j.create(seqFloats((int) (kH * kW * iC * oC), 0.3f, -0.018f),
                new long[]{kH, kW, iC, oC});
        INDArray bias = Nd4j.createFromArray(0.05f, -0.07f);

        INDArray helperOut = assertHelperUsage("conv2d", true,
                () -> conv2dFwd(true, x, w, bias, dataFormat, kH, kW, sH, sW, pH, pW, dH, dW));
        INDArray nativeOut = conv2dFwd(false, x, w, bias, dataFormat, kH, kW, sH, sW, pH, pW, dH, dW);
        assertParity(nativeOut, helperOut,
                "conv2d VALID+pad+stride+dilation " + dataFormat + ": helper vs native");

        INDArray xPadded = padHW(x, nhwc, pH, pW);
        INDArray refOut = conv2dFwd(false, xPadded, w, bias, dataFormat, kH, kW, sH, sW, 0, 0, dH, dW);
        assertParity(refOut, nativeOut,
                "conv2d VALID+pad+stride+dilation " + dataFormat + ": native vs pad-then-VALID reference");
    }

    // ================================================================================================
    // conv2d_bp: gradients must route through the same (unzeroed) explicit padding as the forward pass.
    // ================================================================================================

    private static INDArray[] conv2dBwd(boolean helpers, INDArray x, INDArray w, INDArray bias, String dataFormat,
                                         long kH, long kW, long sH, long sW, long pH, long pW, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", x);
            SDVariable wVar = sd.var("w", w);
            SDVariable bVar = sd.var("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(dataFormat)
                    .build();
            SDVariable out = sd.cnn().conv2d("out", xVar, wVar, bVar, config);
            sd.sum("loss", out);
            sd.setLossVariables("loss");
            Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x", "w", "b");
            return new INDArray[]{grads.get("x").dup(), grads.get("w").dup(), grads.get("b").dup()};
        });
    }

    static Stream<Arguments> conv2dBackwardCases() {
        return dataFormats2d().flatMap(format -> Stream.of(
                Arguments.of(format.get()[0], false),
                Arguments.of(format.get()[0], true)));
    }

    @ParameterizedTest(name = "dataFormat={0}, combinedStrideAndDilation={1}")
    @MethodSource("conv2dBackwardCases")
    void conv2dBpExplicitPaddingMatchesGenericAndPadThenValidReference(
            String dataFormat, boolean combinedStrideAndDilation) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, oC = 3;
        long iH = combinedStrideAndDilation ? 9 : 5;
        long iW = combinedStrideAndDilation ? 10 : 6;
        long kH = combinedStrideAndDilation ? 3 : 2;
        long kW = combinedStrideAndDilation ? 2 : 3;
        long sH = combinedStrideAndDilation ? 2 : 1, sW = sH;
        long pH = combinedStrideAndDilation ? 2 : 1;
        long pW = combinedStrideAndDilation ? 1 : 2;
        long dH = combinedStrideAndDilation ? 2 : 1, dW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW});
        INDArray w = Nd4j.create(seqFloats((int) (kH * kW * iC * oC), -0.5f, 0.021f),
                new long[]{kH, kW, iC, oC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f, 0.3f);

        INDArray[] helperGrads = assertHelperUsage("conv2d_bp", true,
                () -> conv2dBwd(true, x, w, bias, dataFormat, kH, kW, sH, sW, pH, pW, dH, dW));
        INDArray[] nativeGrads = conv2dBwd(false, x, w, bias, dataFormat, kH, kW, sH, sW, pH, pW, dH, dW);

        assertParity(nativeGrads[0], helperGrads[0], "conv2d_bp dLdX " + dataFormat + ": helper vs native");
        assertParity(nativeGrads[1], helperGrads[1], "conv2d_bp dLdW " + dataFormat + ": helper vs native");
        assertParity(nativeGrads[2], helperGrads[2], "conv2d_bp dLdB " + dataFormat + ": helper vs native");

        INDArray xPadded = padHW(x, nhwc, pH, pW);
        INDArray[] refGrads = conv2dBwd(false, xPadded, w, bias, dataFormat, kH, kW, sH, sW, 0, 0, dH, dW);
        INDArray dLdXRefCropped = cropHW(refGrads[0], nhwc, pH, pW, iH, iW).dup();

        assertParity(dLdXRefCropped, nativeGrads[0],
                "conv2d_bp dLdX " + dataFormat + ": native vs cropped pad-then-VALID reference");
        assertParity(refGrads[1], nativeGrads[1],
                "conv2d_bp dLdW " + dataFormat + ": native vs pad-then-VALID reference");
        assertParity(refGrads[2], nativeGrads[2],
                "conv2d_bp dLdB " + dataFormat + ": native vs pad-then-VALID reference");
    }

    // ================================================================================================
    // depthwise_conv2d forward: VALID + explicit padding (UNGATED victim of the same convolutions.h call).
    // ================================================================================================

    private static INDArray depthwiseConv2dFwd(boolean helpers, INDArray x, INDArray dw, INDArray bias,
                                                String dataFormat, long kH, long kW, long sH, long sW, long pH,
                                                long pW, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable dwVar = sd.constant("dw", dw);
            SDVariable bVar = sd.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(dataFormat)
                    .build();
            sd.cnn().depthWiseConv2d("out", xVar, dwVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    @ParameterizedTest(name = "dataFormat={0}")
    @MethodSource("dataFormats2d")
    void depthwiseConv2dExplicitPaddingMatchesGenericAndPadThenValidReference(String dataFormat) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 5, iW = 6, multiplier = 2;
        long kH = 2, kW = 3, sH = 1, sW = 1, pH = 1, pW = 2, dH = 1, dW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW});
        INDArray dw = Nd4j.create(seqFloats((int) (kH * kW * iC * multiplier), -0.5f, 0.021f),
                new long[]{kH, kW, iC, multiplier});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f, 0.15f, -0.05f);

        // mC (channel multiplier) == 2 here, which both the cuDNN and oneDNN depthwise_conv2d PLATFORM_CHECK
        // require to equal 1 (mkl/cuDNN grouped-conv trick needs groupCount == iC, mC == 1) -- contractAdmitted
        // is false independent of whether either helper happens to be compiled into this build, so the helper
        // must never execute here on any backend.
        INDArray helperOut = assertHelperUsage("depthwise_conv2d", false,
                () -> depthwiseConv2dFwd(true, x, dw, bias, dataFormat, kH, kW, sH, sW, pH, pW, dH, dW));
        INDArray nativeOut = depthwiseConv2dFwd(false, x, dw, bias, dataFormat, kH, kW, sH, sW, pH, pW, dH, dW);
        assertParity(nativeOut, helperOut,
                "depthwise_conv2d VALID+explicit-padding " + dataFormat + ": helper vs native");

        INDArray xPadded = padHW(x, nhwc, pH, pW);
        INDArray refOut = depthwiseConv2dFwd(false, xPadded, dw, bias, dataFormat, kH, kW, sH, sW, 0, 0, dH, dW);
        assertParity(refOut, nativeOut,
                "depthwise_conv2d VALID+explicit-padding " + dataFormat + ": native vs pad-then-VALID reference");
    }

    // ================================================================================================
    // sconv2d (separable conv2d) forward: VALID + explicit padding.
    // ================================================================================================

    private static INDArray sconv2dFwd(boolean helpers, INDArray x, INDArray dw, INDArray pw, INDArray bias,
                                        String dataFormat, long kH, long kW, long sH, long sW, long pH, long pW,
                                        long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable dwVar = sd.constant("dw", dw);
            SDVariable pwVar = sd.constant("pw", pw);
            SDVariable bVar = sd.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(dataFormat)
                    .build();
            sd.cnn().separableConv2d("out", xVar, dwVar, pwVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    @ParameterizedTest(name = "dataFormat={0}")
    @MethodSource("dataFormats2d")
    void sconv2dExplicitPaddingMatchesGenericAndPadThenValidReference(String dataFormat) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 5, iW = 6, multiplier = 2, oC = 3;
        long kH = 2, kW = 3, sH = 1, sW = 1, pH = 1, pW = 2, dH = 1, dW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW});
        INDArray dw = Nd4j.create(seqFloats((int) (kH * kW * iC * multiplier), -0.5f, 0.021f),
                new long[]{kH, kW, iC, multiplier});
        INDArray pw = Nd4j.create(seqFloats((int) (iC * multiplier * oC), 0.2f, 0.013f),
                new long[]{1, 1, iC * multiplier, oC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f, 0.3f);

        // No vendor lists sconv2d (a depthwise stage then a pointwise convolution: two vendor calls for one op),
        // so contractAdmitted is false on every backend and the helper must never execute here.
        INDArray helperOut = assertHelperUsage("sconv2d", false,
                () -> sconv2dFwd(true, x, dw, pw, bias, dataFormat, kH, kW, sH, sW, pH, pW, dH, dW));
        INDArray nativeOut = sconv2dFwd(false, x, dw, pw, bias, dataFormat, kH, kW, sH, sW, pH, pW, dH, dW);
        assertParity(nativeOut, helperOut, "sconv2d VALID+explicit-padding " + dataFormat + ": helper vs native");

        INDArray xPadded = padHW(x, nhwc, pH, pW);
        INDArray refOut = sconv2dFwd(false, xPadded, dw, pw, bias, dataFormat, kH, kW, sH, sW, 0, 0, dH, dW);
        assertParity(refOut, nativeOut,
                "sconv2d VALID+explicit-padding " + dataFormat + ": native vs pad-then-VALID reference");
    }

    // ================================================================================================
    // conv3d forward: VALID + explicit padding (pD/pH/pW all nonzero and distinct).
    // ================================================================================================

    private static INDArray conv3dFwd(boolean helpers, INDArray x, INDArray w, INDArray bias, String dataFormat,
                                       long kD, long kH, long kW, long sD, long sH, long sW,
                                       long pD, long pH, long pW, long dD, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable wVar = sd.constant("w", w);
            SDVariable bVar = sd.constant("b", bias);
            Conv3DConfig config = Conv3DConfig.builder()
                    .kD(kD).kH(kH).kW(kW).sD(sD).sH(sH).sW(sW).pD(pD).pH(pH).pW(pW).dD(dD).dH(dH).dW(dW)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(dataFormat)
                    .build();
            sd.cnn().conv3d("out", xVar, wVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    static Stream<Arguments> dataFormats3d() {
        return Stream.of(Arguments.of(Conv3DConfig.NCDHW), Arguments.of(Conv3DConfig.NDHWC));
    }

    @ParameterizedTest(name = "dataFormat={0}")
    @MethodSource("dataFormats3d")
    void conv3dExplicitPaddingMatchesGenericAndPadThenValidReference(String dataFormat) {
        boolean ncdhw = dataFormat.equals(Conv3DConfig.NCDHW);

        long bS = 1, iC = 2, iD = 4, iH = 5, iW = 6, oC = 2;
        long kD = 2, kH = 2, kW = 3, sD = 1, sH = 1, sW = 1, pD = 1, pH = 1, pW = 2, dD = 1, dH = 1, dW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iD * iH * iW), -1f, 0.023f),
                ncdhw ? new long[]{bS, iC, iD, iH, iW} : new long[]{bS, iD, iH, iW, iC});
        INDArray w = Nd4j.create(seqFloats((int) (kD * kH * kW * iC * oC), -0.4f, 0.017f),
                new long[]{kD, kH, kW, iC, oC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f);

        INDArray helperOut = assertHelperUsage("conv3dnew", true,
                () -> conv3dFwd(true, x, w, bias, dataFormat, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW));
        INDArray nativeOut = conv3dFwd(false, x, w, bias, dataFormat, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW);
        assertParity(nativeOut, helperOut, "conv3d VALID+explicit-padding " + dataFormat + ": helper vs native");

        INDArray xPadded = padDHW(x, ncdhw, pD, pH, pW);
        INDArray refOut = conv3dFwd(false, xPadded, w, bias, dataFormat, kD, kH, kW, sD, sH, sW, 0, 0, 0, dD, dH, dW);
        assertParity(refOut, nativeOut,
                "conv3d VALID+explicit-padding " + dataFormat + ": native vs pad-then-VALID reference");
    }

    // ================================================================================================
    // conv3d_bp: gradients must route through the same (unzeroed) explicit padding as the forward pass.
    // ================================================================================================

    private static INDArray[] conv3dBwd(boolean helpers, INDArray x, INDArray w, INDArray bias, String dataFormat,
                                         long kD, long kH, long kW, long sD, long sH, long sW,
                                         long pD, long pH, long pW, long dD, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", x);
            SDVariable wVar = sd.var("w", w);
            SDVariable bVar = sd.var("b", bias);
            Conv3DConfig config = Conv3DConfig.builder()
                    .kD(kD).kH(kH).kW(kW).sD(sD).sH(sH).sW(sW).pD(pD).pH(pH).pW(pW).dD(dD).dH(dH).dW(dW)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(dataFormat)
                    .build();
            SDVariable out = sd.cnn().conv3d("out", xVar, wVar, bVar, config);
            sd.sum("loss", out);
            sd.setLossVariables("loss");
            Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x", "w", "b");
            return new INDArray[]{grads.get("x").dup(), grads.get("w").dup(), grads.get("b").dup()};
        });
    }

    @ParameterizedTest(name = "dataFormat={0}")
    @MethodSource("dataFormats3d")
    void conv3dBpExplicitPaddingMatchesGenericAndPadThenValidReference(String dataFormat) {
        boolean ncdhw = dataFormat.equals(Conv3DConfig.NCDHW);

        long bS = 1, iC = 2, iD = 4, iH = 5, iW = 6, oC = 2;
        long kD = 2, kH = 2, kW = 3, sD = 1, sH = 1, sW = 1, pD = 1, pH = 1, pW = 2, dD = 1, dH = 1, dW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iD * iH * iW), -1f, 0.023f),
                ncdhw ? new long[]{bS, iC, iD, iH, iW} : new long[]{bS, iD, iH, iW, iC});
        INDArray w = Nd4j.create(seqFloats((int) (kD * kH * kW * iC * oC), -0.4f, 0.017f),
                new long[]{kD, kH, kW, iC, oC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f);

        INDArray[] helperGrads = assertHelperUsage("conv3dnew_bp", true,
                () -> conv3dBwd(true, x, w, bias, dataFormat, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW));
        INDArray[] nativeGrads =
                conv3dBwd(false, x, w, bias, dataFormat, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW);

        assertParity(nativeGrads[0], helperGrads[0], "conv3d_bp dLdX " + dataFormat + ": helper vs native");
        assertParity(nativeGrads[1], helperGrads[1], "conv3d_bp dLdW " + dataFormat + ": helper vs native");
        assertParity(nativeGrads[2], helperGrads[2], "conv3d_bp dLdB " + dataFormat + ": helper vs native");

        INDArray xPadded = padDHW(x, ncdhw, pD, pH, pW);
        INDArray[] refGrads =
                conv3dBwd(false, xPadded, w, bias, dataFormat, kD, kH, kW, sD, sH, sW, 0, 0, 0, dD, dH, dW);
        INDArray dLdXRefCropped = cropDHW(refGrads[0], ncdhw, pD, pH, pW, iD, iH, iW).dup();

        assertParity(dLdXRefCropped, nativeGrads[0],
                "conv3d_bp dLdX " + dataFormat + ": native vs cropped pad-then-VALID reference");
        assertParity(refGrads[1], nativeGrads[1],
                "conv3d_bp dLdW " + dataFormat + ": native vs pad-then-VALID reference");
        assertParity(refGrads[2], nativeGrads[2],
                "conv3d_bp dLdB " + dataFormat + ": native vs pad-then-VALID reference");
    }

    // ================================================================================================
    // depthwise_conv2d CAUSAL (paddingMode=2): fwd+bp bit-exact against an independent reference built
    // by explicitly zero-padding the input on the H/W "before" side only by (k-1)*d and then running the
    // *same* op with paddingMode=VALID and p=0. CAUSAL computes its padding internally (see the
    // TF-formula block mirrored into convolutions_depthwiseConv2d.cpp/.cu and convolutions_depthwiseConv2dBP.cpp/.cu
    // from conv2d's own CAUSAL support); VALID+explicit-pad never computes padding at all (pH/pW=0 is
    // passed straight through to a pre-padded input), so the two constructions exercise genuinely
    // different code, never the same path twice.
    //
    // Every output element of depthwise_conv2d is a finite sum of (input * weight) products over a fixed
    // kh/kw/ic loop nest; multiplying by a materialized zero (pad-then-VALID) and skipping an
    // out-of-range read (CAUSAL's internal bounds check) both contribute exactly 0.0 to that sum in
    // IEEE754, and both constructions share the identical accumulation order, so forward outputs and
    // backward gradients must be bit-for-bit identical, not merely close -- hence assertBitExact rather
    // than assertParity's tolerance.
    // ================================================================================================

    private static void assertBitExact(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape mismatch");
        INDArray e = expected.dup('c');
        INDArray a = actual.dup('c');
        if (e.dataType() == DataType.DOUBLE) {
            double[] ev = e.data().asDouble();
            double[] av = a.data().asDouble();
            assertEquals(ev.length, av.length, what + ": length mismatch");
            for (int i = 0; i < ev.length; i++) {
                assertEquals(Double.doubleToRawLongBits(ev[i]), Double.doubleToRawLongBits(av[i]),
                        what + " @ flat index " + i + ": expected " + ev[i] + " got " + av[i] + " (not bit-exact)");
            }
        } else {
            float[] ev = e.toFloatVector();
            float[] av = a.toFloatVector();
            assertEquals(ev.length, av.length, what + ": length mismatch");
            for (int i = 0; i < ev.length; i++) {
                assertEquals(Float.floatToRawIntBits(ev[i]), Float.floatToRawIntBits(av[i]),
                        what + " @ flat index " + i + ": expected " + ev[i] + " got " + av[i] + " (not bit-exact)");
            }
        }
    }

    /** Zero-pads only the "before" side of the H/W spatial axes -- CAUSAL's own padding shape. */
    private static INDArray padHWBefore(INDArray x, boolean nhwc, long pH, long pW) {
        int hAxis = nhwc ? 1 : 2;
        int wAxis = nhwc ? 2 : 3;
        int[][] pads = new int[4][2];
        pads[hAxis][0] = (int) pH;
        pads[wAxis][0] = (int) pW;
        return Nd4j.pad(x, pads);
    }

    private static INDArray depthwiseConv2dFwdMode(INDArray x, INDArray dw, INDArray bias, String dataFormat,
                                                     PaddingMode paddingMode, long kH, long kW, long sH, long sW,
                                                     long pH, long pW, long dH, long dW) {
        SameDiff sd = SameDiff.create();
        SDVariable xVar = sd.constant("x", x);
        SDVariable dwVar = sd.constant("dw", dw);
        SDVariable bVar = sd.constant("b", bias);
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                .paddingMode(paddingMode)
                .dataFormat(dataFormat)
                .build();
        sd.cnn().depthWiseConv2d("out", xVar, dwVar, bVar, config);
        return sd.outputSingle(Collections.emptyMap(), "out").dup();
    }

    private static INDArray[] depthwiseConv2dBwdMode(INDArray x, INDArray dw, INDArray bias, String dataFormat,
                                                       PaddingMode paddingMode, long kH, long kW, long sH, long sW,
                                                       long pH, long pW, long dH, long dW) {
        SameDiff sd = SameDiff.create();
        SDVariable xVar = sd.var("x", x);
        SDVariable dwVar = sd.var("dw", dw);
        SDVariable bVar = sd.var("b", bias);
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                .paddingMode(paddingMode)
                .dataFormat(dataFormat)
                .build();
        SDVariable out = sd.cnn().depthWiseConv2d("out", xVar, dwVar, bVar, config);
        sd.sum("loss", out);
        sd.setLossVariables("loss");
        Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x", "dw", "b");
        return new INDArray[]{grads.get("x").dup(), grads.get("dw").dup(), grads.get("b").dup()};
    }

    /**
     * NCHW/NHWC x dilation{1,2} x stride{1,2} x depth-multiplier{1,2} x FLOAT/DOUBLE/FLOAT16, with
     * kH != kW fixed in every case so the two spatial axes are never accidentally symmetric.
     */
    static Stream<Arguments> depthwiseConv2dCausalMatrix() {
        List<Arguments> cases = new ArrayList<>();
        for (String dataFormat : new String[]{Conv2DConfig.NCHW, Conv2DConfig.NHWC}) {
            for (long dilation : new long[]{1, 2}) {
                for (long stride : new long[]{1, 2}) {
                    for (long multiplier : new long[]{1, 2}) {
                        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT16}) {
                            cases.add(Arguments.of(dataFormat, dilation, stride, multiplier, dtype));
                        }
                    }
                }
            }
        }
        return cases.stream();
    }

    // With the oneDNN helper admitted (mC==1: PLATFORM_CHECK(depthwise_conv2d[_bp], ENGINE_ONEDNN) gates
    // only on the depth multiplier, never on paddingMode), dnnl::algorithm::convolution_auto is free to
    // pick a different internal kernel for the CAUSAL run (asymmetric native padding passed straight to
    // the primitive) than for the pad-then-VALID reference run (symmetric zero padding=0 on an already
    // padded buffer) -- same shapes, same values, but a different vendor-chosen reduction order for
    // convolution_forward / convolution_backward_weights. That is vendor rounding behavior (the same
    // category as the oneDNN-backed OpenVINO accuracy split), not a native semantic bug, so it is
    // checked here against assertParity's measured relative/absolute bound rather than assertBitExact.
    // The strict, helper-independent oracle is the *HelpersOff variant immediately below, which forces
    // allowHelpers(false) so both runs always take the native CPU im2col+GEMM path.
    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, stride={2}, multiplier={3}, dtype={4}")
    @MethodSource("depthwiseConv2dCausalMatrix")
    void depthwiseConv2dCausalForwardMatchesPadThenValidReference(
            String dataFormat, long dilation, long stride, long multiplier, DataType dtype) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 9, iW = 10, kH = 2, kW = 3;
        long dH = dilation, dW = dilation, sH = stride, sW = stride;
        long oc = iC * multiplier;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW}).castTo(dtype);
        INDArray dw = Nd4j.create(seqFloats((int) (kH * kW * iC * multiplier), -0.5f, 0.021f),
                new long[]{kH, kW, iC, multiplier}).castTo(dtype);
        INDArray bias = Nd4j.create(seqFloats((int) oc, 0.1f, -0.013f), new long[]{oc}).castTo(dtype);

        INDArray causalOut = withHelpers(true, () -> depthwiseConv2dFwdMode(x, dw, bias, dataFormat,
                PaddingMode.CAUSAL, kH, kW, sH, sW, 0, 0, dH, dW));

        long padH = (kH - 1) * dH;
        long padW = (kW - 1) * dW;
        INDArray xPadded = padHWBefore(x, nhwc, padH, padW);
        INDArray refOut = withHelpers(true, () -> depthwiseConv2dFwdMode(xPadded, dw, bias, dataFormat,
                PaddingMode.VALID, kH, kW, sH, sW, 0, 0, dH, dW));

        assertBitExactOrHelperParity(refOut, causalOut,
                "depthwise_conv2d CAUSAL " + dataFormat + " dil=" + dilation + " str=" + stride
                        + " mult=" + multiplier + " " + dtype + ": " + platformHelperName()
                        + "-admitted CAUSAL vs pad-then-VALID reference (convolution_auto kernel selection)");
    }

    // See the comment above the forward variant: convolution_backward_weights is the primitive most
    // likely to diverge in reduction order between the two geometries when oneDNN is admitted, so this
    // checks dLdW (and dLdX/dLdB) against assertParity's measured bound rather than assertBitExact.
    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, stride={2}, multiplier={3}, dtype={4}")
    @MethodSource("depthwiseConv2dCausalMatrix")
    void depthwiseConv2dCausalBackwardMatchesPadThenValidReference(
            String dataFormat, long dilation, long stride, long multiplier, DataType dtype) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 9, iW = 10, kH = 2, kW = 3;
        long dH = dilation, dW = dilation, sH = stride, sW = stride;
        long oc = iC * multiplier;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW}).castTo(dtype);
        INDArray dw = Nd4j.create(seqFloats((int) (kH * kW * iC * multiplier), -0.5f, 0.021f),
                new long[]{kH, kW, iC, multiplier}).castTo(dtype);
        INDArray bias = Nd4j.create(seqFloats((int) oc, 0.1f, -0.013f), new long[]{oc}).castTo(dtype);

        INDArray[] causalGrads = withHelpers(true, () -> depthwiseConv2dBwdMode(x, dw, bias, dataFormat,
                PaddingMode.CAUSAL, kH, kW, sH, sW, 0, 0, dH, dW));

        long padH = (kH - 1) * dH;
        long padW = (kW - 1) * dW;
        INDArray xPadded = padHWBefore(x, nhwc, padH, padW);
        INDArray[] refGrads = withHelpers(true, () -> depthwiseConv2dBwdMode(xPadded, dw, bias, dataFormat,
                PaddingMode.VALID, kH, kW, sH, sW, 0, 0, dH, dW));
        INDArray dLdXRefCropped = cropHW(refGrads[0], nhwc, padH, padW, iH, iW).dup();

        String tag = dataFormat + " dil=" + dilation + " str=" + stride + " mult=" + multiplier + " " + dtype;
        assertBitExactOrHelperParity(dLdXRefCropped, causalGrads[0], "depthwise_conv2d_bp CAUSAL " + tag
                + ": dLdX " + platformHelperName() + "-admitted native vs cropped pad-then-VALID reference");
        assertBitExactOrHelperParity(refGrads[1], causalGrads[1], "depthwise_conv2d_bp CAUSAL " + tag
                + ": dLdW " + platformHelperName() + "-admitted native vs pad-then-VALID reference"
                + " (convolution_backward_weights kernel selection)");
        assertBitExactOrHelperParity(refGrads[2], causalGrads[2], "depthwise_conv2d_bp CAUSAL " + tag
                + ": dLdB " + platformHelperName() + "-admitted native vs pad-then-VALID reference");
    }

    // ================================================================================================
    // Permanent helpers-off variants of the two matrix tests above. The native CPU im2col+GEMM path
    // (ConvolutionUtils::depthwiseConv2d/_bp, helpers/cpu/convolutions_depthwiseConv2d*.cpp) is the
    // bit-exact parity oracle on x86: PLATFORM_CHECK(depthwise_conv2d, ENGINE_ONEDNN) admits mC==1
    // regardless of paddingMode, so with helpers ON a mult=1 run can silently take the oneDNN kernel
    // instead of the native one. oneDNN's convolution_auto may legitimately pick a different internal
    // kernel (and therefore a different floating-point reduction order) for a padded vs an unpadded
    // problem of otherwise identical shape -- that is vendor rounding behavior, not a native semantic
    // bug, and it is covered separately by a measured-bound comparison, not assertBitExact. Forcing
    // allowHelpers(false) here (restored in the finally inside withHelpers) guarantees every run in
    // this test, including every mult=1 case, takes the native path on every machine, independent of
    // which optional platform helpers happen to be compiled in.
    // ================================================================================================

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, stride={2}, multiplier={3}, dtype={4}")
    @MethodSource("depthwiseConv2dCausalMatrix")
    void depthwiseConv2dCausalForwardMatchesPadThenValidReferenceHelpersOff(
            String dataFormat, long dilation, long stride, long multiplier, DataType dtype) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 9, iW = 10, kH = 2, kW = 3;
        long dH = dilation, dW = dilation, sH = stride, sW = stride;
        long oc = iC * multiplier;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW}).castTo(dtype);
        INDArray dw = Nd4j.create(seqFloats((int) (kH * kW * iC * multiplier), -0.5f, 0.021f),
                new long[]{kH, kW, iC, multiplier}).castTo(dtype);
        INDArray bias = Nd4j.create(seqFloats((int) oc, 0.1f, -0.013f), new long[]{oc}).castTo(dtype);

        INDArray causalOut = withHelpers(false, () -> depthwiseConv2dFwdMode(x, dw, bias, dataFormat,
                PaddingMode.CAUSAL, kH, kW, sH, sW, 0, 0, dH, dW));

        long padH = (kH - 1) * dH;
        long padW = (kW - 1) * dW;
        INDArray xPadded = padHWBefore(x, nhwc, padH, padW);
        INDArray refOut = withHelpers(false, () -> depthwiseConv2dFwdMode(xPadded, dw, bias, dataFormat,
                PaddingMode.VALID, kH, kW, sH, sW, 0, 0, dH, dW));

        assertBitExact(refOut, causalOut,
                "helpers=false depthwise_conv2d CAUSAL " + dataFormat + " dil=" + dilation + " str=" + stride
                        + " mult=" + multiplier + " " + dtype + ": native CAUSAL vs pad-then-VALID reference");
    }

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, stride={2}, multiplier={3}, dtype={4}")
    @MethodSource("depthwiseConv2dCausalMatrix")
    void depthwiseConv2dCausalBackwardMatchesPadThenValidReferenceHelpersOff(
            String dataFormat, long dilation, long stride, long multiplier, DataType dtype) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 9, iW = 10, kH = 2, kW = 3;
        long dH = dilation, dW = dilation, sH = stride, sW = stride;
        long oc = iC * multiplier;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW}).castTo(dtype);
        INDArray dw = Nd4j.create(seqFloats((int) (kH * kW * iC * multiplier), -0.5f, 0.021f),
                new long[]{kH, kW, iC, multiplier}).castTo(dtype);
        INDArray bias = Nd4j.create(seqFloats((int) oc, 0.1f, -0.013f), new long[]{oc}).castTo(dtype);

        INDArray[] causalGrads = withHelpers(false, () -> depthwiseConv2dBwdMode(x, dw, bias, dataFormat,
                PaddingMode.CAUSAL, kH, kW, sH, sW, 0, 0, dH, dW));

        long padH = (kH - 1) * dH;
        long padW = (kW - 1) * dW;
        INDArray xPadded = padHWBefore(x, nhwc, padH, padW);
        INDArray[] refGrads = withHelpers(false, () -> depthwiseConv2dBwdMode(xPadded, dw, bias, dataFormat,
                PaddingMode.VALID, kH, kW, sH, sW, 0, 0, dH, dW));
        INDArray dLdXRefCropped = cropHW(refGrads[0], nhwc, padH, padW, iH, iW).dup();

        String tag = dataFormat + " dil=" + dilation + " str=" + stride + " mult=" + multiplier + " " + dtype;
        assertBitExact(dLdXRefCropped, causalGrads[0], "helpers=false depthwise_conv2d_bp CAUSAL " + tag
                + ": dLdX native vs cropped pad-then-VALID reference");
        assertBitExact(refGrads[1], causalGrads[1], "helpers=false depthwise_conv2d_bp CAUSAL " + tag
                + ": dLdW native vs pad-then-VALID reference");
        assertBitExact(refGrads[2], causalGrads[2], "helpers=false depthwise_conv2d_bp CAUSAL " + tag
                + ": dLdB native vs pad-then-VALID reference");
    }

    @Test
    void diagMult1Dil1BackwardHelpersOff() {
        long dH = 1, dW = 1, sH = 1, sW = 1, multiplier = 1;
        long bS = 1, iC = 2, iH = 9, iW = 10, kH = 2, kW = 3;
        long oc = iC * multiplier;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                new long[]{bS, iC, iH, iW}).castTo(DataType.FLOAT);
        INDArray dw = Nd4j.create(seqFloats((int) (kH * kW * iC * multiplier), -0.5f, 0.021f),
                new long[]{kH, kW, iC, multiplier}).castTo(DataType.FLOAT);
        INDArray bias = Nd4j.create(seqFloats((int) oc, 0.1f, -0.013f), new long[]{oc}).castTo(DataType.FLOAT);

        INDArray[] causalGrads = withHelpers(false, () -> depthwiseConv2dBwdMode(x, dw, bias, Conv2DConfig.NCHW,
                PaddingMode.CAUSAL, kH, kW, sH, sW, 0, 0, dH, dW));

        long padH = (kH - 1) * dH;
        long padW = (kW - 1) * dW;
        INDArray xPadded = padHWBefore(x, false, padH, padW);
        INDArray[] refGrads = withHelpers(false, () -> depthwiseConv2dBwdMode(xPadded, dw, bias, Conv2DConfig.NCHW,
                PaddingMode.VALID, kH, kW, sH, sW, 0, 0, dH, dW));

        assertBitExact(refGrads[1], causalGrads[1], "DIAG helpers=false depthwise_conv2d_bp CAUSAL mult=1 dil=1 dLdW");
    }

    // ================================================================================================
    // TEMPORARY diagnostic (not part of the required matrix): deterministically prove or refute that
    // the native CPU depthwise_conv2d CAUSAL 1-ulp mismatch is caused by BLAS sgemm being sensitive to
    // the memory alignment/offset of its operands. Builds the EXACT GEMM shape
    // MmulHelper::tensorDot(&columns, weights, outputReshaped, ...) hands BLAS for the failing case
    // (M=bS*oH*oW=90, K=kH*kW=6, N=multiplier) via a direct INDArray.mmul() call (same BLAS entry
    // point), with bit-identical operand values placed at float offsets 0..15 inside a larger backing
    // buffer, both at the environment's default thread count and forced down to 1. If every offset
    // produces bit-identical output, BLAS is not alignment-sensitive for this shape and the real cause
    // lies elsewhere (e.g. the permute+reshape-forced-copy + per-channel batching that
    // MmulHelper::tensorDot's modifA/modifB path performs, which conv2d's forward helper does NOT do --
    // conv2d allocates col already in its target GEMM layout and issues one dense untransposed 2D
    // sgemm, never forcing a reshape copy or batching over channels).
    // ================================================================================================
    @Test
    void diagBlasAlignmentSensitivity() {
        final int M = 90, K = 6;
        int previousMaxThreads = Nd4j.getEnvironment().maxThreads();
        int previousMaxMasterThreads = Nd4j.getEnvironment().maxMasterThreads();
        try {
            for (int threads : new int[]{1, previousMaxThreads}) {
                Nd4j.getEnvironment().setMaxThreads(threads);
                Nd4j.getEnvironment().setMaxMasterThreads(threads);
                for (int mult : new int[]{1, 2}) {
                    int N = mult;
                    float[] aVals = seqFloats(M * K, -1f, 0.037f);
                    float[] bVals = seqFloats(K * N, -0.5f, 0.021f);

                    int[] refBits = null;
                    for (int off = 0; off <= 15; off++) {
                        INDArray a = offsetArray(aVals, M, K, off);
                        INDArray b = offsetArray(bVals, K, N, off);
                        INDArray c = a.mmul(b);
                        int[] bits = floatBitsOf(c);
                        if (refBits == null) {
                            refBits = bits;
                        } else {
                            assertArrayEquals(refBits, bits, "DIAG BLAS mmul M=" + M + " K=" + K + " N=" + N
                                    + " threads=" + threads + " offset=" + off + " vs offset=0 raw bits differ"
                                    + " -- this IS alignment sensitivity");
                        }
                    }
                }
            }
        } finally {
            Nd4j.getEnvironment().setMaxThreads(previousMaxThreads);
            Nd4j.getEnvironment().setMaxMasterThreads(previousMaxMasterThreads);
        }
    }

    /** Places {@code vals} (row-major, shape [rows,cols]) at float offset {@code floatOffset} inside a
     *  larger backing buffer, returning a view over that offset -- so the returned array's underlying
     *  data pointer differs by {@code floatOffset * 4} bytes across calls while its logical content is
     *  bit-identical. */
    private static INDArray offsetArray(float[] vals, int rows, int cols, int floatOffset) {
        int total = rows * cols;
        float[] backing = new float[floatOffset + total];
        System.arraycopy(vals, 0, backing, floatOffset, total);
        INDArray flat = Nd4j.create(backing, new long[]{backing.length}).castTo(DataType.FLOAT);
        INDArray slice = flat.get(NDArrayIndex.interval(floatOffset, floatOffset + total));
        return slice.reshape('c', rows, cols);
    }

    private static int[] floatBitsOf(INDArray arr) {
        float[] vals = arr.dup('c').toFloatVector();
        int[] bits = new int[vals.length];
        for (int i = 0; i < vals.length; i++) bits[i] = Float.floatToRawIntBits(vals[i]);
        return bits;
    }

    // ================================================================================================
    // TEMPORARY diagnostic (not part of the required matrix): diagBlasAlignmentSensitivity (above)
    // proved raw BLAS mmul is NOT alignment-sensitive for the exact M=90,K=6,N={1,2} shape depthwise
    // hands it, refuting that hypothesis for this op. This probe inspects the OTHER candidate cause,
    // compared against conv2d: whether MmulHelper::tensorDot's
    // modifColumns={{1,0,4,5,2,3},{iC,bS*oH*oW,kH*kW}} permute-then-reshape of the depthwise "columns"
    // buffer (helpers/cpu/convolutions_depthwiseConv2d.cpp:144-154) produces
    // a genuine VIEW (stride-compatible, zero-copy) or forces an internal dense COPY, by replicating
    // the exact permute+reshape Java-side and checking DataBuffer identity. conv2d's forward helper
    // (convolutions_conv2d.cpp:91-131) never does this: it allocates "col" directly in the physical
    // layout its single dense 2D GEMM needs and only permutes a VIEW for im2col to write through, so it
    // never routes a permuted array through a copy-forcing reshape at all. If depthwise's reshape here
    // is copy-forcing, that per-call allocation (address/alignment chosen by the workspace allocator at
    // execution time, which can differ between the single-op CAUSAL graph and the two-op pad+VALID
    // reference graph) is a real, structural difference from conv2d -- even though raw BLAS itself does
    // not care about alignment, the SameDiff-level workspace reuse pattern around that copy could still
    // make the copy's CONTENT differ if the copy path itself is buggy (not just its address).
    // ================================================================================================
    @Test
    void diagDepthwiseColumnsReshapeCopyOrView() {
        long bS = 1, iC = 2, kH = 2, kW = 3, oH = 9, oW = 10;
        INDArray columns = Nd4j.create(seqFloats((int) (bS * iC * kH * kW * oH * oW), 0f, 1f),
                new long[]{bS, iC, kH, kW, oH, oW}).castTo(DataType.FLOAT);

        INDArray permuted = columns.permute(1, 0, 4, 5, 2, 3);
        INDArray reshaped = permuted.reshape('c', iC, bS * oH * oW, kH * kW);

        boolean sameBuffer = reshaped.data() == columns.data();
        float before = columns.getFloat(0, 0, 0, 0, 0, 0);
        reshaped.putScalar(new long[]{0, 0, 0}, before + 1000f);
        float after = columns.getFloat(0, 0, 0, 0, 0, 0);
        boolean mutationPropagated = after != before;

        // Restore so this probe has no side effects beyond its own local arrays.
        columns.putScalar(new long[]{0, 0, 0, 0, 0, 0}, before);

        assertEquals(sameBuffer, mutationPropagated,
                "DIAG depthwise columns permute+reshape: DataBuffer identity (" + sameBuffer
                        + ") disagrees with observed aliasing (" + mutationPropagated + ")");
        System.out.println("DIAG depthwise columns permute({1,0,4,5,2,3}).reshape('c',{iC,bS*oH*oW,kH*kW}) is "
                + (sameBuffer ? "a VIEW (zero-copy)" : "a COPY (forces a fresh allocation every call)")
                + " for bS=" + bS + " iC=" + iC + " kH=" + kH + " kW=" + kW + " oH=" + oH + " oW=" + oW);
    }

    // ================================================================================================
    // oneDNN padding_r dilation/paddingMode admission matrix (conv2d CAUSAL, conv3d/deconv2d/deconv3d
    // dilation x {VALID,SAME}).
    //
    // Root cause (fixed alongside these tests): platform/mkldnn/{conv2d,conv3d,deconv2d,deconv3d,
    // deconv2d_tf}.cpp computed padding_r either from the undilated kernel size, or (conv2d CAUSAL) from
    // a SAME-style half-pad substitute inconsistent with the real padding_l. Both defects can make
    // oneDNN's own padding_l + padding_r == (oDim-1)*stride + effectiveKernel - iDim invariant fail to
    // hold, and PLATFORM_CHECK responded by excluding the inputs where it would fail (CAUSAL for conv2d;
    // dilation>1 and/or SAME for deconv2d/deconv3d) rather than fixing padding_r. padding_r is now always
    // derived from the real problem dimensions using the SAME dilated effective kernel used for
    // padding_l, which keeps the invariant exactly true regardless of how padding_l itself was chosen --
    // so every exclusion below has been removed in the platform helper, and these tests exist to prove
    // oneDNN is actually admitted (not silently skipped back to the generic/native path) and numerically
    // matches native for every newly-admitted case.
    //
    // Each matrix below uses assertHelperUsage(opName, true, ...) to force helpers=true AND prove (via
    // the native op-timing HelperPct CSV column assertHelperUsage already reads) that the oneDNN helper
    // actually executed, then compares that helper output against the same op run with helpers=false
    // (the native CPU oracle) using assertBitExactOrHelperParity -- CPU-only measured tolerance (oneDNN's
    // convolution_auto may legitimately choose a different internal kernel/reduction order than the
    // native im2col+GEMM path for the same shape), bit-exact on every other backend.
    // ================================================================================================

    private static INDArray conv2dFwdMode(boolean helpers, INDArray x, INDArray w, INDArray bias, String dataFormat,
                                           PaddingMode paddingMode, long kH, long kW, long sH, long sW, long pH,
                                           long pW, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable wVar = sd.constant("w", w);
            SDVariable bVar = sd.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                    .paddingMode(paddingMode)
                    .dataFormat(dataFormat)
                    .build();
            sd.cnn().conv2d("out", xVar, wVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    private static INDArray[] conv2dBwdMode(boolean helpers, INDArray x, INDArray w, INDArray bias, String dataFormat,
                                             PaddingMode paddingMode, long kH, long kW, long sH, long sW, long pH,
                                             long pW, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", x);
            SDVariable wVar = sd.var("w", w);
            SDVariable bVar = sd.var("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                    .paddingMode(paddingMode)
                    .dataFormat(dataFormat)
                    .build();
            SDVariable out = sd.cnn().conv2d("out", xVar, wVar, bVar, config);
            sd.sum("loss", out);
            sd.setLossVariables("loss");
            Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x", "w", "b");
            return new INDArray[]{grads.get("x").dup(), grads.get("w").dup(), grads.get("b").dup()};
        });
    }

    static Stream<Arguments> conv2dCausalDilationStrideMatrix() {
        List<Arguments> cases = new ArrayList<>();
        for (String dataFormat : new String[]{Conv2DConfig.NCHW, Conv2DConfig.NHWC}) {
            for (long dilation : new long[]{1, 2}) {
                for (long stride : new long[]{1, 2}) {
                    cases.add(Arguments.of(dataFormat, dilation, stride));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, stride={2}")
    @MethodSource("conv2dCausalDilationStrideMatrix")
    void conv2dCausalDilationStrideMatchesHelperAndPadThenValidReference(
            String dataFormat, long dilation, long stride) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 9, iW = 10, oC = 3, kH = 2, kW = 3;
        long dH = dilation, dW = dilation, sH = stride, sW = stride;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW});
        INDArray w = Nd4j.create(seqFloats((int) (kH * kW * iC * oC), -0.5f, 0.021f), new long[]{kH, kW, iC, oC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f, 0.3f);

        String tag = dataFormat + " dil=" + dilation + " str=" + stride;
        INDArray helperOut = assertHelperUsage("conv2d", true, () -> conv2dFwdMode(
                true, x, w, bias, dataFormat, PaddingMode.CAUSAL, kH, kW, sH, sW, 0, 0, dH, dW));
        INDArray nativeOut = conv2dFwdMode(
                false, x, w, bias, dataFormat, PaddingMode.CAUSAL, kH, kW, sH, sW, 0, 0, dH, dW);
        assertBitExactOrHelperParity(nativeOut, helperOut,
                "conv2d CAUSAL " + tag + ": " + platformHelperName() + "-admitted vs native");

        long padH = (kH - 1) * dH;
        long padW = (kW - 1) * dW;
        INDArray xPadded = padHWBefore(x, nhwc, padH, padW);
        INDArray refOut = conv2dFwdMode(
                false, xPadded, w, bias, dataFormat, PaddingMode.VALID, kH, kW, sH, sW, 0, 0, dH, dW);
        assertParity(refOut, nativeOut, "conv2d CAUSAL " + tag + ": native vs pad-then-VALID reference");
    }

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, stride={2}")
    @MethodSource("conv2dCausalDilationStrideMatrix")
    void conv2dBpCausalDilationStrideMatchesHelperAndPadThenValidReference(
            String dataFormat, long dilation, long stride) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 9, iW = 10, oC = 3, kH = 2, kW = 3;
        long dH = dilation, dW = dilation, sH = stride, sW = stride;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW});
        INDArray w = Nd4j.create(seqFloats((int) (kH * kW * iC * oC), -0.5f, 0.021f), new long[]{kH, kW, iC, oC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f, 0.3f);

        String tag = dataFormat + " dil=" + dilation + " str=" + stride;
        INDArray[] helperGrads = assertHelperUsage("conv2d_bp", true, () -> conv2dBwdMode(
                true, x, w, bias, dataFormat, PaddingMode.CAUSAL, kH, kW, sH, sW, 0, 0, dH, dW));
        INDArray[] nativeGrads = conv2dBwdMode(
                false, x, w, bias, dataFormat, PaddingMode.CAUSAL, kH, kW, sH, sW, 0, 0, dH, dW);

        assertBitExactOrHelperParity(nativeGrads[0], helperGrads[0],
                "conv2d_bp CAUSAL " + tag + ": dLdX " + platformHelperName() + "-admitted vs native");
        assertBitExactOrHelperParity(nativeGrads[1], helperGrads[1],
                "conv2d_bp CAUSAL " + tag + ": dLdW " + platformHelperName() + "-admitted vs native");
        assertBitExactOrHelperParity(nativeGrads[2], helperGrads[2],
                "conv2d_bp CAUSAL " + tag + ": dLdB " + platformHelperName() + "-admitted vs native");

        long padH = (kH - 1) * dH;
        long padW = (kW - 1) * dW;
        INDArray xPadded = padHWBefore(x, nhwc, padH, padW);
        INDArray[] refGrads = conv2dBwdMode(
                false, xPadded, w, bias, dataFormat, PaddingMode.VALID, kH, kW, sH, sW, 0, 0, dH, dW);
        INDArray dLdXRefCropped = cropHW(refGrads[0], nhwc, padH, padW, iH, iW).dup();

        assertParity(dLdXRefCropped, nativeGrads[0],
                "conv2d_bp CAUSAL " + tag + ": dLdX native vs cropped pad-then-VALID reference");
        assertParity(refGrads[1], nativeGrads[1],
                "conv2d_bp CAUSAL " + tag + ": dLdW native vs pad-then-VALID reference");
        assertParity(refGrads[2], nativeGrads[2],
                "conv2d_bp CAUSAL " + tag + ": dLdB native vs pad-then-VALID reference");
    }

    // ================================================================================================
    // depthwise_conv2d / depthwise_conv2d_bp CAUSAL with multiplier==1 -- the one contract both the
    // cuDNN and oneDNN depthwise_conv2d[_bp] PLATFORM_CHECK admit (gated on mC==1, never on paddingMode).
    // depthwiseConv2dCausalForwardMatchesPadThenValidReference / ...Backward... above sweep
    // multiplier{1,2} with helpers=true on *both* sides of the comparison (CAUSAL and pad-then-VALID),
    // so a silent PLATFORM_CHECK rejection of paddingMode==2 specifically would go undetected there: if
    // CAUSAL fell back to native while the VALID-on-padded reference also stayed on native (or both took
    // the helper), the two sides would still agree, because the native CAUSAL formula and the
    // pad-then-VALID formula are already proven equal independent of which backend executes them. This
    // pair closes that gap using the same assertHelperUsage(opName, true, ...) gate
    // conv2dCausalDilationStrideMatchesHelperAndPadThenValidReference/..._bp... use above: it forces
    // helpers=true AND proves from the op-timing HelperPct CSV column that the platform helper actually
    // executed for the mC==1 CAUSAL contract, then compares that helper output directly against the
    // helpers=false native run (never against another ambiguous-path run).
    // The dtype gate is each helper's own: cuDNN admits HALF/FLOAT/DOUBLE, while oneDNN's depthwise
    // PLATFORM_CHECK admits FLOAT32 (and BF16/int8, outside this matrix) only -- oneDNN has no f64
    // convolution -- so on CPU the DOUBLE/FLOAT16 cases assert the helper was NOT used.
    // ================================================================================================

    /** Whether this backend's depthwise_conv2d[_bp] helper admits {@code dtype} (see the banner above). */
    private static boolean depthwiseHelperAdmits(DataType dtype) {
        return !Nd4j.getEnvironment().isCPU() || dtype == DataType.FLOAT;
    }

    static Stream<Arguments> depthwiseConv2dCausalHelperMatrix() {
        List<Arguments> cases = new ArrayList<>();
        for (String dataFormat : new String[]{Conv2DConfig.NCHW, Conv2DConfig.NHWC}) {
            for (long dilation : new long[]{1, 2}) {
                for (long stride : new long[]{1, 2}) {
                    for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT16}) {
                        cases.add(Arguments.of(dataFormat, dilation, stride, dtype));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, stride={2}, dtype={3}")
    @MethodSource("depthwiseConv2dCausalHelperMatrix")
    void depthwiseConv2dCausalMult1MatchesHelperAndNative(
            String dataFormat, long dilation, long stride, DataType dtype) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 9, iW = 10, kH = 2, kW = 3, multiplier = 1;
        long dH = dilation, dW = dilation, sH = stride, sW = stride;
        long oc = iC * multiplier;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW}).castTo(dtype);
        INDArray dw = Nd4j.create(seqFloats((int) (kH * kW * iC * multiplier), -0.5f, 0.021f),
                new long[]{kH, kW, iC, multiplier}).castTo(dtype);
        INDArray bias = Nd4j.create(seqFloats((int) oc, 0.1f, -0.013f), new long[]{oc}).castTo(dtype);

        String tag = dataFormat + " dil=" + dilation + " str=" + stride + " " + dtype;
        boolean contractAdmitted = depthwiseHelperAdmits(dtype);
        INDArray helperOut = assertHelperUsage("depthwise_conv2d", contractAdmitted, () -> withHelpers(true,
                () -> depthwiseConv2dFwdMode(x, dw, bias, dataFormat, PaddingMode.CAUSAL,
                        kH, kW, sH, sW, 0, 0, dH, dW)));
        INDArray nativeOut = withHelpers(false, () -> depthwiseConv2dFwdMode(
                x, dw, bias, dataFormat, PaddingMode.CAUSAL, kH, kW, sH, sW, 0, 0, dH, dW));
        assertBitExactOrHelperParity(nativeOut, helperOut,
                "depthwise_conv2d CAUSAL mult=1 " + tag + ": " + platformHelperName() + "-admitted vs native");
    }

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, stride={2}, dtype={3}")
    @MethodSource("depthwiseConv2dCausalHelperMatrix")
    void depthwiseConv2dBpCausalMult1MatchesHelperAndNative(
            String dataFormat, long dilation, long stride, DataType dtype) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 9, iW = 10, kH = 2, kW = 3, multiplier = 1;
        long dH = dilation, dW = dilation, sH = stride, sW = stride;
        long oc = iC * multiplier;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW}).castTo(dtype);
        INDArray dw = Nd4j.create(seqFloats((int) (kH * kW * iC * multiplier), -0.5f, 0.021f),
                new long[]{kH, kW, iC, multiplier}).castTo(dtype);
        INDArray bias = Nd4j.create(seqFloats((int) oc, 0.1f, -0.013f), new long[]{oc}).castTo(dtype);

        String tag = dataFormat + " dil=" + dilation + " str=" + stride + " " + dtype;
        boolean contractAdmitted = depthwiseHelperAdmits(dtype);
        INDArray[] helperGrads = assertHelperUsage("depthwise_conv2d_bp", contractAdmitted, () -> withHelpers(true,
                () -> depthwiseConv2dBwdMode(x, dw, bias, dataFormat, PaddingMode.CAUSAL,
                        kH, kW, sH, sW, 0, 0, dH, dW)));
        INDArray[] nativeGrads = withHelpers(false, () -> depthwiseConv2dBwdMode(
                x, dw, bias, dataFormat, PaddingMode.CAUSAL, kH, kW, sH, sW, 0, 0, dH, dW));

        assertBitExactOrHelperParity(nativeGrads[0], helperGrads[0],
                "depthwise_conv2d_bp CAUSAL mult=1 " + tag + ": dLdX " + platformHelperName() + "-admitted vs native");
        assertBitExactOrHelperParity(nativeGrads[1], helperGrads[1],
                "depthwise_conv2d_bp CAUSAL mult=1 " + tag + ": dLdW " + platformHelperName() + "-admitted vs native");
        assertBitExactOrHelperParity(nativeGrads[2], helperGrads[2],
                "depthwise_conv2d_bp CAUSAL mult=1 " + tag + ": dLdB " + platformHelperName() + "-admitted vs native");
    }

    // ================================================================================================
    // sconv2d (separable conv2d) CAUSAL with the depthwise stage's channel multiplier mC==1 (iC>1).
    // sconv2dExplicitPaddingMatchesGenericAndPadThenValidReference above uses mC==2 with VALID explicit padding and
    // never exercises CAUSAL, so this is the only CAUSAL coverage sconv2d has. No vendor lists sconv2d: it is a
    // depthwise stage followed by a pointwise 1x1 convolution, two vendor calls for one op. contractAdmitted is
    // therefore false on every backend and the helper must never execute, which assertHelperUsage proves.
    //
    // sconv2d has no backward (sconv2d_bp) helper either, so there is no bp half to this test; sconv2d_bp runs the
    // native composite on every backend, and that path's own CAUSAL correctness is already proved transitively by
    // depthwiseConv2dBpCausalMult1MatchesHelperAndNative and
    // conv2dBpCausalDilationStrideMatchesHelperAndPadThenValidReference above.
    // ================================================================================================

    private static INDArray sconv2dFwdMode(boolean helpers, INDArray x, INDArray dw, INDArray pw, INDArray bias,
                                            String dataFormat, PaddingMode paddingMode, long kH, long kW, long sH,
                                            long sW, long pH, long pW, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable dwVar = sd.constant("dw", dw);
            SDVariable pwVar = sd.constant("pw", pw);
            SDVariable bVar = sd.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                    .paddingMode(paddingMode)
                    .dataFormat(dataFormat)
                    .build();
            sd.cnn().separableConv2d("out", xVar, dwVar, pwVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    static Stream<Arguments> sconv2dCausalHelperMatrix() {
        List<Arguments> cases = new ArrayList<>();
        for (String dataFormat : new String[]{Conv2DConfig.NCHW, Conv2DConfig.NHWC}) {
            for (long dilation : new long[]{1, 2}) {
                for (long stride : new long[]{1, 2}) {
                    for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT16}) {
                        cases.add(Arguments.of(dataFormat, dilation, stride, dtype));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, stride={2}, dtype={3}")
    @MethodSource("sconv2dCausalHelperMatrix")
    void sconv2dCausalMult1MatchesHelperAndNative(String dataFormat, long dilation, long stride, DataType dtype) {
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        long bS = 1, iC = 2, iH = 9, iW = 10, kH = 2, kW = 3, multiplier = 1, oC = 3;
        long dH = dilation, dW = dilation, sH = stride, sW = stride;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW}).castTo(dtype);
        INDArray dw = Nd4j.create(seqFloats((int) (kH * kW * iC * multiplier), -0.5f, 0.021f),
                new long[]{kH, kW, iC, multiplier}).castTo(dtype);
        INDArray pw = Nd4j.create(seqFloats((int) (iC * multiplier * oC), 0.2f, 0.013f),
                new long[]{1, 1, iC * multiplier, oC}).castTo(dtype);
        INDArray bias = Nd4j.create(seqFloats((int) oC, 0.1f, -0.013f), new long[]{oC}).castTo(dtype);

        // No vendor lists sconv2d, so the contract is never admitted on any backend.
        boolean contractAdmitted = false;

        String tag = dataFormat + " dil=" + dilation + " str=" + stride + " " + dtype;
        INDArray helperOut = assertHelperUsage("sconv2d", contractAdmitted,
                () -> sconv2dFwdMode(true, x, dw, pw, bias, dataFormat, PaddingMode.CAUSAL,
                        kH, kW, sH, sW, 0, 0, dH, dW));
        INDArray nativeOut = sconv2dFwdMode(false, x, dw, pw, bias, dataFormat, PaddingMode.CAUSAL,
                kH, kW, sH, sW, 0, 0, dH, dW);
        assertBitExactOrHelperParity(nativeOut, helperOut,
                "sconv2d CAUSAL mult=1 " + tag + ": " + platformHelperName() + "-admitted vs native");

        long padH = (kH - 1) * dH;
        long padW = (kW - 1) * dW;
        INDArray xPadded = padHWBefore(x, nhwc, padH, padW);
        INDArray refOut = sconv2dFwdMode(false, xPadded, dw, pw, bias, dataFormat, PaddingMode.VALID,
                kH, kW, sH, sW, 0, 0, dH, dW);
        assertParity(refOut, nativeOut, "sconv2d CAUSAL " + tag + ": native vs pad-then-VALID reference");
    }

    // ------------------------------------------------------------------------------------------------
    // conv3d (conv3dnew/conv3dnew_bp): dilation{1,2} x {VALID,SAME}.
    // ------------------------------------------------------------------------------------------------

    private static INDArray conv3dFwdMode(boolean helpers, INDArray x, INDArray w, INDArray bias, String dataFormat,
                                           PaddingMode paddingMode, long kD, long kH, long kW, long sD, long sH,
                                           long sW, long pD, long pH, long pW, long dD, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable wVar = sd.constant("w", w);
            SDVariable bVar = sd.constant("b", bias);
            Conv3DConfig config = Conv3DConfig.builder()
                    .kD(kD).kH(kH).kW(kW).sD(sD).sH(sH).sW(sW).pD(pD).pH(pH).pW(pW).dD(dD).dH(dH).dW(dW)
                    .paddingMode(paddingMode)
                    .dataFormat(dataFormat)
                    .build();
            sd.cnn().conv3d("out", xVar, wVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    private static INDArray[] conv3dBwdMode(boolean helpers, INDArray x, INDArray w, INDArray bias, String dataFormat,
                                             PaddingMode paddingMode, long kD, long kH, long kW, long sD, long sH,
                                             long sW, long pD, long pH, long pW, long dD, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", x);
            SDVariable wVar = sd.var("w", w);
            SDVariable bVar = sd.var("b", bias);
            Conv3DConfig config = Conv3DConfig.builder()
                    .kD(kD).kH(kH).kW(kW).sD(sD).sH(sH).sW(sW).pD(pD).pH(pH).pW(pW).dD(dD).dH(dH).dW(dW)
                    .paddingMode(paddingMode)
                    .dataFormat(dataFormat)
                    .build();
            SDVariable out = sd.cnn().conv3d("out", xVar, wVar, bVar, config);
            sd.sum("loss", out);
            sd.setLossVariables("loss");
            Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x", "w", "b");
            return new INDArray[]{grads.get("x").dup(), grads.get("w").dup(), grads.get("b").dup()};
        });
    }

    static Stream<Arguments> conv3dDilationPaddingModeMatrix() {
        List<Arguments> cases = new ArrayList<>();
        for (String dataFormat : new String[]{Conv3DConfig.NCDHW, Conv3DConfig.NDHWC}) {
            for (long dilation : new long[]{1, 2}) {
                for (PaddingMode mode : new PaddingMode[]{PaddingMode.VALID, PaddingMode.SAME}) {
                    cases.add(Arguments.of(dataFormat, dilation, mode));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, paddingMode={2}")
    @MethodSource("conv3dDilationPaddingModeMatrix")
    void conv3dDilatedPaddingModeMatchesHelperAndNative(String dataFormat, long dilation, PaddingMode paddingMode) {
        boolean ncdhw = dataFormat.equals(Conv3DConfig.NCDHW);

        long bS = 1, iC = 2, iD = 6, iH = 7, iW = 8, oC = 2, kD = 2, kH = 2, kW = 3;
        long dD = dilation, dH = dilation, dW = dilation, sD = 1, sH = 1, sW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iD * iH * iW), -1f, 0.023f),
                ncdhw ? new long[]{bS, iC, iD, iH, iW} : new long[]{bS, iD, iH, iW, iC});
        INDArray w = Nd4j.create(seqFloats((int) (kD * kH * kW * iC * oC), -0.4f, 0.017f),
                new long[]{kD, kH, kW, iC, oC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f);

        String tag = dataFormat + " dil=" + dilation + " mode=" + paddingMode;
        INDArray helperOut = assertHelperUsage("conv3dnew", true, () -> conv3dFwdMode(
                true, x, w, bias, dataFormat, paddingMode, kD, kH, kW, sD, sH, sW, 0, 0, 0, dD, dH, dW));
        INDArray nativeOut = conv3dFwdMode(
                false, x, w, bias, dataFormat, paddingMode, kD, kH, kW, sD, sH, sW, 0, 0, 0, dD, dH, dW);
        assertBitExactOrHelperParity(nativeOut, helperOut,
                "conv3d " + tag + ": " + platformHelperName() + "-admitted vs native");
    }

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, paddingMode={2}")
    @MethodSource("conv3dDilationPaddingModeMatrix")
    void conv3dBpDilatedPaddingModeMatchesHelperAndNative(String dataFormat, long dilation, PaddingMode paddingMode) {
        boolean ncdhw = dataFormat.equals(Conv3DConfig.NCDHW);

        long bS = 1, iC = 2, iD = 6, iH = 7, iW = 8, oC = 2, kD = 2, kH = 2, kW = 3;
        long dD = dilation, dH = dilation, dW = dilation, sD = 1, sH = 1, sW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iD * iH * iW), -1f, 0.023f),
                ncdhw ? new long[]{bS, iC, iD, iH, iW} : new long[]{bS, iD, iH, iW, iC});
        INDArray w = Nd4j.create(seqFloats((int) (kD * kH * kW * iC * oC), -0.4f, 0.017f),
                new long[]{kD, kH, kW, iC, oC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f);

        String tag = dataFormat + " dil=" + dilation + " mode=" + paddingMode;
        INDArray[] helperGrads = assertHelperUsage("conv3dnew_bp", true, () -> conv3dBwdMode(
                true, x, w, bias, dataFormat, paddingMode, kD, kH, kW, sD, sH, sW, 0, 0, 0, dD, dH, dW));
        INDArray[] nativeGrads = conv3dBwdMode(
                false, x, w, bias, dataFormat, paddingMode, kD, kH, kW, sD, sH, sW, 0, 0, 0, dD, dH, dW);

        assertBitExactOrHelperParity(nativeGrads[0], helperGrads[0],
                "conv3d_bp " + tag + ": dLdX " + platformHelperName() + "-admitted vs native");
        assertBitExactOrHelperParity(nativeGrads[1], helperGrads[1],
                "conv3d_bp " + tag + ": dLdW " + platformHelperName() + "-admitted vs native");
        assertBitExactOrHelperParity(nativeGrads[2], helperGrads[2],
                "conv3d_bp " + tag + ": dLdB " + platformHelperName() + "-admitted vs native");
    }

    // ------------------------------------------------------------------------------------------------
    // deconv2d (deconv2d/deconv2d_bp): dilation{1,2} x {VALID,SAME}. Weight layout is [kH, kW, oC, iC]
    // (deconv2d's weight role is the transpose of conv2d's [kH, kW, iC, oC]).
    // ------------------------------------------------------------------------------------------------

    private static INDArray deconv2dFwdMode(boolean helpers, INDArray x, INDArray w, INDArray bias,
                                             String dataFormat, boolean isSameMode, long kH, long kW, long sH,
                                             long sW, long pH, long pW, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable wVar = sd.constant("w", w);
            SDVariable bVar = sd.constant("b", bias);
            DeConv2DConfig config = DeConv2DConfig.builder()
                    .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                    .isSameMode(isSameMode)
                    .dataFormat(dataFormat)
                    .build();
            sd.cnn().deconv2d("out", xVar, wVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    private static INDArray[] deconv2dBwdMode(boolean helpers, INDArray x, INDArray w, INDArray bias,
                                               String dataFormat, boolean isSameMode, long kH, long kW, long sH,
                                               long sW, long pH, long pW, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", x);
            SDVariable wVar = sd.var("w", w);
            SDVariable bVar = sd.var("b", bias);
            DeConv2DConfig config = DeConv2DConfig.builder()
                    .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                    .isSameMode(isSameMode)
                    .dataFormat(dataFormat)
                    .build();
            SDVariable out = sd.cnn().deconv2d("out", xVar, wVar, bVar, config);
            sd.sum("loss", out);
            sd.setLossVariables("loss");
            Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x", "w", "b");
            return new INDArray[]{grads.get("x").dup(), grads.get("w").dup(), grads.get("b").dup()};
        });
    }

    static Stream<Arguments> deconv2dDilationSameModeMatrix() {
        List<Arguments> cases = new ArrayList<>();
        for (String dataFormat : new String[]{DeConv2DConfig.NCHW, DeConv2DConfig.NHWC}) {
            for (long dilation : new long[]{1, 2}) {
                for (boolean sameMode : new boolean[]{false, true}) {
                    cases.add(Arguments.of(dataFormat, dilation, sameMode));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, isSameMode={2}")
    @MethodSource("deconv2dDilationSameModeMatrix")
    void deconv2dDilatedPaddingModeMatchesHelperAndNative(String dataFormat, long dilation, boolean isSameMode) {
        boolean nchw = dataFormat.equals(DeConv2DConfig.NCHW);

        long bS = 1, iC = 2, oC = 3, iH = 6, iW = 7, kH = 2, kW = 3;
        long dH = dilation, dW = dilation, sH = 1, sW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nchw ? new long[]{bS, iC, iH, iW} : new long[]{bS, iH, iW, iC});
        INDArray w = Nd4j.create(seqFloats((int) (kH * kW * oC * iC), -0.5f, 0.021f), new long[]{kH, kW, oC, iC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f, 0.3f);

        String tag = dataFormat + " dil=" + dilation + " isSameMode=" + isSameMode;
        INDArray helperOut = assertHelperUsage("deconv2d", true, () -> deconv2dFwdMode(
                true, x, w, bias, dataFormat, isSameMode, kH, kW, sH, sW, 0, 0, dH, dW));
        INDArray nativeOut = deconv2dFwdMode(
                false, x, w, bias, dataFormat, isSameMode, kH, kW, sH, sW, 0, 0, dH, dW);
        assertBitExactOrHelperParity(nativeOut, helperOut,
                "deconv2d " + tag + ": " + platformHelperName() + "-admitted vs native");
    }

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, isSameMode={2}")
    @MethodSource("deconv2dDilationSameModeMatrix")
    void deconv2dBpDilatedPaddingModeMatchesHelperAndNative(String dataFormat, long dilation, boolean isSameMode) {
        boolean nchw = dataFormat.equals(DeConv2DConfig.NCHW);

        long bS = 1, iC = 2, oC = 3, iH = 6, iW = 7, kH = 2, kW = 3;
        long dH = dilation, dW = dilation, sH = 1, sW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nchw ? new long[]{bS, iC, iH, iW} : new long[]{bS, iH, iW, iC});
        INDArray w = Nd4j.create(seqFloats((int) (kH * kW * oC * iC), -0.5f, 0.021f), new long[]{kH, kW, oC, iC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f, 0.3f);

        String tag = dataFormat + " dil=" + dilation + " isSameMode=" + isSameMode;
        INDArray[] helperGrads = assertHelperUsage("deconv2d_bp", true, () -> deconv2dBwdMode(
                true, x, w, bias, dataFormat, isSameMode, kH, kW, sH, sW, 0, 0, dH, dW));
        INDArray[] nativeGrads = deconv2dBwdMode(
                false, x, w, bias, dataFormat, isSameMode, kH, kW, sH, sW, 0, 0, dH, dW);

        assertBitExactOrHelperParity(nativeGrads[0], helperGrads[0],
                "deconv2d_bp " + tag + ": dLdX " + platformHelperName() + "-admitted vs native");
        assertBitExactOrHelperParity(nativeGrads[1], helperGrads[1],
                "deconv2d_bp " + tag + ": dLdW " + platformHelperName() + "-admitted vs native");
        assertBitExactOrHelperParity(nativeGrads[2], helperGrads[2],
                "deconv2d_bp " + tag + ": dLdB " + platformHelperName() + "-admitted vs native");
    }

    // ------------------------------------------------------------------------------------------------
    // deconv3d (deconv3d/deconv3d_bp): dilation{1,2} x {VALID,SAME}. Weight layout is [kD, kH, kW, oC,
    // iC] (same transpose relationship to conv3d's [kD, kH, kW, iC, oC] as deconv2d has to conv2d).
    // ------------------------------------------------------------------------------------------------

    private static INDArray deconv3dFwdMode(boolean helpers, INDArray x, INDArray w, INDArray bias,
                                             String dataFormat, boolean isSameMode, long kD, long kH, long kW,
                                             long sD, long sH, long sW, long pD, long pH, long pW, long dD, long dH,
                                             long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable wVar = sd.constant("w", w);
            SDVariable bVar = sd.constant("b", bias);
            DeConv3DConfig config = DeConv3DConfig.builder()
                    .kD(kD).kH(kH).kW(kW).sD(sD).sH(sH).sW(sW).pD(pD).pH(pH).pW(pW).dD(dD).dH(dH).dW(dW)
                    .isSameMode(isSameMode)
                    .dataFormat(dataFormat)
                    .build();
            sd.cnn().deconv3d("out", xVar, wVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    private static INDArray[] deconv3dBwdMode(boolean helpers, INDArray x, INDArray w, INDArray bias,
                                               String dataFormat, boolean isSameMode, long kD, long kH, long kW,
                                               long sD, long sH, long sW, long pD, long pH, long pW, long dD, long dH,
                                               long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", x);
            SDVariable wVar = sd.var("w", w);
            SDVariable bVar = sd.var("b", bias);
            DeConv3DConfig config = DeConv3DConfig.builder()
                    .kD(kD).kH(kH).kW(kW).sD(sD).sH(sH).sW(sW).pD(pD).pH(pH).pW(pW).dD(dD).dH(dH).dW(dW)
                    .isSameMode(isSameMode)
                    .dataFormat(dataFormat)
                    .build();
            SDVariable out = sd.cnn().deconv3d("out", xVar, wVar, bVar, config);
            sd.sum("loss", out);
            sd.setLossVariables("loss");
            Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x", "w", "b");
            return new INDArray[]{grads.get("x").dup(), grads.get("w").dup(), grads.get("b").dup()};
        });
    }

    static Stream<Arguments> deconv3dDilationSameModeMatrix() {
        List<Arguments> cases = new ArrayList<>();
        for (String dataFormat : new String[]{DeConv3DConfig.NCDHW, DeConv3DConfig.NDHWC}) {
            for (long dilation : new long[]{1, 2}) {
                for (boolean sameMode : new boolean[]{false, true}) {
                    cases.add(Arguments.of(dataFormat, dilation, sameMode));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, isSameMode={2}")
    @MethodSource("deconv3dDilationSameModeMatrix")
    void deconv3dDilatedPaddingModeMatchesHelperAndNative(String dataFormat, long dilation, boolean isSameMode) {
        boolean ncdhw = dataFormat.equals(DeConv3DConfig.NCDHW);

        long bS = 1, iC = 2, oC = 2, iD = 4, iH = 5, iW = 6, kD = 2, kH = 2, kW = 3;
        long dD = dilation, dH = dilation, dW = dilation, sD = 1, sH = 1, sW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iD * iH * iW), -1f, 0.023f),
                ncdhw ? new long[]{bS, iC, iD, iH, iW} : new long[]{bS, iD, iH, iW, iC});
        INDArray w = Nd4j.create(seqFloats((int) (kD * kH * kW * oC * iC), -0.4f, 0.017f),
                new long[]{kD, kH, kW, oC, iC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f);

        String tag = dataFormat + " dil=" + dilation + " isSameMode=" + isSameMode;
        INDArray helperOut = assertHelperUsage("deconv3d", true, () -> deconv3dFwdMode(
                true, x, w, bias, dataFormat, isSameMode, kD, kH, kW, sD, sH, sW, 0, 0, 0, dD, dH, dW));
        INDArray nativeOut = deconv3dFwdMode(
                false, x, w, bias, dataFormat, isSameMode, kD, kH, kW, sD, sH, sW, 0, 0, 0, dD, dH, dW);
        assertBitExactOrHelperParity(nativeOut, helperOut,
                "deconv3d " + tag + ": " + platformHelperName() + "-admitted vs native");
    }

    @ParameterizedTest(name = "dataFormat={0}, dilation={1}, isSameMode={2}")
    @MethodSource("deconv3dDilationSameModeMatrix")
    void deconv3dBpDilatedPaddingModeMatchesHelperAndNative(String dataFormat, long dilation, boolean isSameMode) {
        boolean ncdhw = dataFormat.equals(DeConv3DConfig.NCDHW);

        long bS = 1, iC = 2, oC = 2, iD = 4, iH = 5, iW = 6, kD = 2, kH = 2, kW = 3;
        long dD = dilation, dH = dilation, dW = dilation, sD = 1, sH = 1, sW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iD * iH * iW), -1f, 0.023f),
                ncdhw ? new long[]{bS, iC, iD, iH, iW} : new long[]{bS, iD, iH, iW, iC});
        INDArray w = Nd4j.create(seqFloats((int) (kD * kH * kW * oC * iC), -0.4f, 0.017f),
                new long[]{kD, kH, kW, oC, iC});
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f);

        String tag = dataFormat + " dil=" + dilation + " isSameMode=" + isSameMode;
        INDArray[] helperGrads = assertHelperUsage("deconv3d_bp", true, () -> deconv3dBwdMode(
                true, x, w, bias, dataFormat, isSameMode, kD, kH, kW, sD, sH, sW, 0, 0, 0, dD, dH, dW));
        INDArray[] nativeGrads = deconv3dBwdMode(
                false, x, w, bias, dataFormat, isSameMode, kD, kH, kW, sD, sH, sW, 0, 0, 0, dD, dH, dW);

        assertBitExactOrHelperParity(nativeGrads[0], helperGrads[0],
                "deconv3d_bp " + tag + ": dLdX " + platformHelperName() + "-admitted vs native");
        assertBitExactOrHelperParity(nativeGrads[1], helperGrads[1],
                "deconv3d_bp " + tag + ": dLdW " + platformHelperName() + "-admitted vs native");
        assertBitExactOrHelperParity(nativeGrads[2], helperGrads[2],
                "deconv3d_bp " + tag + ": dLdB " + platformHelperName() + "-admitted vs native");
    }
}
