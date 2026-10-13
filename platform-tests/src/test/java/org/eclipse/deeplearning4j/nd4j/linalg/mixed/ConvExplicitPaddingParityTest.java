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

import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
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
    private static <T> T assertHelperUsage(String opName, boolean contractAdmitted, Supplier<T> body) {
        boolean helperCompiledIn = platformHelperCompiledIn();
        boolean expectHelperUsed = helperCompiledIn && contractAdmitted;
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        nativeOps.setOpTimingEnabled(0, 0);
        nativeOps.resetOpTiming();
        nativeOps.setOpTimingEnabled(1, 0);
        T result;
        try {
            result = body.get();
        } finally {
            nativeOps.flushOpTiming();
        }
        try {
            Path csv = Files.createTempFile("conv-explicit-padding-op-timing-" + opName, ".csv");
            try {
                int exported = nativeOps.exportOpTimingCSV(csv.toString());
                assertTrue(exported != 0, "exportOpTimingCSV failed while checking helper usage for op '" + opName + "'");

                List<String> lines = Files.readAllLines(csv);
                boolean sawOp = false;
                boolean helperUsed = false;
                for (int i = 1; i < lines.size(); i++) {
                    String line = lines.get(i);
                    if (line.isBlank()) continue;
                    String[] cols = line.split(",", -1);
                    if (!cols[0].equals(opName)) continue;
                    sawOp = true;
                    long calls = Long.parseLong(cols[2]);
                    double helperPct = Double.parseDouble(cols[8]);
                    if (calls > 0 && helperPct > 0.0) helperUsed = true;
                }

                assertTrue(sawOp, "op-timing CSV never recorded a call to '" + opName
                        + "' -- cannot prove platform-helper admission either way");
                if (expectHelperUsed) {
                    assertTrue(helperUsed, platformHelperName() + " for '" + opName
                            + "' was never observed executing (HelperPct==0 in every matching row), even though it is "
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
            } finally {
                Files.deleteIfExists(csv);
            }
        } catch (IOException e) {
            fail("failed to read back op-timing CSV while checking helper usage for op '" + opName + "'", e);
        } finally {
            nativeOps.setOpTimingEnabled(0, 0);
            nativeOps.resetOpTiming();
        }
        return result;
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

        // mC == 2 here too: cuDNN's sconv2d PLATFORM_CHECK requires the depthwise stage's channel multiplier == 1,
        // and there is no oneDNN sconv2d platform helper at all -- contractAdmitted is false independent of
        // whether cuDNN happens to be compiled into this build, so the helper must never execute here either.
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
}
