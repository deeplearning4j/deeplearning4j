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
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.Divisor;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Parity tests for the CPU oneDNN platform helpers that back conv2d, avg/max pooling, reduce_mean and batchnorm.
 * Each case runs the same SameDiff/DynamicCustomOp graph twice -- once with {@code Environment.allowHelpers(true)}
 * (the oneDNN platform helper path, platform/mkldnn/*.cpp) and once with helpers disabled (the generic/native op
 * body). The contract enforced here is the one from AGENTS.md: an optional platform helper must either reject an
 * unsupported contract in its {@code PLATFORM_CHECK} (falling through to the generic op), or, once admitted,
 * produce the same result as the generic op. It must never silently compute something different, and it must
 * never throw after admission.
 *
 * These cases are regression tests for four oneDNN root causes fixed alongside this test:
 * <ul>
 *     <li>conv2d (platform/mkldnn/conv2d.cpp): VALID-mode explicit padding was being zeroed by an unconditional
 *     {@code calcPadding2D} call that is only valid for SAME mode.</li>
 *     <li>avg/max pooling (platform/mkldnn/mkldnnUtils.cpp): dilation was never threaded into the oneDNN pooling
 *     primitive's padding/dilation-dims computation, so dilated pooling silently computed the wrong window.</li>
 *     <li>reduce_mean (platform/mkldnn/reductions.cpp): an explicit-but-empty axes tensor means "no-op, return the
 *     input unchanged" at the generic op, which a dnnl::reduction primitive cannot represent -- primitive-descriptor
 *     creation threw instead of being rejected in PLATFORM_CHECK.</li>
 *     <li>batchnorm (platform/mkldnn/batchnorm.cpp): oneDNN 3.x split the legacy combined use_scale_shift weights
 *     buffer into separate DNNL_ARG_SCALE/DNNL_ARG_SHIFT arguments for all normalization primitives; the helper
 *     still built one combined DNNL_ARG_WEIGHTS buffer, so primitive execution failed post-admission.</li>
 * </ul>
 */
@Isolated("Toggles the process-wide helper switch")
public class OneDnnHelperParityTest {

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

    private static void assertParity(INDArray expectedGeneric, INDArray actualHelper, String what) {
        assertArrayEquals(expectedGeneric.shape(), actualHelper.shape(), what + ": shape mismatch");
        float[] expected = expectedGeneric.toFloatVector();
        float[] actual = actualHelper.toFloatVector();
        assertEquals(expected.length, actual.length, what + ": length mismatch");
        for (int i = 0; i < expected.length; i++) {
            float tol = Math.max(1e-4f, Math.abs(expected[i]) * 1e-3f);
            assertEquals(expected[i], actual[i], tol, what + " @ flat index " + i);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // conv2d: VALID padding must be used as-is (not zeroed by a SAME-mode padding recompute).
    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> conv2dFormats() {
        List<Arguments> out = new ArrayList<>();
        for (String dataFormat : new String[]{Conv2DConfig.NCHW, Conv2DConfig.NHWC})
            for (WeightsFormat weightsFormat : WeightsFormat.values())
                out.add(Arguments.of(dataFormat, weightsFormat));
        return out.stream();
    }

    private static long[] weightsShape(WeightsFormat wf, long kH, long kW, long iC, long oC) {
        switch (wf) {
            case YXIO: return new long[]{kH, kW, iC, oC};
            case OIYX: return new long[]{oC, iC, kH, kW};
            case OYXI: return new long[]{oC, kH, kW, iC};
            default: throw new IllegalArgumentException("Unhandled WeightsFormat " + wf);
        }
    }

    private static INDArray conv2d(boolean helpers, INDArray x, INDArray w, INDArray bias, String dataFormat,
                                    WeightsFormat weightsFormat, long kH, long kW, long sH, long sW,
                                    long pH, long pW, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable wVar = sd.constant("w", w);
            SDVariable bVar = sd.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(dataFormat)
                    .weightsFormat(weightsFormat)
                    .build();
            sd.cnn().conv2d("out", xVar, wVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    @ParameterizedTest(name = "dataFormat={0} weightsFormat={1}")
    @MethodSource("conv2dFormats")
    void conv2dValidPaddingMatchesGenericAcrossFormats(String dataFormat, WeightsFormat weightsFormat) {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        long bS = 1, iC = 2, iH = 5, iW = 6, oC = 3;
        long kH = 2, kW = 3, sH = 2, sW = 1, pH = 1, pW = 1, dH = 1, dW = 1;
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.037f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW});
        INDArray w = Nd4j.create(seqFloats((int) (kH * kW * iC * oC), -0.5f, 0.021f),
                weightsShape(weightsFormat, kH, kW, iC, oC));
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f, 0.3f);

        INDArray helperOut = conv2d(true, x, w, bias, dataFormat, weightsFormat, kH, kW, sH, sW, pH, pW, dH, dW);
        INDArray nativeOut = conv2d(false, x, w, bias, dataFormat, weightsFormat, kH, kW, sH, sW, pH, pW, dH, dW);

        assertParity(nativeOut, helperOut, "conv2d VALID " + dataFormat + "/" + weightsFormat);
    }

    // ------------------------------------------------------------------------------------------------------------
    // avg pooling: dilation must shape both the padding_r computation and the oneDNN dilation dims.
    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> poolingModes() {
        List<Arguments> out = new ArrayList<>();
        for (boolean nhwc : new boolean[]{false, true})
            for (Divisor divisor : Divisor.values())
                out.add(Arguments.of(nhwc, divisor));
        return out.stream();
    }

    private static INDArray avgPool(boolean helpers, INDArray x, boolean nhwc, Divisor divisor,
                                     long kH, long kW, long sH, long sW, long pH, long pW, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            Pooling2DConfig config = Pooling2DConfig.builder()
                    .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                    .isNHWC(nhwc)
                    .divisor(divisor)
                    .paddingMode(PaddingMode.VALID)
                    .build();
            sd.cnn().avgPooling2d("out", xVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    @ParameterizedTest(name = "isNHWC={0} divisor={1}")
    @MethodSource("poolingModes")
    void avgPoolingDilatedMatchesGenericAcrossDivisorModes(boolean nhwc, Divisor divisor) {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        long bS = 1, iC = 2, iH = 5, iW = 6;
        long kH = 2, kW = 3, sH = 2, sW = 1, pH = 1, pW = 1, dH = 2, dW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.043f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW});

        INDArray helperOut = avgPool(true, x, nhwc, divisor, kH, kW, sH, sW, pH, pW, dH, dW);
        INDArray nativeOut = avgPool(false, x, nhwc, divisor, kH, kW, sH, sW, pH, pW, dH, dW);

        assertParity(nativeOut, helperOut, "avgpool2d dilated isNHWC=" + nhwc + " divisor=" + divisor);
    }

    // ------------------------------------------------------------------------------------------------------------
    // reduce_mean: an explicit EMPTY axes tensor is a no-op (TF semantics) -- not representable as a dnnl::reduction.
    // ------------------------------------------------------------------------------------------------------------

    private static INDArray reduceMeanEmptyAxes(boolean helpers, INDArray x) {
        return withHelpers(helpers, () -> {
            INDArray axes = Nd4j.empty(DataType.INT);
            INDArray out = Nd4j.create(x.dataType(), x.shape());
            Nd4j.exec(DynamicCustomOp.builder("reduce_mean")
                    .addInputs(x, axes)
                    .addOutputs(out)
                    .build());
            return out.dup();
        });
    }

    @Test
    void reduceMeanEmptyAxesIsNoopForNormalInput() {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        INDArray x = Nd4j.create(seqFloats(12, -2f, 0.37f), new long[]{3, 4});

        INDArray helperOut = reduceMeanEmptyAxes(true, x);
        INDArray nativeOut = reduceMeanEmptyAxes(false, x);

        assertParity(nativeOut, helperOut, "reduce_mean empty-axes 3x4");
        assertParity(x, nativeOut, "reduce_mean empty-axes must be a no-op (native)");
        assertParity(x, helperOut, "reduce_mean empty-axes must be a no-op (helper)");
    }

    @Test
    void reduceMeanEmptyAxesIsNoopForZeroLengthInput() {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        INDArray x = Nd4j.create(DataType.FLOAT, 0, 4);

        INDArray helperOut = reduceMeanEmptyAxes(true, x);
        INDArray nativeOut = reduceMeanEmptyAxes(false, x);

        assertArrayEquals(x.shape(), helperOut.shape(), "zero-length no-op must preserve shape (helper)");
        assertArrayEquals(x.shape(), nativeOut.shape(), "zero-length no-op must preserve shape (native)");
    }

    // ------------------------------------------------------------------------------------------------------------
    // batchnorm: oneDNN 3.x normalization primitives take separate DNNL_ARG_SCALE/DNNL_ARG_SHIFT, not one combined
    // DNNL_ARG_WEIGHTS buffer.
    // ------------------------------------------------------------------------------------------------------------

    private static INDArray batchNormWithGammaBeta(boolean helpers, INDArray x, INDArray mean, INDArray variance,
                                                    INDArray gamma, INDArray beta, double epsilon, int axis) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable meanVar = sd.constant("mean", mean);
            SDVariable varVar = sd.constant("variance", variance);
            SDVariable gammaVar = sd.constant("gamma", gamma);
            SDVariable betaVar = sd.constant("beta", beta);
            sd.nn().batchNorm("out", xVar, meanVar, varVar, gammaVar, betaVar, epsilon, axis);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    @Test
    void batchNormWithGammaAndBetaMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        INDArray x = Nd4j.create(seqFloats(24, -1.5f, 0.11f), new long[]{1, 2, 3, 4});
        INDArray mean = Nd4j.createFromArray(0.2f, -0.1f);
        INDArray variance = Nd4j.createFromArray(0.8f, 1.1f);
        INDArray gamma = Nd4j.createFromArray(1.2f, 0.9f);
        INDArray beta = Nd4j.createFromArray(-0.2f, 0.4f);

        INDArray helperOut = batchNormWithGammaBeta(true, x, mean, variance, gamma, beta, 0.003, 1);
        INDArray nativeOut = batchNormWithGammaBeta(false, x, mean, variance, gamma, beta, 0.003, 1);

        assertParity(nativeOut, helperOut, "batchnorm gamma+beta");
    }

    private static INDArray batchNormNoWeights(boolean helpers, INDArray x, INDArray mean, INDArray variance,
                                                double epsilon, int axis) {
        return withHelpers(helpers, () -> {
            INDArray out = Nd4j.create(x.dataType(), x.shape());
            Nd4j.exec(DynamicCustomOp.builder("batchnorm")
                    .addInputs(x, mean, variance)
                    .addIntegerArguments(0, 0, axis)
                    .addFloatingPointArguments(epsilon)
                    .addOutputs(out)
                    .build());
            return out.dup();
        });
    }

    /** Regression safety for the untouched {@code weights == nullptr} branch (no gamma/beta at all). */
    @Test
    void batchNormWithoutGammaOrBetaMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        INDArray x = Nd4j.create(seqFloats(24, -1.5f, 0.11f), new long[]{1, 2, 3, 4});
        INDArray mean = Nd4j.createFromArray(0.2f, -0.1f);
        INDArray variance = Nd4j.createFromArray(0.8f, 1.1f);

        INDArray helperOut = batchNormNoWeights(true, x, mean, variance, 0.003, 1);
        INDArray nativeOut = batchNormNoWeights(false, x, mean, variance, 0.003, 1);

        assertParity(nativeOut, helperOut, "batchnorm no gamma/beta");
    }

    // ------------------------------------------------------------------------------------------------------------
    // batchnorm dtype contract: oneDNN's batch_normalization primitive requires mean/variance/scale/shift buffers
    // to be f32 (per the vendored oneDNN docs for batch_normalization_forward::primitive_desc), even when x/y are
    // BF16 or f16. batchnormMKLDNN/batchnormBpMKLDNN now build FLOAT32 "shadow" temporaries for mean/variance/
    // weights purely for the dnnl::memory bindings, deleted immediately after stream.wait() and before any manual
    // math that must use the original (unconverted) arrays. These cases sweep every admitted dtype x applyScale x
    // applyOffset combination for the forward op, plus a backward dtype sweep with gamma+beta both present (the
    // only combination sd.nn().batchNorm() can express, and the one that exercises the weights/dLdW shadow in
    // addition to the always-active mean/variance shadow).
    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> batchnormDtypeWeightCombos() {
        List<Arguments> out = new ArrayList<>();
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.BFLOAT16, DataType.HALF})
            for (boolean applyScale : new boolean[]{true, false})
                for (boolean applyOffset : new boolean[]{true, false})
                    out.add(Arguments.of(dt, applyScale, applyOffset));
        return out.stream();
    }

    static Stream<Arguments> batchnormBpDtypes() {
        return Stream.of(Arguments.of(DataType.FLOAT), Arguments.of(DataType.BFLOAT16), Arguments.of(DataType.HALF));
    }

    /**
     * {@link #assertParity} uses a tolerance proportional to float32 precision (0.1% relative), which is tighter
     * than BF16's own storage precision (~8-bit mantissa, ~0.4% relative) and tighter than the cancellation error
     * HALF can accumulate through the normalization formula. Comparing BF16/HALF helper output against BF16/HALF
     * generic output with float32-grade tolerance risks failing on rounding differences that have nothing to do
     * with the oneDNN f32-shadow fix under test here. Tolerate each dtype's own storage precision instead.
     */
    private static void assertParityForDtype(INDArray expectedGeneric, INDArray actualHelper, DataType dt,
                                               String what) {
        assertArrayEquals(expectedGeneric.shape(), actualHelper.shape(), what + ": shape mismatch");
        float[] expected = expectedGeneric.toFloatVector();
        float[] actual = actualHelper.toFloatVector();
        assertEquals(expected.length, actual.length, what + ": length mismatch");
        float relTol = dt == DataType.BFLOAT16 ? 3e-2f : dt == DataType.HALF ? 4e-3f : 1e-3f;
        float absTol = dt == DataType.BFLOAT16 ? 3e-2f : dt == DataType.HALF ? 4e-3f : 1e-4f;
        for (int i = 0; i < expected.length; i++) {
            float tol = Math.max(absTol, Math.abs(expected[i]) * relTol);
            assertEquals(expected[i], actual[i], tol, what + " @ flat index " + i);
        }
    }

    private static INDArray batchNormDtype(boolean helpers, DataType dt, boolean applyScale, boolean applyOffset,
                                             INDArray xF, INDArray meanF, INDArray varF, INDArray gammaF,
                                             INDArray betaF, double epsilon, int axis) {
        return withHelpers(helpers, () -> {
            INDArray x = xF.castTo(dt);
            INDArray mean = meanF.castTo(dt);
            INDArray variance = varF.castTo(dt);
            INDArray out = Nd4j.create(dt, x.shape());
            List<INDArray> inputs = new ArrayList<>();
            inputs.add(x);
            inputs.add(mean);
            inputs.add(variance);
            if (applyScale) inputs.add(gammaF.castTo(dt));
            if (applyOffset) inputs.add(betaF.castTo(dt));
            Nd4j.exec(DynamicCustomOp.builder("batchnorm")
                    .addInputs(inputs.toArray(new INDArray[0]))
                    .addIntegerArguments(applyScale ? 1 : 0, applyOffset ? 1 : 0, axis)
                    .addFloatingPointArguments(epsilon)
                    .addOutputs(out)
                    .build());
            return out.dup();
        });
    }

    @ParameterizedTest(name = "dtype={0} applyScale={1} applyOffset={2}")
    @MethodSource("batchnormDtypeWeightCombos")
    void batchNormDtypeAndWeightCombosMatchGeneric(DataType dt, boolean applyScale, boolean applyOffset) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        // isSupportedBatchnormType() (platform/mkldnn/batchnorm.cpp) gates BF16/HALF admission on the runtime CPU
        // ISA (dnnl_get_effective_cpu_isa()). No separate ISA gate is needed in this test: when the ISA doesn't
        // support a dtype, PLATFORM_CHECK rejects it and both helpers=true/false runs fall through to the
        // identical generic op body, so the parity assertion below trivially holds either way; when the ISA does
        // support it, the now-fixed oneDNN f32-shadow path must match the generic op exactly, as asserted below.

        INDArray xF = Nd4j.create(seqFloats(24, -1.5f, 0.11f), new long[]{1, 2, 3, 4});
        INDArray meanF = Nd4j.createFromArray(0.2f, -0.1f);
        INDArray varF = Nd4j.createFromArray(0.8f, 1.1f);
        INDArray gammaF = Nd4j.createFromArray(1.2f, 0.9f);
        INDArray betaF = Nd4j.createFromArray(-0.2f, 0.4f);

        INDArray helperOut =
                batchNormDtype(true, dt, applyScale, applyOffset, xF, meanF, varF, gammaF, betaF, 0.003, 1);
        INDArray nativeOut =
                batchNormDtype(false, dt, applyScale, applyOffset, xF, meanF, varF, gammaF, betaF, 0.003, 1);

        assertParityForDtype(nativeOut, helperOut, dt,
                "batchnorm dtype=" + dt + " applyScale=" + applyScale + " applyOffset=" + applyOffset);
    }

    private static INDArray[] batchNormBpDtype(boolean helpers, DataType dt, INDArray xF, INDArray meanF,
                                                 INDArray varF, INDArray gammaF, INDArray betaF, double epsilon,
                                                 int axis) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", xF.castTo(dt));
            SDVariable meanVar = sd.var("mean", meanF.castTo(dt));
            SDVariable varVar = sd.var("variance", varF.castTo(dt));
            SDVariable gammaVar = sd.var("gamma", gammaF.castTo(dt));
            SDVariable betaVar = sd.var("beta", betaF.castTo(dt));
            String[] inputNames = {"x", "mean", "variance", "gamma", "beta"};
            INDArray[] inputsBefore = new INDArray[inputNames.length];
            for (int i = 0; i < inputNames.length; i++) {
                inputsBefore[i] = sd.getVariable(inputNames[i]).getArr().dup();
            }
            SDVariable out = sd.nn().batchNorm(xVar, meanVar, varVar, gammaVar, betaVar, epsilon, axis);
            sd.sum("loss", out);
            sd.setLossVariables("loss");
            Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x", "gamma", "beta");
            // batchnorm_bp must leave its inputs untouched. The oneDNN helper used to build its
            // temporaries as NDArray copy-constructor views of x/mean/variance and wrote through them.
            for (int i = 0; i < inputNames.length; i++) {
                assertEquals(inputsBefore[i], sd.getVariable(inputNames[i]).getArr(),
                        "batchnorm_bp helpers=" + helpers + " dtype=" + dt + " modified input " + inputNames[i]);
            }
            return new INDArray[]{grads.get("x").dup(), grads.get("gamma").dup(), grads.get("beta").dup()};
        });
    }

    /**
     * Backward dtype sweep restricted to gamma+beta both present: this is the only combination the
     * sd.nn().batchNorm() convenience wrapper can express (it unconditionally validates gamma AND beta, unlike
     * conv2d's optional bias), and it exercises the full backward fix -- both the always-active mean/variance f32
     * shadow and the weights/dLdW f32 shadow plus the assign()-based downcast of dLdG/dLdB back to the tested
     * dtype. The applyScale=false/applyOffset=false combinations are covered by the forward test above, where
     * {@code weights == nullptr} and the backward fix's weights/dLdW branch is architecturally dead code.
     */
    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("batchnormBpDtypes")
    void batchNormBpDtypeMatchesGenericWithGammaAndBeta(DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        INDArray xF = Nd4j.create(seqFloats(24, -1.5f, 0.11f), new long[]{1, 2, 3, 4});
        INDArray meanF = Nd4j.createFromArray(0.2f, -0.1f);
        INDArray varF = Nd4j.createFromArray(0.8f, 1.1f);
        INDArray gammaF = Nd4j.createFromArray(1.2f, 0.9f);
        INDArray betaF = Nd4j.createFromArray(-0.2f, 0.4f);

        INDArray[] helperGrads = batchNormBpDtype(true, dt, xF, meanF, varF, gammaF, betaF, 0.003, 1);
        INDArray[] nativeGrads = batchNormBpDtype(false, dt, xF, meanF, varF, gammaF, betaF, 0.003, 1);

        assertParityForDtype(nativeGrads[0], helperGrads[0], dt, "batchnorm_bp dtype=" + dt + " dLdX");
        assertParityForDtype(nativeGrads[1], helperGrads[1], dt, "batchnorm_bp dtype=" + dt + " dLdGamma");
        assertParityForDtype(nativeGrads[2], helperGrads[2], dt, "batchnorm_bp dtype=" + dt + " dLdBeta");
    }
}
