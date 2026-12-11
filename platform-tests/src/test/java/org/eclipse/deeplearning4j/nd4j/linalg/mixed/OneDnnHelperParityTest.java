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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.ContractionUlp;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.FoldMagnitude;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.FoldUlp;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.TranscendentalUlp;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.VendorEdgeContract;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.Divisor;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Pow;
import org.nd4j.linalg.api.ops.impl.transforms.floating.RSqrt;
import org.nd4j.linalg.api.ops.impl.transforms.same.Abs;
import org.nd4j.linalg.api.ops.impl.transforms.same.Negative;
import org.nd4j.linalg.api.ops.impl.transforms.same.Reciprocal;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.IntUnaryOperator;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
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

    /**
     * Bit-exact (canonical bits: NaN equals NaN, signed zeros differ): once admitted, the helper reproduces native's
     * result (ADR-0184 decision 5). A vendor contraction is held to {@link #assertWithinContraction}.
     */
    private static void assertParity(INDArray expectedGeneric, INDArray actualHelper, String what) {
        KernelCatalogComparison.assertBitExact(what, expectedGeneric, actualHelper);
    }

    private static INDArray absoluteDouble(INDArray arr) {
        return Transforms.abs(arr.castTo(DataType.DOUBLE), true);
    }

    /**
     * A vendor contraction's summation order is not exposed by the API, so it is held to the contraction envelope
     * ({@link MatmulContractionBound}, ADR-0184 decision 5) instead of to native's fold: {@code magnitude} is
     * {@code sum |x||w| (+ |bias|)} per element and {@code products} bounds the terms one element accumulates.
     * Shape and dtype stay exact and NaN and infinity must agree exactly.
     */
    private static void assertWithinContraction(INDArray expectedGeneric, INDArray actualHelper, INDArray magnitude,
                                                 long products, String what) {
        assertArrayEquals(expectedGeneric.shape(), actualHelper.shape(), what + ": shape mismatch");
        assertEquals(expectedGeneric.dataType(), actualHelper.dataType(), what + ": dtype mismatch");
        MatmulContractionBound.assertWithin(what, expectedGeneric, actualHelper,
                MatmulContractionBound.boundFromMagnitude(magnitude, products,
                        MatmulContractionBound.unitRoundoff(expectedGeneric.dataType())));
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

        // |x|, |w| and |bias| through the same graph with helpers off: sum |x||w| + |bias| per output element.
        INDArray magnitude = conv2d(false, absoluteDouble(x), absoluteDouble(w), absoluteDouble(bias), dataFormat,
                weightsFormat, kH, kW, sH, sW, pH, pW, dH, dW);
        assertWithinContraction(nativeOut, helperOut, magnitude, iC * kH * kW + 1,
                "conv2d VALID " + dataFormat + "/" + weightsFormat);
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
    // batchnorm dtype contract: the oneDNN batchnorm row (onednnPrimitives.cpp's OneDnnBatchNormPrimitive) computes
    // in the operands' own type T, as native does: the variance + epsilon step through native's own definition
    // (batchnorm_scale.h), then separate oneDNN sqrt / div / mul / sub / mul / add primitives, each stored in T. No
    // parameter is widened to FLOAT32. These cases sweep every dtype x applyScale x applyOffset combination for the
    // forward op (gamma and beta independently: the call's affine_terms names which one a three-parameter call
    // carries), plus a backward dtype sweep with gamma+beta both present (the only combination sd.nn().batchNorm()
    // can express).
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

        assertParity(nativeOut, helperOut,
                "batchnorm dtype=" + dt + " applyScale=" + applyScale + " applyOffset=" + applyOffset);
    }

    // ------------------------------------------------------------------------------------------------------------
    // batchnorm as native's own seven roundings (ADR-0184 decision 5; precedent 4f37d0ad's native prologue plus an
    // unfusable vendor graph). dnnl::batch_normalization_forward scaled by one division gamma / sqrt(v + eps) and the
    // realized jit_uni_tbb kernel ended in an fma, a 1-ulp difference on the distinct-gamma [2,8] replay. The row now
    // runs t1 = round_T(round_d(v + eps)) natively (native adds the DOUBLE epsilon before rounding to T; oneDNN
    // computes nothing in double) and every other step as its own oneDNN primitive in T, so the result is native's
    // bit for bit on every layout, every C % simd_w and every ISA. Each call must delegate exactly where this host
    // computes the type (OneDnnIsa.computes; oneDNN has no DOUBLE row) and match native to the bit.
    //
    // The epsilons: a double one (1e-5, not representable in any of the three types); the FLOAT counterexample
    // 2^-24 + 2^-50 against a variance of 1 (native rounds 1 + eps up to 1 + 2^-23, a FLOAT32 epsilon would tie to
    // 1.0f); its agreeing control 2^-24 + 2^-60 (native's own double sum already ties); the HALF midpoint
    // 2^-11 + 2^-30 and exact tie 2^-11, and the BFLOAT16 midpoint 2^-8 + 2^-30, each against a variance of 1.
    // gamma and beta are independent (applyScale / applyOffset): every epsilon runs with both, and the double one
    // and the counterexample also run with gamma only, beta only and neither (the call's affine_terms says which).
    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> composedBatchnormCases() {
        Object[][] epsilons = {
                {"1e-5", 1e-5, true},
                {"2^-24+2^-50", Math.scalb(1.0, -24) + Math.scalb(1.0, -50), true},
                {"2^-24+2^-60", Math.scalb(1.0, -24) + Math.scalb(1.0, -60), false},
                {"2^-11+2^-30", Math.scalb(1.0, -11) + Math.scalb(1.0, -30), false},
                {"2^-11", Math.scalb(1.0, -11), false},
                {"2^-8+2^-30", Math.scalb(1.0, -8) + Math.scalb(1.0, -30), false}};
        List<Arguments> out = new ArrayList<>();
        for (String layout : new String[]{"nc", "nchw", "nhwc"})
            for (int channels : new int[]{7, 8, 16})
                for (DataType dt : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE})
                    for (Object[] eps : epsilons) {
                        out.add(Arguments.of(layout, channels, dt, eps[0], eps[1], true, true));
                        if ((Boolean) eps[2]) {
                            out.add(Arguments.of(layout, channels, dt, eps[0], eps[1], true, false));
                            out.add(Arguments.of(layout, channels, dt, eps[0], eps[1], false, true));
                            out.add(Arguments.of(layout, channels, dt, eps[0], eps[1], false, false));
                        }
                    }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} C={1} {2} eps={3} gamma={5} beta={6}")
    @MethodSource("composedBatchnormCases")
    void composedBatchnormIsNativeBitExact(String layout, int channels, DataType dt, String epsName, double epsilon,
                                           boolean applyScale, boolean applyOffset) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        long[] shape;
        int axis;
        switch (layout) {
            case "nc":
                shape = new long[]{5, channels};
                axis = 1;
                break;
            case "nchw":
                shape = new long[]{2, channels, 3, 2};
                axis = 1;
                break;
            default:
                shape = new long[]{2, 3, 2, channels};
                axis = 3;
                break;
        }
        int length = (int) Arrays.stream(shape).reduce(1L, (a, b) -> a * b);
        INDArray xF = Nd4j.create(seqFloats(length, -1.5f, 0.11f), shape);
        float[] mean = new float[channels];
        float[] variance = new float[channels];
        float[] gamma = new float[channels];
        float[] beta = new float[channels];
        for (int c = 0; c < channels; c++) {
            mean[c] = 0.2f - 0.07f * c;
            // Even channels hold the variance of 1 the epsilon edge cases are built against.
            variance[c] = c % 2 == 0 ? 1.0f : 0.5f + 0.13f * c;
            gamma[c] = 1.2f - 0.05f * c;
            beta[c] = -0.2f + 0.09f * c;
        }
        INDArray meanF = Nd4j.createFromArray(mean);
        INDArray varF = Nd4j.createFromArray(variance);
        INDArray gammaF = Nd4j.createFromArray(gamma);
        INDArray betaF = Nd4j.createFromArray(beta);

        String what = "batchnorm " + layout + " C=" + channels + " " + dt + " eps=" + epsName + " gamma="
                + applyScale + " beta=" + applyOffset;
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("batchnorm", () -> helperOut[0] = batchNormDtype(true, dt, applyScale, applyOffset,
                xF, meanF, varF, gammaF, betaF, epsilon, axis));
        INDArray nativeOut = batchNormDtype(false, dt, applyScale, applyOffset, xF, meanF, varF, gammaF, betaF,
                epsilon, axis);
        boolean admitted = dt != DataType.DOUBLE && OneDnnIsa.computes(dt);
        assertEquals(admitted, ran, what + (admitted
                ? ": the oneDNN batchnorm row declined a call this host computes"
                : ": a oneDNN batchnorm helper ran a type this host does not compute"));
        assertParity(nativeOut, helperOut[0], what);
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

        assertParity(nativeGrads[0], helperGrads[0], "batchnorm_bp dtype=" + dt + " dLdX");
        assertParity(nativeGrads[1], helperGrads[1], "batchnorm_bp dtype=" + dt + " dLdGamma");
        assertParity(nativeGrads[2], helperGrads[2], "batchnorm_bp dtype=" + dt + " dLdBeta");
    }

    // ------------------------------------------------------------------------------------------------------------
    // Helpers that read the central KernelSpec contracts (EagerDispatch describeEager*Contract) instead of decoding
    // their own iArgs/tArgs/bArgs: layer_norm, softmax, softmax_bp, batchnorm, xw_plus_b and flash_attention.
    // Each case covers an argument form the contract decodes (negative axes, explicit vs default axes, optional
    // bias, transposed weights) so a decode divergence between the contract and the native op shows up as a parity
    // failure here.
    // ------------------------------------------------------------------------------------------------------------

    private static int elements(long[] shape) {
        long n = 1;
        for (long d : shape) n *= d;
        return (int) n;
    }

    private static INDArray execOp(boolean helpers, String op, INDArray[] inputs, long[] iArgs, boolean[] bArgs,
                                   Double[] tArgs, long[] outShape) {
        return withHelpers(helpers, () -> {
            INDArray out = Nd4j.create(inputs[0].dataType(), outShape);
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(inputs).addOutputs(out);
            if (iArgs.length > 0) builder.addIntegerArguments(iArgs);
            if (bArgs.length > 0) builder.addBooleanArguments(bArgs);
            if (tArgs.length > 0) builder.addFloatingPointArguments(tArgs);
            Nd4j.exec(builder.build());
            return out.dup();
        });
    }

    private static void assertOpParity(String op, INDArray[] inputs, long[] iArgs, boolean[] bArgs, Double[] tArgs,
                                       long[] outShape, String what) {
        INDArray helperOut = execOp(true, op, inputs, iArgs, bArgs, tArgs, outShape);
        INDArray nativeOut = execOp(false, op, inputs, iArgs, bArgs, tArgs, outShape);
        // The vendor op runs as itself: its declared edges (VendorEdgeContract), at the call's own clamp bounds or
        // alpha, are set aside, the rest is bit-exact.
        assertParity(nativeOut,
                KernelCatalogComparison.withDeclaredVendorEdges(ONEDNN_DEVICE, op, what, inputs,
                        VendorEdgeContract.CallParams.ofDeclarableOp(op, inputs[0].dataType(), tArgs, inputs),
                        nativeOut, helperOut, null),
                what);
    }

    /**
     * {@link #assertOpParity} for a vendor contraction (matmul, xw_plus_b): native's result within its
     * summation-order envelope; the magnitude is the same op over the absolute operands in DOUBLE.
     */
    private static void assertContractionOpParity(String op, INDArray[] inputs, long[] iArgs, long[] outShape,
                                                  long products, String what) {
        INDArray helperOut = execOp(true, op, inputs, iArgs, new boolean[0], new Double[0], outShape);
        INDArray nativeOut = execOp(false, op, inputs, iArgs, new boolean[0], new Double[0], outShape);
        INDArray[] absolute = new INDArray[inputs.length];
        for (int i = 0; i < inputs.length; i++) absolute[i] = absoluteDouble(inputs[i]);
        INDArray magnitude = execOp(false, op, absolute, iArgs, new boolean[0], new Double[0], outShape);
        assertWithinContraction(nativeOut, helperOut, magnitude, products, what);
    }

    /** The inventory's engine of the oneDNN eager helpers: the CONTRACTION_HELPER_ENGINE alias of the "oneDNN" device. */
    private static String oneDnnFoldEngine() {
        String engine = ContractionUlp.helperEngine("oneDNN", ContractionUlp.inventoryReport());
        assertNotNull(engine, "the catalog inventory carries no CONTRACTION_HELPER_ENGINE alias for oneDNN");
        return engine;
    }

    /** The softmax axis an iArg list names on a rank-{@code rank} operand: the last axis when none is given. */
    private static int softmaxAxis(int rank, long[] axis) {
        if (axis.length == 0) return rank - 1;
        return (int) (axis[0] < 0 ? axis[0] + rank : axis[0]);
    }

    /** The permutation that moves {@code axis} last, keeping the other axes in order. */
    private static long[] axisLast(int rank, int axis) {
        long[] toLast = new long[rank];
        for (int d = 0, j = 0; d < rank; d++) if (d != axis) toLast[j++] = d;
        toLast[rank - 1] = axis;
        return toLast;
    }

    private static long[] inverse(long[] permutation) {
        long[] back = new long[permutation.length];
        for (int d = 0; d < permutation.length; d++) back[(int) permutation[d]] = d;
        return back;
    }

    /** The DeviceProfile::engine string the catalog's COVERAGE_DELEGATION_ULP lines name the oneDNN helper by. */
    private static final String ONEDNN_DEVICE = "oneDNN";

    /**
     * The oneDNN softmax primitive is a SOFTMAX fold the vendor orders itself (FoldUlpBounds.h: an eager helper's
     * fold order is VENDOR) whose exponential is oneDNN's own jit eltwise exp (jit_uni_softmax.cpp builds
     * jit_uni_eltwise_injector alg_kind::eltwise_exp). It is held to the fold envelope at the axis length with
     * M = |softmax| plus the softmax row's declared ONEDNN_ELTWISE leaf share (TranscendentalUlpBounds.h, the
     * catalog's COVERAGE_DELEGATION_ULP line). That share is the vendor-transcendental class of ADR-0179 and the
     * PROPOSED part of ADR-0196: a declared bound until the user rules on that class.
     */
    private static void assertSoftmaxFoldParity(INDArray nativeOut, INDArray helperOut, int foldLength, String what) {
        KernelCatalogComparison.assertVendorFoldMatchesNative(oneDnnFoldEngine(), ONEDNN_DEVICE, "softmax",
                FoldUlp.Family.SOFTMAX, what, nativeOut, helperOut, FoldMagnitude.magnitudeOfResult(nativeOut),
                foldLength, 0.0);
    }

    static Stream<Arguments> softmaxAxes() {
        return Stream.of(Arguments.of(new long[]{3, 5}, new long[]{}),
                Arguments.of(new long[]{3, 5}, new long[]{1}),
                Arguments.of(new long[]{3, 5}, new long[]{-1}),
                Arguments.of(new long[]{3, 5}, new long[]{0}),
                Arguments.of(new long[]{2, 3, 2, 2}, new long[]{1}),
                Arguments.of(new long[]{2, 3, 2, 2}, new long[]{-3}));
    }

    @ParameterizedTest(name = "shape={0} axis={1}")
    @MethodSource("softmaxAxes")
    void softmaxContractAxisMatchesGeneric(long[] shape, long[] axis) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(elements(shape), -2.0f, 0.17f), shape);
        INDArray helperOut = execOp(true, "softmax", new INDArray[]{x}, axis, new boolean[0], new Double[0], shape);
        INDArray nativeOut = execOp(false, "softmax", new INDArray[]{x}, axis, new boolean[0], new Double[0], shape);
        assertSoftmaxFoldParity(nativeOut, helperOut, (int) shape[softmaxAxis(shape.length, axis)],
                "softmax axis=" + Arrays.toString(axis));
    }

    @ParameterizedTest(name = "shape={0} axis={1}")
    @MethodSource("softmaxAxes")
    void softmaxBpContractAxisMatchesGeneric(long[] shape, long[] axis) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        int n = elements(shape);
        INDArray x = Nd4j.create(seqFloats(n, -2.0f, 0.17f), shape);
        INDArray gradO = Nd4j.create(seqFloats(n, 0.9f, -0.05f), shape);
        INDArray softmaxOut = execOp(false, "softmax", new INDArray[]{x}, axis, new boolean[0], new Double[0], shape);
        INDArray[] inputs = {x, gradO, softmaxOut};
        INDArray helperOut = execOp(true, "softmax_bp", inputs, axis, new boolean[0], new Double[0], shape);
        INDArray nativeOut = execOp(false, "softmax_bp", inputs, axis, new boolean[0], new Double[0], shape);
        // SOFTMAX_BP's M (FoldMagnitude.softmaxBackward) folds over the last axis, so the softmax axis is moved
        // last for it and the magnitude moved back.
        int softmaxAxis = softmaxAxis(shape.length, axis);
        long[] toLast = axisLast(shape.length, softmaxAxis);
        INDArray magnitude = FoldMagnitude.softmaxBackward(softmaxOut.permute(toLast), gradO.permute(toLast))
                .permute(inverse(toLast));
        KernelCatalogComparison.assertFoldMatchesNative(oneDnnFoldEngine(), FoldUlp.Family.SOFTMAX_BP,
                "softmax_bp axis=" + Arrays.toString(axis), nativeOut, helperOut, magnitude, shape[softmaxAxis], 0.0);
    }

    static Stream<Arguments> softmaxFlushBandCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"softmax", "log_softmax"})
            for (int axis : new int[]{1, 0})
                for (boolean inPlace : new boolean[]{false, true})
                    out.add(Arguments.of(op, axis, inPlace));
        return out.stream();
    }

    /**
     * oneDNN's softmax evaluates exp with its jit exp, which flushes a shift below -86.989 to 0 (2^(n-1) built in the
     * exponent field), and picks its own convention for a non-finite element; native's row contract
     * (softmaxnumerics::boundedRow, RowSoftmaxTemplates.h) bounds the exponential at sd_exp's domain edge. Every row
     * here is outside oneDNN's unflushed range -- a spread of 110, a -inf element, a spread of 90, and the two rows in
     * the gap between oneDNN's flush (-86.989) and native's |shift| > 88 domain edge: spread 87 (oneDNN gives 0,
     * native e^-87 / sum, a normal float) and spread 86.5 -- so the oneDNN row's fix-up (rows oneDnnSoftmaxRowTrusted
     * rejects, recomputed by boundedRow, VendorNativeFixup.h fixupRowsAliasSafe) owns every row and the result is
     * native's bit for bit, out of place and exactly in place
     * (dot_product_attention's own in-place softmax), along the last axis and along axis 0 (strided rows).
     */
    @ParameterizedTest(name = "{0} axis={1} inPlace={2}")
    @MethodSource("softmaxFlushBandCases")
    void softmaxRowsInTheVendorExpFlushBandMatchNativeExactly(String op, int axis, boolean inPlace) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        float[][] rows = {
                {10f, -77f, -78.5f, -100f, 0f},
                {0f, Float.NEGATIVE_INFINITY, 1f, 2f, -1f},
                {50f, -40f, -37.5f, 0f, 49f},
                {0f, -87f, -1f, -2f, -3f},
                {3f, -83.5f, 1f, 2f, 0f}};
        INDArray byRow = Nd4j.createFromArray(rows);
        // axis 1: each row is a softmax row; axis 0: the same rows as strided columns of [5, 3].
        INDArray x = axis == 1 ? byRow : byRow.transpose().dup('c');
        long[] shape = x.shape();
        String what = op + " axis=" + axis + (inPlace ? " in place" : " out of place");

        INDArray nativeOut = execOp(false, op, new INDArray[]{x}, new long[]{axis}, new boolean[0], new Double[0], shape);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> {
            if (inPlace) {
                INDArray inOut = x.dup('c');
                withHelpers(true, () -> {
                    Nd4j.exec(DynamicCustomOp.builder(op).addInputs(inOut).addOutputs(inOut)
                            .addIntegerArguments(axis).build());
                    return null;
                });
                helperOut[0] = inOut;
            } else {
                helperOut[0] = execOp(true, op, new INDArray[]{x}, new long[]{axis}, new boolean[0], new Double[0],
                        shape);
            }
        });
        assertTrue(ran, what + ": the oneDNN softmax row did not run");
        KernelCatalogComparison.assertBitExact(what + " (every row in the vendor's exp-flush band)", nativeOut,
                helperOut[0]);
    }

    static Stream<Arguments> softmaxInteriorSweepCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"softmax", "log_softmax"})
            for (int length : new int[]{2, 5, 16, 33, 128})
                out.add(Arguments.of(op, length));
        return out.stream();
    }

    /**
     * The interior oneDNN computes itself: every row's spread (min - max) inside oneDnnSoftmaxRowTrusted's unflushed
     * range [-86, 0], so the vendor's own values reach the output wherever the row predicate trusts them. oneDNN's jit
     * exp (and log_softmax's jit log) is NOT native's libm: TranscendentalUlpBounds.h declares ONEDNN_ELTWISE exp at
     * 2 + 4 ULP FLOAT32 (the single-constant ln2f reduction), so the interior is held to the fold envelope plus the
     * row's declared leaf share (assertVendorFoldMatchesNative), not bit-exactness. The rows sweep spreads
     * {0.5, 2, 8, 20, 40, 60, 75, 80, 86} (the reduction error grows with |shift|), each row's shifts spread over the
     * whole range in a scrambled order and offset by 3.25 so the max subtraction is exercised. The largest observed
     * deviation in units of unit * M prints beside the declared figures (MEASURED_ULP), so a declaration can be
     * replaced by a measurement and not a guess (TranscendentalUlpBounds.h).
     */
    @ParameterizedTest(name = "{0} length={1}")
    @MethodSource("softmaxInteriorSweepCases")
    void softmaxInteriorSweepMatchesNativeWithinFoldAndDeclaredExpShare(String op, int length) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        double[] spreads = {0.5, 2, 8, 20, 40, 60, 75, 80, 86};
        float[][] rows = new float[spreads.length][length];
        for (int r = 0; r < spreads.length; r++) {
            for (int j = 0; j < length; j++) {
                // A scrambled permutation of 0 .. length-1 (7919 is prime, so j -> 7919 j mod length is a bijection
                // whenever length is not a multiple of it), scaled onto [-spread, 0]: the row's max is exactly 0 + 3.25.
                int position = (int) ((7919L * j) % length);
                double shift = length == 1 ? 0.0 : -spreads[r] * position / (length - 1);
                rows[r][j] = (float) (shift + 3.25);
            }
        }
        INDArray x = Nd4j.createFromArray(rows);
        long[] shape = x.shape();
        String what = op + " length=" + length + " interior sweep";
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] =
                execOp(true, op, new INDArray[]{x}, new long[]{1}, new boolean[0], new Double[0], shape));
        assertTrue(ran, what + ": the oneDNN softmax row did not run");
        INDArray nativeOut = execOp(false, op, new INDArray[]{x}, new long[]{1}, new boolean[0], new Double[0], shape);

        boolean logarithmic = op.equals("log_softmax");
        FoldUlp.Family family = logarithmic ? FoldUlp.Family.LOG_SOFTMAX : FoldUlp.Family.SOFTMAX;
        INDArray magnitude = logarithmic ? FoldMagnitude.onePlusMagnitudeOfResult(nativeOut)
                : FoldMagnitude.magnitudeOfResult(nativeOut);
        double unit = ContractionUlp.unit(DataType.FLOAT);
        double[] e = nativeOut.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] a = helperOut[0].castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] m = magnitude.dup('c').data().asDouble();
        double measured = 0.0;
        for (int i = 0; i < e.length; i++) {
            if (m[i] > 0.0) measured = Math.max(measured, Math.abs(e[i] - a[i]) / (unit * m[i]));
        }
        System.out.println("MEASURED_ULP oneDNN " + op + " length=" + length + ": observed " + measured
                + " unit*M, declared fold ceiling " + FoldUlp.ceilingUlp(family, DataType.FLOAT, length, 0.0)
                + " + leaf share " + KernelCatalogComparison.delegationUlpBound(ONEDNN_DEVICE, op));
        KernelCatalogComparison.assertVendorFoldMatchesNative(oneDnnFoldEngine(), ONEDNN_DEVICE, op, family, what,
                nativeOut, helperOut[0], magnitude, length, 0.0);
    }

    /**
     * Witness for oneDNN's jit log leaf inside log_softmax (log_compute_vector_fwd, oneDNN 3.8.1
     * jit_uni_eltwise_injector.cpp:979-1170). The injector takes the BIASED exponent E and folds -127 ln2 into its 32
     * log(r_i) entries (log_predefined_values, :2737-2833). Those entries are floats near -88, spaced 2^-17, so each one
     * carries up to 2^-18 = 32 * 2^-23 of ABSOLUTE rounding error. pres = E * ln2f + entry cancels the -88 back down to
     * |log r_i| <= 0.42 but does not recover that error, and E * |ln2f - ln2| adds at most 254 * 1.9047e-9 = 4.06 * 2^-23.
     * Entry 9 (r = 0.875) gives -87.8961639404296875 + 127 * ln2f = 0.1335282326 where -log(0.875) = 0.1335313926.
     * That is -3.160e-6, the vendor-native gap at the sweep's x = {3.25, 1.25}. Near log(x) = 0 no relative ULP figure
     * holds this (log(1 + 2^-23) comes out near -1.3e-6), so the relative ONEDNN_ELTWISE LOG default
     * (kTranscendentalUlpWide) does not bound it. Each row {3.25, 3.25 + t} puts the vendor's sum S = 1 + e^t in one of
     * the 32 table intervals of [1, 2). The vendor softmax of the same row returns fl(1 / S_v), built from the same exp
     * and the same sum, so vendor log_softmax[0] - log(softmax[0]) is the log leaf's own error, within the division's
     * half ULP. It prints per interval and as a maximum (ONEDNN_LOG_LEAF_ABS_MAX, in units of 2^-23 at M = 1) next
     * to the deviation from the fp64 truth -log1p(e^t) and native's. The declaration itself belongs to
     * TranscendentalUlpBounds.h.
     */
    @Test
    void logSoftmaxLogLeafCarriesTheInjectorTableAbsoluteError() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        final int intervals = 32;
        float[][] rows = new float[intervals][2];
        for (int k = 0; k < intervals; k++) {
            rows[k][0] = 3.25f;
            rows[k][1] = (float) (3.25 + Math.log((k + 0.5) / intervals));
        }
        INDArray x = Nd4j.createFromArray(rows);
        long[] shape = x.shape();
        INDArray[] logOut = new INDArray[1];
        INDArray[] softOut = new INDArray[1];
        assertTrue(helperRan("log_softmax", () -> logOut[0] = execOp(true, "log_softmax", new INDArray[]{x},
                new long[]{1}, new boolean[0], new Double[0], shape)), "the oneDNN log_softmax row did not run");
        assertTrue(helperRan("softmax", () -> softOut[0] = execOp(true, "softmax", new INDArray[]{x},
                new long[]{1}, new boolean[0], new Double[0], shape)), "the oneDNN softmax row did not run");
        INDArray nativeLog = execOp(false, "log_softmax", new INDArray[]{x}, new long[]{1}, new boolean[0],
                new Double[0], shape);
        double unit = ContractionUlp.unit(DataType.FLOAT);
        double[] vendorLog = logOut[0].castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] vendorSoft = softOut[0].castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] nativeOut = nativeLog.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double worstLeaf = 0.0;
        double worstVendor = 0.0;
        double worstNative = 0.0;
        for (int k = 0; k < intervals; k++) {
            // Element 0 is the row max, so its log_softmax is -log(S) itself.
            double t = (double) rows[k][1] - (double) rows[k][0];
            double truth = -Math.log1p(Math.exp(t));
            double leaf = (vendorLog[2 * k] - Math.log(vendorSoft[2 * k])) / unit;
            double vendorFromTruth = (vendorLog[2 * k] - truth) / unit;
            double nativeFromTruth = (nativeOut[2 * k] - truth) / unit;
            worstLeaf = Math.max(worstLeaf, Math.abs(leaf));
            worstVendor = Math.max(worstVendor, Math.abs(vendorFromTruth));
            worstNative = Math.max(worstNative, Math.abs(nativeFromTruth));
            System.out.println("ONEDNN_LOG_LEAF interval=" + k + " S=" + (1.0 + Math.exp(t)) + " leaf=" + leaf
                    + " vendorFromTruth=" + vendorFromTruth + " nativeFromTruth=" + nativeFromTruth
                    + " (units of 2^-23)");
        }
        System.out.println("ONEDNN_LOG_LEAF_ABS_MAX " + worstLeaf + " (vendor from truth " + worstVendor
                + ", native from truth " + worstNative + ") units of 2^-23; static table fact <= 2^-18 + 254 * "
                + "|ln2f - ln2| = 36.1");
    }

    static Stream<Arguments> softmaxViewForms() {
        // {view kind, axis}: an offset row-slice is dense with a nonzero offset; a column-slice is also strided.
        return Stream.of(Arguments.of("offsetRows", new long[]{1}), Arguments.of("offsetRows", new long[]{0}),
                Arguments.of("stridedColumns", new long[]{1}), Arguments.of("stridedColumns", new long[]{0}));
    }

    private static INDArray softmaxView(String kind, INDArray base) {
        return "offsetRows".equals(kind)
                ? base.get(NDArrayIndex.interval(2, 5), NDArrayIndex.all())
                : base.get(NDArrayIndex.all(), NDArrayIndex.interval(1, 6));
    }

    // oneDNN binds a view's already-offset buffer with the layout's strides, so offset and strided views must be
    // admitted and match the generic op for both the input and the output.
    @ParameterizedTest(name = "view={0} axis={1}")
    @MethodSource("softmaxViewForms")
    void softmaxOnViewsMatchesGeneric(String kind, long[] axis) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        long[] baseShape = "offsetRows".equals(kind) ? new long[]{6, 5} : new long[]{3, 8};
        INDArray xBase = Nd4j.create(seqFloats(elements(baseShape), -2.0f, 0.17f), baseShape);
        INDArray[] results = new INDArray[2];
        for (int pass = 0; pass < 2; pass++) {
            boolean helpers = pass == 0;
            results[pass] = withHelpers(helpers, () -> {
                INDArray x = softmaxView(kind, xBase);
                INDArray zBase = Nd4j.valueArrayOf(baseShape, -7.0f);
                INDArray z = softmaxView(kind, zBase);
                DynamicCustomOp.DynamicCustomOpsBuilder builder =
                        DynamicCustomOp.builder("softmax").addInputs(x).addOutputs(z);
                if (axis.length > 0) builder.addIntegerArguments(axis);
                Nd4j.exec(builder.build());
                return zBase.dup();
            });
        }
        // Comparing the whole base buffer also checks that nothing outside the output view was written: M is zero
        // there, so those elements stay exact, and |softmax| inside the view.
        INDArray magnitude = Nd4j.zeros(DataType.DOUBLE, baseShape);
        softmaxView(kind, magnitude).assign(FoldMagnitude.magnitudeOfResult(softmaxView(kind, results[1])));
        long[] viewShape = softmaxView(kind, xBase).shape();
        KernelCatalogComparison.assertFoldMatchesNative(oneDnnFoldEngine(), FoldUlp.Family.SOFTMAX,
                "softmax view=" + kind + " axis=" + Arrays.toString(axis), results[1], results[0], magnitude,
                viewShape[softmaxAxis(viewShape.length, axis)], 0.0);
    }

    static Stream<Arguments> layerNormForms() {
        // {axis iArgs, withBias}; channel-last (bArg 0 false) so the gain/bias axis is the normalized last axis.
        return Stream.of(Arguments.of(new long[]{2}, true), Arguments.of(new long[]{-1}, true),
                Arguments.of(new long[]{2}, false), Arguments.of(new long[]{-1}, false));
    }

    @ParameterizedTest(name = "axis={0} bias={1}")
    @MethodSource("layerNormForms")
    void layerNormContractMatchesGeneric(long[] axis, boolean withBias) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        long[] shape = {2, 3, 4};
        INDArray x = Nd4j.create(seqFloats(24, -1.3f, 0.13f), shape);
        INDArray gain = Nd4j.createFromArray(1.1f, 0.8f, 1.3f, 0.95f);
        INDArray bias = Nd4j.createFromArray(0.1f, -0.2f, 0.05f, 0.3f);
        INDArray[] inputs = withBias ? new INDArray[]{x, gain, bias} : new INDArray[]{x, gain};
        assertOpParity("layer_norm", inputs, axis, new boolean[]{false}, new Double[0], shape,
                "layer_norm axis=" + Arrays.toString(axis) + " bias=" + withBias);
    }

    /** batchnorm with a negative feature axis: the pre-contract CHECK compared the raw -1 and declined it. */
    @Test
    void batchNormNegativeFeatureAxisMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(24, -1.5f, 0.11f), new long[]{6, 4});
        INDArray mean = Nd4j.createFromArray(0.2f, -0.1f, 0.05f, 0.3f);
        INDArray variance = Nd4j.createFromArray(0.8f, 1.1f, 0.9f, 1.4f);
        INDArray gamma = Nd4j.createFromArray(1.2f, 0.9f, 1.05f, 0.7f);
        INDArray beta = Nd4j.createFromArray(-0.2f, 0.4f, 0.1f, 0.0f);
        INDArray[] inputs = {x, mean, variance, gamma, beta};
        INDArray helperOut = execOp(true, "batchnorm", inputs, new long[]{1, 1, -1}, new boolean[0],
                new Double[]{0.003}, new long[]{6, 4});
        INDArray nativeOut = execOp(false, "batchnorm", inputs, new long[]{1, 1, -1}, new boolean[0],
                new Double[]{0.003}, new long[]{6, 4});
        // The oneDNN batchnorm row evaluates native's own roundings (native t1, then one oneDNN primitive per step in
        // T), so it owes native's bits; no fold bound applies (ADR-0184 decision 5).
        assertParity(nativeOut, helperOut, "batchnorm axis=-1");
    }

    static Stream<Arguments> xwPlusBForms() {
        // {iArgs, weights shape}: plain [K,N] weights, and bTranspose (iArg 1 == 1) with [N,K] weights.
        return Stream.of(Arguments.of(new long[]{}, new long[]{4, 5}),
                Arguments.of(new long[]{0, 1}, new long[]{5, 4}));
    }

    @ParameterizedTest(name = "iArgs={0} w={1}")
    @MethodSource("xwPlusBForms")
    void xwPlusBContractMatchesGeneric(long[] iArgs, long[] wShape) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -0.7f, 0.09f), new long[]{3, 4});
        INDArray w = Nd4j.create(seqFloats(20, 0.4f, -0.03f), wShape);
        INDArray b = Nd4j.createFromArray(0.1f, -0.1f, 0.2f, 0.0f, 0.05f);
        // Four products per element plus the bias, one more rounded term.
        assertContractionOpParity("xw_plus_b", new INDArray[]{x, w, b}, iArgs, new long[]{3, 5}, 4 + 1,
                "xw_plus_b iArgs=" + Arrays.toString(iArgs));
    }

    static Stream<Arguments> flashAttentionForms() {
        // {shape [B,S,H,D] or [B,S,D], explicit scale (0 = 1/sqrt(D))}; non-causal so the oneDNN graph admits it.
        return Stream.of(Arguments.of(new long[]{1, 4, 2, 8}, 0.0), Arguments.of(new long[]{1, 4, 2, 8}, 0.25),
                Arguments.of(new long[]{2, 5, 8}, 0.0));
    }

    @ParameterizedTest(name = "shape={0} scale={1}")
    @MethodSource("flashAttentionForms")
    void flashAttentionContractMatchesGeneric(long[] shape, double scale) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        int n = elements(shape);
        INDArray q =Nd4j.create(seqFloats(n, -0.6f, 0.019f), shape);
        INDArray k = Nd4j.create(seqFloats(n, 0.5f, -0.013f), shape);
        INDArray v = Nd4j.create(seqFloats(n, -0.2f, 0.011f), shape);
        INDArray[] inputs = {q, k, v};
        INDArray helperOut = execOp(true, "flash_attention", inputs, new long[0], new boolean[]{false},
                new Double[]{scale}, shape);
        INDArray nativeOut = execOp(false, "flash_attention", inputs, new long[0], new boolean[]{false},
                new Double[]{scale}, shape);
        // Attention with helpers on vs off differs only in the fold order of its nested Q.K^T and P.V contractions,
        // held to NumericsPermission.h's not-significant bound (the DerivedDelegationHelperParityTest attention
        // precedent), with every special-value class exact.
        assertArrayEquals(nativeOut.shape(), helperOut.shape(), "flash_attention scale=" + scale + ": shape");
        assertEquals(nativeOut.dataType(), helperOut.dataType(), "flash_attention scale=" + scale + ": dtype");
        KernelCatalogComparison.assertNotSignificant("flash_attention scale=" + scale, nativeOut, helperOut);
    }

    // ------------------------------------------------------------------------------------------------------------
    // ADR-0159: oneDNN ELEMENTWISE/1 (activation), UNARY_MATH and ELEMENTWISE_BINARY/1 ACTIVATION_GRADIENT rows,
    // now served by the composed DelegationBackend table (platform/mkldnn/onednnOps.cpp, onednnPrimitives.cpp)
    // instead of per-op PLATFORM_IMPL files (relu.cpp, relu6.cpp, hardtanh.cpp, lrelu.cpp, square.cpp, sqrt.cpp,
    // abs.cpp, negative.cpp, round.cpp, matmul.cpp -- all deleted). Each case is the same helpers-on vs
    // allowHelpers(false) comparison as the rest of this file: a non-approximate row (RELU/CLAMP/LEAKY_RELU and
    // every UNARY_MATH row) must match bit-exactly, and plain matmul, a vendor contraction, stays inside its
    // contraction envelope.
    // ------------------------------------------------------------------------------------------------------------

    @Test
    void reluMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        assertOpParity("relu", new INDArray[]{x}, new long[0], new boolean[0], new Double[]{0.0}, new long[]{3, 4},
                "relu threshold=0");
    }

    @Test
    void reluBpMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        INDArray gradO = Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4});
        assertOpParity("relu_bp", new INDArray[]{x, gradO}, new long[0], new boolean[0], new Double[0],
                new long[]{3, 4}, "relu_bp");
    }

    @Test
    void relu6MatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 1.0f), new long[]{3, 4});
        assertOpParity("relu6", new INDArray[]{x}, new long[0], new boolean[0], new Double[]{0.0}, new long[]{3, 4},
                "relu6 threshold=0");
    }

    @Test
    void relu6BpMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 1.0f), new long[]{3, 4});
        INDArray gradO = Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4});
        assertOpParity("relu6_bp", new INDArray[]{x, gradO}, new long[0], new boolean[0], new Double[0],
                new long[]{3, 4}, "relu6_bp");
    }

    @Test
    void hardtanhMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -2.0f, 0.37f), new long[]{3, 4});
        assertOpParity("hardtanh", new INDArray[]{x}, new long[0], new boolean[0], new Double[0], new long[]{3, 4},
                "hardtanh");
    }

    @Test
    void hardtanhBpMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -2.0f, 0.37f), new long[]{3, 4});
        INDArray gradO = Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4});
        assertOpParity("hardtanh_bp", new INDArray[]{x, gradO}, new long[0], new boolean[0], new Double[0],
                new long[]{3, 4}, "hardtanh_bp");
    }

    @Test
    void lreluMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        assertOpParity("lrelu", new INDArray[]{x}, new long[0], new boolean[0], new Double[]{0.01}, new long[]{3, 4},
                "lrelu alpha=0.01");
    }

    @Test
    void lreluBpMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        INDArray gradO = Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4});
        assertOpParity("lrelu_bp", new INDArray[]{x, gradO}, new long[0], new boolean[0], new Double[]{0.01},
                new long[]{3, 4}, "lrelu_bp alpha=0.01");
    }

    /**
     * lrelu_bp over negative x, the x == +0 tie and positive x on every wide storage. The vendor's alpha is native's
     * alpha before storage rounding (EpilogueDescriptor.h activationAlpha), and 0.01 is not representable in
     * BFLOAT16 or HALF: the row runs as the vendor op and declares the negative elements' alpha rounding and the
     * x == +0 pick at the call's own alpha (onednnOps.cpp's oneDnnActivationGradientEdges); FLOAT must run on the
     * vendor.
     */
    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("wideEltwiseDtypes")
    void lreluBpNegativeInputWideDtypesMatchGeneric(DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        INDArray gradO = Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4});
        assertDelegatedOpParityForDtype("lrelu_bp", dt, new INDArray[]{x, gradO}, new long[0], new boolean[0],
                new Double[]{0.01}, new long[]{3, 4}, "lrelu_bp negative x alpha=0.01 dtype=" + dt);
    }

    @Test
    void squareMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        assertOpParity("square", new INDArray[]{x}, new long[0], new boolean[0], new Double[0], new long[]{3, 4},
                "square");
    }

    @Test
    void matmulContractMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(20, -0.7f, 0.09f), new long[]{4, 5});
        INDArray y = Nd4j.create(seqFloats(15, 0.4f, -0.03f), new long[]{5, 3});
        assertContractionOpParity("matmul", new INDArray[]{x, y}, new long[0], new long[]{4, 3}, 5, "matmul plain");
    }

    // ------------------------------------------------------------------------------------------------------------
    // ADR-0159 Section 5 item G3: SOFTPLUS (eltwise_soft_relu alpha=1, the SAME primitive LOG_SIGMOID's own
    // eltwise_soft_relu alpha=-1 row already uses) and HARD_SIGMOID (the native eltwise_hardsigmoid algorithm),
    // forward and backward, FLOAT32-only -- the same composed DelegationBackend table as RELU/CLAMP/LEAKY_RELU
    // above. These two FLOAT32-only cases predate the widening below and are kept as-is for a FLOAT32 regression
    // pin independent of dtype sweeps.
    // ------------------------------------------------------------------------------------------------------------

    @Test
    void softplusMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        // The vendor's exp is a few ulp from native's libm: held to the row's declared delegation bound.
        INDArray helperOut = execOp(true, "softplus", new INDArray[]{x}, new long[0], new boolean[0], new Double[0],
                new long[]{3, 4});
        INDArray nativeOut = execOp(false, "softplus", new INDArray[]{x}, new long[0], new boolean[0], new Double[0],
                new long[]{3, 4});
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", "softplus", "softplus", new INDArray[]{x},
                nativeOut, helperOut);
    }

    @Test
    void softplusBpMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        // FLOAT32 regression pin; widenedEltwiseRowsMatchGeneric sweeps softplus_bp over BFLOAT16 and HALF as well.
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        INDArray gradO = Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4});
        // dnnl's eltwise_backward re-evaluates exp itself: held to the row's declared delegation bound.
        INDArray helperOut = execOp(true, "softplus_bp", new INDArray[]{x, gradO}, new long[0], new boolean[0],
                new Double[0], new long[]{3, 4});
        INDArray nativeOut = execOp(false, "softplus_bp", new INDArray[]{x, gradO}, new long[0], new boolean[0],
                new Double[0], new long[]{3, 4});
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", "softplus_bp", "softplus_bp",
                new INDArray[]{x, gradO}, nativeOut, helperOut);
    }

    @Test
    void hardSigmoidMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -4.0f, 0.7f), new long[]{3, 4});
        assertOpParity("hardsigmoid", new INDArray[]{x}, new long[0], new boolean[0], new Double[0],
                new long[]{3, 4}, "hardsigmoid");
    }

    @Test
    void hardSigmoidBpMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -4.0f, 0.7f), new long[]{3, 4});
        INDArray gradO = Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4});
        assertOpParity("hardsigmoid_bp", new INDArray[]{x, gradO}, new long[0], new boolean[0], new Double[0],
                new long[]{3, 4}, "hardsigmoid_bp");
    }

    // ------------------------------------------------------------------------------------------------------------
    // ADR-0159 Section 3a: clipbyvalue (mkldnn/clip.cpp, deleted) is now served by the SAME central
    // ELEMENTWISE/1 CLAMP row relu6/hardtanh already use (kernelspec::EpilogueDescriptor.cpp recognizes
    // clip_by_value's own select(x REL lo, lo, select(x REL hi, hi, x)) chain as the CLAMP shape -- never keyed on
    // the op's name). CLAMP's admission covers FLOAT32/BFLOAT16/HALF (onednnUtils::isSupportedEltwiseType plus
    // vendordomain::floatStorageScanCompiled), so the dtype sweep below pins that widening.
    // ------------------------------------------------------------------------------------------------------------

    @Test
    void clipByValueMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        assertOpParity("clipbyvalue", new INDArray[]{x}, new long[0], new boolean[0], new Double[]{-1.0, 1.0},
                new long[]{3, 4}, "clipbyvalue lo=-1 hi=1");
    }

    // ------------------------------------------------------------------------------------------------------------
    // oneDNN eltwise widening past FLOAT32 (retiring elu.cpp/softplus.cpp/hardsigmoid.cpp): SOFTPLUS and
    // HARD_SIGMOID forward, and HARD_SIGMOID backward, now also admit BFLOAT16 and HALF --
    // onednnUtils::isSupportedEltwiseType() (runtime CPU ISA: AVX512_CORE_BF16 for BFLOAT16, AVX512_CORE_AMX_FP16
    // for HALF) gates admission, exactly like batchnorm's BF16/HALF gate above. ELU forward and backward are new rows
    // across all three dtypes (oneDNN's native eltwise_elu algorithm, like EXP/MISH/LOG_SIGMOID/SILU/GELU_* above).
    // The vendor runs on every operand value: the cases below compare its result with native, bit for bit or through
    // KernelCatalogComparison.assertDelegationMatchesNative for the exp-evaluated rows. The in-place edge cases
    // (inPlaceEltwiseEdgeCases) and an exact in-place alias (z == x, or dLdx == dLdz) stay on the vendor path.
    //
    // Plain shape/value parity could pass vacuously here if a row silently declined on a dtype it claims to
    // support (both the helpers=true and helpers=false runs would then take the identical native path). helperRan
    // (copied from OneDnnContractParityTest.helperRan) closes that gap by reading back native op timing after the
    // helpers=true run and failing if the oneDNN helper never recorded itself as having executed for the op.
    // BFLOAT16/HALF admission is additionally gated by the runtime CPU's effective ISA; when the ISA doesn't
    // support the dtype, PLATFORM_CHECK declines and both paths run native, so assertDelegatedOpParityForDtype only
    // requires helperRan==true for FLOAT (always admitted) and otherwise accepts either outcome, same as the
    // ISA-aware precedent in the batchnorm dtype sweep above -- it still always checks value parity either way.
    // ------------------------------------------------------------------------------------------------------------

    /**
     * Whether a oneDNN-engine helper ran declarable {@code op}. Engine-specific: an MLIR helper (built here, and
     * registered for every lane-admitted row) also runs these ops, and the old engine-blind probe credited it as
     * "the oneDNN helper ran" -- the elu/softplus and clip "ran" false failures.
     */
    private static boolean helperRan(String op, Runnable body) {
        return HelperEngineTiming.helperRanOn(op, HelperEngineTiming.ONEDNN, body);
    }

    private static INDArray[] castAll(INDArray[] in, DataType dt) {
        INDArray[] out = new INDArray[in.length];
        for (int i = 0; i < in.length; i++) out[i] = in[i].castTo(dt);
        return out;
    }

    private static void assertDelegatedOpParityForDtype(String op, DataType dt, INDArray[] inputsF, long[] iArgs,
                                                         boolean[] bArgs, Double[] tArgs, long[] outShape,
                                                         String what) {
        INDArray[] inputs = castAll(inputsF, dt);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = execOp(true, op, inputs, iArgs, bArgs, tArgs, outShape));
        INDArray nativeOut = execOp(false, op, inputs, iArgs, bArgs, tArgs, outShape);
        if (dt == DataType.FLOAT) {
            assertTrue(ran, what + ": the oneDNN helper did not execute (the derived row declined)");
        }
        // A row that evaluates exp in the vendor's few-ulp form is held to its declared delegation bound; every other
        // row, and a call the ISA gate declines, to the bit.
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", op,
                what + (ran ? " [helper ran]" : " [helper declined]"), inputs,
                VendorEdgeContract.CallParams.ofDeclarableOp(op, dt, tArgs, inputs), nativeOut, helperOut[0]);
    }

    static Stream<Arguments> wideEltwiseDtypes() {
        return Stream.of(Arguments.of(DataType.FLOAT), Arguments.of(DataType.BFLOAT16), Arguments.of(DataType.HALF));
    }

    /**
     * Twelve nonzero values with every magnitude exactly representable in BFLOAT16 and HALF: none is zero, a
     * subnormal or a non-finite value, and none lies in (-0.5, 0). They are exact for ELU forward and backward, pow
     * with exponent -1 and 2, and every other row of this class that is exact away from zero.
     */
    private static float[] nonzeroHalves() {
        return new float[]{-3.0f, -2.5f, -2.0f, -1.5f, -1.0f, -0.5f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f};
    }

    /** Twelve values for SOFTPLUS forward, negative and positive, for FLOAT32, BFLOAT16 and HALF. */
    private static float[] softplusDomain() {
        return new float[]{-0.3f, -0.25f, -0.125f, 0.0f, 0.125f, 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 16.0f};
    }

    /** Twelve values for HARD_SIGMOID backward, zero included. */
    private static float[] hardSigmoidBackwardDomain() {
        return seqFloats(12, -2.4f, 0.4f);
    }

    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("wideEltwiseDtypes")
    void eluMatchesGeneric(DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(nonzeroHalves(), new long[]{3, 4});
        assertDelegatedOpParityForDtype("elu", dt, new INDArray[]{x}, new long[0], new boolean[0],
                new Double[]{1.0}, new long[]{3, 4}, "elu dtype=" + dt);
    }

    /**
     * The elu and softplus forward rows run on the vendor: their vendor exp is a few ulp from native's libm, so the
     * result is held to the row's declared delegation bound through KernelCatalogComparison.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("approximateForwardEltwise")
    void approximateEltwiseRunsOnTheVendor(String op, Double[] tArgs) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = execOp(true, op, new INDArray[]{x}, new long[0],
                new boolean[0], tArgs, new long[]{3, 4}));
        assertTrue(ran, op + ": the oneDNN helper must run on the vendor");
        INDArray nativeOut = execOp(false, op, new INDArray[]{x}, new long[0], new boolean[0], tArgs,
                new long[]{3, 4});
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", op, op + " on the vendor", new INDArray[]{x},
                nativeOut, helperOut[0]);
    }

    static Stream<Arguments> approximateForwardEltwise() {
        return Stream.of(Arguments.of("elu", new Double[]{1.0}), Arguments.of("softplus", new Double[0]));
    }

    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("wideEltwiseDtypes")
    void eluBpMatchesGeneric(DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(nonzeroHalves(), new long[]{3, 4});
        INDArray gradO = Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4});
        // The vendor's backward kernel evaluates exp itself, so the gradient row is held to its declared delegation
        // bound (onednnOps.cpp eltwise_elu_bp).
        assertDelegatedOpParityForDtype("elu_bp", dt, new INDArray[]{x, gradO}, new long[0], new boolean[0],
                new Double[]{1.0}, new long[]{3, 4}, "elu_bp dtype=" + dt);
    }

    /**
     * elu_bp at the zero tie with alpha other than 1: native's derivative is 1 at x == 0 (x >= 0), the vendor's
     * eltwise_elu_bp takes alpha * exp(0) there (s > 0): the row's declared pick at the call's alpha (onednnOps.cpp
     * oneDnnActivationGradientEdges), set aside at alpha 0.5. alpha 0.5 is exact in every storage, so every other
     * element is held to the row's bound.
     */
    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("wideEltwiseDtypes")
    void eluBpZeroTieWideDtypesMatchGeneric(DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        INDArray gradO = Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4});
        assertDelegatedOpParityForDtype("elu_bp", dt, new INDArray[]{x, gradO}, new long[0], new boolean[0],
                new Double[]{0.5}, new long[]{3, 4}, "elu_bp zero tie alpha=0.5 dtype=" + dt);
    }

    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("wideEltwiseDtypes")
    void softplusWideDtypesMatchGeneric(DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(softplusDomain(), new long[]{3, 4});
        assertDelegatedOpParityForDtype("softplus", dt, new INDArray[]{x}, new long[0], new boolean[0],
                new Double[0], new long[]{3, 4}, "softplus dtype=" + dt);
    }

    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("wideEltwiseDtypes")
    void hardSigmoidWideDtypesMatchGeneric(DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -4.0f, 0.7f), new long[]{3, 4});
        assertDelegatedOpParityForDtype("hardsigmoid", dt, new INDArray[]{x}, new long[0], new boolean[0],
                new Double[0], new long[]{3, 4}, "hardsigmoid dtype=" + dt);
    }

    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("wideEltwiseDtypes")
    void hardSigmoidBpWideDtypesMatchGeneric(DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(hardSigmoidBackwardDomain(), new long[]{3, 4});
        INDArray gradO = Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4});
        assertDelegatedOpParityForDtype("hardsigmoid_bp", dt, new INDArray[]{x, gradO}, new long[0], new boolean[0],
                new Double[0], new long[]{3, 4}, "hardsigmoid_bp dtype=" + dt);
    }

    /**
     * hardsigmoid_bp over both closed-interval edges (x == -2.5 and x == 2.5, where native's derivative is still
     * 0.2 and the vendor's is 0) and the interior, on every wide storage. Native multiplies by T(0.2f), which
     * BFLOAT16 and HALF round, while the vendor multiplies by the float 0.2f, so the interior there must come back
     * with native's rounded factor (onednnPrimitives.cpp hardSigmoidBpFixup); FLOAT must run on the vendor.
     */
    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("wideEltwiseDtypes")
    void hardSigmoidBpEdgesAndInteriorWideDtypesMatchGeneric(DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        INDArray gradO = Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4});
        assertDelegatedOpParityForDtype("hardsigmoid_bp", dt, new INDArray[]{x, gradO}, new long[0], new boolean[0],
                new Double[0], new long[]{3, 4}, "hardsigmoid_bp edges and interior dtype=" + dt);
    }

    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("wideEltwiseDtypes")
    void clipByValueWideDtypesMatchGeneric(DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        assertDelegatedOpParityForDtype("clipbyvalue", dt, new INDArray[]{x}, new long[0], new boolean[0],
                new Double[]{-1.0, 1.0}, new long[]{3, 4}, "clipbyvalue dtype=" + dt);
    }

    /**
     * Every oneDNN eltwise activation runs on every storage type the vendor computes for it -- FLOAT32, plus
     * BFLOAT16 / HALF where this CPU's ISA computes them -- forward and backward (kOnednnActivationTable's masks,
     * mkldnnUtils.cpp). sigmoid/tanh and their gradients are vendor rows too (eltwise_logistic / eltwise_tanh), as
     * are prelu and the binary arithmetic rows. Each
     * case is held to the row's declared delegation bound of native; FLOAT must run on the vendor.
     */
    @ParameterizedTest(name = "{0} dtype={4}")
    @MethodSource("widenedEltwiseCases")
    void widenedEltwiseRowsMatchGeneric(String op, int arity, Double[] tArgs, float[] xValues, DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(xValues, new long[]{3, 4});
        // prelu's alpha is x's shape without the batch axis (helpers::preluAlphaShape); every other binary row's
        // second operand is shaped like x.
        INDArray second = op.equals("prelu") ? Nd4j.create(seqFloats(4, 0.6f, -0.04f), new long[]{4})
                : Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4});
        INDArray[] inputs = arity == 1 ? new INDArray[]{x} : new INDArray[]{x, second};
        assertDelegatedOpParityForDtype(op, dt, inputs, new long[0], new boolean[0], tArgs, new long[]{3, 4},
                op + " dtype=" + dt);
    }

    static Stream<Arguments> widenedEltwiseCases() {
        Object[][] ops = {
                {"relu", 1, new Double[]{0.0}}, {"relu_bp", 2, new Double[0]},
                {"lrelu", 1, new Double[]{0.01}}, {"lrelu_bp", 2, new Double[]{0.01}},
                {"sigmoid", 1, new Double[0]}, {"sigmoid_bp", 2, new Double[0]},
                {"tanh", 1, new Double[0]}, {"tanh_bp", 2, new Double[0]},
                {"softplus_bp", 2, new Double[0]},
                // prelu over a per-feature alpha (dnnl::prelu_forward, alpha broadcast over the batch) and the binary arithmetic rows
                // (dnnl::binary), widened past FLOAT32 like the activations.
                {"prelu", 2, new Double[0]},
                {"add", 2, new Double[0]}, {"subtract", 2, new Double[0]},
                {"multiply", 2, new Double[0]}, {"divide", 2, new Double[0]}};
        List<Arguments> cases = new ArrayList<>();
        for (Object[] op : ops) {
            for (DataType dt : new DataType[]{DataType.FLOAT, DataType.BFLOAT16, DataType.HALF}) {
                cases.add(Arguments.of(op[0], op[1], op[2], nonzeroHalves(), dt));
            }
        }
        return cases.stream();
    }

    /**
     * The oneDNN derived helper's latest admission decline for {@code op}, read from the COVERAGE_DELEGATION_DECLINE
     * lines (DerivedDelegationHelper.h delegationLastDeclines) of that one row's sweep report: "count=N reason", or
     * "none recorded" when that helper never declined {@code op}. The row sweep, not the catalog report: the
     * catalog puts every row through every lane (minutes, and gigabytes) to print a line that is read off a table.
     */
    private static String oneDnnLastDecline(String op) {
        return DelegationHelperProbe.latestDecline("oneDNN", op);
    }

    /** Runs {@code op} with its single result written over {@code inputs[aliased]} (an in-place call). */
    private static INDArray execInPlace(boolean helpers, String op, INDArray[] inputs, int aliased, Double[] tArgs) {
        return withHelpers(helpers, () -> {
            INDArray[] own = new INDArray[inputs.length];
            for (int i = 0; i < inputs.length; i++) own[i] = inputs[i].dup();
            DynamicCustomOp.DynamicCustomOpsBuilder builder =
                    DynamicCustomOp.builder(op).addInputs(own).addOutputs(own[aliased]);
            if (tArgs.length > 0) builder.addFloatingPointArguments(tArgs);
            Nd4j.exec(builder.build());
            return own[aliased].dup();
        });
    }

    static Stream<Arguments> inPlaceEltwiseCases() {
        // op, aliased input (0 = x for forward; 1 = gradO for backward), arity, tArgs, x. The vendor reads every
        // element before it writes any, so the exact in-place alias is run on the vendor for every x.
        return Stream.of(
                Arguments.of("elu", 0, 1, new Double[]{1.0}, nonzeroHalves()),
                Arguments.of("softplus", 0, 1, new Double[0], softplusDomain()),
                Arguments.of("hardsigmoid", 0, 1, new Double[0], seqFloats(12, -3.0f, 0.5f)),
                Arguments.of("clipbyvalue", 0, 1, new Double[]{-1.0, 1.0}, seqFloats(12, -3.0f, 0.5f)),
                Arguments.of("elu_bp", 1, 2, new Double[]{1.0}, nonzeroHalves()),
                Arguments.of("softplus_bp", 1, 2, new Double[0], seqFloats(12, -3.0f, 0.5f)),
                Arguments.of("hardsigmoid_bp", 1, 2, new Double[0], hardSigmoidBackwardDomain()));
    }

    /**
     * An exact in-place call keeps the oneDNN path and agrees with the native out-of-place result.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("inPlaceEltwiseCases")
    void inPlaceEltwiseKeepsTheHelperAndAgrees(String op, int aliased, int arity, Double[] tArgs, float[] xValues) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(xValues, new long[]{3, 4});
        INDArray[] inputs = arity == 1 ? new INDArray[]{x}
                : new INDArray[]{x, Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4})};
        INDArray[] helperOut = new INDArray[1];
        Runnable inPlace = () -> helperOut[0] = execInPlace(true, op, inputs, aliased, tArgs);
        boolean ran = helperRan(op, inPlace);
        assertTrue(ran, op + " in place: the oneDNN helper must run on the vendor");
        INDArray nativeOut = execOp(false, op, inputs, new long[0], new boolean[0], tArgs, new long[]{3, 4});
        // inputs holds the call's own x (and gradO): execInPlace runs on copies, so the declared edges read the values
        // the vendor read.
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", op, op + " in place", inputs,
                VendorEdgeContract.CallParams.ofDeclarableOp(op, x.dataType(), tArgs, inputs), nativeOut,
                helperOut[0]);
    }

    static Stream<Arguments> inPlaceEltwiseEdgeCases() {
        // op, aliased input, arity, tArgs, x. The x range -3 .. 2.5 holds an exact zero, values at or below
        // -0.34 and magnitudes above 2.49: the edge elements the vendor runs on as well, native being the reference.
        float[] crossing = seqFloats(12, -3.0f, 0.5f);
        return Stream.of(
                Arguments.of("elu", 0, 1, new Double[]{1.0}, crossing),
                Arguments.of("softplus", 0, 1, new Double[0], crossing),
                Arguments.of("elu_bp", 1, 2, new Double[]{1.0}, crossing),
                Arguments.of("hardsigmoid_bp", 1, 2, new Double[0], crossing));
    }

    /**
     * An in-place call holding the edge elements runs on the vendor, which reads every element before it writes any,
     * and its result is compared with native's out-of-place result through KernelCatalogComparison.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("inPlaceEltwiseEdgeCases")
    void inPlaceEltwiseRunsOnTheVendorAtTheEdges(String op, int aliased, int arity, Double[] tArgs, float[] xValues) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(xValues, new long[]{3, 4});
        INDArray[] inputs = arity == 1 ? new INDArray[]{x}
                : new INDArray[]{x, Nd4j.create(seqFloats(12, 0.6f, -0.04f), new long[]{3, 4})};
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = execInPlace(true, op, inputs, aliased, tArgs));
        assertTrue(ran, op + " in place: the oneDNN helper must run on the vendor at the edges");
        INDArray nativeOut = execInPlace(false, op, inputs, aliased, tArgs);
        // inputs holds the call's own x and gradO (execInPlace runs on copies): hardsigmoid_bp's BOUNDARY_PICK
        // endpoints at x = -2.5 and 2.5 read them.
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", op, op + " in place, edges", inputs,
                VendorEdgeContract.CallParams.ofDeclarableOp(op, x.dataType(), tArgs, inputs), nativeOut,
                helperOut[0]);
    }

    // ------------------------------------------------------------------------------------------------------------
    // ADR-0159 Section 3a: clipbyvalue's dynamic-tensor min/max form (the ONNX calling convention,
    // clip_by_value.cpp: 3 inputs, no tArgs) is a value-baked operand -- a real tensor whose VALUE, not its shape,
    // the vendor bakes into the dnnl::eltwise_forward primitive_desc. The central ELEMENTWISE/1 projection
    // (RowDispatch.cpp) used to count it as a second/third tensor STREAM and reject the row outright ("admits at
    // most two tensor stream inputs"); it now recognizes KernelExprMapInput.valueBaked (scalarBoundInputs
    // ordinals) and excludes it from that count, and EpilogueDescriptor.cpp's classifyActivationBody recognizes
    // the clamp with each bound as either a constant or a value-baked input ordinal, then emits clampLowInput/
    // clampHighInput instead of a folded clampLow/clampHigh. onednnPrimitives.cpp's OneDnnEltwisePrimitive reads
    // the real bound back from the extra resolved-call operand and folds it into the artifact cache key
    // (kernelspec::valueBakedCacheKeySuffix's "clamp_bound_inputs" attribute) exactly as pow's exponent does below.
    // ------------------------------------------------------------------------------------------------------------

    @Test
    void clipByValueTensorBoundsMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        INDArray lo = Nd4j.scalar(DataType.FLOAT, -1.0f);
        INDArray hi = Nd4j.scalar(DataType.FLOAT, 1.0f);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("clipbyvalue",
                () -> helperOut[0] = execOp(true, "clipbyvalue", new INDArray[]{x, lo, hi}, new long[0],
                        new boolean[0], new Double[0], new long[]{3, 4}));
        assertTrue(ran, "clipbyvalue tensor bounds: the oneDNN helper did not execute");
        INDArray nativeOut = execOp(false, "clipbyvalue", new INDArray[]{x, lo, hi}, new long[0], new boolean[0],
                new Double[0], new long[]{3, 4});
        assertParity(nativeOut, helperOut[0], "clipbyvalue tensor bounds");
    }

    /**
     * Two clipbyvalue calls with DIFFERENT real-tensor bounds on the SAME shape: the artifact cache must key on the
     * bound VALUES (valueBakedCacheKeySuffix), never just the call's shape/dtype fingerprint, or the second call
     * would silently replay the first call's dnnl::eltwise_forward (built for the first pair of bounds).
     */
    @Test
    void clipByValueTensorBoundsDifferentBoundsInSequenceMatchGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        INDArray helperOut1 = execOp(true, "clipbyvalue",
                new INDArray[]{x, Nd4j.scalar(DataType.FLOAT, -1.0f), Nd4j.scalar(DataType.FLOAT, 1.0f)},
                new long[0], new boolean[0], new Double[0], new long[]{3, 4});
        INDArray helperOut2 = execOp(true, "clipbyvalue",
                new INDArray[]{x, Nd4j.scalar(DataType.FLOAT, -2.0f), Nd4j.scalar(DataType.FLOAT, 0.5f)},
                new long[0], new boolean[0], new Double[0], new long[]{3, 4});
        INDArray nativeOut1 = execOp(false, "clipbyvalue",
                new INDArray[]{x, Nd4j.scalar(DataType.FLOAT, -1.0f), Nd4j.scalar(DataType.FLOAT, 1.0f)},
                new long[0], new boolean[0], new Double[0], new long[]{3, 4});
        INDArray nativeOut2 = execOp(false, "clipbyvalue",
                new INDArray[]{x, Nd4j.scalar(DataType.FLOAT, -2.0f), Nd4j.scalar(DataType.FLOAT, 0.5f)},
                new long[0], new boolean[0], new Double[0], new long[]{3, 4});
        assertParity(nativeOut1, helperOut1, "clipbyvalue bounds=[-1,1]");
        assertParity(nativeOut2, helperOut2, "clipbyvalue bounds=[-2,0.5]");
    }

    /**
     * Tensor bounds known only at call time, which classification cannot check: an inverted pair (native's guard
     * chain is then no clamp, a function no vendor clamp computes). kernelspec::resolveValueBakedClamp declines it,
     * so the call runs native and matches it bit for bit.
     */
    @ParameterizedTest(name = "lo={0} hi={1}")
    @MethodSource("unclampableTensorBounds")
    void clipByValueTensorBoundsUnclampableDeclines(float lo, float hi) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        INDArray[] inputs = {x, Nd4j.scalar(DataType.FLOAT, lo), Nd4j.scalar(DataType.FLOAT, hi)};
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("clipbyvalue",
                () -> helperOut[0] = execOp(true, "clipbyvalue", inputs, new long[0], new boolean[0], new Double[0],
                        new long[]{3, 4}));
        assertFalse(ran, "clipbyvalue lo=" + lo + " hi=" + hi + ": the oneDNN helper must decline");
        INDArray nativeOut = execOp(false, "clipbyvalue", inputs, new long[0], new boolean[0], new Double[0],
                new long[]{3, 4});
        assertParity(nativeOut, helperOut[0], "clipbyvalue lo=" + lo + " hi=" + hi);
    }

    static Stream<Arguments> unclampableTensorBounds() {
        return Stream.of(Arguments.of(1.0f, -1.0f));
    }

    /** A clamp's edge grid: both zeros, NaN, both infinities, both smallest subnormals, normal values either side. */
    private static INDArray zeroBoundClampGrid() {
        return Nd4j.createFromArray(new float[]{
                0f, -0f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.MIN_VALUE,
                -Float.MIN_VALUE, 2.5f, -2.5f, Float.MIN_NORMAL, -Float.MIN_NORMAL, 1e-3f}).reshape(3, 4);
    }

    /**
     * A clamp to [0, 0] is one clamp: it runs on oneDNN's eltwise_clip as the vendor op. Its +0/-0 tie at the zero
     * bounds and its NaN pick are declared on the row (onednnOps.cpp's oneDnnClampEdges) at the call's own bounds;
     * over the full edge grid every other element is native's bit for bit.
     */
    @Test
    void clipByValueTensorBoundsZeroZeroRunsOnTheVendor() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = zeroBoundClampGrid();
        INDArray[] inputs = {x, Nd4j.scalar(DataType.FLOAT, 0.0f), Nd4j.scalar(DataType.FLOAT, 0.0f)};
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("clipbyvalue",
                () -> helperOut[0] = execOp(true, "clipbyvalue", inputs, new long[0], new boolean[0], new Double[0],
                        new long[]{3, 4}));
        assertTrue(ran, "clipbyvalue lo=0 hi=0: the oneDNN helper must run");
        INDArray nativeOut = execOp(false, "clipbyvalue", inputs, new long[0], new boolean[0], new Double[0],
                new long[]{3, 4});
        String what = "clipbyvalue tensor bounds lo=0 hi=0";
        KernelCatalogComparison.assertBitExact(what, nativeOut,
                KernelCatalogComparison.withDeclaredVendorEdges(ONEDNN_DEVICE, "clipbyvalue", what, inputs,
                        VendorEdgeContract.CallParams.ofDeclarableOp("clipbyvalue", DataType.FLOAT, new Double[0],
                                inputs), nativeOut, helperOut[0], null));
    }

    /**
     * The constant (tArg) clamp to [0, 0]: both stages of native's clip pass the element on a +0/-0 tie, one tie
     * rule, so the row is admitted (EpilogueDescriptor.cpp declines a [0, 0] clamp only when its two stages break
     * the tie differently) and runs on oneDNN as the vendor op: bit-exact over the full edge grid outside the row's
     * declared tie and NaN pick.
     */
    @Test
    void clipByValueConstantZeroZeroRunsOnTheVendor() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = zeroBoundClampGrid();
        Double[] bounds = {0.0, 0.0};
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("clipbyvalue",
                () -> helperOut[0] = execOp(true, "clipbyvalue", new INDArray[]{x}, new long[0], new boolean[0], bounds,
                        new long[]{3, 4}));
        assertTrue(ran, "clipbyvalue tArgs [0, 0]: the oneDNN helper must run");
        INDArray nativeOut = execOp(false, "clipbyvalue", new INDArray[]{x}, new long[0], new boolean[0], bounds,
                new long[]{3, 4});
        String what = "clipbyvalue tArgs lo=0 hi=0";
        INDArray[] inputs = {x};
        KernelCatalogComparison.assertBitExact(what, nativeOut,
                KernelCatalogComparison.withDeclaredVendorEdges(ONEDNN_DEVICE, "clipbyvalue", what, inputs,
                        VendorEdgeContract.CallParams.ofDeclarableOp("clipbyvalue", DataType.FLOAT, bounds, inputs),
                        nativeOut, helperOut[0], null));
    }

    /** The clamp family's edge grid: both zeros, NaN, both infinities, both bounds of relu6 and hardtanh, the
     *  smallest normals and subnormals, normal values either side, and a small positive value. */
    private static INDArray clampFamilyEdgeGrid() {
        return Nd4j.createFromArray(new float[]{
                0f, -0f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 6f, -6f, 1f,
                -1f, Float.MIN_NORMAL, -Float.MIN_NORMAL, Float.MIN_VALUE, -Float.MIN_VALUE, 2.5f, -2.5f, 1e-3f})
                .reshape(4, 4);
    }

    /** A gradient's edge grid over the same shape: finite values of both signs, both zeros, NaN, both infinities. */
    private static INDArray clampFamilyGradientGrid() {
        return Nd4j.createFromArray(new float[]{
                1.5f, -1.5f, 0f, -0f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 1.5f,
                -1.5f, 0f, -0f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 1.5f, -1.5f})
                .reshape(4, 4);
    }

    static Stream<Arguments> clampFamilyEdgeCases() {
        // op, arity (1 forward, 2 backward: x and gradO), tArgs.
        return Stream.of(
                Arguments.of("relu", 1, new Double[]{0.0}),
                Arguments.of("relu6", 1, new Double[]{0.0}),
                Arguments.of("hardtanh", 1, new Double[0]),
                Arguments.of("clipbyvalue", 1, new Double[]{0.0, 6.0}),
                Arguments.of("clipbyvalue", 1, new Double[]{-1.0, 1.0}),
                Arguments.of("relu_bp", 2, new Double[0]),
                Arguments.of("relu6_bp", 2, new Double[0]),
                Arguments.of("hardtanh_bp", 2, new Double[0]));
    }

    /**
     * The clamp family's reachable oneDNN path is the eager ELEMENTWISE/1 row (a delegation backend takes no DSP
     * cross-region epilogue, and no eager contraction row carries a CLAMP epilogue). Over the full FLOAT edge grid --
     * both zeros (the +0/-0 tie at a zero bound), NaN (clamp_nan), both infinities, values equal to each bound,
     * subnormals -- every forward and SELECT-form gradient row runs on oneDNN as the vendor op and is native's result
     * bit for bit outside the row's declared vendor edges (onednnOps.cpp's oneDnnReluEdges / oneDnnClampEdges /
     * oneDnnActivationGradientEdges, which must be declared), resolved at the call's own bounds.
     */
    @ParameterizedTest(name = "{0} tArgs={2}")
    @MethodSource("clampFamilyEdgeCases")
    void clampFamilyRunsOnTheVendorBitExactOverTheEdgeGrid(String op, int arity, Double[] tArgs) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = clampFamilyEdgeGrid();
        INDArray[] inputs = arity == 1 ? new INDArray[]{x} : new INDArray[]{x, clampFamilyGradientGrid()};
        String what = op + " tArgs=" + Arrays.toString(tArgs) + " FLOAT edge grid";
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op,
                () -> helperOut[0] = execOp(true, op, inputs, new long[0], new boolean[0], tArgs, new long[]{4, 4}));
        assertTrue(ran, what + ": the oneDNN helper must run");
        INDArray nativeOut = execOp(false, op, inputs, new long[0], new boolean[0], tArgs, new long[]{4, 4});
        assertFalse(VendorEdgeContract.facts(ONEDNN_DEVICE, op, TranscendentalUlp.inventoryReport()).isEmpty(),
                what + ": the row runs as the vendor op, so its vendor edges must be declared");
        KernelCatalogComparison.assertBitExact(what, nativeOut,
                KernelCatalogComparison.withDeclaredVendorEdges(ONEDNN_DEVICE, op, what, inputs,
                        VendorEdgeContract.CallParams.ofDeclarableOp(op, DataType.FLOAT, tArgs, inputs), nativeOut,
                        helperOut[0], null));
    }

    // ------------------------------------------------------------------------------------------------------------
    // ADR-0159 Section 3a: pow (mkldnn/pow.cpp, deleted) with a scalar exponent is the SAME
    // "value-baked operand" shape clipbyvalue's tensor bounds above are, classified centrally
    // (ElementwiseBinaryRegion.h's ElementwiseBody::BINARY_OP, operand 1 SINGLE_ELEMENT) rather than hand-rolled.
    // The exponent's VALUE, not its shape/dtype, selects the dnnl::eltwise_pow primitive_desc's beta, and
    // kernelspec::valueBakedCacheKeySuffix folds that value (via the "broadcast" attribute, the SAME mechanism
    // ElementwiseBinaryRegion.h already used to mark a SINGLE_ELEMENT operand) into the artifact cache key.
    // ------------------------------------------------------------------------------------------------------------

    /** The declarable pow op (generated class {@link Pow}, op name "Pow"): x, scalar exponent tensor -> z. */
    private static final String POW = "Pow";

    private static INDArray powExec(boolean helpers, INDArray x, double exponent) {
        return withHelpers(helpers, () -> {
            INDArray z = Nd4j.create(x.dataType(), x.shape());
            Pow pow = new Pow(x, Nd4j.scalar(DataType.FLOAT, (float) exponent));
            pow.addOutputArgument(z);
            Nd4j.exec(pow);
            return z.dup();
        });
    }

    @Test
    void powMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, 0.5f, 0.3f), new long[]{3, 4});
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(POW, () -> helperOut[0] = powExec(true, x, 3.0));
        assertTrue(ran, "pow: the oneDNN helper did not execute");
        assertParity(powExec(false, x, 3.0), helperOut[0], "pow exponent=3.0");
    }

    /**
     * The five exponents the oneDNN eltwise_pow primitive treats on their own (e == 0, 1, -1, 0.5, 2).
     */
    static Stream<Arguments> powSpecialExponents() {
        return Stream.of(Arguments.of(0.0), Arguments.of(1.0), Arguments.of(-1.0), Arguments.of(0.5),
                Arguments.of(2.0));
    }

    /**
     * Twelve values for {@code exponent}: nonzero magnitudes for exponent -1 and 2, positive values for 0.5, and
     * for 0 and 1 (and every general exponent) a range that crosses zero and holds negatives.
     */
    private static float[] powDomain(double exponent) {
        if (exponent == 0.5) return seqFloats(12, 0.25f, 0.5f);
        if (exponent == -1.0 || exponent == 2.0) return nonzeroHalves();
        return seqFloats(12, -3.0f, 0.5f);
    }

    @ParameterizedTest(name = "exponent={0}")
    @MethodSource("powSpecialExponents")
    void powSpecialExponentsMatchGeneric(double exponent) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(powDomain(exponent), new long[]{3, 4});
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(POW, () -> helperOut[0] = powExec(true, x, exponent));
        assertTrue(ran, "pow exponent=" + exponent + ": the oneDNN helper did not execute");
        assertParity(powExec(false, x, exponent), helperOut[0], "pow exponent=" + exponent);
    }

    /**
     * A range crossing zero (the exact zero for exponent -1 and 2, zero and the negatives for 0.5) runs on the vendor
     * for the whole call, and the result agrees with native under the delegation comparison.
     */
    @ParameterizedTest(name = "exponent={0}")
    @ValueSource(doubles = {-1.0, 0.5, 2.0})
    void powSpecialExponentsRunOnTheVendorAcrossZero(double exponent) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, -3.0f, 0.5f), new long[]{3, 4});
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(POW, () -> helperOut[0] = powExec(true, x, exponent));
        assertTrue(ran, "pow exponent=" + exponent + ": the oneDNN helper must run a range crossing zero");
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", POW, "pow exponent=" + exponent,
                powExec(false, x, exponent), helperOut[0]);
    }

    /**
     * Two pow calls with DIFFERENT exponents on the SAME x shape: the artifact cache must key on the exponent's
     * VALUE, never just the call's shape/dtype fingerprint, or the second call would silently replay the first
     * call's dnnl::eltwise_forward (built with the first exponent baked in as beta).
     */
    @Test
    void powDifferentExponentsInSequenceMatchGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(12, 0.5f, 0.3f), new long[]{3, 4});
        INDArray helperOut1 = powExec(true, x, 2.0);
        INDArray helperOut2 = powExec(true, x, 0.5);
        assertParity(powExec(false, x, 2.0), helperOut1, "pow exponent=2.0 (first in sequence)");
        assertParity(powExec(false, x, 0.5), helperOut2, "pow exponent=0.5 (second in sequence, same x shape)");
    }

    @Test
    void powInPlaceKeepsTheHelperAndAgrees() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        // Exponent 2 takes |x| in [2^-63, 2^63]: the nonzero values keep the exact in-place alias on the vendor path.
        INDArray x = Nd4j.create(nonzeroHalves(), new long[]{3, 4});
        INDArray exponent = Nd4j.scalar(DataType.FLOAT, 2.0f);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(POW, () -> helperOut[0] = withHelpers(true, () -> {
            INDArray xOwn = x.dup();
            Pow pow = new Pow(xOwn, exponent);
            pow.addOutputArgument(xOwn);
            Nd4j.exec(pow);
            return xOwn.dup();
        }));
        assertTrue(ran, "pow in place: the oneDNN helper did not execute");
        INDArray nativeOut = powExec(false, x, 2.0);
        assertParity(nativeOut, helperOut[0], "pow in place");
    }

    // ------------------------------------------------------------------------------------------------------------
    // square / cube / reciprocal (ADR-0159 Section 3a): the
    // constant-exponent POW idiom classifyUnaryMathDispatch unifies (RowDispatch.h). square and
    // reciprocal are onednnOps.cpp UNARY_MATH rows (binary_mul / eltwise_pow(beta=-1));
    // cube is the same repeated-multiplication row at two steps (eltwise_pow measured 36/256 1-ulp diffs for
    // x^3 on this vendor, so one binary_mul primitive with a binary_mul post-op is the only exact
    // implementation); square and cube run on the vendor for every operand, edge values included
    // (squareAndCubeRunOnTheVendorAtTheEdges). Every case below asserts BIT-EXACT parity
    // (raw float bits, not a tolerance) against the generic op body, since each of these was
    // specifically claimed correctly-rounded/exact over its domain, not merely close.
    // rsqrt is the same idiom at exponent -0.5 and has no oneDNN row: eltwise_pow at beta=-0.5 differs from
    // native's 1 / sqrt(x) and eltwise_sqrt followed by the reciprocal is two dnnl primitives for one op.
    // prelu has none either: dnnl::prelu_forward differs from native at -0, NaN and subnormals. Neither op is
    // on the oneDNN list, so the central resolution registers no helper for it and every call runs the native
    // op (eagerOneDnnLeavesRsqrtAndPreluToNative).
    // ------------------------------------------------------------------------------------------------------------

    private static void assertBitExact(INDArray expectedGeneric, INDArray actualHelper, String what) {
        assertArrayEquals(expectedGeneric.shape(), actualHelper.shape(), what + ": shape mismatch");
        float[] expected = expectedGeneric.toFloatVector();
        float[] actual = actualHelper.toFloatVector();
        assertEquals(expected.length, actual.length, what + ": length mismatch");
        for (int i = 0; i < expected.length; i++) {
            assertEquals(Float.floatToRawIntBits(expected[i]), Float.floatToRawIntBits(actual[i]),
                    what + " @ flat index " + i + ": expected=" + expected[i] + " actual=" + actual[i]
                            + " (not bit-exact)");
        }
    }

    private static INDArray unaryExec(boolean helpers, String op, INDArray x) {
        return execOp(helpers, op, new INDArray[]{x}, new long[0], new boolean[0], new Double[0], x.shape());
    }

    /**
     * 256 values: square and cube are now ONE shared
     * binary_mul-based primitive (buildIntegerPowMultiply, onednnPrimitives.cpp) instead of
     * dnnl's eltwise_square algorithm / a hand PLATFORM_IMPL -- this is the 0-ulp evidence that
     * conversion did not regress either op, over a wide range crossing zero and +-1. Every value and
     * every partial product is zero or a normal finite float (the x64 JIT binary_mul can flush a subnormal
     * product under FTZ/DAZ); squareAndCubeRunOnTheVendorAtTheEdges covers the values outside that range.
     */
    @Test
    void squareIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(256, -12.75f, 0.1f), new long[]{16, 16});
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("square", () -> helperOut[0] = unaryExec(true, "square", x));
        assertTrue(ran, "square: the oneDNN helper did not execute");
        assertBitExact(unaryExec(false, "square", x), helperOut[0], "square");
    }

    @Test
    void cubeIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(seqFloats(256, -12.75f, 0.1f), new long[]{16, 16});
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("cube", () -> helperOut[0] = unaryExec(true, "cube", x));
        assertTrue(ran, "cube: the oneDNN helper did not execute");
        assertBitExact(unaryExec(false, "cube", x), helperOut[0], "cube");
    }

    static Stream<Arguments> repeatedProductEdgeCases() {
        // op, one edge element of the repeated product: NaN, an infinity, a subnormal, 1e-20 (its square is the
        // subnormal 1e-40) and 3e19 (its square overflows).
        List<Arguments> cases = new ArrayList<>();
        for (String op : new String[]{"square", "cube"}) {
            cases.add(Arguments.of(op, Float.NaN));
            cases.add(Arguments.of(op, Float.POSITIVE_INFINITY));
            cases.add(Arguments.of(op, 1e-40f));
            cases.add(Arguments.of(op, -Float.MIN_VALUE));
            cases.add(Arguments.of(op, 1e-20f));
            cases.add(Arguments.of(op, 3e19f));
        }
        return cases.stream();
    }

    /**
     * One edge element in the operand: the vendor runs the whole call. Every other element is native's bit for bit
     * (every other operand property is that of squareIsBitExact's call), and the edge element's vendor convention --
     * a NaN payload, a subnormal flushed under FTZ/DAZ -- is a reported difference, never a failure.
     */
    @ParameterizedTest(name = "{0} x={1}")
    @MethodSource("repeatedProductEdgeCases")
    void squareAndCubeRunOnTheVendorAtTheEdges(String op, float edge) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        float[] values = seqFloats(16, 1.0f, 0.25f);
        values[5] = edge;
        INDArray x = Nd4j.create(values, new long[]{4, 4});
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = unaryExec(true, op, x));
        assertTrue(ran, op + " with an element " + edge + ": the oneDNN helper must run the call");
        float[] e = unaryExec(false, op, x).data().asFloat();
        float[] a = helperOut[0].data().asFloat();
        for (int i = 0; i < e.length; i++) {
            if (i == 5) continue;
            assertEquals(Float.floatToRawIntBits(e[i]), Float.floatToRawIntBits(a[i]),
                    op + " with an element " + edge + " @ " + i + ": native=" + e[i] + " oneDNN=" + a[i]);
        }
        if (Float.floatToRawIntBits(e[5]) != Float.floatToRawIntBits(a[5]))
            System.out.println("REPORTED_DIFFERENCE oneDNN " + op + " x=" + edge + ": native=" + e[5] + " oneDNN=" + a[5]);
    }

    /**
     * reciprocal and rsqrt are legacy transforms (TRANSFORM_SAME Reciprocal, TRANSFORM_FLOAT RSqrt), not
     * declarables, so they run through their generated op classes and reach a helper only through
     * OpRegistrator's legacy hook. That hook records op timing only when a helper runs, so any timed row
     * with helper time is the admission.
     */
    private static INDArray legacyUnaryExec(boolean helpers, boolean reciprocal, INDArray x) {
        return withHelpers(helpers, () -> {
            INDArray z = Nd4j.createUninitialized(x.dataType(), x.shape());
            Nd4j.getExecutioner().exec(reciprocal ? new Reciprocal(x, z) : new RSqrt(x, z));
            return z;
        });
    }

    private static boolean legacyHelperRan(String what, Runnable body) {
        return HelperEngineTiming.legacyHelperRanOn(HelperEngineTiming.ONEDNN, body);
    }

    @Test
    void reciprocalIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        // Avoid exactly 0 (both native and vendor map to +-inf consistently, but the bit pattern
        // of a divide-by-zero is not the interesting case here); includes negatives and a value
        // crossing 1.0 so the exponent truly exercises a division, never a cached identity.
        INDArray x = Nd4j.create(seqFloats(16, -4.0f, 0.53f), new long[]{4, 4});
        INDArray[] helperOut = new INDArray[1];
        boolean ran = legacyHelperRan("reciprocal", () -> helperOut[0] = legacyUnaryExec(true, true, x));
        assertTrue(ran, "reciprocal: the oneDNN helper did not execute");
        assertBitExact(legacyUnaryExec(false, true, x), helperOut[0], "reciprocal");
    }

    /** neg's FLOAT32 words: both zeros, both infinities, quiet and signalling NaN of both signs, payloads, f32
     *  subnormals (the JIT can flush them), the smallest normal, the largest finite and ordinary values. */
    private static final int[] NEG_FLOAT_WORDS = {
            0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7fa00001, 0xffa00001,
            0x7f800001, 0xff800001, 0x7fd55555, 0xffd55555, 0x7fffffff, 0xffffffff, 0x00000001, 0x80000001,
            0x007fffff, 0x807fffff, 0x00800000, 0x80800000, 0x7f7fffff, 0xff7fffff, 0x3f800000, 0xbf800000,
            0x3eaaaaab, 0xbeaaaaab};
    /** neg's HALF words: the same classes (every HALF subnormal is an f32 normal once widened). */
    private static final int[] NEG_HALF_WORDS = {
            0x0000, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7fff, 0xffff, 0x7c01, 0xfc01, 0x7d55, 0xfd55,
            0x7eaa, 0xfeaa, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x7bff, 0xfbff, 0x3c00, 0xbc00,
            0x3555, 0xb555};
    /** neg's BFLOAT16 words: the same classes (a BFLOAT16 subnormal is an f32 subnormal once widened). */
    private static final int[] NEG_BFLOAT16_WORDS = {
            0x0000, 0x8000, 0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7fff, 0xffff, 0x7f81, 0xff81, 0x7fa5, 0xffa5,
            0x7fd3, 0xffd3, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x7f7f, 0xff7f, 0x3f80, 0xbf80,
            0x3eaa, 0xbeaa};

    static Stream<Arguments> negEdgeCases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.BFLOAT16, DataType.HALF})
            for (String layout : new String[]{"packed", "transposed", "inPlace"}) cases.add(Arguments.of(dt, layout));
        return cases.stream();
    }

    /**
     * neg is a legacy transform (TRANSFORM_SAME Neg) on the oneDNN eltwise_linear(-1, -0) row, which runs as the vendor
     * op: one fma under gradual underflow, native's sign flip at every word but a bf16 subnormal the vendor's store
     * flushes (declared on the row: onednnOps.cpp's unaryRow). Native neg is the sign-bit flip x ^ sign at every word.
     * neg is VALUE_COMPUTE (ADR-0154 Rule 1, 2026-11-28), so a NaN word is held only to being a NaN.
     */
    @ParameterizedTest(name = "neg {0} {1}")
    @MethodSource("negEdgeCases")
    void negWritesNativeSignFlipAtEveryWord(DataType dt, String layout) {
        int signBit = dt == DataType.FLOAT ? 0x80000000 : 0x8000;
        assertSignBitWordParity("neg", "transform_same/Neg", dt, layout, (x, z) -> new Negative(x, z),
                w -> w ^ signBit);
    }

    /**
     * abs is a legacy transform (TRANSFORM_SAME Abs) on the oneDNN eltwise_abs row, which runs as the vendor op. Its
     * f32 sign clear is native's fabsf; the vendor's bf16 store flushes a subnormal (declared on the row: onednnOps.cpp's
     * unaryRow). Native abs is the sign clear x & ~sign at every word that is not a NaN. abs is VALUE_COMPUTE (ADR-0154 Rule 1,
     * 2026-11-28), so a NaN word is held only to being a NaN: the canonical word HALF / BFLOAT16 abs stores is native's
     * behaviour, not the contract.
     */
    @ParameterizedTest(name = "abs {0} {1}")
    @MethodSource("negEdgeCases")
    void absWritesNativeSignClearAtEveryWord(DataType dt, String layout) {
        assertSignBitWordParity("abs", "transform_same/Abs", dt, layout, (x, z) -> new Abs(x, z),
                w -> dt == DataType.FLOAT ? w & 0x7fffffff : w & 0x7fff);
    }

    /**
     * One sign-bit UNARY_MATH op over raw words of every class (NEG_*_WORDS), through a packed operand, a transposed
     * (strided) view and the exact in-place alias. Native must write {@code nativeWord} of each input word, and the
     * helper must write native's words, both under the parity oracle on words
     * ({@link KernelCatalogComparison#storageWordsAgree}): a NaN word matches any NaN word, every other word only
     * itself, except where a vendor edge declared on {@code row} accepts the helper's word ({@link VendorEdgeContract}).
     * FLOAT must run on the helper. BFLOAT16 / HALF admission follows the CPU's ISA (wideEltwiseDtypes' precedent),
     * and parity is checked either way.
     */
    private static void assertSignBitWordParity(String op, String row, DataType dt, String layout,
                                                BiFunction<INDArray, INDArray, Op> legacyOp,
                                                IntUnaryOperator nativeWord) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        int[] words = dt == DataType.FLOAT ? NEG_FLOAT_WORDS : dt == DataType.HALF ? NEG_HALF_WORDS : NEG_BFLOAT16_WORDS;
        INDArray base = arrayOfWords(dt, words, 2, words.length / 2);
        INDArray x = "transposed".equals(layout) ? base.transpose() : base;
        int[] input = wordsOf(x);
        boolean inPlace = "inPlace".equals(layout);
        INDArray nativeOut = legacyWordExec(false, legacyOp, inPlace ? x.dup() : x, inPlace);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = legacyHelperRan(op,
                () -> helperOut[0] = legacyWordExec(true, legacyOp, inPlace ? x.dup() : x, inPlace));
        if (dt == DataType.FLOAT) assertTrue(ran, op + " FLOAT " + layout + ": the oneDNN helper did not execute");
        int[] nativeWords = wordsOf(nativeOut);
        int[] helperWords = wordsOf(helperOut[0]);
        String what = op + " " + dt + " " + layout + (ran ? " [helper ran]" : " [helper declined]");
        // The row's elementwise facts: each word is read at its own index, and no gradient or line maximum exists here.
        List<VendorEdgeContract.Fact> edges = new ArrayList<>();
        for (VendorEdgeContract.Fact fact : VendorEdgeContract.facts(ONEDNN_DEVICE, row, TranscendentalUlp.inventoryReport()))
            if (fact.operand != VendorEdgeContract.Operand.ROW_MAX && !fact.gradient) edges.add(fact);
        for (int i = 0; i < input.length; i++) {
            final int stated = nativeWord.applyAsInt(input[i]);
            assertTrue(KernelCatalogComparison.storageWordsAgree(dt, stated, nativeWords[i]), what + " @ " + i
                    + ": native broke its stated contract at x=0x" + Integer.toHexString(input[i]) + ": expected 0x"
                    + Integer.toHexString(stated) + " native=0x" + Integer.toHexString(nativeWords[i]));
            if (KernelCatalogComparison.storageWordsAgree(dt, nativeWords[i], helperWords[i])) continue;
            final VendorEdgeContract.Fact by = VendorEdgeContract.acceptedBy(edges, dt,
                    KernelCatalogComparison.storageWordValue(dt, input[i]), Double.NaN, Double.NaN,
                    KernelCatalogComparison.storageWordValue(dt, nativeWords[i]),
                    KernelCatalogComparison.storageWordValue(dt, helperWords[i]));
            assertNotNull(by, what + " @ " + i + ": x=0x" + Integer.toHexString(input[i]) + " native=0x"
                    + Integer.toHexString(nativeWords[i]) + " helper=0x" + Integer.toHexString(helperWords[i])
                    + ", and no vendor edge declared on " + row + " accepts it");
            System.out.println("DECLARED_EDGE " + ONEDNN_DEVICE + " " + row + " " + what + " @ " + i + ": " + by);
        }
    }

    /** A legacy transform {@code legacyOp(x, z)} through the legacy hook; in place writes x itself. */
    private static INDArray legacyWordExec(boolean helpers, BiFunction<INDArray, INDArray, Op> legacyOp, INDArray x,
                                           boolean inPlace) {
        return withHelpers(helpers, () -> {
            INDArray z = inPlace ? x : Nd4j.createUninitialized(x.dataType(), x.shape());
            Nd4j.getExecutioner().exec(legacyOp.apply(x, z));
            return z;
        });
    }

    /** A {@code dt} array [rows, cols] holding exactly {@code words}: BitCast moves the bits, no conversion. */
    private static INDArray arrayOfWords(DataType dt, int[] words, long rows, long cols) {
        INDArray raw;
        if (dt == DataType.FLOAT) {
            raw = Nd4j.createFromArray(words.clone());
        } else {
            short[] shorts = new short[words.length];
            for (int i = 0; i < words.length; i++) shorts[i] = (short) words[i];
            raw = Nd4j.createFromArray(shorts);
        }
        INDArray out = Nd4j.create(dt, rows, cols);
        Nd4j.exec(new BitCast(raw.reshape(rows, cols), dt, out));
        return out;
    }

    /** The stored words of a FLOAT / HALF / BFLOAT16 array in logical C order, read through BitCast. */
    private static int[] wordsOf(INDArray value) {
        boolean wide = value.dataType() == DataType.FLOAT;
        DataType carrier = wide ? DataType.INT : DataType.SHORT;
        INDArray raw = Nd4j.create(carrier, value.shape());
        Nd4j.exec(new BitCast(value.dup('c'), carrier, raw));
        int[] words = raw.castTo(DataType.INT).dup().data().asInt();
        if (!wide) for (int i = 0; i < words.length; i++) words[i] &= 0xffff;
        return words;
    }

    /**
     * Signed zero (native 1 / sqrt(-0) is -infinity), the subnormal and normal extremes, +infinity, then a
     * geometric sweep of positive normals from 1e-30 to about 1e30. Native RSqrt rounds twice (the root, then the
     * division); a helper that computes a single power instead differs in the last bit on about a quarter of the
     * sweep and in sign at -0.
     */
    private static float[] rsqrtDomain() {
        float[] edges = {0.0f, -0.0f, Float.MIN_VALUE, 1e-40f, Float.MIN_NORMAL, 1.0f, Float.MAX_VALUE,
                Float.POSITIVE_INFINITY};
        float[] out = new float[512];
        System.arraycopy(edges, 0, out, 0, edges.length);
        float value = 1e-30f;
        for (int i = edges.length; i < out.length; i++) {
            out[i] = value;
            value *= 1.3183f;
        }
        return out;
    }

    /** prelu's x: both signed zeros, NaN, both infinities, the float extremes and ordinary signs. */
    private static final float[] PRELU_X = {3e38f, -3e38f, 0f, -0f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY,
            Float.NaN, -5f, 5f, -1f, 1f, -0.5f};
    /** prelu's alpha, element for element against {@link #PRELU_X}: infinities, NaN, both signed zeros. */
    private static final float[] PRELU_ALPHA = {Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, Float.NaN,
            Float.NEGATIVE_INFINITY, 2f, -2f, -3f, 0f, -0f, Float.NaN, Float.POSITIVE_INFINITY, 0.3f};

    /**
     * rsqrt (a legacy transform) is not on the oneDNN list: dnnl has no rsqrt algorithm -- eltwise_pow at
     * beta = -0.5 is a general power, and eltwise_sqrt followed by the reciprocal is two dnnl primitives for one op.
     * The central resolution therefore registers no oneDNN helper for it: no oneDNN helper executes it, and the
     * result is the native op's bit for bit over the signed-zero, NaN, infinity, subnormal and extreme elements.
     */
    @Test
    void eagerOneDnnLeavesRsqrtToNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(rsqrtDomain(), new long[]{16, 32});
        INDArray[] helperOut = new INDArray[1];
        boolean ran = legacyHelperRan("rsqrt", () -> helperOut[0] = legacyUnaryExec(true, false, x));
        assertFalse(ran, "rsqrt: no oneDNN helper may execute it");
        assertBitExact(legacyUnaryExec(false, false, x), helperOut[0], "rsqrt with helpers on is the native result");
    }

    /**
     * prelu is the single dnnl::prelu_forward primitive (onednnIdiomPrimitives.cpp's OneDnnPreluPrimitive), which
     * computes min(0, x) * alpha + max(0, x) and runs as the vendor op. Over {@link #PRELU_X} against
     * {@link #PRELU_ALPHA} -- infinities, NaN and both signed zeros in each -- the helper runs and every element is
     * native's bit for bit outside the row's declared edges (onednnOps.cpp's prelu rows): 0 * an infinite or NaN
     * alpha for x >= 0, read off alpha (INPUT1), and a zero result's sign.
     */
    @Test
    void eagerOneDnnRunsPreluAtTheEdges() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(PRELU_X, new long[]{1, PRELU_X.length});
        INDArray[] preluInputs = {x, Nd4j.create(PRELU_ALPHA, new long[]{1, PRELU_ALPHA.length})};
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("prelu", () -> helperOut[0] = execOp(true, "prelu", preluInputs, new long[0],
                new boolean[0], new Double[0], x.shape()));
        assertTrue(ran, "prelu: the oneDNN helper must run the call");
        INDArray nativeOut = execOp(false, "prelu", preluInputs, new long[0], new boolean[0], new Double[0], x.shape());
        assertFalse(VendorEdgeContract.facts(ONEDNN_DEVICE, "prelu", TranscendentalUlp.inventoryReport()).isEmpty(),
                "prelu: the row runs as the vendor op, so its vendor edges must be declared");
        KernelCatalogComparison.assertBitExact("prelu edge grid", nativeOut,
                KernelCatalogComparison.withDeclaredVendorEdges(ONEDNN_DEVICE, "prelu", "prelu edge grid", preluInputs,
                        nativeOut, helperOut[0]));
    }

    /** The prelu edge grid on every wide storage: bit-exact with native, and FLOAT runs on the vendor. */
    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("wideEltwiseDtypes")
    void eagerOneDnnPreluEdgeGridWideDtypes(DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.create(PRELU_X, new long[]{1, PRELU_X.length});
        INDArray alpha = Nd4j.create(PRELU_ALPHA, new long[]{1, PRELU_ALPHA.length});
        assertDelegatedOpParityForDtype("prelu", dt, new INDArray[]{x, alpha}, new long[0], new boolean[0],
                new Double[0], x.shape(), "prelu edge grid dtype=" + dt);
    }

    // ------------------------------------------------------------------------------------------------------------
    // select and the three-input Where (TERNARY_SELECT/1, TernarySelectRegion.h): z = truth(c) ? x : y is dnnl
    // binary_select (onednnOps.cpp). The primitive binds a BOOL condition; every other condition storage reaches
    // it converted to BOOL by native's own truth conversion (nonzero, any NaN and any subnormal true, -0 false).
    // Each z element is a copy of one operand's element, so every case is BIT-EXACT against the generic op body,
    // over operands holding NaN, both infinities, both zeros and a subnormal: a select evaluated arithmetically
    // (c * x + (1 - c) * y) is wrong at each of those.
    // ------------------------------------------------------------------------------------------------------------

    /** Twelve values per operand. No position holds the same bits in x and y, so each z element names its source. */
    private static final float[] SELECT_X = {1.5f, Float.NaN, -0.0f, Float.POSITIVE_INFINITY, Float.MIN_VALUE, -2.25f,
            0.0f, 3.0f, Float.NEGATIVE_INFINITY, 1e-3f, -7.0f, 65504.0f};
    private static final float[] SELECT_Y = {-1.5f, 4.0f, 0.0f, Float.NEGATIVE_INFINITY, -6.0f, Float.NaN, -0.0f,
            Float.MIN_VALUE, 0.5f, Float.POSITIVE_INFINITY, 7.0f, -65504.0f};

    /**
     * The condition patterns, repeated to the condition's length. Floating point: both zeros, NaN, infinity, a
     * float subnormal, and 1e-6 (a subnormal once stored as HALF). Integer: zero against small, negative and
     * extreme nonzero values of the type.
     */
    private static final boolean[] SELECT_FLAGS = {true, false, true, false, true, false, true, true, false, false,
            true, false};
    private static final float[] SELECT_FLOAT_CONDITION = {1.0f, 0.0f, Float.NaN, -0.0f, Float.MIN_VALUE, 0.0f, -2.5f,
            Float.POSITIVE_INFINITY, 1e-6f, -0.0f, 1e-3f, 0.0f};
    // A DOUBLE condition is tested in DOUBLE whatever the value type: 1e-300 and -1e-320 (a DOUBLE subnormal) are
    // nonzero only there -- read in FLOAT32 both are zero -- and so are true beside FLOAT values; -0.0 is false.
    private static final double[] SELECT_DOUBLE_CONDITION = {1.0, 0.0, Double.NaN, -0.0, 1e-300, 0.0, -1e-320,
            Double.POSITIVE_INFINITY, Double.MIN_VALUE, -0.0, 1e-3, 0.0};
    private static final int[] SELECT_UNSIGNED_CONDITION = {1, 0, 0, 7, 0, 127, 0, 2, 0, 0, 100, 0};
    private static final int[] SELECT_SIGNED_CONDITION = {1, 0, 0, -1, 0, 127, 0, -128, 0, 0, -100, 0};

    private static final DataType[] SELECT_CONDITION_TYPES = {DataType.BOOL, DataType.FLOAT, DataType.DOUBLE,
            DataType.HALF, DataType.BFLOAT16, DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64};

    private static INDArray selectCondition(DataType dt, long[] shape) {
        int n = elements(shape);
        if (dt == DataType.BOOL) {
            boolean[] flags = new boolean[n];
            for (int i = 0; i < n; i++) flags[i] = SELECT_FLAGS[i % SELECT_FLAGS.length];
            return Nd4j.createFromArray(flags).reshape(shape);
        }
        if (dt == DataType.DOUBLE) {
            double[] values = new double[n];
            for (int i = 0; i < n; i++) values[i] = SELECT_DOUBLE_CONDITION[i % SELECT_DOUBLE_CONDITION.length];
            return Nd4j.createFromArray(values).reshape(shape);
        }
        if (dt.isFPType()) {
            float[] values = new float[n];
            for (int i = 0; i < n; i++) values[i] = SELECT_FLOAT_CONDITION[i % SELECT_FLOAT_CONDITION.length];
            return Nd4j.create(values, shape).castTo(dt);
        }
        boolean signed = dt == DataType.INT8 || dt == DataType.INT16 || dt == DataType.INT32 || dt == DataType.INT64;
        int[] pattern = signed ? SELECT_SIGNED_CONDITION : SELECT_UNSIGNED_CONDITION;
        int[] values = new int[n];
        for (int i = 0; i < n; i++) values[i] = pattern[i % pattern.length];
        return Nd4j.createFromArray(values).reshape(shape).castTo(dt);
    }

    /** {@code op} over (condition, x, y), the result allocated at x's type and shape. */
    private static INDArray selectExec(boolean helpers, String op, INDArray condition, INDArray x, INDArray y) {
        return withHelpers(helpers, () -> {
            INDArray z = Nd4j.create(x.dataType(), x.shape());
            Nd4j.exec(DynamicCustomOp.builder(op).addInputs(condition, x, y).addOutputs(z).build());
            return z.dup();
        });
    }

    static Stream<Arguments> selectCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String op : new String[]{"select", "Where"})
            for (DataType values : new DataType[]{DataType.FLOAT, DataType.BFLOAT16, DataType.HALF})
                for (DataType condition : SELECT_CONDITION_TYPES) cases.add(Arguments.of(op, values, condition));
        return cases.stream();
    }

    /**
     * Three identically shaped operands, every condition storage. FLOAT values must run on oneDNN: a BOOL condition
     * through the binary_select entry, every other storage through binary_select_truth. BFLOAT16 and HALF values
     * are ISA-gated on the vendor, so those cells only require agreement with native.
     */
    @ParameterizedTest(name = "{0} values={1} condition={2}")
    @MethodSource("selectCases")
    void selectMatchesGeneric(String op, DataType values, DataType conditionType) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        long[] shape = {3, 4};
        INDArray condition = selectCondition(conditionType, shape);
        INDArray x = Nd4j.create(SELECT_X, shape).castTo(values);
        INDArray y = Nd4j.create(SELECT_Y, shape).castTo(values);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = selectExec(true, op, condition, x, y));
        String what = op + " values=" + values + " condition=" + conditionType;
        if (values == DataType.FLOAT) {
            assertTrue(ran, () -> what + ": the oneDNN helper did not execute; its last decline: "
                    + oneDnnLastDecline(op));
        }
        assertBitExact(selectExec(false, op, condition, x, y), helperOut[0],
                what + (ran ? " [helper ran]" : " [helper declined]"));
    }

    static Stream<Arguments> selectConditionForms() {
        // op, condition shape against x of shape [3, 4], condition storage. [3] is one flag per dim-0 slice
        // (select's slice form, Where's TAD-mask form); [1, 4] broadcasts over the rows, which only Where accepts.
        List<Arguments> cases = new ArrayList<>();
        for (DataType condition : new DataType[]{DataType.BOOL, DataType.FLOAT, DataType.INT32}) {
            cases.add(Arguments.of("select", new long[]{3}, condition));
            cases.add(Arguments.of("Where", new long[]{3}, condition));
            cases.add(Arguments.of("Where", new long[]{1, 4}, condition));
        }
        return cases.stream();
    }

    /**
     * A condition that is not x's shape. select's one flag per dim-0 slice is a condition that broadcasts by unit
     * axes, which dnnl binary_select binds, so it must run on oneDNN. Where's forms are a compaction row's, which
     * projects only identically shaped operands: declined or served, the result is native's.
     */
    @ParameterizedTest(name = "{0} conditionShape={1} condition={2}")
    @MethodSource("selectConditionForms")
    void selectOtherConditionFormsMatchGeneric(String op, long[] conditionShape, DataType conditionType) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        long[] shape = {3, 4};
        INDArray condition = selectCondition(conditionType, conditionShape);
        INDArray x = Nd4j.create(SELECT_X, shape);
        INDArray y = Nd4j.create(SELECT_Y, shape);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = selectExec(true, op, condition, x, y));
        String what = op + " conditionShape=" + Arrays.toString(conditionShape) + " condition=" + conditionType;
        if (op.equals("select")) {
            assertTrue(ran, () -> what + ": the oneDNN helper did not execute; its last decline: "
                    + oneDnnLastDecline(op));
        }
        assertBitExact(selectExec(false, op, condition, x, y), helperOut[0],
                what + (ran ? " [helper ran]" : " [helper declined]"));
    }

    static Stream<Arguments> selectAliases() {
        // op, the operand the result is written over: 0 = condition (a FLOAT condition, the result's type), 1 = x,
        // 2 = y; then the condition storage.
        List<Arguments> cases = new ArrayList<>();
        for (String op : new String[]{"select", "Where"}) {
            cases.add(Arguments.of(op, 0, DataType.FLOAT));
            for (DataType condition : new DataType[]{DataType.BOOL, DataType.FLOAT}) {
                cases.add(Arguments.of(op, 1, condition));
                cases.add(Arguments.of(op, 2, condition));
            }
        }
        return cases.stream();
    }

    /**
     * The result written over one of the call's own operands agrees with native's out-of-place result, whether the
     * aliased call is served by oneDNN or declined.
     */
    @ParameterizedTest(name = "{0} aliased={1} condition={2}")
    @MethodSource("selectAliases")
    void selectInPlaceMatchesGeneric(String op, int aliased, DataType conditionType) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        long[] shape = {3, 4};
        INDArray condition = selectCondition(conditionType, shape);
        INDArray x = Nd4j.create(SELECT_X, shape);
        INDArray y = Nd4j.create(SELECT_Y, shape);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = withHelpers(true, () -> {
            INDArray[] own = {condition.dup(), x.dup(), y.dup()};
            Nd4j.exec(DynamicCustomOp.builder(op).addInputs(own).addOutputs(own[aliased]).build());
            return own[aliased].dup();
        }));
        assertBitExact(selectExec(false, op, condition, x, y), helperOut[0],
                op + " in place over operand " + aliased + " condition=" + conditionType
                        + (ran ? " [helper ran]" : " [helper declined]"));
    }

    // ------------------------------------------------------------------------------------------------------------
    // Rows whose oneDNN mapping states no shape, strides, order or storage type for an operand it binds: concat,
    // split, split_v, unstack (LAYOUT/1, a variadic side), gather and gather_nd (INDEX_READ/1) and
    // resize_nearest_neighbor (RESAMPLE/1, which states its image's storage type -- the region's own type is the
    // output's -- and nothing else of it). The resolved call carries those facts itself
    // (graph/kernelspec/ProgramApiMappingCheck.h programCallCarriesAttribute), so no mapping constraint admits or
    // refuses a strided or Fortran-order operand for them: the vendor primitive's own capability check is the only
    // gate. Until that rule these mappings resolved no region and every one of these ops ran native. Each row
    // therefore runs over a dense, a strided-view and an f-order operand. A dense call must run on oneDNN;
    // every form must either decline or copy the same bits native does.
    // ------------------------------------------------------------------------------------------------------------

    /** {@code dense}'s values as a dense C-order array, an f-order copy, or every second column of a wider base. */
    private static INDArray operandForm(String form, INDArray dense) {
        switch (form) {
            case "dense":
                return dense;
            case "fOrder":
                return dense.dup('f');
            case "stridedView": {
                long[] wide = dense.shape().clone();
                wide[wide.length - 1] *= 2;
                INDArray base = Nd4j.create(dense.dataType(), wide);
                INDArrayIndex[] columns = new INDArrayIndex[wide.length];
                for (int i = 0; i < columns.length - 1; i++) columns[i] = NDArrayIndex.all();
                columns[columns.length - 1] = NDArrayIndex.interval(0, 2, wide[wide.length - 1]);
                INDArray view = base.get(columns);
                view.assign(dense);
                return view;
            }
            default:
                throw new IllegalArgumentException("unknown operand form " + form);
        }
    }

    /** {@code n} values no two of which share bits; FLOAT holds NaN, both infinities, both zeros and a subnormal. */
    private static INDArray callCarriedValues(DataType dt, long[] shape, float start) {
        int n = elements(shape);
        if (dt != DataType.FLOAT) return Nd4j.create(seqFloats(n, start, 1.0f), shape).castTo(dt);
        float[] values = seqFloats(n, start, 0.37f);
        float[] specials = {Float.NaN, Float.NEGATIVE_INFINITY, -0.0f, 0.0f, Float.MIN_VALUE, Float.POSITIVE_INFINITY};
        for (int i = 0; i < specials.length && 3 * i + 1 < n; i++) values[3 * i + 1] = specials[i];
        return Nd4j.create(values, shape);
    }

    /** {@code row} over operands held as {@code form}, its outputs allocated by the op's own shape function. */
    private static INDArray[] callCarriedRow(boolean helpers, String row, String form, DataType dt) {
        return withHelpers(helpers, () -> {
            long[] shape = {2, 3, 4};
            INDArray a = operandForm(form, callCarriedValues(dt, shape, 1.0f));
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(row);
            switch (row) {
                case "concat":
                    builder.addInputs(a, operandForm(form, callCarriedValues(dt, shape, 40.0f))).addIntegerArguments(1);
                    break;
                case "split":
                    builder.addInputs(a).addIntegerArguments(2, 2);
                    break;
                case "split_v":
                    builder.addInputs(a, Nd4j.createFromArray(1, 3)).addIntegerArguments(2);
                    break;
                case "unstack":
                    builder.addInputs(a).addIntegerArguments(1);
                    break;
                case "gather":
                    builder.addInputs(a, Nd4j.createFromArray(2, 0, 2)).addIntegerArguments(1);
                    break;
                case "gather_nd":
                    builder.addInputs(a, Nd4j.createFromArray(new int[][]{{1, 2}, {0, 0}}));
                    break;
                case "resize_nearest_neighbor":
                    // NHWC [1, 4, 4, 2] to 8 x 8: every nearest source index is the one oneDNN's own formula picks.
                    builder.addInputs(operandForm(form, callCarriedValues(dt, new long[]{1, 4, 4, 2}, 1.0f)),
                            Nd4j.createFromArray(8, 8));
                    break;
                default:
                    throw new IllegalArgumentException("unknown row " + row);
            }
            INDArray[] outputs = Nd4j.exec(builder.build());
            INDArray[] copies = new INDArray[outputs.length];
            for (int i = 0; i < outputs.length; i++) copies[i] = outputs[i].dup();
            return copies;
        });
    }

    static Stream<Arguments> callCarriedRows() {
        String[] forms = {"dense", "stridedView", "fOrder"};
        List<Arguments> cases = new ArrayList<>();
        for (String row : new String[]{"concat", "split", "split_v", "unstack", "gather", "gather_nd",
                "resize_nearest_neighbor"})
            for (String form : forms) cases.add(Arguments.of(row, form, DataType.FLOAT));
        // concat's other registered storages: the copy is the same primitive at each.
        for (DataType dt : new DataType[]{DataType.INT32, DataType.INT8, DataType.UINT8})
            for (String form : forms) cases.add(Arguments.of("concat", form, dt));
        // The split family moves the same elements the other way. Its cells at those storages come
        // after every earlier case so the earlier ones keep their invocation indices.
        for (String row : new String[]{"split", "split_v", "unstack"})
            for (DataType dt : new DataType[]{DataType.INT32, DataType.INT8, DataType.UINT8})
                for (String form : forms) cases.add(Arguments.of(row, form, dt));
        // resize_nearest_neighbor keeps an integer image's own type. oneDNN reads the three integer image types it
        // has an element for, through float: INT8 and UINT8 come back exactly, INT32 does not (no row, native runs).
        for (DataType dt : new DataType[]{DataType.INT32, DataType.INT8, DataType.UINT8})
            for (String form : forms) cases.add(Arguments.of("resize_nearest_neighbor", form, dt));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} operands={1} {2}")
    @MethodSource("callCarriedRows")
    void callCarriedRowsMatchGeneric(String row, String form, DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = helperRan(row, () -> helperOut[0] = callCarriedRow(true, row, form, dt));
        String what = row + " operands=" + form + " " + dt;
        // Every other storage in callCarriedRows is one the row registers on any host, so a dense call runs on
        // oneDNN. An INT32 image resized into INT32 is not a row: oneDNN's float load rounds an INT32 beyond 2^24
        // (onednnResamplePrimitives.cpp oneDnnResampleConversionProven), so the op's exact copy runs native.
        boolean registered = !("resize_nearest_neighbor".equals(row) && dt == DataType.INT32);
        if ("dense".equals(form) && registered) {
            assertTrue(ran, () -> what + ": the oneDNN helper did not execute; its last decline: "
                    + oneDnnLastDecline(row));
        }
        if (!registered) assertFalse(ran, what + ": oneDNN must not resample an INT32 image into INT32");
        INDArray[] nativeOut = callCarriedRow(false, row, form, dt);
        assertEquals(nativeOut.length, helperOut[0].length, what + ": output count");
        for (int i = 0; i < nativeOut.length; i++) {
            assertBitExact(nativeOut[i], helperOut[0][i],
                    what + " output " + i + (ran ? " [helper ran]" : " [helper declined]"));
        }
    }

    /**
     * A NHWC [1, 4, 4, 2] floating image holding both zeros, both infinities, NaN, the smallest subnormal of HALF
     * (2^-24), a BFLOAT16 subnormal (1e-40), the largest HALF and ordinary values, then held as {@code dt}.
     */
    private static INDArray resampleEdgeImage(DataType dt) {
        float[] values = seqFloats(32, 1.0f, 0.37f);
        float[] specials = {Float.NaN, Float.NEGATIVE_INFINITY, -0.0f, 0.0f, 5.9604645e-8f, 1e-40f, 65504.0f,
                Float.POSITIVE_INFINITY};
        for (int i = 0; i < specials.length; i++) values[3 * i + 1] = specials[i];
        return Nd4j.create(values, new long[]{1, 4, 4, 2}).castTo(dt);
    }

    /** resize_nearest_neighbor of {@link #resampleEdgeImage} held as {@code form} to 8 x 8, its output allocated by the op. */
    private static INDArray resampleEdgeRun(boolean helpers, String form, DataType dt) {
        return withHelpers(helpers, () -> {
            INDArray image = operandForm(form, resampleEdgeImage(dt));
            INDArray[] outputs = Nd4j.exec(DynamicCustomOp.builder("resize_nearest_neighbor")
                    .addInputs(image, Nd4j.createFromArray(8, 8)).build());
            assertEquals(dt, outputs[0].dataType(), "a floating image keeps its type");
            return outputs[0].dup();
        });
    }

    /**
     * resize_nearest_neighbor of a HALF image writes a HALF output: oneDNN resamples it where the ISA computes HALF
     * (oneDnnResampleRows), and the result is native's bits either way. A BFLOAT16 image is never a row -- oneDNN's float
     * store flushes the bfloat16 subnormal the op copies -- so it runs native; the same edge image proves both.
     */
    @ParameterizedTest(name = "resize_nearest_neighbor operands={0} {1}")
    @MethodSource("resampleEdgeRows")
    void resizeNearestOfHalfStorageMatchesGeneric(String form, DataType dt) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("resize_nearest_neighbor", () -> helperOut[0] = resampleEdgeRun(true, form, dt));
        String what = "resize_nearest_neighbor operands=" + form + " " + dt;
        if (dt == DataType.BFLOAT16) assertFalse(ran, what + ": oneDNN must not resample a BFLOAT16 image");
        assertBitExact(resampleEdgeRun(false, form, dt), helperOut[0],
                what + (ran ? " [helper ran]" : " [helper declined]"));
    }

    static Stream<Arguments> resampleEdgeRows() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType dt : new DataType[]{DataType.HALF, DataType.BFLOAT16})
            for (String form : new String[]{"dense", "stridedView", "fOrder"}) cases.add(Arguments.of(form, dt));
        return cases.stream();
    }

    /** cast of a BOOL operand held as {@code form} to FLOAT, the result allocated dense. */
    private static INDArray castBoolToFloat(boolean helpers, String form) {
        return withHelpers(helpers, () -> {
            long[] shape = {2, 3, 4};
            boolean[] flags = new boolean[elements(shape)];
            for (int i = 0; i < flags.length; i++) flags[i] = SELECT_FLAGS[i % SELECT_FLAGS.length];
            INDArray x = operandForm(form, Nd4j.createFromArray(flags).reshape(shape));
            INDArray z = Nd4j.create(DataType.FLOAT, shape);
            Nd4j.exec(DynamicCustomOp.builder("cast").addInputs(x).addOutputs(z)
                    .addIntegerArguments(DataType.FLOAT.toInt()).build());
            return z.dup();
        });
    }

    /**
     * cast BOOL to FLOAT, one of the pairs oneDNN's reorder serves on every host (castPairsMatchGeneric below sweeps
     * them all). A dense operand must run on oneDNN; a strided-view or f-order operand must either decline or write
     * the same bits native does.
     */
    @ParameterizedTest(name = "cast BOOL to FLOAT operand={0}")
    @ValueSource(strings = {"dense", "stridedView", "fOrder"})
    void castBoolToFloatMatchesGeneric(String form) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("cast", () -> helperOut[0] = castBoolToFloat(true, form));
        String what = "cast BOOL to FLOAT operand=" + form;
        if ("dense".equals(form)) {
            assertTrue(ran, () -> what + ": the oneDNN helper did not execute; its last decline: "
                    + oneDnnLastDecline("cast"));
        }
        assertBitExact(castBoolToFloat(false, form), helperOut[0],
                what + (ran ? " [helper ran]" : " [helper declined]"));
    }

    // ------------------------------------------------------------------------------------------------------------
    // cast (CAST/1, onednnIdiomPrimitives.cpp OneDnnCastPrimitive::castPairRejection). The oneDNN reorder serves a
    // (from, to) pair only when the conversion is exact (BOOL, UINT8 and INT8 into a wider integer or a float that
    // holds them; HALF and BFLOAT16 into FLOAT), a float narrowing that rounds once, to nearest even, on both sides
    // (FLOAT into HALF or BFLOAT16, BFLOAT16 into HALF, HALF into BFLOAT16), or INT32 into a float (one rounding into
    // FLOAT; every integer FLOAT rounds is past HALF's range; into BFLOAT16 the reorder rounds twice where native
    // rounds once, a declared vendor edge of one BFLOAT16 step for a magnitude of at least 2^24). Every other pair is
    // native's: float into an integer (native truncates and clamps, the reorder rounds and saturates), integer
    // narrowing and sign changes, anything into BOOL, the 16- and 64-bit integers, DOUBLE and the FP8 formats. The
    // 16-bit float pairs are registered only where the host's ISA computes the type, so they may run or decline; the
    // integer and FLOAT pairs run on every host.
    //
    // Each pair runs over source values at the ends of the source's range, both zeros, NaN, both infinities,
    // subnormals and the rounding ties of HALF and BFLOAT16. Whatever the helper runs must write native's bits (NaN for
    // NaN, -0 distinct from +0); whatever it declines is native by construction.
    // ------------------------------------------------------------------------------------------------------------

    /** Every element type the cast op declares (DECLARE_TYPES(cast), generic/datatypes/cast.cpp). */
    private static final DataType[] CAST_TYPES = {DataType.BOOL, DataType.UINT8, DataType.INT8, DataType.UINT16,
            DataType.INT16, DataType.UINT32, DataType.INT32, DataType.UINT64, DataType.INT64, DataType.HALF,
            DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT8, DataType.FLOAT8_E5M2};

    /** Integer sources, trimmed to each type's range: the ends of the range, the sign boundary and the 2^24 edge. */
    private static final long[] CAST_INTS = {Long.MIN_VALUE, Integer.MIN_VALUE - 1L, Integer.MIN_VALUE,
            Integer.MIN_VALUE + 1L, -16777217L, -16777216L, -65537L, -65536L, -32769L, -32768L, -129L, -128L, -127L,
            -2L, -1L, 0L, 1L, 2L, 126L, 127L, 128L, 254L, 255L, 256L, 32767L, 32768L, 65535L, 65536L, 16777216L,
            16777217L, Integer.MAX_VALUE - 1L, Integer.MAX_VALUE, Integer.MAX_VALUE + 1L, 4294967295L, 4294967296L,
            Long.MAX_VALUE};

    /** {lowest, highest} of an integer element type that a Java long holds; null for a type that is not an integer. */
    private static long[] castIntegerRange(DataType type) {
        if (type == DataType.UINT8) return new long[]{0L, 255L};
        if (type == DataType.INT8) return new long[]{-128L, 127L};
        if (type == DataType.UINT16) return new long[]{0L, 65535L};
        if (type == DataType.INT16) return new long[]{-32768L, 32767L};
        if (type == DataType.UINT32) return new long[]{0L, 4294967295L};
        if (type == DataType.INT32) return new long[]{Integer.MIN_VALUE, Integer.MAX_VALUE};
        if (type == DataType.UINT64) return new long[]{0L, Long.MAX_VALUE};
        if (type == DataType.INT64) return new long[]{Long.MIN_VALUE, Long.MAX_VALUE};
        return null;
    }

    /**
     * Floating sources: both zeros, small integers, the HALF range ends (65504, the overflow threshold 65520, its
     * predecessor) and subnormals (2^-24 the smallest, 2^-25 the underflow tie), the HALF ties 1 + 2^-11 and
     * 1 + 3 * 2^-11, the BFLOAT16 ties 1 + 2^-8 and 1 + 3 * 2^-8, the f32 range ends and subnormals (2^-130 is a
     * bfloat16 subnormal), both infinities and NaN.
     */
    private static final float[] CAST_FLOATS = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 0.1f, -0.1f, 255.0f, 256.0f,
            2047.0f, 2048.0f, 2049.0f, 65504.0f, -65504.0f, Math.nextDown(65520.0f), 65520.0f, -65520.0f, 65536.0f,
            1.0e10f, -1.0e10f, 0x1.002p0f, 0x1.006p0f, 0x1.01p0f, 0x1.03p0f, 0x1.0p-25f, Math.nextUp(0x1.0p-25f),
            0x1.0p-24f, 0x1.ff8p-15f, 0x1.0p-14f, Float.MIN_NORMAL, -Float.MIN_NORMAL, Float.MIN_VALUE,
            -Float.MIN_VALUE, 0x1.0p-130f, Float.intBitsToFloat(0x807fffff), Float.MAX_VALUE, -Float.MAX_VALUE,
            Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN};

    private static final long[] CAST_SHAPE = {6, 8};

    /** The values of a source type cycled over {@link #CAST_SHAPE}, converted to {@code from} by native. */
    private static INDArray castSource(DataType from) {
        int n = elements(CAST_SHAPE);
        return withHelpers(false, () -> {
            if (from == DataType.BOOL) {
                boolean[] flags = new boolean[n];
                for (int i = 0; i < n; i++) flags[i] = SELECT_FLAGS[i % SELECT_FLAGS.length];
                return Nd4j.createFromArray(flags).reshape(CAST_SHAPE);
            }
            long[] range = castIntegerRange(from);
            if (range != null) {
                long[] inRange = Arrays.stream(CAST_INTS).filter(v -> v >= range[0] && v <= range[1]).toArray();
                long[] values = new long[n];
                for (int i = 0; i < n; i++) values[i] = inRange[i % inRange.length];
                return Nd4j.createFromArray(values).reshape(CAST_SHAPE).castTo(from);
            }
            float[] values = new float[n];
            for (int i = 0; i < n; i++) values[i] = CAST_FLOATS[i % CAST_FLOATS.length];
            return Nd4j.create(values, CAST_SHAPE).castTo(from);
        });
    }

    /** cast of {@code x} to {@code to}, the result allocated dense. */
    private static INDArray castExec(boolean helpers, INDArray x, DataType to) {
        return withHelpers(helpers, () -> {
            INDArray z = Nd4j.create(to, x.shape());
            Nd4j.exec(DynamicCustomOp.builder("cast").addInputs(x).addOutputs(z)
                    .addIntegerArguments(to.toInt()).build());
            return z.dup();
        });
    }

    private static boolean isHalfFloat(DataType type) {
        return type == DataType.HALF || type == DataType.BFLOAT16;
    }

    /**
     * The pairs oneDNN's reorder serves on every host: BOOL into UINT8, INT8, INT32 and FLOAT; UINT8 and INT8 into
     * INT32 and FLOAT; INT32 into FLOAT (vcvtdq2ps and native's static_cast both round once to nearest even).
     */
    private static boolean castServedOnEveryHost(DataType from, DataType to) {
        if (from == DataType.BOOL)
            return to == DataType.UINT8 || to == DataType.INT8 || to == DataType.INT32 || to == DataType.FLOAT;
        if (from == DataType.UINT8 || from == DataType.INT8) return to == DataType.INT32 || to == DataType.FLOAT;
        if (from == DataType.INT32) return to == DataType.FLOAT;
        return false;
    }

    /**
     * The pairs it serves only where the host's ISA computes the 16-bit float involved: every source the reorder
     * reads into HALF / BFLOAT16 (BOOL, UINT8 and INT8 are exact; INT32 into HALF rounds as native does; INT32 into
     * BFLOAT16 is the declared vendor edge, the reorder's second rounding), and HALF / BFLOAT16 out to FLOAT or to
     * each other.
     */
    private static boolean castServedWhereIsaComputes(DataType from, DataType to) {
        if (from == DataType.BOOL || from == DataType.UINT8 || from == DataType.INT8 || from == DataType.INT32)
            return isHalfFloat(to);
        if (from == DataType.HALF) return to == DataType.FLOAT || to == DataType.BFLOAT16;
        if (from == DataType.BFLOAT16) return to == DataType.FLOAT || to == DataType.HALF;
        return from == DataType.FLOAT && isHalfFloat(to);
    }

    /** {@code result} widened to DOUBLE by native, which holds every cast destination type exactly. */
    private static double[] castValues(INDArray result) {
        return withHelpers(false, () -> result.castTo(DataType.DOUBLE).dup().data().asDouble());
    }

    /** Whether {@code value} is a nonzero subnormal of the 16-bit float {@code type}. */
    private static boolean isHalfFloatSubnormal(double value, DataType type) {
        double minNormal = type == DataType.HALF ? 0x1.0p-14 : 0x1.0p-126;
        return value != 0.0 && Math.abs(value) < minNormal;
    }

    /**
     * The helper's cast against native's. Native's static_cast and the reorder both round once to nearest even, so
     * every element carries native's value, except the vendor conventions castPairRejection (onednnIdiomPrimitives.cpp)
     * documents, which are reported differences under the numerics ruling, never failures: the sign of a zero, a
     * 16-bit subnormal flushed to zero, and the reference "simple:any" reorder's faithful (one lattice step) rounding
     * of a 16-bit result. NaN must stay NaN; every other difference fails.
     */
    private static void assertCastMatches(INDArray expectedNative, INDArray actualHelper, DataType to, String what) {
        assertArrayEquals(expectedNative.shape(), actualHelper.shape(), what + ": shape mismatch");
        double[] expected = castValues(expectedNative);
        double[] actual = castValues(actualHelper);
        assertEquals(expected.length, actual.length, what + ": length mismatch");
        boolean halfResult = isHalfFloat(to);
        StringBuilder reported = new StringBuilder();
        for (int i = 0; i < expected.length; i++) {
            double e = expected[i];
            double a = actual[i];
            if (Double.isNaN(e)) {
                assertTrue(Double.isNaN(a), what + " @ flat index " + i + ": expected NaN but the helper wrote " + a);
                continue;
            }
            if (Double.doubleToRawLongBits(e) == Double.doubleToRawLongBits(a)) continue;
            boolean finite = !Double.isNaN(a) && !Double.isInfinite(e) && !Double.isInfinite(a);
            boolean zeroSign = finite && e == a;
            boolean flushed = finite && halfResult && a == 0.0 && isHalfFloatSubnormal(e, to);
            boolean faithful = finite && halfResult && TranscendentalUlp.ulpDistance(e, a, to) <= 1;
            if (zeroSign || flushed || faithful) {
                reported.append(" [").append(i).append("] native=").append(e).append(" oneDNN=").append(a)
                        .append(zeroSign ? " (zero sign)" : flushed ? " (subnormal flush)" : " (one-step rounding)");
                continue;
            }
            fail(what + " @ flat index " + i + ": expected=" + e + " actual=" + a + " (not native's value)");
        }
        if (reported.length() > 0) System.out.println("REPORTED_DIFFERENCE oneDNN " + what + ":" + reported);
    }

    static Stream<Arguments> castPairs() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType from : CAST_TYPES)
            for (DataType to : CAST_TYPES) {
                if (from == to) continue;
                for (String form : new String[]{"dense", "stridedView", "fOrder"}) cases.add(Arguments.of(from, to, form));
            }
        return cases.stream();
    }

    @ParameterizedTest(name = "cast {0} to {1} operand={2}")
    @MethodSource("castPairs")
    void castPairsMatchGeneric(DataType from, DataType to, String form) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray source = withHelpers(false, () -> operandForm(form, castSource(from)));
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("cast", () -> helperOut[0] = castExec(true, source, to));
        String what = "cast " + from + " to " + to + " operand=" + form + (ran ? " [helper ran]" : " [helper declined]");
        if ("dense".equals(form) && castServedOnEveryHost(from, to)) {
            assertTrue(ran, () -> what + ": the oneDNN helper did not execute; its last decline: "
                    + oneDnnLastDecline("cast"));
        }
        if (!castServedOnEveryHost(from, to) && !castServedWhereIsaComputes(from, to)) {
            assertFalse(ran, () -> what + ": oneDNN served a pair castPairRejection leaves to native (float -> "
                    + "integer truncation or integer wrap)");
        }
        assertCastMatches(castExec(false, source, to), helperOut[0], to, what);
    }

    /**
     * INT32 into BFLOAT16 at the integers a second rounding gets wrong. BFLOAT16 has 8 significant bits, so at 2^25
     * its values are 2^18 apart and the midpoints are odd multiples of 2^17. An integer one away from such a
     * midpoint rounds to the midpoint itself in FLOAT (24 significant bits), and a second rounding to nearest even
     * then picks the other side.
     * <p>
     * Native rounds once (round to odd into FLOAT, then to nearest even). Its values are derived by hand here, not
     * read back from a cast:
     * <ul>
     *   <li>2^25 + 2^17 + 1 is above the midpoint of 2^25 and 2^25 + 2^18: it rounds up (0x4c01). Twice-rounded it
     *       is the tie and goes to the even 2^25 (0x4c00).</li>
     *   <li>2^25 + 3 * 2^17 - 1 is below the midpoint of 2^25 + 2^18 and 2^25 + 2^19: it rounds down. Twice-rounded
     *       it is the tie and goes to the even 2^25 + 2^19.</li>
     *   <li>2^25 + 2^17 is the tie itself and goes to the even 2^25 either way; 2^24 + 1 rounds to 2^24.</li>
     * </ul>
     * The oneDNN reorder rounds twice (into FLOAT, then into BFLOAT16): the vendor edge its mapping declares
     * (onednnOps.cpp, oneDnnInt32ToBf16CastEdges). Where the helper runs, each element is native's value or the
     * neighbouring BFLOAT16 value, which {@link #assertCastMatches} reports and does not fail.
     */
    @Test
    void castInt32ToBfloat16NativeRoundsOnce() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        int upper = (1 << 25) + (1 << 18);
        int[] values = {(1 << 25) + (1 << 17) + 1, -((1 << 25) + (1 << 17) + 1), (1 << 25) + 3 * (1 << 17) - 1,
                (1 << 25) + (1 << 17), (1 << 24) + 1};
        double[] expected = {upper, -upper, upper, 1 << 25, 1 << 24};
        INDArray source = withHelpers(false, () -> Nd4j.createFromArray(values));
        INDArray nativeOut = castExec(false, source, DataType.BFLOAT16);
        assertArrayEquals(expected, castValues(nativeOut), 0.0,
                "native cast INT32 to BFLOAT16 did not round each integer once");
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("cast", () -> helperOut[0] = castExec(true, source, DataType.BFLOAT16));
        assertCastMatches(nativeOut, helperOut[0], DataType.BFLOAT16,
                "cast INT32 to BFLOAT16 at the double-rounding integers" + (ran ? " [helper ran]" : " [helper declined]"));
    }
}
