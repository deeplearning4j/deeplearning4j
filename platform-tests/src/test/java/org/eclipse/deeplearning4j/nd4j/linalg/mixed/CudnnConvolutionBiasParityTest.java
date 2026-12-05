/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The cuDNN convolution + bias rows ({@code cudnnOps.cu}: conv2d forward with a bias operand is ONE
 * {@code cudnnConvolutionBiasActivationForward} with the IDENTITY activation, alpha1 = 1, alpha2 = 0, z = y) held to
 * native with the platform helpers off, at every storage cuDNN lists for the call (HALF, BFLOAT16, FLOAT32, DOUBLE)
 * and both data layouts.
 *
 * <p>A convolution is a contraction, so its comparison is the declared contraction envelope
 * ({@link MatmulContractionBound}, ADR-0184 decision 5), never native's fold: the fused call adds the bias to the
 * accumulator before the one rounding to storage, the order of its summation is cuDNN's own, and the bias is an addend
 * of the bound (the magnitude is the same convolution over the absolute operands, {@code sum |x||w| + |bias|} per
 * element). Shape and dtype stay exact and a NaN or an infinity must agree. This is the same comparison
 * {@code OneDnnHelperParityTest} holds the oneDNN convolution to.
 *
 * <p>Depthwise convolution with a bias has no cuDNN row (oneDNN's NVIDIA backend declines the fused call for grouped
 * convolution, "cuDNN has a correctness issue for fusion of group conv"), and neither has deconvolution with a bias
 * ({@code cudnnConvolutionBackwardData} has no bias operand, so the add would be a second vendor call). Such a call
 * resolves no cuDNN row and runs the native op, so with helpers on its result is native's, bit for bit.
 *
 * <p>Needs the CUDA artifact with cuDNN; every case skips with the reason on any other backend. Run with
 * {@code -Dbackend.artifactId=nd4j-cuda-12.9}.
 */
@NativeTag
@Isolated("Toggles the process-wide helper switch")
public class CudnnConvolutionBiasParityTest {

    private static final DataType[] TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        final Environment env = Nd4j.getEnvironment();
        final boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    /** Deterministic operands with both signs and a wide dynamic range. */
    private static INDArray operand(DataType type, long... shape) {
        long length = 1;
        for (long extent : shape) length *= extent;
        final double[] values = new double[Math.toIntExact(length)];
        for (int i = 0; i < values.length; i++) {
            final double t = ((i * 37) % 997) / 997.0;
            values[i] = (t * 2.0 - 1.0) * (i % 3 == 0 ? 1.0 : (i % 3 == 1 ? 4.0 : 1.0 / 16.0));
        }
        return Nd4j.createFromArray(values).castTo(type).reshape(shape);
    }

    private static INDArray absoluteDouble(INDArray array) {
        return Transforms.abs(array.castTo(DataType.DOUBLE), true);
    }

    static Stream<Arguments> denseCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (DataType type : TYPES)
            for (String format : new String[] {Conv2DConfig.NCHW, Conv2DConfig.NHWC})
                cases.add(Arguments.of(type, format));
        return cases.stream();
    }

    /** conv2d forward through the SameDiff op, with a bias; weights are [kH, kW, iC, oC] (YXIO). */
    private static INDArray conv2d(boolean helpers, INDArray x, INDArray w, INDArray bias, String dataFormat,
                                   long kernel, long stride, long pad) {
        return withHelpers(helpers, () -> {
            final SameDiff sd = SameDiff.create();
            final SDVariable xVariable = sd.constant("x", x);
            final SDVariable wVariable = sd.constant("w", w);
            final SDVariable biasVariable = sd.constant("b", bias);
            final Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kernel).kW(kernel).sH(stride).sW(stride).pH(pad).pW(pad).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(dataFormat)
                    .build();
            sd.cnn().conv2d("out", xVariable, wVariable, biasVariable, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    @ParameterizedTest(name = "conv2d + bias {0} {1}")
    @MethodSource("denseCases")
    void conv2dWithBiasIsWithinTheContractionBoundOfNative(DataType type, String dataFormat) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "the cuDNN rows belong to the CUDA artifact");
        final boolean nchw = Conv2DConfig.NCHW.equals(dataFormat);
        final long batch = 2, inChannels = 4, height = 11, width = 10, outChannels = 6, kernel = 3;
        final long[] xShape = nchw ? new long[] {batch, inChannels, height, width}
                : new long[] {batch, height, width, inChannels};
        final INDArray x = operand(type, xShape);
        final INDArray w = operand(type, kernel, kernel, inChannels, outChannels);
        final INDArray bias = operand(type, outChannels);

        final INDArray expected = conv2d(false, x, w, bias, dataFormat, kernel, 1, 0);
        final INDArray actual = conv2d(true, x, w, bias, dataFormat, kernel, 1, 0);
        // sum |x||w| + |bias|: the same convolution over the absolute operands, in DOUBLE, helpers off.
        final INDArray magnitude = conv2d(false, absoluteDouble(x), absoluteDouble(w), absoluteDouble(bias),
                dataFormat, kernel, 1, 0);
        final String what = "conv2d + bias " + type + " " + dataFormat;
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape mismatch");
        assertEquals(expected.dataType(), actual.dataType(), what + ": dtype mismatch");
        MatmulContractionBound.assertWithin(what, expected, actual,
                MatmulContractionBound.boundFromMagnitude(magnitude, inChannels * kernel * kernel + 1,
                        MatmulContractionBound.unitRoundoff(expected.dataType())));
    }

    @ParameterizedTest(name = "depthwise conv2d + bias {0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    void depthwiseConv2dWithBiasRunsNativeBitForBit(DataType type) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "the cuDNN rows belong to the CUDA artifact");
        final long batch = 2, channels = 4, height = 9, width = 9, kernel = 3;
        final INDArray x = operand(type, batch, channels, height, width);
        // Depthwise weights [kH, kW, iC, depthMultiplier]; the bias holds iC * depthMultiplier values.
        final INDArray w = operand(type, kernel, kernel, channels, 1);
        final INDArray bias = operand(type, channels);
        final INDArray expected = depthwise(false, x, w, bias, kernel);
        final INDArray actual = depthwise(true, x, w, bias, kernel);
        KernelCatalogComparison.assertBitExact("depthwise conv2d + bias " + type
                + " (no cuDNN row: the native op runs with helpers on)", expected, actual);
    }

    private static INDArray depthwise(boolean helpers, INDArray x, INDArray w, INDArray bias, long kernel) {
        return withHelpers(helpers, () -> {
            final SameDiff sd = SameDiff.create();
            final SDVariable xVariable = sd.constant("x", x);
            final SDVariable wVariable = sd.constant("w", w);
            final SDVariable biasVariable = sd.constant("b", bias);
            final Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kernel).kW(kernel).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW)
                    .build();
            sd.cnn().depthWiseConv2d("out", xVariable, wVariable, biasVariable, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }
}
