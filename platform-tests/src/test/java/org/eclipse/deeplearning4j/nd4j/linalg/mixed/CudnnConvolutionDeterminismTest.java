/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The cuDNN numerics policy of ADR-0184 decision 5 ({@code platform/cudnn/cudnnNumerics.h}: no TF32 math type, a
 * convolution algorithm or engine config admitted only when it is deterministic) returns the same bits on every run.
 * The case is the convolution's filter gradient, the call whose atomics-based cuDNN algorithms are the classic source
 * of a result that changes from run to run: {@code conv2d_bp} over overlapping windows, so the gradient of every
 * weight accumulates many products and a different accumulation order changes a bit. It runs several times over
 * identical inputs with helpers on, and every run must equal the first bit for bit (both the input gradient and the
 * filter gradient; the bias gradient is a reduction of the output gradient).
 *
 * <p>This is execution evidence for the policy; that every cuDNN compile site goes through it is the source identity
 * of {@code OneDnnVendorNumericsSourceTest}. It needs the CUDA artifact with cuDNN: it skips, with the reason, on any
 * other backend. Where the cuDNN helper does not admit the call the generic CUDA op runs every time, and equal runs
 * then prove only that op is deterministic; the case still holds the whole path to run-to-run identity.
 *
 * <p>Run with {@code -Dbackend.artifactId=nd4j-cuda-12.9}.
 */
@NativeTag
@Isolated("Toggles the process-wide helper switch")
public class CudnnConvolutionDeterminismTest {

    /** How many times the gradient runs; the first run is the reference every other run is held to. */
    private static final int RUNS = 8;

    private static <T> T withHelpers(Supplier<T> body) {
        final Environment env = Nd4j.getEnvironment();
        final boolean previous = env.helpersAllowed();
        env.allowHelpers(true);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    /** Deterministic operands with both signs and a wide dynamic range, so a changed fold order changes a bit. */
    private static INDArray operand(DataType type, long... shape) {
        long length = 1;
        for (long extent : shape) length *= extent;
        final double[] values = new double[Math.toIntExact(length)];
        for (int i = 0; i < values.length; i++) {
            final double t = ((i * 37) % 997) / 997.0;
            values[i] = (t * 2.0 - 1.0) * (i % 3 == 0 ? 1.0 : (i % 3 == 1 ? 8.0 : 1.0 / 64.0));
        }
        return Nd4j.createFromArray(values).castTo(type).reshape(shape);
    }

    /** Output extent of a VALID convolution along one axis. */
    private static long validOutput(long input, long kernel, long stride) {
        return (input - kernel) / stride + 1;
    }

    private static INDArray[] convBackward(DataType type, INDArray x, INDArray w, INDArray bias, INDArray gradient,
                                           long kernel, long stride) {
        final SameDiff sd = SameDiff.create();
        final SDVariable xVariable = sd.constant("x", x);
        final SDVariable wVariable = sd.constant("w", w);
        final SDVariable biasVariable = sd.constant("b", bias);
        final SDVariable gradientVariable = sd.constant("g", gradient);
        final Conv2DConfig config = Conv2DConfig.builder()
                .kH(kernel).kW(kernel).sH(stride).sW(stride).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .build();
        final SDVariable[] outputs = new Conv2DDerivative(sd,
                new SDVariable[] {xVariable, wVariable, biasVariable, gradientVariable}, config).outputVariables();
        final String[] names = new String[outputs.length];
        for (int i = 0; i < outputs.length; ++i) names[i] = outputs[i].name();
        final INDArray[] results = new INDArray[names.length];
        for (int i = 0; i < names.length; ++i)
            results[i] = sd.outputSingle(Collections.emptyMap(), names[i]).dup();
        assertEquals(outputs.length, results.length, "conv2d_bp outputs of " + type);
        return results;
    }

    @ParameterizedTest(name = "conv2d_bp {0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF"})
    void conv2dBackwardIsRunToRunIdentical(DataType type) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "the cuDNN policy belongs to the CUDA artifact");
        final long batch = 4, inChannels = 3, height = 17, width = 17, outChannels = 5, kernel = 5, stride = 1;
        final long outH = validOutput(height, kernel, stride), outW = validOutput(width, kernel, stride);
        final INDArray x = operand(type, batch, inChannels, height, width);
        final INDArray w = operand(type, kernel, kernel, inChannels, outChannels);
        final INDArray bias = operand(type, outChannels);
        final INDArray gradient = operand(type, batch, outChannels, outH, outW);

        final INDArray[] first = withHelpers(() -> convBackward(type, x, w, bias, gradient, kernel, stride));
        for (int run = 1; run < RUNS; run++) {
            final INDArray[] again = withHelpers(() -> convBackward(type, x, w, bias, gradient, kernel, stride));
            assertEquals(first.length, again.length, "the number of gradients changed between runs");
            for (int output = 0; output < first.length; output++) {
                KernelCatalogComparison.assertBitExact("conv2d_bp " + type + " gradient " + output + ", run " + run
                        + " against run 0", first[output], again[output]);
            }
        }
    }
}
