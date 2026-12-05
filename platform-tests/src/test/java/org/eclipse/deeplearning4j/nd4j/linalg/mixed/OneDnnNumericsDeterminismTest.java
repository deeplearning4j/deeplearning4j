/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The oneDNN numerics configuration of ADR-0184 decision 5 ({@code graph/kernelspec/OneDnnNumerics.*}: strict fpmath,
 * strict accumulation, deterministic) produces the same bits on every run. Each case runs one oneDNN platform-helper
 * row several times over identical inputs, with helpers on, and requires every run to equal the first bit for bit:
 * conv2d (every weights format), matmul and a floating reduce_sum. A run that differed from the first would mean a
 * primitive was dispatched on a path whose result depends on something other than its inputs (a process-global
 * default such as {@code ONEDNN_DEFAULT_FPMATH_MODE}, or an implementation chosen per run), which is what the central
 * helper exists to rule out.
 *
 * <p>This is execution evidence for the configuration; that every vendor compile site goes through the helper is the
 * source identity of {@code OneDnnVendorNumericsSourceTest}. It needs the CPU backend built with oneDNN: on any other
 * backend, and where the helper does not admit the call, every run is the generic native op, and equal runs prove only
 * that native is deterministic, so the cases skip when the backend is not the CPU one.
 */
@Isolated("Toggles the process-wide helper switch")
public class OneDnnNumericsDeterminismTest {

    /** How many times each row runs; the first run is the reference every other run is held to. */
    private static final int RUNS = 6;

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

    private static long[] weightsShape(WeightsFormat format, long kH, long kW, long inChannels, long outChannels) {
        switch (format) {
            case YXIO: return new long[] {kH, kW, inChannels, outChannels};
            case OIYX: return new long[] {outChannels, inChannels, kH, kW};
            case OYXI: return new long[] {outChannels, kH, kW, inChannels};
            default: throw new IllegalArgumentException("Unhandled WeightsFormat " + format);
        }
    }

    /** Runs {@code run} {@link #RUNS} times and requires every output to equal the first bit for bit. */
    private static void assertRunsIdentical(String what, Supplier<INDArray> run) {
        final INDArray first = withHelpers(run);
        for (int i = 1; i < RUNS; i++) {
            KernelCatalogComparison.assertBitExact(what + ", run " + i + " against run 0", first, withHelpers(run));
        }
    }

    @ParameterizedTest(name = "conv2d {0}")
    @EnumSource(WeightsFormat.class)
    void conv2dIsRunToRunIdentical(WeightsFormat weightsFormat) {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "the oneDNN platform helpers belong to the CPU backend");
        final long batch = 2, inChannels = 3, height = 9, width = 8, outChannels = 5, kernel = 3;
        for (DataType type : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
            final INDArray x = operand(type, batch, inChannels, height, width);
            final INDArray w = operand(type, weightsShape(weightsFormat, kernel, kernel, inChannels, outChannels));
            final INDArray bias = operand(type, outChannels);
            assertRunsIdentical("conv2d " + weightsFormat + " " + type, () -> {
                final SameDiff sd = SameDiff.create();
                final SDVariable xVariable = sd.constant("x", x);
                final SDVariable wVariable = sd.constant("w", w);
                final SDVariable biasVariable = sd.constant("b", bias);
                final Conv2DConfig config = Conv2DConfig.builder()
                        .kH(kernel).kW(kernel).sH(1).sW(1).pH(1).pW(1).dH(1).dW(1)
                        .paddingMode(PaddingMode.VALID)
                        .dataFormat(Conv2DConfig.NCHW)
                        .weightsFormat(weightsFormat)
                        .build();
                sd.cnn().conv2d("out", xVariable, wVariable, biasVariable, config);
                return sd.outputSingle(Collections.emptyMap(), "out").dup();
            });
        }
    }

    @ParameterizedTest(name = "matmul {0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    void matmulIsRunToRunIdentical(DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "the oneDNN platform helpers belong to the CPU backend");
        // K is long enough that the accumulation order is observable, and unequal to the other extents.
        final INDArray a = operand(type, 17, 257);
        final INDArray b = operand(type, 257, 13);
        assertRunsIdentical("matmul " + type, () -> a.mmul(b).dup());
    }

    @ParameterizedTest(name = "reduce_sum {0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    void reduceSumIsRunToRunIdentical(DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "the oneDNN platform helpers belong to the CPU backend");
        final INDArray x = operand(type, 7, 1031);
        assertRunsIdentical("reduce_sum over the last axis " + type, () -> x.sum(1).dup());
        assertRunsIdentical("reduce_sum over the first axis " + type, () -> x.sum(0).dup());
    }
}
