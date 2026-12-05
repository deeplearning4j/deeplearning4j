/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Causal-padding contract checks for the cuDNN and MIOpen derived convolution rows. These fixtures exercise the
 * direct conv2d/depthwise forward and SameDiff backprop paths, then the causal sconv2d, which has no MIOpen row and
 * runs natively. They deliberately
 * test only registered storage types: the central cuDNN row currently declares FLOAT32, while MIOpen declares
 * FLOAT32/HALF with FLOAT32 compute. The cuDNN primitive's broader operand checks do not widen its row schema; that
 * is a separate central mapping/schema widening debt, not evidence provided by this FLOAT32 fixture. The distinct
 * stateful causal_conv1d op is not invoked or represented here.
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class VendorCausalConvolutionContractTest {

    private enum Vendor {
        CUDNN(HelperEngineTiming.CUDA, "HAVE_CUDNN", "cudnn_delegation_eager"),
        MIOPEN(HelperEngineTiming.ZLUDA_AMD, "HAVE_MIOPEN", "miopen_delegation_eager");

        private final String engine;
        private final String buildFlag;
        private final String censusProfile;

        Vendor(String engine, String buildFlag, String censusProfile) {
            this.engine = engine;
            this.buildFlag = buildFlag;
            this.censusProfile = censusProfile;
        }
    }

    private static <T> T withHelpers(boolean allowed, Supplier<T> body) {
        Environment environment = Nd4j.getEnvironment();
        boolean previous = environment.helpersAllowed();
        environment.allowHelpers(allowed);
        try {
            return body.get();
        } finally {
            environment.allowHelpers(previous);
        }
    }

    private static Stream<Arguments> vendorStorageTypes() {
        return Stream.of(
                Arguments.of(Vendor.CUDNN, DataType.FLOAT),
                Arguments.of(Vendor.MIOPEN, DataType.FLOAT),
                Arguments.of(Vendor.MIOPEN, DataType.HALF));
    }

    /** Only skip if the selected backend does not include the requested vendor implementation. */
    private static void assumeVendorBuilt(Vendor vendor) {
        assumeTrue(!Nd4j.getEnvironment().isCPU(), vendor + " requires a GPU backend");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), vendor.buildFlag),
                vendor + " is not compiled into the selected backend artifact (" + vendor.buildFlag + ")");
    }

    private static boolean helperRan(Vendor vendor, String op, Runnable body) {
        return HelperEngineTiming.helperRanOn(op, vendor.engine, body);
    }

    private static Map<String, String> delegationCensus() {
        Map<String, String> states = new HashMap<>();
        Matcher matcher = Pattern.compile(
                "^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$", Pattern.MULTILINE)
                .matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (matcher.find()) states.putIfAbsent(matcher.group(1) + " " + matcher.group(3), matcher.group(4));
        return states;
    }

    private static void assertDerived(Vendor vendor, String op) {
        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get(vendor.censusProfile + " " + op),
                vendor + " " + op + " should be DERIVED in the eager-delegation census: " + states);
    }

    private static INDArray values(DataType type, long... shape) {
        long length = 1;
        for (long dimension : shape) length *= dimension;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 101) / 67.0 - 0.72;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static INDArray convWeights(DataType type, long outputChannels, long inputChannels, long kH, long kW) {
        return values(type, outputChannels, inputChannels, kH, kW);
    }

    private static INDArray causalConv2d(boolean helpers, INDArray x, INDArray weights, INDArray bias) {
        return withHelpers(helpers, () -> {
            SameDiff sameDiff = SameDiff.create();
            SDVariable xVar = sameDiff.constant("x", x);
            SDVariable wVar = sameDiff.constant("w", weights);
            SDVariable bVar = sameDiff.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(weights.size(2)).kW(weights.size(3)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.CAUSAL)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(WeightsFormat.OIYX)
                    .build();
            sameDiff.cnn().conv2d("out", xVar, wVar, bVar, config);
            return sameDiff.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    private static Map<String, INDArray> causalConv2dGradients(boolean helpers, INDArray x, INDArray weights,
                                                               INDArray bias, INDArray upstream) {
        return withHelpers(helpers, () -> {
            SameDiff sameDiff = SameDiff.create();
            SDVariable xVar = sameDiff.var("x", x);
            SDVariable wVar = sameDiff.var("w", weights);
            SDVariable bVar = sameDiff.var("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(weights.size(2)).kW(weights.size(3)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.CAUSAL)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(WeightsFormat.OIYX)
                    .build();
            SDVariable output = sameDiff.cnn().conv2d("out", xVar, wVar, bVar, config);
            // A constant upstream gradient makes each backward result one contraction, so its bound carries no
            // forward-pass error through a square.
            sameDiff.setLossVariables(sameDiff.sum("loss", output.mul(sameDiff.constant("g", upstream))).name());
            return sameDiff.calculateGradients(Collections.emptyMap(), "x", "w", "b");
        });
    }

    @ParameterizedTest(name = "{0} causal conv2d forward/backward {1}")
    @MethodSource("vendorStorageTypes")
    void causalConv2dForwardAndBackwardUseVendorContract(Vendor vendor, DataType type) {
        assumeVendorBuilt(vendor);
        long batch = 1, inputChannels = 2, outputChannels = 3, height = 6, width = 7, kH = 3, kW = 2;
        INDArray x = values(type, batch, inputChannels, height, width);
        INDArray weights = convWeights(type, outputChannels, inputChannels, kH, kW);
        INDArray bias = values(type, outputChannels);

        INDArray nativeOutput = causalConv2d(false, x, weights, bias);
        INDArray[] helperOutput = new INDArray[1];
        boolean forwardRan = helperRan(vendor, "conv2d",
                () -> helperOutput[0] = causalConv2d(true, x, weights, bias));
        assertTrue(forwardRan, vendor + " causal conv2d " + type + " did not execute on " + vendor.engine);
        assertWithinContraction(nativeOutput, helperOutput[0],
                causalConv2d(false, absoluteDouble(x), absoluteDouble(weights), absoluteDouble(bias)),
                inputChannels * kH * kW + 1, vendor + " causal conv2d " + type);
        assertDerived(vendor, "conv2d");

        INDArray upstream = values(type, nativeOutput.shape());
        Map<String, INDArray> nativeGradients = causalConv2dGradients(false, x, weights, bias, upstream);
        @SuppressWarnings("unchecked")
        Map<String, INDArray>[] helperGradients = new Map[1];
        boolean backwardRan = helperRan(vendor, "conv2d_bp",
                () -> helperGradients[0] = causalConv2dGradients(true, x, weights, bias, upstream));
        assertTrue(backwardRan, vendor + " causal conv2d_bp " + type + " did not execute on " + vendor.engine);
        // gradX sums outputChannels * kH * kW products; gradW and gradB sum one product per output position.
        long positions = batch * height * width;
        assertGradientsWithinContraction(nativeGradients, helperGradients[0],
                causalConv2dGradients(false, absoluteDouble(x), absoluteDouble(weights), absoluteDouble(bias),
                        absoluteDouble(upstream)),
                new String[]{"x", "w", "b"}, new long[]{outputChannels * kH * kW, positions, positions},
                vendor + " causal conv2d");
        assertDerived(vendor, "conv2d_bp");
    }

    private static INDArray depthwiseConv2d(boolean helpers, INDArray x, INDArray weights, INDArray bias) {
        return withHelpers(helpers, () -> {
            SameDiff sameDiff = SameDiff.create();
            SDVariable xVar = sameDiff.constant("x", x);
            SDVariable wVar = sameDiff.constant("dw", weights);
            SDVariable bVar = sameDiff.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(weights.size(0)).kW(weights.size(1)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.CAUSAL)
                    .dataFormat(Conv2DConfig.NCHW)
                    .build();
            sameDiff.cnn().depthWiseConv2d("out", xVar, wVar, bVar, config);
            return sameDiff.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    private static Map<String, INDArray> depthwiseConv2dGradients(boolean helpers, INDArray x, INDArray weights,
                                                                 INDArray bias, INDArray upstream) {
        return withHelpers(helpers, () -> {
            SameDiff sameDiff = SameDiff.create();
            SDVariable xVar = sameDiff.var("x", x);
            SDVariable wVar = sameDiff.var("dw", weights);
            SDVariable bVar = sameDiff.var("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(weights.size(0)).kW(weights.size(1)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.CAUSAL)
                    .dataFormat(Conv2DConfig.NCHW)
                    .build();
            SDVariable output = sameDiff.cnn().depthWiseConv2d("out", xVar, wVar, bVar, config);
            sameDiff.setLossVariables(sameDiff.sum("loss", output.mul(sameDiff.constant("g", upstream))).name());
            return sameDiff.calculateGradients(Collections.emptyMap(), "x", "dw", "b");
        });
    }

    @ParameterizedTest(name = "{0} causal depthwise_conv2d forward/backward {1}")
    @MethodSource("vendorStorageTypes")
    void causalDepthwiseConv2dForwardAndBackwardUseVendorContract(Vendor vendor, DataType type) {
        assumeVendorBuilt(vendor);
        long batch = 1, inputChannels = 2, height = 7, width = 8, multiplier = 1, kH = 2, kW = 3;
        INDArray x = values(type, batch, inputChannels, height, width);
        INDArray weights = values(type, kH, kW, inputChannels, multiplier);
        INDArray bias = values(type, inputChannels * multiplier);

        INDArray nativeOutput = depthwiseConv2d(false, x, weights, bias);
        INDArray[] helperOutput = new INDArray[1];
        boolean forwardRan = helperRan(vendor, "depthwise_conv2d",
                () -> helperOutput[0] = depthwiseConv2d(true, x, weights, bias));
        assertTrue(forwardRan, vendor + " causal depthwise_conv2d " + type + " did not execute on " + vendor.engine);
        assertWithinContraction(nativeOutput, helperOutput[0],
                depthwiseConv2d(false, absoluteDouble(x), absoluteDouble(weights), absoluteDouble(bias)),
                kH * kW + 1, vendor + " causal depthwise_conv2d " + type);
        assertDerived(vendor, "depthwise_conv2d");

        INDArray upstream = values(type, nativeOutput.shape());
        Map<String, INDArray> nativeGradients = depthwiseConv2dGradients(false, x, weights, bias, upstream);
        @SuppressWarnings("unchecked")
        Map<String, INDArray>[] helperGradients = new Map[1];
        boolean backwardRan = helperRan(vendor, "depthwise_conv2d_bp",
                () -> helperGradients[0] = depthwiseConv2dGradients(true, x, weights, bias, upstream));
        assertTrue(backwardRan,
                vendor + " causal depthwise_conv2d_bp " + type + " did not execute on " + vendor.engine);
        // gradX sums multiplier * kH * kW products; gradW and gradB sum one product per output position.
        long positions = batch * height * width;
        assertGradientsWithinContraction(nativeGradients, helperGradients[0],
                depthwiseConv2dGradients(false, absoluteDouble(x), absoluteDouble(weights), absoluteDouble(bias),
                        absoluteDouble(upstream)),
                new String[]{"x", "dw", "b"}, new long[]{multiplier * kH * kW, positions, positions},
                vendor + " causal depthwise_conv2d");
        assertDerived(vendor, "depthwise_conv2d_bp");
    }

    private static INDArray sconvValues(long[] shape, int stride, int modulus) {
        long length = 1;
        for (long dimension : shape) length *= dimension;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++)
            values[i] = ((i * stride) % modulus) / (modulus / 6.0) - 3.0;
        return Nd4j.createFromArray(values).reshape(shape).castTo(DataType.FLOAT);
    }

    private static INDArray sconv2d(boolean helpers, INDArray x, INDArray depth, INDArray point, INDArray bias) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder("sconv2d")
                .addInputs(x, depth, point, bias)
                .addIntegerArguments(depth.size(0), depth.size(1), 1L, 1L, 0L, 0L, 1L, 1L,
                        2L, 0L, 0L)
                .build())[0].dup());
    }

    /** sconv2d is a depthwise then a pointwise convolution: two MIOpen calls, so no MIOpen row exists for it. */
    @Test
    void miopenCausalSconv2dHasNoVendorRowAndMatchesNative() {
        Vendor vendor = Vendor.MIOPEN;
        assumeVendorBuilt(vendor);
        long batch = 1, inputChannels = 2, outputChannels = 3, height = 7, width = 6, kH = 2, kW = 3;
        INDArray x = sconvValues(new long[]{batch, inputChannels, height, width}, 37, 97);
        INDArray depth = sconvValues(new long[]{kH, kW, inputChannels, 1}, 29, 61);
        INDArray point = sconvValues(new long[]{1, 1, inputChannels, outputChannels}, 17, 43);
        INDArray bias = sconvValues(new long[]{outputChannels}, 11, 23);

        INDArray nativeOutput = sconv2d(false, x, depth, point, bias);
        INDArray[] helperOutput = new INDArray[1];
        boolean helperRan = helperRan(vendor, "sconv2d",
                () -> helperOutput[0] = sconv2d(true, x, depth, point, bias));
        assertFalse(helperRan, "a " + vendor.engine + " helper ran the causal sconv2d, which is two MIOpen convolutions");
        KernelCatalogComparison.assertBitExact("causal sconv2d with helpers on is native", nativeOutput,
                helperOutput[0]);
    }

    private static INDArray absoluteDouble(INDArray arr) {
        return Transforms.abs(arr.castTo(DataType.DOUBLE), true);
    }

    /**
     * The vendor's summation order is not exposed by the API, so a convolution is held to the contraction envelope
     * ({@link MatmulContractionBound}, ADR-0184 decision 5) instead of to native's fold: {@code magnitude} is
     * {@code sum |x||w| (+ |bias|)} per element, from the same graph over the absolute operands in DOUBLE, and
     * {@code products} bounds the terms one element accumulates. Shape and dtype stay exact.
     */
    private static void assertWithinContraction(INDArray expected, INDArray actual, INDArray magnitude,
                                                long products, String what) {
        assertEquals(expected.dataType(), actual.dataType(), what + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        MatmulContractionBound.assertWithin(what, expected, actual, MatmulContractionBound.boundFromMagnitude(
                magnitude, products, MatmulContractionBound.unitRoundoff(expected.dataType())));
    }

    private static void assertGradientsWithinContraction(Map<String, INDArray> expected, Map<String, INDArray> actual,
                                                         Map<String, INDArray> magnitude, String[] names,
                                                         long[] products, String what) {
        for (int i = 0; i < names.length; i++)
            assertWithinContraction(expected.get(names[i]), actual.get(names[i]), magnitude.get(names[i]), products[i],
                    what + " grad(" + names[i] + ")");
    }
}
