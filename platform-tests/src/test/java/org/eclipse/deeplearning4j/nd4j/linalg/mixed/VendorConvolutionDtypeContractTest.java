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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.nativeblas.NativeOps;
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
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Exercises cuDNN's homogeneous convolution rows with each storage/compute tuple declared by the shared contract:
 * HALF/BFLOAT16/FLOAT32 accumulate in FLOAT32, DOUBLE accumulates in DOUBLE. BFLOAT16 has a per-device Ampere
 * requirement; unsupported hardware is skipped honestly, while a built cuDNN row that declines a supported fixture
 * fails the intended-engine assertion. Plain CUDA without HAVE_CUDNN is not a cuDNN qualification.
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class VendorConvolutionDtypeContractTest {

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

    static Stream<DataType> convolutionTypes() {
        return Stream.of(DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE);
    }

    private static void assumeCudnnBuilt() {
        assumeTrue(!Nd4j.getEnvironment().isCPU(), "cuDNN convolution requires a CUDA backend");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_CUDNN"),
                "the selected CUDA artifact does not include cuDNN");
    }

    private static void assumeBfloat16Device() {
        int deviceId = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        assumeTrue(deviceId >= 0, "cuDNN BFLOAT16 convolution requires a CUDA operand device");
        NativeOps nativeOps = Nd4j.getNativeOps();
        assumeTrue(nativeOps.getDeviceMajor(deviceId) >= 8,
                "cuDNN BFLOAT16 convolution requires the current operand device to be sm_80+");
    }

    private static INDArray values(DataType type, long... shape) {
        long length = 1;
        for (long dimension : shape) length *= dimension;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 101) / 31.0 - 1.6;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static INDArray conv2d(boolean helpers, INDArray input, INDArray weights, INDArray bias) {
        return withHelpers(helpers, () -> {
            SameDiff sameDiff = SameDiff.create();
            SDVariable x = sameDiff.constant("x", input);
            SDVariable w = sameDiff.constant("w", weights);
            SDVariable b = sameDiff.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(weights.size(2)).kW(weights.size(3)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(WeightsFormat.OIYX)
                    .build();
            sameDiff.cnn().conv2d("out", x, w, b, config);
            return sameDiff.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    private static Map<String, INDArray> gradients(boolean helpers, INDArray input, INDArray weights, INDArray bias,
                                                    INDArray upstream) {
        return withHelpers(helpers, () -> {
            SameDiff sameDiff = SameDiff.create();
            SDVariable x = sameDiff.var("x", input);
            SDVariable w = sameDiff.var("w", weights);
            SDVariable b = sameDiff.var("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(weights.size(2)).kW(weights.size(3)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(WeightsFormat.OIYX)
                    .build();
            SDVariable output = sameDiff.cnn().conv2d("out", x, w, b, config);
            // A constant upstream gradient makes each backward result one contraction, so its bound carries no
            // forward-pass error through a square.
            sameDiff.setLossVariables(sameDiff.sum("loss", output.mul(sameDiff.constant("g", upstream))).name());
            return sameDiff.calculateGradients(Collections.emptyMap(), "x", "w", "b");
        });
    }

    private static INDArray conv3d(boolean helpers, INDArray input, INDArray weights, INDArray bias) {
        return withHelpers(helpers, () -> {
            SameDiff sameDiff = SameDiff.create();
            SDVariable x = sameDiff.constant("x", input);
            SDVariable w = sameDiff.constant("w", weights);
            SDVariable b = sameDiff.constant("b", bias);
            Conv3DConfig config = Conv3DConfig.builder()
                    .kD(weights.size(0)).kH(weights.size(1)).kW(weights.size(2))
                    .sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv3DConfig.NCDHW)
                    .build();
            sameDiff.cnn().conv3d("out", x, w, b, config);
            return sameDiff.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    private static Map<String, INDArray> conv3dGradients(boolean helpers, INDArray input, INDArray weights,
                                                          INDArray bias, INDArray upstream) {
        return withHelpers(helpers, () -> {
            SameDiff sameDiff = SameDiff.create();
            SDVariable x = sameDiff.var("x", input);
            SDVariable w = sameDiff.var("w", weights);
            SDVariable b = sameDiff.var("b", bias);
            Conv3DConfig config = Conv3DConfig.builder()
                    .kD(weights.size(0)).kH(weights.size(1)).kW(weights.size(2))
                    .sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv3DConfig.NCDHW)
                    .build();
            SDVariable output = sameDiff.cnn().conv3d("out", x, w, b, config);
            sameDiff.setLossVariables(sameDiff.sum("loss", output.mul(sameDiff.constant("g", upstream))).name());
            return sameDiff.calculateGradients(Collections.emptyMap(), "x", "w", "b");
        });
    }

    private static INDArray depthwiseConv2d(boolean helpers, INDArray input, INDArray weights, INDArray bias) {
        return withHelpers(helpers, () -> {
            SameDiff sameDiff = SameDiff.create();
            SDVariable x = sameDiff.constant("x", input);
            SDVariable w = sameDiff.constant("dw", weights);
            SDVariable b = sameDiff.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(weights.size(0)).kW(weights.size(1)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW)
                    .build();
            sameDiff.cnn().depthWiseConv2d("out", x, w, b, config);
            return sameDiff.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    private static Map<String, INDArray> depthwiseGradients(boolean helpers, INDArray input, INDArray weights,
                                                             INDArray bias, INDArray upstream) {
        return withHelpers(helpers, () -> {
            SameDiff sameDiff = SameDiff.create();
            SDVariable x = sameDiff.var("x", input);
            SDVariable w = sameDiff.var("dw", weights);
            SDVariable b = sameDiff.var("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(weights.size(0)).kW(weights.size(1)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW)
                    .build();
            SDVariable output = sameDiff.cnn().depthWiseConv2d("out", x, w, b, config);
            sameDiff.setLossVariables(sameDiff.sum("loss", output.mul(sameDiff.constant("g", upstream))).name());
            return sameDiff.calculateGradients(Collections.emptyMap(), "x", "dw", "b");
        });
    }

    private static boolean helperRan(String op, Runnable body) {
        return HelperEngineTiming.helperRanOn(op, HelperEngineTiming.CUDA, body);
    }

    private static Map<String, String> delegationCensus() {
        Map<String, String> states = new HashMap<>();
        Matcher matcher = Pattern.compile(
                "^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$", Pattern.MULTILINE)
                .matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (matcher.find()) states.putIfAbsent(matcher.group(1) + " " + matcher.group(3), matcher.group(4));
        return states;
    }

    private static void assertDerived(String op, DataType type) {
        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager " + op),
                op + " " + type + " should be a derived central convolution row: " + states);
    }

    @ParameterizedTest(name = "cuDNN conv2d forward/backward storage={0}")
    @MethodSource("convolutionTypes")
    void cudnnConvolutionRowsExecuteForDeclaredStorageTypes(DataType type) {
        assumeCudnnBuilt();

        long batch = 1, inputChannels = 2, outputChannels = 3, height = 6, width = 7, kH = 2, kW = 3;
        INDArray input = values(type, batch, inputChannels, height, width);
        INDArray weights = values(type, outputChannels, inputChannels, kH, kW);
        INDArray bias = values(type, outputChannels);
        if (type == DataType.BFLOAT16) assumeBfloat16Device();
        String what = "cuDNN conv2d " + type;

        INDArray nativeOutput = conv2d(false, input, weights, bias);
        INDArray[] helperOutput = new INDArray[1];
        boolean forwardRan = helperRan("conv2d", () -> helperOutput[0] = conv2d(true, input, weights, bias));
        assertTrue(forwardRan, what + ": the intended cuDNN convolution engine did not run");
        assertWithinContraction(nativeOutput, helperOutput[0],
                conv2d(false, absoluteDouble(input), absoluteDouble(weights), absoluteDouble(bias)),
                inputChannels * kH * kW + 1, type, what);
        assertDerived("conv2d", type);

        INDArray upstream = values(type, nativeOutput.shape());
        Map<String, INDArray> nativeGradients = gradients(false, input, weights, bias, upstream);
        @SuppressWarnings("unchecked")
        Map<String, INDArray>[] helperGradients = new Map[1];
        boolean backwardRan = helperRan("conv2d_bp",
                () -> helperGradients[0] = gradients(true, input, weights, bias, upstream));
        assertTrue(backwardRan, what + ": the intended cuDNN convolution-backward engine did not run");
        // gradX sums outputChannels * kH * kW products; gradW and gradB sum one product per output position.
        long positions = batch * (height - kH + 1) * (width - kW + 1);
        assertGradientsWithinContraction(nativeGradients, helperGradients[0],
                gradients(false, absoluteDouble(input), absoluteDouble(weights), absoluteDouble(bias),
                        absoluteDouble(upstream)),
                new String[]{"x", "w", "b"}, new long[]{outputChannels * kH * kW, positions, positions}, type,
                what);
        assertDerived("conv2d_bp", type);
    }

    @ParameterizedTest(name = "cuDNN conv3dnew forward/backward storage={0}")
    @MethodSource("convolutionTypes")
    void cudnnConv3dRowsExecuteForDeclaredStorageTypes(DataType type) {
        assumeCudnnBuilt();

        long batch = 1, inputChannels = 2, outputChannels = 3, depth = 4, height = 5, width = 6;
        long kD = 2, kH = 2, kW = 3;
        INDArray input = values(type, batch, inputChannels, depth, height, width);
        INDArray weights = values(type, kD, kH, kW, inputChannels, outputChannels);
        INDArray bias = values(type, outputChannels);
        if (type == DataType.BFLOAT16) assumeBfloat16Device();
        String what = "cuDNN conv3dnew " + type;

        INDArray nativeOutput = conv3d(false, input, weights, bias);
        INDArray[] helperOutput = new INDArray[1];
        boolean forwardRan = helperRan("conv3dnew", () -> helperOutput[0] = conv3d(true, input, weights, bias));
        assertTrue(forwardRan, what + ": the intended cuDNN convolution engine did not run");
        assertWithinContraction(nativeOutput, helperOutput[0],
                conv3d(false, absoluteDouble(input), absoluteDouble(weights), absoluteDouble(bias)),
                inputChannels * kD * kH * kW + 1, type, what);
        assertDerived("conv3dnew", type);

        INDArray upstream = values(type, nativeOutput.shape());
        Map<String, INDArray> nativeGradients = conv3dGradients(false, input, weights, bias, upstream);
        @SuppressWarnings("unchecked")
        Map<String, INDArray>[] helperGradients = new Map[1];
        boolean backwardRan = helperRan("conv3dnew_bp",
                () -> helperGradients[0] = conv3dGradients(true, input, weights, bias, upstream));
        assertTrue(backwardRan, what + ": the intended cuDNN convolution-backward engine did not run");
        // gradX sums outputChannels * kD * kH * kW products; gradW and gradB sum one product per output position.
        long positions = batch * (depth - kD + 1) * (height - kH + 1) * (width - kW + 1);
        assertGradientsWithinContraction(nativeGradients, helperGradients[0],
                conv3dGradients(false, absoluteDouble(input), absoluteDouble(weights), absoluteDouble(bias),
                        absoluteDouble(upstream)),
                new String[]{"x", "w", "b"}, new long[]{outputChannels * kD * kH * kW, positions, positions}, type,
                what);
        assertDerived("conv3dnew_bp", type);
    }

    @ParameterizedTest(name = "cuDNN depthwise_conv2d forward/backward storage={0}")
    @MethodSource("convolutionTypes")
    void cudnnDepthwiseConvolutionRowsExecuteForDeclaredStorageTypes(DataType type) {
        assumeCudnnBuilt();

        long batch = 1, inputChannels = 2, height = 7, width = 8, multiplier = 1, kH = 2, kW = 3;
        INDArray input = values(type, batch, inputChannels, height, width);
        INDArray weights = values(type, kH, kW, inputChannels, multiplier);
        INDArray bias = values(type, inputChannels * multiplier);
        if (type == DataType.BFLOAT16) assumeBfloat16Device();
        String what = "cuDNN depthwise_conv2d " + type;

        INDArray nativeOutput = depthwiseConv2d(false, input, weights, bias);
        INDArray[] helperOutput = new INDArray[1];
        boolean forwardRan = helperRan("depthwise_conv2d",
                () -> helperOutput[0] = depthwiseConv2d(true, input, weights, bias));
        assertTrue(forwardRan, what + ": the intended cuDNN depthwise engine did not run");
        assertWithinContraction(nativeOutput, helperOutput[0],
                depthwiseConv2d(false, absoluteDouble(input), absoluteDouble(weights), absoluteDouble(bias)),
                kH * kW + 1, type, what);
        assertDerived("depthwise_conv2d", type);

        INDArray upstream = values(type, nativeOutput.shape());
        Map<String, INDArray> nativeGradients = depthwiseGradients(false, input, weights, bias, upstream);
        @SuppressWarnings("unchecked")
        Map<String, INDArray>[] helperGradients = new Map[1];
        boolean backwardRan = helperRan("depthwise_conv2d_bp",
                () -> helperGradients[0] = depthwiseGradients(true, input, weights, bias, upstream));
        assertTrue(backwardRan, what + ": the intended cuDNN depthwise-backward engine did not run");
        // gradX sums multiplier * kH * kW products; gradW and gradB sum one product per output position.
        long positions = batch * (height - kH + 1) * (width - kW + 1);
        assertGradientsWithinContraction(nativeGradients, helperGradients[0],
                depthwiseGradients(false, absoluteDouble(input), absoluteDouble(weights), absoluteDouble(bias),
                        absoluteDouble(upstream)),
                new String[]{"x", "dw", "b"}, new long[]{multiplier * kH * kW, positions, positions}, type, what);
        assertDerived("depthwise_conv2d_bp", type);
    }

    private static INDArray absoluteDouble(INDArray arr) {
        return Transforms.abs(arr.castTo(DataType.DOUBLE), true);
    }

    /**
     * The vendor's summation order is not exposed by the API, so a convolution is held to the contraction envelope
     * ({@link MatmulContractionBound}, ADR-0184 decision 5) instead of to native's fold: {@code magnitude} is
     * {@code sum |x||w| (+ |bias|)} per element, from the same graph over the absolute operands in DOUBLE, and
     * {@code products} bounds the terms one element accumulates. HALF, BFLOAT16 and FLOAT32 accumulate in FLOAT32
     * and DOUBLE in DOUBLE; the storage type's unit roundoff scales the output rounding. Shape and dtype stay exact.
     */
    private static void assertWithinContraction(INDArray expected, INDArray actual, INDArray magnitude,
                                                long products, DataType type, String what) {
        assertEquals(type, expected.dataType(), what + ": native dtype");
        assertEquals(type, actual.dataType(), what + ": cuDNN dtype");
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        MatmulContractionBound.assertWithin(what, expected, actual, MatmulContractionBound.boundFromMagnitude(
                magnitude, products, MatmulContractionBound.unitRoundoff(type)));
    }

    private static void assertGradientsWithinContraction(Map<String, INDArray> expected, Map<String, INDArray> actual,
                                                         Map<String, INDArray> magnitude, String[] names,
                                                         long[] products, DataType type, String what) {
        for (int i = 0; i < names.length; i++)
            assertWithinContraction(expected.get(names[i]), actual.get(names[i]), magnitude.get(names[i]), products[i],
                    type, what + " grad(" + names[i] + ")");
    }
}
