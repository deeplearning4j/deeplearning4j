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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * conv1d/conv2d/depthwise_conv2d advertise an integer input (DECLARE_TYPES: ANY / ALL_FLOATS+ALL_INTS+QINT8/QINT16)
 * but the CPU/CUDA im2col+GEMM kernels used to only dispatch SD_FLOAT_TYPES, so an integer input threw at runtime,
 * and the ops' own DECLARE_SHAPE_FN allocated the output in the input's (integer) dtype instead of the weights'
 * floating dtype -- which would have silently truncated the convolution product back to an integer once the kernel
 * dispatch was widened. Each case here checks that an integer input produces the exact same floating result as
 * running the identical convolution on {@code input.castTo(weightType)} -- the semantics MmulHelper's mixed-dtype
 * GEMM already uses for conv3dnew (ops::helpers::mixedGemmComputeType promotes any int+float operand mix to the
 * floating compute type).
 */
public class ConvIntegerInputNativeTest {

    private static final DataType[] INTEGER_INPUT_TYPES =
            {DataType.INT32, DataType.INT64, DataType.INT8, DataType.UINT8};
    private static final DataType[] FLOAT_WEIGHT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF};

    private static double[] toleranceFor(DataType weightType) {
        if (weightType == DataType.DOUBLE) return new double[]{1e-9, 1e-9};
        if (weightType == DataType.HALF) return new double[]{2e-2, 2e-2};
        return new double[]{1e-4, 1e-4};
    }

    private static INDArray intValues(DataType type, long... shape) {
        long length = 1;
        for (long dimension : shape) length *= dimension;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) {
            if (type == DataType.UINT8) {
                values[i] = (i * 53) % 200;          // 0..199, within UINT8's 0..255
            } else if (type == DataType.INT8) {
                values[i] = ((i * 53) % 200) - 100;  // -100..99, within INT8's -128..127
            } else {
                values[i] = ((i * 53) % 400) - 200;  // -200..199
            }
        }
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static INDArray floatValues(DataType type, long... shape) {
        long length = 1;
        for (long dimension : shape) length *= dimension;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 101) / 31.0 - 1.6;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static void assertConvClose(INDArray oracle, INDArray actual, DataType weightType, String what) {
        assertEquals(weightType, oracle.dataType(), what + ": oracle dtype");
        assertEquals(weightType, actual.dataType(), what + ": actual dtype");
        assertArrayEquals(oracle.shape(), actual.shape(), what + ": shape");
        double[] tolerance = toleranceFor(weightType);
        double[] oracleValues = oracle.castTo(DataType.DOUBLE).data().asDouble();
        double[] actualValues = actual.castTo(DataType.DOUBLE).data().asDouble();
        assertEquals(oracleValues.length, actualValues.length, what + ": length");
        for (int i = 0; i < oracleValues.length; i++) {
            double bound = Math.max(tolerance[0] * Math.abs(oracleValues[i]), tolerance[1]);
            assertTrue(Math.abs(oracleValues[i] - actualValues[i]) <= bound,
                    what + " @ " + i + ": oracle=" + oracleValues[i] + " actual=" + actualValues[i]
                            + " bound=" + bound);
        }
    }

    static Stream<Arguments> conv2dMatrix() {
        List<Arguments> args = new ArrayList<>();
        for (DataType inputType : INTEGER_INPUT_TYPES) {
            for (DataType weightType : FLOAT_WEIGHT_TYPES) {
                for (boolean nchw : new boolean[]{true, false}) {
                    for (boolean withBias : new boolean[]{true, false}) {
                        args.add(Arguments.of(inputType, weightType, nchw, withBias));
                    }
                }
            }
        }
        return args.stream();
    }

    static Stream<Arguments> conv1dMatrix() {
        List<Arguments> args = new ArrayList<>();
        for (DataType inputType : INTEGER_INPUT_TYPES) {
            for (DataType weightType : FLOAT_WEIGHT_TYPES) {
                for (boolean withBias : new boolean[]{true, false}) {
                    args.add(Arguments.of(inputType, weightType, withBias));
                }
            }
        }
        return args.stream();
    }

    @ParameterizedTest(name = "conv2d input={0} weight={1} nchw={2} bias={3}")
    @MethodSource("conv2dMatrix")
    void conv2dIntegerInputMatchesCastOracle(DataType inputType, DataType weightType, boolean nchw,
                                              boolean withBias) {
        long batch = 2, inChannels = 3, outChannels = 2, height = 7, width = 6, kH = 3, kW = 2;
        long[] inputShape = nchw ? new long[]{batch, inChannels, height, width}
                                  : new long[]{batch, height, width, inChannels};

        // SAME padding + dilation > 1, exercised by every case in this matrix.
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(2).dW(2)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(nchw ? Conv2DConfig.NCHW : Conv2DConfig.NHWC)
                .build();

        INDArray input = intValues(inputType, inputShape);
        INDArray weights = floatValues(weightType, kH, kW, inChannels, outChannels);
        INDArray bias = withBias ? floatValues(weightType, outChannels) : null;
        INDArray oracleInput = input.castTo(weightType);

        INDArray actual = withBias ? Nd4j.cnn().conv2d(input, weights, bias, config)
                                    : Nd4j.cnn().conv2d(input, weights, config);
        INDArray oracle = withBias ? Nd4j.cnn().conv2d(oracleInput, weights, bias, config)
                                    : Nd4j.cnn().conv2d(oracleInput, weights, config);

        assertConvClose(oracle, actual, weightType,
                "conv2d input=" + inputType + " weight=" + weightType + " nchw=" + nchw + " bias=" + withBias);
    }

    @ParameterizedTest(name = "conv1d input={0} weight={1} bias={2}")
    @MethodSource("conv1dMatrix")
    void conv1dIntegerInputMatchesCastOracle(DataType inputType, DataType weightType, boolean withBias) {
        long batch = 2, inChannels = 3, outChannels = 2, width = 9, k = 3;
        long[] inputShape = {batch, width, inChannels};

        // SAME padding + dilation > 1, exercised by every case in this matrix.
        Conv1DConfig config = Conv1DConfig.builder()
                .k(k).s(1).p(0).d(2)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv1DConfig.NWC)
                .build();

        INDArray input = intValues(inputType, inputShape);
        INDArray weights = floatValues(weightType, k, inChannels, outChannels);
        INDArray bias = withBias ? floatValues(weightType, outChannels) : null;
        INDArray oracleInput = input.castTo(weightType);

        INDArray actual = withBias ? Nd4j.cnn().conv1d(input, weights, bias, config)
                                    : Nd4j.cnn().conv1d(input, weights, config);
        INDArray oracle = withBias ? Nd4j.cnn().conv1d(oracleInput, weights, bias, config)
                                    : Nd4j.cnn().conv1d(oracleInput, weights, config);

        assertConvClose(oracle, actual, weightType,
                "conv1d input=" + inputType + " weight=" + weightType + " bias=" + withBias);
    }

    /**
     * depthwise_conv2d's own DECLARE_SHAPE_FN already allocated output in the weights' floating type, but the CPU
     * and CUDA depthwiseConv2d_ kernels, and sconv2d_'s intermediate depthwise-stage buffer, were the same
     * SD_FLOAT_TYPES-only / input->dataType()-typed mismatch as conv2d -- see
     * ops/declarable/helpers/{cpu,cuda}/convolutions_depthwiseConv2d.* and convolutions_sconv2d.*.
     */
    @ParameterizedTest(name = "depthwise_conv2d input={0}")
    @MethodSource("integerInputTypesSource")
    void depthwiseConv2dIntegerInputMatchesCastOracle(DataType inputType) {
        DataType weightType = DataType.FLOAT;
        long batch = 2, inChannels = 3, multiplier = 2, height = 7, width = 6, kH = 3, kW = 2;
        long[] inputShape = {batch, inChannels, height, width};

        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(2).dW(2)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv2DConfig.NCHW)
                .build();

        INDArray input = intValues(inputType, inputShape);
        INDArray weights = floatValues(weightType, kH, kW, inChannels, multiplier);
        INDArray bias = floatValues(weightType, inChannels * multiplier);
        INDArray oracleInput = input.castTo(weightType);

        INDArray actual = Nd4j.cnn().depthWiseConv2d(input, weights, bias, config);
        INDArray oracle = Nd4j.cnn().depthWiseConv2d(oracleInput, weights, bias, config);

        assertConvClose(oracle, actual, weightType, "depthwise_conv2d input=" + inputType);
    }

    static Stream<DataType> integerInputTypesSource() {
        return Stream.of(INTEGER_INPUT_TYPES);
    }

    // ---- F2: sconv2d / deconv2d intermediate-buffer narrowing (no prior proving test) ----

    private static final DataType[] SCONV_DECONV_INPUT_TYPES = {DataType.INT32, DataType.UINT8};

    static Stream<DataType> sconvDeconvInputTypesSource() {
        return Stream.of(SCONV_DECONV_INPUT_TYPES);
    }

    /**
     * Asserts at least one element is not integer-valued, so a truncating integer intermediate buffer
     * (sconv2d's outputDepth, deconv2d's columns) would fail this even if dtype/shape assertions passed.
     */
    private static void assertHasFractionalValues(INDArray array, String what) {
        double[] values = array.castTo(DataType.DOUBLE).data().asDouble();
        boolean hasFractional = false;
        for (double value : values) {
            if (Math.abs(value - Math.rint(value)) > 1e-3) {
                hasFractional = true;
                break;
            }
        }
        assertTrue(hasFractional, what + ": expected at least one fractional (non-integer-truncated) result");
    }

    /**
     * sconv2d's depthwise-stage intermediate (outputDepth) used to be allocated in weightsDepth's own
     * dtype (ops/declarable/helpers/{cpu,cuda}/convolutions_sconv2d.*), which narrows a FLOAT input paired
     * with narrower float weights; it is now helpers::matmulOutputType(input, weightsDepth). This exercises
     * both stages (depthwise + pointwise) together, the branch R1 left untested.
     */
    @ParameterizedTest(name = "sconv2d input={0}")
    @MethodSource("sconvDeconvInputTypesSource")
    void sconv2dIntegerInputMatchesCastOracle(DataType inputType) {
        DataType weightType = DataType.FLOAT;
        long batch = 2, inChannels = 3, multiplier = 2, outChannels = 4, height = 7, width = 6, kH = 3, kW = 2;
        long[] inputShape = {batch, inChannels, height, width};

        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(2).dW(2)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv2DConfig.NCHW)
                .build();

        INDArray input = intValues(inputType, inputShape);
        INDArray depthWeights = floatValues(weightType, kH, kW, inChannels, multiplier);
        INDArray pointWeights = floatValues(weightType, 1, 1, inChannels * multiplier, outChannels);
        INDArray bias = floatValues(weightType, outChannels);
        INDArray oracleInput = input.castTo(weightType);

        INDArray actual = Nd4j.cnn().separableConv2d(input, depthWeights, pointWeights, bias, config);
        INDArray oracle = Nd4j.cnn().separableConv2d(oracleInput, depthWeights, pointWeights, bias, config);

        String what = "sconv2d input=" + inputType;
        assertConvClose(oracle, actual, weightType, what);
        assertHasFractionalValues(actual, what);
    }

    /**
     * deconv2d's `columns` intermediate used to be allocated in input->dataType()
     * (generic/nn/convo/deconv2d.cpp), truncating the tensorDot product before col2im ever saw it; it is
     * now helpers::matmulOutputType(input, weights), the same authority this op's own DECLARE_SHAPE_FN uses.
     */
    @ParameterizedTest(name = "deconv2d input={0}")
    @MethodSource("sconvDeconvInputTypesSource")
    void deconv2dIntegerInputMatchesCastOracle(DataType inputType) {
        DataType weightType = DataType.FLOAT;
        long batch = 2, inChannels = 3, outChannels = 2, height = 5, width = 4, kH = 3, kW = 2;
        long[] inputShape = {batch, inChannels, height, width};

        DeConv2DConfig config = DeConv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .isSameMode(true)
                .dataFormat(DeConv2DConfig.NCHW)
                .build();

        INDArray input = intValues(inputType, inputShape);
        INDArray weights = floatValues(weightType, kH, kW, outChannels, inChannels);
        INDArray bias = floatValues(weightType, outChannels);
        INDArray oracleInput = input.castTo(weightType);

        INDArray actual = Nd4j.cnn().deconv2d(input, weights, bias, config);
        INDArray oracle = Nd4j.cnn().deconv2d(oracleInput, weights, bias, config);

        String what = "deconv2d input=" + inputType;
        assertConvClose(oracle, actual, weightType, what);
        assertHasFractionalValues(actual, what);
    }

    // ---- F3: mixed-float invariant (never narrow below FLOAT) ----

    static Stream<Arguments> mixedFloatTypesSource() {
        return Stream.of(
                Arguments.of(DataType.FLOAT, DataType.HALF),
                Arguments.of(DataType.HALF, DataType.FLOAT)
        );
    }

    @ParameterizedTest(name = "conv2d mixed-float input={0} weight={1}")
    @MethodSource("mixedFloatTypesSource")
    void conv2dMixedFloatNeverNarrowsBelowFloat(DataType inputType, DataType weightType) {
        long batch = 2, inChannels = 3, outChannels = 2, height = 7, width = 6, kH = 3, kW = 2;
        long[] inputShape = {batch, inChannels, height, width};

        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(2).dW(2)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv2DConfig.NCHW)
                .build();

        INDArray input = floatValues(inputType, inputShape);
        INDArray weights = floatValues(weightType, kH, kW, inChannels, outChannels);
        INDArray bias = floatValues(weightType, outChannels);

        INDArray oracleInput = input.castTo(DataType.FLOAT);
        INDArray oracleWeights = weights.castTo(DataType.FLOAT);
        INDArray oracleBias = bias.castTo(DataType.FLOAT);

        INDArray actual = Nd4j.cnn().conv2d(input, weights, bias, config);
        INDArray oracle = Nd4j.cnn().conv2d(oracleInput, oracleWeights, oracleBias, config);

        assertConvClose(oracle, actual, DataType.FLOAT,
                "conv2d mixed-float input=" + inputType + " weight=" + weightType);
    }

    @ParameterizedTest(name = "conv1d mixed-float input={0} weight={1}")
    @MethodSource("mixedFloatTypesSource")
    void conv1dMixedFloatNeverNarrowsBelowFloat(DataType inputType, DataType weightType) {
        long batch = 2, inChannels = 3, outChannels = 2, width = 9, k = 3;
        long[] inputShape = {batch, width, inChannels};

        Conv1DConfig config = Conv1DConfig.builder()
                .k(k).s(1).p(0).d(2)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv1DConfig.NWC)
                .build();

        INDArray input = floatValues(inputType, inputShape);
        INDArray weights = floatValues(weightType, k, inChannels, outChannels);
        INDArray bias = floatValues(weightType, outChannels);

        INDArray oracleInput = input.castTo(DataType.FLOAT);
        INDArray oracleWeights = weights.castTo(DataType.FLOAT);
        INDArray oracleBias = bias.castTo(DataType.FLOAT);

        INDArray actual = Nd4j.cnn().conv1d(input, weights, bias, config);
        INDArray oracle = Nd4j.cnn().conv1d(oracleInput, oracleWeights, oracleBias, config);

        assertConvClose(oracle, actual, DataType.FLOAT,
                "conv1d mixed-float input=" + inputType + " weight=" + weightType);
    }

    @ParameterizedTest(name = "depthwise_conv2d mixed-float input={0} weight={1}")
    @MethodSource("mixedFloatTypesSource")
    void depthwiseConv2dMixedFloatNeverNarrowsBelowFloat(DataType inputType, DataType weightType) {
        long batch = 2, inChannels = 3, multiplier = 2, height = 7, width = 6, kH = 3, kW = 2;
        long[] inputShape = {batch, inChannels, height, width};

        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(2).dW(2)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv2DConfig.NCHW)
                .build();

        INDArray input = floatValues(inputType, inputShape);
        INDArray weights = floatValues(weightType, kH, kW, inChannels, multiplier);
        INDArray bias = floatValues(weightType, inChannels * multiplier);

        INDArray oracleInput = input.castTo(DataType.FLOAT);
        INDArray oracleWeights = weights.castTo(DataType.FLOAT);
        INDArray oracleBias = bias.castTo(DataType.FLOAT);

        INDArray actual = Nd4j.cnn().depthWiseConv2d(input, weights, bias, config);
        INDArray oracle = Nd4j.cnn().depthWiseConv2d(oracleInput, oracleWeights, oracleBias, config);

        assertConvClose(oracle, actual, DataType.FLOAT,
                "depthwise_conv2d mixed-float input=" + inputType + " weight=" + weightType);
    }

    @ParameterizedTest(name = "sconv2d mixed-float input={0} weight={1}")
    @MethodSource("mixedFloatTypesSource")
    void sconv2dMixedFloatNeverNarrowsBelowFloat(DataType inputType, DataType weightType) {
        long batch = 2, inChannels = 3, multiplier = 2, outChannels = 4, height = 7, width = 6, kH = 3, kW = 2;
        long[] inputShape = {batch, inChannels, height, width};

        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(2).dW(2)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv2DConfig.NCHW)
                .build();

        INDArray input = floatValues(inputType, inputShape);
        INDArray depthWeights = floatValues(weightType, kH, kW, inChannels, multiplier);
        INDArray pointWeights = floatValues(weightType, 1, 1, inChannels * multiplier, outChannels);
        INDArray bias = floatValues(weightType, outChannels);

        INDArray oracleInput = input.castTo(DataType.FLOAT);
        INDArray oracleDepthWeights = depthWeights.castTo(DataType.FLOAT);
        INDArray oraclePointWeights = pointWeights.castTo(DataType.FLOAT);
        INDArray oracleBias = bias.castTo(DataType.FLOAT);

        INDArray actual = Nd4j.cnn().separableConv2d(input, depthWeights, pointWeights, bias, config);
        INDArray oracle = Nd4j.cnn().separableConv2d(oracleInput, oracleDepthWeights, oraclePointWeights,
                oracleBias, config);

        assertConvClose(oracle, actual, DataType.FLOAT,
                "sconv2d mixed-float input=" + inputType + " weight=" + weightType);
    }

    @ParameterizedTest(name = "deconv2d mixed-float input={0} weight={1}")
    @MethodSource("mixedFloatTypesSource")
    void deconv2dMixedFloatNeverNarrowsBelowFloat(DataType inputType, DataType weightType) {
        long batch = 2, inChannels = 3, outChannels = 2, height = 5, width = 4, kH = 3, kW = 2;
        long[] inputShape = {batch, inChannels, height, width};

        DeConv2DConfig config = DeConv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .isSameMode(true)
                .dataFormat(DeConv2DConfig.NCHW)
                .build();

        INDArray input = floatValues(inputType, inputShape);
        INDArray weights = floatValues(weightType, kH, kW, outChannels, inChannels);
        INDArray bias = floatValues(weightType, outChannels);

        INDArray oracleInput = input.castTo(DataType.FLOAT);
        INDArray oracleWeights = weights.castTo(DataType.FLOAT);
        INDArray oracleBias = bias.castTo(DataType.FLOAT);

        INDArray actual = Nd4j.cnn().deconv2d(input, weights, bias, config);
        INDArray oracle = Nd4j.cnn().deconv2d(oracleInput, oracleWeights, oracleBias, config);

        assertConvClose(oracle, actual, DataType.FLOAT,
                "deconv2d mixed-float input=" + inputType + " weight=" + weightType);
    }

    // conv3dnew's shape function takes the same matmulOutputType authority as conv2d (conv3d.cpp:220).
    @ParameterizedTest(name = "conv3dnew mixed-float input={0} weight={1}")
    @MethodSource("mixedFloatTypesSource")
    void conv3dnewMixedFloatNeverNarrowsBelowFloat(DataType inputType, DataType weightType) {
        long batch = 2, inChannels = 3, outChannels = 2, depth = 4, height = 5, width = 4, kD = 2, kH = 3, kW = 2;

        Conv3DConfig config = Conv3DConfig.builder()
                .kD(kD).kH(kH).kW(kW).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .biasUsed(true)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv3DConfig.NDHWC)
                .build();

        INDArray input = floatValues(inputType, batch, depth, height, width, inChannels);
        INDArray weights = floatValues(weightType, kD, kH, kW, inChannels, outChannels);
        INDArray bias = floatValues(weightType, outChannels);

        INDArray actual = Nd4j.cnn().conv3d(input, weights, bias, config);
        INDArray oracle = Nd4j.cnn().conv3d(input.castTo(DataType.FLOAT), weights.castTo(DataType.FLOAT),
                bias.castTo(DataType.FLOAT), config);

        assertConvClose(oracle, actual, DataType.FLOAT,
                "conv3dnew mixed-float input=" + inputType + " weight=" + weightType);
    }

    static Stream<Arguments> conv3dnewIntegerInputSource() {
        List<Arguments> args = new ArrayList<>();
        for (DataType inputType : SCONV_DECONV_INPUT_TYPES)
            for (DataType weightType : FLOAT_WEIGHT_TYPES)
                args.add(Arguments.of(inputType, weightType));
        return args.stream();
    }

    @ParameterizedTest(name = "conv3dnew int input={0} weight={1}")
    @MethodSource("conv3dnewIntegerInputSource")
    void conv3dnewIntegerInputMatchesCastOracle(DataType inputType, DataType weightType) {
        long batch = 2, inChannels = 3, outChannels = 2, depth = 4, height = 5, width = 4, kD = 2, kH = 3, kW = 2;

        Conv3DConfig config = Conv3DConfig.builder()
                .kD(kD).kH(kH).kW(kW).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .biasUsed(true)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv3DConfig.NDHWC)
                .build();

        INDArray input = intValues(inputType, batch, depth, height, width, inChannels);
        INDArray weights = floatValues(weightType, kD, kH, kW, inChannels, outChannels);
        INDArray bias = floatValues(weightType, outChannels);

        INDArray actual = Nd4j.cnn().conv3d(input, weights, bias, config);
        INDArray oracle = Nd4j.cnn().conv3d(input.castTo(weightType), weights, bias, config);

        String what = "conv3dnew int input=" + inputType + " weight=" + weightType;
        assertConvClose(oracle, actual, weightType, what);
        assertHasFractionalValues(actual, what);
    }
}
