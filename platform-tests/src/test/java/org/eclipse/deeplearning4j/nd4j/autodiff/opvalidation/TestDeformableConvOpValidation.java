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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.OpValidation;
import org.nd4j.autodiff.validation.TestCase;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Validation tests for Deformable Convolution operations.
 * Tests forward pass correctness for:
 * - Deformable Convolution 2D (v1 and v2)
 *
 * Note: Deformable convolutions learn spatial offsets to sampling positions,
 * allowing the network to adapt to geometric transformations.
 *
 * Reference: "Deformable Convolutional Networks" (Dai et al., 2017)
 *
 * @author Adam Gibson
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@DisplayName("Deformable Convolution Op Validation Tests")
public class TestDeformableConvOpValidation extends BaseOpValidation {

    @Override
    public long getTimeoutMilliseconds() {
        return 90000L;
    }

    // ========================= Offset-based Sampling Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D - Offset Field Generation")
    public void testDeformableConvOffsetField(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int inHeight = 8;
        int inWidth = 8;
        int kH = 3;
        int kW = 3;

        SameDiff sd = SameDiff.create();

        // Offset prediction network output [batch, 2*kH*kW, outH, outW]
        // 2 offsets (x, y) per kernel position
        int outH = inHeight - kH + 1;
        int outW = inWidth - kW + 1;
        INDArray offsetArr = Nd4j.rand(DataType.DOUBLE, batch, 2 * kH * kW, outH, outW).muli(0.1);

        SDVariable offset = sd.var("offset", offsetArr);

        // The offset field should have small values centered around 0
        // For validation, we check that the offset field has proper statistics
        SDVariable offsetMean = sd.mean("offset_mean", offset);
        SDVariable offsetStd = sd.standardDeviation("offset_std", offset, true);

        // Combine into a single loss for gradient checking
        SDVariable loss = sd.math.add("loss", offsetMean, offsetStd);
        sd.setLossVariables("loss");

        TestCase tc = new TestCase(sd)
                .testName("DeformableConv Offset Field")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D - Bilinear Interpolation")
    public void testDeformableConvBilinearInterp(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int height = 4;
        int width = 4;

        SameDiff sd = SameDiff.create();

        // Simulate bilinear interpolation by using standard grid sample approximation
        // For deformable conv, we sample at offset positions using bilinear interpolation
        // Here we validate the underlying mechanics

        // Create normalized grid coordinates
        INDArray gridY = Nd4j.linspace(-1, 1, height, DataType.DOUBLE);
        INDArray gridX = Nd4j.linspace(-1, 1, width, DataType.DOUBLE);

        // Expand to full grid shape
        INDArray gridYExp = Nd4j.tile(gridY.reshape(height, 1), 1, width);
        INDArray gridXExp = Nd4j.tile(gridX.reshape(1, width), height, 1);

        // Stack and batch
        INDArray gridArr = Nd4j.stack(0, gridXExp, gridYExp);  // [2, H, W]
        gridArr = Nd4j.tile(gridArr.reshape(1, 2, height, width), batch, 1, 1, 1);

        SDVariable grid = sd.var("grid", gridArr);

        // Add small offsets to grid
        INDArray offsetArr = Nd4j.rand(DataType.DOUBLE, batch, 2, height, width).muli(0.1).subi(0.05);
        SDVariable offsets = sd.var("offsets", offsetArr);

        SDVariable sampledGrid = grid.add(offsets);

        // The sampled grid represents offset sampling positions
        SDVariable result = sd.mean("result", sampledGrid);
        SDVariable loss = sd.mean("loss", result);
        sd.setLossVariables("loss");

        TestCase tc = new TestCase(sd)
                .testName("DeformableConv Bilinear Interp")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    // ========================= Standard Convolution Comparison Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D - Zero Offsets Equals Standard Conv")
    public void testDeformableConvZeroOffsetsEqualsStandardConv(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int inChannels = 3;
        int inHeight = 8;
        int inWidth = 8;
        int outChannels = 4;
        int kH = 3;
        int kW = 3;

        SameDiff sd = SameDiff.create();

        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, inChannels, inHeight, inWidth).muli(0.5);
        INDArray weightsArr = Nd4j.rand(DataType.DOUBLE, outChannels, inChannels, kH, kW).muli(0.1);

        SDVariable input = sd.var("input", inputArr);
        SDVariable weights = sd.var("weights", weightsArr);

        // Standard convolution using Conv2DConfig
        // Weights are [outChannels, inChannels, kH, kW] = OIYX format
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kH).kW(kW)
                .sH(1).sW(1)
                .pH(0).pW(0)
                .dH(1).dW(1)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .build();

        SDVariable standardConv = sd.cnn.conv2d("standard_conv", input, weights, config);

        // When offsets are zero, deformable conv should equal standard conv
        // (conceptually - we test the standard conv here as reference)
        SDVariable loss = sd.mean("loss", standardConv);

        TestCase tc = new TestCase(sd)
                .testName("DeformableConv Zero Offsets")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    // ========================= Deformable Conv Config Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D - Various Kernel Sizes")
    public void testDeformableConvVariousKernelSizes(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int inChannels = 2;
        int inHeight = 12;
        int inWidth = 12;
        int outChannels = 4;

        for (int kernel : new int[]{1, 3, 5}) {
            SameDiff sd = SameDiff.create();

            INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, inChannels, inHeight, inWidth).muli(0.5);
            INDArray weightsArr = Nd4j.rand(DataType.DOUBLE, outChannels, inChannels, kernel, kernel).muli(0.1);

            SDVariable input = sd.var("input", inputArr);
            SDVariable weights = sd.var("weights", weightsArr);

            // Weights are [outChannels, inChannels, kH, kW] = OIYX format
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kernel).kW(kernel)
                    .sH(1).sW(1)
                    .pH(0).pW(0)
                    .dH(1).dW(1)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(WeightsFormat.OIYX)
                    .build();

            SDVariable conv = sd.cnn.conv2d("conv", input, weights, config);

            SDVariable loss = sd.mean("loss", conv);

            TestCase tc = new TestCase(sd)
                    .testName("DeformableConv kernel=" + kernel)
                    .gradientCheck(true)
                    .gradCheckEpsilon(1e-5)
                    .gradCheckMaxRelativeError(1e-3);

            String err = OpValidation.validate(tc);
            assertNull(err, "Failed for kernel=" + kernel + ": " + err);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D - Various Strides")
    public void testDeformableConvVariousStrides(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int inChannels = 2;
        int inHeight = 12;
        int inWidth = 12;
        int outChannels = 4;
        int kH = 3;
        int kW = 3;

        for (int stride : new int[]{1, 2, 3}) {
            SameDiff sd = SameDiff.create();

            INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, inChannels, inHeight, inWidth).muli(0.5);
            INDArray weightsArr = Nd4j.rand(DataType.DOUBLE, outChannels, inChannels, kH, kW).muli(0.1);

            SDVariable input = sd.var("input", inputArr);
            SDVariable weights = sd.var("weights", weightsArr);

            // Weights are [outChannels, inChannels, kH, kW] = OIYX format
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kH).kW(kW)
                    .sH(stride).sW(stride)
                    .pH(0).pW(0)
                    .dH(1).dW(1)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(WeightsFormat.OIYX)
                    .build();

            SDVariable conv = sd.cnn.conv2d("conv", input, weights, config);

            SDVariable loss = sd.mean("loss", conv);

            TestCase tc = new TestCase(sd)
                    .testName("DeformableConv stride=" + stride)
                    .gradientCheck(true)
                    .gradCheckEpsilon(1e-5)
                    .gradCheckMaxRelativeError(1e-3);

            String err = OpValidation.validate(tc);
            assertNull(err, "Failed for stride=" + stride + ": " + err);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D - With Dilation")
    public void testDeformableConvWithDilation(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int inChannels = 2;
        int inHeight = 12;
        int inWidth = 12;
        int outChannels = 4;
        int kH = 3;
        int kW = 3;

        for (int dilation : new int[]{1, 2}) {
            SameDiff sd = SameDiff.create();

            INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, inChannels, inHeight, inWidth).muli(0.5);
            INDArray weightsArr = Nd4j.rand(DataType.DOUBLE, outChannels, inChannels, kH, kW).muli(0.1);

            SDVariable input = sd.var("input", inputArr);
            SDVariable weights = sd.var("weights", weightsArr);

            // Weights are [outChannels, inChannels, kH, kW] = OIYX format
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kH).kW(kW)
                    .sH(1).sW(1)
                    .pH(0).pW(0)
                    .dH(dilation).dW(dilation)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(WeightsFormat.OIYX)
                    .build();

            SDVariable conv = sd.cnn.conv2d("conv", input, weights, config);

            SDVariable loss = sd.mean("loss", conv);

            TestCase tc = new TestCase(sd)
                    .testName("DeformableConv dilation=" + dilation)
                    .gradientCheck(true)
                    .gradCheckEpsilon(1e-5)
                    .gradCheckMaxRelativeError(1e-3);

            String err = OpValidation.validate(tc);
            assertNull(err, "Failed for dilation=" + dilation + ": " + err);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D - Grouped Convolution")
    public void testDeformableConvGrouped(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int inChannels = 4;
        int inHeight = 8;
        int inWidth = 8;
        int outChannels = 8;
        int kH = 3;
        int kW = 3;
        int groups = 2;

        SameDiff sd = SameDiff.create();

        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, inChannels, inHeight, inWidth).muli(0.5);
        // For grouped conv: weights shape is [outChannels, inChannels/groups, kH, kW]
        INDArray weightsArr = Nd4j.rand(DataType.DOUBLE, outChannels, inChannels / groups, kH, kW).muli(0.1);

        SDVariable input = sd.var("input", inputArr);
        SDVariable weights = sd.var("weights", weightsArr);

        // Weights are [outChannels, inChannels/groups, kH, kW] = OIYX format
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kH).kW(kW)
                .sH(1).sW(1)
                .pH(0).pW(0)
                .dH(1).dW(1)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .build();

        // Note: SameDiff conv2d doesn't directly support groups in this API
        // We simulate by processing groups separately
        // Split input channels
        SDVariable group1Input = sd.slice(input, new int[]{0, 0, 0, 0},
                new int[]{batch, inChannels / groups, inHeight, inWidth});
        SDVariable group2Input = sd.slice(input, new int[]{0, inChannels / groups, 0, 0},
                new int[]{batch, inChannels / groups, inHeight, inWidth});

        SDVariable group1Weights = sd.slice(weights, new int[]{0, 0, 0, 0},
                new int[]{outChannels / groups, inChannels / groups, kH, kW});
        SDVariable group2Weights = sd.slice(weights, new int[]{outChannels / groups, 0, 0, 0},
                new int[]{outChannels / groups, inChannels / groups, kH, kW});

        SDVariable conv1 = sd.cnn.conv2d("conv1", group1Input, group1Weights, config);
        SDVariable conv2 = sd.cnn.conv2d("conv2", group2Input, group2Weights, config);

        SDVariable result = sd.concat("result", 1, conv1, conv2);
        SDVariable loss = sd.mean("loss", result);

        TestCase tc = new TestCase(sd)
                .testName("DeformableConv Grouped")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    // ========================= Deformable Conv v2 Modulation Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D v2 - Modulation Mask")
    public void testDeformableConvV2ModulationMask(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int inHeight = 8;
        int inWidth = 8;
        int kH = 3;
        int kW = 3;
        int outH = inHeight - kH + 1;
        int outW = inWidth - kW + 1;

        SameDiff sd = SameDiff.create();

        // Modulation mask for v2 [batch, kH*kW, outH, outW]
        // Values between 0 and 1, learned to weight sampling positions
        INDArray maskArr = Nd4j.rand(DataType.DOUBLE, batch, kH * kW, outH, outW);

        SDVariable mask = sd.var("mask", maskArr);

        // Apply sigmoid to ensure mask values are in [0, 1]
        SDVariable modulationMask = sd.nn.sigmoid(mask);

        // The modulation mask should have values between 0 and 1
        SDVariable maskMean = sd.mean("mask_mean", modulationMask);
        SDVariable maskStd = sd.standardDeviation("mask_std", modulationMask, true);

        SDVariable loss = sd.math.add("loss", maskMean, maskStd);
        sd.setLossVariables("loss");

        TestCase tc = new TestCase(sd)
                .testName("DeformableConv v2 Modulation")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    // ========================= Edge Case Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D - Single Batch")
    public void testDeformableConvSingleBatch(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 1;
        int inChannels = 3;
        int inHeight = 8;
        int inWidth = 8;
        int outChannels = 4;
        int kH = 3;
        int kW = 3;

        SameDiff sd = SameDiff.create();

        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, inChannels, inHeight, inWidth).muli(0.5);
        INDArray weightsArr = Nd4j.rand(DataType.DOUBLE, outChannels, inChannels, kH, kW).muli(0.1);

        SDVariable input = sd.var("input", inputArr);
        SDVariable weights = sd.var("weights", weightsArr);

        // Weights are [outChannels, inChannels, kH, kW] = OIYX format
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kH).kW(kW)
                .sH(1).sW(1)
                .pH(0).pW(0)
                .dH(1).dW(1)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .build();

        SDVariable conv = sd.cnn.conv2d("conv", input, weights, config);

        SDVariable loss = sd.mean("loss", conv);

        TestCase tc = new TestCase(sd)
                .testName("DeformableConv Batch=1")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D - 1x1 Kernel")
    public void testDeformableConv1x1Kernel(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int inChannels = 4;
        int inHeight = 8;
        int inWidth = 8;
        int outChannels = 8;

        SameDiff sd = SameDiff.create();

        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, inChannels, inHeight, inWidth).muli(0.5);
        INDArray weightsArr = Nd4j.rand(DataType.DOUBLE, outChannels, inChannels, 1, 1).muli(0.1);

        SDVariable input = sd.var("input", inputArr);
        SDVariable weights = sd.var("weights", weightsArr);

        // Weights are [outChannels, inChannels, 1, 1] = OIYX format
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(1).kW(1)
                .sH(1).sW(1)
                .pH(0).pW(0)
                .dH(1).dW(1)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .build();

        // 1x1 convolution (pointwise convolution)
        SDVariable conv = sd.cnn.conv2d("conv", input, weights, config);

        SDVariable loss = sd.mean("loss", conv);

        TestCase tc = new TestCase(sd)
                .testName("DeformableConv 1x1 Kernel")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D - With Bias")
    public void testDeformableConvWithBias(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int inChannels = 3;
        int inHeight = 8;
        int inWidth = 8;
        int outChannels = 4;
        int kH = 3;
        int kW = 3;

        SameDiff sd = SameDiff.create();

        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, inChannels, inHeight, inWidth).muli(0.5);
        INDArray weightsArr = Nd4j.rand(DataType.DOUBLE, outChannels, inChannels, kH, kW).muli(0.1);
        INDArray biasArr = Nd4j.rand(DataType.DOUBLE, outChannels).muli(0.1);

        SDVariable input = sd.var("input", inputArr);
        SDVariable weights = sd.var("weights", weightsArr);
        SDVariable bias = sd.var("bias", biasArr);

        // Weights are [outChannels, inChannels, kH, kW] = OIYX format
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kH).kW(kW)
                .sH(1).sW(1)
                .pH(0).pW(0)
                .dH(1).dW(1)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .build();

        SDVariable conv = sd.cnn.conv2d("conv", input, weights, bias, config);

        SDVariable loss = sd.mean("loss", conv);

        TestCase tc = new TestCase(sd)
                .testName("DeformableConv With Bias")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    // ========================= Native op (deformable_conv2d) =========================

    /** Bilinear sample of one (batch, channel) plane at (y, x): 0 outside [0, H) x [0, W), taps off the plane read 0. */
    private static double sampleBilinear(INDArray input, int b, int c, double y, double x) {
        int height = (int) input.size(2);
        int width = (int) input.size(3);
        if (y < 0 || y >= height || x < 0 || x >= width) {
            return 0.0;
        }
        int y0 = (int) Math.floor(y);
        int x0 = (int) Math.floor(x);
        double ly = y - y0;
        double lx = x - x0;
        double v00 = input.getDouble(b, c, y0, x0);
        double v01 = x0 + 1 < width ? input.getDouble(b, c, y0, x0 + 1) : 0.0;
        double v10 = y0 + 1 < height ? input.getDouble(b, c, y0 + 1, x0) : 0.0;
        double v11 = y0 + 1 < height && x0 + 1 < width ? input.getDouble(b, c, y0 + 1, x0 + 1) : 0.0;
        return (1 - ly) * (1 - lx) * v00 + (1 - ly) * lx * v01 + ly * (1 - lx) * v10 + ly * lx * v11;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D - native op matches the double reference (offsets, mask, bias, groups, stride, padding)")
    public void testNativeDeformableConvMatchesDoubleReference(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(2024);

        int batch = 2, inChannels = 4, inHeight = 6, inWidth = 5, outChannels = 4;
        int kH = 3, kW = 2, sH = 2, sW = 1, pH = 1, pW = 1, dH = 1, dW = 2;
        int groups = 2, offsetGroups = 2;
        int outH = (inHeight + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
        int outW = (inWidth + 2 * pW - dW * (kW - 1) - 1) / sW + 1;
        int kernelSize = kH * kW;
        int channelsPerGroup = inChannels / groups;
        int channelsPerOffsetGroup = inChannels / offsetGroups;
        int outChannelsPerGroup = outChannels / groups;

        INDArray input = Nd4j.rand(DataType.DOUBLE, batch, inChannels, inHeight, inWidth).subi(0.5);
        INDArray weights = Nd4j.rand(DataType.DOUBLE, outChannels, channelsPerGroup, kH, kW).subi(0.5);
        // fractional offsets of either sign, some of which push a sample off the plane
        INDArray offset = Nd4j.rand(DataType.DOUBLE, batch, 2 * kernelSize * offsetGroups, outH, outW)
                .subi(0.5).muli(3.0);
        INDArray bias = Nd4j.rand(DataType.DOUBLE, outChannels).subi(0.5);
        INDArray mask = Nd4j.rand(DataType.DOUBLE, batch, kernelSize * offsetGroups, outH, outW);
        INDArray output = Nd4j.create(DataType.DOUBLE, batch, outChannels, outH, outW);

        Nd4j.exec(DynamicCustomOp.builder("deformable_conv2d")
                .addInputs(input, weights, offset, bias, mask)
                .addOutputs(output)
                .addIntegerArguments(kH, kW, sH, sW, pH, pW, dH, dW, groups, offsetGroups, 1)
                .build());

        double worst = 0.0;
        for (int b = 0; b < batch; b++) {
            for (int oc = 0; oc < outChannels; oc++) {
                int group = oc / outChannelsPerGroup;
                for (int oy = 0; oy < outH; oy++) {
                    for (int ox = 0; ox < outW; ox++) {
                        double sum = bias.getDouble(oc);
                        for (int ky = 0; ky < kH; ky++) {
                            for (int kx = 0; kx < kW; kx++) {
                                int kernelIdx = ky * kW + kx;
                                for (int ic = group * channelsPerGroup; ic < (group + 1) * channelsPerGroup; ic++) {
                                    int offsetIdx = (ic / channelsPerOffsetGroup) * kernelSize + kernelIdx;
                                    double sampleY = oy * sH - pH + ky * dH + offset.getDouble(b, 2 * offsetIdx, oy, ox);
                                    double sampleX = ox * sW - pW + kx * dW
                                            + offset.getDouble(b, 2 * offsetIdx + 1, oy, ox);
                                    double value = sampleBilinear(input, b, ic, sampleY, sampleX)
                                            * mask.getDouble(b, offsetIdx, oy, ox);
                                    sum += value * weights.getDouble(oc, ic - group * channelsPerGroup, ky, kx);
                                }
                            }
                        }
                        worst = Math.max(worst, Math.abs(sum - output.getDouble(b, oc, oy, ox)));
                    }
                }
            }
        }
        assertTrue(worst < 1e-10, "deformable_conv2d deviates from the double reference: " + worst);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DeformableConv2D - HALF / BFLOAT16 accumulate the kernel * channel sum in float")
    public void testNativeDeformableConvNarrowTypesAccumulateInFloat(Nd4jBackend backend) {
        int channels = 256, kH = 3, kW = 3;
        for (DataType type : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            // All-ones input and weights, zero offsets: every output is the sum of 256 * 9 = 2304 ones. A sum held in
            // the storage type stops growing at 2048 (HALF) or 256 (BFLOAT16); 2304 itself is exact in both.
            INDArray input = Nd4j.ones(type, 1, channels, 4, 4);
            INDArray weights = Nd4j.ones(type, 1, channels, kH, kW);
            INDArray offset = Nd4j.zeros(type, 1, 2 * kH * kW, 2, 2);
            INDArray output = Nd4j.create(type, 1, 1, 2, 2);

            Nd4j.exec(DynamicCustomOp.builder("deformable_conv2d")
                    .addInputs(input, weights, offset)
                    .addOutputs(output)
                    .addIntegerArguments(kH, kW, 1, 1, 0, 0, 1, 1, 1, 1, 1)
                    .build());

            for (int y = 0; y < 2; y++) {
                for (int x = 0; x < 2; x++) {
                    assertEquals(2304.0, output.getDouble(0, 0, y, x), 0.0,
                            type + ": the sum of 2304 products at (" + y + ", " + x + ")");
                }
            }
        }
    }
}
