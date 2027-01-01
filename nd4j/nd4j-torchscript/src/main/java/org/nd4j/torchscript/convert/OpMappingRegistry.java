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

package org.nd4j.torchscript.convert;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.enums.DataFormat;
import org.nd4j.enums.ImageResizeMethod;
import org.nd4j.enums.PadMode;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.torchscript.ir.TorchScriptNode;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Registry mapping PyTorch ATen/prim operators to executable SameDiff operations.
 *
 * <p>Conventions match PyTorch's native tensor layouts: NCHW activations,
 * {@link WeightsFormat#OIYX} convolution weights ({@code [out, in/g, kH, kW]} for conv2d,
 * {@code [in, out/g, kH, kW]} for conv_transpose2d), and {@code [out, in]} linear weights.
 */
@Slf4j
public class OpMappingRegistry {

    private static final Map<String, OpMapping> MAPPINGS = new ConcurrentHashMap<>();
    private static final Map<String, MultiOutputOpMapping> MULTI_MAPPINGS = new ConcurrentHashMap<>();

    static {
        registerConvOps();
        registerPoolingOps();
        registerNormalizationOps();
        registerActivationOps();
        registerLinearOps();
        registerElementwiseOps();
        registerReshapeOps();
        registerPadAndUpsampleOps();
        registerSliceAndSplitOps();
        registerSpectralAndComplexOps();
        registerTransformerAndExtraOps();
        registerDropoutOps();
    }

    private OpMappingRegistry() {
        // Utility class
    }

    private static void registerConvOps() {
        register("aten::conv2d", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable weight = resolveInput(sd, node, 1, inputs, weights);
            SDVariable bias = resolveOptionalInput(sd, node, 2, inputs, weights);
            int[] stride = getPairAttr(node, "stride", 1, 1);
            int[] padding = getPairAttr(node, "padding", 0, 0);
            int[] dilation = getPairAttr(node, "dilation", 1, 1);
            int groups = node.getIntAttribute("groups", 1);

            return buildConv2d(sd, input, weight, bias, stride, padding, dilation, groups);
        });

        register("aten::_convolution", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable weight = resolveInput(sd, node, 1, inputs, weights);
            SDVariable bias = resolveOptionalInput(sd, node, 2, inputs, weights);
            boolean transposed = node.getBoolAttribute("transposed", false);
            int groups = node.getIntAttribute("groups", 1);

            long[] wShape = weight.getShape();
            if (wShape != null && wShape.length == 3) {
                int s = getScalarOrFirstInt(node, "stride", 1);
                int p = getScalarOrFirstInt(node, "padding", 0);
                int d = getScalarOrFirstInt(node, "dilation", 1);
                return buildConv1d(sd, input, weight, bias, s, p, d, groups);
            }
            if (wShape != null && wShape.length == 5) {
                int[] stride = getTripleAttr(node, "stride", 1, 1, 1);
                int[] padding = getTripleAttr(node, "padding", 0, 0, 0);
                int[] dilation = getTripleAttr(node, "dilation", 1, 1, 1);
                return buildConv3d(sd, input, weight, bias, stride, padding, dilation);
            }

            int[] stride = getPairAttr(node, "stride", 1, 1);
            int[] padding = getPairAttr(node, "padding", 0, 0);
            int[] dilation = getPairAttr(node, "dilation", 1, 1);
            if (transposed) {
                return buildDeconv2d(sd, input, weight, bias, stride, padding, dilation);
            }
            return buildConv2d(sd, input, weight, bias, stride, padding, dilation, groups);
        });

        register("aten::conv1d", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable weight = resolveInput(sd, node, 1, inputs, weights);
            SDVariable bias = resolveOptionalInput(sd, node, 2, inputs, weights);
            int stride = getScalarOrFirstInt(node, "stride", 1);
            int padding = getScalarOrFirstInt(node, "padding", 0);
            int dilation = getScalarOrFirstInt(node, "dilation", 1);
            int groups = node.getIntAttribute("groups", 1);
            return buildConv1d(sd, input, weight, bias, stride, padding, dilation, groups);
        });

        register("aten::conv3d", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable weight = resolveInput(sd, node, 1, inputs, weights);
            SDVariable bias = resolveOptionalInput(sd, node, 2, inputs, weights);
            int[] stride = getTripleAttr(node, "stride", 1, 1, 1);
            int[] padding = getTripleAttr(node, "padding", 0, 0, 0);
            int[] dilation = getTripleAttr(node, "dilation", 1, 1, 1);
            return buildConv3d(sd, input, weight, bias, stride, padding, dilation);
        });

        register("aten::conv_transpose2d", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable weight = resolveInput(sd, node, 1, inputs, weights);
            SDVariable bias = resolveOptionalInput(sd, node, 2, inputs, weights);
            int[] stride = getPairAttr(node, "stride", 1, 1);
            int[] padding = getPairAttr(node, "padding", 0, 0);
            int[] dilation = getPairAttr(node, "dilation", 1, 1);
            return buildDeconv2d(sd, input, weight, bias, stride, padding, dilation);
        });
    }

    private static SDVariable buildConv2d(SameDiff sd, SDVariable input, SDVariable weight, SDVariable bias,
                                          int[] stride, int[] padding, int[] dilation, int groups) {
        long[] wShape = weight.getShape();
        long kH = (wShape != null && wShape.length == 4) ? wShape[2] : 3;
        long kW = (wShape != null && wShape.length == 4) ? wShape[3] : 3;

        if (groups > 1 && wShape != null && wShape.length == 4) {
            long outC = wShape[0];
            long inCPerGroup = wShape[1];
            if (inCPerGroup == 1 && outC == groups) {
                // Depthwise conv2d: PyTorch weight [C, 1, kH, kW] -> OIYX depthwise [mC=1, iC=C, kH, kW]
                SDVariable dwWeight = sd.permute(weight, 1, 0, 2, 3);
                Conv2DConfig cfg = Conv2DConfig.builder()
                        .kH(kH).kW(kW)
                        .sH(stride[0]).sW(stride[1])
                        .pH(padding[0]).pW(padding[1])
                        .dH(dilation[0]).dW(dilation[1])
                        .paddingMode(PaddingMode.VALID)
                        .dataFormat(Conv2DConfig.NCHW)
                        .weightsFormat(WeightsFormat.OIYX)
                        .build();
                return bias != null
                        ? sd.cnn().depthWiseConv2d(input, dwWeight, bias, cfg)
                        : sd.cnn().depthWiseConv2d(input, dwWeight, cfg);
            }

            // General grouped conv2d via split along channel dim 1 + per-group conv2d + concat
            SDVariable[] inGroups = sd.split(input, groups, 1);
            SDVariable[] wGroups = sd.split(weight, groups, 0);
            SDVariable[] bGroups = bias != null ? sd.split(bias, groups, 0) : null;
            SDVariable[] outGroups = new SDVariable[groups];
            Conv2DConfig cfg = Conv2DConfig.builder()
                    .kH(kH).kW(kW)
                    .sH(stride[0]).sW(stride[1])
                    .pH(padding[0]).pW(padding[1])
                    .dH(dilation[0]).dW(dilation[1])
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(WeightsFormat.OIYX)
                    .build();
            for (int g = 0; g < groups; g++) {
                outGroups[g] = bGroups != null
                        ? sd.cnn().conv2d(inGroups[g], wGroups[g], bGroups[g], cfg)
                        : sd.cnn().conv2d(inGroups[g], wGroups[g], cfg);
            }
            return sd.concat(1, outGroups);
        }

        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW)
                .sH(stride[0]).sW(stride[1])
                .pH(padding[0]).pW(padding[1])
                .dH(dilation[0]).dW(dilation[1])
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .build();
        return bias != null
                ? sd.cnn().conv2d(input, weight, bias, cfg)
                : sd.cnn().conv2d(input, weight, cfg);
    }

    private static SDVariable buildConv1d(SameDiff sd, SDVariable input, SDVariable weight, SDVariable bias,
                                          int stride, int padding, int dilation, int groups) {
        long[] wShape = weight.getShape();
        long k = (wShape != null && wShape.length == 3) ? wShape[2] : 3;
        Conv1DConfig cfg = Conv1DConfig.builder()
                .k(k)
                .s(stride)
                .p(padding)
                .d(dilation)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv1DConfig.NCW)
                .weightsFormat(WeightsFormat.OIYX)
                .build();

        if (groups > 1) {
            SDVariable[] inGroups = sd.split(input, groups, 1);
            SDVariable[] wGroups = sd.split(weight, groups, 0);
            SDVariable[] bGroups = bias != null ? sd.split(bias, groups, 0) : null;
            SDVariable[] outGroups = new SDVariable[groups];
            for (int g = 0; g < groups; g++) {
                outGroups[g] = bGroups != null
                        ? sd.cnn().conv1d(inGroups[g], wGroups[g], bGroups[g], cfg)
                        : sd.cnn().conv1d(inGroups[g], wGroups[g], cfg);
            }
            return sd.concat(1, outGroups);
        }
        return bias != null
                ? sd.cnn().conv1d(input, weight, bias, cfg)
                : sd.cnn().conv1d(input, weight, cfg);
    }

    private static SDVariable buildConv3d(SameDiff sd, SDVariable input, SDVariable weight, SDVariable bias,
                                          int[] stride, int[] padding, int[] dilation) {
        // PyTorch Conv3D weights: [oC, iC, kD, kH, kW] -> ND4J Conv3D expects [kD, kH, kW, iC, oC]
        SDVariable permWeight = sd.permute(weight, 2, 3, 4, 1, 0);
        long[] wShape = weight.getShape();
        long kD = (wShape != null && wShape.length == 5) ? wShape[2] : 3;
        long kH = (wShape != null && wShape.length == 5) ? wShape[3] : 3;
        long kW = (wShape != null && wShape.length == 5) ? wShape[4] : 3;
        Conv3DConfig cfg = Conv3DConfig.builder()
                .kD(kD).kH(kH).kW(kW)
                .sD(stride[0]).sH(stride[1]).sW(stride[2])
                .pD(padding[0]).pH(padding[1]).pW(padding[2])
                .dD(dilation[0]).dH(dilation[1]).dW(dilation[2])
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv3DConfig.NCDHW)
                .biasUsed(bias != null)
                .build();
        return bias != null
                ? sd.cnn().conv3d(input, permWeight, bias, cfg)
                : sd.cnn().conv3d(input, permWeight, cfg);
    }

    private static SDVariable buildDeconv2d(SameDiff sd, SDVariable input, SDVariable weight, SDVariable bias,
                                            int[] stride, int[] padding, int[] dilation) {
        long[] wShape = weight.getShape();
        long kH = (wShape != null && wShape.length == 4) ? wShape[2] : 3;
        long kW = (wShape != null && wShape.length == 4) ? wShape[3] : 3;
        // PyTorch ConvTranspose2d weight is [iC, oC, kH, kW] which matches DeConv2DConfig WeightsFormat.OIYX
        DeConv2DConfig cfg = DeConv2DConfig.builder()
                .kH(kH).kW(kW)
                .sH(stride[0]).sW(stride[1])
                .pH(padding[0]).pW(padding[1])
                .dH(dilation[0]).dW(dilation[1])
                .isSameMode(false)
                .dataFormat(DeConv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .build();
        return bias != null
                ? sd.cnn().deconv2d(input, weight, bias, cfg)
                : sd.cnn().deconv2d(input, weight, cfg);
    }

    private static void registerPoolingOps() {
        register("aten::max_pool2d", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int[] kernel = getPairAttr(node, "kernel_size", 2, 2);
            int[] stride = getPairAttr(node, "stride", kernel[0], kernel[1]);
            int[] padding = getPairAttr(node, "padding", 0, 0);
            int[] dilation = getPairAttr(node, "dilation", 1, 1);

            Pooling2DConfig cfg = Pooling2DConfig.builder()
                    .kH(kernel[0]).kW(kernel[1])
                    .sH(stride[0]).sW(stride[1])
                    .pH(padding[0]).pW(padding[1])
                    .dH(dilation[0]).dW(dilation[1])
                    .type(Pooling2D.Pooling2DType.MAX)
                    .paddingMode(PaddingMode.VALID)
                    .isNHWC(false)
                    .build();
            return sd.cnn().maxPooling2d(input, cfg);
        });

        register("aten::avg_pool2d", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int[] kernel = getPairAttr(node, "kernel_size", 2, 2);
            int[] stride = getPairAttr(node, "stride", kernel[0], kernel[1]);
            int[] padding = getPairAttr(node, "padding", 0, 0);
            boolean countIncludePad = node.getBoolAttribute("count_include_pad", true);

            Pooling2DConfig cfg = Pooling2DConfig.builder()
                    .kH(kernel[0]).kW(kernel[1])
                    .sH(stride[0]).sW(stride[1])
                    .pH(padding[0]).pW(padding[1])
                    .type(Pooling2D.Pooling2DType.AVG)
                    .divisor(countIncludePad
                            ? Pooling2D.Divisor.INCLUDE_PADDING
                            : Pooling2D.Divisor.EXCLUDE_PADDING)
                    .paddingMode(PaddingMode.VALID)
                    .isNHWC(false)
                    .build();
            return sd.cnn().avgPooling2d(input, cfg);
        });

        register("aten::adaptive_avg_pool2d", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int[] outSize = getPairAttr(node, "output_size", 1, 1);
            if (outSize[0] == 1 && outSize[1] == 1) {
                return sd.mean(input, true, 2, 3);
            }
            // Resize via area interpolation in NHWC and permute back to NCHW
            SDVariable nhwc = sd.permute(input, 0, 2, 3, 1);
            SDVariable resized = sd.image().resizeArea(nhwc, outSize[0], outSize[1], false);
            return sd.permute(resized, 0, 3, 1, 2);
        });

        register("aten::adaptive_max_pool2d", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int[] outSize = getPairAttr(node, "output_size", 1, 1);
            if (outSize[0] == 1 && outSize[1] == 1) {
                return sd.max(input, true, 2, 3);
            }
            long[] inShape = input.getShape();
            if (inShape != null && inShape.length == 4 && inShape[2] > 0 && inShape[3] > 0) {
                long sH = Math.max(1, inShape[2] / outSize[0]);
                long sW = Math.max(1, inShape[3] / outSize[1]);
                long kH = Math.max(1, inShape[2] - (outSize[0] - 1) * sH);
                long kW = Math.max(1, inShape[3] - (outSize[1] - 1) * sW);
                Pooling2DConfig cfg = Pooling2DConfig.builder()
                        .kH(kH).kW(kW)
                        .sH(sH).sW(sW)
                        .type(Pooling2D.Pooling2DType.MAX)
                        .paddingMode(PaddingMode.VALID)
                        .isNHWC(false)
                        .build();
                return sd.cnn().maxPooling2d(input, cfg);
            }
            return sd.max(input, true, 2, 3);
        });
    }

    private static void registerNormalizationOps() {
        register("aten::batch_norm", (sd, node, inputs, weights) -> {
            // PyTorch batch_norm: (input, weight/gamma, bias/beta, running_mean, running_var, training, momentum, eps)
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable gamma = resolveOptionalInput(sd, node, 1, inputs, weights);
            SDVariable beta = resolveOptionalInput(sd, node, 2, inputs, weights);
            SDVariable mean = resolveOptionalInput(sd, node, 3, inputs, weights);
            SDVariable var = resolveOptionalInput(sd, node, 4, inputs, weights);
            double eps = getDoubleAttr(node, "eps", 1e-5);

            if (mean == null || var == null) {
                // Compute batch statistics along N, H, W (keep channel axis 1)
                mean = sd.mean(input, false, 0, 2, 3);
                SDVariable centered = input.sub(sd.reshape(mean, 1, -1, 1, 1));
                var = sd.mean(centered.mul(centered), false, 0, 2, 3);
            }
            if (gamma == null) {
                gamma = sd.onesLike(mean);
            }
            if (beta == null) {
                beta = sd.zerosLike(mean);
            }
            return sd.nn().batchNorm(input, mean, var, gamma, beta, eps, 1);
        });

        register("aten::layer_norm", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable gamma = resolveOptionalInput(sd, node, 1, inputs, weights);
            SDVariable beta = resolveOptionalInput(sd, node, 2, inputs, weights);
            double eps = getDoubleAttr(node, "eps", 1e-5);
            List<Integer> normShape = node.getIntListAttribute("normalized_shape");
            int normDims = Math.max(1, normShape.size());

            long[] dims = new long[normDims];
            for (int i = 0; i < normDims; i++) {
                dims[i] = -(normDims - i);
            }

            SDVariable mean = sd.mean(input, true, dims);
            SDVariable centered = input.sub(mean);
            SDVariable var = sd.mean(centered.mul(centered), true, dims);
            SDVariable normalized = centered.div(sd.math().sqrt(var.add(eps)));
            if (gamma != null) {
                normalized = normalized.mul(gamma);
            }
            if (beta != null) {
                normalized = normalized.add(beta);
            }
            return normalized;
        });

        register("aten::group_norm", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable gamma = resolveOptionalInput(sd, node, 1, inputs, weights);
            SDVariable beta = resolveOptionalInput(sd, node, 2, inputs, weights);
            int numGroups = node.getIntAttribute("num_groups", 32);
            double eps = getDoubleAttr(node, "eps", 1e-5);

            SDVariable origShape = sd.shape(input);
            SDVariable n = sd.slice(origShape, new int[]{0}, 1);
            SDVariable gConst = sd.constant(Nd4j.createFromArray(new long[]{numGroups}));
            SDVariable negOne = sd.constant(Nd4j.createFromArray(new long[]{-1L}));
            SDVariable groupedShape = sd.concat(0, n, gConst, negOne);

            SDVariable grouped = sd.reshape(input, groupedShape);
            SDVariable mean = sd.mean(grouped, true, 2);
            SDVariable centered = grouped.sub(mean);
            SDVariable var = sd.mean(centered.mul(centered), true, 2);
            SDVariable norm = centered.div(sd.math().sqrt(var.add(eps)));
            SDVariable out = sd.reshape(norm, origShape);

            if (gamma != null) {
                out = out.mul(sd.reshape(gamma, 1, -1, 1, 1));
            }
            if (beta != null) {
                out = out.add(sd.reshape(beta, 1, -1, 1, 1));
            }
            return out;
        });

        register("aten::instance_norm", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable gamma = resolveOptionalInput(sd, node, 1, inputs, weights);
            SDVariable beta = resolveOptionalInput(sd, node, 2, inputs, weights);
            double eps = getDoubleAttr(node, "eps", 1e-5);

            SDVariable mean = sd.mean(input, true, 2, 3);
            SDVariable centered = input.sub(mean);
            SDVariable var = sd.mean(centered.mul(centered), true, 2, 3);
            SDVariable out = centered.div(sd.math().sqrt(var.add(eps)));
            if (gamma != null) {
                out = out.mul(sd.reshape(gamma, 1, -1, 1, 1));
            }
            if (beta != null) {
                out = out.add(sd.reshape(beta, 1, -1, 1, 1));
            }
            return out;
        });
    }

    private static void registerActivationOps() {
        register("aten::relu", (sd, node, inputs, weights) ->
                sd.nn().relu(resolveInput(sd, node, 0, inputs, weights), 0));

        register("aten::relu_", (sd, node, inputs, weights) ->
                sd.nn().relu(resolveInput(sd, node, 0, inputs, weights), 0));

        register("aten::relu6", (sd, node, inputs, weights) ->
                sd.nn().relu6(resolveInput(sd, node, 0, inputs, weights), 0));

        register("aten::relu6_", (sd, node, inputs, weights) ->
                sd.nn().relu6(resolveInput(sd, node, 0, inputs, weights), 0));

        register("aten::hardtanh", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            double minVal = getDoubleAttr(node, "min_val", -1.0);
            double maxVal = getDoubleAttr(node, "max_val", 1.0);
            return sd.math().clipByValue(input, minVal, maxVal);
        });

        register("aten::hardtanh_", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            double minVal = getDoubleAttr(node, "min_val", -1.0);
            double maxVal = getDoubleAttr(node, "max_val", 1.0);
            return sd.math().clipByValue(input, minVal, maxVal);
        });

        register("aten::leaky_relu", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            double negativeSlope = getDoubleAttr(node, "negative_slope", 0.01);
            return sd.nn().leakyRelu(input, negativeSlope);
        });

        register("aten::leaky_relu_", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            double negativeSlope = getDoubleAttr(node, "negative_slope", 0.01);
            return sd.nn().leakyRelu(input, negativeSlope);
        });

        register("aten::sigmoid", (sd, node, inputs, weights) ->
                sd.nn().sigmoid(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::sigmoid_", (sd, node, inputs, weights) ->
                sd.nn().sigmoid(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::tanh", (sd, node, inputs, weights) ->
                sd.math().tanh(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::tanh_", (sd, node, inputs, weights) ->
                sd.math().tanh(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::softmax", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int dim = node.getIntAttribute("dim", -1);
            return sd.nn().softmax(input, dim);
        });

        register("aten::log_softmax", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int dim = node.getIntAttribute("dim", -1);
            return sd.nn().logSoftmax(input, dim);
        });

        register("aten::gelu", (sd, node, inputs, weights) ->
                sd.nn().gelu(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::silu", (sd, node, inputs, weights) ->
                sd.nn().swish(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::silu_", (sd, node, inputs, weights) ->
                sd.nn().swish(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::hardswish", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            return input.mul(sd.nn().hardSigmoid(input));
        });

        register("aten::hardswish_", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            return input.mul(sd.nn().hardSigmoid(input));
        });

        register("aten::hardsigmoid", (sd, node, inputs, weights) ->
                sd.nn().hardSigmoid(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::softplus", (sd, node, inputs, weights) ->
                sd.nn().softplus(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::prelu", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable alpha = resolveInput(sd, node, 1, inputs, weights);
            return sd.nn().prelu(input, alpha, 0, 2, 3);
        });

        register("aten::elu", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            double alpha = getDoubleAttr(node, "alpha", 1.0);
            if (Math.abs(alpha - 1.0) < 1e-7) {
                return sd.nn().elu(input);
            }
            return sd.where(input, sd.math().expm1(input).mul(alpha), input.gt(0.0));
        });

        register("aten::elu_", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            double alpha = getDoubleAttr(node, "alpha", 1.0);
            if (Math.abs(alpha - 1.0) < 1e-7) {
                return sd.nn().elu(input);
            }
            return sd.where(input, sd.math().expm1(input).mul(alpha), input.gt(0.0));
        });

        register("aten::selu", (sd, node, inputs, weights) ->
                sd.nn().selu(resolveInput(sd, node, 0, inputs, weights)));
    }

    private static void registerLinearOps() {
        register("aten::linear", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable weight = resolveInput(sd, node, 1, inputs, weights);
            SDVariable bias = resolveOptionalInput(sd, node, 2, inputs, weights);
            // PyTorch linear weight is [out_features, in_features] -> transposeB = true
            if (bias != null) {
                return sd.nn().linear(input, weight, bias, false, true, false);
            }
            return sd.mmul(input, weight, false, true, false);
        });

        register("aten::addmm", (sd, node, inputs, weights) -> {
            // addmm(input/bias, mat1, mat2, beta=1, alpha=1) = beta * input + alpha * (mat1 @ mat2)
            SDVariable bias = resolveInput(sd, node, 0, inputs, weights);
            SDVariable mat1 = resolveInput(sd, node, 1, inputs, weights);
            SDVariable mat2 = resolveInput(sd, node, 2, inputs, weights);
            double beta = getDoubleAttr(node, "beta", 1.0);
            double alpha = getDoubleAttr(node, "alpha", 1.0);
            SDVariable prod = sd.mmul(mat1, mat2);
            if (Math.abs(alpha - 1.0) > 1e-7) {
                prod = prod.mul(alpha);
            }
            if (Math.abs(beta) < 1e-12) {
                return prod;
            }
            SDVariable scaledBias = Math.abs(beta - 1.0) > 1e-7 ? bias.mul(beta) : bias;
            return prod.add(scaledBias);
        });

        register("aten::matmul", (sd, node, inputs, weights) -> {
            SDVariable a = resolveInput(sd, node, 0, inputs, weights);
            SDVariable b = resolveInput(sd, node, 1, inputs, weights);
            return sd.mmul(a, b);
        });

        register("aten::mm", (sd, node, inputs, weights) -> {
            SDVariable a = resolveInput(sd, node, 0, inputs, weights);
            SDVariable b = resolveInput(sd, node, 1, inputs, weights);
            return sd.mmul(a, b);
        });

        register("aten::bmm", (sd, node, inputs, weights) -> {
            SDVariable a = resolveInput(sd, node, 0, inputs, weights);
            SDVariable b = resolveInput(sd, node, 1, inputs, weights);
            return sd.mmul(a, b);
        });
    }

    private static void registerElementwiseOps() {
        OpMapping addOp = (sd, node, inputs, weights) -> {
            SDVariable a = resolveInput(sd, node, 0, inputs, weights);
            SDVariable b = resolveOptionalInput(sd, node, 1, inputs, weights);
            double alpha = getDoubleAttr(node, "alpha", 1.0);
            if (b != null) {
                SDVariable scaledB = Math.abs(alpha - 1.0) > 1e-7 ? b.mul(alpha) : b;
                return a.add(scaledB);
            }
            double scalar = getDoubleAttr(node, "arg_1", 0.0) * alpha;
            return a.add(scalar);
        };
        register("aten::add", addOp);
        register("aten::add_", addOp);

        OpMapping subOp = (sd, node, inputs, weights) -> {
            SDVariable a = resolveInput(sd, node, 0, inputs, weights);
            SDVariable b = resolveOptionalInput(sd, node, 1, inputs, weights);
            double alpha = getDoubleAttr(node, "alpha", 1.0);
            if (b != null) {
                SDVariable scaledB = Math.abs(alpha - 1.0) > 1e-7 ? b.mul(alpha) : b;
                return a.sub(scaledB);
            }
            double scalar = getDoubleAttr(node, "arg_1", 0.0) * alpha;
            return a.sub(scalar);
        };
        register("aten::sub", subOp);
        register("aten::sub_", subOp);

        OpMapping mulOp = (sd, node, inputs, weights) -> {
            SDVariable a = resolveInput(sd, node, 0, inputs, weights);
            SDVariable b = resolveOptionalInput(sd, node, 1, inputs, weights);
            if (b != null) {
                return a.mul(b);
            }
            return a.mul(getDoubleAttr(node, "arg_1", 1.0));
        };
        register("aten::mul", mulOp);
        register("aten::mul_", mulOp);

        OpMapping divOp = (sd, node, inputs, weights) -> {
            SDVariable a = resolveInput(sd, node, 0, inputs, weights);
            SDVariable b = resolveOptionalInput(sd, node, 1, inputs, weights);
            if (b != null) {
                return a.div(b);
            }
            return a.div(getDoubleAttr(node, "arg_1", 1.0));
        };
        register("aten::div", divOp);
        register("aten::div_", divOp);

        register("aten::neg", (sd, node, inputs, weights) ->
                sd.math().neg(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::abs", (sd, node, inputs, weights) ->
                sd.math().abs(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::exp", (sd, node, inputs, weights) ->
                sd.math().exp(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::log", (sd, node, inputs, weights) ->
                sd.math().log(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::sqrt", (sd, node, inputs, weights) ->
                sd.math().sqrt(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::rsqrt", (sd, node, inputs, weights) ->
                sd.math().rsqrt(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::pow", (sd, node, inputs, weights) -> {
            SDVariable a = resolveInput(sd, node, 0, inputs, weights);
            SDVariable b = resolveOptionalInput(sd, node, 1, inputs, weights);
            if (b != null) {
                return sd.math().pow(a, b);
            }
            return sd.math().pow(a, getDoubleAttr(node, "arg_1", 2.0));
        });

        register("aten::sin", (sd, node, inputs, weights) ->
                sd.math().sin(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::cos", (sd, node, inputs, weights) ->
                sd.math().cos(resolveInput(sd, node, 0, inputs, weights)));

        OpMapping clampOp = (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            boolean hasMin = node.getAttribute("min") instanceof Number;
            boolean hasMax = node.getAttribute("max") instanceof Number;
            if (hasMin && hasMax) {
                return sd.math().clipByValue(input,
                        getDoubleAttr(node, "min", Double.NEGATIVE_INFINITY),
                        getDoubleAttr(node, "max", Double.POSITIVE_INFINITY));
            }
            if (hasMin) {
                double minVal = getDoubleAttr(node, "min", 0.0);
                return sd.math().max(input, sd.constant(Nd4j.scalar(input.dataType(), minVal)));
            }
            if (hasMax) {
                double maxVal = getDoubleAttr(node, "max", 0.0);
                return sd.math().min(input, sd.constant(Nd4j.scalar(input.dataType(), maxVal)));
            }
            return input;
        };
        register("aten::clamp", clampOp);
        register("aten::clamp_", clampOp);

        register("aten::where", (sd, node, inputs, weights) -> {
            SDVariable cond = resolveInput(sd, node, 0, inputs, weights);
            SDVariable x = resolveInput(sd, node, 1, inputs, weights);
            SDVariable y = resolveInput(sd, node, 2, inputs, weights);
            return sd.where(x, y, cond);
        });

        register("aten::cat", (sd, node, inputs, weights) -> {
            int dim = node.getIntAttribute("dim", 0);
            List<String> inputNames = node.getInputNames();
            SDVariable[] inputVars = new SDVariable[inputNames.size()];
            for (int i = 0; i < inputNames.size(); i++) {
                inputVars[i] = resolveInput(sd, node, i, inputs, weights);
            }
            return sd.concat(dim, inputVars);
        });

        register("aten::stack", (sd, node, inputs, weights) -> {
            int dim = node.getIntAttribute("dim", 0);
            List<String> inputNames = node.getInputNames();
            SDVariable[] inputVars = new SDVariable[inputNames.size()];
            for (int i = 0; i < inputNames.size(); i++) {
                inputVars[i] = resolveInput(sd, node, i, inputs, weights);
            }
            return sd.stack(dim, inputVars);
        });

        register("aten::mean", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            long[] dims = getDimArrayAttr(node, "dim");
            boolean keepdim = node.getBoolAttribute("keepdim", false);
            if (dims.length == 0) {
                return sd.mean(input);
            }
            return sd.mean(input, keepdim, dims);
        });

        register("aten::sum", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            long[] dims = getDimArrayAttr(node, "dim");
            boolean keepdim = node.getBoolAttribute("keepdim", false);
            if (dims.length == 0) {
                return sd.sum(input);
            }
            return sd.sum(input, keepdim, dims);
        });

        register("aten::zeros_like", (sd, node, inputs, weights) ->
                sd.zerosLike(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::ones_like", (sd, node, inputs, weights) ->
                sd.onesLike(resolveInput(sd, node, 0, inputs, weights)));

        register("aten::to", (sd, node, inputs, weights) ->
                resolveInput(sd, node, 0, inputs, weights));

        register("aten::float", (sd, node, inputs, weights) ->
                sd.castTo(resolveInput(sd, node, 0, inputs, weights), DataType.FLOAT));
    }

    private static void registerReshapeOps() {
        OpMapping reshapeOp = (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            List<Integer> shapeList = node.getIntListAttribute("shape");
            if (shapeList.isEmpty()) {
                return input;
            }
            long[] targetShape = shapeList.stream().mapToLong(Integer::longValue).toArray();
            return sd.reshape(input, targetShape);
        };
        register("aten::view", reshapeOp);
        register("aten::reshape", reshapeOp);

        register("aten::flatten", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int startDim = node.getIntAttribute("start_dim", 0);
            int endDim = node.getIntAttribute("end_dim", -1);
            if (startDim == 0 && endDim == -1) {
                return sd.reshape(input, -1);
            }
            if (startDim == 1 && endDim == -1) {
                // Standard CNN flatten [N, C, H, W] -> [N, -1]
                SDVariable inShape = sd.shape(input);
                SDVariable batch = sd.slice(inShape, new int[]{0}, 1);
                SDVariable negOne = sd.constant(Nd4j.createFromArray(new long[]{-1L}));
                SDVariable target = sd.concat(0, batch, negOne);
                return sd.reshape(input, target);
            }
            long[] inShape = input.getShape();
            if (inShape != null && inShape.length > 0) {
                int rank = inShape.length;
                int s = startDim < 0 ? startDim + rank : startDim;
                int e = endDim < 0 ? endDim + rank : endDim;
                List<Long> out = new ArrayList<>();
                for (int i = 0; i < s; i++) {
                    out.add(inShape[i]);
                }
                out.add(-1L);
                for (int i = e + 1; i < rank; i++) {
                    out.add(inShape[i]);
                }
                long[] target = out.stream().mapToLong(Long::longValue).toArray();
                return sd.reshape(input, target);
            }
            return sd.reshape(input, -1);
        });

        register("aten::squeeze", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            if (node.hasAttribute("dim") && node.getAttribute("dim") instanceof Number) {
                int dim = node.getIntAttribute("dim", 0);
                return sd.squeeze(input, dim);
            }
            // Squeeze all size-1 dimensions when shape is statically known
            long[] shape = input.getShape();
            if (shape != null) {
                SDVariable x = input;
                for (int i = shape.length - 1; i >= 0; i--) {
                    if (shape[i] == 1) {
                        x = sd.squeeze(x, i);
                    }
                }
                return x;
            }
            return sd.squeeze(input, 0);
        });

        register("aten::unsqueeze", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int dim = node.getIntAttribute("dim", 0);
            return sd.expandDims(input, dim);
        });

        register("aten::permute", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            List<Integer> dims = node.getIntListAttribute("dims");
            if (dims.isEmpty()) {
                return input;
            }
            long[] perm = dims.stream().mapToLong(Integer::longValue).toArray();
            return sd.permute(input, perm);
        });

        register("aten::transpose", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int dim0 = node.getIntAttribute("dim0", 0);
            int dim1 = node.getIntAttribute("dim1", 1);
            long[] shape = input.getShape();
            int rank = shape != null && shape.length > 0 ? shape.length : Math.max(dim0, dim1) + 1;
            int d0 = dim0 < 0 ? dim0 + rank : dim0;
            int d1 = dim1 < 0 ? dim1 + rank : dim1;
            long[] perm = new long[rank];
            for (int i = 0; i < rank; i++) {
                perm[i] = i;
            }
            perm[d0] = d1;
            perm[d1] = d0;
            return sd.permute(input, perm);
        });

        register("aten::contiguous", (sd, node, inputs, weights) ->
                resolveInput(sd, node, 0, inputs, weights));

        register("aten::clone", (sd, node, inputs, weights) ->
                resolveInput(sd, node, 0, inputs, weights));

        register("aten::detach", (sd, node, inputs, weights) ->
                resolveInput(sd, node, 0, inputs, weights));
    }

    private static void registerPadAndUpsampleOps() {
        register("aten::pad", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            List<Integer> pad = node.getIntListAttribute("pad");
            String modeStr = node.getAttribute("mode", String.class);
            double value = getDoubleAttr(node, "value", 0.0);
            PadMode mode = PadMode.CONSTANT;
            if ("reflect".equalsIgnoreCase(modeStr)) {
                mode = PadMode.REFLECT;
            } else if ("replicate".equalsIgnoreCase(modeStr) || "symmetric".equalsIgnoreCase(modeStr)) {
                mode = PadMode.SYMMETRIC;
            }
            return applyPyTorchPad(sd, input, pad, mode, value);
        });

        register("aten::constant_pad_nd", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            List<Integer> pad = node.getIntListAttribute("pad");
            double value = getDoubleAttr(node, "value", 0.0);
            return applyPyTorchPad(sd, input, pad, PadMode.CONSTANT, value);
        });

        register("aten::reflection_pad2d", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            List<Integer> pad = node.getIntListAttribute("pad");
            return applyPyTorchPad(sd, input, pad, PadMode.REFLECT, 0.0);
        });

        register("aten::replication_pad2d", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            List<Integer> pad = node.getIntListAttribute("pad");
            return applyPyTorchPad(sd, input, pad, PadMode.SYMMETRIC, 0.0);
        });

        register("aten::upsample_nearest2d", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            List<Integer> outSize = node.getIntListAttribute("output_size");
            if (outSize.size() == 2) {
                SDVariable nhwc = sd.permute(input, 0, 2, 3, 1);
                SDVariable sizeVar = sd.constant(Nd4j.createFromArray(new int[]{outSize.get(0), outSize.get(1)}));
                SDVariable resized = sd.image().resizeImages(nhwc, sizeVar, ImageResizeMethod.ResizeNearest, false, false);
                return sd.permute(resized, 0, 3, 1, 2);
            }
            List<Integer> scales = node.getIntListAttribute("scale_factors");
            int sH = !scales.isEmpty() ? scales.get(0) : 2;
            int sW = scales.size() > 1 ? scales.get(1) : sH;
            return sd.cnn().upsampling2d(input, sH, sW, true);
        });

        register("aten::upsample_bilinear2d", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            List<Integer> outSize = node.getIntListAttribute("output_size");
            boolean alignCorners = node.getBoolAttribute("align_corners", false);
            if (outSize.size() == 2) {
                SDVariable nhwc = sd.permute(input, 0, 2, 3, 1);
                SDVariable resized = sd.image().resizeBiLinear(nhwc, outSize.get(0), outSize.get(1),
                        alignCorners, !alignCorners);
                return sd.permute(resized, 0, 3, 1, 2);
            }
            return input;
        });
    }

    private static SDVariable applyPyTorchPad(SameDiff sd, SDVariable input, List<Integer> pad,
                                              PadMode mode, double constant) {
        if (pad.isEmpty()) {
            return input;
        }
        // PyTorch pad order is [last_left, last_right, prev_left, prev_right, ...]
        long[] inShape = input.getShape();
        int rank = inShape != null && inShape.length > 0 ? inShape.length : Math.max(4, pad.size() / 2);
        int[][] nd4jPad = new int[rank][2];
        int numPairs = pad.size() / 2;
        for (int p = 0; p < numPairs && p < rank; p++) {
            int dim = rank - 1 - p;
            nd4jPad[dim][0] = pad.get(2 * p);
            nd4jPad[dim][1] = pad.get(2 * p + 1);
        }
        SDVariable padVar = sd.constant(Nd4j.createFromArray(nd4jPad));
        return sd.nn().pad(input, padVar, mode, constant);
    }

    private static void registerSliceAndSplitOps() {
        registerMulti("aten::chunk", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int chunks = node.getIntAttribute("chunks", Math.max(1, node.getNumOutputs()));
            int dim = node.getIntAttribute("dim", 0);
            return sd.split(input, chunks, dim);
        });

        registerMulti("aten::split", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int dim = node.getIntAttribute("dim", 0);
            int numSplits = Math.max(1, node.getNumOutputs());
            return sd.split(input, numSplits, dim);
        });

        register("aten::select", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int dim = node.getIntAttribute("dim", 0);
            int index = node.getIntAttribute("index", 0);
            SDVariable gathered = sd.gather(input, new int[]{index}, dim);
            return sd.squeeze(gathered, dim);
        });

        register("aten::slice", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int dim = node.getIntAttribute("dim", 0);
            long start = node.getLongAttribute("start", 0L);
            long end = node.getLongAttribute("end", Long.MAX_VALUE);
            long step = node.getLongAttribute("step", 1L);
            long[] shape = input.getShape();
            int rank = shape != null && shape.length > 0 ? shape.length : Math.max(4, Math.abs(dim) + 1);
            int axis = dim < 0 ? dim + rank : dim;

            long[] beginArr = new long[rank];
            long[] endArr = new long[rank];
            long[] strideArr = new long[rank];
            int beginMask = 0;
            int endMask = 0;
            for (int i = 0; i < rank; i++) {
                strideArr[i] = 1;
                if (i == axis) {
                    beginArr[i] = start;
                    strideArr[i] = step;
                    if (end == Long.MAX_VALUE || end >= Integer.MAX_VALUE) {
                        endMask |= (1 << i);
                        endArr[i] = 0;
                    } else {
                        endArr[i] = end;
                    }
                } else {
                    beginMask |= (1 << i);
                    endMask |= (1 << i);
                }
            }
            return sd.stridedSlice(input, beginArr, endArr, strideArr, beginMask, endMask, 0, 0, 0);
        });

        register("aten::narrow", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int dim = node.getIntAttribute("dim", 0);
            long start = node.getLongAttribute("start", 0L);
            long length = node.getLongAttribute("length", 1L);
            long[] shape = input.getShape();
            int rank = shape != null && shape.length > 0 ? shape.length : Math.max(4, Math.abs(dim) + 1);
            int axis = dim < 0 ? dim + rank : dim;

            long[] beginArr = new long[rank];
            long[] endArr = new long[rank];
            long[] strideArr = new long[rank];
            int beginMask = 0;
            int endMask = 0;
            for (int i = 0; i < rank; i++) {
                strideArr[i] = 1;
                if (i == axis) {
                    beginArr[i] = start;
                    endArr[i] = start + length;
                } else {
                    beginMask |= (1 << i);
                    endMask |= (1 << i);
                }
            }
            return sd.stridedSlice(input, beginArr, endArr, strideArr, beginMask, endMask, 0, 0, 0);
        });

        register("aten::index_select", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable indices = resolveInput(sd, node, 1, inputs, weights);
            int dim = node.getIntAttribute("dim", 0);
            return sd.gather(input, indices, dim);
        });

        register("aten::flip", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            long[] dims = getDimArrayAttr(node, "dims");
            if (dims.length == 0) {
                return input;
            }
            return sd.reverse(input, dims);
        });

        register("aten::repeat", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            List<Integer> repeats = node.getIntListAttribute("repeats");
            if (repeats.isEmpty()) {
                return input;
            }
            int[] repArr = repeats.stream().mapToInt(Integer::intValue).toArray();
            return sd.tile(input, repArr);
        });
    }

    private static void registerSpectralAndComplexOps() {
        // Complex views & constructors: complex tensors are stored as [..., 2] with [real, imag]
        register("aten::view_as_real", (sd, node, inputs, weights) ->
                resolveInput(sd, node, 0, inputs, weights));

        register("aten::view_as_complex", (sd, node, inputs, weights) ->
                resolveInput(sd, node, 0, inputs, weights));

        register("aten::complex", (sd, node, inputs, weights) -> {
            SDVariable real = resolveInput(sd, node, 0, inputs, weights);
            SDVariable imag = resolveInput(sd, node, 1, inputs, weights);
            return sd.stack(-1, real, imag);
        });

        register("aten::real", (sd, node, inputs, weights) -> {
            SDVariable z = resolveInput(sd, node, 0, inputs, weights);
            return sd.squeeze(sd.gather(z, new int[]{0}, -1), -1);
        });

        register("aten::imag", (sd, node, inputs, weights) -> {
            SDVariable z = resolveInput(sd, node, 0, inputs, weights);
            return sd.squeeze(sd.gather(z, new int[]{1}, -1), -1);
        });

        // 1D complex FFT / IFFT
        register("aten::fft_fft", (sd, node, inputs, weights) -> {
            SDVariable x = resolveInput(sd, node, 0, inputs, weights);
            int dim = node.getIntAttribute("dim", -1);
            String norm = node.getAttribute("norm", String.class);
            int axis = toComplexAxis(dim);
            SDVariable out = sd.signal().dft(x, axis, false, false);
            return applyDftNorm(sd, out, sd.sizeAt(x, axis), false, norm);
        });

        register("aten::fft_ifft", (sd, node, inputs, weights) -> {
            SDVariable x = resolveInput(sd, node, 0, inputs, weights);
            int dim = node.getIntAttribute("dim", -1);
            String norm = node.getAttribute("norm", String.class);
            int axis = toComplexAxis(dim);
            SDVariable out = sd.signal().dft(x, axis, true, false);
            return applyDftNorm(sd, out, sd.sizeAt(x, axis), true, norm);
        });

        // 1D real-to-complex RFFT
        register("aten::fft_rfft", (sd, node, inputs, weights) -> {
            SDVariable x = resolveInput(sd, node, 0, inputs, weights);
            int dim = node.getIntAttribute("dim", -1);
            String norm = node.getAttribute("norm", String.class);
            SDVariable cx = sd.stack(-1, x, sd.zerosLike(x));
            int axis = toComplexAxis(dim);
            SDVariable out = sd.signal().dft(cx, axis, false, true);
            return applyDftNorm(sd, out, sd.sizeAt(cx, axis), false, norm);
        });

        // 1D complex-to-real IRFFT (Hermitian-symmetric reconstruction + native IDFT)
        register("aten::fft_irfft", (sd, node, inputs, weights) -> {
            SDVariable z = resolveInput(sd, node, 0, inputs, weights);
            int dim = node.getIntAttribute("dim", -1);
            int targetN = node.getIntAttribute("n", -1);
            String norm = node.getAttribute("norm", String.class);
            int axis = toComplexAxis(dim);
            SDVariable full = reconstructHermitianFullSpectrum(sd, z, axis, targetN);
            SDVariable outCx = sd.signal().dft(full, axis, true, false);
            outCx = applyDftNorm(sd, outCx, sd.sizeAt(full, axis), true, norm);
            return sd.squeeze(sd.gather(outCx, new int[]{0}, -1), -1);
        });

        // 2D complex FFT2 / IFFT2
        register("aten::fft_fft2", (sd, node, inputs, weights) -> {
            SDVariable z = resolveInput(sd, node, 0, inputs, weights);
            int[] dims = getPairAttr(node, "dim", -2, -1);
            String norm = node.getAttribute("norm", String.class);
            int a0 = toComplexAxis(dims[0]);
            int a1 = toComplexAxis(dims[1]);
            SDVariable out = sd.signal().dft(sd.signal().dft(z, a1, false, false), a0, false, false);
            SDVariable totalN = sd.sizeAt(z, a0).mul(sd.sizeAt(z, a1));
            return applyDftNorm(sd, out, totalN, false, norm);
        });

        register("aten::fft_ifft2", (sd, node, inputs, weights) -> {
            SDVariable z = resolveInput(sd, node, 0, inputs, weights);
            int[] dims = getPairAttr(node, "dim", -2, -1);
            String norm = node.getAttribute("norm", String.class);
            int a0 = toComplexAxis(dims[0]);
            int a1 = toComplexAxis(dims[1]);
            SDVariable out = sd.signal().dft(sd.signal().dft(z, a0, true, false), a1, true, false);
            SDVariable totalN = sd.sizeAt(z, a0).mul(sd.sizeAt(z, a1));
            return applyDftNorm(sd, out, totalN, true, norm);
        });

        // 2D real-to-complex RFFT2 (used by LaMa Fast Fourier Convolutions)
        OpMapping rfft2Op = (sd, node, inputs, weights) -> {
            SDVariable x = resolveInput(sd, node, 0, inputs, weights);
            int[] dims = getPairAttr(node, "dim", -2, -1);
            String norm = node.getAttribute("norm", String.class);
            SDVariable cx = sd.stack(-1, x, sd.zerosLike(x));
            int a0 = toComplexAxis(dims[0]);
            int a1 = toComplexAxis(dims[1]);
            SDVariable f1 = sd.signal().dft(cx, a1, false, true);
            SDVariable f2 = sd.signal().dft(f1, a0, false, false);
            SDVariable totalN = sd.sizeAt(cx, a0).mul(sd.sizeAt(cx, a1));
            return applyDftNorm(sd, f2, totalN, false, norm);
        };
        register("aten::fft_rfft2", rfft2Op);
        register("aten::fft_rfftn", rfft2Op);

        // 2D complex-to-real IRFFT2 (used by LaMa Fast Fourier Convolutions)
        OpMapping irfft2Op = (sd, node, inputs, weights) -> {
            SDVariable z = resolveInput(sd, node, 0, inputs, weights);
            int[] dims = getPairAttr(node, "dim", -2, -1);
            List<Integer> s = node.getIntListAttribute("s");
            int targetW = s.size() >= 2 ? s.get(1) : -1;
            String norm = node.getAttribute("norm", String.class);
            int a0 = toComplexAxis(dims[0]);
            int a1 = toComplexAxis(dims[1]);
            SDVariable f1 = sd.signal().dft(z, a0, true, false);
            SDVariable full = reconstructHermitianFullSpectrum(sd, f1, a1, targetW);
            SDVariable outCx = sd.signal().dft(full, a1, true, false);
            SDVariable totalN = sd.sizeAt(full, a0).mul(sd.sizeAt(full, a1));
            outCx = applyDftNorm(sd, outCx, totalN, true, norm);
            return sd.squeeze(sd.gather(outCx, new int[]{0}, -1), -1);
        };
        register("aten::fft_irfft2", irfft2Op);
        register("aten::fft_irfftn", irfft2Op);
    }

    private static int toComplexAxis(int logicalDim) {
        return logicalDim < 0 ? logicalDim - 1 : logicalDim;
    }

    private static SDVariable applyDftNorm(SameDiff sd, SDVariable out, SDVariable totalN,
                                           boolean inverse, String norm) {
        if (norm == null || "backward".equalsIgnoreCase(norm)) {
            return out;
        }
        SDVariable nFloat = totalN.castTo(out.dataType());
        if ("ortho".equalsIgnoreCase(norm)) {
            SDVariable sqrtN = sd.math().sqrt(nFloat);
            return inverse ? out.mul(sqrtN) : out.div(sqrtN);
        }
        if ("forward".equalsIgnoreCase(norm)) {
            return inverse ? out.mul(nFloat) : out.div(nFloat);
        }
        return out;
    }

    /**
     * Reconstruct a full Hermitian-symmetric spectrum of length {@code targetN} along {@code axis}
     * from a onesided spectrum of length {@code K = targetN / 2 + 1} (with complex last dim 2).
     */
    private static SDVariable reconstructHermitianFullSpectrum(SameDiff sd, SDVariable halfSpec,
                                                               int axis, int targetN) {
        SDVariable negIndices;
        if (targetN > 0) {
            long[] shape = halfSpec.getShape();
            int rank = shape != null ? shape.length : 0;
            int normAxis = (axis < 0 && rank > 0) ? axis + rank : axis;
            if (shape != null && normAxis >= 0 && normAxis < rank && shape[normAxis] > 0) {
                int k = (int) shape[normAxis];
                int negCount = targetN - k;
                if (negCount <= 0) {
                    return halfSpec;
                }
                int[] idx = new int[negCount];
                for (int i = 0; i < negCount; i++) {
                    idx[i] = negCount - i;
                }
                negIndices = sd.constant(Nd4j.createFromArray(idx));
            } else {
                // Dynamic K with known targetN: indices = reverse(range(1, targetN - K + 1))
                SDVariable kVar = sd.sizeAt(halfSpec, axis).castTo(DataType.INT32);
                SDVariable one = sd.constant(Nd4j.scalar(DataType.INT32, 1));
                SDVariable limit = sd.constant(Nd4j.scalar(DataType.INT32, targetN + 1)).sub(kVar);
                negIndices = sd.reverse(sd.range(one, limit, one, DataType.INT32), 0);
            }
        } else {
            // Default even length N = 2 * (K - 1): negCount = K - 2 -> indices [K-2, ..., 1]
            SDVariable kVar = sd.sizeAt(halfSpec, axis).castTo(DataType.INT32);
            SDVariable one = sd.constant(Nd4j.scalar(DataType.INT32, 1));
            SDVariable limit = kVar.sub(1);
            negIndices = sd.reverse(sd.range(one, limit, one, DataType.INT32), 0);
        }

        SDVariable negSlice = sd.gather(halfSpec, negIndices, axis);
        SDVariable conjSign = sd.constant(Nd4j.createFromArray(new float[]{1.0f, -1.0f}))
                .castTo(halfSpec.dataType());
        SDVariable conjNeg = negSlice.mul(conjSign);
        return sd.concat(axis, halfSpec, conjNeg);
    }

    private static void registerTransformerAndExtraOps() {
        // Native RMSNorm
        register("aten::rms_norm", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable gamma = resolveOptionalInput(sd, node, 1, inputs, weights);
            double eps = getDoubleAttr(node, "eps", 1e-6);
            return gamma != null
                    ? sd.nn().rmsNorm(input, gamma, eps)
                    : sd.nn().rmsNorm(input, eps);
        });

        // Scaled dot-product attention (uses native FlashAttention when unmasked and static heads, else exact softmax)
        register("aten::scaled_dot_product_attention", (sd, node, inputs, weights) -> {
            SDVariable q = resolveInput(sd, node, 0, inputs, weights);
            SDVariable k = resolveInput(sd, node, 1, inputs, weights);
            SDVariable v = resolveInput(sd, node, 2, inputs, weights);
            SDVariable attnMask = resolveOptionalInput(sd, node, 3, inputs, weights);
            boolean isCausal = node.getBoolAttribute("is_causal", false);
            double scale = getDoubleAttr(node, "scale", 0.0);

            long[] qShape = q.getShape();
            long[] kShape = k.getShape();
            if (attnMask == null && qShape != null && qShape.length == 4 && qShape[1] > 0
                    && kShape != null && kShape.length == 4 && kShape[1] > 0) {
                SDVariable qBshd = sd.permute(q, 0, 2, 1, 3);
                SDVariable kBshd = sd.permute(k, 0, 2, 1, 3);
                SDVariable vBshd = sd.permute(v, 0, 2, 1, 3);
                SDVariable outBshd = sd.nn().flashAttention(qBshd, kBshd, vBshd, scale, isCausal,
                        (int) qShape[1], (int) kShape[1]);
                return sd.permute(outBshd, 0, 2, 1, 3);
            }

            SDVariable scores = sd.mmul(q, k, false, true, false);
            if (scale > 0.0) {
                scores = scores.mul(scale);
            } else {
                SDVariable headDim = sd.sizeAt(q, -1).castTo(scores.dataType());
                scores = scores.div(sd.math().sqrt(headDim));
            }
            if (attnMask != null) {
                scores = scores.add(attnMask);
            }
            SDVariable probs = sd.nn().softmax(scores, -1);
            return sd.mmul(probs, v);
        });

        // Embedding lookup
        register("aten::embedding", (sd, node, inputs, weights) -> {
            SDVariable weight = resolveInput(sd, node, 0, inputs, weights);
            SDVariable indices = resolveInput(sd, node, 1, inputs, weights);
            return sd.gather(weight, indices, 0);
        });

        // Pixel shuffle / unshuffle (NCHW)
        register("aten::pixel_shuffle", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int factor = node.getIntAttribute("upscale_factor", 2);
            return sd.cnn().depthToSpace(input, factor, DataFormat.NCHW);
        });

        register("aten::pixel_unshuffle", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            int factor = node.getIntAttribute("upscale_factor", 2);
            return sd.cnn().spaceToDepth(input, factor, DataFormat.NCHW);
        });

        // General interpolate (nearest / bilinear / area)
        register("aten::interpolate", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            String mode = node.getAttribute("mode", String.class);
            boolean alignCorners = node.getBoolAttribute("align_corners", false);
            List<Integer> size = node.getIntListAttribute("size");
            if (size.size() == 2) {
                SDVariable nhwc = sd.permute(input, 0, 2, 3, 1);
                SDVariable resized;
                if ("bilinear".equalsIgnoreCase(mode)) {
                    resized = sd.image().resizeBiLinear(nhwc, size.get(0), size.get(1),
                            alignCorners, !alignCorners);
                } else if ("area".equalsIgnoreCase(mode)) {
                    resized = sd.image().resizeArea(nhwc, size.get(0), size.get(1), alignCorners);
                } else {
                    SDVariable sz = sd.constant(Nd4j.createFromArray(new int[]{size.get(0), size.get(1)}));
                    resized = sd.image().resizeImages(nhwc, sz, ImageResizeMethod.ResizeNearest, false, false);
                }
                return sd.permute(resized, 0, 3, 1, 2);
            }
            int sf = getScalarOrFirstInt(node, "scale_factor", 2);
            return sd.cnn().upsampling2d(input, sf, sf, true);
        });

        // Extra activations & math
        register("aten::mish", (sd, node, inputs, weights) -> {
            SDVariable x = resolveInput(sd, node, 0, inputs, weights);
            return x.mul(sd.math().tanh(sd.nn().softplus(x)));
        });
        register("aten::erf", (sd, node, inputs, weights) ->
                sd.math().erf(resolveInput(sd, node, 0, inputs, weights)));
        register("aten::sign", (sd, node, inputs, weights) ->
                sd.math().sign(resolveInput(sd, node, 0, inputs, weights)));
        register("aten::reciprocal", (sd, node, inputs, weights) ->
                sd.math().reciprocal(resolveInput(sd, node, 0, inputs, weights)));
        register("aten::square", (sd, node, inputs, weights) ->
                sd.math().square(resolveInput(sd, node, 0, inputs, weights)));
        register("aten::floor", (sd, node, inputs, weights) ->
                sd.math().floor(resolveInput(sd, node, 0, inputs, weights)));
        register("aten::ceil", (sd, node, inputs, weights) ->
                sd.math().ceil(resolveInput(sd, node, 0, inputs, weights)));
        register("aten::round", (sd, node, inputs, weights) ->
                sd.math().round(resolveInput(sd, node, 0, inputs, weights)));
        register("aten::log1p", (sd, node, inputs, weights) ->
                sd.math().log1p(resolveInput(sd, node, 0, inputs, weights)));
        register("aten::expm1", (sd, node, inputs, weights) ->
                sd.math().expm1(resolveInput(sd, node, 0, inputs, weights)));
        register("aten::sinh", (sd, node, inputs, weights) ->
                sd.math().sinh(resolveInput(sd, node, 0, inputs, weights)));
        register("aten::cosh", (sd, node, inputs, weights) ->
                sd.math().cosh(resolveInput(sd, node, 0, inputs, weights)));
        register("aten::atan", (sd, node, inputs, weights) ->
                sd.math().atan(resolveInput(sd, node, 0, inputs, weights)));
        register("aten::atan2", (sd, node, inputs, weights) ->
                sd.math().atan2(resolveInput(sd, node, 0, inputs, weights),
                        resolveInput(sd, node, 1, inputs, weights)));
        register("aten::t", (sd, node, inputs, weights) ->
                sd.permute(resolveInput(sd, node, 0, inputs, weights), 1, 0));

        // Batched addbmm / baddbmm
        register("aten::baddbmm", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable b1 = resolveInput(sd, node, 1, inputs, weights);
            SDVariable b2 = resolveInput(sd, node, 2, inputs, weights);
            double beta = getDoubleAttr(node, "beta", 1.0);
            double alpha = getDoubleAttr(node, "alpha", 1.0);
            SDVariable prod = sd.mmul(b1, b2);
            if (Math.abs(alpha - 1.0) > 1e-7) prod = prod.mul(alpha);
            if (Math.abs(beta) < 1e-12) return prod;
            return prod.add(Math.abs(beta - 1.0) > 1e-7 ? input.mul(beta) : input);
        });

        // Reductions
        register("aten::argmax", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            long[] dims = getDimArrayAttr(node, "dim");
            boolean keepdim = node.getBoolAttribute("keepdim", false);
            return dims.length == 0 ? sd.argmax(input, keepdim) : sd.argmax(input, keepdim, dims);
        });
        register("aten::argmin", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            long[] dims = getDimArrayAttr(node, "dim");
            boolean keepdim = node.getBoolAttribute("keepdim", false);
            return dims.length == 0 ? sd.argmin(input, keepdim) : sd.argmin(input, keepdim, dims);
        });
        register("aten::prod", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            long[] dims = getDimArrayAttr(node, "dim");
            boolean keepdim = node.getBoolAttribute("keepdim", false);
            return dims.length == 0 ? sd.prod(input, keepdim) : sd.prod(input, keepdim, dims);
        });
        register("aten::var", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            long[] dims = getDimArrayAttr(node, "dim");
            boolean keepdim = node.getBoolAttribute("keepdim", false);
            boolean unbiased = node.getBoolAttribute("unbiased", true);
            return sd.variance(input, unbiased, keepdim, dims);
        });
        register("aten::std", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            long[] dims = getDimArrayAttr(node, "dim");
            boolean keepdim = node.getBoolAttribute("keepdim", false);
            boolean unbiased = node.getBoolAttribute("unbiased", true);
            return sd.standardDeviation(input, unbiased, keepdim, dims);
        });
        register("aten::maximum", (sd, node, inputs, weights) ->
                sd.math().max(resolveInput(sd, node, 0, inputs, weights),
                        resolveInput(sd, node, 1, inputs, weights)));
        register("aten::minimum", (sd, node, inputs, weights) ->
                sd.math().min(resolveInput(sd, node, 0, inputs, weights),
                        resolveInput(sd, node, 1, inputs, weights)));

        // Comparisons & masking
        register("aten::eq", (sd, node, inputs, weights) ->
                resolveInput(sd, node, 0, inputs, weights).eq(resolveInput(sd, node, 1, inputs, weights)));
        register("aten::ne", (sd, node, inputs, weights) ->
                resolveInput(sd, node, 0, inputs, weights).neq(resolveInput(sd, node, 1, inputs, weights)));
        register("aten::gt", (sd, node, inputs, weights) ->
                resolveInput(sd, node, 0, inputs, weights).gt(resolveInput(sd, node, 1, inputs, weights)));
        register("aten::ge", (sd, node, inputs, weights) ->
                resolveInput(sd, node, 0, inputs, weights).gte(resolveInput(sd, node, 1, inputs, weights)));
        register("aten::lt", (sd, node, inputs, weights) ->
                resolveInput(sd, node, 0, inputs, weights).lt(resolveInput(sd, node, 1, inputs, weights)));
        register("aten::le", (sd, node, inputs, weights) ->
                resolveInput(sd, node, 0, inputs, weights).lte(resolveInput(sd, node, 1, inputs, weights)));

        OpMapping maskedFillOp = (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            SDVariable mask = resolveInput(sd, node, 1, inputs, weights);
            double value = getDoubleAttr(node, "value", 0.0);
            SDVariable fillVal = sd.zerosLike(input).add(value);
            return sd.where(fillVal, input, mask);
        };
        register("aten::masked_fill", maskedFillOp);
        register("aten::masked_fill_", maskedFillOp);

        // Dtype casts & shape queries
        register("aten::half", (sd, node, inputs, weights) ->
                sd.castTo(resolveInput(sd, node, 0, inputs, weights), DataType.HALF));
        register("aten::bfloat16", (sd, node, inputs, weights) ->
                sd.castTo(resolveInput(sd, node, 0, inputs, weights), DataType.BFLOAT16));
        register("aten::double", (sd, node, inputs, weights) ->
                sd.castTo(resolveInput(sd, node, 0, inputs, weights), DataType.DOUBLE));
        register("aten::int", (sd, node, inputs, weights) ->
                sd.castTo(resolveInput(sd, node, 0, inputs, weights), DataType.INT32));
        register("aten::long", (sd, node, inputs, weights) ->
                sd.castTo(resolveInput(sd, node, 0, inputs, weights), DataType.INT64));
        register("aten::bool", (sd, node, inputs, weights) ->
                sd.castTo(resolveInput(sd, node, 0, inputs, weights), DataType.BOOL));
        register("aten::type_as", (sd, node, inputs, weights) ->
                sd.castTo(resolveInput(sd, node, 0, inputs, weights),
                        resolveInput(sd, node, 1, inputs, weights).dataType()));
        register("aten::size", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            if (node.hasAttribute("arg_1")) {
                return sd.sizeAt(input, node.getIntAttribute("arg_1", 0));
            }
            return sd.shape(input);
        });
        register("aten::full_like", (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            double fill = getDoubleAttr(node, "fill_value", getDoubleAttr(node, "arg_1", 0.0));
            return sd.zerosLike(input).add(fill);
        });
    }

    private static void registerDropoutOps() {
        OpMapping dropoutOp = (sd, node, inputs, weights) -> {
            SDVariable input = resolveInput(sd, node, 0, inputs, weights);
            double p = getDoubleAttr(node, "p", 0.5);
            boolean training = node.getBoolAttribute("training", false);

            if (!training || p <= 0.0) {
                return input;
            }
            if (p >= 1.0) {
                return sd.zerosLike(input);
            }
            // CustomDropOut with inverted=true keeps with probability (1 - p) unscaled;
            // divide by (1 - p) to match PyTorch's inverted dropout scaling.
            return sd.nn().dropout(input, true, p).div(1.0 - p);
        };
        register("aten::dropout", dropoutOp);
        register("aten::dropout_", dropoutOp);
        register("aten::feature_dropout", dropoutOp);
    }

    // ==================== Helpers ====================

    private static SDVariable resolveInput(SameDiff sd, TorchScriptNode node, int idx,
                                           Map<String, SDVariable> inputs, Map<String, INDArray> weights) {
        SDVariable v = resolveOptionalInput(sd, node, idx, inputs, weights);
        if (v == null) {
            throw new IllegalStateException("Missing required input #" + idx + " for op " + node.getOpType());
        }
        return v;
    }

    private static SDVariable resolveOptionalInput(SameDiff sd, TorchScriptNode node, int idx,
                                                   Map<String, SDVariable> inputs, Map<String, INDArray> weights) {
        if (idx >= node.getInputNames().size()) {
            return null;
        }
        String name = node.getInputNames().get(idx);
        if (name == null) {
            return null;
        }
        if (inputs.containsKey(name)) {
            return inputs.get(name);
        }
        String norm = TensorNameMapper.normalizeName(name);
        if (inputs.containsKey(norm)) {
            return inputs.get(norm);
        }
        INDArray arr = weights != null ? weights.get(name) : null;
        if (arr == null && weights != null) {
            arr = weights.get(norm);
        }
        if (arr != null) {
            SDVariable var = sd.hasVariable(norm) ? sd.getVariable(norm) : sd.constant(norm, arr);
            inputs.put(name, var);
            return var;
        }
        return null;
    }

    private static int[] getPairAttr(TorchScriptNode node, String attrName, int default0, int default1) {
        Object raw = node.getAttribute(attrName);
        if (raw instanceof List) {
            List<?> list = (List<?>) raw;
            if (list.size() >= 2 && list.get(0) instanceof Number && list.get(1) instanceof Number) {
                return new int[]{((Number) list.get(0)).intValue(), ((Number) list.get(1)).intValue()};
            }
            if (list.size() == 1 && list.get(0) instanceof Number) {
                int v = ((Number) list.get(0)).intValue();
                return new int[]{v, v};
            }
        } else if (raw instanceof Number) {
            int v = ((Number) raw).intValue();
            return new int[]{v, v};
        }
        return new int[]{default0, default1};
    }

    private static int[] getTripleAttr(TorchScriptNode node, String attrName, int d0, int d1, int d2) {
        Object raw = node.getAttribute(attrName);
        if (raw instanceof List) {
            List<?> list = (List<?>) raw;
            if (list.size() >= 3) {
                return new int[]{
                        ((Number) list.get(0)).intValue(),
                        ((Number) list.get(1)).intValue(),
                        ((Number) list.get(2)).intValue()
                };
            }
            if (list.size() == 1 && list.get(0) instanceof Number) {
                int v = ((Number) list.get(0)).intValue();
                return new int[]{v, v, v};
            }
        } else if (raw instanceof Number) {
            int v = ((Number) raw).intValue();
            return new int[]{v, v, v};
        }
        return new int[]{d0, d1, d2};
    }

    private static int getScalarOrFirstInt(TorchScriptNode node, String attrName, int defaultValue) {
        Object raw = node.getAttribute(attrName);
        if (raw instanceof Number) {
            return ((Number) raw).intValue();
        }
        if (raw instanceof List && !((List<?>) raw).isEmpty() && ((List<?>) raw).get(0) instanceof Number) {
            return ((Number) ((List<?>) raw).get(0)).intValue();
        }
        return defaultValue;
    }

    private static double getDoubleAttr(TorchScriptNode node, String attrName, double defaultValue) {
        Object raw = node.getAttribute(attrName);
        if (raw instanceof Number) {
            return ((Number) raw).doubleValue();
        }
        return defaultValue;
    }

    private static long[] getDimArrayAttr(TorchScriptNode node, String attrName) {
        Object raw = node.getAttribute(attrName);
        if (raw instanceof Number) {
            return new long[]{((Number) raw).longValue()};
        }
        if (raw instanceof List) {
            List<?> list = (List<?>) raw;
            List<Long> out = new ArrayList<>();
            for (Object item : list) {
                if (item instanceof Number) {
                    out.add(((Number) item).longValue());
                }
            }
            return out.stream().mapToLong(Long::longValue).toArray();
        }
        return new long[0];
    }

    /**
     * Register a single-output operation mapping.
     *
     * @param opName  the PyTorch operation name
     * @param mapping the mapping function
     */
    public static void register(String opName, OpMapping mapping) {
        MAPPINGS.put(opName, mapping);
    }

    /**
     * Register a multi-output operation mapping (e.g., {@code aten::chunk}, {@code aten::split}).
     *
     * @param opName  the PyTorch operation name
     * @param mapping the multi-output mapping function
     */
    public static void registerMulti(String opName, MultiOutputOpMapping mapping) {
        MULTI_MAPPINGS.put(opName, mapping);
        MAPPINGS.put(opName, (sd, node, inputs, weights) -> {
            SDVariable[] outs = mapping.convertMulti(sd, node, inputs, weights);
            return outs.length > 0 ? outs[0] : null;
        });
    }

    /**
     * Get the single-output mapping for an operation.
     *
     * @param opName the operation name
     * @return the mapping or null
     */
    public static OpMapping getMapping(String opName) {
        return MAPPINGS.get(opName);
    }

    /**
     * Get the multi-output mapping for an operation, if registered.
     *
     * @param opName the operation name
     * @return the multi-output mapping or null
     */
    public static MultiOutputOpMapping getMultiMapping(String opName) {
        return MULTI_MAPPINGS.get(opName);
    }

    /**
     * Check if a mapping exists for an operation.
     *
     * @param opName the operation name
     * @return true if mapping exists
     */
    public static boolean hasMapping(String opName) {
        return MAPPINGS.containsKey(opName) || MULTI_MAPPINGS.containsKey(opName);
    }

    /**
     * Get all supported operation names.
     *
     * @return set of supported operations
     */
    public static Set<String> getSupportedOps() {
        return Collections.unmodifiableSet(MAPPINGS.keySet());
    }

    /**
     * Interface for single-output operation mappings.
     */
    @FunctionalInterface
    public interface OpMapping {
        SDVariable convert(SameDiff sd, TorchScriptNode node,
                           Map<String, SDVariable> inputs,
                           Map<String, INDArray> weights);
    }

    /**
     * Interface for multi-output operation mappings.
     */
    @FunctionalInterface
    public interface MultiOutputOpMapping {
        SDVariable[] convertMulti(SameDiff sd, TorchScriptNode node,
                                  Map<String, SDVariable> inputs,
                                  Map<String, INDArray> weights);
    }
}
