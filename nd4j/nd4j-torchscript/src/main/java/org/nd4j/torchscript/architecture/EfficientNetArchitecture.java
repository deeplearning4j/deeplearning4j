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

package org.nd4j.torchscript.architecture;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.torchscript.convert.ConversionOptions;
import org.nd4j.torchscript.convert.TensorNameMapper;
import org.nd4j.torchscript.format.TorchScriptMetadata;
import org.nd4j.torchscript.format.TorchScriptTensorInfo;

import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;

/**
 * Architecture handler for EfficientNet variants (B0 through B7).
 */
@Slf4j
public class EfficientNetArchitecture implements VisionArchitecture {

    private static final double BN_EPS = 1e-3;

    private static final Set<String> SUPPORTED_VARIANTS = new HashSet<>(Arrays.asList(
            "efficientnet", "efficientnet_b0", "efficientnet_b1", "efficientnet_b2",
            "efficientnet_b3", "efficientnet_b4", "efficientnet_b5", "efficientnet_b6",
            "efficientnet_b7"
    ));

    @Override
    public String getName() {
        return "efficientnet";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return SUPPORTED_VARIANTS;
    }

    @Override
    public boolean canHandle(TorchScriptMetadata metadata) {
        for (TorchScriptTensorInfo tensor : metadata.getTensors()) {
            if (tensor.getName() == null) continue;
            String name = tensor.getName().toLowerCase();
            if (name.contains("_blocks.") || name.contains("_conv_stem") || name.contains("_se_reduce")) {
                return true;
            }
        }
        return false;
    }

    @Override
    public SameDiff buildGraph(TorchScriptMetadata metadata, Map<String, INDArray> weights,
                               ConversionOptions options) {
        SameDiff sd = SameDiff.create();
        ArchitectureConfig config = getConfig(metadata);
        boolean transformed = options == null || options.isTransformWeights();
        DataType dtype = options != null && options.getTargetDataType() != null
                ? options.getTargetDataType()
                : DataType.FLOAT;

        log.info("Building EfficientNet graph: {} classes, {} blocks",
                config.getNumClasses(), config.getNumBlocks());

        long[] inputShape = options != null && options.getDefaultInputShape() != null
                ? options.getDefaultInputShape()
                : new long[]{-1, config.getInputChannels(), -1, -1};
        SDVariable input = sd.placeHolder("input", dtype, inputShape);

        SDVariable x = buildStem(sd, input, weights, transformed);
        x = buildBlocks(sd, x, weights, config, transformed);
        x = buildHead(sd, x, weights, transformed);

        sd.setOutputs(x.name());
        return sd;
    }

    private SDVariable buildStem(SameDiff sd, SDVariable input,
                                 Map<String, INDArray> weights, boolean transformed) {
        SDVariable x = input;
        SDVariable convW = getWeight(sd, weights, "conv_stem_weight", "_conv_stem.weight");
        if (convW != null) {
            x = applyConv2d(sd, x, convW, null, 2, 1, transformed);
            x = applyBatchNorm(sd, x, "_bn0", weights);
            x = sd.nn().swish(x);
        }
        return x;
    }

    private SDVariable buildBlocks(SameDiff sd, SDVariable input,
                                   Map<String, INDArray> weights, ArchitectureConfig config,
                                   boolean transformed) {
        SDVariable x = input;
        int numBlocks = config.getNumBlocks();
        for (int i = 0; i < numBlocks; i++) {
            x = buildMBConvBlock(sd, x, "_blocks." + i, weights, transformed);
        }
        return x;
    }

    private SDVariable buildMBConvBlock(SameDiff sd, SDVariable input, String prefix,
                                        Map<String, INDArray> weights, boolean transformed) {
        SDVariable x = input;

        // Expansion phase (1x1 conv)
        SDVariable expandConvW = getWeight(sd, weights, norm(prefix + "._expand_conv.weight"),
                prefix + "._expand_conv.weight");
        if (expandConvW != null) {
            x = applyConv2d(sd, x, expandConvW, null, 1, 0, transformed);
            x = applyBatchNorm(sd, x, prefix + "._bn0", weights);
            x = sd.nn().swish(x);
        }

        // Depthwise convolution
        SDVariable dwConvW = getWeight(sd, weights, norm(prefix + "._depthwise_conv.weight"),
                prefix + "._depthwise_conv.weight");
        if (dwConvW != null) {
            long[] dwShape = dwConvW.getShape();
            long kH = transformed ? dwShape[0] : dwShape[2];
            long kW = transformed ? dwShape[1] : dwShape[3];
            long pH = kH / 2;
            long pW = kW / 2;
            // Convert PyTorch [C, 1, kH, kW] (or YXIO [kH, kW, 1, C]) to ND4J DepthwiseConv2D [kH, kW, C, 1]
            SDVariable nd4jDwW = transformed
                    ? sd.permute(dwConvW, 0, 1, 3, 2)
                    : sd.permute(dwConvW, 2, 3, 0, 1);
            Conv2DConfig dwCfg = Conv2DConfig.builder()
                    .kH(kH).kW(kW)
                    .sH(1).sW(1)
                    .pH(pH).pW(pW)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(WeightsFormat.YXIO)
                    .build();
            x = sd.cnn().depthWiseConv2d(x, nd4jDwW, dwCfg);
            x = applyBatchNorm(sd, x, prefix + "._bn1", weights);
            x = sd.nn().swish(x);
        }

        // Squeeze-and-Excitation (reuses cached variable without duplicate registration)
        SDVariable seReduceW = getWeight(sd, weights, norm(prefix + "._se_reduce.weight"),
                prefix + "._se_reduce.weight");
        if (seReduceW != null) {
            x = buildSqueezeExcitation(sd, x, prefix, seReduceW, weights, transformed);
        }

        // Projection phase (1x1 conv)
        SDVariable projectConvW = getWeight(sd, weights, norm(prefix + "._project_conv.weight"),
                prefix + "._project_conv.weight");
        if (projectConvW != null) {
            x = applyConv2d(sd, x, projectConvW, null, 1, 0, transformed);
            x = applyBatchNorm(sd, x, prefix + "._bn2", weights);
        }

        return x;
    }

    private SDVariable buildSqueezeExcitation(SameDiff sd, SDVariable input, String prefix,
                                              SDVariable reduceW, Map<String, INDArray> weights,
                                              boolean transformed) {
        // Global average pool keeping spatial dims [N, C, 1, 1] so 1x1 conv & broadcast multiply match [N, C, H, W]
        SDVariable squeezed = sd.mean(input, true, 2, 3);

        SDVariable reduceB = getWeight(sd, weights, norm(prefix + "._se_reduce.bias"),
                prefix + "._se_reduce.bias");
        SDVariable se = applyConv2d(sd, squeezed, reduceW, reduceB, 1, 0, transformed);
        se = sd.nn().swish(se);

        SDVariable expandW = getWeight(sd, weights, norm(prefix + "._se_expand.weight"),
                prefix + "._se_expand.weight");
        SDVariable expandB = getWeight(sd, weights, norm(prefix + "._se_expand.bias"),
                prefix + "._se_expand.bias");
        if (expandW != null) {
            se = applyConv2d(sd, se, expandW, expandB, 1, 0, transformed);
        }
        se = sd.nn().sigmoid(se);

        return input.mul(se);
    }

    private SDVariable buildHead(SameDiff sd, SDVariable input,
                                 Map<String, INDArray> weights, boolean transformed) {
        SDVariable x = input;
        SDVariable convW = getWeight(sd, weights, "conv_head_weight", "_conv_head.weight");
        if (convW != null) {
            x = applyConv2d(sd, x, convW, null, 1, 0, transformed);
            x = applyBatchNorm(sd, x, "_bn1", weights);
            x = sd.nn().swish(x);
        }

        // Global average pooling [N, C, H, W] -> [N, C]
        x = sd.mean(x, false, 2, 3);

        SDVariable fcW = getWeight(sd, weights, "fc_weight", "_fc.weight");
        SDVariable fcB = getWeight(sd, weights, "fc_bias", "_fc.bias");
        if (fcW != null) {
            boolean transposeB = !transformed;
            x = fcB != null
                    ? sd.nn().linear(x, fcW, fcB, false, transposeB, false)
                    : sd.mmul(x, fcW, false, transposeB, false);
        }
        return x;
    }

    private SDVariable applyConv2d(SameDiff sd, SDVariable input, SDVariable weight, SDVariable bias,
                                   int stride, int padding, boolean transformed) {
        long[] wShape = weight.getShape();
        long kH = transformed ? wShape[0] : wShape[2];
        long kW = transformed ? wShape[1] : wShape[3];
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW)
                .sH(stride).sW(stride)
                .pH(padding).pW(padding)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(transformed ? WeightsFormat.YXIO : WeightsFormat.OIYX)
                .build();
        return bias != null
                ? sd.cnn().conv2d(input, weight, bias, cfg)
                : sd.cnn().conv2d(input, weight, cfg);
    }

    private SDVariable applyBatchNorm(SameDiff sd, SDVariable input, String bnPrefix,
                                      Map<String, INDArray> weights) {
        SDVariable gamma = getWeight(sd, weights, norm(bnPrefix + ".weight"), bnPrefix + ".weight");
        SDVariable beta = getWeight(sd, weights, norm(bnPrefix + ".bias"), bnPrefix + ".bias");
        SDVariable mean = getWeight(sd, weights, norm(bnPrefix + ".running_mean"), bnPrefix + ".running_mean");
        SDVariable var = getWeight(sd, weights, norm(bnPrefix + ".running_var"), bnPrefix + ".running_var");

        if (mean == null || var == null) {
            return input;
        }
        if (gamma == null) gamma = sd.onesLike(mean);
        if (beta == null) beta = sd.zerosLike(mean);
        return sd.nn().batchNorm(input, mean, var, gamma, beta, BN_EPS, 1);
    }

    private static String norm(String name) {
        return TensorNameMapper.normalizeName(name);
    }

    private SDVariable getWeight(SameDiff sd, Map<String, INDArray> weights,
                                 String sdName, String... torchNames) {
        if (sd.hasVariable(sdName)) {
            return sd.getVariable(sdName);
        }
        for (String torchName : torchNames) {
            String mappedName = TensorNameMapper.normalizeName(torchName);
            if (weights.containsKey(mappedName)) {
                return sd.constant(sdName, weights.get(mappedName));
            }
            if (weights.containsKey(torchName)) {
                return sd.constant(sdName, weights.get(torchName));
            }
        }
        return null;
    }

    @Override
    public Map<String, String> getTensorNamePatterns() {
        Map<String, String> patterns = new HashMap<>();
        patterns.put("_conv_stem.weight", "Stem convolution");
        patterns.put("_bn0.weight", "Stem batch norm");
        patterns.put("_blocks.{n}._expand_conv.weight", "MBConv expansion conv");
        patterns.put("_blocks.{n}._depthwise_conv.weight", "MBConv depthwise conv");
        patterns.put("_blocks.{n}._se_reduce.weight", "Squeeze-Excitation reduce");
        patterns.put("_blocks.{n}._se_expand.weight", "Squeeze-Excitation expand");
        patterns.put("_blocks.{n}._project_conv.weight", "MBConv projection conv");
        patterns.put("_conv_head.weight", "Head convolution");
        patterns.put("_fc.weight", "Final classification layer");
        return patterns;
    }

    @Override
    public int getPriority() {
        return 80;
    }
}
