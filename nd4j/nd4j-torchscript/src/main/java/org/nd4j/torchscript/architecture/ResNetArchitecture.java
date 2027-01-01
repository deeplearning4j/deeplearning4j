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
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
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
 * Architecture handler for ResNet variants.
 * Supports: ResNet-18, ResNet-34, ResNet-50, ResNet-101, ResNet-152,
 * and variants like ResNeXt, Wide ResNet.
 */
@Slf4j
public class ResNetArchitecture implements VisionArchitecture {

    private static final double BN_EPS = 1e-5;

    private static final Set<String> SUPPORTED_VARIANTS = new HashSet<>(Arrays.asList(
            "resnet", "resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
            "resnext50_32x4d", "resnext101_32x8d", "wide_resnet50_2", "wide_resnet101_2"
    ));

    @Override
    public String getName() {
        return "resnet";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return SUPPORTED_VARIANTS;
    }

    @Override
    public boolean canHandle(TorchScriptMetadata metadata) {
        boolean hasLayerStage = false;
        boolean hasResNetConv = false;
        for (TorchScriptTensorInfo tensor : metadata.getTensors()) {
            if (tensor.getName() == null) continue;
            String name = tensor.getName().toLowerCase();
            if (name.contains("layer1") || name.contains("layer2") ||
                    name.contains("layer3") || name.contains("layer4")) {
                hasLayerStage = true;
                if (name.contains("downsample") || name.contains("conv1") || name.contains("conv2")) {
                    hasResNetConv = true;
                }
            }
        }
        return hasLayerStage && hasResNetConv;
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

        log.info("Building ResNet graph: {} classes, {} input channels, bottleneck={}",
                config.getNumClasses(), config.getInputChannels(), config.isUseBottleneck());

        long[] inputShape = options != null && options.getDefaultInputShape() != null
                ? options.getDefaultInputShape()
                : new long[]{-1, config.getInputChannels(), -1, -1};
        SDVariable input = sd.placeHolder("input", dtype, inputShape);

        // Initial stem: conv1 (7x7, stride 2, pad 3) -> bn1 -> relu -> maxpool (3x3, s=2, p=1)
        SDVariable x = buildInitialLayers(sd, input, weights, transformed);

        // Residual stages
        int[] blockCounts = config.getBlockCounts();
        if (blockCounts != null && blockCounts.length == 4) {
            x = buildStage(sd, x, "layer1", blockCounts[0], 1, weights, config, transformed);
            x = buildStage(sd, x, "layer2", blockCounts[1], 2, weights, config, transformed);
            x = buildStage(sd, x, "layer3", blockCounts[2], 2, weights, config, transformed);
            x = buildStage(sd, x, "layer4", blockCounts[3], 2, weights, config, transformed);
        }

        // Global average pooling + FC classifier
        x = buildClassifier(sd, x, weights, transformed);

        sd.setOutputs(x.name());
        return sd;
    }

    private SDVariable buildInitialLayers(SameDiff sd, SDVariable input,
                                          Map<String, INDArray> weights, boolean transformed) {
        SDVariable x = input;
        SDVariable conv1W = getWeight(sd, weights, "conv1_weight", "conv1.weight");
        SDVariable conv1B = getWeight(sd, weights, "conv1_bias", "conv1.bias");
        if (conv1W != null) {
            x = applyConv2d(sd, x, conv1W, conv1B, 2, 3, transformed);
        }

        x = applyBatchNorm(sd, x, "bn1", weights);
        x = sd.nn().relu(x, 0);

        Pooling2DConfig poolCfg = Pooling2DConfig.builder()
                .kH(3).kW(3).sH(2).sW(2).pH(1).pW(1)
                .type(Pooling2D.Pooling2DType.MAX)
                .paddingMode(PaddingMode.VALID)
                .isNHWC(false)
                .build();
        x = sd.cnn().maxPooling2d(x, poolCfg);
        return x;
    }

    private SDVariable buildStage(SameDiff sd, SDVariable input, String layerName,
                                  int numBlocks, int stride,
                                  Map<String, INDArray> weights, ArchitectureConfig config,
                                  boolean transformed) {
        SDVariable x = input;
        for (int i = 0; i < numBlocks; i++) {
            String blockPrefix = layerName + "." + i;
            int blockStride = (i == 0) ? stride : 1;
            if (config.isUseBottleneck()) {
                x = buildBottleneckBlock(sd, x, blockPrefix, blockStride, weights, transformed);
            } else {
                x = buildBasicBlock(sd, x, blockPrefix, blockStride, weights, transformed);
            }
        }
        return x;
    }

    private SDVariable buildBasicBlock(SameDiff sd, SDVariable input, String prefix,
                                       int stride, Map<String, INDArray> weights, boolean transformed) {
        SDVariable identity = input;
        SDVariable x = input;

        SDVariable conv1W = getWeight(sd, weights, norm(prefix + ".conv1.weight"), prefix + ".conv1.weight");
        SDVariable conv1B = getWeight(sd, weights, norm(prefix + ".conv1.bias"), prefix + ".conv1.bias");
        if (conv1W != null) {
            x = applyConv2d(sd, x, conv1W, conv1B, stride, 1, transformed);
        }
        x = applyBatchNorm(sd, x, prefix + ".bn1", weights);
        x = sd.nn().relu(x, 0);

        SDVariable conv2W = getWeight(sd, weights, norm(prefix + ".conv2.weight"), prefix + ".conv2.weight");
        SDVariable conv2B = getWeight(sd, weights, norm(prefix + ".conv2.bias"), prefix + ".conv2.bias");
        if (conv2W != null) {
            x = applyConv2d(sd, x, conv2W, conv2B, 1, 1, transformed);
        }
        x = applyBatchNorm(sd, x, prefix + ".bn2", weights);

        // Downsample branch if present in weights
        SDVariable dsConvW = getWeight(sd, weights, norm(prefix + ".downsample.0.weight"),
                prefix + ".downsample.0.weight");
        if (dsConvW != null) {
            SDVariable dsConvB = getWeight(sd, weights, norm(prefix + ".downsample.0.bias"),
                    prefix + ".downsample.0.bias");
            identity = applyConv2d(sd, identity, dsConvW, dsConvB, stride, 0, transformed);
            identity = applyBatchNorm(sd, identity, prefix + ".downsample.1", weights);
        }

        x = x.add(identity);
        return sd.nn().relu(x, 0);
    }

    private SDVariable buildBottleneckBlock(SameDiff sd, SDVariable input, String prefix,
                                            int stride, Map<String, INDArray> weights, boolean transformed) {
        SDVariable identity = input;
        SDVariable x = input;

        SDVariable conv1W = getWeight(sd, weights, norm(prefix + ".conv1.weight"), prefix + ".conv1.weight");
        if (conv1W != null) {
            x = applyConv2d(sd, x, conv1W, null, 1, 0, transformed);
        }
        x = applyBatchNorm(sd, x, prefix + ".bn1", weights);
        x = sd.nn().relu(x, 0);

        SDVariable conv2W = getWeight(sd, weights, norm(prefix + ".conv2.weight"), prefix + ".conv2.weight");
        if (conv2W != null) {
            x = applyConv2d(sd, x, conv2W, null, stride, 1, transformed);
        }
        x = applyBatchNorm(sd, x, prefix + ".bn2", weights);
        x = sd.nn().relu(x, 0);

        SDVariable conv3W = getWeight(sd, weights, norm(prefix + ".conv3.weight"), prefix + ".conv3.weight");
        if (conv3W != null) {
            x = applyConv2d(sd, x, conv3W, null, 1, 0, transformed);
        }
        x = applyBatchNorm(sd, x, prefix + ".bn3", weights);

        SDVariable dsConvW = getWeight(sd, weights, norm(prefix + ".downsample.0.weight"),
                prefix + ".downsample.0.weight");
        if (dsConvW != null) {
            SDVariable dsConvB = getWeight(sd, weights, norm(prefix + ".downsample.0.bias"),
                    prefix + ".downsample.0.bias");
            identity = applyConv2d(sd, identity, dsConvW, dsConvB, stride, 0, transformed);
            identity = applyBatchNorm(sd, identity, prefix + ".downsample.1", weights);
        }

        x = x.add(identity);
        return sd.nn().relu(x, 0);
    }

    private SDVariable buildClassifier(SameDiff sd, SDVariable input,
                                       Map<String, INDArray> weights, boolean transformed) {
        // Global average pooling over spatial dims (H, W) -> [N, C]
        SDVariable x = sd.mean(input, false, 2, 3);

        SDVariable fcW = getWeight(sd, weights, "fc_weight", "fc.weight");
        SDVariable fcB = getWeight(sd, weights, "fc_bias", "fc.bias");
        if (fcW != null) {
            boolean transposeB = !transformed;
            if (fcB != null) {
                x = sd.nn().linear(x, fcW, fcB, false, transposeB, false);
            } else {
                x = sd.mmul(x, fcW, false, transposeB, false);
            }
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
        if (gamma == null) {
            gamma = sd.onesLike(mean);
        }
        if (beta == null) {
            beta = sd.zerosLike(mean);
        }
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
        patterns.put("conv1.weight", "Initial 7x7 convolution");
        patterns.put("bn1.weight", "Initial batch norm gamma");
        patterns.put("bn1.bias", "Initial batch norm beta");
        patterns.put("layer{1-4}.{n}.conv{1-3}.weight", "Residual block convolution");
        patterns.put("layer{1-4}.{n}.bn{1-3}.weight", "Residual block batch norm");
        patterns.put("layer{1-4}.{n}.downsample.0.weight", "Downsample projection conv");
        patterns.put("fc.weight", "Final classification linear layer");
        patterns.put("fc.bias", "Final classification bias");
        return patterns;
    }

    @Override
    public int getPriority() {
        return 100;
    }
}
