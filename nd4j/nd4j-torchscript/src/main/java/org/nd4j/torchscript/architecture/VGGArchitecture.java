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
import org.nd4j.linalg.factory.Nd4j;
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
 * Architecture handler for VGG variants.
 * Supports: VGG-11, VGG-13, VGG-16, VGG-19 (with and without batch normalization).
 */
@Slf4j
public class VGGArchitecture implements VisionArchitecture {

    private static final double BN_EPS = 1e-5;

    private static final Set<String> SUPPORTED_VARIANTS = new HashSet<>(Arrays.asList(
            "vgg", "vgg11", "vgg13", "vgg16", "vgg19",
            "vgg11_bn", "vgg13_bn", "vgg16_bn", "vgg19_bn"
    ));

    @Override
    public String getName() {
        return "vgg";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return SUPPORTED_VARIANTS;
    }

    @Override
    public boolean canHandle(TorchScriptMetadata metadata) {
        boolean hasFeatures = false;
        boolean hasClassifier = false;

        for (TorchScriptTensorInfo tensor : metadata.getTensors()) {
            if (tensor.getName() == null) continue;
            String name = tensor.getName().toLowerCase();
            if (name.startsWith("features.")) {
                hasFeatures = true;
            }
            if (name.startsWith("classifier.")) {
                hasClassifier = true;
            }
        }

        return hasFeatures && hasClassifier;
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

        log.info("Building VGG graph: {} classes, bn={}",
                config.getNumClasses(), config.isUseBatchNorm());

        long[] inputShape = options != null && options.getDefaultInputShape() != null
                ? options.getDefaultInputShape()
                : new long[]{-1, config.getInputChannels(), -1, -1};
        SDVariable input = sd.placeHolder("input", dtype, inputShape);

        SDVariable x = buildFeatures(sd, input, weights, config, transformed);
        x = buildClassifier(sd, x, weights, transformed);

        sd.setOutputs(x.name());
        return sd;
    }

    private SDVariable buildFeatures(SameDiff sd, SDVariable input,
                                     Map<String, INDArray> weights, ArchitectureConfig config,
                                     boolean transformed) {
        SDVariable x = input;
        int[] layerCounts = config.getLayerCounts();
        if (layerCounts == null) {
            layerCounts = new int[]{2, 2, 3, 3, 3};
        }

        int featureIdx = 0;
        for (int block = 0; block < layerCounts.length; block++) {
            boolean blockHasConv = false;
            for (int layer = 0; layer < layerCounts[block]; layer++) {
                String convName = "features." + featureIdx;
                SDVariable convW = getWeight(sd, weights, norm(convName + ".weight"), convName + ".weight");
                SDVariable convB = getWeight(sd, weights, norm(convName + ".bias"), convName + ".bias");
                featureIdx++;

                if (convW != null) {
                    blockHasConv = true;
                    long[] wShape = convW.getShape();
                    long kH = transformed ? wShape[0] : wShape[2];
                    long kW = transformed ? wShape[1] : wShape[3];
                    Conv2DConfig convCfg = Conv2DConfig.builder()
                            .kH(kH).kW(kW)
                            .sH(1).sW(1)
                            .pH(1).pW(1)
                            .paddingMode(PaddingMode.VALID)
                            .dataFormat(Conv2DConfig.NCHW)
                            .weightsFormat(transformed ? WeightsFormat.YXIO : WeightsFormat.OIYX)
                            .build();
                    x = convB != null
                            ? sd.cnn().conv2d(x, convW, convB, convCfg)
                            : sd.cnn().conv2d(x, convW, convCfg);
                }

                if (config.isUseBatchNorm()) {
                    String bnName = "features." + featureIdx;
                    SDVariable gamma = getWeight(sd, weights, norm(bnName + ".weight"), bnName + ".weight");
                    SDVariable beta = getWeight(sd, weights, norm(bnName + ".bias"), bnName + ".bias");
                    SDVariable mean = getWeight(sd, weights, norm(bnName + ".running_mean"), bnName + ".running_mean");
                    SDVariable var = getWeight(sd, weights, norm(bnName + ".running_var"), bnName + ".running_var");
                    if (mean != null && var != null) {
                        if (gamma == null) gamma = sd.onesLike(mean);
                        if (beta == null) beta = sd.zerosLike(mean);
                        x = sd.nn().batchNorm(x, mean, var, gamma, beta, BN_EPS, 1);
                    }
                    featureIdx++;
                }

                if (convW != null) {
                    x = sd.nn().relu(x, 0);
                }
                featureIdx++;
            }

            // MaxPool2d (2x2, stride 2) after each active block
            if (blockHasConv) {
                Pooling2DConfig poolCfg = Pooling2DConfig.builder()
                        .kH(2).kW(2).sH(2).sW(2).pH(0).pW(0)
                        .type(Pooling2D.Pooling2DType.MAX)
                        .paddingMode(PaddingMode.VALID)
                        .isNHWC(false)
                        .build();
                x = sd.cnn().maxPooling2d(x, poolCfg);
            }
            featureIdx++;
        }

        return x;
    }

    private SDVariable buildClassifier(SameDiff sd, SDVariable input,
                                       Map<String, INDArray> weights, boolean transformed) {
        // Flatten [N, C, H, W] -> [N, -1]
        SDVariable inShape = sd.shape(input);
        SDVariable batch = sd.slice(inShape, new int[]{0}, 1);
        SDVariable negOne = sd.constant(Nd4j.createFromArray(new long[]{-1L}));
        SDVariable x = sd.reshape(input, sd.concat(0, batch, negOne));

        boolean transposeB = !transformed;

        SDVariable fc1W = getWeight(sd, weights, "classifier_0_weight", "classifier.0.weight");
        SDVariable fc1B = getWeight(sd, weights, "classifier_0_bias", "classifier.0.bias");
        if (fc1W != null) {
            x = applyLinear(sd, x, fc1W, fc1B, transposeB);
            x = sd.nn().relu(x, 0);
        }

        SDVariable fc2W = getWeight(sd, weights, "classifier_3_weight", "classifier.3.weight");
        SDVariable fc2B = getWeight(sd, weights, "classifier_3_bias", "classifier.3.bias");
        if (fc2W != null) {
            x = applyLinear(sd, x, fc2W, fc2B, transposeB);
            x = sd.nn().relu(x, 0);
        }

        SDVariable fc3W = getWeight(sd, weights, "classifier_6_weight", "classifier.6.weight");
        SDVariable fc3B = getWeight(sd, weights, "classifier_6_bias", "classifier.6.bias");
        if (fc3W != null) {
            x = applyLinear(sd, x, fc3W, fc3B, transposeB);
        }

        return x;
    }

    private SDVariable applyLinear(SameDiff sd, SDVariable x, SDVariable w, SDVariable b, boolean transposeB) {
        if (b != null) {
            return sd.nn().linear(x, w, b, false, transposeB, false);
        }
        return sd.mmul(x, w, false, transposeB, false);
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
        patterns.put("features.{n}.weight", "Feature extraction conv layer");
        patterns.put("features.{n}.bias", "Feature extraction conv bias");
        patterns.put("classifier.{n}.weight", "Classifier FC layer");
        patterns.put("classifier.{n}.bias", "Classifier FC bias");
        return patterns;
    }

    @Override
    public int getPriority() {
        return 90;
    }
}
