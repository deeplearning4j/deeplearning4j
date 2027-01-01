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
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.torchscript.convert.ConversionOptions;
import org.nd4j.torchscript.convert.TensorNameMapper;
import org.nd4j.torchscript.format.TorchScriptMetadata;
import org.nd4j.torchscript.format.TorchScriptTensorInfo;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Fallback architecture handler for weight-only models (e.g. Safetensors without a graph)
 * whose structure is not a specialized template. Preserves tensor insertion order and emits
 * real SameDiff convolution, batch normalization, and linear operations.
 */
@Slf4j
public class GenericCNNArchitecture implements VisionArchitecture {

    private static final double BN_EPS = 1e-5;

    @Override
    public String getName() {
        return "generic_cnn";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return Collections.singleton("generic_cnn");
    }

    @Override
    public boolean canHandle(TorchScriptMetadata metadata) {
        return true;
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

        log.info("Building generic CNN graph: {} tensors", metadata.getTensors().size());

        Map<String, List<TorchScriptTensorInfo>> layerWeights = groupByLayer(metadata.getTensors());
        log.info("Detected {} layers", layerWeights.size());

        // Choose input rank based on first layer type (4D for CNNs, 2D for pure MLPs)
        long[] inputShape = options != null && options.getDefaultInputShape() != null
                ? options.getDefaultInputShape()
                : inferInputShape(metadata, layerWeights, config);
        SDVariable input = sd.placeHolder("input", dtype, inputShape);

        SDVariable x = input;
        boolean is4d = inputShape.length == 4;

        // Preserve insertion order from metadata rather than lexicographic sorting
        for (Map.Entry<String, List<TorchScriptTensorInfo>> entry : layerWeights.entrySet()) {
            String layerName = entry.getKey();
            List<TorchScriptTensorInfo> params = entry.getValue();
            String layerType = inferLayerType(params);

            switch (layerType) {
                case "conv2d":
                    x = buildConv2d(sd, x, layerName, weights, transformed);
                    is4d = true;
                    break;
                case "batch_norm":
                    x = buildBatchNorm(sd, x, layerName, weights);
                    break;
                case "linear":
                    if (is4d) {
                        SDVariable inShape = sd.shape(x);
                        SDVariable batch = sd.slice(inShape, new int[]{0}, 1);
                        SDVariable negOne = sd.constant(Nd4j.createFromArray(new long[]{-1L}));
                        x = sd.reshape(x, sd.concat(0, batch, negOne));
                        is4d = false;
                    }
                    x = buildLinear(sd, x, layerName, weights, transformed);
                    break;
                default:
                    log.debug("Unknown layer type for {}: storing weights only", layerName);
                    storeWeights(sd, params, weights);
                    break;
            }
        }

        if (x != null) {
            sd.setOutputs(x.name());
        }

        return sd;
    }

    private long[] inferInputShape(TorchScriptMetadata metadata,
                                   Map<String, List<TorchScriptTensorInfo>> layerWeights,
                                   ArchitectureConfig config) {
        for (List<TorchScriptTensorInfo> params : layerWeights.values()) {
            String type = inferLayerType(params);
            if ("conv2d".equals(type)) {
                return new long[]{-1, config.getInputChannels(), -1, -1};
            }
            if ("linear".equals(type)) {
                for (TorchScriptTensorInfo p : params) {
                    if (p.getName() != null && (p.getName().endsWith(".weight") || p.getName().endsWith("_weight"))
                            && p.getShape() != null && p.getShape().length == 2) {
                        return new long[]{-1, p.getShape()[1]};
                    }
                }
            }
        }
        return new long[]{-1, config.getInputChannels(), -1, -1};
    }

    private Map<String, List<TorchScriptTensorInfo>> groupByLayer(List<TorchScriptTensorInfo> tensors) {
        Map<String, List<TorchScriptTensorInfo>> groups = new LinkedHashMap<>();
        for (TorchScriptTensorInfo tensor : tensors) {
            String layerName = TensorNameMapper.extractLayerName(tensor.getName());
            groups.computeIfAbsent(layerName, k -> new ArrayList<>()).add(tensor);
        }
        return groups;
    }

    private String inferLayerType(List<TorchScriptTensorInfo> params) {
        for (TorchScriptTensorInfo param : params) {
            String name = param.getName() != null ? param.getName().toLowerCase() : "";
            long[] shape = param.getShape();

            if (name.endsWith(".weight") || name.endsWith("_weight")) {
                if (shape != null) {
                    if (shape.length == 4) {
                        return "conv2d";
                    } else if (shape.length == 2) {
                        return "linear";
                    } else if (shape.length == 1 && (name.contains("bn") || name.contains("batch_norm"))) {
                        return "batch_norm";
                    }
                }
            }
            if (name.contains("running_mean") || name.contains("running_var")) {
                return "batch_norm";
            }
        }
        return "unknown";
    }

    private SDVariable buildConv2d(SameDiff sd, SDVariable input, String layerName,
                                   Map<String, INDArray> weights, boolean transformed) {
        INDArray weightArr = findWeight(layerName, "weight", weights);
        INDArray biasArr = findWeight(layerName, "bias", weights);
        if (weightArr == null) {
            return input;
        }

        String prefix = TensorNameMapper.normalizeName(layerName);
        SDVariable w = getOrCreateConstant(sd, prefix + "_W", weightArr);
        SDVariable b = biasArr != null ? getOrCreateConstant(sd, prefix + "_b", biasArr) : null;

        long[] wShape = weightArr.shape();
        long kH = transformed ? wShape[0] : wShape[2];
        long kW = transformed ? wShape[1] : wShape[3];
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW)
                .sH(1).sW(1)
                .pH(kH / 2).pW(kW / 2)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(transformed ? WeightsFormat.YXIO : WeightsFormat.OIYX)
                .build();
        return b != null
                ? sd.cnn().conv2d(input, w, b, cfg)
                : sd.cnn().conv2d(input, w, cfg);
    }

    private SDVariable buildBatchNorm(SameDiff sd, SDVariable input, String layerName,
                                      Map<String, INDArray> weights) {
        INDArray gammaArr = findWeight(layerName, "weight", weights);
        INDArray betaArr = findWeight(layerName, "bias", weights);
        INDArray meanArr = findWeight(layerName, "running_mean", weights);
        INDArray varArr = findWeight(layerName, "running_var", weights);
        INDArray numBatchesArr = findWeight(layerName, "num_batches_tracked", weights);

        String prefix = TensorNameMapper.normalizeName(layerName);
        SDVariable gamma = gammaArr != null ? getOrCreateConstant(sd, prefix + "_gamma", gammaArr) : null;
        SDVariable beta = betaArr != null ? getOrCreateConstant(sd, prefix + "_beta", betaArr) : null;
        SDVariable mean = meanArr != null ? getOrCreateConstant(sd, prefix + "_mean", meanArr) : null;
        SDVariable var = varArr != null ? getOrCreateConstant(sd, prefix + "_var", varArr) : null;
        if (numBatchesArr != null) {
            getOrCreateConstant(sd, prefix + "_num_batches_tracked", numBatchesArr);
        }

        if (mean == null || var == null) {
            return input;
        }
        if (gamma == null) gamma = sd.onesLike(mean);
        if (beta == null) beta = sd.zerosLike(mean);
        return sd.nn().batchNorm(input, mean, var, gamma, beta, BN_EPS, 1);
    }

    private SDVariable buildLinear(SameDiff sd, SDVariable input, String layerName,
                                   Map<String, INDArray> weights, boolean transformed) {
        INDArray weightArr = findWeight(layerName, "weight", weights);
        INDArray biasArr = findWeight(layerName, "bias", weights);
        if (weightArr == null) {
            return input;
        }

        String prefix = TensorNameMapper.normalizeName(layerName);
        SDVariable w = getOrCreateConstant(sd, prefix + "_W", weightArr);
        boolean transposeB = !transformed;
        if (biasArr != null) {
            SDVariable b = getOrCreateConstant(sd, prefix + "_b", biasArr);
            return sd.nn().linear(input, w, b, false, transposeB, false);
        }
        return sd.mmul(input, w, false, transposeB, false);
    }

    private void storeWeights(SameDiff sd, List<TorchScriptTensorInfo> params,
                              Map<String, INDArray> weights) {
        for (TorchScriptTensorInfo param : params) {
            String mappedName = TensorNameMapper.normalizeName(param.getName());
            if (weights.containsKey(mappedName)) {
                getOrCreateConstant(sd, mappedName, weights.get(mappedName));
            } else if (weights.containsKey(param.getName())) {
                getOrCreateConstant(sd, mappedName, weights.get(param.getName()));
            }
        }
    }

    private SDVariable getOrCreateConstant(SameDiff sd, String name, INDArray arr) {
        return sd.hasVariable(name) ? sd.getVariable(name) : sd.constant(name, arr);
    }

    private INDArray findWeight(String layerName, String paramType, Map<String, INDArray> weights) {
        String[] candidates = {
                layerName + "." + paramType,
                layerName + "_" + paramType,
                TensorNameMapper.normalizeName(layerName) + "_" + paramType,
                TensorNameMapper.normalizeName(layerName + "." + paramType)
        };

        for (String candidate : candidates) {
            if (weights.containsKey(candidate)) {
                return weights.get(candidate);
            }
        }
        return null;
    }

    @Override
    public Map<String, String> getTensorNamePatterns() {
        Map<String, String> patterns = new HashMap<>();
        patterns.put("{layer}.weight", "Layer weights");
        patterns.put("{layer}.bias", "Layer bias");
        patterns.put("{layer}.running_mean", "Batch norm running mean");
        patterns.put("{layer}.running_var", "Batch norm running variance");
        return patterns;
    }

    @Override
    public int getPriority() {
        return -1;
    }
}
