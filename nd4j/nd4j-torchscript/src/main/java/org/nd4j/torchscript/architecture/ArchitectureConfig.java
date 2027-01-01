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

import lombok.Builder;
import lombok.Data;
import org.nd4j.torchscript.convert.ConversionOptions;
import org.nd4j.torchscript.format.TorchScriptMetadata;
import org.nd4j.torchscript.format.TorchScriptTensorInfo;

import java.util.HashSet;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Configuration holder for CNN architecture parameters.
 */
@Data
@Builder
public class ArchitectureConfig {

    private static final Pattern RESNET_BLOCK_PATTERN = Pattern.compile("layer([1-4])\\.([0-9]+)\\.");
    private static final Pattern EFFNET_BLOCK_PATTERN = Pattern.compile("_blocks\\.([0-9]+)\\.");

    @Builder.Default
    private int inputChannels = 3;

    @Builder.Default
    private int[] inputSize = new int[]{224, 224};

    @Builder.Default
    private int numClasses = 1000;

    @Builder.Default
    private ConversionOptions.DataFormat dataFormat = ConversionOptions.DataFormat.NCHW;

    // ResNet-specific configuration
    private int[] blockCounts;

    @Builder.Default
    private int[] channelCounts = new int[]{64, 128, 256, 512};

    @Builder.Default
    private boolean useBottleneck = false;

    // VGG-specific configuration
    private int[] layerCounts;

    @Builder.Default
    private boolean useBatchNorm = false;

    // EfficientNet-specific configuration
    @Builder.Default
    private int numBlocks = 0;

    @Builder.Default
    private double widthMultiplier = 1.0;

    @Builder.Default
    private double depthMultiplier = 1.0;

    @Builder.Default
    private double resolutionMultiplier = 1.0;

    @Builder.Default
    private double dropoutRate = 0.2;

    /**
     * Create configuration from metadata, inferring actual block/layer counts directly
     * from the model's tensor names when available.
     *
     * @param metadata the model metadata
     * @return architecture config
     */
    public static ArchitectureConfig fromMetadata(TorchScriptMetadata metadata) {
        ArchitectureConfigBuilder builder = ArchitectureConfig.builder()
                .inputChannels(metadata.getInputChannels())
                .numClasses(metadata.getNumClasses());

        String arch = metadata.getArchitecture();
        if (arch != null) {
            String lower = arch.toLowerCase();
            if (lower.contains("resnet")) {
                configureResNet(builder, lower, metadata);
            } else if (lower.contains("vgg")) {
                configureVGG(builder, lower, metadata);
            } else if (lower.contains("efficientnet")) {
                configureEfficientNet(builder, lower, metadata);
            }
        } else {
            inferFromTensors(builder, metadata);
        }

        return builder.build();
    }

    private static void inferFromTensors(ArchitectureConfigBuilder builder, TorchScriptMetadata metadata) {
        if (metadata.getTensors() == null || metadata.getTensors().isEmpty()) {
            return;
        }
        int[] inferredResNet = inferResNetBlocks(metadata);
        if (inferredResNet != null) {
            builder.blockCounts(inferredResNet).useBottleneck(hasResNetBottleneck(metadata));
        }
        int effBlocks = inferEfficientNetBlockCount(metadata);
        if (effBlocks > 0) {
            builder.numBlocks(effBlocks);
        }
        builder.useBatchNorm(hasVggBatchNorm(metadata));
    }

    private static void configureResNet(ArchitectureConfigBuilder builder, String arch,
                                        TorchScriptMetadata metadata) {
        int[] inferred = inferResNetBlocks(metadata);
        boolean inferredBottleneck = hasResNetBottleneck(metadata);

        if (arch.contains("18")) {
            builder.blockCounts(inferred != null ? inferred : new int[]{2, 2, 2, 2})
                    .useBottleneck(inferred != null ? inferredBottleneck : false);
        } else if (arch.contains("34")) {
            builder.blockCounts(inferred != null ? inferred : new int[]{3, 4, 6, 3})
                    .useBottleneck(inferred != null ? inferredBottleneck : false);
        } else if (arch.contains("50")) {
            builder.blockCounts(inferred != null ? inferred : new int[]{3, 4, 6, 3})
                    .useBottleneck(true);
        } else if (arch.contains("101")) {
            builder.blockCounts(inferred != null ? inferred : new int[]{3, 4, 23, 3})
                    .useBottleneck(true);
        } else if (arch.contains("152")) {
            builder.blockCounts(inferred != null ? inferred : new int[]{3, 8, 36, 3})
                    .useBottleneck(true);
        } else if (inferred != null) {
            builder.blockCounts(inferred).useBottleneck(inferredBottleneck);
        } else {
            builder.blockCounts(new int[]{2, 2, 2, 2}).useBottleneck(inferredBottleneck);
        }
    }

    private static int[] inferResNetBlocks(TorchScriptMetadata metadata) {
        if (metadata.getTensors() == null) {
            return null;
        }
        int[] maxIdx = new int[]{-1, -1, -1, -1};
        boolean any = false;
        for (TorchScriptTensorInfo t : metadata.getTensors()) {
            if (t.getName() == null) continue;
            Matcher m = RESNET_BLOCK_PATTERN.matcher(t.getName());
            if (m.find()) {
                int stage = Integer.parseInt(m.group(1)) - 1;
                int block = Integer.parseInt(m.group(2));
                if (block > maxIdx[stage]) {
                    maxIdx[stage] = block;
                }
                any = true;
            }
        }
        if (!any) {
            return null;
        }
        return new int[]{
                Math.max(0, maxIdx[0] + 1),
                Math.max(0, maxIdx[1] + 1),
                Math.max(0, maxIdx[2] + 1),
                Math.max(0, maxIdx[3] + 1)
        };
    }

    private static boolean hasResNetBottleneck(TorchScriptMetadata metadata) {
        if (metadata.getTensors() == null) {
            return false;
        }
        for (TorchScriptTensorInfo t : metadata.getTensors()) {
            if (t.getName() != null && t.getName().contains("conv3.weight")) {
                return true;
            }
        }
        return false;
    }

    private static boolean hasVggBatchNorm(TorchScriptMetadata metadata) {
        if (metadata.getTensors() == null) {
            return false;
        }
        for (TorchScriptTensorInfo t : metadata.getTensors()) {
            if (t.getName() != null && t.getName().startsWith("features.")
                    && (t.getName().contains("running_mean") || t.getName().contains("running_var"))) {
                return true;
            }
        }
        return false;
    }

    private static int inferEfficientNetBlockCount(TorchScriptMetadata metadata) {
        if (metadata.getTensors() == null) {
            return 0;
        }
        Set<Integer> indices = new HashSet<>();
        int max = -1;
        for (TorchScriptTensorInfo t : metadata.getTensors()) {
            if (t.getName() == null) continue;
            Matcher m = EFFNET_BLOCK_PATTERN.matcher(t.getName());
            if (m.find()) {
                int idx = Integer.parseInt(m.group(1));
                indices.add(idx);
                if (idx > max) max = idx;
            }
        }
        return indices.isEmpty() ? 0 : max + 1;
    }

    private static void configureVGG(ArchitectureConfigBuilder builder, String arch,
                                     TorchScriptMetadata metadata) {
        builder.useBatchNorm(arch.contains("bn") || hasVggBatchNorm(metadata));

        if (arch.contains("11")) {
            builder.layerCounts(new int[]{1, 1, 2, 2, 2});
        } else if (arch.contains("13")) {
            builder.layerCounts(new int[]{2, 2, 2, 2, 2});
        } else if (arch.contains("16")) {
            builder.layerCounts(new int[]{2, 2, 3, 3, 3});
        } else if (arch.contains("19")) {
            builder.layerCounts(new int[]{2, 2, 4, 4, 4});
        } else {
            builder.layerCounts(new int[]{2, 2, 3, 3, 3});
        }
    }

    private static void configureEfficientNet(ArchitectureConfigBuilder builder, String arch,
                                              TorchScriptMetadata metadata) {
        int inferredBlocks = inferEfficientNetBlockCount(metadata);
        if (inferredBlocks > 0) {
            builder.numBlocks(inferredBlocks);
        }
        if (arch.contains("b0")) {
            builder.widthMultiplier(1.0).depthMultiplier(1.0).resolutionMultiplier(1.0).dropoutRate(0.2);
        } else if (arch.contains("b1")) {
            builder.widthMultiplier(1.0).depthMultiplier(1.1).resolutionMultiplier(1.0).dropoutRate(0.2);
        } else if (arch.contains("b2")) {
            builder.widthMultiplier(1.1).depthMultiplier(1.2).resolutionMultiplier(1.0).dropoutRate(0.3);
        } else if (arch.contains("b3")) {
            builder.widthMultiplier(1.2).depthMultiplier(1.4).resolutionMultiplier(1.0).dropoutRate(0.3);
        } else if (arch.contains("b4")) {
            builder.widthMultiplier(1.4).depthMultiplier(1.8).resolutionMultiplier(1.0).dropoutRate(0.4);
        } else if (arch.contains("b5")) {
            builder.widthMultiplier(1.6).depthMultiplier(2.2).resolutionMultiplier(1.0).dropoutRate(0.4);
        } else if (arch.contains("b6")) {
            builder.widthMultiplier(1.8).depthMultiplier(2.6).resolutionMultiplier(1.0).dropoutRate(0.5);
        } else if (arch.contains("b7")) {
            builder.widthMultiplier(2.0).depthMultiplier(3.1).resolutionMultiplier(1.0).dropoutRate(0.5);
        }
    }
}
