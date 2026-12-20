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

package org.eclipse.deeplearning4j.vlm.model.encoder;

import lombok.Getter;
import org.eclipse.deeplearning4j.vlm.preprocessing.MuseGlimmerImageProcessor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.awt.image.BufferedImage;
import java.util.Map;

/**
 * Vision encoder runtime wrapper for Meta Muse Glimmer (1.0 / 1.5) SameDiff graphs imported from
 * either GGUF {@code mmproj} ({@code MuseGlimmerVisionArchitecture}) or HuggingFace SafeTensors
 * ({@code MuseGlimmerSafeTensorsBuilder.buildVisionGraph}).
 *
 * <p>Pairs {@link MuseGlimmerImageProcessor} with the compiled vision graph, auto-discovers I/O
 * names through {@link VisionEncoderIOConfig}, produces {@code [1, numVisionTokens, llmHidden]}
 * embeddings already normalized by {@code perception_emb_norm}, and merges them into text token
 * embeddings at Muse Glimmer's {@link #DEFAULT_IMAGE_TOKEN_ID} ({@code 200092}) positions via
 * {@link EmbeddingMerger}.</p>
 */
@Getter
public class MuseGlimmerVisionEncoder {

    public static final int DEFAULT_IMAGE_TOKEN_ID = 200092;
    public static final int DEFAULT_VIDEO_TOKEN_ID = 200091;

    private final SameDiff visionGraph;
    private final MuseGlimmerImageProcessor imageProcessor;
    private final VisionEncoderIOConfig ioConfig;
    private final DataType inputDataType;
    private final int imageTokenId;
    private final int videoTokenId;

    public MuseGlimmerVisionEncoder(SameDiff visionGraph) {
        this(visionGraph, MuseGlimmerImageProcessor.museGlimmer15(),
                DEFAULT_IMAGE_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID);
    }

    public MuseGlimmerVisionEncoder(SameDiff visionGraph, MuseGlimmerImageProcessor imageProcessor) {
        this(visionGraph, imageProcessor, DEFAULT_IMAGE_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID);
    }

    public MuseGlimmerVisionEncoder(SameDiff visionGraph, MuseGlimmerImageProcessor imageProcessor,
                                    int imageTokenId, int videoTokenId) {
        if (visionGraph == null) {
            throw new IllegalArgumentException("visionGraph must not be null");
        }
        if (imageProcessor == null) {
            throw new IllegalArgumentException("imageProcessor must not be null");
        }
        this.visionGraph = visionGraph;
        this.imageProcessor = imageProcessor;
        this.ioConfig = VisionEncoderIOConfig.discover(visionGraph);
        SDVariable pixelVar = visionGraph.getVariable(this.ioConfig.getPixelValuesName());
        this.inputDataType = pixelVar != null && pixelVar.dataType() != null
                ? pixelVar.dataType()
                : DataType.FLOAT;
        this.imageTokenId = imageTokenId;
        this.videoTokenId = videoTokenId;
    }

    /**
     * Preprocess and encode a still image into projected, {@code perception_emb_norm}-normalized
     * vision embeddings of shape {@code [1, numOutputTokens, llmHidden]}.
     */
    public INDArray encode(BufferedImage image) {
        try (MuseGlimmerImageProcessor.ProcessedInputs inputs = imageProcessor.preprocess(image, inputDataType)) {
            return encode(inputs);
        }
    }

    /**
     * Execute the Muse Glimmer vision encoder graph on pre-processed grid inputs.
     */
    public INDArray encode(MuseGlimmerImageProcessor.ProcessedInputs inputs) {
        if (inputs == null) {
            throw new IllegalArgumentException("inputs must not be null");
        }
        Map<String, INDArray> feed = inputs.toInputMap();
        String outputName = ioConfig.getPrimaryOutputName();
        Map<String, INDArray> outputs = visionGraph.output(feed, outputName);
        INDArray embeds = outputs.get(outputName);
        if (embeds == null) {
            throw new IllegalStateException("Muse Glimmer vision graph produced null output for '" + outputName + "'");
        }
        return embeds;
    }

    /**
     * Merge encoded vision embeddings into normed text embeddings at {@link #imageTokenId} slots.
     */
    public INDArray mergeIntoTextEmbeddings(INDArray textEmbeddings, INDArray visionEmbeddings, int[] tokenIds) {
        return EmbeddingMerger.mergeEmbeddings(textEmbeddings, visionEmbeddings, tokenIds, imageTokenId);
    }
}
