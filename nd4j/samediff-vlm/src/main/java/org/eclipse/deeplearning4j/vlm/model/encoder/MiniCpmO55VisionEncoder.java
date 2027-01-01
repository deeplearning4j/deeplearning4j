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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Vision encoder runtime wrapper for MiniCPM-o 5.5 / MiniCPM-V 4.7 SameDiff graphs imported from
 * either GGUF {@code mmproj} ({@code MiniCpmO55VisionArchitecture}) or HuggingFace SafeTensors
 * ({@code MiniCpmO55SafeTensorsBuilder.buildVisionGraph}).
 *
 * <p>Handles SigLIP-style normalization ({@code (px - 0.5) / 0.5}), patchification aligned to
 * {@code patchSize * 4} (supporting the 16x 2x2 + 2x2 spatial merger), 4-tap bilinear position
 * embedding interpolation over the {@code posEmbSize x posEmbSize} table (default {@code 70x70}),
 * and {@link EmbeddingMerger} fusion into the {@code Qwen35MoeArchitecture} text stream.</p>
 */
@Getter
public class MiniCpmO55VisionEncoder {

    public static final String INPUT_PIXEL_VALUES = "pixel_values";
    public static final String INPUT_POS_INDICES = "pos_indices";
    public static final String INPUT_POS_WEIGHTS = "pos_weights";
    public static final String INPUT_GRID_HW = "grid_hw";
    public static final String OUTPUT_IMAGE_EMBEDS = "image_embeds";

    public static final int DEFAULT_PATCH_SIZE = 14;
    public static final int DEFAULT_POS_EMB_SIZE = 70;
    public static final int DEFAULT_SCALE_FACTOR = 4;

    private final SameDiff visionGraph;
    private final DataType inputDataType;
    private final int patchSize;
    private final int posEmbSize;
    private final int imageTokenId;

    public MiniCpmO55VisionEncoder(SameDiff visionGraph) {
        this(visionGraph, DEFAULT_PATCH_SIZE, DEFAULT_POS_EMB_SIZE, -1);
    }

    public MiniCpmO55VisionEncoder(SameDiff visionGraph, int patchSize, int posEmbSize, int imageTokenId) {
        if (visionGraph == null) {
            throw new IllegalArgumentException("visionGraph must not be null");
        }
        this.visionGraph = visionGraph;
        this.patchSize = Math.max(1, patchSize);
        this.posEmbSize = Math.max(1, posEmbSize);
        this.imageTokenId = imageTokenId;
        SDVariable px = visionGraph.getVariable(INPUT_PIXEL_VALUES);
        this.inputDataType = (px != null && px.dataType() != null) ? px.dataType() : DataType.FLOAT;
    }

    /**
     * Encode a {@link BufferedImage} into {@code [1, (gridH/4)*(gridW/4), llmHidden]} embeddings.
     */
    public INDArray encode(BufferedImage image) {
        if (image == null) {
            throw new IllegalArgumentException("image must not be null");
        }
        int align = patchSize * DEFAULT_SCALE_FACTOR;
        int targetH = Math.max(align, ((image.getHeight() + align - 1) / align) * align);
        int targetW = Math.max(align, ((image.getWidth() + align - 1) / align) * align);

        BufferedImage resized = image;
        if (image.getWidth() != targetW || image.getHeight() != targetH) {
            resized = new BufferedImage(targetW, targetH, BufferedImage.TYPE_INT_RGB);
            Graphics2D g = resized.createGraphics();
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BICUBIC);
            g.drawImage(image, 0, 0, targetW, targetH, null);
            g.dispose();
        }

        int gridH = targetH / patchSize;
        int gridW = targetW / patchSize;
        int numPatches = gridH * gridW;
        int patchDim = 3 * patchSize * patchSize;
        float[] patchData = new float[numPatches * patchDim];

        int pIdx = 0;
        for (int gh = 0; gh < gridH; gh++) {
            for (int gw = 0; gw < gridW; gw++) {
                int base = pIdx * patchDim;
                for (int c = 0; c < 3; c++) {
                    int chBase = base + c * patchSize * patchSize;
                    for (int py = 0; py < patchSize; py++) {
                        int y = gh * patchSize + py;
                        for (int px = 0; px < patchSize; px++) {
                            int x = gw * patchSize + px;
                            int rgb = resized.getRGB(x, y);
                            int channelVal = (c == 0) ? ((rgb >> 16) & 0xFF)
                                    : (c == 1) ? ((rgb >> 8) & 0xFF)
                                    : (rgb & 0xFF);
                            patchData[chBase + py * patchSize + px] = (channelVal / 255.0f - 0.5f) / 0.5f;
                        }
                    }
                }
                pIdx++;
            }
        }

        INDArray pixelValues = Nd4j.create(patchData, new long[]{numPatches, patchDim}, 'c');
        if (inputDataType != DataType.FLOAT) {
            INDArray cast = pixelValues.castTo(inputDataType);
            pixelValues.close();
            pixelValues = cast;
        }
        return encodePatches(pixelValues, gridH, gridW);
    }

    /**
     * Encode pre-extracted flattened patches {@code [gridH * gridW, 3 * patchSize * patchSize]}.
     */
    public INDArray encodePatches(INDArray pixelValues, int gridH, int gridW) {
        if (gridH <= 0 || gridW <= 0 || (gridH % DEFAULT_SCALE_FACTOR) != 0 || (gridW % DEFAULT_SCALE_FACTOR) != 0) {
            throw new IllegalArgumentException(
                    "gridH and gridW must be positive multiples of " + DEFAULT_SCALE_FACTOR
                            + ", got (" + gridH + ", " + gridW + ")");
        }
        INDArray[] pos = buildBilinearPosInterpolation(gridH, gridW, posEmbSize);
        INDArray gridHw = Nd4j.createFromArray(new long[]{gridH, gridW}).castTo(DataType.INT64);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put(INPUT_PIXEL_VALUES, pixelValues);
        inputs.put(INPUT_POS_INDICES, pos[0]);
        inputs.put(INPUT_POS_WEIGHTS, pos[1]);
        inputs.put(INPUT_GRID_HW, gridHw);
        try {
            Map<String, INDArray> outputs = visionGraph.output(inputs, OUTPUT_IMAGE_EMBEDS);
            return outputs.get(OUTPUT_IMAGE_EMBEDS);
        } finally {
            pos[0].close();
            pos[1].close();
            gridHw.close();
        }
    }

    /**
     * Compute 4-tap bilinear position embedding indices {@code [gridH*gridW, 4]} (INT64) and
     * weights {@code [gridH*gridW, 4]} (FLOAT) over a {@code posEmbSize x posEmbSize} table.
     */
    public static INDArray[] buildBilinearPosInterpolation(int gridH, int gridW, int posEmbSize) {
        int numPatches = gridH * gridW;
        long[] indices = new long[numPatches * 4];
        float[] weights = new float[numPatches * 4];

        for (int r = 0; r < gridH; r++) {
            float y = gridH == 1 ? 0.0f : (float) r * (posEmbSize - 1) / (gridH - 1);
            int y0 = (int) Math.floor(y);
            int y1 = Math.min(posEmbSize - 1, y0 + 1);
            float dy = y - y0;

            for (int c = 0; c < gridW; c++) {
                float x = gridW == 1 ? 0.0f : (float) c * (posEmbSize - 1) / (gridW - 1);
                int x0 = (int) Math.floor(x);
                int x1 = Math.min(posEmbSize - 1, x0 + 1);
                float dx = x - x0;

                int base = (r * gridW + c) * 4;
                indices[base] = (long) y0 * posEmbSize + x0;
                indices[base + 1] = (long) y0 * posEmbSize + x1;
                indices[base + 2] = (long) y1 * posEmbSize + x0;
                indices[base + 3] = (long) y1 * posEmbSize + x1;

                weights[base] = (1.0f - dy) * (1.0f - dx);
                weights[base + 1] = (1.0f - dy) * dx;
                weights[base + 2] = dy * (1.0f - dx);
                weights[base + 3] = dy * dx;
            }
        }

        INDArray idxArr = Nd4j.createFromArray(indices).reshape('c', numPatches, 4).castTo(DataType.INT64);
        INDArray wArr = Nd4j.create(weights, new long[]{numPatches, 4}, 'c');
        return new INDArray[]{idxArr, wArr};
    }

    /**
     * Merge encoded vision embeddings into text token embeddings at {@code imageTokenId} positions.
     */
    public INDArray mergeIntoTextEmbeddings(INDArray textEmbeddings, INDArray visionEmbeddings, int[] tokenIds) {
        if (imageTokenId < 0) {
            throw new IllegalStateException("imageTokenId must be configured (>= 0) for mergeIntoTextEmbeddings");
        }
        return EmbeddingMerger.mergeEmbeddings(textEmbeddings, visionEmbeddings, tokenIds, imageTokenId);
    }
}
