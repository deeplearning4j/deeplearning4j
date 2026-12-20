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

package org.eclipse.deeplearning4j.vlm.preprocessing;

import lombok.Builder;
import lombok.Getter;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Image preprocessor for Meta Muse Glimmer (1.0 / 1.5) vision encoders, matching HuggingFace
 * {@code MuseGlimmerImageProcessor} and llama.cpp {@code mtmd-subcontext.cpp} /
 * {@code mtmd_graph_muse_glimmer}.
 *
 * <p>Produces the exact dynamic graph inputs consumed by {@code MuseGlimmerVisionArchitecture}:</p>
 * <ul>
 *   <li>{@code pixel_values} ({@code [n_tok, patchTemporal * 3 * patchSize * patchSize]})</li>
 *   <li>{@code pos_indices} ({@code INT64 [n_tok, 4]}) and {@code pos_weights} ({@code FLOAT [n_tok, 4]})
 *       for bilinear ({@code align_corners=False}, {@code padding_mode="zeros"}) resampling of the
 *       learned {@code posEmbHeight x posEmbWidth} 2-D position table</li>
 *   <li>{@code window_index} and {@code reverse_window_index} ({@code INT64 [n_tok]}) grouping raster
 *       patches into {@code posEmbHeight x posEmbWidth} windows</li>
 *   <li>{@code pos_w} and {@code pos_h} ({@code FLOAT [n_tok]}) 1-indexed 2-D axial RoPE coordinates
 *       in window-permuted order</li>
 *   <li>{@code window_mask} ({@code FLOAT [1, 1, n_tok, n_tok]}) block-diagonal additive attention mask</li>
 *   <li>{@code pixel_shuffle_index} ({@code INT64 [n_out * mergeSize^2]}) for {@code mergeSize x mergeSize}
 *       spatial token merging</li>
 * </ul>
 */
@Getter
@Builder
public class MuseGlimmerImageProcessor {

    public static final int DEFAULT_PATCH_SIZE = 14;
    public static final int DEFAULT_PATCH_TEMPORAL = 2;
    public static final int DEFAULT_MERGE_SIZE = 2;
    public static final int DEFAULT_POS_EMB_HEIGHT = 32;
    public static final int DEFAULT_POS_EMB_WIDTH = 32;
    public static final int DEFAULT_MAX_IMAGE_TOKENS = 1024;
    public static final float DEFAULT_MEAN = 0.5f;
    public static final float DEFAULT_STD = 0.5f;
    public static final float MASK_NEG_INF = -1e9f;

    @Builder.Default
    private final int patchSize = DEFAULT_PATCH_SIZE;

    @Builder.Default
    private final int patchTemporal = DEFAULT_PATCH_TEMPORAL;

    @Builder.Default
    private final int mergeSize = DEFAULT_MERGE_SIZE;

    @Builder.Default
    private final int posEmbHeight = DEFAULT_POS_EMB_HEIGHT;

    @Builder.Default
    private final int posEmbWidth = DEFAULT_POS_EMB_WIDTH;

    @Builder.Default
    private final int maxImageTokens = DEFAULT_MAX_IMAGE_TOKENS;

    /**
     * {@code true} for Muse Glimmer 1.5 ({@code use_ij_pos_encoding: true}, unswapped {@code (h, w)}
     * lookup into the position table); {@code false} for Muse Glimmer 1.0 (swapped {@code (w, h)}).
     */
    @Builder.Default
    private final boolean useIjPosEncoding = true;

    @Builder.Default
    private final float[] imageMean = new float[]{DEFAULT_MEAN, DEFAULT_MEAN, DEFAULT_MEAN};

    @Builder.Default
    private final float[] imageStd = new float[]{DEFAULT_STD, DEFAULT_STD, DEFAULT_STD};

    /**
     * Create a default Muse Glimmer 1.5 image processor ({@code patch_size=14},
     * {@code patch_temporal=2}, {@code merge_size=2}, {@code pos_emb=32x32},
     * {@code use_ij_pos_encoding=true}).
     */
    public static MuseGlimmerImageProcessor museGlimmer15() {
        return MuseGlimmerImageProcessor.builder().useIjPosEncoding(true).build();
    }

    /**
     * Create a default Muse Glimmer 1.0 image processor ({@code use_ij_pos_encoding=false}).
     */
    public static MuseGlimmerImageProcessor museGlimmer10() {
        return MuseGlimmerImageProcessor.builder().useIjPosEncoding(false).build();
    }

    /**
     * Compute target {@code [resizedHeight, resizedWidth]} divisible by {@code patchSize * mergeSize}
     * while preserving aspect ratio within {@code [factor^2, maxImageTokens * factor^2]} pixels,
     * matching {@code smart_resize} in HuggingFace {@code image_processing_muse_glimmer.py}.
     */
    public int[] smartResize(int height, int width) {
        int factor = patchSize * mergeSize;
        if (height <= 0 || width <= 0) {
            throw new IllegalArgumentException("Image dimensions must be positive: " + height + "x" + width);
        }
        long minPixels = (long) factor * factor;
        long maxPixels = (long) maxImageTokens * factor * factor;

        int hBar = Math.max(factor, roundToFactor(height, factor));
        int wBar = Math.max(factor, roundToFactor(width, factor));

        if ((long) hBar * wBar > maxPixels) {
            double beta = Math.sqrt(((double) height * width) / (double) maxPixels);
            hBar = Math.max(factor, ((int) Math.floor(height / beta / factor)) * factor);
            wBar = Math.max(factor, ((int) Math.floor(width / beta / factor)) * factor);
        } else if ((long) hBar * wBar < minPixels) {
            double beta = Math.sqrt((double) minPixels / ((double) height * width));
            hBar = Math.max(factor, ((int) Math.ceil(height * beta / factor)) * factor);
            wBar = Math.max(factor, ((int) Math.ceil(width * beta / factor)) * factor);
        }
        return new int[]{hBar, wBar};
    }

    private static int roundToFactor(int value, int factor) {
        return (int) (Math.round((double) value / factor) * factor);
    }

    /**
     * Resize, normalize, patchify, and build all dynamic vision encoder inputs for a still image.
     */
    public ProcessedInputs preprocess(BufferedImage image, DataType targetDtype) {
        if (image == null) {
            throw new IllegalArgumentException("Input image must not be null");
        }
        int[] dims = smartResize(image.getHeight(), image.getWidth());
        int targetH = dims[0];
        int targetW = dims[1];

        BufferedImage resized = resizeBicubic(image, targetW, targetH);
        float[] chw = new float[3 * targetH * targetW];
        int hw = targetH * targetW;
        for (int y = 0; y < targetH; y++) {
            for (int x = 0; x < targetW; x++) {
                int rgb = resized.getRGB(x, y);
                float r = ((rgb >>> 16) & 0xFF) / 255.0f;
                float g = ((rgb >>> 8) & 0xFF) / 255.0f;
                float b = (rgb & 0xFF) / 255.0f;
                int idx = y * targetW + x;
                chw[idx] = (r - imageMean[0]) / imageStd[0];
                chw[hw + idx] = (g - imageMean[1]) / imageStd[1];
                chw[2 * hw + idx] = (b - imageMean[2]) / imageStd[2];
            }
        }
        return preprocessNormalizedChw(chw, targetH, targetW, targetDtype);
    }

    /**
     * Patchify an already-resized, already-normalized {@code [3, height, width]} float array (C-order)
     * and build all dynamic vision encoder inputs. {@code height} and {@code width} must be positive
     * multiples of {@code patchSize * mergeSize}.
     */
    public ProcessedInputs preprocessNormalizedChw(float[] chw, int height, int width, DataType targetDtype) {
        int factor = patchSize * mergeSize;
        if (height <= 0 || width <= 0 || height % factor != 0 || width % factor != 0) {
            throw new IllegalArgumentException(
                    "Height and width must be positive multiples of patchSize*mergeSize (" + factor
                            + "), got " + height + "x" + width);
        }
        if (chw == null || chw.length != 3 * height * width) {
            throw new IllegalArgumentException(
                    "Expected CHW float array of length " + (3 * height * width));
        }

        int gridH = height / patchSize;
        int gridW = width / patchSize;
        int nTok = gridH * gridW;
        int singleFramePatchDim = 3 * patchSize * patchSize;
        int patchInputDim = patchTemporal * singleFramePatchDim;

        // Patchify in exact (temporal, channel, ph, pw) C-order; still images duplicate across patchTemporal.
        float[] patches = new float[nTok * patchInputDim];
        int hw = height * width;
        for (int gh = 0; gh < gridH; gh++) {
            for (int gw = 0; gw < gridW; gw++) {
                int tok = gh * gridW + gw;
                int baseOff = tok * patchInputDim;
                for (int c = 0; c < 3; c++) {
                    int cOff = c * hw;
                    for (int ph = 0; ph < patchSize; ph++) {
                        int y = gh * patchSize + ph;
                        int rowOff = cOff + y * width + gw * patchSize;
                        int dstOff = baseOff + (c * patchSize + ph) * patchSize;
                        System.arraycopy(chw, rowOff, patches, dstOff, patchSize);
                    }
                }
                for (int t = 1; t < patchTemporal; t++) {
                    System.arraycopy(patches, baseOff, patches, baseOff + t * singleFramePatchDim, singleFramePatchDim);
                }
            }
        }

        INDArray pixelValuesF32 = Nd4j.create(patches, new long[]{nTok, patchInputDim}, 'c');
        INDArray pixelValues;
        if (targetDtype != null && targetDtype != DataType.FLOAT) {
            pixelValues = pixelValuesF32.castTo(targetDtype);
            pixelValuesF32.close();
        } else {
            pixelValues = pixelValuesF32;
        }

        return buildGridMetadata(pixelValues, gridH, gridW);
    }

    /**
     * Build the exact grid geometry inputs ({@code pos_indices}, {@code pos_weights},
     * {@code window_index}, {@code reverse_window_index}, {@code pos_w}, {@code pos_h},
     * {@code window_mask}, {@code pixel_shuffle_index}) for a pre-patchified {@code pixelValues}
     * tensor of shape {@code [gridH * gridW, patchInputDim]}.
     */
    public ProcessedInputs buildGridMetadata(INDArray pixelValues, int gridH, int gridW) {
        if (gridH <= 0 || gridW <= 0 || gridH % mergeSize != 0 || gridW % mergeSize != 0) {
            throw new IllegalArgumentException(
                    "gridH and gridW must be positive multiples of mergeSize (" + mergeSize
                            + "), got " + gridH + "x" + gridW);
        }
        int nTok = gridH * gridW;
        if (pixelValues == null || pixelValues.rank() != 2 || pixelValues.size(0) != nTok) {
            throw new IllegalArgumentException(
                    "pixelValues must have shape [" + nTok + ", patchInputDim], got "
                            + (pixelValues == null ? "null" : Arrays.toString(pixelValues.shape())));
        }

        // 1. Bilinear 4-tap position embedding lookup (align_corners=False, padding_mode="zeros")
        long[] posIdxData = new long[nTok * 4];
        float[] posWgtData = new float[nTok * 4];
        for (int h = 0; h < gridH; h++) {
            double y = (h + 0.5) * posEmbHeight / gridH - 0.5;
            for (int w = 0; w < gridW; w++) {
                double x = (w + 0.5) * posEmbWidth / gridW - 0.5;
                double row = useIjPosEncoding ? y : x;
                double col = useIjPosEncoding ? x : y;

                int r0 = (int) Math.floor(row);
                int c0 = (int) Math.floor(col);
                double dr = row - r0;
                double dc = col - c0;

                int[] rr = new int[]{r0, r0, r0 + 1, r0 + 1};
                int[] cc = new int[]{c0, c0 + 1, c0, c0 + 1};
                double[] ww = new double[]{
                        (1.0 - dr) * (1.0 - dc),
                        (1.0 - dr) * dc,
                        dr * (1.0 - dc),
                        dr * dc
                };

                int tok = h * gridW + w;
                for (int k = 0; k < 4; k++) {
                    int r = rr[k];
                    int c = cc[k];
                    if (r >= 0 && r < posEmbHeight && c >= 0 && c < posEmbWidth) {
                        posIdxData[tok * 4 + k] = (long) r * posEmbWidth + c;
                        posWgtData[tok * 4 + k] = (float) ww[k];
                    } else {
                        posIdxData[tok * 4 + k] = 0L;
                        posWgtData[tok * 4 + k] = 0.0f;
                    }
                }
            }
        }

        // 2. Window grouping permutation (posEmbHeight x posEmbWidth windows) + inverse + 1-indexed RoPE coords
        long[] winIdxData = new long[nTok];
        long[] revWinIdxData = new long[nTok];
        int[] windowIdOfToken = new int[nTok];
        float[] posWData = new float[nTok];
        float[] posHData = new float[nTok];

        int numWinH = (gridH + posEmbHeight - 1) / posEmbHeight;
        int numWinW = (gridW + posEmbWidth - 1) / posEmbWidth;
        int cursor = 0;
        int winId = 0;
        for (int wh = 0; wh < numWinH; wh++) {
            int rStart = wh * posEmbHeight;
            int rEnd = Math.min(rStart + posEmbHeight, gridH);
            for (int ww = 0; ww < numWinW; ww++) {
                int cStart = ww * posEmbWidth;
                int cEnd = Math.min(cStart + posEmbWidth, gridW);
                for (int r = rStart; r < rEnd; r++) {
                    for (int c = cStart; c < cEnd; c++) {
                        int orig = r * gridW + c;
                        winIdxData[cursor] = orig;
                        revWinIdxData[orig] = cursor;
                        windowIdOfToken[cursor] = winId;
                        // 1-indexed (w + 1, h + 1) matching modeling_muse_glimmer.py:839 & mtmd-subcontext.cpp:1570
                        posWData[cursor] = (float) (c + 1);
                        posHData[cursor] = (float) (r + 1);
                        cursor++;
                    }
                }
                winId++;
            }
        }

        // 3. Block-diagonal window attention mask [1, 1, nTok, nTok]
        float[] maskData = new float[nTok * nTok];
        for (int i = 0; i < nTok; i++) {
            int wi = windowIdOfToken[i];
            int rowOff = i * nTok;
            for (int j = 0; j < nTok; j++) {
                maskData[rowOff + j] = (wi == windowIdOfToken[j]) ? 0.0f : MASK_NEG_INF;
            }
        }

        // 4. Pixel shuffle gather index: group mergeSize x mergeSize spatial blocks
        int outH = gridH / mergeSize;
        int outW = gridW / mergeSize;
        long[] shuffleIdxData = new long[nTok];
        int sCursor = 0;
        for (int cr = 0; cr < outH; cr++) {
            for (int cc = 0; cc < outW; cc++) {
                for (int dr = 0; dr < mergeSize; dr++) {
                    for (int dc = 0; dc < mergeSize; dc++) {
                        shuffleIdxData[sCursor++] = (long) (cr * mergeSize + dr) * gridW + (cc * mergeSize + dc);
                    }
                }
            }
        }

        return new ProcessedInputs(
                pixelValues,
                Nd4j.createFromArray(posIdxData).reshape('c', nTok, 4),
                Nd4j.create(posWgtData, new long[]{nTok, 4}, 'c'),
                Nd4j.createFromArray(winIdxData),
                Nd4j.createFromArray(revWinIdxData),
                Nd4j.create(posWData, new long[]{nTok}, 'c'),
                Nd4j.create(posHData, new long[]{nTok}, 'c'),
                Nd4j.create(maskData, new long[]{1, 1, nTok, nTok}, 'c'),
                Nd4j.createFromArray(shuffleIdxData),
                gridH,
                gridW,
                outH * outW
        );
    }

    private static BufferedImage resizeBicubic(BufferedImage src, int targetW, int targetH) {
        if (src.getWidth() == targetW && src.getHeight() == targetH) {
            return src;
        }
        BufferedImage dst = new BufferedImage(targetW, targetH, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = dst.createGraphics();
        try {
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BICUBIC);
            g.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);
            g.drawImage(src, 0, 0, targetW, targetH, null);
        } finally {
            g.dispose();
        }
        return dst;
    }

    /**
     * Precomputed tensor inputs for a single image pass through {@code MuseGlimmerVisionArchitecture}.
     */
    @Getter
    public static final class ProcessedInputs implements AutoCloseable {
        private final INDArray pixelValues;
        private final INDArray posIndices;
        private final INDArray posWeights;
        private final INDArray windowIndex;
        private final INDArray reverseWindowIndex;
        private final INDArray posW;
        private final INDArray posH;
        private final INDArray windowMask;
        private final INDArray pixelShuffleIndex;
        private final int gridHeight;
        private final int gridWidth;
        private final int numOutputTokens;

        public ProcessedInputs(INDArray pixelValues, INDArray posIndices, INDArray posWeights,
                               INDArray windowIndex, INDArray reverseWindowIndex,
                               INDArray posW, INDArray posH, INDArray windowMask,
                               INDArray pixelShuffleIndex,
                               int gridHeight, int gridWidth, int numOutputTokens) {
            this.pixelValues = pixelValues;
            this.posIndices = posIndices;
            this.posWeights = posWeights;
            this.windowIndex = windowIndex;
            this.reverseWindowIndex = reverseWindowIndex;
            this.posW = posW;
            this.posH = posH;
            this.windowMask = windowMask;
            this.pixelShuffleIndex = pixelShuffleIndex;
            this.gridHeight = gridHeight;
            this.gridWidth = gridWidth;
            this.numOutputTokens = numOutputTokens;
        }

        /**
         * Build the placeholder feed map matching {@code MuseGlimmerVisionArchitecture}'s graph inputs.
         */
        public Map<String, INDArray> toInputMap() {
            Map<String, INDArray> inputs = new LinkedHashMap<>(9);
            inputs.put("pixel_values", pixelValues);
            inputs.put("pos_indices", posIndices);
            inputs.put("pos_weights", posWeights);
            inputs.put("window_index", windowIndex);
            inputs.put("reverse_window_index", reverseWindowIndex);
            inputs.put("pos_w", posW);
            inputs.put("pos_h", posH);
            inputs.put("window_mask", windowMask);
            inputs.put("pixel_shuffle_index", pixelShuffleIndex);
            return inputs;
        }

        @Override
        public void close() {
            closeQuietly(pixelValues);
            closeQuietly(posIndices);
            closeQuietly(posWeights);
            closeQuietly(windowIndex);
            closeQuietly(reverseWindowIndex);
            closeQuietly(posW);
            closeQuietly(posH);
            closeQuietly(windowMask);
            closeQuietly(pixelShuffleIndex);
        }

        private static void closeQuietly(INDArray arr) {
            if (arr != null && !arr.wasClosed()) {
                arr.close();
            }
        }
    }
}
