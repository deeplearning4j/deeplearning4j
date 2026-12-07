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
import lombok.Setter;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.config.PreprocessorConfig;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.memory.MultiBackendWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.awt.image.DataBufferInt;
import java.awt.image.SinglePixelPackedSampleModel;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Image preprocessor for Vision-Language Models.
 *
 * Handles the preprocessing pipeline for VLM image inputs:
 * 1. Load image from file/stream
 * 2. Resize to model's expected dimensions
 * 3. Rescale pixel values (typically 0-255 to 0-1)
 * 4. Normalize with mean and std
 * 5. Convert to model's expected format (NCHW)
 *
 * <p>Example usage:</p>
 * <pre>{@code
 * VLMImagePreprocessor preprocessor = VLMImagePreprocessor.fromConfig(
 *     new File("preprocessor_config.json")
 * );
 *
 * INDArray image = preprocessor.preprocess(new File("image.jpg"));
 * // image shape: [1, 3, height, width]
 * }</pre>
 *
 * Adam Gibson
 */
@Slf4j
@Getter
public class VLMImagePreprocessor implements AutoCloseable {

    private final PreprocessorConfig config;
    private final int targetHeight;
    private final int targetWidth;
    private final int numChannels;
    private final float[][] channelLuts;

    // Device-aware fields for multi-chip support
    @Setter
    private DeviceDescriptor targetDevice;

    @Setter
    private MultiBackendWorkspace workspace;

    private volatile ExecutorService prefetchExecutor;

    @Builder
    private VLMImagePreprocessor(PreprocessorConfig config) {
        this(config, null, null);
    }

    /**
     * Create a preprocessor with device placement.
     *
     * @param config the preprocessor config
     * @param targetDevice the target device for output tensors
     * @param workspace optional workspace for memory management
     */
    public VLMImagePreprocessor(PreprocessorConfig config, DeviceDescriptor targetDevice, MultiBackendWorkspace workspace) {
        if (config == null) {
            throw new IllegalArgumentException(
                    "PreprocessorConfig must not be null. Load from preprocessor_config.json via PreprocessorConfig.fromFile() or fromModelDirectory().");
        }
        this.config = config;
        this.targetHeight = this.config.getTargetHeight();
        this.targetWidth = this.config.getTargetWidth();
        this.numChannels = this.config.getNumChannels() != null ? this.config.getNumChannels() : 3;
        this.channelLuts = buildChannelLuts(this.config, this.numChannels);
        this.targetDevice = targetDevice;
        this.workspace = workspace;
        // prefetchExecutor is lazy-initialized only when async methods are called
    }

    private static float[][] buildChannelLuts(PreprocessorConfig cfg, int channels) {
        float[][] luts = new float[channels][256];
        boolean doRescale = cfg.isDoRescale();
        float rescaleF = (float) cfg.getRescaleFactor();
        boolean doNormalize = cfg.isDoNormalize();
        double[] mean = doNormalize ? cfg.getMean() : null;
        double[] std = doNormalize ? cfg.getStd() : null;
        int normChannels = (doNormalize && mean != null && std != null)
                ? Math.min(channels, Math.min(mean.length, std.length))
                : 0;
        for (int c = 0; c < channels; c++) {
            float[] lut = luts[c];
            float meanF = c < normChannels ? (float) mean[c] : 0.0f;
            float stdF = c < normChannels ? (float) std[c] : 1.0f;
            boolean normThis = c < normChannels;
            for (int v = 0; v < 256; v++) {
                float f = (float) v;
                if (doRescale) {
                    f = f * rescaleF;
                }
                if (normThis) {
                    f = (f - meanF) / stdF;
                }
                lut[v] = f;
            }
        }
        return luts;
    }

    /**
     * Get the prefetch executor, creating it lazily if needed.
     * Only called by async prefetch methods.
     */
    private ExecutorService getPrefetchExecutor() {
        if (prefetchExecutor == null) {
            synchronized (this) {
                if (prefetchExecutor == null) {
                    prefetchExecutor = Executors.newSingleThreadExecutor(r -> {
                        Thread t = new Thread(r, "VLMImagePreprocessor-Prefetch");
                        t.setDaemon(true);
                        return t;
                    });
                }
            }
        }
        return prefetchExecutor;
    }

    /**
     * Create a preprocessor from a config file.
     *
     * @param configFile the preprocessor_config.json file
     * @return the preprocessor
     * @throws IOException if loading fails
     */
    public static VLMImagePreprocessor fromConfig(File configFile) throws IOException {
        PreprocessorConfig config = PreprocessorConfig.fromFile(configFile);
        return new VLMImagePreprocessor(config);
    }

    /**
     * Create a preprocessor from a config object.
     *
     * @param config the preprocessor config
     * @return the preprocessor
     */
    public static VLMImagePreprocessor fromConfig(PreprocessorConfig config) {
        return new VLMImagePreprocessor(config);
    }

    /**
     * Create a preprocessor with default CLIP/ImageNet-style settings.
     * Uses 224x224 target size, standard ImageNet mean=[0.485,0.456,0.406]
     * and std=[0.229,0.224,0.225], with rescaling enabled.
     *
     * @return a new VLMImagePreprocessor with default settings
     */
    public static VLMImagePreprocessor defaultPreprocessor() {
        PreprocessorConfig config = new PreprocessorConfig();
        config.setDoResize(true);
        config.setSize(new PreprocessorConfig.ImageSize(224, 224));
        config.setDoRescale(true);
        config.setDoNormalize(true);
        config.setImageMean(new double[]{0.485, 0.456, 0.406});
        config.setImageStd(new double[]{0.229, 0.224, 0.225});
        return new VLMImagePreprocessor(config);
    }

    /**
     * Create a preprocessor by loading config from a model directory.
     * Looks for preprocessor_config.json or processor_config.json.
     *
     * @param modelDir the model directory containing preprocessor config
     * @return the preprocessor
     * @throws IOException if no config file found or parsing fails
     */
    public static VLMImagePreprocessor fromModelDirectory(File modelDir) throws IOException {
        PreprocessorConfig config = PreprocessorConfig.fromModelDirectory(modelDir);
        return new VLMImagePreprocessor(config);
    }

    /**
     * Preprocess an image from a file.
     *
     * @param imageFile the image file
     * @return preprocessed tensor [1, C, H, W]
     * @throws IOException if loading fails
     */
    public INDArray preprocess(File imageFile) throws IOException {
        BufferedImage image = ImageIO.read(imageFile);
        if (image == null) {
            throw new IOException("Failed to load image: " + imageFile.getAbsolutePath());
        }
        return preprocess(image);
    }

    /**
     * Preprocess an image from an input stream.
     *
     * @param inputStream the image stream
     * @return preprocessed tensor [1, C, H, W]
     * @throws IOException if loading fails
     */
    public INDArray preprocess(InputStream inputStream) throws IOException {
        BufferedImage image = ImageIO.read(inputStream);
        if (image == null) {
            throw new IOException("Failed to load image from stream");
        }
        return preprocess(image);
    }

    /**
     * Preprocess a BufferedImage.
     *
     * @param image the BufferedImage
     * @return preprocessed tensor [1, C, H, W]
     */
    public INDArray preprocess(BufferedImage image) {
        float[] data = new float[numChannels * targetHeight * targetWidth];
        preprocessInto(image, data, 0);
        return Nd4j.create(data, new int[]{1, numChannels, targetHeight, targetWidth});
    }

    /**
     * Resize (if needed), extract RGB pixels in bulk, and apply rescaling + normalization
     * via precomputed 256-entry per-channel LUTs directly into {@code dst[offset .. offset + C*H*W)}.
     * Thread-safe across disjoint destination slices.
     */
    public void preprocessInto(BufferedImage image, float[] dst, int offset) {
        BufferedImage src = (image.getWidth() == targetWidth && image.getHeight() == targetHeight)
                ? image
                : resize(image, targetWidth, targetHeight);
        int width = src.getWidth();
        int height = src.getHeight();
        int plane = width * height;
        int[] rgb = extractRgbBulk(src, width, height, plane);

        if (numChannels == 3) {
            float[] lutR = channelLuts[0];
            float[] lutG = channelLuts[1];
            float[] lutB = channelLuts[2];
            int offR = offset;
            int offG = offset + plane;
            int offB = offset + (plane << 1);
            for (int p = 0; p < plane; p++) {
                int pixel = rgb[p];
                dst[offR + p] = lutR[(pixel >> 16) & 0xFF];
                dst[offG + p] = lutG[(pixel >> 8) & 0xFF];
                dst[offB + p] = lutB[pixel & 0xFF];
            }
        } else {
            for (int c = 0; c < numChannels; c++) {
                float[] lut = channelLuts[c];
                int shift = c == 0 ? 16 : (c == 1 ? 8 : 0);
                int cOff = offset + c * plane;
                for (int p = 0; p < plane; p++) {
                    dst[cOff + p] = lut[(rgb[p] >> shift) & 0xFF];
                }
            }
        }
    }

    private static int[] extractRgbBulk(BufferedImage src, int width, int height, int plane) {
        int type = src.getType();
        if ((type == BufferedImage.TYPE_INT_RGB || type == BufferedImage.TYPE_INT_ARGB)
                && src.getRaster().getParent() == null
                && src.getRaster().getSampleModelTranslateX() == 0
                && src.getRaster().getSampleModelTranslateY() == 0
                && src.getRaster().getDataBuffer() instanceof DataBufferInt
                && src.getRaster().getSampleModel() instanceof SinglePixelPackedSampleModel) {
            SinglePixelPackedSampleModel sm = (SinglePixelPackedSampleModel) src.getRaster().getSampleModel();
            DataBufferInt dbi = (DataBufferInt) src.getRaster().getDataBuffer();
            if (sm.getScanlineStride() == width && dbi.getOffset() == 0) {
                int[] raw = dbi.getData();
                if (raw.length == plane) {
                    return raw;
                }
            }
        }
        return src.getRGB(0, 0, width, height, null, 0, width);
    }

    /**
     * Preprocess an already-loaded image tensor.
     *
     * @param image the image tensor (any shape, will be reshaped)
     * @return preprocessed tensor [1, C, H, W]
     */
    public INDArray preprocess(INDArray image) {
        // Ensure correct shape
        INDArray formatted = ensureNCHW(image);
        return preprocessLoaded(formatted);
    }

    /**
     * Preprocess multiple images.
     *
     * @param imageFiles the image files
     * @return list of preprocessed tensors
     * @throws IOException if loading fails
     */
    public List<INDArray> preprocessBatch(List<File> imageFiles) throws IOException {
        List<INDArray> results = new ArrayList<>(imageFiles.size());
        for (File file : imageFiles) {
            results.add(preprocess(file));
        }
        return results;
    }

    /**
     * Preprocess multiple images and stack into batch.
     *
     * @param imageFiles the image files
     * @return batched tensor [N, C, H, W]
     * @throws IOException if loading fails
     */
    public INDArray preprocessBatched(List<File> imageFiles) throws IOException {
        List<INDArray> images = preprocessBatch(imageFiles);
        return Nd4j.vstack(images);
    }

    private BufferedImage resize(BufferedImage original, int targetWidth, int targetHeight) {
        BufferedImage resized = new BufferedImage(targetWidth, targetHeight, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2d = resized.createGraphics();
        g2d.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g2d.drawImage(original, 0, 0, targetWidth, targetHeight, null);
        g2d.dispose();
        return resized;
    }

    private INDArray imageToTensor(BufferedImage image) {
        int height = image.getHeight();
        int width = image.getWidth();

        // Create tensor [1, C, H, W]
        float[] data = new float[numChannels * height * width];
        int idx = 0;

        for (int c = 0; c < numChannels; c++) {
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    int rgb = image.getRGB(x, y);
                    float value;
                    switch (c) {
                        case 0:
                            value = ((rgb >> 16) & 0xFF); // R
                            break;
                        case 1:
                            value = ((rgb >> 8) & 0xFF);  // G
                            break;
                        default:
                            value = (rgb & 0xFF);         // B
                            break;
                    }
                    data[idx++] = value;
                }
            }
        }

        return Nd4j.create(data, new int[]{1, numChannels, height, width});
    }

    private INDArray preprocessLoaded(INDArray image) {
        INDArray result = image;

        // Rescale (0-255 to 0-1 typically)
        if (config.isDoRescale()) {
            INDArray rescaled = result.mul(config.getRescaleFactor());
            if (result != image) {
                result.close();
            }
            result = rescaled;
        }

        // Normalize with mean and std
        if (config.isDoNormalize()) {
            INDArray normalized = normalize(result, config.getMean(), config.getStd());
            if (result != image) {
                result.close();
            }
            result = normalized;
        }

        return result;
    }

    private INDArray normalize(INDArray image, double[] mean, double[] std) {
        // image shape: [1, C, H, W]
        // Normalize each channel: (x - mean) / std
        // Use broadcast-based approach to avoid in-place ops on CUDA views,
        // which can cause stale data in reduction operations.

        long[] shape = image.shape();
        int numChannels = (int) shape[1];
        int channels = Math.min(numChannels, Math.min(mean.length, std.length));

        // Build [1, C, 1, 1] shaped mean and std arrays for broadcasting
        float[] meanData = new float[channels];
        float[] stdData = new float[channels];
        for (int c = 0; c < channels; c++) {
            meanData[c] = (float) mean[c];
            stdData[c] = (float) std[c];
        }

        INDArray meanArr = Nd4j.create(meanData, new int[]{1, channels, 1, 1});
        INDArray stdArr = Nd4j.create(stdData, new int[]{1, channels, 1, 1});

        // (image - mean) / std via broadcasting — returns new contiguous arrays
        INDArray subtracted = image.sub(meanArr);
        INDArray result = subtracted.div(stdArr);
        subtracted.close();

        meanArr.close();
        stdArr.close();

        return result;
    }

    private INDArray ensureNCHW(INDArray image) {
        long[] shape = image.shape();

        if (shape.length == 3) {
            // [C, H, W] -> [1, C, H, W]
            if (shape[0] == 3 || shape[0] == 1) {
                return image.reshape(1, shape[0], shape[1], shape[2]);
            }
            // [H, W, C] -> [1, C, H, W]
            if (shape[2] == 3 || shape[2] == 1) {
                return image.permute(2, 0, 1).reshape(1, shape[2], shape[0], shape[1]);
            }
        } else if (shape.length == 4) {
            // [N, H, W, C] -> [N, C, H, W]
            if (shape[3] == 3 || shape[3] == 1) {
                return image.permute(0, 3, 1, 2);
            }
            // Already [N, C, H, W]
            return image;
        }

        // Assume it's already correct
        return image;
    }

    /**
     * Extract patches from an image for Vision Transformer.
     *
     * @param image the preprocessed image [1, C, H, W]
     * @param patchSize the patch size (e.g., 16)
     * @return patches [1, num_patches, patch_dim]
     */
    public INDArray extractPatches(INDArray image, int patchSize) {
        long[] shape = image.shape();
        int channels = (int) shape[1];
        int height = (int) shape[2];
        int width = (int) shape[3];

        int numPatchesH = height / patchSize;
        int numPatchesW = width / patchSize;
        int numPatches = numPatchesH * numPatchesW;
        int patchDim = channels * patchSize * patchSize;

        INDArray patches = Nd4j.zeros(1, numPatches, patchDim);

        int patchIdx = 0;
        for (int ph = 0; ph < numPatchesH; ph++) {
            for (int pw = 0; pw < numPatchesW; pw++) {
                int startH = ph * patchSize;
                int startW = pw * patchSize;

                INDArray patch = image.get(
                        NDArrayIndex.point(0),
                        NDArrayIndex.all(),
                        NDArrayIndex.interval(startH, startH + patchSize),
                        NDArrayIndex.interval(startW, startW + patchSize)
                );

                patches.put(new org.nd4j.linalg.indexing.INDArrayIndex[]{
                        NDArrayIndex.point(0),
                        NDArrayIndex.point(patchIdx),
                        NDArrayIndex.all()
                }, patch.reshape(patchDim));

                patchIdx++;
            }
        }

        return patches;
    }

    // =========================================================================
    // Device-Aware Methods for Multi-Chip Backend Support
    // =========================================================================

    /**
     * Preprocess an image and place the result on a specific device.
     *
     * @param imageFile the image file
     * @param device the target device
     * @return preprocessed tensor on the specified device
     * @throws IOException if loading fails
     */
    public INDArray preprocessOnDevice(File imageFile, DeviceDescriptor device) throws IOException {
        INDArray result = preprocess(imageFile);
        ensureOnDevice(result, device);
        return result;
    }

    /**
     * Preprocess an image using workspace memory on a specific device.
     *
     * @param imageFile the image file
     * @param workspace the workspace for memory allocation
     * @param device the target device
     * @return preprocessed tensor in the workspace on the specified device
     * @throws IOException if loading fails
     */
    public INDArray preprocessInWorkspace(File imageFile, MultiBackendWorkspace workspace,
                                          DeviceDescriptor device) throws IOException {
        try (MemoryWorkspace ws = workspace.notifyScopeEntered()) {
            INDArray result = preprocess(imageFile);
            ensureOnDevice(result, device);
            return result;
        }
    }

    /**
     * Preprocess a BufferedImage and place on a specific device.
     *
     * @param image the BufferedImage
     * @param device the target device
     * @return preprocessed tensor on the specified device
     */
    public INDArray preprocessOnDevice(BufferedImage image, DeviceDescriptor device) {
        INDArray result = preprocess(image);
        ensureOnDevice(result, device);
        return result;
    }

    /**
     * Preprocess multiple images in parallel and place on specific devices.
     * Each image can go to a different device for distributed processing.
     *
     * @param imageFiles the image files
     * @param devices the target devices (one per image, or single device for all)
     * @return list of preprocessed tensors on their respective devices
     * @throws IOException if loading fails
     */
    public List<INDArray> preprocessBatchOnDevices(List<File> imageFiles,
                                                   List<DeviceDescriptor> devices) throws IOException {
        if (devices.size() != 1 && devices.size() != imageFiles.size()) {
            throw new IllegalArgumentException(
                    "Devices list must have 1 element or match imageFiles size");
        }

        List<INDArray> results = new ArrayList<>(imageFiles.size());
        for (int i = 0; i < imageFiles.size(); i++) {
            DeviceDescriptor device = devices.size() == 1 ? devices.get(0) : devices.get(i);
            results.add(preprocessOnDevice(imageFiles.get(i), device));
        }
        return results;
    }

    /**
     * Asynchronously preprocess an image and prefetch to a device.
     * Returns immediately with a future that completes when preprocessing and transfer are done.
     *
     * @param imageFile the image file
     * @param device the target device
     * @return future containing the preprocessed tensor on the device
     */
    public CompletableFuture<INDArray> preprocessAsync(File imageFile, DeviceDescriptor device) {
        return CompletableFuture.supplyAsync(() -> {
            try {
                return preprocessOnDevice(imageFile, device);
            } catch (IOException e) {
                throw new RuntimeException("Failed to preprocess image: " + imageFile, e);
            }
        }, getPrefetchExecutor());
    }

    /**
     * Prefetch an image to a device for later use.
     * The image is preprocessed and transferred to the device in the background.
     *
     * @param imageFile the image file to prefetch
     * @param device the target device
     * @return future that completes when prefetch is done
     */
    public CompletableFuture<Void> prefetchImage(File imageFile, DeviceDescriptor device) {
        return CompletableFuture.runAsync(() -> {
            try {
                INDArray result = preprocess(imageFile);
                DataBuffer buffer = result.data();
                if (buffer != null && buffer.isHybrid()) {
                    buffer.asHybrid().prefetch(device);
                }
            } catch (IOException e) {
                log.warn("Failed to prefetch image: {}", imageFile, e);
            }
        }, getPrefetchExecutor());
    }

    /**
     * Preprocess and extract patches on a specific device.
     *
     * @param imageFile the image file
     * @param patchSize the patch size for ViT
     * @param device the target device
     * @return patches tensor on the specified device
     * @throws IOException if loading fails
     */
    public INDArray preprocessAndExtractPatchesOnDevice(File imageFile, int patchSize,
                                                        DeviceDescriptor device) throws IOException {
        INDArray preprocessed = preprocessOnDevice(imageFile, device);
        INDArray patches = extractPatches(preprocessed, patchSize);
        ensureOnDevice(patches, device);
        return patches;
    }

    /**
     * Create a preprocessor configured for a specific device.
     *
     * @param config the preprocessor config
     * @param device the target device
     * @return preprocessor that will place outputs on the specified device
     */
    public static VLMImagePreprocessor forDevice(PreprocessorConfig config, DeviceDescriptor device) {
        return new VLMImagePreprocessor(config, device, null);
    }

    /**
     * Create a preprocessor with workspace-based allocation on a specific device.
     *
     * @param config the preprocessor config
     * @param device the target device
     * @param workspace the workspace for memory management
     * @return preprocessor using workspace allocation
     */
    public static VLMImagePreprocessor forDeviceWithWorkspace(PreprocessorConfig config,
                                                               DeviceDescriptor device,
                                                               MultiBackendWorkspace workspace) {
        return new VLMImagePreprocessor(config, device, workspace);
    }

    /**
     * Ensure an INDArray is available on the specified device.
     * If targetDevice is set and device is null, uses targetDevice.
     *
     * @param array the array to transfer
     * @param device the target device (or null to use default targetDevice)
     */
    private void ensureOnDevice(INDArray array, DeviceDescriptor device) {
        DeviceDescriptor effectiveDevice = device != null ? device : this.targetDevice;
        if (effectiveDevice == null) {
            return;
        }

        DataBuffer buffer = array.data();
        if (buffer != null && buffer.isHybrid()) {
            buffer.asHybrid().ensureAvailableOn(effectiveDevice);
        }
    }

    @Override
    public void close() {
        shutdown();
    }

    /**
     * Shutdown the prefetch executor.
     * Should be called when the preprocessor is no longer needed.
     */
    public void shutdown() {
        if (prefetchExecutor != null && !prefetchExecutor.isShutdown()) {
            prefetchExecutor.shutdown();
            try {
                // Wait up to 5 seconds for pending tasks to complete
                if (!prefetchExecutor.awaitTermination(5, java.util.concurrent.TimeUnit.SECONDS)) {
                    prefetchExecutor.shutdownNow();
                    // Wait a bit more for tasks to respond to cancellation
                    prefetchExecutor.awaitTermination(2, java.util.concurrent.TimeUnit.SECONDS);
                }
            } catch (InterruptedException e) {
                prefetchExecutor.shutdownNow();
                Thread.currentThread().interrupt();
            }
        }
    }
}
