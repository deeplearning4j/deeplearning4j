/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.pipeline.media;

import org.nd4j.linalg.api.ndarray.INDArray;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Locale;
import java.util.Objects;

/**
 * Atomically writes an image tensor to a completed PNG or JPEG file inside a
 * serving-owned directory.
 *
 * <p>Supports {@code [C,H,W]}, {@code [1,C,H,W]}, {@code [H,W,C]}, and
 * {@code [1,H,W,C]} tensors with 1 (grayscale), 3 (RGB), or 4 (RGBA) channels.
 * Rejects non-finite values and path escapes.</p>
 */
public final class ImageFileWriter {

    public enum Format {
        PNG("png", "image/png", ".png"),
        JPEG("jpg", "image/jpeg", ".jpg");

        private final String imageIoName;
        private final String mediaType;
        private final String extension;

        Format(String imageIoName, String mediaType, String extension) {
            this.imageIoName = imageIoName;
            this.mediaType = mediaType;
            this.extension = extension;
        }

        public String imageIoName() {
            return imageIoName;
        }

        public String mediaType() {
            return mediaType;
        }

        public String extension() {
            return extension;
        }

        public static Format fromString(String value) {
            if (value == null || value.trim().isEmpty()) {
                return PNG;
            }
            String normalized = value.trim().toLowerCase(Locale.ROOT);
            if ("png".equals(normalized) || "image/png".equals(normalized)) {
                return PNG;
            }
            if ("jpg".equals(normalized) || "jpeg".equals(normalized) || "image/jpeg".equals(normalized)) {
                return JPEG;
            }
            throw new IllegalArgumentException("Unsupported image output format: " + value);
        }
    }

    public enum TensorLayout {
        AUTO,
        NCHW,
        NHWC
    }

    public enum ValueRange {
        AUTO,
        ZERO_TO_ONE,
        MINUS_ONE_TO_ONE
    }

    public enum OutOfRangeBehavior {
        CLAMP,
        REJECT
    }

    private final Format format;
    private final TensorLayout layout;
    private final ValueRange valueRange;
    private final OutOfRangeBehavior outOfRangeBehavior;
    private final int maxDimension;

    public ImageFileWriter() {
        this(Format.PNG, TensorLayout.AUTO, ValueRange.AUTO, OutOfRangeBehavior.CLAMP, 8192);
    }

    public ImageFileWriter(Format format,
                           TensorLayout layout,
                           ValueRange valueRange,
                           OutOfRangeBehavior outOfRangeBehavior,
                           int maxDimension) {
        this.format = Objects.requireNonNull(format, "format");
        this.layout = Objects.requireNonNull(layout, "layout");
        this.valueRange = Objects.requireNonNull(valueRange, "valueRange");
        this.outOfRangeBehavior = Objects.requireNonNull(outOfRangeBehavior, "outOfRangeBehavior");
        if (maxDimension <= 0) {
            throw new IllegalArgumentException("maxDimension must be positive");
        }
        this.maxDimension = maxDimension;
    }

    public Format getFormat() {
        return format;
    }

    public BufferedImage toBufferedImage(INDArray tensor) {
        Objects.requireNonNull(tensor, "image tensor");
        INDArray array = unwrapSingleBatch(tensor);
        long[] shape = array.shape();
        if (shape.length != 3) {
            throw new IllegalArgumentException(
                    "Expected rank-3 (or batch-1 rank-4) image tensor, got rank " + tensor.rank());
        }

        boolean channelsFirst = resolveChannelsFirst(shape);
        int channels = (int) (channelsFirst ? shape[0] : shape[2]);
        int height = (int) (channelsFirst ? shape[1] : shape[0]);
        int width = (int) (channelsFirst ? shape[2] : shape[1]);

        if (channels != 1 && channels != 3 && channels != 4) {
            throw new IllegalArgumentException("Unsupported image channel count: " + channels);
        }
        if (width <= 0 || height <= 0 || width > maxDimension || height > maxDimension) {
            throw new IllegalArgumentException(
                    "Image dimensions out of bounds: " + width + "x" + height + " (max " + maxDimension + ")");
        }

        INDArray contiguous = array.ordering() == 'c' && !array.isView() ? array : array.dup('c');
        try {
            float[] data = contiguous.data().asFloat();
            ValueRange effectiveRange = resolveValueRange(data);

            int imageType = (channels == 4 && format == Format.PNG)
                    ? BufferedImage.TYPE_INT_ARGB
                    : BufferedImage.TYPE_INT_RGB;
            BufferedImage image = new BufferedImage(width, height, imageType);
            int[] pixels = new int[width * height];
            int hw = height * width;

            for (int y = 0; y < height; y++) {
                int rowOffset = y * width;
                for (int x = 0; x < width; x++) {
                    int pixelIndex = rowOffset + x;
                    int r;
                    int g;
                    int b;
                    int a = 255;
                    if (channelsFirst) {
                        if (channels == 1) {
                            int v = toByte(data[pixelIndex], effectiveRange);
                            r = v;
                            g = v;
                            b = v;
                        } else {
                            r = toByte(data[pixelIndex], effectiveRange);
                            g = toByte(data[hw + pixelIndex], effectiveRange);
                            b = toByte(data[2 * hw + pixelIndex], effectiveRange);
                            if (channels == 4) {
                                a = toByte(data[3 * hw + pixelIndex], effectiveRange);
                            }
                        }
                    } else {
                        int base = pixelIndex * channels;
                        if (channels == 1) {
                            int v = toByte(data[base], effectiveRange);
                            r = v;
                            g = v;
                            b = v;
                        } else {
                            r = toByte(data[base], effectiveRange);
                            g = toByte(data[base + 1], effectiveRange);
                            b = toByte(data[base + 2], effectiveRange);
                            if (channels == 4) {
                                a = toByte(data[base + 3], effectiveRange);
                            }
                        }
                    }
                    pixels[pixelIndex] = (a << 24) | (r << 16) | (g << 8) | b;
                }
            }
            image.setRGB(0, 0, width, height, pixels, 0, width);
            return image;
        } finally {
            if (contiguous != array && contiguous != tensor) {
                contiguous.close();
            }
            if (array != tensor) {
                array.close();
            }
        }
    }

    public Path write(INDArray tensor, Path outputDirectory, String fileName) throws IOException {
        Path directory = requireOutputDirectory(outputDirectory);
        String safeName = requireFileName(fileName);
        Path completed = directory.resolve(safeName).normalize();
        if (!completed.startsWith(directory)) {
            throw new IllegalArgumentException("fileName escaped outputDirectory");
        }

        BufferedImage image = toBufferedImage(tensor);
        Path temporary = Files.createTempFile(directory, ".media-img-", ".tmp");
        try {
            try (OutputStream out = Files.newOutputStream(temporary)) {
                boolean written = ImageIO.write(image, format.imageIoName(), out);
                if (!written) {
                    throw new IOException("No ImageIO writer available for format: " + format.imageIoName());
                }
            }
            moveAtomically(temporary, completed);
            return completed;
        } catch (IOException | RuntimeException failure) {
            Files.deleteIfExists(temporary);
            throw failure;
        }
    }

    private INDArray unwrapSingleBatch(INDArray tensor) {
        if (tensor.rank() == 4) {
            if (tensor.size(0) != 1) {
                throw new IllegalArgumentException(
                        "Expected single-item image tensor (batch=1), got batch=" + tensor.size(0));
            }
            return tensor.reshape(tensor.size(1), tensor.size(2), tensor.size(3));
        }
        return tensor;
    }

    private boolean resolveChannelsFirst(long[] shape) {
        if (layout == TensorLayout.NCHW) {
            return true;
        }
        if (layout == TensorLayout.NHWC) {
            return false;
        }
        boolean firstIsChannel = shape[0] == 1 || shape[0] == 3 || shape[0] == 4;
        boolean lastIsChannel = shape[2] == 1 || shape[2] == 3 || shape[2] == 4;
        if (firstIsChannel && !lastIsChannel) {
            return true;
        }
        if (lastIsChannel && !firstIsChannel) {
            return false;
        }
        return true;
    }

    private ValueRange resolveValueRange(float[] data) {
        float min = Float.POSITIVE_INFINITY;
        float max = Float.NEGATIVE_INFINITY;
        for (float v : data) {
            if (!Float.isFinite(v)) {
                throw new IllegalArgumentException("Image tensor contains non-finite value: " + v);
            }
            if (v < min) min = v;
            if (v > max) max = v;
        }
        if (valueRange == ValueRange.ZERO_TO_ONE || valueRange == ValueRange.MINUS_ONE_TO_ONE) {
            return valueRange;
        }
        return min < -0.05f ? ValueRange.MINUS_ONE_TO_ONE : ValueRange.ZERO_TO_ONE;
    }

    private int toByte(float value, ValueRange range) {
        if (!Float.isFinite(value)) {
            throw new IllegalArgumentException("Image tensor contains non-finite value");
        }
        float normalized;
        if (range == ValueRange.MINUS_ONE_TO_ONE) {
            if (outOfRangeBehavior == OutOfRangeBehavior.REJECT && (value < -1.0f || value > 1.0f)) {
                throw new IllegalArgumentException("Sample outside [-1, 1]: " + value);
            }
            normalized = (value + 1.0f) * 0.5f;
        } else {
            if (outOfRangeBehavior == OutOfRangeBehavior.REJECT && (value < 0.0f || value > 1.0f)) {
                throw new IllegalArgumentException("Sample outside [0, 1]: " + value);
            }
            normalized = value;
        }
        if (normalized < 0.0f) normalized = 0.0f;
        if (normalized > 1.0f) normalized = 1.0f;
        return Math.round(normalized * 255.0f);
    }

    static Path requireOutputDirectory(Path outputDirectory) throws IOException {
        Objects.requireNonNull(outputDirectory, "outputDirectory");
        Path normalized = outputDirectory.toAbsolutePath().normalize();
        if (!Files.isDirectory(normalized, LinkOption.NOFOLLOW_LINKS)) {
            throw new IOException("outputDirectory does not exist or is not a directory: " + normalized);
        }
        return normalized.toRealPath(LinkOption.NOFOLLOW_LINKS);
    }

    static String requireFileName(String fileName) {
        if (fileName == null || fileName.trim().isEmpty()) {
            throw new IllegalArgumentException("fileName must not be blank");
        }
        if (fileName.contains("/") || fileName.contains("\\") || fileName.contains("..")) {
            throw new IllegalArgumentException("fileName must not contain path separators or traversal");
        }
        return fileName;
    }

    static void moveAtomically(Path source, Path target) throws IOException {
        try {
            Files.move(source, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } catch (AtomicMoveNotSupportedException fallback) {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }
}
