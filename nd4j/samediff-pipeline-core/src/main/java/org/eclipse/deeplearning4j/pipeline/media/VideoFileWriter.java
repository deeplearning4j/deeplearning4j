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
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Objects;

/**
 * Atomically writes a video frame tensor to a completed video file inside a
 * serving-owned directory.
 *
 * <p>Supports a zero-native-dependency pure-Java Motion-JPEG AVI 1.0 writer
 * ({@link Format#AVI_MJPEG}) as well as optional MP4 encoding via system
 * {@code ffmpeg} ({@link Format#MP4}). Accepts tensors shaped {@code [T,C,H,W]},
 * {@code [1,T,C,H,W]}, {@code [1,C,T,H,W]}, or {@code [T,H,W,C]}.</p>
 */
public final class VideoFileWriter {

    public enum Format {
        AVI_MJPEG("avi", "video/x-msvideo", ".avi"),
        MP4("mp4", "video/mp4", ".mp4");

        private final String id;
        private final String mediaType;
        private final String extension;

        Format(String id, String mediaType, String extension) {
            this.id = id;
            this.mediaType = mediaType;
            this.extension = extension;
        }

        public String id() {
            return id;
        }

        public String mediaType() {
            return mediaType;
        }

        public String extension() {
            return extension;
        }

        public static Format fromString(String value) {
            if (value == null || value.trim().isEmpty()) {
                return AVI_MJPEG;
            }
            String normalized = value.trim().toLowerCase(Locale.ROOT);
            if ("avi".equals(normalized) || "mjpeg".equals(normalized) || "video/x-msvideo".equals(normalized)) {
                return AVI_MJPEG;
            }
            if ("mp4".equals(normalized) || "video/mp4".equals(normalized)) {
                return MP4;
            }
            throw new IllegalArgumentException("Unsupported video output format: " + value);
        }
    }

    private final Format format;
    private final double fps;
    private final int maxFrames;
    private final ImageFileWriter frameConverter;

    public VideoFileWriter(Format format, double fps) {
        this(format, fps, 1024, new ImageFileWriter(
                ImageFileWriter.Format.JPEG,
                ImageFileWriter.TensorLayout.AUTO,
                ImageFileWriter.ValueRange.AUTO,
                ImageFileWriter.OutOfRangeBehavior.CLAMP,
                4096));
    }

    public VideoFileWriter(Format format,
                           double fps,
                           int maxFrames,
                           ImageFileWriter frameConverter) {
        this.format = Objects.requireNonNull(format, "format");
        if (!Double.isFinite(fps) || fps <= 0.0d || fps > 240.0d) {
            throw new IllegalArgumentException("fps must be finite and within (0, 240]");
        }
        if (maxFrames <= 0) {
            throw new IllegalArgumentException("maxFrames must be positive");
        }
        this.fps = fps;
        this.maxFrames = maxFrames;
        this.frameConverter = Objects.requireNonNull(frameConverter, "frameConverter");
    }

    public Format getFormat() {
        return format;
    }

    public double getFps() {
        return fps;
    }

    public Path write(INDArray videoTensor, Path outputDirectory, String fileName) throws IOException {
        Objects.requireNonNull(videoTensor, "videoTensor");
        List<BufferedImage> frames = extractFrames(videoTensor);
        return writeFrames(frames, outputDirectory, fileName);
    }

    public Path writeFrames(List<BufferedImage> frames, Path outputDirectory, String fileName) throws IOException {
        Objects.requireNonNull(frames, "frames");
        if (frames.isEmpty()) {
            throw new IllegalArgumentException("Video must contain at least one frame");
        }
        if (frames.size() > maxFrames) {
            throw new IllegalArgumentException(
                    "Frame count " + frames.size() + " exceeds maxFrames " + maxFrames);
        }
        Path directory = ImageFileWriter.requireOutputDirectory(outputDirectory);
        String safeName = ImageFileWriter.requireFileName(fileName);
        Path completed = directory.resolve(safeName).normalize();
        if (!completed.startsWith(directory)) {
            throw new IllegalArgumentException("fileName escaped outputDirectory");
        }

        int width = frames.get(0).getWidth();
        int height = frames.get(0).getHeight();
        for (int i = 1; i < frames.size(); i++) {
            BufferedImage frame = frames.get(i);
            if (frame.getWidth() != width || frame.getHeight() != height) {
                throw new IllegalArgumentException(
                        "Inconsistent frame dimensions at index " + i + ": expected "
                                + width + "x" + height + ", got " + frame.getWidth() + "x" + frame.getHeight());
            }
        }

        if (format == Format.AVI_MJPEG) {
            return writeMjpegAvi(frames, width, height, directory, completed);
        }
        return writeMp4WithFfmpeg(frames, directory, completed);
    }

    private List<BufferedImage> extractFrames(INDArray videoTensor) {
        INDArray normalized = normalizeToFrameMajor(videoTensor);
        try {
            long numFrames = normalized.size(0);
            if (numFrames <= 0 || numFrames > maxFrames) {
                throw new IllegalArgumentException(
                        "Frame count " + numFrames + " out of range (1.." + maxFrames + ")");
            }
            List<BufferedImage> frames = new ArrayList<>((int) numFrames);
            for (long t = 0; t < numFrames; t++) {
                try (INDArray slice = normalized.slice(t, 0).dup('c')) {
                    frames.add(frameConverter.toBufferedImage(slice));
                }
            }
            return frames;
        } finally {
            if (normalized != videoTensor) {
                normalized.close();
            }
        }
    }

    /**
     * Normalizes [1, C, T, H, W], [1, T, C, H, W], [T, C, H, W], or [T, H, W, C]
     * into rank-4 with axis 0 = T (frames).
     */
    private static INDArray normalizeToFrameMajor(INDArray tensor) {
        if (tensor.rank() == 5) {
            if (tensor.size(0) != 1) {
                throw new IllegalArgumentException(
                        "Expected batch=1 rank-5 video tensor, got batch=" + tensor.size(0));
            }
            INDArray squeezed = tensor.reshape(tensor.size(1), tensor.size(2), tensor.size(3), tensor.size(4));
            // Detect [C, T, H, W] (C in {1,3,4} and axis 1 is not exclusively 1/3/4)
            long d0 = squeezed.size(0);
            long d1 = squeezed.size(1);
            boolean d0IsChannel = d0 == 1 || d0 == 3 || d0 == 4;
            boolean d1IsChannel = d1 == 1 || d1 == 3 || d1 == 4;
            if (d0IsChannel && !d1IsChannel) {
                INDArray permuted = squeezed.permute(1, 0, 2, 3).dup('c');
                squeezed.close();
                return permuted;
            }
            return squeezed;
        }
        if (tensor.rank() == 4) {
            return tensor;
        }
        throw new IllegalArgumentException(
                "Expected rank-4 [T,C,H,W]/[T,H,W,C] or rank-5 [1,C,T,H,W]/[1,T,C,H,W] video tensor, got rank "
                        + tensor.rank());
    }

    private Path writeMjpegAvi(List<BufferedImage> frames,
                               int width,
                               int height,
                               Path directory,
                               Path completed) throws IOException {
        List<byte[]> jpegFrames = new ArrayList<>(frames.size());
        long moviPayloadSize = 4; // "movi" FourCC
        int maxFrameBytes = 0;

        for (BufferedImage frame : frames) {
            ByteArrayOutputStream baos = new ByteArrayOutputStream(32 * 1024);
            if (!ImageIO.write(frame, "jpg", baos)) {
                throw new IOException("No ImageIO JPEG writer available for MJPEG AVI output");
            }
            byte[] jpeg = baos.toByteArray();
            jpegFrames.add(jpeg);
            if (jpeg.length > maxFrameBytes) {
                maxFrameBytes = jpeg.length;
            }
            int padded = (jpeg.length + 1) & ~1;
            moviPayloadSize += 8L + padded;
        }

        int frameCount = jpegFrames.size();
        int fpsInt = Math.max(1, (int) Math.round(fps));
        int microSecPerFrame = (int) Math.round(1_000_000.0d / fps);

        byte[] strf = buildBitmapInfoHeader(width, height);
        byte[] strh = buildStreamHeader(fpsInt, frameCount, maxFrameBytes);
        byte[] strl = buildList("strl", concat(buildChunk("strh", strh), buildChunk("strf", strf)));
        byte[] avih = buildAviMainHeader(microSecPerFrame, maxFrameBytes * fpsInt, frameCount, width, height, maxFrameBytes);
        byte[] hdrl = buildList("hdrl", concat(buildChunk("avih", avih), strl));

        byte[] idx1 = buildIdx1(jpegFrames);

        long riffPayloadSize = 4L + hdrl.length + 8L + moviPayloadSize + 8L + idx1.length;
        if (riffPayloadSize > 0xffff_ffffL) {
            throw new IOException("AVI file exceeds 4 GiB RIFF limit");
        }

        Path temporary = Files.createTempFile(directory, ".media-vid-", ".tmp");
        try {
            try (FileChannel channel = FileChannel.open(temporary,
                    StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)) {
                ByteBuffer header = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN);
                header.put(fourcc("RIFF"));
                header.putInt((int) riffPayloadSize);
                header.put(fourcc("AVI "));
                header.flip();
                writeFully(channel, header);

                writeFully(channel, ByteBuffer.wrap(hdrl));

                ByteBuffer moviHeader = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN);
                moviHeader.put(fourcc("LIST"));
                moviHeader.putInt((int) moviPayloadSize);
                moviHeader.put(fourcc("movi"));
                moviHeader.flip();
                writeFully(channel, moviHeader);

                byte[] padByte = new byte[]{0};
                for (byte[] jpeg : jpegFrames) {
                    ByteBuffer chunkHeader = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
                    chunkHeader.put(fourcc("00dc"));
                    chunkHeader.putInt(jpeg.length);
                    chunkHeader.flip();
                    writeFully(channel, chunkHeader);
                    writeFully(channel, ByteBuffer.wrap(jpeg));
                    if ((jpeg.length & 1) == 1) {
                        writeFully(channel, ByteBuffer.wrap(padByte));
                    }
                }

                ByteBuffer idx1Header = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
                idx1Header.put(fourcc("idx1"));
                idx1Header.putInt(idx1.length);
                idx1Header.flip();
                writeFully(channel, idx1Header);
                writeFully(channel, ByteBuffer.wrap(idx1));
                channel.force(true);
            }
            ImageFileWriter.moveAtomically(temporary, completed);
            return completed;
        } catch (IOException | RuntimeException failure) {
            Files.deleteIfExists(temporary);
            throw failure;
        }
    }

    private Path writeMp4WithFfmpeg(List<BufferedImage> frames,
                                    Path directory,
                                    Path completed) throws IOException {
        Path framesDir = Files.createTempDirectory(directory, ".media-vid-frames-");
        Path temporary = Files.createTempFile(directory, ".media-vid-", ".mp4");
        try {
            for (int i = 0; i < frames.size(); i++) {
                Path framePath = framesDir.resolve(String.format(Locale.ROOT, "frame_%06d.png", i));
                ImageIO.write(frames.get(i), "png", framePath.toFile());
            }
            ProcessBuilder pb = new ProcessBuilder(
                    "ffmpeg", "-y",
                    "-framerate", String.format(Locale.ROOT, "%.3f", fps),
                    "-i", framesDir.resolve("frame_%06d.png").toString(),
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    temporary.toString());
            pb.redirectErrorStream(true);
            Process process;
            try {
                process = pb.start();
            } catch (IOException notFound) {
                throw new IOException(
                        "MP4 video encoding requires 'ffmpeg' on PATH; use format='avi' for pure-Java MJPEG output",
                        notFound);
            }
            String output = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            int exit;
            try {
                exit = process.waitFor();
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                process.destroyForcibly();
                throw new IOException("Interrupted while encoding MP4 with ffmpeg", interrupted);
            }
            if (exit != 0) {
                throw new IOException("ffmpeg failed with exit code " + exit + ": " + output);
            }
            ImageFileWriter.moveAtomically(temporary, completed);
            return completed;
        } catch (IOException | RuntimeException failure) {
            Files.deleteIfExists(temporary);
            throw failure;
        } finally {
            try (var stream = Files.list(framesDir)) {
                for (Path p : stream.collect(java.util.stream.Collectors.toList())) {
                    Files.deleteIfExists(p);
                }
            } catch (IOException ignored) {
                // Best-effort cleanup
            }
            Files.deleteIfExists(framesDir);
        }
    }

    private static byte[] buildAviMainHeader(int microSecPerFrame,
                                             int maxBytesPerSec,
                                             int totalFrames,
                                             int width,
                                             int height,
                                             int suggestedBufferSize) {
        ByteBuffer buf = ByteBuffer.allocate(56).order(ByteOrder.LITTLE_ENDIAN);
        buf.putInt(microSecPerFrame);
        buf.putInt(maxBytesPerSec);
        buf.putInt(0); // paddingGranularity
        buf.putInt(0x10); // AVIF_HASINDEX
        buf.putInt(totalFrames);
        buf.putInt(0); // initialFrames
        buf.putInt(1); // streams
        buf.putInt(suggestedBufferSize);
        buf.putInt(width);
        buf.putInt(height);
        buf.putInt(0);
        buf.putInt(0);
        buf.putInt(0);
        buf.putInt(0);
        return buf.array();
    }

    private static byte[] buildStreamHeader(int fps, int totalFrames, int suggestedBufferSize) {
        ByteBuffer buf = ByteBuffer.allocate(56).order(ByteOrder.LITTLE_ENDIAN);
        buf.put(fourcc("vids"));
        buf.put(fourcc("MJPG"));
        buf.putInt(0); // flags
        buf.putShort((short) 0); // priority
        buf.putShort((short) 0); // language
        buf.putInt(0); // initialFrames
        buf.putInt(1); // scale
        buf.putInt(fps); // rate
        buf.putInt(0); // start
        buf.putInt(totalFrames); // length
        buf.putInt(suggestedBufferSize);
        buf.putInt(-1); // quality
        buf.putInt(0); // sampleSize
        buf.putShort((short) 0);
        buf.putShort((short) 0);
        buf.putShort((short) 0);
        buf.putShort((short) 0);
        return buf.array();
    }

    private static byte[] buildBitmapInfoHeader(int width, int height) {
        ByteBuffer buf = ByteBuffer.allocate(40).order(ByteOrder.LITTLE_ENDIAN);
        buf.putInt(40); // biSize
        buf.putInt(width);
        buf.putInt(height);
        buf.putShort((short) 1); // biPlanes
        buf.putShort((short) 24); // biBitCount
        buf.put(fourcc("MJPG")); // biCompression
        buf.putInt(width * height * 3); // biSizeImage
        buf.putInt(0);
        buf.putInt(0);
        buf.putInt(0);
        buf.putInt(0);
        return buf.array();
    }

    private static byte[] buildIdx1(List<byte[]> jpegFrames) {
        ByteBuffer buf = ByteBuffer.allocate(jpegFrames.size() * 16).order(ByteOrder.LITTLE_ENDIAN);
        int offset = 4; // offset relative to start of movi payload ("movi")
        for (byte[] jpeg : jpegFrames) {
            buf.put(fourcc("00dc"));
            buf.putInt(0x10); // AVIIF_KEYFRAME
            buf.putInt(offset);
            buf.putInt(jpeg.length);
            offset += 8 + ((jpeg.length + 1) & ~1);
        }
        return buf.array();
    }

    private static byte[] buildList(String listType, byte[] payload) {
        ByteBuffer buf = ByteBuffer.allocate(12 + payload.length).order(ByteOrder.LITTLE_ENDIAN);
        buf.put(fourcc("LIST"));
        buf.putInt(4 + payload.length);
        buf.put(fourcc(listType));
        buf.put(payload);
        return buf.array();
    }

    private static byte[] buildChunk(String id, byte[] payload) {
        int padded = (payload.length + 1) & ~1;
        ByteBuffer buf = ByteBuffer.allocate(8 + padded).order(ByteOrder.LITTLE_ENDIAN);
        buf.put(fourcc(id));
        buf.putInt(payload.length);
        buf.put(payload);
        if (padded != payload.length) {
            buf.put((byte) 0);
        }
        return buf.array();
    }

    private static byte[] concat(byte[] a, byte[] b) {
        byte[] out = new byte[a.length + b.length];
        System.arraycopy(a, 0, out, 0, a.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }

    private static byte[] fourcc(String s) {
        byte[] bytes = s.getBytes(StandardCharsets.US_ASCII);
        if (bytes.length != 4) {
            throw new IllegalArgumentException("FourCC must be 4 ASCII bytes: " + s);
        }
        return bytes;
    }

    private static void writeFully(FileChannel channel, ByteBuffer buffer) throws IOException {
        while (buffer.hasRemaining()) {
            channel.write(buffer);
        }
    }
}
