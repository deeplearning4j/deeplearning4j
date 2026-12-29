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

package org.eclipse.deeplearning4j.audio.kokoro;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.Closeable;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * Loader and registry for Kokoro TTS speaker style embeddings.
 *
 * <p>Supports all standard Kokoro ONNX voice formats:</p>
 * <ul>
 *   <li>Raw little-endian float32 {@code .bin} voice files from
 *       {@code onnx-community/Kokoro-82M-v1.0-ONNX/voices/*.bin} of shape {@code [N, 1, 256]}.</li>
 *   <li>A directory containing multiple {@code *.bin} voice files (mapped by filename stem).</li>
 *   <li>NumPy {@code .npz} voice bundles such as {@code voices-v1.0.bin} from
 *       {@code thewh1teagle/kokoro-onnx} (ZIP archive of {@code <voice>.npy} float32 arrays).</li>
 * </ul>
 */
public final class KokoroVoicePack implements Closeable {

    public static final int STYLE_DIM = 256;

    private final Map<String, INDArray> voices;

    private KokoroVoicePack(Map<String, INDArray> voices) {
        this.voices = voices;
    }

    /**
     * Load voices from a file (single raw {@code .bin} or {@code .npz} archive) or a directory
     * of {@code *.bin} voice files.
     */
    public static KokoroVoicePack load(Path path) throws IOException {
        Objects.requireNonNull(path, "path");
        if (Files.isDirectory(path)) {
            return fromDirectory(path);
        }
        if (!Files.isRegularFile(path)) {
            throw new IOException("Voice path does not exist: " + path);
        }
        byte[] bytes = Files.readAllBytes(path);
        if (isZipArchive(bytes)) {
            return fromNpzBytes(bytes);
        }
        String voiceName = stripExtension(path.getFileName().toString());
        return fromRawFloat32Bytes(voiceName, bytes);
    }

    /**
     * Load a single raw float32 {@code .bin} voice file under an explicit voice name.
     */
    public static KokoroVoicePack fromRawBinFile(String voiceName, Path binFile) throws IOException {
        Objects.requireNonNull(voiceName, "voiceName");
        Objects.requireNonNull(binFile, "binFile");
        return fromRawFloat32Bytes(voiceName, Files.readAllBytes(binFile));
    }

    /**
     * Load all {@code *.bin} / {@code *.npy} files in a directory.
     */
    public static KokoroVoicePack fromDirectory(Path directory) throws IOException {
        Objects.requireNonNull(directory, "directory");
        Map<String, INDArray> loaded = new LinkedHashMap<>();
        try (Stream<Path> files = Files.list(directory)) {
            for (Path file : files.sorted().collect(Collectors.toList())) {
                if (!Files.isRegularFile(file)) {
                    continue;
                }
                String fileName = file.getFileName().toString();
                String lower = fileName.toLowerCase(Locale.ROOT);
                if (lower.endsWith(".bin")) {
                    byte[] bytes = Files.readAllBytes(file);
                    if (isZipArchive(bytes)) {
                        loaded.putAll(parseNpzEntries(bytes));
                    } else {
                        loaded.put(stripExtension(fileName), parseRawFloat32Voice(bytes));
                    }
                } else if (lower.endsWith(".npy")) {
                    loaded.put(stripExtension(fileName), parseNpyFloat32Voice(Files.readAllBytes(file)));
                } else if (lower.endsWith(".npz")) {
                    loaded.putAll(parseNpzEntries(Files.readAllBytes(file)));
                }
            }
        }
        if (loaded.isEmpty()) {
            throw new IOException("No voice embedding files found in directory: " + directory);
        }
        return new KokoroVoicePack(loaded);
    }

    /**
     * Construct a voice pack directly from in-memory voice tables (each {@code [N, 256]} or {@code [N, 1, 256]}).
     */
    public static KokoroVoicePack fromMap(Map<String, INDArray> voiceTables) {
        Objects.requireNonNull(voiceTables, "voiceTables");
        if (voiceTables.isEmpty()) {
            throw new IllegalArgumentException("voiceTables must not be empty");
        }
        Map<String, INDArray> normalized = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> entry : voiceTables.entrySet()) {
            normalized.put(entry.getKey(), normalizeTableShape(entry.getValue()));
        }
        return new KokoroVoicePack(normalized);
    }

    public Set<String> voiceNames() {
        return Collections.unmodifiableSet(voices.keySet());
    }

    public boolean hasVoice(String voiceName) {
        if (voiceName == null || voiceName.isBlank()) {
            return false;
        }
        if (voices.containsKey(voiceName)) {
            return true;
        }
        if (voiceName.indexOf('+') >= 0 || voiceName.indexOf('*') >= 0) {
            return parseBlendSpec(voiceName, false) != null;
        }
        return false;
    }

    /**
     * Return the {@code [1, 256]} FLOAT32 style vector for a given voice (or weighted voice blend
     * expression such as {@code "af_heart*0.6+af_bella*0.4"} or {@code "af_heart+af_bella"})
     * and phoneme token count.
     *
     * <p>Follows the {@code onnx-community/Kokoro-82M-v1.0-ONNX} convention: indexes row
     * {@code clamp(phonemeTokenCount, 0, numRows - 1)}.</p>
     */
    public INDArray styleFor(String voiceName, int phonemeTokenCount) {
        INDArray table = voices.get(voiceName);
        if (table != null) {
            return sliceRow(table, phonemeTokenCount);
        }
        if (voiceName != null && (voiceName.indexOf('+') >= 0 || voiceName.indexOf('*') >= 0)) {
            Map<String, Float> weights = parseBlendSpec(voiceName, true);
            return blendWeightedStyles(weights, phonemeTokenCount);
        }
        throw new IllegalArgumentException(
                "Unknown Kokoro voice '" + voiceName + "'. Available voices: " + voices.keySet());
    }

    /**
     * Linearly interpolate two voices: {@code alpha * voiceA + (1 - alpha) * voiceB}.
     */
    public INDArray blendStyles(String voiceA, String voiceB, float alpha, int phonemeTokenCount) {
        if (!Float.isFinite(alpha) || alpha < 0.0f || alpha > 1.0f) {
            throw new IllegalArgumentException("alpha must be between 0 and 1, got: " + alpha);
        }
        try (INDArray a = styleFor(voiceA, phonemeTokenCount);
             INDArray b = styleFor(voiceB, phonemeTokenCount)) {
            INDArray blended = a.mul(alpha);
            try {
                b.muli(1.0f - alpha);
                blended.addi(b);
                return blended;
            } catch (RuntimeException e) {
                blended.close();
                throw e;
            }
        }
    }

    private INDArray sliceRow(INDArray table, int phonemeTokenCount) {
        long numRows = table.size(0);
        long rowIdx = Math.max(0L, Math.min(numRows - 1L, phonemeTokenCount));
        try (INDArray row = table.get(NDArrayIndex.point(rowIdx), NDArrayIndex.all());
             INDArray reshaped = row.reshape(1, STYLE_DIM)) {
            return reshaped.dup();
        }
    }

    private INDArray blendWeightedStyles(Map<String, Float> weights, int phonemeTokenCount) {
        float totalWeight = 0.0f;
        for (float w : weights.values()) {
            totalWeight += w;
        }
        INDArray acc = null;
        try {
            for (Map.Entry<String, Float> entry : weights.entrySet()) {
                float normWeight = entry.getValue() / totalWeight;
                try (INDArray part = sliceRow(voices.get(entry.getKey()), phonemeTokenCount)) {
                    part.muli(normWeight);
                    if (acc == null) {
                        acc = part.dup();
                    } else {
                        acc.addi(part);
                    }
                }
            }
            return acc;
        } catch (RuntimeException e) {
            if (acc != null && !acc.wasClosed()) {
                acc.close();
            }
            throw e;
        }
    }

    private Map<String, Float> parseBlendSpec(String spec, boolean throwOnError) {
        String[] terms = spec.split("\\+", -1);
        Map<String, Float> weights = new LinkedHashMap<>();
        for (String rawTerm : terms) {
            String term = rawTerm.trim();
            if (term.isEmpty()) {
                if (throwOnError) {
                    throw new IllegalArgumentException("Invalid empty term in voice blend spec: '" + spec + "'");
                }
                return null;
            }
            String name;
            float weight = 1.0f;
            int starIdx = term.indexOf('*');
            if (starIdx >= 0) {
                if (term.indexOf('*', starIdx + 1) >= 0) {
                    if (throwOnError) {
                        throw new IllegalArgumentException("Invalid weight syntax in voice blend spec: '" + spec + "'");
                    }
                    return null;
                }
                name = term.substring(0, starIdx).trim();
                String rawWeight = term.substring(starIdx + 1).trim();
                try {
                    weight = Float.parseFloat(rawWeight);
                } catch (NumberFormatException e) {
                    if (throwOnError) {
                        throw new IllegalArgumentException(
                                "Invalid weight '" + rawWeight + "' in voice blend spec: '" + spec + "'", e);
                    }
                    return null;
                }
                if (!Float.isFinite(weight) || weight <= 0.0f) {
                    if (throwOnError) {
                        throw new IllegalArgumentException(
                                "Voice blend weight must be finite and positive, got " + weight + " in '" + spec + "'");
                    }
                    return null;
                }
            } else {
                name = term;
            }
            if (!voices.containsKey(name)) {
                if (throwOnError) {
                    throw new IllegalArgumentException(
                            "Unknown Kokoro voice '" + name + "' in blend '" + spec
                                    + "'. Available voices: " + voices.keySet());
                }
                return null;
            }
            weights.merge(name, weight, Float::sum);
        }
        return weights.isEmpty() ? null : weights;
    }

    @Override
    public void close() {
        for (INDArray arr : voices.values()) {
            if (arr != null && !arr.wasClosed()) {
                arr.close();
            }
        }
        voices.clear();
    }

    private static KokoroVoicePack fromRawFloat32Bytes(String voiceName, byte[] bytes) throws IOException {
        Map<String, INDArray> map = new LinkedHashMap<>();
        map.put(voiceName, parseRawFloat32Voice(bytes));
        return new KokoroVoicePack(map);
    }

    private static KokoroVoicePack fromNpzBytes(byte[] bytes) throws IOException {
        Map<String, INDArray> map = parseNpzEntries(bytes);
        if (map.isEmpty()) {
            throw new IOException("NPZ voice archive contained no .npy entries");
        }
        return new KokoroVoicePack(map);
    }

    private static INDArray parseRawFloat32Voice(byte[] bytes) throws IOException {
        if (bytes.length == 0 || bytes.length % (STYLE_DIM * Float.BYTES) != 0) {
            throw new IOException("Raw Kokoro voice .bin length (" + bytes.length
                    + " bytes) must be a positive multiple of " + (STYLE_DIM * Float.BYTES));
        }
        int numFloats = bytes.length / Float.BYTES;
        int numRows = numFloats / STYLE_DIM;
        float[] values = new float[numFloats];
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(values);
        return Nd4j.createFromArray(values).reshape(numRows, STYLE_DIM);
    }

    private static Map<String, INDArray> parseNpzEntries(byte[] zipBytes) throws IOException {
        Map<String, INDArray> result = new LinkedHashMap<>();
        try (ZipInputStream zis = new ZipInputStream(new ByteArrayInputStream(zipBytes))) {
            ZipEntry entry;
            while ((entry = zis.getNextEntry()) != null) {
                if (entry.isDirectory()) {
                    continue;
                }
                String name = entry.getName();
                if (!name.toLowerCase(Locale.ROOT).endsWith(".npy")) {
                    continue;
                }
                byte[] npyBytes = readAll(zis);
                String voiceName = stripExtension(Path.of(name).getFileName().toString());
                result.put(voiceName, parseNpyFloat32Voice(npyBytes));
            }
        }
        return result;
    }

    private static INDArray parseNpyFloat32Voice(byte[] npy) throws IOException {
        if (npy.length < 10 || npy[0] != (byte) 0x93 || npy[1] != 'N' || npy[2] != 'U'
                || npy[3] != 'M' || npy[4] != 'P' || npy[5] != 'Y') {
            throw new IOException("Invalid NumPy .npy magic header");
        }
        int major = npy[6] & 0xFF;
        int headerLen;
        int headerStart;
        if (major == 1) {
            headerLen = ByteBuffer.wrap(npy, 8, 2).order(ByteOrder.LITTLE_ENDIAN).getShort() & 0xFFFF;
            headerStart = 10;
        } else if (major == 2 || major == 3) {
            headerLen = ByteBuffer.wrap(npy, 8, 4).order(ByteOrder.LITTLE_ENDIAN).getInt();
            headerStart = 12;
        } else {
            throw new IOException("Unsupported NumPy .npy version: " + major);
        }
        int dataStart = headerStart + headerLen;
        if (dataStart > npy.length) {
            throw new IOException("Corrupt NumPy .npy header length");
        }
        String header = new String(npy, headerStart, headerLen, StandardCharsets.US_ASCII);
        ByteOrder order = header.contains(">f") ? ByteOrder.BIG_ENDIAN : ByteOrder.LITTLE_ENDIAN;
        boolean isFloat64 = header.contains("f8");
        boolean isFloat32 = header.contains("f4") || !isFloat64;
        int dataBytes = npy.length - dataStart;
        if (isFloat32) {
            if (dataBytes <= 0 || dataBytes % (STYLE_DIM * Float.BYTES) != 0) {
                throw new IOException("Unexpected float32 .npy payload size: " + dataBytes);
            }
            int numFloats = dataBytes / Float.BYTES;
            float[] values = new float[numFloats];
            ByteBuffer.wrap(npy, dataStart, dataBytes).order(order).asFloatBuffer().get(values);
            return Nd4j.createFromArray(values).reshape(numFloats / STYLE_DIM, STYLE_DIM);
        } else {
            if (dataBytes <= 0 || dataBytes % (STYLE_DIM * Double.BYTES) != 0) {
                throw new IOException("Unexpected float64 .npy payload size: " + dataBytes);
            }
            int numDoubles = dataBytes / Double.BYTES;
            float[] values = new float[numDoubles];
            ByteBuffer buf = ByteBuffer.wrap(npy, dataStart, dataBytes).order(order);
            for (int i = 0; i < numDoubles; i++) {
                values[i] = (float) buf.getDouble();
            }
            return Nd4j.createFromArray(values).reshape(numDoubles / STYLE_DIM, STYLE_DIM);
        }
    }

    private static INDArray normalizeTableShape(INDArray arr) {
        Objects.requireNonNull(arr, "voice embedding array");
        INDArray floatArr = arr.dataType() == DataType.FLOAT ? arr.dup() : arr.castTo(DataType.FLOAT);
        if (floatArr.rank() == 1 && floatArr.length() == STYLE_DIM) {
            return floatArr.reshape(1, STYLE_DIM);
        }
        if (floatArr.rank() == 2 && floatArr.size(1) == STYLE_DIM) {
            return floatArr;
        }
        if (floatArr.rank() == 3 && floatArr.size(1) == 1 && floatArr.size(2) == STYLE_DIM) {
            return floatArr.reshape(floatArr.size(0), STYLE_DIM);
        }
        throw new IllegalArgumentException(
                "Voice embedding must have shape [256], [N, 256], or [N, 1, 256], got: "
                        + floatArr.shapeInfoToString());
    }

    private static boolean isZipArchive(byte[] bytes) {
        return bytes.length >= 4 && bytes[0] == 0x50 && bytes[1] == 0x4B
                && (bytes[2] == 0x03 || bytes[2] == 0x05 || bytes[2] == 0x07)
                && (bytes[3] == 0x04 || bytes[3] == 0x06 || bytes[3] == 0x08);
    }

    private static byte[] readAll(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        int read;
        while ((read = in.read(buf)) != -1) {
            out.write(buf, 0, read);
        }
        return out.toByteArray();
    }

    private static String stripExtension(String name) {
        int dot = name.lastIndexOf('.');
        return dot > 0 ? name.substring(0, dot) : name;
    }
}
