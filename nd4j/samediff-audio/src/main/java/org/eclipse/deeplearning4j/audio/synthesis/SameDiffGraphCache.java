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

package org.eclipse.deeplearning4j.audio.synthesis;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.File;
import java.io.IOException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.FileTime;
import java.util.Collections;
import java.util.Locale;
import java.util.Objects;

/**
 * Loads a {@link SameDiff} model from either a pre-serialized {@code .sd} file or an
 * {@code .onnx} model, optionally caching imported ONNX graphs as FlatBuffers {@code .sd}
 * files for fast cold-start reload on subsequent launches.
 */
@Slf4j
public final class SameDiffGraphCache {

    private SameDiffGraphCache() {
    }

    /**
     * Load a SameDiff graph from {@code modelPath}. When {@code modelPath} is an {@code .onnx}
     * file and {@code cacheFile} is non-null:
     * <ol>
     *   <li>If {@code cacheFile} exists, is non-empty, and is at least as new as {@code modelPath},
     *       loads directly via {@link SameDiff#load(File, boolean)}.</li>
     *   <li>Otherwise imports via {@link OnnxFrameworkImporter} and atomically saves the imported
     *       graph to {@code cacheFile} (best-effort; save failures are logged and do not fail load).</li>
     * </ol>
     */
    public static SameDiff loadOrImport(Path modelPath, Path cacheFile) throws IOException {
        Objects.requireNonNull(modelPath, "modelPath");
        if (!Files.isRegularFile(modelPath)) {
            throw new IOException("Model file not found: " + modelPath);
        }
        String lower = modelPath.getFileName().toString().toLowerCase(Locale.ROOT);
        if (!lower.endsWith(".onnx")) {
            return SameDiff.load(modelPath.toFile(), true);
        }

        if (cacheFile != null && isCacheFresh(modelPath, cacheFile)) {
            try {
                log.info("Loading cached SameDiff graph from {} (source: {})", cacheFile, modelPath);
                return SameDiff.load(cacheFile.toFile(), true);
            } catch (RuntimeException e) {
                log.warn("Failed to load cached SameDiff graph {}; re-importing from {}",
                        cacheFile, modelPath, e);
            }
        }

        log.info("Importing ONNX model from {}", modelPath);
        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        SameDiff sd = importer.runImport(modelPath.toAbsolutePath().toString(), Collections.emptyMap(), false, false);

        if (cacheFile != null) {
            saveCacheAtomically(sd, cacheFile);
        }
        return sd;
    }

    private static boolean isCacheFresh(Path sourceModel, Path cacheFile) {
        try {
            if (!Files.isRegularFile(cacheFile) || Files.size(cacheFile) == 0L) {
                return false;
            }
            FileTime srcMtime = Files.getLastModifiedTime(sourceModel);
            FileTime cacheMtime = Files.getLastModifiedTime(cacheFile);
            return cacheMtime.compareTo(srcMtime) >= 0;
        } catch (IOException e) {
            return false;
        }
    }

    private static void saveCacheAtomically(SameDiff sd, Path cacheFile) {
        Path tmp = null;
        try {
            Path normalized = cacheFile.toAbsolutePath().normalize();
            Path parent = normalized.getParent();
            if (parent != null) {
                Files.createDirectories(parent);
            }
            tmp = Files.createTempFile(parent != null ? parent : Path.of("."), ".sd-cache-", ".tmp");
            sd.save(tmp.toFile(), true);
            try {
                Files.move(tmp, normalized, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException unsupported) {
                Files.move(tmp, normalized, StandardCopyOption.REPLACE_EXISTING);
            }
            tmp = null;
            log.info("Cached imported SameDiff graph to {}", normalized);
        } catch (IOException | RuntimeException e) {
            log.warn("Failed to save SameDiff graph cache to {}", cacheFile, e);
        } finally {
            if (tmp != null) {
                try {
                    Files.deleteIfExists(tmp);
                } catch (IOException ignored) {
                    // best effort cleanup
                }
            }
        }
    }
}
