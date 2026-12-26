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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.nd4j.autodiff.samediff.optimize.OptimizerSet;
import org.nd4j.autodiff.samediff.serde.SameDiffSerializer;
import org.nd4j.common.config.ND4JInferenceWeightDataType;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.FileTime;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Objects;

/**
 * Loads a {@link SameDiff} model from either a pre-serialized {@code .sd}/{@code .sdz} file or an
 * {@code .onnx} model, optionally running {@link GraphOptimizer} and caching the resulting graph
 * with a schema-versioned sidecar ({@code .meta}) for fast cold-start reload on subsequent launches.
 */
@Slf4j
public final class SameDiffGraphCache {

    private SameDiffGraphCache() {
    }

    /**
     * Load a SameDiff graph from {@code modelPath} without running {@link GraphOptimizer}.
     */
    public static SameDiff loadOrImport(Path modelPath, Path cacheFile) throws IOException {
        return loadOrImport(modelPath, cacheFile, false, Collections.emptyList());
    }

    /**
     * Load a SameDiff graph from {@code modelPath}, optionally running {@link GraphOptimizer} and
     * caching the resulting graph at {@code cacheFile} with a schema-versioned {@code .meta}
     * sidecar so stale caches are regenerated when {@link GraphOptimizer#SCHEMA_VERSION} or
     * {@link OnnxFrameworkImporter#IMPORT_SEMANTICS_VERSION} changes.
     */
    public static SameDiff loadOrImport(Path modelPath,
                                        Path cacheFile,
                                        boolean optimizeGraph,
                                        List<String> requiredOutputs) throws IOException {
        Objects.requireNonNull(modelPath, "modelPath");
        if (!Files.isRegularFile(modelPath)) {
            throw new IOException("Model file not found: " + modelPath);
        }
        boolean optimizerEnabled = optimizeGraph && !isOptimizerGloballyDisabled();
        String expectedMeta = optimizerEnabled ? buildOptimizationMeta(modelPath) : null;

        String lower = modelPath.getFileName().toString().toLowerCase(Locale.ROOT);
        if (!lower.endsWith(".onnx")) {
            if (optimizerEnabled && isSelfOptimizedGraphFresh(modelPath)) {
                log.info("Loading already-optimized SameDiff graph from {} (meta sidecar fresh)", modelPath);
                return SameDiff.load(modelPath.toFile(), true);
            }
            if (optimizerEnabled && cacheFile != null && isOptimizedCacheFresh(modelPath, cacheFile, expectedMeta)) {
                try {
                    log.info("Loading cached optimized SameDiff graph from {} (source: {})", cacheFile, modelPath);
                    return SameDiff.load(cacheFile.toFile(), true);
                } catch (RuntimeException e) {
                    log.warn("Failed to load cached optimized SameDiff graph {}; reloading from {}",
                            cacheFile, modelPath, e);
                }
            }
            SameDiff loaded = SameDiff.load(modelPath.toFile(), true);
            if (!optimizerEnabled) {
                return loaded;
            }
            SameDiff optimized = optimizeAndCloseOriginal(loaded, requiredOutputs);
            if (cacheFile != null) {
                saveCacheAtomically(optimized, cacheFile, expectedMeta);
            }
            return optimized;
        }

        if (cacheFile != null && (optimizerEnabled
                ? isOptimizedCacheFresh(modelPath, cacheFile, expectedMeta)
                : isCacheFresh(modelPath, cacheFile))) {
            try {
                log.info("Loading cached{} SameDiff graph from {} (source: {})",
                        optimizerEnabled ? " optimized" : "", cacheFile, modelPath);
                return SameDiff.load(cacheFile.toFile(), true);
            } catch (RuntimeException e) {
                log.warn("Failed to load cached SameDiff graph {}; re-importing from {}",
                        cacheFile, modelPath, e);
            }
        }

        log.info("Importing ONNX model from {}", modelPath);
        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        SameDiff sd = importer.runImport(modelPath.toAbsolutePath().toString(), Collections.emptyMap(), false, false);
        if (optimizerEnabled) {
            sd = optimizeAndCloseOriginal(sd, requiredOutputs);
        }

        if (cacheFile != null) {
            saveCacheAtomically(sd, cacheFile, expectedMeta);
        }
        return sd;
    }

    private static boolean isOptimizerGloballyDisabled() {
        String raw = System.getProperty(ND4JSystemProperties.OPTIMIZER_ENABLED);
        if (raw == null) {
            return false;
        }
        String trimmed = raw.trim().toLowerCase(Locale.ROOT);
        return "false".equals(trimmed) || "0".equals(trimmed) || "off".equals(trimmed);
    }

    private static boolean isExplicitWeightQuantizationRequested() {
        String weightDtype = System.getProperty(ND4JSystemProperties.OPTIMIZER_WEIGHT_DTYPE);
        if (weightDtype != null && !weightDtype.trim().isEmpty()) {
            return ND4JInferenceWeightDataType.fromString(weightDtype) != ND4JInferenceWeightDataType.FLOAT32;
        }
        if ("true".equalsIgnoreCase(System.getProperty(ND4JSystemProperties.OPTIMIZER_BF16))) {
            return true;
        }
        String legacyFp16 = System.getProperty(ND4JSystemProperties.OPTIMIZER_FP16);
        return legacyFp16 != null && "true".equalsIgnoreCase(legacyFp16.trim());
    }

    private static String effectiveWeightPolicyTag() {
        if (!isExplicitWeightQuantizationRequested()) {
            return "fp32-preserved";
        }
        return ND4JInferenceWeightDataType.resolve().canonicalName();
    }

    private static SameDiff optimizeAndCloseOriginal(SameDiff original, List<String> requiredOutputs) {
        List<String> outputs = (requiredOutputs != null && !requiredOutputs.isEmpty())
                ? requiredOutputs
                : (original.outputs() != null ? original.outputs() : Collections.emptyList());
        int opsBefore = original.getOps().size();
        // Inference-only audio synthesis graphs (Piper VITS/HiFi-GAN, Kokoro ISTFTNet) never train
        // their ONNX initializers. Freezing VARIABLE weights to CONSTANT before GraphOptimizer lets
        // ConstantFunctionOptimizations pre-fold static WeightNorm subgraphs (Pow->ReduceSum->Sqrt->Div->Mul)
        // and ONNX LSTM gate split/concat/permute weight prep at import time, marking all resulting
        // conv1d/matmul weights constant (wConst=1) for weight-cache hits and skipping per-step mutation checks.
        List<SDVariable> varsToFreeze = new ArrayList<>();
        for (SDVariable v : original.variables()) {
            if (v.getVariableType() == VariableType.VARIABLE && v.getArr() != null) {
                varsToFreeze.add(v);
            }
        }
        if (!varsToFreeze.isEmpty()) {
            original.convertToConstants(varsToFreeze, false);
        }
        // Audio/TTS synthesis models (Piper VITS/HiFi-GAN, Kokoro ISTFTNet) must preserve FP32
        // weights by default: silent FP16 downcasting degrades vocoder precision and forces CPU
        // conv1d/deconv2d off oneDNN and fused epilogue fast paths onto slow mixed-dtype fallbacks.
        // Only run QuantizationOptimizations when the caller explicitly opts in via weightDtype/fp16/bf16.
        List<OptimizerSet> passes = isExplicitWeightQuantizationRequested()
                ? GraphOptimizer.defaultOptimizations()
                : GraphOptimizer.defaultCorrectnessOptimizations();
        SameDiff optimized = GraphOptimizer.optimizeInPlace(original, outputs, passes);
        int opsAfter = optimized.getOps().size();
        log.info("GraphOptimizer ({}, weightPolicy={}, frozenVars={}, inPlace=true) finished: {} -> {} ops",
                GraphOptimizer.SCHEMA_VERSION, effectiveWeightPolicyTag(), varsToFreeze.size(), opsBefore, opsAfter);
        if (optimized != original) {
            original.close();
        }
        return optimized;
    }

    private static String buildOptimizationMeta(Path sourceModel) throws IOException {
        long size = Files.size(sourceModel);
        long mtime = Files.getLastModifiedTime(sourceModel).toMillis();
        return "schema=" + GraphOptimizer.SCHEMA_VERSION
                + "\nweightPolicy=" + effectiveWeightPolicyTag()
                + "\nfreezeVariables=true"
                + "\nimportSemantics=" + OnnxFrameworkImporter.IMPORT_SEMANTICS_VERSION
                + "\nloadSemantics=" + SameDiffSerializer.loadSemanticsVersion()
                + "\nsourceSize=" + size
                + "\nsourceMtimeMs=" + mtime + "\n";
    }

    private static Path metaFileFor(Path cacheFile) {
        return Path.of(cacheFile.toAbsolutePath().normalize() + ".meta");
    }

    /**
     * Checks whether a non-ONNX model file (e.g. a pre-optimized {@code .opt.sdz}) already has an
     * accompanying {@code .meta} sidecar produced by the current {@link GraphOptimizer#SCHEMA_VERSION},
     * weight policy, variable-freezing setting, and {@link SameDiffSerializer#loadSemanticsVersion()}.
     * When true, reloading it does not need a second FlatBuffer clone and constant-folding pass.
     */
    private static boolean isSelfOptimizedGraphFresh(Path modelPath) {
        Path metaPath = metaFileFor(modelPath);
        if (!Files.isRegularFile(metaPath)) {
            return false;
        }
        try {
            String actual = Files.readString(metaPath, StandardCharsets.UTF_8);
            String expectedSchema = "schema=" + GraphOptimizer.SCHEMA_VERSION;
            String expectedWeightPolicy = "weightPolicy=" + effectiveWeightPolicyTag();
            String expectedFreeze = "freezeVariables=true";
            String expectedLoadSemantics = "loadSemantics=" + SameDiffSerializer.loadSemanticsVersion();
            boolean hasSchema = false;
            boolean hasWeightPolicy = false;
            boolean hasFreeze = false;
            boolean hasLoadSemantics = false;
            for (String rawLine : actual.split("\\R")) {
                String line = rawLine.trim();
                if (expectedSchema.equals(line)) {
                    hasSchema = true;
                } else if (expectedWeightPolicy.equals(line)) {
                    hasWeightPolicy = true;
                } else if (expectedFreeze.equals(line)) {
                    hasFreeze = true;
                } else if (expectedLoadSemantics.equals(line)) {
                    hasLoadSemantics = true;
                }
            }
            return hasSchema && hasWeightPolicy && hasFreeze && hasLoadSemantics;
        } catch (IOException e) {
            return false;
        }
    }

    private static boolean isOptimizedCacheFresh(Path sourceModel, Path cacheFile, String expectedMeta) {
        if (!isCacheFresh(sourceModel, cacheFile)) {
            return false;
        }
        try {
            Path metaPath = metaFileFor(cacheFile);
            if (!Files.isRegularFile(metaPath)) {
                return false;
            }
            String actual = Files.readString(metaPath, StandardCharsets.UTF_8);
            return expectedMeta.equals(actual);
        } catch (IOException e) {
            return false;
        }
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

    private static void saveCacheAtomically(SameDiff sd, Path cacheFile, String metaContent) {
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
            if (metaContent != null) {
                Files.writeString(metaFileFor(normalized), metaContent, StandardCharsets.UTF_8);
            }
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
