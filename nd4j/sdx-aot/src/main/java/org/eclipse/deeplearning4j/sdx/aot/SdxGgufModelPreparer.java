/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.sdx.aot;

import org.eclipse.deeplearning4j.llm.generation.SdxTextGenerationConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.SameDiffMemoryUtils;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfig;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.dsp.model.SdxCompiledModel;
import org.nd4j.dsp.model.SdxModelCache;
import org.nd4j.dsp.model.SdxModelCompiler;
import org.nd4j.dsp.model.SdxPlatformProviderDescriptor;
import org.nd4j.dsp.model.SdxQuantizationContract;
import org.nd4j.dsp.model.SdxSourceIdentity;
import org.nd4j.dsp.model.SdxTargetProfile;
import org.nd4j.dsp.model.SdxTensorG3NnapiCompiler;
import org.nd4j.dsp.model.SdxTensorG3Q4Calibration;
import org.nd4j.dsp.model.SdxTextModelAssets;
import org.nd4j.ggml.GGMLImportException;
import org.nd4j.ggml.GGMLExportException;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.ggml.GGMLModelExport;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.export.ExportOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import org.nd4j.shade.jackson.databind.node.ObjectNode;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Backend-neutral raw-model preparation used by every {@code libsdx_llm} consumer.
 * Import, source attestation, immutable cache admission and text-asset validation are
 * shared; only the {@link SdxTargetProfile} compiler/provider policy is backend specific.
 */
final class SdxGgufModelPreparer {
    static final String PREPARED_SCHEMA = "sdx-prepared-text-model-v6";
    // Bump this whenever GGUF tensor materialization or graph-import semantics change.
    // The profile digest is part of the prepared-cache path, so old canonical SDZ files
    // cannot silently survive an importer fix and produce stale logits.
    static final String GRAPH_IMPORT_ABI = "ggml-fixed-plan-rolling-context-q4-linears-v9";
    static final String RESOLVED_SCHEMA = "sdx-resolved-text-model-v1";
    private static final String TENSOR_G3_Q4_PROFILE_ABI =
            "sdx-tensor-g3-q4-profile-v1";

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private SdxGgufModelPreparer() {
    }

    static synchronized String prepare(String sourceGguf, String tokenizerPath,
                                       String targetProfile, String cacheDirectory,
                                       String optionsJson) throws IOException {
        Path source = requireRegularFile(sourceGguf, "source GGUF");
        SdxTargetProfile target = SdxTargetProfile.fromId(requireText(targetProfile, "target profile"));
        SdxModelCache cache = new SdxModelCache(Path.of(requireText(cacheDirectory, "cache directory")));
        Files.createDirectories(cache.root());
        Path temporaryRoot = configureTemporaryDirectory(cache);

        JsonNode options = parseObject(optionsJson);
        PreparationProfile profile = PreparationProfile.from(options);
        if (options.path("quantizationConfigPath").isTextual()
                && !options.path("quantizationConfigPath").asText().isBlank()) {
            throw new IOException(
                    "Raw model preparation generates Tensor G3 calibration internally; "
                            + "quantizationConfigPath is only valid for canonical SDX compiler APIs");
        }
        String diagnosticMode = configureDiagnostics(options);
        RawSourceIdentity sourceIdentity = RawSourceIdentity.identify(source);
        verifyAttestation(sourceIdentity, options);
        TokenizerAssetSources tokenizerSources = resolveTokenizerAssetSources(source, tokenizerPath);
        String tokenizerAssetIdentity = tokenizerAssetIdentity(
                tokenizerSources.tokenizer, tokenizerSources.tokenizerConfig,
                tokenizerSources.generationConfig);

        Path preparedRoot = cache.root().resolve("prepared").resolve(sourceIdentity.sha256())
                .resolve(profile.sha256()).resolve(tokenizerAssetIdentity);
        Path canonicalPointer = preparedRoot.resolve("canonical.path");
        Path optimizedSource = profile.existingOptimizedSource(source, preparedRoot);
        Path canonical = readCanonicalPointer(cache, canonicalPointer);
        SdxSourceIdentity canonicalIdentity =
                canonical == null ? null : SdxSourceIdentity.identify(canonical);
        if (canonical != null) {
            try {
                SdxCompiledModel cached = cache.resolveVerified(canonical, target);
                SdxTextModelAssets cachedAssets = cached.requireTextModelAssets();
                if (cachedTextAssetsMatch(cachedAssets, tokenizerSources)
                        && isNativeTextGenerationContract(cachedAssets.textGenerationConfig())
                        && cachedTargetMatchesCanonicalProfile(
                                cached,
                                canonical,
                                canonicalIdentity,
                                preparedRoot,
                                target,
                                tokenizerAssetIdentity)) {
                    validateCanonicalTokenizer(cachedAssets.tokenizer().getParent());
                    int cachedContextLength = contextLength(source);
                    requireUnchangedRawSource(source, sourceIdentity);
                    return preparedJson(sourceIdentity, canonicalIdentity, canonical, cached, true,
                            cachedContextLength, target, profile, diagnosticMode, optimizedSource);
                }
            } catch (SdxModelCache.MissingCompiledModelException missingTarget) {
                // The canonical import is reusable; compile only the missing target below.
            }
        }

        Files.createDirectories(preparedRoot);
        // The canonical graph must be imported from the optimized derivative. Importing a
        // dense BF16 source under RUNTIME_QUANTIZED_MATMUL emits ordinary matmul operations,
        // leaving Tensor G3 with no Q4_K ggml_qmatmul units that NNAPI can lower. The
        // derivative is produced by the bounded streaming requantizer, which preserves the
        // source token-embedding dtype while packing linear weights for runtime execution.
        optimizedSource = profile.materializeOptimizedSource(source, preparedRoot, temporaryRoot);
        TokenizerAssets tokenizerAssets = materializeTokenizerAssets(
                source, tokenizerSources, preparedRoot.resolve("text-assets"));
        boolean publishCanonicalPointer = false;
        if (canonical == null) {
            Path generated = Files.createTempFile(temporaryRoot, "gguf-import-", ".sdz");
            boolean admitted = false;
            try {
                convertToSdz(optimizedSource, generated, tokenizerAssets, profile);
                canonical = cache.admitGeneratedSource(generated);
                admitted = true;
            } finally {
                if (!admitted) Files.deleteIfExists(generated);
            }
            canonicalIdentity = SdxSourceIdentity.identify(canonical);
            publishCanonicalPointer = true;
        } else {
            writeTextGenerationConfig(canonical, tokenizerAssets);
        }
        if (!isNativeTextGenerationContract(tokenizerAssets.textGenerationConfig)) {
            throw new IOException("Derived text-generation metadata does not satisfy the native SDX contract: "
                    + tokenizerAssets.textGenerationConfig);
        }
        // convertToSdz has now closed the import graph. Reclaim its unreachable native
        // wrappers and allocator arenas BEFORE calibration loads the graph again.
        SameDiffMemoryUtils.reclaimClosedGraphResources();

        requireUnchangedRawSource(source, sourceIdentity);
        if (publishCanonicalPointer) {
            writeCanonicalPointer(canonicalPointer, canonical);
        }
        Path quantizationConfig = target == SdxTargetProfile.ANDROID_ARM64_NNAPI_ACCELERATOR
                ? prepareTensorG3Q4Calibration(
                        canonical,
                        canonicalIdentity,
                        preparedRoot,
                        tokenizerAssets,
                        tokenizerAssetIdentity,
                        profile)
                : null;
        if (target == SdxTargetProfile.ANDROID_ARM64_NNAPI_ACCELERATOR) {
            // Calibration has closed its full graph and DSP plans. Reclaim all collected
            // wrapper layers before the compiler loads the same graph again.
            SameDiffMemoryUtils.reclaimClosedGraphResources();
        }
        SdxPlatformProviderDescriptor provider = target.platformProvider();
        String targetSoc = provider.defaultTargetSoc();
        SdxModelCompiler compiler = new SdxModelCompiler(cache);
        SdxModelCompiler.CompileOptions.Builder compileOptionsBuilder =
                SdxModelCompiler.CompileOptions.builder()
                .tokenizer(tokenizerAssets.tokenizer)
                .tokenizerConfig(tokenizerAssets.tokenizerConfig)
                .textGenerationConfig(tokenizerAssets.textGenerationConfig)
                .targetSoc(targetSoc);
        if (quantizationConfig != null) {
            compileOptionsBuilder.quantizationConfig(quantizationConfig);
        }
        SdxModelCompiler.CompileOptions compileOptions = compileOptionsBuilder.build();
        SdxCompiledModel compiled = compiler.compile(
                canonical,
                target,
                SdxModelCompiler.requireBuiltInTargetCompiler(
                        target, targetSoc, quantizationConfig != null),
                compileOptions);
        // compiler.compile() closes its canonical graph before returning. Complete the
        // final phantom and allocator reclamation before returning from the importer.
        SameDiffMemoryUtils.reclaimClosedGraphResources();
        return preparedJson(sourceIdentity, canonicalIdentity, canonical, compiled, false,
                tokenizerAssets.contextLength, target, profile, diagnosticMode, optimizedSource);
    }

    private static boolean cachedTargetMatchesCanonicalProfile(
            SdxCompiledModel cached,
            Path canonical,
            SdxSourceIdentity canonicalIdentity,
            Path preparedRoot,
            SdxTargetProfile target,
            String tokenizerAssetIdentity) throws IOException {
        if (target != SdxTargetProfile.ANDROID_ARM64_NNAPI_ACCELERATOR) {
            return true;
        }
        Boolean requiresCalibration = requiresCalibrationFromMarker(
                canonicalIdentity, preparedRoot);
        if (Boolean.FALSE.equals(requiresCalibration)) {
            return true;
        }
        if (requiresCalibration == null) {
            // No marker yet: cannot prove this cached target satisfies the current
            // calibration requirement. Fall through to the calibration path, which
            // derives the requirement inside its single canonical graph load.
            return false;
        }
        if (!SdxTensorG3NnapiCompiler.COMPILER_ID.equals(cached.compilerId())
                || !SdxTensorG3NnapiCompiler.COMPILER_VERSION.equals(
                        cached.compilerVersion())
                || cached.quantizationConfigPath().isEmpty()) {
            return false;
        }
        String expectedDataset = SdxTensorG3Q4Calibration.datasetSha256(
                tokenizerAssetIdentity,
                SdxTensorG3Q4Calibration.calibrationPrompts());
        SdxQuantizationContract contract = SdxQuantizationContract.load(
                cached.quantizationConfigPath().orElseThrow());
        contract.validateForCompilation(
                cached.sourceIdentity(), target, SdxTensorG3NnapiCompiler.TARGET_SOC);
        return contract.isTensorG3Q4PerOperator()
                && expectedDataset.equals(contract.calibrationDatasetSha256());
    }

    private static Path prepareTensorG3Q4Calibration(
            Path canonical,
            SdxSourceIdentity canonicalIdentity,
            Path preparedRoot,
            TokenizerAssets tokenizerAssets,
            String tokenizerAssetIdentity,
            PreparationProfile profile) throws IOException {
        Boolean markerRequirement = requiresCalibrationFromMarker(
                canonicalIdentity, preparedRoot);
        long calibrationStarted = System.currentTimeMillis();
        if (Boolean.FALSE.equals(markerRequirement)) {
            recordCalibrationProgress(preparedRoot, calibrationStarted, "NOT_REQUIRED", 0, 0);
            return null;
        }
        recordCalibrationProgress(preparedRoot, calibrationStarted, "LOADING_GRAPH", 0, 0);
        try (SameDiff graph = profile.useMemoryMapping
                ? SDZSerializer.loadFileBackedCpu(canonical.toFile())
                : SDZSerializer.load(canonical.toFile(), false)) {
            recordCalibrationProgress(preparedRoot, calibrationStarted, "GRAPH_LOADED", 0, 0);
            if (markerRequirement == null) {
                // First pass for this canonical: derive and persist the calibration
                // requirement inside this single graph load instead of a separate
                // full-SDZ scan materialization.
                boolean required = SdxTensorG3Q4Calibration.requiresCalibration(graph);
                writeAtomicText(preparedRoot.resolve("canonical-q4-profile.txt"),
                        TENSOR_G3_Q4_PROFILE_ABI + "\n" + canonicalIdentity.sha256()
                                + "\n" + required + "\n");
                if (!required) {
                    recordCalibrationProgress(preparedRoot, calibrationStarted, "NOT_REQUIRED", 0, 0);
                    return null;
                }
            }
            try (HuggingFaceTokenizer tokenizer = HuggingFaceTokenizer.fromDirectory(
                    tokenizerAssets.tokenizer.getParent().toFile())) {
                List<String> calibrationPrompts = new ArrayList<>(
                        SdxTensorG3Q4Calibration.calibrationPrompts());
                int maxPrefillLength = 0;
                for (String prompt : calibrationPrompts) {
                    int tokenCount = tokenizer.encodePrompt(prompt).getIds().length;
                    if (tokenCount <= 0 || tokenCount >= tokenizerAssets.contextLength) {
                        throw new IOException("Tensor G3 calibration prompt has invalid token count "
                                + tokenCount + " for context length "
                                + tokenizerAssets.contextLength);
                    }
                    maxPrefillLength = Math.max(maxPrefillLength, tokenCount);
                }

                String datasetSha256 = SdxTensorG3Q4Calibration.datasetSha256(
                        tokenizerAssetIdentity, calibrationPrompts);
                Path calibrationPath = preparedRoot.resolve("calibration").resolve(
                        SdxTensorG3Q4Calibration.CALIBRATION_ABI.replace('.', '-')
                                + "-" + datasetSha256 + ".json");
                if (Files.isRegularFile(calibrationPath)) {
                    SdxQuantizationContract cached =
                            SdxQuantizationContract.load(calibrationPath);
                    cached.validateForCompilation(
                            canonicalIdentity,
                            SdxTargetProfile.ANDROID_ARM64_NNAPI_ACCELERATOR,
                            SdxTensorG3NnapiCompiler.TARGET_SOC);
                    if (!cached.isTensorG3Q4PerOperator()
                            || !datasetSha256.equals(cached.calibrationDatasetSha256())) {
                        throw new IOException(
                                "Cached Tensor G3 calibration does not match the active dataset ABI");
                    }
                    recordCalibrationProgress(preparedRoot, calibrationStarted,
                            "CACHE_HIT", 0, maxPrefillLength);
                    return calibrationPath;
                }

                GenerationPipelineConfig.GenerationPipelineConfigBuilder pipelineBuilder =
                        GenerationPipelineConfig.builder()
                                .decoder(graph)
                                .tokenizer(tokenizer)
                                .samplingConfig(SamplingConfig.greedy())
                                .maxNewTokens(1)
                                .maxPrefillLength(maxPrefillLength)
                                .maxKvCacheLength(maxPrefillLength + 1)
                                .graphOptimizerEnabled(false)
                                .dspEnabled(true)
                                .benchmarkConfig(calibrationExecutionConfig());
                if (profile.kvQuantFormat > 0) {
                    pipelineBuilder.kvCacheStrategy(KvCacheStrategy.QUANTIZED)
                            .kvQuantFormat(profile.kvQuantFormat);
                }
                SdxTensorG3Q4Calibration.Result calibration;
                final int calibratedPrefillLength = maxPrefillLength;
                final int[] completedSamples = {0};
                recordCalibrationProgress(preparedRoot, calibrationStarted,
                        "CREATING_PIPELINE", 0, calibratedPrefillLength);
                // Collect only unreachable native wrappers after each sample. Persist a
                // bounded checkpoint outside the importer so Android LMK cannot erase
                // which sample was active. No prompt text or tensor data is recorded.
                try (GenerationPipeline pipeline =
                                 GenerationPipeline.create(pipelineBuilder.build())) {
                    calibration = SdxTensorG3Q4Calibration.calibrate(
                            graph,
                            tokenizerAssetIdentity,
                            calibrationPrompts,
                            prompt -> {
                                recordCalibrationProgress(preparedRoot, calibrationStarted,
                                        "SAMPLE_STARTED", completedSamples[0], calibratedPrefillLength);
                                pipeline.generate(prompt, 1, SamplingConfig.greedy());
                                SameDiffMemoryUtils.reclaimCollectedNativeResources();
                                // generate() has now released caller-owned prefill arrays and
                                // collected wrappers have run their native frees. Trim AFTER
                                // these frees, not only during the earlier plan teardown.
                                SameDiffMemoryUtils.trimAllDevicePools();
                                recordCalibrationProgress(preparedRoot, calibrationStarted,
                                        "SAMPLE_COMPLETED", ++completedSamples[0], calibratedPrefillLength);
                            });
                }
                SdxSourceIdentity afterCalibration = SdxSourceIdentity.identify(canonical);
                if (!canonicalIdentity.sha256().equals(afterCalibration.sha256())
                        || canonicalIdentity.logicalBytes()
                        != afterCalibration.logicalBytes()) {
                    throw new IOException(
                            "Canonical SDZ identity changed during Tensor G3 calibration");
                }
                SdxQuantizationContract.writeTensorG3Q4Profile(
                        calibrationPath, canonicalIdentity, calibration);
                recordCalibrationProgress(preparedRoot, calibrationStarted,
                        "COMPLETE", completedSamples[0], calibratedPrefillLength);
                return calibrationPath;
            }
        } catch (RuntimeException failure) {
            throw new IOException("Tensor G3 Q4 calibration failed for canonical SDZ "
                    + canonical, failure);
        }
    }

    /**
     * Marker-only calibration requirement lookup. Returns TRUE or FALSE from the
     * persisted marker, or null when no valid marker exists. It never loads the
     * canonical SDZ; the requirement scan runs inside the calibration graph load.
     */
    private static Boolean requiresCalibrationFromMarker(
            SdxSourceIdentity canonicalIdentity,
            Path preparedRoot) throws IOException {
        Path marker = preparedRoot.resolve("canonical-q4-profile.txt");
        if (!Files.isRegularFile(marker)) {
            return null;
        }
        List<String> lines = Files.readAllLines(marker, StandardCharsets.UTF_8);
        if (lines.size() != 3
                || !TENSOR_G3_Q4_PROFILE_ABI.equals(lines.get(0))
                || !canonicalIdentity.sha256().equals(lines.get(1))
                || !("true".equals(lines.get(2)) || "false".equals(lines.get(2)))) {
            throw new IOException("Tensor G3 canonical Q4 profile marker is invalid: "
                    + marker);
        }
        return Boolean.parseBoolean(lines.get(2));
    }

    static BenchmarkConfig calibrationExecutionConfig() {
        // Calibration observes individual operations; it must not compile graph
        // islands or transition to replay merely because a CPU backend is present.
        return BenchmarkConfig.cpuSlotBySlot().dspFreezeMergeSegments(false);
    }

    static void recordCalibrationProgress(Path preparedRoot, long started,
            String phase, int completedSamples, int maxPrefillLength) throws IOException {
        ObjectNode progress = MAPPER.createObjectNode();
        progress.put("formatVersion", 1);
        progress.put("startedMillis", started);
        progress.put("updatedMillis", System.currentTimeMillis());
        progress.put("phase", phase);
        progress.put("completedSamples", completedSamples);
        progress.put("maxPrefillLength", maxPrefillLength);
        Runtime runtime = Runtime.getRuntime();
        progress.put("javaHeapUsedBytes", runtime.totalMemory() - runtime.freeMemory());
        progress.put("javaRuntimeTotalMemoryBytes", runtime.totalMemory());
        progress.put("javaHeapMaxBytes", runtime.maxMemory());
        // Graal serial GC reports totalMemory() == maxMemory(), not committed
        // memory. These counters must not be interpreted as native RSS or PSS.
        writeAtomicText(preparedRoot.resolve("calibration-progress.json"),
                MAPPER.writeValueAsString(progress));
    }

    private static void writeAtomicText(Path output, String value) throws IOException {
        Files.createDirectories(output.getParent());
        Path temporary = Files.createTempFile(output.getParent(),
                "." + output.getFileName() + ".", ".pending");
        try {
            Files.writeString(temporary, value, StandardCharsets.UTF_8);
            try {
                Files.move(temporary, output, StandardCopyOption.ATOMIC_MOVE,
                        StandardCopyOption.REPLACE_EXISTING);
            } catch (AtomicMoveNotSupportedException unsupported) {
                Files.move(temporary, output, StandardCopyOption.REPLACE_EXISTING);
            }
        } finally {
            Files.deleteIfExists(temporary);
        }
    }

    static String resolve(String sourceSdz, String targetProfile, String cacheDirectory)
            throws IOException {
        Path source = requireRegularFile(sourceSdz, "source SDZ");
        SdxTargetProfile target = SdxTargetProfile.fromId(requireText(targetProfile, "target profile"));
        SdxModelCache cache = new SdxModelCache(Path.of(requireText(cacheDirectory, "cache directory")));
        configureTemporaryDirectory(cache);
        SdxCompiledModel compiled = cache.resolveVerified(source, target);
        SdxTextModelAssets assets = compiled.requireTextModelAssets();
        ObjectNode result = MAPPER.createObjectNode();
        result.put("schema", RESOLVED_SCHEMA);
        result.put("targetProfile", target.id());
        result.put("modelPath", compiled.runtimeModelPath().toString());
        result.put("tokenizerPath", assets.tokenizer().toString());
        result.put("tokenizerConfigPath", assets.tokenizerConfig().toString());
        result.put("textGenerationConfigPath", assets.textGenerationConfig().toString());
        result.put("compileKey", compiled.compileKey());
        result.put("compilerId", compiled.compilerId());
        result.put("executionProvider", target.platformProvider().providerId());
        return result.toString();
    }

    static Path configureTemporaryDirectory(SdxModelCache cache) throws IOException {
        Path stagingRoot = cache.root().resolve("tmp").toAbsolutePath().normalize();
        Files.createDirectories(stagingRoot);
        Path processTempRoot = resolveWritableProcessTempDirectory(cache.root(), stagingRoot);
        System.setProperty(ND4JSystemProperties.ND4J_TEMP_DIR_PROPERTY, processTempRoot.toString());
        System.setProperty("java.io.tmpdir", processTempRoot.toString());
        return stagingRoot;
    }

    private static Path resolveWritableProcessTempDirectory(Path cacheRoot, Path fallbackRoot) {
        Path normalizedCacheRoot = cacheRoot.toAbsolutePath().normalize();
        Path envTemp = existingWritableDirectoryOutside(System.getenv("TMPDIR"), normalizedCacheRoot);
        if (envTemp != null) {
            return envTemp;
        }
        Path jvmTemp = existingWritableDirectoryOutside(
                System.getProperty("java.io.tmpdir"), normalizedCacheRoot);
        if (jvmTemp != null) {
            return jvmTemp;
        }
        return fallbackRoot;
    }

    private static Path existingWritableDirectoryOutside(String candidate, Path excludedRoot) {
        if (candidate == null || candidate.isBlank()) {
            return null;
        }
        try {
            Path path = Path.of(candidate).toAbsolutePath().normalize();
            if (path.startsWith(excludedRoot)) {
                return null;
            }
            if (Files.isDirectory(path) && Files.isWritable(path)) {
                return path;
            }
        } catch (RuntimeException ignored) {
            return null;
        }
        return null;
    }

    private static String preparedJson(RawSourceIdentity sourceIdentity,
                                       SdxSourceIdentity canonicalIdentity, Path canonical,
                                       SdxCompiledModel compiled, boolean cacheHit,
                                       int contextLength, SdxTargetProfile target,
                                       PreparationProfile profile, String diagnosticMode,
                                       Path optimizedSource)
            throws IOException {
        SdxTextModelAssets assets = compiled.requireTextModelAssets();
        SdxPlatformProviderDescriptor provider = target.platformProvider();
        ObjectNode result = MAPPER.createObjectNode();
        result.put("schema", PREPARED_SCHEMA);
        result.put("cacheHit", cacheHit);
        result.put("sourceSha256", sourceIdentity.sha256());
        result.put("sourceBytes", sourceIdentity.bytes());
        result.put("canonicalSdzLogicalSha256", canonicalIdentity.sha256());
        result.put("canonicalSdzLogicalBytes", canonicalIdentity.logicalBytes());
        result.put("canonicalSdzPath", canonical.toString());
        result.put("canonicalSdzBytes", Files.size(canonical));
        result.put("targetProfile", target.id());
        result.put("modelPath", compiled.runtimeModelPath().toString());
        result.put("tokenizerPath", assets.tokenizer().toString());
        result.put("compileKey", compiled.compileKey());
        result.put("targetSoc", provider.defaultTargetSoc());
        result.put("contextLength", contextLength);
        int providerCapacity = provider.fixedTextContextCapacity();
        int effectiveCapacity = providerCapacity > 0
                ? Math.min(contextLength - 1, providerCapacity)
                : contextLength - 1;
        result.put("maxPrefillLength", Math.max(1, effectiveCapacity));
        result.put("executionProvider", provider.providerId());
        result.put("conversionProfileSha256", profile.sha256());
        result.set("conversionProfile", profile.json().deepCopy());
        result.put("diagnosticMode", diagnosticMode);
        result.put("optimizedSourcePath", optimizedSource.toString());
        result.put("optimizedSourceBytes", Files.size(optimizedSource));
        result.put("importResourcesReleased", true);
        return result.toString();
    }

    private static Path readCanonicalPointer(SdxModelCache cache, Path pointer) throws IOException {
        if (!Files.isRegularFile(pointer)) return null;
        String value = Files.readString(pointer, StandardCharsets.UTF_8).trim();
        if (value.isEmpty()) return null;
        Path canonical = Path.of(value).toAbsolutePath().normalize();
        if (!canonical.startsWith(cache.root()) || !Files.isRegularFile(canonical)) return null;
        return canonical;
    }

    private static void writeCanonicalPointer(Path pointer, Path canonical) throws IOException {
        Files.createDirectories(pointer.getParent());
        Path temporary = Files.createTempFile(pointer.getParent(), "canonical-", ".path");
        Files.writeString(temporary, canonical.toAbsolutePath().normalize().toString(),
                StandardCharsets.UTF_8);
        try {
            Files.move(temporary, pointer, StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING);
        } catch (AtomicMoveNotSupportedException unsupported) {
            Files.move(temporary, pointer, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static void verifyAttestation(RawSourceIdentity identity, JsonNode options) {
        boolean hasSha256 = options.hasNonNull("verifiedSourceSha256");
        boolean hasBytes = options.hasNonNull("verifiedSourceBytes");
        if (hasSha256 != hasBytes) {
            throw new IllegalArgumentException(
                    "Verified source SHA-256 and byte count must be supplied together");
        }
        if (hasSha256) {
            String expected = options.get("verifiedSourceSha256").asText().toLowerCase(Locale.ROOT);
            if (!expected.matches("[0-9a-f]{64}")) {
                throw new IllegalArgumentException(
                        "Verified source SHA-256 must be 64 hexadecimal characters");
            }
            if (!identity.sha256().equals(expected)) {
                throw new IllegalArgumentException("Verified source SHA-256 did not match the GGUF bytes");
            }
            long expectedBytes = options.get("verifiedSourceBytes").asLong();
            if (expectedBytes <= 0) {
                throw new IllegalArgumentException("Verified source byte count must be positive");
            }
            if (identity.bytes() != expectedBytes) {
                throw new IllegalArgumentException(
                        "Verified source byte count did not match the GGUF bytes");
            }
        }
    }

    private static void requireUnchangedRawSource(Path source, RawSourceIdentity expected)
            throws IOException {
        RawSourceIdentity actual = RawSourceIdentity.identify(source);
        if (!expected.sha256().equals(actual.sha256()) || expected.bytes() != actual.bytes()) {
            throw new IOException("Raw GGUF changed while SDX preparation was in progress: " + source);
        }
    }

    private static TokenizerAssetSources resolveTokenizerAssetSources(
            Path source, String explicitTokenizerPath) throws IOException {
        Path tokenizerSource = null;
        Path configSource = null;
        Path generationSource = null;
        if (explicitTokenizerPath != null && !explicitTokenizerPath.isBlank()) {
            Path explicit = Path.of(explicitTokenizerPath).toAbsolutePath().normalize();
            boolean directory = Files.isDirectory(explicit);
            tokenizerSource = directory ? explicit.resolve("tokenizer.json") : explicit;
            Path parent = directory ? explicit : explicit.getParent();
            String tokenizerFileName = tokenizerSource.getFileName().toString();
            String sidecarPrefix = tokenizerFileName.endsWith(".tokenizer.json")
                    ? tokenizerFileName.substring(
                            0, tokenizerFileName.length() - ".tokenizer.json".length())
                    : "";
            configSource = firstRegular(
                    sidecarPrefix.isEmpty() ? null
                            : parent.resolve(sidecarPrefix + ".tokenizer_config.json"),
                    parent.resolve("tokenizer_config.json"));
            generationSource = firstRegular(
                    sidecarPrefix.isEmpty() ? null
                            : parent.resolve(sidecarPrefix + ".generation_config.json"),
                    sidecarPrefix.isEmpty() ? null
                            : parent.resolve(sidecarPrefix + ".text_generation_config.json"),
                    parent.resolve("generation_config.json"),
                    parent.resolve("text_generation_config.json"));
        } else {
            Path parent = source.toAbsolutePath().getParent();
            tokenizerSource = parent.resolve("tokenizer.json");
            configSource = parent.resolve("tokenizer_config.json");
            generationSource = firstRegular(parent.resolve("generation_config.json"),
                    parent.resolve("text_generation_config.json"));
        }

        if (!Files.isRegularFile(tokenizerSource)) {
            throw new IOException("Canonical Hugging Face tokenizer.json is required beside " + source
                    + "; GGUF metadata tokenizer reconstruction is disabled.");
        }
        if (!Files.isRegularFile(configSource)) {
            throw new IOException("Canonical Hugging Face tokenizer_config.json is required beside "
                    + tokenizerSource);
        }
        return new TokenizerAssetSources(
                tokenizerSource.toAbsolutePath().normalize(),
                configSource.toAbsolutePath().normalize(),
                generationSource == null ? null : generationSource.toAbsolutePath().normalize());
    }

    private static TokenizerAssets materializeTokenizerAssets(
            Path source, TokenizerAssetSources sources, Path destination) throws IOException {
        Files.createDirectories(destination);
        GGMLMetadata metadata = inspect(source);
        Path tokenizer = destination.resolve("tokenizer.json");
        Path tokenizerConfig = destination.resolve("tokenizer_config.json");
        Path textGeneration = destination.resolve("text_generation.json");
        int contextLength = contextLength(metadata);

        Files.copy(sources.tokenizer, tokenizer, StandardCopyOption.REPLACE_EXISTING);
        Files.copy(sources.tokenizerConfig, tokenizerConfig, StandardCopyOption.REPLACE_EXISTING);
        validateCanonicalTokenizer(destination);

        SdxTextGenerationConfig.Options generationOptions = generationOptions(
                tokenizerConfig, sources.generationConfig, metadata, contextLength);
        return new TokenizerAssets(tokenizer, tokenizerConfig, textGeneration,
                contextLength, generationOptions);
    }

    /**
     * Content-address the exact Hugging Face text assets admitted to the immutable cache.
     * File names and paths are deliberately excluded: only bytes and their semantic roles matter.
     */
    static String tokenizerAssetIdentity(
            Path tokenizer, Path tokenizerConfig, Path generationConfig) throws IOException {
        RawSourceIdentity tokenizerIdentity = RawSourceIdentity.identify(tokenizer);
        RawSourceIdentity configIdentity = RawSourceIdentity.identify(tokenizerConfig);
        String generationIdentity = "absent";
        if (generationConfig != null) {
            RawSourceIdentity identity = RawSourceIdentity.identify(generationConfig);
            generationIdentity = identity.sha256() + ":" + identity.bytes();
        }
        return sha256("tokenizer=" + tokenizerIdentity.sha256() + ":" + tokenizerIdentity.bytes()
                + "\ntokenizer_config=" + configIdentity.sha256() + ":" + configIdentity.bytes()
                + "\ngeneration_config=" + generationIdentity);
    }

    private static boolean cachedTextAssetsMatch(
            SdxTextModelAssets cached, TokenizerAssetSources sources) throws IOException {
        return sameFileContent(cached.tokenizer(), sources.tokenizer)
                && sameFileContent(cached.tokenizerConfig(), sources.tokenizerConfig);
    }

    private static boolean sameFileContent(Path first, Path second) throws IOException {
        RawSourceIdentity firstIdentity = RawSourceIdentity.identify(first);
        RawSourceIdentity secondIdentity = RawSourceIdentity.identify(second);
        return firstIdentity.bytes() == secondIdentity.bytes()
                && firstIdentity.sha256().equals(secondIdentity.sha256());
    }

    /**
     * Prove that the canonical Hugging Face tokenizer is usable before any graph compilation
     * or accelerator work starts. This deliberately exercises the same Rust-backed tokenizer
     * used for chat generation; no GGUF metadata or alternate decoder is involved.
     */
    static void validateCanonicalTokenizer(Path directory) throws IOException {
        final String probe = "Hello é 日本語";
        try (HuggingFaceTokenizer tokenizer = HuggingFaceTokenizer.fromDirectory(directory.toFile())) {
            int[] ids = tokenizer.encode(probe, false).getIds();
            if (ids == null || ids.length == 0) {
                throw new IOException("Canonical Hugging Face tokenizer produced no IDs for UTF-8 probe");
            }
            String decoded = tokenizer.decode(ids, true);
            if (!probe.equals(decoded)) {
                throw new IOException("Canonical Hugging Face tokenizer failed UTF-8/ByteLevel round-trip: "
                        + String.valueOf(decoded));
            }
        } catch (RuntimeException failure) {
            throw new IOException("Canonical Hugging Face tokenizer failed UTF-8/ByteLevel validation",
                    failure);
        }
    }

    private static int contextLength(Path source) throws IOException {
        return contextLength(inspect(source));
    }

    private static int contextLength(GGMLMetadata metadata) {
        for (Map.Entry<String, Object> entry : metadata.getRawMetadata().entrySet()) {
            if (entry.getKey().endsWith(".context_length") && entry.getValue() instanceof Number) {
                int value = ((Number) entry.getValue()).intValue();
                if (value > 1) return value;
            }
        }
        return 4096;
    }

    private static void convertToSdz(
            Path source, Path destination, TokenizerAssets tokenizerAssets,
            PreparationProfile profile) throws IOException {
        try (SameDiff graph = GGMLModelImport.importModel(
                source.toFile(), profile.conversionOptions())) {
            // Post-import trim: the import loop's retained native arrays (~1.4GB) sit on
            // top of allocator arenas grown by per-tensor transients. Returning the
            // trim-able tail before serialization keeps the process under the LMK
            // watermark while the SDZ streams to disk on memory-constrained devices.
            SameDiffMemoryUtils.trimAllDevicePools();
            SdxTextGenerationConfig.write(
                    graph, tokenizerAssets.generationOptions, tokenizerAssets.textGenerationConfig);
            Map<String, String> metadata = new HashMap<>();
            metadata.put("source_format", "ggml");
            metadata.put("source_file", source.getFileName().toString());
            metadata.put("conversion_profile_sha256", profile.sha256());
            metadata.put("conversion_profile", profile.json().toString());
            metadata.put("conversion_timestamp", String.valueOf(System.currentTimeMillis()));
            SDZSerializer.save(graph, destination.toFile(), false, metadata);
        } catch (GGMLImportException failure) {
            throw new IOException("Could not import optimized GGUF into canonical SDZ: " + source,
                    failure);
        } catch (RuntimeException failure) {
            throw new IOException("Runtime failure while importing optimized GGUF into canonical SDZ: "
                    + source + " (" + failure.getClass().getSimpleName() + ": "
                    + failure.getMessage() + ")", failure);
        }
    }

    private static void writeTextGenerationConfig(
            Path canonical, TokenizerAssets tokenizerAssets) throws IOException {
        try (SameDiff graph = SDZSerializer.load(canonical.toFile(), false)) {
            SdxTextGenerationConfig.write(
                    graph, tokenizerAssets.generationOptions, tokenizerAssets.textGenerationConfig);
        }
    }

    static boolean isNativeTextGenerationContract(Path config) {
        if (config == null || !Files.isRegularFile(config)) return false;
        try {
            JsonNode root = MAPPER.readTree(config.toFile());
            if (root == null || !root.isObject() || !root.path("formatVersion").canConvertToInt()) {
                return false;
            }
            int version = root.path("formatVersion").intValue();
            String profile = root.path("profile").asText("");
            boolean versionAndProfile = version == SdxTextGenerationConfig.KV_ONLY_FORMAT_VERSION
                    ? SdxTextGenerationConfig.KV_ONLY_PROFILE.equals(profile)
                    : version == SdxTextGenerationConfig.RECURRENT_STATE_FORMAT_VERSION
                    && SdxTextGenerationConfig.RECURRENT_STATE_PROFILE.equals(profile);
            if (!versionAndProfile || !root.path("io").isObject()
                    || !root.path("execution").isObject()
                    || !root.path("tokens").isObject()
                    || !root.path("limits").isObject()) {
                return false;
            }
            JsonNode io = root.path("io");
            if (!hasNonEmptyText(io, "inputIds", "causalMask", "positionOffset",
                    "cachePosition", "actualSequenceLength", "logits")
                    || !hasNonEmptyTextArray(io, "kvKeyInputs", "kvValueInputs",
                    "prefillKeyOutputs", "prefillValueOutputs")
                    || !hasKvShapeTemplates(io, "kvKeyShapes", "kvValueShapes")) {
                return false;
            }
            JsonNode execution = root.path("execution");
            if (!"BSHD".equals(execution.path("kvLayout").asText())
                    || !execution.path("kvDtype").isTextual()
                    || !execution.path("maskDtype").isTextual()
                    || !execution.path("planOwnsKvScatter").asBoolean(false)) {
                return false;
            }
            JsonNode tokens = root.path("tokens");
            JsonNode eos = tokens.path("eosIds");
            if (!tokens.path("padId").canConvertToInt() || tokens.path("padId").intValue() < 0
                    || !eos.isArray() || eos.isEmpty()) {
                return false;
            }
            for (JsonNode token : eos) {
                if (!token.canConvertToInt() || token.intValue() < 0) return false;
            }
            JsonNode limits = root.path("limits");
            int contextLength = limits.path("contextLength").asInt(-1);
            int maxPrefillLength = limits.path("maxPrefillLength").asInt(-1);
            if (contextLength < 2 || maxPrefillLength < 1 || maxPrefillLength >= contextLength) {
                return false;
            }
            JsonNode recurrent = io.path("recurrentStates");
            return version != SdxTextGenerationConfig.RECURRENT_STATE_FORMAT_VERSION
                    || recurrent.isArray() && !recurrent.isEmpty();
        } catch (IOException | RuntimeException invalid) {
            return false;
        }
    }

    private static boolean hasNonEmptyText(JsonNode object, String... fields) {
        for (String field : fields) {
            if (!object.path(field).isTextual() || object.path(field).asText().isBlank()) {
                return false;
            }
        }
        return true;
    }

    private static boolean hasNonEmptyTextArray(JsonNode object, String... fields) {
        for (String field : fields) {
            JsonNode values = object.path(field);
            if (!values.isArray() || values.isEmpty()) return false;
            for (JsonNode value : values) {
                if (!value.isTextual() || value.asText().isBlank()) return false;
            }
        }
        return true;
    }

    private static boolean hasKvShapeTemplates(JsonNode object, String... fields) {
        for (String field : fields) {
            JsonNode shapes = object.path(field);
            if (!shapes.isArray() || shapes.isEmpty()) return false;
            for (JsonNode shape : shapes) {
                if (!shape.isArray() || shape.size() != 4
                        || shape.get(0).asLong() != 1L
                        || shape.get(1).asLong() != -1L
                        || shape.get(2).asLong() <= 0L
                        || shape.get(3).asLong() <= 0L) {
                    return false;
                }
            }
        }
        return true;
    }

    private static SdxTextGenerationConfig.Options generationOptions(
            Path tokenizerConfig, Path generationSource, GGMLMetadata metadata,
            int contextLength) throws IOException {
        JsonNode tokenizer = readOptionalObject(tokenizerConfig);
        JsonNode generation = readOptionalObject(generationSource);
        GGMLMetadata.TokenizerInfo tokenizerInfo = metadata.getTokenizerInfo();

        Integer bosId = firstNonNegativeInteger(
                generation.get("bos_token_id"), tokenizer.get("bos_token_id"));
        if (bosId == null && tokenizerInfo != null && tokenizerInfo.getBosTokenId() >= 0) {
            bosId = tokenizerInfo.getBosTokenId();
        }

        List<Integer> eosIds = firstTokenIds(
                generation.get("eos_token_id"), tokenizer.get("eos_token_id"));
        if (eosIds.isEmpty() && tokenizerInfo != null && tokenizerInfo.getEosTokenId() >= 0) {
            eosIds.add(tokenizerInfo.getEosTokenId());
        }
        if (eosIds.isEmpty()) {
            throw new IOException("Tokenizer metadata does not define a non-negative EOS token ID");
        }

        Integer padId = firstNonNegativeInteger(
                generation.get("pad_token_id"), tokenizer.get("pad_token_id"));
        if (padId == null) padId = eosIds.get(0);

        int maxNewTokens = boundedInteger(
                generation.get("max_new_tokens"), 128, 1, contextLength - 1);
        int minNewTokens = boundedInteger(
                generation.get("min_new_tokens"), 0, 0, maxNewTokens);

        return SdxTextGenerationConfig.Options.builder()
                .contextLength(contextLength)
                .maxPrefillLength(contextLength - 1)
                .bosId(bosId)
                .padId(padId)
                .eosIds(eosIds)
                .maxNewTokens(maxNewTokens)
                .minNewTokens(minNewTokens)
                .temperature(nonNegativeDouble(generation.get("temperature"), 0.0))
                .topK(boundedInteger(generation.get("top_k"), 0, 0, Integer.MAX_VALUE))
                .topP(boundedDouble(generation.get("top_p"), 1.0, 0.0, 1.0))
                .repetitionPenalty(positiveDouble(
                        generation.get("repetition_penalty"), 1.0))
                .seed(integerValue(generation.get("seed"), 0))
                .build();
    }

    private static JsonNode readOptionalObject(Path path) throws IOException {
        if (path == null || !Files.isRegularFile(path)) return MAPPER.createObjectNode();
        JsonNode value = MAPPER.readTree(path.toFile());
        if (value == null || !value.isObject()) {
            throw new IOException("Expected a JSON object in " + path);
        }
        return value;
    }

    private static Integer firstNonNegativeInteger(JsonNode... values) {
        for (JsonNode value : values) {
            if (value != null && value.isIntegralNumber() && value.canConvertToInt()
                    && value.intValue() >= 0) {
                return value.intValue();
            }
        }
        return null;
    }

    private static List<Integer> firstTokenIds(JsonNode... values) {
        for (JsonNode value : values) {
            LinkedHashSet<Integer> result = new LinkedHashSet<>();
            if (value != null && value.isIntegralNumber() && value.canConvertToInt()
                    && value.intValue() >= 0) {
                result.add(value.intValue());
            } else if (value != null && value.isArray()) {
                for (JsonNode element : value) {
                    if (element.isIntegralNumber() && element.canConvertToInt()
                            && element.intValue() >= 0) {
                        result.add(element.intValue());
                    }
                }
            }
            if (!result.isEmpty()) return new ArrayList<>(result);
        }
        return new ArrayList<>();
    }

    private static int boundedInteger(JsonNode value, int fallback, int minimum, int maximum) {
        long parsed = value != null && value.isIntegralNumber() ? value.longValue() : fallback;
        return (int) Math.max(minimum, Math.min(maximum, parsed));
    }

    private static long integerValue(JsonNode value, long fallback) {
        return value != null && value.isIntegralNumber() ? value.longValue() : fallback;
    }

    private static double nonNegativeDouble(JsonNode value, double fallback) {
        return boundedDouble(value, fallback, 0.0, Double.MAX_VALUE);
    }

    private static double positiveDouble(JsonNode value, double fallback) {
        double parsed = value != null && value.isNumber() ? value.doubleValue() : fallback;
        return Double.isFinite(parsed) && parsed > 0.0 ? parsed : fallback;
    }

    private static double boundedDouble(
            JsonNode value, double fallback, double minimum, double maximum) {
        double parsed = value != null && value.isNumber() ? value.doubleValue() : fallback;
        if (!Double.isFinite(parsed)) return fallback;
        return Math.max(minimum, Math.min(maximum, parsed));
    }

    private static GGMLMetadata inspect(Path source) throws IOException {
        try {
            return GGMLModelImport.inspectModel(source.toFile());
        } catch (GGMLImportException failure) {
            throw new IOException("Could not inspect GGUF metadata: " + source, failure);
        }
    }

    private static JsonNode parseObject(String json) throws IOException {
        if (json == null || json.isBlank()) return MAPPER.createObjectNode();
        JsonNode value = MAPPER.readTree(json);
        if (value == null || !value.isObject()) {
            throw new IllegalArgumentException("options JSON must be an object");
        }
        return value;
    }

    static String configureDiagnostics(JsonNode options) {
        String mode = options.path("diagnosticMode").asText("off").trim()
                .toLowerCase(Locale.ROOT);
        // Validate before mutating process-wide state. Android also applies the matching
        // ND4J_DSP_* environment variables before creating the Graal/native runtime; these
        // properties mirror that authoritative mode for Java importer/SameDiff diagnostics.
        switch (mode) {
            case "off":
            case "standard":
            case "backend_audit":
            case "verbose":
            case "op_sanity":
            case "dsp":
                break;
            default:
                throw new IllegalArgumentException("Unknown diagnosticMode: " + mode);
        }

        // Apply each request as a complete mode over the operator's launch configuration, never over a previous
        // request's leftovers, and only ever RAISING it: an operator's -Dnd4j.dsp.diagnostics(.level) survives every
        // mode (INC-c5fa1c56be30; the native setters clamp to the same floor).
        restoreLaunchDiagnostics();
        switch (mode) {
            case "off":
            case "standard":
                return mode;
            case "backend_audit":
                raiseDiagnostics("BACKEND,COMPILE,EXECUTE,SEGMENT,EMULATED_REPLAY,GRAPH_REPLAY", "detailed", false);
                return mode;
            case "verbose":
                raiseDiagnostics("COMPILE,EXECUTE,TIMING,MEMORY", "detailed", false);
                return mode;
            case "op_sanity":
                raiseDiagnostics("VERIFY", "full", true);
                return mode;
            case "dsp":
                raiseDiagnostics("ALL", "full", false);
                return mode;
            default:
                throw new IllegalStateException("Validated diagnostic mode was not applied: " + mode);
        }
    }

    /** Resets the three diagnostics properties to the operator's launch configuration, clearing what it left unset. */
    private static void restoreLaunchDiagnostics() {
        DspDiagnostics.LaunchConfig launch = DspDiagnostics.launchConfig();
        restoreProperty(ND4JSystemProperties.DSP_DIAGNOSTICS, launch.categories());
        restoreProperty(ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL, launch.level());
        restoreProperty(ND4JSystemProperties.DSP_NATIVE_DUMP_OUTPUTS, launch.nativeDumpOutputs() ? "true" : null);
    }

    private static void restoreProperty(String key, String launchValue) {
        if (launchValue == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, launchValue);
        }
    }

    /**
     * Raises the diagnostics properties to {@code categories} / {@code level} / {@code nativeDump}: the category
     * names are the union with the launch configuration ("ALL" on either side is ALL), the level the higher of the
     * two (summary &lt; detailed &lt; full), and native dumps on when either asks for them.
     */
    private static void raiseDiagnostics(String categories, String level, boolean nativeDump) {
        DspDiagnostics.LaunchConfig launch = DspDiagnostics.launchConfig();
        Set<String> names = new LinkedHashSet<>();
        addCategoryNames(names, launch.categories());
        addCategoryNames(names, categories);
        String merged = names.contains("ALL") || names.contains("*") ? "ALL" : String.join(",", names);
        System.setProperty(ND4JSystemProperties.DSP_DIAGNOSTICS, merged);
        String launchLevel = launch.level();
        String raisedLevel = launchLevel != null && DspDiagnostics.levelOf(launchLevel) > DspDiagnostics.levelOf(level)
                ? launchLevel : level;
        System.setProperty(ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL, raisedLevel);
        if (nativeDump || launch.nativeDumpOutputs()) {
            System.setProperty(ND4JSystemProperties.DSP_NATIVE_DUMP_OUTPUTS, "true");
        }
    }

    private static void addCategoryNames(Set<String> names, String categories) {
        if (categories == null) return;
        for (String token : categories.split(",")) {
            String name = token.trim().toUpperCase(Locale.ROOT);
            if (!name.isEmpty()) names.add(name);
        }
    }

    private static String sha256(String value) {
        MessageDigest digest;
        try {
            digest = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException("SHA-256 is unavailable", impossible);
        }
        StringBuilder result = new StringBuilder(64);
        for (byte item : digest.digest(value.getBytes(StandardCharsets.UTF_8))) {
            result.append(String.format(Locale.ROOT, "%02x", item & 0xff));
        }
        return result.toString();
    }

    private static Path firstRegular(Path... candidates) {
        for (Path candidate : candidates) {
            if (candidate != null && Files.isRegularFile(candidate)) return candidate;
        }
        return null;
    }

    private static Path requireRegularFile(String value, String label) throws IOException {
        Path path = Path.of(requireText(value, label)).toAbsolutePath().normalize();
        if (!Files.isRegularFile(path)) throw new IOException(label + " is not a regular file: " + path);
        return path;
    }

    private static String requireText(String value, String label) {
        if (value == null || value.isBlank()) throw new IllegalArgumentException(label + " must not be blank");
        return value;
    }

    /**
     * Physical identity of the downloaded raw container. This is intentionally separate
     * from {@link SdxSourceIdentity}, whose digest is the logical identity of canonical
     * SameDiff .sdz/.sdnb sources.
     */
    static final class RawSourceIdentity {
        private final String sha256;
        private final long bytes;

        private RawSourceIdentity(String sha256, long bytes) {
            this.sha256 = sha256;
            this.bytes = bytes;
        }

        static RawSourceIdentity identify(Path source) throws IOException {
            MessageDigest digest;
            try {
                digest = MessageDigest.getInstance("SHA-256");
            } catch (NoSuchAlgorithmException impossible) {
                throw new IllegalStateException("SHA-256 is unavailable", impossible);
            }
            java.util.List<java.io.File> shards =
                    org.nd4j.ggml.format.GGUFReader.resolveSplitShardFiles(source.toFile());
            long bytes = 0;
            byte[] buffer = new byte[1024 * 1024];
            for (java.io.File shard : shards) {
                try (InputStream input = Files.newInputStream(shard.toPath())) {
                    int read;
                    while ((read = input.read(buffer)) >= 0) {
                        if (read == 0) continue;
                        digest.update(buffer, 0, read);
                        bytes += read;
                    }
                }
            }
            StringBuilder sha256 = new StringBuilder(64);
            for (byte value : digest.digest()) {
                sha256.append(String.format(Locale.ROOT, "%02x", value & 0xff));
            }
            return new RawSourceIdentity(sha256.toString(), bytes);
        }

        String sha256() {
            return sha256;
        }

        long bytes() {
            return bytes;
        }
    }

    /** Validated, canonicalized conversion settings. Diagnostics are intentionally not cached. */
    static final class PreparationProfile {
        private final ConversionOptions.QuantizationMode conversionMode;
        private final ExportOptions.QuantizationType requantizeType;
        private final int kvQuantFormat;
        private final int tensorBatchSize;
        private final boolean useMemoryMapping;
        private final ObjectNode json;
        private final String sha256;

        private PreparationProfile(ConversionOptions.QuantizationMode conversionMode,
                                   ExportOptions.QuantizationType requantizeType,
                                   int kvQuantFormat, int tensorBatchSize,
                                   boolean useMemoryMapping) {
            this.conversionMode = conversionMode;
            this.requantizeType = requantizeType;
            this.kvQuantFormat = kvQuantFormat;
            this.tensorBatchSize = tensorBatchSize;
            this.useMemoryMapping = useMemoryMapping;
            ObjectNode canonical = MAPPER.createObjectNode();
            canonical.put("graphImportAbi", GRAPH_IMPORT_ABI);
            canonical.put("conversionMode", conversionMode.name());
            canonical.put("requantizeType", requantizeType == null ? "NONE" : requantizeType.name());
            // These graph-shaping fields participate in the cache identity so an older
            // FP32-embedding/full-logits bundle cannot be reopened after this profile changes.
            canonical.put("embeddingDataType", DataType.HALF.name());
            canonical.put("logitsMode", "LAST_POSITION_ONLY");
            canonical.put("kvQuantFormat", kvQuantFormat);
            canonical.put("tensorBatchSize", tensorBatchSize);
            canonical.put("useMemoryMapping", useMemoryMapping);
            this.json = canonical;
            this.sha256 = SdxGgufModelPreparer.sha256(canonical.toString());
        }

        static PreparationProfile from(JsonNode options) {
            String graphImportAbi = options.path("graphImportAbi").asText("");
            if (!GRAPH_IMPORT_ABI.equals(graphImportAbi)) {
                throw new IllegalArgumentException("graphImportAbi must be " + GRAPH_IMPORT_ABI
                        + " but was '" + graphImportAbi + "'");
            }
            String modeText = options.path("conversionMode")
                    .asText(ConversionOptions.QuantizationMode.DEQUANTIZE_TO_FLOAT16.name())
                    .trim().toUpperCase(Locale.ROOT);
            ConversionOptions.QuantizationMode mode;
            try {
                mode = ConversionOptions.QuantizationMode.valueOf(modeText);
            } catch (IllegalArgumentException invalid) {
                throw new IllegalArgumentException("Unknown conversionMode: " + modeText, invalid);
            }
            String requantizeText = options.path("requantizeType").asText("NONE")
                    .trim().toUpperCase(Locale.ROOT);
            ExportOptions.QuantizationType requantize = null;
            if (!requantizeText.equals("NONE")) {
                try {
                    requantize = ExportOptions.QuantizationType.valueOf(requantizeText);
                } catch (IllegalArgumentException invalid) {
                    throw new IllegalArgumentException("Unknown requantizeType: " + requantizeText,
                            invalid);
                }
                if (requantize != ExportOptions.QuantizationType.Q4_K
                        && requantize != ExportOptions.QuantizationType.Q6_K
                        && requantize != ExportOptions.QuantizationType.Q8_0) {
                    throw new IllegalArgumentException(
                            "Mobile packed execution supports requantizeType Q4_K, Q6_K, or Q8_0");
                }
                mode = requantize == ExportOptions.QuantizationType.Q8_0
                        ? ConversionOptions.QuantizationMode.RUNTIME_QUANTIZED_INT8
                        : ConversionOptions.QuantizationMode.RUNTIME_QUANTIZED_MATMUL;
            }
            int kv = options.path("kvQuantFormat").asInt(0);
            if (kv < 0 || kv > 4) {
                throw new IllegalArgumentException("kvQuantFormat must be between 0 and 4");
            }
            int batch = options.path("tensorBatchSize").asInt(10);
            if (batch < 1 || batch > 256) {
                throw new IllegalArgumentException("tensorBatchSize must be between 1 and 256");
            }
            boolean mmap = options.path("useMemoryMapping").asBoolean(true);
            return new PreparationProfile(mode, requantize, kv, batch, mmap);
        }

        ConversionOptions conversionOptions() {
            return ConversionOptions.builder()
                    .quantizationMode(conversionMode)
                    .targetDataType(targetDataType(conversionMode))
                    .embeddingDataType(DataType.HALF)
                    .lastPositionLogitsOnly(true)
                    .forTraining(false)
                    .preserveTokenizerInfo(true)
                    .kvQuantFormat(kvQuantFormat)
                    .tensorBatchSize(tensorBatchSize)
                    .useMemoryMapping(useMemoryMapping)
                    .build();
        }

        private static DataType targetDataType(ConversionOptions.QuantizationMode mode) {
            switch (mode) {
                case DEQUANTIZE_TO_FLOAT32:
                case RUNTIME_QUANTIZED_MATMUL:
                case RUNTIME_QUANTIZED_INT8:
                case RUNTIME_QUANTIZED_INT4:
                    // Packed QMatMul produces FP32 activations. Keep graph state, including
                    // prefill/decode KV tensors, in the same dtype for the native SDX contract.
                    return DataType.FLOAT;
                case DEQUANTIZE_TO_BFLOAT16:
                    return DataType.BFLOAT16;
                case DEQUANTIZE_TO_FLOAT8_E4M3:
                    return DataType.FLOAT8;
                case DEQUANTIZE_TO_FLOAT8_E5M2:
                    return DataType.FLOAT8_E5M2;
                default:
                    return DataType.HALF;
            }
        }

        Path existingOptimizedSource(Path source, Path preparedRoot) {
            if (requantizeType == null) return source;
            Path optimized = optimizedPath(preparedRoot);
            return Files.isRegularFile(optimized) ? optimized : source;
        }

        Path materializeOptimizedSource(Path source, Path preparedRoot, Path temporaryRoot)
                throws IOException {
            if (requantizeType == null) return source;
            Path optimized = optimizedPath(preparedRoot);
            if (Files.isRegularFile(optimized)) return optimized;
            Path temporary = Files.createTempFile(temporaryRoot, "requantize-", ".gguf");
            boolean published = false;
            try {
                GGMLModelExport.requantize(source.toFile(), temporary.toFile(), requantizeType);
                try {
                    Files.move(temporary, optimized, StandardCopyOption.ATOMIC_MOVE);
                } catch (AtomicMoveNotSupportedException unsupported) {
                    Files.move(temporary, optimized);
                }
                published = true;
                return optimized;
            } catch (GGMLExportException failure) {
                throw new IOException("Could not create " + requantizeType
                        + " optimized GGUF derivative from " + source, failure);
            } finally {
                if (!published) Files.deleteIfExists(temporary);
            }
        }

        private Path optimizedPath(Path preparedRoot) {
            return preparedRoot.resolve("optimized-"
                    + requantizeType.name().toLowerCase(Locale.ROOT) + ".gguf");
        }

        ObjectNode json() {
            return json;
        }

        String sha256() {
            return sha256;
        }
    }

    private static final class TokenizerAssetSources {
        private final Path tokenizer;
        private final Path tokenizerConfig;
        private final Path generationConfig;

        private TokenizerAssetSources(
                Path tokenizer, Path tokenizerConfig, Path generationConfig) {
            this.tokenizer = tokenizer;
            this.tokenizerConfig = tokenizerConfig;
            this.generationConfig = generationConfig;
        }
    }

    private static final class TokenizerAssets {
        private final Path tokenizer;
        private final Path tokenizerConfig;
        private final Path textGenerationConfig;
        private final int contextLength;
        private final SdxTextGenerationConfig.Options generationOptions;

        private TokenizerAssets(Path tokenizer, Path tokenizerConfig,
                                Path textGenerationConfig, int contextLength,
                                SdxTextGenerationConfig.Options generationOptions) {
            this.tokenizer = tokenizer;
            this.tokenizerConfig = tokenizerConfig;
            this.textGenerationConfig = textGenerationConfig;
            this.contextLength = contextLength;
            this.generationOptions = generationOptions;
        }
    }
}
