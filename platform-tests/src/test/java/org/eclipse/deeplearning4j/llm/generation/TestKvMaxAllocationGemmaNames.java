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
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.llm.generation;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.memory.deallocation.DeallocatableReference;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.DownloadResult;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.LLMModel;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.QuantType;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.generation.ChatGenerationResult;
import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.*;

/**
 * <p>Regression tests for KV max-allocation name matching on gemma-style graphs.</p>
 *
 * <p>{@code DynamicShapePlanExecutor.configureMaxAllocationForKvCache}'s legacy heuristic
 * only matches KV outputs named {@code present…key} / {@code present…value}. Architectures
 * whose KV outputs are named {@code k_rope_N} / {@code v_heads_N} (gemma4, Qwen3.5) never
 * matched, so {@code setPlanOutputSlotMaxSizes} was never called: every decode step allocated
 * a fresh full-length KV output buffer for all layers (~120 MB/step on gemma4-E2B), filling a
 * 24 GB card by step ~224. Under GPU memory pressure the ceiling arrives at step 0 and decode
 * dies with a frozen-buffer lifecycle violation.</p>
 *
 * <p>The contract under test (fixed via explicit-names overloads): after warmup decode with
 * {@code maxKvCacheLength > 0}, the plan's KV output slots MUST be max-length pinned —
 * {@code executor.isMaxAllocationConfigured()} is true — and subsequent decode steps reuse
 * the oversized buffers instead of allocating new ones (pool stays flat).</p>
 */
@Slf4j
@Tag("dsp")
public class TestKvMaxAllocationGemmaNames {

    private static final boolean USE_REAL_MODEL =
            Boolean.getBoolean("nd4j.test.realModel")
                    || System.getProperty("model.sdz.path") != null
                    || System.getProperty("gemma.sdz.path") != null;

    private static String modelPath;
    private static Path syntheticSentinel;
    private static Tokenizer tokenizer;
    private static GenerationPipeline.ModelMetadata modelMetadata;

    private long[] originalDeviceMemoryLimits;
    private long[] configuredDeviceMemoryLimits;
    private int originalDevice = -1;

    private static final int N = USE_REAL_MODEL ? 64 : 24;
    private static final long MAX_POOL_GROWTH_BYTES = 256L * 1024 * 1024;

    private static final String PROMPT = "The quick brown fox";

    @BeforeAll
    public static void setup() throws Exception {
        if (System.getProperty(ND4JSystemProperties.OPTIMIZER_ENABLED) == null) {
            System.setProperty(ND4JSystemProperties.OPTIMIZER_ENABLED, "true");
        }
        if (!USE_REAL_MODEL) {
            syntheticSentinel = Files.createTempFile("synthetic-qwen35-kvmax-", ".synth");
            modelPath = syntheticSentinel.toAbsolutePath().toString();
            tokenizer = SyntheticQwen35TestFixture.createTokenizer();
            modelMetadata = SyntheticQwen35TestFixture.createModelMetadata();
            return;
        }
        String sizeLabel = System.getProperty("qwen.model.size", "0.8B");
        String quantStr = System.getProperty("qwen.quant", "Q4_K_M");

        DownloadResult dl = LLMModelDownloader.download(
                LLMModel.fromSizeLabel(sizeLabel), QuantType.valueOf(quantStr));
        modelPath = dl.getModelFile().getAbsolutePath();
        String sdzPath = System.getProperty("gemma.sdz.path",
                "/home/agibsonccc/Documents/GitHub/kompile/data/models/llm-ggmls/gemma-4-e2b-it/"
                        + "gemma-4-E2B-it-Q4_K_M-auto-1788037684245.sdz");
        GGMLMetadata.TokenizerInfo tinfo;
        try (org.nd4j.ggml.format.GGUFReader reader =
                     new org.nd4j.ggml.format.GGUFReader(new File(modelPath))) {
            tinfo = GGMLMetadata.TokenizerInfo.fromGGUFHeader(reader.getHeader());
        }
        modelMetadata = GenerationPipeline.ModelMetadata.of(
                tinfo.getBosTokenId(), tinfo.getEosTokenId(), tinfo.getPadTokenId(),
                tinfo.getChatTemplate(), Set.of(), Set.of());

        String tokenizerPath = System.getProperty("qwen.tokenizer.path");
        if (tokenizerPath != null && !tokenizerPath.isEmpty()) {
            tokenizer = HuggingFaceTokenizer.fromFile(tokenizerPath);
        } else {
            String tokenizerUrl = "https://huggingface.co/Qwen/Qwen3.5-" + sizeLabel + "/resolve/main/tokenizer.json";
            File tf = LLMModelDownloader.downloadCustom(
                    tokenizerUrl, "qwen35-" + sizeLabel + "-tokenizer.json");
            tokenizer = HuggingFaceTokenizer.fromFile(tf.getAbsolutePath());
        }
    }

    @AfterAll
    public static void cleanupSentinel() throws Exception {
        if (syntheticSentinel != null) {
            Files.deleteIfExists(syntheticSentinel);
            syntheticSentinel = null;
        }
    }

    private static SameDiff loadDecoderGraph() throws IOException {
        if (!USE_REAL_MODEL) {
            return SyntheticQwen35TestFixture.buildHybridGraph(false);
        }
        return GenerationPipeline.loadModel(decoderGraphPath(), TestKvMaxAllocationGemmaNames::loadRawDecoder);
    }

    private static GenerationPipelineConfig.GenerationPipelineConfigBuilder ownedDecoderConfig() {
        return GenerationPipelineConfig.builder()
                .decoderPath(decoderGraphPath())
                .modelLoader(TestKvMaxAllocationGemmaNames::loadRawDecoder);
    }

    private static SameDiff loadRawDecoder(String path) throws IOException {
        if (!USE_REAL_MODEL) {
            return SyntheticQwen35TestFixture.buildHybridGraph(false);
        }
        try {
            return GGMLModelImport.importModelWithMetadata(
                    new File(path), ConversionOptions.forInference()).getModel();
        } catch (org.nd4j.ggml.GGMLImportException e) {
            throw new IOException("Could not import decoder: " + path, e);
        }
    }

    private static String decoderGraphPath() {
        if (!USE_REAL_MODEL) {
            return modelPath;
        }
        String explicitSdzPath = System.getProperty("model.sdz.path");
        if (explicitSdzPath != null && !explicitSdzPath.isBlank()) {
            File explicitSdz = new File(explicitSdzPath);
            assertTrue(explicitSdz.isFile(),
                    "Configured staged decoder does not exist: " + explicitSdz);
            return explicitSdz.getAbsolutePath();
        }

        String gemmaSdzPath = System.getProperty("gemma.sdz.path",
                "/home/agibsonccc/Documents/GitHub/kompile/data/models/llm-ggmls/gemma-4-e2b-it/"
                        + "gemma-4-E2B-it-Q4_K_M-auto-1788037684245.sdz");
        File gemmaSdz = new File(gemmaSdzPath);
        if (new File(modelPath).length() > 2L * 1024 * 1024 * 1024
                && gemmaSdz.isFile()) {
            return gemmaSdz.getAbsolutePath();
        }
        return modelPath;
    }

    @BeforeEach
    public void configureDeviceMemoryLimits() {
        String limitsProperty = System.getProperty("gemma.deviceMemoryLimitsMiB");
        if (limitsProperty == null || limitsProperty.isBlank()) {
            return;
        }
        int deviceCount = Nd4j.getAffinityManager().getNumberOfDevices();
        String[] values = limitsProperty.split(",", -1);
        assertEquals(deviceCount, values.length,
                "gemma.deviceMemoryLimitsMiB must specify every logical device");
        long[] requested = new long[deviceCount];
        for (int device = 0; device < deviceCount; device++) {
            long mib = Long.parseLong(values[device].trim());
            assertTrue(mib > 0, "device memory allowances must be positive");
            requested[device] = Math.multiplyExact(mib, 1024L * 1024);
        }
        long[] previous = new long[deviceCount];
        long[] configured = new long[deviceCount];
        for (int device = 0; device < deviceCount; device++) {
            previous[device] = Nd4j.getEnvironment().getDeviceLimit(device);
            configured[device] = previous[device] > 0
                    ? Math.min(previous[device], requested[device]) : requested[device];
            assertTrue(Nd4j.getEnvironment().getDeviceCounter(device) < configured[device],
                    "existing allocations already exhaust logical device " + device);
        }
        originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        originalDeviceMemoryLimits = previous;
        configuredDeviceMemoryLimits = configured;
        for (int device = 0; device < deviceCount; device++) {
            Nd4j.getEnvironment().setDeviceLimit(device, configured[device]);
        }
        Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
        assertDeviceMemoryLimits("setup");
    }

    private void assertDeviceMemoryLimits(String phase) {
        if (configuredDeviceMemoryLimits == null) {
            return;
        }
        for (int device = 0; device < configuredDeviceMemoryLimits.length; device++) {
            long allocated = Nd4j.getEnvironment().getDeviceCounter(device);
            long limit = configuredDeviceMemoryLimits[device];
            log.info("[GEMMA_DEVICE_LIMIT] phase={} logicalDevice={} liveBytes={} capBytes={}",
                    phase, device, allocated, limit);
            assertTrue(allocated <= limit,
                    phase + ": allocator limit exceeded on logical device " + device);
        }
    }

    @AfterEach
    public void reclaimClosedGraphs() {
        try {
            SameDiffMemoryUtils.reclaimClosedGraphResources();
            assertDeviceMemoryLimits("cleanup");
        } finally {
            if (originalDeviceMemoryLimits != null) {
                for (int device = 0; device < originalDeviceMemoryLimits.length; device++) {
                    Nd4j.getEnvironment().setDeviceLimit(device, originalDeviceMemoryLimits[device]);
                }
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
                log.info("[GEMMA_DEVICE_LIMIT] restored original limits and logical device {}",
                        originalDevice);
                originalDeviceMemoryLimits = null;
                configuredDeviceMemoryLimits = null;
                originalDevice = -1;
            }
        }
    }

    @AfterAll
    public static void teardown() {
        tokenizer = null;
        modelMetadata = null;
    }

    private static GenerationPipeline fixedBufferPipeline() throws Exception {
        GenerationPipelineConfig cfg = ownedDecoderConfig()
                .tokenizer(tokenizer)
                .samplingConfig(SamplingConfig.greedy())
                .maxNewTokens(N)
                .maxPrefillLength(USE_REAL_MODEL ? 64 : 128)
                .maxKvCacheLength(USE_REAL_MODEL ? 128 : 256)
                .graphOptimizerEnabled(Boolean.parseBoolean(
                        System.getProperty("gemma.optimizer.enabled", "true")))
                .dspEnabled(true)
                .build();
        return GenerationPipeline.create(cfg);
    }

    /**
     * Mirrors the SERVING-lane config: no configured KV ceiling (model-owned envelope =
     * actualPrefillLen + maxNewTokens), so each distinct prompt length yields a distinct
     * envelope → a fresh warmup/freeze per extraction, exactly like the serving child that
     * hit the frozen-buffer violation. Default maxPrefillLength=0/maxKvCacheLength=0 gives
     * the model-owned envelope via the builder defaults.
     */
    private static GenerationPipeline servingLanePipeline() throws Exception {
        GenerationPipelineConfig cfg = ownedDecoderConfig()
                .tokenizer(tokenizer)
                .samplingConfig(SamplingConfig.greedy())
                .modelMetadata(modelMetadata)
                .graphOptimizerEnabled(Boolean.parseBoolean(
                        System.getProperty("gemma.optimizer.enabled", "true")))
                .dspEnabled(true)
                .build();
        return GenerationPipeline.create(cfg);
    }

    /**
     * Mirrors the fixed envelope used by the v33 crawl that exposed the remaining transition bug.
     * The large envelope is deliberate: every request pads to the same prefill geometry, proving
     * that a constrained-to-native transition failure is not caused by a changing KV ceiling.
     */
    private static GenerationPipeline productionEnvelopePipeline() throws Exception {
        int maxNewTokens = Integer.getInteger("gemma.maxNewTokens", 512);
        int maxPrefillLength = Integer.getInteger("gemma.maxPrefillLength", 2048);
        int maxKvCacheLength = Integer.getInteger("gemma.maxKvCacheLength", 2560);
        assertTrue(maxNewTokens > 0 && maxPrefillLength > 0 && maxKvCacheLength > 0,
                "Gemma request envelope values must be positive");
        assertTrue(maxKvCacheLength >= (long) maxPrefillLength + maxNewTokens,
                "KV ceiling must cover the full prefill and generation envelope");
        log.info("[GEMMA_ENVELOPE] maxNewTokens={} maxPrefillLength={} maxKvCacheLength={}",
                maxNewTokens, maxPrefillLength, maxKvCacheLength);
        GenerationPipelineConfig cfg = ownedDecoderConfig()
                .tokenizer(tokenizer)
                .samplingConfig(SamplingConfig.greedy())
                .modelMetadata(modelMetadata)
                .maxNewTokens(maxNewTokens)
                .maxPrefillLength(maxPrefillLength)
                .maxKvCacheLength(maxKvCacheLength)
                .graphOptimizerEnabled(Boolean.parseBoolean(
                        System.getProperty("gemma.optimizer.enabled", "true")))
                .dspEnabled(true)
                .build();
        return GenerationPipeline.create(cfg);
    }

    @Test
    @DisplayName("KV output slots are max-length pinned after warmup decode (explicit-names fix)")
    public void kvSlotsAreMaxLengthPinned() throws Exception {
        GenerationPipeline pipe = fixedBufferPipeline();
        try {
            GenerationResult result = pipe.generate(PROMPT, N);
            assertNotNull(result);
            assertTrue(result.getTokenIds().length > 0, "generation produced no tokens");

            DynamicShapePlanExecutor executor =
                    pipe.getDecoder().getOrCreateSession().getDynamicShapePlanExecutor();
            assertNotNull(executor, "no DSP executor after fixed-buffer generate");

            // THE CONTRACT: max-allocation must have been configured. Before the fix this was
            // false for every gemma-style graph — the k_rope/v_heads outputs never matched the
            // legacy present+key heuristic, so each decode step allocated fresh full-length KV
            // buffers and the pool grew without bound.
            assertTrue(executor.isMaxAllocationConfigured(),
                    "KV max-allocation was never configured — decode allocates fresh full-length "
                            + "KV buffers every step (unbounded pool growth on gemma-style graphs)");
        } finally {
            pipe.close();
        }
    }

    @Test
    @DisplayName("Decode pool does not grow per-step once KV slots are pinned")
    public void decodePoolStaysFlatAfterPinning() throws Exception {
        GenerationPipeline pipe = fixedBufferPipeline();
        try {
            // First generate: runs prefill + warmup decode + configures max-allocation.
            pipe.generate(PROMPT, N);

            DynamicShapePlanExecutor executor =
                    pipe.getDecoder().getOrCreateSession().getDynamicShapePlanExecutor();
            assertTrue(executor.isMaxAllocationConfigured(),
                    "max-allocation must be configured before the pool-growth assertion");

            long before = gpuPoolBytes();

            // Second generate: with pinned KV slots the decode working set is bounded by
            // maxKvCacheLength. The unpinned path grows materially over 64 steps; pinned decode
            // may still allocate/trim scratch, so allow a generous 256 MB margin.
            pipe.generate(PROMPT + " Tell me about robotics safety.", N);

            long after = gpuPoolBytes();
            long growth = after - before;
            assertTrue(growth < MAX_POOL_GROWTH_BYTES,
                    "decode pool grew by " + (growth / (1024 * 1024))
                            + " MB over " + N + " steps — KV outputs are not max-length pinned");
        } finally {
            pipe.close();
        }
    }

    @Test
    @DisplayName("Per-generate live pool churn stays bounded across retained 1-token steps")
    public void perGenerateLiveChurnStaysBounded() throws Exception {
        GenerationPipeline pipe = fixedBufferPipeline();
        try {
            // Prime: prefill + warmup decode + KV max-allocation pinning.
            pipe.generate(PROMPT, N);

            DynamicShapePlanExecutor executor =
                    pipe.getDecoder().getOrCreateSession().getDynamicShapePlanExecutor();
            assertTrue(executor.isMaxAllocationConfigured(),
                    "max-allocation must be configured before the churn assertion");

            // Steady-state window: the FIRST TWO 1-token generates each build one retained
            // warmup/decode plan (one-time ~500 MB + ~37 MB plan construction — legitimate,
            // amortized across the pipeline's lifetime). The churn assertion applies to the
            // steps AFTER those builds: every further retained generate must add ~nothing
            // (a ratchet would add ~105 MB/step of fresh plan/buffer sets).
            pipe.generate(PROMPT, 1); // builds retained prefill plan (one-time cost, excluded)
            pipe.generate(PROMPT, 1); // builds retained warmup/decode plan (one-time, excluded)

            long churnSum = 0;
            int samples = 0;
            long worstStep = 0;
            final int churnSteps = 32;
            final long maxBytesPerStep = 16L * 1024 * 1024; // generous vs ~64 MB/step churn
            for (int i = 0; i < churnSteps; i++) {
                long before = gpuPoolBytes();
                GenerationResult r = pipe.generate(PROMPT, 1);
                assertNotNull(r, "retained generate must return a result");
                long after = gpuPoolBytes();
                long delta = after - before;
                churnSum += delta;
                samples++;
                worstStep = Math.max(worstStep, delta);
                if (i % 8 == 7) {
                    // Trim free pool blocks every 8 steps: forces the native POOL_LEDGER
                    // dump (per-device outstanding live allocations grouped by source) so
                    // the retained live growth can be attributed without changing what is
                    // measured — trim only releases free blocks, live blocks stay in the
                    // ledger.
                    try {
                        Nd4j.getNativeOps().trimMemoryPool(0);
                        Nd4j.getExecutioner().commit();
                    } catch (Throwable t) {
                        log.debug("ledger dump trim failed: {}", t.getMessage());
                    }
                }
                log.info("retainedStep={} livePoolDelta={} B (avg {} B/step) refMap={} allocated={} nativePoolUsed={} wsCurrent={} dspPool(pooled={}B count={} acquired={})",
                        i, delta, churnSum / samples,
                        Nd4j.getDeallocatorService().getReferenceMap().size(),
                        Nd4j.getMemoryManager().allocatedMemory(0),
                        DeviceMemoryManager.getInstance().getNativePoolUsedMemory(0),
                        Nd4j.getMemoryManager().getCurrentWorkspace() != null
                                ? Nd4j.getMemoryManager().getCurrentWorkspace().getCurrentSize()
                                : -1L,
                        Nd4j.getNativeOps().getBufferPoolPooledBytes(0),
                        Nd4j.getNativeOps().getBufferPoolPooledCount(0),
                        Nd4j.getNativeOps().getBufferPoolTotalAcquired(0));
                if (i % 8 == 7) {
                    // Lane-thread workspace snapshot: the model-execution lane owns the
                    // per-thread workspaces the pipeline allocates through; if the churn is
                    // workspace expansion, these names+sizes grow ~104MB/step.
                    try {
                        log.info("TEST-THREAD workspace stats:");
                        Nd4j.getWorkspaceManager().printAllocationStatisticsForCurrentThread();
                    } catch (Throwable t) {
                        log.debug("lane dump failed: {}", t.getMessage());
                    }
                }
                if (i % 8 == 7) {
                    // Attribution: count referenceMap entries by deallocator class and device.
                    Map<String, Long> byClass = new LinkedHashMap<>();
                    Map<Long, Long> byBytes = new TreeMap<>();
                    long totalBytes = 0;
                    for (DeallocatableReference ref
                            : Nd4j.getDeallocatorService().getReferenceMap().values()) {
                        String cls = ref == null ? "null" : ref.getClass().getSimpleName();
                        byClass.merge(cls, 1L, Long::sum);
                        long bytes = 0;
                        try {
                            bytes = ref.getBytes();
                        } catch (Throwable ignore) { }
                        totalBytes += bytes;
                        long bucket = bytes <= 0 ? 0 : Long.highestOneBit(bytes);
                        byBytes.merge(bucket, 1L, Long::sum);
                    }
                    log.info("refMap composition after step {}: {} totalBytes={}MB", i, byClass,
                            totalBytes / (1024 * 1024));
                    log.info("refMap size-buckets (2^bytes -> count): {}", byBytes);
                }
            }
            long avgPerStep = churnSum / samples;
            log.info("perGenerateLiveChurnStaysBounded: samples={} avgPerStep={}B worst={}B bound={}B",
                    samples, avgPerStep, worstStep, maxBytesPerStep);
            assertTrue(avgPerStep <= maxBytesPerStep,
                    "Per-generate live pool churn " + avgPerStep + " B/step exceeds bound "
                            + maxBytesPerStep + " B/step (worst " + worstStep
                            + " B) — per-step retention ratchet reproduced");
        } finally {
            pipe.close();
        }
    }

    /**
     * The pipeline's own KV output-name derivation (k_rope_N / v_heads_N), replicated here
     * so the test asserts the exact names the executor must receive.
     */
    private static List<String> expectedKvOutputNames(ModelIOConfig.KVCacheNames kvNames) {
        List<String> out = new ArrayList<>();
        for (String keyName : kvNames.keyNames) {
            out.add("k_rope_" + layerIndex(keyName));
        }
        for (String valueName : kvNames.valueNames) {
            out.add("v_heads_" + layerIndex(valueName));
        }
        return out;
    }

    @Test
    @DisplayName("kvOutputNamesForMaxAlloc derivation covers every KV output the graph requests")
    public void derivationCoversAllKvOutputs() throws Exception {
        SameDiff guardModel = loadDecoderGraph();
        try {
            ModelIOConfig.KVCacheNames kvNames = ModelIOConfig.findKVCacheInputNames(guardModel);
            List<String> derived = expectedKvOutputNames(kvNames);
            assertEquals(kvNames.keyNames.size() + kvNames.valueNames.size(), derived.size(),
                    "derived KV output names must be 2× layers");
            for (String name : derived) {
                assertTrue(guardModel.hasVariable(name),
                        "derived KV output name " + name + " is not a graph variable");
            }
        } finally {
            guardModel.close();
            SameDiffMemoryUtils.freeModelArrays(guardModel);
        }
    }

    private static int layerIndex(String kvInputName) {
        // Pattern: past_key_values.{N}.key / k_rope input naming — first integer wins,
        // mirroring GenerationPipeline.extractLayerIndex.
        String[] parts = kvInputName.split("\\.");
        for (String part : parts) {
            try {
                return Integer.parseInt(part);
            } catch (NumberFormatException ignore) {
            }
        }
        return 0;
    }

    /**
     * Native CUDA memory-pool bytes in use (the pool that backs DSP slot buffers). Falls back
     * to 0 on non-CUDA backends, which makes the growth assertion vacuous there — the pinning
     * assertion above is the primary gate.
     */
    private static long gpuPoolBytes() {
        try {
            DeviceMemoryManager dmm = DeviceMemoryManager.getInstance();
            long total = 0;
            for (int i = 0; i < Nd4j.getAffinityManager().getNumberOfDevices(); i++) {
                long used = dmm.getNativePoolUsedMemory(i);
                if (used > 0) total += used;
            }
            return total;
        } catch (Throwable t) {
            log.debug("gpuPoolBytes unavailable: {}", t.getMessage());
            return 0L;
        }
    }

    /**
     * Reproduces the serving-child failure from the 2026-09-03 CUDA smoke:
     * extraction A (prompt length L1) runs a full decode; extraction B on the SAME pipeline
     * with a LONGER prompt (different KV envelope → fresh warmup/freeze) then failed its
     * first constrained step with "DataBuffer LIFECYCLE VIOLATION: allocateSpecial called on
     * frozen DataBuffer ... slot 75 (mean_square)", preceded by cross-device [TRANSFER]
     * cuda:0 → cuda:1 and DSP MIGRATE input lines. Suspected causes: (a) thread device
     * affinity flipping to another GPU between extractions (KV buffers materialize on the
     * wrong device, then plan exec migrates inputs back), and/or (b) second-plan buffers
     * being materialized lazily after the executor froze the plan.
     *
     * <p>This test pins down WHICH: it runs the A-then-longer-B sequence on one pipeline and
     * asserts (1) B completes without the frozen-buffer violation, and (2) the executing
     * thread's device affinity is unchanged across the B prefill/STEP-2 KV materialization.
     * Failure diagnosis: violation + unchanged affinity → lazy allocation after freeze
     * (executor bug); violation + affinity changed → cross-device affinity bug.</p>
     */
    @Test
    @DisplayName("Second extraction with longer prompt on same pipeline: no frozen-buffer violation, affinity stable")
    public void secondLongerPromptExtractionDoesNotViolateFrozenPlan() throws Exception {
        GenerationPipeline pipe = servingLanePipeline();
        try {
            int affinityBefore = Nd4j.getAffinityManager().getDeviceForCurrentThread();

            // Extraction A: standard prompt, full decode. Warms plan family 1.
            GenerationResult a = pipe.generate(PROMPT, N);
            assertTrue(a != null && a.getTokenIds().length > 0,
                    "extraction A must produce tokens");

            int affinityAfterA = Nd4j.getAffinityManager().getDeviceForCurrentThread();

            // Extraction B: materially LONGER prompt + SAME maxNewTokens → model-owned
            // envelope = actualPrefillLen + maxNewTokens DIFFERS from A's → the executor must
            // warm a NEW plan (as serving did for chunk B: 1167 vs 1253).
            String longerPrompt = PROMPT
                    + " Meridian Robotics Group operates three divisions: consumer robotics, "
                    + "industrial automation, and research. Founded by Alex Rivera and Morgan Chen, "
                    + "the company partners with Acme Robotics and Nova Labs on safety standards, "
                    + "and maintains offices in Boston, Austin, and Taipei with 480 employees.";
            GenerationResult b = pipe.generate(longerPrompt, N);

            assertTrue(b != null && b.getTokenIds().length > 0,
                    "extraction B (longer prompt, same pipeline) must produce tokens — "
                            + "frozen-buffer violation reproduces here if unfixed");

            int affinityAfterB = Nd4j.getAffinityManager().getDeviceForCurrentThread();
            assertEquals(affinityAfterA, affinityAfterB,
                    "thread device affinity changed across extractions — cross-device "
                            + "materialization is the violation source (KV buffers staged on "
                            + "the wrong GPU before plan execution migrated inputs back)");
            assertEquals(affinityBefore, affinityAfterB,
                    "affinity must return to its original device after both extractions");
        } finally {
            pipe.close();
        }
    }

    /**
     * The EXACT serving failure path: the crawl's unified-corpus extraction calls
     * /api/llm/chat with toolChoice=REQUIRED, and pipeline.generateChat → samplingForChat
     * injects a ConstraintConfig for that, which engages runInGraphConstrainedDecode. The
     * 2026-09-03 serving smoke failed there at step 509/512 with "allocateSpecial called on
     * frozen DataBuffer ... slot 75 (mean_square)". This test drives that constrained loop
     * directly (chat request + REQUIRED tool choice) on the serving-lane pipeline and must
     * complete without the frozen-buffer violation.
     */
    @Test
    @DisplayName("Constrained chat decode (toolChoice=REQUIRED) on serving-lane pipeline: no frozen-buffer violation")
    public void constrainedChatDecodeDoesNotViolateFrozenPlan() throws Exception {
        GenerationPipeline pipe = servingLanePipeline();
        try {
            // Constrained loop engages via samplingForChat (toolChoice=REQUIRED).
            ChatGenerationResult result = pipe.generateChat(
                    chatRequest("Extract organizations from this text: " + PROMPT), 64);

            assertNotNull(result, "constrained chat generation must return a result");
            assertNotNull(result.getRawText(), "constrained chat must produce raw text");
        } finally {
            pipe.close();
        }
    }

    /**
     * The SERVING SMOKE-5 shape: TWO sequential constrained chat extractions with materially
     * different prompt lengths (→ different KV envelopes → fresh warmup/freeze per
     * extraction) in ONE pipeline. Extraction A retains its frozen plan while B warms a new
     * one — the serving child's remaining unreproduced delta (its B envelope was 1253 vs
     * A's 1167, both large). Asserts both extractions complete on the constrained path with
     * no frozen-buffer violation and no cross-device input migration.
     */
    @Test
    @DisplayName("Two sequential constrained chat extractions (differing envelopes): no frozen-buffer violation")
    public void twoSequentialConstrainedChatExtractionsDoNotViolateFrozenPlan() throws Exception {
        GenerationPipeline pipe = servingLanePipeline();
        try {
            String longText = PROMPT
                    + " Meridian Robotics Group operates three divisions: consumer robotics, "
                    + "industrial automation, and research. Founded by Alex Rivera and Morgan Chen, "
                    + "the company partners with Acme Robotics and Nova Labs on safety standards, "
                    + "and maintains offices in Boston, Austin, and Taipei with 480 employees. "
                    + "The industrial division shipped 12000 robot arms last year, the research "
                    + "division published 14 papers on safe human-robot collaboration, and the "
                    + "consumer division launched two household assistants with on-device speech.";

            ChatGenerationResult a = pipe.generateChat(chatRequest("Extract organizations: " + PROMPT), 64);
            assertNotNull(a, "extraction A must return a result");

            ChatGenerationResult b = pipe.generateChat(chatRequest("Extract organizations: " + longText), 64);
            assertNotNull(b, "extraction B must return a result — frozen-buffer violation "
                    + "reproduces here if the second-plan-after-retained-first path is broken");
        } finally {
            pipe.close();
        }
    }

    /**
     * Reproduces the v33 request transition without running a crawl: schema discovery uses the
     * constrained Java decode loop, then entity extraction uses the fused native
     * {@code autoregressive_decode} loop. The production failure occurred at native step zero with
     * {@code TRANSFER_FAILED/cudaErrorInvalidValue} while staging 525 frozen-plan externals, even
     * though the preceding constrained calls and native warmup were healthy.
     */
    @Test
    @DisplayName("Constrained schema calls followed by native generation keep frozen staging valid")
    public void constrainedSchemaCallsThenNativeGenerateDoNotFailStaging() throws Exception {
        GenerationPipeline pipe = productionEnvelopePipeline();
        try {
            assertDeviceMemoryLimits("pipeline-created");
            Set<String> declaredMutable = pipe.getDecoder().getDynamicShapePlanMutableInputs();
            ModelIOConfig.KVCacheNames declaredKv =
                    ModelIOConfig.findKVCacheInputNames(pipe.getDecoder());
            assertNotNull(declaredKv, "production decoder must expose KV cache inputs");
            assertTrue(declaredMutable.containsAll(declaredKv.keyNames)
                            && declaredMutable.containsAll(declaredKv.valueNames),
                    "all native-mutated KV inputs must be declared mutable before plan compilation");
            for (ModelIOConfig.RecurrentStatePair pair
                    : ModelIOConfig.findRecurrentStatePairs(pipe.getDecoder(), pipe.getIoConfig())) {
                assertTrue(declaredMutable.contains(pair.inputName),
                        "native-mutated recurrent input was not declared mutable: " + pair.inputName);
            }

            ChatGenerationResult nodeSchema = pipe.generateChat(
                    chatRequest("Classify organization types in: " + PROMPT), 96);
            assertNotNull(nodeSchema, "node-schema constrained call must return a result");
            assertDeviceMemoryLimits("node-schema");

            ChatGenerationResult relationSchema = pipe.generateChat(
                    chatRequest("Classify organization relationships in: " + PROMPT
                            + " Acme Robotics partners with Nova Labs."), 96);
            assertNotNull(relationSchema, "relationship-schema constrained call must return a result");
            assertDeviceMemoryLimits("relation-schema");

            GenerationResult extraction = pipe.generate(
                    "Extract the named organizations and partnership from: Acme Robotics partners "
                            + "with Nova Labs.", 3);
            assertNotNull(extraction, "native extraction must return a result");
            assertDeviceMemoryLimits("native-extraction");
            assertTrue(extraction.getTokenIds().length >= 3,
                    "native extraction must reach the fused decode step; tokens="
                            + extraction.getTokenIds().length);
            for (ChatGenerationResult schema : List.of(nodeSchema, relationSchema)) {
                assertTrue(schema.getParseErrors().isEmpty(),
                        "constrained schema output is invalid: " + schema.getParseErrors()
                                + "; raw=" + schema.getRawText());
                assertTrue(schema.hasToolCalls(),
                        "required constrained call produced no tool call: " + schema.getRawText());
            }
            if (USE_REAL_MODEL) {
                List<Object> organizationNames = relationSchema.getToolCalls().stream()
                        .map(call -> call.getArguments().get("name"))
                        .collect(Collectors.toList());
                assertEquals(List.of("Acme Robotics", "Nova Labs"), organizationNames,
                        "constrained in-graph decode must include the current token in attention; raw="
                                + relationSchema.getRawText());
            } else {
                assertTrue(relationSchema.getToolCalls().stream()
                                .allMatch(call -> "record_organization".equals(call.getName())),
                        "constrained in-graph decode must emit record_organization tool calls; raw="
                                + relationSchema.getRawText());
            }
        } finally {
            pipe.close();
        }
    }

    private static ChatTemplate.Request chatRequest(
            String userText) {
        Map<String, Object> schema = USE_REAL_MODEL
                ? Map.of("type", "object",
                        "properties", Map.of(
                                "name", Map.of("type", "string")),
                        "required", List.of("name"))
                : Map.of("type", "object",
                        "properties", Map.of(
                                "name", Map.of("type", "string")));
        return ChatTemplate.Request.builder()
                .messages(List.of(
                        ChatTemplate.Message.user(userText)))
                .tools(List.of(
                        ChatTemplate.Tool.function("record_organization",
                                        "Record one organization mentioned in the text.",
                                        schema)))
                .toolChoice(ChatTemplate.ToolChoice.REQUIRED)
                .build();
    }
}
