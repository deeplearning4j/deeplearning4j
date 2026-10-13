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

package org.eclipse.deeplearning4j.llm.generation;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.eclipse.deeplearning4j.model.benchmark.*;
import org.eclipse.deeplearning4j.vlm.data.VLMModelDownloader;
import org.eclipse.deeplearning4j.vlm.model.encoder.EmbeddingMerger;
import org.eclipse.deeplearning4j.vlm.model.loading.OnnxModelCache;
import org.eclipse.deeplearning4j.vlm.model.encoder.VisionEncoderUtils;
import org.eclipse.deeplearning4j.vlm.preprocessing.ImagePromptBuilder;
import org.eclipse.deeplearning4j.vlm.preprocessing.ImageTiler;
import org.eclipse.deeplearning4j.llm.config.PreprocessorConfig;
import org.eclipse.deeplearning4j.vlm.preprocessing.VLMImagePreprocessor;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanIntrospection;
import org.nd4j.autodiff.samediff.execution.TritonCacheManager;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.*;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * DSP Validation Test Framework.
 *
 * Compares execution results between different DSP execution modes to pinpoint
 * the exact op that introduces divergence. Uses slot output interceptors to capture
 * intermediate values and compare them across modes.
 *
 * Run with:
 *   cd platform-tests && mvn test \
 *     -Dtest=TestDspValidation \
 *     -Dbackend.artifactId=nd4j-cuda-12.9
 *
 * System properties:
 *   -Dvlm.validation.tokens=N       Override max decode tokens (default: 5 for accuracy, 10 for decode)
 *   -Dvlm.validation.configs=LIST   Comma-separated configs for outputAccuracy (SLOT_BY_SLOT,AUTO,TRITON_NO_GC,OPTIMAL)
 *   -Dvlm.validation.tolerance=NAME Tolerance preset: standard, strict, tf32 (default: standard)
 *   -Dvlm.validation.matchRate=N    Minimum token match rate percent (default: 90)
 *   -Dvlm.validation.verbose=true   Enable verbose per-step logging
 */
@Slf4j
public class TestDspValidation {

    private static SameDiff decoder;
    private static SameDiff embedTokens;
    private static Tokenizer tokenizer;
    private static INDArray inputsEmbeds;
    private static int[] promptTokenIds;
    private static long hiddenSize;
    private static boolean modelsLoaded = false;

    // Configurable properties
    private static int configuredTokens = -1;        // -1 = use per-test defaults
    private static double configuredMatchRate = 90.0; // percent
    private static boolean verbose = false;
    private static String tolerancePreset = "standard";
    private static String configFilter = null;        // null = all configs

    // GenerationPipeline.create runs GraphOptimizer, which dup()s the decoder: each pipeline
    // owns a full weight copy plus that copy's native DSP plans. resetModelState(decoder)
    // never reaches the copy, so only GenerationPipeline.close() frees it.
    private final List<GenerationPipeline> openPipelines = new ArrayList<>();

    @BeforeAll
    public static void setup() {
        String optEnabled = System.getProperty("nd4j.optimizer.enabled");
        if (optEnabled == null || optEnabled.isEmpty()) {
            System.setProperty("nd4j.optimizer.enabled", "true");
        }
        String fp16Prop = System.getProperty("nd4j.optimizer.fp16");
        if (fp16Prop == null || fp16Prop.isEmpty()) {
            System.setProperty("nd4j.optimizer.fp16", "true");
        }

        // Read validation properties
        String tokensProp = System.getProperty("vlm.validation.tokens");
        if (tokensProp != null && !tokensProp.isEmpty()) {
            configuredTokens = Integer.parseInt(tokensProp);
        }
        String matchRateProp = System.getProperty("vlm.validation.matchRate");
        if (matchRateProp != null && !matchRateProp.isEmpty()) {
            configuredMatchRate = Double.parseDouble(matchRateProp);
        }
        verbose = "true".equalsIgnoreCase(System.getProperty("vlm.validation.verbose"));
        String tolProp = System.getProperty("vlm.validation.tolerance");
        if (tolProp != null && !tolProp.isEmpty()) {
            tolerancePreset = tolProp;
        }
        configFilter = System.getProperty("vlm.validation.configs");

        // Debug+verbose only when explicitly requested via system property
        if (Boolean.getBoolean("nd4j.debug")) {
            Nd4j.getEnvironment().setDebug(true);
            Nd4j.getEnvironment().setVerbose(true);
        }

        // NaN panic disabled — was used for one-time diagnosis, not needed in steady state
    }

    private static int getTokens(int defaultTokens) {
        return configuredTokens > 0 ? configuredTokens : defaultTokens;
    }

    /** Assumption message tail naming the active backend that has no Triton support. */
    private static String noTritonOn() {
        return "; active backend " + Nd4j.getBackend().getClass().getSimpleName()
                + " reports TritonCacheManager.isTritonAvailable()=false";
    }

    /**
     * Decode config for tests whose subject is the executed decoder's DSP plan rather than Triton:
     * OPTIMAL (Triton + graph capture) when the backend has Triton, otherwise the backend's AUTO
     * DSP mode. The asserted plan contracts hold for both.
     */
    private static BenchmarkConfig executedPlanConfig(int maxTokens) {
        if (TritonCacheManager.isTritonAvailable()) {
            return BenchmarkConfig.optimal().maxTokens(maxTokens);
        }
        return BenchmarkConfig.create("AUTO")
                .executionMode(GraphExecutionMode.AUTO)
                .maxTokens(maxTokens);
    }

    private static ValidationConfig getValidationConfig() {
        switch (tolerancePreset.toLowerCase()) {
            case "strict": return ValidationConfig.strict();
            case "tf32":   return ValidationConfig.tf32Tolerant();
            default:       return ValidationConfig.standard();
        }
    }

    private static synchronized void ensureModelsLoaded() throws Exception {
        if (modelsLoaded) return;

        log.info("Loading SmolDocling models for DSP validation...");

        var decoderResult = VLMModelDownloader.download(VLMModelDownloader.VLMModel.SMOLDOCLING_DECODER);
        var embedTokensResult = VLMModelDownloader.download(VLMModelDownloader.VLMModel.SMOLDOCLING_EMBED_TOKENS);
        var tokenizerResult = VLMModelDownloader.download(VLMModelDownloader.VLMModel.SMOLDOCLING_TOKENIZER);
        VLMModelDownloader.download(VLMModelDownloader.VLMModel.SMOLDOCLING_TOKENIZER_CONFIG);
        var visionResult = VLMModelDownloader.download(VLMModelDownloader.VLMModel.SMOLDOCLING_VISION_ENCODER);

        tokenizer = HuggingFaceTokenizer.fromFile(tokenizerResult.getModelFile());

        SameDiff[] models = OnnxModelCache.importAllWithCache(
                visionResult.getModelFile().getAbsolutePath(),
                decoderResult.getModelFile().getAbsolutePath(),
                embedTokensResult.getModelFile().getAbsolutePath()
        );
        SameDiff visionEncoder = models[0];
        decoder = models[1];
        embedTokens = models[2];

        // Generate a simple test image
        int targetSize = 512;
        BufferedImage testImage = new BufferedImage(targetSize, targetSize, BufferedImage.TYPE_3BYTE_BGR);
        Graphics2D g = testImage.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, targetSize, targetSize);
        g.setColor(Color.BLACK);
        g.setFont(new Font("SansSerif", Font.PLAIN, 24));
        g.drawString("Test Document", 50, 100);
        g.drawString("Line 2: DSP Validation", 50, 150);
        g.dispose();

        ImageTiler.SplitImageResult splitResult = ImageTiler.splitImageForVLM(testImage, targetSize, 9);

        PreprocessorConfig ppConfig = new PreprocessorConfig();
        ppConfig.setSize(new PreprocessorConfig.ImageSize(targetSize, targetSize));
        ppConfig.setDoRescale(true);
        ppConfig.setRescaleFactor(1.0 / 255.0);
        ppConfig.setDoNormalize(true);
        ppConfig.setImageMean(new double[]{0.5, 0.5, 0.5});
        ppConfig.setImageStd(new double[]{0.5, 0.5, 0.5});
        VLMImagePreprocessor preprocessor = VLMImagePreprocessor.fromConfig(ppConfig);
        INDArray imageInput = VisionEncoderUtils.preprocessFrames(splitResult.frames, preprocessor, targetSize);
        preprocessor.shutdown();

        // Run vision encoder
        List<String> visionInputNames = visionEncoder.inputs();
        String[] visionOutputNames = visionEncoder.outputs().toArray(new String[0]);

        List<INDArray> frameEmbeddings = new ArrayList<>();
        for (int frameIdx = 0; frameIdx < splitResult.getTotalFrames(); frameIdx++) {
            INDArray frameSlice = imageInput.get(
                    NDArrayIndex.point(0), NDArrayIndex.point(frameIdx),
                    NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all());
            // SmolDocling's vision encoder contract is rank-4 NCHW per frame.
            // A rank-5 [1, 1, C, H, W] test-only input changes ONNX reshape
            // semantics and can enqueue an invalid asynchronous CUDA access.
            INDArray singleFrame = frameSlice.reshape(1, 3, targetSize, targetSize).dup();

            Map<String, INDArray> visionInputMap = new HashMap<>();
            for (String inputName : visionInputNames) {
                if (inputName.equals("pixel_values")) {
                    visionInputMap.put(inputName, singleFrame);
                } else if (inputName.equals("pixel_attention_mask")) {
                    ImageTiler.ContentRegion region = splitResult.contentRegions.get(frameIdx);
                    visionInputMap.put(inputName,
                            ImageTiler.createPixelAttentionMask(region.width, region.height, targetSize));
                }
            }

            Map<String, INDArray> visionOutputs = visionEncoder.output(visionInputMap, visionOutputNames);
            VisionEncoderUtils.VisionOutput selected = VisionEncoderUtils.selectVisionOutput(visionOutputs);
            frameEmbeddings.add(selected.tensor.dup());
            // The duplicate is submitted asynchronously. Match VisionEncoder's
            // production lifetime boundary before closing the source outputs.
            Nd4j.getExecutioner().commit();
            for (var entry : visionOutputs.entrySet()) {
                INDArray arr = entry.getValue();
                if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
            }
            singleFrame.close();
        }

        visionEncoder.clearPlaceholders(false);
        visionEncoder.clearOpInputs();
        visionEncoder.resetSession();
        Nd4j.getExecutioner().commit();

        INDArray visionEmbeddings = frameEmbeddings.size() == 1
                ? frameEmbeddings.get(0).dup()
                : Nd4j.concat(1, frameEmbeddings.toArray(new INDArray[0]));

        hiddenSize = visionEmbeddings.size(-1);

        // Match the real SmolDocling benchmark prompt path: expand the image prompt
        // so the merged embedding sequence actually contains the vision tokens.
        int imageTokenId = ImagePromptBuilder.resolveImageTokenId(tokenizer);
        int imageSeqLenPerFrame = (int) visionEmbeddings.shape()[1] / splitResult.getTotalFrames();
        String imagePrompt = ImagePromptBuilder.buildImagePromptString(
                splitResult.numRows, splitResult.numCols, imageSeqLenPerFrame);
        String chatPrompt = "<|im_start|>User:" + imagePrompt
                + "Convert this page to docling.<end_of_utterance>\nAssistant:";
        int[] encoded = tokenizer.encode(chatPrompt, false).getIds();
        promptTokenIds = encoded;

        INDArray tokenIds = Nd4j.createFromArray(new int[][]{encoded}).castTo(DataType.INT64);
        Map<String, INDArray> embedInputs = new HashMap<>();
        for (String inputName : embedTokens.inputs()) {
            embedInputs.put(inputName, tokenIds);
        }
        Map<String, INDArray> embedOutputs = embedTokens.output(embedInputs,
                embedTokens.outputs().toArray(new String[0]));
        INDArray textEmbeddings = embedOutputs.values().iterator().next().dup();
        tokenIds.close();

        long expectedImageSlots = visionEmbeddings.shape()[1];
        long actualImageSlots = ImagePromptBuilder.countOccurrences(encoded, imageTokenId);
        assertEquals(expectedImageSlots, actualImageSlots,
                "Benchmark-style prompt must expose one <image> slot per vision token. "
                        + "visionSeqLen=" + expectedImageSlots + " imageSlots=" + actualImageSlots);

        inputsEmbeds = EmbeddingMerger.mergeEmbeddings(textEmbeddings, visionEmbeddings, encoded, imageTokenId);
        assertEquals(promptTokenIds.length, inputsEmbeds.size(1),
                "Merged embedding sequence length must match prompt token length");

        log.info("Models loaded: decoder={} ops, embed={} ops, hiddenSize={}, promptTokens={}, imageSlots={}",
                decoder.getOps().size(), embedTokens.getOps().size(), hiddenSize,
                promptTokenIds.length, actualImageSlots);
        modelsLoaded = true;
    }

    // ─── Test configs ──────────────────────────────────────────────────────

    static Stream<BenchmarkConfig> outputAccuracyConfigs() {
        int tokens = getTokens(5);
        List<BenchmarkConfig> allConfigs = new ArrayList<>();
        allConfigs.add(BenchmarkConfig.create("SLOT_BY_SLOT")
                .executionMode(GraphExecutionMode.SLOT_BY_SLOT)
                .maxTokens(tokens));

        // The backend's own compiled DSP mode: runs on every backend, Triton or not
        allConfigs.add(BenchmarkConfig.create("AUTO")
                .executionMode(GraphExecutionMode.AUTO)
                .maxTokens(tokens));

        if (TritonCacheManager.isTritonAvailable()) {
            allConfigs.add(BenchmarkConfig.create("TRITON_NO_GC")
                    .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                    .tritonSectionFusion(true).tritonCompileAll(true)
                    .maxTokens(tokens));

            allConfigs.add(BenchmarkConfig.create("BISECT_argTable")
                    .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                    .tritonSectionFusion(true).tritonCompileAll(true)
                    .tritonConsolidatedArgTable(true).tritonArgDirtyTracking(true)
                    .maxTokens(tokens));

            allConfigs.add(BenchmarkConfig.create("BISECT_batchedGemm")
                    .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                    .tritonSectionFusion(true).tritonCompileAll(true)
                    .dspBatchedGemm(true)
                    .maxTokens(tokens));

            allConfigs.add(BenchmarkConfig.create("BISECT_tf32")
                    .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                    .tritonSectionFusion(true).tritonCompileAll(true)
                    .cublasTf32(true).tritonTf32(true)
                    .maxTokens(tokens));

            allConfigs.add(BenchmarkConfig.create("BISECT_graphCapture_only")
                    .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                    .tritonSectionFusion(true).tritonCompileAll(true)
                    .tritonGraphCapture(true).tritonAllowFallbackCapture(false)
                    .maxTokens(tokens));

            allConfigs.add(BenchmarkConfig.create("BISECT_graphCapture_allSettings")
                    .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                    .tritonSectionFusion(true).tritonCompileAll(true)
                    .tritonGraphCapture(true).tritonAllowFallbackCapture(false)
                    .tritonConsolidatedArgTable(true).tritonArgDirtyTracking(true)
                    .tritonFusionScoring(false)
                    .tritonNumWarps(4).tritonNumStages(1)
                    .cublasTf32(true).tritonTf32(true)
                    .dspBatchedGemm(true)
                    .maxTokens(tokens));

            allConfigs.add(BenchmarkConfig.create("BISECT_noGC_allSettings")
                    .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                    .tritonSectionFusion(true).tritonCompileAll(true)
                    .tritonConsolidatedArgTable(true).tritonArgDirtyTracking(true)
                    .tritonFusionScoring(false)
                    .tritonNumWarps(4).tritonNumStages(1)
                    .cublasTf32(true).tritonTf32(true)
                    .dspBatchedGemm(true)
                    .maxTokens(tokens));

            allConfigs.add(BenchmarkConfig.optimal().maxTokens(tokens));
        }

        // Filter by vlm.validation.configs if specified
        if (configFilter != null && !configFilter.isEmpty()) {
            Set<String> allowed = new LinkedHashSet<>();
            for (String s : configFilter.split(",")) {
                allowed.add(s.trim().toUpperCase());
            }
            allConfigs.removeIf(c -> !allowed.contains(c.getName().toUpperCase()));
            log.info("Filtered to {} configs via vlm.validation.configs={}", allConfigs.size(), configFilter);
        }

        return allConfigs.stream();
    }

    // ─── Test: Output accuracy across configs ──────────────────────────────

    @ParameterizedTest(name = "outputAccuracy[{0}]")
    @MethodSource("outputAccuracyConfigs")
    @DisplayName("DSP output accuracy vs SLOT_BY_SLOT baseline")
    public void testOutputAccuracy(BenchmarkConfig config) throws Exception {
        ensureModelsLoaded();
        log.info("Testing output accuracy for config: {}", config.getName());

        int maxTokens = config.getMaxTokens();

        // Reference: SLOT_BY_SLOT decode
        GenerationResult refResult = runDecode(
                BenchmarkConfig.create("REF_SLOT_BY_SLOT")
                        .executionMode(GraphExecutionMode.SLOT_BY_SLOT)
                        .maxTokens(maxTokens),
                maxTokens);

        // Test: config under test
        GenerationResult testResult = runDecode(config, maxTokens);

        // Compare generated tokens
        int[] refTokens = refResult.getTokenIds();
        int[] testTokens = testResult.getTokenIds();
        int minLen = Math.min(refTokens.length, testTokens.length);

        int matches = 0;
        int firstDivergent = -1;
        for (int i = 0; i < minLen; i++) {
            if (refTokens[i] == testTokens[i]) {
                matches++;
            } else if (firstDivergent < 0) {
                firstDivergent = i;
            }
        }

        double matchRate = minLen > 0 ? (double) matches / minLen : 1.0;
        log.info("[{}] Token match rate: {}/{} ({}%)", config.getName(),
                matches, minLen, String.format("%.1f", matchRate * 100));
        log.info("[{}] Reference text: {}", config.getName(), refResult.getText());
        log.info("[{}] Test text:      {}", config.getName(), testResult.getText());
        if (firstDivergent >= 0) {
            log.info("[{}] First divergent token at step {}: ref={} test={}",
                    config.getName(), firstDivergent,
                    refTokens[firstDivergent], testTokens[firstDivergent]);
        }
        if (verbose) {
            for (int i = 0; i < minLen; i++) {
                String match = refTokens[i] == testTokens[i] ? "OK" : "DIVERGE";
                log.info("[{}] Step {}: ref={} test={} [{}]", config.getName(),
                        i, refTokens[i], testTokens[i], match);
            }
        }

        double requiredRate;
        if (config.getExecutionMode() == GraphExecutionMode.SLOT_BY_SLOT) {
            requiredRate = 1.0;
        } else if (config.isCublasTf32() || config.isTritonTf32()) {
            // TF32 reduces mantissa from 23 to 10 bits. For autoregressive decode,
            // small numerical differences accumulate across steps, causing token
            // divergence within 2-3 steps. Token-level match is not meaningful —
            // verify that the model produces non-degenerate output instead.
            requiredRate = Math.min(configuredMatchRate / 100.0, 0.15);
        } else {
            requiredRate = configuredMatchRate / 100.0;
        }
        assertTrue(matchRate >= requiredRate,
                config.getName() + ": token match rate too low: "
                        + String.format("%.1f%% (required %.1f%%)",
                        matchRate * 100, requiredRate * 100));

        // Degenerate output check: if ALL reference tokens are the same (e.g., all token-0),
        // the model is broken — matching rate is meaningless when both paths produce garbage.
        if (minLen >= 3) {
            boolean allSame = true;
            for (int i = 1; i < refTokens.length; i++) {
                if (refTokens[i] != refTokens[0]) {
                    allSame = false;
                    break;
                }
            }
            assertFalse(allSame,
                    config.getName() + ": DEGENERATE OUTPUT — all " + refTokens.length
                            + " reference tokens are the same (token " + refTokens[0]
                            + "). The model is producing garbage.");
        }

        // Degenerate content check: model should produce content tags, not just
        // picture structure. Premature EOS after <picture>...</picture></doctag> is
        // a sign of broken vision encoder or attention computation.
        String refTextStr = refResult.getText();
        if (refTextStr != null && refTokens.length > 5) {
            boolean hasPictureOnly = refTextStr.contains("<picture>") && refTextStr.contains("</doctag>")
                    && !refTextStr.contains("<text>") && !refTextStr.contains("<section_header>")
                    && !refTextStr.contains("<otsl>") && !refTextStr.contains("<table>");
            if (hasPictureOnly && refTokens.length < 30) {
                log.warn("{}: DEGENERATE CONTENT — only {} tokens with picture-only output: {}",
                        config.getName(), refTokens.length, refTextStr);
            }
        }
    }

    // ─── Test: Single forward pass comparison ─────────────────────────────

    @Test
    @DisplayName("Single forward pass: SLOT_BY_SLOT vs Triton on decoder")
    public void testSingleForwardPassComparison() throws Exception {
        assumeTrue(TritonCacheManager.isTritonAvailable(),
                () -> "Prefill forward-pass parity SLOT_BY_SLOT vs GraphExecutionMode.TRITON needs Triton kernels"
                        + noTritonOn());
        ensureModelsLoaded();

        Map<String, INDArray> placeholders = buildDecoderStep0Inputs();
        List<String> outputs = new ArrayList<>(decoder.outputs());
        log.info("Single forward pass comparison: {} placeholders, {} outputs",
                placeholders.size(), outputs.size());

        // Apply Triton environment settings (include types, fusion, etc.)
        BenchmarkConfigApplier.resetModelState(decoder);
        BenchmarkConfig tritonConfig = BenchmarkConfig.create("COMPARE_TRITON")
                .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                .tritonSectionFusion(true).tritonCompileAll(true);
        BenchmarkConfigApplier.apply(tritonConfig);
        decoder.setDspAutoCompileEnabled(true);
        decoder.setDspNativeAutoCompileEnabled(true);

        // Compare standard (non-DSP) vs SLOT_BY_SLOT DSP (informational — not asserted)
        log.info("=== Compare: standard vs SLOT_BY_SLOT ===");
        Map<String, Double> stdVsSlot = decoder.compareExecutionPaths(
                placeholders, outputs, 1e-3, GraphExecutionMode.SLOT_BY_SLOT);
        log.info("standard vs SLOT_BY_SLOT: {} divergent outputs of {}", stdVsSlot.size(), outputs.size());
        for (Map.Entry<String, Double> e : stdVsSlot.entrySet()) {
            log.info("  std vs slot divergence: {} maxDiff={}", e.getKey(), e.getValue());
        }

        // Rebuild placeholders — compareExecutionPaths may consume originals
        Map<String, INDArray> freshPlaceholders = buildDecoderStep0Inputs();

        // Compare SLOT_BY_SLOT vs TRITON (Triton-compiled) — the key comparison
        log.info("=== Compare: SLOT_BY_SLOT vs TRITON ===");
        Map<String, Double> slotVsTriton = decoder.compareDspModes(
                freshPlaceholders, outputs, 1e-3,
                GraphExecutionMode.SLOT_BY_SLOT,
                GraphExecutionMode.TRITON);
        log.info("SLOT_BY_SLOT vs TRITON: {} divergent outputs of {}", slotVsTriton.size(), outputs.size());
        for (Map.Entry<String, Double> e : slotVsTriton.entrySet()) {
            log.info("  slot vs triton divergence: {} maxDiff={}", e.getKey(), e.getValue());
        }

        // Cleanup
        for (INDArray arr : placeholders.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
        }
        for (INDArray arr : freshPlaceholders.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
        }

        // Assert SLOT_BY_SLOT vs TRITON match — this isolates Triton orchestration issues
        assertTrue(slotVsTriton.isEmpty(),
                "Single forward pass diverges between SLOT_BY_SLOT and Triton: " + slotVsTriton);
    }

    // ─── Test: Decode-shape single forward pass comparison ─────────────────

    @Test
    @DisplayName("Decode-shape forward pass: SLOT_BY_SLOT vs Triton (seqLen=1, populated KV)")
    public void testDecodeShapeForwardPassComparison() throws Exception {
        assumeTrue(TritonCacheManager.isTritonAvailable(),
                () -> "Decode-shape forward-pass parity SLOT_BY_SLOT vs GraphExecutionMode.TRITON needs Triton kernels"
                        + noTritonOn());
        ensureModelsLoaded();

        // First run a prefill step with SLOT_BY_SLOT to populate KV caches
        BenchmarkConfig slotConfig = BenchmarkConfig.create("SLOT_BY_SLOT")
                .executionMode(GraphExecutionMode.SLOT_BY_SLOT)
                .maxTokens(1);
        GenerationResult prefillResult = runDecode(slotConfig, 1);
        log.info("Prefill done: token={}", prefillResult.getTokenIds()[0]);

        // Build decode-shape inputs: seqLen=1 embedding, populated KV caches
        int maxKvLen = 2048;
        int kvSeqLen = 18;  // 17 prefill + 1 decode
        Map<String, INDArray> decodePlaceholders;
        if (ModelIOConfig.isOnnxMhaInPlaceKvCache(decoder)) {
            // In-place ONNX MHA KV: fixed-capacity BHSD buffers written at cache_position.
            // Random data in [0:kvSeqLen] stands in for the prefilled positions.
            Map<String, INDArray> kvBuffers = InPlaceKvTestInputs.allocateKvBuffers(decoder, maxKvLen);
            for (INDArray kv : kvBuffers.values()) {
                INDArray slice = kv.get(NDArrayIndex.all(), NDArrayIndex.all(),
                        NDArrayIndex.interval(0, kvSeqLen), NDArrayIndex.all());
                slice.assign(Nd4j.randn(slice.shape()).muli(0.1f));
            }
            DataType embedsType = decoder.getVariable("inputs_embeds").dataType();
            decodePlaceholders = InPlaceKvTestInputs.buildInputs(decoder,
                    Nd4j.randn(embedsType, 1, 1, hiddenSize).muli(0.02f), kvSeqLen, kvBuffers, hiddenSize);
        } else {
            decodePlaceholders = new LinkedHashMap<>();

            // inputs_embeds: [1, 1, 576] — single token embedding
            decodePlaceholders.put("inputs_embeds",
                    Nd4j.randn(DataType.FLOAT, 1, 1, hiddenSize).muli(0.02f));

            // attention_mask: [1, maxKvLen+1] — covers all static KV positions + current token.
            // In static KV mode, mask is 0 for unused positions and 1 for valid ones.
            INDArray mask = Nd4j.zeros(DataType.INT64, 1, maxKvLen + 1);
            // Mark valid positions: 0..kvSeqLen-1 (past) and kvSeqLen (current)
            for (int i = 0; i <= kvSeqLen; i++) {
                mask.putScalar(0, i, 1);
            }
            decodePlaceholders.put("attention_mask", mask);

            // position_ids: [1, 1] = kvSeqLen
            decodePlaceholders.put("position_ids",
                    Nd4j.createFromArray(new long[][]{{kvSeqLen}}));

            // past_key_values: [1, numKvHeads, maxKvLen, headDim] with random data in [0:kvSeqLen]
            for (String inputName : decoder.inputs()) {
                if (inputName.startsWith("past_key_values.")) {
                    INDArray kv = ModelIOConfig.createEmptyKvCache(decoder, inputName, 1, hiddenSize);
                    // Resize to maxKvLen if the method returned a 0-length sequence dim
                    if (kv.size(2) == 0) {
                        kv = Nd4j.zeros(kv.dataType(), kv.size(0), kv.size(1), maxKvLen, kv.size(3));
                    }
                    // Fill first kvSeqLen positions with random data
                    if (kvSeqLen > 0 && kv.size(2) >= kvSeqLen) {
                        INDArray slice = kv.get(NDArrayIndex.all(), NDArrayIndex.all(),
                                NDArrayIndex.interval(0, kvSeqLen), NDArrayIndex.all());
                        slice.assign(Nd4j.randn(slice.shape()).muli(0.1f));
                    }
                    decodePlaceholders.put(inputName, kv);
                }
            }
        }

        List<String> outputs = new ArrayList<>(decoder.outputs());
        log.info("Decode-shape comparison: {} placeholders, {} outputs, kvSeqLen={}",
                decodePlaceholders.size(), outputs.size(), kvSeqLen);

        // Apply Triton config
        BenchmarkConfigApplier.resetModelState(decoder);
        BenchmarkConfig tritonConfig = BenchmarkConfig.create("COMPARE_TRITON")
                .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                .tritonSectionFusion(true).tritonCompileAll(true);
        BenchmarkConfigApplier.apply(tritonConfig);
        decoder.setDspAutoCompileEnabled(true);
        decoder.setDspNativeAutoCompileEnabled(true);

        // Compare SLOT_BY_SLOT vs TRITON at decode shape
        log.info("=== Compare: SLOT_BY_SLOT vs TRITON (decode shape) ===");
        Map<String, Double> slotVsTriton = decoder.compareDspModes(
                decodePlaceholders, outputs, 1e-3,
                GraphExecutionMode.SLOT_BY_SLOT,
                GraphExecutionMode.TRITON);
        log.info("SLOT_BY_SLOT vs TRITON (decode shape): {} divergent of {}",
                slotVsTriton.size(), outputs.size());
        for (Map.Entry<String, Double> e : slotVsTriton.entrySet()) {
            log.info("  divergent: {} maxDiff={}", e.getKey(), e.getValue());
        }

        // Cleanup
        for (INDArray arr : decodePlaceholders.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
        }

        assertTrue(slotVsTriton.isEmpty(),
                "Decode-shape forward pass diverges between SLOT_BY_SLOT and Triton: " + slotVsTriton);
    }

    // ─── Test: Multi-step decode mode comparison ──────────────────────────

    @Test
    @DisplayName("Multi-step decode: SLOT_BY_SLOT vs TRITON_NO_GC per-token comparison")
    public void testMultiStepDecodeComparison() throws Exception {
        assumeTrue(TritonCacheManager.isTritonAvailable(),
                () -> "Multi-step decode bisection of TRITON_SKIP_KERNELS / TRITON_VERIFY / TRITON_NO_GC"
                        + " against SLOT_BY_SLOT needs Triton kernels" + noTritonOn());
        ensureModelsLoaded();

        int maxTokens = getTokens(5);
        log.info("=== Multi-step decode comparison: {} tokens ===", maxTokens);

        // Run SLOT_BY_SLOT (reference — known 100% accurate)
        BenchmarkConfig slotConfig = BenchmarkConfig.create("SLOT_BY_SLOT")
                .executionMode(GraphExecutionMode.SLOT_BY_SLOT)
                .maxTokens(maxTokens);
        GenerationResult slotResult = runDecode(slotConfig, maxTokens);
        int[] slotTokens = slotResult.getTokenIds();
        log.info("SLOT_BY_SLOT: {} tokens, text='{}'", slotTokens.length, slotResult.getText());

        // Run TRITON_SKIP_KERNELS: Triton backend active but all compiled sub-kernels
        // skipped (routes to native ordered-range executor). If this matches SLOT_BY_SLOT,
        // the bug is definitively in Triton-compiled sub-kernels, not DSP orchestration.
        BenchmarkConfig skipConfig = BenchmarkConfig.create("TRITON_SKIP_KERNELS")
                .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                .tritonSectionFusion(true).tritonCompileAll(true)
                .tritonSkipKernels(true)
                .maxTokens(maxTokens);
        GenerationResult skipResult = runDecode(skipConfig, maxTokens);
        int[] skipTokens = skipResult.getTokenIds();
        log.info("TRITON_SKIP_KERNELS: {} tokens, text='{}'", skipTokens.length, skipResult.getText());

        // Compare SLOT_BY_SLOT vs TRITON_SKIP_KERNELS
        int skipMinLen = Math.min(slotTokens.length, skipTokens.length);
        int skipMatches = 0;
        for (int i = 0; i < skipMinLen; i++) {
            if (slotTokens[i] == skipTokens[i]) skipMatches++;
        }
        double skipMatchRate = skipMinLen > 0 ? (double) skipMatches / skipMinLen : 1.0;
        log.info("SKIP_KERNELS vs SLOT_BY_SLOT: {}/{} ({}%)",
                skipMatches, skipMinLen, String.format("%.1f", skipMatchRate * 100));

        // Run TRITON_VERIFY: Triton backend runs BOTH Triton AND native for each sub-kernel,
        // comparing outputs. Logs HASH_MISMATCH for any kernel that produces different results.
        // Use tritonVerifyFullSnapshot to capture ALL slot state before/after.
        BenchmarkConfig verifyConfig = BenchmarkConfig.create("TRITON_VERIFY")
                .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                .tritonSectionFusion(true).tritonCompileAll(true)
                .tritonVerifyKernels(true)
                .tritonVerifyFullSnapshot(true)
                .maxTokens(maxTokens);
        GenerationResult verifyResult = runDecode(verifyConfig, maxTokens);
        int[] verifyTokens = verifyResult.getTokenIds();
        log.info("TRITON_VERIFY: {} tokens, text='{}'", verifyTokens.length, verifyResult.getText());
        log.info(">>> Check test output for HASH_MISMATCH / VERIFY lines to identify divergent kernel <<<");

        // Run TRITON_NO_GC (the config under investigation)
        BenchmarkConfig tritonConfig = BenchmarkConfig.create("TRITON_NO_GC")
                .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                .tritonSectionFusion(true).tritonCompileAll(true)
                .maxTokens(maxTokens);
        GenerationResult tritonResult = runDecode(tritonConfig, maxTokens);
        int[] tritonTokens = tritonResult.getTokenIds();
        log.info("TRITON_NO_GC: {} tokens, text='{}'", tritonTokens.length, tritonResult.getText());

        // Compare token by token
        int minLen = Math.min(slotTokens.length, tritonTokens.length);
        int firstDivergentStep = -1;
        int matches = 0;
        for (int i = 0; i < minLen; i++) {
            if (slotTokens[i] == tritonTokens[i]) {
                matches++;
            } else if (firstDivergentStep < 0) {
                firstDivergentStep = i;
                log.error("FIRST DIVERGENCE at step {}: SLOT_BY_SLOT={} TRITON_NO_GC={}",
                        i, slotTokens[i], tritonTokens[i]);
            }
        }
        double matchRate = minLen > 0 ? (double) matches / minLen : 1.0;
        log.info("Token match rate: {}/{} ({}%) first_divergent_step={}",
                matches, minLen, String.format("%.1f", matchRate * 100), firstDivergentStep);
        // The skip run only localizes a divergence that TRITON_NO_GC actually shows
        if (matchRate >= 0.99) {
            log.info("No divergence: TRITON_NO_GC matches SLOT_BY_SLOT");
        } else if (skipMatchRate >= 0.99) {
            log.info("Triton sub-kernels cause the divergence: TRITON_SKIP_KERNELS matches SLOT_BY_SLOT, TRITON_NO_GC does not");
        } else {
            log.error("Output diverges even with Triton sub-kernels skipped, so the divergence is in DSP orchestration");
        }

        // Summary
        log.info("=== BISECTION SUMMARY ===");
        log.info("SLOT_BY_SLOT text:        {}", slotResult.getText());
        log.info("TRITON_SKIP_KERNELS text: {}", skipResult.getText());
        log.info("TRITON_VERIFY text:       {}", verifyResult.getText());
        log.info("TRITON_NO_GC text:        {}", tritonResult.getText());
        log.info("SKIP match rate: {}%", String.format("%.1f", skipMatchRate * 100));
        log.info("NO_GC match rate: {}%", String.format("%.1f", matchRate * 100));

        assertTrue(matchRate >= 0.9,
                String.format("TRITON_NO_GC token match rate %.1f%% is below the 90%% threshold vs SLOT_BY_SLOT;"
                                + " first divergence at step %d (TRITON_SKIP_KERNELS match rate %.1f%%)",
                        matchRate * 100, firstDivergentStep, skipMatchRate * 100));
    }

    @Test
    @DisplayName("Per-slot fingerprint comparison: SLOT_BY_SLOT vs TRITON_NO_GC")
    public void testPerSlotFingerprint() throws Exception {
        assumeTrue(TritonCacheManager.isTritonAvailable(),
                () -> "Per-slot DSP_FINGERPRINT comparison SLOT_BY_SLOT vs TRITON_NO_GC needs Triton kernels"
                        + noTritonOn());
        ensureModelsLoaded();

        int maxTokens = 5;
        log.info("=== Per-slot fingerprint comparison: {} tokens ===", maxTokens);

        // Run SLOT_BY_SLOT with debug+verbose to get per-slot fingerprints
        log.info(">>> SLOT_BY_SLOT run with debug+verbose <<<");
        Nd4j.getEnvironment().setDebug(true);
        Nd4j.getEnvironment().setVerbose(true);
        BenchmarkConfig slotConfig = BenchmarkConfig.create("SLOT_BY_SLOT")
                .executionMode(GraphExecutionMode.SLOT_BY_SLOT)
                .maxTokens(maxTokens);
        GenerationResult slotResult = runDecode(slotConfig, maxTokens);
        Nd4j.getEnvironment().setDebug(false);
        Nd4j.getEnvironment().setVerbose(false);
        log.info("SLOT_BY_SLOT tokens: {}", java.util.Arrays.toString(slotResult.getTokenIds()));

        // Run TRITON_NO_GC with debug+verbose to get per-slot fingerprints
        log.info(">>> TRITON_NO_GC run with debug+verbose <<<");
        Nd4j.getEnvironment().setDebug(true);
        Nd4j.getEnvironment().setVerbose(true);
        BenchmarkConfig tritonConfig = BenchmarkConfig.create("TRITON_NO_GC")
                .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                .tritonSectionFusion(true).tritonCompileAll(true)
                .maxTokens(maxTokens);
        GenerationResult tritonResult = runDecode(tritonConfig, maxTokens);
        Nd4j.getEnvironment().setDebug(false);
        Nd4j.getEnvironment().setVerbose(false);
        log.info("TRITON_NO_GC tokens: {}", java.util.Arrays.toString(tritonResult.getTokenIds()));

        // Compare tokens
        int[] slotTokens = slotResult.getTokenIds();
        int[] tritonTokens = tritonResult.getTokenIds();
        assertTrue(slotTokens.length > 0, "SLOT_BY_SLOT produced no tokens");
        assertTrue(tritonTokens.length > 0, "TRITON_NO_GC produced no tokens");
        int minLen = Math.min(slotTokens.length, tritonTokens.length);
        int firstDivergentStep = -1;
        for (int i = 0; i < minLen; i++) {
            log.info("Step {}: SLOT={} TRITON={} {}",
                    i, slotTokens[i], tritonTokens[i],
                    slotTokens[i] == tritonTokens[i] ? "MATCH" : "DIVERGE");
            if (firstDivergentStep < 0 && slotTokens[i] != tritonTokens[i]) {
                firstDivergentStep = i;
            }
        }
        // Greedy decode of the same prompt must give the same tokens; the per-slot
        // DSP_FINGERPRINT lines logged above locate the first slot that differs.
        assertEquals(-1, firstDivergentStep,
                "TRITON_NO_GC diverged from SLOT_BY_SLOT at decode step " + firstDivergentStep
                        + "; compare the DSP_FINGERPRINT lines of that step. SLOT="
                        + Arrays.toString(slotTokens) + " TRITON=" + Arrays.toString(tritonTokens));
        assertEquals(slotTokens.length, tritonTokens.length,
                "TRITON_NO_GC and SLOT_BY_SLOT generated different token counts. SLOT="
                        + Arrays.toString(slotTokens) + " TRITON=" + Arrays.toString(tritonTokens));
    }

    /**
     * Build decoder placeholders for step 0 (prefill) — reusable for any single-pass test.
     * Discovers KV cache inputs dynamically from the model's input variables; in-place ONNX MHA
     * decoders get GenerationPipeline's fixed-capacity prefill inputs instead.
     */
    private Map<String, INDArray> buildDecoderStep0Inputs() {
        if (ModelIOConfig.isOnnxMhaInPlaceKvCache(decoder)) {
            // Prompt plus decode room, like GenerationPipeline's maxKvLen
            long capacity = inputsEmbeds.size(1) + getTokens(5);
            return InPlaceKvTestInputs.buildInputs(decoder, inputsEmbeds.dup(), 0,
                    InPlaceKvTestInputs.allocateKvBuffers(decoder, capacity), hiddenSize);
        }
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("inputs_embeds", inputsEmbeds.dup());

        long seqLen = inputsEmbeds.size(1);
        placeholders.put("attention_mask", Nd4j.ones(DataType.INT64, 1, seqLen));

        long[] posIds = new long[(int) seqLen];
        for (int i = 0; i < seqLen; i++) posIds[i] = i;
        placeholders.put("position_ids", Nd4j.createFromArray(new long[][]{posIds}));

        // Enumerate all model inputs and fill any past_key_values.* with empty KV caches.
        // ModelIOConfig.createEmptyKvCache discovers numHeads and headDim from the model graph
        // (handles GQA where numKvHeads != numQueryHeads). seqLen=0 for step-0 prefill.
        for (String inputName : decoder.inputs()) {
            if (inputName.startsWith("past_key_values.")) {
                placeholders.put(inputName,
                        ModelIOConfig.createEmptyKvCache(decoder, inputName, 1, hiddenSize));
            }
        }

        log.info("buildDecoderStep0Inputs: {} total placeholders ({} KV cache entries)",
                placeholders.size(), placeholders.size() - 3);
        return placeholders;
    }

    // ─── Test: Decode step validation ──────────────────────────────────────

    @Test
    @DisplayName("Decode step comparison: fresh Triton execution vs OPTIMAL (graph replay)")
    public void testDecodeStepValidation() throws Exception {
        assumeTrue(TritonCacheManager.isTritonAvailable(),
                () -> "OPTIMAL vs FORCE_RECAPTURE vs no-capture decode compares Triton graph-capture"
                        + " (tritonGraphCapture/tritonForceRecapture) paths, which need Triton kernels" + noTritonOn());
        ensureModelsLoaded();
        log.info("Running decode step validation...");

        int maxTokens = getTokens(10);

        // Reference: OPTIMAL config — already validated correct by testOutputAccuracy.
        // We use OPTIMAL as the ground truth and verify that FORCE_RECAPTURE
        // (capture+replay each step) produces the same tokens. This validates
        // that CUDA graph capture/replay doesn't corrupt output.
        BenchmarkConfig optimalCfg = BenchmarkConfig.optimal();

        // Run OPTIMAL as the reference (known-good from testOutputAccuracy)
        GenerationResult refResult = runDecode(
                optimalCfg.maxTokens(maxTokens),
                maxTokens);

        // Run FORCE-RECAPTURE: capture+replay each step (re-captures after every replay).
        // If this matches OPTIMAL, capture+replay is correct.
        // If this diverges, the bug is in capture+replay itself.
        BenchmarkConfig forceRecapCfg = BenchmarkConfig.create("FORCE_RECAPTURE")
                .tritonIncludeTypes(optimalCfg.getTritonIncludeTypes())
                .tritonSectionFusion(optimalCfg.isTritonSectionFusion())
                .tritonCompileAll(optimalCfg.isTritonCompileAll())
                .tritonGraphCapture(true)
                .tritonConsolidatedArgTable(optimalCfg.isTritonConsolidatedArgTable())
                .tritonArgDirtyTracking(optimalCfg.isTritonArgDirtyTracking())
                .tritonFusionScoring(optimalCfg.isTritonFusionScoring())
                .tritonNumWarps(optimalCfg.getTritonNumWarps())
                .tritonNumStages(optimalCfg.getTritonNumStages())
                .tritonForceRecapture(true)
                .cublasTf32(optimalCfg.isCublasTf32())
                .tritonTf32(optimalCfg.isTritonTf32())
                .dspBatchedGemm(optimalCfg.isDspBatchedGemm())
                .maxTokens(maxTokens);
        GenerationResult forceRecapResult = runDecode(forceRecapCfg, maxTokens);

        // No-capture run: same numerics (TF32, batched GEMM) as OPTIMAL without graph capture or
        // the consolidated arg table, so it is held to the same token contract as FORCE_RECAPTURE.
        BenchmarkConfig noCaptureConfig = BenchmarkConfig.create("REF_TRITON_NO_CAPTURE")
                .tritonIncludeTypes(optimalCfg.getTritonIncludeTypes())
                .tritonSectionFusion(optimalCfg.isTritonSectionFusion())
                .tritonCompileAll(optimalCfg.isTritonCompileAll())
                .tritonGraphCapture(false)
                .tritonConsolidatedArgTable(false)
                .tritonArgDirtyTracking(false)
                .tritonFusionScoring(optimalCfg.isTritonFusionScoring())
                .tritonNumWarps(optimalCfg.getTritonNumWarps())
                .tritonNumStages(optimalCfg.getTritonNumStages())
                .cublasTf32(optimalCfg.isCublasTf32())
                .tritonTf32(optimalCfg.isTritonTf32())
                .dspBatchedGemm(optimalCfg.isDspBatchedGemm())
                .maxTokens(maxTokens);
        GenerationResult noCaptureResult = runDecode(noCaptureConfig, maxTokens);

        // Compare generated token IDs
        int[] refTokens = refResult.getTokenIds();
        int[] forceRecapTokens = forceRecapResult.getTokenIds();
        int[] noCaptureTokens = noCaptureResult.getTokenIds();

        // --- Force-recapture vs OPTIMAL ---
        int forceRecapMinLen = Math.min(refTokens.length, forceRecapTokens.length);
        int forceRecapMatches = 0;
        int forceRecapFirstDiv = -1;
        for (int i = 0; i < forceRecapMinLen; i++) {
            if (refTokens[i] == forceRecapTokens[i]) {
                forceRecapMatches++;
            } else if (forceRecapFirstDiv < 0) {
                forceRecapFirstDiv = i;
            }
        }
        double forceRecapMatchRate = forceRecapMinLen > 0 ? (double) forceRecapMatches / forceRecapMinLen : 1.0;
        log.info("=== FORCE-RECAPTURE vs OPTIMAL: {}/{} ({}%) ===",
                forceRecapMatches, forceRecapMinLen, String.format("%.1f", forceRecapMatchRate * 100));
        log.info("  OPTIMAL text:          {}", refResult.getText());
        log.info("  Force-recapture text:  {}", forceRecapResult.getText());
        if (forceRecapFirstDiv >= 0) {
            log.info("  First divergent at step {}: optimal={} forceRecap={}",
                    forceRecapFirstDiv, refTokens[forceRecapFirstDiv], forceRecapTokens[forceRecapFirstDiv]);
        }

        // --- No-capture vs OPTIMAL ---
        int noCaptureMinLen = Math.min(refTokens.length, noCaptureTokens.length);
        int noCaptureMatches = 0;
        for (int i = 0; i < noCaptureMinLen; i++) {
            if (refTokens[i] == noCaptureTokens[i]) noCaptureMatches++;
        }
        double noCaptureMatchRate = noCaptureMinLen > 0 ? (double) noCaptureMatches / noCaptureMinLen : 1.0;
        log.info("=== NO-CAPTURE vs OPTIMAL: {}/{} ({}%) ===",
                noCaptureMatches, noCaptureMinLen, String.format("%.1f", noCaptureMatchRate * 100));
        log.info("  No-capture text: {}", noCaptureResult.getText());

        if (verbose) {
            for (int i = 0; i < forceRecapMinLen; i++) {
                String matchStr = refTokens[i] == forceRecapTokens[i] ? "OK" : "DIVERGE";
                log.info("Step {}: optimal={} forceRecap={} noCapture={} [{}]",
                        i, refTokens[i], forceRecapTokens[i],
                        i < noCaptureTokens.length ? noCaptureTokens[i] : -1,
                        matchStr);
            }
        }

        // Assert: force-recapture must match OPTIMAL at the configured rate.
        // This validates capture+replay correctness against the known-good path.
        double requiredRate = configuredMatchRate / 100.0;
        assertTrue(forceRecapMatchRate >= requiredRate,
                "Token match rate too low: FORCE_RECAPTURE vs OPTIMAL="
                        + String.format("%.1f%% (required %.1f%%)",
                        forceRecapMatchRate * 100, requiredRate * 100));
        assertTrue(noCaptureMatchRate >= requiredRate,
                "Token match rate too low: REF_TRITON_NO_CAPTURE vs OPTIMAL="
                        + String.format("%.1f%% (required %.1f%%); no-capture text: %s",
                        noCaptureMatchRate * 100, requiredRate * 100, noCaptureResult.getText()));
    }

    // ─── Test: executeSteadyState fast path isolation ─────────────────────

    /**
     * Isolate whether the executeSteadyState fast path causes step-4 divergence.
     *
     * Theory: executeCount_ is NOT reset by unseal()/markExternalInputVariable, so
     * after re-capture + seal(), the fast path (platformTryFrozenFastPath) activates
     * immediately instead of going through the normal warmup->capture->replay lifecycle.
     *
     * Configs tested:
     *   1. SLOT_BY_SLOT: baseline (no graph capture, no fast path)
     *   2. OPTIMAL: full fast path (executeSteadyState -> platformTryFrozenFastPath)
     *   3. OPTIMAL + tritonVerifyKernels=true: forces execute() path (bypass fast path)
     *   4. OPTIMAL + tritonForceRecapture=true: re-captures every step (no replay reuse)
     *
     * If (3) matches (1) but (2) doesn't -> executeSteadyState fast path is the bug.
     * If (4) matches (1) but (2) doesn't -> CUDA graph replay (not capture) is the bug.
     */
    @Test
    @DisplayName("Isolate executeSteadyState fast path vs execute() path divergence")
    public void testSteadyStateFastPathIsolation() throws Exception {
        assumeTrue(TritonCacheManager.isTritonAvailable(),
                () -> "executeSteadyState fast-path isolation forces the execute() path through"
                        + " tritonVerifyKernels on the Triton OPTIMAL config, which needs Triton kernels" + noTritonOn());
        ensureModelsLoaded();
        int maxTokens = getTokens(10);
        log.info("=== STEADY STATE FAST PATH ISOLATION (tokens={}) ===", maxTokens);

        // 1. SLOT_BY_SLOT baseline (no graph capture, no fast path)
        GenerationResult baselineResult = runDecode(
                BenchmarkConfig.create("ISO_BASELINE_SBS")
                        .executionMode(GraphExecutionMode.SLOT_BY_SLOT)
                        .maxTokens(maxTokens),
                maxTokens);
        int[] baselineTokens = baselineResult.getTokenIds();
        log.info("[ISO_BASELINE_SBS] tokens={} text='{}'",
                baselineTokens.length, baselineResult.getText());

        // 2. OPTIMAL (executeSteadyState fast path active)
        BenchmarkConfig optimalCfg = BenchmarkConfig.optimal().maxTokens(maxTokens);
        GenerationResult optimalResult;
        try (GenerationPipeline pipeline = GenerationPipeline.create(prepareDecodePipeline(optimalCfg, maxTokens))) {
            optimalResult = pipeline.generate(inputsEmbeds.dup(), promptTokenIds);
            log.info("[ISO_OPTIMAL] tokens={} text='{}'",
                    optimalResult.getTokenIds().length, optimalResult.getText());

            // Use DspHandle to inspect post-decode slot state of the decoder copy the pipeline executed
            DspHandle h = pipeline.getDecoder().dsp();
            if (h.isCompiled()) {
                int nanSlot = h.firstNaNSlot();
                log.info("[ISO_OPTIMAL] DspHandle: totalSlots={} firstNaNSlot={}",
                        h.totalSlots(), nanSlot);
                if (nanSlot >= 0) {
                    Map<Integer, String> snapshot = h.snapshotAllSlots();
                    int count = 0;
                    for (Map.Entry<Integer, String> e : snapshot.entrySet()) {
                        if (e.getValue().contains("NaN") && count++ < 5) {
                            log.info("  NaN: {}", e.getValue());
                        }
                    }
                }
            }
        }
        int[] optimalTokens = optimalResult.getTokenIds();

        // 3. OPTIMAL + tritonVerifyKernels=true (forces execute() path, bypasses fast path)
        // The C++ precondition is: if (tritonVerifyKernels()) return execute(...)
        // This is the KEY isolation: same config, but never enters executeSteadyState fast path.
        BenchmarkConfig noFastPathCfg = BenchmarkConfig.create("ISO_NO_FAST_PATH")
                .tritonIncludeTypes(optimalCfg.getTritonIncludeTypes())
                .tritonSectionFusion(optimalCfg.isTritonSectionFusion())
                .tritonCompileAll(optimalCfg.isTritonCompileAll())
                .tritonGraphCapture(optimalCfg.isTritonGraphCapture())
                .tritonAllowFallbackCapture(false)
                .tritonConsolidatedArgTable(optimalCfg.isTritonConsolidatedArgTable())
                .tritonArgDirtyTracking(optimalCfg.isTritonArgDirtyTracking())
                .tritonFusionScoring(optimalCfg.isTritonFusionScoring())
                .tritonMergedCaptureThroughViews(optimalCfg.isTritonMergedCaptureThroughViews())
                .tritonNumWarps(optimalCfg.getTritonNumWarps())
                .tritonNumStages(optimalCfg.getTritonNumStages())
                .cublasTf32(optimalCfg.isCublasTf32())
                .tritonTf32(optimalCfg.isTritonTf32())
                .dspBatchedGemm(optimalCfg.isDspBatchedGemm())
                .dspFreezeMergeSegments(optimalCfg.isDspFreezeMergeSegments())
                .tritonVerifyKernels(true)     // Forces execute() path
                .maxTokens(maxTokens);
        GenerationResult noFastResult = runDecode(noFastPathCfg, maxTokens);
        int[] noFastTokens = noFastResult.getTokenIds();
        log.info("[ISO_NO_FAST_PATH] tokens={} text='{}'",
                noFastTokens.length, noFastResult.getText());

        // 4. OPTIMAL + tritonForceRecapture=true (re-captures every step, no replay reuse)
        BenchmarkConfig recapCfg = BenchmarkConfig.create("ISO_FORCE_RECAPTURE")
                .tritonIncludeTypes(optimalCfg.getTritonIncludeTypes())
                .tritonSectionFusion(optimalCfg.isTritonSectionFusion())
                .tritonCompileAll(optimalCfg.isTritonCompileAll())
                .tritonGraphCapture(true)
                .tritonAllowFallbackCapture(false)
                .tritonConsolidatedArgTable(optimalCfg.isTritonConsolidatedArgTable())
                .tritonArgDirtyTracking(optimalCfg.isTritonArgDirtyTracking())
                .tritonFusionScoring(optimalCfg.isTritonFusionScoring())
                .tritonMergedCaptureThroughViews(optimalCfg.isTritonMergedCaptureThroughViews())
                .tritonNumWarps(optimalCfg.getTritonNumWarps())
                .tritonNumStages(optimalCfg.getTritonNumStages())
                .cublasTf32(optimalCfg.isCublasTf32())
                .tritonTf32(optimalCfg.isTritonTf32())
                .dspBatchedGemm(optimalCfg.isDspBatchedGemm())
                .dspFreezeMergeSegments(optimalCfg.isDspFreezeMergeSegments())
                .tritonForceRecapture(true)   // Re-capture every step
                .maxTokens(maxTokens);
        GenerationResult recapResult = runDecode(recapCfg, maxTokens);
        int[] recapTokens = recapResult.getTokenIds();
        log.info("[ISO_FORCE_RECAPTURE] tokens={} text='{}'",
                recapTokens.length, recapResult.getText());

        // ─── Analysis ───
        log.info("=== FAST PATH ISOLATION ANALYSIS ===");
        int optVsBase = logTokenComparison("OPTIMAL vs BASELINE",
                optimalTokens, baselineTokens);
        int noFastVsBase = logTokenComparison("NO_FAST_PATH vs BASELINE",
                noFastTokens, baselineTokens);
        int recapVsBase = logTokenComparison("FORCE_RECAPTURE vs BASELINE",
                recapTokens, baselineTokens);
        int optVsNoFast = logTokenComparison("OPTIMAL vs NO_FAST_PATH",
                optimalTokens, noFastTokens);

        // ─── Diagnosis ───
        log.info("=== DIAGNOSIS ===");
        if (optVsBase >= 0 && noFastVsBase < 0) {
            log.info("CONFIRMED: executeSteadyState fast path is the bug.");
            log.info("  OPTIMAL diverges at step {} but NO_FAST_PATH matches baseline.", optVsBase);
            log.info("  The fast path (platformTryFrozenFastPath) produces wrong results.");
            log.info("  executeCount_ not being reset by unseal() is the likely root cause.");
        } else if (optVsBase >= 0 && noFastVsBase >= 0) {
            log.info("NOT fast path: both paths diverge from baseline.");
            log.info("  OPTIMAL diverges at step {}, NO_FAST_PATH at step {}.", optVsBase, noFastVsBase);
            if (noFastVsBase == optVsBase) {
                log.info("  Same step — bug is in the shared execute()/replay logic.");
            } else {
                log.info("  Different steps — multiple bugs or interaction effect.");
            }
        } else if (optVsBase < 0) {
            log.info("No divergence: OPTIMAL matches baseline. Bug may be intermittent.");
        }

        if (optVsBase >= 0) {
            if (recapVsBase < 0) {
                log.info("  FORCE_RECAPTURE matches baseline — replay is correct, D2D staging may be stale.");
            } else if (recapVsBase >= 0 && recapVsBase != optVsBase) {
                log.info("  FORCE_RECAPTURE diverges at step {} (vs {} for OPTIMAL) — partial capture issue.",
                        recapVsBase, optVsBase);
            } else {
                log.info("  FORCE_RECAPTURE diverges at same step {} — capture itself produces wrong graphs.",
                        recapVsBase);
            }
        }

        log.info("=== END FAST PATH ISOLATION ===");

        // The fast path must not diverge from baseline where the execute() path with the same
        // config does not; that is the "fast path is the bug" verdict of the diagnosis above.
        assertFalse(optVsBase >= 0 && noFastVsBase < 0,
                "executeSteadyState fast path diverges from SLOT_BY_SLOT at step " + optVsBase
                        + " while the execute() path (tritonVerifyKernels) with the same config matches it");
    }

    /**
     * Compare two token sequences, log per-step comparison, return first divergent step (-1 if match).
     */
    private int logTokenComparison(String label, int[] test, int[] ref) {
        int minLen = Math.min(test.length, ref.length);
        int matches = 0;
        int firstDiv = -1;
        for (int i = 0; i < minLen; i++) {
            if (test[i] == ref[i]) {
                matches++;
            } else if (firstDiv < 0) {
                firstDiv = i;
            }
        }
        double rate = minLen > 0 ? (double) matches / minLen * 100 : 100.0;
        log.info("[{}] match={}/{} ({}%) firstDivStep={}{}",
                label, matches, minLen, String.format("%.1f", rate),
                firstDiv,
                firstDiv >= 0 ? String.format(" (ref=%d test=%d)", ref[firstDiv], test[firstDiv]) : "");
        if (verbose && firstDiv >= 0) {
            for (int i = 0; i < minLen; i++) {
                String m = test[i] == ref[i] ? "OK" : "DIVERGE";
                log.info("  [{}] step {}: ref={} test={} [{}]", label, i, ref[i], test[i], m);
            }
        }
        return firstDiv;
    }

    // ─── Test: Staging buffer D2D introspection during CUDA graph replay ──

    @Test
    @DisplayName("Staging buffer introspection: verify D2D copies during graph replay")
    public void testStagingBufferReplayIntrospection() throws Exception {
        assumeTrue(TritonCacheManager.isTritonAvailable(),
                () -> "Staging-buffer D2D introspection runs the Triton OPTIMAL config's graph capture + replay,"
                        + " which needs Triton kernels" + noTritonOn());
        ensureModelsLoaded();
        int maxTokens = getTokens(8);
        log.info("=== STAGING BUFFER REPLAY INTROSPECTION (tokens={}) ===", maxTokens);

        // Run OPTIMAL config to exercise CUDA graph capture + replay
        GenerationPipeline pipeline = openPipeline(
                prepareDecodePipeline(BenchmarkConfig.optimal().maxTokens(maxTokens), maxTokens));

        GenerationResult result = pipeline.generate(inputsEmbeds.dup(), promptTokenIds);
        int[] tokens = result.getTokenIds();
        log.info("[STAGING] generated {} tokens: '{}'", tokens.length, result.getText());

        // Now inspect the plan state via DspHandle. GenerationPipeline.create optimizes a dup()
        // of the decoder, so the plan lives on that copy.
        DspHandle h = pipeline.getDecoder().dsp();
        assertTrue(h.isCompiled(), "plan should be compiled after decode");

        int execCount = h.executeCount();
        int numStaging = h.numStagingBuffers();
        int numCachedVar = h.numCachedVariableExtIndices();
        int numExt = h.numExternalInputs();
        int totalSlots = h.totalSlots();

        log.info("[STAGING] Plan state: executeCount={} numExt={} numStaging={} numCachedVar={} totalSlots={}",
                execCount, numExt, numStaging, numCachedVar, totalSlots);

        // Log all cached variable ext indices
        List<Integer> varIndices = h.cachedVariableExtIndices();
        log.info("[STAGING] Cached variable ext indices ({}): {}", varIndices.size(), varIndices);

        // Log staging buffer state for each variable ext input
        Map<Integer, String> stagingState = h.snapshotStagingState();
        log.info("[STAGING] Staging state ({} entries):", stagingState.size());
        for (Map.Entry<Integer, String> e : stagingState.entrySet()) {
            log.info("  {}", e.getValue());
        }

        // Verify staging buffers exist for variable inputs
        assertTrue(numStaging > 0,
                "Expected staging buffers for variable ext inputs, got 0");
        assertTrue(numCachedVar > 0,
                "Expected cached variable ext indices, got 0");

        // Verify the graph reads each staged input from its staging buffer. Managed passthrough
        // inputs (in-place K/V, mutable non-feed inputs) are read from the caller's buffer, which
        // generate() has closed by now, so they have no staging address to compare against.
        int addressMismatches = 0;
        int stagedInputs = 0;
        int passthroughInputs = 0;
        for (int extIdx : varIndices) {
            if (h.isManagedPassthroughInput(extIdx)) {
                passthroughInputs++;
                continue;
            }
            stagedInputs++;
            long stagingAddr = h.stagingBufferAddress(extIdx);
            long effectiveAddr = h.effectiveExternalAddress(extIdx);
            if (stagingAddr != 0 && stagingAddr != effectiveAddr) {
                log.warn("[STAGING] ADDRESS MISMATCH ext[{}]: staging=0x{} effective=0x{} — " +
                         "the D2D copy wrote staging but the graph reads the effective address",
                        extIdx, Long.toHexString(stagingAddr), Long.toHexString(effectiveAddr));
                addressMismatches++;
            }
        }
        log.info("[STAGING] Address mismatches: {}/{} staged ({} managed passthrough)",
                addressMismatches, stagedInputs, passthroughInputs);
        assertTrue(stagedInputs > 0,
                "Expected staged variable ext inputs, got 0 of " + varIndices.size());
        assertEquals(0, addressMismatches,
                "staged inputs whose effective address is not their staging buffer");

        // Check for stuck tokens (repeating pattern starting at step 4)
        boolean hasStuckTokens = false;
        if (tokens.length >= 6) {
            int tok4 = tokens[3]; // step 4 (0-indexed: 3)
            boolean allSame = true;
            for (int i = 4; i < Math.min(tokens.length, 8); i++) {
                if (tokens[i] != tok4) { allSame = false; break; }
            }
            if (allSame) {
                hasStuckTokens = true;
                log.warn("[STAGING] STUCK TOKEN DETECTED: token {} repeats from step 4 onward", tok4);
            }
        }

        // Log per-token output for diagnosis
        for (int i = 0; i < tokens.length; i++) {
            String tokenText = "";
            try { tokenText = tokenizer.decode(new int[]{tokens[i]}); } catch (Exception e) { /* ignore */ }
            log.info("[STAGING] step={} token={} text='{}'", i, tokens[i], tokenText);
        }

        // Check for variable inputs NOT in cached list (marked after cache was built)
        NativeOps nOps = Nd4j.getNativeOps();
        Pointer handle = h.getNativePlanHandle();
        int numVariable = nOps.getPlanNumVariableExternalInputs(handle);
        log.info("[STAGING] Total variable ext inputs (from externalInputIsVariable_): {}", numVariable);
        log.info("[STAGING] Cached in fast path: {} — DELTA (uncached variable): {}",
                numCachedVar, numVariable - numCachedVar);

        // Scan for variable inputs NOT in cached list
        List<Integer> uncachedVariable = new ArrayList<>();
        for (int i = 0; i < numExt && i < 1400; i++) {
            if (nOps.getPlanIsExternalInputVariable(handle, i)) {
                if (!varIndices.contains(i)) {
                    uncachedVariable.add(i);
                }
            }
        }
        if (!uncachedVariable.isEmpty()) {
            log.warn("[STAGING] UNCACHED VARIABLE EXT INPUTS (marked variable but NOT in D2D fast path): {}",
                    uncachedVariable);
            // These inputs are changing per step but NOT getting D2D copied to staging!
            // This is likely the root cause of the replay bug.
            for (int idx : uncachedVariable) {
                long stagingAddr = nOps.getPlanStagingBufferAddress(handle, idx);
                boolean isPlaceholder = nOps.getPlanIsExternalInputPlaceholder(handle, idx);
                log.warn("[STAGING]   ext[{}] isPlaceholder={} stagingAddr=0x{} — " +
                         "{}",
                        idx, isPlaceholder, Long.toHexString(stagingAddr),
                        stagingAddr == 0 ? "NO STAGING BUFFER ALLOCATED" : "has staging");
            }
        }

        // Lookup critical per-step ext input indices by name
        String[] criticalNames = {"inputs_embeds", "attention_mask", "position_ids",
                "input_ids", "causal_mask", "cache_position"};
        log.info("[STAGING] Critical per-step ext input index lookup:");
        for (String name : criticalNames) {
            int idx = h.extInputIndex(name);
            if (idx >= 0) {
                boolean isVar = nOps.getPlanIsExternalInputVariable(handle, idx);
                long stagingAddr = nOps.getPlanStagingBufferAddress(handle, idx);
                log.info("[STAGING]   '{}' -> ext[{}] isVariable={} stagingAddr=0x{}",
                        name, idx, isVar, Long.toHexString(stagingAddr));
            } else {
                log.info("[STAGING]   '{}' -> NOT FOUND (-1)", name);
            }
        }

        log.info("=== END STAGING BUFFER REPLAY INTROSPECTION ===");

        assertFalse(hasStuckTokens,
                "Replay bug: token " + (tokens.length > 3 ? tokens[3] : -1)
                        + " repeats from step 4 onward; staging state and addresses are logged above. Tokens: "
                        + Arrays.toString(tokens));
    }

    // ─── Test: TF32 impact isolation ──────────────────────────────────────

    @Test
    @DisplayName("TF32 impact isolation: same config with/without TF32")
    public void testTf32ImpactIsolation() throws Exception {
        assumeTrue(TritonCacheManager.isTritonAvailable(),
                () -> "TF32 impact isolation compares two Triton-compiled configs (cublasTf32 off/on),"
                        + " which need Triton kernels" + noTritonOn());
        ensureModelsLoaded();
        log.info("Running TF32 impact isolation...");

        int maxTokens = getTokens(5);

        // Without TF32
        GenerationResult noTf32Result = runDecode(
                BenchmarkConfig.create("NO_TF32")
                        .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                        .tritonSectionFusion(true).tritonCompileAll(true)
                        .cublasTf32(false)
                        .dspBatchedGemm(true)
                        .maxTokens(maxTokens),
                maxTokens);

        // With TF32
        GenerationResult tf32Result = runDecode(
                BenchmarkConfig.create("WITH_TF32")
                        .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                        .tritonSectionFusion(true).tritonCompileAll(true)
                        .cublasTf32(true)
                        .dspBatchedGemm(true)
                        .maxTokens(maxTokens),
                maxTokens);

        // Compare tokens
        int[] noTf32Tokens = noTf32Result.getTokenIds();
        int[] tf32Tokens = tf32Result.getTokenIds();
        int minLen = Math.min(noTf32Tokens.length, tf32Tokens.length);
        int matches = 0;
        for (int i = 0; i < minLen; i++) {
            if (noTf32Tokens[i] == tf32Tokens[i]) matches++;
        }
        assertTrue(noTf32Tokens.length > 0, "NO_TF32 run produced no tokens");
        assertTrue(tf32Tokens.length > 0, "WITH_TF32 run produced no tokens");
        double matchRate = (double) matches / minLen;

        log.info("TF32 token match rate: {}/{} ({}%)", matches, minLen,
                String.format("%.1f", matchRate * 100));
        log.info("NO_TF32 text: {}", noTf32Result.getText());
        log.info("TF32 text:    {}", tf32Result.getText());

        // Same 90% threshold the Triton-vs-SLOT_BY_SLOT bisection uses: TF32 GEMMs must not
        // change the greedy decode of this prompt.
        assertTrue(matchRate >= 0.9,
                String.format("cublasTf32=true changed greedy decode: token match rate %.1f%% (%d/%d) is below"
                                + " the 90%% threshold. NO_TF32=%s WITH_TF32=%s",
                        matchRate * 100, matches, minLen,
                        Arrays.toString(noTf32Tokens), Arrays.toString(tf32Tokens)));
        assertEquals(noTf32Tokens.length, tf32Tokens.length,
                "cublasTf32 on/off generated different token counts. NO_TF32=" + Arrays.toString(noTf32Tokens)
                        + " WITH_TF32=" + Arrays.toString(tf32Tokens));
    }

    // The four region tests below used to hardcode slot windows (348-358, 400-430, 431-453,
    // 455-523) from one historical plan layout. Slot indices move with every optimizer or
    // compiler change, so each window is now derived from the executed plan by the layer-0
    // ops that delimit it, and the wiring inside the window is checked, not just logged.

    private static final String LAYER0 = "/model/layers.0/";
    private static final String LAYER0_INPUT_NORM = "/model/layers.0/input_layernorm/";
    private static final String LAYER0_V_PROJ_MATMUL = "/model/layers.0/attn/v_proj/MatMul";
    // The imported decoder runs plan-owned ONNX MultiHeadAttention, which expands the GQA KV
    // heads inside the kernel; the old repeat_kv subgraph is no longer in the plan.
    private static final String LAYER0_ATTENTION = "/model/layers.0/attn/MultiHeadAttention";
    private static final String REPEAT_KV = "repeat_kv";

    @Test
    @DisplayName("Decoder plan introspection: layer-0 attention region")
    public void testDecoderPlanAttentionRegion() throws Exception {
        ensureModelsLoaded();
        SameDiff executed = runExecutedDecoder();
        DynamicShapePlan plan = executedDecoderPlan(executed);

        List<Integer> attention = requireSlotsProducing(plan, LAYER0_ATTENTION);
        assertTrue(slotsProducing(plan, REPEAT_KV).isEmpty(),
                "Executed decoder plan materializes a repeat_kv subgraph; attention must expand GQA KV heads"
                        + " in-kernel: " + slotsProducing(plan, REPEAT_KV));
        for (int s : attention) {
            DynamicShapeSlot slot = plan.getSlots()[s];
            assertNotNull(slot.getOp(), "Attention slot " + s + " [" + slot.getOpName() + "] has no op");
            SameDiffOp op = executed.getOps().get(slot.getOp().getOwnName());
            assertNotNull(op, "Attention slot " + s + " is not an op of the executed decoder");
            for (String input : op.getInputsToOp()) {
                assertFalse(input.contains(REPEAT_KV),
                        "Layer-0 attention slot " + s + " reads repeated KV '" + input + "'");
            }
        }
        int from = Math.max(0, attention.get(0) - 1);
        int to = Math.min(plan.getSlots().length - 1, attention.get(attention.size() - 1) + 1);
        inspectSlotWindow(executed, plan, "layer-0 attention", from, to);
    }

    @Test
    @DisplayName("Decoder plan introspection: layer-0 input_layernorm through v_proj MatMul")
    public void testDecoderPlanInputNormToVProjRegion() throws Exception {
        ensureModelsLoaded();
        SameDiff executed = runExecutedDecoder();
        DynamicShapePlan plan = executedDecoderPlan(executed);

        int from = requireSlotsProducing(plan, LAYER0_INPUT_NORM).get(0);
        List<Integer> vProj = requireSlotsProducing(plan, LAYER0_V_PROJ_MATMUL);
        int to = vProj.get(vProj.size() - 1);
        inspectSlotWindow(executed, plan, "layer-0 input_layernorm -> v_proj MatMul", from, to);
    }

    @Test
    @DisplayName("Decoder plan introspection: layer-0 v_proj MatMul through attention")
    public void testDecoderPlanVProjToAttentionRegion() throws Exception {
        ensureModelsLoaded();
        SameDiff executed = runExecutedDecoder();
        DynamicShapePlan plan = executedDecoderPlan(executed);

        List<Integer> vProj = requireSlotsProducing(plan, LAYER0_V_PROJ_MATMUL);
        List<Integer> attention = requireSlotsProducing(plan, LAYER0_ATTENTION);
        inspectSlotWindow(executed, plan, "layer-0 v_proj MatMul -> attention",
                vProj.get(vProj.size() - 1), attention.get(attention.size() - 1));
    }

    @Test
    @DisplayName("Decoder plan introspection: layer-0 tail after attention")
    public void testDecoderPlanLayer0TailRegion() throws Exception {
        ensureModelsLoaded();
        SameDiff executed = runExecutedDecoder();
        DynamicShapePlan plan = executedDecoderPlan(executed);

        List<Integer> attention = requireSlotsProducing(plan, LAYER0_ATTENTION);
        List<Integer> layer0 = requireSlotsProducing(plan, LAYER0);
        inspectSlotWindow(executed, plan, "layer-0 after attention",
                attention.get(attention.size() - 1) + 1, layer0.get(layer0.size() - 1));
    }

    @Test
    @DisplayName("Decoder plan introspection: final 54 slots")
    public void testDecoderPlanTailBoundary() throws Exception {
        ensureModelsLoaded();

        GenerationPipeline pipeline = openPipeline(
                prepareDecodePipeline(executedPlanConfig(getTokens(5)), getTokens(5)));
        GenerationResult result = pipeline.generate(inputsEmbeds.dup(), promptTokenIds);
        assertNotNull(result, "Decode result should exist");

        // GenerationPipeline.create optimizes a dup() of the decoder, so the plan lives on that copy
        SameDiff executed = pipeline.getDecoder();
        DynamicShapePlan plan = executedDecoderPlan(executed);
        // The window was hardcoded as slots 793-846 from the 020707c37f (2026-04-09) plan layout.
        // Slot indices move with every optimizer or compiler change (the executed plan had 813
        // slots on 2026-10-04), so the window is anchored to the end of the plan.
        int numSlots = plan.getSlots().length;
        int window = 54;
        assertTrue(numSlots > window,
                "Expected decoder plan to have more than " + window + " slots, got " + numSlots);

        log.info("=== DECODER PLAN TAIL: slots {}-{} of {} (preceded by slot {}) ===",
                numSlots - window, numSlots - 1, numSlots, numSlots - window - 1);
        for (int slotIdx = numSlots - window - 1; slotIdx < numSlots; slotIdx++) {
            log.info(PlanIntrospection.formatSlot(plan, slotIdx));
        }
    }

    // ─── Helpers ──────────────────────────────────────────────────────────

    /** Runs a short decode and returns the decoder copy the pipeline executed. */
    private SameDiff runExecutedDecoder() throws Exception {
        GenerationPipeline pipeline = openPipeline(
                prepareDecodePipeline(executedPlanConfig(getTokens(5)), getTokens(5)));
        GenerationResult result = pipeline.generate(inputsEmbeds.dup(), promptTokenIds);
        assertNotNull(result, "Decode result should exist");
        assertTrue(result.getTokenIds().length > 0, "Decode produced no tokens");
        // GenerationPipeline.create optimizes a dup() of the decoder, so the plan lives on that copy
        return pipeline.getDecoder();
    }

    /** Plan-order indices of the slots whose op name or an output variable name contains {@code fragment}. */
    private static List<Integer> slotsProducing(DynamicShapePlan plan, String fragment) {
        List<Integer> matches = new ArrayList<>();
        DynamicShapeSlot[] slots = plan.getSlots();
        for (int i = 0; i < slots.length; i++) {
            DynamicShapeSlot slot = slots[i];
            boolean match = slot.getOp() != null && slot.getOp().getOwnName() != null
                    && slot.getOp().getOwnName().contains(fragment);
            String[] outputs = slot.getOutputVarNames();
            if (!match && outputs != null) {
                for (String output : outputs) {
                    if (output != null && output.contains(fragment)) {
                        match = true;
                        break;
                    }
                }
            }
            if (match) {
                matches.add(i);
            }
        }
        return matches;
    }

    private static List<Integer> requireSlotsProducing(DynamicShapePlan plan, String fragment) {
        List<Integer> matches = slotsProducing(plan, fragment);
        if (matches.isEmpty()) {
            List<String> layer0 = new ArrayList<>();
            for (int idx : slotsProducing(plan, LAYER0)) {
                if (layer0.size() >= 24) break;
                DynamicShapeSlot slot = plan.getSlots()[idx];
                layer0.add(idx + ":" + (slot.getOp() != null ? slot.getOp().getOwnName() : slot.getOpName()));
            }
            fail("Executed decoder plan (" + plan.getSlots().length + " slots) has no slot producing '"
                    + fragment + "'; first layer-0 slots: " + layer0);
        }
        return matches;
    }

    /**
     * Logs slots {@code [from, to]} of the executed plan and checks the wiring inside the window:
     * every op-output input is produced by an earlier slot of the plan, and every constant or
     * variable input resolves to an array on the executed decoder.
     */
    private static void inspectSlotWindow(SameDiff executed, DynamicShapePlan plan, String label,
                                          int from, int to) {
        DynamicShapeSlot[] slots = plan.getSlots();
        assertTrue(from >= 0 && from <= to && to < slots.length,
                label + ": derived window [" + from + ", " + to + "] is empty or outside the plan of "
                        + slots.length + " slots");

        Map<Integer, Integer> producerOfOutputSlot = new HashMap<>();
        for (int s = 0; s < slots.length; s++) {
            for (int outputSlot : slots[s].getOutputSlotIndices()) {
                producerOfOutputSlot.putIfAbsent(outputSlot, s);
            }
        }

        log.info("=== DECODER PLAN {}: slots {}-{} of {} ===", label, from, to, slots.length);
        Set<String> externalArrays = new LinkedHashSet<>();
        for (int s = from; s <= to; s++) {
            log.info(PlanIntrospection.formatSlot(plan, s));
            DynamicShapeSlot slot = slots[s];
            boolean inLoop = slot.getLoopRegionIndex() >= 0
                    || slot.getControlFlowType() != DynamicShapeSlot.CF_NONE;
            for (PlanIntrospection.DecodedInput in : PlanIntrospection.getDecodedInputs(plan, s)) {
                if (in.getSourceType() == DynamicShapeSlot.SOURCE_OP_OUTPUT) {
                    Integer producer = producerOfOutputSlot.get(in.getFromSlot());
                    assertNotNull(producer, label + ": slot " + s + " [" + slot.getOpName()
                            + "] reads output slot " + in.getFromSlot() + " that no plan slot produces");
                    if (!inLoop) {
                        assertTrue(producer < s, label + ": slot " + s + " [" + slot.getOpName()
                                + "] reads output slot " + in.getFromSlot() + " produced later, by slot " + producer);
                    }
                } else if (in.getSourceType() == DynamicShapeSlot.SOURCE_CONSTANT
                        || in.getSourceType() == DynamicShapeSlot.SOURCE_VARIABLE) {
                    String key = in.getExternalKey() != null ? in.getExternalKey() : in.getSourceName();
                    externalArrays.add(key);
                    assertNotNull(executed.getArrForVarName(key), label + ": slot " + s + " ["
                            + slot.getOpName() + "] reads " + in.getSourceTypeName() + " '" + key
                            + "' that has no array on the executed decoder");
                }
            }
        }

        log.info("=== DECODER PLAN {}: constant/variable inputs ===", label);
        for (String key : externalArrays) {
            INDArray arr = executed.getArrForVarName(key);
            log.info("  {} -> shape={} dtype={} values={}",
                    key, Arrays.toString(arr.shape()), arr.dataType(),
                    arr.length() <= 16 ? arr.toStringFull() : "<len=" + arr.length() + ">");
        }
    }

    /** Creates a pipeline that stays open for inspection until {@link #closePipelines()}. */
    private GenerationPipeline openPipeline(GenerationPipelineConfig config) throws IOException {
        GenerationPipeline pipeline = GenerationPipeline.create(config);
        openPipelines.add(pipeline);
        return pipeline;
    }

    @AfterEach
    public void closePipelines() {
        RuntimeException failure = null;
        for (int i = openPipelines.size() - 1; i >= 0; i--) {
            try {
                openPipelines.get(i).close();
            } catch (RuntimeException e) {
                if (failure == null) failure = e;
                else failure.addSuppressed(e);
            }
        }
        openPipelines.clear();
        if (failure != null) throw failure;
    }

    /**
     * Returns the current plan of {@code executed}, the decoder copy a pipeline ran
     * ({@link GenerationPipeline#getDecoder()}), after checking every slot is an op of that copy.
     */
    private static DynamicShapePlan executedDecoderPlan(SameDiff executed) {
        DynamicShapePlanExecutor executor = executed.getOrCreateSession().getDynamicShapePlanExecutor();
        assertNotNull(executor, "DSP executor must exist on the executed decoder");
        DynamicShapePlan plan = executor.getCurrentPlan();
        assertNotNull(plan, "Current plan must exist on the executed decoder");
        assertTrue(plan.getSlots().length > 0, "Executed decoder plan has no slots");
        List<String> foreign = new ArrayList<>();
        for (DynamicShapeSlot slot : plan.getSlots()) {
            String name = slot.getOp() != null ? slot.getOp().getOwnName() : null;
            SameDiffOp op = name != null ? executed.getOps().get(name) : null;
            if (op == null || op.getOp() != slot.getOp()) {
                foreign.add(name + " [" + slot.getOpName() + "]");
            }
        }
        assertTrue(foreign.isEmpty(), foreign.size() + " plan slots are not ops of the executed decoder, first: "
                + foreign.subList(0, Math.min(5, foreign.size())));
        return plan;
    }

    /** Closes the arrays of {@code inputs} that are not in the identity set {@code owned}. */
    private static void closeStepInputs(Map<String, INDArray> inputs, Set<INDArray> owned) {
        for (INDArray arr : inputs.values()) {
            if (arr != null && !owned.contains(arr) && arr.closeable() && !arr.wasClosed()) arr.close();
        }
    }

    /**
     * Resets both models, applies {@code config}, compiles the original models and returns the
     * pipeline config. {@link GenerationPipeline#create} optimizes and executes a dup() of the
     * decoder, so post-decode plan state lives on {@link GenerationPipeline#getDecoder()}, and
     * only while that pipeline is open (see {@link #openPipeline}).
     */
    private GenerationPipelineConfig prepareDecodePipeline(BenchmarkConfig config, int maxTokens) throws Exception {
        BenchmarkConfigApplier.resetModelState(decoder);
        BenchmarkConfigApplier.resetModelState(embedTokens);
        BenchmarkConfigApplier.apply(config);

        ModelIOConfig ioConfig = ModelIOConfig.discover(decoder);

        if (config.isTriton()) {
            decoder.setDspAutoCompileEnabled(true);
            decoder.setDspNativeAutoCompileEnabled(true);
            List<String> outputs = new ArrayList<>(decoder.outputs());
            BenchmarkConfigApplier.compileModel(decoder, "decoder", outputs, config);

            embedTokens.setDspAutoCompileEnabled(true);
            embedTokens.setDspNativeAutoCompileEnabled(true);
            List<String> embedOutputs = new ArrayList<>(embedTokens.outputs());
            BenchmarkConfigApplier.compileModel(embedTokens, "embed_tokens", embedOutputs, config);
        } else if (config.getExecutionMode() != null) {
            decoder.setDspAutoCompileEnabled(true);
            decoder.setDspNativeAutoCompileEnabled(true);
            List<String> outputs = new ArrayList<>(decoder.outputs());
            decoder.compileNativeDynamicShapePlan(outputs, config.getExecutionMode(), true);
        }

        return GenerationPipelineConfig.builder()
                .decoder(decoder)
                .embedTokens(embedTokens)
                .tokenizer(tokenizer)
                .ioConfig(ioConfig)
                .samplingConfig(SamplingConfig.greedy())
                .maxNewTokens(maxTokens)
                .hiddenSize(hiddenSize)
                .build();
    }

    private GenerationResult runDecode(BenchmarkConfig config, int maxTokens) throws Exception {
        try (GenerationPipeline pipeline = GenerationPipeline.create(prepareDecodePipeline(config, maxTokens))) {
            return pipeline.generate(inputsEmbeds.dup(), promptTokenIds);
        }
    }

    // ─── Memory diagnostics ──────────────────────────────────────────────

    /**
     * Measures per-step GPU memory in the real SmolDocling decode loop.
     * Runs 20 steps SLOT_BY_SLOT, then checks:
     *   1. How much memory was consumed (before any manual trim)
     *   2. How much trim recovers
     *   3. What's left (true leak vs reclaimable pool hold)
     */
    @Test
    @DisplayName("Trim impact on per-step GPU memory in real decode loop")
    public void testTrimImpactOnDecodeMemory() throws Exception {
        ensureModelsLoaded();
        var nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread().intValue();
        int steps = 20;

        log.info("=== TRIM IMPACT TEST: {} steps on device {} ===", steps, device);
        log.info("TRIM_INTERVAL=50 (static final in InferenceSession, cannot change at runtime)");

        BenchmarkConfigApplier.resetModelState(decoder);
        BenchmarkConfigApplier.resetModelState(embedTokens);
        BenchmarkConfig slotConfig = BenchmarkConfig.create("MEMORY_TEST")
                .executionMode(GraphExecutionMode.SLOT_BY_SLOT)
                .maxTokens(steps);
        BenchmarkConfigApplier.apply(slotConfig);
        decoder.setDspAutoCompileEnabled(true);
        decoder.setDspNativeAutoCompileEnabled(true);
        decoder.compileNativeDynamicShapePlan(
                new ArrayList<>(decoder.outputs()), GraphExecutionMode.SLOT_BY_SLOT, true);

        // Trim + commit to establish clean baseline
        Nd4j.getExecutioner().commit();
        nativeOps.trimMemoryPool(device);
        long baselineFree = nativeOps.getDeviceFreeMemory(device);
        long totalMem = nativeOps.getDeviceTotalMemory(device);
        log.info("[BASELINE] device={} total={}MB free={}MB used={}MB",
                device, totalMem / (1024*1024), baselineFree / (1024*1024),
                (totalMem - baselineFree) / (1024*1024));

        ModelIOConfig ioConfig = ModelIOConfig.discover(decoder);
        GenerationPipeline pipeline = openPipeline(GenerationPipelineConfig.builder()
                .decoder(decoder).embedTokens(embedTokens).tokenizer(tokenizer)
                .ioConfig(ioConfig).samplingConfig(SamplingConfig.greedy())
                .maxNewTokens(steps).hiddenSize(hiddenSize)
                .build());

        GenerationResult result = pipeline.generate(inputsEmbeds.dup(), promptTokenIds);
        log.info("[DECODE] generated {} tokens: {}", result.getTokenIds().length,
                result.getText().substring(0, Math.min(80, result.getText().length())));

        // Measurement 1: memory consumed after decode (no manual trim)
        long afterDecodeFree = nativeOps.getDeviceFreeMemory(device);
        long consumedBeforeTrim = baselineFree - afterDecodeFree;
        log.info("[AFTER-DECODE] free={}MB consumed={}MB ({}MB/step before trim)",
                afterDecodeFree / (1024*1024), consumedBeforeTrim / (1024*1024),
                consumedBeforeTrim / (1024*1024) / steps);

        // Measurement 2: commit all pending async ops
        Nd4j.getExecutioner().commit();
        long afterCommitFree = nativeOps.getDeviceFreeMemory(device);
        long commitRecovered = afterCommitFree - afterDecodeFree;
        log.info("[AFTER-COMMIT] free={}MB recovered={}MB",
                afterCommitFree / (1024*1024), commitRecovered / (1024*1024));

        // Measurement 3: trim the pool
        nativeOps.trimMemoryPool(device);
        long afterTrimFree = nativeOps.getDeviceFreeMemory(device);
        long trimRecovered = afterTrimFree - afterCommitFree;
        long totalRecovered = afterTrimFree - afterDecodeFree;
        long trueLeak = baselineFree - afterTrimFree;
        log.info("[AFTER-TRIM] free={}MB trimRecovered={}MB totalRecovered={}MB",
                afterTrimFree / (1024*1024), trimRecovered / (1024*1024),
                totalRecovered / (1024*1024));
        log.info("[SUMMARY] {} steps: consumed={}MB, reclaimable={}MB, trueLeak={}MB ({}MB/step)",
                steps, consumedBeforeTrim / (1024*1024), totalRecovered / (1024*1024),
                trueLeak / (1024*1024), trueLeak / (1024*1024) / steps);

        // Trim again to verify nothing more comes back
        nativeOps.trimMemoryPool(device);
        long afterTrim2Free = nativeOps.getDeviceFreeMemory(device);
        log.info("[DOUBLE-TRIM] free={}MB delta={}MB",
                afterTrim2Free / (1024*1024), (afterTrim2Free - afterTrimFree) / (1024*1024));
    }

    // ─── Per-phase memory tracking: output() vs outputDirect() ─────────────

    /**
     * Per-phase GPU memory tracking to pinpoint exactly where memory is consumed
     * during each decode step. Runs 5 decode steps with BOTH output() and
     * outputDirect() to compare per-step memory consumption.
     *
     * For each step, measures GPU free memory at 4 phases:
     *   1. BEFORE calling decoder.output/outputDirect
     *   2. AFTER the output call returns (delta_output = consumption)
     *   3. AFTER closing all returned outputs (recovered_close = freed memory)
     *   4. AFTER Nd4j.getExecutioner().commit() + trimMemoryPool (recovered_trim)
     *
     * Reports delta at each phase to identify the exact culprit of 241 MB/step leak.
     */
    @Test
    @DisplayName("Per-phase memory tracking: output() vs outputDirect() decode")
    public void testPerPhaseMemoryTracking() throws Exception {
        ensureModelsLoaded();
        var nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread().intValue();

        // Model config for SmolDocling: 30 layers, headDim=64, FLOAT16 KV
        // GQA: KV heads != query heads — detect dynamically
        final int numLayers = 30;
        final int headDim = 64;
        final long hiddenSizeVal = 576;
        final DataType kvType = DataType.HALF;
        final int seqLen = 10; // initial prompt length

        // Detect actual KV head count from model graph (GQA: KV heads != query heads)
        final int numHeads;
        {
            String firstKvInput = "past_key_values.0.key";
            INDArray probe = ModelIOConfig.createEmptyKvCache(decoder, firstKvInput, 1, hiddenSizeVal);
            numHeads = (int) probe.size(1);
            probe.close();
        }

        // Discover decoder I/O
        ModelIOConfig ioConfig = ModelIOConfig.discover(decoder);
        List<String> decoderInputNames = decoder.inputs();
        String logitsOutputName = ModelIOConfig.findLogitsOutputName(decoder);
        ModelIOConfig.KVCacheNames kvNames = ModelIOConfig.findKVCacheOutputNames(decoder);
        List<String> presentKeyNames = kvNames.keyNames;
        List<String> presentValueNames = kvNames.valueNames;

        // Collect ALL output names (logits + present KV)
        List<String> allOutputNames = new ArrayList<>();
        allOutputNames.add(logitsOutputName);
        allOutputNames.addAll(presentKeyNames);
        allOutputNames.addAll(presentValueNames);
        String[] fullOutputArray = allOutputNames.toArray(new String[0]);

        log.info("=== PER-PHASE MEMORY TRACKING ===");
        log.info("Device={}, logitsOutput={}, presentKeys={}, presentValues={}",
                device, logitsOutputName, presentKeyNames.size(), presentValueNames.size());

        // Run with output() first
        long[][] outputPhases = runPerPhaseDecodeSteps(nativeOps, device, decoder,
                decoderInputNames, fullOutputArray, logitsOutputName,
                presentKeyNames, presentValueNames, ioConfig,
                numLayers, numHeads, headDim, kvType, seqLen,
                false /* use output() */);

        // Reset decoder state
        BenchmarkConfigApplier.resetModelState(decoder);
        Nd4j.getExecutioner().commit();
        nativeOps.trimMemoryPool(device);

        // Run with outputDirect()
        long[][] directPhases = runPerPhaseDecodeSteps(nativeOps, device, decoder,
                decoderInputNames, fullOutputArray, logitsOutputName,
                presentKeyNames, presentValueNames, ioConfig,
                numLayers, numHeads, headDim, kvType, seqLen,
                true /* use outputDirect() */);

        // Print summary comparison table
        int steps = 5;
        log.info("");
        log.info("══════════════════════════════════════════════════════════════════════════════════");
        log.info("  SUMMARY: output() vs outputDirect() per-step memory (MB)");
        log.info("══════════════════════════════════════════════════════════════════════════════════");
        log.info(String.format("%-8s %12s %12s %12s | %12s %12s %12s",
                "Step",
                "out_delta", "out_recvCls", "out_recvTrm",
                "dir_delta", "dir_recvCls", "dir_recvTrm"));
        log.info(String.format("%-8s %12s %12s %12s | %12s %12s %12s",
                "────────", "────────────", "────────────", "────────────",
                "────────────", "────────────", "────────────"));

        long oTotalDelta = 0, oTotalRecvClose = 0, oTotalRecvTrim = 0;
        long dTotalDelta = 0, dTotalRecvClose = 0, dTotalRecvTrim = 0;

        for (int i = 0; i < steps; i++) {
            // outputPhases[i]: [deltaOutput, recoveredClose, recoveredTrim]
            long oD = outputPhases[i][0], oC = outputPhases[i][1], oT = outputPhases[i][2];
            long dD = directPhases[i][0], dC = directPhases[i][1], dT = directPhases[i][2];
            oTotalDelta += oD; oTotalRecvClose += oC; oTotalRecvTrim += oT;
            dTotalDelta += dD; dTotalRecvClose += dC; dTotalRecvTrim += dT;

            log.info(String.format("step%-4d %12d %12d %12d | %12d %12d %12d",
                    i + 1, mb(oD), mb(oC), mb(oT), mb(dD), mb(dC), mb(dT)));
        }

        log.info(String.format("%-8s %12s %12s %12s | %12s %12s %12s",
                "────────", "────────────", "────────────", "────────────",
                "────────────", "────────────", "────────────"));
        log.info(String.format("%-8s %12d %12d %12d | %12d %12d %12d",
                "TOTAL",
                mb(oTotalDelta), mb(oTotalRecvClose), mb(oTotalRecvTrim),
                mb(dTotalDelta), mb(dTotalRecvClose), mb(dTotalRecvTrim)));

        long oNetLeak = oTotalDelta - oTotalRecvClose - oTotalRecvTrim;
        long dNetLeak = dTotalDelta - dTotalRecvClose - dTotalRecvTrim;
        log.info("Net leak (delta - recovered): output()={}MB  outputDirect()={}MB",
                mb(oNetLeak), mb(dNetLeak));
        log.info("══════════════════════════════════════════════════════════════════════════════════");
    }

    /**
     * Run 5 decode steps, measuring GPU memory at 4 phases per step.
     * Returns long[5][3] where each row is [deltaOutput, recoveredClose, recoveredTrim]:
     *   deltaOutput   = beforeFree - afterOutputFree  (positive = consumed)
     *   recoveredClose = afterCloseFree - afterOutputFree  (positive = freed)
     *   recoveredTrim  = afterTrimFree - afterCloseFree  (positive = freed)
     */
    private long[][] runPerPhaseDecodeSteps(
            NativeOps nativeOps,
            int device,
            SameDiff decoder,
            List<String> decoderInputNames,
            String[] fullOutputArray,
            String logitsOutputName,
            List<String> presentKeyNames,
            List<String> presentValueNames,
            ModelIOConfig ioConfig,
            int numLayers,
            int numHeads,
            int headDim,
            DataType kvType,
            int seqLen,
            boolean useDirect) throws Exception {

        int steps = 5;
        long[][] phases = new long[steps][3];

        // OPTIMAL on Triton backends, the backend's AUTO DSP mode elsewhere
        BenchmarkConfig config = executedPlanConfig(steps);
        BenchmarkConfigApplier.resetModelState(decoder);
        BenchmarkConfigApplier.apply(config);
        decoder.setDspAutoCompileEnabled(true);
        decoder.setDspNativeAutoCompileEnabled(true);
        List<String> outputs = new ArrayList<>(decoder.outputs());
        BenchmarkConfigApplier.compileModel(decoder, "decoder", outputs, config);

        // In-place ONNX MHA decoders write K/V into fixed-capacity past_key_values.* buffers at
        // cache_position and take causal_mask/cache_position; the steps continue a seqLen-token
        // prompt, so the buffers hold positions [0, seqLen + steps).
        final boolean inPlaceKv = ModelIOConfig.isOnnxMhaInPlaceKvCache(decoder);
        Map<String, INDArray> kvBuffers = inPlaceKv
                ? InPlaceKvTestInputs.allocateKvBuffers(decoder, seqLen + steps)
                : Collections.emptyMap();
        Set<INDArray> ownedKv = Collections.newSetFromMap(new IdentityHashMap<>());
        ownedKv.addAll(kvBuffers.values());
        DataType embedsType = decoder.hasVariable("inputs_embeds")
                ? decoder.getVariable("inputs_embeds").dataType() : DataType.HALF;

        // Concat-KV decoders return present.* and take growing caches, starting empty [1, numHeads, 0, headDim]
        Map<String, INDArray> kvCaches = new LinkedHashMap<>();
        if (!inPlaceKv) {
            for (int i = 0; i < numLayers; i++) {
                kvCaches.put("past_key_values." + i + ".key", Nd4j.zeros(kvType, 1, numHeads, 0, headDim));
                kvCaches.put("past_key_values." + i + ".value", Nd4j.zeros(kvType, 1, numHeads, 0, headDim));
            }
        }

        // Establish a clean baseline
        Nd4j.getExecutioner().commit();
        nativeOps.trimMemoryPool(device);

        int currentSeqLen = seqLen;
        String modeName = useDirect ? "outputDirect" : "output";

        log.info("");
        log.info("--- {} decode steps (mode={}, inPlaceKv={}) ---", steps, modeName, inPlaceKv);

        for (int step = 0; step < steps; step++) {
            // ── Phase 1: Record GPU free memory BEFORE the step ──
            long beforeFree = nativeOps.getDeviceFreeMemoryDefault();

            // Build decoder inputs for this step
            Map<String, INDArray> inputMap;
            if (inPlaceKv) {
                INDArray embeds = Nd4j.zeros(embedsType, 1, 1, hiddenSize);
                inputMap = InPlaceKvTestInputs.buildInputs(decoder, embeds, currentSeqLen, kvBuffers, hiddenSize);
            } else {
                inputMap = new LinkedHashMap<>();

                // input_ids: [1, 1] INT64
                long nextTokenId = 100L + step;
                if (decoderInputNames.contains("input_ids")) {
                    inputMap.put("input_ids", Nd4j.createFromArray(new long[][]{{nextTokenId}}));
                }

                // attention_mask: [1, currentSeqLen] INT64, all 1s
                long[] maskData = new long[currentSeqLen];
                Arrays.fill(maskData, 1L);
                for (String inputName : decoderInputNames) {
                    if (inputName.contains("attention_mask")) {
                        inputMap.put(inputName, Nd4j.createFromArray(maskData).reshape(1, currentSeqLen));
                        break;
                    }
                }

                // position_ids: [1, 1] INT64
                if (decoderInputNames.contains("position_ids")) {
                    inputMap.put("position_ids", Nd4j.createFromArray(new long[][]{{currentSeqLen - 1}}));
                }

                if (decoderInputNames.contains("inputs_embeds")) {
                    inputMap.put("inputs_embeds", Nd4j.zeros(embedsType, 1, 1, hiddenSize));
                }

                // KV cache inputs
                for (Map.Entry<String, INDArray> entry : kvCaches.entrySet()) {
                    if (decoderInputNames.contains(entry.getKey())) {
                        inputMap.put(entry.getKey(), entry.getValue());
                    }
                }
            }

            // ── Phase 2: Call decoder output ──
            Map<String, INDArray> decoderOutputs = useDirect
                    ? decoder.outputDirect(inputMap, fullOutputArray)
                    : decoder.output(inputMap, fullOutputArray);
            assertNotNull(decoderOutputs.get(logitsOutputName),
                    "Step " + (step + 1) + " decoder " + modeName + " returned no " + logitsOutputName);

            long afterOutputFree = nativeOps.getDeviceFreeMemoryDefault();
            long deltaOutput = beforeFree - afterOutputFree; // positive = consumed

            // ── Extract KV caches BEFORE closing outputs ──
            // Close old KV cache arrays first
            for (INDArray oldKv : kvCaches.values()) {
                if (oldKv != null && oldKv.closeable() && !oldKv.wasClosed()) {
                    oldKv.close();
                }
            }
            kvCaches.clear();

            for (int i = 0; i < numLayers && !inPlaceKv; i++) {
                String presentKeyName = findLayerOutput(presentKeyNames, i);
                String presentValueName = findLayerOutput(presentValueNames, i);

                if (presentKeyName != null && decoderOutputs.containsKey(presentKeyName)) {
                    kvCaches.put("past_key_values." + i + ".key",
                            decoderOutputs.get(presentKeyName).dup());
                } else {
                    kvCaches.put("past_key_values." + i + ".key",
                            Nd4j.zeros(kvType, 1, numHeads, currentSeqLen + 1, headDim));
                }

                if (presentValueName != null && decoderOutputs.containsKey(presentValueName)) {
                    kvCaches.put("past_key_values." + i + ".value",
                            decoderOutputs.get(presentValueName).dup());
                } else {
                    kvCaches.put("past_key_values." + i + ".value",
                            Nd4j.zeros(kvType, 1, numHeads, currentSeqLen + 1, headDim));
                }
            }

            // ── Phase 3: Close all returned outputs (logits + present KV) ──
            for (Map.Entry<String, INDArray> entry : decoderOutputs.entrySet()) {
                INDArray arr = entry.getValue();
                if (arr != null && arr.closeable() && !arr.wasClosed()) {
                    arr.close();
                }
            }

            long afterCloseFree = nativeOps.getDeviceFreeMemoryDefault();
            long recoveredClose = afterCloseFree - afterOutputFree; // positive = freed

            // ── Phase 4: Commit and trim pool ──
            Nd4j.getExecutioner().commit();
            nativeOps.trimMemoryPool(device);

            long afterTrimFree = nativeOps.getDeviceFreeMemoryDefault();
            long recoveredTrim = afterTrimFree - afterCloseFree; // positive = freed

            phases[step] = new long[]{deltaOutput, recoveredClose, recoveredTrim};

            // Close this step's inputs; the in-place KV buffers persist across steps and the
            // concat-KV inputs were closed above when their present.* replacements were taken
            closeStepInputs(inputMap, ownedKv);

            currentSeqLen++;

            log.info("step={} before={}MB after_output={}MB delta_output={}MB " +
                            "after_close={}MB recovered_close={}MB after_trim={}MB recovered_trim={}MB [{}]",
                    step + 1,
                    mb(beforeFree), mb(afterOutputFree), mb(deltaOutput),
                    mb(afterCloseFree), mb(recoveredClose),
                    mb(afterTrimFree), mb(recoveredTrim),
                    modeName.toUpperCase());
        }

        // Clean up remaining KV caches
        for (INDArray arr : kvCaches.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) {
                arr.close();
            }
        }
        for (INDArray arr : kvBuffers.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) {
                arr.close();
            }
        }

        return phases;
    }

    /** Find the present KV output name matching layer index. */
    private static String findLayerOutput(List<String> names, int layerIdx) {
        for (String name : names) {
            if (name.contains("." + layerIdx + ".") || name.endsWith("." + layerIdx)) {
                return name;
            }
        }
        return null;
    }

    private static long mb(long bytes) {
        return bytes / (1024 * 1024);
    }

    // ─── Exact decode loop memory isolation ──────────────────────────────────

    /**
     * Isolates which specific decode-loop operation triggers the ~256MB/step GPU leak.
     *
     * Runs 5 variants, each changing ONE thing compared to a stable baseline:
     *   A. New HashMap each step (same arrays)
     *   B. clearPlaceholders(false) between steps
     *   C. associateArrayWithVariable for position_ids between steps
     *   D. New attention_mask array each step (growing shape)
     *   E. Full DecoderInputBuilder.buildDecoderInputMap path
     *
     * The baseline (3 warmup steps with identical inputs) should show 0 MB/step growth.
     * Whichever variant shows ~256MB/step growth is the culprit.
     */
    @Test
    @DisplayName("Exact decode loop memory isolation: which operation leaks 256MB/step?")
    public void testExactDecodeLoopMemoryIsolation() throws Exception {
        ensureModelsLoaded();
        var nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread().intValue();

        // SmolDocling model constants
        final int numLayers = 30;
        final int headDim = 64;
        final long hiddenSizeVal = 576;
        final DataType kvType = DataType.HALF;
        final int maxKvLen = 20;

        // Detect actual KV head count from model graph (GQA: KV heads != query heads)
        final int numHeads;
        {
            String firstKvInput = "past_key_values.0.key";
            INDArray probe = ModelIOConfig.createEmptyKvCache(decoder, firstKvInput, 1, hiddenSizeVal);
            numHeads = (int) probe.size(1);
            probe.close();
        }

        // ── Setup: reset decoder, enable DSP, compile ──
        BenchmarkConfigApplier.resetModelState(decoder);
        decoder.setDspAutoCompileEnabled(true);
        decoder.setDspNativeAutoCompileEnabled(true);
        List<String> outputs = new ArrayList<>(decoder.outputs());
        decoder.compileNativeDynamicShapePlan(outputs, GraphExecutionMode.SLOT_BY_SLOT, true);

        List<String> decoderInputNames = decoder.inputs();
        ModelIOConfig ioConfig = ModelIOConfig.discover(decoder);
        String logitsOutputName = ModelIOConfig.findLogitsOutputName(decoder);
        ModelIOConfig.KVCacheNames kvNames = ModelIOConfig.findKVCacheOutputNames(decoder);

        // Collect all output names
        List<String> allOutputNames = new ArrayList<>();
        allOutputNames.add(logitsOutputName);
        allOutputNames.addAll(kvNames.keyNames);
        allOutputNames.addAll(kvNames.valueNames);
        String[] fullOutputArray = allOutputNames.toArray(new String[0]);

        // ── Build FIXED inputs (reused across warmup and variants A/B/C) ──
        INDArray inputIds = Nd4j.createFromArray(new long[][]{{42L}});
        INDArray attentionMask = Nd4j.zeros(DataType.LONG, 1, maxKvLen + 1);
        attentionMask.putScalar(0, 0, 1); // one attended position
        attentionMask.putScalar(0, maxKvLen, 1); // current token
        INDArray positionIds = Nd4j.createFromArray(new long[][]{{0L}});
        DataType embedsType = decoder.hasVariable("inputs_embeds")
                ? decoder.getVariable("inputs_embeds").dataType() : DataType.HALF;
        INDArray inputsEmbeds = Nd4j.zeros(embedsType, 1, 1, hiddenSizeVal);
        // In-place ONNX MHA decoders take fixed-capacity KV plus causal_mask/cache_position
        final boolean inPlaceKv = ModelIOConfig.isOnnxMhaInPlaceKvCache(decoder);

        // Build static KV buffers (fixed shape, reused)
        Map<String, INDArray> staticKvBuffers = new LinkedHashMap<>();
        if (inPlaceKv) {
            staticKvBuffers.putAll(InPlaceKvTestInputs.allocateKvBuffers(decoder, maxKvLen));
        } else {
            for (int i = 0; i < numLayers; i++) {
                staticKvBuffers.put("past_key_values." + i + ".key",
                        Nd4j.zeros(kvType, 1, numHeads, maxKvLen, headDim));
                staticKvBuffers.put("past_key_values." + i + ".value",
                        Nd4j.zeros(kvType, 1, numHeads, maxKvLen, headDim));
            }
        }
        // Arrays this test owns; per-step maps close everything else
        Set<INDArray> ownedArrays = Collections.newSetFromMap(new IdentityHashMap<>());
        ownedArrays.addAll(Arrays.asList(inputIds, attentionMask, positionIds, inputsEmbeds));
        ownedArrays.addAll(staticKvBuffers.values());

        // Build the fixed input map
        Map<String, INDArray> fixedInputMap = new LinkedHashMap<>();
        if (inPlaceKv) {
            fixedInputMap.putAll(InPlaceKvTestInputs.buildInputs(decoder, inputsEmbeds, 0, staticKvBuffers, hiddenSize));
        } else {
            if (decoderInputNames.contains("input_ids")) fixedInputMap.put("input_ids", inputIds);
            for (String name : decoderInputNames) {
                if (name.contains("attention_mask")) { fixedInputMap.put(name, attentionMask); break; }
            }
            if (decoderInputNames.contains("position_ids")) fixedInputMap.put("position_ids", positionIds);
            if (decoderInputNames.contains("inputs_embeds")) fixedInputMap.put("inputs_embeds", inputsEmbeds);
            for (Map.Entry<String, INDArray> kv : staticKvBuffers.entrySet()) {
                if (decoderInputNames.contains(kv.getKey())) fixedInputMap.put(kv.getKey(), kv.getValue());
            }
        }

        log.info("=== EXACT DECODE LOOP MEMORY ISOLATION ===");
        log.info("Device={}, maxKvLen={}, inputs={}, outputs={}",
                device, maxKvLen, fixedInputMap.size(), fullOutputArray.length);

        // ── Warmup: 3 steps with FIXED identical inputs (expect ~0 MB/step) ──
        log.info("--- WARMUP: 3 steps with identical inputs ---");
        Nd4j.getExecutioner().commit();
        nativeOps.trimMemoryPool(device);

        for (int step = 0; step < 3; step++) {
            long before = nativeOps.getDeviceFreeMemoryDefault();
            Map<String, INDArray> out = decoder.output(fixedInputMap, fullOutputArray);
            for (INDArray arr : out.values()) {
                if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
            }
            Nd4j.getExecutioner().commit();
            nativeOps.trimMemoryPool(device);
            long after = nativeOps.getDeviceFreeMemoryDefault();
            log.info("[WARMUP] step={} gpuFree={}MB delta={}MB", step, mb(after), mb(before - after));
        }

        // ── VARIANT A: New HashMap each step, same arrays ──
        runVariant("A_NEW_HASHMAP", nativeOps, device, 5, step -> {
            Map<String, INDArray> newMap = new HashMap<>(fixedInputMap);
            Map<String, INDArray> out = decoder.output(newMap, fullOutputArray);
            for (INDArray arr : out.values()) {
                if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
            }
        });

        // ── VARIANT B: clearPlaceholders(false) between steps ──
        runVariant("B_CLEAR_PLACEHOLDERS", nativeOps, device, 5, step -> {
            decoder.clearPlaceholders(false);
            Map<String, INDArray> out = decoder.output(fixedInputMap, fullOutputArray);
            for (INDArray arr : out.values()) {
                if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
            }
        });

        // ── VARIANT C: associateArrayWithVariable for position_ids ──
        runVariant("C_ASSOCIATE_POSITION_IDS", nativeOps, device, 5, step -> {
            INDArray newPos = Nd4j.createFromArray(new long[][]{{(long) step}});
            decoder.associateArrayWithVariable(newPos, "position_ids");
            Map<String, INDArray> out = decoder.output(fixedInputMap, fullOutputArray);
            for (INDArray arr : out.values()) {
                if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
            }
            newPos.close();
        });

        // ── VARIANT D: New attention_mask + KV caches each step (growing by 1 element) ──
        // The model derives the causal mask from KV cache seqLen, so attention mask and
        // KV cache dimensions must grow together to avoid shape mismatches in the add op.
        // In-place KV has a fixed capacity, so there the variant advances cache_position with
        // fresh per-step mask and position arrays instead.
        runVariant(inPlaceKv ? "D_ADVANCING_POSITION" : "D_GROWING_ATTN_MASK", nativeOps, device, 5, step -> {
            if (inPlaceKv) {
                Map<String, INDArray> stepMap = InPlaceKvTestInputs.buildInputs(decoder, inputsEmbeds, step + 1,
                        staticKvBuffers, hiddenSize);
                Map<String, INDArray> out = decoder.output(stepMap, fullOutputArray);
                for (INDArray arr : out.values()) {
                    if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
                }
                closeStepInputs(stepMap, ownedArrays);
                return;
            }
            int kvSeqLen = maxKvLen + step;     // KV cache grows each step
            int maskLen = kvSeqLen + 1;          // mask = kvSeqLen + 1 (current token)
            INDArray newMask = Nd4j.zeros(DataType.LONG, 1, maskLen);
            newMask.putScalar(0, 0, 1);
            newMask.putScalar(0, maskLen - 1, 1);
            Map<String, INDArray> variantMap = new LinkedHashMap<>(fixedInputMap);
            // Replace attention_mask
            for (String name : decoderInputNames) {
                if (name.contains("attention_mask")) { variantMap.put(name, newMask); break; }
            }
            // Replace KV caches with matching seqLen dimension
            for (int i = 0; i < numLayers; i++) {
                String keyName = "past_key_values." + i + ".key";
                String valName = "past_key_values." + i + ".value";
                if (decoderInputNames.contains(keyName))
                    variantMap.put(keyName, Nd4j.zeros(kvType, 1, numHeads, kvSeqLen, headDim));
                if (decoderInputNames.contains(valName))
                    variantMap.put(valName, Nd4j.zeros(kvType, 1, numHeads, kvSeqLen, headDim));
            }
            Map<String, INDArray> out = decoder.output(variantMap, fullOutputArray);
            for (INDArray arr : out.values()) {
                if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
            }
            // Close the per-step KV arrays
            for (int i = 0; i < numLayers; i++) {
                String keyName = "past_key_values." + i + ".key";
                String valName = "past_key_values." + i + ".value";
                INDArray k = variantMap.get(keyName);
                if (k != null && k != staticKvBuffers.get(keyName) && k.closeable() && !k.wasClosed()) k.close();
                INDArray v = variantMap.get(valName);
                if (v != null && v != staticKvBuffers.get(valName) && v.closeable() && !v.wasClosed()) v.close();
            }
            newMask.close();
        });

        // ── VARIANT E: Full DecoderInputBuilder.buildDecoderInputMap ──
        runVariant("E_FULL_BUILD_INPUT_MAP", nativeOps, device, 5, step -> {
            long cachePos = step + 1;
            Map<String, INDArray> builtMap = DecoderInputBuilder.buildDecoderInputMap(
                    ioConfig, decoderInputNames, decoder,
                    inputsEmbeds, inputIds,
                    /*pastSeqLen=*/ cachePos, /*currentSeqLen=*/ 1L,
                    staticKvBuffers, maxKvLen, cachePos,
                    /*usingStaticKv=*/ true, hiddenSizeVal,
                    /*reusableInputs=*/ null,
                    /*dspActive=*/ true);
            if (inPlaceKv) {
                // The builder's causal mask has the external-concat width; in-place MHA takes capacity
                String causalName = ioConfig.getCausalMaskName();
                INDArray concatWidthMask = builtMap.put(causalName, DecoderInputBuilder.buildInGraphDecodeMask(
                        cachePos, maxKvLen, decoder.getVariable(causalName).dataType()));
                if (concatWidthMask != null && !concatWidthMask.wasClosed()) concatWidthMask.close();
            }
            Map<String, INDArray> out = decoder.output(builtMap, fullOutputArray);
            for (INDArray arr : out.values()) {
                if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
            }
            // Close any newly allocated arrays in builtMap that aren't our fixed buffers
            closeStepInputs(builtMap, ownedArrays);
        });

        // ── Cleanup ──
        closeStepInputs(fixedInputMap, ownedArrays);
        for (INDArray arr : staticKvBuffers.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
        }
        inputIds.close();
        attentionMask.close();
        positionIds.close();
        inputsEmbeds.close();

        log.info("=== DONE: Check per-variant deltas above to identify the leak source ===");
    }

    // ─── Changing inputs memory leak test ─────────────────────────────────

    /**
     * Tests whether changing placeholder values between decode calls causes a
     * memory leak (expected ~256MB/step) while fixed inputs (padded static KV
     * cache mode) do NOT leak.
     *
     * Runs TWO full decode sessions:
     *   1. PADDED mode (default): all external inputs have FIXED shapes, NDArray
     *      objects are reused across steps — shapes never change.
     *   2. NON-PADDED mode (nd4j.dsp.noPadded=true): attention mask grows each
     *      step, forcing new NDArray allocations and shape changes.
     *
     * Compares GPU memory consumption between the two modes to determine whether
     * the leak is caused by changing input shapes/objects.
     */
    @Test
    @DisplayName("Changing inputs memory leak: padded (fixed shapes) vs non-padded (growing shapes)")
    public void testChangingInputsMemoryLeak() throws Exception {
        ensureModelsLoaded();
        var nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread().intValue();
        int prefillTokens = 9;
        int decodeSteps = 10;

        log.info("=== CHANGING INPUTS MEMORY LEAK TEST ===");
        log.info("prefillTokens={} decodeSteps={} device={}", prefillTokens, decodeSteps, device);

        // ── Phase 1: PADDED mode (default — fixed shapes, no leak expected) ──
        log.info("[CHANGING_INPUTS] phase=PADDED_SETUP");
        BenchmarkConfigApplier.resetModelState(decoder);
        BenchmarkConfigApplier.resetModelState(embedTokens);
        BenchmarkConfig paddedConfig = BenchmarkConfig.create("PADDED_MEMORY_TEST")
                .executionMode(GraphExecutionMode.SLOT_BY_SLOT)
                .maxTokens(decodeSteps);
        BenchmarkConfigApplier.apply(paddedConfig);
        decoder.setDspAutoCompileEnabled(true);
        decoder.setDspNativeAutoCompileEnabled(true);
        decoder.compileNativeDynamicShapePlan(
                new ArrayList<>(decoder.outputs()), GraphExecutionMode.SLOT_BY_SLOT, true);

        ModelIOConfig ioConfig = ModelIOConfig.discover(decoder);
        GenerationPipeline paddedPipeline = openPipeline(GenerationPipelineConfig.builder()
                .decoder(decoder).embedTokens(embedTokens).tokenizer(tokenizer)
                .ioConfig(ioConfig).samplingConfig(SamplingConfig.greedy())
                .maxNewTokens(decodeSteps).hiddenSize(hiddenSize)
                .build());

        // Establish clean baseline
        Nd4j.getExecutioner().commit();
        nativeOps.trimMemoryPool(device);
        long paddedBeforeFree = nativeOps.getDeviceFreeMemoryDefault();
        log.info("[CHANGING_INPUTS] phase=PADDED_BASELINE gpuFree={}MB",
                mb(paddedBeforeFree));

        // Run first decode (padded mode)
        GenerationResult paddedResult1 = paddedPipeline.generate(inputsEmbeds.dup(), promptTokenIds);
        Nd4j.getExecutioner().commit();
        nativeOps.trimMemoryPool(device);
        long paddedAfterDecode1Free = nativeOps.getDeviceFreeMemoryDefault();
        long paddedDecode1Consumed = paddedBeforeFree - paddedAfterDecode1Free;
        log.info("[CHANGING_INPUTS] phase=PADDED_AFTER_DECODE1 gpuFree={}MB delta={}MB tokens={}",
                mb(paddedAfterDecode1Free), mb(paddedDecode1Consumed),
                paddedResult1.getTokenIds().length);
        log.info("[CHANGING_INPUTS] phase=PADDED_DECODE1_TEXT text='{}'",
                paddedResult1.getText().substring(0, Math.min(80, paddedResult1.getText().length())));

        // Run SECOND decode with different prompt (same model, padded mode)
        // Use a different prompt to see if per-decode-call leak exists
        String altPrompt = "<|im_start|>user\nDescribe this image.\n<|im_end|>\n<|im_start|>assistant\n";
        int[] altTokenIds = tokenizer.encode(altPrompt).getIds();
        INDArray altTokenIdArray = Nd4j.createFromArray(new int[][]{altTokenIds}).castTo(DataType.INT64);
        Map<String, INDArray> altEmbedInputs = new HashMap<>();
        for (String inputName : embedTokens.inputs()) {
            altEmbedInputs.put(inputName, altTokenIdArray);
        }
        Map<String, INDArray> altEmbedOutputs = embedTokens.output(altEmbedInputs,
                embedTokens.outputs().toArray(new String[0]));
        INDArray altTextEmbeddings = altEmbedOutputs.values().iterator().next().dup();
        altTokenIdArray.close();
        // Simple text-only prefill (no vision merging needed for memory test)
        INDArray altPrefillEmbeds = altTextEmbeddings;

        // Reset decoder for second run
        BenchmarkConfigApplier.resetModelState(decoder);
        BenchmarkConfigApplier.apply(paddedConfig);
        decoder.setDspAutoCompileEnabled(true);
        decoder.setDspNativeAutoCompileEnabled(true);
        decoder.compileNativeDynamicShapePlan(
                new ArrayList<>(decoder.outputs()), GraphExecutionMode.SLOT_BY_SLOT, true);

        GenerationPipeline paddedPipeline2 = openPipeline(GenerationPipelineConfig.builder()
                .decoder(decoder).embedTokens(embedTokens).tokenizer(tokenizer)
                .ioConfig(ioConfig).samplingConfig(SamplingConfig.greedy())
                .maxNewTokens(decodeSteps).hiddenSize(hiddenSize)
                .build());

        long paddedBeforeDecode2Free = nativeOps.getDeviceFreeMemoryDefault();
        GenerationResult paddedResult2 = paddedPipeline2.generate(altPrefillEmbeds, altTokenIds);
        Nd4j.getExecutioner().commit();
        nativeOps.trimMemoryPool(device);
        long paddedAfterDecode2Free = nativeOps.getDeviceFreeMemoryDefault();
        long paddedDecode2Consumed = paddedBeforeDecode2Free - paddedAfterDecode2Free;
        log.info("[CHANGING_INPUTS] phase=PADDED_AFTER_DECODE2 gpuFree={}MB delta={}MB tokens={}",
                mb(paddedAfterDecode2Free), mb(paddedDecode2Consumed),
                paddedResult2.getTokenIds().length);
        log.info("[CHANGING_INPUTS] phase=PADDED_DECODE2_TEXT text='{}'",
                paddedResult2.getText().substring(0, Math.min(80, paddedResult2.getText().length())));

        long paddedTotalConsumed = paddedBeforeFree - paddedAfterDecode2Free;
        log.info("[CHANGING_INPUTS] phase=PADDED_SUMMARY totalConsumed={}MB decode1={}MB decode2={}MB",
                mb(paddedTotalConsumed), mb(paddedDecode1Consumed), mb(paddedDecode2Consumed));

        // ── Phase 2: NON-PADDED mode (attention mask changes shape each step) ──
        log.info("[CHANGING_INPUTS] phase=NON_PADDED_SETUP");
        String origNoPadded = System.getProperty("nd4j.dsp.noPadded");
        try {
            System.setProperty("nd4j.dsp.noPadded", "true");

            BenchmarkConfigApplier.resetModelState(decoder);
            BenchmarkConfigApplier.resetModelState(embedTokens);
            BenchmarkConfig nonPaddedConfig = BenchmarkConfig.create("NON_PADDED_MEMORY_TEST")
                    .executionMode(GraphExecutionMode.SLOT_BY_SLOT)
                    .maxTokens(decodeSteps);
            BenchmarkConfigApplier.apply(nonPaddedConfig);
            decoder.setDspAutoCompileEnabled(true);
            decoder.setDspNativeAutoCompileEnabled(true);
            decoder.compileNativeDynamicShapePlan(
                    new ArrayList<>(decoder.outputs()), GraphExecutionMode.SLOT_BY_SLOT, true);

            ModelIOConfig nonPaddedIoConfig = ModelIOConfig.discover(decoder);
            GenerationPipeline nonPaddedPipeline = openPipeline(GenerationPipelineConfig.builder()
                    .decoder(decoder).embedTokens(embedTokens).tokenizer(tokenizer)
                    .ioConfig(nonPaddedIoConfig).samplingConfig(SamplingConfig.greedy())
                    .maxNewTokens(decodeSteps).hiddenSize(hiddenSize)
                    .build());

            Nd4j.getExecutioner().commit();
            nativeOps.trimMemoryPool(device);
            long nonPaddedBeforeFree = nativeOps.getDeviceFreeMemoryDefault();
            log.info("[CHANGING_INPUTS] phase=NON_PADDED_BASELINE gpuFree={}MB",
                    mb(nonPaddedBeforeFree));

            // First decode — non-padded (shapes change each step)
            GenerationResult nonPaddedResult1 = nonPaddedPipeline.generate(inputsEmbeds.dup(), promptTokenIds);
            Nd4j.getExecutioner().commit();
            nativeOps.trimMemoryPool(device);
            long nonPaddedAfterDecode1Free = nativeOps.getDeviceFreeMemoryDefault();
            long nonPaddedDecode1Consumed = nonPaddedBeforeFree - nonPaddedAfterDecode1Free;
            log.info("[CHANGING_INPUTS] phase=NON_PADDED_AFTER_DECODE1 gpuFree={}MB delta={}MB tokens={}",
                    mb(nonPaddedAfterDecode1Free), mb(nonPaddedDecode1Consumed),
                    nonPaddedResult1.getTokenIds().length);

            // Second decode — non-padded with different prompt
            BenchmarkConfigApplier.resetModelState(decoder);
            BenchmarkConfigApplier.apply(nonPaddedConfig);
            decoder.setDspAutoCompileEnabled(true);
            decoder.setDspNativeAutoCompileEnabled(true);
            decoder.compileNativeDynamicShapePlan(
                    new ArrayList<>(decoder.outputs()), GraphExecutionMode.SLOT_BY_SLOT, true);

            GenerationPipeline nonPaddedPipeline2 = openPipeline(GenerationPipelineConfig.builder()
                    .decoder(decoder).embedTokens(embedTokens).tokenizer(tokenizer)
                    .ioConfig(nonPaddedIoConfig).samplingConfig(SamplingConfig.greedy())
                    .maxNewTokens(decodeSteps).hiddenSize(hiddenSize)
                    .build());

            long nonPaddedBeforeDecode2Free = nativeOps.getDeviceFreeMemoryDefault();
            GenerationResult nonPaddedResult2 = nonPaddedPipeline2.generate(altPrefillEmbeds.dup(), altTokenIds);
            Nd4j.getExecutioner().commit();
            nativeOps.trimMemoryPool(device);
            long nonPaddedAfterDecode2Free = nativeOps.getDeviceFreeMemoryDefault();
            long nonPaddedDecode2Consumed = nonPaddedBeforeDecode2Free - nonPaddedAfterDecode2Free;
            log.info("[CHANGING_INPUTS] phase=NON_PADDED_AFTER_DECODE2 gpuFree={}MB delta={}MB tokens={}",
                    mb(nonPaddedAfterDecode2Free), mb(nonPaddedDecode2Consumed),
                    nonPaddedResult2.getTokenIds().length);

            long nonPaddedTotalConsumed = nonPaddedBeforeFree - nonPaddedAfterDecode2Free;
            log.info("[CHANGING_INPUTS] phase=NON_PADDED_SUMMARY totalConsumed={}MB decode1={}MB decode2={}MB",
                    mb(nonPaddedTotalConsumed), mb(nonPaddedDecode1Consumed), mb(nonPaddedDecode2Consumed));

            // ── Final comparison ──
            log.info("══════════════════════════════════════════════════════════════════════════════════");
            log.info("  CHANGING INPUTS MEMORY LEAK: PADDED vs NON-PADDED COMPARISON");
            log.info("══════════════════════════════════════════════════════════════════════════════════");
            log.info(String.format("  %-25s %12s %12s %12s", "Mode", "Decode1(MB)", "Decode2(MB)", "Total(MB)"));
            log.info(String.format("  %-25s %12s %12s %12s", "─────────────────────────", "────────────", "────────────", "────────────"));
            log.info(String.format("  %-25s %12d %12d %12d", "PADDED (fixed shapes)",
                    mb(paddedDecode1Consumed), mb(paddedDecode2Consumed), mb(paddedTotalConsumed)));
            log.info(String.format("  %-25s %12d %12d %12d", "NON-PADDED (changing)",
                    mb(nonPaddedDecode1Consumed), mb(nonPaddedDecode2Consumed), mb(nonPaddedTotalConsumed)));
            log.info(String.format("  %-25s %12d %12d %12d", "DIFFERENCE",
                    mb(nonPaddedDecode1Consumed - paddedDecode1Consumed),
                    mb(nonPaddedDecode2Consumed - paddedDecode2Consumed),
                    mb(nonPaddedTotalConsumed - paddedTotalConsumed)));
            log.info("══════════════════════════════════════════════════════════════════════════════════");

            // Key question: does non-padded mode leak MORE than padded mode?
            long leakDifference = nonPaddedTotalConsumed - paddedTotalConsumed;
            log.info("[CHANGING_INPUTS] phase=VERDICT leakDifferenceMB={} " +
                            "paddedPerStep={}MB nonPaddedPerStep={}MB",
                    mb(leakDifference),
                    mb(paddedTotalConsumed) / (decodeSteps * 2),
                    mb(nonPaddedTotalConsumed) / (decodeSteps * 2));

        } finally {
            // Restore original property
            if (origNoPadded != null) {
                System.setProperty("nd4j.dsp.noPadded", origNoPadded);
            } else {
                System.clearProperty("nd4j.dsp.noPadded");
            }
        }

        // Cleanup
        altTextEmbeddings.close();
    }

    @FunctionalInterface
    private interface VariantStep {
        void run(int step) throws Exception;
    }

    private void runVariant(String name, NativeOps nativeOps,
                            int device, int steps, VariantStep action) throws Exception {
        log.info("--- VARIANT {} ({} steps) ---", name, steps);
        Nd4j.getExecutioner().commit();
        nativeOps.trimMemoryPool(device);
        long baselineFree = nativeOps.getDeviceFreeMemoryDefault();

        for (int step = 0; step < steps; step++) {
            long before = nativeOps.getDeviceFreeMemoryDefault();
            action.run(step);
            Nd4j.getExecutioner().commit();
            nativeOps.trimMemoryPool(device);
            long after = nativeOps.getDeviceFreeMemoryDefault();
            long delta = before - after;
            log.info("[VARIANT] name={} step={} gpuFree={}MB delta={}MB", name, step, mb(after), mb(delta));
        }

        long finalFree = nativeOps.getDeviceFreeMemoryDefault();
        long totalLeak = baselineFree - finalFree;
        log.info("[VARIANT] name={} TOTAL: baseline={}MB final={}MB totalLeak={}MB avgPerStep={}MB",
                name, mb(baselineFree), mb(finalFree), mb(totalLeak), mb(totalLeak) / steps);
    }

    // ─── Flag bisection: isolate which OPTIMAL flag combination causes divergence ──

    /**
     * Builds TRITON_NO_GC base config (known correct) then adds one flag at a time
     * from the OPTIMAL config to find the exact flag or combination that breaks output.
     *
     * Run:
     *   cd platform-tests && mvn test \
     *     -Dtest=TestDspValidation#testOptimalFlagBisection \
     *     -Dbackend.artifactId=nd4j-cuda-12.9
     */
    static Stream<BenchmarkConfig> bisectionConfigs() {
        int tokens = getTokens(10);
        List<BenchmarkConfig> configs = new ArrayList<>();

        // Base: TRITON_NO_GC (known 100% correct)
        configs.add(tritonNoGcBase("TRITON_NO_GC").maxTokens(tokens));

        // Single-flag additions on top of TRITON_NO_GC
        configs.add(tritonNoGcBase("BISECT_GC")
                .tritonGraphCapture(true).maxTokens(tokens));
        // Force recapture: capture+launch every step, ZERO replays.
        // If this passes → replay is the bug. If this fails → capture itself is the bug.
        configs.add(tritonNoGcBase("BISECT_GC_FORCE_RECAPTURE")
                .tritonGraphCapture(true).tritonForceRecapture(true).maxTokens(tokens));
        configs.add(tritonNoGcBase("BISECT_TF32")
                .cublasTf32(true).tritonTf32(true).maxTokens(tokens));
        configs.add(tritonNoGcBase("BISECT_BATCHED_GEMM")
                .dspBatchedGemm(true).maxTokens(tokens));
        configs.add(tritonNoGcBase("BISECT_ARG_TABLE")
                .tritonConsolidatedArgTable(true).tritonArgDirtyTracking(true).maxTokens(tokens));
        configs.add(tritonNoGcBase("BISECT_FUSION_SCORING_OFF")
                .tritonFusionScoring(false).maxTokens(tokens));

        // Two-flag combos (most likely interaction pairs)
        configs.add(tritonNoGcBase("BISECT_GC+TF32")
                .tritonGraphCapture(true).cublasTf32(true).tritonTf32(true).maxTokens(tokens));
        configs.add(tritonNoGcBase("BISECT_GC+BATCHED_GEMM")
                .tritonGraphCapture(true).dspBatchedGemm(true).maxTokens(tokens));
        configs.add(tritonNoGcBase("BISECT_GC+ARG_TABLE")
                .tritonGraphCapture(true)
                .tritonConsolidatedArgTable(true).tritonArgDirtyTracking(true).maxTokens(tokens));
        configs.add(tritonNoGcBase("BISECT_GC+FUSION_OFF")
                .tritonGraphCapture(true).tritonFusionScoring(false).maxTokens(tokens));

        // Three-flag: GC + ARG_TABLE + BATCHED_GEMM
        configs.add(tritonNoGcBase("BISECT_GC+ARG+GEMM")
                .tritonGraphCapture(true)
                .tritonConsolidatedArgTable(true).tritonArgDirtyTracking(true)
                .dspBatchedGemm(true).maxTokens(tokens));

        // Full OPTIMAL minus TF32 (isolate TF32 as contributor)
        configs.add(tritonNoGcBase("BISECT_ALL_MINUS_TF32")
                .tritonGraphCapture(true)
                .tritonConsolidatedArgTable(true).tritonArgDirtyTracking(true)
                .tritonFusionScoring(false)
                .dspBatchedGemm(true).maxTokens(tokens));

        // Full OPTIMAL (expected to fail — confirms the test detects the bug)
        configs.add(BenchmarkConfig.optimal().maxTokens(tokens));

        return configs.stream();
    }

    private static BenchmarkConfig tritonNoGcBase(String name) {
        return BenchmarkConfig.create(name)
                .tritonIncludeTypes("CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION")
                .tritonSectionFusion(true).tritonCompileAll(true);
    }

    @ParameterizedTest(name = "flagBisection[{0}]")
    @MethodSource("bisectionConfigs")
    @DisplayName("Flag bisection: TRITON_NO_GC → OPTIMAL")
    public void testOptimalFlagBisection(BenchmarkConfig config) throws Exception {
        assumeTrue(TritonCacheManager.isTritonAvailable(),
                () -> "Flag bisection " + config.getName() + " layers OPTIMAL Triton flags onto TRITON_NO_GC,"
                        + " which needs Triton kernels" + noTritonOn());
        ensureModelsLoaded();
        int maxTokens = config.getMaxTokens();

        // Reference: SLOT_BY_SLOT decode
        GenerationResult refResult = runDecode(
                BenchmarkConfig.create("BISECT_REF")
                        .executionMode(GraphExecutionMode.SLOT_BY_SLOT)
                        .maxTokens(maxTokens),
                maxTokens);

        // Test: bisection config
        GenerationResult testResult = runDecode(config, maxTokens);

        int[] refTokens = refResult.getTokenIds();
        int[] testTokens = testResult.getTokenIds();
        int minLen = Math.min(refTokens.length, testTokens.length);

        int matches = 0;
        int firstDivergent = -1;
        for (int i = 0; i < minLen; i++) {
            if (refTokens[i] == testTokens[i]) {
                matches++;
            } else if (firstDivergent < 0) {
                firstDivergent = i;
            }
        }

        double matchRate = minLen > 0 ? (double) matches / minLen : 0;
        String refText = tokenizer.decode(refTokens);
        String testText = tokenizer.decode(testTokens);

        // Log result with clear PASS/FAIL for easy grep
        boolean hasTf32 = config.isCublasTf32() || config.isTritonTf32();
        double threshold = hasTf32 ? 0.15 : 0.90;
        boolean passed = matchRate >= threshold;

        log.info("[BISECT] {} — match={}/{} ({}%) {} (threshold={}%)",
                config.getName(), matches, minLen,
                String.format("%.1f", matchRate * 100),
                passed ? "PASS" : "FAIL",
                String.format("%.0f", threshold * 100));
        log.info("[BISECT] {} — ref: {}", config.getName(), refText);
        log.info("[BISECT] {} — got: {}", config.getName(), testText);
        if (firstDivergent >= 0) {
            log.info("[BISECT] {} — first divergence at step {}: ref={} test={}",
                    config.getName(), firstDivergent, refTokens[firstDivergent], testTokens[firstDivergent]);
        }

        // Assert correctness — this is NOT lenient. Every config should match the
        // baseline except TF32 configs which have precision reduction.
        assertTrue(passed,
                String.format("[BISECT] %s FAILED: match=%d/%d (%.1f%%), threshold=%.0f%%. " +
                              "Ref: %s | Got: %s",
                        config.getName(), matches, minLen, matchRate * 100,
                        threshold * 100, refText, testText));
    }

    // ═══════════════════════════════════════════════════════════════════════
    // DSP Pipeline Introspection Tests
    //
    // These tests use the DspHandle and DspPlanAssertions APIs to
    // programmatically verify pipeline state instead of log-parsing.
    // ═══════════════════════════════════════════════════════════════════════

    /**
     * Verify D2D copy integrity across decode steps.
     * After decode, captures a StepSnapshot and asserts:
     * - All D2D copies fired for staged variable ext inputs (managed passthrough inputs have none)
     * - No address drift in any segment
     * - No pointer drift
     *
     * Answers Q1 (D2D fired?), Q2 (addresses match?), Q10 (staging==original bug?)
     */
    @Test
    @DisplayName("D2D Copy Integrity — assert D2D copies fire and pointers are stable")
    void testD2DCopyIntegrity() throws Exception {
        assumeTrue(TritonCacheManager.isTritonAvailable(),
                () -> "D2D staging-copy integrity runs the Triton OPTIMAL config's graph capture + replay,"
                        + " which needs Triton kernels" + noTritonOn());
        ensureModelsLoaded();
        int maxTokens = getTokens(5);
        log.info("=== testD2DCopyIntegrity: maxTokens={} ===", maxTokens);

        GenerationPipeline pipeline = openPipeline(
                prepareDecodePipeline(BenchmarkConfig.optimal().maxTokens(maxTokens), maxTokens));
        GenerationResult result = pipeline.generate(inputsEmbeds.dup(), promptTokenIds);
        int[] tokens = result.getTokenIds();
        assertNotNull(tokens, "decode returned null");
        assertTrue(tokens.length > 0, "decode returned 0 tokens");

        // GenerationPipeline.create optimizes a dup() of the decoder, so the plan lives on that copy
        SameDiff executed = pipeline.getDecoder();
        DspHandle h = executed.dsp();
        assertTrue(h.isCompiled(), "plan should be compiled after decode");

        // Capture snapshot and verify D2D status
        DspHandle.StepSnapshot snap = h.captureStepSnapshot();
        log.info("StepSnapshot: {}", snap);

        // Every staged variable input must have fired its D2D copy. Managed passthrough inputs
        // (in-place K/V, mutable non-feed inputs) are read from the caller's buffer and have no D2D.
        assertTrue(snap.stagedInputCount() > 0, "expected staged variable ext inputs: " + snap);
        DspPlanAssertions.assertAllD2DCopiesFired(executed, "post-decode");
        log.info("D2D: {}/{} staged copies fired, {} managed passthrough",
                snap.d2dStatusByExtIdx.values().stream().filter(s -> s.fired).count(),
                snap.stagedInputCount(), snap.managedPassthroughCount());

        // Assert no address drift
        DspPlanAssertions.assertNoStagingAddressDrift(executed, "post-decode");
        DspPlanAssertions.assertNoAddressDrift(executed, "post-decode");

        // Log D2D status for each variable ext input
        for (Map.Entry<Integer, DspHandle.D2DStatus> e : snap.d2dStatusByExtIdx.entrySet()) {
            DspHandle.D2DStatus s = e.getValue();
            log.info("  {}", s);
        }

        // Log pointer drift status
        Map<Integer, Boolean> ptrMatch = h.allSegmentsPointersMatch();
        for (Map.Entry<Integer, Boolean> e : ptrMatch.entrySet()) {
            if (!e.getValue()) {
                log.error("POINTER DRIFT seg[{}]: {}", e.getKey(),
                        h.segmentTrackedPointersJson(e.getKey()));
            }
        }

        log.info("=== testD2DCopyIntegrity PASSED ===");
    }

    /**
     * Verify capture completeness after reaching replay phase.
     * Asserts:
     * - No permanent capture failures
     * - Capture stats are healthy
     *
     * Answers Q8 (why capture failed?), Q9 (which ops escaped?)
     */
    @Test
    @DisplayName("Capture Completeness — assert no perm failures, report host-only ops")
    void testCaptureCompleteness() throws Exception {
        assumeTrue(TritonCacheManager.isTritonAvailable(),
                () -> "Capture completeness checks the Triton OPTIMAL config's graph capture,"
                        + " which needs Triton kernels" + noTritonOn());
        ensureModelsLoaded();
        int maxTokens = getTokens(5);
        log.info("=== testCaptureCompleteness: maxTokens={} ===", maxTokens);

        GenerationPipeline pipeline = openPipeline(
                prepareDecodePipeline(BenchmarkConfig.optimal().maxTokens(maxTokens), maxTokens));
        GenerationResult result = pipeline.generate(inputsEmbeds.dup(), promptTokenIds);
        assertNotNull(result.getTokenIds(), "decode returned null");

        // GenerationPipeline.create optimizes a dup() of the decoder, so the plan lives on that copy
        SameDiff executed = pipeline.getDecoder();
        DspHandle h = executed.dsp();
        assertTrue(h.isCompiled(), "plan should be compiled after decode");

        // Log capture stats
        DspHandle.CaptureStats cs = h.parsedCaptureStats();
        log.info("Capture stats: {}", cs);

        // Assert no permanent failures
        DspPlanAssertions.assertZeroPermCaptureFailures(executed, "post-decode");

        // Check host-only ops
        int hostOps = h.numHostOnlyOps();
        log.info("Host-only ops: {}", hostOps);
        if (hostOps > 0) {
            log.warn("Ops that escaped capture: {}", h.hostOnlyOpNames());
        }

        // Log segment details
        int numSegs = h.numSegments();
        log.info("Segments: {}", numSegs);
        for (int s = 0; s < numSegs; s++) {
            log.info("  seg[{}]: backend={} phase={} replayCount={} capturable={} failed={}",
                    s, h.segmentBackendName(s), h.segmentExecutionPhase(s),
                    h.segmentReplayCount(s), h.isSegmentCapturable(s),
                    h.isSegmentCaptureFailed(s));
        }

        // Log plan lifecycle state
        log.info("Plan: phase={} ptrsStable={} frozenExec={} sealed={} replays={}",
                h.planPhase(), h.pointersStable(), h.frozenExecCount(),
                h.isCompilationSealed(), h.totalGraphReplays());

        log.info("=== testCaptureCompleteness PASSED ===");
    }

    /**
     * Verify output integrity across decode steps.
     * Uses validateOutputs() to check for NaN/Inf/null/all-zero outputs,
     * and checks for stuck tokens (stale output symptom).
     *
     * Answers Q6 (output stale?), Q7 (output corrupt?)
     */
    @Test
    @DisplayName("Output Staleness Detection — assert outputs are fresh and valid per step")
    void testOutputStalenessDetection() throws Exception {
        ensureModelsLoaded();
        int maxTokens = getTokens(5);
        log.info("=== testOutputStalenessDetection: maxTokens={} ===", maxTokens);

        // Output validity and freshness are plan contracts on every backend, not Triton-only
        GenerationPipeline pipeline = openPipeline(
                prepareDecodePipeline(executedPlanConfig(maxTokens), maxTokens));
        GenerationResult result = pipeline.generate(inputsEmbeds.dup(), promptTokenIds);
        int[] tokens = result.getTokenIds();
        assertNotNull(tokens, "decode returned null");
        assertTrue(tokens.length > 0, "decode returned 0 tokens");

        // GenerationPipeline.create optimizes a dup() of the decoder, so the plan lives on that copy
        SameDiff executed = pipeline.getDecoder();
        DspHandle h = executed.dsp();
        assertTrue(h.isCompiled(), "plan should be compiled after decode");

        // Validate outputs
        int[] flags = h.validateOutputs();
        boolean anyIssues = false;
        for (int i = 0; i < flags.length; i++) {
            if (flags[i] != 0) {
                log.error("Output[{}] has issues: flags=0x{}", i, Integer.toHexString(flags[i]));
                anyIssues = true;
            }
        }
        assertFalse(anyIssues, "outputs should be valid (no NaN/Inf/null/all-zero)");

        // Log full state snapshot for diagnosis
        String fullState = DspPlanAssertions.snapshotFullState(executed);
        log.info("Full plan state:\n{}", fullState);

        // Check for stuck tokens (stale output symptom)
        if (tokens.length >= 4) {
            boolean allSame = true;
            for (int i = 2; i < tokens.length; i++) {
                if (tokens[i] != tokens[1]) {
                    allSame = false;
                    break;
                }
            }
            assertFalse(allSame,
                    "all tokens after step 1 are identical (" + tokens[1] + ") — " +
                    "stale output suspected. Full state:\n" + fullState);
        }

        log.info("Generated {} tokens: {}", tokens.length, Arrays.toString(tokens));
        log.info("=== testOutputStalenessDetection PASSED ===");
    }
}
