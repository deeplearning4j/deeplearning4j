/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.DoublePointer;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.nd4j.backends.VulkanTestDevices;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Run only after the matching Vulkan native/Java installs; never generates hand-written SPIR-V. */
@Tag("vulkan")
class SdxVulkanSamplerBundleTest {
    @TempDir Path temporary;
    private static VulkanNativeOps ops;

    @BeforeAll static void vulkan() {
        Nd4j.getBackend();
        assumeTrue(NativeOpsHolder.getInstance().isVulkanBackend(), "live Vulkan device required");
        ops = NativeOpsHolder.getInstance().getVulkanNativeOps();
        // Backend probe: only the Vulkan preset implements the target key; the compile
        // counters cannot tell CPU/CUDA from Vulkan.
        String key = ops.vulkanTokenSamplerTargetKey(Nd4j.getAffinityManager().getDeviceForCurrentThread());
        assumeTrue(key != null && !key.isEmpty(), "live Vulkan device required");
        // -1 = MLIR-free precompiled-only runtime; these tests also generate bundles.
        assumeTrue(ops.getVulkanSpirvCompileCount() >= 0, "bundle generation needs the MLIR/SPIR-V compiler");
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF", "BFLOAT16", "DOUBLE"})
    void configuredStagesMasksStopsAndRuntimeKnobsAreColdPrecompiledOnly(DataType dtype) throws Exception {
        // DOUBLE bundles need shaderFloat64/shaderInt64 enabled on the device the bundle targets.
        VulkanTestDevices.assumeFp64For(ops, Nd4j.getAffinityManager().getDeviceForCurrentThread(), dtype);
        List<SdxVulkanSamplerCompiler.Spec> specs = List.of(
                greedy(dtype, 300, false),
                // min-p without a histogram, and filtered selectGreedy, are distinct session stages.
                new SdxVulkanSamplerCompiler.Spec(dtype, 300, 0, true, true, false, false,
                        new double[]{0.75, 0.95, 0.02, 1, 0, 0, 1, 0, 0.1, 1},
                        new long[]{2, 5, 123, 0, 0, 0}),
                new SdxVulkanSamplerCompiler.Spec(dtype, 300, 0, true, true, false, false,
                        new double[]{0, 0, 0, 1, 0, 0, 0.95, 0, 0.1, 1},
                        new long[]{2, 0, 123, 0, 0, 0}),
                new SdxVulkanSamplerCompiler.Spec(dtype, 300, 65, true, true, true, false,
                        new double[]{0.75, 0.95, 0.02, 1.1, 0.1, 0.1, 0.95, 0.5, 0.1, 1},
                        new long[]{2, 5, 123, 2, 0, 3, 0, 299, 299}));
        SdxVulkanSamplerCompiler.generate(temporary, specs);
        assertFalse(modules(temporary).isEmpty(), "native bundle writer must publish modules, not global-only cache entries");
        try (Stream<Path> paths = Files.walk(temporary)) {
            for (Path metadata : paths.filter(p -> p.toString().endsWith(".meta")).collect(Collectors.toList())) {
                String text = Files.readString(metadata);
                assertTrue(text.lines().anyMatch(("cacheAbi=" + SdxModelCompiler.VULKAN_SPIRV_CACHE_ABI)::equals),
                        "native bundle modules must carry the cache ABI the compiler admits");
                assertTrue(text.contains("descriptorBindings="), "logical operand metadata must be preserved");
                assertTrue(text.lines().anyMatch(line -> line.startsWith("loweringAbi=") && line.length() > "loweringAbi=".length()),
                        "bundle modules must record the lowering ABI they were produced by");
            }
        }
        SdxVulkanSamplerCompiler.qualify(temporary, specs);
        assertEquals(0, ops.getVulkanSpirvCompileCount(), "cold bundle run must invoke zero compiler calls");
        assertTrue(ops.getVulkanPipelineCompileCount() > 0, "qualification must really create device pipelines");
    }

    @Test void warmProcessCannotHideAnEmptyBundle() throws Exception {
        SdxVulkanSamplerCompiler.generate(temporary.resolve("valid"), List.of(greedy(DataType.FLOAT, 7, false)));
        Path missing = temporary.resolve("missing");
        Files.createDirectories(missing);
        ops.resetVulkanPipelineCompileCount();
        try (BytePointer directory = new BytePointer(missing.toString());
             INDArray logits = Nd4j.createFromArray(1f, 2f, 3f, 4f, 5f, 6f, 7f).reshape(1, 7);
             DoublePointer floats = new DoublePointer(new double[]{0, 0, 0, 1, 0, 0, 1, 0, 0.1, 1});
             LongPointer integers = new LongPointer(new long[]{1, 0, 123, 0, 0, 0})) {
            Pointer sampler = ops.vulkanCreateDecodeTokenSampler(directory, false);
            assertNotNull(sampler);
            assertFalse(sampler.isNull());
            try {
                assertEquals(-2, ops.vulkanDecodeTokenSamplerStep(sampler,
                        logits.getOrCreateOpaqueNDArray(), null, floats, 10, integers, 6, 0));
                assertNotEquals(0, ops.lastErrorCode());
                assertTrue(ops.lastErrorMessage().contains("precompiled-only MISS"), ops.lastErrorMessage());
            } finally { ops.vulkanDeleteDecodeTokenSampler(sampler); ops.clearLastError(); }
        }
        assertEquals(0, ops.getVulkanSpirvCompileCount());
        assertEquals(0, ops.getVulkanPipelineCompileCount());
    }

    @Test void corruptArtifactsAndUnconfiguredShapeFailWithoutCompiler() throws Exception {
        SdxVulkanSamplerCompiler.Spec spec = greedy(DataType.FLOAT, 7, false);
        SdxVulkanSamplerCompiler.generate(temporary, List.of(spec));
        assertThrows(IOException.class, () -> SdxVulkanSamplerCompiler.qualify(temporary,
                List.of(greedy(DataType.FLOAT, 8, false))));
        assertEquals(0, ops.getVulkanSpirvCompileCount());
        for (String module : modules(temporary)) Files.write(temporary.resolve(module), new byte[4]);
        IOException rejected = assertThrows(IOException.class,
                () -> SdxVulkanSamplerCompiler.qualify(temporary, List.of(spec)));
        assertTrue(rejected.getMessage().contains("precompiled-only MISS"), rejected.getMessage());
        assertEquals(0, ops.getVulkanSpirvCompileCount());
    }

    @Test void physicalAndOrdinaryAddressingHaveDistinctArtifacts() throws Exception {
        assumeTrue(ops.vulkanHasBufferDeviceAddress(Nd4j.getAffinityManager().getDeviceForCurrentThread()),
                "bufferDeviceAddress device receipt required");
        Path ordinary = temporary.resolve("ordinary");
        Path physical = temporary.resolve("physical");
        SdxVulkanSamplerCompiler.Spec direct = greedy(DataType.FLOAT, 7, false);
        SdxVulkanSamplerCompiler.Spec addresses = greedy(DataType.FLOAT, 7, true);
        SdxVulkanSamplerCompiler.generate(ordinary, List.of(direct));
        SdxVulkanSamplerCompiler.generate(physical, List.of(addresses));
        assertTrue(java.util.Collections.disjoint(modules(ordinary), modules(physical)),
                "nd4j.buffer_device_address must participate in every artifact identity");
        SdxVulkanSamplerCompiler.qualify(ordinary, List.of(direct));
        SdxVulkanSamplerCompiler.qualify(physical, List.of(addresses));
        assertThrows(IOException.class, () -> SdxVulkanSamplerCompiler.qualify(ordinary, List.of(addresses)));
        assertEquals(0, ops.getVulkanSpirvCompileCount());
    }

    /**
     * H3: a precompiled-only lookup must serve pipelines built from the BUNDLE's bytes.
     * generate() leaves the JIT-built pipelines warm in this process; a tampered copy
     * of the bundle must still MISS instead of being masked by the warm in-memory
     * pipeline, while the intact bundle serves the same warm process.
     */
    @Test void warmJitPipelineCannotStandInForTamperedBundleBytes() throws Exception {
        SdxVulkanSamplerCompiler.Spec spec = greedy(DataType.FLOAT, 7, false);
        Path generated = temporary.resolve("generated");
        SdxVulkanSamplerCompiler.generate(generated, List.of(spec));
        Path tampered = temporary.resolve("tampered");
        copyTree(generated, tampered);
        Set<String> tamperedModules = modules(tampered);
        assertFalse(tamperedModules.isEmpty(), "generation must publish modules");
        for (String module : tamperedModules) Files.write(tampered.resolve(module), new byte[4]);
        ops.resetVulkanPipelineCompileCount();
        long rejected = greedyStep(tampered);
        String reason = ops.lastErrorMessage();
        ops.clearLastError();
        assertEquals(-2, rejected, "tampered bundle bytes must not be hidden by a warm JIT pipeline");
        assertTrue(reason != null && reason.contains("precompiled-only MISS"), reason);
        assertEquals(6, greedyStep(generated), () -> "the intact bundle must serve the warm process: "
                + ops.lastErrorMessage() + " (bundle modules: " + tamperedModules + ")");
        assertEquals(0, ops.lastErrorCode());
        assertEquals(0, ops.getVulkanSpirvCompileCount(), "precompiled-only runs must not lower anything");
    }

    /**
     * H2: the session binds one fixed-capacity prompt buffer and passes the live history
     * length at runtime, so a bundle generated with a short prompt serves a prompt far
     * longer than any former capacity bucket (64, 128, ...) without a compiler.
     */
    @Test void sessionHistoryLongerThanGenerationPromptNeedsNoNewModule() throws Exception {
        SdxVulkanSamplerCompiler.generate(temporary, List.of(penaltySession(65)));
        SdxVulkanSamplerCompiler.qualify(temporary, List.of(penaltySession(1000)));
        assertEquals(0, ops.getVulkanSpirvCompileCount(), "a longer history must reuse the recorded modules");
        SdxVulkanSamplerCompiler.qualify(temporary, List.of(penaltySession(3)));
        assertEquals(0, ops.getVulkanSpirvCompileCount(), "a shorter history must reuse the recorded modules");
    }

    /**
     * Large-vocab (>= 2048) VulkanDecodeTokenSampler 2-stage 64-WG parallel select_part +
     * select_merge path: verifies cold precompiled-only bundle execution (0 compiler calls)
     * AND bit-exact live parity vs SamplerUtils across FLOAT/HALF, non-multiple-of-64 vocab,
     * min-p sparse (< topK), history penalties, single-slice >256 tie overflow beaten by
     * higher slices, global >256 tie overflow fallback, and all-masked no-candidate.
     */
    @Test void twoStageLargeVocabSampledBundleAndLiveParity() throws Exception {
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.HALF}) {
            Path bundleDir = temporary.resolve("two_stage_" + dtype.name().toLowerCase());
            SdxVulkanSamplerCompiler.Spec largeSpec = new SdxVulkanSamplerCompiler.Spec(
                    dtype, 4099, 6, true, false, false, false,
                    new double[]{0.7, 0.9, 0.05, 1.15, 0.1, 0.05, 1.0, 0.0, 0.1, 1.0},
                    new long[]{2, 20, 123, 0, 0, 0});
            SdxVulkanSamplerCompiler.generate(bundleDir, List.of(largeSpec));
            SdxVulkanSamplerCompiler.qualify(bundleDir, List.of(largeSpec));
            assertEquals(0, ops.getVulkanSpirvCompileCount(),
                    dtype + ": cold precompiled-only 2-stage sampled bundle must invoke 0 compiler calls");

            for (int vocab : new int[]{4099, 32768}) {
                Path liveDir = temporary.resolve("live_" + dtype.name().toLowerCase() + "_" + vocab);
                Files.createDirectories(liveDir);
                float[] peaked = new float[vocab];
                java.util.Arrays.fill(peaked, -4.0f);
                int[] peakCols = {7, 42, 311, 1024, 1500, 2047, 2048, 2501, 3001, 3555, 4098, vocab - 1};
                float[] peakVals = {8.5f, 8.0f, 7.75f, 7.5f, 7.25f, 7.0f, 6.75f, 6.5f, 6.25f, 6.0f, 5.75f, 5.5f};
                for (int i = 0; i < peakCols.length; i++) peaked[peakCols[i]] = peakVals[i];

                float[] localTieOverflow = peaked.clone();
                for (int c = 0; c < 300; c++) localTieOverflow[c] = 5.0f;

                float[] globalTieOverflow = new float[vocab];
                java.util.Arrays.fill(globalTieOverflow, 2.0f);

                float[] allMasked = new float[vocab];
                java.util.Arrays.fill(allMasked, dtype == DataType.HALF ? -65504.0f : Float.NEGATIVE_INFINITY);

                int[] histInts = {7, 42, 42, 1024, 3001, 4098};
                long[] histLongs = {7L, 42L, 42L, 1024L, 3001L, 4098L};
                try (BytePointer dirPtr = new BytePointer(liveDir.toString());
                     INDArray logits = Nd4j.createFromArray(peaked).reshape(1, vocab).castTo(dtype);
                     INDArray localOv = Nd4j.createFromArray(localTieOverflow).reshape(1, vocab).castTo(dtype);
                     INDArray globalOv = Nd4j.createFromArray(globalTieOverflow).reshape(1, vocab).castTo(dtype);
                     INDArray maskedArr = Nd4j.createFromArray(allMasked).reshape(1, vocab).castTo(dtype);
                     INDArray histArr = Nd4j.createFromArray(histLongs)) {
                    Pointer sampler = ops.vulkanCreateDecodeTokenSampler(dirPtr, true);
                    assertNotNull(sampler);
                    assertFalse(sampler.isNull());
                    try {
                        // 1) 12 replays of topK+topP+minP+penalties (reaches replay>=8 for vulkan_gpu_profile)
                        SamplingConfig penCfg = SamplingConfig.sample(0.7, 20, 0.9).toBuilder()
                                .minP(0.05).repetitionPenalty(1.15).frequencyPenalty(0.1).presencePenalty(0.05).build();
                        try (DoublePointer fPen = new DoublePointer(new double[]{0.7, 0.9, 0.05, 1.15, 0.1, 0.05, 1.0, 0.0, 0.1, 1.0})) {
                            for (long seed = 1; seed <= 12; seed++) {
                                try (LongPointer iPen = new LongPointer(new long[]{2, 20, seed, 0, 0, 0})) {
                                    long got = ops.vulkanDecodeTokenSamplerStep(sampler,
                                            logits.getOrCreateOpaqueNDArray(), histArr.getOrCreateOpaqueNDArray(),
                                            fPen, 10, iPen, 6, seed - 1);
                                    long expected = SamplerUtils.sampleToken(logits, penCfg, histInts, seed);
                                    assertEquals(expected, got,
                                            "peaked+penalties vocab=" + vocab + " dtype=" + dtype + " seed=" + seed);
                                }
                            }
                        }
                        // 2) Sparse (< topK) surviving minP=0.5 with topK=50
                        SamplingConfig sparseCfg = SamplingConfig.sample(0.6, 50, 0.9).toBuilder().minP(0.5).build();
                        try (DoublePointer fSp = new DoublePointer(new double[]{0.6, 0.9, 0.5, 1.0, 0.0, 0.0, 1.0, 0.0, 0.1, 1.0})) {
                            for (long seed = 1; seed <= 8; seed++) {
                                try (LongPointer iSp = new LongPointer(new long[]{2, 50, seed, 0, 0, 0})) {
                                    long got = ops.vulkanDecodeTokenSamplerStep(sampler,
                                            logits.getOrCreateOpaqueNDArray(), null, fSp, 10, iSp, 6, seed);
                                    long expected = SamplerUtils.sampleToken(logits, sparseCfg, new int[0], seed);
                                    assertEquals(expected, got,
                                            "sparse minP vocab=" + vocab + " dtype=" + dtype + " seed=" + seed);
                                }
                            }
                        }
                        // 3) Single-slice >256 tie overflow beaten by higher slices + global >256 tie overflow fallback
                        SamplingConfig tieCfg = SamplingConfig.sample(0.7, 20, 0.9);
                        try (DoublePointer fTie = new DoublePointer(new double[]{0.7, 0.9, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.1, 1.0})) {
                            for (long seed = 1; seed <= 6; seed++) {
                                try (LongPointer iTie = new LongPointer(new long[]{2, 20, seed, 0, 0, 0})) {
                                    long gotLocal = ops.vulkanDecodeTokenSamplerStep(sampler,
                                            localOv.getOrCreateOpaqueNDArray(), null, fTie, 10, iTie, 6, seed);
                                    long expLocal = SamplerUtils.sampleToken(localOv, tieCfg, new int[0], seed);
                                    assertEquals(expLocal, gotLocal,
                                            "localTieOverflow vocab=" + vocab + " dtype=" + dtype + " seed=" + seed);

                                    long gotGlobal = ops.vulkanDecodeTokenSamplerStep(sampler,
                                            globalOv.getOrCreateOpaqueNDArray(), null, fTie, 10, iTie, 6, seed);
                                    long expGlobal = SamplerUtils.sampleToken(globalOv, tieCfg, new int[0], seed);
                                    assertEquals(expGlobal, gotGlobal,
                                            "globalTieOverflow vocab=" + vocab + " dtype=" + dtype + " seed=" + seed);
                                }
                            }
                            // 4) All-masked row must trigger no-candidate terminal (sampled == vocab -> -2 + message)
                            try (LongPointer iMask = new LongPointer(new long[]{2, 20, 7, 0, 0, 0})) {
                                long gotMask = ops.vulkanDecodeTokenSamplerStep(sampler,
                                        maskedArr.getOrCreateOpaqueNDArray(), null, fTie, 10, iMask, 6, 0);
                                assertEquals(-2, gotMask,
                                        "allMasked vocab=" + vocab + " dtype=" + dtype);
                                assertNotEquals(0, ops.lastErrorCode());
                                assertTrue(ops.lastErrorMessage().contains("Every logit in the row is masked"),
                                        "allMasked error message: " + ops.lastErrorMessage());
                                ops.clearLastError();
                            }
                        }
                    } finally {
                        ops.vulkanDeleteDecodeTokenSampler(sampler);
                        ops.clearLastError();
                    }
                }
            }
        }
    }

    /** M5: the session step reads exactly ten doubles and rejects any other length. */
    @Test void sessionStepRejectsAShortValuesArray() throws Exception {
        Path bundle = temporary.resolve("bundle");
        Files.createDirectories(bundle);
        try (BytePointer directory = new BytePointer(bundle.toString());
             INDArray logits = Nd4j.createFromArray(1f, 2f, 3f, 4f, 5f, 6f, 7f).reshape(1, 7);
             DoublePointer floats = new DoublePointer(new double[]{0, 0, 0, 1, 0, 0, 1, 0, 0.1});
             LongPointer integers = new LongPointer(new long[]{1, 0, 123, 0, 0, 0})) {
            Pointer sampler = ops.vulkanCreateDecodeTokenSampler(directory, false);
            assertNotNull(sampler);
            assertFalse(sampler.isNull());
            try {
                assertEquals(-2, ops.vulkanDecodeTokenSamplerStep(sampler,
                        logits.getOrCreateOpaqueNDArray(), null, floats, 9, integers, 6, 0));
                assertNotEquals(0, ops.lastErrorCode());
                assertTrue(ops.lastErrorMessage().contains("exactly 10"), ops.lastErrorMessage());
            } finally { ops.vulkanDeleteDecodeTokenSampler(sampler); ops.clearLastError(); }
        }
    }

    private static long greedyStep(Path bundle) {
        // Neither these logits' values nor their (reshaped view) layout match the generation
        // input: the sampler's operands are runtime data, so the bundle must serve them anyway.
        try (BytePointer directory = new BytePointer(bundle.toString());
             INDArray logits = Nd4j.createFromArray(1f, 2f, 3f, 4f, 5f, 6f, 7f).reshape(1, 7);
             DoublePointer floats = new DoublePointer(new double[]{0, 0, 0, 1, 0, 0, 1, 0, 0.1, 1});
             LongPointer integers = new LongPointer(new long[]{1, 0, 123, 0, 0, 0})) {
            Pointer sampler = ops.vulkanCreateDecodeTokenSampler(directory, false);
            assertNotNull(sampler);
            assertFalse(sampler.isNull());
            try {
                return ops.vulkanDecodeTokenSamplerStep(sampler, logits.getOrCreateOpaqueNDArray(),
                        null, floats, 10, integers, 6, 0);
            } finally { ops.vulkanDeleteDecodeTokenSampler(sampler); }
        }
    }

    /** Sampling session with repetition/frequency/presence penalties over `historyLength` ids. */
    private static SdxVulkanSamplerCompiler.Spec penaltySession(int historyLength) {
        return new SdxVulkanSamplerCompiler.Spec(DataType.FLOAT, 300, historyLength, true, false, false, false,
                new double[]{0.75, 0.95, 0, 1.1, 0.1, 0.1, 1, 0, 0.1, 1},
                new long[]{2, 5, 123, 0, 0, 0});
    }

    private static void copyTree(Path source, Path destination) throws IOException {
        try (Stream<Path> paths = Files.walk(source)) {
            for (Path path : paths.collect(Collectors.toList())) {
                Path target = destination.resolve(source.relativize(path).toString());
                if (Files.isDirectory(path)) Files.createDirectories(target);
                else Files.copy(path, target);
            }
        }
    }

    private static SdxVulkanSamplerCompiler.Spec greedy(DataType dtype, int vocab, boolean physical) {
        return new SdxVulkanSamplerCompiler.Spec(dtype, vocab, 0, true, true, false, physical,
                new double[]{0, 0, 0, 1, 0, 0, 1, 0, 0.1, 1}, new long[]{1, 0, 123, 0, 0, 0});
    }
    private static Set<String> modules(Path root) throws IOException {
        try (Stream<Path> paths = Files.walk(root)) {
            return paths.filter(p -> p.toString().endsWith(".spv"))
                    .map(p -> root.relativize(p).toString()).collect(Collectors.toSet());
        }
    }
}
