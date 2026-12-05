/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.DoublePointer;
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
