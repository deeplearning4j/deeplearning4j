/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.backends;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import org.bytedeco.javacpp.IntPointer;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.VulkanNativeOps;

/**
 * The Tier-1 SPIR-V artifact identity covers every input the lowering reads (ADR-0115).
 * <ul>
 *   <li>INC-35b88cdc0bb9: the device float-controls masks (denormPreserveMask, signedZeroInfNanPreserveMask) select
 *   the subnormal legalization passes and the declared execution modes, so they are identity. An artifact for one
 *   float-controls contract is never served to another, and compatible-target matching keeps them exact.</li>
 *   <li>INC-19b20cf1e8d7: compatible-target matching carries the runtime's SPIR-V flavor, so a KERNEL-flavor runtime
 *   is served only KERNEL entries.</li>
 * </ul>
 * Each case goes through the real key, digest, writer and compatible loader via the Vulkan NativeOps test surface.
 * Skipped (not failed) when the Vulkan backend is not loaded in this JVM.
 */
@Tag(TagNames.VULKAN)
class VulkanSpirvArtifactIdentityTest {

    private static final String MODULE = "module { func.func @identity_probe() { return } }";
    private static final int API_1_2 = (1 << 22) | (2 << 12);
    private static final int ALL_CAPS = 0x3f;
    private static final int SHADER = 0;
    private static final int KERNEL = 1;

    private VulkanNativeOps ops;

    @BeforeEach
    void vulkanBackend() {
        // Initialise the ND4J backend first: it prints the backend banner the
        // workflow's run_test_batch.sh requires as proof of which backend ran.
        // MultiBackendNativeOpsHolder alone loads the natives without it.
        Nd4j.getBackend();
        NativeOps loaded;
        try {
            loaded = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        } catch (IllegalStateException notLoaded) {
            assumeTrue(false, "Vulkan backend not loaded in this JVM: " + notLoaded.getMessage());
            return;
        }
        ops = VulkanNativeOps.of(loaded);
    }

    @Test
    void floatControlMasksAreArtifactIdentity() {
        String a = identity(0x1, 0x1, SHADER);
        String b = identity(0x3, 0x1, SHADER);
        String c = identity(0x1, 0x3, SHADER);
        assertEquals(a, identity(0x1, 0x1, SHADER), "the same inputs must give the same identity");
        String[] keys = {key(a), key(b), key(c)};
        String[] digests = {digest(a), digest(b), digest(c)};
        for (int i = 0; i < 3; i++) {
            for (int j = i + 1; j < 3; j++) {
                assertNotEquals(keys[i], keys[j], "float-controls masks must change the artifact key");
                assertNotEquals(digests[i], digests[j], "float-controls masks must change the content digest");
            }
        }
    }

    @Test
    void bundleForOneFloatControlContractIsNotServedToAnother(@TempDir Path dir) {
        int[] wordsA = spirvWords(0xA);
        int[] wordsB = spirvWords(0xB);
        store(dir, 0x1, 0x1, SHADER, wordsA);
        assertEquals(-1, loadLength(dir, 0x3, 0x1, SHADER), "a denorm-preserve mismatch must miss");
        assertEquals(-1, loadLength(dir, 0x1, 0x3, SHADER), "a signed-zero/inf/nan-preserve mismatch must miss");
        assertArrayEquals(wordsA, load(dir, 0x1, 0x1, SHADER));
        store(dir, 0x3, 0x1, SHADER, wordsB);
        assertArrayEquals(wordsB, load(dir, 0x3, 0x1, SHADER));
        assertArrayEquals(wordsA, load(dir, 0x1, 0x1, SHADER), "the earlier contract's entry must be unaffected");
    }

    @Test
    void metaRecordsBothFloatControlMasks(@TempDir Path dir) throws IOException {
        store(dir, 0x5, 0x3, SHADER, spirvWords(0xC));
        Path meta = dir.resolve("spv_" + key(identity(0x5, 0x3, SHADER)) + ".meta");
        assertTrue(Files.isRegularFile(meta), "the writer must leave " + meta);
        List<String> lines = Files.readAllLines(meta, StandardCharsets.UTF_8);
        assertTrue(lines.contains("capsDenormPreserveMask=5"), "meta: " + lines);
        assertTrue(lines.contains("capsSignedZeroInfNanPreserveMask=3"), "meta: " + lines);
        assertTrue(lines.contains("cacheAbi=" + ops.vulkanSpirvDiskCacheAbi()), "meta: " + lines);
        assertEquals("vulkan-spirv-disk-cache-v11", ops.vulkanSpirvDiskCacheAbi());
    }

    @Test
    void kernelFlavorRuntimeIsServedOnlyKernelEntries(@TempDir Path dir) throws IOException {
        int[] wordsS = spirvWords(0xD);
        int[] wordsK = spirvWords(0xE);
        store(dir, 0x1, 0x1, SHADER, wordsS);
        assertEquals(-1, loadLength(dir, 0x1, 0x1, KERNEL),
                "a KERNEL runtime must never be served a SHADER entry (INC-19b20cf1e8d7); entries: " + entries(dir));
        store(dir, 0x1, 0x1, KERNEL, wordsK);
        assertArrayEquals(wordsK, load(dir, 0x1, 0x1, KERNEL));
        assertArrayEquals(wordsS, load(dir, 0x1, 0x1, SHADER));
        String shader = identity(0x1, 0x1, SHADER);
        String kernel = identity(0x1, 0x1, KERNEL);
        assertNotEquals(key(shader), key(kernel));
        assertNotEquals(digest(shader), digest(kernel));
    }

    private String identity(int denorm, int signedZero, int flavor) {
        String identity = ops.vulkanSpirvArtifactIdentity(MODULE, 0, API_1_2, ALL_CAPS, denorm, signedZero, flavor);
        assertFalse(identity == null || identity.isEmpty(), "vulkanSpirvArtifactIdentity failed: " + ops.lastErrorMessage());
        assertEquals(2, identity.split(";", -1).length, "identity is <key>;<contentDigest>: " + identity);
        return identity;
    }

    private static String key(String identity) {
        return identity.split(";", -1)[0];
    }

    private static String digest(String identity) {
        return identity.split(";", -1)[1];
    }

    /** A store under this runtime's own lowering ABI. */
    private void store(Path dir, int denorm, int signedZero, int flavor, int[] words) {
        store(dir, denorm, signedZero, flavor, words, ops.vulkanSpirvLoweringAbi());
    }

    private void store(Path dir, int denorm, int signedZero, int flavor, int[] words, String loweringAbi) {
        try (IntPointer pointer = new IntPointer(words)) {
            assertTrue(ops.vulkanSpirvStoreArtifact(dir.toString(), MODULE, 0, API_1_2, ALL_CAPS, denorm, signedZero,
                    flavor, pointer, words.length, loweringAbi),
                    "vulkanSpirvStoreArtifact failed: " + ops.lastErrorMessage());
        }
    }

    @Test
    void artifactStoredUnderTheOwnLoweringAbiIsServed(@TempDir Path dir) {
        int[] words = spirvWords(0xF);
        store(dir, 0x1, 0x1, SHADER, words, ops.vulkanSpirvLoweringAbi());
        assertArrayEquals(words, load(dir, 0x1, 0x1, SHADER));
    }

    @Test
    void artifactStoredUnderAForeignLoweringAbiIsAMiss(@TempDir Path dir) throws IOException {
        store(dir, 0x1, 0x1, SHADER, spirvWords(0x10), "foreign-lowering-abi");
        Path meta = dir.resolve("spv_" + key(identity(0x1, 0x1, SHADER)) + ".meta");
        assertTrue(Files.readAllLines(meta, StandardCharsets.UTF_8).contains("loweringAbi=foreign-lowering-abi"),
                "the writer records the ABI the caller states, verbatim");
        assertEquals(-1, loadLength(dir, 0x1, 0x1, SHADER),
                "an artifact lowered by another lowering ABI must be a miss; entries: " + entries(dir));
    }

    @Test
    void anEmptyOrNullLoweringAbiIsRefused(@TempDir Path dir) {
        int[] words = spirvWords(0x11);
        for (String abi : new String[] {"", null}) {
            try (IntPointer pointer = new IntPointer(words)) {
                assertFalse(ops.vulkanSpirvStoreArtifact(dir.toString(), MODULE, 0, API_1_2, ALL_CAPS, 0x1, 0x1,
                        SHADER, pointer, words.length, abi), "a store with no lowering ABI must be refused");
            }
        }
        assertEquals(-1, loadLength(dir, 0x1, 0x1, SHADER));
    }

    private int loadLength(Path dir, int denorm, int signedZero, int flavor) {
        try (IntPointer out = new IntPointer(64)) {
            int copied = ops.vulkanSpirvLoadCompatibleArtifact(dir.toString(), MODULE, 0, API_1_2, ALL_CAPS, denorm,
                    signedZero, flavor, out, 64);
            assertNotEquals(-2, copied, "vulkanSpirvLoadCompatibleArtifact failed: " + ops.lastErrorMessage());
            return copied;
        }
    }

    private int[] load(Path dir, int denorm, int signedZero, int flavor) {
        try (IntPointer out = new IntPointer(64)) {
            int copied = ops.vulkanSpirvLoadCompatibleArtifact(dir.toString(), MODULE, 0, API_1_2, ALL_CAPS, denorm,
                    signedZero, flavor, out, 64);
            assertTrue(copied > 0, "expected a hit, got " + copied + " (" + ops.lastErrorMessage() + ")");
            int[] words = new int[copied];
            out.get(words);
            return words;
        }
    }

    /** A 5-word SPIR-V header (magic, version 1.5, generator, bound, schema) plus one distinct marker word. */
    private static int[] spirvWords(int marker) {
        return new int[] {0x07230203, 0x00010500, 0, 1, 0, marker};
    }

    private static String entries(Path dir) throws IOException {
        try (Stream<Path> files = Files.list(dir)) {
            return files.map(p -> p.getFileName().toString()).sorted().collect(Collectors.joining(","));
        }
    }
}
