/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;

/**
 * Contract guard: the SDX compiler admits only Vulkan artifacts whose metadata carries the cache
 * ABI the native disk cache writes and accepts. A native bump that leaves the Java constant behind
 * makes every freshly produced Vulkan bundle unpublishable.
 *
 * <p>This used to regex-scrape the {@code VULKAN_SPIRV_DISK_CACHE_ABI} literal directly out of
 * {@code VulkanSpirvDiskCache.cpp}'s raw source text -- a Java test asserting against C++ source
 * text is itself a defect (lowerVulkan1's D2 finding): it can drift silently whenever the literal
 * is refactored into a macro, a generated header, or any other form that still produces the same
 * runtime value but no longer matches the regex. This now asserts against the live native
 * accessor ({@code NativeOps.vulkanSpirvDiskCacheAbi()}, backed by {@code graph::
 * VulkanSpirvDiskCache::abiVersion()}) instead, which cannot drift from what the disk cache
 * actually writes because it IS what the disk cache writes.</p>
 *
 * <p>Skipped (not failed) when the Vulkan backend is not loaded in this JVM, since this assertion
 * is specifically about the Vulkan disk-cache/SDX-compiler contract and has nothing to verify
 * under a CPU- or CUDA-only test profile.</p>
 */
@Tag("source-lint")
class SdxVulkanCacheAbiContractTest {

    @Test
    void compilerAdmitsExactlyTheNativeVulkanCacheAbi() {
        // Initialise the ND4J backend first: it prints the backend banner the
        // workflow's run_test_batch.sh requires as proof of which backend ran.
        // MultiBackendNativeOpsHolder alone loads the natives without it.
        Nd4j.getBackend();
        NativeOps vulkanOps;
        try {
            vulkanOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        } catch (IllegalStateException notLoaded) {
            assumeTrue(false, "Vulkan backend not loaded in this JVM; nothing to check here: "
                    + notLoaded.getMessage());
            return;
        }
        String nativeAbi = vulkanOps.vulkanSpirvDiskCacheAbi();
        assertFalse(nativeAbi == null || nativeAbi.isEmpty(),
                "a loaded Vulkan backend must report a non-empty vulkanSpirvDiskCacheAbi()");
        assertEquals(nativeAbi, SdxModelCompiler.VULKAN_SPIRV_CACHE_ABI,
                "SdxModelCompiler.VULKAN_SPIRV_CACHE_ABI must track NativeOps.vulkanSpirvDiskCacheAbi()");
    }
}
