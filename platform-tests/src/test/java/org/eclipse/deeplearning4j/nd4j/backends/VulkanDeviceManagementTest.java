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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Verifies the VulkanDeviceManager NativeOps device-management contract:
 *   - getAvailableDevices() returns the correct count (0 if no Vulkan ICD available)
 *   - getDeviceName(selected) non-empty when a device is present
 *   - getDeviceTotalMemory(selected) > 0 (largest DEVICE_LOCAL heap)
 *   - getDeviceFreeMemory(selected) >= 0 and <= totalMemory
 *   - getDevice() returns an enumerated device id
 *   - setDevice(selected) returns 1 (success) and getDevice() reflects it
 *
 * The test resolves the Vulkan NativeOps through the multi-backend registry
 * ({@link MultiBackendNativeOpsHolder#getOpsForDeviceType(DeviceType)}) and calls the
 * {@link NativeOps} interface directly.  The device under test is chosen by
 * {@link VulkanTestDevices} (optional {@code nd4j.vulkan.test.deviceNameRegex} system
 * property, first enumerated device otherwise).  All tests skip automatically when the Vulkan backend is not loaded or no
 * Vulkan device is enumerated (getAvailableDevices() == 0), e.g. on CI machines without
 * a Vulkan ICD.
 *
 * Run with:
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan \
 *     -Dtest=VulkanDeviceManagementTest 2>&1 | tee /tmp/vulkan-devmgmt-test.log
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("VulkanDeviceManager NativeOps device-management contract")
public class VulkanDeviceManagementTest {

    /**
     * The Vulkan NativeOps registered in the multi-backend registry.
     * Stays {@code null} when the Vulkan backend is not loaded.  All tests call
     * {@code assumeTrue(nativeOps != null)} via {@link #vulkanAvailable()}.
     */
    private static NativeOps nativeOps;

    /** Set to true when Vulkan is present AND at least one device was enumerated. */
    private static boolean vulkanDevicePresent = false;

    /** Device chosen by {@code nd4j.vulkan.test.deviceNameRegex}, or the first device. */
    private static int selectedDeviceId = -1;
    private static String selectedDeviceName;

    @BeforeAll
    static void initNativeOps() {
        nativeOps = VulkanTestDevices.vulkanOps();
        if (nativeOps == null) {
            log.warn("VulkanDeviceManagementTest: Vulkan backend not loaded; available backends: {}",
                    MultiBackendNativeOpsHolder.getInstance().getAvailableBackendTypes());
            return;
        }

        // Query device count — 0 means no Vulkan ICD available on this machine.
        log.info("Vulkan getAvailableDevices() = {}", nativeOps.getAvailableDevices());
        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        vulkanDevicePresent = selection != null;
        if (!vulkanDevicePresent) {
            return;
        }
        selectedDeviceId = selection.deviceId();
        selectedDeviceName = selection.deviceName();
        log.info("VulkanDeviceManagementTest selected {}", selection);
    }

    // ── skip helper ───────────────────────────────────────────────────────────

    /**
     * All tests call this helper to skip gracefully when Vulkan is absent.
     * This avoids an ERROR classification for an environment issue.
     */
    private static void vulkanAvailable() {
        assumeTrue(nativeOps != null,
                "Vulkan backend not loaded in the multi-backend registry "
                + "— nd4j-vulkan jar absent or native library failed to load.");
    }

    private static void vulkanDeviceAvailable() {
        vulkanAvailable();
        assumeTrue(vulkanDevicePresent,
                "getAvailableDevices() returned 0 — no Vulkan devices enumerated. "
                + "Ensure a Vulkan ICD (NVIDIA driver or Mesa lavapipe) is installed "
                + "and the nd4j-vulkan chip library was built with HAVE_VULKAN=1.");
    }

    // ── tests ─────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("getAvailableDevices() returns >= 0 (0 when no Vulkan ICD)")
    void testAvailableDevices() {
        vulkanAvailable();
        int count = nativeOps.getAvailableDevices();
        log.info("getAvailableDevices() = {}", count);
        assertTrue(count >= 0, "getAvailableDevices() must be >= 0, got " + count);
        // Log a note when count == 0 so CI output is informative.
        if (count == 0) {
            log.info("No Vulkan devices enumerated — vkCreateInstance may have failed. "
                   + "This is expected on machines without a Vulkan ICD.");
        }
    }

    @Test
    @DisplayName("getDeviceName(selected) returns a non-empty string")
    void testDeviceName() {
        vulkanDeviceAvailable();
        String name = nativeOps.getDeviceName(selectedDeviceId);
        log.info("getDeviceName({}) = '{}'", selectedDeviceId, name);
        assertNotNull(name, "getDeviceName(" + selectedDeviceId + ") returned null");
        assertFalse(name.isEmpty(), "getDeviceName(" + selectedDeviceId + ") returned an empty string");
    }

    @Test
    @DisplayName("getDeviceTotalMemory(selected) returns a positive value")
    void testDeviceTotalMemory() {
        vulkanDeviceAvailable();
        long total = nativeOps.getDeviceTotalMemory(selectedDeviceId);
        log.info("getDeviceTotalMemory({}) = {} bytes ({} MB)",
                selectedDeviceId, total, total / (1024 * 1024));
        assertTrue(total > 0,
                "getDeviceTotalMemory(" + selectedDeviceId + ") must be > 0, got " + total);
    }

    @Test
    @DisplayName("getDeviceFreeMemory(selected) is non-negative and <= total")
    void testDeviceFreeMemory() {
        vulkanDeviceAvailable();
        long total = nativeOps.getDeviceTotalMemory(selectedDeviceId);
        long free  = nativeOps.getDeviceFreeMemory(selectedDeviceId);
        log.info("getDeviceFreeMemory({})  = {} bytes ({} MB)", selectedDeviceId, free,  free  / (1024 * 1024));
        log.info("getDeviceTotalMemory({}) = {} bytes ({} MB)", selectedDeviceId, total, total / (1024 * 1024));
        assertTrue(free >= 0,
                "getDeviceFreeMemory(" + selectedDeviceId + ") must be >= 0, got " + free);
        assertTrue(free <= total,
                "getDeviceFreeMemory(" + selectedDeviceId + ") " + free + " must not exceed total " + total);
    }

    @Test
    @DisplayName("getDeviceFreeMemoryDefault() is non-negative")
    void testDeviceFreeMemoryDefault() {
        vulkanDeviceAvailable();
        long freeDefault = nativeOps.getDeviceFreeMemoryDefault();
        log.info("getDeviceFreeMemoryDefault() = {} bytes ({} MB)", freeDefault, freeDefault / (1024 * 1024));
        assertTrue(freeDefault >= 0, "getDeviceFreeMemoryDefault() must be >= 0, got " + freeDefault);
    }

    @Test
    @DisplayName("getDevice() returns an enumerated device id")
    void testGetDevice() {
        vulkanDeviceAvailable();
        int count = nativeOps.getAvailableDevices();
        int device = nativeOps.getDevice();
        log.info("getDevice() = {} (of {})", device, count);
        assertTrue(device >= 0 && device < count,
                "getDevice() must return an enumerated Vulkan device id in [0, " + count + "), got " + device);
    }

    @Test
    @DisplayName("setDevice(selected) succeeds and getDevice() reflects the change")
    void testSetDevice() {
        vulkanDeviceAvailable();
        // Restore the thread's prior device afterwards so other tests observe the
        // thread's binding regardless of method execution order.
        int previous = nativeOps.getDevice();
        try {
            int result = nativeOps.setDevice(selectedDeviceId);
            log.info("setDevice({}) = {}", selectedDeviceId, result);
            assertEquals(1, result,
                    () -> "setDevice(" + selectedDeviceId + ") must return 1 (success), got " + result
                            + ": " + nativeOps.lastErrorMessage());

            int device = nativeOps.getDevice();
            assertEquals(selectedDeviceId, device,
                    "getDevice() must return " + selectedDeviceId + " after setDevice(" + selectedDeviceId + ")");
        } finally {
            assertEquals(1, nativeOps.setDevice(previous),
                    () -> "Restoring device " + previous + " must succeed: " + nativeOps.lastErrorMessage());
        }
    }

    @Test
    @DisplayName("getDeviceMajor(selected) and getDeviceMinor(selected) are non-negative")
    void testDeviceVersion() {
        vulkanDeviceAvailable();
        int major = nativeOps.getDeviceMajor(selectedDeviceId);
        int minor = nativeOps.getDeviceMinor(selectedDeviceId);
        log.info("Vulkan API version for device[{}]: {}.{}", selectedDeviceId, major, minor);
        assertTrue(major >= 0, "getDeviceMajor(" + selectedDeviceId + ") must be >= 0, got " + major);
        assertTrue(minor >= 0, "getDeviceMinor(" + selectedDeviceId + ") must be >= 0, got " + minor);
        // Vulkan 1.0 is the minimum; 1.1+ is ubiquitous on any hardware enumerated
        assertTrue(major >= 1, "Vulkan API major version must be >= 1, got " + major);
    }
}
