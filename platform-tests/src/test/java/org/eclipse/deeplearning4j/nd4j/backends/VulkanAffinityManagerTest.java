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
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.concurrency.DeviceIDProvider;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.MemoryWorkspaceManager;
import org.nd4j.linalg.api.memory.provider.BasicWorkspaceManager;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;

import java.io.InputStream;
import java.util.Properties;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Tests for the Vulkan affinity manager — the Vulkan thread-to-device binding layer — and
 * the rest of the Vulkan backend wiring declared in {@code nd4j-vulkan.properties}.
 *
 * <p>Everything is reached through the generic nd4j-api surface ({@link Nd4j#getAffinityManager()},
 * {@link Nd4j#getMemoryManager()}, {@link Nd4j#getWorkspaceManager()},
 * {@link Nd4j#getDeviceIdProvider()}, {@link Nd4j#getDataBufferFactory()},
 * {@link Nd4j#getBackend()}) so this test compiles without nd4j-vulkan on the classpath
 * (it is provided by {@code -Ptest-vulkan}). The test runs only when the active Nd4j
 * executioner is Vulkan.</p>
 *
 * <p>The device legs bind the device selected by {@link VulkanTestDevices}
 * ({@value VulkanTestDevices#DEVICE_NAME_REGEX_PROPERTY}, or the first enumerated device)
 * and restore the thread's previous binding afterwards; per-device identity checks iterate
 * every enumerated device.</p>
 *
 * <p>Run:</p>
 * <pre>
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan \
 *     -Dtest=VulkanAffinityManagerTest 2>&1 | tee /tmp/vulkan-affinity-test.log
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("VulkanAffinityManager — device binding contract")
public class VulkanAffinityManagerTest {

    private static final String AFFINITY_CLASS  = "org.nd4j.linalg.vulkan.VulkanAffinityManager";
    private static final String MEMORY_CLASS    = "org.nd4j.linalg.vulkan.VulkanMemoryManager";
    private static final String DEVID_CLASS     = "org.nd4j.linalg.vulkan.VulkanDeviceIDProvider";
    private static final String WORKSPACE_CLASS = "org.nd4j.linalg.vulkan.VulkanWorkspaceManager";
    private static final String BUFFER_FACTORY_CLASS = "org.nd4j.linalg.vulkan.VulkanDataBufferFactory";

    /** Whether the active Nd4j backend is Vulkan. */
    private static boolean vulkanActive = false;

    /** The active affinity manager when the Vulkan backend is active. */
    private static AffinityManager affinityManager;

    /** Device count reported by the manager. */
    private static int deviceCount = 0;

    /** Device under test; {@code null} when no Vulkan device enumerates. */
    private static VulkanTestDevices.Selection selection;

    @BeforeAll
    static void init() {
        vulkanActive = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
        if (!vulkanActive) {
            log.warn("Active Nd4j executioner is {} — Vulkan backend not loaded",
                    Nd4j.getExecutioner().type());
            return;
        }
        affinityManager = Nd4j.getAffinityManager();
        deviceCount = affinityManager.getNumberOfDevices();
        selection = VulkanTestDevices.select();
        log.info("Vulkan affinity manager {} loaded. deviceCount={}, selected={}",
                affinityManager.getClass().getName(), deviceCount, selection);
    }

    private static void requireVulkanBackend() {
        assumeTrue(vulkanActive, "Vulkan backend not loaded — run with -Ptest-vulkan");
    }

    private static void requireVulkanDevice() {
        requireVulkanBackend();
        assumeTrue(selection != null, "No Vulkan device enumerated");
    }

    /** Restore a binding captured with {@link AffinityManager#getDeviceForCurrentThread()}. */
    private static void restoreBinding(Integer previous) {
        if (previous != null && previous >= 0) {
            affinityManager.setDeviceForCurrentThread(previous);
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Backend contract
    // ─────────────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("Nd4j uses the Vulkan affinity manager")
    void testClassOnClasspath() {
        requireVulkanBackend();
        assertNotNull(affinityManager, "Nd4j.getAffinityManager() must not be null");
        assertEquals(AFFINITY_CLASS, affinityManager.getClass().getName(),
                "The Vulkan backend must install VulkanAffinityManager");
    }

    @Test
    @DisplayName("getNumberOfDevices() returns >= 0 and does not throw")
    void testDeviceCountNonNegative() {
        requireVulkanBackend();
        assertTrue(deviceCount >= 0,
                "getNumberOfDevices() must return >= 0, got " + deviceCount);
        log.info("VulkanAffinityManager.getNumberOfDevices() = {}", deviceCount);
    }

    @Test
    @DisplayName("getDeviceForCurrentThread() does not throw")
    void testGetDeviceForCurrentThreadNoThrow() {
        requireVulkanBackend();
        assertDoesNotThrow(() -> {
            Integer dev = affinityManager.getDeviceForCurrentThread();
            log.info("getDeviceForCurrentThread() = {} (deviceCount={})", dev, deviceCount);
        }, "getDeviceForCurrentThread() must not throw");
    }

    @Test
    @DisplayName("isCpuDevice(CPU_DEVICE_ID=-1) returns true; isCpuDevice(d) returns false for every Vulkan device")
    void testIsCpuDevice() {
        requireVulkanBackend();
        // CPU_DEVICE_ID is -1 per AffinityManager contract.
        assertTrue(affinityManager.isCpuDevice(-1), "isCpuDevice(-1) must return true");
        for (int deviceId = 0; deviceId < deviceCount; deviceId++) {
            assertFalse(affinityManager.isCpuDevice(deviceId),
                    "isCpuDevice(" + deviceId + ") must return false for a Vulkan device");
        }
    }

    @Test
    @DisplayName("Vulkan devices retain Vulkan identity in types and descriptors")
    void testGetDeviceType() {
        requireVulkanDevice();
        assertEquals(DeviceType.CPU, affinityManager.getDeviceType(-1),
                "getDeviceType(-1) must be CPU");
        for (int deviceId = 0; deviceId < deviceCount; deviceId++) {
            DeviceDescriptor descriptor = affinityManager.getDeviceDescriptor(deviceId);
            assertEquals(DeviceType.VULKAN_GPU, affinityManager.getDeviceType(deviceId),
                    "getDeviceType(" + deviceId + ") must identify the Vulkan backend");
            assertEquals(DeviceType.VULKAN_GPU, descriptor.getDeviceType(),
                    "Vulkan device descriptor " + deviceId + " must not be labeled as CUDA");
            assertEquals("vulkan", descriptor.getBackendId());
            assertEquals(deviceId, descriptor.getDeviceIndex());
        }
    }

    @Test
    @DisplayName("isCrossDeviceAccessSupported() returns false (Vulkan has no UVA)")
    void testCrossDeviceAccess() {
        requireVulkanBackend();
        assertFalse(affinityManager.isCrossDeviceAccessSupported(),
                "Vulkan has no UVA/peer path — isCrossDeviceAccessSupported() must return false");
    }

    // ─────────────────────────────────────────────────────────────────────────
    // DEVICE leg (requires at least one Vulkan device)
    // ─────────────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("thread-binding roundtrip: setDeviceForCurrentThread / getDeviceForCurrentThread")
    void testThreadBindingRoundtrip() {
        requireVulkanDevice();
        int target = selection.deviceId();
        Integer previous = affinityManager.getDeviceForCurrentThread();
        try {
            affinityManager.setDeviceForCurrentThread(target);
            int result = affinityManager.getDeviceForCurrentThread();
            assertEquals(target, result, "getDeviceForCurrentThread() must return " + target
                    + " after setDeviceForCurrentThread(" + target + ") on " + selection);
            log.info("Thread-binding roundtrip passed: setDevice({}) -> getDevice()={}", target, result);
        } finally {
            restoreBinding(previous);
        }
    }

    @Test
    @DisplayName("two threads get independent device bindings")
    void testTwoThreadsIndependentBindings() {
        requireVulkanDevice();
        int target = selection.deviceId();

        AtomicInteger t1DevAfterSet  = new AtomicInteger(-99);
        AtomicInteger t2DevAfterSet  = new AtomicInteger(-99);
        AtomicReference<Throwable> error = new AtomicReference<>();

        Runnable bindSelected = () -> {
            Integer previous = affinityManager.getDeviceForCurrentThread();
            try {
                affinityManager.setDeviceForCurrentThread(target);
                int dev = affinityManager.getDeviceForCurrentThread();
                if (!t1DevAfterSet.compareAndSet(-99, dev)) {
                    t2DevAfterSet.set(dev);
                }
            } catch (Throwable t) {
                error.set(t);
            } finally {
                restoreBinding(previous);
            }
        };

        CompletableFuture<Void> f1 = CompletableFuture.runAsync(bindSelected);
        CompletableFuture<Void> f2 = CompletableFuture.runAsync(bindSelected);

        CompletableFuture.allOf(f1, f2).join();
        assertNull(error.get(),
                "Exception in one of the device-binding threads: " + error.get());
        assertEquals(target, t1DevAfterSet.get(),
                "Thread 1 must see device " + target + " after set");
        assertEquals(target, t2DevAfterSet.get(),
                "Thread 2 must see device " + target + " after set");

        log.info("Two-thread binding on {}: t1={} t2={}", selection, t1DevAfterSet.get(), t2DevAfterSet.get());
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Memory manager contract leg
    // ─────────────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("Nd4j uses the Vulkan memory manager")
    void testMemoryManagerClassLoads() {
        requireVulkanBackend();
        assertNotNull(Nd4j.getMemoryManager(), "Nd4j.getMemoryManager() must not be null");
        assertEquals(MEMORY_CLASS, Nd4j.getMemoryManager().getClass().getName(),
                "The Vulkan backend must install VulkanMemoryManager");
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Device ID provider contract leg
    // ─────────────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("VulkanDeviceIDProvider.getDeviceId() follows the thread's device binding")
    void testDeviceIDProvider() {
        requireVulkanDevice();
        DeviceIDProvider provider = Nd4j.getDeviceIdProvider();
        assertNotNull(provider, "Nd4j.getDeviceIdProvider() must not be null");
        assertEquals(DEVID_CLASS, provider.getClass().getName(),
                "The Vulkan backend must install VulkanDeviceIDProvider");

        int target = selection.deviceId();
        Integer previous = affinityManager.getDeviceForCurrentThread();
        try {
            affinityManager.setDeviceForCurrentThread(target);
            int id = provider.getDeviceId();
            assertEquals(target, id, "VulkanDeviceIDProvider.getDeviceId() must report the thread's bound device "
                    + selection);
            log.info("VulkanDeviceIDProvider.getDeviceId() = {}", id);
        } finally {
            restoreBinding(previous);
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Workspace manager contract leg
    // ─────────────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("VulkanWorkspaceManager follows CUDA's native-device workspace boundary")
    void testWorkspaceManagerClass() {
        requireVulkanBackend();
        MemoryWorkspaceManager workspaceManager = Nd4j.getWorkspaceManager();
        assertNotNull(workspaceManager, "Nd4j.getWorkspaceManager() must not be null");
        assertEquals(WORKSPACE_CLASS, workspaceManager.getClass().getName(),
                "The Vulkan backend must install VulkanWorkspaceManager");
        assertSame(BasicWorkspaceManager.class, workspaceManager.getClass().getSuperclass(),
                "VulkanWorkspaceManager must directly extend BasicWorkspaceManager, "
                        + "matching CUDA's native-device workspace boundary");
        log.info("VulkanWorkspaceManager uses the native-device workspace boundary: OK");
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Properties contract leg — verify all flipped keys are wired
    // ─────────────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("nd4j-vulkan.properties has all P4 keys flipped to Vulkan classes")
    void testPropertiesKeysFlipped() throws Exception {
        requireVulkanBackend();
        Properties props = new Properties();
        try (InputStream is = Nd4j.getBackend().getConfigurationResource().getInputStream()) {
            assertNotNull(is, "The Vulkan backend configuration resource (/nd4j-vulkan.properties) must exist");
            props.load(is);
        }

        // Step 1 — affinitymanager
        assertEquals(AFFINITY_CLASS, props.getProperty("affinitymanager"),
                "affinitymanager must point to VulkanAffinityManager");

        // Step 2 — memorymanager
        assertEquals(MEMORY_CLASS, props.getProperty("memorymanager"),
                "memorymanager must point to VulkanMemoryManager");

        // Step 3 — deviceidprovider
        assertEquals(DEVID_CLASS, props.getProperty("deviceidprovider"),
                "deviceidprovider must point to VulkanDeviceIDProvider");

        // Step 4 — workspacemanager
        assertEquals(WORKSPACE_CLASS, props.getProperty("workspacemanager"),
                "workspacemanager must point to VulkanWorkspaceManager");

        // The dual-buffer surface is active, so allocation must use the Vulkan factory.
        assertEquals(BUFFER_FACTORY_CLASS, props.getProperty("databufferfactory"),
                "databufferfactory must point to VulkanDataBufferFactory");
        assertEquals(BUFFER_FACTORY_CLASS, Nd4j.getDataBufferFactory().getClass().getName(),
                "Nd4j must allocate through VulkanDataBufferFactory");

        log.info("All P4 properties keys verified as flipped to Vulkan implementations");
    }
}
