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
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * VulkanDeviceContext contract tests — ADR-0111 §2, ADR-0112 T2.
 *
 * <p>ADR-0111 §2 specifies: per-thread VkCommandPool (command pools are externally
 * synchronized — unlike CUDA streams, they may NOT be shared across threads; thread-local
 * pool registry keyed by (thread, device) with trim on thread exit), timeline semaphore
 * (Vulkan 1.2) as the device's ordering spine, dedicated transfer queue when exposed by
 * the device family.</p>
 *
 * <p>Gaps G1/G2/G3 are closed by the native phase additions in NativeOps.h:
 * {@code vulkanGetThreadCommandPoolHandle(deviceId)},
 * {@code vulkanGetTimelineValue(deviceId)},
 * {@code vulkanHasDedicatedTransferQueue(deviceId)}.</p>
 *
 * <p>The Vulkan NativeOps comes from the multi-backend registry through
 * {@link VulkanTestDevices}. Single-device legs run on the selected device
 * ({@value VulkanTestDevices#DEVICE_NAME_REGEX_PROPERTY}, or the first enumerated device);
 * per-device contracts (command pool, timeline, transfer queue, same-device access,
 * setDevice/getDevice) iterate every enumerated device.</p>
 *
 * <p>Run with:
 * <pre>
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan \
 *     -Dtest=VulkanDeviceContextTest 2>&1 | tee /tmp/vulkan-ctx-test.log
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("VulkanDeviceContext contract (ADR-0111 §2, ADR-0112 T2)")
public class VulkanDeviceContextTest {

    private static NativeOps nativeOps;
    private static VulkanNativeOps vulkanOps;
    private static VulkanTestDevices.Selection selection;

    @BeforeAll
    static void initNativeOps() {
        nativeOps = VulkanTestDevices.vulkanOps();
        if (nativeOps == null) {
            log.warn("VulkanDeviceContextTest: Vulkan backend not loaded in this JVM");
            return;
        }
        vulkanOps = VulkanNativeOps.of(nativeOps);
        selection = VulkanTestDevices.select(nativeOps);
        log.info("VulkanDeviceContextTest: nativeOps={}; selected={}",
                nativeOps.getClass().getName(), selection);
    }

    // ── skip helpers ─────────────────────────────────────────────────────────

    /** Skip if the Vulkan backend is not loaded in this JVM. */
    private static void requireVulkanBackend() {
        assumeTrue(nativeOps != null,
                "Vulkan backend not loaded — nd4j-vulkan absent or native library failed to load.");
    }

    /** Skip if no physical Vulkan device is enumerated. */
    private static void requireVulkanDevice() {
        requireVulkanBackend();
        assumeTrue(selection != null,
                "getAvailableDevices() returned 0 — no Vulkan device enumerated. "
                + "Ensure a Vulkan ICD (NVIDIA driver or Mesa lavapipe) is installed.");
    }

    /** Restore the calling thread's device recorded before a test changed it. */
    private static void restoreDevice(int previousDevice) {
        if (previousDevice >= 0) {
            nativeOps.setDevice(previousDevice);
        }
    }

    // =========================================================================
    // CONTRACT LEGS: run on 0-device boxes (class / constructor contracts)
    // =========================================================================

    /**
     * The Vulkan NativeOps must be registered and constructed without throwing, even when
     * no Vulkan ICD is installed. This is the base precondition for all subsequent tests.
     */
    @Test
    @DisplayName("(contract) Vulkan NativeOps constructs without throwing on a 0-device box")
    void testBindingsConstructorNoThrow() {
        requireVulkanBackend();
        assertNotNull(nativeOps, "nativeOps must be non-null after @BeforeAll succeeded");
        log.info("Vulkan NativeOps instance class: {}", nativeOps.getClass().getName());
    }

    /**
     * getAvailableDevices() must return >= 0 and must NOT throw regardless of ICD
     * presence. Returns 0 on machines without a Vulkan ICD.
     */
    @Test
    @DisplayName("(contract) getAvailableDevices() >= 0 and does not throw")
    void testAvailableDevicesNonNegative() {
        requireVulkanBackend();
        int count = nativeOps.getAvailableDevices();
        assertTrue(count >= 0, "getAvailableDevices() must be >= 0, got " + count);
        log.info("getAvailableDevices() = {}", count);
    }

    /**
     * createStream() on the selected device must return a non-null handle.
     *
     * <p>Note: createStream() maps to a Vulkan command-buffer-submission stream
     * (wraps a VkQueue index or a per-thread submit ticket), NOT to a VkCommandPool.
     * Command-pool identity is checked by {@link #testG1TwoThreadsDistinctCommandPools}.</p>
     */
    @Test
    @DisplayName("(device) createStream() returns a non-null handle on the selected device")
    void testCreateStreamReturnsHandle() {
        requireVulkanDevice();
        int previous = nativeOps.getDevice();
        try {
            selection.activate();
            Pointer stream = nativeOps.createStream();
            assertNotNull(stream, "createStream() returned Java null on " + selection);
            assertFalse(stream.isNull(),
                    "createStream() returned a null Pointer on " + selection + ": "
                    + nativeOps.lastErrorMessage());
            log.info("createStream() on {} returned handle: {}", selection, stream);
        } finally {
            restoreDevice(previous);
        }
    }

    /**
     * Two threads calling createStream() on the selected device must receive independent
     * (non-null) handles. ADR-0111 §2: per-thread VkCommandPool — each thread gets its own
     * pool, so stream handles created on different threads must be distinct objects.
     * {@link #testG1TwoThreadsDistinctCommandPools} checks the pool handles directly; this
     * test retains the stream-address proxy as an additional cross-check.
     */
    @Test
    @DisplayName("(device) two threads get distinct stream handles (pool-isolation proxy)")
    void testTwoThreadsGetDistinctStreamHandles() throws Exception {
        requireVulkanDevice();

        AtomicLong ptr1 = new AtomicLong(-1);
        AtomicLong ptr2 = new AtomicLong(-1);
        AtomicReference<Throwable> err = new AtomicReference<>();
        CountDownLatch ready = new CountDownLatch(2);
        CountDownLatch go = new CountDownLatch(1);

        Runnable worker = () -> {
            int previous = nativeOps.getDevice();
            try {
                selection.activate();
                ready.countDown();
                go.await();
                Pointer stream = nativeOps.createStream();
                assertNotNull(stream, "createStream() returned Java null on " + selection);
                long addr = stream.address();
                if (ptr1.compareAndSet(-1, addr)) {
                    log.info("Thread {}: stream address = 0x{}", Thread.currentThread().getId(),
                            Long.toHexString(addr));
                } else {
                    ptr2.set(addr);
                    log.info("Thread {}: stream address = 0x{}", Thread.currentThread().getId(),
                            Long.toHexString(addr));
                }
            } catch (Throwable t) {
                err.set(t);
                ready.countDown();
            } finally {
                restoreDevice(previous);
            }
        };

        CompletableFuture<Void> f1 = CompletableFuture.runAsync(worker);
        CompletableFuture<Void> f2 = CompletableFuture.runAsync(worker);

        ready.await();
        go.countDown();
        CompletableFuture.allOf(f1, f2).join();

        assertNull(err.get(),
                "Exception in worker thread: " + (err.get() != null ? err.get().getMessage() : ""));
        assertTrue(ptr1.get() != -1, "Thread 1 did not receive a stream handle");
        assertTrue(ptr2.get() != -1, "Thread 2 did not receive a stream handle");

        // Pointer addresses must differ — same address would mean the same underlying
        // native object was returned, violating per-thread isolation.
        assertNotEquals(ptr1.get(), ptr2.get(),
                "Both threads received the same stream address (0x" + Long.toHexString(ptr1.get()) + ") on "
                + selection + " — per-thread pool isolation violated.");
        log.info("Two-thread stream handles on {}: 0x{} vs 0x{} — addresses differ",
                selection, Long.toHexString(ptr1.get()), Long.toHexString(ptr2.get()));
    }

    /**
     * G1: on every enumerated device, vulkanGetThreadCommandPoolHandle(deviceId) must return
     * a non-zero value, and two concurrent threads must get different values.
     * ADR-0111 §2: per-thread VkCommandPool keyed by (thread, device) — pools may NOT be
     * shared across threads.
     */
    @Test
    @DisplayName("(device, G1-closed) two threads receive distinct VkCommandPool handles on every device")
    void testG1TwoThreadsDistinctCommandPools() throws Exception {
        requireVulkanDevice();

        for (int deviceId : VulkanTestDevices.deviceIds(nativeOps)) {
            String deviceName = nativeOps.getDeviceName(deviceId);
            AtomicLong pool1 = new AtomicLong(-1);
            AtomicLong pool2 = new AtomicLong(-1);
            AtomicReference<Throwable> err = new AtomicReference<>();
            CountDownLatch ready = new CountDownLatch(2);
            CountDownLatch go = new CountDownLatch(1);

            Runnable worker = () -> {
                int previous = nativeOps.getDevice();
                try {
                    assertEquals(1, nativeOps.setDevice(deviceId),
                            () -> "setDevice(" + deviceId + ") must select Vulkan device '" + deviceName
                                    + "': " + nativeOps.lastErrorMessage());
                    ready.countDown();
                    go.await();
                    // Force the command pool to be lazily created for this thread.
                    nativeOps.createStream();
                    long handle = vulkanOps.vulkanGetThreadCommandPoolHandle(deviceId);
                    if (pool1.compareAndSet(-1, handle)) {
                        log.info("Thread {}: device {} commandPool handle = 0x{}",
                                Thread.currentThread().getId(), deviceId, Long.toHexString(handle));
                    } else {
                        pool2.set(handle);
                        log.info("Thread {}: device {} commandPool handle = 0x{}",
                                Thread.currentThread().getId(), deviceId, Long.toHexString(handle));
                    }
                } catch (Throwable t) {
                    err.set(t);
                    ready.countDown();
                } finally {
                    restoreDevice(previous);
                }
            };

            CompletableFuture<Void> f1 = CompletableFuture.runAsync(worker);
            CompletableFuture<Void> f2 = CompletableFuture.runAsync(worker);

            ready.await();
            go.countDown();
            CompletableFuture.allOf(f1, f2).join();

            String label = "device[" + deviceId + "]='" + deviceName + "'";
            assertNull(err.get(), label + ": exception in worker: " + err.get());
            assertNotEquals(-1L, pool1.get(), label + ": thread 1 did not set a pool handle");
            assertNotEquals(-1L, pool2.get(), label + ": thread 2 did not set a pool handle");

            // Per-thread command pools must be distinct non-null handles.
            assertNotEquals(0L, pool1.get(), label + ": thread 1 received null command-pool handle — pool not created");
            assertNotEquals(0L, pool2.get(), label + ": thread 2 received null command-pool handle — pool not created");
            assertNotEquals(pool1.get(), pool2.get(),
                    label + ": both threads received the same VkCommandPool handle (0x"
                    + Long.toHexString(pool1.get()) + ") — per-thread isolation violated (ADR-0111 §2)");
            log.info("G1 PASS {}: thread pools 0x{} vs 0x{} — distinct",
                    label, Long.toHexString(pool1.get()), Long.toHexString(pool2.get()));
        }
    }

    /**
     * streamSynchronize() on a freshly created stream on the selected device must return a
     * success code and not crash: syncing a stream that has had no work submitted must be a
     * no-op that does not hang or fault.
     */
    @Test
    @DisplayName("(device) streamSynchronize on a fresh stream succeeds and does not hang")
    void testStreamSynchronizeSucceeds() {
        requireVulkanDevice();
        int previous = nativeOps.getDevice();
        try {
            selection.activate();
            Pointer stream = nativeOps.createStream();
            assertNotNull(stream, "createStream() returned null on " + selection);

            int result = nativeOps.streamSynchronize(stream);
            // A return value of 0 (success) or 1 (also success in some impls) is acceptable.
            // The key contract is: must not throw, must not return a clearly-error code.
            assertTrue(result >= 0,
                    "streamSynchronize() returned negative error code " + result + " on " + selection
                    + " — timeline drain failed or stream handle corrupted: " + nativeOps.lastErrorMessage());
            log.info("streamSynchronize() on fresh stream ({}) returned {}", selection, result);
        } finally {
            restoreDevice(previous);
        }
    }

    /**
     * Sequential streamSynchronize() calls on the same stream must all succeed: the
     * timeline's done-state is idempotent (draining a quiescent stream must not error or
     * corrupt internal state). After each sync the selected device's
     * vulkanGetTimelineValue must be non-decreasing (G2).
     */
    @Test
    @DisplayName("(device) sequential streamSynchronize() calls are idempotent")
    void testStreamSynchronizeIdempotent() {
        requireVulkanDevice();
        int previous = nativeOps.getDevice();
        try {
            int deviceId = selection.activate();
            Pointer stream = nativeOps.createStream();
            assertNotNull(stream, "createStream() returned null on " + selection);

            long prevTimeline = -1;
            for (int i = 0; i < 5; i++) {
                int result = nativeOps.streamSynchronize(stream);
                assertTrue(result >= 0,
                        "streamSynchronize() iteration " + i + " returned " + result
                        + " (negative = error) on " + selection + ": " + nativeOps.lastErrorMessage());
                // G2: timeline value must be monotonically non-decreasing.
                long tl = vulkanOps.vulkanGetTimelineValue(deviceId);
                assertTrue(tl >= 0, "vulkanGetTimelineValue(" + deviceId + ") returned negative value " + tl);
                if (prevTimeline >= 0) {
                    assertTrue(tl >= prevTimeline,
                            "Timeline value on " + selection + " decreased from " + prevTimeline + " to " + tl
                            + " at iteration " + i + " — monotonicity violated (ADR-0111 §2)");
                }
                prevTimeline = tl;
            }
            log.info("G2: sequential streamSynchronize() x5 idempotent on {}; final timeline={}",
                    selection, prevTimeline);
        } finally {
            restoreDevice(previous);
        }
    }

    /**
     * G2: on every enumerated device, vulkanGetTimelineValue(deviceId) must return >= 0 and
     * be non-decreasing across back-to-back calls. Value 0 is acceptable when the device does
     * not support timeline semaphores (ADR-0111 §2 permits VK_NULL_HANDLE → 0 fallback).
     */
    @Test
    @DisplayName("(device, G2-closed) vulkanGetTimelineValue is non-negative and non-decreasing on every device")
    void testG2TimelineValueMonotonic() {
        requireVulkanDevice();
        for (int deviceId : VulkanTestDevices.deviceIds(nativeOps)) {
            long v1 = vulkanOps.vulkanGetTimelineValue(deviceId);
            long v2 = vulkanOps.vulkanGetTimelineValue(deviceId);
            assertTrue(v1 >= 0, "vulkanGetTimelineValue(" + deviceId + ") call-1 returned negative: " + v1);
            assertTrue(v2 >= 0, "vulkanGetTimelineValue(" + deviceId + ") call-2 returned negative: " + v2);
            assertTrue(v2 >= v1,
                    "Timeline of device " + deviceId + " decreased from " + v1 + " to " + v2
                    + " — monotonicity violated (ADR-0111 §2)");
            log.info("G2 PASS device {}: timelineValue call1={} call2={} — non-decreasing", deviceId, v1, v2);
        }
    }

    /**
     * Same-device access must follow the NativeOps contract established by CUDA: every
     * device can always access its own allocations. Cross-device Vulkan access remains
     * capability-driven and may be false for distinct physical devices.
     */
    @Test
    @DisplayName("(device) isPeerAccessSupported(d,d) follows the CUDA same-device contract on every device")
    void testPeerAccessSupportedNoThrow() {
        requireVulkanDevice();
        for (int deviceId : VulkanTestDevices.deviceIds(nativeOps)) {
            assertTrue(nativeOps.isPeerAccessSupported(deviceId, deviceId),
                    "isPeerAccessSupported(" + deviceId + "," + deviceId + ") must be true for same-device access");
            log.info("isPeerAccessSupported({},{}) = true (CUDA-aligned same-device contract)", deviceId, deviceId);
        }
    }

    /**
     * G3: vulkanHasDedicatedTransferQueue(deviceId) must not throw on any enumerated device.
     * The return value is device-dependent — discrete GPUs typically expose a dedicated DMA
     * queue; UMA and lavapipe software renderers usually do not.
     */
    @Test
    @DisplayName("(device, G3-closed) vulkanHasDedicatedTransferQueue does not throw on every device")
    void testG3HasDedicatedTransferQueue() {
        requireVulkanDevice();
        for (int deviceId : VulkanTestDevices.deviceIds(nativeOps)) {
            boolean hasDedicated = vulkanOps.vulkanHasDedicatedTransferQueue(deviceId);
            // Value is device-dependent — we do not assert true or false since both are valid.
            log.info("G3: vulkanHasDedicatedTransferQueue({}) ('{}') = {} "
                    + "(true = discrete GPU with DMA queue; false = UMA/lavapipe)",
                    deviceId, nativeOps.getDeviceName(deviceId), hasDedicated);
        }
    }

    /**
     * setDevice(d) and getDevice() must be consistent (thread-local device selection
     * contract), mirroring VulkanDeviceManagementTest from the context perspective: a thread
     * that sets its device and then queries must observe the same value. Checked for the
     * selected device first, then every enumerated device; the thread's previous device is
     * restored afterwards.
     */
    @Test
    @DisplayName("(device) setDevice(d)/getDevice() thread-local consistency")
    void testSetGetDeviceConsistency() {
        requireVulkanDevice();
        int previous = nativeOps.getDevice();
        try {
            int selectedId = selection.activate();
            assertEquals(selectedId, nativeOps.getDevice(),
                    "getDevice() must return " + selectedId + " after activating " + selection);
            for (int deviceId : VulkanTestDevices.deviceIds(nativeOps)) {
                int setResult = nativeOps.setDevice(deviceId);
                assertEquals(1, setResult,
                        () -> "setDevice(" + deviceId + ") failed: " + nativeOps.lastErrorMessage());
                int got = nativeOps.getDevice();
                assertEquals(deviceId, got, "getDevice() must return " + deviceId + " after setDevice(" + deviceId + ")");
                log.info("setDevice({}) = {}, getDevice() = {}", deviceId, setResult, got);
            }
        } finally {
            restoreDevice(previous);
        }
    }
}
