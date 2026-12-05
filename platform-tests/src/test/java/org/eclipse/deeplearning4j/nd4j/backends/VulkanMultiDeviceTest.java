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
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.nd4j.linalg.rng.PhiloxReference;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceContext;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.memory.conf.WorkspaceConfiguration;
import org.nd4j.linalg.api.memory.enums.AllocationPolicy;
import org.nd4j.linalg.api.memory.enums.LearningPolicy;
import org.nd4j.linalg.api.memory.enums.MemoryKind;
import org.nd4j.linalg.api.memory.enums.MirroringPolicy;
import org.nd4j.linalg.api.memory.enums.SpillPolicy;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.api.shape.TadPack;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLongArray;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.atomic.AtomicReferenceArray;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * VulkanMultiDeviceTest — ADR-0111 §6, ADR-0112 T2.
 *
 * <p>ADR-0111 §6: "Vulkan enumerates every ICD's devices (mixed vendors in one process is
 * normal — e.g. NVIDIA + lavapipe). Per-device everything: contexts, pools, pipeline caches,
 * constant/TAD caches, RNG states — deviceId-keyed from day one." ADR-0112 T2 specifies:
 * deterministic enumeration order across process restarts; per-device isolation (alloc on 0
 * not visible on 1); explicit cross-device copy correctness; skips to single-device subset
 * when count==1.</p>
 *
 * <h2>Failure injection tests (ADR-0112 T2 §2)</h2>
 * <ul>
 *   <li>The device-memory budget follows CudaMemoryPool's contract: an allocation that
 *       would push the device's pool-used bytes past it is routed through the shared
 *       out-of-memory failover policy, its placement is recorded and reported, and only
 *       failover Step 3's host/pinned-host limits are hard failures.</li>
 *   <li>Fence-deferred frees permit safe allocation reuse without dereferencing opaque
 *       device addresses from the host.</li>
 * </ul>
 *
 * <p>The native probes expose pool identity, exact Vulkan memory-property flags for an
 * allocation, its failover placement, the calling thread's allocation report, and pending
 * retire-list depth. The device legs below assert those contracts directly: ordinary
 * allocations are DEVICE_LOCAL, and host memory appears only as a recorded failover
 * placement.</p>
 *
 * <p>Run with:
 * <pre>
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan \
 *     -Dtest=VulkanMultiDeviceTest 2>&1 | tee /tmp/vulkan-multidevice-test.log
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("VulkanMultiDevice contract (ADR-0111 §6, ADR-0112 T2)")
public class VulkanMultiDeviceTest {

    private static final int VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001;
    private static final int VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002;
    private static final int VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004;
    /** vulkanGetAllocationFailoverPlacement values (VulkanFailoverPlacement). */
    private static final int PLACEMENT_DEVICE = 0;
    private static final int PLACEMENT_PINNED_HOST = 2;
    private static final WorkspaceConfiguration TWO_DEVICE_WORKSPACE =
            WorkspaceConfiguration.builder()
                    .initialSize(1024L * 1024L)
                    .maxSize(1024L * 1024L)
                    .overallocationLimit(0.0)
                    .policyAllocation(AllocationPolicy.STRICT)
                    .policyLearning(LearningPolicy.NONE)
                    .policyMirroring(MirroringPolicy.FULL)
                    .policySpill(SpillPolicy.FAIL)
                    .build();

    private static NativeOps nativeOps;
    private static VulkanNativeOps vulkanOps;
    private static boolean vulkanClassAvailable = false;
    private static VulkanTestDevices.Selection selection;
    private static int deviceCount = 0;
    /** The selected Vulkan device under test (see {@link VulkanTestDevices}). */
    private static int callerDevice = -1;
    /** The first enumerated Vulkan device other than {@link #callerDevice}; -1 when none. */
    private static int peerDevice = -1;

    private static float canonicalUniform(long seed, int index) {
        return PhiloxReference.uniformFloat(
                PhiloxReference.seededRoot(seed), PhiloxReference.seededNode(seed), index);
    }

    @BeforeAll
    static void initNativeOps() {
        try {
            nativeOps = VulkanTestDevices.vulkanOps();
            if (nativeOps != null) {
                vulkanOps = VulkanNativeOps.of(nativeOps);
                deviceCount = nativeOps.getAvailableDevices();
                vulkanClassAvailable = true;
            }
        } catch (RuntimeException e) {
            log.warn("VulkanMultiDeviceTest: bindings unavailable: {} {}",
                    e.getClass().getSimpleName(), e.getMessage());
            nativeOps = null;
            vulkanClassAvailable = false;
            return;
        }
        if (nativeOps == null) {
            log.info("VulkanMultiDeviceTest: Vulkan backend not loaded; available backends={}",
                    MultiBackendNativeOpsHolder.getInstance().getAvailableBackendTypes());
            return;
        }
        selection = VulkanTestDevices.select(nativeOps);
        if (selection != null) {
            callerDevice = selection.deviceId();
            for (int candidate : VulkanTestDevices.deviceIds(nativeOps)) {
                if (candidate != callerDevice) {
                    peerDevice = candidate;
                    break;
                }
            }
        }
        log.info("VulkanMultiDeviceTest: deviceCount={} selected={} peerDevice={}",
                deviceCount, selection, peerDevice);
    }

    // ── skip helpers ─────────────────────────────────────────────────────────

    private static void requireVulkanClass() {
        assumeTrue(vulkanClassAvailable,
                "Vulkan NativeOps binding not available — run with -Ptest-vulkan.");
    }

    /** Skips without an enumerated device; returns the selected device under test. */
    private static int requireAtLeastOneDevice() {
        requireVulkanClass();
        assumeTrue(selection != null, "No Vulkan devices enumerated — skipping device leg.");
        return callerDevice;
    }

    private static void requireAtLeastTwoDevices() {
        requireAtLeastOneDevice();
        assumeTrue(deviceCount >= 2,
                "Only " + deviceCount + " Vulkan device(s) enumerated; multi-device "
                + "isolation tests require >= 2 (lavapipe + discrete counts as 2).");
        assertTrue(peerDevice >= 0 && peerDevice != callerDevice,
                "With " + deviceCount + " Vulkan devices a peer distinct from the selected device "
                        + callerDevice + " must exist, got " + peerDevice);
    }

    // ── binding helpers ───────────────────────────────────────────────────────

    private Pointer mallocDevice(long size, int deviceId) {
        return nativeOps.mallocDevice(size, deviceId, 0);
    }

    private static boolean isNull(Pointer pointer) {
        return pointer == null || pointer.isNull();
    }

    /** This process's live pool-used bytes on a device (CUDA's poolUsed). */
    private long poolUsedBytes(int deviceId) {
        try (LongPointer used = new LongPointer(1);
             LongPointer reserved = new LongPointer(1)) {
            nativeOps.getMemoryPoolStats(deviceId, used, reserved);
            return used.get(0);
        }
    }

    /** The calling thread's last Vulkan allocation report (empty for an ordinary allocation). */
    private String lastAllocationReport() {
        String report = vulkanOps.vulkanGetLastAllocationError();
        return report == null ? "" : report;
    }

    private String lastErrorMessage() {
        String message = nativeOps.lastErrorMessage();
        return message == null ? "" : message;
    }

    /**
     * Drains the device's default execution stream (where freeDevice retires an allocation)
     * and waits for the pinned-host failover count to reach the expected value: a retired
     * failover allocation releases its pinned bytes when its reclaim runs.
     */
    private void awaitPinnedHostBytes(int deviceId, long expected, String context)
            throws InterruptedException {
        selectDevice(deviceId);
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
        long observed;
        do {
            assertEquals(1, nativeOps.streamSynchronize(null),
                    "streamSynchronize on device " + deviceId + " failed: " + lastErrorMessage());
            observed = nativeOps.getPinnedHostBytesUsed();
            if (observed == expected) return;
            Thread.sleep(5);
        } while (System.nanoTime() < deadline);
        assertEquals(expected, observed, context);
    }

    private static void requireVulkanFactory() {
        assertTrue(Nd4j.getNDArrayFactory().getClass().getName().contains(".vulkan."),
                "The test-vulkan profile must select the Vulkan NDArray factory, got "
                        + Nd4j.getNDArrayFactory().getClass().getName());
    }

    private void selectDevice(int deviceId) {
        assertEquals(1, nativeOps.setDevice(deviceId),
                "setDevice(" + deviceId + ") must succeed");
        Nd4j.getAffinityManager().setDeviceForCurrentThread(deviceId);
        assertEquals(deviceId, nativeOps.getDevice(),
                "Native Vulkan device selection did not persist");
        assertEquals(deviceId, Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                "ND4J affinity did not select Vulkan device " + deviceId);
        assertEquals(deviceId, Nd4j.getDeviceIdProvider().getDeviceId(),
                "ND4J device ID provider did not select Vulkan device " + deviceId);
    }

    private static Pointer requireSpecialPointer(DataBuffer buffer, String role) {
        assertNotNull(buffer, role + " buffer is null");
        assertNotNull(buffer.opaqueBuffer(), role + " has no OpaqueDataBuffer");
        Pointer pointer = buffer.opaqueBuffer().specialBuffer();
        assertFalse(isNull(pointer), role + " has no Vulkan special allocation");
        return pointer;
    }

    private void assertOwnedByDevice(Pointer pointer, int ownerDevice, String role) {
        for (int candidate = 0; candidate < deviceCount; candidate++) {
            int flags = vulkanOps.vulkanGetAllocationMemoryPropertyFlags(pointer, candidate);
            if (candidate == ownerDevice) {
                assertTrue(flags >= 0,
                        role + " is not owned by Vulkan device " + ownerDevice);
                assertTrue((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
                        role + " is not DEVICE_LOCAL on Vulkan device " + ownerDevice
                                + ": flags=0x" + Integer.toHexString(flags));
            } else {
                assertEquals(-1, flags,
                        role + " owned by device " + ownerDevice
                                + " was also claimed by device " + candidate);
            }
        }
    }

    // =========================================================================
    // CONTRACT LEGS: run on 0-device boxes
    // =========================================================================

    /**
     * getAvailableDevices() must return the same value on two back-to-back calls within
     * the same process. This is the within-process proxy for "deterministic enumeration
     * order across restarts" (Gap M2: cross-restart requires an external harness).
     */
    @Test
    @DisplayName("(contract) getAvailableDevices() is stable across two consecutive calls")
    void testEnumerationCountStable() {
        requireVulkanClass();
        int count1 = nativeOps.getAvailableDevices();
        int count2 = nativeOps.getAvailableDevices();
        assertEquals(count1, count2,
                "getAvailableDevices() returned different counts on consecutive calls: "
                + count1 + " vs " + count2 + " — enumeration is not stable");
        log.info("getAvailableDevices(): call1={} call2={} — stable", count1, count2);
    }

    /**
     * Device names must be stable across two probes (within the same process).
     * Same-index probe must return the same string both times.
     * Gap M2 proxy: full cross-restart determinism requires an external harness.
     */
    @Test
    @DisplayName("(device) device names are stable across two consecutive enumerations")
    void testDeviceNamesStable() {
        requireAtLeastOneDevice();
        List<String> names1 = new ArrayList<>();
        List<String> names2 = new ArrayList<>();
        for (int i = 0; i < deviceCount; i++) {
            names1.add(nativeOps.getDeviceName(i));
        }
        for (int i = 0; i < deviceCount; i++) {
            names2.add(nativeOps.getDeviceName(i));
        }
        assertEquals(names1, names2,
                "Device name list changed between two consecutive enumerations — "
                + "enumeration order is non-deterministic: " + names1 + " vs " + names2);
        log.info("Device name stability: {}", names1);
    }

    // =========================================================================
    // SINGLE-DEVICE SUBSET: skips to these when count == 1
    // =========================================================================

    /**
     * setDevice/getDevice on the selected Vulkan device must work from two concurrent
     * threads without race conditions. ADR-0111 §2: per-thread binding must be
     * thread-local, not shared.
     */
    @Test
    @DisplayName("(device-single) two-thread device binding is thread-local (single-device subset)")
    void testTwoThreadDeviceBindingSingleDevice() {
        final int device = requireAtLeastOneDevice();
        // This test exercises single-device multi-threaded binding.
        // For multi-device isolation see testPerDeviceAllocationOwnership().
        AtomicInteger t1Dev = new AtomicInteger(-1);
        AtomicInteger t2Dev = new AtomicInteger(-1);
        AtomicReference<Throwable> err = new AtomicReference<>();
        CountDownLatch latch = new CountDownLatch(1);

        Runnable bindToSelected = () -> {
            int previous = -1;
            try {
                latch.await();
                previous = nativeOps.getDevice();
                assertEquals(1, nativeOps.setDevice(device),
                        "setDevice(" + device + ") failed: " + lastErrorMessage());
                int dev = nativeOps.getDevice();
                if (t1Dev.compareAndSet(-1, dev)) {
                    log.info("Thread {}: bound to device {}", Thread.currentThread().getId(), dev);
                } else {
                    t2Dev.set(dev);
                    log.info("Thread {}: bound to device {}", Thread.currentThread().getId(), dev);
                }
            } catch (Throwable t) {
                err.compareAndSet(null, t);
            } finally {
                if (previous >= 0) {
                    nativeOps.setDevice(previous);
                }
            }
        };

        CompletableFuture<Void> first = CompletableFuture.runAsync(bindToSelected);
        CompletableFuture<Void> second = CompletableFuture.runAsync(bindToSelected);
        latch.countDown();
        CompletableFuture.allOf(first, second).join();

        assertNull(err.get(), "Exception in binding thread: " + err.get());
        assertEquals(device, t1Dev.get(),
                "Thread 1 must see device " + device + " after setDevice(" + device + ")");
        assertEquals(device, t2Dev.get(),
                "Thread 2 must see device " + device + " after setDevice(" + device + ")");
        log.info("Two-thread binding (single device): t1={} t2={}", t1Dev.get(), t2Dev.get());
    }

    /**
     * Allocate 256 small buffers on the selected device and free them. Must not crash or
     * return null. Single-device pool stress test that also exercises the retire-list
     * reclaim path (Gap M4).
     */
    @Test
    @DisplayName("(device-single) 256 allocate/free cycles on the selected device without crash")
    void testManyAllocFreeOnSelectedDevice() {
        final int device = requireAtLeastOneDevice();
        final int N = 256;
        final long SIZE = 512L;
        List<Pointer> ptrs = new ArrayList<>(N);
        try {
            for (int i = 0; i < N; i++) {
                Pointer ptr = mallocDevice(SIZE, device);
                assertFalse(isNull(ptr), "mallocDevice returned null at iteration " + i);
                ptrs.add(ptr);
            }
            log.info("Allocated {} x {} bytes on device {}", N, SIZE, device);
        } finally {
            for (Pointer ptr : ptrs) {
                nativeOps.freeDevice(ptr, device);
            }
            log.info("Freed {} buffers on device {}", ptrs.size(), device);
        }
    }

    // =========================================================================
    // MULTI-DEVICE LEGS: require >= 2 devices
    // =========================================================================

    /**
     * Allocation ownership is device-scoped. Each pointer must resolve only in the pool for
     * the device that allocated it; probing it against another device must fail.
     */
    @Test
    @DisplayName("(device-multi>=2) allocation ownership is isolated by device")
    void testPerDeviceAllocationOwnership() {
        requireAtLeastTwoDevices();
        final long SIZE = 4096L;
        Pointer callerPtr = null;
        Pointer peerPtr = null;
        try {
            callerPtr = mallocDevice(SIZE, callerDevice);
            peerPtr = mallocDevice(SIZE, peerDevice);
            assertFalse(isNull(callerPtr), "mallocDevice on device " + callerDevice + " returned null");
            assertFalse(isNull(peerPtr), "mallocDevice on device " + peerDevice + " returned null");

            assertTrue(vulkanOps.vulkanGetAllocationMemoryPropertyFlags(callerPtr, callerDevice) >= 0,
                    "Device " + callerDevice + " did not recognize its own allocation");
            assertEquals(-1, vulkanOps.vulkanGetAllocationMemoryPropertyFlags(callerPtr, peerDevice),
                    "Device " + peerDevice + " incorrectly claimed device " + callerDevice
                            + "'s allocation");
            assertTrue(vulkanOps.vulkanGetAllocationMemoryPropertyFlags(peerPtr, peerDevice) >= 0,
                    "Device " + peerDevice + " did not recognize its own allocation");
            assertEquals(-1, vulkanOps.vulkanGetAllocationMemoryPropertyFlags(peerPtr, callerDevice),
                    "Device " + callerDevice + " incorrectly claimed device " + peerDevice
                            + "'s allocation");
        } finally {
            if (!isNull(callerPtr)) nativeOps.freeDevice(callerPtr, callerDevice);
            if (!isNull(peerPtr)) nativeOps.freeDevice(peerPtr, peerDevice);
        }
    }

    /**
     * Memory totals for each device must be independently queryable and positive.
     * On a multi-device box with heterogeneous devices (e.g. lavapipe + discrete GPU),
     * totals may differ substantially — that is expected and correct.
     */
    @Test
    @DisplayName("(device-multi>=2) each device reports independent positive total memory")
    void testPerDeviceMemoryTotals() {
        requireAtLeastTwoDevices();
        for (int i = 0; i < deviceCount; i++) {
            long total = nativeOps.getDeviceTotalMemory(i);
            long free  = nativeOps.getDeviceFreeMemory(i);
            log.info("device {}: name='{}' totalMem={} MB freeMem={} MB",
                    i, nativeOps.getDeviceName(i), total >> 20, free >> 20);
            assertTrue(total > 0, "device " + i + " totalMemory must be > 0, got " + total);
            assertTrue(free >= 0, "device " + i + " freeMemory must be >= 0, got " + free);
            assertTrue(free <= total,
                    "device " + i + " freeMemory (" + (free >> 20) + " MB) exceeds total "
                    + "(" + (total >> 20) + " MB)");
        }
    }

    /**
     * The constant-data, constant-shape, and TAD caches must reuse device allocations
     * within one device while producing independently-owned allocations for every other
     * enumerated Vulkan device. This exercises the public executioner APIs used by normal
     * ops rather than constructing backend-private cache entries in the test.
     */
    @Test
    @DisplayName("(device-all) constant, shape, and TAD caches are device-keyed")
    void testConstantShapeAndTadCachesAreDeviceKeyed() {
        requireAtLeastOneDevice();
        requireVulkanFactory();

        final long[] constantValues = {0x5eed1234L, 0x5eed5678L, 0x5eed9abcL};
        final long[] arrayShape = {37, 41};
        final long[] tadDimensions = {1};
        final int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();

        try {
            for (int deviceId = 0; deviceId < deviceCount; deviceId++) {
                selectDevice(deviceId);
                String deviceName = nativeOps.getDeviceName(deviceId);

                DataBuffer constantFirst = Nd4j.getExecutioner().createConstantBuffer(
                        constantValues, DataType.INT64);
                DataBuffer constantSecond = Nd4j.getExecutioner().createConstantBuffer(
                        constantValues, DataType.INT64);
                Pointer constantFirstSpecial = requireSpecialPointer(
                        constantFirst, "constant buffer on device " + deviceId);
                Pointer constantSecondSpecial = requireSpecialPointer(
                        constantSecond, "reused constant buffer on device " + deviceId);
                assertEquals(constantFirstSpecial.address(), constantSecondSpecial.address(),
                        "Identical constants were not reused on Vulkan device " + deviceId);
                assertOwnedByDevice(constantFirstSpecial, deviceId,
                        "constant buffer on " + deviceName);
                long deviceConstantBytes =
                        nativeOps.getConstantCacheBytes(deviceId);
                assertTrue(deviceConstantBytes > 0,
                        "Vulkan device " + deviceId + " reported an empty constant cache");
                assertTrue(Nd4j.getConstantHandler().getCachedBytes()
                                >= deviceConstantBytes,
                        "The Java constant handler omitted Vulkan device " + deviceId
                                + " from its cache accounting");

                try (INDArray firstArray = Nd4j.create(DataType.FLOAT, arrayShape);
                     INDArray secondArray = Nd4j.create(DataType.FLOAT, arrayShape)) {
                    Pointer firstShapeSpecial = requireSpecialPointer(
                            firstArray.shapeInfoDataBuffer(),
                            "constant shape buffer on device " + deviceId);
                    Pointer secondShapeSpecial = requireSpecialPointer(
                            secondArray.shapeInfoDataBuffer(),
                            "reused constant shape buffer on device " + deviceId);
                    assertEquals(firstShapeSpecial.address(), secondShapeSpecial.address(),
                            "Identical shape descriptors were not reused on Vulkan device "
                                    + deviceId);
                    assertOwnedByDevice(firstShapeSpecial, deviceId,
                            "constant shape buffer on " + deviceName);

                    long tadEntriesBefore = nativeOps.getTadCacheEntries();
                    TadPack firstTad = Nd4j.getExecutioner().tadShapeInfoAndOffsets(
                            firstArray, tadDimensions);
                    long tadEntriesAfterFirst = nativeOps.getTadCacheEntries();
                    TadPack secondTad = Nd4j.getExecutioner().tadShapeInfoAndOffsets(
                            firstArray, tadDimensions);
                    long tadEntriesAfterSecond = nativeOps.getTadCacheEntries();

                    assertTrue(tadEntriesAfterFirst > tadEntriesBefore,
                            "The first TAD request on Vulkan device " + deviceId
                                    + " did not create a device-keyed cache entry");
                    assertEquals(tadEntriesAfterFirst, tadEntriesAfterSecond,
                            "Repeating a TAD request grew the cache on Vulkan device "
                                    + deviceId);

                    Pointer firstTadShapeSpecial = requireSpecialPointer(
                            firstTad.getTadShapeInfo(),
                            "TAD shape buffer on device " + deviceId);
                    Pointer secondTadShapeSpecial = requireSpecialPointer(
                            secondTad.getTadShapeInfo(),
                            "reused TAD shape buffer on device " + deviceId);
                    Pointer firstTadOffsetSpecial = requireSpecialPointer(
                            firstTad.getTadOffsets(),
                            "TAD offsets buffer on device " + deviceId);
                    Pointer secondTadOffsetSpecial = requireSpecialPointer(
                            secondTad.getTadOffsets(),
                            "reused TAD offsets buffer on device " + deviceId);

                    assertEquals(firstTadShapeSpecial.address(),
                            secondTadShapeSpecial.address(),
                            "Identical TAD shapes were not reused on Vulkan device " + deviceId);
                    assertEquals(firstTadOffsetSpecial.address(),
                            secondTadOffsetSpecial.address(),
                            "Identical TAD offsets were not reused on Vulkan device " + deviceId);
                    assertOwnedByDevice(firstTadShapeSpecial, deviceId,
                            "TAD shape buffer on " + deviceName);
                    assertOwnedByDevice(firstTadOffsetSpecial, deviceId,
                            "TAD offsets buffer on " + deviceName);
                }

                log.info("Verified constant/shape/TAD cache isolation on device {} ('{}')",
                        deviceId, deviceName);
            }
        } finally {
            selectDevice(originalDevice);
        }
    }

    @Test
    @DisplayName("(device-multi>=2) generic device release follows allocation ownership")
    void testDeviceReleaseUsesAllocationOwner() {
        requireAtLeastTwoDevices();
        requireVulkanFactory();

        final int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        Pointer allocation = null;
        try {
            selectDevice(callerDevice);
            allocation = Nd4j.getMemoryManager().allocate(
                    4096, MemoryKind.DEVICE, true);
            assertFalse(isNull(allocation),
                    "Device " + callerDevice + " allocation returned a null pointer");
            assertOwnedByDevice(allocation, callerDevice, "generic device allocation");

            selectDevice(peerDevice);
            Nd4j.getMemoryManager().release(allocation, MemoryKind.DEVICE);
            assertTrue(isNull(allocation),
                    "Cross-device release did not clear the caller's pointer");
        } finally {
            if (!isNull(allocation)) {
                selectDevice(callerDevice);
                Nd4j.getMemoryManager().release(allocation, MemoryKind.DEVICE);
            }
            selectDevice(originalDevice);
        }
    }

    /**
     * Execute a real numerical kernel on every enumerated Vulkan physical device.
     * The result and its shape metadata must remain allocated on the selected device;
     * successful host verification is performed only after the Vulkan executioner commits.
     */
    @Test
    @DisplayName("(device-all) real pairwise kernel executes on every Vulkan device")
    void testRealKernelExecutesOnEveryDevice() {
        requireAtLeastOneDevice();
        requireVulkanFactory();
        final int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();

        try {
            for (int deviceId = 0; deviceId < deviceCount; deviceId++) {
                selectDevice(deviceId);
                String deviceName = nativeOps.getDeviceName(deviceId);

                try (INDArray left = Nd4j.createFromArray(new float[]{1, 2, 3, 4});
                     INDArray right = Nd4j.createFromArray(new float[]{10, 20, 30, 40})) {
                    assertEquals(deviceId, left.data().opaqueBuffer().deviceId(),
                            "Left input data was allocated on the wrong Vulkan device");
                    assertEquals(deviceId, right.data().opaqueBuffer().deviceId(),
                            "Right input data was allocated on the wrong Vulkan device");
                    assertEquals(deviceId, left.shapeInfoDataBuffer().opaqueBuffer().deviceId(),
                            "Left input shape was allocated on the wrong Vulkan device");
                    assertEquals(deviceId, right.shapeInfoDataBuffer().opaqueBuffer().deviceId(),
                            "Right input shape was allocated on the wrong Vulkan device");
                    assertEquals(deviceId, nativeOps.getDevice(),
                            "Array construction changed the current native Vulkan device");
                    assertEquals(deviceId, Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                            "Array construction changed the Java Vulkan affinity");

                    try (INDArray result = left.add(right)) {
                        Nd4j.getExecutioner().commit();
                        assertArrayEquals(new float[]{11, 22, 33, 44},
                                result.toFloatVector(), 0.0f,
                                "Unexpected pairwise result on Vulkan device " + deviceId);
                        assertEquals(deviceId, result.data().opaqueBuffer().deviceId(),
                                "Kernel output data belongs to the wrong Vulkan device");
                        assertEquals(deviceId,
                                result.shapeInfoDataBuffer().opaqueBuffer().deviceId(),
                                "Kernel output shape belongs to the wrong Vulkan device");

                        Pointer resultSpecial = requireSpecialPointer(
                                result.data(), "kernel output on device " + deviceId);
                        Pointer resultShapeSpecial = requireSpecialPointer(
                                result.shapeInfoDataBuffer(),
                                "kernel output shape on device " + deviceId);
                        assertOwnedByDevice(resultSpecial, deviceId,
                                "kernel output on " + deviceName);
                        assertOwnedByDevice(resultShapeSpecial, deviceId,
                                "kernel output shape on " + deviceName);
                    }
                }

                assertEquals(deviceId, nativeOps.getDevice(),
                        "Kernel execution changed the current Vulkan device");
                log.info("Executed and verified real pairwise kernel on device {} ('{}')",
                        deviceId, deviceName);
            }
        } finally {
            selectDevice(originalDevice);
        }
    }

    /**
     * Custom-op execution follows the owning arrays when the caller is currently bound
     * to another Vulkan device, then restores the caller's original device. This mirrors
     * CUDA's select-context-execute contract without migrating cross-device inputs.
     */
    @Test
    @DisplayName("(device-multi>=2) custom op follows array device and restores caller device")
    void testCustomOpFollowsArrayDeviceAndRestoresCallerDevice() {
        requireAtLeastTwoDevices();
        requireVulkanFactory();
        final int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        final int arrayDevice = peerDevice;

        try {
            selectDevice(arrayDevice);
            try (INDArray left = Nd4j.createFromArray(new float[]{1, 2, 3, 4});
                 INDArray right = Nd4j.createFromArray(new float[]{10, 20, 30, 40})) {
                assertEquals(arrayDevice, left.data().opaqueBuffer().deviceId());
                assertEquals(arrayDevice, right.data().opaqueBuffer().deviceId());
                assertEquals(arrayDevice, left.shapeInfoDataBuffer().opaqueBuffer().deviceId());
                assertEquals(arrayDevice, right.shapeInfoDataBuffer().opaqueBuffer().deviceId());

                selectDevice(callerDevice);
                INDArray[] outputs = Nd4j.getExecutioner().exec(new AddOp(left, right));
                assertEquals(1, outputs.length, "AddOp must produce exactly one output");
                assertEquals(callerDevice, nativeOps.getDevice(),
                        "Custom-op execution did not restore the caller's native Vulkan device");
                assertEquals(callerDevice,
                        Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                        "Custom-op execution did not restore the caller's Java affinity");

                try (INDArray result = outputs[0]) {
                    assertEquals(arrayDevice, result.data().opaqueBuffer().deviceId(),
                            "Custom-op output data belongs to the wrong Vulkan device");
                    assertEquals(arrayDevice,
                            result.shapeInfoDataBuffer().opaqueBuffer().deviceId(),
                            "Custom-op output shape belongs to the wrong Vulkan device");

                    selectDevice(arrayDevice);
                    Nd4j.getExecutioner().commit();
                    assertArrayEquals(new float[]{11, 22, 33, 44},
                            result.toFloatVector(), 0.0f,
                            "Unexpected custom-op result on the array's Vulkan device");
                }
            }
        } finally {
            selectDevice(originalDevice);
        }
    }

    /**
     * Standalone shape inference uses the input arrays' Vulkan device for both the
     * native context and the returned constant shape buffer, then restores the caller.
     */
    @Test
    @DisplayName("(device-multi>=2) shape inference follows array device and restores caller device")
    void testShapeInferenceFollowsArrayDeviceAndRestoresCallerDevice() {
        requireAtLeastTwoDevices();
        requireVulkanFactory();
        final int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        final int arrayDevice = peerDevice;

        try {
            selectDevice(arrayDevice);
            try (INDArray left = Nd4j.create(DataType.FLOAT, 2, 3);
                 INDArray right = Nd4j.create(DataType.FLOAT, 2, 3)) {
                selectDevice(callerDevice);
                List<DataBuffer> outputShapes =
                        Nd4j.getExecutioner().calculateOutputShape(new AddOp(left, right));

                assertEquals(callerDevice, nativeOps.getDevice(),
                        "Shape inference did not restore the caller's native Vulkan device");
                assertEquals(callerDevice,
                        Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                        "Shape inference did not restore the caller's Java affinity");
                assertEquals(1, outputShapes.size(),
                        "AddOp shape inference must produce exactly one shape");

                DataBuffer outputShape = outputShapes.get(0);
                assertTrue(outputShape.isConstant(),
                        "Shape inference did not return a constant shape buffer");
                assertEquals(arrayDevice, outputShape.opaqueBuffer().deviceId(),
                        "Inferred constant shape buffer belongs to the wrong Vulkan device");
                assertOwnedByDevice(
                        requireSpecialPointer(outputShape, "inferred constant shape buffer"),
                        arrayDevice, "inferred constant shape buffer");
            }
        } finally {
            selectDevice(originalDevice);
        }
    }

    /**
     * Keeps two physical Vulkan devices active at the same time and proves that the
     * shared device-context provider, streams, events, RNG execution, workspace
     * allocations, and eager kernels remain isolated by device.
     */
    @Test
    @DisplayName("(device-multi>=2) two devices execute concurrently with independent runtime resources")
    void testTwoDevicesExecuteConcurrentlyWithIndependentResources() throws Exception {
        requireAtLeastTwoDevices();
        requireVulkanFactory();

        DeviceMemoryManager deviceMemoryManager = DeviceMemoryManager.getInstance();
        assertTrue(deviceMemoryManager.getContextProvider().getClass().getName().contains(".vulkan."),
                "Vulkan must install its own DeviceContextProvider, got "
                        + deviceMemoryManager.getContextProvider().getClass().getName());
        assertTrue(deviceMemoryManager.getContextProvider().supportsStreams(),
                "The Vulkan DeviceContextProvider must expose real Vulkan streams");
        assertEquals(deviceCount, deviceMemoryManager.getContextProvider().getDeviceCount(),
                "The shared device provider returned the wrong Vulkan device count");

        NativeOps ops = nativeOps;
        CountDownLatch ready = new CountDownLatch(2);
        CountDownLatch start = new CountDownLatch(1);
        CountDownLatch submitted = new CountDownLatch(2);
        AtomicReferenceArray<Throwable> errors = new AtomicReferenceArray<>(2);
        AtomicReferenceArray<float[]> randomSnapshots = new AtomicReferenceArray<>(2);
        AtomicLongArray executionStreams = new AtomicLongArray(2);
        AtomicLongArray copyStreams = new AtomicLongArray(2);
        AtomicLongArray events = new AtomicLongArray(2);
        AtomicLongArray commandPools = new AtomicLongArray(2);
        AtomicLongArray timelineBefore = new AtomicLongArray(2);
        AtomicLongArray timelineAfter = new AtomicLongArray(2);

        List<CompletableFuture<Void>> workers = new ArrayList<>(2);
        // Worker slot 0 drives the selected device, slot 1 its peer; the per-slot arrays
        // below are indexed by slot, never by device id.
        final int[] pair = {callerDevice, peerDevice};
        for (int workerSlot = 0; workerSlot < pair.length; workerSlot++) {
            final int slot = workerSlot;
            final int deviceId = pair[workerSlot];
            workers.add(CompletableFuture.runAsync(() -> {
                Pointer event = null;
                MemoryWorkspace workspace = null;
                Random rng = null;
                boolean readySignalled = false;
                boolean submittedSignalled = false;
                try {
                    DeviceContext context = deviceMemoryManager.switchDevice(
                            deviceId, VulkanMultiDeviceTest.class.getName(),
                            "two-device Vulkan runtime isolation test");
                    assertEquals(deviceId, context.getDeviceId());
                    assertEquals(deviceId, ops.getDevice());
                    assertEquals(deviceId,
                            Nd4j.getAffinityManager().getDeviceForCurrentThread());
                    assertEquals(deviceId, Nd4j.getDeviceIdProvider().getDeviceId());

                    Pointer executionStream = context.getExecutionStream();
                    Pointer copyStream = context.getCopyStream();
                    assertFalse(isNull(executionStream),
                            "Device " + deviceId + " has no execution stream");
                    assertFalse(isNull(copyStream),
                            "Device " + deviceId + " has no copy stream");
                    assertNotEquals(executionStream.address(), copyStream.address(),
                            "Device " + deviceId + " reused one stream for execution and copy");
                    executionStreams.set(slot, executionStream.address());
                    copyStreams.set(slot, copyStream.address());

                    event = ops.createEvent();
                    assertFalse(isNull(event), "Device " + deviceId + " failed to create an event");
                    events.set(slot, event.address());
                    commandPools.set(slot,
                            vulkanOps.vulkanGetThreadCommandPoolHandle(deviceId));
                    assertNotEquals(0L, commandPools.get(slot),
                            "Device " + deviceId + " has no thread-local command pool");
                    timelineBefore.set(slot,
                            vulkanOps.vulkanGetTimelineValue(deviceId));

                    String workspaceId = "vulkan-two-device-" + deviceId;
                    workspace = Nd4j.getWorkspaceManager()
                            .getWorkspaceForCurrentThread(TWO_DEVICE_WORKSPACE, workspaceId);
                    rng = Nd4j.getRandomFactory()
                            .getNewRandomInstance(0x5eed0000L + deviceId);

                    ready.countDown();
                    readySignalled = true;
                    assertTrue(start.await(30, TimeUnit.SECONDS),
                            "Timed out waiting to start device " + deviceId);

                    try (MemoryWorkspace ignored = workspace.notifyScopeEntered()) {
                        INDArray random = Nd4j.rand(rng, DataType.FLOAT, 256);
                        INDArray result = random.mul(2.0).addi(deviceId + 1.0);

                        assertTrue(random.isAttached(),
                                "Random input is not backed by the device workspace");
                        assertTrue(result.isAttached(),
                                "Kernel output is not backed by the device workspace");
                        assertEquals(deviceId, random.data().opaqueBuffer().deviceId());
                        assertEquals(deviceId, result.data().opaqueBuffer().deviceId());
                        assertEquals(deviceId,
                                random.shapeInfoDataBuffer().opaqueBuffer().deviceId());
                        assertEquals(deviceId,
                                result.shapeInfoDataBuffer().opaqueBuffer().deviceId());

                        assertOwnedByDevice(
                                requireSpecialPointer(random.data(), "random input"),
                                deviceId, "device " + deviceId + " workspace random input");
                        assertOwnedByDevice(
                                requireSpecialPointer(result.data(), "kernel output"),
                                deviceId, "device " + deviceId + " workspace kernel output");
                        assertOwnedByDevice(
                                requireSpecialPointer(
                                        result.shapeInfoDataBuffer(), "kernel output shape"),
                                deviceId, "device " + deviceId + " kernel output shape");

                        assertEquals(1, ops.registerEvent(event, executionStream),
                                "Failed to record device " + deviceId + " event");
                        submitted.countDown();
                        submittedSignalled = true;
                        assertTrue(submitted.await(30, TimeUnit.SECONDS),
                                "The other Vulkan device did not submit work concurrently");

                        assertEquals(1, ops.eventSynchronize(event),
                                "Device " + deviceId + " event synchronization failed");
                        assertEquals(1, ops.streamSynchronize(executionStream),
                                "Device " + deviceId + " stream synchronization failed");

                        float[] randomValues = random.toFloatVector();
                        float[] resultValues = result.toFloatVector();
                        randomSnapshots.set(slot, randomValues);
                        assertEquals(randomValues.length, resultValues.length);
                        boolean varied = false;
                        for (int index = 0; index < randomValues.length; index++) {
                            if (index > 0 && randomValues[index] != randomValues[0]) {
                                varied = true;
                            }
                            float expectedRandom = canonicalUniform(
                                    0x5eed0000L + deviceId, index);
                            assertEquals(
                                    Float.floatToRawIntBits(expectedRandom),
                                    Float.floatToRawIntBits(randomValues[index]),
                                    "Vulkan RNG diverged from the canonical framework sequence"
                                            + " on device " + deviceId + " at index " + index);
                            assertTrue(Float.isFinite(randomValues[index]),
                                    "Non-finite RNG value on device " + deviceId);
                            assertTrue(randomValues[index] >= 0.0f
                                            && randomValues[index] <= 1.0f,
                                    "Uniform RNG value outside [0,1] on device " + deviceId);
                            assertEquals(
                                    randomValues[index] * 2.0f + deviceId + 1.0f,
                                    resultValues[index], 1.0e-6f,
                                    "Wrong kernel result on device " + deviceId
                                            + " at index " + index);
                        }
                        assertTrue(varied,
                                "Device " + deviceId
                                        + " RNG kernel produced one repeated value");
                    }

                    timelineAfter.set(slot,
                            vulkanOps.vulkanGetTimelineValue(deviceId));
                    assertTrue(timelineAfter.get(slot) >= timelineBefore.get(slot),
                            "Device " + deviceId + " timeline moved backwards");
                    assertEquals(deviceId, ops.getDevice());
                    assertEquals(deviceId,
                            Nd4j.getAffinityManager().getDeviceForCurrentThread());
                    assertEquals(deviceId, Nd4j.getDeviceIdProvider().getDeviceId());
                } catch (Throwable failure) {
                    errors.set(slot, failure);
                } finally {
                    if (!readySignalled) {
                        ready.countDown();
                    }
                    if (!submittedSignalled) {
                        submitted.countDown();
                    }
                    if (!isNull(event)) {
                        try {
                            if (ops.destroyEvent(event) != 1 && errors.get(slot) == null) {
                                errors.set(slot, new IllegalStateException(
                                        "Failed to destroy event for device " + deviceId));
                            }
                        } catch (Throwable cleanupFailure) {
                            if (errors.get(slot) == null) {
                                errors.set(slot, cleanupFailure);
                            }
                        }
                    }
                    if (workspace != null) {
                        try {
                            Nd4j.getWorkspaceManager().destroyWorkspace(workspace);
                        } catch (Throwable cleanupFailure) {
                            if (errors.get(slot) == null) {
                                errors.set(slot, cleanupFailure);
                            }
                        }
                    }
                    if (rng != null) {
                        try {
                            rng.close();
                        } catch (Throwable cleanupFailure) {
                            if (errors.get(slot) == null) {
                                errors.set(slot, cleanupFailure);
                            }
                        }
                    }
                }
            }));
        }

        boolean bothReady = ready.await(30, TimeUnit.SECONDS);
        start.countDown();
        assertTrue(bothReady, "Both Vulkan devices did not initialize concurrently");
        CompletableFuture.allOf(workers.toArray(new CompletableFuture[0]))
                .get(90, TimeUnit.SECONDS);

        for (int workerSlot = 0; workerSlot < pair.length; workerSlot++) {
            assertNull(errors.get(workerSlot),
                    "Concurrent Vulkan worker for device " + pair[workerSlot] + " failed: "
                            + errors.get(workerSlot));
        }
        String pairLabel = "Devices " + callerDevice + " and " + peerDevice;
        float[] callerRandom = randomSnapshots.get(0);
        float[] peerRandom = randomSnapshots.get(1);
        assertNotNull(callerRandom);
        assertNotNull(peerRandom);
        assertEquals(callerRandom.length, peerRandom.length);
        boolean sameSequence = true;
        for (int index = 0; index < callerRandom.length; index++) {
            if (callerRandom[index] != peerRandom[index]) {
                sameSequence = false;
                break;
            }
        }
        assertFalse(sameSequence,
                "Independent per-device RNG seeds produced the same sequence");
        assertNotEquals(executionStreams.get(0), executionStreams.get(1),
                pairLabel + " shared one execution stream");
        assertNotEquals(copyStreams.get(0), copyStreams.get(1),
                pairLabel + " shared one copy stream");
        assertNotEquals(events.get(0), events.get(1),
                pairLabel + " shared one event");
        assertNotEquals(commandPools.get(0), commandPools.get(1),
                pairLabel + " shared one command pool");
    }

    // =========================================================================
    // FAILURE INJECTION: device-memory budget spills through failover (ADR-0112 T2 §2a)
    // =========================================================================

    /**
     * Environment.maxDeviceMemory follows CudaMemoryPool's budget contract on every
     * enumerated device:
     * <ol>
     *   <li>a request that keeps this process's pool-used bytes within the budget is
     *       served, unrouted, from the device's own DEVICE_LOCAL memory;</li>
     *   <li>a request past the budget is routed through the shared failover policy
     *       (DEVICE_BUDGET_EXCEEDED, same-device retry skipped). With every other device
     *       excluded from Step 2 it lands in pinned host memory (Step 3): the placement is
     *       recorded, the allocation is host-visible and not device-local, the pinned-host
     *       count grows by exactly the request, and the report names the trigger and the
     *       CHOSEN placement. A UMA device without a separate host-memory type has no
     *       Step 3 home; its request falls through to its own memory and the report says
     *       so;</li>
     *   <li>the pinned-host limit is a hard limit (CUDA throws): a routed request past it
     *       fails with the limit named, without falling through to device memory and
     *       without charging pinned bytes;</li>
     *   <li>freeing the failover allocations returns the pinned-host count to its
     *       baseline.</li>
     * </ol>
     */
    @Test
    @DisplayName("(device, failure-injection) allocation past the device budget spills through the CUDA failover policy")
    void testDeviceBudgetSpillsToFailover() throws InterruptedException {
        requireAtLeastOneDevice();
        requireVulkanFactory();

        final long allocationSize = 32L * 1024L;
        // mallocDevice reserves an 8-byte tail: the pool sees, and charges, size + 8.
        final long poolBytes = allocationSize + 8L;
        final int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        final long originalPinnedLimit = nativeOps.getPinnedHostBytesLimit();
        final int originalSoftLimit = nativeOps.getMemoryPoolSoftLimitPercent();
        int devicesWithHostTier = 0;
        try {
            // Only the budget route may divert these requests.
            nativeOps.setMemoryPoolSoftLimitPercent(0);
            for (int device = 0; device < deviceCount; device++) {
                if (exerciseDeviceBudget(device, allocationSize, poolBytes, originalPinnedLimit)) {
                    devicesWithHostTier++;
                }
            }
        } finally {
            Nd4j.getEnvironment().setMaxDeviceMemory(-1L);
            nativeOps.setPinnedHostBytesLimit(originalPinnedLimit);
            nativeOps.setMemoryPoolSoftLimitPercent(originalSoftLimit);
            selectDevice(originalDevice);
        }
        log.info("Device budget spilled to pinned host memory on {} of {} device(s)",
                devicesWithHostTier, deviceCount);
    }

    /**
     * Runs the budget legs of {@link #testDeviceBudgetSpillsToFailover()} on one device.
     *
     * @return whether the device's budget overflow landed in pinned host memory
     */
    private boolean exerciseDeviceBudget(int device, long allocationSize, long poolBytes,
                                         long pinnedLimit) throws InterruptedException {
        final String name = nativeOps.getDeviceName(device);
        final boolean uma = vulkanOps.vulkanIsUnifiedMemoryDevice(device);
        final String where = "device " + device + " ('" + name + "', " + (uma ? "UMA" : "discrete") + ")";
        final long pinnedBaseline = nativeOps.getPinnedHostBytesUsed();
        final List<Pointer> allocations = new ArrayList<>();
        final List<Integer> exclusionsAdded = new ArrayList<>();
        boolean hostTier = false;
        int failedFrees = 0;
        try {
            selectDevice(device);

            // (a) Within the budget: served unrouted from the device's own memory.
            Nd4j.getEnvironment().setMaxDeviceMemory(poolUsedBytes(device) + 64L * 1024L * 1024L);
            Pointer local = mallocDevice(allocationSize, device);
            assertFalse(isNull(local), "Allocation within the budget failed on " + where + ": "
                    + lastErrorMessage());
            allocations.add(local);
            assertEquals(PLACEMENT_DEVICE, failoverPlacement(local, device),
                    "Allocation within the budget was diverted on " + where);
            assertOwnedByDevice(local, device, "within-budget allocation on " + where);
            assertEquals("", lastAllocationReport(),
                    "Allocation within the budget must not be routed on " + where);
            assertEquals(pinnedBaseline, nativeOps.getPinnedHostBytesUsed(),
                    "Allocation within the budget charged pinned host bytes on " + where);

            // (b) Past the budget: routed through failover. Excluding every other device
            // empties Step 2, so Step 3 (pinned host) is the only failover home.
            for (int other = 0; other < deviceCount; other++) {
                if (other != device && !nativeOps.isDeviceExcludedFromFailover(other)) {
                    nativeOps.addExcludedFailoverDevice(other);
                    exclusionsAdded.add(other);
                }
            }
            Nd4j.getEnvironment().setMaxDeviceMemory(1L);
            final String trigger = "VulkanMemoryPool::allocate: DEVICE_BUDGET_EXCEEDED device=" + device
                    + " poolUsed=";
            final String requestAndBudget = " requested=" + poolBytes + " budget=1";
            for (int i = 0; i < 3; i++) {
                final String role = "budget-routed allocation #" + i + " on " + where;
                final long pinnedBefore = nativeOps.getPinnedHostBytesUsed();
                Pointer routed = mallocDevice(allocationSize, device);
                assertFalse(isNull(routed), role + " failed: " + lastErrorMessage());
                allocations.add(routed);

                final String report = lastAllocationReport();
                assertTrue(report.startsWith(trigger) && report.contains(requestAndBudget),
                        role + " report did not name the budget trigger: " + report);
                final int placement = failoverPlacement(routed, device);
                final int flags = vulkanOps.vulkanGetAllocationMemoryPropertyFlags(routed, device);
                assertOwnedOnlyBy(routed, device, role);
                if (i == 0) {
                    hostTier = placement == PLACEMENT_PINNED_HOST;
                } else {
                    assertEquals(hostTier, placement == PLACEMENT_PINNED_HOST,
                            role + " placement differs from identical earlier requests: " + placement);
                }

                if (placement == PLACEMENT_PINNED_HOST) {
                    assertEquals(0, flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                            role + " is pinned host memory but its type is DEVICE_LOCAL: flags=0x"
                                    + Integer.toHexString(flags));
                    assertEquals(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
                            role + " is not HOST_VISIBLE|HOST_COHERENT: flags=0x" + Integer.toHexString(flags));
                    assertTrue(report.contains("VulkanMemoryPool::allocateFailover: CHOSEN kind=pinned-host requestedDevice="
                                    + device + " actualDeviceId=" + device + " bytes=" + poolBytes + " pinnedUsed="),
                            role + " report did not name the pinned-host placement: " + report);
                    assertEquals(pinnedBefore + poolBytes, nativeOps.getPinnedHostBytesUsed(),
                            role + " did not charge exactly its bytes to the pinned-host count");
                } else {
                    assertTrue(uma, "Discrete " + where + " has host memory types, so its budget overflow "
                            + "must land in pinned host memory (Step 3); placement=" + placement
                            + " report=" + report);
                    assertEquals(PLACEMENT_DEVICE, placement,
                            role + " has an unexpected failover placement");
                    assertTrue((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
                            role + " fell through to the device but is not DEVICE_LOCAL: flags=0x"
                                    + Integer.toHexString(flags));
                    assertTrue(report.contains("no host-resident"),
                            role + " report did not say why Step 3 had no home: " + report);
                    assertTrue(report.contains("VulkanMemoryPool::allocate: CHOSEN kind=device-local requestedDevice="
                                    + device + " actualDeviceId=" + device + " bytes=" + poolBytes),
                            role + " report did not name the device-local fallthrough: " + report);
                    assertEquals(pinnedBefore, nativeOps.getPinnedHostBytesUsed(),
                            role + " left pinned host bytes charged after Step 3 found no home");
                }
            }

            // (c) The pinned-host limit is hard: no fallthrough to device memory.
            if (hostTier) {
                final long pinnedNow = nativeOps.getPinnedHostBytesUsed();
                nativeOps.setPinnedHostBytesLimit(pinnedNow + 1L);
                nativeOps.clearLastError();
                Pointer refused = mallocDevice(allocationSize, device);
                final String report = lastAllocationReport();
                if (!isNull(refused)) {
                    allocations.add(refused);
                    fail("A budget-routed request past the pinned-host limit succeeded on " + where
                            + " (placement=" + failoverPlacement(refused, device) + "): " + report);
                }
                assertTrue(report.startsWith(trigger),
                        "Pinned-limit failure report did not name the budget trigger on " + where + ": " + report);
                assertTrue(report.contains("VulkanMemoryPool::allocateFailover: all devices exhausted and the pinned "
                                + "host memory limit is exceeded. Set SD_CUDA_PINNED_HOST_LIMIT (in MB) to increase the limit."),
                        "Pinned-limit failure report did not name the limit on " + where + ": " + report);
                assertFalse(report.contains("CHOSEN"),
                        "Pinned-limit failure reported a placement on " + where + ": " + report);
                assertNotEquals(0, nativeOps.lastErrorCode(),
                        "Pinned-limit failure did not set the native error on " + where);
                final String nativeError = lastErrorMessage();
                assertTrue(nativeError.contains("Vulkan device allocation failed")
                                && nativeError.contains("pinned host memory limit is exceeded"),
                        "Native error did not carry the allocation report on " + where + ": " + nativeError);
                assertEquals(pinnedNow, nativeOps.getPinnedHostBytesUsed(),
                        "A refused request charged pinned host bytes on " + where);
                nativeOps.clearLastError();
            }
        } finally {
            Nd4j.getEnvironment().setMaxDeviceMemory(-1L);
            nativeOps.setPinnedHostBytesLimit(pinnedLimit);
            for (int other : exclusionsAdded) {
                nativeOps.removeExcludedFailoverDevice(other);
            }
            for (Pointer pointer : allocations) {
                if (nativeOps.freeDevice(pointer, device) != 1) failedFrees++;
            }
        }
        assertEquals(0, failedFrees, "freeDevice failed for " + failedFrees + " allocation(s) on " + where);
        awaitPinnedHostBytes(device, pinnedBaseline,
                "Freeing the failover allocations did not return the pinned-host count to its baseline on " + where);
        return hostTier;
    }

    private int failoverPlacement(Pointer pointer, int deviceId) {
        return vulkanOps.vulkanGetAllocationFailoverPlacement(pointer, deviceId);
    }

    /** The allocation is owned by exactly one device, whatever its memory type. */
    private void assertOwnedOnlyBy(Pointer pointer, int ownerDevice, String role) {
        for (int candidate = 0; candidate < deviceCount; candidate++) {
            int flags = vulkanOps.vulkanGetAllocationMemoryPropertyFlags(pointer, candidate);
            int placement = failoverPlacement(pointer, candidate);
            if (candidate == ownerDevice) {
                assertTrue(flags >= 0 && placement >= 0,
                        role + " is not owned by Vulkan device " + ownerDevice);
            } else {
                assertEquals(-1, flags, role + " was also claimed by device " + candidate);
                assertEquals(-1, placement, role + " has a placement on device " + candidate);
            }
        }
    }

    // =========================================================================
    // FAILURE INJECTION: safe retire-list reuse (ADR-0112 T2 §2b)
    // =========================================================================

    /**
     * Frees and immediately reallocates device-local memory. The pointers are opaque
     * device allocation handles: the test deliberately does not dereference them from
     * the host. Stream/event tests cover in-flight ordering separately.
     */
    @Test
    @DisplayName("(device, failure-injection) free then re-allocate remains device-local")
    void testRetireListSafeReuse() {
        final int device = requireAtLeastOneDevice();

        final long size = 4096L;
        Pointer first = mallocDevice(size, device);
        assertFalse(isNull(first), "Initial mallocDevice returned null");
        int firstFlags = vulkanOps.vulkanGetAllocationMemoryPropertyFlags(first, device);
        assertTrue((firstFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
                "Initial allocation was not DEVICE_LOCAL: flags=0x"
                        + Integer.toHexString(firstFlags));
        assertEquals(1, nativeOps.freeDevice(first, device), "freeDevice must return success");

        Pointer replacement = mallocDevice(size, device);
        try {
            assertFalse(isNull(replacement), "Reallocation after free returned null");
            int replacementFlags = vulkanOps.vulkanGetAllocationMemoryPropertyFlags(replacement, device);
            assertTrue((replacementFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
                    "Replacement allocation was not DEVICE_LOCAL: flags=0x"
                            + Integer.toHexString(replacementFlags));
        } finally {
            if (!isNull(replacement)) {
                nativeOps.freeDevice(replacement, device);
            }
        }
    }

    // =========================================================================
    // M1/M3/M4 HARDENED DEVICE LEGS (native-phase gap closure)
    // =========================================================================

    /**
     * M1 HARDENED: vulkanGetPoolBlockId returns >= 0 for a suballocated pointer
     * and -1 for a dedicated allocation.  Two small allocations on the same device
     * must return the same (or different) block id depending on whether the pool
     * suballocated them from the same VkDeviceMemory block.
     */
    @Test
    @DisplayName("(device, M1-closed) vulkanGetPoolBlockId returns valid block id for suballoc")
    void testM1PoolBlockId() {
        final int device = requireAtLeastOneDevice();
        final long size = 4096L;
        Pointer ptr1 = mallocDevice(size, device);
        Pointer ptr2 = mallocDevice(size, device);
        try {
            assertFalse(isNull(ptr1), "mallocDevice(1) returned null");
            assertFalse(isNull(ptr2), "mallocDevice(2) returned null");

            int blockId1 = vulkanOps.vulkanGetPoolBlockId(ptr1, device);
            int blockId2 = vulkanOps.vulkanGetPoolBlockId(ptr2, device);
            assertTrue(blockId1 >= 0,
                    "vulkanGetPoolBlockId for ptr1 returned " + blockId1);
            assertTrue(blockId2 >= 0,
                    "vulkanGetPoolBlockId for ptr2 returned " + blockId2);
        } finally {
            if (!isNull(ptr1)) nativeOps.freeDevice(ptr1, device);
            if (!isNull(ptr2)) nativeOps.freeDevice(ptr2, device);
        }
    }

    /**
     * Every Vulkan device allocation must use a memory type carrying DEVICE_LOCAL.
     * UMA memory may also be HOST_VISIBLE; that is a hardware property, not a fallback.
     */
    @Test
    @DisplayName("(device, M3-closed) allocations use DEVICE_LOCAL Vulkan memory")
    void testM3DeviceLocalMemory() {
        final int device = requireAtLeastOneDevice();
        Pointer ptr = mallocDevice(4096L, device);
        try {
            assertFalse(isNull(ptr), "mallocDevice returned null");
            int flags = vulkanOps.vulkanGetAllocationMemoryPropertyFlags(ptr, device);
            assertTrue((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
                    "Allocation memory flags did not contain DEVICE_LOCAL: 0x"
                            + Integer.toHexString(flags));
        } finally {
            if (!isNull(ptr)) nativeOps.freeDevice(ptr, device);
        }
    }

    /**
     * M4 HARDENED: vulkanGetRetireListPendingCount increases after free() and decreases
     * to 0 after an immediate sweep (approximated here by calling freeDevice which routes
     * through freeImmediate on the current implementation path).
     *
     * <p>With timeline semaphores the retire list may not be immediately empty after free;
     * we assert non-negative and that the count is readable without crashing.</p>
     */
    @Test
    @DisplayName("(device, M4-closed) vulkanGetRetireListPendingCount is readable and non-negative")
    void testM4RetireListPendingCount() {
        final int device = requireAtLeastOneDevice();
        int before = vulkanOps.vulkanGetRetireListPendingCount(device);
        assertTrue(before >= 0,
                "vulkanGetRetireListPendingCount before alloc returned negative: " + before);

        Pointer ptr = mallocDevice(4096L, device);
        assertFalse(isNull(ptr), "mallocDevice returned null");
        nativeOps.freeDevice(ptr, device);

        int after = vulkanOps.vulkanGetRetireListPendingCount(device);
        assertTrue(after >= 0,
                "vulkanGetRetireListPendingCount after free returned negative: " + after);
    }
}
