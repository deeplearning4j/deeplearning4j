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
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * VulkanMemoryPool out-of-memory failover: CudaMemoryPool's allocateFailover contract
 * through the shared DeviceFailoverPolicy (ADR-0111).
 *
 * <p>Main-heap exhaustion is forced deterministically with the per-process device budget
 * (Environment.maxDeviceMemory = 1 byte routes every request through failover, exactly as
 * CudaMemoryPool's DEVICE_BUDGET_EXCEEDED route does) and the failover exclusion list
 * (which empties or narrows Step 2). Devices are picked from enumeration by their memory
 * model, never by index:</p>
 * <ul>
 *   <li>a discrete device's overflow lands in pinned host memory (Step 3): placement
 *       recorded, host-visible and not device-local, pinned bytes charged exactly and
 *       released on free, the report naming trigger and CHOSEN placement, and the buffer
 *       fully usable by transfers, fills and a real kernel;</li>
 *   <li>with another device that has room, the overflow becomes host-resident memory for
 *       the requesting device (Step 2's non-peer placement) without pinned charges;</li>
 *   <li>llvmpipe, a UMA device whose only memory type is device-local host memory, has no
 *       host tier: budget overflow falls through to its own memory and a request beyond
 *       its memory is a real out-of-memory error.</li>
 * </ul>
 * The soft-limit and exclusion knobs are also asserted against CudaMemoryPoolSoftLimitTest
 * and CudaFailoverDeviceExclusionTest.
 *
 * <p>Run with:
 * <pre>
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan \
 *     -Dtest=VulkanMemoryFailoverTest 2>&1 | tee /tmp/vulkan-memory-failover-test.log
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("VulkanMemoryPool out-of-memory failover (CUDA allocateFailover contract)")
public class VulkanMemoryFailoverTest {

    private static final int VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001;
    private static final int VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002;
    private static final int VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004;
    private static final int HOST_MEMORY_FLAGS =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    /** vulkanGetAllocationFailoverPlacement values (VulkanFailoverPlacement). */
    private static final int PLACEMENT_DEVICE = 0;
    private static final int PLACEMENT_HOST_RESIDENT = 1;
    private static final int PLACEMENT_PINNED_HOST = 2;
    /** sd::memory::MemoryType::HOST, the MemoryCounter group failover Step 3 is admitted against. */
    private static final int MEMORY_GROUP_HOST = 0;
    /** mallocDevice reserves an 8-byte tail: the pool sees, and charges, size + 8. */
    private static final long MALLOC_DEVICE_TAIL = 8L;
    /** DeviceFailoverTypes.h kFailoverFloorMinBytes. */
    private static final long FAILOVER_FLOOR_MIN_BYTES = 512L * 1024L * 1024L;

    private static NativeOps nativeOps;
    private static VulkanNativeOps vulkanOps;
    private static int deviceCount = 0;

    private boolean knobsCaptured = false;
    private int originalSoftLimit;
    private long originalPinnedLimit;
    private int originalDevice;
    private final List<Integer> exclusionsAdded = new ArrayList<>();

    @BeforeAll
    static void initNativeOps() {
        try {
            MultiBackendNativeOpsHolder holder = MultiBackendNativeOpsHolder.getInstance();
            if (holder.isBackendAvailable(DeviceType.VULKAN_GPU)) {
                nativeOps = holder.getOpsForDeviceType(DeviceType.VULKAN_GPU);
                vulkanOps = VulkanNativeOps.of(nativeOps);
                deviceCount = nativeOps.getAvailableDevices();
            }
            log.info("VulkanMemoryFailoverTest: deviceCount={}", deviceCount);
        } catch (RuntimeException e) {
            log.warn("VulkanMemoryFailoverTest: bindings unavailable: {} {}",
                    e.getClass().getSimpleName(), e.getMessage());
            nativeOps = null;
            vulkanOps = null;
            deviceCount = 0;
        }
    }

    @BeforeEach
    void captureKnobs() {
        if (nativeOps == null || deviceCount == 0) return;
        originalSoftLimit = nativeOps.getMemoryPoolSoftLimitPercent();
        originalPinnedLimit = nativeOps.getPinnedHostBytesLimit();
        originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        knobsCaptured = true;
    }

    @AfterEach
    void restoreKnobs() {
        if (!knobsCaptured) return;
        Nd4j.getEnvironment().setMaxDeviceMemory(-1L);
        restoreExclusions();
        nativeOps.setPinnedHostBytesLimit(originalPinnedLimit);
        nativeOps.setMemoryPoolSoftLimitPercent(originalSoftLimit);
        selectDevice(originalDevice);
        knobsCaptured = false;
    }

    // ── skip helpers ─────────────────────────────────────────────────────────

    private static void requireVulkanClass() {
        assumeTrue(nativeOps != null,
                "Vulkan NativeOps binding not available — run with -Ptest-vulkan.");
    }

    private static void requireDevices(int minimum) {
        requireVulkanClass();
        assumeTrue(deviceCount >= minimum, "Only " + deviceCount + " Vulkan device(s) enumerated; "
                + "this failover leg needs >= " + minimum + ".");
    }

    private static void requireVulkanFactory() {
        assertTrue(Nd4j.getNDArrayFactory().getClass().getName().contains(".vulkan."),
                "The test-vulkan profile must select the Vulkan NDArray factory, got "
                        + Nd4j.getNDArrayFactory().getClass().getName());
    }

    // ── binding helpers ───────────────────────────────────────────────────────

    private Pointer mallocDevice(long size, int deviceId) {
        return nativeOps.mallocDevice(size, deviceId, 0);
    }

    private int memcpySync(Pointer dst, Pointer src, long size, int flags) {
        return nativeOps.memcpySync(dst, src, size, flags, null);
    }

    private int memsetSync(Pointer dst, int value, long size) {
        return nativeOps.memsetSync(dst, value, size, 0, null);
    }

    private String lastAllocationReport() {
        String report = vulkanOps.vulkanGetLastAllocationError();
        return report == null ? "" : report;
    }

    private String lastErrorMessage() {
        String message = nativeOps.lastErrorMessage();
        return message == null ? "" : message;
    }

    private long pinnedUsed() {
        return nativeOps.getPinnedHostBytesUsed();
    }

    private int failoverPlacement(Pointer pointer, int deviceId) {
        return vulkanOps.vulkanGetAllocationFailoverPlacement(pointer, deviceId);
    }

    private int memoryFlags(Pointer pointer, int deviceId) {
        return vulkanOps.vulkanGetAllocationMemoryPropertyFlags(pointer, deviceId);
    }

    private static boolean isNull(Pointer pointer) {
        return pointer == null || pointer.isNull();
    }

    private void selectDevice(int deviceId) {
        assertEquals(1, nativeOps.setDevice(deviceId),
                "setDevice(" + deviceId + ") must succeed");
        Nd4j.getAffinityManager().setDeviceForCurrentThread(deviceId);
        assertEquals(deviceId, nativeOps.getDevice(),
                "Native Vulkan device selection did not persist");
        assertEquals(deviceId, Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                "ND4J affinity did not select Vulkan device " + deviceId);
    }

    private static Pointer requireSpecialPointer(DataBuffer buffer, String role) {
        assertNotNull(buffer, role + " buffer is null");
        assertNotNull(buffer.opaqueBuffer(), role + " has no OpaqueDataBuffer");
        Pointer pointer = buffer.opaqueBuffer().specialBuffer();
        assertFalse(isNull(pointer), role + " has no Vulkan special allocation");
        return pointer;
    }

    // ── device selection by memory model ──────────────────────────────────────

    private String describeDevice(int device) {
        return "device " + device + " ('" + nativeOps.getDeviceName(device) + "', "
                + (vulkanOps.vulkanIsUnifiedMemoryDevice(device) ? "UMA" : "discrete") + ")";
    }

    private String describeDevices() {
        List<String> descriptions = new ArrayList<>();
        for (int device = 0; device < deviceCount; device++) {
            descriptions.add(describeDevice(device));
        }
        return descriptions.toString();
    }

    /** Devices with their own memory separate from host memory: Step 3 has a host home. */
    private List<Integer> discreteDevices() {
        List<Integer> devices = new ArrayList<>();
        for (int device = 0; device < deviceCount; device++) {
            if (!vulkanOps.vulkanIsUnifiedMemoryDevice(device)) devices.add(device);
        }
        return devices;
    }

    /**
     * UMA devices with no host-memory type separate from their device-local memory.
     * llvmpipe (lavapipe) exposes a single DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT type,
     * so failover has no host tier on it. Other UMA devices (AMD APUs) expose a separate
     * GTT host type and legitimately fail over into it, so they are not selected here.
     */
    private List<Integer> umaDevicesWithoutHostTier() {
        List<Integer> devices = new ArrayList<>();
        for (int device = 0; device < deviceCount; device++) {
            String name = nativeOps.getDeviceName(device);
            if (vulkanOps.vulkanIsUnifiedMemoryDevice(device) && name != null
                    && name.toLowerCase(Locale.ROOT).contains("llvmpipe")) {
                devices.add(device);
            }
        }
        return devices;
    }

    /**
     * Whether failover Step 2 will admit a device as a candidate for the request
     * (admitFailoverCandidate: request + 10% free and the failover floor kept), with
     * 1 GiB of slack for the difference between this query and the pool's post-trim
     * heap probe.
     */
    private boolean predictedFailoverCandidate(int device, long bytes) {
        long free = nativeOps.getDeviceFreeMemory(device);
        long total = nativeOps.getDeviceTotalMemory(device);
        long floor = Math.max(total / 20, FAILOVER_FLOOR_MIN_BYTES);
        return free > 0 && free - bytes >= floor + (1L << 30);
    }

    /** Excludes every enumerated device except the kept ones from failover Step 2. */
    private void excludeAllBut(int... keep) {
        for (int device = 0; device < deviceCount; device++) {
            boolean kept = false;
            for (int k : keep) kept |= (k == device);
            if (!kept && !nativeOps.isDeviceExcludedFromFailover(device)) {
                nativeOps.addExcludedFailoverDevice(device);
                exclusionsAdded.add(device);
            }
        }
    }

    private void restoreExclusions() {
        for (int device : exclusionsAdded) {
            nativeOps.removeExcludedFailoverDevice(device);
        }
        exclusionsAdded.clear();
    }

    /**
     * Drains the device's default execution stream (where frees retire) and waits for the
     * pinned-host count to satisfy the bound; a retired failover allocation releases its
     * pinned bytes when its reclaim runs.
     */
    private long awaitPinnedHostBytes(int device, long bound, boolean exact, String context)
            throws InterruptedException {
        selectDevice(device);
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
        long observed;
        do {
            assertEquals(1, nativeOps.streamSynchronize(null),
                    "streamSynchronize on device " + device + " failed: " + lastErrorMessage());
            observed = pinnedUsed();
            if (exact ? observed == bound : observed <= bound) return observed;
            Thread.sleep(5);
        } while (System.nanoTime() < deadline);
        if (exact) {
            assertEquals(bound, observed, context);
        } else {
            assertTrue(observed <= bound, context + ": pinned=" + observed + " bound=" + bound);
        }
        return observed;
    }

    // ── shared assertions ─────────────────────────────────────────────────────

    private static String budgetTrigger(int device) {
        return "VulkanMemoryPool::allocate: DEVICE_BUDGET_EXCEEDED device=" + device + " poolUsed=";
    }

    private void assertBudgetTrigger(String report, int device, long poolBytes, String role) {
        assertTrue(report.startsWith(budgetTrigger(device))
                        && report.contains(" requested=" + poolBytes + " budget=1"),
                role + " report did not name the budget trigger: " + report);
    }

    /** The allocation is owned by exactly one device, whatever its memory type. */
    private void assertOwnedOnlyBy(Pointer pointer, int owner, String role) {
        for (int candidate = 0; candidate < deviceCount; candidate++) {
            int flags = memoryFlags(pointer, candidate);
            int placement = failoverPlacement(pointer, candidate);
            if (candidate == owner) {
                assertTrue(flags >= 0 && placement >= 0,
                        role + " is not owned by Vulkan device " + owner);
            } else {
                assertEquals(-1, flags, role + " was also claimed by device " + candidate);
                assertEquals(-1, placement, role + " has a placement on device " + candidate);
            }
        }
    }

    /** Host memory mapped for the requesting device: host-visible, coherent, never device-local. */
    private void assertHostMemoryPlacement(Pointer pointer, int device, int expectedPlacement,
                                           String role) {
        assertEquals(expectedPlacement, failoverPlacement(pointer, device),
                role + " has the wrong failover placement");
        assertOwnedOnlyBy(pointer, device, role);
        int flags = memoryFlags(pointer, device);
        assertEquals(0, flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                role + " is host memory but its type is DEVICE_LOCAL: flags=0x" + Integer.toHexString(flags));
        assertEquals(HOST_MEMORY_FLAGS, flags & HOST_MEMORY_FLAGS,
                role + " is not HOST_VISIBLE|HOST_COHERENT: flags=0x" + Integer.toHexString(flags));
    }

    /** H2D and D2H byte round trip plus a device fill read back through D2H. */
    private void assertRoundTrip(Pointer pointer, int size, String role) {
        try (BytePointer source = new BytePointer(size);
             BytePointer target = new BytePointer(size)) {
            for (int i = 0; i < size; i++) {
                source.put(i, (byte) (i * 31 + 7));
            }
            assertEquals(1, memcpySync(pointer, source, size, 1),
                    role + ": host-to-device memcpySync failed: " + lastErrorMessage());
            assertEquals(1, memcpySync(target, pointer, size, 2),
                    role + ": device-to-host memcpySync failed: " + lastErrorMessage());
            for (int i = 0; i < size; i++) {
                assertEquals((byte) (i * 31 + 7) & 0xFF, target.get(i) & 0xFF,
                        role + ": round-trip mismatch at offset " + i);
            }

            final int pattern = 0xA5;
            assertEquals(1, memsetSync(pointer, pattern, size),
                    role + ": memsetSync failed: " + lastErrorMessage());
            assertEquals(1, memcpySync(target, pointer, size, 2),
                    role + ": device-to-host memcpySync after fill failed: " + lastErrorMessage());
            for (int i = 0; i < size; i++) {
                assertEquals(pattern, target.get(i) & 0xFF, role + ": fill mismatch at offset " + i);
            }
        }
    }

    // =========================================================================
    // CONTRACT: failover knobs behave as CudaMemoryPool's
    // =========================================================================

    /** Mirrors CudaMemoryPoolSoftLimitTest's set/get and clamping assertions. */
    @Test
    @DisplayName("(contract) soft-limit percent sets, clamps to 0-100 and toggles like CUDA")
    void testSoftLimitKnobMatchesCuda() {
        requireDevices(1);

        nativeOps.setMemoryPoolSoftLimitPercent(70);
        assertEquals(70, nativeOps.getMemoryPoolSoftLimitPercent(), "Soft limit should be 70 after setting");
        nativeOps.setMemoryPoolSoftLimitPercent(0);
        assertEquals(0, nativeOps.getMemoryPoolSoftLimitPercent(), "Soft limit should be 0 after disabling");

        nativeOps.setMemoryPoolSoftLimitPercent(-10);
        assertEquals(0, nativeOps.getMemoryPoolSoftLimitPercent(), "Negative values should clamp to 0");
        nativeOps.setMemoryPoolSoftLimitPercent(150);
        assertEquals(100, nativeOps.getMemoryPoolSoftLimitPercent(), "Values over 100 should clamp to 100");
        nativeOps.setMemoryPoolSoftLimitPercent(50);
        assertEquals(50, nativeOps.getMemoryPoolSoftLimitPercent(), "Valid values should be stored exactly");

        for (int cycle = 0; cycle < 10; cycle++) {
            nativeOps.setMemoryPoolSoftLimitPercent(95);
            assertEquals(95, nativeOps.getMemoryPoolSoftLimitPercent());
            nativeOps.setMemoryPoolSoftLimitPercent(0);
            assertEquals(0, nativeOps.getMemoryPoolSoftLimitPercent());
        }
    }

    /** Mirrors CudaFailoverDeviceExclusionTest over every enumerated device. */
    @Test
    @DisplayName("(contract) failover exclusion list is idempotent, independent and clearable like CUDA")
    void testFailoverExclusionListMatchesCuda() {
        requireDevices(1);
        boolean[] excludedBefore = new boolean[deviceCount];
        for (int device = 0; device < deviceCount; device++) {
            excludedBefore[device] = nativeOps.isDeviceExcludedFromFailover(device);
        }
        try {
            nativeOps.clearExcludedFailoverDevices();
            for (int device = 0; device < deviceCount; device++) {
                assertFalse(nativeOps.isDeviceExcludedFromFailover(device),
                        "clearExcludedFailoverDevices left device " + device + " excluded");
            }

            for (int device = 0; device < deviceCount; device++) {
                nativeOps.addExcludedFailoverDevice(device);
                nativeOps.addExcludedFailoverDevice(device);
                for (int other = 0; other < deviceCount; other++) {
                    assertEquals(other == device, nativeOps.isDeviceExcludedFromFailover(other),
                            "Excluding device " + device + " changed device " + other);
                }
                nativeOps.removeExcludedFailoverDevice(device);
                assertFalse(nativeOps.isDeviceExcludedFromFailover(device),
                        "A single remove must undo a double add on device " + device);
            }

            for (int device = 0; device < deviceCount; device++) {
                nativeOps.addExcludedFailoverDevice(device);
            }
            for (int device = 0; device < deviceCount; device++) {
                nativeOps.removeExcludedFailoverDevice(device);
                for (int other = 0; other < deviceCount; other++) {
                    assertEquals(other > device, nativeOps.isDeviceExcludedFromFailover(other),
                            "Removing device " + device + " changed device " + other);
                }
            }
            nativeOps.clearExcludedFailoverDevices();
        } finally {
            nativeOps.clearExcludedFailoverDevices();
            for (int device = 0; device < deviceCount; device++) {
                if (excludedBefore[device]) nativeOps.addExcludedFailoverDevice(device);
            }
        }
    }

    // =========================================================================
    // DISCRETE: Step 3 pinned host
    // =========================================================================

    /**
     * Every discrete device, with every other device excluded and a 1-byte budget: the
     * overflow lands in pinned host memory, is accounted exactly, is fully usable by raw
     * transfers, fills and a real pairwise kernel, and is released on free.
     */
    @Test
    @DisplayName("(device-discrete) main-heap exhaustion fails over to pinned host memory")
    void testDiscreteDeviceFailsOverToPinnedHost() throws InterruptedException {
        requireDevices(1);
        requireVulkanFactory();
        List<Integer> discrete = discreteDevices();
        assumeTrue(!discrete.isEmpty(), "No discrete Vulkan device enumerated " + describeDevices()
                + "; pinned-host failover needs memory separate from host memory.");
        // Only the budget route may divert these requests.
        nativeOps.setMemoryPoolSoftLimitPercent(0);

        for (int device : discrete) {
            excludeAllBut(device);
            try {
                rawPinnedHostLeg(device);
                kernelPinnedHostLeg(device);
            } finally {
                Nd4j.getEnvironment().setMaxDeviceMemory(-1L);
                restoreExclusions();
            }
        }
    }

    private void rawPinnedHostLeg(int device) throws InterruptedException {
        final String where = describeDevice(device);
        final int size = 64 * 1024;
        final long poolBytes = size + MALLOC_DEVICE_TAIL;
        selectDevice(device);
        final long pinnedBaseline = pinnedUsed();

        Pointer routed;
        String report;
        Nd4j.getEnvironment().setMaxDeviceMemory(1L);
        try {
            routed = mallocDevice(size, device);
            report = lastAllocationReport();
        } finally {
            Nd4j.getEnvironment().setMaxDeviceMemory(-1L);
        }
        assertFalse(isNull(routed), "Budget-routed allocation failed on " + where + ": " + lastErrorMessage());

        boolean freed = false;
        try {
            final String role = "pinned-host failover allocation on " + where;
            assertHostMemoryPlacement(routed, device, PLACEMENT_PINNED_HOST, role);
            assertBudgetTrigger(report, device, poolBytes, role);
            assertTrue(report.contains("VulkanMemoryPool::allocateFailover: CHOSEN kind=pinned-host requestedDevice="
                            + device + " actualDeviceId=" + device + " bytes=" + poolBytes + " pinnedUsed="),
                    role + " report did not name the pinned-host placement: " + report);
            assertEquals(pinnedBaseline + poolBytes, pinnedUsed(),
                    role + " did not charge exactly its bytes to the pinned-host count");

            assertRoundTrip(routed, size, role);

            assertEquals(1, nativeOps.freeDevice(routed, device), role + ": freeDevice failed: " + lastErrorMessage());
            freed = true;
        } finally {
            if (!freed) nativeOps.freeDevice(routed, device);
        }
        awaitPinnedHostBytes(device, pinnedBaseline, true,
                "Freeing the pinned-host failover allocation on " + where
                        + " did not return the pinned-host count to its baseline");
    }

    private void kernelPinnedHostLeg(int device) throws InterruptedException {
        final String where = describeDevice(device);
        final int n = 1024;
        final long dataBytes = (long) n * Float.BYTES;
        float[] lhs = new float[n];
        float[] rhs = new float[n];
        float[] expected = new float[n];
        for (int i = 0; i < n; i++) {
            lhs[i] = i * 0.5f;
            rhs[i] = 1000.0f - i;
            expected[i] = lhs[i] + rhs[i];
        }
        selectDevice(device);

        // Warm this device's shape caches in its own memory so the routed run below
        // allocates only its data buffers through failover.
        try (INDArray left = Nd4j.createFromArray(lhs);
             INDArray right = Nd4j.createFromArray(rhs);
             INDArray sum = left.add(right)) {
            Nd4j.getExecutioner().commit();
            assertArrayEquals(expected, sum.toFloatVector(), 0.0f, "Warm-up pairwise result on " + where);
        }

        final long pinnedBefore = pinnedUsed();
        long pinnedPeak = 0L;
        Nd4j.getEnvironment().setMaxDeviceMemory(1L);
        try (INDArray left = Nd4j.createFromArray(lhs);
             INDArray right = Nd4j.createFromArray(rhs)) {
            try (INDArray sum = left.add(right)) {
                Nd4j.getExecutioner().commit();
                assertArrayEquals(expected, sum.toFloatVector(), 0.0f,
                        "Pairwise kernel over pinned-host failover buffers produced a wrong result on " + where);
                INDArray[] arrays = {left, right, sum};
                String[] roles = {"left input", "right input", "kernel output"};
                for (int i = 0; i < arrays.length; i++) {
                    String role = roles[i] + " on " + where;
                    Pointer special = requireSpecialPointer(arrays[i].data(), role);
                    assertHostMemoryPlacement(special, device, PLACEMENT_PINNED_HOST, role);
                }
                pinnedPeak = pinnedUsed();
                assertTrue(pinnedPeak - pinnedBefore >= 3 * dataBytes,
                        "Three " + dataBytes + "-byte pinned-host data buffers were not charged on " + where
                                + ": before=" + pinnedBefore + " peak=" + pinnedPeak);
            }
        } finally {
            Nd4j.getEnvironment().setMaxDeviceMemory(-1L);
        }
        awaitPinnedHostBytes(device, pinnedPeak - 3 * dataBytes, false,
                "Closing the kernel's pinned-host data buffers on " + where + " did not release their pinned bytes");
    }

    // =========================================================================
    // STEP 2: host-resident placement when another device has room
    // =========================================================================

    /**
     * A discrete requester and one other device with failover headroom, every other device
     * excluded: the overflow becomes host-resident memory for the requester (Step 2's
     * non-peer placement), names the candidate device, and charges no pinned bytes.
     */
    @Test
    @DisplayName("(device-multi>=2) failover Step 2 places host-resident memory when another device has room")
    void testHostResidentPlacementWhenAnotherDeviceHasRoom() throws InterruptedException {
        requireDevices(2);
        requireVulkanFactory();
        final int size = 64 * 1024;
        final long poolBytes = size + MALLOC_DEVICE_TAIL;

        int requester = -1;
        int candidate = -1;
        search:
        for (int device : discreteDevices()) {
            for (int other = 0; other < deviceCount; other++) {
                if (other != device && predictedFailoverCandidate(other, poolBytes)) {
                    requester = device;
                    candidate = other;
                    break search;
                }
            }
        }
        assumeTrue(requester >= 0, "No discrete requester with another device holding failover headroom "
                + "(request + max(5% of the device, 512 MiB) + 1 GiB free) among " + describeDevices());
        final String where = describeDevice(requester) + " with candidate " + describeDevice(candidate);
        nativeOps.setMemoryPoolSoftLimitPercent(0);

        selectDevice(requester);
        final long pinnedBaseline = pinnedUsed();
        Pointer routed;
        String report;
        excludeAllBut(requester, candidate);
        Nd4j.getEnvironment().setMaxDeviceMemory(1L);
        try {
            routed = mallocDevice(size, requester);
            report = lastAllocationReport();
        } finally {
            Nd4j.getEnvironment().setMaxDeviceMemory(-1L);
            restoreExclusions();
        }
        assertFalse(isNull(routed), "Budget-routed allocation failed on " + where + ": " + lastErrorMessage());

        boolean freed = false;
        try {
            final String role = "host-resident failover allocation on " + where;
            assertHostMemoryPlacement(routed, requester, PLACEMENT_HOST_RESIDENT, role);
            assertBudgetTrigger(report, requester, poolBytes, role);
            assertTrue(report.contains("VulkanMemoryPool::allocateFailover: CHOSEN kind=host-resident requestedDevice="
                            + requester + " candidateDevice=" + candidate + " actualDeviceId=" + requester
                            + " bytes=" + poolBytes),
                    role + " report did not name the host-resident placement and its candidate: " + report);
            assertFalse(report.contains("kind=pinned-host"), role + " also reported a pinned-host placement: " + report);
            assertEquals(pinnedBaseline, pinnedUsed(), role + " charged pinned-host bytes");

            assertRoundTrip(routed, size, role);

            assertEquals(1, nativeOps.freeDevice(routed, requester), role + ": freeDevice failed: " + lastErrorMessage());
            freed = true;
        } finally {
            if (!freed) nativeOps.freeDevice(routed, requester);
        }
        awaitPinnedHostBytes(requester, pinnedBaseline, true,
                "Freeing the host-resident allocation on " + where + " changed the pinned-host count");
    }

    // =========================================================================
    // UMA: no host tier
    // =========================================================================

    /**
     * llvmpipe has no host-memory type separate from its own memory. Budget overflow finds
     * no failover home and falls through to the device's own memory, reported as such; a
     * request beyond the device's memory is a real out-of-memory error with no host
     * fallback and no pinned charge.
     */
    @Test
    @DisplayName("(device-uma) llvmpipe has no host fallback: budget overflow stays local, real OOM fails")
    void testUmaDeviceHasNoHostFallback() throws InterruptedException {
        requireDevices(1);
        requireVulkanFactory();
        List<Integer> umaDevices = umaDevicesWithoutHostTier();
        assumeTrue(!umaDevices.isEmpty(), "No llvmpipe Vulkan device enumerated " + describeDevices()
                + "; the no-host-tier UMA leg needs a UMA device whose only memory is device-local.");
        nativeOps.setMemoryPoolSoftLimitPercent(0);

        for (int device : umaDevices) {
            excludeAllBut(device);
            try {
                umaBudgetLeg(device);
                umaOutOfMemoryLeg(device);
            } finally {
                Nd4j.getEnvironment().setMaxDeviceMemory(-1L);
                restoreExclusions();
            }
        }
    }

    private void umaBudgetLeg(int device) throws InterruptedException {
        final String where = describeDevice(device);
        final int size = 64 * 1024;
        final long poolBytes = size + MALLOC_DEVICE_TAIL;
        selectDevice(device);
        final long pinnedBaseline = pinnedUsed();

        Pointer routed;
        String report;
        Nd4j.getEnvironment().setMaxDeviceMemory(1L);
        try {
            routed = mallocDevice(size, device);
            report = lastAllocationReport();
        } finally {
            Nd4j.getEnvironment().setMaxDeviceMemory(-1L);
        }
        assertFalse(isNull(routed), "Budget overflow must fall through to " + where
                + "'s own memory when failover has no home: " + lastErrorMessage());

        boolean freed = false;
        try {
            final String role = "budget-overflow allocation on " + where;
            assertEquals(PLACEMENT_DEVICE, failoverPlacement(routed, device), role + " has a failover placement");
            assertOwnedOnlyBy(routed, device, role);
            int flags = memoryFlags(routed, device);
            assertTrue((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
                    role + " is not DEVICE_LOCAL: flags=0x" + Integer.toHexString(flags));
            assertBudgetTrigger(report, device, poolBytes, role);
            assertTrue(report.contains("VulkanMemoryPool::allocateHostResident: no host-resident"),
                    role + " report did not say Step 3 has no host memory type: " + report);
            assertTrue(report.contains("VulkanMemoryPool::allocateFailover: all allocation attempts failed for "
                            + poolBytes + " bytes on device " + device),
                    role + " report did not record the failed failover: " + report);
            assertTrue(report.contains("VulkanMemoryPool::allocate: CHOSEN kind=device-local requestedDevice="
                            + device + " actualDeviceId=" + device + " bytes=" + poolBytes),
                    role + " report did not name the device-local fallthrough: " + report);
            assertFalse(report.contains("kind=pinned-host") || report.contains("kind=host-resident"),
                    role + " reported a host placement: " + report);
            assertEquals(pinnedBaseline, pinnedUsed(), role + " left pinned-host bytes charged");

            assertRoundTrip(routed, size, role);

            assertEquals(1, nativeOps.freeDevice(routed, device), role + ": freeDevice failed: " + lastErrorMessage());
            freed = true;
        } finally {
            if (!freed) nativeOps.freeDevice(routed, device);
        }
        awaitPinnedHostBytes(device, pinnedBaseline, true,
                "Freeing the UMA allocation on " + where + " changed the pinned-host count");
    }

    private void umaOutOfMemoryLeg(int device) {
        final String where = describeDevice(device);
        final long total = nativeOps.getDeviceTotalMemory(device);
        assertTrue(total > 0, "getDeviceTotalMemory returned " + total + " for " + where);
        final long request = total + (1L << 30);
        final long poolBytes = request + MALLOC_DEVICE_TAIL;
        selectDevice(device);
        final long pinnedBefore = pinnedUsed();

        // Step 3 admits the request against MemoryCounter's HOST group first; when that
        // limit binds, CUDA's host-limit hard stop is the expected outcome.
        final long hostLimit = Nd4j.getEnvironment().getGroupLimit(MEMORY_GROUP_HOST);
        final long hostUsed = Nd4j.getEnvironment().getGroupCounter(MEMORY_GROUP_HOST);
        final boolean hostLimitBinds = hostLimit > 0 && hostUsed + pinnedBefore + poolBytes > hostLimit;

        nativeOps.clearLastError();
        Pointer oversized = mallocDevice(request, device);
        final String report = lastAllocationReport();
        if (!isNull(oversized)) {
            int placement = failoverPlacement(oversized, device);
            nativeOps.freeDevice(oversized, device);
            fail("A " + request + "-byte request beyond " + where + "'s " + total
                    + " bytes succeeded (placement=" + placement + "): " + report);
        }
        assertTrue(report.contains("out of memory"),
                "The oversized request on " + where + " was not reported as out of memory: " + report);
        assertTrue(report.contains("VulkanMemoryPool::allocateFailover: "),
                "The oversized request on " + where + " did not run the failover policy: " + report);
        assertFalse(report.contains("CHOSEN"),
                "The failed oversized request on " + where + " reported a placement: " + report);
        if (hostLimitBinds) {
            assertTrue(report.contains("would exceed the host memory limit. Set SD_MAX_PRIMARY_BYTES"),
                    "Step 3 did not stop at the host memory limit on " + where + " (limit=" + hostLimit
                            + " used=" + hostUsed + "): " + report);
        } else {
            // The host-memory attempt fails (no host-resident type, or the oversized buffer
            // itself is refused) and is recorded before the policy gives up.
            assertTrue(report.contains("pinned-host failed: VulkanMemoryPool::allocateHostResident: "),
                    "Step 3's failed host-memory attempt was not recorded on " + where + ": " + report);
            assertTrue(report.contains("VulkanMemoryPool::allocateFailover: all allocation attempts failed for "
                            + poolBytes + " bytes on device " + device),
                    "The oversized request on " + where + " did not end the failover policy: " + report);
        }
        assertNotEquals(0, nativeOps.lastErrorCode(), "The oversized request on " + where + " set no native error");
        final String nativeError = lastErrorMessage();
        assertTrue(nativeError.contains("Vulkan device allocation failed") && nativeError.contains("out of memory"),
                "The native error on " + where + " did not carry the out-of-memory report: " + nativeError);
        assertEquals(pinnedBefore, pinnedUsed(),
                "The failed oversized request on " + where + " charged pinned-host bytes");
        nativeOps.clearLastError();
    }
}
