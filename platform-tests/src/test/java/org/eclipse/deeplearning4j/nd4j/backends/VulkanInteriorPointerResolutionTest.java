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
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Exercises {@code VulkanMemoryPool::resolveRecord} end to end through the public Vulkan NativeOps surface.
 *
 * <p>Background: {@code VulkanMemoryPool} used to hand out a 1-byte opaque sentinel token per DEVICE_LOCAL
 * allocation, resolved only by exact pointer match. An "interior" pointer ({@code base + byteOffset}, the way a
 * real CUDA device address already works) could never be resolved. The pool now reserves a whole address range
 * per allocation (never committed, never dereferenced) and {@code resolveRecord(ptr, record, byteOffset)} maps
 * any pointer inside {@code [base, base + size)} back to its owning allocation plus the interior byte offset.
 * {@code VulkanExecutionStream::enqueueCopy()}/{@code enqueueFill()} fold that interior offset into the real
 * {@code VkBufferCopy}/{@code vkCmdFillBuffer} region.
 *
 * <p>These tests drive that new path purely through the public, JavaCPP-exposed Vulkan {@code NativeOps} entry
 * points {@code memcpySync}/{@code memsetSync}, called through the backend-neutral {@link NativeOps} interface
 * that {@code Nd4j.getNativeOps()} returns once the Vulkan backend is primary, with no reflection. The test
 * compiles against nd4j-api only, so platform-tests still builds for every other backend. A Java-constructed interior pointer is built exactly the way
 * {@code VulkanDataTransferManagerTest}'s {@code interior(...)} helper and {@code CudaAllocationReadinessTest}
 * already do it for other backends: {@code new BytePointer(base).position(byteOffset)}. JavaCPP folds the base
 * address and position into the single raw address handed across the JNI boundary, so the native call receives
 * {@code base + byteOffset} as its destination/source pointer with no separate offset parameter — the only way,
 * at the public API level, to target a sub-range of a Vulkan device allocation.
 *
 * <p>Each test allocates device buffers larger than the region under test, stamps the whole allocation (and, where
 * relevant, a second, independent allocation) with a known sentinel byte pattern, performs a transfer or fill
 * through an interior pointer targeting only a sub-range, and asserts both that the sub-range landed exactly and
 * that every byte outside it — including the entirety of the other allocation — is unchanged. That is the
 * regression this exercises: resolveRecord() must map the interior pointer to the correct allocation and the
 * correct byte offset within it, never drift into neighboring bytes, and never corrupt a different allocation.
 *
 * <p>Run with:
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan \
 *     -Dtest=VulkanInteriorPointerResolutionTest 2>&1 | tee /tmp/vulkan-interior-pointer-test.log
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan interior device-pointer resolution (resolveRecord)")
public class VulkanInteriorPointerResolutionTest {

    private static NativeOps nativeOps;
    private static VulkanTestDevices.Selection selection;

    @BeforeAll
    static void initNativeOps() {
        try {
            if (Nd4j.getExecutioner().type() != OpExecutioner.ExecutionerType.VULKAN) {
                log.warn("VulkanInteriorPointerResolutionTest: the primary backend is not Vulkan");
                return;
            }
            nativeOps = Nd4j.getNativeOps();
            log.info("Loaded Vulkan NativeOps: {}", nativeOps.getClass().getName());

            log.info("Vulkan getAvailableDevices() = {}", nativeOps.getAvailableDevices());
        } catch (Throwable e) {
            log.warn("VulkanInteriorPointerResolutionTest: Vulkan NativeOps unavailable: {} {}",
                    e.getClass().getSimpleName(), e.getMessage());
            nativeOps = null;
            return;
        }
        selection = VulkanTestDevices.select(nativeOps);
        log.info("VulkanInteriorPointerResolutionTest selected {}", selection);
    }

    // ── skip helpers ─────────────────────────────────────────────────────────

    /** Skips without a Vulkan device; otherwise makes the selected device current and returns its id. */
    private static int requireVulkanDevice() {
        assumeTrue(nativeOps != null, "Needs the Vulkan backend as the primary backend.");
        assumeTrue(selection != null,
                "getAvailableDevices() returned 0 — no Vulkan devices enumerated.");
        return selection.activate();
    }

    // ── thin direct wrappers over the public NativeOps methods (no reflection) ──────────

    /** Call mallocDevice(memorySize, deviceId, flags) → Pointer. */
    private Pointer mallocDevice(long memorySize, int deviceId) {
        return nativeOps.mallocDevice(memorySize, deviceId, 0);
    }

    /** Call freeDevice(pointer, deviceId) → int (1 = success). */
    private int freeDevice(Pointer pointer, int deviceId) {
        return nativeOps.freeDevice(pointer, deviceId);
    }

    /**
     * Call memcpySync(dst, src, size, flags, reserved) → int (1 = success). flags: 1 = host-to-device,
     * 2 = device-to-host, 3 = device-to-device — matching the {@code direction} NativeOps.cpp passes into
     * {@code enqueueCopy}. {@code dst}/{@code src} may be interior pointers: JavaCPP folds a Pointer's
     * {@code position()} into the raw address handed across JNI, so a pointer built with
     * {@code new BytePointer(base).position(offset)} arrives at the native side as {@code base + offset} with
     * no separate offset argument.
     */
    private int memcpySync(Pointer dst, Pointer src, long size, int flags) {
        return nativeOps.memcpySync(dst, src, size, flags, null);
    }

    /** Call memsetSync(dst, value, size, flags, reserved) → int (1 = success). Same interior-pointer handling. */
    private int memsetSync(Pointer dst, int value, long size) {
        return nativeOps.memsetSync(dst, value, size, 0, null);
    }

    /** A pointer {@code byteOffset} bytes into {@code base}'s allocation, built purely with JavaCPP arithmetic. */
    private static Pointer interior(Pointer base, long byteOffset) {
        return new BytePointer(base).position(byteOffset);
    }

    private void fillDevice(Pointer device, int pattern, long size) throws Exception {
        assertEquals(1, memsetSync(device, pattern, size), "sentinel memsetSync must succeed");
    }

    private byte[] readDeviceToHost(Pointer device, int size) throws Exception {
        try (BytePointer host = new BytePointer(size)) {
            assertEquals(1, memcpySync(host, device, size, 2), "device-to-host memcpySync must succeed");
            byte[] out = new byte[size];
            host.get(out);
            return out;
        }
    }

    // ── Test 1: interior host-to-device write ──────────────────────────────────

    @Test
    @DisplayName("Interior host-to-device write lands exactly on its sub-range and never touches another allocation")
    void testInteriorHostToDeviceWriteStaysWithinTargetRangeAndAllocation() throws Exception {
        final int deviceId = requireVulkanDevice();
        final int allocationSize = 64;
        final int patchOffset = 24;
        final int patchSize = 16;
        final int sentinelA = 0xCC;
        final int sentinelB = 0x33;

        Pointer bufferA = null;
        Pointer bufferB = null;
        try {
            bufferA = mallocDevice(allocationSize, deviceId);
            bufferB = mallocDevice(allocationSize, deviceId);
            assertTrue(bufferA != null && bufferA.address() != 0L, "bufferA mallocDevice returned null");
            assertTrue(bufferB != null && bufferB.address() != 0L, "bufferB mallocDevice returned null");

            // Stamp both allocations with distinct sentinel patterns before touching anything.
            fillDevice(bufferA, sentinelA, allocationSize);
            fillDevice(bufferB, sentinelB, allocationSize);

            // A Java-constructed interior pointer: bufferA's base address + patchOffset, built with no native
            // offset parameter at all — the native call only ever sees a single (possibly interior) address.
            Pointer interiorA = interior(bufferA, patchOffset);

            try (BytePointer patch = new BytePointer(patchSize)) {
                for (int i = 0; i < patchSize; i++) {
                    patch.put(i, (byte) (0x80 + i));
                }
                assertEquals(1, memcpySync(interiorA, patch, patchSize, 1),
                        "host-to-device memcpySync through an interior destination pointer must succeed");
            }

            byte[] resultA = readDeviceToHost(bufferA, allocationSize);
            for (int i = 0; i < allocationSize; i++) {
                int actual = resultA[i] & 0xFF;
                if (i < patchOffset || i >= patchOffset + patchSize) {
                    assertEquals(sentinelA, actual,
                            "byte " + i + " of bufferA is outside the targeted range and must stay the sentinel");
                } else {
                    int expected = 0x80 + (i - patchOffset);
                    assertEquals(expected, actual,
                            "byte " + i + " of bufferA is inside the targeted range and must be the patch value");
                }
            }

            byte[] resultB = readDeviceToHost(bufferB, allocationSize);
            for (int i = 0; i < allocationSize; i++) {
                assertEquals(sentinelB, resultB[i] & 0xFF,
                        "byte " + i + " of the UNRELATED bufferB must be untouched by a write into bufferA");
            }
        } finally {
            if (bufferB != null && bufferB.address() != 0L) {
                assertEquals(1, freeDevice(bufferB, deviceId), "bufferB freeDevice must succeed");
            }
            if (bufferA != null && bufferA.address() != 0L) {
                assertEquals(1, freeDevice(bufferA, deviceId), "bufferA freeDevice must succeed");
            }
        }
    }

    // ── Test 2: interior device-to-device copy, both sides interior, different allocations ────────────────────

    @Test
    @DisplayName("Interior device-to-device copy resolves both the source and destination interior offsets")
    void testInteriorDeviceToDeviceCopyFoldsBothOffsets() throws Exception {
        final int deviceId = requireVulkanDevice();
        final int allocationSize = 48;
        final int srcOffset = 10;
        final int dstOffset = 5;
        final int copyLength = 20;
        final int sentinelD = 0x22;

        Pointer bufferC = null;
        Pointer bufferD = null;
        try {
            bufferC = mallocDevice(allocationSize, deviceId);
            bufferD = mallocDevice(allocationSize, deviceId);
            assertTrue(bufferC != null && bufferC.address() != 0L, "bufferC mallocDevice returned null");
            assertTrue(bufferD != null && bufferD.address() != 0L, "bufferD mallocDevice returned null");

            byte[] sourcePattern = new byte[allocationSize];
            try (BytePointer host = new BytePointer(allocationSize)) {
                for (int i = 0; i < allocationSize; i++) {
                    sourcePattern[i] = (byte) i;
                    host.put(i, (byte) i);
                }
                assertEquals(1, memcpySync(bufferC, host, allocationSize, 1),
                        "seeding bufferC via host-to-device memcpySync must succeed");
            }
            fillDevice(bufferD, sentinelD, allocationSize);

            // Both sides are interior pointers into two DIFFERENT allocations — exercises resolveRecord() being
            // called on src and dst independently within VulkanExecutionStream::enqueueCopy's direction==3 branch.
            Pointer interiorSrc = interior(bufferC, srcOffset);
            Pointer interiorDst = interior(bufferD, dstOffset);
            assertEquals(1, memcpySync(interiorDst, interiorSrc, copyLength, 3),
                    "device-to-device memcpySync through interior source AND destination pointers must succeed");

            byte[] resultD = readDeviceToHost(bufferD, allocationSize);
            for (int i = 0; i < allocationSize; i++) {
                int actual = resultD[i] & 0xFF;
                if (i < dstOffset || i >= dstOffset + copyLength) {
                    assertEquals(sentinelD, actual,
                            "byte " + i + " of bufferD is outside the targeted range and must stay the sentinel");
                } else {
                    int expected = sourcePattern[srcOffset + (i - dstOffset)] & 0xFF;
                    assertEquals(expected, actual,
                            "byte " + i + " of bufferD must equal bufferC's byte at the resolved source offset");
                }
            }

            byte[] resultC = readDeviceToHost(bufferC, allocationSize);
            for (int i = 0; i < allocationSize; i++) {
                assertEquals(sourcePattern[i] & 0xFF, resultC[i] & 0xFF,
                        "byte " + i + " of the copy SOURCE bufferC must be unchanged by its own use as a source");
            }
        } finally {
            if (bufferD != null && bufferD.address() != 0L) {
                assertEquals(1, freeDevice(bufferD, deviceId), "bufferD freeDevice must succeed");
            }
            if (bufferC != null && bufferC.address() != 0L) {
                assertEquals(1, freeDevice(bufferC, deviceId), "bufferC freeDevice must succeed");
            }
        }
    }

    // ── Test 3: interior memset with a deliberately misaligned offset/length ──────────────────────────────────

    @Test
    @DisplayName("Interior memset folds its offset even when the sub-range is not 4-byte aligned")
    void testInteriorMemsetFoldsOffsetAcrossMisalignedBoundaries() throws Exception {
        final int deviceId = requireVulkanDevice();
        final int allocationSize = 40;
        // Deliberately not multiples of 4: forces enqueueFill's prefix/middle/suffix vkCmdFillBuffer-alignment
        // split to operate on top of a resolved interior offset, not just a resolved base pointer.
        final int fillOffset = 13;
        final int fillLength = 17;
        final int sentinel = 0x11;
        final int fillValue = 0x5A;

        Pointer bufferE = null;
        try {
            bufferE = mallocDevice(allocationSize, deviceId);
            assertTrue(bufferE != null && bufferE.address() != 0L, "bufferE mallocDevice returned null");

            fillDevice(bufferE, sentinel, allocationSize);

            Pointer interiorE = interior(bufferE, fillOffset);
            assertEquals(1, memsetSync(interiorE, fillValue, fillLength),
                    "memsetSync through a misaligned interior destination pointer must succeed");

            byte[] result = readDeviceToHost(bufferE, allocationSize);
            for (int i = 0; i < allocationSize; i++) {
                int actual = result[i] & 0xFF;
                if (i < fillOffset || i >= fillOffset + fillLength) {
                    assertEquals(sentinel, actual,
                            "byte " + i + " of bufferE is outside the targeted range and must stay the sentinel");
                } else {
                    assertEquals(fillValue, actual,
                            "byte " + i + " of bufferE is inside the targeted range and must be the fill value");
                }
            }
        } finally {
            if (bufferE != null && bufferE.address() != 0L) {
                assertEquals(1, freeDevice(bufferE, deviceId), "bufferE freeDevice must succeed");
            }
        }
    }
}
