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

package org.eclipse.deeplearning4j.nd4j.linalg.workspace;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.memory.abstracts.NativeMultiBackendWorkspace;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.NativeOps;

import java.time.Duration;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

@Tag(TagNames.WORKSPACES)
@NativeTag
@Isolated("Switches the native thread's CUDA device and clears native error state")
public class NativeMultiBackendWorkspaceTest extends BaseNd4jTestWithBackends {

    private static final int CPU = NativeMultiBackendWorkspace.DEVICE_TYPE_CPU;
    private static final int CUDA = NativeMultiBackendWorkspace.DEVICE_TYPE_CUDA;
    private static final int VULKAN = NativeMultiBackendWorkspace.DEVICE_TYPE_VULKAN;
    private static final int INVALID = NativeMultiBackendWorkspace.COHERENCE_INVALID;
    private static final int SHARED = NativeMultiBackendWorkspace.COHERENCE_SHARED;
    private static final int EXCLUSIVE = NativeMultiBackendWorkspace.COHERENCE_EXCLUSIVE;
    private static final int MODIFIED = NativeMultiBackendWorkspace.COHERENCE_MODIFIED;
    // memcpySync flags of a host-to-device and a device-to-host copy.
    private static final int HOST_TO_DEVICE = 1;
    private static final int DEVICE_TO_HOST = 2;
    private static final long MIB = 1024 * 1024;
    private static final int BLOCK = 4096;
    // A lock-order regression deadlocks inside native code. Bodies that restore a copy run on a
    // timeout thread, close included, so such a regression fails the test instead of hanging the fork.
    private static final Duration NATIVE_CALL_TIMEOUT = Duration.ofSeconds(60);
    // Memsets that keep a launch stream busy for tens of milliseconds (about 17 ms on an RTX 4090),
    // so work a workspace queues behind them is still pending when the test's next copy runs.
    private static final long HOLD_BACK_BYTES = 256 * MIB;
    private static final int HOLD_BACK_FILLS = 64;

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCreateAndDestroy(Nd4jBackend backend) {
        // Test basic creation and destruction via NativeOps
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                4096, NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0)) {
            assertNotNull(ws.getNativeHandle());
        }
        // After close, workspace should be cleaned up (no crash = success)
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAllocationAndScopeCycling(Nd4jBackend backend) {
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                8192, NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0)) {

            ws.scopeIn();

            // Allocate some bytes
            Pointer ptr = ws.allocateBytes(1024);
            assertNotNull(ptr);
            assertFalse(ptr.isNull());

            ws.scopeOut();

            // After scope cycle, can allocate again
            ws.scopeIn();
            Pointer ptr2 = ws.allocateBytes(1024);
            assertNotNull(ptr2);
            assertFalse(ptr2.isNull());
            ws.scopeOut();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCoherenceStateTransitions(Nd4jBackend backend) {
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                4096, NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0)) {

            // CPU device should have a valid coherence state after creation
            int cpuCoherence = ws.getCoherenceState(
                    NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0);

            // After creation with CPU as primary, CPU should be EXCLUSIVE or MODIFIED
            assertTrue(cpuCoherence == NativeMultiBackendWorkspace.COHERENCE_EXCLUSIVE ||
                       cpuCoherence == NativeMultiBackendWorkspace.COHERENCE_MODIFIED,
                    "Expected EXCLUSIVE or MODIFIED coherence for primary device, got: " + cpuCoherence);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTotalAllocatedSize(Nd4jBackend backend) {
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                4096, NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0)) {

            long totalSize = ws.getTotalAllocatedSize();
            // Should have allocated at least the initial size
            assertTrue(totalSize >= 4096,
                    "Expected total size >= 4096, got: " + totalSize);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testClosedWorkspaceThrows(Nd4jBackend backend) {
        NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                4096, NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0);
        ws.close();

        // Operations after close should throw
        assertThrows(IllegalStateException.class, () -> ws.allocateBytes(1024));
        assertThrows(IllegalStateException.class, () -> ws.scopeIn());
        assertThrows(IllegalStateException.class, () -> ws.scopeOut());
        assertThrows(IllegalStateException.class, () ->
                ws.getCoherenceState(NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0));
        assertThrows(IllegalStateException.class, () -> ws.getTotalAllocatedSize());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMultipleScopeCycles(Nd4jBackend backend) {
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                16384, NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0)) {

            // Run many scope cycles to verify no memory leaks or crashes
            for (int i = 0; i < 100; i++) {
                ws.scopeIn();

                Pointer ptr = ws.allocateBytes(512);
                assertNotNull(ptr);
                assertFalse(ptr.isNull());

                ws.scopeOut();
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCudaDeviceAllocation(Nd4jBackend backend) {
        cudaOps();

        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                1024 * 1024, NativeMultiBackendWorkspace.DEVICE_TYPE_CUDA, 0)) {

            ws.scopeIn();

            Pointer ptr = ws.allocateBytes(4096);
            assertNotNull(ptr, "CUDA allocation should return non-null pointer");
            assertFalse(ptr.isNull(), "CUDA allocation pointer should not be null");

            // Verify coherence state reflects CUDA ownership
            int cudaCoherence = ws.getCoherenceState(
                    NativeMultiBackendWorkspace.DEVICE_TYPE_CUDA, 0);
            assertTrue(cudaCoherence == NativeMultiBackendWorkspace.COHERENCE_EXCLUSIVE ||
                            cudaCoherence == NativeMultiBackendWorkspace.COHERENCE_MODIFIED,
                    "CUDA coherence should be EXCLUSIVE or MODIFIED, got: " + cudaCoherence);

            long cudaAllocated = ws.getAllocatedSizeOnDevice(CUDA, 0);
            assertTrue(cudaAllocated >= MIB,
                    "CUDA workspace should hold at least its initial size, got: " + cudaAllocated);

            ws.scopeOut();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTransferCpuToCuda(Nd4jBackend backend) {
        cudaOps();

        // Allocate on CPU, transfer to CUDA, verify coherence transitions
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                1024 * 1024, NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0)) {

            ws.scopeIn();
            ws.allocateBytes(4096);

            // Before transfer: CPU should own exclusively
            int cpuBefore = ws.getCoherenceState(
                    NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0);
            assertTrue(cpuBefore == NativeMultiBackendWorkspace.COHERENCE_EXCLUSIVE ||
                            cpuBefore == NativeMultiBackendWorkspace.COHERENCE_MODIFIED,
                    "CPU should be EXCLUSIVE or MODIFIED before transfer, got: " + cpuBefore);

            // Transfer CPU -> CUDA
            ws.transferTo(
                    NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0,
                    NativeMultiBackendWorkspace.DEVICE_TYPE_CUDA, 0);

            // After transfer: both should be SHARED
            int cpuAfter = ws.getCoherenceState(
                    NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0);
            int cudaAfter = ws.getCoherenceState(
                    NativeMultiBackendWorkspace.DEVICE_TYPE_CUDA, 0);

            assertEquals(NativeMultiBackendWorkspace.COHERENCE_SHARED, cpuAfter,
                    "CPU should be SHARED after transfer to CUDA");
            assertEquals(NativeMultiBackendWorkspace.COHERENCE_SHARED, cudaAfter,
                    "CUDA should be SHARED after transfer from CPU");

            ws.scopeOut();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCudaSyncDevice(Nd4jBackend backend) {
        cudaOps();

        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                1024 * 1024, NativeMultiBackendWorkspace.DEVICE_TYPE_CUDA, 0)) {

            ws.scopeIn();
            ws.allocateBytes(4096);

            ws.syncDevice(CUDA, 0);
            ws.syncAllDevices();
            assertEquals(EXCLUSIVE, ws.getCoherenceState(CUDA, 0), "Syncing must not change coherence");

            ws.scopeOut();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAllocateBytesOnSpecificDevice(Nd4jBackend backend) {
        cudaOps();

        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                1024 * 1024, NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0)) {

            ws.scopeIn();

            Pointer cudaPtr = ws.allocateBytesOnDevice(4096, CUDA, 0);
            assertNotNull(cudaPtr, "Device-specific CUDA allocation should succeed");
            assertFalse(cudaPtr.isNull(), "Device-specific CUDA allocation pointer should not be null");
            assertEquals(EXCLUSIVE, ws.getCoherenceState(CUDA, 0));

            Pointer cpuPtr = ws.allocateBytesOnDevice(4096, CPU, 0);
            assertNotNull(cpuPtr, "Device-specific CPU allocation should succeed");
            assertFalse(cpuPtr.isNull(), "Device-specific CPU allocation pointer should not be null");
            // An allocation claims the data for its device.
            assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));
            assertEquals(INVALID, ws.getCoherenceState(CUDA, 0));

            ws.scopeOut();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCurrentOffset(Nd4jBackend backend) {
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                16384, NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0)) {

            ws.scopeIn();
            assertEquals(0, ws.getCurrentOffset());

            ws.allocateBytes(1024);
            assertEquals(1024, ws.getCurrentOffset());

            // After scope out, offset should reset
            ws.scopeOut();
            assertEquals(0, ws.getCurrentOffset());
        }
    }

    /**
     * Restoring the CPU copy from a CUDA copy that grew after the last mirror must keep the CPU
     * offsets: the allocation at offset k on the CPU and the one at offset k on the device are
     * the same buffer.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEnsureValidOnRestoresTheCpuLayout(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        byte[] a = filled(BLOCK, 0x11);
        byte[] b = filled(BLOCK, 0x22);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                Pointer host = restoreCpuAfterDeviceAppend(ops, ws, a, b)[0];

                assertArrayEquals(concat(a, b), readHost(host, 2 * BLOCK),
                        "The device allocation at offset " + BLOCK + " must be restored at the same CPU offset");
                assertEquals(2 * BLOCK, ws.getCurrentOffset());
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0));
                assertEquals(SHARED, ws.getCoherenceState(CUDA, 0));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * Mirroring the restored CPU copy back must put every byte at its original device offset, so a
     * device pointer handed out before the restore still reads its own data.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRestoredCpuCopyMirrorsBackOntoTheSameDeviceOffsets(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        byte[] a = filled(BLOCK, 0x11);
        byte[] b = filled(BLOCK, 0x22);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                Pointer device = restoreCpuAfterDeviceAppend(ops, ws, a, b)[1];
                ws.transferTo(CPU, 0, CUDA, 0);

                assertArrayEquals(b, readDevice(ops, device, BLOCK),
                        "The device allocation must read its own data after a round trip through the CPU");
                assertEquals(SHARED, ws.getCoherenceState(CUDA, 0));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * A peer device that appended to its copy holds the newest data; restoring device 0 from it
     * must keep device 0's offsets.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEnsureValidOnRestoresAPeerDeviceCopy(Nd4jBackend backend) {
        NativeOps ops = twoDeviceOps();
        byte[] a = filled(BLOCK, 0x33);
        byte[] b = filled(BLOCK, 0x44);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CUDA, 0)) {
                Pointer d0 = ws.allocateBytes(BLOCK);
                writeDevice(ops, d0, a);
                ws.transferTo(CUDA, 0, CUDA, 1);

                writeDevice(ops, d0, filled(2 * BLOCK, 0x5A));
                Pointer d1 = ws.allocateBytesOnDevice(BLOCK, CUDA, 1);
                writeDevice(ops, d1, b);
                assertEquals(INVALID, ws.getCoherenceState(CUDA, 0), "A device 1 allocation claims the data");

                ws.ensureValidOn(CUDA, 0);

                assertArrayEquals(concat(a, b), readDevice(ops, d0, 2 * BLOCK));
                assertEquals(2 * BLOCK, ws.getCurrentOffset());
                assertEquals(SHARED, ws.getCoherenceState(CUDA, 0));
                assertEquals(SHARED, ws.getCoherenceState(CUDA, 1));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * {@code setCoherenceState} on a device the native workspace has never allocated is a silent
     * native no-op (see {@code MultiBackendWorkspace::setCoherenceState}'s map lookup): nothing is
     * inserted, so a later {@code getCoherenceState} still reports INVALID. {@link NativeMultiBackendWorkspace}
     * is a thin pass-through with no safety net; the allocation guard that turns this into a loud
     * {@code IllegalStateException} lives one layer up, in
     * {@code NativeBackedMultiBackendWorkspace.setCoherenceState}.
     *
     * <p>Before this task's binding was wired up, {@code nativeMbwSetCoherenceState} did not exist:
     * calling {@link NativeMultiBackendWorkspace#setCoherenceState} threw {@link UnsupportedOperationException}
     * ("nativeMbwSetCoherenceState not implemented in this backend") for every device, allocated or not.</p>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSetCoherenceStateIsNoOpForDeviceWithNoAllocation(Nd4jBackend backend) {
        NativeOps ops = twoDeviceOps();
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CUDA, 0)) {
            ws.allocateBytes(BLOCK);
            assertFalse(ws.hasDeviceAllocation(CUDA, 1), "CUDA:1 has never been allocated");

            assertDoesNotThrow(() -> ws.setCoherenceState(CUDA, 1, SHARED));

            assertEquals(INVALID, ws.getCoherenceState(CUDA, 1),
                    "A device with no allocation must stay INVALID; the native call is a no-op, not an error");
            assertFalse(ws.hasDeviceAllocation(CUDA, 1), "setCoherenceState must not fabricate an allocation");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * Once a device genuinely holds a copy, {@code setCoherenceState} mutates the real MSI-like state
     * the rest of the class (markModified, invalidateDevice, ensureValidOn) reads back.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSetCoherenceStateMutatesAnAllocatedDevice(Nd4jBackend backend) {
        NativeOps ops = twoDeviceOps();
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CUDA, 0)) {
            ws.allocateBytes(BLOCK);
            ws.transferTo(CUDA, 0, CUDA, 1);
            assertEquals(SHARED, ws.getCoherenceState(CUDA, 1));

            ws.setCoherenceState(CUDA, 1, EXCLUSIVE);
            assertEquals(EXCLUSIVE, ws.getCoherenceState(CUDA, 1),
                    "setCoherenceState must mutate an allocated device's real coherence state");

            ws.setCoherenceState(CUDA, 1, INVALID);
            assertEquals(INVALID, ws.getCoherenceState(CUDA, 1));
            assertTrue(ws.hasDeviceAllocation(CUDA, 1),
                    "Marking INVALID changes the coherence state only; it must not release the allocation "
                            + "(that is releaseOnDevice's job)");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * {@code getCurrentOffsetOnDevice} works for any device, unlike {@code getCurrentOffset()} which
     * only ever reports the primary device's offset.
     *
     * <p>Before this task, no such binding existed: there was no way to ask the native workspace for a
     * non-primary device's offset at all (the Java adapter above this class hard-refused with
     * {@link UnsupportedOperationException}).</p>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGetCurrentOffsetOnDeviceWorksForNonPrimaryDevice(Nd4jBackend backend) {
        NativeOps ops = twoDeviceOps();
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CUDA, 0)) {
            assertEquals(0, ws.getCurrentOffsetOnDevice(CUDA, 1),
                    "An unallocated device reports offset 0, not an error");

            ws.allocateBytes(BLOCK);
            ws.transferTo(CUDA, 0, CUDA, 1);
            Pointer peer = ws.allocateBytesOnDevice(BLOCK, CUDA, 1);
            assertNotNull(peer);

            long peerOffset = ws.getCurrentOffsetOnDevice(CUDA, 1);
            assertTrue(peerOffset >= BLOCK,
                    "CUDA:1 received the mirrored BLOCK bytes plus its own allocation, got offset " + peerOffset);
            assertEquals(ws.getCurrentOffset(), ws.getCurrentOffsetOnDevice(CUDA, 0),
                    "getCurrentOffsetOnDevice(primary) must agree with the primary-only getCurrentOffset()");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * {@code releaseOnDevice} frees a non-primary device's native region entirely: afterward
     * {@code hasDeviceAllocation} is false and the coherence state reverts to INVALID (the map entry
     * is gone, not merely marked invalid).
     *
     * <p>Before this task, {@code nativeMbwReleaseOnDevice} was not bound: calling
     * {@link NativeMultiBackendWorkspace#releaseOnDevice} threw {@link UnsupportedOperationException}
     * ("nativeMbwReleaseOnDevice not implemented in this backend"), which is why
     * {@code MultiBackendWorkspaceManager#handleMemoryPressure} could not relieve a non-primary
     * device for a native-backed workspace.</p>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReleaseOnDeviceFreesANonPrimaryDevice(Nd4jBackend backend) {
        NativeOps ops = twoDeviceOps();
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CUDA, 0)) {
            ws.allocateBytes(BLOCK);
            ws.transferTo(CUDA, 0, CUDA, 1);
            assertTrue(ws.hasDeviceAllocation(CUDA, 1));
            assertEquals(2, ws.getActiveDeviceCount(), "Primary + CUDA:1 are both active after the transfer");

            ws.releaseOnDevice(CUDA, 1);

            assertFalse(ws.hasDeviceAllocation(CUDA, 1), "releaseOnDevice must erase the device's allocation");
            assertEquals(INVALID, ws.getCoherenceState(CUDA, 1),
                    "A released device has no copy left, so its coherence state is INVALID");
            assertEquals(0, ws.getCurrentOffsetOnDevice(CUDA, 1), "A released device's offset resets to 0");
            assertEquals(1, ws.getActiveDeviceCount(), "Only the primary device remains active");

            // Releasing a device with no allocation (already released, or never allocated) is a
            // native no-op, not an error: callers do not need to pre-check hasDeviceAllocation.
            assertDoesNotThrow(() -> ws.releaseOnDevice(CUDA, 1));
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * {@code getActiveDeviceCount} counts real native allocations, independent of any Java-side
     * bookkeeping. Before this task it was already declared in {@code MultiBackendWorkspace.h} but
     * {@code nativeMbwGetActiveDeviceCount} had no Java-visible wrapper on
     * {@link NativeMultiBackendWorkspace}.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGetActiveDeviceCountTracksAllocationsAndReleases(Nd4jBackend backend) {
        NativeOps ops = twoDeviceOps();
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CUDA, 0)) {
            assertEquals(1, ws.getActiveDeviceCount(), "Only the primary device after construction");

            ws.allocateBytes(BLOCK);
            ws.transferTo(CUDA, 0, CUDA, 1);
            assertEquals(2, ws.getActiveDeviceCount());

            ws.releaseOnDevice(CUDA, 1);
            assertEquals(1, ws.getActiveDeviceCount());
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * {@code invalidateAllExcept} is a single native call rather than a Java loop over every known
     * device calling {@code invalidateDevice} individually; it must invalidate every OTHER device the
     * native class actually tracks and leave the named device untouched, without requiring any
     * caller-side bookkeeping of which devices exist.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInvalidateAllExceptLeavesOnlyTheNamedDeviceValid(Nd4jBackend backend) {
        NativeOps ops = twoDeviceOps();
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CUDA, 0)) {
            ws.allocateBytes(BLOCK);
            ws.transferTo(CUDA, 0, CUDA, 1);
            assertEquals(SHARED, ws.getCoherenceState(CUDA, 0));
            assertEquals(SHARED, ws.getCoherenceState(CUDA, 1));

            ws.invalidateAllExcept(CUDA, 1);

            assertEquals(INVALID, ws.getCoherenceState(CUDA, 0), "CUDA:0 was not the named device");
            assertEquals(SHARED, ws.getCoherenceState(CUDA, 1), "CUDA:1 is the named device and must survive");
            // invalidateAllExcept changes coherence state only; it must not release anything.
            assertTrue(ws.hasDeviceAllocation(CUDA, 0));

            // A device already released by the time invalidateAllExcept runs is simply absent from
            // the native map, so there is nothing for it to invalidate: this must not throw.
            ws.releaseOnDevice(CUDA, 0);
            assertDoesNotThrow(() -> ws.invalidateAllExcept(CUDA, 1));
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * {@code setCrossDeviceMirroring} is a live mutator of {@code _config.crossDeviceMirroring},
     * taking effect on the device's NEXT allocation cycle (it does not retroactively invalidate or
     * preserve copies that already exist). Flipping it off makes a fresh primary-device allocation
     * invalidate a peer's SHARED copy; flipping it back on preserves the next one instead.
     *
     * <p>Before this task there was no mutator at all: {@code _config.crossDeviceMirroring} was fixed
     * for the lifetime of the native object once the constructor ran.</p>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSetCrossDeviceMirroringTakesEffectOnTheNextAllocation(Nd4jBackend backend) {
        NativeOps ops = twoDeviceOps();
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CUDA, 0)) {
            ws.allocateBytes(BLOCK);
            ws.transferTo(CUDA, 0, CUDA, 1);
            assertEquals(SHARED, ws.getCoherenceState(CUDA, 1));

            // Default construction leaves crossDeviceMirroring at its config default (false): a new
            // primary allocation invalidates the peer.
            ws.allocateBytes(16);
            assertEquals(INVALID, ws.getCoherenceState(CUDA, 1),
                    "crossDeviceMirroring defaults to false, so a new primary allocation invalidates the peer");

            ws.transferTo(CUDA, 0, CUDA, 1);
            assertEquals(SHARED, ws.getCoherenceState(CUDA, 1));

            ws.setCrossDeviceMirroring(true);
            ws.allocateBytes(16);
            assertEquals(SHARED, ws.getCoherenceState(CUDA, 1),
                    "setCrossDeviceMirroring(true) must reach _config before the next allocation runs");

            ws.setCrossDeviceMirroring(false);
            ws.allocateBytes(16);
            assertEquals(INVALID, ws.getCoherenceState(CUDA, 1),
                    "setCrossDeviceMirroring(false) must take effect on the very next allocation");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * Workspace calls switch to the device they touch and must hand the caller's device back,
     * including calls that create or destroy a device copy.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCallsRestoreTheCallersDevice(Nd4jBackend backend) {
        NativeOps ops = twoDeviceOps();
        runWithinTimeout(() -> {
            assertEquals(1, ops.setDevice(1));
            try {
                try (NativeMultiBackendWorkspace cuda = new NativeMultiBackendWorkspace(MIB, CUDA, 0)) {
                    assertCallerDevice(ops, "Creating a CUDA:0 workspace");
                    cuda.allocateBytes(BLOCK);
                    assertCallerDevice(ops, "allocateBytes on CUDA:0");
                }
                assertCallerDevice(ops, "Closing a CUDA:0 workspace");

                try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                    ws.scopeIn();
                    ws.allocateBytes(BLOCK);
                    ws.transferTo(CPU, 0, CUDA, 0);
                    assertCallerDevice(ops, "transferTo CUDA:0");
                    ws.allocateBytesOnDevice(BLOCK, CUDA, 0);
                    assertCallerDevice(ops, "allocateBytesOnDevice CUDA:0");
                    ws.ensureValidOn(CPU, 0);
                    assertCallerDevice(ops, "ensureValidOn CPU from CUDA:0");
                    ws.syncDevice(CUDA, 0);
                    assertCallerDevice(ops, "syncDevice CUDA:0");
                    ws.syncAllDevices();
                    assertCallerDevice(ops, "syncAllDevices");
                    ws.scopeOut();
                    ws.scopeIn();
                    assertCallerDevice(ops, "A scope cycle");
                    ws.scopeOut();
                }
                assertCallerDevice(ops, "Closing a workspace with a CUDA:0 copy");
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * A target whose allocated prefix is longer than the source's has a different layout. The
     * transfer must refuse it before growing or copying anything.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMismatchedMirrorLayoutIsRefusedBeforeAnyChange(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        byte[] c = filled(2 * BLOCK, 0x66);
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
            ws.allocateBytes(BLOCK);
            ws.transferTo(CPU, 0, CUDA, 0);
            Pointer big = ws.allocateBytesOnDevice(2 * BLOCK, CUDA, 0);
            writeDevice(ops, big, c);
            ws.allocateBytes(16);
            long deviceBytes = ws.getAllocatedSizeOnDevice(CUDA, 0);

            assertNativeThrows(ops, "DEVICE mirror allocation layout does not match source",
                    () -> ws.transferTo(CPU, 0, CUDA, 0));

            assertEquals(INVALID, ws.getCoherenceState(CUDA, 0));
            assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));
            assertEquals(deviceBytes, ws.getAllocatedSizeOnDevice(CUDA, 0), "The refused target must not grow");
            assertArrayEquals(c, readDevice(ops, big, 2 * BLOCK), "The refused target must keep its data");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * A copy invalidated by a later allocation elsewhere is stale. Transferring from it must be
     * refused rather than copied over the newer data.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTransferFromAnInvalidatedCopyIsRefused(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        byte[] newer = filled(BLOCK, 0x22);
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
            Pointer host = ws.allocateBytes(BLOCK);
            writeHost(host, filled(BLOCK, 0x11));
            ws.transferTo(CPU, 0, CUDA, 0);
            ws.allocateBytes(16);
            writeHost(host, newer);
            assertEquals(INVALID, ws.getCoherenceState(CUDA, 0), "A CPU allocation claims the data");

            assertNativeThrows(ops, "MultiBackendWorkspace transfer source holds no valid copy",
                    () -> ws.transferTo(CUDA, 0, CPU, 0));

            assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));
            assertEquals(INVALID, ws.getCoherenceState(CUDA, 0));
            assertArrayEquals(newer, readHost(host, BLOCK), "The stale copy must not overwrite newer data");
            assertEquals(BLOCK + 16, ws.getCurrentOffset());
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * Growing a target region reallocates it. When the region already holds allocations the
     * transfer must refuse instead of leaving them pointing at freed memory.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMirrorIntoATooSmallTargetHoldingAllocationsIsRefused(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        byte[] marker = filled(16, 0x77);
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, CUDA, 0)) {
            Pointer d0 = ws.allocateBytes(16);
            writeDevice(ops, d0, marker);
            ws.allocateBytesOnDevice(2 * BLOCK, CPU, 0);
            long deviceBytes = ws.getAllocatedSizeOnDevice(CUDA, 0);

            assertNativeThrows(ops, "MultiBackendWorkspace mirror target is smaller than the source layout",
                    () -> ws.transferTo(CPU, 0, CUDA, 0));

            assertEquals(INVALID, ws.getCoherenceState(CUDA, 0));
            assertEquals(deviceBytes, ws.getAllocatedSizeOnDevice(CUDA, 0), "The refused target must not grow");
            assertArrayEquals(marker, readDevice(ops, d0, 16), "The live allocation must keep its data");
            assertEquals(d0.address() + 16, ws.allocateBytes(16).address(),
                    "The live allocation must keep its memory");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * A target region that holds no allocations may grow to the source layout.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMirrorGrowsAnEmptyTooSmallTargetRegion(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        byte[] data = filled(2 * BLOCK, 0x33);
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, CUDA, 0)) {
            Pointer host = ws.allocateBytesOnDevice(2 * BLOCK, CPU, 0);
            writeHost(host, data);
            ws.transferTo(CPU, 0, CUDA, 0);

            assertEquals(SHARED, ws.getCoherenceState(CPU, 0));
            assertEquals(SHARED, ws.getCoherenceState(CUDA, 0));
            assertEquals(2 * BLOCK, ws.getCurrentOffset());

            // A scope exit resets the offsets, so the next allocation starts the device region.
            ws.scopeOut();
            assertArrayEquals(data, readDevice(ops, ws.allocateBytes(2 * BLOCK), 2 * BLOCK));
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * A new CUDA workspace zero-fills its device region on the launch stream, and the caller's
     * first write goes through another stream. Creating the workspace must wait for the fill, or
     * the fill lands on top of the write.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNewDeviceRegionIsZeroedBeforeItIsReturned(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        byte[] data = filled(BLOCK, 0x3C);
        // Launch streams are per thread, so the hold-back and the workspace calls share the timeout thread.
        runWithinTimeout(() -> {
            assertEquals(1, ops.setDevice(0));
            Pointer stream = ops.lcExecutionStream(ops.defaultLaunchContext());
            Pointer scratch = ops.mallocDevice(HOLD_BACK_BYTES, 0, 0);
            assertFalse(scratch == null || scratch.isNull(), ops::lastErrorMessage);
            try {
                holdBack(ops, scratch, stream);
                try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CUDA, 0)) {
                    Pointer device = ws.allocateBytes(BLOCK);
                    writeDevice(ops, device, data);
                    ops.streamSynchronize(stream);
                    assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
                    assertArrayEquals(data, readDevice(ops, device, BLOCK),
                            "The region's zero fill must land before the first write");
                }
            } finally {
                ops.freeDevice(scratch, 0);
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * A scope that spilled makes the next scope regrow the device region, and the regrown region
     * is zero-filled on the launch stream. scopeIn must wait for that fill, or it lands on top of
     * the new scope's first write.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRegrownDeviceRegionIsZeroedBeforeTheScopeStarts(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        byte[] data = filled(BLOCK, 0x5C);
        runWithinTimeout(() -> {
            assertEquals(1, ops.setDevice(0));
            Pointer stream = ops.lcExecutionStream(ops.defaultLaunchContext());
            Pointer scratch = ops.mallocDevice(HOLD_BACK_BYTES, 0, 0);
            assertFalse(scratch == null || scratch.isNull(), ops::lastErrorMessage);
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, CUDA, 0)) {
                ws.scopeIn();
                // Larger than the region, so it spills and the next scope regrows the region to hold it.
                ws.allocateBytes(16 * BLOCK);
                ws.scopeOut();

                holdBack(ops, scratch, stream);
                ws.scopeIn();
                assertTrue(ws.getAllocatedSizeOnDevice(CUDA, 0) >= 16 * BLOCK, "The next scope must regrow the region");
                Pointer device = ws.allocateBytes(BLOCK);
                writeDevice(ops, device, data);
                ops.streamSynchronize(stream);
                assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
                assertArrayEquals(data, readDevice(ops, device, BLOCK),
                        "The regrown region's zero fill must land before the first write");
                ws.scopeOut();
            } finally {
                ops.freeDevice(scratch, 0);
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * Invalid sizes and device descriptors are refused with a message that names the problem.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAllocationAndDescriptorValidation(Nd4jBackend backend) {
        OpExecutioner.ExecutionerType type = Nd4j.getExecutioner().type();
        // Each native refuses foreign descriptors in its own words; the Vulkan contract is
        // VulkanMultiBackendWorkspaceTest#testAllocationAndDescriptorValidation.
        assumeTrue(type == OpExecutioner.ExecutionerType.NATIVE_CPU
                        || type == OpExecutioner.ExecutionerType.CUDA,
                "Encodes the CPU and CUDA MultiBackendWorkspace descriptor contracts");
        NativeOps ops = Nd4j.getNativeOps();
        boolean cuda = type == OpExecutioner.ExecutionerType.CUDA;
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
            ws.allocateBytes(BLOCK);

            assertNativeThrows(ops, "MultiBackendWorkspace allocation size must be non-negative",
                    () -> ws.allocateBytes(-1));
            Pointer empty = ws.allocateBytes(0);
            assertTrue(empty == null || empty.isNull(), "A zero-byte allocation returns no memory");
            assertNativeThrows(ops, "MultiBackendWorkspace CPU device index must be zero",
                    () -> ws.allocateBytesOnDevice(16, CPU, 1));
            assertNativeThrows(ops, cuda ? "CUDA MultiBackendWorkspace supports CPU and CUDA_GPU descriptors"
                            : "CPU MultiBackendWorkspace supports only the CPU descriptor",
                    () -> ws.allocateBytesOnDevice(16, VULKAN, 0));
            assertNativeThrows(ops, cuda ? "CUDA MultiBackendWorkspace device index is out of range"
                            : "CPU MultiBackendWorkspace supports only the CPU descriptor",
                    () -> ws.allocateBytesOnDevice(16, CUDA, 99));

            // A transfer onto the source itself and a restore of a valid copy change nothing.
            ws.transferTo(CPU, 0, CPU, 0);
            ws.ensureValidOn(CPU, 0);
            assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));
            assertEquals(BLOCK, ws.getCurrentOffset());
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * Spilled allocations live outside the workspace regions, so no layout can mirror them. The
     * transfer is refused before the target exists.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSpilledAllocationsAreNotMirrored(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, CPU, 0)) {
            ws.allocateBytes(BLOCK);
            ws.allocateBytes(16);

            assertNativeThrows(ops, "MultiBackendWorkspace cannot mirror spilled allocations",
                    () -> ws.transferTo(CPU, 0, CUDA, 0));

            assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));
            assertEquals(0, ws.getAllocatedSizeOnDevice(CUDA, 0), "The refused transfer must not create a CUDA copy");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * A spilled target allocation lies outside the mirrored layout (and on Vulkan it hides which
     * allocations the offset counts), so a transfer onto it is refused before anything changes.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTargetWithSpilledAllocationsIsRefused(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, CUDA, 0)) {
            // Larger than the CUDA region, so it spills and leaves the region offset at 0.
            ws.allocateBytesOnDevice(BLOCK + 16, CUDA, 0);
            ws.allocateBytesOnDevice(16, CPU, 0);
            assertEquals(INVALID, ws.getCoherenceState(CUDA, 0));

            assertNativeThrows(ops, "MultiBackendWorkspace mirror target holds spilled allocations",
                    () -> ws.transferTo(CPU, 0, CUDA, 0));

            assertEquals(INVALID, ws.getCoherenceState(CUDA, 0), "The refused transfer must leave the target invalid");
            assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));
            assertEquals(0, ws.getCurrentOffset(), "The refused transfer must not allocate in the target");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * Once the only copy is stale nothing can restore the data, so ensureValidOn must refuse
     * instead of reporting a copy valid.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEnsureValidOnWithNoValidCopyIsRefused(Nd4jBackend backend) {
        NativeOps ops = Nd4j.getNativeOps();
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
            ws.allocateBytes(BLOCK);
            // A device with no allocations cannot have been written, so recording a write there
            // changes nothing.
            ws.markModified(CUDA, 0);
            assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));

            ws.invalidateDevice(CPU, 0);
            assertEquals(INVALID, ws.getCoherenceState(CPU, 0));

            assertNativeThrows(ops, "MultiBackendWorkspace has no valid copy to restore",
                    () -> ws.ensureValidOn(CPU, 0));

            assertEquals(INVALID, ws.getCoherenceState(CPU, 0), "The refused restore must not report the copy valid");
            assertEquals(BLOCK, ws.getCurrentOffset(), "The refused restore must not reset the workspace");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * A write recorded on one of two shared copies makes it the only valid copy, and ensureValidOn
     * then brings the other copy up to date at the same offsets.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMarkModifiedMakesTheWrittenCopyTheSource(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        byte[] a = filled(BLOCK, 0x11);
        byte[] b = filled(BLOCK, 0x22);
        byte[] newer = filled(BLOCK, 0x4B);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                Pointer[] copies = restoreCpuAfterDeviceAppend(ops, ws, a, b);
                assertEquals(SHARED, ws.getCoherenceState(CUDA, 0));

                writeHost(copies[0], concat(a, newer));
                ws.markModified(CPU, 0);
                assertEquals(MODIFIED, ws.getCoherenceState(CPU, 0));
                assertEquals(INVALID, ws.getCoherenceState(CUDA, 0), "A recorded CPU write makes the device copy stale");

                ws.ensureValidOn(CUDA, 0);

                assertArrayEquals(newer, readDevice(ops, copies[1], BLOCK),
                        "The device allocation must read the CPU write after the restore");
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0));
                assertEquals(SHARED, ws.getCoherenceState(CUDA, 0));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * ensureWorkspaceOnDevice grows a region that holds no allocations, so an allocation of the
     * requested size then fits the region instead of spilling.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEnsureWorkspaceOnDeviceGrowsAnEmptyRegion(Nd4jBackend backend) {
        NativeOps ops = Nd4j.getNativeOps();
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, CPU, 0)) {
            ws.ensureWorkspaceOnDevice(CPU, 0, 4 * BLOCK);
            assertTrue(ws.getAllocatedSizeOnDevice(CPU, 0) >= 4 * BLOCK,
                    "An empty region must grow to the requested size, got: " + ws.getAllocatedSizeOnDevice(CPU, 0));
            assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));

            ws.allocateBytes(4 * BLOCK);
            assertEquals(4 * BLOCK, ws.getCurrentOffset(), "The grown region must hold the allocation without spilling");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * Growing a region reallocates it without copying. ensureWorkspaceOnDevice on a region that
     * holds an allocation must leave its storage alone, so the allocation keeps its memory and the
     * next allocation follows it in the same region.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEnsureWorkspaceOnDeviceKeepsARegionThatHoldsAllocations(Nd4jBackend backend) {
        NativeOps ops = Nd4j.getNativeOps();
        byte[] a = filled(256, 0x21);
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, CPU, 0)) {
            Pointer first = ws.allocateBytes(256);
            writeHost(first, a);
            long allocated = ws.getAllocatedSizeOnDevice(CPU, 0);

            ws.ensureWorkspaceOnDevice(CPU, 0, MIB);

            assertEquals(allocated, ws.getAllocatedSizeOnDevice(CPU, 0),
                    "A region that holds allocations must not be reallocated");
            assertEquals(256, ws.getCurrentOffset());
            Pointer next = ws.allocateBytes(256);
            assertEquals(first.address() + 256, next.address(),
                    "The next allocation must follow the live one in the same region");
            assertArrayEquals(a, readHost(first, 256), "The live allocation must keep its data");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * A nested scope runs while the outer scope's allocations are live. Entering it must neither
     * free the outer spills nor regrow the region under the outer allocations, and leaving it must
     * not reset the outer scope's offset.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNestedScopeKeepsTheOuterScopeAllocations(Nd4jBackend backend) {
        NativeOps ops = Nd4j.getNativeOps();
        byte[] a = filled(256, 0x31);
        byte[] spilled = filled(2 * BLOCK, 0x32);
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, CPU, 0)) {
            ws.scopeIn();
            Pointer first = ws.allocateBytes(256);
            writeHost(first, a);
            Pointer spill = ws.allocateBytes(2 * BLOCK);
            writeHost(spill, spilled);
            assertEquals(256, ws.getCurrentOffset(), "An allocation that does not fit a region holding allocations spills");
            long allocated = ws.getAllocatedSizeOnDevice(CPU, 0);

            ws.scopeIn();
            assertEquals(allocated, ws.getAllocatedSizeOnDevice(CPU, 0),
                    "A nested scope entry must neither free the outer spill nor regrow the region under the outer allocations");
            Pointer inner = ws.allocateBytes(16);
            assertEquals(first.address() + 256, inner.address(),
                    "The nested scope must keep allocating from the outer scope's region");

            ws.scopeOut();
            assertEquals(256 + 16, ws.getCurrentOffset(), "Leaving a nested scope must keep the outer scope's offset");
            assertArrayEquals(a, readHost(first, 256), "The outer allocation must keep its data");
            assertArrayEquals(spilled, readHost(spill, 2 * BLOCK), "The outer spill must stay allocated");

            ws.scopeOut();
            assertEquals(0, ws.getCurrentOffset(), "Leaving the outermost scope resets the offset");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * A new workspace holds none of the data. While another device holds the valid copy it must
     * be INVALID, so nothing reads it as current before a transfer fills it.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNewWorkspaceIsInvalidWhileAnotherDeviceHoldsTheData(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CUDA, 0)) {
                ws.allocateBytes(BLOCK);
                assertEquals(EXCLUSIVE, ws.getCoherenceState(CUDA, 0));

                ws.ensureWorkspaceOnDevice(CPU, 0, BLOCK);

                assertEquals(INVALID, ws.getCoherenceState(CPU, 0), "A new workspace holds none of the data");
                assertEquals(EXCLUSIVE, ws.getCoherenceState(CUDA, 0), "The device copy stays the only valid one");

                ws.ensureValidOn(CPU, 0);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0));
                assertEquals(SHARED, ws.getCoherenceState(CUDA, 0));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * prefetchTo must restore a missing copy exactly like ensureValidOn (it delegates to it),
     * and must be a no-op that disturbs neither device's coherence state once the target
     * already holds a valid copy.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPrefetchToRestoresMissingCopyAndIsANoOpWhenAlreadyValid(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CUDA, 0)) {
                ws.allocateBytes(BLOCK);
                assertEquals(EXCLUSIVE, ws.getCoherenceState(CUDA, 0));

                ws.ensureWorkspaceOnDevice(CPU, 0, BLOCK);
                assertEquals(INVALID, ws.getCoherenceState(CPU, 0), "A new workspace holds none of the data");

                ws.prefetchTo(CPU, 0);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0), "prefetchTo must restore the missing copy");
                assertEquals(SHARED, ws.getCoherenceState(CUDA, 0));

                // The device already holds a valid copy: prefetching again must change nothing.
                ws.prefetchTo(CPU, 0);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0),
                        "prefetchTo on an already-valid device must be a no-op");
                assertEquals(SHARED, ws.getCoherenceState(CUDA, 0));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * A failed cross-device copy (injected for test purposes) must leave the target INVALID
     * and the source untouched, and must not prevent a following real transfer from
     * succeeding (the fault-injection flag is consumed by the first attempt).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testFailedTransferLeavesTargetInvalidAndSourceValid(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                ws.allocateBytes(BLOCK);
                assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));

                ws.setFailNextTransfer(true);
                assertNativeThrows(ops, "MultiBackendWorkspace test-injected transfer failure",
                        () -> ws.transferTo(CPU, 0, CUDA, 0));

                assertEquals(INVALID, ws.getCoherenceState(CUDA, 0), "The failed copy must leave the target INVALID");
                assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0), "The failed copy must leave the source untouched");

                ws.transferTo(CPU, 0, CUDA, 0);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0), "A following real transfer must still succeed");
                assertEquals(SHARED, ws.getCoherenceState(CUDA, 0));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * With crossDeviceMirroring enabled, an allocation that follows a transfer must keep the
     * other device's already-valid copy SHARED instead of invalidating it (contrast with the
     * default behaviour exercised by {@link #testAllocateBytesOnSpecificDevice}, where a new
     * allocation claims its device EXCLUSIVE and invalidates the rest).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCrossDeviceMirroringKeepsBothCopiesSharedAfterAnAllocation(Nd4jBackend backend) {
        NativeOps ops = cudaOps();
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                    MIB, MIB, true, true, CPU, 0, "mirrored-cuda-test", ops)) {
                ws.allocateBytes(BLOCK);
                ws.transferTo(CPU, 0, CUDA, 0);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0));
                assertEquals(SHARED, ws.getCoherenceState(CUDA, 0));

                ws.allocateBytes(16);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0),
                        "Mirroring must keep this device SHARED rather than claiming it EXCLUSIVE");
                assertEquals(SHARED, ws.getCoherenceState(CUDA, 0),
                        "Mirroring must keep the other device's already-valid copy SHARED");
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * Mirrors {@code a} from the CPU onto CUDA device 0, appends {@code b} on the device (which
     * invalidates the CPU copy), overwrites the stale CPU bytes and restores the CPU copy.
     *
     * @return the CPU allocation of {@code a} and the device allocation of {@code b}
     */
    private static Pointer[] restoreCpuAfterDeviceAppend(NativeOps ops, NativeMultiBackendWorkspace ws,
                                                         byte[] a, byte[] b) {
        Pointer host = ws.allocateBytes(a.length);
        writeHost(host, a);
        ws.transferTo(CPU, 0, CUDA, 0);

        Pointer device = ws.allocateBytesOnDevice(b.length, CUDA, 0);
        writeDevice(ops, device, b);
        assertEquals(INVALID, ws.getCoherenceState(CPU, 0), "A device allocation claims the data");

        // Any CPU byte the restore does not write reads back as 0x5A.
        writeHost(host, filled(a.length + b.length, 0x5A));
        ws.ensureValidOn(CPU, 0);
        return new Pointer[] {host, device};
    }

    private static void assertCallerDevice(NativeOps ops, String call) {
        assertEquals(1, ops.getDevice(), call + " must restore the caller's device");
    }

    private static boolean isCuda() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA;
    }

    private static NativeOps cudaOps() {
        assumeTrue(isCuda(), "Needs the CUDA backend");
        return Nd4j.getNativeOps();
    }

    private static NativeOps twoDeviceOps() {
        NativeOps ops = cudaOps();
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two CUDA devices");
        return ops;
    }

    private static void runWithinTimeout(Executable body) {
        assertTimeoutPreemptively(NATIVE_CALL_TIMEOUT, body);
    }

    // Queues memsets of the scratch device memory on the current device's launch stream, so work
    // queued after them stays pending for tens of milliseconds.
    private static void holdBack(NativeOps ops, Pointer scratch, Pointer stream) {
        for (int i = 0; i < HOLD_BACK_FILLS; i++) {
            ops.memsetAsync(scratch, i, HOLD_BACK_BYTES, 0, stream);
        }
        assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
    }

    // A native refusal surfaces as a RuntimeException and also leaves its error on the device that
    // was current when it was raised, where a later unrelated call would report it.
    private static void assertNativeThrows(NativeOps ops, String message, Executable call) {
        RuntimeException e = assertThrows(RuntimeException.class, call);
        clearLastErrorOnEveryDevice(ops);
        assertTrue(String.valueOf(e.getMessage()).contains(message),
                "Expected a refusal containing \"" + message + "\", got: " + e.getMessage());
    }

    // The native error state is kept per thread and per device.
    private static void clearLastErrorOnEveryDevice(NativeOps ops) {
        if (!isCuda()) {
            ops.clearLastError();
            return;
        }
        int previous = ops.getDevice();
        try {
            for (int device = 0; device < ops.getAvailableDevices(); device++) {
                ops.setDevice(device);
                ops.clearLastError();
            }
        } finally {
            ops.setDevice(previous);
        }
    }

    private static byte[] filled(int length, int value) {
        byte[] bytes = new byte[length];
        Arrays.fill(bytes, (byte) value);
        return bytes;
    }

    private static byte[] concat(byte[] first, byte[] second) {
        byte[] bytes = Arrays.copyOf(first, first.length + second.length);
        System.arraycopy(second, 0, bytes, first.length, second.length);
        return bytes;
    }

    private static void writeHost(Pointer host, byte[] bytes) {
        new BytePointer(host).capacity(bytes.length).put(bytes);
    }

    private static byte[] readHost(Pointer host, int length) {
        byte[] bytes = new byte[length];
        new BytePointer(host).capacity(length).get(bytes);
        return bytes;
    }

    private static void writeDevice(NativeOps ops, Pointer device, byte[] bytes) {
        try (BytePointer staging = new BytePointer(bytes)) {
            assertEquals(1, ops.memcpySync(device, staging, bytes.length, HOST_TO_DEVICE, null),
                    ops::lastErrorMessage);
        }
    }

    private static byte[] readDevice(NativeOps ops, Pointer device, int length) {
        byte[] bytes = new byte[length];
        try (BytePointer staging = new BytePointer(length)) {
            assertEquals(1, ops.memcpySync(staging, device, length, DEVICE_TO_HOST, null),
                    ops::lastErrorMessage);
            staging.get(bytes);
        }
        return bytes;
    }
}
