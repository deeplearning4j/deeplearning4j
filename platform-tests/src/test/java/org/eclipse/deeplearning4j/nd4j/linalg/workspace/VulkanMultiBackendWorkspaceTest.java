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

/**
 * The Vulkan build's multi-backend workspace. Every Vulkan DEVICE allocation is its own pool
 * allocation, so a Vulkan copy is the list of allocations its offset counts, in allocation order,
 * and byte k of that list mirrors CPU offset k. CPU descriptors use a host region, as in the other
 * builds.
 */
@Tag(TagNames.VULKAN)
@Tag(TagNames.WORKSPACES)
@NativeTag
@Isolated("Switches the native thread's Vulkan device and clears native error state")
public class VulkanMultiBackendWorkspaceTest extends BaseNd4jTestWithBackends {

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
    // Transfers wait for Vulkan queues. Bodies that copy run on a timeout thread, close included,
    // so a hung queue or a lock-order regression fails the test instead of hanging the fork.
    private static final Duration NATIVE_CALL_TIMEOUT = Duration.ofSeconds(60);

    @Override
    public char ordering() {
        return 'c';
    }

    /**
     * Restoring the CPU copy from a Vulkan copy that grew after the last mirror must keep the CPU
     * offsets: the device allocation appended after the mirror lands right after the mirrored bytes.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEnsureValidOnRestoresTheCpuLayout(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] a = filled(BLOCK, 0x11);
        byte[] b = filled(BLOCK, 0x22);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                Pointer host = restoreCpuAfterDeviceAppend(ops, ws, a, b)[0];

                assertArrayEquals(concat(a, b), readHost(host, 2 * BLOCK),
                        "The device allocation appended after the mirror must be restored at CPU offset " + BLOCK);
                assertEquals(2 * BLOCK, ws.getCurrentOffset());
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0));
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 0));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * Mirroring the restored CPU copy back must write every byte into the device allocation it came
     * from, so a device pointer handed out before the restore still reads its own data.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRestoredCpuCopyMirrorsBackOntoTheSameDeviceAllocations(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] a = filled(BLOCK, 0x11);
        byte[] b = filled(BLOCK, 0x22);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                Pointer device = restoreCpuAfterDeviceAppend(ops, ws, a, b)[1];
                ws.transferTo(CPU, 0, VULKAN, 0);

                assertArrayEquals(b, readDevice(ops, device, BLOCK),
                        "The device allocation must read its own data after a round trip through the CPU");
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 0));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * A recorded CPU write makes the CPU copy the only valid one, and ensureValidOn then writes it
     * into the existing device allocations.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMarkModifiedMakesTheWrittenCopyTheSource(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] a = filled(BLOCK, 0x11);
        byte[] b = filled(BLOCK, 0x22);
        byte[] newer = filled(BLOCK, 0x4B);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                Pointer[] copies = restoreCpuAfterDeviceAppend(ops, ws, a, b);
                long deviceBytes = ws.getAllocatedSizeOnDevice(VULKAN, 0);

                writeHost(copies[0], concat(a, newer));
                ws.markModified(CPU, 0);
                assertEquals(MODIFIED, ws.getCoherenceState(CPU, 0));
                assertEquals(INVALID, ws.getCoherenceState(VULKAN, 0), "A recorded CPU write makes the device copy stale");

                ws.ensureValidOn(VULKAN, 0);

                assertArrayEquals(newer, readDevice(ops, copies[1], BLOCK),
                        "The device allocation must read the CPU write after the restore");
                assertEquals(deviceBytes, ws.getAllocatedSizeOnDevice(VULKAN, 0),
                        "A restore onto a copy of the same layout must not allocate");
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0));
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 0));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * A scope exit resets the offset but keeps the scope's device allocations until the next scope
     * entry. The copy then holds only the allocations made since the exit, so a restore must copy
     * those and not the older ones.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRestoreAfterAScopeExitCopiesOnlyTheLiveAllocations(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] a = filled(BLOCK, 0x11);
        byte[] b = filled(BLOCK, 0x22);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                Pointer host = ws.allocateBytes(BLOCK);
                writeHost(host, a);
                ws.transferTo(CPU, 0, VULKAN, 0);
                ws.scopeOut();

                Pointer device = ws.allocateBytesOnDevice(BLOCK, VULKAN, 0);
                writeDevice(ops, device, b);
                writeHost(host, filled(BLOCK, 0x5A));
                ws.ensureValidOn(CPU, 0);

                assertArrayEquals(b, readHost(host, BLOCK),
                        "Only the device allocation made after the scope exit is live");
                assertEquals(BLOCK, ws.getCurrentOffset());
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * A scope keeps its device allocations through its exit, and the next scope entry releases them.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testScopeEntryReleasesTheDeviceAllocations(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, VULKAN, 0)) {
                ws.scopeIn();
                long empty = ws.getAllocatedSizeOnDevice(VULKAN, 0);
                ws.allocateBytes(BLOCK);
                ws.allocateBytes(BLOCK);
                assertEquals(empty + 2 * BLOCK, ws.getAllocatedSizeOnDevice(VULKAN, 0),
                        "Every device allocation is its own pool allocation");

                ws.scopeOut();
                assertEquals(0, ws.getCurrentOffset());
                assertEquals(empty + 2 * BLOCK, ws.getAllocatedSizeOnDevice(VULKAN, 0),
                        "A scope exit keeps the scope's allocations");

                ws.scopeIn();
                assertEquals(empty, ws.getAllocatedSizeOnDevice(VULKAN, 0), "The next scope entry releases them");
                ws.scopeOut();
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * A copy invalidated by a later allocation elsewhere is stale. Transferring from it must be
     * refused rather than copied over the newer data.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTransferFromAnInvalidatedCopyIsRefused(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] newer = filled(BLOCK, 0x22);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                Pointer host = ws.allocateBytes(BLOCK);
                writeHost(host, filled(BLOCK, 0x11));
                ws.transferTo(CPU, 0, VULKAN, 0);
                ws.allocateBytes(16);
                writeHost(host, newer);
                assertEquals(INVALID, ws.getCoherenceState(VULKAN, 0), "A CPU allocation claims the data");

                assertNativeThrows(ops, "MultiBackendWorkspace transfer source holds no valid copy",
                        () -> ws.transferTo(VULKAN, 0, CPU, 0));

                assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));
                assertEquals(INVALID, ws.getCoherenceState(VULKAN, 0));
                assertArrayEquals(newer, readHost(host, BLOCK), "The stale copy must not overwrite newer data");
                assertEquals(BLOCK + 16, ws.getCurrentOffset());
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * Growing a host region reallocates it without copying. An allocation that does not fit a
     * region holding allocations must spill instead, so the earlier allocations keep their memory;
     * the next scope entry sizes the region for the whole cycle.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testFullHostRegionSpillsInsteadOfMovingItsAllocations(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] a = filled(BLOCK, 0x11);
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, CPU, 0)) {
            Pointer first = ws.allocateBytes(BLOCK);
            writeHost(first, a);
            writeHost(ws.allocateBytes(16), filled(16, 0x77));

            assertEquals(BLOCK, ws.getCurrentOffset(),
                    "An allocation that does not fit a region holding allocations must spill, not regrow the region");
            assertArrayEquals(a, readHost(first, BLOCK), "The earlier allocation must keep its data");

            ws.scopeOut();
            ws.scopeIn();
            ws.allocateBytes(BLOCK + 16);
            assertEquals(BLOCK + 16, ws.getCurrentOffset(), "The next scope must size the region for the whole cycle");
            ws.scopeOut();
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * A region that holds no allocations can be regrown safely, so an allocation larger than the
     * region grows it instead of spilling, and the copy stays mirrorable.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyHostRegionGrowsToTheAllocation(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] data = filled(2 * BLOCK, 0x33);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, CPU, 0)) {
                Pointer host = ws.allocateBytes(2 * BLOCK);
                writeHost(host, data);
                assertEquals(2 * BLOCK, ws.getCurrentOffset(), "An empty region must grow to hold the allocation");

                ws.transferTo(CPU, 0, VULKAN, 0);
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 0));

                // Restoring the CPU copy from the device copy proves the device copy holds the data.
                writeHost(host, filled(2 * BLOCK, 0x5A));
                ws.invalidateDevice(CPU, 0);
                ws.ensureValidOn(CPU, 0);
                assertArrayEquals(data, readHost(host, 2 * BLOCK));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * A nested scope runs while the outer scope's device allocations are live. Entering it must
     * not release them, and leaving it must not reset the outer scope's offset.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNestedScopeKeepsTheOuterScopeDeviceAllocations(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] data = filled(BLOCK, 0x6D);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, VULKAN, 0)) {
                ws.scopeIn();
                Pointer device = ws.allocateBytes(BLOCK);
                writeDevice(ops, device, data);
                long allocated = ws.getAllocatedSizeOnDevice(VULKAN, 0);

                ws.scopeIn();
                assertEquals(allocated, ws.getAllocatedSizeOnDevice(VULKAN, 0),
                        "A nested scope entry must not release the outer scope's device allocations");
                ws.allocateBytes(16);
                ws.scopeOut();
                assertEquals(BLOCK + 16, ws.getCurrentOffset(), "Leaving a nested scope must keep the outer scope's offset");
                assertArrayEquals(data, readDevice(ops, device, BLOCK), "The outer device allocation must keep its data");

                ws.scopeOut();
                assertEquals(0, ws.getCurrentOffset(), "Leaving the outermost scope resets the offset");
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * A new workspace holds none of the data. While the Vulkan copy is the valid one, a CPU
     * workspace created by ensureWorkspaceOnDevice must be INVALID until a transfer fills it.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNewWorkspaceIsInvalidWhileAnotherDeviceHoldsTheData(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] data = filled(BLOCK, 0x4E);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, VULKAN, 0)) {
                writeDevice(ops, ws.allocateBytes(BLOCK), data);
                assertEquals(EXCLUSIVE, ws.getCoherenceState(VULKAN, 0));

                ws.ensureWorkspaceOnDevice(CPU, 0, BLOCK);

                assertEquals(INVALID, ws.getCoherenceState(CPU, 0), "A new workspace holds none of the data");
                assertEquals(EXCLUSIVE, ws.getCoherenceState(VULKAN, 0), "The device copy stays the only valid one");

                ws.ensureValidOn(CPU, 0);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0));
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 0));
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
        NativeOps ops = vulkanOps();
        byte[] data = filled(BLOCK, 0x4E);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, VULKAN, 0)) {
                writeDevice(ops, ws.allocateBytes(BLOCK), data);
                assertEquals(EXCLUSIVE, ws.getCoherenceState(VULKAN, 0));

                ws.ensureWorkspaceOnDevice(CPU, 0, BLOCK);
                assertEquals(INVALID, ws.getCoherenceState(CPU, 0), "A new workspace holds none of the data");

                ws.prefetchTo(CPU, 0);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0), "prefetchTo must restore the missing copy");
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 0));

                // The device already holds a valid copy: prefetching again must change nothing.
                ws.prefetchTo(CPU, 0);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0),
                        "prefetchTo on an already-valid device must be a no-op");
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 0));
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
        NativeOps ops = vulkanOps();
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                ws.allocateBytes(BLOCK);
                assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));

                ws.setFailNextTransfer(true);
                assertNativeThrows(ops, "MultiBackendWorkspace test-injected transfer failure",
                        () -> ws.transferTo(CPU, 0, VULKAN, 0));

                assertEquals(INVALID, ws.getCoherenceState(VULKAN, 0), "The failed copy must leave the target INVALID");
                assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0), "The failed copy must leave the source untouched");

                ws.transferTo(CPU, 0, VULKAN, 0);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0), "A following real transfer must still succeed");
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 0));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * With crossDeviceMirroring enabled, an allocation that follows a transfer must keep the
     * other device's already-valid copy SHARED instead of invalidating it (contrast with the
     * default behaviour, where a new allocation claims its device EXCLUSIVE and invalidates
     * the rest).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCrossDeviceMirroringKeepsBothCopiesSharedAfterAnAllocation(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                    MIB, MIB, true, true, CPU, 0, "mirrored-vulkan-test", ops)) {
                ws.allocateBytes(BLOCK);
                ws.transferTo(CPU, 0, VULKAN, 0);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0));
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 0));

                ws.allocateBytes(16);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0),
                        "Mirroring must keep this device SHARED rather than claiming it EXCLUSIVE");
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 0),
                        "Mirroring must keep the other device's already-valid copy SHARED");
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * Growing a host region reallocates it without copying. ensureWorkspaceOnDevice on a host
     * region that holds an allocation must leave its storage alone.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEnsureWorkspaceOnDeviceKeepsAHostRegionThatHoldsAllocations(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] a = filled(256, 0x21);
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, CPU, 0)) {
            Pointer first = ws.allocateBytes(256);
            writeHost(first, a);
            long allocated = ws.getAllocatedSizeOnDevice(CPU, 0);

            ws.ensureWorkspaceOnDevice(CPU, 0, MIB);

            assertEquals(allocated, ws.getAllocatedSizeOnDevice(CPU, 0),
                    "A host region that holds allocations must not be reallocated");
            Pointer next = ws.allocateBytes(256);
            assertEquals(first.address() + 256, next.address(),
                    "The next allocation must follow the live one in the same region");
            assertArrayEquals(a, readHost(first, 256), "The live allocation must keep its data");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * Vulkan device capacity is only accounting, so a device allocation larger than the workspace
     * grows the capacity instead of spilling and stays mirrorable.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDeviceAllocationsBeyondTheInitialSizeStayMirrorable(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] data = filled(2 * BLOCK, 0x44);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, VULKAN, 0)) {
                Pointer device = ws.allocateBytes(2 * BLOCK);
                writeDevice(ops, device, data);
                assertEquals(2 * BLOCK, ws.getCurrentOffset(), "The device capacity must grow instead of spilling");

                ws.transferTo(VULKAN, 0, CPU, 0);
                assertEquals(SHARED, ws.getCoherenceState(CPU, 0));

                // A scope exit resets the offsets, so the next CPU allocation starts the CPU region.
                ws.scopeOut();
                assertArrayEquals(data, readHost(ws.allocateBytesOnDevice(2 * BLOCK, CPU, 0), 2 * BLOCK));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * Spilled allocations live outside the host region, so no layout can mirror them. The transfer
     * is refused before the target exists.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSpilledAllocationsAreNotMirrored(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, CPU, 0)) {
                ws.allocateBytes(BLOCK);
                ws.allocateBytes(16);

                assertNativeThrows(ops, "MultiBackendWorkspace cannot mirror spilled allocations",
                        () -> ws.transferTo(CPU, 0, VULKAN, 0));

                assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));
                assertEquals(0, ws.getAllocatedSizeOnDevice(VULKAN, 0),
                        "The refused transfer must not create a Vulkan copy");
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * A spilled target allocation lies outside the mirrored layout, so a transfer onto it is
     * refused before anything changes.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTargetWithSpilledAllocationsIsRefused(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] marker = filled(16, 0x77);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(BLOCK, VULKAN, 0)) {
                ws.allocateBytesOnDevice(BLOCK, CPU, 0);
                // Does not fit the CPU region, which holds an allocation, so it spills.
                ws.allocateBytesOnDevice(16, CPU, 0);
                Pointer device = ws.allocateBytes(16);
                writeDevice(ops, device, marker);
                long cpuBytes = ws.getAllocatedSizeOnDevice(CPU, 0);
                assertEquals(INVALID, ws.getCoherenceState(CPU, 0), "A device allocation claims the data");

                assertNativeThrows(ops, "MultiBackendWorkspace mirror target holds spilled allocations",
                        () -> ws.transferTo(VULKAN, 0, CPU, 0));

                assertEquals(INVALID, ws.getCoherenceState(CPU, 0), "The refused transfer must leave the target invalid");
                assertEquals(EXCLUSIVE, ws.getCoherenceState(VULKAN, 0));
                assertEquals(cpuBytes, ws.getAllocatedSizeOnDevice(CPU, 0), "The refused target must not grow");
                assertArrayEquals(marker, readDevice(ops, device, 16), "The source must keep its data");
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * Distinct physical Vulkan devices without direct opaque-FD memory sharing still transfer
     * workspace contents via host-staged transport (matching CUDA's non-peer multi-GPU contract).
     * Verifies both coherence state and exact mirrored bytes read back exclusively from the target.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTransferBetweenUnsharedDevicesStagesThroughHost(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        int[] pair = unsharedDevicePair(ops);
        byte[] a = filled(BLOCK, 0x11);
        byte[] b = filled(BLOCK, 0x22);
        runWithinTimeout(() -> {
            // 1. Fresh Vulkan-primary workspace with no CPU copy at all: direct transferTo between
            //    unshared Vulkan GPUs succeeds via host-staged transport.
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, VULKAN, pair[0])) {
                Pointer device = ws.allocateBytes(BLOCK);
                writeDevice(ops, device, a);

                ws.transferTo(VULKAN, pair[0], VULKAN, pair[1]);

                assertEquals(BLOCK, ws.getCurrentOffsetOnDevice(VULKAN, pair[1]),
                        "Host-staged transfer must mirror the source offset onto the target device");
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, pair[0]));
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, pair[1]));
                assertArrayEquals(a, readDevice(ops, device, BLOCK), "The source must keep its data");
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }

            // 2. Verify exact mirrored bytes read back exclusively from the non-peer target GPU,
            //    both on initial transfer and after extending the source with a second allocation.
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                Pointer host = ws.allocateBytes(BLOCK);
                ws.scopeOut();

                writeDevice(ops, ws.allocateBytesOnDevice(BLOCK, VULKAN, pair[0]), a);
                assertEquals(INVALID, ws.getCoherenceState(CPU, 0));

                ws.transferTo(VULKAN, pair[0], VULKAN, pair[1]);
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, pair[0]));
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, pair[1]));

                // Invalidate source so CPU readback MUST come from the non-peer target device.
                ws.invalidateDevice(VULKAN, pair[0]);
                assertEquals(INVALID, ws.getCoherenceState(VULKAN, pair[0]));
                writeHost(host, filled(BLOCK, 0x5A));
                ws.ensureValidOn(CPU, 0);
                assertArrayEquals(a, readHost(host, BLOCK),
                        "Target Vulkan device must hold the exact bytes transferred from the non-peer source");

                // Extend source (invalidating CPU and pair[1]), transfer again, and verify concat(a, b)
                // exclusively from pair[1].
                ws.ensureValidOn(VULKAN, pair[0]);
                writeDevice(ops, ws.allocateBytesOnDevice(BLOCK, VULKAN, pair[0]), b);
                ws.transferTo(VULKAN, pair[0], VULKAN, pair[1]);
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, pair[1]));

                ws.invalidateDevice(VULKAN, pair[0]);
                assertEquals(INVALID, ws.getCoherenceState(CPU, 0));
                writeHost(host, filled(2 * BLOCK, 0x5A));
                ws.ensureValidOn(CPU, 0);
                assertArrayEquals(concat(a, b), readHost(host, 2 * BLOCK));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * When one Vulkan GPU holds a newer version than the CPU copy, {@code ensureValidOn} on a
     * second unshared Vulkan GPU restores directly from the newer Vulkan copy via host-staged
     * transport without requiring an intermediate CPU restore, preserving byte offsets across
     * subsequent allocations and CPU readback.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testUnsharedDeviceIsRestoredDirectlyFromNewerVulkanCopy(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        int[] pair = unsharedDevicePair(ops);
        int first = pair[0];
        int second = pair[1];
        byte[] a = filled(BLOCK, 0x11);
        byte[] b = filled(BLOCK, 0x22);
        byte[] c = filled(BLOCK, 0x33);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                Pointer host = ws.allocateBytes(BLOCK);
                writeHost(host, a);
                ws.transferTo(CPU, 0, VULKAN, first);

                // Both CPU and first hold version v; second can be restored directly.
                ws.ensureValidOn(VULKAN, second);
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, second));

                // Advancing first invalidates CPU and second; ensureValidOn(second) restores
                // directly from first via host-staged cross-GPU transfer.
                writeDevice(ops, ws.allocateBytesOnDevice(BLOCK, VULKAN, first), b);
                assertEquals(INVALID, ws.getCoherenceState(CPU, 0));
                assertEquals(INVALID, ws.getCoherenceState(VULKAN, second));

                ws.ensureValidOn(VULKAN, second);
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, first));
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, second));
                assertEquals(INVALID, ws.getCoherenceState(CPU, 0),
                        "Direct cross-GPU restore must not alter the invalidated CPU state");

                // The second device's copy, extended and read back through CPU, holds a, b, and c.
                writeDevice(ops, ws.allocateBytesOnDevice(BLOCK, VULKAN, second), c);
                writeHost(host, filled(3 * BLOCK, 0x5A));
                ws.ensureValidOn(CPU, 0);
                assertArrayEquals(concat(a, b, c), readHost(host, 3 * BLOCK));
                assertEquals(3 * BLOCK, ws.getCurrentOffset());
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * {@code releaseOnDevice} frees a non-primary Vulkan device's allocation entirely: a direct
     * {@code allocateBytesOnDevice} on the second device is enough to exercise it.
     *
     * <p>Before this task, {@code nativeMbwReleaseOnDevice} was not bound for any backend, so
     * {@code MultiBackendWorkspaceManager#handleMemoryPressure} could not relieve a non-primary Vulkan
     * device for a native-backed workspace; {@link NativeMultiBackendWorkspace#releaseOnDevice} threw
     * {@link UnsupportedOperationException} ("nativeMbwReleaseOnDevice not implemented in this
     * backend").</p>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReleaseOnDeviceFreesANonPrimaryVulkanDevice(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two Vulkan devices");
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, VULKAN, 0)) {
                ws.allocateBytes(BLOCK);
                ws.allocateBytesOnDevice(BLOCK, VULKAN, 1);
                assertTrue(ws.hasDeviceAllocation(VULKAN, 1));
                assertEquals(2, ws.getActiveDeviceCount());

                ws.releaseOnDevice(VULKAN, 1);

                assertFalse(ws.hasDeviceAllocation(VULKAN, 1), "releaseOnDevice must erase the device's allocation");
                assertEquals(INVALID, ws.getCoherenceState(VULKAN, 1));
                assertEquals(0, ws.getCurrentOffsetOnDevice(VULKAN, 1));
                assertEquals(1, ws.getActiveDeviceCount(), "Only the primary VULKAN:0 remains active");

                // A device with no allocation (already released) is a native no-op, not an error.
                assertDoesNotThrow(() -> ws.releaseOnDevice(VULKAN, 1));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * {@code setCoherenceState} on a Vulkan device the native class has never allocated is a silent
     * no-op: the allocation-presence guard that turns this into {@code IllegalStateException} lives in
     * {@code NativeBackedMultiBackendWorkspace}, one layer above this thin wrapper.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSetCoherenceStateIsNoOpForUnallocatedVulkanDevice(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two Vulkan devices");
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, VULKAN, 0)) {
                ws.allocateBytes(BLOCK);
                assertFalse(ws.hasDeviceAllocation(VULKAN, 1));

                assertDoesNotThrow(() -> ws.setCoherenceState(VULKAN, 1, SHARED));

                assertEquals(INVALID, ws.getCoherenceState(VULKAN, 1));
                assertFalse(ws.hasDeviceAllocation(VULKAN, 1), "setCoherenceState must not fabricate an allocation");
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * {@code getCurrentOffsetOnDevice} reports a non-primary Vulkan device's own offset, matching this
     * class's "a Vulkan copy is the list of allocations its offset counts" contract (see the class
     * javadoc) rather than the primary-only {@code getCurrentOffset()}.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGetCurrentOffsetOnDeviceForNonPrimaryVulkanDevice(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two Vulkan devices");
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, VULKAN, 0)) {
                assertEquals(0, ws.getCurrentOffsetOnDevice(VULKAN, 1));

                ws.allocateBytes(BLOCK);
                ws.allocateBytesOnDevice(BLOCK, VULKAN, 1);

                assertEquals(BLOCK, ws.getCurrentOffsetOnDevice(VULKAN, 1));
                assertEquals(ws.getCurrentOffset(), ws.getCurrentOffsetOnDevice(VULKAN, 0),
                        "getCurrentOffsetOnDevice(primary) must agree with getCurrentOffset()");
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * {@code setCrossDeviceMirroring(true)} lets a second Vulkan device's allocation keep the primary
     * device's copy valid (SHARED) instead of invalidating it; {@code setCrossDeviceMirroring(false)}
     * reverts to the default exclusive-claim behavior on the next allocation. Before this task
     * {@code _config.crossDeviceMirroring} had no mutator: it was fixed for the native object's
     * lifetime once the constructor ran.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSetCrossDeviceMirroringTakesEffectOnTheNextVulkanAllocation(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two Vulkan devices");
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, VULKAN, 0)) {
                ws.allocateBytes(BLOCK);
                assertEquals(EXCLUSIVE, ws.getCoherenceState(VULKAN, 0));

                // Default (mirroring off): a second device's allocation invalidates the primary.
                ws.allocateBytesOnDevice(BLOCK, VULKAN, 1);
                assertEquals(INVALID, ws.getCoherenceState(VULKAN, 0),
                        "crossDeviceMirroring defaults to false, so VULKAN:1's allocation invalidates VULKAN:0");

                ws.releaseOnDevice(VULKAN, 1);
                ws.setCoherenceState(VULKAN, 0, EXCLUSIVE);

                ws.setCrossDeviceMirroring(true);
                ws.allocateBytesOnDevice(BLOCK, VULKAN, 1);
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 0),
                        "setCrossDeviceMirroring(true) must reach _config before the next allocation runs");
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 1));
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * {@code invalidateAllExcept} is one native call rather than a Java loop that must already know
     * every device to invalidate; on Vulkan it must leave the named device's state untouched and
     * invalidate every other device the native class actually tracks.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInvalidateAllExceptLeavesOnlyTheNamedVulkanDeviceValid(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two Vulkan devices");
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, VULKAN, 0)) {
                ws.allocateBytes(BLOCK);
                ws.setCrossDeviceMirroring(true);
                ws.allocateBytesOnDevice(BLOCK, VULKAN, 1);
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 0));
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 1));

                ws.invalidateAllExcept(VULKAN, 1);

                assertEquals(INVALID, ws.getCoherenceState(VULKAN, 0));
                assertEquals(SHARED, ws.getCoherenceState(VULKAN, 1), "The named device must survive");
                assertTrue(ws.hasDeviceAllocation(VULKAN, 0), "invalidateAllExcept must not release anything");
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * Workspace calls switch to the device they touch and must hand the caller's device back,
     * including calls that create or destroy a device copy.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCallsRestoreTheCallersDevice(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two Vulkan devices");
        // The current Vulkan device is per thread, so the switch stays on the timeout thread.
        runWithinTimeout(() -> {
            assertEquals(1, ops.setDevice(1), ops::lastErrorMessage);
            try {
                try (NativeMultiBackendWorkspace vulkan = new NativeMultiBackendWorkspace(MIB, VULKAN, 0)) {
                    assertCallerDevice(ops, "Creating a VULKAN:0 workspace");
                    vulkan.allocateBytes(BLOCK);
                    assertCallerDevice(ops, "allocateBytes on VULKAN:0");
                }
                assertCallerDevice(ops, "Closing a VULKAN:0 workspace");

                try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
                    ws.scopeIn();
                    ws.allocateBytes(BLOCK);
                    ws.transferTo(CPU, 0, VULKAN, 0);
                    assertCallerDevice(ops, "transferTo VULKAN:0");
                    ws.allocateBytesOnDevice(BLOCK, VULKAN, 0);
                    assertCallerDevice(ops, "allocateBytesOnDevice VULKAN:0");
                    ws.ensureValidOn(CPU, 0);
                    assertCallerDevice(ops, "ensureValidOn CPU from VULKAN:0");
                    ws.syncDevice(VULKAN, 0);
                    assertCallerDevice(ops, "syncDevice VULKAN:0");
                    ws.syncAllDevices();
                    assertCallerDevice(ops, "syncAllDevices");
                    ws.scopeOut();
                    ws.scopeIn();
                    assertCallerDevice(ops, "A scope cycle");
                    ws.scopeOut();
                }
                assertCallerDevice(ops, "Closing a workspace with a VULKAN:0 copy");
            } finally {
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
        NativeOps ops = vulkanOps();
        int missing = ops.getAvailableDevices();
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, CPU, 0)) {
            ws.allocateBytes(BLOCK);

            assertNativeThrows(ops, "MultiBackendWorkspace allocation size must be non-negative",
                    () -> ws.allocateBytes(-1));
            Pointer empty = ws.allocateBytes(0);
            assertTrue(empty == null || empty.isNull(), "A zero-byte allocation returns no memory");
            assertNativeThrows(ops, "MultiBackendWorkspace CPU device index must be zero",
                    () -> ws.allocateBytesOnDevice(16, CPU, 1));
            assertNativeThrows(ops, "Vulkan MultiBackendWorkspace supports CPU and VULKAN_GPU descriptors",
                    () -> ws.allocateBytesOnDevice(16, CUDA, 0));
            assertNativeThrows(ops, "Vulkan MultiBackendWorkspace device descriptor is unavailable",
                    () -> ws.allocateBytesOnDevice(16, VULKAN, missing));
            assertNativeThrows(ops, "Vulkan MultiBackendWorkspace device descriptor is unavailable",
                    () -> ws.transferTo(CPU, 0, VULKAN, -1));

            // A transfer onto the source itself and a restore of a valid copy change nothing.
            ws.transferTo(CPU, 0, CPU, 0);
            ws.ensureValidOn(CPU, 0);
            assertEquals(EXCLUSIVE, ws.getCoherenceState(CPU, 0));
            assertEquals(BLOCK, ws.getCurrentOffset());
            assertEquals(0, ws.getAllocatedSizeOnDevice(VULKAN, 0), "No refused call may create a Vulkan copy");
        } finally {
            clearLastErrorOnEveryDevice(ops);
        }
        assertNativeThrows(ops, "Vulkan MultiBackendWorkspace device descriptor is unavailable",
                () -> new NativeMultiBackendWorkspace(MIB, VULKAN, missing).close());
    }

    /**
     * Once the only copy is stale nothing can restore the data, so ensureValidOn must refuse
     * instead of reporting a copy valid.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEnsureValidOnWithNoValidCopyIsRefused(Nd4jBackend backend) {
        NativeOps ops = vulkanOps();
        byte[] data = filled(BLOCK, 0x66);
        runWithinTimeout(() -> {
            try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(MIB, VULKAN, 0)) {
                Pointer device = ws.allocateBytes(BLOCK);
                writeDevice(ops, device, data);
                // A device with no allocations cannot have been written, so recording a write there
                // changes nothing.
                ws.markModified(CPU, 0);
                assertEquals(EXCLUSIVE, ws.getCoherenceState(VULKAN, 0));

                ws.invalidateDevice(VULKAN, 0);
                assertEquals(INVALID, ws.getCoherenceState(VULKAN, 0));

                assertNativeThrows(ops, "MultiBackendWorkspace has no valid copy to restore",
                        () -> ws.ensureValidOn(VULKAN, 0));

                assertEquals(INVALID, ws.getCoherenceState(VULKAN, 0), "The refused restore must not report the copy valid");
                assertEquals(BLOCK, ws.getCurrentOffset(), "The refused restore must not reset the workspace");
                assertArrayEquals(data, readDevice(ops, device, BLOCK), "The refused restore must not touch the data");
            } finally {
                clearLastErrorOnEveryDevice(ops);
            }
        });
    }

    /**
     * Mirrors {@code a} from the CPU onto Vulkan device 0, appends {@code b} on the device (which
     * invalidates the CPU copy), overwrites the stale CPU bytes and restores the CPU copy.
     *
     * @return the CPU allocation of {@code a} and the device allocation of {@code b}
     */
    private static Pointer[] restoreCpuAfterDeviceAppend(NativeOps ops, NativeMultiBackendWorkspace ws,
                                                         byte[] a, byte[] b) {
        Pointer host = ws.allocateBytes(a.length);
        writeHost(host, a);
        ws.transferTo(CPU, 0, VULKAN, 0);

        Pointer device = ws.allocateBytesOnDevice(b.length, VULKAN, 0);
        writeDevice(ops, device, b);
        assertEquals(INVALID, ws.getCoherenceState(CPU, 0), "A device allocation claims the data");

        // Any CPU byte the restore does not write reads back as 0x5A.
        writeHost(host, filled(a.length + b.length, 0x5A));
        ws.ensureValidOn(CPU, 0);
        return new Pointer[] {host, device};
    }

    // Two Vulkan devices with no direct copy path between them: separate physical devices, or a
    // device without external memory sharing.
    private static int[] unsharedDevicePair(NativeOps ops) {
        int count = ops.getAvailableDevices();
        for (int first = 0; first < count; first++) {
            for (int second = 0; second < count; second++) {
                if (first != second && !ops.isPeerAccessSupported(first, second)) {
                    return new int[] {first, second};
                }
            }
        }
        assumeTrue(false, "Needs two Vulkan devices that cannot copy to each other directly");
        return null;
    }

    private static void assertCallerDevice(NativeOps ops, String call) {
        assertEquals(1, ops.getDevice(), call + " must restore the caller's device");
    }

    private static NativeOps vulkanOps() {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN, "Needs the Vulkan backend");
        NativeOps ops = Nd4j.getNativeOps();
        assumeTrue(ops.getAvailableDevices() >= 1, "Needs a Vulkan device");
        return ops;
    }

    private static void runWithinTimeout(Executable body) {
        assertTimeoutPreemptively(NATIVE_CALL_TIMEOUT, body);
    }

    // A native refusal surfaces as a RuntimeException and also leaves its error on the device that
    // was current when it was raised, where a later unrelated call would report it.
    private static void assertNativeThrows(NativeOps ops, String message, Executable call) {
        RuntimeException e = assertThrows(RuntimeException.class, call);
        clearLastErrorOnEveryDevice(ops);
        assertTrue(String.valueOf(e.getMessage()).contains(message),
                "Expected a refusal containing \"" + message + "\", got: " + e.getMessage());
    }

    // The Vulkan native error state is kept per thread and per device.
    private static void clearLastErrorOnEveryDevice(NativeOps ops) {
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

    private static byte[] concat(byte[]... parts) {
        int length = 0;
        for (byte[] part : parts) {
            length += part.length;
        }
        byte[] bytes = new byte[length];
        int offset = 0;
        for (byte[] part : parts) {
            System.arraycopy(part, 0, bytes, offset, part.length);
            offset += part.length;
        }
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

    // Vulkan device pointers are pool allocation handles, so a copy covers one whole allocation.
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
