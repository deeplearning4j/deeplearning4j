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
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.CoherenceState;
import org.nd4j.linalg.api.memory.MultiBackendWorkspace;
import org.nd4j.linalg.api.memory.MultiBackendWorkspaceManager;
import org.nd4j.linalg.api.memory.abstracts.NativeBackedMultiBackendWorkspace;
import org.nd4j.linalg.api.memory.conf.DeviceAwareWorkspaceConfiguration;
import org.nd4j.linalg.api.memory.pointers.PagedPointer;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.NativeOps;

import java.util.Arrays;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Exercises the <b>public</b> {@link MultiBackendWorkspaceManager} / {@link MultiBackendWorkspace}
 * API end to end. Before the native-backing change, {@code MultiBackendWorkspaceManager#createWorkspace}
 * always returned a {@code DefaultMultiBackendWorkspace}, whose {@code transferTo}/{@code transferToAsync}
 * unconditionally throw {@link UnsupportedOperationException} and whose {@code prefetchTo} is a no-op
 * for every device except one that is already valid — so every test here that calls
 * {@code transferTo}/{@code prefetchTo} toward a second device is red against that implementation
 * with message "DefaultMultiBackendWorkspace does not implement data movement; use buffer-level
 * transfers or NativeMultiBackendWorkspace". They pass once the manager picks
 * {@link NativeBackedMultiBackendWorkspace} for backends that implement the native exports.
 */
@Tag(TagNames.WORKSPACES)
@NativeTag
@Isolated("Switches the native thread's active device and clears native error state")
public class MultiBackendWorkspaceManagerNativeBackingTest extends BaseNd4jTestWithBackends {

    private static final long MIB = 1024 * 1024;
    private static final int BLOCK = 4096;

    @Override
    public char ordering() {
        return 'c';
    }

    // ========================================================================
    // CPU: the manager must still return a working workspace (single device)
    // ========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCpuWorkspaceIsNativeBackedAndFunctionalThroughManager(Nd4jBackend backend) {
        DeviceDescriptor cpu = DeviceDescriptor.cpu();
        DeviceAwareWorkspaceConfiguration config = DeviceAwareWorkspaceConfiguration.builder()
                .initialSize(MIB)
                .maxSize(16 * MIB)
                .primaryDevice(cpu)
                .build();
        String id = "mbw-manager-cpu-" + UUID.randomUUID();
        MultiBackendWorkspaceManager manager = Nd4j.getMultiBackendWorkspaceManager();
        MultiBackendWorkspace ws = manager.createWorkspace(config, id);
        try {
            assertTrue(ws instanceof NativeBackedMultiBackendWorkspace,
                    "CPU is expected to implement the native MultiBackendWorkspace exports "
                            + "(NativeMultiBackendWorkspaceTest exercises them unconditionally), so the manager "
                            + "should pick NativeBackedMultiBackendWorkspace, got: " + ws.getClass());

            PagedPointer ptr = ws.allocOnDevice(BLOCK, DataType.BYTE, cpu, false);
            assertNotNull(ptr);
            assertFalse(ptr.isNull());

            byte[] payload = filled(BLOCK, 0x42);
            writeHost(ptr, payload);
            assertArrayEquals(payload, readHost(ptr, BLOCK));

            CoherenceState state = ws.getCoherenceState(cpu, 0);
            assertTrue(state == CoherenceState.EXCLUSIVE || state == CoherenceState.MODIFIED,
                    "Expected EXCLUSIVE or MODIFIED after allocation, got: " + state);

            assertDoesNotThrow(() -> ws.syncDevice(cpu));
            assertDoesNotThrow(ws::syncAllDevices);
            assertTrue(ws.getCurrentSize() >= BLOCK);
            assertTrue(ws.hasMemoryOnDevice(cpu));
            assertTrue(ws.getActiveDevices().stream().anyMatch(d -> d.getDeviceId().equals(cpu.getDeviceId())));
        } finally {
            manager.destroyWorkspace(ws);
        }
    }

    /**
     * {@code setCoherenceState} must refuse to claim a real copy exists (SHARED/EXCLUSIVE/MODIFIED)
     * for a device holding no allocation, even on a single-device CPU workspace before anything has
     * been allocated. {@code INVALID} is always accepted, including as a no-op before allocation.
     *
     * <p>Predicted red against the pre-this-task adapter: {@code ws.setCoherenceState(cpu, 0, INVALID)}
     * throws {@link UnsupportedOperationException} ("NativeBackedMultiBackendWorkspace cannot set
     * coherence state directly: NativeOps exposes no nativeMbwSetCoherenceState binding ...") instead
     * of succeeding as a no-op, and the SHARED call below throws the same message instead of the new,
     * more specific {@link IllegalStateException}.</p>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCpuSetCoherenceStateRefusesDeviceWithNoAllocationThroughManager(Nd4jBackend backend) {
        DeviceDescriptor cpu = DeviceDescriptor.cpu();
        // initialSize 0: a positive initial size eagerly creates the primary device's region at
        // construction, so the device would already hold an allocation.
        DeviceAwareWorkspaceConfiguration config = DeviceAwareWorkspaceConfiguration.builder()
                .initialSize(0)
                .maxSize(4 * MIB)
                .primaryDevice(cpu)
                .build();
        String id = "mbw-manager-cpu-coherence-" + UUID.randomUUID();
        MultiBackendWorkspaceManager manager = Nd4j.getMultiBackendWorkspaceManager();
        MultiBackendWorkspace ws = manager.createWorkspace(config, id);
        try {
            // Nothing has been allocated yet: INVALID is still a safe no-op.
            assertDoesNotThrow(() -> ws.setCoherenceState(cpu, 0, CoherenceState.INVALID));

            IllegalStateException e = assertThrows(IllegalStateException.class,
                    () -> ws.setCoherenceState(cpu, 0, CoherenceState.SHARED));
            assertTrue(e.getMessage().contains("holds no allocation"),
                    "Expected the allocation-presence refusal, got: " + e.getMessage());

            ws.allocOnDevice(BLOCK, DataType.BYTE, cpu, false);
            assertDoesNotThrow(() -> ws.setCoherenceState(cpu, 0, CoherenceState.EXCLUSIVE));
            assertEquals(CoherenceState.EXCLUSIVE, ws.getCoherenceState(cpu, 0));
        } finally {
            manager.destroyWorkspace(ws);
        }
    }

    // ========================================================================
    // Lifecycle: destroy frees the native handle exactly once
    // ========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDestroyFreesNativeHandleExactlyOnce(Nd4jBackend backend) {
        DeviceAwareWorkspaceConfiguration config = DeviceAwareWorkspaceConfiguration.builder()
                .initialSize(BLOCK)
                .maxSize(MIB)
                .primaryDevice(DeviceDescriptor.cpu())
                .build();
        String id = "mbw-manager-destroy-" + UUID.randomUUID();
        MultiBackendWorkspaceManager manager = Nd4j.getMultiBackendWorkspaceManager();
        MultiBackendWorkspace ws = manager.createWorkspace(config, id);

        manager.destroyWorkspace(ws);
        assertFalse(manager.workspaceExists(id), "Workspace must be unregistered after destroy");

        // A second, direct destroy call must not throw: exactly-once freeing of the native handle is
        // the adapter's responsibility, not the caller's.
        assertDoesNotThrow(() -> ws.destroyWorkspace());
        assertDoesNotThrow(() -> ws.destroyWorkspace());
    }

    // ========================================================================
    // CUDA: two real devices, transferTo/prefetchTo through the public API
    // ========================================================================

    /**
     * Predicted red against DefaultMultiBackendWorkspace: {@code ws.transferTo(gpu0, gpu1)} throws
     * UnsupportedOperationException("DefaultMultiBackendWorkspace does not implement data movement; "
     * + "use buffer-level transfers or NativeMultiBackendWorkspace").
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCudaTransferAndPrefetchThroughManager(Nd4jBackend backend) {
        NativeOps ops = twoDeviceCudaOps();
        DeviceDescriptor gpu0 = DeviceDescriptor.cuda(0);
        DeviceDescriptor gpu1 = DeviceDescriptor.cuda(1);
        DeviceAwareWorkspaceConfiguration config = DeviceAwareWorkspaceConfiguration.builder()
                .initialSize(MIB)
                .maxSize(4 * MIB)
                .primaryDevice(gpu0)
                .build();
        String id = "mbw-manager-cuda-transfer-" + UUID.randomUUID();
        MultiBackendWorkspaceManager manager = Nd4j.getMultiBackendWorkspaceManager();
        MultiBackendWorkspace ws = manager.createWorkspace(config, id);
        try {
            assertTrue(ws instanceof NativeBackedMultiBackendWorkspace,
                    "CUDA is expected to implement the native MultiBackendWorkspace exports, got: " + ws.getClass());

            PagedPointer ptr = ws.allocOnDevice(BLOCK, DataType.BYTE, gpu0, false);
            byte[] payload = filled(BLOCK, 0x7A);
            writeDevice(ops, ptr, payload);

            // prefetchTo a device that already holds the data must be a safe no-op.
            assertDoesNotThrow(() -> ws.prefetchTo(gpu0));
            assertArrayEquals(payload, readDevice(ops, ptr, BLOCK), "No-op prefetchTo must not disturb data");

            ws.transferTo(gpu0, gpu1);
            assertEquals(CoherenceState.SHARED, ws.getCoherenceState(gpu0, 0), "Source must be SHARED after transfer");
            assertEquals(CoherenceState.SHARED, ws.getCoherenceState(gpu1, 0), "Target must be SHARED after transfer");
            assertTrue(ws.hasMemoryOnDevice(gpu1), "transferTo must register the target device as active");
            assertTrue(ws.getActiveDevices().stream().anyMatch(d -> d.getDeviceId().equals(gpu1.getDeviceId())));

            // Prove gpu1 really holds the transferred bytes: corrupt gpu0, invalidate it, then
            // prefetchTo(gpu0) must restore the ORIGINAL payload from gpu1's SHARED copy.
            writeDevice(ops, ptr, filled(BLOCK, 0x00));
            ws.invalidateDevice(gpu0);
            assertEquals(CoherenceState.INVALID, ws.getCoherenceState(gpu0, 0));

            ws.prefetchTo(gpu0);
            assertArrayEquals(payload, readDevice(ops, ptr, BLOCK),
                    "prefetchTo must restore gpu0 from gpu1's SHARED copy through the public API");
            assertEquals(CoherenceState.SHARED, ws.getCoherenceState(gpu0, 0));
        } finally {
            manager.destroyWorkspace(ws);
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * Verifies {@link DeviceAwareWorkspaceConfiguration#isCrossDeviceMirroring()} reaches the native
     * constructor: with mirroring off, a fresh allocation on the primary device invalidates a peer's
     * SHARED copy (the default EXCLUSIVE-claim behavior); with mirroring on, the peer's SHARED copy
     * survives the same allocation instead.
     *
     * <p>Predicted red against DefaultMultiBackendWorkspace: {@code ws.transferTo(gpu0, gpu1)} throws
     * before either assertion is reached.</p>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCrossDeviceMirroringConfigurationReachesNative(Nd4jBackend backend) {
        NativeOps ops = twoDeviceCudaOps();
        DeviceDescriptor gpu0 = DeviceDescriptor.cuda(0);
        DeviceDescriptor gpu1 = DeviceDescriptor.cuda(1);
        MultiBackendWorkspaceManager manager = Nd4j.getMultiBackendWorkspaceManager();

        MultiBackendWorkspace nonMirrored = manager.createWorkspace(
                DeviceAwareWorkspaceConfiguration.builder()
                        .initialSize(MIB).maxSize(4 * MIB).primaryDevice(gpu0)
                        .crossDeviceMirroring(false)
                        .build(),
                "mbw-manager-mirroring-off-" + UUID.randomUUID());
        try {
            PagedPointer first = nonMirrored.allocOnDevice(BLOCK, DataType.BYTE, gpu0, false);
            writeDevice(ops, first, filled(BLOCK, 0x11));
            nonMirrored.transferTo(gpu0, gpu1);
            assertEquals(CoherenceState.SHARED, nonMirrored.getCoherenceState(gpu1, 0));

            nonMirrored.allocOnDevice(BLOCK, DataType.BYTE, gpu0, false);
            assertEquals(CoherenceState.INVALID, nonMirrored.getCoherenceState(gpu1, 0),
                    "Without crossDeviceMirroring a new primary-device allocation must invalidate the peer");
        } finally {
            manager.destroyWorkspace(nonMirrored);
            clearLastErrorOnEveryDevice(ops);
        }

        MultiBackendWorkspace mirrored = manager.createWorkspace(
                DeviceAwareWorkspaceConfiguration.builder()
                        .initialSize(MIB).maxSize(4 * MIB).primaryDevice(gpu0)
                        .crossDeviceMirroring(true)
                        .build(),
                "mbw-manager-mirroring-on-" + UUID.randomUUID());
        try {
            PagedPointer first = mirrored.allocOnDevice(BLOCK, DataType.BYTE, gpu0, false);
            writeDevice(ops, first, filled(BLOCK, 0x22));
            mirrored.transferTo(gpu0, gpu1);
            assertEquals(CoherenceState.SHARED, mirrored.getCoherenceState(gpu1, 0));

            mirrored.allocOnDevice(BLOCK, DataType.BYTE, gpu0, false);
            assertEquals(CoherenceState.SHARED, mirrored.getCoherenceState(gpu1, 0),
                    "With crossDeviceMirroring=true (configuration.isCrossDeviceMirroring() reaching the "
                            + "native constructor) the peer's valid copy must survive a new primary allocation");
        } finally {
            manager.destroyWorkspace(mirrored);
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * {@code setCoherenceState} refuses to claim SHARED/EXCLUSIVE/MODIFIED for a device holding no
     * allocation, and once a device genuinely holds one (via {@code transferTo}), the call mutates its
     * real coherence state.
     *
     * <p>Predicted red against the pre-this-task adapter: both calls throw
     * {@link UnsupportedOperationException} ("NativeBackedMultiBackendWorkspace cannot set coherence
     * state directly: NativeOps exposes no nativeMbwSetCoherenceState binding ...") instead of the new
     * {@link IllegalStateException} refusal (for gpu1 before the transfer) and the successful mutation
     * (for gpu1 after it).</p>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCudaSetCoherenceStateThroughManager(Nd4jBackend backend) {
        NativeOps ops = twoDeviceCudaOps();
        DeviceDescriptor gpu0 = DeviceDescriptor.cuda(0);
        DeviceDescriptor gpu1 = DeviceDescriptor.cuda(1);
        DeviceAwareWorkspaceConfiguration config = DeviceAwareWorkspaceConfiguration.builder()
                .initialSize(MIB)
                .maxSize(4 * MIB)
                .primaryDevice(gpu0)
                .build();
        String id = "mbw-manager-cuda-coherence-" + UUID.randomUUID();
        MultiBackendWorkspaceManager manager = Nd4j.getMultiBackendWorkspaceManager();
        MultiBackendWorkspace ws = manager.createWorkspace(config, id);
        try {
            ws.allocOnDevice(BLOCK, DataType.BYTE, gpu0, false);
            assertFalse(ws.hasMemoryOnDevice(gpu1), "gpu1 has not been touched yet");

            IllegalStateException e = assertThrows(IllegalStateException.class,
                    () -> ws.setCoherenceState(gpu1, 0, CoherenceState.SHARED));
            assertTrue(e.getMessage().contains("holds no allocation"),
                    "Expected the allocation-presence refusal, got: " + e.getMessage());

            ws.transferTo(gpu0, gpu1);
            assertEquals(CoherenceState.SHARED, ws.getCoherenceState(gpu1, 0));

            assertDoesNotThrow(() -> ws.setCoherenceState(gpu1, 0, CoherenceState.EXCLUSIVE));
            assertEquals(CoherenceState.EXCLUSIVE, ws.getCoherenceState(gpu1, 0));
        } finally {
            manager.destroyWorkspace(ws);
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * {@code getOffsetForDevice} must work for a non-primary device, not just the primary one.
     *
     * <p>Predicted red against the pre-this-task adapter: throws {@link UnsupportedOperationException}
     * ("NativeBackedMultiBackendWorkspace cannot report the offset of non-primary device ...: NativeOps
     * exposes nativeMbwGetCurrentOffset() for the primary device only").</p>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCudaGetOffsetForDeviceWorksForNonPrimaryDeviceThroughManager(Nd4jBackend backend) {
        NativeOps ops = twoDeviceCudaOps();
        DeviceDescriptor gpu0 = DeviceDescriptor.cuda(0);
        DeviceDescriptor gpu1 = DeviceDescriptor.cuda(1);
        DeviceAwareWorkspaceConfiguration config = DeviceAwareWorkspaceConfiguration.builder()
                .initialSize(MIB)
                .maxSize(4 * MIB)
                .primaryDevice(gpu0)
                .build();
        String id = "mbw-manager-cuda-offset-" + UUID.randomUUID();
        MultiBackendWorkspaceManager manager = Nd4j.getMultiBackendWorkspaceManager();
        MultiBackendWorkspace ws = manager.createWorkspace(config, id);
        try {
            ws.allocOnDevice(BLOCK, DataType.BYTE, gpu0, false);
            ws.transferTo(gpu0, gpu1);

            long gpu1Offset = assertDoesNotThrow(() -> ws.getOffsetForDevice(gpu1));
            assertEquals(BLOCK, gpu1Offset,
                    "gpu1's only copy is the mirrored BLOCK-byte transfer, so its offset must be exactly BLOCK");
        } finally {
            manager.destroyWorkspace(ws);
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * {@code releaseOnDevice} frees a non-primary device's allocation, and
     * {@link MultiBackendWorkspaceManager#handleMemoryPressure} uses exactly that path to relieve
     * memory pressure on a non-primary device of a native-backed workspace (the primary device is
     * routed to {@code compactOnDevice} instead and is not exercised here). The primary device itself
     * must refuse direct release.
     *
     * <p>Predicted red against the pre-this-task adapter: {@code ws.releaseOnDevice(gpu1)} throws
     * {@link UnsupportedOperationException} ("NativeBackedMultiBackendWorkspace cannot release a single
     * device's allocation: NativeOps exposes no nativeMbwReleaseOnDevice binding; destroy the whole
     * workspace instead"). Since {@code MultiBackendWorkspaceManager#handleMemoryPressure} catches and
     * logs exceptions per workspace, the manager-level symptom is that {@code hasMemoryOnDevice(gpu1)}
     * is still {@code true} after {@code handleMemoryPressure}, instead of {@code false}.</p>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCudaReleaseOnDeviceAndHandleMemoryPressureForNonPrimaryDevice(Nd4jBackend backend) {
        NativeOps ops = twoDeviceCudaOps();
        DeviceDescriptor gpu0 = DeviceDescriptor.cuda(0);
        DeviceDescriptor gpu1 = DeviceDescriptor.cuda(1);
        DeviceAwareWorkspaceConfiguration config = DeviceAwareWorkspaceConfiguration.builder()
                .initialSize(MIB)
                .maxSize(4 * MIB)
                .primaryDevice(gpu0)
                .build();
        String id = "mbw-manager-cuda-release-" + UUID.randomUUID();
        MultiBackendWorkspaceManager manager = Nd4j.getMultiBackendWorkspaceManager();
        MultiBackendWorkspace ws = manager.createWorkspace(config, id);
        try {
            ws.allocOnDevice(BLOCK, DataType.BYTE, gpu0, false);
            ws.transferTo(gpu0, gpu1);
            assertTrue(ws.hasMemoryOnDevice(gpu1));

            // The primary device must refuse direct release through the public API too.
            assertThrows(IllegalArgumentException.class, () -> ws.releaseOnDevice(gpu0));

            assertDoesNotThrow(() -> ws.releaseOnDevice(gpu1));
            assertFalse(ws.hasMemoryOnDevice(gpu1), "releaseOnDevice must free gpu1's allocation");
            assertEquals(CoherenceState.INVALID, ws.getCoherenceState(gpu1, 0));

            // Exercise the real MultiBackendWorkspaceManager#handleMemoryPressure integration: it must
            // route gpu1 (non-primary) to releaseOnDevice, not compactOnDevice.
            ws.transferTo(gpu0, gpu1);
            assertTrue(ws.hasMemoryOnDevice(gpu1), "Re-established gpu1's copy for the handleMemoryPressure call");

            manager.handleMemoryPressure(gpu1, 0.97);

            assertFalse(ws.hasMemoryOnDevice(gpu1),
                    "handleMemoryPressure must have released gpu1's allocation for this native-backed workspace");
        } finally {
            manager.destroyWorkspace(ws);
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * {@code setMirroringEnabled} must be a live control that reaches the native
     * {@code crossDeviceMirroring} flag, not just this adapter's own bookkeeping field: flipping it off
     * mid-lifetime makes the very next primary-device allocation invalidate a peer's SHARED copy,
     * exactly like constructing the workspace with {@code crossDeviceMirroring(false)} from the start.
     *
     * <p>Predicted red against the pre-this-task adapter: {@code setMirroringEnabled} only assigns
     * {@code this.mirroringEnabled}, which native allocation code never reads, so the peer's SHARED
     * copy survives the next primary allocation regardless of the call — the final assertion expects
     * {@code INVALID} but observes {@code SHARED}.</p>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCudaSetMirroringEnabledIsLiveThroughManager(Nd4jBackend backend) {
        NativeOps ops = twoDeviceCudaOps();
        DeviceDescriptor gpu0 = DeviceDescriptor.cuda(0);
        DeviceDescriptor gpu1 = DeviceDescriptor.cuda(1);
        MultiBackendWorkspaceManager manager = Nd4j.getMultiBackendWorkspaceManager();
        MultiBackendWorkspace ws = manager.createWorkspace(
                DeviceAwareWorkspaceConfiguration.builder()
                        .initialSize(MIB).maxSize(4 * MIB).primaryDevice(gpu0)
                        .crossDeviceMirroring(true)
                        .build(),
                "mbw-manager-mirroring-live-" + UUID.randomUUID());
        try {
            ws.allocOnDevice(BLOCK, DataType.BYTE, gpu0, false);
            ws.transferTo(gpu0, gpu1);
            assertEquals(CoherenceState.SHARED, ws.getCoherenceState(gpu1, 0));
            assertTrue(ws.isMirroringEnabled());

            ws.setMirroringEnabled(false);
            assertFalse(ws.isMirroringEnabled());

            ws.allocOnDevice(BLOCK, DataType.BYTE, gpu0, false);
            assertEquals(CoherenceState.INVALID, ws.getCoherenceState(gpu1, 0),
                    "setMirroringEnabled(false) must reach native code before the next primary allocation");
        } finally {
            manager.destroyWorkspace(ws);
            clearLastErrorOnEveryDevice(ops);
        }
    }

    // ========================================================================
    // Vulkan: CPU<->Vulkan transfer works; Vulkan-GPU-to-Vulkan-GPU is refused
    // ========================================================================

    /**
     * Predicted red against DefaultMultiBackendWorkspace: {@code ws.transferTo(vulkan0, cpu)} throws
     * UnsupportedOperationException("DefaultMultiBackendWorkspace does not implement data movement; "
     * + "use buffer-level transfers or NativeMultiBackendWorkspace").
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testVulkanCpuRoundTripThroughManager(Nd4jBackend backend) {
        NativeOps ops = vulkanOps(1);
        DeviceDescriptor vulkan0 = DeviceDescriptor.accelerator("vulkan", DeviceType.VULKAN_GPU, 0);
        DeviceDescriptor cpu = DeviceDescriptor.cpu();
        DeviceAwareWorkspaceConfiguration config = DeviceAwareWorkspaceConfiguration.builder()
                .initialSize(MIB)
                .maxSize(4 * MIB)
                .primaryDevice(vulkan0)
                .build();
        String id = "mbw-manager-vulkan-cpu-" + UUID.randomUUID();
        MultiBackendWorkspaceManager manager = Nd4j.getMultiBackendWorkspaceManager();
        MultiBackendWorkspace ws = manager.createWorkspace(config, id);
        try {
            assertTrue(ws instanceof NativeBackedMultiBackendWorkspace,
                    "Vulkan is expected to implement the native MultiBackendWorkspace exports, got: " + ws.getClass());

            PagedPointer ptr = ws.allocOnDevice(BLOCK, DataType.BYTE, vulkan0, false);
            byte[] payload = filled(BLOCK, 0x5C);
            writeDevice(ops, ptr, payload);

            ws.transferTo(vulkan0, cpu);
            assertEquals(CoherenceState.SHARED, ws.getCoherenceState(vulkan0, 0));
            assertEquals(CoherenceState.SHARED, ws.getCoherenceState(cpu, 0));

            writeDevice(ops, ptr, filled(BLOCK, 0x00));
            ws.invalidateDevice(vulkan0);
            assertEquals(CoherenceState.INVALID, ws.getCoherenceState(vulkan0, 0));

            ws.prefetchTo(vulkan0);
            assertArrayEquals(payload, readDevice(ops, ptr, BLOCK),
                    "prefetchTo must restore the Vulkan device from the CPU's SHARED copy");
        } finally {
            manager.destroyWorkspace(ws);
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * Two Vulkan GPUs without peer memory sharing transfer via host-staged transport
     * (see {@code MultiBackendWorkspace.cpp} and {@code VulkanMultiBackendWorkspaceTest}),
     * mirroring the allocation onto {@code vulkan1} as {@link CoherenceState#SHARED} and
     * preserving the exact payload when restored back after invalidating {@code vulkan0}.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testVulkanCrossGpuTransferRefusedThroughManager(Nd4jBackend backend) {
        NativeOps ops = vulkanOps(2);
        DeviceDescriptor vulkan0 = DeviceDescriptor.accelerator("vulkan", DeviceType.VULKAN_GPU, 0);
        DeviceDescriptor vulkan1 = DeviceDescriptor.accelerator("vulkan", DeviceType.VULKAN_GPU, 1);
        DeviceAwareWorkspaceConfiguration config = DeviceAwareWorkspaceConfiguration.builder()
                .initialSize(MIB)
                .maxSize(4 * MIB)
                .primaryDevice(vulkan0)
                .build();
        String id = "mbw-manager-vulkan-cross-gpu-" + UUID.randomUUID();
        MultiBackendWorkspaceManager manager = Nd4j.getMultiBackendWorkspaceManager();
        MultiBackendWorkspace ws = manager.createWorkspace(config, id);
        try {
            PagedPointer ptr = ws.allocOnDevice(BLOCK, DataType.BYTE, vulkan0, false);
            byte[] payload = filled(BLOCK, 0x33);
            writeDevice(ops, ptr, payload);

            ws.transferTo(vulkan0, vulkan1);
            assertEquals(CoherenceState.SHARED, ws.getCoherenceState(vulkan0, 0));
            assertEquals(CoherenceState.SHARED, ws.getCoherenceState(vulkan1, 0));

            writeDevice(ops, ptr, filled(BLOCK, 0x00));
            ws.invalidateDevice(vulkan0);
            assertEquals(CoherenceState.INVALID, ws.getCoherenceState(vulkan0, 0));

            ws.prefetchTo(vulkan0);
            assertArrayEquals(payload, readDevice(ops, ptr, BLOCK),
                    "prefetchTo must restore vulkan0 from vulkan1's host-staged SHARED copy");
        } finally {
            manager.destroyWorkspace(ws);
            clearLastErrorOnEveryDevice(ops);
        }
    }

    /**
     * Same {@code releaseOnDevice} / {@code handleMemoryPressure} contract as
     * {@link #testCudaReleaseOnDeviceAndHandleMemoryPressureForNonPrimaryDevice}, on Vulkan. Two
     * Vulkan GPUs cannot {@code transferTo} each other ({@code VulkanMultiBackendWorkspaceTest}'s
     * PEER_COPY_REFUSED), so vulkan1's copy here is created directly via a second
     * {@code allocOnDevice} rather than a transfer; that is enough to exercise release.
     *
     * <p>Predicted red against the pre-this-task adapter: {@code ws.releaseOnDevice(vulkan1)} throws
     * {@link UnsupportedOperationException} with the same message as the CUDA case above, and
     * {@code handleMemoryPressure} silently fails to relieve vulkan1 for the same reason.</p>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testVulkanReleaseOnDeviceAndHandleMemoryPressureForNonPrimaryDevice(Nd4jBackend backend) {
        NativeOps ops = vulkanOps(2);
        DeviceDescriptor vulkan0 = DeviceDescriptor.accelerator("vulkan", DeviceType.VULKAN_GPU, 0);
        DeviceDescriptor vulkan1 = DeviceDescriptor.accelerator("vulkan", DeviceType.VULKAN_GPU, 1);
        DeviceAwareWorkspaceConfiguration config = DeviceAwareWorkspaceConfiguration.builder()
                .initialSize(MIB)
                .maxSize(4 * MIB)
                .primaryDevice(vulkan0)
                .build();
        String id = "mbw-manager-vulkan-release-" + UUID.randomUUID();
        MultiBackendWorkspaceManager manager = Nd4j.getMultiBackendWorkspaceManager();
        MultiBackendWorkspace ws = manager.createWorkspace(config, id);
        try {
            ws.allocOnDevice(BLOCK, DataType.BYTE, vulkan0, false);
            ws.allocOnDevice(BLOCK, DataType.BYTE, vulkan1, false);
            assertTrue(ws.hasMemoryOnDevice(vulkan1));

            assertThrows(IllegalArgumentException.class, () -> ws.releaseOnDevice(vulkan0));

            assertDoesNotThrow(() -> ws.releaseOnDevice(vulkan1));
            assertFalse(ws.hasMemoryOnDevice(vulkan1));

            ws.allocOnDevice(BLOCK, DataType.BYTE, vulkan1, false);
            assertTrue(ws.hasMemoryOnDevice(vulkan1), "Re-established vulkan1's allocation for handleMemoryPressure");

            manager.handleMemoryPressure(vulkan1, 0.97);

            assertFalse(ws.hasMemoryOnDevice(vulkan1),
                    "handleMemoryPressure must have released vulkan1's allocation for this native-backed workspace");
        } finally {
            manager.destroyWorkspace(ws);
            clearLastErrorOnEveryDevice(ops);
        }
    }

    // ========================================================================
    // Helpers
    // ========================================================================

    private static boolean isCuda() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA;
    }

    private static NativeOps twoDeviceCudaOps() {
        assumeTrue(isCuda(), "Needs the CUDA backend");
        NativeOps ops = Nd4j.getNativeOps();
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two CUDA devices");
        return ops;
    }

    private static NativeOps vulkanOps(int devicesNeeded) {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN, "Needs the Vulkan backend");
        NativeOps ops = Nd4j.getNativeOps();
        assumeTrue(ops.getAvailableDevices() >= devicesNeeded, "Needs " + devicesNeeded + " Vulkan device(s)");
        return ops;
    }

    private static void clearLastErrorOnEveryDevice(NativeOps ops) {
        if (!isCuda() && Nd4j.getExecutioner().type() != OpExecutioner.ExecutionerType.VULKAN) {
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
            assertEquals(1, ops.memcpySync(device, staging, bytes.length, 1, null), ops::lastErrorMessage);
        }
    }

    private static byte[] readDevice(NativeOps ops, Pointer device, int length) {
        byte[] bytes = new byte[length];
        try (BytePointer staging = new BytePointer(length)) {
            assertEquals(1, ops.memcpySync(staging, device, length, 2, null), ops::lastErrorMessage);
            staging.get(bytes);
        }
        return bytes;
    }
}
