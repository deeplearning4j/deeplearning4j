/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.nd4j.backends.VulkanTestDevices;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.time.Duration;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;
import java.util.function.IntBinaryOperator;
import java.util.function.IntConsumer;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The Vulkan build's DataTransferManager, driven through the {@code dtm*} NativeOps test hooks, held to the CUDA
 * contract: a transfer follows its pointers whatever device ids it names, copies between any two devices work with or
 * without a direct path, and statistics count transfers by the ids they name. Device allocations must be able to use
 * the device-local heap, not just a host-visible window of it. Device memory is filled and read back with the hooks'
 * raw pool copies, so the checks never go through the manager under test. Also covers the Vulkan
 * {@code DataBuffer::copyBufferFrom} source, overlap and cross-device cases, checks that memcpySync, memcpyAsync
 * and memcpyConstantAsync never report a copy made through a device allocation's registry token, and that
 * MemoryManager.memset zeroes exactly its array. Each body runs on a new thread under a timeout, so a hung queue
 * fails the test instead of the fork, and leaves the device under test current. The device under test is the one
 * {@link VulkanTestDevices} selects; two-device legs pair it with the first other enumerated device.
 */
@Tag(TagNames.VULKAN)
@Isolated("Changes the native thread device and the process-wide DataTransferManager statistics")
public class VulkanDataTransferManagerTest {
    // dtmTransfer operations.
    private static final int TRANSFER = 0;
    private static final int TRANSFER_ASYNC = 1;
    private static final int P2P_TRANSFER = 2;
    private static final int SUBMIT_ASYNC = 4;
    private static final int ASYNC_TRANSFER = 5;
    private static final int RAW_COPY = 6;
    // dtmCopyArray operations.
    private static final int COPY_TO_DEVICE = 0;
    private static final int COPY_TO_HOST = 1;
    private static final int COPY_FROM_HOST = 2;
    private static final int P2P_COPY = 3;
    // dtmControl operations.
    private static final int WAIT_FOR = 0;
    private static final int IS_COMPLETE = 1;
    private static final int CANCEL = 2;
    private static final int PENDING_COUNT = 3;
    private static final int WAIT_ALL = 4;
    private static final int SYNCHRONIZE_DEVICE = 5;
    private static final int SYNCHRONIZE_ALL = 6;
    private static final int STATS = 7;
    private static final int RESET_STATS = 8;
    private static final int BANDWIDTH_TRACKING = 9;
    private static final int INITIALIZE = 10;
    private static final int IS_INITIALIZED = 11;
    private static final int MANAGER_ADDRESS = 12;
    private static final int IS_P2P_AVAILABLE = 13;
    private static final int ENABLE_P2P = 14;
    private static final int ESTIMATE_TRANSFER_TIME = 15;
    private static final int BENCHMARK_BANDWIDTH = 16;
    private static final int POINTER_ATTRIBUTES = 17;
    private static final int DEVICE_SYNCHRONIZE = 18;
    private static final int CURRENT_DEVICE = 19;
    private static final int DEVICE_MANAGER_INITIALIZE = 20;
    private static final int DISABLE_P2P = 21;
    private static final int P2P_BANDWIDTH = 22;
    // dtmAllocate/dtmRelease kinds.
    private static final int PINNED = 0;
    private static final int POOL = 1;
    private static final int STAGING = 2;
    private static final int RAW = 3;
    // Scopes a hook runs its call in.
    private static final int NO_SCOPE = 0;
    private static final int STREAM_CAPTURE = 1;
    private static final int DSP_REPLAY = 2;
    // Result slots: a transfer report starts with SUCCESS; STATS fills TOTAL..BYTES_HOST_TO_HOST.
    private static final int SUCCESS = 0;
    private static final int TOTAL = 0;
    private static final int SUCCESSFUL = 1;
    private static final int FAILURES = 2;
    private static final int BYTES = 3;
    private static final int TIME_MS = 4;
    private static final int AVERAGE_BANDWIDTH = 5;
    private static final int PEAK_BANDWIDTH = 6;
    private static final int TRANSFERS_HOST_TO_DEVICE = 7;
    private static final int TRANSFERS_DEVICE_TO_HOST = 8;
    private static final int TRANSFERS_DEVICE_TO_DEVICE = 9;
    private static final int TRANSFERS_HOST_TO_HOST = 10;
    private static final int BYTES_HOST_TO_DEVICE = 11;
    private static final int BYTES_DEVICE_TO_HOST = 12;
    private static final int BYTES_DEVICE_TO_DEVICE = 13;
    private static final int BYTES_HOST_TO_HOST = 14;
    // SUBMIT_ASYNC and ASYNC_TRANSFER slots.
    private static final int CALLBACK_CALLS = 4;
    private static final int CALLBACK_ID = 5;
    private static final int CALLBACK_STATUS = 6;
    private static final int COMPLETE = 7;
    // TransferStatus values.
    private static final int COMPLETED = 2;
    private static final int FAILED = 3;
    // POINTER_ATTRIBUTES memory types, numbered as cudaMemoryType numbers them.
    private static final int UNREGISTERED_MEMORY = 0;
    private static final int HOST_MEMORY = 1;
    private static final int DEVICE_MEMORY = 2;
    private static final String REPLAY_REFUSED = "transfers are refused during a DSP replay";
    private static final String NO_STREAM_CAPTURE =
            "scope 1 is a CUDA stream capture, which the Vulkan backend does not have";
    private static final String NOT_PINNED = "is not a Vulkan pinned host allocation";
    private static final String PINNED_NOT_DEVICE = "is a Vulkan pinned host allocation, not device memory";
    private static final String OWNERSHIP = "Vulkan allocation/device ownership mismatch";
    // Fills that keep a device's queue busy, so work queued behind them is still pending when the call under test runs.
    private static final long HOLD_BACK_BYTES = 64L << 20;
    private static final int HOLD_BACK_FILLS = 64;
    // More than the 246 MiB host-visible device-local window NVIDIA exposes without resizable BAR.
    private static final long LARGE_ALLOCATION = 512L << 20;
    private static final Duration NATIVE_CALL_TIMEOUT = Duration.ofSeconds(120);

    private NativeOps ops;
    // The device under test, current on every body's thread.
    private int callerDevice;
    // The first enumerated device other than callerDevice, or -1 when callerDevice is the only one.
    private int peerDevice;
    // A device id no buffer of callerDevice belongs to: peerDevice, else one past the enumerated ids.
    private int foreignDevice;
    // Run in reverse order at the end of each test body, on the body's thread.
    private final Deque<Runnable> cleanups = new ArrayDeque<>();

    /** A hook's error message ({@code ""} when the call succeeded) and its result slots. */
    private static final class Call {
        final String error;
        final double[] slots;

        Call(String error, double[] slots) {
            this.error = error == null ? "" : error;
            this.slots = slots;
        }

        long transferId() {
            return (long) slots[1];
        }

        double durationMs() {
            return slots[2];
        }

        double bandwidth() {
            return slots[3];
        }
    }

    /** A dtmAllocate allocation, released after the test unless the test released it. */
    private static final class Allocation {
        final int kind;
        final int device;
        final Pointer pointer;
        boolean live = true;

        Allocation(int kind, int device, Pointer pointer) {
            this.kind = kind;
            this.device = device;
            this.pointer = pointer;
        }
    }

    @BeforeEach
    void setUp() {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN, "Needs the Vulkan backend");
        ops = Nd4j.getNativeOps();
        VulkanTestDevices.Selection selection = VulkanTestDevices.select(ops);
        assumeTrue(selection != null, "Needs a Vulkan device");
        callerDevice = selection.deviceId();
        peerDevice = -1;
        for (int id : VulkanTestDevices.deviceIds(ops)) {
            if (id != callerDevice) {
                peerDevice = id;
                break;
            }
        }
        foreignDevice = peerDevice >= 0 ? peerDevice : selection.deviceCount();
    }

    @Test
    void transferManagerSingleton() {
        run(() -> {
            double first = ok(control(MANAGER_ADDRESS, 0)).slots[0];
            assertNotEquals(0.0, first);
            assertEquals(first, ok(control(MANAGER_ADDRESS, 0)).slots[0]);
        });
    }

    @Test
    void transferManagerInitialization() {
        run(() -> {
            Call initialized = ok(control(INITIALIZE, 0));
            assertEquals(1.0, initialized.slots[0], "initialize");
            assertEquals(1.0, initialized.slots[1], "default enableP2P");
            assertEquals(1.0, initialized.slots[2], "default async");
            assertEquals(1.0, ok(control(IS_INITIALIZED, 0)).slots[0], "isInitialized");
            assertEquals(1.0, ok(control(DEVICE_MANAGER_INITIALIZE, 0)).slots[0], "DeviceManager::initialize");
        });
    }

    @Test
    void hostToHostTransfer() {
        run(() -> {
            int length = 1024;
            long bytes = bytes(length);
            float[] expected = iota(length, 0);
            FloatPointer source = hostBuffer(expected);
            FloatPointer target = hostBuffer(filled(length, -1));

            transferred(transfer(source, target, bytes, -1, -1, TRANSFER, NO_SCOPE));
            assertArrayEquals(expected, read(target, length));
            assertArrayEquals(expected, read(source, length), "the transfer changed its source");
        });
    }

    /** Host memory stays host memory whatever device ids a transfer names; the ids only choose its statistics. */
    @Test
    void transfersAreCountedByTheirDeviceIds() {
        run(() -> {
            ok(control(RESET_STATS, 0));
            int length = 256;
            long bytes = bytes(length);
            int[][] devices = {{-1, callerDevice}, {callerDevice, -1}, {callerDevice, callerDevice}, {-1, -1}};
            for (int i = 0; i < devices.length; i++) {
                float[] expected = iota(length, 100 * i);
                FloatPointer target = hostBuffer(filled(length, -1));
                transferred(transfer(hostBuffer(expected), target, bytes, devices[i][0], devices[i][1], TRANSFER,
                        NO_SCOPE));
                assertArrayEquals(expected, read(target, length), "devices " + Arrays.toString(devices[i]));
            }

            Call stats = ok(control(STATS, 0));
            assertEquals(4.0, stats.slots[SUCCESSFUL], "successful");
            assertEquals(4.0 * bytes, stats.slots[BYTES], "bytes");
            int[] counts = {TRANSFERS_HOST_TO_DEVICE, TRANSFERS_DEVICE_TO_HOST, TRANSFERS_DEVICE_TO_DEVICE,
                    TRANSFERS_HOST_TO_HOST};
            int[] byteCounts = {BYTES_HOST_TO_DEVICE, BYTES_DEVICE_TO_HOST, BYTES_DEVICE_TO_DEVICE,
                    BYTES_HOST_TO_HOST};
            for (int i = 0; i < counts.length; i++) {
                assertEquals(1.0, stats.slots[counts[i]],
                        "transfers counted for devices " + Arrays.toString(devices[i]));
                assertEquals((double) bytes, stats.slots[byteCounts[i]],
                        "bytes counted for devices " + Arrays.toString(devices[i]));
            }
        });
    }

    /** Overlapping host ranges must copy as if through a temporary buffer, in both directions. */
    @Test
    void overlappingTransfer() {
        run(() -> {
            int length = 64;
            int shift = 16;
            long bytes = bytes(length - shift);
            FloatPointer base = hostBuffer(iota(length, 0));

            transferred(transfer(base, interior(base, shift), bytes, -1, -1, TRANSFER, NO_SCOPE));
            float[] expected = iota(length, 0);
            System.arraycopy(iota(length, 0), 0, expected, shift, length - shift);
            assertArrayEquals(expected, read(base, length), "copy to a higher address");

            base.put(iota(length, 0));
            transferred(transfer(interior(base, shift), base, bytes, -1, -1, TRANSFER, NO_SCOPE));
            expected = iota(length, 0);
            System.arraycopy(iota(length, 0), shift, expected, 0, length - shift);
            assertArrayEquals(expected, read(base, length), "copy to a lower address");
        });
    }

    @Test
    void zeroByteTransferNeedsNoPointers() {
        run(() -> {
            ok(control(RESET_STATS, 0));

            transferred(transfer(null, null, 0, -1, -1, TRANSFER, NO_SCOPE));
            Call stats = ok(control(STATS, 0));
            assertEquals(1.0, stats.slots[SUCCESSFUL], "successful");
            assertEquals(0.0, stats.slots[BYTES], "bytes");
        });
    }

    @Test
    void failedTransferIsReportedAndCounted() {
        run(() -> {
            ok(control(RESET_STATS, 0));
            long bytes = bytes(1024);
            Pointer device = allocate(POOL, callerDevice, bytes);

            Call refused = failed(transfer(null, device, bytes, -1, callerDevice, TRANSFER, NO_SCOPE), "pointer is null");
            assertEquals(0.0, refused.slots[SUCCESS], "success");
            Call stats = ok(control(STATS, 0));
            assertEquals(1.0, stats.slots[TOTAL], "total");
            assertEquals(1.0, stats.slots[FAILURES], "failed");
            assertEquals(0.0, stats.slots[SUCCESSFUL], "successful");
        });
    }

    @Test
    void hostToDeviceAndBackOnEveryDevice() {
        run(() -> forEachDevice(device -> {
            int length = 1024;
            long bytes = bytes(length);
            Pointer memory = allocate(POOL, device, bytes);

            float[] expected = iota(length, 10 * device);
            Call upload = transferred(transfer(pinned(expected), memory, bytes, -1, device, TRANSFER, NO_SCOPE));
            assertTrue(upload.durationMs() > 0, "durationMs " + upload.durationMs());
            FloatPointer verify = pinned(new float[length]);
            transferred(transfer(memory, verify, bytes, device, -1, TRANSFER, NO_SCOPE));
            assertArrayEquals(expected, read(verify, length), "pinned memory, device " + device);

            float[] pageable = iota(length, 1000 + device);
            transferred(transfer(hostBuffer(pageable), memory, bytes, -1, device, TRANSFER, NO_SCOPE));
            FloatPointer back = hostBuffer(filled(length, -1));
            transferred(transfer(memory, back, bytes, device, -1, TRANSFER, NO_SCOPE));
            assertArrayEquals(pageable, read(back, length), "pageable memory, device " + device);
        }));
    }

    @Test
    void deviceToDeviceTransferOnEveryDevice() {
        run(() -> forEachDevice(device -> {
            int length = 64 * 1024;
            long bytes = bytes(length);
            float[] expected = iota(length, device);
            Pointer source = allocate(POOL, device, bytes);
            Pointer target = allocate(POOL, device, bytes);
            writeDevice(device, source, expected);

            transferred(transfer(source, target, bytes, device, device, TRANSFER, NO_SCOPE));
            assertArrayEquals(expected, readDevice(device, target, length), "transfer on device " + device);

            Pointer peer = allocate(RAW, device, bytes);
            transferred(transfer(source, peer, bytes, device, device, P2P_TRANSFER, NO_SCOPE));
            assertArrayEquals(expected, readDevice(device, peer, length), "p2pTransfer on device " + device);
        }));
    }

    /** Device memory named by host ids (-1, -1) must still be copied as device memory, in both directions. */
    @Test
    void deviceMemoryNamedAsHostMemoryFollowsThePointer() {
        run(() -> forEachDevice(device -> {
            int length = 4096;
            long bytes = bytes(length);
            float[] expected = iota(length, 3 * device);
            Pointer memory = allocate(POOL, device, bytes);
            writeDevice(device, memory, expected);

            FloatPointer host = hostBuffer(filled(length, -1));
            transferred(transfer(memory, host, bytes, -1, -1, TRANSFER, NO_SCOPE));
            assertArrayEquals(expected, read(host, length), "device " + device + " to host");

            float[] second = iota(length, 100);
            transferred(transfer(hostBuffer(second), memory, bytes, -1, -1, TRANSFER, NO_SCOPE));
            assertArrayEquals(second, readDevice(device, memory, length), "host to device " + device);
        }));
    }

    /** Copies between every pair of devices; Vulkan devices on different hardware have no direct path. */
    @Test
    void deviceToDeviceTransferAcrossDevices() {
        requireTwoDevices();
        run(() -> {
            // More than one 8 MiB chunk, with a tail that is not a whole chunk.
            int length = 9 * 262144 + 3;
            long bytes = bytes(length);
            int[] devices = VulkanTestDevices.deviceIds(ops);
            for (int source : devices) {
                for (int target : devices) {
                    if (source != target) {
                        assertCopiedAcross(source, target, length, bytes);
                    }
                }
            }
        });
    }

    /** The device ids name the wrong devices; the copy must follow the pointers. */
    @Test
    void deviceToDeviceTransferRoutesByPointer() {
        requireTwoDevices();
        run(() -> {
            int length = 256 * 1024;
            long bytes = bytes(length);
            float[] expected = iota(length, 5);
            Pointer source = allocate(POOL, callerDevice, bytes);
            Pointer target = allocate(POOL, peerDevice, bytes);
            writeDevice(callerDevice, source, expected);

            transferred(transfer(source, target, bytes, peerDevice, callerDevice, TRANSFER, NO_SCOPE));
            assertArrayEquals(expected, readDevice(peerDevice, target, length));
        });
    }

    @Test
    void p2pTransferWithoutPeerAccess() {
        requireTwoDevices();
        run(() -> {
            int length = 256 * 1024;
            long bytes = bytes(length);
            float[] expected = iota(length, 11);
            Pointer source = allocate(POOL, callerDevice, bytes);
            Pointer target = allocate(POOL, peerDevice, bytes);
            writeDevice(callerDevice, source, expected);

            transferred(transfer(source, target, bytes, callerDevice, peerDevice, P2P_TRANSFER, NO_SCOPE));
            assertCurrentDevice(callerDevice);
            assertArrayEquals(expected, readDevice(peerDevice, target, length));

            failed(transfer(source, target, bytes, -1, peerDevice, P2P_TRANSFER, NO_SCOPE),
                    "p2pTransfer needs two devices, got -1 and " + peerDevice);
        });
    }

    @Test
    void deviceToHostTransferKeepsCurrentDevice() {
        requireTwoDevices();
        run(() -> {
            int length = 64 * 1024;
            long bytes = bytes(length);
            float[] expected = iota(length, 7);
            Pointer device = allocate(POOL, peerDevice, bytes);
            writeDevice(peerDevice, device, expected);
            FloatPointer host = hostBuffer(filled(length, -1));
            assertCurrentDevice(callerDevice);

            transferred(transfer(device, host, bytes, peerDevice, -1, TRANSFER, NO_SCOPE));
            assertCurrentDevice(callerDevice);
            assertArrayEquals(expected, read(host, length));
        });
    }

    /** enableP2P and disableP2P must report what the devices support and leave the caller's device current. */
    @Test
    void enableAndDisableP2P() {
        requireTwoDevices();
        run(() -> {
            int caller = callerDevice;
            int peer = peerDevice;
            String forward = "isP2PAvailable(" + caller + ", " + peer + ")";
            String backward = "isP2PAvailable(" + peer + ", " + caller + ")";
            boolean supported = ops.isPeerAccessSupported(caller, peer) && ops.isPeerAccessSupported(peer, caller);
            if (ok(control(IS_P2P_AVAILABLE, 0, caller, peer)).slots[0] != 0) {
                cleanups.push(() -> ok(control(ENABLE_P2P, 0, caller, peer)));
            }

            Call enabled = ok(control(ENABLE_P2P, 0, caller, peer));
            assertEquals(supported ? 1.0 : 0.0, enabled.slots[0], "enableP2P");
            assertEquals(0.0, enabled.slots[1], "the runtime error enableP2P left");
            assertCurrentDevice(caller);
            assertEquals(supported ? 1.0 : 0.0, ok(control(IS_P2P_AVAILABLE, 0, caller, peer)).slots[0],
                    forward + " after enableP2P");
            assertEquals(supported ? 1.0 : 0.0, ok(control(IS_P2P_AVAILABLE, 0, peer, caller)).slots[0],
                    backward + " after enableP2P");

            Call disabled = ok(control(DISABLE_P2P, 0, caller, peer));
            assertEquals(0.0, disabled.slots[1], "the runtime error disableP2P left");
            assertEquals(0.0, ok(control(IS_P2P_AVAILABLE, 0, caller, peer)).slots[0], forward + " after disableP2P");
            assertEquals(0.0, ok(control(IS_P2P_AVAILABLE, 0, peer, caller)).slots[0], backward + " after disableP2P");
            assertCurrentDevice(caller);
        });
    }

    @Test
    void transferRefusedDuringDspReplay() {
        run(() -> {
            int length = 1024;
            long bytes = bytes(length);
            float[] expected = iota(length, 0);
            FloatPointer host = pinned(expected);
            Pointer device = allocate(POOL, callerDevice, bytes);
            writeDevice(callerDevice, device, filled(length, -1));

            failed(transfer(host, device, bytes, -1, callerDevice, TRANSFER, DSP_REPLAY), REPLAY_REFUSED);
            assertArrayEquals(filled(length, -1), readDevice(callerDevice, device, length), "a refused transfer wrote its target");
            ok(control(SYNCHRONIZE_DEVICE, 0, callerDevice, -1, DSP_REPLAY));

            transferred(transfer(host, device, bytes, -1, callerDevice, TRANSFER, NO_SCOPE));
            assertArrayEquals(expected, readDevice(callerDevice, device, length));
        });
    }

    /** The Vulkan backend has no stream capture, so scope 1 is refused before the call runs. */
    @Test
    void streamCaptureScopeIsRefused() {
        run(() -> {
            FloatPointer source = hostBuffer(iota(16, 1));
            FloatPointer target = hostBuffer(filled(16, -1));
            INDArray array = hostCurrent(iota(4, 1), 4);
            INDArray other = hostCurrent(filled(4, -1), 4);

            assertNativeThrows("dtmTransfer: " + NO_STREAM_CAPTURE,
                    () -> transfer(source, target, bytes(16), -1, -1, TRANSFER, STREAM_CAPTURE));
            assertNativeThrows("dtmCopyArray: " + NO_STREAM_CAPTURE,
                    () -> copyArray(array, other, callerDevice, callerDevice, COPY_TO_DEVICE, false, STREAM_CAPTURE));
            assertNativeThrows("dtmControl: " + NO_STREAM_CAPTURE,
                    () -> control(SYNCHRONIZE_DEVICE, 0, callerDevice, -1, STREAM_CAPTURE));
            assertArrayEquals(filled(16, -1), read(target, 16));
            assertArrayEquals(filled(4, -1), values(other));
        });
    }

    @Test
    void unknownScopeIsRejected() {
        run(() -> assertNativeThrows(
                "dtmControl: scope must be 0 (none), 1 (stream capture) or 2 (DSP replay), got 3",
                () -> control(SYNCHRONIZE_DEVICE, 0, callerDevice, -1, 3)));
    }

    /** The copy runs on the copy stream, so the transfer must first wait for work queued on the launch stream. */
    @Test
    void transferWaitsForQueuedWork() {
        run(() -> {
            int length = 1024;
            long bytes = bytes(length);
            Pointer device = allocate(RAW, callerDevice, bytes);
            writeDevice(callerDevice, device, filled(length, 1));
            FloatPointer host = pinned(filled(length, -1));
            Pointer stream = ops.lcExecutionStream(ops.defaultLaunchContext());
            holdBack(callerDevice, stream);
            assertEquals(1, ops.memsetAsync(device, 0, bytes, 0, stream), ops::lastErrorMessage);

            transferred(transfer(device, host, bytes, callerDevice, -1, TRANSFER, NO_SCOPE));
            assertArrayEquals(filled(length, 0), read(host, length));
        });
    }

    @Test
    void asyncTransfer() {
        run(() -> {
            int length = 1024;
            long bytes = bytes(length);
            float[] expected = iota(length, 0);
            FloatPointer host = pinned(expected);
            Pointer device = allocate(POOL, callerDevice, bytes);

            transferred(transfer(host, device, bytes, -1, callerDevice, TRANSFER_ASYNC, NO_SCOPE));
            ok(control(SYNCHRONIZE_DEVICE, 0, callerDevice, -1));

            FloatPointer verify = pinned(new float[length]);
            transferred(transfer(device, verify, bytes, callerDevice, -1, TRANSFER, NO_SCOPE));
            assertArrayEquals(expected, read(verify, length));
        });
    }

    @Test
    void submitAsyncReportsCompletion() {
        run(() -> {
            int length = 1024;
            long bytes = bytes(length);
            float[] expected = iota(length, 3);
            FloatPointer host = pinned(expected);
            Pointer device = allocate(POOL, callerDevice, bytes);

            Call submitted = ok(transfer(host, device, bytes, -1, callerDevice, SUBMIT_ASYNC, NO_SCOPE));
            long id = submitted.transferId();
            assertEquals(1.0, submitted.slots[CALLBACK_CALLS], "callback calls");
            assertEquals((double) id, submitted.slots[CALLBACK_ID], "callback transfer id");
            assertEquals(COMPLETED, (int) submitted.slots[CALLBACK_STATUS], "callback status");
            assertEquals(1.0, ok(control(IS_COMPLETE, id)).slots[0], "isComplete");
            assertEquals(0.0, ok(control(PENDING_COUNT, 0)).slots[0], "pendingCount");
            assertEquals(0.0, ok(control(CANCEL, id)).slots[0], "cancel of a finished transfer");

            Call waited = transferred(control(WAIT_FOR, id));
            assertEquals((double) id, waited.slots[1], "waitFor transfer id");
            assertArrayEquals(expected, readDevice(callerDevice, device, length));
            failed(control(WAIT_FOR, id), "unknown or was already collected");

            float[] second = iota(length, 100);
            Call async = transferred(transfer(pinned(second), device, bytes, -1, callerDevice, ASYNC_TRANSFER, NO_SCOPE));
            assertEquals(1.0, async.slots[COMPLETE], "AsyncTransfer isComplete before wait");
            assertArrayEquals(second, readDevice(callerDevice, device, length));
        });
    }

    @Test
    void submitAsyncReportsFailure() {
        run(() -> {
            long bytes = bytes(1024);
            Pointer device = allocate(POOL, callerDevice, bytes);

            Call submitted = transfer(null, device, bytes, -1, callerDevice, SUBMIT_ASYNC, NO_SCOPE);
            assertEquals(1.0, submitted.slots[CALLBACK_CALLS], "callback calls");
            assertEquals(FAILED, (int) submitted.slots[CALLBACK_STATUS], "callback status");
            Call waited = failed(control(WAIT_FOR, submitted.transferId()), "pointer is null");
            assertEquals(0.0, waited.slots[SUCCESS], "waitFor success of a failed transfer");
        });
    }

    @Test
    void stagingBuffer() {
        run(() -> {
            long size = 1L << 20;
            Pointer first = ops.dtmAllocate(STAGING, callerDevice, size);
            assertFalse(isNull(first), "getStagingBuffer returned null");
            Pointer.memset(first, 0xAB, size);
            ops.dtmRelease(STAGING, callerDevice, first);

            Pointer second = ops.dtmAllocate(STAGING, callerDevice, size);
            assertFalse(isNull(second), "getStagingBuffer returned null after a release");
            try {
                assertEquals(first.address(), second.address(), "the released staging buffer was not reused");
            } finally {
                ops.dtmRelease(STAGING, callerDevice, second);
            }
        });
    }

    /** Pinned memory is host memory on every device, including one whose only memory type is device-local. */
    @Test
    void pinnedMemoryIsHostMemoryOnEveryDevice() {
        run(() -> forEachDevice(device -> {
            Pointer pinned = allocate(PINNED, device, 4096);
            Call attributes = ok(control(POINTER_ATTRIBUTES, pinned.address()));
            assertEquals(HOST_MEMORY, (int) attributes.slots[0], "memory type of pinned memory on device " + device);
            assertEquals(device, (int) attributes.slots[1], "device of pinned memory");
        }));
    }

    @Test
    void deviceMemoryAttributesOnEveryDevice() {
        run(() -> {
            forEachDevice(device -> {
                for (int kind : new int[] {POOL, RAW}) {
                    Pointer memory = allocate(kind, device, 4096);
                    Call attributes = ok(control(POINTER_ATTRIBUTES, memory.address()));
                    assertEquals(DEVICE_MEMORY, (int) attributes.slots[0],
                            "memory type of kind " + kind + " on device " + device);
                    assertEquals(device, (int) attributes.slots[1], "device of kind " + kind);
                }
            });
            FloatPointer host = hostBuffer(filled(16, 0));
            Call attributes = ok(control(POINTER_ATTRIBUTES, host.address()));
            assertEquals(UNREGISTERED_MEMORY, (int) attributes.slots[0], "memory type of host memory");
            assertEquals(-1, (int) attributes.slots[1], "device of host memory");
        });
    }

    /** Pinned host memory and device memory are released by their own kinds only, and a refusal frees nothing. */
    @Test
    void releasingTheWrongKindIsRefused() {
        run(() -> {
            Allocation device = allocation(POOL, callerDevice, 4096);
            Allocation raw = allocation(RAW, callerDevice, 4096);
            Allocation pinned = allocation(PINNED, callerDevice, 4096);

            assertReleaseRefused(PINNED, callerDevice, device, NOT_PINNED);
            assertReleaseRefused(PINNED, callerDevice, raw, NOT_PINNED);
            assertReleaseRefused(POOL, callerDevice, pinned, PINNED_NOT_DEVICE);
            assertReleaseRefused(RAW, callerDevice, pinned, PINNED_NOT_DEVICE);
        });
    }

    @Test
    void allocationOwnershipIsChecked() {
        run(() -> {
            Allocation device = allocation(POOL, callerDevice, 4096);
            Allocation raw = allocation(RAW, callerDevice, 4096);
            assertReleaseRefused(POOL, 1000, device, OWNERSHIP);
            if (peerDevice >= 0) {
                assertReleaseRefused(POOL, peerDevice, device, OWNERSHIP);
                assertReleaseRefused(RAW, peerDevice, raw,
                        "the allocation belongs to Vulkan device " + callerDevice + ", not " + peerDevice);
            }

            FloatPointer host = hostBuffer(filled(16, 0));
            assertNativeThrows("dtmRelease: the pointer is not a Vulkan pool allocation",
                    () -> ops.dtmRelease(RAW, callerDevice, host));
            assertNativeThrows(NOT_PINNED, () -> ops.dtmRelease(PINNED, callerDevice, host));
            assertNativeThrows("dtmAllocate: Vulkan device 1000 does not exist", () -> ops.dtmAllocate(RAW, 1000, 4096));
            assertTrue(isNull(ops.dtmAllocate(POOL, 1000, 4096)), "device memory on a device that does not exist");
            assertTrue(isNull(ops.dtmAllocate(RAW, callerDevice, 0)), "a raw allocation of 0 bytes");
        });
    }

    @Test
    void synchronizingANonexistentDeviceFails() {
        run(() -> {
            assertNativeThrows("synchronizing Vulkan device 1000 failed",
                    () -> control(SYNCHRONIZE_DEVICE, 0, 1000, -1));
            assertNativeThrows("synchronizing Vulkan device 1000 failed",
                    () -> control(DEVICE_SYNCHRONIZE, 0, 1000, -1));
        });
    }

    /** Device allocations must be able to use the device-local heap, not only a small host-visible window of it. */
    @Test
    void largeAllocationsOnEveryDevice() {
        run(() -> forEachDevice(device -> {
            long total = ops.getDeviceTotalMemory(device);
            // A device with less device-local memory cannot hold the allocation at all.
            if (total < (1L << 30)) {
                return;
            }
            String name = ops.getDeviceName(device) + " (device " + device + ", " + (total >> 20)
                    + " MiB device-local)";
            Pointer memory;
            try {
                memory = allocate(RAW, device, LARGE_ALLOCATION);
            } catch (RuntimeException e) {
                clearLastErrorOnEveryDevice();
                fail("allocating " + (LARGE_ALLOCATION >> 20) + " MiB on " + name + " failed", e);
                return;
            }
            float[] expected = iota(1024, device);
            writeDevice(device, memory, expected);
            assertArrayEquals(expected, readDevice(device, memory, 1024), name);
        }));
    }

    /** A 512 MiB array must allocate device memory and round-trip through it. */
    @Test
    void largeArrayRoundTrip() {
        assumeTrue(ops.getDeviceTotalMemory(callerDevice) >= (2L << 30),
                "Needs 2 GiB of device-local memory on device " + callerDevice);
        run(() -> {
            long length = LARGE_ALLOCATION / Float.BYTES;
            INDArray array = Nd4j.create(DataType.FLOAT, length);
            try {
                OpaqueDataBuffer buffer = array.data().opaqueBuffer();
                ops.dbSyncToPrimary(buffer);
                assertNoNativeError();
                assertFalse(isNull(ops.dbPrimaryBuffer(buffer)), "no host buffer after dbSyncToPrimary");
                FloatPointer host = new FloatPointer(ops.dbPrimaryBuffer(buffer)).capacity(length);

                host.put(length - 1, 7f);
                ops.dbTickHostWrite(buffer);
                ops.dbSyncToSpecial(buffer);
                assertNoNativeError();
                host.put(length - 1, -1f);
                ops.dbTickDeviceWrite(buffer);
                ops.dbSyncToPrimary(buffer);
                assertNoNativeError();
                assertEquals(7f, host.get(length - 1), "the last element after a device round trip");
            } finally {
                array.close();
            }
        });
    }

    @Test
    void ndarrayCopyToDevice() {
        run(() -> {
            float[] expected = iota(2048, 0);
            INDArray source = hostCurrent(expected, 32, 64);
            INDArray target = hostCurrent(filled(2048, 0), 32, 64);
            makeDeviceCurrent(target, filled(2048, -1));
            ok(control(RESET_STATS, 0));

            Call copy = transferred(copyArray(source, target, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE));
            assertTrue(copy.durationMs() > 0, "durationMs " + copy.durationMs());
            Call stats = ok(control(STATS, 0));
            assertEquals(1.0, stats.slots[TRANSFERS_HOST_TO_DEVICE], "a host-current source is counted host-to-device");
            assertEquals(bytes(2048), (long) stats.slots[BYTES_HOST_TO_DEVICE], "bytes");
            assertArrayEquals(expected, values(target));
            assertArrayEquals(expected, values(source), "the copy changed its source");
        });
    }

    /** copyFromHost and a p2pCopy within one device are the same copy as copyToDevice. */
    @Test
    void ndarrayCopyFromHostAndP2pCopyOnOneDevice() {
        run(() -> {
            float[] expected = iota(64, 9);
            INDArray source = hostCurrent(expected, 8, 8);
            INDArray fromHost = hostCurrent(filled(64, -1), 8, 8);
            INDArray peer = hostCurrent(filled(64, -1), 8, 8);

            transferred(copyArray(source, fromHost, -1, callerDevice, COPY_FROM_HOST, false, NO_SCOPE));
            transferred(copyArray(source, peer, callerDevice, callerDevice, P2P_COPY, false, NO_SCOPE));
            assertArrayEquals(expected, values(fromHost));
            assertArrayEquals(expected, values(peer));
        });
    }

    /** The source's device side is newer than its host side, so the copy must read the device side. */
    @Test
    void ndarrayCopyToDeviceReadsDeviceSource() {
        run(() -> {
            float[] expected = iota(256, 1);
            INDArray source = hostCurrent(filled(256, -7), 16, 16);
            makeDeviceCurrent(source, expected);
            INDArray target = hostCurrent(filled(256, -1), 16, 16);

            transferred(copyArray(source, target, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE));
            assertArrayEquals(expected, values(target));
        });
    }

    /** Copying into a row view must write at the view's offset and keep the rest of the host-current base. */
    @Test
    void ndarrayCopyToDeviceView() {
        run(() -> {
            INDArray base = hostCurrent(filled(32, -1), 4, 8);
            INDArray row = base.getRow(1, true);
            assertEquals(8, row.offset());
            INDArray source = hostCurrent(iota(8, 1), 1, 8);

            transferred(copyArray(source, row, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE));
            float[] expected = filled(32, -1);
            System.arraycopy(iota(8, 1), 0, expected, 8, 8);
            assertArrayEquals(expected, values(base));
        });
    }

    /** Dense F-order arrays are one block of bytes too, so they must copy like C-order ones in both directions. */
    @Test
    void ndarrayCopyFortranOrder() {
        run(() -> {
            float[] expected = iota(32, 1);
            INDArray source = hostCurrent('f', expected, 4, 8);
            INDArray target = hostCurrent('f', filled(32, -1), 4, 8);
            transferred(copyArray(source, target, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE));
            assertArrayEquals(expected, values(target));

            float[] deviceValues = iota(32, 100);
            INDArray deviceSource = hostCurrent('f', filled(32, -7), 4, 8);
            makeDeviceCurrent(deviceSource, deviceValues);
            INDArray hostTarget = hostCurrent('f', filled(32, -1), 4, 8);
            transferred(copyArray(deviceSource, hostTarget, callerDevice, callerDevice, COPY_TO_HOST, false, NO_SCOPE));
            assertArrayEquals(deviceValues, values(hostTarget));
        });
    }

    /**
     * The destination has only a host buffer and no recorded write on either side. Copying into a view of it must
     * keep the host bytes the view does not cover.
     */
    @Test
    void ndarrayCopyToDeviceViewOfHostOnlyArray() {
        run(() -> {
            float[] untouched = iota(32, 1000);
            FloatPointer host = hostBuffer(untouched);
            // A zero-length shell given its host buffer afterwards: no write is recorded, so neither side is current.
            OpaqueDataBuffer storage = externalBuffer(0, null);
            ops.dbSetPrimaryBuffer(storage, host, 32);
            assertEquals(32, ops.dbBufferLength(storage));
            assertTrue(isNull(ops.dbSpecialBuffer(storage)));
            assertEquals(callerDevice, ops.dbDeviceId(storage));
            assertEquals(1, ops.dbLocality(storage), "the host side must not be marked current");
            INDArray row = Nd4j.create(DataType.FLOAT, 4, 8).getRow(1, true);
            assertEquals(8, row.offset());
            INDArray source = hostCurrent(iota(8, 1), 1, 8);

            double[] slots = new double[16];
            String error;
            try (OpaqueNDArray from = OpaqueNDArray.fromINDArrayUncached(source);
                 OpaqueNDArray to = OpaqueNDArray.create(row.shapeInfoDataBuffer().opaqueBuffer(), storage, storage,
                         row.offset())) {
                error = ops.dtmCopyArray(from, to, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE, slots);
            }
            transferred(new Call(error, slots));
            assertFalse(isNull(ops.dbSpecialBuffer(storage)), "the copy must allocate the device side");

            float[] expected = untouched.clone();
            System.arraycopy(iota(8, 1), 0, expected, 8, 8);
            ops.dbSyncToPrimary(storage);
            assertArrayEquals(expected, read(host, 32));
        });
    }

    @Test
    void ndarrayCopyRejections() {
        run(() -> {
            INDArray small = hostCurrent(iota(4, 1), 2, 2);
            INDArray large = hostCurrent(filled(16, -1), 4, 4);
            INDArray doubles = Nd4j.create(DataType.DOUBLE, 2, 2);
            INDArray other = hostCurrent(filled(4, -1), 2, 2);
            ok(control(RESET_STATS, 0));

            failed(copyArray(small, large, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE), "shapes differ");
            failed(copyArray(small, doubles, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE), "data types differ");
            failed(copyArray(small, other, callerDevice, -1, COPY_TO_DEVICE, false, NO_SCOPE),
                    "the destination must be a device");
            failed(copyArray(small, other, callerDevice, foreignDevice, COPY_TO_DEVICE, false, NO_SCOPE),
                    "belongs to device " + callerDevice + ", not device " + foreignDevice);
            failed(copyArray(small, other, foreignDevice, callerDevice, P2P_COPY, false, NO_SCOPE),
                    "the source array belongs to device " + callerDevice + ", not device " + foreignDevice);

            Call stats = ok(control(STATS, 0));
            assertEquals(5.0, stats.slots[FAILURES], "failed");
            assertEquals(0.0, stats.slots[SUCCESSFUL], "successful");
            assertArrayEquals(filled(4, -1), values(other), "a refused copy wrote its destination");
        });
    }

    /**
     * A copy moves one block of bytes, so both arrays must be dense in the same element order. A strided view, or a
     * C-order array paired with an F-order one, must be refused without writing the destination.
     */
    @Test
    void ndarrayCopyRejectsNonBlockLayouts() {
        run(() -> {
            String notOneBlock = "both arrays must be dense with the same element order";
            INDArray base = hostCurrent(filled(32, -1), 4, 8);
            INDArray column = base.getColumn(1, true);
            assertEquals(1, column.offset());
            assertEquals(8, column.stride(0));
            INDArray dense = hostCurrent(iota(4, 1), 4, 1);
            INDArray cOrder = hostCurrent(iota(32, 1), 4, 8);
            INDArray fOrder = hostCurrent('f', filled(32, -1), 4, 8);
            ok(control(RESET_STATS, 0));

            failed(copyArray(dense, column, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE), notOneBlock);
            failed(copyArray(column, dense, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE), notOneBlock);
            failed(copyArray(cOrder, fOrder, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE), notOneBlock);
            failed(copyArray(cOrder, fOrder, callerDevice, callerDevice, COPY_TO_HOST, false, NO_SCOPE), notOneBlock);

            Call stats = ok(control(STATS, 0));
            assertEquals(4, (int) stats.slots[FAILURES], "failed");
            assertEquals(0.0, stats.slots[SUCCESSFUL], "successful");
            assertArrayEquals(filled(32, -1), values(base), "a refused copy wrote the strided view's base");
            assertArrayEquals(iota(4, 1), values(dense), "a refused copy wrote the dense destination");
            assertArrayEquals(filled(32, -1), values(fOrder), "a refused copy wrote the F-order destination");
        });
    }

    /** An array whose buffer has a length but no memory on either side has nothing to copy from. */
    @Test
    void ndarrayCopyFromSourceWithoutStorage() {
        run(() -> {
            OpaqueDataBuffer storage = externalBuffer(0, null);
            ops.dbSetPrimaryBuffer(storage, null, 8);
            assertEquals(8, ops.dbBufferLength(storage));
            assertTrue(isNull(ops.dbPrimaryBuffer(storage)) && isNull(ops.dbSpecialBuffer(storage)));
            INDArray shape = Nd4j.create(DataType.FLOAT, 8);
            INDArray target = hostCurrent(filled(8, -1), 8);

            double[] slots = new double[16];
            String error;
            try (OpaqueNDArray from = OpaqueNDArray.create(shape.shapeInfoDataBuffer().opaqueBuffer(), storage,
                    storage, 0); OpaqueNDArray to = OpaqueNDArray.fromINDArrayUncached(target)) {
                error = ops.dtmCopyArray(from, to, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE, slots);
            }
            failed(new Call(error, slots), "the source array has no storage");
            assertArrayEquals(filled(8, -1), values(target));
        });
    }

    @Test
    void ndarrayCopyToHost() {
        run(() -> {
            float[] expected = iota(64, 2);
            INDArray source = hostCurrent(filled(64, -7), 8, 8);
            makeDeviceCurrent(source, expected);
            INDArray target = hostCurrent(filled(64, -1), 8, 8);

            transferred(copyArray(source, target, callerDevice, callerDevice, COPY_TO_HOST, false, NO_SCOPE));
            // Checked before values() syncs anything: the copy itself must leave the host side current.
            assertTrue(ops.dbLocality(target.data().opaqueBuffer()) <= 0, "the target's host side is not current");
            assertArrayEquals(expected, values(target));
        });
    }

    @Test
    void ndarrayAsyncCopyThenWaitAll() {
        run(() -> {
            float[] expected = iota(256, 2);
            INDArray source = hostCurrent(expected, 8, 32);
            INDArray target = hostCurrent(filled(256, -1), 8, 32);

            Call copy = transferred(copyArray(source, target, callerDevice, callerDevice, COPY_TO_DEVICE, true, NO_SCOPE));
            assertEquals(0.0, copy.durationMs(), "an async copy has no duration yet");
            ok(control(WAIT_ALL, 0));
            assertArrayEquals(expected, values(target));
        });
    }

    @Test
    void ndarrayCopiesOnEveryDevice() {
        run(() -> forEachDevice(device -> {
            float[] expected = iota(128, 10 * device);
            INDArray source = hostCurrent(expected, 8, 16);
            INDArray target = hostCurrent(filled(128, -1), 8, 16);
            assertEquals(device, ops.dbDeviceId(target.data().opaqueBuffer()), "the target's device");
            transferred(copyArray(source, target, device, device, COPY_TO_DEVICE, false, NO_SCOPE));
            assertArrayEquals(expected, values(target), "copyToDevice on device " + device);

            float[] deviceValues = iota(128, 1000 + device);
            INDArray deviceSource = hostCurrent(filled(128, -7), 8, 16);
            makeDeviceCurrent(deviceSource, deviceValues);
            INDArray hostTarget = hostCurrent(filled(128, -1), 8, 16);
            transferred(copyArray(deviceSource, hostTarget, device, -1, COPY_TO_HOST, false, NO_SCOPE));
            assertArrayEquals(deviceValues, values(hostTarget), "copyToHost on device " + device);
        }));
    }

    /**
     * A copy to the device would race the replay's own device work, so it is refused. A copy to the host is not:
     * the Vulkan host sync waits for the source's recorded write, so a replay's host-side ops can read device results.
     */
    @Test
    void ndarrayCopyDuringDspReplay() {
        run(() -> {
            INDArray source = hostCurrent(iota(64, 2), 8, 8);
            INDArray target = hostCurrent(filled(64, -1), 8, 8);
            failed(copyArray(source, target, callerDevice, callerDevice, COPY_TO_DEVICE, false, DSP_REPLAY), REPLAY_REFUSED);
            assertArrayEquals(filled(64, -1), values(target), "a refused copy wrote its destination");

            float[] deviceValues = iota(64, 100);
            INDArray deviceSource = hostCurrent(filled(64, -7), 8, 8);
            makeDeviceCurrent(deviceSource, deviceValues);
            INDArray hostTarget = hostCurrent(filled(64, -1), 8, 8);
            transferred(copyArray(deviceSource, hostTarget, callerDevice, callerDevice, COPY_TO_HOST, false, DSP_REPLAY));
            assertArrayEquals(deviceValues, values(hostTarget));
        });
    }

    /** Two views of one host-current buffer that overlap must copy as if through a temporary buffer. */
    @Test
    void ndarrayCopyBetweenOverlappingViewsOfAHostCurrentBase() {
        run(() -> {
            assertOverlappingViewCopy(false, true);
            assertOverlappingViewCopy(false, false);
        });
    }

    /** The same for a device-current buffer, whose copy runs on the device within one allocation. */
    @Test
    void ndarrayCopyBetweenOverlappingViewsOfADeviceCurrentBase() {
        run(() -> {
            assertOverlappingViewCopy(true, true);
            assertOverlappingViewCopy(true, false);
        });
    }

    @Test
    void ndarrayP2pCopyAcrossDevices() {
        requireTwoDevices();
        run(() -> {
            int[] devices = VulkanTestDevices.deviceIds(ops);
            for (int s : devices) {
                for (int t : devices) {
                    if (s == t) {
                        continue;
                    }
                    String pair = "device " + s + " to device " + t;
                    float[] expected = iota(256, 100 * s + 10 * t);
                    INDArray source = onDevice(s, () -> {
                        INDArray array = hostCurrent(filled(256, -7), 16, 16);
                        makeDeviceCurrent(array, expected);
                        return array;
                    });
                    INDArray target = onDevice(t, () -> hostCurrent(filled(256, -1), 16, 16));
                    assertEquals(s, ops.dbDeviceId(source.data().opaqueBuffer()), "the source's device");
                    assertEquals(t, ops.dbDeviceId(target.data().opaqueBuffer()), "the target's device");

                    transferred(copyArray(source, target, s, t, P2P_COPY, false, NO_SCOPE));
                    assertCurrentDevice(callerDevice);
                    assertArrayEquals(expected, values(target), pair);
                    assertArrayEquals(expected, values(source), "the source changed, " + pair);
                }
            }
        });
    }

    /** Copying from another device's array must first wait for work queued on that device's launch stream. */
    @Test
    void ndarrayCopyFromAnotherDeviceWaitsForQueuedWork() {
        requireTwoDevices();
        run(() -> {
            int length = 1024;
            INDArray target = hostCurrent(filled(length, -1), length);
            INDArray source = onDevice(peerDevice, () -> {
                INDArray array = hostCurrent(filled(length, -7), length);
                makeDeviceCurrent(array, filled(length, 1));
                Pointer stream = ops.lcExecutionStream(ops.defaultLaunchContext());
                holdBack(peerDevice, stream);
                assertEquals(1, ops.memsetAsync(ops.dbSpecialBuffer(array.data().opaqueBuffer()), 0, bytes(length),
                        0, stream), ops::lastErrorMessage);
                return array;
            });
            assertEquals(peerDevice, ops.dbDeviceId(source.data().opaqueBuffer()));

            transferred(copyArray(source, target, peerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE));
            assertArrayEquals(filled(length, 0), values(target));
        });
    }

    @Test
    void copyBufferFromSourceWithoutStorageThrows() {
        run(() -> {
            // 32 bytes long, with neither a host nor a device allocation.
            OpaqueDataBuffer source = externalBuffer(0, null);
            ops.dbSetPrimaryBuffer(source, null, 8);
            assertEquals(8, ops.dbBufferLength(source));
            assertTrue(isNull(ops.dbPrimaryBuffer(source)) && isNull(ops.dbSpecialBuffer(source)));
            OpaqueDataBuffer target = dataBuffer(8, false);

            assertNativeThrows("the source has no buffers", () -> ops.dbCopyBufferFrom(target, source, 0, 0, 0));
        });
    }

    @Test
    void copyBufferFromEmptySourceIsANoOp() {
        run(() -> {
            OpaqueDataBuffer source = externalBuffer(0, null);
            assertEquals(0, ops.dbBufferLength(source));
            OpaqueDataBuffer target = dataBuffer(8, false);

            assertDoesNotThrow(() -> ops.dbCopyBufferFrom(target, source, 0, 0, 0));
            assertNoNativeError();
        });
    }

    @Test
    void copyBufferFromClosedSourceIsANoOp() {
        run(() -> {
            OpaqueDataBuffer source = dataBuffer(8, false);
            ops.dbClose(source);
            OpaqueDataBuffer target = dataBuffer(8, false);

            assertDoesNotThrow(() -> ops.dbCopyBufferFrom(target, source, 0, 0, 0));
            assertNoNativeError();
        });
    }

    /** The source's device counter claims the newer copy, but only its host side exists. */
    @Test
    void copyBufferFromHostOnlySource() {
        run(() -> {
            float[] expected = iota(8, 1);
            OpaqueDataBuffer source = externalBuffer(8, hostBuffer(expected));
            ops.dbTickDeviceWrite(source);
            assertTrue(isNull(ops.dbSpecialBuffer(source)));
            OpaqueDataBuffer target = dataBuffer(8, false);
            assertFalse(isNull(ops.dbSpecialBuffer(target)));

            assertDoesNotThrow(() -> ops.dbCopyBufferFrom(target, source, 0, 0, 0));
            assertNoNativeError();
            int device = ops.dbDeviceId(target);
            ok(control(DEVICE_SYNCHRONIZE, 0, device, -1));
            assertArrayEquals(expected, readDevice(device, ops.dbSpecialBuffer(target), 8));
        });
    }

    /** A host-current buffer copied into itself at an overlapping offset copies as if through a temporary buffer. */
    @Test
    void copyBufferFromOverlappingRangeOfAHostCurrentBuffer() {
        run(() -> {
            OpaqueDataBuffer buffer = dataBuffer(16, true);
            FloatPointer host = new FloatPointer(ops.dbPrimaryBuffer(buffer)).capacity(16);
            for (boolean upward : new boolean[] {true, false}) {
                host.put(iota(16, 0));
                ops.dbTickHostWrite(buffer);
                assertEquals(-1, ops.dbLocality(buffer));

                ops.dbCopyBufferFrom(buffer, buffer, bytes(8), upward ? 4 : 0, upward ? 0 : 4);
                assertNoNativeError();
                ops.dbSyncToPrimary(buffer);
                assertArrayEquals(shiftedByFour(upward), read(host, 16),
                        upward ? "copy to a higher offset" : "copy to a lower offset");
            }
        });
    }

    /** The same for a device-current buffer, whose copy runs on the device within one allocation. */
    @Test
    void copyBufferFromOverlappingRangeOfADeviceCurrentBuffer() {
        run(() -> {
            OpaqueDataBuffer buffer = dataBuffer(16, false);
            Pointer special = ops.dbSpecialBuffer(buffer);
            assertFalse(isNull(special), "no device buffer");
            int device = ops.dbDeviceId(buffer);
            for (boolean upward : new boolean[] {true, false}) {
                writeDevice(device, special, iota(16, 0));
                ops.dbTickDeviceWrite(buffer);

                ops.dbCopyBufferFrom(buffer, buffer, bytes(8), upward ? 4 : 0, upward ? 0 : 4);
                assertNoNativeError();
                ok(control(DEVICE_SYNCHRONIZE, 0, device, -1));
                assertArrayEquals(shiftedByFour(upward), readDevice(device, special, 16),
                        upward ? "copy to a higher offset" : "copy to a lower offset");
            }
        });
    }

    /** A device-current buffer copied into a buffer on any other device. */
    @Test
    void copyBufferFromAnotherDevice() {
        requireTwoDevices();
        run(() -> {
            int[] devices = VulkanTestDevices.deviceIds(ops);
            for (int s : devices) {
                for (int t : devices) {
                    if (s == t) {
                        continue;
                    }
                    float[] expected = iota(16, 100 * s + 10 * t);
                    OpaqueDataBuffer source = onDevice(s, () -> dataBuffer(16, false));
                    OpaqueDataBuffer target = onDevice(t, () -> dataBuffer(16, false));
                    assertEquals(s, ops.dbDeviceId(source), "the source's device");
                    assertEquals(t, ops.dbDeviceId(target), "the target's device");
                    writeDevice(s, ops.dbSpecialBuffer(source), expected);
                    ops.dbTickDeviceWrite(source);

                    ops.dbCopyBufferFrom(target, source, 0, 0, 0);
                    assertNoNativeError();
                    ok(control(DEVICE_SYNCHRONIZE, 0, t, -1));
                    assertArrayEquals(expected, readDevice(t, ops.dbSpecialBuffer(target), 16),
                            "device " + s + " to device " + t);
                }
            }
        });
    }

    @Test
    void transferStats() {
        run(() -> {
            ok(control(RESET_STATS, 0));
            int length = 1024;
            long bytes = bytes(length);
            FloatPointer host = pinned(iota(length, 0));
            Pointer device = allocate(POOL, callerDevice, bytes);
            for (int i = 0; i < 10; i++) {
                transferred(transfer(host, device, bytes, -1, callerDevice, TRANSFER, NO_SCOPE));
                transferred(transfer(device, host, bytes, callerDevice, -1, TRANSFER, NO_SCOPE));
            }

            Call stats = ok(control(STATS, 0));
            assertEquals(20.0, stats.slots[TOTAL], "total");
            assertEquals(20.0, stats.slots[SUCCESSFUL], "successful");
            assertEquals(0.0, stats.slots[FAILURES], "failed");
            assertEquals(20.0 * bytes, stats.slots[BYTES], "bytes");
            assertEquals(10.0, stats.slots[TRANSFERS_HOST_TO_DEVICE], "host to device");
            assertEquals(10.0, stats.slots[TRANSFERS_DEVICE_TO_HOST], "device to host");
            assertTrue(stats.slots[AVERAGE_BANDWIDTH] > 0, "average bandwidth");
            assertTrue(stats.slots[PEAK_BANDWIDTH] >= stats.slots[AVERAGE_BANDWIDTH], "peak bandwidth");

            ok(control(RESET_STATS, 0));
            assertEquals(0.0, ok(control(STATS, 0)).slots[TOTAL], "total after resetStats");
        });
    }

    @Test
    void bandwidthTrackingCanBeDisabled() {
        run(() -> {
            ok(control(BANDWIDTH_TRACKING, 0));
            try {
                ok(control(RESET_STATS, 0));
                int length = 64 * 1024;
                long bytes = bytes(length);
                FloatPointer host = hostBuffer(iota(length, 0));
                Pointer device = allocate(POOL, callerDevice, bytes);

                Call upload = transferred(transfer(host, device, bytes, -1, callerDevice, TRANSFER, NO_SCOPE));
                assertTrue(upload.durationMs() > 0, "durationMs " + upload.durationMs());
                assertEquals(0.0, upload.bandwidth(), "bandwidth");

                Call stats = ok(control(STATS, 0));
                assertEquals(1.0, stats.slots[SUCCESSFUL], "successful");
                assertEquals((double) bytes, stats.slots[BYTES], "bytes");
                assertEquals(0.0, stats.slots[TIME_MS], "time");
                assertEquals(0.0, stats.slots[AVERAGE_BANDWIDTH], "average bandwidth");
                assertEquals(0.0, stats.slots[PEAK_BANDWIDTH], "peak bandwidth");
            } finally {
                control(BANDWIDTH_TRACKING, 1);
            }
        });
    }

    @Test
    void benchmarkBandwidth() {
        run(() -> {
            long size = 64L << 20;
            assertBenchmarkRecorded(size, -1, callerDevice, "host to device " + callerDevice);
            assertBenchmarkRecorded(size, callerDevice, -1, "device " + callerDevice + " to host");
            assertBenchmarkRecorded(size, callerDevice, callerDevice, "within device " + callerDevice);
            if (peerDevice >= 0) {
                assertBenchmarkRecorded(size, callerDevice, peerDevice,
                        "device " + callerDevice + " to device " + peerDevice);
            }
            assertEquals(0.0, ok(control(BENCHMARK_BANDWIDTH, 1L << 20, 1000, 1001)).slots[0],
                    "a benchmark between devices that do not exist");
            assertEquals(0.0, ok(control(P2P_BANDWIDTH, 0, 1000, 1001)).slots[0], "a pair never benchmarked");
        });
    }

    /** The estimate uses fixed link speeds: 12 GB/s to or from a device, 25 or 6 GB/s between devices, else 10. */
    @Test
    void estimateTransferTime() {
        run(() -> {
            long size = 1L << 30;
            double gigabytes = size / 1e9;
            assertEquals(gigabytes / 12 * 1000, ok(control(ESTIMATE_TRANSFER_TIME, size, -1, callerDevice)).slots[0], 1e-9,
                    "host to device");
            assertEquals(gigabytes / 12 * 1000, ok(control(ESTIMATE_TRANSFER_TIME, size, callerDevice, -1)).slots[0], 1e-9,
                    "device to host");
            assertEquals(gigabytes / 10 * 1000, ok(control(ESTIMATE_TRANSFER_TIME, size, -1, -1)).slots[0], 1e-9,
                    "host to host");
            int[][] pairs = {{callerDevice, callerDevice}, {callerDevice, foreignDevice}};
            for (int[] pair : pairs) {
                boolean direct = ok(control(IS_P2P_AVAILABLE, 0, pair[0], pair[1])).slots[0] != 0;
                assertEquals(gigabytes / (direct ? 25 : 6) * 1000,
                        ok(control(ESTIMATE_TRANSFER_TIME, size, pair[0], pair[1])).slots[0], 1e-9,
                        "devices " + Arrays.toString(pair));
            }
        });
    }

    @Test
    void currentDevice() {
        run(() -> {
            assertCurrentDevice(callerDevice);
            if (peerDevice >= 0) {
                useDevice(peerDevice);
                assertCurrentDevice(peerDevice);
                useDevice(callerDevice);
                assertCurrentDevice(callerDevice);
            }
        });
    }

    @Test
    void synchronization() {
        run(() -> {
            // -1 names the host.
            ok(control(SYNCHRONIZE_DEVICE, 0, -1, -1));
            ok(control(DEVICE_SYNCHRONIZE, 0, -1, -1));
            for (int device : VulkanTestDevices.deviceIds(ops)) {
                ok(control(SYNCHRONIZE_DEVICE, 0, device, -1));
                ok(control(DEVICE_SYNCHRONIZE, 0, device, -1));
            }
            ok(control(SYNCHRONIZE_ALL, 0));
            ok(control(WAIT_ALL, 0));
        });
    }

    /** Allocating and freeing on another device must leave the caller's device current. */
    @Test
    void deviceMemoryOnAnotherDevice() {
        requireTwoDevices();
        run(() -> {
            Allocation memory = allocation(POOL, peerDevice, 4096);
            assertCurrentDevice(callerDevice);
            Call attributes = ok(control(POINTER_ATTRIBUTES, memory.pointer.address()));
            assertEquals(DEVICE_MEMORY, (int) attributes.slots[0], "memory type");
            assertEquals(peerDevice, (int) attributes.slots[1], "device");

            memory.live = false;
            ops.dtmRelease(POOL, peerDevice, memory.pointer);
            assertCurrentDevice(callerDevice);
        });
    }

    /**
     * memcpySync and memcpyAsync read or write a copy's host side through its pointer, and Vulkan device memory with
     * no host mapping is only a registry token. Naming such memory as the host side must be refused, never reported
     * as copied; device memory with a host mapping is real memory and may be copied through. One-byte copies keep any
     * write through a token inside the token's own byte.
     */
    @Test
    void memcpyNeverCopiesThroughADeviceToken() {
        run(() -> forEachDevice(device -> {
            byte deviceValue = 0x11;
            byte otherValue = 0x22;
            byte hostValue = 0x33;
            Pointer memory = allocate(RAW, device, 1);
            Pointer other = allocate(RAW, device, 1);
            BytePointer host = new BytePointer(1);
            cleanups.push(host::deallocate);
            Runnable reset = () -> {
                writeDeviceByte(device, memory, deviceValue);
                writeDeviceByte(device, other, otherValue);
                host.put(0, hostValue);
            };
            for (boolean sync : new boolean[] {true, false}) {
                String call = (sync ? "memcpySync" : "memcpyAsync") + " on device " + device;

                reset.run();
                String error = oneByteMemcpy(device, sync, memory, host, 0);
                assertCopiedOrRefused(call + ", host to host into device memory", error,
                        "H2H endpoints must be host memory", readDeviceByte(device, memory), hostValue, deviceValue);

                reset.run();
                error = oneByteMemcpy(device, sync, host, memory, 0);
                assertCopiedOrRefused(call + ", host to host from device memory", error,
                        "H2H endpoints must be host memory", host.get(0), deviceValue, hostValue);

                reset.run();
                error = oneByteMemcpy(device, sync, other, memory, 1);
                assertCopiedOrRefused(call + ", host to device from device memory", error,
                        "H2D source is a device-local allocation", readDeviceByte(device, other), deviceValue,
                        otherValue);

                reset.run();
                error = oneByteMemcpy(device, sync, memory, other, 2);
                assertCopiedOrRefused(call + ", device to host into device memory", error,
                        "D2H destination is a device-local allocation", readDeviceByte(device, memory), otherValue,
                        deviceValue);
            }
        }));
    }

    /**
     * memcpyConstantAsync always copies into the constant space. Flags 2 would make the constant space the host side
     * of a device-to-host copy, so it is refused; a flags 1 source is read as host memory, so device memory with no
     * host mapping is refused too. The constant space's first byte is put back afterwards, whatever happened.
     */
    @Test
    void memcpyConstantAsyncOnlyCopiesIntoTheConstantSpace() {
        run(() -> forEachDevice(device -> {
            Pointer constant = ops.getConstantSpace();
            assertFalse(isNull(constant), "no constant space on device " + device);
            byte original = readDeviceByte(device, constant);
            cleanups.push(() -> writeDeviceByte(device, constant, original));
            byte value = original == 0x11 ? (byte) 0x12 : (byte) 0x11;
            Pointer memory = allocate(RAW, device, 1);
            writeDeviceByte(device, memory, value);
            Pointer stream = ops.lcExecutionStream(ops.defaultLaunchContext());
            assertFalse(isNull(stream), "the launch context has no execution stream");

            int returned = ops.memcpyConstantAsync(0, memory, 1, 2, stream);
            ok(control(DEVICE_SYNCHRONIZE, 0, device, -1));
            assertEquals(0, returned, "flags 2 on device " + device);
            assertEquals(original, readDeviceByte(device, constant), "flags 2 wrote the constant space");

            returned = ops.memcpyConstantAsync(0, memory, 1, 1, stream);
            ok(control(DEVICE_SYNCHRONIZE, 0, device, -1));
            assertEquals(returned == 1 ? value : original, readDeviceByte(device, constant),
                    "flags 1 from device memory on device " + device + " returned " + returned);
        }));
    }

    /**
     * MemoryManager.memset zeroes exactly the array it is given. Rows of a C-order matrix are views of its buffer,
     * row 1 starting eight elements in, and a Vulkan device-local allocation is addressed through a registry token,
     * so a row must never be zeroed through the token plus an offset. A whole matrix covers its buffer, whose newest
     * copy is on the host after creation and on the device after an op; adding to the matrix afterwards runs on its
     * device copy, so the zeroes must be there as well as on the host.
     */
    @Test
    void memsetZeroesExactlyItsArrayOnEveryDevice() {
        run(() -> forEachDevice(device -> {
            float[] values = new float[32];
            for (int i = 0; i < values.length; i++) {
                values[i] = i + 1;
            }
            for (int row = 0; row < 2; row++) {
                INDArray matrix = Nd4j.create(values, new long[] {4, 8}, 'c');
                INDArray view = matrix.getRow(row);
                assertTrue(view.isView());
                assertEquals(8L * row, view.offset());
                Nd4j.getMemoryManager().memset(view);

                int zeroed = row;
                assertMatrix(matrix, (i, j) -> i == zeroed ? 0 : 1 + 8 * i + j,
                        "after memset of row " + row + " on device " + device);
            }
            for (boolean deviceNewer : new boolean[] {false, true}) {
                INDArray matrix = Nd4j.create(values, new long[] {4, 8}, 'c');
                if (deviceNewer) {
                    matrix.addi(1);
                }
                assertFalse(matrix.isView());
                String what = "memset of a whole matrix whose newest copy was on the "
                        + (deviceNewer ? "device" : "host") + ", on device " + device;
                Nd4j.getMemoryManager().memset(matrix);
                assertMatrix(matrix, (i, j) -> 0, "after " + what);
                matrix.addi(2);
                assertMatrix(matrix, (i, j) -> 2, "adding 2 after " + what);
            }
        }));
    }

    /** Copies {@code length} floats from device {@code source} to device {@code target} and checks both sides. */
    private void assertCopiedAcross(int source, int target, int length, long bytes) {
        String pair = "device " + source + " to device " + target;
        float[] expected = iota(length, 100 * source + 10 * target);
        Pointer from = allocate(POOL, source, bytes);
        Pointer to = allocate(POOL, target, bytes);
        writeDevice(source, from, expected);
        writeDevice(target, to, filled(length, -1));

        transferred(transfer(from, to, bytes, source, target, TRANSFER, NO_SCOPE));
        assertCurrentDevice(callerDevice);
        assertArrayEquals(expected, readDevice(target, to, length), pair);
        assertArrayEquals(expected, readDevice(source, from, length), "the source changed, " + pair);
    }

    /**
     * Copies the low half-overlapping view of a 16-element vector onto the high one ({@code upward}) or back, with the
     * vector's host or device side current, and checks the whole vector.
     */
    private void assertOverlappingViewCopy(boolean deviceCurrent, boolean upward) {
        INDArray base = hostCurrent(deviceCurrent ? filled(16, -7) : iota(16, 0), 16);
        if (deviceCurrent) {
            makeDeviceCurrent(base, iota(16, 0));
        }
        INDArray low = base.get(NDArrayIndex.interval(0, 8));
        INDArray high = base.get(NDArrayIndex.interval(4, 12));
        assertEquals(4, high.offset());
        assertEquals(deviceCurrent ? 1 : -1, ops.dbLocality(base.data().opaqueBuffer()), "the current side");

        if (upward) {
            transferred(copyArray(low, high, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE));
        } else {
            transferred(copyArray(high, low, callerDevice, callerDevice, COPY_TO_DEVICE, false, NO_SCOPE));
        }
        assertArrayEquals(shiftedByFour(upward), values(base),
                (deviceCurrent ? "device" : "host") + "-current copy to a " + (upward ? "higher" : "lower") + " offset");
    }

    /** 0..15 after its first 8 elements were copied 4 elements up ({@code upward}) or its elements 4..11 down to 0. */
    private static float[] shiftedByFour(boolean upward) {
        float[] expected = iota(16, 0);
        if (upward) {
            System.arraycopy(iota(16, 0), 0, expected, 4, 8);
        } else {
            System.arraycopy(iota(16, 0), 4, expected, 0, 8);
        }
        return expected;
    }

    /** A benchmark must measure a positive bandwidth and record it as the pair's getP2PBandwidth. */
    private void assertBenchmarkRecorded(long size, int source, int target, String pair) {
        double measured = ok(control(BENCHMARK_BANDWIDTH, size, source, target)).slots[0];
        assertTrue(measured > 0, pair);
        assertEquals(measured, ok(control(P2P_BANDWIDTH, 0, source, target)).slots[0], pair + " recorded");
    }

    /**
     * Runs {@code body} on one thread under a timeout with the device under test current, then releases what it
     * allocated and leaves the device under test current.
     */
    private void run(Executable body) {
        assertTimeoutPreemptively(NATIVE_CALL_TIMEOUT, () -> {
            Throwable failure = null;
            try {
                useDevice(callerDevice);
                ok(control(DEVICE_MANAGER_INITIALIZE, 0));
                ok(control(INITIALIZE, 0));
                body.execute();
            } catch (Throwable t) {
                failure = t;
            }
            while (!cleanups.isEmpty()) {
                try {
                    cleanups.pop().run();
                } catch (Throwable t) {
                    if (failure == null) {
                        failure = t;
                    } else {
                        failure.addSuppressed(t);
                    }
                }
            }
            clearLastErrorOnEveryDevice();
            useDevice(callerDevice);
            if (failure != null) {
                throw failure;
            }
        });
    }

    private Call transfer(Pointer source, Pointer target, long bytes, int sourceDevice, int targetDevice,
                          int operation, int scope) {
        double[] slots = new double[16];
        String error = ops.dtmTransfer(source, target, bytes, sourceDevice, targetDevice, operation, scope, slots);
        return new Call(error, slots);
    }

    private Call copyArray(INDArray source, INDArray target, int sourceDevice, int targetDevice, int operation,
                           boolean async, int scope) {
        double[] slots = new double[16];
        try (OpaqueNDArray from = OpaqueNDArray.fromINDArrayUncached(source);
             OpaqueNDArray to = OpaqueNDArray.fromINDArrayUncached(target)) {
            String error = ops.dtmCopyArray(from, to, sourceDevice, targetDevice, operation, async, scope, slots);
            return new Call(error, slots);
        }
    }

    /** A dtmControl operation that reads neither device argument; both are passed as -1. */
    private Call control(int operation, long idOrBytes) {
        return control(operation, idOrBytes, -1, -1, NO_SCOPE);
    }

    private Call control(int operation, long idOrBytes, int device, int otherDevice) {
        return control(operation, idOrBytes, device, otherDevice, NO_SCOPE);
    }

    private Call control(int operation, long idOrBytes, int device, int otherDevice, int scope) {
        double[] slots = new double[16];
        return new Call(ops.dtmControl(operation, idOrBytes, device, otherDevice, scope, slots), slots);
    }

    /** The hook call must not have failed. */
    private static Call ok(Call call) {
        assertTrue(call.error.isEmpty(), () -> "unexpected failure: " + call.error);
        return call;
    }

    /** The transfer or copy must have succeeded. */
    private static Call transferred(Call call) {
        ok(call);
        assertEquals(1.0, call.slots[SUCCESS], "success");
        return call;
    }

    /** The hook call must have failed with a message containing {@code expected}. */
    private static Call failed(Call call, String expected) {
        assertTrue(call.error.contains(expected),
                () -> "expected a failure containing \"" + expected + "\", got \"" + call.error + "\"");
        return call;
    }

    /** A native exception surfaces as a RuntimeException and also leaves the native error state set. */
    private void assertNativeThrows(String expected, Executable call) {
        RuntimeException e = assertThrows(RuntimeException.class, call);
        clearLastErrorOnEveryDevice();
        assertTrue(String.valueOf(e.getMessage()).contains(expected),
                "expected an exception containing \"" + expected + "\", got: " + e.getMessage());
    }

    /** Releasing {@code allocation} as {@code kind} on {@code device} must be refused and leave it allocated. */
    private void assertReleaseRefused(int kind, int device, Allocation allocation, String expected) {
        try {
            ops.dtmRelease(kind, device, allocation.pointer);
        } catch (RuntimeException e) {
            clearLastErrorOnEveryDevice();
            assertTrue(String.valueOf(e.getMessage()).contains(expected),
                    "expected a refusal containing \"" + expected + "\", got: " + e.getMessage());
            return;
        }
        allocation.live = false;
        fail("releasing a kind " + allocation.kind + " allocation as kind " + kind + " on device " + device
                + " succeeded");
    }

    private void assertNoNativeError() {
        assertEquals(0, ops.lastErrorCode(), ops.lastErrorMessage());
    }

    private void requireTwoDevices() {
        assumeTrue(peerDevice >= 0, () -> "Needs a second Vulkan device besides device " + callerDevice);
    }

    /** Runs {@code body} once per enumerated device with that device current, then restores the caller's device. */
    private void forEachDevice(IntConsumer body) {
        int previous = ops.getDevice();
        for (int device : VulkanTestDevices.deviceIds(ops)) {
            useDevice(device);
            try {
                body.accept(device);
            } finally {
                useDevice(previous);
            }
        }
    }

    /** What {@code body} returns with {@code device} current; the caller's device is current again afterwards. */
    private <T> T onDevice(int device, Supplier<T> body) {
        int current = ops.getDevice();
        useDevice(device);
        try {
            return body.get();
        } finally {
            useDevice(current);
        }
    }

    /** Moves both ND4J's thread affinity and the native current device. */
    private void useDevice(int device) {
        Nd4j.getAffinityManager().setDeviceForCurrentThread(device);
        assertEquals(1, ops.setDevice(device), () -> "setDevice(" + device + "): " + ops.lastErrorMessage());
    }

    private void assertCurrentDevice(int expected) {
        Call current = ok(control(CURRENT_DEVICE, 0));
        assertEquals(expected, (int) current.slots[0], "VulkanDeviceManager::currentDeviceId");
        assertEquals(expected, (int) current.slots[1], "AffinityManager::currentDeviceId");
    }

    private void clearLastErrorOnEveryDevice() {
        int previous = ops.getDevice();
        try {
            for (int device : VulkanTestDevices.deviceIds(ops)) {
                ops.setDevice(device);
                ops.clearLastError();
            }
        } finally {
            ops.setDevice(previous);
        }
    }

    /** dtmAllocate memory, released after the test unless the test released it. */
    private Allocation allocation(int kind, int device, long bytes) {
        Pointer pointer = ops.dtmAllocate(kind, device, bytes);
        assertFalse(isNull(pointer), "dtmAllocate(" + kind + ", " + device + ", " + bytes + ") returned null");
        Allocation allocation = new Allocation(kind, device, pointer);
        cleanups.push(() -> {
            if (allocation.live) {
                allocation.live = false;
                ops.dtmRelease(kind, device, pointer);
            }
        });
        return allocation;
    }

    private Pointer allocate(int kind, int device, long bytes) {
        return allocation(kind, device, bytes).pointer;
    }

    /** Pinned host memory of the current device holding {@code values}. */
    private FloatPointer pinned(float[] values) {
        FloatPointer pointer =
                new FloatPointer(allocate(PINNED, ops.getDevice(), bytes(values.length))).capacity(values.length);
        pointer.put(values);
        return pointer;
    }

    /** Pageable host memory holding {@code values}. */
    private FloatPointer hostBuffer(float[] values) {
        FloatPointer pointer = new FloatPointer(values.length);
        pointer.put(values);
        cleanups.push(pointer::deallocate);
        return pointer;
    }

    /** The address {@code elements} floats into {@code base}, as a byte pointer so its position counts bytes. */
    private static Pointer interior(FloatPointer base, int elements) {
        return new BytePointer(base).position(bytes(elements));
    }

    /** Copies {@code values} into memory on {@code device} with the hooks' raw pool copy. */
    private void writeDevice(int device, Pointer target, float[] values) {
        ok(transfer(hostBuffer(values), target, bytes(values.length), device, device, RAW_COPY, NO_SCOPE));
    }

    /** Reads memory on {@code device} with the hooks' raw pool copy. */
    private float[] readDevice(int device, Pointer source, int length) {
        FloatPointer host = hostBuffer(new float[length]);
        ok(transfer(source, host, bytes(length), device, device, RAW_COPY, NO_SCOPE));
        return read(host, length);
    }

    /** Writes the first byte of memory on {@code device} with the hooks' raw pool copy. */
    private void writeDeviceByte(int device, Pointer target, byte value) {
        BytePointer host = new BytePointer(1);
        try {
            host.put(0, value);
            ok(transfer(host, target, 1, device, device, RAW_COPY, NO_SCOPE));
        } finally {
            host.deallocate();
        }
    }

    /** Reads the first byte of memory on {@code device} with the hooks' raw pool copy. */
    private byte readDeviceByte(int device, Pointer source) {
        BytePointer host = new BytePointer(1);
        try {
            ok(transfer(source, host, 1, device, device, RAW_COPY, NO_SCOPE));
            return host.get(0);
        } finally {
            host.deallocate();
        }
    }

    /**
     * A one-byte memcpySync or memcpyAsync with no stream, waited for on {@code device}. Returns its error, or
     * {@code ""} when it reported success.
     */
    private String oneByteMemcpy(int device, boolean sync, Pointer target, Pointer source, int flags) {
        int returned = sync ? ops.memcpySync(target, source, 1, flags, null)
                : ops.memcpyAsync(target, source, 1, flags, null);
        String error = returned == 1 ? "" : "returned " + returned + ": " + ops.lastErrorMessage();
        clearLastErrorOnEveryDevice();
        ok(control(DEVICE_SYNCHRONIZE, 0, device, -1));
        return error;
    }

    /** Checks every element of {@code matrix}, row by row, against {@code expected} of its row and column. */
    private static void assertMatrix(INDArray matrix, IntBinaryOperator expected, String what) {
        float[][] actual = matrix.toFloatMatrix();
        for (int i = 0; i < actual.length; i++) {
            float[] row = new float[actual[i].length];
            for (int j = 0; j < row.length; j++) {
                row[j] = expected.applyAsInt(i, j);
            }
            int index = i;
            assertArrayEquals(row, actual[i], () -> "row " + index + " " + what + ", matrix " + Arrays.deepToString(actual));
        }
    }

    /**
     * A one-byte copy into a byte that held {@code before} either reported success and wrote {@code copied}, or failed
     * for {@code reason} and left {@code before}; {@code actual} is the byte afterwards.
     */
    private static void assertCopiedOrRefused(String what, String error, String reason, byte actual, byte copied,
                                              byte before) {
        if (error.isEmpty()) {
            assertEquals(copied, actual, what + " reported a copy that did not happen");
        } else {
            assertTrue(error.contains(reason),
                    what + ": expected a refusal naming \"" + reason + "\", got: " + error);
            assertEquals(before, actual, what + " was refused but wrote its destination");
        }
    }

    /** Queues fills of a scratch buffer on {@code stream}, a launch stream of {@code device}, so later work waits. */
    private void holdBack(int device, Pointer stream) {
        assertFalse(isNull(stream), "the launch context has no execution stream");
        Pointer scratch = allocate(RAW, device, HOLD_BACK_BYTES);
        for (int i = 0; i < HOLD_BACK_FILLS; i++) {
            assertEquals(1, ops.memsetAsync(scratch, i, HOLD_BACK_BYTES, 0, stream), ops::lastErrorMessage);
        }
    }

    /** A float buffer of {@code length} elements on the current device; only its device side unless {@code both}. */
    private OpaqueDataBuffer dataBuffer(long length, boolean both) {
        OpaqueDataBuffer buffer = ops.allocateDataBuffer(length, DataType.FLOAT.toInt(), both);
        assertNotNull(buffer, ops.lastErrorMessage());
        cleanups.push(() -> ops.deleteDataBuffer(buffer));
        return buffer;
    }

    /** A non-owning float buffer over {@code primary}; a zero-length shell when it is null. */
    private OpaqueDataBuffer externalBuffer(long length, Pointer primary) {
        OpaqueDataBuffer buffer = ops.dbCreateExternalDataBuffer(length, DataType.FLOAT.toInt(), primary, null);
        assertNotNull(buffer, ops.lastErrorMessage());
        cleanups.push(() -> ops.deleteDataBuffer(buffer));
        return buffer;
    }

    /** A float array on the current device holding {@code values}, whose host side is its only current copy. */
    private INDArray hostCurrent(float[] values, long... shape) {
        return hostCurrent('c', values, shape);
    }

    /** A float array of element order {@code order} storing {@code values}, whose host side is its only current copy. */
    private INDArray hostCurrent(char order, float[] values, long... shape) {
        INDArray array = Nd4j.create(values, shape, order);
        assertEquals(order, array.ordering());
        assertArrayEquals(values, values(array));
        OpaqueDataBuffer buffer = array.data().opaqueBuffer();
        ops.dbTickHostWrite(buffer);
        assertEquals(-1, ops.dbLocality(buffer));
        return array;
    }

    /**
     * Writes {@code values} straight into the array's device memory and marks the device side as the only current
     * copy, leaving the host side stale.
     */
    private void makeDeviceCurrent(INDArray array, float[] values) {
        assertEquals(0, array.offset());
        assertEquals(values.length, array.length());
        OpaqueDataBuffer buffer = array.data().opaqueBuffer();
        int current = ops.getDevice();
        int owner = ops.dbDeviceId(buffer);
        useDevice(owner);
        try {
            ops.dbSyncToSpecial(buffer);
            ok(control(DEVICE_SYNCHRONIZE, 0, owner, -1));
            Pointer special = ops.dbSpecialBuffer(buffer);
            assertFalse(isNull(special), "no device buffer after dbSyncToSpecial");
            writeDevice(owner, special, values);
            ops.dbTickDeviceWrite(buffer);
        } finally {
            useDevice(current);
        }
        assertEquals(1, ops.dbLocality(buffer));
    }

    /** The array's elements, read from its host side after syncing it there on the array's device. */
    private float[] values(INDArray array) {
        OpaqueDataBuffer buffer = array.data().opaqueBuffer();
        int current = ops.getDevice();
        useDevice(ops.dbDeviceId(buffer));
        try {
            ops.dbSyncToPrimary(buffer);
        } finally {
            useDevice(current);
        }
        float[] values = new float[(int) array.length()];
        new FloatPointer(ops.dbPrimaryBuffer(buffer)).position(array.offset()).get(values);
        return values;
    }

    private static float[] read(FloatPointer pointer, int length) {
        float[] values = new float[length];
        pointer.get(values);
        return values;
    }

    private static boolean isNull(Pointer pointer) {
        return pointer == null || pointer.isNull();
    }

    private static long bytes(int length) {
        return (long) length * Float.BYTES;
    }

    private static float[] iota(int length, float start) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = start + i;
        }
        return values;
    }

    private static float[] filled(int length, float value) {
        float[] values = new float[length];
        Arrays.fill(values, value);
        return values;
    }
}
