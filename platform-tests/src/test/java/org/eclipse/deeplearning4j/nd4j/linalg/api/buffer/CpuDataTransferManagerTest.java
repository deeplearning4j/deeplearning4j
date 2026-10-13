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
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The CPU build's DataTransferManager, driven through the {@code dtm*} NativeOps test hooks. All CPU memory is host
 * memory: device ids only choose the direction a transfer is counted under, P2P transfers fail, and there is no
 * device memory, stream capture or queued work. Also covers the CPU {@code DataBuffer::copyBufferFrom} source edge
 * cases.
 */
@Isolated("Resets and reads the process-wide DataTransferManager statistics")
public class CpuDataTransferManagerTest {
    // dtmTransfer operations.
    private static final int TRANSFER = 0;
    private static final int P2P_TRANSFER = 2;
    private static final int P2P_TRANSFER_ASYNC = 3;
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
    private static final String NO_GPU = "P2P transfers need a GPU backend";
    private static final String NO_STREAM_CAPTURE = "scope 1 is a CUDA stream capture, which the CPU backend does not have";

    private NativeOps ops;
    // Run in reverse order after each test.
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

    @BeforeEach
    void setUp() {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.NATIVE_CPU, "Needs the CPU backend");
        ops = Nd4j.getNativeOps();
        ok(control(DEVICE_MANAGER_INITIALIZE, 0, 0, 0));
        ok(control(INITIALIZE, 0, 0, 0));
    }

    @AfterEach
    void tearDown() {
        if (ops == null) {
            return;
        }
        RuntimeException failure = null;
        while (!cleanups.isEmpty()) {
            try {
                cleanups.pop().run();
            } catch (RuntimeException e) {
                if (failure == null) {
                    failure = e;
                } else {
                    failure.addSuppressed(e);
                }
            }
        }
        ops.clearLastError();
        if (failure != null) {
            throw failure;
        }
    }

    @Test
    void transferManagerSingleton() {
        double first = ok(control(MANAGER_ADDRESS, 0, 0, 0)).slots[0];
        assertNotEquals(0.0, first);
        assertEquals(first, ok(control(MANAGER_ADDRESS, 0, 0, 0)).slots[0]);
    }

    @Test
    void transferManagerInitialization() {
        Call initialized = ok(control(INITIALIZE, 0, 0, 0));
        assertEquals(1.0, initialized.slots[0], "initialize");
        assertEquals(1.0, initialized.slots[1], "default enableP2P");
        assertEquals(1.0, initialized.slots[2], "default async");
        assertEquals(1.0, ok(control(IS_INITIALIZED, 0, 0, 0)).slots[0], "isInitialized");
        assertEquals(1.0, ok(control(DEVICE_MANAGER_INITIALIZE, 0, 0, 0)).slots[0], "DeviceManager::initialize");
    }

    @Test
    void hostToHostTransfer() {
        int length = 1024;
        long bytes = bytes(length);
        float[] expected = iota(length, 0);
        FloatPointer source = hostBuffer(expected);
        FloatPointer target = hostBuffer(filled(length, -1));

        transferred(transfer(source, target, bytes, -1, -1, TRANSFER, NO_SCOPE));
        assertArrayEquals(expected, read(target, length));
        assertArrayEquals(expected, read(source, length), "the transfer changed its source");
    }

    /** Every CPU pointer is host memory, so the device ids only choose the direction a transfer is counted under. */
    @Test
    void transfersAreCountedByTheirDeviceIds() {
        ok(control(RESET_STATS, 0, 0, 0));
        int length = 256;
        long bytes = bytes(length);
        int[][] devices = {{-1, 0}, {0, -1}, {0, 0}, {-1, -1}};
        for (int i = 0; i < devices.length; i++) {
            float[] expected = iota(length, 100 * i);
            FloatPointer target = hostBuffer(filled(length, -1));
            transferred(transfer(hostBuffer(expected), target, bytes, devices[i][0], devices[i][1], TRANSFER,
                    NO_SCOPE));
            assertArrayEquals(expected, read(target, length), "devices " + Arrays.toString(devices[i]));
        }

        Call stats = ok(control(STATS, 0, 0, 0));
        assertEquals(4.0, stats.slots[SUCCESSFUL], "successful");
        assertEquals(4.0 * bytes, stats.slots[BYTES], "bytes");
        int[] counts = {TRANSFERS_HOST_TO_DEVICE, TRANSFERS_DEVICE_TO_HOST, TRANSFERS_DEVICE_TO_DEVICE,
                TRANSFERS_HOST_TO_HOST};
        int[] byteCounts = {BYTES_HOST_TO_DEVICE, BYTES_DEVICE_TO_HOST, BYTES_DEVICE_TO_DEVICE, BYTES_HOST_TO_HOST};
        for (int i = 0; i < counts.length; i++) {
            assertEquals(1.0, stats.slots[counts[i]], "transfers counted for devices " + Arrays.toString(devices[i]));
            assertEquals((double) bytes, stats.slots[byteCounts[i]],
                    "bytes counted for devices " + Arrays.toString(devices[i]));
        }
    }

    /** Overlapping ranges must copy as if through a temporary buffer, in both directions. */
    @Test
    void overlappingTransfer() {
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
    }

    @Test
    void zeroByteTransferNeedsNoPointers() {
        ok(control(RESET_STATS, 0, 0, 0));

        transferred(transfer(null, null, 0, -1, -1, TRANSFER, NO_SCOPE));
        Call stats = ok(control(STATS, 0, 0, 0));
        assertEquals(1.0, stats.slots[SUCCESSFUL], "successful");
        assertEquals(0.0, stats.slots[BYTES], "bytes");
    }

    @Test
    void failedTransferIsReportedAndCounted() {
        ok(control(RESET_STATS, 0, 0, 0));
        FloatPointer target = hostBuffer(filled(16, -1));

        Call refused = failed(transfer(null, target, bytes(16), -1, 0, TRANSFER, NO_SCOPE), "pointer is null");
        assertEquals(0.0, refused.slots[SUCCESS], "success");
        Call stats = ok(control(STATS, 0, 0, 0));
        assertEquals(1.0, stats.slots[TOTAL], "total");
        assertEquals(1.0, stats.slots[FAILURES], "failed");
        assertEquals(0.0, stats.slots[SUCCESSFUL], "successful");
    }

    /** The CPU backend has no peer devices, so a P2P transfer fails without touching either buffer. */
    @Test
    void p2pTransferNeedsAGpuBackend() {
        ok(control(RESET_STATS, 0, 0, 0));
        int length = 64;
        FloatPointer source = hostBuffer(iota(length, 1));
        FloatPointer target = hostBuffer(filled(length, -1));

        failed(transfer(source, target, bytes(length), 0, 0, P2P_TRANSFER, NO_SCOPE), NO_GPU);
        failed(transfer(source, target, bytes(length), 0, 0, P2P_TRANSFER_ASYNC, NO_SCOPE), NO_GPU);
        assertArrayEquals(filled(length, -1), read(target, length));
        assertEquals(2.0, ok(control(STATS, 0, 0, 0)).slots[FAILURES], "failed");
    }

    @Test
    void submitAsyncReportsCompletion() {
        int length = 1024;
        long bytes = bytes(length);
        float[] expected = iota(length, 3);
        FloatPointer target = hostBuffer(filled(length, -1));

        Call submitted = ok(transfer(pinned(expected), target, bytes, -1, 0, SUBMIT_ASYNC, NO_SCOPE));
        long id = submitted.transferId();
        assertEquals(1.0, submitted.slots[CALLBACK_CALLS], "callback calls");
        assertEquals((double) id, submitted.slots[CALLBACK_ID], "callback transfer id");
        assertEquals(COMPLETED, (int) submitted.slots[CALLBACK_STATUS], "callback status");
        assertEquals(1.0, submitted.slots[COMPLETE], "isComplete after submitAsync");
        assertEquals(1.0, ok(control(IS_COMPLETE, id, 0, 0)).slots[0], "isComplete");
        assertEquals(0.0, ok(control(PENDING_COUNT, 0, 0, 0)).slots[0], "pendingCount");
        assertEquals(0.0, ok(control(CANCEL, id, 0, 0)).slots[0], "cancel of a finished transfer");

        Call waited = transferred(control(WAIT_FOR, id, 0, 0));
        assertEquals((double) id, waited.slots[1], "waitFor transfer id");
        assertArrayEquals(expected, read(target, length));
        failed(control(WAIT_FOR, id, 0, 0), "unknown or was already collected");
        assertEquals(1.0, ok(control(IS_COMPLETE, id, 0, 0)).slots[0], "isComplete of a collected transfer");

        float[] second = iota(length, 100);
        Call async = transferred(transfer(pinned(second), target, bytes, -1, 0, ASYNC_TRANSFER, NO_SCOPE));
        assertEquals(1.0, async.slots[COMPLETE], "AsyncTransfer isComplete before wait");
        assertArrayEquals(second, read(target, length));
    }

    @Test
    void submitAsyncReportsFailure() {
        FloatPointer target = hostBuffer(filled(16, -1));

        Call submitted = transfer(null, target, bytes(16), -1, 0, SUBMIT_ASYNC, NO_SCOPE);
        assertEquals(1.0, submitted.slots[CALLBACK_CALLS], "callback calls");
        assertEquals(FAILED, (int) submitted.slots[CALLBACK_STATUS], "callback status");
        Call waited = failed(control(WAIT_FOR, submitted.transferId(), 0, 0), "pointer is null");
        assertEquals(0.0, waited.slots[SUCCESS], "waitFor success of a failed transfer");
    }

    @Test
    void stagingBuffer() {
        long size = 1L << 20;
        Pointer first = ops.dtmAllocate(STAGING, 0, size);
        assertFalse(isNull(first), "getStagingBuffer returned null");
        Pointer.memset(first, 0xAB, size);
        ops.dtmRelease(STAGING, 0, first);

        Pointer second = ops.dtmAllocate(STAGING, 0, size);
        assertFalse(isNull(second), "getStagingBuffer returned null after a release");
        try {
            assertEquals(first.address(), second.address(), "the released staging buffer was not reused");
        } finally {
            ops.dtmRelease(STAGING, 0, second);
        }
    }

    /** Pinned and raw memory are malloc'd host memory; the CPU backend has no device memory to hand out. */
    @Test
    void cpuMemoryKinds() {
        Pointer pinned = allocate(PINNED, 0, 4096);
        Call attributes = ok(control(POINTER_ATTRIBUTES, pinned.address(), 0, 0));
        assertEquals(0, (int) attributes.slots[0], "memory type");
        assertEquals(-1, (int) attributes.slots[1], "device");

        assertTrue(isNull(ops.dtmAllocate(POOL, 0, 4096)), "device memory on the CPU backend");
        assertTrue(isNull(ops.dtmAllocate(RAW, 0, 0)), "a raw allocation of 0 bytes");

        float[] expected = iota(16, 5);
        Pointer raw = allocate(RAW, 0, bytes(16));
        ok(transfer(hostBuffer(expected), raw, bytes(16), 0, 0, RAW_COPY, NO_SCOPE));
        assertArrayEquals(expected, read(new FloatPointer(raw), 16));
        assertNativeThrows("the raw copy got a null pointer",
                () -> transfer(null, raw, bytes(16), 0, 0, RAW_COPY, NO_SCOPE));
    }

    @Test
    void ndarrayCopyToDevice() {
        ok(control(RESET_STATS, 0, 0, 0));
        float[] expected = iota(2048, 0);
        INDArray source = hostCurrent(expected, 32, 64);
        INDArray target = hostCurrent(filled(2048, -1), 32, 64);

        Call copy = transferred(copyArray(source, target, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE));
        assertTrue(copy.durationMs() > 0, "durationMs " + copy.durationMs());
        assertArrayEquals(expected, values(target));
        assertArrayEquals(expected, values(source), "the copy changed its source");
        Call stats = ok(control(STATS, 0, 0, 0));
        assertEquals(1.0, stats.slots[TRANSFERS_HOST_TO_DEVICE], "a host-current source is counted host-to-device");
        assertEquals(bytes(2048), (long) stats.slots[BYTES_HOST_TO_DEVICE], "bytes");
    }

    /** copyFromHost and a p2pCopy on the one CPU device are the same copy as copyToDevice. */
    @Test
    void ndarrayCopyFromHostAndP2pCopyOnTheCpuDevice() {
        float[] expected = iota(64, 9);
        INDArray source = hostCurrent(expected, 8, 8);
        INDArray fromHost = hostCurrent(filled(64, -1), 8, 8);
        INDArray peer = hostCurrent(filled(64, -1), 8, 8);

        transferred(copyArray(source, fromHost, -1, 0, COPY_FROM_HOST, false, NO_SCOPE));
        transferred(copyArray(source, peer, 0, 0, P2P_COPY, false, NO_SCOPE));
        assertArrayEquals(expected, values(fromHost));
        assertArrayEquals(expected, values(peer));
    }

    /** Copying into a row view must write at the view's offset and keep the rest of the base. */
    @Test
    void ndarrayCopyToDeviceView() {
        INDArray base = hostCurrent(filled(32, -1), 4, 8);
        INDArray row = base.getRow(1, true);
        assertEquals(8, row.offset());
        INDArray source = hostCurrent(iota(8, 1), 1, 8);

        transferred(copyArray(source, row, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE));
        float[] expected = filled(32, -1);
        System.arraycopy(iota(8, 1), 0, expected, 8, 8);
        assertArrayEquals(expected, values(base));
    }

    /** Two views of one buffer that overlap must copy as if through a temporary buffer, in both directions. */
    @Test
    void ndarrayCopyBetweenOverlappingViews() {
        INDArray base = hostCurrent(iota(16, 0), 16);
        INDArray low = base.get(NDArrayIndex.interval(0, 8));
        INDArray high = base.get(NDArrayIndex.interval(4, 12));
        assertEquals(4, high.offset());

        transferred(copyArray(low, high, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE));
        float[] expected = iota(16, 0);
        System.arraycopy(iota(16, 0), 0, expected, 4, 8);
        assertArrayEquals(expected, values(base), "copy to a higher offset");

        base.assign(Nd4j.create(iota(16, 0), new long[] {16}, 'c'));
        transferred(copyArray(high, low, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE));
        expected = iota(16, 0);
        System.arraycopy(iota(16, 0), 4, expected, 0, 8);
        assertArrayEquals(expected, values(base), "copy to a lower offset");
    }

    /** Dense F-order arrays are one block of bytes too, so they must copy like C-order ones in both directions. */
    @Test
    void ndarrayCopyFortranOrder() {
        float[] expected = iota(32, 1);
        INDArray source = hostCurrent('f', expected, 4, 8);
        INDArray target = hostCurrent('f', filled(32, -1), 4, 8);
        transferred(copyArray(source, target, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE));
        assertArrayEquals(expected, values(target));

        INDArray hostTarget = hostCurrent('f', filled(32, -1), 4, 8);
        transferred(copyArray(source, hostTarget, 0, 0, COPY_TO_HOST, false, NO_SCOPE));
        assertArrayEquals(expected, values(hostTarget));
    }

    @Test
    void ndarrayCopyToHost() {
        ok(control(RESET_STATS, 0, 0, 0));
        float[] expected = iota(64, 2);
        INDArray source = hostCurrent(expected, 8, 8);
        INDArray target = hostCurrent(filled(64, -1), 8, 8);

        transferred(copyArray(source, target, 0, 0, COPY_TO_HOST, false, NO_SCOPE));
        assertEquals(-1, ops.dbLocality(target.data().opaqueBuffer()), "the target's host side is not current");
        assertArrayEquals(expected, values(target));
        assertEquals(1.0, ok(control(STATS, 0, 0, 0)).slots[TRANSFERS_HOST_TO_HOST],
                "a host-current source is counted host-to-host");
    }

    @Test
    void ndarrayAsyncCopyThenWaitAll() {
        float[] expected = iota(256, 2);
        INDArray source = hostCurrent(expected, 8, 32);
        INDArray target = hostCurrent(filled(256, -1), 8, 32);

        Call copy = transferred(copyArray(source, target, 0, 0, COPY_TO_DEVICE, true, NO_SCOPE));
        assertEquals(0.0, copy.durationMs(), "an async copy has no duration yet");
        ok(control(WAIT_ALL, 0, 0, 0));
        assertArrayEquals(expected, values(target));
    }

    @Test
    void ndarrayCopyRejections() {
        INDArray small = hostCurrent(iota(4, 1), 2, 2);
        INDArray large = hostCurrent(filled(16, -1), 4, 4);
        INDArray doubles = Nd4j.create(DataType.DOUBLE, 2, 2);
        INDArray other = hostCurrent(filled(4, -1), 2, 2);
        ok(control(RESET_STATS, 0, 0, 0));

        failed(copyArray(small, large, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE), "shapes differ");
        failed(copyArray(small, doubles, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE), "data types differ");
        failed(copyArray(small, other, 0, -1, COPY_TO_DEVICE, false, NO_SCOPE), "the destination must be a device");
        failed(copyArray(small, other, 0, 1, COPY_TO_DEVICE, false, NO_SCOPE), "belongs to device 0, not device 1");
        failed(copyArray(small, other, 1, 0, P2P_COPY, false, NO_SCOPE),
                "the source array belongs to device 0, not device 1");

        Call stats = ok(control(STATS, 0, 0, 0));
        assertEquals(5.0, stats.slots[FAILURES], "failed");
        assertEquals(0.0, stats.slots[SUCCESSFUL], "successful");
        assertArrayEquals(filled(4, -1), values(other), "a refused copy wrote its destination");
    }

    /**
     * A copy moves one block of bytes, so both arrays must be dense in the same element order. A strided view, or a
     * C-order array paired with an F-order one, must be refused without writing the destination.
     */
    @Test
    void ndarrayCopyRejectsNonBlockLayouts() {
        String notOneBlock = "both arrays must be dense with the same element order";
        INDArray base = hostCurrent(filled(32, -1), 4, 8);
        INDArray column = base.getColumn(1, true);
        assertEquals(1, column.offset());
        assertEquals(8, column.stride(0));
        INDArray dense = hostCurrent(iota(4, 1), 4, 1);
        INDArray cOrder = hostCurrent(iota(32, 1), 4, 8);
        INDArray fOrder = hostCurrent('f', filled(32, -1), 4, 8);
        ok(control(RESET_STATS, 0, 0, 0));

        failed(copyArray(dense, column, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE), notOneBlock);
        failed(copyArray(column, dense, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE), notOneBlock);
        failed(copyArray(cOrder, fOrder, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE), notOneBlock);
        failed(copyArray(cOrder, fOrder, 0, 0, COPY_TO_HOST, false, NO_SCOPE), notOneBlock);

        Call stats = ok(control(STATS, 0, 0, 0));
        assertEquals(4, (int) stats.slots[FAILURES], "failed");
        assertEquals(0.0, stats.slots[SUCCESSFUL], "successful");
        assertArrayEquals(filled(32, -1), values(base), "a refused copy wrote the strided view's base");
        assertArrayEquals(iota(4, 1), values(dense), "a refused copy wrote the dense destination");
        assertArrayEquals(filled(32, -1), values(fOrder), "a refused copy wrote the F-order destination");
    }

    /** An array whose buffer has a length but no host memory has nothing to copy from. */
    @Test
    void ndarrayCopyFromSourceWithoutStorage() {
        OpaqueDataBuffer storage = externalBuffer(0, null);
        ops.dbSetPrimaryBuffer(storage, null, 8);
        assertEquals(8, ops.dbBufferLength(storage));
        assertTrue(isNull(ops.dbPrimaryBuffer(storage)));
        INDArray shape = Nd4j.create(DataType.FLOAT, 8);
        INDArray target = hostCurrent(filled(8, -1), 8);

        double[] slots = new double[16];
        String error;
        try (OpaqueNDArray from = OpaqueNDArray.create(shape.shapeInfoDataBuffer().opaqueBuffer(), storage, storage,
                0); OpaqueNDArray to = OpaqueNDArray.fromINDArrayUncached(target)) {
            error = ops.dtmCopyArray(from, to, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE, slots);
        }
        failed(new Call(error, slots), "the source array has no storage");
        assertArrayEquals(filled(8, -1), values(target));
    }

    /** The CPU backend has no stream capture, so scope 1 is refused before the call runs. */
    @Test
    void streamCaptureScopeIsRefused() {
        FloatPointer source = hostBuffer(iota(16, 1));
        FloatPointer target = hostBuffer(filled(16, -1));
        INDArray array = hostCurrent(iota(4, 1), 4);
        INDArray other = hostCurrent(filled(4, -1), 4);

        assertNativeThrows("dtmTransfer: " + NO_STREAM_CAPTURE,
                () -> transfer(source, target, bytes(16), -1, -1, TRANSFER, STREAM_CAPTURE));
        assertNativeThrows("dtmCopyArray: " + NO_STREAM_CAPTURE,
                () -> copyArray(array, other, 0, 0, COPY_TO_DEVICE, false, STREAM_CAPTURE));
        assertNativeThrows("dtmControl: " + NO_STREAM_CAPTURE,
                () -> control(SYNCHRONIZE_DEVICE, 0, 0, 0, STREAM_CAPTURE));
        assertArrayEquals(filled(16, -1), read(target, 16));
        assertArrayEquals(filled(4, -1), values(other));
    }

    @Test
    void unknownScopeIsRejected() {
        assertNativeThrows("dtmControl: scope must be 0 (none), 1 (stream capture) or 2 (DSP replay), got 3",
                () -> control(SYNCHRONIZE_DEVICE, 0, 0, 0, 3));
    }

    /**
     * CPU work has finished when its call returns, so nothing a DSP replay queued can race a transfer: transfers,
     * copies and synchronization all run inside a replay scope.
     */
    @Test
    void transfersRunDuringDspReplay() {
        float[] expected = iota(64, 3);
        FloatPointer target = hostBuffer(filled(64, -1));
        transferred(transfer(hostBuffer(expected), target, bytes(64), -1, 0, TRANSFER, DSP_REPLAY));
        assertArrayEquals(expected, read(target, 64));

        INDArray source = hostCurrent(expected, 8, 8);
        INDArray toDevice = hostCurrent(filled(64, -1), 8, 8);
        INDArray toHost = hostCurrent(filled(64, -1), 8, 8);
        transferred(copyArray(source, toDevice, 0, 0, COPY_TO_DEVICE, false, DSP_REPLAY));
        transferred(copyArray(source, toHost, 0, 0, COPY_TO_HOST, false, DSP_REPLAY));
        assertArrayEquals(expected, values(toDevice));
        assertArrayEquals(expected, values(toHost));

        ok(control(SYNCHRONIZE_DEVICE, 0, 0, 0, DSP_REPLAY));
    }

    @Test
    void currentDevice() {
        Call current = ok(control(CURRENT_DEVICE, 0, 0, 0));
        assertEquals(0, (int) current.slots[0], "the runtime's current device");
        assertEquals(0, (int) current.slots[1], "AffinityManager::currentDeviceId");
    }

    @Test
    void p2pIsUnavailable() {
        assertEquals(0.0, ok(control(IS_P2P_AVAILABLE, 0, 0, 1)).slots[0], "isP2PAvailable");
        Call enabled = ok(control(ENABLE_P2P, 0, 0, 1));
        assertEquals(0.0, enabled.slots[0], "enableP2P");
        assertEquals(0.0, enabled.slots[1], "the runtime error enableP2P left");
        assertEquals(0.0, ok(control(IS_P2P_AVAILABLE, 0, 0, 1)).slots[0], "isP2PAvailable after enableP2P");
        assertEquals(0.0, ok(control(DISABLE_P2P, 0, 0, 1)).slots[1], "the runtime error disableP2P left");
    }

    /** There is no device link to measure, so a benchmark reports 0 and records nothing. */
    @Test
    void benchmarkBandwidthMeasuresNothing() {
        assertEquals(0.0, ok(control(BENCHMARK_BANDWIDTH, 1L << 20, -1, 0)).slots[0], "benchmarkBandwidth");
        assertEquals(0.0, ok(control(P2P_BANDWIDTH, 0, -1, 0)).slots[0], "getP2PBandwidth");
    }

    /** The estimate uses fixed link speeds: 12 GB/s to or from a device, 6 GB/s between devices, 10 GB/s otherwise. */
    @Test
    void estimateTransferTime() {
        long size = 1L << 30;
        double gigabytes = size / 1e9;
        assertEquals(gigabytes / 12 * 1000, ok(control(ESTIMATE_TRANSFER_TIME, size, -1, 0)).slots[0], 1e-9,
                "host to device");
        assertEquals(gigabytes / 12 * 1000, ok(control(ESTIMATE_TRANSFER_TIME, size, 0, -1)).slots[0], 1e-9,
                "device to host");
        assertEquals(gigabytes / 6 * 1000, ok(control(ESTIMATE_TRANSFER_TIME, size, 0, 1)).slots[0], 1e-9,
                "device to device without P2P");
        assertEquals(gigabytes / 10 * 1000, ok(control(ESTIMATE_TRANSFER_TIME, size, -1, -1)).slots[0], 1e-9,
                "host to host");
    }

    @Test
    void transferStats() {
        ok(control(RESET_STATS, 0, 0, 0));
        int length = 1024;
        long bytes = bytes(length);
        FloatPointer host = hostBuffer(iota(length, 0));
        FloatPointer device = hostBuffer(filled(length, -1));
        for (int i = 0; i < 10; i++) {
            transferred(transfer(host, device, bytes, -1, 0, TRANSFER, NO_SCOPE));
            transferred(transfer(device, host, bytes, 0, -1, TRANSFER, NO_SCOPE));
        }

        Call stats = ok(control(STATS, 0, 0, 0));
        assertEquals(20.0, stats.slots[TOTAL], "total");
        assertEquals(20.0, stats.slots[SUCCESSFUL], "successful");
        assertEquals(0.0, stats.slots[FAILURES], "failed");
        assertEquals(20.0 * bytes, stats.slots[BYTES], "bytes");
        assertEquals(10.0, stats.slots[TRANSFERS_HOST_TO_DEVICE], "host to device");
        assertEquals(10.0, stats.slots[TRANSFERS_DEVICE_TO_HOST], "device to host");
        assertTrue(stats.slots[AVERAGE_BANDWIDTH] > 0, "average bandwidth");
        assertTrue(stats.slots[PEAK_BANDWIDTH] >= stats.slots[AVERAGE_BANDWIDTH], "peak bandwidth");

        ok(control(RESET_STATS, 0, 0, 0));
        assertEquals(0.0, ok(control(STATS, 0, 0, 0)).slots[TOTAL], "total after resetStats");
    }

    @Test
    void bandwidthTrackingCanBeDisabled() {
        ok(control(BANDWIDTH_TRACKING, 0, 0, 0));
        try {
            ok(control(RESET_STATS, 0, 0, 0));
            int length = 1 << 20;
            long bytes = bytes(length);
            FloatPointer target = hostBuffer(new float[length]);

            Call upload = transferred(transfer(hostBuffer(iota(length, 0)), target, bytes, -1, 0, TRANSFER,
                    NO_SCOPE));
            assertTrue(upload.durationMs() > 0, "durationMs " + upload.durationMs());
            assertEquals(0.0, upload.bandwidth(), "bandwidth");

            Call stats = ok(control(STATS, 0, 0, 0));
            assertEquals(1.0, stats.slots[SUCCESSFUL], "successful");
            assertEquals((double) bytes, stats.slots[BYTES], "bytes");
            assertEquals(0.0, stats.slots[TIME_MS], "time");
            assertEquals(0.0, stats.slots[AVERAGE_BANDWIDTH], "average bandwidth");
            assertEquals(0.0, stats.slots[PEAK_BANDWIDTH], "peak bandwidth");
        } finally {
            control(BANDWIDTH_TRACKING, 1, 0, 0);
        }
    }

    @Test
    void synchronization() {
        ok(control(SYNCHRONIZE_DEVICE, 0, 0, 0));
        ok(control(SYNCHRONIZE_ALL, 0, 0, 0));
        ok(control(WAIT_ALL, 0, 0, 0));
        ok(control(DEVICE_SYNCHRONIZE, 0, 0, -1));
    }

    @Test
    void copyBufferFromSourceWithoutStorageThrows() {
        OpaqueDataBuffer source = externalBuffer(0, null);
        ops.dbSetPrimaryBuffer(source, null, 8);
        assertEquals(8, ops.dbBufferLength(source));
        assertTrue(isNull(ops.dbPrimaryBuffer(source)));
        OpaqueDataBuffer target = dataBuffer(8);

        assertNativeThrows("the source has no primary buffer", () -> ops.dbCopyBufferFrom(target, source, 0, 0, 0));
    }

    @Test
    void copyBufferFromEmptySourceIsANoOp() {
        OpaqueDataBuffer source = externalBuffer(0, null);
        assertEquals(0, ops.dbBufferLength(source));
        OpaqueDataBuffer target = dataBuffer(8);

        assertDoesNotThrow(() -> ops.dbCopyBufferFrom(target, source, 0, 0, 0));
        assertNoNativeError();
    }

    @Test
    void copyBufferFromClosedSourceIsANoOp() {
        OpaqueDataBuffer source = dataBuffer(8);
        ops.dbClose(source);
        OpaqueDataBuffer target = dataBuffer(8);

        assertDoesNotThrow(() -> ops.dbCopyBufferFrom(target, source, 0, 0, 0));
        assertNoNativeError();
    }

    /** A buffer copied into itself at an overlapping offset must copy as if through a temporary buffer. */
    @Test
    void copyBufferFromOverlappingRangeOfTheSameBuffer() {
        OpaqueDataBuffer buffer = dataBuffer(16);
        FloatPointer host = new FloatPointer(ops.dbPrimaryBuffer(buffer));
        host.put(iota(16, 0));

        ops.dbCopyBufferFrom(buffer, buffer, bytes(8), 4, 0);
        assertNoNativeError();
        float[] expected = iota(16, 0);
        System.arraycopy(iota(16, 0), 0, expected, 4, 8);
        assertArrayEquals(expected, read(host, 16), "copy to a higher offset");

        host.put(iota(16, 0));
        ops.dbCopyBufferFrom(buffer, buffer, bytes(8), 0, 4);
        assertNoNativeError();
        expected = iota(16, 0);
        System.arraycopy(iota(16, 0), 4, expected, 0, 8);
        assertArrayEquals(expected, read(host, 16), "copy to a lower offset");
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
        ops.clearLastError();
        assertTrue(String.valueOf(e.getMessage()).contains(expected),
                "expected an exception containing \"" + expected + "\", got: " + e.getMessage());
    }

    private void assertNoNativeError() {
        assertEquals(0, ops.lastErrorCode(), ops.lastErrorMessage());
    }

    /** dtmAllocate memory, released after the test. */
    private Pointer allocate(int kind, int device, long bytes) {
        Pointer pointer = ops.dtmAllocate(kind, device, bytes);
        assertFalse(isNull(pointer), "dtmAllocate(" + kind + ", " + device + ", " + bytes + ") returned null");
        cleanups.push(() -> ops.dtmRelease(kind, device, pointer));
        return pointer;
    }

    /** Pinned host memory holding {@code values}. */
    private FloatPointer pinned(float[] values) {
        FloatPointer pointer = new FloatPointer(allocate(PINNED, 0, bytes(values.length))).capacity(values.length);
        pointer.put(values);
        return pointer;
    }

    /** Host memory holding {@code values}. */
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

    /** A float buffer of {@code length} elements. */
    private OpaqueDataBuffer dataBuffer(long length) {
        OpaqueDataBuffer buffer = ops.allocateDataBuffer(length, DataType.FLOAT.toInt(), false);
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

    /** A float array holding {@code values}. */
    private INDArray hostCurrent(float[] values, long... shape) {
        return hostCurrent('c', values, shape);
    }

    /** A float array of element order {@code order} storing {@code values}; CPU arrays only have a host side. */
    private INDArray hostCurrent(char order, float[] values, long... shape) {
        INDArray array = Nd4j.create(values, shape, order);
        assertEquals(order, array.ordering());
        assertArrayEquals(values, values(array));
        assertEquals(-1, ops.dbLocality(array.data().opaqueBuffer()));
        return array;
    }

    /** The array's elements, read straight from its host buffer. */
    private float[] values(INDArray array) {
        float[] values = new float[(int) array.length()];
        new FloatPointer(ops.dbPrimaryBuffer(array.data().opaqueBuffer())).position(array.offset()).get(values);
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
