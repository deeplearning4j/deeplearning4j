/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * DataTransferManager transfers, queue, statistics and NDArray copies, driven through the {@code dtm*} NativeOps test
 * hooks, plus the {@code DataBuffer::copyBufferFrom} source edge cases. Device memory is filled and read back with the
 * hooks' raw cudaMemcpy, so the checks never go through the manager under test.
 */
@Tag("cuda-only")
@Isolated("Changes native thread device")
public class DataTransferManagerTest {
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
    // Result slots: a transfer report starts with SUCCESS; STATS fills TOTAL..PEAK_BANDWIDTH.
    private static final int SUCCESS = 0;
    private static final int TOTAL = 0;
    private static final int SUCCESSFUL = 1;
    private static final int FAILURES = 2;
    private static final int BYTES = 3;
    private static final int TIME_MS = 4;
    private static final int AVERAGE_BANDWIDTH = 5;
    private static final int PEAK_BANDWIDTH = 6;
    // SUBMIT_ASYNC and ASYNC_TRANSFER slots.
    private static final int CALLBACK_CALLS = 4;
    private static final int CALLBACK_ID = 5;
    private static final int CALLBACK_STATUS = 6;
    private static final int COMPLETE = 7;
    // TransferStatus and cudaMemoryType values.
    private static final int COMPLETED = 2;
    private static final int FAILED = 3;
    private static final int CUDA_MEMORY_TYPE_DEVICE = 2;
    private static final String REFUSED = "refused during a CUDA graph capture or DSP replay";
    private static final String NOT_SYNCHRONIZED = "cannot be synchronized during a CUDA graph capture or DSP replay";
    private static final String END_CAPTURE_FAILED = "cudaStreamEndCapture failed";
    // Memsets that keep a launch stream busy for tens of milliseconds (about 17 ms on an RTX 4090), so work queued
    // behind them is still pending when the call under test runs.
    private static final long HOLD_BACK_BYTES = 256L << 20;
    private static final int HOLD_BACK_FILLS = 64;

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
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend")));
        NativeOps deviceOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(deviceOps.getAvailableDevices() >= 1, "Needs a CUDA device");
        ops = deviceOps;
        useDevice(0);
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
        clearLastErrorOnEveryDevice();
        useDevice(0);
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
    }

    @Test
    void hostToDeviceTransfer() {
        int length = 1024;
        long bytes = bytes(length);
        float[] expected = iota(length, 0);
        FloatPointer host = pinned(expected);
        Pointer device = allocate(POOL, 0, bytes);

        Call upload = transferred(transfer(host, device, bytes, -1, 0, TRANSFER, NO_SCOPE));
        assertTrue(upload.durationMs() > 0, "durationMs " + upload.durationMs());

        FloatPointer verify = pinned(new float[length]);
        transferred(transfer(device, verify, bytes, 0, -1, TRANSFER, NO_SCOPE));
        assertArrayEquals(expected, read(verify, length));
    }

    @Test
    void deviceToHostTransfer() {
        int length = 512;
        long bytes = bytes(length);
        float[] expected = new float[length];
        for (int i = 0; i < length; i++) {
            expected[i] = 2 * i;
        }
        Pointer device = allocate(RAW, 0, bytes);
        writeDevice(0, device, expected);
        FloatPointer host = pinned(new float[length]);

        transferred(transfer(device, host, bytes, 0, -1, TRANSFER, NO_SCOPE));
        assertArrayEquals(expected, read(host, length));
    }

    /** The copy runs on another stream, so the transfer must first wait for work queued on the launch stream. */
    @Test
    void transferWaitsForQueuedWork() {
        int length = 1024;
        long bytes = bytes(length);
        Pointer device = allocate(RAW, 0, bytes);
        writeDevice(0, device, filled(length, 1));
        FloatPointer host = pinned(filled(length, -1));
        Pointer stream = ops.lcExecutionStream(ops.defaultLaunchContext());
        holdBack(0, stream);
        ops.memsetAsync(device, 0, bytes, 0, stream);

        transferred(transfer(device, host, bytes, 0, -1, TRANSFER, NO_SCOPE));
        assertArrayEquals(filled(length, 0), read(host, length));
    }

    @Test
    void deviceToHostTransferKeepsCurrentDevice() {
        requireTwoDevices();
        int length = 64 * 1024;
        long bytes = bytes(length);
        float[] expected = iota(length, 7);
        Pointer device = allocate(POOL, 1, bytes);
        writeDevice(1, device, expected);
        FloatPointer host = hostBuffer(filled(length, -1));
        assertCurrentDevice(0);

        transferred(transfer(device, host, bytes, 1, -1, TRANSFER, NO_SCOPE));
        assertCurrentDevice(0);
        assertArrayEquals(expected, read(host, length));
    }

    @Test
    void deviceToDeviceTransfer() {
        requireTwoDevices();
        int length = 1 << 20;
        long bytes = bytes(length);
        float[] expected = iota(length, 0);
        Pointer source = allocate(POOL, 0, bytes);
        Pointer target = allocate(POOL, 1, bytes);
        writeDevice(0, source, expected);

        transferred(transfer(source, target, bytes, 0, 1, TRANSFER, NO_SCOPE));
        assertCurrentDevice(0);
        assertArrayEquals(expected, readDevice(1, target, length));
    }

    /** The device arguments name the wrong devices; the copy must follow the pointers. */
    @Test
    void deviceToDeviceTransferRoutesByPointer() {
        requireTwoDevices();
        int length = 256 * 1024;
        long bytes = bytes(length);
        float[] expected = iota(length, 5);
        Pointer source = allocate(POOL, 0, bytes);
        Pointer target = allocate(POOL, 1, bytes);
        writeDevice(0, source, expected);

        transferred(transfer(source, target, bytes, 1, 0, TRANSFER, NO_SCOPE));
        assertArrayEquals(expected, readDevice(1, target, length));
    }

    @Test
    void p2pTransferAvailability() {
        requireTwoDevices();
        assumeTrue(ok(control(IS_P2P_AVAILABLE, 0, 0, 1)).slots[0] != 0, "devices 0 and 1 have no peer access");
        int length = 1024;
        long bytes = bytes(length);
        float[] expected = iota(length, 0);
        Pointer source = allocate(RAW, 0, bytes);
        Pointer target = allocate(RAW, 1, bytes);
        writeDevice(0, source, expected);

        transferred(transfer(source, target, bytes, 0, 1, P2P_TRANSFER, NO_SCOPE));
        assertArrayEquals(expected, readDevice(1, target, length));
    }

    @Test
    void p2pTransferWithoutPeerAccess() {
        requireTwoDevices();
        int length = 256 * 1024;
        long bytes = bytes(length);
        float[] expected = iota(length, 11);
        Pointer source = allocate(POOL, 0, bytes);
        Pointer target = allocate(POOL, 1, bytes);
        writeDevice(0, source, expected);

        transferred(transfer(source, target, bytes, 0, 1, P2P_TRANSFER, NO_SCOPE));
        assertCurrentDevice(0);
        assertArrayEquals(expected, readDevice(1, target, length));

        failed(transfer(source, target, bytes, -1, 1, P2P_TRANSFER, NO_SCOPE), "needs two devices");
    }

    /** enableP2P and disableP2P must leave the caller's device current and no CUDA error behind. */
    @Test
    void enableP2P() {
        requireTwoDevices();
        Call enabled = ok(control(ENABLE_P2P, 0, 0, 1));
        assertEquals(0.0, enabled.slots[1], "cudaGetLastError after enableP2P");
        assertCurrentDevice(0);
        if (enabled.slots[0] != 0) {
            assertEquals(1.0, ok(control(IS_P2P_AVAILABLE, 0, 0, 1)).slots[0], "isP2PAvailable after enableP2P");
        }

        Call disabled = ok(control(DISABLE_P2P, 0, 0, 1));
        assertEquals(0.0, disabled.slots[1], "cudaGetLastError after disableP2P");
        assertCurrentDevice(0);
    }

    @Test
    void failedTransferIsReportedAndCounted() {
        ok(control(RESET_STATS, 0, 0, 0));
        long bytes = bytes(1024);
        Pointer device = allocate(POOL, 0, bytes);

        failed(transfer(null, device, bytes, -1, 0, TRANSFER, NO_SCOPE), "pointer is null");
        Call stats = ok(control(STATS, 0, 0, 0));
        assertEquals(1.0, stats.slots[TOTAL], "total");
        assertEquals(1.0, stats.slots[FAILURES], "failed");
        assertEquals(0.0, stats.slots[SUCCESSFUL], "successful");
    }

    @Test
    void transferRefusedDuringCapture() {
        int length = 1024;
        long bytes = bytes(length);
        FloatPointer host = pinned(iota(length, 0));
        Pointer device = allocate(POOL, 0, bytes);

        assertRefusedDuring(STREAM_CAPTURE, host, device, bytes);
    }

    @Test
    void transferRefusedDuringDspReplay() {
        int length = 1024;
        long bytes = bytes(length);
        float[] expected = iota(length, 0);
        FloatPointer host = pinned(expected);
        Pointer device = allocate(POOL, 0, bytes);

        assertRefusedDuring(DSP_REPLAY, host, device, bytes);
        transferred(transfer(host, device, bytes, -1, 0, TRANSFER, NO_SCOPE));
        assertArrayEquals(expected, readDevice(0, device, length));
    }

    @Test
    void asyncTransfer() {
        int length = 1024;
        long bytes = bytes(length);
        float[] expected = iota(length, 0);
        FloatPointer host = pinned(expected);
        Pointer device = allocate(POOL, 0, bytes);

        transferred(transfer(host, device, bytes, -1, 0, TRANSFER_ASYNC, NO_SCOPE));
        ok(control(SYNCHRONIZE_DEVICE, 0, 0, 0));

        FloatPointer verify = pinned(new float[length]);
        transferred(transfer(device, verify, bytes, 0, -1, TRANSFER, NO_SCOPE));
        assertArrayEquals(expected, read(verify, length));
    }

    @Test
    void submitAsyncReportsCompletion() {
        int length = 1024;
        long bytes = bytes(length);
        float[] expected = iota(length, 3);
        FloatPointer host = pinned(expected);
        Pointer device = allocate(POOL, 0, bytes);

        Call submitted = ok(transfer(host, device, bytes, -1, 0, SUBMIT_ASYNC, NO_SCOPE));
        long id = submitted.transferId();
        assertEquals(1.0, submitted.slots[CALLBACK_CALLS], "callback calls");
        assertEquals((double) id, submitted.slots[CALLBACK_ID], "callback transfer id");
        assertEquals(COMPLETED, (int) submitted.slots[CALLBACK_STATUS], "callback status");
        assertEquals(1.0, ok(control(IS_COMPLETE, id, 0, 0)).slots[0], "isComplete");
        assertEquals(0.0, ok(control(PENDING_COUNT, 0, 0, 0)).slots[0], "pendingCount");
        assertEquals(0.0, ok(control(CANCEL, id, 0, 0)).slots[0], "cancel of a finished transfer");

        Call waited = transferred(control(WAIT_FOR, id, 0, 0));
        assertEquals((double) id, waited.slots[1], "waitFor transfer id");
        assertArrayEquals(expected, readDevice(0, device, length));
        failed(control(WAIT_FOR, id, 0, 0), "unknown or was already collected");

        float[] second = iota(length, 100);
        Call async = transferred(transfer(pinned(second), device, bytes, -1, 0, ASYNC_TRANSFER, NO_SCOPE));
        assertEquals(1.0, async.slots[COMPLETE], "AsyncTransfer isComplete before wait");
        assertArrayEquals(second, readDevice(0, device, length));
    }

    @Test
    void submitAsyncReportsFailure() {
        long bytes = bytes(1024);
        Pointer device = allocate(POOL, 0, bytes);

        Call submitted = transfer(null, device, bytes, -1, 0, SUBMIT_ASYNC, NO_SCOPE);
        assertEquals(1.0, submitted.slots[CALLBACK_CALLS], "callback calls");
        assertEquals(FAILED, (int) submitted.slots[CALLBACK_STATUS], "callback status");
        Call waited = failed(control(WAIT_FOR, submitted.transferId(), 0, 0), "pointer is null");
        assertEquals(0.0, waited.slots[SUCCESS], "waitFor success of a failed transfer");
    }

    @Test
    void ndarrayCopyToDevice() {
        float[] expected = iota(2048, 0);
        INDArray source = hostCurrent(expected, 32, 64);
        INDArray target = hostCurrent(filled(2048, 0), 32, 64);
        makeDeviceCurrent(target, filled(2048, -1));

        transferred(copyArray(source, target, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE));
        assertArrayEquals(expected, values(target));
    }

    /** The source's device side is newer than its host side, so the copy must read the device side. */
    @Test
    void ndarrayCopyToDeviceReadsDeviceSource() {
        float[] expected = iota(256, 1);
        INDArray source = hostCurrent(filled(256, -7), 16, 16);
        makeDeviceCurrent(source, expected);
        INDArray target = hostCurrent(filled(256, -1), 16, 16);

        transferred(copyArray(source, target, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE));
        assertArrayEquals(expected, values(target));
    }

    /** Copying into a row view must write at the view's offset and keep the rest of the host-current base. */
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

    /** Dense F-order arrays are one block of bytes too, so they must copy like C-order ones in both directions. */
    @Test
    void ndarrayCopyFortranOrder() {
        float[] expected = iota(32, 1);
        INDArray source = hostCurrent('f', expected, 4, 8);
        INDArray target = hostCurrent('f', filled(32, -1), 4, 8);
        transferred(copyArray(source, target, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE));
        assertArrayEquals(expected, values(target));

        float[] deviceValues = iota(32, 100);
        INDArray deviceSource = hostCurrent('f', filled(32, -7), 4, 8);
        makeDeviceCurrent(deviceSource, deviceValues);
        INDArray hostTarget = hostCurrent('f', filled(32, -1), 4, 8);
        transferred(copyArray(deviceSource, hostTarget, 0, 0, COPY_TO_HOST, false, NO_SCOPE));
        assertArrayEquals(deviceValues, values(hostTarget));
    }

    /**
     * The destination has only a host buffer and no recorded write on either side. Copying into a view of it must
     * keep the host bytes the view does not cover.
     */
    @Test
    void ndarrayCopyToDeviceViewOfHostOnlyArray() {
        float[] untouched = iota(32, 1000);
        FloatPointer host = hostBuffer(untouched);
        // A zero-length shell given its host buffer afterwards: no write is recorded, so neither side is current.
        OpaqueDataBuffer storage = externalBuffer(0, null);
        ops.dbSetPrimaryBuffer(storage, host, 32);
        assertEquals(32, ops.dbBufferLength(storage));
        assertTrue(isNull(ops.dbSpecialBuffer(storage)));
        assertEquals(0, ops.dbDeviceId(storage));
        assertEquals(1, ops.dbLocality(storage), "the host side must not be marked current");
        INDArray row = Nd4j.create(DataType.FLOAT, 4, 8).getRow(1, true);
        assertEquals(8, row.offset());
        INDArray source = hostCurrent(iota(8, 1), 1, 8);

        double[] slots = new double[16];
        String error;
        try (OpaqueNDArray from = OpaqueNDArray.fromINDArrayUncached(source);
             OpaqueNDArray to = OpaqueNDArray.create(row.shapeInfoDataBuffer().opaqueBuffer(), storage, storage,
                     row.offset())) {
            error = ops.dtmCopyArray(from, to, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE, slots);
        }
        transferred(new Call(error, slots));
        assertFalse(isNull(ops.dbSpecialBuffer(storage)), "the copy must allocate the device side");

        float[] expected = untouched.clone();
        System.arraycopy(iota(8, 1), 0, expected, 8, 8);
        ops.dbSyncToPrimary(storage);
        assertArrayEquals(expected, read(host, 32));
    }

    @Test
    void ndarrayP2pCopy() {
        requireTwoDevices();
        float[] expected = iota(256, 10);
        INDArray source = hostCurrent(filled(256, -7), 16, 16);
        makeDeviceCurrent(source, expected);
        INDArray target;
        useDevice(1);
        try {
            target = hostCurrent(filled(256, -1), 16, 16);
        } finally {
            useDevice(0);
        }
        assertEquals(0, ops.dbDeviceId(source.data().opaqueBuffer()));
        assertEquals(1, ops.dbDeviceId(target.data().opaqueBuffer()));

        transferred(copyArray(source, target, 0, 1, P2P_COPY, false, NO_SCOPE));
        assertCurrentDevice(0);
        assertArrayEquals(expected, values(target));
    }

    /** Copying from another device's array must first wait for work queued on that device's launch stream. */
    @Test
    void ndarrayCopyFromAnotherDeviceWaitsForQueuedWork() {
        requireTwoDevices();
        int length = 1024;
        INDArray target = hostCurrent(filled(length, -1), length);
        INDArray source;
        useDevice(1);
        try {
            source = hostCurrent(filled(length, -7), length);
            makeDeviceCurrent(source, filled(length, 1));
            Pointer stream = ops.lcExecutionStream(ops.defaultLaunchContext());
            holdBack(1, stream);
            ops.memsetAsync(ops.dbSpecialBuffer(source.data().opaqueBuffer()), 0, bytes(length), 0, stream);
        } finally {
            useDevice(0);
        }
        assertEquals(1, ops.dbDeviceId(source.data().opaqueBuffer()));

        transferred(copyArray(source, target, 1, 0, COPY_TO_DEVICE, false, NO_SCOPE));
        assertArrayEquals(filled(length, 0), values(target));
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

        int rejected = 0;
        failed(copyArray(small, large, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE), "shapes differ");
        rejected++;
        failed(copyArray(small, doubles, 0, 0, COPY_TO_DEVICE, false, NO_SCOPE), "data types differ");
        rejected++;
        failed(copyArray(small, other, 0, -1, COPY_TO_DEVICE, false, NO_SCOPE), "the destination must be a device");
        rejected++;
        if (ops.getAvailableDevices() >= 2) {
            failed(copyArray(small, other, 0, 1, COPY_TO_DEVICE, false, NO_SCOPE), "belongs to device 0, not device 1");
            rejected++;
        }

        Call stats = ok(control(STATS, 0, 0, 0));
        assertEquals(rejected, (int) stats.slots[FAILURES], "failed");
        assertEquals(0.0, stats.slots[SUCCESSFUL], "successful");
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

    @Test
    void ndarrayCopyToHost() {
        float[] expected = iota(64, 2);
        INDArray source = hostCurrent(filled(64, -7), 8, 8);
        makeDeviceCurrent(source, expected);
        INDArray target = hostCurrent(filled(64, -1), 8, 8);

        transferred(copyArray(source, target, 0, 0, COPY_TO_HOST, false, NO_SCOPE));
        // Checked before values() syncs anything: the copy itself must leave the host side current.
        assertTrue(ops.dbLocality(target.data().opaqueBuffer()) <= 0, "the target's host side is not current");
        assertArrayEquals(expected, values(target));
    }

    @Test
    void ndarrayCopyToHostRefusedDuringDspReplay() {
        float[] expected = iota(64, 2);
        INDArray source = hostCurrent(filled(64, -7), 8, 8);
        makeDeviceCurrent(source, expected);
        INDArray target = hostCurrent(filled(64, -1), 8, 8);

        failed(copyArray(source, target, 0, 0, COPY_TO_HOST, false, DSP_REPLAY), "host sync was skipped");
        assertArrayEquals(filled(64, -1), values(target));

        transferred(copyArray(source, target, 0, 0, COPY_TO_HOST, false, NO_SCOPE));
        assertArrayEquals(expected, values(target));
    }

    @Test
    void copyBufferFromSourceWithoutStorageThrows() {
        // 32 bytes long, with neither a host nor a device allocation.
        OpaqueDataBuffer source = externalBuffer(8, null);
        ops.dbSetPrimaryBuffer(source, null, 8);
        assertEquals(8, ops.dbBufferLength(source));
        assertTrue(isNull(ops.dbPrimaryBuffer(source)) && isNull(ops.dbSpecialBuffer(source)));
        OpaqueDataBuffer target = dataBuffer(8);

        RuntimeException e = assertThrows(RuntimeException.class,
                () -> ops.dbCopyBufferFrom(target, source, 0, 0, 0));
        assertTrue(String.valueOf(e.getMessage()).contains("the source has no buffers"), e.getMessage());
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

    /** The source's device counter claims the newer copy, but only its host side exists. */
    @Test
    void copyBufferFromHostOnlySource() {
        float[] expected = iota(8, 1);
        OpaqueDataBuffer source = externalBuffer(8, hostBuffer(expected));
        ops.dbTickDeviceWrite(source);
        assertTrue(isNull(ops.dbSpecialBuffer(source)));
        OpaqueDataBuffer target = dataBuffer(8);
        assertFalse(isNull(ops.dbSpecialBuffer(target)));

        assertDoesNotThrow(() -> ops.dbCopyBufferFrom(target, source, 0, 0, 0));
        assertNoNativeError();
        int device = ops.dbDeviceId(target);
        ok(control(DEVICE_SYNCHRONIZE, 0, device, -1));
        assertArrayEquals(expected, readDevice(device, ops.dbSpecialBuffer(target), 8));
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

    @Test
    void transferStats() {
        ok(control(RESET_STATS, 0, 0, 0));
        int length = 1024;
        long bytes = bytes(length);
        FloatPointer host = pinned(iota(length, 0));
        Pointer device = allocate(POOL, 0, bytes);
        for (int i = 0; i < 10; i++) {
            transferred(transfer(host, device, bytes, -1, 0, TRANSFER, NO_SCOPE));
            transferred(transfer(device, host, bytes, 0, -1, TRANSFER, NO_SCOPE));
        }

        Call stats = ok(control(STATS, 0, 0, 0));
        assertEquals(20.0, stats.slots[TOTAL], "total");
        assertEquals(20.0, stats.slots[SUCCESSFUL], "successful");
        assertEquals(0.0, stats.slots[FAILURES], "failed");
        assertTrue(stats.slots[BYTES] > 0, "bytes");
        assertTrue(stats.slots[AVERAGE_BANDWIDTH] > 0, "average bandwidth");
    }

    @Test
    void bandwidthTrackingCanBeDisabled() {
        ok(control(BANDWIDTH_TRACKING, 0, 0, 0));
        try {
            ok(control(RESET_STATS, 0, 0, 0));
            int length = 64 * 1024;
            long bytes = bytes(length);
            FloatPointer host = hostBuffer(iota(length, 0));
            Pointer device = allocate(POOL, 0, bytes);

            Call upload = transferred(transfer(host, device, bytes, -1, 0, TRANSFER, NO_SCOPE));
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
    void benchmarkBandwidth() {
        long size = 64L << 20;
        assertBenchmarkRecorded(size, -1, 0, "host to device");
        assertBenchmarkRecorded(size, 0, -1, "device to host");
        if (ops.getAvailableDevices() >= 2) {
            assertBenchmarkRecorded(size, 0, 1, "device to device");
        }
        assertEquals(0.0, ok(control(P2P_BANDWIDTH, 0, 1000, 1001)).slots[0], "a pair never benchmarked");
    }

    @Test
    void synchronizeDevice() {
        ok(control(SYNCHRONIZE_DEVICE, 0, 0, 0));
    }

    @Test
    void synchronizeAll() {
        ok(control(SYNCHRONIZE_ALL, 0, 0, 0));
    }

    /** Allocating and freeing on another device must leave the caller's device current. */
    @Test
    void deviceMemoryOnAnotherDevice() {
        requireTwoDevices();
        Pointer memory = ops.dtmAllocate(POOL, 1, 4096);
        assertFalse(isNull(memory), "allocateDeviceMemory returned null");
        boolean released = false;
        try {
            assertCurrentDevice(0);
            Call attributes = ok(control(POINTER_ATTRIBUTES, memory.address(), 0, 0));
            assertEquals(CUDA_MEMORY_TYPE_DEVICE, (int) attributes.slots[0], "memory type");
            assertEquals(1, (int) attributes.slots[1], "device");

            useDevice(0);
            ops.dtmRelease(POOL, 1, memory);
            released = true;
            assertCurrentDevice(0);
        } finally {
            if (!released) {
                ops.dtmRelease(POOL, 1, memory);
            }
        }
    }

    @Test
    void estimateTransferTime() {
        long size = 1L << 30;
        assertTrue(ok(control(ESTIMATE_TRANSFER_TIME, size, -1, 0)).slots[0] > 0, "host to device");
        assertTrue(ok(control(ESTIMATE_TRANSFER_TIME, size, 0, -1)).slots[0] > 0, "device to host");
        if (ops.getAvailableDevices() >= 2) {
            assertTrue(ok(control(ESTIMATE_TRANSFER_TIME, size, 0, 1)).slots[0] > 0, "device to device");
        }
    }

    /** A benchmark must measure a positive bandwidth and record it as the pair's getP2PBandwidth. */
    private void assertBenchmarkRecorded(long size, int source, int target, String pair) {
        double measured = ok(control(BENCHMARK_BANDWIDTH, size, source, target)).slots[0];
        assertTrue(measured > 0, pair);
        assertEquals(measured, ok(control(P2P_BANDWIDTH, 0, source, target)).slots[0], pair + " recorded");
    }

    /** A transfer and a device synchronization in {@code scope} must both be refused without breaking the scope. */
    private void assertRefusedDuring(int scope, FloatPointer host, Pointer device, long bytes) {
        Call refused = failed(transfer(host, device, bytes, -1, 0, TRANSFER, scope), REFUSED);
        assertFalse(refused.error.contains(END_CAPTURE_FAILED), refused.error);

        RuntimeException e = assertThrows(RuntimeException.class,
                () -> control(SYNCHRONIZE_DEVICE, 0, 0, 0, scope));
        String message = String.valueOf(e.getMessage());
        assertTrue(message.contains(NOT_SYNCHRONIZED), message);
        assertFalse(message.contains(END_CAPTURE_FAILED), message);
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

    private void requireTwoDevices() {
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two CUDA devices");
    }

    /** Moves both ND4J's thread affinity and the native current device. */
    private void useDevice(int device) {
        Nd4j.getAffinityManager().setDeviceForCurrentThread(device);
        assertEquals(1, ops.setDevice(device));
    }

    private void assertCurrentDevice(int expected) {
        Call current = ok(control(CURRENT_DEVICE, 0, 0, 0));
        assertEquals(expected, (int) current.slots[0], "cudaGetDevice");
        assertEquals(expected, (int) current.slots[1], "AffinityManager::currentDeviceId");
    }

    private void assertNoNativeError() {
        assertEquals(0, ops.lastErrorCode(), ops.lastErrorMessage());
    }

    private void clearLastErrorOnEveryDevice() {
        int current = ops.getDevice();
        for (int device = 0; device < ops.getAvailableDevices(); device++) {
            ops.setDevice(device);
            ops.clearLastError();
        }
        ops.setDevice(current);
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

    /** Pageable host memory holding {@code values}. */
    private FloatPointer hostBuffer(float[] values) {
        FloatPointer pointer = new FloatPointer(values.length);
        pointer.put(values);
        cleanups.push(pointer::deallocate);
        return pointer;
    }

    /** Copies {@code values} into memory on {@code device} with the hooks' raw cudaMemcpy. */
    private void writeDevice(int device, Pointer target, float[] values) {
        ok(transfer(hostBuffer(values), target, bytes(values.length), device, device, RAW_COPY, NO_SCOPE));
    }

    /** Reads memory on {@code device} with the hooks' raw cudaMemcpy. */
    private float[] readDevice(int device, Pointer source, int length) {
        FloatPointer host = hostBuffer(new float[length]);
        ok(transfer(source, host, bytes(length), device, device, RAW_COPY, NO_SCOPE));
        return read(host, length);
    }

    /**
     * Queues memsets of a scratch buffer on {@code stream}, a launch stream of the current device {@code device}, so
     * work queued after them stays pending for tens of milliseconds.
     */
    private void holdBack(int device, Pointer stream) {
        Pointer scratch = allocate(RAW, device, HOLD_BACK_BYTES);
        for (int i = 0; i < HOLD_BACK_FILLS; i++) {
            ops.memsetAsync(scratch, i, HOLD_BACK_BYTES, 0, stream);
        }
        assertNoNativeError();
    }

    /** A float buffer of {@code length} elements with only its device side allocated. */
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

    /** A float array holding {@code values} whose host side is its only current copy. */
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
            // The upload is queued on the launch context's stream; the raw copy below is not ordered after it.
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

    /** The array's elements, read from its host side after syncing it there. */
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
