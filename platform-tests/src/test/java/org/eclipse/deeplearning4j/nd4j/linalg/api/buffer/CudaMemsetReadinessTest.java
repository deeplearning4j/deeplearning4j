/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.time.Duration;
import java.util.Arrays;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The CUDA pool hands a freed block straight back on the stream that freed it, while the previous owner's writes are
 * still queued there. A memset issued on any other stream must wait until the allocation is ready, or the previous
 * owner's queued write lands on top of it. One test per memset path of NativeOps, plus the failures a memset must
 * report to its caller, which treats 0 as failure.
 */
@Tag("cuda-only")
@Isolated("Changes the native thread's CUDA device and clears native error state")
public class CudaMemsetReadinessTest {
    // memcpySync flag of a device-to-host copy.
    private static final int DEVICE_TO_HOST = 2;
    private static final int BLOCK = 4096;
    private static final int PREVIOUS_OWNER_FILL = 0xAA;
    private static final int FILL = 0x55;
    // Memsets that keep a launch stream busy for tens of milliseconds (about 17 ms on an RTX 4090), so the previous
    // owner's fill queued behind them is still pending when the memset under test runs.
    private static final long HOLD_BACK_BYTES = 256L << 20;
    private static final int HOLD_BACK_FILLS = 64;
    // Launch streams are per thread, so each test runs its native calls on one timeout thread.
    private static final Duration NATIVE_CALL_TIMEOUT = Duration.ofSeconds(60);

    private NativeOps ops;

    /** Fills a block of device 0 memory with {@link #FILL}. */
    @FunctionalInterface
    private interface Memset {
        void fill(Pointer block) throws Exception;
    }

    @BeforeEach
    void setUp() {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend")));
        NativeOps deviceOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(deviceOps.getAvailableDevices() >= 1, "Needs a CUDA device");
        ops = deviceOps;
    }

    /** CudaMemoryManager and CudaWorkspace zero new memory this way, on the launch context's copy stream. */
    @Test
    void memsetAsyncOnAnotherStreamWaitsForTheAllocation() {
        runWithinTimeout(() -> assertFillLandsLast(block -> {
            Pointer copyStream = ops.lcCopyStream(ops.defaultLaunchContext());
            ops.memsetAsync(block, FILL, BLOCK, 0, copyStream);
            ops.streamSynchronize(copyStream);
        }));
    }

    /** BaseCudaDataBuffer zeroes device memory this way, on the calling thread's launch stream. */
    @Test
    void memsetSyncFromAnotherThreadWaitsForTheAllocation() throws Exception {
        ExecutorService other = Executors.newSingleThreadExecutor();
        try {
            // Set the other thread's launch context up first, so none of that work runs inside the hold-back.
            onThread(other, () -> launchStream(0));
            runWithinTimeout(() -> assertFillLandsLast(block -> onThread(other, () -> {
                try {
                    ops.memsetSync(block, FILL, BLOCK, 0, null);
                    ops.streamSynchronize(launchStream(0));
                    assertNoNativeError();
                } finally {
                    clearLastErrorOnEveryDevice();
                }
                return null;
            })));
        } finally {
            other.shutdown();
        }
    }

    /** A pointer owned by another device is filled on the owning device's per-thread stream. */
    @Test
    void memsetSyncFromAnotherDeviceWaitsForTheAllocation() {
        requireTwoDevices();
        runWithinTimeout(() -> {
            launchStream(1);
            assertFillLandsLast(block -> {
                assertEquals(1, ops.setDevice(1));
                try {
                    ops.memsetSync(block, FILL, BLOCK, 0, null);
                    assertNoNativeError();
                } finally {
                    ops.setDevice(0);
                }
            });
        });
    }

    /** A pointer owned by another device is filled on the owning device's per-thread stream, not the given one. */
    @Test
    void memsetAsyncFromAnotherDeviceWaitsForTheAllocation() {
        requireTwoDevices();
        runWithinTimeout(() -> {
            Pointer device1Stream = launchStream(1);
            assertFillLandsLast(block -> {
                assertEquals(1, ops.setDevice(1));
                try {
                    ops.memsetAsync(block, FILL, BLOCK, 0, device1Stream);
                    assertNoNativeError();
                } finally {
                    ops.setDevice(0);
                }
            });
        });
    }

    /** CUDA refuses a memset on a stream of another device and leaves the memory unchanged. */
    @Test
    void memsetAsyncOnAnotherDevicesStreamReportsTheFailure() {
        requireTwoDevices();
        runWithinTimeout(() -> {
            Pointer device0Stream = launchStream(0);
            Pointer stream = launchStream(1);
            Pointer block = deviceMemory(BLOCK);
            try {
                ops.memsetAsync(block, PREVIOUS_OWNER_FILL, BLOCK, 0, stream);
                ops.streamSynchronize(stream);
                assertNoNativeError();

                assertEquals(0, ops.memsetAsync(block, FILL, BLOCK, 0, device0Stream),
                        "memsetAsync must report the failure");
                assertNotEquals(0, ops.lastErrorCode(), "The failure must be left in the native error state");
                ops.clearLastError();
                ops.streamSynchronize(device0Stream);
                assertArrayEquals(filled(BLOCK, PREVIOUS_OWNER_FILL), readDevice(block),
                        "A refused memset must not write");
            } finally {
                ops.streamSynchronize(stream);
                ops.freeDevice(block, 1);
                ops.setDevice(0);
                clearLastErrorOnEveryDevice();
            }
        });
    }

    /** The pool knows the size of each allocation, so a memset that runs past the end is refused. */
    @Test
    void memsetSyncPastTheEndOfAnAllocationReportsTheFailure() {
        runWithinTimeout(() -> {
            Pointer stream = launchStream(0);
            Pointer block = deviceMemory(BLOCK);
            try {
                ops.memsetAsync(block, PREVIOUS_OWNER_FILL, BLOCK, 0, stream);
                ops.streamSynchronize(stream);
                assertNoNativeError();

                // mallocDevice pads each allocation by 8 bytes, so this runs past the end of the allocation.
                assertEquals(0, ops.memsetSync(block, FILL, BLOCK + 64, 0, null), "memsetSync must report the failure");
                assertNotEquals(0, ops.lastErrorCode(), "The failure must be left in the native error state");
                ops.clearLastError();
                ops.streamSynchronize(stream);
                assertArrayEquals(filled(BLOCK, PREVIOUS_OWNER_FILL), readDevice(block),
                        "A refused memset must not write");
            } finally {
                ops.streamSynchronize(stream);
                ops.freeDevice(block, 0);
                clearLastErrorOnEveryDevice();
            }
        });
    }

    /**
     * Frees a device 0 block whose fill with {@link #PREVIOUS_OWNER_FILL} is still queued behind a hold-back on this
     * thread's launch stream, takes the same block back from the pool, runs {@code memset} on it, and checks that the
     * block ends up holding {@link #FILL}.
     */
    private void assertFillLandsLast(Memset memset) throws Exception {
        Pointer stream = launchStream(0);
        Pointer scratch = deviceMemory(HOLD_BACK_BYTES);
        Pointer block = null;
        try {
            Pointer previous = deviceMemory(BLOCK);
            holdBack(scratch, stream);
            ops.memsetAsync(previous, PREVIOUS_OWNER_FILL, BLOCK, 0, stream);
            ops.freeDevice(previous, 0);
            block = deviceMemory(BLOCK);
            assertEquals(previous.address(), block.address(),
                    "The pool must hand the freed block back on the stream that freed it");

            memset.fill(block);
            ops.streamSynchronize(stream);
            assertNoNativeError();
            assertArrayEquals(filled(BLOCK, FILL), readDevice(block),
                    "The memset must wait for the previous owner's queued fill");
        } finally {
            ops.streamSynchronize(stream);
            if (block != null) {
                ops.freeDevice(block, 0);
            }
            ops.freeDevice(scratch, 0);
            clearLastErrorOnEveryDevice();
        }
    }

    /** This thread's launch stream on {@code device}, which is left current. */
    private Pointer launchStream(int device) {
        assertEquals(1, ops.setDevice(device));
        return ops.lcExecutionStream(ops.defaultLaunchContext());
    }

    /** Device memory from the pool, allocated on the current device's launch stream. */
    private Pointer deviceMemory(long bytes) {
        Pointer pointer = ops.mallocDevice(bytes, ops.getDevice(), 0);
        assertFalse(pointer == null || pointer.isNull(), ops::lastErrorMessage);
        return pointer;
    }

    /** Queues memsets of {@code scratch} on {@code stream}, so work queued after them stays pending. */
    private void holdBack(Pointer scratch, Pointer stream) {
        for (int i = 0; i < HOLD_BACK_FILLS; i++) {
            ops.memsetAsync(scratch, i, HOLD_BACK_BYTES, 0, stream);
        }
        assertNoNativeError();
    }

    private byte[] readDevice(Pointer device) {
        byte[] bytes = new byte[BLOCK];
        try (BytePointer staging = new BytePointer(BLOCK)) {
            assertEquals(1, ops.memcpySync(staging, device, BLOCK, DEVICE_TO_HOST, null), ops::lastErrorMessage);
            staging.get(bytes);
        }
        return bytes;
    }

    private void requireTwoDevices() {
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two CUDA devices");
    }

    /** The current device's native error state. */
    private void assertNoNativeError() {
        assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
    }

    // The native error state is kept per thread and per device.
    private void clearLastErrorOnEveryDevice() {
        int current = ops.getDevice();
        for (int device = 0; device < ops.getAvailableDevices(); device++) {
            ops.setDevice(device);
            ops.clearLastError();
        }
        ops.setDevice(current);
    }

    private static void runWithinTimeout(Executable body) {
        assertTimeoutPreemptively(NATIVE_CALL_TIMEOUT, body);
    }

    /** Runs {@code call} on {@code thread} and rethrows what it threw. */
    private static <T> T onThread(ExecutorService thread, Callable<T> call) throws Exception {
        try {
            return thread.submit(call).get();
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof Exception) {
                throw (Exception) cause;
            }
            if (cause instanceof Error) {
                throw (Error) cause;
            }
            throw e;
        }
    }

    private static byte[] filled(int length, int value) {
        byte[] bytes = new byte[length];
        Arrays.fill(bytes, (byte) value);
        return bytes;
    }
}
