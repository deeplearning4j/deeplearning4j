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
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueLaunchContext;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * A thread's first CUDA op on a device creates that device's launch context buffers, among them the reduction
 * buffer, whose word at {@code tc[16384]} is the last-block ticket of every multi-block full reduction, and the
 * allocation buffer. Both come from the CUDA pool, which hands out memory that arrays and other threads' buffers
 * used before. A reduction resets the ticket only when it completes, so a stale non-zero ticket means no block
 * finalizes and the result is never written: the thread's first full sum returns the zero-filled result
 * (WorkspaceInferenceSessionTest.testConcurrentWorkspaceScoping read 0.0 at iteration 0 this way).
 */
@Tag("cuda-only")
@Isolated("Fills a pool chunk with stale bytes and creates a thread whose launch context takes memory from it")
public class CudaLaunchContextScratchTest {
    // Size of the reduction and allocation buffers of a launch context (ContextBuffers::initialize).
    private static final long SCRATCH_BYTES = 8L << 20;
    // Byte offset of the reduction ticket, tc[16384] of the reduction buffer read as unsigned ints.
    private static final int TICKET_OFFSET = 16384 * Integer.BYTES;
    // Room for both buffers of the new launch context, whatever the pool's placement and padding.
    private static final long CHUNK_BYTES = 8 * SCRATCH_BYTES;
    private static final long ANCHOR_BYTES = 4096;
    private static final int STALE = 0xFF;
    private static final long ELEMENTS = 1L << 20;
    // memcpySync flag of a device-to-host copy.
    private static final int DEVICE_TO_HOST = 2;
    private static final Duration NATIVE_CALL_TIMEOUT = Duration.ofSeconds(120);

    private NativeOps ops;

    @BeforeEach
    void setUp() {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend")));
        NativeOps deviceOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(deviceOps.getAvailableDevices() >= 1, "Needs a CUDA device");
        ops = deviceOps;
    }

    /**
     * Leaves a freed pool chunk full of 0xFF bytes, kept from being trimmed by one live block, then has a new
     * thread create its device 0 launch context, which takes its buffers from that chunk. Both buffers must read
     * zero before the thread's first kernel, and the thread's first full sum must be right.
     */
    @Test
    void aNewThreadsScratchBuffersStartZeroed() {
        assertTimeoutPreemptively(NATIVE_CALL_TIMEOUT, () -> {
            assertEquals(1, ops.setDevice(0));
            Pointer stream = ops.lcExecutionStream(ops.defaultLaunchContext());
            Pointer chunk = deviceMemory(CHUNK_BYTES);
            long chunkStart = chunk.address();
            Pointer anchor = null;
            ExecutorService fresh = Executors.newSingleThreadExecutor();
            try {
                ops.memsetAsync(chunk, STALE, CHUNK_BYTES, 0, stream);
                ops.freeDevice(chunk, 0);
                // Taken from the freed chunk on the stream that freed it: while it lives, trimming the pool
                // cannot release the chunk, so the stale bytes stay in the memory the pool hands out next.
                anchor = deviceMemory(ANCHOR_BYTES);
                ops.streamSynchronize(stream);
                assertNoNativeError();
                assertTrue(anchor.address() >= chunkStart && anchor.address() < chunkStart + CHUNK_BYTES,
                        "The pool must take the anchor from the freed chunk");

                Scratch scratch = onThread(fresh, () -> {
                    Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
                    OpaqueLaunchContext context = ops.defaultLaunchContext();
                    Pointer reduction = ops.lcReductionPointer(context);
                    Pointer allocation = ops.lcAllocationPointer(context);
                    ByteBuffer reductionBytes = readDevice(reduction);
                    ByteBuffer allocationBytes = readDevice(allocation);
                    // The thread's first reduction, on the buffers just read.
                    double sum = Nd4j.ones(DataType.FLOAT, ELEMENTS).sumNumber().doubleValue();
                    return new Scratch(reduction.address(), allocation.address(),
                            Integer.toUnsignedLong(reductionBytes.getInt(TICKET_OFFSET)),
                            nonZeroBytes(reductionBytes), nonZeroBytes(allocationBytes), sum);
                });

                assertTrue(scratch.reductionAddress >= chunkStart
                                && scratch.reductionAddress + SCRATCH_BYTES <= chunkStart + CHUNK_BYTES,
                        "The new thread's reduction buffer must come from the stale chunk, or this test checks"
                                + " nothing: chunk " + Long.toHexString(chunkStart) + ", reduction buffer "
                                + Long.toHexString(scratch.reductionAddress));
                assertAll(
                        () -> assertEquals(0L, scratch.ticket, "Reduction ticket of the new launch context"),
                        () -> assertEquals(0L, scratch.reductionNonZero,
                                "Non-zero bytes in the new launch context's reduction buffer"),
                        () -> assertEquals(0L, scratch.allocationNonZero,
                                "Non-zero bytes in the new launch context's allocation buffer, at "
                                        + Long.toHexString(scratch.allocationAddress)),
                        () -> assertEquals(ELEMENTS, scratch.firstSum, 0.0, "The new thread's first full sum"));
            } finally {
                fresh.shutdown();
                ops.streamSynchronize(stream);
                if (anchor != null) {
                    ops.freeDevice(anchor, 0);
                }
                ops.clearLastError();
            }
        });
    }

    /** What the new thread saw: its buffers' addresses and contents before its first kernel, and its first sum. */
    private static final class Scratch {
        final long reductionAddress;
        final long allocationAddress;
        final long ticket;
        final long reductionNonZero;
        final long allocationNonZero;
        final double firstSum;

        Scratch(long reductionAddress, long allocationAddress, long ticket, long reductionNonZero,
                long allocationNonZero, double firstSum) {
            this.reductionAddress = reductionAddress;
            this.allocationAddress = allocationAddress;
            this.ticket = ticket;
            this.reductionNonZero = reductionNonZero;
            this.allocationNonZero = allocationNonZero;
            this.firstSum = firstSum;
        }
    }

    /** Device memory from the pool, allocated on the current device's launch stream. */
    private Pointer deviceMemory(long bytes) {
        Pointer pointer = ops.mallocDevice(bytes, ops.getDevice(), 0);
        assertFalse(pointer == null || pointer.isNull(), ops::lastErrorMessage);
        return pointer;
    }

    /** A launch context buffer, copied to the host. */
    private ByteBuffer readDevice(Pointer device) {
        assertFalse(device == null || device.isNull(), "The launch context has no buffer: " + ops.lastErrorMessage());
        byte[] bytes = new byte[(int) SCRATCH_BYTES];
        try (BytePointer staging = new BytePointer(SCRATCH_BYTES)) {
            assertEquals(1, ops.memcpySync(staging, device, SCRATCH_BYTES, DEVICE_TO_HOST, null), ops::lastErrorMessage);
            staging.get(bytes);
        }
        return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
    }

    private void assertNoNativeError() {
        assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
    }

    private static long nonZeroBytes(ByteBuffer bytes) {
        long count = 0;
        for (int i = 0; i < bytes.capacity(); i++) {
            if (bytes.get(i) != 0) {
                count++;
            }
        }
        return count;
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
}
