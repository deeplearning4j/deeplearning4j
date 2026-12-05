/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.util.Arrays;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Raw and captured copies must preserve offsets, source actuality and destination device ownership. */
@Tag("cuda-only")
@Isolated("Changes native thread device")
public class CudaDataBufferCopyTest {
    // About 1 MiB, so a pool allocation would visibly move the device counter.
    private static final int FAILOVER_LENGTH = (1 << 18) + 3;
    // memcpySync/memcpyAsync flags values of a device-to-host and a device-to-device copy.
    private static final int DEVICE_TO_HOST = 2;
    private static final int DEVICE_TO_DEVICE = 3;
    // dbCaptureAndReplay operations. The copy tests pass 0 (DataBuffer::memcpy) or 1 (copyBufferFrom).
    private static final int CAPTURED_SET_TO_ZERO = 2;
    private static final int CAPTURED_SYNC_TO_SPECIAL = 3;
    private static final int CAPTURED_COPY_FROM_HOST = 4;
    private static final int CAPTURED_EXPANSION = 5;
    private static final int CAPTURED_RAW_COPY = 6;
    private static final int CAPTURED_PER_THREAD_RAW_COPY = 7;
    // Drives NativeOps.dbAsyncCrossDeviceCopy itself (not the legacy memcpyAsync path operations
    // 6/7 use) through the same capture/replay harness.
    private static final int CAPTURED_ASYNC_CROSS_DEVICE = 8;

    @ParameterizedTest
    @CsvSource({"0,1,false", "1,0,false", "0,0,false", "1,1,false",
            "0,1,true", "1,0,true", "0,0,true", "1,1,true"})
    void specialCopyPreservesOffsetsAcrossDevices(int sourceDevice, int targetDevice, boolean callerOnSource) {
        copy(sourceDevice, targetDevice, false, callerOnSource);
    }

    @ParameterizedTest
    @CsvSource({"0,1,false", "1,0,false", "0,0,false", "1,1,false",
            "0,1,true", "1,0,true", "0,0,true", "1,1,true"})
    void primaryCopyUsesHostPointer(int sourceDevice, int targetDevice, boolean callerOnSource) {
        copy(sourceDevice, targetDevice, true, callerOnSource);
    }

    /**
     * Without peer access, pool failover serves an allocation from host-resident memory tagged with
     * the requesting device. Pool memory is addressable only from its own device, so copies between
     * the two must be issued from the pool buffer's device whichever device the caller is on.
     */
    @ParameterizedTest
    @CsvSource({"0,1,false", "1,0,false", "0,1,true", "1,0,true", "0,0,false", "1,1,false"})
    void copiesBetweenPoolAndHostResidentFailoverMemory(int sourceDevice, int targetDevice, boolean callerOnSource) {
        NativeOps ops = failoverOps();
        int original = ops.getDevice();
        float[] input = ramp(17);
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        OpaqueDataBuffer back = null;
        try {
            assertEquals(1, ops.setDevice(sourceDevice));
            source = deviceBuffer(ops, input);

            assertEquals(1, ops.setDevice(targetDevice));
            target = failoverBuffer(ops, FAILOVER_LENGTH);
            float[] expected = new float[FAILOVER_LENGTH];
            Arrays.fill(expected, -99f);
            new FloatPointer(ops.dbPrimaryBuffer(target)).put(expected);
            // Left host-actual: the copy itself writes the failover memory and keeps the untouched bytes.
            ops.dbTickHostWrite(target);
            long address = ops.dbSpecialBuffer(target).address();
            int callerDevice = callerOnSource ? sourceDevice : targetDevice;
            assertEquals(1, ops.setDevice(callerDevice));

            ops.copyBuffer(target, 11, source, 2, 3);
            assertEquals(callerDevice, ops.getDevice());
            assertEquals(targetDevice, ops.dbDeviceId(target));
            assertEquals(address, ops.dbSpecialBuffer(target).address());
            ops.dbSyncToPrimary(target);
            System.arraycopy(input, 2, expected, 3, 11);
            assertArrayEquals(expected, primary(ops, target, expected.length), 0f);

            // And from host-resident memory back into pool memory.
            assertEquals(1, ops.setDevice(sourceDevice));
            float[] restored = new float[input.length];
            Arrays.fill(restored, -7f);
            back = deviceBuffer(ops, restored);
            assertEquals(1, ops.setDevice(callerDevice));
            ops.copyBuffer(back, 11, target, 3, 2);
            assertEquals(callerDevice, ops.getDevice());
            assertEquals(sourceDevice, ops.dbDeviceId(back));
            ops.dbSyncToPrimary(back);
            System.arraycopy(input, 2, restored, 2, 11);
            assertArrayEquals(restored, primary(ops, back, restored.length), 0f);
        } finally {
            ops.clearLastError();
            release(ops, back, sourceDevice);
            release(ops, target, targetDevice);
            release(ops, source, sourceDevice);
            ops.setDevice(original);
        }
    }

    /**
     * Synchronizing host-resident failover memory keeps it: every device can address it, and
     * re-allocating it would charge the pool the failover avoided.
     */
    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void syncToSpecialKeepsHostResidentFailoverMemory(int device) {
        NativeOps ops = failoverOps();
        Environment env = Nd4j.getEnvironment();
        int original = ops.getDevice();
        float[] input = ramp(FAILOVER_LENGTH);
        OpaqueDataBuffer buffer = null;
        try {
            assertEquals(1, ops.setDevice(device));
            buffer = failoverBuffer(ops, FAILOVER_LENGTH);
            long address = ops.dbSpecialBuffer(buffer).address();
            long counter = env.getDeviceCounter(device);
            new FloatPointer(ops.dbPrimaryBuffer(buffer)).put(input);
            ops.dbTickHostWrite(buffer);
            ops.dbSyncToSpecial(buffer);
            assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
            assertEquals(address, ops.dbSpecialBuffer(buffer).address(), "synchronization must keep the failover memory");
            assertEquals(device, ops.dbDeviceId(buffer));
            assertHostResident(env, device, counter, FAILOVER_LENGTH);

            // Only the failover memory holds the values now.
            new FloatPointer(ops.dbPrimaryBuffer(buffer)).put(new float[FAILOVER_LENGTH]);
            assertArrayEquals(input, readSpecial(ops, buffer, FAILOVER_LENGTH), 0f);
        } finally {
            ops.clearLastError();
            release(ops, buffer, device);
            ops.setDevice(original);
        }
    }

    /**
     * Raw copies route by placement too: pool memory on two devices needs the peer API, whichever
     * device the caller is on. An asynchronous caller passes its own device's stream.
     */
    @ParameterizedTest
    @CsvSource({"0,1,false,false", "1,0,false,false", "0,1,false,true", "1,0,false,true",
            "0,1,true,false", "1,0,true,false", "0,1,true,true", "1,0,true,true"})
    void rawCopiesBetweenPoolsOnTwoDevices(int sourceDevice, int targetDevice, boolean async, boolean callerOnSource) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        float[] input = ramp(17);
        float[] filler = new float[input.length];
        Arrays.fill(filler, -99f);
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        try {
            assertEquals(1, ops.setDevice(sourceDevice));
            source = deviceBuffer(ops, input);
            assertEquals(1, ops.setDevice(targetDevice));
            target = deviceBuffer(ops, filler);
            assertEquals(1, ops.setDevice(callerOnSource ? sourceDevice : targetDevice));

            rawCopy(ops, target, source, input.length * 4L, async);
            assertArrayEquals(input, readSpecial(ops, target, input.length), 0f);
        } finally {
            ops.clearLastError();
            release(ops, target, targetDevice);
            release(ops, source, sourceDevice);
            ops.setDevice(original);
        }
    }

    /**
     * A raw copy between pool memory and host-resident failover memory is issued from the pool
     * memory's device, also when the caller is on the device the failover memory is tagged with.
     */
    @ParameterizedTest
    @CsvSource({"0,1,false,false", "1,0,false,false", "0,1,false,true", "1,0,false,true",
            "0,1,true,false", "1,0,true,false", "0,1,true,true", "1,0,true,true"})
    void rawCopiesBetweenPoolAndHostResidentFailoverMemory(int sourceDevice, int targetDevice, boolean async,
                                                           boolean callerOnSource) {
        NativeOps ops = failoverOps();
        int original = ops.getDevice();
        float[] input = ramp(17);
        float[] filler = new float[input.length];
        Arrays.fill(filler, -99f);
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        OpaqueDataBuffer back = null;
        try {
            assertEquals(1, ops.setDevice(sourceDevice));
            source = deviceBuffer(ops, input);
            back = deviceBuffer(ops, filler);
            assertEquals(1, ops.setDevice(targetDevice));
            target = failoverBuffer(ops, FAILOVER_LENGTH);
            assertEquals(1, ops.setDevice(callerOnSource ? sourceDevice : targetDevice));

            rawCopy(ops, target, source, input.length * 4L, async);
            assertArrayEquals(input, readSpecial(ops, target, input.length), 0f);
            // And from host-resident memory back into pool memory.
            rawCopy(ops, back, target, input.length * 4L, async);
            assertArrayEquals(input, readSpecial(ops, back, input.length), 0f);
        } finally {
            ops.clearLastError();
            release(ops, back, sourceDevice);
            release(ops, target, targetDevice);
            release(ops, source, sourceDevice);
            ops.setDevice(original);
        }
    }

    /** Without a stream, an asynchronous raw copy runs on the per-thread stream, as a synchronous one does. */
    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void rawAsyncCopyWithoutAStreamRunsOnThePerThreadStream(int device) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        float[] input = ramp(17);
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        try {
            assertEquals(1, ops.setDevice(device));
            source = deviceBuffer(ops, input);
            target = deviceBuffer(ops, filled(input.length, -99f));
            awaitUploads(ops);
            ops.clearLastError();

            assertEquals(1, ops.memcpyAsync(ops.dbSpecialBuffer(target), ops.dbSpecialBuffer(source),
                    input.length * 4L, DEVICE_TO_DEVICE, null), ops::lastErrorMessage);
            // Queued behind the copy on the same per-thread stream, which it synchronizes.
            assertEquals(1, ops.memcpySync(ops.dbPrimaryBuffer(target), ops.dbSpecialBuffer(target),
                    input.length * 4L, DEVICE_TO_HOST, null), ops::lastErrorMessage);
            assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
            assertArrayEquals(input, primary(ops, target, input.length), 0f);
        } finally {
            ops.clearLastError();
            release(ops, target, device);
            release(ops, source, device);
            ops.setDevice(original);
        }
    }

    /**
     * Expansion re-allocates on the caller's device. When that allocation fails over to
     * host-resident memory, the contents still live in pool memory on the buffer's old device and
     * are copied from there.
     */
    @ParameterizedTest
    @CsvSource({"0,1", "1,0"})
    void expansionCopiesPoolMemoryIntoHostResidentFailoverMemory(int sourceDevice, int callerDevice) {
        NativeOps ops = failoverOps();
        Environment env = Nd4j.getEnvironment();
        int original = ops.getDevice();
        float[] input = ramp(17);
        OpaqueDataBuffer buffer = null;
        try {
            assertEquals(1, ops.setDevice(sourceDevice));
            buffer = deviceBuffer(ops, input);
            // Only the pool memory holds the values, so expansion has to copy it.
            new FloatPointer(ops.dbPrimaryBuffer(buffer)).put(new float[input.length]);
            ops.dbTickDeviceWrite(buffer);

            assertEquals(1, ops.setDevice(callerDevice));
            initializePool(ops);
            long counter = env.getDeviceCounter(callerDevice);
            env.setMaxDeviceMemory(1L);
            try {
                ops.dbExpand(buffer, FAILOVER_LENGTH);
            } finally {
                env.setMaxDeviceMemory(-1L);
            }
            assertEquals(callerDevice, ops.getDevice());
            assertEquals(callerDevice, ops.dbDeviceId(buffer), "expansion moves the buffer to the caller's device");
            assertHostResident(env, callerDevice, counter, FAILOVER_LENGTH);
            ops.dbSyncToPrimary(buffer);
            assertArrayEquals(input, primary(ops, buffer, input.length), 0f);
        } finally {
            ops.clearLastError();
            if (buffer != null) release(ops, buffer, ops.dbDeviceId(buffer));
            ops.setDevice(original);
        }
    }

    /**
     * A capturing stream rejects the peer API, so a captured copy between pool memory on two devices
     * takes two hops through pinned capture staging. Every replay re-reads the source, whichever
     * device captures, and a copy within one device may be captured from the other.
     */
    @ParameterizedTest
    @CsvSource({"0,0,1,0", "0,0,1,1", "0,1,0,0", "0,1,0,1", "0,0,0,1", "0,1,1,0",
            "1,0,1,0", "1,0,1,1", "1,1,0,0", "1,1,0,1", "1,0,0,1", "1,1,1,0"})
    void capturedCopiesBetweenPoolsReReadTheSource(int operation, int sourceDevice, int targetDevice,
                                                   int captureDevice) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        float[] refilled = refillValues(17);
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer refill = null;
        OpaqueDataBuffer target = null;
        try {
            assertEquals(1, ops.setDevice(sourceDevice));
            source = specialOnlyBuffer(ops, ramp(17));
            refill = specialOnlyBuffer(ops, refilled);
            assertEquals(1, ops.setDevice(targetDevice));
            target = deviceBuffer(ops, filled(17, -99f));

            captureAndReplay(ops, target, source, refill, captureDevice, operation);
            assertArrayEquals(refilled, readSpecial(ops, target, refilled.length), 0f);
        } finally {
            ops.clearLastError();
            release(ops, target, targetDevice);
            release(ops, refill, sourceDevice);
            release(ops, source, sourceDevice);
            ops.setDevice(original);
        }
    }

    /**
     * A captured copy from host-actual storage records a pinned snapshot of the host values, so
     * replays copy those, never the stale special allocation or a later write to it. The upload is
     * issued from the target's device, also when another device captures.
     */
    @ParameterizedTest
    @CsvSource({"0,0,1", "0,1,0", "1,0,1", "1,1,0"})
    void capturedCopiesFromHostActualStorageReplayTheHostValues(int operation, int targetDevice, int captureDevice) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        float[] input = ramp(17);
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer refill = null;
        OpaqueDataBuffer target = null;
        try {
            assertEquals(1, ops.setDevice(captureDevice));
            source = ops.allocateDataBuffer(input.length, DataType.FLOAT.toInt(), true);
            assertNotNull(source);
            new FloatPointer(ops.dbPrimaryBuffer(source)).put(input);
            ops.dbTickHostWrite(source);
            refill = deviceBuffer(ops, refillValues(input.length));
            assertEquals(1, ops.setDevice(targetDevice));
            target = deviceBuffer(ops, filled(input.length, -99f));

            captureAndReplay(ops, target, source, refill, captureDevice, operation);
            assertArrayEquals(input, readSpecial(ops, target, input.length), 0f);
        } finally {
            ops.clearLastError();
            release(ops, target, targetDevice);
            release(ops, refill, captureDevice);
            release(ops, source, captureDevice);
            ops.setDevice(original);
        }
    }

    /**
     * Captured on the failover memory's tag device, copies with pool memory are still issued from
     * the pool memory's device. A partial copy into host-actual failover memory restores the bytes it
     * does not write on every replay, and a copy from the larger failover buffer copies only what
     * fits the destination.
     */
    @ParameterizedTest
    @CsvSource({"0,true,0", "0,true,1", "0,false,0", "0,false,1",
            "1,true,0", "1,true,1", "1,false,0", "1,false,1"})
    void capturedCopiesBetweenPoolAndHostResidentFailoverMemory(int operation, boolean toFailover, int poolDevice) {
        NativeOps ops = failoverOps();
        int original = ops.getDevice();
        int failoverDevice = 1 - poolDevice;
        int targetDevice = toFailover ? failoverDevice : poolDevice;
        int sourceDevice = toFailover ? poolDevice : failoverDevice;
        float[] refilled = refillValues(17);
        OpaqueDataBuffer refill = null;
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        try {
            // Allocated before any failover, as pool memory.
            assertEquals(1, ops.setDevice(poolDevice));
            refill = specialOnlyBuffer(ops, refilled);
            if (toFailover) {
                source = specialOnlyBuffer(ops, ramp(17));
                assertEquals(1, ops.setDevice(failoverDevice));
                target = failoverBuffer(ops, FAILOVER_LENGTH);
                new FloatPointer(ops.dbPrimaryBuffer(target)).put(filled(FAILOVER_LENGTH, -99f));
                // Left host-actual: every replay must restore the bytes the copy does not write.
                ops.dbTickHostWrite(target);
            } else {
                target = deviceBuffer(ops, filled(17, -99f));
                assertEquals(1, ops.setDevice(failoverDevice));
                source = failoverBuffer(ops, FAILOVER_LENGTH);
                new FloatPointer(ops.dbPrimaryBuffer(source)).put(ramp(FAILOVER_LENGTH));
                ops.dbTickHostWrite(source);
                ops.dbSyncToSpecial(source);
                ops.dbTickDeviceWrite(source);
            }
            long address = ops.dbSpecialBuffer(target).address();

            captureAndReplay(ops, target, source, refill, failoverDevice, operation);
            assertEquals(address, ops.dbSpecialBuffer(target).address(), "a captured copy must not re-allocate");
            float[] expected = filled(toFailover ? FAILOVER_LENGTH : refilled.length, -99f);
            System.arraycopy(refilled, 0, expected, 0, refilled.length);
            assertArrayEquals(expected, readSpecial(ops, target, expected.length), 0f);
        } finally {
            ops.clearLastError();
            release(ops, target, targetDevice);
            release(ops, source, sourceDevice);
            release(ops, refill, poolDevice);
            ops.setDevice(original);
        }
    }

    /**
     * A captured memset runs with the memory's device current, forked from the capture stream when
     * another device captures, and zeroes the buffer again on every replay.
     */
    @ParameterizedTest
    @CsvSource({"0,1", "1,0", "0,0", "1,1"})
    void capturedSetToZeroRewritesEveryReplay(int bufferDevice, int captureDevice) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        OpaqueDataBuffer target = null;
        OpaqueDataBuffer refill = null;
        try {
            assertEquals(1, ops.setDevice(bufferDevice));
            target = deviceBuffer(ops, filled(17, -99f));
            refill = deviceBuffer(ops, refillValues(17));

            captureAndReplay(ops, target, null, refill, captureDevice, CAPTURED_SET_TO_ZERO);
            assertArrayEquals(new float[17], readSpecial(ops, target, 17), 0f);
        } finally {
            ops.clearLastError();
            release(ops, refill, bufferDevice);
            release(ops, target, bufferDevice);
            ops.setDevice(original);
        }
    }

    /** A captured memset zeroes host-resident failover memory in place on every replay. */
    @ParameterizedTest
    @CsvSource({"0,1", "1,0"})
    void capturedSetToZeroOfHostResidentFailoverMemory(int bufferDevice, int captureDevice) {
        NativeOps ops = failoverOps();
        int original = ops.getDevice();
        OpaqueDataBuffer refill = null;
        OpaqueDataBuffer target = null;
        try {
            assertEquals(1, ops.setDevice(bufferDevice));
            refill = deviceBuffer(ops, refillValues(17));
            target = failoverBuffer(ops, FAILOVER_LENGTH);
            long address = ops.dbSpecialBuffer(target).address();
            new FloatPointer(ops.dbPrimaryBuffer(target)).put(filled(FAILOVER_LENGTH, -99f));
            ops.dbTickHostWrite(target);
            ops.dbSyncToSpecial(target);

            captureAndReplay(ops, target, null, refill, captureDevice, CAPTURED_SET_TO_ZERO);
            assertEquals(address, ops.dbSpecialBuffer(target).address(), "zeroing must keep the failover memory");
            assertArrayEquals(new float[FAILOVER_LENGTH], readSpecial(ops, target, FAILOVER_LENGTH), 0f);
        } finally {
            ops.clearLastError();
            release(ops, target, bufferDevice);
            release(ops, refill, bufferDevice);
            ops.setDevice(original);
        }
    }

    /** A captured upload of host-actual values rewrites the special allocation on every replay. */
    @ParameterizedTest
    @CsvSource({"0,1", "1,0", "0,0", "1,1"})
    void capturedSyncToSpecialRewritesEveryReplay(int bufferDevice, int captureDevice) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        float[] input = ramp(17);
        OpaqueDataBuffer target = null;
        OpaqueDataBuffer refill = null;
        try {
            assertEquals(1, ops.setDevice(bufferDevice));
            target = deviceBuffer(ops, filled(input.length, -99f));
            new FloatPointer(ops.dbPrimaryBuffer(target)).put(input);
            ops.dbTickHostWrite(target);
            refill = deviceBuffer(ops, refillValues(input.length));

            captureAndReplay(ops, target, null, refill, captureDevice, CAPTURED_SYNC_TO_SPECIAL);
            assertArrayEquals(input, readSpecial(ops, target, input.length), 0f);
        } finally {
            ops.clearLastError();
            release(ops, refill, bufferDevice);
            release(ops, target, bufferDevice);
            ops.setDevice(original);
        }
    }

    /**
     * A buffer constructed from host data under capture uploads a snapshot of it into the capture workspace,
     * so replays never re-read the host pointer. The hook then copies that buffer into the target.
     */
    @ParameterizedTest
    @CsvSource({"0,1", "1,0", "0,0", "1,1"})
    void capturedCopyBufferFromHostReplaysTheSnapshot(int targetDevice, int captureDevice) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        float[] input = ramp(17);
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        OpaqueDataBuffer refill = null;
        try {
            assertEquals(1, ops.setDevice(targetDevice));
            source = ops.allocateDataBuffer(input.length, DataType.FLOAT.toInt(), true);
            assertNotNull(source);
            new FloatPointer(ops.dbPrimaryBuffer(source)).put(input);
            ops.dbTickHostWrite(source);
            target = deviceBuffer(ops, filled(input.length, -99f));
            refill = deviceBuffer(ops, refillValues(input.length));

            captureAndReplay(ops, target, source, refill, captureDevice, CAPTURED_COPY_FROM_HOST);
            assertArrayEquals(input, readSpecial(ops, target, input.length), 0f);
        } finally {
            ops.clearLastError();
            release(ops, refill, targetDevice);
            release(ops, target, targetDevice);
            release(ops, source, targetDevice);
            ops.setDevice(original);
        }
    }

    /**
     * A captured expansion of host-actual storage uploads a snapshot of the old host values into the
     * capture workspace on the capturing device, so every replay rewrites them without re-reading the
     * retired host copy. The hook then moves the buffer out of its workspace, one element longer.
     */
    @ParameterizedTest
    @CsvSource({"0,1", "1,0", "0,0", "1,1"})
    void capturedExpansionReplaysTheSnapshot(int bufferDevice, int captureDevice) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        float[] input = ramp(17);
        int expandedLength = 29;
        OpaqueDataBuffer target = null;
        OpaqueDataBuffer lengthSource = null;
        OpaqueDataBuffer refill = null;
        try {
            assertEquals(1, ops.setDevice(bufferDevice));
            target = deviceBuffer(ops, filled(input.length, -99f));
            new FloatPointer(ops.dbPrimaryBuffer(target)).put(input);
            ops.dbTickHostWrite(target);
            lengthSource = ops.allocateDataBuffer(expandedLength, DataType.FLOAT.toInt(), true);
            assertNotNull(lengthSource);
            refill = deviceBuffer(ops, refillValues(expandedLength));

            captureAndReplay(ops, target, lengthSource, refill, captureDevice, CAPTURED_EXPANSION);
            assertEquals(captureDevice, ops.dbDeviceId(target), "the expansion allocates on the capturing device");
            assertEquals(expandedLength + 1, ops.dbBufferLength(target));
            // The refill wrote every element; the last replay rewrote only the expanded buffer's old values.
            float[] expected = refillValues(expandedLength);
            System.arraycopy(input, 0, expected, 0, input.length);
            assertArrayEquals(expected, readSpecial(ops, target, expandedLength), 0f);
        } finally {
            ops.clearLastError();
            if (target != null) release(ops, target, ops.dbDeviceId(target));
            release(ops, refill, bufferDevice);
            release(ops, lengthSource, bufferDevice);
            ops.setDevice(original);
        }
    }

    /**
     * A raw copy on a capturing stream is recorded from the device that can address both sides, also
     * when another device captures, so every replay re-reads the source.
     */
    @ParameterizedTest
    @CsvSource({"0,0", "0,1", "1,0", "1,1"})
    void capturedRawCopyWithinADeviceReReadsTheSource(int bufferDevice, int captureDevice) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        OpaqueDataBuffer refill = null;
        try {
            assertEquals(1, ops.setDevice(bufferDevice));
            source = deviceBuffer(ops, ramp(17));
            target = deviceBuffer(ops, filled(17, -99f));
            refill = deviceBuffer(ops, refillValues(17));

            captureAndReplay(ops, target, source, refill, captureDevice, CAPTURED_RAW_COPY);
            assertArrayEquals(refillValues(17), readSpecial(ops, target, 17), 0f);
        } finally {
            ops.clearLastError();
            release(ops, refill, bufferDevice);
            release(ops, target, bufferDevice);
            release(ops, source, bufferDevice);
            ops.setDevice(original);
        }
    }

    /**
     * A raw copy between pool memory on two devices needs the peer API, which invalidates a capture,
     * and owns no staging that would outlive the graph, so it is refused before anything is recorded.
     */
    @ParameterizedTest
    @CsvSource({"0,1,0", "0,1,1", "1,0,0", "1,0,1"})
    void capturedRawCopyBetweenPoolsIsRefused(int sourceDevice, int targetDevice, int captureDevice) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        try {
            assertEquals(1, ops.setDevice(sourceDevice));
            source = deviceBuffer(ops, ramp(17));
            assertEquals(1, ops.setDevice(targetDevice));
            target = deviceBuffer(ops, filled(17, -99f));
            OpaqueDataBuffer from = source;
            OpaqueDataBuffer to = target;

            ops.clearLastError();
            RuntimeException refused = assertThrows(RuntimeException.class,
                    () -> ops.dbCaptureAndReplay(to, from, null, captureDevice, CAPTURED_RAW_COPY, 2));
            assertTrue(String.valueOf(refused.getMessage()).contains("cannot be recorded under stream capture"),
                    refused::getMessage);
            assertEquals(targetDevice, ops.getDevice(), "a refused capture restores the caller's device");
            clearLastErrorOnEveryDevice(ops);
            assertArrayEquals(filled(17, -99f), readSpecial(ops, target, 17), 0f);
        } finally {
            clearLastErrorOnEveryDevice(ops);
            release(ops, target, targetDevice);
            release(ops, source, sourceDevice);
            ops.setDevice(original);
        }
    }

    /**
     * A raw copy from pool memory into host-resident failover memory tagged with the other device is
     * recorded from the pool's device, whichever device captures, and rewrites only what it copies.
     */
    @ParameterizedTest
    @CsvSource({"0,0", "0,1", "1,0", "1,1"})
    void capturedRawCopyIntoHostResidentFailoverMemory(int poolDevice, int captureDevice) {
        NativeOps ops = failoverOps();
        int original = ops.getDevice();
        int failoverDevice = 1 - poolDevice;
        float[] refilled = refillValues(17);
        OpaqueDataBuffer refill = null;
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        try {
            // Allocated before any failover, as pool memory.
            assertEquals(1, ops.setDevice(poolDevice));
            refill = specialOnlyBuffer(ops, refilled);
            source = specialOnlyBuffer(ops, ramp(17));
            assertEquals(1, ops.setDevice(failoverDevice));
            target = failoverBuffer(ops, FAILOVER_LENGTH);
            new FloatPointer(ops.dbPrimaryBuffer(target)).put(filled(FAILOVER_LENGTH, -99f));
            ops.dbTickHostWrite(target);
            // A raw copy reads no counters, so the failover allocation itself must hold the old values.
            long address = ops.dbSpecialBuffer(target).address();
            ops.dbSyncToSpecial(target);
            assertEquals(address, ops.dbSpecialBuffer(target).address(), "syncToSpecial keeps failover memory");

            captureAndReplay(ops, target, source, refill, captureDevice, CAPTURED_RAW_COPY);
            assertEquals(address, ops.dbSpecialBuffer(target).address(), "a captured copy must not re-allocate");
            float[] expected = filled(FAILOVER_LENGTH, -99f);
            System.arraycopy(refilled, 0, expected, 0, refilled.length);
            assertArrayEquals(expected, readSpecial(ops, target, FAILOVER_LENGTH), 0f);
        } finally {
            ops.clearLastError();
            release(ops, target, failoverDevice);
            release(ops, source, poolDevice);
            release(ops, refill, poolDevice);
            ops.setDevice(original);
        }
    }

    /**
     * A raw copy recorded on the capture device's own per-thread stream, the stream a caller without one
     * of its own passes, is captured like a created stream, so every replay re-reads the source.
     */
    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void capturedRawCopyOnAPerThreadStreamReReadsTheSource(int device) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        OpaqueDataBuffer refill = null;
        try {
            assertEquals(1, ops.setDevice(device));
            source = deviceBuffer(ops, ramp(17));
            target = deviceBuffer(ops, filled(17, -99f));
            refill = deviceBuffer(ops, refillValues(17));

            captureAndReplay(ops, target, source, refill, device, CAPTURED_PER_THREAD_RAW_COPY);
            assertArrayEquals(refillValues(17), readSpecial(ops, target, 17), 0f);
        } finally {
            ops.clearLastError();
            release(ops, refill, device);
            release(ops, target, device);
            release(ops, source, device);
            ops.setDevice(original);
        }
    }

    /**
     * A per-thread handle names the current device's stream. A copy routed to another device would land
     * on that device's per-thread stream, which is not capturing, and run once instead of on every
     * replay, so it is refused before anything is recorded.
     */
    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void capturedRawCopyRoutedOffAPerThreadStreamIsRefused(int bufferDevice) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        int captureDevice = 1 - bufferDevice;
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        try {
            assertEquals(1, ops.setDevice(bufferDevice));
            source = deviceBuffer(ops, ramp(17));
            target = deviceBuffer(ops, filled(17, -99f));
            OpaqueDataBuffer from = source;
            OpaqueDataBuffer to = target;

            ops.clearLastError();
            RuntimeException refused = assertThrows(RuntimeException.class,
                    () -> ops.dbCaptureAndReplay(to, from, null, captureDevice, CAPTURED_PER_THREAD_RAW_COPY, 2));
            assertTrue(String.valueOf(refused.getMessage()).contains("cannot be recorded under stream capture"),
                    refused::getMessage);
            assertEquals(bufferDevice, ops.getDevice(), "a refused capture restores the caller's device");
            clearLastErrorOnEveryDevice(ops);
            assertArrayEquals(filled(17, -99f), readSpecial(ops, target, 17), 0f);
        } finally {
            clearLastErrorOnEveryDevice(ops);
            release(ops, target, bufferDevice);
            release(ops, source, bufferDevice);
            ops.setDevice(original);
        }
    }

    /**
     * dbAsyncCrossDeviceCopy is a separate NativeOps entry point from the legacy memcpyAsync raw copy
     * (operations 6/7 exercise memcpyAsync; this exercises dbAsyncCrossDeviceCopy itself). Routed through
     * CudaMemoryPool like every other capture-aware copy, a capture it records must still re-read the
     * source on every replay.
     */
    @ParameterizedTest
    @CsvSource({"0,0", "0,1", "1,0", "1,1"})
    void capturedAsyncCrossDeviceCopyWithinADeviceReReadsTheSource(int bufferDevice, int captureDevice) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        OpaqueDataBuffer refill = null;
        try {
            assertEquals(1, ops.setDevice(bufferDevice));
            source = deviceBuffer(ops, ramp(17));
            target = deviceBuffer(ops, filled(17, -99f));
            refill = deviceBuffer(ops, refillValues(17));

            captureAndReplay(ops, target, source, refill, captureDevice, CAPTURED_ASYNC_CROSS_DEVICE);
            assertArrayEquals(refillValues(17), readSpecial(ops, target, 17), 0f);
        } finally {
            ops.clearLastError();
            release(ops, refill, bufferDevice);
            release(ops, target, bufferDevice);
            release(ops, source, bufferDevice);
            ops.setDevice(original);
        }
    }

    /**
     * dbAsyncCrossDeviceCopy between pool memory on two devices needs the peer API, which invalidates a
     * capture, and (like the legacy raw copy) owns no staging that would outlive the graph, so it must be
     * refused before anything is recorded instead of being silently attempted (previously: no
     * DebugHelper capture check (streamIsBeingCaptured / inCaptureRegion) existed at all, so this reached
     * cudaMemcpyPeerAsync unguarded).
     */
    @ParameterizedTest
    @CsvSource({"0,1,0", "0,1,1", "1,0,0", "1,0,1"})
    void capturedAsyncCrossDeviceCopyBetweenPoolsIsRefused(int sourceDevice, int targetDevice, int captureDevice) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        try {
            assertEquals(1, ops.setDevice(sourceDevice));
            source = deviceBuffer(ops, ramp(17));
            assertEquals(1, ops.setDevice(targetDevice));
            target = deviceBuffer(ops, filled(17, -99f));
            OpaqueDataBuffer from = source;
            OpaqueDataBuffer to = target;

            ops.clearLastError();
            RuntimeException refused = assertThrows(RuntimeException.class,
                    () -> ops.dbCaptureAndReplay(to, from, null, captureDevice, CAPTURED_ASYNC_CROSS_DEVICE, 2));
            assertTrue(String.valueOf(refused.getMessage()).contains("cannot be recorded under stream capture"),
                    refused::getMessage);
            clearLastErrorOnEveryDevice(ops);
            assertArrayEquals(filled(17, -99f), readSpecial(ops, target, 17), 0f);
        } finally {
            clearLastErrorOnEveryDevice(ops);
            release(ops, target, targetDevice);
            release(ops, source, sourceDevice);
            ops.setDevice(original);
        }
    }

    /** Real owning-buffer release immediately after enqueue, with a borrowed NDArray view.
     * No stream barrier is inserted between the copy and the owner close. */
    @ParameterizedTest
    @CsvSource({"0,0,false", "0,0,true", "0,1,false", "0,1,true", "1,0,false", "1,0,true"})
    void asyncCopyFromViewSurvivesSourceOwnerClose(int sourceDevice, int targetDevice, boolean hostActual) {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")));
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.getAvailableDevices() > Math.max(sourceDevice, targetDevice),
                "Needs the requested source and target CUDA devices");
        int original = ops.getDevice();
        int length = (1 << 18) + 19;
        int viewLength = length - 12;
        int count = viewLength - 2;
        float[] values = ramp(length);
        float[] expected = filled(length + 17, -99f);
        System.arraycopy(values, 9, expected, 5, count);
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        OpaqueDataBuffer pressure = null;
        try (INDArray shape = Nd4j.createFromArray(new float[viewLength])) {
            assertEquals(1, ops.setDevice(sourceDevice));
            source = ops.allocateDataBuffer(length, DataType.FLOAT.toInt(), true);
            assertNotNull(source);
            new FloatPointer(ops.dbPrimaryBuffer(source)).put(values);
            ops.dbTickHostWrite(source);
            if (!hostActual) ops.dbSyncToSpecial(source);
            try (OpaqueNDArray borrowedView = OpaqueNDArray.create(shape.shapeInfoDataBuffer().opaqueBuffer(), source, source, 7)) {
                assertNotNull(borrowedView);
                assertEquals(1, ops.setDevice(targetDevice));
                target = deviceBuffer(ops, filled(expected.length, -99f));
                long destinationAddress = ops.dbSpecialBuffer(target).address();
                ops.clearLastError();
                // A short bounded queue makes premature reuse observable without a raw
                // dangling-pointer probe or test-only native wait kernel.
                for (int i = 0; i < 8; i++)
                    assertEquals(0, ops.copyBufferFromNDArray(target, count, borrowedView, 2, 5));
                assertEquals(0, ops.lastErrorCode());
                assertEquals(targetDevice, ops.getDevice());
                assertEquals(destinationAddress, ops.dbSpecialBuffer(target).address());
            }
            // Delete the native view FIRST, then release its real buffer owner on a
            // different thread/stream. The event must reside on the original DataBuffer.
            OpaqueDataBuffer closingSource = source;
            AtomicReference<Throwable> closeFailure = new AtomicReference<>();
            Thread closer = new Thread(() -> {
                try {
                    assertEquals(1, ops.setDevice(sourceDevice));
                    ops.deleteDataBuffer(closingSource);
                } catch (Throwable failure) {
                    closeFailure.set(failure);
                }
            }, "cuda-copy-source-owner-close");
            // Ownership transfers to the closer before it starts: even a timeout
            // must not cause a second release from the main-thread finally block.
            source = null;
            closer.start();
            closer.join(30000);
            assertFalse(closer.isAlive(), "copy source owner close must finish");
            if (closeFailure.get() != null) throw new AssertionError("source close failed", closeFailure.get());
            // Encourage allocator reuse with different values, without relying on a
            // particular recycled address or reading the released source pointer.
            assertEquals(1, ops.setDevice(sourceDevice));
            pressure = deviceBuffer(ops, filled(length, 8765f));
            assertEquals(1, ops.setDevice(targetDevice));
            // The only host barrier is the validation readback, AFTER the source owner close.
            ops.dbSyncToPrimary(target);
            assertEquals(0, ops.lastErrorCode());
            assertArrayEquals(expected, primary(ops, target, expected.length), 0f);
        } catch (InterruptedException failure) {
            Thread.currentThread().interrupt();
            throw new AssertionError(failure);
        } finally {
            ops.clearLastError();
            release(ops, pressure, sourceDevice);
            release(ops, target, targetDevice);
            release(ops, source, sourceDevice);
            ops.setDevice(original);
        }
    }

    // Deterministic matrix isolating exactly which ingredient of asyncCopyFromViewSurvivesSourceOwnerClose
    // row [6] (sourceDevice=1, targetDevice=0, hostActual=true) trips the libcuda thread-exit
    // deadlock that used to require an eu-stack dump + SIGKILL to recover from.
    // ContextBuffers::release() (execution/cuda/ContextBuffers.cu) is confirmed NOT the cause for
    // this scenario: threadStreamForDevice (array/cuda/DataBuffer.cu:1772-1790) returns
    // cudaStreamPerThread directly, without ever touching ContextBuffers, whenever
    // contextBuffersForCurrentDevice().isInitialized() is false -- exactly this closer thread's
    // situation (it does nothing before the free but setDevice + deleteDataBuffer, so ContextBuffers
    // is never initialized on it). The mechanism under test is therefore cudaStreamPerThread itself:
    // CUDA's own implicit per-thread stream, torn down by libcuda's pthread-key destructor
    // (__nptl_deallocate_tsd) AFTER this thread's C++ TLS teardown, must drain whatever
    // DataBuffer::prepareSpecialFree (DataBuffer.cu:1905) enqueued onto it -- a cudaStreamWaitEvent
    // against the buffer's write event (line 1918), then orderStreamAfterUses's per-recorded-use
    // tryOrderOn calls (line 1944, defined at line 1855) -- and that teardown can deadlock when the
    // awaited work is tied to a non-peer transfer (device 0 RTX 4090 <-> device 1 RTX 3070 Ti here,
    // no NVLink).
    //
    // Each variant is checked two ways: whether the closer thread itself returns, and -- more
    // importantly -- whether a completely FRESH thread's plain setDevice() call returns within
    // WATCHDOG_TIMEOUT_MS afterward. The live failure wedges a process-wide libcuda lock that every
    // later CUDA-touching thread piles up behind, not just the thread that triggered it, so the
    // fresh-thread probe is the more representative canary (and is what the original bug actually
    // looked like: a second, unrelated closer thread's setDevice stalling behind the first one).
    //
    //   (a) setDevice only, no buffer at all                       -- must never hang.
    //   (b) allocate + immediately delete, nothing pending         -- must never hang.
    //   (c) pending 1->0 copy, hostActual=false (row [5] shape)    -- predicted: no hang.
    //   (d) pending 1->1 same-device copy                          -- must never hang.
    //   (e) same shape as (f) but drained before the closer starts -- predicted: no hang.
    //   (f) pending 1->0 copy, hostActual=true (row [6] shape)     -- predicted: HANGS.
    //
    // (a)-(f) all run with exactly one closer and no other thread issuing CUDA calls around its
    // teardown, and none of them reproduced row [6]'s hang in isolation (see the per-method commit
    // history). Two further ingredients, each isolated separately below, were missing from that
    // set:
    //   (g) (f)'s shape with a widened pending-copy window (64 x >=16MB) PLUS the original test's
    //       exact post-join main-thread tail (pressure alloc + dbSyncToPrimary) run with no delay
    //       right after the closer returns -- isolates whether a DIFFERENT thread's (here, the
    //       main thread's) fresh CUDA calls racing a Java-dead-but-still-tearing-down closer is
    //       sufficient on its own.
    //   (h) (g) run three times back to back in one fork, no delay between iterations -- mirrors
    //       rows [4]-[6] executing in the same JVM instead of isolated; isolates whether the NEXT
    //       row's closer making its own first CUDA call while an EARLIER row's closer is still mid
    //       teardown is the operative ingredient instead.
    private static final long WATCHDOG_TIMEOUT_MS = 10_000L;

    @Test
    void closeMatrixVariantA_setDeviceOnlyNeverHangs() throws InterruptedException {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        try {
            runCloserAndWatchdog(ops, "matrix-a-setdevice-only", 1, () -> assertEquals(1, ops.setDevice(1)));
        } finally {
            ops.setDevice(original);
        }
    }

    @Test
    void closeMatrixVariantB_allocateDeleteNothingPendingNeverHangs() throws InterruptedException {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        OpaqueDataBuffer buffer = null;
        try {
            assertEquals(1, ops.setDevice(1));
            buffer = deviceBuffer(ops, ramp(1024));
            final OpaqueDataBuffer closing = buffer;
            buffer = null;
            runCloserAndWatchdog(ops, "matrix-b-alloc-delete", 1, () -> {
                assertEquals(1, ops.setDevice(1));
                ops.deleteDataBuffer(closing);
            });
        } finally {
            release(ops, buffer, 1);
            ops.setDevice(original);
        }
    }

    // Split into four plain @Test methods rather than one @ParameterizedTest/@CsvSource: Surefire's
    // -Dtest=Class#method[N] row-index filter is not reliably version-stable, and a 0-test run from
    // a mis-selected row is explicitly invalid for this matrix's own validity rules (each variant
    // must run in its own isolated fork). A named method with hardcoded parameters is unambiguous
    // under -Dtest=CudaDataBufferCopyTest#<exact method name>.
    @Test
    void closeMatrixVariantC_crossDeviceHostActualFalse() throws InterruptedException {
        runCrossDeviceCloseVariant(1, 0, false, false, "c-cross-device-hostActual-false");
    }

    @Test
    void closeMatrixVariantD_sameDevice() throws InterruptedException {
        runCrossDeviceCloseVariant(1, 1, false, false, "d-same-device");
    }

    @Test
    void closeMatrixVariantE_drainedBeforeClose() throws InterruptedException {
        runCrossDeviceCloseVariant(1, 0, true, true, "e-drained-before-close");
    }

    @Test
    void closeMatrixVariantF_crossDeviceHostActualTrue() throws InterruptedException {
        runCrossDeviceCloseVariant(1, 0, true, false, "f-cross-device-hostActual-true");
    }

    // (g) row [6]'s shape, widened pending-copy window (64 x >=16MB instead of 8 x ~1MB), PLUS the
    //     original asyncCopyFromViewSurvivesSourceOwnerClose test's exact post-join main-thread tail
    //     (pressure-buffer alloc on sourceDevice, then dbSyncToPrimary on targetDevice) run with no
    //     delay right after the closer stage returns. Isolates the coordinator's first hypothesized
    //     ingredient the matrix lacked: a Java-dead-but-still-tearing-down closer racing a DIFFERENT
    //     thread's (here, the main thread's) fresh CUDA calls -- HotSpot clears Thread.isAlive() in
    //     JavaThread::exit() before the underlying pthread's TLS/TSD destructors run, so closer.join()
    //     returning is not proof the OS thread finished exiting.
    @Test
    void closeMatrixVariantG_crossDeviceHostActualTrueWithPostJoinMainThreadTail() throws InterruptedException {
        runCrossDeviceCloseVariantWithTail(1, 0, "g-cross-device-hostActual-true-with-tail");
    }

    // (h) variant (g) run three times back to back, with no delay between iterations, in one
    //     test/JVM -- mirrors rows [4]-[6] of asyncCopyFromViewSurvivesSourceOwnerClose executing in
    //     the same fork instead of isolated. Isolates the coordinator's second hypothesized
    //     ingredient: the NEXT row's closer thread making its own first CUDA call (setDevice) while
    //     an EARLIER row's closer is still mid native thread-exit teardown.
    @Test
    void closeMatrixVariantH_threeConsecutiveClosersMirrorsRowsFourToSix() throws InterruptedException {
        for (int row = 0; row < 3; row++) {
            runCrossDeviceCloseVariantWithTail(1, 0,
                    "h-row" + row + "-of-3-cross-device-hostActual-true-with-tail");
        }
    }

    private static void runCrossDeviceCloseVariant(int sourceDevice, int targetDevice, boolean hostActual,
                                  boolean preDrainBeforeClose, String label) throws InterruptedException {
        NativeOps ops = twoDeviceOps();
        assumeTrue(ops.getAvailableDevices() > Math.max(sourceDevice, targetDevice),
                "Needs the requested source and target CUDA devices");
        int original = ops.getDevice();
        int length = (1 << 18) + 19;
        int viewLength = length - 12;
        int count = viewLength - 2;
        float[] values = ramp(length);
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        try (INDArray shape = Nd4j.createFromArray(new float[viewLength])) {
            assertEquals(1, ops.setDevice(sourceDevice));
            source = ops.allocateDataBuffer(length, DataType.FLOAT.toInt(), true);
            assertNotNull(source);
            new FloatPointer(ops.dbPrimaryBuffer(source)).put(values);
            ops.dbTickHostWrite(source);
            if (!hostActual) ops.dbSyncToSpecial(source);
            try (OpaqueNDArray borrowedView = OpaqueNDArray.create(shape.shapeInfoDataBuffer().opaqueBuffer(), source, source, 7)) {
                assertNotNull(borrowedView);
                assertEquals(1, ops.setDevice(targetDevice));
                target = deviceBuffer(ops, filled(viewLength + 17, -99f));
                ops.clearLastError();
                // Same short bounded queue of pending async copies as asyncCopyFromViewSurvivesSourceOwnerClose
                // above -- this is what leaves work outstanding against `source` when the closer frees it.
                for (int i = 0; i < 8; i++)
                    assertEquals(0, ops.copyBufferFromNDArray(target, count, borrowedView, 2, 5));
                assertEquals(0, ops.lastErrorCode());
            }
            if (preDrainBeforeClose) {
                // Force everything queued above to actually finish before the closer thread starts, so
                // nothing is pending by the time prepareSpecialFree runs on the closer -- isolates
                // whether the hang needs real pending work, or just the (sourceDevice, targetDevice,
                // hostActual) shape.
                ops.dbSyncToPrimary(target);
                assertEquals(0, ops.lastErrorCode());
            }
            final OpaqueDataBuffer closingSource = source;
            source = null;
            runCloserAndWatchdog(ops, "matrix-" + label, sourceDevice, () -> {
                assertEquals(1, ops.setDevice(sourceDevice));
                ops.deleteDataBuffer(closingSource);
            });
        } finally {
            ops.clearLastError();
            release(ops, target, targetDevice);
            release(ops, source, sourceDevice);
            ops.setDevice(original);
        }
    }

    // Variant g/h shared body: row [6]'s shape (cross-device, hostActual=true, never pre-drained)
    // with the pending-copy window widened to 64 x >=16MB buffers so the closer's teardown must
    // drain real outstanding cross-device work, PLUS the original test's exact post-join
    // main-thread tail. See runCloserTailAndWatchdog / runBoundedStage: every stage (closer, tail,
    // fresh-thread watchdog) is independently bounded, so a reproduced wedge fails an assertion
    // naming the exact stage instead of hanging the fork.
    private static void runCrossDeviceCloseVariantWithTail(int sourceDevice, int targetDevice, String label)
            throws InterruptedException {
        NativeOps ops = twoDeviceOps();
        assumeTrue(ops.getAvailableDevices() > Math.max(sourceDevice, targetDevice),
                "Needs the requested source and target CUDA devices");
        int original = ops.getDevice();
        // >=16MB per buffer ((1<<22) floats * 4 bytes = 16MB), vs. the original test's ~1MB
        // ((1<<18) floats) -- widens the pending-work window so teardown must drain a realistic
        // amount of outstanding cross-device work instead of whatever tiny copy happens to still
        // be in flight.
        int length = (1 << 22) + 19;
        int viewLength = length - 12;
        int count = viewLength - 2;
        float[] values = ramp(length);
        float[] expected = filled(length + 17, -99f);
        System.arraycopy(values, 9, expected, 5, count);
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        OpaqueDataBuffer pressure = null;
        try (INDArray shape = Nd4j.createFromArray(new float[viewLength])) {
            assertEquals(1, ops.setDevice(sourceDevice));
            source = ops.allocateDataBuffer(length, DataType.FLOAT.toInt(), true);
            assertNotNull(source);
            new FloatPointer(ops.dbPrimaryBuffer(source)).put(values);
            ops.dbTickHostWrite(source);
            // hostActual=true (row [6]'s shape): never synced to special before the copy queue below.
            try (OpaqueNDArray borrowedView = OpaqueNDArray.create(shape.shapeInfoDataBuffer().opaqueBuffer(), source, source, 7)) {
                assertNotNull(borrowedView);
                assertEquals(1, ops.setDevice(targetDevice));
                target = deviceBuffer(ops, filled(expected.length, -99f));
                ops.clearLastError();
                // Widened from the original/matrix's 8 iterations to 64, so the closer's teardown
                // has real, larger outstanding cross-device work to drain.
                for (int i = 0; i < 64; i++)
                    assertEquals(0, ops.copyBufferFromNDArray(target, count, borrowedView, 2, 5));
                assertEquals(0, ops.lastErrorCode());
            }
            final OpaqueDataBuffer closingSource = source;
            source = null;
            final OpaqueDataBuffer tailTarget = target;
            final OpaqueDataBuffer[] pressureHolder = new OpaqueDataBuffer[1];
            runCloserTailAndWatchdog(ops, "matrix-" + label, sourceDevice,
                    () -> {
                        assertEquals(1, ops.setDevice(sourceDevice));
                        ops.deleteDataBuffer(closingSource);
                    },
                    () -> {
                        // Exact post-join tail from asyncCopyFromViewSurvivesSourceOwnerClose
                        // (CudaDataBufferCopyTest.java:880-886), run with no delay after the closer
                        // stage returns -- races the closer's own post-return native thread-exit
                        // teardown exactly as the original test's ungated structure did.
                        assertEquals(1, ops.setDevice(sourceDevice));
                        pressureHolder[0] = deviceBuffer(ops, filled(length, 8765f));
                        assertEquals(1, ops.setDevice(targetDevice));
                        ops.dbSyncToPrimary(tailTarget);
                        assertEquals(0, ops.lastErrorCode());
                        assertArrayEquals(expected, primary(ops, tailTarget, expected.length), 0f);
                    });
            pressure = pressureHolder[0];
        } finally {
            ops.clearLastError();
            release(ops, pressure, sourceDevice);
            release(ops, target, targetDevice);
            release(ops, source, sourceDevice);
            ops.setDevice(original);
        }
    }

    /**
     * Runs {@code closerBody} on a short-lived thread named {@code threadName}, then probes with a
     * SEPARATE, fresh thread doing a plain {@code setDevice} round-trip on {@code probeDevice} --
     * the process-wide libcuda-lock-wedge failure mode blocks every later CUDA-touching thread, not
     * just the one that triggered it, so this is a more representative canary than only joining
     * {@code closer} itself. Both are bounded so a reintroduced deadlock fails the assertion instead
     * of hanging the JVM (the caller must still take an eu-stack dump of a hung fork before any kill,
     * per the project's DSP gate validity rules, if this assertion ever fires in CI).
     */
    private static void runCloserAndWatchdog(NativeOps ops, String threadName, int probeDevice,
                                              Runnable closerBody) throws InterruptedException {
        AtomicReference<Throwable> closeFailure = new AtomicReference<>();
        Thread closer = new Thread(() -> {
            try {
                closerBody.run();
            } catch (Throwable failure) {
                closeFailure.set(failure);
            }
        }, threadName);
        closer.setDaemon(true);
        closer.start();
        closer.join(30_000);

        AtomicReference<Throwable> watchdogFailure = new AtomicReference<>();
        Thread watchdog = new Thread(() -> {
            try {
                ops.setDevice(probeDevice);
            } catch (Throwable failure) {
                watchdogFailure.set(failure);
            }
        }, threadName + "-watchdog");
        watchdog.setDaemon(true);
        watchdog.start();
        watchdog.join(WATCHDOG_TIMEOUT_MS);
        assertFalse(watchdog.isAlive(), () -> threadName + ": a fresh thread's setDevice() did not "
                + "return within " + WATCHDOG_TIMEOUT_MS + "ms -- the process-wide libcuda lock-wedge "
                + "deadlock reproduced");
        if (watchdogFailure.get() != null) {
            throw new AssertionError(threadName + " watchdog failed", watchdogFailure.get());
        }

        assertFalse(closer.isAlive(), () -> threadName + " did not finish within 30000ms");
        if (closeFailure.get() != null) throw new AssertionError(threadName + " failed", closeFailure.get());
    }

    /**
     * Variant g/h support: like {@link #runCloserAndWatchdog}, but inserts a {@code tailBody} stage
     * between the closer and the fresh-thread watchdog, running it with NO delay right after the
     * closer stage returns -- mirroring exactly how {@code asyncCopyFromViewSurvivesSourceOwnerClose}'s
     * original (ungated) structure raced the closer's post-return native thread-exit teardown with
     * its own post-join main-thread work (pressure-buffer alloc + dbSyncToPrimary). Every stage --
     * closer, tail, watchdog -- runs on its own short-lived thread with its own bounded join via
     * {@link #runBoundedStage}, so whichever stage the race lands on fails a named assertion instead
     * of hanging the fork (the caller must still take an eu-stack dump of a hung fork before any
     * kill, per the project's DSP gate validity rules, if this assertion ever fires in CI).
     */
    private static void runCloserTailAndWatchdog(NativeOps ops, String label, int probeDevice,
                                                  Runnable closerBody, Runnable tailBody) throws InterruptedException {
        runBoundedStage(label + "-closer", 30_000L, closerBody);
        // No delay: the tail races the closer's own post-return native thread-exit teardown. Bounded
        // on its own thread too -- if THIS stage is where the wedge reproduces (main-thread tail
        // racing the closer, rather than the closer hanging itself), it must fail a named assertion,
        // not hang the fork.
        runBoundedStage(label + "-tail", 30_000L, tailBody);
        runBoundedStage(label + "-watchdog", WATCHDOG_TIMEOUT_MS, () -> ops.setDevice(probeDevice));
    }

    /**
     * Runs {@code body} on a short-lived daemon thread named {@code threadName}, bounded by a
     * {@code timeoutMs} join. A reproduced libcuda lock-wedge deadlock fails the
     * {@code threadName}-specific assertion below instead of hanging the fork indefinitely.
     */
    private static void runBoundedStage(String threadName, long timeoutMs, Runnable body) throws InterruptedException {
        AtomicReference<Throwable> failure = new AtomicReference<>();
        Thread stage = new Thread(() -> {
            try {
                body.run();
            } catch (Throwable t) {
                failure.set(t);
            }
        }, threadName);
        stage.setDaemon(true);
        stage.start();
        stage.join(timeoutMs);
        assertFalse(stage.isAlive(), () -> threadName + " did not return within " + timeoutMs
                + "ms -- the process-wide libcuda lock-wedge deadlock reproduced at this stage");
        if (failure.get() != null) throw new AssertionError(threadName + " failed", failure.get());
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void copyFromViewReportsInvalidRangeWithoutWriting(int device) {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")));
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.getAvailableDevices() > device);
        int original = ops.getDevice();
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        try (INDArray shape = Nd4j.createFromArray(new float[13])) {
            assertEquals(1, ops.setDevice(device));
            source = deviceBuffer(ops, ramp(23));
            target = deviceBuffer(ops, filled(19, -99f));
            try (OpaqueNDArray borrowedView = OpaqueNDArray.create(shape.shapeInfoDataBuffer().opaqueBuffer(), source, source, 7)) {
                assertNotNull(borrowedView);
                ops.clearLastError();
                // Valid pointers/descriptor, but only eleven view elements remain.
                assertEquals(-1, ops.copyBufferFromNDArray(target, 12, borrowedView, 2, 3));
                assertNotEquals(0, ops.lastErrorCode());
                ops.clearLastError();
                // Valid source range, but the destination has only one element left.
                assertEquals(-1, ops.copyBufferFromNDArray(target, 11, borrowedView, 2, 18));
                assertNotEquals(0, ops.lastErrorCode());
                ops.clearLastError();
                ops.dbSyncToPrimary(target);
                assertArrayEquals(filled(19, -99f), primary(ops, target, 19), 0f);
            }
        } finally {
            ops.clearLastError();
            release(ops, target, device);
            release(ops, source, device);
            ops.setDevice(original);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    void wholeStridedViewCopiesItsStorageSpanWithSentinels(String dtypeName) {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")));
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        DataType dtype = DataType.valueOf(dtypeName);
        float[] expected = filled(43, -99f);
        System.arraycopy(ramp(41), 7, expected, 5, 25);
        try (INDArray owner = Nd4j.createFromArray(ramp(41)).castTo(dtype);
             INDArray descriptor = Nd4j.createUninitialized(dtype, new long[]{3, 4}, new long[]{9, 2}, 'c');
             INDArray destination = Nd4j.createFromArray(filled(43, -99f)).castTo(dtype);
             OpaqueNDArray view = OpaqueNDArray.create(descriptor.shapeInfoDataBuffer().opaqueBuffer(),
                     owner.data().opaqueBuffer(), owner.data().opaqueBuffer(), 7)) {
            assertArrayEquals(new long[]{9, 2}, descriptor.stride());
            assertEquals(dtype, destination.dataType());
            ops.clearLastError();
            assertEquals(0, ops.copyBufferFromNDArray(destination.data().opaqueBuffer(), 12, view, 0, 5),
                    ops::lastErrorMessage);
            // Preserve the descriptor's whole storage span, NOT twelve contiguous values.
            assertArrayEquals(expected, destination.toFloatVector(), 0f);
            ops.clearLastError();
            assertEquals(-1, ops.copyBufferFromNDArray(destination.data().opaqueBuffer(), 2, view, 1, 5));
            assertNotEquals(0, ops.lastErrorCode());
            ops.clearLastError();
            assertArrayEquals(expected, destination.toFloatVector(), 0f);
        } finally {
            ops.clearLastError();
        }
    }

    /** Native scopeOut does NOT have Java workspace close()'s commit barrier. */
    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void borrowedWorkspaceSourceSurvivesScopeReuse(int device) {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")));
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.getAvailableDevices() > device);
        int original = ops.getDevice();
        int length = (1 << 18) + 19;
        Pointer workspace = null;
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer filler = null;
        OpaqueDataBuffer pressure = null;
        OpaqueDataBuffer target = null;
        float[] expected = filled(length + 17, -99f);
        System.arraycopy(ramp(length), 0, expected, 5, length);
        try (INDArray shape = Nd4j.createFromArray(new float[length])) {
            assertEquals(1, ops.setDevice(device));
            // DeviceType::CUDA_GPU=1. Fixed backing avoids scopeIn regrowth.
            workspace = ops.createNativeMultiBackendWorkspace(length * 4L + 4096, 1, device);
            assertNotNull(workspace);
            assertFalse(workspace.isNull());
            ops.nativeMbwScopeIn(workspace);
            Pointer borrowedStorage = ops.nativeMbwAllocateBytes(workspace, length * 4L);
            assertNotNull(borrowedStorage);
            assertFalse(borrowedStorage.isNull());
            source = ops.dbCreateExternalDataBuffer(length, DataType.FLOAT.toInt(), null, borrowedStorage);
            assertNotNull(source);
            assertFalse(source.isNull());
            filler = deviceBuffer(ops, ramp(length));
            pressure = deviceBuffer(ops, filled(length, 8765f));
            target = deviceBuffer(ops, filled(expected.length, -99f));
            ops.copyBuffer(source, length, filler, 0, 0);
            try (OpaqueNDArray descriptor = OpaqueNDArray.create(shape.shapeInfoDataBuffer().opaqueBuffer(), source, source, 0)) {
                ops.clearLastError();
                for (int i = 0; i < 8; ++i)
                    assertEquals(0, ops.copyBufferFromNDArray(target, length, descriptor, 0, 5),
                            ops::lastErrorMessage);
            }
            ops.deleteDataBuffer(source); // borrowed identity gone; physical owner remains
            source = null;
            ops.nativeMbwScopeOut(workspace); // no host/stream barrier
            Pointer owner = workspace;
            OpaqueDataBuffer overwrite = pressure;
            AtomicReference<Throwable> overwriteFailure = new AtomicReference<>();
            Thread reuser = new Thread(() -> {
                OpaqueDataBuffer replacement = null;
                try {
                    assertEquals(1, ops.setDevice(device));
                    ops.nativeMbwScopeIn(owner);
                    Pointer storage = ops.nativeMbwAllocateBytes(owner, length * 4L);
                    assertNotNull(storage);
                    assertFalse(storage.isNull());
                    replacement = ops.dbCreateExternalDataBuffer(length, DataType.FLOAT.toInt(), null, storage);
                    assertNotNull(replacement);
                    assertFalse(replacement.isNull());
                    ops.clearLastError();
                    // Another thread's stream must wait for the physical allocation's
                    // pending read, even though the original DataBuffer was borrowed.
                    ops.copyBuffer(replacement, length, overwrite, 0, 0);
                    assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
                } catch (Throwable failure) {
                    overwriteFailure.set(failure);
                } finally {
                    try {
                        if (replacement != null) ops.deleteDataBuffer(replacement);
                        ops.nativeMbwScopeOut(owner);
                        // Retire the actual backing owner on this new stream as well.
                        // Neither this close nor the earlier reuse may forget the
                        // pending copy read issued by the original thread.
                        ops.destroyNativeMultiBackendWorkspace(owner);
                        ops.deleteDataBuffer(overwrite);
                    } catch (Throwable cleanup) {
                        Throwable previous = overwriteFailure.get();
                        if (previous == null) overwriteFailure.set(cleanup);
                        else previous.addSuppressed(cleanup);
                    }
                }
            }, "cuda-copy-workspace-reuse");
            // Transfer real ownership before starting; a timeout must not free
            // either resource out from under the still-submitting thread.
            workspace = null;
            pressure = null;
            reuser.start();
            // Join the submitting thread, not its GPU stream. Do not add a close/
            // reuse barrier that would hide an in-flight physical-owner lifetime bug.
            reuser.join(30000);
            assertFalse(reuser.isAlive(), "workspace reuse/owner retirement must finish");
            if (overwriteFailure.get() != null)
                throw new AssertionError("workspace reuse failed", overwriteFailure.get());
            ops.dbSyncToPrimary(target); // validation only, after reuse/overwrite
            assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
            assertArrayEquals(expected, primary(ops, target, expected.length), 0f);
        } catch (InterruptedException failure) {
            Thread.currentThread().interrupt();
            throw new AssertionError(failure);
        } finally {
            ops.clearLastError();
            release(ops, target, device);
            release(ops, pressure, device);
            release(ops, filler, device);
            if (source != null) ops.deleteDataBuffer(source);
            if (workspace != null) ops.destroyNativeMultiBackendWorkspace(workspace);
            ops.setDevice(original);
        }
    }

    private void copy(int sourceDevice, int targetDevice, boolean primaryOnly, boolean callerOnSource) {
        NativeOps ops = twoDeviceOps();
        int original = ops.getDevice();
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        try {
            assertEquals(1, ops.setDevice(sourceDevice));
            source = ops.allocateDataBuffer(17, DataType.FLOAT.toInt(), true);
            assertNotNull(source);
            assertFalse(source.isNull());
            assertNotNull(ops.dbSpecialBuffer(source));
            assertFalse(ops.dbSpecialBuffer(source).isNull());
            float[] input = new float[17];
            for (int i = 0; i < input.length; i++) input[i] = i - 8.25f;
            new FloatPointer(ops.dbPrimaryBuffer(source)).put(input);
            ops.dbTickHostWrite(source);
            if (!primaryOnly) ops.dbSyncToSpecial(source);

            assertEquals(1, ops.setDevice(targetDevice));
            target = ops.allocateDataBuffer(19, DataType.FLOAT.toInt(), true);
            assertNotNull(target);
            assertFalse(target.isNull());
            assertFalse(ops.dbSpecialBuffer(target).isNull());
            float[] expected = new float[19];
            Arrays.fill(expected, -99f);
            new FloatPointer(ops.dbPrimaryBuffer(target)).put(expected);
            ops.dbTickHostWrite(target);
            // Host-input cases also exercise untouched primary-actual destination bytes.
            if (!primaryOnly) ops.dbSyncToSpecial(target);
            long address = ops.dbSpecialBuffer(target).address();
            int callerDevice = callerOnSource ? sourceDevice : targetDevice;
            assertEquals(1, ops.setDevice(callerDevice));

            // No host barrier between producer and copy: native write events must order them.
            ops.copyBuffer(target, 11, source, 2, 3);
            assertEquals(callerDevice, ops.getDevice());
            assertEquals(targetDevice, ops.dbDeviceId(target));
            assertEquals(sourceDevice, ops.dbDeviceId(source));
            assertEquals(address, ops.dbSpecialBuffer(target).address());
            ops.dbSyncToPrimary(target);
            System.arraycopy(input, 2, expected, 3, 11);
            float[] actual = new float[19];
            new FloatPointer(ops.dbPrimaryBuffer(target)).get(actual);
            assertArrayEquals(expected, actual, 0f);
        } finally {
            ops.clearLastError();
            release(ops, target, targetDevice);
            release(ops, source, sourceDevice);
            ops.setDevice(original);
        }
    }

    /** A buffer on the current device whose special copy holds {@code values}. */
    private static OpaqueDataBuffer deviceBuffer(NativeOps ops, float[] values) {
        OpaqueDataBuffer buffer = ops.allocateDataBuffer(values.length, DataType.FLOAT.toInt(), true);
        assertNotNull(buffer);
        assertFalse(ops.dbSpecialBuffer(buffer).isNull());
        new FloatPointer(ops.dbPrimaryBuffer(buffer)).put(values);
        ops.dbTickHostWrite(buffer);
        ops.dbSyncToSpecial(buffer);
        return buffer;
    }

    private static float[] primary(NativeOps ops, OpaqueDataBuffer buffer, int length) {
        float[] values = new float[length];
        new FloatPointer(ops.dbPrimaryBuffer(buffer)).get(values);
        return values;
    }

    private static void release(NativeOps ops, OpaqueDataBuffer buffer, int device) {
        if (buffer == null) return;
        ops.setDevice(device);
        ops.streamSynchronize(ops.lcExecutionStream(ops.defaultLaunchContext()));
        ops.deleteDataBuffer(buffer);
    }

    /** Device natives of a CUDA backend with at least two devices. */
    private static NativeOps twoDeviceOps() {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")));
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two CUDA devices");
        return ops;
    }

    /** As {@link #twoDeviceOps()}, without peer access: only then does failover use host-resident memory. */
    private static NativeOps failoverOps() {
        NativeOps ops = twoDeviceOps();
        assumeFalse(ops.isPeerAccessSupported(0, 1) || ops.isPeerAccessSupported(1, 0),
                "With peer access, failover lands in the other device's pool instead of host memory");
        return ops;
    }

    /** A native failure reports to the launch context of the device current when it failed. */
    private static void clearLastErrorOnEveryDevice(NativeOps ops) {
        int current = ops.getDevice();
        for (int device = 0; device < ops.getAvailableDevices(); device++) {
            ops.setDevice(device);
            ops.clearLastError();
        }
        ops.setDevice(current);
    }

    /** The device budget applies only once the current device's pool is initialized. */
    private static void initializePool(NativeOps ops) {
        release(ops, ops.allocateDataBuffer(1, DataType.FLOAT.toInt(), true), ops.getDevice());
    }

    /**
     * A buffer the pool served from host-resident failover memory tagged with the current device,
     * forced by a one-byte device budget.
     */
    private static OpaqueDataBuffer failoverBuffer(NativeOps ops, int length) {
        Environment env = Nd4j.getEnvironment();
        int device = ops.getDevice();
        initializePool(ops);
        long counter = env.getDeviceCounter(device);
        OpaqueDataBuffer buffer;
        env.setMaxDeviceMemory(1L);
        try {
            buffer = ops.allocateDataBuffer(length, DataType.FLOAT.toInt(), true);
        } finally {
            // -1 is the unbounded default.
            env.setMaxDeviceMemory(-1L);
        }
        assertNotNull(buffer);
        try {
            assertFalse(ops.dbSpecialBuffer(buffer).isNull());
            assertEquals(device, ops.dbDeviceId(buffer), "failover memory keeps the requesting device tag");
            assertHostResident(env, device, counter, length);
        } catch (AssertionError e) {
            release(ops, buffer, device);
            throw e;
        }
        return buffer;
    }

    /** Host-resident failover memory is not charged to the device it is tagged with. */
    private static void assertHostResident(Environment env, int device, long counterBefore, int length) {
        long charged = env.getDeviceCounter(device) - counterBefore;
        assertTrue(charged < length * 4L, "expected host-resident failover memory, but device " + device
                + " was charged " + charged + " bytes");
    }

    /**
     * A raw copy takes pointers, not buffers, so no write event orders it after an upload: it waits only
     * for its own stream. Drains the launch-context stream of every device, where dbSyncToSpecial queues
     * uploads, and keeps the current device.
     */
    private static void awaitUploads(NativeOps ops) {
        int current = ops.getDevice();
        for (int device = 0; device < ops.getAvailableDevices(); device++) {
            ops.setDevice(device);
            ops.clearLastError();
            ops.streamSynchronize(ops.lcExecutionStream(ops.defaultLaunchContext()));
            assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
        }
        ops.setDevice(current);
    }

    /** A raw device-to-device copy between two special allocations, issued from the current device. */
    private static void rawCopy(NativeOps ops, OpaqueDataBuffer target, OpaqueDataBuffer source, long bytes,
                                boolean async) {
        int caller = ops.getDevice();
        awaitUploads(ops);
        Pointer stream = ops.lcExecutionStream(ops.defaultLaunchContext());
        ops.clearLastError();
        int copied = async
                ? ops.memcpyAsync(ops.dbSpecialBuffer(target), ops.dbSpecialBuffer(source), bytes, DEVICE_TO_DEVICE, stream)
                : ops.memcpySync(ops.dbSpecialBuffer(target), ops.dbSpecialBuffer(source), bytes, DEVICE_TO_DEVICE, null);
        assertEquals(1, copied, () -> "raw copy failed with CUDA error " + ops.lastErrorCode() + ": "
                + ops.lastErrorMessage());
        assertEquals(caller, ops.getDevice(), "a raw copy restores the caller's device");
        if (async) ops.streamSynchronize(stream);
        assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
    }

    /** The leading values of the special allocation, marked as the newest write first. */
    private static float[] readSpecial(NativeOps ops, OpaqueDataBuffer buffer, int length) {
        ops.dbTickDeviceWrite(buffer);
        ops.dbSyncToPrimary(buffer);
        return primary(ops, buffer, length);
    }

    /**
     * Records {@code operation} under stream capture on {@code captureDevice} and replays it twice.
     * Before the second replay {@code refill} is copied into the source of a buffer-to-buffer copy
     * (operations 0, 1, 6, 7 and 8), and otherwise into the target, so only a replay that re-runs the
     * transfer produces the expected values. Before every replay the hook overwrites both buffers' host
     * copies, so a replay that re-reads host memory instead of its capture-time snapshot fails too.
     */
    private static void captureAndReplay(NativeOps ops, OpaqueDataBuffer target, OpaqueDataBuffer source,
                                         OpaqueDataBuffer refill, int captureDevice, int operation) {
        int caller = ops.getDevice();
        ops.clearLastError();
        ops.dbCaptureAndReplay(target, source, refill, captureDevice, operation, 2);
        assertEquals(caller, ops.getDevice(), "capture and replay restore the caller's device");
        assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
    }

    /** A buffer on the current device whose special allocation alone is actual, holding {@code values}. */
    private static OpaqueDataBuffer specialOnlyBuffer(NativeOps ops, float[] values) {
        OpaqueDataBuffer buffer = deviceBuffer(ops, values);
        ops.dbTickDeviceWrite(buffer);
        return buffer;
    }

    private static float[] filled(int length, float value) {
        float[] values = new float[length];
        Arrays.fill(values, value);
        return values;
    }

    /** Values only a replay that re-reads its refilled source can produce. */
    private static float[] refillValues(int length) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = 100f + 0.5f * i;
        return values;
    }

    private static float[] ramp(int length) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = i - 8.25f;
        return values;
    }
}
