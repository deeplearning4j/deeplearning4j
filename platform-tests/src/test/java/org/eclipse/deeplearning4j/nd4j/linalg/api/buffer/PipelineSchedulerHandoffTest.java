/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.PointerPointer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.junit.jupiter.params.provider.Arguments.arguments;

/**
 * PipelineScheduler's stage-to-stage hand-off (sendActivations/receiveActivations and
 * sendGradients/receiveGradients), driven through {@code NativeOps.pipelineSchedulerHandoff}. A same-device hand-off
 * passes the producer's array itself; a cross-device one must deliver a copy that lives on the consuming stage's
 * device. Before the fix every hand-off aliased the producer's array whatever the devices, so a consumer on another
 * device read memory owned by the producer's device.
 */
@NativeTag
@Isolated("Changes the native thread device")
@Timeout(120)
public class PipelineSchedulerHandoffTest {
    // dtmTransfer operation: a raw cudaMemcpy that bypasses the DataTransferManager.
    private static final int RAW_COPY = 6;
    // dtmControl operations.
    private static final int POINTER_ATTRIBUTES = 17;
    private static final int CURRENT_DEVICE = 19;
    private static final int NO_SCOPE = 0;
    private static final int CUDA_MEMORY_TYPE_DEVICE = 2;

    private NativeOps ops;

    @BeforeEach
    void setUp() {
        ops = Nd4j.getNativeOps();
        ops.clearLastError();
    }

    @AfterEach
    void tearDown() {
        if (isCuda()) {
            int devices = ops.getAvailableDevices();
            for (int device = 0; device < devices; device++) {
                ops.setDevice(device);
                ops.clearLastError();
            }
            useDevice(0);
        } else {
            ops.clearLastError();
        }
    }

    /** On one device the consuming stage reads the producer's array: the same native array, with its values. */
    @ParameterizedTest(name = "gradients={0}")
    @ValueSource(booleans = {false, true})
    void sameDeviceHandoffPassesTheProducersArray(boolean gradients) {
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        float[] expected = iota(24, 3);
        INDArray source = Nd4j.create(expected, new long[] {4, 6}, 'c');

        try (OpaqueNDArray from = OpaqueNDArray.fromINDArrayUncached(source)) {
            // Aliases `from`: never deleted or closed on its own.
            OpaqueNDArray received = ops.pipelineSchedulerHandoff(from, device, device, gradients);
            assertEquals(0, ops.lastErrorCode(), ops.lastErrorMessage());
            assertNotNull(received);
            assertNotEquals(0L, arrayAddress(received), "the consuming stage received nothing");
            assertEquals(arrayAddress(from), arrayAddress(received), "a same-device hand-off must pass the array itself");
            assertEquals(expected.length, ops.getOpaqueNDArrayLength(received));
        }
        assertArrayEquals(expected, source.data().asFloat());
    }

    /**
     * The CPU build has one device, so a hand-off to device 1 cannot be honoured. It must fail with an error instead
     * of silently passing the producer's array, as it did before the fix.
     */
    @ParameterizedTest(name = "gradients={0}")
    @ValueSource(booleans = {false, true})
    void cpuCrossDeviceHandoffFailsClosed(boolean gradients) {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.NATIVE_CPU, "CPU backend only");
        INDArray source = Nd4j.create(iota(8, 0), new long[] {8}, 'c');

        try (OpaqueNDArray from = OpaqueNDArray.fromINDArrayUncached(source)) {
            OpaqueNDArray received = ops.pipelineSchedulerHandoff(from, 0, 1, gradients);
            assertEquals(0L, arrayAddress(received), "an impossible hand-off must not return an array");
            assertNotEquals(0, ops.lastErrorCode(), "an impossible hand-off must set the error context");
            String message = ops.lastErrorMessage();
            assertNotNull(message);
            assertTrue(message.contains("transferring " + (gradients ? "gradients" : "activations")
                            + " from device 0 to device 1"), message);
        } finally {
            ops.clearLastError();
        }
    }

    static Stream<Arguments> crossDeviceHandoffs() {
        return Stream.of(
                arguments(0, 1, false),
                arguments(1, 0, false),
                arguments(0, 1, true),
                arguments(1, 0, true));
    }

    /**
     * Across devices the consuming stage must get its own array on its own device holding the producer's values,
     * the producer's array must be untouched, and the caller's device must be current again afterwards.
     */
    @ParameterizedTest(name = "device {0} -> device {1}, gradients={2}")
    @MethodSource("crossDeviceHandoffs")
    @Tag("cuda-only")
    void cudaCrossDeviceHandoffCopiesToTheConsumersDevice(int srcDevice, int dstDevice, boolean gradients) {
        assumeTrue(isCuda(), "CUDA backend only");
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two CUDA devices");
        useDevice(srcDevice);

        int length = 4096;
        float[] base = iota(length, 1);
        float[] expected = new float[length];
        for (int i = 0; i < length; i++) {
            expected[i] = 2 * base[i];
        }
        INDArray source = Nd4j.create(base, new long[] {64, 64}, 'c');
        // Computed on the producer's device, so only its device side holds the values the consumer must see.
        source.muli(2);
        OpaqueDataBuffer sourceBuffer = source.data().opaqueBuffer();
        assertEquals(srcDevice, ops.dbDeviceId(sourceBuffer), "the producer's array must live on its device");

        try (OpaqueNDArray from = OpaqueNDArray.fromINDArrayUncached(source)) {
            Pointer sourceSpecial = ops.getOpaqueNDArraySpecialBufferNoSync(from);
            OpaqueNDArray received = ops.pipelineSchedulerHandoff(from, srcDevice, dstDevice, gradients);
            assertEquals(0, ops.lastErrorCode(), ops.lastErrorMessage());
            assertNotNull(received);
            assertNotEquals(0L, arrayAddress(received), "the consuming stage received nothing");
            try {
                assertCurrentDevice(srcDevice);
                assertNotEquals(arrayAddress(from), arrayAddress(received), "the consumer must not get the producer's array");
                assertEquals(length, ops.getOpaqueNDArrayLength(received));

                Pointer special = ops.getOpaqueNDArraySpecialBufferNoSync(received);
                assertFalse(isNull(special), "the received array has no device memory");
                assertNotEquals(sourceSpecial.address(), special.address(),
                        "the consumer must not read the producer's device memory");
                double[] attributes = control(POINTER_ATTRIBUTES, special.address());
                assertEquals(CUDA_MEMORY_TYPE_DEVICE, (int) attributes[0], "memory type");
                assertEquals(dstDevice, (int) attributes[1], "the received array must live on the consumer's device");

                assertArrayEquals(expected, readDevice(dstDevice, special, length),
                        "the consumer must see the producer's values");
                assertCurrentDevice(srcDevice);
            } finally {
                ops.deleteNDArray(received);
            }
        }
        assertArrayEquals(expected, source.data().asFloat(), "the producer's array must be unchanged");
    }

    /**
     * The native array a handle names. JavaCPP returns OpaqueNDArray by value, so every handle is its own cell holding
     * the array pointer: two handles to one array differ in address(), and a null result is a non-null cell.
     */
    private static long arrayAddress(OpaqueNDArray handle) {
        if (handle == null || handle.isNull()) {
            return 0L;
        }
        Pointer array = new PointerPointer<>(handle).get(0);
        return array == null ? 0L : array.address();
    }

    private boolean isCuda() {
        return "CUDA".equalsIgnoreCase(Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend"));
    }

    /** Moves both ND4J's thread affinity and the native current device. */
    private void useDevice(int device) {
        Nd4j.getAffinityManager().setDeviceForCurrentThread(device);
        assertEquals(1, ops.setDevice(device));
    }

    private void assertCurrentDevice(int expected) {
        double[] current = control(CURRENT_DEVICE, 0);
        assertEquals(expected, (int) current[0], "cudaGetDevice");
        assertEquals(expected, (int) current[1], "AffinityManager::currentDeviceId");
    }

    private double[] control(int operation, long idOrBytes) {
        double[] slots = new double[16];
        String error = ops.dtmControl(operation, idOrBytes, 0, 0, NO_SCOPE, slots);
        assertTrue(error == null || error.isEmpty(), () -> "unexpected failure: " + error);
        return slots;
    }

    /** Reads device memory with the hooks' raw cudaMemcpy, so the check never goes through the code under test. */
    private float[] readDevice(int device, Pointer source, int length) {
        FloatPointer host = new FloatPointer(length);
        try {
            double[] slots = new double[16];
            String error = ops.dtmTransfer(source, host, (long) length * Float.BYTES, device, device, RAW_COPY,
                    NO_SCOPE, slots);
            assertTrue(error == null || error.isEmpty(), () -> "raw copy failed: " + error);
            float[] values = new float[length];
            host.get(values);
            return values;
        } finally {
            host.deallocate();
        }
    }

    private static boolean isNull(Pointer pointer) {
        return pointer == null || pointer.isNull();
    }

    private static float[] iota(int length, float start) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = start + i;
        }
        return values;
    }
}
