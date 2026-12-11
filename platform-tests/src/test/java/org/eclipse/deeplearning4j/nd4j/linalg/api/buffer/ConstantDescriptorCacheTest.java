/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueConstantDataBuffer;

import java.lang.reflect.Constructor;
import java.lang.reflect.Method;

import static org.junit.jupiter.api.Assertions.*;

/** Exercises the active CPU/CUDA/Vulkan binding without a backend-specific test dependency. */
@NativeTag
@Execution(ExecutionMode.SAME_THREAD)
class ConstantDescriptorCacheTest {
    private static final long NAN_A = 0x7ff8000000000053L;
    private static final long NAN_B = 0x7ff8000000000054L;

    private static NativeOps nativeOps() {
        Nd4j.getBackend();
        return NativeOpsHolder.getInstance().getDeviceNativeOps();
    }

    @Test
    void descriptorEqualityAndOrderUseRawBits() throws Exception {
        NativeOps ops = nativeOps();
        Class<?> type = Class.forName(ops.getClass().getName() + "$ConstantDescriptor");
        Constructor<?> ctor = type.getConstructor(double[].class, int.class);
        Method equal = type.getMethod("equals", type);
        Method less = type.getMethod("lessThan", type);
        double nan = Double.longBitsToDouble(NAN_A);
        double[][] keys = {
                {}, {0.0}, {-0.0}, {1.0}, {-1.0},
                {Double.POSITIVE_INFINITY}, {Double.NEGATIVE_INFINITY},
                {nan}, {Double.longBitsToDouble(NAN_B)},
                {Double.longBitsToDouble(NAN_A | Long.MIN_VALUE)},
                {nan, 0.0}, {nan, -0.0}
        };
        for (double[] left : keys) {
            try (Pointer a = (Pointer) ctor.newInstance(left, left.length)) {
                assertEquals(true, equal.invoke(a, a), "NaN descriptor must be reflexive");
                assertEquals(false, less.invoke(a, a), "Key order must be irreflexive");
                for (double[] right : keys) {
                    try (Pointer b = (Pointer) ctor.newInstance(right, right.length)) {
                        int cmp = compareBits(left, right);
                        assertEquals(cmp == 0, equal.invoke(a, b), "Raw-bit equality");
                        assertEquals(cmp < 0, less.invoke(a, b), "Raw-bit lexicographic order");
                        assertEquals(cmp > 0, less.invoke(b, a), "Reverse key order");
                    }
                }
            }
        }
    }

    private static int compareBits(double[] left, double[] right) {
        for (int i = 0; i < Math.min(left.length, right.length); ++i) {
            int cmp = Long.compareUnsigned(Double.doubleToRawLongBits(left[i]),
                    Double.doubleToRawLongBits(right[i]));
            if (cmp != 0) return cmp;
        }
        return Integer.compare(left.length, right.length);
    }

    /**
     * {@code OpaqueConstantDataBuffer} is returned {@code @ByVal} by JavaCPP, so {@code buf.address()}
     * is the per-call wrapper slot ({@code ConstantDataBuffer**}) rather than the cached
     * {@code ConstantDataBuffer*} pointer stored inside it.
     */
    private static long cachedBufferHandle(OpaqueConstantDataBuffer buf) {
        return new LongPointer(buf).get(0);
    }

    @Test
    void repeatedNaNAndSignedZeroConstantsReuseOnlyIdenticalKeys() {
        NativeOps ops = nativeOps();
        long[] bits = {0L, Long.MIN_VALUE, NAN_A, NAN_B, NAN_A | Long.MIN_VALUE};
        OpaqueConstantDataBuffer[] doubles = new OpaqueConstantDataBuffer[bits.length];
        for (int i = 0; i < bits.length; ++i) {
            double[] values = {Double.longBitsToDouble(bits[i]), 1.25, -2.5, 3.75, 4.5, -5.25, 6.5, 7.75};
            try (DoublePointer source = new DoublePointer(values)) {
                doubles[i] = ops.constantBufferDouble(DataType.DOUBLE.toInt(), source, values.length);
            }
            assertNotNull(doubles[i]);
            assertFalse(doubles[i].isNull());
            assertEquals(values.length, ops.getConstantDataBufferLength(doubles[i]));
            assertEquals(Double.BYTES, ops.getConstantDataBufferSizeOf(doubles[i]));
            DoublePointer primary = new DoublePointer(ops.getConstantDataBufferPrimary(doubles[i]));
            assertFalse(primary.isNull());
            for (int e = 0; e < values.length; ++e) {
                assertEquals(Double.doubleToRawLongBits(values[e]), Double.doubleToRawLongBits(primary.get(e)),
                        "DOUBLE constant must preserve NaN payloads and signed zero at " + e);
            }
            for (int j = 0; j < i; ++j) {
                assertNotEquals(cachedBufferHandle(doubles[j]), cachedBufferHandle(doubles[i]),
                        "Distinct bit keys must not alias");
            }
            for (int repeat = 0; repeat < 3; ++repeat) {
                // Independent source storage must still resolve to the same cache entry.
                try (DoublePointer source = new DoublePointer(values)) {
                    OpaqueConstantDataBuffer again = ops.constantBufferDouble(DataType.DOUBLE.toInt(), source,
                            values.length);
                    assertNotNull(again);
                    assertEquals(cachedBufferHandle(doubles[i]), cachedBufferHandle(again),
                            "Identical bits must reuse the cache entry");
                    assertEquals(primary.address(), ops.getConstantDataBufferPrimary(again).address());
                }
            }
            OpaqueConstantDataBuffer floats;
            try (DoublePointer source = new DoublePointer(values)) {
                floats = ops.constantBufferDouble(DataType.FLOAT.toInt(), source, values.length);
            }
            assertNotNull(floats);
            assertFalse(floats.isNull());
            assertNotEquals(cachedBufferHandle(doubles[i]), cachedBufferHandle(floats),
                    "Each dtype needs its own buffer");
            assertEquals(Float.BYTES, ops.getConstantDataBufferSizeOf(floats));
            FloatPointer floatPrimary = new FloatPointer(ops.getConstantDataBufferPrimary(floats));
            assertFalse(floatPrimary.isNull());
            for (int e = 0; e < values.length; ++e) {
                if (Double.isNaN(values[e])) {
                    assertTrue(Float.isNaN(floatPrimary.get(e)), "FLOAT conversion must retain NaN");
                } else {
                    assertEquals(Float.floatToRawIntBits((float) values[e]),
                            Float.floatToRawIntBits(floatPrimary.get(e)), "FLOAT conversion must retain signed zero");
                }
            }
            try (DoublePointer source = new DoublePointer(values)) {
                OpaqueConstantDataBuffer again = ops.constantBufferDouble(DataType.FLOAT.toInt(), source, values.length);
                assertNotNull(again);
                assertEquals(cachedBufferHandle(floats), cachedBufferHandle(again),
                        "FLOAT NaN constants must also reuse the cache entry");
            }
            // Constants are owned by ConstantHelper, not by this test; never delete them.
        }
    }
}
