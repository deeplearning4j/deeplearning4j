/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.bytedeco.javacpp.BytePointer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Java string arrays must hold the storage libnd4j reads: (n + 1) int64 byte offsets, then UTF-8 bytes (UTF8), UTF-16
 * code units (UTF16) or code points (UTF32) in host byte order. The buffers used to write one truncated byte per Java
 * char and decode every type as UTF-8, so non-ASCII text, supplementary characters and every UTF16/UTF32 array were
 * corrupt, and getString on a UTF16/UTF32 array threw ClassCastException.
 */
public class StringStorageEncodingTest extends BaseND4JTest {
    private static final long[] SHAPE = {2, 3};
    // Empty, non-ASCII, embedded U+0000, and a supplementary-plane character (a UTF16 surrogate pair).
    private static final String[] STRINGS = {"alpha", "", "héllo", "nul\u0000mid", "𝄞 clef", "z"};

    static Stream<DataType> stringTypes() {
        return Stream.of(DataType.UTF8, DataType.UTF16, DataType.UTF32);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("stringTypes")
    public void testTypedStringsRoundTrip(DataType type) {
        assertStrings(type, Nd4j.createTypedBuffer(STRINGS, type));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("stringTypes")
    public void testStoredStringsRebuildTheSameArray(DataType type) {
        assertStrings(type, Nd4j.getDataBufferFactory().createStringBuffer(expectedStorage(type), STRINGS.length, type));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("stringTypes")
    public void testTypedStringStorageIsTheNativeLayout(DataType type) {
        assumeTrue(Nd4j.getBackend().getClass().getName().toLowerCase(Locale.ROOT).contains("cpu"),
                "reads host storage directly; run with -Dbackend.artifactId=nd4j-native");
        byte[] expected = expectedStorage(type);
        DataBuffer buffer = Nd4j.createTypedBuffer(STRINGS, type);
        assertEquals(expected.length, buffer.length(), type + " storage bytes");
        byte[] actual = new byte[expected.length];
        new BytePointer(buffer.pointer()).get(actual);
        assertArrayEquals(expected, actual, type + " storage");
    }

    @Test
    public void testIndexPastTheLastStringIsRejected() {
        INDArray array = Nd4j.create("a", "b");
        assertThrows(IndexOutOfBoundsException.class, () -> array.getString(2));
    }

    private static void assertStrings(DataType type, DataBuffer buffer) {
        INDArray array = Nd4j.create(buffer, SHAPE, Nd4j.getStrides(SHAPE, 'c'), 0L, 'c', type);
        assertEquals(type, array.dataType());
        assertEquals(STRINGS.length, array.length());
        for (int e = 0; e < STRINGS.length; e++) {
            assertEquals(STRINGS[e], array.getString(e), type + " element " + e);
        }
    }

    /** The storage libnd4j builds for STRINGS: byte offsets as longs, then the code units, in host order. */
    private static byte[] expectedStorage(DataType type) {
        byte[][] units = new byte[STRINGS.length][];
        int payload = 0;
        for (int e = 0; e < STRINGS.length; e++) {
            String value = STRINGS[e];
            if (type == DataType.UTF8) {
                units[e] = value.getBytes(StandardCharsets.UTF_8);
            } else if (type == DataType.UTF16) {
                ByteBuffer chars = ByteBuffer.allocate(value.length() * 2).order(ByteOrder.nativeOrder());
                for (char c : value.toCharArray()) chars.putChar(c);
                units[e] = chars.array();
            } else {
                int[] codePoints = value.codePoints().toArray();
                ByteBuffer points = ByteBuffer.allocate(codePoints.length * 4).order(ByteOrder.nativeOrder());
                for (int codePoint : codePoints) points.putInt(codePoint);
                units[e] = points.array();
            }
            payload += units[e].length;
        }
        ByteBuffer storage = ByteBuffer.allocate((STRINGS.length + 1) * Long.BYTES + payload)
                .order(ByteOrder.nativeOrder());
        long offset = 0;
        for (byte[] unit : units) {
            storage.putLong(offset);
            offset += unit.length;
        }
        storage.putLong(offset);
        for (byte[] unit : units) storage.put(unit);
        return storage.array();
    }
}
