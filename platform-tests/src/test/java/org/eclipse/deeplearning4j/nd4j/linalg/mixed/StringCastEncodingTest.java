/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.bytedeco.javacpp.BytePointer;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * castTo between the string dtypes re-encodes every string exactly. The native cast (cast op -> NDArray::cast -> asS ->
 * StringUtils' UTF conversions) used to copy 8x its offset header (an over-read of the offsets and an over-write past the
 * header, past the buffer when the payload is short), delete its shape vector twice, and convert every element after
 * the first with its absolute end offset as its length; the cast op refused strings outright.
 *
 * <p>Cases: every (from, to) pair of UTF8/UTF16/UTF32, over strings with empty elements, 2-, 3- and 4-byte UTF-8 code
 * points, an embedded NUL and surrogate pairs, at n = 12 and at n = 64 one-byte strings (a header seven times its
 * payload, where the 8x header copy runs past the buffer), plus a rank-0 string. Each cast must read back the same
 * strings, keep the shape, round-trip to its source dtype, and hold the exact native storage (offset header + code
 * units, host order) on nd4j-native.
 *
 * <p>Expected before the fix: RED, every cross-type case throwing "cast: input must be numeric or BOOL" (the cast op's
 * admission). With it: GREEN on nd4j-native (and nd4j-cuda-12.9 in the CUDA round).
 */
public class StringCastEncodingTest extends BaseND4JTest {
    private static final String[] TEXT = {"alpha", "", "héllo", "漢字", "nul\u0000mid",
            "𝄞 clef", "z", "", "ü", "€uro", "😀", "end"};
    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};

    static Stream<Arguments> castPairs() {
        List<Arguments> pairs = new ArrayList<>();
        for (DataType from : STRING_TYPES)
            for (DataType to : STRING_TYPES) pairs.add(Arguments.of(from, to));
        return pairs.stream();
    }

    private static String[] shortStrings(int n) {
        String[] strings = new String[n];
        for (int i = 0; i < n; i++) strings[i] = String.valueOf((char) ('a' + i % 26));
        return strings;
    }

    private static INDArray strings(String[] values, DataType type, long... shape) {
        return Nd4j.create(Nd4j.createTypedBuffer(values, type), shape, Nd4j.getStrides(shape, 'c'), 0L, 'c', type);
    }

    @ParameterizedTest(name = "{0} -> {1}")
    @MethodSource("castPairs")
    public void testStringCastReencodesEveryString(DataType from, DataType to) {
        checkCast(TEXT, from, to, 3, 4);
        checkCast(shortStrings(64), from, to, 8, 8);
    }

    @ParameterizedTest(name = "{0} -> {1}")
    @MethodSource("castPairs")
    public void testStringCastRoundTrips(DataType from, DataType to) {
        INDArray source = strings(TEXT, from, 3, 4);
        INDArray back = source.castTo(to).castTo(from);
        assertEquals(from, back.dataType());
        assertArrayEquals(source.shape(), back.shape());
        for (int e = 0; e < TEXT.length; e++) assertEquals(TEXT[e], back.getString(e), from + "->" + to + "->" + from + " [" + e + "]");
    }

    @ParameterizedTest(name = "{0} -> {1}")
    @MethodSource("castPairs")
    public void testScalarStringCastKeepsRankZero(DataType from, DataType to) {
        INDArray scalar = strings(new String[] {"𝄞é"}, from);
        INDArray cast = scalar.castTo(to);
        assertEquals(to, cast.dataType());
        assertEquals(0, cast.rank(), from + "->" + to + " rank");
        assertEquals("𝄞é", cast.getString(0));
    }

    @ParameterizedTest(name = "{0} -> {1}")
    @MethodSource("castPairs")
    public void testStringCastStorageIsTheNativeLayout(DataType from, DataType to) {
        assumeTrue(Nd4j.getBackend().getClass().getName().toLowerCase(Locale.ROOT).contains("cpu"),
                "reads host storage directly; run with -Dbackend.artifactId=nd4j-native");
        for (String[] values : new String[][] {TEXT, shortStrings(64)}) {
            INDArray cast = strings(values, from, values.length).castTo(to);
            byte[] expected = expectedStorage(values, to);
            // The native primary the cast grew to hold the strings (what Utf8Buffer/Utf16Buffer/Utf32Buffer.getString
            // decode); the Java DataBuffer's cached pointer and length predate that growth.
            DataBuffer buffer = cast.data();
            byte[] actual = new byte[expected.length];
            new BytePointer(buffer.opaqueBuffer().primaryBuffer()).get(actual);
            assertArrayEquals(expected, actual, from + "->" + to + " storage, n = " + values.length);
        }
    }

    private static void checkCast(String[] values, DataType from, DataType to, long... shape) {
        INDArray source = strings(values, from, shape);
        INDArray cast = source.castTo(to);
        String context = from + "->" + to + " n=" + values.length;
        assertEquals(to, cast.dataType(), context + " dtype");
        assertArrayEquals(shape, cast.shape(), context + " shape");
        assertEquals(values.length, cast.length(), context + " length");
        for (int e = 0; e < values.length; e++) assertEquals(values[e], cast.getString(e), context + " [" + e + "]");
        // The source is unchanged by the cast.
        for (int e = 0; e < values.length; e++) assertEquals(values[e], source.getString(e), context + " source [" + e + "]");
    }

    /** The storage libnd4j holds for `values` at `type`: byte offsets as longs, then the code units, in host order. */
    private static byte[] expectedStorage(String[] values, DataType type) {
        byte[][] units = new byte[values.length][];
        int payload = 0;
        for (int e = 0; e < values.length; e++) {
            String value = values[e];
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
        ByteBuffer storage = ByteBuffer.allocate((values.length + 1) * Long.BYTES + payload).order(ByteOrder.nativeOrder());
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
