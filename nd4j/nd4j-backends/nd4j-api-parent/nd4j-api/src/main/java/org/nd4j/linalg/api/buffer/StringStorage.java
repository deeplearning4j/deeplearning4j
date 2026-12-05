/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Collection;

/**
 * The storage of a string array, in the layout libnd4j reads and writes (NDArray's string constructors,
 * graph/FlatStringStorage.h): (n + 1) int64 BYTE offsets, then the payload of code units, all in host byte order.
 * UTF8 code units are UTF-8 bytes, UTF16 code units are UTF-16 chars (2 bytes; a supplementary character takes a
 * surrogate pair) and UTF32 code units are code points (4 bytes). Every Java string buffer encodes and decodes through
 * this class, so Java and native read the same bytes as the same strings.
 */
public final class StringStorage {

    private StringStorage() {
    }

    /** Whether {@code type} is one of the string data types. */
    public static boolean isStringType(DataType type) {
        return type == DataType.UTF8 || type == DataType.UTF16 || type == DataType.UTF32;
    }

    /** Bytes per code unit of a string data type. */
    public static int unitBytes(DataType type) {
        switch (type) {
            case UTF8:
                return 1;
            case UTF16:
                return 2;
            case UTF32:
                return 4;
            default:
                throw new IllegalArgumentException("Not a string data type: " + type);
        }
    }

    /** Bytes of the offset header of {@code numWords} strings. */
    public static long headerBytes(long numWords) {
        return Math.multiplyExact(Math.addExact(numWords, 1L), (long) Long.BYTES);
    }

    /** The code units of {@code value} in {@code type}'s encoding, in host byte order. */
    public static byte[] encodeElement(String value, DataType type) {
        switch (type) {
            case UTF8:
                return value.getBytes(StandardCharsets.UTF_8);
            case UTF16: {
                ByteBuffer units = ByteBuffer.allocate(Math.multiplyExact(value.length(), 2))
                        .order(ByteOrder.nativeOrder());
                for (int i = 0; i < value.length(); i++) {
                    units.putChar(value.charAt(i));
                }
                return units.array();
            }
            case UTF32: {
                int[] codePoints = value.codePoints().toArray();
                ByteBuffer units = ByteBuffer.allocate(Math.multiplyExact(codePoints.length, 4))
                        .order(ByteOrder.nativeOrder());
                for (int codePoint : codePoints) {
                    units.putInt(codePoint);
                }
                return units.array();
            }
            default:
                throw new IllegalArgumentException("Not a string data type: " + type);
        }
    }

    /** The string whose code units, in {@code type}'s encoding and host byte order, are {@code units}. */
    public static String decodeElement(byte[] units, DataType type) {
        int width = unitBytes(type);
        if (units.length % width != 0) {
            throw new IllegalStateException(type + " string storage holds " + units.length
                    + " bytes, not a whole number of " + width + "-byte code units");
        }
        switch (type) {
            case UTF8:
                return new String(units, StandardCharsets.UTF_8);
            case UTF16: {
                char[] chars = new char[units.length / 2];
                ByteBuffer.wrap(units).order(ByteOrder.nativeOrder()).asCharBuffer().get(chars);
                return new String(chars);
            }
            default: {
                int[] codePoints = new int[units.length / 4];
                ByteBuffer.wrap(units).order(ByteOrder.nativeOrder()).asIntBuffer().get(codePoints);
                return new String(codePoints, 0, codePoints.length);
            }
        }
    }

    /** The whole storage of {@code strings} in {@code type}'s encoding: the offset header, then the payload. */
    public static byte[] encode(Collection<String> strings, DataType type) {
        byte[][] encoded = new byte[strings.size()][];
        long payloadBytes = 0;
        int e = 0;
        for (String value : strings) {
            encoded[e] = encodeElement(value, type);
            payloadBytes = Math.addExact(payloadBytes, encoded[e].length);
            e++;
        }
        long totalBytes = Math.addExact(headerBytes(strings.size()), payloadBytes);
        if (totalBytes > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("String storage of " + totalBytes
                    + " bytes exceeds the limit of one Java array");
        }
        ByteBuffer storage = ByteBuffer.allocate((int) totalBytes).order(ByteOrder.nativeOrder());
        long offset = 0;
        for (byte[] units : encoded) {
            storage.putLong(offset);
            offset += units.length;
        }
        storage.putLong(offset);
        for (byte[] units : encoded) {
            storage.put(units);
        }
        return storage.array();
    }

    /** Bytes of the storage of {@code numWords} strings at {@code storage}: the header plus the payload end it records. */
    public static long storageBytes(Pointer storage, long numWords) {
        long payloadEnd = new LongPointer(storage).get(numWords);
        if (payloadEnd < 0) {
            throw new IllegalStateException("Invalid string storage payload end " + payloadEnd);
        }
        return Math.addExact(headerBytes(numWords), payloadEnd);
    }

    /** Element {@code index} of the storage of {@code numWords} strings at {@code storage}, in {@code type}'s encoding. */
    public static String decode(Pointer storage, long numWords, long index, DataType type) {
        if (index < 0 || index >= numWords) {
            throw new IndexOutOfBoundsException("String index " + index + " outside [0," + numWords + ")");
        }
        LongPointer offsets = new LongPointer(storage);
        long start = offsets.get(index);
        long end = offsets.get(index + 1);
        if (start < 0 || end < start || end - start > Integer.MAX_VALUE) {
            throw new IllegalStateException("Invalid string storage offsets " + start + ".." + end
                    + " at index " + index);
        }
        byte[] units = new byte[(int) (end - start)];
        new BytePointer(storage).position(headerBytes(numWords) + start).get(units);
        return decodeElement(units, type);
    }

    /**
     * Converts {@code storage}, the storage of {@code numWords} strings written in {@code serializedOrder}, to host
     * byte order in place: the offsets and, for UTF16/UTF32, every code unit. UTF8's one-byte units need no swap.
     */
    public static void toHostOrder(byte[] storage, long numWords, DataType type, ByteOrder serializedOrder) {
        if (serializedOrder.equals(ByteOrder.nativeOrder())) {
            return;
        }
        long header = headerBytes(numWords);
        if (numWords < 0 || storage.length < header) {
            throw new IllegalArgumentException(type + " storage of " + storage.length
                    + " bytes is shorter than the offset header of " + numWords + " strings");
        }
        swapUnits(storage, 0, (int) header, Long.BYTES);
        int width = unitBytes(type);
        if (width > 1) {
            swapUnits(storage, (int) header, storage.length, width);
        }
    }

    /**
     * The host-order storage of {@code numWords} strings of {@code type} that {@code buffer} holds from its position: the
     * offset header, then the payload up to the end that header records. Bytes past that end are not part of the
     * storage. The storage is checked as {@link #checkStorage} checks it; {@code buffer}'s position is not moved.
     */
    public static byte[] storageFrom(ByteBuffer buffer, long numWords, DataType type) {
        if (numWords < 0) {
            throw new IllegalArgumentException("Negative string count " + numWords);
        }
        ByteBuffer view = buffer.duplicate().order(ByteOrder.nativeOrder());
        long header = headerBytes(numWords);
        if (view.remaining() < header) {
            throw new IllegalArgumentException(type + " storage of " + view.remaining()
                    + " bytes is shorter than the offset header of " + numWords + " strings");
        }
        long payloadEnd = view.getLong(view.position() + (int) (numWords * Long.BYTES));
        if (payloadEnd < 0 || payloadEnd > view.remaining() - header) {
            throw new IllegalArgumentException(type + " storage records a payload of " + payloadEnd + " bytes but "
                    + (view.remaining() - header) + " follow its offset header");
        }
        byte[] storage = new byte[(int) (header + payloadEnd)];
        view.get(storage);
        checkStorage(storage, numWords, type);
        return storage;
    }

    /**
     * Checks that {@code storage} is exactly the host-order storage of {@code numWords} strings of {@code type}: a whole
     * offset header whose offsets never decrease, fall on code-unit boundaries, and end at the end of the payload.
     */
    public static void checkStorage(byte[] storage, long numWords, DataType type) {
        if (numWords < 0) {
            throw new IllegalArgumentException("Negative string count " + numWords);
        }
        long header = headerBytes(numWords);
        if (storage.length < header) {
            throw new IllegalArgumentException(type + " storage of " + storage.length
                    + " bytes is shorter than the offset header of " + numWords + " strings");
        }
        long payloadBytes = storage.length - header;
        int width = unitBytes(type);
        ByteBuffer offsets = ByteBuffer.wrap(storage).order(ByteOrder.nativeOrder());
        long previous = 0;
        for (int e = 0; e <= (int) numWords; e++) {
            long offset = offsets.getLong(e * Long.BYTES);
            if (offset < previous || offset > payloadBytes || offset % width != 0) {
                throw new IllegalArgumentException(type + " storage offset " + e + " is " + offset
                        + " (previous " + previous + ", payload " + payloadBytes + " bytes, unit " + width + ")");
            }
            previous = offset;
        }
        if (previous != payloadBytes) {
            throw new IllegalArgumentException(type + " storage records a payload of " + previous
                    + " bytes but holds " + payloadBytes);
        }
    }

    private static void swapUnits(byte[] bytes, int from, int to, int width) {
        for (int unit = from; unit + width <= to; unit += width) {
            for (int i = unit, j = unit + width - 1; i < j; i++, j--) {
                byte held = bytes[i];
                bytes[i] = bytes[j];
                bytes[j] = held;
            }
        }
    }
}
