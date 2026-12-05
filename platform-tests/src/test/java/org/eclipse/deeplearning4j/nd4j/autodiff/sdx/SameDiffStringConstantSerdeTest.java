/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.sdx;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.Collections;
import java.util.Locale;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * String constants must survive a SameDiff save/load, and the native loader must read the saved file. The serializer
 * sized arrays as length * width(), and width() is -1 for strings, so every string constant was classified as
 * appended, written as its first length() bytes (a truncated offset header), and rejected on load. Both storage paths
 * are covered: inline (storage under the 1 MiB append threshold) and appended.
 */
public class SameDiffStringConstantSerdeTest extends BaseND4JTest {
    private static final String NAME = "s";
    // Empty, non-ASCII, embedded U+0000, and a supplementary-plane character (a UTF16 surrogate pair).
    private static final String[] STRINGS = {"alpha", "", "héllo", "nul\u0000mid", "𝄞 clef", "z"};
    // Copies of STRINGS whose storage passes the 1 MiB append threshold in every encoding.
    private static final int APPENDED_COPIES = 40_000;

    @TempDir
    Path tempDir;

    @Override
    public long getTimeoutMilliseconds() {
        return 180_000L;
    }

    static Stream<Arguments> cases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType type : new DataType[]{DataType.UTF8, DataType.UTF16, DataType.UTF32}) {
            cases.add(Arguments.of(type, false));
            cases.add(Arguments.of(type, true));
        }
        return cases.build();
    }

    @ParameterizedTest(name = "{0} appended={1}")
    @MethodSource("cases")
    public void testStringConstantRoundTrips(DataType type, boolean appended) throws Exception {
        String[] values = values(appended);
        long[] shape = shape(values, appended);
        File file = save(type, values, shape);

        SameDiff loaded = SDZSerializer.load(file, false);
        INDArray restored = loaded.getArrForVarName(NAME);
        assertNotNull(restored, "the string constant was lost on save/load");
        assertEquals(type, restored.dataType());
        assertArrayEquals(shape, restored.shape());
        for (int e = 0; e < values.length; e++) {
            assertEquals(values[e], restored.getString(e), type + " element " + e);
        }
    }

    @ParameterizedTest(name = "{0} appended={1}")
    @MethodSource("cases")
    public void testNativeLoaderReadsSavedStringConstant(DataType type, boolean appended) throws Exception {
        assumeTrue(Nd4j.getBackend().getClass().getName().toLowerCase(Locale.ROOT).contains("cpu"),
                "reads native host storage directly; run with -Dbackend.artifactId=nd4j-native");
        String[] values = values(appended);
        long[] shape = shape(values, appended);
        File file = save(type, values, shape);

        NativeOps api = Nd4j.getNativeOps();
        Pointer model = api.loadModelFromFile(file.getAbsolutePath());
        assertNotNull(model, "native loadModelFromFile rejected the saved " + type + " constant");
        try {
            OpaqueNDArray array = api.getLoadedModelVariable(model, NAME);
            assertNotNull(array, "the native loader did not load the string constant");
            LongPointer info = api.getOpaqueNDArrayShapeInfo(array);
            assertNotNull(info);
            assertEquals(shape.length, info.get(0), "rank");
            long[] shapeInfo = new long[2 * shape.length + 4];
            info.get(shapeInfo);
            assertArrayEquals(shape, Shape.shape(shapeInfo));
            assertEquals(type, ArrayOptionsHelper.dataType(Shape.extras(shapeInfo)));

            byte[] expected = expectedStorage(values, type);
            Pointer data = api.getOpaqueNDArrayBuffer(array);
            assertNotNull(data, "the loaded string constant has no storage");
            byte[] actual = new byte[expected.length];
            new BytePointer(data).get(actual);
            assertArrayEquals(expected, actual, "native storage of the saved " + type + " constant");
        } finally {
            api.freeLoadedModel(model);
        }
    }

    private File save(DataType type, String[] values, long[] shape) throws Exception {
        INDArray constant = Nd4j.create(Nd4j.createTypedBuffer(values, type), shape,
                Nd4j.getStrides(shape, 'c'), 0L, 'c', type);
        SameDiff sd = SameDiff.create();
        sd.constant(NAME, constant);
        File file = tempDir.resolve("strings-" + type + ".sdz").toFile();
        SDZSerializer.save(sd, file, false, Collections.emptyMap());
        return file;
    }

    private static String[] values(boolean appended) {
        if (!appended) {
            return STRINGS.clone();
        }
        String[] values = new String[STRINGS.length * APPENDED_COPIES];
        for (int e = 0; e < values.length; e++) {
            values[e] = STRINGS[e % STRINGS.length];
        }
        return values;
    }

    private static long[] shape(String[] values, boolean appended) {
        return appended ? new long[]{values.length} : new long[]{2, 3};
    }

    /** The storage libnd4j builds for values: byte offsets as longs, then the code units, in host order. */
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
        ByteBuffer storage = ByteBuffer.allocate((values.length + 1) * Long.BYTES + payload)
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
