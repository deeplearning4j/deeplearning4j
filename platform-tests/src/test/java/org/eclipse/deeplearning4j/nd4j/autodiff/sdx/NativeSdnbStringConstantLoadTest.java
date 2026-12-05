/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.sdx;

import com.google.flatbuffers.FlatBufferBuilder;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.graph.ByteOrder;
import org.nd4j.graph.DType;
import org.nd4j.graph.FlatArray;
import org.nd4j.graph.FlatGraph;
import org.nd4j.graph.FlatVariable;
import org.nd4j.graph.VarType;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The native model loader (loadModelFromFile, then SdnbReader::loadFlatArray) must restore a string constant as a
 * string array in its own encoding. It used to map every FlatBuffers data type outside a 13-entry table (the three
 * string types, both FP8 types, QINT8/QINT16, HALF2, and INHERIT) to FLOAT32 and copy the offset header and payload
 * as fixed-width elements. The fixtures are FlatGraphs built here with the flatbuffers classes, because
 * SameDiffSerializer does not write string constants. Storage is written in both byte orders, so the swap path runs on
 * a little-endian host. CPU scope: the restored storage is read from host memory below.
 */
public class NativeSdnbStringConstantLoadTest extends BaseND4JTest {
    private static final String NAME = "s";
    private static final long[] SHAPE = {2, 3};
    // Empty, non-ASCII, embedded U+0000, and a supplementary-plane character (a UTF16 surrogate pair).
    private static final String[] STRINGS = {"alpha", "", "héllo", "nul\u0000mid", "𝄞 clef", "z"};

    @TempDir
    Path tempDir;

    static Stream<Arguments> encodings() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType type : new DataType[]{DataType.UTF8, DataType.UTF16, DataType.UTF32}) {
            cases.add(Arguments.of(type, false));
            cases.add(Arguments.of(type, true));
        }
        return cases.build();
    }

    @ParameterizedTest(name = "{0} bigEndian={1}")
    @MethodSource("encodings")
    public void testLoadedStringConstantKeepsItsEncoding(DataType type, boolean bigEndian) throws Exception {
        assumeCpu();
        NativeOps api = Nd4j.getNativeOps();
        File file = writeModel(flatType(type), storage(type, bigEndian, false), bigEndian);
        Pointer model = api.loadModelFromFile(file.getAbsolutePath());
        assertNotNull(model, "native loadModelFromFile rejected the " + type + " constant");
        try {
            OpaqueNDArray array = api.getLoadedModelVariable(model, NAME);
            assertNotNull(array, "the string constant was not loaded");
            LongPointer info = api.getOpaqueNDArrayShapeInfo(array);
            assertNotNull(info);
            assertEquals(SHAPE.length, info.get(0), "rank");
            long[] shapeInfo = new long[2 * SHAPE.length + 4];
            info.get(shapeInfo);
            assertArrayEquals(SHAPE, Shape.shape(shapeInfo));
            assertEquals(type, ArrayOptionsHelper.dataType(Shape.extras(shapeInfo)));

            // The restored array's own storage: the same offsets and code units, in host (little-endian) order.
            byte[] expected = storage(type, false, false);
            Pointer data = api.getOpaqueNDArrayBuffer(array);
            assertNotNull(data, "the string constant has no storage");
            byte[] actual = new byte[expected.length];
            new BytePointer(data).get(actual);
            assertArrayEquals(expected, actual, "restored " + type + " storage, bigEndian=" + bigEndian);
        } finally {
            api.freeLoadedModel(model);
        }
    }

    @Test
    public void testOffsetsPastThePayloadFailTheLoad() throws Exception {
        assumeCpu();
        NativeOps api = Nd4j.getNativeOps();
        File file = writeModel(DType.UTF8, storage(DataType.UTF8, false, true), false);
        Pointer model = api.loadModelFromFile(file.getAbsolutePath());
        if (model != null) api.freeLoadedModel(model);
        assertNull(model, "a string constant whose last offset runs past its payload must fail the load");
    }

    @Test
    public void testInheritDataTypeFailsTheLoad() throws Exception {
        assumeCpu();
        NativeOps api = Nd4j.getNativeOps();
        // INHERIT names no storage type; it used to load as FLOAT32.
        File file = writeModel(DType.INHERIT, new byte[(int) (SHAPE[0] * SHAPE[1]) * 4], false);
        Pointer model = api.loadModelFromFile(file.getAbsolutePath());
        if (model != null) api.freeLoadedModel(model);
        assertNull(model, "a constant of data type INHERIT must fail the load");
    }

    private static void assumeCpu() {
        assumeTrue(Nd4j.getBackend().getClass().getName().toLowerCase(Locale.ROOT).contains("cpu"),
                "CPU-native regression; run with -Dbackend.artifactId=nd4j-native");
    }

    private static byte flatType(DataType type) {
        switch (type) {
            case UTF8: return DType.UTF8;
            case UTF16: return DType.UTF16;
            case UTF32: return DType.UTF32;
            default: throw new IllegalArgumentException("not a string type: " + type);
        }
    }

    /** A string NDArray's storage: (n + 1) byte offsets as longs, then the code units, all in the given order. */
    private static byte[] storage(DataType type, boolean bigEndian, boolean overrunLastOffset) {
        ByteArrayOutputStream payload = new ByteArrayOutputStream();
        long[] offsets = new long[STRINGS.length + 1];
        for (int e = 0; e < STRINGS.length; e++) {
            offsets[e] = payload.size();
            String value = STRINGS[e];
            if (type == DataType.UTF8) {
                byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
                payload.write(bytes, 0, bytes.length);
            } else if (type == DataType.UTF16) {
                for (int i = 0; i < value.length(); i++) writeUnit(payload, value.charAt(i), 2, bigEndian);
            } else {
                value.codePoints().forEach(codePoint -> writeUnit(payload, codePoint, 4, bigEndian));
            }
        }
        offsets[STRINGS.length] = payload.size() + (overrunLastOffset ? 1 : 0);
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (long offset : offsets) writeUnit(out, offset, 8, bigEndian);
        byte[] units = payload.toByteArray();
        out.write(units, 0, units.length);
        return out.toByteArray();
    }

    private static void writeUnit(ByteArrayOutputStream out, long value, int width, boolean bigEndian) {
        for (int i = 0; i < width; i++) {
            int shift = 8 * (bigEndian ? width - 1 - i : i);
            out.write((int) (value >>> shift) & 0xFF);
        }
    }

    /** A raw FlatGraph (no SDNB header) holding one CONSTANT named NAME with inline storage. */
    private File writeModel(byte flatDtype, byte[] buffer, boolean bigEndian) throws Exception {
        FlatBufferBuilder builder = new FlatBufferBuilder(1024);
        int arrayShape = FlatArray.createShapeVector(builder, SHAPE);
        int arrayBuffer = FlatArray.createBufferVector(builder, buffer);
        FlatArray.startFlatArray(builder);
        FlatArray.addShape(builder, arrayShape);
        FlatArray.addBuffer(builder, arrayBuffer);
        FlatArray.addDtype(builder, flatDtype);
        FlatArray.addByteOrder(builder, bigEndian ? ByteOrder.BE : ByteOrder.LE);
        int array = FlatArray.endFlatArray(builder);

        int name = builder.createString(NAME);
        int variableShape = FlatVariable.createShapeVector(builder, SHAPE);
        FlatVariable.startFlatVariable(builder);
        FlatVariable.addName(builder, name);
        FlatVariable.addDtype(builder, flatDtype);
        FlatVariable.addShape(builder, variableShape);
        FlatVariable.addNdarray(builder, array);
        FlatVariable.addVariabletype(builder, VarType.CONSTANT);
        int variable = FlatVariable.endFlatVariable(builder);

        int variables = FlatGraph.createVariablesVector(builder, new int[]{variable});
        int nodes = FlatGraph.createNodesVector(builder, new int[0]); // the loader requires a node vector
        FlatGraph.startFlatGraph(builder);
        FlatGraph.addVariables(builder, variables);
        FlatGraph.addNodes(builder, nodes);
        FlatGraph.finishFlatGraphBuffer(builder, FlatGraph.endFlatGraph(builder));

        File file = tempDir.resolve("string-constant.sdnb").toFile();
        Files.write(file.toPath(), builder.sizedByteArray());
        return file;
    }
}
