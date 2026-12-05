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
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.serde.FlatBuffersMapper;
import org.nd4j.autodiff.samediff.serde.SameDiffSerializer;
import org.nd4j.common.primitives.Pair;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.graph.FlatArray;
import org.nd4j.graph.FlatGraph;
import org.nd4j.graph.FlatVariable;
import org.nd4j.graph.VarType;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.nd4j.graph.ByteOrder.BE;
import static org.nd4j.graph.ByteOrder.LE;

/**
 * SameDiffSerializer files in either array layout must load their logical values on both loaders: the Java
 * SameDiffSerializer and the native SDNB loader (loadModelFromFile).
 *
 * <ul>
 *   <li>Legacy layout (nd4j.format.version 1, or none): a numeric payload is the raw storage span in the writer's
 *   native byte order, and FlatArray.byteOrder holds its ORDERING (0 = 'c', 1 = 'f').</li>
 *   <li>Version 2: the payload is the elements in dense 'c' order and byteOrder is the payload's byte order.</li>
 * </ul>
 *
 * <p>The files are written here byte for byte as SameDiffSerializer lays them out: a big-endian header (magic,
 * container version 1, manifest offset and length, metadata offset 32), the FlatGraph, the appended blob, and the
 * Java-serialized manifest of absolute blob ranges. The native check reads every element through the loaded array's
 * own shapeInfo strides. It runs on every backend: each native build loads models through the same SDNB loader,
 * and the read is of the host payload that loader fills (no device op has touched the loaded array).
 */
public class SameDiffLegacyLayoutLoadTest extends BaseND4JTest {

    private static final String NAME = "w";

    @TempDir
    Path tempDir;

    @Override
    public long getTimeoutMilliseconds() {
        return 120_000L;
    }

    private static ByteOrder foreignOrder() {
        return ByteOrder.nativeOrder().equals(ByteOrder.LITTLE_ENDIAN) ? ByteOrder.BIG_ENDIAN : ByteOrder.LITTLE_ENDIAN;
    }

    private static byte byteOrderMarker(ByteOrder order) {
        return order.equals(ByteOrder.BIG_ENDIAN) ? BE : LE;
    }

    /** version (null = none), byteOrder field, payload ordering, payload byte order, appended, dtype, rows, cols. */
    static Stream<Arguments> layouts() {
        ByteOrder host = ByteOrder.nativeOrder();
        ByteOrder foreign = foreignOrder();
        return Stream.of(
                // Legacy: byteOrder 1 is the 'f' ordering, the payload is in native byte order.
                Arguments.of("1", (byte) 1, 'f', host, false, DataType.FLOAT, 3L, 5L),
                Arguments.of("1", (byte) 1, 'f', host, false, DataType.DOUBLE, 3L, 5L),
                Arguments.of("1", (byte) 1, 'f', host, false, DataType.SHORT, 3L, 5L),
                Arguments.of("1", (byte) 1, 'f', host, true, DataType.FLOAT, 512L, 600L),
                Arguments.of("1", (byte) 0, 'c', host, false, DataType.FLOAT, 3L, 5L),
                Arguments.of(null, (byte) 1, 'f', host, false, DataType.FLOAT, 3L, 5L),
                // Version 2: dense 'c' payload, byteOrder is its byte order.
                Arguments.of("2", byteOrderMarker(foreign), 'c', foreign, false, DataType.FLOAT, 3L, 5L),
                Arguments.of("2", byteOrderMarker(foreign), 'c', foreign, false, DataType.DOUBLE, 3L, 5L),
                Arguments.of("2", byteOrderMarker(foreign), 'c', foreign, false, DataType.SHORT, 3L, 5L),
                Arguments.of("2", byteOrderMarker(foreign), 'c', foreign, true, DataType.FLOAT, 512L, 600L),
                Arguments.of("2", byteOrderMarker(host), 'c', host, false, DataType.FLOAT, 3L, 5L)
        );
    }

    @ParameterizedTest(name = "version={0}, byteOrder={1}, payload={2}/{3}, appended={4}, {5} [{6},{7}]")
    @MethodSource("layouts")
    public void testLayoutLoadsLogicalValuesOnJavaAndNative(String version, byte byteOrderField, char payloadOrder,
                                                           ByteOrder payloadByteOrder, boolean appended,
                                                           DataType dtype, long rows, long cols) throws Exception {
        int n = (int) (rows * cols);
        double[] logical = new double[n]; // row-major
        for (int i = 0; i < n; i++) {
            logical[i] = i % 4093 + 1; // distinct within a row and exact in every dtype used
        }
        byte[] payload = payload(logical, rows, cols, payloadOrder, payloadByteOrder, dtype);
        File file = tempDir.resolve("layout-" + version + "-" + byteOrderField + "-" + payloadOrder + "-"
                + dtype + "-" + appended + ".sdnb").toFile();
        writeSdnb(file, version, byteOrderField, dtype, rows, cols, payload, appended);
        String label = "version=" + version + ", byteOrder=" + byteOrderField + ", payload=" + payloadOrder
                + "/" + payloadByteOrder + ", appended=" + appended + ", " + dtype;

        // Java loader.
        SameDiff loaded = SameDiffSerializer.load(file, false);
        try {
            INDArray javaArray = loaded.getArrForVarName(NAME);
            assertNotNull(javaArray, "Java load lost the constant: " + label);
            assertEquals(dtype, javaArray.dataType(), "Java dtype: " + label);
            assertArrayEquals(new long[]{rows, cols}, javaArray.shape(), "Java shape: " + label);
            assertArrayEquals(logical, javaArray.castTo(DataType.DOUBLE).dup('c').data().asDouble(), 0.0,
                    "Java logical values: " + label);
        } finally {
            loaded.close();
        }

        // Native loader.
        NativeOps api = Nd4j.getNativeOps();
        Pointer model = api.loadModelFromFile(file.getAbsolutePath());
        assertNotNull(model, "native loadModelFromFile failed: " + label);
        try {
            OpaqueNDArray nativeArray = api.getLoadedModelVariable(model, NAME);
            assertNotNull(nativeArray, "native load lost the constant: " + label);
            LongPointer info = api.getOpaqueNDArrayShapeInfo(nativeArray);
            assertNotNull(info);
            assertEquals(2L, info.get(0), "native rank: " + label);
            long[] shapeInfo = new long[8]; // rank * 2 + 4
            info.get(shapeInfo);
            assertArrayEquals(new long[]{rows, cols}, Shape.shape(shapeInfo), "native shape: " + label);
            assertEquals(dtype, ArrayOptionsHelper.dataType(Shape.extras(shapeInfo)), "native dtype: " + label);
            long[] stride = Shape.stride(shapeInfo);
            long span = (rows - 1) * stride[0] + (cols - 1) * stride[1] + 1;
            assertTrue(span >= n, "native strides do not cover the shape: " + stride[0] + "," + stride[1]);
            Pointer data = api.getOpaqueNDArrayBuffer(nativeArray);
            assertNotNull(data, "native constant has no host storage: " + label);
            int width = dtype.width();
            ByteBuffer raw = new BytePointer(data).position(0).capacity(span * width).asByteBuffer()
                    .order(ByteOrder.nativeOrder());
            int mismatches = 0;
            String first = null;
            for (long r = 0; r < rows; r++) {
                for (long c = 0; c < cols; c++) {
                    double actual = element(raw, (int) ((r * stride[0] + c * stride[1]) * width), dtype);
                    double want = logical[(int) (r * cols + c)];
                    if (Double.compare(actual, want) != 0) {
                        if (first == null) {
                            first = "[" + r + "," + c + "] expected " + want + " actual " + actual;
                        }
                        mismatches++;
                    }
                }
            }
            assertEquals(0, mismatches, "native logical values: " + label + ", native strides=[" + stride[0]
                    + "," + stride[1] + "], first mismatch " + first);
        } finally {
            api.freeLoadedModel(model);
        }
    }

    @Test
    public void testUnreadableFormatVersionFailsBothLoaders() throws Exception {
        double[] logical = {1, 2, 3, 4, 5, 6};
        byte[] payload = payload(logical, 2, 3, 'c', ByteOrder.nativeOrder(), DataType.FLOAT);
        File file = tempDir.resolve("layout-unreadable.sdnb").toFile();
        writeSdnb(file, "two", (byte) 0, DataType.FLOAT, 2, 3, payload, false);

        assertThrows(Exception.class, () -> SameDiffSerializer.load(file, false),
                "An unreadable layout version must not be read as either layout (Java)");
        Pointer model = Nd4j.getNativeOps().loadModelFromFile(file.getAbsolutePath());
        try {
            assertNull(model, "An unreadable layout version must not be read as either layout (native)");
        } finally {
            if (model != null) Nd4j.getNativeOps().freeLoadedModel(model);
        }
    }

    /** The stored bytes of {@code logical} (row-major) laid out in {@code order} and {@code byteOrder}. */
    private static byte[] payload(double[] logical, long rows, long cols, char order, ByteOrder byteOrder,
                                  DataType dtype) {
        ByteBuffer out = ByteBuffer.allocate((int) (rows * cols) * dtype.width()).order(byteOrder);
        for (long s = 0; s < rows * cols; s++) {
            // Storage index s holds element (r, c) of the payload's ordering.
            long r = order == 'c' ? s / cols : s % rows;
            long c = order == 'c' ? s % cols : s / rows;
            double value = logical[(int) (r * cols + c)];
            switch (dtype) {
                case FLOAT:
                    out.putFloat((float) value);
                    break;
                case DOUBLE:
                    out.putDouble(value);
                    break;
                case SHORT:
                    out.putShort((short) value);
                    break;
                default:
                    throw new IllegalArgumentException("No fixture encoding for " + dtype);
            }
        }
        return out.array();
    }

    private static double element(ByteBuffer raw, int byteIndex, DataType dtype) {
        switch (dtype) {
            case FLOAT:
                return raw.getFloat(byteIndex);
            case DOUBLE:
                return raw.getDouble(byteIndex);
            case SHORT:
                return raw.getShort(byteIndex);
            default:
                throw new IllegalArgumentException("No fixture decoding for " + dtype);
        }
    }

    /** Writes one CONSTANT {@link #NAME} of shape [rows, cols] in the SameDiffSerializer SDNB container. */
    private static void writeSdnb(File file, String version, byte byteOrderField, DataType dtype, long rows,
                                  long cols, byte[] payload, boolean appended) throws IOException {
        FlatBufferBuilder fbb = new FlatBufferBuilder(1024);
        byte fbDtype = FlatBuffersMapper.getDataTypeAsByte(dtype);
        int nameOffset = fbb.createString(NAME);
        int arrayShape = FlatArray.createShapeVector(fbb, new long[]{rows, cols});
        int array;
        if (appended) {
            // Appended stub: relative offset 0 in the raw-data section, as the writer records the first blob.
            array = FlatArray.createFlatArray(fbb, arrayShape, 0, fbDtype, byteOrderField, 0, payload.length, 0,
                    false, 0L, payload.length);
        } else {
            int buffer = FlatArray.createBufferVector(fbb, payload);
            array = FlatArray.createFlatArray(fbb, arrayShape, buffer, fbDtype, byteOrderField, 0, 0, 0, false,
                    0L, 0L);
        }
        int variableShape = FlatVariable.createShapeVector(fbb, new long[]{rows, cols});
        FlatVariable.startFlatVariable(fbb);
        FlatVariable.addName(fbb, nameOffset);
        FlatVariable.addDtype(fbb, fbDtype);
        FlatVariable.addShape(fbb, variableShape);
        FlatVariable.addNdarray(fbb, array);
        FlatVariable.addVariabletype(fbb, VarType.CONSTANT);
        int variable = FlatVariable.endFlatVariable(fbb);
        int variables = FlatGraph.createVariablesVector(fbb, new int[]{variable});
        int nodes = FlatGraph.createNodesVector(fbb, new int[0]);
        int keys = 0;
        int values = 0;
        if (version != null) {
            keys = FlatGraph.createMetadataKeysVector(fbb,
                    new int[]{fbb.createString(SameDiffSerializer.META_ND4J_FORMAT_VERSION)});
            values = FlatGraph.createMetadataValuesVector(fbb, new int[]{fbb.createString(version)});
        }
        FlatGraph.startFlatGraph(fbb);
        FlatGraph.addVariables(fbb, variables);
        FlatGraph.addNodes(fbb, nodes);
        if (version != null) {
            FlatGraph.addMetadataKeys(fbb, keys);
            FlatGraph.addMetadataValues(fbb, values);
        }
        int graph = FlatGraph.endFlatGraph(fbb);
        FlatGraph.finishFlatGraphBuffer(fbb, graph);
        byte[] metadata = fbb.sizedByteArray();

        long metadataOffset = 32; // MAGIC(4) + VERSION(4) + ManifestOffset(8) + ManifestLength(8) + MetadataOffset(8)
        long blobOffset = metadataOffset + metadata.length;
        byte[] blob = appended ? payload : new byte[0];
        long manifestOffset = blobOffset + blob.length;
        byte[] manifest = new byte[0];
        if (appended) {
            Map<String, Pair<Long, Long>> entries = new HashMap<>();
            entries.put(NAME, Pair.of(blobOffset, (long) payload.length)); // absolute file range
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            try (ObjectOutputStream out = new ObjectOutputStream(bytes)) {
                out.writeObject(entries);
            }
            manifest = bytes.toByteArray();
        }
        try (DataOutputStream out = new DataOutputStream(new FileOutputStream(file))) {
            out.write("SDNB".getBytes(StandardCharsets.US_ASCII));
            out.writeInt(1); // SDNB container version: unchanged by the array layout version
            out.writeLong(manifestOffset);
            out.writeLong(manifest.length);
            out.writeLong(metadataOffset);
            out.write(metadata);
            out.write(blob);
            out.write(manifest);
        }
    }
}
