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

package org.eclipse.deeplearning4j.nd4j.linalg.serde;

import lombok.extern.slf4j.Slf4j;
import lombok.val;
import org.apache.commons.io.FileUtils;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Disabled;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.common.io.ClassPathResource;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.Buffer;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;
import java.util.UUID;
import java.util.zip.CRC32;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import static org.junit.jupiter.api.Assertions.*;

@Slf4j
@Tag(TagNames.FILE_IO)
@Tag(TagNames.NDARRAY_SERDE)
public class NumpyFormatTests extends BaseNd4jTestWithBackends {

    @TempDir Path testDir;

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testToNpyFormat(Nd4jBackend backend) throws Exception {
        val dir = testDir.resolve("new-dir-" + UUID.randomUUID()).toFile();
        assertTrue(dir.mkdirs());
        new ClassPathResource("numpy_arrays/").copyDirectory(dir);

        File[] files = dir.listFiles();
        int cnt = 0;

        for(File f : files) {
            if(!f.getPath().endsWith(".npy")) {
                log.warn("Skipping: {}", f);
                continue;
            }

            String path = f.getAbsolutePath();
            int lastDot = path.lastIndexOf('.');
            int lastUnderscore = path.lastIndexOf('_');
            String dtype = path.substring(lastUnderscore + 1, lastDot);

            DataType dt = DataType.fromNumpy(dtype);

            INDArray arr = Nd4j.arange(12).castTo(dt).reshape(3,4);
            arr.dataType();
            byte[] bytes = Nd4j.toNpyByteArray(arr);
            //strip out null terminated characters, most runtimes ignore this
            byte[] expected = FileUtils.readFileToByteArray(f);
            String bytesString = new String(bytes);
            String expectedString = new String(expected);
            String bytesReplaceNul = bytesString.replaceAll("\0","");
            String expectedReplaceNull = expectedString.replaceAll("\0","");
            INDArray resultArr = Nd4j.createNpyFromByteArray(bytes);
            INDArray expectedArr = Nd4j.createNpyFromByteArray(expected);
            assertEquals(expectedArr, resultArr,"Failed with file [" + f.getName() + "] on data type " + dt);
            cnt++;
        }

        assertTrue(cnt > 0);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testToNpyFormatScalars(Nd4jBackend backend) throws Exception {
        val dir = testDir.resolve("new-path0" + UUID.randomUUID()).toFile();
        dir.mkdirs();
        new ClassPathResource("numpy_arrays/scalar/").copyDirectory(dir);

        File[] files = dir.listFiles();
        int cnt = 0;

        for(File f : files) {
            if(!f.getPath().endsWith(".npy")) {
                log.warn("Skipping: {}", f);
                continue;
            }

            String path = f.getAbsolutePath();
            int lastDot = path.lastIndexOf('.');
            int lastUnderscore = path.lastIndexOf('_');
            String dtype = path.substring(lastUnderscore + 1, lastDot);

            DataType dt = DataType.fromNumpy(dtype);

            INDArray arr = Nd4j.scalar(dt, 1);
            byte[] bytes = Nd4j.toNpyByteArray(arr);
            byte[] expected = FileUtils.readFileToByteArray(f);
            assertEquals(Nd4j.createNpyFromByteArray(bytes),Nd4j.createNpyFromByteArray(expected));
            cnt++;

        }

        assertTrue(cnt > 0);
    }



    @Test
    public void testNumpyConversion() throws Exception {
        INDArray linspace = Nd4j.linspace(1,4,4, DataType.FLOAT);
        NativeOps ops = Nd4j.getNativeOps();
        Pointer convert = Nd4j.getNDArrayFactory().convertToNumpy(linspace);
        Pointer pointer = ops.loadNpyFromHeader(convert);
        try (DataBuffer convertBuffer = Nd4j.getNDArrayFactory().convertToNumpyBuffer(linspace)) {
            // Both hold exactly the npy file: the header and then the body
            byte[] expected = Nd4j.toNpyByteArray(linspace);
            assertEquals(expected.length, convert.limit());
            assertEquals(expected.length, convertBuffer.length());
            byte[] fromPointer = new byte[expected.length];
            new BytePointer(convert).get(fromPointer);
            assertArrayEquals(expected, fromPointer);
            byte[] fromBuffer = new byte[expected.length];
            new BytePointer(convertBuffer.pointer()).get(fromBuffer);
            assertArrayEquals(expected, fromBuffer);

            Pointer pointer1 = ops.dataPointForNumpyStruct(pointer);
            pointer1.capacity(linspace.data().getElementSize() * linspace.data().length());
            ByteBuffer byteBuffer = linspace.data().pointer().asByteBuffer();
            byte[] originalData = new byte[byteBuffer.capacity()];
            byteBuffer.get(originalData);

            ByteBuffer floatBuffer = pointer1.asByteBuffer();
            byte[] dataTwo = new byte[floatBuffer.capacity()];
            floatBuffer.get(dataTwo);
            assertArrayEquals(originalData,dataTwo);
            Buffer buffer = (Buffer) floatBuffer;
            buffer.position(0);
        } finally {
            // The struct points into the npy buffer, so it goes first; neither was freed before
            ops.deleteNPArrayStruct(pointer);
            ops.releaseNumpy(convert);
        }
    }

    @Test
    public void testNpyRoundTripEveryDataType() throws Exception {
        for (DataType dt : NPY_TYPES) {
            INDArray source = Nd4j.arange(12).castTo(dt).reshape(3, 4);
            byte[] bytes = Nd4j.toNpyByteArray(source);
            INDArray read = Nd4j.createNpyFromByteArray(bytes);
            assertEquals(dt, read.dataType(), "data type of " + dt);
            assertEquals(source, read, "values of " + dt);
            assertArrayEquals(bytes, Nd4j.toNpyByteArray(read), "bytes of " + dt);

            File file = testDir.resolve("round-trip-" + dt + ".npy").toFile();
            Nd4j.writeAsNumpy(source, file);
            assertArrayEquals(bytes, Files.readAllBytes(file.toPath()), "file bytes of " + dt);
            assertEquals(source, Nd4j.createFromNpyFile(file), "file values of " + dt);

            ByteArrayOutputStream stream = new ByteArrayOutputStream();
            assertEquals(bytes.length, Nd4j.writeAsNumpy(source, stream, false), "stream length of " + dt);
            assertArrayEquals(bytes, stream.toByteArray(), "stream bytes of " + dt);
        }
    }

    @Test
    public void testNpyUnsignedValuesAboveTheSignedRange() {
        // NumPy writes uint64 and uint32 values the signed types cannot hold: their bytes must survive unchanged
        byte[] body64 = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN)
                .putLong(-1L).putLong(Long.MIN_VALUE + 1).putLong(42L).array();
        INDArray read64 = Nd4j.createNpyFromByteArray(npyBytes("<u8", false, "(3,)", body64));
        assertEquals(DataType.UINT64, read64.dataType());
        assertArrayEquals(new long[]{3}, read64.shape());
        assertEquals(18446744073709551615.0, read64.getDouble(0), 0.0);
        assertEquals(9223372036854775809.0, read64.getDouble(1), 0.0);
        assertEquals(42.0, read64.getDouble(2), 0.0);
        assertArrayEquals(body64, npyBodyOf(Nd4j.toNpyByteArray(read64)));

        byte[] body32 = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
                .putInt(-1).putInt(Integer.MIN_VALUE).array();
        INDArray read32 = Nd4j.createNpyFromByteArray(npyBytes("<u4", false, "(2,)", body32));
        assertEquals(DataType.UINT32, read32.dataType());
        assertEquals(4294967295.0, read32.getDouble(0), 0.0);
        assertEquals(2147483648.0, read32.getDouble(1), 0.0);
        assertArrayEquals(body32, npyBodyOf(Nd4j.toNpyByteArray(read32)));
    }

    @Test
    public void testNpyFortranOrderIsRead() throws Exception {
        // NumPy writes an f-order array column by column and says so in the header. The flag was never matched,
        // so these arrays were read as c-order with their elements transposed.
        ByteBuffer body = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < 6; i++)
            body.putInt(i);
        byte[] npy = npyBytes("<i4", true, "(2, 3)", body.array());
        INDArray expected = Nd4j.createFromArray(new int[][]{{0, 2, 4}, {1, 3, 5}});

        INDArray fromBytes = Nd4j.createNpyFromByteArray(npy);
        assertEquals(expected, fromBytes);

        File file = testDir.resolve("fortran.npy").toFile();
        Files.write(file.toPath(), npy);
        assertEquals(expected, Nd4j.createFromNpyFile(file));

        // Written back in the c-order the header declares
        byte[] written = Nd4j.toNpyByteArray(fromBytes);
        assertTrue(npyHeaderOf(written).contains("'fortran_order': False"), npyHeaderOf(written));
        byte[] cOrder = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN)
                .putInt(0).putInt(2).putInt(4).putInt(1).putInt(3).putInt(5).array();
        assertArrayEquals(cOrder, npyBodyOf(written));
    }

    @Test
    public void testNpyDescriptors() {
        byte[] half = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN)
                .putShort((short) 0x3C00).putShort((short) 0xC000).array();
        INDArray read = Nd4j.createNpyFromByteArray(npyBytes("<f2", false, "(2,)", half));
        assertEquals(DataType.HALF, read.dataType());
        assertEquals(Nd4j.createFromArray(new float[]{1f, -2f}).castTo(DataType.HALF), read);

        // float128 has no data type: the fixed-offset parse read its size as 1 and took it for float8
        assertThrows(IllegalStateException.class,
                () -> Nd4j.createNpyFromByteArray(npyBytes("<f16", false, "(1,)", new byte[16])));
        // A big-endian body would be read with its bytes swapped
        assertThrows(IllegalStateException.class,
                () -> Nd4j.createNpyFromByteArray(npyBytes(">f4", false, "(1,)", new byte[4])));

        // The rejections leave no native error behind to fail the next call
        assertEquals(read, Nd4j.createNpyFromByteArray(npyBytes("<f2", false, "(2,)", half)));
    }

    @Test
    public void testNpyTruncatedInputIsRejected() throws Exception {
        INDArray source = Nd4j.arange(12).castTo(DataType.FLOAT).reshape(3, 4);
        byte[] bytes = Nd4j.toNpyByteArray(source);
        // The body is one element short
        assertThrows(IllegalArgumentException.class,
                () -> Nd4j.createNpyFromByteArray(Arrays.copyOf(bytes, bytes.length - 4)));
        // The header is cut off
        assertThrows(IllegalArgumentException.class, () -> Nd4j.createNpyFromByteArray(Arrays.copyOf(bytes, 20)));
        // The preamble is cut off
        assertThrows(IllegalArgumentException.class, () -> Nd4j.createNpyFromByteArray(Arrays.copyOf(bytes, 6)));

        File file = testDir.resolve("truncated.npy").toFile();
        Files.write(file.toPath(), Arrays.copyOf(bytes, bytes.length - 4));
        assertThrows(IllegalArgumentException.class, () -> Nd4j.createFromNpyFile(file));

        assertEquals(source, Nd4j.createNpyFromByteArray(bytes));
    }

    @Test
    public void testNpyRejectsDataTypesNumpyCannotDescribe() {
        for (DataType dt : new DataType[]{DataType.BFLOAT16, DataType.FLOAT8, DataType.FLOAT8_E5M2}) {
            INDArray array = Nd4j.create(dt, 2, 2);
            File file = testDir.resolve("rejected-" + dt + ".npy").toFile();
            assertThrows(IllegalArgumentException.class, () -> Nd4j.writeAsNumpy(array, file), dt.toString());
            assertFalse(file.exists(), "a rejected " + dt + " array left a file behind");
            assertThrows(IllegalArgumentException.class, () -> Nd4j.toNpyByteArray(array), dt.toString());
            assertThrows(IllegalArgumentException.class,
                    () -> Nd4j.writeAsNumpy(array, new ByteArrayOutputStream()), dt.toString());
            assertThrows(IllegalArgumentException.class,
                    () -> Nd4j.getNDArrayFactory().convertToNumpyBuffer(array), dt.toString());
            assertThrows(IllegalArgumentException.class,
                    () -> Nd4j.getNDArrayFactory().convertToNumpy(array), dt.toString());
        }
    }

    @Test
    public void testNpyWritesViewsAndOrdersAsDenseCOrder() throws Exception {
        INDArray base = Nd4j.arange(24).castTo(DataType.DOUBLE).reshape(4, 6);
        INDArray[] arrays = {
                base.get(NDArrayIndex.interval(1, 3), NDArrayIndex.all()),
                base.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 6)),
                base.transpose(),
                base.dup('f'),
                base.get(NDArrayIndex.point(2), NDArrayIndex.all())
        };
        String[] names = {"offset view", "strided view", "transposed view", "f-order array", "row view"};
        NativeOps ops = Nd4j.getNativeOps();
        for (int i = 0; i < arrays.length; i++) {
            INDArray array = arrays[i];
            // The writers declared c-order and copied the buffer from its start: views wrote the wrong elements
            byte[] expected = Nd4j.toNpyByteArray(array.dup('c'));
            byte[] bytes = Nd4j.toNpyByteArray(array);
            assertArrayEquals(expected, bytes, names[i]);
            INDArray read = Nd4j.createNpyFromByteArray(bytes);
            assertEquals(array, read, names[i]);
            assertEquals('c', read.ordering(), names[i]);

            File file = testDir.resolve("view-" + i + ".npy").toFile();
            Nd4j.writeAsNumpy(array, file);
            assertArrayEquals(expected, Files.readAllBytes(file.toPath()), "file of the " + names[i]);

            ByteArrayOutputStream stream = new ByteArrayOutputStream();
            assertEquals(expected.length, Nd4j.writeAsNumpy(array, stream));
            assertArrayEquals(expected, stream.toByteArray(), "stream of the " + names[i]);

            try (DataBuffer buffer = Nd4j.getNDArrayFactory().convertToNumpyBuffer(array)) {
                assertEquals(expected.length, buffer.length(), "buffer length of the " + names[i]);
                byte[] fromBuffer = new byte[expected.length];
                new BytePointer(buffer.pointer()).get(fromBuffer);
                assertArrayEquals(expected, fromBuffer, "buffer of the " + names[i]);
            }

            Pointer numpy = Nd4j.getNDArrayFactory().convertToNumpy(array);
            try {
                assertEquals(expected.length, numpy.limit(), "native buffer length of the " + names[i]);
                byte[] fromNative = new byte[expected.length];
                new BytePointer(numpy).get(fromNative);
                assertArrayEquals(expected, fromNative, "native buffer of the " + names[i]);
            } finally {
                ops.releaseNumpy(numpy);
            }
        }
    }

    @Test
    public void testNpyScalarAndEmptyShapes() throws Exception {
        INDArray scalar = Nd4j.scalar(DataType.FLOAT, 3.5f);
        byte[] scalarBytes = Nd4j.toNpyByteArray(scalar);
        assertTrue(npyHeaderOf(scalarBytes).contains("'shape': ()"), npyHeaderOf(scalarBytes));
        INDArray readScalar = Nd4j.createNpyFromByteArray(scalarBytes);
        assertEquals(0, readScalar.rank());
        assertEquals(3.5f, readScalar.getFloat(0), 0f);

        INDArray emptyVector = Nd4j.create(DataType.FLOAT, 0);
        byte[] vectorBytes = Nd4j.toNpyByteArray(emptyVector);
        assertTrue(npyHeaderOf(vectorBytes).contains("'shape': (0,)"), npyHeaderOf(vectorBytes));
        assertEquals(0, npyBodyOf(vectorBytes).length);
        INDArray readVector = Nd4j.createNpyFromByteArray(vectorBytes);
        assertTrue(readVector.isEmpty());
        assertArrayEquals(new long[]{0}, readVector.shape());

        INDArray emptyMatrix = Nd4j.create(DataType.INT, 0, 3);
        byte[] matrixBytes = Nd4j.toNpyByteArray(emptyMatrix);
        assertTrue(npyHeaderOf(matrixBytes).contains("'shape': (0, 3)"), npyHeaderOf(matrixBytes));
        INDArray readMatrix = Nd4j.createNpyFromByteArray(matrixBytes);
        assertTrue(readMatrix.isEmpty());
        assertEquals(DataType.INT, readMatrix.dataType());
        assertArrayEquals(new long[]{0, 3}, readMatrix.shape());

        File file = testDir.resolve("empty.npy").toFile();
        Nd4j.writeAsNumpy(emptyMatrix, file);
        assertArrayEquals(matrixBytes, Files.readAllBytes(file.toPath()));
        INDArray fromFile = Nd4j.createFromNpyFile(file);
        assertTrue(fromFile.isEmpty());
        assertArrayEquals(new long[]{0, 3}, fromFile.shape());
    }

    @Test
    public void testNpzStoredAndDeflatedEntries() throws Exception {
        String[] names = {"first", "second", "empty"};
        INDArray[] arrays = {
                Nd4j.arange(12).castTo(DataType.DOUBLE).reshape(3, 4),
                Nd4j.createFromArray(new int[]{7, -8, 9}),
                Nd4j.create(DataType.FLOAT, 0, 2)
        };
        // numpy.savez stores its entries and numpy.savez_compressed deflates them
        for (int method : new int[]{ZipEntry.STORED, ZipEntry.DEFLATED}) {
            File npz = writeNpz("arrays-" + method + ".npz", method, names, arrays);
            Map<String, INDArray> read = Nd4j.createFromNpzFile(npz);
            assertEquals(names.length, read.size());
            for (int i = 0; i < names.length; i++) {
                INDArray actual = read.get(names[i]);
                assertNotNull(actual, names[i]);
                assertEquals(arrays[i].dataType(), actual.dataType(), names[i]);
                assertArrayEquals(arrays[i].shape(), actual.shape(), names[i]);
                assertEquals(arrays[i], actual, names[i]);
            }
        }

        File notNpz = testDir.resolve("not-an-archive.npz").toFile();
        Files.write(notNpz.toPath(), Nd4j.toNpyByteArray(arrays[0]));
        assertThrows(IllegalStateException.class, () -> Nd4j.createFromNpzFile(notNpz));

        File withText = testDir.resolve("with-text.npz").toFile();
        try (ZipOutputStream zip = new ZipOutputStream(new FileOutputStream(withText))) {
            putNpzEntry(zip, "first.npy", Nd4j.toNpyByteArray(arrays[0]), ZipEntry.DEFLATED);
            putNpzEntry(zip, "notes.txt", "not an array".getBytes(StandardCharsets.US_ASCII), ZipEntry.DEFLATED);
        }
        assertThrows(IllegalStateException.class, () -> Nd4j.createFromNpzFile(withText));
    }

    @Test
    public void testNativeNpzReader() throws Exception {
        NativeOps ops = Nd4j.getNativeOps();
        String[] names = {"first", "second"};
        INDArray[] arrays = {
                Nd4j.arange(12).castTo(DataType.DOUBLE).reshape(3, 4),
                Nd4j.createFromArray(new int[]{7, -8, 9})
        };
        File stored = writeNpz("native-stored.npz", ZipEntry.STORED, names, arrays);
        Pointer map = ops.mapFromNpzFile(stored.getAbsolutePath());
        try (BytePointer nameBuffer = new BytePointer(64)) {
            assertEquals(names.length, ops.getNumNpyArraysInMap(map));
            // The map is sorted by name, as the names above are
            for (int i = 0; i < names.length; i++) {
                assertEquals(names[i], ops.getNpyArrayNameFromMap(map, i, nameBuffer));
                Pointer array = ops.getNpyArrayFromMap(map, i);
                try {
                    assertEquals(arrays[i].rank(), ops.getNpyArrayRank(array), names[i]);
                    assertEquals(arrays[i].dataType().width(), ops.getNpyArrayElemSize(array), names[i]);
                    assertEquals('c', ops.getNpyArrayOrder(array), names[i]);
                    byte[] expected = npyBodyOf(Nd4j.toNpyByteArray(arrays[i]));
                    byte[] data = new byte[expected.length];
                    new BytePointer(ops.getNpyArrayData(array)).get(data);
                    assertArrayEquals(expected, data, names[i]);
                } finally {
                    ops.deleteNPArrayStruct(array);
                }
            }
            assertNull(ops.getNpyArrayFromMap(map, names.length));
        } finally {
            ops.deleteNPArrayMap(map);
        }

        // The native reader has no inflater: it rejects a compressed entry rather than reading its deflate stream
        File deflated = writeNpz("native-deflated.npz", ZipEntry.DEFLATED, names, arrays);
        assertThrows(RuntimeException.class, () -> ops.mapFromNpzFile(deflated.getAbsolutePath()));
        ops.clearLastError();
    }

    private static final DataType[] NPY_TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.LONG,
            DataType.INT, DataType.SHORT, DataType.BYTE, DataType.UBYTE, DataType.BOOL, DataType.UINT16,
            DataType.UINT32, DataType.UINT64};

    /**
     * A version 1.0 npy buffer holding {@code body}, its header padded as NumPy pads it.
     */
    private static byte[] npyBytes(String descr, boolean fortranOrder, String shape, byte[] body) {
        StringBuilder header = new StringBuilder("{'descr': '").append(descr).append("', 'fortran_order': ")
                .append(fortranOrder ? "True" : "False").append(", 'shape': ").append(shape).append(", }");
        while ((10 + header.length() + 1) % 64 != 0)
            header.append(' ');
        header.append('\n');
        byte[] headerBytes = header.toString().getBytes(StandardCharsets.US_ASCII);
        return ByteBuffer.allocate(10 + headerBytes.length + body.length).order(ByteOrder.LITTLE_ENDIAN)
                .put((byte) 0x93).put("NUMPY".getBytes(StandardCharsets.US_ASCII)).put((byte) 1).put((byte) 0)
                .putShort((short) headerBytes.length).put(headerBytes).put(body).array();
    }

    private static int npyHeaderEnd(byte[] npy) {
        return 10 + ((npy[8] & 0xff) | ((npy[9] & 0xff) << 8));
    }

    private static String npyHeaderOf(byte[] npy) {
        return new String(npy, 10, npyHeaderEnd(npy) - 10, StandardCharsets.US_ASCII);
    }

    private static byte[] npyBodyOf(byte[] npy) {
        return Arrays.copyOfRange(npy, npyHeaderEnd(npy), npy.length);
    }

    private File writeNpz(String fileName, int method, String[] names, INDArray[] arrays) throws IOException {
        File npz = testDir.resolve(fileName).toFile();
        try (ZipOutputStream zip = new ZipOutputStream(new FileOutputStream(npz))) {
            for (int i = 0; i < names.length; i++)
                putNpzEntry(zip, names[i] + ".npy", Nd4j.toNpyByteArray(arrays[i]), method);
        }
        return npz;
    }

    private static void putNpzEntry(ZipOutputStream zip, String name, byte[] bytes, int method) throws IOException {
        ZipEntry entry = new ZipEntry(name);
        entry.setMethod(method);
        if (method == ZipEntry.STORED) {
            // A stored entry's sizes and checksum go in its local header
            CRC32 crc = new CRC32();
            crc.update(bytes);
            entry.setSize(bytes.length);
            entry.setCompressedSize(bytes.length);
            entry.setCrc(crc.getValue());
        }
        zip.putNextEntry(entry);
        zip.write(bytes);
        zip.closeEntry();
    }

    @Test
    @Disabled("Test is very large compared to most tests. It needs to be to test the limits of memcpy/heap space.")
    public void testLargeNumpyWrite() throws Exception {
        // Only the types the npy format can describe: the writers reject the others
        for (DataType dataType : NPY_TYPES) {
            log.info("Trying with data type {}", dataType);
            INDArray largeArr = Nd4j.create(dataType, 115240, 2400);

            File tempFile = testDir.resolve("large-npy-" + dataType.name() + ".npy").toFile();
            Nd4j.writeAsNumpy(largeArr, tempFile);
            assertTrue(tempFile.exists());
            INDArray read = Nd4j.createFromNpyFile(tempFile);
            assertEquals(largeArr, read);
        }
    }



    @Test
    public void testNumpyWrite() throws Exception {
        INDArray linspace = Nd4j.linspace(1,4,4, Nd4j.dataType());
        File tmpFile = new File(System.getProperty("java.io.tmpdir"),"nd4j-numpy-tmp-" + UUID.randomUUID().toString() + ".bin");
        tmpFile.deleteOnExit();
        Nd4j.writeAsNumpy(linspace,tmpFile);

        INDArray numpyFromFile = Nd4j.createFromNpyFile(tmpFile);
        assertEquals(linspace,numpyFromFile);
    }

    @Test
    public void testNpyByteArray() throws Exception {
        INDArray linspace = Nd4j.linspace(1,4,4, Nd4j.dataType());
        byte[] bytes = Nd4j.toNpyByteArray(linspace);
        INDArray fromNpy = Nd4j.createNpyFromByteArray(bytes);
        assertEquals(linspace,fromNpy);

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNpzReading(Nd4jBackend backend) throws Exception {

        val dir = testDir.resolve("new-folder-npz").toFile();
        dir.mkdirs();
        new ClassPathResource("numpy_arrays/npz/").copyDirectory(dir);

        File[] files = dir.listFiles();
        int cnt = 0;

        for(File f : files){
            if(!f.getPath().endsWith(".npz")){
                log.warn("Skipping: {}", f);
                continue;
            }

            String path = f.getAbsolutePath();
            int lastDot = path.lastIndexOf('.');
            int lastSlash = Math.max(path.lastIndexOf('/'), path.lastIndexOf('\\'));
            String dtype = path.substring(lastSlash + 1, lastDot);

            DataType dt = DataType.fromNumpy(dtype);

            INDArray arr = Nd4j.arange(12).castTo(dt).reshape(3,4);
            INDArray arr2 = Nd4j.createFromArray(new float[]{0.00f,10.0f,20.0f});

            Map<String,INDArray> m = Nd4j.createFromNpzFile(f);
            assertEquals(2, m.size());
            assertTrue(m.containsKey("firstArr"));
            assertTrue(m.containsKey("secondArr"));

            assertEquals(arr, m.get("firstArr"));
            assertEquals(arr2, m.get("secondArr"));
            cnt++;
        }

        assertTrue(cnt > 0);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTxtReading(Nd4jBackend backend) throws Exception {
        File f = new ClassPathResource("numpy_arrays/txt/arange_3,4_float32.txt").getFile();
        INDArray arr = Nd4j.readNumpy(DataType.FLOAT, f.getPath());

        INDArray exp = Nd4j.arange(12).castTo(DataType.FLOAT).reshape(3,4);
        assertEquals(exp, arr);

        arr = Nd4j.readNumpy(DataType.DOUBLE, f.getPath());

        assertEquals(exp.castTo(DataType.DOUBLE), arr);

        f = new ClassPathResource("numpy_arrays/txt_tab/arange_3,4_float32.txt").getFile();
        arr = Nd4j.readNumpy(DataType.FLOAT, f.getPath(), "\t");

        assertEquals(exp, arr);
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNpy(Nd4jBackend backend) throws Exception {
        for(boolean empty : new boolean[]{false, true}) {
            val dir = testDir.resolve("new-dir-1-" + UUID.randomUUID().toString()).toFile();
            assertTrue(dir.mkdirs());
            if(!empty) {
                new ClassPathResource("numpy_arrays/npy/3,4/").copyDirectory(dir);
            } else {
                new ClassPathResource("numpy_arrays/npy/0,3_empty/").copyDirectory(dir);
            }

            File[] files = dir.listFiles();
            int cnt = 0;

            for (File f : files) {
                if (!f.getPath().endsWith(".npy")) {
                    log.warn("Skipping: {}", f);
                    continue;
                }

                String path = f.getAbsolutePath();
                int lastDot = path.lastIndexOf('.');
                int lastUnderscore = path.lastIndexOf('_');
                String dtype = path.substring(lastUnderscore + 1, lastDot);
                DataType dt = DataType.fromNumpy(dtype);

                INDArray exp;
                if(empty){
                    exp = Nd4j.create(dt, 0, 3);
                } else {
                    exp = Nd4j.arange(12).castTo(dt).reshape(3, 4);
                }
                INDArray act = Nd4j.createFromNpyFile(f);

                assertEquals( exp, act,"Failed with file [" + f.getName() + "]");
                cnt++;
            }

            assertTrue(cnt > 0);
        }
    }



    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void readNumpyCorruptHeader1(Nd4jBackend backend) throws Exception {
        assertThrows(RuntimeException.class,() -> {
            File f = testDir.toFile();

            File fValid = new ClassPathResource("numpy_arrays/arange_3,4_float32.npy").getFile();
            byte[] numpyBytes = FileUtils.readFileToByteArray(fValid);
            for( int i = 0; i < 10; i++) {
                numpyBytes[i] = 0;
            }
            File fCorrupt = new File(f, "corrupt.npy");
            FileUtils.writeByteArrayToFile(fCorrupt, numpyBytes);

            INDArray exp = Nd4j.arange(12).castTo(DataType.FLOAT).reshape(3,4);

            INDArray act1 = Nd4j.createFromNpyFile(fValid);
            assertEquals(exp, act1);

            INDArray probablyShouldntLoad = Nd4j.createFromNpyFile(fCorrupt); //Loads fine
            boolean eq = exp.equals(probablyShouldntLoad); //And is actually equal content
        });

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void readNumpyCorruptHeader2(Nd4jBackend backend) throws Exception {
        assertThrows(RuntimeException.class,() -> {
            File f = testDir.toFile();

            File fValid = new ClassPathResource("numpy_arrays/arange_3,4_float32.npy").getFile();
            byte[] numpyBytes = FileUtils.readFileToByteArray(fValid);
            for( int i = 1; i < 10; i++) {
                numpyBytes[i] = 0;
            }
            File fCorrupt = new File(f, "corrupt.npy");
            FileUtils.writeByteArrayToFile(fCorrupt, numpyBytes);

            INDArray exp = Nd4j.arange(12).castTo(DataType.FLOAT).reshape(3,4);

            INDArray act1 = Nd4j.createFromNpyFile(fValid);
            assertEquals(exp, act1);

            INDArray probablyShouldntLoad = Nd4j.createFromNpyFile(fCorrupt); //Loads fine
            boolean eq = exp.equals(probablyShouldntLoad); //And is actually equal content
        });

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAbsentNumpyFile_1(Nd4jBackend backend) throws Exception {
        assertThrows(IllegalArgumentException.class,() -> {
            val f = new File("pew-pew-zomg.some_extension_that_wont_exist");
            INDArray act1 = Nd4j.createFromNpyFile(f);
        });

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Disabled
    public void testAbsentNumpyFile_2(Nd4jBackend backend) throws Exception {
        assertThrows(IllegalArgumentException.class,() -> {
            val f = new File("c:/develop/batch-x-1.npy");
            INDArray act1 = Nd4j.createFromNpyFile(f);
            log.info("Array shape: {}; sum: {};", act1.shape(), act1.sumNumber().doubleValue());
        });

    }

    @Override
    public char ordering() {
        return 'c';
    }
}
