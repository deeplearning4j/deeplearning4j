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
package org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx;

import onnx.Onnx;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.samediff.frameworkimport.onnx.OnnxIRKt;
import org.nd4j.samediff.frameworkimport.onnx.ir.OnnxIRTensor;

import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * convertToOnnxTensor (OnnxIR.kt) turns an INDArray into an ONNX TensorProto. Each expected proto field is
 * hand-computed from onnx.proto: data is dense row-major, raw_data is little-endian, an empty tensor is its dims
 * (holding the zero extent) with no data, and STRING data is string_data.
 */
@Tag(TagNames.ONNX)
public class OnnxTensorConversionTest {

    /** Every non-STRING data type convertToOnnxTensor maps. */
    enum Mapped {
        FLOAT(DataType.FLOAT), DOUBLE(DataType.DOUBLE), BOOL(DataType.BOOL), INT8(DataType.INT8),
        UINT8(DataType.UINT8), INT16(DataType.INT16), UINT16(DataType.UINT16), INT32(DataType.INT32),
        UINT32(DataType.UINT32), INT64(DataType.INT64), UINT64(DataType.UINT64), FLOAT16(DataType.FLOAT16),
        BFLOAT16(DataType.BFLOAT16);

        final DataType dataType;

        Mapped(DataType dataType) {
            this.dataType = dataType;
        }
    }

    private static Onnx.TensorProto convert(INDArray array, String name) {
        return OnnxIRKt.convertToOnnxTensor(array, name);
    }

    private static List<Long> dims(long... dims) {
        Long[] boxed = new Long[dims.length];
        for (int i = 0; i < dims.length; i++) {
            boxed[i] = dims[i];
        }
        return Arrays.asList(boxed);
    }

    private static byte[] bytes(int... values) {
        byte[] ret = new byte[values.length];
        for (int i = 0; i < values.length; i++) {
            ret[i] = (byte) values[i];
        }
        return ret;
    }

    // ------------------------------------------------------------ empty arrays

    /** An empty [2, 0] tensor is its dims with no data, for every mapped type (it used to NPE on data()). */
    @ParameterizedTest
    @EnumSource(Mapped.class)
    public void testEmptyArrayIsDimsWithoutData(Mapped mapped) {
        INDArray empty = Nd4j.create(mapped.dataType, 2, 0);
        assertTrue(empty.isEmpty());

        Onnx.TensorProto proto = convert(empty, "empty");

        assertEquals("empty", proto.getName());
        assertEquals(dims(2, 0), proto.getDimsList());
        assertEquals(OnnxIRKt.convertToOnnxDataType(mapped.dataType).getNumber(), proto.getDataType());
        assertEquals(0, proto.getFloatDataCount());
        assertEquals(0, proto.getDoubleDataCount());
        assertEquals(0, proto.getInt32DataCount());
        assertEquals(0, proto.getInt64DataCount());
        assertEquals(0, proto.getUint64DataCount());
        assertTrue(proto.getRawData().isEmpty());
    }

    /** The import reads an empty FLOAT tensor back as an empty array of the same shape. */
    @Test
    public void testEmptyFloatRoundTripsEmpty() {
        INDArray back = new OnnxIRTensor(convert(Nd4j.create(DataType.FLOAT, 2, 0), "empty")).toNd4jNDArray();

        assertTrue(back.isEmpty());
        assertArrayEquals(new long[]{2, 0}, back.shape());
        assertEquals(DataType.FLOAT, back.dataType());
    }

    // ------------------------------------------------------------ layout

    /** [[1, 2], [3, 4]] stored column-major is still written row-major: 1, 2, 3, 4. */
    @Test
    public void testFOrderArrayIsWrittenRowMajor() {
        INDArray fOrder = Nd4j.createFromArray(new float[][]{{1, 2}, {3, 4}}).dup('f');
        assertEquals('f', fOrder.ordering());

        Onnx.TensorProto proto = convert(fOrder, "f");

        assertEquals(dims(2, 2), proto.getDimsList());
        assertEquals(Arrays.asList(1f, 2f, 3f, 4f), proto.getFloatDataList());
    }

    /** Columns 1..2 of [[0..3], [4..7], [8..11]] are [[1, 2], [5, 6], [9, 10]], written as just those six values. */
    @Test
    public void testViewIsWrittenAsItsOwnElements() {
        INDArray base = Nd4j.createFromArray(new float[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}).reshape(3, 4);
        INDArray view = base.get(NDArrayIndex.all(), NDArrayIndex.interval(1, 3));
        assertTrue(view.isView());

        Onnx.TensorProto proto = convert(view, "view");

        assertEquals(dims(3, 2), proto.getDimsList());
        assertEquals(Arrays.asList(1f, 2f, 5f, 6f, 9f, 10f), proto.getFloatDataList());
    }

    // ------------------------------------------------------------ raw_data byte order

    /** raw_data is little-endian: the low byte of each element comes first. */
    @Test
    public void testRawDataIsLittleEndian() {
        assertArrayEquals(bytes(0xFF),
                convert(Nd4j.createFromArray(-1).castTo(DataType.INT8), "i8").getRawData().toByteArray());
        assertArrayEquals(bytes(0xC8),
                convert(Nd4j.createFromArray(200).castTo(DataType.UINT8), "u8").getRawData().toByteArray());
        // -2 = 0xFFFE
        assertArrayEquals(bytes(0xFE, 0xFF),
                convert(Nd4j.createFromArray(-2).castTo(DataType.INT16), "i16").getRawData().toByteArray());
        // 258 = 0x0102
        assertArrayEquals(bytes(0x02, 0x01),
                convert(Nd4j.createFromArray(258).castTo(DataType.UINT16), "u16").getRawData().toByteArray());
        // 16909060 = 0x01020304
        assertArrayEquals(bytes(0x04, 0x03, 0x02, 0x01),
                convert(Nd4j.createFromArray(16909060L).castTo(DataType.UINT32), "u32").getRawData().toByteArray());
        // 72623859790382856 = 0x0102030405060708
        assertArrayEquals(bytes(0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01),
                convert(Nd4j.createFromArray(72623859790382856L).castTo(DataType.UINT64), "u64").getRawData().toByteArray());
        // half 1.0 = 0x3C00
        assertArrayEquals(bytes(0x00, 0x3C),
                convert(Nd4j.createFromArray(1f).castTo(DataType.FLOAT16), "f16").getRawData().toByteArray());
        // bfloat16 1.0 = 0x3F80
        assertArrayEquals(bytes(0x80, 0x3F),
                convert(Nd4j.createFromArray(1f).castTo(DataType.BFLOAT16), "bf16").getRawData().toByteArray());
    }

    /** BFLOAT16 maps to TensorProto BFLOAT16 (16) instead of being refused. */
    @Test
    public void testBfloat16IsMapped() {
        Onnx.TensorProto proto = convert(Nd4j.createFromArray(1f, -2f).castTo(DataType.BFLOAT16), "bf16");

        assertEquals(Onnx.TensorProto.DataType.BFLOAT16.getNumber(), proto.getDataType());
        assertEquals(dims(2), proto.getDimsList());
        // 1.0 = 0x3F80, -2.0 = 0xC000
        assertArrayEquals(bytes(0x80, 0x3F, 0x00, 0xC0), proto.getRawData().toByteArray());
    }

    // ------------------------------------------------------------ STRING

    /** A string tensor keeps its name, dims, type and UTF-8 strings (it used to come back as a default proto). */
    @Test
    public void testStringTensorKeepsNameDimsAndData() {
        INDArray strings = Nd4j.create("a", "bc");

        Onnx.TensorProto proto = convert(strings, "s");

        assertEquals("s", proto.getName());
        assertEquals(dims(2), proto.getDimsList());
        assertEquals(Onnx.TensorProto.DataType.STRING.getNumber(), proto.getDataType());
        assertEquals(2, proto.getStringDataCount());
        assertEquals("a", proto.getStringData(0).toStringUtf8());
        assertEquals("bc", proto.getStringData(1).toStringUtf8());
    }
}
