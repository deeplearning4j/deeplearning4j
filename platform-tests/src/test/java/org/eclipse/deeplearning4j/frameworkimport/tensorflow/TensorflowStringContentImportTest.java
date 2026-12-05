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
package org.eclipse.deeplearning4j.frameworkimport.tensorflow;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.samediff.frameworkimport.tensorflow.ir.TensorflowIRTensor;
import org.nd4j.shade.protobuf.ByteString;
import org.tensorflow.framework.TensorProto;
import org.tensorflow.framework.TensorShapeProto;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;

import static org.junit.jupiter.api.Assertions.*;
import static org.tensorflow.framework.DataType.DT_STRING;

/**
 * A DT_STRING TensorFlow tensor stored in tensor_content (TensorFlow's string-list encoding: every element's byte
 * length as a varint, then every element's bytes) imports as a UTF8 array of the tensor's shape holding every string.
 *
 * <p>Expected before the fix: RED. TensorflowIRTensor typed DT_STRING tensor_content as FLOAT (convertTfDataType had
 * no string case) and read the encoded bytes as floats. With it: GREEN.
 */
@Tag(TagNames.TENSORFLOW)
public class TensorflowStringContentImportTest {

    @Test
    public void testStringTensorContentImportsEveryString() {
        StringBuilder longText = new StringBuilder();
        for (int i = 0; i < 200; i++) {
            longText.append((char) ('a' + i % 26));
        }
        // The last element is longer than 127 bytes, so its length takes a two-byte varint.
        String[] values = {"héllo", "", "𝄞", longText.toString()};
        INDArray matrix = new TensorflowIRTensor(stringContent(new long[]{2, 2}, values)).toNd4jNDArray();
        assertEquals(DataType.UTF8, matrix.dataType());
        assertArrayEquals(new long[]{2, 2}, matrix.shape());
        for (int i = 0; i < values.length; i++) {
            assertEquals(values[i], matrix.getString(i), "element " + i);
        }

        INDArray scalar = new TensorflowIRTensor(stringContent(new long[0], "only")).toNd4jNDArray();
        assertEquals(DataType.UTF8, scalar.dataType());
        assertEquals(0, scalar.rank());
        assertEquals("only", scalar.getString(0));
    }

    @Test
    public void testMalformedStringTensorContentIsRefused() {
        // Two elements whose lengths claim 5 + 9 bytes over a 6-byte payload.
        byte[] truncated = {5, 9, 'a', 'b', 'c', 'd', 'e', 'f'};
        TensorProto tensor = TensorProto.newBuilder()
                .setDtype(DT_STRING)
                .setTensorShape(shape(2))
                .setTensorContent(ByteString.copyFrom(truncated))
                .build();
        assertThrows(IllegalArgumentException.class, () -> new TensorflowIRTensor(tensor).toNd4jNDArray());
    }

    private static TensorShapeProto shape(long... dims) {
        TensorShapeProto.Builder shape = TensorShapeProto.newBuilder();
        for (long dim : dims) {
            shape.addDim(TensorShapeProto.Dim.newBuilder().setSize(dim));
        }
        return shape.build();
    }

    /** TensorFlow's string-list encoding (EncodeStringList): every length as a varint, then every element's bytes. */
    private static TensorProto stringContent(long[] dims, String... values) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[][] encoded = new byte[values.length][];
        for (int i = 0; i < values.length; i++) {
            encoded[i] = values[i].getBytes(StandardCharsets.UTF_8);
            long length = encoded[i].length;
            while (length >= 0x80) {
                out.write((int) ((length & 0x7F) | 0x80));
                length >>>= 7;
            }
            out.write((int) length);
        }
        for (byte[] bytes : encoded) {
            out.write(bytes, 0, bytes.length);
        }
        return TensorProto.newBuilder()
                .setDtype(DT_STRING)
                .setTensorShape(shape(dims))
                .setTensorContent(ByteString.copyFrom(out.toByteArray()))
                .build();
    }
}
