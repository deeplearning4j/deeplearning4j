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

import org.bytedeco.onnxruntime.MemoryInfo;
import org.bytedeco.onnxruntime.OrtAllocator;
import org.bytedeco.onnxruntime.Value;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.onnxruntime.util.ONNXUtils;

import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.bytedeco.onnxruntime.global.onnxruntime.ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING;
import static org.bytedeco.onnxruntime.global.onnxruntime.OrtArenaAllocator;
import static org.bytedeco.onnxruntime.global.onnxruntime.OrtMemTypeDefault;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The INDArray to ONNX Runtime Value conversion (ONNXUtils.getTensor) and back (ONNXUtils.getArray), without a
 * session: every element type ORT and nd4j share keeps its type, its shape and its row-major values, empty or not,
 * whatever the source array's layout.
 * <ul>
 *   <li>STRING is UTF8 both ways, each element by index (ORT holds string objects, not bytes);</li>
 *   <li>an empty array is a zero-element tensor of its own type, never another;</li>
 *   <li>an 'f'-ordered array and a view reach ORT in row-major order (ORT reads dense row-major data);</li>
 *   <li>FLOAT8 is ORT's FLOAT8E4M3FN and FLOAT8_E5M2 its FLOAT8E5M2, bit for bit.</li>
 * </ul>
 */
@Tag(TagNames.ONNX)
public class OnnxRuntimeValueConversionTest {

    private static final MemoryInfo CPU = MemoryInfo.CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    /** Every element type both ORT and nd4j hold, besides UTF8 (its own cases below). */
    static Stream<DataType> sharedTypes() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
                DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16, DataType.INT32, DataType.UINT32,
                DataType.INT64, DataType.UINT64, DataType.BOOL, DataType.FLOAT8, DataType.FLOAT8_E5M2);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("sharedTypes")
    public void testEveryTypeRoundTripsWithItsOwnType(DataType type) {
        // 0..5 is exact in every type here (FP8 E4M3 and E5M2 included); BOOL keeps 0 false and the rest true.
        INDArray array = Nd4j.createFromArray(0.0, 1.0, 2.0, 3.0, 4.0, 5.0).reshape('c', 2, 3).castTo(type);
        Value value = ONNXUtils.getTensor(array, CPU);
        assertEquals(ONNXUtils.onnxTypeForDataType(type), value.GetTensorTypeAndShapeInfo().GetElementType(),
                type + ": ORT element type");
        INDArray back = ONNXUtils.getArray(value);
        assertEquals(type, back.dataType(), type + ": the array read back keeps its type");
        assertArrayEquals(new long[]{2, 3}, back.shape(), type + ": shape");
        assertEquals(array.castTo(DataType.DOUBLE), back.castTo(DataType.DOUBLE), type + ": values");
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("sharedTypes")
    public void testEmptyArrayIsAZeroElementTensorOfItsOwnType(DataType type) {
        INDArray empty = Nd4j.create(type, new long[]{2, 0}, 'c');
        assertTrue(empty.isEmpty(), type + ": a zero extent makes the array empty");
        Value value = ONNXUtils.getTensor(empty, CPU);
        assertEquals(ONNXUtils.onnxTypeForDataType(type), value.GetTensorTypeAndShapeInfo().GetElementType(),
                type + ": ORT element type of the empty tensor");
        assertEquals(0L, value.GetTensorTypeAndShapeInfo().GetElementCount(), type + ": element count");
        INDArray back = ONNXUtils.getArray(value);
        assertTrue(back.isEmpty(), type + ": read back empty");
        assertEquals(type, back.dataType(), type + ": the empty array read back keeps its type");
        assertArrayEquals(new long[]{2, 0}, back.shape(), type + ": shape");
    }

    /** An 'f'-ordered array stores column-major: ORT must still see its row-major values. */
    @Test
    public void testFortranOrderedArrayReachesOrtRowMajor() {
        INDArray fOrder = Nd4j.create(new float[]{1, 2, 3, 4, 5, 6}, new long[]{2, 3}, 'f');
        INDArray back = ONNXUtils.getArray(ONNXUtils.getTensor(fOrder, CPU));
        assertEquals(fOrder.dup('c'), back);
    }

    /** A view reads its parent's storage: ORT must see the view's own elements. */
    @Test
    public void testViewReachesOrtAsItsOwnElements() {
        INDArray parent = Nd4j.linspace(0, 15, 16, DataType.FLOAT).reshape('c', 4, 4);
        INDArray view = parent.get(NDArrayIndex.interval(1, 3), NDArrayIndex.interval(1, 4));
        assertTrue(view.isView());
        INDArray back = ONNXUtils.getArray(ONNXUtils.getTensor(view, CPU));
        assertEquals(view.dup('c'), back);
    }

    @Test
    public void testStringTensorRoundTripsUtf8Elements() {
        List<String> strings = Arrays.asList("", "a", "héllo", "日本語", "x\u0000y", "last one");
        INDArray array = Nd4j.create(strings, new long[]{2, 3}, 'c');
        Value value = ONNXUtils.getTensor(array, CPU);
        assertEquals(ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING, value.GetTensorTypeAndShapeInfo().GetElementType());
        assertEquals(6L, value.GetTensorTypeAndShapeInfo().GetElementCount());
        INDArray back = ONNXUtils.getArray(value);
        assertEquals(DataType.UTF8, back.dataType());
        assertArrayEquals(new long[]{2, 3}, back.shape());
        for (int i = 0; i < strings.size(); i++) {
            assertEquals(strings.get(i), back.getString(i), "element " + i);
        }
    }

    @Test
    public void testEmptyStringTensorStaysEmptyUtf8() {
        INDArray empty = Nd4j.emptyWithShape(new long[]{0, 2}, DataType.UTF8);
        Value value = ONNXUtils.getTensor(empty, CPU);
        assertEquals(ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING, value.GetTensorTypeAndShapeInfo().GetElementType());
        assertEquals(0L, value.GetTensorTypeAndShapeInfo().GetElementCount());
        INDArray back = ONNXUtils.getArray(value);
        assertTrue(back.isEmpty());
        assertEquals(DataType.UTF8, back.dataType());
        assertArrayEquals(new long[]{0, 2}, back.shape());
    }

    @Test
    public void testDefaultAllocatorIsOrtsOwn() {
        OrtAllocator allocator = ONNXUtils.defaultAllocator();
        assertFalse(allocator == null || allocator.isNull(), "ORT's default allocator");
        // A live allocator answers its own Info (a zero-initialised OrtAllocator struct has no Info function).
        assertFalse(allocator.Info() == null || allocator.Info().isNull(), "the allocator's Info function");
    }
}
