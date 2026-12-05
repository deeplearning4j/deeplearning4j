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
package org.nd4j.onnxruntime.util;

import onnx.Onnx;
import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.indexer.*;
import org.bytedeco.onnxruntime.*;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.onnxruntime.runner.enums.ONNXType;
import org.nd4j.shade.guava.primitives.Longs;
import org.slf4j.Logger;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;

import static org.bytedeco.onnxruntime.global.onnxruntime.*;
import static org.nd4j.linalg.api.buffer.DataType.*;

public class ONNXUtils {


    /**
     * Return the {@link INDArray} from a sequence
     * @param outValue the input sequence to get the ndarrays from
     * @param ortAllocator the allocator to use to retrieve relevant memory
     * @return the equivalent arrays
     */
    public static INDArray[] ndarraysFromSequence(Value outValue,OrtAllocator ortAllocator) {
        Preconditions.checkState(outValue.HasValue(),"No value found in specified value!");
        INDArray[] ret = new INDArray[(int) outValue.GetCount()];
        for(int i = 0; i < ret.length; i++) {
            INDArray retValue = getArray(outValue.GetValue(i,ortAllocator));
            ret[i] = retValue;
        }

        return ret;
    }


    /**
     * Create a sequence from a list of tensors
     * returning a {@link ValueVector} equivalent
     * using {@link #getTensor(INDArray, MemoryInfo)}
     *
     * @param sequence the sequence to get
     * @param memoryInfo the memory info to use for allocation
     * @return
     */
    public static ValueVector getSequence(List<INDArray> sequence,MemoryInfo memoryInfo) {
        ValueVector valueVector = new ValueVector(sequence.size());
        for(int i = 0; i < sequence.size(); i++) {
            valueVector.put(getTensor(sequence.get(i),memoryInfo));
        }

        return valueVector;
    }


    /**
     * Get the onnx type of the output
     * @param session the session to get the input for
     * @param i the index of the output
     * @return
     */
    public static ONNXType getTypeForOutput(Session session,int i) {
        TypeInfo typeInfo = session.GetOutputTypeInfo(i);
        return ONNXType.values()[typeInfo.GetONNXType()];
    }


    /**
     * Get the onnx type of the input
     * @param session the session to get the output type info from
     * @param i the index of the input
     * @return the relevant type information
     */
    public static ONNXType getTypeForInput(Session session,long i) {
        TypeInfo typeInfo = session.GetInputTypeInfo(i);
        return ONNXType.values()[typeInfo.GetONNXType()];
    }


    /**
     * Returns a zeroed array of the input data.
     * This array's shape and data type are determined
     * from {@link Onnx.ValueInfoProto#getType()}
     * tensor field.
     * given the value type. Mainly used for quick debugging/
     * testing.
     * @param valueInfoProto the value info proto
     *                       to get the shape information from
     * @return the sample tensor
     */
    public static INDArray getSampleForValueInfo(Onnx.ValueInfoProto valueInfoProto) {
        Preconditions.checkState(valueInfoProto.hasType(),"Value info must have a type!");
        Onnx.TypeProto.Tensor tensorType = valueInfoProto.getType().getTensorType();
        long[] shape = Longs.toArray(tensorType.getShape().getDimList().stream().map(input -> input.getDimValue()).collect(Collectors.toList()));
        DataType type = dataTypeForOnnxType(tensorType.getElemType());
        return Nd4j.create(type,shape);
    }

    /**
     *
     * @param expected
     * @param array
     */
    public static void validateType(DataType expected, INDArray array) {
        if (!array.dataType().equals(expected))
            throw new RuntimeException("INDArray data type (" + array.dataType() + ") does not match required ONNX data type (" + expected + ")");
    }

    /**
     * Return a {@link DataType}
     * for the onnx data type
     * @param dataType the equivalent nd4j data type
     * @return
     */
    public static DataType dataTypeForOnnxType(int dataType) {
        if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            return FLOAT;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) {
            return INT8;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) {
            return DOUBLE;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) {
            return BOOL;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
            return UINT8;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16) {
            return UINT16;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16) {
            return INT16;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
            return INT32;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            return INT64;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            return FLOAT16;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32) {
            return UINT32;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64) {
            return UINT64;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
            return BFLOAT16;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING) {
            return UTF8;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN) {
            // nd4j's FLOAT8 is E4M3FN (DataType.FLOAT8): the same encoding, bit for bit.
            return FLOAT8;
        } else if(dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2) {
            return FLOAT8_E5M2;
        }
        else
            throw new IllegalArgumentException("Illegal data type " + dataType);
    }

    /**
     * Convert the onnx type for the given data type
     * @param dataType
     * @return
     */
    public static int onnxTypeForDataType(DataType dataType) {
        if(dataType == FLOAT) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        } else if(dataType == INT8) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
        } else if(dataType == DOUBLE) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
        } else if(dataType == BOOL) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
        } else if(dataType == UINT8) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
        } else if(dataType == UINT16) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
        } else if(dataType == INT16) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16;
        } else if(dataType == INT32) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
        } else if(dataType == INT64) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        } else if(dataType == FLOAT16) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
        } else if(dataType == UINT32) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32;
        } else if(dataType == UINT64) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64;
        } else if(dataType == BFLOAT16) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
        } else if(dataType == UTF8) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING;
        } else if(dataType == FLOAT8) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN;
        } else if(dataType == FLOAT8_E5M2) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2;
        }
        else
            throw new IllegalArgumentException("Illegal data type " + dataType);
    }


    /**
     * Convert an onnx {@link Value}
     *  in to an {@link INDArray}
     * @param value the value to convert
     * @return
     */
    public static INDArray getArray(Value value) {
        // The tensor's ELEMENT type; GetTypeInfo().GetONNXType() is the value kind (tensor, sequence, map).
        int elementType = value.GetTensorTypeAndShapeInfo().GetElementType();
        DataType dataType = dataTypeForOnnxType(elementType);
        LongVector shape = value.GetTensorTypeAndShapeInfo().GetShape();
        long[] shapeConvert;
        if(shape != null) {
            shapeConvert = new long[(int) value.GetTensorTypeAndShapeInfo().GetDimensionsCount()];
            for(int  j = 0; j < shapeConvert.length; j++) {
                shapeConvert[j] = shape.get(j);
            }
        } else {
            shapeConvert = new long[]{1};
        }

        if (elementType == ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING) {
            return getStringArray(value, shapeConvert);
        }
        if (value.GetTensorTypeAndShapeInfo().GetElementCount() == 0) {
            // A zero-element tensor has no data (ORT returns no data pointer): it is its shape and type alone.
            return Nd4j.create(dataType, shapeConvert, 'c');
        }
        DataBuffer getBuffer = getDataBuffer(value);
        Preconditions.checkState(dataType.equals(getBuffer.dataType()),"Data type must be equivalent as specified by the onnx metadata.");
        return Nd4j.create(getBuffer,shapeConvert,Nd4j.getStrides(shapeConvert),0);
    }

    /**
     * A STRING tensor as a UTF8 {@link INDArray}. ORT holds each element as its own string object, not as dense
     * bytes, so every element is read by its index (row-major, as ORT stores the tensor) and decoded as UTF-8.
     */
    private static INDArray getStringArray(Value value, long[] shape) {
        long count = value.GetTensorTypeAndShapeInfo().GetElementCount();
        if (count == 0) {
            return Nd4j.emptyWithShape(shape, UTF8);
        }
        List<String> strings = new ArrayList<>(Math.toIntExact(count));
        try (PointerScope scope = new PointerScope()) {
            for (long i = 0; i < count; i++) {
                long length = value.GetStringTensorElementLength(i);
                BytePointer element = new BytePointer(Math.max(1L, length));
                value.GetStringTensorElement(length, i, element);
                byte[] bytes = new byte[Math.toIntExact(length)];
                element.get(bytes);
                strings.add(new String(bytes, StandardCharsets.UTF_8));
            }
        }
        return Nd4j.create(strings, shape, 'c');
    }

    /**
     * ORT's default CPU allocator (OrtApi::GetAllocatorWithDefaultOptions). ORT owns it for the life of the process;
     * it is never released. Every tensor ORT must allocate itself (a STRING tensor, a copy of a non-dense array, an
     * empty tensor) and every name or sequence element ORT returns allocates from it.
     *
     * @return the default allocator
     */
    public static OrtAllocator defaultAllocator() {
        return DefaultAllocatorHolder.ALLOCATOR;
    }

    private static final class DefaultAllocatorHolder {
        static final OrtAllocator ALLOCATOR = fetchDefaultAllocator();

        private static OrtAllocator fetchDefaultAllocator() {
            PointerPointer<OrtAllocator> out = new PointerPointer<>(1);
            OrtStatus status = GetApi().GetAllocatorWithDefaultOptions(out);
            if (status != null && !status.isNull()) {
                throw new IllegalStateException("ONNX Runtime returned no default allocator (GetAllocatorWithDefaultOptions failed)");
            }
            OrtAllocator allocator = out.get(OrtAllocator.class, 0);
            Preconditions.checkState(allocator != null && !allocator.isNull(), "ONNX Runtime returned a null default allocator");
            return allocator;
        }
    }


    /**
     * Get the onnx log level relative to the given slf4j logger.
     * Trace or debug will return ORT_LOGGING_LEVEL_VERBOSE
     * Info will return: ORT_LOGGING_LEVEL_INFO
     * Warn returns ORT_LOGGING_LEVEL_WARNING
     * Error returns error ORT_LOGGING_LEVEL_ERROR
     *
     * The default is info
     * @param logger the slf4j logger to get the onnx log level for
     * @return
     */
    public static int getOnnxLogLevelFromLogger(Logger logger) {
        if(logger.isTraceEnabled() || logger.isDebugEnabled()) {
            return ORT_LOGGING_LEVEL_VERBOSE;
        }
        else if(logger.isInfoEnabled()) {
            return ORT_LOGGING_LEVEL_INFO;
        }
        else if(logger.isWarnEnabled()) {
            return ORT_LOGGING_LEVEL_WARNING;
        }
        else if(logger.isErrorEnabled()) {
            return ORT_LOGGING_LEVEL_ERROR;
        }

        return ORT_LOGGING_LEVEL_INFO;

    }

    /**
     * Get an onnx tensor from an ndarray.
     * @param ndArray the ndarray to get the value from
     * @param memoryInfo the {@link MemoryInfo} to use.
     *                   Can be created with:
     *                   MemoryInfo memoryInfo = MemoryInfo.CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
     * @return
     */
    public static Value getTensor(INDArray ndArray, MemoryInfo memoryInfo) {
        if(ndArray == null) {
            throw new IllegalArgumentException("Cannot create tensor from null array");
        }

        long[] shape = ndArray.shape();
        int onnxType = onnxTypeForDataType(ndArray.dataType());

        if(ndArray.dataType() == UTF8) {
            return getStringTensor(ndArray, shape);
        }

        if(ndArray.isEmpty()) {
            // An empty array has no buffer: ORT allocates the zero-element tensor of the array's own type and shape.
            return Value.CreateTensor(defaultAllocator(), shape, shape.length, onnxType);
        }

        // ORT reads tensor data as dense row-major. data() is the storage buffer: an 'f'-ordered array stores
        // column-major and a view reads its parent's storage, so only a dense 'c' array that is not a view is its own
        // row-major data. Such an array is borrowed (the caller holds it for the run). Anything else is copied into
        // a tensor ORT owns, so the returned Value never borrows a local copy.
        boolean dense = ndArray.ordering() == 'c' && !ndArray.isView();
        INDArray source = dense ? ndArray : ndArray.dup('c');
        // Sync device->host so the host pointer has current data (required for CUDA backend)
        Nd4j.getExecutioner().commit();
        Nd4j.getAffinityManager().ensureLocation(source, AffinityManager.Location.HOST);
        long sizeInBytes = source.length() * source.data().getElementSize();

        if (dense) {
            LongPointer dims = new LongPointer(shape);
            return Value.CreateTensor(
                    memoryInfo.asOrtMemoryInfo(),
                    source.data().pointer(),
                    sizeInBytes,
                    dims,
                    ndArray.rank(),
                    onnxType);
        }

        Value ret = Value.CreateTensor(defaultAllocator(), shape, shape.length, onnxType);
        Pointer.memcpy(ret.GetTensorMutableRawData(), source.data().pointer(), sizeInBytes);
        return ret;
    }

    /**
     * A UTF8 {@link INDArray} as an ORT STRING tensor: ORT allocates the tensor and each element is written by its
     * row-major index with its UTF-8 bytes (GetResizedStringTensorElementBuffer, so an embedded NUL is kept).
     */
    private static Value getStringTensor(INDArray ndArray, long[] shape) {
        Value ret = Value.CreateTensor(defaultAllocator(), shape, shape.length, ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING);
        if (ndArray.isEmpty()) {
            return ret;
        }
        // getString reads the buffer by its own index: a 'c' copy makes buffer order equal to row-major order.
        INDArray strings = ndArray.ordering() == 'c' && !ndArray.isView() ? ndArray : ndArray.dup('c');
        for (long i = 0; i < strings.length(); i++) {
            byte[] bytes = strings.getString(i).getBytes(StandardCharsets.UTF_8);
            BytePointer element = ret.GetResizedStringTensorElementBuffer(i, bytes.length);
            element.put(bytes);
        }
        return ret;
    }

    /**
     * Get the data buffer from the given value
     * @param tens the values to get
     * @return the equivalent data buffer
     */
    public static DataBuffer getDataBuffer(Value tens) {
        if(tens.isNull())
            throw new IllegalArgumentException("Native underlying tensor value was null!");
        try (PointerScope scope = new PointerScope()) {
            DataBuffer buffer = null;
            int type = tens.GetTensorTypeAndShapeInfo().GetElementType();
            long size = tens.GetTensorTypeAndShapeInfo().GetElementCount();
            // ORT returns no data pointer for a zero-element tensor; its INDArray is empty (see getArray).
            Preconditions.checkArgument(size > 0, "A zero-element ORT tensor has no data buffer: build its empty INDArray from the shape and element type");
            switch (type) {
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
                    FloatPointer pFloat = tens.GetTensorMutableDataFloat().capacity(size);
                    FloatIndexer floatIndexer = FloatIndexer.create(pFloat);
                    buffer = Nd4j.createBuffer(pFloat, DataType.FLOAT, size, floatIndexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
                    BytePointer pUint8 = tens.GetTensorMutableDataUByte().capacity(size);
                    Indexer uint8Indexer = ByteIndexer.create(pUint8);
                    buffer = Nd4j.createBuffer(pUint8, DataType.UINT8, size, uint8Indexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
                    BytePointer pInt8 = tens.GetTensorMutableDataByte().capacity(size);
                    Indexer int8Indexer = ByteIndexer.create(pInt8);
                    buffer = Nd4j.createBuffer(pInt8, DataType.INT8, size, int8Indexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
                    ShortPointer pUint16 = tens.GetTensorMutableDataUShort().capacity(size);
                    Indexer uint16Indexer = ShortIndexer.create(pUint16);
                    buffer = Nd4j.createBuffer(pUint16, DataType.UINT16, size, uint16Indexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
                    ShortPointer pInt16 = tens.GetTensorMutableDataShort().capacity(size);
                    Indexer int16Indexer = ShortIndexer.create(pInt16);
                    buffer = Nd4j.createBuffer(pInt16, INT16, size, int16Indexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
                    IntPointer pInt32 = tens.GetTensorMutableDataInt().capacity(size);
                    Indexer int32Indexer = IntIndexer.create(pInt32);
                    buffer = Nd4j.createBuffer(pInt32, DataType.INT32, size, int32Indexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
                    LongPointer pInt64 = tens.GetTensorMutableDataLong().capacity(size);
                    Indexer int64Indexer = LongIndexer.create(pInt64);
                    buffer = Nd4j.createBuffer(pInt64, DataType.INT64, size, int64Indexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING:
                    // ORT holds each element as its own string object, not as dense bytes.
                    throw new IllegalArgumentException("A STRING tensor has no numeric data buffer: getArray reads its elements as a UTF8 array");
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
                    BoolPointer pBool = tens.GetTensorMutableDataBool().capacity(size);
                    Indexer boolIndexer = BooleanIndexer.create(new BooleanPointer(pBool)); //Converting from JavaCPP Bool to Boolean here - C++ bool type size is not defined, could cause problems on some platforms
                    buffer = Nd4j.createBuffer(pBool, DataType.BOOL, size, boolIndexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
                    ShortPointer pFloat16 = tens.GetTensorMutableDataShort().capacity(size);
                    Indexer float16Indexer = ShortIndexer.create(pFloat16);
                    buffer = Nd4j.createBuffer(pFloat16, DataType.FLOAT16, size, float16Indexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
                    DoublePointer pDouble = tens.GetTensorMutableDataDouble().capacity(size);
                    Indexer doubleIndexer = DoubleIndexer.create(pDouble);
                    buffer = Nd4j.createBuffer(pDouble, DataType.DOUBLE, size, doubleIndexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
                    IntPointer pUint32 = tens.GetTensorMutableDataUInt().capacity(size);
                    Indexer uint32Indexer = IntIndexer.create(pUint32);
                    buffer = Nd4j.createBuffer(pUint32, DataType.UINT32, size, uint32Indexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
                    LongPointer pUint64 = tens.GetTensorMutableDataULong().capacity(size);
                    Indexer uint64Indexer = LongIndexer.create(pUint64);
                    buffer = Nd4j.createBuffer(pUint64, DataType.UINT64, size, uint64Indexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
                    ShortPointer pBfloat16 = tens.GetTensorMutableDataShort().capacity(size);
                    Indexer bfloat16Indexer = ShortIndexer.create(pBfloat16);
                    buffer = Nd4j.createBuffer(pBfloat16, DataType.BFLOAT16, size, bfloat16Indexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN:
                    // One byte per element; ORT has no typed accessor for the FP8 types.
                    BytePointer pFloat8 = new BytePointer(tens.GetTensorMutableRawData()).capacity(size);
                    Indexer float8Indexer = ByteIndexer.create(pFloat8);
                    buffer = Nd4j.createBuffer(pFloat8, DataType.FLOAT8, size, float8Indexer);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2:
                    BytePointer pFloat8E5M2 = new BytePointer(tens.GetTensorMutableRawData()).capacity(size);
                    Indexer float8E5M2Indexer = ByteIndexer.create(pFloat8E5M2);
                    buffer = Nd4j.createBuffer(pFloat8E5M2, DataType.FLOAT8_E5M2, size, float8E5M2Indexer);
                    break;
                default:
                    throw new RuntimeException("Unsupported data type encountered: ONNX element type " + type);
            }
            // Copy data into ND4J-managed memory before PointerScope closes
            // and frees the ORT-owned native pointers
            return buffer.dup();
        }
    }

}
