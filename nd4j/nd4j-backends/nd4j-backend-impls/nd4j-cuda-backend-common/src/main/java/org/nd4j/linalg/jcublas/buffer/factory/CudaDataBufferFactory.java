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

package org.nd4j.linalg.jcublas.buffer.factory;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.indexer.*;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.StringStorage;
import org.nd4j.linalg.api.buffer.factory.DataBufferFactory;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.jcublas.buffer.*;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.util.ArrayUtil;

import java.nio.ByteBuffer;
import java.util.Arrays;

/**
 * Creates cuda buffers
 *
 * @author Adam Gibson
 */
@Slf4j
public class CudaDataBufferFactory implements DataBufferFactory {
    protected DataBuffer.AllocationMode allocationMode;

    @Override
    public void setAllocationMode(DataBuffer.AllocationMode allocationMode) {
        this.allocationMode = allocationMode;
    }

    @Override
    public DataBuffer.AllocationMode allocationMode() {
        if (allocationMode == null) {
            String otherAlloc = System.getProperty(ND4JSystemProperties.ALLOC_POLICY);
            if (otherAlloc.equals("heap"))
                setAllocationMode(DataBuffer.AllocationMode.HEAP);
            else if (otherAlloc.equals("direct"))
                setAllocationMode(DataBuffer.AllocationMode.DIRECT);
            else if (otherAlloc.equals("javacpp"))
                setAllocationMode(DataBuffer.AllocationMode.JAVACPP);
        }
        return allocationMode;
    }




    /**
     * This method will create new DataBuffer of the same dataType and same length
     *
     * @param buffer
     * @return
     */
    @Override
    public DataBuffer createSame(DataBuffer buffer, boolean init) {
        switch (buffer.dataType()) {
            case INT:
                return createInt(buffer.length(), init);
            case FLOAT:
                return createFloat(buffer.length(), init);
            case DOUBLE:
                return createDouble(buffer.length(), init);
            case BFLOAT16:
                return createBfloat16(buffer.length(), init);
            case FLOAT8:
                return new CudaFloat8DataBuffer(buffer.length(), init);
            case FLOAT8_E5M2:
                return new CudaFloat8E5M2DataBuffer(buffer.length(), init);
            case HALF:
                return createHalf(buffer.length(), init);
            default:
                throw new UnsupportedOperationException("Unknown dataType: " + buffer.dataType());
        }
    }

    /**
     * This method will create new DataBuffer of the same dataType and same length
     *
     * @param buffer
     * @param workspace
     * @return
     */
    @Override
    public DataBuffer createSame(DataBuffer buffer, boolean init, MemoryWorkspace workspace) {
        switch (buffer.dataType()) {
            case INT:
                return createInt(buffer.length(), init, workspace);
            case FLOAT:
                return createFloat(buffer.length(), init, workspace);
            case DOUBLE:
                return createDouble(buffer.length(), init, workspace);
            case BFLOAT16:
                return createBfloat16(buffer.length(), init, workspace);
            case FLOAT8:
                return new CudaFloat8DataBuffer(buffer.length(), init, workspace);
            case FLOAT8_E5M2:
                return new CudaFloat8E5M2DataBuffer(buffer.length(), init, workspace);
            case HALF:
                return createHalf(buffer.length(), init, workspace);
            default:
                throw new UnsupportedOperationException("Unknown dataType: " + buffer.dataType());
        }
    }

    @Override
    public DataBuffer createBuffer(String[] data) {
        return new CudaUtf8Buffer(Arrays.asList(data));
    }

    @Override
    public DataBuffer createTypedBuffer(String[] data, DataType dataType) {
        switch(dataType) {
            case UTF8:
                return new CudaUtf8Buffer(Arrays.asList(data));
            case UTF16:
                return new CudaUtf16Buffer(Arrays.asList(data));
            case UTF32:
                return new CudaUtf32Buffer(Arrays.asList(data));
            default:
                throw new UnsupportedOperationException("Cannot create buffer of type " + dataType);
        }
    }

    @Override
    public DataBuffer createFloat(float[] data, MemoryWorkspace workspace) {
        return createFloat(data, true, workspace);
    }

    @Override
    public DataBuffer createFloat(float[] data, boolean copy, MemoryWorkspace workspace) {
        return new CudaFloatDataBuffer(data, copy, workspace);
    }

    @Override
    public DataBuffer createInt(int[] data, MemoryWorkspace workspace) {
        return new CudaIntDataBuffer(data, workspace);
    }

    @Override
    public DataBuffer createInt(int[] data, boolean copy, MemoryWorkspace workspace) {
        return new CudaIntDataBuffer(data, copy, workspace);
    }


    @Override
    public DataBuffer createDouble(long length) {
        return new CudaDoubleDataBuffer(length);
    }

    @Override
    public DataBuffer createDouble(long length, boolean initialize) {
        return new CudaDoubleDataBuffer(length, initialize);
    }

    @Override
    public DataBuffer createFloat(long length) {
        return new CudaFloatDataBuffer(length);
    }

    @Override
    public DataBuffer createFloat(long length, boolean initialize) {
        return new CudaFloatDataBuffer(length, initialize);
    }

    @Override
    public DataBuffer createFloat(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaFloatDataBuffer(length, initialize, workspace);
    }

    @Override
    public DataBuffer create(DataType dataType, long length, boolean initialize) {
        switch (dataType) {
            case UINT16:
                return new CudaUInt16DataBuffer(length, initialize);
            case UINT32:
                return new CudaUInt32DataBuffer(length, initialize);
            case UINT64:
                return new CudaUInt64DataBuffer(length, initialize);
            case LONG:
                return new CudaLongDataBuffer(length, initialize);
            case INT:
                return new CudaIntDataBuffer(length, initialize);
            case SHORT:
                return new CudaShortDataBuffer(length, initialize);
            case UBYTE:
                return new CudaUByteDataBuffer(length, initialize);
            case BYTE:
                return new CudaByteDataBuffer(length, initialize);
            case DOUBLE:
                return new CudaDoubleDataBuffer(length, initialize);
            case FLOAT:
                return new CudaFloatDataBuffer(length, initialize);
            case BFLOAT16:
                return new CudaBfloat16DataBuffer(length, initialize);
            case HALF:
                return new CudaHalfDataBuffer(length, initialize);
            case FLOAT8:
                return new CudaFloat8DataBuffer(length, initialize);
            case FLOAT8_E5M2:
                return new CudaFloat8E5M2DataBuffer(length, initialize);
            case BOOL:
                return new CudaBoolDataBuffer(length, initialize);
            case UTF8:
                return new CudaUtf8Buffer(length, true);
            case UTF16:
                return new CudaUtf16Buffer(length, true);
            case UTF32:
                return new CudaUtf32Buffer(length, true);
            default:
                throw new UnsupportedOperationException("Unknown data type: [" + dataType + "]");
        }
    }

    @Override
    public DataBuffer create(DataType dataType, long length, boolean initialize, MemoryWorkspace workspace) {
        if (workspace == null)
            return create(dataType, length, initialize);

        switch (dataType) {
            case UINT16:
                return new CudaUInt16DataBuffer(length, initialize, workspace);
            case UINT32:
                return new CudaUInt32DataBuffer(length, initialize, workspace);
            case UINT64:
                return new CudaUInt64DataBuffer(length, initialize, workspace);
            case LONG:
                return new CudaLongDataBuffer(length, initialize, workspace);
            case INT:
                return new CudaIntDataBuffer(length, initialize, workspace);
            case SHORT:
                return new CudaShortDataBuffer(length, initialize, workspace);
            case UBYTE:
                return new CudaUByteDataBuffer(length, initialize, workspace);
            case BYTE:
                return new CudaByteDataBuffer(length, initialize, workspace);
            case DOUBLE:
                return new CudaDoubleDataBuffer(length, initialize, workspace);
            case FLOAT:
                return new CudaFloatDataBuffer(length, initialize, workspace);
            case HALF:
                return new CudaHalfDataBuffer(length, initialize, workspace);
            case BFLOAT16:
                return new CudaBfloat16DataBuffer(length, initialize, workspace);
            case FLOAT8:
                return new CudaFloat8DataBuffer(length, initialize, workspace);
            case FLOAT8_E5M2:
                return new CudaFloat8E5M2DataBuffer(length, initialize, workspace);
            case BOOL:
                return new CudaBoolDataBuffer(length, initialize, workspace);
            // String storage is host-resident and variable-length: it is never carved from a workspace, as on CPU
            // (DefaultDataBufferFactory), and always starts as empty strings.
            case UTF8:
                return new CudaUtf8Buffer(length, true);
            case UTF16:
                return new CudaUtf16Buffer(length, true);
            case UTF32:
                return new CudaUtf32Buffer(length, true);
            default:
                throw new UnsupportedOperationException("Unknown data type: [" + dataType + "]");
        }
    }

    @Override
    public DataBuffer createInt(long length) {
        return new CudaIntDataBuffer(length);
    }

    @Override
    public DataBuffer createBFloat16(long length) {
        return new CudaBfloat16DataBuffer(length);
    }

    @Override
    public DataBuffer createUInt(long length) {
        return new CudaUInt32DataBuffer(length);
    }

    @Override
    public DataBuffer createUShort(long length) {
        return new CudaUInt16DataBuffer(length);
    }

    @Override
    public DataBuffer createUByte(long length) {
        return new CudaUByteDataBuffer(length);
    }

    @Override
    public DataBuffer createULong(long length) {
        return new CudaUInt64DataBuffer(length);
    }

    @Override
    public DataBuffer createBool(long length) {
        return new CudaBoolDataBuffer(length);
    }

    @Override
    public DataBuffer createShort(long length) {
        return new CudaShortDataBuffer(length);
    }

    @Override
    public DataBuffer createByte(long length) {
        return new CudaByteDataBuffer(length);
    }

    @Override
    public DataBuffer createBFloat16(long length, boolean initialize) {
        return new CudaBfloat16DataBuffer(length, initialize);
    }

    @Override
    public DataBuffer createUInt(long length, boolean initialize) {
        return new CudaUInt32DataBuffer(length, initialize);
    }

    @Override
    public DataBuffer createUShort(long length, boolean initialize) {
        return new CudaUInt16DataBuffer(length, initialize);
    }

    @Override
    public DataBuffer createUByte(long length, boolean initialize) {
        return new CudaUByteDataBuffer(length, initialize);
    }

    @Override
    public DataBuffer createULong(long length, boolean initialize) {
        return new CudaUInt64DataBuffer(length, initialize);
    }

    @Override
    public DataBuffer createBool(long length, boolean initialize) {
        return new CudaBoolDataBuffer(length, initialize);
    }

    @Override
    public DataBuffer createShort(long length, boolean initialize) {
        return new CudaShortDataBuffer(length, initialize);
    }

    @Override
    public DataBuffer createByte(long length, boolean initialize) {
        return new CudaByteDataBuffer(length, initialize);
    }

    @Override
    public DataBuffer createBFloat16(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaBfloat16DataBuffer(length, initialize, workspace);
    }

    @Override
    public DataBuffer createUInt(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaUInt32DataBuffer(length, initialize, workspace);
    }

    @Override
    public DataBuffer createUShort(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaUInt16DataBuffer(length, initialize, workspace);
    }

    @Override
    public DataBuffer createUByte(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaUByteDataBuffer(length, initialize, workspace);
    }

    @Override
    public DataBuffer createULong(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaUInt64DataBuffer(length, initialize, workspace);
    }

    @Override
    public DataBuffer createBool(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaBoolDataBuffer(length, initialize, workspace);
    }

    @Override
    public DataBuffer createShort(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaShortDataBuffer(length, initialize, workspace);
    }

    @Override
    public DataBuffer createByte(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaByteDataBuffer(length, initialize, workspace);
    }

    @Override
    public DataBuffer createInt(long length, boolean initialize) {
        return new CudaIntDataBuffer(length, initialize);
    }

    @Override
    public DataBuffer createInt(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaIntDataBuffer(length, initialize, workspace);
    }

    @Override
    public DataBuffer createDouble(int[] data) {
        return new CudaDoubleDataBuffer(ArrayUtil.toDoubles(data));
    }

    @Override
    public DataBuffer createFloat(int[] data) {
        return new CudaFloatDataBuffer(ArrayUtil.toFloats(data));
    }

    @Override
    public DataBuffer createInt(int[] data) {
        return new CudaIntDataBuffer(data);
    }

    @Override
    public DataBuffer createDouble(double[] data) {
        return new CudaDoubleDataBuffer(data);
    }

    @Override
    public DataBuffer createFloat(double[] data) {
        return new CudaFloatDataBuffer(ArrayUtil.toFloats(data));
    }

    @Override
    public DataBuffer createInt(double[] data) {
        return new CudaIntDataBuffer(ArrayUtil.toInts(data));
    }

    @Override
    public DataBuffer createDouble(float[] data) {
        return new CudaDoubleDataBuffer(ArrayUtil.toDoubles(data));
    }

    @Override
    public DataBuffer createFloat(float[] data) {
        return new CudaFloatDataBuffer(data);
    }

    @Override
    public DataBuffer createInt(float[] data) {
        return new CudaIntDataBuffer(ArrayUtil.toInts(data));
    }

    @Override
    public DataBuffer createDouble(int[] data, boolean copy) {
        return new CudaDoubleDataBuffer(ArrayUtil.toDouble(data));
    }

    @Override
    public DataBuffer createFloat(int[] data, boolean copy) {
        return new CudaFloatDataBuffer(ArrayUtil.toFloats(data));
    }

    @Override
    public DataBuffer createInt(int[] data, boolean copy) {
        return new CudaIntDataBuffer(data);
    }

    @Override
    public DataBuffer createLong(int[] data, boolean copy) {
        return new CudaLongDataBuffer(data);
    }

    @Override
    public DataBuffer createDouble(double[] data, boolean copy) {
        return new CudaDoubleDataBuffer(data);
    }

    @Override
    public DataBuffer createFloat(double[] data, boolean copy) {
        return new CudaFloatDataBuffer(ArrayUtil.toFloats(data));
    }

    @Override
    public DataBuffer createInt(double[] data, boolean copy) {
        return new CudaIntDataBuffer(ArrayUtil.toInts(data));
    }

    @Override
    public DataBuffer createDouble(float[] data, boolean copy) {
        return new CudaDoubleDataBuffer(ArrayUtil.toDoubles(data));
    }

    @Override
    public DataBuffer createFloat(float[] data, boolean copy) {
        return new CudaFloatDataBuffer(data);
    }

    @Override
    public DataBuffer createInt(float[] data, boolean copy) {
        return new CudaIntDataBuffer(ArrayUtil.toInts(data));
    }

    @Override
    public DataBuffer createDouble(long[] data, boolean copy) {
        return new CudaDoubleDataBuffer(ArrayUtil.toDoubles(data));
    }

    @Override
    public DataBuffer createFloat(long[] data, boolean copy) {
        return new CudaFloatDataBuffer(ArrayUtil.toFloats(data));
    }

    @Override
    public DataBuffer createInt(long[] data, boolean copy) {
        return new CudaIntDataBuffer(data);
    }

    /**
     * Create a data buffer based on the
     * given pointer, data buffer opType,
     * and length of the buffer
     *
     * @param pointer the pointer to use
     * @param type    the opType of buffer
     * @param length  the length of the buffer
     * @param indexer
     * @return the data buffer
     * backed by this pointer with the given
     * opType and length.
     */
    @Override
    public DataBuffer create(Pointer pointer, DataType type, long length, Indexer indexer) {
        switch (type) {
            case UINT64:
                return new CudaUInt64DataBuffer(pointer, indexer, length);
            case LONG:
                return new CudaLongDataBuffer(pointer, indexer, length);
            case UINT32:
                return new CudaUInt32DataBuffer(pointer, indexer, length);
            case INT:
                return new CudaIntDataBuffer(pointer, indexer, length);
            case UINT16:
                return new CudaUInt16DataBuffer(pointer, indexer, length);
            case SHORT:
                return new CudaShortDataBuffer(pointer, indexer, length);
            case UBYTE:
                return new CudaUByteDataBuffer(pointer, indexer, length);
            case BYTE:
                return new CudaByteDataBuffer(pointer, indexer, length);
            case DOUBLE:
                return new CudaDoubleDataBuffer(pointer, indexer, length);
            case FLOAT:
                return new CudaFloatDataBuffer(pointer, indexer, length);
            case HALF:
                return new CudaHalfDataBuffer(pointer, indexer, length);
            case BFLOAT16:
                return new CudaBfloat16DataBuffer(pointer, indexer, length);
            case FLOAT8:
                return new CudaFloat8DataBuffer(pointer, indexer, length);
            case FLOAT8_E5M2:
                return new CudaFloat8E5M2DataBuffer(pointer, indexer, length);
            case BOOL:
                return new CudaBoolDataBuffer(pointer, indexer, length);
        }

        throw new IllegalArgumentException("Illegal dtype " + type);
    }

    @Override
    public DataBuffer create(Pointer pointer, Pointer specialPointer, DataType type, long length, Indexer indexer) {
        switch (type) {
            case UINT64:
                return new CudaUInt64DataBuffer(pointer, specialPointer, indexer, length);
            case LONG:
                return new CudaLongDataBuffer(pointer, specialPointer, indexer, length);
            case UINT32:
                return new CudaUInt32DataBuffer(pointer, specialPointer, indexer, length);
            case INT:
                return new CudaIntDataBuffer(pointer, specialPointer, indexer, length);
            case UINT16:
                return new CudaUInt16DataBuffer(pointer, specialPointer, indexer, length);
            case SHORT:
                return new CudaShortDataBuffer(pointer, specialPointer, indexer, length);
            case UBYTE:
                return new CudaUByteDataBuffer(pointer, specialPointer, indexer, length);
            case BYTE:
                return new CudaByteDataBuffer(pointer, specialPointer, indexer, length);
            case DOUBLE:
                return new CudaDoubleDataBuffer(pointer, specialPointer, indexer, length);
            case FLOAT:
                return new CudaFloatDataBuffer(pointer, specialPointer, indexer, length);
            case HALF:
                return new CudaHalfDataBuffer(pointer, specialPointer, indexer, length);
            case BFLOAT16:
                return new CudaBfloat16DataBuffer(pointer, specialPointer, indexer, length);
            case FLOAT8:
                return new CudaFloat8DataBuffer(pointer, specialPointer, indexer, length);
            case FLOAT8_E5M2:
                return new CudaFloat8E5M2DataBuffer(pointer, specialPointer, indexer, length);
            case BOOL:
                return new CudaBoolDataBuffer(pointer, specialPointer, indexer, length);
        }

        throw new IllegalArgumentException("Illegal dtype " + type);
    }

    /**
     * @param doublePointer
     * @param length
     * @return
     */
    @Override
    public DataBuffer create(DoublePointer doublePointer, long length) {
        return new CudaDoubleDataBuffer(doublePointer,DoubleIndexer.create(doublePointer),length);
    }

    /**
     * @param intPointer
     * @param length
     * @return
     */
    @Override
    public DataBuffer create(IntPointer intPointer, long length) {
        return new CudaIntDataBuffer(intPointer, IntIndexer.create(intPointer),length);
    }

    /**
     * @param floatPointer
     * @param length
     * @return
     */
    @Override
    public DataBuffer create(FloatPointer floatPointer, long length) {
        return new CudaFloatDataBuffer(floatPointer, FloatIndexer.create(floatPointer),length);
    }

    @Override
    public DataBuffer createBuffer(ByteBuffer underlyingBuffer, DataType dataType, long length) {
        switch (dataType) {
            case DOUBLE:
                return new CudaDoubleDataBuffer(underlyingBuffer, dataType, length);
            case FLOAT:
                return new CudaFloatDataBuffer(underlyingBuffer, dataType, length);
            case HALF:
                return new CudaHalfDataBuffer(underlyingBuffer, dataType, length);
            case BFLOAT16:
                return new CudaBfloat16DataBuffer(underlyingBuffer, dataType, length);
            case FLOAT8:
                return new CudaFloat8DataBuffer(underlyingBuffer, dataType, length);
            case FLOAT8_E5M2:
                return new CudaFloat8E5M2DataBuffer(underlyingBuffer, dataType, length);
            case LONG:
                return new CudaLongDataBuffer(underlyingBuffer, dataType, length);
            case INT:
                return new CudaIntDataBuffer(underlyingBuffer, dataType, length);
            case SHORT:
                return new CudaShortDataBuffer(underlyingBuffer, dataType, length);
            case UBYTE:
                return new CudaUByteDataBuffer(underlyingBuffer, dataType, length);
            case UINT16:
                return new CudaUInt16DataBuffer(underlyingBuffer, dataType, length);
            case UINT32:
                return new CudaUInt32DataBuffer(underlyingBuffer, dataType, length);
            case UINT64:
                return new CudaUInt64DataBuffer(underlyingBuffer, dataType, length);
            case BYTE:
                return new CudaByteDataBuffer(underlyingBuffer, dataType, length);
            case BOOL:
                return new CudaBoolDataBuffer(underlyingBuffer, dataType, length);
            // The StringStorage of `length` strings (offset header, then payload): the word count is kept, so every
            // string reads back, exactly as createFromFlatArray builds a string buffer.
            case UTF8:
            case UTF16:
            case UTF32:
                return createStringBuffer(StringStorage.storageFrom(underlyingBuffer, length, dataType), length, dataType);
            default:
                throw new IllegalStateException("Unknown datatype used: [" + dataType + "]");
        }
    }

    @Override
    public DataBuffer createBufferCpuOnly(ByteBuffer underlyingBuffer, DataType dataType, long length) {
        switch (dataType) {
            case DOUBLE:
                return new CudaDoubleDataBuffer(underlyingBuffer, dataType, length, true);
            case FLOAT:
                return new CudaFloatDataBuffer(underlyingBuffer, dataType, length, true);
            case HALF:
                return new CudaHalfDataBuffer(underlyingBuffer, dataType, length, true);
            case BFLOAT16:
                return new CudaBfloat16DataBuffer(underlyingBuffer, dataType, length, true);
            case FLOAT8:
                return new CudaFloat8DataBuffer(underlyingBuffer, dataType, length, true);
            case FLOAT8_E5M2:
                return new CudaFloat8E5M2DataBuffer(underlyingBuffer, dataType, length, true);
            case LONG:
                return new CudaLongDataBuffer(underlyingBuffer, dataType, length, true);
            case INT:
                return new CudaIntDataBuffer(underlyingBuffer, dataType, length, true);
            case SHORT:
                return new CudaShortDataBuffer(underlyingBuffer, dataType, length, true);
            case UBYTE:
                return new CudaUByteDataBuffer(underlyingBuffer, dataType, length, true);
            case UINT16:
                return new CudaUInt16DataBuffer(underlyingBuffer, dataType, length, true);
            case UINT32:
                return new CudaUInt32DataBuffer(underlyingBuffer, dataType, length, true);
            case UINT64:
                return new CudaUInt64DataBuffer(underlyingBuffer, dataType, length, true);
            case BYTE:
                return new CudaByteDataBuffer(underlyingBuffer, dataType, length, true);
            case BOOL:
                return new CudaBoolDataBuffer(underlyingBuffer, dataType, length, true);
            // String buffers are host storage either way: the same word-count-keeping buffer as createBuffer.
            case UTF8:
            case UTF16:
            case UTF32:
                return createStringBuffer(StringStorage.storageFrom(underlyingBuffer, length, dataType), length, dataType);
            default:
                throw new IllegalStateException("Unknown datatype used: [" + dataType + "]");
        }
    }

    @Override
    public DataBuffer createHalf(long length) {
        return new CudaHalfDataBuffer(length);
    }

    @Override
    public DataBuffer createHalf(long length, boolean initialize) {
        return new CudaHalfDataBuffer(length, initialize);
    }

    public DataBuffer createBfloat16(long length, boolean initialize) {
        return new CudaBfloat16DataBuffer(length, initialize);
    }

    /**
     * Creates a half-precision data buffer
     *
     * @param data the data to create the buffer from
     * @param copy
     * @return the new buffer
     */
    @Override
    public DataBuffer createHalf(float[] data, boolean copy) {
        return new CudaHalfDataBuffer(data, copy);
    }

    /**
     * Creates a half-precision data buffer
     *
     * @param data the data to create the buffer from
     * @param copy
     * @return the new buffer
     */
    @Override
    public DataBuffer createHalf(double[] data, boolean copy) {
        return new CudaHalfDataBuffer(data, copy);
    }






    /**
     * Creates a half-precision data buffer
     *
     * @param offset
     * @param data   the data to create the buffer from
     * @return the new buffer
     */
    @Override
    public DataBuffer createHalf(long offset, float[] data) {
        return new CudaHalfDataBuffer(data, true, offset);
    }



    /**
     * Creates a half-precision data buffer
     *
     * @param data the data to create the buffer from
     * @param copy
     * @return the new buffer
     */
    @Override
    public DataBuffer createHalf(int[] data, boolean copy) {
        return new CudaHalfDataBuffer(data, copy);
    }

    /**
     * Creates a half-precision data buffer
     *
     * @param data the data to create the buffer from
     * @return the new buffer
     */
    @Override
    public DataBuffer createHalf(float[] data) {
        return new CudaHalfDataBuffer(data);
    }

    /**
     * Creates a half-precision data buffer
     *
     * @param data the data to create the buffer from
     * @return the new buffer
     */
    @Override
    public DataBuffer createHalf(double[] data) {
        return new CudaHalfDataBuffer(data);
    }

    /**
     * Creates a half-precision data buffer
     *
     * @param data the data to create the buffer from
     * @return the new buffer
     */
    @Override
    public DataBuffer createHalf(int[] data) {
        return new CudaHalfDataBuffer(data);
    }



    @Override
    public DataBuffer createDouble(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaDoubleDataBuffer(length, initialize, workspace);
    }

    /**
     * Creates a double data buffer
     *
     * @param data      the data to create the buffer from
     * @param workspace
     * @return the new buffer
     */
    @Override
    public DataBuffer createDouble(double[] data, MemoryWorkspace workspace) {
        return createDouble(data, true, workspace);
    }

    /**
     * Creates a double data buffer
     *
     * @param data      the data to create the buffer from
     * @param copy
     * @param workspace @return the new buffer
     */
    @Override
    public DataBuffer createDouble(double[] data, boolean copy, MemoryWorkspace workspace) {
        return new CudaDoubleDataBuffer(data, copy, workspace);
    }

    @Override
    public DataBuffer createHalf(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaHalfDataBuffer(length, initialize, workspace);
    }

    public DataBuffer createBfloat16(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaBfloat16DataBuffer(length, initialize, workspace);
    }

    @Override
    public DataBuffer createHalf(float[] data, MemoryWorkspace workspace) {
        return createHalf(data, true, workspace);
    }

    @Override
    public DataBuffer createHalf(float[] data, boolean copy, MemoryWorkspace workspace) {
        return new CudaHalfDataBuffer(data, copy, workspace);
    }


    @Override
    public Class<? extends DataBuffer> intBufferClass() {
        return CudaIntDataBuffer.class;
    }

    @Override
    public Class<? extends DataBuffer> longBufferClass() {
        return CudaLongDataBuffer.class;
    }

    @Override
    public Class<? extends DataBuffer> halfBufferClass() {
        return CudaHalfDataBuffer.class;    //Not yet supported
    }

    @Override
    public Class<? extends DataBuffer> floatBufferClass() {
        return CudaFloatDataBuffer.class;
    }

    @Override
    public Class<? extends DataBuffer> doubleBufferClass() {
        return CudaDoubleDataBuffer.class;
    }



    @Override
    public DataBuffer createLong(long[] data) {
        return createLong(data, true);
    }

    @Override
    public DataBuffer createLong(long[] data, boolean copy) {
        return new CudaLongDataBuffer(data, copy);
    }

    @Override
    public DataBuffer createLong(long[] data, MemoryWorkspace workspace) {
        return new CudaLongDataBuffer(data, workspace);
    }

    @Override
    public DataBuffer createLong(long length) {
        return createLong(length, true);
    }

    @Override
    public DataBuffer createLong(long length, boolean initialize) {
        return new CudaLongDataBuffer(length, initialize);
    }

    @Override
    public DataBuffer createLong(long length, boolean initialize, MemoryWorkspace workspace) {
        return new CudaLongDataBuffer(length, initialize, workspace);
    }

    public DataBuffer createUtf8Buffer(byte[] data, long product) {
        return new CudaUtf8Buffer(data, product);
    }

    @Override
    public DataBuffer createStringBuffer(byte[] storage, long numWords, DataType dataType) {
        switch (dataType) {
            case UTF8:
                return new CudaUtf8Buffer(storage, numWords);
            case UTF16:
                return new CudaUtf16Buffer(storage, numWords);
            case UTF32:
                return new CudaUtf32Buffer(storage, numWords);
            default:
                throw new IllegalArgumentException("Not a string data type: " + dataType);
        }
    }
}
