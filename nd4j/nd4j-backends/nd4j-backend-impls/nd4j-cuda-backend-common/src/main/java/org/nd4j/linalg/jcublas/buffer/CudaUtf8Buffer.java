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

package org.nd4j.linalg.jcublas.buffer;


import lombok.Getter;
import lombok.NonNull;
import lombok.val;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.indexer.Indexer;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.StringStorage;
import org.nd4j.linalg.api.memory.MemoryWorkspace;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Collection;

/**
 * UTF-8 buffer
 *
 * @author Adam Gibson
 */
public class CudaUtf8Buffer extends BaseCudaDataBuffer {

    protected Collection<Pointer> references = new ArrayList<>();


    /**
     * Meant for creating another view of a buffer
     *
     * @param pointer the underlying buffer to create a view from
     * @param indexer the indexer for the pointer
     * @param length  the length of the view
     */
    public CudaUtf8Buffer(Pointer pointer, Indexer indexer, long length) {
        super(pointer, indexer, length);
    }

    public CudaUtf8Buffer(ByteBuffer buffer, DataType dataType, long length, long offset) {
        super(buffer, dataType, length, offset);
    }

    public CudaUtf8Buffer(long length) {
        super(length);
    }

    public CudaUtf8Buffer(long length, boolean initialize) {
        super((length + 1) * 8, 1, initialize);
        numWords = length;
    }

    public CudaUtf8Buffer(long length, boolean initialize, MemoryWorkspace workspace) {
        super((length + 1) * 8, 1, initialize, workspace);
        numWords = length;
    }


    public CudaUtf8Buffer(byte[] data, long numWords) {
        super(data.length, 1, false);

        lazyAllocateHostPointer();

        val bp = (BytePointer) pointer;
        bp.put(data);
        this.numWords = numWords;
        allocationPoint.tickHostWrite();
    }





    public CudaUtf8Buffer(int length, int elementSize) {
        super(length, elementSize);
    }



    public CudaUtf8Buffer(@NonNull Collection<String> strings) {
        this(StringStorage.encode(strings, DataType.UTF8), strings.size());
    }

    public CudaUtf8Buffer(ByteBuffer underlyingBuffer, DataType dataType, long length) {
        super(underlyingBuffer, dataType, length);
    }

    public CudaUtf8Buffer(ByteBuffer underlyingBuffer, DataType dataType, long length, boolean cpuOnly) {
        super(underlyingBuffer, dataType, length, cpuOnly);
    }

    public String getString(long index) {
        return StringStorage.decode(pointer(), numWords, index, DataType.UTF8);
    }

    @Override
    protected DataBuffer create(long length) {
        return new CudaUtf8Buffer(length);
    }

    @Override
    public DataBuffer create(double[] data) {
        throw new UnsupportedOperationException();
    }

    @Override
    public DataBuffer create(float[] data) {
        throw new UnsupportedOperationException();
    }

    @Override
    public DataBuffer create(int[] data) {
        throw new UnsupportedOperationException();
    }


    /**
     * Initialize the opType of this buffer
     */
    @Override
    protected void initTypeAndSize() {
        elementSize = 1;
        type = DataType.UTF8;
    }

    @Override
    public DataBuffer dup() {
        // UTF8 buffers hold host-resident, variable-length string bytes (an (numWords+1)*8 offset
        // header followed by packed char data), not fixed-size numeric elements. The generic
        // BaseCudaDataBuffer.dup() does a device-side H2D copy sized length*elementSize, which fails
        // for UTF8 ("cudaMemset failed; Error code: 1" / cudaErrorInvalidValue) because the payload
        // is host-resident. Copy the raw host bytes into a fresh UTF8 buffer of the same byte length.
        lazyAllocateHostPointer();
        byte[] bytes = new byte[(int) length()];
        ((BytePointer) pointer()).get(bytes);
        return new CudaUtf8Buffer(bytes, numWords);
    }
}
