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
public class CudaUtf32Buffer extends BaseCudaDataBuffer {

    protected Collection<Pointer> references = new ArrayList<>();


    /**
     * Meant for creating another view of a buffer
     *
     * @param pointer the underlying buffer to create a view from
     * @param indexer the indexer for the pointer
     * @param length  the length of the view
     */
    public CudaUtf32Buffer(Pointer pointer, Indexer indexer, long length) {
        super(pointer, indexer, length);
    }

    public CudaUtf32Buffer(ByteBuffer buffer, DataType dataType, long length, long offset) {
        super(buffer, dataType, length, offset);
    }

    public CudaUtf32Buffer(long length) {
        super(length);
    }

    public CudaUtf32Buffer(long length, boolean initialize) {
        super((length + 1) * 8, 1, initialize);
        numWords = length;
    }

    public CudaUtf32Buffer(long length, boolean initialize, MemoryWorkspace workspace) {
        super((length + 1) * 8, 1, initialize, workspace);
        numWords = length;
    }


    public CudaUtf32Buffer(byte[] data, long numWords) {
        super(data.length, 1, false);

        lazyAllocateHostPointer();

        val bp = (BytePointer) pointer;
        bp.put(data);
        this.numWords = numWords;
        allocationPoint.tickHostWrite();
    }


    public CudaUtf32Buffer(float[] data, boolean copy) {
        super(data, copy);
    }





    public CudaUtf32Buffer(int length, int elementSize) {
        super(length, elementSize);
    }



    public CudaUtf32Buffer(@NonNull Collection<String> strings) {
        this(StringStorage.encode(strings, DataType.UTF32), strings.size());
    }

    public String getString(long index) {
        return StringStorage.decode(pointer(), numWords, index, DataType.UTF32);
    }

    @Override
    protected DataBuffer create(long length) {
        return new CudaUtf32Buffer(length);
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

    public void put(long index, Pointer pointer) {
        throw new UnsupportedOperationException();
    }

    /**
     * Initialize the opType of this buffer
     */
    @Override
    protected void initTypeAndSize() {
        elementSize = 1;
        type = DataType.UTF32;
    }

    @Override
    public DataBuffer dup() {
        // Host-resident variable-length string storage: copy the raw host bytes, as CudaUtf8Buffer.dup does (the
        // generic device-side dup sizes the copy as length * elementSize and fails for this storage).
        lazyAllocateHostPointer();
        byte[] bytes = new byte[(int) length()];
        ((BytePointer) pointer()).get(bytes);
        return new CudaUtf32Buffer(bytes, numWords);
    }
}
