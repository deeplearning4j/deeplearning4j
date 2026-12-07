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

package org.nd4j.linalg.cpu.nativecpu.buffer;

import lombok.val;
import org.apache.commons.lang3.RandomUtils;
import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.indexer.*;
import org.nd4j.linalg.api.buffer.BaseDataBuffer;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HybridDataBuffer;
import org.nd4j.linalg.api.buffer.RneBfloat16Indexer;
import org.nd4j.linalg.api.buffer.RneHalfIndexer;
import org.nd4j.linalg.api.buffer.StringStorage;
import org.nd4j.linalg.api.buffer.util.AllocUtil;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.Deallocatable;
import org.nd4j.linalg.api.memory.Deallocator;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.memory.MultiBackendWorkspace;
import org.nd4j.linalg.api.memory.pointers.PagedPointer;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.nio.ByteBuffer;
import java.nio.MappedByteBuffer;

import static org.nd4j.linalg.api.buffer.DataType.INT8;

public abstract class BaseCpuDataBuffer extends BaseDataBuffer implements Deallocatable, HybridDataBuffer {

    protected transient Pointer addressPointer;
    private transient final long instanceId = Nd4j.getDeallocatorService().nextValue();

    public final static long BASE_CPU_DATA_BUFFER_OFFSET = RandomUtils.nextLong();

    // HybridDataBuffer fields - CPU is always the owner for CPU buffers. Not stream state (DeviceDescriptor and the
    // workspace are not Serializable): getOwnerDevice re-derives the owner, and a pin or workspace attachment is a
    // runtime decision of this process.
    protected transient volatile DeviceDescriptor ownerDevice;
    protected transient volatile DeviceDescriptor pinnedDevice;
    protected transient volatile MultiBackendWorkspace multiBackendWorkspace;

    protected BaseCpuDataBuffer() {

    }


    @Override
    public long getUniqueId() {
        return BASE_CPU_DATA_BUFFER_OFFSET + instanceId;
    }

    @Override
    public Deallocator deallocator() {
        if(deallocator != null)
            return deallocator;

        deallocator = new CpuDeallocator(this);
        return deallocator;
    }

    public OpaqueDataBuffer getOpaqueDataBuffer() {
        if (released.get())
            throw new IllegalStateException("You can't use DataBuffer once it was released");

        return ptrDataBuffer;
    }

    @Override
    public int targetDevice() {
        // TODO: once we add NUMA support this might change. Or might not.
        return 0;
    }


    /**
     *
     * @param length
     * @param elementSize
     */
    public BaseCpuDataBuffer(long length, int elementSize) {
        if (length < 1)
            throw new IllegalArgumentException("Length must be >= 1");
        initTypeAndSize();
        allocationMode = AllocUtil.getAllocationModeFromContext();
        this.length = length;
        this.underlyingLength = length;
        this.elementSize = (byte) elementSize;

        // Every string dtype (UTF8/UTF16/UTF32) stores header + offsets + code units as raw bytes.
        if (!StringStorage.isStringType(dataType()))
            ptrDataBuffer = OpaqueDataBuffer.allocateDataBuffer(length, dataType(), false);

        if (dataType() == DataType.DOUBLE) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asDoublePointer();

            indexer = DoubleIndexer.create((DoublePointer) pointer);
        } else if (dataType() == DataType.FLOAT) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asFloatPointer();

            setIndexer(FloatIndexer.create((FloatPointer) pointer));
        } else if (dataType() == DataType.INT32) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asIntPointer();

            setIndexer(IntIndexer.create((IntPointer) pointer));
        } else if (dataType() == DataType.LONG) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asLongPointer();

            setIndexer(LongIndexer.create((LongPointer) pointer));
        } else if (dataType() == DataType.SHORT) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asShortPointer();

            setIndexer(ShortIndexer.create((ShortPointer) pointer));
        } else if ((dataType() == DataType.BYTE || dataType() == DataType.FLOAT8 || dataType() == DataType.FLOAT8_E5M2)) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asBytePointer();

            setIndexer(ByteIndexer.create((BytePointer) pointer));
        } else if (dataType() == DataType.UBYTE) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asBytePointer();

            setIndexer(UByteIndexer.create((BytePointer) pointer));
        } else if (StringStorage.isStringType(dataType())) {
            ptrDataBuffer = OpaqueDataBuffer.allocateDataBuffer(length, INT8, false);
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asBytePointer();

            setIndexer(ByteIndexer.create((BytePointer) pointer));
        } else if(dataType() == DataType.FLOAT16){
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asShortPointer();
            setIndexer(new RneHalfIndexer((ShortPointer) pointer));
        } else if(dataType() == DataType.BFLOAT16){
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asShortPointer();
            setIndexer(new RneBfloat16Indexer((ShortPointer) pointer));
        } else if(dataType() == DataType.BOOL){
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asBoolPointer();
            setIndexer(BooleanIndexer.create((BooleanPointer) pointer));
        } else if(dataType() == DataType.UINT16){
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asShortPointer();
            setIndexer(UShortIndexer.create((ShortPointer) pointer));
        } else if(dataType() == DataType.UINT32){
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asIntPointer();
            setIndexer(UIntIndexer.create((IntPointer) pointer));
        } else if (dataType() == DataType.UINT64) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asLongPointer();
            setIndexer(ULongIndexer.create((LongPointer) pointer));
        }

        this.deallocationId = ptrDataBuffer != null && ptrDataBuffer.getDeallocator() != null ?
            ptrDataBuffer.getDeallocator().getUniqueId() : -1;
    }



    protected BaseCpuDataBuffer(ByteBuffer buffer, DataType dtype, long length) {
        this(length, Nd4j.sizeOfDataType(dtype));

        // Every type copies the buffer's own bytes from its position; BFLOAT16 and the unsigned
        // types used to copy an empty pointer. UTF8 still does: these constructors never restore
        // its word count, so a UTF8 buffer built from a ByteBuffer is not usable either way.
        Pointer temp = StringStorage.isStringType(dataType()) ? new BytePointer(length())
                : stagingBytes(buffer, length * Nd4j.sizeOfDataType(dtype));
        try {
            val ptr = ptrDataBuffer.primaryBuffer();
            Pointer.memcpy(ptr, temp, length * Nd4j.sizeOfDataType(dtype));
        } finally {
            temp.close();
        }
    }

    @Override
    protected double getDoubleUnsynced(long index) {
        return super.getDouble(index);
    }

    @Override
    protected float getFloatUnsynced(long index) {
        return super.getFloat(index);
    }

    @Override
    protected long getLongUnsynced(long index) {
        return super.getLong(index);
    }

    @Override
    protected int getIntUnsynced(long index) {
        return super.getInt(index);
    }

    @Override
    public void pointerIndexerByCurrentType(DataType currentType) {

        type = currentType;

        if (ptrDataBuffer == null) {
            // String storage is raw bytes, allocated as INT8 as every CPU string constructor allocates it.
            ptrDataBuffer = OpaqueDataBuffer.allocateDataBuffer(length(), StringStorage.isStringType(type) ? INT8 : type, false);
            this.deallocationId = ptrDataBuffer.getDeallocator() != null ?
                ptrDataBuffer.getDeallocator().getUniqueId() : -1;
        }

        actualizePointerAndIndexer();
    }

    /**
     * Instantiate a buffer with the given length
     *
     * @param length the length of the buffer
     */
    protected BaseCpuDataBuffer(long length) {
        this(length, true);
    }

    protected BaseCpuDataBuffer(long length, boolean initialize) {
        if (length < 0)
            throw new IllegalArgumentException("Length must be >= 0");
        initTypeAndSize();
        this.length = length;
        this.underlyingLength = length;
        allocationMode = AllocUtil.getAllocationModeFromContext();
        if (length < 0)
            throw new IllegalArgumentException("Unable to create a buffer of length <= 0");

        // Every string dtype (UTF8/UTF16/UTF32) stores header + offsets + code units as raw bytes.
        if (!StringStorage.isStringType(dataType()))
            ptrDataBuffer = OpaqueDataBuffer.allocateDataBuffer(length, dataType(), false);
        if (dataType() == DataType.DOUBLE) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asDoublePointer();

            indexer = DoubleIndexer.create((DoublePointer) pointer);

            if (initialize)
                fillPointerWithZero();
        } else if (dataType() == DataType.FLOAT) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asFloatPointer();

            setIndexer(FloatIndexer.create((FloatPointer) pointer));

            if (initialize)
                fillPointerWithZero();

        } else if (dataType() == DataType.HALF) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asShortPointer();

            setIndexer(new RneHalfIndexer((ShortPointer) pointer));

            if (initialize)
                fillPointerWithZero();
        } else if (dataType() == DataType.BFLOAT16) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asShortPointer();

            setIndexer(new RneBfloat16Indexer((ShortPointer) pointer));

            if (initialize)
                fillPointerWithZero();
        } else if (dataType() == DataType.INT) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asIntPointer();

            setIndexer(IntIndexer.create((IntPointer) pointer));
            if (initialize)
                fillPointerWithZero();
        } else if (dataType() == DataType.LONG) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asLongPointer();

            setIndexer(LongIndexer.create((LongPointer) pointer));

            if (initialize)
                fillPointerWithZero();
        } else if ((dataType() == DataType.BYTE || dataType() == DataType.FLOAT8 || dataType() == DataType.FLOAT8_E5M2)) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asBytePointer();

            setIndexer(ByteIndexer.create((BytePointer) pointer));

            if (initialize)
                fillPointerWithZero();
        } else if (dataType() == DataType.SHORT) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asShortPointer();

            setIndexer(ShortIndexer.create((ShortPointer) pointer));

            if (initialize)
                fillPointerWithZero();
        } else if (dataType() == DataType.UBYTE) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asBytePointer();

            setIndexer(UByteIndexer.create((BytePointer) pointer));

            if (initialize)
                fillPointerWithZero();
        } else if (dataType() == DataType.UINT16) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asShortPointer();

            setIndexer(UShortIndexer.create((ShortPointer) pointer));

            if (initialize)
                fillPointerWithZero();
        } else if (dataType() == DataType.UINT32) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asIntPointer();

            setIndexer(UIntIndexer.create((IntPointer) pointer));

            if (initialize)
                fillPointerWithZero();
        } else if (dataType() == DataType.UINT64) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asLongPointer();

            setIndexer(ULongIndexer.create((LongPointer) pointer));

            if (initialize)
                fillPointerWithZero();
        } else if (dataType() == DataType.BOOL) {
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length).asBoolPointer();

            setIndexer(BooleanIndexer.create((BooleanPointer) pointer));

            if (initialize)
                fillPointerWithZero();
        } else if (StringStorage.isStringType(dataType())) {
            // we are allocating buffer as INT8 intentionally
            ptrDataBuffer = OpaqueDataBuffer.allocateDataBuffer(length(), INT8, false);
            pointer = new PagedPointer(ptrDataBuffer.primaryBuffer(), length()).asBytePointer();

            setIndexer(ByteIndexer.create((BytePointer) pointer));

            if (initialize)
                fillPointerWithZero();
        }

        this.deallocationId = ptrDataBuffer != null && ptrDataBuffer.getDeallocator() != null ?
            ptrDataBuffer.getDeallocator().getUniqueId() : -1;
    }

    public void actualizePointerAndIndexer() {
        if(ptrDataBuffer.isNull())
            throw new IllegalArgumentException("Ptr data buffer was released!");
        val cptr = ptrDataBuffer.primaryBuffer();

        // skip update if pointers are equal
        if (cptr != null && pointer != null && cptr.address() == pointer.address())
            return;

        val t = dataType();
        if (t == DataType.BOOL) {
            pointer = new PagedPointer(cptr, length).asBoolPointer();
            setIndexer(BooleanIndexer.create((BooleanPointer) pointer));
        } else if (t == DataType.UBYTE) {
            pointer = new PagedPointer(cptr, length).asBytePointer();
            setIndexer(UByteIndexer.create((BytePointer) pointer));
        } else if ((t == DataType.BYTE || t == DataType.FLOAT8 || t == DataType.FLOAT8_E5M2)) {
            pointer = new PagedPointer(cptr, length).asBytePointer();
            setIndexer(ByteIndexer.create((BytePointer) pointer));
        } else if (t == DataType.UINT16) {
            pointer = new PagedPointer(cptr, length).asShortPointer();
            setIndexer(UShortIndexer.create((ShortPointer) pointer));
        } else if (t == DataType.SHORT) {
            pointer = new PagedPointer(cptr, length).asShortPointer();
            setIndexer(ShortIndexer.create((ShortPointer) pointer));
        } else if (t == DataType.UINT32) {
            pointer = new PagedPointer(cptr, length).asIntPointer();
            setIndexer(UIntIndexer.create((IntPointer) pointer));
        } else if (t == DataType.INT) {
            pointer = new PagedPointer(cptr, length).asIntPointer();
            setIndexer(IntIndexer.create((IntPointer) pointer));
        } else if (t == DataType.UINT64) {
            pointer = new PagedPointer(cptr, length).asLongPointer();
            setIndexer(ULongIndexer.create((LongPointer) pointer));
        } else if (t == DataType.LONG) {
            pointer = new PagedPointer(cptr, length).asLongPointer();
            setIndexer(LongIndexer.create((LongPointer) pointer));
        } else if (t == DataType.BFLOAT16) {
            pointer = new PagedPointer(cptr, length).asShortPointer();
            setIndexer(new RneBfloat16Indexer((ShortPointer) pointer));
        } else if (t == DataType.HALF) {
            pointer = new PagedPointer(cptr, length).asShortPointer();
            setIndexer(new RneHalfIndexer((ShortPointer) pointer));
        } else if (t == DataType.FLOAT) {
            pointer = new PagedPointer(cptr, length).asFloatPointer();
            setIndexer(FloatIndexer.create((FloatPointer) pointer));
        } else if (t == DataType.DOUBLE) {
            pointer = new PagedPointer(cptr, length).asDoublePointer();
            setIndexer(DoubleIndexer.create((DoublePointer) pointer));
        } else if (StringStorage.isStringType(t)) {
            pointer = new PagedPointer(cptr, length()).asBytePointer();
            setIndexer(ByteIndexer.create((BytePointer) pointer));
        } else
            throw new IllegalArgumentException("Unknown datatype: " + dataType());
    }

    @Override
    public synchronized Pointer addressPointer() {
        // String storage moves when a native writer grows it: never serve it from the cache below.
        if (liveStringStorage() != null)
            return pointer();

        if(addressPointer  != null)
            return addressPointer;
        //possible with empty buffers
        if(ptrDataBuffer.primaryBuffer() == null)
            return null;

        // we're fetching actual pointer right from C++
        PagedPointer tempPtr = new PagedPointer(ptrDataBuffer.primaryBuffer());

        switch (this.type) {
            case DOUBLE:
                addressPointer = tempPtr.asDoublePointer();
                break;
            case FLOAT:
                addressPointer = tempPtr.asFloatPointer();
                break;
            case UINT16:
            case SHORT:
            case BFLOAT16:
            case HALF:
                addressPointer = tempPtr.asShortPointer();
                break;
            case UINT32:
            case INT:
                addressPointer = tempPtr.asIntPointer();
                break;
            case UBYTE:
            case BYTE:
                addressPointer = tempPtr.asBytePointer();
                break;
            case UINT64:
            case LONG:
                addressPointer = tempPtr.asLongPointer();
                break;
            case BOOL:
                addressPointer = tempPtr.asBoolPointer();
                break;
            default:
                addressPointer = tempPtr.asBytePointer();
                break;
        }

        return addressPointer;
    }

    protected BaseCpuDataBuffer(long length, boolean initialize, MemoryWorkspace workspace) {
        // An empty array's buffer has length 0, as in the heap constructor and the CUDA workspace constructor
        if (length < 0)
            throw new IllegalArgumentException("Length must be >= 0");
        initTypeAndSize();
        this.length = length;
        this.underlyingLength = length;
        allocationMode = AllocUtil.getAllocationModeFromContext();



        if (length < 0)
            throw new IllegalArgumentException("Unable to create a buffer of length <= 0");

        if (dataType() == DataType.DOUBLE) {
            attached = true;
            parentWorkspace = workspace;

            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asDoublePointer();
            indexer = DoubleIndexer.create((DoublePointer) pointer);

        } else if (dataType() == DataType.FLOAT) {
            attached = true;
            parentWorkspace = workspace;
            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asFloatPointer();
            setIndexer(FloatIndexer.create((FloatPointer) pointer));

        } else if (dataType() == DataType.HALF) {
            attached = true;
            parentWorkspace = workspace;
            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asShortPointer();

            setIndexer(new RneHalfIndexer((ShortPointer) pointer));

        } else if (dataType() == DataType.BFLOAT16) {
            attached = true;
            parentWorkspace = workspace;
            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asShortPointer();

            setIndexer(new RneBfloat16Indexer((ShortPointer) pointer));
        } else if (dataType() == DataType.INT) {
            attached = true;
            parentWorkspace = workspace;

            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asIntPointer();
            setIndexer(IntIndexer.create((IntPointer) pointer));

        } else if (dataType() == DataType.UINT32) {
            attached = true;
            parentWorkspace = workspace;

            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asIntPointer();
            setIndexer(UIntIndexer.create((IntPointer) pointer));

        } else if (dataType() == DataType.UINT64) {
            attached = true;
            parentWorkspace = workspace;
            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asLongPointer();
            setIndexer(ULongIndexer.create((LongPointer) pointer));

        } else if (dataType() == DataType.LONG) {
            attached = true;
            parentWorkspace = workspace;

            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asLongPointer();
            setIndexer(LongIndexer.create((LongPointer) pointer));
        } else if ((dataType() == DataType.BYTE || dataType() == DataType.FLOAT8 || dataType() == DataType.FLOAT8_E5M2)) {
            attached = true;
            parentWorkspace = workspace;

            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asBytePointer();
            setIndexer(ByteIndexer.create((BytePointer) pointer));
        } else if (dataType() == DataType.UBYTE) {
            attached = true;
            parentWorkspace = workspace;

            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asBytePointer();
            setIndexer(UByteIndexer.create((BytePointer) pointer));
        } else if (dataType() == DataType.UINT16) {
            attached = true;
            parentWorkspace = workspace;

            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asShortPointer();
            setIndexer(UShortIndexer.create((ShortPointer) pointer));

        } else if (dataType() == DataType.SHORT) {
            attached = true;
            parentWorkspace = workspace;

            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asShortPointer();
            setIndexer(ShortIndexer.create((ShortPointer) pointer));
        } else if (dataType() == DataType.BOOL) {
            attached = true;
            parentWorkspace = workspace;

            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asBoolPointer();
            setIndexer(BooleanIndexer.create((BooleanPointer) pointer));
        } else if (StringStorage.isStringType(dataType())) {
            attached = true;
            parentWorkspace = workspace;

            pointer = workspace.alloc(length * getElementSize(), dataType(), initialize).asLongPointer();
            setIndexer(LongIndexer.create((LongPointer) pointer));
        }
        //note: data buffer is owned externally no deallocator added

        // storing pointer into native DataBuffer
        ptrDataBuffer = OpaqueDataBuffer.externalizedDataBuffer(length, dataType(), this.pointer, null);

        // adding deallocator reference

        workspaceGenerationId = workspace.getGenerationId();
    }

    public BaseCpuDataBuffer(Pointer pointer, Indexer indexer, long length) {
        super(pointer, indexer, length);
        MappedByteBuffer mmapBacking = OpaqueDataBuffer.currentMmapHostBacking();
        if (mmapBacking != null) {
            ptrDataBuffer = OpaqueDataBuffer.mmapHostDataBuffer(mmapBacking, this.pointer, length, dataType(), false);
        } else {
            //note: data buffer is owned externally no deallocator added
            ptrDataBuffer = OpaqueDataBuffer.externalizedDataBuffer(length, dataType(), this.pointer, null);
        }
    }





    /**
     *
     * @param data
     * @param copy
     */
    public BaseCpuDataBuffer(float[] data, boolean copy) {
        // Copy into a native buffer this DataBuffer owns, typed by the subclass. Wrapping new FloatPointer(data)
        // instead left that copy to JavaCPP's GC deallocator (never run under nopointergc) and typed the native
        // buffer and indexer FLOAT even for DoubleBuffer(float[]) and the other subclasses that chain here.
        this(data.length, false);
        putArray(data);
    }

    public BaseCpuDataBuffer(float[] data, boolean copy, MemoryWorkspace workspace) {
        allocateInWorkspace(data.length, workspace);
        putArray(data);
    }

    public BaseCpuDataBuffer(double[] data, boolean copy, MemoryWorkspace workspace) {
        allocateInWorkspace(data.length, workspace);
        putArray(data);
    }


    public BaseCpuDataBuffer(int[] data, boolean copy, MemoryWorkspace workspace) {
        allocateInWorkspace(data.length, workspace);
        putArray(data);
    }

    public BaseCpuDataBuffer(long[] data, boolean copy, MemoryWorkspace workspace) {
        allocateInWorkspace(data.length, workspace);
        putArray(data);
    }

    /**
     * Shared body of the workspace array constructors. The allocation, pointer and indexer follow this buffer's
     * own data type: sizing by the subclass but writing the source array's raw elements overran the allocation
     * for a narrower element (HalfBuffer(float[], copy, workspace) wrote 4 bytes per 2-byte slot) and left an
     * indexer of the source array's type.
     */
    private void allocateInWorkspace(long length, MemoryWorkspace workspace) {
        allocationMode = AllocUtil.getAllocationModeFromContext();
        this.length = length;
        this.underlyingLength = length;
        attached = true;
        parentWorkspace = workspace;

        initTypeAndSize();

        //note: data buffer is owned externally no deallocator added
        ptrDataBuffer = OpaqueDataBuffer.externalizedDataBuffer(length, dataType(),
            workspace.alloc(length * getElementSize(), dataType(), false), null);
        this.deallocationId = ptrDataBuffer.getDeallocator() != null ?
            ptrDataBuffer.getDeallocator().getUniqueId() : -1;

        workspaceGenerationId = workspace.getGenerationId();
        actualizePointerAndIndexer();
    }

    // Fill a freshly allocated buffer from a Java array: a bulk copy when the types match, else setData converts
    // each element to this buffer's type. Empty arrays write nothing (a JavaCPP put on a null address throws).
    private void putArray(float[] data) {
        if (data.length == 0)
            return;
        if (dataType() == DataType.FLOAT)
            ((FloatPointer) pointer).put(data);
        else
            setData(data);
    }

    private void putArray(double[] data) {
        if (data.length == 0)
            return;
        if (dataType() == DataType.DOUBLE)
            ((DoublePointer) pointer).put(data);
        else
            setData(data);
    }

    private void putArray(int[] data) {
        if (data.length == 0)
            return;
        if (dataType() == DataType.INT)
            ((IntPointer) pointer).put(data);
        else
            setData(data);
    }

    private void putArray(long[] data) {
        if (data.length == 0)
            return;
        if (dataType() == DataType.LONG)
            ((LongPointer) pointer).put(data);
        else
            setData(data);
    }




    /**
     *
     * @param data
     * @param copy
     */
    public BaseCpuDataBuffer(double[] data, boolean copy) {
        // see BaseCpuDataBuffer(float[], boolean)
        this(data.length, false);
        putArray(data);
    }



    /**
     *
     * @param data
     * @param copy
     */
    public BaseCpuDataBuffer(int[] data, boolean copy) {
        // see BaseCpuDataBuffer(float[], boolean)
        this(data.length, false);
        putArray(data);
    }

    /**
     *
     * @param data
     * @param copy
     */
    public BaseCpuDataBuffer(long[] data, boolean copy) {
        // see BaseCpuDataBuffer(float[], boolean)
        this(data.length, false);
        putArray(data);
    }


    /**
     *
     * @param data
     */
    public BaseCpuDataBuffer(double[] data) {
        this(data, true);
    }

    /**
     *
     * @param data
     */
    public BaseCpuDataBuffer(int[] data) {
        this(data, true);
    }

    /**
     *
     * @param data
     */
    public BaseCpuDataBuffer(float[] data) {
        this(data, true);
    }

    public BaseCpuDataBuffer(float[] data, MemoryWorkspace workspace) {
        this(data, true, workspace);
    }

    @Override
    protected void release() {
        if(!released.get()) {
            ptrDataBuffer.closeBuffer();
            released.set(true);
        }
    }

    /**
     * Reallocate the native memory of the buffer
     * @param length the new length of the buffer
     * @return this databuffer
     * */
    @Override
    public DataBuffer reallocate(long length) {
        val oldLength = this.length;
        // Elements both sizes share carry over; every element past them reads as zero.
        val keptBytes = Math.min(oldLength, length) * getElementSize();
        val capacity = length * getElementSize();

        if (isAttached()) {
            val oldPointer = ptrDataBuffer.primaryBuffer();
            // initialize=true zeroes the block, so a grown tail never shows recycled workspace bytes
            val nPtr = getParentWorkspace().alloc(capacity, dataType(), true);
            if (keptBytes > 0 && oldPointer != null && oldPointer.address() != 0)
                Pointer.memcpy(nPtr, oldPointer, keptBytes);
            this.ptrDataBuffer.setPrimaryBuffer(nPtr, length);
            workspaceGenerationId = getParentWorkspace().getGenerationId();
        } else {
            // Native expand copies the old bytes but leaves a grown tail uninitialized, and a shrink keeps
            // the old allocation, so growing back would resurface dropped values. Zero the tail.
            this.ptrDataBuffer.expand(length);

            if (length > oldLength)
                Pointer.memset(new PagedPointer(this.ptrDataBuffer.primaryBuffer(), capacity - keptBytes, keptBytes), 0, capacity - keptBytes);
        }

        this.underlyingLength = length;
        this.length = length;

        // A shrink keeps the primary's address, and actualizePointerAndIndexer() skips an unchanged address,
        // so drop the old views first; the cached addressPointer would otherwise keep naming the old memory.
        this.pointer = null;
        this.addressPointer = null;
        actualizePointerAndIndexer();
        return this;
    }

    @Override
    public void syncToPrimary(){
        ptrDataBuffer.syncToPrimary();
    }

    @Override
    public void syncToSpecial(){
        ptrDataBuffer.syncToSpecial();
    }

    // =========================================================================
    // HybridDataBuffer Implementation
    // =========================================================================

    @Override
    public boolean isHybrid() {
        return true;
    }

    @Override
    public HybridDataBuffer asHybrid() {
        return this;
    }

    @Override
    public DeviceDescriptor getOwnerDevice() {
        if (ownerDevice == null) {
            // CPU buffers are always owned by CPU device
            ownerDevice = DeviceDescriptor.cpu();
        }
        return ownerDevice;
    }

    @Override
    public void setOwnerDevice(DeviceDescriptor device) {
        // CPU buffers can only be owned by CPU
        if (device != null && device.getDeviceType() != DeviceType.CPU) {
            throw new IllegalArgumentException("CPU buffer can only be owned by CPU device, not " + device.getDeviceId());
        }
        this.ownerDevice = device;
    }

    @Override
    public DeviceDescriptor getPinnedDevice() {
        return pinnedDevice;
    }

    @Override
    public void pinTo(DeviceDescriptor device) {
        if (device == null) {
            unpin();
            return;
        }
        // CPU buffers can only be pinned to CPU
        if (device.getDeviceType() != DeviceType.CPU) {
            throw new IllegalArgumentException("CPU buffer can only be pinned to CPU device, not " + device.getDeviceId());
        }
        pinnedDevice = device;
        ownerDevice = device;
    }

    @Override
    public void unpin() {
        pinnedDevice = null;
    }

    @Override
    public boolean isValidOn(DeviceDescriptor device) {
        if (device == null) {
            return false;
        }
        // CPU data is always valid on CPU
        return device.getDeviceType() == DeviceType.CPU;
    }

    @Override
    public void markValidOn(DeviceDescriptor device) {
        // No-op for CPU buffers - data is always valid on CPU
    }

    @Override
    public void markInvalidOn(DeviceDescriptor device) {
        // No-op for CPU buffers - data is always valid on CPU
    }

    @Override
    public void ensureAvailableOn(DeviceDescriptor device) {
        if (device == null) {
            return;
        }
        // CPU data is always available on CPU
        if (device.getDeviceType() != DeviceType.CPU) {
            throw new UnsupportedOperationException(
                    "CPU buffer cannot provide data directly on GPU device " + device.getDeviceId() +
                    ". Use AffinityManager.replicateToDevice() to copy data to GPU.");
        }
    }

    @Override
    public long getDeviceAddress(DeviceDescriptor device) {
        if (device == null || ptrDataBuffer == null) {
            return 0;
        }
        // CPU only supports CPU device addresses
        if (device.getDeviceType() != DeviceType.CPU) {
            throw new UnsupportedOperationException(
                    "CPU buffer cannot provide address for GPU device " + device.getDeviceId());
        }
        Pointer primary = ptrDataBuffer.primaryBuffer();
        return primary != null ? primary.address() : 0;
    }

    @Override
    public MultiBackendWorkspace getMultiBackendWorkspace() {
        return multiBackendWorkspace;
    }

    @Override
    public void attachToWorkspace(MultiBackendWorkspace workspace) {
        this.multiBackendWorkspace = workspace;
    }

    @Override
    public void detachFromWorkspace() {
        this.multiBackendWorkspace = null;
    }

    @Override
    public void allocateOnDevice(DeviceDescriptor device, long requiredSize) {
        // CPU buffers only support CPU allocation
        if (device != null && device.getDeviceType() != DeviceType.CPU) {
            throw new UnsupportedOperationException(
                    "CPU buffer cannot allocate on GPU device " + device.getDeviceId());
        }
        // Standard allocation already happened in constructor
    }

    @Override
    public boolean isHostDirty() {
        return false; // CPU data is always current
    }

    @Override
    public boolean isDeviceDirty() {
        return false; // No device for CPU buffer
    }

    @Override
    public void markHostDirty() {
        // No-op - CPU buffer data is always current
    }

    @Override
    public void markDeviceDirty() {
        // No-op - no device buffer for CPU
    }
}
