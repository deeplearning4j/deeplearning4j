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

package org.nd4j.jita.handler.impl;

import lombok.NonNull;
import lombok.val;
import org.apache.commons.lang3.RandomUtils;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.PointerPointer;
import org.nd4j.common.base.Preconditions;
import org.nd4j.jita.allocator.Allocator;
import org.nd4j.jita.allocator.concurrency.DeviceAllocationsTracker;
import org.nd4j.jita.allocator.enums.AllocationStatus;
import org.nd4j.jita.allocator.enums.CudaConstants;
import org.nd4j.jita.allocator.impl.AllocationPoint;
import org.nd4j.jita.allocator.impl.AllocationShape;
import org.nd4j.jita.allocator.impl.AtomicAllocator;
import org.nd4j.jita.allocator.pointers.CudaPointer;
import org.nd4j.jita.allocator.pointers.PointersPair;
import org.nd4j.jita.allocator.pointers.cuda.cublasHandle_t;
import org.nd4j.jita.allocator.pointers.cuda.cudaStream_t;
import org.nd4j.jita.conf.Configuration;
import org.nd4j.jita.conf.CudaEnvironment;
import org.nd4j.jita.flow.FlowController;
import org.nd4j.jita.flow.impl.GridFlowController;
import org.nd4j.jita.handler.MemoryHandler;
import org.nd4j.jita.memory.MemoryProvider;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.MemcpyDirection;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.performance.PerformanceTracker;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.jcublas.buffer.BaseCudaDataBuffer;
import org.nd4j.linalg.jcublas.context.CudaContext;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.OpaqueLaunchContext;
import org.nd4j.shade.guava.collect.HashBasedTable;
import org.nd4j.shade.guava.collect.Table;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * This Mover implementation uses following techs:
 * 1. Unified Memory Architecture
 * 2. Zero-Copy Pinned Memory (if available)
 * 3. Pageable memory (if zero-copy pinned memory isn't supported by device)
 *
 *
 * @author raver119@gmail.com
 */
public class CudaZeroHandler implements MemoryHandler {
    private static Configuration configuration = CudaEnvironment.getInstance().getConfiguration();

    private static Logger log = LoggerFactory.getLogger(CudaZeroHandler.class);

    // simple counter to track allocated host-memory
    protected final AtomicLong zeroUseCounter = new AtomicLong(0);

    // another simple counter, to track allocated device memory on per-thread per-device basis
    protected volatile DeviceAllocationsTracker deviceMemoryTracker;



    private final FlowController flowController;

    private final AllocationStatus INITIAL_LOCATION;

    // Thread/device/native-address-keyed cuBLAS wrapper cache (never a device-global list): cuBLAS
    // handles are themselves thread-local in native code (CublasHelper::handle()), so a cache keyed
    // only by device would let two threads sharing a device clobber each other's Java wrapper.
    private final transient ThreadLocal<cublasHandle_t> tlCublasHandle = new ThreadLocal<>();
    private final transient ThreadLocal<Integer> tlCublasHandleDeviceId = new ThreadLocal<>();
    private final transient ThreadLocal<Long> tlCublasHandleAddress = new ThreadLocal<>();

    // Per-device count of cublasHandle_t wrappers created (see getBlasHandleWrapperCreations).
    private final Map<Integer, AtomicLong> cublasHandleWrapperCreations = new ConcurrentHashMap<>();


    // Per-device context cache - each device has its own streams that must be used for operations on that device
    private final List<CudaContext> deviceContexts = new ArrayList<>();
    private final Object deviceContextLock = new Object();

    private final transient ThreadLocal<CudaContext> tlContext = new ThreadLocal<>();
    // Track which device the thread-local context was created for
    private final transient ThreadLocal<Integer> tlContextDeviceId = new ThreadLocal<>();

    /*
    table for Thread, Device, Object allocations of device memory. Objects should be used to grab Allocation point from allocationsMap
    */
    // TODO: proper thread-safe implementation would be nice to have here :(
    // FIXME: CopyOnWriteArrayList is BAD here. Really BAD. B A D.
    // Table thread safety is guaranteed by reentrant read/write locks :(
    //private Table<Long, Integer, ConcurrentHashMap<Long, Long>> deviceAllocations = HashBasedTable.create();
    //private final Map<Integer, ConcurrentHashMap<Long, Long>> deviceAllocations = new ConcurrentHashMap<>();
    private final List<ConcurrentHashMap<Long, Long>> deviceAllocations = new ArrayList<>();

    /*
        map for Thread, Object allocations in zero memory.
    */
    // CopyOnWriteArrayList performance to be investigated in this use case
    // Map thread safety is guaranteed by exclusive writeLock in getDeviceId() method, because we can't use putIfAbsent on j7
    // FIXME: at j7 -> j8 transition, this one could be changed to ConcurrentHashMap
    private final Map<Long, ConcurrentHashMap<Long, Long>> zeroAllocations = new ConcurrentHashMap<>();


    private AtomicLong zeroCounter = new AtomicLong(0);

    protected NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();

    public CudaZeroHandler() {

        configuration.setInitialized();

        this.INITIAL_LOCATION = configuration.getFirstMemory();

        switch (configuration.getExecutionModel()) {
            case SEQUENTIAL: {
                this.flowController = new GridFlowController();
            }
            break;
            default:
                throw new RuntimeException("Unknown ExecutionModel: [" + configuration.getExecutionModel() + "]");
        }

        int numDevices = NativeOpsHolder.getInstance().getDeviceNativeOps().getAvailableDevices();
        for (int i = 0; i < numDevices; i++) {
            deviceAllocations.add(new ConcurrentHashMap<Long, Long>());
            deviceContexts.add(null);  // Will be lazily initialized when needed
        }

        if (NativeOpsHolder.getInstance().getDeviceNativeOps().getDeviceMajor(0) < 3) {
            throw new ND4JIllegalStateException("CUDA backend requires compute capatibility of 3.0 and above to run.");
        }
    }

    /**
     * This method gets called from Allocator, during Allocator/MemoryHandler initialization
     *
     * @param configuration
     * @param allocator
     */
    @Override
    public void init(@NonNull Configuration configuration, @NonNull Allocator allocator) {
        this.configuration = configuration;

        this.deviceMemoryTracker = new DeviceAllocationsTracker(this.configuration);
        this.flowController.init(allocator);
    }


    /**
     * Allocate specified memory chunk on specified device/host
     *
     * @param targetMode valid arguments are DEVICE, ZERO
     * @param shape
     * @return
     */
    @Override
    public PointersPair alloc(AllocationStatus targetMode, AllocationPoint point, AllocationShape shape,
                              boolean initialize) {

        throw new UnsupportedOperationException();
    }

    /**
     * This method checks if specified device has free memory
     *
     * @param deviceId
     * @param requiredMemory
     * @return
     */
    @Override
    public boolean pingDeviceForFreeMemory(Integer deviceId, long requiredMemory) {
        return true;
    }

    /**
     * Copies specific chunk of memory from one storage to another
     *
     * Possible directions:  HOST -&gt; DEVICE, DEVICE -&gt; HOST
     *
     * @param currentStatus
     * @param targetStatus
     * @param point
     */
    @Override
    public void relocate(AllocationStatus currentStatus, AllocationStatus targetStatus, AllocationPoint point,
                         AllocationShape shape, CudaContext context) {

    }

    /**
     * Copies memory from device to host, if needed.
     * Device copy is preserved as is.
     *
     * @param point
     */
    @Override
    @Deprecated
    public void copyback(AllocationPoint point, AllocationShape shape) {
        /*
            Technically that's just a case for relocate, with source as point.getAllocationStatus() and target HOST
         */
        //   log.info("copyback() called on shape: " + point.getShape());
        //  relocate(point.getAllocationStatus(), AllocationStatus.HOST, point, shape);
        throw new UnsupportedOperationException("Deprecated call");
    }

    /**
     * Copies memory from host buffer to device.
     * Host copy is preserved as is.
     *
     * @param point
     */
    @Override
    @Deprecated
    public void copyforward(AllocationPoint point, AllocationShape shape) {
        throw new UnsupportedOperationException("Deprecated call");
    }

    /**
     * Copies memory from device to zero-copy memory
     *
     * @param point
     * @param shape
     */
    @Override
    @Deprecated
    public void fallback(AllocationPoint point, AllocationShape shape) {
        throw new IllegalStateException("Can't fallback from [" + point.getAllocationStatus() + "]");
    }

    /**
     * This method frees memory chunk specified by pointer and location
     *
     * @param point Pointer
     */
    @Override
    public void free(AllocationPoint point, AllocationStatus target) {

    }

    /**
     * This method returns initial allocation location. So, it can be HOST, or DEVICE if environment allows that.
     *
     * @return
     */
    @Override
    public AllocationStatus getInitialLocation() {
        return INITIAL_LOCATION;
    }

    /**
     * This method initializes specific device for current thread
     *
     * @param threadId
     * @param deviceId
     */
    @Override
    public void initializeDevice(Long threadId, Integer deviceId) {
    }

    /**
     * Asynchronous version of memcpy
     *
     * PLEASE NOTE: This is device-dependent method, if it's not supported in your environment, blocking call will be used instead.
     *
     * @param dstBuffer
     * @param srcPointer
     * @param length
     * @param dstOffset
     */
    @Override
    public void memcpyAsync(DataBuffer dstBuffer, Pointer srcPointer, long length, long dstOffset) {
        if (length < 1)
            return;

        Preconditions.checkArgument(length <= (dstBuffer.length() * Nd4j.sizeOfDataType(dstBuffer.dataType())), "Length requested is bigger than target DataBuffer length");

        val point = ((BaseCudaDataBuffer) dstBuffer).getAllocationPoint();
        CudaContext tContext = null;

        if (dstBuffer.isConstant()) {
            Pointer dstPointer = new CudaPointer(point.getHostPointer().address() + dstOffset, 0L);
            Pointer srcPointerJ = new CudaPointer(srcPointer, length);

            val profD = PerformanceTracker.getInstance().helperStartTransaction();
            Pointer.memcpy(dstPointer, srcPointerJ, length);
            PerformanceTracker.getInstance().helperRegisterTransaction(point.getDeviceId(), profD, point.getNumberOfBytes(), MemcpyDirection.HOST_TO_HOST);

            point.tickHostRead();
        } else {
            hostWrite(dstBuffer, srcPointer, length, dstOffset);
        }
    }

    /**
     * Writes {@code length} bytes from a host pointer into the buffer at byte offset {@code dstOffset}, on the tick
     * lifecycle (BaseCudaDataBuffer#copyDataFromSrc): the host copy takes the bytes and is ticked as the newest; the
     * buffer's next device consumer uploads it on its own stream. Nothing is copied to the device or waited for here.
     */
    private void hostWrite(DataBuffer dstBuffer, Pointer srcPointer, long length, long dstOffset) {
        long elementSize = dstBuffer.getElementSize();
        Preconditions.checkArgument(length % elementSize == 0 && dstOffset % elementSize == 0,
                "Host write of %s bytes at byte offset %s is not a whole number of %s-byte elements",
                length, dstOffset, elementSize);
        ((BaseCudaDataBuffer) dstBuffer).copyDataFromSrc(srcPointer, length / elementSize, 0, dstOffset / elementSize);
    }

    @Override
    public void memcpyDevice(DataBuffer dstBuffer, Pointer srcPointer, long length, long dstOffset,
                             CudaContext context) {
        AllocationPoint point = ((BaseCudaDataBuffer) dstBuffer).getAllocationPoint();

        Pointer dP = new CudaPointer((point.getDevicePointer().address()) + dstOffset);

        if (nativeOps.memcpyAsync(dP, srcPointer, length, CudaConstants.cudaMemcpyDeviceToDevice, context.getOldStream()) == 0)
            throw new ND4JIllegalStateException("memcpyAsync failed");

        point.tickDeviceWrite();
        nativeOps.dbTickDeviceWrite(dstBuffer.opaqueBuffer());
    }

    /**
     * Host-pointer copy into a buffer (shape-info copies among others): a host write on the tick lifecycle, see
     * {@link #hostWrite}. The device copy is uploaded by the buffer's next device consumer, on its stream.
     */
    @Override
    public void memcpySpecial(DataBuffer dstBuffer, Pointer srcPointer, long length, long dstOffset) {
        if (length < 1)
            return;
        hostWrite(dstBuffer, srcPointer, length, dstOffset);
    }

    /**
     * Host-pointer copy into a buffer. The source bytes are copied into the host copy before this returns, so the
     * caller may reuse its source at once; the device side follows the tick lifecycle like {@link #memcpyAsync}.
     * Nothing waits on a stream.
     */
    @Override
    public void memcpyBlocking(DataBuffer dstBuffer, Pointer srcPointer, long length, long dstOffset) {
        memcpyAsync(dstBuffer, srcPointer, length, dstOffset);
    }

    /**
     * Buffer-to-buffer copy on the tick lifecycle: DataBuffer::copyBufferFrom reads whichever side of the source
     * is current, routes a copy between devices (peer or not) forked from and joined back to this thread's
     * stream, records the copy under capture, and ticks the destination's device write. Nothing waits on the host;
     * a host read of the destination syncs it through its own counters.
     *
     * @param dstBuffer destination
     * @param srcBuffer source; the shorter of the two lengths is copied
     */
    @Override
    public void memcpy(DataBuffer dstBuffer, DataBuffer srcBuffer) {
        long copyLength = Math.min(srcBuffer.length(), dstBuffer.length());
        long copyBytes = copyLength * srcBuffer.getElementSize();
        if (copyBytes == 0)
            return;
        // dbCopyBufferFrom throws (no error-context path): a failure surfaces as the binding's exception
        nativeOps.dbCopyBufferFrom(dstBuffer.opaqueBuffer(), srcBuffer.opaqueBuffer(), copyBytes, 0, 0);
    }

    /**
     * PLEASE NOTE: Specific implementation, on systems without special devices can return HostPointer here
     *
     * @param buffer
     * @return
     */
    @Override
    public Pointer getDevicePointer(DataBuffer buffer, CudaContext context) {
        // TODO: It would be awesome to get rid of typecasting here
        AllocationPoint dstPoint = ((BaseCudaDataBuffer) buffer).getAllocationPoint();

        // The caller hands this pointer to device work on this thread's stream: the tick lifecycle's prepare step.
        // A host write newer than the device copy is uploaded here, ahead of that work on the same stream; a no-op
        // when the device copy is current.
        if (!buffer.wasClosed())
            nativeOps.dbSyncToSpecial(buffer.opaqueBuffer());

        if (dstPoint.getDevicePointer() == null)
            return null;


        // return pointer. length is specified for constructor compatibility purposes. Offset is accounted at C++ side
        val p = new CudaPointer(dstPoint.getDevicePointer(), buffer.length(), 0);

        switch (buffer.dataType()) {
            case DOUBLE:
                return p.asDoublePointer();
            case FLOAT:
                return p.asFloatPointer();
            case UINT32:
            case INT:
                return p.asIntPointer();
            case SHORT:
            case UINT16:
            case HALF:
            case BFLOAT16:
                return p.asShortPointer();
            case UINT64:
            case LONG:
                return p.asLongPointer();
            case UTF8:
            case UBYTE:
            case BYTE:
                return p.asBytePointer();
            case BOOL:
                return p.asBooleanPointer();
            default:
                return p;
        }
    }

    /**
     * PLEASE NOTE: This method always returns pointer within OS memory space
     *
     * @param buffer
     * @return
     */
    @Override
    public Pointer getHostPointer(DataBuffer buffer) {
        AllocationPoint dstPoint = ((BaseCudaDataBuffer) buffer).getAllocationPoint();

        // return pointer with offset if needed. length is specified for constructor compatibility purposes
        if (dstPoint.getHostPointer() == null) {
            return null;
        }

        synchronizeThreadDevice(Thread.currentThread().getId(), dstPoint.getDeviceId(), dstPoint);

        CudaPointer p = new CudaPointer(dstPoint.getHostPointer(), buffer.length(), 0);

        switch (buffer.dataType()) {
            case DOUBLE:
                return p.asDoublePointer();
            case FLOAT:
                return p.asFloatPointer();
            case UINT32:
            case INT:
                return p.asIntPointer();
            case SHORT:
            case UINT16:
            case BFLOAT16:
            case HALF:
                return p.asShortPointer();
            case UINT64:
            case LONG:
                return p.asLongPointer();
            default:
                return p;
        }
    }

    @Override
    public synchronized void relocateObject(DataBuffer buffer) {
        AllocationPoint dstPoint = AtomicAllocator.getInstance().getAllocationPoint(buffer);

        // we don't relocate non-DEVICE buffers (i.e HOST or CONSTANT)
        if (dstPoint.getAllocationStatus() != AllocationStatus.DEVICE)
            return;

        if (buffer.isConstant()) {
            throw new RuntimeException("Can't relocateObject() for constant buffer");
        }

        int deviceId = getDeviceId();

        if (dstPoint.getDeviceId() >= 0 && dstPoint.getDeviceId() == deviceId ) {
            return;
        }

        flowController.waitTillReleased(dstPoint);

        BaseCudaDataBuffer cudaBuffer = (BaseCudaDataBuffer) buffer;
        if (dstPoint.isActualOnDeviceSide() && dstPoint.getHostPointer() != null && !dstPoint.isActualOnHostSide()) {
            AtomicAllocator.getInstance().synchronizeHostData(buffer);
        }

        cudaBuffer.ensureAvailableOn(Nd4j.getAffinityManager().getDeviceDescriptor(deviceId));

        if (dstPoint.getDevicePointer() == null || dstPoint.getDevicePointer().isNull()) {
            throw new ND4JIllegalStateException("Buffer relocation failed: device pointer is null");
        }

        dstPoint.tickDeviceRead();
    }

    /**
     * This method moves specific object from zero-copy memory to device memory
     *
     * PLEASE NOTE:  DO NOT EVER USE THIS METHOD MANUALLY, UNLESS YOU 100% HAVE TO
     *
     * @return
     */
    @Override
    public boolean promoteObject(DataBuffer buffer) {
        AllocationPoint dstPoint = AtomicAllocator.getInstance().getAllocationPoint(buffer);

        if (1 > 0)
            throw new UnsupportedOperationException("Pew-pew");

        if (dstPoint.getAllocationStatus() != AllocationStatus.HOST)
            return false;

        if (configuration.getMemoryModel() == Configuration.MemoryModel.DELAYED
                && dstPoint.getAllocationStatus() == AllocationStatus.HOST) {
            // if we have constant buffer (aka shapeInfo or other constant stuff)
            PointersPair pair = null;
            if (pair != null) {
                Integer deviceId = getDeviceId();
                deviceAllocations.get(deviceId).put(dstPoint.getObjectId(), dstPoint.getObjectId());

                zeroAllocations.get(dstPoint.getBucketId()).remove(dstPoint.getObjectId());


                dstPoint.tickHostWrite();
            } else
                throw new RuntimeException("PewPew");


        }

        return true;
    }

    /**
     * This method returns total amount of memory allocated within system
     *
     * @return
     */
    @Override
    public Table getAllocationStatistics() {
        Table<AllocationStatus, Integer, Long> table = HashBasedTable.create();
        table.put(AllocationStatus.HOST, 0, zeroUseCounter.get());
        for (Integer deviceId : configuration.getAvailableDevices()) {
            table.put(AllocationStatus.DEVICE, deviceId, getAllocatedDeviceMemory(deviceId));
        }
        return table;
    }

    /**
     * This method returns total amount of memory allocated at specified device
     *
     * @param device
     * @return
     */
    @Override
    public long getAllocatedDeviceMemory(Integer device) {
        return deviceMemoryTracker.getAllocatedSize(device);
    }

    /**
     * This method returns total amount of host memory allocated within this MemoryHandler
     *
     * @return
     */
    @Override
    public long getAllocatedHostMemory() {
        return zeroUseCounter.get();
    }

    /**
     * This method returns total number of object allocated on specified device
     *
     * @param deviceId
     * @return
     */
    @Override
    public long getAllocatedDeviceObjects(Integer deviceId) {
        return deviceAllocations.get(deviceId).size();
    }

    /**
     * This method returns number of allocated objects within specific bucket
     *
     * @param bucketId
     * @return
     */
    @Override
    public long getAllocatedHostObjects(Long bucketId) {
        if (zeroAllocations.containsKey(bucketId))
            return zeroAllocations.get(bucketId).size();
        else
            return 0L;
    }

    /**
     * This method returns total number of allocated objects in host memory
     * @return
     */
    @Override
    public long getAllocatedHostObjects() {
        AtomicLong counter = new AtomicLong(0);
        for (Long threadId : zeroAllocations.keySet()) {
            counter.addAndGet(zeroAllocations.get(threadId).size());
        }
        return counter.get();
    }

    /**
     * This method returns set of allocation tracking IDs for specific device
     *
     * @param deviceId
     * @return
     */
    @Override
    public Set<Long> getDeviceTrackingPoints(Integer deviceId) {
        return deviceAllocations.get(deviceId).keySet();
    }

    /**
     * This method returns sets of allocation tracking IDs for specific bucket
     *
     * @param bucketId
     * @return
     */
    @Override
    public Set<Long> getHostTrackingPoints(Long bucketId) {
        if (!zeroAllocations.containsKey(bucketId)) {
            return new HashSet<>();
        }
        return zeroAllocations.get(bucketId).keySet();
    }


    /**
     * This method explicitly removes object from device memory.
     *
     * @param threadId
     * @param objectId
     * @param copyback  if TRUE, corresponding memory block on JVM side will be updated, if FALSE - memory will be just discarded
     */
    @Override
    public void purgeDeviceObject(Long threadId, Integer deviceId, Long objectId, AllocationPoint point,
                                  boolean copyback) {
        if (point.getAllocationStatus() != AllocationStatus.DEVICE)
            return;

        flowController.waitTillReleased(point);

        free(point, AllocationStatus.DEVICE);

        if (!deviceAllocations.get(deviceId).containsKey(objectId))
            throw new IllegalStateException("Can't happen ever");

        forget(point, AllocationStatus.DEVICE);

        if (deviceAllocations.get(deviceId).containsKey(objectId))
            throw new IllegalStateException("Can't happen ever");

        //deviceMemoryTracker.subFromAllocation(threadId, deviceId, AllocationUtils.getRequiredMemory(point.getShape()));

        point.setAllocationStatus(AllocationStatus.HOST);

        //environment.trackAllocatedMemory(deviceId, AllocationUtils.getRequiredMemory(point.getShape()));
    }

    /**
     * This method explicitly removes object from zero-copy memory.
     *
     * @param bucketId
     * @param objectId
     * @param copyback  if TRUE, corresponding memory block on JVM side will be updated, if FALSE - memory will be just discarded
     */
    @Override
    public void purgeZeroObject(Long bucketId, Long objectId, AllocationPoint point, boolean copyback) {
        if (1 > 0)
            throw new UnsupportedOperationException("Pew-pew");

        forget(point, AllocationStatus.HOST);

        flowController.waitTillReleased(point);

        // we call for caseless deallocation here
        if (point.getHostPointer() != null) {
            free(point, AllocationStatus.HOST);

            //long reqMem = AllocationUtils.getRequiredMemory(point.getShape()) * -1;
            //zeroUseCounter.addAndGet(reqMem);
        }

        point.setAllocationStatus(AllocationStatus.DEALLOCATED);
    }

    @Override
    public void forget(AllocationPoint point, AllocationStatus location) {
        if (location == AllocationStatus.DEVICE) {
            deviceAllocations.get(point.getDeviceId()).remove(point.getObjectId());
        } else if (location == AllocationStatus.HOST) {
            if (point.getHostPointer() != null)
                zeroAllocations.get(point.getBucketId()).remove(point.getObjectId());
        }
    }


    /**
     * This method returns CUDA deviceId for current thread
     *
     * @return
     */
    public Integer getDeviceId() {
        int deviceId = Nd4j.getAffinityManager().getDeviceForCurrentThread();

        return deviceId;
    }

    /** Returns {@link #getDeviceId()} wrapped as a {@link Pointer}. */
    @Override
    public Pointer getDeviceIdPointer() {
        return new CudaPointer(getDeviceId());
    }

    /**
     * This method returns set of available devices
     * @return
     */
    @Override
    public Set<Integer> getAvailableDevices() {
        return new HashSet<>(configuration.getAvailableDevices());
    }

    /**
     * This method returns ExternalContext wrapper (if applicable)
     * @return
     */
    @Override
    public CudaContext getDeviceContext() {
        return getCudaContext();
    }

    protected cublasHandle_t getCudaCublasHandle(OpaqueLaunchContext lc) {
        val deviceId = Nd4j.getAffinityManager().getDeviceForCurrentThread();

        // ALWAYS re-fetch the handle address from C++ native rather than trusting any cached value.
        //
        // Root of CrossDeviceTransferTest SIGSEGV in cublasSetStream_v2:
        // CublasHelper::handle() (cublasHelper.cu) is thread-local: on a device switch it
        // calls cublasDestroy_v2(*tl_handle) then creates a new handle at a new address and
        // updates tl_handle. A device-global Java cache would keep the OLD raw pointer obtained
        // before the device switch, and could also be clobbered by another thread sharing the
        // same device, since the native handle is itself thread-local, not device-local. When
        // the thread returns to the original device, a stale cached pointer would point to freed
        // C++ memory; passing it to cublasSetStream_v2 dereferences freed memory -> SIGSEGV.
        //
        // CublasHelper::handle(deviceId) is itself safe to call on every use:
        //  - If tl_deviceId == deviceId (common case), it returns the existing tl_handle
        //    unchanged — no reallocation, no overhead beyond a comparison.
        //  - If tl_deviceId != deviceId (first call after a device switch), it creates a
        //    fresh handle for the new device — which is exactly what we need.
        // Always re-fetching here means the Java wrapper always reflects the current C++
        // thread-local handle and can never become stale across a device switch.
        Pointer nativeHandle = nativeOps.lcBlasHandle(lc);
        if (nativeHandle == null || nativeHandle.isNull()) {
            throw new ND4JIllegalStateException("cuBLAS handle is null for device " + deviceId +
                ". This may indicate cuBLAS initialization failure.");
        }

        // Keyed per-thread (ThreadLocal) plus device and native address -- never a device-global
        // slot -- so concurrent threads sharing a device never clobber each other's wrapper; no
        // lock is needed because each thread only ever touches its own ThreadLocal slots.
        cublasHandle_t handle = tlCublasHandle.get();
        Integer cachedDeviceId = tlCublasHandleDeviceId.get();
        Long cachedAddress = tlCublasHandleAddress.get();
        if (handle == null || handle.isNull() || !Objects.equals(cachedDeviceId, deviceId)
                || cachedAddress == null || cachedAddress != nativeHandle.address()) {
            // The native address changes after a real device/context switch (or this is the
            // first call on this thread); replace the wrapper only then. Same-device calls
            // re-fetch for safety but reuse the existing Java object instead of allocating one
            // per operation.
            //
            // lcBlasHandle returns the address of the thread's cublasHandle_t storage
            // (CublasHelper::handle(), cublasHelper.cu: `new cublasHandle_t()` + cublasCreate_v2),
            // not the handle itself; cuBLAS calls take the handle stored there. The single-Pointer
            // PointerPointer constructor is JavaCPP's cast, so get(0) reads that stored handle.
            // A storage cell keeps its handle for life (a retired handle moves to another thread
            // with its storage), so the value read here stays valid while the address is unchanged.
            handle = new cublasHandle_t(new PointerPointer(nativeHandle).get(0));
            tlCublasHandle.set(handle);
            tlCublasHandleDeviceId.set(deviceId);
            tlCublasHandleAddress.set(nativeHandle.address());
            countCublasHandleWrapperCreation(deviceId);
        }

        if (handle.isNull()) {
            throw new ND4JIllegalStateException("Cached cuBLAS handle became invalid for device " + deviceId +
                ". This may indicate CUDA context corruption.");
        }
        return handle;
    }


    /**
     * This method returns CudaContext for current thread with FRESH stream pointers.
     *
     * Stream pointers are NOT cached because native code can reinitialize
     * its thread-local ContextBuffers (via release() + initialize()) when detecting
     * device mismatches. If Java caches old pointers while native has new streams,
     * using the stale pointers causes cudaErrorInvalidResourceHandle (error 400).
     *
     * @return CudaContext with fresh stream pointers from native
     */
    public CudaContext getCudaContext() {
        // Get current device from native - this is authoritative
        int currentDeviceId = nativeOps.getDevice();

        // ALWAYS get fresh launch context and stream pointers from native.
        // Native's ContextBuffers can be reinitialized at any time (e.g., when
        // AffinityManager.setCurrentDevice() detects device mismatch), so we
        // must always fetch current stream pointers rather than caching them.
        // The launch context and every pointer read from it are raw pointers into native
        // state (CUDA streams and cudaMalloc'd scratch): Java owns none of them and frees none.
        val lc = nativeOps.defaultLaunchContext();

        var ctx = CudaContext.builder()
                .bufferScalar(nativeOps.lcScalarPointer(lc))
                .bufferReduction(nativeOps.lcReductionPointer(lc))
                .bufferAllocation(nativeOps.lcAllocationPointer(lc))
                .bufferSpecial(nativeOps.lcScalarPointer(lc))
                .oldStream(new cudaStream_t(nativeOps.lcExecutionStream(lc)))
                .specialStream(new cudaStream_t(nativeOps.lcCopyStream(lc)))
                .deviceId(currentDeviceId)
                .build();

        return ctx;
    }

    /**
     * Get a CudaContext for a specific device. This is essential for multi-device operations
     * where we need to use streams from the device where data resides, not the current thread's device.
     *
     * CUDA streams are device-specific - using a stream from device A to operate on device B's memory
     * will result in cudaErrorInvalidResourceHandle (error 400).
     *
     * @param deviceId the target device ID
     * @return CudaContext with streams valid for the specified device
     */
    public CudaContext getCudaContextForDevice(int deviceId) {
        int currentDevice = nativeOps.getDevice();

        // If already on the target device, just return the current context
        if (currentDevice == deviceId) {
            return getCudaContext();
        }

        // Need to get context for a different device
        synchronized (deviceContextLock) {
            // Check if we have a cached context for this device
            CudaContext cachedCtx = deviceContexts.get(deviceId);

            // Context needs refresh - switch to target device, get context, switch back
            int savedDevice = currentDevice;
            try {
                // Switch to target device
                nativeOps.setDevice(deviceId);

                // Get fresh launch context from native for this device
                val lc = nativeOps.defaultLaunchContext();
                if (lc == null) {
                    throw new IllegalStateException("Failed to obtain CUDA LaunchContext for device " + deviceId);
                }

                Pointer execStream = nativeOps.lcExecutionStream(lc);
                Pointer copyStream = nativeOps.lcCopyStream(lc);

                // Validate streams
                if (execStream == null || execStream.isNull()) {
                    throw new ND4JIllegalStateException("CUDA execution stream is null for device " + deviceId);
                }
                if (copyStream == null || copyStream.isNull()) {
                    throw new ND4JIllegalStateException("CUDA copy stream is null for device " + deviceId);
                }

                if (cachedCtx == null) {
                    cachedCtx = CudaContext.builder()
                            .bufferScalar(nativeOps.lcScalarPointer(lc))
                            .bufferReduction(nativeOps.lcReductionPointer(lc))
                            .bufferAllocation(nativeOps.lcAllocationPointer(lc))
                            .bufferSpecial(nativeOps.lcScalarPointer(lc))
                            .oldStream(new cudaStream_t(execStream))
                            .specialStream(new cudaStream_t(copyStream))
                            .deviceId(deviceId)
                            .build();
                    deviceContexts.set(deviceId, cachedCtx);
                } else {
                    // Refresh existing context's streams
                    cachedCtx.setOldStream(new cudaStream_t(execStream));
                    cachedCtx.setSpecialStream(new cudaStream_t(copyStream));
                    cachedCtx.setBufferScalar(nativeOps.lcScalarPointer(lc));
                    cachedCtx.setBufferReduction(nativeOps.lcReductionPointer(lc));
                    cachedCtx.setBufferAllocation(nativeOps.lcAllocationPointer(lc));
                }

                return cachedCtx;
            } finally {
                // Always switch back to the original device
                nativeOps.setDevice(savedDevice);
            }
        }
    }

    // getCudaCublasHandleForDevice (a device-indexed, cross-thread handle cache keyed purely by
    // deviceId) was removed: cuBLAS handles are thread-local in native code, so caching one by
    // device alone -- for use by any calling thread -- could hand a thread a different thread's
    // handle. It had no callers; getCudaCublasHandle(lc) above is the authority for the calling
    // thread's own device.

    @Override
    public cublasHandle_t getCublasHandle() {
        return getCudaCublasHandle(nativeOps.defaultLaunchContext());
    }

    private void countCublasHandleWrapperCreation(int deviceId) {
        cublasHandleWrapperCreations.computeIfAbsent(deviceId, d -> new AtomicLong()).incrementAndGet();
    }

    @Override
    public long getBlasHandleWrapperCreations(int deviceId) {
        AtomicLong count = cublasHandleWrapperCreations.get(deviceId);
        return count == null ? 0L : count.get();
    }


    @Override
    public void resetCachedContext() {
        tlContext.remove();
        tlContextDeviceId.remove();
    }

    /**
     * This method returns if this MemoryHandler instance is device-dependant (i.e. CUDA)
     *
     * @return TRUE if dependant, FALSE otherwise
     */
    @Override
    public boolean isDeviceDependant() {
        // this is always TRUE for current implementation
        return true;
    }

    /**
     * This method causes memory synchronization on host side.
     *  Viable only for Device-dependant MemoryHandlers
     *
     * @param threadId
     * @param deviceId
     * @param point
     */
    @Override
    public void synchronizeThreadDevice(Long threadId, Integer deviceId, AllocationPoint point) {
        // we synchronize only if this AllocationPoint was used within device context, so for multiple consequent syncs only first one will be issued
        flowController.synchronizeToHost(point);
    }

    @Override
    public void registerAction(CudaContext context, INDArray result, INDArray... operands) {
        flowController.registerAction(context, result, operands);
    }

    @Override
    public FlowController getFlowController() {
        return flowController;
    }

    @Override
    public MemoryProvider getMemoryProvider() {
        return null;
    }
}
