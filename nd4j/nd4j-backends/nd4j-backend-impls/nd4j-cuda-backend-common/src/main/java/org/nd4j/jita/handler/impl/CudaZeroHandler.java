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
import org.nd4j.jita.allocator.pointers.cuda.cusolverDnHandle_t;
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
import java.util.concurrent.locks.ReentrantReadWriteLock;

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

    private final List<cublasHandle_t> cublasHandles = new ArrayList<>();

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
            cublasHandles.add(null);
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
            // if we're copying something into host memory, but we're on device - we need to provide exact copy to device as well
            Pointer rDP = new CudaPointer(point.getDevicePointer().address() + dstOffset);

            if (tContext == null)
                tContext = flowController.prepareAction(point);

            var prof = PerformanceTracker.getInstance().helperStartTransaction();

            flowController.commitTransfer(tContext.getSpecialStream());

            if (nativeOps.memcpyAsync(rDP, srcPointer, length, CudaConstants.cudaMemcpyHostToDevice, tContext.getSpecialStream()) == 0)
                throw new IllegalStateException("MemcpyAsync H2D failed: [" + srcPointer.address() + "] -> [" + rDP.address() + "]");

            flowController.commitTransfer(tContext.getSpecialStream());

            PerformanceTracker.getInstance().helperRegisterTransaction(point.getDeviceId(), prof, point.getNumberOfBytes(), MemcpyDirection.HOST_TO_DEVICE);

            flowController.registerAction(tContext, point);
            point.tickDeviceWrite();
            nativeOps.dbTickDeviceWrite(dstBuffer.opaqueBuffer());

            // we optionally copy to host memory
            if (point.getHostPointer() != null) {
                Pointer dP = new CudaPointer((point.getHostPointer().address()) + dstOffset);

                CudaContext context = flowController.prepareAction(point);
                tContext = context;

                prof = PerformanceTracker.getInstance().helperStartTransaction();

                if (nativeOps.memcpyAsync(dP, srcPointer, length, CudaConstants.cudaMemcpyHostToHost, context.getSpecialStream()) == 0)
                    throw new IllegalStateException("MemcpyAsync H2H failed: [" + srcPointer.address() + "] -> [" + dP.address() + "]");

                flowController.commitTransfer(tContext.getSpecialStream());

                PerformanceTracker.getInstance().helperRegisterTransaction(point.getDeviceId(), prof, point.getNumberOfBytes(), MemcpyDirection.HOST_TO_HOST);

                if (point.getAllocationStatus() == AllocationStatus.HOST)
                    flowController.registerAction(context, point);

                point.tickHostWrite();
                nativeOps.dbTickHostWrite(dstBuffer.opaqueBuffer());
            }
        }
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
     * Special memcpy version, addressing shapeInfoDataBuffer copies
     *
     * PLEASE NOTE: Blocking H-&gt;H, Async H-&gt;D
     *
     * @param dstBuffer
     * @param srcPointer
     * @param length
     * @param dstOffset
     */
    @Override
    public void memcpySpecial(DataBuffer dstBuffer, Pointer srcPointer, long length, long dstOffset) {
        CudaContext context = getCudaContext();
        AllocationPoint point = ((BaseCudaDataBuffer) dstBuffer).getAllocationPoint();

        Pointer dP = new CudaPointer((point.getHostPointer().address()) + dstOffset);

        val profH = PerformanceTracker.getInstance().helperStartTransaction();

        if (nativeOps.memcpyAsync(dP, srcPointer, length, CudaConstants.cudaMemcpyHostToHost, context.getOldStream()) == 0)
            throw new ND4JIllegalStateException("memcpyAsync failed");

        PerformanceTracker.getInstance().helperRegisterTransaction(point.getDeviceId(), profH, point.getNumberOfBytes(),MemcpyDirection.HOST_TO_HOST);

        if (point.getAllocationStatus() == AllocationStatus.DEVICE) {
            Pointer rDP = new CudaPointer(point.getDevicePointer().address() + dstOffset);

            val profD = PerformanceTracker.getInstance().helperStartTransaction();

            if (nativeOps.memcpyAsync(rDP, dP, length, CudaConstants.cudaMemcpyHostToDevice, context.getOldStream()) == 0)
                throw new ND4JIllegalStateException("memcpyAsync failed");

            context.syncOldStream();

            PerformanceTracker.getInstance().helperRegisterTransaction(point.getDeviceId(), profD, point.getNumberOfBytes(),MemcpyDirection.HOST_TO_DEVICE);
        }

        context.syncOldStream();

        point.tickDeviceWrite();
        nativeOps.dbTickDeviceWrite(dstBuffer.opaqueBuffer());
    }



    /**
     *  Synchronous version of memcpy.
     *
     *
     * @param dstBuffer
     * @param srcPointer
     * @param length
     * @param dstOffset
     */
    @Override
    public void memcpyBlocking(DataBuffer dstBuffer, Pointer srcPointer, long length, long dstOffset) {
        // internally it's just memcpyAsync + sync
        CudaContext context = getCudaContext();
        memcpyAsync(dstBuffer, srcPointer, length, dstOffset);
        context.syncOldStream();
    }

    /**
     *  Synchronous version of memcpy.
     *
     *
     * @param dstBuffer
     * @param srcBuffer
     */
    @Override
    public void memcpy(DataBuffer dstBuffer, DataBuffer srcBuffer) {
        CudaContext context = getCudaContext();
        val dstPoint = ((BaseCudaDataBuffer) dstBuffer).getAllocationPoint();
        val srcPoint = ((BaseCudaDataBuffer) srcBuffer).getAllocationPoint();

        Pointer dP = null;
        Pointer sP = null;
        MemcpyDirection direction = null;

        val profDH = PerformanceTracker.getInstance().helperStartTransaction();

        // Use minimum of src and dst lengths to avoid writing beyond destination buffer
        long copyLength = Math.min(srcBuffer.length(), dstBuffer.length());
        long copyBytes = copyLength * srcBuffer.getElementSize();

        Nd4j.getExecutioner().push();

        // Check if source and destination are on different devices
        int srcDeviceId = srcPoint.getDeviceId();
        int dstDeviceId = dstPoint.getDeviceId();
        int currentDeviceId = AtomicAllocator.getInstance().getDeviceId();
        boolean crossDevice = srcDeviceId >= 0 && dstDeviceId >= 0 && srcDeviceId != dstDeviceId;
        boolean p2pAvailable = NativeOpsHolder.getInstance().getDeviceNativeOps().isP2PAvailable()
                && CudaEnvironment.getInstance().getConfiguration().isCrossDeviceAccessAllowed();

        if (srcPoint.isActualOnDeviceSide() && (!crossDevice || p2pAvailable)) {
            // Same device or P2P available - direct device-to-device copy
            sP = AtomicAllocator.getInstance().getPointer(srcBuffer, context);
            dP = AtomicAllocator.getInstance().getPointer(dstBuffer, context);

            if (nativeOps.memcpyAsync(dP, sP, copyBytes,
                    CudaConstants.cudaMemcpyDeviceToDevice, context.getOldStream()) == 0) {
                throw new ND4JIllegalStateException("memcpyAsync failed");
            }

            direction = MemcpyDirection.DEVICE_TO_DEVICE;
        } else if (crossDevice && !p2pAvailable) {
            // Cross-device without P2P - relay through host memory.
            // Force sync: the normal isPrimaryActual() check can be stale if
            // the device write happened through a Java-level memcpy that didn't
            // update C++ counters (e.g., prior cross-device copies).
            nativeOps.dbForceSyncToPrimary(srcBuffer.opaqueBuffer());

            sP = srcBuffer.opaqueBuffer().primaryBuffer();
            if (sP == null || sP.isNull()) {
                throw new ND4JIllegalStateException("Source primary buffer is null for cross-device copy");
            }

            dP = AtomicAllocator.getInstance().getPointer(dstBuffer, context);
            if (dP == null || dP.isNull()) {
                throw new ND4JIllegalStateException("Destination device pointer is null for cross-device copy");
            }

            if (nativeOps.memcpySync(dP, sP, copyBytes,
                    CudaConstants.cudaMemcpyHostToDevice, null) == 0) {
                throw new ND4JIllegalStateException("memcpySync H2D failed for cross-device copy");
            }

            direction = MemcpyDirection.HOST_TO_DEVICE;
        } else {
            // Source is on host - host to device copy
            sP = AtomicAllocator.getInstance().getHostPointer(srcBuffer);
            dP = AtomicAllocator.getInstance().getPointer(dstBuffer, context);

            if (nativeOps.memcpyAsync(dP, sP, copyBytes,
                    CudaConstants.cudaMemcpyHostToDevice, context.getOldStream()) == 0) {
                throw new ND4JIllegalStateException("memcpyAsync failed");
            }

            direction = MemcpyDirection.HOST_TO_DEVICE;
        }

        // Update BOTH Java-level and C++ DataBuffer counters.
        // Without dbTickDeviceWrite, the C++ counter system doesn't know about
        // the write, so syncToPrimary sees stale counters and skips D2H.
        dstPoint.tickDeviceWrite();
        nativeOps.dbTickDeviceWrite(dstBuffer.opaqueBuffer());

        // it has to be blocking call
        context.syncOldStream();

        PerformanceTracker.getInstance().helperRegisterTransaction(srcPoint.getDeviceId(), profDH / 2, dstPoint.getNumberOfBytes(), direction);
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

        // if that's device state, we probably might want to update device memory state
        if (dstPoint.getAllocationStatus() == AllocationStatus.DEVICE) {
            if (!dstPoint.isActualOnDeviceSide()) {
                //relocate(AllocationStatus.HOST, AllocationStatus.DEVICE, dstPoint, dstPoint.getShape(), context);
                throw new UnsupportedOperationException("Pew-pew");
            }
        }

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

        cudaBuffer.ensureAvailableOn(DeviceDescriptor.cuda(deviceId));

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

    //
    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();

    // Lock for thread-safe access to CUDA context operations
    private final Object contextLock = new Object();

    protected cublasHandle_t getCudaCublasHandle(OpaqueLaunchContext lc) {
        val deviceId = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        try {
            lock.writeLock().lock();

            // ALWAYS re-fetch the handle from C++ native rather than returning the cached pointer.
            //
            // Root of CrossDeviceTransferTest SIGSEGV in cublasSetStream_v2:
            // CublasHelper::handle() (cublasHelper.cu) is thread-local: on a device switch it
            // calls cublasDestroy_v2(*tl_handle) then creates a new handle at a new address and
            // updates tl_handle.  The Java cublasHandles List caches the OLD raw pointer obtained
            // before the device switch.  When the thread returns to the original device, Java's
            // cached pointer now points to freed C++ memory; passing it to cublasSetStream_v2
            // dereferences freed memory → SIGSEGV.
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
            cublasHandle_t handle = cublasHandles.get(deviceId);
            if (handle == null || handle.isNull() || handle.address() != nativeHandle.address()) {
                // The native address changes after a real device/context switch; replace
                // the wrapper only then. Same-device calls re-fetch for safety but reuse
                // the existing Java object instead of allocating one per operation.
                handle = new cublasHandle_t(nativeHandle);
                cublasHandles.set(deviceId, handle);
                countCublasHandleWrapperCreation(deviceId);
            }

            if (handle.isNull()) {
                throw new ND4JIllegalStateException("Cached cuBLAS handle became invalid for device " + deviceId +
                    ". This may indicate CUDA context corruption.");
            }
            return handle;
        } finally {
            lock.writeLock().unlock();
        }
    }

    /**
     * Return the optional cuSolver handle exposed by the native backend.
     *
     * ZLUDA intentionally returns no handle because it does not implement the
     * cuSolver ABI. Ordinary array/context setup must remain usable; an actual
     * LAPACK operation will fail through CudaContext#getSolverHandle() with the
     * existing explicit unsupported-handle error.
     */
    private cusolverDnHandle_t getCudaSolverHandle(OpaqueLaunchContext lc) {
        Pointer nativeHandle = nativeOps.lcSolverHandle(lc);
        if (nativeHandle == null || nativeHandle.isNull()) {
            return null;
        }
        nativeHandle.retainReference();
        return new cusolverDnHandle_t(nativeHandle);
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
        // IMPORTANT: retainReference() prevents JavaCPP's NativeDeallocator from freeing
        // the static singleton returned by defaultLaunchContext()
        val lc = nativeOps.defaultLaunchContext();
        lc.retainReference();

        // IMPORTANT: All pointers from launch context point to CUDA-allocated memory (cudaMalloc/cudaHostAlloc).
        // We MUST call retainReference() to prevent JavaCPP's NativeDeallocator from calling free()
        // on this memory, which would corrupt the heap since it wasn't allocated with malloc().
        var ctx = CudaContext.builder()
                .bufferScalar(nativeOps.lcScalarPointer(lc).retainReference())
                .bufferReduction(nativeOps.lcReductionPointer(lc).retainReference())
                .bufferAllocation(nativeOps.lcAllocationPointer(lc).retainReference())
                .bufferSpecial(nativeOps.lcScalarPointer(lc).retainReference())
                .oldStream(new cudaStream_t(nativeOps.lcExecutionStream(lc).retainReference()))
                .specialStream(new cudaStream_t(nativeOps.lcCopyStream(lc).retainReference()))
                .cublasHandle(getCudaCublasHandle(lc))
                .solverHandle(getCudaSolverHandle(lc))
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
                // IMPORTANT: retainReference() prevents JavaCPP's NativeDeallocator from freeing
                // the static singleton returned by defaultLaunchContext()
                val lc = nativeOps.defaultLaunchContext();
                lc.retainReference();
                if (lc == null) {
                    throw new IllegalStateException("Failed to obtain CUDA LaunchContext for device " + deviceId);
                }

                // IMPORTANT: retainReference() prevents JavaCPP from freeing CUDA-allocated memory
                Pointer execStream = nativeOps.lcExecutionStream(lc).retainReference();
                Pointer copyStream = nativeOps.lcCopyStream(lc).retainReference();
                cusolverDnHandle_t solverHandle = getCudaSolverHandle(lc);

                // Validate streams
                if (execStream == null || execStream.isNull()) {
                    throw new ND4JIllegalStateException("CUDA execution stream is null for device " + deviceId);
                }
                if (copyStream == null || copyStream.isNull()) {
                    throw new ND4JIllegalStateException("CUDA copy stream is null for device " + deviceId);
                }

                if (cachedCtx == null) {
                    // Create new context - retainReference() prevents JavaCPP from freeing CUDA memory
                    cachedCtx = CudaContext.builder()
                            .bufferScalar(nativeOps.lcScalarPointer(lc).retainReference())
                            .bufferReduction(nativeOps.lcReductionPointer(lc).retainReference())
                            .bufferAllocation(nativeOps.lcAllocationPointer(lc).retainReference())
                            .bufferSpecial(nativeOps.lcScalarPointer(lc).retainReference())
                            .oldStream(new cudaStream_t(execStream))
                            .specialStream(new cudaStream_t(copyStream))
                            .cublasHandle(getCudaCublasHandleForDevice(lc, deviceId))
                            .solverHandle(solverHandle)
                            .deviceId(deviceId)
                            .build();
                    deviceContexts.set(deviceId, cachedCtx);
                } else {
                    // Refresh existing context's streams - retainReference() prevents JavaCPP from freeing CUDA memory
                    cachedCtx.setOldStream(new cudaStream_t(execStream));
                    cachedCtx.setSpecialStream(new cudaStream_t(copyStream));
                    cachedCtx.setBufferScalar(nativeOps.lcScalarPointer(lc).retainReference());
                    cachedCtx.setBufferReduction(nativeOps.lcReductionPointer(lc).retainReference());
                    cachedCtx.setBufferAllocation(nativeOps.lcAllocationPointer(lc).retainReference());
                }

                return cachedCtx;
            } finally {
                // Always switch back to the original device
                nativeOps.setDevice(savedDevice);
            }
        }
    }

    /**
     * Get cuBLAS handle for a specific device (used by getCudaContextForDevice)
     */
    protected cublasHandle_t getCudaCublasHandleForDevice(OpaqueLaunchContext lc, int deviceId) {
        try {
            lock.writeLock().lock();

            if (cublasHandles.get(deviceId) == null) {
                Pointer nativeHandle = nativeOps.lcBlasHandle(lc);
                if (nativeHandle == null || nativeHandle.isNull()) {
                    throw new ND4JIllegalStateException("cuBLAS handle is null for device " + deviceId);
                }
                cublasHandles.set(deviceId, new cublasHandle_t(nativeHandle));
                countCublasHandleWrapperCreation(deviceId);
            }

            return cublasHandles.get(deviceId);
        } finally {
            lock.writeLock().unlock();
        }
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

        // Invalidate the cached cuBLAS handle for the current device.
        //
        // CublasHelper::handle() (cublasHelper.cu) stores a thread_local cublasHandle_t*.
        // On a device switch it destroys the old handle and creates a new one, so the raw
        // pointer that Java has cached in cublasHandles becomes a dangling pointer to freed
        // C++ memory.  Clearing it here forces getCudaCublasHandle() to re-fetch the current
        // (valid) handle from C++ on the next cuBLAS operation instead of passing the stale
        // pointer to cublasSetStream_v2, which would SIGSEGV.
        //
        // getCudaCublasHandle() already performs an unconditional re-fetch, but clearing here
        // also protects code paths that read cublasHandles directly (e.g. getCudaCublasHandleForDevice).
        try {
            lock.writeLock().lock();
            int deviceId = Nd4j.getAffinityManager().getDeviceForCurrentThread();
            if (deviceId >= 0 && deviceId < cublasHandles.size()) {
                cublasHandles.set(deviceId, null);
            }
        } finally {
            lock.writeLock().unlock();
        }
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
