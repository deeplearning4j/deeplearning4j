/*
 * ******************************************************************************
 * *
 * * This program and the accompanying materials are made available under the
 * * terms of the Apache License, Version 2.0 which is available at
 * * https://www.apache.org/licenses/LICENSE-2.0.
 * *
 * * SPDX-License-Identifier: Apache-2.0
 * *****************************************************************************
 */
package org.nd4j.linalg.vulkan;

import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.indexer.*;
import org.nd4j.linalg.api.buffer.BaseDataBuffer;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.StringStorage;
import org.nd4j.linalg.api.buffer.HybridDataBuffer;
import org.nd4j.linalg.api.buffer.RneBfloat16Indexer;
import org.nd4j.linalg.api.buffer.RneHalfIndexer;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.Deallocatable;
import org.nd4j.linalg.api.memory.Deallocator;
import org.nd4j.linalg.api.memory.enums.MemoryKind;
import org.nd4j.linalg.api.memory.enums.MirroringPolicy;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.memory.MultiBackendWorkspace;
import org.nd4j.linalg.api.memory.pointers.PagedPointer;
import org.nd4j.linalg.vulkan.bindings.Nd4jVulkan;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.io.DataOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectStreamField;
import java.nio.ByteBuffer;
import java.nio.DoubleBuffer;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.nio.MappedByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Collection;

/**
 * Vulkan-owned dual-plane data buffer.
 *
 * <p>This is the Vulkan counterpart of CUDA's device buffer boundary. The Java
 * object owns the framework-facing datatype and host indexer while
 * {@link OpaqueDataBuffer} owns the native primary/special state machine. Host
 * memory is staging memory; it is not permission to execute an unsupported op
 * on the CPU.</p>
 */
public class VulkanDataBuffer extends BaseDataBuffer implements Deallocatable, HybridDataBuffer {
    // Process-local handles, not stream state. Java deserialization runs no constructor or initializer of this class,
    // so doReadObject re-acquires them (see bindRuntimeHandles).
    private transient VulkanRuntime runtime;
    private transient Nd4jVulkan nativeOps;
    // dbIsPrimaryActual/dbIsSpecialActual are Vulkan-only exports that live on
    // VulkanNativeOps, not the shared NativeOps ABI; obtained once rather than per call.
    private transient VulkanNativeOps vulkanOps;
    private transient VulkanAffinityManager affinityManager;
    private transient long instanceId;

    /**
     * No field of this class is stream state: the handles above are process-local, the owner device is re-derived on
     * demand (getOwnerDevice) and a pin is a runtime placement decision. DeviceDescriptor is not Serializable either.
     * BaseDataBuffer's writeObject/readObject carry the type, length and contents.
     */
    private static final ObjectStreamField[] serialPersistentFields = {};

    {
        bindRuntimeHandles();
    }

    private void bindRuntimeHandles() {
        runtime = VulkanRuntime.getInstance();
        nativeOps = runtime.nativeOps();
        vulkanOps = VulkanNativeOps.of(nativeOps);
        affinityManager = runtime.affinityManager();
        instanceId = runtime.deallocatorService().nextValue();
    }

    private volatile DeviceDescriptor ownerDevice;
    private volatile DeviceDescriptor pinnedDevice;

    public VulkanDataBuffer() {
        this.type = DataType.UNKNOWN;
        this.allocationMode = AllocationMode.MIXED_DATA_TYPES;
    }

    public VulkanDataBuffer(DataType dataType, long length, boolean initialize) {
        init(dataType, length, initialize, null, false);
    }

    public VulkanDataBuffer(DataType dataType, long length, boolean initialize, MemoryWorkspace workspace) {
        init(dataType, length, initialize, workspace, false);
    }

    private VulkanDataBuffer(DataType dataType, long physicalLength, boolean initialize,
                             MemoryWorkspace workspace, boolean rawStringStorage) {
        init(dataType, physicalLength, initialize, workspace, rawStringStorage);
    }

    public VulkanDataBuffer(DataType dataType, Pointer primary, Indexer suppliedIndexer, long length) {
        this(dataType, primary, null, suppliedIndexer, length);
    }

    public VulkanDataBuffer(DataType dataType, Pointer primary, Pointer special,
                            Indexer suppliedIndexer, long length) {
        requireSupportedType(dataType);
        if (length < 0) {
            throw new IllegalArgumentException("Length must be >= 0");
        }
        this.type = dataType;
        initTypeAndSize();
        this.length = length;
        this.underlyingLength = length;
        this.allocationMode = AllocationMode.MIXED_DATA_TYPES;
        MappedByteBuffer mmapBacking = special == null ? OpaqueDataBuffer.currentMmapHostBacking() : null;
        DataType nativeAllocType = isStringType(dataType) ? DataType.INT8 : dataType;
        if (mmapBacking != null) {
            this.ptrDataBuffer = OpaqueDataBuffer.mmapHostDataBuffer(
                    mmapBacking, primary, length, nativeAllocType, false, VulkanRuntime.getInstance().bufferOwner());
        } else {
            this.ptrDataBuffer = OpaqueDataBuffer.externalizedDataBuffer(
                    length, nativeAllocType, primary, special, VulkanRuntime.getInstance().bufferOwner());
        }
        updateDeallocator();
        if (suppliedIndexer != null) {
            this.pointer = primary;
            this.indexer = suppliedIndexer;
        } else {
            bindPrimaryPointer();
        }
        if (special == null || special.isNull()) {
            nativeOps.dbTickHostWrite(ptrDataBuffer);
        }
        // Mirrors BaseCudaDataBuffer's contract: ownerDevice always identifies the
        // owning GPU device, regardless of which side (host/device) was written
        // most recently — EXCEPT for explicit host-only mmap spillover buffers which
        // allocate zero Vulkan VRAM and belong to CPU until lazily migrated.
        this.ownerDevice = mmapBacking != null ? DeviceDescriptor.cpu() : vulkanDevice(targetDevice());
    }

    public VulkanDataBuffer(ByteBuffer source, DataType dataType, long length) {
        this(dataType, length, false, null, isStringType(dataType));
        long bytes = Math.multiplyExact(length, getElementSize());
        if (bytes > 0) {
            ByteBuffer view = source.slice();
            if (view.remaining() < bytes) {
                throw new IllegalArgumentException("ByteBuffer has " + view.remaining()
                        + " bytes but " + bytes + " are required");
            }
            Pointer.memcpy(ptrDataBuffer.primaryBuffer(), new BytePointer(view), bytes);
            hostWritten();
        }
    }

    static VulkanDataBuffer fromStrings(Collection<String> strings, DataType dataType) {
        requireStringType(dataType);
        return fromEncodedStrings(StringStorage.encode(strings, dataType), strings.size(), dataType);
    }

    static VulkanDataBuffer fromEncodedStrings(byte[] data, long numWords) {
        return fromEncodedStrings(data, numWords, DataType.UTF8);
    }

    static VulkanDataBuffer fromEncodedStrings(byte[] data, long numWords, DataType dataType) {
        requireStringType(dataType);
        if (numWords < 0) {
            throw new IllegalArgumentException("Number of strings must be >= 0");
        }
        VulkanDataBuffer buffer = new VulkanDataBuffer(
                dataType, data.length, false, null, true);
        buffer.numWords = numWords;
        if (data.length > 0) {
            new BytePointer(buffer.ptrDataBuffer.primaryBuffer()).put(data);
            buffer.hostWritten();
        }
        return buffer;
    }

    private void init(DataType dataType, long requestedLength, boolean initialize,
                      MemoryWorkspace workspace, boolean rawStringStorage) {
        requireSupportedType(dataType);
        if (requestedLength < 0) {
            throw new IllegalArgumentException("Length must be >= 0");
        }

        this.type = dataType;
        initTypeAndSize();
        this.allocationMode = AllocationMode.MIXED_DATA_TYPES;

        long physicalLength = requestedLength;
        if (isStringType(dataType) && !rawStringStorage) {
            this.numWords = requestedLength;
            physicalLength = Math.multiplyExact(requestedLength + 1L, Long.BYTES);
        }
        this.length = physicalLength;
        this.underlyingLength = physicalLength;

        DataType nativeAllocType = isStringType(dataType) ? DataType.INT8 : dataType;
        if (workspace == null) {
            ptrDataBuffer = OpaqueDataBuffer.allocateDataBuffer(
                    physicalLength, nativeAllocType, true, VulkanRuntime.getInstance().bufferOwner());
            updateDeallocator();
            bindPrimaryPointer();
            boolean hostOnlySpillover = ptrDataBuffer.allocationDevice() != null
                    && ptrDataBuffer.allocationDevice().getDeviceType() == DeviceType.CPU;
            if (hostOnlySpillover) {
                if (initialize && physicalLength > 0) {
                    Pointer.memset(pointer, 0, Math.multiplyExact(physicalLength, getElementSize()));
                    hostWritten();
                }
                ownerDevice = DeviceDescriptor.cpu();
            } else {
                if (initialize && physicalLength > 0) {
                    Pointer.memset(pointer, 0, Math.multiplyExact(physicalLength, getElementSize()));
                    hostWritten();
                    ptrDataBuffer.syncToSpecial();
                } else if (physicalLength > 0) {
                    // Nothing has written either view of a buffer that was only allocated, so the host
                    // view is as current as the device view. Left unrecorded, the first host write
                    // (put, setData, indexer) synchronizes the host view first: a blocking
                    // device-to-host copy of memory that holds no value.
                    nativeOps.dbTickHostRead(ptrDataBuffer);
                }
                ownerDevice = vulkanDevice(targetDevice());
            }
        } else {
            long bytes = Math.multiplyExact(physicalLength, getElementSize());
            boolean hostOnly = workspace.getWorkspaceConfiguration().getPolicyMirroring() == MirroringPolicy.HOST_ONLY;
            if (hostOnly) {
                Pointer primary = workspace.alloc(bytes, MemoryKind.HOST, nativeAllocType, initialize);
                ptrDataBuffer = OpaqueDataBuffer.workspaceDataBuffer(
                        physicalLength, nativeAllocType, primary, null, VulkanRuntime.getInstance().bufferOwner());
                attached = true;
                parentWorkspace = workspace;
                workspaceGenerationId = workspace.getGenerationId();
                bindPrimaryPointer();
                ownerDevice = vulkanDevice(targetDevice());
            } else {
                Pointer special = workspace.alloc(bytes, MemoryKind.DEVICE, nativeAllocType, initialize);
                ptrDataBuffer = OpaqueDataBuffer.workspaceDataBuffer(
                        physicalLength, nativeAllocType, null, special, VulkanRuntime.getInstance().bufferOwner());
                attached = true;
                parentWorkspace = workspace;
                workspaceGenerationId = workspace.getGenerationId();
                this.pointer = null;
                this.indexer = null;
                ownerDevice = vulkanDevice(targetDevice());
            }
        }
    }

    private static void requireSupportedType(DataType dataType) {
        if (dataType == null || dataType == DataType.UNKNOWN) {
            throw new IllegalArgumentException("A concrete DataType is required for a Vulkan buffer");
        }
        if (dataType == DataType.COMPRESSED) {
            throw new UnsupportedOperationException(
                    "Compressed buffers require a codec-owned storage contract");
        }
    }

    private static void requireStringType(DataType dataType) {
        if (!isStringType(dataType)) {
            throw new IllegalArgumentException("Expected UTF8, UTF16, or UTF32, got " + dataType);
        }
    }

    private static boolean isStringType(DataType dataType) {
        return dataType == DataType.UTF8
                || dataType == DataType.UTF16
                || dataType == DataType.UTF32;
    }

    boolean hasVariableLengthStringStorage() {
        return isStringType(type);
    }

    long stringElementCount() {
        if (!hasVariableLengthStringStorage()) {
            throw new IllegalStateException("Buffer is not string storage");
        }
        return numWords;
    }

    private static DeviceDescriptor vulkanDevice(int index) {
        if (index < 0) {
            throw new IllegalArgumentException("Vulkan device index must be non-negative: " + index);
        }
        return DeviceDescriptor.accelerator("vulkan", DeviceType.VULKAN_GPU, index);
    }

    private void checkNativeError(String action) {
        int errorCode = nativeOps.lastErrorCode();
        if (errorCode != 0) {
            String message = nativeOps.lastErrorMessage();
            nativeOps.clearLastError();
            throw new IllegalStateException(
                    "Vulkan native error while " + action + " (" + errorCode + "): " + message);
        }
    }

    private void updateDeallocator() {
        this.deallocationId = ptrDataBuffer != null && ptrDataBuffer.getDeallocator() != null
                ? ptrDataBuffer.getDeallocator().getUniqueId()
                : instanceId;
    }

    @Override
    protected void initTypeAndSize() {
        if (type == null || type == DataType.UNKNOWN) {
            return;
        }
        int width = type.width();
        this.elementSize = (byte) (isStringType(type) ? 1 : (width > 0 ? width : 1));
    }

    private void bindPrimaryPointer() {
        if (length == 0 || ptrDataBuffer == null) {
            this.pointer = null;
            this.indexer = null;
            return;
        }
        Pointer primary = ptrDataBuffer.primaryBuffer();
        if (primary == null || primary.isNull()) {
            nativeOps.dbAllocatePrimaryBuffer(ptrDataBuffer);
            primary = ptrDataBuffer.primaryBuffer();
        }
        PagedPointer typed = new PagedPointer(primary, length);
        switch (type) {
            case DOUBLE:
                pointer = typed.asDoublePointer();
                indexer = DoubleIndexer.create((DoublePointer) pointer);
                break;
            case FLOAT:
                pointer = typed.asFloatPointer();
                indexer = FloatIndexer.create((FloatPointer) pointer);
                break;
            case HALF:
                pointer = typed.asShortPointer();
                indexer = new RneHalfIndexer((ShortPointer) pointer);
                break;
            case BFLOAT16:
                pointer = typed.asShortPointer();
                indexer = new RneBfloat16Indexer((ShortPointer) pointer);
                break;
            case LONG:
                pointer = typed.asLongPointer();
                indexer = LongIndexer.create((LongPointer) pointer);
                break;
            case UINT64:
                pointer = typed.asLongPointer();
                indexer = ULongIndexer.create((LongPointer) pointer);
                break;
            case INT:
                pointer = typed.asIntPointer();
                indexer = IntIndexer.create((IntPointer) pointer);
                break;
            case UINT32:
                pointer = typed.asIntPointer();
                indexer = UIntIndexer.create((IntPointer) pointer);
                break;
            case SHORT:
                pointer = typed.asShortPointer();
                indexer = ShortIndexer.create((ShortPointer) pointer);
                break;
            case UINT16:
                pointer = typed.asShortPointer();
                indexer = UShortIndexer.create((ShortPointer) pointer);
                break;
            case UBYTE:
                pointer = typed.asBytePointer();
                indexer = UByteIndexer.create((BytePointer) pointer);
                break;
            case BOOL:
                pointer = typed.asBoolPointer();
                indexer = BooleanIndexer.create((BooleanPointer) pointer);
                break;
            case BYTE:
            case FLOAT8:
            case FLOAT8_E5M2:
            case UTF8:
            case UTF16:
            case UTF32:
                pointer = typed.asBytePointer();
                indexer = ByteIndexer.create((BytePointer) pointer);
                break;
            default:
                throw new UnsupportedOperationException(
                        "No Vulkan host staging indexer for " + type);
        }
    }

    private void synchronizeHostView() {
        if (ptrDataBuffer == null || length == 0) {
            return;
        }
        ptrDataBuffer.syncToPrimary();
        Pointer primary = ptrDataBuffer.primaryBuffer();
        if (pointer == null || primary == null || pointer.address() != primary.address()) {
            bindPrimaryPointer();
        }
    }

    private void hostWritten() {
        nativeOps.dbTickHostWrite(ptrDataBuffer);
        // Do not reassign ownerDevice to CPU here - see the constructor's comment
        // above. A host write only flips host/device freshness (tracked natively),
        // it never changes which GPU owns the buffer, matching
        // BaseCudaDataBuffer.markHostDirty()/syncToPrimary() which also leave
        // ownerDevice untouched.
    }

    @Override
    public Pointer pointer() {
        synchronizeHostView();
        return super.pointer();
    }

    @Override
    public Indexer indexer() {
        synchronizeHostView();
        return super.indexer();
    }

    @Override
    public Pointer addressPointer() {
        return pointer();
    }

    @Override
    public long platformAddress() {
        syncToSpecial();
        Pointer special = ptrDataBuffer.specialBuffer();
        return special == null ? 0 : special.address();
    }

    /**
     * Re-acquires the process-local handles before BaseDataBuffer reads the contents, which allocate and write through
     * them, as BaseDataBuffer.doReadObject re-creates its own transient released/referenced flags and
     * BaseCudaDataBuffer.read re-creates its transient allocationPoint.
     */
    @Override
    protected void doReadObject(ObjectInputStream s) {
        bindRuntimeHandles();
        super.doReadObject(s);
    }

    @Override
    public void pointerIndexerByCurrentType(DataType currentType) {
        requireSupportedType(currentType);
        this.type = currentType;
        initTypeAndSize();
        if (ptrDataBuffer == null) {
            DataType nativeAllocType = isStringType(currentType) ? DataType.INT8 : currentType;
            ptrDataBuffer = OpaqueDataBuffer.allocateDataBuffer(
                    length, nativeAllocType, true, VulkanRuntime.getInstance().bufferOwner());
            updateDeallocator();
        }
        bindPrimaryPointer();
    }

    @Override
    protected DataBuffer create(long length) {
        return new VulkanDataBuffer(type, length, false);
    }

    @Override
    public DataBuffer create(double[] data) {
        VulkanDataBuffer result = new VulkanDataBuffer(type, data.length, false);
        result.put(data);
        return result;
    }

    @Override
    public DataBuffer create(float[] data) {
        VulkanDataBuffer result = new VulkanDataBuffer(type, data.length, false);
        result.put(data);
        return result;
    }

    @Override
    public DataBuffer create(int[] data) {
        VulkanDataBuffer result = new VulkanDataBuffer(type, data.length, false);
        result.put(data);
        return result;
    }

    // The *Unsynced accessors back BaseDataBuffer's bulk readers (asFloat,
    // asDouble, asInt, asLong, asBoolean, write), which synchronize the host
    // view ONCE before the element loop, as BaseCudaDataBuffer does. Syncing
    // per element made every bulk read cost one native sync round trip per
    // element.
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
    public boolean[] asBoolean() {
        synchronizeHostView();
        return super.asBoolean();
    }

    @Override
    public float[] asFloat() {
        synchronizeHostView();
        return super.asFloat();
    }

    @Override
    public double[] asDouble() {
        synchronizeHostView();
        return super.asDouble();
    }

    @Override
    public int[] asInt() {
        synchronizeHostView();
        return super.asInt();
    }

    @Override
    public long[] asLong() {
        synchronizeHostView();
        return super.asLong();
    }

    // The BYTE, SHORT, and UBYTE branches read the indexer field directly, so a device-side write must be
    // downloaded first, as BaseCudaDataBuffer.asBytes() does.
    @Override
    public byte[] asBytes() {
        synchronizeHostView();
        return super.asBytes();
    }

    @Override
    public ByteBuffer asNio() {
        synchronizeHostView();
        return super.asNio();
    }

    @Override
    public DoubleBuffer asNioDouble() {
        synchronizeHostView();
        return super.asNioDouble();
    }

    @Override
    public FloatBuffer asNioFloat() {
        synchronizeHostView();
        return super.asNioFloat();
    }

    @Override
    public IntBuffer asNioInt() {
        synchronizeHostView();
        return super.asNioInt();
    }

    @Override
    public LongBuffer asNioLong() {
        synchronizeHostView();
        return super.asNioLong();
    }

    @Override
    public void write(DataOutputStream out) throws IOException {
        synchronizeHostView();
        super.write(out);
    }

    @Override
    public double getDouble(long index) {
        synchronizeHostView();
        return super.getDouble(index);
    }

    @Override
    public float getFloat(long index) {
        synchronizeHostView();
        return super.getFloat(index);
    }

    @Override
    public long getLong(long index) {
        synchronizeHostView();
        return super.getLong(index);
    }

    @Override
    public int getInt(long index) {
        synchronizeHostView();
        return super.getInt(index);
    }

    @Override
    public Number getNumber(long index) {
        synchronizeHostView();
        return super.getNumber(index);
    }

    private void beforeHostWrite() {
        synchronizeHostView();
    }

    @Override
    public void put(long index, float value) {
        beforeHostWrite();
        super.put(index, value);
        hostWritten();
    }

    @Override
    public void put(long index, double value) {
        beforeHostWrite();
        super.put(index, value);
        hostWritten();
    }

    @Override
    public void put(long index, short value) {
        beforeHostWrite();
        super.put(index, value);
        hostWritten();
    }

    @Override
    public void put(long index, int value) {
        beforeHostWrite();
        super.put(index, value);
        hostWritten();
    }

    @Override
    public void put(long index, boolean value) {
        beforeHostWrite();
        super.put(index, value);
        hostWritten();
    }

    @Override
    public void put(long index, long value) {
        beforeHostWrite();
        super.put(index, value);
        hostWritten();
    }

    @Override
    public void put(float[] values) {
        if (values == null || values.length == 0) {
            return;
        }
        beforeHostWrite();
        super.put(values);
        hostWritten();
    }

    @Override
    public void put(double[] values) {
        if (values == null || values.length == 0) {
            return;
        }
        beforeHostWrite();
        super.put(values);
        hostWritten();
    }

    @Override
    public void put(int[] values) {
        if (values == null || values.length == 0) {
            return;
        }
        beforeHostWrite();
        super.put(values);
        hostWritten();
    }

    @Override
    public void put(boolean[] values) {
        if (values == null || values.length == 0) {
            return;
        }
        beforeHostWrite();
        super.put(values);
        hostWritten();
    }

    @Override
    public void put(short[] values) {
        if (values == null || values.length == 0) {
            return;
        }
        beforeHostWrite();
        super.put(values);
        hostWritten();
    }

    @Override
    public void setData(short[] data) {
        if (type != DataType.HALF && type != DataType.BFLOAT16) {
            super.setData(data);
            return;
        }
        // The shorts are half/bfloat16 bit patterns: copy them as is, as the CPU and
        // CUDA buffers do. The rounding indexer would decode them as numbers.
        if (data.length == 0)
            return;
        beforeHostWrite();
        ((ShortPointer) pointer).put(data);
        hostWritten();
    }

    @Override
    public void put(byte[] values) {
        if (values == null || values.length == 0) {
            return;
        }
        beforeHostWrite();
        super.put(values);
        hostWritten();
    }

    @Override
    public void put(long[] values) {
        if (values == null || values.length == 0) {
            return;
        }
        beforeHostWrite();
        super.put(values);
        hostWritten();
    }

    public String getString(long index) {
        requireStringType(type);
        synchronizeHostView();
        if (numWords < 0) {
            throw new IllegalStateException("String count is unavailable for this external buffer");
        }
        if (index < 0 || index >= numWords) {
            throw new IndexOutOfBoundsException(
                    "String index " + index + " outside [0," + numWords + ")");
        }

        return StringStorage.decode(ptrDataBuffer.primaryBuffer(), numWords, index, type);
    }

    @Override
    public DataBuffer dup() {
        return duplicateToDevice(targetDevice());
    }

    VulkanDataBuffer duplicateToDevice(int destinationDevice) {
        int sourceDevice = targetDevice();
        affinityManager.validateDeviceCopy(sourceDevice, destinationDevice);

        if (isStringType(type) && numWords >= 0) {
            // String storage is host-resident and sized by its own offset header (StringStorage). A native writer may
            // have grown it past the length this buffer was built with (DataBuffer::expand), so the copy is built from
            // the live host storage on the destination device; a device copy sized from that construction-time length
            // is refused (or truncated) by dbAsyncCrossDeviceCopy.
            byte[] storage = new byte[Math.toIntExact(length())];
            ((BytePointer) pointer()).get(storage);
            int previous = affinityManager.getDeviceForCurrentThread();
            try {
                if (previous != destinationDevice) {
                    affinityManager.setDeviceForCurrentThread(destinationDevice);
                }
                VulkanDataBuffer copy = fromEncodedStrings(storage, numWords, type);
                copy.ownerDevice = vulkanDevice(destinationDevice);
                return copy;
            } finally {
                if (previous != destinationDevice) {
                    affinityManager.setDeviceForCurrentThread(previous);
                }
            }
        }

        nativeOps.clearLastError();
        ensureAvailableOn(vulkanDevice(sourceDevice));
        checkNativeError("preparing source buffer for device copy");

        int previousDevice = affinityManager.getDeviceForCurrentThread();
        VulkanDataBuffer result;
        MemoryWorkspace workspace;
        try {
            if (previousDevice != destinationDevice) {
                affinityManager.setDeviceForCurrentThread(destinationDevice);
            }
            workspace = runtime.memoryManager().getCurrentWorkspace();
            if (workspace instanceof VulkanWorkspace
                    && ((VulkanWorkspace) workspace).workspaceDeviceId() != destinationDevice) {
                workspace = null;
            }
            result = isStringType(type)
                    ? new VulkanDataBuffer(type, length, false, workspace, true)
                    : new VulkanDataBuffer(type, length, false, workspace);
            result.numWords = numWords;
        } finally {
            if (previousDevice != destinationDevice) {
                affinityManager.setDeviceForCurrentThread(previousDevice);
            }
        }

        if (workspace != null
                && workspace.getWorkspaceConfiguration().getPolicyMirroring() == MirroringPolicy.HOST_ONLY) {
            long bytes = Math.multiplyExact(length, getElementSize());
            if (bytes > 0) {
                synchronizeHostView();
                Pointer.memcpy(result.ptrDataBuffer.primaryBuffer(), ptrDataBuffer.primaryBuffer(), bytes);
                result.hostWritten();
            }
            result.ownerDevice = vulkanDevice(destinationDevice);
            return result;
        }

        nativeOps.clearLastError();
        nativeOps.dbAsyncCrossDeviceCopy(result.ptrDataBuffer, ptrDataBuffer, null);
        checkNativeError("copying Vulkan buffer from device " + sourceDevice
                + " to device " + destinationDevice);
        result.ownerDevice = vulkanDevice(destinationDevice);
        return result;
    }

    @Override
    public DataBuffer reallocate(long newLength) {
        if (newLength < 0) {
            throw new IllegalArgumentException("Length must be >= 0");
        }
        long oldLength = this.length;
        // Native expand and workspace reallocation copy from the host view, so a device-side write that never
        // reached the host would be lost. Graph execution skips the download, so refuse rather than copy stale data.
        synchronizeHostView();
        Pointer special = ptrDataBuffer.specialBuffer();
        if (oldLength > 0 && special != null && !special.isNull() && nativeOps.dbLocality(ptrDataBuffer) > 0) {
            throw new IllegalStateException(
                    "reallocate: the host copy could not be synchronized (graph execution in progress)");
        }
        if (attached) {
            MemoryWorkspace workspace = getParentWorkspace();
            long keptBytes = Math.multiplyExact(Math.min(oldLength, newLength), getElementSize());
            long capacity = Math.multiplyExact(newLength, getElementSize());
            Pointer oldHost = ptrDataBuffer.primaryBuffer();
            // initialize=true zeroes the block so a grown tail never exposes recycled workspace bytes.
            Pointer newHost = workspace.alloc(capacity, MemoryKind.HOST, type, true);
            if (keptBytes > 0 && oldHost != null && !oldHost.isNull()) {
                Pointer.memcpy(newHost, oldHost, keptBytes);
            }
            // HOST_ONLY workspaces return null for DEVICE; setSpecialBuffer(null, ...) must run BEFORE
            // setPrimaryBuffer so any lazily owned special allocation is released before resizing primary.
            Pointer newSpecial = workspace.alloc(capacity, MemoryKind.DEVICE, type, false);
            ptrDataBuffer.setSpecialBuffer(newSpecial, newLength);
            ptrDataBuffer.setPrimaryBuffer(newHost, newLength);
            this.length = newLength;
            this.underlyingLength = newLength;
            bindPrimaryPointer();
            if (newLength > 0) {
                hostWritten();
            }
            return this;
        }
        ptrDataBuffer.expand(newLength);
        this.length = newLength;
        this.underlyingLength = newLength;
        bindPrimaryPointer();
        if (newLength > oldLength) {
            // Expand leaves a grown tail uninitialized, and a shrink keeps the old allocation, so growing back
            // would resurface dropped values. Zero everything past the kept elements on the host.
            long keptBytes = Math.multiplyExact(oldLength, getElementSize());
            long tailBytes = Math.multiplyExact(newLength - oldLength, getElementSize());
            Pointer.memset(new PagedPointer(pointer, tailBytes, keptBytes), 0, tailBytes);
            hostWritten();
        }
        return this;
    }

    @Override
    public void syncToPrimary() {
        synchronizeHostView();
    }

    @Override
    public void syncToSpecial() {
        if (ptrDataBuffer != null && length > 0) {
            ptrDataBuffer.syncToSpecial();
            ownerDevice = vulkanDevice(targetDevice());
        }
    }

    @Override
    public long getUniqueId() {
        return deallocationId >= 0 ? deallocationId : instanceId;
    }

    @Override
    public Deallocator deallocator() {
        // Lazily bridge to the native OpaqueDataBuffer#closeBuffer() facade the
        // first time something (BaseDataBuffer.release(), i.e. an explicit
        // close()) actually needs a Deallocator -- mirrors
        // BaseCpuDataBuffer#deallocator()/BaseCudaDataBuffer#deallocator().
        // Without this, `deallocator` stays permanently null (nothing else in
        // this class ever assigns it) and release() silently skips deallocate()
        // entirely: released flips true, the phantom-ref bookkeeping entry is
        // dropped, but the native buffer is never freed. See VulkanDeallocator's
        // class doc for the full story.
        if (deallocator != null) {
            return deallocator;
        }
        deallocator = new VulkanDeallocator(this);
        return deallocator;
    }

    /**
     * Frees the data through the release claim it shares with the cleanup registration. The base
     * implementation has no deallocator to run here and drops the registration, which left both the
     * data and the native wrapper allocated. The registration stays, so its cleanup action frees the
     * native wrapper once this buffer is unreachable.
     */
    @Override
    protected void release() {
        if (!released.get()) {
            if (ptrDataBuffer != null) {
                ptrDataBuffer.closeBuffer();
            }
            released.set(true);
        }
    }

    @Override
    public int targetDevice() {
        if (released.get() || ptrDataBuffer == null || ptrDataBuffer.isNull()) {
            return affinityManager.getDeviceForCurrentThread();
        }
        int device = ptrDataBuffer.deviceId();
        return device >= 0 ? device : affinityManager.getDeviceForCurrentThread();
    }

    @Override
    public boolean shouldDeAllocate() {
        return !released.get() && !attached && !isConstant();
    }

    @Override
    public DeviceDescriptor getOwnerDevice() {
        if (released.get() || (ptrDataBuffer != null && ptrDataBuffer.isNull())) {
            throw new IllegalStateException(
                    "BUFFER_LIFECYCLE: getOwnerDevice() called on a CLOSED DataBuffer. " +
                    "length=" + length + ", type=" + type);
        }
        if (ownerDevice == null && ptrDataBuffer != null
                && ptrDataBuffer.allocationDevice() != null
                && ptrDataBuffer.allocationDevice().getDeviceType() == DeviceType.CPU) {
            ownerDevice = DeviceDescriptor.cpu();
            return ownerDevice;
        }
        int nativeDev = targetDevice();
        // Reconcile cached Java descriptor against native ptrDataBuffer.deviceId() so native
        // migrations (e.g. DSP STATE_HOME) never leave getOwnerDevice() reporting a stale GPU.
        if (ownerDevice == null
                || (ownerDevice.getDeviceType() == DeviceType.VULKAN_GPU
                        && nativeDev >= 0
                        && ownerDevice.getDeviceIndex() != nativeDev)) {
            ownerDevice = vulkanDevice(nativeDev);
        }
        return ownerDevice;
    }

    @Override
    public void setOwnerDevice(DeviceDescriptor device) {
        validatePlacement(device);
        this.ownerDevice = device;
    }

    @Override
    public DeviceDescriptor getPinnedDevice() {
        return pinnedDevice;
    }

    @Override
    public void pinTo(DeviceDescriptor device) {
        validatePlacement(device);
        ensureAvailableOn(device);
        pinnedDevice = device;
        ownerDevice = device;
    }

    @Override
    public void unpin() {
        pinnedDevice = null;
    }

    @Override
    public boolean isValidOn(DeviceDescriptor device) {
        validatePlacement(device);
        if (device.getDeviceType() == DeviceType.CPU) {
            return vulkanOps.dbIsPrimaryActual(ptrDataBuffer);
        }
        return targetDevice() == device.getDeviceIndex()
                && vulkanOps.dbIsSpecialActual(ptrDataBuffer);
    }

    @Override
    public void markValidOn(DeviceDescriptor device) {
        validatePlacement(device);
        if (device.getDeviceType() == DeviceType.CPU) {
            // Matches BaseCudaDataBuffer.markValidOn(CPU): only the host-side
            // freshness flag changes. ownerDevice stays the owning GPU device -
            // it must never become CPU, or DeviceAwareOpExecutioner routing will
            // send this buffer's op to the CPU backend instead of Vulkan.
            nativeOps.dbTickHostWrite(ptrDataBuffer);
        } else {
            nativeOps.dbTickDeviceWrite(ptrDataBuffer);
            ownerDevice = device;
        }
    }

    @Override
    public void markInvalidOn(DeviceDescriptor device) {
        validatePlacement(device);
        if (device.getDeviceType() == DeviceType.CPU) {
            nativeOps.dbTickDeviceWrite(ptrDataBuffer);
        } else {
            // Matches BaseCudaDataBuffer.markInvalidOn(GPU): freshness flag only.
            // Do not demote ownerDevice to CPU just because the device-side copy
            // is stale - the buffer is still owned by (and will be refreshed on)
            // its Vulkan device.
            nativeOps.dbTickHostWrite(ptrDataBuffer);
        }
    }

    @Override
    public void ensureAvailableOn(DeviceDescriptor device) {
        validatePlacement(device);
        DeviceDescriptor pin = pinnedDevice;
        if (pin != null && !pin.getDeviceId().equals(device.getDeviceId())) {
            throw new IllegalStateException(
                    "Buffer is pinned to " + pin.getDeviceId() + ", not " + device.getDeviceId());
        }

        if (device.getDeviceType() == DeviceType.CPU) {
            syncToPrimary();
            return;
        }

        int previous = affinityManager.getDeviceForCurrentThread();
        try {
            if (previous != device.getDeviceIndex()) {
                nativeOps.setDevice(device.getDeviceIndex());
            }
            if (targetDevice() != device.getDeviceIndex()) {
                ptrDataBuffer.migrate();
            }
            ptrDataBuffer.syncToSpecial();
            ownerDevice = device;
        } finally {
            if (previous != device.getDeviceIndex()) {
                nativeOps.setDevice(previous);
            }
        }
    }

    private static void validatePlacement(DeviceDescriptor device) {
        if (device == null) {
            throw new IllegalArgumentException("Device must not be null");
        }
        if (device.getDeviceType() != DeviceType.CPU
                && device.getDeviceType() != DeviceType.VULKAN_GPU) {
            throw new IllegalArgumentException(
                    "Vulkan buffers can reside only in host staging memory or on Vulkan devices: "
                            + device.getDeviceId());
        }
    }

    @Override
    public long getDeviceAddress(DeviceDescriptor device) {
        ensureAvailableOn(device);
        Pointer result = device.getDeviceType() == DeviceType.CPU
                ? ptrDataBuffer.primaryBuffer()
                : ptrDataBuffer.specialBuffer();
        return result == null ? 0 : result.address();
    }

    @Override
    public MultiBackendWorkspace getMultiBackendWorkspace() {
        return null;
    }

    @Override
    public void attachToWorkspace(MultiBackendWorkspace workspace) {
        if (workspace == null) {
            throw new IllegalArgumentException("Workspace must not be null");
        }
        throw new UnsupportedOperationException(
                "Attaching an existing Vulkan buffer requires workspace-owned host and device allocations; "
                        + "metadata-only attach is unsafe");
    }

    @Override
    public void detachFromWorkspace() {
        throw new UnsupportedOperationException(
                "Detaching a Vulkan buffer requires an independent device allocation and copy; "
                        + "metadata-only detach is unsafe");
    }

    @Override
    public void allocateOnDevice(DeviceDescriptor device, long requiredSize) {
        if (requiredSize > Math.multiplyExact(length, getElementSize())) {
            throw new IllegalArgumentException(
                    "Requested allocation exceeds this buffer's logical size");
        }
        ensureAvailableOn(device);
    }

    @Override
    public boolean isHostDirty() {
        return vulkanOps.dbIsPrimaryActual(ptrDataBuffer)
                && !vulkanOps.dbIsSpecialActual(ptrDataBuffer);
    }

    @Override
    public boolean isDeviceDirty() {
        return vulkanOps.dbIsSpecialActual(ptrDataBuffer)
                && !vulkanOps.dbIsPrimaryActual(ptrDataBuffer);
    }

    @Override
    public void markHostDirty() {
        hostWritten();
    }

    @Override
    public void markDeviceDirty() {
        nativeOps.dbTickDeviceWrite(ptrDataBuffer);
        ownerDevice = vulkanDevice(targetDevice());
    }

    void markEverywhere() {
        nativeOps.dbTickDeviceWrite(ptrDataBuffer);
        nativeOps.dbTickHostRead(ptrDataBuffer);
        ownerDevice = vulkanDevice(targetDevice());
    }
}
