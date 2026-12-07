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

package org.nd4j.linalg.cpu.nativecpu.ops;

import lombok.NonNull;
import lombok.val;
import org.apache.commons.lang3.RandomUtils;
import org.bytedeco.javacpp.*;
import org.nd4j.common.primitives.Pair;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HybridDataBuffer;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.memory.Deallocatable;
import org.nd4j.linalg.api.memory.Deallocator;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseOpContext;
import org.nd4j.linalg.api.ops.ExecutionMode;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.*;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class CpuOpContext extends BaseOpContext implements OpContext, Deallocatable {
    // The native context carries its owner so arrays read back from it can be resolved
    // and secondary CPU execution never passes foreign GPU-backend pointers into libnd4jcpu.
    private final NativeBufferOwner backendOwner;
    private final NativeOps nativeOps;
    private volatile OpaqueContext context;
    private final transient long id = Nd4j.getDeallocatorService().nextValue();
    public final static long BASE_CPU_OP_CONTEXT_OFFSET = RandomUtils.nextLong();

    // Keep strong references to INDArrays to prevent GC while this OpContext is alive.
    private final Map<Integer, INDArray> singleInputArrayRefs = new HashMap<>();
    private final Map<Integer, INDArray> singleOutputArrayRefs = new HashMap<>();

    private final Map<Integer, OpaqueNDArray> inputOpaqueArrayRefs = new HashMap<>();
    private final Map<Integer, OpaqueNDArray> outputOpaqueArrayRefs = new HashMap<>();

    // Temporary CPU-owned externalized wrappers when primary-backend (CUDA/Vulkan) arrays
    // are bridged into this secondary CPU context via host memory.
    private final List<OpaqueNDArray> bridgedOpaqueArrays = new ArrayList<>();
    private final List<OpaqueDataBuffer> bridgedOpaqueBuffers = new ArrayList<>();
    private final List<INDArray> bridgedOutputArrays = new ArrayList<>();

    private transient long deallocationId;


    public CpuOpContext() {
        this(OpaqueDataBuffer.primaryOwner());
    }

    public CpuOpContext(@NonNull NativeBufferOwner owner) {
        this.backendOwner = owner;
        this.nativeOps = owner.nativeOps();
        this.context = OpaqueContext.create(owner, 1);
        this.deallocationId = Nd4j.getDeallocatorService().pickObject(this);
    }

    public NativeBufferOwner backendOwner() {
        return backendOwner;
    }

    private boolean isForeignBackend(INDArray array) {
        if (array == null) {
            return false;
        }
        DataBuffer shapeBuf = array.shapeInfoDataBuffer();
        if (shapeBuf != null) {
            OpaqueDataBuffer shapeOpaque = shapeBuf.opaqueBuffer();
            if (shapeOpaque != null && !shapeOpaque.isNull()
                    && shapeOpaque.backendOwner().nativeOps() != this.nativeOps) {
                return true;
            }
        }
        if (!array.isEmpty()) {
            DataBuffer dataBuf = array.data();
            if (dataBuf != null) {
                OpaqueDataBuffer dataOpaque = dataBuf.opaqueBuffer();
                if (dataOpaque != null && !dataOpaque.isNull()
                        && dataOpaque.backendOwner().nativeOps() != this.nativeOps) {
                    return true;
                }
            }
        }
        return false;
    }

    private OpaqueNDArray wrapForBackend(INDArray array, boolean isOutput) {
        if (!isForeignBackend(array)) {
            return OpaqueNDArray.fromINDArray(array);
        }

        DataBuffer shapeInfo = array.shapeInfoDataBuffer();
        if (shapeInfo == null || shapeInfo.wasClosed()) {
            throw new IllegalStateException("Cannot bridge array without live shape information to CPU");
        }
        OpaqueDataBuffer foreignShape = shapeInfo.opaqueBuffer();
        Pointer hostShapePtr = foreignShape.primaryBuffer();
        if (hostShapePtr == null || hostShapePtr.isNull()) {
            foreignShape.syncToPrimary();
            hostShapePtr = foreignShape.primaryBuffer();
        }
        if (hostShapePtr == null || hostShapePtr.isNull()) {
            throw new IllegalStateException("Cannot bridge array with null host shapeInfo pointer to CPU");
        }

        OpaqueDataBuffer cpuShapeBuf = OpaqueDataBuffer.externalizedDataBuffer(
                shapeInfo.length(), DataType.INT64, hostShapePtr, null, false, backendOwner);
        bridgedOpaqueBuffers.add(cpuShapeBuf);

        OpaqueDataBuffer cpuDataBuf = null;
        if (!array.isEmpty()) {
            DataBuffer dataBuf = array.data();
            if (dataBuf == null || dataBuf.wasClosed()) {
                throw new IllegalStateException("Cannot bridge non-empty array without live DataBuffer to CPU");
            }
            OpaqueDataBuffer foreignData = dataBuf.opaqueBuffer();
            boolean needsHostSync = !isOutput || isAlreadyBoundAsInput(array);
            if (needsHostSync) {
                if (dataBuf.isHybrid()) {
                    dataBuf.asHybrid().ensureAvailableOn(DeviceDescriptor.cpu());
                } else {
                    foreignData.syncToPrimary();
                }
            }
            Pointer hostDataPtr = foreignData.primaryBuffer();
            if (hostDataPtr == null || hostDataPtr.isNull()) {
                foreignData.backendOwner().nativeOps().dbAllocatePrimaryBuffer(foreignData);
                if (needsHostSync) {
                    foreignData.syncToPrimary();
                }
                hostDataPtr = foreignData.primaryBuffer();
            }
            if (hostDataPtr == null || hostDataPtr.isNull()) {
                throw new IllegalStateException("Cannot bridge array with null host data pointer to CPU");
            }
            cpuDataBuf = OpaqueDataBuffer.externalizedDataBuffer(
                    dataBuf.length(), dataBuf.dataType(), hostDataPtr, null, false, backendOwner);
            bridgedOpaqueBuffers.add(cpuDataBuf);
        }

        OpaqueNDArray cpuArray = OpaqueNDArray.create(
                backendOwner, cpuShapeBuf, cpuDataBuf, cpuDataBuf, array.offset());
        bridgedOpaqueArrays.add(cpuArray);
        if (isOutput) {
            bridgedOutputArrays.add(array);
        }
        return cpuArray;
    }

    private boolean isAlreadyBoundAsInput(INDArray array) {
        for (INDArray in : singleInputArrayRefs.values()) {
            if (in == array || (in != null && in.data() != null && in.data() == array.data())) {
                return true;
            }
        }
        return false;
    }

    private void closeBridgedResources() {
        for (OpaqueNDArray arr : bridgedOpaqueArrays) {
            if (arr != null && !arr.isNull()) {
                arr.close();
            }
        }
        bridgedOpaqueArrays.clear();
        for (OpaqueDataBuffer buf : bridgedOpaqueBuffers) {
            if (buf != null && !buf.isNull()) {
                buf.closeBuffer();
            }
        }
        bridgedOpaqueBuffers.clear();
        bridgedOutputArrays.clear();
    }

    @Override
    public void syncBridgedOutputsAfterExec() {
        if (bridgedOutputArrays.isEmpty()) {
            return;
        }
        for (INDArray out : bridgedOutputArrays) {
            if (out == null || out.wasClosed() || out.isEmpty()) {
                continue;
            }
            DataBuffer dataBuf = out.data();
            if (dataBuf == null || dataBuf.wasClosed()) {
                continue;
            }
            OpaqueDataBuffer primaryOpaque = dataBuf.opaqueBuffer();
            if (primaryOpaque != null && !primaryOpaque.isNull()) {
                primaryOpaque.backendOwner().nativeOps().dbTickHostWrite(primaryOpaque);
            }
            if (dataBuf.isHybrid()) {
                HybridDataBuffer hybrid = dataBuf.asHybrid();
                hybrid.markValidOn(DeviceDescriptor.cpu());
                if (hybrid.getPinnedDevice() == null) {
                    hybrid.setOwnerDevice(DeviceDescriptor.cpu());
                }
            }
        }
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }

        synchronized (this) {
            // Double-check inside synchronized block
            if (closed) {
                return;
            }

            purge();
            // Clear array references and close any temporary cross-backend bridge wrappers
            // AFTER purging the native context so libnd4jcpu never sees dangling wrappers.
            singleInputArrayRefs.clear();
            singleOutputArrayRefs.clear();
            inputOpaqueArrayRefs.clear();
            outputOpaqueArrayRefs.clear();
            closeBridgedResources();
            Nd4j.getDeallocatorService().getReferenceMap().remove(this.deallocationId);

            if (context != null) {
                context.close();
            }

            closed = true;
        }
    }

    @Override
    protected void finalize() throws Throwable {
        try {
            if (!closed) {
                close();
            }
        } finally {
            super.finalize();
        }
    }

    @Override
    public void setIArguments(Pointer arguments, int length) {
        LongPointer iArgs = arguments instanceof LongPointer ?(LongPointer) arguments : new LongPointer(arguments);
        nativeOps.setGraphContextIArguments(context, iArgs,length);

    }

    @Override
    public void setTArguments(Pointer arguments, int length) {
        DoublePointer tArgs = arguments instanceof DoublePointer ?(DoublePointer) arguments : new DoublePointer(arguments);
        nativeOps.setGraphContextTArguments(context, tArgs,length);
    }

    @Override
    public void setDArguments(Pointer arguments, int length) {
        IntPointer dArgs = arguments instanceof IntPointer ?(IntPointer) arguments : new IntPointer(arguments);
        nativeOps.setGraphContextDArguments(context, dArgs,length);
    }

    @Override
    public int numIntermediateResults() {
        return nativeOps.numIntermediateResults(context);
    }

    @Override
    public void setIntermediateResult(int index, INDArray arr) {
        if(arr == null) {
            throw new IllegalArgumentException("Unable to set intermediate result for index " + index + " with null array");
        }
        nativeOps.setIntermediateResult(
                context,
                index,
                arr.data().opaqueBuffer(),
                arr.shapeInfoDataBuffer().opaqueBuffer(),
                arr.offset());
    }

    @Override
    public INDArray getIntermediateResult(int index) {
        if (context == null || context.isNull()) {
            throw new IllegalStateException("Cannot get intermediate result: OpContext native context is null");
        }
        LongPointer shapeInfo = nativeOps.intermediateResultShapeInfoAt(index,context);
        if (shapeInfo == null || shapeInfo.isNull()) {
            throw new IllegalStateException("Failed to retrieve intermediate result shape info at index " + index + ": returned null");
        }
        long rank = shapeInfo.get(0);
        shapeInfo.capacity(Shape.shapeInfoLength(rank));
        DataBuffer shapeInfoBuffer = Nd4j.createBuffer(shapeInfo, shapeInfo.capacity(),DataType.LONG);
        long[] convert = shapeInfoBuffer.asLong();
        OpaqueDataBuffer buffer = nativeOps.intermediateResultDataAt(index,context);
        DataBuffer firstBuffer;
        try {
            long numElements = nativeOps.dbBufferLength(buffer);
            Pointer pointer = buffer.primaryBuffer();
            pointer.capacity(numElements);
            firstBuffer = Nd4j.createBuffer(pointer,null,
                    Shape.length(convert), Shape.dataType(convert));
        } finally {
            // Each call returns a new native wrapper over the context's own data; the data
            // outlives it, but nothing else frees the wrapper
            nativeOps.deleteDataBuffer(buffer);
        }
        INDArray result = Nd4j.createArrayFromShapeBuffer(firstBuffer,shapeInfoBuffer);
        return result;
    }

    @Override
    public void addIntermediateResult(INDArray arr) {
        nativeOps.pushIntermediateResult(context,
                arr.data().opaqueBuffer(),
                arr.shapeInfoDataBuffer().opaqueBuffer(),
                arr.offset());
    }

    @Override
    public void setBArguments(Pointer arguments, int length) {
        BooleanPointer bArgs = arguments instanceof BooleanPointer ?(BooleanPointer) arguments : new BooleanPointer(arguments);
        nativeOps.setGraphContextBArguments(context, bArgs,length);
    }

    @Override
    public long id() {
        return id;
    }




    @Override
    public void setIArguments(long... arguments) {
        super.setIArguments(arguments);
        if (arguments.length > 0) {
            LongPointer iArgs = new LongPointer(arguments);
            nativeOps.setGraphContextIArguments(context, iArgs, arguments.length);
        } else {
            nativeOps.setGraphContextIArguments(context, new LongPointer(0), 0);
        }
    }

    @Override
    public void setBArguments(boolean... arguments) {
        super.setBArguments(arguments);
        if (arguments.length > 0) {
            BooleanPointer bArgs = new BooleanPointer(arguments);
            nativeOps.setGraphContextBArguments(context, bArgs, arguments.length);
        } else {
            nativeOps.setGraphContextBArguments(context, new BooleanPointer(0), 0);
        }
    }



    @Override
    public void setTArguments(double... arguments) {
        super.setTArguments(arguments);
        if (arguments.length > 0) {
            DoublePointer tArgs = new DoublePointer(arguments);
            nativeOps.setGraphContextTArguments(context, tArgs, arguments.length);
        } else {
            nativeOps.setGraphContextTArguments(context, new DoublePointer(0), 0);
        }
    }

    @Override
    public void setDArguments(DataType... arguments) {
        super.setDArguments(arguments);
        if (arguments.length > 0) {
            val args = new int[arguments.length];
            for (int e = 0; e < arguments.length; e++)
                args[e] = arguments[e].toInt();

            IntPointer dArgs =  new IntPointer(args);
            nativeOps.setGraphContextDArguments(context, dArgs, arguments.length);
        } else {
            nativeOps.setGraphContextDArguments(context, new IntPointer(0), 0);
        }
    }

    @Override
    public void setSArguments(String... arguments) {
        super.setSArguments(arguments);
        for (int i = 0; i < arguments.length; i++) {
            nativeOps.setGraphContextSArgument(context, arguments[i], i);
        }
    }

    @Override
    public void setRngStates(long rootState, long nodeState) {
        nativeOps.setRandomGeneratorStates(nativeOps.getGraphContextRandomGenerator(context), rootState, nodeState);
    }

    @Override
    public Pair<Long, Long> getRngStates() {
        OpaqueRandomGenerator g = nativeOps.getGraphContextRandomGenerator(context);
        return Pair.makePair(nativeOps.getRandomGeneratorRootState(g), nativeOps.getRandomGeneratorNodeState(g));
    }

    @Override
    public void setInputArrays(@NonNull List<INDArray> arrays) {
        for (int i = 0; i < arrays.size(); i++) {
            INDArray arr = arrays.get(i);
            if (arr == null) {
                throw new ND4JIllegalStateException(
                    "Input array at index " + i + " is null. Total arrays: " + arrays.size() +
                    ". This indicates a bug in operation input setup.");
            }
            if (arr.wasClosed()) {
                throw new ND4JIllegalStateException(
                    "Input array at index " + i + " has been closed (id=" + arr.getId() +
                    ", shape=" + java.util.Arrays.toString(arr.shape()) + "). " +
                    "Total arrays: " + arrays.size() + ". " +
                    "This indicates the array was released/freed prematurely, likely due to " +
                    "incorrect dependency tracking in InferenceSession.");
            }
        }
        for (int i = 0; i < arrays.size(); i++) {
            INDArray array = arrays.get(i);
            // Always store the array reference, not null - prevents use-after-free under memory pressure
            fastpath_in.put(i, array);
            singleInputArrayRefs.put(i, array);
            OpaqueNDArray opaqueArray = wrapForBackend(array, false);
            inputOpaqueArrayRefs.put(i, opaqueArray);
            nativeOps.setGraphContextInputArray(context, i, opaqueArray);
        }
    }

    @Override
    public void setOutputArrays(@NonNull List<INDArray> arrays) {
        for (int i = 0; i < arrays.size(); i++) {
            INDArray array = arrays.get(i);
            fastpath_out.put(i, array);
            singleOutputArrayRefs.put(i, array);
            OpaqueNDArray opaqueArray = wrapForBackend(array, true);
            outputOpaqueArrayRefs.put(i, opaqueArray);
            nativeOps.setGraphContextOutputArray(context, i, opaqueArray);
        }
    }

    @Override
    public void setInputArrays(INDArray... arrays) {
        setInputArrays(Arrays.asList(arrays));
    }

    @Override
    public void setOutputArrays(INDArray... arrays) {
        setOutputArrays(Arrays.asList(arrays));
    }



    @Override
    public void setInputArray(int index, @NonNull INDArray array) {
        singleInputArrayRefs.put(index, array);
        OpaqueNDArray opaqueArray = wrapForBackend(array, false);
        inputOpaqueArrayRefs.put(index, opaqueArray);
        nativeOps.setGraphContextInputArray(context, index, opaqueArray);
        super.setInputArray(index, array);
    }

    @Override
    public void setOutputArray(int index, @NonNull INDArray array) {
        singleOutputArrayRefs.put(index, array);
        OpaqueNDArray opaqueArray = wrapForBackend(array, true);
        outputOpaqueArrayRefs.put(index, opaqueArray);
        nativeOps.setGraphContextOutputArray(context, index, opaqueArray);
        super.setOutputArray(index, array);
    }

    @Override
    public OpaqueContext contextPointer() {
        return context;
    }

    @Override
    public void markInplace(boolean reallyInplace) {
        nativeOps.markGraphContextInplace(context, reallyInplace);
    }

    @Override
    public void allowHelpers(boolean reallyAllow) {
        nativeOps.ctxAllowHelpers(context, reallyAllow);
    }

    @Override
    public void shapeFunctionOverride(boolean reallyOverride) {
        nativeOps.ctxShapeFunctionOverride(context, reallyOverride);
    }

    @Override
    public void setExecutionMode(@NonNull ExecutionMode mode) {
        super.setExecutionMode(mode);
        nativeOps.ctxSetExecutionMode(context, mode.ordinal());
    }

    @Override
    public void purge() {
        // Don't purge if already closed
        if (closed) {
            return;
        }

        super.purge();
        // Only call ctxPurge if context is still valid
        if (context != null && !context.isNull()) {
            nativeOps.ctxPurge(context);
        }
        closeBridgedResources();
    }

    @Override
    public void purgeForReuse() {
        if (closed) {
            return;
        }
        super.purgeForReuse();
        singleInputArrayRefs.clear();
        singleOutputArrayRefs.clear();
        inputOpaqueArrayRefs.clear();
        outputOpaqueArrayRefs.clear();
        if (context != null && !context.isNull()) {
            nativeOps.ctxPurgeNoSync(context);
        }
        closeBridgedResources();
    }

    @Override
    public long getUniqueId() {
        return BASE_CPU_OP_CONTEXT_OFFSET + id;
    }

    @Override
    public Deallocator deallocator() {
        return new CpuOpContextDeallocator(this);
    }

    @Override
    public int targetDevice() {
        return 0;
    }

    @Override
    public void transferTArgs() {
        if (fastpath_t.size() > 0) {
            val args = new double[fastpath_t.size()];
            for (int e = 0; e < fastpath_t.size(); e++)
                args[e] = fastpath_t.get(e);

            DoublePointer tArgs =  new DoublePointer(args);
            nativeOps.setGraphContextTArguments(context,  tArgs, fastpath_t.size());
        }
    }

    @Override
    public void transferIArgs() {
        if (fastpath_i.size() > 0) {
            val args = new long[fastpath_i.size()];
            for (int e = 0; e < fastpath_i.size(); e++)
                args[e] = fastpath_i.get(e);

            LongPointer iArgs =  new LongPointer(args);
            nativeOps.setGraphContextIArguments(context, iArgs, fastpath_i.size());
        }
    }

    @Override
    public void transferBArgs() {
        if (fastpath_b.size() > 0) {
            val args = new boolean[fastpath_b.size()];
            for (int e = 0; e < fastpath_b.size(); e++)
                args[e] = fastpath_b.get(e);

            BooleanPointer bArgs =  new BooleanPointer(args);
            nativeOps.setGraphContextBArguments(context, bArgs, fastpath_b.size());
        }
    }

    @Override
    public void transferDArgs() {
        if (fastpath_d.size() > 0) {
            val args = new int[fastpath_d.size()];
            for (int e = 0; e < fastpath_d.size(); e++)
                args[e] = fastpath_d.get(e).toInt();

            IntPointer dArgs =  new IntPointer(args);
            nativeOps.setGraphContextDArguments(context, dArgs, fastpath_d.size());
        }
    }

    @Override
    public void attachWorkspace(Pointer workspacePointer) {
        if (context != null && workspacePointer != null) {
            nativeOps.attachWorkspaceToContext(context, workspacePointer);
        }
    }

    @Override
    public void detachWorkspace() {
        if (context != null) {
            nativeOps.detachWorkspaceFromContext(context);
        }
    }
}
