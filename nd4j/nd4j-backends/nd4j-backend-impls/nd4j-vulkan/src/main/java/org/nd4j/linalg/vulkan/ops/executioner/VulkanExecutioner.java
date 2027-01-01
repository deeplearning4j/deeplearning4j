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
package org.nd4j.linalg.vulkan.ops.executioner;

import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.common.base.Preconditions;
import org.nd4j.common.primitives.Pair;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ndarray.INDArrayStatistics;
import org.nd4j.linalg.api.ops.BaseReduceOp;
import org.nd4j.linalg.api.ops.BroadcastOp;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.CustomOpDescriptor;
import org.nd4j.linalg.api.ops.IndexAccumulation;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.RandomOp;
import org.nd4j.linalg.api.ops.ReduceOp;
import org.nd4j.linalg.api.ops.ScalarOp;
import org.nd4j.linalg.api.ops.TransformOp;
import org.nd4j.linalg.api.ops.executioner.DefaultOpExecutioner;
import org.nd4j.linalg.api.ops.executioner.LegacyOpExecution;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.TadPack;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.cache.ArrayDescriptor;
import org.nd4j.linalg.cache.TADManager;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.vulkan.VulkanAffinityManager;
import org.nd4j.linalg.vulkan.VulkanDataBuffer;
import org.nd4j.linalg.vulkan.VulkanDataBufferFactory;
import org.nd4j.linalg.vulkan.VulkanNDArray;
import org.nd4j.linalg.vulkan.VulkanRuntime;
import org.nd4j.linalg.vulkan.bindings.Nd4jVulkan;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueConstantDataBuffer;
import org.nd4j.nativeblas.OpaqueConstantShapeBuffer;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.OpaqueLaunchContext;
import org.nd4j.nativeblas.OpaqueNDArray;
import org.nd4j.nativeblas.OpaqueShapeList;
import org.nd4j.nativeblas.OpaqueTadPack;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Vulkan execution service.
 *
 * <p>Graph and eager execution are admitted by the same descriptor/hash-driven
 * Vulkan catalog. Java owns context construction and coherence; native Vulkan
 * owns kernel selection, pipeline dispatch, and unsupported-op rejection.</p>
 */
@Slf4j
public final class VulkanExecutioner extends DefaultOpExecutioner {
    private final TADManager tadManager;
    private final Nd4jVulkan nativeOps;
    private final VulkanAffinityManager affinityManager;
    private final VulkanDataBufferFactory dataBufferFactory;
    private volatile Map<String, CustomOpDescriptor> customOps;
    private volatile Map<Long, CustomOpDescriptor> customOpsByHash;

    /**
     * Java wrappers for native TAD packs, keyed by pack address. tadOnlyShapeInfo registers every pack
     * it returns in the native g_tadPackRegistry and nothing releases them (deleteTadPack and
     * clearTadPackRegistry have no callers), so an address names one immutable pack for the life of the
     * process. Clearing the TAD cache keeps every registered pack, so a repeated request returns the same
     * pack. The wrappers are constant and never freed, so wrapping each pack once keeps them bounded by
     * the number of distinct TADs instead of growing with every lookup. If packs ever become releasable,
     * their wrappers must be evicted here first.
     */
    private final Map<Long, TadPack> tadPacks = new ConcurrentHashMap<>();

    /**
     * Shape info buffers handed out by this executioner, per device and exact content. They are constant
     * and never freed, so one per distinct shape bounds them where one per call grew with every inferred
     * output shape and every array copy. They are built from Vulkan's own services, not ND4J's primary
     * backend, and are Java-owned copies rather than views of the native shape cache, which can be cleared.
     */
    private final Map<Integer, Map<ArrayDescriptor, DataBuffer>> shapeInfos = new ConcurrentHashMap<>();

    public VulkanExecutioner() {
        this(VulkanRuntime.getInstance().nativeOps(),
                VulkanRuntime.getInstance().affinityManager(),
                VulkanRuntime.getInstance().dataBufferFactory());
    }

    public VulkanExecutioner(NativeOps nativeOps, VulkanAffinityManager affinityManager,
                             VulkanDataBufferFactory dataBufferFactory) {
        if (!(nativeOps instanceof Nd4jVulkan)
                || affinityManager == null || dataBufferFactory == null) {
            throw new IllegalArgumentException("Vulkan execution services must not be null");
        }
        this.nativeOps = (Nd4jVulkan) nativeOps;
        this.affinityManager = affinityManager;
        this.dataBufferFactory = dataBufferFactory;
        this.tadManager = new VulkanTADManager(this);
    }

    private void checkNativeError() {
        int errorCode = nativeOps.lastErrorCode();
        if (errorCode != 0) {
            String message = nativeOps.lastErrorMessage();
            nativeOps.clearLastError();
            throw new ND4JIllegalStateException(
                    "Vulkan native error " + errorCode + ": " + message);
        }
    }

    void purgeTadCache() {
        nativeOps.clearLastError();
        nativeOps.clearTADCache();
        checkNativeError();
    }

    long tadCachedBytes() {
        nativeOps.clearLastError();
        long bytes = nativeOps.getTADCachedBytes();
        checkNativeError();
        return bytes;
    }

    @Override
    public INDArray exec(@NonNull Op op) {
        return exec(op, null);
    }

    @Override
    public INDArray exec(@NonNull Op op, OpContext opContext) {
        if (op instanceof BroadcastOp) {
            executeBroadcast((BroadcastOp) op, opContext);
        } else if (op instanceof TransformOp) {
            executeTransform((TransformOp) op, opContext);
        } else if (op instanceof IndexAccumulation) {
            executeIndexAccumulation((IndexAccumulation) op, opContext);
        } else if (op instanceof ReduceOp) {
            executeReduction((ReduceOp) op, opContext);
        } else if (op instanceof ScalarOp) {
            executeScalar((ScalarOp) op, opContext);
        } else if (op instanceof RandomOp) {
            executeRandom((RandomOp) op, opContext, Nd4j.getRandom());
        } else {
            /*
             * Legacy Op is already able to describe itself as a DynamicCustomOp.
             * Consult the native descriptor registry before choosing a legacy
             * family-specific entry point. This keeps typed execution extensible:
             * every descriptor/emitter that is admitted by the Vulkan catalog can
             * execute from eager ND4J APIs without a Java allow-list.
             */
            CustomOp customOp = op.toCustomOp();
            // The descriptor hash is the single source of truth. Do not maintain a
            // second Java operation allow-list: native catalog validation selects
            // the emitter and reports a missing lowering with the canonical hash.
            // The framework RNG travels with every call (as on CPU/CUDA initOpContext):
            // seeded draws inside custom ops (dot_product_attention_v2 dropout) read it
            // and advance it.
            executeCustom(customOp, Nd4j.getRandom());
        }
        return getZ(op, opContext);
    }

    @Override
    public INDArray exec(ReduceOp op) {
        return exec((Op) op);
    }

    @Override
    public INDArray exec(Variance op) {
        return exec((Op) op);
    }

    @Override
    public INDArray exec(IndexAccumulation op) {
        return exec((Op) op);
    }

    @Override
    public INDArray exec(BroadcastOp op) {
        return exec((Op) op);
    }

    @Override
    public INDArray exec(ScalarOp op) {
        return exec((Op) op);
    }

    private void executeBroadcast(BroadcastOp op, OpContext opContext) {
        INDArray x = getX(op, opContext);
        INDArray y = getY(op, opContext);
        if (x == null || y == null) {
            throw new IllegalArgumentException("Vulkan broadcast execution requires two input arrays");
        }

        int deviceId = affinityManager.getDeviceForArray(x);
        requireSameDevice(y, deviceId, "second input");
        int previousDevice = affinityManager.getDeviceForCurrentThread();
        try {
            if (previousDevice != deviceId) {
                affinityManager.setDeviceForCurrentThread(deviceId);
            }
            INDArray z = getZ(op, opContext);
            if (z == null) {
                z = Nd4j.createUninitialized(
                        op.getOpType() == Op.Type.BROADCAST_BOOL ? DataType.BOOL : x.dataType(), x.shape());
                setZ(z, op, opContext);
            }
            requireSameDevice(z, deviceId, "output");
            // Validates the operands this call runs on and resolves the op's axes against them, as on CPU and
            // CUDA, so op.dimensions() below holds the normalized axes.
            op.validateDataTypes(opContext, nativeOps.isExperimentalEnabled());

            INDArray dimensionArray = op.dimensions();
            long[] dimensions = dimensionArray == null || dimensionArray.data() == null
                    ? new long[0] : dimensionArray.toLongVector();
            // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the
            // call in the op-coverage ledger). Vulkan derives operand indexing from shapes/strides; the
            // explicit broadcast axes travel in iArgs.
            prepareLegacyOperands(Arrays.asList(x, y), z);
            nativeOps.clearLastError();
            LegacyOpExecution.broadcast(this, nativeOps, op, legacyBroadcastFamily(op), x, y, z, dimensions);
            markDeviceWritten(Collections.singletonList(z));
        } finally {
            if (previousDevice != deviceId) {
                affinityManager.setDeviceForCurrentThread(previousDevice);
            }
        }
    }

    private void executeScalar(ScalarOp op, OpContext opContext) {
        INDArray x = getX(op, opContext);
        if (x == null) {
            throw new IllegalArgumentException("Vulkan scalar execution requires an input array");
        }

        int deviceId = affinityManager.getDeviceForArray(x);
        int previousDevice = affinityManager.getDeviceForCurrentThread();
        try {
            if (previousDevice != deviceId) {
                affinityManager.setDeviceForCurrentThread(deviceId);
            }

            // Along dimensions the operand is y, one scalar per TAD; op.scalar() is
            // then only the op's unused scalar value.
            INDArray dimensions = op.dimensions();
            boolean alongDimensions = dimensions != null && dimensions.data() != null;
            INDArray scalar = alongDimensions ? null : op.scalar();
            if (scalar == null) {
                scalar = getY(op, opContext);
            }
            if (scalar == null) {
                throw new IllegalArgumentException(alongDimensions
                        ? "Vulkan scalar execution along dimensions requires a scalars operand"
                        : "Vulkan scalar execution requires a scalar operand");
            }
            if (affinityManager.getDeviceForArray(scalar) != deviceId) {
                scalar = affinityManager.replicateToDevice(deviceId, scalar);
            }

            INDArray z = getZ(op, opContext);
            if (z == null) {
                switch (op.getOpType()) {
                    case SCALAR:
                        z = x.ulike();
                        break;
                    case SCALAR_BOOL:
                        z = Nd4j.createUninitialized(DataType.BOOL, x.shape());
                        break;
                    default:
                        throw new UnsupportedOperationException(
                                "Unknown Vulkan scalar family " + op.getOpType());
                }
                setZ(z, op, opContext);
            }

            requireSameDevice(z, deviceId, "output");
            op.validateDataTypes(opContext, nativeOps.isExperimentalEnabled());
            // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the
            // call in the op-coverage ledger). The wrapper types x, the scalar and z natively; with the scalar
            // as an input, every tArg is an extra parameter of the kernel.
            prepareLegacyOperands(Arrays.asList(x, scalar), z);
            nativeOps.clearLastError();
            if (alongDimensions) {
                long[] scalarDimensions = Shape.normalizeAxis(x.rank(), dimensions.toLongVector());
                LegacyOpExecution.scalarAlongDimensions(this, nativeOps, op, legacyScalarFamily(op), x, scalar, z,
                        scalarDimensions);
            } else {
                LegacyOpExecution.scalar(this, nativeOps, op, legacyScalarFamily(op), x, scalar, z);
            }
            markDeviceWritten(Collections.singletonList(z));
        } finally {
            if (previousDevice != deviceId) {
                affinityManager.setDeviceForCurrentThread(previousDevice);
            }
        }
    }

    /** The legacy-slot family code of a broadcast op (ADR-0203 §7). */
    private static int legacyBroadcastFamily(BroadcastOp op) {
        switch (op.getOpType()) {
            case BROADCAST:
                return DynamicShapeSlot.LEGACY_BROADCAST;
            case BROADCAST_BOOL:
                return DynamicShapeSlot.LEGACY_BROADCAST_BOOL;
            default:
                throw new UnsupportedOperationException("Unknown Vulkan broadcast family " + op.getOpType());
        }
    }

    /** The legacy-slot family code of a scalar op (ADR-0203 §7). */
    private static int legacyScalarFamily(ScalarOp op) {
        switch (op.getOpType()) {
            case SCALAR:
                return DynamicShapeSlot.LEGACY_SCALAR;
            case SCALAR_BOOL:
                return DynamicShapeSlot.LEGACY_SCALAR_BOOL;
            default:
                throw new UnsupportedOperationException("Unknown Vulkan scalar family " + op.getOpType());
        }
    }

    /** The legacy-slot family code of a single-input reduction (ADR-0203 §7). */
    private static int legacyReduceFamily(ReduceOp op) {
        switch (op.getOpType()) {
            case REDUCE_FLOAT:
                return DynamicShapeSlot.LEGACY_REDUCE_FLOAT;
            case REDUCE_SAME:
                return DynamicShapeSlot.LEGACY_REDUCE_SAME;
            case REDUCE_BOOL:
                return DynamicShapeSlot.LEGACY_REDUCE_BOOL;
            case REDUCE_LONG:
                return DynamicShapeSlot.LEGACY_REDUCE_LONG;
            default:
                throw new UnsupportedOperationException("Unknown Vulkan reduction family " + op.getOpType());
        }
    }

    private void executeIndexAccumulation(IndexAccumulation op, OpContext opContext) {
        INDArray x = getX(op, opContext);
        if (x == null) {
            throw new IllegalArgumentException("Vulkan index reduction requires an input array");
        }

        INDArray dimensionArray = op.dimensions();
        long[] dimensions = dimensionArray != null && dimensionArray.data() != null
                ? dimensionArray.toLongVector() : null;
        dimensions = Shape.normalizeAxis(x.rank(), dimensions);
        if (Shape.wholeArrayDimension(dimensions)) {
            dimensions = new long[0];
        }

        int deviceId = affinityManager.getDeviceForArray(x);
        int previousDevice = affinityManager.getDeviceForCurrentThread();
        try {
            if (previousDevice != deviceId) {
                affinityManager.setDeviceForCurrentThread(deviceId);
            }

            long[] resultShape = Shape.reductionShape(x, dimensions, true, op.isKeepDims());
            INDArray z = getZ(op, opContext);
            if (z == null || z == x) {
                z = Nd4j.createUninitialized(DataType.INT64, resultShape);
                setZ(z, op, opContext);
            }
            requireSameDevice(z, deviceId, "output");
            op.validateDataTypes();

            boolean wholeArray = dimensions.length == 0 || dimensions.length == x.rank();
            long[] reduceDimensions = wholeArray ? new long[0] : dimensions;
            prepareLegacyOperands(Collections.singletonList(x), z);
            nativeOps.clearLastError();
            LegacyOpExecution.reduce(this, nativeOps, op, DynamicShapeSlot.LEGACY_INDEX_REDUCE,
                    x, z, reduceDimensions, op.isKeepDims());
            markDeviceWritten(Collections.singletonList(z));
        } finally {
            if (previousDevice != deviceId) {
                affinityManager.setDeviceForCurrentThread(previousDevice);
            }
        }
    }

    private void executeReduction(ReduceOp op, OpContext opContext) {
        INDArray x = getX(op, opContext);
        if (x == null) {
            throw new IllegalArgumentException("Vulkan reduction requires an input array");
        }

        if (op instanceof BaseReduceOp && ((BaseReduceOp) op).isEmptyReduce()) {
            INDArray z = getZ(op, opContext);
            if (z != null) {
                Preconditions.checkState(x.equalShapes(z),
                        "For empty reductions, result (z) array must have same shape as x shape. Got: x=%ndShape, z=%ndShape",
                        x, z);
                z.assign(x);
            } else {
                setZ(x.dup(), op, opContext);
            }
            return;
        }

        INDArray dimensionArray = op.dimensions();
        long[] dimensions = dimensionArray != null && dimensionArray.data() != null
                ? dimensionArray.toLongVector() : null;
        dimensions = Shape.normalizeAxis(x.rank(), dimensions);
        if (Shape.wholeArrayDimension(dimensions)) {
            dimensions = new long[0];
        }

        int deviceId = affinityManager.getDeviceForArray(x);
        int previousDevice = affinityManager.getDeviceForCurrentThread();
        try {
            if (previousDevice != deviceId) {
                affinityManager.setDeviceForCurrentThread(deviceId);
            }

            INDArray y = getY(op, opContext);
            long[] resultShape;
            if (op.getOpType() == Op.Type.REDUCE3 && op.isComplexAccumulation()) {
                if (y == null) {
                    throw new IllegalArgumentException("All-pairs reduction requires two input arrays");
                }
                long xTads = dimensions.length == 0 ? 1 : x.tensorsAlongDimension(dimensions);
                long yTads = dimensions.length == 0 ? 1 : y.tensorsAlongDimension(dimensions);
                resultShape = new long[]{xTads, yTads};
            } else {
                resultShape = Shape.reductionShape(x, dimensions, true, op.isKeepDims());
            }
            INDArray z = getZ(op, opContext);
            if (z == null || z == x) {
                z = Nd4j.createUninitialized(op.resultType(), resultShape);
                setZ(z, op, opContext);
            }
            requireSameDevice(z, deviceId, "output");
            op.validateDataTypes(opContext);

            // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the
            // call in the op-coverage ledger). Complex accumulation compares every x TAD with every y TAD; any
            // other scalar z is a whole-array reduction, as the *Scalar entries were.
            boolean reduce3 = y != null && op.getOpType() == Op.Type.REDUCE3;
            boolean allPairs = reduce3 && op.isComplexAccumulation();
            boolean wholeArray = dimensions.length == 0 || dimensions.length == x.rank();
            long[] reduceDimensions = wholeArray && !allPairs ? new long[0] : dimensions;
            prepareLegacyOperands(Arrays.asList(x, y), z);
            nativeOps.clearLastError();
            if (op instanceof Variance) {
                LegacyOpExecution.summaryStats(this, nativeOps, op, x, z, reduceDimensions, op.isKeepDims(),
                        ((Variance) op).isBiasCorrected());
            } else if (reduce3) {
                LegacyOpExecution.reduce3(this, nativeOps, op, x, y, z, reduceDimensions, allPairs);
            } else {
                LegacyOpExecution.reduce(this, nativeOps, op, legacyReduceFamily(op), x, z, reduceDimensions,
                        op.isKeepDims());
            }
            markDeviceWritten(Collections.singletonList(z));
        } finally {
            if (previousDevice != deviceId) {
                affinityManager.setDeviceForCurrentThread(previousDevice);
            }
        }
    }

    private void executeTransform(TransformOp op, OpContext opContext) {
        INDArray x = getX(op, opContext);
        INDArray y = getY(op, opContext);
        INDArray z = getZ(op, opContext);
        if (x == null) {
            throw new IllegalArgumentException("Vulkan transform execution requires an input array");
        }
        if (x.isEmpty()) {
            if (z == null) {
                z = Nd4j.empty(opContext != null ? op.resultType(opContext) : op.resultType());
                setZ(z, op, opContext);
            }
            op.validateDataTypes(opContext, nativeOps.isExperimentalEnabled());
            return;
        }

        int deviceId = affinityManager.getDeviceForArray(x);
        requireSameDevice(y, deviceId, "second input");
        int previousDevice = affinityManager.getDeviceForCurrentThread();
        try {
            if (previousDevice != deviceId) {
                affinityManager.setDeviceForCurrentThread(deviceId);
            }
            if (z == null) {
                // Same allocation as the CPU executioner: the op's result type in x's shape.
                z = Nd4j.createUninitialized(opContext != null ? op.resultType(opContext) : op.resultType(),
                        x.shape());
                setZ(z, op, opContext);
            }
            requireSameDevice(z, deviceId, "output");
            executeTransformOnCurrentDevice(op, opContext, x, y, z);
        } finally {
            if (previousDevice != deviceId) {
                affinityManager.setDeviceForCurrentThread(previousDevice);
            }
        }
    }

    private void executeTransformOnCurrentDevice(
            TransformOp op, OpContext opContext, INDArray x, INDArray y, INDArray z) {
        op.validateDataTypes(opContext, nativeOps.isExperimentalEnabled());
        // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the call in
        // the op-coverage ledger).
        prepareLegacyOperands(Arrays.asList(x, y), z);
        nativeOps.clearLastError();
        if (y != null) {
            switch (op.getOpType()) {
                case TRANSFORM_BOOL:
                case PAIRWISE_BOOL:
                    LegacyOpExecution.pairwise(this, nativeOps, op, DynamicShapeSlot.LEGACY_PAIRWISE_BOOL, x, y, z);
                    break;
                case TRANSFORM_ANY:
                case TRANSFORM_FLOAT:
                case TRANSFORM_SAME:
                case TRANSFORM_STRICT:
                    LegacyOpExecution.pairwise(this, nativeOps, op, DynamicShapeSlot.LEGACY_PAIRWISE_TRANSFORM,
                            x, y, z);
                    break;
                default:
                    throw new UnsupportedOperationException(
                            "Unknown Vulkan pairwise transform type " + op.getOpType());
            }
        } else {
            switch (op.getOpType()) {
                case TRANSFORM_ANY:
                    LegacyOpExecution.transform(this, nativeOps, op, DynamicShapeSlot.LEGACY_TRANSFORM_ANY, x, z);
                    break;
                case TRANSFORM_FLOAT:
                    LegacyOpExecution.transform(this, nativeOps, op, DynamicShapeSlot.LEGACY_TRANSFORM_FLOAT, x, z);
                    break;
                case TRANSFORM_BOOL:
                    LegacyOpExecution.transform(this, nativeOps, op, DynamicShapeSlot.LEGACY_TRANSFORM_BOOL, x, z);
                    break;
                case TRANSFORM_SAME:
                    LegacyOpExecution.transform(this, nativeOps, op, DynamicShapeSlot.LEGACY_TRANSFORM_SAME, x, z);
                    break;
                case TRANSFORM_STRICT:
                    LegacyOpExecution.transform(this, nativeOps, op, DynamicShapeSlot.LEGACY_TRANSFORM_STRICT, x, z);
                    break;
                default:
                    throw new UnsupportedOperationException(
                            "Unknown Vulkan unary transform type " + op.getOpType());
            }
        }
        markDeviceWritten(Collections.singletonList(z));
    }

    private void requireSameDevice(INDArray array, int expectedDevice, String role) {
        if (array == null || array.isEmpty() || array.data() == null) {
            return;
        }
        int actualDevice = affinityManager.getDeviceForArray(array);
        if (actualDevice != expectedDevice) {
            throw new IllegalArgumentException(
                    "Vulkan operation " + role + " belongs to device " + actualDevice
                            + ", expected device " + expectedDevice);
        }
    }

    private int firstArrayDevice(List<INDArray> arrays) {
        if (arrays == null) {
            return -1;
        }
        for (INDArray array : arrays) {
            if (array != null && !array.isEmpty() && array.data() != null) {
                return affinityManager.getDeviceForArray(array);
            }
        }
        return -1;
    }

    private int customOpTargetDevice(CustomOp op) {
        int targetDevice = firstArrayDevice(op.outputArguments());
        return targetDevice >= 0 ? targetDevice : firstArrayDevice(op.inputArguments());
    }

    private void requireArraysOnDevice(
            List<INDArray> arrays, int expectedDevice, String role) {
        if (arrays == null) {
            return;
        }
        for (int index = 0; index < arrays.size(); index++) {
            requireSameDevice(arrays.get(index), expectedDevice, role + "[" + index + "]");
        }
    }

    private void requireCustomOpArraysOnDevice(CustomOp op, int expectedDevice) {
        requireArraysOnDevice(op.inputArguments(), expectedDevice, "input");
        requireArraysOnDevice(op.outputArguments(), expectedDevice, "output");
    }

    @Override
    public INDArray exec(@NonNull RandomOp op, @NonNull Random rng) {
        return executeRandom(op, null, rng);
    }

    private INDArray executeRandom(@NonNull RandomOp op, OpContext opContext,
                                   @NonNull Random rng) {
        INDArray x = getX(op, opContext);
        INDArray y = getY(op, opContext);
        INDArray z = getZ(op, opContext);
        if (z == null) {
            throw new IllegalArgumentException(
                    "Vulkan random execution requires an explicit output array");
        }
        if (op instanceof BaseRandomOp
                && ((BaseRandomOp) op).isTripleArgRngOp()
                && x == null && y == null) {
            // CUDA uses the output as both logical inputs for triple-argument
            // random kernels such as GaussianDistribution.
            x = z;
            y = z;
        }
        if (rng.getStatePointer() == null || rng.getStatePointer().isNull()) {
            throw new IllegalStateException(
                    "Vulkan random execution requires a NativeRandom state pointer");
        }

        int targetDevice = affinityManager.getDeviceForArray(z);
        requireSameDevice(x, targetDevice, "first random input");
        requireSameDevice(y, targetDevice, "second random input");
        int previousDevice = affinityManager.getDeviceForCurrentThread();

        try {
            if (previousDevice != targetDevice) {
                affinityManager.setDeviceForCurrentThread(targetDevice);
            }

            // ADR-0203 §7: the random wrapper through DeclarableOp::execute (which also records the call in
            // the op-coverage ledger), drawing from and advancing rng in place. The operands are execRandom3's
            // (x and y), execRandom2's (x) or execRandom's (none); native keeps the ones the op reads.
            INDArray randomY = x != null ? y : null;
            prepareLegacyOperands(Arrays.asList(x, randomY), z);
            nativeOps.clearLastError();
            LegacyOpExecution.random(this, nativeOps, op, x, randomY, z, rng);
            markDeviceWritten(Collections.singletonList(z));
            return z;
        } finally {
            if (previousDevice != targetDevice) {
                affinityManager.setDeviceForCurrentThread(previousDevice);
            }
        }
    }

    @Override
    public INDArray[] exec(@NonNull CustomOp op) {
        // Same RNG contract as CPU/CUDA: random ops draw from and advance Nd4j.getRandom()
        // in place (DefaultOpExecutioner.bindRandomGenerator); other ops never touch it.
        return executeCustom(op, Nd4j.getRandom());
    }

    private Map<Integer, INDArray> replicateCrossDeviceInputs(
            VulkanOpContext context, int targetDevice) {
        Map<Integer, INDArray> replicas = null;
        List<INDArray> inputs = context.getInputArrays();
        for (int index = 0; index < inputs.size(); index++) {
            INDArray input = inputs.get(index);
            if (input == null || input.isEmpty() || input.data() == null) {
                continue;
            }
            int actualDevice = affinityManager.getDeviceForArray(input);
            if (actualDevice != targetDevice) {
                INDArray replica = affinityManager.replicateToDevice(targetDevice, input);
                context.setInputArray(index, replica);
                if (replicas == null) {
                    replicas = new HashMap<>();
                }
                replicas.put(index, replica);
            }
        }
        return replicas;
    }

    private static void closeReplicas(Map<Integer, INDArray> replicas) {
        if (replicas == null || replicas.isEmpty()) {
            return;
        }
        RuntimeException failure = null;
        for (INDArray replica : replicas.values()) {
            try {
                if (replica != null && !replica.wasClosed()) {
                    replica.close();
                }
            } catch (RuntimeException e) {
                if (failure == null) {
                    failure = e;
                } else {
                    failure.addSuppressed(e);
                }
            }
        }
        if (failure != null) {
            throw failure;
        }
    }

    private INDArray[] executeCustom(CustomOp op, Random random) {
        int targetDevice = customOpTargetDevice(op);
        int previousDevice = affinityManager.getDeviceForCurrentThread();
        if (targetDevice >= 0) {
            requireArraysOnDevice(op.outputArguments(), targetDevice, "output");
        }

        String allocationContext = op.opName();
        Map<Integer, INDArray> tempReplicas = null;
        try {
            if (targetDevice >= 0 && previousDevice != targetDevice) {
                affinityManager.setDeviceForCurrentThread(targetDevice);
            }
            if (allocationContext != null) {
                nativeOps.setAllocationContext(allocationContext);
            }

            try (VulkanOpContext context =
                         new VulkanOpContext(VulkanRuntime.forNativeOps(nativeOps))) {
                op.setupOpContextFromCustomOp(context);
                if (targetDevice >= 0) {
                    tempReplicas = replicateCrossDeviceInputs(context, targetDevice);
                }
                boolean shapeOverride = initializeOutputs(op, context);
                if (shapeOverride) {
                    context.purgeForReuse();
                    op.setupOpContextFromCustomOp(context);
                    if (tempReplicas != null) {
                        for (Map.Entry<Integer, INDArray> entry : tempReplicas.entrySet()) {
                            context.setInputArray(entry.getKey(), entry.getValue());
                        }
                    }
                    context.shapeFunctionOverride(true);
                }
                context.markInplace(op.isInplaceCall());

                if (!op.isInplaceCall()) {
                    op.assertValidForExecution();
                }
                // Random ops advance `random` in place; other ops never touch it.
                int rngBinding = bindRandomGenerator(op, context, random);
                try {
                    return exec(op, context);
                } finally {
                    releaseRandomGenerator(context, rngBinding, random);
                }
            }
        } finally {
            try {
                closeReplicas(tempReplicas);
            } finally {
                try {
                    nativeOps.clearAllocationContext();
                } finally {
                    if (targetDevice >= 0 && previousDevice != targetDevice) {
                        affinityManager.setDeviceForCurrentThread(previousDevice);
                    }
                }
            }
        }
    }

    @Override
    public INDArray[] exec(@NonNull CustomOp op, @NonNull OpContext context) {
        VulkanOpContext vulkanContext = requireVulkanContext(context);
        int targetDevice = vulkanContext.targetDevice();
        int previousDevice = affinityManager.getDeviceForCurrentThread();
        requireArraysOnDevice(vulkanContext.getInputArrays(), targetDevice, "input");
        requireArraysOnDevice(vulkanContext.getOutputArrays(), targetDevice, "output");

        try {
            if (previousDevice != targetDevice) {
                affinityManager.setDeviceForCurrentThread(targetDevice);
            }

            long descriptorHash = op.opHash();
            getCustomOperations();
            CustomOpDescriptor descriptor = customOpsByHash.get(descriptorHash);
            if (descriptor == null) {
                throw new UnsupportedOperationException(
                        "No native descriptor is registered for hash " + descriptorHash
                                + " (operation " + op.opName() + ")");
            }

            prepareInputs(vulkanContext);
            prepareOutputs(vulkanContext);

            nativeOps.clearLastError();
            int status = nativeOps.execCustomOp2(null, descriptorHash,
                    vulkanContext.contextPointer());
            checkNativeError();
            if (status != 0) {
                throw new IllegalStateException(
                        "Vulkan execution failed for descriptor hash "
                                + descriptorHash + " with status " + status);
            }

            // An in-place call whose output dtype promoted away from its input (see
            // DeclarableOp::getZ) now holds a freshly-allocated native output instead of the input
            // it would otherwise alias; adopt it before deciding which arrays were device-written.
            publishInplaceDtypePromotion(op, vulkanContext);
            // Respect ops that explicitly registered a host-only write (e.g. checkpoint_offload_d2h,
            // get_seed) so a blind device-dirty tick does not overwrite the host buffer on read.
            if (op.isInplaceCall() && vulkanContext.getOutputArrays().isEmpty()) {
                markDeviceWrittenUnlessHostOnly(vulkanContext.getInputArrays(), Collections.emptyList());
            } else {
                markDeviceWrittenUnlessHostOnly(vulkanContext.getOutputArrays(), vulkanContext.getInputArrays());
            }
            publishRuntimeSizedOutputs(op, vulkanContext);
            return vulkanContext.getOutputArrays().toArray(new INDArray[0]);
        } finally {
            if (previousDevice != targetDevice) {
                affinityManager.setDeviceForCurrentThread(previousDevice);
            }
        }
    }

    private VulkanOpContext requireVulkanContext(OpContext context) {
        if (!(context instanceof VulkanOpContext)) {
            throw new IllegalArgumentException(
                    "Vulkan execution requires VulkanOpContext, got "
                            + context.getClass().getName());
        }
        VulkanOpContext vulkanContext = (VulkanOpContext) context;
        if (vulkanContext.nativeOpsAuthority() != nativeOps
                || vulkanContext.contextPointer().backendOwner().nativeOps() != nativeOps) {
            throw new IllegalArgumentException(
                    "VulkanOpContext belongs to a different native backend instance");
        }
        return vulkanContext;
    }

    private void prepareInputs(VulkanOpContext context) {
        prepareInputArrays(context.getInputArrays());
    }

    /**
     * A legacy call's operands get the coherence of a custom op's context arrays: inputs current on the
     * device, the output allocated there (its contents kept).
     */
    private void prepareLegacyOperands(List<INDArray> inputs, INDArray output) {
        prepareInputArrays(inputs);
        prepareOutputArrays(Collections.singletonList(output));
    }

    private void prepareInputArrays(List<INDArray> inputs) {
        if (inputs == null) {
            return;
        }
        for (INDArray input : inputs) {
            VulkanDataBuffer buffer = requireVulkanBuffer(input, "input");
            if (buffer != null) {
                buffer.syncToSpecial();
            }
        }
    }

    /**
     * Gives every output a device allocation without touching its contents. Like
     * the CPU and CUDA executioners, a caller-supplied output keeps its values: ops
     * such as scatter_nd accumulate into it, and an output view shares its buffer
     * with elements the op never writes. Outputs this executioner allocates for an
     * op that writes only part of them are zeroed in {@link #initializeOutputs}.
     */
    private void prepareOutputs(VulkanOpContext context) {
        prepareOutputArrays(context.getOutputArrays());
    }

    private void prepareOutputArrays(List<INDArray> outputs) {
        if (outputs == null) {
            return;
        }
        for (INDArray output : outputs) {
            VulkanDataBuffer buffer = requireVulkanBuffer(output, "output");
            if (buffer == null) {
                continue;
            }
            OpaqueDataBuffer opaque = buffer.opaqueBuffer();
            nativeOps.dbAllocateSpecialBuffer(opaque);
            if (output.length() > 0) {
                Pointer special = opaque.specialBuffer();
                if (special == null || special.isNull()) {
                    throw new IllegalStateException(
                            "Vulkan output has no device allocation");
                }
            }
        }
    }

    private VulkanDataBuffer requireVulkanBuffer(INDArray array, String role) {
        if (array == null || array.isEmpty()) {
            return null;
        }
        if (!(array.data() instanceof VulkanDataBuffer)) {
            throw new IllegalArgumentException(
                    "Vulkan " + role + " array uses "
                            + array.data().getClass().getName());
        }
        VulkanDataBuffer buffer = (VulkanDataBuffer) array.data();
        if (buffer.opaqueBuffer().backendOwner().nativeOps() != nativeOps) {
            throw new IllegalArgumentException(
                    "Vulkan " + role + " buffer belongs to a different backend");
        }
        return buffer;
    }

    private void markDeviceWritten(List<INDArray> arrays) {
        if (arrays == null) {
            return;
        }
        for (INDArray array : arrays) {
            VulkanDataBuffer buffer = requireVulkanBuffer(array, "result");
            if (buffer != null) {
                buffer.markDeviceDirty();
            }
        }
    }

    private void markDeviceWrittenUnlessHostOnly(List<INDArray> arrays, List<INDArray> inputs) {
        if (arrays == null) {
            return;
        }
        for (INDArray array : arrays) {
            VulkanDataBuffer buffer = requireVulkanBuffer(array, "result");
            if (buffer == null || buffer.isHostDirty()) {
                continue;
            }
            // Zero-copy view/identity ops (reshape, squeeze, permute, identity, ...) return an alias
            // of an input DataBuffer without running a device kernel. Native VulkanSegmentRecorder
            // already calls writeSpecial() (making isDeviceDirty() == true) on any buffer actually
            // written on the GPU, so an aliased buffer that is still host-actual (!isDeviceDirty())
            // was not modified on the device and must keep its host actuality intact.
            if (!buffer.isDeviceDirty() && aliasesAnyInput(buffer, inputs)) {
                continue;
            }
            buffer.markDeviceDirty();
        }
    }

    private boolean aliasesAnyInput(VulkanDataBuffer outputBuffer, List<INDArray> inputs) {
        if (inputs == null || inputs.isEmpty()) {
            return false;
        }
        Pointer outPointer = outputBuffer.opaqueBuffer();
        if (outPointer == null) {
            return false;
        }
        long targetAddress = outPointer.address();
        for (INDArray input : inputs) {
            if (input != null && input.data() instanceof VulkanDataBuffer) {
                VulkanDataBuffer inputBuffer = (VulkanDataBuffer) input.data();
                if (inputBuffer == outputBuffer) {
                    return true;
                }
                Pointer inPointer = inputBuffer.opaqueBuffer();
                if (inPointer != null && inPointer.address() == targetAddress) {
                    return true;
                }
            }
        }
        return false;
    }

    private boolean initializeOutputs(CustomOp op, VulkanOpContext context) {
        if (op.numOutputArguments() != 0 || op.isInplaceCall()) {
            return false;
        }

        List<DataBuffer> shapes = op.calculateOutputShape(context);
        if (shapes == null || shapes.isEmpty()) {
            throw new IllegalStateException(
                    "Descriptor " + op.opHash() + " returned no output shapes");
        }

        List<INDArray> inputs = op.inputArguments();
        for (DataBuffer shapeBuffer : shapes) {
            long[] shapeInfo = shapeBuffer.asLong();
            int inputIndex = ArrayOptionsHelper.getCopyOffsetInputIndex(shapeInfo);
            INDArray output;
            if (inputIndex >= 0 && inputs != null && inputIndex < inputs.size()) {
                INDArray input = inputs.get(inputIndex);
                output = new VulkanNDArray(
                        input.data(),
                        Shape.shape(shapeInfo),
                        Shape.stride(shapeInfo),
                        input.offset(),
                        Shape.elementWiseStride(shapeInfo),
                        Shape.order(shapeInfo),
                        Shape.dataType(shapeInfo),
                        true);
            } else {
                // A fresh allocation has no prior value to keep, so an op that
                // writes only part of its output starts from zeros.
                output = createFromDescriptor(shapeBuffer, op.requiresZeroedOutput());
            }
            op.addOutputArgument(output);
        }
        return true;
    }

    @Override
    public void commit() {
        OpaqueLaunchContext launchContext = nativeOps.defaultLaunchContext();
        if (launchContext == null || launchContext.isNull()) {
            throw new IllegalStateException("Vulkan backend returned no launch context");
        }
        Pointer executionStream = nativeOps.lcExecutionStream(launchContext);
        if (executionStream == null || executionStream.isNull()) {
            throw new IllegalStateException("Vulkan backend returned no execution stream");
        }

        // A pending native error belongs to the call that raised it, so leave it for
        // that caller to read (CUDA's commit does not touch the error state either).
        // Closing an OpaqueNDArray commits, and clearing here erased the error of the
        // op that had just run before its caller could check it.
        int status = nativeOps.streamSynchronize(executionStream);
        if (status != 1) {
            String message = nativeOps.lastErrorMessage();
            nativeOps.clearLastError();
            throw new IllegalStateException(
                    "Vulkan execution-stream synchronization failed with status " + status + ": " + message);
        }
    }

    @Override
    public ExecutionerType type() {
        return ExecutionerType.VULKAN;
    }

    @Override
    public TADManager getTADManager() {
        return tadManager;
    }

    @Override
    public OpContext buildContext() {
        return new VulkanOpContext(VulkanRuntime.forNativeOps(nativeOps));
    }

    @Override
    public INDArrayStatistics inspectArray(INDArray array) {
        if (array != null && !array.isEmpty()) {
            VulkanDataBuffer buffer = requireVulkanBuffer(array, "inspectArray");
            if (buffer != null) {
                buffer.syncToPrimary();
            }
        }
        return Nd4j.getStatsProvider().inspectArray(array);
    }

    @Override
    public synchronized void refreshCustomOperations() {
        customOps = null;
        customOpsByHash = null;
    }

    @Override
    public synchronized Map<String, CustomOpDescriptor> getCustomOperations() {
        if (customOps != null) {
            return customOps;
        }

        String serialized = nativeOps.getAllCustomOps();
        if (serialized == null || serialized.isEmpty()) {
            log.warn("No native custom operations are available");
            customOpsByHash = Collections.emptyMap();
            customOps = Collections.emptyMap();
            return customOps;
        }

        Map<String, CustomOpDescriptor> descriptors = new HashMap<>();
        Map<Long, CustomOpDescriptor> descriptorsByHash = new HashMap<>();
        Map<Long, String> descriptorNamesByHash = new HashMap<>();
        for (String entry : serialized.split(";")) {
            if (entry == null || entry.isEmpty()) {
                continue;
            }

            String[] fields = entry.split(":");
            if (fields.length < 7) {
                throw new IllegalStateException("Malformed native custom-op descriptor: " + entry);
            }

            String opName = fields[0];
            CustomOpDescriptor descriptor = CustomOpDescriptor.builder()
                    .hash(Long.parseLong(fields[1]))
                    .numInputs(Integer.parseInt(fields[2]))
                    .numOutputs(Integer.parseInt(fields[3]))
                    .allowsInplace(Integer.parseInt(fields[4]) == 1)
                    .numTArgs(Integer.parseInt(fields[5]))
                    .numIArgs(Integer.parseInt(fields[6]))
                    .build();
            CustomOpDescriptor previous = descriptorsByHash.putIfAbsent(
                    descriptor.getHash(), descriptor);
            String previousName = descriptorNamesByHash.putIfAbsent(
                    descriptor.getHash(), opName);
            if (previous != null && !sameDescriptorSignature(previous, descriptor)) {
                throw new IllegalStateException(
                        "Native custom-op hash collision " + descriptor.getHash()
                                + " between " + previousName + " and " + opName);
            }
            descriptors.put(opName, descriptor);
        }

        customOpsByHash = Collections.unmodifiableMap(descriptorsByHash);
        customOps = Collections.unmodifiableMap(descriptors);
        return customOps;
    }

    private static boolean sameDescriptorSignature(
            CustomOpDescriptor left, CustomOpDescriptor right) {
        return left.getNumInputs() == right.getNumInputs()
                && left.getNumOutputs() == right.getNumOutputs()
                && left.isAllowsInplace() == right.isAllowsInplace()
                && left.getNumTArgs() == right.getNumTArgs()
                && left.getNumIArgs() == right.getNumIArgs();
    }

    @Override
    public List<DataBuffer> calculateOutputShape(@NonNull CustomOp op) {
        int targetDevice = customOpTargetDevice(op);
        int previousDevice = affinityManager.getDeviceForCurrentThread();
        if (targetDevice >= 0) {
            requireArraysOnDevice(op.outputArguments(), targetDevice, "output");
        }

        String allocationContext = op.opName();
        Map<Integer, INDArray> tempReplicas = null;
        try {
            if (targetDevice >= 0 && previousDevice != targetDevice) {
                affinityManager.setDeviceForCurrentThread(targetDevice);
            }
            if (allocationContext != null) {
                nativeOps.setAllocationContext(allocationContext);
            }

            try (VulkanOpContext context =
                         new VulkanOpContext(VulkanRuntime.forNativeOps(nativeOps))) {
                op.setupOpContextFromCustomOp(context);
                if (targetDevice >= 0) {
                    tempReplicas = replicateCrossDeviceInputs(context, targetDevice);
                }
                return calculateOutputShape(op, context);
            }
        } finally {
            try {
                closeReplicas(tempReplicas);
            } finally {
                try {
                    nativeOps.clearAllocationContext();
                } finally {
                    if (targetDevice >= 0 && previousDevice != targetDevice) {
                        affinityManager.setDeviceForCurrentThread(previousDevice);
                    }
                }
            }
        }
    }

    @Override
    public List<DataBuffer> calculateOutputShape(
            @NonNull CustomOp op, @NonNull OpContext opContext) {
        VulkanOpContext context = requireVulkanContext(opContext);
        int targetDevice = context.targetDevice();
        int previousDevice = affinityManager.getDeviceForCurrentThread();
        requireArraysOnDevice(context.getInputArrays(), targetDevice, "input");
        requireArraysOnDevice(context.getOutputArrays(), targetDevice, "output");

        try {
            if (previousDevice != targetDevice) {
                affinityManager.setDeviceForCurrentThread(targetDevice);
            }
            return calculateOutputShapeOnCurrentDevice(op, context);
        } finally {
            if (previousDevice != targetDevice) {
                affinityManager.setDeviceForCurrentThread(previousDevice);
            }
        }
    }

    private List<DataBuffer> calculateOutputShapeOnCurrentDevice(
            CustomOp op, VulkanOpContext context) {
        nativeOps.clearLastError();
        OpaqueShapeList shapeList =
                nativeOps.calculateOutputShapes2(null, op.opHash(), context.contextPointer());
        List<DataBuffer> result = new ArrayList<>();
        try {
            // A failed shape function can still hand back a list container; release it on every exit.
            checkNativeError();
            if (shapeList == null || shapeList.isNull()) {
                throw new IllegalStateException(
                        "Vulkan shape inference returned no shape list for descriptor "
                                + op.opHash());
            }
            long size = nativeOps.getShapeListSize(shapeList);
            if (size < 0 || size > Integer.MAX_VALUE) {
                throw new IllegalStateException(
                        "Invalid Vulkan shape-list size " + size + " for descriptor "
                                + op.opHash());
            }
            for (long index = 0; index < size; index++) {
                LongPointer pointer = nativeOps.getShape(shapeList, index);
                if (pointer == null || pointer.isNull()) {
                    throw new IllegalStateException(
                            "Null output shape " + index + " for descriptor " + op.opHash());
                }
                int length = Shape.shapeInfoLength(Math.toIntExact(pointer.get(0)));
                long[] shapeInfo = new long[length];
                pointer.capacity(length).get(shapeInfo, 0, length);
                result.add(internShapeInfo(shapeInfo));
            }
            return result;
        } finally {
            if (shapeList != null && !shapeList.isNull()) {
                nativeOps.deleteShapeList(shapeList);
            }
        }
    }

    @Override
    public Properties getEnvironmentInformation() {
        Properties properties = super.getEnvironmentInformation();
        properties.put("backend", "Vulkan");
        properties.put("blas.vendor", "Vulkan device kernels");
        properties.put("devices", nativeOps.getAvailableDevices());
        return properties;
    }

    @Override
    public String getString(DataBuffer buffer, long index) {
        if (!(buffer instanceof VulkanDataBuffer)) {
            throw new IllegalArgumentException(
                    "Expected VulkanDataBuffer but received " + buffer.getClass().getName());
        }
        return ((VulkanDataBuffer) buffer).getString(index);
    }

    @Override
    public DataBuffer createShapeInfo(
            long[] shape, long[] stride, long elementWiseStride, char order, DataType dataType, boolean empty) {
        long extras = ArrayOptionsHelper.composeTypicalChecks(
                empty, dataType, false, false, false, false, false);
        return createShapeInfo(shape, stride, elementWiseStride, order, dataType, extras);
    }

    @Override
    public DataBuffer createShapeInfo(
            long[] shape, long[] stride, long elementWiseStride, char order,
            DataType dataType, boolean empty, boolean view) {
        long extras = ArrayOptionsHelper.composeTypicalChecks(
                empty, dataType, false, false, view, false, false);
        return createShapeInfo(shape, stride, elementWiseStride, order, dataType, extras);
    }

    @Override
    public DataBuffer createShapeInfo(
            long[] shape, long[] stride, long elementWiseStride, char order,
            DataType dataType, long extras) {
        nativeOps.clearLastError();
        OpaqueConstantShapeBuffer shapeBuffer;
        // shapeBufferEx builds its descriptor from copies of shape and stride
        try (LongPointer shapePointer = new LongPointer(shape);
             LongPointer stridePointer = new LongPointer(stride)) {
            shapeBuffer = nativeOps.shapeBufferEx(
                    shape.length,
                    shapePointer,
                    stridePointer,
                    dataType.toInt(),
                    order,
                    elementWiseStride,
                    extras);
        }
        checkNativeError();
        if (shapeBuffer == null || shapeBuffer.isNull()) {
            throw new IllegalStateException("shapeBufferEx returned no shape buffer for shape "
                    + Arrays.toString(shape));
        }

        // The native buffer is only the source of the content: the native shape cache can be cleared.
        int length = Shape.shapeInfoLength(shape.length);
        long[] shapeInfo = new long[length];
        new LongPointer(nativeOps.getConstantShapeBufferPrimary(shapeBuffer))
                .capacity(length).get(shapeInfo, 0, length);
        return internShapeInfo(shapeInfo);
    }

    /**
     * Returns the current device's constant buffer holding exactly {@code shapeInfo}, creating it on the
     * first request for that content.
     *
     * @param shapeInfo complete shape info; must not be modified after this call, since a new entry is
     *                  keyed by it
     */
    private DataBuffer internShapeInfo(long[] shapeInfo) {
        Map<ArrayDescriptor, DataBuffer> deviceShapeInfos = shapeInfos.computeIfAbsent(
                affinityManager.getDeviceForCurrentThread(), device -> new ConcurrentHashMap<>());
        ArrayDescriptor key = new ArrayDescriptor(shapeInfo, DataType.INT64);
        DataBuffer cached = deviceShapeInfos.get(key);
        return cached != null ? cached : deviceShapeInfos.computeIfAbsent(key, content -> {
            DataBuffer buffer = dataBufferFactory.createLong(shapeInfo);
            buffer.setConstant(true);
            return buffer;
        });
    }

    @Override
    public TadPack tadShapeInfoAndOffsets(INDArray array, long[] dimensions) {
        nativeOps.clearLastError();
        OpaqueTadPack nativePack;
        // tadForDimensions copies the axes, so the pointer can be freed right after the call
        try (LongPointer dims = new LongPointer(ArrayUtil.toLongArray(dimensions))) {
            nativePack = nativeOps.tadOnlyShapeInfo(
                    array.shapeInfoDataBuffer().opaqueBuffer(), dims, dimensions.length);
        }
        checkNativeError();
        if (nativePack == null || nativePack.isNull()) {
            throw new IllegalStateException("tadOnlyShapeInfo returned no TAD pack for dimensions "
                    + Arrays.toString(dimensions));
        }

        return tadPacks.computeIfAbsent(nativePack.address(), address -> {
            LongPointer primaryShape = nativeOps.getPrimaryShapeInfo(nativePack).retainReference();
            LongPointer specialShape = nativeOps.getSpecialShapeInfo(nativePack).retainReference();
            LongPointer primaryOffsets = nativeOps.getPrimaryOffsets(nativePack).retainReference();
            LongPointer specialOffsets = nativeOps.getSpecialOffsets(nativePack).retainReference();

            VulkanDataBuffer shapeInfo = new VulkanDataBuffer(
                    DataType.INT64,
                    primaryShape,
                    specialShape,
                    null,
                    nativeOps.getShapeInfoLength(nativePack));
            VulkanDataBuffer offsets = new VulkanDataBuffer(
                    DataType.INT64,
                    primaryOffsets,
                    specialOffsets,
                    null,
                    nativeOps.getNumberOfTads(nativePack));
            shapeInfo.setConstant(true);
            offsets.setConstant(true);
            return new TadPack(shapeInfo, offsets);
        });
    }

    @Override
    public INDArray createFromDescriptor(DataBuffer shapeInformation) {
        return createFromDescriptor(shapeInformation, false);
    }

    private INDArray createFromDescriptor(DataBuffer shapeInformation, boolean zeroed) {
        // Allocate outputs from the descriptor's shape, not its input-view strides or flags.
        shapeInformation = Shape.allocationShapeInfo(shapeInformation);
        long[] shapeInfo = shapeInformation.asLong();
        VulkanNDArray array = new VulkanNDArray();
        array.setShapeInfoDataBuffer(shapeInformation);
        DataType dataType = Shape.dataType(shapeInfo);
        // Empty descriptors carry their shape and dtype in shape info and have no data buffer.
        if (!Shape.isEmpty(shapeInfo)) {
            MemoryWorkspace workspace = VulkanRuntime.getInstance().memoryManager().getCurrentWorkspace();
            array.setData(dataBufferFactory.create(dataType, Shape.length(shapeInfo), zeroed, workspace));
        }
        return array;
    }

    @Override
    public DataBuffer createConstantBuffer(long[] values, DataType desiredType) {
        nativeOps.clearLastError();
        OpaqueConstantDataBuffer constant = nativeOps.constantBufferLong(
                desiredType.toInt(), new LongPointer(values), values.length);
        constant.retainReference();
        checkNativeError();

        VulkanDataBuffer buffer = new VulkanDataBuffer(
                desiredType,
                nativeOps.getConstantDataBufferPrimary(constant),
                nativeOps.getConstantDataBufferSpecial(constant),
                null,
                values.length);
        buffer.setConstant(true);
        return buffer;
    }

    @Override
    public DataBuffer createConstantBuffer(double[] values, DataType desiredType) {
        nativeOps.clearLastError();
        OpaqueConstantDataBuffer constant = nativeOps.constantBufferDouble(
                desiredType.toInt(), new DoublePointer(values), values.length);
        constant.retainReference();
        checkNativeError();

        VulkanDataBuffer buffer = new VulkanDataBuffer(
                desiredType,
                nativeOps.getConstantDataBufferPrimary(constant),
                nativeOps.getConstantDataBufferSpecial(constant),
                null,
                values.length);
        buffer.setConstant(true);
        return buffer;
    }
}
