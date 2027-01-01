/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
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


import lombok.Getter;
import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import lombok.val;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.PointerPointer;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.common.base.Preconditions;
import org.nd4j.common.config.ND4JEnvironmentVars;
import org.nd4j.common.primitives.AtomicBoolean;
import org.nd4j.common.primitives.Optional;
import org.nd4j.common.primitives.Pair;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.environment.Nd4jEnvironment;
import org.nd4j.linalg.api.ndarray.INDArray;
import java.lang.ref.Reference;
import org.nd4j.linalg.api.ndarray.INDArrayStatistics;
import org.nd4j.linalg.api.ops.*;
import org.nd4j.linalg.api.ops.executioner.DefaultOpExecutioner;
import org.nd4j.linalg.api.ops.executioner.LegacyOpExecution;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.impl.transforms.any.Assign;
import org.nd4j.linalg.api.ops.impl.transforms.any.IsMax;
import org.nd4j.linalg.api.ops.performance.PerformanceTracker;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.TadPack;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.cache.ConstantHandler;
import org.nd4j.linalg.cache.TADManager;
import org.nd4j.linalg.cpu.nativecpu.CpuTADManager;
import org.nd4j.linalg.cpu.nativecpu.NDArray;
import org.nd4j.linalg.cpu.nativecpu.buffer.BaseCpuDataBuffer;
import org.nd4j.linalg.cpu.nativecpu.buffer.LongBuffer;
import org.nd4j.linalg.cpu.nativecpu.buffer.Utf16Buffer;
import org.nd4j.linalg.cpu.nativecpu.buffer.Utf32Buffer;
import org.nd4j.linalg.cpu.nativecpu.buffer.Utf8Buffer;
import org.nd4j.linalg.cpu.nativecpu.rng.CpuNativeRandom;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.exception.ND4JOpExceptionUtils;
import org.nd4j.linalg.exception.ND4JOpProfilerException;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeBufferOwner;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueConstantShapeBuffer;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.OpaqueNDArray;
import org.nd4j.nativeblas.OpaqueTadPack;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

@Slf4j
public class NativeOpExecutioner extends DefaultOpExecutioner {
    private ConstantHandler constantHandler = Nd4j.getConstantHandler();
    @Getter
    private CpuTADManager tadManager = new CpuTADManager();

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

    protected Map<String, CustomOpDescriptor> customOps = null;

    protected ThreadLocal<PointerPointer> extraz = new ThreadLocal<>();

    protected AtomicBoolean experimentalMode = new AtomicBoolean(false);

    // For multi-backend support: allow using a specific NativeOps instance and its exact owner
    protected NativeOps nativeOps;
    protected NativeBufferOwner cpuBackendOwner;
    protected boolean isSecondaryBackend = false;

    /**
     * Default constructor - uses getNativeOps() singleton.
     * This is the normal path when CPU is the primary backend.
     */
    public NativeOpExecutioner() {
        this(Nd4j.getNativeOps(), false);
    }

    /**
     * Constructor for secondary backend instantiation.
     * Use this when CPU is being loaded as a fallback alongside CUDA.
     *
     * @param nativeOps the NativeOps instance for CPU backend
     * @param isSecondary true if this is a secondary (non-primary) backend
     */
    public NativeOpExecutioner(NativeOps nativeOps, boolean isSecondary) {
        this.nativeOps = nativeOps;
        this.isSecondaryBackend = isSecondary;

        // For secondary backend, we can't use Nd4j.getConstantHandler() as it returns CUDA's
        // Instead we need to manage our own constant handling or pass it in
        if (!isSecondary) {
            this.constantHandler = Nd4j.getConstantHandler();
        }

        tadManager.init(nativeOps, constantHandler);
        experimentalMode.set(nativeOps.isExperimentalEnabled());

        // filling vars for possible overrides
        val env = System.getenv(ND4JEnvironmentVars.ND4J_MKL_FALLBACK);
        if (env != null) {
            // in this case we just disable mkl-dnn globally
        }

        if (isSecondary) {
            MultiBackendNativeOpsHolder.getInstance().registerPreloadedBackend(DeviceType.CPU, nativeOps);
            this.cpuBackendOwner = MultiBackendNativeOpsHolder.getInstance().getOwnerForNativeOps(nativeOps);
            log.info("NativeOpExecutioner initialized as secondary backend for CPU fallback");
        }
    }

    /**
     * Get the exact NativeBufferOwner for this executioner (CPU when running as secondary backend).
     */
    protected NativeBufferOwner getCpuBackendOwner() {
        if (cpuBackendOwner != null) {
            return cpuBackendOwner;
        }
        if (isSecondaryBackend) {
            NativeOps ops = getNativeOps();
            MultiBackendNativeOpsHolder.getInstance().registerPreloadedBackend(DeviceType.CPU, ops);
            cpuBackendOwner = MultiBackendNativeOpsHolder.getInstance().getOwnerForNativeOps(ops);
            return cpuBackendOwner;
        }
        return OpaqueDataBuffer.primaryOwner();
    }

    /**
     * Get the NativeOps instance for this executioner.
     * Returns the instance-specific NativeOps rather than the global singleton.
     */
    protected NativeOps getNativeOps() {
        return nativeOps != null ? nativeOps : Nd4j.getNativeOps();
    }

    /**
     * Check if this executioner is running as a secondary backend.
     */
    public boolean isSecondaryBackend() {
        return isSecondaryBackend;
    }

    @Override
    public INDArray exec(Op op) {
        return exec(op, null);
    }

    @Override
    public INDArray exec(Op op, OpContext opContext) {
        checkForCompression(op);
        if (op instanceof ScalarOp) {
            exec((ScalarOp) op, opContext);
        } else if (op instanceof TransformOp) {
            exec((TransformOp) op, opContext);
        } else if (op instanceof ReduceOp) {
            exec((ReduceOp) op, opContext);
        } else if (op instanceof IndexAccumulation) {
            exec((IndexAccumulation) op, opContext);
        } else if (op instanceof BroadcastOp) {
            exec((BroadcastOp) op, opContext);
        } else if (op instanceof RandomOp) {
            exec((RandomOp) op, opContext, Nd4j.getRandom());
        } else {
            long start = profilingConfigurableHookIn(op, opContext);
            profilingConfigurableHookOut(op, opContext, start);
            // Periodic TAD cache cleanup to prevent memory leaks
            getNativeOps().checkAndCleanupCaches();
        }
        return getZ(op, opContext);
    }


    @Override
    public INDArray exec(IndexAccumulation op) {
        return exec(op, null);
    }

    public INDArray exec(IndexAccumulation op, OpContext oc) {
        checkForCompression(op);
        getNativeOps().clearLastError();
        INDArray x = getX(op, oc);
        INDArray z = getZ(op, oc);
        if (extraz.get() == null)
            extraz.set(new PointerPointer(32));

        INDArray dimArray = op.dimensions();
        long[] dimLong = null;
        if (dimArray != null && dimArray.data() != null) {
            dimLong = dimArray.toLongVector();
        }
        // Normalize negative axes first, then check for "reduce all"
        dimLong = Shape.normalizeAxis(x.rank(), dimLong);
        if (Shape.wholeArrayDimension(dimLong)) {
            dimLong = new long[0];
        }
        val dimension = dimLong;

        // x.isEmpty() with a reduced axis of size 0 is NOT an error: the native
        // IndexReduce<X,Z>::exec (loops/cpu/indexreduce.hpp) answers an EMPTY-typed x by
        // storing every z slot's startingIndexValue ("no match", -1) directly -- the same
        // "no match" sentinel a non-empty slice with no match already stores. Rejecting it
        // here diverges from that native contract instead of relying on it.
        boolean keepDims = op.isKeepDims();
        long[] retShape = Shape.reductionShape(x, dimension, true, keepDims);

        if(z == null || x == z) {
            val ret = Nd4j.createUninitialized(DataType.INT64, retShape);

            setZ(ret, op, oc);
            z = ret;
        } else if(!Arrays.equals(retShape, z.shape())) {
            throw new IllegalStateException("Z array shape does not match expected return type for op " + op
                    + ": expected shape " + Arrays.toString(retShape) + ", z.shape()=" + Arrays.toString(z.shape()));
        }

        op.validateDataTypes();

        // x.isEmpty() skips the TAD lookup entirely (see the comment above): tadManager's
        // native tadOnlyShapeInfo call throws "Cannot create TADs for empty array"
        // unconditionally, so calling it here for an empty x would fail before the native
        // execIndexReduce/execIndexReduceScalar dispatch below ever gets a chance to hit its
        // own EMPTY-typed short-circuit (loops/cpu/indexreduce.hpp IndexReduce<X,Z>::exec).
        DataBuffer tadShapeInfoBuffer = null;
        Pointer hostTadShapeInfo = null;
        Pointer hostTadOffsets = null;
        if (!x.isEmpty()) {
            Pair<DataBuffer, DataBuffer> tadBuffers = tadManager.getTADOnlyShapeInfo(x, dimension);
            tadShapeInfoBuffer = tadBuffers.getFirst();
            hostTadShapeInfo = tadShapeInfoBuffer.addressPointer();

            DataBuffer offsets = tadBuffers.getSecond();
            hostTadOffsets = offsets == null ? null : offsets.addressPointer();
        }

        long st = tadShapeInfoBuffer == null ? profilingConfigurableHookIn(op)
                : profilingConfigurableHookIn(op, tadShapeInfoBuffer);

        // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the
        // call in the op-coverage ledger). Empty dimensions reduce every dimension.
        try {
            LegacyOpExecution.reduce(this, getNativeOps(), op, DynamicShapeSlot.LEGACY_INDEX_REDUCE, x, z,
                    dimension, keepDims);
        } catch (RuntimeException e) {
            DifferentialFunction differentialFunction = (DifferentialFunction) op;
            StringBuilder errorMessage = new StringBuilder();
            errorMessage.append("Op [").append(op.getClass().getSimpleName()).append("] execution failed\n");
            errorMessage.append("Inputs:\n");
            errorMessage.append("X:\n");
            errorMessage.append(x);
            errorMessage.append("\n");
            errorMessage.append("Z:\n");
            errorMessage.append(z);
            errorMessage.append("\n");
            errorMessage.append(e.getMessage());
            errorMessage.append(differentialFunction.debugInfo());
            throw new RuntimeException(errorMessage.toString(), e);
        }
        profilingConfigurableHookOut(op, oc, st);

        // Clear TAD and Shape caches to prevent memory leaks (matches CUDA backend pattern)
        // IndexAccumulation operations use TAD heavily and must clean up cached TAD packs
        getNativeOps().checkAndCleanupCaches();

        return getZ(op, oc);
    }

    @Override
    public INDArray exec(Variance op) {
        return exec((ReduceOp) op);
    }

    @Override
    public INDArray exec(ReduceOp op) {
        return exec(op, null);
    }

    public INDArray exec(ReduceOp op, OpContext oc) {
        INDArray x = getX(op, oc);
        INDArray y = getY(op, oc);
        INDArray z = getZ(op, oc);
        Preconditions.checkNotNull(x, "Op.x() cannot be null: Was null for op %s", op);
        getNativeOps().clearLastError();
        long st = profilingConfigurableHookIn(op, oc);
        op.validateDataTypes(oc);

        // Empty input arrays are NOT special-cased here. This used to allocate z and
        // write 0.0 directly in Java without ever calling native - correct only for Sum,
        // but wrong for Max (-inf), Min (+inf), Prod (1), and any other reduction with a
        // non-zero identity. Native already knows the correct per-op identity for empty
        // input and does not dereference x's buffer to compute it: see
        // loops/cpu/reduce/{reduce_same,reduce_float,reduce_bool,reduce_long}.hpp, which
        // check shape::isEmptyConst(xShapeInfo) / ArrayOptions::arrayType(xShapeInfo) ==
        // EMPTY and write OpType::startingValue(x) (startingValue never reads x's data).
        // OpaqueNDArray.fromINDArray() also already passes a null/empty buffer through
        // safely whenever the EMPTY shape bit is set. So empty x flows through the normal
        // shape-computation and native-dispatch path below, exactly as CudaExecutioner does
        // for empty x (see CudaExecutioner#exec(ReduceOp,OpContext) around the
        // BaseReduceBoolOp empty special case and the x.shapeInfoDataBuffer()/null-offsets
        // TAD substitution) - it is not short-circuited to a hardcoded identity in Java.

        if(op instanceof BaseReduceOp && ((BaseReduceOp)op).isEmptyReduce()) {
            //Edge case for TF import compatibility: [x,y].reduce(empty) = [x,y]
            //Note that "empty" axis is NOT the same as length 0, as in INDArray.sum(new int[0]), which means "all dimensions"
            if(z != null) {
                if(!x.isScalar() && !z.isScalar())
                    Preconditions.checkState(x.equalShapes(z), "For empty reductions, result (z) array must have same shape as x shape." +
                            " Got: x=%ndShape, z=%ndShape", x, z);
                //assign will crash if z < x. Just return empty z.
                if(z.length() < x.length()) {
                    profilingConfigurableHookOut(op, oc, st);
                    return z;
                }


                z.assign(x);
                profilingConfigurableHookOut(op, oc, st);
                return z;
            } else {
                setZ(x.dup(), op, oc);
                profilingConfigurableHookOut(op, oc, st);
                return z;
            }
        }

        INDArray dimArray = op.dimensions();
        long[] dimLong = null;
        if (dimArray != null && dimArray.data() != null) {
            dimLong = dimArray.toLongVector();
        }
        // Normalize negative axes first (e.g., -1 → rank-1) per NumPy/ONNX convention,
        // THEN check for "reduce all" sentinel (null/empty).
        dimLong = Shape.normalizeAxis(x.rank(), dimLong);
        if (Shape.wholeArrayDimension(dimLong)) {
            dimLong = new long[0];
        }
        val dimension = dimLong;
        if (extraz.get() == null)
            extraz.set(new PointerPointer(32));

        boolean keepDims = op.isKeepDims();
        long[] retShape = Shape.reductionShape(x, dimension, true, keepDims);


        // REMOVED: The noOp optimization was too fragile and caused bugs when:
        // 1. Sentinel values (MAX_VALUE, -1) weren't consistently recognized
        // 2. Whole-array reductions were incorrectly short-circuited
        // The actual reduction kernels handle all cases correctly, so let them do the work.

        /**
         * This is the result array.
         * We create it only if we hadn't provided it before
         */
        INDArray ret;
        if (z == null || z == x) {
            if (op.isComplexAccumulation()) {
                long xT = x.tensorsAlongDimension(dimension);
                long yT = y.tensorsAlongDimension(dimension);

                ret = Nd4j.create(op.resultType(), new long[]{xT, yT});
            } else {
                if (y != null) {

                    //2 options here: either pairwise, equal sizes - OR every X TAD vs. entirety of Y
                    if(x.length() == y.length()) {
                        //Pairwise
                        if (x.tensorsAlongDimension(dimension) != y.tensorsAlongDimension(dimension)) {
                            throw new ND4JIllegalStateException("Number of TADs along dimension don't match: (x shape = " +
                                    Arrays.toString(x.shape()) + ", y shape = " + Arrays.toString(y.shape()) +
                                    ", dimension = " + Arrays.toString(dimension) + ")");
                        }
                        //reduce ops can have second inputs as axes
                    } else if(!(op instanceof ReduceOp)) {
                        //Every X TAD vs. entirety of Y
                        val xTADSize = x.length() / x.tensorsAlongDimension(dimension);

                        if (xTADSize != y.length()) {
                            throw new ND4JIllegalStateException("Size of TADs along dimension don't match for pairwise execution:" +
                                    " (x TAD size = " + xTADSize + ", y size = " + y.length());
                        }
                    }
                }

                DataType dt = oc != null ? op.resultType(oc) : op.resultType();
                ret = Nd4j.create(dt, retShape);

            }
            setZ(ret, op, oc);
            z = ret;
        } else {
            ret = z;
        }


        /**
         * Note because dimension arrays don't change,
         * we use an {@link ConstantHandler} which knows how to reserve memory
         * for immutable buffers for the dimensions.
         * This gives us a pointer which is passed around in libnd4j.
         */
        // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the
        // call in the op-coverage ledger). Empty dimensions reduce every dimension.
        int reduceFamily = -1;
        if (!(op instanceof Variance) && !(y != null && op.getOpType() == Op.Type.REDUCE3)) {
            switch (op.getOpType()) {
                case REDUCE_FLOAT:
                    reduceFamily = DynamicShapeSlot.LEGACY_REDUCE_FLOAT;
                    break;
                case REDUCE_SAME:
                    reduceFamily = DynamicShapeSlot.LEGACY_REDUCE_SAME;
                    break;
                case REDUCE_BOOL:
                    reduceFamily = DynamicShapeSlot.LEGACY_REDUCE_BOOL;
                    break;
                case REDUCE_LONG:
                    reduceFamily = DynamicShapeSlot.LEGACY_REDUCE_LONG;
                    break;
                default:
                    throw new UnsupportedOperationException("Unsupported op used in reduce: " + op.getOpType());
            }
        }
        try {
            if (op instanceof Variance) {
                LegacyOpExecution.summaryStats(this, getNativeOps(), op, x, z, dimension, keepDims,
                        ((Variance) op).isBiasCorrected());
            } else if (y != null && op.getOpType() == Op.Type.REDUCE3) {
                // Pairwise reduction like the similarity of two arrays; all pairs for a complex accumulation.
                LegacyOpExecution.reduce3(this, getNativeOps(), op, x, y, z, dimension,
                        op.isComplexAccumulation());
            } else {
                LegacyOpExecution.reduce(this, getNativeOps(), op, reduceFamily, x, z, dimension, keepDims);
            }
        } catch (RuntimeException e) {
            String str = opInfoString(op, Optional.of(dimension));
            DifferentialFunction differentialFunction = (DifferentialFunction) op;
            throw new RuntimeException("Native AccumulationOp execution failed: " + str + "\n" + e.getMessage()
                    + differentialFunction.debugInfo(), e);
        }
        profilingConfigurableHookOut(op, oc, st);

        // Clear TAD and Shape caches to prevent memory leaks (matches CUDA backend pattern)
        // TAD packs accumulate during reduce operations and must be cleaned up
        getNativeOps().checkAndCleanupCaches();

        return getZ(op, oc);
    }

    /**
     * ScalarOp execution
     * @param op Op to execute
     */
    private void invokeScalarAlongDimension(ScalarOp op) {
        invokeScalarAlongDimension(op, null);
    }

    /** The scalar operand of a scalar op: its scalar, or the context's second input. */
    private INDArray scalarOperand(ScalarOp op, OpContext oc) {
        INDArray scalar = op.scalar();
        if (scalar == null) {
            scalar = getY(op, oc);
        }
        if (scalar == null) {
            throw new ND4JIllegalStateException("Scalar op " + op.opName() + " has no scalar operand");
        }
        return scalar;
    }

    private void invokeScalarAlongDimension(ScalarOp op, OpContext oc) {
        INDArray scalars = getY(op, oc);
        if (scalars == null) {
            throw new ND4JIllegalStateException("Scalar op " + op.opName() + " along dimensions has no scalars operand");
        }
        INDArray x = getX(op, oc);
        INDArray dimArray = op.dimensions();
        long[] dimension = dimArray != null && dimArray.data() != null
                ? Shape.normalizeAxis(x.rank(), dimArray.toLongVector())
                : new long[0];
        // ADR-0203 §7: the wrapper converts x, the scalars and z to the compute type narrowing none of them
        // (ScalarOperandTypes.h) and runs execScalarTad's kernel; one scalar per TAD of x over the dimensions.
        try {
            LegacyOpExecution.scalarAlongDimensions(this, getNativeOps(), op, legacyScalarFamily(op), x, scalars,
                    getZ(op, oc), dimension);
        } catch (RuntimeException e) {
            String str = opInfoString(op, Optional.of(dimension));
            DifferentialFunction differentialFunction = (DifferentialFunction) op;
            throw new RuntimeException("Native  execution exec failed: " + str + differentialFunction.debugInfo()
                    + e.getMessage(), e);
        }
    }

    /** The legacy family of a scalar op: scalar or scalar bool. */
    private static int legacyScalarFamily(ScalarOp op) {
        switch (op.getOpType()) {
            case SCALAR:
                return DynamicShapeSlot.LEGACY_SCALAR;
            case SCALAR_BOOL:
                return DynamicShapeSlot.LEGACY_SCALAR_BOOL;
            default:
                throw new ND4JIllegalStateException("Unknown op type: [" + op.getOpType() + "]");
        }
    }

    public INDArray exec(ScalarOp op) {
        return exec(op, null);
    }

    public INDArray exec(ScalarOp op, OpContext oc) {
        long st = profilingConfigurableHookIn(op, oc);

        // Handle empty input arrays: native code crashes on nullptr buffers
        INDArray scalarX = getX(op, oc);
        if (scalarX != null && scalarX.isEmpty()) {
            if (getZ(op, oc) == null) {
                setZ(Nd4j.create(op.getOpType() == Op.Type.SCALAR_BOOL ? DataType.BOOL : scalarX.dataType(), scalarX.shape()), op, oc);
            }
            op.validateDataTypes(oc, experimentalMode.get());
            profilingConfigurableHookOut(op, oc, st);
            return getZ(op, oc);
        }

        if((oc != null && oc.getOutputArray(0) == null) || getZ(op, oc) == null) {
            switch (op.getOpType()) {
                case SCALAR:
                    setZ(getX(op, oc).ulike(), op, oc);
                    break;
                case SCALAR_BOOL:
                    setZ(Nd4j.createUninitialized(DataType.BOOL, getX(op, oc).shape()), op, oc);
                    break;
                default:
                    throw new ND4JIllegalStateException("Unknown op type: [" + op.getOpType() +"]");
            }
        }


        op.validateDataTypes(oc, experimentalMode.get());

        if (op.dimensions() != null) {
            invokeScalarAlongDimension(op, oc);
            profilingConfigurableHookOut(op, oc, st);
            getNativeOps().checkAndCleanupCaches();
            return getZ(op, oc);
        }

        INDArray xArr = getX(op, oc);
        INDArray zArr = getZ(op, oc);
        // Clear any STALE native error before dispatch (same pattern as
        // createShapeInfo): a prior failed op (e.g. a fail-loud guard throwing
        // from inside another op's execution) leaves lastErrorCode set
        // process-wide, and without this clear the NEXT successful op would
        // wrongly report that old error and throw.
        getNativeOps().clearLastError();
        // ADR-0203 §7: the wrapper converts x, the scalar and z to the compute type narrowing none of them
        // (ScalarOperandTypes.h); the scalar keeps its own dtype on the way in.
        try {
            LegacyOpExecution.scalar(this, getNativeOps(), op, legacyScalarFamily(op), xArr, scalarOperand(op, oc),
                    zArr);
        } catch (RuntimeException e) {
            DifferentialFunction differentialFunction = (DifferentialFunction) op;
            // lastErrorCode is process-wide: LegacyOpExecution consumed it, and a leftover set bit
            // would make the NEXT successful op throw this same error.
            getNativeOps().clearLastError();
            throw new RuntimeException("Native  execution exec failed: " + differentialFunction.debugInfo()
                    + e.getMessage(), e);
        }
        profilingConfigurableHookOut(op, oc, st);
        // Periodic TAD cache cleanup to prevent memory leaks
        getNativeOps().checkAndCleanupCaches();
        return getZ(op, oc);
    }

    private Pointer getPointerForExtraArgs(Op op, DataType type) {
        if (op.extraArgs() != null) {
            val eadb = op.extraArgsDataBuff(type);
            if (eadb != null) {
                if (eadb instanceof BaseCpuDataBuffer) {
                    ((BaseCpuDataBuffer) eadb).actualizePointerAndIndexer();
                }
                // Use the realized data-buffer pointer here instead of addressPointer():
                // JavaCPP marshals raw Pointer arguments using the pointer metadata, and
                // the transient addressPointer() view for CPU constant buffers can have
                // zero length metadata even when the raw address is non-zero.
                Pointer extraArgsPointer = eadb.pointer();
                if (extraArgsPointer == null || extraArgsPointer.address() == 0L) {
                    throw new ND4JIllegalStateException("Extra arguments pointer was not initialized for op "
                            + op.opName() + " with buffer type " + eadb.dataType() + " and execution type " + type);
                }
                return extraArgsPointer;
            } else {
                return null;
            }
        }

        return null;
    }


    private void exec(TransformOp op, OpContext oc) {
        INDArray x = getX(op, oc);
        INDArray y = getY(op, oc);
        INDArray z = getZ(op, oc);
        getNativeOps().clearLastError();
        long st = profilingConfigurableHookIn(op,oc);

        // Handle empty input arrays: native code crashes on nullptr buffers
        if (x != null && x.isEmpty()) {
            if (z == null) {
                setZ(Nd4j.create(op.resultType(oc), x.shape()), op, oc);
            }
            profilingConfigurableHookOut(op, oc, st);
            return;
        }

        // In-place transform on a view: dup to a contiguous array, execute, write back.
        // Views share a DataBuffer with a parent array. OpaqueNDArray.fromINDArray() calls
        // syncToSpecial() on the shared buffer which can interfere with per-element tracking
        // when the same OpaqueNDArray serves as both x and z. This matches the CUDA fix.
        boolean viewInPlace = false;
        INDArray originalView = null;
        if (x == z && x != null && x.isView()) {
            viewInPlace = true;
            originalView = x;
            x = x.dup(x.ordering());
            z = x;
            if (oc != null) {
                oc.setInputArray(0, x);
                oc.setOutputArray(0, z);
            } else {
                op.setX(x);
                op.setZ(z);
            }
        }

        //redirect assign so we support more ops cases lke strings
        if(op instanceof Assign) {
            DefaultOpExecutioner.execAssign(op, oc,this);
        } else {
            // Pow operations might be special
            if (op.opNum() == 31) {
                if (y != null && y.isScalar()) {
                    setY(Nd4j.valueArrayOf(x.shape(), y.getDouble(0)), op, oc);
                }
            }

            /**
             * This is the {@link IsMax}
             * operation.
             *
             * @see {@link Op#extraArgs()}
             * for what an extra argument is in an op.
             *
             * The extra argument in the op here is the {@link IsMax#IsMax(INDArray, int...)}
             * dimension to do the ismax along
             */
            if (op.opName().equalsIgnoreCase("ismax") && op.extraArgs() != null && op.extraArgs().length > 0) {
                long[] dimension = new long[(int) op.extraArgs()[0]];

                for (int i = 0; i < dimension.length; i++) {
                    dimension[i] = (int) op.extraArgs()[i + 1];
                }


                /**
                 * Returns the {@link Shape#createShapeInformation(int[], int[], int, int, char)}
                 * and the associated offsets for each {@link INDArray#tensorAlongDimension(int, int...)}
                 * The first item is the shape information. The second one is the offsets.
                 */
                Pair<DataBuffer, DataBuffer> tadBuffers = tadManager.getTADOnlyShapeInfo(op.z(), dimension);


                Pointer tad = tadBuffers.getFirst().addressPointer();

                DataBuffer offsets = tadBuffers.getSecond();
                Pointer off = offsets == null ? null : offsets.addressPointer();
                PointerPointer dummy = extraz.get();
                if (dummy == null) {
                    dummy = new PointerPointer(32);
                    extraz.set(dummy);
                }
                dummy.put(0, tad);
                dummy.put(1, off);
            }

            if (y != null) {

                if (z == null) {
                    setZ(Nd4j.create(op.resultType(), x.shape()), op, oc);
                    z = getZ(op, oc);
                }


                op.validateDataTypes(oc, experimentalMode.get());

                // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records
                // the call in the op-coverage ledger).
                try {
                    switch (op.getOpType()) {
                        case TRANSFORM_ANY:
                        case TRANSFORM_FLOAT:
                        case TRANSFORM_STRICT:
                        case TRANSFORM_SAME:
                            LegacyOpExecution.pairwise(this, getNativeOps(), op,
                                    DynamicShapeSlot.LEGACY_PAIRWISE_TRANSFORM, x, y, z);
                            break;
                        case TRANSFORM_BOOL:
                            // A bool transform reads x alone, as execTransformBool did.
                            LegacyOpExecution.transform(this, getNativeOps(), op,
                                    DynamicShapeSlot.LEGACY_TRANSFORM_BOOL, x, z);
                            break;
                        case PAIRWISE_BOOL:
                            LegacyOpExecution.pairwise(this, getNativeOps(), op,
                                    DynamicShapeSlot.LEGACY_PAIRWISE_BOOL, x, y, z);
                            break;
                        default:
                            throw new ND4JIllegalStateException(
                                    "Unknown transform/pairwise type: [" + op.getOpType() + "]");
                    }
                } catch (ND4JIllegalStateException | UnsupportedOperationException e) {
                    throw transformFailure(op, e);
                }
            } else {

                if (z == null) {
                    setZ(Nd4j.createUninitialized((oc != null ? op.resultType(oc) : op.resultType()), x.shape()), op, oc);
                    z = getZ(op, oc);
                }

                op.validateDataTypes(oc, experimentalMode.get());

                // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records
                // the call in the op-coverage ledger).
                try {
                    switch (op.getOpType()) {
                        case TRANSFORM_FLOAT:
                            LegacyOpExecution.transform(this, getNativeOps(), op,
                                    DynamicShapeSlot.LEGACY_TRANSFORM_FLOAT, x, z);
                            break;
                        case TRANSFORM_STRICT: {
                            // Some "strict" ops (e.g. log1p, tanh) declare setAllowedInputTypes(ANY) and
                            // widen a non-floating input to a floating output natively; cast up-front so
                            // native always sees matching floating types for both operands, mirroring
                            // NDArray::applyTransform(StrictOps,...) on the C++ side. castTo() returns
                            // `x` itself when the dtype already matches, so this is a no-op in the
                            // common case.
                            INDArray xStrict = x.castTo(z.dataType());
                            LegacyOpExecution.transform(this, getNativeOps(), op,
                                    DynamicShapeSlot.LEGACY_TRANSFORM_STRICT, xStrict, z);
                            break;
                        }
                        case TRANSFORM_SAME:
                            LegacyOpExecution.transform(this, getNativeOps(), op,
                                    DynamicShapeSlot.LEGACY_TRANSFORM_SAME, x, z);
                            break;
                        case TRANSFORM_BOOL:
                            LegacyOpExecution.transform(this, getNativeOps(), op,
                                    DynamicShapeSlot.LEGACY_TRANSFORM_BOOL, x, z);
                            break;
                        default:
                            throw new UnsupportedOperationException("Unknown transform type: [" + op.getOpType() + "]");
                    }
                } catch (ND4JIllegalStateException e) {
                    throw transformFailure(op, e);
                }

            }
        }


        // Copy results from the temporary contiguous array back to the original view and restore
        // op/context bindings so callers (e.g. Transforms.exp(view, false)) receive the original view.
        if (viewInPlace && originalView != null) {
            originalView.assign(z);
            if (oc != null) {
                oc.setInputArray(0, originalView);
                oc.setOutputArray(0, originalView);
            } else {
                op.setX(originalView);
                op.setZ(originalView);
            }
        }

        profilingConfigurableHookOut(op, oc, st);

        // Clear TAD and Shape caches to prevent memory leaks (matches CUDA backend pattern)
        // Scalar operations can create temporary buffers that accumulate in caches
        getNativeOps().checkAndCleanupCaches();
    }

    /** A legacy transform's native failure, with the op's debug information. */
    private static RuntimeException transformFailure(TransformOp op, RuntimeException e) {
        DifferentialFunction differentialFunction = (DifferentialFunction) op;
        return new RuntimeException("Native  execution exec failed: " + differentialFunction.debugInfo()
                + e.getMessage(), e);
    }

    public INDArray exec(BroadcastOp op) {
        return exec(op, null);
    }

    public INDArray exec(BroadcastOp op, OpContext oc) {
        INDArray x = getX(op, oc);
        INDArray y = getY(op, oc);
        INDArray z = getZ(op, oc);
        getNativeOps().clearLastError();
        long st = profilingConfigurableHookIn(op,oc);
        op.validateDataTypes(oc, experimentalMode.get());
        INDArray dimensionArray = op.dimensions();
        long[] dimensions = dimensionArray == null || dimensionArray.data() == null
                ? new long[0]
                : Shape.normalizeAxis(x.rank(), dimensionArray.toLongVector());
        int broadcastFamily;
        switch (op.getOpType()) {
            case BROADCAST:
                broadcastFamily = DynamicShapeSlot.LEGACY_BROADCAST;
                break;
            case BROADCAST_BOOL:
                broadcastFamily = DynamicShapeSlot.LEGACY_BROADCAST_BOOL;
                break;
            default:
                // A BroadcastOp is BROADCAST or BROADCAST_BOOL by construction. Any other type
                // reaching here is a construction bug, not a case to silently skip: the old
                // exhaustive-but-empty case list let a mistyped op return z untouched with no
                // error (ADR-0151 round C item 1).
                throw new IllegalStateException("BroadcastOp [" + op.opName() + "] has unexpected type ["
                        + op.getOpType() + "]; only BROADCAST/BROADCAST_BOOL are valid for BroadcastOp");
        }

        // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the
        // call in the op-coverage ledger).
        try {
            LegacyOpExecution.broadcast(this, getNativeOps(), op, broadcastFamily, x, y, z, dimensions);
        } catch (RuntimeException e) {
            DifferentialFunction differentialFunction = (DifferentialFunction) op;
            throw new RuntimeException("Native  execution exec failed: " + differentialFunction.debugInfo()
                    + e.getMessage(), e);
        }
        profilingConfigurableHookOut(op,oc,st);

        // Clear TAD and Shape caches to prevent memory leaks (matches CUDA backend pattern)
        // Broadcast operations use TAD for dimension-wise operations
        getNativeOps().checkAndCleanupCaches();

        return z;
    }





    /**
     * This method return set of key/value and
     * key/key/value objects,
     * describing current environment
     *
     * @return
     */
    @Override
    public Properties getEnvironmentInformation() {
        Properties properties = super.getEnvironmentInformation();
        properties.put(Nd4jEnvironment.BACKEND_KEY, "CPU");
        properties.put(Nd4jEnvironment.OMP_THREADS_KEY, getNativeOps().ompGetMaxThreads());
        properties.put(Nd4jEnvironment.BLAS_THREADS_KEY, Nd4j.factory().blas().getMaxThreads());
        properties.put(Nd4jEnvironment.BLAS_VENDOR_KEY, (Nd4j.factory().blas()).getBlasVendor().toString());
        properties.put(Nd4jEnvironment.HOST_FREE_MEMORY_KEY, Pointer.maxBytes() - Pointer.totalBytes());

        // fill bandwidth information
        /*
        Note: Environment information is logged as part of ND4J initialization... but PerformanceTracker required
        ND4J init to be completed before it can be initialized. Hence we can get a null PerformanceTracker when
        OpExecutioner.printEnvironmentInformation() is called as part of ND4J class initialization - even
        though PerformanceTracker.getInstance() refers to a static final field (as it may not yet be initialized)
         */
        if(PerformanceTracker.getInstance() != null) {
            properties.put(Nd4jEnvironment.MEMORY_BANDWIDTH_KEY, PerformanceTracker.getInstance().getCurrentBandwidth());
        }

        return properties;
    }

    /**
     * This method executes specified RandomOp using default RNG available via Nd4j.getRandom()
     *
     * @param op
     */
    @Override
    public INDArray exec(RandomOp op) {
        return exec(op, Nd4j.getRandom());
    }

    /**
     * This method executes specific
     * RandomOp against specified RNG
     *
     * @param op
     * @param rng
     */
    @Override
    public INDArray exec(RandomOp op, Random rng) {
        return exec(op, null, rng);
    }


    public INDArray exec(RandomOp op, OpContext oc, Random rng) {
        INDArray x = getX(op, oc);
        INDArray y = getY(op, oc);
        INDArray z = getZ(op, oc);
        getNativeOps().clearLastError();
        if(op instanceof BaseRandomOp && ((BaseRandomOp)op).isTripleArgRngOp() && z != null && x == null && y == null) {
            //Ugly hack to ensure the triple arg call occurs
            //See GaussianDistribution.setZ etc
            x = z;
            y = z;
        }

        if (!(rng instanceof CpuNativeRandom))
            throw new IllegalStateException(
                    "You should use one of NativeRandom classes for NativeOperations execution. Op class: " + op.getClass().getName());



        long st = profilingConfigurableHookIn(op, oc);
        // ADR-0203 §7: the random wrapper through DeclarableOp::execute (which also records the call in the
        // op-coverage ledger), drawing from and advancing rng in place. The operands are execRandom3's
        // (x and y), execRandom2's (x) or execRandom's (none); native keeps the ones the op reads, and a
        // missing required operand (DropOut without x) fails there.
        INDArray randomX = x != null && z != null ? x : null;
        INDArray randomY = randomX != null && y != null ? y : null;
        try {
            LegacyOpExecution.random(this, getNativeOps(), op, randomX, randomY, z, rng);
        } catch (RuntimeException e) {
            DifferentialFunction differentialFunction = (DifferentialFunction) op;
            throw new RuntimeException("Native  execution exec failed: " + differentialFunction.debugInfo()
                    + e.getMessage(), e);
        }

        profilingConfigurableHookOut(op, oc, st);
        getNativeOps().checkAndCleanupCaches();
        return z;
    }

    @Override
    public TADManager getTADManager() {
        return tadManager;
    }


    @Override
    public synchronized void refreshCustomOperations() {
        customOps = null;
    }

    @Override
    public synchronized Map<String, CustomOpDescriptor> getCustomOperations() {
        if (customOps == null) {
            String list = getNativeOps().getAllCustomOps();

            if (list == null || list.isEmpty()) {
                log.warn("No customs ops available!");
                customOps = Collections.emptyMap();
                return customOps;
            }

            val map = new HashMap<String, CustomOpDescriptor>();

            String[] split = list.split(";");
            for (String op : split) {
                if (op == null || op.isEmpty())
                    continue;

                String[] another = op.split(":");

                CustomOpDescriptor descriptor = CustomOpDescriptor.builder()
                        .hash(Long.valueOf(another[1]))
                        .numInputs(Integer.valueOf(another[2]))
                        .numOutputs(Integer.valueOf(another[3]))
                        .allowsInplace(Integer.valueOf(another[4]) == 1)
                        .numTArgs(Integer.valueOf(another[5]))
                        .numIArgs(Integer.valueOf(another[6]))
                        .build();

                map.put(another[0], descriptor);
            }

            customOps = Collections.unmodifiableMap(map);
        }

        return customOps;
    }

    @Override
    public INDArray createFromDescriptor(DataBuffer shapeInformation) {
        NDArray ndArray = new NDArray();
        // Allocate outputs from the descriptor's shape, not its input-view strides or flags.
        ndArray.setShapeInfoDataBuffer(Shape.allocationShapeInfo(shapeInformation));
        long[] shapeInfo = ndArray.shapeInfoJava();
        DataType dt = Shape.dataType(shapeInfo);
        // Empty descriptors carry their shape and dtype in shape info and have no data buffer.
        if (!Shape.isEmpty(shapeInfo)) {
            ndArray.setData(Nd4j.createBuffer(dt, Shape.length(shapeInfo), false));
        }
        return ndArray;
    }



    /**
     * This method executes given CustomOp
     *
     * PLEASE NOTE: You're responsible for input/output validation
     * @param op Operation to execute
     */
    @Override
    public  INDArray[] exec(@NonNull CustomOp op) {
        val name = op.opName();
        // Set allocation context BEFORE any native calls so allocations are tagged with op name
        if (name != null) {
            getNativeOps().setAllocationContext(name);
        }
        // Check if a context was injected by the caller via injectNewContext().
        // If so, the caller owns the context lifecycle and we must NOT close it here,
        // because the caller may need to read intermediate results after exec() returns.
        boolean injectedContext = this.nextOpContext.get() != null;
        val context = buildContext();
        try {
            op.setupOpContextFromCustomOp(context);
            boolean shapeOverride = op.initializeOutputs(context);
            if (shapeOverride) {
                // Shape calculation reuses this native context and leaves fastpath array bindings behind.
                // Reset them before repopulating the execution context with the finalized outputs.
                context.purgeForReuse();
            }
            long start = profilingConfigurableHookIn(op,context);
            initOpContext(op, shapeOverride, context);

            // Random ops advance Nd4j.getRandom() in place; other ops never touch it.
            int rngBinding = bindRandomGenerator(op, context);
            INDArray[] result;
            try {
                result = exec(op, context);
            } finally {
                releaseRandomGenerator(context, rngBinding);
            }
            profilingConfigurableHookOut(op,context,start);
            // Periodic TAD cache cleanup to prevent memory leaks
            getNativeOps().checkAndCleanupCaches();

            return result;
        } catch (ND4JOpProfilerException e) {
            throw e;
        } catch (Exception e) {
            throw ND4JOpExceptionUtils.opExecutionException(op, null, e);
        } finally {
            // Clear allocation context after op execution
            getNativeOps().clearAllocationContext();
            if (injectedContext) {
                // Just remove from ThreadLocal - caller owns the context lifecycle
                // and may still need to call getIntermediateResult() on it.
                nextOpContext.remove();
            } else {
                // We created the context, so close it
                try {
                    context.close();
                } catch (Exception e) {
                    log.warn("Error closing OpContext: {}", e.getMessage());
                }
                nextOpContext.remove();
            }
        }


    }





    @Override
    public ExecutionerType type() {
        return ExecutionerType.NATIVE_CPU;
    }

    /** Element {@code index} of a CPU string buffer, decoded by that buffer in its own string dtype. */
    @Override
    public String getString(DataBuffer buffer, long index) {
        if (buffer instanceof Utf8Buffer)
            return ((Utf8Buffer) buffer).getString(index);
        if (buffer instanceof Utf16Buffer)
            return ((Utf16Buffer) buffer).getString(index);
        if (buffer instanceof Utf32Buffer)
            return ((Utf32Buffer) buffer).getString(index);
        throw new IllegalArgumentException("getString takes a CPU string buffer (UTF8, UTF16 or UTF32), got "
                + buffer.getClass().getSimpleName() + " of " + buffer.dataType());
    }

    @Override
    public boolean isExperimentalMode() {
        return experimentalMode.get();
    }

    @Override
    public OpContext buildContext() {
        if(this.nextOpContext.get() != null) {
            return this.nextOpContext.get();
        }

        return isSecondaryBackend ? new CpuOpContext(getCpuBackendOwner()) : new CpuOpContext();
    }

    @Override
    public INDArray[] exec(CustomOp op, @NonNull OpContext context) {
        long st = profilingConfigurableHookIn(op, context);


        try {

            if(op instanceof UserDefinedCustomOp) {
                ((UserDefinedCustomOp) op).exec(context);
                return context.getOutputArrays().toArray(new INDArray[0]);
            }

            getNativeOps().clearLastError();

            val status = getNativeOps().execCustomOp2(null, op.opHash(), context.contextPointer());


            if (status != 0) {
                StringBuilder errorMessage = new StringBuilder();
                DifferentialFunction differentialFunction = (DifferentialFunction) op;
                errorMessage.append("Native  execution exec failed: ");
                errorMessage.append(differentialFunction.debugInfo());
                errorMessage.append(getNativeOps().lastErrorMessage());
                throw new RuntimeException(errorMessage.toString());
            }
            publishRuntimeSizedOutputs(op, context);
            publishInplaceDtypePromotion(op, context);
            context.syncBridgedOutputsAfterExec();
            if (context.getOutputArrays().isEmpty())
                return new INDArray[0];
            else
                return context.getOutputArrays().toArray(new INDArray[context.getOutputArrays().size()]);
        } catch (Exception e) {
            val sb = new StringBuilder();
            sb.append("Inputs: [(");
            int nIn = (context.getInputArrays() == null ? 0 : context.getInputArrays().size());
            for (int i = 0; i < nIn; i++) {
                if (i > 0)
                    sb.append("), (");
                sb.append(Shape.shapeToStringShort(context.getInputArrays().get(i)));
            }
            sb.append(")]. Outputs: [(");
            int nOut = (context.getOutputArrays() == null ? 0 : context.getOutputArrays().size());
            for (int i = 0; i < nOut; i++) {
                if (i > 0)
                    sb.append("), (");
                sb.append(Shape.shapeToStringShort(context.getOutputArrays().get(i)));
            }
            sb.append(")]. tArgs: ");
            int nT = (context.getTArguments() == null ? 0 : context.getTArguments().size());
            if (nT > 0) {
                sb.append(context.getTArguments());
            } else {
                sb.append("-");
            }
            sb.append(". iArgs: ");
            int nI = (context.getIArguments() == null ? 0 : context.getIArguments().size());
            if (nI > 0) {
                sb.append(context.getIArguments());
            } else {
                sb.append("-");
            }
            sb.append(". bArgs: ");
            int nB = (context.getBArguments() == null ? 0 : context.getBArguments().size());
            if (nB > 0) {
                sb.append(context.getBArguments());
            } else {
                sb.append("-");
            }
            if (op instanceof DifferentialFunction) {
                String n = ((DifferentialFunction) op).getOwnName();
                if (n != null && !n.equals(op.opName())) {
                    sb.append(". Op own name: \"").append(n).append("\"");
                }
            }

            if(op instanceof DifferentialFunction && ((DifferentialFunction)op).getSameDiff() != null) {
                appendSameDiffInfo(sb, (DifferentialFunction) op);
            }

            log.error("Failed to execute op " + op.opName() + ". Attempted to execute with " +
                    nIn + " inputs, " +
                    nOut + " outputs, " +
                    nT + " targs," +
                    nB + " bargs and " +
                    nI + " iargs. " +
                    sb.toString() +
                    " - Please see above message (printed out from c++) for a possible cause of error.");
            throw e;
        } finally {
            profilingConfigurableHookOut(op, context, st);
            // Periodic TAD cache cleanup to prevent memory leaks
            getNativeOps().checkAndCleanupCaches();
        }
    }

    @Override
    public INDArrayStatistics inspectArray(INDArray array) {
        return Nd4j.getStatsProvider().inspectArray(array);
    }

    @Override
    public DataBuffer createShapeInfo(long[] shape, long[] stride, long elementWiseStride, char order, DataType dtype, boolean empty, boolean isView) {
        LongPointer shapePointer = new LongPointer(shape);
        LongPointer stridePointer = new LongPointer(stride);
        long extras = ArrayOptionsHelper.composeTypicalChecks(empty, dtype, false, false, isView, false, false);
        getNativeOps().clearLastError();
        OpaqueConstantShapeBuffer dbf = getNativeOps().shapeBufferEx(shape.length, shapePointer, stridePointer, dtype.toInt(), order, elementWiseStride, extras);
        if (getNativeOps().lastErrorCode() != 0)
            throw shapeInfoCreationException(shape, stride, elementWiseStride, order, dtype);

        val result = Nd4j.createBuffer(getNativeOps().getConstantShapeBufferPrimary(dbf),
                Shape.shapeInfoLength(shape.length),DataType.INT64);

        result.setConstant(true);

        return result;
    }

    @Override
    public DataBuffer createShapeInfo(long[] shape, long[] stride, long elementWiseStride, char order, DataType dtype, boolean empty) {
        return createShapeInfo(shape,stride,elementWiseStride,order,dtype,empty,false);
    }

    @Override
    public DataBuffer createShapeInfo(long[] shape, long[] stride, long elementWiseStride, char order, DataType dtype, long extras) {
        LongPointer shapePointer = new LongPointer(shape);
        LongPointer stridePointer = new LongPointer(stride);
        getNativeOps().clearLastError();
        OpaqueConstantShapeBuffer dbf = getNativeOps().shapeBufferEx(shape.length, shapePointer, stridePointer, dtype.toInt(), order, elementWiseStride, extras);
        if (getNativeOps().lastErrorCode() != 0)
            throw shapeInfoCreationException(shape, stride, elementWiseStride, order, dtype);

        val result = new LongBuffer(getNativeOps().getConstantShapeBufferPrimary(dbf), Shape.shapeInfoLength(shape.length));

        result.setConstant(true);

        return result;
    }

    private ND4JIllegalStateException shapeInfoCreationException(long[] shape, long[] stride, long elementWiseStride, char order, DataType dtype) {
        String message = getNativeOps().lastErrorMessage();
        if (message == null || message.isEmpty()) {
            message = String.format(
                    "Native shape buffer creation failed for shape=%s, stride=%s, dtype=%s, order=%s, ews=%d",
                    Arrays.toString(shape), Arrays.toString(stride), dtype, order, elementWiseStride);
        }

        return new ND4JIllegalStateException(message);
    }

    @Override
    public TadPack tadShapeInfoAndOffsets(INDArray array, long[] dimension) {
        long[] inputDimensions = new long[dimension.length];
        for(int i = 0; i < inputDimensions.length; i++) {
            inputDimensions[i] = dimension[i];
        }
        try {
            getNativeOps().clearLastError();
            OpaqueTadPack pack;
            OpaqueDataBuffer shapeOpaque = array.shapeInfoDataBuffer().opaqueBuffer();
            OpaqueDataBuffer bridgedShape = null;
            try {
                if (isSecondaryBackend && shapeOpaque != null && !shapeOpaque.isNull()
                        && shapeOpaque.backendOwner().nativeOps() != getNativeOps()) {
                    Pointer hostShape = shapeOpaque.primaryBuffer();
                    if (hostShape == null || hostShape.isNull()) {
                        shapeOpaque.syncToPrimary();
                        hostShape = shapeOpaque.primaryBuffer();
                    }
                    bridgedShape = OpaqueDataBuffer.externalizedDataBuffer(
                            array.shapeInfoDataBuffer().length(), DataType.INT64, hostShape, null, false, getCpuBackendOwner());
                    shapeOpaque = bridgedShape;
                }
                // tadForDimensions copies the axes, so the pointer can be freed right after the call
                try (LongPointer dims = new LongPointer(inputDimensions)) {
                    pack = getNativeOps().tadOnlyShapeInfo(shapeOpaque, dims, dimension.length);
                }
            } finally {
                if (bridgedShape != null && !bridgedShape.isNull()) {
                    bridgedShape.closeBuffer();
                }
            }

            if (getNativeOps().lastErrorCode() != 0)
                throw new RuntimeException(getNativeOps().lastErrorMessage());
            if (pack == null || pack.isNull())
                throw new IllegalStateException("tadOnlyShapeInfo returned no TAD pack for dimensions " + Arrays.toString(dimension));

            return tadPacks.computeIfAbsent(pack.address(), address -> {
                val tadShape = new LongBuffer(getNativeOps().getPrimaryShapeInfo(pack), getNativeOps().getShapeInfoLength(pack));
                val tadOffsets = new LongBuffer(getNativeOps().getPrimaryOffsets(pack), getNativeOps().getNumberOfTads(pack));

                tadShape.setConstant(true);
                tadOffsets.setConstant(true);

                return new TadPack(tadShape, tadOffsets);
            });
        }catch(Exception e) {
            throw new RuntimeException(e);
        }
    }

    protected void appendSameDiffInfo(StringBuilder sb, DifferentialFunction df) {
        // A temporary op built outside the graph (e.g. execAssign's Assign) carries a SameDiff
        // reference but is not registered in it; argNames() would throw "Unknown function
        // instance id" and replace the real native error being reported.
        if (!df.getSameDiff().opExists(df.getOwnName()))
            return;
        String[] inNames = df.argNames();
        String[] outNames = df.outputVariablesNames();
        if(inNames != null){
            sb.append(". Input var names: ").append(Arrays.toString(inNames));
        }
        if(outNames != null) {
            sb.append(". Output var names: ").append(Arrays.toString(outNames));
        }
    }

    @Override
    public int useCount(DataBuffer buffer) {
        return getNativeOps().dbUseCount(((BaseCpuDataBuffer) buffer).getOpaqueDataBuffer());
    }



}
