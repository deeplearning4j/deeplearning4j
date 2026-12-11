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

package org.nd4j.linalg.api.ops;

import lombok.Data;
import lombok.Getter;
import lombok.Setter;
import lombok.val;
import onnx.Onnx;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.listeners.At;
import org.nd4j.autodiff.listeners.Listener;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.common.base.Preconditions;
import org.nd4j.graph.OpType;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.nio.Buffer;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

@Data
public abstract class BaseOp extends DifferentialFunction implements Op {

    protected INDArray x, y, z;

    @Getter @Setter
    protected String xVertexId,yVertexId,zVertexId;
    // cached instance, for dataType checks
    protected DataBuffer extraArgz;

    protected INDArray dimensionz;

    /**
     * Cached output shapes from the last calculateOutputShape call.
     * The DataBuffers point to DirectShapeTrie-managed constant native memory,
     * so storing references is safe with zero additional heap overhead.
     * Combined with cachedShapeKey, this avoids redundant shape
     * calculations when the same op sees identical input shapes across
     * autoregressive decode steps.
     */
    private transient List<DataBuffer> cachedOutputShapes;
    private transient ShapeCacheKey cachedShapeKey;

    /**
     * Check if cached output shapes are still valid for the given OpContext.
     * Returns the cached shapes if the input shape key matches exactly, or null
     * if shapes need to be recomputed. Uses an exact {@link ShapeCacheKey} rather
     * than a folded hash -- see that class's doc for why a folded 64-bit polynomial
     * cannot stand in for this equality check (e.g. dimensions {1,33} and {2,2}
     * fold identically under {@code h=h*31+v}).
     */
    protected List<DataBuffer> getCachedOutputShapes(OpContext oc) {
        if (cachedOutputShapes != null && !cachedOutputShapes.isEmpty() && oc != null) {
            ShapeCacheKey key = ShapeCacheKey.fromOpContext(null, oc, false, outputShapeStateKey(), false);
            if (key.equals(cachedShapeKey)) {
                return cachedOutputShapes;
            }
        }
        return null;
    }

    /**
     * Store computed output shapes in the cache along with the exact input shape key.
     */
    protected void setCachedOutputShapes(OpContext oc, List<DataBuffer> shapes) {
        if (oc != null && shapes != null && !shapes.isEmpty()) {
            cachedOutputShapes = shapes;
            cachedShapeKey = ShapeCacheKey.fromOpContext(null, oc, false, outputShapeStateKey(), false);
        }
    }

    /**
     * The op state calculateOutputShape reads besides its inputs' descriptors, as an exact,
     * comparable array rather than a folded hash. The dimensions of a reduction with a dynamic
     * axes input are reset per execution from that input's value
     * (InferenceSession#handleReduceOpAxis) while its shape stays the same, so they are part of
     * the cache key; {@code null} and empty dimensions compare apart ({@link Arrays#equals}
     * distinguishes a null array from an empty one). Subclasses that track additional state
     * affecting output shape (e.g. {@code BaseReduceOp}'s {@code keepDims}) append to
     * {@code super.outputShapeStateKey()} rather than replacing it.
     */
    protected long[] outputShapeStateKey() {
        return dimensions == null ? null : dimensions.clone();
    }

    /**
     * Ask native for this op's output shape -- dtype included, since it is encoded in the
     * returned shape descriptor -- via the same declarable-op shape function
     * {@link DynamicCustomOp#calculateOutputShape()} uses to answer {@code InferenceSession},
     * which allocates every real output array from that same answer. Centralizing on this
     * means a legacy op's declared/allocated dtype can never disagree with what native's own
     * {@code execute()} validates against, because both read the identical op-descriptor rule
     * ({@code sd::ops::pickOutputDataType}).
     * <p>
     * Returns null only when native has no op registered under {@link #opName()} (or an input is
     * not yet known) -- the one case where the caller's own Java rule is the authority. When native
     * has the op, its answer is authoritative and any failure to produce it propagates.
     */
    protected List<DataBuffer> nativeOutputShape(INDArray... inputs) {
        if (inputs == null || inputs.length == 0)
            return null;
        CustomOpDescriptor desc = Nd4j.getExecutioner().getCustomOperations().get(opName());
        if (desc == null || (desc.getNumInputs() >= 0 && inputs.length < desc.getNumInputs()))
            return null;
        for (INDArray in : inputs) {
            if (in == null)
                return null;
        }
        List<DataBuffer> ret = new DynamicCustomOp(opName(), inputs, null).calculateOutputShape();
        if (ret == null || ret.isEmpty())
            throw new IllegalStateException("Native op " + opName() + " produced no output shape for "
                    + inputs.length + " input(s)");
        return ret;
    }

    /**
     * Dtype-only counterpart of {@link #nativeOutputShape(INDArray...)}, for use before any
     * real array exists -- SameDiff graph construction, e.g. {@code SameDiff
     * #generateOutputVariableForOp}/{@code #convertDataTypes}. Probes native with a minimal
     * scalar per declared input dtype: the declarable-op dtype decision reads only each
     * input's encoded dtype, never its shape or values, so a scalar stand-in yields the same
     * answer native would give the real array. Returns null under the same conditions as
     * {@link #nativeOutputShape(INDArray...)}.
     */
    protected DataType nativeOutputDataType(List<DataType> inputDataTypes) {
        if (inputDataTypes == null || inputDataTypes.isEmpty())
            return null;
        INDArray[] probes = new INDArray[inputDataTypes.size()];
        for (int i = 0; i < probes.length; i++) {
            DataType dt = inputDataTypes.get(i);
            if (dt == null || dt == DataType.UNKNOWN)
                return null;
            probes[i] = Nd4j.scalar(dt, 0);
        }
        try {
            List<DataBuffer> shapes = nativeOutputShape(probes);
            return shapes == null ? null : Shape.dataType(shapes.get(0).asLong());
        } finally {
            for (INDArray probe : probes)
                probe.close();
        }
    }

    public BaseOp() {
    }

    public BaseOp(SameDiff sameDiff, boolean inPlace, Object[] extraArgs) {
        super(sameDiff, inPlace, extraArgs);
    }

    public BaseOp(SameDiff sameDiff, Object[] extraArgs) {
        super(sameDiff, extraArgs);
    }

    /**
     * Specify an alternative result array
     *
     * @param x the input
     * @param z the output array
     */
    public BaseOp(INDArray x, INDArray z) {
        this(x, null, z);
    }


    public BaseOp(INDArray x, INDArray y, INDArray z) {
        super(false);
        this.x = x;
        this.y = y;
        this.z = z;
    }


    /**
     * An op for one ndarray
     *
     * @param x the ndarray
     */
    public BaseOp(INDArray x) {
        this(x, null, x);
    }

    public static Type getOpType(Op op) {
        Type type = null;

        if (op instanceof CustomOp) {
            return Type.CUSTOM;
        } else if (op instanceof TransformOp) {
            if (op.y() == null) {
                type = Type.TRANSFORM_FLOAT;
            } else {
                type = Type.PAIRWISE;
            }
        } else if (op instanceof ReduceOp) {
            if (op.y() == null)
                type = ((ReduceOp) op).getOpType();
            else
                type = Type.REDUCE3;
        } else if (op instanceof ScalarOp) {
            type = Type.SCALAR;
        } else if (op instanceof BroadcastOp) {
            type = Type.BROADCAST;
        } else if (op instanceof IndexAccumulation) {
            type = Type.INDEXREDUCE;
        } else if (op instanceof MetaOp) {
            type = Type.META;
        } else if (op instanceof GridOp) {
            type = Type.GRID;
        }

        return type;
    }



    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {

    }

    @Override
    public void initFromOnnx(Onnx.NodeProto node, SameDiff initWith, Map<String, Onnx.AttributeProto> attributesForNode, Onnx.GraphProto graph) {
    }

    /**
     * Whether {@link #extraArgs} are condition parameters (compare value, eps, mode). Over BOOL storage
     * those are carried as FLOAT, the same rule the native wrappers apply (legacyParamStorage in
     * LegacyOpTypeCodes.h): a BOOL buffer would narrow compare/eps to 0/1 and the mode index to 1.
     */
    public boolean extraArgsAreConditionParams() {
        return false;
    }

    @Override
    public DataBuffer extraArgsDataBuff(DataType dtype) {
        if (dtype == DataType.BOOL && extraArgsAreConditionParams())
            dtype = DataType.FLOAT;
        if (extraArgz != null && extraArgz.dataType() == dtype)
            return extraArgz;
        // Invalidate cached buffer if dtype does not match — avoids returning a
        // FLOAT-typed buffer when DOUBLE is requested (or vice versa) for ops that
        // are executed with multiple element types over their lifetime.
        extraArgz = null;

        if (extraArgs != null) {
            if (dtype.isIntType() || Shape.isB(dtype)) {
                long extraz[] = new long[8];  // Always 8 elements
                // Fill what we have
                for (int i = 0; i < Math.min(extraArgs.length, 8); i++) {
                    if (extraArgs[i] instanceof Number) {
                        Number arg = (Number) extraArgs[i];
                        long val = arg.longValue();
                        extraz[i] = val;
                    }
                }
                // Rest are already 0 (Java default initialization)
                extraArgz = Nd4j.getConstantHandler().getConstantBuffer(extraz, dtype);
                return extraArgz;
            } else if (dtype.isFPType()) {
                if (dtype == DataType.FLOAT || dtype == DataType.HALF || dtype == DataType.BFLOAT16) {
                    float extraz[] = new float[8];  // Always 8 elements
                    for (int i = 0; i < Math.min(extraArgs.length, 8); i++) {
                        if (!(extraArgs[i] instanceof Number))
                            continue;
                        Number arg = (Number) extraArgs[i];
                        if (arg == null)
                            arg = 0.0f;
                        extraz[i] = arg.floatValue();
                    }
                    extraArgz = Nd4j.getConstantHandler().getConstantBuffer(extraz, dtype);
                    return extraArgz;
                } else {
                    double extraz[] = new double[8];  // Always 8 elements
                    // Fill what we have
                    for (int i = 0; i < Math.min(extraArgs.length, 8); i++) {
                        if (!(extraArgs[i] instanceof Number))
                            continue;
                        Number arg = (Number) extraArgs[i];
                        if (arg == null)
                            arg = 0.0;
                        double val = arg.doubleValue();
                        extraz[i] = val;
                    }
                    // Rest are already 0.0 (Java default initialization)
                    extraArgz = Nd4j.getConstantHandler().getConstantBuffer(extraz, dtype);
                    return extraArgz;
                }
            }
        }

        return null;
    }

    @Override
    public Buffer extraArgsBuff() {
        if (extraArgs != null) {
            DataBuffer retBuff;
            retBuff = Nd4j.createBuffer(new double[8]);
            for (int i = 0; i < extraArgs.length; i++) {
                Number val = (Number) extraArgs[i];
                retBuff.put(i, val.doubleValue());
            }
            return retBuff.asNioDouble();


        }
        return null;
    }

    @Override
    public void setX(INDArray x) {
        this.x = x;
    }

    @Override
    public void setZ(INDArray z) {
        this.z = z;
    }

    @Override
    public void setY(INDArray y) {
        this.y = y;
    }

    @Override
    public Object[] extraArgs() {
        return extraArgs;
    }

    @Override
    public INDArray x() {
        return x;
    }

    @Override
    public INDArray y() {
        return y;
    }


    @Override
    public INDArray z() {
        return z;
    }

    @Override
    public INDArray getInputArgument(int index){
        Preconditions.checkState(index >= 0 && index < 2, "Input argument index must be 0 or 1, got %s", index);
        return index == 0 ? x : y;
    }

    @Override
    public SDVariable[] outputVariables(String baseName) {
        if(zVertexId == null)  {
            val outputNames = sameDiff.getOutputsForOp(this);
            //no need to dynamically create if already exists
            if(outputNames != null) {
                zVertexId = sameDiff.getVariable(outputNames[0]).name();
                SDVariable[] ret =  new SDVariable[]{sameDiff.getVariable(outputNames[0])};
                return ret;

            }

            if(isInPlace()) {
                val newVars = sameDiff.generateOutputVariableForOp(this,null,false);
                val inputArr = x();
                //in place op
                if(inputArr == null) {
                    computeVariables(newVars);
                    return newVars;
                }

                sameDiff.setArrayForVariable(newVars[0].name(),inputArr);
                z = inputArr;
                if(sameDiff.getOutputsForOp(this) == null)
                    sameDiff.addOutgoingFor(newVars,this);
                computeVariables(newVars);

                return newVars;
            }

            SDVariable[] newVars = sameDiff.generateOutputVariableForOp(this, baseName, false);
            computeVariables(newVars);
            if (sameDiff.getOutputsForOp(this) == null)
                sameDiff.addOutgoingFor(newVars, this);
            return newVars;
        }

        return new SDVariable[]{sameDiff.getVariable(zVertexId)};
    }



    /**
     * Calculate output shape using Op.Type-aware logic
     */
    private long[] calculateOutputShapeByType() {
        Op.Type opType = opType();
        switch (opType) {
            case TRANSFORM_SAME:
            case TRANSFORM_FLOAT:
            case TRANSFORM_STRICT:
                return x.shape();

            case PAIRWISE:
            case PAIRWISE_BOOL:
                if (y != null) {
                    return Shape.broadcastOutputShape(x.shape(), y.shape());
                }
                return x.shape();

            case REDUCE_FLOAT:
            case REDUCE_LONG:
            case REDUCE_BOOL:
            case REDUCE_SAME:
                if (this instanceof ReduceOp) {
                    ReduceOp reduceOp = (ReduceOp) this;
                    return Shape.reductionShape(x, dimensions, true, reduceOp.isKeepDims());
                }
                return x.shape();

            case SCALAR:
                if (this instanceof ScalarOp) {
                    return x.shape(); // Scalar ops typically preserve shape
                }
                return x.shape();

            case INDEXREDUCE:
                if (this instanceof IndexAccumulation) {
                    IndexAccumulation idxOp = (IndexAccumulation) this;
                    return Shape.reductionShape(x, dimensions, true, idxOp.isKeepDims());
                }
                return x.shape();

            default:
                return x.shape();
        }
    }

    /**
     * Compute the output vars using this op
     * and store them in the samediff instance.
     * @param newVars the new variables to compute arrays for
     */
    public void computeVariables(SDVariable[] newVars) {
        if (!sameDiff.isEagerMode()) {
            return;
        }

        // Early check: if any placeholder inputs are missing, skip execution entirely
        if (shouldSkipExecutionForMissingPlaceholders()) {

            return;
        }

        try {
            // Validate and set input arrays
            validateAndSetInputArrays();

            // Calculate output shape using Op.Type-aware logic
            long[] outputShape = calculateOutputShapeByType();
            DataType outputDataType = inferOutputDataType();

            // Allocate output array
            if (z == null) {
                z = Nd4j.create(outputDataType, outputShape);
            }

            // During graph building (import), skip actual op execution - just set output shapes.
            // This avoids running the full forward pass during model import.
            if(SameDiff.isInGraphBuildingMode()) {
                if(newVars.length > 0) {
                    newVars[0].setShape(z.shape());
                    sameDiff.setEagerArrForVarName(newVars[0].name(), z);
                }
                return;
            }

            // Execute with enhanced validation
            executeWithValidation(newVars);

        } catch (Exception e) {
            String errorContext = buildErrorContext(newVars);
            throw new RuntimeException("Failed to compute variables for op " + getOwnName() + ": " + errorContext, e);
        }
    }

    /**
     * Check if we should skip execution due to missing placeholder arrays
     */
    private boolean shouldSkipExecutionForMissingPlaceholders() {
        SDVariable[] args = args();
        if (args == null) return false;

        for (SDVariable arg : args) {
            // If any input is a placeholder without an array, skip execution during import
            if (arg.isPlaceHolder() && !sameDiff.arrayAlreadyExistsForVarName(arg.name())) {
                return true;
            }

            // Also check if it's an ARRAY type variable that doesn't have an array yet
            if (arg.getVariableType() == VariableType.ARRAY && !sameDiff.arrayAlreadyExistsForVarName(arg.name())) {
                Variable varMeta = sameDiff.getVariables().get(arg.name());
                if (varMeta != null && varMeta.getOutputOfOp() != null) {
                    // This is an operation output that hasn't been computed yet

                    return true;
                }
            }
        }
        return false;
    }

    /**
     * Infer output data type based on operation type
     */
    private DataType inferOutputDataType() {
        Op.Type opType = opType();
        switch (opType) {
            case TRANSFORM_SAME:
            case TRANSFORM_STRICT:
                return x.dataType();

            case TRANSFORM_FLOAT:
            case REDUCE_FLOAT:
                return x.dataType().isFPType() ? x.dataType() : DataType.FLOAT;

            case REDUCE_LONG:
            case INDEXREDUCE:
                return DataType.LONG;

            case REDUCE_BOOL:
            case PAIRWISE_BOOL:
                return DataType.BOOL;

            case PAIRWISE:
                if (y != null) {
                    // Promote to higher precision if different types
                    return DataType.FLOAT; // Safe default
                }
                return x.dataType();

            default:
                return x.dataType();
        }
    }



    /**
     * Validate and set input arrays from SameDiff state
     */
    private void validateAndSetInputArrays() {
        SDVariable[] args = args();
        if (args == null || args.length == 0) {
            throw new IllegalArgumentException("No input variables found for op " + getOwnName());
        }

        for (int i = 0; i < args.length; i++) {
            // Skip validation for placeholders during import - this should have been caught earlier
            if (args[i].isPlaceHolder() && !sameDiff.arrayAlreadyExistsForVarName(args[i].name())) {
                throw new IllegalStateException("Placeholder " + args[i].name() + " should have been handled before validateAndSetInputArrays()");
            }

            Variable argMeta = sameDiff.getVariables().get(args[i].name());
            if (argMeta == null || !argMeta.isArrayReady()) {
                throw new IllegalStateException(String.format(
                        "Input variable '%s' at index %d for op '%s' is not ready",
                        args[i].name(), i, getOwnName()));
            }

            INDArray arr = args[i].getArr(true);
            if (arr == null) {
                throw new IllegalStateException("Input array for variable " + args[i].name() + " is null");
            }

            // Set appropriate input based on operation type and index
            assignInputByTypeAndIndex(arr, i);
        }

        // Harmonize data types if needed
        harmonizeInputDataTypes();
    }



    /**
     * Assign input array based on operation type and argument index
     */
    private void assignInputByTypeAndIndex(INDArray arr, int index) {
        if (index == 0) {
            x = arr;
        } else if (index == 1) {
            Op.Type opType = opType();
            switch (opType) {
                case REDUCE3:
                case PAIRWISE:
                case PAIRWISE_BOOL:
                case TRANSFORM_SAME:
                    y = arr;
                    break;
                case REDUCE_FLOAT:
                case REDUCE_LONG:
                case REDUCE_BOOL:
                case REDUCE_SAME:
                    // For reduce ops, second argument might be dimensions
                    if (!arr.isEmpty()) {
                        // The axis array belongs to the SameDiff variable; the op only references it.
                        this.dimensionz = arr;
                        this.dimensions = arr.toLongVector();
                    } else {
                        this.dimensions = new long[0];
                    }
                    break;
                default:
                    y = arr;
                    break;
            }
        }
    }


    /**
     * Execute with enhanced validation and error handling
     */
    private void executeWithValidation(SDVariable[] outputVars) throws Exception {
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            // Set context inputs/outputs
            if (y != null) {
                ctx.setInputArrays(x, y);
            } else {
                ctx.setInputArrays(x);
            }
            ctx.setOutputArrays(z);

            // Pre-execution listeners
            SameDiffOp op = sameDiff.getOps().get(getOwnName());
            for (Listener l : sameDiff.getListeners()) {
                l.preOpExecution(sameDiff, At.defaultAt(), op, ctx);
            }

            // Execute
            INDArray result = Nd4j.getExecutioner().exec(this, ctx);

            // Post-execution listeners
            for (Listener l : sameDiff.getListeners()) {
                l.opExecution(sameDiff, At.defaultAt(), null, op, ctx, new INDArray[]{result});
            }

            // Store results with validation
            storeResultWithValidation(outputVars, result);

        } catch (Exception e) {
            throw e;
        }
    }


    /**
     * Store execution result with validation
     */
    private void storeResultWithValidation(SDVariable[] outputVars, INDArray result) {
        if (result != null && outputVars.length > 0) {
            outputVars[0].setShape(result.shape());
            sameDiff.setEagerArrForVarName(outputVars[0].name(), result);

            // Update listeners
            for (Listener l : sameDiff.getListeners()) {
                l.preUpdate(sameDiff, At.defaultAt(), sameDiff.getVariables().get(outputVars[0].name()), result);
            }
        }
    }

    /**
     * Harmonize input data types if they differ
     */
    private void harmonizeInputDataTypes() {
        if (x != null && y != null && x.dataType() != y.dataType()) {
            // Promote to higher precision type if needed
            DataType targetType = DataType.FLOAT; // Default fallback
            if (x.dataType().isFPType() || y.dataType().isFPType()) {
                targetType = x.dataType().isFPType() ? x.dataType() : y.dataType();
            }

            x = x.castTo(targetType);
            y = y.castTo(targetType);
        }
    }

    /**
     * Allocate output arrays with proper metadata
     */
    private void allocateOutputArraysWithMetadata(SDVariable[] outputVars) {
        if (z == null && outputVars.length > 0) {
            DataType outputDataType = outputVars[0].dataType();

            if (this instanceof ReduceOp) {
                ReduceOp reduceOp = (ReduceOp) this;
                long[] outputShape = Shape.reductionShape(x, dimensions, true, reduceOp.isKeepDims());
                z = Nd4j.create(outputShape).castTo(outputDataType);
            } else {
                long[] outputShape = x.shape(); // Default to input shape
                try {
                    if (y != null) {
                        // For binary ops, try to infer broadcast shape
                        outputShape = Shape.broadcastOutputShape(x.shape(), y.shape());
                    }
                } catch (Exception e) {
                    // Fall back to x shape if broadcast fails
                    outputShape = x.shape();
                }
                z = Nd4j.create(outputShape).castTo(outputDataType);
            }

            // Set shape information on the output variable
            outputVars[0].setShape(z.shape());
        }
    }

    /**
     * Build error context string for debugging
     */
    private String buildErrorContext(SDVariable[] outputVars) {
        StringBuilder sb = new StringBuilder();
        sb.append("Op: ").append(getOwnName()).append(", Type: ").append(opType());
        sb.append(", Inputs: ");
        SDVariable[] args = args();
        if (args != null) {
            for (int i = 0; i < args.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(args[i].name()).append("(").append(args[i].dataType()).append(")");
                INDArray arr = args[i].getArr(false);
                if (arr != null) {
                    sb.append("[").append(Arrays.toString(arr.shape())).append("]");
                } else {
                    sb.append("[null]");
                }
            }
        }
        sb.append(", Outputs: ");
        for (int i = 0; i < outputVars.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(outputVars[i].name()).append("(").append(outputVars[i].dataType()).append(")");
        }
        return sb.toString();
    }

    @Override
    public String toString() {
        return opName();
    }


    @Override
    public CustomOp toCustomOp() {
        DynamicCustomOp.DynamicCustomOpsBuilder customOpBuilder = DynamicCustomOp.builder(opName());
        customOpBuilder.callInplace(x() == z());

        if (y() != null)
            customOpBuilder.addInputs(x(), y());
        else
            customOpBuilder.addInputs(x());

        customOpBuilder.addOutputs(z());
        if (extraArgs != null) {
            for (int i = 0; i < extraArgs.length; i++) {
                if (extraArgs[i] instanceof Integer) {
                    customOpBuilder.addIntegerArguments((Integer) extraArgs[i]);
                } else if (extraArgs[i] instanceof Double || extraArgs[i] instanceof Float) {
                    Double num = (Double) extraArgs[i];
                    customOpBuilder.addFloatingPointArguments(num);
                }
            }
        }

        return customOpBuilder.build();

    }


    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (o == null || getClass() != o.getClass()) return false;

        BaseOp baseOp = (BaseOp) o;

        if (x != null ? !x.equals(baseOp.x) : baseOp.x != null) return false;
        if (y != null ? !y.equals(baseOp.y) : baseOp.y != null) return false;
        if (z != null ? !z.equals(baseOp.z) : baseOp.z != null) return false;
        // Probably incorrect - comparing Object[] arrays with Arrays.equals
        if (!Arrays.equals(extraArgs, baseOp.extraArgs)) return false;
        return extraArgz != null ? extraArgz.equals(baseOp.extraArgz) : baseOp.extraArgz == null;
    }

    /**
     * Agrees with {@link #equals(Object)}, which compares the class, x, y, z, extraArgs and extraArgz by value and not
     * the op's name. Values equal under INDArray.equals have equal shapes and types, so the operands contribute their
     * shape and type from the Java-side shape info: no value is read, no native op runs, and an operand closed since
     * it was set still hashes. The class name stands in for the op name, as equals tests the class.
     */
    @Override
    public int hashCode() {
        int result = getClass().getName().hashCode();
        result = 31 * result + operandHash(x);
        result = 31 * result + operandHash(y);
        result = 31 * result + operandHash(z);
        if (extraArgs != null) {
            for (Object arg : extraArgs) {
                result = 31 * result + (arg instanceof INDArray ? operandHash((INDArray) arg) : (arg == null ? 0 : arg.hashCode()));
            }
        }
        result = 31 * result + (extraArgz != null ? 31 * Long.hashCode(extraArgz.length()) + extraArgz.dataType().ordinal() : 0);
        return result;
    }

    /** An operand's part of {@link #hashCode()}: its shape and type, never its values. */
    private static int operandHash(INDArray operand) {
        if (operand == null) return 0;
        return 31 * Arrays.hashCode(operand.shape()) + operand.dataType().ordinal();
    }

    protected void defineDimensions(long... dimensions) {
        // Normalize negative axes first (e.g., -1 → rank-1) before checking
        // for "reduce all". This ensures -1 is correctly treated as "last axis"
        // per NumPy/ONNX convention, not as a "reduce all" sentinel.
        // Callers that want "reduce all" should pass empty/null dimensions.
        if (dimensions != null && dimensions.length > 0) {
            if(x != null) {
                dimensions = Shape.normalizeAxis(x.rank(), dimensions);
            }
        }
        if (Shape.wholeArrayDimension(dimensions)) {
            dimensions = null;
        }

        // Set allocation context so lifecycle tracking can associate
        // this allocation with the specific operation being constructed
        String opName = opName();
        if (opName != null) {
            Nd4j.getNativeOps().setAllocationContext(opName);
        }
        try {
            if (dimensions == null || dimensions.length == 0) {
                // Empty dimensions = reduce all. Leave dimensionz as null.
                // Both CudaExecutioner and NativeOpExecutioner handle null dimensions()
                // correctly by treating it as "reduce all dimensions".
                // NOTE: Do NOT use Nd4j.createFromArray(-1L) here. The -1 sentinel
                // conflicts with NumPy convention where -1 means "last axis".
                // normalizeAxis() would convert -1 to rank-1, causing reduce ops
                // to only reduce along the last axis instead of all dimensions.
                this.dimensionz = null;
                this.dimensions = null;
                return;
            } else {
                this.dimensions = dimensions;
                this.dimensionz = Shape.ndArrayDimFromLong(dimensions).detach();
            }

            if (this.dimensionz == null) {
                throw new IllegalStateException("Failed to create dimension array - result is null. " +
                        "dimensions: " + (dimensions == null ? "null" : java.util.Arrays.toString(dimensions)));
            }
            if (this.dimensionz.data() == null) {
                throw new IllegalStateException("Dimension array has null data buffer immediately after creation. " +
                        "This indicates a critical allocation failure. " +
                        "dimensions: " + (dimensions == null ? "null" : java.util.Arrays.toString(dimensions)) +
                        ", array isEmpty: " + this.dimensionz.isEmpty() +
                        ", array rank: " + this.dimensionz.rank());
            }
            // Not marked constant: the op's reference keeps the array alive, native execution
            // reads the axes synchronously (every OpaqueNDArray retains its DataBuffers), and a
            // constant mark would leak one dimension array per op instance.
        } finally {
            if (opName != null) {
                Nd4j.getNativeOps().clearAllocationContext();
            }
        }

    }

    public long[] dimensionsArr() {
        return dimensions;
    }
    public INDArray dimensions() {
        return dimensionz;
    }

    /**
     * Set the dimension array directly. This is used during deserialization.
     * The op's reference keeps the array alive for the op's lifetime.
     * @param dimensionz The dimension array to set
     */
    public void setDimensionz(INDArray dimensionz) {
        this.dimensionz = dimensionz;
    }

    public Number getFinalResult() {
        if (this.z == null)
            throw new ND4JIllegalStateException("Op.Z is null. Op wasn't executed yet?");

        if (z.isEmpty())
            throw new ND4JIllegalStateException("Can't get number from empty array");

        if (!z.isScalar())
            throw new ND4JIllegalStateException("Can't get final result scalar out of N-dim tensor");

        if (z.isR())
            return Double.valueOf(z.getDouble(0));
        else if (z.isZ())
            return Long.valueOf(z.getInt(0));
        else if (z.isB())
            return  Integer.valueOf(z.getInt(0));

        throw new ND4JIllegalStateException("???");
    }

    @Override
    public int getNumOutputs(){
        //Always 1 for legacy/base ops
        return 1;
    }

    @Override
    public void clearArrays() {
        x = null;
        y = null;
        z = null;
        // NOTE: Do NOT clean up dimensionz here!
        // dimensionz is part of the op's definition - it's created by defineDimensions() which is
        // called in BaseReduceOp CONSTRUCTORS (lines 71, 96, 146, 186, 256, 283), not during execution.
        // Ops are reused across inference sessions (stored in sameDiff.getOps()), so clearing
        // dimensionz breaks reduce operations on subsequent invocations.
        // This was causing NaN values in outputs because dimensionz was null for reduce ops.

        // NOTE: Do NOT clean up scalarValue here!
        // scalarValue is part of the op's definition (set during construction) and is needed
        // for execution. Ops are reused across inference sessions (stored in sameDiff.getOps()),
        // so clearing scalarValue breaks scalar operations on subsequent invocations.
        // This was causing "Pointer address of argument 4 is NULL" errors for set_scalar ops.
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " + opName());
    }

}
