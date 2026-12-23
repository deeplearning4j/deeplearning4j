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

import lombok.Getter;
import lombok.Setter;
import lombok.extern.slf4j.Slf4j;
import lombok.val;
import onnx.Onnx;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.listeners.At;
import org.nd4j.autodiff.listeners.Listener;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.OpTraits;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.imports.converters.DifferentialFunctionClassHolder;
import org.nd4j.imports.descriptors.properties.PropertyMapping;
import org.nd4j.ir.OpDescriptorHolder;
import org.nd4j.ir.OpNamespace;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.shade.guava.collect.Lists;
import org.nd4j.shade.guava.primitives.Doubles;
import org.nd4j.shade.guava.primitives.Longs;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.lang.reflect.Array;
import java.lang.reflect.Field;
import java.util.*;

import static org.nd4j.autodiff.samediff.VariableType.ARRAY;

@Slf4j
public class DynamicCustomOp extends DifferentialFunction implements CustomOp {

    private String opName;
    protected List<INDArray> inputArguments = new ArrayList<>();
    protected List<INDArray> outputArguments = new ArrayList<>();


    protected double[] tArgumentsArr;

    protected List<Double> tArguments;


    protected long[] iArgumentsArr;

    protected List<Long> iArguments;


    protected boolean[] bArgumentsArr;

    protected List<Boolean> bArguments;



    protected DataType[] dArgumentsArr;

    protected List<DataType> dArguments;


    protected String[] sArgumentsArr;
    protected List<String> sArguments;


    protected List<Integer> axis = new ArrayList<>();

    @Getter
    @Setter
    protected boolean inplaceCall;
    @Getter
    private long hash;
    @Getter
    @Setter
    protected SDVariable[] outputVariables;
    private List<DataBuffer> outputShapes;

    /**
     * Exact key (shapes, dtypes, iArgs, and -- for ops whose output shape depends on input
     * VALUES -- exact input values, never a folded hash) that produced the cached outputShapes.
     * DynamicCustomOps need a richer key than standard ops because many derive output shape from
     * input values (e.g. create, reshape, ConstantOfShape) or from iArgs, not just input shapes.
     * See {@link ShapeCacheKey}'s class doc for why this must be an exact key, not a signature.
     */
    private transient ShapeCacheKey cachedShapeKey;

    public DynamicCustomOp() {
        iArguments = new ArrayList<>();
        tArguments = new ArrayList<>();
        bArguments = new ArrayList<>();
        dArguments = new ArrayList<>();
        sArguments = new ArrayList<>();
    }

    public DynamicCustomOp(SameDiff sameDiff, SDVariable arg) {
        this(sameDiff, wrapOrNull(arg));
    }

    public DynamicCustomOp(SameDiff sameDiff, SDVariable[] args) {
        this(null, sameDiff, args);
    }

    public DynamicCustomOp(String opName, SameDiff sameDiff, SDVariable[] args) {
        super(sameDiff, false, args, opName);
        this.opName = opName;
        iArguments = new ArrayList<>();
        tArguments = new ArrayList<>();
        bArguments = new ArrayList<>();
        dArguments = new ArrayList<>();
        sArguments = new ArrayList<>();
    }

    public DynamicCustomOp(String opName, INDArray input, INDArray output, List<Double> tArguments, long[] iArguments) {
        this(opName, (input == null ? null : new INDArray[]{input}), (output == null ? null : new INDArray[]{output}), tArguments, iArguments);
    }

    public DynamicCustomOp(String opName, INDArray[] inputs, INDArray[] outputs, List<Double> tArguments, long[] iArguments) {
        this(opName, inputs, outputs, tArguments, ArrayUtil.toList(iArguments));
    }

    /**
     * Initialize this custom op with all of the
     * inputs, outputs, and respective
     * arguments for execution
     *
     * @param opName     the opName of the op to execute
     * @param inputs     the inputs to the op
     * @param outputs    the outputs of the op
     * @param tArguments the input float arguments
     * @param iArguments the input int arguments
     */
    public DynamicCustomOp(String opName, INDArray[] inputs, INDArray[] outputs, List<Double> tArguments, List<Long> iArguments) {
        if (inputs != null) {
            for(int i = 0; i < inputs.length; i++) {
                if(inputs[i] == null) {
                    throw new IllegalArgumentException("Input "+ i + " for op " + this.getClass() + " was null!");
                }
            }

            inputArguments = new ArrayList<>(Arrays.asList(inputs));
        }
        // Outputs that are all null (a constructor wrapping an optional z) leave the op to allocate them.
        if (outputs != null && Arrays.stream(outputs).anyMatch(Objects::nonNull))
            outputArguments = new ArrayList<>(Arrays.asList(outputs));
        this.opName = opName;
        // A copy, as for the integer arguments below: callers pass immutable lists (Collections.singletonList), on which
        // adding or removing an argument threw, and the op's changes must not reach the caller's list
        if(tArguments == null) {
            this.tArguments = new ArrayList<>();
        } else {
            this.tArguments = new ArrayList<>(tArguments);
        }
        this.iArguments = new ArrayList<>();
        this.sArguments = new ArrayList<>();

        if(iArguments != null) {
            for (val a : iArguments)
                this.iArguments.add(a.longValue());
        }
        bArguments = new ArrayList<>();
        dArguments = new ArrayList<>();
    }

    /**
     * Initialize this operation for execution (pre created ndarrays)
     *
     * @param inputs  the inputs
     * @param outputs the outputs of the op, may be null
     */
    public DynamicCustomOp(INDArray[] inputs, INDArray[] outputs) {
        this(null, inputs, outputs);
    }


    /**
     * Initialize this operation for execution (pre created ndarrays)
     *
     * @param opName  the operation opName to use for invocation
     * @param inputs  the inputs
     * @param outputs the outputs of the op, may be null
     */
    public DynamicCustomOp(String opName, INDArray[] inputs, INDArray[] outputs) {
        this(opName, inputs, outputs, Lists.newArrayList(), Lists.newArrayList());
    }

    /**
     * Initialize this for {@link SameDiff} execution
     * Any extra int or float arguments for operations
     * must be added to the respective TArguments
     * or IArguments lists upon construction
     *
     * @param opName   the operation opName
     * @param sameDiff the samediff instance to use
     * @param args     the arguments to use
     * @param inPlace  whether the operation is in place or not
     */
    public DynamicCustomOp(String opName, SameDiff sameDiff, SDVariable[] args, boolean inPlace) {
        super(sameDiff, inPlace, args, opName);
        this.opName = opName;
        iArguments = new ArrayList<>();
        tArguments = new ArrayList<>();
        bArguments = new ArrayList<>();
        dArguments = new ArrayList<>();
        sArguments = new ArrayList<>();
        this.inplaceCall = inPlace;
    }

    public DynamicCustomOp(SameDiff sameDiff, SDVariable[] args, boolean inPlace) {
        this(null, sameDiff, args, inPlace);
    }

    protected DynamicCustomOp(String opName) {
        this.opName = opName;
        iArguments = new ArrayList<>();
        tArguments = new ArrayList<>();
        bArguments = new ArrayList<>();
        dArguments = new ArrayList<>();
        sArguments = new ArrayList<>();
    }


    /**
     * This method returns op opName as string
     *
     * @return
     */
    @Override
    public String opName() {
        return opName;
    }


    @Override
    public SDVariable[] outputVariables() {
        return outputVariables(getOwnName() != null ? getOwnName() : opName());
    }

    @Override
    public SDVariable[] outputVariables(String baseName) {
        //when using nd4j debug might be called and samediff may be null
        if(this.sameDiff == null)
            return new SDVariable[0];
        if (this.outputVariables == null) {
            val outputNames = sameDiff.getOutputsForOp(this);
            //no need to dynamically create if already exists
            if (outputNames != null) {
                outputVariables = new SDVariable[outputNames.length];
                for (int i = 0; i < outputVariables.length; i++) {
                    outputVariables[i] = sameDiff.getVariable(outputNames[i]);
                }

                return outputVariables;
            }

            val newVars = sameDiff.generateOutputVariableForOp(this, baseName, false); //Also adds outgoing
            if (handleInPlaceOutputs(newVars)) return newVars;

            outputVariables = newVars;

            addOutputsToOp();
            return newVars;
        }

        return outputVariables;
    }

    private boolean handleInPlaceOutputs(SDVariable[] newVars) {
        if (isInplaceCall()) {
            if (args().length >= 1 && newVars != null && newVars.length >= 1) {
                val arr = args()[0].getArr();
                if (arr != null) {
                    if (newVars[0].getVariableType() != ARRAY) {
                        sameDiff.setArrayForVariable(newVars[0].name(), arr);
                    }
                    addOutputArgument(arr);
                }
            }
            outputVariables = newVars;
            addOutputsToOp();
            return true;
        }
        return false;
    }

    protected void addOutputsToOp() {
        if (sameDiff.getOutputsForOp(this) == null)
            sameDiff.addOutgoingFor(outputVariables, this);
    }
    /**
     * Enhanced input argument setup with proper placeholder handling
     */
    private void ensureInputArgumentsFromSameDiff() {
        if (inputArguments.isEmpty() && args() != null) {
            for (SDVariable arg : args()) {
                INDArray arr = resolveInputArrayForPlaceholder(arg);
                if (arr != null) {
                    addInputArgument(arr);
                } else {
                    // For Case 1 placeholders (no defined shape), this is expected
                    // The operation should not execute during import/graph building
                    log.debug("Placeholder {} has no array - operation {} will be deferred",
                            arg.name(), getOwnName());
                    return; // Exit early - don't execute operation during graph building
                }
            }
        }
    }

    /**
     * Resolve input array with proper placeholder handling for both cases
     */
    private INDArray resolveInputArrayForPlaceholder(SDVariable arg) {
        // Case 1: Check if this is a runtime placeholder (like input_ids)
        if (arg.isPlaceHolder()) {
            // Check if user has provided data for this placeholder
            if (sameDiff.getEagerArrays().hasArray(arg.name())) {
                return sameDiff.getEagerArrForVarName(arg.name());
            }

            // Check if placeholder has defined shape (Case 2)
            if (arg.getShape() != null && isValidForAutoCreation(arg)) {
                // Case 2: Placeholder with defined shape - can create array if appropriate
                return createPlaceholderArray(arg);
            } else {
                // Case 1: Placeholder without shape or inappropriate for auto-creation
                // This is normal during graph construction - should not execute yet
                log.debug("Placeholder {} has no shape or inappropriate for auto-creation", arg.name());
                return null;
            }
        }

        // Non-placeholder variables
        return sameDiff.getArrForVarName(arg.name());
    }


    /**
     * Create array for Case 2 placeholders only
     */
    private INDArray createPlaceholderArray(SDVariable placeholder) {
        long[] shape = placeholder.getShape();
        DataType dataType = placeholder.dataType();

        if (dataType == DataType.UNKNOWN) {
            dataType = DataType.FLOAT;
        }

        log.info("Creating placeholder array for {} with shape {} and type {}",
                placeholder.name(), Arrays.toString(shape), dataType);

        INDArray arr = Nd4j.zeros(dataType, shape);
        sameDiff.setEagerArrForVarName(placeholder.name(), arr);
        return arr;
    }

    /**
     * Check if placeholder is valid for auto-creation (Case 2 only)
     */
    private boolean isValidForAutoCreation(SDVariable placeholder) {
        String name = placeholder.name();

        // Never auto-create common input placeholders - these should be provided by user
        if (name.contains("input_ids") || name.contains("attention_mask") ||
                name.contains("token_type_ids") || name.startsWith("input")) {
            return false;
        }

        // Never auto-create if we're in graph building mode
        if (SameDiff.isInGraphBuildingMode()) {
            return false;
        }

        // Only auto-create small, reasonable shapes
        long[] shape = placeholder.getShape();
        long totalElements = 1;
        for (long dim : shape) {
            if (dim <= 0) return false; // Dynamic dimension - Case 1
            totalElements *= dim;
            if (totalElements > 1000) return false; // Too large
        }

        return true;
    }


     /**
     * Generate fake data for {@link #computeArrays()}
     * of the  given shape with the data type {@link Nd4j#defaultFloatingPointType()}
     * @param shape the shape to use
     * @return the generated data
     */
    public INDArray generateFake(long... shape) {
        return Nd4j.ones(Nd4j.defaultFloatingPointType(),shape);
    }

    /**
     * Generate fake data for {@link #computeArrays()}
     * of the the given shape with the given data type
     * @param shape the shape to use
     * @param dataType the data type of the output array
     * @return the generated data
     */
    public INDArray generateFake(DataType dataType,long... shape) {
        return Nd4j.ones(dataType,shape);
    }

    public void computeArrays() {
        if (!sameDiff.isEagerMode()) {
            return;
        }

        // Early check: if any placeholder inputs are missing, skip execution entirely
        if (shouldSkipExecutionForMissingInputs()) {
            log.debug("Skipping execution of {} - placeholder inputs not available (normal during import)",
                    getOwnName());
            return;
        }



        if(sameDiff.isEagerMode()) {
            SDVariable[] args = args();
            if(inputArguments.isEmpty()) {
                for (SDVariable arg : args) {
                    if (arg.getArr() != null && !arg.isPlaceHolder())
                        addInputArgument(arg.getArr());
                    else if(arg.isPlaceHolder() && arg.getShape() != null) {
                        if(arg.getShape() != null && !sameDiff.getEagerArrays().hasArray(arg.name())) {
                            //if we have a shape, ensure we create a proper 1 mini batch size input of the relevant shape
                            long[] inputShape = ArrayUtil.copy(arg.getShape());
                            for(int i = 0; i < inputShape.length; i++) {
                                if(inputShape[i] < 0) {
                                    inputShape[i] = 1;
                                }
                            }

                            DataType dtype = arg.dataType();
                            INDArray arr = null;
                            if(dtype != null) {
                                //some ops require unique inputs or specific behavior for inputs
                                //this provides a way of overriding that behavior for specific ops
                                arr = generateFake(dtype,inputShape);
                            } else {
                                arr = generateFake(inputShape);
                            }

                            sameDiff.setEagerArrForVarName(arg.name(),arr);
                            addInputArgument(arr);
                            log.warn("Variable name " + arg.name() + " from  op of type " + opName() + " with unique name of " + getOwnName() + " was not able to resolve an array for eager computation, inserting dummy array. This can happen with control flow ops. Please validate this if in error.");

                        } else {
                            addInputArgument(sameDiff.getEagerArrForVarName(arg.name()));
                        }
                    }
                    else {
                        // Check if this is a placeholder that should not have a dummy array
                        if (arg.isPlaceHolder() && isPlaceholderVariable(arg)) {
                            log.debug("Skipping execution for operation {} - input placeholder {} has no array (this is normal during import)",
                                    getOwnName(), arg.name());
                            return; // Exit early - don't execute during import
                        }  else if (arg.getVariableType() == ARRAY &&
                                !sameDiff.arrayAlreadyExistsForVarName(arg.name())) {
                            log.debug("Skipping execution for operation {} - input array variable {} has no computed array yet (normal during import)",
                                    getOwnName(), arg.name());
                            return; // Exit early - don't execute during import
                        }

                        // For non-user-input placeholders, still avoid dummy arrays during import
                        log.warn("Cannot resolve array for variable {} in operation {} - skipping execution",
                                arg.name(), getOwnName());
                        return; // Exit early instead of creating dummy arrays
                    }

                }
            }

            if(outputVariables.length > 0 && outputArguments().isEmpty()) {
                // Validate operation is ready for execution before proceeding
                if (!isReadyForExecution()) {
                    log.warn("Skipping computeArrays for operation " + opName() + " (" + getOwnName() +
                            ") - operation not ready for execution");
                    return;
                }

                //override output variables to ensure data types, shapes and output arrays are properly computed
                // NOTE: Shape buffers returned by calculateOutputShape() are CACHED by ConstantShapeHelper
                // and must NOT be closed here - they are shared across operations
                List<DataBuffer> longShapeDescriptors;
                longShapeDescriptors = Nd4j.getExecutioner().calculateOutputShape(this);


                if(!longShapeDescriptors.isEmpty())
                    for(int i = 0; i < longShapeDescriptors.size(); i++) {
                        // Use non-executing array check instead of getArr()
                        if(sameDiff.arrayAlreadyExistsForVarName(outputVariables[i].name())) {
                            addOutputArgument(sameDiff.getArrForVarName(outputVariables[i].name()));
                        } else {
                            //not yet computed
                            INDArray arr = Nd4j.createFromDescriptor(longShapeDescriptors.get(i));
                            addOutputArgument(arr);
                        }
                    }

                // During graph building (import), skip actual op execution and just set output
                // shapes from calculateOutputShape. This avoids running the full forward pass
                // during model import, which is extremely expensive for large models.
                if(SameDiff.isInGraphBuildingMode()) {
                    for (int i = 0; i < outputVariables.length; i++) {
                        INDArray outArr;
                        if(i < outputArguments().size()) {
                            outArr = outputArguments().get(i);
                        } else if(i < longShapeDescriptors.size()) {
                            outArr = Nd4j.createFromDescriptor(longShapeDescriptors.get(i));
                        } else {
                            outArr = Nd4j.scalar(0.0f);
                        }
                        outputVariables[i].setShape(outArr.shape());
                        sameDiff.setEagerArrForVarName(outputVariables[i].name(), outArr);
                    }
                } else {
                    try(OpContext ctx = Nd4j.getExecutioner().buildContext()) {
                        ctx.setIArguments(iArguments);
                        ctx.setDArguments(dArguments);
                        ctx.setTArguments(tArguments);
                        ctx.setBArguments(bArguments);
                        ctx.setSArguments(sArguments.toArray(new String[0]));
                        ctx.setInputArrays(inputArguments);
                        ctx.setOutputArrays(outputArguments);

                        SameDiffOp op2 = sameDiff.getOps().get(getOwnName());
                        for(Listener  l : sameDiff.getListeners()) {
                            l.preOpExecution(sameDiff, At.defaultAt(),op2,ctx);
                        }

                        INDArray[] exec;
                        exec = Nd4j.getExecutioner().exec(this,ctx);


                        for(Listener  l : sameDiff.getListeners()) {
                            l.opExecution(sameDiff, At.defaultAt(),null,op2,ctx,exec);
                        }

                        for(Listener  l : sameDiff.getListeners()) {
                            for(int i = 0; i < outputVariables.length; i++) {
                                l.preUpdate(sameDiff,At.defaultAt(),sameDiff.getVariables().get(outputVariables[i].name()),exec[i]);
                            }
                        }

                        if(outputVariables.length != exec.length) {
                            log.warn("During eager execution of op " + getOwnName() + " of type " + opName() + " the output variables had length " + outputVariables.length + " while execution output was " + exec.length + " stub scalar variables will be used.");
                        }
                        for (int i = 0; i < outputVariables.length; i++) {
                            if(i >= exec.length) {
                                INDArray stub = Nd4j.scalar(1.0f).reshape(1,1,1,1,1,1,1);
                                outputVariables[i].setShape(stub.shape());
                                sameDiff.setEagerArrForVarName(outputVariables[i].name(),stub);
                            }  else {
                                outputVariables[i].setShape(exec[i].shape());
                                sameDiff.setEagerArrForVarName(outputVariables[i].name(),exec[i]);
                            }
                        }
                    } catch (Exception e) {
                        log.warn("Error during eager execution of operation " + opName() + " (" + getOwnName() + "): " + e.getMessage());
                        // Don't rethrow - allow execution to continue
                    }
                }
            }
        }
    }



    /**
     * Check if this is a placeholder that shouldn't have dummy arrays created
     */
    private boolean isPlaceholderVariable(SDVariable arg) {
        return arg != null && arg.isPlaceHolder();
    }

    /**
     * Check if we should skip execution due to missing placeholder arrays
     */
    private boolean shouldSkipExecutionForMissingInputs() {
        if (args() == null) return false;

        for (SDVariable arg : args()) {
            // If any input is a placeholder without an array, skip execution during import
            if (arg.isPlaceHolder() && !sameDiff.arrayAlreadyExistsForVarName(arg.name())) {
                return true;
            }
        }
        return false;
    }

    /**
     * Validates that this operation is properly configured and ready for execution.
     * This should be called before computeArrays() to prevent native crashes.
     *
     * @return true if the operation is ready for execution, false otherwise
     */
    public boolean isReadyForExecution() {
        try {
            // Check if we have a valid descriptor
            CustomOpDescriptor descriptor = getDescriptor();
            if (descriptor == null) {
                return false;
            }

            // Validate input requirements
            if (descriptor.getNumInputs() > 0 && numInputArguments() < descriptor.getNumInputs()) {
                return false;
            }

            // Validate integer argument requirements
            if (descriptor.getNumIArgs() > 0 && numIArguments() < descriptor.getNumIArgs()) {
                return false;
            }

            // Validate floating point argument requirements
            if (descriptor.getNumTArgs() > 0 && numTArguments() < descriptor.getNumTArgs()) {
                return false;
            }

            // Check that all input arrays are non-null and have valid shapes
            for (int i = 0; i < numInputArguments(); i++) {
                INDArray input = getInputArgument(i);
                if (input == null || input.isEmpty()) {
                    return false;
                }
            }

            // Most importantly: try to calculate output shape
            // This is where the "Dimensions array is null" error would occur
            // NOTE: Shape buffers returned by calculateOutputShape() are CACHED by ConstantShapeHelper
            // and must NOT be closed here - they are shared across operations
            try {
                List<DataBuffer> shapes = calculateOutputShape();
                return shapes != null && !shapes.isEmpty();
            } catch (Exception e) {
                // If shape calculation fails, the op is not ready
                return false;
            }

        } catch (Exception e) {
            return false;
        }
    }

    /**
     * This method returns LongHash of the opName()
     *
     * @return
     */
    @Override
    public long opHash() {
        if (hash == 0) {
            val map = Nd4j.getExecutioner().getCustomOperations();
            val desc = map.get(opName());
            if (desc == null) {
                throw new ND4JIllegalStateException("Op name " + opName() + " is missing!");
            }

            hash = desc.getHash();
        }

        return hash;
    }

    @Override
    public int numDArguments() {
        return dArguments.size();
    }

    @Override
    public int numSArguments() {
        return sArguments == null ? 0 : sArguments.size();
    }

    @Override
    public List<INDArray> outputArguments() {
        return outputArguments;
    }

    @Override
    public List<INDArray> inputArguments() {
        return inputArguments;
    }

    @Override
    public long[] iArgs() {
        if (iArguments == null) return new long[0];
        // Guard against null elements that cause NPE in Longs.toArray unboxing
        for (int i = 0; i < iArguments.size(); i++) {
            if (iArguments.get(i) == null) iArguments.set(i, 0L);
        }
        return Longs.toArray(iArguments);
    }

    @Override
    public double[] tArgs() {
        if (tArguments == null) return new double[0];
        for (int i = 0; i < tArguments.size(); i++) {
            if (tArguments.get(i) == null) tArguments.set(i, 0.0);
        }
        return Doubles.toArray(tArguments);
    }

    @Override
    public DataType[] dArgs() {
        return dArguments == null ? new DataType[0] : dArguments.toArray(new DataType[dArguments.size()]);
    }

    @Override
    public String[] sArgs() {
        return sArguments == null ? new String[0] : sArguments.toArray(new String[sArguments.size()]);
    }

    @Override
    public void addIArgument(int... arg) {
        for (long a: arg)
            iArguments.add(a);
    }

    @Override
    public void addIArgument(long... arg) {
        for (long a: arg)
            iArguments.add(a);
    }

    private void addIArgument(Integer... arg) {
        for (val a: arg)
            addIArgument(a.longValue());
    }

    /**
     * By value, as {@link #removeIArgument(long)}. iArguments holds Longs, so remove(Object) with the Integer itself
     * never matched one and removed nothing.
     */
    @Override
    public void removeIArgument(Integer arg) {
        if (arg != null) removeIArgument(arg.longValue());
    }

    @Override
    public void removeIArgument(long arg) {
        if (iArguments != null) iArguments.remove(Long.valueOf(arg));
    }

    /**
     * Remove all integer arguments.
     */
    public void clearIArguments() {
        if (iArguments != null) {
            iArguments.clear();
        }
    }

    @Override
    public void addSArgument(String... args) {
        sArguments.addAll(Arrays.asList(args));
    }

    @Override
    public void removeSArgument(String argument) {
        sArguments.remove(argument);
    }

    @Override
    public String getSArgument(int index) {
        return sArguments.get(index);
    }

    @Override
    public Long getIArgument(int index) {
        return iArguments.get(index);
    }

    @Override
    public int numIArguments() {
        return iArguments == null ? 0 : iArguments.size();
    }

    @Override
    public int numBArguments() {
        return bArguments == null ? 0 : bArguments.size();
    }

    @Override
    public void addTArgument(double... arg) {
        if (arg != null)
            addTArgument(Doubles.asList(arg).toArray(new Double[arg.length]));
    }

    @Override
    public void addDArgument(DataType... arg) {
        if (dArguments == null)
            dArguments = new ArrayList<>();

        if (arg != null)
            dArguments.addAll(Arrays.asList(arg));
    }

    private void addTArgument(Double... arg) {
        tArguments.addAll(Arrays.asList(arg));
    }

    @Override
    public void removeTArgument(Double arg) {
        tArguments.remove(arg);
    }

    @Override
    public Double getTArgument(int index) {
        return tArguments.get(index);
    }

    @Override
    public int numTArguments() {
        return tArguments == null ? 0 : tArguments.size();
    }

    @Override
    public void addInputArgument(INDArray... arg) {
        for (int i = 0; i < arg.length; i++) {
            if (arg[i] == null)
                throw new ND4JIllegalStateException("Input " + i + " was null!");
        }


        inputArguments.addAll(Arrays.asList(arg));

    }

    /**
     * By reference: List.remove(Object) compares with INDArray.equals, which is equality of values within
     * Nd4j.EPS_THRESHOLD, and so removed the first input holding the same numbers rather than this one.
     */
    @Override
    public void removeInputArgument(INDArray arg) {
        removeSameInstance(inputArguments, arg);
    }

    private static void removeSameInstance(List<INDArray> arrays, INDArray arg) {
        if (arrays == null) return;
        for (int i = 0; i < arrays.size(); i++) {
            if (arrays.get(i) == arg) {
                arrays.remove(i);
                return;
            }
        }
    }

    @Override
    public INDArray getInputArgument(int index) {
        if(inputArguments == null || index >= inputArguments.size())
            return null;
        return inputArguments.get(index);
    }

    public void setInputArgument(int index, INDArray input) {
        if(index >= inputArguments.size() ){
            List<INDArray> oldArgs = inputArguments;
            inputArguments = new ArrayList<>(index+1);
            inputArguments.addAll(oldArgs);
            while(inputArguments.size() <= index)
                inputArguments.add(null);
        }
        inputArguments.set(index, input);
    }

    public void setInputArguments(INDArray... inputs){
        inputArguments.clear();
        if(inputs != null && inputs.length > 0) {
            Collections.addAll(inputArguments, inputs);
        }
    }

    public void setOutputArgument(int index, INDArray output) {
        while(index >= outputArguments.size()){
            //Resize list, in case we want to specify arrays not in order they are defined
            //For example, index 1 on empty list, then index 0
            outputArguments.add(null);
        }
        outputArguments.set(index, output);
    }

    @Override
    public int numInputArguments() {
        return inputArguments.size();
    }

    @Override
    public void addOutputArgument(INDArray... arg) {
        for (int i = 0; i < arg.length; i++) {
            if (arg[i] == null)
                throw new ND4JIllegalStateException("Output " + i + " was null!");
        }
        outputArguments.addAll(Arrays.asList(arg));
    }

    @Override
    public boolean initializeOutputs(OpContext ctx) {
        return CustomOp.super.initializeOutputs(ctx);
    }

    /** By reference, as {@link #removeInputArgument(INDArray)}. */
    @Override
    public void removeOutputArgument(INDArray arg) {
        removeSameInstance(outputArguments, arg);
    }

    @Override
    public INDArray getOutputArgument(int index) {
        if(outputArguments == null || index >= outputArguments.size())
            return null;
        return outputArguments.get(index);
    }

    @Override
    public int numOutputArguments() {
        return outputArguments.size();
    }


    @Override
    public int opNum() {
        return (int) opHash();
    }

    /**
     * This method takes custom opname, and return Op DynamicCustomOpsBuilder instance
     *
     * @param opName
     * @return
     */
    public static DynamicCustomOpsBuilder builder(String opName) {
        val map = Nd4j.getExecutioner().getCustomOperations();
        val lcName = map.containsKey(opName) ? opName : opName.toLowerCase();
        val desc = map.get(lcName);

        if (desc == null)
            throw new ND4JIllegalStateException("Unknown operations requested: [" + opName + "]");

        return new DynamicCustomOpsBuilder(lcName, desc.getHash(), desc.getNumInputs(), desc.getNumOutputs(), desc.isAllowsInplace(), desc.getNumTArgs(), desc.getNumIArgs());
    }

    @Override
    public List<DataBuffer> calculateOutputShape() {
        return calculateOutputShape(null);
    }



    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        val descriptor = getDescriptor();

        // DYNAMIC_OUTPUT_SIZE ops (unique, unique_with_counts, listdiff, where/nonzero-style
        // compaction, segment_sum/mean/max/min/prod, confusion_matrix, bincount, sequence_mask
        // without maxlen, dynamic_partition, dynamic_stitch, compat_string_split, ...) size their
        // output from the FULL CONTENT of a potentially large input, discovered only by actually
        // running the native shape function -- never from a handful of small control values.
        // Caching their result would either go stale the instant the content changes (if the key
        // does not capture that content) or copy unbounded content into a cache key just to throw
        // it away on the next, different call (if it does) -- neither is useful, so these never
        // use this cache at all.
        //
        // OP_TRAIT_DATA_DEPENDENT is a DIFFERENT, broader native trait (OpDescriptor.h bit 9):
        // "this op's output VALUES depend on input data" -- true of reshape, range, create_view,
        // fill, onehot, and ~80 other ops whose output SHAPE is perfectly cacheable (it comes from
        // a handful of small shape-value-control inputs, see outputShapeDependsOnInputData below)
        // even though its contents are not constant-foldable. Gating the cache on DATA_DEPENDENT
        // used to block caching for every one of those ops too; DYNAMIC_OUTPUT_SIZE (OpDescriptor.h
        // bit 31) is the trait that actually means "output SIZE depends on runtime data" and is the
        // correct bypass condition here.
        boolean dataDependent = OpTraits.has(opName(), OpTraits.DYNAMIC_OUTPUT_SIZE);

        // Check cached output shapes using an EXACT key: input shapes, dtypes, iArgs, and --
        // for ops whose output shape depends on input VALUES -- exact input values (never a
        // folded hash; see ShapeCacheKey's class doc for why a folded 64-bit polynomial cannot
        // stand in for this equality check).
        if (!dataDependent && outputShapes != null && !outputShapes.isEmpty() && oc != null) {
            ShapeCacheKey key = ShapeCacheKey.fromOpContext(
                    opName(), oc, isInplaceCall(), null, outputShapeDependsOnInputData(oc));
            if (key.equals(cachedShapeKey)) {
                return outputShapes;
            }
        }

        if (descriptor == null) {
            throw new IllegalStateException("Could not find descriptor for op: " + opName()
                    + (DynamicCustomOp.class == this.getClass() ? "" : " - class: " + getClass().getName()));
        }


        //not fully initialized: missing integer args
        int nI = oc != null ? oc.numIArguments() : numIArguments();
        if (descriptor.getNumIArgs() >= 0 && nI < descriptor.getNumIArgs()) {
            throw new IllegalStateException(String.format("Could not calculate output shape for op %s: not fully initialized (%d IArgs specified, " +
                    "%d required)", getClass().getName(), nI, descriptor.getNumIArgs()));

        }


        //not fully initialized: missing floating point args
        int nT = oc != null ? oc.numTArguments() : numTArguments();
        if (descriptor.getNumTArgs() >= 0 && nT < descriptor.getNumTArgs()) {
            throw new IllegalStateException(String.format("Could not calculate output shape for op %s: not fully initialized (%d TArgs specified, " +
                    "%d required)", getClass().getName(), nT, descriptor.getNumTArgs()));

        }

        //not fully initialized: missing INDArray input args
        int nIn = oc != null ? oc.numInputArguments() : numInputArguments();
        if(descriptor.getNumInputs() >= 0 && nIn < descriptor.getNumInputs()) {
            throw new IllegalStateException(String.format("Could not calculate output shape for op %s: not fully initialized (%d input (INDArray) args specified, " +
                    "%d required)", getClass().getName(), nIn, descriptor.getNumInputs()));

        }

        // Try Java-side shape inference first (avoids JNI overhead)
        List<DataBuffer> ret = calculateOutputShapeFromInputs(oc);

        // Fall back to C++ shape function if Java-side didn't provide a result
        if (ret == null || ret.isEmpty()) {
            if(oc == null)
                ret = Nd4j.getExecutioner().calculateOutputShape(this);
            else
                ret = Nd4j.getExecutioner().calculateOutputShape(this, oc);
        }

        // Cache result with an exact key. Never for DYNAMIC_OUTPUT_SIZE ops -- see above.
        if (!dataDependent && oc != null && ret != null && !ret.isEmpty()) {
            outputShapes = ret;
            cachedShapeKey = ShapeCacheKey.fromOpContext(
                    opName(), oc, isInplaceCall(), null, outputShapeDependsOnInputData(oc));
        }

        return ret;
    }

    /**
     * Calculate output shape directly from input arrays in Java, avoiding JNI overhead.
     *
     * <p>Override this method in subclasses to provide fast Java-side shape inference.
     * The default implementation returns null, which causes the standard C++ shape
     * function to be called via JNI.</p>
     *
     * <p>For performance, this should be overridden for ops with simple, deterministic
     * shape relationships (e.g., elementwise ops preserve shape, matmul computes M×N, etc.)</p>
     *
     * @param oc the OpContext containing input arrays and arguments
     * @return list of output shape buffers, or null to fall back to C++ shape function
     */
    public List<DataBuffer> calculateOutputShapeFromInputs(OpContext oc) {
        // Default: return null to use C++ shape function
        return null;
    }

    /**
     * Override to return true for ops where output shape depends on input data values,
     * not just input shapes. Examples: create, reshape, expand, broadcast_to.
     * When true, input integer values are included in the shape cache signature.
     * Base implementation asks the native descriptor (OP_TRAIT_VALUE_DEPENDENT_SHAPE +
     * setShapeValueInputs()) rather than a hardcoded op-name set, so a newly declared
     * op is covered without a Java-side edit.
     *
     * <p>Takes the {@link OpContext} the op is actually executing with, and resolves the
     * native query ({@code numInputs}/{@code numIArgs}) from it rather than from this op
     * instance's own {@link #numInputArguments()}/{@link #numIArguments()}. InferenceSession
     * (see {@code executeRegularOperation}/{@code executeCustomOp}) wires inputs directly into
     * the {@link OpContext}, never through {@link #addInputArgument}, so a graph-executed op's
     * own {@code inputArguments} list stays empty and {@code numInputArguments()} reads 0 even
     * though the op has real inputs at execution time. {@code OpDescriptor::hasShapeValueInputs}
     * loops {@code numInputs} times and can only ever answer {@code true} when that count is
     * nonzero (see {@code OpDescriptor.cpp}), so the stale zero count silently answered "shape is
     * NOT value-dependent" for every such op — independent of whether it actually is — which let
     * {@link #calculateOutputShape(OpContext)}'s cache below key only on shapes/dtypes/args and
     * miss changes to the actual values driving such an op's output shape/size (e.g. a 3-input
     * {@code gather} whose axis arrives as a tensor), returning a stale cached shape on the next
     * call with the same input shape but a different control value. (Ops carrying
     * {@code OpTraits.DYNAMIC_OUTPUT_SIZE} -- {@code listdiff}, {@code unique},
     * {@code unique_with_counts}, {@code where}, {@code segment_sum}, {@code confusion_matrix},
     * {@code bincount}, ... -- never reach that cache at all regardless of this method's answer;
     * see the {@code dataDependent} check in {@link #calculateOutputShape(OpContext)}. That check
     * is deliberately NOT {@code OpTraits.DATA_DEPENDENT}: DATA_DEPENDENT means "this op's output
     * VALUES depend on input data" -- true of reshape/range/create_view/fill/onehot and ~80 other
     * ops whose output SHAPE is fully determined by a handful of small shape-value-control inputs
     * (exactly what this method answers {@code true} for) and is therefore perfectly cacheable.)
     */
    public boolean outputShapeDependsOnInputData(OpContext oc) {
        int nIn = oc != null ? oc.numInputArguments() : numInputArguments();
        int nIArgs = oc != null ? oc.numIArguments() : numIArguments();
        return OpTraits.shapeDependsOnInputValues(opName(), nIn, nIArgs);
    }

    /**
     * Override to return true for ops that don't fully write their output buffers.
     * Such ops (gather, where, scatter, unique, etc.) require pre-zeroed buffers
     * to avoid stale data corruption.
     *
     * Most ops fully write their output and can skip zeroing for performance.
     * Only override this to return true for ops with sparse output patterns.
     */
    public boolean requiresZeroedOutput() {
        return OpTraits.has(opName(), OpTraits.RETAINED_OUTPUT);
    }

    /**
     * The output dtypes of this op for inputs of the given dtypes, from the native op's KernelSpec contract: a graph
     * node has its inputs' dtypes but no arrays, so the native shape function (which runs on arrays) cannot answer,
     * while the row states how each output's type follows from the inputs. Per output, as native resolves it:
     * <ul>
     * <li>output 0's D_ARG, when the call gives one (native's free D_ARG(0) output type);</li>
     * <li>output 0 of a row whose integer argument names its type (cast, bitcast, ggml_dequantize): the type the call's
     * argument names ({@code KernelSpecContract#getOutputTypeArgument()}); a call without that argument throws;</li>
     * <li>a multi-output body's {@code likeInput}: that input's type;</li>
     * <li>a multi-output reduction's member row: that row's output type;</li>
     * <li>output 0: {@link KernelSpecContract#outputType} (the row's output rule, or the native oracle for a mixed or
     * promoting call).</li>
     * </ul>
     * An op with no row, or an output its row states no type for, throws: a subclass then states its types.
     */
    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        String name = opName();
        KernelSpecContract contract = KernelSpecContract.contract(name);
        if (contract == null) {
            throw new IllegalStateException("Op '" + name + "' (" + getClass().getName() + ") has no KernelSpec contract to "
                    + "derive its output data types from; the op's class must override calculateOutputDataTypes");
        }
        int numOutputs = getNumOutputs();
        if (numOutputs <= 0) {
            CustomOpDescriptor descriptor = getDescriptor();
            numOutputs = descriptor != null ? descriptor.getNumOutputs() : -1;
        }
        if (numOutputs <= 0) {
            numOutputs = contract.getNumOutputs();
        }
        if (numOutputs <= 0) {
            throw new IllegalStateException("Op '" + name + "' decides its output count per call; its class must override "
                    + "getNumOutputs and calculateOutputDataTypes");
        }
        DataType[] inputs = dataTypes == null ? new DataType[0] : dataTypes.toArray(new DataType[0]);
        List<DataType> out = new ArrayList<>(numOutputs);
        for (int i = 0; i < numOutputs; i++) {
            out.add(contractOutputType(contract, i, inputs));
        }
        return out;
    }

    private DataType contractOutputType(KernelSpecContract contract, int output, DataType[] inputs) {
        if (output == 0 && dArguments != null && !dArguments.isEmpty() && dArguments.get(0) != null) {
            return dArguments.get(0);
        }
        KernelSpecContract.OutputTypeArgument typeArgument = contract.getOutputTypeArgument();
        if (output == 0 && typeArgument != null) {
            int index = typeArgument.getIArgIndex();
            if (iArguments == null || index < 0 || index >= iArguments.size() || iArguments.get(index) == null) {
                throw new IllegalStateException("Op '" + contract.getName() + "' writes output 0 at the type its integer "
                        + "argument '" + typeArgument.getName() + "' (iArg " + index + ") names, and the call passes no "
                        + "such argument (iArgs " + iArguments + ", no output-0 DArg)");
            }
            return typeArgument.typeOf(iArguments.get(index));
        }
        List<KernelSpecContract.OutputSpec> outputs = contract.getOutputs();
        if (output < outputs.size()) {
            int likeInput = outputs.get(output).getLikeInput();
            if (likeInput >= 0 && likeInput < inputs.length) {
                return inputs[likeInput];
            }
        }
        KernelSpecContract.ReduceArgs reduceArgs = contract.getReduceArgs();
        if (reduceArgs != null && output < reduceArgs.getOutputRows().size()) {
            return KernelSpecContract.outputType(reduceArgs.getOutputRows().get(output), inputs);
        }
        if (output == 0) {
            return KernelSpecContract.outputType(contract.getName(), inputs);
        }
        throw new IllegalStateException("Op '" + contract.getName() + "': its KernelSpec contract states no type for output "
                + output + " over inputs " + Arrays.toString(inputs) + "; the op's class must override calculateOutputDataTypes");
    }

    @Override
    public CustomOpDescriptor getDescriptor() {
        val map = Nd4j.getExecutioner().getCustomOperations();
        return map.get(opName());
    }

    @Override
    public void assertValidForExecution() {
        val descriptor = getDescriptor();
        if (descriptor == null)
            throw new NoOpNameFoundException("No descriptor found for op name " + opName());

        if (descriptor.getNumInputs() > 0 && numInputArguments() < descriptor.getNumInputs()) {
            if(sameDiff == null) {
                throw new ND4JIllegalStateException("Op [" + opName() + "] failure for [" + this.getOwnName() + "]: Number of inputs is invalid for execution. "
                        + numInputArguments() + " were provided but " + descriptor.getNumInputs() + " are required for execution");
            } else {
                String[] inputNames = sameDiff.getInputsForOp(this);
                String[] arrayShapes = new String[inputNames.length];
                for( int i = 0; i < inputNames.length; i++) {
                    INDArray arr = sameDiff.getVariable(inputNames[i]).getArr();
                    arrayShapes[i] = (arr == null ? "<no array present>" : Arrays.toString(arr.shape()));
                }
                throw new ND4JIllegalStateException("Op [" + opName() + "] failure for [" + this.getOwnName() + "]: Number of inputs is invalid for execution. "
                        + numInputArguments() + " were provided but " + descriptor.getNumInputs() + " are required for execution. Input variable names: " + Arrays.toString(inputNames)
                        + ". Input variable array shapes: " + Arrays.toString(arrayShapes));
            }
        }

        if (descriptor.getNumOutputs() > 0 && numOutputArguments() < descriptor.getNumOutputs())
            throw new ND4JIllegalStateException("Op [" + opName() +"] failure for [" + this.getOwnName() + "]: Number of outputs is invalid for execution. Specified [" + numOutputArguments() + "] but should be [" + descriptor.getNumOutputs()  +"]");

        //< 0 means dynamic size
        if (descriptor.getNumIArgs() >= 0 && numIArguments() < descriptor.getNumIArgs())
            throw new ND4JIllegalStateException("Op [" + opName() +"] failure for [" + this.getOwnName() + "]: Number of integer arguments is invalid for execution. Specified [" + numIArguments() + "] but should be [" + descriptor.getNumIArgs()  +"]");

        if (descriptor.getNumTArgs() >= 0 && numTArguments() < descriptor.getNumTArgs())
            throw new ND4JIllegalStateException("Op [" + opName() + "] failure for [" + this.getOwnName() + "]: Number of inputs is invalid for execution. Specified [" + numTArguments() + "] but should be [" + descriptor.getNumTArgs() +"]");

    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        throw new UnsupportedOperationException("Please extend DynamicCustomOp.doDiff to support SameDiff backprop " +
                "operations. Op: " + getClass().getName());
    }

    @Override
    public String toString() {
        return opName();
    }

    @Override
    public boolean[] bArgs() {
        val result = new boolean[bArguments == null ? 0 : bArguments.size()];

        for (int e = 0; e < result.length; e++)
            result[e] = bArguments.get(e);

        return result;
    }

    @Override
    public void addBArgument(boolean... arg) {
        if(arg != null) {
            for (val b : arg)
                bArguments.add(b);
        }
    }

    @Override
    public Boolean getBArgument(int index) {
        return bArguments.get(index);
    }


    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " + opName());
    }


    @Override
    public Op.Type opType() {
        return Op.Type.CUSTOM;
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {

    }

    @Override
    public void initFromOnnx(Onnx.NodeProto node, SameDiff initWith, Map<String, Onnx.AttributeProto> attributesForNode, Onnx.GraphProto graph) {

    }

    @Override
    public void clearArrays(){
        inputArguments.clear();
        outputArguments.clear();
    }

    protected static SDVariable[] wrapOrNull(SDVariable in){
        return in == null ? null : new SDVariable[]{in};
    }

    protected static INDArray[] wrapOrNull(INDArray in){
        return in == null ? null : new INDArray[]{in};
    }

    protected static <T> T[] wrapFilterNull(T... in) {
        int count = 0;
        for( int i = 0; i < in.length; i++) {
            if (in[i] != null) count++;
        }

        T[] out = (T[]) Array.newInstance(in.getClass().getComponentType(), count);
        int j = 0;
        for( int i = 0; i < in.length; i++) {
            if(in[i] != null) {
                out[j++] = in[i];
            }
        }
        return out;
    }


    public static class DynamicCustomOpsBuilder {
        protected String opName;
        protected int numInputs;
        protected int numOutputs;
        protected int numTArguments;
        protected int numIArguments;
        protected int numBArguments;
        protected int numSArguments;
        protected boolean inplaceCall;
        protected boolean inplaceAllowed;
        protected long opHash;
        protected List<DataBuffer> outputShapes = new ArrayList<>();

        private List<INDArray> inputArguments = new ArrayList<>();
        private List<INDArray> outputArguments = new ArrayList<>();
        private List<Double> tArguments = new ArrayList<>();
        private List<Long> iArguments = new ArrayList<>();
        private List<DataType> dArguments = new ArrayList<>();
        private List<Boolean> bArguments = new ArrayList<>();
        private List<String> sArguments = new ArrayList<>();

        protected DynamicCustomOpsBuilder(String opName, long hash, int numInputs, int numOutputs, boolean inplaceAllowed, int numTArguments, int numIArguments) {
            this(opName,hash,numInputs,numOutputs,inplaceAllowed,numTArguments,numIArguments,0);
        }

        protected DynamicCustomOpsBuilder(String opName, long hash, int numInputs, int numOutputs, boolean inplaceAllowed, int numTArguments, int numIArguments,int numSArguments) {
            this.opHash = hash;
            this.opName = opName;
            this.numInputs = numInputs;
            this.numOutputs = numOutputs;
            this.numIArguments = numIArguments;
            this.numTArguments = numTArguments;
            this.numSArguments = numSArguments;
            this.inplaceAllowed = inplaceAllowed;
        }

        /**
         * This method
         * takes arbitrary number of input INDArrays in, as Op input
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate lengths/shapes.
         *
         * @param inputs
         * @return
         */
        public DynamicCustomOpsBuilder addInputs(INDArray... inputs) {
            if (inputs == null)
                throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects input arguments. Null was passed instead.");

            for (val in : inputs)
                inputArguments.add(in);

            return this;
        }

        /**
         * This method takes arbitrary number of
         * output INDArrays in, to store operation result
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate lengths/shapes.
         *
         * @param outputs
         * @return
         */
        public DynamicCustomOpsBuilder addOutputs(INDArray... outputs) {
            if (numOutputs >= 0) {
                if (outputs == null)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numOutputs + " arguments. Null was passed instead.");

                if (numOutputs > outputs.length)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numOutputs + " arguments, but " + outputs.length + " was passed to constructor");
            }

            for (val in : outputs)
                outputArguments.add(in);

            return this;
        }


        /**
         * Whether an op call is in place or not.
         *
         * @param reallyCall
         * @return
         */
        public DynamicCustomOpsBuilder callInplace(boolean reallyCall) {
            if (reallyCall && !inplaceAllowed)
                throw new ND4JIllegalStateException("Requested op can't be called inplace");

            this.inplaceCall = reallyCall;
            return this;
        }

        /**
         * This method takes arbitrary number of Integer arguments for op,
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate values.
         *
         * @param iargs
         * @return
         */
        public DynamicCustomOpsBuilder addIntegerArguments(List<Long> iargs) {
            if (numIArguments >= 0) {
                if (iargs == null)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects " + numIArguments + " integer arguments. Null was passed instead.");

                if (numIArguments > iargs.size())
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numIArguments + " integer arguments, but "
                            + iargs.size() + " was passed to constructor");
            }

            for (val in : iargs)
                iArguments.add(in.longValue());

            return this;
        }

        /**
         * This method takes arbitrary number of String arguments for op,
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate values.
         *
         * @param sArgs
         * @return
         */
        public DynamicCustomOpsBuilder addStringArguments(List<String> sArgs) {
            if (numSArguments >= 0) {
                if (sArgs == null)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects " + numSArguments + " string arguments. Null was passed instead.");

                if (numSArguments > sArgs.size())
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numSArguments + " string arguments, but "
                            + sArgs.size() + " was passed to constructor");
            }

            for (val in : sArgs)
                sArguments.add(in);

            return this;
        }

        /**
         * This method takes arbitrary number of String arguments for op,
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate values.
         *
         * @param arg
         * @return
         */
        public DynamicCustomOpsBuilder addStringArguments(String arg) {
            if (numSArguments != 1 && numSArguments > 0)
                throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects " + numSArguments + " string arguments. One arg was passed instead.");

            sArguments.add(arg);

            return this;
        }

        /**
         * This method takes arbitrary number of String arguments for op,
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate values.
         *
         * @param sArgs
         * @return
         */
        public DynamicCustomOpsBuilder addStringArguments(String... sArgs) {
            if (numSArguments >= 0) {
                if (sArgs == null)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numSArguments + " integer arguments. Null was passed instead.");

                if (numSArguments > sArgs.length)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numSArguments + " integer arguments, but " + sArgs.length + " was passed to constructor");
            }

            for (val in : sArgs)
                sArguments.add(in);

            return this;
        }

        /**
         * This method takes arbitrary number of Integer arguments for op,
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate values.
         *
         * @param arg
         * @return
         */
        public DynamicCustomOpsBuilder addIntegerArguments(long arg) {
            if (numIArguments != 1 && numIArguments > 0)
                throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects " + numIArguments + " integer arguments. One arg was passed instead.");

            iArguments.add(arg);

            return this;
        }

        /**
         * This method takes arbitrary number of Integer arguments for op,
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate values.
         *
         * @param iargs
         * @return
         */
        public DynamicCustomOpsBuilder addIntegerArguments(long... iargs) {
            if (numIArguments >= 0) {
                if (iargs == null)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numIArguments + " integer arguments. Null was passed instead.");

                if (numIArguments > iargs.length)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numIArguments + " integer arguments, but " + iargs.length + " was passed to constructor");
            }

            for (val in : iargs)
                iArguments.add(Long.valueOf((long) in));

            return this;
        }


        /**
         * This method takes arbitrary number of Integer arguments for op,
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate values.
         *
         * @param iargs
         * @return
         */
        public DynamicCustomOpsBuilder addIntegerArguments(int... iargs) {
            if (numIArguments >= 0) {
                if (iargs == null)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numIArguments + " integer arguments. Null was passed instead.");

                if (numIArguments > iargs.length)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numIArguments + " integer arguments, but " + iargs.length + " was passed to constructor");
            }

            for (val in : iargs)
                iArguments.add((long) in);

            return this;
        }

        /**
         * This method takes arbitrary number of Integer arguments for op,
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate values.
         *
         * @param bargs
         * @return
         */
        public DynamicCustomOpsBuilder addBooleanArguments(boolean... bargs) {
            for (val in : bargs)
                bArguments.add(in);

            return this;
        }

        /**
         * This method takes arbitrary number of Integer arguments for op,
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate values.
         *
         * @param bargs
         * @return
         */
        public DynamicCustomOpsBuilder addBooleanArguments(List<Boolean> bargs) {
            for (val in : bargs)
                bArguments.add(in);

            return this;
        }

        /**
         * This method takes arbitrary number of Double arguments for op,
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate values.
         *
         * @return
         */
        public DynamicCustomOpsBuilder addFloatingPointArguments(Double... targs) {
            if (numTArguments >= 0) {
                if (targs == null)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numTArguments + " integer arguments. Null was passed instead.");

                if (numTArguments > targs.length)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numTArguments + " integer arguments, but " + targs.length + " was passed to constructor");
            }

            for (val in : targs)
                tArguments.add(in);

            return this;
        }


        /**
         * This method takes arbitrary number of Double arguments for op,
         * Note that this ACCUMULATES arguments. You are able to call this method
         * multiple times and it will add arguments to a list.
         * PLEASE NOTE: this method does NOT validate values.
         *
         * @return
         */
        public DynamicCustomOpsBuilder addFloatingPointArguments(List<Double> targs) {
            if (numTArguments >= 0) {
                if (targs == null)
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numTArguments + " integer arguments. Null was passed instead.");

                if (numTArguments > targs.size())
                    throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numTArguments + " integer arguments, but " + targs.size() + " was passed to constructor");
            }

            for (val in : targs)
                tArguments.add(in);

            return this;
        }


        /**
         * Adds an output shape
         *
         * @param shape
         * @return
         */


        public DynamicCustomOpsBuilder addOutputShape(DataBuffer shape) {
            this.outputShapes.add(shape);
            return this;
        }


        public DynamicCustomOp build() {
            if (numInputs >= 0 && inputArguments.size() < numInputs)
                throw new ND4JIllegalStateException("CustomOp [" + opName + "] expects at least " + numInputs
                        + " arguments, but " + inputArguments.size() + " were provided");
            val result = new DynamicCustomOp(opName);
            result.inputArguments = inputArguments;
            result.outputArguments = outputArguments;
            result.iArguments = iArguments;
            result.tArguments = tArguments;
            result.bArguments = bArguments;
            result.dArguments = dArguments;
            result.sArguments = sArguments;
            result.inplaceCall = inplaceCall;
            result.hash = opHash;
            result.outputShapes = outputShapes;

            return result;
        }

        public int getNumOutputs(){
            return -1;
        }
    }

    @Override
    public void configureFromArguments() {
        //default no op
    }

    @Override
    public Map<String, Map<String, PropertyMapping>> mappingsForFunction() {
        return super.mappingsForFunction();
    }

    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        OpNamespace.OpDescriptor opDescriptor = OpDescriptorHolder.descriptorForOpName(opName());
        if (opDescriptor == null) {
            super.setPropertiesForFunction(properties);
            return;
        }

        // Properties backed only by an OpDescriptor ArgDescriptor (e.g. "eps" on RmsNorm/SkipRmsNorm,
        // "dimensions" on SizeAt, "scaleArg" on DotProductAttentionV2) are restored into the native
        // argument lists below; skip DifferentialFunction's reflection lookup for those so deserialization
        // does not emit spurious "No fields found for property name ..." warnings, while still restoring
        // any property that matches a Java field and warning on genuinely unknown properties.
        Set<String> descriptorArgNames = new HashSet<>();
        for (OpNamespace.ArgDescriptor argDescriptor : opDescriptor.getArgDescriptorList()) {
            descriptorArgNames.add(argDescriptor.getName());
        }
        Map<String, Field> fields = DifferentialFunctionClassHolder.getInstance().getFieldsForFunction(this);
        Map<String, Object> fieldOrUnknownProperties = new LinkedHashMap<>();
        for (Map.Entry<String, Object> entry : properties.entrySet()) {
            String key = entry.getKey();
            if ((fields != null && fields.containsKey(key)) || !descriptorArgNames.contains(key)) {
                fieldOrUnknownProperties.put(key, entry.getValue());
            }
        }
        if (!fieldOrUnknownProperties.isEmpty()) {
            super.setPropertiesForFunction(fieldOrUnknownProperties);
        }

        Map<Integer, String> stringValues = new TreeMap<>();
        Map<Integer, Boolean> boolValues = new TreeMap<>();
        Map<Integer, Double> doubleValues = new TreeMap<>();
        Map<Integer, Long> longValues = new TreeMap<>();
        Map<Integer, DataType> dataTypeValues = new TreeMap<>();
        for (OpNamespace.ArgDescriptor argDescriptor : opDescriptor.getArgDescriptorList()) {
            if (!properties.containsKey(argDescriptor.getName())) {
                continue;
            }

            int argIndex = argDescriptor.getArgIndex();
            switch (argDescriptor.getArgType()) {
                case STRING:
                    String stringValue = getStringFromProperty(argDescriptor.getName(), properties);
                    if (stringValue != null) {
                        stringValues.put(argIndex, stringValue);
                    }
                    break;
                case BOOL:
                    Boolean boolValue = getBooleanFromProperty(argDescriptor.getName(), properties);
                    if (boolValue != null) {
                        boolValues.put(argIndex, boolValue);
                    }
                    break;
                case FLOAT:
                case DOUBLE:
                    Double doubleValue = getDoubleValueFromProperty(argDescriptor.getName(), properties);
                    if (doubleValue != null) {
                        doubleValues.put(argIndex, doubleValue);
                    }
                    break;
                case INT32:
                case INT64:
                    Long longValue = getLongValueFromProperty(argDescriptor.getName(), properties);
                    if (longValue != null) {
                        longValues.put(argIndex, longValue);
                    }
                    break;
                case DATA_TYPE:
                    DataType dataType = getDataTypeFromProperty(argDescriptor.getName(), properties);
                    if (dataType != null) {
                        dataTypeValues.put(argIndex, dataType);
                    }
                    break;
            }
        }

        setListValues(sArguments, stringValues);
        setListValues(bArguments, boolValues);
        setListValues(tArguments, doubleValues);
        setListValues(iArguments, longValues);
        setListValues(dArguments, dataTypeValues);
    }

    @Override
    public Object getValue(Field property) {
        return super.getValue(property);
    }

    @Override
    public void setValueFor(Field target, Object value) {
        super.setValueFor(target, value);
    }


    @Override
    public Map<String, Object> propertiesForFunction() {
        OpNamespace.OpDescriptor opDescriptor = OpDescriptorHolder.descriptorForOpName(opName());
        Map<String,Object> ret = new LinkedHashMap<>();
        if (opDescriptor == null) {
            log.warn("No op descriptor found for op '{}' (class: {}), returning empty properties",
                    opName(), getClass().getName());
            return ret;
        }
        Map<String,Object> fieldBackedProperties = null;
        for(OpNamespace.ArgDescriptor argDescriptor : opDescriptor.getArgDescriptorList()) {
            switch(argDescriptor.getArgType()) {
                case STRING:
                    if(argDescriptor.getArgIndex() < numSArguments()) {
                        ret.put(argDescriptor.getName(), getSArgument(argDescriptor.getArgIndex()));
                    } else {
                        fieldBackedProperties = maybeGetFieldBackedProperties(fieldBackedProperties);
                        if (fieldBackedProperties.containsKey(argDescriptor.getName())) {
                            ret.put(argDescriptor.getName(), fieldBackedProperties.get(argDescriptor.getName()));
                        }
                    }
                    break;
                case BOOL:
                    if(argDescriptor.getArgIndex() < numBArguments()) {
                        ret.put(argDescriptor.getName(), getBArgument(argDescriptor.getArgIndex()));
                    } else {
                        fieldBackedProperties = maybeGetFieldBackedProperties(fieldBackedProperties);
                        if (fieldBackedProperties.containsKey(argDescriptor.getName())) {
                            ret.put(argDescriptor.getName(), fieldBackedProperties.get(argDescriptor.getName()));
                        }
                    }
                    break;
                case FLOAT:
                case DOUBLE:
                    if(argDescriptor.getArgIndex() < numTArguments()) {
                        ret.put(argDescriptor.getName(), getTArgument(argDescriptor.getArgIndex()));
                    } else {
                        fieldBackedProperties = maybeGetFieldBackedProperties(fieldBackedProperties);
                        if (fieldBackedProperties.containsKey(argDescriptor.getName())) {
                            ret.put(argDescriptor.getName(), fieldBackedProperties.get(argDescriptor.getName()));
                        }
                    }
                    break;
                case INT32:
                case INT64:
                    if(argDescriptor.getArgIndex() < numIArguments()) {
                        ret.put(argDescriptor.getName(), getIArgument(argDescriptor.getArgIndex()));
                    } else {
                        fieldBackedProperties = maybeGetFieldBackedProperties(fieldBackedProperties);
                        if (fieldBackedProperties.containsKey(argDescriptor.getName())) {
                            ret.put(argDescriptor.getName(), fieldBackedProperties.get(argDescriptor.getName()));
                        }
                    }
                    break;
                case DATA_TYPE:
                    if(argDescriptor.getArgIndex() < numDArguments()) {
                        ret.put(argDescriptor.getName(), dArguments.get(argDescriptor.getArgIndex()));
                    } else {
                        fieldBackedProperties = maybeGetFieldBackedProperties(fieldBackedProperties);
                        if (fieldBackedProperties.containsKey(argDescriptor.getName())) {
                            ret.put(argDescriptor.getName(), fieldBackedProperties.get(argDescriptor.getName()));
                        }
                    }
                    break;
            }
        }
        return ret;
    }

    private DataType getDataTypeFromProperty(String propertyName, Map<String, Object> properties) {
        if (!properties.containsKey(propertyName)) {
            return null;
        }

        Object value = properties.get(propertyName);
        if (value instanceof DataType) {
            return (DataType) value;
        } else if (value instanceof String) {
            return DataType.valueOf((String) value);
        } else if (value instanceof String[]) {
            String[] values = (String[]) value;
            return values.length > 0 ? DataType.valueOf(values[0]) : null;
        }

        return null;
    }

    private Map<String,Object> maybeGetFieldBackedProperties(Map<String,Object> existing) {
        if (existing != null) {
            return existing;
        }

        try {
            return super.propertiesForFunction();
        } catch (RuntimeException e) {
            return Collections.emptyMap();
        }
    }

    /**
     * Applies descriptor-indexed property values to an argument list in ascending index order. The
     * serialized argument arrays hold every slot the op was built with, so a value whose index lies
     * past a slot nobody supplies comes from a field the op never passed to the native op. It is not
     * written: reaching it would mean padding the missing slot with an invented (null) argument. The
     * field itself is still restored by name through {@link DifferentialFunction#setPropertiesForFunction}.
     */
    private static <T> void setListValues(List<T> list, Map<Integer, T> valuesByIndex) {
        for (Map.Entry<Integer, T> entry : valuesByIndex.entrySet()) {
            int index = entry.getKey();
            if (index > list.size()) {
                break;
            }
            if (index == list.size()) {
                list.add(entry.getValue());
            } else {
                list.set(index, entry.getValue());
            }
        }
    }
}
