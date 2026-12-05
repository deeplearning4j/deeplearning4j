/*
 * ******************************************************************************
 * *
 * *
 * * This program and the accompanying materials are made available under the
 * * terms of the Apache License, Version 2.0 which is available at
 * * https://www.apache.org/licenses/LICENSE-2.0.
 * *
 * * See the NOTICE file distributed with this work for additional
 * * information regarding copyright ownership.
 * * Unless required by applicable law or agreed to in writing, software
 * * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * * License for the specific language governing permissions and limitations
 * * under the License.
 * *
 * * SPDX-License-Identifier: Apache-2.0
 * *****************************************************************************
 */
package org.nd4j.linalg.api.ops.custom;

import lombok.Builder;
import lombok.Data;
import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.ExecutionResult;
import org.nd4j.autodiff.samediff.config.SDValue;
import org.nd4j.autodiff.util.SameDiffUtils;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.layers.ExternalErrorsFunction;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.factory.Nd4j;

import java.util.*;

@Slf4j
public class Invoke extends DynamicCustomOp {

    @Getter
    private String functionName;
    @Getter
    private String[] inputVarNames;
    @Getter
    private String[] outputVarNames;
    @Getter
    private String[] subGraphInputVarNames;
    @Getter
    private String[] subGraphOutputVarNames;

    public Invoke() {
    }

    @Data
    @Builder
    public static class InvokeParams {
        private String functionName;
        private SDVariable[] inputs;
        private String[] inputVarNames;
        private String[] outputVarNames;
        private String[] subGraphInputVarNames;
        private String[] subGraphOutputVarNames;
    }


    public Invoke(SameDiff sameDiff,InvokeParams invokeParams) {
        super(sameDiff,invokeParams.inputs);
        this.outputVarNames = invokeParams.outputVarNames;
        this.functionName = invokeParams.functionName;
        this.inputVarNames = invokeParams.inputVarNames;
        this.subGraphInputVarNames = invokeParams.subGraphInputVarNames;
        this.subGraphOutputVarNames = invokeParams.subGraphOutputVarNames;
        // Centralize initialization logic
        configureWithSameDiff(sameDiff);
    }

    public static ExecutionResult doInvoke(DifferentialFunction op, Map<String,INDArray> placeHolders, Map<String, SDValue> valuePlaceHolders) {
        Invoke invoke = (Invoke) op;
        String funcName = invoke.getFunctionName();
        SameDiff instance = op.getSameDiff().getFunction(funcName);
        SDVariable[] args = op.args();

        String[] inputVarNameMappings = invoke.getInputVarNames();
        String[] subGraphInputNames = invoke.subGraphInputVarNames;
        if(subGraphInputNames == null)
            subGraphInputNames = inputVarNameMappings;

        SDVariable[] outputs = op.outputVariables();

        if(inputVarNameMappings == null) {
            inputVarNameMappings = new String[args.length];
            for(int i = 0; i < inputVarNameMappings.length; i++) {
                inputVarNameMappings[i] = args[i].name();
            }
        }

        String[] outputVarNameMappings = invoke.getOutputVarNames();
        if(outputVarNameMappings == null) {
            outputVarNameMappings = new String[outputs.length];
            for(int i = 0; i < outputs.length; i++) {
                outputVarNameMappings[i] = outputs[i].name();
            }
        }

        String[] subGraphOutputNames = invoke.subGraphOutputVarNames;
        if(subGraphOutputNames == null)
            subGraphOutputNames = outputVarNameMappings;

        List<String> relevantOutputNames = Arrays.asList(subGraphOutputNames);
        if(valuePlaceHolders.isEmpty()) {
            Map<String,INDArray> inputMap = new LinkedHashMap<>();
            for(int i = 0; i < inputVarNameMappings.length; i++) {
                inputMap.put(subGraphInputNames[i],placeHolders.get(op.argNames()[i]));
            }

            Map<String, INDArray> output = instance.output(inputMap, relevantOutputNames);
            // Callers take the results by position: result i is this op's output i, the sub-graph's
            // output subGraphOutputNames[i], in whatever order output() returned them.
            Map<String, INDArray> ordered = new LinkedHashMap<>();
            for (int i = 0; i < outputVarNameMappings.length; i++) {
                ordered.put(outputs[i].name(), output.get(subGraphOutputNames[i]));
            }
            return ExecutionResult.builder()
                    .outputs(ExecutionResult.pack(ordered))
                    .build();
        } else {
            Map<String,SDValue> valueInputs = new LinkedHashMap<>();
            for(int i = 0; i < inputVarNameMappings.length; i++) {
                valueInputs.put(subGraphInputNames[i],valuePlaceHolders.get(op.argNames()[i]));
            }

            Map<String,SDValue> valueOutputs = instance.outputValues(valueInputs,relevantOutputNames);
            Map<String,SDValue> result = new LinkedHashMap<>();
            for(int i = 0; i < outputVarNameMappings.length; i++) {
                result.put(outputs[i].name(), valueOutputs.get(subGraphOutputNames[i]));
            }

            return ExecutionResult.builder()
                    .valueOutputs(result)
                    .build();
        }
    }

    /**
     * Resolve the sub-graph's own input (placeholder) names using the same fallback chain
     * {@link #doInvoke} uses: an explicit {@code subGraphInputVarNames} override, then
     * {@code inputVarNames}, then the parent-level argument names themselves.
     */
    private String[] resolveSubGraphInputNamesForDiff() {
        if (subGraphInputVarNames != null) {
            return subGraphInputVarNames;
        }
        if (inputVarNames != null) {
            return inputVarNames;
        }
        SDVariable[] a = args();
        String[] names = new String[a.length];
        for (int i = 0; i < a.length; i++) {
            names[i] = a[i].name();
        }
        return names;
    }

    /**
     * Resolve the sub-graph's own output names using the same fallback chain {@link #doInvoke}
     * uses: an explicit {@code subGraphOutputVarNames} override, then {@code outputVarNames},
     * then this op's own (parent-level) output variable names.
     */
    private String[] resolveSubGraphOutputNamesForDiff() {
        if (subGraphOutputVarNames != null) {
            return subGraphOutputVarNames;
        }
        if (outputVarNames != null) {
            return outputVarNames;
        }
        SDVariable[] outs = outputVariables();
        String[] names = new String[outs.length];
        for (int i = 0; i < outs.length; i++) {
            names[i] = outs[i].name();
        }
        return names;
    }

    /**
     * Gradients through {@code invoke}: this op is a black-box call to an independently
     * differentiable sub-graph ({@code sameDiff.getFunction(functionName)}), so its own
     * backward pass is itself delegated to another {@code invoke} of that sub-function's
     * gradient — reusing exactly the same splice/inline machinery
     * ({@code DynamicShapePlanCompiler#expandInvokes}) that handles the forward call,
     * recursively, for both nested invoke and invoke-of-a-function-that-itself-invokes.
     *
     * <p>The sub-function's gradient is obtained the same way any external caller injects a
     * gradient into a sub-graph: one single-argument {@link ExternalErrorsFunction} per
     * sub-graph output (never one EEF with multiple args — {@code ExternalErrorsFunction}'s own
     * {@code getGradPlaceholderName()} is keyed off its first arg only, so one EEF per output is
     * required for correct placeholder naming), each injecting this op's own upstream gradient
     * for that output. {@code func.createGradFunction(...)} then builds {@code func}'s "grad"
     * SameDiff instance using SameDiff's own standard backward pass — the exact same mechanism
     * used everywhere else in the codebase, not a reimplementation.</p>
     *
     * <p>Non-floating-point sub-graph inputs never have a gradient (standard SameDiff
     * convention) and are returned as {@code null} in the result list without being routed
     * through the gradient invoke at all. Floating-point sub-graph inputs with no gradient path
     * to any of the EEF-seeded outputs get {@code zerosLike(...)}, matching the same
     * "disconnected FP variable" convention {@link SameDiff#createGradFunction} itself uses.</p>
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        Preconditions.checkState(sameDiff != null,
                "Invoke op '%s' has no SameDiff instance set; cannot compute gradients.", getOwnName());
        Preconditions.checkState(functionName != null,
                "Invoke op '%s' has no function name set; cannot compute gradients.", getOwnName());
        SameDiff func = sameDiff.getFunction(functionName);
        Preconditions.checkState(func != null,
                "Invoke op '%s' references function '%s' which could not be resolved on its owning " +
                        "SameDiff instance during backprop. If this Invoke survives into a gradient " +
                        "(backward) graph, SameDiff.createGradFunction() must propagate " +
                        "sameDiffFunctionInstances into that backward graph for Invoke.doDiff to resolve " +
                        "its sub-function.", getOwnName(), functionName);

        SDVariable[] parentArgs = args();
        SDVariable[] parentOutputs = outputVariables();
        Preconditions.checkState(f1.size() == parentOutputs.length,
                "Invoke op '%s': expected %s upstream gradient(s) (one per output) but received %s",
                getOwnName(), parentOutputs.length, f1.size());

        String[] subInNames = resolveSubGraphInputNamesForDiff();
        String[] subOutNames = resolveSubGraphOutputNamesForDiff();
        Preconditions.checkState(subOutNames.length == parentOutputs.length,
                "Invoke op '%s': sub-graph output count (%s) does not match this op's own output count (%s)",
                getOwnName(), subOutNames.length, parentOutputs.length);
        // diff()'s default variablesExpectingGrads() == args(), so the returned gradient list
        // must be exactly args().length long, in the same order — the same positional contract
        // doInvoke() itself relies on between subGraphInputNames[i] and op.argNames()[i].
        Preconditions.checkState(subInNames.length == parentArgs.length,
                "Invoke op '%s': sub-graph input count (%s) does not match this op's own argument count (%s)",
                getOwnName(), subInNames.length, parentArgs.length);

        // Build (once per distinct sub-function) a gradient function of `func`, seeded by one
        // single-output ExternalErrorsFunction per sub-graph output. Reuses func's own "grad"
        // slot: if a gradient function already exists for `func`, assume it was built by this
        // same path (and so already has the "<subOutName>-grad" seed placeholders) rather than
        // rebuilding it.
        List<String> gradSeedPlaceholderNames = new ArrayList<>(subOutNames.length);
        SameDiff funcGrad;
        if (func.hasGradientFunction()) {
            funcGrad = func.getFunction("grad");
            for (String subOutName : subOutNames) {
                gradSeedPlaceholderNames.add(subOutName + "-grad");
            }
        } else {
            for (String subOutName : subOutNames) {
                SDVariable subOut = func.getVariable(subOutName);
                Preconditions.checkState(subOut != null,
                        "Invoke op '%s': sub-graph output '%s' not found in function '%s'",
                        getOwnName(), subOutName, functionName);
                ExternalErrorsFunction eef = SameDiffUtils.externalErrors(func, null, subOut);
                gradSeedPlaceholderNames.add(eef.getGradPlaceholderName());
            }
            List<String> fpSubInNames = new ArrayList<>();
            for (String subInName : subInNames) {
                SDVariable subIn = func.getVariable(subInName);
                if (subIn != null && subIn.dataType().isFPType()) {
                    fpSubInNames.add(subInName);
                }
            }
            func.createGradFunction(fpSubInNames.toArray(new String[0]));
            funcGrad = func.getFunction("grad");
        }
        Preconditions.checkState(funcGrad != null,
                "Invoke op '%s': failed to build a gradient function for '%s'", getOwnName(), functionName);

        // One gradient slot per differentiable (floating point) sub-graph input: the real
        // backprop result if one exists, zerosLike(...) otherwise (disconnected FP input).
        boolean[] inputIsDifferentiable = new boolean[subInNames.length];
        List<String> gradOutputNamesDense = new ArrayList<>();
        for (int i = 0; i < subInNames.length; i++) {
            SDVariable subIn = funcGrad.getVariable(subInNames[i]);
            Preconditions.checkState(subIn != null,
                    "Invoke op '%s': sub-graph input '%s' not found in the gradient function for '%s'",
                    getOwnName(), subInNames[i], functionName);
            if (!subIn.dataType().isFPType()) {
                inputIsDifferentiable[i] = false;
                continue;
            }
            inputIsDifferentiable[i] = true;
            SDVariable grad = subIn.hasGradient() ? subIn.gradient() : null;
            if (grad == null) {
                grad = funcGrad.zerosLike(subInNames[i] + "-invokeZeroGrad", subIn);
            }
            gradOutputNamesDense.add(grad.name());
        }

        SDVariable[] denseGrads;
        if (gradOutputNamesDense.isEmpty()) {
            denseGrads = new SDVariable[0];
        } else {
            List<String> invokeSubGraphInputNames = new ArrayList<>(subInNames.length + gradSeedPlaceholderNames.size());
            List<SDVariable> invokeInputs = new ArrayList<>(parentArgs.length + f1.size());
            Collections.addAll(invokeSubGraphInputNames, subInNames);
            Collections.addAll(invokeInputs, parentArgs);
            invokeSubGraphInputNames.addAll(gradSeedPlaceholderNames);
            invokeInputs.addAll(f1);

            String gradInvokeFunctionName = functionName + "__grad";
            sameDiff.putSubFunction(gradInvokeFunctionName, funcGrad);

            String[] gradOutputVarNames = new String[gradOutputNamesDense.size()];
            for (int i = 0; i < gradOutputVarNames.length; i++) {
                gradOutputVarNames[i] = getOwnName() + "_grad_" + i;
            }

            denseGrads = sameDiff.invoke(InvokeParams.builder()
                    .functionName(gradInvokeFunctionName)
                    .inputs(invokeInputs.toArray(new SDVariable[0]))
                    .subGraphInputVarNames(invokeSubGraphInputNames.toArray(new String[0]))
                    .subGraphOutputVarNames(gradOutputNamesDense.toArray(new String[0]))
                    .outputVarNames(gradOutputVarNames)
                    .build());
        }

        List<SDVariable> result = new ArrayList<>(subInNames.length);
        int denseIdx = 0;
        for (int i = 0; i < subInNames.length; i++) {
            if (!inputIsDifferentiable[i]) {
                result.add(null);
            } else {
                result.add(denseGrads[denseIdx++]);
            }
        }
        return result;
    }

    @Override
    public SDVariable[] outputVariables() {
        if(outputVariables == null && sameDiff != null && getOwnName() != null && sameDiff.opExists(getOwnName())) {
            //Same contract as DynamicCustomOp#outputVariables(String): outputs already registered for
            //this op (a clone into another SameDiff, deserialization, graph copy) are returned, never
            //re-created - creating them again collides with the registered names.
            String[] registered = sameDiff.getOutputsForOp(this);
            if (registered != null && registered.length > 0) {
                SDVariable[] existing = new SDVariable[registered.length];
                boolean allPresent = true;
                for (int i = 0; i < registered.length; i++) {
                    existing[i] = sameDiff.getVariable(registered[i]);
                    allPresent &= existing[i] != null;
                }
                if (allPresent) {
                    this.outputVariables = existing;
                    return outputVariables;
                }
            }
        }
        if(outputVariables == null) {
            if (this.functionName == null) {
                throw new IllegalStateException("Invoke operation '" + this.getOwnName() +
                        "' has no function name set. Cannot determine output variables.");
            }

            SameDiff func = sameDiff.getFunction(this.functionName);
            if (func == null) {
                throw new IllegalArgumentException("Unable to determine output data types for variables. " +
                        "No function of '" + this.functionName + "' found in SameDiff instance!");
            }

            if (subGraphOutputVarNames == null) {
                // Try to auto-configure from the sub-graph's outputs if not explicitly set
                if (func.outputs() != null && !func.outputs().isEmpty()) {
                    log.warn("subGraphOutputVarNames is null for Invoke operation '{}' with function '{}'. " +
                                    "Auto-configuring from sub-graph outputs: {}",
                            this.getOwnName(), this.functionName, func.outputs());
                    this.subGraphOutputVarNames = func.outputs().toArray(new String[0]);
                } else {
                    throw new IllegalStateException("Invalid InvokeConfiguration found for operation '" +
                            this.getOwnName() + "'. Please specify sub graph output names. " +
                            "FunctionName: " + this.functionName + ", Sub-graph outputs: " +
                            (func.outputs() != null ? func.outputs() : "null"));
                }
            }

            SDVariable[] outputs = new SDVariable[subGraphOutputVarNames.length];
            for (int i = 0; i < subGraphOutputVarNames.length; i++) {
                String subGraphVarName = subGraphOutputVarNames[i];
                SDVariable variable = func.getVariable(subGraphVarName);
                if(variable == null) {
                    throw new IllegalStateException("No variable found in sub graph '" + this.functionName +
                            "' named '" + subGraphVarName + "' for Invoke operation '" + this.getOwnName() + "'");
                }

                String newVarName = outputVarNames != null && outputVarNames.length > i ?
                        outputVarNames[i] : (subGraphVarName + "_" + functionName);

                switch(variable.getVariableType()) {
                    case VARIABLE:
                    case ARRAY:
                    case PLACEHOLDER:
                    case SEQUENCE:
                    case CONSTANT:
                        if(variable.getShape() != null) {
                            outputs[i] = sameDiff.var(newVarName, variable.dataType(), variable.getShape());
                        } else {
                            outputs[i] = sameDiff.var(newVarName, variable.dataType());
                        }
                        outputs[i].setVariableType(VariableType.ARRAY);
                        break;
                }
            }
            this.outputVariables = outputs;
        }
        return outputVariables;
    }

    @Override
    public int getNumOutputs() {
        if(subGraphOutputVarNames != null)
            return subGraphOutputVarNames.length;
        else if(outputVarNames != null)
            return outputVarNames.length;

        if (sameDiff != null && functionName != null) {
            SameDiff func = sameDiff.getFunction(functionName);
            if(func != null && func.outputs() != null) {
                return func.outputs().size();
            }
        }
        return 1;
    }

    @Override
    public String opName() {
        return "invoke";
    }

    /**
     * This is the central point for finalizing the op's configuration.
     * It's called by the constructor for programmatic creation and by the
     * deserialization process after properties have been loaded from the file.
     */
    @Override
    public void configureWithSameDiff(SameDiff sameDiff) {
        // 1. Link the op to the graph instance. THIS MUST BE FIRST.
        super.configureWithSameDiff(sameDiff);

        // 2. Skip output variable calculation if we don't have the required configuration yet
        if (this.subGraphOutputVarNames == null || this.functionName == null) {
            log.debug("Invoke operation '{}' configuration incomplete during configureWithSameDiff. " +
                            "FunctionName: {}, SubGraphOutputVarNames: {}. Skipping output variable calculation.",
                    this.getOwnName(), this.functionName,
                    this.subGraphOutputVarNames != null ? Arrays.toString(this.subGraphOutputVarNames) : "null");
            return; // Skip output variable calculation for now
        }

        // 3. If outputs haven't been calculated yet and we have the required config, do it now.
        if (this.outputVariables == null) {
            try {
                // Calculate and cache the output variables
                outputVariables();
                // Register the newly created variables with the graph
                addOutputsToOp();
            } catch (Exception e) {
                log.warn("Failed to configure output variables for Invoke operation '{}': {}",
                        this.getOwnName(), e.getMessage());
            }
        }
    }


    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        if (properties == null || properties.isEmpty()) {
            log.warn("Empty or null properties map for Invoke operation '{}'", this.getOwnName());
            return;
        }

        log.info("INVOKE PROPERTIES DEBUG: Setting properties for '{}': {}", this.getOwnName(), properties);

        for (Map.Entry<String, Object> entry : properties.entrySet()) {
            String key = entry.getKey();
            Object value = entry.getValue();

            log.info("INVOKE PROPERTIES DEBUG: Processing property '{}' = {} (type: {})",
                    key, value, value != null ? value.getClass().getSimpleName() : "null");

            if (value == null) continue;

            switch (key) {
                case "functionName":
                    if(value instanceof String[]) {
                        String[] arr = (String[])  value;
                        this.functionName = arr[0];
                    } else {
                        this.functionName = (String) value;

                    }
                    log.info("INVOKE PROPERTIES DEBUG: Set functionName = '{}'", this.functionName);
                    break;
                case "subGraphOutputVarNames":
                    if (value instanceof String[]) {
                        this.subGraphOutputVarNames = (String[]) value;
                        log.info("INVOKE PROPERTIES DEBUG: Set subGraphOutputVarNames = {}", Arrays.toString(this.subGraphOutputVarNames));
                    } else if (value instanceof String) {
                        this.subGraphOutputVarNames = new String[]{(String) value};
                        log.info("INVOKE PROPERTIES DEBUG: Set subGraphOutputVarNames from single string = {}", Arrays.toString(this.subGraphOutputVarNames));
                    }
                    break;
                case "inputVarNames":
                    if (value instanceof String[]) {
                        this.inputVarNames = (String[]) value;
                    } else if (value instanceof String) {
                        this.inputVarNames = new String[]{(String) value};
                    }
                    break;
                case "outputVarNames":
                    if (value instanceof String[]) {
                        this.outputVarNames = (String[]) value;
                    } else if (value instanceof String) {
                        this.outputVarNames = new String[]{(String) value};
                    }
                    break;
                case "subGraphInputVarNames":
                    if (value instanceof String[]) {
                        this.subGraphInputVarNames = (String[]) value;
                    } else if (value instanceof String) {
                        this.subGraphInputVarNames = new String[]{(String) value};
                    }
                    break;
                default:
                    log.warn("Unknown property '{}' for Invoke operation '{}'", key, this.getOwnName());
                    break;
            }
        }

        log.info("INVOKE PROPERTIES DEBUG: Final state - functionName: '{}', subGraphOutputVarNames: {}",
                this.functionName, this.subGraphOutputVarNames != null ? Arrays.toString(this.subGraphOutputVarNames) : "null");
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        Map<String, Object> ret = new LinkedHashMap<>();
        ret.put("functionName", functionName);
        ret.put("inputVarNames", inputVarNames);
        ret.put("outputVarNames", outputVarNames);
        ret.put("subGraphInputVarNames", subGraphInputVarNames);
        ret.put("subGraphOutputVarNames", subGraphOutputVarNames);
        return ret;
    }



    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        List<DataType> ret = new ArrayList<>();
        if (sameDiff != null && functionName != null) {
            SameDiff func = sameDiff.getFunction(functionName);
            if (func != null && subGraphOutputVarNames != null) {
                for (String varName : subGraphOutputVarNames) {
                    SDVariable v = func.getVariable(varName);
                    if (v != null) {
                        ret.add(v.dataType());
                    } else {
                        ret.add(DataType.FLOAT);
                    }
                }
                return ret;
            }
        }

        for(int i = 0; i < getNumOutputs(); i++)
            ret.add(DataType.FLOAT);
        return ret;
    }

    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        List<LongShapeDescriptor> shapeDescriptors = new ArrayList<>();
        if(sameDiff != null && functionName != null) {
            SameDiff func = sameDiff.getFunction(functionName);
            if (func != null && subGraphOutputVarNames != null) {
                for (String varName : subGraphOutputVarNames) {
                    SDVariable v = func.getVariable(varName);
                    if (v != null && v.getShape() != null) {
                        shapeDescriptors.add(LongShapeDescriptor.fromShape(v.getShape(), v.dataType()));
                    } else if (v != null && v.getVariableType() == VariableType.ARRAY) {
                        // ARRAY-type sub-graph outputs get shape from execution, not a cached field.
                        // Infer shape by running the sub-graph's shape inference: feed parent
                        // input shapes into the sub-graph placeholders and compute.
                        long[] inferred = inferSubGraphOutputShape(func, v);
                        DataType dt = v.dataType() != null ? v.dataType() : DataType.DOUBLE;
                        if (inferred != null) {
                            shapeDescriptors.add(LongShapeDescriptor.fromShape(inferred, dt));
                        } else {
                            shapeDescriptors.add(LongShapeDescriptor.fromShape(new long[]{1}, dt));
                        }
                    } else {
                        shapeDescriptors.add(LongShapeDescriptor.fromShape(new long[]{1}, DataType.FLOAT));
                    }
                }
            }
        }

        if (shapeDescriptors.isEmpty()) {
            for(int i = 0; i < getNumOutputs(); i++) {
                shapeDescriptors.add(LongShapeDescriptor.fromShape(new long[]{1}, DataType.FLOAT));
            }
        }

        List<DataBuffer> outputBuffers = new ArrayList<>();
        for (LongShapeDescriptor descriptor : shapeDescriptors) {
            long[] shapeInfo = descriptor.toShapeInfo();
            outputBuffers.add(Nd4j.createBuffer(shapeInfo));
        }

        return outputBuffers;
    }

    /**
     * Infer the output shape of a sub-graph variable by propagating parent input
     * shapes into the sub-graph placeholders.
     */
    private long[] inferSubGraphOutputShape(SameDiff func, SDVariable outputVar) {
        if (subGraphInputVarNames == null || inputVarNames == null || sameDiff == null) {
            return null;
        }
        // Set sub-graph placeholder shapes from parent input shapes
        for (int i = 0; i < subGraphInputVarNames.length && i < inputVarNames.length; i++) {
            SDVariable parentInput = sameDiff.getVariable(inputVarNames[i]);
            SDVariable subInput = func.getVariable(subGraphInputVarNames[i]);
            if (parentInput != null && subInput != null) {
                long[] parentShape = parentInput.getShape();
                if (parentShape != null && subInput.getShape() == null) {
                    subInput.setShape(parentShape);
                }
            }
        }
        // Now try to get the output shape — it may resolve via shape inference
        return outputVar.getShape();
    }
}