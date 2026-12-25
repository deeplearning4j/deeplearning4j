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

package org.nd4j.autodiff.samediff.optimize.optimizations;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.ArrayHolder;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.autodiff.samediff.optimize.OptimizationHelper;
import org.nd4j.autodiff.samediff.optimize.Optimizer;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseReduceOp;
import org.nd4j.linalg.api.ops.BaseScalarOp;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMultiplication;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GeluAndMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMul;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.DivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MulOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SubOp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Exp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Swish;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Tanh;

import java.util.ArrayList;
import java.util.List;

/**
 * Activation function fusion optimizations inspired by Luminal's RowSwishMul.
 * These optimizations fuse common LLM activation patterns for better performance.
 *
 * Supported fusions:
 * - swish(x) * y -&gt; swiGLU pattern (common in LLaMA, Mistral)
 * - sigmoid(x) * x -&gt; swish(x) (SiLU activation)
 *
 * Note: Full SwiGLU (swish(x @ W_gate) * (x @ W_up)) requires the fused op to be
 * implemented in libnd4j. This optimization prepares for that by detecting the pattern.
 */
@Slf4j
public class ActivationFusionOptimizations extends BaseOptimizerSet {

    /**
     * Fuses sigmoid(x) * x -&gt; swish(x)
     *
     * This pattern is the definition of the Swish/SiLU activation:
     * swish(x) = x * sigmoid(x)
     *
     * When we see mul(sigmoid(x), x) or mul(x, sigmoid(x)), we can replace
     * it with the fused swish operation which is more efficient.
     */
    public static class FuseSigmoidMulToSwish implements Optimizer {
        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (!(op.getOp() instanceof MulOp)) {
                return false;
            }

            List<String> inputs = op.getInputsToOp();
            if (inputs == null || inputs.size() != 2) {
                return false;
            }

            // Find sigmoid input and the raw input
            String sigmoidOutputVar = null;
            String rawInputVar = null;
            SameDiffOp sigmoidOp = null;

            for (int i = 0; i < 2; i++) {
                String inputVar = inputs.get(i);
                Variable v = helper != null ? helper.getVariable(inputVar) : sd.getVariables().get(inputVar);
                if (v == null) continue;

                String producerOpName = v.getOutputOfOp();
                if (producerOpName == null) continue;

                SameDiffOp producerOp = sd.getOps().get(producerOpName);
                if (producerOp != null && producerOp.getOp() instanceof Sigmoid) {
                    sigmoidOutputVar = inputVar;
                    sigmoidOp = producerOp;
                    rawInputVar = inputs.get(1 - i);
                    break;
                }
            }

            if (sigmoidOp == null || rawInputVar == null) {
                return false;
            }

            // Check that sigmoid input matches the raw input (sigmoid(x) * x pattern)
            List<String> sigmoidInputs = sigmoidOp.getInputsToOp();
            if (sigmoidInputs == null || sigmoidInputs.isEmpty()) {
                return false;
            }

            String sigmoidInput = sigmoidInputs.get(0);
            // Compare through cast/identity/reshape ops — mixed-precision models
            // insert casts (e.g., FP16→FP32 before sigmoid) that break exact matching
            String strippedSigmoidInput = stripTrivialOps(sd, helper, sigmoidInput);
            String strippedRawInput = stripTrivialOps(sd, helper, rawInputVar);
            if (!strippedSigmoidInput.equals(strippedRawInput)) {
                // This is sigmoid(a) * b where a != b, not the swish pattern
                return false;
            }

            // Check that sigmoid output is only used by this mul
            Variable sigmoidOutVariable = helper != null ?
                helper.getVariable(sigmoidOutputVar) : sd.getVariables().get(sigmoidOutputVar);
            if (sigmoidOutVariable == null) return false;

            List<String> sigmoidOutputUsers = sigmoidOutVariable.getInputsForOp();
            if (sigmoidOutputUsers == null || sigmoidOutputUsers.size() != 1) {
                return false;
            }

            // Get the mul output
            List<String> outputs = op.getOutputsOfOp();
            if (outputs == null || outputs.isEmpty()) {
                return false;
            }
            String mulOutputVar = outputs.get(0);

            log.info("Fusing sigmoid({}) * {} -> swish({})", rawInputVar, rawInputVar, rawInputVar);

            try {
                // Create swish operation
                SDVariable xVar = sd.getVariable(rawInputVar);
                if (xVar == null) return false;

                SDVariable swishOutput = sd.nn().swish(xVar);
                String swishName = swishOutput.name();

                // Replace all uses of the mul output with swish output
                OptimizationUtils.replaceOpInputsWith(sd, helper, mulOutputVar, swishName);

                // Temporarily remove mulOutputVar from graph outputs so removeOp/
                // removeVariable guards don't refuse deletion. Without this, when
                // mulOutputVar is a graph output, removeVariable is refused and the
                // subsequent renameVariable fails with a Preconditions exception.
                List<String> graphOutputs = sd.outputs();
                boolean wasOutput = graphOutputs != null && graphOutputs.remove(mulOutputVar);

                // Remove the old mul and sigmoid operations
                OptimizationUtils.removeOp(sd, helper, op.getName());
                OptimizationUtils.removeOp(sd, helper, sigmoidOp.getName());

                // Remove old variables
                OptimizationUtils.removeVariable(sd, helper, sigmoidOutputVar);
                OptimizationUtils.removeVariable(sd, helper, mulOutputVar);

                // Rename fused output to match original output name
                if (!swishName.equals(mulOutputVar)) {
                    sd.renameVariable(swishName, mulOutputVar);
                }
                if (wasOutput) {
                    graphOutputs.add(mulOutputVar);
                }

                return true;
            } catch (Exception e) {
                log.warn("Failed to fuse sigmoid*x to swish: {}", e.getMessage());
                return false;
            }
        }
    }

    /**
     * Fuses SwiGLU pattern: swish(x) * y -&gt; swish_mul(x, y)
     *
     * SwiGLU is used in modern LLMs like LLaMA:
     * output = swish(x @ W_gate) * (x @ W_up)
     *
     * This optimizer detects swish(x) * y patterns and fuses them into
     * a single swish_mul op for better performance.
     */
    public static class FuseSwiGLUPattern implements Optimizer {
        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (!(op.getOp() instanceof MulOp)) {
                return false;
            }

            List<String> inputs = op.getInputsToOp();
            if (inputs == null || inputs.size() != 2) {
                return false;
            }

            // Find swish input
            String swishOutputVar = null;
            String otherInputVar = null;
            SameDiffOp swishOp = null;

            for (int i = 0; i < 2; i++) {
                String inputVar = inputs.get(i);
                Variable v = helper != null ? helper.getVariable(inputVar) : sd.getVariables().get(inputVar);
                if (v == null) continue;

                String producerOpName = v.getOutputOfOp();
                if (producerOpName == null) continue;

                SameDiffOp producerOp = sd.getOps().get(producerOpName);
                if (producerOp != null && producerOp.getOp() instanceof Swish) {
                    swishOutputVar = inputVar;
                    swishOp = producerOp;
                    otherInputVar = inputs.get(1 - i);
                    break;
                }
            }

            if (swishOp == null) {
                // No swish found - this is not a SwiGLU pattern
                return false;
            }

            // Check swish output is only used by this mul
            Variable swishOutVariable = helper != null ?
                helper.getVariable(swishOutputVar) : sd.getVariables().get(swishOutputVar);
            if (swishOutVariable == null) return false;

            List<String> swishOutputUsers = swishOutVariable.getInputsForOp();
            if (swishOutputUsers == null || swishOutputUsers.size() != 1) {
                return false;
            }

            // Get the swish input (x in swish(x))
            List<String> swishInputs = swishOp.getInputsToOp();
            if (swishInputs == null || swishInputs.isEmpty()) {
                return false;
            }
            String swishInputVar = swishInputs.get(0);

            // Get the mul output
            List<String> outputs = op.getOutputsOfOp();
            if (outputs == null || outputs.isEmpty()) {
                return false;
            }
            String mulOutputVar = outputs.get(0);

            log.info("Fusing SwiGLU pattern: swish({}) * {} -> swish_mul({}, {})",
                swishInputVar, otherInputVar, swishInputVar, otherInputVar);

            try {
                // Create fused swish_mul operation
                SDVariable xVar = sd.getVariable(swishInputVar);
                SDVariable yVar = sd.getVariable(otherInputVar);
                if (xVar == null || yVar == null) return false;

                // Create the fused SwishMul op - calling outputVariable() registers it with SameDiff
                SDVariable swishMulOutput = new SwishMul(sd, xVar, yVar).outputVariable();
                String swishMulName = swishMulOutput.name();

                // Replace all uses of the mul output with swish_mul output
                OptimizationUtils.replaceOpInputsWith(sd, helper, mulOutputVar, swishMulName);

                // Temporarily remove mulOutputVar from graph outputs so removeOp/
                // removeVariable guards don't refuse deletion. Without this, when
                // mulOutputVar is a graph output, removeVariable is refused and the
                // subsequent renameVariable fails with a Preconditions exception.
                List<String> graphOutputs = sd.outputs();
                boolean wasOutput = graphOutputs != null && graphOutputs.remove(mulOutputVar);

                // Remove the old mul and swish operations
                OptimizationUtils.removeOp(sd, helper, op.getName());
                OptimizationUtils.removeOp(sd, helper, swishOp.getName());

                // Remove old variables
                OptimizationUtils.removeVariable(sd, helper, swishOutputVar);
                OptimizationUtils.removeVariable(sd, helper, mulOutputVar);

                // Rename fused output to match original output name
                if (!swishMulName.equals(mulOutputVar)) {
                    sd.renameVariable(swishMulName, mulOutputVar);
                }
                if (wasOutput) {
                    graphOutputs.add(mulOutputVar);
                }

                return true;
            } catch (Exception e) {
                log.warn("Failed to fuse SwiGLU pattern: {}", e.getMessage());
                return false;
            }
        }
    }

    /**
     * Fuses GeGLU pattern: {@code cast?(precise_gelu(gate)) * up -> gelu_and_mul(gate, up, useTanhApprox=1, outDtype)}.
     *
     * <p>Gemma-2/3/4 and other GeGLU transformers emit {@code cast(precise_gelu(ffn_gate_f32), HALF) * ffn_up_half}
     * (and PLE gate*input). Fusing all three ops into a single {@link GeluAndMul} with explicit {@code D_ARG(0)}
     * eliminates two full {@code [seq, intermediate]} DRAM intermediates per layer while computing GELU in
     * {@code gate}'s precision (FP32) and writing directly in {@code outDtype}.</p>
     */
    public static class FuseGeGLUPattern implements Optimizer {
        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (!(op.getOp() instanceof MulOp)) {
                return false;
            }
            List<String> inputs = op.getInputsToOp();
            if (inputs == null || inputs.size() != 2) {
                return false;
            }
            List<String> outputs = op.getOutputsOfOp();
            if (outputs == null || outputs.isEmpty()) {
                return false;
            }
            String mulOutputVar = outputs.get(0);
            SDVariable mulOutSdv = sd.getVariable(mulOutputVar);
            if (mulOutSdv == null || mulOutSdv.dataType() == null || !mulOutSdv.dataType().isFPType()) {
                return false;
            }

            List<String> graphOutputs = sd.outputs();
            String castOutputVar = null;
            SameDiffOp castOp = null;
            String geluOutputVar = null;
            SameDiffOp geluOp = null;
            String upVarName = null;

            for (int i = 0; i < 2; i++) {
                String candVar = inputs.get(i);
                Variable v = helper != null ? helper.getVariable(candVar) : sd.getVariables().get(candVar);
                if (v == null || v.getOutputOfOp() == null) continue;
                SameDiffOp prod = sd.getOps().get(v.getOutputOfOp());
                if (prod == null) continue;

                if (prod.getOp() instanceof PreciseGELU) {
                    if (isSingleConsumerNonOutput(v, graphOutputs)) {
                        geluOutputVar = candVar;
                        geluOp = prod;
                        upVarName = inputs.get(1 - i);
                        break;
                    }
                } else if (prod.getOp() instanceof Cast) {
                    if (!isSingleConsumerNonOutput(v, graphOutputs)) continue;
                    List<String> castIns = prod.getInputsToOp();
                    if (castIns == null || castIns.size() != 1) continue;
                    String innerVar = castIns.get(0);
                    Variable innerV = helper != null ? helper.getVariable(innerVar) : sd.getVariables().get(innerVar);
                    if (innerV == null || innerV.getOutputOfOp() == null) continue;
                    SameDiffOp innerProd = sd.getOps().get(innerV.getOutputOfOp());
                    if (innerProd != null && innerProd.getOp() instanceof PreciseGELU
                            && isSingleConsumerNonOutput(innerV, graphOutputs)) {
                        castOutputVar = candVar;
                        castOp = prod;
                        geluOutputVar = innerVar;
                        geluOp = innerProd;
                        upVarName = inputs.get(1 - i);
                        break;
                    }
                }
            }

            if (geluOp == null || upVarName == null) {
                return false;
            }
            List<String> geluInputs = geluOp.getInputsToOp();
            if (geluInputs == null || geluInputs.size() != 1) {
                return false;
            }
            String gateVarName = geluInputs.get(0);
            String preCastOutputVar = null;
            SameDiffOp preCastOp = null;
            Variable gateV = helper != null ? helper.getVariable(gateVarName) : sd.getVariables().get(gateVarName);
            if (gateV != null && gateV.getOutputOfOp() != null && isSingleConsumerNonOutput(gateV, graphOutputs)) {
                SameDiffOp gateProd = sd.getOps().get(gateV.getOutputOfOp());
                if (gateProd != null && gateProd.getOp() instanceof Cast) {
                    List<String> preCastIns = gateProd.getInputsToOp();
                    if (preCastIns != null && preCastIns.size() == 1) {
                        SDVariable innerGateSdv = sd.getVariable(preCastIns.get(0));
                        SDVariable castGateSdv = sd.getVariable(gateVarName);
                        // gelu_and_mul widens HALF/BFLOAT16 gates to FP32 internally before g^3/tanh,
                        // so a single-consumer widening Cast(HALF/BF16 -> FLOAT) before precise_gelu is
                        // redundant and prevents the vectorized 16-byte HALF/BF16 gelu_and_mul fast path.
                        if (innerGateSdv != null && castGateSdv != null
                                && (innerGateSdv.dataType() == DataType.HALF
                                    || innerGateSdv.dataType() == DataType.BFLOAT16)
                                && castGateSdv.dataType() == DataType.FLOAT) {
                            preCastOutputVar = gateVarName;
                            preCastOp = gateProd;
                            gateVarName = preCastIns.get(0);
                        }
                    }
                }
            }
            SDVariable gateVar = sd.getVariable(gateVarName);
            SDVariable upVar = sd.getVariable(upVarName);
            if (gateVar == null || upVar == null) {
                return false;
            }
            if (gateVar.dataType() == null || !gateVar.dataType().isFPType()
                    || upVar.dataType() == null || !upVar.dataType().isFPType()) {
                return false;
            }
            // gelu_and_mul requires exact same shape (no scalar/1D broadcast like layer_output_scale).
            if (upVar.getVariableType() != VariableType.ARRAY || gateVar.getVariableType() != VariableType.ARRAY) {
                return false;
            }
            long[] gShape = gateVar.getShape();
            long[] uShape = upVar.getShape();
            if (gShape != null && uShape != null) {
                if (gShape.length != uShape.length) return false;
                for (int d = 0; d < gShape.length; d++) {
                    if (gShape[d] > 0 && uShape[d] > 0 && gShape[d] != uShape[d]) return false;
                }
            }

            DataType outDtype = mulOutSdv.dataType();
            DataType explicitOutDtype = outDtype != gateVar.dataType() ? outDtype : null;
            try {
                SDVariable fused = new GeluAndMul(sd, gateVar, upVar, true, explicitOutDtype).outputVariable();
                String fusedName = fused.name();

                OptimizationUtils.replaceOpInputsWith(sd, helper, mulOutputVar, fusedName);

                boolean wasOutput = graphOutputs != null && graphOutputs.remove(mulOutputVar);

                OptimizationUtils.removeOp(sd, helper, op.getName());
                if (castOp != null) {
                    OptimizationUtils.removeOp(sd, helper, castOp.getName());
                }
                OptimizationUtils.removeOp(sd, helper, geluOp.getName());
                if (preCastOp != null) {
                    OptimizationUtils.removeOp(sd, helper, preCastOp.getName());
                }

                if (castOutputVar != null) {
                    OptimizationUtils.removeVariable(sd, helper, castOutputVar);
                }
                OptimizationUtils.removeVariable(sd, helper, geluOutputVar);
                if (preCastOutputVar != null) {
                    OptimizationUtils.removeVariable(sd, helper, preCastOutputVar);
                }
                OptimizationUtils.removeVariable(sd, helper, mulOutputVar);

                if (!fusedName.equals(mulOutputVar)) {
                    sd.renameVariable(fusedName, mulOutputVar);
                }
                if (wasOutput) {
                    graphOutputs.add(mulOutputVar);
                }
                return true;
            } catch (Exception e) {
                log.warn("Failed to fuse GeGLU pattern: {}", e.getMessage());
                return false;
            }
        }

        private static boolean isSingleConsumerNonOutput(Variable v, List<String> graphOutputs) {
            if (v == null) return false;
            if (graphOutputs != null && graphOutputs.contains(v.getName())) return false;
            List<String> users = v.getInputsForOp();
            return users != null && users.size() == 1;
        }
    }

    /**
     * Fuses decomposed softmax pattern into a single softmax op.
     *
     * Pattern: div(exp(sub(x, reduce_max(x, axis, keepDims=true))),
     *              reduce_sum(exp(sub(x, reduce_max(x, axis, keepDims=true))), axis, keepDims=true))
     *
     * Anchors on DivOp: numerator must be exp(...), denominator must be
     * reduce_sum(exp(...)) where both exp ops share the same shifted input.
     */
    public static class FuseSoftmaxPattern implements Optimizer {
        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (!(op.getOp() instanceof DivOp)) {
                return false;
            }

            List<String> divInputs = op.getInputsToOp();
            if (divInputs == null || divInputs.size() != 2) {
                return false;
            }

            String numeratorVar = divInputs.get(0);
            String denominatorVar = divInputs.get(1);

            // Numerator must be produced by exp
            SameDiffOp expOp = producerOp(sd, helper, numeratorVar);
            if (expOp == null || !(expOp.getOp() instanceof Exp)) {
                return false;
            }

            // Denominator must be produced by reduce_sum
            SameDiffOp sumOp = producerOp(sd, helper, denominatorVar);
            if (sumOp == null || !(sumOp.getOp() instanceof Sum)) {
                return false;
            }

            // reduce_sum's input must be the same exp output (numerator)
            List<String> sumInputs = sumOp.getInputsToOp();
            if (sumInputs == null || sumInputs.isEmpty() || !sumInputs.get(0).equals(numeratorVar)) {
                return false;
            }

            // exp's input must come from sub
            List<String> expInputs = expOp.getInputsToOp();
            if (expInputs == null || expInputs.isEmpty()) {
                return false;
            }
            String shiftedVar = expInputs.get(0);
            SameDiffOp subOp = producerOp(sd, helper, shiftedVar);
            if (subOp == null || !(subOp.getOp() instanceof SubOp)) {
                return false;
            }

            // sub's inputs: (x, reduce_max(x))
            List<String> subInputs = subOp.getInputsToOp();
            if (subInputs == null || subInputs.size() != 2) {
                return false;
            }
            String xVar = subInputs.get(0);
            String maxVar = subInputs.get(1);

            // maxVar must come from reduce_max
            SameDiffOp maxOp = producerOp(sd, helper, maxVar);
            if (maxOp == null || !(maxOp.getOp() instanceof Max)) {
                return false;
            }

            // reduce_max's input must be x
            List<String> maxInputs = maxOp.getInputsToOp();
            if (maxInputs == null || maxInputs.isEmpty() || !maxInputs.get(0).equals(xVar)) {
                return false;
            }

            // Verify single-consumer chains (each intermediate feeds only the next op)
            if (!hasOnlyConsumer(sd, helper, maxVar, subOp.getName())) return false;
            if (!hasOnlyConsumer(sd, helper, shiftedVar, expOp.getName())) return false;
            // exp output feeds both the div numerator AND the sum — must have exactly 2 consumers
            Variable expOutVar = helper != null ? helper.getVariable(numeratorVar) : sd.getVariables().get(numeratorVar);
            if (expOutVar == null) return false;
            List<String> expUsers = expOutVar.getInputsForOp();
            if (expUsers == null || expUsers.size() != 2) return false;
            if (!hasOnlyConsumer(sd, helper, denominatorVar, op.getName())) return false;

            // Extract the dimension from reduce_max (it and reduce_sum should use the same axis)
            int dimension = -1;
            DifferentialFunction maxFunc = maxOp.getOp();
            if (maxFunc instanceof BaseReduceOp) {
                long[] dims = ((BaseReduceOp) maxFunc).dimensions().toLongVector();
                if (dims != null && dims.length == 1) {
                    dimension = (int) dims[0];
                }
            }

            // Get div output
            List<String> divOutputs = op.getOutputsOfOp();
            if (divOutputs == null || divOutputs.isEmpty()) return false;
            String divOutputVar = divOutputs.get(0);

            log.info("Fusing decomposed softmax: x={}, dim={}", xVar, dimension);

            try {
                SDVariable x = sd.getVariable(xVar);
                if (x == null) return false;

                SDVariable fused = new SoftMax(sd, new SDVariable[]{x}, dimension).outputVariable();

                OptimizationUtils.replaceOpInputsWith(sd, helper, divOutputVar, fused.name());

                List<String> graphOutputs = sd.outputs();
                boolean wasOutput = graphOutputs != null && graphOutputs.remove(divOutputVar);

                // Remove all ops in the chain
                OptimizationUtils.removeOp(sd, helper, op.getName());       // div
                OptimizationUtils.removeOp(sd, helper, sumOp.getName());    // reduce_sum
                OptimizationUtils.removeOp(sd, helper, expOp.getName());    // exp
                OptimizationUtils.removeOp(sd, helper, subOp.getName());    // sub
                OptimizationUtils.removeOp(sd, helper, maxOp.getName());    // reduce_max

                // Remove intermediate variables (not x — it's the input)
                OptimizationUtils.removeVariable(sd, helper, divOutputVar);
                OptimizationUtils.removeVariable(sd, helper, denominatorVar);
                OptimizationUtils.removeVariable(sd, helper, numeratorVar);
                OptimizationUtils.removeVariable(sd, helper, shiftedVar);
                OptimizationUtils.removeVariable(sd, helper, maxVar);

                sd.renameVariable(fused.name(), divOutputVar);
                if (wasOutput) {
                    graphOutputs.add(divOutputVar);
                }

                return true;
            } catch (Exception e) {
                log.warn("Failed to fuse softmax pattern: {}", e.getMessage());
                return false;
            }
        }

        private SameDiffOp producerOp(SameDiff sd, OptimizationHelper helper, String varName) {
            Variable v = helper != null ? helper.getVariable(varName) : sd.getVariables().get(varName);
            if (v == null) return null;
            String opName = v.getOutputOfOp();
            if (opName == null) return null;
            return sd.getOps().get(opName);
        }

        private boolean hasOnlyConsumer(SameDiff sd, OptimizationHelper helper, String varName, String expectedConsumerOp) {
            Variable v = helper != null ? helper.getVariable(varName) : sd.getVariables().get(varName);
            if (v == null) return false;
            List<String> users = v.getInputsForOp();
            return users != null && users.size() == 1 && expectedConsumerOp.equals(users.get(0));
        }
    }

    /**
     * Fuses decomposed tanh-approximation GELU (PyTorch / HuggingFace NewGELUActivation, ALBERT, GPT-2):
     *   0.5 * x * (1.0 + tanh(sqrt(2/pi) * (x + 0.044715 * pow(x, 3.0))))
     * across all 3 outer multiplication parenthesizations:
     *   1. (0.5 * x) * (1 + tanh(...))
     *   2. 0.5 * (x * (1 + tanh(...)))
     *   3. x * (0.5 * (1 + tanh(...)))
     * into {@link PreciseGELU} ({@code precise_gelu}, opNum 55), which matches the exact tanh-GELU
     * formula and unlocks single-pass execution plus oneDNN/cuBLASLt {@code BIAS_GELU_TANH} epilogue fusion.
     */
    public static class FuseTanhGeluPattern implements Optimizer {
        private static final double SQRT_2_OVER_PI = Math.sqrt(2.0 / Math.PI);
        private static final double GELU_CUBIC_COEFF = 0.044715;

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            DifferentialFunction rootFunc = op.getOp();
            if (!(rootFunc instanceof MulOp) && !(rootFunc instanceof ScalarMultiplication)) {
                return false;
            }
            List<String> rootOutputs = op.getOutputsOfOp();
            if (rootOutputs == null || rootOutputs.isEmpty()) {
                return false;
            }
            String rootOutVar = rootOutputs.get(0);

            String matchedX = null;
            List<SameDiffOp> opsToRemove = new ArrayList<>(8);
            List<String> varsToRemove = new ArrayList<>(8);

            // Form 1: (0.5 * x) * (1 + tanh(...))
            if (rootFunc instanceof MulOp) {
                List<String> inputs = op.getInputsToOp();
                if (inputs != null && inputs.size() == 2) {
                    for (int i = 0; i < 2 && matchedX == null; i++) {
                        String halfXVar = inputs.get(i);
                        String onePlusTanhVar = inputs.get(1 - i);
                        String xVar = matchMulByConst(sd, helper, constantArrays, halfXVar, 0.5, 1e-6);
                        if (xVar == null) continue;
                        if (!hasOnlyConsumer(sd, helper, onePlusTanhVar, op.getName())) continue;
                        opsToRemove.clear();
                        varsToRemove.clear();
                        if (matchOnePlusTanh(sd, helper, constantArrays, onePlusTanhVar, xVar, opsToRemove, varsToRemove)) {
                            SameDiffOp halfXOp = producerOp(sd, helper, halfXVar);
                            if (halfXOp != null && hasOnlyConsumer(sd, helper, halfXVar, op.getName())) {
                                opsToRemove.add(halfXOp);
                                varsToRemove.add(halfXVar);
                            }
                            matchedX = xVar;
                        }
                    }
                }
            }

            // Form 2: 0.5 * (x * (1 + tanh(...)))
            if (matchedX == null) {
                String innerMulVar = matchOpMulByConst(sd, constantArrays, op, 0.5, 1e-6);
                if (innerMulVar != null && hasOnlyConsumer(sd, helper, innerMulVar, op.getName())) {
                    SameDiffOp innerMulOp = producerOp(sd, helper, innerMulVar);
                    if (innerMulOp != null && innerMulOp.getOp() instanceof MulOp) {
                        List<String> innerInputs = innerMulOp.getInputsToOp();
                        if (innerInputs != null && innerInputs.size() == 2) {
                            for (int i = 0; i < 2 && matchedX == null; i++) {
                                String xVar = innerInputs.get(i);
                                String onePlusTanhVar = innerInputs.get(1 - i);
                                if (!hasOnlyConsumer(sd, helper, onePlusTanhVar, innerMulOp.getName())) continue;
                                opsToRemove.clear();
                                varsToRemove.clear();
                                if (matchOnePlusTanh(sd, helper, constantArrays, onePlusTanhVar, xVar, opsToRemove, varsToRemove)) {
                                    opsToRemove.add(innerMulOp);
                                    varsToRemove.add(innerMulVar);
                                    matchedX = xVar;
                                }
                            }
                        }
                    }
                }
            }

            // Form 3: x * (0.5 * (1 + tanh(...)))
            if (matchedX == null && rootFunc instanceof MulOp) {
                List<String> inputs = op.getInputsToOp();
                if (inputs != null && inputs.size() == 2) {
                    for (int i = 0; i < 2 && matchedX == null; i++) {
                        String xVar = inputs.get(i);
                        String scaledVar = inputs.get(1 - i);
                        if (!hasOnlyConsumer(sd, helper, scaledVar, op.getName())) continue;
                        SameDiffOp scaledOp = producerOp(sd, helper, scaledVar);
                        if (scaledOp == null) continue;
                        String onePlusTanhVar = matchOpMulByConst(sd, constantArrays, scaledOp, 0.5, 1e-6);
                        if (onePlusTanhVar == null || !hasOnlyConsumer(sd, helper, onePlusTanhVar, scaledOp.getName())) {
                            continue;
                        }
                        opsToRemove.clear();
                        varsToRemove.clear();
                        if (matchOnePlusTanh(sd, helper, constantArrays, onePlusTanhVar, xVar, opsToRemove, varsToRemove)) {
                            opsToRemove.add(scaledOp);
                            varsToRemove.add(scaledVar);
                            matchedX = xVar;
                        }
                    }
                }
            }

            if (matchedX == null) {
                return false;
            }

            log.info("Fusing decomposed tanh-GELU -> precise_gelu({})", matchedX);

            try {
                SDVariable x = sd.getVariable(matchedX);
                if (x == null) {
                    return false;
                }

                SDVariable fused = new PreciseGELU(sd, x).outputVariable();
                String fusedName = fused.name();

                OptimizationUtils.replaceOpInputsWith(sd, helper, rootOutVar, fusedName);

                List<String> graphOutputs = sd.outputs();
                boolean wasOutput = graphOutputs != null && graphOutputs.remove(rootOutVar);

                OptimizationUtils.removeOp(sd, helper, op.getName());
                for (SameDiffOp deadOp : opsToRemove) {
                    OptimizationUtils.removeOp(sd, helper, deadOp.getName());
                }

                OptimizationUtils.removeVariable(sd, helper, rootOutVar);
                for (String deadVar : varsToRemove) {
                    OptimizationUtils.removeVariable(sd, helper, deadVar);
                }

                if (!fusedName.equals(rootOutVar)) {
                    sd.renameVariable(fusedName, rootOutVar);
                }
                if (wasOutput) {
                    graphOutputs.add(rootOutVar);
                }

                return true;
            } catch (Exception e) {
                log.warn("Failed to fuse tanh-GELU pattern: {}", e.getMessage());
                return false;
            }
        }

        private boolean matchOnePlusTanh(SameDiff sd, OptimizationHelper helper, ArrayHolder constantArrays,
                                         String onePlusTanhVar, String expectedX,
                                         List<SameDiffOp> opsToRemove, List<String> varsToRemove) {
            SameDiffOp add1Op = producerOp(sd, helper, onePlusTanhVar);
            if (add1Op == null) return false;
            String tanhVar = matchOpAddByConst(sd, constantArrays, add1Op, 1.0, 1e-6);
            if (tanhVar == null || !hasOnlyConsumer(sd, helper, tanhVar, add1Op.getName())) return false;

            SameDiffOp tanhOp = producerOp(sd, helper, tanhVar);
            if (tanhOp == null || !(tanhOp.getOp() instanceof Tanh)) return false;
            List<String> tanhInputs = tanhOp.getInputsToOp();
            if (tanhInputs == null || tanhInputs.size() != 1) return false;
            String mul2Var = tanhInputs.get(0);
            if (!hasOnlyConsumer(sd, helper, mul2Var, tanhOp.getName())) return false;

            SameDiffOp mul2Op = producerOp(sd, helper, mul2Var);
            if (mul2Op == null) return false;
            String add0Var = matchOpMulByConst(sd, constantArrays, mul2Op, SQRT_2_OVER_PI, 1e-4);
            if (add0Var == null || !hasOnlyConsumer(sd, helper, add0Var, mul2Op.getName())) return false;

            SameDiffOp add0Op = producerOp(sd, helper, add0Var);
            if (add0Op == null || !(add0Op.getOp() instanceof AddOp)) return false;
            List<String> add0Inputs = add0Op.getInputsToOp();
            if (add0Inputs == null || add0Inputs.size() != 2) return false;
            String mul1Var;
            if (expectedX.equals(add0Inputs.get(0))) {
                mul1Var = add0Inputs.get(1);
            } else if (expectedX.equals(add0Inputs.get(1))) {
                mul1Var = add0Inputs.get(0);
            } else {
                return false;
            }
            if (!hasOnlyConsumer(sd, helper, mul1Var, add0Op.getName())) return false;

            SameDiffOp mul1Op = producerOp(sd, helper, mul1Var);
            if (mul1Op == null) return false;
            String pow3Var = matchOpMulByConst(sd, constantArrays, mul1Op, GELU_CUBIC_COEFF, 1e-5);
            if (pow3Var == null || !hasOnlyConsumer(sd, helper, pow3Var, mul1Op.getName())) return false;

            SameDiffOp pow3Op = producerOp(sd, helper, pow3Var);
            if (pow3Op == null || !isPowCubeOf(sd, constantArrays, pow3Op, expectedX)) return false;

            opsToRemove.add(add1Op);
            opsToRemove.add(tanhOp);
            opsToRemove.add(mul2Op);
            opsToRemove.add(add0Op);
            opsToRemove.add(mul1Op);
            opsToRemove.add(pow3Op);

            varsToRemove.add(onePlusTanhVar);
            varsToRemove.add(tanhVar);
            varsToRemove.add(mul2Var);
            varsToRemove.add(add0Var);
            varsToRemove.add(mul1Var);
            varsToRemove.add(pow3Var);
            return true;
        }

        private boolean isPowCubeOf(SameDiff sd, ArrayHolder constantArrays, SameDiffOp powOp, String expectedX) {
            DifferentialFunction fn = powOp.getOp();
            if (fn == null || fn.opName() == null) return false;
            String name = fn.opName().toLowerCase();
            if (!"pow".equals(name) && !"pow_pairwise".equals(name)) {
                return false;
            }
            List<String> inputs = powOp.getInputsToOp();
            if (inputs == null) return false;
            if (fn instanceof BaseScalarOp && inputs.size() == 1) {
                if (!expectedX.equals(inputs.get(0))) return false;
                INDArray sc = ((BaseScalarOp) fn).scalar();
                return sc != null && !sc.isEmpty() && Math.abs(sc.getDouble(0) - 3.0) <= 1e-6;
            }
            if (inputs.size() == 2) {
                if (!expectedX.equals(inputs.get(0))) return false;
                Double exp = scalarValue(sd, constantArrays, inputs.get(1));
                return exp != null && Math.abs(exp - 3.0) <= 1e-6;
            }
            return false;
        }

        private String matchMulByConst(SameDiff sd, OptimizationHelper helper, ArrayHolder constantArrays,
                                       String varName, double target, double tol) {
            SameDiffOp p = producerOp(sd, helper, varName);
            return p != null ? matchOpMulByConst(sd, constantArrays, p, target, tol) : null;
        }

        private String matchOpMulByConst(SameDiff sd, ArrayHolder constantArrays, SameDiffOp op,
                                         double target, double tol) {
            DifferentialFunction fn = op.getOp();
            List<String> inputs = op.getInputsToOp();
            if (inputs == null) return null;
            if (fn instanceof ScalarMultiplication && inputs.size() == 1) {
                INDArray sc = ((ScalarMultiplication) fn).scalar();
                if (sc != null && !sc.isEmpty() && Math.abs(sc.getDouble(0) - target) <= tol) {
                    return inputs.get(0);
                }
                return null;
            }
            if (fn instanceof MulOp && inputs.size() == 2) {
                Double v0 = scalarValue(sd, constantArrays, inputs.get(0));
                if (v0 != null && Math.abs(v0 - target) <= tol) {
                    return inputs.get(1);
                }
                Double v1 = scalarValue(sd, constantArrays, inputs.get(1));
                if (v1 != null && Math.abs(v1 - target) <= tol) {
                    return inputs.get(0);
                }
            }
            return null;
        }

        private String matchOpAddByConst(SameDiff sd, ArrayHolder constantArrays, SameDiffOp op,
                                         double target, double tol) {
            DifferentialFunction fn = op.getOp();
            List<String> inputs = op.getInputsToOp();
            if (inputs == null) return null;
            if (fn instanceof ScalarAdd && inputs.size() == 1) {
                INDArray sc = ((ScalarAdd) fn).scalar();
                if (sc != null && !sc.isEmpty() && Math.abs(sc.getDouble(0) - target) <= tol) {
                    return inputs.get(0);
                }
                return null;
            }
            if (fn instanceof AddOp && inputs.size() == 2) {
                Double v0 = scalarValue(sd, constantArrays, inputs.get(0));
                if (v0 != null && Math.abs(v0 - target) <= tol) {
                    return inputs.get(1);
                }
                Double v1 = scalarValue(sd, constantArrays, inputs.get(1));
                if (v1 != null && Math.abs(v1 - target) <= tol) {
                    return inputs.get(0);
                }
            }
            return null;
        }

        private Double scalarValue(SameDiff sd, ArrayHolder constantArrays, String varName) {
            INDArray arr = constantArrays != null ? constantArrays.getArray(varName) : null;
            if (arr == null) {
                SDVariable sdv = sd.getVariable(varName);
                if (sdv != null && sdv.getVariableType() == VariableType.CONSTANT) {
                    arr = sdv.getArr();
                }
            }
            if (arr == null || arr.isEmpty() || arr.length() != 1) {
                return null;
            }
            return arr.getDouble(0);
        }

        private SameDiffOp producerOp(SameDiff sd, OptimizationHelper helper, String varName) {
            Variable v = helper != null ? helper.getVariable(varName) : sd.getVariables().get(varName);
            if (v == null) return null;
            String opName = v.getOutputOfOp();
            if (opName == null) return null;
            return sd.getOps().get(opName);
        }

        private boolean hasOnlyConsumer(SameDiff sd, OptimizationHelper helper, String varName, String expectedConsumerOp) {
            Variable v = helper != null ? helper.getVariable(varName) : sd.getVariables().get(varName);
            if (v == null) return false;
            List<String> users = v.getInputsForOp();
            return users != null && users.size() == 1 && expectedConsumerOp.equals(users.get(0));
        }
    }

    // FuseGatedMLPPattern DISABLED: absorbing two matmuls into fused_gemm_swiglu
    // regresses throughput because (a) the C++ generic impl allocates temp buffers
    // and does 2 sequential MmulHelper::mmul calls, (b) it's MATMUL category which
    // breaks elementwise Triton island chains, and (c) DSP can no longer batch the
    // two separate matmul ops. The chain stops at swish_mul (BINARY_ELEMENTWISE)
    // which stays in Triton islands and lets DSP batch the matmuls.

    /**
     * Strips through cast, identity, expand_dims, squeeze, reshape ops to find the
     * underlying variable. Used to compare variables across mixed-precision cast boundaries.
     */
    private static String stripTrivialOps(SameDiff sd, OptimizationHelper helper, String varName) {
        String current = varName;
        for (int i = 0; i < 8; i++) {
            Variable v = helper != null ? helper.getVariable(current) : sd.getVariables().get(current);
            if (v == null) break;
            String producerOpName = v.getOutputOfOp();
            if (producerOpName == null) break;
            SameDiffOp p = sd.getOps().get(producerOpName);
            if (p == null || p.getOp() == null || p.getInputsToOp() == null || p.getInputsToOp().isEmpty()) break;
            String opName = p.getOp().opName();
            if (opName == null) break;
            opName = opName.toLowerCase();
            if ("cast".equals(opName) || "identity".equals(opName) || "expand_dims".equals(opName)
                    || "squeeze".equals(opName) || "reshape".equals(opName)) {
                current = p.getInputsToOp().get(0);
            } else {
                break;
            }
        }
        return current;
    }
}
