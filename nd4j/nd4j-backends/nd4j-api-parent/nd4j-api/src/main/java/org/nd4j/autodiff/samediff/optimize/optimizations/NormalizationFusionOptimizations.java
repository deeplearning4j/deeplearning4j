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
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.ReduceOp;
import org.nd4j.linalg.api.ops.ScalarOp;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Mean;
import org.nd4j.linalg.api.ops.impl.scalar.Pow;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MeanSquare;
import org.nd4j.linalg.api.ops.impl.transforms.floating.RSqrt;
import org.nd4j.linalg.api.ops.impl.transforms.floating.Sqrt;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.DivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MulOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.PowPairwise;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SubOp;
import org.nd4j.linalg.api.ops.impl.transforms.same.Square;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.reduce.TensorMmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMul;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/**
 * Normalization-related graph fusions.
 *
 * Supported RMSNorm decomposition patterns:
 * 1) rsqrt form: x * rsqrt(mean(x*x) + eps) * gamma
 * 2) sqrt/div form: (x / sqrt(mean(pow(x,2)) + eps)) * gamma
 */
@Slf4j
public class NormalizationFusionOptimizations extends BaseOptimizerSet {

    /**
     * Fuse decomposed RMSNorm chains into native rms_norm op.
     */
    public static class FuseRMSNormPattern implements Optimizer {

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (op == null || op.getOp() == null || !(op.getOp() instanceof MulOp)) {
                return false;
            }

            List<String> finalInputs = op.getInputsToOp();
            List<String> finalOutputs = op.getOutputsOfOp();
            if (finalInputs == null || finalInputs.size() != 2 || finalOutputs == null || finalOutputs.isEmpty()) {
                return false;
            }

            String finalOutputVar = finalOutputs.get(0);
            RmsNormMatch match = matchRmsNorm(sd, helper, op, finalOutputVar);
            if (match == null) {
                return false;
            }

            try {
                SDVariable x = sd.getVariable(match.xVar);
                SDVariable gamma = sd.getVariable(match.gammaVar);
                if (x == null || gamma == null) {
                    return false;
                }

                SDVariable fused = sd.nn().rmsNorm(x, gamma, match.epsilon);
                OptimizationUtils.replaceOpInputsWith(sd, helper, finalOutputVar, fused.name());

                // Temporarily remove finalOutputVar from graph outputs BEFORE the
                // removeOp loop so that removeOp isn't refused by the output guard.
                // Without this, the finalMul op persists as a ghost in the ops map.
                List<String> graphOutputs = sd.outputs();
                boolean wasOutput = graphOutputs != null && graphOutputs.remove(finalOutputVar);

                for (String opName : match.opsToRemove) {
                    OptimizationUtils.removeOp(sd, helper, opName);
                }

                for (String varName : match.varsToRemove) {
                    if (!match.xVar.equals(varName) && !match.gammaVar.equals(varName)) {
                        OptimizationUtils.removeVariable(sd, helper, varName);
                    }
                }

                // Rename fused variable back to the original name so that downstream
                // name-based lookups (DSP plan compilation, decode loop state resolution,
                // external output requests) continue to work correctly.
                sd.renameVariable(fused.name(), finalOutputVar);
                if (wasOutput) {
                    graphOutputs.add(finalOutputVar);
                }

                log.info("Fused RMSNorm pattern: x={}, gamma={}, eps={}", match.xVar, match.gammaVar, match.epsilon);
                return true;
            } catch (Exception e) {
                log.debug("Failed to fuse RMSNorm pattern at op {}: {}", op.getName(), e.getMessage());
                return false;
            }
        }

        private RmsNormMatch matchRmsNorm(SameDiff sd, OptimizationHelper helper, SameDiffOp finalMul, String finalOutputVar) {
            List<String> finalInputs = finalMul.getInputsToOp();
            String gammaVar = null;
            String normalizedVar = null;

            for (int i = 0; i < 2; i++) {
                String candidate = finalInputs.get(i);
                if (isLikelyGamma(sd, candidate)) {
                    gammaVar = candidate;
                    normalizedVar = finalInputs.get(1 - i);
                    break;
                }
            }

            if (gammaVar == null || normalizedVar == null) {
                log.debug("RMSNorm: no gamma found for mul op {} inputs={}", finalMul.getName(), finalInputs);
                return null;
            }
            if (!hasOnlyConsumer(sd, helper, normalizedVar, finalMul.getName())) {
                log.debug("RMSNorm: normalizedVar {} has multiple consumers (expected only {})", normalizedVar, finalMul.getName());
                return null;
            }

            SameDiffOp normalizedOp = producerOp(sd, helper, normalizedVar);
            if (normalizedOp == null || normalizedOp.getInputsToOp() == null) {
                log.debug("RMSNorm: normalizedOp null for var {}", normalizedVar);
                return null;
            }

            // Strip cast ops wrapping the normalization output (mixed-precision models
            // cast FP32→FP16 after div/mul before the final gamma multiply)
            Set<String> castOpsToRemove = new LinkedHashSet<>();
            Set<String> castVarsToRemove = new LinkedHashSet<>();
            for (int depth = 0; depth < 4; depth++) {
                if ("cast".equals(opName(normalizedOp))) {
                    castOpsToRemove.add(normalizedOp.getName());
                    castVarsToRemove.add(normalizedVar);
                    normalizedVar = normalizedOp.getInputsToOp().get(0);
                    normalizedOp = producerOp(sd, helper, normalizedVar);
                    if (normalizedOp == null || normalizedOp.getInputsToOp() == null) {
                        log.debug("RMSNorm: normalizedOp null after stripping cast for var {}", normalizedVar);
                        return null;
                    }
                } else {
                    break;
                }
            }

            if (normalizedOp.getInputsToOp().size() != 2) {
                log.debug("RMSNorm: normalizedOp wrong input count for var {}", normalizedVar);
                return null;
            }

            String normalizedOpName = normalizedOp.getName();
            DifferentialFunction normalizedFunc = normalizedOp.getOp();
            String xVar;
            String normFactorVar;
            boolean rsqrtPath;
            boolean divSqrtPath;

            if (normalizedFunc instanceof MulOp) {
                String in0 = normalizedOp.getInputsToOp().get(0);
                String in1 = normalizedOp.getInputsToOp().get(1);
                SameDiffOp p0 = producerOp(sd, helper, in0);
                SameDiffOp p1 = producerOp(sd, helper, in1);
                if (p0 != null && p0.getOp() instanceof RSqrt) {
                    normFactorVar = in0;
                    xVar = in1;
                } else if (p1 != null && p1.getOp() instanceof RSqrt) {
                    normFactorVar = in1;
                    xVar = in0;
                } else {
                    return null;
                }
                rsqrtPath = true;
                divSqrtPath = false;
            } else if (normalizedFunc instanceof DivOp) {
                String numerator = normalizedOp.getInputsToOp().get(0);
                String denominator = normalizedOp.getInputsToOp().get(1);
                SameDiffOp denomOp = producerOp(sd, helper, denominator);
                if (denomOp == null || !(denomOp.getOp() instanceof Sqrt)) {
                    return null;
                }
                xVar = numerator;
                normFactorVar = denominator;
                rsqrtPath = false;
                divSqrtPath = true;
            } else {
                return null;
            }

            SameDiffOp normFactorOp = producerOp(sd, helper, normFactorVar);
            if (normFactorOp == null || normFactorOp.getInputsToOp() == null || normFactorOp.getInputsToOp().isEmpty()) {
                return null;
            }
            // Note: normFactorVar (sqrt/rsqrt output) may have multiple consumers
            // (e.g., reciprocal for inv_std_var output in SimplifiedLayerNormalization).
            // We still fuse, but skip removing normFactorVar/normFactorOp if they have other consumers.
            boolean normFactorHasOnlyConsumer = hasOnlyConsumer(sd, helper, normFactorVar, normalizedOpName);

            if (rsqrtPath && !(normFactorOp.getOp() instanceof RSqrt)) {
                return null;
            }

            // For div/sqrt path, traverse through expand_dims/reshape/squeeze to find actual sqrt
            Set<String> shapeOpsToRemove = new LinkedHashSet<>();
            Set<String> shapeVarsToRemove = new LinkedHashSet<>();
            if (divSqrtPath && !(normFactorOp.getOp() instanceof Sqrt)) {
                // Try to look through shape-preserving-for-broadcast ops
                SameDiffOp currentOp = normFactorOp;
                String currentVar = normFactorVar;
                boolean foundSqrt = false;
                for (int depth = 0; depth < 4; depth++) {
                    DifferentialFunction currentFunc = currentOp.getOp();
                    String currentType = opName(currentOp);
                    if ("expand_dims".equals(currentType) || "reshape".equals(currentType) || "squeeze".equals(currentType)) {
                        shapeOpsToRemove.add(currentOp.getName());
                        shapeVarsToRemove.add(currentVar);
                        String nextVar = currentOp.getInputsToOp().get(0);
                        SameDiffOp nextOp = producerOp(sd, helper, nextVar);
                        if (nextOp == null) break;
                        currentVar = nextVar;
                        currentOp = nextOp;
                        if (nextOp.getOp() instanceof Sqrt) {
                            normFactorOp = nextOp;
                            normFactorVar = currentVar;
                            foundSqrt = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if (!foundSqrt) {
                    return null;
                }
            }

            String addVar = normFactorOp.getInputsToOp().get(0);
            if (!hasOnlyConsumer(sd, helper, addVar, normFactorOp.getName())) {
                return null;
            }
            SameDiffOp addOp = producerOp(sd, helper, addVar);
            if (addOp == null) {
                return null;
            }

            String meanVar = null;
            Double epsilon = null;
            DifferentialFunction addFunc = addOp.getOp();
            if (addFunc instanceof ScalarAdd) {
                // ScalarAdd: single input + scalar arg
                List<String> addInputs = addOp.getInputsToOp();
                if (addInputs == null || addInputs.size() != 1) return null;
                meanVar = addInputs.get(0);
                epsilon = scalarFromScalarOp(addOp);
            } else if (addFunc instanceof org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp) {
                // Pairwise AddOp: two inputs
                List<String> addInputs = addOp.getInputsToOp();
                if (addInputs == null || addInputs.size() != 2) return null;

                for (String in : addInputs) {
                    SameDiffOp p = producerOp(sd, helper, in);
                    if (p != null && isMeanLike(p)) {
                        meanVar = in;
                    } else {
                        epsilon = scalarFromVariable(sd, in);
                    }
                }
            } else {
                return null;
            }

            if (meanVar == null || epsilon == null) {
                return null;
            }
            if (!hasOnlyConsumer(sd, helper, meanVar, addOp.getName())) {
                return null;
            }

            SameDiffOp meanOp = producerOp(sd, helper, meanVar);
            if (meanOp == null) {
                return null;
            }

            String expectedX = stripTrivial(sd, helper, xVar);
            String meanInputVar;
            String squareVar = null;
            SameDiffOp squareOp = null;

            DifferentialFunction meanFunc = meanOp.getOp();
            if (meanFunc instanceof MeanSquare) {
                List<String> meanInputs = meanOp.getInputsToOp();
                if (meanInputs == null || meanInputs.isEmpty()) return null;
                meanInputVar = stripTrivial(sd, helper, meanInputs.get(0));
            } else if (meanFunc instanceof Mean) {
                List<String> meanInputs = meanOp.getInputsToOp();
                if (meanInputs == null || meanInputs.isEmpty()) return null;
                squareVar = meanInputs.get(0);
                if (!hasOnlyConsumer(sd, helper, squareVar, meanOp.getName())) {
                    return null;
                }

                squareOp = producerOp(sd, helper, squareVar);
                if (squareOp == null) {
                    return null;
                }
                DifferentialFunction squareFunc = squareOp.getOp();
                if (squareFunc instanceof MulOp) {
                    // x * x pattern (self-multiply = square)
                    List<String> sqInputs = squareOp.getInputsToOp();
                    if (sqInputs == null || sqInputs.size() != 2 || !sqInputs.get(0).equals(sqInputs.get(1))) {
                        return null;
                    }
                    meanInputVar = stripTrivial(sd, helper, sqInputs.get(0));
                } else if (squareFunc instanceof Pow || squareFunc instanceof PowPairwise
                           || squareFunc instanceof org.nd4j.linalg.api.ops.impl.transforms.custom.Pow) {
                    // pow(x, 2) pattern
                    List<String> sqInputs = squareOp.getInputsToOp();
                    if (sqInputs == null || sqInputs.isEmpty()) return null;
                    meanInputVar = stripTrivial(sd, helper, sqInputs.get(0));
                    Double powVal = null;
                    if (sqInputs.size() >= 2) {
                        powVal = scalarFromVariable(sd, sqInputs.get(1));
                    }
                    if (powVal == null) {
                        powVal = scalarFromScalarOp(squareOp);
                    }
                    if (powVal == null || Math.abs(powVal - 2.0) > 1e-6) {
                        return null;
                    }
                } else if (squareFunc instanceof Square) {
                    List<String> sqInputs = squareOp.getInputsToOp();
                    if (sqInputs == null || sqInputs.isEmpty()) return null;
                    meanInputVar = stripTrivial(sd, helper, sqInputs.get(0));
                } else {
                    return null;
                }
            } else {
                return null;
            }

            if (!expectedX.equals(meanInputVar)) {
                return null;
            }
            if (meanFunc instanceof Mean) {
                SDVariable xCandidate = sd.getVariable(expectedX);
                if (xCandidate == null || !isTrailingAxisMeanVar(sd, (Mean) meanFunc, meanOp.getInputsToOp(), xCandidate)) {
                    return null;
                }
            }

            RmsNormMatch m = new RmsNormMatch();
            // Use the pre-cast x so fused rms_norm produces output in the original type
            // (e.g., FP16 if the model is mixed-precision). The intermediate FP32 cast
            // and all internal ops will be removed; rms_norm handles precision internally.
            m.xVar = stripTrivial(sd, helper, xVar);
            m.gammaVar = gammaVar;
            m.epsilon = epsilon;

            m.opsToRemove.add(finalMul.getName());
            m.opsToRemove.addAll(castOpsToRemove);
            m.opsToRemove.add(normalizedOpName);
            if (normFactorHasOnlyConsumer) {
                m.opsToRemove.add(normFactorOp.getName());
            }
            // When normFactor (sqrt/rsqrt) has other consumers (e.g., reciprocal),
            // the entire subchain feeding it must be preserved:
            //   squareOp -> squareVar -> meanOp -> meanVar -> addOp -> addVar -> normFactorOp
            // Only remove these ops/vars when normFactor is being removed too.
            if (normFactorHasOnlyConsumer) {
                m.opsToRemove.add(addOp.getName());
                m.opsToRemove.add(meanOp.getName());
                if (squareOp != null) {
                    m.opsToRemove.add(squareOp.getName());
                }
            }
            m.opsToRemove.addAll(shapeOpsToRemove);

            m.varsToRemove.add(finalOutputVar);
            m.varsToRemove.addAll(castVarsToRemove);
            m.varsToRemove.add(normalizedVar);
            if (normFactorHasOnlyConsumer) {
                m.varsToRemove.add(normFactorVar);
                m.varsToRemove.add(addVar);
                m.varsToRemove.add(meanVar);
                if (squareVar != null) {
                    m.varsToRemove.add(squareVar);
                }
            }
            m.varsToRemove.addAll(shapeVarsToRemove);

            return m;
        }

        private String stripTrivial(SameDiff sd, OptimizationHelper helper, String varName) {
            String current = varName;
            for (int i = 0; i < 8; i++) {
                SameDiffOp p = producerOp(sd, helper, current);
                if (p == null || p.getInputsToOp() == null || p.getInputsToOp().isEmpty()) {
                    break;
                }
                String n = opName(p);
                // NEVER strip through reshape — it changes tensor shape, causing fused rms_norm
                // to operate on wrong-shaped tensors (e.g., [B,L,512] instead of [B,L,2,256]).
                if ("cast".equals(n) || "identity".equals(n)) {
                    current = p.getInputsToOp().get(0);
                } else {
                    break;
                }
            }
            return current;
        }

        private boolean isLikelyGamma(SameDiff sd, String varName) {
            SDVariable v = sd.getVariable(varName);
            if (v == null) return false;
            VariableType vt = v.getVariableType();
            if (vt != VariableType.CONSTANT && vt != VariableType.VARIABLE) {
                return false;
            }
            // Get actual array from the appropriate holder — getShape() is unreliable
            INDArray arr = null;
            if (vt == VariableType.CONSTANT) {
                arr = sd.getConstantArrays().getArray(varName);
            } else if (vt == VariableType.VARIABLE) {
                arr = sd.getVariablesArrays().getArray(varName);
            }
            if (arr == null) return false;
            long[] shape = arr.shape();
            return shape != null && shape.length == 1 && shape[0] > 1;
        }

        private boolean hasOnlyConsumer(SameDiff sd, OptimizationHelper helper, String varName, String expectedConsumerOp) {
            Variable v = helper != null ? helper.getVariable(varName) : null;
            if (v == null) {
                v = sd.getVariables().get(varName);
            }
            if (v == null) return false;
            List<String> users = v.getInputsForOp();
            return users != null && users.size() == 1 && expectedConsumerOp.equals(users.get(0));
        }

        private SameDiffOp producerOp(SameDiff sd, OptimizationHelper helper, String varName) {
            Variable v = helper != null ? helper.getVariable(varName) : null;
            if (v == null) {
                v = sd.getVariables().get(varName);
            }
            if (v == null) return null;
            String opName = v.getOutputOfOp();
            if (opName == null) return null;
            return sd.getOps().get(opName);
        }

        private boolean isMeanLike(SameDiffOp op) {
            DifferentialFunction f = op.getOp();
            return f instanceof Mean || f instanceof MeanSquare;
        }

        private String opName(SameDiffOp op) {
            return op != null && op.getOp() != null && op.getOp().opName() != null
                    ? op.getOp().opName().toLowerCase() : "";
        }

        private Double scalarFromVariable(SameDiff sd, String varName) {
            SDVariable v = sd.getVariable(varName);
            if (v == null) {
                return null;
            }
            INDArray arr = v.getArr();
            if (arr == null && sd.getConstantArrays() != null) {
                arr = sd.getConstantArrays().getArray(varName);
            }
            if (arr == null && sd.getVariablesArrays() != null) {
                arr = sd.getVariablesArrays().getArray(varName);
            }
            if (arr == null || arr.length() != 1) {
                return null;
            }
            return arr.getDouble(0);
        }

        private boolean isTrailingAxisMeanVar(SameDiff sd, Mean meanFunc, List<String> meanInputs, SDVariable x) {
            long[] xShape = x.getShape();
            long trailingPos = (xShape != null && xShape.length > 0) ? (xShape.length - 1) : -1;
            if (meanInputs != null && meanInputs.size() == 2) {
                String axesVar = meanInputs.get(1);
                INDArray axesArr = sd.getConstantArrays() != null ? sd.getConstantArrays().getArray(axesVar) : null;
                if (axesArr == null && sd.getVariablesArrays() != null) {
                    axesArr = sd.getVariablesArrays().getArray(axesVar);
                }
                if (axesArr == null) {
                    SDVariable av = sd.getVariable(axesVar);
                    if (av != null) axesArr = av.getArr();
                }
                if (axesArr == null || axesArr.length() != 1) {
                    return false;
                }
                long axis = axesArr.getLong(0);
                return axis == -1 || (trailingPos >= 0 && axis == trailingPos);
            }
            if (meanInputs == null || meanInputs.size() != 1) {
                return false;
            }
            long[] dims = meanFunc.getDimensions();
            if (dims == null || dims.length != 1) {
                return false;
            }
            long axis = dims[0];
            return axis == -1 || (trailingPos >= 0 && axis == trailingPos);
        }

        private Double scalarFromScalarOp(SameDiffOp op) {
            if (op == null || op.getOp() == null || !(op.getOp() instanceof ScalarOp)) {
                return null;
            }
            INDArray scalar = ((ScalarOp) op.getOp()).scalar();
            if (scalar == null || !scalar.isScalar()) {
                return null;
            }
            return scalar.getDouble(0);
        }
    }

    /**
     * Fuse LayerNorm decomposed as Add(RmsNorm(Sub(x, Mean(x, axis=-1, keepDims=true)), gamma, eps), beta)
     * into a single {@code fused_layer_norm(x, gamma, beta, eps)} op.
     *
     * <p>When {@link FuseRMSNormPattern} runs on ONNX-imported LayerNorm (e.g. SigLIP / ViT / BERT),
     * it collapses the inner variance/rsqrt/scale chain into {@code rms_norm(x - mean, gamma, eps)},
     * leaving 4 full-tensor ops ({@code reduce_mean -> subtract -> rms_norm -> add}). Fusing all 4
     * into {@code fused_layer_norm} eliminates 3 full-tensor DRAM round-trips per LayerNorm.
     */
    public static class FuseLayerNormPattern implements Optimizer {

        @Override
        public Set<Class<? extends DifferentialFunction>> getApplicableOpTypes() {
            Set<Class<? extends DifferentialFunction>> types = new HashSet<>();
            types.add(AddOp.class);
            return types;
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (op == null || op.getOp() == null || !(op.getOp() instanceof AddOp)) {
                return false;
            }
            List<String> addInputs = op.getInputsToOp();
            List<String> addOutputs = op.getOutputsOfOp();
            if (addInputs == null || addInputs.size() != 2 || addOutputs == null || addOutputs.isEmpty()) {
                return false;
            }
            String finalOutputVar = addOutputs.get(0);
            List<String> graphOutputs = sd.outputs();

            for (int i = 0; i < 2; i++) {
                String betaVar = addInputs.get(i);
                String rmsOutVar = addInputs.get(1 - i);
                long betaLen = param1DLength(sd, betaVar);
                if (betaLen <= 1) {
                    continue;
                }
                if (graphOutputs != null && graphOutputs.contains(rmsOutVar)) {
                    continue;
                }
                if (!hasOnlyConsumer(sd, helper, rmsOutVar, op.getName())) {
                    continue;
                }
                SameDiffOp rmsOp = producerOp(sd, helper, rmsOutVar);
                if (rmsOp == null || !(rmsOp.getOp() instanceof RmsNorm)) {
                    continue;
                }
                List<String> rmsInputs = rmsOp.getInputsToOp();
                if (rmsInputs == null || rmsInputs.size() != 2) {
                    continue;
                }
                String centeredVar = rmsInputs.get(0);
                String gammaVar = rmsInputs.get(1);
                long gammaLen = param1DLength(sd, gammaVar);
                if (gammaLen != betaLen) {
                    continue;
                }
                if (graphOutputs != null && graphOutputs.contains(centeredVar)) {
                    continue;
                }
                if (!hasOnlyConsumer(sd, helper, centeredVar, rmsOp.getName())) {
                    continue;
                }
                SameDiffOp subOp = producerOp(sd, helper, centeredVar);
                if (subOp == null || !(subOp.getOp() instanceof SubOp)) {
                    continue;
                }
                List<String> subInputs = subOp.getInputsToOp();
                if (subInputs == null || subInputs.size() != 2) {
                    continue;
                }
                String xVar = subInputs.get(0);
                String meanVar = subInputs.get(1);
                if (graphOutputs != null && graphOutputs.contains(meanVar)) {
                    continue;
                }
                if (!hasOnlyConsumer(sd, helper, meanVar, subOp.getName())) {
                    continue;
                }
                SameDiffOp meanOp = producerOp(sd, helper, meanVar);
                if (meanOp == null || !(meanOp.getOp() instanceof Mean)) {
                    continue;
                }
                Mean meanFunc = (Mean) meanOp.getOp();
                if (!meanFunc.isKeepDims()) {
                    continue;
                }
                List<String> meanInputs = meanOp.getInputsToOp();
                if (meanInputs == null || meanInputs.isEmpty() || !xVar.equals(meanInputs.get(0))) {
                    continue;
                }
                SDVariable x = sd.getVariable(xVar);
                SDVariable gamma = sd.getVariable(gammaVar);
                SDVariable beta = sd.getVariable(betaVar);
                if (x == null || gamma == null || beta == null) {
                    continue;
                }
                if (!isSupportedFloating(x.dataType()) || !isSupportedFloating(gamma.dataType())
                        || !isSupportedFloating(beta.dataType())) {
                    continue;
                }
                if (!isTrailingAxisMean(sd, meanFunc, meanInputs, x)) {
                    continue;
                }
                if (xVar.equals(gammaVar) || xVar.equals(betaVar)) {
                    continue;
                }

                double epsilon = ((RmsNorm) rmsOp.getOp()).getEpsilon();
                if (!Double.isFinite(epsilon) || epsilon < 0.0) {
                    continue;
                }

                try {
                    SDVariable fused = sd.nn().fusedLayerNorm(x, gamma, beta, epsilon);
                    OptimizationUtils.replaceOpInputsWith(sd, helper, finalOutputVar, fused.name());

                    boolean wasOutput = graphOutputs != null && graphOutputs.remove(finalOutputVar);

                    OptimizationUtils.removeOp(sd, helper, op.getName());
                    OptimizationUtils.removeOp(sd, helper, rmsOp.getName());
                    OptimizationUtils.removeOp(sd, helper, subOp.getName());
                    OptimizationUtils.removeOp(sd, helper, meanOp.getName());

                    OptimizationUtils.removeVariable(sd, helper, finalOutputVar);
                    OptimizationUtils.removeVariable(sd, helper, rmsOutVar);
                    OptimizationUtils.removeVariable(sd, helper, centeredVar);
                    OptimizationUtils.removeVariable(sd, helper, meanVar);

                    sd.renameVariable(fused.name(), finalOutputVar);
                    if (wasOutput) {
                        graphOutputs.add(finalOutputVar);
                    }

                    log.info("Fused LayerNorm pattern: x={}, gamma={}, beta={}, eps={} -> {}",
                            xVar, gammaVar, betaVar, epsilon, finalOutputVar);
                    return true;
                } catch (Exception e) {
                    log.debug("Failed to fuse LayerNorm pattern at op {}: {}", op.getName(), e.getMessage());
                    return false;
                }
            }
            return false;
        }

        private boolean isSupportedFloating(DataType dt) {
            if (dt == null) return false;
            return dt == DataType.FLOAT || dt == DataType.DOUBLE || dt == DataType.HALF || dt == DataType.BFLOAT16;
        }

        private long param1DLength(SameDiff sd, String varName) {
            SDVariable v = sd.getVariable(varName);
            if (v == null) return -1;
            VariableType vt = v.getVariableType();
            if (vt != VariableType.CONSTANT && vt != VariableType.VARIABLE) {
                return -1;
            }
            INDArray arr = vt == VariableType.CONSTANT
                    ? sd.getConstantArrays().getArray(varName)
                    : sd.getVariablesArrays().getArray(varName);
            if (arr == null || arr.rank() != 1) return -1;
            return arr.shape()[0];
        }

        private boolean isTrailingAxisMean(SameDiff sd, Mean meanFunc, List<String> meanInputs, SDVariable x) {
            long[] xShape = x.getShape();
            long trailingPos = (xShape != null && xShape.length > 0) ? (xShape.length - 1) : -1;

            if (meanInputs.size() == 2) {
                String axesVar = meanInputs.get(1);
                INDArray axesArr = sd.getConstantArrays() != null ? sd.getConstantArrays().getArray(axesVar) : null;
                if (axesArr == null && sd.getVariablesArrays() != null) {
                    axesArr = sd.getVariablesArrays().getArray(axesVar);
                }
                if (axesArr == null) {
                    SDVariable av = sd.getVariable(axesVar);
                    if (av != null) axesArr = av.getArr();
                }
                if (axesArr == null || axesArr.length() != 1) {
                    return false;
                }
                long axis = axesArr.getLong(0);
                return axis == -1 || (trailingPos >= 0 && axis == trailingPos);
            }
            if (meanInputs.size() != 1) {
                return false;
            }
            long[] dims = meanFunc.getDimensions();
            if (dims == null || dims.length != 1) {
                return false;
            }
            long axis = dims[0];
            return axis == -1 || (trailingPos >= 0 && axis == trailingPos);
        }

        private boolean hasOnlyConsumer(SameDiff sd, OptimizationHelper helper, String varName, String expectedConsumerOp) {
            Variable v = helper != null ? helper.getVariable(varName) : null;
            if (v == null) {
                v = sd.getVariables().get(varName);
            }
            if (v == null) return false;
            List<String> users = v.getInputsForOp();
            return users != null && users.size() == 1 && expectedConsumerOp.equals(users.get(0));
        }

        private SameDiffOp producerOp(SameDiff sd, OptimizationHelper helper, String varName) {
            Variable v = helper != null ? helper.getVariable(varName) : null;
            if (v == null) {
                v = sd.getVariables().get(varName);
            }
            if (v == null) return null;
            String opName = v.getOutputOfOp();
            if (opName == null) return null;
            return sd.getOps().get(opName);
        }
    }

    /**
     * Fuse parameterless trailing-axis LayerNorm / InstanceNorm1D decomposed as:
     * {@code Div(Sub(x, Mean(x, axis=-1, keepDims=true)), Sqrt(Add(MeanSquare(Sub(x, Mean(x))), eps)))}
     * (or the equivalent {@code Mul(..., Rsqrt(...))} and pre-MeanSquare {@code Mean(Square/Pow/Mul)} forms)
     * into a single 1-input {@code fused_layer_norm(x, eps)}.
     *
     * <p>Skips when the output feeds a single {@code MulOp} with a static 1D {@code gamma} weight so
     * {@link FuseRMSNormPattern} + {@link FuseLayerNormPattern} can fuse the full affine LayerNorm.
     * Targets style-conditioned AdaIN1D / InstanceNorm1D blocks (e.g. 65 blocks in Kokoro-82M)
     * where scale/bias are runtime {@code [1, C, 1]} activations rather than static trailing-axis weights,
     * eliminating 3 full-tensor DRAM round-trips per block on CPU, CUDA, and Vulkan.</p>
     */
    public static class FuseParameterlessLayerNormPattern implements Optimizer {

        @Override
        public Set<Class<? extends DifferentialFunction>> getApplicableOpTypes() {
            Set<Class<? extends DifferentialFunction>> types = new HashSet<>();
            types.add(DivOp.class);
            types.add(MulOp.class);
            return types;
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (op == null || op.getOp() == null) {
                return false;
            }
            boolean isDiv = op.getOp() instanceof DivOp;
            boolean isMul = op.getOp() instanceof MulOp;
            if (!isDiv && !isMul) {
                return false;
            }
            List<String> inputs = op.getInputsToOp();
            List<String> outputs = op.getOutputsOfOp();
            if (inputs == null || inputs.size() != 2 || outputs == null || outputs.isEmpty()) {
                return false;
            }
            String finalOutputVar = outputs.get(0);
            if (isConsumedByStatic1DGammaMul(sd, helper, finalOutputVar)) {
                return false;
            }
            List<String> graphOutputs = sd.outputs();

            int attempts = isDiv ? 1 : 2;
            for (int a = 0; a < attempts; a++) {
                String centeredVar = inputs.get(a);
                String scaleVar = inputs.get(1 - a);

                if (graphOutputs != null && (graphOutputs.contains(centeredVar) || graphOutputs.contains(scaleVar))) {
                    continue;
                }
                if (!hasOnlyConsumer(sd, helper, scaleVar, op.getName())) {
                    continue;
                }

                SameDiffOp scaleOp = producerOp(sd, helper, scaleVar);
                if (scaleOp == null || scaleOp.getOp() == null) {
                    continue;
                }
                if (isDiv && !(scaleOp.getOp() instanceof Sqrt)) {
                    continue;
                }
                if (isMul && !(scaleOp.getOp() instanceof RSqrt)) {
                    continue;
                }
                List<String> scaleInputs = scaleOp.getInputsToOp();
                if (scaleInputs == null || scaleInputs.size() != 1) {
                    continue;
                }
                String varEpsVar = scaleInputs.get(0);
                if (graphOutputs != null && graphOutputs.contains(varEpsVar)) {
                    continue;
                }
                if (!hasOnlyConsumer(sd, helper, varEpsVar, scaleOp.getName())) {
                    continue;
                }

                SameDiffOp addEpsOp = producerOp(sd, helper, varEpsVar);
                if (addEpsOp == null || addEpsOp.getOp() == null) {
                    continue;
                }
                String varVar = null;
                Double epsilon = null;
                if (addEpsOp.getOp() instanceof ScalarAdd) {
                    List<String> addIn = addEpsOp.getInputsToOp();
                    if (addIn != null && addIn.size() == 1) {
                        varVar = addIn.get(0);
                        INDArray sv = ((ScalarOp) addEpsOp.getOp()).scalar();
                        if (sv != null && sv.length() == 1) {
                            epsilon = sv.getDouble(0);
                        }
                    }
                } else if (addEpsOp.getOp() instanceof AddOp) {
                    List<String> addIn = addEpsOp.getInputsToOp();
                    if (addIn != null && addIn.size() == 2) {
                        Double s0 = scalarFromVariable(sd, addIn.get(0));
                        Double s1 = scalarFromVariable(sd, addIn.get(1));
                        if (s1 != null && s0 == null) {
                            varVar = addIn.get(0);
                            epsilon = s1;
                        } else if (s0 != null && s1 == null) {
                            varVar = addIn.get(1);
                            epsilon = s0;
                        }
                    }
                }
                if (varVar == null || epsilon == null || !Double.isFinite(epsilon) || epsilon < 0.0) {
                    continue;
                }
                if (graphOutputs != null && graphOutputs.contains(varVar)) {
                    continue;
                }
                if (!hasOnlyConsumer(sd, helper, varVar, addEpsOp.getName())) {
                    continue;
                }

                SameDiffOp varOp = producerOp(sd, helper, varVar);
                if (varOp == null || varOp.getOp() == null) {
                    continue;
                }
                SameDiffOp sqOp = null;
                String sqVar = null;
                String varCenteredConsumerOpName;
                if (varOp.getOp() instanceof MeanSquare) {
                    List<String> msIn = varOp.getInputsToOp();
                    if (msIn == null || msIn.size() != 1 || !centeredVar.equals(msIn.get(0))) {
                        continue;
                    }
                    varCenteredConsumerOpName = varOp.getName();
                } else if (varOp.getOp() instanceof Mean) {
                    Mean varMean = (Mean) varOp.getOp();
                    if (!varMean.isKeepDims()) {
                        continue;
                    }
                    List<String> vmIn = varOp.getInputsToOp();
                    if (vmIn == null || vmIn.isEmpty()) {
                        continue;
                    }
                    sqVar = vmIn.get(0);
                    if (graphOutputs != null && graphOutputs.contains(sqVar)) {
                        continue;
                    }
                    if (!hasOnlyConsumer(sd, helper, sqVar, varOp.getName())) {
                        continue;
                    }
                    sqOp = producerOp(sd, helper, sqVar);
                    if (sqOp == null || !isSquareOf(sd, sqOp, centeredVar)) {
                        continue;
                    }
                    SDVariable centeredSd = sd.getVariable(centeredVar);
                    if (centeredSd == null || !isTrailingAxisMean(sd, varMean, vmIn, centeredSd)) {
                        continue;
                    }
                    varCenteredConsumerOpName = sqOp.getName();
                } else {
                    continue;
                }

                if (!hasExactTwoConsumers(sd, helper, centeredVar, op.getName(), varCenteredConsumerOpName)) {
                    continue;
                }

                SameDiffOp subOp = producerOp(sd, helper, centeredVar);
                if (subOp == null || !(subOp.getOp() instanceof SubOp)) {
                    continue;
                }
                List<String> subInputs = subOp.getInputsToOp();
                if (subInputs == null || subInputs.size() != 2) {
                    continue;
                }
                String xVar = subInputs.get(0);
                String meanVar = subInputs.get(1);
                if (graphOutputs != null && graphOutputs.contains(meanVar)) {
                    continue;
                }
                if (!hasOnlyConsumer(sd, helper, meanVar, subOp.getName())) {
                    continue;
                }
                SameDiffOp meanOp = producerOp(sd, helper, meanVar);
                if (meanOp == null || !(meanOp.getOp() instanceof Mean)) {
                    continue;
                }
                Mean meanFunc = (Mean) meanOp.getOp();
                if (!meanFunc.isKeepDims()) {
                    continue;
                }
                List<String> meanInputs = meanOp.getInputsToOp();
                if (meanInputs == null || meanInputs.isEmpty() || !xVar.equals(meanInputs.get(0))) {
                    continue;
                }

                SDVariable x = sd.getVariable(xVar);
                if (x == null || !isSupportedFloating(x.dataType())) {
                    continue;
                }
                if (!isTrailingAxisMean(sd, meanFunc, meanInputs, x)) {
                    continue;
                }

                try {
                    SDVariable fused = new FusedLayerNorm(sd, x, epsilon).outputVariable();
                    OptimizationUtils.replaceOpInputsWith(sd, helper, finalOutputVar, fused.name());

                    boolean wasOutput = graphOutputs != null && graphOutputs.remove(finalOutputVar);

                    OptimizationUtils.removeOp(sd, helper, op.getName());
                    OptimizationUtils.removeOp(sd, helper, scaleOp.getName());
                    OptimizationUtils.removeOp(sd, helper, addEpsOp.getName());
                    OptimizationUtils.removeOp(sd, helper, varOp.getName());
                    if (sqOp != null) {
                        OptimizationUtils.removeOp(sd, helper, sqOp.getName());
                    }
                    OptimizationUtils.removeOp(sd, helper, subOp.getName());
                    OptimizationUtils.removeOp(sd, helper, meanOp.getName());

                    OptimizationUtils.removeVariable(sd, helper, finalOutputVar);
                    OptimizationUtils.removeVariable(sd, helper, scaleVar);
                    OptimizationUtils.removeVariable(sd, helper, varEpsVar);
                    OptimizationUtils.removeVariable(sd, helper, varVar);
                    if (sqVar != null) {
                        OptimizationUtils.removeVariable(sd, helper, sqVar);
                    }
                    OptimizationUtils.removeVariable(sd, helper, centeredVar);
                    OptimizationUtils.removeVariable(sd, helper, meanVar);

                    sd.renameVariable(fused.name(), finalOutputVar);
                    if (wasOutput) {
                        graphOutputs.add(finalOutputVar);
                    }

                    log.info("Fused parameterless LayerNorm/InstanceNorm1D pattern: x={}, eps={} -> {}",
                            xVar, epsilon, finalOutputVar);
                    return true;
                } catch (Exception e) {
                    log.debug("Failed to fuse parameterless LayerNorm pattern at op {}: {}", op.getName(), e.getMessage());
                    return false;
                }
            }
            return false;
        }

        private boolean isConsumedByStatic1DGammaMul(SameDiff sd, OptimizationHelper helper, String varName) {
            Variable v = helper != null ? helper.getVariable(varName) : null;
            if (v == null) {
                v = sd.getVariables().get(varName);
            }
            if (v == null || v.getInputsForOp() == null || v.getInputsForOp().size() != 1) {
                return false;
            }
            SameDiffOp consumer = sd.getOps().get(v.getInputsForOp().get(0));
            if (consumer == null || !(consumer.getOp() instanceof MulOp)) {
                return false;
            }
            List<String> mulIn = consumer.getInputsToOp();
            if (mulIn == null || mulIn.size() != 2) {
                return false;
            }
            String other = varName.equals(mulIn.get(0)) ? mulIn.get(1) : mulIn.get(0);
            SDVariable otherVar = sd.getVariable(other);
            if (otherVar == null) {
                return false;
            }
            VariableType vt = otherVar.getVariableType();
            if (vt != VariableType.CONSTANT && vt != VariableType.VARIABLE) {
                return false;
            }
            INDArray arr = vt == VariableType.CONSTANT
                    ? sd.getConstantArrays().getArray(other)
                    : sd.getVariablesArrays().getArray(other);
            return arr != null && arr.rank() == 1 && arr.shape()[0] > 1;
        }

        private boolean isSquareOf(SameDiff sd, SameDiffOp op, String expectedInput) {
            DifferentialFunction fn = op.getOp();
            List<String> in = op.getInputsToOp();
            if (fn == null || in == null || in.isEmpty()) {
                return false;
            }
            if (fn instanceof Square) {
                return in.size() == 1 && expectedInput.equals(in.get(0));
            }
            if (fn instanceof MulOp) {
                return in.size() == 2 && expectedInput.equals(in.get(0)) && expectedInput.equals(in.get(1));
            }
            if (fn instanceof Pow) {
                if (in.size() != 1 || !expectedInput.equals(in.get(0))) {
                    return false;
                }
                INDArray sv = ((ScalarOp) fn).scalar();
                return sv != null && sv.length() == 1 && Math.abs(sv.getDouble(0) - 2.0) < 1e-9;
            }
            if (fn instanceof PowPairwise) {
                if (in.size() != 2 || !expectedInput.equals(in.get(0))) {
                    return false;
                }
                Double exp = scalarFromVariable(sd, in.get(1));
                return exp != null && Math.abs(exp - 2.0) < 1e-9;
            }
            return false;
        }

        private boolean hasExactTwoConsumers(SameDiff sd, OptimizationHelper helper, String varName,
                                             String consumerA, String consumerB) {
            Variable v = helper != null ? helper.getVariable(varName) : null;
            if (v == null) {
                v = sd.getVariables().get(varName);
            }
            if (v == null || v.getInputsForOp() == null) {
                return false;
            }
            Set<String> uniqueUsers = new HashSet<>(v.getInputsForOp());
            return uniqueUsers.size() == 2 && uniqueUsers.contains(consumerA) && uniqueUsers.contains(consumerB);
        }

        private boolean isSupportedFloating(DataType dt) {
            if (dt == null) return false;
            return dt == DataType.FLOAT || dt == DataType.DOUBLE || dt == DataType.HALF || dt == DataType.BFLOAT16;
        }

        private Double scalarFromVariable(SameDiff sd, String varName) {
            SDVariable v = sd.getVariable(varName);
            if (v == null) {
                return null;
            }
            INDArray arr = v.getArr();
            if (arr == null && sd.getConstantArrays() != null) {
                arr = sd.getConstantArrays().getArray(varName);
            }
            if (arr == null && sd.getVariablesArrays() != null) {
                arr = sd.getVariablesArrays().getArray(varName);
            }
            if (arr == null || arr.length() != 1) {
                return null;
            }
            return arr.getDouble(0);
        }

        private boolean isTrailingAxisMean(SameDiff sd, Mean meanFunc, List<String> meanInputs, SDVariable x) {
            int rank = inferKnownRank(sd, x.name(), 0);
            long trailingPos = rank > 0 ? (rank - 1L) : -1L;

            if (meanInputs.size() == 2) {
                String axesVar = meanInputs.get(1);
                INDArray axesArr = sd.getConstantArrays() != null ? sd.getConstantArrays().getArray(axesVar) : null;
                if (axesArr == null && sd.getVariablesArrays() != null) {
                    axesArr = sd.getVariablesArrays().getArray(axesVar);
                }
                if (axesArr == null) {
                    SDVariable av = sd.getVariable(axesVar);
                    if (av != null) axesArr = av.getArr();
                }
                if (axesArr == null || axesArr.length() != 1) {
                    return false;
                }
                long axis = axesArr.getLong(0);
                return axis == -1 || (trailingPos >= 0 && axis == trailingPos);
            }
            if (meanInputs.size() != 1) {
                return false;
            }
            long[] dims = meanFunc.getDimensions();
            if (dims == null || dims.length != 1) {
                return false;
            }
            long axis = dims[0];
            return axis == -1 || (trailingPos >= 0 && axis == trailingPos);
        }

        private INDArray lookupStaticArray(SameDiff sd, String varName) {
            if (varName == null) {
                return null;
            }
            INDArray arr = sd.getConstantArrays() != null ? sd.getConstantArrays().getArray(varName) : null;
            if (arr == null && sd.getVariablesArrays() != null) {
                arr = sd.getVariablesArrays().getArray(varName);
            }
            if (arr == null) {
                SDVariable v = sd.getVariable(varName);
                if (v != null) {
                    arr = v.getArr();
                }
            }
            return arr;
        }

        private int inferKnownRank(SameDiff sd, String varName, int depth) {
            if (varName == null || depth > 16) {
                return -1;
            }
            SDVariable v = sd.getVariable(varName);
            if (v == null) {
                return -1;
            }
            long[] shape = v.getShape();
            if (shape != null && shape.length > 0) {
                return shape.length;
            }
            INDArray arr = null;
            if (sd.getConstantArrays() != null) {
                arr = sd.getConstantArrays().getArray(varName);
            }
            if (arr == null && sd.getVariablesArrays() != null) {
                arr = sd.getVariablesArrays().getArray(varName);
            }
            if (arr == null) {
                arr = v.getArr();
            }
            if (arr != null) {
                return arr.rank();
            }
            Variable internalVar = sd.getVariables().get(varName);
            if (internalVar == null || internalVar.getOutputOfOp() == null) {
                return -1;
            }
            SameDiffOp prod = sd.getOps().get(internalVar.getOutputOfOp());
            if (prod == null || prod.getOp() == null) {
                return -1;
            }
            String opName = prod.getOp().opName();
            if (opName == null) {
                return -1;
            }
            String lower = opName.toLowerCase();
            List<String> in = prod.getInputsToOp();
            if (prod.getOp() instanceof ScalarOp) {
                return (in != null && !in.isEmpty()) ? inferKnownRank(sd, in.get(0), depth + 1) : -1;
            }
            switch (lower) {
                case "conv1d":
                case "deconv1d":
                case "lstmlayer":
                    return 3;
                case "conv2d":
                case "deconv2d":
                case "depthwise_conv2d":
                    return 4;
                case "conv3d":
                case "deconv3d":
                    return 5;
                case "conv_integer":
                    if (in != null && in.size() >= 2) {
                        int wRank = inferKnownRank(sd, in.get(1), depth + 1);
                        if (wRank > 0) return wRank;
                    }
                    return (in != null && !in.isEmpty()) ? inferKnownRank(sd, in.get(0), depth + 1) : -1;
                case "matmul_integer":
                    return (in != null && !in.isEmpty()) ? inferKnownRank(sd, in.get(0), depth + 1) : -1;
                case "dynamic_quantize_linear": {
                    List<String> outs = prod.getOutputsOfOp();
                    if (outs != null && outs.size() >= 2 && varName.equals(outs.get(1))) {
                        return 0; // y_scale is always scalar (rank 0)
                    }
                    if (outs != null && outs.size() >= 3 && varName.equals(outs.get(2))) {
                        return 0; // y_zero_point is always scalar (rank 0)
                    }
                    return (in != null && !in.isEmpty()) ? inferKnownRank(sd, in.get(0), depth + 1) : -1;
                }
                case "xw_plus_b":
                case "matmul": {
                    if (in != null && !in.isEmpty()) {
                        int r = inferKnownRank(sd, in.get(0), depth + 1);
                        if (r > 0) return r;
                    }
                    return "xw_plus_b".equals(lower) ? 2 : -1;
                }
                case "expand_dims": {
                    if (in != null && !in.isEmpty()) {
                        int r = inferKnownRank(sd, in.get(0), depth + 1);
                        return r >= 0 ? r + 1 : -1;
                    }
                    return -1;
                }
                case "squeeze": {
                    if (in != null && !in.isEmpty()) {
                        int r = inferKnownRank(sd, in.get(0), depth + 1);
                        if (r <= 0) return -1;
                        long[] iArgs = prod.getOp() instanceof CustomOp ? ((CustomOp) prod.getOp()).iArgs() : null;
                        if (iArgs != null && iArgs.length > 0) {
                            return Math.max(0, r - iArgs.length);
                        }
                        if (in.size() >= 2) {
                            INDArray ax = lookupStaticArray(sd, in.get(1));
                            if (ax != null && ax.length() > 0) {
                                return Math.max(0, r - (int) ax.length());
                            }
                        }
                    }
                    return -1;
                }
                case "permute": {
                    long[] iArgs = prod.getOp() instanceof CustomOp ? ((CustomOp) prod.getOp()).iArgs() : null;
                    if (iArgs != null && iArgs.length > 0) {
                        return iArgs.length;
                    }
                    return (in != null && !in.isEmpty()) ? inferKnownRank(sd, in.get(0), depth + 1) : -1;
                }
                case "reshape":
                case "reshape_no_copy": {
                    if (in != null && in.size() >= 2) {
                        INDArray shapeArr = lookupStaticArray(sd, in.get(1));
                        if (shapeArr != null && shapeArr.rank() == 1 && shapeArr.length() > 0) {
                            return (int) shapeArr.length();
                        }
                    }
                    long[] iArgs = prod.getOp() instanceof CustomOp ? ((CustomOp) prod.getOp()).iArgs() : null;
                    if (iArgs != null && iArgs.length > 0) {
                        int start = (iArgs[0] == -99L || iArgs[0] == -102L) ? 1 : 0;
                        if (iArgs.length > start) {
                            return iArgs.length - start;
                        }
                    }
                    return -1;
                }
                case "concat": {
                    if (in != null) {
                        for (String s : in) {
                            int r = inferKnownRank(sd, s, depth + 1);
                            if (r > 0) {
                                return r;
                            }
                        }
                    }
                    return -1;
                }
                case "add":
                case "subtract":
                case "multiply":
                case "divide":
                case "maximum":
                case "minimum":
                case "pow": {
                    if (in != null && in.size() == 2) {
                        int r0 = inferKnownRank(sd, in.get(0), depth + 1);
                        int r1 = inferKnownRank(sd, in.get(1), depth + 1);
                        if (r0 >= 0 && r1 >= 0) {
                            return Math.max(r0, r1);
                        }
                    }
                    return -1;
                }
                case "reduce_max":
                case "reduce_min":
                case "reduce_mean":
                case "reduce_sum": {
                    if (in == null || in.isEmpty()) return -1;
                    long[] dims = prod.getOp().getDimensions();
                    boolean keepDims = prod.getOp() instanceof ReduceOp && ((ReduceOp) prod.getOp()).isKeepDims();
                    boolean allAxes = (dims == null || dims.length == 0
                            || (dims.length == 1 && dims[0] == Integer.MAX_VALUE));
                    if (!keepDims && allAxes && in.size() == 1) {
                        return 0;
                    }
                    return keepDims ? inferKnownRank(sd, in.get(0), depth + 1) : -1;
                }
                case "where": {
                    if (in != null && in.size() == 3) {
                        int r1 = inferKnownRank(sd, in.get(1), depth + 1);
                        int r2 = inferKnownRank(sd, in.get(2), depth + 1);
                        if (r1 >= 0 && r2 >= 0) {
                            return Math.max(r1, r2);
                        }
                    }
                    return -1;
                }
                case "leakyrelu":
                case "relu":
                case "elu":
                case "selu":
                case "gelu":
                case "precise_gelu":
                case "sigmoid":
                case "tanh":
                case "sin":
                case "cos":
                case "exp":
                case "log":
                case "sqrt":
                case "rsqrt":
                case "square":
                case "neg":
                case "abs":
                case "round":
                case "floor":
                case "ceil":
                case "clipbyvalue":
                case "cast":
                case "identity":
                case "pad":
                case "fused_layer_norm":
                case "layer_norm":
                case "rms_norm":
                case "skip_rms_norm":
                case "softmax":
                case "strided_slice":
                case "slice":
                case "split":
                case "split_v":
                case "image_resize": {
                    return (in != null && !in.isEmpty()) ? inferKnownRank(sd, in.get(0), depth + 1) : -1;
                }
                default:
                    return -1;
            }
        }

        private boolean hasOnlyConsumer(SameDiff sd, OptimizationHelper helper, String varName, String expectedConsumerOp) {
            Variable v = helper != null ? helper.getVariable(varName) : null;
            if (v == null) {
                v = sd.getVariables().get(varName);
            }
            if (v == null) return false;
            List<String> users = v.getInputsForOp();
            return users != null && users.size() == 1 && expectedConsumerOp.equals(users.get(0));
        }

        private SameDiffOp producerOp(SameDiff sd, OptimizationHelper helper, String varName) {
            Variable v = helper != null ? helper.getVariable(varName) : null;
            if (v == null) {
                v = sd.getVariables().get(varName);
            }
            if (v == null) return null;
            String opName = v.getOutputOfOp();
            if (opName == null) return null;
            return sd.getOps().get(opName);
        }
    }

    /**
     * Fuses mean(x^2) pattern: mean(mul(x, x)) -&gt; mean_square(x).
     * This is useful both standalone and as an enabler for RMSNorm fusion.
     */
    public static class FuseMeanSquarePattern implements Optimizer {
        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (!(op.getOp() instanceof Mean)) {
                return false;
            }

            List<String> inputs = op.getInputsToOp();
            if (inputs == null || inputs.isEmpty()) {
                return false;
            }

            String inputVar = inputs.get(0);
            Variable v = helper != null ? helper.getVariable(inputVar) : sd.getVariables().get(inputVar);
            if (v == null) return false;

            String producerOpName = v.getOutputOfOp();
            if (producerOpName == null) return false;

            SameDiffOp producerOp = sd.getOps().get(producerOpName);
            if (producerOp == null || !(producerOp.getOp() instanceof MulOp)) {
                return false;
            }

            List<String> mulInputs = producerOp.getInputsToOp();
            if (mulInputs == null || mulInputs.size() != 2 || !mulInputs.get(0).equals(mulInputs.get(1))) {
                return false;
            }

            Variable mulOutVariable = helper != null ? helper.getVariable(inputVar) : sd.getVariables().get(inputVar);
            if (mulOutVariable == null) return false;

            List<String> mulOutputUsers = mulOutVariable.getInputsForOp();
            if (mulOutputUsers == null || mulOutputUsers.size() != 1) {
                return false;
            }

            List<String> outputs = op.getOutputsOfOp();
            if (outputs == null || outputs.isEmpty()) {
                return false;
            }
            String meanOutputVar = outputs.get(0);
            String xVar = mulInputs.get(0);

            try {
                SDVariable xSdVar = sd.getVariable(xVar);
                if (xSdVar == null) return false;

                SDVariable meanSquareOutput = new MeanSquare(sd, xSdVar, true).outputVariable();
                OptimizationUtils.replaceOpInputsWith(sd, helper, meanOutputVar, meanSquareOutput.name());

                // Redirect any registered graph-output entries BEFORE removal: the removal
                // guards refuse to orphan registered outputs, and a half-blocked rewrite
                // (mul removed, mean refused) corrupts the graph. The optimizer's
                // required-output reconciliation restores the original name afterwards.
                List<String> graphOutputs = sd.outputs();
                if (graphOutputs != null) {
                    for (int i = 0; i < graphOutputs.size(); i++) {
                        if (graphOutputs.get(i).equals(meanOutputVar)) {
                            graphOutputs.set(i, meanSquareOutput.name());
                        }
                    }
                }

                OptimizationUtils.removeOp(sd, helper, op.getName());
                OptimizationUtils.removeOp(sd, helper, producerOp.getName());
                OptimizationUtils.removeVariable(sd, helper, inputVar);
                OptimizationUtils.removeVariable(sd, helper, meanOutputVar);

                return true;
            } catch (Exception e) {
                log.warn("Failed to fuse mean(x^2) pattern: {}", e.getMessage());
                return false;
            }
        }
    }

    /**
     * Fuse rms_norm(x, gamma, eps) followed by matmul(normalized, W) into a single
     * rms_norm_linear(x, gamma, W, eps) op.
     *
     * This pattern is extremely common in transformer models where every RMSNorm
     * is immediately followed by a linear projection (Q/K/V projections, FFN layers).
     * The fused op avoids materializing the intermediate normalized tensor.
     *
     * Detection starts from Mmul/TensorMmul and walks backward to find an RmsNorm producer.
     * Cast/identity ops between rms_norm and matmul are stripped (mixed-precision models
     * insert FP16/FP32 casts).
     */
    public static class FuseRMSNormLinearPattern implements Optimizer {

        @Override
        public Set<Class<? extends DifferentialFunction>> getApplicableOpTypes() {
            Set<Class<? extends DifferentialFunction>> types = new HashSet<>();
            types.add(Mmul.class);
            types.add(TensorMmul.class);
            return types;
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (op == null || op.getOp() == null) {
                return false;
            }
            DifferentialFunction func = op.getOp();
            if (MatmulArithmeticPolicy.isExplicit(func)
                    || (!(func instanceof Mmul) && !(func instanceof TensorMmul))) {
                return false;
            }
            if (func instanceof Mmul) {
                // rms_norm_linear computes rms_norm(x, gamma) @ W with untransposed W ([K, N]),
                // alpha=1.0, beta=0.0, and output dtype equal to input dtype. Never fuse transposed
                // (e.g. K-contiguous [N, K] with transposeB=true), scaled, or mixed-output matmuls —
                // doing so passes a [N, K] weight into [K, N] rms_norm_linear and fails shape validation.
                Mmul mmul = (Mmul) func;
                if (mmul.numIArguments() > 0 && mmul.getIArgument(0) > 0) return false;  // transposeA
                if (mmul.numIArguments() > 1 && mmul.getIArgument(1) > 0) return false;  // transposeB
                if (mmul.numIArguments() > 2 && mmul.getIArgument(2) > 0) return false;  // transposeResult
                if (mmul.numTArguments() > 0 && mmul.getTArgument(0) != 1.0) return false;
                if (mmul.numTArguments() > 1 && mmul.getTArgument(1) != 0.0) return false;
                DataType[] dArgs = mmul.dArgs();
                if (dArgs != null && dArgs.length > 0 && dArgs[0] != null) return false;
            }

            List<String> matmulInputs = op.getInputsToOp();
            List<String> matmulOutputs = op.getOutputsOfOp();
            if (matmulInputs == null || matmulInputs.size() != 2 || matmulOutputs == null || matmulOutputs.isEmpty()) {
                return false;
            }

            String matmulOutputVar = matmulOutputs.get(0);

            // Try both input positions: rms_norm output could be either input to matmul
            for (int i = 0; i < 2; i++) {
                String rmsNormCandidateVar = matmulInputs.get(i);
                String weightVar = matmulInputs.get(1 - i);

                // Strip through cast/identity ops between rms_norm and matmul.
                // IMPORTANT: Do NOT strip precision-widening casts (e.g., HALF→FLOAT32).
                // These casts exist for numerical accuracy — the rms_norm_linear fused op
                // would operate in the narrower type, losing significant precision in the
                // vocabulary projection (248K-wide matmul amplifies half-precision errors).
                String strippedVar = rmsNormCandidateVar;
                Set<String> intermediateOps = new LinkedHashSet<>();
                Set<String> intermediateVars = new LinkedHashSet<>();
                boolean precisionWideningDetected = false;
                for (int depth = 0; depth < 4; depth++) {
                    SameDiffOp producer = producerOp(sd, helper, strippedVar);
                    if (producer == null || producer.getOp() == null) break;
                    String producerOpName = producer.getOp().opName();
                    if (producerOpName == null) break;
                    producerOpName = producerOpName.toLowerCase();
                    if ("cast".equals(producerOpName) || "identity".equals(producerOpName)) {
                        List<String> pInputs = producer.getInputsToOp();
                        if (pInputs == null || pInputs.isEmpty()) break;
                        // Reject precision-widening casts: if the cast output has more bits
                        // than its input, it exists for numerical precision — do not strip.
                        if ("cast".equals(producerOpName)) {
                            // Get the target type from the cast op's output variable dtype.
                            // The output variable of the cast is strippedVar (current variable).
                            SDVariable castOutputVar = sd.getVariable(strippedVar);
                            SDVariable castInputVar = sd.getVariable(pInputs.get(0));
                            if (castOutputVar != null && castInputVar != null) {
                                DataType inputDt = castInputVar.dataType();
                                DataType targetDt = castOutputVar.dataType();
                                if (inputDt != null && targetDt != null && targetDt != inputDt
                                        && inputDt.isFPType() && targetDt.isFPType()) {
                                    int inputBits = inputDt.width() * 8;
                                    int targetBits = targetDt.width() * 8;
                                    if (targetBits > inputBits) {
                                        // This is a precision-widening cast (e.g., HALF→FLOAT32).
                                        // Abort fusion to preserve numerical accuracy.
                                        log.debug("FuseRMSNormLinear: skipping fusion — precision-widening cast {} → {} detected", inputDt, targetDt);
                                        precisionWideningDetected = true;
                                        break;
                                    }
                                }
                            }
                        }
                        // Only strip if this intermediate has exactly 1 consumer
                        if (!hasOnlyConsumer(sd, helper, strippedVar, depth == 0 ? op.getName() : getConsumerOpName(intermediateOps))) {
                            break;
                        }
                        intermediateOps.add(producer.getName());
                        intermediateVars.add(strippedVar);
                        strippedVar = pInputs.get(0);
                    } else {
                        break;
                    }
                }
                if (precisionWideningDetected) {
                    continue;
                }

                // Check if the (possibly stripped) variable is produced by an RmsNorm op
                SameDiffOp rmsNormOp = producerOp(sd, helper, strippedVar);
                if (rmsNormOp == null || !(rmsNormOp.getOp() instanceof RmsNorm)) {
                    continue;
                }

                // Verify the rms_norm output feeds ONLY into this matmul (through intermediates)
                String rmsNormOutVar = strippedVar;
                String expectedConsumer = intermediateOps.isEmpty() ? op.getName() :
                        intermediateOps.iterator().next(); // first intermediate op consumes rms_norm output
                // If there are intermediates, rms_norm output should feed the first intermediate
                // If no intermediates, rms_norm output should feed the matmul directly
                // Verify the rms_norm output has EXACTLY 1 consumer (this matmul's chain).
                // Always check the LIVE graph, not the helper cache — prior optimizations
                // in this pass may have altered consumer lists. In models like Qwen where
                // Q/K/V projections share a normalization, rms_norm_N feeds multiple matmuls
                // and MUST NOT be fused+removed.
                {
                    Variable rmsOutVariable = sd.getVariables().get(rmsNormOutVar);
                    if (rmsOutVariable == null) continue;
                    List<String> rmsOutUsers = rmsOutVariable.getInputsForOp();
                    if (rmsOutUsers == null || rmsOutUsers.size() != 1) {
                        continue;
                    }
                    // Also verify the single consumer is the expected op in our chain
                    String expectedConsumerForRms = intermediateOps.isEmpty() ? op.getName()
                            : intermediateOps.iterator().next();
                    if (!expectedConsumerForRms.equals(rmsOutUsers.get(0))) {
                        continue;
                    }
                }

                // Extract RmsNorm components
                RmsNorm rmsNorm = (RmsNorm) rmsNormOp.getOp();
                double epsilon = rmsNorm.getEpsilon();
                List<String> rmsNormInputs = rmsNormOp.getInputsToOp();
                if (rmsNormInputs == null || rmsNormInputs.size() < 2) {
                    // Need both x and gamma
                    continue;
                }

                String xVar = rmsNormInputs.get(0);
                String gammaVar = rmsNormInputs.get(1);

                // Guard: do NOT fuse rms_norm + matmul when the matmul output feeds into
                // another normalization op (e.g., the stacked "rms_norm -> matmul -> rms_norm"
                // decoder pattern). Fusing would collapse rms_norm_1 + matmul into
                // rms_norm_linear and leave only 1 rms_norm in the graph instead of 2.
                {
                    Variable matmulOutVar = sd.getVariables().get(matmulOutputVar);
                    if (matmulOutVar != null && matmulOutVar.getInputsForOp() != null) {
                        boolean feedsNorm = false;
                        for (String consumerOpName : matmulOutVar.getInputsForOp()) {
                            SameDiffOp consumerOp = sd.getOps().get(consumerOpName);
                            if (consumerOp != null && (consumerOp.getOp() instanceof RmsNorm
                                    || consumerOp.getOp() instanceof RmsNormLinear)) {
                                feedsNorm = true;
                                break;
                            }
                        }
                        if (feedsNorm) {
                            log.debug("FuseRMSNormLinear: skipping fusion — matmul output '{}' feeds a normalization op",
                                    matmulOutputVar);
                            continue;
                        }
                    }
                }

                try {
                    SDVariable x = sd.getVariable(xVar);
                    SDVariable gamma = sd.getVariable(gammaVar);
                    SDVariable w = sd.getVariable(weightVar);
                    if (x == null || gamma == null || w == null) {
                        continue;
                    }

                    // Guard against mixed dtypes: if QuantizeConstantsToFP16 converted
                    // weights to HALF but activation is FLOAT32, the internal GEMM in
                    // rms_norm_linear hits the same cuBLAS mixed-type rejection (status 50).
                    DataType xDtype = x.dataType();
                    DataType wDtype = w.dataType();
                    if (wDtype != null && xDtype != null && !wDtype.equals(xDtype)) {
                        continue;
                    }

                    // The fused FLOAT-activation kernel reads HALF weights in
                    // their native storage dtype and accumulates into FLOAT. Absorb
                    // only this exact widening cast, preserving activation casts.
                    SameDiffOp weightCast = producerOp(sd, helper, weightVar);
                    String absorbedWeightCastOp = null;
                    if (xDtype == DataType.FLOAT && wDtype == DataType.FLOAT &&
                            weightCast != null && weightCast.getOp() instanceof org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast &&
                            weightCast.getInputsToOp() != null && weightCast.getInputsToOp().size() == 1) {
                        SDVariable sourceWeight = sd.getVariable(weightCast.getInputsToOp().get(0));
                        if (sourceWeight != null && sourceWeight.dataType() == DataType.HALF) {
                            w = sourceWeight;
                            absorbedWeightCastOp = weightCast.getName();
                        }
                    }

                    // Create fused RmsNormLinear op
                    SDVariable fused = sd.nn().rmsNormLinear(x, gamma, w, epsilon);

                    // Replace all uses of matmul output with fused output
                    OptimizationUtils.replaceOpInputsWith(sd, helper, matmulOutputVar, fused.name());

                    // Remove the old matmul op
                    OptimizationUtils.removeOp(sd, helper, op.getName());

                    // Remove intermediate cast/identity ops and vars
                    for (String intermediateOp : intermediateOps) {
                        OptimizationUtils.removeOp(sd, helper, intermediateOp);
                    }
                    for (String intermediateVar : intermediateVars) {
                        OptimizationUtils.removeVariable(sd, helper, intermediateVar);
                    }

                    // Remove the rms_norm op first. Its output variable cleanup is
                    // deferred until AFTER the matmul is removed (see below).
                    OptimizationUtils.removeOp(sd, helper, rmsNormOp.getName());

                    // Remove matmul output variable, then rename fused to match the
                    // original name (preserves downstream name lookups like "lm_logits").
                    // Must temporarily remove from outputs since removeVariable/removeOp
                    // guard against deleting registered graph outputs.
                    List<String> graphOutputs = sd.outputs();
                    boolean wasOutput = graphOutputs != null && graphOutputs.remove(matmulOutputVar);

                    // Re-attempt removing the matmul op now that its output is no longer
                    // a registered graph output. The first removeOp call (line 736) may
                    // have been refused because matmulOutputVar was still in outputs().
                    // Without this, the dangling matmul op persists in the graph alongside
                    // the fused rms_norm_linear, causing incorrect execution.
                    OptimizationUtils.removeOp(sd, helper, op.getName());

                    OptimizationUtils.removeVariable(sd, helper, matmulOutputVar);
                    sd.renameVariable(fused.name(), matmulOutputVar);
                    if (absorbedWeightCastOp != null) {
                        Variable castVariable = sd.getVariables().get(weightVar);
                        List<String> castUsers = castVariable == null ? null : castVariable.getInputsForOp();
                        if ((castUsers == null || castUsers.isEmpty()) &&
                                (sd.outputs() == null || !sd.outputs().contains(weightVar))) {
                            OptimizationUtils.removeOp(sd, helper, absorbedWeightCastOp);
                            OptimizationUtils.removeVariable(sd, helper, weightVar);
                        }
                    }
                    if (wasOutput) {
                        graphOutputs.add(matmulOutputVar);
                    }

                    // NOW clean up rmsNormOutVar — deferred to here because the matmul
                    // (which was rmsNormOutVar's only consumer) had to be removed first.
                    // Before matmul removal, rmsNormOutVar's consumer list was non-empty
                    // (containing matmul_186), preventing removal and leaving an orphaned
                    // variable in the graph that corrupts the DSP plan on CUDA.
                    if (!rmsNormOutVar.equals(xVar) && !rmsNormOutVar.equals(gammaVar)) {
                        Variable rmsVar = sd.getVariables().get(rmsNormOutVar);
                        List<String> remainingUsers = rmsVar != null ? rmsVar.getInputsForOp() : null;
                        if (remainingUsers == null || remainingUsers.isEmpty()) {
                            OptimizationUtils.removeVariable(sd, helper, rmsNormOutVar);
                        } else {
                            log.debug("FuseRMSNormLinear: keeping rms_norm output '{}' — still consumed by {} op(s)",
                                    rmsNormOutVar, remainingUsers.size());
                        }
                    }

                    log.info("Fused RMSNorm+Linear pattern: x={}, gamma={}, W={}, eps={}, output={}",
                            xVar, gammaVar, weightVar, epsilon, matmulOutputVar);
                    return true;
                } catch (Exception e) {
                    log.debug("Failed to fuse RMSNorm+Linear pattern at op {}: {}", op.getName(), e.getMessage());
                    return false;
                }
            }

            return false;
        }

        private String getConsumerOpName(Set<String> ops) {
            // Return the last op in the set (the one closest to rms_norm)
            String last = null;
            for (String s : ops) {
                last = s;
            }
            return last;
        }

        private boolean hasOnlyConsumer(SameDiff sd, OptimizationHelper helper, String varName, String expectedConsumerOp) {
            Variable v = helper != null ? helper.getVariable(varName) : null;
            if (v == null) {
                v = sd.getVariables().get(varName);
            }
            if (v == null) return false;
            List<String> users = v.getInputsForOp();
            return users != null && users.size() == 1 && expectedConsumerOp.equals(users.get(0));
        }

        private SameDiffOp producerOp(SameDiff sd, OptimizationHelper helper, String varName) {
            Variable v = helper != null ? helper.getVariable(varName) : null;
            if (v == null) {
                v = sd.getVariables().get(varName);
            }
            if (v == null) return null;
            String opName = v.getOutputOfOp();
            if (opName == null) return null;
            return sd.getOps().get(opName);
        }
    }

    /**
     * Eliminate duplicate residual {@code add(input, skip)} beside a 1-output
     * {@code skip_rms_norm(input, skip, gamma, eps)} by upgrading {@code skip_rms_norm}
     * to its native 2-output form {@code [normed, hidden = input + skip]}.
     *
     * Bit-for-bit identical: {@code skip_rms_norm} computes {@code input + skip} in
     * accumulation precision and narrows output 1 to the input storage dtype, matching
     * {@code add(input, skip)} while removing one full-tensor kernel launch per layer.
     */
    public static class FuseDuplicateSkipAdd implements Optimizer {

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (op == null || op.getOp() == null || !(op.getOp() instanceof SkipRmsNorm)) {
                return false;
            }
            SkipRmsNorm skipNorm = (SkipRmsNorm) op.getOp();
            List<String> inputs = op.getInputsToOp();
            List<String> outputs = op.getOutputsOfOp();
            if (inputs == null || inputs.size() != 3 || outputs == null || outputs.size() != 1) {
                return false;
            }
            String inputVar = inputs.get(0);
            String skipVar = inputs.get(1);
            String gammaVar = inputs.get(2);
            String skipOutVar = outputs.get(0);
            if (inputVar == null || skipVar == null || gammaVar == null || skipOutVar == null) {
                return false;
            }

            Variable inputMeta = sd.getVariables().get(inputVar);
            if (inputMeta == null || inputMeta.getInputsForOp() == null) {
                return false;
            }

            SameDiffOp duplicateAdd = null;
            String addOutVar = null;
            for (String consumerOpName : new ArrayList<>(inputMeta.getInputsForOp())) {
                if (consumerOpName == null || consumerOpName.equals(op.getName())) {
                    continue;
                }
                SameDiffOp cand = sd.getOps().get(consumerOpName);
                if (cand == null || !(cand.getOp() instanceof AddOp)) {
                    continue;
                }
                List<String> candInputs = cand.getInputsToOp();
                List<String> candOutputs = cand.getOutputsOfOp();
                if (candInputs == null || candInputs.size() != 2 || candOutputs == null || candOutputs.size() != 1) {
                    continue;
                }
                String a0 = candInputs.get(0);
                String a1 = candInputs.get(1);
                boolean samePair = (inputVar.equals(a0) && skipVar.equals(a1))
                        || (inputVar.equals(a1) && skipVar.equals(a0));
                if (!samePair) {
                    continue;
                }
                String candOut = candOutputs.get(0);
                if (candOut == null || candOut.equals(skipOutVar)
                        || candOut.equals(inputVar) || candOut.equals(skipVar) || candOut.equals(gammaVar)) {
                    continue;
                }
                duplicateAdd = cand;
                addOutVar = candOut;
                break;
            }

            if (duplicateAdd == null) {
                return false;
            }

            try {
                SDVariable inputSd = sd.getVariable(inputVar);
                SDVariable skipSd = sd.getVariable(skipVar);
                SDVariable gammaSd = sd.getVariable(gammaVar);
                if (inputSd == null || skipSd == null || gammaSd == null) {
                    return false;
                }
                if (inputSd.dataType() == null || !inputSd.dataType().isFPType()
                        || skipSd.dataType() != inputSd.dataType()) {
                    return false;
                }

                SkipRmsNorm fusedOp = new SkipRmsNorm(sd, inputSd, skipSd, gammaSd, null, skipNorm.getEpsilon(), 2);
                SDVariable[] fusedOuts = fusedOp.outputVariables();
                if (fusedOuts == null || fusedOuts.length != 2) {
                    return false;
                }

                OptimizationUtils.replaceOpInputsWith(sd, helper, skipOutVar, fusedOuts[0].name());
                OptimizationUtils.replaceOpInputsWith(sd, helper, addOutVar, fusedOuts[1].name());

                List<String> graphOutputs = sd.outputs();
                boolean skipWasOutput = graphOutputs != null && graphOutputs.remove(skipOutVar);
                boolean addWasOutput = graphOutputs != null && graphOutputs.remove(addOutVar);

                OptimizationUtils.removeOp(sd, helper, duplicateAdd.getName());
                OptimizationUtils.removeOp(sd, helper, op.getName());
                OptimizationUtils.removeVariable(sd, helper, addOutVar);
                OptimizationUtils.removeVariable(sd, helper, skipOutVar);

                sd.renameVariable(fusedOuts[0].name(), skipOutVar);
                sd.renameVariable(fusedOuts[1].name(), addOutVar);

                if (skipWasOutput) {
                    graphOutputs.add(skipOutVar);
                }
                if (addWasOutput) {
                    graphOutputs.add(addOutVar);
                }

                log.info("Fused duplicate residual add into 2-output skip_rms_norm: input={}, skip={}, normOut={}, hiddenOut={}",
                        inputVar, skipVar, skipOutVar, addOutVar);
                return true;
            } catch (Exception e) {
                log.debug("Failed to fuse duplicate skip add at op {}: {}", op.getName(), e.getMessage());
                return false;
            }
        }
    }

    /**
     * Fuse residual {@code h = add(x, skip)} followed by {@code rms_norm(h, gamma, eps)}
     * into a single {@code skip_rms_norm(x, skip, gamma, eps)} op (2 outputs when {@code h}
     * has other consumers or is a graph output, 1 output when {@code rms_norm} is its sole consumer).
     *
     * Strictly gated on proven same-shape, same-FP-dtype non-constant/non-variable activations
     * so broadcast bias adds are never fused into {@code skip_rms_norm}.
     */
    public static class FuseAddRmsNorm implements Optimizer {

        private static final Set<String> RESIDUAL_PRODUCER_OPS = new HashSet<>(Arrays.asList(
                "matmul", "mmul", "tensor_mmul", "ggml_qmatmul", "mlx_affine_linear",
                "modelopt_nvfp4_linear", "modelopt_fp8_linear", "xw_plus_b",
                "add", "skip_rms_norm", "rms_norm", "gather", "cast", "identity",
                "reshape", "reshape_no_copy", "swish_mul", "multiply", "dot_product_attention_v2",
                "onnx_multi_head_attention", "flash_attention", "grouped_query_attention"
        ));

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (op == null || op.getOp() == null || !(op.getOp() instanceof RmsNorm)) {
                return false;
            }
            RmsNorm rmsNorm = (RmsNorm) op.getOp();
            List<String> rmsInputs = op.getInputsToOp();
            List<String> rmsOutputs = op.getOutputsOfOp();
            if (rmsInputs == null || rmsInputs.size() != 2 || rmsOutputs == null || rmsOutputs.size() != 1) {
                return false;
            }
            String addOutVar = rmsInputs.get(0);
            String gammaVar = rmsInputs.get(1);
            String rmsOutVar = rmsOutputs.get(0);
            if (addOutVar == null || gammaVar == null || rmsOutVar == null) {
                return false;
            }

            Variable addOutMeta = sd.getVariables().get(addOutVar);
            if (addOutMeta == null || addOutMeta.getOutputOfOp() == null) {
                return false;
            }
            SameDiffOp addOp = sd.getOps().get(addOutMeta.getOutputOfOp());
            if (addOp == null || !(addOp.getOp() instanceof AddOp)) {
                return false;
            }
            List<String> addInputs = addOp.getInputsToOp();
            List<String> addOutputs = addOp.getOutputsOfOp();
            if (addInputs == null || addInputs.size() != 2 || addOutputs == null || addOutputs.size() != 1) {
                return false;
            }
            String xVar = addInputs.get(0);
            String skipVar = addInputs.get(1);
            if (xVar == null || skipVar == null || xVar.equals(rmsOutVar) || skipVar.equals(rmsOutVar)) {
                return false;
            }

            SDVariable xSd = sd.getVariable(xVar);
            SDVariable skipSd = sd.getVariable(skipVar);
            SDVariable addOutSd = sd.getVariable(addOutVar);
            SDVariable gammaSd = sd.getVariable(gammaVar);
            if (xSd == null || skipSd == null || addOutSd == null || gammaSd == null) {
                return false;
            }
            if (xSd.getVariableType() == VariableType.CONSTANT || xSd.getVariableType() == VariableType.VARIABLE
                    || skipSd.getVariableType() == VariableType.CONSTANT || skipSd.getVariableType() == VariableType.VARIABLE) {
                return false;
            }
            DataType xDt = xSd.dataType();
            if (xDt == null || !xDt.isFPType() || skipSd.dataType() != xDt || addOutSd.dataType() != xDt) {
                return false;
            }
            if (gammaSd.dataType() == null || !gammaSd.dataType().isFPType()) {
                return false;
            }
            if (!isProvenNonBroadcastResidualPair(sd, xSd, skipSd)) {
                return false;
            }

            // Do not fuse if another RmsNorm also directly consumes addOutVar (keep canonical single rewrite).
            List<String> addConsumers = addOutMeta.getInputsForOp();
            boolean addIsGraphOutput = sd.outputs() != null && sd.outputs().contains(addOutVar);
            boolean needHiddenOutput = addIsGraphOutput;
            if (addConsumers != null) {
                for (String c : addConsumers) {
                    if (!op.getName().equals(c)) {
                        needHiddenOutput = true;
                        break;
                    }
                }
            }

            try {
                int outCount = needHiddenOutput ? 2 : 1;
                SkipRmsNorm fusedOp = new SkipRmsNorm(sd, xSd, skipSd, gammaSd, null, rmsNorm.getEpsilon(), outCount);
                SDVariable[] fusedOuts = fusedOp.outputVariables();
                if (fusedOuts == null || fusedOuts.length != outCount) {
                    return false;
                }

                OptimizationUtils.replaceOpInputsWith(sd, helper, rmsOutVar, fusedOuts[0].name());
                if (needHiddenOutput) {
                    OptimizationUtils.replaceOpInputsWith(sd, helper, addOutVar, fusedOuts[1].name());
                }

                List<String> graphOutputs = sd.outputs();
                boolean rmsWasOutput = graphOutputs != null && graphOutputs.remove(rmsOutVar);
                boolean addWasOutput = graphOutputs != null && graphOutputs.remove(addOutVar);

                OptimizationUtils.removeOp(sd, helper, op.getName());
                OptimizationUtils.removeOp(sd, helper, addOp.getName());
                OptimizationUtils.removeVariable(sd, helper, rmsOutVar);
                OptimizationUtils.removeVariable(sd, helper, addOutVar);

                sd.renameVariable(fusedOuts[0].name(), rmsOutVar);
                if (needHiddenOutput) {
                    sd.renameVariable(fusedOuts[1].name(), addOutVar);
                }

                if (rmsWasOutput) {
                    graphOutputs.add(rmsOutVar);
                }
                if (addWasOutput && needHiddenOutput) {
                    graphOutputs.add(addOutVar);
                }

                log.info("Fused Add+RmsNorm into {}-output skip_rms_norm: x={}, skip={}, normOut={}, hiddenOut={}",
                        outCount, xVar, skipVar, rmsOutVar, needHiddenOutput ? addOutVar : "<elided>");
                return true;
            } catch (Exception e) {
                log.debug("Failed to fuse Add+RmsNorm at op {}: {}", op.getName(), e.getMessage());
                return false;
            }
        }

        private static final Set<String> LINEAR_PROJECTION_OPS = new HashSet<>(Arrays.asList(
                "matmul", "mmul", "tensor_mmul", "ggml_qmatmul", "mlx_affine_linear",
                "modelopt_nvfp4_linear", "modelopt_fp8_linear", "xw_plus_b"
        ));

        private boolean isProvenNonBroadcastResidualPair(SameDiff sd, SDVariable x, SDVariable skip) {
            long[] xShape = x.getShape();
            long[] sShape = skip.getShape();
            if (xShape != null && sShape != null) {
                if (xShape.length < 2 || !Arrays.equals(xShape, sShape)) {
                    return false;
                }
                boolean allStatic = true;
                for (int i = 0; i < xShape.length; i++) {
                    if (xShape[i] == 0) {
                        return false;
                    }
                    if (xShape[i] < 0) {
                        allStatic = false;
                    }
                }
                if (allStatic) {
                    return true;
                }
            }
            // Dynamic/unknown shapes: require safe non-broadcast activation producers on both sides
            // and a linear projection on at least one branch (standard transformer residual add).
            return isSafeResidualSource(sd, x) && isSafeResidualSource(sd, skip)
                    && (isLinearProjectionBranch(sd, x) || isLinearProjectionBranch(sd, skip));
        }

        private boolean isLinearProjectionBranch(SameDiff sd, SDVariable v) {
            String cur = v.name();
            for (int depth = 0; depth < 3 && cur != null; depth++) {
                Variable meta = sd.getVariables().get(cur);
                if (meta == null || meta.getOutputOfOp() == null) {
                    return false;
                }
                SameDiffOp producer = sd.getOps().get(meta.getOutputOfOp());
                if (producer == null || producer.getOp() == null) {
                    return false;
                }
                String opName = producer.getOp().opName();
                if (LINEAR_PROJECTION_OPS.contains(opName)) {
                    return true;
                }
                if (("cast".equals(opName) || "identity".equals(opName)
                        || "rms_norm".equals(opName) || "layer_norm".equals(opName))
                        && producer.getInputsToOp() != null && !producer.getInputsToOp().isEmpty()) {
                    cur = producer.getInputsToOp().get(0);
                    continue;
                }
                return false;
            }
            return false;
        }

        private boolean isSafeResidualSource(SameDiff sd, SDVariable v) {
            if (v.getVariableType() == VariableType.PLACEHOLDER) {
                long[] sh = v.getShape();
                return sh != null && sh.length >= 2;
            }
            Variable meta = sd.getVariables().get(v.name());
            if (meta == null || meta.getOutputOfOp() == null) {
                return false;
            }
            SameDiffOp producer = sd.getOps().get(meta.getOutputOfOp());
            if (producer == null || producer.getOp() == null) {
                return false;
            }
            String opName = producer.getOp().opName();
            if (!RESIDUAL_PRODUCER_OPS.contains(opName)) {
                return false;
            }
            if ("add".equals(opName) || "multiply".equals(opName)) {
                // Reject scalar/broadcast arithmetic outputs if statically known rank < 2.
                long[] sh = v.getShape();
                return sh == null || sh.length >= 2;
            }
            return true;
        }
    }

    /**
     * Fuses Gated RMSNorm (+ optional trailing output cast) on CUDA and CPU backends:
     *
     * <pre>
     *   norm = rms_norm(x, gamma, eps)
     *   gated = swish_mul(z, norm)
     *   [out = cast(gated, HALF|BFLOAT16|FLOAT)]
     * =&gt;
     *   out = rms_norm(x, gamma, z, eps, iArgs=[1, outDtypeCode])
     * </pre>
     *
     * Eliminates the intermediate normalized tensor round-trip and trailing swish_mul+cast
     * kernel (18 kernels + 720 KB/step of global memory traffic on Qwen3.5-0.8B).
     */
    public static class FuseRmsNormGated implements Optimizer {

        private static final Set<Class<? extends DifferentialFunction>> APPLICABLE_OPS =
                Collections.singleton(SwishMul.class);

        private static final boolean SUPPORTED_BACKEND;
        static {
            String backend = null;
            try {
                backend = Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend");
            } catch (Exception ignored) {
                // Keep false if backend info is unavailable.
            }
            SUPPORTED_BACKEND = "CUDA".equalsIgnoreCase(backend) || "CPU".equalsIgnoreCase(backend);
        }

        @Override
        public Set<Class<? extends DifferentialFunction>> getApplicableOpTypes() {
            return APPLICABLE_OPS;
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp swishOp,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (!SUPPORTED_BACKEND || !(swishOp.getOp() instanceof SwishMul)) {
                return false;
            }
            List<String> swishInputs = swishOp.getInputsToOp();
            List<String> swishOutputs = swishOp.getOutputsOfOp();
            if (swishInputs == null || swishInputs.size() != 2 || swishOutputs == null || swishOutputs.size() != 1) {
                return false;
            }
            // swish_mul(z, normOut) computes swish(z) * normOut.
            String gateName = swishInputs.get(0);
            String normOutName = swishInputs.get(1);
            String swishOutName = swishOutputs.get(0);

            List<String> graphOutputs = sd.outputs();
            if (graphOutputs != null && graphOutputs.contains(normOutName)) {
                return false;
            }
            Variable normOutVar = helper != null ? helper.getVariable(normOutName) : sd.getVariables().get(normOutName);
            if (normOutVar == null || normOutVar.getOutputOfOp() == null) {
                return false;
            }
            List<String> normUsers = normOutVar.getInputsForOp();
            if (normUsers == null || normUsers.size() != 1 || !swishOp.getName().equals(normUsers.get(0))) {
                return false;
            }
            SameDiffOp rmsOp = helper != null
                    ? helper.getOp(normOutVar.getOutputOfOp())
                    : sd.getOps().get(normOutVar.getOutputOfOp());
            if (rmsOp == null || !(rmsOp.getOp() instanceof RmsNorm)) {
                return false;
            }
            List<String> rmsInputs = rmsOp.getInputsToOp();
            List<String> rmsOutputs = rmsOp.getOutputsOfOp();
            if (rmsInputs == null || rmsInputs.size() != 2 || rmsOutputs == null || rmsOutputs.size() != 1) {
                return false;
            }
            String xName = rmsInputs.get(0);
            String gammaName = rmsInputs.get(1);
            SDVariable xVar = sd.getVariable(xName);
            SDVariable gammaVar = sd.getVariable(gammaName);
            SDVariable gateVar = sd.getVariable(gateName);
            if (xVar == null || gammaVar == null || gateVar == null) {
                return false;
            }
            if (!xVar.dataType().isFPType() || !gammaVar.dataType().isFPType()
                    || gateVar.dataType() != xVar.dataType()) {
                return false;
            }
            long[] xShape = xVar.getShape();
            long[] zShape = gateVar.getShape();
            if (xShape != null && zShape != null && !Arrays.equals(xShape, zShape)) {
                return false;
            }

            // Optionally fold a sole-consumer trailing Cast(HALF|BFLOAT16|FLOAT) into the fused kernel.
            SameDiffOp castOp = null;
            String finalOutName = swishOutName;
            int outDtypeCode = 0;
            if (graphOutputs == null || !graphOutputs.contains(swishOutName)) {
                Variable swishOutVar = helper != null ? helper.getVariable(swishOutName) : sd.getVariables().get(swishOutName);
                if (swishOutVar != null && swishOutVar.getInputsForOp() != null && swishOutVar.getInputsForOp().size() == 1) {
                    String nextOpName = swishOutVar.getInputsForOp().get(0);
                    SameDiffOp nextOp = helper != null ? helper.getOp(nextOpName) : sd.getOps().get(nextOpName);
                    if (nextOp != null && nextOp.getOp() instanceof Cast
                            && nextOp.getInputsToOp() != null && nextOp.getInputsToOp().size() == 1
                            && nextOp.getOutputsOfOp() != null && nextOp.getOutputsOfOp().size() == 1) {
                        String candOutName = nextOp.getOutputsOfOp().get(0);
                        SDVariable candOut = sd.getVariable(candOutName);
                        if (candOut != null) {
                            DataType targetDt = candOut.dataType();
                            int code = targetDt == DataType.HALF ? 1
                                    : (targetDt == DataType.BFLOAT16 ? 2
                                    : (targetDt == DataType.FLOAT ? 3 : 0));
                            if (code != 0) {
                                castOp = nextOp;
                                finalOutName = candOutName;
                                outDtypeCode = targetDt == xVar.dataType() ? 0 : code;
                            }
                        }
                    }
                }
            }

            RmsNorm rmsFn = (RmsNorm) rmsOp.getOp();
            double eps = rmsFn.numTArguments() > 0 ? rmsFn.getTArgument(0) : rmsFn.getEpsilon();

            SDVariable fusedOut = new RmsNorm(sd, xVar, gammaVar, gateVar, eps, 1, outDtypeCode).outputVariable();
            String tempOutName = fusedOut.name();

            OptimizationUtils.replaceOpInputsWith(sd, helper, finalOutName, tempOutName);
            boolean wasGraphOutput = graphOutputs != null && graphOutputs.remove(finalOutName);

            if (castOp != null) {
                OptimizationUtils.removeOp(sd, helper, castOp.getName());
                OptimizationUtils.removeVariable(sd, helper, finalOutName);
            }
            OptimizationUtils.removeOp(sd, helper, swishOp.getName());
            OptimizationUtils.removeVariable(sd, helper, swishOutName);
            OptimizationUtils.removeOp(sd, helper, rmsOp.getName());
            OptimizationUtils.removeVariable(sd, helper, normOutName);

            sd.renameVariable(tempOutName, finalOutName);
            if (helper != null) {
                helper.updateVariable(tempOutName, null);
                helper.updateVariable(finalOutName, sd.getVariables().get(finalOutName));
            }
            if (wasGraphOutput) {
                graphOutputs.add(finalOutName);
            }

            log.debug("FuseRmsNormGated: fused rms_norm '{}' + swish_mul '{}'{} -> rms_norm(gated, outCode={})",
                    rmsOp.getName(), swishOp.getName(),
                    castOp != null ? (" + cast '" + castOp.getName() + "'") : "", outDtypeCode);
            return true;
        }
    }

    private static class RmsNormMatch {
        String xVar;
        String gammaVar;
        double epsilon;
        final Set<String> opsToRemove = new LinkedHashSet<>();
        final Set<String> varsToRemove = new LinkedHashSet<>();
    }
}
