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
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.ArrayHolder;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.autodiff.samediff.optimize.OptimizationHelper;
import org.nd4j.autodiff.samediff.optimize.Optimizer;
import org.nd4j.autodiff.samediff.serde.FlatBuffersMapper;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.reduce.TensorMmul;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast;
import org.nd4j.linalg.factory.Nd4j;

import java.util.*;

/**
 * Horizontal fusion optimizations: batching multiple independent ops of the same type.
 *
 * Primary pattern: Parallel Matmul Fusion
 * When multiple matmuls share the same activation input but use different constant weight matrices,
 * fuse them into a single matmul with concatenated weights, then split the output.
 *
 * Example (Q/K/V projections in attention):
 *   Q = matmul(X, Wq)    [X: (B,D), Wq: (D,Hq)]
 *   K = matmul(X, Wk)    [X: (B,D), Wk: (D,Hk)]
 *   V = matmul(X, Wv)    [X: (B,D), Wv: (D,Hv)]
 * Becomes:
 *   QKV = matmul(X, concat(Wq, Wk, Wv, axis=1))  [X: (B,D), W: (D, Hq+Hk+Hv)]
 *   Q = slice(QKV, 0, Hq)
 *   K = slice(QKV, Hq, Hk)
 *   V = slice(QKV, Hq+Hk, Hv)
 */
@Slf4j
public class HorizontalFusionOptimizations extends BaseOptimizerSet {

    /**
     * Fuses parallel matmuls that share the same activation input.
     *
     * Requirements:
     * 1. Two or more Mmul ops share the exact same first input (activation)
     * 2. The second input (weight) to each matmul is a CONSTANT
     * 3. All weight matrices have compatible inner dimensions (same D)
     * 4. No transpose flags on the matmul (simple matmul(X, W) pattern)
     *
     * The optimizer anchors on the FIRST Mmul found for a given shared input,
     * scans the full op list for siblings, and fuses the group in one shot.
     */
    public static class FuseParallelMatmuls implements Optimizer {

        @Override
        public Set<Class<? extends DifferentialFunction>> getApplicableOpTypes() {
            return Collections.singleton(Mmul.class);
        }

        /** Matches QuantizedLinear.SERIAL_K_CONTIGUOUS_MAX_OUTPUTS (ADR 0122). */
        private static final long SERIAL_K_CONTIGUOUS_MAX_OUTPUTS = 1024L;

        private static final class ResolvedWeight {
            final String weightVarName;
            final INDArray array;
            /** True when stored as [N, K] (either via transposeB=true or permute(W, 1, 0)). */
            final boolean kContiguous;
            /** Non-null when the matmul consumed a rank-2 permute/transpose view of the weight. */
            final String permuteVarName;
            final String permuteOpName;

            ResolvedWeight(String weightVarName, INDArray array, boolean kContiguous,
                           String permuteVarName, String permuteOpName) {
                this.weightVarName = weightVarName;
                this.array = array;
                this.kContiguous = kContiguous;
                this.permuteVarName = permuteVarName;
                this.permuteOpName = permuteOpName;
            }
        }

        private static final class SoleCast {
            final String castOpName;
            final String castOutputVarName;
            final DataType targetDtype;

            SoleCast(String castOpName, String castOutputVarName, DataType targetDtype) {
                this.castOpName = castOpName;
                this.castOutputVarName = castOutputVarName;
                this.targetDtype = targetDtype;
            }
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (!(op.getOp() instanceof Mmul)) return false;

            List<String> inputs = op.getInputsToOp();
            if (inputs == null || inputs.size() != 2) return false;
            List<String> outputs = op.getOutputsOfOp();
            if (outputs == null || outputs.isEmpty()) return false;

            String activationVar = inputs.get(0);
            String weightInputVar = inputs.get(1);

            Mmul mmul = (Mmul) op.getOp();
            if (!isFusionEligible(mmul)) return false;

            ResolvedWeight anchorResolved = resolveWeight(sd, helper, constantArrays, variablesArrays,
                    weightInputVar, isTransposeB(mmul));
            if (anchorResolved == null) return false;

            INDArray anchorWeight = anchorResolved.array;
            long innerDim = anchorResolved.kContiguous ? anchorWeight.shape()[1] : anchorWeight.shape()[0];
            Mmul.Arithmetic anchorArithmetic = mmul.arithmetic();
            DataType anchorOutputDtype = explicitOutputDtype(mmul);
            DataType anchorWeightDtype = anchorWeight.dataType();
            SoleCast anchorCast = soleConsumerCast(sd, helper, outputs.get(0));
            DataType anchorCastDtype = anchorCast != null ? anchorCast.targetDtype : null;

            // Find all compatible sibling Mmul ops sharing the same activation input, arithmetic policy,
            // output dtype, and sole-consumer cast dtype (so [matmul, cast] epilogue fusion is preserved
            // by hoisting the single cast before strided_slice rather than splitting matmul from cast).
            Variable av = helper.getVariable(activationVar);
            if (av == null) av = sd.getVariables().get(activationVar);
            if (av == null || av.getInputsForOp() == null) return false;

            List<SameDiffOp> siblings = new ArrayList<>();
            List<ResolvedWeight> siblingWeights = new ArrayList<>();
            List<String> siblingOutputVars = new ArrayList<>();
            List<SoleCast> siblingCasts = new ArrayList<>();
            List<Long> siblingOutputWidths = new ArrayList<>();

            for (String consumerOpName : av.getInputsForOp()) {
                SameDiffOp consumerOp = sd.getOps().get(consumerOpName);
                if (consumerOp == null) continue;
                if (!(consumerOp.getOp() instanceof Mmul)) continue;
                Mmul sibMmul = (Mmul) consumerOp.getOp();
                if (!isFusionEligible(sibMmul)) continue;
                if (sibMmul.arithmetic() != anchorArithmetic) continue;
                if (!Objects.equals(explicitOutputDtype(sibMmul), anchorOutputDtype)) continue;

                List<String> sibInputs = consumerOp.getInputsToOp();
                if (sibInputs == null || sibInputs.size() != 2) continue;
                if (!sibInputs.get(0).equals(activationVar)) continue;

                List<String> sibOutputs = consumerOp.getOutputsOfOp();
                if (sibOutputs == null || sibOutputs.isEmpty()) continue;

                SoleCast sibCast = soleConsumerCast(sd, helper, sibOutputs.get(0));
                DataType sibCastDtype = sibCast != null ? sibCast.targetDtype : null;
                if (!Objects.equals(sibCastDtype, anchorCastDtype)) continue;

                ResolvedWeight sibResolved = resolveWeight(sd, helper, constantArrays, variablesArrays,
                        sibInputs.get(1), isTransposeB(sibMmul));
                if (sibResolved == null) continue;

                INDArray w = sibResolved.array;
                if (w.dataType() != anchorWeightDtype) continue;
                long wInner = sibResolved.kContiguous ? w.shape()[1] : w.shape()[0];
                long wOut = sibResolved.kContiguous ? w.shape()[0] : w.shape()[1];
                if (wInner != innerDim || wOut <= 0) continue;

                siblings.add(consumerOp);
                siblingWeights.add(sibResolved);
                siblingOutputVars.add(sibOutputs.get(0));
                siblingCasts.add(sibCast);
                siblingOutputWidths.add(wOut);
            }

            // Need at least 2 matmuls in this compatibility group to fuse
            if (siblings.size() < 2) return false;

            // Only fuse if the anchor op is the first in the group (avoid double-processing)
            if (!siblings.get(0).getName().equals(op.getName())) return false;

            long totalOutputWidth = 0;
            boolean allKContig = true;
            boolean anyKContig = false;
            long[] outputWidths = new long[siblings.size()];
            for (int i = 0; i < siblings.size(); i++) {
                outputWidths[i] = siblingOutputWidths.get(i);
                totalOutputWidth += outputWidths[i];
                if (siblingWeights.get(i).kContiguous) {
                    anyKContig = true;
                } else {
                    allKContig = false;
                }
            }

            // Determine output rank from sibling matmul outputs — these have known shapes
            // at execution time and their rank equals the activation rank.
            // This is more reliable than unconstrained BFS.
            int outRank = -1;
            for (String sibOut : siblingOutputVars) {
                SDVariable ov = sd.getVariable(sibOut);
                if (ov != null) {
                    long[] oShape = ov.getShape();
                    if (oShape != null && oShape.length > 0) {
                        outRank = oShape.length;
                        break;
                    }
                }
            }
            // Fallback to strictly rank-preserving backward trace if no sibling output has known shape
            if (outRank < 0) {
                outRank = resolveRankSafe(sd, constantArrays, variablesArrays, activationVar, anchorWeight);
            }
            if (outRank < 0) {
                log.debug("Horizontal fusion: skipping group for '{}' — cannot determine activation rank", activationVar);
                return false;
            }

            // For SERIAL_FMA, CUDA's coalesced shared-memory K-slab PTX emitter (emitCudaSerialMatmulPtx)
            // requires B stored K-contiguous ([N, K], stride(K)==1, stride(N)>1) via transposeB=true.
            // Preserve K-contiguous [sum(N), K] storage whenever any SERIAL_FMA sibling is already
            // K-contiguous (e.g. GGUF permute(W,1,0) or transposeB=true) so all fused matmuls stay on
            // the 16-byte coalesced PTX kernel with zero permute ops.
            boolean fusedTransposeB = (anchorArithmetic == Mmul.Arithmetic.SERIAL_FMA && anyKContig)
                    || (allKContig && totalOutputWidth <= SERIAL_K_CONTIGUOUS_MAX_OUTPUTS);

            // All checks passed — apply the fusion
            log.debug("Horizontal fusion: fusing {} parallel {} matmuls (transposeB={}, outWidth={}) on shared input '{}'",
                    siblings.size(), anchorArithmetic, fusedTransposeB, totalOutputWidth, activationVar);

            // 1. Concatenate weight matrices in the chosen storage orientation
            INDArray fusedWeight;
            List<INDArray> tempTransposed = new ArrayList<>();
            try {
                if (fusedTransposeB) {
                    INDArray[] rows = new INDArray[siblings.size()];
                    for (int i = 0; i < siblings.size(); i++) {
                        ResolvedWeight rw = siblingWeights.get(i);
                        if (rw.kContiguous) {
                            rows[i] = rw.array;
                        } else {
                            INDArray nk = rw.array.transpose().dup('c');
                            tempTransposed.add(nk);
                            rows[i] = nk;
                        }
                    }
                    fusedWeight = Nd4j.concat(0, rows);
                } else {
                    INDArray[] cols = new INDArray[siblings.size()];
                    for (int i = 0; i < siblings.size(); i++) {
                        ResolvedWeight rw = siblingWeights.get(i);
                        if (rw.kContiguous) {
                            INDArray kn = rw.array.transpose().dup('c');
                            tempTransposed.add(kn);
                            cols[i] = kn;
                        } else {
                            cols[i] = rw.array;
                        }
                    }
                    fusedWeight = Nd4j.concat(1, cols);
                }
            } finally {
                for (INDArray tmp : tempTransposed) {
                    if (!tmp.wasClosed()) {
                        try {
                            tmp.setCloseable(true);
                            tmp.close();
                        } catch (Exception ignored) {
                            // best-effort release of temporary transposed copy
                        }
                    }
                }
            }
            String fusedWeightName = activationVar + "_hfused_weight";
            // Ensure unique name
            int suffix = 0;
            while (sd.hasVariable(fusedWeightName)) {
                fusedWeightName = activationVar + "_hfused_weight_" + (suffix++);
            }
            sd.constant(fusedWeightName, fusedWeight);

            // 2. Create single fused matmul preserving exact arithmetic policy, transposeB, and output dtype
            String fusedMmulOutName = activationVar + "_hfused_mmul";
            suffix = 0;
            while (sd.hasVariable(fusedMmulOutName)) {
                fusedMmulOutName = activationVar + "_hfused_mmul_" + (suffix++);
            }
            SDVariable actSdVar = sd.getVariable(activationVar);
            SDVariable weightSdVar = sd.getVariable(fusedWeightName);
            if (anchorArithmetic == Mmul.Arithmetic.LEGACY && anchorOutputDtype == null && !fusedTransposeB) {
                sd.mmul(fusedMmulOutName, actSdVar, weightSdVar);
            } else {
                MMulTranspose fusedMt = MMulTranspose.builder().transposeB(fusedTransposeB).build();
                SDVariable fusedOut;
                if (anchorArithmetic == Mmul.Arithmetic.SERIAL_FMA && anchorOutputDtype != null) {
                    fusedOut = new Mmul(sd, actSdVar, weightSdVar, fusedMt, anchorArithmetic, anchorOutputDtype)
                            .outputVariable();
                } else if (anchorArithmetic == Mmul.Arithmetic.SERIAL_FMA) {
                    fusedOut = new Mmul(sd, actSdVar, weightSdVar, fusedMt, anchorArithmetic).outputVariable();
                } else {
                    fusedOut = new Mmul(sd, actSdVar, weightSdVar, fusedMt).outputVariable();
                }
                fusedOut.rename(fusedMmulOutName);
            }

            // 2b. If every sibling feeds a sole cast to the same target dtype, hoist one cast before
            // the slices so [fused_matmul, cast] fuses into a single epilogue kernel (_s0_matmul_cast).
            SDVariable sliceSourceVar = sd.getVariable(fusedMmulOutName);
            if (anchorCastDtype != null) {
                String fusedCastOutName = fusedMmulOutName + "_cast";
                suffix = 0;
                while (sd.hasVariable(fusedCastOutName)) {
                    fusedCastOutName = fusedMmulOutName + "_cast_" + (suffix++);
                }
                sliceSourceVar = sd.castTo(fusedCastOutName, sliceSourceVar, anchorCastDtype);
            }

            // 3. Create slice ops with temporary names (properly registered in graph)
            List<String> sliceTempNames = new ArrayList<>();
            long offset = 0;
            for (int i = 0; i < siblings.size(); i++) {
                SoleCast sibCast = siblingCasts.get(i);
                String targetOutputName = sibCast != null ? sibCast.castOutputVarName : siblingOutputVars.get(i);
                long width = outputWidths[i];

                String tempSliceName = targetOutputName + "__hfslice";
                suffix = 0;
                while (sd.hasVariable(tempSliceName)) {
                    tempSliceName = targetOutputName + "__hfslice_" + (suffix++);
                }
                sliceTempNames.add(tempSliceName);

                // Slice along the last dimension of the fused matmul (or hoisted cast) output.
                long[] beginArr = new long[outRank];
                long[] endArr = new long[outRank];
                long[] strideArr = new long[outRank];
                Arrays.fill(strideArr, 1L);
                beginArr[outRank - 1] = offset;
                endArr[outRank - 1] = offset + width;
                // Mask all leading dims (not the last one) for full passthrough
                int leadingMask = (1 << (outRank - 1)) - 1;

                sd.stridedSlice(tempSliceName, sliceSourceVar, beginArr, endArr, strideArr,
                        leadingMask, leadingMask, 0, 0, 0);

                offset += width;
            }

            // 4. Replace consumers, remove old ops/vars, rename slices to original names
            for (int i = 0; i < siblings.size(); i++) {
                String origMmulOutput = siblingOutputVars.get(i);
                SoleCast sibCast = siblingCasts.get(i);
                String replacedOutput = sibCast != null ? sibCast.castOutputVarName : origMmulOutput;
                String tempSliceName = sliceTempNames.get(i);

                // Redirect all consumers of the replaced output to the slice
                OptimizationUtils.replaceOpInputsWith(sd, helper, replacedOutput, tempSliceName);

                // Temporarily remove from graph outputs so removeOp/removeVariable succeed
                List<String> graphOutputs = sd.outputs();
                boolean wasOutput = graphOutputs != null && graphOutputs.remove(replacedOutput);

                // Remove hoisted per-sibling cast op first if present
                if (sibCast != null) {
                    OptimizationUtils.removeOp(sd, helper, sibCast.castOpName);
                    OptimizationUtils.removeVariable(sd, helper, sibCast.castOutputVarName);
                }

                // Remove the original matmul op and its output variable
                OptimizationUtils.removeOp(sd, helper, siblings.get(i).getName());
                OptimizationUtils.removeVariable(sd, helper, origMmulOutput);

                // Clean up unwrapped permute/transpose view and underlying static weight if no other consumers remain
                ResolvedWeight rw = siblingWeights.get(i);
                if (rw.permuteVarName != null) {
                    Variable permVar = helper.getVariable(rw.permuteVarName);
                    if (permVar == null) permVar = sd.getVariables().get(rw.permuteVarName);
                    boolean permIsGraphOutput = graphOutputs != null && graphOutputs.contains(rw.permuteVarName);
                    if (permVar != null && !permIsGraphOutput
                            && (permVar.getInputsForOp() == null || permVar.getInputsForOp().isEmpty())) {
                        OptimizationUtils.removeOp(sd, helper, rw.permuteOpName);
                        OptimizationUtils.removeVariable(sd, helper, rw.permuteVarName);
                    }
                }
                String wName = rw.weightVarName;
                Variable wVar = helper.getVariable(wName);
                if (wVar == null) wVar = sd.getVariables().get(wName);
                boolean wIsGraphOutput = graphOutputs != null && graphOutputs.contains(wName);
                if (wVar != null && !wIsGraphOutput
                        && (wVar.getInputsForOp() == null || wVar.getInputsForOp().isEmpty())) {
                    VariableType wType = wVar.getVariable().getVariableType();
                    INDArray oldWeight = rw.array;
                    OptimizationUtils.removeVariable(sd, helper, wName);
                    if (wType == VariableType.CONSTANT && constantArrays != null) {
                        constantArrays.removeArray(wName);
                    } else if (wType == VariableType.VARIABLE && variablesArrays != null) {
                        variablesArrays.removeArray(wName);
                    }
                    if (oldWeight != null && !oldWeight.wasClosed()
                            && !isArrayReferenced(constantArrays, oldWeight)
                            && !isArrayReferenced(variablesArrays, oldWeight)) {
                        try {
                            oldWeight.setCloseable(true);
                            oldWeight.close();
                        } catch (Exception ignored) {
                            // best-effort release of superseded weight copy
                        }
                    }
                }

                // Rename slice to original output name so downstream name-based lookups work
                sd.renameVariable(tempSliceName, replacedOutput);

                // Restore in graph outputs with the original name
                if (wasOutput) {
                    graphOutputs.add(replacedOutput);
                }
            }

            return true;
        }

        private SoleCast soleConsumerCast(SameDiff sd, OptimizationHelper helper, String varName) {
            List<String> graphOutputs = sd.outputs();
            if (graphOutputs != null && graphOutputs.contains(varName)) return null;
            Variable v = helper.getVariable(varName);
            if (v == null) v = sd.getVariables().get(varName);
            if (v == null || v.getInputsForOp() == null || v.getInputsForOp().size() != 1) return null;
            String consumerName = v.getInputsForOp().get(0);
            SameDiffOp consumerOp = sd.getOps().get(consumerName);
            if (consumerOp == null || !(consumerOp.getOp() instanceof Cast)) return null;
            List<String> castOuts = consumerOp.getOutputsOfOp();
            if (castOuts == null || castOuts.size() != 1) return null;
            Cast cast = (Cast) consumerOp.getOp();
            DataType dst = null;
            if (cast.numIArguments() > 0) {
                dst = FlatBuffersMapper.getDataTypeFromByte(cast.getIArgument(0).byteValue());
            } else {
                SDVariable outVar = sd.getVariable(castOuts.get(0));
                if (outVar != null) dst = outVar.dataType();
            }
            if (dst == null || dst == DataType.UNKNOWN) return null;
            return new SoleCast(consumerName, castOuts.get(0), dst);
        }

        private ResolvedWeight resolveWeight(SameDiff sd, OptimizationHelper helper,
                                             ArrayHolder constantArrays, ArrayHolder variablesArrays,
                                             String inputVarName, boolean transposeB) {
            Variable wv = helper.getVariable(inputVarName);
            if (wv == null) wv = sd.getVariables().get(inputVarName);
            if (wv == null) return null;
            if (isStaticWeight(wv)) {
                INDArray arr = getWeightArray(sd, constantArrays, variablesArrays, inputVarName);
                if (arr == null || arr.rank() != 2 || !arr.dataType().isFPType()) return null;
                return new ResolvedWeight(inputVarName, arr, transposeB, null, null);
            }
            // Unwrap rank-2 permute(W, 1, 0) / transpose(W) over a static weight W ([N, K] K-contiguous)
            if (!transposeB && wv.getOutputOfOp() != null) {
                SameDiffOp producerOp = sd.getOps().get(wv.getOutputOfOp());
                if (producerOp != null && swapsRank2Axes(producerOp)) {
                    String rawWeightName = producerOp.getInputsToOp().get(0);
                    Variable rawWeightVar = helper.getVariable(rawWeightName);
                    if (rawWeightVar == null) rawWeightVar = sd.getVariables().get(rawWeightName);
                    if (isStaticWeight(rawWeightVar)) {
                        INDArray arr = getWeightArray(sd, constantArrays, variablesArrays, rawWeightName);
                        if (arr != null && arr.rank() == 2 && arr.dataType().isFPType()) {
                            return new ResolvedWeight(rawWeightName, arr, true, inputVarName, producerOp.getName());
                        }
                    }
                }
            }
            return null;
        }

        private static boolean swapsRank2Axes(SameDiffOp op) {
            DifferentialFunction function = op.getOp();
            if (!(function instanceof DynamicCustomOp)) return false;
            String name = function.opName();
            if (!"permute".equals(name) && !"transpose".equals(name)) return false;
            List<String> inputs = op.getInputsToOp();
            if (inputs == null || inputs.size() != 1) return false;
            long[] dims = ((DynamicCustomOp) function).iArgs();
            if (dims.length == 0) return "transpose".equals(name);
            return dims.length == 2 && dims[0] == 1 && dims[1] == 0;
        }

        private boolean isStaticWeight(Variable v) {
            if (v == null || v.getVariable() == null) return false;
            VariableType vt = v.getVariable().getVariableType();
            return vt == VariableType.CONSTANT || vt == VariableType.VARIABLE;
        }

        private boolean isFusionEligible(Mmul mmul) {
            // Disallow transposeA and transposeResult; allow transposeB (handled via layout orientation)
            if (mmul.numIArguments() > 0 && mmul.getIArgument(0) > 0) return false;  // transposeA
            if (mmul.numIArguments() > 2 && mmul.getIArgument(2) > 0) return false;  // transposeResult
            // Disallow non-default alpha/beta scaling
            if (mmul.numTArguments() > 0 && mmul.getTArgument(0) != 1.0) return false;
            if (mmul.numTArguments() > 1 && mmul.getTArgument(1) != 0.0) return false;
            return true;
        }

        private boolean isTransposeB(Mmul mmul) {
            return mmul.numIArguments() > 1 && mmul.getIArgument(1) > 0;
        }

        private DataType explicitOutputDtype(Mmul mmul) {
            DataType[] dArgs = mmul.dArgs();
            return (dArgs != null && dArgs.length > 0) ? dArgs[0] : null;
        }

        private static boolean isArrayReferenced(ArrayHolder holder, INDArray target) {
            if (holder == null) return false;
            for (String n : holder.arrayNames()) {
                INDArray live = holder.getArray(n);
                if (live == target || (live != null && live.data() != null && live.data() == target.data())) {
                    return true;
                }
            }
            return false;
        }

        private INDArray getWeightArray(SameDiff sd, ArrayHolder constantArrays,
                                        ArrayHolder variablesArrays, String varName) {
            INDArray arr = constantArrays != null ? constantArrays.getArray(varName) : null;
            if (arr != null) return arr;
            arr = variablesArrays != null ? variablesArrays.getArray(varName) : null;
            if (arr != null) return arr;
            try {
                return sd.getArrForVarName(varName);
            } catch (Exception e) {
                return null;
            }
        }

        /**
         * Sound backward rank resolution through strictly rank-preserving ops only.
         * Never crosses reshape/squeeze/expand_dims/reduction boundaries and never guesses.
         * Uses DFS cycle detection ({@code visiting}) + DAG memoization ({@code memo}) so
         * deep residual networks resolve in O(V) linear time instead of exponential time.
         */
        private int resolveRank(SameDiff sd, ArrayHolder constantArrays, ArrayHolder variablesArrays,
                                String varName, Set<String> visiting, Map<String, Integer> memo, int depth) {
            if (varName == null || depth > 4096) {
                return -1;
            }
            Integer cached = memo.get(varName);
            if (cached != null) {
                return cached;
            }
            if (!visiting.add(varName)) {
                return -1;
            }
            int result = -1;
            try {
                SDVariable directVar = sd.getVariable(varName);
                if (directVar != null) {
                    long[] shape = directVar.getShape();
                    if (shape != null && shape.length > 0) {
                        result = shape.length;
                        return result;
                    }
                    VariableType vt = directVar.getVariableType();
                    if (vt == VariableType.CONSTANT || vt == VariableType.VARIABLE) {
                        INDArray arr = getWeightArray(sd, constantArrays, variablesArrays, varName);
                        if (arr != null) {
                            result = arr.rank();
                            return result;
                        }
                    }
                }

                Variable internal = sd.getVariables().get(varName);
                if (internal == null || internal.getOutputOfOp() == null) {
                    return -1;
                }
                SameDiffOp producer = sd.getOps().get(internal.getOutputOfOp());
                if (producer == null || producer.getOp() == null) {
                    return -1;
                }
                List<String> inputs = producer.getInputsToOp();
                if (inputs == null || inputs.isEmpty()) {
                    return -1;
                }
                String opName = producer.getOp().opName();
                if (opName == null) {
                    return -1;
                }

                switch (opName) {
                    // Strictly rank-preserving on input[0]
                    case "skip_rms_norm":
                    case "rms_norm":
                    case "layer_norm":
                    case "fused_layer_norm":
                    case "batch_norm":
                    case "cast":
                    case "identity":
                    case "swish":
                    case "silu":
                    case "sigmoid":
                    case "relu":
                    case "gelu":
                    case "precise_gelu":
                    case "tanh":
                    case "elu":
                    case "selu":
                    case "softplus":
                    case "dropout":
                    case "fused_rope":
                    case "swish_mul":
                    case "clipbyvalue":
                    case "abs":
                    case "neg":
                    case "exp":
                    case "log":
                    case "sqrt":
                    case "rsqrt":
                    case "square":
                    case "slice":
                    case "permute":
                    case "transpose":
                        result = resolveRank(sd, constantArrays, variablesArrays, inputs.get(0), visiting, memo, depth + 1);
                        return result;

                    case "strided_slice": {
                        DifferentialFunction fn = producer.getOp();
                        if (fn instanceof CustomOp) {
                            long[] iArgs = ((CustomOp) fn).iArgs();
                            // Only rank-preserving when ellipsis, new_axis, and shrink_axis masks are all 0
                            if (iArgs != null && iArgs.length >= 5
                                    && iArgs[1] == 0 && iArgs[3] == 0 && iArgs[4] == 0) {
                                result = resolveRank(sd, constantArrays, variablesArrays, inputs.get(0), visiting, memo, depth + 1);
                                return result;
                            }
                        }
                        return -1;
                    }

                    case "matmul": {
                        if (inputs.size() == 2) {
                            INDArray w = getWeightArray(sd, constantArrays, variablesArrays, inputs.get(1));
                            if (w != null && w.rank() == 2) {
                                result = resolveRank(sd, constantArrays, variablesArrays, inputs.get(0), visiting, memo, depth + 1);
                                return result;
                            }
                        }
                        return -1;
                    }

                    case "add":
                    case "subtract":
                    case "multiply":
                    case "divide":
                    case "realdiv":
                    case "squaredsubtract": {
                        if (inputs.size() == 2) {
                            int r0 = resolveRank(sd, constantArrays, variablesArrays, inputs.get(0),
                                    visiting, memo, depth + 1);
                            int r1 = resolveRank(sd, constantArrays, variablesArrays, inputs.get(1),
                                    visiting, memo, depth + 1);
                            if (r0 >= 0 && r1 >= 0) {
                                result = Math.max(r0, r1);
                                return result;
                            }
                        }
                        return -1;
                    }

                    case "gather": {
                        if (inputs.size() >= 2) {
                            INDArray params = getWeightArray(sd, constantArrays, variablesArrays, inputs.get(0));
                            int rIdx = resolveRank(sd, constantArrays, variablesArrays, inputs.get(1),
                                    visiting, memo, depth + 1);
                            if (params != null && params.rank() >= 1 && rIdx > 0) {
                                result = params.rank() - 1 + rIdx;
                                return result;
                            }
                        }
                        return -1;
                    }

                    default:
                        return -1;
                }
            } finally {
                visiting.remove(varName);
                memo.put(varName, result);
            }
        }

        /**
         * resolveRank wrapper that returns -1 when rank cannot be determined.
         * Returns -1 to signal that fusion should be skipped (unknown rank makes
         * stridedSlice configuration unsafe — guessing 2 when truth is 3 causes
         * strided_slice end_index &gt; dimension errors at runtime).
         */
        private int resolveRankSafe(SameDiff sd, ArrayHolder constantArrays, ArrayHolder variablesArrays,
                                    String varName, INDArray weight) {
            int rank = resolveRank(sd, constantArrays, variablesArrays, varName, new HashSet<>(), new HashMap<>(), 0);
            if (rank <= 0) {
                return -1;  // unknown — caller must skip fusion
            }
            // matmul output can never be 1D — enforce minimum of 2
            return Math.max(rank, 2);
        }
    }
}
