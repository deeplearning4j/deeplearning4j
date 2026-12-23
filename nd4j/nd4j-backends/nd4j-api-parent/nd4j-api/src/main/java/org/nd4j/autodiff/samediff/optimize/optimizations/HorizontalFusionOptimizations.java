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
import org.nd4j.linalg.api.ops.impl.shape.Reshape;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast;
import org.nd4j.linalg.factory.Nd4j;

import java.util.*;

/**
 * Horizontal fusion optimizations: batching multiple independent ops of the same type.
 *
 * Primary patterns:
 * 1. Parallel Matmul Fusion:
 * When multiple matmuls share the same activation input but use different constant weight matrices,
 * fuse them into a single matmul with concatenated weights, then split the output.
 *
 * 2. Adjacent FusedRoPE Fusion:
 * When multiple FusedRoPE ops operate on contiguous adjacent last-axis slices of the same 3D
 * projection tensor (e.g. Q and K sliced from a fused QKV matmul) with identical RoPE parameters
 * and head dimension, fuse them into a single FusedRoPE launch over the combined heads and slice
 * the rotated outputs back.
 */
@Slf4j
public class HorizontalFusionOptimizations extends BaseOptimizerSet {

    @Override
    public List<Optimizer> getOptimizers() {
        // Deterministic ordering: fuse parallel Q/K/V matmuls first, then fuse Q/K cached RoPE
        // directly into onnx_multi_head_attention (eliminating 30 fused_rope launches + reshapes
        // in SmolDocling), and finally horizontally fuse any remaining adjacent FusedRoPE ops.
        return Arrays.asList(
                new FuseParallelMatmuls(),
                new FuseRoPEIntoOnnxMultiHeadAttention(),
                new FuseAdjacentFusedRoPE());
    }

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

            // Preserve K-contiguous [sum(N), K] storage (transposeB=true) whenever all siblings are
            // already K-contiguous (or any SERIAL_FMA sibling is K-contiguous):
            //  - Avoids multi-GB weight transposes during staging
            //  - Keeps cuBLAS TN layout (CUBLAS_OP_T, CUBLAS_OP_N) for prefill and coalesced
            //    K-contiguous OP_T reads for M=1 decode via CUDA's zero-copy col-major weight view
            //  - Keeps SERIAL_FMA on CUDA's coalesced shared-memory K-slab PTX emitter
            boolean fusedTransposeB = (anchorArithmetic == Mmul.Arithmetic.SERIAL_FMA && anyKContig)
                    || allKContig;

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
                if (anchorOutputDtype != null) {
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
                    List<INDArray> removed = new ArrayList<>();
                    if (wType == VariableType.CONSTANT && constantArrays != null) {
                        removed.addAll(constantArrays.removeAllCopies(wName));
                    } else if (wType == VariableType.VARIABLE && variablesArrays != null) {
                        removed.addAll(variablesArrays.removeAllCopies(wName));
                    }
                    if (oldWeight != null) {
                        removed.add(oldWeight);
                    }
                    OptimizationUtils.releaseIfUnreferenced(sd, removed);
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
                    // skip_rms_norm requires identical shapes for input[0] and input[1] (non-broadcasting
                    // residual add + RMSNorm), so either operand soundly determines the output rank.
                    case "skip_rms_norm": {
                        int r0 = resolveRank(sd, constantArrays, variablesArrays, inputs.get(0), visiting, memo, depth + 1);
                        if (r0 > 0) {
                            result = r0;
                            return result;
                        }
                        if (inputs.size() >= 2) {
                            result = resolveRank(sd, constantArrays, variablesArrays, inputs.get(1), visiting, memo, depth + 1);
                            return result;
                        }
                        return -1;
                    }

                    // Strictly rank-preserving on input[0]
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
                    case "concat":
                    case "fused_gemm_swiglu":
                    case "rms_norm_linear":
                    case "rms_norm_gated":
                    case "dot_product_attention_v2":
                    case "scaled_dot_product_attention":
                    case "sdpa":
                    case "fused_qk_norm_rope":
                    case "fused_elementwise_chain":
                        result = resolveRank(sd, constantArrays, variablesArrays, inputs.get(0), visiting, memo, depth + 1);
                        return result;

                    case "reshape":
                    case "reshape_no_copy": {
                        if (inputs.size() >= 2) {
                            result = resolveStaticShapeVectorLength(sd, constantArrays, variablesArrays,
                                    inputs.get(1), visiting, memo, depth + 1);
                            return result;
                        }
                        DifferentialFunction fn = producer.getOp();
                        if (fn instanceof CustomOp) {
                            long[] iArgs = ((CustomOp) fn).iArgs();
                            if (iArgs != null && iArgs.length > 0) {
                                int start = (iArgs[0] == Reshape.C_ORDER || iArgs[0] == Reshape.F_ORDER) ? 1 : 0;
                                int dims = iArgs.length - start;
                                if (dims > 0) {
                                    result = dims;
                                    return result;
                                }
                            }
                        }
                        return -1;
                    }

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
                            int wRank = (w != null)
                                    ? w.rank()
                                    : resolveRank(sd, constantArrays, variablesArrays, inputs.get(1), visiting, memo, depth + 1);
                            if (wRank == 2) {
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
         * Sound static length resolution for a 1D shape-vector tensor passed to {@code reshape(x, shape)}.
         * Returns the exact number of output dimensions when provable (known 1D shape, 1D constant array,
         * {@code stack(0, scalar...)} of scalar dimension expressions such as {@code size_at}, or
         * {@code shape_of(t)}), and -1 otherwise. Never guesses.
         */
        private int resolveStaticShapeVectorLength(SameDiff sd, ArrayHolder constantArrays,
                                                   ArrayHolder variablesArrays, String shapeVarName,
                                                   Set<String> visiting, Map<String, Integer> memo, int depth) {
            if (shapeVarName == null || depth > 4096) {
                return -1;
            }
            SDVariable sv = sd.getVariable(shapeVarName);
            if (sv != null) {
                long[] shape = sv.getShape();
                if (shape != null && shape.length == 1 && shape[0] > 0) {
                    return (int) shape[0];
                }
                VariableType vt = sv.getVariableType();
                if (vt == VariableType.CONSTANT || vt == VariableType.VARIABLE) {
                    INDArray arr = getWeightArray(sd, constantArrays, variablesArrays, shapeVarName);
                    if (arr != null && arr.rank() == 1 && arr.length() > 0) {
                        return (int) arr.length();
                    }
                }
            }
            Variable internal = sd.getVariables().get(shapeVarName);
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
            if ("stack".equals(opName) || "pack".equals(opName)) {
                if (producer.getOp() instanceof CustomOp) {
                    long[] iArgs = ((CustomOp) producer.getOp()).iArgs();
                    if (iArgs != null && iArgs.length > 0 && iArgs[0] != 0) {
                        return -1;
                    }
                }
                for (String elem : inputs) {
                    if (!isProvablyScalarDim(sd, constantArrays, variablesArrays, elem, depth + 1)) {
                        return -1;
                    }
                }
                return inputs.size();
            }
            if ("shape_of".equals(opName)) {
                return resolveRank(sd, constantArrays, variablesArrays, inputs.get(0), visiting, memo, depth + 1);
            }
            if ("identity".equals(opName) || "cast".equals(opName)) {
                return resolveStaticShapeVectorLength(sd, constantArrays, variablesArrays,
                        inputs.get(0), visiting, memo, depth + 1);
            }
            return -1;
        }

        private boolean isProvablyScalarDim(SameDiff sd, ArrayHolder constantArrays,
                                            ArrayHolder variablesArrays, String varName, int depth) {
            if (varName == null || depth > 64) {
                return false;
            }
            SDVariable v = sd.getVariable(varName);
            if (v != null) {
                long[] shape = v.getShape();
                if (shape != null && shape.length == 0) {
                    return true;
                }
                VariableType vt = v.getVariableType();
                if (vt == VariableType.CONSTANT || vt == VariableType.VARIABLE) {
                    INDArray arr = getWeightArray(sd, constantArrays, variablesArrays, varName);
                    if (arr != null && arr.rank() == 0) {
                        return true;
                    }
                }
            }
            Variable internal = sd.getVariables().get(varName);
            if (internal == null || internal.getOutputOfOp() == null) {
                return false;
            }
            SameDiffOp producer = sd.getOps().get(internal.getOutputOfOp());
            if (producer == null || producer.getOp() == null) {
                return false;
            }
            String opName = producer.getOp().opName();
            if ("size_at".equals(opName) || "rank".equals(opName)) {
                return true;
            }
            List<String> inputs = producer.getInputsToOp();
            if (inputs != null && !inputs.isEmpty()) {
                if ("identity".equals(opName) || "cast".equals(opName)) {
                    return isProvablyScalarDim(sd, constantArrays, variablesArrays, inputs.get(0), depth + 1);
                }
                if (("add".equals(opName) || "subtract".equals(opName) || "multiply".equals(opName))
                        && inputs.size() == 2) {
                    return isProvablyScalarDim(sd, constantArrays, variablesArrays, inputs.get(0), depth + 1)
                            && isProvablyScalarDim(sd, constantArrays, variablesArrays, inputs.get(1), depth + 1);
                }
            }
            return false;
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

    /**
     * Fuses adjacent {@link FusedRoPE} ops whose inputs are contiguous last-axis slices of the same
     * rank-3 tensor (typically Q and K produced by {@link FuseParallelMatmuls} over QKV projections).
     *
     * <p>Because RoPE rotates every head independently with identical cos/sin or position arguments,
     * fusing Q ([B, S, Hq, D]) and K ([B, S, Hk, D]) into a single {@code fused_rope} over
     * {@code [B, S, Hq + Hk, D]} followed by zero-copy {@code strided_slice} views is 0-ULP
     * bit-identical while halving RoPE kernel launches and dynamic reshape/shape-arithmetic ops.</p>
     */
    public static class FuseAdjacentFusedRoPE implements Optimizer {

        @Override
        public Set<Class<? extends DifferentialFunction>> getApplicableOpTypes() {
            return Collections.singleton(FusedRoPE.class);
        }

        private static final class RopeBranch {
            final SameDiffOp ropeOp;
            final String ropeOutName;
            final List<String> auxInputs;
            final long[] iArgs;
            final double[] tArgs;

            final SameDiffOp inReshapeOp;
            final String inReshapeOutName;
            final String targetShapeVarName;
            final SameDiffOp stackOp;
            final String dim0VarName;
            final String dim1VarName;
            final boolean dim0FromSliceShape;
            final boolean dim1FromSliceShape;
            final String sliceShapeVarName;
            final SameDiffOp sliceShapeOp;

            final SameDiffOp sliceOp;
            final String sliceOutName;
            final String baseVarName;
            final long begin;
            final long end;
            final long width;
            final long numHeads;
            final long headDim;

            final boolean hasOutReshape;
            final SameDiffOp outReshapeOp;
            final String finalOutputName;

            RopeBranch(SameDiffOp ropeOp, String ropeOutName, List<String> auxInputs,
                       long[] iArgs, double[] tArgs,
                       SameDiffOp inReshapeOp, String inReshapeOutName,
                       String targetShapeVarName, SameDiffOp stackOp,
                       String dim0VarName, String dim1VarName,
                       boolean dim0FromSliceShape, boolean dim1FromSliceShape,
                       String sliceShapeVarName, SameDiffOp sliceShapeOp,
                       SameDiffOp sliceOp, String sliceOutName, String baseVarName,
                       long begin, long end, long width, long numHeads, long headDim,
                       boolean hasOutReshape, SameDiffOp outReshapeOp, String finalOutputName) {
                this.ropeOp = ropeOp;
                this.ropeOutName = ropeOutName;
                this.auxInputs = auxInputs;
                this.iArgs = iArgs;
                this.tArgs = tArgs;
                this.inReshapeOp = inReshapeOp;
                this.inReshapeOutName = inReshapeOutName;
                this.targetShapeVarName = targetShapeVarName;
                this.stackOp = stackOp;
                this.dim0VarName = dim0VarName;
                this.dim1VarName = dim1VarName;
                this.dim0FromSliceShape = dim0FromSliceShape;
                this.dim1FromSliceShape = dim1FromSliceShape;
                this.sliceShapeVarName = sliceShapeVarName;
                this.sliceShapeOp = sliceShapeOp;
                this.sliceOp = sliceOp;
                this.sliceOutName = sliceOutName;
                this.baseVarName = baseVarName;
                this.begin = begin;
                this.end = end;
                this.width = width;
                this.numHeads = numHeads;
                this.headDim = headDim;
                this.hasOutReshape = hasOutReshape;
                this.outReshapeOp = outReshapeOp;
                this.finalOutputName = finalOutputName;
            }
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (!(op.getOp() instanceof FusedRoPE)) return false;

            RopeBranch anchor = parseBranch(sd, helper, op, constantArrays, variablesArrays);
            if (anchor == null) return false;

            Variable baseVar = getVar(sd, helper, anchor.baseVarName);
            if (baseVar == null || baseVar.getInputsForOp() == null || baseVar.getInputsForOp().size() < 2) {
                return false;
            }

            List<RopeBranch> compatible = new ArrayList<>();
            Set<String> seenRopeOps = new HashSet<>();
            compatible.add(anchor);
            seenRopeOps.add(anchor.ropeOp.getName());

            for (String consumerName : new ArrayList<>(baseVar.getInputsForOp())) {
                SameDiffOp candSliceOp = sd.getOps().get(consumerName);
                if (candSliceOp == null || candSliceOp.getOp() == null
                        || !"strided_slice".equals(candSliceOp.getOp().opName())) {
                    continue;
                }
                List<String> sliceOuts = candSliceOp.getOutputsOfOp();
                if (sliceOuts == null || sliceOuts.size() != 1) continue;
                Variable sliceVar = getVar(sd, helper, sliceOuts.get(0));
                if (sliceVar == null || sliceVar.getInputsForOp() == null) continue;

                for (String sliceConsumerName : new ArrayList<>(sliceVar.getInputsForOp())) {
                    SameDiffOp candReshapeOp = sd.getOps().get(sliceConsumerName);
                    if (candReshapeOp == null || candReshapeOp.getOp() == null
                            || !"reshape".equals(candReshapeOp.getOp().opName())) {
                        continue;
                    }
                    List<String> reshapeOuts = candReshapeOp.getOutputsOfOp();
                    if (reshapeOuts == null || reshapeOuts.size() != 1) continue;
                    Variable reshapeVar = getVar(sd, helper, reshapeOuts.get(0));
                    if (reshapeVar == null || reshapeVar.getInputsForOp() == null
                            || reshapeVar.getInputsForOp().size() != 1) {
                        continue;
                    }
                    String candRopeOpName = reshapeVar.getInputsForOp().get(0);
                    if (!seenRopeOps.add(candRopeOpName)) continue;
                    SameDiffOp candRopeOp = sd.getOps().get(candRopeOpName);
                    if (candRopeOp == null || !(candRopeOp.getOp() instanceof FusedRoPE)) continue;

                    RopeBranch cand = parseBranch(sd, helper, candRopeOp, constantArrays, variablesArrays);
                    if (cand != null && isCompatible(anchor, cand)) {
                        compatible.add(cand);
                    }
                }
            }

            if (compatible.size() < 2) return false;

            compatible.sort(Comparator.comparingLong(b -> b.begin));

            // Find the maximal contiguous slice run containing the anchor branch.
            int anchorIdx = -1;
            for (int i = 0; i < compatible.size(); i++) {
                if (compatible.get(i).ropeOp.getName().equals(anchor.ropeOp.getName())) {
                    anchorIdx = i;
                    break;
                }
            }
            if (anchorIdx < 0) return false;

            int runStart = anchorIdx;
            while (runStart > 0 && compatible.get(runStart - 1).end == compatible.get(runStart).begin) {
                runStart--;
            }
            int runEnd = anchorIdx;
            while (runEnd + 1 < compatible.size() && compatible.get(runEnd).end == compatible.get(runEnd + 1).begin) {
                runEnd++;
            }
            if (runEnd - runStart + 1 < 2) return false;

            List<RopeBranch> group = compatible.subList(runStart, runEnd + 1);
            long combinedBegin = group.get(0).begin;
            long combinedEnd = group.get(group.size() - 1).end;
            long combinedWidth = combinedEnd - combinedBegin;
            long headDim = anchor.headDim;
            if (combinedWidth <= 0 || combinedWidth % headDim != 0) return false;
            long combinedHeads = combinedWidth / headDim;

            // Validate FusedRoPE constructor support before mutating the graph.
            if (!supportsFusedRopeClone(anchor)) return false;

            log.debug("FuseAdjacentFusedRoPE: fusing {} adjacent FusedRoPE ops on '{}' [{}..{}) (heads={}, headDim={}, out3d={})",
                    group.size(), anchor.baseVarName, combinedBegin, combinedEnd,
                    combinedHeads, headDim, anchor.hasOutReshape);

            // 1. Create combined contiguous 3D slice [B, S, combinedWidth]
            SDVariable baseSdVar = sd.getVariable(anchor.baseVarName);
            String qkSliceName = uniqueVarName(sd, anchor.baseVarName + "_hfused_rope_slice");
            SDVariable qkSlice = sd.stridedSlice(qkSliceName, baseSdVar,
                    new long[]{0L, 0L, combinedBegin},
                    new long[]{0L, 0L, combinedEnd},
                    new long[]{1L, 1L, 1L},
                    3, 3, 0, 0, 0);

            // 2. Build dynamic target shape [B, S, combinedHeads, headDim]
            SDVariable qkShape = null;
            SDVariable dim0Var;
            SDVariable dim1Var;
            boolean shareLeadingVars = true;
            for (int i = 1; i < group.size(); i++) {
                if (!group.get(0).dim0VarName.equals(group.get(i).dim0VarName)
                        || !group.get(0).dim1VarName.equals(group.get(i).dim1VarName)) {
                    shareLeadingVars = false;
                    break;
                }
            }
            boolean needQkShape = anchor.hasOutReshape || !shareLeadingVars;
            if (needQkShape) {
                qkShape = sd.shape(uniqueVarName(sd, qkSliceName + "_shape"), qkSlice);
            }
            if (shareLeadingVars) {
                dim0Var = sd.getVariable(anchor.dim0VarName);
                dim1Var = sd.getVariable(anchor.dim1VarName);
            } else {
                SDVariable idx0 = sd.constant(uniqueVarName(sd, qkSliceName + "_idx0"), Nd4j.scalar(0L));
                SDVariable idx1 = sd.constant(uniqueVarName(sd, qkSliceName + "_idx1"), Nd4j.scalar(1L));
                dim0Var = sd.gather(uniqueVarName(sd, qkSliceName + "_dim0"), qkShape, idx0, 0);
                dim1Var = sd.gather(uniqueVarName(sd, qkSliceName + "_dim1"), qkShape, idx1, 0);
            }
            DataType dimDtype = (dim0Var != null && dim0Var.dataType() != null && dim0Var.dataType().isIntType())
                    ? dim0Var.dataType() : DataType.INT64;
            SDVariable headsConst = sd.constant(uniqueVarName(sd, qkSliceName + "_heads"),
                    Nd4j.scalar(dimDtype, combinedHeads));
            SDVariable headDimConst = sd.constant(uniqueVarName(sd, qkSliceName + "_headdim"),
                    Nd4j.scalar(dimDtype, headDim));
            SDVariable qkTargetShape = sd.stack(uniqueVarName(sd, qkSliceName + "_target4d"), 0,
                    dim0Var, dim1Var, headsConst, headDimConst);

            // 3. Reshape [B, S, combinedWidth] -> [B, S, combinedHeads, headDim] and run single FusedRoPE
            SDVariable qkHeads = sd.reshape(uniqueVarName(sd, qkSliceName + "_heads4d"), qkSlice, qkTargetShape);
            SDVariable qkRoped = createClonedFusedRope(sd, qkHeads, anchor, uniqueVarName(sd, qkSliceName + "_rope"));

            // 4. Slice each branch's rotated output (either 3D after single un-reshape, or 4D along heads axis)
            SDVariable sliceOutSource = anchor.hasOutReshape
                    ? sd.reshape(uniqueVarName(sd, qkSliceName + "_out3d"), qkRoped, qkShape)
                    : qkRoped;

            List<String> tempOutNames = new ArrayList<>(group.size());
            long widthOffset = 0;
            long headOffset = 0;
            for (RopeBranch branch : group) {
                String tempOutName = uniqueVarName(sd, branch.finalOutputName + "__hfrslice");
                if (anchor.hasOutReshape) {
                    sd.stridedSlice(tempOutName, sliceOutSource,
                            new long[]{0L, 0L, widthOffset},
                            new long[]{0L, 0L, widthOffset + branch.width},
                            new long[]{1L, 1L, 1L},
                            3, 3, 0, 0, 0);
                } else {
                    // Rank-4 slice along axis 2 (numHeads); mask dims 0, 1, 3 (0b1011 = 11)
                    sd.stridedSlice(tempOutName, sliceOutSource,
                            new long[]{0L, 0L, headOffset, 0L},
                            new long[]{0L, 0L, headOffset + branch.numHeads, 0L},
                            new long[]{1L, 1L, 1L, 1L},
                            11, 11, 0, 0, 0);
                }
                tempOutNames.add(tempOutName);
                widthOffset += branch.width;
                headOffset += branch.numHeads;
            }

            // 5. Redirect consumers, remove replaced ops/vars, rename outputs back to original names
            List<String> graphOutputs = sd.outputs();
            for (int i = 0; i < group.size(); i++) {
                RopeBranch branch = group.get(i);
                String origOutName = branch.finalOutputName;
                String tempOutName = tempOutNames.get(i);

                OptimizationUtils.replaceOpInputsWith(sd, helper, origOutName, tempOutName);

                boolean wasOutput = graphOutputs != null && graphOutputs.remove(origOutName);

                if (branch.hasOutReshape) {
                    OptimizationUtils.removeOp(sd, helper, branch.outReshapeOp.getName());
                    OptimizationUtils.removeVariable(sd, helper, origOutName);
                }
                OptimizationUtils.removeOp(sd, helper, branch.ropeOp.getName());
                OptimizationUtils.removeVariable(sd, helper, branch.ropeOutName);

                OptimizationUtils.removeOp(sd, helper, branch.inReshapeOp.getName());
                OptimizationUtils.removeVariable(sd, helper, branch.inReshapeOutName);

                // Clean up now-dead per-branch shape-derivation chain and original slice in reverse dependency order
                removeIfDead(sd, helper, graphOutputs, branch.stackOp.getName(), branch.targetShapeVarName);
                if (branch.dim0FromSliceShape) {
                    SameDiffOp g0 = producerOp(sd, helper, branch.dim0VarName);
                    if (g0 != null) removeIfDead(sd, helper, graphOutputs, g0.getName(), branch.dim0VarName);
                }
                if (branch.dim1FromSliceShape) {
                    SameDiffOp g1 = producerOp(sd, helper, branch.dim1VarName);
                    if (g1 != null) removeIfDead(sd, helper, graphOutputs, g1.getName(), branch.dim1VarName);
                }
                if (branch.sliceShapeOp != null && branch.sliceShapeVarName != null) {
                    removeIfDead(sd, helper, graphOutputs, branch.sliceShapeOp.getName(), branch.sliceShapeVarName);
                }
                removeIfDead(sd, helper, graphOutputs, branch.sliceOp.getName(), branch.sliceOutName);

                sd.renameVariable(tempOutName, origOutName);
                if (wasOutput) {
                    graphOutputs.add(origOutName);
                }
            }

            return true;
        }

        private RopeBranch parseBranch(SameDiff sd, OptimizationHelper helper, SameDiffOp ropeOp,
                                       ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (ropeOp == null || !(ropeOp.getOp() instanceof FusedRoPE)) return null;
            List<String> ropeInputs = ropeOp.getInputsToOp();
            List<String> ropeOutputs = ropeOp.getOutputsOfOp();
            if (ropeInputs == null || ropeInputs.isEmpty() || ropeOutputs == null || ropeOutputs.size() != 1) {
                return null;
            }
            FusedRoPE ropeFn = (FusedRoPE) ropeOp.getOp();
            if ((ropeFn.bArgs() != null && ropeFn.bArgs().length > 0)
                    || (ropeFn.dArgs() != null && ropeFn.dArgs().length > 0)) {
                return null;
            }

            String inReshapeOutName = ropeInputs.get(0);
            List<String> graphOutputs = sd.outputs();
            if (graphOutputs != null && graphOutputs.contains(inReshapeOutName)) return null;

            Variable inReshapeVar = getVar(sd, helper, inReshapeOutName);
            if (inReshapeVar == null || inReshapeVar.getOutputOfOp() == null
                    || inReshapeVar.getInputsForOp() == null
                    || inReshapeVar.getInputsForOp().size() != 1
                    || !ropeOp.getName().equals(inReshapeVar.getInputsForOp().get(0))) {
                return null;
            }
            SameDiffOp inReshapeOp = sd.getOps().get(inReshapeVar.getOutputOfOp());
            if (inReshapeOp == null || inReshapeOp.getOp() == null
                    || !"reshape".equals(inReshapeOp.getOp().opName())) {
                return null;
            }
            List<String> reshapeInputs = inReshapeOp.getInputsToOp();
            if (reshapeInputs == null || reshapeInputs.size() != 2) return null;

            String sliceOutName = reshapeInputs.get(0);
            String targetShapeVarName = reshapeInputs.get(1);

            // Check that sliceOutName is a rank-3 contiguous last-axis strided_slice on a single base tensor
            Variable sliceVar = getVar(sd, helper, sliceOutName);
            if (sliceVar == null || sliceVar.getOutputOfOp() == null) return null;
            SameDiffOp sliceOp = sd.getOps().get(sliceVar.getOutputOfOp());
            if (sliceOp == null || sliceOp.getOp() == null
                    || !"strided_slice".equals(sliceOp.getOp().opName())
                    || !(sliceOp.getOp() instanceof DynamicCustomOp)) {
                return null;
            }
            List<String> sliceInputs = sliceOp.getInputsToOp();
            if (sliceInputs == null || sliceInputs.size() != 1) return null;
            long[] sliceIArgs = ((DynamicCustomOp) sliceOp.getOp()).iArgs();
            // Rank-3 strided_slice: [beginMask, ellipsisMask, endMask, newAxisMask, shrinkAxisMask,
            //                        b0, b1, b2, e0, e1, e2, s0, s1, s2]
            if (sliceIArgs == null || sliceIArgs.length != 14) return null;
            if (sliceIArgs[0] != 3L || sliceIArgs[1] != 0L || sliceIArgs[2] != 3L
                    || sliceIArgs[3] != 0L || sliceIArgs[4] != 0L) {
                return null;
            }
            if (sliceIArgs[11] != 1L || sliceIArgs[12] != 1L || sliceIArgs[13] != 1L) return null;
            long begin = sliceIArgs[7];
            long end = sliceIArgs[10];
            if (begin < 0 || end <= begin) return null;
            long width = end - begin;
            String baseVarName = sliceInputs.get(0);

            // Parse targetShapeVarName = stack(axis=0, dim0, dim1, dim2Const, dim3Const)
            Variable targetShapeVar = getVar(sd, helper, targetShapeVarName);
            if (targetShapeVar == null || targetShapeVar.getOutputOfOp() == null) return null;
            SameDiffOp stackOp = sd.getOps().get(targetShapeVar.getOutputOfOp());
            if (stackOp == null || stackOp.getOp() == null
                    || !"stack".equals(stackOp.getOp().opName())
                    || !(stackOp.getOp() instanceof DynamicCustomOp)) {
                return null;
            }
            long[] stackIArgs = ((DynamicCustomOp) stackOp.getOp()).iArgs();
            if (stackIArgs != null && stackIArgs.length > 0 && stackIArgs[0] != 0L) return null;
            List<String> stackInputs = stackOp.getInputsToOp();
            if (stackInputs == null || stackInputs.size() != 4) return null;

            Long dim2 = getConstIntScalar(sd, constantArrays, variablesArrays, stackInputs.get(2));
            Long dim3 = getConstIntScalar(sd, constantArrays, variablesArrays, stackInputs.get(3));
            if (dim2 == null || dim3 == null) return null;

            long numHeads;
            long headDim;
            if (dim2 == -1L && dim3 > 0L && width % dim3 == 0L) {
                headDim = dim3;
                numHeads = width / dim3;
            } else if (dim2 > 0L && dim3 == -1L && width % dim2 == 0L) {
                numHeads = dim2;
                headDim = width / dim2;
            } else if (dim2 > 0L && dim3 > 0L && dim2 * dim3 == width) {
                numHeads = dim2;
                headDim = dim3;
            } else {
                return null;
            }
            if (headDim <= 0 || headDim % 2 != 0 || numHeads <= 0) return null;

            String dim0VarName = stackInputs.get(0);
            String dim1VarName = stackInputs.get(1);

            String shapeFromDim0 = sliceShapeOfGatherAxis(sd, helper, constantArrays, variablesArrays,
                    dim0VarName, sliceOutName, 0L);
            String shapeFromDim1 = sliceShapeOfGatherAxis(sd, helper, constantArrays, variablesArrays,
                    dim1VarName, sliceOutName, 1L);
            boolean dim0FromSliceShape = shapeFromDim0 != null;
            boolean dim1FromSliceShape = shapeFromDim1 != null;
            String sliceShapeVarName = (dim0FromSliceShape && shapeFromDim0.equals(shapeFromDim1))
                    ? shapeFromDim0 : null;
            SameDiffOp sliceShapeOp = sliceShapeVarName != null ? producerOp(sd, helper, sliceShapeVarName) : null;

            // Detect optional 3D un-reshape: reshape(ropeOut, shape_of(sliceOut))
            String ropeOutName = ropeOutputs.get(0);
            boolean hasOutReshape = false;
            SameDiffOp outReshapeOp = null;
            String finalOutputName = ropeOutName;
            if (graphOutputs == null || !graphOutputs.contains(ropeOutName)) {
                Variable ropeOutVar = getVar(sd, helper, ropeOutName);
                if (ropeOutVar != null && ropeOutVar.getInputsForOp() != null
                        && ropeOutVar.getInputsForOp().size() == 1) {
                    SameDiffOp candOutReshape = sd.getOps().get(ropeOutVar.getInputsForOp().get(0));
                    if (candOutReshape != null && candOutReshape.getOp() != null
                            && "reshape".equals(candOutReshape.getOp().opName())) {
                        List<String> outReshapeIns = candOutReshape.getInputsToOp();
                        List<String> outReshapeOuts = candOutReshape.getOutputsOfOp();
                        if (outReshapeIns != null && outReshapeIns.size() == 2
                                && ropeOutName.equals(outReshapeIns.get(0))
                                && outReshapeOuts != null && outReshapeOuts.size() == 1
                                && isShapeOf(sd, helper, outReshapeIns.get(1), sliceOutName)) {
                            hasOutReshape = true;
                            outReshapeOp = candOutReshape;
                            finalOutputName = outReshapeOuts.get(0);
                            if (sliceShapeVarName == null) {
                                sliceShapeVarName = outReshapeIns.get(1);
                                sliceShapeOp = producerOp(sd, helper, sliceShapeVarName);
                            }
                        }
                    }
                }
            }

            List<String> auxInputs = ropeInputs.size() > 1
                    ? new ArrayList<>(ropeInputs.subList(1, ropeInputs.size()))
                    : Collections.emptyList();
            long[] iArgs = ropeFn.iArgs() != null ? ropeFn.iArgs().clone() : new long[0];
            double[] tArgs = ropeFn.tArgs() != null ? ropeFn.tArgs().clone() : new double[0];

            return new RopeBranch(ropeOp, ropeOutName, auxInputs, iArgs, tArgs,
                    inReshapeOp, inReshapeOutName, targetShapeVarName, stackOp,
                    dim0VarName, dim1VarName, dim0FromSliceShape, dim1FromSliceShape,
                    sliceShapeVarName, sliceShapeOp,
                    sliceOp, sliceOutName, baseVarName, begin, end, width, numHeads, headDim,
                    hasOutReshape, outReshapeOp, finalOutputName);
        }

        private boolean isCompatible(RopeBranch a, RopeBranch b) {
            if (!a.baseVarName.equals(b.baseVarName)) return false;
            if (a.hasOutReshape != b.hasOutReshape) return false;
            if (a.headDim != b.headDim) return false;
            if (!a.auxInputs.equals(b.auxInputs)) return false;
            if (!Arrays.equals(a.iArgs, b.iArgs)) return false;
            if (!Arrays.equals(a.tArgs, b.tArgs)) return false;

            boolean sameVars = a.dim0VarName.equals(b.dim0VarName) && a.dim1VarName.equals(b.dim1VarName);
            boolean bothFromSliceShape = a.dim0FromSliceShape && a.dim1FromSliceShape
                    && b.dim0FromSliceShape && b.dim1FromSliceShape;
            return sameVars || bothFromSliceShape;
        }

        private boolean supportsFusedRopeClone(RopeBranch anchor) {
            int auxCount = anchor.auxInputs.size();
            long[] ia = anchor.iArgs;
            double[] ta = anchor.tArgs;
            if (auxCount == 2) {
                // 3-input cached cos/sin form: C++ only uses iArgs[0] (ropeType); FlatBuffers
                // round-trips may also carry default [ropeType, 0, 0] / [10000.0, 1.0] field args.
                return ia.length >= 1;
            }
            if (auxCount == 1) {
                if (ia.length == 3 && ia[1] == 0L && ta.length == 2) return true;
                return ia.length == 2 && ia[0] == FusedRoPE.ROPE_TYPE_STANDARD
                        && ta.length == 2 && ta[0] == 10000.0 && ta[1] == 1.0;
            }
            if (auxCount == 0) {
                return ia.length == 3 && ta.length == 2;
            }
            return false;
        }

        private SDVariable createClonedFusedRope(SameDiff sd, SDVariable qkHeads, RopeBranch anchor, String outName) {
            int auxCount = anchor.auxInputs.size();
            long[] ia = anchor.iArgs;
            double[] ta = anchor.tArgs;
            SDVariable out;
            if (auxCount == 2) {
                SDVariable cos = sd.getVariable(anchor.auxInputs.get(0));
                SDVariable sin = sd.getVariable(anchor.auxInputs.get(1));
                out = new FusedRoPE(sd, qkHeads, cos, sin, (int) ia[0]).outputVariable();
            } else if (auxCount == 1) {
                SDVariable aux = sd.getVariable(anchor.auxInputs.get(0));
                if (ia.length == 3 && ia[1] == 0L && ta.length == 2) {
                    out = new FusedRoPE(sd, qkHeads, aux, (int) ia[0], ta[0], ta[1], (int) ia[2]).outputVariable();
                } else {
                    out = new FusedRoPE(sd, qkHeads, aux, (int) ia[1]).outputVariable();
                }
            } else {
                out = new FusedRoPE(sd, qkHeads, (int) ia[0], (int) ia[1], ta[0], ta[1], (int) ia[2]).outputVariable();
            }
            out.rename(outName);
            return out;
        }

        private String sliceShapeOfGatherAxis(SameDiff sd, OptimizationHelper helper,
                                              ArrayHolder constantArrays, ArrayHolder variablesArrays,
                                              String dimVarName, String sliceOutName, long expectedIndex) {
            SameDiffOp gatherOp = producerOp(sd, helper, dimVarName);
            if (gatherOp == null || gatherOp.getOp() == null || !"gather".equals(gatherOp.getOp().opName())) {
                return null;
            }
            List<String> gInputs = gatherOp.getInputsToOp();
            if (gInputs == null || gInputs.isEmpty()) return null;
            long[] gIArgs = (gatherOp.getOp() instanceof DynamicCustomOp)
                    ? ((DynamicCustomOp) gatherOp.getOp()).iArgs() : null;
            long axis = (gIArgs != null && gIArgs.length > 0) ? gIArgs[0] : 0L;
            if (axis != 0L) return null;

            long idx;
            if (gInputs.size() == 2) {
                Long c = getConstIntScalar(sd, constantArrays, variablesArrays, gInputs.get(1));
                if (c == null) return null;
                idx = c;
            } else if (gInputs.size() == 1 && gIArgs != null && gIArgs.length == 2) {
                idx = gIArgs[1];
            } else {
                return null;
            }
            if (idx != expectedIndex) return null;

            String shapeVarName = gInputs.get(0);
            return isShapeOf(sd, helper, shapeVarName, sliceOutName) ? shapeVarName : null;
        }

        private boolean isShapeOf(SameDiff sd, OptimizationHelper helper, String shapeVarName, String targetInput) {
            SameDiffOp op = producerOp(sd, helper, shapeVarName);
            if (op == null || op.getOp() == null || !"shape_of".equals(op.getOp().opName())) return false;
            List<String> ins = op.getInputsToOp();
            return ins != null && ins.size() == 1 && targetInput.equals(ins.get(0));
        }

        private void removeIfDead(SameDiff sd, OptimizationHelper helper, List<String> graphOutputs,
                                  String opName, String varName) {
            if (opName == null || varName == null) return;
            if (graphOutputs != null && graphOutputs.contains(varName)) return;
            Variable v = getVar(sd, helper, varName);
            if (v != null && (v.getInputsForOp() == null || v.getInputsForOp().isEmpty())) {
                OptimizationUtils.removeOp(sd, helper, opName);
                OptimizationUtils.removeVariable(sd, helper, varName);
            }
        }

        private Variable getVar(SameDiff sd, OptimizationHelper helper, String varName) {
            Variable v = helper != null ? helper.getVariable(varName) : null;
            return v != null ? v : sd.getVariables().get(varName);
        }

        private SameDiffOp producerOp(SameDiff sd, OptimizationHelper helper, String varName) {
            Variable v = getVar(sd, helper, varName);
            if (v == null || v.getOutputOfOp() == null) return null;
            return sd.getOps().get(v.getOutputOfOp());
        }

        private Long getConstIntScalar(SameDiff sd, ArrayHolder constantArrays,
                                       ArrayHolder variablesArrays, String varName) {
            Variable v = sd.getVariables().get(varName);
            if (v == null || v.getVariable() == null) return null;
            VariableType vt = v.getVariable().getVariableType();
            if (vt != VariableType.CONSTANT && vt != VariableType.VARIABLE) return null;
            INDArray arr = constantArrays != null ? constantArrays.getArray(varName) : null;
            if (arr == null && variablesArrays != null) arr = variablesArrays.getArray(varName);
            if (arr == null) {
                try {
                    arr = sd.getArrForVarName(varName);
                } catch (Exception ignored) {
                    return null;
                }
            }
            if (arr == null || !arr.dataType().isIntType() || arr.length() != 1 || arr.rank() > 1) return null;
            return arr.getLong(0);
        }

        private static String uniqueVarName(SameDiff sd, String base) {
            String candidate = base;
            int suffix = 0;
            while (sd.hasVariable(candidate)) {
                candidate = base + "_" + (suffix++);
            }
            return candidate;
        }
    }

    /**
     * Fuses cached {@code fused_rope(x, cos, sin)} on Q and K directly into a downstream in-place
     * {@code onnx_multi_head_attention} op (slots 7/8 = rope_cos/rope_sin, iArg[2] = ropeType).
     *
     * <p>Matches both:
     * <ol>
     *   <li>Separate Q and K cached RoPE branches:
     *       {@code q = reshape(fused_rope(reshape(qRaw, 4D), cos, sin), 3D)} and
     *       {@code k = reshape(fused_rope(reshape(kRaw, 4D), cos, sin), 3D)}</li>
     *   <li>Already-horizontally-merged QK cached RoPE:
     *       {@code q = strided_slice(reshape(fused_rope(reshape(qk, 4D), cos, sin), 3D), [0:qW])} and
     *       {@code k = strided_slice(..., [qW:qW+kW])}</li>
     * </ol>
     *
     * <p>On CUDA direct GQA split decode ({@code seqQ == 1}), {@code FlashAttentionHelper} rotates Q and
     * current K in-register using {@code __shfl_xor_sync} + {@code ropeRotatePair} (0-ULP identical to
     * {@code fused_rope}), eliminating the standalone {@code fused_rope} kernel launch, Q/K global-memory
     * round-trips, and all 4D reshape metadata ops per layer.
     */
    public static class FuseRoPEIntoOnnxMultiHeadAttention implements Optimizer {

        private static final class RopeChain {
            final String rawVarName;
            final String cosVarName;
            final String sinVarName;
            final int ropeType;
            final long headDim;
            final SameDiffOp outReshapeOp;
            final String outReshapeOutName;
            final SameDiffOp ropeOp;
            final String ropeOutName;
            final SameDiffOp inReshapeOp;
            final String inReshapeOutName;

            RopeChain(String rawVarName, String cosVarName, String sinVarName, int ropeType, long headDim,
                      SameDiffOp outReshapeOp, String outReshapeOutName,
                      SameDiffOp ropeOp, String ropeOutName,
                      SameDiffOp inReshapeOp, String inReshapeOutName) {
                this.rawVarName = rawVarName;
                this.cosVarName = cosVarName;
                this.sinVarName = sinVarName;
                this.ropeType = ropeType;
                this.headDim = headDim;
                this.outReshapeOp = outReshapeOp;
                this.outReshapeOutName = outReshapeOutName;
                this.ropeOp = ropeOp;
                this.ropeOutName = ropeOutName;
                this.inReshapeOp = inReshapeOp;
                this.inReshapeOutName = inReshapeOutName;
            }
        }

        @Override
        public Set<Class<? extends DifferentialFunction>> getApplicableOpTypes() {
            return Collections.<Class<? extends DifferentialFunction>>singleton(OnnxMultiHeadAttention.class);
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (op == null || !(op.getOp() instanceof OnnxMultiHeadAttention)) return false;
            List<String> mhaInputs = op.getInputsToOp();
            List<String> mhaOutputs = op.getOutputsOfOp();
            // Only fuse into in-place KV cache MHA (7 inputs: Q, K, V, bias, pastK, pastV, cachePos)
            // so writesInputInPlace(wiredInputs >= 7) semantics are preserved unchanged.
            if (mhaInputs == null || mhaInputs.size() != 7 || mhaOutputs == null
                    || mhaOutputs.isEmpty() || mhaOutputs.size() > 3) {
                return false;
            }
            OnnxMultiHeadAttention mhaFn = (OnnxMultiHeadAttention) op.getOp();
            long[] mhaIArgs = mhaFn.iArgs();
            double[] mhaTArgs = mhaFn.tArgs();
            if (mhaIArgs == null || mhaIArgs.length < 2 || mhaIArgs[0] <= 0L) return false;
            int numHeads = (int) mhaIArgs[0];
            boolean useCausalMask = mhaIArgs[1] != 0L;
            double scale = (mhaTArgs != null && mhaTArgs.length > 0) ? mhaTArgs[0] : 0.0;

            String qInName = mhaInputs.get(0);
            String kInName = mhaInputs.get(1);
            if (qInName.equals(kInName)) return false;

            List<String> graphOutputs = sd.outputs();

            // Pattern 1: separate Q and K cached FusedRoPE chains
            RopeChain qChain = matchSeparateRopeChain(sd, helper, graphOutputs, qInName, op.getName(),
                    constantArrays, variablesArrays);
            RopeChain kChain = matchSeparateRopeChain(sd, helper, graphOutputs, kInName, op.getName(),
                    constantArrays, variablesArrays);
            if (qChain != null && kChain != null
                    && qChain.cosVarName.equals(kChain.cosVarName)
                    && qChain.sinVarName.equals(kChain.sinVarName)
                    && qChain.ropeType == kChain.ropeType
                    && qChain.headDim == kChain.headDim) {
                if (!applyRewrite(sd, helper, op, mhaInputs, mhaOutputs, graphOutputs,
                        qChain.rawVarName, kChain.rawVarName,
                        qChain.cosVarName, qChain.sinVarName,
                        numHeads, scale, useCausalMask, qChain.ropeType)) {
                    return false;
                }
                cleanupChain(sd, helper, graphOutputs, qChain);
                cleanupChain(sd, helper, graphOutputs, kChain);
                log.debug("FuseRoPEIntoOnnxMultiHeadAttention: fused separate Q/K FusedRoPE (headDim={}, ropeType={}) into {}",
                        qChain.headDim, qChain.ropeType, op.getName());
                return true;
            }

            // Pattern 2: horizontally merged QK FusedRoPE -> reshape(3D) -> two strided_slices
            return tryMatchMergedQkRope(sd, helper, op, mhaInputs, mhaOutputs, graphOutputs,
                    qInName, kInName, numHeads, scale, useCausalMask, constantArrays, variablesArrays);
        }

        private RopeChain matchSeparateRopeChain(SameDiff sd, OptimizationHelper helper, List<String> graphOutputs,
                                                 String mhaInName, String mhaOpName,
                                                 ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (isGraphOutput(graphOutputs, mhaInName) || !isSoleConsumer(sd, helper, mhaInName, mhaOpName)) {
                return null;
            }
            SameDiffOp outReshapeOp = producerOp(sd, helper, mhaInName);
            if (outReshapeOp == null || outReshapeOp.getOp() == null
                    || !"reshape".equals(outReshapeOp.getOp().opName())) {
                return null;
            }
            List<String> outReshapeIns = outReshapeOp.getInputsToOp();
            if (outReshapeIns == null || outReshapeIns.isEmpty()) return null;
            String ropeOutName = outReshapeIns.get(0);
            if (isGraphOutput(graphOutputs, ropeOutName)
                    || !isSoleConsumer(sd, helper, ropeOutName, outReshapeOp.getName())) {
                return null;
            }
            SameDiffOp ropeOp = producerOp(sd, helper, ropeOutName);
            if (ropeOp == null || !(ropeOp.getOp() instanceof FusedRoPE)) return null;
            FusedRoPE ropeFn = (FusedRoPE) ropeOp.getOp();
            if ((ropeFn.bArgs() != null && ropeFn.bArgs().length > 0)
                    || (ropeFn.dArgs() != null && ropeFn.dArgs().length > 0)) {
                return null;
            }
            List<String> ropeIns = ropeOp.getInputsToOp();
            // 3-input cached RoPE: [input4d, cos, sin]
            if (ropeIns == null || ropeIns.size() != 3) return null;
            long[] ropeIArgs = ropeFn.iArgs();
            if (ropeIArgs == null || ropeIArgs.length < 1) return null;
            int ropeType = (int) ropeIArgs[0];
            if (ropeType != FusedRoPE.ROPE_TYPE_STANDARD && ropeType != FusedRoPE.ROPE_TYPE_GPTJ) {
                return null;
            }
            String inReshapeOutName = ropeIns.get(0);
            String cosName = ropeIns.get(1);
            String sinName = ropeIns.get(2);
            if (isGraphOutput(graphOutputs, inReshapeOutName)
                    || !isSoleConsumer(sd, helper, inReshapeOutName, ropeOp.getName())) {
                return null;
            }
            SameDiffOp inReshapeOp = producerOp(sd, helper, inReshapeOutName);
            if (inReshapeOp == null || inReshapeOp.getOp() == null
                    || !"reshape".equals(inReshapeOp.getOp().opName())) {
                return null;
            }
            List<String> inReshapeIns = inReshapeOp.getInputsToOp();
            if (inReshapeIns == null || inReshapeIns.isEmpty() || inReshapeIns.size() > 2) return null;
            String rawVarName = inReshapeIns.get(0);

            Long headDim = null;
            if (inReshapeIns.size() == 2) {
                headDim = extractReshape4dHeadDim(sd, helper, constantArrays, variablesArrays, inReshapeIns.get(1));
            } else if (inReshapeOp.getOp() instanceof DynamicCustomOp) {
                long[] reshapeIArgs = ((DynamicCustomOp) inReshapeOp.getOp()).iArgs();
                if (reshapeIArgs != null && reshapeIArgs.length == 5 && reshapeIArgs[4] > 0L) {
                    headDim = reshapeIArgs[4];
                }
            }
            if (headDim == null || headDim <= 0 || (headDim & 1L) != 0L) return null;

            SDVariable mhaInVar = sd.getVariable(mhaInName);
            SDVariable rawVar = sd.getVariable(rawVarName);
            if (mhaInVar == null || rawVar == null || mhaInVar.dataType() != rawVar.dataType()) {
                return null;
            }
            return new RopeChain(rawVarName, cosName, sinName, ropeType, headDim,
                    outReshapeOp, mhaInName, ropeOp, ropeOutName, inReshapeOp, inReshapeOutName);
        }

        private boolean tryMatchMergedQkRope(SameDiff sd, OptimizationHelper helper, SameDiffOp mhaOp,
                                             List<String> mhaInputs, List<String> mhaOutputs,
                                             List<String> graphOutputs,
                                             String qInName, String kInName,
                                             int numHeads, double scale, boolean useCausalMask,
                                             ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (isGraphOutput(graphOutputs, qInName) || isGraphOutput(graphOutputs, kInName)
                    || !isSoleConsumer(sd, helper, qInName, mhaOp.getName())
                    || !isSoleConsumer(sd, helper, kInName, mhaOp.getName())) {
                return false;
            }
            SameDiffOp qSliceOp = producerOp(sd, helper, qInName);
            SameDiffOp kSliceOp = producerOp(sd, helper, kInName);
            long[] qRange = extractRank3LastAxisSlice(qSliceOp);
            long[] kRange = extractRank3LastAxisSlice(kSliceOp);
            if (qRange == null || kRange == null) return false;
            String qkOut3dName = qSliceOp.getInputsToOp().get(0);
            if (!qkOut3dName.equals(kSliceOp.getInputsToOp().get(0))) return false;
            if (isGraphOutput(graphOutputs, qkOut3dName)) return false;

            Variable qkOut3dVar = getVar(sd, helper, qkOut3dName);
            if (qkOut3dVar == null || qkOut3dVar.getInputsForOp() == null || qkOut3dVar.getInputsForOp().size() != 2) {
                return false;
            }
            List<String> consumers = qkOut3dVar.getInputsForOp();
            boolean exactTwo = (consumers.get(0).equals(qSliceOp.getName()) && consumers.get(1).equals(kSliceOp.getName()))
                    || (consumers.get(0).equals(kSliceOp.getName()) && consumers.get(1).equals(qSliceOp.getName()));
            if (!exactTwo) return false;

            SameDiffOp outReshapeOp = producerOp(sd, helper, qkOut3dName);
            if (outReshapeOp == null || outReshapeOp.getOp() == null
                    || !"reshape".equals(outReshapeOp.getOp().opName())
                    || outReshapeOp.getInputsToOp() == null || outReshapeOp.getInputsToOp().isEmpty()) {
                return false;
            }
            String ropeOutName = outReshapeOp.getInputsToOp().get(0);
            if (isGraphOutput(graphOutputs, ropeOutName)
                    || !isSoleConsumer(sd, helper, ropeOutName, outReshapeOp.getName())) {
                return false;
            }
            SameDiffOp ropeOp = producerOp(sd, helper, ropeOutName);
            if (ropeOp == null || !(ropeOp.getOp() instanceof FusedRoPE)) return false;
            FusedRoPE ropeFn = (FusedRoPE) ropeOp.getOp();
            if ((ropeFn.bArgs() != null && ropeFn.bArgs().length > 0)
                    || (ropeFn.dArgs() != null && ropeFn.dArgs().length > 0)) {
                return false;
            }
            List<String> ropeIns = ropeOp.getInputsToOp();
            if (ropeIns == null || ropeIns.size() != 3) return false;
            long[] ropeIArgs = ropeFn.iArgs();
            if (ropeIArgs == null || ropeIArgs.length < 1) return false;
            int ropeType = (int) ropeIArgs[0];
            if (ropeType != FusedRoPE.ROPE_TYPE_STANDARD && ropeType != FusedRoPE.ROPE_TYPE_GPTJ) {
                return false;
            }
            String inReshapeOutName = ropeIns.get(0);
            String cosName = ropeIns.get(1);
            String sinName = ropeIns.get(2);
            if (isGraphOutput(graphOutputs, inReshapeOutName)
                    || !isSoleConsumer(sd, helper, inReshapeOutName, ropeOp.getName())) {
                return false;
            }
            SameDiffOp inReshapeOp = producerOp(sd, helper, inReshapeOutName);
            if (inReshapeOp == null || inReshapeOp.getOp() == null
                    || !"reshape".equals(inReshapeOp.getOp().opName())
                    || inReshapeOp.getInputsToOp() == null || inReshapeOp.getInputsToOp().size() != 2) {
                return false;
            }
            String qkSliceName = inReshapeOp.getInputsToOp().get(0);
            Long headDim = extractReshape4dHeadDim(sd, helper, constantArrays, variablesArrays,
                    inReshapeOp.getInputsToOp().get(1));
            if (headDim == null || headDim <= 0 || (headDim & 1L) != 0L) return false;

            SDVariable qInVar = sd.getVariable(qInName);
            SDVariable qkSliceVar = sd.getVariable(qkSliceName);
            if (qInVar == null || qkSliceVar == null || qInVar.dataType() != qkSliceVar.dataType()) {
                return false;
            }

            // If qkSlice is itself a rank-3 last-axis strided_slice(qkv, [baseBegin:baseEnd]),
            // slice directly from qkv to avoid chaining two strided_slices.
            String sliceBaseName = qkSliceName;
            long baseOffset = 0L;
            SameDiffOp qkSliceOp = producerOp(sd, helper, qkSliceName);
            long[] qkRange = extractRank3LastAxisSlice(qkSliceOp);
            if (qkRange != null) {
                sliceBaseName = qkSliceOp.getInputsToOp().get(0);
                baseOffset = qkRange[0];
            }
            SDVariable sliceBaseVar = sd.getVariable(sliceBaseName);
            if (sliceBaseVar == null) return false;

            SDVariable qRaw = sd.stridedSlice(uniqueVarName(sd, mhaOp.getName() + "_q_raw"), sliceBaseVar,
                    new long[]{0L, 0L, baseOffset + qRange[0]},
                    new long[]{0L, 0L, baseOffset + qRange[1]},
                    new long[]{1L, 1L, 1L}, 3, 3, 0, 0, 0);
            SDVariable kRaw = sd.stridedSlice(uniqueVarName(sd, mhaOp.getName() + "_k_raw"), sliceBaseVar,
                    new long[]{0L, 0L, baseOffset + kRange[0]},
                    new long[]{0L, 0L, baseOffset + kRange[1]},
                    new long[]{1L, 1L, 1L}, 3, 3, 0, 0, 0);

            if (!applyRewrite(sd, helper, mhaOp, mhaInputs, mhaOutputs, graphOutputs,
                    qRaw.name(), kRaw.name(), cosName, sinName,
                    numHeads, scale, useCausalMask, ropeType)) {
                return false;
            }
            removeIfDead(sd, helper, graphOutputs, qSliceOp.getName(), qInName);
            removeIfDead(sd, helper, graphOutputs, kSliceOp.getName(), kInName);
            removeIfDead(sd, helper, graphOutputs, outReshapeOp.getName(), qkOut3dName);
            removeIfDead(sd, helper, graphOutputs, ropeOp.getName(), ropeOutName);
            removeIfDead(sd, helper, graphOutputs, inReshapeOp.getName(), inReshapeOutName);
            if (qkSliceOp != null && !sliceBaseName.equals(qkSliceName)) {
                removeIfDead(sd, helper, graphOutputs, qkSliceOp.getName(), qkSliceName);
            }
            log.debug("FuseRoPEIntoOnnxMultiHeadAttention: fused merged QK FusedRoPE (headDim={}, ropeType={}) into {}",
                    headDim, ropeType, mhaOp.getName());
            return true;
        }

        private boolean applyRewrite(SameDiff sd, OptimizationHelper helper, SameDiffOp oldMhaOp,
                                     List<String> mhaInputs, List<String> mhaOutputs, List<String> graphOutputs,
                                     String qRawName, String kRawName, String cosName, String sinName,
                                     int numHeads, double scale, boolean useCausalMask, int ropeType) {
            SDVariable qRaw = sd.getVariable(qRawName);
            SDVariable kRaw = sd.getVariable(kRawName);
            SDVariable vVar = sd.getVariable(mhaInputs.get(2));
            SDVariable attnBias = sd.getVariable(mhaInputs.get(3));
            SDVariable pastKey = sd.getVariable(mhaInputs.get(4));
            SDVariable pastValue = sd.getVariable(mhaInputs.get(5));
            SDVariable cachePos = sd.getVariable(mhaInputs.get(6));
            SDVariable cosVar = sd.getVariable(cosName);
            SDVariable sinVar = sd.getVariable(sinName);
            if (qRaw == null || kRaw == null || vVar == null || cachePos == null || cosVar == null || sinVar == null) {
                return false;
            }

            List<String> origOutNames = new ArrayList<>(mhaOutputs);
            int numOutputs = origOutNames.size();
            SDVariable[] newOuts = new OnnxMultiHeadAttention(sd, qRaw, kRaw, vVar,
                    attnBias, pastKey, pastValue, cachePos, cosVar, sinVar,
                    numHeads, scale, useCausalMask, ropeType, numOutputs).outputVariables();
            if (newOuts == null || newOuts.length != numOutputs) {
                return false;
            }
            List<String> tempOutNames = new ArrayList<>(numOutputs);
            boolean[] wasOutput = new boolean[numOutputs];
            for (int i = 0; i < numOutputs; i++) {
                tempOutNames.add(newOuts[i].name());
                OptimizationUtils.replaceOpInputsWith(sd, helper, origOutNames.get(i), newOuts[i].name());
                wasOutput[i] = graphOutputs != null && graphOutputs.remove(origOutNames.get(i));
            }
            OptimizationUtils.removeOp(sd, helper, oldMhaOp.getName());
            for (int i = 0; i < numOutputs; i++) {
                OptimizationUtils.removeVariable(sd, helper, origOutNames.get(i));
            }
            for (int i = 0; i < numOutputs; i++) {
                String origName = origOutNames.get(i);
                String tempName = tempOutNames.get(i);
                sd.renameVariable(tempName, origName);
                if (helper != null) {
                    helper.updateVariable(tempName, null);
                    helper.updateVariable(origName, sd.getVariables().get(origName));
                }
                if (wasOutput[i]) {
                    graphOutputs.add(origName);
                }
            }
            return true;
        }

        private void cleanupChain(SameDiff sd, OptimizationHelper helper, List<String> graphOutputs, RopeChain chain) {
            removeIfDead(sd, helper, graphOutputs, chain.outReshapeOp.getName(), chain.outReshapeOutName);
            removeIfDead(sd, helper, graphOutputs, chain.ropeOp.getName(), chain.ropeOutName);
            removeIfDead(sd, helper, graphOutputs, chain.inReshapeOp.getName(), chain.inReshapeOutName);
        }

        private Long extractReshape4dHeadDim(SameDiff sd, OptimizationHelper helper,
                                             ArrayHolder constantArrays, ArrayHolder variablesArrays,
                                             String targetShapeVarName) {
            // Case 1: constant 1D length-4 int shape [B, S, H, D]
            INDArray constShape = getStaticArray(sd, constantArrays, variablesArrays, targetShapeVarName);
            if (constShape != null && constShape.dataType().isIntType()
                    && constShape.rank() == 1 && constShape.length() == 4) {
                long d = constShape.getLong(3);
                return d > 0 ? d : null;
            }
            // Case 2: stack(axis=0, dim0, dim1, numHeadsConst, headDimConst)
            SameDiffOp stackOp = producerOp(sd, helper, targetShapeVarName);
            if (stackOp == null || stackOp.getOp() == null
                    || !"stack".equals(stackOp.getOp().opName())
                    || !(stackOp.getOp() instanceof DynamicCustomOp)) {
                return null;
            }
            long[] stackIArgs = ((DynamicCustomOp) stackOp.getOp()).iArgs();
            if (stackIArgs != null && stackIArgs.length > 0 && stackIArgs[0] != 0L) return null;
            List<String> stackIns = stackOp.getInputsToOp();
            if (stackIns == null || stackIns.size() != 4) return null;
            INDArray dim3Arr = getStaticArray(sd, constantArrays, variablesArrays, stackIns.get(3));
            if (dim3Arr == null || !dim3Arr.dataType().isIntType() || dim3Arr.length() != 1 || dim3Arr.rank() > 1) {
                return null;
            }
            long d = dim3Arr.getLong(0);
            return d > 0 ? d : null;
        }

        private long[] extractRank3LastAxisSlice(SameDiffOp sliceOp) {
            if (sliceOp == null || sliceOp.getOp() == null
                    || !"strided_slice".equals(sliceOp.getOp().opName())
                    || !(sliceOp.getOp() instanceof DynamicCustomOp)) {
                return null;
            }
            List<String> ins = sliceOp.getInputsToOp();
            if (ins == null || ins.size() != 1) return null;
            long[] ia = ((DynamicCustomOp) sliceOp.getOp()).iArgs();
            if (ia == null || ia.length != 14) return null;
            if (ia[0] != 3L || ia[1] != 0L || ia[2] != 3L || ia[3] != 0L || ia[4] != 0L) return null;
            if (ia[11] != 1L || ia[12] != 1L || ia[13] != 1L) return null;
            long begin = ia[7];
            long end = ia[10];
            if (begin < 0 || end <= begin) return null;
            return new long[]{begin, end};
        }

        private INDArray getStaticArray(SameDiff sd, ArrayHolder constantArrays,
                                        ArrayHolder variablesArrays, String varName) {
            Variable v = sd.getVariables().get(varName);
            if (v == null || v.getVariable() == null) return null;
            VariableType vt = v.getVariable().getVariableType();
            if (vt != VariableType.CONSTANT && vt != VariableType.VARIABLE) return null;
            INDArray arr = constantArrays != null ? constantArrays.getArray(varName) : null;
            if (arr == null && variablesArrays != null) arr = variablesArrays.getArray(varName);
            if (arr == null) {
                try {
                    arr = sd.getArrForVarName(varName);
                } catch (Exception ignored) {
                    return null;
                }
            }
            return arr;
        }

        private boolean isGraphOutput(List<String> graphOutputs, String varName) {
            return graphOutputs != null && graphOutputs.contains(varName);
        }

        private boolean isSoleConsumer(SameDiff sd, OptimizationHelper helper, String varName, String opName) {
            Variable v = getVar(sd, helper, varName);
            if (v == null || v.getInputsForOp() == null || v.getInputsForOp().size() != 1) return false;
            return opName.equals(v.getInputsForOp().get(0));
        }

        private void removeIfDead(SameDiff sd, OptimizationHelper helper, List<String> graphOutputs,
                                  String opName, String outVarName) {
            if (outVarName == null || (graphOutputs != null && graphOutputs.contains(outVarName))) return;
            Variable v = getVar(sd, helper, outVarName);
            if (v != null && v.getInputsForOp() != null && !v.getInputsForOp().isEmpty()) return;
            if (sd.getOps().containsKey(opName)) {
                OptimizationUtils.removeOp(sd, helper, opName);
            }
            if (sd.getVariables().containsKey(outVarName)) {
                OptimizationUtils.removeVariable(sd, helper, outVarName);
            }
        }

        private Variable getVar(SameDiff sd, OptimizationHelper helper, String name) {
            Variable v = helper != null ? helper.getVariable(name) : null;
            return v != null ? v : sd.getVariables().get(name);
        }

        private SameDiffOp producerOp(SameDiff sd, OptimizationHelper helper, String varName) {
            Variable v = getVar(sd, helper, varName);
            if (v == null || v.getOutputOfOp() == null) return null;
            return sd.getOps().get(v.getOutputOfOp());
        }

        private static String uniqueVarName(SameDiff sd, String base) {
            String candidate = base;
            int suffix = 0;
            while (sd.hasVariable(candidate)) {
                candidate = base + "_" + (suffix++);
            }
            return candidate;
        }
    }
}
