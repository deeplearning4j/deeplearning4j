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
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.optimize.OptimizationHelper;
import org.nd4j.autodiff.samediff.optimize.Optimizer;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.autodiff.samediff.serde.FlatBuffersMapper;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MulOp;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.shape.StridedSlice;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ConvInteger;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DynamicQuantizeLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwiglu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatMulInteger;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMul;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Swish;
import org.nd4j.common.config.ND4JInferenceWeightDataType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.*;

/**
 * Quantization-related optimizations for reducing model precision and improving performance.
 *
 * This class provides optimizations for:
 * - Quantizing weights from FP32 to FP16 (2x memory reduction)
 * - Fusing quantize/dequantize operations that cancel each other
 * - Removing redundant cast operations
 * - Mixed precision inference patterns
 */
@Slf4j
public class QuantizationOptimizations extends BaseOptimizerSet {

    /**
     * Explicit deterministic pass order:
     * <ol>
     *   <li>{@link RemoveRedundantCasts} cleans up casts before fusion.</li>
     *   <li>{@link FuseMixedPrecisionGatedMLP} runs before {@link FuseSkipRmsNormIntoMixedLinearAndSwiglu}
     *       so SwiGLU projections form {@code fused_gemm_swiglu} before skip_rms_norm folding.</li>
     *   <li>{@link QuantizeConstantsToFP16}/{@link QuantizeConstantsToINT8} run after the fusion
     *       passes so Iteration 1's {@code ActivationFusionOptimizations} can form {@code swish_mul}
     *       before FP16 weight conversion exposes mixed-precision matmuls to skip_rms_norm folding.</li>
     * </ol>
     */
    @Override
    public List<Optimizer> getOptimizers() {
        return Arrays.<Optimizer>asList(
                new RemoveRedundantCasts(),
                new FuseIntegerOpDequantize(),
                new FuseMixedPrecisionGatedMLP(),
                new FuseSkipRmsNormIntoMixedLinearAndSwiglu(),
                new QuantizeConstantsToFP16(),
                new QuantizeConstantsToINT8()
        );
    }

    /**
     * Precision-preserving subset of {@link QuantizationOptimizations} containing only
     * {@link RemoveRedundantCasts} and {@link FuseIntegerOpDequantize}, safe for
     * {@code GraphOptimizer.defaultCorrectnessOptimizations()} and FP32-preserved inference
     * caches without casting weights to FP16/BF16/INT8.
     */
    public static BaseOptimizerSet precisionPreservingOptimizations() {
        return new BaseOptimizerSet() {
            @Override
            public List<Optimizer> getOptimizers() {
                return Arrays.<Optimizer>asList(
                        new RemoveRedundantCasts(),
                        new FuseIntegerOpDequantize()
                );
            }
        };
    }

    /**
     * Applies the configured inference weight storage policy to eligible dense FP32
     * constants and variables.
     *
     * <p>{@code nd4j.optimizer.weightDtype} accepts fp32, fp16, bf16, fp8,
     * fp8_e5m2, int8, and int4. FP16 is the default. The legacy fp16/bf16
     * booleans are honored only when the explicit dtype is absent.</p>
     *
     * <p>INT8 and INT4 are packed representations, not dense integer casts. A
     * format-aware importer must create their packed arrays, scale/layout metadata,
     * and quantized matmul nodes before this pass runs. Dense FP32 weights with an
     * integer policy are rejected instead of silently falling back.</p>
     *
     * Runs once on the first op encountered.
     */
    public static class QuantizeConstantsToFP16 implements Optimizer {

        private boolean applied = false;

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (applied) return false;
            applied = true;

            ND4JInferenceWeightDataType weightType = ND4JInferenceWeightDataType.resolve();
            if (weightType == ND4JInferenceWeightDataType.FLOAT32) {
                return false;
            }
            if (weightType.isPackedInteger()) {
                long denseWeightCount = countEligibleFp32Weights(sd);
                if (denseWeightCount > 0) {
                    throw new IllegalStateException("Weight dtype " + weightType.canonicalName()
                            + " requires a format-aware packed-weight importer; found "
                            + denseWeightCount + " eligible dense FP32 arrays");
                }
                log.info("Packed {} weight policy already satisfied by the imported graph",
                        weightType.canonicalName().toUpperCase(Locale.ROOT));
                return false;
            }

            DataType targetType = toDataType(weightType);
            int count = quantizeAllToType(sd, targetType);
            if (count > 0) {
                log.info("Full {} weight conversion: {} arrays converted to {}",
                        weightType.canonicalName().toUpperCase(Locale.ROOT), count, targetType);
                return true;
            }
            return false;
        }

        /**
         * Convert all FP32 CONSTANT and VARIABLE arrays to HALF for full FP16 inference.
         */
        public static int quantizeAllToHalf(SameDiff sd) {
            return quantizeAllToType(sd, DataType.HALF);
        }

        /**
         * Convert all FP32 CONSTANT and VARIABLE arrays to BFLOAT16 for full BF16 inference.
         */
        public static int quantizeAllToBFloat16(SameDiff sd) {
            return quantizeAllToType(sd, DataType.BFLOAT16);
        }

        /**
         * Convert all FP32 CONSTANT and VARIABLE arrays to a target low-precision dtype.
         *
         * FP16 is broadly supported on CUDA tensor-core paths.
         * BF16 and FP8 support depend on backend/hardware capabilities and are best used
         * when the runtime path has matching kernels enabled.
         *
         * Integer-typed arrays (LONG, INT, etc.) are not affected.
         *
         * Minimum number of elements for an array to be quantized to low precision.
         * Only large 2D+ weight matrices benefit from reduced precision.
         * Small arrays (biases, normalization gammas/betas, scalars) stay FP32
         * because element-wise ops may not handle mixed low-precision and FLOAT
         * correctly and the memory savings are negligible.
         */
        private static final long MIN_ELEMENTS_FOR_LOW_PRECISION = 1024;

        private static DataType toDataType(ND4JInferenceWeightDataType weightType) {
            switch (weightType) {
                case FLOAT16:
                    return DataType.HALF;
                case BFLOAT16:
                    return DataType.BFLOAT16;
                case FLOAT8_E4M3:
                    return DataType.FLOAT8;
                case FLOAT8_E5M2:
                    return DataType.FLOAT8_E5M2;
                default:
                    throw new IllegalArgumentException("Weight dtype cannot be represented as a dense floating array: "
                            + weightType.canonicalName());
            }
        }

        private static long countEligibleFp32Weights(SameDiff sd) {
            Set<String> protectedInputs = MatmulArithmeticPolicy.protectedInputs(sd);
            long count = 0;
            for (String name : sd.getConstantArrays().arrayNames()) {
                if (!protectedInputs.contains(name) && isEligibleDenseFp32Weight(sd.getConstantArrays().getArray(name))) {
                    count++;
                }
            }
            for (String name : sd.getVariablesArrays().arrayNames()) {
                if (!protectedInputs.contains(name) && isEligibleDenseFp32Weight(sd.getVariablesArrays().getArray(name))) {
                    count++;
                }
            }
            return count;
        }

        private static boolean isEligibleDenseFp32Weight(INDArray array) {
            return array != null
                    && array.dataType() == DataType.FLOAT
                    && array.rank() >= 2
                    && array.length() >= MIN_ELEMENTS_FOR_LOW_PRECISION;
        }

        private static String modeName(DataType targetType) {
            if (targetType == DataType.HALF) {
                return "FP16";
            }
            if (targetType == DataType.BFLOAT16) {
                return "BF16";
            }
            if (targetType == DataType.FLOAT8) {
                return "FP8_E4M3";
            }
            if (targetType == DataType.FLOAT8_E5M2) {
                return "FP8_E5M2";
            }
            throw new IllegalArgumentException("Unsupported floating weight dtype: " + targetType);
        }

        /**
         * Quantize all large FP32 constants/variables to a low-precision floating target type.
         *
         * <p>Constants are converted in-place to the selected floating storage dtype.
         * Model implementations may promote accumulation or numerically sensitive operations
         * to FP32 while retaining the reduced weight footprint.</p>
         */
        public static int quantizeAllToType(SameDiff sd, DataType targetType) {
            if (targetType != DataType.HALF
                    && targetType != DataType.BFLOAT16
                    && targetType != DataType.FLOAT8
                    && targetType != DataType.FLOAT8_E5M2) {
                throw new IllegalArgumentException("Unsupported low-precision floating target type: " + targetType);
            }
            Set<String> protectedInputs = MatmulArithmeticPolicy.protectedInputs(sd);
            ArrayHolder constantArrays = sd.getConstantArrays();
            ArrayHolder variableArrays = sd.getVariablesArrays();
            int quantizedCount = 0;
            int skippedCount = 0;
            long fp32Bytes = 0;
            long quantizedBytes = 0;
            String modeName = modeName(targetType);

            List<INDArray> replaced = new ArrayList<>();

            for (String name : new ArrayList<>(constantArrays.arrayNames())) {
                INDArray arr = constantArrays.getArray(name);
                if (!protectedInputs.contains(name) && arr != null && arr.dataType() == DataType.FLOAT) {
                    if (arr.rank() >= 2 && arr.length() >= MIN_ELEMENTS_FOR_LOW_PRECISION) {
                        fp32Bytes += arr.length() * 4;
                        INDArray quantizedArr = OptimizationUtils.markConstant(arr.castTo(targetType));
                        constantArrays.removeArray(name);
                        constantArrays.setArray(name, quantizedArr);
                        if (quantizedArr != arr) {
                            replaced.add(arr);
                        }
                        quantizedBytes += arr.length() * targetType.width();
                        quantizedCount++;
                    } else {
                        skippedCount++;
                    }
                }
            }

            for (String name : new ArrayList<>(variableArrays.arrayNames())) {
                INDArray arr = variableArrays.getArray(name);
                if (!protectedInputs.contains(name) && arr != null && arr.dataType() == DataType.FLOAT) {
                    if (arr.rank() >= 2 && arr.length() >= MIN_ELEMENTS_FOR_LOW_PRECISION) {
                        fp32Bytes += arr.length() * 4;
                        // Match SameDiffSerializer's immutability contract for inference weights so
                        // cold ONNX imports (whose weights arrive as VariableType.VARIABLE with
                        // isConstant=false) hit the mixed-precision matmul cast cache on first run.
                        INDArray quantizedArr = OptimizationUtils.markConstant(arr.castTo(targetType));
                        variableArrays.removeArray(name);
                        variableArrays.setArray(name, quantizedArr);
                        if (quantizedArr != arr) {
                            replaced.add(arr);
                        }
                        quantizedBytes += arr.length() * targetType.width();
                        quantizedCount++;
                    } else {
                        skippedCount++;
                    }
                }
            }

            releaseReplacedArrays(sd, replaced);

            if (quantizedCount > 0) {
                ensureGatedDeltaRuleFp32Inputs(sd);
                ensureMtpHiddenCarryDtypeContract(sd);
                log.info("{} quantization: {} arrays quantized ({}MB -> {}MB, {}x reduction), {} small kept FP32",
                    modeName, quantizedCount, fp32Bytes / (1024 * 1024), quantizedBytes / (1024 * 1024),
                    String.format("%.1f", (double) fp32Bytes / Math.max(1, quantizedBytes)),
                    skippedCount);
            }

            return quantizedCount;
        }

        /**
         * Post-build weight quantization can lower target_hidden_states and mtp_hidden_states
         * to HALF/BF16 while the mtp_target_hidden_states placeholder remains FP32, causing a
         * carry dtype mismatch in autoregressive_decode. Wrap the producer inputs of
         * target_hidden_states and mtp_hidden_states in a Cast to mtp_target_hidden_states's
         * dtype while preserving their exact output variable names.
         */
        private static void ensureMtpHiddenCarryDtypeContract(SameDiff sd) {
            SDVariable mtpInput = sd.getVariable("mtp_target_hidden_states");
            if (mtpInput == null || mtpInput.dataType() == null || !mtpInput.dataType().isFPType()) {
                return;
            }
            DataType targetDtype = mtpInput.dataType();
            for (String carryOutName : new String[]{"target_hidden_states", "mtp_hidden_states"}) {
                Variable outInternal = sd.getVariables().get(carryOutName);
                if (outInternal == null || outInternal.getOutputOfOp() == null) {
                    continue;
                }
                SameDiffOp producerOp = sd.getOps().get(outInternal.getOutputOfOp());
                if (producerOp == null || producerOp.getInputsToOp() == null || producerOp.getInputsToOp().size() != 1) {
                    continue;
                }
                String origInputName = producerOp.getInputsToOp().get(0);
                SDVariable origInputVar = sd.getVariable(origInputName);
                if (origInputVar == null) {
                    continue;
                }
                Variable origInternal = sd.getVariables().get(origInputName);
                if (origInternal != null && origInternal.getOutputOfOp() != null) {
                    SameDiffOp upstream = sd.getOps().get(origInternal.getOutputOfOp());
                    if (upstream != null && upstream.getOp() instanceof Cast) {
                        long[] uIArgs = ((Cast) upstream.getOp()).iArgs();
                        if (uIArgs != null && uIArgs.length > 0
                                && FlatBuffersMapper.getDataTypeFromByte((byte) uIArgs[0]) == targetDtype) {
                            continue;
                        }
                    }
                }
                String castName = carryOutName + "_mtp_fp32_cast";
                int suffix = 0;
                while (sd.hasVariable(castName)) {
                    castName = carryOutName + "_mtp_fp32_cast_" + (++suffix);
                }
                SDVariable castVar = origInputVar.castTo(castName, targetDtype);
                List<String> newInputs = new ArrayList<>(producerOp.getInputsToOp());
                newInputs.set(0, castVar.name());
                producerOp.setInputsToOp(newInputs);
                if (origInternal != null && origInternal.getInputsForOp() != null) {
                    origInternal.getInputsForOp().remove(producerOp.getName());
                }
                Variable castInternal = sd.getVariables().get(castVar.name());
                if (castInternal != null) {
                    if (castInternal.getInputsForOp() == null) {
                        castInternal.setInputsForOp(new ArrayList<>());
                    }
                    if (!castInternal.getInputsForOp().contains(producerOp.getName())) {
                        castInternal.getInputsForOp().add(producerOp.getName());
                    }
                }
            }
        }

        /**
         * Post-build weight quantization can lower Q/K/V producers to HALF/BF16 while recurrent
         * state placeholders (past_gdn_state.*) and 1D gate parameters (ssm_a, dt.bias) remain
         * FP32. Ensure gated_delta_rule / gated_delta_rule_with_prefix receive uniform FP32
         * Q, K, V, beta, and gate inputs matching their FP32 state placeholder.
         */
        private static void ensureGatedDeltaRuleFp32Inputs(SameDiff sd) {
            List<SameDiffOp> gdnOps = new ArrayList<>();
            for (SameDiffOp op : sd.getOps().values()) {
                String opName = op.getOp() != null ? op.getOp().opName() : null;
                if ("gated_delta_rule".equals(opName) || "gated_delta_rule_with_prefix".equals(opName)) {
                    gdnOps.add(op);
                }
            }
            if (gdnOps.isEmpty()) {
                return;
            }
            for (SameDiffOp op : gdnOps) {
                List<String> inputs = op.getInputsToOp();
                if (inputs == null || inputs.size() < 5) {
                    continue;
                }
                DataType targetDtype = DataType.FLOAT;
                for (int i = 5; i < inputs.size(); i++) {
                    SDVariable extra = sd.getVariable(inputs.get(i));
                    if (extra != null && extra.dataType() != null && extra.dataType().isFPType()) {
                        targetDtype = extra.dataType();
                        break;
                    }
                }
                List<String> updatedInputs = new ArrayList<>(inputs);
                boolean changed = false;
                for (int i = 0; i < 5; i++) {
                    if (wrapInputInCastIfNeeded(sd, op, updatedInputs, i, targetDtype, "_gdn_fp32_cast_" + i)) {
                        changed = true;
                    }
                }
                if (changed) {
                    op.setInputsToOp(updatedInputs);
                }

                // Downstream of gated_delta_rule (whose output stays targetDtype=FP32),
                // FuseRmsNormGated may have fused ssm_norm + swish_mul into 3-input
                // rms_norm(gdnOut[FP32], gamma, gate). Ensure gate matches gdnOut's FP32
                // dtype while preserving the FP32 gdn_proj activation precision.
                List<String> gdnOutputs = op.getOutputsOfOp();
                if (gdnOutputs == null || gdnOutputs.isEmpty()) {
                    continue;
                }
                String gdnOutName = gdnOutputs.get(0);
                Variable gdnOutVar = sd.getVariables().get(gdnOutName);
                if (gdnOutVar == null || gdnOutVar.getInputsForOp() == null) {
                    continue;
                }
                for (String consumerName : new ArrayList<>(gdnOutVar.getInputsForOp())) {
                    SameDiffOp consumerOp = sd.getOps().get(consumerName);
                    if (consumerOp == null || !(consumerOp.getOp() instanceof RmsNorm)) {
                        continue;
                    }
                    List<String> rmsInputs = consumerOp.getInputsToOp();
                    if (rmsInputs == null || rmsInputs.isEmpty() || !gdnOutName.equals(rmsInputs.get(0))) {
                        continue;
                    }
                    if (rmsInputs.size() == 3) {
                        List<String> newRmsInputs = new ArrayList<>(rmsInputs);
                        if (wrapInputInCastIfNeeded(sd, consumerOp, newRmsInputs, 2, targetDtype, "_gdn_gate_fp32_cast")) {
                            consumerOp.setInputsToOp(newRmsInputs);
                        }
                    } else if (rmsInputs.size() == 2) {
                        List<String> rmsOutputs = consumerOp.getOutputsOfOp();
                        if (rmsOutputs == null || rmsOutputs.isEmpty()) {
                            continue;
                        }
                        Variable normOutVar = sd.getVariables().get(rmsOutputs.get(0));
                        if (normOutVar == null || normOutVar.getInputsForOp() == null) {
                            continue;
                        }
                        for (String gateConsumerName : new ArrayList<>(normOutVar.getInputsForOp())) {
                            SameDiffOp gateConsumer = sd.getOps().get(gateConsumerName);
                            if (gateConsumer == null || !(gateConsumer.getOp() instanceof SwishMul)) {
                                continue;
                            }
                            List<String> smInputs = gateConsumer.getInputsToOp();
                            if (smInputs != null && smInputs.size() == 2 && rmsOutputs.get(0).equals(smInputs.get(1))) {
                                List<String> newSmInputs = new ArrayList<>(smInputs);
                                if (wrapInputInCastIfNeeded(sd, gateConsumer, newSmInputs, 0, targetDtype, "_gdn_gate_fp32_cast")) {
                                    gateConsumer.setInputsToOp(newSmInputs);
                                }
                            }
                        }
                    }
                }
                // After forcing GDN -> rms_norm -> swish_mul -> gdn_proj to targetDtype (FP32),
                // ensure any downstream skip_rms_norm whose residual input was lowered to HALF/BF16
                // (e.g. gather(embed_tokens[HALF])) is promoted to targetDtype so skip_rms_norm's
                // strict input[0].dtype == input[1].dtype contract holds.
                ensureDownstreamSkipRmsNormMatchesDtype(sd, gdnOutName, targetDtype);
            }
        }

        private static void ensureDownstreamSkipRmsNormMatchesDtype(SameDiff sd, String startVarName,
                                                                    DataType targetDtype) {
            Deque<String> queue = new ArrayDeque<>();
            Set<String> visited = new HashSet<>();
            queue.add(startVarName);
            visited.add(startVarName);
            int steps = 0;
            while (!queue.isEmpty() && steps < 32) {
                steps++;
                String curVar = queue.poll();
                Variable vMeta = sd.getVariables().get(curVar);
                if (vMeta == null || vMeta.getInputsForOp() == null) {
                    continue;
                }
                for (String consumerName : new ArrayList<>(vMeta.getInputsForOp())) {
                    SameDiffOp consumer = sd.getOps().get(consumerName);
                    if (consumer == null || consumer.getOp() == null) {
                        continue;
                    }
                    if (consumer.getOp() instanceof SkipRmsNorm) {
                        List<String> sInputs = consumer.getInputsToOp();
                        if (sInputs == null || sInputs.size() < 2) {
                            continue;
                        }
                        int matchedIdx = -1;
                        if (curVar.equals(sInputs.get(0))) {
                            matchedIdx = 0;
                        } else if (curVar.equals(sInputs.get(1))) {
                            matchedIdx = 1;
                        }
                        if (matchedIdx < 0) {
                            continue;
                        }
                        int otherIdx = 1 - matchedIdx;
                        DataType otherDtype = resolveLiveArrayDtype(sd, sInputs.get(otherIdx), new HashSet<>(), 0);
                        if (otherDtype != null && otherDtype != targetDtype) {
                            List<String> newSkipInputs = new ArrayList<>(sInputs);
                            if (wrapInputInCastIfNeeded(sd, consumer, newSkipInputs, otherIdx, targetDtype, "_gdn_res_fp32_cast")) {
                                consumer.setInputsToOp(newSkipInputs);
                            }
                        }
                        continue;
                    }
                    String opName = consumer.getOp().opName();
                    if ("rms_norm".equals(opName) || "swish_mul".equals(opName) || "multiply".equals(opName)
                            || "reshape".equals(opName) || "reshape_no_copy".equals(opName)
                            || "permute".equals(opName) || "matmul".equals(opName) || "mmul".equals(opName)) {
                        List<String> outs = consumer.getOutputsOfOp();
                        if (outs != null && !outs.isEmpty()) {
                            String nextVar = outs.get(0);
                            if (nextVar != null && visited.add(nextVar)) {
                                queue.add(nextVar);
                            }
                        }
                    }
                }
            }
        }

        private static DataType resolveLiveArrayDtype(SameDiff sd, String varName, Set<String> visiting, int depth) {
            if (varName == null || depth > 24 || !visiting.add(varName)) {
                return null;
            }
            INDArray cArr = sd.getConstantArrays() != null ? sd.getConstantArrays().getArray(varName) : null;
            if (cArr != null) {
                return cArr.dataType();
            }
            INDArray vArr = sd.getVariablesArrays() != null ? sd.getVariablesArrays().getArray(varName) : null;
            if (vArr != null) {
                return vArr.dataType();
            }
            Variable vMeta = sd.getVariables().get(varName);
            if (vMeta == null || vMeta.getOutputOfOp() == null) {
                SDVariable sdVar = sd.getVariable(varName);
                return sdVar != null ? sdVar.dataType() : null;
            }
            SameDiffOp prod = sd.getOps().get(vMeta.getOutputOfOp());
            if (prod == null || prod.getOp() == null) {
                SDVariable sdVar = sd.getVariable(varName);
                return sdVar != null ? sdVar.dataType() : null;
            }
            if (prod.getOp() instanceof Cast) {
                long[] iArgs = ((Cast) prod.getOp()).iArgs();
                if (iArgs != null && iArgs.length > 0) {
                    return FlatBuffersMapper.getDataTypeFromByte((byte) iArgs[0]);
                }
            }
            String opName = prod.getOp().opName();
            if ("gated_delta_rule".equals(opName) || "gated_delta_rule_with_prefix".equals(opName)) {
                return DataType.FLOAT;
            }
            List<String> ins = prod.getInputsToOp();
            if (ins != null && !ins.isEmpty()) {
                if ("matmul".equals(opName) || "mmul".equals(opName) || "add".equals(opName)
                        || "multiply".equals(opName) || "skip_rms_norm".equals(opName)) {
                    DataType first = resolveLiveArrayDtype(sd, ins.get(0), visiting, depth + 1);
                    DataType second = ins.size() > 1 ? resolveLiveArrayDtype(sd, ins.get(1), visiting, depth + 1) : null;
                    if (first == DataType.DOUBLE || second == DataType.DOUBLE) {
                        return DataType.DOUBLE;
                    }
                    if (first == DataType.FLOAT || second == DataType.FLOAT) {
                        return DataType.FLOAT;
                    }
                    return first != null ? first : second;
                }
                return resolveLiveArrayDtype(sd, ins.get(0), visiting, depth + 1);
            }
            SDVariable sdVar = sd.getVariable(varName);
            return sdVar != null ? sdVar.dataType() : null;
        }

        private static boolean wrapInputInCastIfNeeded(SameDiff sd, SameDiffOp op, List<String> updatedInputs,
                                                       int inputIdx, DataType targetDtype, String suffixBase) {
            String origName = updatedInputs.get(inputIdx);
            SDVariable origVar = sd.getVariable(origName);
            if (origVar == null) {
                return false;
            }
            Variable origInternal = sd.getVariables().get(origName);
            if (origInternal != null && origInternal.getOutputOfOp() != null) {
                SameDiffOp producer = sd.getOps().get(origInternal.getOutputOfOp());
                if (producer != null && producer.getOp() instanceof Cast) {
                    long[] pIArgs = ((Cast) producer.getOp()).iArgs();
                    if (pIArgs != null && pIArgs.length > 0
                            && FlatBuffersMapper.getDataTypeFromByte((byte) pIArgs[0]) == targetDtype) {
                        return false;
                    }
                }
            }
            String castName = origName + suffixBase;
            int suffix = 0;
            while (sd.hasVariable(castName)) {
                castName = origName + suffixBase + "_" + (++suffix);
            }
            SDVariable castVar = origVar.castTo(castName, targetDtype);
            updatedInputs.set(inputIdx, castVar.name());
            if (origInternal != null && origInternal.getInputsForOp() != null) {
                origInternal.getInputsForOp().remove(op.getName());
            }
            Variable castInternal = sd.getVariables().get(castVar.name());
            if (castInternal != null) {
                if (castInternal.getInputsForOp() == null) {
                    castInternal.setInputsForOp(new ArrayList<>());
                }
                if (!castInternal.getInputsForOp().contains(op.getName())) {
                    castInternal.getInputsForOp().add(op.getName());
                }
            }
            return true;
        }

        private static void releaseReplacedArrays(SameDiff sd, List<INDArray> replaced) {
            OptimizationUtils.releaseIfUnreferenced(sd, replaced);
        }

    }

    /**
     * Quantizes FP32 constants to INT8 for 4x memory reduction.
     * Uses symmetric quantization (zero_point = 0) for better performance.
     *
     * Quantization formula: y = round(x / scale)
     * Dequantization formula: x = y * scale
     *
     * where scale = max_abs(x) / 127 (for INT8 range -127 to 127)
     *
     * After quantization, use {@link #dequantizeFromInt8(INDArray, QuantizationInfo)}
     * with the stored {@link QuantizationInfo} to restore each array to FP32.
     */
    public static class QuantizeConstantsToINT8 implements Optimizer {

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            return false;
        }

        /**
         * Apply INT8 quantization to all FP32 constants in the graph.
         * Returns a map of constant name -&gt; quantization info (scale, zero_point)
         *
         * @param sd SameDiff graph
         * @return map of constant names to quantization info
         */
        public static Map<String, QuantizationInfo> quantizeAllConstants(SameDiff sd) {
            Set<String> protectedInputs = MatmulArithmeticPolicy.protectedInputs(sd);
            ArrayHolder constantArrays = sd.getConstantArrays();
            List<String> constantNames = new ArrayList<>(constantArrays.arrayNames());

            Map<String, QuantizationInfo> quantizationInfo = new HashMap<>();
            int quantizedCount = 0;
            long fp32Bytes = 0;
            long int8Bytes = 0;

            for (String name : constantNames) {
                INDArray arr = constantArrays.getArray(name);
                if (!protectedInputs.contains(name) && arr != null && arr.dataType() == DataType.FLOAT) {
                    fp32Bytes += arr.length() * 4;

                    QuantizationInfo info = computeQuantizationInfo(arr);
                    INDArray int8Arr = OptimizationUtils.markConstant(quantizeToInt8(arr, info));
                    constantArrays.setArray(name, int8Arr);

                    int8Bytes += arr.length() * 1;
                    quantizedCount++;

                    quantizationInfo.put(name, info);

                    log.debug("Quantized constant {} to INT8: {} elements, {}KB -> {}KB",
                        name, arr.length(), (arr.length() * 4) / 1024, (arr.length() * 1) / 1024);
                }
            }

            if (quantizedCount > 0) {
                log.info("INT8 Quantization: {} constants quantized, {}KB -> {}KB ({}x reduction)",
                    quantizedCount, fp32Bytes / 1024, int8Bytes / 1024,
                    String.format("%.1f", (double) fp32Bytes / int8Bytes));
            }

            return quantizationInfo;
        }

        /**
         * Compute quantization info (scale and zero_point) for a given array.
         */
        public static QuantizationInfo computeQuantizationInfo(INDArray arr) {
            float maxAbs = arr.amaxNumber().floatValue();
            float scale = maxAbs > 0 ? maxAbs / 127.0f : 1.0f;
            return new QuantizationInfo(scale, 0);
        }

        /**
         * Quantize an array to INT8 using the given quantization info.
         */
        public static INDArray quantizeToInt8(INDArray arr, QuantizationInfo info) {
            INDArray scaled = arr.div(info.scale);
            // Round to nearest integer, clamp to INT8 range, then cast
            INDArray rounded = Nd4j.math().round(scaled);
            INDArray clamped = Nd4j.math().clipByValue(rounded, -127, 127);
            return clamped.castTo(DataType.INT8);
        }

        /**
         * Dequantize an INT8 array back to FP32 using the given quantization info.
         */
        public static INDArray dequantizeFromInt8(INDArray arr, QuantizationInfo info) {
            INDArray floatArr = arr.castTo(DataType.FLOAT);
            return floatArr.mul(info.scale);
        }

        /**
         * Apply INT8 quantization and store scales as separate constants.
         * This allows later retrieval for dequantization.
         *
         * @param sd SameDiff graph
         * @return map of constant names to their quantization info
         */
        public static Map<String, QuantizationInfo> quantizeAllConstantsWithScales(SameDiff sd) {
            Set<String> protectedInputs = MatmulArithmeticPolicy.protectedInputs(sd);
            ArrayHolder constantArrays = sd.getConstantArrays();
            List<String> constantNames = new ArrayList<>(constantArrays.arrayNames());

            Map<String, QuantizationInfo> quantizationInfo = new HashMap<>();
            int quantizedCount = 0;
            long fp32Bytes = 0;
            long int8Bytes = 0;

            for (String name : constantNames) {
                INDArray arr = constantArrays.getArray(name);
                if (!protectedInputs.contains(name) && arr != null && arr.dataType() == DataType.FLOAT) {
                    fp32Bytes += arr.length() * 4;

                    QuantizationInfo info = computeQuantizationInfo(arr);
                    INDArray int8Arr = OptimizationUtils.markConstant(quantizeToInt8(arr, info));
                    constantArrays.setArray(name, int8Arr);

                    // Store scale as a separate constant for later retrieval
                    String scaleName = name + "_quant_scale";
                    sd.constant(scaleName, Nd4j.scalar(info.scale));

                    int8Bytes += arr.length();
                    quantizedCount++;
                    quantizationInfo.put(name, info);

                    log.debug("Quantized {} to INT8: scale={}", name, info.scale);
                }
            }

            if (quantizedCount > 0) {
                log.info("INT8 Quantization: {} constants, {}KB -> {}KB ({}x reduction)",
                    quantizedCount, fp32Bytes / 1024, int8Bytes / 1024,
                    String.format("%.1f", (double) fp32Bytes / int8Bytes));
            }

            return quantizationInfo;
        }

        /**
         * Get quantization info for a constant by name.
         * @param sd SameDiff graph
         * @param name constant name
         * @return quantization info, or null if not found
         */
        public static QuantizationInfo getQuantizationInfo(SameDiff sd, String name) {
            String scaleName = name + "_quant_scale";
            INDArray scaleArr = sd.getConstantArrays().getArray(scaleName);
            if (scaleArr != null) {
                return new QuantizationInfo(scaleArr.getFloat(0), 0);
            }
            return null;
        }
    }

    /**
     * Holds quantization parameters for INT8 quantization.
     */
    public static class QuantizationInfo {
        public final float scale;
        public final int zeroPoint;

        public QuantizationInfo(float scale, int zeroPoint) {
            this.scale = scale;
            this.zeroPoint = zeroPoint;
        }

        @Override
        public String toString() {
            return "QuantizationInfo{scale=" + scale + ", zeroPoint=" + zeroPoint + "}";
        }
    }

    /**
     * Removes redundant cast operations:
     * 1. Identity casts where input dtype == output dtype (FLOAT→FLOAT)
     * 2. Chained casts where cast(cast(x, A), B) can be replaced with cast(x, B)
     */
    public static class RemoveRedundantCasts implements Optimizer {

        private static boolean isLosslessWidening(DataType from, DataType to) {
            if (from == null || to == null) return false;
            if (from == to) return true;
            // Equal widths do not imply equal precision/range (HALF versus BFLOAT16).
            if (from == DataType.HALF || from == DataType.BFLOAT16)
                return to == DataType.FLOAT || to == DataType.DOUBLE;
            if (from == DataType.FLOAT) return to == DataType.DOUBLE;
            // Keep signedness changes and integer/float compositions conservative.
            return from.isIntType() && to.isIntType() && from.isSigned() == to.isSigned()
                    && from.width() < to.width();
        }


        private static final Set<Class<? extends DifferentialFunction>> APPLICABLE_OPS = new HashSet<>();
        static {
            APPLICABLE_OPS.add(Cast.class);
        }

        @Override
        public Set<Class<? extends DifferentialFunction>> getApplicableOpTypes() {
            return APPLICABLE_OPS;
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (!(op.getOp() instanceof Cast)) {
                return false;
            }

            Cast castOp = (Cast) op.getOp();
            List<String> inputs = op.getInputsToOp();
            List<String> outputs = op.getOutputsOfOp();
            if (inputs == null || inputs.isEmpty() || outputs == null || outputs.isEmpty()) {
                return false;
            }

            String inputVar = inputs.get(0);
            String outputVar = outputs.get(0);

            // Determine target dtype from Cast op's iArguments (FlatBuffers byte)
            long[] iArgs = castOp.iArgs();
            if (iArgs == null || iArgs.length == 0) {
                return false;
            }
            DataType outputDtype = FlatBuffersMapper.getDataTypeFromByte((byte) iArgs[0]);

            // Determine input dtype — try multiple sources
            DataType inputDtype = null;
            SDVariable inputSdVar = sd.getVariable(inputVar);
            if (inputSdVar != null) {
                inputDtype = inputSdVar.dataType();
            }
            // For ARRAY types, dataType() often returns null — try to infer from producer op
            if (inputDtype == null) {
                Variable inputVariable = sd.getVariables().get(inputVar);
                if (inputVariable != null) {
                    String producerOpName = inputVariable.getOutputOfOp();
                    if (producerOpName != null) {
                        SameDiffOp producerOp = sd.getOps().get(producerOpName);
                        if (producerOp != null && producerOp.getOp() instanceof Cast) {
                            // Producer is also a cast — its output type is its iArgs[0]
                            long[] producerIArgs = ((Cast) producerOp.getOp()).iArgs();
                            if (producerIArgs != null && producerIArgs.length > 0) {
                                inputDtype = FlatBuffersMapper.getDataTypeFromByte((byte) producerIArgs[0]);
                            }
                        }
                    }
                }
                // If input is a CONSTANT or VARIABLE, get dtype from the array
                if (inputDtype == null && inputSdVar != null) {
                    VariableType vt = inputSdVar.getVariableType();
                    if (vt == VariableType.CONSTANT) {
                        INDArray arr = constantArrays.getArray(inputVar);
                        if (arr != null) inputDtype = arr.dataType();
                    } else if (vt == VariableType.VARIABLE) {
                        INDArray arr = variablesArrays.getArray(inputVar);
                        if (arr != null) inputDtype = arr.dataType();
                    }
                }
            }

            // Case 1: Identity cast (input dtype == output dtype)
            if (inputDtype != null && inputDtype == outputDtype) {
                // Don't remove identity casts whose output is a registered graph output —
                // the variable name must survive for DSP plan output mapping and output collection.
                List<String> graphOutputs = sd.outputs();
                if (graphOutputs != null && graphOutputs.contains(outputVar)) {
                    log.debug("Skipping identity cast removal for {} — output is a graph output", outputVar);
                    return false;
                }
                // Keep casts feeding gated_delta_rule* ops or MTP hidden carry outputs:
                // post-build weight quantization can lower upstream runtime tensors to HALF/BF16
                // while SDVariable metadata still reports FLOAT.
                // Exception: static CONSTANT/VARIABLE tensors whose backing INDArray already has
                // outputDtype and cannot be re-quantized by QuantizeConstantsToFP16 (rank < 2 or
                // length < MIN_ELEMENTS_FOR_LOW_PRECISION, e.g. 1D GDN ssm_a and dt.bias) are true
                // no-op casts and safe to remove.
                if (outputVar.contains("_gdn_fp32_cast")
                        || outputVar.contains("_gdn_gate_fp32_cast")
                        || outputVar.contains("_gdn_res_fp32_cast")
                        || outputVar.contains("_mtp_fp32_cast")) {
                    return false;
                }
                boolean staticUnquantizableMatch = false;
                if (inputSdVar != null && (inputSdVar.getVariableType() == VariableType.CONSTANT
                        || inputSdVar.getVariableType() == VariableType.VARIABLE)) {
                    INDArray backingArr = inputSdVar.getVariableType() == VariableType.CONSTANT
                            ? (constantArrays != null ? constantArrays.getArray(inputVar) : null)
                            : (variablesArrays != null ? variablesArrays.getArray(inputVar) : null);
                    if (backingArr == null) {
                        backingArr = sd.getArrForVarName(inputVar);
                    }
                    if (backingArr != null && backingArr.dataType() == outputDtype
                            && (backingArr.rank() < 2
                                || backingArr.length() < QuantizeConstantsToFP16.MIN_ELEMENTS_FOR_LOW_PRECISION)) {
                        staticUnquantizableMatch = true;
                    }
                }
                if (!staticUnquantizableMatch) {
                    Variable outInternal = sd.getVariables().get(outputVar);
                    if (outInternal != null && outInternal.getInputsForOp() != null) {
                        for (String consumerName : outInternal.getInputsForOp()) {
                            SameDiffOp consumerOp = sd.getOps().get(consumerName);
                            String cName = consumerOp != null && consumerOp.getOp() != null
                                    ? consumerOp.getOp().opName() : null;
                            if ("gated_delta_rule".equals(cName) || "gated_delta_rule_with_prefix".equals(cName)) {
                                return false;
                            }
                        }
                    }
                }
                OptimizationUtils.replaceOpInputsWith(sd, helper, outputVar, inputVar);
                OptimizationUtils.removeOp(sd, helper, op.getName());
                OptimizationUtils.removeVariable(sd, helper, outputVar);
                log.debug("Removed identity cast {} ({} → {})", op.getName(), inputDtype, outputDtype);
                return true;
            }

            // Case 2: Compose casts only when the intermediate preserves every source value.
            Variable inputVariable = helper != null ? helper.getVariable(inputVar) : sd.getVariables().get(inputVar);
            if (inputVariable != null) {
                String producerOpName = inputVariable.getOutputOfOp();
                if (producerOpName != null) {
                    SameDiffOp producerOp = sd.getOps().get(producerOpName);
                    if (producerOp != null && producerOp.getOp() instanceof Cast) {
                        // Check if the intermediate cast output is only used by this cast
                        List<String> intermediateUsers = inputVariable.getInputsForOp();
                        if (intermediateUsers != null && intermediateUsers.size() == 1) {
                            if (producerOp.getInputsToOp() == null || producerOp.getInputsToOp().size() != 1
                                    || (sd.outputs() != null && sd.outputs().contains(inputVar))) {
                                return false;
                            }
                            String innerInput = producerOp.getInputsToOp().get(0);
                            SDVariable source = sd.getVariable(innerInput);
                            DataType sourceType = source == null ? null : source.dataType();
                            if (!isLosslessWidening(sourceType, inputDtype)
                                    || (sourceType != outputDtype && !isLosslessWidening(inputDtype, outputDtype))) {
                                return false;
                            }
                            // Rewire: this cast now takes the input of the inner cast
                            List<String> newInputs = new ArrayList<>(inputs);
                            newInputs.set(0, innerInput);
                            op.setInputsToOp(newInputs);

                            // Update variable tracking
                            Variable innerInputVar = helper != null ? helper.getVariable(innerInput) : sd.getVariables().get(innerInput);
                            if (innerInputVar != null) {
                                List<String> usedBy = innerInputVar.getInputsForOp();
                                if (usedBy != null && !usedBy.contains(op.getName())) {
                                    usedBy.add(op.getName());
                                }
                            }

                            // Remove inner cast
                            OptimizationUtils.removeOp(sd, helper, producerOpName);
                            OptimizationUtils.removeVariable(sd, helper, inputVar);
                            log.debug("Fused chained casts: {} absorbed into {}", producerOpName, op.getName());
                            return true;
                        }
                    }
                }
            }

            // Case 3: Fold cast of small static CONSTANT/VARIABLE tensors (e.g. 1D GDN ssm_a and
            // dt.bias loaded as HALF under DEQUANTIZE_TO_FLOAT16 and cast to FLOAT on every step).
            // Only fold tensors that QuantizeConstantsToFP16 will never re-quantize (rank < 2 or
            // length < MIN_ELEMENTS_FOR_LOW_PRECISION) so the folded constant survives later passes.
            if (inputSdVar != null && outputDtype != null && outputDtype.isNumerical()
                    && (inputSdVar.getVariableType() == VariableType.CONSTANT
                        || inputSdVar.getVariableType() == VariableType.VARIABLE)) {
                List<String> graphOutputs = sd.outputs();
                if (graphOutputs == null || !graphOutputs.contains(outputVar)) {
                    INDArray backingArr = inputSdVar.getVariableType() == VariableType.CONSTANT
                            ? (constantArrays != null ? constantArrays.getArray(inputVar) : null)
                            : (variablesArrays != null ? variablesArrays.getArray(inputVar) : null);
                    if (backingArr == null) {
                        backingArr = sd.getArrForVarName(inputVar);
                    }
                    if (backingArr != null && backingArr.dataType() != outputDtype
                            && backingArr.dataType().isNumerical()
                            && (backingArr.rank() < 2
                                || backingArr.length() < QuantizeConstantsToFP16.MIN_ELEMENTS_FOR_LOW_PRECISION)) {
                        INDArray foldedArr = backingArr.castTo(outputDtype).dup('c');
                        String tempName = FuseMixedPrecisionGatedMLP.uniqueVarName(sd, outputVar + "_cast_folded");
                        sd.constant(tempName, foldedArr);
                        OptimizationUtils.replaceOpInputsWith(sd, helper, outputVar, tempName);
                        OptimizationUtils.removeOp(sd, helper, op.getName());
                        OptimizationUtils.removeVariable(sd, helper, outputVar);
                        sd.renameVariable(tempName, outputVar);
                        if (constantArrays != null && constantArrays != sd.getConstantArrays()) {
                            constantArrays.removeArray(tempName);
                            constantArrays.setArray(outputVar, OptimizationUtils.markConstant(foldedArr));
                        }
                        if (helper != null) {
                            helper.updateVariable(tempName, null);
                            helper.updateVariable(outputVar, sd.getVariables().get(outputVar));
                        }
                        FuseMixedPrecisionGatedMLP.pruneUnusedWeight(
                                sd, helper, inputVar, constantArrays, variablesArrays, graphOutputs);
                        log.debug("Folded static cast {} ({} -> {}) into constant {}",
                                op.getName(), backingArr.dataType(), outputDtype, outputVar);
                        return true;
                    }
                }
            }

            return false;
        }
    }

    /**
     * Calibration-based activation INT8 quantization (MIGraphX: quantize_int8 two-phase).
     *
     * This optimizer inserts quantize→dequantize pairs around activation tensors that feed
     * matmul/conv2d inputs, using per-tensor symmetric INT8 quantization:
     *   scale = maxAbs(activation) / 127
     *   quantized = round(x / scale), clamped to [-127, 127], cast to INT8
     *   dequantized = cast(quantized, FP32) * scale
     *
     * This is a two-phase process:
     *   Phase 1 (calibration): run representative inputs through the graph, collect per-tensor
     *                          activation min/max at matmul inputs.
     *   Phase 2 (graph rewrite): insert quant→dequant pairs for each calibrated activation,
     *                             using the computed scale.
     *
     * This optimizer is OFF by default. Enable with: -Dnd4j.optimizer.int8.activations=true
     *
     * Usage:
     *   // Phase 1: calibrate
     *   Map&lt;String, QuantizationInfo&gt; scaleMap = QuantizeActivationsInt8.calibrate(sd, calibInputs);
     *   // Phase 2: rewrite graph
     *   SameDiff quantized = QuantizeActivationsInt8.rewriteWithScales(sd, scaleMap);
     *   // Or trigger via GraphOptimizer after setting system property + providing calibration data
     */
    public static class QuantizeActivationsInt8 implements Optimizer {

        /**
         * System property to enable activation quantization.
         * Default: off.
         */
        public static final String PROP_ENABLE = "nd4j.optimizer.int8.activations";

        // Calibration data: activation variable name → [min, max] observed across all calibration inputs
        private final Map<String, double[]> calibrationRanges;

        /**
         * Create an activation int8 quantizer with pre-collected calibration ranges.
         * @param calibrationRanges map of activation variable name → [minVal, maxVal]
         */
        public QuantizeActivationsInt8(Map<String, double[]> calibrationRanges) {
            this.calibrationRanges = calibrationRanges != null ? calibrationRanges : new HashMap<>();
        }

        /**
         * Default no-arg constructor — disabled (returns false for all ops).
         * Use the constructor with calibration data, or call calibrate() first.
         */
        public QuantizeActivationsInt8() {
            this.calibrationRanges = new HashMap<>();
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            // Only active when system property is set AND calibration data is available
            if (!Boolean.getBoolean(PROP_ENABLE)) return false;
            if (calibrationRanges.isEmpty()) return false;
            // Only fire for Mmul ops (matmul)
            if (!(op.getOp() instanceof Mmul) || MatmulArithmeticPolicy.isExplicit(op.getOp())) return false;
            Set<String> protectedInputs = MatmulArithmeticPolicy.protectedInputs(sd);
            if (op.getOutputsOfOp() != null && op.getOutputsOfOp().stream().anyMatch(protectedInputs::contains)) {
                return false;
            }

            List<String> inputs = op.getInputsToOp();
            if (inputs == null || inputs.size() < 1) return false;

            boolean applied = false;

            // Try to quantize the activation input (index 0, the dynamic input X)
            // Weight quantization is handled by the weight-only INT8 pass; this pass is for activations.
            String activationVarName = inputs.get(0);
            SDVariable activationVar = sd.getVariable(activationVarName);
            if (activationVar == null) return false;

            // Skip if already a CONSTANT or VARIABLE (those are weights, not activations)
            if (activationVar.getVariableType() == VariableType.CONSTANT
                    || activationVar.getVariableType() == VariableType.VARIABLE) {
                return false;
            }

            // Look up calibrated range for this activation
            double[] range = calibrationRanges.get(activationVarName);
            if (range == null) return false;  // No calibration data for this activation

            double minVal = range[0];
            double maxVal = range[1];
            double maxAbs = Math.max(Math.abs(minVal), Math.abs(maxVal));
            if (maxAbs < 1e-10) return false;  // Near-zero activation, skip

            float scale = (float) (maxAbs / 127.0);

            // Build: quantized = round(activation / scale), clamped to [-127, 127], cast INT8, cast FP32, mul scale
            // We emulate this via nd4j ops in SameDiff:
            //   x_scaled = div(activation, scale_const)
            //   x_rounded = round(x_scaled)    [no round op in SD — use floor(x+0.5)]
            //   x_clamped = clipByValue(x_rounded, -127, 127)
            //   x_int8 = cast(x_clamped, INT8)
            //   x_deq = cast(x_int8, FP32)
            //   x_out = mul(x_deq, scale_const)
            //
            // Then replace activation input of matmul with x_out.
            //
            // Note: This inserts the dequantized (still FP32 valued) tensor into the graph.
            // The quantization error is bounded by scale/2 ≈ maxAbs / (127*2).

            String suffix = "act_q_" + System.identityHashCode(op);
            String scaleConstName = "act_scale_" + suffix;

            // Create scale constant
            INDArray scaleArr = Nd4j.scalar(scale);
            sd.constant(scaleConstName, scaleArr);

            // Build the quant-dequant chain in SameDiff
            SDVariable actVar = sd.getVariable(activationVarName);
            SDVariable scaleConst = sd.getVariable(scaleConstName);

            // x / scale
            SDVariable xScaled = actVar.div(scaleConst).rename("xscaled_" + suffix);

            // round: approximate with floor(x + 0.5) since SD may not have round
            SDVariable halfConst = sd.constant("half_" + suffix, Nd4j.scalar(0.5f));
            SDVariable xPlusHalf = xScaled.add(halfConst);
            SDVariable xRounded = sd.math().floor("xrounded_" + suffix, xPlusHalf);

            // clamp to [-127, 127]
            SDVariable xClamped = sd.math().clipByValue("xclamped_" + suffix, xRounded, -127.0, 127.0);

            // cast to INT8 then back to FP32 (this is the lossy quantization step)
            SDVariable xInt8 = xClamped.castTo("xint8_" + suffix, DataType.INT8);
            SDVariable xDeq = xInt8.castTo("xdeq_" + suffix, DataType.FLOAT);

            // multiply back by scale
            SDVariable xOut = xDeq.mul(scaleConst).rename("xout_" + suffix);

            // Wire xOut as the new activation input to the matmul
            inputs.set(0, xOut.name());

            // Update variable tracking: xOut is now consumed by this matmul op
            Variable xOutVar = sd.getVariables().get(xOut.name());
            if (xOutVar != null) {
                if (xOutVar.getInputsForOp() == null) xOutVar.setInputsForOp(new ArrayList<>());
                if (!xOutVar.getInputsForOp().contains(op.getName())) {
                    xOutVar.getInputsForOp().add(op.getName());
                }
            }
            // Remove this matmul from original activation's consumer list
            Variable origActVariable = sd.getVariables().get(activationVarName);
            if (origActVariable != null && origActVariable.getInputsForOp() != null) {
                origActVariable.getInputsForOp().remove(op.getName());
            }

            log.debug("QuantizeActivationsInt8: inserted quant->dequant for activation '{}' (scale={})",
                    activationVarName, scale);
            applied = true;

            return applied;
        }

        /**
         * Phase 1: collect per-activation min/max ranges by running the graph with calibration inputs.
         *
         * For each matmul op in the graph, captures the range of the activation tensor (input[0])
         * across all calibration batches. The ranges are used in Phase 2 to compute quantization scales.
         *
         * @param sd            The SameDiff graph to calibrate
         * @param calibInputs   List of input maps (placeholder name → array), one per calibration batch
         * @param outputVarNames Output variable names required for execution
         * @return Map of activation variable name → [minVal, maxVal] observed across all calibration batches
         */
        public static Map<String, double[]> calibrate(SameDiff sd,
                                                      List<Map<String, INDArray>> calibInputs,
                                                      String... outputVarNames) {
            Map<String, double[]> ranges = new HashMap<>();

            // Collect the names of all matmul activation inputs (index 0 = the non-weight input)
            Set<String> activationVarNames = new LinkedHashSet<>();
            for (SameDiffOp sdOp : sd.getOps().values()) {
                if (!(sdOp.getOp() instanceof Mmul)) continue;
                List<String> ins = sdOp.getInputsToOp();
                if (ins == null || ins.size() < 1) continue;
                String actName = ins.get(0);
                SDVariable actVar = sd.getVariable(actName);
                // Only dynamic activations (ARRAY or PLACEHOLDER), not weights
                if (actVar != null
                        && actVar.getVariableType() != VariableType.CONSTANT
                        && actVar.getVariableType() != VariableType.VARIABLE) {
                    activationVarNames.add(actName);
                }
            }

            if (activationVarNames.isEmpty()) {
                log.warn("QuantizeActivationsInt8.calibrate: no matmul activation tensors found");
                return ranges;
            }

            // Build list of outputs to fetch: user's required outputs + all activation vars
            List<String> fetchVars = new ArrayList<>();
            if (outputVarNames != null) {
                fetchVars.addAll(Arrays.asList(outputVarNames));
            }
            // Add activation vars that exist as graph variables
            for (String name : activationVarNames) {
                if (!fetchVars.contains(name) && sd.hasVariable(name)) {
                    fetchVars.add(name);
                }
            }

            // Run each calibration batch and accumulate min/max per activation
            for (Map<String, INDArray> batch : calibInputs) {
                try {
                    Map<String, INDArray> results = sd.output(batch, fetchVars);
                    for (String actName : activationVarNames) {
                        INDArray arr = results.get(actName);
                        if (arr == null) continue;
                        double minVal = arr.minNumber().doubleValue();
                        double maxVal = arr.maxNumber().doubleValue();
                        double[] existing = ranges.get(actName);
                        if (existing == null) {
                            ranges.put(actName, new double[]{minVal, maxVal});
                        } else {
                            existing[0] = Math.min(existing[0], minVal);
                            existing[1] = Math.max(existing[1], maxVal);
                        }
                    }
                } catch (Exception e) {
                    log.warn("QuantizeActivationsInt8.calibrate: error executing batch: {}", e.getMessage());
                }
            }

            log.info("QuantizeActivationsInt8.calibrate: collected ranges for {} activations from {} batches",
                    ranges.size(), calibInputs.size());
            return ranges;
        }

        /**
         * Phase 2: rewrite the graph by inserting quant-dequant pairs for each calibrated activation.
         *
         * This is a convenience method that creates a QuantizeActivationsInt8 optimizer
         * from the given scale map and runs it through the GraphOptimizer with only this pass enabled.
         *
         * @param sd        The SameDiff graph to rewrite (will be dup'd internally)
         * @param scaleMap  Map of activation variable name → QuantizationInfo (from calibrate())
         * @return The rewritten SameDiff graph
         */
        public static SameDiff rewriteWithScales(SameDiff sd, Map<String, QuantizationInfo> scaleMap) {
            // Convert QuantizationInfo to [min, max] range representation (symmetric: min = -maxAbs)
            Map<String, double[]> rangeMap = new HashMap<>();
            for (Map.Entry<String, QuantizationInfo> e : scaleMap.entrySet()) {
                double maxAbs = e.getValue().scale * 127.0;
                rangeMap.put(e.getKey(), new double[]{-maxAbs, maxAbs});
            }

            QuantizeActivationsInt8 optimizer = new QuantizeActivationsInt8(rangeMap);
            List<org.nd4j.autodiff.samediff.optimize.OptimizerSet> optimizers = new ArrayList<>();
            optimizers.add(new org.nd4j.autodiff.samediff.optimize.OptimizerSet() {
                @Override
                public List<Optimizer> getOptimizers() {
                    return Collections.singletonList(optimizer);
                }
            });

            List<String> outputs = sd.outputs();
            if (outputs == null) outputs = Collections.emptyList();
            return org.nd4j.autodiff.samediff.optimize.GraphOptimizer.optimize(sd, outputs, optimizers);
        }
    }

    /**
     * Fuses mixed-precision SwiGLU MLP projections (FP32 activation x FP16/BF16 weights)
     * into {@link FusedGemmSwiglu} so M==1 decode executes in a single CUDA kernel
     * ({@code fusedGemvSwiGLUColumnVec2SplitKernel}), eliminating the separate
     * {@code swish_mul} kernel launch and the [1, 2N] intermediate round-trip.
     *
     * <p>Matches both horizontally-fused {@code swish_mul(slice(matmul(x, W_gate_up)), slice(matmul(x, W_gate_up)))}
     * and separate {@code swish_mul(matmul(x, W_gate), matmul(x, W_up))}. Only applies when
     * activations are FLOAT and static weights are HALF or BFLOAT16, leaving homogeneous
     * FP16/BF16 Triton matmul islands untouched.
     */
    public static class FuseMixedPrecisionGatedMLP implements Optimizer {

        private static final int MIN_K = 64;
        private static final int MIN_N = 64;

        @Override
        public Set<Class<? extends DifferentialFunction>> getApplicableOpTypes() {
            return Collections.<Class<? extends DifferentialFunction>>singleton(SwishMul.class);
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (op == null || !(op.getOp() instanceof SwishMul)) return false;
            List<String> inputs = op.getInputsToOp();
            List<String> outputs = op.getOutputsOfOp();
            if (inputs == null || inputs.size() != 2 || outputs == null || outputs.size() != 1) {
                return false;
            }
            String gateVarName = inputs.get(0);
            String upVarName = inputs.get(1);
            String swishOutName = outputs.get(0);
            if (gateVarName.equals(upVarName)) return false;

            List<String> graphOutputs = sd.outputs();
            if (graphOutputs != null && (graphOutputs.contains(gateVarName) || graphOutputs.contains(upVarName))) {
                return false;
            }
            if (!isSoleConsumer(sd, helper, gateVarName, op.getName())
                    || !isSoleConsumer(sd, helper, upVarName, op.getName())) {
                return false;
            }

            SameDiffOp gateProd = producerOp(sd, helper, gateVarName);
            SameDiffOp upProd = producerOp(sd, helper, upVarName);
            if (gateProd == null || upProd == null || gateProd.getOp() == null || upProd.getOp() == null) {
                return false;
            }

            // Case A: swish_mul(strided_slice([cast(]matmul(x, W_gate_up)[)]), strided_slice(...))
            if (gateProd.getOp() instanceof StridedSlice && upProd.getOp() instanceof StridedSlice) {
                return tryFuseSlicedGateUp(sd, helper, op, swishOutName, gateVarName, upVarName,
                        gateProd, upProd, constantArrays, variablesArrays, graphOutputs);
            }

            // Case B: swish_mul([cast(]matmul(x, W_gate)[)], [cast(]matmul(x, W_up)[)])
            if ((gateProd.getOp() instanceof Mmul && upProd.getOp() instanceof Mmul)
                    || (gateProd.getOp() instanceof Cast && upProd.getOp() instanceof Cast)) {
                return tryFuseSeparateGateUp(sd, helper, op, swishOutName, gateVarName, upVarName,
                        gateProd, upProd, constantArrays, variablesArrays, graphOutputs);
            }
            return false;
        }

        private boolean tryFuseSlicedGateUp(SameDiff sd, OptimizationHelper helper, SameDiffOp swishOp,
                                            String swishOutName, String gateVarName, String upVarName,
                                            SameDiffOp gateSliceOp, SameDiffOp upSliceOp,
                                            ArrayHolder constantArrays, ArrayHolder variablesArrays,
                                            List<String> graphOutputs) {
            List<String> gateSliceIns = gateSliceOp.getInputsToOp();
            List<String> upSliceIns = upSliceOp.getInputsToOp();
            if (gateSliceIns == null || gateSliceIns.size() != 1
                    || upSliceIns == null || upSliceIns.size() != 1) {
                return false;
            }
            String gateUpVarName = gateSliceIns.get(0);
            if (!gateUpVarName.equals(upSliceIns.get(0))) return false;
            if (graphOutputs != null && graphOutputs.contains(gateUpVarName)) return false;

            Variable gateUpVar = lookupVariable(sd, helper, gateUpVarName);
            if (gateUpVar == null || gateUpVar.getInputsForOp() == null || gateUpVar.getInputsForOp().size() != 2) {
                return false;
            }
            List<String> consumers = gateUpVar.getInputsForOp();
            boolean exactTwo = (consumers.get(0).equals(gateSliceOp.getName()) && consumers.get(1).equals(upSliceOp.getName()))
                    || (consumers.get(0).equals(upSliceOp.getName()) && consumers.get(1).equals(gateSliceOp.getName()));
            if (!exactTwo) return false;

            long[] gateRange = extractLastAxisUnitSlice((StridedSlice) gateSliceOp.getOp());
            long[] upRange = extractLastAxisUnitSlice((StridedSlice) upSliceOp.getOp());
            if (gateRange == null || upRange == null) return false;
            long gateBegin = gateRange[0];
            long gateEnd = gateRange[1];
            long upBegin = upRange[0];
            long upEnd = upRange[1];
            long width = gateEnd - gateBegin;
            if (width != (upEnd - upBegin) || width < MIN_N || (width & 1L) != 0L) return false;

            SameDiffOp gateUpProd = producerOp(sd, helper, gateUpVarName);
            if (gateUpProd == null || gateUpProd.getOp() == null) return false;

            SameDiffOp castOp = null;
            DataType castTargetDtype = null;
            String mmulOutVarName = gateUpVarName;
            SameDiffOp mmulOp = gateUpProd;
            if (gateUpProd.getOp() instanceof Cast) {
                castOp = gateUpProd;
                castTargetDtype = extractCastTargetDtype((Cast) castOp.getOp());
                List<String> castIns = castOp.getInputsToOp();
                if (castTargetDtype == null || castIns == null || castIns.size() != 1) return false;
                mmulOutVarName = castIns.get(0);
                if (graphOutputs != null && graphOutputs.contains(mmulOutVarName)) return false;
                if (!isSoleConsumer(sd, helper, mmulOutVarName, castOp.getName())) return false;
                mmulOp = producerOp(sd, helper, mmulOutVarName);
                if (mmulOp == null || !(mmulOp.getOp() instanceof Mmul)) return false;
            } else if (!(gateUpProd.getOp() instanceof Mmul)) {
                return false;
            }

            Mmul mmul = (Mmul) mmulOp.getOp();
            List<String> mmulIns = mmulOp.getInputsToOp();
            if (mmulIns == null || mmulIns.size() != 2) return false;

            String xVarName = mmulIns.get(0);
            String wVarName = mmulIns.get(1);
            SDVariable xVar = sd.getVariable(xVarName);
            if (xVar == null) return false;

            Variable wVar = lookupVariable(sd, helper, wVarName);
            INDArray wArr = getStaticMixedWeight(sd, wVar, wVarName, constantArrays, variablesArrays);
            if (wArr == null) return false;

            DataType xDt = xVar.dataType();
            boolean serialTransposeB = false;
            if (castOp == null && isEligiblePlainMmul(mmul) && xDt == DataType.FLOAT) {
                serialTransposeB = false;
            } else if (isEligibleSerialFmaTransposeBMmul(mmul)
                    && (xDt == DataType.HALF || xDt == DataType.BFLOAT16)
                    && wArr.dataType() == xDt) {
                if (castOp != null) {
                    if (castTargetDtype != xDt) return false;
                } else {
                    SDVariable mmOutVar = sd.getVariable(mmulOutVarName);
                    if (mmOutVar == null || mmOutVar.dataType() != xDt) return false;
                }
                serialTransposeB = true;
            } else {
                return false;
            }

            boolean transposeB = mmul.numIArguments() > 1 && mmul.getIArgument(1) > 0;
            long kDim = transposeB ? wArr.size(1) : wArr.size(0);
            long totalN = transposeB ? wArr.size(0) : wArr.size(1);
            if (kDim < MIN_K || totalN != 2L * width) return false;
            if (gateBegin < 0 || gateEnd > totalN || upBegin < 0 || upEnd > totalN) return false;

            INDArray wGateArr = serialTransposeB
                    ? wArr.get(NDArrayIndex.interval(gateBegin, gateEnd), NDArrayIndex.all()).dup('c')
                    : sliceWeightToKN(wArr, gateBegin, gateEnd, transposeB);
            INDArray wUpArr = serialTransposeB
                    ? wArr.get(NDArrayIndex.interval(upBegin, upEnd), NDArrayIndex.all()).dup('c')
                    : sliceWeightToKN(wArr, upBegin, upEnd, transposeB);

            String base = swishOp.getName() + "_swiglu";
            SDVariable wGateVar = sd.constant(uniqueVarName(sd, base + "_w_gate"), wGateArr);
            SDVariable wUpVar = sd.constant(uniqueVarName(sd, base + "_w_up"), wUpArr);

            SDVariable fusedOut = new FusedGemmSwiglu(sd, xVar, wGateVar, wUpVar, serialTransposeB).outputVariable();
            String tempOutName = fusedOut.name();

            OptimizationUtils.replaceOpInputsWith(sd, helper, swishOutName, tempOutName);
            boolean wasOutput = graphOutputs != null && graphOutputs.remove(swishOutName);

            OptimizationUtils.removeOp(sd, helper, swishOp.getName());
            OptimizationUtils.removeVariable(sd, helper, swishOutName);
            OptimizationUtils.removeOp(sd, helper, gateSliceOp.getName());
            OptimizationUtils.removeVariable(sd, helper, gateVarName);
            OptimizationUtils.removeOp(sd, helper, upSliceOp.getName());
            OptimizationUtils.removeVariable(sd, helper, upVarName);
            if (castOp != null) {
                OptimizationUtils.removeOp(sd, helper, castOp.getName());
                OptimizationUtils.removeVariable(sd, helper, gateUpVarName);
            }
            OptimizationUtils.removeOp(sd, helper, mmulOp.getName());
            OptimizationUtils.removeVariable(sd, helper, mmulOutVarName);

            pruneUnusedWeight(sd, helper, wVarName, constantArrays, variablesArrays, graphOutputs);

            sd.renameVariable(tempOutName, swishOutName);
            if (helper != null) {
                helper.updateVariable(tempOutName, null);
                helper.updateVariable(swishOutName, sd.getVariables().get(swishOutName));
            }
            if (wasOutput) {
                graphOutputs.add(swishOutName);
            }
            log.debug("FuseMixedPrecisionGatedMLP: fused sliced gate_up '{}' [K={}, N={}, serialTransposeB={}] -> fused_gemm_swiglu",
                    swishOutName, kDim, width, serialTransposeB);
            return true;
        }

        private boolean tryFuseSeparateGateUp(SameDiff sd, OptimizationHelper helper, SameDiffOp swishOp,
                                              String swishOutName, String gateVarName, String upVarName,
                                              SameDiffOp gateProdOp, SameDiffOp upProdOp,
                                              ArrayHolder constantArrays, ArrayHolder variablesArrays,
                                              List<String> graphOutputs) {
            SameDiffOp gateCastOp = null;
            SameDiffOp upCastOp = null;
            DataType gateCastDtype = null;
            DataType upCastDtype = null;
            String gateMmulOutName = gateVarName;
            String upMmulOutName = upVarName;
            SameDiffOp gateMmulOp = gateProdOp;
            SameDiffOp upMmulOp = upProdOp;

            if (gateProdOp.getOp() instanceof Cast) {
                gateCastOp = gateProdOp;
                upCastOp = upProdOp;
                gateCastDtype = extractCastTargetDtype((Cast) gateCastOp.getOp());
                upCastDtype = extractCastTargetDtype((Cast) upCastOp.getOp());
                List<String> gcIns = gateCastOp.getInputsToOp();
                List<String> ucIns = upCastOp.getInputsToOp();
                if (gateCastDtype == null || gateCastDtype != upCastDtype
                        || gcIns == null || gcIns.size() != 1 || ucIns == null || ucIns.size() != 1) {
                    return false;
                }
                gateMmulOutName = gcIns.get(0);
                upMmulOutName = ucIns.get(0);
                if (graphOutputs != null && (graphOutputs.contains(gateMmulOutName) || graphOutputs.contains(upMmulOutName))) {
                    return false;
                }
                if (!isSoleConsumer(sd, helper, gateMmulOutName, gateCastOp.getName())
                        || !isSoleConsumer(sd, helper, upMmulOutName, upCastOp.getName())) {
                    return false;
                }
                gateMmulOp = producerOp(sd, helper, gateMmulOutName);
                upMmulOp = producerOp(sd, helper, upMmulOutName);
                if (gateMmulOp == null || !(gateMmulOp.getOp() instanceof Mmul)
                        || upMmulOp == null || !(upMmulOp.getOp() instanceof Mmul)) {
                    return false;
                }
            }

            Mmul gateMmul = (Mmul) gateMmulOp.getOp();
            Mmul upMmul = (Mmul) upMmulOp.getOp();
            List<String> gateIns = gateMmulOp.getInputsToOp();
            List<String> upIns = upMmulOp.getInputsToOp();
            if (gateIns == null || gateIns.size() != 2 || upIns == null || upIns.size() != 2) return false;

            String xVarName = gateIns.get(0);
            if (!xVarName.equals(upIns.get(0))) return false;
            SDVariable xVar = sd.getVariable(xVarName);
            if (xVar == null) return false;

            String wGateName = gateIns.get(1);
            String wUpName = upIns.get(1);
            if (wGateName.equals(wUpName)) return false;

            INDArray wGateArr = getStaticMixedWeight(sd, lookupVariable(sd, helper, wGateName), wGateName,
                    constantArrays, variablesArrays);
            INDArray wUpArr = getStaticMixedWeight(sd, lookupVariable(sd, helper, wUpName), wUpName,
                    constantArrays, variablesArrays);
            if (wGateArr == null || wUpArr == null || wGateArr.dataType() != wUpArr.dataType()) return false;

            DataType xDt = xVar.dataType();
            boolean serialTransposeB = false;
            if (gateCastOp == null && isEligiblePlainMmul(gateMmul) && isEligiblePlainMmul(upMmul)
                    && xDt == DataType.FLOAT) {
                serialTransposeB = false;
            } else if (isEligibleSerialFmaTransposeBMmul(gateMmul) && isEligibleSerialFmaTransposeBMmul(upMmul)
                    && (xDt == DataType.HALF || xDt == DataType.BFLOAT16)
                    && wGateArr.dataType() == xDt) {
                if (gateCastOp != null) {
                    if (gateCastDtype != xDt) return false;
                } else {
                    SDVariable gOut = sd.getVariable(gateMmulOutName);
                    SDVariable uOut = sd.getVariable(upMmulOutName);
                    if (gOut == null || uOut == null || gOut.dataType() != xDt || uOut.dataType() != xDt) return false;
                }
                serialTransposeB = true;
            } else {
                return false;
            }

            boolean transGate = gateMmul.numIArguments() > 1 && gateMmul.getIArgument(1) > 0;
            boolean transUp = upMmul.numIArguments() > 1 && upMmul.getIArgument(1) > 0;
            long kG = transGate ? wGateArr.size(1) : wGateArr.size(0);
            long nG = transGate ? wGateArr.size(0) : wGateArr.size(1);
            long kU = transUp ? wUpArr.size(1) : wUpArr.size(0);
            long nU = transUp ? wUpArr.size(0) : wUpArr.size(1);
            if (kG != kU || nG != nU || kG < MIN_K || nG < MIN_N || (nG & 1L) != 0L) return false;

            SDVariable wGateVar;
            SDVariable wUpVar;
            if (serialTransposeB) {
                wGateVar = sd.getVariable(wGateName);
                wUpVar = sd.getVariable(wUpName);
            } else {
                wGateVar = transGate
                        ? sd.constant(uniqueVarName(sd, swishOp.getName() + "_w_gate"), wGateArr.transpose().dup('c'))
                        : sd.getVariable(wGateName);
                wUpVar = transUp
                        ? sd.constant(uniqueVarName(sd, swishOp.getName() + "_w_up"), wUpArr.transpose().dup('c'))
                        : sd.getVariable(wUpName);
            }
            if (wGateVar == null || wUpVar == null) return false;

            SDVariable fusedOut = new FusedGemmSwiglu(sd, xVar, wGateVar, wUpVar, serialTransposeB).outputVariable();
            String tempOutName = fusedOut.name();

            OptimizationUtils.replaceOpInputsWith(sd, helper, swishOutName, tempOutName);
            boolean wasOutput = graphOutputs != null && graphOutputs.remove(swishOutName);

            OptimizationUtils.removeOp(sd, helper, swishOp.getName());
            OptimizationUtils.removeVariable(sd, helper, swishOutName);
            if (gateCastOp != null) {
                OptimizationUtils.removeOp(sd, helper, gateCastOp.getName());
                OptimizationUtils.removeVariable(sd, helper, gateVarName);
                OptimizationUtils.removeOp(sd, helper, upCastOp.getName());
                OptimizationUtils.removeVariable(sd, helper, upVarName);
            }
            OptimizationUtils.removeOp(sd, helper, gateMmulOp.getName());
            OptimizationUtils.removeVariable(sd, helper, gateMmulOutName);
            OptimizationUtils.removeOp(sd, helper, upMmulOp.getName());
            OptimizationUtils.removeVariable(sd, helper, upMmulOutName);

            if (!serialTransposeB) {
                if (transGate) pruneUnusedWeight(sd, helper, wGateName, constantArrays, variablesArrays, graphOutputs);
                if (transUp) pruneUnusedWeight(sd, helper, wUpName, constantArrays, variablesArrays, graphOutputs);
            }

            sd.renameVariable(tempOutName, swishOutName);
            if (helper != null) {
                helper.updateVariable(tempOutName, null);
                helper.updateVariable(swishOutName, sd.getVariables().get(swishOutName));
            }
            if (wasOutput) {
                graphOutputs.add(swishOutName);
            }
            log.debug("FuseMixedPrecisionGatedMLP: fused separate gate/up '{}' [K={}, N={}, serialTransposeB={}] -> fused_gemm_swiglu",
                    swishOutName, kG, nG, serialTransposeB);
            return true;
        }

        private static boolean isEligiblePlainMmul(Mmul mmul) {
            if (MatmulArithmeticPolicy.isExplicit(mmul)) return false;
            if (mmul.numIArguments() > 0 && mmul.getIArgument(0) > 0) return false;  // transposeA
            if (mmul.numIArguments() > 2 && mmul.getIArgument(2) > 0) return false;  // transposeResult
            if (mmul.numTArguments() > 0 && mmul.getTArgument(0) != 1.0) return false;  // alpha
            if (mmul.numTArguments() > 1 && mmul.getTArgument(1) != 0.0) return false;  // beta
            return true;
        }

        private static boolean isEligibleSerialFmaTransposeBMmul(Mmul mmul) {
            if (mmul.numIArguments() < 4 || mmul.getIArgument(3) != 1L) return false;  // SERIAL_FMA
            if (mmul.getIArgument(0) > 0) return false;  // transposeA
            if (mmul.getIArgument(1) <= 0) return false; // transposeB required (K-contiguous [N, K])
            if (mmul.getIArgument(2) > 0) return false;  // transposeResult
            if (mmul.numTArguments() > 0 && mmul.getTArgument(0) != 1.0) return false;  // alpha
            if (mmul.numTArguments() > 1 && mmul.getTArgument(1) != 0.0) return false;  // beta
            return true;
        }

        private static DataType extractCastTargetDtype(Cast castOp) {
            long[] iArgs = castOp.iArgs();
            if (iArgs == null || iArgs.length == 0) return null;
            return FlatBuffersMapper.getDataTypeFromByte((byte) iArgs[0]);
        }

        private static long[] extractLastAxisUnitSlice(StridedSlice slice) {
            long[] iArgs = slice.iArgs();
            if (iArgs == null || iArgs.length < 11) return null;
            int rem = iArgs.length - 5;
            if (rem % 3 != 0) return null;
            int rank = rem / 3;
            if (rank < 2) return null;
            long beginMask = iArgs[0];
            long ellipsisMask = iArgs[1];
            long endMask = iArgs[2];
            long newAxisMask = iArgs[3];
            long shrinkAxisMask = iArgs[4];
            if (ellipsisMask != 0L || newAxisMask != 0L || shrinkAxisMask != 0L) return null;
            long leadingMask = (1L << (rank - 1)) - 1L;
            if (beginMask != leadingMask || endMask != leadingMask) return null;
            for (int d = 0; d < rank; d++) {
                if (iArgs[5 + 2 * rank + d] != 1L) return null;
            }
            long begin = iArgs[5 + rank - 1];
            long end = iArgs[5 + 2 * rank - 1];
            if (end <= begin) return null;
            return new long[]{begin, end};
        }

        private static INDArray sliceWeightToKN(INDArray wArr, long begin, long end, boolean transposeB) {
            if (transposeB) {
                return wArr.get(NDArrayIndex.interval(begin, end), NDArrayIndex.all()).transpose().dup('c');
            }
            return wArr.get(NDArrayIndex.all(), NDArrayIndex.interval(begin, end)).dup('c');
        }

        private static INDArray getStaticMixedWeight(SameDiff sd, Variable v, String name,
                                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (v == null || v.getVariable() == null) return null;
            VariableType vt = v.getVariable().getVariableType();
            if (vt != VariableType.CONSTANT && vt != VariableType.VARIABLE) return null;
            INDArray arr = null;
            if (vt == VariableType.CONSTANT && constantArrays != null && constantArrays.hasArray(name)) {
                arr = constantArrays.getArray(name);
            } else if (vt == VariableType.VARIABLE && variablesArrays != null && variablesArrays.hasArray(name)) {
                arr = variablesArrays.getArray(name);
            }
            if (arr == null) arr = sd.getArrForVarName(name);
            if (arr == null || arr.rank() != 2) return null;
            DataType dt = arr.dataType();
            if (dt != DataType.HALF && dt != DataType.BFLOAT16) return null;
            return arr;
        }

        private static Variable lookupVariable(SameDiff sd, OptimizationHelper helper, String name) {
            Variable v = helper != null ? helper.getVariable(name) : null;
            return v != null ? v : sd.getVariables().get(name);
        }

        private static SameDiffOp producerOp(SameDiff sd, OptimizationHelper helper, String varName) {
            Variable v = lookupVariable(sd, helper, varName);
            if (v == null || v.getOutputOfOp() == null) return null;
            return sd.getOps().get(v.getOutputOfOp());
        }

        private static boolean isSoleConsumer(SameDiff sd, OptimizationHelper helper,
                                              String varName, String expectedConsumerOp) {
            Variable v = lookupVariable(sd, helper, varName);
            if (v == null) return false;
            List<String> users = v.getInputsForOp();
            return users != null && users.size() == 1 && expectedConsumerOp.equals(users.get(0));
        }

        private static String uniqueVarName(SameDiff sd, String base) {
            if (!sd.hasVariable(base)) return base;
            int idx = 1;
            while (sd.hasVariable(base + "_" + idx)) idx++;
            return base + "_" + idx;
        }

        private static void pruneUnusedWeight(SameDiff sd, OptimizationHelper helper, String wName,
                                              ArrayHolder constantArrays, ArrayHolder variablesArrays,
                                              List<String> graphOutputs) {
            Variable wVar = lookupVariable(sd, helper, wName);
            if (wVar == null) return;
            if (graphOutputs != null && graphOutputs.contains(wName)) return;
            if (wVar.getInputsForOp() != null && !wVar.getInputsForOp().isEmpty()) return;
            VariableType vt = wVar.getVariable().getVariableType();
            OptimizationUtils.removeVariable(sd, helper, wName);
            List<INDArray> removed = Collections.emptyList();
            if (vt == VariableType.CONSTANT && constantArrays != null) {
                removed = constantArrays.removeAllCopies(wName);
            } else if (vt == VariableType.VARIABLE && variablesArrays != null) {
                removed = variablesArrays.removeAllCopies(wName);
            }
            OptimizationUtils.releaseIfUnreferenced(sd, removed);
        }
    }

    /**
     * Fuses a preceding bias-free {@link SkipRmsNorm} into a mixed-precision
     * {@link FusedGemmSwiglu} or mixed-precision {@link Mmul} (FP32 activation x
     * FP16/BF16 static weight) on CUDA and CPU backends:
     * <ul>
     *   <li>{@code skip_rms_norm(x, skip, gamma) -> fused_gemm_swiglu(norm, wGate, wUp)}
     *       =&gt; {@code fused_gemm_swiglu(x, wGate, wUp, skip, gamma, eps, numOutputs)}</li>
     *   <li>{@code skip_rms_norm(x, skip, gamma) -> matmul(norm, W_fp16)}
     *       =&gt; {@code rms_norm_linear(x, gamma, W_fp16, skip, eps, numOutputs)}</li>
     * </ul>
     * Eliminates 2 {@code skip_rms_norm} kernel launches and intermediate buffers per
     * transformer layer (60 kernels on SmolDocling-256M) while preserving the optional
     * residual {@code hiddenOut} output name and downstream wiring.
     */
    public static class FuseSkipRmsNormIntoMixedLinearAndSwiglu implements Optimizer {

        private static final Set<Class<? extends DifferentialFunction>> APPLICABLE_OPS =
                new HashSet<>(Arrays.asList(FusedGemmSwiglu.class, Mmul.class));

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
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (!SUPPORTED_BACKEND || op == null || op.getOp() == null) {
                return false;
            }
            DifferentialFunction fn = op.getOp();
            if (fn instanceof FusedGemmSwiglu) {
                return tryFuseIntoSwiglu(sd, helper, op);
            }
            if (fn instanceof Mmul) {
                return tryFuseIntoLinear(sd, helper, op, constantArrays, variablesArrays);
            }
            return false;
        }

        private boolean tryFuseIntoSwiglu(SameDiff sd, OptimizationHelper helper, SameDiffOp swigluOp) {
            List<String> swigluInputs = swigluOp.getInputsToOp();
            List<String> swigluOutputs = swigluOp.getOutputsOfOp();
            if (swigluInputs == null || swigluInputs.size() != 3 || swigluOutputs == null || swigluOutputs.size() != 1) {
                return false; // Already has skip/gamma or unexpected arity.
            }
            // Only absorb skip_rms_norm for non-transposed FP32-activation GEMV (small N-tile grids
            // like SmolDocling where replicating RMSNorm across ~24 CTAs is cheaper than a separate launch).
            // For transposeB SERIAL_FMA (large grids like g=896 on Qwen3.5), separate 5-CTA skip_rms_norm
            // (3.4 us) beats replicating 2-pass RMSNorm across 896 CTAs (+58 us decode / +412 us prefill).
            FusedGemmSwiglu swigluFn = (FusedGemmSwiglu) swigluOp.getOp();
            if (swigluFn.isTransposeB()) {
                return false;
            }
            String normOutName = swigluInputs.get(0);
            String wGateName = swigluInputs.get(1);
            String wUpName = swigluInputs.get(2);
            String outName = swigluOutputs.get(0);

            SameDiffOp skipOp = findEligibleSkipRmsNorm(sd, helper, normOutName, swigluOp.getName());
            if (skipOp == null) {
                return false;
            }
            SkipRmsNorm skipFn = (SkipRmsNorm) skipOp.getOp();
            List<String> skipInputs = skipOp.getInputsToOp();
            List<String> skipOutputs = skipOp.getOutputsOfOp();
            String xName = skipInputs.get(0);
            String skipName = skipInputs.get(1);
            String gammaName = skipInputs.get(2);
            String hiddenOutName = skipOutputs.size() == 2 ? skipOutputs.get(1) : null;

            SDVariable xVar = sd.getVariable(xName);
            SDVariable skipVar = sd.getVariable(skipName);
            SDVariable gammaVar = sd.getVariable(gammaName);
            SDVariable wGateVar = sd.getVariable(wGateName);
            SDVariable wUpVar = sd.getVariable(wUpName);
            if (xVar == null || skipVar == null || gammaVar == null || wGateVar == null || wUpVar == null) {
                return false;
            }
            if (xVar.dataType() != DataType.FLOAT || skipVar.dataType() != DataType.FLOAT || gammaVar.dataType() != DataType.FLOAT) {
                return false;
            }

            int numOutputs = hiddenOutName != null ? 2 : 1;
            SDVariable[] fused = new FusedGemmSwiglu(
                    sd, xVar, wGateVar, wUpVar, skipVar, gammaVar, skipFn.getEpsilon(), numOutputs)
                    .outputVariables();

            rewireAndCleanUp(sd, helper, swigluOp.getName(), outName, skipOp.getName(), normOutName, hiddenOutName, fused);
            log.debug("FuseSkipRmsNormIntoMixedLinearAndSwiglu: fused skip_rms_norm '{}' into fused_gemm_swiglu '{}' (outputs={})",
                    skipOp.getName(), outName, numOutputs);
            return true;
        }

        private boolean tryFuseIntoLinear(SameDiff sd, OptimizationHelper helper, SameDiffOp mmulOp,
                                          ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            Mmul mmul = (Mmul) mmulOp.getOp();
            if (!FuseMixedPrecisionGatedMLP.isEligiblePlainMmul(mmul)) {
                return false;
            }
            List<String> mmulInputs = mmulOp.getInputsToOp();
            List<String> mmulOutputs = mmulOp.getOutputsOfOp();
            if (mmulInputs == null || mmulInputs.size() != 2 || mmulOutputs == null || mmulOutputs.size() != 1) {
                return false;
            }
            String normOutName = mmulInputs.get(0);
            String weightName = mmulInputs.get(1);
            String outName = mmulOutputs.get(0);

            SameDiffOp skipOp = findEligibleSkipRmsNorm(sd, helper, normOutName, mmulOp.getName());
            if (skipOp == null) return false;
            SkipRmsNorm skipFn = (SkipRmsNorm) skipOp.getOp();
            List<String> skipInputs = skipOp.getInputsToOp();
            List<String> skipOutputs = skipOp.getOutputsOfOp();
            String xName = skipInputs.get(0);
            String skipName = skipInputs.get(1);
            String gammaName = skipInputs.get(2);
            String hiddenOutName = skipOutputs.size() == 2 ? skipOutputs.get(1) : null;

            SDVariable xVar = sd.getVariable(xName);
            SDVariable skipVar = sd.getVariable(skipName);
            SDVariable gammaVar = sd.getVariable(gammaName);
            if (xVar == null || skipVar == null || gammaVar == null) return false;
            // Gate on mixed-precision FP32 activation x FP16/BF16 static weight so
            // HALF x HALF Triton matmul+cast paths (e.g. Qwen3.5 M=5 verify) stay on Triton.
            if (xVar.dataType() != DataType.FLOAT || skipVar.dataType() != DataType.FLOAT || gammaVar.dataType() != DataType.FLOAT) {
                return false;
            }
            Variable wVarInfo = FuseMixedPrecisionGatedMLP.lookupVariable(sd, helper, weightName);
            INDArray wArr = FuseMixedPrecisionGatedMLP.getStaticMixedWeight(sd, wVarInfo, weightName, constantArrays, variablesArrays);
            if (wArr == null) return false;

            // Do not fold if the matmul output feeds directly into another norm op (preserves stacked norm semantics),
            // or if it feeds a SwishMul (directly or via sliced gate+up) so FuseMixedPrecisionGatedMLP can form
            // fused_gemm_swiglu first, after which tryFuseIntoSwiglu will absorb this skip_rms_norm.
            Variable outVarInfo = FuseMixedPrecisionGatedMLP.lookupVariable(sd, helper, outName);
            if (outVarInfo != null && outVarInfo.getInputsForOp() != null) {
                for (String consumerName : outVarInfo.getInputsForOp()) {
                    SameDiffOp consumer = sd.getOps().get(consumerName);
                    if (consumer == null) continue;
                    DifferentialFunction cFn = consumer.getOp();
                    if (cFn instanceof RmsNorm || cFn instanceof RmsNormLinear
                            || cFn instanceof SkipRmsNorm || cFn instanceof SwishMul
                            || cFn instanceof Swish) {
                        return false;
                    }
                    if (cFn instanceof StridedSlice && consumer.getOutputsOfOp() != null
                            && consumer.getOutputsOfOp().size() == 1) {
                        Variable sliceOut = FuseMixedPrecisionGatedMLP.lookupVariable(sd, helper, consumer.getOutputsOfOp().get(0));
                        if (sliceOut != null && sliceOut.getInputsForOp() != null) {
                            for (String sliceUser : sliceOut.getInputsForOp()) {
                                SameDiffOp sliceUserOp = sd.getOps().get(sliceUser);
                                if (sliceUserOp != null && (sliceUserOp.getOp() instanceof SwishMul
                                        || sliceUserOp.getOp() instanceof Swish
                                        || sliceUserOp.getOp() instanceof Sigmoid)) {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }

            boolean transB = mmul.numIArguments() > 1 && mmul.getIArgument(1) > 0;
            long kDim = transB ? wArr.size(1) : wArr.size(0);
            long nDim = transB ? wArr.size(0) : wArr.size(1);
            if (kDim < 256 || kDim > 4096 || nDim < 64 || (nDim & 1L) != 0L) {
                return false;
            }

            SDVariable wVar = transB
                    ? sd.constant(FuseMixedPrecisionGatedMLP.uniqueVarName(sd, mmulOp.getName() + "_w_kn"), wArr.transpose().dup('c'))
                    : sd.getVariable(weightName);
            if (wVar == null) return false;

            int numOutputs = hiddenOutName != null ? 2 : 1;
            SDVariable[] fused = new RmsNormLinear(
                    sd, xVar, gammaVar, wVar, skipVar, skipFn.getEpsilon(), numOutputs).outputVariables();

            rewireAndCleanUp(sd, helper, mmulOp.getName(), outName, skipOp.getName(), normOutName, hiddenOutName, fused);
            if (transB) {
                FuseMixedPrecisionGatedMLP.pruneUnusedWeight(sd, helper, weightName, constantArrays, variablesArrays, sd.outputs());
            }
            log.debug("FuseSkipRmsNormIntoMixedLinearAndSwiglu: fused skip_rms_norm '{}' + matmul '{}' [K={}, N={}] -> rms_norm_linear (outputs={})",
                    skipOp.getName(), outName, kDim, nDim, numOutputs);
            return true;
        }

        private static SameDiffOp findEligibleSkipRmsNorm(SameDiff sd, OptimizationHelper helper,
                                                          String normOutName, String consumerOpName) {
            List<String> graphOutputs = sd.outputs();
            if (graphOutputs != null && graphOutputs.contains(normOutName)) {
                return null;
            }
            if (!FuseMixedPrecisionGatedMLP.isSoleConsumer(sd, helper, normOutName, consumerOpName)) {
                return null;
            }
            SameDiffOp prod = FuseMixedPrecisionGatedMLP.producerOp(sd, helper, normOutName);
            if (prod == null || !(prod.getOp() instanceof SkipRmsNorm)) {
                return null;
            }
            List<String> skipInputs = prod.getInputsToOp();
            List<String> skipOutputs = prod.getOutputsOfOp();
            // Require bias-free 3-input SkipRmsNorm(x, skip, gamma) and normOut == output 0.
            if (skipInputs == null || skipInputs.size() != 3) {
                return null;
            }
            if (skipOutputs == null || skipOutputs.isEmpty() || skipOutputs.size() > 2 || !normOutName.equals(skipOutputs.get(0))) {
                return null;
            }
            return prod;
        }

        private static void rewireAndCleanUp(SameDiff sd, OptimizationHelper helper,
                                             String consumerOpName, String oldOut0Name,
                                             String skipOpName, String normOutName,
                                             String oldHiddenOutName, SDVariable[] fusedOutputs) {
            rewireAndCleanUp(sd, helper, consumerOpName, oldOut0Name, skipOpName, normOutName,
                    oldHiddenOutName, null, null, fusedOutputs);
        }

        private static void rewireAndCleanUp(SameDiff sd, OptimizationHelper helper,
                                             String consumerOpName, String oldOut0Name,
                                             String skipOpName, String normOutName,
                                             String oldHiddenOutName, String bridgedCastOpName,
                                             String bridgedCastOutName, SDVariable[] fusedOutputs) {
            List<String> graphOutputs = sd.outputs();
            String tempOut0 = fusedOutputs[0].name();
            String tempHidden = (oldHiddenOutName != null && fusedOutputs.length >= 2) ? fusedOutputs[1].name() : null;

            OptimizationUtils.replaceOpInputsWith(sd, helper, oldOut0Name, tempOut0);
            if (oldHiddenOutName != null && tempHidden != null) {
                OptimizationUtils.replaceOpInputsWith(sd, helper, oldHiddenOutName, tempHidden);
            }

            boolean out0WasGraphOutput = graphOutputs != null && graphOutputs.remove(oldOut0Name);
            boolean hiddenWasGraphOutput = oldHiddenOutName != null && graphOutputs != null && graphOutputs.remove(oldHiddenOutName);

            OptimizationUtils.removeOp(sd, helper, consumerOpName);
            OptimizationUtils.removeVariable(sd, helper, oldOut0Name);
            if (bridgedCastOpName != null) {
                OptimizationUtils.removeOp(sd, helper, bridgedCastOpName);
                OptimizationUtils.removeVariable(sd, helper, bridgedCastOutName);
            }
            OptimizationUtils.removeOp(sd, helper, skipOpName);
            OptimizationUtils.removeVariable(sd, helper, normOutName);
            if (oldHiddenOutName != null) {
                OptimizationUtils.removeVariable(sd, helper, oldHiddenOutName);
            }

            sd.renameVariable(tempOut0, oldOut0Name);
            if (helper != null) {
                helper.updateVariable(tempOut0, null);
                helper.updateVariable(oldOut0Name, sd.getVariables().get(oldOut0Name));
            }
            if (out0WasGraphOutput) {
                graphOutputs.add(oldOut0Name);
            }
            if (oldHiddenOutName != null && tempHidden != null) {
                sd.renameVariable(tempHidden, oldHiddenOutName);
                if (helper != null) {
                    helper.updateVariable(tempHidden, null);
                    helper.updateVariable(oldHiddenOutName, sd.getVariables().get(oldHiddenOutName));
                }
                if (hiddenWasGraphOutput) {
                    graphOutputs.add(oldHiddenOutName);
                }
            }
        }
    }

    /**
     * Fuses ONNX dynamically-quantized epilogues directly into {@link MatMulInteger} and
     * {@link ConvInteger}:
     * <pre>
     *   intOut = MatMulInteger/ConvInteger(A, B[, a_zp, b_zp])
     *   f32Out = Cast(intOut, FLOAT)
     *   scaled = Mul(f32Out, Mul(a_scale, b_scale))   // or single scale tensor
     *   [biased = Add(scaled, bias)]                  // optional 1D/scalar constant bias
     * </pre>
     * into a single fused {@code MatMulInteger} / {@code ConvInteger} op (6 or 7 inputs) writing
     * {@code FLOAT} directly — eliminating the intermediate INT32 buffer and 3–4 elementwise passes
     * with identical arithmetic.
     */
    public static class FuseIntegerOpDequantize implements Optimizer {

        private static final Set<Class<? extends DifferentialFunction>> APPLICABLE_OPS = new HashSet<>();
        static {
            APPLICABLE_OPS.add(MatMulInteger.class);
            APPLICABLE_OPS.add(ConvInteger.class);
        }

        @Override
        public Set<Class<? extends DifferentialFunction>> getApplicableOpTypes() {
            return APPLICABLE_OPS;
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            DifferentialFunction df = op.getOp();
            boolean isMatMul = df instanceof MatMulInteger;
            boolean isConv = df instanceof ConvInteger;
            if (!isMatMul && !isConv) return false;

            List<String> origInputs = op.getInputsToOp();
            List<String> origOutputs = op.getOutputsOfOp();
            if (origInputs == null || origInputs.size() < 2 || origInputs.size() >= 6
                    || origOutputs == null || origOutputs.size() != 1) {
                return false;
            }

            List<String> graphOutputs = sd.outputs();
            String intOutName = origOutputs.get(0);
            if (graphOutputs != null && graphOutputs.contains(intOutName)) return false;

            // Step 1: intOut -> [optional INT32 Add(intOut, dynamically-quantized bias)] -> Cast(FLOAT)
            SameDiffOp preAddOp = null;
            String preAddOutName = null;
            String preBiasFp32Name = null;
            String preBiasScaleVar = null;
            List<SameDiffOp> preBiasOpsToClean = new ArrayList<>();
            List<String> preBiasVarsToClean = new ArrayList<>();

            // Resolve expected output channels N / Cout from weight input (slot 1)
            long expectedOutChannels = resolveExpectedOutChannels(sd, origInputs.get(1), isConv);

            SameDiffOp firstConsumer = singleConsumerOp(sd, helper, intOutName);
            SameDiffOp castOp;
            if (firstConsumer != null && firstConsumer.getOp() instanceof AddOp
                    && firstConsumer.getInputsToOp() != null && firstConsumer.getInputsToOp().size() == 2
                    && firstConsumer.getOutputsOfOp() != null && firstConsumer.getOutputsOfOp().size() == 1) {
                // ONNX Runtime dynamic-quantized ConvInteger pattern:
                //   ConvInteger -> Add(conv_i32, Reshape*(Cast(INT32, Floor/Round(Div(bias_fp32, bias_scale)))))
                //               -> Cast(FLOAT) -> Mul(cast_out, bias_scale)
                String addOut = firstConsumer.getOutputsOfOp().get(0);
                if (graphOutputs != null && graphOutputs.contains(addOut)) return false;
                String otherIn = intOutName.equals(firstConsumer.getInputsToOp().get(0))
                        ? firstConsumer.getInputsToOp().get(1)
                        : (intOutName.equals(firstConsumer.getInputsToOp().get(1)) ? firstConsumer.getInputsToOp().get(0) : null);
                if (otherIn == null || otherIn.equals(intOutName)) return false;

                // Trace otherIn back through Reshape/ExpandDims* -> Cast(INT32) -> Floor/Round -> Div(biasFp32, divScale)
                String curBiasVar = otherIn;
                for (int d = 0; d < 4 && curBiasVar != null; d++) {
                    Variable bm = getVar(sd, helper, curBiasVar);
                    SameDiffOp bp = (bm != null && bm.getOutputOfOp() != null) ? getOp(sd, helper, bm.getOutputOfOp()) : null;
                    if (bp != null && isRankOnlyShapeOp(bp.getOp())
                            && bp.getInputsToOp() != null && !bp.getInputsToOp().isEmpty()) {
                        preBiasOpsToClean.add(bp);
                        preBiasVarsToClean.add(curBiasVar);
                        curBiasVar = bp.getInputsToOp().get(0);
                    } else {
                        break;
                    }
                }
                Variable biasCastMeta = getVar(sd, helper, curBiasVar);
                SameDiffOp biasCastOp = (biasCastMeta != null && biasCastMeta.getOutputOfOp() != null)
                        ? getOp(sd, helper, biasCastMeta.getOutputOfOp()) : null;
                if (biasCastOp == null || !(biasCastOp.getOp() instanceof Cast)
                        || biasCastOp.getInputsToOp() == null || biasCastOp.getInputsToOp().size() != 1) {
                    return false;
                }
                preBiasOpsToClean.add(biasCastOp);
                preBiasVarsToClean.add(curBiasVar);

                String beforeCastVar = biasCastOp.getInputsToOp().get(0);
                Variable roundMeta = getVar(sd, helper, beforeCastVar);
                SameDiffOp roundOp = (roundMeta != null && roundMeta.getOutputOfOp() != null)
                        ? getOp(sd, helper, roundMeta.getOutputOfOp()) : null;
                String divOutVar = beforeCastVar;
                if (roundOp != null && roundOp.getOp() != null && roundOp.getOp().opName() != null
                        && roundOp.getInputsToOp() != null && roundOp.getInputsToOp().size() == 1) {
                    String rn = roundOp.getOp().opName().toLowerCase();
                    if ("floor".equals(rn) || "round".equals(rn) || "rint".equals(rn)) {
                        preBiasOpsToClean.add(roundOp);
                        preBiasVarsToClean.add(beforeCastVar);
                        divOutVar = roundOp.getInputsToOp().get(0);
                    } else {
                        return false;
                    }
                } else {
                    return false;
                }

                Variable divMeta = getVar(sd, helper, divOutVar);
                SameDiffOp divOp = (divMeta != null && divMeta.getOutputOfOp() != null)
                        ? getOp(sd, helper, divMeta.getOutputOfOp()) : null;
                if (divOp == null || divOp.getOp() == null || divOp.getOp().opName() == null
                        || divOp.getInputsToOp() == null || divOp.getInputsToOp().size() != 2) {
                    return false;
                }
                String dn = divOp.getOp().opName().toLowerCase();
                if (!"divide".equals(dn) && !"realdiv".equals(dn) && !"div".equals(dn)) {
                    return false;
                }
                preBiasOpsToClean.add(divOp);
                preBiasVarsToClean.add(divOutVar);

                String rawBiasFp32 = divOp.getInputsToOp().get(0);
                String divScale = divOp.getInputsToOp().get(1);
                String unwrappedBiasFp32 = unwrapConstantShapeOp(sd, helper, rawBiasFp32);
                if (!isValidBiasTensor(sd, unwrappedBiasFp32, expectedOutChannels)) {
                    return false;
                }
                // Record any shape ops between unwrappedBiasFp32 and rawBiasFp32
                collectShapeOpsBetween(sd, helper, rawBiasFp32, unwrappedBiasFp32, preBiasOpsToClean, preBiasVarsToClean);

                preAddOp = firstConsumer;
                preAddOutName = addOut;
                preBiasFp32Name = unwrappedBiasFp32;
                preBiasScaleVar = divScale;
                castOp = singleConsumerOp(sd, helper, preAddOutName);
            } else {
                castOp = firstConsumer;
            }

            if (castOp == null || !(castOp.getOp() instanceof Cast)) {
                return false;
            }
            List<String> castOutputs = castOp.getOutputsOfOp();
            if (castOutputs == null || castOutputs.size() != 1) return false;
            String castOutName = castOutputs.get(0);
            if (graphOutputs != null && graphOutputs.contains(castOutName)) return false;

            Cast castFn = (Cast) castOp.getOp();
            DataType castTarget = null;
            try {
                List<DataType> calcDtypes = castFn.calculateOutputDataTypes(Collections.singletonList(DataType.INT32));
                if (calcDtypes != null && !calcDtypes.isEmpty() && calcDtypes.get(0) != null) {
                    castTarget = calcDtypes.get(0);
                }
            } catch (Exception ignored) { }
            if (castTarget == null) {
                long[] castIArgs = castFn.iArgs();
                if (castIArgs != null && castIArgs.length > 0) {
                    castTarget = FlatBuffersMapper.getDataTypeFromByte((byte) castIArgs[0]);
                }
            }
            if (castTarget == null) {
                SDVariable castOutSd = sd.getVariable(castOutName);
                if (castOutSd != null) castTarget = castOutSd.dataType();
            }
            if (castTarget != DataType.FLOAT) {
                return false;
            }

            // Step 2: Cast(FLOAT) -> Mul(castOut, scaleExpr) [optionally followed by a second Mul(..., scale2)]
            SameDiffOp mulOp = singleConsumerOp(sd, helper, castOutName);
            if (mulOp == null || !(mulOp.getOp() instanceof MulOp)) {
                return false;
            }
            List<String> mulInputs = mulOp.getInputsToOp();
            List<String> mulOutputs = mulOp.getOutputsOfOp();
            if (mulInputs == null || mulInputs.size() != 2 || mulOutputs == null || mulOutputs.size() != 1) {
                return false;
            }
            String scaleVarName = castOutName.equals(mulInputs.get(0)) ? mulInputs.get(1)
                    : (castOutName.equals(mulInputs.get(1)) ? mulInputs.get(0) : null);
            if (scaleVarName == null || scaleVarName.equals(castOutName)) return false;
            String mulOutName = mulOutputs.get(0);

            // Step 3: decompose scale into (aScaleVar, bScaleVar)
            // Supports:
            //  (a) Mul(castOut, Mul(s0, s1))
            //  (b) Mul(castOut, Reshape/ExpandDims*(Mul(s0, s1)))
            //  (c) Mul(Mul(castOut, s0), s1)  [two sequential Muls]
            //  (d) Mul(castOut, singleScale)
            String aScaleName = null;
            String bScaleName = null;
            SameDiffOp scaleMulOp = null;
            String scaleMulOutToClean = null;
            List<SameDiffOp> scaleShapeOps = new ArrayList<>();
            List<String> scaleShapeVars = new ArrayList<>();
            SameDiffOp secondMulOp = null;
            String effectiveMulOutName = mulOutName;

            // Unwrap 0..4 Reshape / ExpandDims / Squeeze ops on scaleVarName
            String unwrappedScaleName = scaleVarName;
            Variable scaleMeta = getVar(sd, helper, unwrappedScaleName);
            SameDiffOp scaleProd = (scaleMeta != null && scaleMeta.getOutputOfOp() != null)
                    ? getOp(sd, helper, scaleMeta.getOutputOfOp()) : null;
            for (int d = 0; d < 4 && scaleProd != null && isRankOnlyShapeOp(scaleProd.getOp())
                    && scaleProd.getInputsToOp() != null && !scaleProd.getInputsToOp().isEmpty(); d++) {
                scaleShapeOps.add(scaleProd);
                scaleShapeVars.add(unwrappedScaleName);
                unwrappedScaleName = scaleProd.getInputsToOp().get(0);
                scaleMeta = getVar(sd, helper, unwrappedScaleName);
                scaleProd = (scaleMeta != null && scaleMeta.getOutputOfOp() != null)
                        ? getOp(sd, helper, scaleMeta.getOutputOfOp()) : null;
            }

            if (scaleProd != null && scaleProd.getOp() instanceof MulOp
                    && scaleProd.getInputsToOp() != null && scaleProd.getInputsToOp().size() == 2) {
                String s0 = unwrapConstantShapeOp(sd, helper, scaleProd.getInputsToOp().get(0));
                String s1 = unwrapConstantShapeOp(sd, helper, scaleProd.getInputsToOp().get(1));
                if (isValidScaleFactor(sd, helper, s0, expectedOutChannels)
                        && isValidScaleFactor(sd, helper, s1, expectedOutChannels)) {
                    if (isPerChannelScale(sd, s0) && !isPerChannelScale(sd, s1)) {
                        aScaleName = s1;
                        bScaleName = s0;
                    } else if (isDynamicScalarScale(sd, helper, s1) && !isDynamicScalarScale(sd, helper, s0)) {
                        aScaleName = s1;
                        bScaleName = s0;
                    } else {
                        aScaleName = s0;
                        bScaleName = s1;
                    }
                    scaleMulOp = scaleProd;
                    scaleMulOutToClean = unwrappedScaleName;
                }
            }

            // Check pattern (c): Mul(Mul(castOut, s0), s1)
            if (aScaleName == null && (graphOutputs == null || !graphOutputs.contains(mulOutName))) {
                String s0 = unwrapConstantShapeOp(sd, helper, scaleVarName);
                if (isValidScaleFactor(sd, helper, s0, expectedOutChannels)) {
                    SameDiffOp candMul2 = singleConsumerOp(sd, helper, mulOutName);
                    if (candMul2 != null && candMul2.getOp() instanceof MulOp
                            && candMul2.getInputsToOp() != null && candMul2.getInputsToOp().size() == 2
                            && candMul2.getOutputsOfOp() != null && candMul2.getOutputsOfOp().size() == 1) {
                        String other2 = mulOutName.equals(candMul2.getInputsToOp().get(0))
                                ? candMul2.getInputsToOp().get(1)
                                : (mulOutName.equals(candMul2.getInputsToOp().get(1)) ? candMul2.getInputsToOp().get(0) : null);
                        if (other2 != null && !other2.equals(mulOutName)) {
                            String s1 = unwrapConstantShapeOp(sd, helper, other2);
                            if (isValidScaleFactor(sd, helper, s1, expectedOutChannels)) {
                                if (isPerChannelScale(sd, s0) && !isPerChannelScale(sd, s1)) {
                                    aScaleName = s1;
                                    bScaleName = s0;
                                } else if (isDynamicScalarScale(sd, helper, s1) && !isDynamicScalarScale(sd, helper, s0)) {
                                    aScaleName = s1;
                                    bScaleName = s0;
                                } else {
                                    aScaleName = s0;
                                    bScaleName = s1;
                                }
                                secondMulOp = candMul2;
                                effectiveMulOutName = candMul2.getOutputsOfOp().get(0);
                                scaleShapeOps.clear();
                                scaleShapeVars.clear();
                            }
                        }
                    }
                }
            }

            // Check pattern (d): Mul(castOut, singleScale)
            boolean usedUnitScale = false;
            String singleScaleOrigName = null;
            if (aScaleName == null) {
                String sOnly = unwrapConstantShapeOp(sd, helper, scaleVarName);
                if (!isValidScaleFactor(sd, helper, sOnly, expectedOutChannels)) {
                    return false;
                }
                singleScaleOrigName = sOnly;
                usedUnitScale = true;
                scaleShapeOps.clear();
                scaleShapeVars.clear();
            }

            // If preAddOp was matched, verify the bias quantization divisor matches the exact same dequant scale
            if (preAddOp != null) {
                String unwrappedDivScale = unwrapRankOnlyShapeOps(sd, helper, preBiasScaleVar, preBiasOpsToClean, preBiasVarsToClean);
                boolean scaleMatches = unwrappedDivScale.equals(unwrappedScaleName);
                if (!scaleMatches && !usedUnitScale && aScaleName != null && bScaleName != null) {
                    Variable dsm = getVar(sd, helper, unwrappedDivScale);
                    SameDiffOp dsp = (dsm != null && dsm.getOutputOfOp() != null) ? getOp(sd, helper, dsm.getOutputOfOp()) : null;
                    if (dsp != null && dsp.getOp() instanceof MulOp
                            && dsp.getInputsToOp() != null && dsp.getInputsToOp().size() == 2) {
                        String ds0 = unwrapConstantShapeOp(sd, helper, dsp.getInputsToOp().get(0));
                        String ds1 = unwrapConstantShapeOp(sd, helper, dsp.getInputsToOp().get(1));
                        scaleMatches = (aScaleName.equals(ds0) && bScaleName.equals(ds1))
                                || (aScaleName.equals(ds1) && bScaleName.equals(ds0));
                        if (scaleMatches) {
                            preBiasOpsToClean.add(dsp);
                            preBiasVarsToClean.add(unwrappedDivScale);
                        }
                    }
                } else if (!scaleMatches && usedUnitScale && singleScaleOrigName != null) {
                    scaleMatches = singleScaleOrigName.equals(unwrapConstantShapeOp(sd, helper, unwrappedDivScale));
                }
                if (!scaleMatches) {
                    return false;
                }
            }

            if (usedUnitScale) {
                SDVariable oneConst = sd.constant(sd.generateNewVarName(op.getName() + "_scale1", 0),
                        Nd4j.scalar(DataType.FLOAT, 1.0f));
                if (helper != null) {
                    helper.updateVariable(oneConst.name(), sd.getVariables().get(oneConst.name()));
                }
                if (isPerChannelScale(sd, singleScaleOrigName)) {
                    aScaleName = oneConst.name();
                    bScaleName = singleScaleOrigName;
                } else {
                    aScaleName = singleScaleOrigName;
                    bScaleName = oneConst.name();
                }
            }

            // Native convInteger requires scalar x_scale in slot 4
            if (isConv && isPerChannelScale(sd, aScaleName)) {
                return false;
            }

            // Step 4: optional single-consumer Add(effectiveMulOut, biasVar) where biasVar is a constant/variable 1D/scalar bias
            SameDiffOp addOp = null;
            String biasName = preBiasFp32Name;
            String finalOutName = effectiveMulOutName;
            if (preAddOp == null && (graphOutputs == null || !graphOutputs.contains(effectiveMulOutName))) {
                SameDiffOp candAdd = singleConsumerOp(sd, helper, effectiveMulOutName);
                if (candAdd != null && candAdd.getOp() instanceof AddOp
                        && candAdd.getInputsToOp() != null && candAdd.getInputsToOp().size() == 2
                        && candAdd.getOutputsOfOp() != null && candAdd.getOutputsOfOp().size() == 1) {
                    String bCand = effectiveMulOutName.equals(candAdd.getInputsToOp().get(0))
                            ? candAdd.getInputsToOp().get(1)
                            : (effectiveMulOutName.equals(candAdd.getInputsToOp().get(1)) ? candAdd.getInputsToOp().get(0) : null);
                    if (bCand != null && !bCand.equals(effectiveMulOutName)) {
                        String bUnwrapped = unwrapConstantShapeOp(sd, helper, bCand);
                        if (isValidBiasTensor(sd, bUnwrapped, expectedOutChannels)) {
                            addOp = candAdd;
                            biasName = bUnwrapped;
                            finalOutName = candAdd.getOutputsOfOp().get(0);
                        }
                    }
                }
            }

            // Build padded inputs [A/X, B/W, aZp, bZp, aScale, bScale(, bias)]
            SDVariable in0 = sd.getVariable(origInputs.get(0));
            SDVariable in1 = sd.getVariable(origInputs.get(1));
            SDVariable in2 = origInputs.size() > 2 ? sd.getVariable(origInputs.get(2))
                    : sd.constant(sd.generateNewVarName(op.getName() + "_azp0", 0), Nd4j.scalar(DataType.INT32, 0));
            SDVariable in3 = origInputs.size() > 3 ? sd.getVariable(origInputs.get(3))
                    : sd.constant(sd.generateNewVarName(op.getName() + "_bzp0", 0), Nd4j.scalar(DataType.INT32, 0));
            if (helper != null) {
                if (origInputs.size() <= 2) helper.updateVariable(in2.name(), sd.getVariables().get(in2.name()));
                if (origInputs.size() <= 3) helper.updateVariable(in3.name(), sd.getVariables().get(in3.name()));
            }
            SDVariable in4 = sd.getVariable(aScaleName);
            SDVariable in5 = sd.getVariable(bScaleName);
            if (in0 == null || in1 == null || in2 == null || in3 == null || in4 == null || in5 == null) {
                return false;
            }
            SDVariable[] fusedInputs;
            if (biasName != null) {
                SDVariable in6 = sd.getVariable(biasName);
                if (in6 == null) return false;
                fusedInputs = new SDVariable[]{in0, in1, in2, in3, in4, in5, in6};
            } else {
                fusedInputs = new SDVariable[]{in0, in1, in2, in3, in4, in5};
            }

            SDVariable fusedOut;
            if (isMatMul) {
                fusedOut = new MatMulInteger(sd, fusedInputs).outputVariable();
            } else {
                long[] origIArgs = ((DynamicCustomOp) df).iArgs();
                fusedOut = new ConvInteger(sd, fusedInputs, origIArgs != null ? origIArgs : new long[0]).outputVariable();
            }
            String tempOutName = fusedOut.name();

            // Rewire all consumers of finalOutName -> tempOutName
            OptimizationUtils.replaceOpInputsWith(sd, helper, finalOutName, tempOutName);
            boolean wasGraphOutput = graphOutputs != null && graphOutputs.remove(finalOutName);

            if (addOp != null) {
                OptimizationUtils.removeOp(sd, helper, addOp.getName());
                OptimizationUtils.removeVariable(sd, helper, finalOutName);
            }
            if (secondMulOp != null) {
                OptimizationUtils.removeOp(sd, helper, secondMulOp.getName());
                OptimizationUtils.removeVariable(sd, helper, effectiveMulOutName);
            }
            OptimizationUtils.removeOp(sd, helper, mulOp.getName());
            OptimizationUtils.removeVariable(sd, helper, mulOutName);
            OptimizationUtils.removeOp(sd, helper, castOp.getName());
            OptimizationUtils.removeVariable(sd, helper, castOutName);
            if (preAddOp != null) {
                OptimizationUtils.removeOp(sd, helper, preAddOp.getName());
                OptimizationUtils.removeVariable(sd, helper, preAddOutName);
            }
            OptimizationUtils.removeOp(sd, helper, op.getName());
            OptimizationUtils.removeVariable(sd, helper, intOutName);

            // Clean up now-dead bias quantization chain (downstream -> upstream so consumer counts drop to 0)
            for (int idx = 0; idx < preBiasOpsToClean.size(); idx++) {
                String vName = preBiasVarsToClean.get(idx);
                SameDiffOp cleanOp = preBiasOpsToClean.get(idx);
                if (graphOutputs == null || !graphOutputs.contains(vName)) {
                    Variable vm = getVar(sd, helper, vName);
                    if (vm != null && (vm.getInputsForOp() == null || vm.getInputsForOp().isEmpty())) {
                        OptimizationUtils.removeOp(sd, helper, cleanOp.getName());
                        OptimizationUtils.removeVariable(sd, helper, vName);
                    }
                }
            }
            // Clean up now-dead scale shape ops and scale MulOp (downstream -> upstream)
            for (int idx = 0; idx < scaleShapeOps.size(); idx++) {
                String vName = scaleShapeVars.get(idx);
                SameDiffOp cleanOp = scaleShapeOps.get(idx);
                if (graphOutputs == null || !graphOutputs.contains(vName)) {
                    Variable shMeta = getVar(sd, helper, vName);
                    if (shMeta != null && (shMeta.getInputsForOp() == null || shMeta.getInputsForOp().isEmpty())) {
                        OptimizationUtils.removeOp(sd, helper, cleanOp.getName());
                        OptimizationUtils.removeVariable(sd, helper, vName);
                    }
                }
            }
            if (scaleMulOp != null && scaleMulOutToClean != null
                    && (graphOutputs == null || !graphOutputs.contains(scaleMulOutToClean))) {
                Variable sMeta = getVar(sd, helper, scaleMulOutToClean);
                if (sMeta != null && (sMeta.getInputsForOp() == null || sMeta.getInputsForOp().isEmpty())) {
                    OptimizationUtils.removeOp(sd, helper, scaleMulOp.getName());
                    OptimizationUtils.removeVariable(sd, helper, scaleMulOutToClean);
                }
            }

            sd.renameVariable(tempOutName, finalOutName);
            if (helper != null) {
                helper.updateVariable(tempOutName, null);
                helper.updateVariable(finalOutName, sd.getVariables().get(finalOutName));
            }
            if (wasGraphOutput) {
                graphOutputs.add(finalOutName);
            }
            return true;
        }

        private static String unwrapRankOnlyShapeOps(SameDiff sd, OptimizationHelper helper, String varName,
                                                     List<SameDiffOp> opsOut, List<String> varsOut) {
            String cur = varName;
            for (int d = 0; d < 4 && cur != null; d++) {
                Variable m = getVar(sd, helper, cur);
                SameDiffOp p = (m != null && m.getOutputOfOp() != null) ? getOp(sd, helper, m.getOutputOfOp()) : null;
                if (p != null && isRankOnlyShapeOp(p.getOp())
                        && p.getInputsToOp() != null && !p.getInputsToOp().isEmpty()) {
                    opsOut.add(p);
                    varsOut.add(cur);
                    cur = p.getInputsToOp().get(0);
                } else {
                    break;
                }
            }
            return cur;
        }

        private static void collectShapeOpsBetween(SameDiff sd, OptimizationHelper helper, String startVar, String endVar,
                                                   List<SameDiffOp> opsOut, List<String> varsOut) {
            String cur = startVar;
            for (int d = 0; d < 4 && cur != null && !cur.equals(endVar); d++) {
                Variable m = getVar(sd, helper, cur);
                SameDiffOp p = (m != null && m.getOutputOfOp() != null) ? getOp(sd, helper, m.getOutputOfOp()) : null;
                if (p != null && isRankOnlyShapeOp(p.getOp())
                        && p.getInputsToOp() != null && !p.getInputsToOp().isEmpty()) {
                    opsOut.add(p);
                    varsOut.add(cur);
                    cur = p.getInputsToOp().get(0);
                } else {
                    break;
                }
            }
        }

        private static boolean isRankOnlyShapeOp(DifferentialFunction fn) {
            if (fn == null || fn.opName() == null) return false;
            String n = fn.opName().toLowerCase();
            return "reshape".equals(n) || "reshape_no_copy".equals(n) || "expand_dims".equals(n) || "squeeze".equals(n);
        }

        private static String unwrapConstantShapeOp(SameDiff sd, OptimizationHelper helper, String varName) {
            String cur = varName;
            for (int depth = 0; depth < 4 && cur != null; depth++) {
                SDVariable v = sd.getVariable(cur);
                if (v != null && (v.getVariableType() == VariableType.CONSTANT || v.getVariableType() == VariableType.VARIABLE)) {
                    return cur;
                }
                Variable meta = getVar(sd, helper, cur);
                if (meta == null || meta.getOutputOfOp() == null) return cur;
                SameDiffOp prod = getOp(sd, helper, meta.getOutputOfOp());
                if (prod == null || !isRankOnlyShapeOp(prod.getOp())
                        || prod.getInputsToOp() == null || prod.getInputsToOp().isEmpty()) {
                    return cur;
                }
                cur = prod.getInputsToOp().get(0);
            }
            return cur;
        }

        private static Variable getVar(SameDiff sd, OptimizationHelper helper, String name) {
            Variable v = helper != null ? helper.getVariable(name) : null;
            return v != null ? v : sd.getVariables().get(name);
        }

        private static SameDiffOp getOp(SameDiff sd, OptimizationHelper helper, String name) {
            SameDiffOp o = helper != null ? helper.getOp(name) : null;
            return o != null ? o : sd.getOps().get(name);
        }

        private static SameDiffOp singleConsumerOp(SameDiff sd, OptimizationHelper helper, String varName) {
            Variable v = getVar(sd, helper, varName);
            if (v == null || v.getInputsForOp() == null || v.getInputsForOp().size() != 1) return null;
            return getOp(sd, helper, v.getInputsForOp().get(0));
        }

        private static long resolveExpectedOutChannels(SameDiff sd, String weightName, boolean isConv) {
            SDVariable wVar = sd.getVariable(weightName);
            if (wVar == null) return -1L;
            INDArray wArr = wVar.getArr();
            long[] shape = wArr != null ? wArr.shape() : wVar.getShape();
            if (shape == null || shape.length < 2) return -1L;
            return isConv ? shape[0] : shape[shape.length - 1];
        }

        private static boolean isDynamicScalarScale(SameDiff sd, OptimizationHelper helper, String name) {
            Variable meta = getVar(sd, helper, name);
            if (meta == null || meta.getOutputOfOp() == null) return false;
            SameDiffOp prod = getOp(sd, helper, meta.getOutputOfOp());
            if (prod == null || !(prod.getOp() instanceof DynamicQuantizeLinear)) return false;
            List<String> outs = prod.getOutputsOfOp();
            return outs != null && outs.size() >= 2 && name.equals(outs.get(1));
        }

        private static INDArray lookupStaticArr(SameDiff sd, String name) {
            INDArray arr = sd.getConstantArrays() != null ? sd.getConstantArrays().getArray(name) : null;
            if (arr == null && sd.getVariablesArrays() != null) {
                arr = sd.getVariablesArrays().getArray(name);
            }
            if (arr == null) {
                SDVariable v = sd.getVariable(name);
                if (v != null) arr = v.getArr();
            }
            return arr;
        }

        private static boolean isPerChannelScale(SameDiff sd, String name) {
            INDArray arr = lookupStaticArr(sd, name);
            return arr != null && arr.length() > 1;
        }

        private static boolean isValidScaleFactor(SameDiff sd, OptimizationHelper helper, String name, long expectedOutChannels) {
            if (isDynamicScalarScale(sd, helper, name)) return true;
            SDVariable v = sd.getVariable(name);
            if (v == null) return false;
            if (v.getVariableType() == VariableType.CONSTANT || v.getVariableType() == VariableType.VARIABLE) {
                INDArray arr = lookupStaticArr(sd, name);
                if (arr == null || !arr.dataType().isFPType()) return false;
                if (arr.length() == 1) return true;
                int nonUnitDims = 0;
                for (long d : arr.shape()) {
                    if (d > 1) nonUnitDims++;
                }
                return nonUnitDims <= 1 && (expectedOutChannels <= 0 || arr.length() == expectedOutChannels);
            }
            return false;
        }

        private static boolean isValidBiasTensor(SameDiff sd, String name, long expectedOutChannels) {
            SDVariable v = sd.getVariable(name);
            if (v == null) return false;
            if (v.getVariableType() != VariableType.CONSTANT && v.getVariableType() != VariableType.VARIABLE) {
                return false;
            }
            INDArray arr = lookupStaticArr(sd, name);
            if (arr == null || !arr.dataType().isFPType()) return false;
            if (arr.length() == 1) return true;
            int nonUnitDims = 0;
            for (long d : arr.shape()) {
                if (d > 1) nonUnitDims++;
            }
            return nonUnitDims <= 1 && (expectedOutChannels <= 0 || arr.length() == expectedOutChannels);
        }
    }

}
