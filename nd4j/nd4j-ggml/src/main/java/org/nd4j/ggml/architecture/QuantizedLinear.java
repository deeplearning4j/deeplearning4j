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

package org.nd4j.ggml.architecture;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MlxAffineLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptNvfp4Linear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptFp8Linear;

import java.util.Arrays;
import java.util.Map;

/**
 * Shared quantized-aware linear projection for GGUF architectures.
 *
 * <p>When a weight is imported with {@code ConversionOptions.RUNTIME_QUANTIZED_MATMUL} it is stored
 * as a packed INT8 ({@link DataType#BYTE}) tensor with a companion {@code "<ggufName>.__q__"}
 * {@code LONG[3] = [quantType, N, K]} entry in the raw weights map (see
 * {@code GGMLToSameDiffConverter}). This helper emits a single {@code ggml_qmatmul} op that
 * dequantizes the packed weight on the fly (fp32 accumulation). Dense floating weights use a
 * plain fp32-accumulated matmul with the weight permuted {@code [N,K] -> [K,N]}.</p>
 *
 * <p>This is what makes runtime-quantized inference and QLoRA (LoRA attached to {@code ggml_qmatmul})
 * work across all architectures. The dispatch previously existed only as an unused private method
 * in {@code LLaMAArchitecture}, so no architecture actually emitted {@code ggml_qmatmul}.</p>
 *
 * <p><b>Naming:</b> the {@code .__q__} companion is keyed by the GGUF tensor name (the key the
 * architecture used to read the weight from the map), while the weight is registered in the graph
 * under an architecture-specific variable name. Callers therefore pass BOTH the registered weight
 * variable and the GGUF name used for the map lookup.</p>
 */
public final class QuantizedLinear {

    /** Distinct from GGUF .__q__: ModelOpt scales are independent tensors, never GGML blocks. */
    public static final String MODELOPT_BLOCK_SCALE = ".__modelopt_block_scale__";
    public static final String MODELOPT_GLOBAL_SCALE = ".__modelopt_global_scale__";
    public static final String MODELOPT_FP8_SCALE = ".__modelopt_fp8_scale__";
    public static final String MODELOPT_INPUT_SCALE = ".__modelopt_input_scale__";
    /** Fine-grained block-wise FP8 (e.g. Qwen4-FP8 / DeepSeek-V3 FP8): [ceil(N/bN), ceil(K/bK)] scale_inv. */
    public static final String FP8_BLOCK_SCALE = ".__fp8_block_scale__";
    /** Optional LONG[2] = [blockN, blockK] companion for {@link #FP8_BLOCK_SCALE}; defaults to [128, 128]. */
    public static final String FP8_BLOCK_SIZE = ".__fp8_block_size__";
    /** MLX affine quantization scales: [..., N, K / groupSize] floating-point tensor. */
    public static final String MLX_AFFINE_SCALES = ".__mlx_scales__";
    /** MLX affine quantization biases: [..., N, K / groupSize] floating-point tensor. */
    public static final String MLX_AFFINE_BIASES = ".__mlx_biases__";
    /** MLX affine metadata LONG[3] = [groupSize, bits, logicalK] companion for UINT32 packed weights. */
    public static final String MLX_AFFINE_META = ".__mlx_meta__";

    private QuantizedLinear() {}

    /**
     * Logical output dimension {@code N} for a GGUF linear weight. Runtime-quantized weights are
     * stored as packed bytes, so their INDArray shape is storage layout, not matrix shape.
     */
    public static int logicalOutputDim(Map<String, INDArray> weights, String ggufWeightName, INDArray weight) {
        return logicalDimension(weights, ggufWeightName, weight, 1, 0, "output");
    }

    /**
     * Logical input dimension {@code K} for a GGUF linear weight. Runtime-quantized weights are
     * stored as packed bytes, so their INDArray shape is storage layout, not matrix shape.
     */
    public static int logicalInputDim(Map<String, INDArray> weights, String ggufWeightName, INDArray weight) {
        return logicalDimension(weights, ggufWeightName, weight, 2, 1, "input");
    }

    private static int logicalDimension(Map<String, INDArray> weights, String ggufWeightName,
                                        INDArray weight, int metadataIndex, int denseShapeIndex,
                                        String dimensionName) {
        if (weight == null) {
            throw new IllegalArgumentException("Missing linear weight " + ggufWeightName);
        }
        INDArray meta = (ggufWeightName != null && weights != null)
                ? weights.get(ggufWeightName + ".__q__") : null;
        long value;
        if (meta != null) {
            if (meta.length() <= metadataIndex) {
                throw new IllegalArgumentException("Malformed quantized metadata for " + ggufWeightName
                        + ": expected [quantType,N,K], length=" + meta.length());
            }
            value = meta.getLong(metadataIndex);
        } else {
            long[] shape = weight.shape();
            if (shape == null || shape.length <= denseShapeIndex) {
                throw new IllegalArgumentException("Linear weight " + ggufWeightName
                        + " must have dense [N,K] shape, got " + Arrays.toString(shape));
            }
            value = shape[denseShapeIndex];
            if (denseShapeIndex == 1 && weights != null) {
                INDArray mlxMeta = ggufWeightName != null ? weights.get(ggufWeightName + MLX_AFFINE_META) : null;
                if (mlxMeta != null && mlxMeta.length() >= 3) {
                    value = mlxMeta.getLong(2);
                } else if (weights.containsKey(ggufWeightName + MODELOPT_BLOCK_SCALE)) {
                    value = Math.multiplyExact(value, 2L);
                }
            }
        }
        if (value <= 0 || value > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Linear weight " + ggufWeightName + " has invalid logical "
                    + dimensionName + " dimension " + value);
        }
        return (int) value;
    }

    /**
     * Quantized-aware linear projection: {@code activation @ weight^T}.
     *
     * @param sd             the SameDiff graph
     * @param name           output variable name
     * @param activation     input activations {@code [.., K]}
     * @param weightVar      the registered weight variable — BYTE packed when quantized, else FLOAT {@code [N,K]}
     * @param weights        the raw weights map (holds the {@code "<ggufWeightName>.__q__"} companion)
     * @param ggufWeightName the GGUF tensor name used to look up the weight (key for the {@code .__q__} companion); may be null
     * @param dtype          the model working dtype
     * @return               output {@code [.., N]}
     */
    public static SDVariable matMul(SameDiff sd, String name, SDVariable activation, SDVariable weightVar,
                                    Map<String, INDArray> weights, String ggufWeightName, DataType dtype) {
        return matMul(sd, name, activation, weightVar, weights, ggufWeightName, dtype, dtype, false);
    }

    /**
     * Quantized-aware linear projection that writes directly to {@code dtype} (including {@code HALF}
     * and {@code BFLOAT16}) from FP32 accumulators when the caller already truncates the projection to
     * storage dtype before downstream ops. Eliminates redundant FP32 intermediate buffers and casts.
     */
    public static SDVariable matMulDirect(SameDiff sd, String name, SDVariable activation, SDVariable weightVar,
                                          Map<String, INDArray> weights, String ggufWeightName, DataType dtype) {
        return matMul(sd, name, activation, weightVar, weights, ggufWeightName, dtype, dtype, true);
    }

    /**
     * Quantized-aware linear projection that keeps the result in FLOAT.
     *
     * <p>Use this for logits and other numerically sensitive terminal projections where storing the
     * fp32-accumulated result back to HALF can overflow before the consumer gets a chance to upcast.</p>
     */
    public static SDVariable matMulFloatOutput(SameDiff sd, String name, SDVariable activation, SDVariable weightVar,
                                               Map<String, INDArray> weights, String ggufWeightName, DataType computeDtype) {
        return matMul(sd, name, activation, weightVar, weights, ggufWeightName, computeDtype, DataType.FLOAT, false);
    }

    private static SDVariable matMul(SameDiff sd, String name, SDVariable activation, SDVariable weightVar,
                                     Map<String, INDArray> weights, String ggufWeightName,
                                     DataType computeDtype, DataType outputDtype,
                                     boolean directStorageOutput) {
        if (weights != null && ggufWeightName != null) {
            boolean nvfp4 = weights.containsKey(ggufWeightName + MODELOPT_BLOCK_SCALE);
            boolean fp8 = weights.containsKey(ggufWeightName + MODELOPT_FP8_SCALE);
            boolean fp8Block = weights.containsKey(ggufWeightName + FP8_BLOCK_SCALE);
            boolean mlxAffine = weights.containsKey(ggufWeightName + MLX_AFFINE_SCALES)
                    && weights.containsKey(ggufWeightName + MLX_AFFINE_BIASES)
                    && weights.containsKey(ggufWeightName + MLX_AFFINE_META);
            boolean ggmlPacked = weights.containsKey(ggufWeightName + ".__q__");
            int quantModes = (nvfp4 ? 1 : 0) + (fp8 ? 1 : 0) + (fp8Block ? 1 : 0)
                    + (mlxAffine ? 1 : 0) + (ggmlPacked ? 1 : 0);
            if (quantModes > 1) {
                throw new IllegalArgumentException("Conflicting quantization metadata: " + ggufWeightName);
            }
            if (mlxAffine) {
                INDArray metaArr = weights.get(ggufWeightName + MLX_AFFINE_META);
                int groupSize = (int) metaArr.getLong(0);
                int bits = (int) metaArr.getLong(1);
                SDVariable scales = modelOptConstant(sd, weightVar.name(), weights, ggufWeightName, MLX_AFFINE_SCALES);
                SDVariable biases = modelOptConstant(sd, weightVar.name(), weights, ggufWeightName, MLX_AFFINE_BIASES);
                boolean requestFloatOut = outputDtype == DataType.FLOAT;
                SDVariable result = new MlxAffineLinear(
                        sd, activation, weightVar, scales, biases, groupSize, bits, requestFloatOut).outputVariable();
                if (result.dataType() != outputDtype) {
                    result = GGMLDTypePolicy.castTo(result, name, outputDtype);
                    return result;
                }
                return sd.updateVariableNameAndReference(result, name);
            }
            if (nvfp4 || fp8) {
                SDVariable scale = modelOptConstant(sd, weightVar.name(), weights, ggufWeightName,
                        nvfp4 ? MODELOPT_BLOCK_SCALE : MODELOPT_FP8_SCALE);
                SDVariable secondScale = modelOptConstant(sd, weightVar.name(), weights, ggufWeightName,
                        nvfp4 ? MODELOPT_GLOBAL_SCALE : MODELOPT_INPUT_SCALE);
                SDVariable result = nvfp4
                        ? new ModelOptNvfp4Linear(sd, activation, weightVar, scale, secondScale,
                                outputDtype == DataType.FLOAT).outputVariable()
                        : new ModelOptFp8Linear(sd, activation, weightVar, scale, secondScale,
                                outputDtype == DataType.FLOAT).outputVariable();
                return sd.updateVariableNameAndReference(result, name);
            }
            if (fp8Block) {
                SDVariable directWeightOnly = tryWeightOnlyFp8Linear(
                        sd, name, activation, weightVar, weights, ggufWeightName, outputDtype);
                if (directWeightOnly != null) {
                    return directWeightOnly;
                }
                SDVariable deqWeight = dequantizeBlockFp8Weight(
                        sd, name + "_fp8_deq", weightVar, weights, ggufWeightName, computeDtype);
                return linearMmul(sd, name, activation, deqWeight, computeDtype, outputDtype,
                        shouldUseSerialFma(weights, computeDtype));
            }
        }
        INDArray meta = (ggufWeightName != null && weights != null) ? weights.get(ggufWeightName + ".__q__") : null;
        if (meta != null && weightVar != null && weightVar.dataType() == DataType.BYTE) {
            int quantType = (int) meta.getLong(0);
            long n = meta.getLong(1);
            long k = meta.getLong(2);
            // Runtime-quantized matmul accumulates in fp32 (fp64 for DOUBLE activations). For HALF
            // activations keep the output in fp32 by default so downstream norms/residuals never
            // saturate +/-Inf; BFLOAT16 (and explicit directStorageOutput callers that immediately
            // cast back to storage dtype) write the storage dtype directly from FP32 accumulators,
            // avoiding hundreds of redundant FP32 buffers & cast ops.
            boolean directLowPrec = activation.dataType() == outputDtype
                    && (outputDtype == DataType.BFLOAT16
                        || (directStorageOutput && outputDtype == DataType.HALF));
            DataType ggmlOutputType = directLowPrec
                    ? outputDtype
                    : DataType.doubleOrFloat32Accumulator(activation.dataType());
            int ggmlOutputDtype = GGMLDequantize.outputCode(ggmlOutputType);
            // Use the generated namespace so validation and naming stay consistent with other
            // SameDiff importer operations. The packed weight keeps its own name for PEFT matching.
            return sd.nn().ggmlQMatMul(
                    name, activation, weightVar, quantType, n, k, ggmlOutputDtype);
        }
        return linearMmul(sd, name, activation, weightVar, computeDtype, outputDtype,
                shouldUseSerialFma(weights, computeDtype));
    }

    /**
     * Emits a fused weight-only {@link ModelOptFp8Linear} (3 inputs: X, FLOAT8 W[N,K], FLOAT weightScale)
     * for 2D per-channel ({@code [N]} / {@code [N,1]}) or per-tensor ({@code []} / {@code [1]} / {@code [1,1]})
     * FP8 projections so weights stay 1 byte/element in VRAM with zero dequantized weight materialization.
     * Returns {@code null} for fine-grained 2D/3D block-wise FP8 (e.g., 128x128 blocks), which falls through
     * to {@link #dequantizeBlockFp8Weight}.
     */
    private static SDVariable tryWeightOnlyFp8Linear(SameDiff sd, String name, SDVariable activation,
                                                     SDVariable weightVar, Map<String, INDArray> weights,
                                                     String ggufWeightName, DataType outputDtype) {
        if (weightVar == null || weightVar.dataType() != DataType.FLOAT8) {
            return null;
        }
        INDArray scaleArr = weights.get(ggufWeightName + FP8_BLOCK_SCALE);
        if (scaleArr == null) {
            return null;
        }
        long[] wShape = weightVar.getShape();
        if (wShape == null && weights.containsKey(ggufWeightName)) {
            wShape = weights.get(ggufWeightName).shape();
        }
        if (wShape == null || wShape.length != 2) {
            return null;
        }
        long n = wShape[0];
        long k = wShape[1];
        long blockN = 128L;
        long blockK = 128L;
        INDArray blockSizeArr = weights.get(ggufWeightName + FP8_BLOCK_SIZE);
        if (blockSizeArr != null && blockSizeArr.length() >= 2) {
            blockN = blockSizeArr.getLong(0);
            blockK = blockSizeArr.getLong(1);
        }
        if (blockK < k || (blockN != 1L && blockN < n)) {
            return null;
        }
        long[] sShape = scaleArr.shape();
        boolean validScaleShape = (sShape == null || sShape.length == 0)
                || (sShape.length == 1 && (sShape[0] == 1L || sShape[0] == n))
                || (sShape.length == 2 && (sShape[0] == 1L || sShape[0] == n) && sShape[1] == 1L);
        if (!validScaleShape) {
            return null;
        }
        INDArray floatScale = scaleArr.dataType() == DataType.FLOAT
                ? scaleArr : scaleArr.castTo(DataType.FLOAT);
        String scaleName = weightVar.name() + FP8_BLOCK_SCALE;
        SDVariable scaleVar = sd.hasVariable(scaleName)
                ? sd.getVariable(scaleName) : sd.constant(scaleName, floatScale);
        boolean requestFloatOut = outputDtype == DataType.FLOAT;
        SDVariable result = new ModelOptFp8Linear(sd, activation, weightVar, scaleVar, requestFloatOut)
                .outputVariable();
        if (result.dataType() != outputDtype) {
            return GGMLDTypePolicy.castTo(result, name, outputDtype);
        }
        return sd.updateVariableNameAndReference(result, name);
    }

    /**
     * Dequantizes a fine-grained block-wise FP8 weight tensor ({@code [N, K]} or stacked 3-D
     * {@code [E, N, K]}) using its companion {@link #FP8_BLOCK_SCALE} ({@code [ceil(N/bN), ceil(K/bK)]}
     * or {@code [E, ceil(N/bN), ceil(K/bK)]}) and optional {@link #FP8_BLOCK_SIZE} ({@code [bN, bK]},
     * default {@code [128, 128]}).
     *
     * <p>Dequantization runs in FP32 (or FP64 when {@code targetDtype == DOUBLE}) using portable
     * reshape/broadcast/tile ops so every backend (CPU, CUDA/Triton/NVRTC/PTX, Vulkan, LevelZero,
     * TPU, Metal/MLX, Hexagon) lowers it natively through KernelSpec.</p>
     */
    public static SDVariable dequantizeBlockFp8Weight(SameDiff sd, String name, SDVariable weightVar,
                                                      Map<String, INDArray> weights, String ggufWeightName,
                                                      DataType targetDtype) {
        INDArray scaleArr = weights.get(ggufWeightName + FP8_BLOCK_SCALE);
        if (scaleArr == null) {
            return weightVar;
        }
        long[] wShape = weightVar.getShape();
        if (wShape == null && weights.containsKey(ggufWeightName)) {
            wShape = weights.get(ggufWeightName).shape();
        }
        if (wShape == null || (wShape.length != 2 && wShape.length != 3)) {
            throw new IllegalArgumentException("Block-wise FP8 weight " + ggufWeightName
                    + " must be 2D [N,K] or 3D [E,N,K], got " + Arrays.toString(wShape));
        }
        long[] sShape = scaleArr.shape();
        if (sShape == null || sShape.length != wShape.length) {
            throw new IllegalArgumentException("Block-wise FP8 scale rank mismatch for " + ggufWeightName
                    + ": weight=" + Arrays.toString(wShape)
                    + ", scale=" + Arrays.toString(sShape));
        }
        long blockN = 128L;
        long blockK = 128L;
        INDArray blockSizeArr = weights.get(ggufWeightName + FP8_BLOCK_SIZE);
        if (blockSizeArr != null && blockSizeArr.length() >= 2) {
            blockN = blockSizeArr.getLong(0);
            blockK = blockSizeArr.getLong(1);
        }
        if (blockN <= 0 || blockK <= 0) {
            throw new IllegalArgumentException("Invalid FP8 block size [" + blockN + ", " + blockK
                    + "] for " + ggufWeightName);
        }
        boolean is3d = wShape.length == 3;
        long experts = is3d ? wShape[0] : 1L;
        long n = wShape[is3d ? 1 : 0];
        long k = wShape[is3d ? 2 : 1];
        long nb = sShape[is3d ? 1 : 0];
        long kb = sShape[is3d ? 2 : 1];
        long expectedNb = (n + blockN - 1L) / blockN;
        long expectedKb = (k + blockK - 1L) / blockK;
        if ((is3d && sShape[0] != experts) || nb != expectedNb || kb != expectedKb) {
            throw new IllegalArgumentException("Block-wise FP8 scale shape mismatch for " + ggufWeightName
                    + ": weight=" + Arrays.toString(wShape)
                    + ", scale=" + Arrays.toString(sShape)
                    + ", blockSize=[" + blockN + ", " + blockK + "]");
        }
        SDVariable scaleVar = modelOptConstant(sd, weightVar.name(), weights, ggufWeightName, FP8_BLOCK_SCALE);
        DataType accumType = targetDtype == DataType.DOUBLE ? DataType.DOUBLE : DataType.FLOAT;
        SDVariable wF = GGMLDTypePolicy.castTo(weightVar, name + "_w_f", accumType);
        SDVariable sF = GGMLDTypePolicy.castTo(scaleVar, name + "_s_f", accumType);

        SDVariable deqF;
        if (!is3d && (blockN == 1 || blockN == n) && blockK == k) {
            // Per-channel [N, 1] or per-tensor [1, 1] FP8 scale broadcasts directly over [N, K].
            deqF = wF.mul(sF);
        } else if (n % blockN == 0 && k % blockK == 0) {
            if (is3d) {
                SDVariable w5 = wF.reshape(experts, nb, blockN, kb, blockK);
                SDVariable s5 = sF.reshape(experts, nb, 1, kb, 1);
                deqF = w5.mul(s5).reshape(experts, n, k);
            } else {
                SDVariable w4 = wF.reshape(nb, blockN, kb, blockK);
                SDVariable s4 = sF.reshape(nb, 1, kb, 1);
                deqF = w4.mul(s4).reshape(n, k);
            }
        } else {
            if (is3d) {
                SDVariable s5 = sF.reshape(experts, nb, 1, kb, 1);
                SDVariable sTiled = sd.tile(s5, 1, 1, (int) blockN, 1, (int) blockK)
                        .reshape(experts, nb * blockN, kb * blockK);
                SDVariable sCropped = sd.slice(sTiled, new int[]{0, 0, 0},
                        new int[]{(int) experts, (int) n, (int) k});
                deqF = wF.mul(sCropped);
            } else {
                SDVariable s4 = sF.reshape(nb, 1, kb, 1);
                SDVariable sTiled = sd.tile(s4, 1, (int) blockN, 1, (int) blockK)
                        .reshape(nb * blockN, kb * blockK);
                SDVariable sCropped = sd.slice(sTiled, new int[]{0, 0}, new int[]{(int) n, (int) k});
                deqF = wF.mul(sCropped);
            }
        }
        if (targetDtype != accumType) {
            return GGMLDTypePolicy.castTo(deqF, name, targetDtype);
        }
        return deqF.rename(name);
    }

    /**
     * Largest output count for which a dense SERIAL_FMA linear keeps its weight
     * K-contiguous ([N, K], read through transpose-B). Such a matmul has too few outputs to
     * fill the GPU, so each lane's serial K chain is latency-bound and the compiled kernel
     * streams the lane's own row with wide, multi-stage asynchronous copies. Wider
     * projections are bandwidth-bound and go through the permuted view, which constant
     * folding and SerialMatmulLayoutOptimizations store [K, N] so the lanes of one K step
     * read one contiguous segment. Qwen3.6-27B on GB10: the N=48 GDN in_proj_a/in_proj_b
     * pair 99 -> 39 us per layer K-contiguous, while the N>=2560 draft MLP matmuls were
     * 1.5-3.2x slower that way (ADR 0122).
     */
    static final long SERIAL_K_CONTIGUOUS_MAX_OUTPUTS = 1024;

    /**
     * System property ({@code nd4j.matmul.serialFma}) / env ({@code ND4J_MATMUL_SERIAL_FMA}) override
     * for dense HALF/BFLOAT16 linear projections.
     *
     * <p>By default, dense HALF/BFLOAT16 projections use {@link Mmul.Arithmetic#LEGACY} so CUDA DSP
     * dispatches to cuBLAS / cuBLASLt / CUTLASS Tensor Cores ({@code CUBLAS_COMPUTE_32F}) instead of
     * scalar {@code SERIAL_FMA}. {@code SERIAL_FMA} is automatically enabled only when the model
     * carries bundled MTP speculative-decoding weights (requiring bit-exact {@code W=1 == W>1}
     * draft verification) or when explicitly opted in via this property.</p>
     */
    public static final String SERIAL_FMA_PROPERTY = "nd4j.matmul.serialFma";
    public static final String SERIAL_FMA_ENV = "ND4J_MATMUL_SERIAL_FMA";

    static boolean shouldUseSerialFma(Map<String, INDArray> weights, DataType computeDtype) {
        if (computeDtype != DataType.HALF && computeDtype != DataType.BFLOAT16) {
            return false;
        }
        String override = System.getProperty(SERIAL_FMA_PROPERTY);
        if (override == null || override.isBlank()) {
            override = System.getenv(SERIAL_FMA_ENV);
        }
        if (override != null && !override.isBlank()) {
            String trimmed = override.trim();
            if ("true".equalsIgnoreCase(trimmed) || "1".equals(trimmed)) {
                return true;
            }
            if ("false".equalsIgnoreCase(trimmed) || "0".equals(trimmed)) {
                return false;
            }
        }
        if (hasQuantizedScaleWeights(weights)) {
            return false;
        }
        return hasMtpWeights(weights);
    }

    /**
     * Hybrid ModelOpt NVFP4 / FP8 / MXFP4 models (e.g., RadixArk Qwen4-35B-A3B-NVFP4,
     * NemoChonk-NVFP4-Spark) already execute their primary quantized projections via Tensor-Core /
     * block-scaled kernels rather than scalar SERIAL_FMA. Forcing their remaining BF16 dense or
     * MTP layers onto scalar SERIAL_FMA degrades decode by ~25-28% and prefill by ~55% with no
     * speculative-acceptance benefit (live-verified on DGX Spark in Round 179A+B).
     */
    private static boolean hasQuantizedScaleWeights(Map<String, INDArray> weights) {
        if (weights == null || weights.isEmpty()) {
            return false;
        }
        for (String key : weights.keySet()) {
            if (key == null) {
                continue;
            }
            if (key.endsWith(".weight_scale")
                    || key.endsWith(".weight_scale_2")
                    || key.endsWith(".weight_global_scale")
                    || key.contains(".__modelopt_")
                    || key.contains(".__mxfp4_")) {
                return true;
            }
        }
        return false;
    }

    private static boolean hasMtpWeights(Map<String, INDArray> weights) {
        if (weights == null || weights.isEmpty()) {
            return false;
        }
        for (String key : weights.keySet()) {
            if (key == null) {
                continue;
            }
            if (key.startsWith("mtp.")
                    || key.contains(".nextn")
                    || key.startsWith("nextn.")
                    || key.contains("nextn_predict")) {
                return true;
            }
        }
        return false;
    }

    /**
     * {@code activation @ weight^T} for a dense {@code [N, K]} weight.
     *
     * <p>Under Tensor-Core {@link Mmul.Arithmetic#LEGACY} mode (the default for non-MTP dense
     * HALF/BFLOAT16 models), the weight stays K-contiguous {@code [N, K]} and is read through
     * {@code transposeB=true} with zero transpose copy: same-dtype output runs directly on
     * {@code cublasGemmEx(CUBLAS_COMPUTE_32F)} / CUTLASS Tensor Cores, and explicit {@code FLOAT}
     * output runs on {@code typeHalfFloat} / {@code typeBfloatFloat} Tensor Cores.</p>
     *
     * <p>Under {@link Mmul.Arithmetic#SERIAL_FMA} mode (MTP speculative decoding or explicit opt-in),
     * narrow projections ({@code N <= SERIAL_K_CONTIGUOUS_MAX_OUTPUTS}) keep {@code transposeB=true}
     * while wider projections permute to {@code [K, N]} for coalesced K-slab loads.</p>
     */
    private static SDVariable linearMmul(SameDiff sd, String name, SDVariable activation, SDVariable weight,
                                         DataType computeDtype, DataType outputDtype, boolean serialFma) {
        boolean lowPrecisionFloat = computeDtype == DataType.HALF || computeDtype == DataType.BFLOAT16;
        DataType accumulationType = outputDtype == DataType.FLOAT
                ? outputDtype
                : GGMLDTypePolicy.accumulationType(computeDtype);
        if (!serialFma && lowPrecisionFloat) {
            MMulTranspose transposeB = MMulTranspose.builder().transposeB(true).build();
            if (outputDtype == DataType.FLOAT) {
                return new Mmul(sd, activation, weight, transposeB, Mmul.Arithmetic.LEGACY, DataType.FLOAT)
                        .outputVariable().rename(name);
            }
            if (outputDtype == computeDtype) {
                return new Mmul(sd, activation, weight, transposeB, Mmul.Arithmetic.LEGACY)
                        .outputVariable().rename(name);
            }
        }
        long[] weightShape = weight.getShape();
        if (!serialFma || accumulationType != DataType.FLOAT || weightShape == null || weightShape.length != 2
                || weightShape[0] <= 0 || weightShape[0] > SERIAL_K_CONTIGUOUS_MAX_OUTPUTS) {
            return fp32Mmul(sd, name, activation, weight.permute(1, 0), computeDtype, outputDtype, serialFma);
        }
        boolean restoreOutputType = accumulationType != outputDtype;
        String resultName = restoreOutputType ? name + "_accum" : name;
        MMulTranspose transposeB = MMulTranspose.builder().transposeB(true).build();
        SDVariable result = new Mmul(sd, activation, weight, transposeB, Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT)
                .outputVariable().rename(resultName);
        return restoreOutputType
                ? GGMLDTypePolicy.castTo(result, name, outputDtype)
                : result;
    }

    private static SDVariable modelOptConstant(SameDiff sd, String variableName,
            Map<String, INDArray> weights, String weightName, String suffix) {
        INDArray array = weights.get(weightName + suffix);
        if (array == null) {
            throw new IllegalArgumentException("Missing ModelOpt tensor " + weightName + suffix);
        }
        String name = variableName + suffix;
        SDVariable existing = sd.getVariable(name);
        return existing != null ? existing : sd.constant(name, array);
    }

    /**
     * Matmul using the importer-wide accumulation policy. Low-precision floating
     * operands accumulate in FP32 and the result is restored to the requested
     * model storage type.
     */
    public static SDVariable fp32Mmul(SameDiff sd, String name, SDVariable a, SDVariable b, DataType dtype) {
        return fp32Mmul(sd, name, a, b, dtype, dtype, shouldUseSerialFma(null, dtype));
    }

    private static SDVariable fp32Mmul(SameDiff sd, String name, SDVariable a, SDVariable b,
                                       DataType computeDtype, DataType outputDtype, boolean serialFma) {
        boolean lowPrecisionFloat = computeDtype == DataType.HALF || computeDtype == DataType.BFLOAT16;
        DataType accumulationType = outputDtype == DataType.FLOAT
                ? outputDtype
                : GGMLDTypePolicy.accumulationType(computeDtype);
        if (!serialFma && lowPrecisionFloat) {
            if (outputDtype == DataType.FLOAT) {
                return new Mmul(sd, a, b, MMulTranspose.allFalse(), Mmul.Arithmetic.LEGACY, DataType.FLOAT)
                        .outputVariable().rename(name);
            }
            if (outputDtype == computeDtype) {
                return new Mmul(sd, a, b, MMulTranspose.allFalse(), Mmul.Arithmetic.LEGACY)
                        .outputVariable().rename(name);
            }
        }
        boolean restoreOutputType = accumulationType != outputDtype;
        String resultName = restoreOutputType ? name + "_accum" : name;
        SDVariable result;
        if (serialFma && accumulationType == DataType.FLOAT) {
            result = new Mmul(sd, a, b, MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT)
                    .outputVariable().rename(resultName);
        } else {
            SDVariable computeA = GGMLDTypePolicy.castTo(a, name + "_a_accum", accumulationType);
            SDVariable computeB = GGMLDTypePolicy.castTo(b, name + "_b_accum", accumulationType);
            result = serialFma
                    ? new Mmul(sd, computeA, computeB, MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA)
                            .outputVariable().rename(resultName)
                    : sd.mmul(resultName, computeA, computeB);
        }
        return restoreOutputType
                ? GGMLDTypePolicy.castTo(result, name, outputDtype)
                : result;
    }
}
