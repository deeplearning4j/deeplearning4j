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

package org.eclipse.deeplearning4j.llm.generation;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.ShortPointer;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.shape.Permute;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptFp8Linear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptNvfp4Linear;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.IntStream;

/**
 * Runtime NVFP4 quantization for a bundled MTP predictor's {@code mtp_logits} output projection.
 *
 * <p>Large mixed-precision NVFP4 checkpoints (e.g. Qwen3.8-27B-NVFP4, 248,320-token vocabulary) keep
 * {@code lm_head} in FP8 (1 byte/weight, ~1.27 GB) to preserve exact target-distribution quality. During
 * speculative decoding with {@code K} draft steps, the target verify pass reads {@code lm_head} once while
 * the MTP predictor reads it {@code K} times serially (~20-25% of total decode GPU time on memory-bandwidth-bound
 * GPUs/APUs). Rewiring ONLY {@code mtp_logits} to a ModelOpt NVFP4 copy (~0.5625 bytes/weight, ~715 MB) cuts
 * draft {@code lm_head} memory traffic by ~1.78x while keeping full vocabulary coverage and leaving the target
 * {@code logits} projection on the exact untouched FP8 weights (100% mathematically lossless output).</p>
 *
 * <p>Controlled by {@code -Dnd4j.mtp.nvfp4DraftLmHead}: default enabled on CUDA for FP8 {@code lm_head}
 * weights {@code >= 256 MB} when free device memory has {@code >= 2 GiB} headroom; {@code false}/{@code 0}/{@code off}
 * disables; {@code force} enables regardless of backend or size threshold (for testing).</p>
 */
@Slf4j
final class MtpDraftLmHeadQuantizer {

    static final String SYS_PROP = "nd4j.mtp.nvfp4DraftLmHead";
    /**
     * Opt-in NVFP4 quantization of the target {@code logits} head ({@code -Dnd4j.lmHead.nvfp4Target=true|force}).
     * Inspired by {@code nemochonk-fast-inference} Core 2310 / D5 (262k-row BF16 {@code lm_head} read every step).
     * Disabled by default because target-head NVFP4 is lossy relative to exact FP8/BF16 logits.
     */
    static final String TARGET_SYS_PROP = "nd4j.lmHead.nvfp4Target";
    static final long DEFAULT_MIN_WEIGHT_BYTES = 256L * 1024L * 1024L;
    static final long MIN_FREE_VRAM_HEADROOM_BYTES = 2L * 1024L * 1024L * 1024L;

    static final String NVFP4_WEIGHT_VAR = "mtp.draft_nvfp4_lm_head.weight";
    static final String NVFP4_BLOCK_SCALE_VAR = "mtp.draft_nvfp4_lm_head.block_scale";
    static final String NVFP4_GLOBAL_SCALE_VAR = "mtp.draft_nvfp4_lm_head.global_scale";

    static final String TARGET_NVFP4_WEIGHT_VAR = "target.nvfp4_lm_head.weight";
    static final String TARGET_NVFP4_BLOCK_SCALE_VAR = "target.nvfp4_lm_head.block_scale";
    static final String TARGET_NVFP4_GLOBAL_SCALE_VAR = "target.nvfp4_lm_head.global_scale";

    /**
     * Cross-backend on-load Q8_0 quantization of a dense BF16/F16/F32 target {@code output.weight} ({@code lm_head}).
     * Inspired by Strata v0.2.46 ({@code 2a06cbcaba}, PR #12272): Unsloth Dynamic v3.5 ({@code UD-Q8_K_XL}) and
     * large-vocab checkpoints keep {@code output.weight} in BF16 (~1.3-2.1 GB); serving it as {@code GGML_QUANT_Q8_0}
     * via {@link GgmlQMatMul} cuts VRAM and decode head bandwidth by ~1.88x across CUDA, Vulkan, and CPU/ARM64 NEON
     * with near-lossless logit parity. Defaults to auto-enabled for {@code BFLOAT16} weights {@code >= 256 MB};
     * {@code false}/{@code 0}/{@code off} disables; {@code true}/{@code 1}/{@code on} enables for all float dtypes
     * {@code >= 256 MB}; {@code force} enables regardless of size or dtype (for testing).
     */
    static final String Q8_TARGET_SYS_PROP = "nd4j.lmHead.q8Target";
    static final String TARGET_Q8_WEIGHT_VAR = "target.q8_0_lm_head.weight";

    private static final int Q8_BLOCK = 32;
    private static final int Q8_BYTES_PER_BLOCK = 34;

    private static final int BLOCK = 16;
    private static final int CHUNK_ROWS = 64;
    private static final float E2M1_MAX = 6.0f;
    private static final float E4M3_MAX = 448.0f;
    private static final float E4M3_ROUNDING_LIMIT = 464.0f;

    /** Non-negative finite E4M3FN code values 0x00..0x7E (0x7F is NaN), strictly ascending. */
    private static final float[] E4M3_POS_VALUES = new float[127];
    /** Full signed 256-entry E4M3FN decode LUT (NaN codes 0x7F/0xFF -> Float.NaN). */
    private static final float[] E4M3_DECODE = new float[256];

    static {
        for (int code = 0; code < 127; code++) {
            int exp = code >>> 3;
            int mant = code & 7;
            float val = (exp == 0)
                    ? Math.scalb((float) mant, -9)
                    : Math.scalb(1.0f + mant / 8.0f, exp - 7);
            E4M3_POS_VALUES[code] = val;
            E4M3_DECODE[code] = val;
            E4M3_DECODE[code | 0x80] = -val;
        }
        E4M3_DECODE[0x7F] = Float.NaN;
        E4M3_DECODE[0xFF] = Float.NaN;
    }

    private MtpDraftLmHeadQuantizer() {
    }

    static final class QuantizedResult {
        final INDArray packed;
        final INDArray blockScales;
        final INDArray globalScale;

        QuantizedResult(INDArray packed, INDArray blockScales, INDArray globalScale) {
            this.packed = packed;
            this.blockScales = blockScales;
            this.globalScale = globalScale;
        }
    }

    /**
     * Quantize the bundled MTP predictor's FP8 or dense floating-point ({@code BFLOAT16}/{@code HALF}/{@code FLOAT})
     * {@code lm_head} to ModelOpt NVFP4 and rewire only {@code mtpLogitsVarName} in-place, leaving the target
     * {@code logits} branch untouched.
     *
     * @return {@code true} if {@code mtpLogitsVarName} was rewritten to {@link ModelOptNvfp4Linear}.
     */
    static boolean maybeOptimize(SameDiff decoder, String mtpLogitsVarName) {
        if (decoder == null || mtpLogitsVarName == null) {
            return false;
        }
        String prop = System.getProperty(SYS_PROP);
        boolean force = false;
        if (prop != null && !prop.trim().isEmpty()) {
            String norm = prop.trim().toLowerCase();
            if ("false".equals(norm) || "0".equals(norm) || "off".equals(norm)) {
                return false;
            }
            if ("force".equals(norm)) {
                force = true;
            } else if (!"true".equals(norm) && !"1".equals(norm) && !"on".equals(norm)) {
                log.warn("[MTP-NVFP4-LMHEAD] Ignoring unrecognized {}={}", SYS_PROP, prop);
                return false;
            }
        } else {
            // Default: CUDA backend only (WeightOnlyGemm TMA bulk NVFP4 path).
            if (!isCudaBackend()) {
                return false;
            }
        }
        return optimizeProjectionToNvfp4(decoder, mtpLogitsVarName, force,
                NVFP4_WEIGHT_VAR, NVFP4_BLOCK_SCALE_VAR, NVFP4_GLOBAL_SCALE_VAR,
                "[MTP-NVFP4-LMHEAD]", "bundled MTP draft lm_head");
    }

    /**
     * Opt-in NVFP4 quantization of the target {@code logits} head ({@code -Dnd4j.lmHead.nvfp4Target=true|force}).
     * Mirrors {@code nemochonk-fast-inference} Core 2310 (D5): after the MTP draft head has been derived from the
     * original weights, quantizing a large (e.g. 262k-row) BF16/FP16/FP8 target {@code lm_head} to NVFP4 cuts
     * per-step vocabulary-projection bandwidth by 1.8x-3.5x. Off by default.
     */
    static boolean maybeOptimizeTargetLmHead(SameDiff decoder, String logitsVarName) {
        if (decoder == null || logitsVarName == null) {
            return false;
        }
        String prop = System.getProperty(TARGET_SYS_PROP);
        if (prop == null || prop.trim().isEmpty()) {
            return false;
        }
        String norm = prop.trim().toLowerCase();
        boolean force;
        if ("force".equals(norm)) {
            force = true;
        } else if ("true".equals(norm) || "1".equals(norm) || "on".equals(norm)) {
            force = false;
            if (!isCudaBackend()) {
                return false;
            }
        } else {
            if (!"false".equals(norm) && !"0".equals(norm) && !"off".equals(norm)) {
                log.warn("[TARGET-NVFP4-LMHEAD] Ignoring unrecognized {}={}", TARGET_SYS_PROP, prop);
            }
            return false;
        }
        return optimizeProjectionToNvfp4(decoder, logitsVarName, force,
                TARGET_NVFP4_WEIGHT_VAR, TARGET_NVFP4_BLOCK_SCALE_VAR, TARGET_NVFP4_GLOBAL_SCALE_VAR,
                "[TARGET-NVFP4-LMHEAD]", "target lm_head");
    }

    /**
     * Cross-backend on-load Q8_0 quantization of a dense {@code BFLOAT16}/{@code HALF}/{@code FLOAT} target
     * {@code output.weight} ({@code lm_head}) via {@link GgmlQMatMul}.
     *
     * <p>By default, automatically rewrites large ({@code >= 256 MB}) {@code BFLOAT16} target heads (e.g. Unsloth
     * Dynamic v3.5 {@code UD-Q8_K_XL} 248k-262k vocabularies) to {@code GGML_QUANT_Q8_0} across CUDA, Vulkan, and
     * CPU/ARM64 NEON, halving head VRAM and decode bandwidth with near-lossless logit parity. Setting
     * {@code -Dnd4j.lmHead.q8Target=true} enables for {@code HALF}/{@code FLOAT} as well; {@code force} bypasses the
     * size floor (for unit tests); {@code false}/{@code 0}/{@code off} disables.</p>
     *
     * @return {@code true} if {@code logitsVarName} was rewritten to {@link GgmlQMatMul} ({@code Q8_0}).
     */
    static boolean maybeOptimizeTargetLmHeadToQ8(SameDiff decoder, String logitsVarName) {
        if (decoder == null || logitsVarName == null) {
            return false;
        }
        String prop = System.getProperty(Q8_TARGET_SYS_PROP);
        boolean force = false;
        boolean allowAllFloatDtypes = false;
        if (prop != null && !prop.trim().isEmpty()) {
            String norm = prop.trim().toLowerCase();
            if ("false".equals(norm) || "0".equals(norm) || "off".equals(norm)) {
                return false;
            }
            if ("force".equals(norm)) {
                force = true;
                allowAllFloatDtypes = true;
            } else if ("true".equals(norm) || "1".equals(norm) || "on".equals(norm)) {
                allowAllFloatDtypes = true;
            } else {
                log.warn("[TARGET-Q8-LMHEAD] Ignoring unrecognized {}={}", Q8_TARGET_SYS_PROP, prop);
                return false;
            }
        }
        return optimizeProjectionToQ8(decoder, logitsVarName, force, allowAllFloatDtypes,
                TARGET_Q8_WEIGHT_VAR, "[TARGET-Q8-LMHEAD]", "target lm_head");
    }

    private static boolean optimizeProjectionToQ8(SameDiff decoder, String targetVarName, boolean force,
                                                  boolean allowAllFloatDtypes, String weightVarName,
                                                  String logTag, String roleLabel) {
        Variable logitsVar = decoder.getVariables().get(targetVarName);
        if (logitsVar == null) {
            return false;
        }
        String producerOpName = logitsVar.getOutputOfOp();
        if (producerOpName == null) {
            return false;
        }
        SameDiffOp producerSdOp = decoder.getOps().get(producerOpName);
        if (producerSdOp == null) {
            return false;
        }
        DifferentialFunction df = producerSdOp.getOp();
        List<String> inputs = producerSdOp.getInputsToOp();
        List<String> outputs = producerSdOp.getOutputsOfOp();
        if (!(df instanceof Mmul) || inputs == null || inputs.size() != 2
                || outputs == null || outputs.size() != 1 || !targetVarName.equals(outputs.get(0))) {
            return false;
        }
        Mmul mmulOp = (Mmul) df;
        boolean transposeA = mmulOp.numIArguments() >= 1 && mmulOp.getIArgument(0) != 0L;
        boolean transposeB = mmulOp.numIArguments() >= 2 && mmulOp.getIArgument(1) != 0L;
        if (transposeA) {
            return false;
        }
        String xName = inputs.get(0);
        String rhsName = inputs.get(1);
        INDArray wArr = transposeB ? decoder.getArrForVarName(rhsName) : resolvePermutedWeight(decoder, rhsName);
        if (wArr == null || wArr.wasClosed() || !isDenseRowMajor2D(wArr)) {
            return false;
        }
        DataType wDt = wArr.dataType();
        if (allowAllFloatDtypes) {
            if (wDt != DataType.BFLOAT16 && wDt != DataType.HALF && wDt != DataType.FLOAT) {
                return false;
            }
        } else if (wDt != DataType.BFLOAT16) {
            return false;
        }
        long rows = wArr.size(0);
        long cols = wArr.size(1);
        if (rows <= 0 || cols <= 0 || (cols % Q8_BLOCK) != 0) {
            return false;
        }
        long srcBytes = rows * cols * wDt.width();
        if (!force && srcBytes < DEFAULT_MIN_WEIGHT_BYTES) {
            return false;
        }
        long q8Bytes = rows * (cols / Q8_BLOCK) * Q8_BYTES_PER_BLOCK;
        if (!hasMemoryHeadroom(force, q8Bytes, logTag)) {
            return false;
        }

        long t0 = System.nanoTime();
        INDArray packedQ8;
        try {
            packedQ8 = quantizeDenseToQ8_0(wArr);
        } catch (Throwable t) {
            log.warn("{} Failed to quantize {} [{}x{}] {} -> Q8_0; keeping original: {}",
                    logTag, roleLabel, rows, cols, wDt, t.getMessage());
            return false;
        }

        DataType outDtype = resolveQ8OutputDtype(decoder, mmulOp, targetVarName, xName, wDt);
        installQ8Op(decoder, producerOpName, producerSdOp, inputs, xName, packedQ8, rows, cols,
                outDtype, weightVarName);
        boolean rewroteLast = !"lm_logits_last".equals(targetVarName)
                && maybeShareQ8SecondaryHead(decoder, "lm_logits_last", wArr, packedQ8, rows, cols, wDt, weightVarName);
        long elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
        log.info("{} Quantized {} [{}x{}] {} ({} MB) -> Q8_0 ({} MB, out={}, sharedLast={}) in {} ms",
                logTag, roleLabel, rows, cols, wDt,
                srcBytes / (1024L * 1024L),
                q8Bytes / (1024L * 1024L),
                outDtype,
                rewroteLast,
                elapsedMs);
        return true;
    }

    private static boolean maybeShareQ8SecondaryHead(SameDiff decoder, String secondaryVarName,
                                                     INDArray expectedWeight, INDArray packedQ8,
                                                     long rows, long cols, DataType fallbackWeightDtype,
                                                     String weightVarName) {
        Variable secVar = decoder.getVariables().get(secondaryVarName);
        if (secVar == null || secVar.getOutputOfOp() == null) {
            return false;
        }
        String opName = secVar.getOutputOfOp();
        SameDiffOp sdOp = decoder.getOps().get(opName);
        if (sdOp == null) {
            return false;
        }
        DifferentialFunction df = sdOp.getOp();
        List<String> inputs = sdOp.getInputsToOp();
        List<String> outputs = sdOp.getOutputsOfOp();
        if (!(df instanceof Mmul) || inputs == null || inputs.size() != 2
                || outputs == null || outputs.size() != 1 || !secondaryVarName.equals(outputs.get(0))) {
            return false;
        }
        Mmul mmulOp = (Mmul) df;
        boolean transposeA = mmulOp.numIArguments() >= 1 && mmulOp.getIArgument(0) != 0L;
        boolean transposeB = mmulOp.numIArguments() >= 2 && mmulOp.getIArgument(1) != 0L;
        if (transposeA) {
            return false;
        }
        String xName = inputs.get(0);
        String rhsName = inputs.get(1);
        INDArray secWeight = transposeB ? decoder.getArrForVarName(rhsName) : resolvePermutedWeight(decoder, rhsName);
        if (secWeight != expectedWeight) {
            return false;
        }
        DataType outDtype = resolveQ8OutputDtype(decoder, mmulOp, secondaryVarName, xName, fallbackWeightDtype);
        installQ8Op(decoder, opName, sdOp, inputs, xName, packedQ8, rows, cols, outDtype, weightVarName);
        return true;
    }

    private static DataType resolveQ8OutputDtype(SameDiff decoder, Mmul mmulOp, String targetVarName,
                                                 String xName, DataType fallbackWeightDtype) {
        if (mmulOp.numDArguments() > 0 && mmulOp.dArgs().length == 1) {
            DataType dArg = mmulOp.dArgs()[0];
            if (dArg == DataType.FLOAT || dArg == DataType.HALF || dArg == DataType.BFLOAT16 || dArg == DataType.DOUBLE) {
                return dArg;
            }
        }
        Variable outVar = decoder.getVariables().get(targetVarName);
        if (outVar != null && outVar.getVariable() != null) {
            DataType outDt = outVar.getVariable().dataType();
            if (outDt == DataType.FLOAT || outDt == DataType.HALF || outDt == DataType.BFLOAT16 || outDt == DataType.DOUBLE) {
                return outDt;
            }
        }
        Variable xVar = decoder.getVariables().get(xName);
        if (xVar != null && xVar.getVariable() != null) {
            DataType xDt = xVar.getVariable().dataType();
            if (xDt == DataType.FLOAT || xDt == DataType.HALF || xDt == DataType.BFLOAT16 || xDt == DataType.DOUBLE) {
                return DataType.doubleOrFloat32Accumulator(xDt);
            }
        }
        return DataType.doubleOrFloat32Accumulator(fallbackWeightDtype);
    }

    private static void installQ8Op(SameDiff decoder, String producerOpName, SameDiffOp producerSdOp,
                                    List<String> inputs, String xName, INDArray packedQ8,
                                    long rows, long cols, DataType outDtype, String weightVarName) {
        SDVariable packedVar;
        if (decoder.hasVariable(weightVarName)) {
            packedVar = decoder.getVariable(weightVarName);
            if (decoder.getArrForVarName(weightVarName) != packedQ8) {
                decoder.associateArrayWithVariable(packedQ8, weightVarName);
            }
        } else {
            packedVar = decoder.constant(weightVarName, packedQ8);
        }

        GgmlQMatMul q8Op = new GgmlQMatMul();
        q8Op.setSameDiff(decoder);
        q8Op.setOwnName(producerOpName);
        q8Op.addIArgument(GgmlQMatMul.GGML_QUANT_Q8_0, rows, cols, GGMLDequantize.outputCode(outDtype));

        for (int i = 1; i < inputs.size(); i++) {
            Variable oldVar = decoder.getVariables().get(inputs.get(i));
            if (oldVar != null && oldVar.getInputsForOp() != null) {
                oldVar.getInputsForOp().remove(producerOpName);
            }
        }

        producerSdOp.setOp(q8Op);
        producerSdOp.setInputsToOp(new ArrayList<>(Arrays.asList(xName, packedVar.name())));
        Variable v = decoder.getVariables().get(packedVar.name());
        if (v != null) {
            List<String> consumers = v.getInputsForOp();
            if (consumers == null) {
                consumers = new ArrayList<>();
                v.setInputsForOp(consumers);
            }
            if (!consumers.contains(producerOpName)) {
                consumers.add(producerOpName);
            }
        }
        decoder.invalidateAllPlanCaches();
    }

    /**
     * Single-pass streaming row-parallel GGML {@code Q8_0} quantization of a dense C-order {@code [N, K]}
     * floating-point ({@code BFLOAT16}, {@code HALF}, or {@code FLOAT}) weight matrix without materializing an
     * intermediate {@code float[N * K]} buffer. Produces a rank-1 {@link DataType#BYTE} tensor of length
     * {@code N * (K / 32) * 34} matching {@code GGML_QUANT_Q8_0} ({@code 2-byte LE FP16 scale + 32 signed int8}).
     */
    static INDArray quantizeDenseToQ8_0(INDArray weight) {
        if (weight == null || !isDenseRowMajor2D(weight)) {
            throw new IllegalArgumentException("Expected dense row-major 2D floating-point weight");
        }
        final DataType dt = weight.dataType();
        if (dt != DataType.BFLOAT16 && dt != DataType.HALF && dt != DataType.FLOAT) {
            throw new IllegalArgumentException("Expected BFLOAT16/HALF/FLOAT weight, got " + dt);
        }
        final long rows = weight.size(0);
        final long cols = weight.size(1);
        if (rows <= 0 || cols <= 0 || (cols % Q8_BLOCK) != 0) {
            throw new IllegalArgumentException("Q8_0 quantization requires rows > 0, cols > 0, cols % 32 == 0");
        }
        Nd4j.getAffinityManager().ensureLocation(weight, AffinityManager.Location.HOST);

        final int colsInt = Math.toIntExact(cols);
        final int blocksPerRow = colsInt / Q8_BLOCK;
        final int rowBytes = blocksPerRow * Q8_BYTES_PER_BLOCK;
        final long totalElems = rows * cols;
        final long totalBytes = rows * rowBytes;

        final INDArray packedArr;
        try (MemoryWorkspace ignored = Nd4j.getWorkspaceManager().scopeOutOfWorkspaces()) {
            packedArr = Nd4j.createUninitialized(DataType.BYTE, new long[]{totalBytes}, 'c');
        }
        final BytePointer packedBase = new BytePointer(packedArr.data().pointer());
        final int numWorkers = (int) Math.min(
                Math.max(1, Math.min(24, Runtime.getRuntime().availableProcessors())),
                Math.max(1L, (rows + CHUNK_ROWS - 1L) / CHUNK_ROWS));
        final boolean[] sawNonFinite = new boolean[1];

        IntStream.range(0, numWorkers).parallel().forEach(workerId -> {
            final long wRowStart = (rows * workerId) / numWorkers;
            final long wRowEnd = (rows * (workerId + 1)) / numWorkers;
            final int maxChunk = (int) Math.min(CHUNK_ROWS, wRowEnd - wRowStart);
            final float[] fBuf = new float[maxChunk * colsInt];
            final short[] sBuf = (dt == DataType.FLOAT) ? null : new short[maxChunk * colsInt];
            final byte[] outBuf = new byte[maxChunk * rowBytes];
            final FloatPointer fp = (dt == DataType.FLOAT)
                    ? new FloatPointer(weight.data().pointer()).capacity(totalElems) : null;
            final ShortPointer sp = (dt != DataType.FLOAT)
                    ? new ShortPointer(weight.data().pointer()).capacity(totalElems) : null;
            final BytePointer dst = new BytePointer(packedBase).capacity(totalBytes);

            for (long rStart = wRowStart; rStart < wRowEnd; rStart += CHUNK_ROWS) {
                final int rCount = (int) Math.min(CHUNK_ROWS, wRowEnd - rStart);
                readDenseChunkAsFloat(dt, fp, sp, sBuf, fBuf, rStart * cols, rCount * colsInt);

                for (int r = 0; r < rCount; r++) {
                    final int rowInBase = r * colsInt;
                    final int rowOutBase = r * rowBytes;
                    for (int b = 0; b < blocksPerRow; b++) {
                        final int blkIn = rowInBase + b * Q8_BLOCK;
                        float amax = 0.0f;
                        for (int i = 0; i < Q8_BLOCK; i++) {
                            float a = Math.abs(fBuf[blkIn + i]);
                            if (!Float.isFinite(a)) {
                                sawNonFinite[0] = true;
                                return;
                            }
                            if (a > amax) {
                                amax = a;
                            }
                        }
                        final float scale = amax / 127.0f;
                        final short fp16Scale = floatToHalfBits(scale);
                        final float effectiveScale = halfBitsToFloat(fp16Scale & 0xFFFF);
                        final float invScale = effectiveScale == 0.0f ? 0.0f : (1.0f / effectiveScale);
                        final int blkOut = rowOutBase + b * Q8_BYTES_PER_BLOCK;
                        outBuf[blkOut] = (byte) (fp16Scale & 0xFF);
                        outBuf[blkOut + 1] = (byte) ((fp16Scale >>> 8) & 0xFF);
                        for (int i = 0; i < Q8_BLOCK; i++) {
                            int q = Math.round(fBuf[blkIn + i] * invScale);
                            if (q > 127) q = 127;
                            else if (q < -127) q = -127;
                            outBuf[blkOut + 2 + i] = (byte) q;
                        }
                    }
                }
                dst.position(rStart * rowBytes).put(outBuf, 0, rCount * rowBytes);
            }
        });

        if (sawNonFinite[0]) {
            packedArr.close();
            throw new IllegalArgumentException("Dense weight contains NaN or Inf");
        }
        Nd4j.getAffinityManager().tagLocation(packedArr, AffinityManager.Location.HOST);
        return packedArr;
    }

    /** IEEE-754 float32 -> binary16 (round-to-nearest-even, clamping finite overflow to 65504). */
    static short floatToHalfBits(float value) {
        int bits = Float.floatToIntBits(value);
        int sign = (bits >>> 16) & 0x8000;
        int exp = ((bits >>> 23) & 0xFF) - 127 + 15;
        int mant = bits & 0x7FFFFF;
        if (exp <= 0) {
            if (exp < -10) {
                return (short) sign;
            }
            mant = (mant | 0x800000) >>> (1 - exp);
            if ((mant & 0x1000) != 0 && ((mant & 0x2FFF) != 0)) {
                mant += 0x2000;
            }
            return (short) (sign | (mant >>> 13));
        }
        if (exp >= 31) {
            return (short) (sign | 0x7BFF);
        }
        if ((mant & 0x1000) != 0 && ((mant & 0x2FFF) != 0)) {
            mant += 0x2000;
            if ((mant & 0x800000) != 0) {
                mant = 0;
                exp++;
                if (exp >= 31) {
                    return (short) (sign | 0x7BFF);
                }
            }
        }
        return (short) (sign | (exp << 10) | (mant >>> 13));
    }

    private static boolean optimizeProjectionToNvfp4(SameDiff decoder, String targetVarName, boolean force,
                                                     String weightVarName, String blockScaleVarName,
                                                     String globalScaleVarName, String logTag, String roleLabel) {
        Variable logitsVar = decoder.getVariables().get(targetVarName);
        if (logitsVar == null) {
            return false;
        }
        String producerOpName = logitsVar.getOutputOfOp();
        if (producerOpName == null) {
            return false;
        }
        SameDiffOp producerSdOp = decoder.getOps().get(producerOpName);
        if (producerSdOp == null) {
            return false;
        }
        DifferentialFunction df = producerSdOp.getOp();
        List<String> inputs = producerSdOp.getInputsToOp();
        List<String> outputs = producerSdOp.getOutputsOfOp();
        if (inputs == null || outputs == null || outputs.size() != 1 || !targetVarName.equals(outputs.get(0))) {
            return false;
        }

        if (df instanceof ModelOptFp8Linear) {
            return rewriteFp8Projection(decoder, producerOpName, producerSdOp, (ModelOptFp8Linear) df, inputs, force,
                    weightVarName, blockScaleVarName, globalScaleVarName, logTag, roleLabel);
        }
        if (df instanceof Mmul) {
            return rewriteDenseMmulProjection(decoder, producerOpName, producerSdOp, (Mmul) df, inputs, force,
                    weightVarName, blockScaleVarName, globalScaleVarName, logTag, roleLabel);
        }
        return false;
    }

    private static boolean rewriteFp8Projection(SameDiff decoder, String producerOpName, SameDiffOp producerSdOp,
                                                ModelOptFp8Linear fp8Op, List<String> inputs, boolean force,
                                                String weightVarName, String blockScaleVarName,
                                                String globalScaleVarName, String logTag, String roleLabel) {
        if (inputs.size() != 3 && inputs.size() != 4) {
            return false;
        }
        String xName = inputs.get(0);
        String wName = inputs.get(1);
        String scaleName = inputs.get(2);
        INDArray wArr = decoder.getArrForVarName(wName);
        INDArray scaleArr = decoder.getArrForVarName(scaleName);
        if (wArr == null || scaleArr == null || wArr.wasClosed() || scaleArr.wasClosed()) {
            return false;
        }
        if (wArr.rank() != 2 || wArr.dataType() != DataType.FLOAT8 || scaleArr.dataType() != DataType.FLOAT) {
            return false;
        }
        if (!isDenseRowMajor2D(wArr)) {
            return false;
        }
        long rows = wArr.size(0);
        long cols = wArr.size(1);
        if (rows <= 0 || cols <= 0 || (cols % 32L) != 0 || (rows % 8L) != 0) {
            return false;
        }
        long scaleLen = scaleArr.length();
        if (scaleLen != 1L && scaleLen != rows) {
            return false;
        }
        long srcBytes = rows * cols;
        if (!force && srcBytes < DEFAULT_MIN_WEIGHT_BYTES) {
            return false;
        }
        long nvfp4Bytes = (rows * (cols / 2L)) + (rows * (cols / BLOCK));
        if (!hasMemoryHeadroom(force, nvfp4Bytes, logTag)) {
            return false;
        }

        long t0 = System.nanoTime();
        QuantizedResult q;
        try {
            q = quantizeFp8WeightOnly(wArr, scaleArr);
        } catch (Throwable t) {
            log.warn("{} Failed to quantize {} [{}x{}] FP8 -> NVFP4; keeping original: {}",
                    logTag, roleLabel, rows, cols, t.getMessage());
            return false;
        }

        boolean floatOutput = fp8Op.numIArguments() >= 1 && fp8Op.getIArgument(0) == 1L;
        DataType[] dArgs = fp8Op.numDArguments() > 0 ? fp8Op.dArgs() : new DataType[0];
        installNvfp4Op(decoder, producerOpName, producerSdOp, inputs, xName, q, floatOutput, dArgs,
                weightVarName, blockScaleVarName, globalScaleVarName);
        long elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
        log.info("{} Quantized {} [{}x{}] FP8 ({} MB) -> NVFP4 ({} MB) in {} ms",
                logTag, roleLabel, rows, cols,
                srcBytes / (1024L * 1024L),
                nvfp4Bytes / (1024L * 1024L),
                elapsedMs);
        return true;
    }

    private static boolean rewriteDenseMmulProjection(SameDiff decoder, String producerOpName, SameDiffOp producerSdOp,
                                                      Mmul mmulOp, List<String> inputs, boolean force,
                                                      String weightVarName, String blockScaleVarName,
                                                      String globalScaleVarName, String logTag, String roleLabel) {
        if (inputs.size() != 2) {
            return false;
        }
        boolean transposeA = mmulOp.numIArguments() >= 1 && mmulOp.getIArgument(0) != 0L;
        boolean transposeB = mmulOp.numIArguments() >= 2 && mmulOp.getIArgument(1) != 0L;
        if (transposeA) {
            return false;
        }
        String xName = inputs.get(0);
        String rhsName = inputs.get(1);
        INDArray wArr;
        if (transposeB) {
            wArr = decoder.getArrForVarName(rhsName);
        } else {
            // Handle Mmul(x, permute(W[V, H], [1, 0])) emitted by QuantizedLinear.linearMmul in SERIAL_FMA/FP32 mode.
            wArr = resolvePermutedWeight(decoder, rhsName);
        }
        if (wArr == null || wArr.wasClosed() || !isDenseRowMajor2D(wArr)) {
            return false;
        }
        DataType wDt = wArr.dataType();
        if (wDt != DataType.BFLOAT16 && wDt != DataType.HALF && wDt != DataType.FLOAT) {
            return false;
        }
        long rows = wArr.size(0);
        long cols = wArr.size(1);
        if (rows <= 0 || cols <= 0 || (cols % 32L) != 0 || (rows % 8L) != 0) {
            return false;
        }
        long srcBytes = rows * cols * wDt.width();
        if (!force && srcBytes < DEFAULT_MIN_WEIGHT_BYTES) {
            return false;
        }
        long nvfp4Bytes = (rows * (cols / 2L)) + (rows * (cols / BLOCK));
        if (!hasMemoryHeadroom(force, nvfp4Bytes, logTag)) {
            return false;
        }

        long t0 = System.nanoTime();
        QuantizedResult q;
        try {
            q = quantizeDenseWeightOnly(wArr);
        } catch (Throwable t) {
            log.warn("{} Failed to quantize {} [{}x{}] {} -> NVFP4; keeping original: {}",
                    logTag, roleLabel, rows, cols, wDt, t.getMessage());
            return false;
        }

        DataType[] dArgs = mmulOp.numDArguments() > 0 ? mmulOp.dArgs() : new DataType[0];
        boolean floatOutput = false;
        if (dArgs.length == 1 && dArgs[0] == DataType.FLOAT) {
            floatOutput = true;
        } else {
            Variable outVar = decoder.getVariables().get(producerSdOp.getOutputsOfOp().get(0));
            if (outVar != null && outVar.getVariable() != null
                    && outVar.getVariable().dataType() == DataType.FLOAT) {
                floatOutput = true;
            }
        }
        installNvfp4Op(decoder, producerOpName, producerSdOp, inputs, xName, q, floatOutput, dArgs,
                weightVarName, blockScaleVarName, globalScaleVarName);
        long elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
        log.info("{} Quantized {} [{}x{}] {} ({} MB) -> NVFP4 ({} MB) in {} ms",
                logTag, roleLabel, rows, cols, wDt,
                srcBytes / (1024L * 1024L),
                nvfp4Bytes / (1024L * 1024L),
                elapsedMs);
        return true;
    }

    private static INDArray resolvePermutedWeight(SameDiff decoder, String varName) {
        Variable v = decoder.getVariables().get(varName);
        if (v == null || v.getOutputOfOp() == null) {
            return null;
        }
        SameDiffOp op = decoder.getOps().get(v.getOutputOfOp());
        if (op == null || !(op.getOp() instanceof Permute)) {
            return null;
        }
        List<String> permInputs = op.getInputsToOp();
        if (permInputs == null || permInputs.isEmpty()) {
            return null;
        }
        return decoder.getArrForVarName(permInputs.get(0));
    }

    private static boolean hasMemoryHeadroom(boolean force, long nvfp4Bytes, String logTag) {
        if (!force && isCudaBackend()) {
            long freeMem = GenerationRuntimeBudget.detectPostLoadAvailableMemoryBytes();
            if (freeMem > 0 && freeMem < nvfp4Bytes + MIN_FREE_VRAM_HEADROOM_BYTES) {
                log.info("{} Skipping NVFP4 lm_head quantization: need {} MB + 2048 MB headroom, avail {} MB",
                        logTag, nvfp4Bytes / (1024L * 1024L), freeMem / (1024L * 1024L));
                return false;
            }
        }
        return true;
    }

    private static void installNvfp4Op(SameDiff decoder, String producerOpName, SameDiffOp producerSdOp,
                                       List<String> inputs, String xName, QuantizedResult q,
                                       boolean floatOutput, DataType[] dArgs,
                                       String weightVarName, String blockScaleVarName, String globalScaleVarName) {
        SDVariable packedVar = decoder.constant(weightVarName, q.packed);
        SDVariable blockScaleVar = decoder.constant(blockScaleVarName, q.blockScales);
        SDVariable globalScaleVar = decoder.constant(globalScaleVarName, q.globalScale);

        ModelOptNvfp4Linear nvfp4Op = new ModelOptNvfp4Linear();
        nvfp4Op.setSameDiff(decoder);
        nvfp4Op.setOwnName(producerOpName);
        nvfp4Op.addIArgument(floatOutput ? 1L : 0L);
        if (dArgs != null) {
            for (DataType dt : dArgs) {
                nvfp4Op.addDArgument(dt);
            }
        }

        // Detach producerOpName from the old weight/scale inputs (other branches retain their own edges).
        for (int i = 1; i < inputs.size(); i++) {
            Variable oldVar = decoder.getVariables().get(inputs.get(i));
            if (oldVar != null && oldVar.getInputsForOp() != null) {
                oldVar.getInputsForOp().remove(producerOpName);
            }
        }

        producerSdOp.setOp(nvfp4Op);
        producerSdOp.setInputsToOp(new ArrayList<>(Arrays.asList(
                xName, packedVar.name(), blockScaleVar.name(), globalScaleVar.name())));
        for (String newConstName : Arrays.asList(packedVar.name(), blockScaleVar.name(), globalScaleVar.name())) {
            Variable v = decoder.getVariables().get(newConstName);
            if (v != null) {
                List<String> consumers = v.getInputsForOp();
                if (consumers == null) {
                    consumers = new ArrayList<>();
                    v.setInputsForOp(consumers);
                }
                if (!consumers.contains(producerOpName)) {
                    consumers.add(producerOpName);
                }
            }
        }
        decoder.invalidateAllPlanCaches();
    }

    /**
     * Streaming row-parallel NVFP4 quantization of a dense C-order {@code [N, K]} floating-point
     * ({@code BFLOAT16}, {@code HALF}, or {@code FLOAT}) weight without materializing an intermediate
     * {@code float[N * K]} buffer. Bounds temporary memory to {@code CHUNK_ROWS * K} floats per worker
     * (critical for 262k-row vocabularies like NemoChonk).
     */
    static QuantizedResult quantizeDenseWeightOnly(INDArray weight) {
        if (weight == null || !isDenseRowMajor2D(weight)) {
            throw new IllegalArgumentException("Expected dense row-major 2D floating-point weight");
        }
        final DataType dt = weight.dataType();
        if (dt != DataType.BFLOAT16 && dt != DataType.HALF && dt != DataType.FLOAT) {
            throw new IllegalArgumentException("Expected BFLOAT16/HALF/FLOAT weight, got " + dt);
        }
        final long rows = weight.size(0);
        final long cols = weight.size(1);
        if (rows <= 0 || cols <= 0 || (cols % BLOCK) != 0) {
            throw new IllegalArgumentException("NVFP4 quantization requires rows > 0, cols > 0, cols % 16 == 0");
        }
        Nd4j.getAffinityManager().ensureLocation(weight, AffinityManager.Location.HOST);

        final int colsInt = Math.toIntExact(cols);
        final int blocksPerRow = colsInt / BLOCK;
        final int packedCols = colsInt / 2;
        final long totalElems = rows * cols;
        final long packedTotalBytes = rows * packedCols;
        final long scalesTotalBytes = rows * blocksPerRow;

        final int numWorkers = (int) Math.min(
                Math.max(1, Math.min(24, Runtime.getRuntime().availableProcessors())),
                Math.max(1L, (rows + CHUNK_ROWS - 1L) / CHUNK_ROWS));

        // Pass 1: streaming row-parallel global amax
        final float[] workerMax = new float[numWorkers];
        final boolean[] sawNonFinite = new boolean[1];
        IntStream.range(0, numWorkers).parallel().forEach(workerId -> {
            final long wRowStart = (rows * workerId) / numWorkers;
            final long wRowEnd = (rows * (workerId + 1)) / numWorkers;
            final int maxChunk = (int) Math.min(CHUNK_ROWS, wRowEnd - wRowStart);
            final float[] fBuf = new float[maxChunk * colsInt];
            final short[] sBuf = (dt == DataType.FLOAT) ? null : new short[maxChunk * colsInt];
            final FloatPointer fp = (dt == DataType.FLOAT)
                    ? new FloatPointer(weight.data().pointer()).capacity(totalElems) : null;
            final ShortPointer sp = (dt != DataType.FLOAT)
                    ? new ShortPointer(weight.data().pointer()).capacity(totalElems) : null;
            float localMax = 0.0f;
            for (long rStart = wRowStart; rStart < wRowEnd; rStart += CHUNK_ROWS) {
                final int rCount = (int) Math.min(CHUNK_ROWS, wRowEnd - rStart);
                final int count = rCount * colsInt;
                readDenseChunkAsFloat(dt, fp, sp, sBuf, fBuf, rStart * cols, count);
                for (int i = 0; i < count; i++) {
                    float a = Math.abs(fBuf[i]);
                    if (!Float.isFinite(a)) {
                        sawNonFinite[0] = true;
                        return;
                    }
                    if (a > localMax) {
                        localMax = a;
                    }
                }
            }
            workerMax[workerId] = localMax;
        });

        if (sawNonFinite[0]) {
            throw new IllegalArgumentException("Dense weight contains NaN or Inf");
        }
        float amax = 0.0f;
        for (float cm : workerMax) {
            if (cm > amax) {
                amax = cm;
            }
        }
        if (!(amax > 0.0f) || !Float.isFinite(amax)) {
            throw new IllegalArgumentException("NVFP4 quantization requires finite nonzero weight, got amax=" + amax);
        }

        final float global = amax / (E2M1_MAX * E4M3_MAX);
        final float blockDenominator = E2M1_MAX * global;

        final INDArray packedArr;
        final INDArray blockScaleArr;
        final INDArray globalScaleArr;
        try (MemoryWorkspace ignored = Nd4j.getWorkspaceManager().scopeOutOfWorkspaces()) {
            packedArr = Nd4j.createUninitialized(DataType.UBYTE, new long[]{rows, packedCols}, 'c');
            blockScaleArr = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{rows, blocksPerRow}, 'c');
            globalScaleArr = Nd4j.scalar(DataType.FLOAT, global);
        }

        final BytePointer packedBase = new BytePointer(packedArr.data().pointer());
        final BytePointer scalesBase = new BytePointer(blockScaleArr.data().pointer());

        // Pass 2: streaming row-parallel block-16 quantize & pack
        IntStream.range(0, numWorkers).parallel().forEach(workerId -> {
            final long wRowStart = (rows * workerId) / numWorkers;
            final long wRowEnd = (rows * (workerId + 1)) / numWorkers;
            final int maxChunk = (int) Math.min(CHUNK_ROWS, wRowEnd - wRowStart);
            final float[] fBuf = new float[maxChunk * colsInt];
            final short[] sBuf = (dt == DataType.FLOAT) ? null : new short[maxChunk * colsInt];
            final byte[] packedBuf = new byte[maxChunk * packedCols];
            final byte[] scaleBuf = new byte[maxChunk * blocksPerRow];
            final FloatPointer fp = (dt == DataType.FLOAT)
                    ? new FloatPointer(weight.data().pointer()).capacity(totalElems) : null;
            final ShortPointer sp = (dt != DataType.FLOAT)
                    ? new ShortPointer(weight.data().pointer()).capacity(totalElems) : null;
            final BytePointer dstPack = new BytePointer(packedBase).capacity(packedTotalBytes);
            final BytePointer dstScale = new BytePointer(scalesBase).capacity(scalesTotalBytes);

            for (long rStart = wRowStart; rStart < wRowEnd; rStart += CHUNK_ROWS) {
                final int rCount = (int) Math.min(CHUNK_ROWS, wRowEnd - rStart);
                readDenseChunkAsFloat(dt, fp, sp, sBuf, fBuf, rStart * cols, rCount * colsInt);

                for (int r = 0; r < rCount; r++) {
                    final int rowInBase = r * colsInt;
                    final int rowPackBase = r * packedCols;
                    final int rowScaleBase = r * blocksPerRow;

                    for (int b = 0; b < blocksPerRow; b++) {
                        final int blkBase = rowInBase + b * BLOCK;
                        float blkMax = 0.0f;
                        for (int i = 0; i < BLOCK; i++) {
                            float a = Math.abs(fBuf[blkBase + i]);
                            if (a > blkMax) {
                                blkMax = a;
                            }
                        }
                        float bs = blkMax / blockDenominator;
                        if (bs == 0.0f) {
                            bs = 1.0f;
                        }
                        int scaleCode = encodeE4m3(bs);
                        scaleBuf[rowScaleBase + b] = (byte) scaleCode;

                        float denom = E4M3_POS_VALUES[scaleCode] * global;
                        float invDenom = denom == 0.0f ? 0.0f : (1.0f / denom);
                        final int packOut = rowPackBase + b * (BLOCK / 2);
                        for (int i = 0; i < BLOCK; i += 2) {
                            int c0 = encodeE2m1(fBuf[blkBase + i] * invDenom);
                            int c1 = encodeE2m1(fBuf[blkBase + i + 1] * invDenom);
                            packedBuf[packOut + (i >>> 1)] = (byte) (c0 | (c1 << 4));
                        }
                    }
                }
                dstPack.position(rStart * packedCols).put(packedBuf, 0, rCount * packedCols);
                dstScale.position(rStart * blocksPerRow).put(scaleBuf, 0, rCount * blocksPerRow);
            }
        });

        Nd4j.getAffinityManager().tagLocation(packedArr, AffinityManager.Location.HOST);
        Nd4j.getAffinityManager().tagLocation(blockScaleArr, AffinityManager.Location.HOST);
        Nd4j.getAffinityManager().tagLocation(globalScaleArr, AffinityManager.Location.HOST);
        return new QuantizedResult(packedArr, blockScaleArr, globalScaleArr);
    }

    private static void readDenseChunkAsFloat(DataType dt, FloatPointer fp, ShortPointer sp,
                                              short[] sBuf, float[] fBuf, long offset, int count) {
        if (dt == DataType.FLOAT) {
            fp.position(offset).get(fBuf, 0, count);
        } else if (dt == DataType.BFLOAT16) {
            sp.position(offset).get(sBuf, 0, count);
            for (int i = 0; i < count; i++) {
                fBuf[i] = Float.intBitsToFloat((sBuf[i] & 0xFFFF) << 16);
            }
        } else {
            sp.position(offset).get(sBuf, 0, count);
            for (int i = 0; i < count; i++) {
                fBuf[i] = halfBitsToFloat(sBuf[i] & 0xFFFF);
            }
        }
    }

    private static float halfBitsToFloat(int h) {
        int sign = (h & 0x8000) << 16;
        int exp = (h >>> 10) & 0x1F;
        int mant = h & 0x03FF;
        if (exp == 0) {
            if (mant == 0) {
                return Float.intBitsToFloat(sign);
            }
            while ((mant & 0x0400) == 0) {
                mant <<= 1;
                exp--;
            }
            exp++;
            mant &= ~0x0400;
            return Float.intBitsToFloat(sign | ((exp + 112) << 23) | (mant << 13));
        }
        if (exp == 31) {
            return Float.intBitsToFloat(sign | 0x7F800000 | (mant << 13));
        }
        return Float.intBitsToFloat(sign | ((exp + 112) << 23) | (mant << 13));
    }

    /**
     * Streaming row-parallel NVFP4 quantization of a dense C-order {@code [N, K]} FLOAT8 E4M3 weight with
     * a per-tensor ({@code length == 1}) or per-channel ({@code length == N}) FLOAT32 weight scale.
     * Produces outputs bit-identical to {@code ModelOptNvfp4Quantizer.quantize(dequantizedFp8)} without
     * allocating an intermediate {@code float[N * K]} buffer.
     */
    static QuantizedResult quantizeFp8WeightOnly(INDArray fp8Weight, INDArray weightScale) {
        if (fp8Weight == null || weightScale == null) {
            throw new IllegalArgumentException("fp8Weight and weightScale must be non-null");
        }
        if (fp8Weight.rank() != 2 || fp8Weight.dataType() != DataType.FLOAT8) {
            throw new IllegalArgumentException("Expected rank-2 FLOAT8 weight, got "
                    + fp8Weight.dataType() + " " + Arrays.toString(fp8Weight.shape()));
        }
        if (!isDenseRowMajor2D(fp8Weight)) {
            throw new IllegalArgumentException("Expected dense C-order FLOAT8 weight, got order="
                    + fp8Weight.ordering() + " stride=" + Arrays.toString(fp8Weight.stride())
                    + " shape=" + Arrays.toString(fp8Weight.shape()) + " view=" + fp8Weight.isView());
        }
        final long rows = fp8Weight.size(0);
        final long cols = fp8Weight.size(1);
        if (rows <= 0 || cols <= 0 || (cols % BLOCK) != 0) {
            throw new IllegalArgumentException("NVFP4 quantization requires rows > 0, cols > 0, cols % 16 == 0");
        }
        if (weightScale.dataType() != DataType.FLOAT) {
            throw new IllegalArgumentException("Expected FLOAT weightScale, got " + weightScale.dataType());
        }
        final long scaleLen = weightScale.length();
        if (scaleLen != 1L && scaleLen != rows) {
            throw new IllegalArgumentException("weightScale length " + scaleLen
                    + " does not match 1 or rows=" + rows);
        }

        // Wave 25B: On CUDA, quantize directly on GPU via native modelopt_fp8_to_nvfp4 (~15 ms on Spark GB10 vs
        // ~513 ms CPU, zero 715 MB host allocation/H2D copy). Falls back cleanly to CPU LUT path if op is absent.
        if (isCudaBackend()) {
            QuantizedResult gpuResult = tryQuantizeFp8WeightOnlyNative(fp8Weight, weightScale, rows, cols);
            if (gpuResult != null) {
                return gpuResult;
            }
        }
        return quantizeFp8WeightOnlyCpu(fp8Weight, weightScale);
    }

    private static QuantizedResult tryQuantizeFp8WeightOnlyNative(INDArray fp8Weight, INDArray weightScale,
                                                                  long rows, long cols) {
        final long packedCols = cols / 2L;
        final long blocksPerRow = cols / BLOCK;
        INDArray packedArr = null;
        INDArray blockScaleArr = null;
        INDArray globalScaleArr = null;
        try {
            try (MemoryWorkspace ignored = Nd4j.getWorkspaceManager().scopeOutOfWorkspaces()) {
                packedArr = Nd4j.createUninitialized(DataType.UBYTE, new long[]{rows, packedCols}, 'c');
                blockScaleArr = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{rows, blocksPerRow}, 'c');
                globalScaleArr = Nd4j.createUninitialized(DataType.FLOAT, new long[0], 'c');
            }
            DynamicCustomOp op = DynamicCustomOp.builder("modelopt_fp8_to_nvfp4")
                    .addInputs(fp8Weight, weightScale)
                    .addOutputs(packedArr, blockScaleArr, globalScaleArr)
                    .build();
            Nd4j.exec(op);
            return new QuantizedResult(packedArr, blockScaleArr, globalScaleArr);
        } catch (RuntimeException ex) {
            if (packedArr != null && !packedArr.wasClosed()) packedArr.close();
            if (blockScaleArr != null && !blockScaleArr.wasClosed()) blockScaleArr.close();
            if (globalScaleArr != null && !globalScaleArr.wasClosed()) globalScaleArr.close();
            String msg = ex.getMessage();
            if (msg != null && msg.contains("modelopt_fp8_to_nvfp4:")) {
                throw new IllegalArgumentException(msg, ex);
            }
            log.debug("[MTP-NVFP4-LMHEAD] Native modelopt_fp8_to_nvfp4 unavailable ({}), falling back to Java CPU quantizer",
                    msg);
            return null;
        }
    }

    /**
     * CPU Java LUT implementation of {@link #quantizeFp8WeightOnly}, exposed package-private for
     * bit-exact CPU-vs-GPU parity verification.
     */
    static QuantizedResult quantizeFp8WeightOnlyCpu(INDArray fp8Weight, INDArray weightScale) {
        final long rows = fp8Weight.size(0);
        final long cols = fp8Weight.size(1);
        Nd4j.getAffinityManager().ensureLocation(fp8Weight, AffinityManager.Location.HOST);
        Nd4j.getAffinityManager().ensureLocation(weightScale, AffinityManager.Location.HOST);

        final float[] scales = weightScale.data().asFloat();
        final boolean perChannel;
        if (scales.length == 1) {
            perChannel = false;
        } else if (scales.length == rows) {
            perChannel = true;
        } else {
            throw new IllegalArgumentException("weightScale length " + scales.length
                    + " does not match 1 or rows=" + rows);
        }
        for (float s : scales) {
            if (!Float.isFinite(s) || s <= 0.0f) {
                throw new IllegalArgumentException("Non-positive or non-finite FP8 weight scale: " + s);
            }
        }

        final int colsInt = Math.toIntExact(cols);
        final int blocksPerRow = colsInt / BLOCK;
        final int packedCols = colsInt / 2;
        final long totalBytes = rows * cols;
        final long packedTotalBytes = rows * packedCols;
        final long scalesTotalBytes = rows * blocksPerRow;

        final BytePointer wBase = new BytePointer(fp8Weight.data().pointer());
        final int numWorkers = (int) Math.min(
                Math.max(1, Math.min(24, Runtime.getRuntime().availableProcessors())),
                Math.max(1L, (rows + CHUNK_ROWS - 1L) / CHUNK_ROWS));

        // Pass 1: parallel global amax using integer max over E4M3 magnitude codes (0x00..0x7E strictly monotonic).
        final float[] workerMax = new float[numWorkers];
        final boolean[] sawNan = new boolean[1];
        IntStream.range(0, numWorkers).parallel().forEach(workerId -> {
            final long wRowStart = (rows * workerId) / numWorkers;
            final long wRowEnd = (rows * (workerId + 1)) / numWorkers;
            final byte[] rowBuf = new byte[(int) Math.min(CHUNK_ROWS, wRowEnd - wRowStart) * colsInt];
            final BytePointer src = new BytePointer(wBase).capacity(totalBytes);
            float localMax = 0.0f;
            for (long rStart = wRowStart; rStart < wRowEnd; rStart += CHUNK_ROWS) {
                final int rCount = (int) Math.min(CHUNK_ROWS, wRowEnd - rStart);
                final int readBytes = rCount * colsInt;
                src.position(rStart * cols).get(rowBuf, 0, readBytes);
                for (int r = 0; r < rCount; r++) {
                    final int base = r * colsInt;
                    int rowMaxCode = 0;
                    for (int c = 0; c < colsInt; c++) {
                        int magCode = rowBuf[base + c] & 0x7F;
                        if (magCode > rowMaxCode) {
                            rowMaxCode = magCode;
                        }
                    }
                    if (rowMaxCode == 0x7F) {
                        sawNan[0] = true;
                        return;
                    }
                    float rowScale = perChannel ? scales[(int) (rStart + r)] : scales[0];
                    float rowMax = E4M3_POS_VALUES[rowMaxCode] * rowScale;
                    if (rowMax > localMax) {
                        localMax = rowMax;
                    }
                }
            }
            workerMax[workerId] = localMax;
        });

        if (sawNan[0]) {
            throw new IllegalArgumentException("FP8 weight contains NaN");
        }
        float amax = 0.0f;
        for (float cm : workerMax) {
            if (cm > amax) {
                amax = cm;
            }
        }
        if (!(amax > 0.0f) || !Float.isFinite(amax)) {
            throw new IllegalArgumentException("NVFP4 quantization requires finite nonzero weight, got amax=" + amax);
        }

        final float global = amax / (E2M1_MAX * E4M3_MAX);
        final float blockDenominator = E2M1_MAX * global;

        final INDArray packedArr;
        final INDArray blockScaleArr;
        final INDArray globalScaleArr;
        try (MemoryWorkspace ignored = Nd4j.getWorkspaceManager().scopeOutOfWorkspaces()) {
            packedArr = Nd4j.createUninitialized(DataType.UBYTE, new long[]{rows, packedCols}, 'c');
            blockScaleArr = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{rows, blocksPerRow}, 'c');
            globalScaleArr = Nd4j.scalar(DataType.FLOAT, global);
        }

        final BytePointer packedBase = new BytePointer(packedArr.data().pointer());
        final BytePointer scalesBase = new BytePointer(blockScaleArr.data().pointer());

        // For per-tensor scales, precompute the entire (blkMaxCode -> scaleCode) and
        // (scaleCode, magCode) -> e2m1Mag 16 KB L1D LUT once and share read-only across workers.
        final byte[] sharedScaleByMax;
        final byte[] sharedLut;
        if (!perChannel) {
            final float s0 = scales[0];
            final float[] scaledVals = new float[127];
            for (int mc = 0; mc < 127; mc++) {
                scaledVals[mc] = E4M3_POS_VALUES[mc] * s0;
            }
            sharedScaleByMax = new byte[127];
            for (int mc = 0; mc < 127; mc++) {
                float bs = scaledVals[mc] / blockDenominator;
                if (bs == 0.0f) {
                    bs = 1.0f;
                }
                sharedScaleByMax[mc] = (byte) encodeE4m3(bs);
            }
            sharedLut = new byte[127 * 128];
            for (int sc = 0; sc < 127; sc++) {
                fillRowScaleLut(sharedLut, sc << 7, scaledVals, E4M3_POS_VALUES[sc] * global);
            }
        } else {
            sharedScaleByMax = null;
            sharedLut = null;
        }

        // Pass 2: parallel block-16 quantize & pack directly into native UBYTE / FLOAT8 buffers with reusable per-worker tiles.
        IntStream.range(0, numWorkers).parallel().forEach(workerId -> {
            final long wRowStart = (rows * workerId) / numWorkers;
            final long wRowEnd = (rows * (workerId + 1)) / numWorkers;
            final int maxChunk = (int) Math.min(CHUNK_ROWS, wRowEnd - wRowStart);
            final byte[] rowBuf = new byte[maxChunk * colsInt];
            final byte[] packedBuf = new byte[maxChunk * packedCols];
            final byte[] scaleBuf = new byte[maxChunk * blocksPerRow];

            // Per-worker L1D-resident row LUT cache for per-channel scales (16 KB, stamped per row).
            final float[] rowScaled = perChannel ? new float[127] : null;
            final byte[] rowLut = perChannel ? new byte[127 * 128] : sharedLut;
            final int[] rowLutStamp = perChannel ? new int[127] : null;
            int stamp = 0;

            final BytePointer src = new BytePointer(wBase).capacity(totalBytes);
            final BytePointer dstPack = new BytePointer(packedBase).capacity(packedTotalBytes);
            final BytePointer dstScale = new BytePointer(scalesBase).capacity(scalesTotalBytes);

            for (long rStart = wRowStart; rStart < wRowEnd; rStart += CHUNK_ROWS) {
                final int rCount = (int) Math.min(CHUNK_ROWS, wRowEnd - rStart);
                src.position(rStart * cols).get(rowBuf, 0, rCount * colsInt);

                for (int r = 0; r < rCount; r++) {
                    final int rowInBase = r * colsInt;
                    final int rowPackBase = r * packedCols;
                    final int rowScaleBase = r * blocksPerRow;

                    if (perChannel) {
                        if (++stamp == 0) {
                            Arrays.fill(rowLutStamp, 0);
                            stamp = 1;
                        }
                        final float rowScale = scales[(int) (rStart + r)];
                        for (int mc = 0; mc < 127; mc++) {
                            rowScaled[mc] = E4M3_POS_VALUES[mc] * rowScale;
                        }
                    }

                    for (int b = 0; b < blocksPerRow; b++) {
                        final int blkBase = rowInBase + b * BLOCK;
                        int m0 = rowBuf[blkBase] & 0x7F;
                        int m1 = rowBuf[blkBase + 1] & 0x7F;
                        int m2 = rowBuf[blkBase + 2] & 0x7F;
                        int m3 = rowBuf[blkBase + 3] & 0x7F;
                        for (int i = 4; i < BLOCK; i += 4) {
                            int v0 = rowBuf[blkBase + i] & 0x7F;
                            int v1 = rowBuf[blkBase + i + 1] & 0x7F;
                            int v2 = rowBuf[blkBase + i + 2] & 0x7F;
                            int v3 = rowBuf[blkBase + i + 3] & 0x7F;
                            if (v0 > m0) m0 = v0;
                            if (v1 > m1) m1 = v1;
                            if (v2 > m2) m2 = v2;
                            if (v3 > m3) m3 = v3;
                        }
                        int blkMaxCode = Math.max(Math.max(m0, m1), Math.max(m2, m3));

                        final int scaleCode;
                        if (perChannel) {
                            float blockScale = rowScaled[blkMaxCode] / blockDenominator;
                            if (blockScale == 0.0f) {
                                blockScale = 1.0f;
                            }
                            scaleCode = encodeE4m3(blockScale);
                            if (rowLutStamp[scaleCode] != stamp) {
                                rowLutStamp[scaleCode] = stamp;
                                fillRowScaleLut(rowLut, scaleCode << 7, rowScaled, E4M3_POS_VALUES[scaleCode] * global);
                            }
                        } else {
                            scaleCode = sharedScaleByMax[blkMaxCode] & 0xFF;
                        }
                        scaleBuf[rowScaleBase + b] = (byte) scaleCode;

                        final int lutBase = scaleCode << 7;
                        final int packOut = rowPackBase + b * (BLOCK / 2);
                        for (int i = 0; i < BLOCK; i += 2) {
                            int b0 = rowBuf[blkBase + i];
                            int b1 = rowBuf[blkBase + i + 1];
                            int mc0 = b0 & 0x7F;
                            int mc1 = b1 & 0x7F;
                            // For mc in 1..126, (-mc) has bit 7 set; for mc == 0 (-0.0f/+0.0f), (-0) == 0 -> +0 code.
                            int c0 = (rowLut[lutBase | mc0] & 0x07) | ((b0 & -mc0 & 0x80) >>> 4);
                            int c1 = (rowLut[lutBase | mc1] & 0x07) | ((b1 & -mc1 & 0x80) >>> 4);
                            packedBuf[packOut + (i >>> 1)] = (byte) (c0 | (c1 << 4));
                        }
                    }
                }

                dstPack.position(rStart * packedCols).put(packedBuf, 0, rCount * packedCols);
                dstScale.position(rStart * blocksPerRow).put(scaleBuf, 0, rCount * blocksPerRow);
            }
        });

        Nd4j.getAffinityManager().tagLocation(packedArr, AffinityManager.Location.HOST);
        Nd4j.getAffinityManager().tagLocation(blockScaleArr, AffinityManager.Location.HOST);
        Nd4j.getAffinityManager().tagLocation(globalScaleArr, AffinityManager.Location.HOST);
        return new QuantizedResult(packedArr, blockScaleArr, globalScaleArr);
    }

    /**
     * Fill {@code lut[lutBase .. lutBase + 126]} with bit-identical unsigned E2M1 codes for
     * {@code encodeE2m1Pos(rowScaled[mc] / denom)} using monotonic binary search over the 7 code transitions
     * (~32 float divisions instead of 127, 100% bit-identical to elementwise division).
     */
    private static void fillRowScaleLut(byte[] lut, int lutBase, float[] rowScaled, float denom) {
        if (denom == 0.0f) {
            lut[lutBase] = (byte) encodeE2m1(0.0f / 0.0f);
            Arrays.fill(lut, lutBase + 1, lutBase + 127, (byte) 7);
            return;
        }
        int prevCut = 0;
        for (int code = 0; code < 7; code++) {
            int lo = prevCut;
            int hi = 127;
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                if (encodeE2m1Pos(rowScaled[mid] / denom) <= code) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            for (int k = prevCut; k < lo; k++) {
                lut[lutBase + k] = (byte) code;
            }
            prevCut = lo;
            if (prevCut == 127) {
                return;
            }
        }
        for (int k = prevCut; k < 127; k++) {
            lut[lutBase + k] = (byte) 7;
        }
    }

    /** Non-negative E2M1 magnitude code {0..7}, nearest with ties to even code. */
    private static int encodeE2m1Pos(float mag) {
        if (mag < 1.75f) {
            if (mag < 0.75f) {
                return (mag > 0.25f) ? 1 : 0;
            }
            if (mag < 1.25f) {
                return 2; // 0.75 (tie to even=2) .. <1.25 -> 2
            }
            return (mag > 1.25f) ? 3 : 2; // 1.25 ties to even=2
        }
        if (mag < 3.5f) {
            if (mag < 2.5f) {
                return 4; // 1.75 (tie to even=4) .. <2.5 -> 4
            }
            return (mag > 2.5f) ? 5 : 4; // 2.5 ties to even=4
        }
        if (mag < 5.0f) {
            return 6; // 3.5 (tie to even=6) .. <5.0 -> 6
        }
        return (mag > 5.0f) ? 7 : 6; // 5.0 ties to even=6
    }

    /** E2M1 code of a scaled value: nearest magnitude {0, 0.5, 1, 1.5, 2, 3, 4, 6}, ties to even code. */
    private static int encodeE2m1(float value) {
        final int code = encodeE2m1Pos(Math.abs(value));
        return value < 0.0f ? (code | 8) : code;
    }

    /**
     * E4M3FN code of a non-negative value below 464: nearest, ties to even code.
     * Branchless O(1) IEEE-754 rounding, bit-identical to binary search over {@link #E4M3_POS_VALUES}.
     */
    static int encodeE4m3(float value) {
        if (!(value >= 0.0f && value < E4M3_ROUNDING_LIMIT)) {
            throw new IllegalArgumentException("Block scale outside E4M3 range: " + value);
        }
        if (value < 0.015625f) {
            // Subnormal range [0, 2^-6): step is 2^-9, Math.rint rounds half-to-even (returns 0..8).
            return (int) Math.rint(value * 512.0f);
        }
        final int bits = Float.floatToRawIntBits(value);
        final int rounded = bits + 0x7FFFF + ((bits >>> 20) & 1);
        final int code = (rounded >>> 20) - 960;
        return code > 126 ? 126 : code;
    }

    private static boolean isDenseRowMajor2D(INDArray arr) {
        if (arr == null || arr.rank() != 2 || arr.isView() || arr.ordering() != 'c') {
            return false;
        }
        long[] stride = arr.stride();
        return stride != null && stride.length == 2
                && stride[1] == 1L
                && stride[0] == arr.size(1);
    }

    private static boolean isCudaBackend() {
        try {
            String backend = Nd4j.getBackend().getClass().getSimpleName();
            return backend != null && backend.toLowerCase().contains("cuda")
                    || backend != null && backend.toLowerCase().contains("cublas");
        } catch (Throwable t) {
            return false;
        }
    }
}
