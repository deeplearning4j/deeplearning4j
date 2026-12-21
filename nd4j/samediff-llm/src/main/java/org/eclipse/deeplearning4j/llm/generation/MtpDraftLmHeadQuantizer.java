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
    static final long DEFAULT_MIN_WEIGHT_BYTES = 256L * 1024L * 1024L;
    static final long MIN_FREE_VRAM_HEADROOM_BYTES = 2L * 1024L * 1024L * 1024L;

    static final String NVFP4_WEIGHT_VAR = "mtp.draft_nvfp4_lm_head.weight";
    static final String NVFP4_BLOCK_SCALE_VAR = "mtp.draft_nvfp4_lm_head.block_scale";
    static final String NVFP4_GLOBAL_SCALE_VAR = "mtp.draft_nvfp4_lm_head.global_scale";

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
     * Quantize the bundled MTP predictor's FP8 {@code lm_head} to ModelOpt NVFP4 and rewire only
     * {@code mtpLogitsVarName} in-place, leaving the target {@code logits} branch untouched.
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

        Variable mtpLogitsVar = decoder.getVariables().get(mtpLogitsVarName);
        if (mtpLogitsVar == null) {
            return false;
        }
        String producerOpName = mtpLogitsVar.getOutputOfOp();
        if (producerOpName == null) {
            return false;
        }
        SameDiffOp producerSdOp = decoder.getOps().get(producerOpName);
        if (producerSdOp == null) {
            return false;
        }
        DifferentialFunction df = producerSdOp.getOp();
        if (!(df instanceof ModelOptFp8Linear)) {
            return false;
        }
        List<String> inputs = producerSdOp.getInputsToOp();
        List<String> outputs = producerSdOp.getOutputsOfOp();
        if (inputs == null || (inputs.size() != 3 && inputs.size() != 4)
                || outputs == null || outputs.size() != 1 || !mtpLogitsVarName.equals(outputs.get(0))) {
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
        long fp8Bytes = rows * cols;
        if (!force && fp8Bytes < DEFAULT_MIN_WEIGHT_BYTES) {
            return false;
        }

        long nvfp4Bytes = (rows * (cols / 2L)) + (rows * (cols / BLOCK));
        if (!force && isCudaBackend()) {
            long freeMem = GenerationRuntimeBudget.detectPostLoadAvailableMemoryBytes();
            if (freeMem > 0 && freeMem < nvfp4Bytes + MIN_FREE_VRAM_HEADROOM_BYTES) {
                log.info("[MTP-NVFP4-LMHEAD] Skipping draft lm_head NVFP4 quantization: need {} MB + 2048 MB headroom, avail {} MB",
                        nvfp4Bytes / (1024L * 1024L), freeMem / (1024L * 1024L));
                return false;
            }
        }

        long t0 = System.nanoTime();
        QuantizedResult q;
        try {
            q = quantizeFp8WeightOnly(wArr, scaleArr);
        } catch (Throwable t) {
            log.warn("[MTP-NVFP4-LMHEAD] Failed to quantize MTP draft lm_head [{}x{}] to NVFP4; keeping FP8: {}",
                    rows, cols, t.getMessage());
            return false;
        }

        ModelOptFp8Linear fp8Op = (ModelOptFp8Linear) df;
        boolean floatOutput = fp8Op.numIArguments() >= 1 && fp8Op.getIArgument(0) == 1L;

        SDVariable packedVar = decoder.constant(NVFP4_WEIGHT_VAR, q.packed);
        SDVariable blockScaleVar = decoder.constant(NVFP4_BLOCK_SCALE_VAR, q.blockScales);
        SDVariable globalScaleVar = decoder.constant(NVFP4_GLOBAL_SCALE_VAR, q.globalScale);

        ModelOptNvfp4Linear nvfp4Op = new ModelOptNvfp4Linear();
        nvfp4Op.setSameDiff(decoder);
        nvfp4Op.setOwnName(producerOpName);
        nvfp4Op.addIArgument(floatOutput ? 1L : 0L);
        if (fp8Op.numDArguments() > 0) {
            for (DataType dt : fp8Op.dArgs()) {
                nvfp4Op.addDArgument(dt);
            }
        }

        // Detach producerOpName from the old FP8 weight/scale inputs (target logits retains its own consumer edge).
        for (int i = 1; i < inputs.size(); i++) {
            Variable oldVar = decoder.getVariables().get(inputs.get(i));
            if (oldVar != null && oldVar.getInputsForOp() != null) {
                oldVar.getInputsForOp().remove(producerOpName);
            }
        }

        // Attach producerOpName to the 3 new NVFP4 constants and swap the op in place.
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
        long elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
        log.info("[MTP-NVFP4-LMHEAD] Quantized bundled MTP draft lm_head [{}x{}] FP8 ({} MB) -> NVFP4 ({} MB) in {} ms "
                        + "(target verify stays exact FP8)",
                rows, cols,
                fp8Bytes / (1024L * 1024L),
                nvfp4Bytes / (1024L * 1024L),
                elapsedMs);
        return true;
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
