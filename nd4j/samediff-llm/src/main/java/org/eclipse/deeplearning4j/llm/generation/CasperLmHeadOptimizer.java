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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.shape.Permute;
import org.nd4j.linalg.api.ops.impl.shape.Transpose;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CasperLmHead;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Load-time CASPEeR (Calibrated Adaptive Screening with Per-token Error Estimation and Rescoring)
 * LM-head optimizer.
 *
 * <p>Rewrites a large-vocabulary target {@code lm_head} ({@link Mmul} over dense {@code BF16/HALF/FLOAT}
 * or {@link GgmlQMatMul} over any GGML-quantized weight) into {@link CasperLmHead}: a 2-bit
 * Lloyd-Max pre-screening copy with per-row shrinkage rescue ({@code raise = whole2 / kept}) followed
 * by sparse exact rescoring of the top-{@code capacity} candidates against the original untouched weight.</p>
 *
 * <p>Controlled via {@code -Dnd4j.lmHead.casper=true|force|false} (off by default),
 * {@code -Dnd4j.lmHead.casperCapacity=2048}, {@code -Dnd4j.lmHead.casperGroupSize=64|128},
 * and {@code -Dnd4j.lmHead.casperMaxRows=32}.</p>
 */
@Slf4j
final class CasperLmHeadOptimizer {

    static final String CASPER_SYS_PROP = "nd4j.lmHead.casper";
    static final String CASPER_CAPACITY_PROP = "nd4j.lmHead.casperCapacity";
    static final String CASPER_GROUP_SIZE_PROP = "nd4j.lmHead.casperGroupSize";
    static final String CASPER_MAX_ROWS_PROP = "nd4j.lmHead.casperMaxRows";

    static final String PACKED_2BIT_VAR = "target.casper_lm_head.packed2bit";
    static final String GROUP_META_VAR = "target.casper_lm_head.group_meta";

    private static final int MIN_AUTO_VOCAB = 32768;
    private static final int GGML_DEQUANT_CHUNK_ROWS = 64;

    private CasperLmHeadOptimizer() {
    }

    static final class Quantized2BitScreen {
        final INDArray packed2Bit; // 1D INT8 [V * (K / 4)]
        final INDArray groupMeta;  // [V, K / groupSize, 2] FLOAT (scale*raise, zero*raise)

        Quantized2BitScreen(INDArray packed2Bit, INDArray groupMeta) {
            this.packed2Bit = packed2Bit;
            this.groupMeta = groupMeta;
        }
    }

    static boolean maybeOptimize(SameDiff decoder, String logitsVarName) {
        if (decoder == null || logitsVarName == null) {
            return false;
        }
        String prop = System.getProperty(CASPER_SYS_PROP);
        if (prop == null || prop.trim().isEmpty()) {
            return false;
        }
        String norm = prop.trim().toLowerCase();
        boolean force;
        if ("force".equals(norm)) {
            force = true;
        } else if ("true".equals(norm) || "1".equals(norm) || "on".equals(norm)) {
            force = false;
        } else {
            if (!"false".equals(norm) && !"0".equals(norm) && !"off".equals(norm)) {
                log.warn("[CASPER-LMHEAD] Ignoring unrecognized {}={}", CASPER_SYS_PROP, prop);
            }
            return false;
        }
        int capacity = parseIntProp(CASPER_CAPACITY_PROP, CasperLmHead.DEFAULT_CAPACITY);
        int groupSize = parseIntProp(CASPER_GROUP_SIZE_PROP, CasperLmHead.DEFAULT_GROUP_SIZE);
        int maxScreenRows = parseIntProp(CASPER_MAX_ROWS_PROP, CasperLmHead.DEFAULT_MAX_SCREEN_ROWS);
        return optimize(decoder, logitsVarName, force, groupSize, capacity, maxScreenRows);
    }

    static boolean optimize(SameDiff decoder, String logitsVarName, boolean force,
                            int groupSize, int capacity, int maxScreenRows) {
        if (decoder == null || logitsVarName == null || !decoder.hasVariable(logitsVarName)) {
            return false;
        }
        if (groupSize != 64 && groupSize != 128) {
            log.warn("[CASPER-LMHEAD] Unsupported groupSize={} (expected 64 or 128)", groupSize);
            return false;
        }
        if (capacity < 1 || capacity > 8192) {
            log.warn("[CASPER-LMHEAD] Invalid capacity={} (expected 1..8192)", capacity);
            return false;
        }
        Variable targetVar = decoder.getVariables().get(logitsVarName);
        if (targetVar == null || targetVar.getOutputOfOp() == null) {
            return false;
        }
        String producerOpName = targetVar.getOutputOfOp();
        SameDiffOp producerSdOp = decoder.getOps().get(producerOpName);
        if (producerSdOp == null) {
            return false;
        }
        if (producerSdOp.getOp() instanceof CasperLmHead) {
            return true;
        }
        List<String> inputs = producerSdOp.getInputsToOp();
        if (inputs == null || inputs.size() < 2) {
            return false;
        }

        String xName = inputs.get(0);
        String exactWeightVarName;
        INDArray exactWeightArr;
        int exactQuantType;
        long vocabSize;
        long hiddenDim;
        DataType outDtype;

        if (producerSdOp.getOp() instanceof GgmlQMatMul) {
            GgmlQMatMul qmm = (GgmlQMatMul) producerSdOp.getOp();
            if (qmm.numIArguments() < 4) {
                return false;
            }
            exactQuantType = qmm.getIArgument(0).intValue();
            vocabSize = qmm.getIArgument(1);
            hiddenDim = qmm.getIArgument(2);
            outDtype = decodeOutputDtype(qmm.getIArgument(3).intValue());
            exactWeightVarName = inputs.get(1);
            exactWeightArr = decoder.getArrForVarName(exactWeightVarName);
            if (exactWeightArr == null) {
                return false;
            }
        } else if (producerSdOp.getOp() instanceof Mmul) {
            Mmul mmulOp = (Mmul) producerSdOp.getOp();
            boolean transposeB = mmulOp.numIArguments() > 1 && mmulOp.getIArgument(1) > 0;
            String weightInputName = inputs.get(1);
            DenseWeightRef wRef = resolveDenseWeight(decoder, weightInputName, transposeB);
            if (wRef == null || wRef.array == null || wRef.array.rank() != 2) {
                return false;
            }
            DataType wDt = wRef.array.dataType();
            if (wDt != DataType.BFLOAT16 && wDt != DataType.HALF && wDt != DataType.FLOAT) {
                return false;
            }
            exactQuantType = CasperLmHead.EXACT_DENSE;
            exactWeightVarName = wRef.varName;
            exactWeightArr = wRef.array;
            vocabSize = exactWeightArr.size(0);
            hiddenDim = exactWeightArr.size(1);
            SDVariable xVar = decoder.getVariable(xName);
            SDVariable outVar = decoder.getVariable(logitsVarName);
            outDtype = outVar != null && outVar.dataType() != null && outVar.dataType().isFPType()
                    ? outVar.dataType()
                    : (xVar != null && xVar.dataType() != null && xVar.dataType().isFPType()
                    ? xVar.dataType() : DataType.FLOAT);
        } else {
            return false;
        }

        if (!force && vocabSize < MIN_AUTO_VOCAB) {
            return false;
        }
        if (vocabSize <= capacity || hiddenDim <= 0 || (hiddenDim % groupSize) != 0) {
            return false;
        }

        long t0 = System.nanoTime();
        Quantized2BitScreen screen;
        try {
            if (exactQuantType < 0) {
                screen = quantizeDenseToCasper2Bit(exactWeightArr, groupSize, null);
            } else {
                screen = quantizeGgmlToCasper2Bit(exactWeightArr, exactQuantType, vocabSize, hiddenDim, groupSize, null);
            }
        } catch (Throwable t) {
            log.warn("[CASPER-LMHEAD] Failed to build 2-bit screen for {} [{}x{}]: {}",
                    logitsVarName, vocabSize, hiddenDim, t.getMessage());
            return false;
        }

        installCasperOp(decoder, producerOpName, producerSdOp, inputs, xName, exactWeightVarName,
                screen.packed2Bit, screen.groupMeta, exactQuantType, vocabSize, hiddenDim,
                groupSize, capacity, outDtype, maxScreenRows);

        boolean sharedLast = !"lm_logits_last".equals(logitsVarName)
                && maybeShareSecondaryHead(decoder, "lm_logits_last", exactWeightVarName, exactQuantType,
                screen.packed2Bit, screen.groupMeta, vocabSize, hiddenDim, groupSize, capacity, maxScreenRows);

        long elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
        long screenMb = (screen.packed2Bit.length() + screen.groupMeta.length() * 4L) / (1024L * 1024L);
        log.info("[CASPER-LMHEAD] Rewrote {} [{}x{}] (exactQuant={}, groupSize={}, capacity={}, maxRows={}, sharedLast={}) -> 2-bit screen ({} MB) in {} ms",
                logitsVarName, vocabSize, hiddenDim, exactQuantType, groupSize, capacity, maxScreenRows,
                sharedLast, screenMb, elapsedMs);
        return true;
    }

    private static boolean maybeShareSecondaryHead(SameDiff decoder, String secondaryVarName,
                                                   String expectedExactWeightVar, int exactQuantType,
                                                   INDArray packed2Bit, INDArray groupMeta,
                                                   long vocabSize, long hiddenDim, int groupSize,
                                                   int capacity, int maxScreenRows) {
        if (!decoder.hasVariable(secondaryVarName)) {
            return false;
        }
        Variable secVar = decoder.getVariables().get(secondaryVarName);
        if (secVar == null || secVar.getOutputOfOp() == null) {
            return false;
        }
        String opName = secVar.getOutputOfOp();
        SameDiffOp sdOp = decoder.getOps().get(opName);
        if (sdOp == null || sdOp.getOp() instanceof CasperLmHead) {
            return false;
        }
        List<String> inputs = sdOp.getInputsToOp();
        if (inputs == null || inputs.size() < 2) {
            return false;
        }
        String xName = inputs.get(0);
        DataType outDtype;
        if (exactQuantType >= 0) {
            if (!(sdOp.getOp() instanceof GgmlQMatMul)) return false;
            if (!expectedExactWeightVar.equals(inputs.get(1))) return false;
            GgmlQMatMul qmm = (GgmlQMatMul) sdOp.getOp();
            if (qmm.numIArguments() < 4 || qmm.getIArgument(0).intValue() != exactQuantType) return false;
            outDtype = decodeOutputDtype(qmm.getIArgument(3).intValue());
        } else {
            if (!(sdOp.getOp() instanceof Mmul)) return false;
            Mmul secMmul = (Mmul) sdOp.getOp();
            boolean secTransB = secMmul.numIArguments() > 1 && secMmul.getIArgument(1) > 0;
            DenseWeightRef ref = resolveDenseWeight(decoder, inputs.get(1), secTransB);
            if (ref == null || !expectedExactWeightVar.equals(ref.varName)) return false;
            SDVariable v = decoder.getVariable(secondaryVarName);
            outDtype = v != null && v.dataType() != null && v.dataType().isFPType()
                    ? v.dataType() : DataType.FLOAT;
        }
        installCasperOp(decoder, opName, sdOp, inputs, xName, expectedExactWeightVar,
                packed2Bit, groupMeta, exactQuantType, vocabSize, hiddenDim,
                groupSize, capacity, outDtype, maxScreenRows);
        return true;
    }

    private static void installCasperOp(SameDiff decoder, String producerOpName, SameDiffOp producerSdOp,
                                        List<String> oldInputs, String xName, String exactWeightVarName,
                                        INDArray packed2Bit, INDArray groupMeta,
                                        int exactQuantType, long vocabSize, long hiddenDim,
                                        int groupSize, int capacity, DataType outDtype, int maxScreenRows) {
        if (!decoder.hasVariable(PACKED_2BIT_VAR)) {
            decoder.constant(PACKED_2BIT_VAR, packed2Bit);
        } else if (decoder.getArrForVarName(PACKED_2BIT_VAR) != packed2Bit) {
            decoder.associateArrayWithVariable(packed2Bit, PACKED_2BIT_VAR);
        }
        if (!decoder.hasVariable(GROUP_META_VAR)) {
            decoder.constant(GROUP_META_VAR, groupMeta);
        } else if (decoder.getArrForVarName(GROUP_META_VAR) != groupMeta) {
            decoder.associateArrayWithVariable(groupMeta, GROUP_META_VAR);
        }

        CasperLmHead op = new CasperLmHead();
        op.setOwnName(producerOpName);
        op.setSameDiff(decoder);
        op.addIArgument(exactQuantType, vocabSize, hiddenDim, groupSize, capacity,
                GGMLDequantize.outputCode(outDtype), maxScreenRows);
        op.addTArgument(0.0);

        for (int i = 1; i < oldInputs.size(); i++) {
            String prev = oldInputs.get(i);
            Variable prevVar = decoder.getVariables().get(prev);
            if (prevVar != null && prevVar.getInputsForOp() != null) {
                prevVar.getInputsForOp().remove(producerOpName);
            }
        }
        List<String> newInputs = new ArrayList<>(Arrays.asList(xName, exactWeightVarName, PACKED_2BIT_VAR, GROUP_META_VAR));
        producerSdOp.setOp(op);
        producerSdOp.setInputsToOp(newInputs);
        for (String name : Arrays.asList(exactWeightVarName, PACKED_2BIT_VAR, GROUP_META_VAR)) {
            Variable v = decoder.getVariables().get(name);
            if (v != null) {
                if (v.getInputsForOp() == null) {
                    v.setInputsForOp(new ArrayList<>());
                }
                if (!v.getInputsForOp().contains(producerOpName)) {
                    v.getInputsForOp().add(producerOpName);
                }
            }
        }
        decoder.invalidateAllPlanCaches();
    }

    /**
     * Builds CASPEeR 2-bit Lloyd-Max screening tables with per-row shrinkage rescue
     * ({@code raise = whole2 / kept}) from a dense C-order {@code [V, K]} weight matrix.
     */
    static Quantized2BitScreen quantizeDenseToCasper2Bit(INDArray weight, int groupSize, float[] channelEnergy) {
        if (weight == null || weight.rank() != 2) {
            throw new IllegalArgumentException("Expected rank-2 weight [V, K]");
        }
        final int rows = (int) weight.size(0);
        final int cols = (int) weight.size(1);
        if (rows <= 0 || cols <= 0 || (groupSize != 64 && groupSize != 128) || (cols % groupSize) != 0) {
            throw new IllegalArgumentException("Invalid CASPEeR geometry rows=" + rows + " cols=" + cols + " groupSize=" + groupSize);
        }
        final DataType dt = weight.dataType();
        if (dt != DataType.FLOAT && dt != DataType.HALF && dt != DataType.BFLOAT16) {
            throw new IllegalArgumentException("Unsupported dense weight dtype for CASPEeR: " + dt);
        }
        final float[] energy = normalizeEnergy(cols, channelEnergy);
        final int numGroups = cols / groupSize;
        final int rowPackedBytes = cols / 4;

        INDArray contig = (weight.ordering() == 'c' && weight.elementWiseStride() == 1 && !weight.isView())
                ? weight : weight.dup('c');
        boolean ownContig = contig != weight;
        try {
            Nd4j.getAffinityManager().ensureLocation(contig, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
            INDArray packed2Bit = Nd4j.createUninitialized(DataType.INT8, (long) rows * rowPackedBytes);
            INDArray groupMeta = Nd4j.createUninitialized(DataType.FLOAT, rows, numGroups, 2);

            final BytePointer outPacked = new BytePointer(packed2Bit.data().addressPointer());
            final FloatPointer outMeta = new FloatPointer(groupMeta.data().addressPointer());
            final FloatPointer srcFloat = dt == DataType.FLOAT ? new FloatPointer(contig.data().addressPointer()) : null;
            final ShortPointer srcShort = (dt == DataType.HALF || dt == DataType.BFLOAT16)
                    ? new ShortPointer(contig.data().addressPointer()) : null;

            int numThreads = Math.min(Math.max(1, Runtime.getRuntime().availableProcessors()), Math.min(12, rows));
            if (numThreads <= 1 || rows < 256) {
                quantizeRowRangeDense(dt, srcFloat, srcShort, outPacked, outMeta,
                        0, rows, cols, groupSize, numGroups, rowPackedBytes, energy);
            } else {
                ExecutorService pool = Executors.newFixedThreadPool(numThreads);
                try {
                    List<Callable<Void>> tasks = new ArrayList<>(numThreads);
                    for (int t = 0; t < numThreads; t++) {
                        final int begin = (int) ((long) rows * t / numThreads);
                        final int end = (int) ((long) rows * (t + 1) / numThreads);
                        tasks.add(() -> {
                            // Each worker needs independent Pointer instances because .position(...) mutates the Pointer!
                            FloatPointer tSrcFloat = srcFloat != null ? new FloatPointer(srcFloat) : null;
                            ShortPointer tSrcShort = srcShort != null ? new ShortPointer(srcShort) : null;
                            BytePointer tOutPacked = new BytePointer(outPacked);
                            FloatPointer tOutMeta = new FloatPointer(outMeta);
                            quantizeRowRangeDense(dt, tSrcFloat, tSrcShort, tOutPacked, tOutMeta,
                                    begin, end, cols, groupSize, numGroups, rowPackedBytes, energy);
                            return null;
                        });
                    }
                    for (Future<Void> f : pool.invokeAll(tasks)) {
                        f.get();
                    }
                } catch (Exception e) {
                    throw new RuntimeException("CASPEeR parallel 2-bit quantization failed", e);
                } finally {
                    pool.shutdownNow();
                }
            }
            Nd4j.getAffinityManager().tagLocation(packed2Bit, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
            Nd4j.getAffinityManager().tagLocation(groupMeta, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
            INDArray groupMetaHalf = groupMeta.castTo(DataType.HALF);
            groupMeta.close();
            return new Quantized2BitScreen(packed2Bit, groupMetaHalf);
        } finally {
            if (ownContig) {
                contig.close();
            }
        }
    }

    /**
     * Streams chunks of a GGML-packed 1D {@code INT8} weight through {@link GGMLDequantize} and builds
     * the CASPEeR 2-bit Lloyd-Max screening tables without materializing the full FP32 matrix.
     */
    static Quantized2BitScreen quantizeGgmlToCasper2Bit(INDArray packedWeight, int quantType,
                                                        long rowsL, long colsL, int groupSize,
                                                        float[] channelEnergy) {
        final int rows = (int) rowsL;
        final int cols = (int) colsL;
        if (rows <= 0 || cols <= 0 || (groupSize != 64 && groupSize != 128) || (cols % groupSize) != 0) {
            throw new IllegalArgumentException("Invalid CASPEeR GGML geometry rows=" + rows + " cols=" + cols);
        }
        final int elemPerBlock = GgmlQMatMul.elemsPerBlock(quantType);
        final int bytesPerBlock = GgmlQMatMul.bytesPerBlock(quantType);
        final long rowBytes = (colsL / elemPerBlock) * bytesPerBlock;
        final float[] energy = normalizeEnergy(cols, channelEnergy);
        final int numGroups = cols / groupSize;
        final int rowPackedBytes = cols / 4;

        INDArray packed2Bit = Nd4j.createUninitialized(DataType.INT8, (long) rows * rowPackedBytes);
        INDArray groupMeta = Nd4j.createUninitialized(DataType.FLOAT, rows, numGroups, 2);
        final BytePointer outPacked = new BytePointer(packed2Bit.data().addressPointer());
        final FloatPointer outMeta = new FloatPointer(groupMeta.data().addressPointer());

        float[] rowBuf = new float[cols];
        byte[] packedRowBuf = new byte[rowPackedBytes];
        float[] metaRowBuf = new float[numGroups * 2];

        for (int r0 = 0; r0 < rows; r0 += GGML_DEQUANT_CHUNK_ROWS) {
            int chunkRows = Math.min(GGML_DEQUANT_CHUNK_ROWS, rows - r0);
            long byteStart = r0 * rowBytes;
            long byteEnd = byteStart + chunkRows * rowBytes;
            INDArray slice = packedWeight.get(NDArrayIndex.interval(byteStart, byteEnd));
            INDArray dequant = null;
            try {
                dequant = Nd4j.exec(new GGMLDequantize(slice, quantType, DataType.FLOAT, new long[]{chunkRows, cols}))[0];
                Nd4j.getAffinityManager().ensureLocation(dequant, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
                FloatPointer fp = new FloatPointer(dequant.data().addressPointer());
                for (int r = 0; r < chunkRows; r++) {
                    fp.position((long) r * cols).get(rowBuf, 0, cols);
                    quantizeSingleRow(rowBuf, energy, cols, groupSize, numGroups, packedRowBuf, metaRowBuf);
                    outPacked.position((long) (r0 + r) * rowPackedBytes).put(packedRowBuf, 0, rowPackedBytes);
                    outMeta.position((long) (r0 + r) * numGroups * 2L).put(metaRowBuf, 0, numGroups * 2);
                }
            } finally {
                if (dequant != null) dequant.close();
                slice.close();
            }
        }
        Nd4j.getAffinityManager().tagLocation(packed2Bit, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
        Nd4j.getAffinityManager().tagLocation(groupMeta, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
        INDArray groupMetaHalf = groupMeta.castTo(DataType.HALF);
        groupMeta.close();
        return new Quantized2BitScreen(packed2Bit, groupMetaHalf);
    }

    private static void quantizeRowRangeDense(DataType dt, FloatPointer srcFloat, ShortPointer srcShort,
                                              BytePointer outPacked, FloatPointer outMeta,
                                              int begin, int end, int cols, int groupSize,
                                              int numGroups, int rowPackedBytes, float[] energy) {
        float[] rowBuf = new float[cols];
        short[] shortBuf = dt != DataType.FLOAT ? new short[cols] : null;
        byte[] packedRowBuf = new byte[rowPackedBytes];
        float[] metaRowBuf = new float[numGroups * 2];

        for (int row = begin; row < end; row++) {
            long srcOff = (long) row * cols;
            if (dt == DataType.FLOAT) {
                srcFloat.position(srcOff).get(rowBuf, 0, cols);
            } else if (dt == DataType.BFLOAT16) {
                srcShort.position(srcOff).get(shortBuf, 0, cols);
                for (int i = 0; i < cols; i++) {
                    rowBuf[i] = Float.intBitsToFloat((shortBuf[i] & 0xFFFF) << 16);
                }
            } else {
                srcShort.position(srcOff).get(shortBuf, 0, cols);
                for (int i = 0; i < cols; i++) {
                    rowBuf[i] = halfBitsToFloat(shortBuf[i] & 0xFFFF);
                }
            }
            quantizeSingleRow(rowBuf, energy, cols, groupSize, numGroups, packedRowBuf, metaRowBuf);
            outPacked.position((long) row * rowPackedBytes).put(packedRowBuf, 0, rowPackedBytes);
            outMeta.position((long) row * numGroups * 2L).put(metaRowBuf, 0, numGroups * 2);
        }
    }

    /**
     * Exact CASPEeR 3-pass energy-weighted Lloyd-Max 2-bit quantization + per-row shrinkage rescue
     * ({@code raise = whole2 / kept}), matching {@code Plouf/runtime/ops/HeadScreen.cpp:74-129}.
     */
    static void quantizeSingleRow(float[] w, float[] energy, int cols, int groupSize, int numGroups,
                                  byte[] packedOut, float[] metaOut) {
        double[] steps = new double[numGroups];
        double[] floors = new double[numGroups];
        int[] q = new int[groupSize];
        double kept = 0.0;
        double whole2 = 0.0;

        for (int u = 0; u < numGroups; u++) {
            int base = u * groupSize;
            double total = 0.0;
            double mean = 0.0;
            for (int i = 0; i < groupSize; i++) {
                double e = energy[base + i];
                total += e;
                mean += e * w[base + i];
            }
            mean = total > 0.0 ? mean / total : 0.0;
            double square = 0.0;
            for (int i = 0; i < groupSize; i++) {
                double d = w[base + i] - mean;
                square += energy[base + i] * d * d;
            }
            double s = total > 0.0 ? 0.996 * Math.sqrt(square / total) : 0.0;
            double z = mean - 1.5 * s;

            // 3 passes of Lloyd-Max alternating least squares
            for (int pass = 0; pass < 3 && s > 0.0; pass++) {
                double qm = 0.0;
                for (int i = 0; i < groupSize; i++) {
                    int code = (int) Math.rint((w[base + i] - z) / s);
                    if (code < 0) code = 0;
                    else if (code > 3) code = 3;
                    q[i] = code;
                    qm += energy[base + i] * code;
                }
                qm /= total;
                double qq = 0.0;
                double qa = 0.0;
                for (int i = 0; i < groupSize; i++) {
                    double dq = q[i] - qm;
                    double e = energy[base + i];
                    qq += e * dq * dq;
                    qa += e * dq * (w[base + i] - mean);
                }
                if (qq <= 0.0) break;
                s = qa / qq;
                z = mean - s * qm;
            }

            // Final assignment + shrinkage accumulation + 4x 2-bit byte packing
            int packBase = u * (groupSize / 4);
            for (int i = 0; i < groupSize; i++) {
                int code = s > 0.0 ? (int) Math.rint((w[base + i] - z) / s) : 0;
                if (code < 0) code = 0;
                else if (code > 3) code = 3;
                q[i] = code;
                double v = z + s * code;
                double e = energy[base + i];
                double wi = w[base + i];
                kept += e * v * wi;
                whole2 += e * wi * wi;
            }
            for (int bi = 0; bi < groupSize / 4; bi++) {
                int idx = bi * 4;
                int b = (q[idx] & 3)
                        | ((q[idx + 1] & 3) << 2)
                        | ((q[idx + 2] & 3) << 4)
                        | ((q[idx + 3] & 3) << 6);
                packedOut[packBase + bi] = (byte) b;
            }
            steps[u] = s;
            floors[u] = z;
        }

        double raise = kept > 0.0 ? (whole2 / kept) : 1.0;
        for (int u = 0; u < numGroups; u++) {
            metaOut[u * 2] = (float) (steps[u] * raise);
            metaOut[u * 2 + 1] = (float) (floors[u] * raise);
        }
    }

    private static float[] normalizeEnergy(int cols, float[] channelEnergy) {
        if (channelEnergy != null && channelEnergy.length == cols) {
            return channelEnergy;
        }
        float[] ones = new float[cols];
        Arrays.fill(ones, 1.0f);
        return ones;
    }

    private static final class DenseWeightRef {
        final String varName;
        final INDArray array;

        DenseWeightRef(String varName, INDArray array) {
            this.varName = varName;
            this.array = array;
        }
    }

    private static DenseWeightRef resolveDenseWeight(SameDiff decoder, String varName, boolean transposeB) {
        if (transposeB) {
            INDArray direct = decoder.getArrForVarName(varName);
            if (direct != null && direct.rank() == 2) {
                return new DenseWeightRef(varName, direct);
            }
        }
        Variable v = decoder.getVariables().get(varName);
        if (v == null || v.getOutputOfOp() == null) {
            return null;
        }
        SameDiffOp op = decoder.getOps().get(v.getOutputOfOp());
        if (op == null) {
            return null;
        }
        if (op.getOp() instanceof Permute || op.getOp() instanceof Transpose) {
            List<String> ins = op.getInputsToOp();
            if (ins != null && !ins.isEmpty()) {
                String origName = ins.get(0);
                INDArray arr = decoder.getArrForVarName(origName);
                if (arr != null && arr.rank() == 2) {
                    return new DenseWeightRef(origName, arr);
                }
            }
        }
        return null;
    }

    private static DataType decodeOutputDtype(int code) {
        switch (code) {
            case 0: return DataType.FLOAT;
            case 1: return DataType.HALF;
            case 2: return DataType.BFLOAT16;
            case 3: return DataType.DOUBLE;
            default: return DataType.FLOAT;
        }
    }

    private static int parseIntProp(String key, int defaultVal) {
        String s = System.getProperty(key);
        if (s == null || s.trim().isEmpty()) {
            return defaultVal;
        }
        try {
            return Integer.parseInt(s.trim());
        } catch (NumberFormatException e) {
            log.warn("[CASPER-LMHEAD] Ignoring invalid integer {}={}", key, s);
            return defaultVal;
        }
    }

    private static float halfBitsToFloat(int h) {
        int s = (h >> 15) & 1;
        int e = (h >> 10) & 0x1F;
        int m = h & 0x3FF;
        int bits;
        if (e == 0) {
            if (m == 0) {
                bits = s << 31;
            } else {
                int exp = -14;
                while ((m & 0x400) == 0) {
                    m <<= 1;
                    exp--;
                }
                m &= 0x3FF;
                bits = (s << 31) | ((exp + 127) << 23) | (m << 13);
            }
        } else if (e == 31) {
            bits = (s << 31) | (0xFF << 23) | (m << 13);
        } else {
            bits = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
        }
        return Float.intBitsToFloat(bits);
    }
}
