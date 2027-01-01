/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.ggml.quantization;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies exact parity of GGML-packed {@link MoeIndexedFfn} Tensor Core grouped prefill
 * ({@code moeGroupedUpExtPrefillTcKernelT} &amp; {@code moeGroupedDownExtPrefillTcKernelT},
 * two-stage {@code cp.async} double-buffered SMEM pipeline from llama.cpp PR #34310)
 * against exact FP32 reference across all {@code validT} tile branches:
 * <ul>
 *   <li>{@code validT <= 16} ({@code halfM})</li>
 *   <li>{@code 17 <= validT <= 32} (single full-M tile)</li>
 *   <li>{@code 33 <= validT <= 64} (2-subtile pipelined {@code sA[0]}/{@code sA[1]} + SwiGLU reuse)</li>
 *   <li>{@code 65 <= validT <= 96} (3-subtile pipeline, {@code has3=false})</li>
 *   <li>{@code 97 <= validT <= 128} (4-subtile pipeline, {@code has3=true})</li>
 * </ul>
 * Covers {@code Q4_K} (8), {@code Q8_0} (4), and {@code IQ4_XS} (19), both SwiGLU and SiLU,
 * both {@code BFLOAT16} ({@code cp.async} 16B activation loads) and {@code HALF}, plus an
 * RTX 4090 throughput measurement.
 */
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class CudaMoeCpAsyncPrefillParityTest {

    private static final int QUANT_Q8_0 = 4;
    private static final int QUANT_Q4_K = 8;
    private static final int QUANT_IQ4_XS = 19;

    private static short floatToHalf(float f) {
        int bits = Float.floatToIntBits(f);
        int sign = (bits >>> 16) & 0x8000;
        int exp = ((bits >>> 23) & 0xFF) - 127 + 15;
        int mant = (bits >>> 13) & 0x03FF;
        if (exp <= 0) return (short) sign;
        if (exp >= 31) return (short) (sign | 0x7C00);
        return (short) (sign | (exp << 10) | mant);
    }

    private static int blockBytes(int quantType) {
        if (quantType == QUANT_Q8_0) return 34;
        if (quantType == QUANT_Q4_K) return 144;
        if (quantType == QUANT_IQ4_XS) return 136;
        throw new IllegalArgumentException("Unsupported quantType: " + quantType);
    }

    private static int blockElems(int quantType) {
        return quantType == QUANT_Q8_0 ? 32 : 256;
    }

    private static byte[] buildRandomExpertBank(int numExperts, int rows, int cols, int quantType, Random rng) {
        int epb = blockElems(quantType);
        int bpb = blockBytes(quantType);
        int blocksPerRow = cols / epb;
        int rowBytes = blocksPerRow * bpb;
        byte[] out = new byte[numExperts * rows * rowBytes];
        for (int e = 0; e < numExperts; e++) {
            for (int r = 0; r < rows; r++) {
                for (int b = 0; b < blocksPerRow; b++) {
                    int off = ((e * rows + r) * blocksPerRow + b) * bpb;
                    if (quantType == QUANT_Q8_0) {
                        short d = floatToHalf(0.002f + rng.nextFloat() * 0.004f);
                        out[off] = (byte) (d & 0xFF);
                        out[off + 1] = (byte) ((d >>> 8) & 0xFF);
                        for (int j = 2; j < 34; j++) {
                            out[off + j] = (byte) (rng.nextInt(121) - 60);
                        }
                    } else if (quantType == QUANT_Q4_K) {
                        short d = floatToHalf(0.001f + rng.nextFloat() * 0.002f);
                        short dmin = floatToHalf(0.0005f + rng.nextFloat() * 0.001f);
                        out[off] = (byte) (d & 0xFF);
                        out[off + 1] = (byte) ((d >>> 8) & 0xFF);
                        out[off + 2] = (byte) (dmin & 0xFF);
                        out[off + 3] = (byte) ((dmin >>> 8) & 0xFF);
                        for (int j = 4; j < 16; j++) {
                            out[off + j] = (byte) (rng.nextInt(64) & 0x3F);
                        }
                        for (int j = 16; j < 144; j++) {
                            out[off + j] = (byte) rng.nextInt(256);
                        }
                    } else {
                        short d = floatToHalf(0.001f + rng.nextFloat() * 0.002f);
                        out[off] = (byte) (d & 0xFF);
                        out[off + 1] = (byte) ((d >>> 8) & 0xFF);
                        for (int j = 2; j < 136; j++) {
                            out[off + j] = (byte) rng.nextInt(256);
                        }
                    }
                }
            }
        }
        return out;
    }

    private static float[] dequantBank(byte[] raw, int numExperts, int rows, int cols, int quantType) {
        INDArray flat = Nd4j.create(raw, new long[]{raw.length}, DataType.UINT8);
        INDArray deq = Nd4j.exec(new GGMLDequantize(flat, quantType, DataType.FLOAT,
                new long[]{numExperts * rows, cols}))[0];
        float[] res = deq.reshape(numExperts * rows * cols).toFloatVector();
        flat.close();
        deq.close();
        return res;
    }

    private static float silu(float x) {
        return (float) (x / (1.0 + Math.exp(-x)));
    }

    private static void verifyCase(int quantType, boolean swiGlu, DataType actType, int dIn, int hExp) {
        // Assign deterministic slot counts per expert to hit EVERY validT branch in one launch:
        // expert 0: 10 slots (halfM <= 16)
        // expert 1: 24 slots (17..32)
        // expert 2: 48 slots (33..64)
        // expert 3: 80 slots (65..96, has3=false)
        // expert 4: 112 slots (97..128, has3=true)
        // Total slots = 274 -> topK = 2, numTokens = 137 (>= 4 * 5 = 20, > prefill threshold)
        int[] expertTargets = {10, 24, 48, 80, 112};
        int numExperts = expertTargets.length;
        int totalSlots = 0;
        for (int c : expertTargets) totalSlots += c;
        int topK = 2;
        int numTokens = totalSlots / topK;

        Random rng = new Random(34310L + quantType * 101L + (swiGlu ? 17 : 0) + dIn);
        int epb = blockElems(quantType);
        int bpb = blockBytes(quantType);
        int upRowBytes = (dIn / epb) * bpb;
        int dnRowBytes = (hExp / epb) * bpb;

        byte[] wUpRaw = buildRandomExpertBank(numExperts, hExp, dIn, quantType, rng);
        byte[] wGateRaw = swiGlu ? buildRandomExpertBank(numExperts, hExp, dIn, quantType, rng) : null;
        byte[] wDnRaw = buildRandomExpertBank(numExperts, dIn, hExp, quantType, rng);

        INDArray wUp = Nd4j.create(wUpRaw, new long[]{numExperts, hExp, upRowBytes}, DataType.UINT8);
        INDArray wGate = swiGlu
                ? Nd4j.create(wGateRaw, new long[]{numExperts, hExp, upRowBytes}, DataType.UINT8)
                : null;
        INDArray wDn = Nd4j.create(wDnRaw, new long[]{numExperts, dIn, dnRowBytes}, DataType.UINT8);

        float[] xF32 = new float[numTokens * dIn];
        for (int i = 0; i < xF32.length; i++) {
            xF32[i] = (rng.nextFloat() - 0.5f) * 1.0f;
        }
        INDArray x = Nd4j.create(xF32, new long[]{numTokens, dIn}, DataType.FLOAT).castTo(actType);
        // Round-trip x through actType so Java reference matches the exact quantized input precision.
        float[] xRef = x.castTo(DataType.FLOAT).reshape(numTokens * dIn).toFloatVector();

        int[] idxData = new int[totalSlots];
        int cursor = 0;
        for (int e = 0; e < numExperts; e++) {
            for (int c = 0; c < expertTargets[e]; c++) {
                idxData[cursor++] = e;
            }
        }
        // Interleave slots across tokens so expert assignments are non-contiguous in token order.
        int[] tokIdx = new int[totalSlots];
        for (int i = 0; i < totalSlots; i++) {
            int perm = (i * 37) % totalSlots;
            tokIdx[i] = idxData[perm];
        }
        float[] wgtData = new float[totalSlots];
        for (int t = 0; t < numTokens; t++) {
            float w0 = 0.35f + 0.3f * rng.nextFloat();
            wgtData[t * topK] = w0;
            wgtData[t * topK + 1] = 1.0f - w0;
        }
        INDArray topkIdx = Nd4j.createFromArray(tokIdx).reshape(numTokens, topK);
        INDArray topkWgt = Nd4j.createFromArray(wgtData).reshape(numTokens, topK);

        MoeIndexedFfn op = swiGlu
                ? new MoeIndexedFfn(x, wGate, wUp, wDn, topkIdx, topkWgt, false, quantType, quantType, quantType)
                : MoeIndexedFfn.ggmlPacked(x, wUp, wDn, topkIdx, topkWgt,
                        MoeIndexedFfn.ACT_SILU, 0.0f, false, quantType, quantType);
        INDArray out = Nd4j.exec(op)[0];
        assertEquals(actType, out.dataType());
        assertEquals(numTokens, out.size(0));
        assertEquals(dIn, out.size(1));

        // Exact FP32 Java reference using dequantized weights
        float[] wUpF = dequantBank(wUpRaw, numExperts, hExp, dIn, quantType);
        float[] wGateF = swiGlu ? dequantBank(wGateRaw, numExperts, hExp, dIn, quantType) : null;
        float[] wDnF = dequantBank(wDnRaw, numExperts, dIn, hExp, quantType);

        float[] ref = new float[numTokens * dIn];
        float[] inter = new float[hExp];
        for (int t = 0; t < numTokens; t++) {
            int xOff = t * dIn;
            for (int k = 0; k < topK; k++) {
                int e = tokIdx[t * topK + k];
                float rw = wgtData[t * topK + k];
                for (int h = 0; h < hExp; h++) {
                    int rowOff = (e * hExp + h) * dIn;
                    float u = 0.0f;
                    for (int d = 0; d < dIn; d++) {
                        u += xRef[xOff + d] * wUpF[rowOff + d];
                    }
                    if (swiGlu) {
                        float g = 0.0f;
                        for (int d = 0; d < dIn; d++) {
                            g += xRef[xOff + d] * wGateF[rowOff + d];
                        }
                        inter[h] = silu(g) * u;
                    } else {
                        inter[h] = silu(u);
                    }
                }
                for (int d = 0; d < dIn; d++) {
                    int rowOff = (e * dIn + d) * hExp;
                    float acc = 0.0f;
                    for (int h = 0; h < hExp; h++) {
                        acc += inter[h] * wDnF[rowOff + h];
                    }
                    ref[t * dIn + d] += rw * acc;
                }
            }
        }

        float[] actual = out.castTo(DataType.FLOAT).reshape(numTokens * dIn).toFloatVector();
        float maxAbs = 0.0f;
        float maxRef = 1e-4f;
        double sumSqErr = 0.0;
        double sumSqRef = 0.0;
        for (int i = 0; i < actual.length; i++) {
            float err = Math.abs(actual[i] - ref[i]);
            if (err > maxAbs) maxAbs = err;
            float ar = Math.abs(ref[i]);
            if (ar > maxRef) maxRef = ar;
            sumSqErr += (double) err * err;
            sumSqRef += (double) ref[i] * ref[i];
        }
        double relRmse = Math.sqrt(sumSqErr) / Math.max(1e-6, Math.sqrt(sumSqRef));
        double maxRel = maxAbs / maxRef;
        System.out.printf("CudaMoeCpAsyncParity qt=%d swiGlu=%s dtype=%s D=%d H=%d maxAbs=%.6f maxRel=%.6f relRmse=%.6f%n",
                quantType, swiGlu, actType, dIn, hExp, maxAbs, maxRel, relRmse);
        assertTrue(relRmse < 0.015 && maxRel < 0.04,
                "MoE cp.async TC prefill parity failure qt=" + quantType + " swiGlu=" + swiGlu
                        + " dtype=" + actType + " maxAbs=" + maxAbs + " maxRel=" + maxRel + " relRmse=" + relRmse);

        x.close();
        wUp.close();
        if (wGate != null) wGate.close();
        wDn.close();
        topkIdx.close();
        topkWgt.close();
        out.close();
    }

    @Test
    void testMoeCpAsyncPrefillAllBranchesParityAndBench() {
        // 1. Q4_K SwiGLU BF16 (nHalves=2, cp.async 16B loads on x + interBf16 + weights, all 5 validT tiers)
        verifyCase(QUANT_Q4_K, true, DataType.BFLOAT16, 512, 512);
        // 2. Q4_K SiLU BF16 (non-SwiGLU 4-subtile validT<=128 pipeline)
        verifyCase(QUANT_Q4_K, false, DataType.BFLOAT16, 512, 512);
        // 3. IQ4_XS SwiGLU BF16 (register-table dequant + cp.async staging)
        verifyCase(QUANT_IQ4_XS, true, DataType.BFLOAT16, 512, 512);
        // 4. Q8_0 SwiGLU HALF with D=384, H=384 (final K-chunk nHalves=1 + HALF activation path)
        verifyCase(QUANT_Q8_0, true, DataType.HALF, 384, 384);

        // 5. Prefill throughput telemetry (T=256, E=8, topK=2, D=1024, H=1024, Q4_K SwiGLU BF16)
        int numTokens = 256;
        int numExperts = 8;
        int topK = 2;
        int dIn = 1024;
        int hExp = 1024;
        int rowBytes = (dIn / 256) * 144;
        Random rng = new Random(999L);
        INDArray wGate = Nd4j.create(buildRandomExpertBank(numExperts, hExp, dIn, QUANT_Q4_K, rng),
                new long[]{numExperts, hExp, rowBytes}, DataType.UINT8);
        INDArray wUp = Nd4j.create(buildRandomExpertBank(numExperts, hExp, dIn, QUANT_Q4_K, rng),
                new long[]{numExperts, hExp, rowBytes}, DataType.UINT8);
        INDArray wDn = Nd4j.create(buildRandomExpertBank(numExperts, dIn, hExp, QUANT_Q4_K, rng),
                new long[]{numExperts, dIn, rowBytes}, DataType.UINT8);
        INDArray x = Nd4j.randn(DataType.FLOAT, numTokens, dIn).muli(0.25f).castTo(DataType.BFLOAT16);
        int[] idx = new int[numTokens * topK];
        float[] wgt = new float[numTokens * topK];
        for (int t = 0; t < numTokens; t++) {
            idx[t * topK] = t % numExperts;
            idx[t * topK + 1] = (t + 3) % numExperts;
            wgt[t * topK] = 0.6f;
            wgt[t * topK + 1] = 0.4f;
        }
        INDArray topkIdx = Nd4j.createFromArray(idx).reshape(numTokens, topK);
        INDArray topkWgt = Nd4j.createFromArray(wgt).reshape(numTokens, topK);

        for (int w = 0; w < 5; w++) {
            INDArray o = Nd4j.exec(new MoeIndexedFfn(x, wGate, wUp, wDn, topkIdx, topkWgt,
                    false, QUANT_Q4_K, QUANT_Q4_K, QUANT_Q4_K))[0];
            o.close();
        }
        Nd4j.getExecutioner().commit();
        int iters = 20;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            INDArray o = Nd4j.exec(new MoeIndexedFfn(x, wGate, wUp, wDn, topkIdx, topkWgt,
                    false, QUANT_Q4_K, QUANT_Q4_K, QUANT_Q4_K))[0];
            o.close();
        }
        Nd4j.getExecutioner().commit();
        double msPerCall = (System.nanoTime() - t0) / 1e6 / iters;
        System.out.printf("CudaMoeCpAsyncBench (Q4_K SwiGLU BF16 T=%d E=%d K=%d D=%d H=%d): %.3f ms/call%n",
                numTokens, numExperts, topK, dIn, hExp, msPerCall);

        x.close();
        wGate.close();
        wUp.close();
        wDn.close();
        topkIdx.close();
        topkWgt.close();
    }
}
