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
import org.nd4j.linalg.api.ops.impl.transforms.custom.DsaLightningIndexer;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies:
 * <ol>
 *   <li>Direct-dequant {@code IQ4_NL} (16) and {@code IQ4_XS} (19) {@link GgmlQMatMul}
 *       parity against {@link GGMLDequantize} + dense {@code mmul} across M=1/M=4,
 *       rank-2/rank-3, and FLOAT/HALF (exercising Vulkan/WebGPU register-LUT direct lowering
 *       for N &gt;= 16 as well as CPU).</li>
 *   <li>Tiled SIMD CPU {@link DsaLightningIndexer} parity against exact Java reference for
 *       both FLOAT32 and certified INT8 packed K-cache with causal {@code -1e9f} masked tiles,
 *       plus throughput telemetry.</li>
 * </ol>
 */
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class DirectIq4QmatmulAndDsaIndexerTest {

    private static final int QUANT_IQ4_NL = 16;
    private static final int QUANT_IQ4_XS = 19;

    private static byte[] buildRandomIq4NlWeights(int n, int k, Random rng) {
        int numBlocks = k / 32;
        byte[] bytes = new byte[n * numBlocks * 18];
        for (int row = 0; row < n; row++) {
            for (int b = 0; b < numBlocks; b++) {
                int off = (row * numBlocks + b) * 18;
                // FP16 d in [0.005, 0.03] (small scales so dot products stay well-conditioned)
                short fp16D = floatToHalf(0.005f + rng.nextFloat() * 0.025f);
                bytes[off] = (byte) (fp16D & 0xFF);
                bytes[off + 1] = (byte) ((fp16D >>> 8) & 0xFF);
                for (int j = 0; j < 16; j++) {
                    bytes[off + 2 + j] = (byte) rng.nextInt(256);
                }
            }
        }
        return bytes;
    }

    private static byte[] buildRandomIq4XsWeights(int n, int k, Random rng) {
        int numBlocks = k / 256;
        byte[] bytes = new byte[n * numBlocks * 136];
        for (int row = 0; row < n; row++) {
            for (int b = 0; b < numBlocks; b++) {
                int off = (row * numBlocks + b) * 136;
                short fp16D = floatToHalf(0.001f + rng.nextFloat() * 0.004f);
                bytes[off] = (byte) (fp16D & 0xFF);
                bytes[off + 1] = (byte) ((fp16D >>> 8) & 0xFF);
                // scales_h (2 bytes) + scales_l (4 bytes) + qs (128 bytes)
                for (int i = 2; i < 136; i++) {
                    bytes[off + i] = (byte) rng.nextInt(256);
                }
            }
        }
        return bytes;
    }

    private static short floatToHalf(float f) {
        int bits = Float.floatToIntBits(f);
        int sign = (bits >>> 16) & 0x8000;
        int exp = ((bits >>> 23) & 0xFF) - 127 + 15;
        int mant = (bits >>> 13) & 0x03FF;
        if (exp <= 0) return (short) sign;
        if (exp >= 31) return (short) (sign | 0x7C00);
        return (short) (sign | (exp << 10) | mant);
    }

    private static void assertIq4Parity(int quantType, int m, int n, int k, DataType actType, boolean rank3) {
        Random rng = new Random(12345L + quantType * 31L + m * 7L + (rank3 ? 1 : 0));
        byte[] rawBytes = (quantType == QUANT_IQ4_NL)
                ? buildRandomIq4NlWeights(n, k, rng)
                : buildRandomIq4XsWeights(n, k, rng);

        float[] actF32 = new float[m * k];
        for (int i = 0; i < actF32.length; i++) {
            actF32[i] = (rng.nextFloat() - 0.5f) * 2.0f;
        }

        INDArray packed = Nd4j.create(rawBytes, new long[]{rawBytes.length}, DataType.INT8);
        INDArray act = rank3
                ? Nd4j.create(actF32, new long[]{1, m, k}, DataType.FLOAT).castTo(actType)
                : Nd4j.create(actF32, new long[]{m, k}, DataType.FLOAT).castTo(actType);
        int outCode = (actType == DataType.HALF) ? GgmlQMatMul.OUTPUT_FLOAT16 : GgmlQMatMul.OUTPUT_FLOAT32;

        INDArray actual = GgmlQMatMul.exec(act, packed, quantType, n, k, outCode);

        // Reference: GGMLDequantize -> [N, K] FP32 -> actF32 @ W^T
        GGMLDequantize deqOp = new GGMLDequantize(packed, quantType, DataType.FLOAT, new long[]{n, k});
        INDArray deqW = Nd4j.exec(deqOp)[0];
        INDArray act2d = act.castTo(DataType.FLOAT).reshape(m, k);
        INDArray ref = act2d.mmul(deqW.transpose());

        float[] actualArr = actual.castTo(DataType.FLOAT).reshape(m * n).toFloatVector();
        float[] refArr = ref.reshape(m * n).toFloatVector();

        float maxAbsErr = 0.0f;
        float maxRelErr = 0.0f;
        for (int i = 0; i < actualArr.length; i++) {
            float err = Math.abs(actualArr[i] - refArr[i]);
            float rel = err / Math.max(1e-3f, Math.abs(refArr[i]));
            if (err > maxAbsErr) maxAbsErr = err;
            if (rel > maxRelErr) maxRelErr = rel;
        }
        float absTol = (actType == DataType.HALF) ? 5e-2f : 2e-3f;
        float relTol = (actType == DataType.HALF) ? 2e-2f : 1e-3f;
        System.out.printf("DirectIq4Parity qt=%d M=%d N=%d K=%d dtype=%s rank3=%s maxAbsErr=%.6f maxRelErr=%.6f%n",
                quantType, m, n, k, actType, rank3, maxAbsErr, maxRelErr);
        assertTrue(maxAbsErr <= absTol || maxRelErr <= relTol,
                "IQ4 parity mismatch qt=" + quantType + " dtype=" + actType
                        + " maxAbsErr=" + maxAbsErr + " maxRelErr=" + maxRelErr);

        packed.close();
        act.close();
        actual.close();
        deqW.close();
        act2d.close();
        ref.close();
    }

    @Test
    void testDirectIq4NlAndIq4XsQmatmulParity() {
        // N=64 (>= 16) exercises planVulkanDirectGgmlQmatmul / Collapsed on Vulkan & WebGPU
        assertIq4Parity(QUANT_IQ4_NL, 1, 64, 256, DataType.FLOAT, false);
        assertIq4Parity(QUANT_IQ4_NL, 4, 64, 256, DataType.FLOAT, true);
        assertIq4Parity(QUANT_IQ4_NL, 1, 64, 256, DataType.HALF, true);

        assertIq4Parity(QUANT_IQ4_XS, 1, 64, 512, DataType.FLOAT, false);
        assertIq4Parity(QUANT_IQ4_XS, 4, 64, 512, DataType.FLOAT, true);
        assertIq4Parity(QUANT_IQ4_XS, 1, 64, 512, DataType.HALF, true);
    }

    private static float[] referenceDsaIndexer(
            float[] q, float[] kAll, float[] w, float[] causalMask,
            int B, int Tq, int Hidx, int Didx, int Tk, int topK, float wScale, float maskFill) {
        float[] out = new float[B * Tq * Tk];
        float[] scores = new float[Tk];
        for (int b = 0; b < B; b++) {
            for (int qi = 0; qi < Tq; qi++) {
                int mBase = (b * Tq + qi) * Tk;
                int validCount = 0;
                for (int ki = 0; ki < Tk; ki++) {
                    float cm = causalMask[mBase + ki];
                    if (cm <= -1.0e4f) {
                        scores[ki] = maskFill;
                        continue;
                    }
                    float s = cm;
                    for (int h = 0; h < Hidx; h++) {
                        float wh = w[(b * Tq + qi) * Hidx + h] * wScale;
                        float dot = 0.0f;
                        int qOff = ((b * Tq + qi) * Hidx + h) * Didx;
                        int kOff = (b * Tk + ki) * Didx;
                        for (int d = 0; d < Didx; d++) {
                            dot += q[qOff + d] * kAll[kOff + d];
                        }
                        if (dot > 0.0f) s += wh * dot;
                    }
                    scores[ki] = s;
                    validCount++;
                }
                if (validCount <= topK) {
                    for (int ki = 0; ki < Tk; ki++) {
                        float cm = causalMask[mBase + ki];
                        out[mBase + ki] = (cm > -1.0e4f) ? cm : maskFill;
                    }
                } else {
                    float[] valid = new float[validCount];
                    int idx = 0;
                    for (int ki = 0; ki < Tk; ki++) {
                        if (causalMask[mBase + ki] > -1.0e4f) valid[idx++] = scores[ki];
                    }
                    Arrays.sort(valid);
                    float kth = valid[validCount - topK];
                    for (int ki = 0; ki < Tk; ki++) {
                        float cm = causalMask[mBase + ki];
                        out[mBase + ki] = (cm > -1.0e4f && scores[ki] >= kth) ? cm : maskFill;
                    }
                }
            }
        }
        return out;
    }

    @Test
    void testDsaLightningIndexerF32AndPackedInt8ParityAndSpeed() {
        final int B = 2;
        final int Tq = 16;
        final int Hidx = 8;
        final int Didx = 64;
        final int Tk = 128;
        final int cachePos = 48;
        final int topK = 16;
        final float wScale = 0.25f;
        final float maskFill = -1.0e9f;

        Random rng = new Random(20261231L);
        float[] qData = new float[B * Tq * Hidx * Didx];
        float[] kNew = new float[B * Tq * Didx];
        float[] pastK = new float[B * Tk * Didx];
        float[] wData = new float[B * Tq * Hidx];
        float[] mask = new float[B * Tq * Tk];

        for (int i = 0; i < qData.length; i++) qData[i] = (rng.nextFloat() - 0.5f) * 2.0f;
        for (int i = 0; i < kNew.length; i++) kNew[i] = (rng.nextFloat() - 0.5f) * 2.0f;
        for (int i = 0; i < pastK.length; i++) pastK[i] = (rng.nextFloat() - 0.5f) * 2.0f;
        for (int i = 0; i < wData.length; i++) wData[i] = 0.1f + rng.nextFloat();

        // Causal mask: keys > cachePos + qi are masked to -1e9f (leaves entire 32-key tiles masked!)
        for (int b = 0; b < B; b++) {
            for (int qi = 0; qi < Tq; qi++) {
                for (int ki = 0; ki < Tk; ki++) {
                    mask[(b * Tq + qi) * Tk + ki] = (ki <= cachePos + qi) ? 0.0f : maskFill;
                }
            }
        }

        // Expected updated K cache
        float[] updatedK = Arrays.copyOf(pastK, pastK.length);
        for (int b = 0; b < B; b++) {
            for (int qi = 0; qi < Tq; qi++) {
                System.arraycopy(kNew, (b * Tq + qi) * Didx, updatedK, (b * Tk + cachePos + qi) * Didx, Didx);
            }
        }
        float[] expectedMask = referenceDsaIndexer(qData, updatedK, wData, mask, B, Tq, Hidx, Didx, Tk, topK, wScale, maskFill);

        INDArray idxQ = Nd4j.create(qData, new long[]{B, Tq, Hidx, Didx}, DataType.FLOAT);
        INDArray idxK = Nd4j.create(kNew, new long[]{B, Tq, Didx}, DataType.FLOAT);
        INDArray idxW = Nd4j.create(wData, new long[]{B, Tq, Hidx}, DataType.FLOAT);
        INDArray pastKArr = Nd4j.create(pastK, new long[]{B, Tk, Didx}, DataType.FLOAT);
        INDArray causalMaskArr = Nd4j.create(mask, new long[]{B, 1, Tq, Tk}, DataType.FLOAT);
        INDArray cachePosArr = Nd4j.scalar(DataType.INT64, cachePos);

        INDArray[] f32Out = Nd4j.exec(new DsaLightningIndexer(
                idxQ, idxK, idxW, pastKArr, causalMaskArr, cachePosArr, topK, wScale, maskFill));
        float[] actualMask = f32Out[1].reshape(B * Tq * Tk).toFloatVector();
        for (int i = 0; i < expectedMask.length; i++) {
            assertEquals(expectedMask[i], actualMask[i], 1e-4f, "F32 DSA mask mismatch at " + i);
        }

        // Also test certified packed INT8 cache (width Didx + 4 bytes: int8[Didx] + float32 scale)
        int packedRowBytes = Didx + 4;
        byte[] packedPast = new byte[B * Tk * packedRowBytes];
        ByteBuffer bb = ByteBuffer.wrap(packedPast).order(ByteOrder.LITTLE_ENDIAN);
        float[] deqUpdatedK = new float[B * Tk * Didx];
        for (int b = 0; b < B; b++) {
            for (int ki = 0; ki < Tk; ki++) {
                float[] src = (ki >= cachePos && ki < cachePos + Tq) ? kNew : pastK;
                int srcOff = (ki >= cachePos && ki < cachePos + Tq)
                        ? (b * Tq + (ki - cachePos)) * Didx
                        : (b * Tk + ki) * Didx;
                float absMax = 0.0f;
                for (int d = 0; d < Didx; d++) absMax = Math.max(absMax, Math.abs(src[srcOff + d]));
                float scale = absMax > 0.0f ? absMax / 127.0f : 0.0f;
                float invScale = absMax > 0.0f ? 127.0f / absMax : 0.0f;
                int rowByteOff = (b * Tk + ki) * packedRowBytes;
                for (int d = 0; d < Didx; d++) {
                    byte q = (byte) Math.max(-127, Math.min(127, Math.rint(src[srcOff + d] * invScale)));
                    if (ki < cachePos || ki >= cachePos + Tq) {
                        packedPast[rowByteOff + d] = q;
                    }
                    deqUpdatedK[(b * Tk + ki) * Didx + d] = q * scale;
                }
                if (ki < cachePos || ki >= cachePos + Tq) {
                    bb.putFloat(rowByteOff + Didx, scale);
                }
            }
        }
        float[] expectedInt8Mask = referenceDsaIndexer(
                qData, deqUpdatedK, wData, mask, B, Tq, Hidx, Didx, Tk, topK, wScale, maskFill);
        INDArray pastInt8 = Nd4j.create(packedPast, new long[]{B, Tk, packedRowBytes}, DataType.INT8);
        INDArray[] int8Out = Nd4j.exec(new DsaLightningIndexer(
                idxQ, idxK, idxW, pastInt8, causalMaskArr, cachePosArr, topK, wScale, maskFill));
        float[] actualInt8Mask = int8Out[1].reshape(B * Tq * Tk).toFloatVector();
        for (int i = 0; i < expectedInt8Mask.length; i++) {
            assertEquals(expectedInt8Mask[i], actualInt8Mask[i], 1e-4f, "INT8 DSA mask mismatch at " + i);
        }

        // Quick throughput measurement on realistic prefill chunk (Tq=64, Hidx=16, Didx=64, Tk=512, topK=64)
        final int bT = 1, tqT = 64, hT = 16, dT = 64, tkT = 512;
        INDArray qBench = Nd4j.randn(DataType.FLOAT, bT, tqT, hT, dT);
        INDArray kBench = Nd4j.randn(DataType.FLOAT, bT, tqT, dT);
        INDArray wBench = Nd4j.ones(DataType.FLOAT, bT, tqT, hT);
        INDArray pastBench = Nd4j.randn(DataType.FLOAT, bT, tkT, dT);
        float[] benchMask = new float[bT * tqT * tkT];
        for (int qi = 0; qi < tqT; qi++) {
            for (int ki = 0; ki < tkT; ki++) {
                benchMask[qi * tkT + ki] = (ki <= 128 + qi) ? 0.0f : maskFill;
            }
        }
        INDArray maskBench = Nd4j.create(benchMask, new long[]{bT, 1, tqT, tkT}, DataType.FLOAT);
        INDArray posBench = Nd4j.scalar(DataType.INT64, 128);
        for (int w = 0; w < 3; w++) {
            INDArray[] res = Nd4j.exec(new DsaLightningIndexer(qBench, kBench, wBench, pastBench, maskBench, posBench, 64, 0.25f, maskFill));
            res[0].close(); res[1].close();
        }
        long t0 = System.nanoTime();
        int iters = 20;
        for (int it = 0; it < iters; it++) {
            INDArray[] res = Nd4j.exec(new DsaLightningIndexer(qBench, kBench, wBench, pastBench, maskBench, posBench, 64, 0.25f, maskFill));
            res[0].close(); res[1].close();
        }
        double avgMs = (System.nanoTime() - t0) / 1e6 / iters;
        System.out.printf("DsaLightningIndexer tiled SIMD bench (Tq=%d, H=%d, D=%d, Tk=%d, topK=64): %.3f ms/call%n",
                tqT, hT, dT, tkT, avgMs);

        idxQ.close(); idxK.close(); idxW.close(); pastKArr.close(); causalMaskArr.close(); cachePosArr.close();
        f32Out[0].close(); f32Out[1].close(); pastInt8.close(); int8Out[0].close(); int8Out[1].close();
        qBench.close(); kBench.close(); wBench.close(); pastBench.close(); maskBench.close(); posBench.close();
    }
}
