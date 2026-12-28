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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Tests for the ggml_qmatmul op — runtime quantized matmul against GGML-packed weights.
 *
 * <h2>Reference strategy</h2>
 * Tests generate structurally valid random packed GGML blocks (random quant bytes + sane
 * fp16 scales), then dequantize them using the existing ggml_dequantize path to produce a
 * reference fp32 weight matrix. The ggml_qmatmul output is then compared against
 * matmul(A, W^T) where W is the dequantized reference.  Because both paths use the
 * IDENTICAL dequant math, the expected tolerance is tight (< 1e-3 relative error for
 * fp32 outputs; a small additional FP16 rounding budget for fp16 outputs).
 *
 * <h2>Running a single test</h2>
 * <pre>
 * cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-cuda-12.9 \
 *   -Dtest=TestGgmlQMatMul 2>&1 | tee /tmp/test-ggml-qmatmul.log
 * </pre>
 *
 * For parameterized methods use a wildcard suffix:
 * <pre>
 * -Dtest=TestGgmlQMatMul#testQ8_0*
 * -Dtest=TestGgmlQMatMul#testQ4K*
 * -Dtest=TestGgmlQMatMul#testQ6K*
 * </pre>
 */
@Slf4j
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class TestGgmlQMatMul {

    // ─── Block layout constants (must match C++ ggml_qmatmul.h) ─────────────
    private static final int BLOCK_Q8_0  = 34;
    private static final int ELEMS_Q8_0  = 32;
    private static final int BLOCK_Q4_K  = 144;
    private static final int ELEMS_Q4_K  = 256;
    private static final int BLOCK_Q6_K  = 210;
    private static final int ELEMS_Q6_K  = 256;

    // GgmlQuantType enum values (positional, matching C++ GgmlQuantType enum)
    private static final int QUANT_Q8_0 = 4;
    private static final int QUANT_Q4_K = 8;
    private static final int QUANT_Q6_K = 10;

    // ─── Block builders (identical math to C++ kernel) ────────────────────

    /**
     * Build a single Q8_0 block: 2B fp16 scale d + 32B int8 quants.
     * Dequant: x[i] = d * qs[i]
     */
    private static void buildQ8_0Block(byte[] buf, int offset, float d, int[] qs) {
        // encode d as fp16
        short dFp16 = floatToFp16(d);
        buf[offset]   = (byte)(dFp16 & 0xFF);
        buf[offset+1] = (byte)((dFp16 >> 8) & 0xFF);
        for (int i = 0; i < 32; i++) {
            buf[offset + 2 + i] = (byte)(qs[i] & 0xFF);
        }
    }

    /**
     * Dequantize one Q8_0 block into dst[0..31].
     */
    private static void dequantQ8_0Block(byte[] buf, int offset, float[] dst) {
        float d = fp16ToFloat(buf[offset] & 0xFF | ((buf[offset+1] & 0xFF) << 8));
        for (int i = 0; i < 32; i++) {
            dst[i] = d * buf[offset + 2 + i];  // signed byte
        }
    }

    /**
     * Build a single Q4_K block: 2B d + 2B dmin + 12B scales + 128B nibbles.
     * Dequant: x[j+0..31] = d*sc1*nibble - dmin*m1, x[j+32..63] = d*sc2*nibble - dmin*m2
     * (for j in 0,64,128,192)
     */
    private static void buildQ4_KBlock(byte[] buf, int offset, float d, float dmin,
                                        int[] scalesRaw, int[] nibblesFlat) {
        // d, dmin as fp16
        short dFp16    = floatToFp16(d);
        short dminFp16 = floatToFp16(dmin);
        buf[offset]   = (byte)(dFp16 & 0xFF);
        buf[offset+1] = (byte)((dFp16 >> 8) & 0xFF);
        buf[offset+2] = (byte)(dminFp16 & 0xFF);
        buf[offset+3] = (byte)((dminFp16 >> 8) & 0xFF);
        // 12 scale bytes (6-bit packed — for simplicity, just store in low 6 bits)
        // scalesRaw: 8 values (alternating sc/m for 4 sub-blocks), each 0..63
        // Packing: first 4 values at bits [5:0] of bytes 0-3
        //          next 4 values at bits [5:0] of bytes 4-7
        //          upper 2 bits spill into bytes 8-11 (we keep it simple: zeros here)
        for (int i = 0; i < 8; i++) {
            buf[offset + 4 + i] = (byte)(scalesRaw[i] & 0x3F);  // 6-bit
        }
        // remaining 4 scale bytes = 0 (no upper-bit spill for these small values)
        buf[offset + 12] = 0; buf[offset + 13] = 0;
        buf[offset + 14] = 0; buf[offset + 15] = 0;
        // 128 nibble bytes (256 nibbles)
        for (int i = 0; i < 128; i++) {
            int lo = nibblesFlat[2 * i]     & 0x0F;
            int hi = nibblesFlat[2 * i + 1] & 0x0F;
            buf[offset + 16 + i] = (byte)(lo | (hi << 4));
        }
    }

    /**
     * Dequantize one Q4_K block into dst[0..255].
     * Must match the C++ dequantBlockQ4_K logic exactly.
     */
    private static void dequantQ4_KBlock(byte[] buf, int offset, float[] dst) {
        float d    = fp16ToFloat(buf[offset] & 0xFF | ((buf[offset+1] & 0xFF) << 8));
        float dmin = fp16ToFloat(buf[offset+2] & 0xFF | ((buf[offset+3] & 0xFF) << 8));
        byte[] scaleBytes = Arrays.copyOfRange(buf, offset + 4, offset + 16);
        byte[] qs         = Arrays.copyOfRange(buf, offset + 16, offset + 144);

        int is = 0;
        for (int j = 0; j < 256; j += 64, is += 2) {
            int[] sc1m1 = getScaleMinK4(is,     scaleBytes);
            int[] sc2m2 = getScaleMinK4(is + 1, scaleBytes);
            float d1 = d * sc1m1[0], m1f = dmin * sc1m1[1];
            float d2 = d * sc2m2[0], m2f = dmin * sc2m2[1];
            int qIdx = (j / 64) * 32;
            for (int l = 0; l < 32; l++) {
                int qByte = qs[qIdx + l] & 0xFF;
                dst[j + l]      = d1 * (qByte & 0x0F) - m1f;
                dst[j + l + 32] = d2 * ((qByte >> 4) & 0x0F) - m2f;
            }
        }
    }

    /**
     * Build a single Q6_K block: 128B ql + 64B qh + 16B int8 scales + 2B fp16 d.
     */
    private static void buildQ6_KBlock(byte[] buf, int offset, float d, int[] scales6bit,
                                        int[] values6bit) {
        // ql[128], qh[64], scales[16], d (FP16)
        // Encode 6-bit values into ql (low 4 bits) and qh (high 2 bits)
        // values6bit[i] is in [-32..31] before the +32 stored offset
        // stored = value + 32, range [0..63]
        for (int i = 0; i < 256; i++) {
            int val = values6bit[i] & 0x3F;  // 6-bit: 0..63 (stored = original+32)
            int lo4 = val & 0x0F;
            int hi2 = (val >> 4) & 0x03;

            // Map index i to ql/qh positions (matching C++ Q6_K layout)
            // 256 values arranged in 2 outer halves of 128 each
            // Within each half: ql[0..63] and qh[0..31]
            int outer = i / 128;
            int inner = i % 128;
            int quadrant = inner / 32;  // 0..3
            int l = inner % 32;

            int qlOffset = outer * 64;
            int qhOffset = outer * 32;

            if (quadrant == 0) {
                // lo4 in low nibble of ql[qlOffset+l], hi2 in bits [1:0] of qh[qhOffset+l]
                buf[offset + qlOffset + l] = (byte)((buf[offset + qlOffset + l] & 0xF0) | lo4);
                buf[offset + 128 + qhOffset + l] = (byte)((buf[offset + 128 + qhOffset + l] & 0xFC) | hi2);
            } else if (quadrant == 1) {
                // lo4 in low nibble of ql[qlOffset+l+32], hi2 in bits [3:2] of qh[qhOffset+l]
                buf[offset + qlOffset + l + 32] = (byte)((buf[offset + qlOffset + l + 32] & 0xF0) | lo4);
                buf[offset + 128 + qhOffset + l] = (byte)((buf[offset + 128 + qhOffset + l] & 0xF3) | (hi2 << 2));
            } else if (quadrant == 2) {
                // lo4 in high nibble of ql[qlOffset+l], hi2 in bits [5:4] of qh[qhOffset+l]
                buf[offset + qlOffset + l] = (byte)((buf[offset + qlOffset + l] & 0x0F) | (lo4 << 4));
                buf[offset + 128 + qhOffset + l] = (byte)((buf[offset + 128 + qhOffset + l] & 0xCF) | (hi2 << 4));
            } else {
                // lo4 in high nibble of ql[qlOffset+l+32], hi2 in bits [7:6] of qh[qhOffset+l]
                buf[offset + qlOffset + l + 32] = (byte)((buf[offset + qlOffset + l + 32] & 0x0F) | (lo4 << 4));
                buf[offset + 128 + qhOffset + l] = (byte)((buf[offset + 128 + qhOffset + l] & 0x3F) | (hi2 << 6));
            }
        }
        // Scales: 16 int8 values at offset 192
        for (int i = 0; i < 16; i++) {
            buf[offset + 192 + i] = (byte)(scales6bit[i]);
        }
        // d as fp16 at offset 208
        short dFp16 = floatToFp16(d);
        buf[offset + 208] = (byte)(dFp16 & 0xFF);
        buf[offset + 209] = (byte)((dFp16 >> 8) & 0xFF);
    }

    /**
     * Dequantize one Q6_K block into dst[0..255].
     * Must match C++ dequantBlockQ6_K exactly.
     */
    private static void dequantQ6_KBlock(byte[] buf, int offset, float[] dst) {
        float d = fp16ToFloat(buf[offset + 208] & 0xFF | ((buf[offset + 209] & 0xFF) << 8));
        byte[] ql     = Arrays.copyOfRange(buf, offset,       offset + 128);
        byte[] qh     = Arrays.copyOfRange(buf, offset + 128, offset + 192);
        byte[] scales = Arrays.copyOfRange(buf, offset + 192, offset + 208);

        int qlOff = 0, qhOff = 0, scOff = 0;
        for (int outer = 0; outer < 2; outer++) {
            for (int l = 0; l < 32; l++) {
                int q1 = ((ql[qlOff + l]      & 0x0F) | (((qh[qhOff + l] >> 0) & 3) << 4)) - 32;
                int q2 = ((ql[qlOff + l + 32] & 0x0F) | (((qh[qhOff + l] >> 2) & 3) << 4)) - 32;
                int q3 = (((ql[qlOff + l]      >> 4) & 0x0F) | (((qh[qhOff + l] >> 4) & 3) << 4)) - 32;
                int q4 = (((ql[qlOff + l + 32] >> 4) & 0x0F) | (((qh[qhOff + l] >> 6) & 3) << 4)) - 32;

                int is = l / 16;
                dst[outer * 128 + l]      = d * scales[scOff + is + 0] * q1;
                dst[outer * 128 + l + 32] = d * scales[scOff + is + 2] * q2;
                dst[outer * 128 + l + 64] = d * scales[scOff + is + 4] * q3;
                dst[outer * 128 + l + 96] = d * scales[scOff + is + 6] * q4;
            }
            qlOff += 64;
            qhOff += 32;
            scOff += 8;
        }
    }

    // ─── K4 scale/min unpacker (matching C++ getScaleMinK4) ─────────────────
    private static int[] getScaleMinK4(int j, byte[] q) {
        int sc, m;
        if (j < 4) {
            sc = q[j] & 63;
            m  = q[j + 4] & 63;
        } else {
            sc = (q[j + 4] & 0x0F) | (((q[j - 4] >> 6) & 3) << 4);
            m  = ((q[j + 4] >> 4) & 0x0F) | (((q[j] >> 6) & 3) << 4);
        }
        return new int[]{sc, m};
    }

    // ─── FP16 helpers ────────────────────────────────────────────────────────
    private static short floatToFp16(float f) {
        int bits = Float.floatToIntBits(f);
        int sign = (bits >> 31) & 1;
        int exp  = (bits >> 23) & 0xFF;
        int mant = bits & 0x7FFFFF;
        int fp16Exp  = exp - 127 + 15;
        int fp16Mant = mant >> 13;
        if (fp16Exp <= 0) return (short)(sign << 15);
        if (fp16Exp >= 31) return (short)((sign << 15) | 0x7C00);
        return (short)((sign << 15) | (fp16Exp << 10) | fp16Mant);
    }

    private static float fp16ToFloat(int h) {
        int sign = (h >> 15) & 1;
        int exp  = (h >> 10) & 0x1F;
        int mant = h & 0x3FF;
        if (exp == 0) {
            if (mant == 0) return sign == 0 ? 0.0f : -0.0f;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            exp++; mant &= ~0x400;
        } else if (exp == 31) {
            return (sign == 0) ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY;
        }
        int bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
        return Float.intBitsToFloat(bits);
    }

    // ─── Reference matmul for comparison ─────────────────────────────────────
    /**
     * Pure Java reference: out[m,n] = sum_k A[m,k] * W[n,k]  (A @ W^T)
     */
    private static float[][] referenceMatMul(float[][] A, float[][] W) {
        int M = A.length, K = A[0].length, N = W.length;
        float[][] out = new float[M][N];
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double acc = 0;
                for (int k = 0; k < K; k++) acc += A[m][k] * W[n][k];
                out[m][n] = (float) acc;
            }
        return out;
    }

    // ─── Q8_0 tests ──────────────────────────────────────────────────────────

    @Test
    void testQ8_0_M1_K256_N7_FP32() {
        runQ8_0Test(1, 256, 7, false, DataType.FLOAT);
    }

    @Test
    void testQ8_0_M4_K256_N64_FP32() {
        runQ8_0Test(4, 256, 64, false, DataType.FLOAT);
    }

    @Test
    void testQ8_0_M33_K256_N64_FP32() {
        runQ8_0Test(33, 256, 64, false, DataType.FLOAT);
    }

    @Test
    void testQ8_0_M1_K512_N64_FP32() {
        runQ8_0Test(1, 512, 64, false, DataType.FLOAT);
    }

    @Test
    void testQ8_0_rank3_FP32() {
        runQ8_0Test(4, 256, 64, true, DataType.FLOAT);  // rank-3: [1,4,256]
    }

    @Test
    void testQ8_0_FP16Output() {
        runQ8_0Test(4, 256, 64, false, DataType.HALF);
    }

    @Test
    void testQ8_0_Round156_SplitKMultiRowAndTail() {
        // Exercises ggmlQMatMulQ8_0SplitKKernel<ActT, OutT, BM> for BM=4,5,8 (M<=8, N<=2048, numBlocks>=32)
        // including non-multiple-of-8 block tail (K=2336 -> 73 blocks = 9*8 + 1) and partial M=7 tile (BM=8),
        // plus wide N>2048 low-reg ggmlQMatMulQ8_0WarpKernel<BM=5> checked with standard atol+rtol.
        runQ8_0Test(4, 2048, 260, false, DataType.FLOAT);
        runQ8_0Test(5, 2048, 260, false, DataType.BFLOAT16);
        runQ8_0Test(7, 2336, 130, false, DataType.FLOAT);

        // Wide N=2112 (> 2048 SplitK cutoff) exercises low-reg ggmlQMatMulQ8_0WarpKernel<BF16, FP32, BM=5>.
        int M = 5, K = 2048, N = 2112;
        int numBlocksPerRow = K / ELEMS_Q8_0;
        byte[] packed = new byte[N * numBlocksPerRow * BLOCK_Q8_0];
        float[][] W = new float[N][K];
        Random rng = new Random(156_2112L);
        int[] qs = new int[ELEMS_Q8_0];
        float[] wDst = new float[ELEMS_Q8_0];
        for (int n = 0; n < N; n++) {
            for (int b = 0; b < numBlocksPerRow; b++) {
                float d = (rng.nextFloat() * 0.04f) + 0.005f;
                for (int i = 0; i < ELEMS_Q8_0; i++) qs[i] = rng.nextInt(255) - 127;
                int blockOffset = (n * numBlocksPerRow + b) * BLOCK_Q8_0;
                buildQ8_0Block(packed, blockOffset, d, qs);
                dequantQ8_0Block(packed, blockOffset, wDst);
                System.arraycopy(wDst, 0, W[n], b * ELEMS_Q8_0, ELEMS_Q8_0);
            }
        }
        float[] flatA = new float[M * K];
        for (int i = 0; i < flatA.length; i++) flatA[i] = (rng.nextFloat() - 0.5f) * 2.0f;
        try (INDArray actF32 = Nd4j.create(flatA, new long[]{M, K}, DataType.FLOAT);
             INDArray actBf16 = actF32.castTo(DataType.BFLOAT16);
             INDArray actBf16F32 = actBf16.castTo(DataType.FLOAT);
             INDArray packedArr = Nd4j.create(DataType.BYTE, packed.length)) {
            for (int i = 0; i < packed.length; i++) packedArr.putScalar(i, packed[i]);
            float[] aActual = actBf16F32.data().asFloat();
            try (INDArray out = GgmlQMatMul.exec(actBf16, packedArr, QUANT_Q8_0, N, K, GgmlQMatMul.OUTPUT_FLOAT32)) {
                Assertions.assertArrayEquals(new long[]{M, N}, out.shape());
                float[] actual = out.data().asFloat();
                float maxAbs = 0f;
                for (int m = 0; m < M; m++) {
                    for (int n = 0; n < N; n++) {
                        double ref = 0.0;
                        int aBase = m * K;
                        float[] wRow = W[n];
                        for (int k = 0; k < K; k++) ref += (double) aActual[aBase + k] * (double) wRow[k];
                        float absErr = Math.abs(actual[m * N + n] - (float) ref);
                        maxAbs = Math.max(maxAbs, absErr);
                        float bound = 1e-3f + 1e-3f * Math.abs((float) ref);
                        Assertions.assertTrue(absErr <= bound,
                            String.format("Q8_0 WarpKernel BM=5 mismatch at (%d,%d): actual=%.6f ref=%.6f absErr=%.6f bound=%.6f",
                                m, n, actual[m * N + n], (float) ref, absErr, bound));
                    }
                }
                log.info("Round 156 Q8_0 WarpKernel BF16->FP32 [5x2048]x[2112x2048] maxAbsErr={}", maxAbs);
            }
        }
    }

    // ─── Q4_K tests ──────────────────────────────────────────────────────────

    @Test
    void testQ4K_Round156_SplitKMultiRowAndTail() {
        // Exercises ggmlQMatMulQ4KSplitKKernel<ActT, OutT, BM> for BM=4,5,8 (M<=8, N<=2048, numBlocks>=8).
        runQ4KTest(4, 2048, 260, false, DataType.FLOAT);
        runQ4KTest(5, 2048, 260, false, DataType.BFLOAT16);
        runQ4KTest(7, 2304, 130, false, DataType.FLOAT);
    }

    @Test
    void testQ4K_M1_K256_N7_FP32() {
        runQ4KTest(1, 256, 7, false, DataType.FLOAT);
    }

    @Test
    void testQ4K_M4_K256_N64_FP32() {
        runQ4KTest(4, 256, 64, false, DataType.FLOAT);
    }

    @Test
    void testQ4K_M33_K256_N64_FP32() {
        runQ4KTest(33, 256, 64, false, DataType.FLOAT);
    }

    @Test
    void testQ4K_M1_K512_N64_FP32() {
        runQ4KTest(1, 512, 64, false, DataType.FLOAT);
    }

    @Test
    void testQ4K_rank3_FP32() {
        runQ4KTest(4, 256, 64, true, DataType.FLOAT);
    }

    @Test
    void testQ4K_FP16Output() {
        runQ4KTest(4, 256, 64, false, DataType.HALF);
    }

    // ─── Q6_K tests ──────────────────────────────────────────────────────────

    @Test
    void testQ6K_M1_K256_N7_FP32() {
        runQ6KTest(1, 256, 7, false, DataType.FLOAT);
    }

    @Test
    void testQ6K_M4_K256_N64_FP32() {
        runQ6KTest(4, 256, 64, false, DataType.FLOAT);
    }

    @Test
    void testQ6K_M33_K256_N64_FP32() {
        runQ6KTest(33, 256, 64, false, DataType.FLOAT);
    }

    @Test
    void testQ6K_M1_K512_N64_FP32() {
        runQ6KTest(1, 512, 64, false, DataType.FLOAT);
    }

    @Test
    void testQ6K_rank3_FP32() {
        runQ6KTest(4, 256, 64, true, DataType.FLOAT);
    }

    @Test
    void testQ6K_FP16Output() {
        runQ6KTest(4, 256, 64, false, DataType.HALF);
    }

    @Test
    void testRound161_Q6KSplitKAndMultiRowQ4KQ6K() {
        // Exercises Round 161 LDG.128 SMEM-staged ggmlQMatMulQ6KSplitKKernel (M==1, N<=2048, numBlocks>=8):
        // - K=2048 (numBlocks=8, 2 blocks/warp -> 1-block uint4 SMEM staging + last-row tail)
        // - K=4352 (numBlocks=17, odd split across 4 warps -> 4-block quad + 1-block tail)
        // - K=7680 (numBlocks=30, LFM3 shape -> software-pipelined 4-block quads + tail, FP32 & BF16)
        runQ6KTest(1, 2048, 128, false, DataType.FLOAT);
        runQ6KTest(1, 2048, 128, false, DataType.BFLOAT16);
        runQ6KTest(1, 4352, 64, false, DataType.BFLOAT16);
        runQ6KTest(1, 7680, 128, false, DataType.FLOAT);
        runQ6KTest(1, 7680, 128, false, DataType.BFLOAT16);

        // Exercises Round 161 2x-pipelined Q4_K BM=4 & low-reg Q6_K BM=4 WarpKernel (N>2048 bypasses SplitK).
        runQ4KTest(4, 2048, 2112, false, DataType.BFLOAT16);
        runQ4KTest(3, 2048, 2112, false, DataType.BFLOAT16);
        runQ6KTest(4, 2048, 2112, false, DataType.BFLOAT16);

        // Wide N=2112 FP32 Q6_K BM=4 checked with standard atol+rtol (avoiding pure-relErr false alarms on near-zero sums).
        {
            int M = 4, K = 2048, N = 2112;
            Random rng = new Random(161L);
            int numBlocksPerRow = K / ELEMS_Q6_K;
            byte[] packed = new byte[N * numBlocksPerRow * BLOCK_Q6_K];
            float[][] W = new float[N][K];
            for (int n = 0; n < N; n++) {
                for (int b = 0; b < numBlocksPerRow; b++) {
                    float d = rng.nextFloat() * 0.2f + 0.05f;
                    int[] scales = new int[16];
                    for (int i = 0; i < 16; i++) scales[i] = rng.nextInt(9) - 4;
                    int[] vals = new int[256];
                    for (int i = 0; i < 256; i++) vals[i] = rng.nextInt(64);
                    int blockOffset = (n * numBlocksPerRow + b) * BLOCK_Q6_K;
                    buildQ6_KBlock(packed, blockOffset, d, scales, vals);
                    float[] wDst = new float[256];
                    dequantQ6_KBlock(packed, blockOffset, wDst);
                    System.arraycopy(wDst, 0, W[n], b * 256, 256);
                }
            }
            float[][] A = makeRandomActivations(M, K, rng);
            float[][] refOut = referenceMatMul(A, W);
            try (INDArray act = Nd4j.create(A);
                 INDArray packedArr = Nd4j.create(DataType.BYTE, packed.length);
                 INDArray out = GgmlQMatMul.exec(act, packedArr.assign(Nd4j.createFromArray(packed)),
                         QUANT_Q6_K, N, K, GgmlQMatMul.OUTPUT_FLOAT32)) {
                float maxAbs = 0f;
                for (int m = 0; m < M; m++) {
                    for (int n = 0; n < N; n++) {
                        float expected = refOut[m][n];
                        float actual = out.getFloat(m, n);
                        float err = Math.abs(actual - expected);
                        maxAbs = Math.max(maxAbs, err);
                        Assertions.assertTrue(err <= 5e-4f + 1e-3f * Math.abs(expected),
                                String.format("Q6_K BM=4 FP32 mismatch at [%d,%d]: actual=%.6f expected=%.6f err=%.6f",
                                        m, n, actual, expected, err));
                    }
                }
                log.info("Round 161 Q6_K WarpKernel FP32 [4x2048]x[2112x2048] maxAbsErr={}", maxAbs);
            }
        }
    }

    // ─── Validation error cases ───────────────────────────────────────────────

    @Test
    void testValidationBadK() {
        // K not divisible by block size for Q8_0 (blockSize=32)
        INDArray act = Nd4j.zeros(DataType.FLOAT, 1, 48);  // K=48, not divisible by 32
        INDArray packed = Nd4j.zeros(DataType.BYTE, 34);    // placeholder
        Assertions.assertThrows(Exception.class, () -> {
            GgmlQMatMul.exec(act, packed, QUANT_Q8_0, 1L, 48L, GgmlQMatMul.OUTPUT_FLOAT32);
        }, "Should reject K=48 for Q8_0 (blockSize=32)");
    }

    @Test
    void testValidationBadByteLength() {
        // packed weight has wrong number of bytes
        int N = 4, K = 256;
        long expectedBytes = GgmlQMatMul.expectedPackedBytes(QUANT_Q8_0, N, K);
        INDArray act    = Nd4j.zeros(DataType.FLOAT, 1, K);
        INDArray packed = Nd4j.zeros(DataType.BYTE, expectedBytes + 1);  // deliberately wrong
        Assertions.assertThrows(Exception.class, () -> {
            GgmlQMatMul.exec(act, packed, QUANT_Q8_0, N, K, GgmlQMatMul.OUTPUT_FLOAT32);
        }, "Should reject wrong byte buffer length");
    }

    @Test
    void testValidationUnsupportedType() {
        // ggmlType=23 names no GGML block format (0..22 are every format ggml_dequantize decodes)
        int N = 4, K = 32;
        INDArray act    = Nd4j.zeros(DataType.FLOAT, 1, K);
        INDArray packed = Nd4j.zeros(DataType.BYTE, N * (K / 32) * 20);
        Assertions.assertThrows(Exception.class, () -> {
            GgmlQMatMul.exec(act, packed, 23, N, K, GgmlQMatMul.OUTPUT_FLOAT32);
        }, "Should reject ggmlType=23");
    }

    @Test
    void testValidationBadRank() {
        // rank 1 activations
        INDArray act    = Nd4j.zeros(DataType.FLOAT, 256);
        INDArray packed = Nd4j.zeros(DataType.BYTE, 1 * (256 / 32) * 34);
        Assertions.assertThrows(Exception.class, () -> {
            GgmlQMatMul.exec(act, packed, QUANT_Q8_0, 1L, 256L, GgmlQMatMul.OUTPUT_FLOAT32);
        }, "Should reject rank-1 activations");
    }

    // ─── GgmlQMatMul Java util tests ─────────────────────────────────────────

    @Test
    void testBytesPerBlock() {
        Assertions.assertEquals(34,  GgmlQMatMul.bytesPerBlock(QUANT_Q8_0));
        Assertions.assertEquals(144, GgmlQMatMul.bytesPerBlock(QUANT_Q4_K));
        Assertions.assertEquals(210, GgmlQMatMul.bytesPerBlock(QUANT_Q6_K));
        Assertions.assertEquals(18,  GgmlQMatMul.bytesPerBlock(0));    // Q4_0
        Assertions.assertEquals(18,  GgmlQMatMul.bytesPerBlock(16));   // IQ4_NL
        Assertions.assertEquals(66,  GgmlQMatMul.bytesPerBlock(22));   // TQ2_0
        Assertions.assertEquals(-1,  GgmlQMatMul.bytesPerBlock(23));
        Assertions.assertEquals(-1,  GgmlQMatMul.bytesPerBlock(-1));
        Assertions.assertEquals(-1,  GgmlQMatMul.bytesPerBlock(99));
    }

    @Test
    void testElemsPerBlock() {
        Assertions.assertEquals(32,  GgmlQMatMul.elemsPerBlock(0));    // Q4_0
        Assertions.assertEquals(32,  GgmlQMatMul.elemsPerBlock(5));    // Q8_1
        Assertions.assertEquals(256, GgmlQMatMul.elemsPerBlock(6));    // Q2_K
        Assertions.assertEquals(256, GgmlQMatMul.elemsPerBlock(12));   // IQ2_XXS
        Assertions.assertEquals(32,  GgmlQMatMul.elemsPerBlock(16));   // IQ4_NL
        Assertions.assertEquals(256, GgmlQMatMul.elemsPerBlock(22));   // TQ2_0
        Assertions.assertEquals(-1,  GgmlQMatMul.elemsPerBlock(23));
        Assertions.assertEquals(-1,  GgmlQMatMul.elemsPerBlock(-1));
    }

    @Test
    void testExpectedPackedBytes() {
        Assertions.assertEquals(34L * (256L / 32L),   GgmlQMatMul.expectedPackedBytes(QUANT_Q8_0, 1, 256));
        Assertions.assertEquals(144L * (512L / 256L), GgmlQMatMul.expectedPackedBytes(QUANT_Q4_K, 1, 512));
        Assertions.assertEquals(210L * (256L / 256L), GgmlQMatMul.expectedPackedBytes(QUANT_Q6_K, 1, 256));
    }

    // ─── Internal test runners ────────────────────────────────────────────────

    private void runQ8_0Test(int M, int K, int N, boolean rank3Act, DataType outDtype) {
        assert K % 32 == 0 : "K must be divisible by 32 for Q8_0";
        Random rng = new Random(42L + M * 100L + K + N);

        int numBlocksPerRow = K / ELEMS_Q8_0;
        long packedLen = (long) N * numBlocksPerRow * BLOCK_Q8_0;
        byte[] packed = new byte[(int) packedLen];

        // Reference W [N][K]
        float[][] W = new float[N][K];

        for (int n = 0; n < N; n++) {
            for (int b = 0; b < numBlocksPerRow; b++) {
                float d   = (rng.nextFloat() * 0.5f + 0.1f) * (rng.nextBoolean() ? 1f : -1f);
                int[] qs  = new int[32];
                for (int i = 0; i < 32; i++) qs[i] = (byte)(rng.nextInt(256) - 128);
                int blockOffset = (n * numBlocksPerRow + b) * BLOCK_Q8_0;
                buildQ8_0Block(packed, blockOffset, d, qs);
                // Reference dequant
                float[] wDst = new float[32];
                dequantQ8_0Block(packed, blockOffset, wDst);
                System.arraycopy(wDst, 0, W[n], b * 32, 32);
            }
        }

        float[][] A = makeRandomActivations(M, K, rng);
        float[][] refOut = referenceMatMul(A, W);

        runAndCompare(packed, A, W, refOut, M, K, N, QUANT_Q8_0, rank3Act, outDtype, 1e-3f);
    }

    private void runQ4KTest(int M, int K, int N, boolean rank3Act, DataType outDtype) {
        assert K % 256 == 0 : "K must be divisible by 256 for Q4_K";
        Random rng = new Random(77L + M * 100L + K + N);

        int numBlocksPerRow = K / ELEMS_Q4_K;
        long packedLen = (long) N * numBlocksPerRow * BLOCK_Q4_K;
        byte[] packed = new byte[(int) packedLen];

        float[][] W = new float[N][K];

        for (int n = 0; n < N; n++) {
            for (int b = 0; b < numBlocksPerRow; b++) {
                float d    = rng.nextFloat() * 0.3f + 0.05f;
                float dmin = rng.nextFloat() * 0.1f + 0.01f;
                // 8 scale values, each 0..15 (keep small to avoid overflow in 6-bit packing)
                int[] sc = new int[8];
                for (int i = 0; i < 8; i++) sc[i] = rng.nextInt(16);
                // 256 nibbles, each 0..15
                int[] nibbles = new int[256];
                for (int i = 0; i < 256; i++) nibbles[i] = rng.nextInt(16);

                int blockOffset = (n * numBlocksPerRow + b) * BLOCK_Q4_K;
                buildQ4_KBlock(packed, blockOffset, d, dmin, sc, nibbles);
                float[] wDst = new float[256];
                dequantQ4_KBlock(packed, blockOffset, wDst);
                System.arraycopy(wDst, 0, W[n], b * 256, 256);
            }
        }

        float[][] A = makeRandomActivations(M, K, rng);
        float[][] refOut = referenceMatMul(A, W);

        // Q4_K is only 4-bit precision; allow slightly larger tolerance
        runAndCompare(packed, A, W, refOut, M, K, N, QUANT_Q4_K, rank3Act, outDtype, 2e-3f);
    }

    private void runQ6KTest(int M, int K, int N, boolean rank3Act, DataType outDtype) {
        assert K % 256 == 0 : "K must be divisible by 256 for Q6_K";
        Random rng = new Random(13L + M * 100L + K + N);

        int numBlocksPerRow = K / ELEMS_Q6_K;
        long packedLen = (long) N * numBlocksPerRow * BLOCK_Q6_K;
        byte[] packed = new byte[(int) packedLen];

        float[][] W = new float[N][K];

        for (int n = 0; n < N; n++) {
            for (int b = 0; b < numBlocksPerRow; b++) {
                float d = rng.nextFloat() * 0.2f + 0.05f;
                // 16 int8 scales in [-4, 4] (small to keep numerical stability)
                int[] scales = new int[16];
                for (int i = 0; i < 16; i++) scales[i] = rng.nextInt(9) - 4;
                // 256 6-bit values in [-32, 31] → stored as value+32 → [0..63]
                int[] vals = new int[256];
                for (int i = 0; i < 256; i++) vals[i] = rng.nextInt(64);  // stored form (0..63)

                int blockOffset = (n * numBlocksPerRow + b) * BLOCK_Q6_K;
                // Clear the block first (buildQ6_KBlock ORs into existing bytes)
                Arrays.fill(packed, blockOffset, blockOffset + BLOCK_Q6_K, (byte) 0);
                buildQ6_KBlock(packed, blockOffset, d, scales, vals);
                float[] wDst = new float[256];
                dequantQ6_KBlock(packed, blockOffset, wDst);
                System.arraycopy(wDst, 0, W[n], b * 256, 256);
            }
        }

        float[][] A = makeRandomActivations(M, K, rng);
        float[][] refOut = referenceMatMul(A, W);

        runAndCompare(packed, A, W, refOut, M, K, N, QUANT_Q6_K, rank3Act, outDtype, 1e-3f);
    }

    private float[][] makeRandomActivations(int M, int K, Random rng) {
        float[][] A = new float[M][K];
        for (int m = 0; m < M; m++)
            for (int k = 0; k < K; k++)
                A[m][k] = (rng.nextFloat() - 0.5f) * 2.0f;
        return A;
    }

    private void runAndCompare(byte[] packed, float[][] A, float[][] W, float[][] refOut,
                               int M, int K, int N, int quantType,
                               boolean rank3Act, DataType outDtype, float tolRel) {

        // Build packed INDArray (INT8)
        INDArray packedArr = Nd4j.create(DataType.BYTE, packed.length);
        for (int i = 0; i < packed.length; i++) packedArr.putScalar(i, packed[i]);

        // Build activation INDArray
        INDArray actArr;
        if (rank3Act) {
            // Shape [1, M, K]
            float[] flat = new float[M * K];
            for (int m = 0; m < M; m++) System.arraycopy(A[m], 0, flat, m * K, K);
            actArr = Nd4j.create(flat, new long[]{1, M, K}, DataType.FLOAT);
        } else {
            float[] flat = new float[M * K];
            for (int m = 0; m < M; m++) System.arraycopy(A[m], 0, flat, m * K, K);
            actArr = Nd4j.create(flat, new long[]{M, K}, DataType.FLOAT);
        }

        int outputDtype = (outDtype == DataType.HALF)
            ? GgmlQMatMul.OUTPUT_FLOAT16
            : (outDtype == DataType.BFLOAT16 ? GgmlQMatMul.OUTPUT_BFLOAT16 : GgmlQMatMul.OUTPUT_FLOAT32);

        // Execute ggml_qmatmul
        INDArray result = GgmlQMatMul.exec(actArr, packedArr, quantType, N, K, outputDtype);

        // Check output shape
        long[] expectedShape;
        if (rank3Act) {
            expectedShape = new long[]{1, M, N};
        } else {
            expectedShape = new long[]{M, N};
        }
        Assertions.assertArrayEquals(expectedShape, result.shape(),
            "Output shape mismatch");
        Assertions.assertEquals(outDtype, result.dataType(), "Output dtype mismatch");

        // Compare against reference
        INDArray resultF32 = result.castTo(DataType.FLOAT);
        float maxAbsErr = 0f, maxRelErr = 0f;
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float expected = refOut[m][n];
                float actual;
                if (rank3Act) {
                    actual = resultF32.getFloat(0, m, n);
                } else {
                    actual = resultF32.getFloat(m, n);
                }
                float absErr = Math.abs(actual - expected);
                float scale  = Math.max(Math.abs(expected), 1e-6f);
                float relErr = absErr / scale;
                maxAbsErr = Math.max(maxAbsErr, absErr);
                maxRelErr = Math.max(maxRelErr, relErr);
            }
        }

        float effectiveTol = (outDtype == DataType.HALF || outDtype == DataType.BFLOAT16) ? tolRel * 100f : tolRel;
        log.debug("quantType={} M={} K={} N={} rank3={} outDtype={}: maxRelErr={} maxAbsErr={}",
            quantType, M, K, N, rank3Act, outDtype, maxRelErr, maxAbsErr);

        Assertions.assertTrue(maxRelErr <= effectiveTol,
            String.format("Max relative error %.6f exceeds tolerance %.6f (quantType=%d M=%d K=%d N=%d outDtype=%s maxAbsErr=%.6f)",
                maxRelErr, effectiveTol, quantType, M, K, N, outDtype, maxAbsErr));
    }

    @Test
    void testPrefillLargeM_Q4K_TiledN_And_HalfBfloat16() {
        Random rng = new Random(0x50F1L);

        // 1. Multi-tile N > 64 MiB dequant scratch: N=10000, K=2048 -> 81.92 MiB FP32 weights (forces >=2 N-tiles).
        {
            int M = 32, K = 2048, N = 10000;
            int numBlocksPerRow = K / ELEMS_Q4_K;
            byte[] packed = new byte[N * numBlocksPerRow * BLOCK_Q4_K];
            int[] scalesRaw = new int[8];
            int[] nibbles = new int[256];
            for (int n = 0; n < N; n++) {
                for (int b = 0; b < numBlocksPerRow; b++) {
                    float d = 0.01f + rng.nextFloat() * 0.02f;
                    float dmin = rng.nextFloat() * 0.01f;
                    for (int i = 0; i < 8; i++) scalesRaw[i] = 1 + rng.nextInt(8);
                    for (int i = 0; i < 256; i++) nibbles[i] = rng.nextInt(16);
                    buildQ4_KBlock(packed, (n * numBlocksPerRow + b) * BLOCK_Q4_K, d, dmin, scalesRaw, nibbles);
                }
            }
            try (INDArray packedArr = Nd4j.createFromArray(packed);
                 INDArray act = Nd4j.rand(DataType.FLOAT, M, K).subi(0.5f);
                 INDArray deqW = Nd4j.exec(new GGMLDequantize(packedArr, QUANT_Q4_K, DataType.FLOAT, new long[]{N, K}))[0];
                 INDArray ref = act.mmul(deqW.transpose());
                 INDArray actual = GgmlQMatMul.exec(act, packedArr, QUANT_Q4_K, N, K, GgmlQMatMul.OUTPUT_FLOAT32)) {
                Assertions.assertArrayEquals(new long[]{M, N}, actual.shape());
                INDArray diff = Transforms.abs(actual.sub(ref));
                float maxAbs = diff.maxNumber().floatValue();
                float maxRef = Transforms.abs(ref).maxNumber().floatValue();
                Assertions.assertTrue(maxAbs <= 1e-3f * Math.max(1.0f, maxRef),
                    String.format("Tiled-N Q4_K prefill mismatch: maxAbs=%.6f maxRef=%.6f", maxAbs, maxRef));
            }
        }

        // 2. HALF / BFLOAT16 / DOUBLE prefill cublasGemmEx dtype pairs at M=32 (>= 16).
        {
            int M = 32, K = 256, N = 64;
            int numBlocksPerRow = K / ELEMS_Q4_K;
            byte[] packed = new byte[N * numBlocksPerRow * BLOCK_Q4_K];
            int[] scalesRaw = new int[8];
            int[] nibbles = new int[256];
            for (int n = 0; n < N; n++) {
                for (int b = 0; b < numBlocksPerRow; b++) {
                    float d = 0.02f + rng.nextFloat() * 0.03f;
                    float dmin = rng.nextFloat() * 0.02f;
                    for (int i = 0; i < 8; i++) scalesRaw[i] = 1 + rng.nextInt(8);
                    for (int i = 0; i < 256; i++) nibbles[i] = rng.nextInt(16);
                    buildQ4_KBlock(packed, (n * numBlocksPerRow + b) * BLOCK_Q4_K, d, dmin, scalesRaw, nibbles);
                }
            }
            DataType[][] pairs = new DataType[][]{
                {DataType.HALF, DataType.HALF},
                {DataType.HALF, DataType.FLOAT},
                {DataType.BFLOAT16, DataType.BFLOAT16},
                {DataType.BFLOAT16, DataType.FLOAT},
                {DataType.DOUBLE, DataType.DOUBLE}
            };
            try (INDArray packedArr = Nd4j.createFromArray(packed);
                 INDArray actF32 = Nd4j.rand(DataType.FLOAT, M, K).subi(0.5f);
                 INDArray deqW = Nd4j.exec(new GGMLDequantize(packedArr, QUANT_Q4_K, DataType.FLOAT, new long[]{N, K}))[0];
                 INDArray refF32 = actF32.mmul(deqW.transpose())) {
                float maxRef = Transforms.abs(refF32).maxNumber().floatValue();
                for (DataType[] pair : pairs) {
                    DataType actDt = pair[0];
                    DataType outDt = pair[1];
                    try (INDArray actCast = actF32.castTo(actDt);
                         INDArray out = GgmlQMatMul.exec(actCast, packedArr, QUANT_Q4_K, N, K,
                             GGMLDequantize.outputCode(outDt));
                         INDArray outF32 = out.castTo(DataType.FLOAT)) {
                        Assertions.assertEquals(outDt, out.dataType());
                        Assertions.assertArrayEquals(new long[]{M, N}, out.shape());
                        float maxAbs = Transforms.abs(outF32.sub(refF32)).maxNumber().floatValue();
                        float tol = (actDt == DataType.BFLOAT16 || outDt == DataType.BFLOAT16)
                            ? 0.03f : (actDt == DataType.HALF || outDt == DataType.HALF ? 0.01f : 1e-4f);
                        Assertions.assertTrue(maxAbs <= tol * Math.max(1.0f, maxRef),
                            String.format("Prefill dtype pair %s->%s mismatch: maxAbs=%.6f maxRef=%.6f",
                                actDt, outDt, maxAbs, maxRef));
                    }
                }
            }
        }

        // 3. Exact LFM2.5 FFN prefill shape [2048, 2048] x Q4_K [8192, 2048] + decode [1, 2048] timing sanity.
        {
            int M = 2048, K = 2048, N = 8192;
            int numBlocksPerRow = K / ELEMS_Q4_K;
            byte[] packed = new byte[N * numBlocksPerRow * BLOCK_Q4_K];
            int[] scalesRaw = {3, 2, 4, 1, 2, 3, 1, 2};
            int[] nibbles = new int[256];
            for (int i = 0; i < 256; i++) nibbles[i] = i & 0x0F;
            for (int n = 0; n < N; n++) {
                for (int b = 0; b < numBlocksPerRow; b++) {
                    buildQ4_KBlock(packed, (n * numBlocksPerRow + b) * BLOCK_Q4_K, 0.01f, 0.005f, scalesRaw, nibbles);
                }
            }
            try (INDArray packedArr = Nd4j.createFromArray(packed);
                 INDArray actPrefill = Nd4j.rand(DataType.FLOAT, M, K).subi(0.5f);
                 INDArray actDecode = Nd4j.rand(DataType.FLOAT, 1, K).subi(0.5f);
                 INDArray prefillOut = Nd4j.create(DataType.FLOAT, M, N);
                 INDArray decodeOut = Nd4j.create(DataType.FLOAT, 1, N);
                 INDArray deqW = Nd4j.exec(new GGMLDequantize(packedArr, QUANT_Q4_K, DataType.FLOAT, new long[]{N, K}))[0]) {
                GgmlQMatMul prefillOp = new GgmlQMatMul(actPrefill, packedArr, QUANT_Q4_K, N, K, GgmlQMatMul.OUTPUT_FLOAT32);
                prefillOp.addOutputArgument(prefillOut);
                GgmlQMatMul decodeOp = new GgmlQMatMul(actDecode, packedArr, QUANT_Q4_K, N, K, GgmlQMatMul.OUTPUT_FLOAT32);
                decodeOp.addOutputArgument(decodeOut);

                // Warmup + measure M=2048 prefill (5 iters, pre-allocated output)
                Nd4j.exec(prefillOp);
                Nd4j.getExecutioner().commit();
                long t0 = System.nanoTime();
                for (int it = 0; it < 5; it++) Nd4j.exec(prefillOp);
                Nd4j.getExecutioner().commit();
                double prefillMs = (System.nanoTime() - t0) / (5.0 * 1e6);

                // Warmup + measure pure cuBLAS reference on pre-dequantized weights
                INDArray deqWT = deqW.transpose();
                actPrefill.mmul(deqWT, prefillOut);
                Nd4j.getExecutioner().commit();
                long tc = System.nanoTime();
                for (int it = 0; it < 5; it++) actPrefill.mmul(deqWT, prefillOut);
                Nd4j.getExecutioner().commit();
                double cublasMs = (System.nanoTime() - tc) / (5.0 * 1e6);

                // Warmup + measure M=1 decode (20 iters, pre-allocated output)
                Nd4j.exec(decodeOp);
                Nd4j.getExecutioner().commit();
                long t1 = System.nanoTime();
                for (int it = 0; it < 20; it++) Nd4j.exec(decodeOp);
                Nd4j.getExecutioner().commit();
                double decodeMs = (System.nanoTime() - t1) / (20.0 * 1e6);

                // Re-run prefill once for accuracy check against deqW
                Nd4j.exec(prefillOp);
                Nd4j.getExecutioner().commit();

                log.info("Q4_K [2048x2048]x[8192x2048] prefill={} ms (pure cuBLAS={} ms), decode(M=1)={} ms",
                    String.format("%.2f", prefillMs), String.format("%.2f", cublasMs), String.format("%.3f", decodeMs));

                try (INDArray refDecode = actDecode.mmul(deqWT)) {
                    float maxAbs = Transforms.abs(decodeOut.sub(refDecode)).maxNumber().floatValue();
                    float maxRef = Transforms.abs(refDecode).maxNumber().floatValue();
                    Assertions.assertTrue(maxAbs <= 1e-3f * Math.max(1.0f, maxRef),
                        String.format("M=1 Q4_K decode mismatch: maxAbs=%.6f maxRef=%.6f", maxAbs, maxRef));
                }
            }
        }
    }

    @Test
    void testMultiRowDecodeM1M3M5M8AndSmallNParityAndThroughput() {
        int[] batchSizes = {1, 3, 5, 8};
        // 1. Q4_K [M, 4096] x [8192, 4096] (FLOAT + HALF activations)
        {
            int K = 4096, N = 8192;
            int numBlocksPerRow = K / ELEMS_Q4_K;
            byte[] packed = new byte[N * numBlocksPerRow * BLOCK_Q4_K];
            int[] scalesRaw = {3, 2, 4, 1, 2, 3, 1, 2};
            int[] nibbles = new int[256];
            for (int i = 0; i < 256; i++) nibbles[i] = (i * 7 + 3) & 0x0F;
            for (int n = 0; n < N; n++) {
                for (int b = 0; b < numBlocksPerRow; b++) {
                    buildQ4_KBlock(packed, (n * numBlocksPerRow + b) * BLOCK_Q4_K,
                            0.01f * (1 + (n & 3)), 0.005f, scalesRaw, nibbles);
                }
            }
            double weightMB = packed.length / (1024.0 * 1024.0);
            try (INDArray packedArr = Nd4j.createFromArray(packed);
                 INDArray deqW = Nd4j.exec(new GGMLDequantize(packedArr, QUANT_Q4_K, DataType.FLOAT, new long[]{N, K}))[0];
                 INDArray deqWT = deqW.transpose().dup('c')) {
                for (DataType actDt : new DataType[]{DataType.FLOAT, DataType.HALF}) {
                    for (int M : batchSizes) {
                        try (INDArray actF32 = Nd4j.rand(DataType.FLOAT, M, K).subi(0.5f);
                             INDArray act = actDt == DataType.FLOAT ? actF32.dup('c') : actF32.castTo(actDt);
                             INDArray out = Nd4j.create(actDt, M, N);
                             INDArray ref = act.castTo(DataType.FLOAT).mmul(deqWT)) {
                            GgmlQMatMul op = new GgmlQMatMul(act, packedArr, QUANT_Q4_K, N, K,
                                    GGMLDequantize.outputCode(actDt));
                            op.addOutputArgument(out);
                            for (int w = 0; w < 3; w++) Nd4j.exec(op);
                            Nd4j.getExecutioner().commit();
                            int iters = 30;
                            long t0 = System.nanoTime();
                            for (int it = 0; it < iters; it++) Nd4j.exec(op);
                            Nd4j.getExecutioner().commit();
                            double ms = (System.nanoTime() - t0) / (iters * 1e6);
                            double gbps = (weightMB / 1024.0) / (ms / 1000.0);
                            log.info("Q4_K [{}x{}]x[{}x{}] {} avg={} ms ({} GB/s)",
                                    M, K, N, K, actDt, String.format("%.3f", ms), String.format("%.1f", gbps));
                            try (INDArray outF32 = out.castTo(DataType.FLOAT)) {
                                float maxAbs = Transforms.abs(outF32.sub(ref)).maxNumber().floatValue();
                                float maxRef = Transforms.abs(ref).maxNumber().floatValue();
                                float tol = actDt == DataType.HALF ? 2e-2f : 1e-3f;
                                Assertions.assertTrue(maxAbs <= tol * Math.max(1.0f, maxRef),
                                        String.format("Q4_K M=%d %s mismatch: maxAbs=%.6f maxRef=%.6f",
                                                M, actDt, maxAbs, maxRef));
                            }
                        }
                    }
                }
            }
        }
        // 2. Small-N Q4_K [1, 4096] x [1024, 4096] (K-split occupancy target)
        {
            int M = 1, K = 4096, N = 1024;
            int numBlocksPerRow = K / ELEMS_Q4_K;
            byte[] packed = new byte[N * numBlocksPerRow * BLOCK_Q4_K];
            int[] scalesRaw = {3, 2, 4, 1, 2, 3, 1, 2};
            int[] nibbles = new int[256];
            for (int i = 0; i < 256; i++) nibbles[i] = (i * 5 + 1) & 0x0F;
            for (int n = 0; n < N; n++) {
                for (int b = 0; b < numBlocksPerRow; b++) {
                    buildQ4_KBlock(packed, (n * numBlocksPerRow + b) * BLOCK_Q4_K,
                            0.01f * (1 + (n & 3)), 0.005f, scalesRaw, nibbles);
                }
            }
            double weightMB = packed.length / (1024.0 * 1024.0);
            try (INDArray packedArr = Nd4j.createFromArray(packed);
                 INDArray deqW = Nd4j.exec(new GGMLDequantize(packedArr, QUANT_Q4_K, DataType.FLOAT, new long[]{N, K}))[0];
                 INDArray deqWT = deqW.transpose().dup('c');
                 INDArray act = Nd4j.rand(DataType.FLOAT, M, K).subi(0.5f);
                 INDArray out = Nd4j.create(DataType.FLOAT, M, N);
                 INDArray ref = act.mmul(deqWT)) {
                GgmlQMatMul op = new GgmlQMatMul(act, packedArr, QUANT_Q4_K, N, K, GgmlQMatMul.OUTPUT_FLOAT32);
                op.addOutputArgument(out);
                for (int w = 0; w < 5; w++) Nd4j.exec(op);
                Nd4j.getExecutioner().commit();
                int iters = 50;
                long t0 = System.nanoTime();
                for (int it = 0; it < iters; it++) Nd4j.exec(op);
                Nd4j.getExecutioner().commit();
                double ms = (System.nanoTime() - t0) / (iters * 1e6);
                double gbps = (weightMB / 1024.0) / (ms / 1000.0);
                log.info("Q4_K small-N [1x{}]x[{}x{}] FLOAT avg={} ms ({} GB/s)",
                        K, N, K, String.format("%.3f", ms), String.format("%.1f", gbps));
                float maxAbs = Transforms.abs(out.sub(ref)).maxNumber().floatValue();
                float maxRef = Transforms.abs(ref).maxNumber().floatValue();
                Assertions.assertTrue(maxAbs <= 1e-3f * Math.max(1.0f, maxRef),
                        String.format("Q4_K small-N mismatch: maxAbs=%.6f maxRef=%.6f", maxAbs, maxRef));
            }
        }
        // 3. Q6_K [M, 2048] x [8192, 2048] (M=1,5,8)
        {
            int K = 2048, N = 8192;
            int numBlocksPerRow = K / ELEMS_Q6_K;
            byte[] packed = new byte[N * numBlocksPerRow * BLOCK_Q6_K];
            int[] scales = new int[16];
            for (int i = 0; i < 16; i++) scales[i] = (i % 5) - 2;
            int[] quants = new int[256];
            for (int i = 0; i < 256; i++) quants[i] = (i % 63) - 31;
            for (int n = 0; n < N; n++) {
                for (int b = 0; b < numBlocksPerRow; b++) {
                    buildQ6_KBlock(packed, (n * numBlocksPerRow + b) * BLOCK_Q6_K, 0.01f, scales, quants);
                }
            }
            double weightMB = packed.length / (1024.0 * 1024.0);
            try (INDArray packedArr = Nd4j.createFromArray(packed);
                 INDArray deqW = Nd4j.exec(new GGMLDequantize(packedArr, QUANT_Q6_K, DataType.FLOAT, new long[]{N, K}))[0];
                 INDArray deqWT = deqW.transpose().dup('c')) {
                for (int M : new int[]{1, 5, 8}) {
                    try (INDArray act = Nd4j.rand(DataType.FLOAT, M, K).subi(0.5f);
                         INDArray out = Nd4j.create(DataType.FLOAT, M, N);
                         INDArray ref = act.mmul(deqWT)) {
                        GgmlQMatMul op = new GgmlQMatMul(act, packedArr, QUANT_Q6_K, N, K, GgmlQMatMul.OUTPUT_FLOAT32);
                        op.addOutputArgument(out);
                        for (int w = 0; w < 3; w++) Nd4j.exec(op);
                        Nd4j.getExecutioner().commit();
                        int iters = 30;
                        long t0 = System.nanoTime();
                        for (int it = 0; it < iters; it++) Nd4j.exec(op);
                        Nd4j.getExecutioner().commit();
                        double ms = (System.nanoTime() - t0) / (iters * 1e6);
                        double gbps = (weightMB / 1024.0) / (ms / 1000.0);
                        log.info("Q6_K [{}x{}]x[{}x{}] FLOAT avg={} ms ({} GB/s)",
                                M, K, N, K, String.format("%.3f", ms), String.format("%.1f", gbps));
                        float maxAbs = Transforms.abs(out.sub(ref)).maxNumber().floatValue();
                        float maxRef = Transforms.abs(ref).maxNumber().floatValue();
                        Assertions.assertTrue(maxAbs <= 1e-3f * Math.max(1.0f, maxRef),
                                String.format("Q6_K M=%d mismatch: maxAbs=%.6f maxRef=%.6f", M, maxAbs, maxRef));
                    }
                }
            }
        }
    }

    @Test
    void testBlasDisabledExactSerialFallback() {
        boolean prevBlas = Nd4j.getEnvironment().isEnableBlas();
        Nd4j.getEnvironment().setEnableBlas(false);
        try {
            runQ8_0Test(33, 256, 64, false, DataType.FLOAT);
            runQ4KTest(33, 256, 64, false, DataType.FLOAT);
            runQ6KTest(33, 256, 64, false, DataType.FLOAT);
        } finally {
            Nd4j.getEnvironment().setEnableBlas(prevBlas);
        }
    }

    /**
     * Round 125 parity gate for vectorized 4x-unrolled Q5_K & 4-block Q8_0 warp decode
     * and 4-warp K-split decode kernels (both BF16->BF16 and BF16->FP32, plus tail blocks).
     */
    @Test
    void testRound125Q5KAndQ8_0VectorizedWarpAndSplitK() {
        java.util.Random rng = new java.util.Random(1252026L);

        // 1. Q5_K (qType=9, bpb=176, epb=256): SplitK (N=64, K=3072), 4x-Warp (N=2560, K=3072),
        //    plus tail super-blocks (K=1280 = 5 blocks = 4 + 1) and BM=4 (M=4, K=512, N=64).
        int[][] q5Cases = {
                {1, 3072,   64},  // ggmlQMatMulQ5KSplitKKernel (M=1, N<=2048, numBlocks=12)
                {1, 3072, 2560},  // ggmlQMatMulQ5KWarpKernel BM=1 4x-unrolled (numBlocks=12)
                {1, 1280, 2560},  // ggmlQMatMulQ5KWarpKernel BM=1 with 4 + 1 tail super-block
                {4,  512,   64},  // ggmlQMatMulQ5KWarpKernel BM=4
        };
        for (int[] c : q5Cases) {
            int M = c[0], K = c[1], N = c[2];
            int numBlocks = K / 256;
            byte[] raw = new byte[N * numBlocks * 176];
            rng.nextBytes(raw);
            for (int b = 0; b < N * numBlocks; b++) {
                int off = b * 176;
                raw[off]     = 0x00; raw[off + 1] = 0x18; // d ~ 0.0039
                raw[off + 2] = 0x00; raw[off + 3] = 0x18; // dmin ~ 0.0039
            }
            try (INDArray wU8 = Nd4j.createFromArray(raw);
                 INDArray wF = Nd4j.exec(new GGMLDequantize(wU8, 9, DataType.FLOAT, new long[]{N, K}))[0];
                 INDArray wFT = wF.transpose().dup('c')) {
                for (int outCode : new int[]{GgmlQMatMul.OUTPUT_BFLOAT16, GgmlQMatMul.OUTPUT_FLOAT32}) {
                    try (INDArray x = Nd4j.rand(DataType.FLOAT, M, K).sub(0.5f).mul(0.25f).castTo(DataType.BFLOAT16);
                         INDArray ref = x.castTo(DataType.FLOAT).mmul(wFT);
                         INDArray got = Nd4j.exec(new GgmlQMatMul(x, wU8, 9, N, K, outCode))[0]) {
                        Assertions.assertFalse(got.isNaN().any(), "Q5_K NaN M=" + M + " K=" + K + " N=" + N + " out=" + outCode);
                        double maxAbs = Transforms.abs(got.castTo(DataType.FLOAT).sub(ref)).maxNumber().doubleValue();
                        double maxRef = Math.max(1.0, Transforms.abs(ref).maxNumber().doubleValue());
                        double tol = (outCode == GgmlQMatMul.OUTPUT_BFLOAT16) ? 1.5e-2 : 2e-3;
                        Assertions.assertTrue(maxAbs / maxRef < tol,
                                String.format("Q5_K M=%d K=%d N=%d out=%d relErr=%.6f (maxAbs=%.6f maxRef=%.6f)",
                                        M, K, N, outCode, maxAbs / maxRef, maxAbs, maxRef));
                    }
                }
            }
        }

        // 2. Q8_0 (qType=4, bpb=34, epb=32): SplitK (N=768, K=3072 and tail K=1056=33 blocks),
        //    4-block Warp (N=2560, K=3072 and tail K=160=5 blocks), and BM=4.
        int[][] q8Cases = {
                {1, 3072,  768},  // ggmlQMatMulQ8_0SplitKKernel (numBlocks=96)
                {1, 1056,  128},  // ggmlQMatMulQ8_0SplitKKernel with 33 = 8*4 + 1 tail block
                {1, 3072, 2560},  // ggmlQMatMulQ8_0WarpKernel BM=1 8-block unroll (numBlocks=96)
                {1,  160, 2560},  // ggmlQMatMulQ8_0WarpKernel BM=1 with 5 = 4 + 1 tail block
                {4,  512,   64},  // ggmlQMatMulQ8_0WarpKernel BM=4
        };
        for (int[] c : q8Cases) {
            int M = c[0], K = c[1], N = c[2];
            int numBlocks = K / 32;
            byte[] raw = new byte[N * numBlocks * 34];
            rng.nextBytes(raw);
            for (int b = 0; b < N * numBlocks; b++) {
                int off = b * 34;
                raw[off] = 0x00; raw[off + 1] = 0x18; // d ~ 0.0039
            }
            try (INDArray wU8 = Nd4j.createFromArray(raw);
                 INDArray wF = Nd4j.exec(new GGMLDequantize(wU8, QUANT_Q8_0, DataType.FLOAT, new long[]{N, K}))[0];
                 INDArray wFT = wF.transpose().dup('c')) {
                for (int outCode : new int[]{GgmlQMatMul.OUTPUT_BFLOAT16, GgmlQMatMul.OUTPUT_FLOAT32}) {
                    try (INDArray x = Nd4j.rand(DataType.FLOAT, M, K).sub(0.5f).mul(0.25f).castTo(DataType.BFLOAT16);
                         INDArray ref = x.castTo(DataType.FLOAT).mmul(wFT);
                         INDArray got = Nd4j.exec(new GgmlQMatMul(x, wU8, QUANT_Q8_0, N, K, outCode))[0]) {
                        Assertions.assertFalse(got.isNaN().any(), "Q8_0 NaN M=" + M + " K=" + K + " N=" + N + " out=" + outCode);
                        double maxAbs = Transforms.abs(got.castTo(DataType.FLOAT).sub(ref)).maxNumber().doubleValue();
                        double maxRef = Math.max(1.0, Transforms.abs(ref).maxNumber().doubleValue());
                        double tol = (outCode == GgmlQMatMul.OUTPUT_BFLOAT16) ? 1.5e-2 : 2e-3;
                        Assertions.assertTrue(maxAbs / maxRef < tol,
                                String.format("Q8_0 M=%d K=%d N=%d out=%d relErr=%.6f (maxAbs=%.6f maxRef=%.6f)",
                                        M, K, N, outCode, maxAbs / maxRef, maxAbs, maxRef));
                    }
                }
            }
        }
    }
}
