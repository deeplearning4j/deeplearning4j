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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Exhaustive parity &amp; end-to-end GQA attention tests for NVFP4 (block-16 E2M1 + UE4M3 scale,
 * {@code KVQuantFormat::NVFP4 = 4}, Basalt PRs #3693 / #3489 / #2708) across CPU and CUDA backends.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class Nvfp4KvCacheParityTest extends BaseNd4jTestWithBackends {

    private static final int KV_FORMAT_INT4 = 3;
    private static final int KV_FORMAT_NVFP4 = 4;

    private static final float[] E2M1_LUT = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    private static float decodeE4m3Unsigned(int rawByte) {
        int b = rawByte & 0xFF;
        int sign = (b >> 7) & 1;
        int exp = (b >> 3) & 0xF;
        int mant = b & 0x7;
        if (exp == 0xF && mant == 0x7) {
            return Float.NaN;
        }
        float val;
        if (exp == 0) {
            val = (float) Math.scalb((double) mant / 8.0, -6);
        } else {
            val = (float) Math.scalb(1.0 + (double) mant / 8.0, exp - 7);
        }
        return sign != 0 ? -val : val;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Exhaustive 65,536 (byte, E4M3 scale) bit-exact NVFP4 dequantize parity (Basalt #3693)")
    public void testExhaustive65536PairsBitExact(Nd4jBackend backend) {
        // Test all 256 packed bytes x 127 finite non-negative E4M3 scales (32,512 pairs -> 65,024 outputs)
        // plus negative scales / NaNs: 256 rows x 256 elements (16 blocks per row -> 128 + 16 = 144 bytes/row)
        final int numRows = 256;
        final int rowLen = 256; // 16 blocks of 16 elements
        final int packedBytes = rowLen / 2;
        final int numBlocks = rowLen / 16;
        final int codeBytes = packedBytes + numBlocks;

        // Pack 256 rows x 16 blocks: every (scaleByte in 0..255, packedByte in 0..255) pair appears!
        byte[] raw = new byte[numRows * codeBytes];
        for (int scaleIdx = 0; scaleIdx < 256; scaleIdx++) {
            int rowOff = scaleIdx * codeBytes;
            for (int j = 0; j < packedBytes; j++) {
                // Sweep packed bytes 0..127 in first 128 bytes of scaleIdx row, and 128..255 in second pass below
                raw[rowOff + j] = (byte) (j & 0xFF);
            }
            for (int blk = 0; blk < numBlocks; blk++) {
                raw[rowOff + packedBytes + blk] = (byte) (scaleIdx & 0xFF);
            }
        }

        // Run both halves of packed bytes (0..127 and 128..255) -> all 65,536 (packedByte, scaleByte) pairs!
        for (int half = 0; half < 2; half++) {
            if (half == 1) {
                for (int scaleIdx = 0; scaleIdx < 256; scaleIdx++) {
                    int rowOff = scaleIdx * codeBytes;
                    for (int j = 0; j < packedBytes; j++) {
                        raw[rowOff + j] = (byte) ((128 + j) & 0xFF);
                    }
                }
            }
            INDArray quant = Nd4j.createFromArray(raw).reshape(numRows, codeBytes);
            INDArray scales = Nd4j.ones(DataType.FLOAT, numRows);
            INDArray out = Nd4j.create(DataType.FLOAT, numRows, rowLen);

            DynamicCustomOp deq = DynamicCustomOp.builder("kv_cache_dequantize")
                    .addInputs(quant, scales)
                    .addOutputs(out)
                    .addIntegerArguments(KV_FORMAT_NVFP4, rowLen)
                    .build();
            Nd4j.getExecutioner().exec(deq);

            float[] actual = out.toFloatVector();
            for (int scaleIdx = 0; scaleIdx < 256; scaleIdx++) {
                float refScale = decodeE4m3Unsigned(scaleIdx);
                for (int j = 0; j < packedBytes; j++) {
                    int packed = (half * 128 + j) & 0xFF;
                    float refEven = E2M1_LUT[packed & 0xF] * refScale;
                    float refOdd = E2M1_LUT[(packed >> 4) & 0xF] * refScale;
                    float gotEven = actual[scaleIdx * rowLen + 2 * j];
                    float gotOdd = actual[scaleIdx * rowLen + 2 * j + 1];
                    if (Float.isNaN(refEven)) {
                        assertTrue(Float.isNaN(gotEven), "Expected NaN for scaleByte=" + scaleIdx + " packed=" + packed);
                    } else {
                        assertEquals(refEven, gotEven, 0.0f,
                                "Bit-exact mismatch (even) for scaleByte=" + scaleIdx + " packed=" + packed);
                    }
                    if (Float.isNaN(refOdd)) {
                        assertTrue(Float.isNaN(gotOdd), "Expected NaN for scaleByte=" + scaleIdx + " packed=" + packed);
                    } else {
                        assertEquals(refOdd, gotOdd, 0.0f,
                                "Bit-exact mismatch (odd) for scaleByte=" + scaleIdx + " packed=" + packed);
                    }
                }
            }
            quant.close();
            scales.close();
            out.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("NVFP4 KV cache beats linear INT4 on outlier channels and matches dot_product_attention_v2")
    public void testNvfp4QuantizeOutlierAccuracyAndAttention(Nd4jBackend backend) {
        final int batch = 1;
        final int seqLen = 8;
        final int kvHeads = 2;
        final int qHeads = 4;
        final int headDim = 128; // 72 code bytes + 4 inline scale bytes = 76 bytes (vs 132 INT8 / 256 FP16)
        final int codeBytes = (headDim + 1) / 2 + (headDim + 15) / 16;
        assertEquals(72, codeBytes);

        Random rng = new Random(20261230L);
        float[] kData = new float[batch * seqLen * kvHeads * headDim];
        float[] vData = new float[batch * seqLen * kvHeads * headDim];
        for (int i = 0; i < kData.length; i++) {
            // Mix normal channels (~0.5) with one strong outlier block (~80.0) per row
            int d = i % headDim;
            float amp = (d < 16) ? 80.0f : 0.5f;
            kData[i] = (float) (rng.nextGaussian() * amp);
            vData[i] = (float) (rng.nextGaussian() * amp);
        }

        INDArray kFloat = Nd4j.create(kData, new long[]{batch, seqLen, kvHeads, headDim}, DataType.FLOAT);
        INDArray vFloat = Nd4j.create(vData, new long[]{batch, seqLen, kvHeads, headDim}, DataType.FLOAT);

        // Quantize with NVFP4 (separate scales) and compare reconstruction RMSE vs linear INT4
        INDArray kNv = Nd4j.create(DataType.INT8, batch, seqLen, kvHeads, codeBytes);
        INDArray kNvScales = Nd4j.create(DataType.FLOAT, batch, seqLen, kvHeads);
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                .addInputs(kFloat).addOutputs(kNv, kNvScales)
                .addIntegerArguments(KV_FORMAT_NVFP4).build());

        INDArray kNvDeq = Nd4j.create(DataType.FLOAT, batch, seqLen, kvHeads, headDim);
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_dequantize")
                .addInputs(kNv, kNvScales).addOutputs(kNvDeq)
                .addIntegerArguments(KV_FORMAT_NVFP4, headDim).build());

        INDArray kInt4 = Nd4j.create(DataType.INT8, batch, seqLen, kvHeads, headDim / 2);
        INDArray kInt4Scales = Nd4j.create(DataType.FLOAT, batch, seqLen, kvHeads);
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                .addInputs(kFloat).addOutputs(kInt4, kInt4Scales)
                .addIntegerArguments(KV_FORMAT_INT4).build());

        INDArray kInt4Deq = Nd4j.create(DataType.FLOAT, batch, seqLen, kvHeads, headDim);
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_dequantize")
                .addInputs(kInt4, kInt4Scales).addOutputs(kInt4Deq)
                .addIntegerArguments(KV_FORMAT_INT4, headDim).build());

        // On non-outlier tail channels [16..128), NVFP4's per-16-element UE4M3 scales crush per-row INT4!
        double nvTailErr = 0.0;
        double int4TailErr = 0.0;
        float[] kNvArr = kNvDeq.toFloatVector();
        float[] kInt4Arr = kInt4Deq.toFloatVector();
        for (int i = 0; i < kData.length; i++) {
            if ((i % headDim) >= 16) {
                double eNv = kNvArr[i] - kData[i];
                double eI4 = kInt4Arr[i] - kData[i];
                nvTailErr += eNv * eNv;
                int4TailErr += eI4 * eI4;
            }
        }
        assertTrue(nvTailErr < int4TailErr * 0.25,
                "NVFP4 tail channel MSE (" + nvTailErr + ") must be >4x better than linear INT4 (" + int4TailErr + ")");

        // End-to-end dot_product_attention_v2 row-inline NVFP4 KV cache decode parity vs dequantized float reference
        INDArray kInline = Nd4j.create(DataType.INT8, batch, seqLen, kvHeads, codeBytes + 4);
        INDArray vInline = Nd4j.create(DataType.INT8, batch, seqLen, kvHeads, codeBytes + 4);
        INDArray dummyScK = Nd4j.create(DataType.FLOAT, 1);
        INDArray dummyScV = Nd4j.create(DataType.FLOAT, 1);
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                .addInputs(kFloat).addOutputs(kInline, dummyScK)
                .addIntegerArguments(KV_FORMAT_NVFP4, 1).build());
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                .addInputs(vFloat).addOutputs(vInline, dummyScV)
                .addIntegerArguments(KV_FORMAT_NVFP4, 1).build());

        INDArray vNvDeq = Nd4j.create(DataType.FLOAT, batch, seqLen, kvHeads, headDim);
        INDArray vNvSep = Nd4j.create(DataType.INT8, batch, seqLen, kvHeads, codeBytes);
        INDArray vNvSc = Nd4j.create(DataType.FLOAT, batch, seqLen, kvHeads);
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                .addInputs(vFloat).addOutputs(vNvSep, vNvSc)
                .addIntegerArguments(KV_FORMAT_NVFP4).build());
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_dequantize")
                .addInputs(vNvSep, vNvSc).addOutputs(vNvDeq)
                .addIntegerArguments(KV_FORMAT_NVFP4, headDim).build());

        INDArray q = Nd4j.randn(DataType.FLOAT, batch, 1, qHeads, headDim).muli(0.05f);
        INDArray curK = Nd4j.randn(DataType.FLOAT, batch, 1, kvHeads, headDim).muli(0.05f);
        INDArray curV = Nd4j.randn(DataType.FLOAT, batch, 1, kvHeads, headDim).muli(0.05f);
        INDArray cachePos = Nd4j.scalar(DataType.INT64, seqLen - 1);

        INDArray outNvfp4 = Nd4j.create(DataType.FLOAT, batch, 1, qHeads, headDim);
        // dot_product_attention_v2 input order is (Q, V, K, qMask, vMask, keyCache, valueCache, cachePos).
        DynamicCustomOp dpaNvfp4 = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(q, curV, curK, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT),
                        kInline, vInline, cachePos)
                .addOutputs(outNvfp4)
                .addFloatingPointArguments(1.0 / Math.sqrt(headDim))
                .addBooleanArguments(true)
                .addIntegerArguments(0, KV_FORMAT_NVFP4)
                .build();
        Nd4j.getExecutioner().exec(dpaNvfp4);

        // Compare against float reference over the dequantized history [0..seqLen-2] + current float row [seqLen-1]
        INDArray kRef = kNvDeq.dup();
        INDArray vRef = vNvDeq.dup();
        kRef.slice(0).putSlice(seqLen - 1, curK.slice(0).slice(0));
        vRef.slice(0).putSlice(seqLen - 1, curV.slice(0).slice(0));

        INDArray outRef = Nd4j.create(DataType.FLOAT, batch, 1, qHeads, headDim);
        DynamicCustomOp dpaRef = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(q, vRef, kRef)
                .addOutputs(outRef)
                .addFloatingPointArguments(1.0 / Math.sqrt(headDim))
                .addBooleanArguments(false)
                .build();
        Nd4j.getExecutioner().exec(dpaRef);

        double maxDiff = Transforms.abs(outNvfp4.sub(outRef)).maxNumber().doubleValue();
        assertTrue(maxDiff < 1e-3, "NVFP4 dot_product_attention_v2 maxDiff vs float deq ref = " + maxDiff);

        kFloat.close(); vFloat.close(); kNv.close(); kNvScales.close(); kNvDeq.close();
        kInt4.close(); kInt4Scales.close(); kInt4Deq.close(); kInline.close(); vInline.close();
        dummyScK.close(); dummyScV.close(); vNvDeq.close(); vNvSep.close(); vNvSc.close();
        q.close(); curK.close(); curV.close(); cachePos.close(); outNvfp4.close();
        kRef.close(); vRef.close(); outRef.close();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("WaveFit INT4 & NVFP4 long-context Split-KV decode parity across headDim 64/128/256")
    public void testInt4AndNvfp4SplitKvLongContextParity(Nd4jBackend backend) {
        int[][] shapes = new int[][]{
                {1, 1024, 8, 2, 64},
                {1, 2048, 8, 2, 128},
                {1, 1024, 8, 2, 256},
                {2, 2048, 8, 2, 128},
        };
        int[] formats = new int[]{KV_FORMAT_INT4, KV_FORMAT_NVFP4};
        for (int fmt : formats) {
            for (int sIdx = 0; sIdx < shapes.length; sIdx++) {
                int batch = shapes[sIdx][0];
                int seqLen = shapes[sIdx][1];
                int qHeads = shapes[sIdx][2];
                int kvHeads = shapes[sIdx][3];
                int headDim = shapes[sIdx][4];
                int codeBytes = (fmt == KV_FORMAT_NVFP4) ? (headDim / 2 + headDim / 16) : (headDim / 2);

                Nd4j.getRandom().setSeed(20270101L + fmt * 97L + sIdx * 13L);
                INDArray kFloat = Nd4j.randn(DataType.FLOAT, batch, seqLen, kvHeads, headDim).muli(0.25f);
                INDArray vFloat = Nd4j.randn(DataType.FLOAT, batch, seqLen, kvHeads, headDim).muli(0.25f);

                // Row-inline quantized cache (codeBytes + 4 bytes trailing float scale)
                INDArray kInline = Nd4j.create(DataType.INT8, batch, seqLen, kvHeads, codeBytes + 4);
                INDArray vInline = Nd4j.create(DataType.INT8, batch, seqLen, kvHeads, codeBytes + 4);
                INDArray dummyScK = Nd4j.create(DataType.FLOAT, 1);
                INDArray dummyScV = Nd4j.create(DataType.FLOAT, 1);
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                        .addInputs(kFloat).addOutputs(kInline, dummyScK)
                        .addIntegerArguments(fmt, 1).build());
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                        .addInputs(vFloat).addOutputs(vInline, dummyScV)
                        .addIntegerArguments(fmt, 1).build());

                // Separate-scale dequantization for exact float reference
                INDArray kSep = Nd4j.create(DataType.INT8, batch, seqLen, kvHeads, codeBytes);
                INDArray kSc = Nd4j.create(DataType.FLOAT, batch, seqLen, kvHeads);
                INDArray kDeq = Nd4j.create(DataType.FLOAT, batch, seqLen, kvHeads, headDim);
                INDArray vSep = Nd4j.create(DataType.INT8, batch, seqLen, kvHeads, codeBytes);
                INDArray vSc = Nd4j.create(DataType.FLOAT, batch, seqLen, kvHeads);
                INDArray vDeq = Nd4j.create(DataType.FLOAT, batch, seqLen, kvHeads, headDim);
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                        .addInputs(kFloat).addOutputs(kSep, kSc).addIntegerArguments(fmt).build());
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_dequantize")
                        .addInputs(kSep, kSc).addOutputs(kDeq).addIntegerArguments(fmt, headDim).build());
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                        .addInputs(vFloat).addOutputs(vSep, vSc).addIntegerArguments(fmt).build());
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_dequantize")
                        .addInputs(vSep, vSc).addOutputs(vDeq).addIntegerArguments(fmt, headDim).build());

                INDArray q = Nd4j.randn(DataType.FLOAT, batch, 1, qHeads, headDim).muli(0.1f);
                INDArray curK = Nd4j.randn(DataType.FLOAT, batch, 1, kvHeads, headDim).muli(0.1f);
                INDArray curV = Nd4j.randn(DataType.FLOAT, batch, 1, kvHeads, headDim).muli(0.1f);
                INDArray cachePos = Nd4j.scalar(DataType.INT64, seqLen - 1);
                INDArray emptyMask = Nd4j.empty(DataType.FLOAT);

                INDArray outQuant = Nd4j.create(DataType.FLOAT, batch, 1, qHeads, headDim);
                long t0 = System.nanoTime();
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("dot_product_attention_v2")
                        .addInputs(q, curV, curK, emptyMask, emptyMask, kInline, vInline, cachePos)
                        .addOutputs(outQuant)
                        .addFloatingPointArguments(1.0 / Math.sqrt(headDim))
                        .addBooleanArguments(true)
                        .addIntegerArguments(0, fmt)
                        .build());
                double quantMs = (System.nanoTime() - t0) / 1e6;

                INDArray kRef = kDeq.dup();
                INDArray vRef = vDeq.dup();
                for (int b = 0; b < batch; b++) {
                    kRef.slice(b).putSlice(seqLen - 1, curK.slice(b).slice(0));
                    vRef.slice(b).putSlice(seqLen - 1, curV.slice(b).slice(0));
                }
                INDArray outRef = Nd4j.create(DataType.FLOAT, batch, 1, qHeads, headDim);
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("dot_product_attention_v2")
                        .addInputs(q, vRef, kRef)
                        .addOutputs(outRef)
                        .addFloatingPointArguments(1.0 / Math.sqrt(headDim))
                        .addBooleanArguments(false)
                        .build());

                double maxDiff = Transforms.abs(outQuant.sub(outRef)).maxNumber().doubleValue();
                System.out.printf("[WAVEFIT-SPLITKV] backend=%s fmt=%d batch=%d seqKV=%d qH=%d kvH=%d d=%d timeMs=%.3f maxDiff=%.6e%n",
                        backend.getClass().getSimpleName(), fmt, batch, seqLen, qHeads, kvHeads, headDim, quantMs, maxDiff);
                assertTrue(Double.isFinite(maxDiff) && maxDiff < 1e-3,
                        "Split-KV quantized decode mismatch for fmt=" + fmt + " d=" + headDim + " seqKV=" + seqLen + ": maxDiff=" + maxDiff);

                kFloat.close(); vFloat.close(); kInline.close(); vInline.close();
                dummyScK.close(); dummyScV.close(); kSep.close(); kSc.close(); kDeq.close();
                vSep.close(); vSc.close(); vDeq.close(); q.close(); curK.close(); curV.close();
                cachePos.close(); outQuant.close(); kRef.close(); vRef.close(); outRef.close();
            }
        }
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
