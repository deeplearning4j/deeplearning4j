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

import org.bytedeco.javacpp.BytePointer;
import org.eclipse.deeplearning4j.safetensors.ModelOptNvfp4Quantizer;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptFp8Linear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptNvfp4Linear;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit and CUDA/DSP integration tests for {@link MtpDraftLmHeadQuantizer}:
 * bit-parity with {@link ModelOptNvfp4Quantizer}, lossless target-logits preservation,
 * idempotency, opt-out control, and realistic lm_head cosine/top-1 accuracy.
 */
public class TestMtpDraftLmHeadQuantizer {

    private static byte[] rawBytes(INDArray arr) {
        Nd4j.getAffinityManager().ensureLocation(arr, AffinityManager.Location.HOST);
        int len = Math.toIntExact(arr.data().length() * arr.data().getElementSize());
        byte[] out = new byte[len];
        new BytePointer(arr.data().pointer()).capacity(len).get(out);
        return out;
    }

    private static INDArray createRawFp8(byte[] codes, long rows, long cols) {
        INDArray arr = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{rows, cols}, 'c');
        new BytePointer(arr.data().pointer()).capacity(codes.length).put(codes);
        Nd4j.getAffinityManager().tagLocation(arr, AffinityManager.Location.HOST);
        return arr;
    }

    @Test
    public void testBitIdenticalToModelOptNvfp4Quantizer() {
        final int rows = 136; // crosses CHUNK_ROWS=64 boundary (3 chunks)
        final int cols = 128; // 8 NVFP4 blocks per row
        Random rng = new Random(20261220L);
        byte[] fp8Codes = new byte[rows * cols];
        for (int i = 0; i < fp8Codes.length; i++) {
            // Avoid E4M3 NaN (0x7F / 0xFF); include zeros and full dynamic range.
            int mag = (i % 47 == 0) ? 0 : rng.nextInt(127);
            int sign = rng.nextBoolean() ? 0x80 : 0;
            fp8Codes[i] = (byte) (sign | mag);
        }
        // Force an all-zero block (mixing +0.0 and -0.0 codes) to verify zero-block & negative-zero bit-identity.
        for (int k = 0; k < 16; k++) {
            fp8Codes[17 * cols + 32 + k] = (k % 2 == 0) ? (byte) 0x00 : (byte) 0x80;
        }
        // Force a block mixing -0.0 (0x80) and tiny negative nonzero (-2^-9 = 0x81) to pin sign-bit rules.
        fp8Codes[18 * cols + 32] = (byte) 0x80;
        fp8Codes[18 * cols + 33] = (byte) 0x81;

        // Case 1: per-channel FLOAT32 scales
        float[] chScales = new float[rows];
        for (int r = 0; r < rows; r++) {
            chScales[r] = 0.0005f + rng.nextFloat() * 0.05f;
        }
        try (INDArray wFp8 = createRawFp8(fp8Codes, rows, cols);
             INDArray scaleCh = Nd4j.createFromArray(chScales);
             INDArray wFloat = wFp8.castTo(DataType.FLOAT).mul(scaleCh.reshape(rows, 1))) {

            ModelOptNvfp4Quantizer.Quantized ref = ModelOptNvfp4Quantizer.quantize(wFloat);
            MtpDraftLmHeadQuantizer.QuantizedResult fast =
                    MtpDraftLmHeadQuantizer.quantizeFp8WeightOnly(wFp8, scaleCh);
            try {
                assertEquals(ref.globalScale.getFloat(0), fast.globalScale.getFloat(0), 0.0f,
                        "Per-channel globalScale must be bit-identical");
                assertArrayEquals(rawBytes(ref.blockScales), rawBytes(fast.blockScales),
                        "Per-channel blockScales must be bit-identical");
                assertArrayEquals(rawBytes(ref.packed), rawBytes(fast.packed),
                        "Per-channel packed nibbles must be bit-identical");
            } finally {
                ref.packed.close();
                ref.blockScales.close();
                ref.globalScale.close();
                fast.packed.close();
                fast.blockScales.close();
                fast.globalScale.close();
            }
        }

        // Case 2: per-tensor scalar FLOAT32 scale
        try (INDArray wFp8 = createRawFp8(fp8Codes, rows, cols);
             INDArray scaleScalar = Nd4j.scalar(DataType.FLOAT, 0.0137f);
             INDArray wFloat = wFp8.castTo(DataType.FLOAT).mul(0.0137f)) {

            ModelOptNvfp4Quantizer.Quantized ref = ModelOptNvfp4Quantizer.quantize(wFloat);
            MtpDraftLmHeadQuantizer.QuantizedResult fast =
                    MtpDraftLmHeadQuantizer.quantizeFp8WeightOnly(wFp8, scaleScalar);
            try {
                assertEquals(ref.globalScale.getFloat(0), fast.globalScale.getFloat(0), 0.0f,
                        "Per-tensor globalScale must be bit-identical");
                assertArrayEquals(rawBytes(ref.blockScales), rawBytes(fast.blockScales),
                        "Per-tensor blockScales must be bit-identical");
                assertArrayEquals(rawBytes(ref.packed), rawBytes(fast.packed),
                        "Per-tensor packed nibbles must be bit-identical");
            } finally {
                ref.packed.close();
                ref.blockScales.close();
                ref.globalScale.close();
                fast.packed.close();
                fast.blockScales.close();
                fast.globalScale.close();
            }
        }
    }

    @Test
    public void testRewireBundledMtpGraphPreservesExactTargetFp8AndRunsDsp() {
        final int vocab = 256;
        final int hidden = 128;
        Random rng = new Random(42L);
        byte[] fp8Codes = new byte[vocab * hidden];
        for (int i = 0; i < fp8Codes.length; i++) {
            int mag = 0x10 + rng.nextInt(0x50);
            fp8Codes[i] = (byte) ((rng.nextBoolean() ? 0x80 : 0) | mag);
        }
        float[] chScales = new float[vocab];
        for (int r = 0; r < vocab; r++) {
            chScales[r] = 0.002f + rng.nextFloat() * 0.01f;
        }

        String prevProp = System.getProperty(MtpDraftLmHeadQuantizer.SYS_PROP);
        try {
            SameDiff sd = SameDiff.create();
            SDVariable targetH = sd.placeHolder("target_h", DataType.BFLOAT16, -1, -1, hidden);
            SDVariable mtpH = sd.placeHolder("mtp_h", DataType.BFLOAT16, -1, -1, hidden);
            SDVariable lmHeadW = sd.var("lm_head.weight", createRawFp8(fp8Codes, vocab, hidden));
            SDVariable lmHeadScale = sd.constant("lm_head.weight.__fp8_block_scale__", Nd4j.createFromArray(chScales));

            SDVariable logits = sd.updateVariableNameAndReference(
                    new ModelOptFp8Linear(sd, targetH, lmHeadW, lmHeadScale, true).outputVariable(),
                    "logits");
            SDVariable mtpLogits = sd.updateVariableNameAndReference(
                    new ModelOptFp8Linear(sd, mtpH, lmHeadW, lmHeadScale, true).outputVariable(),
                    "mtp_logits");
            assertNotNull(logits);
            assertNotNull(mtpLogits);

            // Baseline target logits before rewrite
            float[] xVals = new float[hidden];
            for (int i = 0; i < hidden; i++) xVals[i] = (float) (rng.nextGaussian() * 0.5);
            INDArray xIn = Nd4j.create(xVals, new long[]{1, 1, hidden}, DataType.FLOAT).castTo(DataType.BFLOAT16);

            Map<String, INDArray> before = sd.output(
                    Map.of("target_h", xIn, "mtp_h", xIn), "logits", "mtp_logits");
            float[] targetBefore = before.get("logits").data().asFloat();
            float[] mtpBefore = before.get("mtp_logits").data().asFloat();
            assertArrayEquals(targetBefore, mtpBefore, 0.0f, "Before rewrite both heads share exact FP8 lm_head");

            // Opt-out check
            System.setProperty(MtpDraftLmHeadQuantizer.SYS_PROP, "false");
            assertFalse(MtpDraftLmHeadQuantizer.maybeOptimize(sd, "mtp_logits"),
                    "Opt-out must leave mtp_logits untouched");
            assertTrue(sd.getVariableOutputOp("mtp_logits") instanceof ModelOptFp8Linear);

            // Force rewrite
            System.setProperty(MtpDraftLmHeadQuantizer.SYS_PROP, "force");
            assertTrue(MtpDraftLmHeadQuantizer.maybeOptimize(sd, "mtp_logits"),
                    "Force rewrite must convert mtp_logits to ModelOptNvfp4Linear");
            assertFalse(MtpDraftLmHeadQuantizer.maybeOptimize(sd, "mtp_logits"),
                    "Second call must be idempotent");

            assertTrue(sd.getVariableOutputOp("logits") instanceof ModelOptFp8Linear,
                    "Target verify logits MUST remain untouched ModelOptFp8Linear");
            assertTrue(sd.getVariableOutputOp("mtp_logits") instanceof ModelOptNvfp4Linear,
                    "MTP draft logits must now be ModelOptNvfp4Linear");

            // Verify eager execution: target logits bit-identical, MTP logits high cosine similarity
            Map<String, INDArray> afterEager = sd.output(
                    Map.of("target_h", xIn, "mtp_h", xIn), "logits", "mtp_logits");
            float[] targetAfter = afterEager.get("logits").data().asFloat();
            float[] mtpAfter = afterEager.get("mtp_logits").data().asFloat();
            assertArrayEquals(targetBefore, targetAfter, 0.0f,
                    "Target logits must remain bit-identical after MTP draft rewrite");
            double cos = cosine(mtpBefore, mtpAfter);
            assertTrue(cos > 0.99, "NVFP4 draft logits cosine similarity too low: " + cos);

            // Verify DSP compilation & execution of the rewritten MTP branch
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> afterDsp = sd.output(
                    Collections.singletonMap("mtp_h", xIn), "mtp_logits");
            float[] mtpDsp = afterDsp.get("mtp_logits").data().asFloat();
            assertTrue(cosine(mtpAfter, mtpDsp) > 0.9999,
                    "DSP execution of rewritten mtp_logits must match eager");

            before.values().forEach(INDArray::close);
            afterEager.values().forEach(INDArray::close);
            afterDsp.values().forEach(INDArray::close);
            xIn.close();
            sd.close();
        } finally {
            if (prevProp == null) {
                System.clearProperty(MtpDraftLmHeadQuantizer.SYS_PROP);
            } else {
                System.setProperty(MtpDraftLmHeadQuantizer.SYS_PROP, prevProp);
            }
        }
    }

    @Test
    public void testRealisticLmHeadQuantizeAccuracyAndSpeed() {
        // Realistic Qwen3.8 hidden=5120 width with 16384 vocab rows (84 MB FP8 -> 47 MB NVFP4).
        final int vocab = 16384;
        final int hidden = 5120;
        Random rng = new Random(12345L);
        byte[] fp8Codes = new byte[vocab * hidden];
        for (int i = 0; i < fp8Codes.length; i++) {
            // Biased toward realistic normal-like magnitudes (codes 0x08..0x48)
            int mag = 0x08 + rng.nextInt(0x40);
            fp8Codes[i] = (byte) ((rng.nextBoolean() ? 0x80 : 0) | mag);
        }
        float[] chScales = new float[vocab];
        for (int r = 0; r < vocab; r++) {
            chScales[r] = 0.001f + rng.nextFloat() * 0.004f;
        }
        float[] xVals = new float[hidden];
        for (int i = 0; i < hidden; i++) {
            xVals[i] = (float) (rng.nextGaussian() * 0.25);
        }

        try (INDArray wFp8 = createRawFp8(fp8Codes, vocab, hidden);
             INDArray scaleCh = Nd4j.createFromArray(chScales);
             INDArray x = Nd4j.create(xVals, new long[]{1, 1, hidden}, DataType.FLOAT).castTo(DataType.BFLOAT16)) {

            long t0 = System.nanoTime();
            MtpDraftLmHeadQuantizer.QuantizedResult q =
                    MtpDraftLmHeadQuantizer.quantizeFp8WeightOnly(wFp8, scaleCh);
            long quantMs = (System.nanoTime() - t0) / 1_000_000L;

            try {
                INDArray zFp8 = Nd4j.exec(new ModelOptFp8Linear(x, wFp8, scaleCh, true))[0];
                INDArray zNvfp4 = Nd4j.exec(new ModelOptNvfp4Linear(x, q.packed, q.blockScales, q.globalScale, true))[0];
                try {
                    float[] fp8Logits = zFp8.data().asFloat();
                    float[] nvfp4Logits = zNvfp4.data().asFloat();
                    double cos = cosine(fp8Logits, nvfp4Logits);
                    int fp8Argmax = argmax(fp8Logits);
                    int nvfp4Argmax = argmax(nvfp4Logits);
                    System.out.printf("Realistic [16384x5120] quantMs=%d cosine=%.6f fp8Argmax=%d nvfp4Argmax=%d%n",
                            quantMs, cos, fp8Argmax, nvfp4Argmax);
                    assertTrue(cos > 0.985, "Cosine similarity on [16384x5120] too low: " + cos);
                } finally {
                    zFp8.close();
                    zNvfp4.close();
                }
            } finally {
                q.packed.close();
                q.blockScales.close();
                q.globalScale.close();
            }
        }
    }

    @Test
    public void testEncodeE4m3BitExactAtAllBoundaries() {
        float[] posValues = new float[127];
        for (int code = 0; code < 127; code++) {
            int exp = code >>> 3;
            int mant = code & 7;
            posValues[code] = (exp == 0)
                    ? Math.scalb((float) mant, -9)
                    : Math.scalb(1.0f + mant / 8.0f, exp - 7);
        }
        java.util.function.Function<Float, Integer> refEncode = value -> {
            int low = 0, high = posValues.length - 1;
            while (high - low > 1) {
                int mid = (low + high) >>> 1;
                if (posValues[mid] <= value) low = mid;
                else high = mid;
            }
            float below = value - posValues[low];
            float above = posValues[high] - value;
            if (below < above) return low;
            if (above < below) return high;
            return (low & 1) == 0 ? low : high;
        };

        for (int i = 0; i < 127; i++) {
            float v = posValues[i];
            assertEquals(i, MtpDraftLmHeadQuantizer.encodeE4m3(v), "Exact E4M3 value mismatch at code=" + i);
            if (v > 0.0f) {
                float dn = Math.nextDown(v);
                assertEquals(refEncode.apply(dn), MtpDraftLmHeadQuantizer.encodeE4m3(dn), "nextDown mismatch at code=" + i);
            }
            float up = Math.nextUp(v);
            if (up < 464.0f) {
                assertEquals(refEncode.apply(up), MtpDraftLmHeadQuantizer.encodeE4m3(up), "nextUp mismatch at code=" + i);
            }
            if (i + 1 < 127) {
                float mid = 0.5f * (posValues[i] + posValues[i + 1]);
                for (float probe : new float[]{Math.nextDown(mid), mid, Math.nextUp(mid)}) {
                    assertEquals(refEncode.apply(probe), MtpDraftLmHeadQuantizer.encodeE4m3(probe),
                            "Midpoint mismatch between " + i + " and " + (i + 1) + " probe=" + probe);
                }
            }
        }
        float nearLimit = Math.nextDown(464.0f);
        assertEquals(126, MtpDraftLmHeadQuantizer.encodeE4m3(nearLimit));

        Random rng = new Random(20261221L);
        for (int i = 0; i < 100_000; i++) {
            float v = (i % 5 == 0) ? rng.nextFloat() * 0.03f : rng.nextFloat() * 463.99f;
            assertEquals(refEncode.apply(v), MtpDraftLmHeadQuantizer.encodeE4m3(v),
                    "Random E4M3 mismatch at v=" + v);
        }
    }

    @Test
    public void testNativeFp8ToNvfp4BitExactParityWithCpu() {
        final int rows = 128;
        final int cols = 256;
        Random rng = new Random(2026122101L);
        byte[] fp8Codes = new byte[rows * cols];
        for (int i = 0; i < fp8Codes.length; i++) {
            int mag = rng.nextInt(0x7F);
            fp8Codes[i] = (byte) ((rng.nextBoolean() ? 0x80 : 0) | mag);
        }
        // Inject exact edge cases: +0.0 (0x00), -0.0 (0x80), tiny negative (0x81), all-zero block, subnormals
        Arrays.fill(fp8Codes, 0, 16, (byte) 0x00);
        Arrays.fill(fp8Codes, 16, 32, (byte) 0x80);
        fp8Codes[32] = (byte) 0x80;
        fp8Codes[33] = (byte) 0x81;
        fp8Codes[34] = (byte) 0x01;
        fp8Codes[35] = (byte) 0x7E;
        fp8Codes[36] = (byte) 0xFE;

        float[] chScales = new float[rows];
        for (int r = 0; r < rows; r++) {
            chScales[r] = 0.0005f + rng.nextFloat() * 0.05f;
        }

        try (INDArray wFp8 = createRawFp8(fp8Codes, rows, cols);
             INDArray scaleTensor = Nd4j.create(new float[]{0.023f}, new long[]{1}, DataType.FLOAT);
             INDArray scaleCh = Nd4j.create(chScales, new long[]{rows, 1}, DataType.FLOAT)) {

            for (INDArray sc : new INDArray[]{scaleTensor, scaleCh}) {
                MtpDraftLmHeadQuantizer.QuantizedResult cpu =
                        MtpDraftLmHeadQuantizer.quantizeFp8WeightOnlyCpu(wFp8, sc);
                INDArray natPacked = Nd4j.createUninitialized(DataType.UBYTE, new long[]{rows, cols / 2}, 'c');
                INDArray natScales = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{rows, cols / 16}, 'c');
                INDArray natGlobal = Nd4j.createUninitialized(DataType.FLOAT, new long[0], 'c');
                try {
                    Nd4j.exec(org.nd4j.linalg.api.ops.DynamicCustomOp.builder("modelopt_fp8_to_nvfp4")
                            .addInputs(wFp8, sc)
                            .addOutputs(natPacked, natScales, natGlobal)
                            .build());
                    assertEquals(cpu.globalScale.getFloat(0), natGlobal.getFloat(0), 0.0f,
                            "globalScale must be bit-identical (scaleLen=" + sc.length() + ")");
                    assertArrayEquals(readRawBytes(cpu.blockScales), readRawBytes(natScales),
                            "blockScales must be bit-identical (scaleLen=" + sc.length() + ")");
                    assertArrayEquals(readRawBytes(cpu.packed), readRawBytes(natPacked),
                            "packed NVFP4 nibbles must be bit-identical (scaleLen=" + sc.length() + ")");
                } finally {
                    cpu.packed.close();
                    cpu.blockScales.close();
                    cpu.globalScale.close();
                    natPacked.close();
                    natScales.close();
                    natGlobal.close();
                }
            }

            // Verify NaN rejection on native op
            byte[] nanCodes = fp8Codes.clone();
            nanCodes[77] = (byte) 0x7F;
            try (INDArray wNan = createRawFp8(nanCodes, rows, cols)) {
                assertThrows(IllegalArgumentException.class,
                        () -> MtpDraftLmHeadQuantizer.quantizeFp8WeightOnly(wNan, scaleCh),
                        "NaN FP8 weight must be rejected");
            }
        }
    }

    @Test
    public void testRound183Bf16DraftNvfp4AndTargetQ8WithLastPosSharing() {
        final int vocab = 256;
        final int hidden = 128;
        final int seqLen = 8;
        Random rng = new Random(2026123101L);
        float[] wData = new float[vocab * hidden];
        for (int i = 0; i < wData.length; i++) {
            wData[i] = (float) (rng.nextGaussian() * 0.08);
        }
        float[] xData = new float[seqLen * hidden];
        for (int i = 0; i < xData.length; i++) {
            xData[i] = (float) (rng.nextGaussian() * 0.5);
        }
        float[] xLastData = new float[hidden];
        System.arraycopy(xData, (seqLen - 1) * hidden, xLastData, 0, hidden);

        String prevDraftProp = System.getProperty(MtpDraftLmHeadQuantizer.SYS_PROP);
        String prevQ8Prop = System.getProperty(MtpDraftLmHeadQuantizer.Q8_TARGET_SYS_PROP);
        System.setProperty(MtpDraftLmHeadQuantizer.SYS_PROP, "force");
        System.setProperty(MtpDraftLmHeadQuantizer.Q8_TARGET_SYS_PROP, "force");
        try (INDArray wBf16 = Nd4j.create(wData, new long[]{vocab, hidden}, DataType.BFLOAT16);
             INDArray xBf16 = Nd4j.create(xData, new long[]{1, seqLen, hidden}, DataType.BFLOAT16);
             INDArray xLastBf16 = Nd4j.create(xLastData, new long[]{1, 1, hidden}, DataType.BFLOAT16)) {

            SameDiff sd = SameDiff.create();
            org.nd4j.autodiff.samediff.SDVariable xIn = sd.placeHolder("x", DataType.BFLOAT16, 1, seqLen, hidden);
            org.nd4j.autodiff.samediff.SDVariable xLastIn = sd.placeHolder("x_last", DataType.BFLOAT16, 1, 1, hidden);
            org.nd4j.autodiff.samediff.SDVariable wVar = sd.var("lm_head.weight", wBf16.dup());

            // 1. DFlash2 draft logits: Mmul(x, lm_head.weight, transposeB=true, FLOAT)
            org.nd4j.linalg.api.blas.params.MMulTranspose tB =
                    org.nd4j.linalg.api.blas.params.MMulTranspose.builder().transposeB(true).build();
            new org.nd4j.linalg.api.ops.impl.reduce.Mmul(
                    sd, xIn, wVar, tB, org.nd4j.linalg.api.ops.impl.reduce.Mmul.Arithmetic.LEGACY, DataType.FLOAT)
                    .outputVariable().rename("dflash_draft_logits");

            // 2. Target lm_logits & lm_logits_last: Mmul(x, permute(lm_head.weight, 1, 0), allFalse, FLOAT)
            org.nd4j.autodiff.samediff.SDVariable wT = wVar.permute(1, 0);
            new org.nd4j.linalg.api.ops.impl.reduce.Mmul(
                    sd, xIn, wT, org.nd4j.linalg.api.blas.params.MMulTranspose.allFalse(),
                    org.nd4j.linalg.api.ops.impl.reduce.Mmul.Arithmetic.LEGACY, DataType.FLOAT)
                    .outputVariable().rename("lm_logits");
            new org.nd4j.linalg.api.ops.impl.reduce.Mmul(
                    sd, xLastIn, wT, org.nd4j.linalg.api.blas.params.MMulTranspose.allFalse(),
                    org.nd4j.linalg.api.ops.impl.reduce.Mmul.Arithmetic.LEGACY, DataType.FLOAT)
                    .outputVariable().rename("lm_logits_last");

            java.util.Map<String, INDArray> feed = new java.util.HashMap<>();
            feed.put("x", xBf16);
            feed.put("x_last", xLastBf16);
            java.util.Map<String, INDArray> refOut = sd.output(
                    feed, "dflash_draft_logits", "lm_logits", "lm_logits_last");
            float[] refDraft = refOut.get("dflash_draft_logits").data().asFloat();
            float[] refTarget = refOut.get("lm_logits").data().asFloat();
            float[] refLast = refOut.get("lm_logits_last").data().asFloat();
            refOut.values().forEach(INDArray::close);

            // Rewrite draft -> NVFP4, then target lm_logits (+ shared lm_logits_last) -> Q8_0
            assertTrue(MtpDraftLmHeadQuantizer.maybeOptimize(sd, "dflash_draft_logits"),
                    "dflash_draft_logits BF16->NVFP4 rewrite must succeed");
            assertTrue(MtpDraftLmHeadQuantizer.maybeOptimizeTargetLmHeadToQ8(sd, "lm_logits"),
                    "lm_logits BF16->Q8_0 rewrite must succeed");

            assertTrue(sd.getOps().get(sd.getVariables().get("dflash_draft_logits").getOutputOfOp()).getOp()
                            instanceof org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptNvfp4Linear,
                    "dflash_draft_logits must be ModelOptNvfp4Linear");
            org.nd4j.autodiff.samediff.internal.SameDiffOp lmOp =
                    sd.getOps().get(sd.getVariables().get("lm_logits").getOutputOfOp());
            org.nd4j.autodiff.samediff.internal.SameDiffOp lastOp =
                    sd.getOps().get(sd.getVariables().get("lm_logits_last").getOutputOfOp());
            assertTrue(lmOp.getOp() instanceof org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul,
                    "lm_logits must be GgmlQMatMul");
            assertTrue(lastOp.getOp() instanceof org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul,
                    "lm_logits_last must be GgmlQMatMul");
            assertEquals(MtpDraftLmHeadQuantizer.TARGET_Q8_WEIGHT_VAR, lmOp.getInputsToOp().get(1));
            assertEquals(MtpDraftLmHeadQuantizer.TARGET_Q8_WEIGHT_VAR, lastOp.getInputsToOp().get(1),
                    "lm_logits_last must share TARGET_Q8_WEIGHT_VAR with lm_logits");

            java.util.Map<String, INDArray> optOut = sd.output(
                    feed, "dflash_draft_logits", "lm_logits", "lm_logits_last");
            float[] optDraft = optOut.get("dflash_draft_logits").data().asFloat();
            float[] optTarget = optOut.get("lm_logits").data().asFloat();
            float[] optLast = optOut.get("lm_logits_last").data().asFloat();
            optOut.values().forEach(INDArray::close);

            assertTrue(cosine(refDraft, optDraft) > 0.990,
                    "NVFP4 draft logits cosine too low: " + cosine(refDraft, optDraft));
            assertTrue(cosine(refTarget, optTarget) > 0.9995,
                    "Q8_0 target logits cosine too low: " + cosine(refTarget, optTarget));
            assertTrue(cosine(refLast, optLast) > 0.9995,
                    "Q8_0 lm_logits_last cosine too low: " + cosine(refLast, optLast));
            for (int t = 0; t < seqLen; t++) {
                float[] rRow = Arrays.copyOfRange(refTarget, t * vocab, (t + 1) * vocab);
                float[] oRow = Arrays.copyOfRange(optTarget, t * vocab, (t + 1) * vocab);
                assertEquals(argmax(rRow), argmax(oRow), "Q8_0 argmax mismatch at seq pos " + t);
            }
            assertEquals(argmax(refLast), argmax(optLast), "Q8_0 lm_logits_last argmax mismatch");
            sd.close();
        } finally {
            if (prevDraftProp == null) System.clearProperty(MtpDraftLmHeadQuantizer.SYS_PROP);
            else System.setProperty(MtpDraftLmHeadQuantizer.SYS_PROP, prevDraftProp);
            if (prevQ8Prop == null) System.clearProperty(MtpDraftLmHeadQuantizer.Q8_TARGET_SYS_PROP);
            else System.setProperty(MtpDraftLmHeadQuantizer.Q8_TARGET_SYS_PROP, prevQ8Prop);
        }
    }

    private static byte[] readRawBytes(INDArray arr) {
        Nd4j.getAffinityManager().ensureLocation(arr, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
        int n = Math.toIntExact(arr.length());
        byte[] out = new byte[n];
        new org.bytedeco.javacpp.BytePointer(arr.data().pointer()).capacity(n).get(out, 0, n);
        return out;
    }

    private static double cosine(float[] a, float[] b) {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.length; i++) {
            dot += (double) a[i] * b[i];
            na += (double) a[i] * a[i];
            nb += (double) b[i] * b[i];
        }
        return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
    }

    private static int argmax(float[] a) {
        int best = 0;
        for (int i = 1; i < a.length; i++) {
            if (a[i] > a[best]) best = i;
        }
        return best;
    }
}
