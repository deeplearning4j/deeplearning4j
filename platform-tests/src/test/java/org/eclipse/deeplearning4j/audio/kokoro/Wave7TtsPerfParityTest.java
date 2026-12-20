/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.audio.kokoro;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.same.Ceil;
import org.nd4j.linalg.api.ops.impl.transforms.same.Floor;
import org.nd4j.linalg.api.ops.impl.transforms.same.NativeTransformSameOp;
import org.nd4j.linalg.api.ops.impl.transforms.same.Round;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Cos;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Rint;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sin;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Wave 7 TTS CPU micro-benchmarks and bit-exact parity tests for hot Kokoro and Piper operators:
 * row-broadcast binary ops, STFT, quantized 1D deconv2d, scalar reduce_min/reduce_max (NaN-first),
 * and 1D image_resize.
 */
public class Wave7TtsPerfParityTest {

    @Test
    void testRowBroadcastMultiplyAddSubtractDivideParityAndTiming() {
        int c = 128;
        int t = 9720;
        try (INDArray bigC = Nd4j.linspace(-2.0, 2.0, (long) c * t, DataType.FLOAT).reshape('c', 1, c, t);
             INDArray vecC = Nd4j.linspace(0.5, 1.5, c, DataType.FLOAT).reshape('c', 1, c, 1);
             INDArray vecF = vecC.dup('f')) {

            float[] bigData = bigC.data().asFloat();
            float[] vecData = vecC.data().asFloat();

            String[] ops = {"multiply", "add", "subtract", "divide"};
            for (String op : ops) {
                for (int orderCase = 0; orderCase < 3; orderCase++) {
                    INDArray a = (orderCase == 0) ? bigC : (orderCase == 1 ? vecC : vecF);
                    INDArray b = (orderCase == 0) ? vecC : bigC;
                    String label = (orderCase == 0) ? "bigC_op_vecC" : (orderCase == 1 ? "vecC_op_bigC" : "vecF_op_bigC");
                    INDArray out = null;
                    for (int it = 0; it < 3; it++) {
                        if (out != null) out.close();
                        DynamicCustomOp cop = DynamicCustomOp.builder(op).addInputs(a, b).build();
                        long t0 = System.nanoTime();
                        INDArray[] res = Nd4j.exec(cop);
                        long us = (System.nanoTime() - t0) / 1000L;
                        out = res[0];
                        if (it == 2) {
                            System.out.printf("ROW_BCAST %-8s %-14s -> outOrder=%s outStrides=%s time=%d us%n",
                                    op, label, out.ordering(), Arrays.toString(out.stride()), us);
                        }
                    }
                    assertEquals((long) c * t, out.length());
                    float[] got = out.dup('c').data().asFloat();
                    float maxDiff = 0.0f;
                    for (int ch = 0; ch < c; ch++) {
                        float v = vecData[ch];
                        int base = ch * t;
                        for (int j = 0; j < t; j += 97) {
                            float x = bigData[base + j];
                            float lhs = (orderCase == 0) ? x : v;
                            float rhs = (orderCase == 0) ? v : x;
                            float exp;
                            switch (op) {
                                case "multiply": exp = lhs * rhs; break;
                                case "add":      exp = lhs + rhs; break;
                                case "subtract": exp = lhs - rhs; break;
                                default:         exp = lhs / rhs; break;
                            }
                            float diff = Math.abs(got[base + j] - exp);
                            if (diff > maxDiff) maxDiff = diff;
                        }
                    }
                    assertTrue(maxDiff <= 1e-6f,
                            "Row-broadcast parity mismatch for " + op + " (" + label + "): maxDiff=" + maxDiff);
                    out.close();
                }
            }
        }
    }

    @Test
    void testKokoroStftTimingAndParity() {
        // 1) Exact parity check against manual DFT on non-multiple-of-8 frame count (19 frames, windowed & unwindowed)
        int frameLen = 20;
        int frameStep = 5;
        int smallFrames = 19;
        int smallSigLen = (smallFrames - 1) * frameStep + frameLen;
        int numBins = frameLen / 2 + 1;
        float[] sigArr = new float[smallSigLen];
        for (int i = 0; i < smallSigLen; i++) {
            sigArr[i] = (float) Math.sin(0.17 * i) + 0.3f * (float) Math.cos(0.41 * i);
        }
        float[] winArr = new float[frameLen];
        for (int n = 0; n < frameLen; n++) {
            winArr[n] = (float) (0.5 - 0.5 * Math.cos(2.0 * Math.PI * n / frameLen));
        }

        try (INDArray sig = Nd4j.create(sigArr, new long[]{1, smallSigLen}, DataType.FLOAT);
             INDArray step = Nd4j.scalar(DataType.INT32, frameStep);
             INDArray win = Nd4j.create(winArr, new long[]{frameLen}, DataType.FLOAT);
             INDArray fLen = Nd4j.scalar(DataType.INT32, frameLen)) {

            for (boolean useWindow : new boolean[]{true, false}) {
                DynamicCustomOp.DynamicCustomOpsBuilder b = DynamicCustomOp.builder("stft")
                        .addInputs(sig, step);
                if (useWindow) {
                    b.addInputs(win, fLen);
                } else {
                    b.addInputs(Nd4j.ones(DataType.FLOAT, frameLen), fLen);
                }
                INDArray[] res = Nd4j.exec(b.addIntegerArguments(1).build());
                try (INDArray out = res[0]) {
                    assertEquals(4, out.rank());
                    assertEquals(smallFrames, out.size(1));
                    assertEquals(numBins, out.size(2));
                    assertEquals(2, out.size(3));

                    float[] got = out.dup('c').data().asFloat();
                    float maxDiff = 0.0f;
                    for (int f = 0; f < smallFrames; f++) {
                        int base = f * frameStep;
                        for (int k = 0; k < numBins; k++) {
                            float re = 0.0f;
                            float im = 0.0f;
                            for (int n = 0; n < frameLen; n++) {
                                float sample = sigArr[base + n] * (useWindow ? winArr[n] : 1.0f);
                                float angle = (float) (-2.0 * Math.PI * k * n / frameLen);
                                re += sample * (float) Math.cos(angle);
                                im += sample * (float) Math.sin(angle);
                            }
                            int idx = (f * numBins + k) * 2;
                            maxDiff = Math.max(maxDiff, Math.abs(got[idx] - re));
                            maxDiff = Math.max(maxDiff, Math.abs(got[idx + 1] - im));
                        }
                    }
                    assertTrue(maxDiff <= 1e-5f,
                            "STFT parity mismatch (useWindow=" + useWindow + "): maxDiff=" + maxDiff);
                }
            }
        }

        // 2) Kokoro STFT timing: [1, 48620], frameStep=5, frameLength=20, onesided=1 -> [1, 9721, 11, 2]
        int sigLen = 48620;
        try (INDArray sig = Nd4j.linspace(-1.0, 1.0, sigLen, DataType.FLOAT).reshape('c', 1, sigLen);
             INDArray step = Nd4j.scalar(DataType.INT32, 5);
             INDArray win = Nd4j.linspace(0.1, 1.0, 20, DataType.FLOAT);
             INDArray fLen = Nd4j.scalar(DataType.INT32, 20)) {
            INDArray out = null;
            for (int it = 0; it < 3; it++) {
                if (out != null) out.close();
                DynamicCustomOp stft = DynamicCustomOp.builder("stft")
                        .addInputs(sig, step, win, fLen)
                        .addIntegerArguments(1)
                        .build();
                long t0 = System.nanoTime();
                INDArray[] res = Nd4j.exec(stft);
                long us = (System.nanoTime() - t0) / 1000L;
                out = res[0];
                if (it == 2) {
                    System.out.printf("STFT [1,%d] n_fft=20 hop=5 -> shape=%s time=%d us%n",
                            sigLen, Arrays.toString(out.shape()), us);
                }
            }
            assertTrue(out.rank() == 4 && out.size(1) == 9721 && out.size(2) == 11 && out.size(3) == 2);
            out.close();
        }
    }

    @Test
    void testQuantizedDeconv1dParityAndTiming() {
        // 1) Bit-exact parity across UINT8/INT8, oC=1 (istft) & oC=16 (ups), with/without bias, pW=0 & pW=5
        verifyQuantizedDeconv1dCase(DataType.UINT8, 1, 22, 1, 37, 20, 5, 0, false);
        verifyQuantizedDeconv1dCase(DataType.UINT8, 1, 22, 1, 37, 20, 5, 5, true);
        verifyQuantizedDeconv1dCase(DataType.INT8, 2, 16, 16, 41, 12, 6, 3, true);
        verifyQuantizedDeconv1dCase(DataType.UINT8, 1, 32, 12, 29, 10, 5, 2, false);

        // 2) Kokoro INT8 vs FP32 vs FP32xHALF (.sdz) deconv2d timing across iSTFT, ups.0, and ups.1
        benchDeconv1d("iSTFT", 22, 1, 9721, 20, 5, 0);
        benchDeconv1d("ups.0", 512, 256, 240, 20, 10, 5);
        benchDeconv1d("ups.1", 256, 128, 2400, 12, 6, 3);
    }

    @Test
    void testDeconv1dPrimeFactorOutputWidthsAndWeightCacheSafety() {
        // Prime-factor oW cases where upstream oneDNN 3.8.1 brgemm_convolution_bwd_strided_t
        // collapsed iw_block to 20 and spent ~280-297 ms cold / ~26.4 ms warm:
        //   iW=14281 -> oW=71420 (20 * 3571)
        //   iW=14401 -> oW=72020 (260 * 277)
        //   iW=14521 -> oW=72620 (20 * 3631)
        //   Piper slot=5759: iW=37504 -> oW=150016 (512 * 293)
        verifyDeconv1dWFormat0ParityAndColdWarm("iSTFT-71420", 22, 1, 14281, 20, 5, 0, false);
        verifyDeconv1dWFormat0ParityAndColdWarm("iSTFT-72020", 22, 1, 14401, 20, 5, 0, false);
        verifyDeconv1dWFormat0ParityAndColdWarm("iSTFT-72620", 22, 1, 14521, 20, 5, 0, false);
        verifyDeconv1dWFormat0ParityAndColdWarm("piper-150016", 64, 32, 37504, 8, 4, 2, true);
        verifyDeconv1dWFormat0F16ColdWarmAndMutationSafety("ups0-f16-w0", 512, 256, 240, 20, 10, 5);
    }

    private static void verifyDeconv1dWFormat0ParityAndColdWarm(
            String label, int iC, int oC, int iW, int kW, int sW, int pW, boolean withBias) {
        Environment env = Nd4j.getEnvironment();
        boolean prevHelpers = env.helpersAllowed();
        try (INDArray x = Nd4j.linspace(-1.0, 1.0, (long) iC * iW, DataType.FLOAT).reshape('c', 1, iC, 1, iW);
             INDArray w = Nd4j.linspace(-0.25, 0.25, (long) kW * oC * iC, DataType.FLOAT).reshape('c', 1, kW, oC, iC);
             INDArray b = withBias ? Nd4j.linspace(-0.1, 0.1, oC, DataType.FLOAT) : null) {
            INDArray refOut = null;
            INDArray helperOut = null;
            try {
                env.allowHelpers(false);
                DynamicCustomOp.DynamicCustomOpsBuilder refBuilder = DynamicCustomOp.builder("deconv2d")
                        .addInputs(withBias ? new INDArray[]{x, w, b} : new INDArray[]{x, w})
                        .addIntegerArguments(1, kW, 1, sW, 0, pW, 1, 1, 0, 0, 0);
                refOut = Nd4j.exec(refBuilder.build())[0];

                env.allowHelpers(true);
                long coldUs = 0;
                long warmUs = 0;
                for (int it = 0; it < 3; it++) {
                    if (helperOut != null) helperOut.close();
                    DynamicCustomOp.DynamicCustomOpsBuilder hBuilder = DynamicCustomOp.builder("deconv2d")
                            .addInputs(withBias ? new INDArray[]{x, w, b} : new INDArray[]{x, w})
                            .addIntegerArguments(1, kW, 1, sW, 0, pW, 1, 1, 0, 0, 0);
                    long t0 = System.nanoTime();
                    helperOut = Nd4j.exec(hBuilder.build())[0];
                    long us = (System.nanoTime() - t0) / 1000L;
                    if (it == 0) coldUs = us;
                    if (it == 2) warmUs = us;
                }
                System.out.printf("DECONV1D_W0 %-12s shape=%s cold=%d us warm=%d us%n",
                        label, Arrays.toString(helperOut.shape()), coldUs, warmUs);

                float[] ref = refOut.dup('c').data().asFloat();
                float[] got = helperOut.dup('c').data().asFloat();
                assertEquals(ref.length, got.length, label + " length mismatch");
                float maxRel = 0.0f;
                for (int idx = 0; idx < ref.length; idx += 7) {
                    float denom = Math.max(1.0f, Math.abs(ref[idx]));
                    float rel = Math.abs(ref[idx] - got[idx]) / denom;
                    if (rel > maxRel) maxRel = rel;
                }
                assertTrue(maxRel <= 1e-4f, label + " helper vs native mismatch: maxRel=" + maxRel);

                // In-place weight mutation safety: scale w in-place and confirm cached weights refresh
                w.muli(2.0f);
                DynamicCustomOp.DynamicCustomOpsBuilder mutBuilder = DynamicCustomOp.builder("deconv2d")
                        .addInputs(withBias ? new INDArray[]{x, w, b} : new INDArray[]{x, w})
                        .addIntegerArguments(1, kW, 1, sW, 0, pW, 1, 1, 0, 0, 0);
                try (INDArray mutOut = Nd4j.exec(mutBuilder.build())[0]) {
                    env.allowHelpers(false);
                    DynamicCustomOp.DynamicCustomOpsBuilder refMutBuilder = DynamicCustomOp.builder("deconv2d")
                            .addInputs(withBias ? new INDArray[]{x, w, b} : new INDArray[]{x, w})
                            .addIntegerArguments(1, kW, 1, sW, 0, pW, 1, 1, 0, 0, 0);
                    try (INDArray refMutOut = Nd4j.exec(refMutBuilder.build())[0]) {
                        float[] r2 = refMutOut.dup('c').data().asFloat();
                        float[] g2 = mutOut.dup('c').data().asFloat();
                        float maxRel2 = 0.0f;
                        for (int idx = 0; idx < r2.length; idx += 19) {
                            float rel = Math.abs(r2[idx] - g2[idx]) / Math.max(1.0f, Math.abs(r2[idx]));
                            if (rel > maxRel2) maxRel2 = rel;
                        }
                        assertTrue(maxRel2 <= 1e-4f, label + " stale weight cache after mutation: maxRel=" + maxRel2);
                    }
                }
            } finally {
                env.allowHelpers(prevHelpers);
                if (refOut != null) refOut.close();
                if (helperOut != null) helperOut.close();
            }
        }
    }

    private static void verifyDeconv1dWFormat0F16ColdWarmAndMutationSafety(
            String label, int iC, int oC, int iW, int kW, int sW, int pW) {
        try (INDArray x = Nd4j.linspace(-1.0, 1.0, (long) iC * iW, DataType.FLOAT).reshape('c', 1, iC, 1, iW);
             INDArray wF32 = Nd4j.linspace(-0.25, 0.25, (long) kW * oC * iC, DataType.FLOAT).reshape('c', 1, kW, oC, iC);
             INDArray wHalf = wF32.castTo(DataType.HALF);
             INDArray wHalfF32 = wHalf.castTo(DataType.FLOAT);
             INDArray b = Nd4j.linspace(-0.1, 0.1, oC, DataType.FLOAT)) {
            DynamicCustomOp refOp = DynamicCustomOp.builder("deconv2d")
                    .addInputs(x, wHalfF32, b)
                    .addIntegerArguments(1, kW, 1, sW, 0, pW, 1, 1, 0, 0, 0)
                    .build();
            try (INDArray refOut = Nd4j.exec(refOp)[0]) {
                long coldUs = 0;
                long warmUs = 0;
                INDArray gotOut = null;
                try {
                    for (int it = 0; it < 3; it++) {
                        if (gotOut != null) gotOut.close();
                        DynamicCustomOp op = DynamicCustomOp.builder("deconv2d")
                                .addInputs(x, wHalf, b)
                                .addIntegerArguments(1, kW, 1, sW, 0, pW, 1, 1, 0, 0, 0)
                                .build();
                        long t0 = System.nanoTime();
                        gotOut = Nd4j.exec(op)[0];
                        long us = (System.nanoTime() - t0) / 1000L;
                        if (it == 0) coldUs = us;
                        if (it == 2) warmUs = us;
                    }
                    System.out.printf("DECONV1D_W0_F16 %-12s shape=%s cold=%d us warm=%d us%n",
                            label, Arrays.toString(gotOut.shape()), coldUs, warmUs);
                    float[] ref = refOut.dup('c').data().asFloat();
                    float[] got = gotOut.dup('c').data().asFloat();
                    float maxRel = 0.0f;
                    for (int idx = 0; idx < ref.length; idx += 17) {
                        float rel = Math.abs(ref[idx] - got[idx]) / Math.max(1.0f, Math.abs(ref[idx]));
                        if (rel > maxRel) maxRel = rel;
                    }
                    assertTrue(maxRel <= 5e-4f, label + " F32xF16 wFormat=0 mismatch: maxRel=" + maxRel);

                    // Mutate HALF weights in-place and confirm widened cache refreshes
                    wHalf.negi();
                    try (INDArray wHalfMutF32 = wHalf.castTo(DataType.FLOAT);
                         INDArray mutOut = Nd4j.exec(DynamicCustomOp.builder("deconv2d")
                                 .addInputs(x, wHalf, b)
                                 .addIntegerArguments(1, kW, 1, sW, 0, pW, 1, 1, 0, 0, 0)
                                 .build())[0];
                         INDArray refMutOut = Nd4j.exec(DynamicCustomOp.builder("deconv2d")
                                 .addInputs(x, wHalfMutF32, b)
                                 .addIntegerArguments(1, kW, 1, sW, 0, pW, 1, 1, 0, 0, 0)
                                 .build())[0]) {
                        float[] r2 = refMutOut.dup('c').data().asFloat();
                        float[] g2 = mutOut.dup('c').data().asFloat();
                        float maxRel2 = 0.0f;
                        for (int idx = 0; idx < r2.length; idx += 23) {
                            float rel = Math.abs(r2[idx] - g2[idx]) / Math.max(1.0f, Math.abs(r2[idx]));
                            if (rel > maxRel2) maxRel2 = rel;
                        }
                        assertTrue(maxRel2 <= 5e-4f, label + " stale F16 weight cache after mutation: maxRel=" + maxRel2);
                    }
                } finally {
                    if (gotOut != null) gotOut.close();
                }
            }
        }
    }

    private static void benchDeconv1d(String label, int iC, int oC, int iW, int kW, int sW, int pW) {
        try (INDArray xF32 = Nd4j.linspace(-1.0, 1.0, (long) iC * iW, DataType.FLOAT).reshape('c', 1, iC, 1, iW);
             INDArray wF32 = Nd4j.linspace(-0.5, 0.5, (long) iC * oC * kW, DataType.FLOAT).reshape('c', iC, oC, 1, kW);
             INDArray wHalf = wF32.castTo(DataType.HALF);
             INDArray wHalfF32 = wHalf.castTo(DataType.FLOAT);
             INDArray xU8 = Nd4j.linspace(0.0, 255.0, (long) iC * iW, DataType.FLOAT).castTo(DataType.UINT8).reshape('c', 1, iC, 1, iW);
             INDArray wS8 = Nd4j.linspace(-100.0, 100.0, (long) iC * oC * kW, DataType.FLOAT).castTo(DataType.INT8).reshape('c', iC, oC, 1, kW)) {
            INDArray refF32FromHalfW = null;
            for (int mode = 0; mode < 3; mode++) {
                String tag = (mode == 0) ? "FP32" : (mode == 1 ? "F32xF16" : "INT8");
                INDArray xIn = (mode == 2) ? xU8 : xF32;
                INDArray wIn = (mode == 0) ? wHalfF32 : (mode == 1 ? wHalf : wS8);
                INDArray out = null;
                for (int it = 0; it < 3; it++) {
                    if (out != null) out.close();
                    DynamicCustomOp deconv = DynamicCustomOp.builder("deconv2d")
                            .addInputs(xIn, wIn)
                            .addIntegerArguments(1, kW, 1, sW, 0, pW, 1, 1, 0, 0, 1)
                            .build();
                    long t0 = System.nanoTime();
                    INDArray[] res = Nd4j.exec(deconv);
                    long us = (System.nanoTime() - t0) / 1000L;
                    out = res[0];
                    if (it == 2) {
                        System.out.printf("DECONV1D %-6s %-7s [1,%d,1,%d]x[%d,%d,1,%d] sW=%d pW=%d -> shape=%s time=%d us%n",
                                label, tag, iC, iW, iC, oC, kW, sW, pW,
                                Arrays.toString(out.shape()), us);
                    }
                }
                assertTrue(out.rank() == 4 && out.size(1) == oC);
                if (mode == 0) {
                    refF32FromHalfW = out;
                } else if (mode == 1) {
                    float[] ref = refF32FromHalfW.dup('c').data().asFloat();
                    float[] got = out.dup('c').data().asFloat();
                    float maxRel = 0.0f;
                    for (int idx = 0; idx < ref.length; idx += 17) {
                        float rel = Math.abs(ref[idx] - got[idx]) / Math.max(1.0f, Math.abs(ref[idx]));
                        if (rel > maxRel) maxRel = rel;
                    }
                    assertTrue(maxRel <= 1e-4f,
                            "F32xF16 deconv1d parity mismatch for " + label + ": maxRel=" + maxRel);
                    out.close();
                    refF32FromHalfW.close();
                    refF32FromHalfW = null;
                } else {
                    out.close();
                }
            }
            if (refF32FromHalfW != null) refF32FromHalfW.close();
        }
    }

    private static void verifyQuantizedDeconv1dCase(
            DataType xType, int bS, int iC, int oC, int iW, int kW, int sW, int pW, boolean withBias) {
        int oW = (iW - 1) * sW + kW - 2 * pW;
        int[] xVals = new int[bS * iC * iW];
        float[] xInit = new float[xVals.length];
        for (int i = 0; i < xVals.length; i++) {
            int v = (xType == DataType.UINT8) ? ((i * 37 + 13) & 0xFF) : (((i * 37 + 13) % 255) - 127);
            xVals[i] = v;
            xInit[i] = v;
        }
        int[] wVals = new int[iC * oC * kW];
        float[] wInit = new float[wVals.length];
        for (int i = 0; i < wVals.length; i++) {
            int v = ((i * 29 + 7) % 255) - 127;
            wVals[i] = v;
            wInit[i] = v;
        }
        float[] biasArr = new float[oC];
        for (int oc = 0; oc < oC; oc++) {
            biasArr[oc] = (oc - oC * 0.5f) * 1.25f;
        }

        try (INDArray x = Nd4j.create(xInit, new long[]{bS, iC, 1, iW}, DataType.FLOAT).castTo(xType);
             INDArray w = Nd4j.create(wInit, new long[]{iC, oC, 1, kW}, DataType.FLOAT).castTo(DataType.INT8);
             INDArray bias = Nd4j.create(biasArr, new long[]{oC}, DataType.FLOAT)) {

            DynamicCustomOp.DynamicCustomOpsBuilder b = DynamicCustomOp.builder("deconv2d").addInputs(x, w);
            if (withBias) b.addInputs(bias);
            b.addIntegerArguments(1, kW, 1, sW, 0, pW, 1, 1, 0, 0, 1);

            INDArray[] res = Nd4j.exec(b.build());
            try (INDArray out = res[0]) {
                assertEquals(oW, out.size(3));
                float[] got = out.dup('c').data().asFloat();

                for (int batch = 0; batch < bS; batch++) {
                    for (int oc = 0; oc < oC; oc++) {
                        for (int ow = 0; ow < oW; ow++) {
                            int acc = 0;
                            for (int ic = 0; ic < iC; ic++) {
                                for (int kw = 0; kw < kW; kw++) {
                                    int wNum = ow + pW - kw;
                                    if (wNum >= 0 && (wNum % sW) == 0) {
                                        int iw = wNum / sW;
                                        if (iw < iW) {
                                            int xv = xVals[(batch * iC + ic) * iW + iw];
                                            int wv = wVals[(ic * oC + oc) * kW + kw];
                                            acc += xv * wv;
                                        }
                                    }
                                }
                            }
                            float expected = (float) acc + (withBias ? biasArr[oc] : 0.0f);
                            float actual = got[(batch * oC + oc) * oW + ow];
                            assertEquals(expected, actual, 0.0f,
                                    "Bit-exact mismatch in qdeconv1d xType=" + xType + " b=" + batch + " oc=" + oc + " ow=" + ow);
                        }
                    }
                }
            }
        }
    }

    @Test
    void testScalarReduceMinMaxParityNaNFirstAndTiming() {
        int n = 128 * 9720;
        try (INDArray x = Nd4j.linspace(-3.5, 4.25, n, DataType.FLOAT)) {
            INDArray minOut = null;
            INDArray maxOut = null;
            for (int it = 0; it < 3; it++) {
                if (minOut != null) minOut.close();
                if (maxOut != null) maxOut.close();
                long t0 = System.nanoTime();
                minOut = Nd4j.exec(DynamicCustomOp.builder("reduce_min").addInputs(x).build())[0];
                long minUs = (System.nanoTime() - t0) / 1000L;
                long t1 = System.nanoTime();
                maxOut = Nd4j.exec(DynamicCustomOp.builder("reduce_max").addInputs(x).build())[0];
                long maxUs = (System.nanoTime() - t1) / 1000L;
                if (it == 2) {
                    System.out.printf("REDUCE_SCALAR n=%d reduce_min=%d us reduce_max=%d us%n", n, minUs, maxUs);
                }
            }
            assertEquals(-3.5f, minOut.getFloat(0), 1e-6f);
            assertEquals(4.25f, maxOut.getFloat(0), 1e-6f);
            minOut.close();
            maxOut.close();
        }

        // INC-513fe7ccf87b: NaN-first propagation in scalar reduce_min and reduce_max
        for (int nanPos : new int[]{0, 4097, 65535}) {
            float[] vals = new float[65536];
            for (int i = 0; i < vals.length; i++) vals[i] = (i % 100) - 50.0f;
            vals[nanPos] = Float.NaN;
            try (INDArray arr = Nd4j.create(vals, new long[]{vals.length}, DataType.FLOAT);
                 INDArray rMin = Nd4j.exec(DynamicCustomOp.builder("reduce_min").addInputs(arr).build())[0];
                 INDArray rMax = Nd4j.exec(DynamicCustomOp.builder("reduce_max").addInputs(arr).build())[0]) {
                assertTrue(Float.isNaN(rMin.getFloat(0)), "reduce_min must propagate NaN at pos " + nanPos);
                assertTrue(Float.isNaN(rMax.getFloat(0)), "reduce_max must propagate NaN at pos " + nanPos);
            }
        }
    }

    @Test
    void testImageResize1dParityAndTiming() {
        // Kokoro 1D upsample: NHWC [1, 1, 200, 512] -> [1, 1, 400, 512] (nearest & bilinear)
        int inW = 200;
        int outW = 400;
        int ch = 512;
        try (INDArray img = Nd4j.linspace(-1.0, 1.0, (long) inW * ch, DataType.FLOAT).reshape('c', 1, 1, inW, ch);
             INDArray size = Nd4j.createFromArray(new int[]{1, outW})) {
            // 1) Nearest (method=1, coordMode=0 ASYMMETRIC, nearestMode=0 FLOOR)
            INDArray nearOut = null;
            for (int it = 0; it < 3; it++) {
                if (nearOut != null) nearOut.close();
                DynamicCustomOp op = DynamicCustomOp.builder("image_resize")
                        .addInputs(img, size)
                        .addIntegerArguments(1, 0, 0)
                        .build();
                long t0 = System.nanoTime();
                nearOut = Nd4j.exec(op)[0];
                long us = (System.nanoTime() - t0) / 1000L;
                if (it == 2) {
                    System.out.printf("IMAGE_RESIZE_1D nearest [1,1,%d,%d]->[1,1,%d,%d] time=%d us%n",
                            inW, ch, outW, ch, us);
                }
            }
            float[] inData = img.data().asFloat();
            float[] gotNear = nearOut.dup('c').data().asFloat();
            for (int ow = 0; ow < outW; ow++) {
                int iw = Math.min(inW - 1, ow / 2);
                for (int c = 0; c < ch; c += 31) {
                    assertEquals(inData[iw * ch + c], gotNear[ow * ch + c], 0.0f,
                            "Nearest 1D resize mismatch at ow=" + ow + " c=" + c);
                }
            }
            nearOut.close();

            // 2) Bilinear (method=0, coordMode=1 HALF_PIXEL)
            INDArray linOut = null;
            for (int it = 0; it < 3; it++) {
                if (linOut != null) linOut.close();
                DynamicCustomOp op = DynamicCustomOp.builder("image_resize")
                        .addInputs(img, size)
                        .addIntegerArguments(0, 1)
                        .build();
                long t0 = System.nanoTime();
                linOut = Nd4j.exec(op)[0];
                long us = (System.nanoTime() - t0) / 1000L;
                if (it == 2) {
                    System.out.printf("IMAGE_RESIZE_1D bilinear [1,1,%d,%d]->[1,1,%d,%d] time=%d us%n",
                            inW, ch, outW, ch, us);
                }
            }
            float[] gotLin = linOut.dup('c').data().asFloat();
            float maxDiff = 0.0f;
            for (int ow = 0; ow < outW; ow++) {
                float coord = (ow + 0.5f) * ((float) inW / outW) - 0.5f;
                int x0 = Math.max(0, Math.min(inW - 1, (int) Math.floor(coord)));
                int x1 = Math.max(0, Math.min(inW - 1, x0 + 1));
                float alpha = Math.max(0.0f, Math.min(1.0f, coord - x0));
                if (coord <= 0.0f) alpha = 0.0f;
                if (coord >= inW - 1) alpha = 0.0f;
                for (int c = 0; c < ch; c += 31) {
                    float exp = inData[x0 * ch + c] * (1.0f - alpha) + inData[x1 * ch + c] * alpha;
                    maxDiff = Math.max(maxDiff, Math.abs(gotLin[ow * ch + c] - exp));
                }
            }
            assertTrue(maxDiff <= 1e-5f, "Bilinear 1D resize mismatch: maxDiff=" + maxDiff);
            linOut.close();
        }
    }

    @Test
    void testPostStftGatherAndDenseCastBitExactParityAndTiming() {
        // 1) Post-STFT gather [1, 14521, 11, 2] axis=3 literal index 0 and 1
        int t = 14521;
        int f = 11;
        try (INDArray stft = Nd4j.linspace(-2.0, 2.0, (long) t * f * 2, DataType.FLOAT).reshape('c', 1, t, f, 2)) {
            float[] raw = stft.data().asFloat();
            for (int lane = 0; lane < 2; lane++) {
                INDArray out = null;
                long coldUs = 0;
                long warmUs = 0;
                for (int it = 0; it < 3; it++) {
                    if (out != null) out.close();
                    DynamicCustomOp op = DynamicCustomOp.builder("gather")
                            .addInputs(stft)
                            .addIntegerArguments(3, lane)
                            .build();
                    long t0 = System.nanoTime();
                    out = Nd4j.exec(op)[0];
                    long us = (System.nanoTime() - t0) / 1000L;
                    if (it == 0) coldUs = us;
                    if (it == 2) warmUs = us;
                }
                System.out.printf("GATHER_STFT_LIT axis=3 idx=%d shape=%s cold=%d us warm=%d us%n",
                        lane, Arrays.toString(out.shape()), coldUs, warmUs);
                float[] got = out.dup('c').data().asFloat();
                assertEquals(t * f, got.length);
                for (int i = 0; i < got.length; i += 13) {
                    assertEquals(raw[i * 2 + lane], got[i], 0.0f,
                            "Bit-exact literal gather mismatch lane=" + lane + " i=" + i);
                }
                out.close();
            }
        }

        // 2) Dense cast bit-exact parity & timing for UINT8/INT8/INT32/HALF/BFLOAT16 -> FLOAT32
        int n = 128 * 9720;
        Environment env = Nd4j.getEnvironment();
        boolean prev = env.helpersAllowed();
        try (INDArray base = Nd4j.linspace(-60.0, 60.0, n, DataType.FLOAT)) {
            for (DataType dt : new DataType[]{DataType.UINT8, DataType.INT8, DataType.INT32, DataType.HALF, DataType.BFLOAT16}) {
                try (INDArray src = base.castTo(dt)) {
                    env.allowHelpers(false);
                    INDArray ref = Nd4j.exec(DynamicCustomOp.builder("cast")
                            .addInputs(src)
                            .addIntegerArguments(DataType.FLOAT.toInt())
                            .build())[0];
                    env.allowHelpers(true);
                    INDArray got = null;
                    long coldUs = 0;
                    long warmUs = 0;
                    try {
                        for (int it = 0; it < 3; it++) {
                            if (got != null) got.close();
                            long t0 = System.nanoTime();
                            got = Nd4j.exec(DynamicCustomOp.builder("cast")
                                    .addInputs(src)
                                    .addIntegerArguments(DataType.FLOAT.toInt())
                                    .build())[0];
                            long us = (System.nanoTime() - t0) / 1000L;
                            if (it == 0) coldUs = us;
                            if (it == 2) warmUs = us;
                        }
                        System.out.printf("DENSE_CAST %-8s->FLOAT n=%d cold=%d us warm=%d us%n", dt, n, coldUs, warmUs);
                        float[] r = ref.dup('c').data().asFloat();
                        float[] g = got.dup('c').data().asFloat();
                        for (int i = 0; i < r.length; i += 19) {
                            assertEquals(Float.floatToRawIntBits(r[i]), Float.floatToRawIntBits(g[i]),
                                    "Bit-exact cast mismatch for " + dt + "->FLOAT at i=" + i);
                        }
                    } finally {
                        if (got != null) got.close();
                        ref.close();
                    }
                }
            }
        } finally {
            env.allowHelpers(prev);
        }
    }

    @Test
    void testWave7HBitExactCastsRoundClipAndInt32ScalarParityAndTiming() {
        // 1) Exhaustive edge cases for F32 -> U8 / I8 / I32 + Round / Floor / Ceil / Rint / ClipByValue
        // Length > 16384 (20003 = non-multiple of 32) exercises both AVX2/NEON spin-pool & scalar tail.
        int n = 20003;
        float[] edge = new float[]{
                0.0f, -0.0f, 0.25f, -0.25f,
                Float.intBitsToFloat(0x3effffff), -Float.intBitsToFloat(0x3effffff), // +-0.49999997f
                0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 3.5f, -3.5f,
                126.9f, 127.0f, 127.5f, 128.0f, -128.0f, -128.5f, -129.0f,
                254.9f, 255.0f, 255.5f, 256.0f, 1e6f, -1e6f,
                8388607.5f, -8388607.5f, 8388608.0f, -8388608.0f,
                2147483520.0f, 2147483648.0f, -2147483648.0f, -2147483904.0f,
                Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN
        };
        float[] src = new float[n];
        for (int i = 0; i < n; i++) {
            src[i] = i < edge.length ? edge[i] : ((i % 700) - 350) * 0.37f;
        }
        try (INDArray x = Nd4j.createFromArray(src)) {
            try (INDArray u8 = x.castTo(DataType.UINT8)) {
                int[] got = u8.toIntVector();
                for (int i = 0; i < n; i++) {
                    float v = src[i];
                    int exp = Float.isNaN(v) || v <= 0.0f ? 0 : (v >= 255.0f ? 255 : (int) v);
                    assertEquals(exp, got[i], "F32->U8 mismatch at i=" + i + " v=" + v);
                }
            }
            try (INDArray i8 = x.castTo(DataType.INT8)) {
                int[] got = i8.toIntVector();
                for (int i = 0; i < n; i++) {
                    float v = src[i];
                    int exp = Float.isNaN(v) ? 0 : (v <= -128.0f ? -128 : (v >= 127.0f ? 127 : (int) v));
                    assertEquals(exp, got[i], "F32->I8 mismatch at i=" + i + " v=" + v);
                }
            }
            try (INDArray i32 = x.castTo(DataType.INT32)) {
                int[] got = i32.toIntVector();
                for (int i = 0; i < n; i++) {
                    float v = src[i];
                    int exp = Float.isNaN(v) ? 0
                            : (v <= -2147483648.0f ? Integer.MIN_VALUE
                            : (v >= 2147483648.0f ? Integer.MAX_VALUE : (int) v));
                    assertEquals(exp, got[i], "F32->I32 mismatch at i=" + i + " v=" + v);
                }
            }
            try (INDArray r = Nd4j.createUninitialized(DataType.FLOAT, n)) {
                Nd4j.getExecutioner().exec(new Round(x, r));
                float[] got = r.toFloatVector();
                for (int i = 0; i < n; i++) {
                    float v = src[i];
                    if (Float.isNaN(v)) {
                        assertTrue(Float.isNaN(got[i]), "Round NaN mismatch at i=" + i);
                    } else if (Float.isInfinite(v) || Math.abs(v) >= 8388608.0f) {
                        assertEquals(Float.floatToRawIntBits(v), Float.floatToRawIntBits(got[i]),
                                "Round large/inf mismatch at i=" + i + " v=" + v);
                    } else {
                        float t = v >= 0.0f ? (float) Math.floor(v) : (float) Math.ceil(v);
                        float frac = Math.abs(v - t);
                        float exp = frac >= 0.5f ? (v >= 0.0f ? t + 1.0f : t - 1.0f) : t;
                        assertEquals(Float.floatToRawIntBits(exp), Float.floatToRawIntBits(got[i]),
                                "Round bit mismatch at i=" + i + " v=" + v + " exp=" + exp + " got=" + got[i]);
                    }
                }
            }
            try (INDArray fl = Nd4j.createUninitialized(DataType.FLOAT, n);
                 INDArray ce = Nd4j.createUninitialized(DataType.FLOAT, n);
                 INDArray ri = Nd4j.createUninitialized(DataType.FLOAT, n)) {
                Nd4j.getExecutioner().exec(new Floor(x, fl));
                Nd4j.getExecutioner().exec(new Ceil(x, ce));
                Nd4j.getExecutioner().exec(new Rint(x, ri));
                float[] gotFl = fl.toFloatVector();
                float[] gotCe = ce.toFloatVector();
                float[] gotRi = ri.toFloatVector();
                for (int i = 0; i < n; i++) {
                    float v = src[i];
                    if (Float.isNaN(v)) {
                        assertTrue(Float.isNaN(gotFl[i]) && Float.isNaN(gotCe[i]) && Float.isNaN(gotRi[i]));
                    } else {
                        assertEquals(Float.floatToRawIntBits((float) Math.floor(v)), Float.floatToRawIntBits(gotFl[i]),
                                "Floor bit mismatch at i=" + i + " v=" + v);
                        assertEquals(Float.floatToRawIntBits((float) Math.ceil(v)), Float.floatToRawIntBits(gotCe[i]),
                                "Ceil bit mismatch at i=" + i + " v=" + v);
                        assertEquals(Float.floatToRawIntBits((float) Math.rint(v)), Float.floatToRawIntBits(gotRi[i]),
                                "Rint bit mismatch at i=" + i + " v=" + v);
                    }
                }
            }
            // Legacy transform::ClipByValue (opNum=19) with helpers disabled directly exercises
            // NativeOpExecutioner_transform's AVX2/NEON kernel (0-ULP bit-exact including -0.0f and NaN).
            Environment env = Nd4j.getEnvironment();
            boolean prevHelpers = env.helpersAllowed();
            env.allowHelpers(false);
            try (INDArray cl = Nd4j.createUninitialized(DataType.FLOAT, n)) {
                Nd4j.getExecutioner().exec(new NativeTransformSameOp(x, cl, new Object[]{0.0f, 255.0f}, 19));
                float[] got = cl.toFloatVector();
                for (int i = 0; i < n; i++) {
                    float v = src[i];
                    if (Float.isNaN(v)) {
                        assertTrue(Float.isNaN(got[i]), "Legacy ClipByValue NaN mismatch at i=" + i);
                    } else {
                        float exp = v > 255.0f ? 255.0f : (v < 0.0f ? 0.0f : v);
                        assertEquals(Float.floatToRawIntBits(exp), Float.floatToRawIntBits(got[i]),
                                "Legacy ClipByValue bit mismatch at i=" + i + " v=" + v);
                    }
                }
            } finally {
                env.allowHelpers(prevHelpers);
            }
            // CustomOp ClipByValue (may delegate to oneDNN eltwise_clip on non-NaN values)
            try (INDArray cl2 = Nd4j.exec(DynamicCustomOp.builder("ClipByValue")
                    .addInputs(x)
                    .addFloatingPointArguments(0.0, 255.0)
                    .build())[0]) {
                float[] got = cl2.toFloatVector();
                for (int i = 0; i < n; i++) {
                    float v = src[i];
                    if (!Float.isNaN(v)) {
                        float exp = v > 255.0f ? 255.0f : (v < 0.0f ? 0.0f : v);
                        assertEquals(exp, got[i], 0.0f, "CustomOp ClipByValue mismatch at i=" + i + " v=" + v);
                    }
                }
            }
        }

        // 2) INT32 scalar arithmetic (Add, Sub, Mul, RSub) bit-exact including wrap & large length
        int[] iv = new int[n];
        for (int i = 0; i < n; i++) iv[i] = (i * 131071) - 1000000000;
        try (INDArray xi = Nd4j.createFromArray(iv);
             INDArray zp = Nd4j.scalar(DataType.INT32, 128);
             INDArray sub = Nd4j.exec(DynamicCustomOp.builder("subtract").addInputs(xi, zp).build())[0];
             INDArray rsub = Nd4j.exec(DynamicCustomOp.builder("subtract").addInputs(zp, xi).build())[0];
             INDArray add = Nd4j.exec(DynamicCustomOp.builder("add").addInputs(xi, zp).build())[0];
             INDArray mul = Nd4j.exec(DynamicCustomOp.builder("multiply").addInputs(xi, zp).build())[0]) {
            int[] gSub = sub.toIntVector();
            int[] gRSub = rsub.toIntVector();
            int[] gAdd = add.toIntVector();
            int[] gMul = mul.toIntVector();
            for (int i = 0; i < n; i++) {
                assertEquals(iv[i] - 128, gSub[i]);
                assertEquals(128 - iv[i], gRSub[i]);
                assertEquals(iv[i] + 128, gAdd[i]);
                assertEquals(iv[i] * 128, gMul[i]);
            }
        }
    }

    @Test
    void testWave8SinCosPowBinaryCastAndPermutedConvParityAndTiming() {
        // 1) 0-ULP bit-exact Sin & Cos parity over edges + dense sweep across [-32768, 32768] + out-of-range
        int sweepN = 100003;
        float[] edges = new float[]{
                0.0f, -0.0f, Float.MIN_VALUE, -Float.MIN_VALUE, 1e-20f, -1e-20f, 1e-6f, -1e-6f,
                (float) (Math.PI / 4.0), (float) (-Math.PI / 4.0),
                (float) (Math.PI / 2.0), (float) (-Math.PI / 2.0),
                (float) Math.PI, (float) -Math.PI,
                (float) (3.0 * Math.PI / 2.0), (float) (-3.0 * Math.PI / 2.0),
                (float) (2.0 * Math.PI), (float) (-2.0 * Math.PI),
                100.0f, -100.0f, 1000.5f, -1000.5f, 32767.75f, -32767.75f,
                32768.0f, -32768.0f, 32768.25f, -32768.25f, 1e6f, -1e6f,
                Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN
        };
        float[] src = new float[sweepN];
        System.arraycopy(edges, 0, src, 0, edges.length);
        Random rng = new Random(8088L);
        for (int i = edges.length; i < sweepN; i++) {
            if (i < edges.length + 50000) {
                src[i] = -20.0f + 40.0f * (i - edges.length) / 50000.0f;
            } else {
                src[i] = (rng.nextFloat() * 2.0f - 1.0f) * 32768.0f;
            }
        }
        try (INDArray x = Nd4j.createFromArray(src);
             INDArray xStrided = Nd4j.createUninitialized(DataType.FLOAT, sweepN, 2);
             INDArray sinOut = Nd4j.createUninitialized(DataType.FLOAT, sweepN);
             INDArray cosOut = Nd4j.createUninitialized(DataType.FLOAT, sweepN);
             INDArray sinRef = Nd4j.createUninitialized(DataType.FLOAT, sweepN);
             INDArray cosRef = Nd4j.createUninitialized(DataType.FLOAT, sweepN)) {
            xStrided.getColumn(0).assign(x);
            INDArray xNonContig = xStrided.getColumn(0);
            Nd4j.getExecutioner().exec(new Sin(x, sinOut));
            Nd4j.getExecutioner().exec(new Cos(x, cosOut));
            Nd4j.getExecutioner().exec(new Sin(xNonContig, sinRef));
            Nd4j.getExecutioner().exec(new Cos(xNonContig, cosRef));
            float[] gotSin = sinOut.toFloatVector();
            float[] gotCos = cosOut.toFloatVector();
            float[] refSin = sinRef.toFloatVector();
            float[] refCos = cosRef.toFloatVector();
            for (int i = 0; i < sweepN; i++) {
                float v = src[i];
                float expSin = (float) Math.sin(v);
                float expCos = (float) Math.cos(v);
                if (Float.isNaN(expSin)) {
                    assertTrue(Float.isNaN(gotSin[i]), "Sin NaN mismatch at i=" + i + " v=" + v);
                } else {
                    assertEquals(Float.floatToRawIntBits(refSin[i]), Float.floatToRawIntBits(gotSin[i]),
                            "Sin fast-path vs TransformLoops 0-ULP mismatch at i=" + i + " v=" + v);
                    int ulp = Math.abs(Float.floatToRawIntBits(expSin) - Float.floatToRawIntBits(gotSin[i]));
                    assertTrue(ulp <= 1, "Sin >1 ULP vs Math.sin at i=" + i + " v=" + v + " ulp=" + ulp);
                }
                if (Float.isNaN(expCos)) {
                    assertTrue(Float.isNaN(gotCos[i]), "Cos NaN mismatch at i=" + i + " v=" + v);
                } else {
                    assertEquals(Float.floatToRawIntBits(refCos[i]), Float.floatToRawIntBits(gotCos[i]),
                            "Cos fast-path vs TransformLoops 0-ULP mismatch at i=" + i + " v=" + v);
                    int ulp = Math.abs(Float.floatToRawIntBits(expCos) - Float.floatToRawIntBits(gotCos[i]));
                    assertTrue(ulp <= 1, "Cos >1 ULP vs Math.cos at i=" + i + " v=" + v + " ulp=" + ulp);
                }
            }
        }

        // 2) Kokoro Snake1D-sized Sin & Pow(x, 2.0f) timing + Pow(x, 2.0f) 0-ULP parity
        int bigN = 256 * 3631;
        try (INDArray bigX = Nd4j.linspace(-10.0, 10.0, bigN, DataType.FLOAT).reshape('c', 1, 256, 3631);
             INDArray bigSin = Nd4j.createUninitialized(DataType.FLOAT, 1, 256, 3631);
             INDArray exp2 = Nd4j.scalar(DataType.FLOAT, 2.0f);
             INDArray bigPow = Nd4j.createUninitialized(DataType.FLOAT, 1, 256, 3631)) {
            for (int w = 0; w < 2; w++) {
                Nd4j.getExecutioner().exec(new Sin(bigX, bigSin));
                Nd4j.exec(DynamicCustomOp.builder("Pow").addInputs(bigSin, exp2).addOutputs(bigPow).build());
            }
            long t0 = System.nanoTime();
            int iters = 10;
            for (int it = 0; it < iters; it++) Nd4j.getExecutioner().exec(new Sin(bigX, bigSin));
            double sinUs = (System.nanoTime() - t0) / 1000.0 / iters;

            long t1 = System.nanoTime();
            for (int it = 0; it < iters; it++) {
                Nd4j.exec(DynamicCustomOp.builder("Pow").addInputs(bigSin, exp2).addOutputs(bigPow).build());
            }
            double pow2Us = (System.nanoTime() - t1) / 1000.0 / iters;
            System.out.printf("WAVE8_BENCH [1,256,3631] sin=%.1f us | pow2=%.1f us%n", sinUs, pow2Us);

            // Bit-exact Pow(x, 2.0f) check on edge cases
            try (INDArray ex = Nd4j.createFromArray(edges);
                 INDArray ep = Nd4j.exec(DynamicCustomOp.builder("Pow").addInputs(ex, exp2).build())[0]) {
                float[] gotP = ep.toFloatVector();
                for (int i = 0; i < edges.length; i++) {
                    float v = edges[i];
                    float exp = v * v;
                    if (Float.isNaN(exp)) {
                        assertTrue(Float.isNaN(gotP[i]), "Pow2 NaN mismatch at i=" + i);
                    } else {
                        assertEquals(Float.floatToRawIntBits(exp), Float.floatToRawIntBits(gotP[i]),
                                "Pow2 bit mismatch at i=" + i + " v=" + v);
                    }
                }
            }
        }

        // 3) Permuted-weight conv1d packed weight cache parity + in-place weight mutation invalidation
        int b = 1, ic = 32, oc = 48, t = 128, kw = 7;
        try (INDArray x = Nd4j.linspace(-1.0, 1.0, (long) b * ic * t, DataType.FLOAT).reshape('c', b, ic, t);
             INDArray wOicKw = Nd4j.linspace(-0.5, 0.5, (long) oc * ic * kw, DataType.FLOAT).reshape('c', oc, ic, kw);
             INDArray wPerm = wOicKw.permute(2, 1, 0); // [kW, iC, oC] zero-copy permuted view
             INDArray wContig = wPerm.dup('c')) {
            // conv1d iArgs: [kW, sW, pW, dW, isSameMode(0=VALID), isNCW(0=NCW), wFormat(0=WIO)]
            INDArray outRef1 = Nd4j.exec(DynamicCustomOp.builder("conv1d")
                    .addInputs(x, wContig)
                    .addIntegerArguments(kw, 1, 3, 1, 0, 0, 0)
                    .build())[0];
            INDArray outPerm1 = Nd4j.exec(DynamicCustomOp.builder("conv1d")
                    .addInputs(x, wPerm)
                    .addIntegerArguments(kw, 1, 3, 1, 0, 0, 0)
                    .build())[0];
            INDArray outPerm2 = Nd4j.exec(DynamicCustomOp.builder("conv1d")
                    .addInputs(x, wPerm)
                    .addIntegerArguments(kw, 1, 3, 1, 0, 0, 0)
                    .build())[0];
            try (INDArray d1 = outRef1.sub(outPerm1); INDArray d2 = outRef1.sub(outPerm2)) {
                assertTrue(d1.amaxNumber().doubleValue() < 1e-4, "Permuted conv1d parity failed");
                assertEquals(0.0, d2.amaxNumber().doubleValue(), 0.0, "Permuted conv1d cache replay must match");
            }
            // Mutate underlying buffer in place and verify cache invalidates & repacks!
            wOicKw.muli(2.0f);
            INDArray outPermMut = Nd4j.exec(DynamicCustomOp.builder("conv1d")
                    .addInputs(x, wPerm)
                    .addIntegerArguments(kw, 1, 3, 1, 0, 0, 0)
                    .build())[0];
            try (INDArray expMut = outPerm1.mul(2.0f); INDArray dMut = expMut.sub(outPermMut)) {
                assertTrue(dMut.amaxNumber().doubleValue() < 1e-3,
                        "Permuted conv1d cache failed to invalidate on in-place weight mutation: maxDiff="
                                + dMut.amaxNumber().doubleValue());
            } finally {
                outRef1.close();
                outPerm1.close();
                outPerm2.close();
                outPermMut.close();
            }
        }
    }

    @Test
    void testWave9Conv1dAndReduceParityAndTiming() {
        // 1) Dilated & strided conv1d parity against brute-force reference across all 3 weight layouts + bias
        int[][] cases = {
                // {b, ic, oc, t, kw, sw, pw, dw}
                {1, 16, 24, 64, 1, 1, 0, 1},   // pointwise kW=1
                {1, 16, 24, 65, 3, 1, 3, 3},   // dilated dW=3
                {1, 16, 20, 67, 7, 1, 15, 5},  // dilated dW=5 (Kokoro Snake/ResBlock style)
                {2, 12, 16, 49, 5, 2, 2, 1},   // strided sW=2, batch=2
        };
        for (int[] cfg : cases) {
            int b = cfg[0], ic = cfg[1], oc = cfg[2], t = cfg[3];
            int kw = cfg[4], sw = cfg[5], pw = cfg[6], dw = cfg[7];
            int ow = (t + 2 * pw - ((kw - 1) * dw + 1)) / sw + 1;
            float[] xArr = new float[b * ic * t];
            float[] wOicKw = new float[oc * ic * kw];
            float[] biasArr = new float[oc];
            for (int i = 0; i < xArr.length; i++) xArr[i] = ((i * 37) % 101 - 50) * 0.02f;
            for (int i = 0; i < wOicKw.length; i++) wOicKw[i] = ((i * 19) % 83 - 41) * 0.015f;
            for (int i = 0; i < biasArr.length; i++) biasArr[i] = (i - oc / 2.0f) * 0.05f;

            float[] ref = new float[b * oc * ow];
            for (int bi = 0; bi < b; bi++) {
                for (int o = 0; o < oc; o++) {
                    for (int xw = 0; xw < ow; xw++) {
                        double acc = biasArr[o];
                        for (int c = 0; c < ic; c++) {
                            for (int k = 0; k < kw; k++) {
                                int inPos = xw * sw + k * dw - pw;
                                if (inPos >= 0 && inPos < t) {
                                    acc += xArr[(bi * ic + c) * t + inPos] * wOicKw[(o * ic + c) * kw + k];
                                }
                            }
                        }
                        ref[(bi * oc + o) * ow + xw] = (float) acc;
                    }
                }
            }

            try (INDArray x = Nd4j.createFromArray(xArr).reshape('c', b, ic, t);
                 INDArray w1 = Nd4j.createFromArray(wOicKw).reshape('c', oc, ic, kw);
                 INDArray w0 = w1.permute(2, 1, 0).dup('c'); // YXIO [kW, iC, oC]
                 INDArray w2 = w1.permute(0, 2, 1).dup('c'); // OYXI [oC, kW, iC]
                 INDArray bias = Nd4j.createFromArray(biasArr)) {
                INDArray[] weights = {w0, w1, w2};
                for (int wf = 0; wf < 3; wf++) {
                    try (INDArray out = Nd4j.exec(DynamicCustomOp.builder("conv1d")
                            .addInputs(x, weights[wf], bias)
                            .addIntegerArguments(kw, sw, pw, dw, 0, 0, wf)
                            .build())[0]) {
                        float[] got = out.toFloatVector();
                        assertEquals(ref.length, got.length);
                        double maxDiff = 0.0;
                        for (int i = 0; i < ref.length; i++) {
                            maxDiff = Math.max(maxDiff, Math.abs(ref[i] - got[i]));
                        }
                        assertTrue(maxDiff < 1e-3,
                                "conv1d parity failed wf=" + wf + " kw=" + kw + " dw=" + dw + " sw=" + sw
                                        + " maxDiff=" + maxDiff);
                    }
                }
            }
        }

        // 2) Pointwise conv1d [1,512,726] kW=1 + trailing-axis reduce_mean [1,256,3631] timing
        try (INDArray xPw = Nd4j.linspace(-1.0, 1.0, 512L * 726L, DataType.FLOAT).reshape('c', 1, 512, 726);
             INDArray wPw = Nd4j.linspace(-0.1, 0.1, 512L * 512L, DataType.FLOAT).reshape('c', 512, 512, 1);
             INDArray bPw = Nd4j.linspace(-0.05, 0.05, 512L, DataType.FLOAT)) {
            for (int w = 0; w < 2; w++) {
                try (INDArray o = Nd4j.exec(DynamicCustomOp.builder("conv1d")
                        .addInputs(xPw, wPw, bPw).addIntegerArguments(1, 1, 0, 1, 0, 0, 1).build())[0]) {
                    assertEquals(726L, o.size(2));
                }
            }
            long t0 = System.nanoTime();
            int iters = 10;
            for (int it = 0; it < iters; it++) {
                try (INDArray o = Nd4j.exec(DynamicCustomOp.builder("conv1d")
                        .addInputs(xPw, wPw, bPw).addIntegerArguments(1, 1, 0, 1, 0, 0, 1).build())[0]) {
                    assertEquals(726L, o.size(2));
                }
            }
            double pwUs = (System.nanoTime() - t0) / 1000.0 / iters;
            System.out.printf("WAVE9_BENCH conv1d_k1 [1,512,726] = %.1f us%n", pwUs);
        }

        // 3) Trailing-axis reduce_mean/sum/max/min & whole-array scalar reduce_max/min parity + timing
        int outer = 256, inner = 3631;
        float[] mat = new float[outer * inner];
        for (int i = 0; i < mat.length; i++) mat[i] = ((i * 53) % 199 - 99) * 0.01f;
        try (INDArray m = Nd4j.createFromArray(mat).reshape('c', 1, outer, inner);
             INDArray meanOut = Nd4j.exec(DynamicCustomOp.builder("reduce_mean")
                     .addInputs(m).addBooleanArguments(true).addIntegerArguments(2).build())[0];
             INDArray maxScalar = Nd4j.exec(DynamicCustomOp.builder("reduce_max").addInputs(m).build())[0];
             INDArray minScalar = Nd4j.exec(DynamicCustomOp.builder("reduce_min").addInputs(m).build())[0]) {
            float[] gotMean = meanOut.toFloatVector();
            for (int r = 0; r < outer; r++) {
                double acc = 0.0;
                int base = r * inner;
                for (int j = 0; j < inner; j++) acc += mat[base + j];
                double exp = acc / inner;
                assertTrue(Math.abs(exp - gotMean[r]) < 1e-5,
                        "reduce_mean mismatch at row=" + r + " exp=" + exp + " got=" + gotMean[r]);
            }
            long rm0 = System.nanoTime();
            int rmIters = 20;
            for (int it = 0; it < rmIters; it++) {
                try (INDArray tmp = Nd4j.exec(DynamicCustomOp.builder("reduce_mean")
                        .addInputs(m).addBooleanArguments(true).addIntegerArguments(2).build())[0]) {
                    assertEquals(outer, tmp.length());
                }
            }
            double rmUs = (System.nanoTime() - rm0) / 1000.0 / rmIters;
            System.out.printf("WAVE9_BENCH reduce_mean [1,256,3631] axis=2 = %.1f us%n", rmUs);
            assertEquals(Float.floatToRawIntBits(99 * 0.01f), Float.floatToRawIntBits(maxScalar.getFloat(0)));
            assertEquals(Float.floatToRawIntBits(-99 * 0.01f), Float.floatToRawIntBits(minScalar.getFloat(0)));
        }

        // NaN-first (distinct quiet NaN payloads across thread chunks) & -0.0f vs +0.0f tie-break (INC-513fe7ccf87b)
        int bigN = 100003;
        float[] nanArr = new float[bigN];
        for (int i = 0; i < bigN; i++) nanArr[i] = (i % 2 == 0) ? -1.0f : 1.0f;
        int firstNanBits = 0x7fc01234;
        int secondNanBits = 0x7fc05678;
        nanArr[17321] = Float.intBitsToFloat(firstNanBits);
        nanArr[81234] = Float.intBitsToFloat(secondNanBits);
        try (INDArray xNan = Nd4j.createFromArray(nanArr);
             INDArray gMax = Nd4j.exec(DynamicCustomOp.builder("reduce_max").addInputs(xNan).build())[0];
             INDArray gMin = Nd4j.exec(DynamicCustomOp.builder("reduce_min").addInputs(xNan).build())[0]) {
            assertEquals(firstNanBits, Float.floatToRawIntBits(gMax.getFloat(0)), "reduce_max must keep first NaN bits");
            assertEquals(firstNanBits, Float.floatToRawIntBits(gMin.getFloat(0)), "reduce_min must keep first NaN bits");
        }

        float[] zeroTie = new float[bigN];
        for (int i = 0; i < bigN; i++) zeroTie[i] = -1.0f;
        zeroTie[12345] = -0.0f;
        zeroTie[77777] = +0.0f;
        try (INDArray xZero = Nd4j.createFromArray(zeroTie);
             INDArray gMax = Nd4j.exec(DynamicCustomOp.builder("reduce_max").addInputs(xZero).build())[0]) {
            assertEquals(Float.floatToRawIntBits(-0.0f), Float.floatToRawIntBits(gMax.getFloat(0)),
                    "reduce_max signed-zero tie must keep lowest-position -0.0f");
        }
    }
}
